"""Case pipeline runner: executes stages in order and persists outputs and task state."""
from .db import Artifact, SessionLocal, Task
from .fakes import STAGES, run_stage

# stage -> stages that must be "done" before it can run
DEPENDS_ON = {"extract": ["asr"], "report": ["extract"]}


def _set_stage(db, task: Task, stage: str, state: str, error: str | None = None) -> None:
    # always assign a NEW dict: SQLAlchemy does not notice changes made inside a JSON dict
    task.stages = {**task.stages, stage: state}
    if error:
        task.errors = {**task.errors, stage: error}
    db.commit()


def run_pipeline(task_id: str) -> None:
    """Run all stages in order. Called by the Celery worker (or BackgroundTasks in local/test runs)."""
    with SessionLocal() as db:
        task = db.get(Task, task_id)
        if task is None:
            return
        case_id = task.case_id
        task.status = "running"
        db.commit()

        for stage in STAGES:
            if any(task.stages[dep] != "done" for dep in DEPENDS_ON.get(stage, [])):
                _set_stage(db, task, stage, "skipped")
                continue
            _set_stage(db, task, stage, "running")
            try:
                data = run_stage(stage, case_id)
                db.merge(Artifact(case_id=case_id, stage=stage, data=data))
                _set_stage(db, task, stage, "done")      # saves output + state together
            except Exception as exc:                     # a failed stage must not kill the others
                db.rollback()
                _set_stage(db, task, stage, "failed", f"{type(exc).__name__}: {exc}")

        states = task.stages
        if all(s == "done" for s in states.values()):
            task.status = "done"
        elif states["report"] == "done":
            task.status = "partial"      # report exists but some stage failed
        else:
            task.status = "failed"
        db.commit()
