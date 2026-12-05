"""Celery worker app for running case pipelines outside the API web process."""
import os

from celery import Celery

from .pipeline import run_pipeline

BROKER_URL = os.getenv("CELERY_BROKER_URL") or os.getenv("REDIS_URL", "redis://redis:6379/0")

celery_app = Celery("mica", broker=BROKER_URL)
celery_app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_reject_on_worker_lost=True,
)


@celery_app.task(name="mica.run_pipeline")
def run_pipeline_task(task_id: str) -> None:
    run_pipeline(task_id)
