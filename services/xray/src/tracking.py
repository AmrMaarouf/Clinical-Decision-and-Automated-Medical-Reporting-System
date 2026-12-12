"""Optional, best-effort MLflow tracking for the xray service (serving + training / evaluation).

`MLFLOW_TRACKING_URI` is read at call time. When it is unset, when mlflow is not
installed, or when the server cannot be reached, every call below is a no-op:
the service and its tests must never depend on a tracking server.

mlflow is imported inside `track_run()` only, never at module import time.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

log = logging.getLogger(__name__)

_PROBE_TIMEOUT_S = 2.0


def enabled() -> bool:
    """True when a tracking URI is configured (the server may still be down)."""
    return bool(os.getenv("MLFLOW_TRACKING_URI", "").strip())


def _reachable(uri: str) -> bool:
    """Cheap liveness probe so an unreachable server cannot hang a model run."""
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme not in ("http", "https"):
        return True                       # file:// / sqlite:// -> mlflow decides
    url = f"{parsed.scheme}://{parsed.netloc}/health"
    try:
        with urllib.request.urlopen(url, timeout=_PROBE_TIMEOUT_S) as resp:
            return resp.status < 500      # a 404 from an older server still means "up"
    except Exception:
        return False


def _as_param(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text[:5000]


def _ensure_experiment(mlflow, name: str, uri: str) -> None:
    """Create the experiment first so artifacts go through the tracking server.

    Without this, `set_experiment` auto-creates it with the server's local
    default artifact root (e.g. /mlartifacts/1), which a client in another
    container cannot write to. `mlflow-artifacts:/` asks the server to proxy.
    """
    try:
        if mlflow.get_experiment_by_name(name) is not None:
            return
        root = "mlflow-artifacts:/" if uri.startswith(("http://", "https://")) else None
        mlflow.create_experiment(name, artifact_location=root)
    except Exception as exc:                      # fall back to auto-creation
        log.warning("MLflow could not pre-create experiment %s: %s: %s",
                    name, type(exc).__name__, exc)


class Tracker:
    """Thin, failure-tolerant wrapper around an mlflow run."""

    def __init__(self) -> None:
        self._mlflow = None
        self.run_id: str | None = None

    @property
    def active(self) -> bool:
        return self._mlflow is not None

    def log_params(self, params: dict[str, Any]) -> None:
        if not self.active:
            return
        clean = {str(k): _as_param(v) for k, v in params.items() if v is not None}
        if not clean:
            return
        try:
            self._mlflow.log_params(clean)
        except Exception as exc:                      # tracking must never break a run
            log.warning("MLflow log_params failed: %s: %s", type(exc).__name__, exc)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        if not self.active:
            return
        clean = {}
        for key, value in metrics.items():
            try:
                clean[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        if not clean:
            return
        try:
            self._mlflow.log_metrics(clean)
        except Exception as exc:
            log.warning("MLflow log_metrics failed: %s: %s", type(exc).__name__, exc)

    def set_tags(self, tags: dict[str, Any]) -> None:
        if not self.active:
            return
        try:
            self._mlflow.set_tags({str(k): _as_param(v) for k, v in tags.items()})
        except Exception as exc:
            log.warning("MLflow set_tags failed: %s: %s", type(exc).__name__, exc)

    def log_artifact(self, local_path: str | Path) -> None:
        if not self.active:
            return
        path = Path(local_path)
        if not path.is_file():
            return
        try:
            self._mlflow.log_artifact(str(path))
        except Exception as exc:
            log.warning("MLflow log_artifact(%s) failed: %s: %s",
                        path.name, type(exc).__name__, exc)

    def log_dict(self, data: dict[str, Any], artifact_file: str) -> None:
        if not self.active:
            return
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / artifact_file
                path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
                self._mlflow.log_artifact(str(path))
        except Exception as exc:
            log.warning("MLflow log_dict(%s) failed: %s: %s",
                        artifact_file, type(exc).__name__, exc)

    def log_table(self, frame, artifact_file: str) -> None:
        """Log a pandas DataFrame as a CSV artifact (pandas imported lazily)."""
        if not self.active or frame is None:
            return
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / artifact_file
                frame.to_csv(path, index=False)
                self._mlflow.log_artifact(str(path))
        except Exception as exc:
            log.warning("MLflow log_table(%s) failed: %s: %s",
                        artifact_file, type(exc).__name__, exc)


@contextmanager
def track_run(experiment: str, run_name: str | None = None,
              tags: dict[str, Any] | None = None) -> Iterator[Tracker]:
    """Yield a Tracker; a no-op Tracker when tracking is disabled or unreachable."""
    tracker = Tracker()
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()

    mlflow = None
    run = None
    if uri and _reachable(uri):
        try:
            import mlflow as _mlflow                     # lazy: tests never import mlflow
            mlflow = _mlflow
            mlflow.set_tracking_uri(uri)
            _ensure_experiment(mlflow, experiment, uri)
            mlflow.set_experiment(experiment)
            run = mlflow.start_run(run_name=run_name, tags=tags)
            tracker._mlflow = mlflow
            tracker.run_id = run.info.run_id
        except Exception as exc:                          # unreachable/misconfigured server
            log.warning("MLflow tracking disabled for this run (%s): %s: %s",
                        experiment, type(exc).__name__, exc)
            tracker._mlflow = None

    try:
        yield tracker
    finally:
        if run is not None and mlflow is not None:
            try:
                mlflow.end_run()
            except Exception as exc:
                log.warning("MLflow end_run failed: %s: %s", type(exc).__name__, exc)
