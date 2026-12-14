from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path


def _coerce_param_value(value):
    if isinstance(value, (bool, int, float, str)):
        return value
    if value is None:
        return "None"
    return json.dumps(value, default=str)


def _coerce_metric_value(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class NullTracker:
    def start_run(self):
        return None

    def end_run(self, status: str = "FINISHED"):
        return None

    def __enter__(self):
        """Enter context manager."""
        self.start_run()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager."""
        self.end_run()
        return False

    def log_params(self, params: Mapping[str, object]):
        return None

    def log_metrics(self, metrics: Mapping[str, object], step: int | None = None):
        return None

    def log_dict(self, payload: Mapping[str, object], artifact_file: str):
        return None

    def log_text(self, text: str, artifact_file: str):
        return None

    def log_artifact(self, local_path: str, artifact_path: str | None = None):
        return None


class MLflowTracker:
    def __init__(
        self,
        *,
        experiment_name: str | None = None,
        run_name: str | None = None,
        tags: Mapping[str, str] | None = None,
        nested: bool = False,
        artifact_tmp_dir: str | os.PathLike[str] | None = None,
    ):
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tags = dict(tags or {})
        self.nested = nested
        base_dir = (
            artifact_tmp_dir
            or os.environ.get("BIPAD_MLFLOW_TMP_DIR")
            or (Path.cwd() / ".bipad_mlflow_tmp")
        )
        self.artifact_tmp_dir = Path(base_dir)
        self._owns_run = False

    def __enter__(self):
        """Enter context manager."""
        self.start_run()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager."""
        self.end_run()
        return False

    def _mlflow(self):
        import mlflow

        return mlflow

    def start_run(self):
        mlflow = self._mlflow()
        if self.experiment_name is not None:
            mlflow.set_experiment(self.experiment_name)

        active_run = mlflow.active_run()
        if active_run is None or self.nested:
            mlflow.start_run(run_name=self.run_name, nested=self.nested)
            self._owns_run = True
        else:
            self._owns_run = False

        if self.tags:
            mlflow.set_tags(self.tags)

        if self.run_name is not None:
            mlflow.set_tags({"mlflow.runName": self.run_name})

    def end_run(self, status: str = "FINISHED"):
        if self._owns_run:
            self._mlflow().end_run(status=status)
        self._owns_run = False

    def log_params(self, params: Mapping[str, object]):
        payload = {key: _coerce_param_value(value) for key, value in params.items()}
        self._mlflow().log_params(payload)

    def log_metrics(self, metrics: Mapping[str, object], step: int | None = None):
        payload = {}
        for key, value in metrics.items():
            metric = _coerce_metric_value(value)
            if metric is not None:
                payload[key] = metric

        if payload:
            self._mlflow().log_metrics(payload, step=step)

    def log_dict(self, payload: Mapping[str, object], artifact_file: str):
        staged_path = self._stage_text(
            json.dumps(dict(payload), indent=2, sort_keys=True), artifact_file
        )
        self._log_staged_artifact(staged_path, artifact_file)

    def log_text(self, text: str, artifact_file: str):
        staged_path = self._stage_text(text, artifact_file)
        self._log_staged_artifact(staged_path, artifact_file)

    def log_artifact(self, local_path: str, artifact_path: str | None = None):
        self._mlflow().log_artifact(local_path, artifact_path=artifact_path)

    def _stage_text(self, contents: str, artifact_file: str) -> Path:
        artifact_name = Path(artifact_file).name or "artifact.txt"
        staging_dir = self.artifact_tmp_dir / f"run_{uuid.uuid4().hex}"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_path = staging_dir / artifact_name
        staged_path.write_text(contents, encoding="utf-8")
        return staged_path

    def _log_staged_artifact(self, staged_path: Path, artifact_file: str):
        artifact_path = Path(artifact_file).parent
        artifact_dir = (
            None if str(artifact_path) in {"", "."} else artifact_path.as_posix()
        )
        try:
            self.log_artifact(str(staged_path), artifact_path=artifact_dir)
        finally:
            shutil.rmtree(staged_path.parent, ignore_errors=True)
