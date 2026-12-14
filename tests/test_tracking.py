import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path

from bipad.tracking import MLflowTracker


class FakeMLflow:
    def __init__(self):
        self._active_run = None
        self.params = {}
        self.metrics = {}
        self.tags = {}
        self.artifacts = {}

    def set_experiment(self, name):
        self.experiment_name = name

    def active_run(self):
        return self._active_run

    def start_run(self, run_name=None, nested=False):
        self._active_run = {"run_name": run_name, "nested": nested}
        return self._active_run

    def set_tags(self, tags):
        self.tags.update(tags)

    def end_run(self, status="FINISHED"):
        self.end_status = status
        self._active_run = None

    def log_params(self, params):
        self.params.update(params)

    def log_metrics(self, metrics, step=None):
        self.metrics.update(metrics)

    def log_artifact(self, local_path, artifact_path=None):
        artifact_name = Path(local_path).name
        key = (
            artifact_name
            if artifact_path is None
            else f"{artifact_path}/{artifact_name}"
        )
        self.artifacts[key] = Path(local_path).read_text(encoding="utf-8")


class TrackingTests(unittest.TestCase):
    def test_mlflow_tracker_stages_dict_and_text_artifacts_in_workspace(self):
        fake_mlflow = FakeMLflow()
        original_mlflow = sys.modules.get("mlflow")
        sys.modules["mlflow"] = fake_mlflow  # type: ignore[assignment]

        repo_root = Path(__file__).resolve().parents[1]
        staging_dir = repo_root / ".tmp_tracking" / f"case_{uuid.uuid4().hex}"
        staging_dir.mkdir(parents=True)

        try:
            tracker = MLflowTracker(
                experiment_name="test-exp",
                run_name="test-run",
                artifact_tmp_dir=staging_dir,
            )
            tracker.start_run()
            tracker.log_dict({"alpha": 1, "beta": "two"}, "configs/run.json")
            tracker.log_text("hello world", "notes/info.txt")
            tracker.end_run()

            self.assertIn("configs/run.json", fake_mlflow.artifacts)
            self.assertIn("notes/info.txt", fake_mlflow.artifacts)
            self.assertEqual(
                json.loads(fake_mlflow.artifacts["configs/run.json"])["alpha"], 1
            )
            self.assertEqual(fake_mlflow.artifacts["notes/info.txt"], "hello world")
            self.assertFalse(any(staging_dir.iterdir()))
        finally:
            shutil.rmtree(staging_dir.parent, ignore_errors=True)
            if original_mlflow is None:
                del sys.modules["mlflow"]
            else:
                sys.modules["mlflow"] = original_mlflow


if __name__ == "__main__":
    unittest.main()
