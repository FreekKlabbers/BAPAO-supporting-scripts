import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bipad.train import (
    SurrogatePickleDataset,
    promote_best_checkpoint,
    train_surrogate,
)


def _write_results_pickle(path: Path, n_cases: int, n_points: int = 2) -> Path:
    """Write a fake results pickle in the (settings, profile) format of build_trainset.

    Args:
        path (Path): Where to write the pickle.
        n_cases (int): Number of (settings, profile) pairs.
        n_points (int): Number of xi points per profile.

    Returns:
        Path: The path that was written.
    """
    settings = {
        "s0": 1e-2,
        "r": 1e-5,
        "d0": 1e-6,
        "s0_CVD": 1e-7,
        "AR": 1000,
        "k": 1e-3,
    }
    profile = {
        "xi": list(np.linspace(0.1, 0.8, n_points)),
        "theta": list(np.linspace(0.1, 0.4, n_points)),
    }
    path.write_bytes(
        pickle.dumps([(dict(settings), dict(profile)) for _ in range(n_cases)])
    )
    return path


class TrainModuleTests(unittest.TestCase):
    def test_surrogate_pickle_dataset_can_sample_a_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            results_path = _write_results_pickle(
                Path(tmpdir) / "dynamic_results_base.pkl", n_cases=1
            )

            dataset = SurrogatePickleDataset(
                results_path=results_path,
                model_columns=("k", "s0", "r"),
                seed=42,
            )
            batch = dataset.sample_data_batch(batch_size=3)

            # xi, log10(k), s0, r, theta
            self.assertEqual(len(batch), 5)
            for tensor in batch:
                self.assertEqual(tensor.shape, (3, 1))

    def test_surrogate_pickle_dataset_split_maintains_subset_sizes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            results_path = _write_results_pickle(
                Path(tmpdir) / "dynamic_results_base.pkl", n_cases=10, n_points=1
            )

            train_ds, val_ds, test_ds = SurrogatePickleDataset.split(
                results_path,
                ("k", "s0", "r"),
                train_fraction=0.6,
                validation_fraction=0.2,
                test_fraction=0.2,
                seed=123,
            )

            self.assertEqual(train_ds.num, 6)
            self.assertEqual(val_ds.num, 2)
            self.assertEqual(test_ds.num, 2)

    def test_train_surrogate_uses_validation_and_stops_early(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            full_results_path = _write_results_pickle(
                tmpdir / "full_results_base.pkl", n_cases=20
            )
            dynamic_results_path = _write_results_pickle(
                tmpdir / "dynamic_results_base.pkl", n_cases=20
            )

            result = train_surrogate(
                full_results_path=full_results_path,
                dynamic_results_path=dynamic_results_path,
                model_columns=("k", "s0", "r"),
                batch_size=4,
                epochs=10,
                lr=1e-3,
                validation_fraction=0.2,
                test_fraction=0.2,
                early_stopping_patience=1,
                validation_steps=2,
                test_steps=2,
                checkpoint_dir=tmpdir / "checkpoints",
                checkpoint_prefix="test",
                experiment_name=None,
                run_name="test_run",
                skip_mlflow=True,
                promote=False,
                seed=42,
            )

            self.assertGreaterEqual(result.best_loss, 0.0)
            self.assertTrue(any("validation_loss" in entry for entry in result.history))
            self.assertTrue(result.checkpoint_path.exists())

    def test_promote_best_checkpoint_copies_to_expected_filename(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            checkpoint = tmpdir / "best.weights.h5"
            checkpoint.write_text("dummy", encoding="utf-8")
            promoted = promote_best_checkpoint(
                checkpoint, ("s0", "k", "r"), tmpdir / "models"
            )
            self.assertTrue(promoted.exists())
            self.assertEqual(promoted.name, "model_final_lbfgs_dnn_plasma.weights.h5")
            self.assertEqual(promoted.read_text(encoding="utf-8"), "dummy")


if __name__ == "__main__":
    unittest.main()
