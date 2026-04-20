import pickle
import tempfile
import unittest
from pathlib import Path

from bipad.train import (
    SurrogatePickleDataset,
    discover_surrogate_pickle_pairs,
    normalize_surrogate_result_entry,
    promote_best_checkpoint,
    train_surrogate,
)


class TrainModuleTests(unittest.TestCase):
    def test_normalize_surrogate_result_entry_handles_parallel_simulation_tuples(self):
        entry = (
            {
                "s0": 1e-2,
                "r": 0.0,
                "d0": 0.0,
                "s0_CVD": 0.0,
                "AR": 1000,
                "k": 1e-3,
            },
            ([0.0, 0.5, 1.0], [0.2, 0.15, 0.05]),
        )

        result = normalize_surrogate_result_entry(entry)

        self.assertEqual(result["dose"].tolist(), [1e-3])
        self.assertEqual(result["xi"].tolist(), [0.0, 0.5, 1.0])
        self.assertEqual(result["theta"].tolist(), [[0.2, 0.15, 0.05]])
        self.assertEqual(result["n"].tolist(), [[0.0, 0.0, 0.0]])

    def test_surrogate_pickle_dataset_can_sample_a_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            settings_path = tmpdir / "dynamic_settings_base.pkl"
            results_path = tmpdir / "dynamic_results_base.pkl"

            settings = [
                {
                    "s0": 1e-2,
                    "r": 1e-5,
                    "d0": 1e-6,
                    "s0_CVD": 1e-7,
                    "AR": 1000,
                    "k": 1e-3,
                }
            ]
            results = [
                {
                    "dose": [1e-5, 1e-4],
                    "xi": [0.1, 0.8],
                    "theta": [[0.1, 0.2], [0.3, 0.4]],
                    "n": [[1.0, 1.1], [0.9, 1.2]],
                }
            ]
            settings_path.write_bytes(pickle.dumps(settings))
            results_path.write_bytes(pickle.dumps(results))

            dataset = SurrogatePickleDataset(
                settings_path=settings_path,
                results_path=results_path,
                model_columns=("k", "s0", "r"),
                seed=42,
            )
            batch = dataset.sample_data_batch(batch_size=3)

            self.assertEqual(len(batch), 6)
            self.assertEqual(batch[0].shape, (3, 1))
            self.assertEqual(batch[1].shape, (3, 1))
            self.assertEqual(batch[2].shape, (3, 1))
            self.assertEqual(batch[-2].shape, (3, 1))
            self.assertEqual(batch[-1].shape, (3, 1))

    def test_surrogate_pickle_dataset_reads_parallel_simulation_tuple_profiles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            settings_path = tmpdir / "dynamic_settings_base.pkl"
            results_path = tmpdir / "dynamic_results_base.pkl"

            settings = [
                {
                    "s0": 1e-2,
                    "r": 0.0,
                    "d0": 0.0,
                    "s0_CVD": 0.0,
                    "AR": 1000,
                    "k": 1e-3,
                }
            ]
            results = [
                (
                    settings[0],
                    ([0.2, 0.8], [0.11, 0.44]),
                )
            ]
            settings_path.write_bytes(pickle.dumps(settings))
            results_path.write_bytes(pickle.dumps(results))

            dataset = SurrogatePickleDataset(
                settings_path=settings_path,
                results_path=results_path,
                model_columns=("k", "s0"),
                seed=0,
            )
            batch = dataset.sample_data_batch(batch_size=1)

            xi_value = float(batch[0].numpy()[0, 0])
            k_value = float(batch[1].numpy()[0, 0])
            theta_value = float(batch[-2].numpy()[0, 0])
            self.assertIn((xi_value, theta_value), {(0.2, 0.11), (0.8, 0.44)})
            self.assertAlmostEqual(k_value, -3.0, places=6)

    def test_discover_surrogate_pickle_pairs_parses_dataset_names(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            settings_path = tmpdir / "dynamic_settings_d0_s0_CVD.pkl"
            results_path = tmpdir / "dynamic_results_d0_s0_CVD.pkl"
            settings_path.write_bytes(
                pickle.dumps(
                    [
                        {
                            "s0": 1e-2,
                            "r": 0.0,
                            "d0": 1e-6,
                            "s0_CVD": 1e-7,
                            "AR": 1000,
                            "k": 1e-5,
                        }
                    ]
                )
            )
            results_path.write_bytes(
                pickle.dumps(
                    [
                        {
                            "dose": [1e-4],
                            "xi": [0.2],
                            "theta": [[0.1]],
                            "n": [[1.0]],
                        }
                    ]
                )
            )

            pairs = discover_surrogate_pickle_pairs(tmpdir)
            self.assertEqual(len(pairs), 1)
            pair = pairs[0]
            self.assertEqual(pair.name, "d0_s0_CVD")
            self.assertEqual(pair.active_param_names, ("s0", "k", "d0", "s_CVD"))
            self.assertEqual(pair.model_columns, ("k", "s0", "d0", "s_CVD"))

    def test_surrogate_pickle_dataset_split_maintains_subset_sizes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            settings_path = tmpdir / "dynamic_settings_base.pkl"
            results_path = tmpdir / "dynamic_results_base.pkl"
            settings = [
                {"s0": 1e-2, "r": 1e-5, "d0": 1e-6, "s0_CVD": 1e-7, "AR": 1000, "k": 1e-3}
                for _ in range(10)
            ]
            results = [
                {
                    "dose": [1e-5],
                    "xi": [0.1],
                    "theta": [[0.1]],
                    "n": [[1.0]],
                }
                for _ in range(10)
            ]
            settings_path.write_bytes(pickle.dumps(settings))
            results_path.write_bytes(pickle.dumps(results))

            train_ds, val_ds, test_ds = SurrogatePickleDataset.split(
                settings_path,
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
            settings_path = tmpdir / "dynamic_settings_base.pkl"
            results_path = tmpdir / "dynamic_results_base.pkl"
            settings = [
                {"s0": 1e-2, "r": 1e-5, "d0": 1e-6, "s0_CVD": 1e-7, "AR": 1000, "k": 1e-3}
                for _ in range(20)
            ]
            results = [
                {
                    "dose": [1e-5, 1e-4],
                    "xi": [0.1, 0.2],
                    "theta": [[0.1, 0.2], [0.3, 0.4]],
                    "n": [[1.0, 1.0], [1.0, 1.0]],
                }
                for _ in range(20)
            ]
            settings_path.write_bytes(pickle.dumps(settings))
            results_path.write_bytes(pickle.dumps(results))

            result = train_surrogate(
                settings_path=settings_path,
                results_path=results_path,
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
            promoted = promote_best_checkpoint(checkpoint, ("s0", "k", "r"), tmpdir / "models")
            self.assertTrue(promoted.exists())
            self.assertEqual(promoted.name, "model_final_lbfgs_dnn_plasma.weights.h5")
            self.assertEqual(promoted.read_text(encoding="utf-8"), "dummy")


if __name__ == "__main__":
    unittest.main()
