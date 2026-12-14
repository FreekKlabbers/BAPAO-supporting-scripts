import shutil
import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from test_mcmc import FakeEnsembleSampler

from bipad.thermal_workflow import (
    compare_bic_runs,
    load_thermal_profile_csv,
    run_thermal_bic_comparison,
)
from bipad.tracking import NullTracker


class DummySurrogateModel:
    def evaluate(self, xi, **params):
        xi = np.asarray(xi, dtype=float)
        first_value = np.ones_like(xi)
        s0 = np.asarray(params["s0"], dtype=float).reshape(-1, 1)
        k = np.asarray(params["k"], dtype=float).reshape(-1, 1)
        d0 = np.asarray(params.get("d0", np.zeros_like(s0)), dtype=float).reshape(-1, 1)
        prediction = np.clip(
            s0 * first_value - 0.05 * np.outer(k[:, 0], xi) + 0.01 * d0, 0.0, 1.0
        )
        return xi, prediction


class DummyPhysicsModel:
    def __init__(self, ar):
        self.ar = ar

    def evaluate(self, xi, **params):
        xi = np.asarray(xi, dtype=float)
        profile = np.clip(
            params["s0"] - 0.05 * params["k"] * xi + 0.01 * params.get("d0", 0.0),
            0.0,
            1.0,
        )
        return xi, profile


class ThermalWorkflowTests(unittest.TestCase):
    def test_load_thermal_profile_csv_reads_real_dataset(self):
        repo_root = Path(__file__).resolve().parents[1]
        dataset = load_thermal_profile_csv(
            repo_root / "data" / "thermal" / "TMA_Arts.csv"
        )

        self.assertEqual(dataset["dataset_name"], "TMA_Arts")
        self.assertGreater(dataset["num_points"], 10)
        self.assertEqual(len(dataset["xi_obs"]), len(dataset["theta_obs"]))

    def test_compare_bic_runs_identifies_best_model(self):
        comparison = compare_bic_runs(
            {
                "thermal_sk": {
                    "label": "(s0, k)",
                    "results": {"bic": 10.0, "max_loglike": -1.0, "n_parameters": 2},
                },
                "thermal_skd0": {
                    "label": "(s0, k, d0)",
                    "results": {"bic": 14.5, "max_loglike": -0.5, "n_parameters": 3},
                },
            }
        )

        self.assertEqual(comparison["best_model"], "thermal_sk")
        self.assertAlmostEqual(comparison["rows"][1]["delta_bic"], 4.5)

    def test_run_thermal_bic_comparison_supports_injected_models(self):
        tmp_root = Path(__file__).resolve().parents[1] / ".tmp_tests"
        tmp_root.mkdir(exist_ok=True)
        case_dir = tmp_root / f"thermal_case_{uuid.uuid4().hex}"
        case_dir.mkdir()
        try:
            csv_path = case_dir / "toy_thermal.csv"
            csv_path.write_text(
                "Distance,Normalized signal\n"
                "0.0,0.60\n"
                "0.2,0.58\n"
                "0.4,0.56\n"
                "0.6,0.54\n"
                "0.8,0.52\n"
                "1.0,0.50\n",
                encoding="utf-8",
            )

            def build_dummy_surrogate(config):
                return DummySurrogateModel()

            fake_emcee = SimpleNamespace(EnsembleSampler=FakeEnsembleSampler)
            original_emcee = sys.modules.get("emcee")
            sys.modules["emcee"] = fake_emcee
            try:
                results = run_thermal_bic_comparison(
                    csv_path,
                    theta_sigma=0.02,
                    nwalkers=12,
                    nsteps=20,
                    burn_frac=0.25,
                    output_dir=case_dir / "artifacts",
                    experiment_tracker=NullTracker(),
                    child_tracker_factory=lambda model_name, model_label: NullTracker(),
                    surrogate_builder=build_dummy_surrogate,
                    physics_model_factory=DummyPhysicsModel,
                )
            finally:
                if original_emcee is None:
                    del sys.modules["emcee"]
                else:
                    sys.modules["emcee"] = original_emcee

            self.assertIn("comparison", results)
            self.assertEqual(set(results["runs"]), {"thermal_sk", "thermal_skd0"})
            self.assertTrue(
                (Path(results["output_dir"]) / "bic_comparison.png").exists()
            )
        finally:
            shutil.rmtree(case_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
