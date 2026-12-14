import pickle
import tempfile
import unittest

import numpy as np

from bipad import (
    PhysicsModel,
    constraint_s0_gt_d0,
    desorption_config,
    sample_log_uniform_parameters,
)
from bipad.batch import summarize_inference_row
from bipad.plotting import plot_pairwise_posteriors
from bipad.presets import make_config
from bipad.synthetic import generate_synthetic_profile_case


class DummyPhysicsLikeConfigTests(unittest.TestCase):
    def test_generate_synthetic_profile_case_preserves_truth(self):
        config = make_config(
            names=["s0", "k"],
            bounds={
                "s0": (1e-6, 1e-2),
                "k": (1e-3, 1e1),
            },
        )
        case = generate_synthetic_profile_case(
            config=config,
            true_params={"s0": 1e-4, "k": 2e-1},
            xi_obs=np.linspace(0.0, 1.0, 10),
            sigma_noise=0.01,
            random_state=42,
        )

        self.assertEqual(case["true_params"]["s0"], 1e-4)
        self.assertEqual(len(case["observations"]), 1)
        self.assertEqual(len(case["truth_profiles"]), 1)

    def test_summarize_inference_row_adds_errors(self):
        config = make_config(
            names=["s0", "k"],
            bounds={
                "s0": (1e-6, 1e-2),
                "k": (1e-3, 1e1),
            },
        )
        row = summarize_inference_row(
            case_id=3,
            config=config,
            results={
                "map": np.array([2e-4, 3e-1]),
                "parameter_names": ["s0", "k"],
                "bic": 12.0,
                "max_loglike": -3.0,
                "acceptance_fraction": 0.4,
                "runtime_seconds": 1.2,
            },
            true_params={"s0": 1e-4, "k": 2e-1},
        )

        self.assertEqual(row["case_id"], 3)
        self.assertIn("s0_rel_err_per", row)
        self.assertIn("k_rel_err_per", row)

    def test_plot_pairwise_posteriors_can_save(self):
        results = {
            "samples": np.array(
                [
                    [1e-4, 1e-1],
                    [2e-4, 2e-1],
                    [3e-4, 3e-1],
                ]
            ),
            "parameter_names": ["s0", "k"],
        }

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            path = handle.name

        fig = plot_pairwise_posteriors(results, save_path=path, show_plot=False)
        self.assertIsNotNone(fig)

    def test_physics_model_base_case_defaults_to_zero(self):
        model = PhysicsModel(AR=1000, N=50)
        xi = np.linspace(0.0, 1.0, 11)
        _, theta = model.evaluate(xi, s0=1e-4, k=1.0)
        self.assertEqual(theta.shape, (11,))
        self.assertTrue(np.all(theta >= 0.0))

    def test_plot_pairwise_posteriors_4d_corner_density(self):
        results = {
            "samples": np.array(
                [
                    [1e-4, 1e-1, 1e-6, 1e-8],
                    [2e-4, 2e-1, 2e-6, 2e-8],
                    [3e-4, 3e-1, 3e-6, 3e-8],
                ]
            ),
            "parameter_names": ["s0", "k", "r", "d0"],
        }

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            path = handle.name

        fig = plot_pairwise_posteriors(results, save_path=path, show_plot=False)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.axes), 16)

    def test_desorption_config_is_picklable_for_process_pool(self):
        config = desorption_config(
            {
                "s0": (1e-6, 1e-2),
                "k": (1e-3, 1e1),
                "d0": (1e-8, 1e-3),
            }
        )

        payload = pickle.dumps(config)
        self.assertGreater(len(payload), 0)

    def test_sample_log_uniform_parameters_can_enforce_constraint(self):
        cases = sample_log_uniform_parameters(
            25,
            {
                "s0": (1e-6, 1e-2),
                "k": (1e-3, 1e1),
                "d0": (1e-8, 1e-3),
            },
            constraint=constraint_s0_gt_d0,
            random_state=42,
        )

        self.assertEqual(len(cases), 25)
        self.assertTrue(all(case["s0"] > case["d0"] for case in cases))


if __name__ == "__main__":
    unittest.main()
