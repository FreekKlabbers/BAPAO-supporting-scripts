import tempfile
import unittest

import numpy as np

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
        self.assertIn("s0_rel_err_%", row)
        self.assertIn("k_rel_err_%", row)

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


if __name__ == "__main__":
    unittest.main()
