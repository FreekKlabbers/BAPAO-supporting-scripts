import unittest

import numpy as np

from bipad.batch import (
    DEFAULT_VALIDATION_BOUNDS,
    PLASMA_VALIDATION_BOUNDS,
    build_synthetic_validation_cases,
    default_dose_ratios,
    make_parameter_combination_config,
    parse_parameter_combination,
    summarize_validation_sweep,
)
from bipad.synthetic import generate_synthetic_multidose_profile_case


class BatchFrameworkTests(unittest.TestCase):
    def test_parse_parameter_combination_accepts_user_and_dataset_styles(self):
        self.assertEqual(
            parse_parameter_combination("r d0 s0_CVD"), ("s0", "k", "r", "d0", "s_CVD")
        )
        self.assertEqual(
            parse_parameter_combination("r_d0_s0_CVD"), ("s0", "k", "r", "d0", "s_CVD")
        )
        self.assertEqual(parse_parameter_combination(""), ("s0", "k"))

    def test_make_parameter_combination_config_adds_default_constraint(self):
        config = make_parameter_combination_config(
            "d0 s0_CVD", DEFAULT_VALIDATION_BOUNDS
        )
        self.assertEqual(config["names"], ["s0", "k", "d0", "s_CVD"])
        self.assertIn("constraint", config)

    def test_default_dose_ratios_spans_requested_count(self):
        dose_ratios = default_dose_ratios(3, max_dose_ratio=9.0)
        self.assertEqual(len(dose_ratios), 3)
        self.assertAlmostEqual(dose_ratios[0], 1.0)
        self.assertAlmostEqual(dose_ratios[-1], 9.0)

    def test_generate_synthetic_multidose_profile_case_supports_three_profiles(self):
        config = make_parameter_combination_config("r", PLASMA_VALIDATION_BOUNDS)
        case = generate_synthetic_multidose_profile_case(
            config=config,
            true_params={"s0": 1e-4, "k": 2e-1, "r": 1e-5},
            xi_obs=np.linspace(0.0, 1.0, 12),
            dose_ratios=[1.0, 3.0, 9.0],
            sigma_noise=[0.01, 0.02, 0.03],
            physics_grid_size=40,
            random_state=42,
        )

        self.assertEqual(len(case["observations"]), 3)
        self.assertEqual(len(case["truth_profiles"]), 3)
        self.assertEqual(case["metadata"]["observation_count"], 3)
        self.assertEqual(case["truth_profiles"][2]["dose_ratio"], 9.0)
        self.assertIsNone(case["observations"][0].transform)
        self.assertEqual(case["observations"][1].transform.factor, 3.0)
        self.assertEqual(case["observations"][2].transform.factor, 9.0)

    def test_generate_synthetic_case_uses_fixed_k_from_config(self):
        config = make_parameter_combination_config(
            "r",
            PLASMA_VALIDATION_BOUNDS,
            fixed_params={"k": 5e-1},
        )
        case = generate_synthetic_multidose_profile_case(
            config=config,
            true_params={"s0": 1e-4, "r": 1e-5},
            xi_obs=np.linspace(0.0, 1.0, 8),
            dose_ratios=[1.0, 2.0],
            sigma_noise=0.01,
            physics_grid_size=30,
            random_state=7,
        )

        self.assertEqual(case["true_params"]["k"], 5e-1)
        self.assertEqual(len(case["observations"]), 2)

    def test_build_synthetic_validation_cases_expands_counts_and_tracking(self):
        cases = build_synthetic_validation_cases(
            parameter_combinations=["", "r d0"],
            n_cases_per_configuration=2,
            xi_obs=np.linspace(0.0, 1.0, 6),
            sigma_noise=0.01,
            observation_counts=(1, 3),
            nwalkers=8,
            nsteps=20,
            burn_frac=0.1,
            physics_grid_size=20,
            tracker_config={"experiment_name": "tests", "run_name_prefix": "batch"},
            random_state=11,
        )

        self.assertEqual(len(cases), 8)
        self.assertTrue(all("tracker_config" in case for case in cases))
        self.assertEqual(cases[0]["nwalkers"], 8)
        self.assertIn(cases[0]["metadata"]["parameter_combination"], {"base", "r_d0"})
        self.assertIn(cases[0]["metadata"]["observation_count"], {1, 3})

    def test_summarize_validation_sweep_groups_rows(self):
        summary = summarize_validation_sweep(
            [
                {
                    "parameter_combination": "base",
                    "observation_count": 1,
                    "bic": 10.0,
                    "runtime_seconds": 1.0,
                    "acceptance_fraction": 0.2,
                    "max_loglike": -4.0,
                    "s0_rel_err_%": 5.0,
                },
                {
                    "parameter_combination": "base",
                    "observation_count": 1,
                    "bic": 12.0,
                    "runtime_seconds": 3.0,
                    "acceptance_fraction": 0.4,
                    "max_loglike": -3.0,
                    "s0_rel_err_%": 7.0,
                },
                {
                    "parameter_combination": "r",
                    "observation_count": 2,
                    "bic": 8.0,
                    "runtime_seconds": 2.0,
                    "acceptance_fraction": 0.3,
                    "max_loglike": -2.0,
                    "s0_rel_err_%": 4.0,
                },
            ]
        )

        self.assertEqual(summary["overall"]["total_cases"], 3)
        self.assertEqual(len(summary["by_group"]), 2)
        self.assertAlmostEqual(summary["by_group"][0]["mean_bic"], 11.0)


if __name__ == "__main__":
    unittest.main()
