import unittest

import numpy as np

from bipad.mcmc import log_likelihood_vectorized, log_prior_vectorized, unpack_theta
from bipad.presets import make_config, paired_profile_observations


class DummyModel:
    def evaluate(self, xi, **params):
        xi = np.asarray(xi, dtype=float)
        n_walkers = len(np.atleast_1d(next(iter(params.values()))))
        prediction = np.zeros((n_walkers, len(xi)))
        prediction += np.atleast_2d(xi)

        for name, value in params.items():
            scale = 0.1 if name == "k" else 1.0
            prediction += np.asarray(value, dtype=float).reshape(-1, 1) * scale

        if n_walkers == 1:
            return xi, prediction[0]
        return xi, prediction


class MCMCTests(unittest.TestCase):
    def test_unpack_theta_uses_config_order(self):
        theta_batch = np.log10(np.array([[1e-4, 1e-2, 1e-6]]))
        params = unpack_theta(theta_batch, ["s0", "k", "d0"])
        self.assertAlmostEqual(params["s0"][0], 1e-4)
        self.assertAlmostEqual(params["k"][0], 1e-2)
        self.assertAlmostEqual(params["d0"][0], 1e-6)

    def test_log_prior_respects_constraint(self):
        config = make_config(
            names=["s0", "k", "d0"],
            bounds={
                "s0": (1e-6, 1e-1),
                "k": (1e-3, 1e2),
                "d0": (1e-8, 1e-2),
            },
            constraint=lambda p: p["s0"] > p["d0"],
        )
        theta_batch = np.log10(
            np.array(
                [
                    [1e-4, 1e-1, 1e-6],
                    [1e-5, 1e-1, 1e-4],
                ]
            )
        )
        lp = log_prior_vectorized(theta_batch, config)
        self.assertTrue(np.isfinite(lp[0]))
        self.assertEqual(lp[1], -np.inf)

    def test_paired_likelihood_supports_parameter_transforms(self):
        config = make_config(
            names=["s0", "k", "r"],
            bounds={
                "s0": (1e-6, 1e-1),
                "k": (1e-3, 1e2),
                "r": (1e-12, 1e-3),
            },
        )
        model = DummyModel()
        theta_batch = np.log10(np.array([[1e-4, 2e-1, 1e-6]]))
        xi_obs = np.linspace(0.0, 1.0, 5)

        observations = paired_profile_observations(
            xi_obs=xi_obs,
            profiles_obs=(
                model.evaluate(xi_obs, s0=np.array([1e-4]), k=np.array([2e-1]), r=np.array([1e-6]))[
                    1
                ],
                model.evaluate(xi_obs, s0=np.array([1e-4]), k=np.array([4e-1]), r=np.array([1e-6]))[
                    1
                ],
            ),
            sigma_profiles=0.05,
            dose_ratio=2.0,
        )

        ll = log_likelihood_vectorized(theta_batch, model, observations, config)
        self.assertTrue(np.isfinite(ll[0]))


if __name__ == "__main__":
    unittest.main()
