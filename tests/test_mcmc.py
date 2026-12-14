import sys
import unittest
from types import SimpleNamespace

import numpy as np

from bipad.mcmc import (
    log_likelihood_vectorized,
    log_prior_vectorized,
    observation_count,
    resolve_parameter_batch,
    run_mcmc,
    unpack_theta,
)
from bipad.presets import (
    gaussian_observation,
    make_config,
    paired_profile_observations,
    single_profile_observation,
)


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


class RecordingTracker:
    def __init__(self):
        self.started = False
        self.ended = False
        self.params = {}
        self.metrics = {}
        self.dict_artifacts = {}

    def start_run(self):
        self.started = True

    def end_run(self, status: str = "FINISHED"):
        self.ended = True
        self.status = status

    def log_params(self, params):
        self.params.update(params)

    def log_metrics(self, metrics, step=None):
        self.metrics.update(metrics)

    def log_dict(self, payload, artifact_file):
        self.dict_artifacts[artifact_file] = payload

    def log_text(self, text, artifact_file):
        self.dict_artifacts[artifact_file] = text


class FakeEnsembleSampler:
    def __init__(self, nwalkers, ndim, log_prob_fn, args=(), vectorize=False):
        self.nwalkers = nwalkers
        self.ndim = ndim
        self.log_prob_fn = log_prob_fn
        self.args = args
        self.vectorize = vectorize
        self.acceptance_fraction = np.full(nwalkers, 0.5)

    def run_mcmc(self, p0, nsteps, progress=True):
        chain = []
        log_prob = []
        for step in range(nsteps):
            positions = np.asarray(p0, dtype=float) + 0.01 * step
            chain.append(positions)
            log_prob.append(self.log_prob_fn(positions, *self.args))
        self._chain = np.asarray(chain)
        self._log_prob = np.asarray(log_prob)

    def get_autocorr_time(self, discard=0, c=1):
        raise RuntimeError("autocorr not available in fake sampler")

    def get_log_prob(self, discard=0, flat=False, thin=1):
        result = self._log_prob[discard::thin]
        if flat:
            return result.reshape(-1)
        return result

    def get_chain(self, discard=0, flat=False, thin=1):
        result = self._chain[discard::thin]
        if flat:
            return result.reshape(-1, self.ndim)
        return result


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
                model.evaluate(
                    xi_obs, s0=np.array([1e-4]), k=np.array([2e-1]), r=np.array([1e-6])
                )[1],
                model.evaluate(
                    xi_obs, s0=np.array([1e-4]), k=np.array([4e-1]), r=np.array([1e-6])
                )[1],
            ),
            sigma_profiles=0.05,
            dose_ratio=2.0,
        )

        ll = log_likelihood_vectorized(theta_batch, model, observations, config)
        self.assertTrue(np.isfinite(ll[0]))

    def test_fixed_parameters_are_merged_into_parameter_batch(self):
        config = make_config(
            names=["s0", "r"],
            fixed_params={"k": 2e-1},
            bounds={
                "s0": (1e-6, 1e-1),
                "r": (1e-12, 1e-3),
            },
        )
        theta_batch = np.log10(np.array([[1e-4, 1e-6], [2e-4, 2e-6]]))

        params = resolve_parameter_batch(theta_batch, config)
        np.testing.assert_allclose(params["k"], [2e-1, 2e-1])
        np.testing.assert_allclose(params["s0"], [1e-4, 2e-4])
        np.testing.assert_allclose(params["r"], [1e-6, 2e-6])

    def test_extra_gaussian_terms_can_be_added_to_profile_observations(self):
        model = DummyModel()
        config = make_config(
            names=["s0", "r"],
            fixed_params={"k": 2e-1},
            bounds={
                "s0": (1e-6, 1e-1),
                "r": (1e-12, 1e-3),
            },
        )
        theta_batch = np.log10(np.array([[1e-4, 1e-6]]))
        xi_obs = np.linspace(0.0, 1.0, 5)

        observations = [
            single_profile_observation(
                xi_obs,
                model.evaluate(
                    xi_obs, s0=np.array([1e-4]), k=np.array([2e-1]), r=np.array([1e-6])
                )[1],
                0.05,
            ),
            gaussian_observation(
                observed=np.array([1.01e-4]),
                sigma=np.array([1e-6]),
                predictor=lambda _model, params: params["s0"] + params["r"],
                name="sum_constraint",
            ),
        ]

        ll = log_likelihood_vectorized(theta_batch, model, observations, config)
        self.assertTrue(np.isfinite(ll[0]))
        self.assertEqual(observation_count(observations), 6)

    def test_run_mcmc_reports_bic_and_tracking(self):
        fake_emcee = SimpleNamespace(EnsembleSampler=FakeEnsembleSampler)
        tracker = RecordingTracker()
        model = DummyModel()
        config = make_config(
            names=["s0", "r"],
            fixed_params={"k": 2e-1},
            bounds={
                "s0": (1e-6, 1e-1),
                "r": (1e-12, 1e-3),
            },
        )
        xi_obs = np.linspace(0.0, 1.0, 5)
        observations = [
            single_profile_observation(
                xi_obs,
                model.evaluate(
                    xi_obs, s0=np.array([1e-4]), k=np.array([2e-1]), r=np.array([1e-6])
                )[1],
                0.05,
            ),
            gaussian_observation(
                observed=np.array([1.01e-4]),
                sigma=np.array([1e-6]),
                predictor=lambda _model, params: params["s0"] + params["r"],
                name="sum_constraint",
            ),
        ]
        init_theta_log = np.log10(
            np.array(
                [
                    [1e-4, 1e-6],
                    [2e-4, 2e-6],
                ]
            )
        )

        original_emcee = sys.modules.get("emcee")
        sys.modules["emcee"] = fake_emcee
        try:
            results = run_mcmc(
                model=model,
                config=config,
                observations=observations,
                nwalkers=2,
                nsteps=3,
                burn_frac=0.0,
                init_theta_log=init_theta_log,
                postprocess_batch_size=1,
                tracker=tracker,
            )
        finally:
            if original_emcee is None:
                del sys.modules["emcee"]
            else:
                sys.modules["emcee"] = original_emcee

        self.assertTrue(np.isfinite(results["bic"]))
        self.assertEqual(results["n_parameters"], 2)
        self.assertEqual(results["n_observations"], 6)
        self.assertEqual(results["fixed_params"]["k"], 2e-1)
        self.assertTrue(tracker.started)
        self.assertTrue(tracker.ended)
        self.assertIn("bic", tracker.metrics)
        self.assertEqual(tracker.metrics["postprocess_batch_size"], 1)
        self.assertIn("bipad_run_config.json", tracker.dict_artifacts)


if __name__ == "__main__":
    unittest.main()
