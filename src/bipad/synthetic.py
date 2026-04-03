from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from bipad.likelihoods import ProfileObservation, ScaleParameterTransform
from bipad.parameters import resolve_config_param_names, validate_config
from bipad.physics import PhysicsModel


def _rng(random_state=None) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _truth_params_for_config(
    config: Mapping[str, object],
    true_params: Mapping[str, float],
) -> dict[str, float]:
    required = resolve_config_param_names(config)
    missing = [name for name in required if name not in true_params]
    if missing:
        raise ValueError(f"Missing true parameters for synthetic generation: {missing}")
    return {name: float(true_params[name]) for name in required}


def generate_synthetic_profile_case(
    *,
    config: Mapping[str, object],
    true_params: Mapping[str, float],
    xi_obs,
    sigma_noise: float | Sequence[float],
    AR: int = 1000,
    random_state=None,
    metadata: Mapping[str, object] | None = None,
):
    config = validate_config(config)
    true_values = _truth_params_for_config(config, true_params)
    xi_obs = np.asarray(xi_obs, dtype=float)
    physics_model = PhysicsModel(AR=AR)
    rng = _rng(random_state)

    _, theta_true = physics_model.evaluate(xi_obs, **true_values)
    sigma = np.asarray(sigma_noise, dtype=float)
    theta_obs = theta_true + rng.normal(0.0, sigma, size=len(xi_obs))

    return {
        "config": config,
        "observations": [
            ProfileObservation(
                xi_obs=xi_obs,
                theta_obs=theta_obs,
                theta_sigma=sigma,
                name="profile_1",
            )
        ],
        "true_params": true_values,
        "truth_profiles": [
            {
                "name": "profile_1",
                "xi_obs": xi_obs,
                "theta_true": np.asarray(theta_true, dtype=float),
                "theta_obs": np.asarray(theta_obs, dtype=float),
            }
        ],
        "metadata": dict(metadata or {}),
    }


def generate_synthetic_paired_profile_case(
    *,
    config: Mapping[str, object],
    true_params: Mapping[str, float],
    xi_obs,
    dose_ratio: float,
    sigma_noise: float | Sequence[float],
    AR: int = 1000,
    random_state=None,
    metadata: Mapping[str, object] | None = None,
):
    config = validate_config(config)
    true_values = _truth_params_for_config(config, true_params)
    xi_obs = np.asarray(xi_obs, dtype=float)
    physics_model = PhysicsModel(AR=AR)
    rng = _rng(random_state)

    if isinstance(sigma_noise, Sequence) and not isinstance(sigma_noise, (str, bytes)):
        sigma1, sigma2 = sigma_noise
    else:
        sigma1 = sigma2 = sigma_noise

    params_1 = dict(true_values)
    params_2 = dict(true_values)
    params_2["k"] = params_1["k"] * dose_ratio

    _, theta_true_1 = physics_model.evaluate(xi_obs, **params_1)
    _, theta_true_2 = physics_model.evaluate(xi_obs, **params_2)

    theta_obs_1 = theta_true_1 + rng.normal(0.0, sigma1, size=len(xi_obs))
    theta_obs_2 = theta_true_2 + rng.normal(0.0, sigma2, size=len(xi_obs))

    return {
        "config": config,
        "observations": [
            ProfileObservation(
                xi_obs=xi_obs,
                theta_obs=theta_obs_1,
                theta_sigma=sigma1,
                name="profile_1",
            ),
            ProfileObservation(
                xi_obs=xi_obs,
                theta_obs=theta_obs_2,
                theta_sigma=sigma2,
                transform=ScaleParameterTransform(parameter="k", factor=dose_ratio),
                name="profile_2",
            ),
        ],
        "true_params": true_values,
        "truth_profiles": [
            {
                "name": "profile_1",
                "xi_obs": xi_obs,
                "theta_true": np.asarray(theta_true_1, dtype=float),
                "theta_obs": np.asarray(theta_obs_1, dtype=float),
            },
            {
                "name": "profile_2",
                "xi_obs": xi_obs,
                "theta_true": np.asarray(theta_true_2, dtype=float),
                "theta_obs": np.asarray(theta_obs_2, dtype=float),
            },
        ],
        "metadata": {"dose_ratio": dose_ratio, **dict(metadata or {})},
    }
