"""Synthetic test case generation for model validation.

This module provides utilities for generating synthetic datasets from physics
models, useful for validating inference methods and testing parameter recovery.
Supports single profiles and paired observations at different doses.

Key Functions:
  generate_synthetic_profile_case: Create single synthetic profile with noise
  generate_synthetic_paired_profile_case: Create paired profiles at different doses
  _rng: Standardize random state handling
  _truth_params_for_config: Validate and extract true parameters
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from bipad.likelihoods import ProfileObservation, ScaleParameterTransform
from bipad.parameters import resolve_config_param_names, validate_config
from bipad.physics import PhysicsModel


def _rng(random_state=None) -> np.random.Generator:
    """Convert random state to NumPy Generator object.

    Accepts various random state formats and normalizes to np.random.Generator.
    Enables consistent RNG handling across functions.

    Parameters
    ----------
    random_state : int, np.random.Generator, or None, optional
        Random seed or generator instance. If None, creates unseeded Generator.

    Returns
    -------
    np.random.Generator
        NumPy random generator instance.

    Examples
    --------
    >>> rng1 = _rng(42)  # Seeded
    >>> rng2 = _rng()    # Unseeded
    >>> rng3 = _rng(rng1)  # Pass through existing generator
    """
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _truth_params_for_config(
    config: Mapping[str, object],
    true_params: Mapping[str, float],
) -> dict[str, float]:
    """Extract and validate true parameters required by configuration.

    Checks that all parameters demanded by the config are present in the
    true_params dict, then extracts and converts them to float.

    Parameters
    ----------
    config : Mapping[str, object]
        Configuration dict with 'names' and optional 'fixed_params'.
    true_params : Mapping[str, float]
        Dictionary of parameter values (true ground truth).

    Returns
    -------
    dict[str, float]
        Dictionary with required parameter names mapped to float values.

    Raises
    ------
    ValueError
        If any required parameters are missing from true_params.

    Examples
    --------
    >>> config = {'names': ['d0', 's0'], 'fixed_params': {}}
    >>> true = {'d0': 1.0, 's0': 0.8}
    >>> params = _truth_params_for_config(config, true)
    >>> params == {'d0': 1.0, 's0': 0.8}
    True
    """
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
    physics_grid_size: int = 1000,
    random_state=None,
    metadata: Mapping[str, object] | None = None,
):
    """Generate synthetic single-profile test case from physics model.

    Evaluates the physics model at true parameters to generate coverage
    profile, adds Gaussian noise, and packages as a complete inference case
    with observations, config, and ground truth.

    Parameters
    ----------
    config : Mapping[str, object]
        MCMC configuration dict with parameter names and bounds.
    true_params : Mapping[str, float]
        Ground truth parameter values (must cover all required parameters).
    xi_obs : array-like
        Normalized depth points for observation, shape (N,), values in [0, 1].
    sigma_noise : float or Sequence[float]
        Observation noise standard deviation(s). If scalar, applied to all
        points. If sequence, broadcast to observation points.
    AR : int, optional
        Aspect ratio for physics model. Default 1000.
    physics_grid_size : int, optional
        Grid points for finite difference solver. Default 1000.
    random_state : int or Generator, optional
        Random seed or generator for reproducibility.
    metadata : Mapping[str, object], optional
        Additional metadata to attach to case.

    Returns
    -------
    dict[str, object]
        Complete inference case dict with keys: config, observations,
        true_params, truth_profiles, metadata.

    Raises
    ------
    ValueError
        If true_params missing required parameters for config.

    Examples
    --------
    >>> config = {'names': ['d0', 's0'], 'fixed_params': {'k': 100}}
    >>> case = generate_synthetic_profile_case(
    ...     config=config,
    ...     true_params={'d0': 1.0, 's0': 0.8},
    ...     xi_obs=np.linspace(0, 1, 50),
    ...     sigma_noise=0.05,
    ...     random_state=42
    ... )
    >>> 'observations' in case and 'true_params' in case
    True
    """
    config = validate_config(config)
    true_values = _truth_params_for_config(config, true_params)
    xi_obs = np.asarray(xi_obs, dtype=float)
    physics_model = PhysicsModel(AR=AR, N=physics_grid_size)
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
    physics_grid_size: int = 1000,
    random_state=None,
    metadata: Mapping[str, object] | None = None,
):
    """Generate synthetic paired-profile test case at different doses.

    Creates two synthetic profiles evaluated at different doses (dose_ratio
    parameter) to simulate multi-condition observations. Uses dose scaling
    transform to link observations. Useful for testing parameter identifiability
    improvements from multi-condition data.

    Parameters
    ----------
    config : Mapping[str, object]
        MCMC configuration dict with parameter names and bounds.
    true_params : Mapping[str, float]
        Ground truth parameter values (must cover all required parameters).
    xi_obs : array-like
        Normalized depth points for observations, shape (N,), values in [0, 1].
    dose_ratio : float
        Dose ratio between second and first profiles (k2 = k1 * dose_ratio).
    sigma_noise : float or Sequence[float]
        Observation noise standard deviation(s). If sequence of 2 values,
        applied separately to each profile. If scalar, used for both.
    AR : int, optional
        Aspect ratio for physics model. Default 1000.
    physics_grid_size : int, optional
        Grid points for finite difference solver. Default 1000.
    random_state : int or Generator, optional
        Random seed or generator for reproducibility.
    metadata : Mapping[str, object], optional
        Additional metadata (dose_ratio automatically added).

    Returns
    -------
    dict[str, object]
        Inference case dict with two ProfileObservation entries where the
        second uses ScaleParameterTransform to relate doses.

    Raises
    ------
    ValueError
        If true_params missing required parameters for config.

    Examples
    --------
    >>> config = {'names': ['d0', 's0'], 'fixed_params': {'k': 100}}
    >>> case = generate_synthetic_paired_profile_case(
    ...     config=config,
    ...     true_params={'d0': 1.0, 's0': 0.8},
    ...     xi_obs=np.linspace(0, 1, 50),
    ...     dose_ratio=2.0,
    ...     sigma_noise=0.05,
    ...     random_state=42
    ... )
    >>> len(case['observations'])
    2
    """
    config = validate_config(config)
    true_values = _truth_params_for_config(config, true_params)
    xi_obs = np.asarray(xi_obs, dtype=float)
    physics_model = PhysicsModel(AR=AR, N=physics_grid_size)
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
