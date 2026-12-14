"""Synthetic test case generation for model validation.

This module provides utilities for generating synthetic datasets from physics
models, useful for validating inference methods and testing parameter recovery.
Supports single profiles and multiple observations collected at different doses.

Key Functions:
  generate_synthetic_profile_case: Create single synthetic profile with noise
  generate_synthetic_multidose_profile_case: Create multi-profile dose series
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

    Checks that all parameters demanded by the config are present either in the
    supplied true_params dict or in config["fixed_params"], then extracts and
    converts them to float.

    Parameters
    ----------
    config : Mapping[str, object]
        Configuration dict with 'names' and optional 'fixed_params'.
    true_params : Mapping[str, float]
        Dictionary of parameter values (true ground truth for free parameters).

    Returns
    -------
    dict[str, float]
        Dictionary with required parameter names mapped to float values.

    Raises
    ------
    ValueError
        If any required parameters are missing from both true_params and
        config["fixed_params"].

    Examples
    --------
    >>> config = {'names': ['d0', 's0'], 'fixed_params': {}}
    >>> true = {'d0': 1.0, 's0': 0.8}
    >>> params = _truth_params_for_config(config, true)
    >>> params == {'d0': 1.0, 's0': 0.8}
    True
    """
    required = resolve_config_param_names(config)
    fixed_params = config.get("fixed_params", {})
    if not isinstance(fixed_params, Mapping):
        raise TypeError("Config 'fixed_params' must be a mapping when provided.")

    missing = [
        name
        for name in required
        if name not in true_params and name not in fixed_params
    ]
    if missing:
        raise ValueError(f"Missing true parameters for synthetic generation: {missing}")
    return {
        name: float(true_params[name] if name in true_params else fixed_params[name])
        for name in required
    }


def _coerce_profile_sequence(
    values,
    n_profiles: int,
    *,
    dtype=float,
    allow_ndarray_sequence: bool = False,
) -> list[np.ndarray]:
    """Broadcast scalar or per-profile values to a list of arrays."""
    if (
        allow_ndarray_sequence
        and isinstance(values, np.ndarray)
        and values.ndim == 1
        and values.size == n_profiles
    ):
        return [np.asarray(item, dtype=dtype) for item in values.tolist()]
    if isinstance(values, Sequence) and not isinstance(
        values, (str, bytes, np.ndarray)
    ):
        items = list(values)
        if len(items) != n_profiles:
            raise ValueError(
                f"Expected {n_profiles} profile entries, received {len(items)}."
            )
        return [np.asarray(item, dtype=dtype) for item in items]
    return [np.asarray(values, dtype=dtype) for _ in range(n_profiles)]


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
    return generate_synthetic_multidose_profile_case(
        config=config,
        true_params=true_params,
        xi_obs=xi_obs,
        dose_ratios=[1.0],
        sigma_noise=sigma_noise,
        AR=AR,
        physics_grid_size=physics_grid_size,
        random_state=random_state,
        metadata=metadata,
    )


def generate_synthetic_multidose_profile_case(
    *,
    config: Mapping[str, object],
    true_params: Mapping[str, float],
    xi_obs,
    dose_ratios: Sequence[float],
    sigma_noise: float | Sequence[float] | Sequence[Sequence[float]],
    AR: int = 1000,
    physics_grid_size: int = 1000,
    random_state=None,
    metadata: Mapping[str, object] | None = None,
):
    """Generate synthetic multi-profile test case across a dose series.

    Creates one or more synthetic profiles evaluated at dose multipliers
    relative to the base ``k`` value supplied through the configuration/truth.
    The first observation is treated as the reference profile; subsequent
    observations are linked back to it using ``ScaleParameterTransform``.

    Parameters
    ----------
    config : Mapping[str, object]
        MCMC configuration dict with parameter names and bounds.
    true_params : Mapping[str, float]
        Ground truth parameter values for free parameters.
    xi_obs : array-like or Sequence[array-like]
        Observation grid shared across profiles, or one grid per profile.
    dose_ratios : Sequence[float]
        Multipliers applied to the base ``k`` value for each synthetic profile.
        Use ``[1.0]`` for a single profile, ``[1.0, 10.0]`` for a paired case,
        etc.
    sigma_noise : float or sequence
        Observation noise for each profile. A scalar is broadcast to all
        profiles. A sequence must match ``dose_ratios``.
    AR : int, optional
        Aspect ratio for physics model. Default 1000.
    physics_grid_size : int, optional
        Grid points for finite difference solver. Default 1000.
    random_state : int or Generator, optional
        Random seed or generator for reproducibility.
    metadata : Mapping[str, object], optional
        Additional metadata (dose ratios and observation count are appended).

    Returns
    -------
    dict[str, object]
        Inference case dict with one ProfileObservation per requested dose.
    """
    config = validate_config(config)
    true_values = _truth_params_for_config(config, true_params)
    dose_ratios = [float(value) for value in dose_ratios]
    if not dose_ratios:
        raise ValueError("At least one dose ratio must be provided.")
    if any(value <= 0 for value in dose_ratios):
        raise ValueError("Dose ratios must be strictly positive.")

    xi_profiles = _coerce_profile_sequence(xi_obs, len(dose_ratios))
    sigma_profiles = _coerce_profile_sequence(
        sigma_noise,
        len(dose_ratios),
        allow_ndarray_sequence=True,
    )
    physics_model = PhysicsModel(AR=AR, N=physics_grid_size)
    rng = _rng(random_state)

    observations = []
    truth_profiles = []
    for index, (xi_profile, sigma_profile, dose_ratio) in enumerate(
        zip(xi_profiles, sigma_profiles, dose_ratios, strict=True),
        start=1,
    ):
        params = dict(true_values)
        params["k"] = true_values["k"] * dose_ratio

        _, theta_true = physics_model.evaluate(xi_profile, **params)
        theta_obs = theta_true + rng.normal(0.0, sigma_profile, size=len(xi_profile))

        transform = None
        if index > 1:
            transform = ScaleParameterTransform(parameter="k", factor=dose_ratio)

        observations.append(
            ProfileObservation(
                xi_obs=xi_profile,
                theta_obs=theta_obs,
                theta_sigma=sigma_profile,
                transform=transform,
                name=f"profile_{index}",
            )
        )
        truth_profiles.append(
            {
                "name": f"profile_{index}",
                "xi_obs": np.asarray(xi_profile, dtype=float),
                "theta_true": np.asarray(theta_true, dtype=float),
                "theta_obs": np.asarray(theta_obs, dtype=float),
                "dose_ratio": dose_ratio,
            }
        )

    return {
        "config": config,
        "observations": observations,
        "true_params": true_values,
        "truth_profiles": truth_profiles,
        "metadata": {
            "dose_ratios": tuple(dose_ratios),
            "observation_count": len(dose_ratios),
            **dict(metadata or {}),
        },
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
    synthetic_case = generate_synthetic_multidose_profile_case(
        config=config,
        true_params=true_params,
        xi_obs=xi_obs,
        dose_ratios=[1.0, dose_ratio],
        sigma_noise=sigma_noise,
        AR=AR,
        physics_grid_size=physics_grid_size,
        random_state=random_state,
        metadata=metadata,
    )
    synthetic_case["metadata"]["dose_ratio"] = float(dose_ratio)
    return synthetic_case
