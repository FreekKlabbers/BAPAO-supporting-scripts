"""Likelihood terms for Bayesian parameter inference.

Defines the protocol for likelihood evaluation and provides implementations
for profile-based observations (1D coverage profiles) and scalar Gaussian
observations. Supports parameter transformations and custom predictors.

Key Classes:
  LikelihoodTerm: Protocol for likelihood evaluation
  ProfileObservation: For 1D coverage profile data
  GaussianObservation: For scalar observables
  ScaleParameterTransform: Parameter scaling transformation

Key Functions:
  coerce_likelihood_term: Convert mappings to likelihood terms
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

ParameterBatch = dict[str, np.ndarray]
Transform = Callable[[ParameterBatch], Mapping[str, object]]
Predictor = Callable[[object, ParameterBatch], object]


class LikelihoodTerm(Protocol):
    """Protocol for likelihood evaluation in MCMC inference.

    Objects implementing this protocol can be used as likelihood terms in
    Bayesian inference. Requires vectorized evaluation across walker ensemble.
    """

    def log_likelihood_vectorized(self, model, params: ParameterBatch) -> np.ndarray:
        """Compute log-likelihood for parameter ensemble.

        Parameters
        ----------
        model : object
            Surrogate or physics model with evaluate() method.
        params : dict[str, np.ndarray]
            Parameter batch with shape (n_walkers,) per parameter.

        Returns
        -------
        np.ndarray
            Log-likelihood values, shape (n_walkers,).
        """
        ...

    @property
    def num_observations(self) -> int:
        """Number of independent datapoints in observation.

        Returns
        -------
        int
            Count of observations used in likelihood calculation.
        """
        ...

    def summary(self) -> dict[str, object]:
        """Return summary metadata about observation.

        Returns
        -------
        dict[str, object]
            Dictionary with observation type, name, and configuration info.
        """
        ...


def _num_walkers(params: ParameterBatch) -> int:
    """Return the number of walkers in a parameter batch.

    Parameters
    ----------
    params : dict[str, np.ndarray]
        Parameter batch with one (n_walkers,) array per parameter.

    Returns
    -------
    int
        Number of walkers.

    Raises
    ------
    ValueError
        If the batch is empty.
    """
    if not params:
        raise ValueError(
            "Parameter batch is empty, cannot infer the number of walkers."
        )
    return max(np.atleast_1d(np.asarray(value)).shape[0] for value in params.values())


def _broadcast_prediction(prediction, n_observed: int, n_walkers: int) -> np.ndarray:
    """Reshape a prediction to one row per walker and one column per observation.

    Accepted shapes are (n_walkers, n_observed), (n_walkers,) when n_observed is 1,
    and a prediction shared by all walkers: a scalar or (n_observed,).

    Parameters
    ----------
    prediction : array-like
        Model or predictor output.
    n_observed : int
        Number of observed values the prediction is compared with.
    n_walkers : int
        Number of walkers in the parameter batch.

    Returns
    -------
    np.ndarray
        Prediction of shape (n_walkers, n_observed).

    Raises
    ------
    ValueError
        If the prediction shape fits none of the accepted shapes.
    """
    pred = np.asarray(prediction, dtype=float)

    # the walker count must be passed in: inferring it from the prediction shape
    # cannot tell (n_walkers,) for one observable apart from (n_observed,) for a
    # single walker
    if (
        pred.ndim > 0
        and pred.shape[0] == n_walkers
        and pred.size == n_walkers * n_observed
    ):
        return pred.reshape(n_walkers, n_observed)
    if pred.size == n_observed:
        return np.broadcast_to(pred.reshape(1, n_observed), (n_walkers, n_observed))
    raise ValueError(
        f"Prediction has shape {pred.shape}, expected ({n_walkers}, {n_observed}), "
        f"({n_observed},) or a scalar for {n_walkers} walkers and {n_observed} "
        "observations."
    )


def _flatten_observed(value) -> np.ndarray:
    """Flatten observation value to 1D array.

    Handles scalar and array-like observations, converting to flattened float array.

    Parameters
    ----------
    value : array-like
        Observation value (scalar, 1D, or multidimensional).

    Returns
    -------
    np.ndarray
        Flattened 1D array.
    """
    observed = np.asarray(value, dtype=float)
    if observed.ndim == 0:
        observed = observed.reshape(1)
    return observed.reshape(-1)


def _apply_transform(
    params: ParameterBatch, transform: Transform | None
) -> ParameterBatch:
    """Apply optional parameter transformation.

    If transform is provided, applies it to parameters and updates the batch.
    Useful for dose scaling, unit conversions, or derived parameters.

    Parameters
    ----------
    params : dict[str, np.ndarray]
        Parameter batch.
    transform : callable or None
        Transformation function taking params dict, returning updated params dict.

    Returns
    -------
    dict[str, np.ndarray]
        Updated parameter batch (original if no transform).
    """
    updated = dict(params)
    if transform is None:
        return updated

    for name, value in transform(dict(params)).items():
        updated[name] = np.asarray(value, dtype=float)
    return updated


@dataclass
class ProfileObservation:
    """Coverage profile observation for likelihood evaluation.

    Represents a 1D spatial profile (e.g., ALD film thickness vs depth).
    Supports custom predictors and parameter transformations.

    Attributes
    ----------
    xi_obs : np.ndarray
        Spatial points (normalized depth), shape (N,).
    theta_obs : np.ndarray
        Observed coverage/thickness, shape (N,).
    theta_sigma : float or np.ndarray
        Observation noise level(s).
    transform : callable, optional
        Parameter transformation applied before prediction.
    predictor : callable, optional
        Custom prediction function. If None, uses model.evaluate().
    name : str, optional
        Name/label for observation (e.g., 'profile_1').

    Examples
    --------
    >>> import numpy as np
    >>> xi = np.linspace(0, 1, 50)
    >>> theta = 0.5 * xi
    >>> sigma = 0.05
    >>> obs = ProfileObservation(xi_obs=xi, theta_obs=theta, theta_sigma=sigma)
    """

    xi_obs: object
    theta_obs: object
    theta_sigma: object
    transform: Transform | None = None
    predictor: Predictor | None = None
    name: str | None = None

    def __post_init__(self):
        self.xi_obs = np.asarray(self.xi_obs, dtype=float)
        self.theta_obs = np.asarray(self.theta_obs, dtype=float)
        self.theta_sigma = np.asarray(self.theta_sigma, dtype=float)

    @property
    def num_observations(self) -> int:
        return int(np.asarray(self.theta_obs).size)

    def log_likelihood_vectorized(self, model, params):
        obs_params = _apply_transform(params, self.transform)

        if self.predictor is None:
            _, prediction = model.evaluate(self.xi_obs, **obs_params)
        else:
            prediction = self.predictor(model, obs_params)

        observed = _flatten_observed(self.theta_obs)
        prediction = _broadcast_prediction(
            prediction, observed.size, _num_walkers(obs_params)
        )

        if not np.all(np.isfinite(prediction)):
            return np.full(prediction.shape[0], -np.inf)

        sigma = _flatten_observed(self.theta_sigma)

        if np.any(sigma <= 0) or not np.all(np.isfinite(sigma)):
            return np.full(prediction.shape[0], -np.inf)

        sigma2 = sigma**2

        resid = prediction - observed.reshape(1, -1)

        term = resid**2 / sigma2
        if not np.all(np.isfinite(term)):
            return np.full(prediction.shape[0], -np.inf)

        return -0.5 * np.sum(term + np.log(2 * np.pi * sigma2), axis=1)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "profile",
            "name": self.name or "profile",
            "num_observations": self.num_observations,
            "has_transform": self.transform is not None,
            "transform": type(self.transform).__name__
            if self.transform is not None
            else None,
            "uses_custom_predictor": self.predictor is not None,
        }


@dataclass
class GaussianObservation:
    """Scalar Gaussian likelihood observation.

    Represents a single or multiple scalar observables with Gaussian error model.
    Requires explicit predictor function (unlike ProfileObservation).

    Attributes
    ----------
    observed : float or np.ndarray
        Observed value(s).
    sigma : float or np.ndarray
        Noise standard deviation(s).
    predictor : callable
        Function computing prediction from model: predictor(model, params) -> value.
    transform : callable, optional
        Parameter transformation applied before prediction.
    name : str, optional
        Name/label for observation.

    Examples
    --------
    >>> obs = GaussianObservation(
    ...     observed=5.0,
    ...     sigma=0.1,
    ...     predictor=lambda model, params: params['s0'] * params['k'],
    ...     name='growth_rate'
    ... )
    """

    observed: object
    sigma: object
    predictor: Predictor
    transform: Transform | None = None
    name: str | None = None

    def __post_init__(self):
        self.observed = np.asarray(self.observed, dtype=float)
        self.sigma = np.asarray(self.sigma, dtype=float)

    @property
    def num_observations(self) -> int:
        return int(np.asarray(self.observed).size)

    def log_likelihood_vectorized(self, model, params: ParameterBatch) -> np.ndarray:
        obs_params = _apply_transform(params, self.transform)
        observed = _flatten_observed(self.observed)
        prediction = _broadcast_prediction(
            self.predictor(model, obs_params), observed.size, _num_walkers(obs_params)
        )
        sigma2 = _flatten_observed(self.sigma) ** 2
        resid = prediction - observed.reshape(1, -1)
        return -0.5 * np.sum((resid**2 / sigma2) + np.log(2 * np.pi * sigma2), axis=1)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "gaussian",
            "name": self.name or "gaussian",
            "num_observations": self.num_observations,
            "has_transform": self.transform is not None,
            "transform": type(self.transform).__name__
            if self.transform is not None
            else None,
            "uses_custom_predictor": True,
        }


@dataclass(frozen=True)
class ScaleParameterTransform:
    """Parameter scaling transformation for multi-condition observations.

    Applies a scalar factor to a parameter (e.g., dose scaling in paired profiles).
    Useful for linking observations that share parameters but at different scales.

    Attributes
    ----------
    parameter : str
        Parameter name to scale (e.g., 'k' for dose).
    factor : float
        Multiplicative factor to apply.

    Examples
    --------
    >>> transform = ScaleParameterTransform(parameter='k', factor=2.0)
    >>> result = transform({'k': np.array([100.0]), 's0': np.array([0.5])})
    >>> result  # doctest: +SKIP
    {'k': array([200.])}
    """

    parameter: str
    factor: float

    def __call__(self, params: ParameterBatch) -> Mapping[str, object]:
        """Apply scaling to specified parameter.

        Parameters
        ----------
        params : dict[str, np.ndarray]
            Parameter batch.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary with scaled parameter value only.
        """
        return {self.parameter: params[self.parameter] * self.factor}


def coerce_likelihood_term(observation) -> LikelihoodTerm:
    """Convert observation mapping or object to LikelihoodTerm.

    Accepts either objects implementing the LikelihoodTerm protocol or
    mappings with profile observation keys, converting the latter to
    ProfileObservation instances.

    Parameters
    ----------
    observation : LikelihoodTerm, dict, or Mapping
        Either a LikelihoodTerm-compatible object or mapping with keys:
        'xi_obs', 'theta_obs', 'theta_sigma' (required), plus optionally
        'transform', 'predictor', 'name'.

    Returns
    -------
    LikelihoodTerm
        Likelihood term object ready for MCMC inference.

    Raises
    ------
    TypeError
        If observation type not recognized.
    ValueError
        If observation mapping missing required keys.

    Examples
    --------
    >>> obs_dict = {
    ...     'xi_obs': np.linspace(0, 1, 50),
    ...     'theta_obs': np.ones(50) * 0.5,
    ...     'theta_sigma': 0.05
    ... }
    >>> term = coerce_likelihood_term(obs_dict)  # doctest: +SKIP
    """
    if hasattr(observation, "log_likelihood_vectorized") and hasattr(
        observation, "num_observations"
    ):
        return observation

    if not isinstance(observation, Mapping):
        raise TypeError(
            "Observations must be mappings or likelihood-term objects with "
            "'log_likelihood_vectorized' and 'num_observations'."
        )

    if {"xi_obs", "theta_obs", "theta_sigma"}.issubset(observation):
        return ProfileObservation(
            xi_obs=observation["xi_obs"],
            theta_obs=observation["theta_obs"],
            theta_sigma=observation["theta_sigma"],
            transform=observation.get("transform"),
            predictor=observation.get("predictor"),
            name=observation.get("name"),
        )

    raise ValueError(
        "Unsupported observation mapping. Expected profile observation keys."
    )
