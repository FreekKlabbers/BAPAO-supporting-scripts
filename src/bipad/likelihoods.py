from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

import numpy as np

ParameterBatch = dict[str, np.ndarray]
Transform = Callable[[ParameterBatch], Mapping[str, object]]
Predictor = Callable[[object, ParameterBatch], object]


class LikelihoodTerm(Protocol):
    def log_likelihood_vectorized(self, model, params: ParameterBatch) -> np.ndarray:
        ...

    @property
    def num_observations(self) -> int:
        ...

    def summary(self) -> dict[str, object]:
        ...


def _broadcast_prediction(prediction, observed) -> np.ndarray:
    observed = np.asarray(observed, dtype=float)
    pred = np.asarray(prediction, dtype=float)

    if observed.ndim == 0:
        observed = observed.reshape(1)

    if pred.ndim == observed.ndim:
        pred = np.atleast_2d(pred)
    elif pred.ndim == observed.ndim + 1:
        pass
    else:
        pred = np.atleast_2d(pred.reshape(pred.shape[0], -1))

    return pred.reshape(pred.shape[0], -1)


def _flatten_observed(value) -> np.ndarray:
    observed = np.asarray(value, dtype=float)
    if observed.ndim == 0:
        observed = observed.reshape(1)
    return observed.reshape(-1)


def _apply_transform(params: ParameterBatch, transform: Transform | None) -> ParameterBatch:
    updated = dict(params)
    if transform is None:
        return updated

    for name, value in transform(dict(params)).items():
        updated[name] = np.asarray(value, dtype=float)
    return updated


@dataclass
class ProfileObservation:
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

    def log_likelihood_vectorized(self, model, params: ParameterBatch) -> np.ndarray:
        obs_params = _apply_transform(params, self.transform)
        if self.predictor is None:
            _, prediction = model.evaluate(self.xi_obs, **obs_params)
        else:
            prediction = self.predictor(model, obs_params)

        prediction = _broadcast_prediction(prediction, self.theta_obs)
        observed = _flatten_observed(self.theta_obs)
        sigma2 = _flatten_observed(self.theta_sigma) ** 2
        resid = prediction - observed.reshape(1, -1)
        return -0.5 * np.sum((resid**2 / sigma2) + np.log(2 * np.pi * sigma2), axis=1)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "profile",
            "name": self.name or "profile",
            "num_observations": self.num_observations,
            "has_transform": self.transform is not None,
            "transform": type(self.transform).__name__ if self.transform is not None else None,
            "uses_custom_predictor": self.predictor is not None,
        }


@dataclass
class GaussianObservation:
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
        prediction = self.predictor(model, obs_params)
        prediction = _broadcast_prediction(prediction, self.observed)
        observed = _flatten_observed(self.observed)
        sigma2 = _flatten_observed(self.sigma) ** 2
        resid = prediction - observed.reshape(1, -1)
        return -0.5 * np.sum((resid**2 / sigma2) + np.log(2 * np.pi * sigma2), axis=1)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "gaussian",
            "name": self.name or "gaussian",
            "num_observations": self.num_observations,
            "has_transform": self.transform is not None,
            "transform": type(self.transform).__name__ if self.transform is not None else None,
            "uses_custom_predictor": True,
        }


@dataclass(frozen=True)
class ScaleParameterTransform:
    parameter: str
    factor: float

    def __call__(self, params: ParameterBatch) -> Mapping[str, object]:
        return {self.parameter: params[self.parameter] * self.factor}


def coerce_likelihood_term(observation) -> LikelihoodTerm:
    if hasattr(observation, "log_likelihood_vectorized") and hasattr(observation, "num_observations"):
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

    raise ValueError("Unsupported observation mapping. Expected profile observation keys.")
