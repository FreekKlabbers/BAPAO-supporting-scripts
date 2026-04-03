from __future__ import annotations

from collections.abc import Mapping, Sequence

from bipad.likelihoods import GaussianObservation, ProfileObservation, ScaleParameterTransform
from bipad.parameters import validate_config


def make_config(
    *,
    names: Sequence[str],
    bounds: Mapping[str, tuple[float, float]],
    fixed_params: Mapping[str, float] | None = None,
    constraint=None,
) -> dict[str, object]:
    config: dict[str, object] = {
        "names": list(names),
        "bounds": dict(bounds),
        "fixed_params": dict(fixed_params or {}),
    }
    if constraint is not None:
        config["constraint"] = constraint
    return validate_config(config)


def single_profile_observation(xi_obs, theta_obs, theta_sigma):
    return ProfileObservation(xi_obs=xi_obs, theta_obs=theta_obs, theta_sigma=theta_sigma)


def gaussian_observation(observed, sigma, predictor, *, transform=None, name: str | None = None):
    return GaussianObservation(
        observed=observed,
        sigma=sigma,
        predictor=predictor,
        transform=transform,
        name=name,
    )


def paired_profile_observations(
    *,
    xi_obs,
    profiles_obs,
    sigma_profiles,
    dose_ratio: float,
):
    if isinstance(sigma_profiles, (list, tuple)):
        sigma1, sigma2 = sigma_profiles
    else:
        sigma1 = sigma2 = sigma_profiles

    if isinstance(xi_obs, (list, tuple)):
        xi_1, xi_2 = xi_obs
    else:
        xi_1 = xi_2 = xi_obs

    return [
        single_profile_observation(xi_1, profiles_obs[0], sigma1),
        ProfileObservation(
            xi_obs=xi_2,
            theta_obs=profiles_obs[1],
            theta_sigma=sigma2,
            transform=ScaleParameterTransform(parameter="k", factor=dose_ratio),
            name="paired_profile_scaled_dose",
        ),
    ]


def thermal_config(bounds: Mapping[str, tuple[float, float]]):
    return make_config(names=["s0", "k"], bounds=bounds)


def desorption_config(bounds: Mapping[str, tuple[float, float]]):
    return make_config(
        names=["s0", "k", "d0"],
        bounds=bounds,
        constraint=lambda p: p["s0"] > p["d0"],
    )


def plasma_config(bounds: Mapping[str, tuple[float, float]]):
    return make_config(names=["s0", "k", "r"], bounds=bounds)
