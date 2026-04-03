from __future__ import annotations

from collections.abc import Mapping, Sequence

from bipad.parameters import validate_config


def make_config(
    *,
    names: Sequence[str],
    bounds: Mapping[str, tuple[float, float]],
    constraint=None,
) -> dict[str, object]:
    config: dict[str, object] = {
        "names": list(names),
        "bounds": dict(bounds),
    }
    if constraint is not None:
        config["constraint"] = constraint
    return validate_config(config)


def single_profile_observation(xi_obs, theta_obs, theta_sigma):
    return {
        "xi_obs": xi_obs,
        "theta_obs": theta_obs,
        "theta_sigma": theta_sigma,
    }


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
        {
            "xi_obs": xi_2,
            "theta_obs": profiles_obs[1],
            "theta_sigma": sigma2,
            "transform": lambda params: {"k": params["k"] * dose_ratio},
        },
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

