from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from bipad.parameters import validate_config


def unpack_theta(theta_batch: np.ndarray, param_names: Sequence[str]) -> dict[str, np.ndarray]:
    return {name: 10 ** theta_batch[:, index] for index, name in enumerate(param_names)}


def log_prior_vectorized(theta_batch: np.ndarray, config: Mapping[str, object]) -> np.ndarray:
    config = validate_config(config)
    param_names = config["names"]  # type: ignore[assignment]
    bounds = config["bounds"]  # type: ignore[assignment]

    n = theta_batch.shape[0]
    lp = np.zeros(n)
    valid = np.ones(n, dtype=bool)

    for index, name in enumerate(param_names):
        lo, hi = bounds[name]  # type: ignore[index]
        log_lo, log_hi = np.log10(lo), np.log10(hi)
        valid &= (theta_batch[:, index] >= log_lo) & (theta_batch[:, index] <= log_hi)

    constraint = config.get("constraint")
    if constraint is not None:
        params = unpack_theta(theta_batch, param_names)
        physical = np.array(
            [
                bool(constraint({name: params[name][row] for name in param_names}))
                for row in range(n)
            ]
        )
        valid &= physical

    lp[~valid] = -np.inf
    return lp


def _normalize_observation(observation: Mapping[str, object]) -> dict[str, object]:
    normalized = dict(observation)
    normalized["xi_obs"] = np.asarray(observation["xi_obs"], dtype=float)
    normalized["theta_obs"] = np.asarray(observation["theta_obs"], dtype=float)
    normalized["theta_sigma"] = np.asarray(observation["theta_sigma"], dtype=float)
    return normalized


def _normalize_observations(
    *,
    observations: Sequence[Mapping[str, object]] | None = None,
    xi_obs=None,
    theta_obs=None,
    theta_sigma=None,
) -> list[dict[str, object]]:
    if observations is None:
        if xi_obs is None or theta_obs is None or theta_sigma is None:
            raise ValueError(
                "Provide either 'observations' or the trio 'xi_obs', 'theta_obs', 'theta_sigma'."
            )
        observations = [
            {
                "xi_obs": xi_obs,
                "theta_obs": theta_obs,
                "theta_sigma": theta_sigma,
            }
        ]

    return [_normalize_observation(observation) for observation in observations]


def log_likelihood_vectorized(
    theta_batch: np.ndarray,
    model,
    observations: Sequence[Mapping[str, object]],
    config: Mapping[str, object],
) -> np.ndarray:
    param_names = config["names"]  # type: ignore[assignment]
    params = unpack_theta(theta_batch, param_names)
    n_walkers = theta_batch.shape[0]
    total_log_like = np.zeros(n_walkers)

    for observation in observations:
        obs = _normalize_observation(observation)
        obs_params = dict(params)

        transform = obs.get("transform")
        if transform is not None:
            updates = transform(dict(params))
            obs_params.update(updates)

        _, theta_model_batch = model.evaluate(obs["xi_obs"], **obs_params)
        theta_model_batch = np.atleast_2d(np.asarray(theta_model_batch, dtype=float))

        theta_obs = np.asarray(obs["theta_obs"], dtype=float)
        if theta_obs.ndim == 3:
            theta_obs = theta_obs[0]

        resid = theta_model_batch - theta_obs
        sigma2 = np.asarray(obs["theta_sigma"], dtype=float) ** 2

        total_log_like += -0.5 * np.sum(
            (resid**2 / sigma2) + np.log(2 * np.pi * sigma2),
            axis=1,
        )

    return total_log_like


def log_posterior_vectorized(
    theta_batch: np.ndarray,
    config: Mapping[str, object],
    model,
    observations: Sequence[Mapping[str, object]],
) -> np.ndarray:
    lp = log_prior_vectorized(theta_batch, config)

    valid = np.isfinite(lp)
    if np.any(valid):
        lp[valid] += log_likelihood_vectorized(theta_batch[valid], model, observations, config)

    return lp


def _default_log_center(bounds: tuple[float, float]) -> float:
    return 0.5 * (np.log10(bounds[0]) + np.log10(bounds[1]))


def _build_initial_positions(
    config: Mapping[str, object],
    nwalkers: int,
    initial_estimates: Mapping[str, float] | None = None,
    initial_spreads: Mapping[str, float] | None = None,
    random_state: np.random.Generator | None = None,
) -> np.ndarray:
    rng = random_state or np.random.default_rng()
    config = validate_config(config)
    param_names = config["names"]  # type: ignore[assignment]
    bounds = config["bounds"]  # type: ignore[assignment]

    ndim = len(param_names)
    p0 = np.zeros((nwalkers, ndim))

    for index, name in enumerate(param_names):
        lo, hi = bounds[name]  # type: ignore[index]
        center_value = (
            initial_estimates[name]
            if initial_estimates is not None and name in initial_estimates
            else np.sqrt(lo * hi)
        )
        spread = (
            initial_spreads[name]
            if initial_spreads is not None and name in initial_spreads
            else 0.5
        )
        center = np.log10(center_value)
        p0[:, index] = rng.normal(center, spread, nwalkers)
        p0[:, index] = np.clip(p0[:, index], np.log10(lo), np.log10(hi))

    for _ in range(100):
        lp = log_prior_vectorized(p0, config)
        invalid = ~np.isfinite(lp)
        if not np.any(invalid):
            return p0

        for row in np.where(invalid)[0]:
            for index, name in enumerate(param_names):
                lo, hi = bounds[name]  # type: ignore[index]
                center = (
                    np.log10(initial_estimates[name])
                    if initial_estimates is not None and name in initial_estimates
                    else _default_log_center(bounds[name])  # type: ignore[index]
                )
                spread = (
                    initial_spreads[name]
                    if initial_spreads is not None and name in initial_spreads
                    else 0.5
                )
                p0[row, index] = np.clip(
                    rng.normal(center, spread),
                    np.log10(lo),
                    np.log10(hi),
                )

    raise RuntimeError("Failed to generate valid initial walker positions for the supplied config.")


def run_mcmc(
    *,
    model,
    config: Mapping[str, object],
    observations: Sequence[Mapping[str, object]] | None = None,
    xi_obs=None,
    theta_obs=None,
    theta_sigma=None,
    nwalkers: int = 128,
    nsteps: int = 10_000,
    burn_frac: float = 0.25,
    initial_estimates: Mapping[str, float] | None = None,
    initial_spreads: Mapping[str, float] | None = None,
    init_theta_log: np.ndarray | None = None,
    random_state: np.random.Generator | None = None,
):
    import emcee

    config = validate_config(config)
    observations_list = _normalize_observations(
        observations=observations,
        xi_obs=xi_obs,
        theta_obs=theta_obs,
        theta_sigma=theta_sigma,
    )

    ndim = len(config["names"])  # type: ignore[arg-type]
    if init_theta_log is None:
        p0 = _build_initial_positions(
            config,
            nwalkers,
            initial_estimates=initial_estimates,
            initial_spreads=initial_spreads,
            random_state=random_state,
        )
    else:
        init_theta_log = np.asarray(init_theta_log, dtype=float)
        if init_theta_log.shape != (nwalkers, ndim):
            raise ValueError(f"init_theta_log must have shape {(nwalkers, ndim)}.")
        p0 = init_theta_log

    sampler = emcee.EnsembleSampler(
        nwalkers,
        ndim,
        log_posterior_vectorized,
        args=(config, model, observations_list),
        vectorize=True,
    )
    sampler.run_mcmc(p0, nsteps, progress=True)

    burn = int(burn_frac * nsteps)
    try:
        tau = sampler.get_autocorr_time(discard=burn, c=1)
        thin = int(np.min(tau) / 2) if np.min(tau) > 0 else 1
    except Exception:
        thin = 1

    flat_logp = sampler.get_log_prob(discard=burn, flat=True, thin=thin)
    flat_samples_log = sampler.get_chain(discard=burn, flat=True, thin=thin)
    flat_samples = 10**flat_samples_log
    map_idx = int(np.argmax(flat_logp))

    return {
        "samples": flat_samples,
        "logp": flat_logp,
        "map": flat_samples[map_idx],
        "sampler": sampler,
        "thin": thin,
        "acceptance_fraction": float(np.mean(sampler.acceptance_fraction)),
    }
