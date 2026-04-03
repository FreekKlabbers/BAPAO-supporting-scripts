# BIPAD

Bayesian Inference for Parameterized ALD.

`BIPAD` consolidates the duplicated MCMC and surrogate code from the existing thermo and plasma tooling into one parameter-driven framework. The new package keeps vectorized surrogate evaluation, uses a single generic MCMC engine, and selects the correct surrogate model from a registry based on the active parameter set.

## What is included

- Canonical parameter handling with configurable active parameter sets
- Fixed-parameter support through `config["fixed_params"]`
- Generic vectorized MCMC for single-profile and paired-profile inference
- Composable likelihood terms for profiles and arbitrary Gaussian extra data
- One surrogate wrapper that supports the current thermal, desorption, and plasma models
- A registry/factory layer that loads the correct trained weights automatically
- Synthetic data generation from the physics model for known-truth validation
- Parallel batch-validation helpers for many-run studies
- Shared plotting helpers for posterior, profile, and truth-vs-estimate visualisation
- Optional MLflow tracking hooks for experiment logging
- BIC reporting from the sampled maximum-likelihood point
- Lightweight physics wrappers for the currently supported continuum models

## Bundled surrogate weights

The repo bundles the currently available trained weights for:

- `("s0", "k")`
- `("s0", "k", "d0")`
- `("s0", "k", "r")`

The framework is already structured to support `s_CVD`-based combinations, but no dedicated `s_CVD` weight file was present in the source repos during this refactor. Those models can be registered without code changes through the registry API.

## Quick start

```python
import numpy as np

from bipad import build_surrogate, make_config, run_mcmc

config = make_config(
    names=["s0", "k"],
    bounds={
        "s0": (1e-6, 1e-1),
        "k": (1e-3, 1e2),
    },
)

model = build_surrogate(config["names"])

xi_obs = np.linspace(0.0, 1.0, 20)
theta_obs = np.zeros_like(xi_obs)

results = run_mcmc(
    model=model,
    config=config,
    xi_obs=xi_obs,
    theta_obs=theta_obs,
    theta_sigma=0.05,
    nwalkers=32,
    nsteps=500,
)
```

See `examples/` for single-profile and paired-profile setups.

## Thermal experiment workflow

For a real thermal dataset comparison between `(s0, k)` and `(s0, k, d0)`, use:

```bash
python experiments/thermal_bic_comparison.py --dataset data/thermal/TMA_Arts.csv
```

The workflow:

- loads the CSV profile from `data/thermal/`
- runs both thermal parameterizations
- computes BIC for each model
- saves posterior, trace, fit, and BIC comparison figures
- logs parameters, metrics, JSON summaries, and figures to MLflow unless `--skip-mlflow` is used

## Fixed parameters

If a parameter is known, keep it out of `names` and pin it in `fixed_params`.

```python
config = make_config(
    names=["s0", "r"],
    fixed_params={"k": 0.2},
    bounds={
        "s0": (1e-6, 1e-1),
        "r": (1e-12, 1e-3),
    },
)

model = build_surrogate(config)
```

## Extra data terms

You can combine profile data with arbitrary Gaussian observations:

```python
from bipad import gaussian_observation, single_profile_observation

observations = [
    single_profile_observation(xi_obs, theta_obs, 0.05),
    gaussian_observation(
        observed=[1.1e-4],
        sigma=[1e-6],
        predictor=lambda model, params: params["s0"] + params["r"],
        name="aux_measurement",
    ),
]
```

## Tracking and model comparison

`run_mcmc(..., tracker=MLflowTracker(...))` logs inference metadata and summary metrics when `mlflow` is installed through the `tracking` extra. Returned results now also include:

- `bic`
- `max_loglike`
- `n_parameters`
- `n_observations`
- `fixed_params`

## Synthetic validation and batch workflows

For simulation studies where the truth is known, BIPAD now includes:

- `generate_synthetic_profile_case(...)`
- `generate_synthetic_paired_profile_case(...)`
- `run_parallel_validation(...)`

These are designed to support the same “many-run” validation pattern you were using in `plasma-tool`.
