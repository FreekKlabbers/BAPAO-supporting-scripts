# BIPAD: supporting scripts for BAPAO

This repo holds the research code behind [BAPAO](https://github.com/FreekKlabbers/BAPAO),
the user-facing package for Bayesian inference of ALD parameters. BAPAO is the clean,
tested interface; this repo is the working repo it was extracted from. It keeps what
BAPAO leaves out: generating training data, training the surrogates, synthetic batch
validation, MLflow tracking and the experiment scripts behind the figures.

The import package is still called `bipad` (Bayesian Inference for Parameterized ALD),
its working name. It doesn't depend on BAPAO: modules that exist in both (MCMC,
surrogates, registry, physics, plotting, priors) are separate copies, and the BAPAO copy
is the cleaned-up one.

`bipad` merges the MCMC and surrogate code from the earlier thermo and plasma tools into
one parameter-driven framework. It evaluates surrogates vectorised, uses one generic
MCMC engine, and picks the surrogate model from a registry based on the active
parameter set.

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/) (Python 3.11 or 3.12,
TensorFlow 2.20). From the repo root:

```bash
uv sync                                   # creates .venv from uv.lock
uv run python -m unittest discover -s tests -v
uvx ruff format . && uvx ruff check .     # format and lint
```

Run scripts with `uv run`, for example `uv run python experiments/thermal_bic_comparison.py`.
The main dependencies are numpy, scipy, pandas, scikit-learn, matplotlib, emcee (with
tqdm for progress bars), mlflow, h5py and TensorFlow/keras (with tensorflow-probability
and tf-keras for the optional L-BFGS refinement); `pyproject.toml` has the full list.
Add dependencies with `uv add <package>`, which updates `pyproject.toml` and `uv.lock`.
The optional `viz` extra (`uv sync --extra viz`) installs seaborn for
`experiments/analyze_batch_by_case*.py`.

CI (GitHub Actions, `.github/workflows/ci.yml`) runs ruff and the test suite on
Python 3.11 and 3.12 (Linux) and Python 3.12 (Windows).

## Repo layout

| Folder | Contents |
| --- | --- |
| `src/bipad/` | the package: parameters, physics, surrogates and registry, MCMC, likelihoods, priors, plotting, plus the research-only modules (`train`, `surrogate_data`, `synthetic`, `batch`, `tracking`, `thermal_workflow`, `mcmc_animation`) |
| `src/bipad/models/` | trained surrogate weights (`*.weights.h5`) |
| `examples/` | short usage examples |
| `experiments/` | research scripts: dataset generation, surrogate training and evaluation, batch validation, BIC comparisons, figures |
| `data/` | experimental thermal and plasma ALD profiles (with the semi-raw sources) and batch-validation results |
| `tests/` | `unittest` suite |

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

The repo bundles trained weights for all eight parameter sets, registered in
`src/bipad/registry.py`:

- thermal: `("s0", "k")`, `("s0", "k", "s_CVD")`
- desorption: `("s0", "k", "d0")`, `("s0", "k", "d0", "s_CVD")`
- plasma (recombination): `("s0", "k", "r")`, `("s0", "k", "r", "s_CVD")`
- plasma with desorption: `("s0", "k", "r", "d0")`, `("s0", "k", "r", "d0", "s_CVD")`

New parameter sets can be registered without code changes through the registry API
(`register_model_spec`, `register_model_instance`).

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
uv run python experiments/thermal_bic_comparison.py --dataset data/thermal/TMA_Arts.csv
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

`run_mcmc(..., tracker=MLflowTracker(...))` logs inference metadata and summary metrics to MLflow. Returned results also include:

- `bic`
- `max_loglike`
- `n_parameters`
- `n_observations`
- `fixed_params`

## Synthetic validation and batch workflows

For simulation studies where the truth is known, `bipad` includes:

- `generate_synthetic_profile_case(...)`
- `generate_synthetic_paired_profile_case(...)`
- `run_parallel_validation(...)`

They support the same many-run validation pattern used in the earlier `plasma-tool`; `experiments/synthetic_batch_validation.py` is the command-line entry point.
