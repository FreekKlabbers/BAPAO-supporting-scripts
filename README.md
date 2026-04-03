# BIPAD

Bayesian Inference for Parameterized ALD.

`BIPAD` consolidates the duplicated MCMC and surrogate code from the existing thermo and plasma tooling into one parameter-driven framework. The new package keeps vectorized surrogate evaluation, uses a single generic MCMC engine, and selects the correct surrogate model from a registry based on the active parameter set.

## What is included

- Canonical parameter handling with configurable active parameter sets
- Generic vectorized MCMC for single-profile and paired-profile inference
- One surrogate wrapper that supports the current thermal, desorption, and plasma models
- A registry/factory layer that loads the correct trained weights automatically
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

