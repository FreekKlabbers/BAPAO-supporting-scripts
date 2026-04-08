"""Plasma inference example with fixed rate constant.

Demonstrates inference with fixed parameters: fixes k to a known value and
samples over s0 and r (plasma-specific recombination parameter). Shows how to
compute BIC for model comparison.
"""

import numpy as np

from bipad import build_surrogate, make_config, run_mcmc

config = make_config(
    names=["s0", "r"],
    fixed_params={"k": 2.0e-1},
    bounds={
        "s0": (1e-6, 1e-1),
        "r": (1e-12, 1e-3),
    },
)

model = build_surrogate(config)

xi_obs = np.linspace(0.0, 1.0, 20)
theta_obs = np.zeros_like(xi_obs)

results = run_mcmc(
    model=model,
    config=config,
    xi_obs=xi_obs,
    theta_obs=theta_obs,
    theta_sigma=0.05,
    nwalkers=32,
    nsteps=200,
)

print("MAP:", results["map"])
print("BIC:", results["bic"])

