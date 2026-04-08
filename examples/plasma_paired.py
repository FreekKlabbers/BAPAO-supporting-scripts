"""Paired-profile plasma inference example with dose ratio scaling.

Demonstrates two-profile inference where a dose_ratio parameter scales
one profile relative to the other. Shows use of paired_profile_observations()
helper for setting up multi-profile likelihood terms.
"""

import numpy as np

from bipad import build_surrogate, paired_profile_observations, plasma_config, run_mcmc

config = plasma_config(
    bounds={
        "s0": (1e-6, 1e-1),
        "k": (1e-3, 1e2),
        "r": (1e-12, 1e-3),
    }
)

model = build_surrogate(config["names"])

xi_obs = np.linspace(0.0, 1.0, 20)
profiles_obs = (
    np.zeros_like(xi_obs),
    np.zeros_like(xi_obs),
)

results = run_mcmc(
    model=model,
    config=config,
    observations=paired_profile_observations(
        xi_obs=xi_obs,
        profiles_obs=profiles_obs,
        sigma_profiles=0.05,
        dose_ratio=2.0,
    ),
    nwalkers=32,
    nsteps=200,
)

print("MAP:", results["map"])

