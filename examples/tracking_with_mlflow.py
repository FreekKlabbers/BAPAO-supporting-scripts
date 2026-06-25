"""MCMC example with MLflow tracking and auxiliary Gaussian observations.

Demonstrates integration with MLflow for experiment tracking and use of
composite likelihood terms: combines profile observations with auxiliary
Gaussian observations (e.g., bulk property measurements).
"""

import numpy as np

from bipad import (
    MLflowTracker,
    build_surrogate,
    gaussian_observation,
    make_config,
    run_mcmc,
    single_profile_observation,
)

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

observations = [
    single_profile_observation(xi_obs, np.zeros_like(xi_obs), 0.05),
    gaussian_observation(
        observed=[1.0e-4],
        sigma=[1.0e-6],
        predictor=lambda _model, params: params["s0"] + params["r"],
        name="aux_measurement",
    ),
]

tracker = MLflowTracker(
    experiment_name="bipad-experiments",
    run_name="fixed-k-demo",
    tags={"tool": "bipad"},
)

results = run_mcmc(
    model=model,
    config=config,
    observations=observations,
    tracker=tracker,
    nwalkers=32,
    nsteps=200,
)

print("BIC:", results["bic"])
