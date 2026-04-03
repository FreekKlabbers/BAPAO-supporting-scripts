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
    nsteps=200,
)

print("MAP:", results["map"])

