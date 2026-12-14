"""
Simple MCMC inference script for parameter estimation with synthetic data.

Generates synthetic profiles, runs MCMC inference, and produces comprehensive
visualizations of the results. Modify parameters at the top to change inference setup.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bipad import (
    build_surrogate,
    generate_synthetic_multidose_profile_case,
    make_config,
    plot_chain_traces,
    plot_pairwise_posteriors,
    plot_prediction_comparison,
    plot_profile_fit,
    plot_profile_observations,
    run_mcmc,
)
from bipad.likelihoods import ProfileObservation, coerce_likelihood_term

# ==============================================================================
# CONFIGURATION: Modify these parameters to run different inference scenarios
# ==============================================================================

# Parameters to infer: any combination of ["s0", "k", "r", "d0", "s_CVD"]
#
# Common combinations (8 total with r/no-r, d0/no-d0, s_CVD/no-s_CVD):
#   1. ["s0", "k"]                    - Basic thermal ALD
#   2. ["s0", "k", "r"]               - Plasma with recombination
#   3. ["s0", "k", "d0"]              - Thermal with desorption
#   4. ["s0", "k", "d0", "r"]         - Desorption + recombination (mixed)
#   5. ["s0", "k", "s_CVD"]           - CVD process
#   6. ["s0", "k", "s_CVD", "r"]      - CVD with recombination
#   7. ["s0", "k", "d0", "s_CVD"]     - Thermal + CVD with desorption
#   8. ["s0", "k", "d0", "s_CVD", "r"]- Full model with all effects
#
# Try any combination you want - physics model will use available parameters
PARAMETERS = ["s0", "k"]

# Parameter bounds for inference (only needed for parameters you're inferring)
PARAM_BOUNDS = {
    "s0": (1e-6, 1e-1),
    "k": (1e-2, 1e1),
    "r": (1e-5, 1e-1),
    "d0": (1e-8, 1e-2),
    "s_CVD": (1e-6, 1e-1),
}

# True parameters for synthetic data generation
# Define values for ALL possible parameters.
# Only the ones in PARAMETERS will be inferred,
# but the physics model may need all of them.
TRUE_PARAMS = {
    "s0": -5.999594756336463,  # Sticking coefficient
    "k": 3.506705468860522,  # Dose parameter
    "r": 1e-40,  # Recombination coefficient (plasma)
    "d0": 1e-60,  # Desorption coefficient (thermal with desorption)
    "s_CVD": 5e-50,  # CVD sticking (CVD processes)
}

# Number of observations to generate (1, 2, or 3)
NUM_OBSERVATIONS = 1

# Spatial observation points (normalized depth)
XI_OBS = np.linspace(0.0, 1.0, 100)

# Data generation parameters
# Dose ratios for each observation relative to the first
# (only used for NUM_OBSERVATIONS > 1)
DOSE_RATIOS = [1.0, 2.0, 3.0]  # For obs 1, 2, 3 (only first N are used)
OBSERVATION_NOISE = 0.02  # Standard deviation of measurement noise

# MCMC parameters
NWALKERS = 32  # Number of ensemble walkers
NSTEPS = 3000  # Number of MCMC steps per walker

# Output directory for plots and results
OUTPUT_DIR = Path("output/mcmc_results")


# ==============================================================================
# SETUP: Create config and build surrogate model
# ==============================================================================

# Validate configuration
if NUM_OBSERVATIONS not in [1, 2, 3]:
    raise ValueError("NUM_OBSERVATIONS must be 1, 2, or 3")

if not PARAMETERS:
    raise ValueError("PARAMETERS list cannot be empty")

# Check that all requested parameters have true values defined
missing_params = [p for p in PARAMETERS if p not in TRUE_PARAMS]
if missing_params:
    raise ValueError(
        f"Missing true parameter values for: {missing_params}\n"
        "Please add these to TRUE_PARAMS: {"
        + ", ".join(f'"{p}": value' for p in missing_params)
        + "}"
    )


# Filter bounds to only include parameters we're inferring
bounds = {p: PARAM_BOUNDS[p] for p in PARAMETERS}

# Create config with specified parameters
config = make_config(
    names=PARAMETERS,
    bounds=bounds,
)

print(
    f"Configuration: {NUM_OBSERVATIONS} observation(s), {len(PARAMETERS)} parameter(s)"
)
print(f"Parameters to infer: {config['names']}")
print("Parameter bounds:")
for p in config["names"]:
    print(f"  {p}: {bounds[p]}")
print("Using true values from all defined parameters (physics model needs them)")
print(f"  True parameter values: {TRUE_PARAMS}")

# Build neural network surrogate model
model = build_surrogate(config["names"])
print("Surrogate model built successfully")


params = {"s0": TRUE_PARAMS["s0"], "k": TRUE_PARAMS["k"]}
# params = {"s0": 1e-4, "k": 1/8}
_, theta_sur_model = model.evaluate(XI_OBS, **params)
print(theta_sur_model)
plt.plot(XI_OBS, theta_sur_model, label="Surrogate Model Test")
plt.xlabel("Normalized Depth (xi)")
plt.ylabel("Coverage (theta)")
plt.title("Surrogate Model Evaluation with True Parameters")
plt.legend()
plt.savefig(OUTPUT_DIR / "00_surrogate_evaluation.png")
plt.show()
time.sleep(5)

# ==============================================================================
# DATA GENERATION: Create synthetic observations
# ==============================================================================

print(f"\nGenerating {NUM_OBSERVATIONS} synthetic observation(s)...")

# Generate synthetic case with multiple dose ratios
dose_ratios_to_use = DOSE_RATIOS[:NUM_OBSERVATIONS]
synthetic_case = generate_synthetic_multidose_profile_case(
    config=config,
    true_params=TRUE_PARAMS,
    xi_obs=XI_OBS,
    dose_ratios=dose_ratios_to_use,
    sigma_noise=OBSERVATION_NOISE,
)

# Extract observations from the synthetic case
observations = synthetic_case["observations"]

print(
    f"✓ Generated {NUM_OBSERVATIONS} synthetic observation(s) "
    f"with noise σ={OBSERVATION_NOISE}"
)
print(f"  Dose ratios: {dose_ratios_to_use}")
print(f"  Truth profiles: {len(synthetic_case['truth_profiles'])} profile(s)")

# ==============================================================================
# MCMC INFERENCE: Run Bayesian parameter estimation
# ==============================================================================

print(f"\nRunning MCMC with {NWALKERS} walkers and {NSTEPS} steps...")
results = run_mcmc(
    model=model,
    config=config,
    observations=observations,
    nwalkers=NWALKERS,
    nsteps=NSTEPS,
)

print("\n" + "=" * 60)
print("MCMC RESULTS")
print("=" * 60)
print(f"Parameters inferred: {config['names']}")
print("MAP (Maximum A Posteriori):")

# Convert MAP from array to dict
map_array = results["map"]
if isinstance(map_array, np.ndarray):
    map_dict = {name: float(val) for name, val in zip(config["names"], map_array)}
else:
    map_dict = results.get("map", {})

for name, val in map_dict.items():
    true_val = TRUE_PARAMS.get(name, "N/A")
    print(f"  {name}: {val:.6e} (true: {true_val})")

print("MLE (Maximum Likelihood Estimate):", results["mle"])
print("=" * 60 + "\n")

# ==============================================================================
# PLOTTING: Generate comprehensive visualizations
# ==============================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Plot 2: MCMC chain traces
print("Generating chain traces plot...")
plot_chain_traces(
    results=results,
    save_path=OUTPUT_DIR / "02_chain_traces.png",
    show_plot=False,
)

# Plot 3: Profile observations with truth
print("Generating profile observations plot...")
plot_profile_observations(
    observations=observations,
    truth_profiles=synthetic_case["truth_profiles"],
    save_path=OUTPUT_DIR / "03_profile_observations.png",
    show_plot=False,
)

# Plot 4: Prediction comparison (predictions at MAP)
print("Generating prediction comparison plot...")

plot_prediction_comparison(
    model=model,
    observations=observations,
    params=map_dict,
    save_path=OUTPUT_DIR / "04_prediction_comparison.png",
    show_plot=False,
)

# Plot 5: Profile fit (best fit vs observations) - for first observation
if NUM_OBSERVATIONS >= 1:
    print("Generating profile fit plot...")
    # Extract first profile observation
    first_obs = coerce_likelihood_term(observations[0])
    if isinstance(first_obs, ProfileObservation):
        plot_profile_fit(
            xi_obs=first_obs.xi_obs,
            theta_obs=first_obs.theta_obs,
            title=f"Profile Fit (Dose Ratio: {DOSE_RATIOS[0]:.1f})",
            save_path=OUTPUT_DIR / "05_profile_fit.png",
            show_plot=False,
        )


# Plot 1: Posterior distributions (corner plot)
print("Generating posterior distributions plot...")
plot_pairwise_posteriors(
    results=results,
    truths=TRUE_PARAMS,
    save_path=OUTPUT_DIR / "01_posteriors.png",
    show_plot=False,
)

print(f"\n✓ All plots saved to: {OUTPUT_DIR}")
print("\nPlot files generated:")
print("  01_posteriors.png            - Posterior parameter distributions")
print("  02_chain_traces.png          - MCMC sampler convergence traces")
print("  03_profile_observations.png  - Observed profiles with model")
print("  04_prediction_comparison.png - Predictions with credible intervals")
print("  05_profile_fit.png           - Best fit to first observation")
print("  06_d0_comparison.png         - Comparison with and without d0")


# Save results summary
results_file = OUTPUT_DIR / "mcmc_results.txt"
with open(results_file, "w") as f:
    f.write(f"Parameters: {', '.join(config['names'])}\n")
    f.write(f"Number of Observations: {NUM_OBSERVATIONS}\n")
    f.write(f"Dose Ratios: {DOSE_RATIOS[:NUM_OBSERVATIONS]}\n")
    f.write("\nTrue Parameters:\n")
    for name in config["names"]:
        if name in TRUE_PARAMS:
            f.write(f"  {name}: {TRUE_PARAMS[name]:.6e}\n")
    f.write("\nEstimated Parameters (MAP):\n")
    for name, val in map_dict.items():
        f.write(f"  {name}: {val:.6e}\n")
    f.write("\nMCMC Settings:\n")
    f.write(f"  Walkers: {NWALKERS}\n")
    f.write(f"  Steps: {NSTEPS}\n")
    f.write(f"  Observation Noise: {OBSERVATION_NOISE}\n")

print(f"Results summary saved to: {results_file}\n")

print("Script completed successfully!")
