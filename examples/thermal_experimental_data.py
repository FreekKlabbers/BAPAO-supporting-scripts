"""
Simple MCMC inference script for parameter estimation with synthetic data.

Generates synthetic profiles, runs MCMC inference, and produces comprehensive
visualizations of the results. Modify parameters at the top to change inference setup.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bipad import (
    ALDType,
    FitModule,
    ModelType,
    build_surrogate,
    load_thermal_profile_csv,
    make_config,
    plot_chain_traces,
    plot_pairwise_posteriors,
    plot_prediction_comparison,
    plot_profile_observations,
    GaussianPrior,
    run_mcmc,
    single_profile_observation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# ==============================================================================
# CONFIGURATION: Modify these parameters to run different inference scenarios
# ==============================================================================

# Parameters to infer: any combination of ["s0", "k", "r", "d0", "s_CVD"]
#
# Common combinations (8 total with r/no-r, d0/no-d0, s_CVD/no-s_CVD):
#   1. ["s0", "k"]                    - Basic thermal ALD
#   2. ["s0", "k", "r"]               - Plasma with recombination
#   3. ["s0", "k", "d0"]              - Thermal with desorption
#   4. ["s0", "k", "s_CVD"]           - CVD process

# NOTE: The following combinations are more complex
# and generally are not trustworth. They do run, but their results are not to be trusted.

#   5. ["s0", "k", "d0", "r"]         - Desorption + recombination (mixed)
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
}

# Number of observations to generate (1, 2, or 3)
NUM_OBSERVATIONS = 1

# Data generation parameters
OBSERVATION_NOISE = 0.03  # Standard deviation of measurement noise

# MCMC parameters
NWALKERS = 32  # Number of ensemble walkers
NSTEPS = 3000  # Number of MCMC steps per walker

# Output directory for plots and results
OUTPUT_DIR = REPO_ROOT / "examples" / "example_output" / "thermal_experimental"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# Source for data:
# R. Puurunen and O. Ylivaara, "ALD Al2O3 thickness profile in microscopic
# rectangular channel, TMA-water 300 degC 500 cycles, PillarHall(TM) LHAR3-1b, V0001".
# Zenodo, May 31, 2021. doi: 10.5281/zenodo.3974438.
PATH = REPO_ROOT / "examples" / "example_data" / "TMA_Puurunen_1.csv"

dataset_dict = load_thermal_profile_csv(PATH)

# observed data
xi_obs = dataset_dict["xi_obs"]
theta_obs = dataset_dict["theta_obs"]
dataset_name = dataset_dict["dataset_name"]

observations = [
    single_profile_observation(
        xi_obs,
        theta_obs,
        OBSERVATION_NOISE,
    )
]

# ==============================================================================
# SETUP: Create config and build surrogate model
# ==============================================================================

# Validate configuration
if NUM_OBSERVATIONS not in [1, 2, 3]:
    raise ValueError("NUM_OBSERVATIONS must be 1, 2, or 3")

if not PARAMETERS:
    raise ValueError("PARAMETERS list cannot be empty")


# Filter bounds to only include parameters we're inferring
bounds = {p: PARAM_BOUNDS[p] for p in PARAMETERS}

# Create config with specified parameters
config = make_config(
    names=PARAMETERS,
    bounds=bounds,
)

print(f"Configuration: {NUM_OBSERVATIONS} observation(s), {len(PARAMETERS)} parameter(s)")
print(f"Parameters to infer: {config['names']}")
print()

# Build neural network surrogate model
model = build_surrogate(config["names"])


# ==============================================================================
# DOUBLE EXP FIT: fit the double exponential for a parameter estimation
# ==============================================================================
fitter = FitModule()
popt, results = fitter.fit_profile(
    xi_obs, theta_obs, model_type=ModelType.DOUBLE_EXP_STABLE, ald_type=ALDType.THERMAL
)

s0_from_double_exp = results["sticking_prob"]

plt.figure(figsize=(6, 4))
plt.scatter(xi_obs, theta_obs, label="Observed Data", s=20)
plt.plot(xi_obs, fitter.double_exponential(xi_obs, *popt), label="Double Exp Fit", color="red")
plt.legend()
plt.grid(True)
plt.xlabel("Xi depth (-)")
plt.ylabel("Profile thickness normalised (-)")
plt.savefig(OUTPUT_DIR / "0_double_exp_fit.png", dpi=300)

print("Parameter estimation results from Double exponential fit:")
print(results)

# ==============================================================================
# Prior Building: use double exp estimate for a prior
# ==============================================================================

prior = GaussianPrior(
    means={
        "s0": s0_from_double_exp,
    },
    sigmas={
        "s0": 0.2 * s0_from_double_exp,   # choose width appropriately
    },
)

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
    prior=prior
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


print("MLE (Maximum Likelihood Estimate):", results["mle"])
print("=" * 60 + "\n")

# ==============================================================================
# PLOTTING: Generate comprehensive visualizations
# ==============================================================================

# Plot 1: Posterior distributions (corner plot)
print("Generating posterior distributions plot...")
plot_pairwise_posteriors(
    results=results,
    save_path=OUTPUT_DIR / "01_posteriors.png",
    show_plot=False,
)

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
    save_path=OUTPUT_DIR / "03_profile_observations.png",
    show_plot=False,
)

# Plot 4: Prediction comparison (predictions at MAP)
print("Generating prediction comparison plot...")

plot_prediction_comparison(
    model=model,
    observations=observations,
    params=map_dict,
    save_path=OUTPUT_DIR / "04_MCMC_prediction_comparison.png",
    show_plot=False,
)


print(f"\n All plots saved to: {OUTPUT_DIR}")
print("\nPlot files generated:")
print("  01_posteriors.png            - Posterior parameter distributions")
print("  02_chain_traces.png          - MCMC sampler convergence traces")
print("  03_profile_observations.png  - Observed profiles with model")
print("  04_prediction_comparison.png - Predictions with credible intervals")

# Save results summary
results_file = OUTPUT_DIR / "mcmc_results.txt"
with open(results_file, "w") as f:
    f.write(f"Parameters: {', '.join(config['names'])}\n")
    f.write(f"Number of Observations: {NUM_OBSERVATIONS}\n")
    f.write("\nTrue Parameters:\n")
    f.write("\nEstimated Parameters (MAP):\n")
    for name, val in map_dict.items():
        f.write(f"  {name}: {val:.6e}\n")
    f.write("\nMCMC Settings:\n")
    f.write(f"  Walkers: {NWALKERS}\n")
    f.write(f"  Steps: {NSTEPS}\n")
    f.write(f"  Observation Noise: {OBSERVATION_NOISE}\n")

print(f"Results summary saved to: {results_file}\n")

print("Script completed successfully!")
