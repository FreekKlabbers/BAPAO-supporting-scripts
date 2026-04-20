from bipad._version import __version__
from bipad.batch import (
    run_inference_case,
    run_parallel_validation,
    sample_log_uniform_parameters,
    summarize_inference_row,
)
from bipad.constraints import constraint_s0_gt_d0
from bipad.likelihoods import GaussianObservation, ProfileObservation
from bipad.mcmc import (
    compute_bic,
    log_likelihood_vectorized,
    log_posterior_vectorized,
    log_prior_vectorized,
    observation_count,
    resolve_parameter_batch,
    run_mcmc,
    unpack_theta,
)
from bipad.parameters import PARAM_ORDER
from bipad.physics import DoseBasedContinuumUnified, PhysicsModel
from bipad.plotting import (
    plot_bic_comparison,
    plot_chain_traces,
    plot_pairwise_posteriors,
    plot_prediction_comparison,
    plot_profile_fit,
    plot_profile_observations,
    plot_truth_vs_estimate,
)
from bipad.presets import (
    desorption_config,
    gaussian_observation,
    make_config,
    paired_profile_observations,
    plasma_config,
    single_profile_observation,
    thermal_config,
)
from bipad.registry import (
    MODEL_REGISTRY,
    available_models,
    build_surrogate,
    register_model_instance,
    register_model_spec,
)
from bipad.surrogates import SurrogateModel
from bipad.synthetic import generate_synthetic_paired_profile_case, generate_synthetic_profile_case
from bipad.train import (
    SurrogatePickleDataset,
    discover_surrogate_pickle_pairs,
    promote_best_checkpoint,
    run_surrogate_sweep,
    train_surrogate,
)
from bipad.thermal_workflow import (
    DEFAULT_THERMAL_BOUNDS,
    DEFAULT_THERMAL_DESORPTION_BOUNDS,
    build_thermal_comparison_specs,
    compare_bic_runs,
    load_thermal_profile_csv,
    run_thermal_bic_comparison,
    summarize_posterior,
)
from bipad.tracking import MLflowTracker, NullTracker

__all__ = [
    "DEFAULT_THERMAL_BOUNDS",
    "DEFAULT_THERMAL_DESORPTION_BOUNDS",
    "MODEL_REGISTRY",
    "PARAM_ORDER",
    "DoseBasedContinuumUnified",
    "GaussianObservation",
    "MLflowTracker",
    "NullTracker",
    "PhysicsModel",
    "ProfileObservation",
    "SurrogateModel",
    "__version__",
    "available_models",
    "build_surrogate",
    "build_thermal_comparison_specs",
    "compare_bic_runs",
    "compute_bic",
    "constraint_s0_gt_d0",
    "desorption_config",
    "gaussian_observation",
    "generate_synthetic_paired_profile_case",
    "generate_synthetic_profile_case",
    "load_thermal_profile_csv",
    "log_likelihood_vectorized",
    "log_posterior_vectorized",
    "log_prior_vectorized",
    "make_config",
    "observation_count",
    "paired_profile_observations",
    "plasma_config",
    "plot_bic_comparison",
    "plot_chain_traces",
    "plot_pairwise_posteriors",
    "plot_prediction_comparison",
    "plot_profile_fit",
    "plot_profile_observations",
    "plot_truth_vs_estimate",
    "register_model_instance",
    "register_model_spec",
    "resolve_parameter_batch",
    "run_inference_case",
    "run_mcmc",
    "run_parallel_validation",
    "run_surrogate_sweep",
    "run_thermal_bic_comparison",
    "sample_log_uniform_parameters",
    "single_profile_observation",
    "summarize_inference_row",
    "summarize_posterior",
    "SurrogatePickleDataset",
    "discover_surrogate_pickle_pairs",
    "promote_best_checkpoint",
    "train_surrogate",
    "thermal_config",
    "unpack_theta",
]
