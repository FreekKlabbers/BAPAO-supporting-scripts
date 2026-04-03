from bipad._version import __version__
from bipad.mcmc import (
    log_likelihood_vectorized,
    log_posterior_vectorized,
    log_prior_vectorized,
    run_mcmc,
    unpack_theta,
)
from bipad.parameters import PARAM_ORDER
from bipad.physics import PhysicsModel
from bipad.presets import (
    desorption_config,
    make_config,
    paired_profile_observations,
    plasma_config,
    single_profile_observation,
    thermal_config,
)
from bipad.registry import MODEL_REGISTRY, available_models, build_surrogate, register_model_instance, register_model_spec
from bipad.surrogates import SurrogateModel

__all__ = [
    "__version__",
    "PARAM_ORDER",
    "MODEL_REGISTRY",
    "PhysicsModel",
    "SurrogateModel",
    "available_models",
    "build_surrogate",
    "desorption_config",
    "log_likelihood_vectorized",
    "log_posterior_vectorized",
    "log_prior_vectorized",
    "make_config",
    "paired_profile_observations",
    "plasma_config",
    "register_model_instance",
    "register_model_spec",
    "run_mcmc",
    "single_profile_observation",
    "thermal_config",
    "unpack_theta",
]
