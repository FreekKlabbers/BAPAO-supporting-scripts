"""Batch inference and validation workflows.

This module provides functions for running parallel MCMC inference across
multiple test cases, managing output collection, and summarizing results.
Supports distributed evaluation with progress tracking and CSV output.

Key Functions:
  build_synthetic_validation_cases: Enumerate synthetic validation cases for sweeps
  make_parameter_combination_config: Build configs from dataset-style parameter sets
  sample_log_uniform_parameters: Generate random parameter samples in log-uniform space
  run_synthetic_validation_sweep: Run a full synthetic validation sweep with MLflow
  run_inference_case: Execute MCMC inference for a single test case
  run_parallel_validation: Run multiple inference cases in parallel
  summarize_validation_sweep: Aggregate validation performance by configuration
  summarize_inference_row: Format inference results into a summary row
"""

from __future__ import annotations

import csv
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from bipad.constraints import default_physical_constraint
from bipad.mcmc import run_mcmc
from bipad.parameters import canonicalize_param_names, resolve_config_param_names
from bipad.presets import make_config
from bipad.registry import build_surrogate
from bipad.synthetic import generate_synthetic_multidose_profile_case
from bipad.tracking import MLflowTracker, NullTracker
from bipad.utils import uniform_log_sample

# Thermal bounds (r is inactive): k range from main THERMAL_K_CONFIG (-5, 1)
# = (1e-5, 1e1)
THERMAL_VALIDATION_BOUNDS: dict[str, tuple[float, float]] = {
    "s0": (1e-5, 1e-1),
    "k": (1e-3, 1e1),  # Main training range from THERMAL_K_CONFIG
    "d0": (1e-6, 1e-5),
    "s_CVD": (1e-7, 1e-5),
}

# Plasma bounds (r is active): k range from main PLASMA_K_CONFIG (-5, 30) = (1e-5, 1e30)
PLASMA_VALIDATION_BOUNDS: dict[str, tuple[float, float]] = {
    "s0": (1e-5, 1e-1),
    "k": (1e-1, 1e20),  # Main training range from PLASMA_K_CONFIG
    "r": (1e-5, 1e-1),
    "d0": (1e-6, 1e-5),
    "s_CVD": (1e-7, 1e-5),
}

# Default bounds (for backwards compatibility)
DEFAULT_VALIDATION_BOUNDS: dict[str, tuple[float, float]] = THERMAL_VALIDATION_BOUNDS


# use to get a decent dose for all thermal cases
def thermal_dose_sampler(rng: np.random.Generator) -> float:
    """Sample a thermal dose value from a log-uniform distribution."""
    return float(1 / 8 * rng.uniform(0.3, 3))


# use to get a decent dose for all recombination cases without CVD
def plasma_dose_sampler(s0, r, rng: np.random.Generator) -> float:
    """Sample a plasma dose value from a log-uniform distribution."""
    return float(1 / 8 + r / s0 * uniform_log_sample(1e-1, 1e1, rng))


# use to get a decent dose for all recombination cases with CVD
def plasma_CVD_sampler(s0_CVD, rng: np.random.Generator) -> float:
    """Sample a plasma CVD value from a log-uniform distribution."""
    return float(8 * 1e7 / s0_CVD * uniform_log_sample(1e-1, 1e0, rng))


# sets a physical max d0, such to keep in normal ranges
def d0_sampler(s0, rng: np.random.Generator) -> float:
    """Sample a d0 value from a log-uniform distribution."""
    return uniform_log_sample(1e-6, 1e-5, rng)


# sets a physical max s_CVD, such to keep in normal ranges
def CVD_sampler(s0, rng: np.random.Generator) -> float:
    """Sample a CVD value from a log-uniform distribution."""
    return uniform_log_sample(1e-7, 1e-5, rng)


# as r increases, the dose should increase exponentially to make sure there is
# an actuall difference in the profiles. This sampler is used to get a decent dose
# for all
def recombination_dose_sampler(r) -> float:
    """Sample a multiplier value from a log-uniform distribution."""
    return 1 + 2 ** ((5 + np.log10(r)) * 5)


DEFAULT_PARAMETER_COMBINATIONS: tuple[str, ...] = (
    "",
    "d0",
    "s0_CVD",
    "d0 s0_CVD",
    "r",
    "r d0",
    "r d0 s0_CVD",
    "r s0_CVD",
)

_DATASET_TOKEN_ORDER = ("r", "d0", "s_CVD")
_DATASET_TOKEN_ALIASES = {
    "base": "",
    "s0_CVD": "s_CVD",
    "s_CVD": "s_CVD",
}


def _coerce_csv_value(value: object) -> object:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return ",".join(str(item) for item in value.tolist())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return ",".join(str(item) for item in value)
    return str(value)


def _coerce_metric_value(value: object) -> float | None:
    try:
        metric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not np.isfinite(metric):
        return None
    return metric


def _normalize_parameter_token(token: str) -> str:
    normalized = token.strip()
    if not normalized:
        return ""
    return _DATASET_TOKEN_ALIASES.get(normalized, normalized)


def parse_parameter_combination(
    parameter_combination: str | Sequence[str],
) -> tuple[str, ...]:
    """Parse a user-facing parameter combination into canonical active names.

    Parameters
    ----------
    parameter_combination : str or Sequence[str]
        Combination expressed either as a whitespace-separated string such as
        ``"r d0 s0_CVD"`` or as a dataset-style token such as ``"r_d0_s0_CVD"``.

    Returns
    -------
    tuple[str, ...]
        Canonical active parameter tuple including the required base
        parameters ``("s0", "k")``.
    """
    if isinstance(parameter_combination, str):
        text = parameter_combination.strip()
        if text in {"", "base"}:
            tokens: list[str] = []
        elif any(separator in text for separator in (" ", ",")):
            tokens = [
                _normalize_parameter_token(token)
                for token in text.replace(",", " ").split()
                if token.strip()
            ]
        else:
            remainder = text
            tokens = []
            dataset_tokens = ("s0_CVD", "d0", "r", "s_CVD")
            while remainder:
                matched = False
                for token in dataset_tokens:
                    if remainder.startswith(token):
                        normalized = _normalize_parameter_token(token)
                        if normalized:
                            tokens.append(normalized)
                        remainder = remainder[len(token) :]
                        remainder = remainder.removeprefix("_")
                        matched = True
                        break
                if not matched:
                    raise ValueError(
                        f"Unknown dataset token in parameter combination: {remainder}"
                    )
    else:
        tokens = [
            _normalize_parameter_token(token)
            for token in parameter_combination
            if token
        ]

    optional = [token for token in tokens if token]
    return canonicalize_param_names(["s0", "k", *optional])


def parameter_combination_name(parameter_combination: str | Sequence[str]) -> str:
    """Return the repo-style dataset name for a parameter combination."""
    active_names = parse_parameter_combination(parameter_combination)
    optional = [name for name in _DATASET_TOKEN_ORDER if name in active_names]
    if not optional:
        return "base"
    tokens = ["s0_CVD" if name == "s_CVD" else name for name in optional]
    return "_".join(tokens)


def _get_validation_bounds_for_combination(
    parameter_combination: str | Sequence[str],
) -> dict[str, tuple[float, float]]:
    """Select appropriate validation bounds based on parameter combination.

    Returns PLASMA_VALIDATION_BOUNDS if "r" is active (plasma case),
    otherwise returns THERMAL_VALIDATION_BOUNDS.

    Parameters
    ----------
    parameter_combination : str or Sequence[str]
        The parameter combination to check.

    Returns
    -------
    dict[str, tuple[float, float]]
        The appropriate bounds dictionary.
    """
    active_names = parse_parameter_combination(parameter_combination)
    if "r" in active_names:
        return PLASMA_VALIDATION_BOUNDS
    else:
        return THERMAL_VALIDATION_BOUNDS


def make_parameter_combination_config(
    parameter_combination: str | Sequence[str],
    bounds: Mapping[str, tuple[float, float]],
    *,
    fixed_params: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Build a validated config for a dataset-style parameter combination."""
    active_names = parse_parameter_combination(parameter_combination)
    fixed = dict(fixed_params or {})
    free_names = [name for name in active_names if name not in fixed]
    active_bounds = {name: bounds[name] for name in free_names}

    constraint = None
    if any(name in active_names for name in ("d0", "s_CVD")):
        constraint = default_physical_constraint

    return make_config(
        names=free_names,
        bounds=active_bounds,
        fixed_params=fixed,
        constraint=constraint,
    )


def default_dose_ratios(
    observation_count: int,
    *,
    max_dose_ratio: float = 10.0,
) -> tuple[float, ...]:
    """Build a log-spaced dose series from 1 to max_dose_ratio."""
    if observation_count <= 0:
        raise ValueError("observation_count must be positive.")
    if max_dose_ratio <= 0:
        raise ValueError("max_dose_ratio must be strictly positive.")
    if observation_count == 1:
        return (1.0,)
    exponents = np.linspace(0.0, 1.0, observation_count)
    return tuple(float(max_dose_ratio**value) for value in exponents)


def _sampling_constraint_from_config(config: Mapping[str, object]):
    constraint = config.get("constraint")
    fixed_params = config.get("fixed_params", {})
    if constraint is None:
        return None

    def wrapped(sampled_params: Mapping[str, float]) -> bool:
        full_params = dict(fixed_params)
        full_params.update(sampled_params)
        return bool(constraint(full_params))

    return wrapped


def _make_case_trackers(case: Mapping[str, object]):
    tracker_config = case.get("tracker_config")
    if not isinstance(tracker_config, Mapping):
        tracker = case.get("tracker")
        if tracker is None:
            return NullTracker(), NullTracker()
        return NullTracker(), tracker

    kind = tracker_config.get("kind", "mlflow")
    if kind != "mlflow":
        raise ValueError(f"Unsupported tracker kind: {kind}")

    tracker_kwargs = {
        "experiment_name": tracker_config.get("experiment_name"),
        "run_name": tracker_config.get("run_name"),
        "tags": tracker_config.get("tags"),
        "nested": bool(tracker_config.get("nested", False)),
        "artifact_tmp_dir": tracker_config.get("artifact_tmp_dir"),
    }
    return MLflowTracker(**tracker_kwargs), MLflowTracker(**tracker_kwargs)


def _serialize_tracker_artifact(payload: Mapping[str, object]) -> dict[str, object]:
    return {key: _coerce_csv_value(value) for key, value in payload.items()}


def build_synthetic_validation_cases(
    *,
    parameter_combinations: Sequence[
        str | Sequence[str]
    ] = DEFAULT_PARAMETER_COMBINATIONS,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    n_cases_per_configuration: int,
    xi_obs,
    sigma_noise: float | Sequence[float] | Sequence[Sequence[float]],
    observation_counts: Sequence[int] = (1, 2, 3),
    max_dose_ratio: float = 10.0,
    dose_ratios_by_count: Mapping[int, Sequence[float]] | None = None,
    fixed_params_by_configuration: Mapping[str, Mapping[str, float]] | None = None,
    nwalkers: int = 64,
    nsteps: int = 5000,
    burn_frac: float = 0.25,
    AR: int = 1000,
    physics_grid_size: int = 1000,
    random_state=None,
    tracker_config: Mapping[str, object] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> list[dict[str, object]]:
    """Build a large synthetic validation sweep across configurations.

    Each sampled truth is reused across every requested observation count for
    the same parameter combination, which makes identifiability comparisons
    between 1-, 2-, and 3-profile runs easier.

    Notes
    -----
    If bounds is not provided, automatically selects PLASMA_VALIDATION_BOUNDS
    or THERMAL_VALIDATION_BOUNDS based on whether "r" is active in each
    parameter combination. This ensures k is bounded to (1e-5, 1e1) for
    thermal cases and (1e-5, 1e30) for plasma cases, matching the surrogate
    model training ranges.
    """
    rng = np.random.default_rng(random_state)
    base_metadata = dict(metadata or {})
    fixed_lookup = dict(fixed_params_by_configuration or {})
    cases: list[dict[str, object]] = []

    for combination in parameter_combinations:
        combination_name = parameter_combination_name(combination)
        # Select appropriate bounds based on parameter combination
        combination_bounds = (
            bounds
            if bounds is not None
            else _get_validation_bounds_for_combination(combination)
        )
        config = make_parameter_combination_config(
            combination,
            combination_bounds,
            fixed_params=fixed_lookup.get(combination_name),
        )
        sample_bounds = {
            name: combination_bounds[name]
            for name in config["names"]  # type: ignore[index]
        }
        truths = sample_log_uniform_parameters(
            n_cases_per_configuration,
            sample_bounds,
            constraint=_sampling_constraint_from_config(config),
            random_state=int(rng.integers(0, 2**31 - 1)),
        )

        resolved_param_names = resolve_config_param_names(config)

        ss = np.random.SeedSequence(random_state)
        child_seeds = ss.spawn(len(truths))

        for truth_index, true_params in enumerate(truths):
            for observation_count in observation_counts:
                if (
                    dose_ratios_by_count is not None
                    and observation_count in dose_ratios_by_count
                ):
                    temp_ratios = tuple(
                        float(value)
                        for value in dose_ratios_by_count[observation_count]
                    )
                else:
                    if "r" not in true_params:
                        max_ratio = 2
                        temp_ratios = default_dose_ratios(
                            observation_count, max_dose_ratio=max_ratio
                        )
                    elif "r" in true_params:
                        max_ratio = recombination_dose_sampler(true_params["r"])
                        temp_ratios = default_dose_ratios(
                            observation_count, max_dose_ratio=max_ratio
                        )

                dose_ratios = temp_ratios

                # Apply dose sampler based on active parameters
                case_rng = np.random.default_rng(child_seeds[truth_index])

                # Determine which dose sampler to apply based on active parameters
                if "r" in true_params and "s0" in true_params:
                    if "s_CVD" in true_params:
                        # Plasma case with CVD
                        base_dose = plasma_CVD_sampler(true_params["s_CVD"], case_rng)
                    else:
                        # Plasma case without CVD
                        base_dose = plasma_dose_sampler(
                            true_params["s0"], true_params["r"], case_rng
                        )
                    # Scale the dose ratios by the base dose
                elif "s0" in true_params and "r" not in true_params:
                    # Thermal case (base case with only s0, k)
                    base_dose = thermal_dose_sampler(case_rng)

                true_params["k"] = base_dose

                case_seed = child_seeds[truth_index]
                case_id = f"{combination_name}_obs{observation_count}_{truth_index:04d}"
                synthetic_case = generate_synthetic_multidose_profile_case(
                    config=config,
                    true_params=true_params,
                    xi_obs=xi_obs,
                    dose_ratios=dose_ratios,
                    sigma_noise=sigma_noise,
                    AR=AR,
                    physics_grid_size=physics_grid_size,
                    random_state=case_seed,
                    metadata={
                        "source": "synthetic",
                        "parameter_combination": combination_name,
                        "active_parameters": ",".join(resolved_param_names),
                        "observation_count": observation_count,
                        "dose_ratios": ",".join(
                            f"{value:.6g}" for value in dose_ratios
                        ),
                        "truth_index": truth_index,
                        **base_metadata,
                    },
                )
                synthetic_case.update(
                    {
                        "case_id": case_id,
                        "nwalkers": nwalkers,
                        "nsteps": nsteps,
                        "burn_frac": burn_frac,
                        "random_state": case_seed,
                    }
                )
                if tracker_config is not None:
                    tags = dict(tracker_config.get("tags") or {})  # type: ignore[union-attr]
                    tags.update(
                        {
                            "workflow": "synthetic_validation",
                            "parameter_combination": combination_name,
                            "observation_count": str(observation_count),
                        }
                    )
                    synthetic_case["tracker_config"] = {
                        "kind": "mlflow",
                        "experiment_name": tracker_config.get("experiment_name"),
                        "run_name": (
                            f"{tracker_config.get('run_name_prefix', 'validation')}"
                            f"_{case_id}"
                        ),
                        "nested": bool(tracker_config.get("nested", False)),
                        "artifact_tmp_dir": tracker_config.get("artifact_tmp_dir"),
                        "tags": tags,
                    }
                cases.append(synthetic_case)

    return cases


def sample_log_uniform_parameters(
    n_cases: int,
    bounds: Mapping[str, tuple[float, float]],
    *,
    constraint=None,
    random_state=None,
) -> list[dict[str, float]]:
    """Generate random parameter samples from log-uniform distributions.

    Creates n_cases parameter dictionaries by sampling each parameter
    uniformly in log10-space within specified bounds. Optionally applies
    a constraint function to filter invalid cases. Uses specialized samplers
    for d0 and s_CVD to ensure physically reasonable parameter ranges.

    Parameters
    ----------
    n_cases : int
        Number of valid parameter cases to generate.
    bounds : Mapping[str, tuple[float, float]]
        Parameter name to (lower, upper) bound pairs for log-uniform sampling.
    constraint : callable, optional
        Constraint function taking param dict and returning bool.
        If provided, only cases satisfying constraint are included.
    random_state : int or np.random.Generator, optional
        Random seed or generator for reproducibility.

    Returns
    -------
    list[dict[str, float]]
        List of n_cases dictionaries, each mapping parameter names to
        float values sampled from log-uniform distributions.

    Examples
    --------
    >>> bounds = {'d0': (0.1, 10.0), 's0': (0.01, 1.0)}
    >>> cases = sample_log_uniform_parameters(5, bounds, random_state=42)
    >>> len(cases)
    5
    >>> all('d0' in c and 's0' in c for c in cases)
    True
    """
    rng = np.random.default_rng(random_state)
    cases: list[dict[str, float]] = []
    while len(cases) < n_cases:
        case = {}
        for name, (lo, hi) in bounds.items():
            if name == "d0" and "s0" in bounds:
                # d0 will be sampled after s0 using d0_sampler
                continue
            elif name == "s_CVD" and "s0" in bounds:
                # s_CVD will be sampled after s0 using CVD_sampler
                continue
            elif name == "k" and "s0" in bounds:
                # k will be sampled after s0 using k_sampler
                continue
            else:
                case[name] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))

        # Now apply specialized samplers for constrained parameters
        if "d0" in bounds and "s0" in case:
            case["d0"] = d0_sampler(case["s0"], rng)
        if "s_CVD" in bounds and "s0" in case:
            case["s_CVD"] = CVD_sampler(case["s0"], rng)

        if constraint is not None and not bool(constraint(case)):
            continue
        cases.append(case)
    return cases


def summarize_inference_row(
    *,
    case_id,
    config: Mapping[str, object],
    results: Mapping[str, object],
    true_params: Mapping[str, float] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Format MCMC inference results into a summary dictionary row.

    Extracts and formats key inference outputs (BIC, MAP estimates, etc.)
    along with fixed parameters, true values, and errors into a single
    dictionary suitable for CSV export or result aggregation.

    Parameters
    ----------
    case_id : object
        Identifier for the inference case (arbitrary type).
    config : Mapping[str, object]
        Configuration dict with 'names' and optional 'fixed_params'.
    results : Mapping[str, object]
        MCMC results dict containing 'bic', 'map', 'acceptance_fraction',
        'runtime_seconds', and optionally 'parameter_names'.
    true_params : Mapping[str, float], optional
        True parameter values for computing absolute/relative errors.
    metadata : Mapping[str, object], optional
        Additional metadata to include in output row.

    Returns
    -------
    dict[str, object]
        Summary row with keys: case_id, BIC metrics, parameter MAP estimates,
        and error metrics (if true_params provided).

    Examples
    --------
    >>> config = {'names': ['d0', 's0'], 'fixed_params': {}}
    >>> results = {
    ...     'bic': 150.5,
    ...     'map': np.array([1.0, 0.5]),
    ...     'acceptance_fraction': 0.25,
    ...     'runtime_seconds': 60.0
    ... }
    >>> row = summarize_inference_row(
    ...     case_id=1,
    ...     config=config,
    ...     results=results,
    ...     true_params={'d0': 1.05, 's0': 0.48}
    ... )
    >>> row['bic']  # doctest: +SKIP
    150.5
    """
    row: dict[str, object] = {
        "case_id": case_id,
        "bic": results.get("bic"),
        "max_loglike": results.get("max_loglike"),
        "n_parameters": results.get("n_parameters"),
        "n_observations": results.get("n_observations"),
        "acceptance_fraction": results.get("acceptance_fraction"),
        "thin": results.get("thin"),
        "runtime_seconds": results.get("runtime_seconds"),
    }

    for name, value in config.get("fixed_params", {}).items():  # type: ignore[union-attr]
        row[f"{name}_fixed"] = value

    for index, name in enumerate(results.get("parameter_names", config["names"])):  # type: ignore[index]
        estimate = results["map"][index]  # type: ignore[index]
        row[f"{name}_map"] = float(estimate)

        posterior_std = results.get("posterior_std_log")
        if posterior_std is not None:
            std_value = float(posterior_std[index])  # type: ignore[index]
            row[f"{name}_std_log"] = std_value
        if true_params is not None and name in true_params:
            truth = float(true_params[name])
            row[f"{name}_true"] = truth
            row[f"{name}_abs_err"] = abs(float(estimate) - truth)
            row[f"{name}_rel_err_per"] = (
                abs(float(estimate) - truth) / max(truth, 1e-12) * 100.0
            )

    if true_params is not None:
        for name, truth in true_params.items():
            row.setdefault(f"{name}_true", float(truth))

    row.update(dict(metadata or {}))
    return row


def run_inference_case(case: Mapping[str, object]) -> dict[str, object]:
    """Execute MCMC inference for a single test case.

    Runs a complete MCMC inference workflow given a case specification.
    Loads or builds the surrogate model, executes MCMC sampling, and
    summarizes results into a single dictionary row.

    Parameters
    ----------
    case : Mapping[str, object]
        Dictionary containing:
        - 'config': MCMC configuration dict
        - 'model': (optional) Pre-built surrogate model; if None, built from config
        - 'observations': Likelihood terms or observation data
        - 'xi_obs', 'theta_obs', 'theta_sigma': Observation arrays
        - 'nwalkers', 'nsteps', 'burn_frac': MCMC hyperparameters
        - 'initial_estimates', 'initial_spreads': Starting values
        - 'random_state': RNG seed
        - 'true_params': (optional) Ground truth for error computation
        - 'metadata': (optional) Additional info to include in output
        - 'case_id': (optional) Case identifier

    Returns
    -------
    dict[str, object]
        Summary row from summarize_inference_row with MCMC results.

    Examples
    --------
    >>> case = {
    ...     'case_id': 1,
    ...     'config': config_dict,
    ...     'theta_obs': obs_array,
    ...     'xi_obs': xi_array,
    ...     'nwalkers': 64,
    ...     'nsteps': 2000
    ... }
    >>> row = run_inference_case(case)  # doctest: +SKIP
    >>> 'bic' in row and 'd0_map' in row  # doctest: +SKIP
    True
    """
    config = case["config"]
    model = case.get("model")
    if model is None:
        model = build_surrogate(config)  # type: ignore[arg-type]

    case_tracker, mcmc_tracker = _make_case_trackers(case)
    status = "FAILED"
    try:
        case_tracker.start_run()
        case_tracker.log_params(
            {
                "case_id": case.get("case_id"),
                "workflow": "batch_validation",
                "parameter_combination": case.get("metadata", {}).get(
                    "parameter_combination"
                )
                if isinstance(case.get("metadata"), Mapping)
                else None,
                "observation_count": case.get("metadata", {}).get("observation_count")
                if isinstance(case.get("metadata"), Mapping)
                else None,
            }
        )
        true_params = case.get("true_params")
        if isinstance(true_params, Mapping):
            case_tracker.log_dict(
                _serialize_tracker_artifact(
                    {f"{name}_true": value for name, value in true_params.items()}
                ),
                "synthetic_truth.json",
            )

        random_state = case.get("random_state")
        if random_state is not None and not isinstance(
            random_state, np.random.Generator
        ):
            random_state = np.random.default_rng(random_state)

        results = run_mcmc(
            model=model,
            config=config,  # type: ignore[arg-type]
            observations=case.get("observations"),
            xi_obs=case.get("xi_obs"),
            theta_obs=case.get("theta_obs"),
            theta_sigma=case.get("theta_sigma"),
            nwalkers=case.get("nwalkers", 64),
            nsteps=case.get("nsteps", 5000),
            burn_frac=case.get("burn_frac", 0.25),
            initial_estimates=case.get("initial_estimates"),
            initial_spreads=case.get("initial_spreads"),
            init_theta_log=case.get("init_theta_log"),
            random_state=random_state,
            tracker=mcmc_tracker,
        )

        row = summarize_inference_row(
            case_id=case.get("case_id"),
            config=config,  # type: ignore[arg-type]
            results=results,
            true_params=true_params if isinstance(true_params, Mapping) else None,
            metadata=case.get("metadata"),
        )
        case_tracker.log_metrics(
            {
                "bic": row.get("bic"),
                "max_loglike": row.get("max_loglike"),
                "acceptance_fraction": row.get("acceptance_fraction"),
                "runtime_seconds": row.get("runtime_seconds"),
            }
        )
        case_tracker.log_dict(_serialize_tracker_artifact(row), "case_summary.json")
        status = "FINISHED"
        return row
    finally:
        case_tracker.end_run(status=status)


def run_parallel_validation(
    cases: Sequence[Mapping[str, object]],
    *,
    output_path: str | os.PathLike[str] | None = None,
    max_workers: int | None = None,
    progress: bool = True,
) -> list[dict[str, object]]:
    """Execute MCMC inference for multiple cases in parallel.

    Distributes inference cases across available CPU cores using a process
    pool. Streams results to an optional CSV file as they complete.
    Provides progress feedback with elapsed and estimated remaining time.

    Parameters
    ----------
    cases : Sequence[Mapping[str, object]]
        List of case specifications, each compatible with run_inference_case.
    output_path : str or PathLike, optional
        CSV file path for streaming results. If provided, results are written
        to CSV as they complete (one row per case).
    max_workers : int, optional
        Maximum number of worker processes. Defaults to os.cpu_count().
    progress : bool, optional
        Whether to print progress messages to stdout. Default True.

    Returns
    -------
    list[dict[str, object]]
        List of summary rows from all completed inference cases
        (order may differ from input cases due to parallel completion).

    Notes
    -----
    Results are written to CSV incrementally as they complete, ensuring
    data is not lost if execution is interrupted. Progress messages show
    case completion index, case ID, elapsed time, and ETA.

    Examples
    --------
    >>> cases = [case1_dict, case2_dict, case3_dict]
    >>> results = run_parallel_validation(
    ...     cases,
    ...     output_path='results.csv',
    ...     max_workers=4,
    ...     progress=True
    ... )  # doctest: +SKIP
    >>> len(results) == len(cases)  # doctest: +SKIP
    True
    """
    rows: list[dict[str, object]] = []
    start_total = time.time()

    writer = None
    handle = None
    fieldnames: list[str] = []
    try:
        if output_path is not None:
            handle = open(output_path, "w", newline="", encoding="utf-8")

        with ProcessPoolExecutor(max_workers=max_workers or os.cpu_count()) as executor:
            futures = [executor.submit(run_inference_case, case) for case in cases]

            for completed, future in enumerate(as_completed(futures), start=1):
                row = future.result()
                rows.append(row)

                if handle is not None:
                    rewrote_file = False
                    new_keys = [key for key in row if key not in fieldnames]
                    if new_keys:
                        fieldnames.extend(new_keys)
                        handle.seek(0)
                        handle.truncate()
                        writer = csv.DictWriter(handle, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(
                            [
                                {
                                    key: _coerce_csv_value(value)
                                    for key, value in entry.items()
                                }
                                for entry in rows
                            ]
                        )
                        rewrote_file = True
                    elif writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
                        fieldnames = list(row.keys())
                        writer.writeheader()
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=fieldnames)
                    if not rewrote_file:
                        writer.writerow(
                            {
                                key: _coerce_csv_value(value)
                                for key, value in row.items()
                            }
                        )
                    handle.flush()

                if progress:
                    elapsed = time.time() - start_total
                    avg = elapsed / completed
                    remaining = avg * (len(cases) - completed)
                    print(
                        f"[{completed}/{len(cases)}] case={row.get('case_id')} "
                        f"elapsed={elapsed / 60:.1f} min eta={remaining / 60:.1f} min"
                    )
    finally:
        if handle is not None:
            handle.close()

    return rows


def summarize_validation_sweep(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Aggregate validation rows overall and by configuration/profile count."""
    groups: dict[tuple[object, object], list[Mapping[str, object]]] = {}
    for row in rows:
        key = (row.get("parameter_combination"), row.get("observation_count"))
        groups.setdefault(key, []).append(row)

    def summarize_group(entries: Sequence[Mapping[str, object]]) -> dict[str, object]:
        summary: dict[str, object] = {"count": len(entries)}
        for source_key in (
            "bic",
            "runtime_seconds",
            "acceptance_fraction",
            "max_loglike",
        ):
            values = [
                metric
                for metric in (
                    _coerce_metric_value(entry.get(source_key)) for entry in entries
                )
                if metric is not None
            ]
            if values:
                summary[f"mean_{source_key}"] = float(np.mean(values))
                summary[f"median_{source_key}"] = float(np.median(values))

        rel_err_keys = sorted(
            {
                key
                for entry in entries
                for key in entry
                if isinstance(key, str) and key.endswith("_rel_err_per")
            }
        )
        for key in rel_err_keys:
            values = [
                metric
                for metric in (
                    _coerce_metric_value(entry.get(key)) for entry in entries
                )
                if metric is not None
            ]
            if values:
                summary[f"mean_{key}"] = float(np.mean(values))
                summary[f"median_{key}"] = float(np.median(values))
        return summary

    by_group = []
    for (parameter_combination, observation_count), entries in sorted(
        groups.items(),
        key=lambda item: (
            str(item[0][0]),
            -1 if item[0][1] is None else int(item[0][1]),
        ),
    ):
        group_summary = summarize_group(entries)
        group_summary["parameter_combination"] = parameter_combination
        group_summary["observation_count"] = observation_count
        by_group.append(group_summary)

    overall = summarize_group(rows)
    overall["total_cases"] = len(rows)
    return {"overall": overall, "by_group": by_group}


def run_synthetic_validation_sweep(
    *,
    parameter_combinations: Sequence[
        str | Sequence[str]
    ] = DEFAULT_PARAMETER_COMBINATIONS,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    n_cases_per_configuration: int,
    xi_obs,
    sigma_noise: float | Sequence[float] | Sequence[Sequence[float]],
    observation_counts: Sequence[int] = (1, 2, 3),
    max_dose_ratio: float = 10.0,
    dose_ratios_by_count: Mapping[int, Sequence[float]] | None = None,
    fixed_params_by_configuration: Mapping[str, Mapping[str, float]] | None = None,
    nwalkers: int = 64,
    nsteps: int = 5000,
    burn_frac: float = 0.25,
    AR: int = 1000,
    physics_grid_size: int = 1000,
    output_path: str | os.PathLike[str] | None = None,
    max_workers: int | None = None,
    progress: bool = True,
    experiment_name: str | None = None,
    run_name: str | None = None,
    tracking_uri: str | None = None,
    artifact_tmp_dir: str | os.PathLike[str] | None = None,
    skip_mlflow: bool = False,
    random_state=None,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Run a full synthetic validation sweep and optionally log it to MLflow.

    Parameters
    ----------
    bounds : Mapping[str, tuple[float, float]], optional
        Custom bounds to override automatic selection. If None (default),
        automatically selects PLASMA_VALIDATION_BOUNDS or THERMAL_VALIDATION_BOUNDS
        based on whether "r" is active in each parameter combination.
    """
    if tracking_uri is not None and not skip_mlflow:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)

    child_tracker_config = None
    parent_tracker = NullTracker()
    if not skip_mlflow:
        child_tracker_config = {
            "experiment_name": experiment_name,
            "run_name_prefix": run_name or "synthetic_validation",
            "artifact_tmp_dir": artifact_tmp_dir,
            "tags": {
                "workflow": "synthetic_validation",
            },
        }
        parent_tracker = MLflowTracker(
            experiment_name=experiment_name,
            run_name=run_name,
            tags={"workflow": "synthetic_validation"},
            artifact_tmp_dir=artifact_tmp_dir,
        )

    cases = build_synthetic_validation_cases(
        parameter_combinations=parameter_combinations,
        bounds=bounds,
        n_cases_per_configuration=n_cases_per_configuration,
        xi_obs=xi_obs,
        sigma_noise=sigma_noise,
        observation_counts=observation_counts,
        max_dose_ratio=max_dose_ratio,
        dose_ratios_by_count=dose_ratios_by_count,
        fixed_params_by_configuration=fixed_params_by_configuration,
        nwalkers=nwalkers,
        nsteps=nsteps,
        burn_frac=burn_frac,
        AR=AR,
        physics_grid_size=physics_grid_size,
        random_state=random_state,
        tracker_config=child_tracker_config,
        metadata=metadata,
    )

    with parent_tracker:
        parent_tracker.log_params(
            {
                "n_cases_per_configuration": n_cases_per_configuration,
                "nwalkers": nwalkers,
                "nsteps": nsteps,
                "burn_frac": burn_frac,
                "max_dose_ratio": max_dose_ratio,
                "num_parameter_combinations": len(parameter_combinations),
                "num_observation_counts": len(observation_counts),
                "total_cases": len(cases),
            }
        )
        parent_tracker.log_dict(
            {
                "parameter_combinations": [
                    parameter_combination_name(item) for item in parameter_combinations
                ],
                "observation_counts": list(observation_counts),
                "bounds": dict(bounds)
                if bounds is not None
                else "auto-selected per combination",
                "metadata": dict(metadata or {}),
            },
            "synthetic_validation_config.json",
        )

        rows = run_parallel_validation(
            cases,
            output_path=output_path,
            max_workers=max_workers,
            progress=progress,
        )
        summary = summarize_validation_sweep(rows)
        parent_tracker.log_metrics(summary["overall"])
        parent_tracker.log_dict(summary, "synthetic_validation_summary.json")
        if output_path is not None and os.path.exists(output_path):
            parent_tracker.log_artifact(str(output_path), artifact_path="results")

    return {
        "cases": cases,
        "rows": rows,
        "summary": summary,
    }
