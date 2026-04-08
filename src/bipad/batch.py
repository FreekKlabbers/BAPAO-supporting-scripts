"""Batch inference and validation workflows.

This module provides functions for running parallel MCMC inference across
multiple test cases, managing output collection, and summarizing results.
Supports distributed evaluation with progress tracking and CSV output.

Key Functions:
  sample_log_uniform_parameters: Generate random parameter samples in log-uniform space
  run_inference_case: Execute MCMC inference for a single test case
  run_parallel_validation: Run multiple inference cases in parallel
  summarize_inference_row: Format inference results into a summary row
"""

from __future__ import annotations

import csv
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from bipad.mcmc import run_mcmc
from bipad.registry import build_surrogate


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
    a constraint function to filter invalid cases.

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
            case[name] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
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
        "acceptance_fraction": results.get("acceptance_fraction"),
        "runtime_seconds": results.get("runtime_seconds"),
    }

    for name, value in config.get("fixed_params", {}).items():  # type: ignore[union-attr]
        row[f"{name}_fixed"] = value

    for index, name in enumerate(results.get("parameter_names", config["names"])):  # type: ignore[index]
        estimate = results["map"][index]  # type: ignore[index]
        row[f"{name}_map"] = float(estimate)
        if true_params is not None and name in true_params:
            truth = float(true_params[name])
            row[f"{name}_true"] = truth
            row[f"{name}_abs_err"] = abs(float(estimate) - truth)
            row[f"{name}_rel_err_%"] = abs(float(estimate) - truth) / max(truth, 1e-12) * 100.0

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
        random_state=case.get("random_state"),
        tracker=case.get("tracker"),
    )

    return summarize_inference_row(
        case_id=case.get("case_id"),
        config=config,  # type: ignore[arg-type]
        results=results,
        true_params=case.get("true_params"),
        metadata=case.get("metadata"),
    )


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
    try:
        if output_path is not None:
            handle = open(output_path, "w", newline="", encoding="utf-8")

        with ProcessPoolExecutor(max_workers=max_workers or os.cpu_count()) as executor:
            futures = [executor.submit(run_inference_case, case) for case in cases]

            for completed, future in enumerate(as_completed(futures), start=1):
                row = future.result()
                rows.append(row)

                if handle is not None:
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
                        writer.writeheader()
                    writer.writerow(row)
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
