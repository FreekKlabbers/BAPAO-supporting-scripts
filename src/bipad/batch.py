from __future__ import annotations

import csv
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from bipad.mcmc import run_mcmc
from bipad.registry import build_surrogate


def sample_log_uniform_parameters(
    n_cases: int,
    bounds: Mapping[str, tuple[float, float]],
    *,
    random_state=None,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(random_state)
    cases: list[dict[str, float]] = []
    for _ in range(n_cases):
        case = {}
        for name, (lo, hi) in bounds.items():
            case[name] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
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
