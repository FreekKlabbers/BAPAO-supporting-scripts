from __future__ import annotations

import csv
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from bipad.mcmc import run_mcmc
from bipad.parameters import validate_config
from bipad.physics import PhysicsModel
from bipad.plotting import (
    plot_bic_comparison,
    plot_chain_traces,
    plot_pairwise_posteriors,
    plot_profile_fit,
)
from bipad.presets import make_config, single_profile_observation
from bipad.registry import build_surrogate
from bipad.tracking import NullTracker

ThermalTrackerFactory = Callable[[str, str], object]

DEFAULT_THERMAL_BOUNDS = {
    "s0": (1e-5, 1e-1),
    "k": (1e-5, 1e1),
}

DEFAULT_THERMAL_DESORPTION_BOUNDS = {
    "s0": (1e-5, 1e-1),
    "k": (1e-5, 1e1),
    "d0": (1e-8, 1e-1),
}


@dataclass(frozen=True)
class ThermalModelSpec:
    name: str
    label: str
    config: Mapping[str, object]


def load_thermal_profile_csv(path) -> dict[str, object]:
    csv_path = Path(path)
    xi_obs = []
    theta_obs = []

    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No CSV header found in {csv_path}.")
        if "Distance" not in reader.fieldnames or "Normalized signal" not in reader.fieldnames:
            raise ValueError(
                f"{csv_path} must contain 'Distance' and 'Normalized signal' columns. "
                f"Found {reader.fieldnames}."
            )

        for row in reader:
            xi_obs.append(float(row["Distance"]))
            theta_obs.append(float(row["Normalized signal"]))

    xi = np.asarray(xi_obs, dtype=float)
    theta = np.asarray(theta_obs, dtype=float)

    if xi.size == 0:
        raise ValueError(f"{csv_path} did not contain any observations.")

    return {
        "dataset_name": csv_path.stem,
        "source_path": str(csv_path.resolve()),
        "xi_obs": xi,
        "theta_obs": theta,
        "num_points": int(xi.size),
    }


def build_thermal_comparison_specs(
    *,
    bounds_sk: Mapping[str, tuple[float, float]] | None = None,
    bounds_skd0: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[ThermalModelSpec, ThermalModelSpec]:
    sk_config = make_config(
        names=["s0", "k"],
        bounds=bounds_sk or DEFAULT_THERMAL_BOUNDS,
    )
    skd0_config = make_config(
        names=["s0", "k", "d0"],
        bounds=bounds_skd0 or DEFAULT_THERMAL_DESORPTION_BOUNDS,
    )
    return (
        ThermalModelSpec(name="thermal_sk", label="(s0, k)", config=sk_config),
        ThermalModelSpec(name="thermal_skd0", label="(s0, k, d0)", config=skd0_config),
    )


def summarize_posterior(results: Mapping[str, object]) -> dict[str, object]:
    samples = np.asarray(results["samples"], dtype=float)
    parameter_names = list(results["parameter_names"])
    summary: dict[str, object] = {
        "bic": results["bic"],
        "max_loglike": results["max_loglike"],
        "acceptance_fraction": results["acceptance_fraction"],
        "runtime_seconds": results["runtime_seconds"],
        "parameter_names": parameter_names,
        "map": {},
        "mle": {},
        "posterior_mean": {},
        "posterior_std": {},
        "posterior_p16": {},
        "posterior_p50": {},
        "posterior_p84": {},
    }

    map_values = np.asarray(results["map"], dtype=float)
    mle_values = np.asarray(results["mle"], dtype=float)

    for index, name in enumerate(parameter_names):
        values = samples[:, index]
        summary["map"][name] = float(map_values[index])  # type: ignore[index]
        summary["mle"][name] = float(mle_values[index])  # type: ignore[index]
        summary["posterior_mean"][name] = float(np.mean(values))  # type: ignore[index]
        summary["posterior_std"][name] = float(np.std(values))  # type: ignore[index]
        p16, p50, p84 = np.percentile(values, [16.0, 50.0, 84.0])
        summary["posterior_p16"][name] = float(p16)  # type: ignore[index]
        summary["posterior_p50"][name] = float(p50)  # type: ignore[index]
        summary["posterior_p84"][name] = float(p84)  # type: ignore[index]

    return summary


def compare_bic_runs(run_payloads: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    rows = []
    for name, payload in run_payloads.items():
        results = payload["results"]
        rows.append(
            {
                "name": name,
                "label": payload.get("label", name),
                "bic": float(results["bic"]),
                "max_loglike": float(results["max_loglike"]),
                "n_parameters": int(results["n_parameters"]),
            }
        )

    rows.sort(key=lambda row: row["bic"])
    best_bic = rows[0]["bic"]
    for row in rows:
        row["delta_bic"] = float(row["bic"] - best_bic)

    return {
        "rows": rows,
        "best_model": rows[0]["name"],
        "best_label": rows[0]["label"],
        "best_bic": rows[0]["bic"],
    }


def _save_json(payload: Mapping[str, object], path: Path):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def _to_physical_param_map(results: Mapping[str, object], key: str = "map") -> dict[str, float]:
    parameter_names = list(results["parameter_names"])
    values = np.asarray(results[key], dtype=float)
    return {name: float(values[index]) for index, name in enumerate(parameter_names)}


def _predict_surrogate_profile(
    model, xi_obs: np.ndarray, params: Mapping[str, float]
) -> np.ndarray:
    _, theta_pred = model.evaluate(
        xi_obs,
        **{name: np.asarray([value], dtype=float) for name, value in params.items()},
    )
    return np.asarray(theta_pred, dtype=float).reshape(-1)


def _metric_payload(prefix: str, params: Mapping[str, float]) -> dict[str, float]:
    return {f"{prefix}_{name}": float(value) for name, value in params.items()}


def _dataset_metadata(dataset: Mapping[str, object], theta_sigma: float) -> dict[str, object]:
    xi_obs = np.asarray(dataset["xi_obs"], dtype=float)
    theta_obs = np.asarray(dataset["theta_obs"], dtype=float)
    return {
        "dataset_name": dataset["dataset_name"],
        "source_path": dataset["source_path"],
        "num_points": dataset["num_points"],
        "theta_sigma": theta_sigma,
        "xi_min": float(np.min(xi_obs)),
        "xi_max": float(np.max(xi_obs)),
        "theta_min": float(np.min(theta_obs)),
        "theta_max": float(np.max(theta_obs)),
    }


def run_thermal_bic_comparison(
    dataset_path,
    *,
    theta_sigma: float = 0.03,
    ar: int = 1000,
    nwalkers: int = 64,
    nsteps: int = 4000,
    burn_frac: float = 0.25,
    postprocess_batch_size: int | None = None,
    output_dir=None,
    show_plots: bool = False,
    experiment_tracker=None,
    child_tracker_factory: ThermalTrackerFactory | None = None,
    model_specs: tuple[ThermalModelSpec, ThermalModelSpec] | None = None,
    surrogate_builder: Callable[[Mapping[str, object]], object] = build_surrogate,
    physics_model_factory: Callable[[int], object] = PhysicsModel,
    initial_estimates: Mapping[str, float] | None = None,
    initial_spreads: Mapping[str, float] | None = None,
) -> dict[str, object]:
    dataset = load_thermal_profile_csv(dataset_path)
    dataset_path = Path(dataset_path)
    output_root = (
        Path(output_dir)
        if output_dir is not None
        else (
            Path("experiments")
            / "output"
            / f"{dataset['dataset_name']}_{time.strftime('%Y%m%d-%H%M%S')}"
        )
    )
    output_root.mkdir(parents=True, exist_ok=True)

    tracker = experiment_tracker or NullTracker()
    observations = [
        single_profile_observation(
            dataset["xi_obs"],
            dataset["theta_obs"],
            theta_sigma,
        )
    ]

    if model_specs is None:
        model_specs = build_thermal_comparison_specs()

    status = "FAILED"
    tracker.start_run()
    try:
        dataset_metadata = _dataset_metadata(dataset, theta_sigma)
        tracker.log_params(
            {
                "dataset_name": dataset_metadata["dataset_name"],
                "dataset_points": dataset_metadata["num_points"],
                "theta_sigma": theta_sigma,
                "ar": ar,
                "nwalkers": nwalkers,
                "nsteps": nsteps,
                "burn_frac": burn_frac,
                "postprocess_batch_size": postprocess_batch_size,
            }
        )
        tracker.log_dict(dataset_metadata, "dataset_summary.json")
        tracker.log_artifact(str(dataset_path.resolve()), artifact_path="inputs")

        raw_profile_path = output_root / "observed_profile.png"
        plot_profile_fit(
            dataset["xi_obs"],
            dataset["theta_obs"],
            title=f"Observed thermal profile: {dataset['dataset_name']}",
            save_path=raw_profile_path,
            show_plot=show_plots,
        )
        tracker.log_artifact(str(raw_profile_path), artifact_path="inputs")

        physics_model = physics_model_factory(ar)
        run_payloads: dict[str, Mapping[str, object]] = {}

        for spec in model_specs:
            config = validate_config(spec.config)
            model_output_dir = output_root / spec.name
            model_output_dir.mkdir(parents=True, exist_ok=True)

            model = surrogate_builder(config)
            child_tracker = (
                child_tracker_factory(spec.name, spec.label)
                if child_tracker_factory is not None
                else NullTracker()
            )
            child_status = "FAILED"
            child_tracker.start_run()
            try:
                child_tracker.log_params(
                    {
                        "dataset_name": dataset_metadata["dataset_name"],
                        "model_name": spec.name,
                        "model_label": spec.label,
                        "active_parameters": ",".join(config["names"]),  # type: ignore[index]
                        "nwalkers": nwalkers,
                        "nsteps": nsteps,
                        "burn_frac": burn_frac,
                        "postprocess_batch_size": postprocess_batch_size,
                    }
                )
                child_tracker.log_dict(
                    {
                        "config": dict(config),
                        "dataset": dataset_metadata,
                    },
                    "thermal_run_setup.json",
                )

                results = run_mcmc(
                    model=model,
                    config=config,
                    observations=observations,
                    nwalkers=nwalkers,
                    nsteps=nsteps,
                    burn_frac=burn_frac,
                    initial_estimates=initial_estimates,
                    initial_spreads=initial_spreads,
                    postprocess_batch_size=postprocess_batch_size,
                    tracker=NullTracker(),
                )

                map_params = _to_physical_param_map(results, key="map")
                physics_xi, physics_pred = physics_model.evaluate(dataset["xi_obs"], **map_params)
                surrogate_pred = _predict_surrogate_profile(model, dataset["xi_obs"], map_params)

                posterior_path = model_output_dir / "posterior_pairplot.png"
                trace_path = model_output_dir / "chain_traces.png"
                fit_path = model_output_dir / "fit_comparison.png"

                plot_pairwise_posteriors(results, save_path=posterior_path, show_plot=show_plots)
                plot_chain_traces(results, save_path=trace_path, show_plot=show_plots)
                plot_profile_fit(
                    dataset["xi_obs"],
                    dataset["theta_obs"],
                    predictions=[
                        {
                            "xi_obs": dataset["xi_obs"],
                            "theta_pred": surrogate_pred,
                            "label": "Surrogate MAP",
                            "color": "tab:red",
                        },
                        {
                            "xi_obs": physics_xi,
                            "theta_pred": np.asarray(physics_pred, dtype=float),
                            "label": "Physics MAP",
                            "color": "tab:blue",
                            "linestyle": "--",
                        },
                    ],
                    title=f"{dataset['dataset_name']} fit with {spec.label}",
                    save_path=fit_path,
                    show_plot=show_plots,
                )

                summary = summarize_posterior(results)
                summary["model_name"] = spec.name
                summary["model_label"] = spec.label
                summary["config"] = dict(config)
                summary_path = model_output_dir / "run_summary.json"
                _save_json(summary, summary_path)

                child_tracker.log_metrics(
                    {
                        "bic": results["bic"],
                        "max_loglike": results["max_loglike"],
                        "acceptance_fraction": results["acceptance_fraction"],
                        **_metric_payload("map", summary["map"]),  # type: ignore[arg-type]
                    }
                )
                child_tracker.log_artifact(str(posterior_path), artifact_path="figures")
                child_tracker.log_artifact(str(trace_path), artifact_path="figures")
                child_tracker.log_artifact(str(fit_path), artifact_path="figures")
                child_tracker.log_artifact(str(summary_path), artifact_path="summaries")
                child_status = "FINISHED"
            finally:
                child_tracker.end_run(status=child_status)

            run_payloads[spec.name] = {
                "label": spec.label,
                "config": config,
                "results": results,
                "summary": summary,
                "artifacts": {
                    "posterior": str(posterior_path),
                    "traces": str(trace_path),
                    "fit": str(fit_path),
                    "summary": str(summary_path),
                },
            }

        comparison = compare_bic_runs(run_payloads)
        comparison_path = output_root / "bic_comparison.png"
        comparison_json_path = output_root / "bic_comparison.json"
        plot_bic_comparison(comparison["rows"], save_path=comparison_path, show_plot=show_plots)
        _save_json(comparison, comparison_json_path)

        tracker.log_metrics(
            {
                "best_bic": comparison["best_bic"],
                "bic_delta_second_best": comparison["rows"][1]["delta_bic"],
            }
        )
        tracker.log_dict(comparison, "bic_comparison.json")
        tracker.log_artifact(str(comparison_path), artifact_path="comparison")
        tracker.log_artifact(str(comparison_json_path), artifact_path="comparison")

        status = "FINISHED"
        return {
            "dataset": dataset,
            "runs": run_payloads,
            "comparison": comparison,
            "output_dir": str(output_root.resolve()),
        }
    finally:
        tracker.end_run(status=status)
