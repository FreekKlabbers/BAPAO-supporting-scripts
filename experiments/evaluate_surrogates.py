"""Evaluate surrogate models by average profile error.

This script reports per-profile error for all registered surrogate models.
It can either:
- evaluate on a synthetic test set generated from the physics model, or
- evaluate on a held-out dynamic test split from existing surrogate datasets
  when a deterministic split seed is provided.

Run from repository root:
    python experiments/evaluate_surrogates.py

Example:
    python experiments/evaluate_surrogates.py --profiles 1000 --points 100
    python experiments/evaluate_surrogates.py --use-dataset-test --split-seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from bipad.physics import PhysicsModel
from bipad.registry import available_models, build_surrogate
from bipad.train import (
    DATASET_PARAMETER_MAP,
    SurrogatePickleDataset,
    discover_curriculum_groups,
)

PROFILE_RANGE: dict[str, tuple[float, float]] = {
    "s0": (-5.0, -1.0),
    "k": (-3.0, 20.0),
    "d0": (-6.0, -5.0),
    "r": (-5.0, -1.0),
    "s_CVD": (-7.0, -5.0),
}

DEFAULT_K_RANGE = (-5.0, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate surrogate models on per-profile error."
    )
    parser.add_argument(
        "--profiles",
        type=int,
        default=1000,
        help="Number of synthetic profiles to evaluate per model.",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=100,
        help="Number of points per profile.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic profile generation or dataset split.",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Optional Gaussian observation noise added to synthetic true profiles.",
    )
    parser.add_argument(
        "--use-dataset-test",
        action="store_true",
        help="Use held-out dynamic dataset test split instead of synthetic data.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help=(
            "Seed used to split surrogate dataset into train/val/test. "
            "Required with --use-dataset-test."
        ),
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="Validation fraction used when splitting dataset.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.1,
        help="Test fraction used when splitting dataset.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/surrogate_dataset",
        help="Directory containing existing surrogate dataset pickles.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional CSV file to save summary results.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional JSON file to save summary results.",
    )
    return parser.parse_args()


def sample_log_uniform(low: float, high: float, rng: np.random.Generator) -> float:
    return float(10 ** rng.uniform(low, high))


def sample_true_parameters(
    active_param_names: tuple[str, ...], rng: np.random.Generator
) -> dict[str, float]:
    params: dict[str, float] = {}
    for name in active_param_names:
        if name == "k":
            low, high = PROFILE_RANGE["k"]
        else:
            low, high = PROFILE_RANGE[name]
        params[name] = sample_log_uniform(low, high, rng)
    return params


def build_profile_xi(points: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, points, dtype=np.float32)


def evaluate_surrogate_profile(
    surrogate: Any,
    xi: np.ndarray,
    params: dict[str, float],
    theta_true: np.ndarray,
) -> dict[str, float]:
    _, theta_pred = surrogate.evaluate(xi=xi, **params)
    theta_pred = np.asarray(theta_pred, dtype=np.float64).reshape(-1)
    theta_true = np.asarray(theta_true, dtype=np.float64).reshape(-1)
    diff = theta_pred - theta_true
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff**2))
    rmse = float(np.sqrt(mse))
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "max_error": float(np.max(np.abs(diff))),
    }


def aggregate_profile_metrics(
    profile_metrics: list[dict[str, float]],
) -> dict[str, Any]:
    maes = np.array([m["mae"] for m in profile_metrics], dtype=np.float64)
    rmses = np.array([m["rmse"] for m in profile_metrics], dtype=np.float64)
    return {
        "count": int(maes.size),
        "mean_profile_mae": float(np.mean(maes)),
        "median_profile_mae": float(np.median(maes)),
        "profile_mae_25": float(np.percentile(maes, 25.0)),
        "profile_mae_75": float(np.percentile(maes, 75.0)),
        "mean_profile_rmse": float(np.mean(rmses)),
        "median_profile_rmse": float(np.median(rmses)),
        "profile_rmse_25": float(np.percentile(rmses, 25.0)),
        "profile_rmse_75": float(np.percentile(rmses, 75.0)),
    }


def make_physics_model() -> PhysicsModel:
    return PhysicsModel(AR=1000, N=1000)


def evaluate_on_synthetic_profiles(
    active_param_names: tuple[str, ...],
    surrogate: Any,
    points: int,
    num_profiles: int,
    seed: int,
    noise: float,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    xi = build_profile_xi(points)
    physics = make_physics_model()
    profile_metrics: list[dict[str, float]] = []

    for _ in range(num_profiles):
        true_params = sample_true_parameters(active_param_names, rng)
        _, theta_true = physics.evaluate(xi, **true_params)
        if noise > 0.0:
            theta_true = theta_true + rng.normal(0.0, noise, size=theta_true.shape)
        profile_metrics.append(
            evaluate_surrogate_profile(surrogate, xi, true_params, theta_true)
        )

    summary = aggregate_profile_metrics(profile_metrics)
    summary.update(
        {
            "mode": "synthetic",
            "active_param_names": active_param_names,
            "points_per_profile": points,
            "profile_count": num_profiles,
            "noise": noise,
        }
    )
    return summary


def dataset_param_name(name: str) -> str:
    return DATASET_PARAMETER_MAP.get(name, name)


def load_results_from_indices(dataset: SurrogatePickleDataset) -> list[Any]:
    return [dataset.results[int(idx)] for idx in dataset.indices]


def evaluate_on_dataset_test(
    active_param_names: tuple[str, ...],
    surrogate: Any,
    dataset: SurrogatePickleDataset,
) -> dict[str, Any]:
    profile_metrics: list[dict[str, float]] = []

    for sample in load_results_from_indices(dataset):
        xi = np.asarray(sample[1]["xi"], dtype=np.float64)
        theta_true = np.asarray(sample[1]["theta"], dtype=np.float64)
        theta_profiles = [theta_true] if theta_true.ndim == 1 else list(theta_true)

        params = {
            name: float(sample[0][dataset_param_name(name)])
            for name in active_param_names
            if name != "k"
        }
        params["k"] = float(sample[0]["k"])

        for theta_profile in theta_profiles:
            profile_metrics.append(
                evaluate_surrogate_profile(surrogate, xi, params, theta_profile)
            )

    summary = aggregate_profile_metrics(profile_metrics)
    summary.update(
        {
            "mode": "dataset_test",
            "active_param_names": active_param_names,
            "sample_count": len(profile_metrics),
            "dataset_path": str(dataset.results_path),
        }
    )
    return summary


def resolve_dataset_groups(data_dir: Path) -> list[Any]:
    return discover_curriculum_groups(data_dir)


def save_results(
    results: list[dict[str, Any]], output_csv: str | None, output_json: str | None
) -> None:
    if output_json:
        Path(output_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if output_csv:
        fieldnames = list(results[0].keys()) if results else []
        with open(output_csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)


def main() -> None:
    args = parse_args()
    if args.use_dataset_test and args.split_seed is None:
        raise ValueError("--split-seed is required when --use-dataset-test is enabled.")

    model_registry = available_models()
    if not model_registry:
        raise RuntimeError("No registered surrogate models found.")

    summaries: list[dict[str, Any]] = []

    for active_param_names in sorted(model_registry):
        print(f"Evaluating model: {active_param_names}")
        surrogate = build_surrogate(active_param_names)

        if args.use_dataset_test:
            groups = resolve_dataset_groups(Path(args.data_dir))
            matched = [g for g in groups if g.active_param_names == active_param_names]
            if not matched:
                print(f"  Skipping {active_param_names}: no dataset group found.")
                continue
            group = matched[0]
            _, _, dynamic_test = SurrogatePickleDataset.split(
                group.dynamic_results,
                group.model_columns,
                train_fraction=1.0 - args.validation_fraction - args.test_fraction,
                validation_fraction=args.validation_fraction,
                test_fraction=args.test_fraction,
                seed=args.split_seed,
            )
            summary = evaluate_on_dataset_test(
                active_param_names, surrogate, dynamic_test
            )
        else:
            summary = evaluate_on_synthetic_profiles(
                active_param_names,
                surrogate,
                points=args.points,
                num_profiles=args.profiles,
                seed=args.seed,
                noise=args.noise,
            )

        summaries.append(summary)
        print(f"  per-profile mean MAE: {summary['mean_profile_mae']:.6e}")
        print(f"  per-profile median MAE: {summary['median_profile_mae']:.6e}")
        print(f"  per-profile mean RMSE: {summary['mean_profile_rmse']:.6e}")
        print("---")

    save_results(summaries, args.output_csv, args.output_json)
    if args.output_csv:
        print(f"Saved results to {args.output_csv}")
    if args.output_json:
        print(f"Saved results to {args.output_json}")


if __name__ == "__main__":
    main()
