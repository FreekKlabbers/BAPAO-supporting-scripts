"""Synthetic batch-validation sweep across parameter combinations.

Builds synthetic validation cases for the bundled surrogate families, runs
parallel MCMC inference, and logs both per-case runs and sweep summaries to
MLflow when enabled.

Examples
--------
python experiments/synthetic_batch_validation.py --n-cases 20 --observation-counts 1 2 3
python experiments/synthetic_batch_validation.py \
    --parameter-combinations r_d0_s0_CVD r_s0_CVD --skip-mlflow
"""

from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"Memory growth error: {e}")

# bipad imports tensorflow models, so it comes after the GPU set-up above
from bipad import (  # noqa: E402
    DEFAULT_PARAMETER_COMBINATIONS,
    run_synthetic_validation_sweep,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run a synthetic batch-validation sweep for bundled surrogate models."
        )
    )
    parser.add_argument(
        "--parameter-combinations",
        nargs="+",
        default=list(DEFAULT_PARAMETER_COMBINATIONS),
        help=(
            "Parameter combinations to evaluate. Accepts either dataset-style names "
            "such as 'r_d0_s0_CVD' or whitespace-separated combinations such as "
            "'r d0 s0_CVD'."
        ),
    )
    parser.add_argument(
        "--n-cases",
        type=int,
        default=10,
        help="Number of synthetic truth cases per parameter combination.",
    )
    parser.add_argument(
        "--observation-counts",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="How many synthetic profile observations to generate per truth case.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=50,
        help="Number of xi observation points in each synthetic profile.",
    )
    parser.add_argument(
        "--sigma-noise",
        type=float,
        default=0.03,
        help="Gaussian noise sigma applied to synthetic observations.",
    )
    parser.add_argument(
        "--max-dose-ratio",
        type=float,
        default=10.0,
        help=(
            "Largest dose multiplier used when building multi-profile synthetic cases."
        ),
    )
    parser.add_argument("--ar", type=int, default=1000, help="Physics aspect ratio.")
    parser.add_argument(
        "--physics-grid-size",
        type=int,
        default=250,
        help="Grid size used when generating synthetic truth profiles.",
    )
    parser.add_argument(
        "--nwalkers", type=int, default=64, help="Number of emcee walkers."
    )
    parser.add_argument(
        "--nsteps", type=int, default=4000, help="Number of MCMC steps."
    )
    parser.add_argument(
        "--burn-frac", type=float, default=0.25, help="Burn-in fraction."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=18,  # to not overload the simPC and take all compute
        help="Worker processes for parallel validation. Defaults to os.cpu_count().",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=REPO_ROOT / "output" / "synthetic_batch_validation.csv",
        help="CSV path for streamed validation results.",
    )
    parser.add_argument(
        "--experiment-name",
        default="BIPAD Synthetic Validation",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--run-name",
        default="synthetic_validation_sweep",
        help="MLflow parent run name.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="Optional MLflow tracking URI.",
    )
    parser.add_argument(
        "--artifact-tmp-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "mlflow_tmp",
        help="Temporary staging directory for MLflow text artifacts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for truth sampling and synthetic case generation.",
    )
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Disable MLflow logging and only write the CSV summary.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.artifact_tmp_dir.mkdir(parents=True, exist_ok=True)

    xi_obs = np.linspace(0.0, 1.0, args.num_points)
    print(
        "Running synthetic validation sweep with "
        f"{len(args.parameter_combinations)} parameter combinations, "
        f"{args.n_cases} cases each, and observation counts {args.observation_counts})."
    )

    result = run_synthetic_validation_sweep(
        parameter_combinations=args.parameter_combinations,
        n_cases_per_configuration=args.n_cases,
        xi_obs=xi_obs,
        sigma_noise=args.sigma_noise,
        observation_counts=args.observation_counts,
        max_dose_ratio=args.max_dose_ratio,
        nwalkers=args.nwalkers,
        nsteps=args.nsteps,
        burn_frac=args.burn_frac,
        AR=args.ar,
        physics_grid_size=args.physics_grid_size,
        output_path=args.output_path,
        max_workers=args.num_workers,
        progress=True,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        tracking_uri=args.tracking_uri,
        artifact_tmp_dir=args.artifact_tmp_dir,
        skip_mlflow=args.skip_mlflow,
        random_state=args.seed,
    )

    print(f"Prepared and ran {len(result['rows'])} validation cases.")
    print(f"CSV results: {args.output_path}")
    print("Grouped summary:")
    for row in result["summary"]["by_group"]:
        print(
            f"  {row['parameter_combination']:12s} | obs={row['observation_count']} | "
            f"count={row['count']:3d} | "
            f"mean_bic={row.get('mean_bic', float('nan')):.3f}"
        )


if __name__ == "__main__":
    import multiprocessing as mp

    # Force 'spawn' to ensure workers get a fresh CUDA initialization
    with contextlib.suppress(RuntimeError):
        mp.set_start_method("spawn", force=True)
    main()
