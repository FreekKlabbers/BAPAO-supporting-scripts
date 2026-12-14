from __future__ import annotations

import argparse
from pathlib import Path

from bipad import MLflowTracker, NullTracker
from bipad.thermal_workflow import run_thermal_bic_comparison

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run thermal BIC comparison between (s0, k) and (s0, k, d0)."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "data" / "thermal" / "TMA_Ylilammi_zero_pad.csv",
        help=(
            "Path to a thermal CSV dataset with Distance and Normalized signal columns."
        ),
    )
    parser.add_argument(
        "--theta-sigma", type=float, default=0.03, help="Observation noise sigma."
    )
    parser.add_argument(
        "--ar", type=int, default=1000, help="Aspect ratio used in the physics model."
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
        "--postprocess-batch-size",
        type=int,
        default=None,
        help=(
            "Optional batch size for post-run likelihood scoring. "
            "Lower this if you hit RAM limits."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output" / "thermal_bic_comparison_output",
        help="Optional output directory for figures and summaries.",
    )
    parser.add_argument(
        "--experiment-name",
        default="BIPAD Thermal BIC",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional MLflow parent run name. Defaults to the dataset stem.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="Optional MLflow tracking URI.",
    )
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Run the workflow without MLflow tracking.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display figures interactively in addition to saving them.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_path = args.dataset.resolve()
    run_name = args.run_name or dataset_path.stem
    artifact_tmp_dir = REPO_ROOT / "experiments" / "mlflow_tmp"

    if args.skip_mlflow:
        parent_tracker = NullTracker()

        def child_tracker_factory(model_name: str, model_label: str):
            return NullTracker()

    else:
        try:
            import mlflow
        except ImportError as exc:
            raise SystemExit(
                "MLflow is not installed. Install the tracking extra or rerun with "
                "--skip-mlflow."
            ) from exc

        if args.tracking_uri is not None:
            mlflow.set_tracking_uri(args.tracking_uri)

        parent_tracker = MLflowTracker(
            experiment_name=args.experiment_name,
            run_name=run_name,
            tags={
                "workflow": "thermal_bic_comparison",
                "dataset": dataset_path.stem,
            },
            artifact_tmp_dir=artifact_tmp_dir,
        )

        def child_tracker_factory(model_name: str, model_label: str):
            return MLflowTracker(
                experiment_name=args.experiment_name,
                run_name=f"{run_name}_{model_name}",
                nested=True,
                tags={
                    "workflow": "thermal_bic_comparison",
                    "dataset": dataset_path.stem,
                    "model_name": model_name,
                    "model_label": model_label,
                },
                artifact_tmp_dir=artifact_tmp_dir,
            )

    results = run_thermal_bic_comparison(
        dataset_path,
        theta_sigma=args.theta_sigma,
        ar=args.ar,
        nwalkers=args.nwalkers,
        nsteps=args.nsteps,
        burn_frac=args.burn_frac,
        postprocess_batch_size=args.postprocess_batch_size,
        output_dir=args.output_dir,
        show_plots=args.show_plots,
        experiment_tracker=parent_tracker,
        child_tracker_factory=child_tracker_factory,
    )

    comparison = results["comparison"]
    print(f"Dataset: {results['dataset']['dataset_name']}")
    for row in comparison["rows"]:
        print(
            f"{row['label']}: BIC={row['bic']:.3f}, "
            f"delta={row['delta_bic']:.3f}, "
            f"logL={row['max_loglike']:.3f}"
        )
    print(f"Best model: {comparison['best_label']}")
    print(f"Artifacts saved under: {results['output_dir']}")


if __name__ == "__main__":
    main()
