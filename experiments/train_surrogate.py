import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from bipad.train import (
    discover_curriculum_groups,
    run_surrogate_sweep,
    train_surrogate,
    plot_surrogate_scan
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMOTION_DIR = REPO_ROOT / "src" / "bipad" / "models"
DEFAULT_CHECKPOINT_ROOT = REPO_ROOT / "experiments" / "checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train surrogate models from surrogate_dataset pickles with optional MLflow tracking."
    )
    parser.add_argument(
        "--data-dir",
        default="data/surrogate_dataset",
        help="Directory that contains surrogate pickle datasets.",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional dataset identifier to train a single pair (for example 'd0_s0_CVD').",
    )
    parser.add_argument(
        "--settings-path",
        default=None,
        help="Explicit settings pickle path for a single dataset run.",
    )
    parser.add_argument(
        "--results-path",
        default=None,
        help="Explicit results pickle path for a single dataset run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Training batch size for the Adam phase.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10000,
        help="Number of training iterations.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="L2 regularization weight applied during training.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="How often to log training loss to MLflow.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="Fraction of the dataset reserved for validation.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.1,
        help="Fraction of the dataset reserved for test evaluation.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=500,
        help="Number of validation rounds with no improvement before stopping.",
    )
    parser.add_argument(
        "--validation-steps",
        type=int,
        default=10,
        help="Number of validation batches to evaluate when computing validation loss.",
    )
    parser.add_argument(
        "--test-steps",
        type=int,
        default=20,
        help="Number of test batches to evaluate after training.",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run a default sweep across all discovered surrogate datasets.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Alias for --run-all.",
    )
    parser.add_argument(
        "--experiment-name",
        default="bipad-surrogate-training",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="Optional MLflow tracking URI.",
    )
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Disable MLflow tracking for this run.",
    )
    parser.add_argument(
        "--checkpoint-root",
        default=str(DEFAULT_CHECKPOINT_ROOT),
        help="Root directory for checkpoint output.",
    )
    parser.add_argument(
        "--promotion-dir",
        default=str(DEFAULT_PROMOTION_DIR),
        help="Directory where the best model checkpoint will be promoted.",
    )
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Do not copy the best checkpoint into src/bipad/models.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible training batches.",
    )
    parser.add_argument(
        "--do-lbfgs",
        action="store_true",
        default=True,
        help="Run optional L-BFGS refinement if tensorflow_probability is installed.",
    )
    return parser.parse_args()


def _find_single_pair(data_dir: Path, dataset_name: str) -> tuple[Path, Path]:
    groups = discover_curriculum_groups(data_dir)
    for pair in groups:
        if pair.name == dataset_name:
            return pair.dynamic_settings, pair.dynamic_results
    raise ValueError(f"No dataset found for name '{dataset_name}' in {data_dir}")


def _summarize_results(results: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    checkpoint_root = Path(args.checkpoint_root)
    promotion_dir = Path(args.promotion_dir) if not args.no_promote else None

    if args.tracking_uri:
        import mlflow

        mlflow.set_tracking_uri(args.tracking_uri)

    if args.run_all or args.sweep:
        print(f"Discovering surrogate datasets in {data_dir}")
        results = run_surrogate_sweep(
            data_dir=data_dir,
            experiment_name=args.experiment_name,
            tracking_uri=args.tracking_uri,
            skip_mlflow=args.skip_mlflow,
            run_all=True,
            checkpoint_root=checkpoint_root,
            promotion_dir=promotion_dir,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            early_stopping_patience=args.early_stopping_patience,
            validation_steps=args.validation_steps,
            test_steps=args.test_steps,
            seed=args.seed,
        )
        summary = [
            {
                "run_name": result.run_name,
                "dataset": result.active_param_names,
                "best_loss": result.best_loss,
                "checkpoint_path": str(result.checkpoint_path),
                "promoted_path": str(result.promoted_path)
                if result.promoted_path is not None
                else None,
            }
            for result in results
        ]
        _summarize_results(summary, checkpoint_root / "sweep_summary.json")
        print(json.dumps(summary, indent=2))
        return

    if args.settings_path and args.results_path:
        settings_path = Path(args.settings_path)
        results_path = Path(args.results_path)
    elif args.dataset_name:
        settings_path, results_path = _find_single_pair(data_dir, args.dataset_name)
    else:
        raise ValueError(
            "Either --run-all or a single dataset must be specified via --dataset-name "
            "or explicit --settings-path/--results-path."
        )

    active_dataset_name = settings_path.stem.split("_settings_")[-1]
    print(f"Training single model for dataset '{active_dataset_name}'")
    groups = discover_curriculum_groups(data_dir)

    for group in groups:
        if group.name == active_dataset_name:
            #explicit assignment
            group = group  # type: ignore[assignment]
            break

    result = train_surrogate(
        full_settings_path=group.full_settings,
        full_results_path=group.full_results,
        dynamic_settings_path=group.dynamic_settings,
        dynamic_results_path=group.dynamic_results,
        model_columns=group.model_columns,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        log_interval=args.log_interval,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        early_stopping_patience=args.early_stopping_patience,
        validation_steps=args.validation_steps,
        test_steps=args.test_steps,
        checkpoint_dir=checkpoint_root / active_dataset_name,
        checkpoint_prefix=active_dataset_name,
        experiment_name=args.experiment_name,
        run_name=active_dataset_name,
        skip_mlflow=args.skip_mlflow,
        promote=True,
        promotion_dir=promotion_dir,
        do_lbfgs=args.do_lbfgs,
        seed=args.seed,
    )

    fig, mean_mse = plot_surrogate_scan(group.name)
    mlflow.log_figure(fig, f"{active_dataset_name}_scan.png")
    mlflow.log_metric(f"{active_dataset_name}_mean_mse", mean_mse)

    plt.close(fig)


    print(f"Finished training run {result.run_name}: best loss={result.best_loss:.3e}")


if __name__ == "__main__":
    main()
