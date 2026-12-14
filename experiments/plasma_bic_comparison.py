"""Plasma BIC comparison experiment for two-profile inference.

Loads two profile CSV files and compares BIC scores between plasma models
WITH and WITHOUT desorption. Supports MLflow tracking and generates diagnostic
plots and summaries.

Compares:
  - Model A: (s0, k, r) - plasma WITH recombination only
  - Model B: (s0, k, r, d0) - plasma WITH recombination AND desorption

Usage:
    python experiments/plasma_bic_comparison.py \\
        --profile1 data/plasma/SiO2_arts_120s.csv \\
        --profile2 data/plasma/SiO2_arts_12s.csv \\
        --dose-ratio 10.0 \\
        --nsteps 4000 \\
        --skip-mlflow

Default behavior uses the Arts 2019 SiO2 data for BIC model comparison.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from bipad import (
    MLflowTracker,
    NullTracker,
    PhysicsModel,
    build_surrogate,
    compute_bic,
    constraint_s0_gt_d0,
    make_config,
    paired_profile_observations,
    plasma_config,
    plot_bic_comparison,
    plot_pairwise_posteriors,
    run_mcmc,
)
from bipad.plotting import plot_profile_fit

REPO_ROOT = Path(__file__).resolve().parents[1]


def _to_physical_param_map(
    results: Mapping[str, object], key: str = "map"
) -> dict[str, float]:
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


def load_plasma_profile_csv(path: Path) -> dict[str, object]:
    """Load a plasma profile CSV file with Distance and Normalized signal columns.

    Parameters
    ----------
    path : Path
        Path to CSV file with 'Distance' and 'Normalized signal' columns.

    Returns
    -------
    dict[str, object]
        Dictionary with keys:
          - 'dataset_name': filename stem
          - 'source_path': resolved path
          - 'xi_obs': numpy array of distances
          - 'theta_obs': numpy array of normalized signals
          - 'num_points': number of observations
    """
    path = Path(path).resolve()
    xi_obs = []
    theta_obs = []

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xi_obs.append(float(row["Distance"]))
            theta_obs.append(float(row["Normalized signal"]))

    xi_obs = np.array(xi_obs, dtype=float)
    theta_obs = np.array(theta_obs, dtype=float)

    return {
        "dataset_name": path.stem,
        "source_path": path,
        "xi_obs": xi_obs,
        "theta_obs": theta_obs,
        "num_points": len(xi_obs),
    }


def infer_dose_ratio_from_filenames(
    profile1_path: str, profile2_path: str
) -> float | None:
    """Attempt to infer dose ratio from filenames (Arts 2019 convention).

    Looks for patterns like "SiO2_arts_120s" and extracts time in seconds.
    Returns ratio of profile1 time to profile2 time.

    Parameters
    ----------
    profile1_path : str
        Path to first profile CSV.
    profile2_path : str
        Path to second profile CSV.

    Returns
    -------
    float | None
        Inferred dose ratio, or None if extraction fails.
    """
    import re

    def extract_time_seconds(path: str) -> float | None:
        # Look for patterns like "120s", "12s", "3.8s"
        match = re.search(r"(\d+\.?\d*)s", path)
        if match:
            return float(match.group(1))
        return None

    t1 = extract_time_seconds(profile1_path)
    t2 = extract_time_seconds(profile2_path)

    if t1 is not None and t2 is not None and t2 > 0:
        return t1 / t2

    return None


def parse_args():
    """Parse command-line arguments for plasma BIC comparison.

    Returns
    -------
    argparse.Namespace
        Parsed arguments with all configuration parameters.
    """
    parser = argparse.ArgumentParser(
        description="Run plasma BIC comparison between (s0, k) and (s0, k, r) models."
    )
    parser.add_argument(
        "--profile1",
        type=Path,
        default=REPO_ROOT / "data" / "plasma" / "SiO2_arts_3.8s.csv",
        help="Path to first plasma CSV profile (Distance, Normalized signal columns).",
    )
    parser.add_argument(
        "--profile2",
        type=Path,
        default=REPO_ROOT / "data" / "plasma" / "SiO2_arts_12s.csv",
        help="Path to second plasma CSV profile.",
    )
    parser.add_argument(
        "--dose-ratio",
        type=float,
        default=None,
        help=(
            "Dose/time ratio between profile1 and profile2. "
            "Auto-inferred from filenames if not provided."
        ),
    )
    parser.add_argument(
        "--theta-sigma", type=float, default=0.05, help="Observation noise sigma."
    )
    parser.add_argument(
        "--ar", type=int, default=1000, help="Aspect ratio used in the physics model."
    )
    parser.add_argument(
        "--nwalkers", type=int, default=64, help="Number of emcee walkers."
    )
    parser.add_argument(
        "--nsteps", type=int, default=10_000, help="Number of MCMC steps."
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
        default=REPO_ROOT / "output" / "plasma_bic_comparison_output",
        help="Output directory for figures and summaries.",
    )
    parser.add_argument(
        "--experiment-name",
        default="BIPAD Plasma BIC",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional MLflow parent run name. Defaults to profile1+profile2 stems.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="Optional MLflow tracking URI.",
    )
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Run without MLflow tracking.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display figures interactively in addition to saving them.",
    )
    return parser.parse_args()


def main():
    """Main entry point for plasma BIC comparison workflow."""
    args = parse_args()

    # Load profiles
    profile1_data = load_plasma_profile_csv(args.profile1)
    profile2_data = load_plasma_profile_csv(args.profile2)

    # Infer dose ratio if not provided
    dose_ratio = args.dose_ratio
    if dose_ratio is None:
        dose_ratio = infer_dose_ratio_from_filenames(
            str(args.profile1), str(args.profile2)
        )
        if dose_ratio is None:
            dose_ratio = 10.0  # Default fallback
            print(
                "Warning: Could not infer dose ratio from filenames, "
                f"using default: {dose_ratio}"
            )
        else:
            print(f"Inferred dose ratio from filenames: {dose_ratio:.2f}")

    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup run name
    run_name = (
        args.run_name
        or f"{profile1_data['dataset_name']}_{profile2_data['dataset_name']}"
    )
    artifact_tmp_dir = REPO_ROOT / "experiments" / "mlflow_tmp"

    # Setup tracker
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
                "workflow": "plasma_bic_comparison",
                "profile1": profile1_data["dataset_name"],
                "profile2": profile2_data["dataset_name"],
                "dose_ratio": f"{dose_ratio:.2f}",
            },
            artifact_tmp_dir=artifact_tmp_dir,
        )

        def child_tracker_factory(model_name: str, model_label: str):
            return MLflowTracker(
                experiment_name=args.experiment_name,
                run_name=f"{run_name}_{model_name}",
                nested=True,
                tags={
                    "workflow": "plasma_bic_comparison",
                    "profile1": profile1_data["dataset_name"],
                    "profile2": profile2_data["dataset_name"],
                    "model_name": model_name,
                    "model_label": model_label,
                },
                artifact_tmp_dir=artifact_tmp_dir,
            )

    # Define model configurations
    # Model A: (s0, k, r) - plasma WITH recombination (baseline)
    config_a = plasma_config(
        bounds={
            "s0": (1e-6, 1e-1),
            "k": (1e-6, 1e10),
            "r": (1e-6, 1e-1),
        }
    )

    # Model B: (s0, k, r, d0, s_CVD) - plasma WITH recombination AND desorption
    config_b = make_config(
        names=["s0", "k", "r", "d0"],
        bounds={
            "s0": (1e-6, 1e-1),
            "k": (1e-6, 1e10),
            "r": (1e-6, 1e-1),
            "d0": (1e-8, 1e-5),
        },
        constraint=constraint_s0_gt_d0,
    )

    # Build observations for paired profiles
    # Note: Each profile may have different number of measurement points
    observations = paired_profile_observations(
        xi_obs=(
            profile1_data["xi_obs"],
            profile2_data["xi_obs"],
        ),  # Separate xi for each profile
        profiles_obs=(profile1_data["theta_obs"], profile2_data["theta_obs"]),
        sigma_profiles=args.theta_sigma,
        dose_ratio=dose_ratio,
    )

    # Run inference for both models
    results_list = []
    for model_name, config in [("plasma_skr", config_a), ("plasma_skrd0", config_b)]:
        print(f"\nRunning inference for model: {model_name}")

        model = build_surrogate(config["names"])
        tracker = child_tracker_factory(model_name, model_name.replace("_", ", "))

        results = run_mcmc(
            model=model,
            config=config,
            observations=observations,
            nwalkers=args.nwalkers,
            nsteps=args.nsteps,
            burn_frac=args.burn_frac,
            postprocess_batch_size=args.postprocess_batch_size,
            tracker=tracker,
        )

        results["model_name"] = model_name
        results["model_label"] = model_name.replace("_", ", ")
        results_list.append(results)

    # Compute BIC for both models
    for results in results_list:
        results["bic"] = compute_bic(
            results["max_loglike"], results["n_parameters"], results["n_observations"]
        )

    # Compare and report
    comparison_rows = []
    best_bic = float("inf")
    best_label = None

    for results in results_list:
        row = {
            "name": results["model_name"],
            "label": results["model_label"],
            "bic": results["bic"],
            "max_loglike": results["max_loglike"],
            "n_parameters": results["n_parameters"],
            "n_observations": results["n_observations"],
        }
        comparison_rows.append(row)

        if results["bic"] < best_bic:
            best_bic = results["bic"]
            best_label = results["model_label"]

    # Add delta BIC
    min_bic = min(row["bic"] for row in comparison_rows)
    for row in comparison_rows:
        row["delta_bic"] = row["bic"] - min_bic

    # Generate plots
    print("\nGenerating plots...")
    for results in results_list:
        model_name = results["model_name"]

        # Posterior plot
        try:
            fig = plot_pairwise_posteriors(
                results,
                save_path=output_dir / f"posterior_{model_name}.png",
                show_plot=args.show_plots,
            )
            if fig is not None and not args.show_plots:
                import matplotlib.pyplot as plt

                plt.close(fig)
        except Exception as e:
            print(f"Warning: Could not generate posterior plot for {model_name}: {e}")

        # Chain traces
        try:
            if hasattr(results.get("sampler"), "get_chain"):
                chain = results["sampler"].get_chain()
                fig, axes = plt.subplots(
                    len(results["parameter_names"]),
                    1,
                    figsize=(10, 3 * len(results["parameter_names"])),
                    squeeze=False,
                    sharex=True,
                )
                steps = np.arange(chain.shape[0])

                for param_idx, param_name in enumerate(results["parameter_names"]):
                    ax = axes[param_idx, 0]
                    ax.plot(steps, chain[:, :, param_idx], alpha=0.2, linewidth=0.7)
                    ax.set_ylabel(f"log10({param_name})")
                    ax.grid(True, alpha=0.2)

                axes[-1, 0].set_xlabel("Step")
                fig.tight_layout()
                fig.savefig(
                    output_dir / f"traces_{model_name}.png",
                    dpi=150,
                    bbox_inches="tight",
                )
                if not args.show_plots:
                    import matplotlib.pyplot as plt

                    plt.close(fig)
                elif args.show_plots:
                    import matplotlib.pyplot as plt

                    plt.show()
        except Exception as e:
            print(f"Warning: Could not generate trace plot for {model_name}: {e}")

        try:
            for i, obs in enumerate(observations):  # loop over paired profiles
                xi_obs = obs.xi_obs
                theta_obs = obs.theta_obs

                physics_model = PhysicsModel(AR=args.ar, N=1000)
                map_params = _to_physical_param_map(results, key="map")
                physics_xi, physics_pred = physics_model.evaluate(xi_obs, **map_params)
                surrogate_pred = _predict_surrogate_profile(model, xi_obs, map_params)

                plot_profile_fit(
                    xi_obs=xi_obs,
                    theta_obs=theta_obs,
                    predictions=[
                        {
                            "xi_obs": xi_obs,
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
                    title=f"{model_name}_{i + 1} fit",
                    save_path=output_dir / f"fit_comparison_{model_name}_{i + 1}.png",
                    show_plot=args.show_plots,
                )
        except Exception as e:
            print(f"Warning: Could not generate profile fit plot for {model_name}: {e}")

    # BIC comparison plot
    try:
        fig = plot_bic_comparison(comparison_rows)
        if fig is not None:
            fig.savefig(output_dir / "bic_comparison.png", dpi=150, bbox_inches="tight")
            if args.show_plots:
                import matplotlib.pyplot as plt

                plt.show()
            else:
                import matplotlib.pyplot as plt

                plt.close(fig)
    except Exception as e:
        print(f"Warning: Could not generate BIC comparison plot: {e}")

    # Print summary
    print("\n" + "=" * 60)
    print("PLASMA BIC COMPARISON RESULTS")
    print("=" * 60)
    print(
        f"Profile 1: {profile1_data['dataset_name']} "
        f"({profile1_data['num_points']} points)"
    )
    print(
        f"Profile 2: {profile2_data['dataset_name']} "
        f"({profile2_data['num_points']} points)"
    )
    print(f"Dose ratio: {dose_ratio:.2f}")
    print(f"Observation noise (sigma): {args.theta_sigma}")
    print("\nModel Comparison:")
    print("-" * 60)

    for row in comparison_rows:
        print(
            f"{row['label']:15s} | BIC={row['bic']:10.3f} | "
            f"dBIC={row['delta_bic']:8.3f} | logL={row['max_loglike']:10.3f}"
        )

    print("-" * 60)
    print(f"Best model: {best_label} (lowest BIC)")
    print(f"Artifacts saved to: {output_dir}")
    print("=" * 60)

    # Log to MLflow if tracking
    if not args.skip_mlflow:
        with parent_tracker:
            parent_tracker.log_params(
                {
                    "nwalkers": args.nwalkers,
                    "nsteps": args.nsteps,
                    "burn_frac": args.burn_frac,
                    "theta_sigma": args.theta_sigma,
                    "dose_ratio": dose_ratio,
                }
            )
            parent_tracker.log_dict(
                {
                    "profile1": profile1_data["dataset_name"],
                    "profile2": profile2_data["dataset_name"],
                    "comparison": {
                        "rows": comparison_rows,
                        "best_label": best_label,
                    },
                },
                "plasma_bic_comparison.json",
            )

    return {
        "profile1": profile1_data,
        "profile2": profile2_data,
        "dose_ratio": dose_ratio,
        "comparison": {
            "rows": comparison_rows,
            "best_label": best_label,
        },
        "results": results_list,
        "output_dir": output_dir,
    }


if __name__ == "__main__":
    main()
