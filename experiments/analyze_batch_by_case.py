"""Comprehensive batch performance analysis grouped by case type and profile count.

Analyzes inference results separately for each combination of:
- Case type (parameter_combination): base, d0, r_d0, etc.
- Profile count (observation_count): 1, 2, or 3

For each group, generates:
- Error metrics (log-space, relative)
- Calibration analysis
- Multiple diagnostic plots
- Regime classification analysis (if s0, k, r parameters present)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
)

from bipad import PhysicsModel


def compute_error_metrics(df: pd.DataFrame, params: list[str]) -> pd.DataFrame:
    """Compute absolute, relative, and log10 errors for all parameters.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns like {param}_true, {param}_map
    params : list[str]
        List of parameter names to compute errors for

    Returns
    -------
    pd.DataFrame
        Input DataFrame with new error columns added
    """
    for var in params:
        true_col = f"{var}_true"
        pred_col = f"{var}_map"

        if true_col not in df.columns or pred_col not in df.columns:
            continue

        # Skip if all NaN
        if df[true_col].isna().all() or df[pred_col].isna().all():
            continue

        # Absolute error
        df[f"{var}_abs_err"] = np.abs(
            pd.to_numeric(df[pred_col], errors="coerce")
            - pd.to_numeric(df[true_col], errors="coerce")
        )

        # Relative error (percentage)
        df[f"{var}_rel_err"] = df[f"{var}_abs_err"] / df[true_col].clip(lower=1e-12)

        # Log10 error (orders of magnitude)
        df[f"{var}_log_err"] = np.abs(
            np.log10(df[pred_col].clip(lower=1e-12))
            - np.log10(df[true_col].clip(lower=1e-12))
        )

    return df


def detect_parameters(df: pd.DataFrame) -> list[str]:
    """Detect available parameters from CSV columns.

    Looks for columns ending in '_true' and extracts parameter names.
    """
    params = [col.replace("_true", "") for col in df.columns if col.endswith("_true")]
    return sorted(params)


def print_metrics_summary(
    df: pd.DataFrame, params: list[str], title: str = "METRICS SUMMARY"
):
    """Print error metrics to terminal."""
    print("\n" + "=" * 70)
    print(f"{title:^70}")
    print("=" * 70)
    print(
        f"{'Variable':<12} | {'Mean Rel Er':<14} | "
        f"{'Median Rel Er':<14} | {'Mean Log Er':<14}"
    )
    print("-" * 70)

    has_output = False
    for var in params:
        if f"{var}_rel_err" not in df.columns:
            continue

        # Skip if all NaN
        if df[f"{var}_rel_err"].isna().all():
            continue

        has_output = True
        mre = df[f"{var}_rel_err"].mean()
        mdre = df[f"{var}_rel_err"].median()
        mle = df[f"{var}_log_err"].mean()

        print(f"{var:<12} | {mre:<14.4f} | {mdre:<14.4f} | {mle:<14.4f}")

    if not has_output:
        print("  (No valid parameters with data)")

    print("=" * 70 + "\n")


def print_calibration_check(df: pd.DataFrame, params: list[str]):
    """Print Bayesian calibration coverage statistics."""
    print("BAYESIAN CALIBRATION CHECK (if std available):")
    print("-" * 50)

    has_std = False
    for p in params:
        true = f"{p}_true"
        pred = f"{p}_map"

        df[f"{p}_log_err"] = np.abs(
            np.log10(df[pred].clip(lower=1e-12)) - np.log10(df[true].clip(lower=1e-12))
        )

        std_col = f"{p}_std_log"
        log_err_col = f"{p}_log_err"

        if std_col not in df.columns or log_err_col not in df.columns:
            continue

        if df[std_col].isna().all() or df[log_err_col].isna().all():
            continue

        has_std = True
        valid_mask = df[std_col].notna() & df[log_err_col].notna()
        valid_df = df[valid_mask]

        within_2std = valid_df[log_err_col] <= (2 * valid_df[std_col])
        coverage = within_2std.mean() * 100

        # Calculate lambda: the factor by which std must be scaled so that
        # exactly 95% of |log errors| fall within 2 * lambda * std.
        # This is equivalent to finding the 95th percentile of (log_err / std) / 2.
        ratios = valid_df[log_err_col] / (2 * valid_df[std_col])
        lam = np.percentile(ratios, 95)

        print(
            f"  {p}: {coverage:.1f}% within 2σ  |  calibration λ = {lam:.3f}  "
            "(multiply std by λ for exact 95%)"
        )

    if has_std:
        print("  [~95% = Well calibrated | <95% = Overconfident | >95% = Conservative]")
        print(
            "  [λ < 1 = std too wide | λ > 1 = std too narrow | "
            "λ = 1 = perfectly calibrated]"
        )
    else:
        print("  (No parameters with valid std data)")
    print()


def plot_comparison(df: pd.DataFrame, var_name: str, output_dir: Path):
    """Create true vs predicted scatter plot in log-log space."""
    true_col, pred_col = f"{var_name}_true", f"{var_name}_map"

    if true_col not in df.columns or pred_col not in df.columns:
        return

    # Skip if all values are NaN or non-positive
    valid_mask = (
        (df[true_col].notna())
        & (df[pred_col].notna())
        & (df[true_col] > 0)
        & (df[pred_col] > 0)
    )
    if valid_mask.sum() < 2:  # Need at least 2 points to plot
        return

    df_valid = df[valid_mask]

    plt.figure(figsize=(5, 5))
    plt.scatter(df_valid[true_col], df_valid[pred_col], alpha=0.6)

    lims = [
        min(df_valid[true_col].min(), df_valid[pred_col].min()),
        max(df_valid[true_col].max(), df_valid[pred_col].max()),
    ]
    plt.plot(lims, lims, "r--", alpha=0.75, zorder=0, label="Ideal Parity")

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(f"True {var_name}")
    plt.ylabel(f"Predicted {var_name} (MAP)")
    plt.title(f"{var_name}: True vs Predicted")
    plt.legend()
    plt.grid(True, which="both", alpha=0.2)

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"01_parity_{var_name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_parameter_space(df: pd.DataFrame, params: list[str], output_dir: Path):
    """Create parameter space scatter plot colored by error (if at least 2 params)."""
    if len(params) < 2:
        return

    p_x, p_y = params[0], params[1]
    error_column = f"{p_y}_log_err"

    if error_column not in df.columns:
        return

    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(
        df[f"{p_x}_true"],
        df[f"{p_y}_true"],
        c=df[error_column],
        cmap="viridis",
        alpha=0.7,
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(f"True {p_x}")
    plt.ylabel(f"True {p_y}")
    plt.title(f"Parameter Space: {p_x} vs {p_y}\n(Color = {p_y} Log Error)")
    plt.colorbar(scatter, label=f"{p_y} Log10 Error")
    plt.grid(True, which="both", alpha=0.2)

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        output_dir / f"02_parameter_space_{p_x}_{p_y}.png", dpi=150, bbox_inches="tight"
    )
    plt.close()


def plot_cross_parameter_errors(df: pd.DataFrame, params: list[str], output_dir: Path):
    """Plot error of one parameter vs true value of another."""
    if len(params) < 2:
        return

    p_x, p_y = params[0], params[1]

    # Plot 1: p_y error vs p_x
    if f"{p_y}_log_err" in df.columns and f"{p_x}_true" in df.columns:
        plt.figure(figsize=(7, 6))
        plt.scatter(
            np.log10(df[f"{p_x}_true"].clip(lower=1e-12)),
            df[f"{p_y}_log_err"],
            alpha=0.7,
        )
        plt.xlabel(f"log10(True {p_x})")
        plt.ylabel(f"{p_y} Log10 Error")
        plt.title(f"{p_y} Prediction Error vs log10({p_x})")
        plt.grid(True, alpha=0.3)

        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            output_dir / f"03_error_{p_y}_vs_{p_x}.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

    # Plot 2: p_x error vs p_y
    if f"{p_x}_log_err" in df.columns and f"{p_y}_true" in df.columns:
        plt.figure(figsize=(7, 6))
        plt.scatter(
            np.log10(df[f"{p_y}_true"].clip(lower=1e-12)),
            df[f"{p_x}_log_err"],
            alpha=0.7,
        )
        plt.xlabel(f"log10(True {p_y})")
        plt.ylabel(f"{p_x} Log10 Error")
        plt.title(f"{p_x} Prediction Error vs log10({p_y})")
        plt.grid(True, alpha=0.3)

        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            output_dir / f"03_error_{p_x}_vs_{p_y}.png", dpi=150, bbox_inches="tight"
        )
        plt.close()


def plot_calibration_scatter(df: pd.DataFrame, params: list[str], output_dir: Path):
    """Create calibration scatter plots (if std columns available)."""
    for p in params:
        std_col = f"{p}_std_log"
        true = f"{p}_true"
        pred = f"{p}_map"

        df[f"{p}_log_err"] = np.abs(
            np.log10(df[pred].clip(lower=1e-12)) - np.log10(df[true].clip(lower=1e-12))
        )

        if std_col not in df.columns or true not in df.columns:
            continue

        plt.figure(figsize=(7, 5))
        plt.scatter(df[std_col], df[f"{p}_log_err"], alpha=0.5, edgecolors="k")

        max_std = df[std_col].max()
        plt.plot([0, max_std], [0, max_std], "r--", label="1σ Line")
        plt.plot([0, max_std], [0, 2 * max_std], "g--", label="2σ Line (~95%)")

        plt.xlabel(f"Posterior Std Dev {p} (log10 space)")
        plt.ylabel(f"Absolute Log Error {p} (dex)")
        plt.xscale("log")
        plt.yscale("log")
        plt.title(f"Calibration Check: {p}")
        plt.legend()
        plt.grid(True, alpha=0.3)

        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            output_dir / f"04_calibration_{p}.png", dpi=150, bbox_inches="tight"
        )
        plt.close()


def analyze_regime_classification(df: pd.DataFrame, output_dir: Path):
    """Analyze regime classification (Reaction vs Diffusion Limited) if s0, r, k
    present."""
    # Check if necessary columns exist
    required_cols = ["s0_true", "s0_map", "r_true", "r_map"]
    if not all(col in df.columns for col in required_cols):
        return

    print("\n" + "=" * 70)
    print("REGIME CLASSIFICATION ANALYSIS (s0 vs r)")
    print("=" * 70)

    # Define regimes
    df["true_is_reaction"] = df["s0_true"] > df["r_true"]
    df["pred_is_reaction"] = df["s0_map"] > df["r_map"]

    # Confusion matrix
    y_true = df["true_is_reaction"].astype(int)
    y_pred = df["pred_is_reaction"].astype(int)

    cm = confusion_matrix(y_true, y_pred)
    labels = ["Diffusion (r ≥ s0)", "Reaction (s0 > r)"]

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
    )
    plt.xlabel("Predicted Regime (MAP)")
    plt.ylabel("True Regime")
    plt.title("Regime Classification Confusion Matrix")

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        output_dir / "05_regime_confusion_matrix.png", dpi=150, bbox_inches="tight"
    )
    plt.close()

    # Print summary
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nOverall Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")

    # Only print full report if we have both classes
    if len(np.unique(y_true)) > 1:
        print(classification_report(y_true, y_pred, target_names=labels))
    else:
        # If only one class is present, print simple summary
        single_label = labels[int(y_true.iloc[0])] if len(y_true) > 0 else "Unknown"
        print(f"  (All samples belong to: {single_label})")

    # Find misclassified points
    misclassified = df[df["true_is_reaction"] != df["pred_is_reaction"]].copy()
    print(f"\nFound {len(misclassified)} Misclassified Points (out of {len(df)})")

    if not misclassified.empty:
        misclassified["true_ratio_s0_r"] = (
            misclassified["s0_true"] / misclassified["r_true"]
        )
        misclassified["pred_ratio_s0_r"] = (
            misclassified["s0_map"] / misclassified["r_map"]
        )

        cols_to_show = [
            "s0_true",
            "r_true",
            "true_ratio_s0_r",
            "s0_map",
            "r_map",
            "pred_ratio_s0_r",
        ]
        print(
            misclassified[cols_to_show].to_string(
                index=False, float_format="{:.6f}".format
            )
        )

    # Ratio plot
    plt.figure(figsize=(6, 6))
    plt.scatter(
        df["s0_true"] / df["r_true"],
        df["s0_map"] / df["r_map"],
        c=(df["true_is_reaction"] != df["pred_is_reaction"]).astype(int),
        cmap="coolwarm",
        alpha=0.7,
        label="Misclassified"
        if (df["true_is_reaction"] != df["pred_is_reaction"]).any()
        else "Correct",
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.axhline(1, color="k", linestyle="--", alpha=0.5, label="Decision boundary")
    plt.axvline(1, color="k", linestyle="--", alpha=0.5)

    plt.xlabel("True Ratio (s0/r)")
    plt.ylabel("Predicted Ratio (s0/r)")
    plt.title("Regime Crossing: True Ratio vs Predicted Ratio\n(Red = Misclassified)")
    plt.grid(True, which="both", alpha=0.2)
    plt.legend()

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "05_regime_ratio_plot.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Filtered analysis (s0 > r cases)
    df_filtered = df[df["s0_map"] > df["r_map"]].copy()

    if not df_filtered.empty:
        print(
            "\n--- Metrics for Reaction-Limited Regime (s0 > r): "
            f"n={len(df_filtered)} ---"
        )
        for param in ["s0", "k", "r"]:
            if f"{param}_log_err" in df_filtered.columns:
                print(
                    f"  {param}: Mean Log Error = "
                    f"{df_filtered[f'{param}_log_err'].mean():.4f}"
                )

    print("=" * 70 + "\n")


def determine_parameter_influence(
    df: pd.DataFrame, params: list[str], output_dir: Path
):
    """Determine wether the extra parameters (r, d0, CVD) actually contribute to the
    model in any way."""
    # if this is the base case, there is no comparison, stop function
    if len(params) <= 2 or len(params) >= 4:
        return

    EXTRA_PARAMS = ["d0", "s_CVD", "r"]
    for p in params:
        if p in EXTRA_PARAMS:
            param_active = p

    phy_model = PhysicsModel(AR=1000)
    XI_OBS = np.linspace(0, 1, 50)

    mae_lst = []
    for _, row in df.iterrows():
        truth_dict = {p: row[f"{p}_true"] for p in params}

        _, theta_with_params = phy_model.evaluate(XI_OBS, **truth_dict)
        _, theta_without_params = phy_model.evaluate(
            XI_OBS, **{p: truth_dict[p] for p in truth_dict if p not in EXTRA_PARAMS}
        )
        error = mean_absolute_error(theta_with_params, theta_without_params)
        mae_lst.append(error)

    plt.figure(figsize=(7, 6))
    plt.scatter(np.log10(df[f"{param_active}_true"]), mae_lst)
    plt.xlabel(f"10log({param_active})")
    plt.ylabel(f"MAE between plot with and without {param_active}")
    plt.title("Impact analysis of parameters")
    plt.grid(True)

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "07_param_error.png", dpi=150, bbox_inches="tight")
    plt.close()


def analyze_group(
    df: pd.DataFrame,
    case_type: str,
    profile_count: int,
    output_dir: Path,
    verbose: bool = True,
    param_influence: bool = False,
) -> None:
    """Analyze and generate plots for a single case/profile combination.

    Parameters
    ----------
    df : pd.DataFrame
        Filtered DataFrame for this group
    case_type : str
        Parameter combination name (e.g., "base", "d0")
    profile_count : int
        Number of profiles (1, 2, or 3)
    output_dir : Path
        Directory to save outputs
    verbose : bool
        Whether to print metrics to terminal
    """
    if df.empty:
        return

    # Create subdirectory for this group
    group_dir = output_dir / f"{case_type}_profiles{profile_count}"

    # Detect parameters
    params = detect_parameters(df)

    # Compute error metrics
    df = compute_error_metrics(df, params)

    # Filter params to only those with valid data
    valid_params = []
    for p in params:
        true_col = f"{p}_true"
        if true_col in df.columns and not df[true_col].isna().all():
            valid_params.append(p)

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"CASE: {case_type} | PROFILES: {profile_count} | N={len(df)}")
        print(f"Parameters: {', '.join(valid_params)}")
        print(f"{'=' * 70}")
        print_metrics_summary(df, valid_params)
        print_calibration_check(df, valid_params)

    # Generate plots
    for var in valid_params:
        plot_comparison(df, var, group_dir)

    plot_parameter_space(df, valid_params, group_dir)
    plot_cross_parameter_errors(df, valid_params, group_dir)
    plot_calibration_scatter(df, valid_params, group_dir)

    # Regime analysis
    if verbose:
        analyze_regime_classification(df, group_dir)

    # analyse parameter influences
    if param_influence:
        determine_parameter_influence(df, valid_params, group_dir)


def main():
    """Main entry point for batch analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze batch validation results by case type and profile count."
    )
    parser.add_argument(
        "--input-results",
        type=str,
        default="data/snellius_merged_log_31-05.csv",
        help="Path to CSV file with inference results.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/batch_analysis"),
        help="Root directory for all output plots.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal output (still generates plots).",
    )

    parser.add_argument(
        "--param-influence",
        type=bool,
        default=False,
        help="Whether to run parameter influence analysis",
    )

    args = parser.parse_args()

    input_path = Path(args.input_results)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    print(f"Loading results from: {input_path}")
    df = pd.read_csv(input_path)

    # Check for grouping columns
    if (
        "parameter_combination" not in df.columns
        or "observation_count" not in df.columns
    ):
        print(
            "Error: CSV must have 'parameter_combination' and "
            "'observation_count' columns."
        )
        sys.exit(1)

    plt.scatter(df["s0_std_log"], df["k_std_log"], alpha=0.5)
    plt.xscale("log")
    plt.yscale("log")
    plt.savefig(args.output_dir / "test.png", dpi=150, bbox_inches="tight")

    # Get unique combinations
    case_types = sorted(df["parameter_combination"].unique())
    profile_counts = sorted(df["observation_count"].unique())

    print(f"\nFound {len(case_types)} case type(s): {', '.join(case_types)}")
    print(f"Found {len(profile_counts)} profile count(s): {profile_counts}\n")

    # Analyze each group
    for case_type in case_types:
        for profile_count in profile_counts:
            mask = (df["parameter_combination"] == case_type) & (
                df["observation_count"] == profile_count
            )
            group_df = df[mask].copy()

            if not group_df.empty:
                analyze_group(
                    group_df,
                    case_type,
                    profile_count,
                    args.output_dir,
                    verbose=not args.quiet,
                    param_influence=args.param_influence,
                )

    print(f"\n✓ Analysis complete. Plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
