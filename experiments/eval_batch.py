"""Post-processing and validation diagnostics for batch inference results.

Loads inference results from CSV and generates:
- Error metrics (log-space and linear-space)
- Bayesian calibration checks (coverage analysis)
- Diagnostic plots (truth vs prediction, error surfaces, calibration)

Supports any parameter configuration automatically detected from CSV structure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def validate_inference_results(
    csv_path: str, output_dir: Path | None = None, show_plots: bool = False
):
    """Dynamically load inference results and generate validation diagnostics.

    Analyzes posterior estimates against known truth parameters. Automatically
    detects parameters from CSV columns ending in '_true'. Computes log-space
    and linear-space errors, performs Bayesian calibration checks, and generates
    diagnostic plots.

    Parameters
    ----------
    csv_path : str
        Path to CSV file with inference results. Must have columns like:
        {param}_true, {param}_map, {param}_std (optional).
    output_dir : Path, optional
        Directory to save diagnostic plots. If None, plots are shown interactively.
    show_plots : bool, optional
        Whether to display plots interactively in addition to saving. Default: False.

    Examples
    --------
    >>> validate_inference_results('results.csv', output_dir=Path('output'))
    """
    # ---- Load CSV ----
    df = pd.read_csv(csv_path)

    # ---- Identify Parameters ----
    # Find all parameters by looking for columns ending in '_true'
    params = [col.replace("_true", "") for col in df.columns if col.endswith("_true")]

    if not params:
        print("Error: No columns ending in '_true' found in the CSV.")
        return

    print(f"Detected parameters: {', '.join(params)}")

    # ============================================================
    # ERROR DEFINITIONS (LOG-SPACE CONSISTENT)
    # ============================================================
    metrics = []

    for p in params:
        map_col = f"{p}_map"
        true_col = f"{p}_true"

        # Ensure values are strictly positive for log10 to avoid warnings/inf
        valid_mask = (df[map_col] > 0) & (df[true_col] > 0)

        # Signed log10 errors
        df.loc[valid_mask, f"{p}_log_error_signed"] = np.log10(
            df.loc[valid_mask, map_col]
        ) - np.log10(df.loc[valid_mask, true_col])

        # Absolute log10 errors
        df[f"{p}_log_error"] = np.abs(df[f"{p}_log_error_signed"])
        metrics.append(f"{p}_log_error")

    # ============================================================
    # TERMINAL SUMMARY
    # ============================================================
    print("\n" + "=" * 60)
    print(f"{'MODEL EVALUATION SUMMARY (LOG SPACE)':^60}")
    print("=" * 60)

    summary_list = []
    for m in metrics:
        if m in df.columns:
            summary_list.append(
                {
                    "Metric": m,
                    "Mean": df[m].mean(),
                    "Median": df[m].median(),
                    "Max": df[m].max(),
                    "StdDev": df[m].std(),
                }
            )

    summary_df = pd.DataFrame(summary_list)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ============================================================
    # BAYESIAN CALIBRATION CHECK (LOG SPACE)
    # ============================================================
    print("\n" + "=" * 60)

    has_std = any(f"{p}_std" in df.columns for p in params)

    if has_std:
        for p in params:
            std_col = f"{p}_std"
            if std_col in df.columns:
                # Coverage rule: |log error| <= 2 * posterior log std
                within_2std = df[f"{p}_log_error"] <= (2 * df[std_col])
                coverage = within_2std.mean() * 100
                print(f"Bayesian Coverage ({p}, log space): {coverage:.1f}% within 2σ")

        print("Interpretation: ~95% = Well calibrated | <95% = Overconfident | >95% = Conservative")
    else:
        print("Bayesian Coverage Skipped: No '_std' columns detected in the CSV.")
    print("=" * 60 + "\n")

    # ============================================================
    # TRUE VS PREDICTED (LOG-LOG)
    # ============================================================
    for p in params:
        plt.figure()
        map_col = f"{p}_map"
        true_col = f"{p}_true"

        plt.scatter(df[true_col], df[map_col], alpha=0.6)

        # Plot y=x reference line
        min_val = min(df[true_col].min(), df[map_col].min())
        max_val = max(df[true_col].max(), df[map_col].max())
        plt.plot([min_val, max_val], [min_val, max_val], "r--")

        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel(f"True {p}")
        plt.ylabel(f"Predicted {p} (MAP)")
        plt.title(f"{p}: True vs Predicted (log-log)")

        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_dir / f"truth_vs_pred_{p}.png", dpi=150, bbox_inches="tight")
            plt.close()
        elif show_plots:
            plt.show()
        else:
            plt.close()

    # ============================================================
    # 2D ERROR GRID (LOG SPACE) - Uses first two params found
    # ============================================================
    if len(params) >= 2:
        p_x, p_y = params[0], params[1]
        error_column = f"{p_y}_log_error"  # Defaulting color to the second param's error

        try:
            grid = df.pivot_table(
                index=f"{p_y}_true", columns=f"{p_x}_true", values=error_column, aggfunc="mean"
            )

            X, Y = np.meshgrid(np.log10(grid.columns), np.log10(grid.index))

            plt.figure(figsize=(8, 6))
            plt.scatter(X.flatten(), Y.flatten(), c=grid.values.flatten(), s=80, cmap="jet")
            plt.colorbar(label=f"Absolute Log10 Error ({p_y})")
            plt.xlabel(f"log10({p_x}_true)")
            plt.ylabel(f"log10({p_y}_true)")
            plt.title(f"Error Surface: {error_column} across {p_x} & {p_y}")

            if output_dir:
                output_dir.mkdir(parents=True, exist_ok=True)
                plt.savefig(
                    output_dir / f"error_surface_{p_x}_{p_y}.png", dpi=150, bbox_inches="tight"
                )
                plt.close()
            elif show_plots:
                plt.show()
            else:
                plt.close()
        except ValueError as e:
            print(
                f"\nCould not generate 2D Error Grid: {e}. "
                "(Ensure true values form a clean grid without duplicates)."
            )

    # ============================================================
    # CALIBRATION SCATTER (LOG SPACE CONSISTENT)
    # ============================================================
    if has_std:
        for p in params:
            std_col = f"{p}_std"
            if std_col in df.columns:
                plt.figure(figsize=(7, 5))
                plt.scatter(df[std_col], df[f"{p}_log_error"], alpha=0.5, edgecolors="k")

                max_std = df[std_col].max()
                plt.plot([0, max_std], [0, max_std], "r--", label="1σ Line")
                plt.plot([0, max_std], [0, 2 * max_std], "g--", label="2σ Line (~95%)")

                plt.xlabel(f"Posterior Std Dev {p} (log10 space)")
                plt.ylabel(f"Absolute Log Error {p} (dex)")
                plt.title(f"Calibration Check: {p} (Log Space)")
                plt.legend()
                plt.grid(True, alpha=0.3)

                if output_dir:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    plt.savefig(output_dir / f"calibration_{p}.png", dpi=150, bbox_inches="tight")
                    plt.close()
                elif show_plots:
                    plt.show()
                else:
                    plt.close()


def parse_args():
    """Parse command-line arguments for batch validation."""
    parser = argparse.ArgumentParser(
        description="Validate batch inference results and generate diagnostic plots."
    )
    parser.add_argument(
        "--input-results",
        type=str,
        default="output/batch_validation_results.csv",
        help="Path to CSV file with inference results. Default: output/batch_validation_results.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save diagnostic plots. If not specified, plots are displayed interactively.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display plots interactively in addition to saving them (requires --output-dir).",
    )
    return parser.parse_args()


def main():
    """Main entry point for batch validation."""
    args = parse_args()

    input_path = Path(args.input_results)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    print(f"Loading results from: {input_path}")
    validate_inference_results(
        str(input_path), output_dir=args.output_dir, show_plots=args.show_plots
    )

    if args.output_dir:
        print(f"Plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

    """
    Dynamically loads inference results and generates validation diagnostics
    for any configuration of parameters.
    """
    # ---- Load CSV ----
    df = pd.read_csv(csv_path)

    # ---- Identify Parameters ----
    # Find all parameters by looking for columns ending in '_true'
    params = [col.replace("_true", "") for col in df.columns if col.endswith("_true")]

    if not params:
        print("Error: No columns ending in '_true' found in the CSV.")

    print(f"Detected parameters: {', '.join(params)}")

    # ============================================================
    # ERROR DEFINITIONS (LOG-SPACE CONSISTENT)
    # ============================================================
    metrics = []

    for p in params:
        map_col = f"{p}_map"
        true_col = f"{p}_true"

        # Ensure values are strictly positive for log10 to avoid warnings/inf
        valid_mask = (df[map_col] > 0) & (df[true_col] > 0)

        # Signed log10 errors
        df.loc[valid_mask, f"{p}_log_error_signed"] = np.log10(
            df.loc[valid_mask, map_col]
        ) - np.log10(df.loc[valid_mask, true_col])

        # Absolute log10 errors
        df[f"{p}_log_error"] = np.abs(df[f"{p}_log_error_signed"])
        metrics.append(f"{p}_log_error")

    # ============================================================
    # TERMINAL SUMMARY
    # ============================================================
    print("\n" + "=" * 60)
    print(f"{'MODEL EVALUATION SUMMARY (LOG SPACE)':^60}")
    print("=" * 60)

    summary_list = []
    for m in metrics:
        if m in df.columns:
            summary_list.append(
                {
                    "Metric": m,
                    "Mean": df[m].mean(),
                    "Median": df[m].median(),
                    "Max": df[m].max(),
                    "StdDev": df[m].std(),
                }
            )

    summary_df = pd.DataFrame(summary_list)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ============================================================
    # BAYESIAN CALIBRATION CHECK (LOG SPACE)
    # ============================================================
    print("\n" + "=" * 60)

    has_std = any(f"{p}_std" in df.columns for p in params)

    if has_std:
        for p in params:
            std_col = f"{p}_std"
            if std_col in df.columns:
                # Coverage rule: |log error| <= 2 * posterior log std
                within_2std = df[f"{p}_log_error"] <= (2 * df[std_col])
                coverage = within_2std.mean() * 100
                print(f"Bayesian Coverage ({p}, log space): {coverage:.1f}% within 2σ")

        print("Interpretation: ~95% = Well calibrated | <95% = Overconfident | >95% = Conservative")
    else:
        print("Bayesian Coverage Skipped: No '_std' columns detected in the CSV.")
    print("=" * 60 + "\n")

    # ============================================================
    # TRUE VS PREDICTED (LOG-LOG)
    # ============================================================
    for p in params:
        plt.figure()
        map_col = f"{p}_map"
        true_col = f"{p}_true"

        plt.scatter(df[true_col], df[map_col], alpha=0.6)

        # Plot y=x reference line
        min_val = min(df[true_col].min(), df[map_col].min())
        max_val = max(df[true_col].max(), df[map_col].max())
        plt.plot([min_val, max_val], [min_val, max_val], "r--")

        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel(f"True {p}")
        plt.ylabel(f"Predicted {p} (MAP)")
        plt.title(f"{p}: True vs Predicted (log-log)")
        plt.show()

    # ============================================================
    # 2D ERROR GRID (LOG SPACE) - Uses first two params found
    # ============================================================
    if len(params) >= 2:
        p_x, p_y = params[0], params[1]
        error_column = f"{p_y}_log_error"  # Defaulting color to the second param's error

        try:
            grid = df.pivot_table(
                index=f"{p_y}_true", columns=f"{p_x}_true", values=error_column, aggfunc="mean"
            )

            X, Y = np.meshgrid(np.log10(grid.columns), np.log10(grid.index))

            plt.figure(figsize=(8, 6))
            plt.scatter(X.flatten(), Y.flatten(), c=grid.values.flatten(), s=80, cmap="jet")
            plt.colorbar(label=f"Absolute Log10 Error ({p_y})")
            plt.xlabel(f"log10({p_x}_true)")
            plt.ylabel(f"log10({p_y}_true)")
            plt.title(f"Error Surface: {error_column} across {p_x} & {p_y}")
            plt.show()
        except ValueError as e:
            print(
                f"\nCould not generate 2D Error Grid: {e}. (Ensure true values form a clean grid without duplicates)."
            )

    # ============================================================
    # CALIBRATION SCATTER (LOG SPACE CONSISTENT)
    # ============================================================
    if has_std:
        for p in params:
            std_col = f"{p}_std"
            if std_col in df.columns:
                plt.figure(figsize=(7, 5))
                plt.scatter(df[std_col], df[f"{p}_log_error"], alpha=0.5, edgecolors="k")

                max_std = df[std_col].max()
                plt.plot([0, max_std], [0, max_std], "r--", label="1σ Line")
                plt.plot([0, max_std], [0, 2 * max_std], "g--", label="2σ Line (~95%)")

                plt.xlabel(f"Posterior Std Dev {p} (log10 space)")
                plt.ylabel(f"Absolute Log Error {p} (dex)")
                plt.title(f"Calibration Check: {p} (Log Space)")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.show()
