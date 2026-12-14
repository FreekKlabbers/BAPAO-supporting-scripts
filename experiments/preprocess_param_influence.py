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
from sklearn.metrics import (
    mean_absolute_error,
)

from bipad import PhysicsModel


def detect_parameters(df: pd.DataFrame) -> list[str]:
    """Detect available parameters from CSV columns.

    Looks for columns ending in '_true' and extracts parameter names.
    """
    params = [col.replace("_true", "") for col in df.columns if col.endswith("_true")]
    return sorted(params)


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
    for i, row in df.iterrows():
        truth_dict = {p: row[f"{p}_true"] for p in params}

        _, theta_with_params = phy_model.evaluate(XI_OBS, **truth_dict)
        _, theta_without_params = phy_model.evaluate(
            XI_OBS, **{p: truth_dict[p] for p in truth_dict if p not in EXTRA_PARAMS}
        )
        error = mean_absolute_error(theta_with_params, theta_without_params)
        mae_lst.append(error)
        # write back to df
        df.at[i, f"{param_active}_pi_error"] = error  # parameter influence error

    plt.figure(figsize=(7, 6))
    plt.scatter(np.log10(df[f"{param_active}_true"]), mae_lst)
    plt.xlabel(f"10log({param_active})")
    plt.ylabel(f"MAE between plot with and without {param_active}")
    plt.title("Impact analysis of parameters")
    plt.grid(True)

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "07_param_error.png", dpi=150, bbox_inches="tight")
    plt.close()
    return df


def analyze_group(
    df: pd.DataFrame,
    case_type: str,
    profile_count: int,
    output_dir: Path,
    param_influence: bool = False,
) -> pd.DataFrame:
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
    param_influence : bool
        Whether to analyze parameter influence
    """
    if df.empty:
        return df

    # Create subdirectory for this group
    group_dir = output_dir / f"{case_type}_profiles{profile_count}"

    # Detect parameters
    params = detect_parameters(df)

    # Filter params to only those with valid data
    valid_params = []
    for p in params:
        true_col = f"{p}_true"
        if true_col in df.columns and not df[true_col].isna().all():
            valid_params.append(p)

    # analyse parameter influences
    if param_influence:
        df = determine_parameter_influence(df, valid_params, group_dir)

    return df


def main():
    """Main entry point for batch analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze batch validation results by case type and profile count."
    )
    parser.add_argument(
        "--input-results",
        type=str,
        default="output/snellius_merged_new.csv",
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
        default=True,
        help="Wether to run param analysis",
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

    # Get unique combinations
    case_types = sorted(df["parameter_combination"].unique())
    profile_counts = sorted(df["observation_count"].unique())

    print(f"\nFound {len(case_types)} case type(s): {', '.join(case_types)}")
    print(f"Found {len(profile_counts)} profile count(s): {profile_counts}\n")

    # Analyze each group
    results = []
    for case_type in case_types:
        for profile_count in profile_counts:
            mask = (df["parameter_combination"] == case_type) & (
                df["observation_count"] == profile_count
            )
            group_df = df[mask].copy()

            if not group_df.empty:
                updated = analyze_group(
                    group_df,
                    case_type,
                    profile_count,
                    args.output_dir,
                    param_influence=args.param_influence,
                )
                if updated is not None:
                    results.append(updated)

    if results:
        pd.concat(results).to_csv(
            args.output_dir / "batch_analysis_results.csv", index=False
        )
    print(f"\n✓ Analysis complete. Plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
