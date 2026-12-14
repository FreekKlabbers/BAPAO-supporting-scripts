"""
Compensate plasma-etch signal for linear background drift.

For each dataset:
  1. Load the CSV and normalize the raw signal.
  2. Compute diff = normalized_signal - 1.
  3. Fit a line to the positive-going part of diff vs Distance (the
     pre-etch-front baseline, where the signal drifts slightly above 1).
  4. Build a compensation curve from that fit, held flat outside the
     fitted distance range so it isn't extrapolated into the etched
     region, and subtract it from the normalized signal.
  5. Plot the original vs. compensated signal side by side with their
     difference, and save the compensated signal to a new CSV in the
     same two-column format the data was read in.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_FILES = [
    r"C:\Users\fklab\Documents\Git_Repos\bipad-1\data\plasma\SiO2_arts_3.8s.csv",
    r"C:\Users\fklab\Documents\Git_Repos\bipad-1\data\plasma\SiO2_arts_12s.csv",
    r"C:\Users\fklab\Documents\Git_Repos\bipad-1\data\plasma\SiO2_arts_38s.csv",
    r"C:\Users\fklab\Documents\Git_Repos\bipad-1\data\plasma\SiO2_arts_120s.csv",
]

NORMALIZATION_FACTOR = 0.8


def load_and_normalize(path: str) -> pd.DataFrame:
    """Load a CSV and normalize the signal column."""
    df = pd.read_csv(path)
    df["Normalized signal"] = df["Normalized signal"] / NORMALIZATION_FACTOR
    df["diff"] = df["Normalized signal"] - 1
    return df


def fit_drift_slope(df: pd.DataFrame) -> float:
    """
    Fit a line to the positive part of `diff` vs `Distance`, use it to build
    a compensation curve, and subtract it from the normalized signal. Adds
    `comp_full` and `signal_comp_full` columns to df.

    Returns the "bend point": the distance where the fitted baseline region
    ends and the signal transitions into the etch front / dropping regime.
    """
    mask = df["diff"] > 0
    fit_data = df.loc[mask, ["Distance", "diff"]].dropna()

    if len(fit_data) < 2:
        raise ValueError("Not enough positive-diff points to fit a slope.")

    slope, intercept = np.polyfit(fit_data["Distance"], fit_data["diff"], 1)

    print(slope, intercept)

    # The linear drift model is only valid over the distance range it was
    # fitted on (the pre-etch-front baseline). Extrapolating it further out
    # makes the compensation ramp away from zero over the etched region,
    # which is physically meaningless there. Hold it flat at the boundary
    # value instead of extrapolating.
    x_min, x_max = fit_data["Distance"].min(), fit_data["Distance"].max()
    clipped_distance = df["Distance"].clip(lower=x_min, upper=x_max)
    df["comp_full"] = slope * clipped_distance + intercept

    # The signal shouldn't go negative after compensation - clip at zero.
    df["signal_comp_full"] = (df["Normalized signal"] - df["comp_full"]).clip(lower=0)

    bend_point = x_max
    return bend_point


def plot_comparison(df: pd.DataFrame, title: str, bend_point: float) -> plt.Figure:
    """Plot original vs. compensated signal, and their difference."""
    fig, (ax_signal, ax_diff) = plt.subplots(1, 2, figsize=(12, 5))

    ax_signal.scatter(df["Distance"], df["Normalized signal"], s=15, label="Original")
    ax_signal.scatter(df["Distance"], df["signal_comp_full"], s=15, label="Compensated")
    ax_signal.axvline(bend_point, color="gray", linestyle="--", label="Bend point")
    ax_signal.set_xlabel("Distance (mm)")
    ax_signal.set_ylabel("Normalized signal")
    ax_signal.set_title(f"{title} - original vs. compensated")
    ax_signal.legend()

    correction = df["Normalized signal"] - df["signal_comp_full"]
    ax_diff.scatter(df["Distance"], correction, s=15, color="tab:red")
    ax_diff.axvline(bend_point, color="gray", linestyle="--", label="Bend point")
    ax_diff.set_xlabel("Distance (mm)")
    ax_diff.set_ylabel("Original - compensated")
    ax_diff.set_title(f"{title} - drift correction applied")
    ax_diff.legend()

    fig.tight_layout()
    return fig


def save_compensated(df: pd.DataFrame, source_path: str, output_dir: Path) -> Path:
    """Save the compensated signal in the same two-column format as the input CSV."""
    out_df = df[["Distance"]].copy()
    out_df["Normalized signal"] = df["signal_comp_full"]

    out_path = output_dir / f"{Path(source_path).stem}_compensated.csv"
    out_df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    output_dir = Path(DATA_FILES[0]).parent

    for path in DATA_FILES:
        name = Path(path).stem

        df = load_and_normalize(path)
        bend_point = fit_drift_slope(df)

        plot_comparison(df, name, bend_point)

        out_path = save_compensated(df, path, output_dir)
        print(f"Saved compensated data to {out_path}")

    plt.show()


if __name__ == "__main__":
    main()
