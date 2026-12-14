"""Joint plasma inference using two TMA Werbrouck profiles.

Runs a single MCMC to estimate (s0, k, r) using two profile files
measured at different dose times. The second profile is linked to the
first by scaling the `k` parameter according to exposure time.

Usage:
    python experiments/joint_plasma_inference_two_profiles.py --profiles \
        data/plasma/TMA_Werbrouck_5s_zero_padded.xlsx \
        data/plasma/TMA_Werbrouck_10s_zero_padded.xlsx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bipad import NullTracker, build_surrogate, plasma_config, run_mcmc
from bipad.likelihoods import ProfileObservation, ScaleParameterTransform
from bipad.plotting import plot_pairwise_posteriors, plot_profile_fit
from bipad.presets import single_profile_observation

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_profile(path: Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    if "Distance" in df.columns and "Normalized signal" in df.columns:
        xi = df["Distance"].astype(float)
        theta = df["Normalized signal"].astype(float)
    elif df.shape[1] >= 2:
        xi = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        theta = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    else:
        raise ValueError(f"Could not parse profile data from {path}")

    mask = xi.notna() & theta.notna()
    return np.asarray(xi[mask], dtype=float), np.asarray(theta[mask], dtype=float)


def extract_time_seconds(path: str) -> float | None:
    import re

    match = re.search(r"(\d+\.?\d*)s", path)
    return float(match.group(1)) if match else None


def build_observations(profile_paths: list[Path], sigma: float):
    profiles = [load_profile(p) for p in profile_paths]
    times = [extract_time_seconds(str(p)) for p in profile_paths]
    t_ref = times[0] or 1.0

    observations = []
    for i, (xi, theta) in enumerate(profiles):
        if i == 0:
            observations.append(single_profile_observation(xi, theta, sigma))
        else:
            t_i = times[i] or t_ref
            factor = t_i / t_ref if t_ref != 0 else 1.0
            observations.append(
                ProfileObservation(
                    xi_obs=xi,
                    theta_obs=theta,
                    theta_sigma=sigma,
                    transform=ScaleParameterTransform(parameter="k", factor=factor),
                    name=f"profile_{i + 1}",
                )
            )

    return observations


def parse_args():
    p = argparse.ArgumentParser(
        description="Joint plasma inference for (s0, k, r) with two profiles"
    )
    p.add_argument(
        "--profiles",
        nargs=2,
        type=Path,
        default=[
            REPO_ROOT / "data" / "plasma" / "TMA_Werbrouck_5s.xlsx",
            REPO_ROOT / "data" / "plasma" / "TMA_Werbrouck_10s.xlsx",
        ],
        help="Two profile files to use for joint inference",
    )
    p.add_argument("--theta-sigma", type=float, default=0.05)
    p.add_argument("--nwalkers", type=int, default=32)
    p.add_argument("--nsteps", type=int, default=4000)
    p.add_argument("--burn-frac", type=float, default=0.25)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output" / "joint_plasma_two_profiles",
    )
    p.add_argument("--show-plots", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    profile_paths = [p.resolve() for p in args.profiles]
    observations = build_observations(profile_paths, args.theta_sigma)
    times = [extract_time_seconds(str(p)) for p in profile_paths]
    t_ref = times[0] or 1.0
    dose_factors = [((t or t_ref) / t_ref if t_ref != 0 else 1.0) for t in times]
    print(dose_factors)  # Debug print to check dose factors

    config = plasma_config(
        bounds={"s0": (1e-5, 1e-1), "k": (1e-6, 1e10), "r": (1e-5, 1e-1)}
    )
    model = build_surrogate(config["names"])  # type: ignore[arg-type]

    results = run_mcmc(
        model=model,
        config=config,
        observations=observations,
        nwalkers=args.nwalkers,
        nsteps=args.nsteps,
        burn_frac=args.burn_frac,
        tracker=NullTracker(),
    )

    summary = {
        "parameter_names": results["parameter_names"],
        "map": results["map"].tolist(),
        "mle": results["mle"].tolist(),
        "max_loglike": results["max_loglike"],
        "bic": results.get("bic"),
    }
    with open(args.output_dir / "results_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    plot_pairwise_posteriors(
        results, save_path=args.output_dir / "posteriors.png", show_plot=args.show_plots
    )

    for i, p in enumerate(profile_paths):
        xi, theta = load_profile(p)
        map_params = {
            n: float(v) for n, v in zip(results["parameter_names"], results["map"])
        }
        map_params["k"] *= dose_factors[i]
        _, pred = model.evaluate(
            xi, **{k: np.asarray([v]) for k, v in map_params.items()}
        )
        pred = np.asarray(pred).reshape(-1)
        plot_profile_fit(
            xi_obs=xi,
            theta_obs=theta,
            predictions=[{"xi_obs": xi, "theta_pred": pred, "label": "Surrogate MAP"}],
            save_path=args.output_dir / f"fit_profile_{i + 1}.png",
            show_plot=args.show_plots,
        )

    print("Done. Results and plots are in:", args.output_dir)


if __name__ == "__main__":
    main()
