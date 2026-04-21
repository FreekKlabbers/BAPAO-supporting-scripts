"""Plot random surrogate-dataset profiles against bundled surrogate predictions.

This is a quick visual scan utility for checking how well a trained surrogate
matches randomly selected profiles from ``data/surrogate_dataset``.

Example
-------
python examples/plot_surrogate_scan.py --dataset-name r_d0 --dataset-kind full --n-plots 12
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bipad import build_surrogate
from bipad.parameters import canonicalize_param_names
from bipad.train import normalize_surrogate_result_entry
import matplotlib.pyplot as plt

DATASET_PARAMETER_MAP = {
    "s_CVD": "s0_CVD",
}

AVAILABLE_DATASET_NAMES = (
    "base",
    "d0",
    "r",
    "r_d0",
    "s0_CVD",
    "d0_s0_CVD",
    "r_s0_CVD",
    "r_d0_s0_CVD",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot random observed profiles from surrogate_dataset alongside the "
            "matching bundled surrogate predictions."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "surrogate_dataset",
        help="Directory containing the surrogate pickle datasets.",
    )
    parser.add_argument(
        "--dataset-name",
        choices=AVAILABLE_DATASET_NAMES,
        default="base",
        help="Dataset identifier to scan.",
    )
    parser.add_argument(
        "--dataset-kind",
        choices=("full", "dynamic"),
        default="full",
        help="Choose whether to scan the full or dynamic dataset pickles.",
    )
    parser.add_argument(
        "--n-plots",
        type=int,
        default=12,
        help="Number of random sample/dose profiles to plot.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducible sample selection.",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=None,
        help="Optional output image path. Defaults to output/surrogate_scan_<kind>_<name>.png.",
    )
    return parser.parse_args()


def _load_pickle(path: Path) -> list[Any]:
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    if isinstance(data, list):
        return data
    return [data]

def _active_params_from_dataset_name(dataset_name: str) -> tuple[str, ...]:
    if dataset_name == "base":
        return ("s0", "k")

    tokens = ["s0_CVD", "d0", "r"]
    active_options: list[str] = []
    remainder = dataset_name
    while remainder:
        matched = False
        for token in tokens:
            if remainder.startswith(token):
                active_options.append("s_CVD" if token == "s0_CVD" else token)
                remainder = remainder[len(token) :]
                if remainder.startswith("_"):
                    remainder = remainder[1:]
                matched = True
                break
        if not matched:
            raise ValueError(f"Unknown dataset token in name: {remainder}")

    return canonicalize_param_names(["s0", "k", *active_options])


def _settings_key(param_name: str) -> str:
    return DATASET_PARAMETER_MAP.get(param_name, param_name)


def _resolve_dataset_paths(
    data_dir: Path, dataset_kind: str, dataset_name: str
) -> tuple[Path, Path]:
    settings_path = data_dir / f"{dataset_kind}_settings_{dataset_name}.pkl"
    results_path = data_dir / f"{dataset_kind}_results_{dataset_name}.pkl"
    if not settings_path.exists():
        raise FileNotFoundError(f"Settings pickle not found: {settings_path}")
    if not results_path.exists():
        raise FileNotFoundError(f"Results pickle not found: {results_path}")
    return settings_path, results_path


def _parameter_summary(params: dict[str, float]) -> str:
    summary = []
    for name in ("s0", "r", "d0", "s_CVD"):
        if name in params:
            summary.append(f"{name}={params[name]:.1e}")
    return ", ".join(summary)


def _build_scan_figure(
    settings: list[dict[str, Any]],
    results: list[Any],
    *,
    active_param_names: tuple[str, ...],
    n_plots: int,
    seed: int,
    dataset_label: str,
):
    if not settings:
        raise ValueError("The selected settings file is empty.")
    if not results:
        raise ValueError("The selected results file is empty.")

    rng = np.random.default_rng(seed)
    surrogate = build_surrogate(active_param_names)

    ncols = min(4, max(1, math.ceil(math.sqrt(n_plots))))
    nrows = math.ceil(n_plots / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.8 * ncols, 3.8 * nrows),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    flat_axes = axes.ravel()
    mses: list[float] = []

    for plot_idx in range(n_plots):
        axis = flat_axes[plot_idx]
        sample_idx = int(rng.integers(len(settings)))
        result = normalize_surrogate_result_entry(results[sample_idx])
        setting = settings[sample_idx]

        xi = np.asarray(result["xi"], dtype=float).reshape(-1)
        doses = np.asarray(result["dose"], dtype=float).reshape(-1)
        theta = np.asarray(result["theta"], dtype=float)
        if theta.ndim == 1:
            theta = theta.reshape(1, -1)

        available_profiles = min(len(doses), theta.shape[0])
        if available_profiles == 0:
            raise ValueError(f"Sample {sample_idx} does not contain any profiles to plot.")

        dose_idx = int(rng.integers(available_profiles))
        dose = float(doses[dose_idx])
        theta_true = theta[dose_idx].reshape(-1)

        params = {"k": dose}
        for name in active_param_names:
            if name == "k":
                continue
            params[name] = float(setting[_settings_key(name)])

        _, theta_pred = surrogate.evaluate(xi=xi, **params)
        theta_pred = np.asarray(theta_pred, dtype=float).reshape(-1)
        mse = float(np.mean((theta_pred - theta_true) ** 2))
        mses.append(mse)

        axis.scatter(xi, theta_true, color="black", s=14, alpha=0.75, label="data")
        axis.plot(xi, theta_pred, color="tab:red", linewidth=2.0, label="surrogate")
        axis.set_title(
            f"sample {sample_idx} | k={dose:.1e} | mse={mse:.2e}",
            fontsize=10,
        )
        axis.text(
            0.02,
            0.02,
            _parameter_summary(params),
            transform=axis.transAxes,
            fontsize=8,
            va="bottom",
            ha="left",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 2.0},
        )
        axis.grid(True, alpha=0.25)
        axis.set_xlim(float(np.min(xi)), float(np.max(xi)))
        axis.set_ylim(-0.05, 1.05)

        if plot_idx == 0:
            axis.legend(loc="upper right")

    for axis in flat_axes[n_plots:]:
        axis.axis("off")

    for axis in axes[-1, :]:
        axis.set_xlabel("normalised depth")
    for axis in axes[:, 0]:
        axis.set_ylabel("normalised thickness")

    fig.suptitle(
        f"Surrogate scan: {dataset_label} | mean MSE={np.mean(mses):.2e}",
        fontsize=14,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig, mses


def main() -> None:
    args = parse_args()
    if args.n_plots <= 0:
        raise ValueError("--n-plots must be a positive integer.")

    settings_path, results_path = _resolve_dataset_paths(
        args.data_dir, args.dataset_kind, args.dataset_name
    )
    settings = _load_pickle(settings_path)
    results = _load_pickle(results_path)
    if len(settings) != len(results):
        raise ValueError(
            f"Settings file has {len(settings)} entries but results file has {len(results)}."
        )

    active_param_names = _active_params_from_dataset_name(args.dataset_name)
    dataset_label = f"{args.dataset_kind}_{args.dataset_name} ({', '.join(active_param_names)})"
    fig, mses = _build_scan_figure(
        settings,
        results,
        active_param_names=active_param_names,
        n_plots=args.n_plots,
        seed=args.seed,
        dataset_label=dataset_label,
    )

    save_path = args.save_path
    if save_path is None:
        save_path = (
            REPO_ROOT
            / "output"
            / f"surrogate_scan_{args.dataset_kind}_{args.dataset_name}_n{args.n_plots}.png"
        )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved surrogate scan to {save_path}")
    print(f"Plotted {args.n_plots} profiles from {dataset_label}")
    print(f"Mean MSE: {np.mean(mses):.3e}")
    print(f"Median MSE: {np.median(mses):.3e}")


if __name__ == "__main__":
    main()
