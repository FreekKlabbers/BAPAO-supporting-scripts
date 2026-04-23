"""Plot random surrogate-dataset profiles against bundled surrogate predictions.

This is a quick visual scan utility for checking how well a trained surrogate
matches randomly selected profiles from ``data/surrogate_dataset``.

Example
-------
python examples/plot_surrogate_scan.py --dataset-name r_d0 --dataset-kind full --n-plots 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bipad.train import (
    SurrogatePickleDataset,
    _active_params_from_dataset_name,
    _build_scan_figure,
    _resolve_dataset_paths,
)

# for default data directory and to resolve dataset paths
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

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


def main() -> None:
    args = parse_args()
    if args.n_plots <= 0:
        raise ValueError("--n-plots must be a positive integer.")

    settings_path, results_path = _resolve_dataset_paths(
        args.data_dir, args.dataset_kind, args.dataset_name
    )
    settings = SurrogatePickleDataset._load_pickle(settings_path)
    results = SurrogatePickleDataset._load_pickle(results_path)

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
    fig.savefig(save_path, dpi=800, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved surrogate scan to {save_path}")
    print(f"Plotted {args.n_plots} profiles from {dataset_label}")
    print(f"Mean MSE: {np.mean(mses):.3e}")
    print(f"Median MSE: {np.median(mses):.3e}")


if __name__ == "__main__":
    main()
