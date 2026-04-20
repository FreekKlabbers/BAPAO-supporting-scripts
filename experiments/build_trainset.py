import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from bipad import DoseBasedContinuumUnified
from bipad.surrogate_data import (
    activation_name,
    generate_surrogate_settings,
    sample_multirange,
    save_surrogate_results,
)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# set what to generate
DEFAULT_ACTIVATION = {"r": True, "d0": False, "s0_CVD": False}

DEFAULT_SETTINGS = {
    "s0": 1e-2,
    "r": 1e-4,
    "k": 1e1,
    "d0": 1e-6,
    "s0_CVD": 1e-6,
}

THERMAL_K_CONFIG = [
    {"range": (-5, 1), "weight": 0.99},
    {"range": (-8, -5), "weight": 0.005},
    {"range": (1, 20), "weight": 0.005},
]

PLASMA_K_CONFIG = [
    {"range": (-5, 30), "weight": 0.99},
    {"range": (-8, -5), "weight": 0.005},
    {"range": (30, 110), "weight": 0.005},
]

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate surrogate training datasets for dose-based continuum simulations."
    )
    parser.add_argument(
        "--data-dir",
        default="data/surrogate_dataset",
        help="Output directory for generated dataset files.",
    )
    parser.add_argument(
        "--num-datapoints",
        type=int,
        default=3000,
        help="Number of parameter samples to generate per dataset.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=20,
        help="Number of workers used for parallel simulation.",
    )
    parser.add_argument(
        "--AR", type=int, default=1000, help="Aspect ratio used in each transient simulation job."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducible sample generation."
    )
    return parser.parse_args()


def make_dynamic_k_sampler(rng: np.random.Generator, settings: dict[str, float]) -> float:
    return float((settings["r"] / settings["s0"]) * 10 ** rng.uniform(-2, 2))


def main():
    args = parse_args()

    output_dir = Path(args.data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    activation_dict = DEFAULT_ACTIVATION.copy()

    sim = DoseBasedContinuumUnified(
        sticking_prob=DEFAULT_SETTINGS["s0"],
        sticking_prob_cvd=DEFAULT_SETTINGS["s0_CVD"],
        recombination_prob=DEFAULT_SETTINGS["r"],
        desorption_prob=DEFAULT_SETTINGS["d0"],
        dim_dose=DEFAULT_SETTINGS["k"],
        AR=args.AR,
    )

    print("Generating dynamic surrogate dataset...")
    dynamic_settings = generate_surrogate_settings(
        base_settings=DEFAULT_SETTINGS,
        activation_dict=activation_dict,
        num_datapoints=args.num_datapoints,
        ar=args.AR,
        inactive_r_k_sampler=lambda rng: float(1.0 / 8.0 * 10 ** rng.uniform(-1, 1)),
        active_r_k_sampler=make_dynamic_k_sampler,
        rng=rng,
    )

    start_time = perf_counter()
    dynamic_results = sim.run_transient_parallel(dynamic_settings, num_workers=args.num_workers)
    save_surrogate_results(
        output_dir, activation_name(activation_dict), dynamic_results, dynamic_settings, str_identifyer="dynamic" # type: ignore
    )
    print(f"Dynamic dataset completed in {perf_counter() - start_time:.2f} seconds.\n")

    print("Generating full surrogate dataset with extreme k ranges...")
    full_settings = generate_surrogate_settings(
        base_settings=DEFAULT_SETTINGS,
        activation_dict=activation_dict,
        num_datapoints=args.num_datapoints,
        ar=args.AR,
        inactive_r_k_sampler=lambda rng: sample_multirange(THERMAL_K_CONFIG, rng),
        active_r_k_sampler=lambda rng, _: sample_multirange(PLASMA_K_CONFIG, rng),
        rng=rng,
    )

    start_time = perf_counter()
    full_results = sim.run_transient_parallel(full_settings, num_workers=args.num_workers)
    save_surrogate_results(
        output_dir, activation_name(activation_dict), full_results, full_settings, str_identifyer="full" # type: ignore
    )   
    print(f"Full dataset completed in {perf_counter() - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()
