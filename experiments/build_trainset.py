import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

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

# Should be set to False
DEFAULT_ACTIVATION = {"r": False, "d0": False, "s0_CVD": False}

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
        description=(
            "Generate surrogate training datasets for dose-based continuum simulations."
        )
    )

    parser.add_argument(
        "--activation",
        nargs="+",
        choices=[*list(DEFAULT_ACTIVATION.keys()), ""],
        default=list(""),
        help=(
            "List of activated parameters to include in the dataset. "
            "Choose from 'r', 'd0', and 's0_CVD'. By default, all are activated."
        ),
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
        "--AR",
        type=int,
        default=1000,
        help="Aspect ratio used in each transient simulation job.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible sample generation.",
    )
    return parser.parse_args()


def make_dynamic_k_sampler(
    rng: np.random.Generator, settings: dict[str, float]
) -> float:
    return float((settings["r"] / settings["s0"]) * 10 ** rng.uniform(-1, 1))


def make_dynamic_k_cvd_sampler(
    rng: np.random.Generator, settings: dict[str, float]
) -> float:
    return 8 * 1e-7 / settings["s0_CVD"] * 10 ** rng.uniform(1e-1, 1e0)


def reject_all_extreme_samples(results):
    # Create a new list containing only samples where max theta <= 10
    filtered_results = [res for res in results if max(res[1]["theta"]) <= 10]

    # Optional: If you still need to print what was removed
    removed_count = len(results) - len(filtered_results)
    if removed_count > 0:
        print(f"Removed {removed_count} samples with extreme theta values.")

    return filtered_results


def main():
    args = parse_args()

    # if param named in arguments, set to True in activation dict
    activation_dict = DEFAULT_ACTIVATION.copy()
    for param in args.activation:
        activation_dict[param] = True

    output_dir = Path(args.data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    sim = DoseBasedContinuumUnified(
        sticking_prob=DEFAULT_SETTINGS["s0"],
        sticking_prob_cvd=DEFAULT_SETTINGS["s0_CVD"],
        recombination_prob=DEFAULT_SETTINGS["r"],
        desorption_prob=DEFAULT_SETTINGS["d0"],
        dim_dose=DEFAULT_SETTINGS["k"],
        AR=args.AR,
    )

    # custom samplers for the dynamic dataset to make sure values
    # remain in a decent regime
    if activation_dict["s0_CVD"] and activation_dict["r"]:
        sampler = make_dynamic_k_cvd_sampler
    else:
        sampler = make_dynamic_k_sampler

    print(activation_dict)
    print("Generating dynamic surrogate dataset...")
    dynamic_settings = generate_surrogate_settings(
        base_settings=DEFAULT_SETTINGS,
        activation_dict=activation_dict,
        num_datapoints=args.num_datapoints,
        ar=args.AR,
        inactive_r_k_sampler=lambda rng: float(1.0 / 8.0 * 10 ** rng.uniform(-1, 1)),
        active_r_k_sampler=sampler,
        rng=rng,
    )

    start_time = perf_counter()
    dynamic_results = sim.run_transient_parallel(
        dynamic_settings, num_workers=args.num_workers
    )
    dynamic_results = reject_all_extreme_samples(dynamic_results)
    save_surrogate_results(
        output_dir,
        activation_name(activation_dict),
        dynamic_results,
        str_identifyer="dynamic",  # type: ignore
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
    full_results = sim.run_transient_parallel(
        full_settings, num_workers=args.num_workers
    )
    full_results = reject_all_extreme_samples(full_results)
    save_surrogate_results(
        output_dir,
        activation_name(activation_dict),
        full_results,
        str_identifyer="full",  # type: ignore
    )
    print(f"Full dataset completed in {perf_counter() - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()
