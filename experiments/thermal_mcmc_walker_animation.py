from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bipad.mcmc import run_mcmc
from bipad.mcmc_animation import (
    build_frame_indices,
    choose_walker_indices,
    create_thermal_walker_animation,
    evaluate_profiles_for_frames,
)
from bipad.physics import PhysicsModel
from bipad.presets import single_profile_observation, thermal_config
from bipad.registry import build_surrogate
from bipad.thermal_workflow import DEFAULT_THERMAL_BOUNDS, load_thermal_profile_csv
from bipad.tracking import NullTracker

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_walker_indices(raw_value: str | None) -> list[int] | None:
    if raw_value is None:
        return None
    tokens = [token.strip() for token in raw_value.split(",") if token.strip()]
    if not tokens:
        raise ValueError("walker-indices must contain at least one integer.")
    return [int(token) for token in tokens]


def _vectorized_profile(
    model, xi_obs: np.ndarray, params: dict[str, float]
) -> np.ndarray:
    _, theta_pred = model.evaluate(
        xi_obs,
        **{name: np.asarray([value], dtype=float) for name, value in params.items()},
    )
    return np.asarray(theta_pred, dtype=float).reshape(-1)


def _parameter_map(values: np.ndarray, names: list[str]) -> dict[str, float]:
    return {name: float(values[index]) for index, name in enumerate(names)}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run thermal (s0, k) MCMC and render a Matplotlib animation that "
            "shows walker motion in parameter space alongside the evolving fit."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "data" / "thermal" / "TMA_Haimi.csv",
        help=(
            "Path to a thermal CSV dataset with Distance and Normalized signal columns."
        ),
    )
    parser.add_argument(
        "--theta-sigma", type=float, default=0.03, help="Observation noise sigma."
    )
    parser.add_argument(
        "--ar", type=int, default=1000, help="Aspect ratio used in the physics model."
    )
    parser.add_argument(
        "--nwalkers", type=int, default=48, help="Number of emcee walkers."
    )
    parser.add_argument("--nsteps", type=int, default=100, help="Number of MCMC steps.")
    parser.add_argument(
        "--burn-frac", type=float, default=0.25, help="Burn-in fraction."
    )
    parser.add_argument(
        "--postprocess-batch-size",
        type=int,
        default=None,
        help="Optional batch size for post-run likelihood scoring.",
    )
    parser.add_argument(
        "--walker-indices",
        default=None,
        help=(
            "Comma-separated walker indices to animate. "
            "If omitted, the script auto-selects."
        ),
    )
    parser.add_argument(
        "--n-tracked-walkers",
        type=int,
        default=1,
        help="How many walkers to auto-select when --walker-indices is omitted.",
    )
    parser.add_argument(
        "--walker-selection",
        choices=("final", "max"),
        default="final",
        help="How auto-selected walkers are ranked.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=5,
        help="Keep every Nth MCMC step as an animation frame.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Optional upper bound on the total number of rendered frames.",
    )
    parser.add_argument(
        "--fps", type=int, default=12, help="Animation frames per second."
    )
    parser.add_argument("--dpi", type=int, default=150, help="Output DPI.")
    parser.add_argument(
        "--posterior-background-samples",
        type=int,
        default=4000,
        help="Maximum number of posterior samples to show as a background cloud.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output" / "thermal_mcmc_animation" / "thermal_walker.gif",
        help="Animation path (.gif or .mp4).",
    )
    parser.add_argument(
        "--seed", type=int, default=7, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--initial-s0", type=float, default=None, help="Optional initial s0 guess."
    )
    parser.add_argument(
        "--initial-k", type=float, default=None, help="Optional initial k guess."
    )
    parser.add_argument(
        "--spread-s0",
        type=float,
        default=None,
        help="Optional walker spread for s0 in log10 space.",
    )
    parser.add_argument(
        "--spread-k",
        type=float,
        default=None,
        help="Optional walker spread for k in log10 space.",
    )
    parser.add_argument(
        "--true-s0", type=float, default=None, help="Optional true s0 for reference."
    )
    parser.add_argument(
        "--true-k", type=float, default=None, help="Optional true k for reference."
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display the final animation figure interactively as well.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if (args.true_s0 is None) ^ (args.true_k is None):
        raise SystemExit("Provide both --true-s0 and --true-k, or omit both.")

    dataset = load_thermal_profile_csv(args.dataset.resolve())
    config = thermal_config(DEFAULT_THERMAL_BOUNDS)
    parameter_names = list(config["names"])

    initial_estimates = {
        name: value
        for name, value in {"s0": args.initial_s0, "k": args.initial_k}.items()
        if value is not None
    }
    initial_spreads = {
        name: value
        for name, value in {"s0": args.spread_s0, "k": args.spread_k}.items()
        if value is not None
    }

    surrogate = build_surrogate(config)
    observations = [
        single_profile_observation(
            dataset["xi_obs"],
            dataset["theta_obs"],
            args.theta_sigma,
        )
    ]

    results = run_mcmc(
        model=surrogate,
        config=config,
        observations=observations,
        nwalkers=args.nwalkers,
        nsteps=args.nsteps,
        burn_frac=args.burn_frac,
        initial_estimates=initial_estimates or None,
        initial_spreads=initial_spreads or None,
        random_state=np.random.default_rng(args.seed),
        postprocess_batch_size=args.postprocess_batch_size,
        tracker=NullTracker(),
    )

    chain_log = np.asarray(results["sampler"].get_chain(), dtype=float)
    log_prob = np.asarray(results["sampler"].get_log_prob(), dtype=float)

    requested_walkers = _parse_walker_indices(args.walker_indices)
    walker_indices = choose_walker_indices(
        log_prob,
        requested_walkers,
        count=args.n_tracked_walkers,
        strategy=args.walker_selection,
    )
    frame_indices = build_frame_indices(
        chain_log.shape[0],
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
    )

    profile_predictions = evaluate_profiles_for_frames(
        surrogate,
        xi_obs=dataset["xi_obs"],
        chain_log=chain_log,
        frame_indices=frame_indices,
        walker_indices=walker_indices,
        parameter_names=parameter_names,
        fixed_params=results["fixed_params"],
    )

    map_params = _parameter_map(
        np.asarray(results["map"], dtype=float), parameter_names
    )
    map_profile = _vectorized_profile(
        surrogate, np.asarray(dataset["xi_obs"], dtype=float), map_params
    )

    true_params = None
    true_profile = None
    if args.true_s0 is not None and args.true_k is not None:
        true_params = {"s0": args.true_s0, "k": args.true_k}
        physics_model = PhysicsModel(args.ar)
        _, true_profile = physics_model.evaluate(dataset["xi_obs"], **true_params)

    background = np.asarray(results["samples_log"], dtype=float)
    if args.posterior_background_samples is not None and background.shape[0] > 0:
        keep = min(args.posterior_background_samples, background.shape[0])
        selector = np.linspace(0, background.shape[0] - 1, keep, dtype=int)
        background = background[selector]

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    create_thermal_walker_animation(
        xi_obs=dataset["xi_obs"],
        theta_obs=dataset["theta_obs"],
        chain_log=chain_log,
        frame_indices=frame_indices,
        walker_indices=walker_indices,
        profile_predictions=profile_predictions,
        bounds=config["bounds"],
        parameter_names=parameter_names,
        save_path=output_path,
        fps=args.fps,
        dpi=args.dpi,
        posterior_density_samples_log=np.asarray(results["samples_log"], dtype=float),
        posterior_samples_log=background,
        reference_params=map_params,
        reference_profile=map_profile,
        reference_label="MAP",
        true_params=true_params,
        true_profile=true_profile,
        title=f"Thermal MCMC animation: {dataset['dataset_name']}",
        show_plot=args.show_plots,
    )

    summary = {
        "dataset_name": dataset["dataset_name"],
        "dataset_path": dataset["source_path"],
        "parameter_names": parameter_names,
        "walker_indices": walker_indices,
        "frame_indices": frame_indices.tolist(),
        "map_params": map_params,
        "max_loglike": float(results["max_loglike"]),
        "acceptance_fraction": float(results["acceptance_fraction"]),
        "nwalkers": args.nwalkers,
        "nsteps": args.nsteps,
        "burn_frac": args.burn_frac,
        "seed": args.seed,
        "animation_path": str(output_path),
    }
    if true_params is not None:
        summary["true_params"] = true_params

    summary_path = output_path.with_suffix(".json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    print(f"Animation saved to: {output_path}")
    print(f"Summary saved to: {summary_path}")
    print(f"Tracked walkers: {walker_indices}")
    print(f"MAP estimate: s0={map_params['s0']:.3e}, k={map_params['k']:.3e}")


if __name__ == "__main__":
    main()
