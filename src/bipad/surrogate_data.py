from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Union

import numpy as np

from bipad.utils import add_and_dump

__all__ = [
    "activation_name",
    "generate_surrogate_settings",
    "sample_multirange",
    "save_surrogate_results",
]


def activation_name(activation_dict: Mapping[str, bool]) -> str:
    """Build a stable name for the active parameter set."""
    active_keys = [name for name, active in activation_dict.items() if active]
    return "_".join(active_keys) if active_keys else "base"


def _log_uniform_sample(low: float, high: float, rng: np.random.Generator) -> float:
    if high <= low:
        raise ValueError("high must be > low.")
    return float(10 ** rng.uniform(low, high))


def sample_multirange(
    config: Sequence[dict[str, float]],
    rng: Union[np.random.Generator, None] = None,
) -> float:
    """Sample a value from mixed log-uniform buckets."""
    rng = rng or np.random.default_rng()
    weights = np.array([entry["weight"] for entry in config], dtype=float)
    weights /= weights.sum()
    bucket = rng.choice(len(config), p=weights)
    low, high = config[bucket]["range"]
    return _log_uniform_sample(low, high, rng)


def generate_surrogate_settings(
    base_settings: Mapping[str, float],
    activation_dict: Mapping[str, bool],
    num_datapoints: int,
    *,
    ar: int = 1000,
    inactive_r_k_sampler: Union[Callable[[np.random.Generator], float], None] = None,
    active_r_k_sampler: Union[
        Callable[[np.random.Generator, dict[str, float]], float], None
    ] = None,
    rng: Union[np.random.Generator, None] = None,
) -> list[dict[str, float]]:
    """Generate a list of surrogate training settings dictionaries."""
    rng = rng or np.random.default_rng()

    if inactive_r_k_sampler is None:
        inactive_r_k_sampler = lambda random_state: float(
            1.0 / 8.0 * _log_uniform_sample(-1, 1, random_state)
        )

    if active_r_k_sampler is None:

        def default_active_r_k_sampler(
            random_state: np.random.Generator, settings: dict[str, float]
        ) -> float:
            return float(
                (settings["r"] / settings["s0"]) * _log_uniform_sample(-2, 2, random_state)
            )

        active_r_k_sampler = default_active_r_k_sampler

    settings_list: list[dict[str, float]] = []
    for _ in range(num_datapoints):
        settings_copy = dict(base_settings)
        settings_copy["s0"] = _log_uniform_sample(-6, -1, rng)

        if not activation_dict.get("r", False):
            settings_copy["r"] = 0.0
            settings_copy["k"] = inactive_r_k_sampler(rng)
        else:
            settings_copy["r"] = _log_uniform_sample(-6, -1, rng)
            settings_copy["k"] = active_r_k_sampler(rng, settings_copy)

        settings_copy["d0"] = (
            0.0
            if not activation_dict.get("d0", False)
            else _log_uniform_sample(-8, min(-5, settings_copy["s0"]), rng)
        )
        settings_copy["s0_CVD"] = (
            0.0
            if not activation_dict.get("s0_CVD", False)
            else _log_uniform_sample(-8, min(-6, -1 + settings_copy["s0"]), rng)
        )
        settings_copy["AR"] = ar
        settings_list.append(settings_copy)

    return settings_list


def save_surrogate_results(
    output_dir: Path | str,
    name: str,
    results: list[object],
    settings_list: list[dict[str, float]],
    str_identifyer: str = "dynamic",
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / f"{str_identifyer}_results_{name}.pkl"
    settings_path = output_dir / f"{str_identifyer}_settings_{name}.pkl"

    add_and_dump(results_path, results)
    add_and_dump(settings_path, settings_list)

    return results_path, settings_path
