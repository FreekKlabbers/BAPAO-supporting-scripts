"""Utilities for visualizing MCMC walker motion in parameter space.

This module focuses on 2D walker animations for the thermal ``(s0, k)``
case, while keeping the prediction pipeline vectorized so multiple tracked
walkers can be rendered without changing the overall workflow.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

# Use a headless-safe backend so animation rendering works in batch mode.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from scipy.stats import gaussian_kde


def choose_walker_indices(
    log_prob: np.ndarray,
    walker_indices: Sequence[int] | None = None,
    *,
    count: int = 1,
    strategy: str = "final",
) -> list[int]:
    """Pick walker indices for animation.

    Parameters
    ----------
    log_prob : np.ndarray
        Log-posterior array with shape ``(nsteps, nwalkers)``.
    walker_indices : Sequence[int], optional
        Explicit walker indices to use. If provided, they are validated and
        returned unchanged apart from duplicate removal.
    count : int, optional
        Number of walkers to auto-select when ``walker_indices`` is not
        supplied. Default 1.
    strategy : {"final", "max"}, optional
        Selection rule for auto-picking walkers. ``"final"`` ranks walkers by
        the last step; ``"max"`` ranks by the best step achieved anywhere in
        the chain.

    Returns
    -------
    list[int]
        Valid walker indices in priority order.
    """
    log_prob = np.asarray(log_prob, dtype=float)
    if log_prob.ndim != 2:
        raise ValueError(
            f"log_prob must have shape (nsteps, nwalkers), got {log_prob.shape}."
        )

    nwalkers = int(log_prob.shape[1])
    if walker_indices is not None:
        deduped: list[int] = []
        seen = set()
        for raw_index in walker_indices:
            index = int(raw_index)
            if index < 0 or index >= nwalkers:
                raise ValueError(
                    f"Walker index {index} is out of range for {nwalkers} walkers."
                )
            if index not in seen:
                deduped.append(index)
                seen.add(index)
        if not deduped:
            raise ValueError("walker_indices cannot be empty.")
        return deduped

    if count <= 0:
        raise ValueError("count must be positive.")
    if strategy not in {"final", "max"}:
        raise ValueError("strategy must be either 'final' or 'max'.")

    score = log_prob[-1] if strategy == "final" else np.max(log_prob, axis=0)

    finite_mask = np.isfinite(score)
    if not np.any(finite_mask):
        return list(range(min(count, nwalkers)))

    ranked = np.argsort(np.where(finite_mask, score, -np.inf))[::-1]
    selected = [int(index) for index in ranked if np.isfinite(score[index])]
    if len(selected) < min(count, nwalkers):
        remainder = [int(index) for index in ranked if not np.isfinite(score[index])]
        selected.extend(remainder)
    return selected[: min(count, nwalkers)]


def build_frame_indices(
    nsteps: int,
    *,
    frame_stride: int = 1,
    max_frames: int | None = None,
) -> np.ndarray:
    """Construct step indices to animate.

    The last MCMC step is always included, even when the stride would skip it.
    If ``max_frames`` is supplied, the frame list is downsampled while keeping
    the first and last frames.
    """
    if nsteps <= 0:
        raise ValueError("nsteps must be positive.")
    if frame_stride <= 0:
        raise ValueError("frame_stride must be positive.")

    frame_indices = np.arange(0, nsteps, frame_stride, dtype=int)
    if frame_indices[-1] != nsteps - 1:
        frame_indices = np.append(frame_indices, nsteps - 1)

    if max_frames is None or frame_indices.size <= max_frames:
        return frame_indices
    if max_frames <= 1:
        return np.array([nsteps - 1], dtype=int)

    selector = np.linspace(0, frame_indices.size - 1, max_frames, dtype=int)
    reduced = np.unique(frame_indices[selector])
    if reduced[0] != 0:
        reduced = np.insert(reduced, 0, 0)
    if reduced[-1] != nsteps - 1:
        reduced = np.append(reduced, nsteps - 1)
    return reduced


def evaluate_profiles_for_frames(
    model,
    *,
    xi_obs,
    chain_log: np.ndarray,
    frame_indices: Sequence[int],
    walker_indices: Sequence[int],
    parameter_names: Sequence[str],
    fixed_params: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Evaluate profile predictions for selected walkers across animation frames.

    Parameters
    ----------
    model : object
        Model with ``evaluate(xi, **params)`` method.
    xi_obs : array-like
        Observation locations for profile evaluation.
    chain_log : np.ndarray
        MCMC chain in log10 space with shape ``(nsteps, nwalkers, ndim)``.
    frame_indices : Sequence[int]
        Step indices to render.
    walker_indices : Sequence[int]
        Walkers to visualize.
    parameter_names : Sequence[str]
        Active parameter names matching the chain's last axis.
    fixed_params : Mapping[str, float], optional
        Fixed parameters to inject into each evaluation batch.

    Returns
    -------
    np.ndarray
        Array with shape ``(nframes, ntracked_walkers, n_points)``.
    """
    xi_obs = np.asarray(xi_obs, dtype=float)
    chain_log = np.asarray(chain_log, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    walker_indices = np.asarray(walker_indices, dtype=int)
    parameter_names = list(parameter_names)
    fixed_params = dict(fixed_params or {})

    if chain_log.ndim != 3:
        raise ValueError(
            "chain_log must have shape (nsteps, nwalkers, ndim), "
            f"got {chain_log.shape}."
        )
    if chain_log.shape[2] != len(parameter_names):
        raise ValueError(
            "parameter_names must match the chain dimension: "
            f"{len(parameter_names)} names for ndim={chain_log.shape[2]}."
        )
    if frame_indices.size == 0:
        raise ValueError("frame_indices cannot be empty.")
    if walker_indices.size == 0:
        raise ValueError("walker_indices cannot be empty.")

    ntracked = int(walker_indices.size)
    predictions = np.empty((frame_indices.size, ntracked, xi_obs.size), dtype=float)

    for frame_pos, step in enumerate(frame_indices):
        theta_log = chain_log[step, walker_indices, :]
        params = {
            name: 10 ** theta_log[:, index]
            for index, name in enumerate(parameter_names)
        }

        for name, value in fixed_params.items():
            values = np.atleast_1d(np.asarray(value, dtype=float))
            if values.size == 1 and ntracked > 1:
                values = np.repeat(values, ntracked)
            elif values.size != ntracked:
                raise ValueError(
                    f"Fixed parameter '{name}' has length {values.size}, "
                    f"expected 1 or {ntracked}."
                )
            params[name] = values

        _, theta_pred = model.evaluate(xi_obs, **params)
        theta_pred = np.asarray(theta_pred, dtype=float)
        if theta_pred.ndim == 1:
            theta_pred = theta_pred.reshape(1, -1)

        expected_shape = (ntracked, xi_obs.size)
        if theta_pred.shape != expected_shape:
            raise ValueError(
                f"Model returned predictions with shape {theta_pred.shape}, "
                f"expected {expected_shape}."
            )
        predictions[frame_pos] = theta_pred

    return predictions


def save_animation(
    anim: animation.FuncAnimation,
    save_path,
    *,
    fps: int = 12,
    dpi: int = 150,
):
    """Save a Matplotlib animation as GIF or MP4."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == ".gif":
        writer = animation.PillowWriter(fps=fps)
    elif suffix == ".mp4":
        writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
    else:
        raise ValueError("save_path must end with .gif or .mp4.")

    anim.save(output_path, writer=writer, dpi=dpi)


def _posterior_density_grid(
    posterior_samples_log: np.ndarray,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    grid_size: int = 120,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate a 2D posterior density grid in log-parameter space."""
    posterior_samples_log = np.asarray(posterior_samples_log, dtype=float)
    if posterior_samples_log.ndim != 2 or posterior_samples_log.shape[1] != 2:
        raise ValueError("posterior_samples_log must have shape (n_samples, 2).")

    xgrid = np.linspace(xlim[0], xlim[1], grid_size)
    ygrid = np.linspace(ylim[0], ylim[1], grid_size)
    X, Y = np.meshgrid(xgrid, ygrid)

    try:
        kde = gaussian_kde(posterior_samples_log.T)
        Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    except Exception:
        hist, xedges, yedges = np.histogram2d(
            posterior_samples_log[:, 0],
            posterior_samples_log[:, 1],
            bins=grid_size,
            range=[[xlim[0], xlim[1]], [ylim[0], ylim[1]]],
            density=True,
        )
        X, Y = np.meshgrid(
            0.5 * (xedges[:-1] + xedges[1:]),
            0.5 * (yedges[:-1] + yedges[1:]),
        )
        Z = hist.T

    return X, Y, Z


def create_thermal_walker_animation(
    *,
    xi_obs,
    theta_obs,
    chain_log: np.ndarray,
    frame_indices: Sequence[int],
    walker_indices: Sequence[int],
    profile_predictions: np.ndarray,
    bounds: Mapping[str, tuple[float, float]],
    parameter_names: Sequence[str],
    save_path=None,
    fps: int = 12,
    dpi: int = 150,
    posterior_density_samples_log: np.ndarray | None = None,
    posterior_samples_log: np.ndarray | None = None,
    reference_params: Mapping[str, float] | None = None,
    reference_profile: np.ndarray | None = None,
    reference_label: str = "MAP",
    true_params: Mapping[str, float] | None = None,
    true_profile: np.ndarray | None = None,
    title: str | None = None,
    show_plot: bool = False,
):
    """Create a side-by-side thermal MCMC walker animation."""

    if len(frame_indices) == 0:
        raise ValueError("frame_indices is empty — cannot create animation.")

    xi_obs = np.asarray(xi_obs, dtype=float)
    theta_obs = np.asarray(theta_obs, dtype=float)
    chain_log = np.asarray(chain_log, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    walker_indices = np.asarray(walker_indices, dtype=int)
    profile_predictions = np.asarray(profile_predictions, dtype=float)
    parameter_names = list(parameter_names)

    if len(parameter_names) != 2:
        raise ValueError(
            "create_thermal_walker_animation currently supports exactly two parameters."
        )
    if profile_predictions.shape[:2] != (frame_indices.size, walker_indices.size):
        raise ValueError(
            "profile_predictions must have shape (nframes, ntracked_walkers, n_points)."
        )

    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(walker_indices)))
    fig, (ax_profile, ax_param) = plt.subplots(
        1, 2, figsize=(13, 5.5), layout="constrained"
    )

    ax_profile.scatter(
        xi_obs, theta_obs, color="black", s=18, alpha=0.85, label="Observed"
    )
    if reference_profile is not None:
        ax_profile.plot(
            xi_obs,
            np.asarray(reference_profile, dtype=float),
            color="tab:green",
            linestyle="--",
            linewidth=2.0,
            label=reference_label,
        )
    if true_profile is not None:
        ax_profile.plot(
            xi_obs,
            np.asarray(true_profile, dtype=float),
            color="tab:red",
            linestyle=":",
            linewidth=2.0,
            label="True profile",
        )

    profile_lines = []
    path_lines = []
    current_points = []
    walker_labels = [f"walker {index}" for index in walker_indices]

    for color, _label in zip(colors, walker_labels):
        (profile_line,) = ax_profile.plot([], [], color=color, linewidth=2.1)
        (path_line,) = ax_param.plot([], [], color=color, linewidth=1.6, alpha=0.9)
        (current_point,) = ax_param.plot([], [], "o", color=color, markersize=7)
        profile_lines.append(profile_line)
        path_lines.append(path_line)
        current_points.append(current_point)

    if posterior_samples_log is not None and np.size(posterior_samples_log) > 0:
        posterior_samples_log = np.asarray(posterior_samples_log, dtype=float)
        if posterior_samples_log.ndim != 2 or posterior_samples_log.shape[1] != 2:
            raise ValueError("posterior_samples_log must have shape (n_samples, 2).")
        ax_param.scatter(
            posterior_samples_log[:, 0],
            posterior_samples_log[:, 1],
            s=5,
            alpha=0.06,
            color="0.45",
            label="Posterior cloud",
        )

    if reference_params is not None:
        ax_param.plot(
            np.log10(reference_params[parameter_names[0]]),
            np.log10(reference_params[parameter_names[1]]),
            marker="*",
            color="tab:green",
            markersize=14,
            linestyle="None",
            label=reference_label,
        )
    if true_params is not None:
        ax_param.plot(
            np.log10(true_params[parameter_names[0]]),
            np.log10(true_params[parameter_names[1]]),
            marker="X",
            color="tab:red",
            markersize=10,
            linestyle="None",
            label="True params",
        )

    profile_text = ax_profile.text(
        0.02,
        -0.02,
        "",
        transform=ax_profile.transAxes,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"},
    )
    step_text = ax_param.text(
        0.02,
        0.98,
        "",
        transform=ax_param.transAxes,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"},
    )

    x_name, y_name = parameter_names
    x_bounds = np.log10(bounds[x_name])
    y_bounds = np.log10(bounds[y_name])
    x_pad = 0.05 * (x_bounds[1] - x_bounds[0])
    y_pad = 0.05 * (y_bounds[1] - y_bounds[0])
    xlim = (x_bounds[0] - x_pad, x_bounds[1] + x_pad)
    ylim = (y_bounds[0] - y_pad, y_bounds[1] + y_pad)

    if (
        posterior_density_samples_log is not None
        and np.size(posterior_density_samples_log) > 0
    ):
        posterior_density_samples_log = np.asarray(
            posterior_density_samples_log, dtype=float
        )
        if (
            posterior_density_samples_log.ndim != 2
            or posterior_density_samples_log.shape[1] != 2
        ):
            raise ValueError(
                "posterior_density_samples_log must have shape (n_samples, 2)."
            )
        X, Y, Z = _posterior_density_grid(
            posterior_density_samples_log,
            xlim=xlim,
            ylim=ylim,
        )
        positive = Z[np.isfinite(Z) & (Z > 0)]
        if positive.size > 0:
            density_levels = np.linspace(
                float(np.min(positive)), float(np.max(positive)), 16
            )
            density_levels = np.unique(density_levels)
            if density_levels.size >= 2:
                ax_param.contourf(
                    X, Y, Z, levels=density_levels, cmap="Blues", alpha=0.85
                )
                contour_levels = (
                    density_levels[-4:] if density_levels.size >= 4 else density_levels
                )
                ax_param.contour(
                    X,
                    Y,
                    Z,
                    levels=contour_levels,
                    colors="navy",
                    linewidths=1.0,
                    alpha=0.75,
                )

    ax_profile.set_xlim(float(np.min(xi_obs)), float(np.max(xi_obs)))
    y_all = [float(np.min(theta_obs)), float(np.max(theta_obs))]
    if reference_profile is not None:
        y_all.extend(
            [float(np.min(reference_profile)), float(np.max(reference_profile))]
        )
    if true_profile is not None:
        y_all.extend([float(np.min(true_profile)), float(np.max(true_profile))])
    y_all.extend(
        [float(np.min(profile_predictions)), float(np.max(profile_predictions))]
    )
    y_min = min(y_all)
    y_max = max(y_all)
    y_pad_profile = 0.08 * max(y_max - y_min, 1e-3)
    ax_profile.set_ylim(y_min - y_pad_profile, y_max + y_pad_profile)
    ax_profile.set_xlabel("normalised depth")
    ax_profile.set_ylabel("normalised thickness")
    ax_profile.set_title("Profile Fit During MCMC")
    ax_profile.grid(True, alpha=0.25)
    ax_profile.legend(loc="best")

    ax_param.set_xlim(*xlim)
    ax_param.set_ylim(*ylim)
    ax_param.set_xlabel(f"log10({x_name})")
    ax_param.set_ylabel(f"log10({y_name})")
    ax_param.set_title("Walker Motion in Parameter Space")
    ax_param.grid(True, alpha=0.25)
    ax_param.legend(loc="best")

    if title:
        fig.suptitle(title)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()

    def update(frame_pos: int):
        step = int(frame_indices[frame_pos])
        profile_lines_artists = []
        path_artists = []
        profile_status = [f"step {step + 1}/{chain_log.shape[0]}"]

        for walker_slot, walker_index in enumerate(walker_indices):
            current_profile = profile_predictions[frame_pos, walker_slot]
            profile_lines[walker_slot].set_data(xi_obs, current_profile)
            profile_lines_artists.append(profile_lines[walker_slot])

            trail = chain_log[: step + 1, walker_index, :]
            path_lines[walker_slot].set_data(trail[:, 0], trail[:, 1])
            current_points[walker_slot].set_data([trail[-1, 0]], [trail[-1, 1]])
            path_artists.extend([path_lines[walker_slot], current_points[walker_slot]])

            s0_value = 10 ** chain_log[step, walker_index, 0]
            k_value = 10 ** chain_log[step, walker_index, 1]
            profile_status.append(
                f"walker {walker_index}: s0={s0_value:.2e}, k={k_value:.2e}"
            )

        # profile_text.set_text("\n".join(profile_status))
        step_text.set_text(f"frame {frame_pos + 1}/{frame_indices.size}")
        return [*profile_lines_artists, *path_artists, profile_text, step_text]

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=frame_indices.size,
        interval=max(1, int(1000 / max(fps, 1))),
        blit=False,
        repeat=False,
    )

    if save_path is not None:
        save_animation(anim, save_path, fps=fps, dpi=dpi)

    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return anim
