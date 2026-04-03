from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib

# Use a headless-safe backend so plotting works in tests and batch environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bipad.likelihoods import ProfileObservation, coerce_likelihood_term


def _finish_figure(fig, *, save_path=None, show_plot=True):
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_pairwise_posteriors(
    results: Mapping[str, object],
    *,
    truths: Mapping[str, float] | None = None,
    bins: int = 50,
    save_path=None,
    show_plot: bool = True,
):
    samples = np.asarray(results["samples"], dtype=float)
    param_names = list(results.get("parameter_names", [f"p{i}" for i in range(samples.shape[1])]))
    n_params = samples.shape[1]

    if n_params == 1:
        fig, ax = plt.subplots(figsize=(6, 4))
        values = np.log10(np.maximum(samples[:, 0], 1e-12))
        ax.hist(values, bins=bins, color="steelblue", edgecolor="black")
        ax.set_xlabel(f"log10({param_names[0]})")
        ax.set_ylabel("Count")
        if truths and param_names[0] in truths:
            ax.axvline(np.log10(truths[param_names[0]]), color="red", linestyle="--")
        return _finish_figure(fig, save_path=save_path, show_plot=show_plot)

    log_samples = np.log10(np.maximum(samples, 1e-12))
    fig, axes = plt.subplots(n_params, n_params, figsize=(4 * n_params, 4 * n_params))

    for i in range(n_params):
        for j in range(n_params):
            ax = axes[i, j]
            if i == j:
                ax.hist(log_samples[:, j], bins=bins, color="steelblue", edgecolor="black")
                if truths and param_names[j] in truths:
                    ax.axvline(np.log10(truths[param_names[j]]), color="red", linestyle="--")
            else:
                ax.scatter(log_samples[:, j], log_samples[:, i], s=3, alpha=0.2, color="steelblue")
                if truths and param_names[j] in truths and param_names[i] in truths:
                    ax.plot(
                        np.log10(truths[param_names[j]]),
                        np.log10(truths[param_names[i]]),
                        "o",
                        color="red",
                    )

            if i == n_params - 1:
                ax.set_xlabel(f"log10({param_names[j]})")
            if j == 0:
                ax.set_ylabel(f"log10({param_names[i]})")

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_profile_observations(
    observations: Sequence[object],
    *,
    truth_profiles: Sequence[Mapping[str, object]] | None = None,
    predicted_profiles: Sequence[Mapping[str, object]] | None = None,
    save_path=None,
    show_plot: bool = True,
):
    profile_terms = []
    for observation in observations:
        term = coerce_likelihood_term(observation)
        if isinstance(term, ProfileObservation):
            profile_terms.append(term)
    if not profile_terms:
        raise ValueError("No profile observations were provided.")

    fig, axes = plt.subplots(1, len(profile_terms), figsize=(6 * len(profile_terms), 4), squeeze=False)

    for idx, term in enumerate(profile_terms):
        ax = axes[0, idx]
        ax.scatter(term.xi_obs, term.theta_obs, label="Observed", alpha=0.7)

        if truth_profiles is not None and idx < len(truth_profiles):
            truth = truth_profiles[idx]
            ax.plot(truth["xi_obs"], truth["theta_true"], label="Physics truth", color="black")

        if predicted_profiles is not None and idx < len(predicted_profiles):
            pred = predicted_profiles[idx]
            ax.plot(pred["xi_obs"], pred["theta_pred"], label=pred.get("label", "Prediction"), color="tab:red")

        ax.set_xlabel("normalised depth")
        ax.set_ylabel("normalised thickness")
        ax.set_title(term.name or f"profile_{idx + 1}")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_prediction_comparison(
    model,
    *,
    observations: Sequence[object],
    params: Mapping[str, float],
    save_path=None,
    show_plot: bool = True,
):
    predicted_profiles = []
    truth_profiles = []

    for observation in observations:
        term = coerce_likelihood_term(observation)
        if not isinstance(term, ProfileObservation):
            continue

        active_params = dict(params)
        if term.transform is not None:
            active_params.update(term.transform({name: np.asarray([value]) for name, value in params.items()}))
            active_params = {name: float(np.asarray(value).ravel()[0]) for name, value in active_params.items()}

        _, theta_pred = model.evaluate(term.xi_obs, **{name: np.asarray([value]) for name, value in active_params.items()})
        predicted_profiles.append(
            {
                "xi_obs": term.xi_obs,
                "theta_pred": np.asarray(theta_pred, dtype=float).reshape(-1),
                "label": "Prediction",
            }
        )
        truth_profiles.append({"xi_obs": term.xi_obs, "theta_true": term.theta_obs})

    return plot_profile_observations(
        observations,
        truth_profiles=truth_profiles,
        predicted_profiles=predicted_profiles,
        save_path=save_path,
        show_plot=show_plot,
    )


def plot_truth_vs_estimate(
    rows: Sequence[Mapping[str, object]],
    *,
    parameter_names: Sequence[str],
    save_path=None,
    show_plot: bool = True,
):
    fig, axes = plt.subplots(1, len(parameter_names), figsize=(6 * len(parameter_names), 5), squeeze=False)

    for idx, name in enumerate(parameter_names):
        ax = axes[0, idx]
        x = np.asarray([row[f"{name}_true"] for row in rows], dtype=float)
        y = np.asarray([row[f"{name}_map"] for row in rows], dtype=float)
        ax.scatter(x, y, alpha=0.6)
        limits = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(limits, limits, "r--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"True {name}")
        ax.set_ylabel(f"Predicted {name}")
        ax.set_title(f"{name}: truth vs estimate")
        ax.grid(True, which="both", alpha=0.2)

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_chain_traces(
    results: Mapping[str, object],
    *,
    save_path=None,
    show_plot: bool = True,
):
    sampler = results.get("sampler")
    if sampler is None:
        raise ValueError("Results do not include a sampler object for trace plotting.")

    chain = np.asarray(sampler.get_chain(), dtype=float)
    param_names = list(results.get("parameter_names", [f"p{i}" for i in range(chain.shape[-1])]))
    n_params = chain.shape[-1]

    fig, axes = plt.subplots(n_params, 1, figsize=(10, 3 * n_params), squeeze=False, sharex=True)
    steps = np.arange(chain.shape[0])

    for index, name in enumerate(param_names):
        ax = axes[index, 0]
        ax.plot(steps, chain[:, :, index], alpha=0.2, linewidth=0.7)
        ax.set_ylabel(f"log10({name})")
        ax.grid(True, alpha=0.2)

    axes[-1, 0].set_xlabel("Step")
    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_bic_comparison(
    rows: Sequence[Mapping[str, object]],
    *,
    save_path=None,
    show_plot: bool = True,
):
    if not rows:
        raise ValueError("At least one comparison row is required.")

    labels = [str(row.get("label", row.get("name", f"model_{index + 1}"))) for index, row in enumerate(rows)]
    bic_values = np.asarray([float(row["bic"]) for row in rows], dtype=float)
    delta_values = [row.get("delta_bic") for row in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, bic_values, color=["steelblue", "indianred", "darkseagreen"][: len(labels)])
    ax.set_ylabel("BIC")
    ax.set_title("Model Comparison by BIC")
    ax.grid(True, axis="y", alpha=0.2)

    for bar, bic_value, delta in zip(bars, bic_values, delta_values):
        label = f"{bic_value:.2f}"
        if delta is not None:
            label = f"{label}\nΔ={float(delta):.2f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_profile_fit(
    xi_obs,
    theta_obs,
    *,
    predictions: Sequence[Mapping[str, object]] | None = None,
    title: str | None = None,
    save_path=None,
    show_plot: bool = True,
):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(xi_obs, theta_obs, label="Observed", color="black", s=18, alpha=0.8)

    for prediction in predictions or []:
        ax.plot(
            prediction["xi_obs"],
            prediction["theta_pred"],
            label=str(prediction.get("label", "Prediction")),
            linewidth=float(prediction.get("linewidth", 2.0)),
            linestyle=str(prediction.get("linestyle", "-")),
            color=prediction.get("color"),
        )

    ax.set_xlabel("normalised depth")
    ax.set_ylabel("normalised thickness")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)
