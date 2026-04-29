from __future__ import annotations

import math
import pickle
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from bipad.architectures import build_parameterized_dnn
from bipad.parameters import canonicalize_param_names, model_columns_for
from bipad.registry import build_surrogate
from bipad.tracking import MLflowTracker, NullTracker

# Standard result entry format: dict with keys dose, xi, theta, n
# All results must be stored as lists of dicts, never tuples or mixed formats

MODEL_FILENAME_MAP: dict[tuple[str, ...], str] = {
    ("s0", "k"): "model_final_lbfgs_dnn_thermal.weights.h5",
    ("s0", "k", "d0"): "model_final_lbfgs_dnn_desorp.weights.h5",
    ("s0", "k", "r"): "model_final_lbfgs_dnn_plasma.weights.h5",
    ("s0", "k", "r", "d0"): "model_final_lbfgs_dnn_desorp_recomb.weights.h5",
    ("s0", "k", "s_CVD"): "model_final_lbfgs_dnn_thermal_cvd.weights.h5",
    ("s0", "k", "d0", "s_CVD"): "model_final_lbfgs_dnn_desorp_cvd.weights.h5",
    ("s0", "k", "r", "s_CVD"): "model_final_lbfgs_dnn_plasma_cvd.weights.h5",
    ("s0", "k", "r", "d0", "s_CVD"): "model_final_lbfgs_dnn_desorp_recomb_cvd.weights.h5",
}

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


DEFAULT_PROMOTION_DIR = Path(__file__).resolve().parent / "models"
DATASET_RESULTS_SUFFIX = "_results_"
DATASET_SETTINGS_SUFFIX = "_settings_"

# for default data directory and to resolve dataset paths
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


@dataclass
class TrainingResult:
    run_name: str
    active_param_names: tuple[str, ...]
    checkpoint_path: Path
    promoted_path: Path | None
    best_loss: float
    history: list[dict[str, float]]


@dataclass
class DatasetPair:
    name: str
    results_path: Path
    settings_path: Path
    active_param_names: tuple[str, ...]
    model_columns: tuple[str, ...]


@dataclass
class CurriculumGroup:
    name: str  # e.g. "base"
    full_settings: Path
    full_results: Path
    dynamic_settings: Path
    dynamic_results: Path
    active_param_names: tuple[str, ...]
    model_columns: tuple[str, ...]


class SurrogatePickleDataset:
    """Load surrogate training data stored as pickle result/settings pairs."""

    def __init__(
        self,
        settings_path: Path | str,
        results_path: Path | str,
        model_columns: Sequence[str],
        seed: int | None = None,
        indices: Sequence[int] | None = None,
    ):
        self.settings_path = Path(settings_path)
        self.results_path = Path(results_path)
        self.settings = self._load_pickle(self.settings_path)
        self.results = self._load_pickle(self.results_path)
        if len(self.settings) != len(self.results):
            raise ValueError(
                f"Settings file has {len(self.settings)} entries but results file has {len(self.results)}."
            )

        self.model_columns = tuple(model_columns)
        self.active_param_names = canonicalize_param_names(self.model_columns)
        total_indices = np.arange(len(self.settings), dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64) if indices is not None else total_indices
        self.num = len(self.indices)
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _load_pickle(path: Path) -> list[Any]:
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        if not isinstance(data, list):
            raise ValueError(f"Pickle file must contain a list, got {type(data).__name__}")
        return data

    def _settings_key(self, column_name: str) -> str:
        return DATASET_PARAMETER_MAP.get(column_name, column_name)

    @classmethod
    def split(
        cls,
        settings_path: Path | str,
        results_path: Path | str,
        model_columns: Sequence[str],
        *,
        train_fraction: float = 0.8,
        validation_fraction: float = 0.1,
        test_fraction: float = 0.1,
        seed: int | None = None,
    ) -> tuple[SurrogatePickleDataset, SurrogatePickleDataset, SurrogatePickleDataset]:
        """
        Split the dataset into train, validation, and test sets.

        Returns three SurrogatePickleDataset instances with the specified splits.
        The splits are determined by shuffling the dataset indices with the given seed and then
        partitioning according to the specified fractions.
        """

        total = cls(settings_path, results_path, model_columns, seed=seed)
        if train_fraction < 0 or validation_fraction < 0 or test_fraction < 0:
            raise ValueError("Split fractions must be non-negative.")
        total_ratio = train_fraction + validation_fraction + test_fraction
        if not math.isclose(total_ratio, 1.0, rel_tol=1e-9):
            raise ValueError("train/validation/test fractions must sum to 1.0")

        if total.num == 0:
            raise ValueError("Cannot split an empty dataset.")

        indices = np.arange(total.num, dtype=np.int64)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

        n_train = int(round(train_fraction * total.num))
        n_val = int(round(validation_fraction * total.num))
        n_test = total.num - n_train - n_val

        if n_train == 0:
            raise ValueError("Train split must contain at least one sample.")
        if validation_fraction > 0 and n_val == 0:
            raise ValueError(
                "Validation split must contain at least one sample when validation_fraction > 0."
            )
        if test_fraction > 0 and n_test == 0:
            raise ValueError("Test split must contain at least one sample when test_fraction > 0.")

        train_indices = indices[:n_train]
        val_indices = indices[n_train : n_train + n_val]
        test_indices = indices[n_train + n_val :]

        return (
            cls(settings_path, results_path, model_columns, seed=seed, indices=train_indices),
            cls(settings_path, results_path, model_columns, seed=seed, indices=val_indices),
            cls(settings_path, results_path, model_columns, seed=seed, indices=test_indices),
        )

    def sample_data_batch(self, batch_size: int) -> list[tf.Tensor]:
        """
        Randomlly sample the data to create a batch of the given size.
        Returns a list of tensors corresponding to the model columns.
        """
        xi_batch = []
        k_log_batch = []
        param_batches = {name: [] for name in self.model_columns if name != "k"}
        theta_batch = []

        for _ in range(batch_size):
            idx = int(self._rng.choice(self.indices))
            setting = self.settings[idx]
            result = self.results[idx]

            dose = result[0]["k"]
            xis = result[1]["xi"]
            theta = result[1]["theta"]

            s_idx = int(self._rng.integers(len(xis)))

            xi_batch.append([float(xis[s_idx])])
            k_log_batch.append([math.log10(max(dose, 1e-7))])
            theta_batch.append([float(theta[s_idx])])

            for name in param_batches:
                param_name = self._settings_key(name)
                param_batches[name].append([float(setting.get(param_name, 0.0))])

        batch_tensors = [
            tf.constant(xi_batch, tf.float32),
            tf.constant(k_log_batch, tf.float32),
        ]

        for name in self.model_columns:
            if name == "k":
                continue
            batch_tensors.append(tf.constant(param_batches[name], tf.float32))

        batch_tensors.extend([tf.constant(theta_batch, tf.float32)])
        return batch_tensors


def build_model_for_columns(model_columns: Sequence[str], width: int = 128, depth: int = 5):
    return build_parameterized_dnn(model_columns=model_columns, width=width, depth=depth)


def _make_tracker(
    experiment_name: str | None,
    run_name: str | None,
    tags: dict[str, str] | None,
    skip_mlflow: bool,
    nested: bool = False,
):
    if skip_mlflow:
        return NullTracker()
    return MLflowTracker(
        experiment_name=experiment_name, run_name=run_name, tags=tags, nested=nested
    )


def _build_input_batch(data_batch: list[tf.Tensor]) -> tf.Tensor:
    inputs = [data_batch[0], data_batch[1]]
    if len(data_batch) > 4:
        inputs.extend(data_batch[2:-2])
    return tf.concat(inputs, axis=1)


def get_data_loss(model, batch, training=True, weight_decay=0.0):
    xi, k_log, *rest = batch
    *params, theta = rest

    # build inputs (exclude theta!)
    inputs = tf.concat([xi, k_log, *params], axis=1)
    targets = theta

    preds = model(inputs, training=training)

    #Cast both to float32 for high-precision loss calculation
    preds = tf.cast(preds, tf.float32)
    targets = tf.cast(targets, tf.float32)

    loss = tf.reduce_mean(tf.square(preds - targets))

    if weight_decay > 0:
        reg_loss = tf.add_n([tf.nn.l2_loss(v) for v in model.trainable_variables])
        loss += tf.cast(weight_decay, tf.float32) * tf.cast(reg_loss, tf.float32)

    return loss


def _run_lbfgs_refinement(
    model: keras.Model,
    data_batch: list[tf.Tensor],
    max_iterations: int = 2000,
    num_correction_pairs: int = 50,
):
    try:
        import tensorflow_probability as tfp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "TensorFlow Probability is required for L-BFGS refinement. "
            "Install it with the tracking extras or run without --no-lbfgs."
        ) from exc

    trainable_vars = model.trainable_variables
    size_splits = [tf.size(v) for v in trainable_vars]

    def set_weights(flat_weights: tf.Tensor):
        split_weights = tf.split(flat_weights, size_splits)
        for var, flat in zip(trainable_vars, split_weights):
            var.assign(tf.reshape(flat, var.shape))

    @tf.function
    def value_and_gradients(flat_weights: tf.Tensor):
        set_weights(flat_weights)
        with tf.GradientTape() as tape:
            loss = get_data_loss(model, data_batch)
        grads = tape.gradient(loss, trainable_vars)
        grads = [g if g is not None else tf.zeros_like(v) for g, v in zip(grads, trainable_vars)]
        flat_grads = tf.concat([tf.reshape(tf.convert_to_tensor(g), [-1]) for g in grads], axis=0)
        return loss, flat_grads

    initial_weights = tf.concat([tf.reshape(v, [-1]) for v in trainable_vars], axis=0)
    results = tfp.optimizer.lbfgs_minimize(
        value_and_gradients,
        initial_position=initial_weights,
        max_iterations=max_iterations,
        num_correction_pairs=num_correction_pairs,
        tolerance=1e-9,
    )
    set_weights(results.position)
    return float(results.objective_value)


def evaluate_dataset(
    model: keras.Model,
    dataset: SurrogatePickleDataset,
    batch_size: int,
    steps: int,
) -> float:
    if steps <= 0:
        raise ValueError("Evaluation steps must be positive.")
    total = 0.0
    for _ in range(steps):
        batch = dataset.sample_data_batch(batch_size)
        total += float(get_data_loss(model, batch, training=False).numpy())
    return total / float(steps)


def train_surrogate(
    full_settings_path: Path | str,
    full_results_path: Path | str,
    dynamic_settings_path: Path | str,
    dynamic_results_path: Path | str,
    model_columns: Sequence[str],
    *,
    batch_size: int = 1024,
    epochs: int = 10_000,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    log_interval: int = 100,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    early_stopping_patience: int = 500,
    validation_steps: int = 10,
    test_steps: int = 20,
    checkpoint_dir: Path | str | None = None,
    checkpoint_prefix: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
    tags: dict[str, str] | None = None,
    skip_mlflow: bool = False,
    promote: bool = True,
    promotion_dir: Path | str | None = None,
    do_lbfgs: bool = False,
    lbfgs_batch_size: int = 4096,
    lbfgs_iterations: int = 2000,
    seed: int | None = None,
    nested: bool = False,
) -> TrainingResult:

    train_fraction = 1.0 - validation_fraction - test_fraction
    full_train, _, _ = SurrogatePickleDataset.split(
        full_settings_path,
        full_results_path,
        model_columns,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )

    # We use the dynamic dataset for validation and testing, as that is the true target domain
    dynamic_train, dynamic_val, dynamic_test = SurrogatePickleDataset.split(
        dynamic_settings_path,
        dynamic_results_path,
        model_columns,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )

    model = build_model_for_columns(dynamic_train.model_columns)

    checkpoint_dir = Path(checkpoint_dir or Path.cwd() / "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_prefix = checkpoint_prefix or "surrogate"
    run_name = run_name or f"{checkpoint_prefix}_{'_'.join(dynamic_train.active_param_names)}"

    tracker = _make_tracker(experiment_name, run_name, tags, skip_mlflow, nested=nested)
    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_checkpoint = checkpoint_dir / f"{run_name}_best.weights.h5"

    lr_schedule = keras.optimizers.schedules.ExponentialDecay(lr, 10_000, 0.9)
    optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)

    @tf.function
    def train_step(batch: list[tf.Tensor]) -> tf.Tensor:
        with tf.GradientTape() as tape:
            loss = get_data_loss(model, batch, weight_decay=weight_decay)
        grads = tape.gradient(loss, model.trainable_variables)
        clipped_grads = []
        for grad, var in zip(grads, model.trainable_variables):
            if grad is None:
                clipped_grads.append(tf.zeros_like(var))
            else:
                clipped_grads.append(tf.clip_by_norm(grad, 1.0))
        optimizer.apply_gradients(zip(clipped_grads, model.trainable_variables))
        return loss

    with tracker:
        tracker.log_params(
            {
                "settings_path": str(dynamic_settings_path),
                "results_path": str(dynamic_results_path),
                "model_columns": ",".join(dynamic_train.model_columns),
                "batch_size": batch_size,
                "epochs": epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "validation_fraction": validation_fraction,
                "test_fraction": test_fraction,
                "early_stopping_patience": early_stopping_patience,
                "validation_steps": validation_steps,
                "test_steps": test_steps,
                "do_lbfgs": do_lbfgs,
            }
        )

        for epoch in range(1, epochs + 1):
            epoch_frac = 1 - (float(epoch) / float(epochs))

            # Starts at 1 (100% dynamic dataset), grows to 0.5 (50/50 mix)
            dynamic_frac = max(0.5, epoch_frac)

            batch = mix_loaders(dynamic_train, full_train, batch_size, dynamic_frac)
            loss = float(train_step(batch).numpy())

            # periodic progress print
            if epoch % 1000 == 0 or epoch == 1 or epoch == epochs:
                if dynamic_val.num > 0:
                    validation_loss = evaluate_dataset(
                        model, dynamic_val, batch_size, validation_steps
                    )
                else:
                    validation_loss = float("nan")

                print(
                    f"Epoch {epoch}/{epochs} - Train Loss: {loss:.6f} - Validation Loss: {validation_loss:.6f} - Dynamic Fraction: {dynamic_frac:.2f}"
                )

            if epoch % log_interval == 0 or epoch == 1 or epoch == epochs:
                metrics = {"train_loss": loss}
                if dynamic_val.num > 0:
                    validation_loss = evaluate_dataset(
                        model, dynamic_val, batch_size, validation_steps
                    )
                    metrics["validation_loss"] = validation_loss
                    history.append(
                        {
                            "epoch": float(epoch),
                            "train_loss": loss,
                            "validation_loss": validation_loss,
                        }
                    )
                else:
                    history.append({"epoch": float(epoch), "train_loss": loss})

                tracker.log_metrics(metrics, step=epoch)

                if dynamic_val.num > 0:
                    current_loss = metrics["validation_loss"]
                else:
                    current_loss = loss

                if current_loss < best_loss:
                    best_loss = current_loss
                    best_epoch = epoch
                    patience_counter = 0
                    model.save_weights(best_checkpoint)
                else:
                    patience_counter += 1

                if patience_counter >= early_stopping_patience:
                    tracker.log_metrics({"early_stopping_epoch": float(epoch)}, step=epoch)
                    print(
                        f"Early stopping at epoch {epoch} after {patience_counter} unimproved checks."
                    )
                    break

            if epoch % 5000 == 0:
                intermediate = checkpoint_dir / f"{run_name}_step_{epoch}.weights.h5"
                model.save_weights(intermediate)

        if do_lbfgs:
            print("Starting L-BFGS refinement...")
            final_dynamic_frac = 0.5

            lbfgs_bs = min(lbfgs_batch_size, batch_size * 4)

            lbfgs_batch = mix_loaders(dynamic_train, full_train, lbfgs_bs, final_dynamic_frac)

            try:
                loss_before_lbfgs = best_loss
                value = _run_lbfgs_refinement(model, lbfgs_batch, max_iterations=lbfgs_iterations)
                print(
                    f"L-BFGS refinement completed. Loss before: {loss_before_lbfgs:.6f}, Loss after: {value:.6f}"
                )
                tracker.log_metrics(
                    {
                        "lbfgs_loss_before": loss_before_lbfgs,
                        "lbfgs_loss_after": value,
                        "lbfgs_improvement": loss_before_lbfgs - value,
                    },
                    step=epochs + 1,
                )
                model.save_weights(best_checkpoint)
                best_loss = min(best_loss, value)
            except RuntimeError as exc:
                tracker.log_metrics({"lbfgs_error": 1.0}, step=epochs + 1)
                print(f"L-BFGS refinement skipped: {exc}")

        final_test_loss = None
        if dynamic_test.num > 0:
            model.load_weights(best_checkpoint)
            final_test_loss = evaluate_dataset(model, dynamic_test, batch_size, test_steps)
            tracker.log_metrics({"test_loss": final_test_loss}, step=epochs + 1)
            history.append({"epoch": float(best_epoch), "test_loss": float(final_test_loss)})

        tracker.log_metrics(
            {"best_epoch": float(best_epoch), "best_loss": best_loss}, step=epochs + 2
        )

    promoted_path = None
    if promote:
        promotion_dir = Path(promotion_dir or DEFAULT_PROMOTION_DIR)
        promoted_path = promote_best_checkpoint(
            best_checkpoint, dynamic_train.active_param_names, promotion_dir
        )

    return TrainingResult(
        run_name=run_name,
        active_param_names=dynamic_train.active_param_names,
        checkpoint_path=best_checkpoint,
        promoted_path=promoted_path,
        best_loss=best_loss,
        history=history,
    )


def promote_best_checkpoint(
    checkpoint_path: Path, active_param_names: tuple[str, ...], promotion_dir: Path | str
) -> Path:
    promotion_dir = Path(promotion_dir)
    promotion_dir.mkdir(parents=True, exist_ok=True)
    print(active_param_names)
    destination_name = MODEL_FILENAME_MAP.get(
        active_param_names,
        f"model_best_{'_'.join(active_param_names)}.weights.h5",
    )
    target = promotion_dir / destination_name
    shutil.copy2(checkpoint_path, target)
    return target


def _active_params_from_dataset_name(dataset_name: str) -> tuple[str, ...]:
    if dataset_name == "base" or dataset_name == "":
        return ("s0", "k")

    tokens = ["s0_CVD", "d0", "r"]
    active_options: list[str] = []
    remainder = dataset_name
    while remainder:
        matched = False
        for token in tokens:
            if remainder.startswith(token):
                if token == "s0_CVD":
                    active_options.append("s_CVD")
                else:
                    active_options.append(token)
                remainder = remainder[len(token) :]
                if remainder.startswith("_"):
                    remainder = remainder[1:]
                matched = True
                break
        if not matched:
            raise ValueError(f"Unknown dataset token in name: {remainder}")

    return canonicalize_param_names(["s0", "k", *active_options])


def discover_curriculum_groups(data_dir: Path | str) -> list[CurriculumGroup]:
    data_dir = Path(data_dir)
    groups = {}

    for file_path in data_dir.glob("*.pkl"):
        name = file_path.name

        # Determine prefix and configuration name
        if name.startswith("full_results_"):
            config = name.split("full_results_", 1)[1][:-4]
            groups.setdefault(config, {})["full_results"] = file_path
        elif name.startswith("full_settings_"):
            config = name.split("full_settings_", 1)[1][:-4]
            groups.setdefault(config, {})["full_settings"] = file_path
        elif name.startswith("dynamic_results_"):
            config = name.split("dynamic_results_", 1)[1][:-4]
            groups.setdefault(config, {})["dynamic_results"] = file_path
        elif name.startswith("dynamic_settings_"):
            config = name.split("dynamic_settings_", 1)[1][:-4]
            groups.setdefault(config, {})["dynamic_settings"] = file_path

    curriculum_groups = []
    for config_name, paths in groups.items():
        # Only yield groups that have all 4 required files
        if len(paths) == 4:
            active_param_names = _active_params_from_dataset_name(config_name)
            model_columns = model_columns_for(active_param_names)
            curriculum_groups.append(
                CurriculumGroup(
                    name=config_name,
                    full_settings=paths["full_settings"],
                    full_results=paths["full_results"],
                    dynamic_settings=paths["dynamic_settings"],
                    dynamic_results=paths["dynamic_results"],
                    active_param_names=active_param_names,
                    model_columns=model_columns,
                )
            )

    return curriculum_groups


def build_default_sweep_configs() -> list[dict[str, Any]]:
    return [
        {"batch_size": 2048, "epochs": 10000, "lr": 1e-3},
        # {"batch_size": 1024, "epochs": 15000, "lr": 5e-4},
        # {"batch_size": 2048, "epochs": 12000, "lr": 8e-4},
    ]


def mix_loaders(
    loader_dynamic, loader_full, batch_size: int, dynamic_frac: float
) -> list[tf.Tensor]:
    """
    Mixes data batches.
    dynamic_frac = 1.0 -> 100% dynamic (informative)
    dynamic_frac = 0.5 -> 50/50 mix
    """
    batch_dynamic = int(batch_size * dynamic_frac)
    batch_full = batch_size - batch_dynamic

    batches_to_mix = []
    if batch_dynamic > 0:
        batches_to_mix.append(loader_dynamic.sample_data_batch(batch_dynamic))
    if batch_full > 0:
        batches_to_mix.append(loader_full.sample_data_batch(batch_full))

    if len(batches_to_mix) == 1:
        d_batch = batches_to_mix[0]
    else:
        d_batch = [tf.concat([t1, t2], axis=0) for t1, t2 in zip(*batches_to_mix)]

    for i, t in enumerate(d_batch):
        tf.debugging.assert_positive(tf.shape(t)[0], message=f"Tensor {i} is empty")

    # Shuffle to ensure the model doesn't see dynamic then full in blocks
    bs = tf.shape(d_batch[0])[0]
    perm = tf.random.shuffle(tf.range(bs))
    return [tf.gather(t, perm) for t in d_batch]


def run_surrogate_sweep(
    data_dir: Path | str,
    experiment_name: str | None = None,
    tracking_uri: str | None = None,
    skip_mlflow: bool = False,
    run_all: bool = False,
    checkpoint_root: Path | str | None = None,
    promotion_dir: Path | str | None = None,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    early_stopping_patience: int = 500,
    validation_steps: int = 10,
    test_steps: int = 20,
    seed: int | None = None,
) -> list[TrainingResult]:
    if tracking_uri is not None:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)

    if not run_all:
        raise ValueError("run_surrogate_sweep requires run_all=True to execute sweep runs.")

    checkpoint_root = Path(checkpoint_root or Path.cwd() / "checkpoints")
    results: list[TrainingResult] = []
    sweep_configs = build_default_sweep_configs()

    # Set experiment once at the start
    if not skip_mlflow:
        import mlflow

        if experiment_name is not None:
            mlflow.set_experiment(experiment_name)

    groups = discover_curriculum_groups(data_dir)
    results = []
    sweep_configs = build_default_sweep_configs()

    for group in groups:
        for config in sweep_configs:
            run_name = f"{group.name}_mixed_{config['batch_size']}_{int(config['lr'] * 1e6)}"
            print(f"Starting mixed curriculum training for {run_name}")

            if not skip_mlflow:
                import mlflow

                if mlflow.active_run():
                    mlflow.end_run()
                mlflow.start_run(run_name=group.name, nested=False)
                mlflow.set_tag("mlflow.runName", group.name)

            for config in sweep_configs:
                child_run_name = f"{group.name}_{config['batch_size']}_{int(config['lr'] * 1e6)}"
                print(f"Starting training for {child_run_name}")

                result = train_surrogate(
                    full_settings_path=group.full_settings,
                    full_results_path=group.full_results,
                    dynamic_settings_path=group.dynamic_settings,
                    dynamic_results_path=group.dynamic_results,
                    model_columns=group.model_columns,
                    batch_size=config["batch_size"],
                    epochs=config["epochs"],
                    lr=config["lr"],
                    validation_fraction=validation_fraction,
                    test_fraction=test_fraction,
                    early_stopping_patience=early_stopping_patience,
                    validation_steps=validation_steps,
                    test_steps=test_steps,
                    checkpoint_dir=checkpoint_root / group.name,
                    checkpoint_prefix=group.name,
                    experiment_name=None,  # Already set above
                    run_name=child_run_name,
                    skip_mlflow=skip_mlflow,
                    promote=True,
                    promotion_dir=promotion_dir,
                    do_lbfgs=True,
                    seed=seed,
                    nested=True,
                )
                results.append(result)

                fig, mean_mse = plot_surrogate_scan(group.name)
                if not skip_mlflow:
                    mlflow.log_figure(fig, f"{child_run_name}_scan.png")
                    mlflow.log_metric(f"{child_run_name}_mean_mse", mean_mse)

                plt.close(fig)

            # End parent run after all configs for this dataset
            if not skip_mlflow:
                import mlflow

                if mlflow.active_run():
                    mlflow.end_run()

    return results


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
        result = results[sample_idx]
        setting = settings[sample_idx]

        doses = result[0]["k"]
        xi = result[1]["xi"]
        theta = result[1]["theta"]

        if theta.ndim == 1:
            theta = theta.reshape(1, -1)

        available_profiles = 1
        if available_profiles == 0:
            raise ValueError(f"Sample {sample_idx} does not contain any profiles to plot.")

        dose_idx = int(rng.integers(available_profiles))
        dose = float(doses)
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


def plot_surrogate_scan(dataset_name: str):
    settings_path, results_path = _resolve_dataset_paths(
        REPO_ROOT / "data" / "surrogate_dataset", "dynamic", dataset_name
    )

    settings = SurrogatePickleDataset._load_pickle(settings_path)
    results = SurrogatePickleDataset._load_pickle(results_path)

    if len(settings) != len(results):
        raise ValueError(
            f"Settings file has {len(settings)} entries but results file has {len(results)}."
        )

    active_param_names = _active_params_from_dataset_name(dataset_name)
    dataset_label = f"dynamic_{dataset_name} ({', '.join(active_param_names)})"
    fig, mses = _build_scan_figure(
        settings,
        results,
        active_param_names=active_param_names,
        n_plots=12,
        seed=42,
        dataset_label=dataset_label,
    )

    save_path = REPO_ROOT / "output" / f"surrogate_scan_dynamic_{dataset_name}_n{12}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=800, bbox_inches="tight")

    print(f"Saved surrogate scan to {save_path}")
    print(f"Plotted 12 profiles from {dataset_label}")
    print(f"Mean MSE: {np.mean(mses):.3e}")
    print(f"Median MSE: {np.median(mses):.3e}")

    return fig, np.mean(mses)
