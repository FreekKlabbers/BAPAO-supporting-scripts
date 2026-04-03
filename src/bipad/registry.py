from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from bipad.architectures import build_parameterized_dnn
from bipad.parameters import canonicalize_param_names, model_columns_for, resolve_config_param_names
from bipad.surrogates import SurrogateModel

ModelBuilder = Callable[[tuple[str, ...]], object]


@dataclass
class ModelSpec:
    active_param_names: tuple[str, ...]
    model_columns: tuple[str, ...]
    builder: ModelBuilder = build_parameterized_dnn
    weight_filename: str | None = None
    description: str = ""
    model_instance: object | None = None
    search_paths: list[Path] = field(default_factory=list)

    def candidate_paths(self) -> list[Path]:
        paths = list(self.search_paths)
        if self.weight_filename is None:
            return paths

        for model_dir in default_model_directories():
            paths.append(model_dir / self.weight_filename)

        return paths


def default_model_directories() -> list[Path]:
    package_root = Path(__file__).resolve().parent
    repo_root = package_root.parents[2]
    workspace_root = repo_root.parent

    directories = [
        package_root / "models",
        repo_root / "models",
        workspace_root / "thermo-tool" / "models",
        workspace_root / "plasma-tool" / "models",
        workspace_root / "deeponet-surrogate" / "models",
    ]

    extra_dirs = os.environ.get("BIPAD_MODEL_DIRS")
    if extra_dirs:
        directories.extend(Path(item) for item in extra_dirs.split(os.pathsep) if item)

    unique_directories: list[Path] = []
    seen = set()
    for directory in directories:
        if directory in seen:
            continue
        seen.add(directory)
        unique_directories.append(directory)
    return unique_directories


MODEL_REGISTRY: dict[tuple[str, ...], ModelSpec] = {}


def register_model_spec(
    param_names,
    *,
    model_columns: tuple[str, ...] | None = None,
    weight_filename: str | None = None,
    builder: ModelBuilder = build_parameterized_dnn,
    description: str = "",
    search_paths: list[Path] | None = None,
):
    key = canonicalize_param_names(param_names)
    MODEL_REGISTRY[key] = ModelSpec(
        active_param_names=key,
        model_columns=tuple(model_columns or model_columns_for(key)),
        builder=builder,
        weight_filename=weight_filename,
        description=description,
        search_paths=list(search_paths or []),
    )


def register_model_instance(
    param_names,
    model,
    *,
    model_columns: tuple[str, ...] | None = None,
    description: str = "",
):
    key = canonicalize_param_names(param_names)
    MODEL_REGISTRY[key] = ModelSpec(
        active_param_names=key,
        model_columns=tuple(model_columns or model_columns_for(key)),
        description=description,
        model_instance=model,
    )


def _load_model(spec: ModelSpec):
    if spec.model_instance is not None:
        return spec.model_instance

    if spec.weight_filename is None:
        raise FileNotFoundError(
            f"No weight file is configured for parameter set {spec.active_param_names}. "
            "Register a trained model or add a matching weight file."
        )

    for candidate in spec.candidate_paths():
        if candidate.exists():
            model = spec.builder(spec.model_columns)
            model.load_weights(candidate)
            spec.model_instance = model
            return model

    raise FileNotFoundError(
        f"No weights found for parameter set {spec.active_param_names}. "
        f"Looked for '{spec.weight_filename}' in {[str(path.parent) for path in spec.candidate_paths()]}"
    )


def build_surrogate(param_names, fixed_params: dict[str, float] | None = None) -> SurrogateModel:
    if isinstance(param_names, dict):
        key = resolve_config_param_names(param_names)
    else:
        key = canonicalize_param_names([*param_names, *(fixed_params or {}).keys()])

    if key not in MODEL_REGISTRY:
        available = ", ".join(str(entry) for entry in sorted(MODEL_REGISTRY))
        raise ValueError(f"No surrogate model is registered for {key}. Available: {available}")

    spec = MODEL_REGISTRY[key]
    model = _load_model(spec)
    return SurrogateModel(
        model=model,
        active_param_names=key,
        model_columns=spec.model_columns,
    )


def available_models() -> dict[tuple[str, ...], str]:
    return {key: spec.description or "registered" for key, spec in MODEL_REGISTRY.items()}


register_model_spec(
    ("s0", "k"),
    weight_filename="model_final_lbfgs_dnn_thermal.weights.h5",
    description="Bundled thermal surrogate",
)
register_model_spec(
    ("s0", "k", "d0"),
    model_columns=("k", "s0", "r", "d0"),
    weight_filename="model_final_lbfgs_dnn_desorp.weights.h5",
    description="Bundled desorption surrogate",
)
register_model_spec(
    ("s0", "k", "r"),
    weight_filename="model_final_lbfgs_dnn_plasma.weights.h5",
    description="Bundled plasma surrogate",
)
register_model_spec(
    ("s0", "k", "s_CVD"),
    model_columns=("k", "s0", "r", "s_CVD"),
    description="Reserved CVD registry slot. Register weights to activate.",
)
register_model_spec(
    ("s0", "k", "r", "s_CVD"),
    model_columns=("k", "s0", "r", "s_CVD"),
    description="Reserved plasma+CVD registry slot. Register weights to activate.",
)
register_model_spec(
    ("s0", "k", "d0", "s_CVD"),
    model_columns=("k", "s0", "r", "d0", "s_CVD"),
    description="Reserved desorption+CVD registry slot. Register weights to activate.",
)
register_model_spec(
    ("s0", "k", "r", "d0", "s_CVD"),
    model_columns=("k", "s0", "r", "d0", "s_CVD"),
    description="Reserved full registry slot. Register weights to activate.",
)
