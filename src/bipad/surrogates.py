from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from bipad.parameters import PARAM_INDEX, PARAM_ORDER, canonicalize_param_names, model_columns_for


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy(), dtype=np.float32)
    return np.asarray(value, dtype=np.float32)


class SurrogateModel:
    def __init__(
        self,
        model,
        active_param_names: Sequence[str],
        model_columns: Sequence[str] | None = None,
    ):
        self.model = model
        self.active_param_names = canonicalize_param_names(active_param_names)
        self.model_columns = tuple(model_columns or model_columns_for(self.active_param_names))

    def _broadcast_params(self, params: Mapping[str, object]) -> dict[str, np.ndarray]:
        arrays = {
            name: np.atleast_1d(np.asarray(value, dtype=np.float32))
            for name, value in params.items()
        }
        if not arrays:
            raise ValueError("At least one parameter must be supplied.")

        n_walkers = max(array.size for array in arrays.values())
        broadcast = {}
        for name, array in arrays.items():
            if array.size == 1 and n_walkers > 1:
                array = np.repeat(array, n_walkers)
            elif array.size != n_walkers:
                raise ValueError(
                    f"Parameter '{name}' has length {array.size}, expected 1 or {n_walkers}."
                )
            broadcast[name] = array.astype(np.float32)

        return broadcast

    def evaluate(self, xi, **params):
        xi = np.atleast_1d(np.asarray(xi, dtype=np.float32))
        broadcast_params = self._broadcast_params(params)

        n_walkers = len(next(iter(broadcast_params.values())))
        n_points = len(xi)

        xi_tiled = np.tile(xi, n_walkers)
        full_inputs = np.zeros((n_walkers * n_points, len(PARAM_ORDER)), dtype=np.float32)
        full_inputs[:, PARAM_INDEX["xi"]] = xi_tiled

        for name in PARAM_ORDER[1:]:
            if name not in broadcast_params:
                continue

            values = broadcast_params[name]
            if name == "k":
                values = np.log10(np.clip(values, 1e-30, None))

            full_inputs[:, PARAM_INDEX[name]] = np.repeat(values, n_points)

        selected_columns = [PARAM_INDEX["xi"], *[PARAM_INDEX[name] for name in self.model_columns]]
        inputs = full_inputs[:, selected_columns]

        out = self.model(inputs, training=False)
        out_np = _to_numpy(out)
        if out_np.ndim == 1:
            out_np = out_np.reshape(-1, 1)

        theta = _sigmoid(out_np[:, 0]).reshape(n_walkers, n_points)
        if n_walkers == 1:
            return xi, theta[0]
        return xi, theta

