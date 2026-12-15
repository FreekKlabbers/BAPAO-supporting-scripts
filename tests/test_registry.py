import unittest

import numpy as np

from bipad.parameters import model_columns_for
from bipad.registry import MODEL_REGISTRY, build_surrogate, register_model_instance
from bipad.train import MODEL_FILENAME_MAP


class RecordingModel:
    def __init__(self):
        self.last_inputs = None

    def __call__(self, inputs, training=False):
        self.last_inputs = np.asarray(inputs, dtype=float)
        logits = np.sum(self.last_inputs, axis=1, keepdims=True)
        aux = np.zeros_like(logits)
        return np.concatenate([logits, aux], axis=1)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        """Snapshot MODEL_REGISTRY so tests that register models don't leak."""
        saved = dict(MODEL_REGISTRY)

        def restore():
            """Put the saved registry entries back."""
            MODEL_REGISTRY.clear()
            MODEL_REGISTRY.update(saved)

        self.addCleanup(restore)

    def test_bundled_registry_entries_match_promoted_weight_files(self):
        for active_param_names, weight_filename in MODEL_FILENAME_MAP.items():
            with self.subTest(active_param_names=active_param_names):
                spec = MODEL_REGISTRY[active_param_names]
                self.assertEqual(spec.weight_filename, weight_filename)
                self.assertEqual(
                    spec.model_columns, model_columns_for(active_param_names)
                )

    def test_registry_accepts_new_parameter_combinations_without_code_changes(self):
        model = RecordingModel()
        register_model_instance(("s0", "k", "s_CVD"), model)

        surrogate = build_surrogate(["s_CVD", "k", "s0"])
        _, theta = surrogate.evaluate(
            np.array([0.25, 0.75]),
            s0=np.array([1e-4, 2e-4]),
            k=np.array([1e-1, 2e-1]),
            s_CVD=np.array([1e-7, 2e-7]),
        )

        self.assertEqual(theta.shape, (2, 2))

    def test_build_surrogate_can_use_config_with_fixed_params(self):
        model = RecordingModel()
        register_model_instance(("s0", "k", "r"), model)

        surrogate = build_surrogate(
            {
                "names": ["s0", "r"],
                "bounds": {
                    "s0": (1e-6, 1e-1),
                    "r": (1e-12, 1e-3),
                },
                "fixed_params": {"k": 1e-1},
            }
        )
        _, theta = surrogate.evaluate(
            np.array([0.5]),
            s0=np.array([1e-4]),
            r=np.array([1e-6]),
            k=np.array([1e-1]),
        )

        self.assertEqual(np.asarray(theta).shape, (1,))

    def test_surrogate_projects_canonical_inputs_to_model_specific_columns(self):
        model = RecordingModel()
        register_model_instance(
            ("s0", "k", "d0"),
            model,
            model_columns=("k", "s0", "r", "d0"),
        )

        surrogate = build_surrogate(["s0", "k", "d0"])
        surrogate.evaluate(
            np.array([0.1, 0.9]),
            s0=np.array([1e-4]),
            k=np.array([1e-2]),
            d0=np.array([1e-6]),
        )

        self.assertEqual(model.last_inputs.shape, (2, 5))
        np.testing.assert_allclose(model.last_inputs[:, 0], [0.1, 0.9])
        # inputs are cast to float32, so compare at float32 precision
        np.testing.assert_allclose(
            model.last_inputs[:, 1], np.log10([1e-2, 1e-2]), rtol=1e-6
        )
        np.testing.assert_allclose(model.last_inputs[:, 2], [1e-4, 1e-4])
        np.testing.assert_allclose(model.last_inputs[:, 3], [0.0, 0.0])
        np.testing.assert_allclose(model.last_inputs[:, 4], [1e-6, 1e-6])


if __name__ == "__main__":
    unittest.main()
