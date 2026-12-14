import unittest

import numpy as np

from bipad.registry import MODEL_REGISTRY, build_surrogate

# one representative value per parameter, inside every surrogate's training range
PARAMETER_VALUES = {"s0": 1e-3, "k": 1.0, "r": 1e-4, "d0": 1e-7, "s_CVD": 1e-6}


class BundledWeightsTests(unittest.TestCase):
    def test_every_bundled_surrogate_loads_and_evaluates(self):
        """Each registered weight file loads and gives a finite profile."""
        xi = np.linspace(0.0, 1.0, 5)
        for key in sorted(MODEL_REGISTRY):
            with self.subTest(active_param_names=key):
                model = build_surrogate(key)
                params = {name: PARAMETER_VALUES[name] for name in key}
                _, theta = model.evaluate(xi, **params)
                self.assertEqual(np.shape(theta), xi.shape)
                self.assertTrue(np.all(np.isfinite(theta)))


if __name__ == "__main__":
    unittest.main()
