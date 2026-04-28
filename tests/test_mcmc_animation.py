import unittest

import numpy as np

from bipad.mcmc_animation import (
    build_frame_indices,
    choose_walker_indices,
    evaluate_profiles_for_frames,
)


class DummyModel:
    def evaluate(self, xi, **params):
        xi = np.asarray(xi, dtype=float)
        s0 = np.asarray(params["s0"], dtype=float).reshape(-1, 1)
        k = np.asarray(params["k"], dtype=float).reshape(-1, 1)
        offset = np.asarray(params.get("offset", 0.0), dtype=float).reshape(-1, 1)
        prediction = s0 + 0.1 * k * xi.reshape(1, -1) + offset
        if prediction.shape[0] == 1:
            return xi, prediction[0]
        return xi, prediction


class MCMCAnimationTests(unittest.TestCase):
    def test_choose_walker_indices_prefers_best_final_state(self):
        log_prob = np.array(
            [
                [-5.0, -3.0, -4.0],
                [-4.5, -2.0, -1.0],
                [-3.0, -10.0, -0.5],
            ]
        )

        selected = choose_walker_indices(log_prob, count=2, strategy="final")
        self.assertEqual(selected, [2, 0])

    def test_build_frame_indices_keeps_first_and_last_when_downsampling(self):
        frames = build_frame_indices(11, frame_stride=2, max_frames=3)

        self.assertEqual(frames[0], 0)
        self.assertEqual(frames[-1], 10)
        self.assertLessEqual(len(frames), 4)

    def test_evaluate_profiles_for_frames_supports_multiple_walkers_and_fixed_params(self):
        model = DummyModel()
        xi_obs = np.array([0.0, 0.5, 1.0])
        chain_log = np.log10(
            np.array(
                [
                    [[1e-4, 1e-2], [2e-4, 2e-2]],
                    [[2e-4, 1e-1], [4e-4, 2e-1]],
                ]
            )
        )

        predictions = evaluate_profiles_for_frames(
            model,
            xi_obs=xi_obs,
            chain_log=chain_log,
            frame_indices=[0, 1],
            walker_indices=[0, 1],
            parameter_names=["s0", "k"],
            fixed_params={"offset": 0.05},
        )

        self.assertEqual(predictions.shape, (2, 2, 3))
        np.testing.assert_allclose(predictions[0, 0], [0.0501, 0.0506, 0.0511])
        np.testing.assert_allclose(predictions[1, 1], [0.0504, 0.0604, 0.0704])


if __name__ == "__main__":
    unittest.main()
