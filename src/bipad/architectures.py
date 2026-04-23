from __future__ import annotations

from collections.abc import Sequence

import keras
import tensorflow as tf

tf.keras.mixed_precision.set_global_policy('mixed_float16')

def build_parameterized_dnn(
    model_columns: Sequence[str],
    width: int = 128,
    depth: int = 5,
):
    class ParameterizedDNN(keras.Model):
        def __init__(self):
            super().__init__()
            self.model_columns = tuple(model_columns)
            self.width = width
            self.depth = depth
            self.hidden = [
                keras.layers.Dense(
                    width,
                    activation="gelu",
                    kernel_initializer="he_normal",
                    name=f"hidden_{idx}",
                )
                for idx in range(depth)
            ]
            self.out = keras.layers.Dense(
                1,
                name="out",
                kernel_initializer="zeros",
                bias_initializer=keras.initializers.Constant(0.5),
                # kernel_initializer="he_normal",
                # bias_initializer="zeros",
            )

        def call(self, inputs):
            xi = inputs[:, 0:1]
            k_log = inputs[:, 1:2]

            features = [
                (xi - 0.5) * 2.0,
                (k_log + 2.5) / 2.5,
            ]

            if inputs.shape[1] > 2:
                extra_params = inputs[:, 2:]
                extra_params_n = (tf.math.log(extra_params + 1e-10) + 11.5) / 5.0
                features.append(extra_params_n)

            x = tf.concat(features, axis=1)
            for layer in self.hidden:
                x = layer(x)
            return self.out(x)

    model = ParameterizedDNN()
    _ = model(tf.zeros((1, 1 + len(tuple(model_columns))), dtype=tf.float32))
    return model
