"""Tests for PolarWeightNorm layer and the recursive polar transform."""

import os
import tempfile

import keras
import numpy as np
import pytest
import tensorflow as tf
from keras import ops

from dl_techniques.layers.norms.polar_weight_norm import (
    PolarWeightNorm,
    polar_encode,
    polar_decode,
    _next_power_of_two,
    _level_sizes,
)


class TestPolarTransform:
    """The differentiable Cartesian<->polar transform (paper Def 1 / Alg 1)."""

    @pytest.mark.parametrize("d", [2, 4, 8, 16, 64])
    def test_roundtrip(self, d):
        np.random.seed(d)
        x = np.random.randn(11, d).astype("float32")
        radius, angles = polar_encode(ops.convert_to_tensor(x))
        recon = ops.convert_to_numpy(polar_decode(radius, angles))
        np.testing.assert_allclose(recon, x, rtol=1e-5, atol=1e-5)

    def test_radius_equals_norm(self):
        np.random.seed(0)
        x = np.random.randn(6, 16).astype("float32")
        radius, _ = polar_encode(ops.convert_to_tensor(x))
        np.testing.assert_allclose(
            ops.convert_to_numpy(radius)[:, 0],
            np.linalg.norm(x, axis=1),
            rtol=1e-5,
            atol=1e-5,
        )

    @pytest.mark.parametrize("d", [2, 4, 8, 16])
    def test_angle_dim_is_d_minus_one(self, d):
        _, angles = polar_encode(
            ops.convert_to_tensor(np.random.randn(3, d).astype("float32"))
        )
        assert ops.convert_to_numpy(angles).shape[1] == d - 1

    def test_next_power_of_two(self):
        assert [_next_power_of_two(n) for n in [1, 2, 3, 5, 8, 17, 48]] == [
            1, 2, 4, 8, 8, 32, 64,
        ]

    def test_level_sizes(self):
        assert _level_sizes(8) == [4, 2, 1]
        assert sum(_level_sizes(64)) == 63

    def test_encode_rejects_non_power_of_two(self):
        with pytest.raises(ValueError):
            polar_encode(ops.convert_to_tensor(np.random.randn(2, 3).astype("float32")))


class TestPolarWeightNorm:
    @pytest.fixture
    def x2d(self) -> np.ndarray:
        np.random.seed(42)
        return np.random.randn(4, 64).astype("float32")

    def test_build_and_forward(self, x2d):
        layer = PolarWeightNorm(32)
        y = ops.convert_to_numpy(layer(x2d))
        assert y.shape == (4, 32)
        assert layer.built

    @pytest.mark.parametrize("fan_in,units", [(64, 32), (48, 16), (8, 4), (16, 16)])
    def test_exact_norm_at_init(self, fan_in, units):
        """SC2: ||kernel[:, j]|| == |radius[j]| (pow2 and non-pow2 fan_in)."""
        np.random.seed(fan_in)
        x = np.random.randn(3, fan_in).astype("float32")
        layer = PolarWeightNorm(units, use_bias=False)
        _ = layer(x)
        kernel = ops.convert_to_numpy(layer._reconstruct_kernel())
        colnorm = np.linalg.norm(kernel, axis=0)
        radius = np.abs(ops.convert_to_numpy(layer.radius))
        np.testing.assert_allclose(colnorm, radius, rtol=1e-5, atol=1e-5)

    def test_exact_norm_after_optimizer_step(self):
        """SC2: exactness survives a gradient update (non-pow2 fan_in)."""
        fan_in, units = 48, 12
        np.random.seed(1)
        x = np.random.randn(20, fan_in).astype("float32")
        t = np.random.randn(20, units).astype("float32")
        inp = keras.Input(shape=(fan_in,))
        out = PolarWeightNorm(units)(inp)
        model = keras.Model(inp, out)
        model.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse")
        model.fit(x, t, epochs=1, verbose=0)
        layer = model.layers[1]
        kernel = ops.convert_to_numpy(layer._reconstruct_kernel())
        colnorm = np.linalg.norm(kernel, axis=0)
        radius = np.abs(ops.convert_to_numpy(layer.radius))
        np.testing.assert_allclose(colnorm, radius, rtol=1e-5, atol=1e-5)

    def test_init_reproduces_seed_kernel(self):
        """SC: a freshly built layer reconstructs the seed kernel exactly."""
        fan_in, units = 64, 8
        np.random.seed(3)
        w0 = np.random.randn(fan_in, units).astype("float32")
        seed_init = lambda shape, dtype=None: ops.convert_to_tensor(
            w0, dtype=dtype or "float32"
        )
        layer = PolarWeightNorm(units, use_bias=False, kernel_initializer=seed_init)
        _ = layer(np.random.randn(3, fan_in).astype("float32"))
        kernel = ops.convert_to_numpy(layer._reconstruct_kernel())
        np.testing.assert_allclose(kernel, w0, rtol=1e-4, atol=1e-5)

    def test_3d_input_and_compute_output_shape(self):
        layer = PolarWeightNorm(10)
        x = np.random.randn(2, 7, 16).astype("float32")
        y = ops.convert_to_numpy(layer(x))
        assert y.shape == (2, 7, 10)
        assert layer.compute_output_shape((None, 7, 16)) == (None, 7, 10)

    def test_no_bias(self):
        layer = PolarWeightNorm(8, use_bias=False)
        _ = layer(np.random.randn(2, 16).astype("float32"))
        assert layer.bias is None

    def test_invalid_args(self):
        with pytest.raises(ValueError):
            PolarWeightNorm(0)
        with pytest.raises(ValueError):
            PolarWeightNorm(8, epsilon=-1.0)

    def test_gradient_flow(self):
        layer = PolarWeightNorm(8)
        x = tf.convert_to_tensor(np.random.randn(4, 16).astype("float32"))
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(layer(x)))
        grads = tape.gradient(loss, layer.trainable_variables)
        assert all(g is not None for g in grads)
        names = [v.name for v in layer.trainable_variables]
        assert any("radius" in n for n in names)
        assert any("angles" in n for n in names)

    def test_get_config_keys_and_from_config(self):
        layer = PolarWeightNorm(
            32, activation="relu", use_bias=False, epsilon=1e-10,
            radius_regularizer=keras.regularizers.L2(1e-4),
        )
        cfg = layer.get_config()
        for k in [
            "units", "activation", "use_bias", "kernel_initializer",
            "bias_initializer", "radius_regularizer", "angle_regularizer",
            "bias_regularizer", "epsilon",
        ]:
            assert k in cfg
        restored = PolarWeightNorm.from_config(cfg)
        assert restored.units == 32
        assert restored.use_bias is False
        assert restored.epsilon == 1e-10

    def test_save_load_keras_format(self, x2d):
        """SC4: full .keras round-trip reproduces outputs."""
        inputs = keras.Input(shape=x2d.shape[1:])
        outputs = PolarWeightNorm(32, activation="relu")(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)
        original = ops.convert_to_numpy(model(x2d, training=False))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pwn.keras")
            model.save(path)
            loaded = keras.models.load_model(path)
            reloaded = ops.convert_to_numpy(loaded(x2d, training=False))
        np.testing.assert_allclose(original, reloaded, rtol=1e-6, atol=1e-7)

    def test_save_load_weights(self, x2d):
        inputs = keras.Input(shape=x2d.shape[1:])
        outputs = PolarWeightNorm(16)(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)
        before = ops.convert_to_numpy(model(x2d, training=False))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pwn.weights.h5")
            model.save_weights(path)
            model.load_weights(path)
            after = ops.convert_to_numpy(model(x2d, training=False))
        np.testing.assert_allclose(before, after, rtol=1e-6, atol=1e-7)


class TestPolarWeightNormIntegration:
    def test_small_net_fit(self):
        """SC5: a 2-layer PolarWeightNorm MLP fits with decreasing finite loss."""
        np.random.seed(0)
        x = np.random.randn(200, 32).astype("float32")
        w = np.random.randn(32, 1).astype("float32")
        y = (x @ w + 0.1 * np.random.randn(200, 1)).astype("float32")

        inp = keras.Input(shape=(32,))
        h = PolarWeightNorm(16, activation="relu")(inp)
        out = PolarWeightNorm(1)(h)
        model = keras.Model(inp, out)
        model.compile(optimizer=keras.optimizers.Adam(1e-2), loss="mse")
        hist = model.fit(x, y, epochs=3, batch_size=32, verbose=0)

        losses = hist.history["loss"]
        assert np.all(np.isfinite(losses))
        assert losses[-1] < losses[0]


def _float64_reference(layer, x):
    """Float64 NumPy transcription of the class docstring's forward formula.

    Independent of the code under test: it never calls ``polar_decode`` or
    ``_reconstruct_kernel``, so it cannot share their compute dtype. It reads only the
    layer's own weights.
    """
    angles = np.asarray(layer.angles.numpy(), dtype=np.float64)
    radius = np.asarray(layer.radius.numpy(), dtype=np.float64)
    sizes, m = [], angles.shape[1] + 1
    while m > 1:
        m //= 2
        sizes.append(m)
    levels = np.split(angles, np.cumsum(sizes)[:-1], axis=1)
    full = np.ones((angles.shape[0], 1))
    for psi in reversed(levels):
        # (r, psi) -> (r cos psi, r sin psi), each pair interleaved in place.
        full = np.stack([full * np.cos(psi), full * np.sin(psi)], axis=-1)
        full = full.reshape(angles.shape[0], -1)
    sliced = full[:, : x.shape[-1]]
    unit = sliced / (np.sqrt(np.sum(sliced ** 2, axis=-1, keepdims=True)) + layer.epsilon)
    out = x.astype(np.float64) @ (unit * radius[:, None]).T
    return out + np.asarray(layer.bias.numpy(), dtype=np.float64)


class TestPolarWeightNormPrecision:
    @pytest.mark.parametrize("fan_in,units", [(64, 8), (5, 6), (16, 8), (100, 32)])
    def test_the_float64_policy_matches_a_float64_reference(self, float64_policy, fan_in, units):
        """B10: under a float64 policy the forward pass runs in float64.

        Measured before the fix: 2.2e-7 to 1.0e-6 (the rebuild and matmul ran in
        float32). After it: about 1e-15.
        """
        x = np.random.default_rng(0).normal(size=(4, fan_in))
        layer = PolarWeightNorm(units, bias_initializer="random_normal")
        y = layer(x)
        assert keras.backend.standardize_dtype(y.dtype) == "float64"
        assert all(w.dtype == "float64" for w in layer.weights)
        err = float(np.max(np.abs(keras.ops.convert_to_numpy(y) - _float64_reference(layer, x))))
        assert err <= 1e-12, f"max|layer - float64 reference| = {err:.3e} (bound 1e-12)"

    @pytest.mark.parametrize("epsilon", [1e-12, 1e-6])
    def test_the_padding_cliff_gain_grows_as_one_over_the_slice_norm(self, epsilon):
        """A non-power-of-two fan_in renormalizes the slice with gain ``1/||slice||``.

        ``fan_in=5`` pads to ``d=8``. The angles put a share ``s`` of the direction in
        coordinate 0 and the rest in padding coordinate 5. The gradient of
        ``kernel[4, 0]`` with respect to the angles is ``sqrt(1 - s^2) / s``: it grows
        tenfold for every tenfold drop in ``s``, at the default ``epsilon`` and at
        ``1e-6`` alike. The kernel column keeps norm ``s / (s + epsilon)``, which is
        ``|radius|`` to rounding at the default, so the exact-norm property does not
        reveal the cliff. A floor or a padding-mass penalty is owner item O9.
        """
        gains = []
        for s in (1e-1, 1e-2, 1e-3, 1e-4):
            layer = PolarWeightNorm(1, use_bias=False, epsilon=epsilon)
            layer.build((None, 5))
            # Levels [4 | 2 | 1]: the top angle splits the halves, level-1 angle 2
            # sends the second half's mass to coordinate 5 (padding).
            angles = np.array([[0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0, np.arccos(s)]])
            layer.set_weights([np.ones((1,)), angles])
            one_hot = tf.constant(np.eye(5, dtype="float32")[4:5])
            with tf.GradientTape() as tape:
                y = layer(one_hot)[0, 0]
            grad = keras.ops.convert_to_numpy(tape.gradient(y, layer.angles))
            gains.append(float(np.linalg.norm(grad)))
            full = layer(tf.constant(np.eye(5, dtype="float32")))
            column = keras.ops.convert_to_numpy(full)[:, 0]
            np.testing.assert_allclose(np.linalg.norm(column), s / (s + epsilon), rtol=0, atol=1e-5)
        ratios = [b / a for a, b in zip(gains, gains[1:])]
        assert all(5.0 < r < 20.0 for r in ratios), f"gains {gains}, per-decade ratios {ratios}"


class TestPolarAngleLevels:
    def test_level_one_is_signed_and_later_levels_concentrate_at_pi_over_4(self):
        """PolarQuant Lemma 2 on a Gaussian draw: the relation, not the draw's digits.

        Level 1 pairs signed coordinates and spans ``[-pi, pi]``; every later level
        pairs magnitudes, lands in ``[0, pi / 2]``, centres on ``pi / 4`` and narrows
        level by level.
        """
        _, angles = polar_encode(keras.random.normal((4096, 64), seed=11))
        angles = ops.convert_to_numpy(angles).astype("float64")
        levels = np.split(angles, np.cumsum(_level_sizes(64))[:-1], axis=1)
        assert levels[0].min() < -1.0 and levels[0].max() > 1.0
        for level in levels[1:]:
            assert level.min() >= 0.0 and level.max() <= np.pi / 2
            assert abs(level.mean() - np.pi / 4) < 0.02
        stds = [level.std() for level in levels[1:]]
        assert all(b < a for a, b in zip(stds, stds[1:])), f"stds {stds}"


class TestPolarWeightNormInitMatchesDense:
    @pytest.mark.parametrize("fan_in,units", [(5, 4), (16, 6), (64, 8)])
    def test_a_float64_layer_reproduces_the_dense_kernel_of_the_same_seed(
        self, float64_policy, fan_in, units
    ):
        """The seed kernel is drawn in the variable dtype, like ``Dense``.

        Decision ``plan-2026-12-11T080448-328a5896/D-005``.
        """
        polar = PolarWeightNorm(
            units, kernel_initializer=keras.initializers.GlorotUniform(seed=7)
        )
        polar.build((None, fan_in))
        dense = keras.layers.Dense(
            units, kernel_initializer=keras.initializers.GlorotUniform(seed=7)
        )
        dense.build((None, fan_in))
        kernel = ops.convert_to_numpy(polar._reconstruct_kernel())
        assert kernel.dtype == np.float64
        np.testing.assert_allclose(kernel, ops.convert_to_numpy(dense.kernel), rtol=0, atol=1e-12)
