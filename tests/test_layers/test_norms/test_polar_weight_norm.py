"""Tests for PolarWeightNorm layer and the recursive polar transform."""

import os
import tempfile

import keras
import numpy as np
import pytest
import tensorflow as tf
from keras import ops

from dl_techniques.layers.norms import polar_weight_norm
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
    def test_the_slice_gain_stays_bounded_as_the_slice_mass_shrinks(self, epsilon):
        """Owner item O9: no conditioning cliff at a non-power-of-two fan_in.

        ``fan_in=5`` pads to ``d=8``. The angles put a share ``s`` of the direction in
        coordinate 0 and aim level-1 angle 2 at padding coordinate 5, which is a
        forced node and therefore decodes as ``(1, 0)``. Before the fix the padding
        took the mass and the gradient of ``kernel[4, 0]`` grew tenfold per decade
        of ``s`` (measured 9.95e0 at ``s=1e-1`` to 9.70e5 at ``s=1e-6``). Now the
        slice keeps unit norm and the gradient is ``s``, bounded by 1.
        """
        for s in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            layer = PolarWeightNorm(1, use_bias=False, epsilon=epsilon)
            layer.build((None, 5))
            angles = np.array([[0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0, np.arccos(s)]])
            layer.set_weights([np.ones((1,)), angles])
            one_hot = tf.constant(np.eye(5, dtype="float32")[4:5])
            with tf.GradientTape() as tape:
                y = layer(one_hot)[0, 0]
            grad = keras.ops.convert_to_numpy(tape.gradient(y, layer.angles))
            assert np.linalg.norm(grad) <= 1.0, f"s={s}: gradient norm {np.linalg.norm(grad):.3e}"
            identity = tf.constant(np.eye(5, dtype="float32"))
            column = keras.ops.convert_to_numpy(layer(identity))[:, 0]
            np.testing.assert_allclose(np.linalg.norm(column), 1.0, rtol=0, atol=1e-5)


def _no_forced_nodes(d, fan_in):
    """The tree rule before owner item O9: no node is forced, padding is reachable."""
    return [None] * len(_level_sizes(d))


class TestThePaddingIsUnreachable:
    """Owner item O9: a node whose sin child covers only padding decodes as ``(1, 0)``."""

    @pytest.mark.parametrize("fan_in", [5, 17, 33, 100])
    def test_the_decoded_slice_has_unit_norm_for_any_angles(self, fan_in):
        d = _next_power_of_two(fan_in)
        angles = np.random.default_rng(fan_in).uniform(-np.pi, np.pi, size=(64, d - 1))
        ones = np.ones((64, 1), "float32")
        decoded = polar_decode(ones, angles.astype("float32"), fan_in=fan_in)
        full = keras.ops.convert_to_numpy(decoded)
        assert np.all(full[:, fan_in:] == 0.0)
        norms = np.linalg.norm(full[:, :fan_in], axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=0, atol=1e-6)

    @pytest.mark.parametrize("fan_in", [3, 5, 17, 33, 100])
    def test_decode_inverts_encode_on_the_first_fan_in_coordinates(self, fan_in):
        """Coordinates from ``fan_in`` on are padding: ignored by encode, zero after decode."""
        d = _next_power_of_two(fan_in)
        x = np.random.default_rng(fan_in).normal(size=(11, d)).astype("float32")
        radius, angles = polar_encode(keras.ops.convert_to_tensor(x), fan_in=fan_in)
        recon = keras.ops.convert_to_numpy(polar_decode(radius, angles, fan_in=fan_in))
        np.testing.assert_allclose(recon[:, :fan_in], x[:, :fan_in], rtol=0, atol=1e-5)
        assert np.all(recon[:, fan_in:] == 0.0)

    def test_the_slice_keeps_unit_norm_through_training(self):
        """300 Adam steps at ``fan_in=5`` from perturbed angles: ``||slice||`` stays 1.

        Before the fix the minimum drifted below 1 (0.9933 from the unperturbed init).
        The perturbation moves the forced angles off 0, where their gradient would
        otherwise be exactly zero and hide a decode that ignores the forced nodes.
        """
        rng = np.random.default_rng(0)
        x = rng.normal(size=(256, 5)).astype("float32")
        y = rng.normal(size=(256, 8)).astype("float32")
        keras.utils.set_random_seed(0)
        layer = PolarWeightNorm(8, use_bias=False)
        layer(x[:1])
        noise = rng.normal(scale=0.3, size=layer.angles.shape).astype("float32")
        layer.angles.assign(keras.ops.convert_to_numpy(layer.angles) + noise)
        optimizer = keras.optimizers.Adam(0.05)
        for _ in range(300):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((layer(x) - y) ** 2)
            grads = tape.gradient(loss, layer.trainable_variables)
            optimizer.apply_gradients(zip(grads, layer.trainable_variables))
        full = keras.ops.convert_to_numpy(
            polar_decode(np.ones((8, 1), "float32"), layer.angles, fan_in=5)
        )
        np.testing.assert_allclose(np.linalg.norm(full[:, :5], axis=1), 1.0, rtol=0, atol=1e-6)

    @pytest.mark.parametrize("fan_in", [5, 8, 17, 64])
    def test_a_fresh_layer_is_bit_identical_to_the_rule_without_forced_nodes(
        self, fan_in, monkeypatch
    ):
        """At init the forced nodes change no output bit; at a power of two, no angle either."""
        x = np.random.default_rng(fan_in).normal(size=(4, fan_in)).astype("float32")

        def fresh():
            layer = PolarWeightNorm(6, kernel_initializer=keras.initializers.GlorotUniform(seed=3))
            layer.build((None, fan_in))
            return layer

        forced = fresh()
        with monkeypatch.context() as patch:
            patch.setattr(polar_weight_norm, "_forced_nodes", _no_forced_nodes)
            plain = fresh()
            plain_out = keras.ops.convert_to_numpy(plain(x))
        forced_out = keras.ops.convert_to_numpy(forced(x))
        np.testing.assert_array_equal(forced_out.view(np.uint32), plain_out.view(np.uint32))
        if fan_in == _next_power_of_two(fan_in):
            forced_angles = keras.ops.convert_to_numpy(forced.angles)
            plain_angles = keras.ops.convert_to_numpy(plain.angles)
            np.testing.assert_array_equal(
                forced_angles.view(np.uint32), plain_angles.view(np.uint32)
            )

    @pytest.mark.parametrize("fan_in", [8, 64])
    def test_a_power_of_two_output_is_bit_identical_for_any_angles(self, fan_in, monkeypatch):
        x = np.random.default_rng(fan_in).normal(size=(4, fan_in)).astype("float32")
        layer = PolarWeightNorm(6)
        layer.build((None, fan_in))
        noise = np.random.default_rng(1).normal(scale=0.3, size=layer.angles.shape)
        layer.angles.assign(keras.ops.convert_to_numpy(layer.angles) + noise.astype("float32"))
        forced_out = keras.ops.convert_to_numpy(layer(x))
        with monkeypatch.context() as patch:
            patch.setattr(polar_weight_norm, "_forced_nodes", _no_forced_nodes)
            plain_out = keras.ops.convert_to_numpy(layer(x))
        np.testing.assert_array_equal(forced_out.view(np.uint32), plain_out.view(np.uint32))

    def test_the_forced_nodes_of_fan_in_5(self):
        masks = polar_weight_norm._forced_nodes(8, 5)
        assert [m.astype(int).tolist() for m in masks[:2]] == [[0, 0, 1, 0], [0, 1]]
        assert masks[2] is None
        assert polar_weight_norm._forced_nodes(8, 8) == [None, None, None]

    @pytest.mark.parametrize("fan_in,error", [(0, ValueError), (9, ValueError),
                                              (5.0, TypeError), (True, TypeError)])
    def test_a_bad_fan_in_is_refused(self, fan_in, error):
        with pytest.raises(error, match="fan_in must be"):
            polar_decode(np.ones((1, 1), "float32"), np.zeros((1, 7), "float32"), fan_in=fan_in)

    def test_a_parent_of_a_forced_node_takes_the_sign_of_the_passed_up_coordinate(self):
        """The angle range property that changes: level >= 2 is no longer within ``[0, pi/2]``.

        At ``fan_in=5`` coordinate 4 passes up through two forced nodes (angle 0) as a
        signed value, so the top angle is ``atan2(x4, ||x[:4]||)`` in ``[-pi/2, pi/2]``.
        """
        x = keras.random.normal((4096, 8), seed=11)
        _, angles = polar_encode(x, fan_in=5)
        angles = keras.ops.convert_to_numpy(angles)
        assert np.all(angles[:, [2, 5]] == 0.0)
        top = angles[:, -1]
        assert top.min() < 0.0 and top.min() >= -np.pi / 2 and top.max() <= np.pi / 2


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
