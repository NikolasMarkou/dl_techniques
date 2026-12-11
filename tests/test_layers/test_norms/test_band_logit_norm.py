"""
Comprehensive test suite for the BandLogitNorm layer.

BandLogitNorm contract (distinct from other band-family variants):
- Output L2 norm (NOT RMS norm) lies in [1 - max_band_width, 1].
- Pipeline: x_norm = x / ||x||_2; s = tanh(4 * band_param);
  scale = (1 - alpha) + alpha * (s + 1) / 2; output = x_norm * scale.
- ``band_param`` is the layer's one weight: a trainable scalar, shape ``()``,
  initialized to 0, so before training scale = 1 - alpha/2 at every axis and rank
  (owner items O5 and #19, plan-2026-12-11T133644-321957aa/D-009).
- This variant is designed for classification logits; on residual-stream
  contexts it is off-label (handled at the report-level, not in the layer).

Layout mirrors `test_band_rms.py` / `test_adaptive_band_rms.py` (Canonical-B).
"""

import os
import tempfile
from typing import Any, Dict

import keras
import numpy as np
import pytest
import tensorflow as tf
from keras import ops

from dl_techniques.layers.norms.band_logit_norm import BandLogitNorm
from dl_techniques.utils.logger import logger


# =============================================================================
# TestBandLogitNorm
# =============================================================================


class TestBandLogitNorm:
    """Comprehensive test suite for the BandLogitNorm layer."""

    # -------------------------------------------------------------------------
    # FIXTURES
    # -------------------------------------------------------------------------

    @pytest.fixture
    def input_tensor_2d(self) -> np.ndarray:
        np.random.seed(42)
        return np.random.randn(4, 64).astype(np.float32)

    @pytest.fixture
    def input_tensor_3d(self) -> np.ndarray:
        np.random.seed(42)
        return np.random.randn(4, 16, 32).astype(np.float32)

    @pytest.fixture
    def input_tensor_4d(self) -> np.ndarray:
        np.random.seed(42)
        return np.random.randn(2, 8, 8, 32).astype(np.float32)

    @pytest.fixture
    def default_params(self) -> Dict[str, Any]:
        return {"max_band_width": 0.01, "axis": -1, "epsilon": 1e-7}

    @pytest.fixture
    def custom_params(self) -> Dict[str, Any]:
        return {"max_band_width": 0.1, "axis": -1, "epsilon": 1e-6}

    # -------------------------------------------------------------------------
    # INITIALIZATION
    # -------------------------------------------------------------------------

    def test_initialization_defaults(self):
        layer = BandLogitNorm()
        # Default alpha is 0.01 (tighter than band_rms default 0.1).
        assert layer.max_band_width == 0.01
        assert layer.axis == -1
        assert layer.epsilon == 1e-7
        # The weight is created in build(); there is no inner sublayer.
        assert layer.band_param is None
        assert not hasattr(layer, "norm")

    def test_initialization_custom(self, custom_params):
        layer = BandLogitNorm(**custom_params)
        assert layer.max_band_width == custom_params["max_band_width"]
        assert layer.axis == custom_params["axis"]
        assert layer.epsilon == custom_params["epsilon"]

    @pytest.mark.parametrize("bad_alpha", [-0.1, 0.0, 1.0, 1.5])
    def test_invalid_max_band_width(self, bad_alpha):
        with pytest.raises(ValueError, match="max_band_width must be between 0 and 1"):
            BandLogitNorm(max_band_width=bad_alpha)

    @pytest.mark.parametrize("bad_eps", [-1.0, -1e-7, 0.0])
    def test_invalid_epsilon(self, bad_eps):
        with pytest.raises(ValueError, match="epsilon must be positive"):
            BandLogitNorm(epsilon=bad_eps)

    # -------------------------------------------------------------------------
    # BUILD / SUBLAYER CONTRACT
    # -------------------------------------------------------------------------

    @pytest.mark.parametrize("fixture", ["input_tensor_2d", "input_tensor_3d"])
    def test_build(self, fixture, request):
        layer = BandLogitNorm()
        _ = layer(request.getfixturevalue(fixture))
        assert layer.built is True
        assert layer.band_param is not None

    def test_the_only_weight_is_a_scalar_band_param(self, input_tensor_3d):
        """One trainable scalar ``band_param``, shape ``()``, initialized to 0.

        The parent held an inner ``LayerNormalization`` with ``gamma`` and ``beta``
        of shape ``(1,)`` at the trailing axis (owner item O5).
        """
        layer = BandLogitNorm(name="my_blogit")
        _ = layer(input_tensor_3d)
        assert [(w.path, tuple(w.shape), w.trainable) for w in layer.weights] == [
            ("my_blogit/band_param", (), True)
        ]
        assert float(keras.ops.convert_to_numpy(layer.band_param)) == 0.0

    # -------------------------------------------------------------------------
    # SHAPE PRESERVATION
    # -------------------------------------------------------------------------

    def test_output_shape_2d(self, input_tensor_2d):
        out = BandLogitNorm()(input_tensor_2d)
        assert tuple(out.shape) == input_tensor_2d.shape

    def test_output_shape_3d(self, input_tensor_3d):
        out = BandLogitNorm()(input_tensor_3d)
        assert tuple(out.shape) == input_tensor_3d.shape

    def test_output_shape_4d(self, input_tensor_4d):
        out = BandLogitNorm()(input_tensor_4d)
        assert tuple(out.shape) == input_tensor_4d.shape

    def test_compute_output_shape(self, input_tensor_3d):
        layer = BandLogitNorm()
        assert layer.compute_output_shape(input_tensor_3d.shape) == input_tensor_3d.shape

    # -------------------------------------------------------------------------
    # L2-NOT-RMS INVARIANT (critical test pinning the variant's contract)
    # -------------------------------------------------------------------------

    def test_l2_norm_in_band_not_rms(self, input_tensor_2d):
        """
        Critical: the variant constrains L2 norm to [1-alpha, 1], NOT RMS.
        At default init (gamma=1, beta=0): LN(singleton) = 0 → scale = 1 - alpha/2.
        L2(output) must equal 1 - alpha/2 within fp32 precision.
        """
        alpha = 0.1
        layer = BandLogitNorm(max_band_width=alpha, epsilon=1e-7)
        out = keras.ops.convert_to_numpy(layer(input_tensor_2d))
        l2 = np.sqrt(np.sum(out ** 2, axis=-1))
        expected_l2 = 1.0 - alpha / 2.0
        np.testing.assert_allclose(l2, expected_l2, atol=1e-5)
        # Cross-check: per-sample RMS is *not* in [1-alpha, 1] — it scales as ~ L2/sqrt(D).
        per_sample_rms = np.sqrt(np.mean(out ** 2, axis=-1))
        D = input_tensor_2d.shape[-1]
        expected_rms = expected_l2 / np.sqrt(D)
        np.testing.assert_allclose(per_sample_rms, expected_rms, rtol=1e-3, atol=1e-5)
        # And the RMS is NOT in [1-alpha, 1] for D > 1.
        assert np.all(per_sample_rms < (1.0 - alpha)), (
            f"For D={D}, RMS={per_sample_rms} must be << 1-alpha={1-alpha}; "
            f"if this assertion fires, the layer's L2-not-RMS invariant has silently "
            f"changed (someone may have swapped sum for mean)."
        )

    def test_l2_norm_in_band_after_training_band_param(self, input_tensor_2d):
        """
        After training ``band_param`` away from 0, L2 must still lie in [1 - alpha, 1].
        """
        alpha = 0.1
        layer = BandLogitNorm(max_band_width=alpha, epsilon=1e-7)
        _ = layer(input_tensor_2d)
        # Push band_param to a few extreme settings; the tanh keeps us in band.
        for value in (-5.0, 3.0, 50.0, -50.0):
            layer.band_param.assign(value)
            out = keras.ops.convert_to_numpy(layer(input_tensor_2d))
            l2 = np.sqrt(np.sum(out ** 2, axis=-1))
            assert np.all(l2 >= (1.0 - alpha) - 1e-4), (
                f"L2 below band at band_param={value}: min={l2.min()}"
            )
            assert np.all(l2 <= 1.0 + 1e-4), (
                f"L2 above band at band_param={value}: max={l2.max()}"
            )

    def test_dimension_dependence(self):
        """
        L2(output) ∈ [1-alpha, 1] regardless of D, but equivalent RMS scales as 1/sqrt(D).
        """
        alpha = 0.01
        for d in (4, 16, 256, 1024):
            np.random.seed(d)
            x = np.random.randn(4, d).astype(np.float32)
            out = keras.ops.convert_to_numpy(BandLogitNorm(max_band_width=alpha)(x))
            l2 = np.sqrt(np.sum(out ** 2, axis=-1))
            np.testing.assert_allclose(l2, 1.0 - alpha / 2.0, atol=1e-5)
            rms = np.sqrt(np.mean(out ** 2, axis=-1))
            np.testing.assert_allclose(
                rms, (1.0 - alpha / 2.0) / np.sqrt(d), rtol=1e-3, atol=1e-5
            )

    def test_tanh_saturation_at_extreme_band_param(self, input_tensor_2d):
        """
        Drive ``band_param`` to ±large values → tanh saturates →
        scale equals exactly the band endpoints (1 - alpha or 1).
        """
        alpha = 0.1
        layer = BandLogitNorm(max_band_width=alpha)
        _ = layer(input_tensor_2d)

        layer.band_param.assign(10.0)  # large positive
        out_high = keras.ops.convert_to_numpy(layer(input_tensor_2d))
        l2_high = np.sqrt(np.sum(out_high ** 2, axis=-1))
        # tanh(4 * 10) ~ +1 → scale = (1 + 1)/2 * alpha + (1 - alpha) = 1
        np.testing.assert_allclose(l2_high, 1.0, atol=1e-4)

        layer.band_param.assign(-10.0)  # large negative
        out_low = keras.ops.convert_to_numpy(layer(input_tensor_2d))
        l2_low = np.sqrt(np.sum(out_low ** 2, axis=-1))
        # tanh(-40) ~ -1 → scale = 0 * alpha + (1 - alpha) = 1 - alpha
        np.testing.assert_allclose(l2_low, 1.0 - alpha, atol=1e-4)

    # -------------------------------------------------------------------------
    # TRAINING / DETERMINISM
    # -------------------------------------------------------------------------

    def test_training_vs_inference(self, input_tensor_3d):
        layer = BandLogitNorm()
        train_out = keras.ops.convert_to_numpy(layer(input_tensor_3d, training=True))
        eval_out = keras.ops.convert_to_numpy(layer(input_tensor_3d, training=False))
        # The layer holds no training-dependent state → train and eval must match.
        np.testing.assert_allclose(train_out, eval_out, rtol=1e-6, atol=1e-7)

    def test_deterministic(self, input_tensor_2d):
        layer = BandLogitNorm()
        a = keras.ops.convert_to_numpy(layer(input_tensor_2d))
        b = keras.ops.convert_to_numpy(layer(input_tensor_2d))
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)

    # -------------------------------------------------------------------------
    # SERIALIZATION
    # -------------------------------------------------------------------------

    def test_get_config_completeness(self, custom_params):
        layer = BandLogitNorm(**custom_params)
        cfg = layer.get_config()
        for key in ("max_band_width", "axis", "epsilon"):
            assert key in cfg
        assert cfg["max_band_width"] == custom_params["max_band_width"]
        assert cfg["axis"] == custom_params["axis"]
        assert cfg["epsilon"] == custom_params["epsilon"]

    def test_from_config_explicit_method(self):
        """BandLogitNorm has an explicit from_config classmethod — verify it works."""
        original = BandLogitNorm(max_band_width=0.2, axis=-1, epsilon=1e-6)
        cfg = original.get_config()
        restored = BandLogitNorm.from_config(cfg)
        assert restored.max_band_width == original.max_band_width
        assert restored.axis == original.axis
        assert restored.epsilon == original.epsilon

    def test_serialization_cycle_2d(self, input_tensor_2d):
        original = BandLogitNorm(max_band_width=0.1, epsilon=1e-7)
        out_before = keras.ops.convert_to_numpy(original(input_tensor_2d))

        cfg = original.get_config()
        restored = BandLogitNorm.from_config(cfg)
        out_after = keras.ops.convert_to_numpy(restored(input_tensor_2d))
        np.testing.assert_allclose(out_before, out_after, rtol=1e-5, atol=1e-6)

    def test_serialization_cycle_3d(self, input_tensor_3d):
        original = BandLogitNorm(max_band_width=0.05, epsilon=1e-7)
        out_before = keras.ops.convert_to_numpy(original(input_tensor_3d))

        cfg = original.get_config()
        restored = BandLogitNorm.from_config(cfg)
        out_after = keras.ops.convert_to_numpy(restored(input_tensor_3d))
        np.testing.assert_allclose(out_before, out_after, rtol=1e-5, atol=1e-6)

    def test_save_load_keras_format(self, input_tensor_2d):
        inputs = keras.Input(shape=input_tensor_2d.shape[1:])
        outputs = BandLogitNorm(max_band_width=0.1)(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)
        original = keras.ops.convert_to_numpy(model(input_tensor_2d, training=False))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "band_logit_norm.keras")
            model.save(path)
            loaded = keras.models.load_model(path)
            reloaded = keras.ops.convert_to_numpy(loaded(input_tensor_2d, training=False))
        np.testing.assert_allclose(original, reloaded, rtol=1e-6, atol=1e-7)

    def test_save_load_weights(self, input_tensor_2d):
        inputs = keras.Input(shape=input_tensor_2d.shape[1:])
        outputs = BandLogitNorm(max_band_width=0.1)(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)
        before = keras.ops.convert_to_numpy(model(input_tensor_2d, training=False))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "blogit.weights.h5")
            model.save_weights(path)
            model.load_weights(path)
            after = keras.ops.convert_to_numpy(model(input_tensor_2d, training=False))
        np.testing.assert_allclose(before, after, rtol=1e-6, atol=1e-7)

    # -------------------------------------------------------------------------
    # GRADIENT FLOW
    # -------------------------------------------------------------------------

    def test_gradient_flow_into_band_param(self, input_tensor_2d):
        """
        Gradient must flow into ``band_param`` — the only trainable weight of the
        variant.
        """
        layer = BandLogitNorm(max_band_width=0.1)
        x = tf.constant(input_tensor_2d)
        with tf.GradientTape() as tape:
            out = layer(x, training=True)
            loss = ops.mean(out ** 2)
        grads = tape.gradient(loss, layer.trainable_variables)
        assert len(grads) == 1  # band_param
        for g in grads:
            assert g is not None
            assert not bool(keras.ops.any(keras.ops.isnan(g)))

    def test_gradient_flow_through_input(self, input_tensor_2d):
        layer = BandLogitNorm(max_band_width=0.1)
        var_x = tf.Variable(input_tensor_2d)
        with tf.GradientTape() as tape:
            out = layer(var_x, training=True)
            loss = ops.mean(out)
        g = tape.gradient(loss, var_x)
        assert g is not None
        assert not bool(keras.ops.any(keras.ops.isnan(g)))

    def test_band_param_trains(self, input_tensor_2d):
        """One SGD step must change ``band_param`` away from 0."""
        layer = BandLogitNorm(max_band_width=0.1)
        _ = layer(input_tensor_2d)
        initial = float(keras.ops.convert_to_numpy(layer.band_param))
        optimizer = keras.optimizers.SGD(learning_rate=0.5)
        with tf.GradientTape() as tape:
            out = layer(input_tensor_2d, training=True)
            # Loss biased to one side of the band so band_param moves.
            loss = ops.mean((out - 1.0) ** 2)
        grads = tape.gradient(loss, layer.trainable_variables)
        optimizer.apply_gradients(zip(grads, layer.trainable_variables))
        updated = float(keras.ops.convert_to_numpy(layer.band_param))
        assert updated != initial

    # -------------------------------------------------------------------------
    # MIXED PRECISION
    # -------------------------------------------------------------------------

    def test_mixed_precision_compatibility(self, input_tensor_2d):
        """
        BandLogitNorm has NO internal fp32 cast (unlike BandRMSNorm). Verify
        forward + backward complete without NaN under mixed_float16 policy.
        """
        original_policy = keras.mixed_precision.global_policy()
        keras.mixed_precision.set_global_policy("mixed_float16")
        try:
            layer = BandLogitNorm(max_band_width=0.1, epsilon=1e-5)
            x_fp16 = tf.cast(input_tensor_2d, tf.float16)
            out = layer(x_fp16)
            # Output dtype follows the global policy's compute dtype.
            assert not bool(keras.ops.any(keras.ops.isnan(out)))
            assert bool(keras.ops.all(keras.ops.isfinite(out)))

            with tf.GradientTape() as tape:
                tape.watch(x_fp16)
                out = layer(x_fp16, training=True)
                loss = ops.mean(ops.cast(out, "float32") ** 2)
            grads = tape.gradient(loss, layer.trainable_variables)
            for g in grads:
                assert g is not None
                assert not bool(keras.ops.any(keras.ops.isnan(g)))
        finally:
            keras.mixed_precision.set_global_policy(original_policy)

    # -------------------------------------------------------------------------
    # NUMERICS / EDGE INPUTS
    # -------------------------------------------------------------------------

    def test_zero_input(self):
        """
        All-zero input is well-defined because of the epsilon floor:
        x_sum_squared = max(0, eps) → x_length = sqrt(eps) → x_normalized = 0/sqrt(eps) = 0.
        """
        layer = BandLogitNorm(max_band_width=0.1, epsilon=1e-6)
        out = keras.ops.convert_to_numpy(layer(tf.zeros((2, 8), dtype=tf.float32)))
        assert not np.any(np.isnan(out))
        # x_normalized = 0 → output = 0 * scale = 0
        np.testing.assert_allclose(out, 0.0, atol=1e-5)

    def test_extreme_input_magnitudes_l2_stays_in_band(self):
        """
        Inputs spanning ~7 orders of magnitude must still produce L2 ∈ [1-alpha, 1].
        """
        alpha = 0.01
        rows = []
        for i in range(8):
            np.random.seed(i)
            rows.append((np.random.randn(32) * 10 ** i).astype(np.float32))
        x = np.stack(rows)
        out = keras.ops.convert_to_numpy(BandLogitNorm(max_band_width=alpha)(x))
        l2 = np.sqrt(np.sum(out ** 2, axis=-1))
        assert np.all(l2 >= 1.0 - alpha - 1e-4)
        assert np.all(l2 <= 1.0 + 1e-4)

    def test_constant_input(self):
        """Constant non-zero input: x_norm = (1/sqrt(D), ..., 1/sqrt(D)) * sign."""
        layer = BandLogitNorm(max_band_width=0.1, epsilon=1e-7)
        x = tf.constant(np.full((2, 16), 5.0, dtype=np.float32))
        out = keras.ops.convert_to_numpy(layer(x))
        l2 = np.sqrt(np.sum(out ** 2, axis=-1))
        # band_init → tanh(0) → scale = 0.95
        np.testing.assert_allclose(l2, 0.95, atol=1e-4)


# =============================================================================
# TestBandLogitNormIntegration
# =============================================================================


class TestBandLogitNormIntegration:
    """Model-integration tests for BandLogitNorm."""

    def test_logit_layer_integration(self):
        """
        Designed-for use case: `Dense → BandLogitNorm → softmax`.
        Softmax must not underflow; class probabilities must be finite and sum to 1.
        """
        num_classes = 10
        inputs = keras.Input(shape=(32,))
        x = keras.layers.Dense(num_classes)(inputs)
        x = BandLogitNorm(max_band_width=0.1)(x)
        outputs = keras.layers.Softmax()(x)
        model = keras.Model(inputs=inputs, outputs=outputs)

        x_data = tf.random.normal((16, 32))
        probs = keras.ops.convert_to_numpy(model(x_data))
        assert probs.shape == (16, num_classes)
        assert np.all(np.isfinite(probs))
        np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-5)
        # No class probability is exactly 0 (would mean log-softmax underflow).
        assert np.all(probs > 1e-9)

    def test_train_one_step_classification(self):
        inputs = keras.Input(shape=(32,))
        x = keras.layers.Dense(10)(inputs)
        x = BandLogitNorm(max_band_width=0.1)(x)
        outputs = keras.layers.Softmax()(x)
        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        x_train = tf.random.normal((64, 32))
        y_train = tf.random.uniform((64,), 0, 10, dtype=tf.int32)
        hist = model.fit(x_train, y_train, epochs=2, batch_size=16, verbose=0)
        assert len(hist.history["loss"]) == 2
        assert np.isfinite(hist.history["loss"][-1])


# =============================================================================
# TestBandLogitNormEdgeCases
# =============================================================================


class TestBandLogitNormEdgeCases:
    """Edge cases and corner inputs."""

    def test_dynamic_batch_size(self):
        inputs = keras.Input(shape=(10,))
        outputs = BandLogitNorm(max_band_width=0.1)(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)
        for bs in (1, 4, 17, 32):
            x = tf.random.normal((bs, 10))
            y = model(x)
            assert int(y.shape[0]) == bs

    def test_single_class_logit_layer(self):
        """D=1 is a degenerate but legal input."""
        layer = BandLogitNorm(max_band_width=0.1)
        x = tf.constant([[3.0], [-2.0], [0.5]], dtype=tf.float32)
        out = keras.ops.convert_to_numpy(layer(x))
        # x_norm = sign(x); scale = 0.95; output = ±0.95
        np.testing.assert_allclose(np.abs(out), 0.95, atol=1e-4)
        assert out[0, 0] > 0
        assert out[1, 0] < 0


def _reference(x: np.ndarray, axis, max_band_width: float, band_param: float,
               epsilon: float = 1e-7) -> np.ndarray:
    """Float64 reference of the documented formula."""
    x = x.astype(np.float64)
    length = np.sqrt(np.maximum(np.sum(x * x, axis=axis, keepdims=True), epsilon))
    scale = (1.0 - max_band_width) + max_band_width * (np.tanh(4.0 * band_param) + 1.0) / 2.0
    return x / length * scale


class TestTheBandScaleIsOneScalarAtEveryAxisAndRank:
    """O5 and #19: the scale is ``(1 - w) + w * (tanh(4 * band_param) + 1) / 2``.

    The parent computed it through an inner ``LayerNormalization`` on the L2-length
    tensor: one trained scalar at the trailing axis only up to float32 cancellation
    (measured 2.5e-4 relative at input RMS 1, 3.8e-3 at RMS 30), an input-adaptive
    scale at a non-trailing axis (row norms spread 0.5 across a band of 0.5), and a
    ``InvalidArgumentError`` when ``axis=1`` met a second input rank.
    """

    @pytest.mark.parametrize("rms", [1.0, 3.0, 30.0])
    def test_the_output_matches_the_float64_formula(self, rms):
        x = (np.random.default_rng(7).standard_normal((16, 64)) * rms).astype("float32")
        layer = BandLogitNorm(max_band_width=0.5)
        layer.build(x.shape)
        layer.band_param.assign(0.3)
        out = keras.ops.convert_to_numpy(layer(x)).astype(np.float64)
        ref = _reference(x, -1, 0.5, 0.3)
        rel = np.abs(out - ref).max() / np.abs(ref).max()
        # float32 rounding of a handful of ops; the parent was off by 2.5e-4..3.8e-3.
        assert rel < 1e-6, f"max relative error {rel:.3e} at input RMS {rms}"

    @pytest.mark.parametrize(
        "axis,shape",
        [(-1, (3, 5, 8)), (1, (3, 5, 8)), ((1, 2), (2, 4, 4, 8))],
        ids=["trailing", "axis1", "tuple_1_2"],
    )
    def test_every_row_norm_is_the_scale(self, axis, shape):
        """Every vector along ``axis`` comes out with L2 norm equal to the scale.

        First at initialization (the band midpoint 0.75), then with a trained
        ``band_param``.
        """
        x = np.random.default_rng(0).standard_normal(shape).astype("float32")
        layer = BandLogitNorm(max_band_width=0.5, axis=axis)
        for value in (None, -0.2):
            if value is not None:
                layer.band_param.assign(value)
            b = 0.0 if value is None else value
            out = keras.ops.convert_to_numpy(layer(x)).astype(np.float64)
            norms = np.sqrt(np.sum(out ** 2, axis=axis))
            scale = 0.5 + 0.5 * (np.tanh(4.0 * b) + 1.0) / 2.0
            np.testing.assert_allclose(norms, scale, rtol=1e-6)
            np.testing.assert_allclose(out, _reference(x, axis, 0.5, b), rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("axis", [1, -1])
    def test_a_layer_built_at_rank_2_runs_at_rank_3(self, axis):
        """#19: the weight does not depend on the input shape, so a second rank works."""
        layer = BandLogitNorm(max_band_width=0.5, axis=axis)
        layer(np.ones((4, 10), "float32"))
        x = np.random.default_rng(1).standard_normal((4, 5, 10)).astype("float32")
        out = keras.ops.convert_to_numpy(layer(x))
        assert out.shape == x.shape
        np.testing.assert_allclose(out, _reference(x, axis, 0.5, 0.0), rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("axis", [-1, 1, (1, 2)], ids=["trailing", "axis1", "tuple_1_2"])
    def test_a_trained_band_param_survives_a_keras_round_trip(self, axis):
        x = np.random.default_rng(3).standard_normal((2, 4, 4, 8)).astype("float32")
        inputs = keras.Input(shape=x.shape[1:])
        layer = BandLogitNorm(max_band_width=0.3, axis=axis, name="bl")
        model = keras.Model(inputs, layer(inputs))
        layer.band_param.assign(0.7)
        before = keras.ops.convert_to_numpy(model(x))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "band_logit_norm.keras")
            model.save(path)
            loaded = keras.models.load_model(path)
        restored = loaded.get_layer("bl")
        assert float(keras.ops.convert_to_numpy(restored.band_param)) == pytest.approx(0.7)
        assert restored.get_config()["axis"] == (list(axis) if isinstance(axis, tuple) else axis)
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(loaded(x)), before)

    def test_an_archive_with_the_inner_layer_weights_is_refused(self):
        """No load shim: the parent's ``<name>_layer_norm`` weights do not load.

        The stand-in below writes the parent's weights-file layout (an outer layer
        with no own variables and an inner ``LayerNormalization`` attribute ``norm``
        holding ``gamma`` and ``beta``); scratch_step6/old_layout.py measured its
        h5 key list equal to a real parent archive's.
        """

        class BandLogitNormParentLayout(keras.layers.Layer):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.norm = keras.layers.LayerNormalization(
                    axis=-1, name=f"{self.name}_layer_norm")

            def build(self, input_shape):
                self.norm.build(list(input_shape[:-1]) + [1])
                super().build(input_shape)

            def call(self, inputs):
                return inputs

        BandLogitNormParentLayout.__name__ = "BandLogitNorm"  # same weight path

        def model_with(layer):
            inputs = keras.Input(shape=(8,))
            return keras.Model(inputs, layer(inputs))

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "parent_layout.weights.h5")
            model_with(BandLogitNormParentLayout(name="bl")).save_weights(path)
            with pytest.raises(ValueError, match="expected 1 variables, but received 0"):
                model_with(BandLogitNorm(name="bl")).load_weights(path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
