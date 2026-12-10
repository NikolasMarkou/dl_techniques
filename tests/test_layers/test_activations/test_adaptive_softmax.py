"""
Test suite for AdaptiveTemperatureSoftmax, the form of arXiv 2410.01104 (Figure 4).

The layer multiplies the logits by an inverse temperature
``beta = max(polyval(coeffs, H), 1)`` wherever the Shannon entropy ``H`` of the plain
softmax exceeds ``entropy_threshold`` (0.5), coefficients highest degree first. Every
formula assertion below is made against an independent float64 numpy transcription
(``_reference``, which uses ``numpy.polyval``, not the layer's Horner loop), on logits
built to have a chosen entropy, so no test reads its expected value out of the layer.
"""

import logging
import os
import tempfile
from typing import Any, Dict, Tuple

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.activations.adaptive_softmax import AdaptiveTemperatureSoftmax
from dl_techniques.layers.activations.common import dtype_name
from tests.optimizer_state import build_optimizer_state

#: The coefficients printed in the reference listing, highest degree first.
PAPER_COEFFS = [-0.037, 0.481, -2.3, 4.917, -1.791]


# ---------------------------------------------------------------------
# independent reference
# ---------------------------------------------------------------------


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _entropy(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Exact Shannon entropy ``-sum(p log p)`` of ``softmax(z)`` in float64, class axis kept.

    No clip and no additive constant: the review of this plan measured a clip to
    ``[1e-7, 1 - 1e-7]`` adding 1.6e-6 nats per tiny class (0.2 at 128000 classes). A lane
    with probability 0 (a ``-inf`` logit, or an underflow) contributes exactly 0.
    """
    z = z.astype(np.float64)
    shifted = z - z.max(axis=axis, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    p = np.exp(log_p)
    terms = np.where(p > 0.0, p * np.where(p > 0.0, log_p, 0.0), 0.0)
    return -terms.sum(axis=axis, keepdims=True)


def _reference(
        logits: np.ndarray,
        entropy_threshold: float = 0.5,
        coeffs=PAPER_COEFFS,
        max_beta=None,
        axis: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float64 transcription of the reference: ``(probabilities, entropy, beta)``.

    Written from the paper's listing: softmax, the exact Shannon entropy of the
    probabilities (``_entropy``: no clip, so it shares nothing with the layer),
    ``beta = max(polyval(coeffs, H), 1)`` where ``H > entropy_threshold`` and 1
    elsewhere, an optional cap, then ``softmax(logits * beta)``. ``numpy.polyval``
    takes the highest degree first, as the reference does.
    """
    z = logits.astype(np.float64)
    entropy = _entropy(z, axis)
    beta = np.where(
        entropy > entropy_threshold, np.maximum(np.polyval(coeffs, entropy), 1.0), 1.0
    )
    if max_beta is not None:
        beta = np.minimum(beta, max_beta)
    return _softmax(z * beta, axis), entropy, beta


def _logits_with_entropy(target: float, classes: int, shape: float = 1.0) -> np.ndarray:
    """One float32 row of logits whose softmax has Shannon entropy ``target`` nats.

    ``softmax(-t * linspace(0, 1, C) ** shape)`` falls monotonically from ``log C`` (t = 0)
    to 0 as ``t`` grows (the maximum is lane 0), so a float64 bisection on ``t`` hits any
    entropy below ``log C``. The entropy is the exact one of ``_entropy`` taken on the
    float32-ROUNDED logits, which is what the layer sees. ``shape=1`` needs ``t`` near
    1.4e5 for 0.976 nats at 128000 classes, where a float32 logit has a spacing of 0.016
    and ``logits * beta`` rounds visibly; a ``shape`` of 0.25 reaches the same entropy at
    ``t`` near 58, where the spacing is 4e-6.
    """
    assert target < np.log(classes), (target, classes)
    base = np.linspace(0.0, 1.0, classes) ** shape

    def entropy(t: float) -> float:
        return float(_entropy((-t * base).astype("float32"))[0])

    low, high = 0.0, 1e9
    for _ in range(200):
        mid = 0.5 * (low + high)
        if entropy(mid) > target:
            low = mid
        else:
            high = mid
    return (-0.5 * (low + high) * base).astype("float32")[None, :]


def _run(layer: keras.layers.Layer, x: np.ndarray) -> np.ndarray:
    return keras.ops.convert_to_numpy(layer(keras.ops.convert_to_tensor(x)))


# ---------------------------------------------------------------------
# the layer as a layer
# ---------------------------------------------------------------------


class TestAdaptiveTemperatureSoftmax:
    """Construction, shapes, serialization and the generic layer contract."""

    @pytest.fixture
    def layer_config(self) -> Dict[str, Any]:
        """Standard configuration for testing."""
        return {'entropy_threshold': 0.5}

    @pytest.fixture
    def sample_input_2d(self) -> keras.KerasTensor:
        """Sample 2D input for basic testing."""
        return keras.random.normal(shape=(4, 10))

    @pytest.fixture
    def sample_input_3d(self) -> keras.KerasTensor:
        """Sample 3D input for sequence testing."""
        return keras.random.normal(shape=(2, 8, 16))

    @pytest.fixture
    def large_input(self) -> keras.KerasTensor:
        """Large input to test dispersion effects."""
        return keras.random.normal(shape=(3, 512))

    def test_initialization(self, layer_config):
        """Test layer initialization with valid parameters."""
        layer = AdaptiveTemperatureSoftmax(**layer_config)

        assert layer.entropy_threshold == layer_config['entropy_threshold']
        assert layer.max_beta is None
        assert layer.axis == -1
        assert layer.stop_temperature_gradient is False
        assert not layer.built
        assert len(layer.polynomial_coeffs) == 5

    def test_initialization_defaults(self):
        """The defaults are the paper's: threshold 0.5, the Figure 4 coefficients."""
        layer = AdaptiveTemperatureSoftmax()

        assert layer.entropy_threshold == 0.5
        assert layer.polynomial_coeffs == PAPER_COEFFS

    def test_the_removed_arguments_are_refused(self):
        """``min_temp``, ``max_temp``, ``eps`` and ``epsilon`` are gone, with no deprecated spelling.

        ``epsilon`` clipped the probabilities before the entropy and inflated it by 1.6e-6 per
        tiny class; the entropy is exact now, so it has no role (D-039).
        """
        for removed in (
                {'min_temp': 0.1}, {'max_temp': 1.0}, {'eps': 1e-7}, {'epsilon': 1e-7},
        ):
            with pytest.raises(ValueError, match="Unrecognized keyword arguments"):
                AdaptiveTemperatureSoftmax(**removed)

    def test_forward_pass_2d(self, layer_config, sample_input_2d):
        """Test forward pass and building with 2D input."""
        layer = AdaptiveTemperatureSoftmax(**layer_config)

        output = layer(sample_input_2d)

        assert layer.built
        assert output.shape == sample_input_2d.shape

        output_np = keras.ops.convert_to_numpy(output)
        assert np.all(output_np >= 0), "All probabilities should be non-negative"
        assert np.all(output_np <= 1), "All probabilities should be <= 1"

        prob_sums = np.sum(output_np, axis=-1)
        np.testing.assert_allclose(
            prob_sums, np.ones_like(prob_sums), rtol=1e-6, atol=1e-6,
            err_msg="Probabilities should sum to 1.0"
        )

    def test_forward_pass_3d(self, layer_config, sample_input_3d):
        """Test forward pass with 3D input (sequences)."""
        layer = AdaptiveTemperatureSoftmax(**layer_config)

        output = layer(sample_input_3d)

        assert output.shape == sample_input_3d.shape

        output_np = keras.ops.convert_to_numpy(output)
        prob_sums = np.sum(output_np, axis=-1)
        np.testing.assert_allclose(
            prob_sums, np.ones_like(prob_sums), rtol=1e-6, atol=1e-6,
            err_msg="3D probabilities should sum to 1.0"
        )

    def test_serialization_cycle(self, layer_config, sample_input_2d):
        """CRITICAL TEST: Full serialization cycle."""
        inputs = keras.Input(shape=sample_input_2d.shape[1:])
        outputs = AdaptiveTemperatureSoftmax(**layer_config)(inputs)
        model = keras.Model(inputs, outputs)

        original_pred = model(sample_input_2d)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.keras')
            model.save(filepath)

            loaded_model = keras.models.load_model(filepath)
            loaded_pred = loaded_model(sample_input_2d)

            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(original_pred),
                keras.ops.convert_to_numpy(loaded_pred),
                rtol=1e-6, atol=1e-6,
                err_msg="Predictions differ after serialization"
            )

    def test_config_completeness(self, layer_config):
        """Test that get_config contains every ``__init__`` parameter."""
        layer = AdaptiveTemperatureSoftmax(**layer_config)
        config = layer.get_config()

        for key in ('entropy_threshold', 'polynomial_coeffs', 'max_beta',
                    'axis', 'stop_temperature_gradient'):
            assert key in config, f"Missing {key} in get_config()"
        for key, value in layer_config.items():
            assert config[key] == value, f"Config mismatch for {key}"
        for removed in ('min_temp', 'max_temp', 'eps', 'epsilon'):
            assert removed not in config

    def test_config_reconstruction(self):
        """``from_config(get_config())`` restores every non-default value."""
        original = AdaptiveTemperatureSoftmax(
            entropy_threshold=0.7, polynomial_coeffs=[1.0, 2.0],
            max_beta=3.0, axis=1, stop_temperature_gradient=True,
        )
        rebuilt = AdaptiveTemperatureSoftmax.from_config(original.get_config())

        assert rebuilt.get_config() == original.get_config()
        assert rebuilt.max_beta == 3.0 and rebuilt.axis == 1
        assert rebuilt.stop_temperature_gradient is True

    def test_gradients_flow(self, layer_config, sample_input_2d):
        """Test gradient computation - layer should be differentiable."""
        layer = AdaptiveTemperatureSoftmax(**layer_config)

        tf_input = tf.convert_to_tensor(keras.ops.convert_to_numpy(sample_input_2d))

        with tf.GradientTape() as tape:
            tape.watch(tf_input)
            output = layer(tf_input)
            loss = tf.reduce_mean(tf.square(output))

        gradients = tape.gradient(loss, tf_input)

        assert gradients is not None, "Gradients should not be None"
        gradients_np = gradients.numpy()
        assert np.all(np.isfinite(gradients_np)), "All gradients should be finite"
        assert np.any(gradients_np != 0), "At least some gradients should be non-zero"

    @pytest.mark.parametrize("training", [True, False, None])
    def test_training_modes(self, layer_config, sample_input_2d, training):
        """Output is valid regardless of the training flag."""
        layer = AdaptiveTemperatureSoftmax(**layer_config)

        output = layer(sample_input_2d, training=training)

        assert output.shape == sample_input_2d.shape
        output_np = keras.ops.convert_to_numpy(output)
        prob_sums = np.sum(output_np, axis=-1)
        np.testing.assert_allclose(
            prob_sums, np.ones_like(prob_sums), rtol=1e-6, atol=1e-6,
            err_msg=f"Probabilities should sum to 1.0 in training={training} mode"
        )

    def test_deterministic_behavior(self, layer_config, sample_input_2d):
        """Same input, same output."""
        layer = AdaptiveTemperatureSoftmax(**layer_config)

        output1 = layer(sample_input_2d)
        output2 = layer(sample_input_2d)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output1),
            keras.ops.convert_to_numpy(output2),
            rtol=1e-6, atol=1e-6,
            err_msg="Layer should produce deterministic outputs"
        )

    def test_entropy_threshold_decides_whether_the_row_is_sharpened(self):
        """A row at H = 3 is sharpened below the threshold and plain above it.

        The row has 64 classes, so ``beta(3) = 2.25``. A threshold of 0.1 sharpens it
        by ``p ** 2.25``; a threshold of 5.0 leaves it a plain softmax, exactly.
        """
        x = _logits_with_entropy(3.0, 64)
        plain = _softmax(x.astype(np.float64))

        low = _run(AdaptiveTemperatureSoftmax(entropy_threshold=0.1), x)
        high = _run(AdaptiveTemperatureSoftmax(entropy_threshold=5.0), x)

        assert np.abs(low - plain).max() > 0.01
        np.testing.assert_allclose(high, plain, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(low, _softmax(x.astype(np.float64) * 2.25),
                                   atol=2e-6, rtol=0.0)

    def test_large_input_handling(self, large_input):
        """Test behavior with large input sizes (dispersion scenario)."""
        layer = AdaptiveTemperatureSoftmax()

        output = layer(large_input)

        assert output.shape == large_input.shape

        output_np = keras.ops.convert_to_numpy(output)
        assert np.all(np.isfinite(output_np)), "All outputs should be finite"
        assert np.all(output_np >= 0), "All probabilities should be non-negative"

        prob_sums = np.sum(output_np, axis=-1)
        np.testing.assert_allclose(
            prob_sums, np.ones_like(prob_sums), rtol=1e-5, atol=1e-5,
            err_msg="Large input probabilities should sum to 1.0"
        )

    def test_edge_cases(self):
        """Argument validation."""
        with pytest.raises(ValueError, match="entropy_threshold must be non-negative"):
            AdaptiveTemperatureSoftmax(entropy_threshold=-0.1)

    def test_build_validation(self):
        """Build rejects rank 1, accepts a dynamic class axis."""
        layer = AdaptiveTemperatureSoftmax()

        with pytest.raises(ValueError, match="expects at least 2D input"):
            layer.build((10,))

        layer.build((None, 10))
        assert layer.built

        layer2 = AdaptiveTemperatureSoftmax()
        layer2.build((None, 8, 16))
        assert layer2.built

        layer3 = AdaptiveTemperatureSoftmax()
        layer3.build((None, 10, None))  # the class axis need not be static
        assert layer3.built

    def test_compute_output_shape(self):
        """The output shape is the input shape, on an unbuilt layer, dynamic axes included."""
        layer = AdaptiveTemperatureSoftmax()
        assert layer.compute_output_shape((None, 7)) == (None, 7)
        assert layer.compute_output_shape((None, None)) == (None, None)
        assert layer.compute_output_shape((2, None, 5)) == (2, None, 5)
        with pytest.raises(ValueError, match="expects at least 2D input"):
            layer.compute_output_shape((5,))
        with pytest.raises(ValueError, match="out of range"):
            AdaptiveTemperatureSoftmax(axis=2).compute_output_shape((None, 5))

    def test_custom_polynomial_coefficients(self, sample_input_2d):
        """Test layer with custom polynomial coefficients."""
        custom_coeffs = [1.0, -2.0, 1.0, 0.0, 0.0]
        layer = AdaptiveTemperatureSoftmax(polynomial_coeffs=custom_coeffs)

        output = layer(sample_input_2d)

        assert output.shape == sample_input_2d.shape
        assert layer.polynomial_coeffs == custom_coeffs
        assert layer.get_config()['polynomial_coeffs'] == custom_coeffs

    def test_polynomial_coefficients_validation(self):
        """An empty list and a non-finite entry are refused; ``None`` means the paper's."""
        with pytest.raises(ValueError, match="polynomial_coeffs must not be empty"):
            AdaptiveTemperatureSoftmax(polynomial_coeffs=[])
        with pytest.raises(ValueError, match="must be finite"):
            AdaptiveTemperatureSoftmax(polynomial_coeffs=[1.0, float("inf")])
        assert AdaptiveTemperatureSoftmax(polynomial_coeffs=None).polynomial_coeffs == PAPER_COEFFS

    def test_numerical_stability(self):
        """Extreme logits stay finite."""
        layer = AdaptiveTemperatureSoftmax()

        output_large = layer(keras.ops.ones((2, 5)) * 100)
        assert np.all(np.isfinite(keras.ops.convert_to_numpy(output_large)))

        output_small = layer(keras.ops.ones((2, 5)) * -100)
        assert np.all(np.isfinite(keras.ops.convert_to_numpy(output_small)))

        extreme_logits = keras.ops.concatenate([
            keras.ops.ones((2, 2)) * 50,
            keras.ops.ones((2, 2)) * -50,
            keras.ops.zeros((2, 1))
        ], axis=-1)
        assert np.all(np.isfinite(keras.ops.convert_to_numpy(layer(extreme_logits))))

    def test_comparison_with_standard_softmax(self, sample_input_2d):
        """A peaked row (H < 0.5) is a plain softmax, exactly."""
        rows = sample_input_2d.shape[0]
        low_entropy_input = keras.ops.concatenate([
            keras.ops.ones((rows, 1)) * 10,
            keras.ops.zeros((rows, sample_input_2d.shape[1] - 1))
        ], axis=-1)

        adaptive_output = AdaptiveTemperatureSoftmax()(low_entropy_input)
        standard_output = keras.ops.nn.softmax(low_entropy_input)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(adaptive_output),
            keras.ops.convert_to_numpy(standard_output),
            atol=1e-6, rtol=0.0,
        )

    def test_construction_logs_at_debug_not_info(self, caplog):
        """N6: constructing a layer is a debug event, never an info or warning record."""
        with caplog.at_level(logging.INFO, logger="dl"):
            AdaptiveTemperatureSoftmax()
        assert not [r for r in caplog.records if "AdaptiveTemperatureSoftmax" in r.getMessage()]
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="dl"):
            AdaptiveTemperatureSoftmax()
        assert [r for r in caplog.records
                if "AdaptiveTemperatureSoftmax" in r.getMessage() and r.levelno == logging.DEBUG]

    def test_an_implicit_keras_mask_is_carried(self):
        """``supports_masking`` is True: the layer keeps an ``Embedding`` mask, no warning."""
        layer = AdaptiveTemperatureSoftmax()
        assert layer.supports_masking is True
        embedded = keras.layers.Embedding(7, 6, mask_zero=True)(
            keras.ops.convert_to_tensor(np.array([[1, 2, 0], [3, 0, 0]]))
        )
        assert embedded._keras_mask is not None
        out = layer(embedded)
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(out._keras_mask),
            keras.ops.convert_to_numpy(embedded._keras_mask),
        )

    @pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
    def test_half_precision_input_runs_wide_and_returns_its_own_dtype(self, dtype):
        """The softmax, the entropy sum and ``logits * beta`` overflow or round in float16, so the layer computes in float32."""
        x32 = _logits_with_entropy(3.0, 64)
        x = keras.ops.cast(keras.ops.convert_to_tensor(x32), dtype)
        out = AdaptiveTemperatureSoftmax(dtype=dtype)(x)
        assert dtype_name(out.dtype) == dtype
        got = keras.ops.convert_to_numpy(keras.ops.cast(out, "float32"))
        reference, _, beta = _reference(keras.ops.convert_to_numpy(keras.ops.cast(x, "float32")))
        assert beta.min() > 2.0
        np.testing.assert_allclose(got, reference, atol=1e-2, rtol=0.0)


class TestPolynomialCoefficientsAreASequence:
    """The constructor owns this rule; the factory used to restate it (step 3, DN10)."""

    @pytest.mark.parametrize("bad", [5, 2.5, "abc", b"abc", object()])
    def test_a_non_sequence_is_a_value_error_naming_the_argument(self, bad):
        with pytest.raises(ValueError, match="polynomial_coeffs must be a sequence"):
            AdaptiveTemperatureSoftmax(polynomial_coeffs=bad)

    def test_a_tuple_and_a_numpy_array_are_sequences(self):
        assert AdaptiveTemperatureSoftmax(polynomial_coeffs=(1.0, 2.0)).polynomial_coeffs == [1.0, 2.0]
        layer = AdaptiveTemperatureSoftmax(polynomial_coeffs=np.array([1.0, 2.0]))
        assert layer.polynomial_coeffs == [1.0, 2.0]


# ---------------------------------------------------------------------
# B1: the form of the paper
# ---------------------------------------------------------------------


class TestTheInverseTemperatureIsThePapers:
    """``beta = max(polyval(coeffs, H), 1)`` above the threshold, coefficients highest first."""

    @pytest.mark.parametrize("target", [0.4, 0.51, 1.0, 2.0, 3.0])
    def test_the_output_is_softmax_of_logits_times_polyval(self, target):
        """RED at the parent: the layer evaluated the reversed polynomial and mapped it to T.

        At H = 0.51 the old layer gave T = 0.227 against the reference's 1.000, at H = 1.0
        0.787 against 1.27 as an inverse temperature, and so on. Premise asserted: the
        logits really have the target entropy, and the expected beta is ``numpy.polyval``
        at that entropy, listed beside it.
        """
        x = _logits_with_entropy(target, 64)
        reference, entropy, beta = _reference(x)
        assert entropy[0, 0] == pytest.approx(target, abs=1e-5)
        expected_beta = {0.4: 1.0, 0.51: 1.0, 1.0: 1.27, 2.0: 2.099, 3.0: 2.25}[target]
        assert beta[0, 0] == pytest.approx(expected_beta, abs=2e-3)
        assert beta[0, 0] == pytest.approx(
            max(np.polyval(PAPER_COEFFS, entropy[0, 0]), 1.0)
            if target > 0.5 else 1.0
        )

        y = _run(AdaptiveTemperatureSoftmax(), x)
        np.testing.assert_allclose(y, reference, atol=2e-6, rtol=0.0)

    def test_the_default_curve_is_continuous_at_the_threshold(self):
        """``polyval(0.5) = 0.150 < 1``, so ``beta`` is 1 on both sides of ``H = 0.5``."""
        assert np.polyval(PAPER_COEFFS, 0.5) < 1.0
        below = _run(AdaptiveTemperatureSoftmax(), _logits_with_entropy(0.4999, 64))
        above = _run(AdaptiveTemperatureSoftmax(), _logits_with_entropy(0.5001, 64))
        for x, y in ((_logits_with_entropy(0.4999, 64), below),
                     (_logits_with_entropy(0.5001, 64), above)):
            np.testing.assert_allclose(y, _softmax(x.astype(np.float64)), atol=1e-6, rtol=0.0)

    def test_a_polynomial_above_one_at_the_threshold_jumps_there(self):
        """The ``where`` is on ``H > entropy_threshold``: a constant 3 turns on at the threshold."""
        layer = AdaptiveTemperatureSoftmax(polynomial_coeffs=[3.0])
        for target, beta in ((0.4999, 1.0), (0.5001, 3.0)):
            x = _logits_with_entropy(target, 64)
            np.testing.assert_allclose(
                _run(layer, x), _softmax(x.astype(np.float64) * beta), atol=2e-6, rtol=0.0
            )

    def test_the_beta_peak_and_the_return_to_one_stated_in_the_docstring(self):
        """The reference fit peaks at 2.42 at H = 4.41 and is back at 1 by H = 6, not "fixed".

        The curve is checked on a numpy grid, then through the layer at the two entropies
        that need many classes (``e^4.41 = 82``, ``e^6 = 403``).
        """
        grid = np.linspace(0.0, 8.0, 80001)
        values = np.polyval(PAPER_COEFFS, grid)
        assert grid[values.argmax()] == pytest.approx(4.41, abs=0.005)
        assert values.max() == pytest.approx(2.42, abs=0.005)
        assert values[grid >= 5.95].max() < 1.0
        assert np.polyval(PAPER_COEFFS, 6.0) == pytest.approx(0.855, abs=1e-3)
        above_one = grid[values > 1.0]
        assert above_one.min() == pytest.approx(0.849, abs=0.001)
        assert above_one.max() == pytest.approx(5.9445, abs=0.001)
        assert np.exp(4.41) == pytest.approx(82.3, abs=0.1)
        assert np.polyval(PAPER_COEFFS, np.log(10)) == pytest.approx(2.17, abs=0.005)

        peak = _logits_with_entropy(4.41, 256)
        np.testing.assert_allclose(
            _run(AdaptiveTemperatureSoftmax(), peak),
            _softmax(peak.astype(np.float64) * 2.4214), atol=2e-6, rtol=0.0,
        )
        back = _logits_with_entropy(6.0, 1024)
        np.testing.assert_allclose(
            _run(AdaptiveTemperatureSoftmax(), back),
            _softmax(back.astype(np.float64)), atol=2e-6, rtol=0.0,
        )

    def test_the_polynomial_below_one_never_flattens(self):
        """``beta`` is floored at 1: a negative polynomial leaves the softmax plain, never flatter."""
        x = _logits_with_entropy(3.0, 64)
        y = _run(AdaptiveTemperatureSoftmax(polynomial_coeffs=[-5.0]), x)
        np.testing.assert_allclose(y, _softmax(x.astype(np.float64)), atol=1e-6, rtol=0.0)


class TestMaxBeta:
    """The optional cap on ``beta``."""

    def test_the_cap_bounds_the_multiplier(self):
        x = _logits_with_entropy(3.0, 64)  # uncapped beta = 2.25
        capped = _run(AdaptiveTemperatureSoftmax(max_beta=1.5), x)
        np.testing.assert_allclose(
            capped, _softmax(x.astype(np.float64) * 1.5), atol=2e-6, rtol=0.0
        )
        loose = _run(AdaptiveTemperatureSoftmax(max_beta=10.0), x)
        np.testing.assert_allclose(
            loose, _softmax(x.astype(np.float64) * 2.25), atol=2e-6, rtol=0.0
        )

    def test_max_beta_one_is_a_plain_softmax(self):
        x = _logits_with_entropy(3.0, 64)
        y = _run(AdaptiveTemperatureSoftmax(max_beta=1.0), x)
        np.testing.assert_allclose(y, _softmax(x.astype(np.float64)), atol=1e-6, rtol=0.0)

    @pytest.mark.parametrize("bad", [0.99, 0.0, -2.0])
    def test_a_cap_below_one_is_refused(self, bad):
        with pytest.raises(ValueError, match="max_beta must be >= 1"):
            AdaptiveTemperatureSoftmax(max_beta=bad)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "2"])
    def test_a_non_finite_or_non_number_cap_is_refused(self, bad):
        with pytest.raises(ValueError):
            AdaptiveTemperatureSoftmax(max_beta=bad)


class TestStopTemperatureGradient:
    """The paper presents the method for inference: the gradient may skip ``beta``."""

    @staticmethod
    def _gradient(layer, x, weights) -> np.ndarray:
        xt = tf.constant(x)
        with tf.GradientTape() as tape:
            tape.watch(xt)
            loss = tf.reduce_sum(layer(xt) * weights)
        return tape.gradient(loss, xt).numpy()

    def test_the_gradient_through_beta_is_removed(self):
        """With the flag on, the gradient is that of ``softmax(beta * x)`` at a constant beta."""
        rng = np.random.default_rng(3)
        x = _logits_with_entropy(3.0, 64) + rng.normal(scale=1e-3, size=(1, 64)).astype("float32")
        weights = tf.constant(rng.normal(size=(1, 64)).astype("float32"))
        _, _, beta = _reference(x)
        beta = float(beta[0, 0])
        assert beta > 2.0

        with tf.GradientTape() as tape:
            xt = tf.constant(x)
            tape.watch(xt)
            loss = tf.reduce_sum(tf.nn.softmax(xt * beta) * weights)
        constant_beta = tape.gradient(loss, xt).numpy()

        stopped = self._gradient(AdaptiveTemperatureSoftmax(stop_temperature_gradient=True),
                                 x, weights)
        through = self._gradient(AdaptiveTemperatureSoftmax(), x, weights)

        np.testing.assert_allclose(stopped, constant_beta, atol=1e-6, rtol=1e-5)
        assert np.abs(through - constant_beta).max() > 1e-4

    def test_the_forward_value_does_not_depend_on_the_flag(self):
        x = _logits_with_entropy(3.0, 64)
        np.testing.assert_array_equal(
            _run(AdaptiveTemperatureSoftmax(stop_temperature_gradient=True), x),
            _run(AdaptiveTemperatureSoftmax(), x),
        )

    def test_the_flag_must_be_a_bool(self):
        with pytest.raises(TypeError):
            AdaptiveTemperatureSoftmax(stop_temperature_gradient=1)


class TestAxisAndDynamicShape:
    """A configurable class axis, and no static extent required on it."""

    def test_a_batch_by_none_input_works(self):
        """RED at the parent: ``build`` raised ``Last dimension (num_classes) must be defined``."""
        inputs = keras.Input(shape=(None,))
        model = keras.Model(inputs, AdaptiveTemperatureSoftmax()(inputs))
        assert model.output_shape == (None, None)
        x = _logits_with_entropy(3.0, 64)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(model(x)), _reference(x)[0], atol=2e-6, rtol=0.0
        )

    def test_a_sequence_of_unknown_length_with_a_dynamic_class_axis(self):
        inputs = keras.Input(shape=(None, None))
        model = keras.Model(inputs, AdaptiveTemperatureSoftmax()(inputs))
        x = np.random.default_rng(1).normal(size=(2, 5, 40)).astype("float32") * 0.5
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(model(x)), _reference(x)[0], atol=2e-6, rtol=0.0
        )

    @pytest.mark.parametrize("axis", [1, -2])
    def test_a_non_last_axis_normalizes_over_that_axis(self, axis):
        """The class axis is 1 of ``(B, C, T)``: the entropy and the softmax both run over it."""
        x = np.random.default_rng(2).normal(size=(3, 40, 5)).astype("float32") * 0.5
        reference, _, beta = _reference(x, axis=1)
        assert beta.min() > 1.5, "premise: every column is sharpened"
        y = _run(AdaptiveTemperatureSoftmax(axis=axis), x)
        np.testing.assert_allclose(y, reference, atol=2e-6, rtol=0.0)
        np.testing.assert_allclose(y.sum(axis=1), np.ones((3, 5)), atol=1e-6)
        # and it is NOT the last-axis result
        last = _run(AdaptiveTemperatureSoftmax(), x)
        assert np.abs(y - last).max() > 1e-3

    def test_the_axis_is_range_checked_against_the_input_rank(self):
        with pytest.raises(ValueError, match="out of range"):
            AdaptiveTemperatureSoftmax(axis=2)(keras.ops.ones((4, 8)))

    def test_a_numpy_integer_axis_is_stored_as_an_int_and_a_bool_is_refused(self):
        layer = AdaptiveTemperatureSoftmax(axis=np.int64(-1))
        assert type(layer.axis) is int
        assert layer.get_config()['axis'] == -1
        with pytest.raises(TypeError):
            AdaptiveTemperatureSoftmax(axis=True)


class TestAdaptiveTemperatureSoftmaxIntegration:
    """Integration tests for AdaptiveTemperatureSoftmax in complete models."""

    def test_in_classification_model(self):
        """Test layer in a complete classification model."""
        inputs = keras.Input(shape=(784,))
        x = keras.layers.Dense(128, activation='relu')(inputs)
        x = keras.layers.Dense(64, activation='relu')(x)
        logits = keras.layers.Dense(10)(x)
        probabilities = AdaptiveTemperatureSoftmax()(logits)

        model = keras.Model(inputs, probabilities)
        model.compile(optimizer='adam', loss='categorical_crossentropy')

        dummy_x = keras.random.normal((32, 784))
        dummy_y = keras.random.uniform((32, 10))

        history = model.fit(dummy_x, dummy_y, epochs=1, verbose=0)
        assert len(history.history['loss']) == 1

        predictions = model.predict(dummy_x, verbose=0)
        assert predictions.shape == (32, 10)

        prob_sums = np.sum(predictions, axis=-1)
        np.testing.assert_allclose(
            prob_sums, np.ones_like(prob_sums), rtol=1e-5, atol=1e-5,
            err_msg="Model predictions should sum to 1.0"
        )

    def test_serialization_in_complete_model(self):
        """Test serialization of complete model with adaptive softmax."""
        inputs = keras.Input(shape=(20,))
        x = keras.layers.Dense(32, activation='tanh')(inputs)
        logits = keras.layers.Dense(5)(x)
        outputs = AdaptiveTemperatureSoftmax(
            entropy_threshold=0.3, max_beta=1.5, axis=-1
        )(logits)

        model = keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy')

        test_input = keras.random.normal((8, 20))
        original_output = model.predict(test_input, verbose=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'complete_model.keras')
            # The optimizer's slot variables are allocated lazily, so a compiled-but-
            # unfitted model would otherwise save an optimizer the reload cannot match.
            # See tests/optimizer_state.py (D-016).
            build_optimizer_state(model)
            model.save(filepath)

            loaded_model = keras.models.load_model(filepath)
            loaded_output = loaded_model.predict(test_input, verbose=0)

            np.testing.assert_allclose(
                original_output, loaded_output, rtol=1e-6, atol=1e-6,
                err_msg="Complete model predictions should match after serialization"
            )


# ---------------------------------------------------------------------
# Mechanism oracles -- plan-2026-08-27T103353-60745fe0 / iter-2/step-9,
# rewritten against the paper form by plan-2026-12-09T143156-1f87a838 / step 6.
#
# The iter-2/step-8 mutation probe pinned the temperature to 1.0, which reduces the
# layer to a PLAIN SOFTMAX -- the entropy measurement, the polynomial and the whole
# adaptive mechanism become dead code -- and all 22 pre-existing tests still passed.
# Two oracles below, both against ``_reference``:
#   1. a full-pipeline comparison on rows that sit where beta is far from 1;
#   2. a negative arm: on those rows the layer must NOT behave like a plain softmax.
# The premise of each (the measured entropy and beta) is asserted, not assumed.
# ---------------------------------------------------------------------


class TestAdaptiveTemperatureSoftmaxAgainstANumpyReference:
    """Reference-formula and non-degeneracy oracles for the temperature path."""

    @staticmethod
    def _logits() -> np.ndarray:
        """``(64, 16)`` standard normals times 0.5, seed 0: every row has ``H > 2.5``.

        At these entropies the paper polynomial gives ``beta`` near 2.2, so the layer
        sharpens strongly. A larger scale would drop every row into the ``H <= 0.5``
        bypass, where ``beta`` is exactly 1 and the mechanism is not exercised.
        """
        rng = np.random.default_rng(0)
        return (rng.standard_normal((64, 16)) * 0.5).astype("float32")

    def test_the_chosen_logits_really_sharpen(self) -> None:
        """Control for the tests below: assert the premise, do not assume it."""
        _, entropy, beta = _reference(self._logits())
        assert entropy.min() > 2.0, entropy.min()
        assert beta.min() > 2.0, beta.min()

    def test_matches_the_numpy_reference_pipeline(self) -> None:
        """Layer output equals the independent float64 reference.

        Tolerance ``atol=2e-6``, ``rtol=0``: measured float32 deviation is a few ulp of
        1.0 on a probability, amplified by the logit multiplier (about 2.2).
        """
        logits = self._logits()
        y = _run(AdaptiveTemperatureSoftmax(), logits)
        np.testing.assert_allclose(y, _reference(logits)[0], atol=2e-6, rtol=0.0)

    def test_is_not_a_plain_softmax_where_beta_exceeds_one(self) -> None:
        """Direct negative oracle for the "temperature pinned to 1" mutation."""
        logits = self._logits()
        y = _run(AdaptiveTemperatureSoftmax(), logits)
        plain = _softmax(logits.astype(np.float64))
        assert np.abs(y - plain).max() > 0.01

    def test_the_entropy_threshold_bypass_is_an_exact_plain_softmax(self) -> None:
        """A peaked row has ``H < 0.5``, takes the bypass and gets ``beta = 1``."""
        logits = np.zeros((4, 16), dtype="float32")
        logits[:, 0] = 12.0

        _, entropy, beta = _reference(logits)
        assert entropy.max() < 0.5, entropy.max()
        assert np.all(beta == 1.0)

        y = _run(AdaptiveTemperatureSoftmax(), logits)
        np.testing.assert_allclose(
            y, _softmax(logits.astype(np.float64)), atol=1e-6, rtol=0.0
        )

    def test_the_reference_is_independent_of_the_coefficient_order(self) -> None:
        """Guard against the old defect: reversing the coefficients changes the answer."""
        x = _logits_with_entropy(2.0, 64)
        right = _run(AdaptiveTemperatureSoftmax(), x)
        reversed_layer = _run(
            AdaptiveTemperatureSoftmax(polynomial_coeffs=PAPER_COEFFS[::-1]), x
        )
        assert np.abs(right - reversed_layer).max() > 1e-3


# ---------------------------------------------------------------------
# the entropy is exact (D-039)
# ---------------------------------------------------------------------


def _recovered_beta(logits: np.ndarray, output: np.ndarray) -> float:
    """``beta`` read back from a layer output through ``log out_i = beta * x_i + const``.

    Least squares through the origin on the lanes whose output is above 1e-12 (the others
    are float32 round-off of a log). Uses no layer internals, so the same call serves a row
    of 2 classes and one of 128000.
    """
    x = logits.astype(np.float64)[0]
    out = output.astype(np.float64)[0]
    keep = out > 1e-12
    gap = x[keep] - x[keep].max()
    log_ratio = np.log(out[keep]) - np.log(out[keep].max())
    return float((log_ratio * gap).sum() / (gap * gap).sum())


class TestTheEntropyIsExact:
    """``H = -sum(p * log_softmax)`` with no clip: the review's CRITICAL finding 1.

    The reference ``_entropy`` is a float64 transcription with no clip and shares no code
    with the layer. RED at the parent: a clip to ``[1e-7, 1 - 1e-7]`` added 1.6e-6 nats per
    class below 1e-7, so at 128000 classes ``H`` was 1.182 for a true 0.976 and ``beta``
    1.529 for a true 1.230 (maximum probability error 0.073).
    """

    @pytest.mark.parametrize(
        "classes, target, expected_beta",
        [
            (2, 0.6, 1.0),
            (10, 2.0, 2.099),
            (1000, 3.0, 2.25),
            (128000, 0.976, 1.230),
            (128000, 3.0, 2.25),
        ],
    )
    def test_beta_and_output_match_the_unclipped_float64_reference(
            self, classes, target, expected_beta
    ) -> None:
        x = _logits_with_entropy(target, classes, shape=0.25 if classes > 10000 else 1.0)
        reference, entropy, beta = _reference(x)
        # Premises: the row has the intended exact entropy and the paper's beta there.
        assert entropy[0, 0] == pytest.approx(target, abs=1e-4)
        assert beta[0, 0] == pytest.approx(expected_beta, abs=2e-3)

        y = _run(AdaptiveTemperatureSoftmax(), x)

        assert np.all(np.isfinite(y))
        assert abs(float(y.astype(np.float64).sum()) - 1.0) < 1e-4
        assert _recovered_beta(x, y) == pytest.approx(float(beta[0, 0]), abs=2e-4)
        np.testing.assert_allclose(y, reference, atol=1e-5, rtol=0.0)

    def test_the_entropy_does_not_grow_with_the_number_of_tiny_classes(self) -> None:
        """Two rows with the same exact entropy and 100 times the classes get the same ``beta``.

        The clipped entropy gave 1.6e-6 more per tiny class, so the larger row got a larger
        ``H`` and a different ``beta``.
        """
        small = _logits_with_entropy(1.0, 1280, shape=0.25)
        large = _logits_with_entropy(1.0, 128000, shape=0.25)
        layer = AdaptiveTemperatureSoftmax()
        beta_small = _recovered_beta(small, _run(layer, small))
        beta_large = _recovered_beta(large, _run(layer, large))
        assert beta_small == pytest.approx(1.27, abs=2e-3)
        assert beta_large == pytest.approx(beta_small, abs=2e-3)

    def test_a_minus_inf_logit_is_a_zero_probability_not_a_nan(self) -> None:
        """``0 * -inf`` is NaN: a masked lane contributes 0 to the entropy and gets output 0."""
        x = _logits_with_entropy(2.0, 64)
        x[0, [0, 7]] = -np.inf
        reference, entropy, beta = _reference(x)
        assert np.isfinite(entropy).all() and beta[0, 0] > 1.5

        y = _run(AdaptiveTemperatureSoftmax(), x)

        assert np.all(np.isfinite(y))
        assert y[0, 0] == 0.0 and y[0, 7] == 0.0
        np.testing.assert_allclose(y, reference, atol=2e-6, rtol=0.0)
        assert _recovered_beta(np.where(np.isinf(x), 0.0, x), y) == pytest.approx(
            float(beta[0, 0]), abs=1e-3
        )

    @pytest.mark.parametrize("dtype", ["float16", "mixed_float16"])
    @pytest.mark.parametrize("classes", [1000, 128000])
    def test_half_precision_stays_finite_at_many_classes(self, dtype, classes) -> None:
        """The softmax, the entropy sum and ``x * beta`` run in float32; the result is cast back."""
        x32 = _logits_with_entropy(2.0, classes, shape=0.25 if classes > 10000 else 1.0)
        x16 = x32.astype("float16")
        layer = AdaptiveTemperatureSoftmax(dtype=dtype)
        y = layer(keras.ops.convert_to_tensor(x16))
        assert dtype_name(y.dtype) == "float16"
        got = keras.ops.convert_to_numpy(keras.ops.cast(y, "float32"))
        assert np.all(np.isfinite(got))
        reference, _, beta = _reference(x16.astype("float32"))
        assert beta[0, 0] > 1.5
        np.testing.assert_allclose(got, reference, atol=2e-2, rtol=0.0)

    @pytest.mark.parametrize("flag", [False, True], ids=["gradient_through_beta", "stop_gradient"])
    @pytest.mark.parametrize("inf_lanes", [[3], [0, 7, 40]], ids=["one_lane", "three_lanes"])
    def test_the_gradient_through_a_minus_inf_lane_is_finite_and_equals_the_row_without_the_lane(
            self, flag, inf_lanes
    ) -> None:
        """Review pass 2, NOTE 1: a ``-inf`` lane no longer poisons its row's gradient.

        ``softmax(-inf * beta)`` has a NaN derivative in ``beta`` (``-inf * 0``), which
        landed on EVERY lane of the row (6 of 6 in the probe). The scaling now selects around
        the infinite lanes (the output is bit-identical), so the gradient on a finite lane is
        the gradient of the same row with the ``-inf`` lanes deleted, which has the same
        entropy and the same softmax. That reference is computed in float64 on a row with no
        infinity in it, a code path the fix does not touch. The ``-inf`` lane itself gets 0.
        """
        rng = np.random.default_rng(11)
        row = _logits_with_entropy(2.0, 64).astype("float64")[0]
        weights = rng.normal(size=64)
        keep = np.array([i for i in range(64) if i not in inf_lanes])

        def gradient(values, w, layer):
            x = tf.constant(values[None, :])
            with tf.GradientTape() as tape:
                tape.watch(x)
                loss = tf.reduce_sum(layer(x) * tf.constant(w[None, :], x.dtype))
            return tape.gradient(loss, x).numpy()[0]

        with_inf = row.copy()
        with_inf[inf_lanes] = -np.inf
        got = gradient(
            with_inf.astype("float32"), weights.astype("float32"),
            AdaptiveTemperatureSoftmax(stop_temperature_gradient=flag),
        )
        reference = gradient(
            row[keep], weights[keep],
            AdaptiveTemperatureSoftmax(stop_temperature_gradient=flag, dtype="float64"),
        )

        assert np.all(np.isfinite(got)), got
        np.testing.assert_array_equal(got[inf_lanes], 0.0)
        np.testing.assert_allclose(got[keep], reference, atol=2e-5, rtol=2e-4)
        if not flag:
            assert np.any(np.abs(reference) > 1e-3), "the beta path must carry a gradient here"

    def test_the_output_of_a_row_with_a_minus_inf_lane_is_the_row_without_it(self) -> None:
        """The select around ``-inf`` changes no output: bit-equal to the row with the lane deleted."""
        row = _logits_with_entropy(2.0, 64)[0]
        with_inf = row.copy()
        with_inf[[5, 6]] = -np.inf
        keep = np.array([i for i in range(64) if i not in (5, 6)])
        layer = AdaptiveTemperatureSoftmax()
        got = layer(tf.constant(with_inf[None, :])).numpy()[0]
        np.testing.assert_allclose(got[keep], layer(tf.constant(row[keep][None, :])).numpy()[0],
                                   atol=2e-7, rtol=0.0)
        assert got[5] == 0.0 and got[6] == 0.0

    def test_the_entropy_gradient_is_finite_through_a_minus_inf_lane(self) -> None:
        """The gradient with ``stop_temperature_gradient=True`` is finite where a lane is ``-inf``."""
        x = tf.constant(_logits_with_entropy(2.0, 64))
        x = tf.tensor_scatter_nd_update(x, [[0, 3]], [-np.inf])
        layer = AdaptiveTemperatureSoftmax(stop_temperature_gradient=True)
        with tf.GradientTape() as tape:
            tape.watch(x)
            loss = tf.reduce_sum(layer(x)[:, :4] ** 2)
        grad = tape.gradient(loss, x).numpy()
        assert np.all(np.isfinite(grad))


# ---------------------------------------------------------------------
# XLA / graph equivalence (guide rule L-39)
#
# Flagged by this plan's step-11 criterion for a PYTHON-LEVEL LOOP reachable from
# `call()`: the Horner evaluation, a `for coeff in coeffs[1:]` loop over a Python list of
# float constants, unrolled at trace time into a fixed chain of fused multiply-adds --
# exactly where the traced program and the eager program can drift apart without any test
# noticing, since every other test in this file is eager.
# ---------------------------------------------------------------------


class TestAdaptiveSoftmaxXLAEquivalence:
    """`jit_compile=True` must lower the entropy path AND agree with eager."""

    def test_jit_compiled_matches_eager(self, assert_xla_matches_eager) -> None:
        """The unrolled Horner loop compiles under XLA and returns the eager answer.

        128 classes at scale 0.5 put every row at ``H`` near 4.7, where ``beta`` is
        about 2.3: the polynomial is evaluated and changes the output. (At 512 classes the
        entropy is about 6.1, past the second root of the polynomial, ``beta`` is 1 and
        the arm would compare two copies of a plain softmax.) The tolerance is the
        float32 round-off of the logit multiplier on a probability.
        """
        keras.utils.set_random_seed(0)
        x = (
            np.random.default_rng(0).standard_normal((64, 128)) * 0.5
        ).astype("float32")

        layer = AdaptiveTemperatureSoftmax()
        assert_xla_matches_eager(layer, x, 1e-05, "adaptive_temperature_softmax")

        # Non-vacuity: every row must actually be sharpened.
        _, entropy, beta = _reference(x)
        assert np.all(entropy > layer.entropy_threshold)
        assert beta.min() > 1.5, (
            f"premise violated: beta.min() = {beta.min()}; the arm compares two copies "
            f"of a plain softmax"
        )
