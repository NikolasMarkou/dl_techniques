"""Tests for the HarMax harmonic-normalization layer.

Covers constructor validation, the ``softmax(-n * log d)`` oracle, rows that
sum to 1, any-rank inputs with a non-last axis, axis range rejection in both
``call`` and ``compute_output_shape``, the zero-distance epsilon floor,
gradient flow, a ``.keras`` value round trip, factory construction, and the
``ProbabilityOutput(probability_type="harmax")`` delegation. The step-9 classes
(``TestHarMaxFloor`` onward) cover the call-time floor and the ceiling, integer
input, ``logit_mask`` parity with ``keras.layers.Softmax``, the mask and axis
arguments, and each number the docstring states.
"""

import numpy as np
import keras
import pytest
import tensorflow as tf

from dl_techniques.layers.activations.harmax import HarMax
from dl_techniques.layers.activations.factory import create_activation_layer
from dl_techniques.layers.activations.probability_output import ProbabilityOutput


def _harmax_reference(d: np.ndarray, n: float, epsilon: float) -> np.ndarray:
    """Independent numpy oracle: softmax(-n * log(max(d, eps))) over last axis."""
    d = np.asarray(d, dtype=np.float64)
    logits = -n * np.log(np.maximum(d, epsilon))
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class TestHarMaxInit:
    def test_defaults(self):
        layer = HarMax()
        assert layer.n == 1.0
        assert layer.epsilon == 1e-8
        assert layer.axis == -1

    @pytest.mark.parametrize("kwargs", [
        {"n": 0.0},
        {"n": -2.0},
        {"epsilon": 0.0},
        {"epsilon": -1e-8},
        {"axis": True},
        {"axis": 1.5},
        {"axis": "last"},
    ])
    def test_invalid_config_raises(self, kwargs):
        with pytest.raises(ValueError):
            HarMax(**kwargs)


class TestHarMaxForward:
    def test_matches_softmax_oracle(self):
        rng = np.random.default_rng(0)
        d = np.abs(rng.standard_normal((4, 6))).astype("float32") + 0.05
        layer = HarMax(n=2.0)
        got = np.asarray(keras.ops.convert_to_numpy(layer(d)), dtype=np.float64)
        np.testing.assert_allclose(
            got, _harmax_reference(d, 2.0, 1e-8), atol=1e-6, rtol=0
        )

    def test_rows_sum_to_one(self):
        rng = np.random.default_rng(1)
        d = np.abs(rng.standard_normal((8, 10))).astype("float32") + 0.01
        got = np.asarray(keras.ops.convert_to_numpy(HarMax(n=3.0)(d)), dtype=np.float64)
        np.testing.assert_allclose(
            np.sum(got, axis=-1), np.ones(8), atol=1e-6, rtol=0
        )

    def test_smaller_distance_wins(self):
        d = np.array([[1.0, 2.0, 4.0]], dtype="float32")
        got = np.asarray(keras.ops.convert_to_numpy(HarMax(n=1.0)(d))).ravel()
        assert got[0] > got[1] > got[2]

    def test_larger_n_is_sharper(self):
        d = np.array([[1.0, 2.0]], dtype="float32")
        soft = np.asarray(keras.ops.convert_to_numpy(HarMax(n=1.0)(d))).ravel()
        sharp = np.asarray(keras.ops.convert_to_numpy(HarMax(n=8.0)(d))).ravel()
        assert sharp[0] > soft[0]

    def test_non_last_axis(self):
        rng = np.random.default_rng(2)
        d = np.abs(rng.standard_normal((3, 5, 4))).astype("float32") + 0.05
        layer = HarMax(n=1.5, axis=1)
        got = np.asarray(keras.ops.convert_to_numpy(layer(d)), dtype=np.float64)
        moved = np.moveaxis(d.astype(np.float64), 1, -1)
        expected = np.moveaxis(_harmax_reference(moved, 1.5, 1e-8), -1, 1)
        np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.sum(got, axis=1), np.ones((3, 4)), atol=1e-6, rtol=0
        )

    def test_zero_distances_are_finite(self):
        d = np.zeros((2, 4), dtype="float32")
        got = np.asarray(keras.ops.convert_to_numpy(HarMax()(d)))
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(
            np.sum(got, axis=-1), np.ones(2), atol=1e-6, rtol=0
        )

    def test_negative_inputs_clip_like_zeros(self):
        d_neg = np.full((2, 4), -3.0, dtype="float32")
        d_zero = np.zeros((2, 4), dtype="float32")
        layer = HarMax()
        got_neg = np.asarray(keras.ops.convert_to_numpy(layer(d_neg)))
        got_zero = np.asarray(keras.ops.convert_to_numpy(layer(d_zero)))
        np.testing.assert_allclose(got_neg, got_zero, atol=0.0, rtol=0)

    def test_out_of_range_axis_raises(self):
        layer = HarMax(axis=3)
        with pytest.raises(ValueError):
            layer(np.zeros((2, 4), dtype="float32"))

    def test_compute_output_shape_rejects_bad_axis(self):
        with pytest.raises(ValueError):
            HarMax(axis=2).compute_output_shape((None, 4))
        assert HarMax(axis=-1).compute_output_shape((None, 4, 7)) == (None, 4, 7)

    def test_gradient_flows(self):
        layer = HarMax(n=2.0)
        x = keras.ops.convert_to_tensor(
            np.abs(np.random.default_rng(3).standard_normal((4, 5))).astype("float32") + 0.1
        )
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = layer(x)
            loss = keras.ops.sum(y[:, 0])
        grad = keras.ops.convert_to_numpy(tape.gradient(loss, x))
        assert grad is not None
        assert np.all(np.isfinite(grad))
        assert np.max(np.abs(grad)) > 0


class TestHarMaxSerialization:
    def test_get_config_round_trip(self):
        layer = HarMax(n=2.5, epsilon=1e-6, axis=-2)
        rebuilt = HarMax.from_config(layer.get_config())
        assert rebuilt.n == 2.5
        assert rebuilt.epsilon == 1e-6
        assert rebuilt.axis == -2

    def test_keras_save_load_value_round_trip(self, tmp_path):
        path = str(tmp_path / "harmax.keras")
        inputs = keras.Input((6,))
        outputs = HarMax(n=2.0)(inputs)
        model = keras.Model(inputs, outputs)
        rng = np.random.default_rng(4)
        d = np.abs(rng.standard_normal((5, 6))).astype("float32") + 0.05
        before = model.predict(d, verbose=0)
        model.save(path)
        reloaded = keras.models.load_model(path)
        after = reloaded.predict(d, verbose=0)
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=0)


class TestHarMaxWiring:
    def test_factory_builds_harmax(self):
        layer = create_activation_layer("harmax", n=2.0)
        assert isinstance(layer, HarMax)
        assert layer.n == 2.0

    def test_factory_rejects_bad_n(self):
        with pytest.raises(ValueError):
            create_activation_layer("harmax", n=0.0)

    def test_probability_output_delegates(self):
        rng = np.random.default_rng(5)
        d = np.abs(rng.standard_normal((4, 7))).astype("float32") + 0.05
        wrapper = ProbabilityOutput(
            probability_type="harmax", type_config={"n": 2.0}
        )
        assert isinstance(wrapper.strategy_layer, HarMax)
        got = np.asarray(keras.ops.convert_to_numpy(wrapper(d)), dtype=np.float64)
        assert got.shape == d.shape
        np.testing.assert_allclose(
            np.sum(got, axis=-1), np.ones(4), atol=1e-6, rtol=0
        )
        direct = np.asarray(
            keras.ops.convert_to_numpy(HarMax(n=2.0)(d)), dtype=np.float64
        )
        np.testing.assert_allclose(got, direct, atol=1e-6, rtol=0)


# ---------------------------------------------------------------------
# plan-2026-12-09T143156-1f87a838, step 9
# ---------------------------------------------------------------------


def _numpy(tensor) -> np.ndarray:
    return np.asarray(keras.ops.convert_to_numpy(tensor))


def _power_form(d: np.ndarray, n: float) -> np.ndarray:
    """``d**-n / sum(d**-n)`` in float64: the definition, with no logarithm and no softmax."""
    p = np.asarray(d, dtype=np.float64) ** -n
    return p / p.sum(axis=-1, keepdims=True)


class TestHarMaxFloor:
    """The floor is applied in the working dtype, and a ceiling guards the top."""

    def test_an_epsilon_below_the_float32_tiny_is_still_finite(self):
        # 1e-46 rounds to 0.0 in float32; before the call-time floor log(0) made this NaN
        got = _numpy(HarMax(epsilon=1e-46)(np.array([[0.0, 1.0, 2.0]], "float32")))
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(got.sum(axis=-1), 1.0, atol=1e-6)
        assert got[0, 0] > 0.999

    def test_the_floor_equals_the_requested_epsilon_when_that_is_representable(self):
        d = np.array([[0.0, 1.0, 2.0]], "float32")
        got = _numpy(HarMax(n=0.3, epsilon=1e-8)(d)).astype(np.float64)
        np.testing.assert_allclose(got, _harmax_reference(d, 0.3, 1e-8), atol=1e-6)

    def test_an_all_inf_row_is_uniform(self):
        got = _numpy(HarMax()(np.array([[np.inf] * 3, [1.0, 2.0, 4.0]], "float32")))
        np.testing.assert_allclose(got[0], np.full(3, 1 / 3), atol=1e-6)
        np.testing.assert_allclose(got[1], _power_form(np.array([1.0, 2.0, 4.0]), 1.0), atol=1e-6)

    def test_a_single_inf_entry_gets_probability_zero(self):
        got = _numpy(HarMax()(np.array([[np.inf, 1.0, 2.0]], "float32")))
        np.testing.assert_allclose(got[0], [0.0, 2 / 3, 1 / 3], atol=1e-6)

    def test_an_all_inf_row_is_uniform_under_mixed_float16(self, mixed_float16_policy):
        # a float16 squared distance overflows to inf at 65504
        d = np.array([[np.inf, np.inf, np.inf, np.inf]], "float16")
        layer = HarMax()
        got = _numpy(layer(d))
        assert got.dtype == np.float16 and layer.compute_dtype == "float16"
        np.testing.assert_allclose(got.astype(np.float64), np.full((1, 4), 0.25), atol=1e-3)

    def test_mixed_float16_keeps_the_input_dtype_and_stays_finite(self, mixed_float16_policy):
        d = np.array([[0.0, 1.0, 2.0], [0.5, 1.0, 1.5]], "float16")
        got = _numpy(HarMax()(d))
        assert got.dtype == np.float16
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(got.astype(np.float64).sum(axis=-1), 1.0, atol=1e-3)
        np.testing.assert_allclose(
            got[1].astype(np.float64), _power_form(d[1].astype(np.float64), 1.0), atol=1e-3
        )

    def test_a_nan_input_poisons_its_row_only(self):
        d = np.array([[np.nan, 1.0, 2.0], [1.0, 2.0, 4.0]], "float32")
        got = _numpy(HarMax()(d))
        assert np.all(np.isnan(got[0])) and np.all(np.isfinite(got[1]))


class TestHarMaxIntegerInput:
    """A non-float input is cast to the compute dtype; it used to return zeros."""

    @pytest.mark.parametrize("dtype", ["int32", "int64", "uint8"])
    def test_integer_distances_give_the_float_answer(self, dtype):
        d = np.array([[1, 2, 4]]).astype(dtype)
        got = _numpy(HarMax()(keras.ops.convert_to_tensor(d)))
        assert got.dtype == np.float32
        np.testing.assert_allclose(got[0], _power_form(np.array([1.0, 2.0, 4.0]), 1.0), atol=1e-6)

    def test_the_output_dtype_is_the_layers_compute_dtype(self):
        d = keras.ops.convert_to_tensor(np.array([[1, 2, 4]], "int32"))
        assert _numpy(HarMax(dtype="float64")(d)).dtype == np.float64
        assert _numpy(HarMax(dtype="float16")(d)).dtype == np.float16

    def test_a_float64_array_through_a_default_layer_comes_back_as_the_compute_dtype(self):
        d = np.array([[1.0, 2.0, 4.0]])
        assert d.dtype == np.float64
        assert _numpy(HarMax()(d)).dtype == np.float32
        assert _numpy(HarMax(dtype="float64")(d)).dtype == np.float64


class TestHarMaxLogitMask:
    """``logit_mask`` drops entries like ``keras.layers.Softmax(mask=...)`` does."""

    @staticmethod
    def _inputs(shape, seed=0):
        rng = np.random.default_rng(seed)
        d = np.abs(rng.standard_normal(shape)).astype("float32") + 0.05
        keep = rng.random(shape) > 0.4
        return d, keep

    @pytest.mark.parametrize("axis", [-1, 1])
    def test_parity_with_keras_softmax_on_the_same_logits(self, axis):
        d, keep = self._inputs((4, 6, 5))
        n = 2.0
        got = _numpy(HarMax(n=n, axis=axis)(d, logit_mask=keep))
        logits = (-n * np.log(np.maximum(d, 1e-8))).astype("float32")
        expected = _numpy(keras.layers.Softmax(axis=axis)(logits, mask=keep))
        np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0)

    def test_masked_entries_are_exactly_zero_and_rows_still_sum_to_one(self):
        d, keep = self._inputs((8, 7))
        keep[:, 0] = True
        got = _numpy(HarMax(n=1.5)(d, logit_mask=keep))
        assert np.all(got[~keep] == 0.0)
        np.testing.assert_allclose(got.sum(axis=-1), 1.0, atol=1e-6)

    def test_the_kept_entries_are_the_harmax_of_the_kept_distances(self):
        d = np.array([[1.0, 2.0, 4.0, 8.0]], "float32")
        keep = np.array([[True, False, True, False]])
        got = _numpy(HarMax(n=2.0)(d, logit_mask=keep)).astype(np.float64)
        np.testing.assert_allclose(got[0, [0, 2]], _power_form(np.array([1.0, 4.0]), 2.0), atol=1e-6)

    def test_a_fully_masked_row_is_uniform_like_keras_softmax(self):
        d = np.array([[1.0, 2.0, 4.0]], "float32")
        keep = np.zeros((1, 3), bool)
        got = _numpy(HarMax()(d, logit_mask=keep))
        np.testing.assert_allclose(got, np.full((1, 3), 1 / 3), atol=1e-6)
        expected = _numpy(keras.layers.Softmax()(-np.log(d), mask=keep))
        np.testing.assert_allclose(got, expected, atol=1e-6)

    def test_a_mask_that_broadcasts_over_the_batch_axis(self):
        d, _ = self._inputs((4, 6))
        keep = np.array([[True, True, True, False, False, False]])
        got = _numpy(HarMax()(d, logit_mask=keep))
        assert np.all(got[:, 3:] == 0.0)
        np.testing.assert_allclose(got.sum(axis=-1), 1.0, atol=1e-6)

    def test_a_zero_one_mask_works_like_a_bool_one(self):
        d, keep = self._inputs((3, 5))
        keep[:, 0] = True
        np.testing.assert_array_equal(
            _numpy(HarMax()(d, logit_mask=keep.astype("float32"))),
            _numpy(HarMax()(d, logit_mask=keep)),
        )

    def test_the_masked_gradient_is_zero_and_finite(self):
        d = keras.ops.convert_to_tensor(np.array([[1.0, 2.0, 4.0]], "float32"))
        keep = np.array([[True, True, False]])
        with tf.GradientTape() as tape:
            tape.watch(d)
            loss = keras.ops.sum(HarMax()(d, logit_mask=keep)[:, 0])
        grad = _numpy(tape.gradient(loss, d))
        assert np.all(np.isfinite(grad)) and grad[0, 2] == 0.0 and grad[0, 0] != 0.0

    def test_no_call_signature_has_a_parameter_named_mask(self):
        import inspect

        assert "mask" not in inspect.signature(HarMax.call).parameters
        assert "logit_mask" in inspect.signature(HarMax.call).parameters


class TestHarMaxMaskAndAxisArguments:
    def test_the_layer_supports_masking_and_carries_the_mask(self):
        layer = HarMax()
        assert layer.supports_masking is True
        mask = np.array([[True, False]])
        assert layer.compute_mask(np.zeros((1, 2, 3), "float32"), mask) is mask

    def test_an_implicit_keras_mask_is_carried_without_a_warning(self):
        import warnings

        embedded = keras.layers.Embedding(10, 6, mask_zero=True)(
            np.array([[3, 2, 0, 0], [1, 4, 5, 0]])
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = HarMax()(embedded)
        assert out._keras_mask is not None
        assert np.all(np.isfinite(_numpy(out)))

    def test_a_numpy_integer_axis_is_stored_as_a_python_int(self):
        layer = HarMax(axis=np.int64(1))
        assert type(layer.axis) is int and layer.axis == 1
        assert type(layer.get_config()["axis"]) is int

    @pytest.mark.parametrize("bad", [True, False, 1.0, "1", None])
    def test_a_non_integer_axis_is_rejected_as_value_and_type_error(self, bad):
        with pytest.raises(ValueError):
            HarMax(axis=bad)
        with pytest.raises(TypeError):
            HarMax(axis=bad)

    def test_numpy_scalars_in_the_config_are_stored_as_python_floats(self):
        import json

        layer = HarMax(n=np.float32(2.0), epsilon=np.float64(1e-6))
        config = layer.get_config()
        assert type(config["n"]) is float and type(config["epsilon"]) is float
        rebuilt = HarMax.from_config(json.loads(json.dumps(config)))
        assert rebuilt.n == 2.0 and rebuilt.epsilon == 1e-6


class TestHarMaxDocstringClaims:
    def test_it_equals_the_inverse_power_form(self):
        rng = np.random.default_rng(11)
        d = np.abs(rng.standard_normal((6, 9))) + 0.05
        for n in (0.5, 1.0, 3.0):
            got = _numpy(HarMax(n=n, dtype="float64")(d))
            np.testing.assert_allclose(got, _power_form(d, n), atol=1e-12, rtol=0)

    def test_it_is_scale_invariant_away_from_the_floor(self):
        d = np.abs(np.random.default_rng(12).standard_normal((4, 6))) + 0.05
        layer = HarMax(n=2.0, dtype="float64")
        np.testing.assert_allclose(_numpy(layer(1e3 * d)), _numpy(layer(d)), atol=1e-12, rtol=0)

    def test_squared_distances_with_half_the_exponent_equal_distances_with_n(self):
        d = np.abs(np.random.default_rng(13).standard_normal((4, 6))) + 0.05
        np.testing.assert_allclose(
            _numpy(HarMax(n=1.0, dtype="float64")(d ** 2)),
            _numpy(HarMax(n=2.0, dtype="float64")(d)),
            atol=1e-12, rtol=0,
        )

    def test_the_ratio_of_two_entries_is_the_inverse_distance_ratio_to_the_power_n(self):
        d = np.array([[1.0, 2.0, 5.0]])
        for n in (1.0, 2.5):
            got = _numpy(HarMax(n=n, dtype="float64")(d))[0]
            np.testing.assert_allclose(got[0] / got[1], 2.0 ** n, rtol=1e-12)

    def test_n_one_is_flat_over_many_similar_distances_and_a_larger_n_is_not(self):
        d = np.random.default_rng(0).uniform(0.5, 1.5, (1, 1000)).astype("float32")
        flat = _numpy(HarMax(n=1.0)(d)).max() * 1000
        sharp = _numpy(HarMax(n=8.0)(d)).max() * 1000
        # the largest probability is 1.86 times the uniform 1/K at n=1 (measured), 15.3 at n=8
        assert flat < 3.0 < 10.0 < sharp

    def test_a_negative_input_wins_and_cannot_be_corrected(self):
        # documented out of contract: it clips to the floor, so its gradient is exactly zero
        d = keras.ops.convert_to_tensor(np.array([[-5.0, 1.0, 2.0]], "float32"))
        with tf.GradientTape() as tape:
            tape.watch(d)
            p = HarMax()(d)
            loss = keras.ops.sum(p[:, 0])
        np.testing.assert_allclose(_numpy(p)[0, 0], 1.0, atol=1e-6)
        assert _numpy(tape.gradient(loss, d))[0, 0] == 0.0
