"""Tests for ``scalable_softmax`` and the ``ScalableSoftmax`` layer.

Covers the closed forms against an independent float64 NumPy oracle, the
per-row ``n`` taken from a mask (causal ``i + 1``), the fully masked row, the
entropy-invariant special case, construction and axis validation, the
``head_axis`` weights, the shape and config contract, a ``.keras`` round trip
compared on values, unknown (``None``) lengths, the dtype floor in both
directions, gradient flow, XLA agreement, the factory, ``ProbabilityOutput``
and the package export contract.

The package ``__init__`` is imported only by the export-contract arm; every
other arm imports the subject from its defining module.
"""

import os
import tempfile

import numpy as np
import keras
import pytest
import tensorflow as tf

import dl_techniques.layers.activations as activations
from dl_techniques.layers.activations.factory import (
    STRICT_DROPPED_KEY_MARKER,
    create_activation_layer,
)
from dl_techniques.layers.activations.probability_output import ProbabilityOutput
from dl_techniques.layers.activations.scalable_softmax import (
    ScalableSoftmax,
    scalable_softmax,
)

# ---------------------------------------------------------------------
# Independent float64 oracle.
#
# Written from the paper's definition, not from the module under test. No
# `keras.` call appears in the body: an oracle that reaches for
# `keras.ops.softmax` would reproduce the implementation's own arithmetic.
# ---------------------------------------------------------------------


def _reference_ssmax(
        z: np.ndarray,
        scale: np.ndarray,
        bias: np.ndarray = 0.0,
        keep: np.ndarray = None,
        min_length: float = 1.0,
) -> np.ndarray:
    """SSMax along the last axis, in float64 NumPy.

    :param z: logits, any shape.
    :type z: numpy.ndarray
    :param scale: ``s``, broadcastable to ``z``.
    :type scale: numpy.ndarray
    :param bias: ``b``, broadcastable to ``z``.
    :type bias: numpy.ndarray
    :param keep: boolean mask broadcastable to ``z``, True = valid.
    :type keep: numpy.ndarray
    :param min_length: lower clamp on ``n``.
    :type min_length: float
    :return: probabilities, float64. Masked entries and fully masked rows are 0.
    :rtype: numpy.ndarray
    """
    z = np.asarray(z, dtype=np.float64)
    if keep is None:
        keep_full = np.ones(z.shape, dtype=bool)
    else:
        keep_full = np.broadcast_to(np.asarray(keep, dtype=bool), z.shape)
    n = keep_full.sum(axis=-1, keepdims=True).astype(np.float64)
    multiplier = scale * np.log(np.maximum(n, min_length)) + bias
    scaled = np.where(keep_full, z * multiplier, -np.inf)
    row_max = np.max(np.where(keep_full, scaled, -np.inf), axis=-1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    e = np.where(keep_full, np.exp(scaled - row_max), 0.0)
    total = e.sum(axis=-1, keepdims=True)
    return np.where(total > 0, e / np.where(total > 0, total, 1.0), 0.0)


def _softmax(z: np.ndarray) -> np.ndarray:
    """Plain softmax along the last axis in float64 NumPy."""
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _np(t) -> np.ndarray:
    """Convert a backend tensor to NumPy."""
    return keras.ops.convert_to_numpy(t)


@pytest.fixture
def scores() -> np.ndarray:
    """Attention-shaped scores ``(batch, heads, q_len, k_len)``."""
    return np.random.default_rng(0).standard_normal((2, 3, 4, 6)).astype("float32")


# ---------------------------------------------------------------------
# Closed forms and the mechanism.
# ---------------------------------------------------------------------


class TestScalableSoftmaxMath:
    """The numbers against the oracle."""

    def test_default_scale_is_softmax_of_log_k_times_logits(self, scores) -> None:
        """``s = 1``, ``b = 0``, no mask: ``softmax(log(K) * z)``."""
        y = _np(ScalableSoftmax()(scores))
        expected = _softmax(np.log(6.0) * scores.astype(np.float64))
        np.testing.assert_allclose(y, expected, atol=1e-6, rtol=0.0)

    def test_it_is_not_plain_softmax(self, scores) -> None:
        """Anti-vacuity: the scaling changes the output by a visible margin."""
        y = _np(ScalableSoftmax()(scores))
        plain = _softmax(scores.astype(np.float64))
        assert np.abs(y - plain).max() > 1e-2

    def test_the_function_matches_the_oracle_with_scale_and_bias(self, scores) -> None:
        """A non-trivial ``s`` and ``b`` reach the result."""
        y = _np(scalable_softmax(scores, 0.7, bias=0.4))
        expected = _reference_ssmax(scores, 0.7, 0.4)
        np.testing.assert_allclose(y, expected, atol=1e-6, rtol=0.0)

    def test_rows_sum_to_one(self, scores) -> None:
        """The output is a distribution along ``axis``."""
        y = _np(ScalableSoftmax(axis=-2)(scores))
        np.testing.assert_allclose(y.sum(axis=-2), 1.0, atol=1e-6, rtol=0.0)

    def test_a_longer_axis_gives_a_sharper_distribution(self) -> None:
        """The point of the method: the top probability does not decay as 1/n.

        The same logit gap on a short and a long row. Plain softmax's top
        probability falls with ``n``; SSMax's falls much less.
        """
        def top(n: int, ssmax: bool) -> float:
            z = np.zeros((1, n), dtype="float32")
            z[0, 0] = 1.0
            y = _np(ScalableSoftmax()(z)) if ssmax else _softmax(z.astype(np.float64))
            return float(y[0, 0])

        assert top(512, ssmax=False) < 0.01
        assert top(512, ssmax=True) > 5 * top(512, ssmax=False)

    def test_a_single_valid_position_gets_probability_one(self) -> None:
        """``n = 1`` clamps ``log n`` to 0 and the softmax of one entry is 1.

        Done through a mask: Keras warns on a softmax over an axis of size 1.
        """
        z = np.array([[3.0, -2.0, 1.0, 0.5]], dtype="float32")
        keep = np.array([[0, 1, 0, 0]], dtype=bool)
        y = _np(ScalableSoftmax()(z, logit_mask=keep))
        np.testing.assert_allclose(y, [[0.0, 1.0, 0.0, 0.0]], atol=1e-7, rtol=0.0)

    def test_the_entropy_invariant_special_case_is_identity_at_train_length(self) -> None:
        """``Constant(1 / log L)`` with a frozen scale equals softmax at ``n = L``."""
        length = 6
        z = np.random.default_rng(1).standard_normal((4, length)).astype("float32")
        layer = ScalableSoftmax(
            trainable_scale=False,
            scale_initializer=keras.initializers.Constant(1.0 / np.log(length)),
        )
        np.testing.assert_allclose(
            _np(layer(z)), _softmax(z.astype(np.float64)), atol=1e-6, rtol=0.0
        )
        assert layer.trainable_weights == []


class TestScalableSoftmaxMask:
    """``n`` is the count of valid positions."""

    def test_causal_mask_uses_i_plus_one_per_row(self) -> None:
        """Row ``i`` of a causal mask scales by ``log(i + 1)``."""
        z = np.random.default_rng(2).standard_normal((2, 5, 5)).astype("float32")
        keep = np.tril(np.ones((5, 5), dtype=bool))[None]
        y = _np(ScalableSoftmax()(z, logit_mask=keep))
        expected = _reference_ssmax(z, 1.0, 0.0, keep=keep)
        np.testing.assert_allclose(y, expected, atol=1e-6, rtol=0.0)
        assert np.all(y[:, np.triu_indices(5, 1)[0], np.triu_indices(5, 1)[1]] == 0.0)

    def test_the_mask_changes_n_not_only_the_support(self) -> None:
        """Anti-vacuity: masking differs from scaling by the padded length."""
        z = np.random.default_rng(3).standard_normal((1, 8)).astype("float32")
        keep = np.array([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=bool)
        masked = _np(ScalableSoftmax()(z, logit_mask=keep))
        padded_n = _reference_ssmax(z[:, :3], np.log(8.0) / np.log(3.0), 0.0)
        np.testing.assert_allclose(masked[:, :3], _reference_ssmax(z[:, :3], 1.0), atol=1e-6, rtol=0.0)
        assert np.abs(masked[:, :3] - padded_n).max() > 1e-3

    def test_a_fully_masked_row_is_exact_zeros(self) -> None:
        """No valid position gives zeros, not a uniform row and not NaN."""
        z = np.random.default_rng(4).standard_normal((3, 4)).astype("float32")
        keep = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=bool)
        y = _np(ScalableSoftmax()(z, logit_mask=keep))
        assert np.all(np.isfinite(y))
        assert np.all(y[1] == 0.0)
        np.testing.assert_allclose(y[[0, 2]].sum(axis=-1), 1.0, atol=1e-6, rtol=0.0)

    def test_a_float_mask_is_read_as_keep_where_nonzero(self) -> None:
        """0/1 float masks behave like boolean ones."""
        z = np.random.default_rng(5).standard_normal((2, 4)).astype("float32")
        keep = np.array([[1, 1, 0, 1], [1, 0, 0, 0]], dtype=bool)
        np.testing.assert_array_equal(
            _np(ScalableSoftmax()(z, logit_mask=keep.astype("float32"))),
            _np(ScalableSoftmax()(z, logit_mask=keep)),
        )


def _embedding_masked(batch: int, steps: int, features: int):
    """An ``Embedding(mask_zero=True)`` output (batch, steps, features) with real padding."""
    rng = np.random.default_rng(3)
    ids = rng.integers(1, 40, size=(batch, steps))
    ids[::2, steps // 2:] = 0
    embedding = keras.layers.Embedding(
        40,
        features,
        mask_zero=True,
        embeddings_initializer=keras.initializers.RandomNormal(0.0, 1.0, seed=5),
    )
    return ids, embedding(ids)


class TestScalableSoftmaxKerasMask:
    """``mask`` belongs to Keras; the explicit per-logit argument is ``logit_mask`` (B4)."""

    def test_no_call_signature_has_a_parameter_named_mask(self) -> None:
        """Keras fills a ``mask`` parameter from the input's ``_keras_mask``."""
        import inspect

        assert "mask" not in inspect.signature(ScalableSoftmax.call).parameters
        assert "mask" not in inspect.signature(scalable_softmax).parameters
        assert "logit_mask" in inspect.signature(ScalableSoftmax.call).parameters
        assert "logit_mask" in inspect.signature(scalable_softmax).parameters

    def test_the_function_refuses_the_old_keyword(self) -> None:
        with pytest.raises(TypeError):
            scalable_softmax(np.ones((1, 4), "float32"), 1.0, mask=np.ones((1, 4), bool))

    def test_the_layer_declares_that_it_supports_masking(self) -> None:
        assert ScalableSoftmax().supports_masking is True

    @pytest.mark.parametrize("shape", [(2, 6, 8), (8, 8, 8)])
    def test_an_implicit_timestep_mask_is_carried_and_never_applied(self, shape) -> None:
        """T != C raised InvalidArgumentError; B == T == C zeroed whole class columns."""
        ids, masked = _embedding_masked(*shape)
        layer = ScalableSoftmax()

        out = layer(masked)

        np.testing.assert_array_equal(_np(out._keras_mask), ids != 0)
        unmasked = layer(keras.ops.convert_to_tensor(_np(masked)))
        np.testing.assert_array_equal(_np(out), _np(unmasked))
        np.testing.assert_allclose(_np(out).sum(axis=-1), 1.0, atol=1e-5, rtol=0.0)

    def test_an_explicit_logit_mask_wins_over_an_implicit_mask(self) -> None:
        """Both present: ``n`` and the zeros come from ``logit_mask`` only."""
        _, masked = _embedding_masked(2, 6, 8)
        keep = np.zeros((2, 6, 8), dtype=bool)
        keep[..., :3] = True

        out = _np(ScalableSoftmax()(masked, logit_mask=keep))

        expected = _reference_ssmax(_np(masked), 1.0, keep=keep)
        np.testing.assert_allclose(out, expected, atol=1e-6, rtol=0.0)
        assert np.all(out[..., 3:] == 0.0)


class TestScalableSoftmaxTrainableBias:
    """``trainable_bias`` defaults to ``trainable_scale`` and can differ from it (B8h)."""

    def test_the_default_follows_trainable_scale(self, scores) -> None:
        for trainable_scale in (True, False):
            layer = ScalableSoftmax(use_bias=True, trainable_scale=trainable_scale)
            layer(scores)
            assert layer.trainable_bias is trainable_scale
            assert layer.bias.trainable is trainable_scale

    def test_a_frozen_scale_with_a_trainable_bias(self, scores) -> None:
        layer = ScalableSoftmax(use_bias=True, trainable_scale=False, trainable_bias=True)
        layer(scores)
        assert layer.scale.trainable is False
        assert layer.bias.trainable is True
        assert [w.path for w in layer.trainable_weights] == [layer.bias.path]

    def test_a_trainable_scale_with_a_frozen_bias(self, scores) -> None:
        layer = ScalableSoftmax(use_bias=True, trainable_scale=True, trainable_bias=False)
        layer(scores)
        assert layer.scale.trainable is True
        assert layer.bias.trainable is False

    def test_the_resolved_flag_is_serialized_and_round_trips(self, scores) -> None:
        layer = ScalableSoftmax(use_bias=True, trainable_scale=False, trainable_bias=True)
        config = layer.get_config()
        assert config["trainable_bias"] is True
        assert ScalableSoftmax.from_config(config).trainable_bias is True
        assert ScalableSoftmax(trainable_scale=False).get_config()["trainable_bias"] is False

    def test_a_regularizer_on_a_frozen_weight_adds_no_loss(self, scores) -> None:
        """The docstring claim of B9: a regularizer does nothing on a non-trainable weight."""
        frozen = ScalableSoftmax(
            use_bias=True,
            trainable_scale=False,
            scale_regularizer=keras.regularizers.L2(1.0),
            bias_regularizer=keras.regularizers.L2(1.0),
        )
        frozen(scores)
        assert frozen.losses == []

        trainable = ScalableSoftmax(
            use_bias=True,
            scale_regularizer=keras.regularizers.L2(1.0),
            bias_regularizer=keras.regularizers.L2(1.0),
        )
        trainable(scores)
        assert len(trainable.losses) == 2

    @pytest.mark.parametrize("bad", ["yes", 1, 0.0])
    def test_a_non_bool_flag_is_rejected(self, bad) -> None:
        with pytest.raises(ValueError, match="trainable_bias"):
            ScalableSoftmax(trainable_bias=bad)


# ---------------------------------------------------------------------
# Construction, validation, weights and config.
# ---------------------------------------------------------------------


class TestScalableSoftmaxLayer:
    """Construction, validation, weights, shapes, config."""

    @pytest.mark.parametrize("axis", [True, 1.0, "1", None])
    def test_a_bad_axis_type_is_rejected(self, axis) -> None:
        with pytest.raises(ValueError, match="axis must be an integer"):
            ScalableSoftmax(axis=axis)

    @pytest.mark.parametrize("head_axis", [True, 1.0, "1"])
    def test_a_bad_head_axis_type_is_rejected(self, head_axis) -> None:
        with pytest.raises(ValueError, match="head_axis must be an integer"):
            ScalableSoftmax(head_axis=head_axis)

    def test_head_axis_equal_to_axis_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="head_axis must differ"):
            ScalableSoftmax(axis=-1, head_axis=-1)

    def test_head_axis_aliasing_axis_is_rejected_at_build(self) -> None:
        """``-1`` and ``3`` are the same dimension of a rank-4 input."""
        layer = ScalableSoftmax(axis=-1, head_axis=3)
        with pytest.raises(ValueError, match="same dimension"):
            layer.build((None, 3, 4, 6))

    @pytest.mark.parametrize("min_length", [0.5, 0.0, -1.0, float("nan"), float("inf"), True, "1"])
    def test_a_bad_min_length_is_rejected(self, min_length) -> None:
        with pytest.raises(ValueError, match="min_length"):
            ScalableSoftmax(min_length=min_length)

    def test_flags_must_be_bools(self) -> None:
        with pytest.raises(ValueError, match="use_bias"):
            ScalableSoftmax(use_bias=1)
        with pytest.raises(ValueError, match="trainable_scale"):
            ScalableSoftmax(trainable_scale="yes")

    def test_axis_out_of_range_raises_in_call_and_compute_output_shape(self) -> None:
        layer = ScalableSoftmax(axis=3)
        with pytest.raises(ValueError, match="out of range"):
            layer(np.zeros((2, 4), dtype="float32"))
        with pytest.raises(ValueError, match="out of range"):
            ScalableSoftmax(axis=3).compute_output_shape((2, 4))

    def test_head_axis_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="head_axis=5 is out of range"):
            ScalableSoftmax(head_axis=5)(np.zeros((2, 3, 4), dtype="float32"))

    def test_an_undefined_head_dimension_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be defined"):
            ScalableSoftmax(head_axis=1).build((None, None, 6))

    def test_a_head_size_change_after_build_is_rejected(self) -> None:
        layer = ScalableSoftmax(head_axis=1)
        layer(np.zeros((2, 3, 6), dtype="float32"))
        with pytest.raises(ValueError, match="built for 3"):
            layer(np.zeros((2, 4, 6), dtype="float32"))

    def test_compute_output_shape_on_an_unbuilt_layer_matches_the_realised_shape(
            self, scores
    ) -> None:
        layer = ScalableSoftmax(head_axis=1)
        declared = layer.compute_output_shape(scores.shape)
        assert not layer.built
        assert tuple(declared) == tuple(layer(scores).shape)

    def test_scalar_weights_by_default(self, scores) -> None:
        layer = ScalableSoftmax()
        layer(scores)
        assert [w.shape for w in layer.weights] == [()]
        assert layer.scale is not None and layer.bias is None

    def test_per_head_weights_and_independence(self, scores) -> None:
        """Each head reads its own entry of ``s`` and ``b``."""
        layer = ScalableSoftmax(
            head_axis=1,
            use_bias=True,
            scale_initializer=keras.initializers.Constant(1.0),
        )
        layer(scores)
        assert tuple(layer.scale.shape) == (3,) and tuple(layer.bias.shape) == (3,)
        scale = np.array([0.5, 1.0, 2.0], dtype="float32")
        bias = np.array([0.0, 0.3, -0.2], dtype="float32")
        layer.scale.assign(scale)
        layer.bias.assign(bias)
        y = _np(layer(scores))
        expected = _reference_ssmax(
            scores, scale[None, :, None, None], bias[None, :, None, None]
        )
        np.testing.assert_allclose(y, expected, atol=1e-6, rtol=0.0)

    def test_use_bias_false_has_no_bias_weight(self, scores) -> None:
        layer = ScalableSoftmax(use_bias=False)
        layer(scores)
        assert all("bias" not in w.path for w in layer.weights)

    def test_trainable_scale_false_freezes_both_weights(self, scores) -> None:
        layer = ScalableSoftmax(use_bias=True, trainable_scale=False)
        layer(scores)
        assert len(layer.weights) == 2
        assert layer.trainable_weights == []

    def test_build_is_idempotent(self, scores) -> None:
        layer = ScalableSoftmax()
        layer.build(scores.shape)
        first = layer.scale
        layer.build(scores.shape)
        assert layer.scale is first

    def test_get_config_covers_every_constructor_argument(self) -> None:
        import inspect

        config = ScalableSoftmax().get_config()
        ctor = set(inspect.signature(ScalableSoftmax.__init__).parameters) - {"self", "kwargs"}
        assert ctor <= set(config)

    def test_get_config_round_trip_with_every_argument_non_default(self, scores) -> None:
        layer = ScalableSoftmax(
            axis=-2,
            head_axis=1,
            use_bias=True,
            min_length=2.0,
            trainable_scale=False,
            trainable_bias=True,
            scale_initializer=keras.initializers.Constant(0.3),
            scale_regularizer=keras.regularizers.L2(1e-3),
            scale_constraint=keras.constraints.NonNeg(),
            bias_initializer=keras.initializers.Constant(0.1),
            bias_regularizer=keras.regularizers.L1(1e-3),
            bias_constraint=keras.constraints.MaxNorm(2.0),
            name="ss",
        )
        clone = ScalableSoftmax.from_config(layer.get_config())
        assert clone.get_config() == layer.get_config()
        layer(scores)
        clone(scores)
        np.testing.assert_array_equal(_np(layer(scores)), _np(clone(scores)))

    def test_keras_round_trip_on_values_with_non_default_axes(self, scores) -> None:
        """A ``get_config`` that dropped ``axis`` or ``head_axis`` would fail here."""
        inputs = keras.Input(shape=scores.shape[1:])
        layer = ScalableSoftmax(
            axis=-2,
            head_axis=1,
            use_bias=True,
            scale_initializer=keras.initializers.Constant(0.8),
            bias_initializer=keras.initializers.Constant(0.25),
        )
        model = keras.Model(inputs, layer(inputs))
        before = _np(model(scores, training=False))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "m.keras")
            model.save(path)
            restored = keras.models.load_model(path)
        np.testing.assert_allclose(
            _np(restored(scores, training=False)), before, atol=1e-6, rtol=0.0
        )
        assert any(abs(float(w.numpy().mean()) - 0.8) < 1e-6 for w in restored.weights)

    def test_unknown_lengths_are_read_from_the_tensor(self) -> None:
        """One model, two key lengths: ``n`` is not frozen at trace time."""
        inputs = keras.Input(shape=(3, None, None))
        model = keras.Model(inputs, ScalableSoftmax(head_axis=1)(inputs))
        rng = np.random.default_rng(6)
        for k in (4, 9):
            z = rng.standard_normal((2, 3, 5, k)).astype("float32")
            np.testing.assert_allclose(
                model.predict(z, verbose=0),
                _reference_ssmax(z, 1.0),
                atol=1e-6,
                rtol=0.0,
            )


# ---------------------------------------------------------------------
# Gradients, dtype, XLA.
# ---------------------------------------------------------------------


def test_gradients_reach_scale_bias_and_an_upstream_dense(scores) -> None:
    """``s``, ``b`` and the producer of the logits all receive finite gradient."""
    dense = keras.layers.Dense(6)
    layer = ScalableSoftmax(head_axis=1, use_bias=True)
    x = tf.constant(np.random.default_rng(7).standard_normal((2, 3, 4, 5)).astype("float32"))
    target = tf.constant(scores)
    with tf.GradientTape() as tape:
        out = layer(dense(x))
        loss = tf.reduce_sum(out * target)
    variables = [layer.scale, layer.bias, dense.kernel]
    grads = tape.gradient(loss, variables)
    for variable, grad in zip(variables, grads):
        assert grad is not None, variable.path
        g = grad.numpy()
        assert np.all(np.isfinite(g)) and np.abs(g).max() > 0.0, variable.path


def test_a_float64_caller_is_not_narrowed_to_float32(float64_policy) -> None:
    """Under a genuine float64 policy the reduction stays float64.

    The realised dtypes are asserted first; the layer is built inside the test
    because ``set_floatx`` does not re-point an already-materialised policy.
    Measured against the oracle the shipped path is at float64 resolution, a
    float32 reduction would read about 1e-7.
    """
    x = np.random.default_rng(8).standard_normal((16, 12))
    assert x.dtype == np.float64
    layer = ScalableSoftmax(use_bias=True)
    assert layer.compute_dtype == "float64"
    y = _np(layer(x))
    assert y.dtype == np.float64
    assert layer.scale.dtype == "float64"
    assert np.abs(y - _reference_ssmax(x, 1.0, 0.0)).max() < 1e-12


def test_the_function_keeps_float64_without_a_policy() -> None:
    """The plain function widens only: a float64 tensor comes back float64."""
    x = np.random.default_rng(9).standard_normal((4, 7))
    y = scalable_softmax(tf.constant(x), 1.0)
    assert y.dtype == tf.float64
    assert np.abs(_np(y) - _reference_ssmax(x, 1.0)).max() < 1e-12


def test_a_float16_row_that_overflows_a_half_precision_multiply_stays_finite(
        mixed_float16_policy,
) -> None:
    """Large float16 logits times ``log n`` overflow in float16 but not here.

    The premise is asserted first: the product genuinely overflows float16, so
    a layer that multiplied in half precision would produce ``inf`` and then
    ``nan`` in the softmax. The reduction is widened to float32 and the result
    cast back.
    """
    k = 20
    row = np.zeros((1, k), dtype="float16")
    row[0, 0], row[0, 1], row[0, 2] = 30000.0, 10000.0, -10000.0
    with np.errstate(over="ignore"):
        assert np.isinf(np.float16(30000.0) * np.float16(np.log(k)))

    layer = ScalableSoftmax()
    assert layer.compute_dtype == "float16"
    y = layer(row)
    assert y.dtype == tf.float16
    y = _np(y).astype(np.float64)
    assert np.all(np.isfinite(y))
    np.testing.assert_allclose(y.sum(), 1.0, atol=2e-3, rtol=0.0)
    assert y[0, 0] > 0.99


def test_xla_matches_eager(assert_xla_matches_eager) -> None:
    """A traced ``jit_compile=True`` graph agrees with the eager call, masked and not."""
    x = np.random.default_rng(10).standard_normal((2, 3, 4, 6)).astype("float32")
    deviation = assert_xla_matches_eager(
        ScalableSoftmax(head_axis=1, use_bias=True), x, 1e-6, "ScalableSoftmax"
    )
    assert deviation <= 1e-6


# ---------------------------------------------------------------------
# Factory, ProbabilityOutput and package surface.
# ---------------------------------------------------------------------


class TestActivationFactory:
    """``create_activation_layer('scalable_softmax')`` builds the layer correctly."""

    def test_defaults_reach_the_constructor(self) -> None:
        layer = create_activation_layer("scalable_softmax")
        assert isinstance(layer, ScalableSoftmax)
        assert layer.axis == -1 and layer.head_axis is None and layer.use_bias is False

    def test_every_option_reaches_the_constructor(self) -> None:
        layer = create_activation_layer(
            "scalable_softmax",
            name="ss",
            axis=-2,
            head_axis=1,
            use_bias=True,
            min_length=2.0,
            trainable_scale=False,
            trainable_bias=True,
        )
        assert (layer.axis, layer.head_axis, layer.use_bias) == (-2, 1, True)
        assert layer.min_length == 2.0 and layer.trainable_scale is False
        assert layer.trainable_bias is True
        assert layer.name == "ss"

    def test_an_undeclared_keyword_is_refused(self) -> None:
        with pytest.raises(ValueError) as raised:
            create_activation_layer("scalable_softmax", bogus_key=1)
        assert STRICT_DROPPED_KEY_MARKER in str(raised.value)

    def test_a_bad_value_surfaces_as_a_value_error(self) -> None:
        with pytest.raises(ValueError, match="min_length"):
            create_activation_layer("scalable_softmax", min_length=0.5)


class TestProbabilityOutput:
    """``probability_type='ssmax'`` delegates to ``ScalableSoftmax`` and forwards ``logit_mask``."""

    @pytest.mark.parametrize("key", ["ssmax", "scalable_softmax", "SSMax"])
    def test_the_keys_build_the_layer(self, key) -> None:
        layer = ProbabilityOutput(probability_type=key)
        assert isinstance(layer.strategy_layer, ScalableSoftmax)

    def test_type_config_reaches_the_strategy(self) -> None:
        layer = ProbabilityOutput(
            probability_type="ssmax", type_config={"head_axis": 1, "use_bias": True}
        )
        assert layer.strategy_layer.head_axis == 1 and layer.strategy_layer.use_bias

    def test_the_logit_mask_is_forwarded_and_defines_n(self) -> None:
        z = np.random.default_rng(11).standard_normal((2, 6)).astype("float32")
        keep = np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=bool)
        y = _np(ProbabilityOutput(probability_type="ssmax")(z, logit_mask=keep))
        np.testing.assert_allclose(y, _reference_ssmax(z, 1.0, keep=keep), atol=1e-6, rtol=0.0)

    def test_the_output_shape_and_serialization(self, scores) -> None:
        layer = ProbabilityOutput(probability_type="ssmax", type_config={"head_axis": 1})
        assert tuple(layer.compute_output_shape(scores.shape)) == scores.shape
        clone = ProbabilityOutput.from_config(layer.get_config())
        np.testing.assert_array_equal(_np(layer(scores)), _np(clone(scores)))


class TestExportContract:
    """The package surface after ``scalable_softmax`` and ``ScalableSoftmax``."""

    def test_both_names_are_exported(self) -> None:
        assert "scalable_softmax" in activations.__all__
        assert "ScalableSoftmax" in activations.__all__
        assert activations.ScalableSoftmax is ScalableSoftmax
        assert activations.scalable_softmax is scalable_softmax

    def test_the_registry_key_is_declared(self) -> None:
        assert "scalable_softmax" in activations.get_activation_info()
