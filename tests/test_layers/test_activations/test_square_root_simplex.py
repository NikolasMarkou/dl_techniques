"""Tests for ``square_root_simplex``, ``log_square_root_simplex`` and ``SquareRootSimplex``.

The references are numpy float64 and hand-derived; none of them calls the code under
test. The revival counts were first reproduced by an independent numpy replica with
hand-written gradients (4471 softmax steps, 10 square-root steps); the tests assert the
separation (at most 15 against at least 4000), not the counts.
"""

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.activations import (
    ProbabilityOutput,
    SquareRootSimplex,
    create_activation_layer,
    log_square_root_simplex,
    square_root_simplex,
)
from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
)
from dl_techniques.utils.dtype_policy import mask_sentinel


def _coordinates(dtype="float64", shape=(5, 7), seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(dtype)


def _reference(u, keep=None):
    """Numpy float64 ``u**2 / sum(u**2)`` over the kept entries of the last axis."""
    sq = np.asarray(u, "float64") ** 2
    if keep is not None:
        sq = sq * keep
    return sq / sq.sum(axis=-1, keepdims=True)


def _grad(fn, u, weights=None):
    """Gradient of ``sum(weights * fn(u))`` in ``u``, as numpy."""
    x = tf.constant(u)
    with tf.GradientTape() as tape:
        tape.watch(x)
        out = fn(x)
        if weights is not None:
            out = out * tf.constant(weights, out.dtype)
        loss = tf.reduce_sum(out)
    return tape.gradient(loss, x).numpy()


# ---------------------------------------------------------------------


class TestValues:

    @pytest.mark.parametrize(("dtype", "atol"), [("float32", 1e-6), ("float64", 1e-14)])
    def test_the_probabilities_are_the_normalised_squares(self, dtype, atol):
        u = _coordinates(dtype)
        p = keras.ops.convert_to_numpy(square_root_simplex(keras.ops.convert_to_tensor(u)))
        assert p.dtype == np.dtype(dtype)
        np.testing.assert_allclose(p, _reference(u), atol=atol, rtol=0)

    @pytest.mark.parametrize(("dtype", "atol"), [("float32", 2e-6), ("float64", 1e-14)])
    def test_rows_sum_to_one(self, dtype, atol):
        u = _coordinates(dtype, shape=(32, 64))
        p = keras.ops.convert_to_numpy(square_root_simplex(keras.ops.convert_to_tensor(u)))
        assert np.all(p >= 0)
        np.testing.assert_allclose(p.astype("float64").sum(axis=-1), 1.0, atol=atol, rtol=0)

    @pytest.mark.parametrize("narrow", ["float16", "bfloat16"])
    def test_a_narrow_input_is_computed_in_float32(self, narrow):
        """300**2 is 90000, past float16's maximum of 65504: squared natively it is inf."""
        u = tf.constant([[300.0, 300.0, 0.0, 0.0]], dtype=narrow)
        p = square_root_simplex(u)
        assert keras.backend.backend() == "tensorflow" and p.dtype == tf.as_dtype(narrow)
        np.testing.assert_array_equal(
            tf.cast(p, "float32").numpy(), np.array([[0.5, 0.5, 0.0, 0.0]], "float32")
        )

    def test_rows_sum_to_one_for_a_mixed_float16_input(self):
        layer = SquareRootSimplex(dtype="mixed_float16")
        out = layer(_coordinates("float32", shape=(16, 8)))
        assert keras.ops.convert_to_numpy(out).dtype == np.float16
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(out).astype("float64").sum(axis=-1), 1.0,
            atol=4e-3, rtol=0,
        )

    def test_a_float64_layer_returns_float64(self):
        out = SquareRootSimplex(dtype="float64")(_coordinates("float64"))
        assert keras.ops.convert_to_numpy(out).dtype == np.float64

    def test_a_zero_coordinate_has_probability_exactly_zero(self):
        p = keras.ops.convert_to_numpy(square_root_simplex(np.array([[0.0, 1.0, 2.0]], "float32")))
        assert p[0, 0] == 0.0

    @pytest.mark.parametrize("axis", [0, 1, -2])
    def test_another_axis(self, axis):
        u = _coordinates(shape=(3, 5, 4))
        sq = u ** 2
        expected = sq / sq.sum(axis=axis, keepdims=True)
        got = keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u), axis=axis))
        np.testing.assert_allclose(got, expected, atol=1e-14, rtol=0)

    def test_one_entry(self):
        u = np.array([[-0.3], [5.0]])
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u))), np.ones((2, 1))
        )
        np.testing.assert_allclose(
            _grad(square_root_simplex, u, np.array([[2.0], [3.0]])), 0.0, atol=1e-15, rtol=0
        )


class TestInvariance:

    @pytest.mark.parametrize("fn", [square_root_simplex, log_square_root_simplex])
    def test_the_sign_of_a_coordinate_is_not_read(self, fn):
        u = _coordinates()
        signs = np.random.default_rng(1).choice([-1.0, 1.0], size=u.shape)
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(fn(tf.constant(u * signs))),
            keras.ops.convert_to_numpy(fn(tf.constant(u))),
        )

    @pytest.mark.parametrize("fn", [square_root_simplex, log_square_root_simplex])
    @pytest.mark.parametrize("scale", [1e-30, 1e-6, 3.7, 1e30])
    def test_the_scale_of_a_row_is_not_read(self, fn, scale):
        """At 1e-30 the float32 square is 0 and at 1e30 it is inf, without the max-abs scaling."""
        u = np.abs(_coordinates("float64")) + 0.1
        base = keras.ops.convert_to_numpy(fn(tf.constant(u.astype("float32"))))
        scaled = keras.ops.convert_to_numpy(fn(tf.constant((u * scale).astype("float32"))))
        np.testing.assert_allclose(scaled, base, atol=2e-6, rtol=2e-6)

    def test_each_row_has_its_own_scale(self):
        u = np.array([[1e-25, 2e-25], [1e25, 2e25]], "float32")
        p = keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u)))
        np.testing.assert_allclose(p, [[0.2, 0.8], [0.2, 0.8]], atol=1e-6, rtol=0)


class TestLogForm:

    @pytest.mark.parametrize(("dtype", "rtol"), [("float32", 2e-5), ("float64", 1e-12)])
    def test_exp_of_the_log_form_is_the_probability_form(self, dtype, rtol):
        u = _coordinates(dtype, shape=(16, 8))
        u[0, 3] = 0.0
        u[5, :2] = 0.0
        x = tf.constant(u)
        p = keras.ops.convert_to_numpy(square_root_simplex(x))
        log_p = keras.ops.convert_to_numpy(log_square_root_simplex(x))
        assert log_p.dtype == np.dtype(dtype)
        tiny = np.finfo(dtype).tiny
        np.testing.assert_allclose(np.exp(log_p), p, rtol=rtol, atol=8 * tiny)

    def test_a_zero_coordinate_is_the_floor_not_minus_infinity(self):
        log_p = keras.ops.convert_to_numpy(
            log_square_root_simplex(np.array([[0.0, 1.0]], "float32"))
        )
        np.testing.assert_allclose(log_p[0, 0], np.log(np.finfo("float32").tiny), rtol=1e-6)

    def test_the_log_form_matches_numpy_on_healthy_coordinates(self):
        u = np.abs(_coordinates()) + 0.1
        got = keras.ops.convert_to_numpy(log_square_root_simplex(tf.constant(u)))
        np.testing.assert_allclose(got, np.log(_reference(u)), atol=1e-12, rtol=0)

    @pytest.mark.parametrize("int_dtype", ["int32", "int64", "bool"])
    def test_an_integer_input_is_promoted_to_floatx(self, int_dtype):
        x = (np.arange(24).reshape(4, 6) % 3).astype(int_dtype)
        got = keras.ops.convert_to_numpy(log_square_root_simplex(tf.constant(x)))
        expected = keras.ops.convert_to_numpy(
            log_square_root_simplex(tf.constant(x.astype(keras.config.floatx())))
        )
        assert got.dtype == np.dtype(keras.config.floatx())
        assert np.all(np.isfinite(got))
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("fn", [square_root_simplex, log_square_root_simplex])
    @pytest.mark.parametrize(
        "value",
        [np.ones((2, 3), "complex64"), np.ones((2, 3), "complex128"), np.full((2, 3), "a")],
        ids=["complex64", "complex128", "str"],
    )
    def test_a_complex_or_string_input_is_refused(self, fn, value):
        with pytest.raises(ActivationArgumentTypeError):
            fn(value)


class TestEdgeRows:

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_an_all_zero_row_is_uniform(self, dtype):
        u = np.zeros((2, 5), dtype)
        u[1] = [1.0, 1.0, 0.0, 0.0, 0.0]
        p = keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u)))
        np.testing.assert_allclose(p[0], 0.2, atol=1e-7, rtol=0)
        np.testing.assert_allclose(p[1], [0.5, 0.5, 0, 0, 0], atol=1e-7, rtol=0)
        log_p = keras.ops.convert_to_numpy(log_square_root_simplex(tf.constant(u)))
        np.testing.assert_allclose(log_p[0], -np.log(5.0), atol=1e-6, rtol=0)

    def test_an_all_zero_kept_row_is_uniform_over_the_kept_entries(self):
        u = np.array([[0.0, 0.0, 0.0, 7.0, -2.0]], "float32")
        keep = np.array([[1, 1, 1, 0, 0]], bool)
        p = keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u), logit_mask=keep))
        np.testing.assert_allclose(p, [[1 / 3, 1 / 3, 1 / 3, 0, 0]], atol=1e-7, rtol=0)
        assert np.all(p[0, 3:] == 0.0)
        log_p = keras.ops.convert_to_numpy(log_square_root_simplex(tf.constant(u), logit_mask=keep))
        np.testing.assert_allclose(log_p[0, :3], -np.log(3.0), atol=1e-6, rtol=0)
        assert np.all(log_p[0, 3:] == np.float32(mask_sentinel("float32")))

    def test_an_emptied_row_is_uniform_over_all_entries(self):
        u = np.array([[1.0, 2.0, 3.0, 0.5]], "float32")
        keep = np.zeros((1, 4), bool)
        p = keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u), logit_mask=keep))
        np.testing.assert_array_equal(p, np.full((1, 4), 0.25, "float32"))
        log_p = keras.ops.convert_to_numpy(log_square_root_simplex(tf.constant(u), logit_mask=keep))
        np.testing.assert_allclose(log_p, -np.log(4.0), atol=1e-6, rtol=0)

    @pytest.mark.parametrize("fn", [square_root_simplex, log_square_root_simplex])
    def test_a_non_finite_coordinate_is_not_hidden(self, fn):
        """A dead row is decided by ``sum == 0``; a nan row must not read as uniform."""
        out = keras.ops.convert_to_numpy(fn(np.array([[np.nan, 1.0, 2.0]], "float32")))
        assert np.all(np.isnan(out))


class TestMasks:

    U = np.array([[1.0, -2.0, 0.5, 3.0, 0.25], [0.3, 0.7, -0.1, 0.2, 0.9]], "float64")
    KEEP = np.array([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]], bool)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_a_masked_entry_has_probability_exactly_zero(self, dtype):
        p = keras.ops.convert_to_numpy(
            square_root_simplex(tf.constant(self.U.astype(dtype)), logit_mask=self.KEEP)
        )
        assert np.all(p[~self.KEEP] == 0.0)
        np.testing.assert_allclose(p, _reference(self.U, self.KEEP), atol=1e-6, rtol=0)

    @pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
    def test_a_masked_entry_is_the_sentinel_of_the_result_dtype(self, dtype):
        out = log_square_root_simplex(tf.cast(tf.constant(self.U), dtype), logit_mask=self.KEEP)
        assert out.dtype == tf.as_dtype(dtype)
        values = tf.cast(out, "float64").numpy()
        assert np.all(np.isfinite(values))
        assert np.all(values[~self.KEEP] == mask_sentinel(dtype))
        assert np.all(values[self.KEEP] > -10.0)

    @pytest.mark.parametrize("fn", [square_root_simplex, log_square_root_simplex])
    def test_no_gradient_reaches_a_masked_entry(self, fn):
        weights = np.random.default_rng(2).normal(size=self.U.shape)
        grad = _grad(lambda x: fn(x, logit_mask=self.KEEP), self.U, weights)
        assert np.all(np.isfinite(grad))
        assert np.all(grad[~self.KEEP] == 0.0)
        assert np.abs(grad[self.KEEP]).max() > 1e-3

    @pytest.mark.parametrize("fn", [square_root_simplex, log_square_root_simplex])
    def test_the_value_in_a_masked_entry_is_not_read(self, fn):
        poisoned = self.U.copy()
        poisoned[~self.KEEP] = [np.nan, np.inf, -np.inf, 1e300]
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(fn(tf.constant(poisoned), logit_mask=self.KEEP)),
            keras.ops.convert_to_numpy(fn(tf.constant(self.U), logit_mask=self.KEEP)),
        )

    @pytest.mark.parametrize("fn", [square_root_simplex, log_square_root_simplex])
    def test_a_mask_broadcasts(self, fn):
        keep = np.array([1, 1, 0, 1, 1])
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(fn(tf.constant(self.U), logit_mask=keep)),
            keras.ops.convert_to_numpy(
                fn(tf.constant(self.U), logit_mask=np.tile(keep.astype(bool), (2, 1)))
            ),
        )


class TestGradients:

    @pytest.mark.parametrize("fn", [square_root_simplex, log_square_root_simplex])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize(
        "row",
        [[0.0, 1.0, -2.0, 0.5], [1e-30, 1.0, -2.0, 0.5], [0.0, 0.0, 0.0, 0.0],
         [1e-30, 1e-30, 1e-30, 1e-30]],
        ids=["zero", "1e-30", "all-zero", "all-1e-30"],
    )
    def test_the_gradient_is_finite(self, fn, dtype, row):
        u = np.array([row], dtype)
        weights = np.array([[0.3, -1.0, 0.7, 2.0]])
        assert np.all(np.isfinite(_grad(fn, u, weights)))

    def test_the_gradient_of_the_log_form_at_zero_is_zero(self):
        u = np.array([[0.0, 1.0]], "float32")
        grad = _grad(lambda x: log_square_root_simplex(x)[:, 0], u)
        assert grad[0, 0] == 0.0

    def test_a_small_nonzero_coordinate_can_grow_back(self):
        """With ``maximum(v*v, tiny)`` instead of ``v*v + tiny`` this gradient is exactly 0."""
        u = np.array([[1e-30, 1.0]], "float32")
        grad = _grad(lambda x: log_square_root_simplex(x)[:, 0], u)
        assert np.isfinite(grad[0, 0]) and grad[0, 0] > 1.0

    @pytest.mark.parametrize("factor, alive", [(0.9, False), (1.1, True)])
    def test_a_coordinate_below_tiny_times_the_row_maximum_has_zero_gradient(self, factor, alive):
        """Both coordinates are normal float32 numbers; only the ratio to the peak differs."""
        tiny = float(np.finfo("float32").tiny)
        peak = 2.0
        u = np.array([[peak, factor * peak * tiny, 0.0]], "float32")
        assert u[0, 1] >= tiny
        with tf.device("/CPU:0"):
            grad = _grad(lambda x: log_square_root_simplex(x)[:, 1], u)
        if alive:
            # 2 v / tiny / peak, with v = u / peak = factor * tiny.
            np.testing.assert_allclose(grad[0, 1], 2.0 * factor / peak, rtol=1e-3, atol=0)
        else:
            assert grad[0, 1] == 0.0

    def test_a_dead_row_has_zero_gradient(self):
        u = np.zeros((1, 4))
        weights = np.array([[0.3, -1.0, 0.7, 2.0]])
        assert np.all(_grad(square_root_simplex, u, weights) == 0.0)

    def test_the_gradient_is_the_closed_form(self):
        """``dL/du_j = (2 u_j / ||u||^2) (g_j - p . g)``; also pins the stop_gradient scale."""
        u = _coordinates()
        g = np.random.default_rng(3).normal(size=u.shape)
        sq = (u ** 2).sum(axis=-1, keepdims=True)
        p = u ** 2 / sq
        expected = (2.0 * u / sq) * (g - (p * g).sum(axis=-1, keepdims=True))
        np.testing.assert_allclose(_grad(square_root_simplex, u, g), expected, atol=1e-12, rtol=0)

    def test_the_gradient_of_the_log_form_is_the_closed_form(self):
        u = np.abs(_coordinates()) + 0.3
        g = np.random.default_rng(4).normal(size=u.shape)
        sq = (u ** 2).sum(axis=-1, keepdims=True)
        expected = 2.0 * g / u - (2.0 * u / sq) * g.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(
            _grad(log_square_root_simplex, u, g), expected, atol=1e-10, rtol=0
        )


class TestNaturalGradient:
    """At ``||u|| = 2`` one SGD step on ``u`` moves ``p`` by ``-lr (Diag(p) - p p^T) g``."""

    @staticmethod
    def _p_velocity(radius, lr):
        rng = np.random.default_rng(5)
        u = rng.normal(size=(1, 6))
        u *= radius / np.linalg.norm(u)
        g = rng.normal(size=(1, 6))
        before = keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u)))
        step = _grad(square_root_simplex, u, g)
        after = keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u - lr * step)))
        p = before[0]
        natural = (np.diag(p) - np.outer(p, p)) @ g[0]
        return (after - before)[0] / lr, natural

    def test_at_radius_two_the_step_is_the_natural_gradient(self):
        velocity, natural = self._p_velocity(2.0, 1e-6)
        assert np.abs(natural).max() > 0.05
        np.testing.assert_allclose(velocity, -natural, atol=1e-5, rtol=0)

    def test_the_residual_is_second_order(self):
        errors = []
        for lr in (1e-3, 1e-4):
            velocity, natural = self._p_velocity(2.0, lr)
            errors.append(np.abs(velocity + natural).max())
        assert 5.0 < errors[0] / errors[1] < 20.0

    @pytest.mark.parametrize("radius", [0.5, 1.0, 4.0])
    def test_another_radius_scales_the_step_by_four_over_radius_squared(self, radius):
        velocity, natural = self._p_velocity(radius, 1e-7)
        np.testing.assert_allclose(velocity, -(4.0 / radius ** 2) * natural, atol=2e-4, rtol=1e-4)


class TestRevival:
    """A rare mixing weight comes back in a handful of steps, and in thousands under softmax.

    Two components emit two symbols with probabilities (0.8, 0.2) and (0.2, 0.8), the true
    symbol mix is 0.5 / 0.5, the second weight starts at 1e-4, and SGD with learning rate 1
    follows the exact expected gradient. The count is the number of steps until that weight
    exceeds 1/4. The renormalisation to norm 2 is written out here.
    """

    LIMIT = 10_000

    @staticmethod
    def _steps(parameterization, dtype):
        components = tf.constant([[0.8, 0.2], [0.2, 0.8]], dtype)
        mix = tf.constant([0.5, 0.5], dtype)
        start = np.array([1.0 - 1e-4, 1e-4])
        if parameterization == "softmax":
            init = np.log(start)
            read, read_log = tf.nn.softmax, tf.nn.log_softmax
        else:
            init = 2.0 * np.sqrt(start)
            read, read_log = square_root_simplex, log_square_root_simplex
        limit = TestRevival.LIMIT

        @tf.function
        def run(weights):
            def body(step, w):
                with tf.GradientTape() as tape:
                    tape.watch(w)
                    log_p = read_log(w)
                    log_q = tf.reduce_logsumexp(log_p[:, None] + tf.math.log(components), axis=0)
                    loss = -tf.reduce_sum(mix * log_q)
                w = w - tape.gradient(loss, w)
                if parameterization != "softmax":
                    w = w * 2.0 / tf.norm(w)
                return step + 1, w

            def cond(step, w):
                return tf.logical_and(read(w)[1] <= 0.25, step < limit)

            return tf.while_loop(cond, body, (tf.constant(0), weights))

        steps, final = run(tf.constant(init, dtype))
        assert np.all(np.isfinite(final.numpy()))
        return int(steps)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_square_root_coordinates_revive_in_at_most_fifteen_steps(self, dtype):
        assert 1 <= self._steps("square_root", dtype) <= 15

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_softmax_logits_need_at_least_four_thousand_steps(self, dtype):
        steps = self._steps("softmax", dtype)
        assert 4000 <= steps < self.LIMIT


class TestLayer:

    def test_the_layer_is_the_function(self):
        u = _coordinates("float32")
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(SquareRootSimplex()(u)),
            keras.ops.convert_to_numpy(square_root_simplex(tf.constant(u))),
        )

    def test_logit_mask_reaches_the_function(self):
        u = _coordinates("float32", shape=(2, 5))
        out = keras.ops.convert_to_numpy(SquareRootSimplex()(u, logit_mask=TestMasks.KEEP))
        assert np.all(out[~TestMasks.KEEP] == 0.0)

    def test_the_factory_builds_it(self):
        layer = create_activation_layer("square_root_simplex", axis=0)
        assert type(layer) is SquareRootSimplex and layer.axis == 0

    @pytest.mark.parametrize("axis", [True, 1.0, "last"])
    def test_a_wrong_axis_type_is_refused(self, axis):
        with pytest.raises(ActivationArgumentTypeError):
            SquareRootSimplex(axis=axis)

    def test_an_axis_out_of_range_is_refused(self):
        with pytest.raises(ActivationArgumentError):
            SquareRootSimplex(axis=2)(_coordinates("float32"))
        with pytest.raises(ActivationArgumentError):
            SquareRootSimplex(axis=2).compute_output_shape((4, 8))

    def test_it_owns_no_weights(self):
        layer = SquareRootSimplex()
        layer(_coordinates("float32"))
        assert layer.weights == []

    def test_the_names_are_registered_under_the_module(self):
        package = "dl_techniques.layers.activations.square_root_simplex"
        for obj, name in [
            (SquareRootSimplex, "SquareRootSimplex"),
            (square_root_simplex, "square_root_simplex"),
            (log_square_root_simplex, "log_square_root_simplex"),
        ]:
            assert keras.saving.get_registered_name(obj) == f"{package}>{name}"

    def test_a_keras_file_round_trip(self, tmp_path):
        inputs = keras.Input((3, 4))
        outputs = SquareRootSimplex(axis=1, name="simplex")(inputs)
        model = keras.Model(inputs, outputs)
        x = _coordinates("float32", shape=(2, 3, 4))
        expected = keras.ops.convert_to_numpy(model(x))
        path = tmp_path / "square_root_simplex.keras"
        model.save(path)
        loaded = keras.saving.load_model(path)
        layer = loaded.get_layer("simplex")
        assert type(layer) is SquareRootSimplex and layer.axis == 1
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(loaded(x)), expected)
        np.testing.assert_allclose(expected.sum(axis=1), 1.0, atol=1e-6, rtol=0)


class TestProbabilityOutputStrategy:

    def test_it_builds_the_layer(self):
        layer = ProbabilityOutput("square_root_simplex")
        assert type(layer.strategy_layer) is SquareRootSimplex
        assert layer.strategy_layer.name == "square_root_simplex"
        assert not layer.needs_length_mask

    def test_logit_mask_is_forwarded(self):
        u = _coordinates("float32", shape=(2, 5))
        out = keras.ops.convert_to_numpy(
            ProbabilityOutput("square_root_simplex")(u, logit_mask=TestMasks.KEEP)
        )
        assert np.all(out[~TestMasks.KEEP] == 0.0)
        np.testing.assert_allclose(out, _reference(u, TestMasks.KEEP), atol=1e-6, rtol=0)

    def test_type_config_reaches_the_layer(self):
        layer = ProbabilityOutput("square_root_simplex", type_config={"axis": 0})
        out = keras.ops.convert_to_numpy(layer(_coordinates("float32")))
        np.testing.assert_allclose(out.sum(axis=0), 1.0, atol=1e-6, rtol=0)
