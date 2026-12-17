"""Tests for ``SphereConstraint``.

Three groups of claims:

- the projection itself: every nonzero row ends at norm ``radius``, a zero row is
  untouched, and nothing depends on the Keras epsilon global;
- the integration: Keras applies the constraint after a real Adam and a real SGD
  step, and entries a mask forbids stay exactly 0;
- the reason the class exists: with rows held at ``radius``, the radius is the
  weight's learning rate (Adam ``lr * 2 / r``, SGD ``lr * 4 / r**2``).
"""

import os

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.constraints.sphere_constraint import SphereConstraint
from dl_techniques.initializers.square_root_simplex_initializer import (
    SquareRootSimplexInitializer,
)
from dl_techniques.layers.activations.square_root_simplex import (
    log_square_root_simplex,
    square_root_simplex,
)


def _project(w: np.ndarray, **kwargs) -> np.ndarray:
    return keras.ops.convert_to_numpy(SphereConstraint(**kwargs)(keras.ops.convert_to_tensor(w)))


def _norms(w: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.sqrt(np.sum(np.asarray(w, dtype=np.float64) ** 2, axis=axis))


# ---------------------------------------------------------------------
# the projection
# ---------------------------------------------------------------------


class TestProjection:

    @pytest.mark.parametrize("radius", [0.5, 2.0, 7.0])
    def test_every_row_ends_at_the_radius(self, radius):
        w = np.random.default_rng(0).normal(size=(9, 6)).astype("float32") * 3
        out = _project(w, radius=radius)
        np.testing.assert_allclose(_norms(out), radius, rtol=5e-7, atol=0)

    def test_it_is_a_positive_rescaling_of_each_row(self):
        w = np.random.default_rng(1).normal(size=(9, 6)).astype("float32")
        w64 = w.astype(np.float64)
        expected = w64 * 2.0 / np.linalg.norm(w64, axis=-1, keepdims=True)
        np.testing.assert_allclose(_project(w), expected, rtol=0, atol=1e-6)

    def test_float64_is_computed_in_float64(self):
        w = np.random.default_rng(2).normal(size=(9, 6))
        out = _project(w, radius=1.5)
        assert out.dtype == np.float64
        np.testing.assert_allclose(_norms(out), 1.5, rtol=1e-14, atol=0)

    @pytest.mark.parametrize("axis", [0, -2])
    def test_the_axis_selects_the_row(self, axis):
        w = np.random.default_rng(3).normal(size=(4, 7)).astype("float32")
        out = _project(w, axis=axis)
        np.testing.assert_allclose(_norms(out, axis=0), 2.0, rtol=5e-7, atol=0)
        assert not np.allclose(_norms(out, axis=1), 2.0, rtol=1e-3, atol=0)

    @pytest.mark.parametrize("shape", [(5,), (3, 4, 5)])
    def test_other_ranks(self, shape):
        w = np.random.default_rng(4).normal(size=shape).astype("float32")
        np.testing.assert_allclose(_norms(_project(w)), 2.0, rtol=5e-7, atol=0)

    def test_a_zero_row_is_returned_unchanged_next_to_live_rows(self):
        w = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 4.0]], dtype="float32")
        out = _project(w)
        np.testing.assert_array_equal(out[0], np.zeros(3, dtype="float32"))
        np.testing.assert_allclose(out[1], [1.2, 0.0, 1.6], rtol=0, atol=5e-7)

    def test_an_entry_that_is_zero_stays_exactly_zero(self):
        w = np.array([[0.3, 0.0, -0.7, 0.0]], dtype="float32")
        out = _project(w, radius=5.0)
        assert out[0, 1] == 0.0 and out[0, 3] == 0.0
        assert out[0, 0] > 0 and out[0, 2] < 0

    @pytest.mark.parametrize("scale", [1e-30, 1e30])
    def test_rows_whose_squares_leave_float32_still_reach_the_radius(self, scale):
        w = (np.array([[1.0, -2.0, 2.0]]) * scale).astype("float32")
        np.testing.assert_allclose(
            _project(w), [[2.0 / 3, -4.0 / 3, 4.0 / 3]], rtol=1e-6, atol=0
        )

    @pytest.mark.parametrize("factor, kept", [(0.9, False), (1.1, True)])
    def test_an_entry_below_tiny_times_the_row_maximum_is_written_as_zero(self, factor, kept):
        """Both entries are normal float32 numbers, and the row is already at the radius."""
        tiny = float(np.finfo("float32").tiny)
        w = np.array([[2.0, factor * 2.0 * tiny, 0.0]], dtype="float32")
        assert w[0, 1] >= tiny
        with tf.device("/CPU:0"):
            out = _project(w)
        if kept:
            np.testing.assert_allclose(out[0, 1], w[0, 1], rtol=1e-6, atol=0)
        else:
            assert out[0, 1] == 0.0

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_a_non_finite_row_stays_non_finite(self, bad):
        w = np.array([[1.0, bad, 2.0]], dtype="float32")
        assert not np.isfinite(_project(w)).all()

    def test_the_encoded_distribution_does_not_move(self):
        u = np.random.default_rng(5).normal(size=(6, 8))
        before = keras.ops.convert_to_numpy(square_root_simplex(u))
        after = keras.ops.convert_to_numpy(square_root_simplex(_project(u, radius=0.5)))
        np.testing.assert_allclose(after, before, rtol=0, atol=1e-15)

    @pytest.mark.parametrize("epsilon", [1e-4, 1e-2])
    def test_it_does_not_read_the_keras_epsilon_global(self, epsilon):
        w = np.random.default_rng(6).normal(size=(9, 6)).astype("float32")
        reference = _project(w, radius=0.5)
        previous = keras.backend.epsilon()
        keras.backend.set_epsilon(epsilon)
        try:
            out = _project(w, radius=0.5)
        finally:
            keras.backend.set_epsilon(previous)
        np.testing.assert_array_equal(out, reference)
        np.testing.assert_allclose(_norms(out), 0.5, rtol=5e-7, atol=0)


class TestLowPrecisionWeights:

    @pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
    def test_the_norm_is_computed_in_float32(self, dtype):
        """The result is the float32 projection rounded once to the weight's dtype."""
        values = np.random.default_rng(7).uniform(0.5, 1.0, size=(2, 3001)).astype("float32")
        w = tf.cast(values, dtype)
        out = SphereConstraint(radius=30.0)(w)
        assert out.dtype == w.dtype
        stored = tf.cast(w, tf.float64).numpy()
        exact = stored * 30.0 / np.linalg.norm(stored, axis=-1, keepdims=True)
        # One rounding to the output dtype is at most half a unit in the last place.
        mantissa_bits = {"float16": 10, "bfloat16": 7}[dtype]
        np.testing.assert_allclose(
            tf.cast(out, tf.float64).numpy(), exact, rtol=2.0 ** -(mantissa_bits + 1) * 1.01, atol=0
        )


# ---------------------------------------------------------------------
# validation and serialization
# ---------------------------------------------------------------------


class TestValidation:

    @pytest.mark.parametrize(
        "radius", [0.0, -1.0, float("nan"), float("inf"), True, "2", None]
    )
    def test_a_radius_that_is_not_finite_and_positive_is_refused(self, radius):
        with pytest.raises(ValueError, match="radius"):
            SphereConstraint(radius=radius)

    @pytest.mark.parametrize("axis", [True, 1.5, "last", None])
    def test_an_axis_that_is_not_an_integer_is_refused(self, axis):
        with pytest.raises(ValueError, match="axis"):
            SphereConstraint(axis=axis)

    def test_an_axis_outside_the_rank_is_refused_at_call_time(self):
        constraint = SphereConstraint(axis=2)
        with pytest.raises(ValueError, match="axis"):
            constraint(keras.ops.ones((3, 4)))


class TestSerialization:

    def test_defaults(self):
        assert SphereConstraint().get_config() == {"radius": 2.0, "axis": -1}

    def test_numpy_scalars_are_stored_as_python_scalars(self):
        config = SphereConstraint(radius=np.float32(0.5), axis=np.int64(0)).get_config()
        assert type(config["radius"]) is float and type(config["axis"]) is int

    def test_round_trip_through_keras_serialization(self):
        restored = keras.constraints.deserialize(
            keras.constraints.serialize(SphereConstraint(radius=1.25, axis=0))
        )
        assert type(restored) is SphereConstraint
        assert restored.get_config() == {"radius": 1.25, "axis": 0}

    def test_registered_under_its_module(self):
        assert keras.saving.get_registered_name(SphereConstraint) == (
            "dl_techniques.constraints.sphere_constraint>SphereConstraint"
        )

    def test_keras_file_round_trip(self, tmp_path):
        model = keras.Sequential([
            keras.layers.Input((3,)),
            keras.layers.Dense(5, use_bias=False, kernel_constraint=SphereConstraint(radius=0.75)),
        ])
        path = os.path.join(tmp_path, "model.keras")
        model.save(path)
        restored = keras.models.load_model(path)
        constraint = restored.layers[-1].kernel.constraint
        assert type(constraint) is SphereConstraint
        assert constraint.get_config() == {"radius": 0.75, "axis": -1}


# ---------------------------------------------------------------------
# with a real optimizer
# ---------------------------------------------------------------------


def _coordinates(radius, dtype="float32", keep=None, shape=(3, 6), constrained=True):
    layer = keras.layers.Layer()
    return layer.add_weight(
        shape=shape,
        dtype=dtype,
        initializer=SquareRootSimplexInitializer(
            keras.initializers.RandomNormal(stddev=1.0, seed=11), radius=radius, keep=keep
        ),
        constraint=SphereConstraint(radius=radius) if constrained else None,
        autocast=False,
    )


def _train(variable, optimizer, steps, keep=None, log_form=False):
    """Minimise the cross-entropy of the variable's rows against a fixed target."""
    target = np.random.default_rng(12).dirichlet(np.ones(variable.shape[-1]), size=variable.shape[0])
    if keep is not None:
        target = target * keep
        target = target / target.sum(-1, keepdims=True)
    target = tf.constant(target, dtype=variable.dtype)
    gradient = None
    for _ in range(steps):
        with tf.GradientTape() as tape:
            u = variable.value
            if keep is None:
                log_p = keras.ops.log(square_root_simplex(u))
            elif log_form:
                log_p = log_square_root_simplex(u, logit_mask=keep)
            else:
                log_p = keras.ops.log(square_root_simplex(u, logit_mask=keep) + (1.0 - keep))
            loss = -keras.ops.sum(target * log_p)
        gradient = tape.gradient(loss, u)
        optimizer.apply([gradient], [variable])
    return gradient


_OPTIMIZERS = {
    "adam": lambda: keras.optimizers.Adam(learning_rate=0.3),
    "sgd": lambda: keras.optimizers.SGD(learning_rate=0.3),
}


class TestAfterARealOptimizerStep:

    @pytest.mark.parametrize("name", sorted(_OPTIMIZERS))
    def test_every_row_is_back_on_the_sphere(self, name):
        constrained = _coordinates(radius=2.0)
        free = _coordinates(radius=2.0, constrained=False)
        start = constrained.numpy()
        np.testing.assert_array_equal(free.numpy(), start)

        _train(constrained, _OPTIMIZERS[name](), steps=1)
        _train(free, _OPTIMIZERS[name](), steps=1)

        # Control: the same step without the constraint leaves the sphere.
        assert np.abs(_norms(free.numpy()) - 2.0).max() > 1e-2
        assert np.abs(constrained.numpy() - start).max() > 1e-2
        np.testing.assert_allclose(_norms(constrained.numpy()), 2.0, rtol=5e-7, atol=0)

    @pytest.mark.parametrize("log_form", [False, True], ids=["probabilities", "log_form"])
    def test_masked_entries_stay_exactly_zero_for_20_adam_steps(self, log_form):
        keep = np.ones((3, 6), dtype=bool)
        keep[0, 1] = keep[0, 4] = keep[1, 0] = keep[2, 5] = False
        variable = _coordinates(radius=2.0, keep=keep)
        start = variable.numpy()
        assert (start[~keep] == 0.0).all()

        gradient = _train(
            variable,
            keras.optimizers.Adam(learning_rate=0.1),
            steps=20,
            keep=keep.astype("float32") if not log_form else keep,
            log_form=log_form,
        )

        assert (np.asarray(gradient)[~keep] == 0.0).all()
        assert (variable.numpy()[~keep] == 0.0).all()
        assert np.abs(variable.numpy() - start)[keep].max() > 1e-2
        np.testing.assert_allclose(_norms(variable.numpy()), 2.0, rtol=5e-7, atol=0)


# ---------------------------------------------------------------------
# the radius is the learning rate
# ---------------------------------------------------------------------


def _probabilities_after_50_steps(radius, optimizer):
    variable = _coordinates(radius=radius, dtype="float64")
    assert variable.dtype == "float64"
    _train(variable, optimizer, steps=50)
    # Without this the equivalences below would hold with no constraint at all: scaling
    # the initial coordinates and the rate together is exact by scale invariance alone.
    np.testing.assert_allclose(_norms(variable.numpy()), radius, rtol=1e-12, atol=0)
    return keras.ops.convert_to_numpy(square_root_simplex(variable.value))


class TestTheRadiusIsTheLearningRate:
    """float64 variables and a float64 forward; same target, same starting p."""

    def test_adam(self):
        lr = 0.005

        def adam(rate):
            return keras.optimizers.Adam(learning_rate=rate, epsilon=1e-12)

        start = keras.ops.convert_to_numpy(
            square_root_simplex(_coordinates(radius=2.0, dtype="float64").value)
        )
        small = _probabilities_after_50_steps(0.5, adam(lr))
        equivalent = _probabilities_after_50_steps(2.0, adam(4 * lr))
        control = _probabilities_after_50_steps(2.0, adam(lr))

        assert np.abs(small - start).max() > 1e-2
        np.testing.assert_allclose(small, equivalent, rtol=0, atol=1e-9)
        assert np.abs(small - control).max() > 1e-4

    def test_sgd(self):
        lr = 0.005

        def sgd(rate):
            return keras.optimizers.SGD(learning_rate=rate)

        start = keras.ops.convert_to_numpy(
            square_root_simplex(_coordinates(radius=2.0, dtype="float64").value)
        )
        small = _probabilities_after_50_steps(0.5, sgd(lr))
        equivalent = _probabilities_after_50_steps(2.0, sgd(16 * lr))
        control = _probabilities_after_50_steps(2.0, sgd(lr))

        assert np.abs(small - start).max() > 1e-2
        np.testing.assert_allclose(small, equivalent, rtol=0, atol=1e-9)
        assert np.abs(small - control).max() > 1e-4
