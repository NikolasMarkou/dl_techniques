"""Tests for ``SquareRootSimplexInitializer``.

The central claim is that the coordinates it returns encode the distribution the
softmax parameterization starts at. It is measured on the coordinates themselves:
``u**2 / sum(u**2)`` evaluated in float64 against ``softmax(z)`` evaluated in
float64 on the same float32 logits ``z``, in float32 units in the last place.
Comparing two float32 forward passes instead would measure their own rounding,
which at 288 entries is larger than the initializer's error (the float32 softmax
alone is about 7 ulp off there).
"""

import copy
import json
import os

import keras
import numpy as np
import pytest

import dl_techniques.initializers as initializers_package
from dl_techniques.constraints.sphere_constraint import SphereConstraint
from dl_techniques.initializers import SquareRootSimplexInitializer
from dl_techniques.initializers import clone as clone_module
from dl_techniques.initializers.clone import clone_initializer
from dl_techniques.layers.activations.square_root_simplex import square_root_simplex


def _draw(initializer, shape, dtype="float32") -> np.ndarray:
    return keras.ops.convert_to_numpy(initializer(shape, dtype=dtype))


def _exact_softmax(z: np.ndarray, keep=None) -> np.ndarray:
    z = z.astype(np.float64)
    if keep is None:
        keep = np.ones_like(z, dtype=bool)
    peak = np.where(keep, z, -np.inf).max(-1, keepdims=True)
    e = np.where(keep, np.exp(np.where(keep, z - peak, 0.0)), 0.0)
    return e / e.sum(-1, keepdims=True)


def _encoded(u: np.ndarray) -> np.ndarray:
    squares = u.astype(np.float64) ** 2
    return squares / squares.sum(-1, keepdims=True)


_INNER = {
    "zeros": keras.initializers.Zeros,
    "identity_2": lambda: keras.initializers.Identity(gain=2.0),
    "seeded_normal": lambda: keras.initializers.RandomNormal(stddev=1.0, seed=7),
}


# ---------------------------------------------------------------------
# the starting distribution
# ---------------------------------------------------------------------


class TestStartingDistribution:

    @pytest.mark.parametrize("size", [3, 8, 32, 288])
    @pytest.mark.parametrize("name", sorted(_INNER))
    def test_it_encodes_the_softmax_probabilities_within_2_ulp(self, name, size):
        inner = _INNER[name]()
        shape = (size, size)
        expected = _exact_softmax(_draw(inner, shape))
        actual = _encoded(_draw(SquareRootSimplexInitializer(inner), shape))
        ulp = np.spacing(expected.astype(np.float32)).astype(np.float64)
        assert (np.abs(actual - expected) <= 2 * ulp).all(), (np.abs(actual - expected) / ulp).max()

    @pytest.mark.parametrize("name", sorted(_INNER))
    def test_it_encodes_the_masked_softmax_probabilities_within_2_ulp(self, name):
        inner = _INNER[name]()
        shape = (8, 8)
        keep = np.random.default_rng(3).random(shape) < 0.6
        keep[:, 2] = True
        expected = _exact_softmax(_draw(inner, shape), keep)
        u = _draw(SquareRootSimplexInitializer(inner, keep=keep), shape)
        assert (u[~keep] == 0.0).all()
        actual = _encoded(u)
        ulp = np.spacing(expected.astype(np.float32)).astype(np.float64)
        assert (np.abs(actual - expected)[keep] <= 2 * ulp[keep]).all()

    def test_a_float64_weight_read_by_the_primitive_is_the_softmax(self):
        inner = _INNER["seeded_normal"]()
        u = SquareRootSimplexInitializer(inner)((6, 9), dtype="float64")
        p = keras.ops.convert_to_numpy(square_root_simplex(u))
        assert p.dtype == np.float64
        np.testing.assert_allclose(
            p, _exact_softmax(_draw(inner, (6, 9), "float64")), rtol=0, atol=1e-15
        )

    def test_the_default_is_uniform(self):
        u = _draw(SquareRootSimplexInitializer(), (3, 4))
        np.testing.assert_array_equal(u, np.ones((3, 4), dtype="float32"))

    @pytest.mark.parametrize("radius", [0.5, 2.0, 7.0])
    def test_every_row_has_norm_radius(self, radius):
        u = _draw(SquareRootSimplexInitializer(_INNER["seeded_normal"](), radius=radius), (16, 11))
        np.testing.assert_allclose(
            np.linalg.norm(u.astype(np.float64), axis=-1), radius, rtol=5e-7, atol=0
        )

    def test_the_result_is_a_fixed_point_of_the_sphere_constraint(self):
        u = _draw(SquareRootSimplexInitializer(_INNER["seeded_normal"](), radius=1.5), (16, 11))
        projected = keras.ops.convert_to_numpy(SphereConstraint(radius=1.5)(u))
        np.testing.assert_allclose(projected, u, rtol=5e-7, atol=0)

    def test_a_probability_below_float32_range_keeps_its_coordinate(self):
        # p[1] = exp(-150), about 7e-66: not a float32 number, but its square root is.
        u = _draw(SquareRootSimplexInitializer(keras.initializers.Constant([0.0, -150.0])), (2,))
        np.testing.assert_allclose(u, [2.0, 2.0 * np.exp(-75.0)], rtol=1e-6, atol=0)

    def test_large_logits_do_not_overflow(self):
        u = _draw(SquareRootSimplexInitializer(keras.initializers.Constant([2000.0, 2000.0])), (2,))
        np.testing.assert_allclose(u, [np.sqrt(2.0)] * 2, rtol=5e-7, atol=0)

    @pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
    def test_the_result_has_the_requested_dtype(self, dtype):
        assert _draw(SquareRootSimplexInitializer(), (3, 4), dtype).dtype == np.dtype(dtype)

    def test_no_dtype_means_floatx(self):
        u = keras.ops.convert_to_numpy(SquareRootSimplexInitializer()((3, 4)))
        assert u.dtype == np.dtype(keras.config.floatx())


# ---------------------------------------------------------------------
# keep
# ---------------------------------------------------------------------


class TestKeep:

    def test_a_dropped_entry_is_exactly_zero_whatever_its_logit(self):
        inner = keras.initializers.Constant([50.0, 0.0, 0.0])
        u = _draw(SquareRootSimplexInitializer(inner, keep=[False, True, True]), (3,))
        assert u[0] == 0.0
        np.testing.assert_allclose(u[1:], [np.sqrt(2.0)] * 2, rtol=5e-7, atol=0)

    def test_a_single_kept_entry_takes_the_whole_radius(self):
        u = _draw(SquareRootSimplexInitializer(keep=[False, True, False]), (3,))
        np.testing.assert_array_equal(u, [0.0, 2.0, 0.0])

    def test_keep_broadcasts_to_the_weight_shape(self):
        u = _draw(SquareRootSimplexInitializer(keep=[True, False, True]), (4, 3))
        assert (u[:, 1] == 0.0).all() and (u[:, [0, 2]] > 0).all()

    def test_a_row_with_no_kept_entry_is_refused(self):
        keep = [[True, False], [False, False], [True, True]]
        with pytest.raises(ValueError, match=r"no kept entry \(row \(1,\)"):
            SquareRootSimplexInitializer(keep=keep)

    def test_a_vector_with_no_kept_entry_is_refused(self):
        with pytest.raises(ValueError, match="no kept entry"):
            SquareRootSimplexInitializer(keep=[False, False, False])

    @pytest.mark.parametrize("keep", [[1, 0, 1], [1.0, 0.5], True, [["a", "b"]]])
    def test_a_keep_that_is_not_a_boolean_array_is_refused(self, keep):
        with pytest.raises(ValueError, match="keep must be"):
            SquareRootSimplexInitializer(keep=keep)

    def test_a_keep_that_does_not_broadcast_is_refused(self):
        initializer = SquareRootSimplexInitializer(keep=[True, False, True])
        with pytest.raises(ValueError, match="does not broadcast"):
            initializer((4, 5))

    def test_the_callers_array_is_copied(self):
        keep = np.array([True, True, False])
        initializer = SquareRootSimplexInitializer(keep=keep)
        keep[0] = False
        assert initializer.keep == [True, True, False]


# ---------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------


class TestArguments:

    @pytest.mark.parametrize(
        "radius", [0.0, -2.0, float("nan"), float("inf"), False, "2", None]
    )
    def test_a_radius_that_is_not_finite_and_positive_is_refused(self, radius):
        with pytest.raises(ValueError, match="radius"):
            SquareRootSimplexInitializer(radius=radius)

    def test_a_missing_inner_initializer_is_refused(self):
        with pytest.raises(ValueError, match="logits_initializer"):
            SquareRootSimplexInitializer(logits_initializer=None)

    def test_a_scalar_shape_is_refused(self):
        with pytest.raises(ValueError, match="rank 1 or higher"):
            SquareRootSimplexInitializer()(())

    def test_it_is_exported_by_the_package(self):
        assert "SquareRootSimplexInitializer" in initializers_package.__all__


# ---------------------------------------------------------------------
# cloning and serialization
# ---------------------------------------------------------------------


class TestCloning:

    @pytest.fixture(autouse=True)
    def no_deepcopy(self, monkeypatch):
        """``clone_initializer`` must take its ``from_config`` branch for this class."""

        def refuse(*args, **kwargs):
            raise AssertionError("clone_initializer fell back to copy.deepcopy")

        monkeypatch.setattr(clone_module.copy, "deepcopy", refuse)
        assert clone_module.copy is copy

    def test_an_unseeded_inner_initializer_draws_independently_per_clone(self):
        keras.utils.set_random_seed(5)
        original = SquareRootSimplexInitializer(keras.initializers.RandomNormal(stddev=1.0))
        first, second = clone_initializer(original), clone_initializer(original)
        assert first.logits_initializer is not original.logits_initializer
        assert first.logits_initializer is not second.logits_initializer
        draws = [_draw(init, (8, 8)) for init in (original, first, second)]
        assert np.abs(draws[0] - draws[1]).max() > 1e-2
        assert np.abs(draws[0] - draws[2]).max() > 1e-2
        assert np.abs(draws[1] - draws[2]).max() > 1e-2

    def test_a_seeded_inner_initializer_replays_in_a_clone(self):
        original = SquareRootSimplexInitializer(_INNER["seeded_normal"]())
        np.testing.assert_array_equal(
            _draw(clone_initializer(original), (8, 8)), _draw(original, (8, 8))
        )

    def test_radius_and_keep_survive_a_clone(self):
        original = SquareRootSimplexInitializer(radius=0.5, keep=[True, False, True])
        clone = clone_initializer(original)
        assert clone.radius == 0.5 and clone.keep == [True, False, True]


class TestSerialization:

    def test_the_config_is_json_safe(self):
        initializer = SquareRootSimplexInitializer(
            _INNER["identity_2"](), radius=np.float32(0.5), keep=np.eye(3, dtype=bool)
        )
        config = json.loads(json.dumps(initializer.get_config()))
        assert config["radius"] == 0.5
        assert config["keep"] == np.eye(3, dtype=bool).tolist()
        assert config["logits_initializer"]["class_name"] == "Identity"

    def test_round_trip_through_keras_serialization(self):
        keep = np.random.default_rng(1).random((6, 6)) < 0.5
        keep[:, 0] = True
        original = SquareRootSimplexInitializer(_INNER["seeded_normal"](), radius=1.5, keep=keep)
        restored = keras.initializers.deserialize(keras.initializers.serialize(original))
        assert type(restored) is SquareRootSimplexInitializer
        assert restored.get_config() == original.get_config()
        np.testing.assert_array_equal(_draw(restored, (6, 6)), _draw(original, (6, 6)))

    def test_registered_under_its_module(self):
        assert keras.saving.get_registered_name(SquareRootSimplexInitializer) == (
            "dl_techniques.initializers.square_root_simplex_initializer"
            ">SquareRootSimplexInitializer"
        )

    def test_keras_file_round_trip(self, tmp_path):
        initializer = SquareRootSimplexInitializer(_INNER["seeded_normal"](), radius=0.75)
        model = keras.Sequential([
            keras.layers.Input((3,)),
            keras.layers.Dense(
                5,
                use_bias=False,
                kernel_initializer=initializer,
                kernel_constraint=SphereConstraint(radius=0.75),
            ),
        ])
        path = os.path.join(tmp_path, "model.keras")
        model.save(path)
        restored = keras.models.load_model(path)
        kernel = restored.layers[-1].kernel
        np.testing.assert_array_equal(kernel.numpy(), model.layers[-1].kernel.numpy())
        config = restored.layers[-1].get_config()["kernel_initializer"]
        assert config["class_name"] == "SquareRootSimplexInitializer"
        assert config["config"]["radius"] == 0.75
