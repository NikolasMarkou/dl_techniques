"""
Tests for MonotonicityLayer.

Focus: the layer advertises non-decreasing output along the monotonicity axis
for every supported method. Historically the ``sigmoid`` method did not actually
guarantee monotonicity (per-element deviation could exceed the adjacent target
spacing). These tests pin the contract for all methods, plus the standard
init / forward / serialization round-trip checks.
"""

import ast
import logging
import os
import pathlib
import warnings
from typing import get_args

import numpy as np
import pytest
import keras
import tensorflow as tf

from dl_techniques.layers.activations import create_activation_layer
from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
)
from dl_techniques.layers.activations.factory import ACTIVATION_REGISTRY
from dl_techniques.layers.activations.monotonicity_layer import (
    MonotonicityLayer,
    MonotonicityMethod,
)


# R-038 closure -- plan-2026-08-22T035419-a11304c8 / D-251.
# Keras `ops/nn.py:907` advises that a softmax over a size-1 axis always returns
# exactly 1.0. Every site in this module feeds that axis a size of 1 ON PURPOSE
# -- single class, single token, single head, single anchor, single cluster,
# minimum sequence length -- so the advisory describes the test's own input, not
# a defect. Suppressed HERE rather than in `pyproject.toml` so an ACCIDENTAL
# size-1 softmax anywhere else still fails under `error::UserWarning`.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:You are using a softmax over axis:UserWarning"),
]

# Methods that require an explicit value_range.
RANGE_METHODS = ["sigmoid", "normalized_softmax"]
# Methods that work without a value_range.
FREE_METHODS = ["cumulative_softplus", "exponential", "squared", "cumulative_exp"]
ALL_METHODS = FREE_METHODS + RANGE_METHODS


def _make_layer(method: str) -> MonotonicityLayer:
    if method in RANGE_METHODS:
        return MonotonicityLayer(method=method, axis=-1, value_range=(-5.0, 5.0))
    return MonotonicityLayer(method=method, axis=-1)


def _assert_non_decreasing(y: np.ndarray, method: str, n: int) -> None:
    """Adjacent differences must be >= 0 up to float32 precision at output scale.

    The unbounded cumulative/exp methods reach large magnitudes where float32
    rounding noise is non-trivial in absolute terms; the tolerance is scaled by
    the output magnitude (float32 has ~1e-7 relative precision).
    """
    diffs = np.diff(y, axis=-1)
    scale = float(np.max(np.abs(y))) + 1.0
    tol = -1e-5 * scale
    assert diffs.min() >= tol, (
        f"method={method} n={n} produced an inversion: "
        f"min adjacent diff = {diffs.min()} (tol={tol})"
    )


class TestMonotonicityContract:
    """Every advertised method must produce non-decreasing output along axis."""

    @pytest.mark.parametrize("method", ALL_METHODS)
    @pytest.mark.parametrize("n", [2, 5, 32])
    def test_non_decreasing(self, method: str, n: int) -> None:
        rng = np.random.default_rng(1234)
        layer = _make_layer(method)
        # Realistic prediction-scale inputs.
        x = rng.normal(0.0, 2.0, size=(8, n)).astype("float32")
        y = np.array(layer(keras.ops.convert_to_tensor(x)))
        _assert_non_decreasing(y, method, n)

    @pytest.mark.parametrize("n", [2, 5, 32])
    def test_sigmoid_non_decreasing_under_extreme_inputs(self, n: int) -> None:
        """Regression for the historical sigmoid-method monotonicity bug.

        The sigmoid method is bounded by value_range, so even extreme inputs do
        not blow up the output scale -- monotonicity must hold exactly here.
        """
        rng = np.random.default_rng(1234)
        layer = MonotonicityLayer(method="sigmoid", axis=-1, value_range=(-5.0, 5.0))
        x = (rng.normal(0.0, 5.0, size=(8, n)) * 20.0).astype("float32")
        y = np.array(layer(keras.ops.convert_to_tensor(x)))
        diffs = np.diff(y, axis=-1)
        assert diffs.min() >= -1e-5, (
            f"sigmoid n={n} inversion: min adjacent diff = {diffs.min()}"
        )

    def test_sigmoid_respects_value_range(self) -> None:
        layer = MonotonicityLayer(method="sigmoid", axis=-1, value_range=(-2.0, 2.0))
        rng = np.random.default_rng(7)
        x = (rng.normal(0.0, 5.0, size=(4, 16)) * 20.0).astype("float32")
        y = np.array(layer(keras.ops.convert_to_tensor(x)))
        assert y.min() >= -2.0 - 1e-5
        assert y.max() <= 2.0 + 1e-5


class TestMonotonicityBasics:

    def test_output_shape_preserved(self) -> None:
        layer = MonotonicityLayer(method="cumulative_softplus", axis=-1)
        x = keras.ops.convert_to_tensor(np.zeros((3, 7), dtype="float32"))
        y = layer(x)
        assert tuple(y.shape) == (3, 7)
        assert layer.compute_output_shape((None, 7)) == (None, 7)

    def test_build_idempotent(self) -> None:
        layer = MonotonicityLayer(method="cumulative_softplus", axis=-1)
        layer.build((None, 5))
        n1 = len(layer.weights)
        layer.build((None, 5))  # second build must be a no-op
        assert len(layer.weights) == n1

    def test_invalid_method_raises(self) -> None:
        with pytest.raises(ValueError):
            MonotonicityLayer(method="not_a_method")

    def test_serialization_round_trip(self, tmp_path) -> None:
        inputs = keras.Input(shape=(8,))
        outputs = MonotonicityLayer(
            method="sigmoid", axis=-1, value_range=(-3.0, 3.0)
        )(inputs)
        model = keras.Model(inputs, outputs)

        x = np.random.default_rng(0).normal(size=(5, 8)).astype("float32")
        y_before = model(x)

        path = os.path.join(tmp_path, "monotonicity.keras")
        model.save(path)
        restored = keras.models.load_model(path)
        y_after = restored(x)

        np.testing.assert_allclose(
            np.array(y_before), np.array(y_after), rtol=1e-6, atol=1e-6
        )


# ---------------------------------------------------------------------
# XLA / graph equivalence (guide rule L-39)
#
# Flagged by this plan's step-11 criterion for a DYNAMIC SHAPE READ inside
# `call()`: `_sigmoid_monotonic` does
# `axis_size = keras.ops.shape(inputs)[self.axis_normalized]` and then feeds that
# straight into `keras.ops.arange(axis_size, ...)`. An `arange` whose LENGTH comes
# from a traced tensor is the classic shape that XLA cannot lower, because XLA
# requires static output shapes; whether it works here depends on the shape being
# statically known at trace time, which is a property of the caller, not of this
# layer. Nothing in this file ran the layer under `tf.function` before.
#
# Tolerance derived from measurement: `max|eager - xla|` is at most 1.53e-05 over
# the six methods on a (8, 64) N(0,1) input -- but these outputs are NOT bounded
# by 1 (`cumulative_exp` reaches ~148), so that is a RELATIVE 1e-07, i.e. float32
# round-off. `1e-03` leaves ~65x headroom and sits far below the step-8 mutation
# of this layer (bypassing the whole dispatcher moved the output by 15.0).
# ---------------------------------------------------------------------


class TestMonotonicityLayerXLAEquivalence:
    """`jit_compile=True` must lower every method AND agree with eager."""

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_jit_compiled_matches_eager(
        self, method, assert_xla_matches_eager
    ) -> None:
        """Each of the six methods compiles under XLA and returns the eager answer.

        Parametrized over `ALL_METHODS` -- the module's own list -- rather than a
        hand-copied one, so a seventh method cannot be added with no XLA arm.
        `sigmoid` and `normalized_softmax` are the two that reach the dynamic
        `arange`; the others are included as controls that share the dispatcher
        but not the shape read.
        """
        keras.utils.set_random_seed(0)
        x = np.random.default_rng(0).standard_normal((8, 64)).astype("float32")

        layer = _make_layer(method)
        assert_xla_matches_eager(layer, x, 1e-03, f"monotonicity[{method}]")

        # The layer's defining property, re-asserted under the TRACED graph.
        # Unlike the tolerance above this is scale-free and TF32-insensitive.
        @tf.function(jit_compile=True)
        def _traced(t):
            return layer(t)

        y = np.asarray(
            keras.ops.convert_to_numpy(_traced(keras.ops.convert_to_tensor(x))),
            dtype=np.float64,
        )
        diffs = np.diff(y, axis=-1)
        assert np.all(diffs >= -1e-05), (
            f"the traced graph of method {method!r} is NOT non-decreasing along "
            f"axis -1: most negative step is {float(diffs.min()):.6e}"
        )


# ---------------------------------------------------------------------
# Step 13 of plan-2026-12-09T143156-1f87a838 (audit item D6, N5, N6)
# ---------------------------------------------------------------------

_MODULE = (
    pathlib.Path(__file__).resolve().parents[3]
    / "src" / "dl_techniques" / "layers" / "activations" / "monotonicity_layer.py"
)


def _run(layer: MonotonicityLayer, x: np.ndarray) -> np.ndarray:
    return np.asarray(layer(tf.constant(x)))


def _grad(layer: MonotonicityLayer, x: np.ndarray) -> np.ndarray:
    """Gradient of the sum of the last output along the axis w.r.t. the input."""
    xt = tf.constant(x)
    with tf.GradientTape() as tape:
        tape.watch(xt)
        y = layer(xt)
        loss = tf.reduce_sum(tf.cast(y[..., -1], "float32"))
    return np.asarray(tape.gradient(loss, xt))


class TestTheUnclippedExponentialWarnsThroughTheLogger:
    """``exponential`` with ``clip_inputs=False`` logs; it never raises a UserWarning."""

    @staticmethod
    def _build(caplog, **kwargs):
        caplog.clear()
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            with caplog.at_level(logging.WARNING, logger="dl"):
                MonotonicityLayer(**kwargs)
        user_warnings = [w for w in emitted if issubclass(w.category, UserWarning)]
        logged = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        return user_warnings, logged

    def test_the_overflow_warning_is_one_logged_record_and_no_user_warning(self, caplog):
        user_warnings, logged = self._build(
            caplog, method="exponential", clip_inputs=False)
        assert user_warnings == []
        assert len(logged) == 1
        assert "clip_inputs" in logged[0] and "overflow" in logged[0]

    @pytest.mark.parametrize("kwargs", [
        {"method": "exponential"},
        {"method": "exponential", "clip_inputs": True},
        {"method": "cumulative_exp", "clip_inputs": False},
        {"method": "cumulative_softplus", "clip_inputs": False},
        {"method": "squared"},
    ])
    def test_every_other_configuration_is_quiet(self, caplog, kwargs):
        user_warnings, logged = self._build(caplog, **kwargs)
        assert user_warnings == [] and logged == []

    def test_the_factory_path_logs_the_same_record(self, caplog):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dl"):
            create_activation_layer(
                "monotonicity", method="exponential", clip_inputs=False)
        assert [r for r in caplog.records if r.levelno == logging.WARNING]


class TestCumulativeExpIsExponentialWithClippingForced:
    @pytest.mark.parametrize("kwargs", [
        {},
        {"min_spacing": 0.1},
        {"max_spacing": 5.0},
        {"min_spacing": 0.1, "max_spacing": 5.0},
        {"clip_inputs": True},
        {"input_clip_range": (-3.0, 3.0)},
        {"value_range": (0.0, 1.0)},
    ])
    def test_outputs_and_gradients_are_bit_identical(self, kwargs):
        x = np.random.default_rng(3).normal(0.0, 30.0, size=(6, 9)).astype("float32")
        exponential = MonotonicityLayer(method="exponential", **kwargs)
        cumulative = MonotonicityLayer(method="cumulative_exp", **kwargs)
        np.testing.assert_array_equal(_run(exponential, x), _run(cumulative, x))
        np.testing.assert_array_equal(_grad(exponential, x), _grad(cumulative, x))

    def test_clipping_cannot_be_switched_off(self):
        x = np.random.default_rng(4).normal(0.0, 30.0, size=(6, 9)).astype("float32")
        forced = MonotonicityLayer(method="cumulative_exp", clip_inputs=False)
        clipped = MonotonicityLayer(method="exponential", clip_inputs=True)
        np.testing.assert_array_equal(_run(forced, x), _run(clipped, x))
        assert np.all(np.isfinite(_run(forced, x)))
        assert forced.get_config()["clip_inputs"] is False  # stored as given, round trips

    def test_there_is_one_accumulation_in_the_module(self):
        tree = ast.parse(_MODULE.read_text())
        cumsums = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr == "cumsum"
        ]
        assert len(cumsums) == 1, f"{len(cumsums)} cumsum calls; one _accumulate owns it"


class TestTheMethodListHasOneSource:
    def test_the_module_spells_the_method_names_only_in_the_literal(self):
        methods = set(get_args(MonotonicityMethod))
        assert len(methods) == 6
        tree = ast.parse(_MODULE.read_text())
        literal_members = {
            id(node.slice) for node in ast.walk(tree)
            if isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name) and node.value.id == "Literal"
        }
        copies = []
        for node in ast.walk(tree):
            if id(node) in literal_members:
                continue  # the Literal is the one list
            if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                names = {
                    e.value for e in node.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)
                }
                if methods <= names:
                    copies.append(node.lineno)
        assert copies == [], f"a second copy of the method list at lines {copies}"

    def test_an_unknown_method_lists_exactly_the_literal(self):
        with pytest.raises(ValueError) as caught:
            MonotonicityLayer(method="nope")
        for method in get_args(MonotonicityMethod):
            assert method in str(caught.value)

    def test_the_delta_table_covers_the_accumulating_methods(self):
        from dl_techniques.layers.activations import monotonicity_layer as module

        assert set(module._DELTA_FUNCTIONS) | set(RANGE_METHODS) == set(
            get_args(MonotonicityMethod))
        assert set(module._METHODS) == set(get_args(MonotonicityMethod))

    @pytest.mark.parametrize("method", get_args(MonotonicityMethod))
    def test_every_literal_member_builds_through_the_factory(self, method):
        kwargs = {"value_range": (-1.0, 1.0)} if method in RANGE_METHODS else {}
        layer = create_activation_layer("monotonicity", method=method, **kwargs)
        assert layer.method == method


class TestTheAnchorOfNormalizedSoftmax:
    def _layer(self, **kwargs):
        return MonotonicityLayer(
            method="normalized_softmax", value_range=(0.0, 10.0), **kwargs)

    def test_first_input_is_the_default_and_starts_at_the_raw_score(self):
        x = np.random.default_rng(5).normal(0.0, 3.0, size=(5, 6)).astype("float32")
        default, explicit = self._layer(), self._layer(anchor="first_input")
        assert default.anchor == "first_input"
        assert default.get_config()["anchor"] == "first_input"
        np.testing.assert_array_equal(_run(default, x), _run(explicit, x))
        np.testing.assert_array_equal(_run(default, x)[:, 0], x[:, 0])

    def test_range_min_starts_at_the_lower_bound_and_stays_inside_the_range(self):
        x = np.random.default_rng(6).normal(0.0, 30.0, size=(256, 9)).astype("float32")
        y = _run(self._layer(anchor="range_min"), x)
        assert y.min() >= 0.0 and y.max() <= 10.0
        np.testing.assert_array_equal(y[:, 0], 0.0)
        np.testing.assert_allclose(y[:, -1], 10.0, rtol=0.0, atol=2e-6)
        assert np.diff(y, axis=-1).min() >= 0.0

    def test_first_input_leaves_the_range_for_the_same_scores(self):
        x = np.random.default_rng(6).normal(0.0, 30.0, size=(256, 9)).astype("float32")
        y = _run(self._layer(), x)
        assert y.min() < 0.0 or y.max() > 10.0  # the behaviour range_min exists to fix

    @pytest.mark.parametrize("anchor", ["first_input", "range_min"])
    def test_max_spacing_and_clip_inputs_do_not_reach_this_method(self, anchor):
        # The documented table: normalized_softmax ignores both. Measured, not read.
        x = np.random.default_rng(10).normal(0.0, 30.0, size=(16, 7)).astype("float32")
        plain = _run(self._layer(anchor=anchor), x)
        capped = _run(
            self._layer(anchor=anchor, max_spacing=0.01, clip_inputs=True), x)
        np.testing.assert_array_equal(plain, capped)

    def test_range_min_round_trips_and_is_a_factory_parameter(self):
        layer = self._layer(anchor="range_min")
        clone = MonotonicityLayer.from_config(layer.get_config())
        assert clone.anchor == "range_min"
        assert ACTIVATION_REGISTRY["monotonicity"]["optional_params"]["anchor"] == "first_input"
        built = create_activation_layer(
            "monotonicity", method="normalized_softmax",
            value_range=(0.0, 1.0), anchor="range_min")
        assert built.anchor == "range_min"

    @pytest.mark.parametrize("kwargs", [
        {"anchor": "middle"},
        {"anchor": None},
        {"anchor": "range_min", "min_spacing": 0.5},
    ])
    def test_a_bad_anchor_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            self._layer(**kwargs)

    @pytest.mark.parametrize("method", [
        "cumulative_softplus", "exponential", "squared", "cumulative_exp", "sigmoid"])
    def test_range_min_belongs_to_normalized_softmax_only(self, method):
        kwargs = {"value_range": (0.0, 1.0)} if method in RANGE_METHODS else {}
        with pytest.raises(ActivationArgumentError, match="normalized_softmax"):
            MonotonicityLayer(method=method, anchor="range_min", **kwargs)


class TestGradientsVanishOutsideTheBounds:
    """The docstring's claim about ``max_spacing`` and the input clip, measured."""

    def test_a_score_beyond_the_input_clip_has_zero_gradient(self):
        x = np.array([[0.0, 25.0, 0.5]], dtype="float32")
        grad = _grad(MonotonicityLayer(method="exponential"), x)
        assert grad[0, 1] == 0.0
        np.testing.assert_allclose(grad[0, 2], np.exp(0.5), rtol=1e-6)

    def test_a_delta_beyond_max_spacing_has_zero_gradient(self):
        x = np.array([[0.0, 5.0, 0.5]], dtype="float32")
        grad = _grad(MonotonicityLayer(max_spacing=1.0), x)
        assert grad[0, 1] == 0.0  # softplus(5) = 5.007 > 1, capped
        assert grad[0, 2] > 0.0   # softplus(0.5) = 0.974 < 1


@pytest.fixture(params=["float16", "bfloat16"])
def narrow_policy(request) -> str:
    return request.param


class TestNarrowDtypesAccumulateInTheWideDtype:
    """float16 and bfloat16 inputs are summed and exponentiated in float32."""

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_the_output_dtype_follows_the_layer_policy(self, method, narrow_policy):
        kwargs = {"value_range": (-5.0, 5.0)} if method in RANGE_METHODS else {}
        layer = MonotonicityLayer(method=method, dtype=narrow_policy, **kwargs)
        y = layer(tf.constant(np.random.default_rng(7).normal(size=(3, 6)).astype("float32")))
        assert tf.as_dtype(y.dtype).name == narrow_policy
        assert np.all(np.isfinite(np.asarray(tf.cast(y, "float32"))))

    def test_an_overflowing_exp_does_not_poison_the_gradient(self, narrow_policy):
        # exp(15) and exp(20) are inf in float16; the cap makes the forward pass
        # finite, and 0 * inf then made every gradient NaN.
        x = np.array([[0.0, 15.0, 15.0, 20.0, 3.0]], dtype="float32")
        expected = _grad(MonotonicityLayer(method="exponential", max_spacing=1.0), x)
        narrow = MonotonicityLayer(
            method="exponential", max_spacing=1.0, dtype=narrow_policy)
        np.testing.assert_array_equal(_grad(narrow, x), expected)

    def test_a_long_accumulation_is_as_good_as_one_rounding_of_the_output(
        self, narrow_policy
    ):
        rng = np.random.default_rng(0)
        raw = rng.normal(size=(2, 512)).astype("float32")
        narrow_dtype = tf.as_dtype(narrow_policy)
        rounded = tf.cast(tf.constant(raw), narrow_dtype).numpy().astype("float64")
        reference = _run(
            MonotonicityLayer(method="cumulative_softplus", min_spacing=1e-3, dtype="float64"),
            rounded,
        ).astype("float64")
        layer = MonotonicityLayer(
            method="cumulative_softplus", min_spacing=1e-3, dtype=narrow_policy)
        y = np.asarray(tf.cast(layer(tf.constant(raw)), "float64"))
        eps = {"float16": 2.0 ** -10, "bfloat16": 2.0 ** -7}[narrow_policy]
        assert np.all(np.abs(y - reference) <= eps * np.abs(reference) + 1e-3), (
            f"max error {np.abs(y - reference).max()} against one rounding "
            f"{eps * np.abs(reference).max()}"
        )
        assert np.diff(y, axis=-1).min() >= 0.0

    def test_float64_stays_float64(self):
        raw = np.random.default_rng(8).normal(size=(3, 40))
        y = _run(MonotonicityLayer(method="cumulative_softplus", dtype="float64"), raw)
        assert y.dtype == np.float64
        expected = raw[:, :1] + np.concatenate(
            [np.zeros((3, 1)), np.cumsum(np.logaddexp(0.0, raw[:, 1:]), axis=-1)], axis=-1)
        np.testing.assert_allclose(y, expected, rtol=0.0, atol=1e-12)


class TestMaskAndAxisArgument:
    def test_the_layer_declares_that_it_carries_a_mask(self):
        assert MonotonicityLayer().supports_masking is True

    def test_an_embedding_mask_reaches_the_output_without_a_warning(self):
        tokens = keras.Input(shape=(5,), dtype="int32")
        embedded = keras.layers.Embedding(7, 4, mask_zero=True)(tokens)
        out = MonotonicityLayer()(embedded)
        assert out._keras_mask is not None

    def test_a_numpy_integer_axis_is_stored_as_a_python_int(self):
        layer = MonotonicityLayer(axis=np.int64(1))
        assert type(layer.axis) is int and layer.axis == 1
        y = _run(layer, np.random.default_rng(9).normal(size=(2, 5, 3)).astype("float32"))
        assert np.all(np.diff(y, axis=1) >= 0.0)

    @pytest.mark.parametrize("axis", [True, False, np.bool_(True), 1.0, "1", None])
    def test_a_non_integer_axis_is_a_type_error(self, axis):
        with pytest.raises(ActivationArgumentTypeError):
            MonotonicityLayer(axis=axis)

    def test_the_range_message_names_the_axis_and_the_rank(self):
        with pytest.raises(ActivationArgumentError, match=r"axis=3 is out of range.*rank 3"):
            MonotonicityLayer(axis=3)(tf.zeros((2, 3, 4)))
        with pytest.raises(ActivationArgumentError, match="at least 2"):
            MonotonicityLayer(axis=-1).compute_output_shape((4, 1))
