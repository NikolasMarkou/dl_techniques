"""Tests for ``utils/validation.py`` -- the five shared argument checks.

The three pre-existing helpers (``positive_int``, ``positive_float``,
``non_negative_float``) are pinned here together with the two added for the
``layers/mixtures`` layers (``float_in_range``, ``one_of``), so the module has one
suite that states the shared contract instead of five suites that each guess it.
"""

import math

import numpy as np
import pytest

from dl_techniques.utils.validation import (
    MAX_TENSOR_DIM,
    float_in_range,
    non_negative_float,
    one_of,
    positive_float,
    positive_int,
)


# --------------------------------------------------------------------- counts

class TestPositiveInt:

    @pytest.mark.parametrize("value", [1, 7, np.int64(4), np.int32(9), MAX_TENSOR_DIM])
    def test_accepts_an_integral_and_returns_a_builtin_int(self, value):
        result = positive_int(value, "units", "Layer")
        assert type(result) is int and result == int(value)

    @pytest.mark.parametrize("value", [
        0, -1, True, False, np.bool_(True), 2.5, 16.0, "4", None, [4],
        MAX_TENSOR_DIM + 1,
    ])
    def test_refuses_everything_else(self, value):
        with pytest.raises(ValueError):
            positive_int(value, "units", "Layer")

    def test_the_message_names_the_owner_the_argument_and_the_value(self):
        with pytest.raises(ValueError) as excinfo:
            positive_int(0, "units", "Layer")
        message = str(excinfo.value)
        assert "Layer" in message and "units" in message and "0" in message


# --------------------------------------------------------------------- scales

class TestPositiveAndNonNegativeFloat:

    @pytest.mark.parametrize("value", [0.5, 1, np.float32(0.25), np.float64(3.0)])
    def test_positive_float_accepts_and_coerces(self, value):
        result = positive_float(value, "temperature", "Layer")
        assert type(result) is float and result == float(value)

    @pytest.mark.parametrize("value", [
        0, 0.0, -1.0, True, np.bool_(False), float("nan"), float("inf"),
        float("-inf"), "0.5", None, [0.5],
    ])
    def test_positive_float_refuses(self, value):
        with pytest.raises(ValueError):
            positive_float(value, "temperature", "Layer")

    def test_non_negative_float_admits_zero(self):
        assert non_negative_float(0.0, "strength", "Layer") == 0.0

    @pytest.mark.parametrize("value", [-0.1, True, float("nan"), float("inf"), "0"])
    def test_non_negative_float_still_refuses(self, value):
        with pytest.raises(ValueError):
            non_negative_float(value, "strength", "Layer")


# ------------------------------------------------------------------ intervals

class TestFloatInRange:

    @pytest.mark.parametrize("closed,inside,outside", [
        ("both", [0.0, 0.5, 1.0], [-0.1, 1.1]),
        ("left", [0.0, 0.5], [-0.1, 1.0, 1.1]),
        ("right", [0.5, 1.0], [0.0, -0.1, 1.1]),
        ("neither", [0.5], [0.0, 1.0, -0.1, 1.1]),
    ])
    def test_the_closed_argument_selects_the_ends(self, closed, inside, outside):
        for value in inside:
            assert float_in_range(value, "x", low=0.0, high=1.0, closed=closed) == value
        for value in outside:
            with pytest.raises(ValueError):
                float_in_range(value, "x", low=0.0, high=1.0, closed=closed)

    @pytest.mark.parametrize("value", [
        True, np.bool_(True), float("nan"), float("inf"), float("-inf"), "0.5", None,
        [0.5],
    ])
    def test_refuses_non_numbers_and_non_finite(self, value):
        with pytest.raises(ValueError):
            float_in_range(value, "x", low=0.0, high=1.0, closed="both")

    def test_a_numpy_real_is_accepted_and_coerced(self):
        result = float_in_range(np.float32(0.5), "x", low=0.0, high=1.0)
        assert type(result) is float

    def test_the_message_spells_the_interval(self):
        with pytest.raises(ValueError) as excinfo:
            float_in_range(1.5, "momentum", "KMeansLayer", low=0.0, high=1.0, closed="left")
        message = str(excinfo.value)
        assert "KMeansLayer: momentum" in message
        assert "[0, 1)" in message, message
        assert "1.5" in message

    def test_an_unknown_closed_spelling_is_refused(self):
        with pytest.raises(ValueError, match="closed must be one of"):
            float_in_range(0.5, "x", low=0.0, high=1.0, closed="half")


# ---------------------------------------------------------------- vocabulary

class TestOneOf:

    def test_a_legal_value_is_returned_unchanged(self):
        assert one_of("basis", "output_mode", "RBFLayer", legal={"basis", "normalized"}) == "basis"

    @pytest.mark.parametrize("value", ["bogus", 5, None, ["basis"], True])
    def test_anything_else_is_refused(self, value):
        with pytest.raises(ValueError):
            one_of(value, "output_mode", "RBFLayer", legal={"basis", "normalized"})

    def test_the_message_prints_the_set_sorted(self):
        with pytest.raises(ValueError) as excinfo:
            one_of("bogus", "output_mode", "RBFLayer", legal={"normalized", "basis"})
        message = str(excinfo.value)
        assert "['basis', 'normalized']" in message, message
        assert "bogus" in message

    def test_an_empty_legal_set_refuses_everything(self):
        with pytest.raises(ValueError, match=r"must be one of \[\]"):
            one_of("basis", "output_mode", "MeanShiftLayer", legal=frozenset())


# ------------------------------------------------------------------- the rule

def test_no_helper_admits_a_bool_as_a_number():
    """The one rule every helper shares: ``isinstance(True, int)`` must not let a bool in."""
    for check in (
        lambda v: positive_int(v, "x"),
        lambda v: positive_float(v, "x"),
        lambda v: non_negative_float(v, "x"),
        lambda v: float_in_range(v, "x", low=0.0, high=2.0),
    ):
        with pytest.raises(ValueError):
            check(True)


def test_no_helper_admits_a_non_finite_number():
    for value in (math.nan, math.inf, -math.inf):
        for check in (
            lambda v: positive_float(v, "x"),
            lambda v: non_negative_float(v, "x"),
            lambda v: float_in_range(v, "x", low=-math.inf, high=math.inf),
        ):
            with pytest.raises(ValueError):
                check(value)
