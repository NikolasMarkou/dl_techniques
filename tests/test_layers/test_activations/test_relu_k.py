"""Tests for the ReLUK activation layer."""

import os
import tempfile

import numpy as np
import keras
import pytest

from dl_techniques.layers.activations.relu_k import ReLUK


def _x() -> np.ndarray:
    rng = np.random.default_rng(2)
    return rng.standard_normal((4, 8)).astype("float32")


class TestReLUK:

    def test_construction(self) -> None:
        assert ReLUK(k=2).k == 2

    def test_invalid_k_type(self) -> None:
        with pytest.raises(TypeError):
            ReLUK(k=2.5)

    def test_invalid_k_value(self) -> None:
        with pytest.raises(ValueError):
            ReLUK(k=0)

    def test_forward_pass(self) -> None:
        y = keras.ops.convert_to_numpy(ReLUK(k=3)(_x()))
        assert y.shape == (4, 8)
        assert np.all(y >= 0.0)

    def test_compute_output_shape(self) -> None:
        layer = ReLUK(k=3)
        x = _x()
        assert tuple(layer.compute_output_shape(x.shape)) == tuple(layer(x).shape)

    def test_serialization_round_trip(self) -> None:
        inp = keras.Input(shape=(8,))
        out = ReLUK(k=2)(inp)
        model = keras.Model(inp, out)
        x = _x()
        y0 = model(x)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "reluk.keras")
            model.save(path)
            loaded = keras.models.load_model(path)
        y1 = loaded(x)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(y0), keras.ops.convert_to_numpy(y1), atol=1e-6
        )


# ---------------------------------------------------------------------
# Mechanism oracles -- plan-2026-08-27T103353-60745fe0 / iter-2/step-9.
#
# The iter-2/step-8 mutation probe deleted this layer's defining step
# (`return keras.ops.power(relu_output, float(self.k))` -> `return
# relu_output`, leaving the `k == 1` fast path intact so the layer becomes
# plain ReLU for EVERY k). That moved the output by max|delta| = 5.57226 and
# all six pre-existing tests in this file still passed: the suite was BLIND.
# `test_forward_pass` only checks `y >= 0`, which plain ReLU satisfies too.
#
# The two oracles below are derivable without reading relu_k.py: one is the
# closed form `max(0, x)**k` evaluated in NumPy, the other is the algebraic
# invariant that defines the layer -- degree-k positive homogeneity.
# ---------------------------------------------------------------------


class TestReLUKMechanismOracle:

    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    def test_matches_the_numpy_closed_form(self, k: int) -> None:
        """`ReLUK(k)(x)` equals `max(0, x) ** k`, evaluated in float64 NumPy.

        Tolerance rtol=1e-6, atol=0. Derivation: the two sides differ only by
        float32 rounding of the power op. Measured max relative error over
        k in {1,2,3,4} on this input is 1.207e-07 -- about one float32 ulp
        (np.finfo(float32).eps = 1.192e-07) -- so 1e-6 carries ~8 ulp of
        headroom. atol is deliberately 0: every negative entry is exactly 0.0
        on both sides, so an absolute floor could only mask a real error on
        the positive half, where the values are O(1).
        """
        x = _x()
        y = keras.ops.convert_to_numpy(ReLUK(k=k)(x))
        reference = np.maximum(0.0, x.astype(np.float64)) ** k
        np.testing.assert_allclose(y, reference, rtol=1e-6, atol=0.0)

    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    @pytest.mark.parametrize("c", [0.5, 2.0, 3.0])
    def test_is_positively_homogeneous_of_degree_k(self, k: int, c: float) -> None:
        """`f(c*x) == c**k * f(x)` for every `c > 0`.

        This is the whole point of the layer and it needs no reference
        implementation: `max(0, cx)^k = c^k max(0, x)^k` exactly, in real
        arithmetic, for c > 0. Plain ReLU is homogeneous of degree 1 ONLY, so
        the k=2/3/4 arms fail immediately if the power step is removed.

        Tolerance rtol=2e-6, atol=0. Derivation: measured max relative error
        is 3.600e-07 (k=4, c=3, where the compared values reach ~1449), about
        3 float32 ulp; 2e-6 is ~17 ulp. atol=0 for the same reason as above --
        the negative half is exactly 0.0 on both sides, so `assert_allclose`
        compares 0 against 0 there and passes with a zero budget.
        """
        x = _x()
        y = keras.ops.convert_to_numpy(ReLUK(k=k)(x))
        y_scaled = keras.ops.convert_to_numpy(ReLUK(k=k)((c * x).astype("float32")))
        np.testing.assert_allclose(y_scaled, (c ** k) * y, rtol=2e-6, atol=0.0)


# ---------------------------------------------------------------------
# Step 10 of plan-2026-12-09T143156-1f87a838 (C3): repeated multiplication for
# k <= 4, `power` above. `keras.ops.power(r, 3.0)` is not `r * r * r`: on
# TensorFlow it differs on 14.9% of float64 points and on 13% of float32 ones.
# ---------------------------------------------------------------------


def _relu_k_reference_product(r: np.ndarray, k: int) -> np.ndarray:
    if k == 1:
        return r
    if k == 2:
        return r * r
    if k == 3:
        return r * r * r
    square = r * r
    return square * square


class TestReLUKMultiplication:

    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_k_up_to_four_is_the_exact_product(self, k: int, dtype: str) -> None:
        rng = np.random.default_rng(11)
        x = (rng.standard_normal(20000) * 3.0).astype(dtype)
        y = keras.ops.convert_to_numpy(ReLUK(k=k, dtype=dtype)(x))
        assert y.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(
            y, _relu_k_reference_product(np.maximum(x, 0), k)
        )

    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    def test_the_float64_result_is_within_two_ulp_of_the_exact_power(self, k: int) -> None:
        # Exact rational reference: fractions.Fraction(x) ** k rounded once.
        from fractions import Fraction
        rng = np.random.default_rng(12)
        x = np.abs(rng.standard_normal(500) * 3.0) + 1e-3
        y = keras.ops.convert_to_numpy(ReLUK(k=k, dtype="float64")(x))
        exact = np.array([float(Fraction(float(v)) ** k) for v in x])
        ulp = np.spacing(exact)
        assert np.all(np.abs(y - exact) <= 2.0 * ulp), np.max(np.abs(y - exact) / ulp)

    @pytest.mark.parametrize("k", [5, 6, 9])
    def test_a_larger_k_goes_through_power(self, k: int) -> None:
        rng = np.random.default_rng(13)
        x = np.abs(rng.standard_normal(2000)) + 0.1
        y = keras.ops.convert_to_numpy(ReLUK(k=k, dtype="float64")(x))
        np.testing.assert_allclose(y, x ** k, rtol=1e-14, atol=0.0)

    @pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
    def test_the_gradient_is_k_x_to_the_k_minus_one(self, k: int) -> None:
        import tensorflow as tf
        x = tf.constant([-2.0, -0.5, 0.5, 1.5, 3.0], dtype=tf.float64)
        layer = ReLUK(k=k, dtype="float64")
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = layer(x)
        expected = np.where(x.numpy() > 0, k * np.maximum(x.numpy(), 0) ** (k - 1), 0.0)
        np.testing.assert_allclose(tape.gradient(y, x).numpy(), expected, rtol=1e-12)

    def test_the_repr_is_kept_because_a_test_asserts_it(self) -> None:
        # D-015: a custom repr stays when a test asserts it
        # (tests/test_layers/test_relu_k.py::TestReLUK::test_repr_method).
        assert repr(ReLUK(k=2, name="r")) == "ReLUK(k=2, name='r')"

    def test_construction_logs_at_debug_not_info(self, caplog) -> None:
        import logging
        with caplog.at_level(logging.INFO, logger="dl"):
            ReLUK(k=2)
        assert not [r for r in caplog.records if "ReLUK" in r.getMessage()]
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="dl"):
            ReLUK(k=2)
        assert [r for r in caplog.records
                if "ReLUK" in r.getMessage() and r.levelno == logging.DEBUG]


class TestReLUKDocumentation:

    def test_the_citations_are_the_ones_the_layer_serves(self) -> None:
        import importlib
        relu_k = importlib.import_module("dl_techniques.layers.activations.relu_k")
        doc = " ".join(relu_k.__doc__.split())
        assert "2412.13571" in doc and "PowerMLP" in doc
        assert "Rectified Power Units" in doc
        # The two papers it used to cite are not about ReLU^k.
        assert "Searching for" not in doc and "Lipschitz" not in doc
