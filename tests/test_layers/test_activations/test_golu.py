"""Tests for the GoLU (Gompertz Linear Unit) activation layer."""

import os
import tempfile

import numpy as np
import keras
import pytest

from dl_techniques.layers.activations.golu import GoLU


def _x() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((4, 8)).astype("float32")


class TestGoLU:

    def test_construction_defaults(self) -> None:
        layer = GoLU()
        assert layer.alpha == 1.0 and layer.beta == 1.0 and layer.gamma == 1.0

    def test_construction_custom(self) -> None:
        layer = GoLU(alpha=2.0, beta=0.5, gamma=1.5)
        assert layer.alpha == 2.0 and layer.beta == 0.5 and layer.gamma == 1.5

    def test_forward_pass(self) -> None:
        layer = GoLU()
        y = layer(_x())
        assert tuple(y.shape) == (4, 8)
        assert np.all(np.isfinite(keras.ops.convert_to_numpy(y)))

    def test_compute_output_shape(self) -> None:
        layer = GoLU()
        x = _x()
        assert tuple(layer.compute_output_shape(x.shape)) == tuple(layer(x).shape)

    def test_serialization_round_trip(self) -> None:
        inp = keras.Input(shape=(8,))
        out = GoLU(alpha=1.5, beta=0.7, gamma=1.2)(inp)
        model = keras.Model(inp, out)
        x = _x()
        y0 = model(x)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "golu.keras")
            model.save(path)
            loaded = keras.models.load_model(path)
        y1 = loaded(x)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(y0), keras.ops.convert_to_numpy(y1), atol=1e-6
        )


# ---------------------------------------------------------------------
# Mechanism oracles -- plan-2026-08-27T103353-60745fe0 / iter-2/step-9.
#
# The iter-2/step-8 mutation probe replaced the Gompertz gate
# (`alpha * exp(-beta * exp(-gamma * x))` -> `keras.ops.sigmoid(inputs)`),
# which degenerates GoLU into SiLU and makes `alpha`, `beta` and `gamma`
# DEAD KNOBS. That moved the output by max|delta| = 0.2419 on all 48 values
# and all five pre-existing tests still passed: the suite was BLIND. Nothing
# here read a value; the file tested construction, finiteness, output shape
# and a save/load round-trip, and a round-trip of a dead knob round-trips
# just as cleanly as a live one.
#
# Two oracles below: the closed-form Gompertz gate in NumPy, and a knob-effect
# arm proving each of the three parameters actually reaches the output.
# ---------------------------------------------------------------------


class TestGoLUMechanismOracle:

    @pytest.mark.parametrize(
        "alpha,beta,gamma",
        [(1.0, 1.0, 1.0), (1.5, 0.7, 1.2), (2.0, 0.5, 1.5)],
    )
    def test_matches_the_closed_form_gompertz_gate(
            self, alpha: float, beta: float, gamma: float
    ) -> None:
        """Equals `x * alpha * exp(-beta * exp(-gamma * x))` in float64 NumPy.

        The Gompertz gate is asymmetric and is NOT a sigmoid; writing it out
        in NumPy is what separates GoLU from SiLU. All three parameters appear
        in the reference, so a gate that ignores them fails here.

        Tolerance atol=1e-6, rtol=0. Derivation: measured max absolute error
        across the three parameter triples is 1.160e-07 on outputs of
        magnitude <= ~4, i.e. about one float32 ulp at that magnitude
        (ulp(4.0) = 4.77e-07 -- the measurement is in fact tighter than one
        ulp there). rtol is pinned to 0 for a pure absolute bound.
        """
        x = _x()
        y = keras.ops.convert_to_numpy(GoLU(alpha=alpha, beta=beta, gamma=gamma)(x))

        v = x.astype(np.float64)
        reference = v * alpha * np.exp(-beta * np.exp(-gamma * v))

        np.testing.assert_allclose(y, reference, atol=1e-6, rtol=0.0)

    @pytest.mark.parametrize(
        "knob,value,minimum_delta",
        [("alpha", 1.5, 0.05), ("beta", 0.5, 0.05), ("gamma", 2.0, 0.05)],
    )
    def test_each_gate_parameter_reaches_the_output(
            self, knob: str, value: float, minimum_delta: float
    ) -> None:
        """Changing one of `alpha` / `beta` / `gamma` must change the output.

        A dead-knob assertion. The step-8 mutation replaced the gate with a
        parameterless sigmoid, which leaves all three constructor arguments
        stored on the layer (so `get_config` still round-trips them) while
        none of them reach `call`.

        Threshold 0.05. Derivation: the measured `max|delta|` against the
        default `GoLU()` is 0.5294 (alpha=1.5), 0.1911 (beta=0.5) and 0.2215
        (gamma=2.0) on this input. 0.05 is below the smallest of those by
        ~3.8x and far above float32 noise (~1e-07), so the arm neither
        tracks a rounding wobble nor sits at the edge of its own measurement.
        """
        x = _x()
        baseline = keras.ops.convert_to_numpy(GoLU()(x))
        changed = keras.ops.convert_to_numpy(GoLU(**{knob: value})(x))

        assert np.abs(changed - baseline).max() > minimum_delta


# ---------------------------------------------------------------------
# Step 10 of plan-2026-12-09T143156-1f87a838: the dtype rule goes through
# `common.dtype_name` / `widened_dtype` (the cap is derived from the work
# dtype's range, not from a dtype-name compare), and the citation is the paper's.
# ---------------------------------------------------------------------


class TestGoLUCapFollowsTheWorkDtype:

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_a_far_negative_input_gives_a_finite_output_and_gradient(self, dtype) -> None:
        import tensorflow as tf
        x = tf.constant([-1e4, -800.0, -100.0, -50.0, 0.0, 50.0], dtype=dtype)
        layer = GoLU(dtype=dtype)
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = layer(x)
        grad = tape.gradient(y, x).numpy()
        assert np.all(np.isfinite(y.numpy())) and np.all(np.isfinite(grad))
        assert y.numpy()[0] == 0.0 and grad[0] == 0.0

    def test_the_float64_cap_is_not_the_float32_one(self) -> None:
        # beta = 1e-100 keeps the gate open until exp(-gamma * x) reaches 1e100: at
        # x = -300, exp(300) = 1.9e130, so the exact gate is exp(-1.9e30) = 0 and the
        # output is 0. A float32-sized cap (80) would stop the exponent at exp(80) =
        # 5.5e34, where beta * exp(80) = 5.5e-66 leaves the gate at 1 and the output
        # at -300.
        x = np.array([-300.0, -100.0, -10.0, 0.0, 10.0])
        y = keras.ops.convert_to_numpy(GoLU(beta=1e-100, dtype="float64")(x))
        reference = x * np.exp(-1e-100 * np.exp(-x))
        np.testing.assert_allclose(y, reference, rtol=1e-14, atol=0.0)
        assert y[0] == 0.0

    @pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
    def test_a_low_precision_input_runs_wide_and_returns_its_own_dtype(self, dtype) -> None:
        x = np.array([-30.0, -2.0, 0.0, 2.0, 30.0], dtype="float32")
        y = GoLU(dtype=dtype)(x)
        assert keras.ops.convert_to_numpy(y).dtype.name == dtype
        assert np.all(np.isfinite(keras.ops.convert_to_numpy(y).astype("float32")))


class TestGoLUDocumentation:

    def test_the_citation_names_the_paper_and_its_arxiv_id(self) -> None:
        import importlib
        golu = importlib.import_module("dl_techniques.layers.activations.golu")
        doc = " ".join(golu.__doc__.split())
        assert "2502.03654" in doc
        assert "Gompertz Linear Units: Leveraging Asymmetry for Enhanced Learning Dynamics" in doc
        assert "Das" in doc and "Hutter" in doc
        assert "Anonymous" not in doc
