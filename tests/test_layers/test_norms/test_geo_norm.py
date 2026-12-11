"""Tests for GeoNorm.

The oracle recomputes the update in float64 NumPy from the paper's equations. The
decay and clamp tests read the rotation angle off the output (``arccos`` of the
cosine between ``x`` and the result), because the released Appendix D listing it
comes from has a harmonic branch that assigns to the wrong variable and therefore
never decays: a test that only checks shapes and finiteness cannot see that.

RED record (research/2026_keras_custom_models_instructions_v2.md, house rule 2). Each mutation was
injected into ``geo_norm.py`` in turn, this file run, and the file restored. Measured 2026-11-20, CPU,
125 tests in the file, baseline 125 passed:

====================================================  ======  ===================================
injection                                             failed  first-line evidence
====================================================  ======  ===================================
no step decay (``theta = alpha * ratio``)              40     schedule, angle, clamp-decay tests
no tangent projection                                  66     perpendicular/parallel twin, oracle
drop the ``radius`` factor of the tangent term         66     homogeneity error 0.21 (c=0.5), 0.14 (c=3)
gradient blind to the projection (stop_gradient)        1     central differences: 8.2e-02 vs 1.4e-11
statistics in the input dtype (float16 overflow)        1     half-precision statistics test
clamp ignored                                          29     clamp, default-clamp, oracle tests
no static contract re-assertion in ``call``             1     mismatched-pair test
====================================================  ======  ===================================

The half-precision statistics test was first written without the ``mixed_float16`` policy, passed with
the statistics narrowed to float16 (Keras autocasts the inputs to float32 before ``call`` under the
default policy), and was repaired after that injection exposed it.
"""

import inspect
import json
import math
import os
import tempfile

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.norms import GeoNorm

# ---------------------------------------------------------------------

B, L, D = 3, 5, 16

# Tolerance of the float64 NumPy oracle, relative to max(1, output absmax). Measured 2026-11-20, CPU,
# float32, schedule harmonic, layer_idx 2: max|layer - oracle| / max(1, absmax) = 5.2e-08. Defects it
# must catch: alpha 1.01 moves the output by 2.0e-03, a layer_idx off by one by 5.0e-02. 1e-5 is
# 190x above the floor and 200x below the smallest defect.
ORACLE_RTOL = 1e-5


def _pair(seed=0, scale_s=1.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(B, L, D)).astype("float32")
    s = (scale_s * rng.normal(size=(B, L, D))).astype("float32")
    return x, s


def _run(layer, x, s, **kwargs):
    return keras.ops.convert_to_numpy(layer([x, s], **kwargs)).astype("float64")


def _decay(schedule, k, total=None):
    return {"harmonic": 1.0 / (k + 1), "sqrt": 1.0 / math.sqrt(k + 1),
            "linear": None if total is None else (total - k) / total}[schedule]


def _oracle(x, s, schedule="harmonic", alpha=1.0, clamp=math.pi / 4, k=0, total=None):
    x = x.astype("float64")
    s = s.astype("float64")
    radius = np.linalg.norm(x, axis=-1, keepdims=True)
    v = s - (x * s).sum(-1, keepdims=True) / radius ** 2 * x
    vnorm = np.linalg.norm(v, axis=-1, keepdims=True)
    ratio = vnorm / radius
    if clamp is not None:
        ratio = np.minimum(ratio, clamp)
    theta = alpha * _decay(schedule, k, total) * ratio
    return np.cos(theta) * x + radius * np.sin(theta) * v / vnorm


def _angle(x, y):
    x = x.astype("float64")
    cos = (x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))
    return np.arccos(np.clip(cos, -1.0, 1.0))


# ---------------------------------------------------------------------

class TestConstruction:

    def test_defaults(self):
        layer = GeoNorm()
        assert (layer.schedule, layer.alpha, layer.total_layers) == ("harmonic", 1.0, None)
        assert layer.clamp == pytest.approx(math.pi / 4)

    @pytest.mark.parametrize("bad", [
        dict(schedule="cosine"), dict(schedule="harnomic"),
        dict(alpha=0.0), dict(alpha=-1.0),
        dict(clamp=0.0), dict(clamp=-0.5),
        dict(epsilon=0.0),
        dict(total_layers=0), dict(total_layers=-3),
        dict(schedule="linear"),
    ])
    def test_invalid_configuration_raises(self, bad):
        with pytest.raises(ValueError):
            GeoNorm(**bad)

    @pytest.mark.parametrize("bad", [
        dict(total_layers=2.5), dict(total_layers=True), dict(schedule=1),
        dict(reorthogonalize=1), dict(alpha="a"), dict(clamp="a"), dict(epsilon="a"),
        # #16: a 0-d array is refused like everywhere else in the package
        dict(alpha=np.array(0.5)), dict(clamp=np.array(0.5)), dict(epsilon=np.array(1e-6)),
    ])
    def test_a_wrong_type_raises_type_error(self, bad):
        (name,) = bad
        with pytest.raises(TypeError, match=f"^{name} must be "):
            GeoNorm(**bad)

    def test_clamp_can_be_switched_off(self):
        assert GeoNorm(clamp=None).clamp is None

    def test_linear_with_total_layers_is_valid(self):
        assert GeoNorm(schedule="linear", total_layers=12).total_layers == 12

    def test_has_no_weights(self):
        layer = GeoNorm()
        layer(list(_pair()))
        assert layer.weights == [] and layer.count_params() == 0


class TestBuild:

    @pytest.mark.parametrize("shapes", [
        (B, L, D), [(B, L, D)], [(B, L, D), (B, L, D), (B, L, D)],
        [(B, L, D), (B, L)], [(B, L, D), (B, L, D + 1)],
    ])
    def test_malformed_input_shapes_raise(self, shapes):
        with pytest.raises(ValueError):
            GeoNorm().build(shapes)

    def test_dynamic_dimensions_are_accepted(self):
        GeoNorm().build([(None, None, D), (None, None, D)])

    def test_compute_output_shape_is_the_state_shape(self):
        assert GeoNorm().compute_output_shape([(None, 7, D), (None, 7, D)]) == (None, 7, D)


# ---------------------------------------------------------------------

class TestAgainstTheOracle:

    @pytest.mark.parametrize("schedule,total", [("harmonic", None), ("sqrt", None), ("linear", 6)])
    @pytest.mark.parametrize("k", [0, 1, 4])
    @pytest.mark.parametrize("scale_s", [0.05, 1.0, 40.0])
    def test_matches_the_equations(self, schedule, total, k, scale_s):
        x, s = _pair(scale_s=scale_s)
        layer = GeoNorm(schedule=schedule, total_layers=total)
        got = _run(layer, x, s, layer_idx=k)
        want = _oracle(x, s, schedule=schedule, k=k, total=total)
        np.testing.assert_allclose(got, want, rtol=0, atol=ORACLE_RTOL * max(1.0, np.abs(want).max()))

    @pytest.mark.parametrize("clamp", [None, 0.1, math.pi / 2])
    @pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
    def test_matches_the_equations_for_clamp_and_alpha(self, clamp, alpha):
        x, s = _pair(scale_s=10.0)
        got = _run(GeoNorm(alpha=alpha, clamp=clamp), x, s, layer_idx=2)
        want = _oracle(x, s, alpha=alpha, clamp=clamp, k=2)
        np.testing.assert_allclose(got, want, rtol=0, atol=ORACLE_RTOL * max(1.0, np.abs(want).max()))


class TestGeometry:

    @pytest.mark.parametrize("clamp", [None, math.pi / 4])
    @pytest.mark.parametrize("k", [0, 3])
    def test_the_state_stays_on_its_sphere(self, clamp, k):
        x, s = _pair(scale_s=5.0)
        y = _run(GeoNorm(clamp=clamp), x, s, layer_idx=k)
        np.testing.assert_allclose(
            np.linalg.norm(y, axis=-1), np.linalg.norm(x.astype("float64"), axis=-1), rtol=2e-6, atol=0)

    def test_a_step_parallel_to_the_state_does_not_move_it(self):
        x, _ = _pair()
        y = _run(GeoNorm(), x, 3.7 * x)
        np.testing.assert_allclose(y, x, rtol=0, atol=2e-5)

    def test_a_zero_update_does_not_move_it(self):
        x, _ = _pair()
        y = _run(GeoNorm(), x, np.zeros_like(x))
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-6)

    def test_a_small_step_follows_the_tangent(self):
        """Without a clamp, a tiny update moves x by alpha * decay * v, to second order."""
        x, s = _pair(scale_s=1e-3)
        y = _run(GeoNorm(clamp=None), x, s, layer_idx=0)
        radius_sq = (x.astype("float64") ** 2).sum(-1, keepdims=True)
        v = s - (x * s).sum(-1, keepdims=True) / radius_sq * x
        np.testing.assert_allclose(y - x, v, rtol=0, atol=1e-5)


class TestStepDecay:
    """Read the angle off the output; a schedule that is wired to nothing leaves it unchanged."""

    @pytest.mark.parametrize("schedule,total,expected", [
        ("harmonic", None, lambda k: 1.0 / (k + 1)),
        ("sqrt", None, lambda k: 1.0 / math.sqrt(k + 1)),
        ("linear", 8, lambda k: (8 - k) / 8),
    ])
    @pytest.mark.parametrize("k", [0, 1, 3, 7])
    def test_the_angle_follows_the_schedule(self, schedule, total, expected, k):
        x, s = _pair(scale_s=0.2)
        layer = GeoNorm(schedule=schedule, total_layers=total, clamp=None)
        radius = np.linalg.norm(x.astype("float64"), axis=-1)
        radius_sq = radius ** 2
        v = s - (x * s).sum(-1, keepdims=True) / radius_sq[..., None] * x
        ratio = np.linalg.norm(v, axis=-1) / radius
        angle = _angle(x, _run(layer, x, s, layer_idx=k))
        np.testing.assert_allclose(angle, expected(k) * ratio, rtol=1e-3, atol=1e-5)

    def test_a_deeper_block_takes_a_smaller_step(self):
        x, s = _pair(scale_s=0.2)
        layer = GeoNorm(clamp=None)
        angles = [_angle(x, _run(layer, x, s, layer_idx=k)).mean() for k in range(5)]
        assert all(a > b for a, b in zip(angles, angles[1:]))

    def test_alpha_scales_the_angle(self):
        x, s = _pair(scale_s=0.1)
        one = _angle(x, _run(GeoNorm(alpha=1.0, clamp=None), x, s)).mean()
        half = _angle(x, _run(GeoNorm(alpha=0.5, clamp=None), x, s)).mean()
        assert half == pytest.approx(0.5 * one, rel=1e-3)


class TestClamp:

    @pytest.mark.parametrize("k", [0, 2])
    def test_the_default_clamp_caps_the_angle_before_the_decay(self, k):
        x, s = _pair(scale_s=1e4)
        angle = _angle(x, _run(GeoNorm(), x, s, layer_idx=k))
        np.testing.assert_allclose(angle, (math.pi / 4) / (k + 1), rtol=1e-4)

    def test_a_custom_clamp(self):
        x, s = _pair(scale_s=1e4)
        angle = _angle(x, _run(GeoNorm(clamp=0.3), x, s))
        np.testing.assert_allclose(angle, 0.3, rtol=1e-4)

    def test_clamp_none_lets_a_huge_step_rotate_further(self):
        x, s = _pair(scale_s=1e4)
        clamped = _angle(x, _run(GeoNorm(), x, s)).mean()
        free = _angle(x, _run(GeoNorm(clamp=None), x, s)).mean()
        assert clamped == pytest.approx(math.pi / 4, rel=1e-4)
        assert free > clamped + 0.1

    def test_a_small_step_is_untouched_by_the_clamp(self):
        x, s = _pair(scale_s=0.01)
        np.testing.assert_allclose(
            _run(GeoNorm(), x, s), _run(GeoNorm(clamp=None), x, s), rtol=0, atol=1e-7)


# ---------------------------------------------------------------------

class TestRobustness:

    def test_zero_state_and_zero_update_are_finite(self):
        z = np.zeros((B, L, D), "float32")
        x, s = _pair()
        for a, b in ((z, z), (z, s), (x, z)):
            assert np.isfinite(_run(GeoNorm(), a, b)).all()

    @pytest.mark.parametrize("which", ["both_zero", "state_zero", "update_zero", "generic"])
    def test_gradients_are_finite(self, which):
        x, s = _pair()
        z = np.zeros_like(x)
        a, b = {"both_zero": (z, z), "state_zero": (z, s), "update_zero": (x, z), "generic": (x, s)}[which]
        a, b = tf.constant(a), tf.constant(b)
        layer = GeoNorm()
        with tf.GradientTape() as tape:
            tape.watch([a, b])
            loss = tf.reduce_sum(layer([a, b], layer_idx=1) ** 2 * tf.range(1.0, D + 1.0))
        grads = tape.gradient(loss, [a, b])
        assert all(g is not None and np.isfinite(g.numpy()).all() for g in grads)

    def test_a_huge_magnitude_stays_finite(self):
        x, s = _pair(scale_s=1e18)
        assert np.isfinite(_run(GeoNorm(), x * 1e10, s)).all()

    def test_a_masked_position_is_not_special(self):
        x, s = _pair()
        full = _run(GeoNorm(), x, s)
        np.testing.assert_allclose(_run(GeoNorm(), x[:, :2], s[:, :2]), full[:, :2], rtol=0, atol=1e-6)

    def test_layer_idx_may_be_a_tensor(self):
        x, s = _pair()
        a = _run(GeoNorm(), x, s, layer_idx=3)
        b = _run(GeoNorm(), x, s, layer_idx=tf.constant(3))
        np.testing.assert_allclose(a, b, rtol=0, atol=0)

    def test_mixed_precision_is_finite_and_keeps_the_dtype(self, dtype_policy):
        x, s = _pair(scale_s=3.0)
        y = GeoNorm()([tf.constant(x, tf.as_dtype(
            {"float32": "float32", "mixed_float16": "float16", "float64": "float64"}[dtype_policy])),
            tf.constant(s, tf.as_dtype(
                {"float32": "float32", "mixed_float16": "float16", "float64": "float64"}[dtype_policy]))])
        assert keras.backend.standardize_dtype(y.dtype) == {
            "float32": "float32", "mixed_float16": "float16", "float64": "float64"}[dtype_policy]
        y = keras.ops.convert_to_numpy(y).astype("float64")
        assert np.isfinite(y).all()
        tolerance = {"float32": 2e-6, "mixed_float16": 2e-3, "float64": 1e-12}[dtype_policy]
        np.testing.assert_allclose(
            np.linalg.norm(y, axis=-1), np.linalg.norm(x.astype("float64"), axis=-1), rtol=tolerance * 4, atol=0)

    def test_the_statistics_do_not_overflow_in_half_precision(self, mixed_float16_policy):
        """A float16 sum of squares of norm-300 vectors is 9e4, past the float16 maximum of 65504.

        Needs the mixed_float16 policy: under the default float32 policy Keras autocasts the float16
        inputs to float32 before call(), so the hazard never reaches the layer (the first version of
        this test did exactly that and passed with the statistics narrowed to float16)."""
        x = (np.random.default_rng(0).normal(size=(2, 4, 64)) * 40.0).astype("float16")
        s = np.random.default_rng(1).normal(size=(2, 4, 64)).astype("float16")
        assert float((x.astype("float32") ** 2).sum(-1).max()) > float(np.finfo(np.float16).max)
        y = GeoNorm()([tf.constant(x), tf.constant(s)])
        assert keras.backend.standardize_dtype(y.dtype) == "float16"
        y = keras.ops.convert_to_numpy(y).astype("float32")
        assert np.isfinite(y).all()
        np.testing.assert_allclose(
            np.linalg.norm(y, axis=-1), np.linalg.norm(x.astype("float32"), axis=-1), rtol=2e-3, atol=0)


# ---------------------------------------------------------------------

class TestSerialization:

    def test_get_config_covers_every_constructor_argument(self):
        config = GeoNorm().get_config()
        params = {n for n in inspect.signature(GeoNorm.__init__).parameters if n not in ("self", "kwargs")}
        assert params <= set(config)

    def test_from_config_round_trip(self):
        layer = GeoNorm(schedule="linear", alpha=0.7, clamp=None, total_layers=9, epsilon=1e-5, name="geo")
        assert GeoNorm.from_config(layer.get_config()).get_config() == layer.get_config()

    def test_a_saved_model_reloads_and_reproduces_its_output(self):
        x_in, s_in = keras.Input((L, D)), keras.Input((L, D))
        model = keras.Model([x_in, s_in], GeoNorm(schedule="sqrt", name="geo")([x_in, s_in]))
        x, s = _pair()
        before = model.predict([x, s], verbose=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "geo.keras")
            model.save(path)
            loaded = keras.models.load_model(path)
        assert loaded.get_layer("geo").schedule == "sqrt"
        np.testing.assert_allclose(loaded.predict([x, s], verbose=0), before, rtol=0, atol=0)

    def test_a_dynamic_sequence_length_in_a_functional_model(self):
        x_in, s_in = keras.Input((None, D)), keras.Input((None, D))
        model = keras.Model([x_in, s_in], GeoNorm()([x_in, s_in]))
        for length in (3, 11):
            x = np.ones((2, length, D), "float32")
            assert model.predict([x, x * 0.5], verbose=0).shape == (2, length, D)

    def test_a_training_step_runs_under_jit_compile(self):
        x_in, s_in = keras.Input((L, D)), keras.Input((L, D))
        dense = keras.layers.Dense(D)
        model = keras.Model([x_in, s_in], GeoNorm()([x_in, dense(s_in)]))
        model.compile(optimizer="adam", loss="mse", jit_compile=True)
        x, s = _pair()
        history = model.fit([x, s], x, epochs=1, batch_size=B, verbose=0)
        assert np.isfinite(history.history["loss"]).all()


# ---------------------------------------------------------------------
# Compliance with research/2026_keras_custom_models_instructions_v2.md, section 16.1 and 16.3.
# ---------------------------------------------------------------------

HOMOGENEITY_RTOL = 1e-5
HOMOGENEITY_SCALES = (0.5, 3.0)


def _homogeneity_error(layer, x, s, c):
    f = _run(layer, x, s)
    fc = _run(layer, (c * x).astype("float32"), (c * s).astype("float32"))
    denominator = float(np.abs(c * f).max())
    if denominator == 0.0:
        return float("inf")          # a dead layer must not read as perfectly homogeneous
    return float(np.abs(fc - c * f).max() / denominator)


class TestInvariants:
    """Section 10.3 and 13.2.9: pin the invariant, not the shape."""

    @pytest.mark.parametrize("c", HOMOGENEITY_SCALES)
    @pytest.mark.parametrize("clamp", [math.pi / 4, None])
    def test_the_update_is_jointly_homogeneous(self, c, clamp):
        """GeoNorm(c x, c s) = c GeoNorm(x, s): the angle depends on ||v|| / ||x|| only.

        Measured 2026-11-20, CPU, float32, this pair: 0.0 at c=0.5 and c=3 (1.6e-07 at c=3 for a
        unit-scale update). A tolerance of 1e-5 is 64x above the larger floor; dropping the ``radius``
        factor of the tangent term measures 0.21 and 0.14 (RED record at the top of this file)."""
        x, s = _pair(scale_s=3.0)
        error = _homogeneity_error(GeoNorm(clamp=clamp), x, s, c)
        assert error < HOMOGENEITY_RTOL, error

    def test_the_homogeneity_probe_rejects_a_dead_layer(self):
        class Dead(GeoNorm):
            def call(self, inputs, layer_idx=0, training=None):
                return inputs[0] * 0.0

        x, s = _pair()
        assert _homogeneity_error(Dead(), x, s, 3.0) == float("inf")

    def test_the_sign_of_the_update_is_honoured(self):
        """The two sides of the great circle are mirror images: out(x, s) + out(x, -s) = 2 cos(theta) x."""
        x, s = _pair(scale_s=0.5)
        layer = GeoNorm(clamp=None)
        plus, minus = _run(layer, x, s), _run(layer, x, -s)
        radius_sq = (x.astype("float64") ** 2).sum(-1, keepdims=True)
        v = s - (x * s).sum(-1, keepdims=True) / radius_sq * x
        theta = np.linalg.norm(v, axis=-1, keepdims=True) / np.sqrt(radius_sq)
        np.testing.assert_allclose(plus + minus, 2.0 * np.cos(theta) * x, rtol=0, atol=2e-6)
        assert np.abs(plus - minus).max() > 1e-2                   # the twin: the two sides differ

    def test_a_perpendicular_step_moves_where_a_parallel_one_does_not(self):
        """The twin of test_a_step_parallel_to_the_state_does_not_move_it."""
        x, s = _pair()
        moved = _run(GeoNorm(), x, s)
        assert np.abs(moved - x).max() > 1e-2
        assert np.abs(_run(GeoNorm(), x, 3.7 * x) - x).max() < 2e-5

    def test_the_closed_form_gradient_matches_central_differences(self):
        """float64 directional derivative against autodiff. Measured 2026-11-20, CPU: relative
        disagreement 1.4e-11 at h=1e-6; the bound 1e-6 sits 5 orders above that and 5 below the 8.2e-02
        of a gradient that ignored the tangent projection (RED record)."""
        rng = np.random.default_rng(3)
        x = tf.constant(rng.normal(size=(2, 3, 8)))
        s = tf.constant(rng.normal(size=(2, 3, 8)))
        direction_x = tf.constant(rng.normal(size=(2, 3, 8)))
        direction_s = tf.constant(rng.normal(size=(2, 3, 8)))
        weights = tf.constant(rng.normal(size=(2, 3, 8)))
        layer = GeoNorm(dtype="float64", clamp=None)

        def scalar(a, b):
            return tf.reduce_sum(weights * layer([a, b], layer_idx=1))

        with tf.GradientTape() as tape:
            tape.watch([x, s])
            value = scalar(x, s)
        gx, gs = tape.gradient(value, [x, s])
        analytic = float(tf.reduce_sum(gx * direction_x) + tf.reduce_sum(gs * direction_s))
        h = 1e-6
        numeric = float(scalar(x + h * direction_x, s + h * direction_s)
                        - scalar(x - h * direction_x, s - h * direction_s)) / (2 * h)
        assert abs(analytic - numeric) / max(1.0, abs(numeric)) < 1e-6


class TestStaticContractInCall:
    """Section 3.5: re-asserted in call(), because build() sees only the first shapes."""

    def test_a_built_layer_refuses_a_mismatched_pair(self):
        layer = GeoNorm()
        layer(list(_pair()))
        x, s = _pair()
        with pytest.raises(ValueError, match="same shape"):
            layer([x, s[:, :, :-1]])
        with pytest.raises(ValueError, match="same shape"):
            layer([x, s[:, 0]])


class TestKnobs:
    """Section 12.5: every knob varied with a measured difference, and a control that does not move.

    The layer owns no weights, so the knob-sensitivity oracle's weight signature is empty by design;
    the pins are direct output differences at configurations where the knob is observable."""

    @staticmethod
    def _delta(a, b, x, s, **call):
        return float(np.abs(_run(a, x, s, **call) - _run(b, x, s, **call)).max())

    def test_alpha(self):
        x, s = _pair(scale_s=0.3)
        assert self._delta(GeoNorm(alpha=1.0), GeoNorm(alpha=0.5), x, s) > 1e-2
        assert self._delta(GeoNorm(alpha=1.0), GeoNorm(alpha=1.0), x, s) == 0.0

    def test_clamp(self):
        x, s = _pair(scale_s=40.0)
        assert self._delta(GeoNorm(clamp=math.pi / 4), GeoNorm(clamp=math.pi / 8), x, s) > 1e-2
        assert self._delta(GeoNorm(clamp=math.pi / 4), GeoNorm(clamp=None), x, s) > 1e-2
        small_x, small_s = _pair(scale_s=0.01)           # the control: below the clamp, it is inert
        assert self._delta(GeoNorm(clamp=math.pi / 8), GeoNorm(clamp=None), small_x, small_s) == 0.0

    def test_schedule(self):
        x, s = _pair(scale_s=0.3)
        harmonic, sqrt = GeoNorm(schedule="harmonic"), GeoNorm(schedule="sqrt")
        linear = GeoNorm(schedule="linear", total_layers=8)
        assert self._delta(harmonic, sqrt, x, s, layer_idx=3) > 1e-3
        assert self._delta(sqrt, linear, x, s, layer_idx=3) > 1e-3
        assert self._delta(harmonic, sqrt, x, s, layer_idx=0) < 1e-6          # all three start at 1

    def test_total_layers(self):
        x, s = _pair(scale_s=0.3)
        a, b = GeoNorm(schedule="linear", total_layers=4), GeoNorm(schedule="linear", total_layers=40)
        assert self._delta(a, b, x, s, layer_idx=2) > 1e-3

    def test_epsilon_acts_on_a_vanishing_radius_and_is_inert_elsewhere(self):
        tiny = (np.random.default_rng(0).normal(size=(2, 3, 8)) * 1e-5).astype("float32")
        s = np.random.default_rng(1).normal(size=(2, 3, 8)).astype("float32")
        assert self._delta(GeoNorm(epsilon=1e-6), GeoNorm(epsilon=1e-3), tiny, s) > 1e-6
        x, s = _pair()
        assert self._delta(GeoNorm(epsilon=1e-6), GeoNorm(epsilon=1e-3), x, s) == 0.0

    def test_the_tangent_floor_differs_from_the_paper_only_below_float32_resolution(self):
        """The paper floors ||v|| at 1e-8 and ||x|| at 1e-6; this layer floors both at epsilon. Measured
        2026-11-20, CPU, float32, ||x||=4, ||v||=1e-7 and 1e-5: max|out(1e-6) - out(1e-8)| = 0.0 at
        both, because the displacement (~1e-8 relative) is below half an ulp of x (6e-8)."""
        x = np.ones((1, 1, 16), "float32")
        for size in (1e-7, 1e-5):
            v = np.zeros_like(x)
            v[0, 0, 0] = size
            assert self._delta(GeoNorm(epsilon=1e-6), GeoNorm(epsilon=1e-8), x, v) == 0.0


class TestDegenerateAndGraphModes:
    """Section 10.2 and 13.2.7."""

    @pytest.mark.parametrize("length", [0, 1])
    def test_static_degenerate_lengths_are_finite(self, length):
        x = np.ones((2, length, D), "float32")
        y = _run(GeoNorm(), x, x * 0.5)
        assert y.shape == (2, length, D) and np.isfinite(y).all()

    @pytest.mark.parametrize("length", [0, 1, L])
    def test_a_none_dimension_trace_is_finite_and_equals_eager(self, length):
        layer = GeoNorm()

        @tf.function(input_signature=[tf.TensorSpec([None, None, D], tf.float32)] * 2)
        def traced(a, b):
            return layer([a, b], layer_idx=2)

        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, length, D)).astype("float32")
        s = rng.normal(size=(2, length, D)).astype("float32")
        out = traced(tf.constant(x), tf.constant(s)).numpy()
        assert np.isfinite(out).all()
        np.testing.assert_array_equal(out, keras.ops.convert_to_numpy(layer([x, s], layer_idx=2)))

    def test_xla_matches_eager(self):
        """Measured 2026-11-20, CPU, float32, output absmax 3.7: max|diff| 2.4e-07. The bound 1e-5 is 40x
        above that and ~200x below the 2e-3 a one percent change of alpha moves the output."""
        layer = GeoNorm()
        x, s = _pair()
        eager = keras.ops.convert_to_numpy(layer([x, s], layer_idx=1))

        @tf.function(jit_compile=True)
        def compiled(a, b):
            return layer([a, b], layer_idx=1)

        np.testing.assert_allclose(compiled(tf.constant(x), tf.constant(s)).numpy(), eager, rtol=0, atol=1e-5)


class TestPrecisionArms2:
    """Section 13.2.6: a control on the same input, and a realised dtype."""

    def test_float64_agrees_with_float32_to_rounding(self, float64_policy):
        """Measured 2026-11-20, CPU: float32 against float64 differs by 1.9e-07 at output absmax 3.7."""
        x, s = _pair(scale_s=3.0)
        control = _run(GeoNorm(), x, s, layer_idx=2)
        x64 = keras.ops.convert_to_tensor(x.astype("float64"))
        assert keras.backend.standardize_dtype(x64.dtype) == "float64"
        y = GeoNorm()([x64, keras.ops.convert_to_tensor(s.astype("float64"))], layer_idx=2)
        assert keras.backend.standardize_dtype(y.dtype) == "float64"
        np.testing.assert_allclose(keras.ops.convert_to_numpy(y), control, rtol=0, atol=5e-6)

    def test_half_precision_norm_is_preserved_to_the_float16_rounding(self, mixed_float16_policy):
        """Measured 2026-11-20, CPU, float16 in and out: max relative norm error 2.7e-04 (float16 unit
        roundoff 4.9e-04). Bound 2e-3 is 4 roundoffs; a layer that normalized in float16 and lost
        the tail would sit orders above."""
        x, s = _pair(scale_s=3.0)
        y = GeoNorm()([tf.constant(x, tf.float16), tf.constant(s, tf.float16)])
        assert keras.backend.standardize_dtype(y.dtype) == "float16"
        got = np.linalg.norm(keras.ops.convert_to_numpy(y).astype("float64"), axis=-1)
        want = np.linalg.norm(x.astype("float16").astype("float64"), axis=-1)
        assert np.abs(got / want - 1.0).max() < 2e-3


# ---------------------------------------------------------------------


class TestThePostDecayClamp:
    """Appendix D clamps a SECOND time after the step decay, in its linear and
    sqrt branches only; its harmonic branch computes that clamp and discards it.

    The post-decay clamp cannot bind while ``alpha <= 1``: ``decay <= 1`` for all
    three schedules and the pre-decay clamp already caps the ratio, so
    ``theta_pre <= clamp``. That is why every pre-existing test in this file,
    all of which use ``alpha <= 2`` on harmonic or ``alpha = 1`` on linear/sqrt,
    still matches the single-clamp oracle in ``_oracle``.
    """

    @pytest.mark.parametrize("schedule,total", [("linear", 8), ("sqrt", None)])
    def test_it_caps_the_angle_when_alpha_exceeds_one(self, schedule, total):
        x, s = _pair(scale_s=1e4)
        layer = GeoNorm(schedule=schedule, total_layers=total, alpha=4.0)
        angle = _angle(x, _run(layer, x, s, layer_idx=0))
        np.testing.assert_allclose(angle, math.pi / 4, rtol=1e-4)

    def test_harmonic_is_not_clamped_a_second_time(self):
        """alpha=4, k=0, harmonic: theta = 4 * 1 * pi/4 = pi, so the state flips."""
        x, s = _pair(scale_s=1e4)
        layer = GeoNorm(schedule="harmonic", alpha=4.0)
        angle = _angle(x, _run(layer, x, s, layer_idx=0))
        np.testing.assert_allclose(angle, math.pi, rtol=1e-4)

    def test_clamp_none_disables_both_clamps(self):
        x, s = _pair(scale_s=1e4)
        layer = GeoNorm(schedule="linear", total_layers=8, alpha=4.0, clamp=None)
        angle = _angle(x, _run(layer, x, s, layer_idx=0))
        assert angle.mean() > math.pi / 4 + 0.1


class TestReorthogonalization:

    @pytest.mark.parametrize("flag,bound", [(False, 1e-3), (True, 1e-6)])
    def test_the_norm_invariant_holds_for_a_near_radial_update(self, flag, bound):
        """One Gram-Schmidt pass leaves a radial residue when s is nearly parallel
        to x. Measured at c=1000: 1.9e-04 relative with one pass, about 3e-08 with
        two. The bounds are set from that measurement, not from the dtype."""
        x, _ = _pair()
        noise = np.random.default_rng(1).normal(size=x.shape).astype("float32")
        s = 1000.0 * x + noise
        y = _run(GeoNorm(reorthogonalize=flag), x, s)
        want = np.linalg.norm(x.astype("float64"), axis=-1)
        got = np.linalg.norm(y, axis=-1)
        assert np.max(np.abs(got / want - 1.0)) < bound

    def test_it_is_off_by_default(self):
        assert GeoNorm().reorthogonalize is False
        assert GeoNorm().get_config()["reorthogonalize"] is False


class TestStepStats:

    def test_it_reports_the_angle_ratio_and_saturation(self):
        x, s = _pair(scale_s=1e4)
        stats = GeoNorm().step_stats([x, s], layer_idx=0)
        assert set(stats) == {"theta", "ratio", "saturated"}
        theta = np.asarray(keras.ops.convert_to_numpy(stats["theta"]))
        saturated = np.asarray(keras.ops.convert_to_numpy(stats["saturated"]))
        np.testing.assert_allclose(theta, math.pi / 4, rtol=1e-4)
        assert saturated.all(), "at scale 1e4 every token must saturate the clamp"

    def test_it_is_not_serialized(self):
        assert "step_stats" not in GeoNorm().get_config()


class TestTheStepSizeWarning:

    def test_alpha_times_clamp_above_half_pi_warns(self, caplog):
        with caplog.at_level("WARNING", logger="dl"):
            GeoNorm(alpha=4.0)
        assert any("exceeds pi/2" in record.getMessage() for record in caplog.records)

    def test_the_default_does_not_warn(self, caplog):
        with caplog.at_level("WARNING", logger="dl"):
            GeoNorm()
        assert not any("exceeds pi/2" in record.getMessage() for record in caplog.records)


class TestNumpyArguments:
    """B3 and the NumPy/bool constructor arguments.

    Keras turns a NumPy call argument into a tensor before ``call()`` sees it, so
    before the ``__call__`` override ``layer_idx=np.int64(-1)`` skipped the range
    check and returned NaN, and ``np.float32(2.5)`` was accepted. See DECISION
    plan-2026-12-11T080448-328a5896/D-008 in ``geo_norm.py``.
    """

    @pytest.mark.parametrize(
        "k", [np.int64(-1), np.int32(-1), np.array(-1)], ids=["int64", "int32", "0d-array"]
    )
    def test_a_negative_numpy_index_is_refused(self, k):
        x, s = _pair()
        with pytest.raises(ValueError, match="layer_idx"):
            GeoNorm()([x, s], layer_idx=k)

    def test_a_numpy_index_at_total_layers_is_refused_under_linear(self):
        x, s = _pair()
        with pytest.raises(ValueError, match="layer_idx"):
            GeoNorm(schedule="linear", total_layers=4)([x, s], layer_idx=np.int64(4))

    def test_a_positional_numpy_index_is_checked_too(self):
        x, s = _pair()
        with pytest.raises(ValueError, match="layer_idx"):
            GeoNorm()([x, s], np.int64(-1))

    @pytest.mark.parametrize(
        "k", [np.float32(2.5), np.float64(2.0), np.bool_(True), np.array(2.0), np.array(True)],
        ids=["float32", "float64", "bool_", "0d-float", "0d-bool"],
    )
    def test_a_numpy_float_or_bool_index_is_refused(self, k):
        x, s = _pair()
        with pytest.raises(TypeError, match="layer_idx"):
            GeoNorm()([x, s], layer_idx=k)

    @pytest.mark.parametrize(
        "k", [np.int64(2), np.int32(2), np.array(2)], ids=["int64", "int32", "0d-array"]
    )
    def test_a_numpy_index_matches_the_python_int(self, k):
        x, s = _pair()
        layer = GeoNorm(schedule="sqrt")
        expected = np.asarray(layer([x, s], layer_idx=2))
        np.testing.assert_array_equal(np.asarray(layer([x, s], layer_idx=k)), expected)

    def test_a_positional_numpy_index_matches_the_keyword_int(self):
        x, s = _pair()
        layer = GeoNorm(schedule="sqrt")
        np.testing.assert_array_equal(
            np.asarray(layer([x, s], np.int64(2))), np.asarray(layer([x, s], layer_idx=2))
        )

    def test_the_functional_path_checks_and_round_trips_a_numpy_index(self, tmp_path):
        """Symbolic construction does not run ``call()``; the first real call checks.

        The same holds for a Python int, so the NumPy index now behaves like one.
        """
        x_in, s_in = keras.Input((L, D)), keras.Input((L, D))
        x, s = _pair()
        bad = keras.Model([x_in, s_in], GeoNorm()([x_in, s_in], layer_idx=np.int64(-1)))
        with pytest.raises(ValueError, match="layer_idx"):
            bad([x, s])
        model = keras.Model(
            [x_in, s_in], GeoNorm(schedule="sqrt", name="geo")([x_in, s_in], layer_idx=np.int64(2))
        )
        expected = np.asarray(GeoNorm(schedule="sqrt")([x, s], layer_idx=2))
        before = model.predict([x, s], verbose=0)
        np.testing.assert_array_equal(before, expected)
        path = os.path.join(str(tmp_path), "geo_numpy_idx.keras")
        model.save(path)
        reloaded = keras.models.load_model(path)
        np.testing.assert_array_equal(reloaded.predict([x, s], verbose=0), before)

    @pytest.mark.parametrize("arg", ["alpha", "epsilon", "clamp"])
    @pytest.mark.parametrize("flag", [np.bool_(True)], ids=["bool_"])
    def test_a_bool_hyperparameter_is_refused(self, arg, flag):
        with pytest.raises(TypeError, match=arg):
            GeoNorm(**{arg: flag})


# ---------------------------------------------------------------------
# Owner item #13: a constructor ``layer_idx``, serialized; the call argument overrides it.
# ---------------------------------------------------------------------

_NO_INDEX = "no layer_idx"


def _index_warnings(caplog):
    return [r for r in caplog.records if _NO_INDEX in r.getMessage()]


class TestConstructorLayerIdx:

    def test_a_constructor_index_equals_the_call_index_bit_for_bit(self):
        x, s = _pair()
        np.testing.assert_array_equal(
            _run(GeoNorm(layer_idx=3), x, s), _run(GeoNorm(), x, s, layer_idx=3))

    def test_the_call_index_overrides_the_constructor(self):
        x, s = _pair()
        layer = GeoNorm(layer_idx=3)
        np.testing.assert_array_equal(
            _run(layer, x, s, layer_idx=0), _run(GeoNorm(), x, s, layer_idx=0))
        assert np.abs(_run(layer, x, s, layer_idx=0) - _run(layer, x, s)).max() > 1e-3

    def test_neither_set_warns_once_and_steps_at_zero(self, caplog):
        x, s = _pair()
        layer = GeoNorm()
        with caplog.at_level("WARNING", logger="dl"):
            first = _run(layer, x, s)
            _run(layer, x, s)
        assert len(_index_warnings(caplog)) == 1
        np.testing.assert_array_equal(first, _run(GeoNorm(), x, s, layer_idx=0))

    def test_an_index_given_either_way_does_not_warn(self, caplog):
        x, s = _pair()
        with caplog.at_level("WARNING", logger="dl"):
            _run(GeoNorm(layer_idx=2), x, s)
            _run(GeoNorm(), x, s, layer_idx=2)
        assert _index_warnings(caplog) == []

    def test_the_warning_is_not_emitted_from_call(self, caplog):
        """Completion fix 9.1: `call()` is a traced forward closure and must not log
        (test_package_api_contract.py::TestCallClosureIsPure). The warning lives in `__call__`."""
        x, s = _pair()
        layer = GeoNorm()
        with caplog.at_level("WARNING", logger="dl"):
            layer.build([x.shape, s.shape])
            layer.call([x, s])
            layer._resolve_layer_idx(None)
        assert _index_warnings(caplog) == []
        assert layer._resolve_layer_idx(None) == 0

    def test_a_positional_or_keyword_none_index_still_warns_once(self, caplog):
        x, s = _pair()
        layer = GeoNorm()
        with caplog.at_level("WARNING", logger="dl"):
            _run(layer, x, s, layer_idx=None)
            layer([x, s], None)
        assert len(_index_warnings(caplog)) == 1

    def test_an_index_given_positionally_or_as_a_tensor_does_not_warn(self, caplog):
        x, s = _pair()
        with caplog.at_level("WARNING", logger="dl"):
            GeoNorm()([x, s], 2)
            GeoNorm()([x, s], layer_idx=np.int64(2))
            GeoNorm()([x, s], layer_idx=keras.ops.convert_to_tensor(2))
        assert _index_warnings(caplog) == []

    def test_step_stats_without_an_index_warns_once(self, caplog):
        x, s = _pair()
        layer = GeoNorm()
        with caplog.at_level("WARNING", logger="dl"):
            layer.step_stats([x, s])
            layer.step_stats([x, s])
        assert len(_index_warnings(caplog)) == 1

    def test_the_warning_survives_a_functional_model_a_tf_function_and_a_round_trip(
        self, caplog, tmp_path
    ):
        x, s = _pair()
        x_in, s_in = keras.Input((L, D)), keras.Input((L, D))
        layer = GeoNorm(name="geo_nowarn_probe")
        with caplog.at_level("WARNING", logger="dl"):
            # A symbolic call goes through `compute_output_shape`, never `call`, and
            # `__call__` is where the warning is emitted: one record, at construction.
            model = keras.Model([x_in, s_in], layer([x_in, s_in]))
            assert len(_index_warnings(caplog)) == 1
            expected = model.predict([x, s], verbose=0)
            traced = tf.function(lambda a, b: layer([a, b]))
            np.testing.assert_array_equal(traced(x, s).numpy(), expected)
            assert len(_index_warnings(caplog)) == 1
        np.testing.assert_array_equal(
            expected, _run(GeoNorm(), x, s, layer_idx=0).astype("float32"))
        path = os.path.join(str(tmp_path), "geo_nowarn.keras")
        model.save(path)
        np.testing.assert_array_equal(
            keras.models.load_model(path).predict([x, s], verbose=0), expected)

    def test_it_is_serialized(self, tmp_path):
        layer = GeoNorm(layer_idx=np.int64(4), name="geo")
        config = layer.get_config()
        assert type(config["layer_idx"]) is int and config["layer_idx"] == 4
        assert GeoNorm.from_config(json.loads(json.dumps(config))).layer_idx == 4
        x_in, s_in = keras.Input((L, D)), keras.Input((L, D))
        model = keras.Model([x_in, s_in], layer([x_in, s_in]))
        path = os.path.join(str(tmp_path), "geo_ctor_idx.keras")
        model.save(path)
        x, s = _pair()
        np.testing.assert_array_equal(
            keras.models.load_model(path).predict([x, s], verbose=0),
            _run(GeoNorm(), x, s, layer_idx=4))

    def test_a_config_without_the_key_loads_as_none(self):
        config = GeoNorm().get_config()
        config.pop("layer_idx")
        assert GeoNorm.from_config(config).layer_idx is None

    @pytest.mark.parametrize("bad,error", [(-1, ValueError), (True, TypeError), (2.5, TypeError)])
    def test_a_bad_constructor_index_is_refused(self, bad, error):
        with pytest.raises(error, match="^layer_idx must be "):
            GeoNorm(layer_idx=bad)

    def test_linear_refuses_a_constructor_index_at_total_layers(self):
        with pytest.raises(ValueError, match="^layer_idx must be "):
            GeoNorm(schedule="linear", total_layers=4, layer_idx=4)
        assert GeoNorm(schedule="linear", total_layers=4, layer_idx=3).layer_idx == 3

    def test_step_stats_reads_the_constructor_index(self):
        x, s = _pair()
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(GeoNorm(layer_idx=3).step_stats([x, s])["theta"]),
            keras.ops.convert_to_numpy(GeoNorm().step_stats([x, s], layer_idx=3)["theta"]))


# ---------------------------------------------------------------------
# Owner item #15: a token at or below the epsilon floor passes through unchanged.
# Measured at the parent, d=768: a zero token came out with norm 7.07e-07, a
# 2.8e-07 token with 7.34e-07, and the gradient wrt s at a zero token was 7.8e-08.
# ---------------------------------------------------------------------

class TestAVanishingTokenPassesThrough:

    @staticmethod
    def _tokens(dtype="float32"):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(2, 4, 768))
        x[0, 0] = 0.0
        tiny = rng.normal(size=768)
        x[0, 1] = tiny / np.linalg.norm(tiny) * 2.8e-7
        s = rng.normal(size=(2, 4, 768))
        return x.astype(dtype), s.astype(dtype)

    def test_a_zero_token_stays_zero_and_a_tiny_one_keeps_its_value(self):
        x, s = self._tokens()
        y = _run(GeoNorm(), x, s, layer_idx=0)
        assert np.all(y[0, 0] == 0.0), np.linalg.norm(y[0, 0])
        np.testing.assert_array_equal(y[0, 1], x[0, 1])

    def test_live_tokens_are_untouched_by_a_vanishing_neighbour(self):
        """Same shape on both sides: a sliced input reduces in a different order (4.8e-07 apart)."""
        x, s = self._tokens()
        live = x.copy()
        live[0, :2] = np.random.default_rng(9).normal(size=(2, 768))
        y = _run(GeoNorm(), x, s, layer_idx=0)
        reference = _run(GeoNorm(), live, s, layer_idx=0)
        np.testing.assert_array_equal(y[0, 2:], reference[0, 2:])
        np.testing.assert_array_equal(y[1], reference[1])
        assert np.abs(y[:, 2:] - x[:, 2:]).max() > 1e-2           # the live tokens did move

    def test_the_gradient_passes_x_straight_through_and_ignores_s(self):
        x, s = (tf.constant(a) for a in self._tokens())
        weights = tf.constant(np.random.default_rng(8).normal(size=x.shape).astype("float32"))
        with tf.GradientTape() as tape:
            tape.watch([x, s])
            loss = tf.reduce_sum(weights * GeoNorm()([x, s], layer_idx=1))
        gx, gs = (g.numpy() for g in tape.gradient(loss, [x, s]))
        assert np.isfinite(gx).all() and np.isfinite(gs).all()
        np.testing.assert_array_equal(gx[0, :2], weights.numpy()[0, :2])
        assert np.all(gs[0, :2] == 0.0)
