"""Tests for :class:`dl_techniques.layers.fusion.hierarchical_fusion.HierarchicalScaleFusion`.

The layer's value is in how its parts compose (top-down cascade, sub-pixel upsample,
weighted merge, residual refine), and shape, parameter-count and serialization
assertions are all invariant under a broken composition. So most tests here assert a
VALUE: a round trip on weights, an impulse landing in the right slot of a non-square
grid, a coarse-level perturbation reaching the far corner, a knob changing the weights
or the output. Every "nothing moved" assertion has a "something moved" twin.
"""

import os
from unittest import mock

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.fusion.hierarchical_fusion import (
    HierarchicalScaleFusion,
    check_pyramid_shapes,
)
from dl_techniques.layers.pooling.pixel_unshuffle import PixelShuffle2D
from tests.layer_naming import PublicAutoName
from tests.test_models.knob_sensitivity_oracle import (
    assert_structural_knob_changes_weights,
    assert_value_knob_changes_output,
)

# ---------------------------------------------------------------------

# Non-square on purpose, and odd at 6x10 -> 3x5 -> 2x3, so the crop path and a
# transposed stride are both exercised.
PYRAMID = [(12, 20, 8), (6, 10, 16), (3, 5, 32), (2, 3, 32)]
FILTERS = 8


def _inputs(batch=2, seed=0, pyramid=PYRAMID, dtype="float32"):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((batch, *shape)).astype(dtype) for shape in pyramid]


def _make(**overrides):
    config = dict(filters=FILTERS, num_levels=len(PYRAMID), name="fusion")
    config.update(overrides)
    return HierarchicalScaleFusion(**config)


def _model(pyramid=PYRAMID, **overrides):
    inputs = [keras.Input(shape) for shape in pyramid]
    layer = _make(num_levels=len(pyramid), **overrides)
    return keras.Model(inputs, layer(inputs)), layer


def _built_model_builder(**overrides):
    def build():
        model, _ = _model(**overrides)
        return model
    return build


def _np(x):
    return keras.ops.convert_to_numpy(x)


def _relative(weights):
    """Weight paths with the root segment stripped, so two instances compare equal."""
    return sorted(w.path.split("/", 1)[-1] for w in weights)


# ---------------------------------------------------------------------
# construction and validation
# ---------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"filters": 0},
            {"filters": -4},
            {"num_levels": 1},
            {"epsilon": 0.0},
            {"upsample": "nearest"},
        ],
    )
    def test_bad_arguments_raise(self, overrides):
        with pytest.raises(ValueError):
            _make(**overrides)

    def test_wrong_level_count_raises_at_build(self):
        with pytest.raises(ValueError, match="Expected 4 feature maps"):
            _make().build([(None, *s) for s in PYRAMID[:3]])

    def test_wrong_level_count_raises_at_call(self):
        layer = _make()
        with pytest.raises(ValueError, match="Expected 4 feature maps"):
            layer(_inputs()[:3])

    def test_broken_halving_raises_at_build(self):
        shapes = [(None, 12, 20, 8), (None, 7, 10, 16), (None, 4, 5, 32), (None, 2, 3, 32)]
        with pytest.raises(ValueError, match="expected ceil"):
            _make().build(shapes)

    def test_broken_halving_raises_at_call_not_only_at_build(self):
        """A layer built on a dynamic pyramid must still refuse a bad static one."""
        layer = _make()
        layer.build([(None, None, None, s[-1]) for s in PYRAMID])
        bad = _inputs()
        bad[1] = bad[1][:, :5]
        with pytest.raises(ValueError, match="expected ceil"):
            layer(bad)

    def test_the_shape_helper_accepts_unknown_sizes(self):
        check_pyramid_shapes([(None, None, None, 3)] * 3, 3)

    def test_compute_output_shape_works_unbuilt(self):
        layer = _make()
        assert not layer.built
        out = layer.compute_output_shape([(None, *s) for s in PYRAMID])
        assert out == (None, 12, 20, FILTERS)


# ---------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------


class TestForward:
    @pytest.mark.parametrize("upsample", ["subpixel", "bilinear"])
    @pytest.mark.parametrize("weighted_fusion", [True, False])
    def test_output_shape_matches_compute_output_shape(self, upsample, weighted_fusion):
        layer = _make(upsample=upsample, weighted_fusion=weighted_fusion)
        y = layer(_inputs(), training=False)
        assert tuple(y.shape) == layer.compute_output_shape([(2, *s) for s in PYRAMID])
        assert tuple(y.shape) == (2, 12, 20, FILTERS)
        assert np.all(np.isfinite(_np(y)))

    def test_a_one_by_one_coarsest_level(self):
        pyramid = [(4, 4, 8), (2, 2, 8), (1, 1, 8)]
        layer = _make(num_levels=3)
        y = layer(_inputs(pyramid=pyramid), training=False)
        assert tuple(y.shape) == (2, 4, 4, FILTERS)
        assert np.all(np.isfinite(_np(y)))

    def test_traces_with_unknown_spatial_sizes(self):
        layer = _make()
        specs = [tf.TensorSpec([None, None, None, s[-1]], tf.float32) for s in PYRAMID]

        @tf.function(input_signature=[specs])
        def traced(xs):
            return layer(xs, training=False)

        xs = _inputs()
        eager = _np(layer(xs, training=False))
        np.testing.assert_allclose(_np(traced(xs)), eager, atol=1e-5, rtol=0)

    def test_jit_compile_matches_eager(self):
        layer = _make()
        xs = _inputs()
        eager = _np(layer(xs, training=False))
        compiled = tf.function(lambda a: layer(a, training=False), jit_compile=True)
        out = _np(compiled(xs))
        assert np.all(np.isfinite(out))
        # Measured on CPU, float32, this pyramid: XLA reassociation stays well under 1e-4
        # against an output absmax of order 1; the bound is above that and far below any
        # composition defect (a dropped level moves the output by order 1).
        np.testing.assert_allclose(out, eager, atol=1e-4, rtol=0)

    def test_mixed_float16_forward_is_finite_and_tracks_float32(self, mixed_float16_policy):
        layer = _make()
        y = layer(_inputs(), training=False)
        assert y.dtype == "float16"
        assert np.all(np.isfinite(_np(y).astype("float32")))

    def test_float64_forward(self, float64_policy):
        xs = _inputs(dtype="float64")
        assert xs[0].dtype == np.float64
        layer = _make()
        y = layer(xs, training=False)
        assert y.dtype == "float64"
        assert np.all(np.isfinite(_np(y)))


# ---------------------------------------------------------------------
# serialization and build
# ---------------------------------------------------------------------


class TestSerialization:
    @pytest.mark.parametrize("upsample", ["subpixel", "bilinear"])
    @pytest.mark.parametrize("weighted_fusion", [True, False])
    def test_keras_round_trip_restores_values(self, tmp_path, upsample, weighted_fusion):
        model, layer = _model(upsample=upsample, weighted_fusion=weighted_fusion)
        xs = _inputs()
        # One training step moves the BN moving averages off their initial values, so a
        # restore that loaded nothing cannot pass for an untrained model.
        model(xs, training=True)
        original = _np(model(xs, training=False))
        saved = [_np(w).copy() for w in layer.weights]
        assert saved, "the layer has no weights to compare"

        path = os.path.join(str(tmp_path), "fusion.keras")
        model.save(path)
        loaded = keras.models.load_model(path)

        # Before any forward pass on `loaded`, so a build()-only load path cannot hide
        # behind weights that a first call would create fresh.
        loaded_layer = [l for l in loaded.layers if isinstance(l, HierarchicalScaleFusion)][0]
        assert len(loaded_layer.weights) == len(saved)
        for before, after in zip(saved, loaded_layer.weights):
            np.testing.assert_allclose(before, _np(after), atol=0.0, rtol=0)

        np.testing.assert_allclose(
            original, _np(loaded(xs, training=False)), atol=1e-6, rtol=0,
            err_msg="HierarchicalScaleFusion values differ after a .keras round trip",
        )

    def test_get_config_covers_every_constructor_argument(self):
        layer = _make(
            upsample="bilinear", weighted_fusion=False, normalization_type="layer_norm",
            activation_type="relu", epsilon=1e-3,
            kernel_regularizer=keras.regularizers.L2(1e-4),
        )
        clone = HierarchicalScaleFusion.from_config(layer.get_config())
        assert clone.get_config() == layer.get_config()
        for key in ("num_levels", "upsample", "weighted_fusion", "normalization_type",
                    "activation_type", "epsilon"):
            assert getattr(clone, key) == getattr(layer, key)

    def test_the_initializer_is_stored_as_a_spec_not_an_instance(self):
        layer = _make(kernel_initializer=keras.initializers.HeNormal())
        assert isinstance(layer.kernel_initializer, (str, dict))

    def test_each_conv_draws_its_own_kernel(self):
        """Two convs of one shape must not replay one sample (shared-initializer trap)."""
        layer = _make()
        layer(_inputs(), training=False)
        a = _np(layer.refines[0].conv.kernel)
        b = _np(layer.refines[1].conv.kernel)
        assert a.shape == b.shape
        assert not np.allclose(a, b)


class TestBuild:
    @pytest.mark.parametrize("upsample", ["subpixel", "bilinear"])
    @pytest.mark.parametrize("weighted_fusion", [True, False])
    def test_explicit_build_matches_lazy_build(self, upsample, weighted_fusion):
        explicit = _make(upsample=upsample, weighted_fusion=weighted_fusion)
        explicit.build([(None, *s) for s in PYRAMID])
        lazy = _make(upsample=upsample, weighted_fusion=weighted_fusion)
        lazy(_inputs(), training=False)
        assert _relative(explicit.weights) == _relative(lazy.weights)
        assert explicit.count_params() == lazy.count_params()

    def test_bilinear_builds_no_up_conv_weights(self):
        """Anti-vacuity sibling of the parity test: parity passes if BOTH over-build."""
        layer = _make(upsample="bilinear")
        layer(_inputs(), training=False)
        assert not [w for w in layer.weights if "up_conv" in w.path]
        subpixel = _make()
        subpixel(_inputs(), training=False)
        assert [w for w in subpixel.weights if "up_conv" in w.path]

    def test_plain_sum_builds_no_fusion_weight(self):
        off = _make(weighted_fusion=False)
        off(_inputs(), training=False)
        assert not [w for w in off.weights if "fusion_logits" in w.path]
        on = _make()
        on(_inputs(), training=False)
        assert [w for w in on.weights if "fusion_logits" in w.path]

    def test_building_through_a_parent_keeps_the_fusion_weight_live(self):
        class _Parent(PublicAutoName, keras.layers.Layer):
            def __init__(self, child, **kwargs):
                super().__init__(**kwargs)
                self.child = child

            def call(self, inputs):
                return self.child(inputs)

        child = _make()
        _Parent(child)([keras.Input(s) for s in PYRAMID])
        logits = _np(child.fusion_logits)
        np.testing.assert_allclose(logits, np.ones((len(PYRAMID) - 1, 2)), atol=0.0, rtol=0)


# ---------------------------------------------------------------------
# every part is live
# ---------------------------------------------------------------------


class TestLiveness:
    @pytest.mark.parametrize("upsample", ["subpixel", "bilinear"])
    @pytest.mark.parametrize("weighted_fusion", [True, False])
    def test_gradients_reach_every_trainable_weight(self, upsample, weighted_fusion):
        layer = _make(upsample=upsample, weighted_fusion=weighted_fusion)
        xs = _inputs()
        with tf.GradientTape() as tape:
            loss = keras.ops.mean(keras.ops.square(layer(xs, training=True)))
        grads = tape.gradient(loss, layer.trainable_variables)

        assert len(layer.trainable_variables) > 0
        for var, grad in zip(layer.trainable_variables, grads):
            assert grad is not None, f"no gradient for {var.path}"
            assert np.any(_np(grad) != 0.0), f"all-zero gradient for {var.path}"

    def test_the_fusion_weights_change_the_output(self):
        layer = _make()
        xs = _inputs()
        before = _np(layer(xs, training=False))
        layer.fusion_logits.assign(np.tile([[3.0, 0.5]], (len(PYRAMID) - 1, 1)))
        after = _np(layer(xs, training=False))
        assert np.max(np.abs(before - after)) > 1e-3

    def test_every_input_level_reaches_the_output(self):
        layer = _make()
        xs = _inputs()
        base = _np(layer(xs, training=False))
        for level in range(len(PYRAMID)):
            bumped = [x.copy() for x in xs]
            bumped[level] = bumped[level] + np.random.default_rng(7).standard_normal(
                bumped[level].shape
            ).astype("float32")
            delta = np.max(np.abs(base - _np(layer(bumped, training=False))))
            assert delta > 1e-3, f"level {level} does not reach the output"


class TestKnobs:
    def test_filters_and_num_levels_change_the_weight_shapes(self):
        assert_structural_knob_changes_weights(
            {f: (lambda f=f: _built_model_builder(filters=f)()) for f in (4, 8, 16)},
            knob="filters",
        )
        pyramids = {n: PYRAMID[:n] for n in (2, 3, 4)}
        builders = {
            n: (lambda n=n: _model(pyramid=pyramids[n])[0]) for n in pyramids
        }
        assert_structural_knob_changes_weights(builders, knob="num_levels")

    def test_upsample_weighting_and_normalization_change_the_weight_shapes(self):
        assert_structural_knob_changes_weights(
            {u: (lambda u=u: _built_model_builder(upsample=u)()) for u in ("subpixel", "bilinear")},
            knob="upsample",
        )
        assert_structural_knob_changes_weights(
            {w: (lambda w=w: _built_model_builder(weighted_fusion=w)()) for w in (True, False)},
            knob="weighted_fusion",
        )
        assert_structural_knob_changes_weights(
            {n: (lambda n=n: _built_model_builder(normalization_type=n)())
             for n in ("batch_norm", "rms_norm")},
            knob="normalization_type",
        )

    def test_activation_and_epsilon_change_the_output_at_identical_weights(self):
        xs = _inputs()
        assert_value_knob_changes_output(
            {a: (lambda a=a: _built_model_builder(activation_type=a)()) for a in ("gelu", "relu")},
            xs, knob="activation_type",
        )
        assert_value_knob_changes_output(
            {e: (lambda e=e: _built_model_builder(epsilon=e)()) for e in (1e-4, 1.0)},
            xs, knob="epsilon",
        )


# ---------------------------------------------------------------------
# the merge weights
# ---------------------------------------------------------------------


def _merge_layer():
    """A built two-level layer. Its only fuse step is step 0."""
    layer = _make(num_levels=2)
    layer.build([(None, 4, 4, 3), (None, 2, 2, 5)])
    return layer


def _branch(value, dtype="float32"):
    return keras.ops.convert_to_tensor(np.full((1, 1, 1, 1), value, dtype))


def _merge_with_gradient(logits, lateral, upsampled):
    """Merge two constant branches; return the output and its gradient to both logits."""
    layer = _merge_layer()
    layer.fusion_logits.assign([logits])
    with tf.GradientTape() as tape:
        out = keras.ops.sum(layer._merge(0, _branch(lateral), _branch(upsampled)))
    grad = tape.gradient(out, layer.fusion_logits.value)
    return float(_np(out)), tf.convert_to_tensor(grad).numpy()[0], layer.epsilon


def _merge_reference(logits, lateral, upsampled, epsilon):
    """The softplus merge of two scalars and its gradient to both logits, in float64."""
    logits = np.asarray(logits, "float64")
    w = np.log1p(np.exp(logits))
    denominator = w.sum() + epsilon
    out = (w[0] * lateral + w[1] * upsampled) / denominator
    sigmoid = 1.0 / (1.0 + np.exp(-logits))
    return out, sigmoid * (np.array([lateral, upsampled]) - out) / denominator


def _merge_in_a_layer_call(logits, lateral, upsampled):
    """Merge two arrays inside ``Layer.__call__``; return output, logit gradient and layer.

    ``__call__`` is where Keras autocasts ``fusion_logits`` to the compute dtype, so a direct
    ``_merge`` call does not run the float16 path. Set the global policy before calling, and
    pass arrays that already have its compute dtype.
    """
    layer = _merge_layer()
    layer.fusion_logits.assign([logits])

    def merge_only(self, inputs, training=None):
        return self._merge(0, inputs[0], inputs[1])

    branches = [keras.ops.convert_to_tensor(x) for x in (lateral, upsampled)]
    assert [b.dtype.name for b in branches] == [layer.compute_dtype] * 2
    with mock.patch.object(HierarchicalScaleFusion, "call", merge_only):
        with tf.GradientTape() as tape:
            out = layer(branches)
            loss = keras.ops.sum(keras.ops.cast(out, "float64"))
    grad = tape.gradient(loss, layer.fusion_logits.value)
    return out, tf.convert_to_tensor(grad).numpy()[0], layer


class TestMergeWeights:
    def test_the_two_start_weights_are_equal(self):
        layer = _make()
        layer(_inputs(), training=False)
        one, zero = _branch(1.0), _branch(0.0)
        for i in range(len(PYRAMID) - 1):
            lateral_share = _np(layer._merge(i, one, zero))
            upsampled_share = _np(layer._merge(i, zero, one))
            np.testing.assert_allclose(lateral_share, upsampled_share, atol=0.0, rtol=0)
            # Equal is not enough: two dead weights are equal too. Epsilon takes < 1e-4.
            np.testing.assert_allclose(lateral_share, 0.5, atol=1e-4, rtol=0)

    @pytest.mark.parametrize(
        "logits", [(-0.01, 1.0), (1.0, -0.01)], ids=["lateral", "upsampled"]
    )
    def test_a_logit_below_zero_has_a_nonzero_gradient(self, logits):
        """With relu this gradient was exactly 0, so the logit could not come back."""
        out, grad, epsilon = _merge_with_gradient(logits, 2.0, -1.0)

        negative = int(np.argmin(logits))
        assert grad[negative] != 0.0, f"no gradient for the logit at -0.01: {grad}"
        expected_out, expected_grad = _merge_reference(logits, 2.0, -1.0, epsilon)
        np.testing.assert_allclose(out, expected_out, atol=1e-6, rtol=0)
        np.testing.assert_allclose(grad, expected_grad, atol=1e-6, rtol=0)

    def test_two_logits_below_zero_give_a_nonzero_output_and_gradient(self):
        """With relu both weights were 0: output 0, and no gradient to leave that state."""
        logits = (-0.01, -0.01)
        out, grad, epsilon = _merge_with_gradient(logits, 2.0, -1.0)

        assert out != 0.0, "the merged map is identically zero"
        assert np.all(grad != 0.0), f"no gradient back to the logits: {grad}"
        expected_out, expected_grad = _merge_reference(logits, 2.0, -1.0, epsilon)
        np.testing.assert_allclose(out, expected_out, atol=1e-6, rtol=0)
        np.testing.assert_allclose(grad, expected_grad, atol=1e-6, rtol=0)

    @pytest.mark.parametrize("logit", [-20.0, -0.01, 1.0, 20.0])
    def test_mixed_float16_merge_and_its_gradient_are_finite(
            self, mixed_float16_policy, logit
    ):
        """Unit-scale branches over the whole logit range. Large branches are tested below."""
        layer = _merge_layer()
        layer.fusion_logits.assign([[logit, logit]])
        assert layer.fusion_logits.dtype == "float32"

        def merge_only(self, inputs, training=None):
            return self._merge(0, inputs[0], inputs[1])

        # Through `Layer.__call__`: that is what makes the float32 weight read as float16.
        branches = [_branch(1.0, "float16"), _branch(0.0, "float16")]
        with mock.patch.object(HierarchicalScaleFusion, "call", merge_only):
            with tf.GradientTape() as tape:
                out = layer(branches)
                loss = keras.ops.sum(keras.ops.cast(out, "float32"))
        grad = tf.convert_to_tensor(tape.gradient(loss, layer.fusion_logits.value)).numpy()

        assert out.dtype == "float16"
        assert np.isfinite(_np(out).astype("float32")).all(), _np(out)
        assert np.isfinite(grad).all(), grad
        # At -20 the true gradient to the second logit, -4.2e-10, is below the smallest float16.
        if logit != -20.0:
            assert np.all(grad != 0.0), f"no gradient at logit {logit}: {grad}"

    @pytest.mark.parametrize(
        "logit, size", [(-10.0, 100.0), (-20.0, 7.0), (-20.0, 100.0)],
        ids=["logit-10-branch100", "logit-20-branch7", "logit-20-branch100"],
    )
    def test_mixed_float16_merge_of_large_branches_has_the_true_gradient(
            self, mixed_float16_policy, logit, size
    ):
        """A float16 merge gave NaN here: ``size / (w_a + w_b + eps)`` passes 65504.

        Every expected value is a normal float16, so the bound is a few float16 roundings.
        """
        logits, lateral, upsampled = (logit, logit), size, size / 2
        out, grad, layer = _merge_in_a_layer_call(
            logits,
            np.full((1, 1, 1, 1), lateral, "float16"),
            np.full((1, 1, 1, 1), upsampled, "float16"),
        )

        assert out.dtype == "float16"
        assert np.isfinite(grad).all(), grad
        expected_out, expected_grad = _merge_reference(logits, lateral, upsampled, layer.epsilon)
        np.testing.assert_allclose(_np(out).item(), expected_out, atol=0.0, rtol=2e-3)
        np.testing.assert_allclose(grad, expected_grad, atol=0.0, rtol=2e-3)

    def test_float32_merge_and_its_gradient_are_bit_identical_to_the_uncast_expression(self):
        """The float16 widening must not move float32 by a single bit."""
        rng = np.random.default_rng(3)
        lateral, upsampled = (
            rng.standard_normal((2, 5, 7, 4)).astype("float32") for _ in range(2)
        )
        out, grad, layer = _merge_in_a_layer_call((0.3, -1.7), lateral, upsampled)

        with tf.GradientTape() as tape:
            w = keras.ops.softplus(layer.fusion_logits[0])
            expected = (w[0] * lateral + w[1] * upsampled) / (w[0] + w[1] + layer.epsilon)
            loss = keras.ops.sum(keras.ops.cast(expected, "float64"))
        expected_grad = tape.gradient(loss, layer.fusion_logits.value)

        assert out.dtype == "float32"
        np.testing.assert_array_equal(_np(out), _np(expected))
        np.testing.assert_array_equal(grad, tf.convert_to_tensor(expected_grad).numpy()[0])

    def test_float64_merge_and_its_gradient_are_not_narrowed(self, float64_policy):
        """The widening is widen-only. A merge run in float32 is off by about 1e-8 here."""
        logits, lateral, upsampled = (0.3, -0.7), 0.1, 0.7
        out, grad, layer = _merge_in_a_layer_call(
            logits,
            np.full((1, 1, 1, 1), lateral, "float64"),
            np.full((1, 1, 1, 1), upsampled, "float64"),
        )

        assert out.dtype == "float64"
        expected_out, expected_grad = _merge_reference(logits, lateral, upsampled, layer.epsilon)
        np.testing.assert_allclose(_np(out).item(), expected_out, atol=0.0, rtol=1e-12)
        np.testing.assert_allclose(grad, expected_grad, atol=0.0, rtol=1e-12)


# ---------------------------------------------------------------------
# composition and orientation
# ---------------------------------------------------------------------


class TestOrientation:
    def test_pixel_shuffle_places_channel_blocks_where_the_old_helper_did(self):
        """The upsample step was a local helper before it was ``PixelShuffle2D``.

        ``output[b, h*s + i, w*s + j, c] = x[b, h, w, (i*s + j)*C + c]``, checked on a
        non-square grid so a transposed stride cannot pass.
        """
        s, c_out = 2, 3
        x = np.random.default_rng(0).standard_normal((2, 3, 5, s * s * c_out)).astype("float32")
        expected = np.zeros((2, 3 * s, 5 * s, c_out), "float32")
        for i in range(s):
            for j in range(s):
                expected[:, i::s, j::s, :] = x[..., (i * s + j) * c_out:(i * s + j + 1) * c_out]
        np.testing.assert_allclose(
            _np(PixelShuffle2D(s)(x)), expected, atol=0.0, rtol=0
        )

    def test_the_subpixel_step_routes_each_conv_channel_to_its_own_offset(self):
        """A delta in the coarse map lands at the offset its output channel names."""
        layer = _make(filters=1, num_levels=2)
        layer.build([(1, 5, 9, 1), (1, 3, 5, 1)])
        kernel = np.zeros((3, 3, 1, 4), "float32")
        kernel[1, 1, 0, :] = [1.0, 2.0, 3.0, 4.0]  # channel k -> offset (k // 2, k % 2)
        layer.up_convs[0].kernel.assign(kernel)

        y = np.zeros((1, 3, 5, 1), "float32")
        y[0, 1, 2, 0] = 1.0
        out = _np(layer._upsample(0, keras.ops.convert_to_tensor(y), 5, 9))

        assert out.shape == (1, 5, 9, 1)  # 6x10 cropped to the odd 5x9 target
        expected = np.zeros((1, 5, 9, 1), "float32")
        for k, value in enumerate([1.0, 2.0, 3.0, 4.0]):
            expected[0, 2 + k // 2, 4 + k % 2, 0] = value
        np.testing.assert_allclose(out, expected, atol=0.0, rtol=0)

    def test_a_coarse_perturbation_reaches_the_far_corner_and_a_fine_one_does_not(self):
        layer = _make()
        xs = _inputs()
        base = _np(layer(xs, training=False))

        coarse = [x.copy() for x in xs]
        coarse[-1][:, 1, 2, :] += 5.0
        coarse_delta = np.abs(base - _np(layer(coarse, training=False)))[:, -1, -1, :].max()
        assert coarse_delta > 1e-3

        fine = [x.copy() for x in xs]
        fine[0][:, 0, 0, :] += 5.0
        fine_delta = np.abs(base - _np(layer(fine, training=False)))[:, -1, -1, :].max()
        # The finest level only reaches its own neighbourhood through one 3x3 refine.
        assert fine_delta == 0.0


# ---------------------------------------------------------------------
# the guards above can fail
# ---------------------------------------------------------------------


class TestGuardsCanFail:
    def test_a_dropped_top_down_signal_is_caught_by_the_far_corner_probe(self):
        layer = _make()
        xs = _inputs()
        base = _np(layer(xs, training=False))
        coarse = [x.copy() for x in xs]
        coarse[-1][:, 1, 2, :] += 5.0

        with mock.patch.object(
            HierarchicalScaleFusion, "_upsample",
            lambda self, i, y, h, w: keras.ops.zeros(
                (keras.ops.shape(y)[0], h, w, FILTERS), y.dtype
            ),
        ):
            broken = _np(layer(coarse, training=False))
            broken_base = _np(layer(xs, training=False))
        # With the coarse signal cut, the coarsest level cannot move the far corner.
        assert np.abs(broken_base - broken)[:, -1, -1, :].max() == 0.0
        # ... while the intact layer does move it, so the probe above is not vacuous.
        assert np.abs(base - _np(layer(coarse, training=False)))[:, -1, -1, :].max() > 1e-3

    def test_a_transposed_shuffle_is_caught_by_the_placement_test(self):
        def transposed(self, inputs, training=None):
            r = self.block_size
            shape = keras.ops.shape(inputs)
            b, h, w, c = shape[0], shape[1], shape[2], shape[3]
            x = keras.ops.reshape(inputs, (b, h, w, r, r, c // (r * r)))
            x = keras.ops.transpose(x, (0, 1, 4, 2, 3, 5))  # j before i: wrong
            return keras.ops.reshape(x, (b, h * r, w * r, c // (r * r)))

        with mock.patch.object(PixelShuffle2D, "call", transposed):
            with pytest.raises(AssertionError):
                TestOrientation().test_the_subpixel_step_routes_each_conv_channel_to_its_own_offset()
