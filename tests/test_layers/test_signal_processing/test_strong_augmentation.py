"""Tests for the StrongAugmentation layer."""

import os
import keras
import numpy as np
import pytest

from dl_techniques.layers.signal_processing.strong_augmentation import StrongAugmentation

B, H, W, C = 4, 8, 8, 3


@pytest.fixture
def sample():
    return np.random.default_rng(0).uniform(0, 1, size=(B, H, W, C)).astype("float32")


class TestStrongAugmentation:

    def test_construction(self):
        layer = StrongAugmentation(cutmix_prob=0.5)
        assert layer.cutmix_prob == 0.5

    @pytest.mark.parametrize("bad", [
        {"cutmix_prob": 1.5},
        {"color_jitter_strength": -0.1},
        {"cutmix_ratio_range": (0.5, 0.1)},
    ])
    def test_invalid_args_raise(self, bad):
        with pytest.raises(ValueError):
            StrongAugmentation(**bad)

    def test_inference_is_identity(self, sample):
        out = StrongAugmentation()(sample, training=False)
        np.testing.assert_allclose(keras.ops.convert_to_numpy(out), sample, atol=1e-6)

    def test_training_preserves_shape(self, sample):
        out = StrongAugmentation(cutmix_prob=1.0)(sample, training=True)
        assert tuple(out.shape) == (B, H, W, C)
        assert np.all(np.isfinite(keras.ops.convert_to_numpy(out)))

    def test_compute_output_shape(self):
        assert StrongAugmentation().compute_output_shape((B, H, W, C)) == (B, H, W, C)

    def test_serialization_round_trip(self, sample, tmp_path):
        inp = keras.Input(shape=(H, W, C))
        out = StrongAugmentation(cutmix_prob=0.5, name="aug")(inp)
        model = keras.Model(inp, out)
        y0 = model(sample, training=False)
        path = os.path.join(tmp_path, "aug.keras")
        model.save(path)
        loaded = keras.models.load_model(
            path, custom_objects={"StrongAugmentation": StrongAugmentation}
        )
        y1 = loaded(sample, training=False)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(y0), keras.ops.convert_to_numpy(y1), atol=1e-6
        )

    def test_get_config(self):
        layer = StrongAugmentation(cutmix_prob=0.3, color_jitter_strength=0.4)
        rebuilt = StrongAugmentation.from_config(layer.get_config())
        assert rebuilt.cutmix_prob == 0.3 and rebuilt.color_jitter_strength == 0.4

    def test_get_config_round_trips_input_value_range(self):
        layer = StrongAugmentation(input_value_range=None)
        assert StrongAugmentation.from_config(layer.get_config()).input_value_range is None
        layer = StrongAugmentation(input_value_range=(-1.0, 1.0))
        assert StrongAugmentation.from_config(
            layer.get_config()
        ).input_value_range == (-1.0, 1.0)

    @pytest.mark.parametrize("bad", [(1.0, 0.0), (0.0, 0.0), (0.0,)])
    def test_invalid_input_value_range_raises(self, bad):
        with pytest.raises(ValueError, match="input_value_range"):
            StrongAugmentation(input_value_range=bad)


# ---------------------------------------------------------------------
# C-2 / C-19 — target-aware CutMix and the declared input range.
#
# The oracle for the CutMix box is read off the *image*, never off the mask the
# implementation returned: the two synthetic scenes are constant-valued (row 0
# all `_SCENE_A`, row 1 all `_SCENE_B`) and colour jitter is switched off
# (strength 0 makes brightness/contrast factors exactly 1.0), so after the mix
# the pasted rectangle in `x_aug[i]` is exactly the set of pixels carrying the
# donor's constant. The depth targets carry a different pair of constants, so
# "the target was mixed by the same box" is a pixel-set equality between two
# independently derived masks.
# ---------------------------------------------------------------------

_SCENE_A, _SCENE_B = 0.0, 1.0
_DEPTH_A, _DEPTH_B = 3.0, 11.0


@pytest.fixture
def pinned_reverse_permutation(monkeypatch):
    """Force CutMix's donor permutation to the reversal of the batch.

    Without this the layer draws `keras.random.shuffle`, which for a 2-row batch
    returns the identity roughly half the time — and an identity permutation
    makes every donor its own row, so the probe would silently measure nothing.
    """
    monkeypatch.setattr(
        keras.random, "shuffle", lambda x, **kwargs: keras.ops.flip(x, axis=0)
    )


def _two_scene_batch():
    x = np.stack([
        np.full((H, W, C), _SCENE_A, dtype="float32"),
        np.full((H, W, C), _SCENE_B, dtype="float32"),
    ])
    y = np.stack([
        np.full((H, W, 1), _DEPTH_A, dtype="float32"),
        np.full((H, W, 1), _DEPTH_B, dtype="float32"),
    ])
    return x, y


class TestTargetAwareCutMix:
    """C-2(a): the CutMix box must be applied to the depth target as well."""

    def test_cut_region_of_target_carries_the_donor_depth(
        self, pinned_reverse_permutation
    ):
        """RED against a CutMix that returns only the mixed image.

        Row 0 receives a rectangle of row 1's scene. Wherever the image shows
        the donor's constant, the target must show the *donor's* depth.
        """
        layer = StrongAugmentation(
            cutmix_prob=1.0, cutmix_ratio_range=(0.5, 0.5), color_jitter_strength=0.0
        )
        x, y = _two_scene_batch()
        x_aug, mix = layer.augment_with_mix(x, training=True)
        y_mix = np.asarray(layer.apply_mix_to_target(y, mix))
        x_aug = np.asarray(x_aug)

        cut = np.isclose(x_aug[0, :, :, 0], _SCENE_B)
        assert cut.sum() > 0, "liveness: no pixel of row 0 was replaced at all"
        assert np.all(np.isclose(y_mix[0, :, :, 0][cut], _DEPTH_B)), (
            "target's cut region does not carry the donor's depth: got "
            f"{sorted(set(np.round(y_mix[0, :, :, 0][cut], 4).tolist()))}, "
            f"expected [{_DEPTH_B}]"
        )

    def test_region_outside_the_cut_keeps_the_original_depth(
        self, pinned_reverse_permutation
    ):
        """Anti-vacuity twin of the assertion above.

        A target replaced *wholesale* by the donor's would satisfy the cut-region
        assertion. This one fails for that mutation and passes for the correct
        box mix, so the pair pins the box, not merely the donor.
        """
        layer = StrongAugmentation(
            cutmix_prob=1.0, cutmix_ratio_range=(0.5, 0.5), color_jitter_strength=0.0
        )
        x, y = _two_scene_batch()
        x_aug, mix = layer.augment_with_mix(x, training=True)
        y_mix = np.asarray(layer.apply_mix_to_target(y, mix))
        x_aug = np.asarray(x_aug)

        kept = np.isclose(x_aug[0, :, :, 0], _SCENE_A)
        assert kept.sum() > 0, "liveness: the whole row was replaced, no kept region"
        assert np.all(np.isclose(y_mix[0, :, :, 0][kept], _DEPTH_A)), (
            "target outside the cut region no longer carries the original depth: got "
            f"{sorted(set(np.round(y_mix[0, :, :, 0][kept], 4).tolist()))}, "
            f"expected [{_DEPTH_A}]"
        )

    def test_target_mix_accepts_a_different_channel_count(
        self, pinned_reverse_permutation
    ):
        """The trainer's target is depth+validity `(B, H, W, 2)`, not `(B, H, W, 1)`."""
        layer = StrongAugmentation(
            cutmix_prob=1.0, cutmix_ratio_range=(0.5, 0.5), color_jitter_strength=0.0
        )
        x, y = _two_scene_batch()
        y2 = np.concatenate([y, np.ones_like(y)], axis=-1)
        _, mix = layer.augment_with_mix(x, training=True)
        assert tuple(layer.apply_mix_to_target(y2, mix).shape) == (2, H, W, 2)

    def test_no_mix_descriptor_outside_training(self):
        x, _ = _two_scene_batch()
        out, mix = StrongAugmentation().augment_with_mix(x, training=False)
        assert mix is None
        np.testing.assert_allclose(keras.ops.convert_to_numpy(out), x, atol=1e-6)


class TestDeclaredInputValueRange:
    """C-2(d): the colour-jitter clip must follow the declared input range."""

    def test_negative_pixel_survives_when_range_is_unbounded(self):
        """RED against the unconditional `ops.clip(x, 0.0, 1.0)`.

        `color_jitter_strength=0.0` makes brightness and contrast exactly 1.0, so
        the clip is the only operation that can change the value — the probe
        isolates it with nothing else moving.
        """
        layer = StrongAugmentation(
            cutmix_prob=0.0, color_jitter_strength=0.0, input_value_range=None
        )
        x = np.full((2, H, W, C), -0.7, dtype="float32")
        out = np.asarray(layer(x, training=True))
        assert float(out.min()) < -0.6, (
            "a standardized/[-1,1] input was clamped on the training path: "
            f"min={float(out.min())}, expected about -0.7"
        )

    def test_declared_unit_range_still_clips(self):
        """Anti-vacuity control: the knob must be live in both directions."""
        layer = StrongAugmentation(
            cutmix_prob=0.0, color_jitter_strength=0.0, input_value_range=(0.0, 1.0)
        )
        x = np.full((2, H, W, C), -0.7, dtype="float32")
        out = np.asarray(layer(x, training=True))
        assert float(out.min()) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------
# B-04 — the CutMix blend must SELECT one source per pixel.
#
# `target * (1 - mask) + target_perm * mask` multiplies both sources, so
# `inf * 0` is NaN: a non-finite value poisons the output on whichever side the
# mask selects, and an integer target cannot be added to a float mask at all.
# ---------------------------------------------------------------------


class TestMixSelectsOneSource:
    @staticmethod
    def _layer():
        return StrongAugmentation(
            cutmix_prob=1.0, cutmix_ratio_range=(0.5, 0.5), color_jitter_strength=0.0
        )

    def test_mix_does_not_spread_nonfinite_values(self, pinned_reverse_permutation):
        """Pre-fix: 2 non-finite target values came back as 4 (3 NaN, 1 inf)."""
        layer = self._layer()
        x, _ = _two_scene_batch()
        _, mix = layer.augment_with_mix(x, training=True)

        depth = np.full((2, H, W, 1), 3.0, dtype="float32")
        depth[0, 0, 0, 0] = np.inf
        depth[1, H - 1, W - 1, 0] = np.nan

        out = np.asarray(layer.apply_mix_to_target(depth, mix))
        assert int((~np.isfinite(out)).sum()) <= int((~np.isfinite(depth)).sum())

    def test_image_blend_does_not_spread_nonfinite_values(self, pinned_reverse_permutation):
        """Same defect on the image path. ``_apply_cutmix`` is called directly
        because the colour jitter's per-sample mean would itself turn an ``inf``
        pixel into ``NaN`` everywhere, hiding which stage spread it."""
        layer = self._layer()
        x = np.ones((2, H, W, C), dtype="float32")
        x[0, 0, 0, 0] = np.inf
        x[1, H - 1, W - 1, 0] = np.nan

        out, _, _ = layer._apply_cutmix(keras.ops.convert_to_tensor(x))
        assert int((~np.isfinite(np.asarray(out))).sum()) <= int((~np.isfinite(x)).sum())

    def test_mix_preserves_integer_targets(self, pinned_reverse_permutation):
        """Pre-fix: InvalidArgumentError, AddV2 wanted a float tensor."""
        layer = self._layer()
        x, _ = _two_scene_batch()
        _, mix = layer.augment_with_mix(x, training=True)

        labels = np.arange(2 * H * W, dtype="int32").reshape(2, H, W, 1)
        out = layer.apply_mix_to_target(labels, mix)
        assert out.dtype == "int32"
        assert tuple(out.shape) == (2, H, W, 1)

    def test_where_blend_matches_the_old_blend_on_finite_input(self, pinned_reverse_permutation):
        """The selection is a drop-in for the weighted sum wherever both
        sources are finite, so no training run changes by more than the sign of
        a zero."""
        layer = self._layer()
        x, _ = _two_scene_batch()
        _, mix = layer.augment_with_mix(x, training=True)
        mask, perm = mix

        target = np.random.default_rng(0).normal(size=(2, H, W, 2)).astype("float32")
        new = np.asarray(layer.apply_mix_to_target(target, mix))

        m = np.asarray(mask).astype("float32")[None, ...]
        old = target * (1.0 - m) + np.take(target, np.asarray(perm), axis=0) * m
        np.testing.assert_array_equal(new, old)

    def test_rank_five_target_is_mixed(self, pinned_reverse_permutation):
        """A target with two trailing axes still shares the batch and spatial
        axes, so the mask must broadcast onto it."""
        layer = self._layer()
        x, _ = _two_scene_batch()
        _, mix = layer.augment_with_mix(x, training=True)
        target = np.zeros((2, H, W, 2, 3), dtype="float32")
        out = layer.apply_mix_to_target(target, mix)
        assert tuple(out.shape) == (2, H, W, 2, 3)


# ---------------------------------------------------------------------
# B-09 — a symbolic ``training`` flag, a seed, and what "brightness" means on
# a range that does not start at zero.
#
# ``if not training`` on a tensor-valued flag raised
# OperatorNotAllowedInGraphError inside a tf.function; the layer had no seed,
# so no run was reproducible; and brightness is ``x * factor``, which on
# [-1, 1] scales about zero (a mid-gray image never changes: measured max
# change 0.0).
# ---------------------------------------------------------------------


class TestSymbolicTrainingFlag:

    @staticmethod
    def _layer():
        return StrongAugmentation(cutmix_prob=1.0, cutmix_ratio_range=(0.5, 0.5))

    def test_a_tensor_flag_does_not_raise(self, sample):
        """Pre-fix: OperatorNotAllowedInGraphError."""
        import tensorflow as tf

        layer = self._layer()

        @tf.function
        def augment(value, flag):
            return layer.augment_with_mix(value, training=flag)

        out_true, mix_true = augment(sample, tf.constant(True))
        out_false, mix_false = augment(sample, tf.constant(False))

        assert mix_true is not None and mix_false is not None
        assert not np.allclose(
            keras.ops.convert_to_numpy(out_true), sample, atol=1e-6
        )
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(out_false), sample)

    def test_a_python_bool_keeps_the_fast_path(self, sample):
        """``training=False`` still returns the input and no descriptor."""
        layer = self._layer()
        out, mix = layer.augment_with_mix(sample, training=False)
        assert mix is None
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(out), sample)

    def test_a_symbolic_false_gates_the_mix_mask_to_zero(self, sample):
        import tensorflow as tf

        layer = self._layer()
        _, mix = tf.function(
            lambda value, flag: layer.augment_with_mix(value, training=flag)
        )(sample, tf.constant(False))
        assert float(np.asarray(mix[0]).max()) == 0.0


class TestSeed:

    def test_a_seeded_layer_is_reproducible(self, sample):
        """Pre-fix: no seed argument at all."""
        first = StrongAugmentation(cutmix_prob=1.0, seed=1234)
        second = StrongAugmentation(cutmix_prob=1.0, seed=1234)
        other = StrongAugmentation(cutmix_prob=1.0, seed=4321)

        a = keras.ops.convert_to_numpy(first(sample, training=True))
        b = keras.ops.convert_to_numpy(second(sample, training=True))
        c = keras.ops.convert_to_numpy(other(sample, training=True))
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)

    def test_the_seed_round_trips_through_the_config(self):
        layer = StrongAugmentation(seed=1234)
        assert layer.get_config()["seed"] == 1234
        assert StrongAugmentation.from_config(layer.get_config()).seed == 1234
        assert StrongAugmentation.from_config(StrongAugmentation().get_config()).seed is None


class TestBrightnessSemanticsAreDocumented:

    def test_brightness_on_a_symmetric_range_scales_about_zero(self):
        """Not a defect to fix here (that is R-05): pinned so the docstring
        cannot drift away from the code."""
        layer = StrongAugmentation(
            cutmix_prob=0.0, color_jitter_strength=0.2, input_value_range=(-1.0, 1.0)
        )
        mid_gray = np.zeros((8, 4, 4, 3), dtype="float32")
        out = keras.ops.convert_to_numpy(layer(mid_gray, training=True))
        assert float(np.abs(out).max()) == 0.0

        black = np.full((8, 4, 4, 3), -1.0, dtype="float32")
        out = keras.ops.convert_to_numpy(layer(black, training=True))
        # -1.0 moves to at most -0.80: a second contrast jitter, not a
        # brightness one.
        assert float(out.max()) <= -0.79
