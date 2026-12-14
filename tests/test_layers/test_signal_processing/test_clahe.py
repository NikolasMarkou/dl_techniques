"""Tests for the trainable CLAHE layer.

CLAHE is a TensorFlow-backend-only layer (``tf.histogram_fixed_width`` +
``@tf.function``) with a per-image ``call`` contract — it operates on a single
``(H, W, 1)`` image rather than a batched tensor. The serialization round-trip is
therefore exercised via ``get_config``/``from_config`` plus an explicit weight
transfer (rather than a batched functional ``.keras`` model).
"""

import keras
import numpy as np
import pytest

from dl_techniques.layers.signal_processing.clahe import CLAHE

HH, WW = 32, 32
N_BINS = 256


@pytest.fixture
def sample_image():
    # CLAHE expects pixel values in [0, 255] (histogram value_range).
    rng = np.random.default_rng(0)
    return (rng.uniform(0, 255, size=(HH, WW, 1))).astype("float32")


class TestCLAHE:

    def test_construction(self):
        layer = CLAHE()
        assert layer.n_bins == 256
        assert layer.tile_size == 16

    @pytest.mark.parametrize("bad", [
        {"clip_limit": 0.0},
        {"n_bins": 1},
        {"tile_size": 0},
    ])
    def test_invalid_args_raise(self, bad):
        with pytest.raises(ValueError):
            CLAHE(**bad)

    def test_build_invalid_shape_raises(self):
        layer = CLAHE()
        with pytest.raises(ValueError):
            layer.build((HH, WW, 3))  # last dim must be 1

    def test_forward_pass(self, sample_image):
        layer = CLAHE(n_bins=N_BINS, tile_size=16)
        out = layer(keras.ops.convert_to_tensor(sample_image))
        assert tuple(out.shape) == (HH, WW, 1)
        assert np.all(np.isfinite(keras.ops.convert_to_numpy(out)))

    def test_compute_output_shape(self):
        layer = CLAHE()
        assert layer.compute_output_shape((HH, WW, 1)) == (HH, WW, 1)

    def test_serialization_round_trip(self, sample_image):
        """Config + weight round-trip yields identical output (per-image contract)."""
        x = keras.ops.convert_to_tensor(sample_image)
        layer = CLAHE(n_bins=N_BINS, tile_size=16, clip_limit=3.0)
        y0 = keras.ops.convert_to_numpy(layer(x))  # builds the layer

        rebuilt = CLAHE.from_config(layer.get_config())
        rebuilt.build((HH, WW, 1))
        rebuilt.set_weights(layer.get_weights())
        y1 = keras.ops.convert_to_numpy(rebuilt(x))

        np.testing.assert_allclose(y0, y1, rtol=1e-5, atol=1e-5)

    def test_get_config(self):
        layer = CLAHE(clip_limit=2.5, n_bins=128, tile_size=8)
        config = layer.get_config()
        assert config["clip_limit"] == 2.5
        assert config["n_bins"] == 128
        assert config["tile_size"] == 8


# ---------------------------------------------------------------------
# B-03 — the per-tile Python loop is replaced by a vectorized form.
#
# The shipped implementation was unbatched, eager-only, TensorFlow-only and
# took 5.2 s for one 512x512 image (1024 Python tile iterations). The vectorized
# core bins each pixel ONCE and uses that index for both the histogram and the
# lookup; the old code binned twice (tf.histogram_fixed_width for the
# histogram, floor(n_bins * x / 255) for the lookup), which agree eagerly and
# drift apart inside a graph.
# ---------------------------------------------------------------------


def _per_tile_reference(image, n_bins, tile, clip_limit, gate):
    """The shipped per-tile implementation, kept here as an oracle."""
    import tensorflow as tf

    height, width = image.shape[:2]
    rows = []
    for i in range(0, height, tile):
        cols = []
        for j in range(0, width, tile):
            patch = image[i:i + tile, j:j + tile, 0]
            hist = tf.histogram_fixed_width(
                patch, value_range=[0.0, 255.0], nbins=n_bins
            )
            hist = keras.ops.cast(hist, "float32")
            clip_val = clip_limit * keras.ops.mean(hist)
            hist_clipped = keras.ops.minimum(hist, clip_val)
            excess = keras.ops.sum(hist - hist_clipped)
            hist_redistributed = hist_clipped + (excess / float(n_bins))
            cdf = keras.ops.cumsum(hist_redistributed)
            cdf_min = cdf[0]
            denominator = keras.ops.maximum(cdf[-1] - cdf_min, 1e-7)
            cdf_normalized = (cdf - cdf_min) * 255.0 / denominator
            cdf_mapped = cdf_normalized * gate
            indices = keras.ops.clip(
                keras.ops.cast(keras.ops.floor(n_bins * (patch / 255.0)), "int32"),
                0, n_bins - 1,
            )
            cols.append(keras.ops.take(cdf_mapped, indices))
        rows.append(keras.ops.concatenate(cols, axis=1))
    result = keras.ops.concatenate(rows, axis=0)
    return np.asarray(result)[:height, :width, None]


def _single_index_reference(image, n_bins, tile, clip_limit, gate):
    """NumPy CLAHE that reads one bin index for both the histogram and the
    lookup. This is what the vectorized layer computes in ANY mode."""
    height, width = image.shape[:2]
    out = np.zeros((height, width), dtype=np.float64)
    for i in range(0, height, tile):
        for j in range(0, width, tile):
            patch = image[i:i + tile, j:j + tile, 0].astype(np.float64)
            index = np.clip(np.floor(n_bins * (patch / 255.0)), 0, n_bins - 1).astype(int)
            hist = np.bincount(index.ravel(), minlength=n_bins).astype(np.float64)
            clipped = np.minimum(hist, clip_limit * hist.mean())
            redistributed = clipped + (hist - clipped).sum() / n_bins
            cdf = np.cumsum(redistributed)
            normalized = (cdf - cdf[0]) * 255.0 / max(cdf[-1] - cdf[0], 1e-7)
            out[i:i + tile, j:j + tile] = (normalized * gate)[index]
    return out[..., None]


@pytest.fixture
def gate_of():
    """The sigmoid gate a freshly built layer actually holds."""
    def _gate(layer):
        return np.asarray(keras.ops.sigmoid(layer.mapping_kernel), dtype="float32")
    return _gate


class TestVectorizedMatchesTheTileLoop:

    @pytest.mark.parametrize("shape", [(32, 32), (96, 80), (20, 24)])
    def test_eager_output_is_identical_to_the_per_tile_loop(self, shape, gate_of):
        """Partial edge tiles (96x80, 20x24) are the interesting cases: the
        padding pixels must not be counted into the edge tiles' histograms."""
        image = (np.random.default_rng(0).uniform(size=(*shape, 1)) * 255).astype("float32")
        layer = CLAHE(tile_size=16)
        layer.build(shape + (1,))

        out = np.asarray(layer(image))
        expected = _per_tile_reference(
            image, layer.n_bins, layer.tile_size, layer.clip_limit, gate_of(layer)
        )
        np.testing.assert_array_equal(out, expected)

    def test_batched_input_is_accepted(self, gate_of):
        """Pre-fix: "Expected input shape (height, width, 1), but received
        (1, 96, 80, 1)"."""
        image = (np.random.default_rng(1).uniform(size=(96, 80, 1)) * 255).astype("float32")
        batch = np.stack([image, image[::-1]])
        layer = CLAHE(tile_size=16)
        layer.build((2, 96, 80, 1))

        out = np.asarray(layer(batch))
        assert out.shape == (2, 96, 80, 1)

        # A separate layer for the unbatched call: the rank is pinned by the
        # input_spec once built. Both gates are the default constant, so the
        # two outputs are comparable exactly.
        unbatched = CLAHE(tile_size=16)
        np.testing.assert_array_equal(out[0], np.asarray(unbatched(image)))

    def test_rank_three_still_works(self):
        image = (np.random.default_rng(2).uniform(size=(32, 32, 1)) * 255).astype("float32")
        assert tuple(CLAHE()(image).shape) == (32, 32, 1)

    def test_build_still_rejects_a_multi_channel_input(self):
        with pytest.raises(ValueError):
            CLAHE().build((32, 32, 3))


class TestGraphMode:

    def test_runs_inside_tf_function(self):
        import tensorflow as tf

        image = (np.random.default_rng(3).uniform(size=(1, 32, 32, 1)) * 255).astype("float32")
        layer = CLAHE(tile_size=16)
        layer.build((None, 32, 32, 1))
        fn = tf.function(lambda v: layer(v))
        out = np.asarray(fn(tf.constant(image)))
        np.testing.assert_allclose(out, np.asarray(layer(image)), atol=1e-3, rtol=0)

    def test_graph_mode_uses_one_bin_index(self, gate_of):
        """The histogram and the lookup read the SAME index, so the graph-mode
        output is the single-index reference rather than a drift from it."""
        import tensorflow as tf

        image = (np.random.default_rng(4).uniform(size=(1, 64, 64, 1)) * 255).astype("float32")
        layer = CLAHE(tile_size=16)
        layer.build((None, 64, 64, 1))
        out = np.asarray(tf.function(lambda v: layer(v))(tf.constant(image)))[0]

        expected = _single_index_reference(
            image[0], layer.n_bins, layer.tile_size, layer.clip_limit, gate_of(layer)
        )
        np.testing.assert_allclose(out, expected, atol=1e-3, rtol=0)

    def test_functional_model_with_dynamic_spatial_dims(self):
        """Pre-fix: impossible, the tile loop needed a runtime H and W."""
        inputs = keras.Input((None, None, 1))
        model = keras.Model(inputs, CLAHE(tile_size=16)(inputs))

        small = (np.random.default_rng(5).uniform(size=(1, 40, 48, 1)) * 255).astype("float32")
        large = (np.random.default_rng(6).uniform(size=(1, 96, 80, 1)) * 255).astype("float32")
        assert tuple(model(small).shape) == (1, 40, 48, 1)
        assert tuple(model(large).shape) == (1, 96, 80, 1)

    def test_runs_under_fit(self):
        """Pre-fix: the layer could not be traced, so it could not be trained
        inside a compiled model."""
        rng = np.random.default_rng(7)
        x = (rng.uniform(size=(4, 32, 32, 1)) * 255).astype("float32")
        y = (rng.uniform(size=(4, 32, 32, 1)) * 255).astype("float32")

        inputs = keras.Input((32, 32, 1))
        model = keras.Model(inputs, CLAHE(tile_size=16)(inputs))
        model.compile(optimizer="adam", loss="mse")
        history = model.fit(x, y, epochs=1, batch_size=2, verbose=0)
        assert np.isfinite(history.history["loss"][0])


class TestNoTensorFlowDependency:

    def test_the_module_does_not_import_tensorflow(self):
        import inspect

        from dl_techniques.layers.signal_processing import clahe as clahe_module

        source = inspect.getsource(clahe_module)
        assert "import tensorflow" not in source


# ---------------------------------------------------------------------
# B-02 — the default initializer must produce an equalizer, not a dimmer.
#
# The output is ``cdf_norm * sigmoid(mapping_kernel)``. Glorot-uniform on a
# (256,) vector gives values in about [-0.108, 0.108], so the gate sat in
# [0.473, 0.527] with independent noise per bin: a freshly constructed layer
# returned a half-brightness image through a randomly perturbed, non-monotonic
# mapping (measured: input max 255, output max 133.8, 21 decreasing steps on a
# single-tile ramp).
# ---------------------------------------------------------------------


class TestDefaultInitialization:

    def test_default_init_preserves_the_output_range(self):
        """A full-range input must come out nearly full-range."""
        image = np.zeros((64, 64, 1), dtype="float32")
        image[:32] = 255.0
        out = np.asarray(CLAHE(tile_size=16)(image))
        assert out.max() > 0.95 * 255.0
        assert out.min() < 0.05 * 255.0

    def test_default_init_tone_curve_is_monotonic(self):
        """One tile over a linear ramp is a pure tone curve; it must not
        decrease anywhere."""
        ramp = np.tile(
            np.linspace(0, 255, 96, dtype="float32")[:, None, None], (1, 80, 1)
        )
        curve = np.asarray(CLAHE(tile_size=96)(ramp))[..., 0][:, 0]
        assert np.all(np.diff(curve) >= 0.0)

    def test_default_init_is_a_constant_gate_near_one(self):
        layer = CLAHE()
        layer.build((32, 32, 1))
        gate = np.asarray(keras.ops.sigmoid(layer.mapping_kernel))
        assert gate.min() == pytest.approx(gate.max(), abs=1e-6)
        assert 0.97 < float(gate[0]) < 1.0

    def test_a_saved_model_keeps_its_own_initializer(self):
        """The default change only affects a freshly constructed layer; a
        serialized initializer is restored as given."""
        layer = CLAHE(kernel_initializer="glorot_uniform")
        rebuilt = CLAHE.from_config(layer.get_config())
        assert rebuilt.kernel_initializer.__class__ is layer.kernel_initializer.__class__

    def test_no_gradient_reaches_the_input(self):
        """Pixels only index the lookup table, so only ``mapping_kernel``
        trains. Documented rather than fixed: a gradient through a histogram is
        not what this layer is for."""
        import tensorflow as tf

        image = tf.constant(
            (np.random.default_rng(0).uniform(size=(32, 32, 1)) * 255).astype("float32")
        )
        layer = CLAHE()
        with tf.GradientTape() as tape:
            tape.watch(image)
            out = layer(image)
        assert tape.gradient(out, image) is None


# ---------------------------------------------------------------------
# N-02 — one value-range contract.
#
# CLAHE hard-coded 0 to 255, Canny assumed 0 to 255 and StrongAugmentation
# defaults to 0 to 1, so chaining StrongAugmentation into Canny returned an
# empty edge map with no warning. Every range-sensitive layer now takes
# ``value_range``, each defaulting to what it already assumed.
# ---------------------------------------------------------------------


class TestValueRange:

    def test_the_default_range_leaves_the_output_untouched(self):
        image = (np.random.default_rng(0).uniform(size=(32, 32, 1)) * 255).astype("float32")
        default = np.asarray(CLAHE(tile_size=16)(image))
        explicit = np.asarray(CLAHE(tile_size=16, value_range=(0.0, 255.0))(image))
        np.testing.assert_array_equal(default, explicit)

    def test_a_declared_unit_range_maps_into_the_unit_range(self):
        image = np.random.default_rng(1).uniform(size=(32, 32, 1)).astype("float32")
        out = np.asarray(CLAHE(tile_size=16, value_range=(0.0, 1.0))(image))
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0
        assert float(out.max()) > 0.5  # the equalization actually happened

    def test_a_declared_range_is_validated(self):
        for bad in ((1.0, 0.0), (0.0, 0.0), (0.0,), "0-255"):
            with pytest.raises(ValueError, match="value_range"):
                CLAHE(value_range=bad)

    def test_the_range_round_trips_through_the_config(self):
        layer = CLAHE(value_range=(0.0, 1.0))
        assert layer.get_config()["value_range"] == (0.0, 1.0)
        assert CLAHE.from_config(layer.get_config()).value_range == (0.0, 1.0)
