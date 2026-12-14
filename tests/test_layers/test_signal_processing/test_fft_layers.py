"""Tests for the FFTLayer / IFFTLayer spectral transforms."""

import os
import keras
import numpy as np
import pytest

from dl_techniques.layers.signal_processing.fft_layers import FFTLayer, IFFTLayer

B, H, W, C = 2, 8, 8, 3


@pytest.fixture
def sample_image():
    return np.random.default_rng(0).standard_normal((B, H, W, C)).astype("float32")


class TestFFTLayer:

    def test_forward_pass(self, sample_image):
        out = FFTLayer()(sample_image)
        assert tuple(out.shape) == (B, H, W, 2 * C)

    def test_compute_output_shape(self):
        assert FFTLayer().compute_output_shape((B, H, W, C)) == (B, H, W, 2 * C)

    def test_serialization_round_trip(self, sample_image, tmp_path):
        inp = keras.Input(shape=(H, W, C))
        out = FFTLayer(name="fft")(inp)
        model = keras.Model(inp, out)
        y0 = model(sample_image)
        path = os.path.join(tmp_path, "fft.keras")
        model.save(path)
        loaded = keras.models.load_model(path, custom_objects={"FFTLayer": FFTLayer})
        y1 = loaded(sample_image)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(y0), keras.ops.convert_to_numpy(y1),
            rtol=1e-5, atol=1e-5,
        )


class TestIFFTLayer:

    def test_forward_pass(self, sample_image):
        spectral = FFTLayer()(sample_image)
        out = IFFTLayer()(spectral)
        assert tuple(out.shape) == (B, H, W, C)

    def test_round_trip_reconstruction(self, sample_image):
        """FFT followed by IFFT should approximately reconstruct the input."""
        spectral = FFTLayer()(sample_image)
        recon = IFFTLayer()(spectral)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(recon), sample_image, rtol=1e-4, atol=1e-4
        )

    def test_compute_output_shape(self):
        assert IFFTLayer().compute_output_shape((B, H, W, 2 * C)) == (B, H, W, C)

    def test_compute_output_shape_odd_raises(self):
        with pytest.raises(ValueError):
            IFFTLayer().compute_output_shape((B, H, W, 3))

    def test_serialization_round_trip(self, sample_image, tmp_path):
        spectral = keras.ops.convert_to_numpy(FFTLayer()(sample_image))
        inp = keras.Input(shape=(H, W, 2 * C))
        out = IFFTLayer(name="ifft")(inp)
        model = keras.Model(inp, out)
        y0 = model(spectral)
        path = os.path.join(tmp_path, "ifft.keras")
        model.save(path)
        loaded = keras.models.load_model(path, custom_objects={"IFFTLayer": IFFTLayer})
        y1 = loaded(spectral)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(y0), keras.ops.convert_to_numpy(y1),
            rtol=1e-5, atol=1e-5,
        )


# ---------------------------------------------------------------------
# B-12 — the input contract is checked at build, and the pair can be made an
# isometry.
#
# An odd channel count reached ``keras.ops.split`` and failed there with a
# backend message; a rank-3 input failed the same way. The unnormalized forward
# transform is what pushes a float16 DC term past 65504.
# ---------------------------------------------------------------------


class TestFFTInputContract:

    def test_rank_three_input_is_rejected_at_build(self):
        """Pre-fix: InvalidArgumentError from inside ``transpose``."""
        with pytest.raises(ValueError, match="4D"):
            FFTLayer()(np.zeros((H, W, C), "float32"))

    def test_odd_channel_count_is_rejected_at_build(self):
        """Pre-fix: InvalidArgumentError, "Number of ways to split should
        evenly divide"."""
        with pytest.raises(ValueError, match="even"):
            IFFTLayer()(np.zeros((B, H, W, 3), "float32"))

    def test_unknown_channel_count_is_allowed(self):
        """A dynamic channel axis cannot be checked, so it must not be."""
        IFFTLayer().build((None, H, W, None))
        FFTLayer().build((None, H, W, None))


class TestFFTNorms:

    def test_default_norm_is_the_unnormalized_transform(self, sample_image):
        reference = np.fft.fft2(sample_image, axes=(1, 2))
        out = np.asarray(FFTLayer()(sample_image))
        np.testing.assert_allclose(out[..., :C], reference.real, atol=1e-4, rtol=0)
        np.testing.assert_allclose(out[..., C:], reference.imag, atol=1e-4, rtol=0)

    def test_ortho_preserves_energy(self, sample_image):
        out = np.asarray(FFTLayer(norm="ortho")(sample_image))
        spectral = (out[..., :C] ** 2 + out[..., C:] ** 2).sum(axis=(1, 2, 3))
        spatial = (sample_image ** 2).sum(axis=(1, 2, 3))
        np.testing.assert_allclose(spectral, spatial, rtol=1e-4, atol=0)

    def test_ortho_round_trips(self, sample_image):
        spectral = FFTLayer(norm="ortho")(sample_image)
        recon = np.asarray(IFFTLayer(norm="ortho")(spectral))
        np.testing.assert_allclose(recon, sample_image, rtol=1e-4, atol=1e-4)

    def test_ortho_keeps_the_dc_term_of_a_large_map_of_ones_in_range(self):
        """The float16 saturation comes from the unnormalized transform: the DC
        term of a 256x256 map of ones is 65536 unnormalized, 256 under ortho."""
        out = np.asarray(FFTLayer(norm="ortho")(np.ones((1, 256, 256, 1), "float32")))
        assert float(out[0, 0, 0, 0]) == pytest.approx(256.0, rel=1e-5)

    @pytest.mark.parametrize("cls", [FFTLayer, IFFTLayer])
    def test_unknown_norm_is_rejected(self, cls):
        with pytest.raises(ValueError, match="norm must be"):
            cls(norm="forward")

    @pytest.mark.parametrize("cls", [FFTLayer, IFFTLayer])
    def test_norm_round_trips_through_the_config(self, cls):
        assert cls(norm="ortho").get_config()["norm"] == "ortho"
        assert cls.from_config(cls(norm="ortho").get_config()).norm == "ortho"
        assert cls.from_config(cls().get_config()).norm == "backward"
