"""The argument contract shared by the ``signal_processing`` layers.

Every value in ``BAD_ARGUMENTS`` must be rejected at CONSTRUCTION with a
``ValueError``. Before ``signal_processing/_args.py`` existed, sigma parsing was
written four times with four different rules for ``None``, non-positive
scalars, bools and pairs, and several bad values were accepted and failed later
inside a backend op.
"""

import numpy as np
import pytest

from dl_techniques.layers.signal_processing.clahe import CLAHE
from dl_techniques.layers.signal_processing.gaussian_filter import GaussianFilter
from dl_techniques.layers.signal_processing.gaussian_pyramid import GaussianPyramid
from dl_techniques.layers.signal_processing.fft_layers import FFTLayer, IFFTLayer
from dl_techniques.layers.signal_processing.haar_wavelet_decomposition import (
    HaarWaveletDecomposition,
)
from dl_techniques.layers.signal_processing.laplacian_filter import (
    AdvancedLaplacianFilter,
    LaplacianFilter,
    LaplacianPyramidLevel,
)

BAD_ARGUMENTS = [
    # GaussianFilter
    (GaussianFilter, {"kernel_size": (0, 5)}),
    (GaussianFilter, {"kernel_size": (5.5, 5)}),
    (GaussianFilter, {"kernel_size": (5,)}),
    (GaussianFilter, {"kernel_size": (True, 5)}),
    (GaussianFilter, {"kernel_size": 5}),
    (GaussianFilter, {"strides": (0, 1)}),
    (GaussianFilter, {"strides": (1,)}),
    (GaussianFilter, {"sigma": float("nan")}),
    (GaussianFilter, {"sigma": float("inf")}),
    (GaussianFilter, {"sigma": (-3.0, -3.0)}),
    (GaussianFilter, {"sigma": (1.0, 0.0)}),
    (GaussianFilter, {"sigma": True}),
    (GaussianFilter, {"sigma": "1.0"}),
    (GaussianFilter, {"padding": None}),
    (GaussianFilter, {"padding": "reflect"}),
    # GaussianPyramid
    (GaussianPyramid, {"sigma": True}),
    (GaussianPyramid, {"sigma": (-3.0, -3.0)}),
    (GaussianPyramid, {"sigma": float("nan")}),
    (GaussianPyramid, {"kernel_size": (0, 5)}),
    (GaussianPyramid, {"levels": 0}),
    (GaussianPyramid, {"levels": 2.5}),
    (GaussianPyramid, {"scale_factor": 0}),
    (GaussianPyramid, {"padding": None}),
    # LaplacianFilter
    (LaplacianFilter, {"kernel_size": (4, 4)}),
    (LaplacianFilter, {"kernel_size": (0, 5)}),
    (LaplacianFilter, {"strides": (0, 1)}),
    (LaplacianFilter, {"strides": (2,)}),
    (LaplacianFilter, {"sigma": float("nan")}),
    (LaplacianFilter, {"sigma": (-3.0, -3.0)}),
    (LaplacianFilter, {"sigma": True}),
    # AdvancedLaplacianFilter
    (AdvancedLaplacianFilter, {"sigma": float("nan")}),
    (AdvancedLaplacianFilter, {"sigma": (-3.0, -3.0)}),
    (AdvancedLaplacianFilter, {"sigma": 0.0}),
    (AdvancedLaplacianFilter, {"sigma": True}),
    # LaplacianPyramidLevel
    (LaplacianPyramidLevel, {"blur_kernel_size": (0, 5)}),
    (LaplacianPyramidLevel, {"blur_kernel_size": (5.5, 5)}),
    (LaplacianPyramidLevel, {"blur_kernel_size": (5,)}),
    # HaarWaveletDecomposition
    (HaarWaveletDecomposition, {"num_levels": 2.5}),
    (HaarWaveletDecomposition, {"num_levels": 0}),
    (HaarWaveletDecomposition, {"num_levels": True}),
    # CLAHE
    (CLAHE, {"n_bins": 2.7}),
    (CLAHE, {"n_bins": 1}),
    (CLAHE, {"tile_size": 2.5}),
    (CLAHE, {"tile_size": 0}),
]


@pytest.mark.parametrize(
    "cls, kwargs",
    BAD_ARGUMENTS,
    ids=[f"{cls.__name__}-{sorted(kwargs)[0]}-{kwargs[sorted(kwargs)[0]]!r}"
         for cls, kwargs in BAD_ARGUMENTS],
)
def test_bad_arguments_raise_value_error_at_construction(cls, kwargs):
    with pytest.raises(ValueError):
        cls(**kwargs)


class TestLegacySigmaFallback:
    """``None`` or a non-positive SCALAR means a one-pixel standard deviation.
    The rule is opt-in per layer through ``default``; a pair is never exempt."""

    @pytest.mark.parametrize(
        "cls", [GaussianFilter, GaussianPyramid, LaplacianFilter]
    )
    @pytest.mark.parametrize("sigma", [None, -3, 0, -1.0])
    def test_non_positive_scalar_means_the_default(self, cls, sigma):
        assert cls(sigma=sigma).sigma == (1.0, 1.0)

    def test_a_non_positive_pair_is_not_exempt(self):
        for cls in (GaussianFilter, GaussianPyramid, LaplacianFilter):
            with pytest.raises(ValueError):
                cls(sigma=(-1.0, -1.0))

    def test_the_fallback_is_not_available_everywhere(self):
        """``AdvancedLaplacianFilter`` divides by sigma squared, so it has no
        default to fall back to."""
        for sigma in (None, 0.0, -1.0):
            with pytest.raises(ValueError):
                AdvancedLaplacianFilter(sigma=sigma)


class TestNormalizedStorage:

    @pytest.mark.parametrize(
        "cls, kwargs, attribute",
        [
            (GaussianFilter, {"kernel_size": [5, 5]}, "kernel_size"),
            (GaussianFilter, {"strides": [2, 2]}, "strides"),
            (GaussianPyramid, {"kernel_size": [5, 5]}, "kernel_size"),
            (LaplacianFilter, {"kernel_size": [5, 5]}, "kernel_size"),
            (LaplacianFilter, {"strides": [2, 2]}, "strides"),
            (LaplacianPyramidLevel, {"blur_kernel_size": [5, 5]}, "blur_kernel_size"),
        ],
    )
    def test_pairs_are_stored_as_tuples_of_builtin_ints(self, cls, kwargs, attribute):
        stored = getattr(cls(**kwargs), attribute)
        assert isinstance(stored, tuple)
        assert all(type(entry) is int for entry in stored)

    def test_numpy_integers_are_accepted_everywhere(self):
        """Pre-fix: ``LaplacianPyramidLevel`` rejected them while
        ``LaplacianFilter`` accepted them."""
        size = (np.int64(5), np.int64(5))
        GaussianFilter(kernel_size=size)
        GaussianPyramid(kernel_size=size)
        LaplacianFilter(kernel_size=size)
        LaplacianPyramidLevel(blur_kernel_size=size)

    def test_padding_is_stored_lower_case(self):
        assert GaussianFilter(padding="SAME").padding == "same"
        assert GaussianPyramid(padding="Symmetric").padding == "symmetric"


# ---------------------------------------------------------------------
# N-10 — every ``build`` pins the rank it was built for.
#
# Without an ``input_spec`` a rank or channel mismatch after build surfaced as
# a backend error: "not enough values to unpack", "Incompatible shapes", or a
# type error inside a convolution.
# ---------------------------------------------------------------------


def _build(layer, shape):
    layer.build(shape)
    return layer


BUILT_LAYERS = [
    (GaussianFilter(), (None, 8, 8, 3), 4),
    (GaussianPyramid(levels=2), (None, 8, 8, 3), 4),
    (LaplacianFilter(), (None, 8, 8, 3), 4),
    (AdvancedLaplacianFilter(method="log"), (None, 8, 8, 3), 4),
    (LaplacianPyramidLevel(), (None, 8, 8, 3), 4),
    (HaarWaveletDecomposition(num_levels=1), (None, 8, 3), 3),
    (FFTLayer(), (None, 8, 8, 3), 4),
    (IFFTLayer(), (None, 8, 8, 6), 4),
]


@pytest.mark.parametrize(
    "layer, shape, ndim",
    BUILT_LAYERS,
    ids=[type(layer).__name__ for layer, _, _ in BUILT_LAYERS],
)
def test_build_sets_an_input_spec(layer, shape, ndim):
    _build(layer, shape)
    assert layer.input_spec is not None, f"{type(layer).__name__} sets no input_spec"
    assert layer.input_spec.ndim == ndim


def test_a_rank_mismatch_after_build_is_a_value_error():
    layer = _build(GaussianFilter(), (None, 8, 8, 3))
    with pytest.raises(ValueError):
        layer(np.zeros((8, 8, 3), "float32"))


def test_a_channel_mismatch_after_build_is_a_value_error():
    layer = _build(AdvancedLaplacianFilter(method="log"), (None, 8, 8, 3))
    with pytest.raises(ValueError):
        layer(np.zeros((1, 8, 8, 5), "float32"))


def test_clahe_pins_the_rank_it_was_built_for():
    from dl_techniques.layers.signal_processing.clahe import CLAHE

    unbatched = _build(CLAHE(), (8, 8, 1))
    assert unbatched.input_spec.ndim == 3
    batched = _build(CLAHE(), (None, 8, 8, 1))
    assert batched.input_spec.ndim == 4


# ---------------------------------------------------------------------
# N-11 — the package re-exports its public names.
# ---------------------------------------------------------------------


class TestPackageSurface:

    def test_every_layer_is_reachable_from_the_package(self):
        import dl_techniques.layers.signal_processing as package

        expected = {
            "AdvancedLaplacianFilter", "CLAHE", "Canny", "FFTLayer",
            "GaussianFilter", "GaussianPyramid", "HaarWaveletDecomposition",
            "HaarWaveletReconstruction", "IFFTLayer", "LaplacianFilter",
            "LaplacianPyramidLevel", "ShearletTransform", "StrongAugmentation",
            "gaussian_pyramid", "symmetric_same_pad",
        }
        assert set(package.__all__) == expected
        for name in expected:
            assert getattr(package, name) is not None

    def test_the_module_imports_still_work(self):
        from dl_techniques.layers.signal_processing.gaussian_pyramid import (
            GaussianPyramid as FromModule,
        )
        import dl_techniques.layers.signal_processing as package

        assert FromModule is package.GaussianPyramid

    def test_the_function_shadows_the_module_of_the_same_name(self):
        """Documented, not accidental: ``gaussian_pyramid`` is the functional
        wrapper at package level, and the module is still reachable through
        ``sys.modules``."""
        import sys

        import dl_techniques.layers.signal_processing as package

        assert package.gaussian_pyramid is not sys.modules[
            "dl_techniques.layers.signal_processing.gaussian_pyramid"
        ]
        assert callable(package.gaussian_pyramid)
