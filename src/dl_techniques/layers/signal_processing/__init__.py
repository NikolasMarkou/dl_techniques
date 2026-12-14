"""Keras 3 layers for classical signal and image processing.

Curated public surface of ``dl_techniques/layers/signal_processing``. Importing
the package binds every layer class, so a caller no longer has to name the
module file.

.. code-block:: python

    from dl_techniques.layers.signal_processing import GaussianFilter, Canny

The submodule imports still work and are what the layers' own tests use:
``from dl_techniques.layers.signal_processing.gaussian_filter import
GaussianFilter``.

One name is shadowed on purpose: the functional wrapper ``gaussian_pyramid``
takes the package attribute that would otherwise hold the module of the same
name, so ``from dl_techniques.layers.signal_processing import gaussian_pyramid``
is the FUNCTION. ``from
dl_techniques.layers.signal_processing.gaussian_pyramid import ...`` is
unaffected, because that form reads the module from ``sys.modules``.

Importing this package imports every layer module, CLAHE included. Since
``CLAHE`` no longer imports TensorFlow, that costs nothing on another backend.
"""

from .canny import Canny
from .clahe import CLAHE
from .fft_layers import FFTLayer, IFFTLayer
from .gaussian_filter import GaussianFilter, symmetric_same_pad
from .gaussian_pyramid import GaussianPyramid, gaussian_pyramid
from .haar_wavelet_decomposition import (
    HaarWaveletDecomposition,
    HaarWaveletReconstruction,
)
from .laplacian_filter import (
    AdvancedLaplacianFilter,
    LaplacianFilter,
    LaplacianPyramidLevel,
)
from .shearlet_transform import ShearletTransform
from .strong_augmentation import StrongAugmentation

__all__ = [
    "AdvancedLaplacianFilter",
    "CLAHE",
    "Canny",
    "FFTLayer",
    "GaussianFilter",
    "GaussianPyramid",
    "HaarWaveletDecomposition",
    "HaarWaveletReconstruction",
    "IFFTLayer",
    "LaplacianFilter",
    "LaplacianPyramidLevel",
    "ShearletTransform",
    "StrongAugmentation",
    "gaussian_pyramid",
    "symmetric_same_pad",
]
