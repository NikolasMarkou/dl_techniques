"""Keras 3 layers that replace a dense weight matrix with another parameterization.

Eleven layers, each in its own module and registered under
``dl_techniques.layers.structured_linear.<module>``, plus the shared crystal
frame geometry. There is no factory and no registry dict.

Feature layers
--------------
- :class:`BitLinear` -- quantized dense layer for quantization-aware training.
- :class:`MPSLayer` -- matrix-product-state (tensor-train) chain.
- :class:`OrthoBlock` -- orthonormally regularized, normalized, gated dense block.
- :class:`OrthogonalButterfly` -- exactly orthogonal butterfly Givens transform.
- :class:`RFFKernelLayer` -- random Fourier feature map plus a trainable projection.
- :class:`KANvolution` -- convolution whose per-tap activation is a learnable spline.

Classifier heads
----------------
- :class:`HarmonicDense` -- Euclidean distance to learned prototypes.
- :class:`HierarchicalHarmonicHead` -- the same scoring factored over a tree.
- :class:`CrystalLayer` -- cosine logits against a packed spherical code.
- :class:`HierarchicalCrystalLayer` -- two-tier version of the same.
- :class:`CrystalMultiHeadProjection` -- per-head simplex prisms plus a projection.

Geometry
--------
- :func:`hyperspherical_simplex`, :func:`haar_orthogonal`, :func:`crystal_frame`.

Importing from the defining module still works and is what the per-layer
docstrings show; this package-level surface exists so a caller does not have to
know which module a layer lives in.

Example
-------
>>> from dl_techniques.layers.structured_linear import BitLinear, CrystalLayer
>>> import keras
>>> inputs = keras.Input(shape=(64,))
>>> x = BitLinear(units=128, activation="gelu", use_bias=True)(inputs)
>>> logits = CrystalLayer(num_classes=10, scale=10.0, seed=0)(x)
"""

from .bitlinear_layer import BitLinear
from .crystal_frames import crystal_frame, haar_orthogonal, hyperspherical_simplex
from .crystal_layer import CrystalLayer
from .crystal_multihead_projection import CrystalMultiHeadProjection
from .harmonic_dense import HarmonicDense
from .hierarchical_crystal_layer import HierarchicalCrystalLayer
from .hierarchical_harmonic import HierarchicalHarmonicHead
from .kanvolution import KANvolution
from .mps_layer import MPSLayer
from .orthoblock import OrthoBlock
from .orthogonal_butterfly import OrthogonalButterfly
from .random_fourier_features import RFFKernelLayer

__all__ = [
    "BitLinear",
    "MPSLayer",
    "OrthoBlock",
    "OrthogonalButterfly",
    "RFFKernelLayer",
    "KANvolution",
    "HarmonicDense",
    "HierarchicalHarmonicHead",
    "CrystalLayer",
    "HierarchicalCrystalLayer",
    "CrystalMultiHeadProjection",
    "crystal_frame",
    "haar_orthogonal",
    "hyperspherical_simplex",
]
