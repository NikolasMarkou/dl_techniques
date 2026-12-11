"""Normalization layers for ``dl_techniques``.

This package collects the library's normalization layers and the factory that
builds them from a string key. Importing from here gives the public surface;
the modules behind it are implementation detail.

What is exported
----------------

* **RMS family** - :class:`RMSNorm`, :class:`ZeroCenteredRMSNorm`,
  :class:`BandRMS`, :class:`ZeroCenteredBandRMSNorm`,
  :class:`AdaptiveBandRMS`, :class:`ZeroCenteredAdaptiveBandRMS`.
* **Logit family** - :class:`LogitNorm`, :class:`BandLogitNorm`,
  :class:`MaxLogitNorm`, :class:`DecoupledMaxLogit`, :class:`DMLPlus`.
* **Others** - :class:`BiasFreeBatchNorm`, :class:`GlobalResponseNormalization`,
  :class:`LocalResponseNormalization`,
  :class:`DynamicTanh`, :class:`EnergyLayerNorm`, :class:`PolarWeightNorm`,
  :class:`GeoNorm` (a two-input residual update, not a factory type),
  plus the module-level helpers :func:`polar_encode` and :func:`polar_decode`.
* **Factory** - :func:`create_normalization_layer`,
  :func:`create_normalization_from_config`, :func:`get_normalization_info`,
  :func:`validate_normalization_config` and the ``NormalizationType`` alias.

``__all__`` names 18 classes, 2 module-level functions, 4 factory functions and
1 type alias: 25 names in total.

Choosing a layer
----------------

Prefer the factory when the layer type comes from a config::

    from dl_techniques.layers.norms import create_normalization_layer

    layer = create_normalization_layer("rms_norm", axis=-1)

``NormalizationType`` lists the 19 accepted string keys. Import a class directly
when the type is fixed at authoring time.

Note
----

Most of these layers preserve the input shape. Three factory keys do not.
``decoupled_max_logit``, ``dml_plus_center`` and ``dml_plus_focal`` all reduce
the normalized axis away. Measured on a ``(3, 5, 8)`` input at the default
``axis=-1``: ``decoupled_max_logit`` returns a 3-tuple of ``(3, 5)`` tensors,
``dml_plus_center`` a 2-tuple shaped ``(3, 5)`` and ``(3, 5, 1)`` -- its norm
factor keeps the reduced axis at size 1 -- and ``dml_plus_focal`` a single
``(3, 5)`` tensor. ``max_logit_norm`` IS shape-preserving; ``(3, 5, 8)`` stays
``(3, 5, 8)`` and it returns a single tensor. Read the class docstring before
dropping any of them into a shape-sensitive position.

Naming trap
------------

``GlobalResponseNormalization`` and ``LocalResponseNormalization`` are **different
algorithms**, not variants of one another. GRN (ConvNeXt V2) scores each channel
over ALL spatial positions and *multiplies* by the score, adding the input back.
LRN (AlexNet 2012) sums squared activations over a local window of *neighbouring
channels* and *divides* by it. GRN has trainable ``gamma``/``beta``; LRN has one
non-trainable ``(C, C)`` neighbourhood band. Neither substitutes for the other.
"""

from .rms_norm import RMSNorm
from .bias_free_batch_norm import BiasFreeBatchNorm
from .zero_centered_rms_norm import ZeroCenteredRMSNorm
from .band_rms import BandRMS
from .adaptive_band_rms import AdaptiveBandRMS
from .band_logit_norm import BandLogitNorm
from .zero_centered_band_rms_norm import ZeroCenteredBandRMSNorm
from .zero_centered_adaptive_band_rms_norm import ZeroCenteredAdaptiveBandRMS
from .logit_norm import LogitNorm
from .max_logit_norm import MaxLogitNorm, DecoupledMaxLogit, DMLPlus
from .global_response_norm import GlobalResponseNormalization
from .local_response_norm import LocalResponseNormalization
from .dynamic_tanh import DynamicTanh
from .energy_layer_norm import EnergyLayerNorm
from .polar_weight_norm import PolarWeightNorm, polar_encode, polar_decode
from .geo_norm import GeoNorm
from .factory import (
    create_normalization_layer,
    create_normalization_from_config,
    get_normalization_info,
    validate_normalization_config,
    NormalizationType,
)

__all__ = [
    "RMSNorm",
    "BiasFreeBatchNorm",
    "ZeroCenteredRMSNorm",
    "BandRMS",
    "AdaptiveBandRMS",
    "BandLogitNorm",
    "ZeroCenteredBandRMSNorm",
    "ZeroCenteredAdaptiveBandRMS",
    "LogitNorm",
    "MaxLogitNorm",
    "DecoupledMaxLogit",
    "DMLPlus",
    "GlobalResponseNormalization",
    "LocalResponseNormalization",
    "DynamicTanh",
    "EnergyLayerNorm",
    "PolarWeightNorm",
    "GeoNorm",
    "polar_encode",
    "polar_decode",
    "create_normalization_layer",
    "create_normalization_from_config",
    "get_normalization_info",
    "validate_normalization_config",
    "NormalizationType",
]
