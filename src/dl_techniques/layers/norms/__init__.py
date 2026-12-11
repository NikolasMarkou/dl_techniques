"""Normalization layers for ``dl_techniques``.

This package collects the library's normalization layers and the factory that
builds them from a string key. Importing from here gives the public surface;
the modules behind it are implementation detail.

What is exported
----------------

* **RMS family** - :class:`RMSNorm`, :class:`MeanCenteredRMSNorm`,
  :class:`Qwen3NextRMSNorm`, :class:`BandRMSNorm`, :class:`MeanCenteredBandRMSNorm`,
  :class:`AdaptiveBandRMSNorm`, :class:`MeanCenteredAdaptiveBandRMSNorm`.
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

``__all__`` names exactly the items above.

Choosing a layer
----------------

Prefer the factory when the layer type comes from a config::

    from dl_techniques.layers.norms import create_normalization_layer

    layer = create_normalization_layer("rms_norm", axis=-1)

``NormalizationType`` lists the accepted string keys. Import a class directly
when the type is fixed at authoring time.

Note
----

Most of these layers preserve the input shape. ``decoupled_max_logit``,
``dml_plus_center`` and ``dml_plus_focal`` do not: they reduce the normalized
axis away, and ``get_normalization_info()`` records it per key. On a
``(3, 5, 8)`` input at the default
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
channels* and *divides* by it. GRN has trainable ``gamma``/``beta``; LRN holds no
weight at all. Neither substitutes for the other.
"""

# DECISION plan-2026-12-11T133644-321957aa/D-002
# The mean-centered trio and the two band classes were renamed outright, with their
# modules and keys (D-002, and plan-2026-12-11T133644-321957aa/D-005 for the band classes
# and the renamed arguments).
# DO NOT add a module, class or `get_custom_objects()` alias for a pre-rename name, and
# DO NOT add a `from_config` kwarg shim: the owner rejected legacy compatibility, and an
# alias would not restore the weights of a norm held in a list anyway (Keras names list
# children by `snake_case(class name)`, saving_lib.py:837). Pinned by
# tests/test_layers/test_norms/test_factory.py::TestTheOwnerRenamesHaveNoAliases.
from .rms_norm import RMSNorm
from .bias_free_batch_norm import BiasFreeBatchNorm
from .mean_centered_rms_norm import MeanCenteredRMSNorm
from .qwen3_next_rms_norm import Qwen3NextRMSNorm
from .band_rms import BandRMSNorm
from .adaptive_band_rms import AdaptiveBandRMSNorm
from .band_logit_norm import BandLogitNorm
from .mean_centered_band_rms_norm import MeanCenteredBandRMSNorm
from .mean_centered_adaptive_band_rms_norm import MeanCenteredAdaptiveBandRMSNorm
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
    "MeanCenteredRMSNorm",
    "Qwen3NextRMSNorm",
    "BandRMSNorm",
    "AdaptiveBandRMSNorm",
    "BandLogitNorm",
    "MeanCenteredBandRMSNorm",
    "MeanCenteredAdaptiveBandRMSNorm",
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
