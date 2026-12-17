"""Clustering / mixture layers.

This sub-package groups the clustering and
mixture layers behind a single import surface, mirroring the `attention/`,
`norms/`, and `ffn/` sub-packages (flat re-exports + a config-driven
`factory.py`).

Layers
------
- :class:`RBFLayer` — Radial Basis Function layer with learnable centers and an
  inter-center repulsion mechanism.
- :class:`KMeansLayer` — Differentiable soft K-means assignment layer with
  online centroid updates.
- :class:`GMMLayer` — Differentiable Gaussian Mixture layer producing soft
  component responsibilities with an isometric regularizer.
- :class:`MeanShiftLayer` — Differentiable mean shift that moves every point of a
  set toward its density mode; :func:`assign_clusters` reads hard labels off the
  converged points (eval-only, NumPy).
- :class:`EMeansLayer`: hard-assignment mini-batch k-means with exponential moving
  averages of the cluster statistics and cluster revival; :func:`fit_emeans` fits
  one on an array and :func:`resolve_emeans_recipe` returns the batch size and
  schedule it would use.

Factory
-------
- :func:`create_mixture_layer` — build any mixture layer by string type.
- :func:`create_mixture_from_config` — build from a config dict (with a ``type`` key).
- :func:`get_mixture_info` — registry metadata for all mixture types.
- :func:`validate_mixture_config` — validate a mixture configuration.
- :data:`MixtureType` — ``Literal`` of supported type strings.
- :data:`MIXTURE_REGISTRY` — type-string to class/metadata mapping.

Example
-------
>>> from dl_techniques.layers.mixtures import create_mixture_layer
>>> layer = create_mixture_layer('gmm', n_components=8)
"""

from .radial_basis_function import RBFLayer
from .kmeans import KMeansLayer
from .gmm import GMMLayer
from .mean_shift import MeanShiftLayer, assign_clusters
from .emeans import EMeansLayer, fit_emeans
from .emeans_ops import resolve_emeans_recipe
from .factory import (
    MixtureType,
    MIXTURE_REGISTRY,
    create_mixture_layer,
    create_mixture_from_config,
    get_mixture_info,
    validate_mixture_config,
)

__all__ = [
    "RBFLayer",
    "KMeansLayer",
    "GMMLayer",
    "MeanShiftLayer",
    "EMeansLayer",
    "assign_clusters",
    "fit_emeans",
    "resolve_emeans_recipe",
    "MixtureType",
    "MIXTURE_REGISTRY",
    "create_mixture_layer",
    "create_mixture_from_config",
    "get_mixture_info",
    "validate_mixture_config",
]
