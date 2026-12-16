"""
A differentiable Gaussian Mixture Model (GMM) clustering layer for deep networks.

This layer embeds a soft-clustering mechanism based on a Gaussian Mixture Model
directly into a neural network, enabling end-to-end gradient-based training of
the mixture parameters (component means, covariances, mixing weights, and --
under the opt-in low-rank covariance mode -- per-component factor loadings). It
provides a fully differentiable, probabilistic alternative to hard K-means:
instead of assigning each input to a single nearest centroid, it computes
posterior responsibilities under a learned Gaussian mixture.

Architecture and Core Concepts:

Each of the ``K`` components is parameterized by a mean ``mu_k``, a covariance
``Sigma_k``, and a mixing logit. The responsibility (soft assignment) of an
input ``x_i`` to component ``k`` is the posterior probability under the mixture.

The covariance parameterization is selected by ``covariance_type``:

-   ``'diagonal'`` (the default): ``Sigma_k = diag(var_k)``, with the variances
    stored in log-space for positivity. Components have axis-aligned elliptical
    receptive fields and cannot represent correlated features.
-   ``'low_rank'``: the low-rank-plus-diagonal **factor-analysis** form
    ``Sigma_k = diag(d_k) + U_k U_k^T``, adding a ``covariance_factors`` weight
    ``U_k`` of shape ``(K, D, R)``. The residual diagonal ``d_k`` is free
    per-dimension, which is what makes this factor analysis and **not**
    probabilistic PCA -- PPCA is the constrained special case
    ``d_k = sigma_k^2 * 1``, which this layer neither enforces nor reaches.
    Only this mode can represent correlated features, giving each component a
    *rotated* (not axis-aligned) elliptical receptive field. Densities are
    evaluated via the matrix determinant lemma and the Woodbury identity, so no
    ``(D, D)`` matrix is ever materialized. See the ``GMMLayer`` class docstring
    for the full parameter contract and the ``_log_gaussian_density_low_rank``
    docstring for the derivation.

Key mechanisms include:

1.  **Probabilistic Soft Assignments (E-step):** The layer evaluates the
    Gaussian log-density of each input under every component, adds the log
    mixing weights, and normalizes via a (temperature-scaled) softmax to obtain
    responsibilities. This is the exact GMM posterior at ``temperature=1`` and
    is differentiable with respect to all mixture parameters.

2.  **Fully Differentiable Parameters:** Means, log-variances, mixing logits and
    (under ``covariance_type='low_rank'``) factor loadings are standard
    trainable weights optimized by the host model's optimizer through the main
    loss together with the responsibilities. There is no non-differentiable hard
    re-estimation step.

3.  **Isometric-Kernel Regularization:** To counteract degenerate, highly
    anisotropic components and to encourage well-conditioned, spherical
    (isometric) Gaussian kernels, an auxiliary loss penalizes the dispersion of
    each component's per-dimension log-variances around their per-component mean.
    Under ``covariance_type='diagonal'`` this pushes the whole covariance toward
    an isotropic form ``Sigma_k = sigma_k^2 * I``, under which the Mahalanobis
    metric reduces to a scaled Euclidean (isometric) metric. Under
    ``covariance_type='low_rank'`` the loss body is unchanged and therefore acts
    on the **residual diagonal** ``d_k`` only -- the total covariance's
    anisotropy, which ``U_k U_k^T`` carries, is deliberately not regularized.

Mathematical Foundation:

    The diagonal-Gaussian log-density of ``x_i`` under component ``k`` is
    (``covariance_type='diagonal'``; see ``_log_gaussian_density_low_rank`` for
    the low-rank form):
    ``log N(x_i | mu_k, Sigma_k) =
        -0.5 * ( sum_d (x_id - mu_kd)^2 / var_kd + sum_d log var_kd + D log(2*pi) )``

    The responsibility is the temperature-scaled posterior:
    ``r_ik = softmax_k( (log pi_k + log N(x_i | mu_k, Sigma_k)) / tau )``

    The isometric-kernel regularization term is:
    ``L_iso = lambda * mean_k mean_d ( log var_kd - mean_d' log var_kd' )^2``

References:

    -   Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*,
        Chapter 9 (Mixture Models and EM).
    -   The end-to-end learning of a probabilistic codebook is related to
        methods such as Vector-Quantized / Gaussian-Mixture Variational
        Autoencoders (van den Oord, A., et al., 2017; Dilokthanakul, N., et al.,
        2016).
    -   Penalizing anisotropy to promote spherical, well-conditioned components
        is a diversity/conditioning regularizer used to avoid covariance collapse
        in deep mixture models.
"""

import keras
import numpy as np
from typing import Optional, Union, Literal, Any, Tuple, Dict, ClassVar, FrozenSet, get_args

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from ...constraints.sphere_constraint import SphereConstraint
from ...initializers.square_root_simplex_initializer import SquareRootSimplexInitializer
from ...utils.logger import logger
from ...utils.tensors import resolve_training_factor
from ...utils.weight_parameterization import WeightParameterizationTag
from ..activations.square_root_simplex import log_square_root_simplex, square_root_simplex
from ...utils.validation import (
    non_negative_float,
    one_of,
    positive_float,
    positive_int,
)
from .base import (
    Axis,
    BaseMixtureLayer,
    OutputMode,
    _RESET_PROTOTYPE_SCALE,
    _check_with_core,
    _coerce_cluster_axis,
    announce_once,
    resolve_initializer_arg,
    resolve_prototype_initializer,
)
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

# ``CovarianceType`` is GMM-only; ``OutputMode`` / ``Axis`` come from ``base.py``.
CovarianceType = Literal['diagonal', 'low_rank']
MixtureParameterization = Literal['softmax', 'square_root']

# DECISION plan-2026-07-21T083606-47dc4421/D-003: upper bound on effective variance
# (R1). exp(log_variances) is otherwise unbounded above; a large log_variance
# (log_var > ~88.7 in float32) overflows exp() to inf, which propagates to inf log_det
# and 0 mahalanobis -> log_density = -inf -> softmax over all -inf = NaN. 1e6 is far
# above any realistic normalized-feature variance yet far below the float32 ceiling
# (~3.4e38), so it never binds in practice but caps the pathological tail. Not a config
# param on purpose: adding one would break get_config parity for a defensive guard.
#
# The bound is applied to the EXPONENT as well (`_LOG_VARIANCE_CEILING`), because
# clipping the RESULT alone leaves the gradient NaN: for log_var > 88.7 exp is inf, the
# clip's gradient is 0 and exp's local gradient is inf, so their product is NaN and one
# optimizer step poisons `log_variances` (measured: one NaN in d/d log_variances with
# one entry set to 100.0, against a finite forward pass). Clamping the exponent keeps
# exp's local gradient finite; exp(log(1e6)) in float32 is 1000000.1875, so the outer
# clip still returns exactly 1e6 and every forward value is bit-identical.
_VARIANCE_CEILING = 1e6

_LOG_VARIANCE_CEILING = float(np.log(_VARIANCE_CEILING))


def _deterministic_initializer_value(initializer: Any) -> Optional[float]:
    """The single value a deterministic initializer fills a weight with, else ``None``.

    Used only to answer "does this layer START inside the variance clip's dead zone?"
    when the built weight cannot be read (a ``tf.function`` trace). A random
    initializer returns ``None``: re-drawing it to compute a warning would be a second
    draw, and the warning is not worth a side effect.

    :param initializer: A resolved initializer instance.
    :type initializer: Any
    :return: The constant it writes, or ``None`` when the initializer is not constant.
    :rtype: Optional[float]
    """
    if isinstance(initializer, keras.initializers.Constant):
        try:
            return float(initializer.value)
        except (TypeError, ValueError):
            return None
    if isinstance(initializer, keras.initializers.Zeros):
        return 0.0
    if isinstance(initializer, keras.initializers.Ones):
        return 1.0
    return None

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.mixtures.gmm")
class GMMLayer(WeightParameterizationTag, BaseMixtureLayer):
    """Differentiable Gaussian Mixture Model layer with isometric-kernel regularization.

    This layer implements a fully differentiable soft-clustering mechanism based on
    a mixture of ``K`` diagonal Gaussians. For each input it computes posterior
    responsibilities ``r_ik = softmax_k((log pi_k + log N(x_i | mu_k, Sigma_k)) / tau)``
    where ``Sigma_k = diag(var_k)``. Means, log-variances, and mixing logits are
    trainable weights optimized end-to-end. An auxiliary isometric-kernel loss
    penalizes per-component anisotropy, driving each covariance toward an isotropic
    (spherical) form ``Sigma_k = sigma_k^2 * I``.

    **Architecture Overview:**

    .. code-block:: text

        ┌─────────────────────────────────────┐
        │   Input (arbitrary shape)           │
        │   Cast to variable_dtype (float32)  │
        └────────────────┬────────────────────┘
                         │
                         ▼
        ┌─────────────────────────────────────┐
        │  Reshape for clustering             │
        │  (flatten cluster_axis dims)        │
        └────────────────┬────────────────────┘
                         │
                         ▼
        ┌─────────────────────────────────────┐
        │  Diagonal-Gaussian log-densities    │
        │  log N(x | mu_k, Sigma_k)           │
        └────────────────┬────────────────────┘
                         │
                         ▼
        ┌─────────────────────────────────────┐
        │  Responsibilities:                  │
        │  softmax((log pi + log N) / tau)    │
        └────────┬──────────────┬─────────────┘
                 │              │ (training only)
                 │              ▼
                 │    ┌──────────────────────┐
                 │    │  add_loss:           │
                 │    │  isometric reg.      │
                 │    └──────────────────────┘
                 │
                 ▼
        ┌─────────────────────────────────────┐
        │  Compute output                     │
        │  (assignments or mixture)           │
        └────────────────┬────────────────────┘
                         │
                         ▼
        ┌─────────────────────────────────────┐
        │  Reshape output                     │
        │  Cast to compute_dtype              │
        └────────────────┬────────────────────┘
                         │
                         ▼
        ┌─────────────────────────────────────┐
        │  Output: assignments or mixture     │
        └─────────────────────────────────────┘

    *Masks are ignored.* The layer declares no ``supports_masking`` and no
    ``compute_mask``, and nothing in the package does, so padded positions are scored
    by the density and folded into the responsibilities like real observations. Strip
    padding before this layer.

    :param n_components: Number of mixture components (K). Must be positive.
    :type n_components: int
    :param temperature: Softmax temperature for responsibilities. ``1.0`` yields
        the exact GMM posterior; lower values sharpen assignments. Must be positive.
        Defaults to 1.0.
    :type temperature: float
    :param isometric_regularizer_strength: Weight ``lambda`` of the isometric-kernel
        loss penalizing per-component log-variance dispersion. Must be non-negative.
        Defaults to 0.01.
    :type isometric_regularizer_strength: float
    :param variance_floor: Lower bound applied to component variances for numerical
        stability. Must be positive. Defaults to 1e-3.
    :type variance_floor: float
    :param output_mode: Output type: ``'assignments'`` for responsibilities or
        ``'mixture'`` for reconstructed inputs using component means. Defaults to
        ``'assignments'``.

        Under ``covariance_type='low_rank'``, ``'mixture'`` still reconstructs as
        ``responsibilities @ means`` — the factor loadings ``U_k`` never enter the
        reconstruction directly, and influence the output only through the
        responsibilities they help compute. Expect no extra reconstruction fidelity
        from the low-rank factors in this mode.
    :type output_mode: str
    :param cluster_axis: Axis or axes to perform clustering on. Negative values are
        supported. Defaults to -1.
    :type cluster_axis: Union[int, List[int]]
    :param mean_initializer: Initializer for component means. Supports
        ``'orthonormal'``. Defaults to ``'orthonormal'``.
    :type mean_initializer: Union[str, keras.initializers.Initializer]
    :param log_variance_initializer: Initializer for per-dimension log-variances.
        Defaults to ``'zeros'`` (unit variance).
    :type log_variance_initializer: Union[str, keras.initializers.Initializer]
    :param mean_regularizer: Optional regularizer for component means. Live: ``means``
        are trainable, so the penalty is collected into ``layer.losses``. Contrast
        ``KMeansLayer.centroid_regularizer``, which is inert — its centroids are
        ``trainable=False`` and Keras regularizes trainable weights only.
        Defaults to None.
    :type mean_regularizer: Optional[keras.regularizers.Regularizer]
    :param random_seed: Random seed for initialization. Defaults to None.
    :type random_seed: Optional[int]
    :param covariance_type: Covariance parameterization. ``'diagonal'`` (the default)
        uses ``Sigma_k = diag(var_k)``, exactly as before. ``'low_rank'`` uses the
        low-rank-plus-diagonal **factor-analysis** form
        ``Sigma_k = diag(var_k) + U_k U_k^T``, where ``U_k`` is the additional
        ``covariance_factors`` weight of shape ``(K, D, covariance_rank)``. Only
        ``'low_rank'`` can represent correlated features. Note the diagonal
        ``var_k`` is free per-dimension, which is what makes this factor analysis
        rather than probabilistic PCA (PPCA is the constrained special case
        ``var_k = sigma_k^2 * 1``, which this layer does not enforce).
    :type covariance_type: str
    :param covariance_rank: Rank ``R`` of the low-rank factor ``U_k``. Must be a
        positive integer. Ignored (but still serialized) when
        ``covariance_type='diagonal'``. Defaults to 1.
    :type covariance_rank: int
    :param factor_initializer: Initializer for the low-rank factor ``U_k``. Defaults
        to ``'glorot_uniform'``. Note that ``'zeros'`` makes ``U_k`` a dead weight:
        the Woodbury correction is quadratic in ``U_k`` near zero, so its gradient
        vanishes identically at ``U_k = 0``.
    :type factor_initializer: Union[str, keras.initializers.Initializer]
    :param mixture_parameterization: How the mixing weights ``pi`` are stored.
        ``'softmax'`` (the default) stores logits. ``'square_root'`` stores square-root
        simplex coordinates ``u`` with ``pi = u**2 / sum(u**2)``: the attribute is still
        ``mixture_logits``, the variable is named ``mixture_coordinates``. Both start at
        uniform ``pi``. A weights file saved under one value is refused by the other.
    :type mixture_parameterization: str
    :param mixture_coordinate_radius: L2 norm of the coordinates under ``'square_root'``,
        restored after each optimizer step; finite and positive. It acts as the learning
        rate of the mixing weights: under Adam, radius ``r`` at learning rate ``lr``
        behaves as radius 2 at ``lr * 2 / r``. Not read under ``'softmax'``, where any
        value but the default is refused. Defaults to 2.0.
    :type mixture_coordinate_radius: float
    :param kwargs: Additional keyword arguments for the Layer base class.

    :raises ValueError: If n_components is not positive.
    :raises ValueError: If temperature is not positive.
    :raises ValueError: If isometric_regularizer_strength is negative.
    :raises ValueError: If variance_floor is not positive.
    :raises ValueError: If output_mode is not ``'assignments'`` or ``'mixture'``.
    :raises ValueError: If covariance_type is not ``'diagonal'`` or ``'low_rank'``.
    :raises ValueError: If covariance_rank is not a positive integer.
    :raises ValueError: If mixture_parameterization is not ``'softmax'`` or
        ``'square_root'``, if mixture_coordinate_radius is not finite and positive, or
        if it is set to anything but 2.0 under ``'softmax'``.
    """

    parameterization_attribute = "mixture_parameterization"

    #: Legal ``output_mode`` values, declared once on the owning class.
    #: ``factory.validate_mixture_config`` reads it off ``MIXTURE_REGISTRY[type]['class']``.
    VALID_OUTPUT_MODES: ClassVar[FrozenSet[str]] = frozenset({'assignments', 'mixture'})

    def __init__(
        self,
        n_components: int,
        temperature: float = 1.0,
        isometric_regularizer_strength: float = 0.01,
        variance_floor: float = 1e-3,
        output_mode: OutputMode = 'assignments',
        cluster_axis: Axis = -1,
        mean_initializer: Union[str, keras.initializers.Initializer] = 'orthonormal',
        log_variance_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
        mean_regularizer: Optional[keras.regularizers.Regularizer] = None,
        random_seed: Optional[int] = None,
        covariance_type: CovarianceType = 'diagonal',
        covariance_rank: int = 1,
        factor_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
        mixture_parameterization: MixtureParameterization = 'softmax',
        mixture_coordinate_radius: float = 2.0,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        # One validation rule for the constructor AND the factory; see
        # `validate_config`. It returns the coerced values, so a numpy count or a
        # numpy float is stored as a builtin int / float and `get_config()` stays
        # JSON-safe.
        validated = self.validate_config(
            n_components=n_components,
            temperature=temperature,
            isometric_regularizer_strength=isometric_regularizer_strength,
            variance_floor=variance_floor,
            output_mode=output_mode,
            covariance_type=covariance_type,
            covariance_rank=covariance_rank,
            cluster_axis=cluster_axis,
            mixture_parameterization=mixture_parameterization,
            mixture_coordinate_radius=mixture_coordinate_radius,
        )

        self.mixture_parameterization = validated['mixture_parameterization']
        self.mixture_coordinate_radius = validated['mixture_coordinate_radius']
        self.n_components = validated['n_components']
        self.temperature = validated['temperature']
        self.isometric_regularizer_strength = validated['isometric_regularizer_strength']
        self.variance_floor = validated['variance_floor']
        self.output_mode = validated['output_mode']
        self.covariance_type = validated['covariance_type']
        self.covariance_rank = validated['covariance_rank']
        self._init_cluster_axis(validated['cluster_axis'])
        self.mean_initializer = resolve_initializer_arg(mean_initializer)
        self.log_variance_initializer = keras.initializers.get(log_variance_initializer)
        self.factor_initializer = keras.initializers.get(factor_initializer)
        self.mean_regularizer = keras.regularizers.get(mean_regularizer)
        self.random_seed = random_seed

        # DECISION plan-2026-07-20T141712-e03557c8/D-002: announce the reframed regularizer
        # semantics instead of silently changing a default. Do NOT "fix" this by making
        # isometric_regularizer_strength default to 0.0 when covariance_type is non-
        # diagonal -- deriving one kwarg's default from another kwarg's VALUE is the
        # exact untraceable-bug shape rejected as Option C. Severity is info, not
        # warning: under the factor-analysis reading (Sigma = diag(d) + U U^T) the
        # combination is legitimate -- the diagonal/low-rank split is non-identifiable,
        # so penalizing the diagonal's anisotropy pushes anisotropy into U, where the
        # model can represent it. Warning here would cry wolf on a default-valued config.
        if self.covariance_type != 'diagonal' and self.isometric_regularizer_strength > 0:
            announce_once(
                "gmm.low_rank_isometric_regularizer_reads_the_diagonal",
                f"GMMLayer: covariance_type='{self.covariance_type}' with "
                f"isometric_regularizer_strength={self.isometric_regularizer_strength} > 0. "
                "The isometric-kernel regularizer reads log_variances only, so under a "
                "non-diagonal covariance it regularizes the RESIDUAL DIAGONAL toward "
                "isotropy, NOT the total covariance -- the low-rank factor stays free to "
                "carry anisotropy. Under the factor-analysis structure "
                "Sigma = diag(d) + U U^T the diagonal/low-rank split is non-identifiable, "
                "so this pushes anisotropy into U by construction rather than removing it. "
                "Pass isometric_regularizer_strength=0.0 to disable it entirely.",
                level="info",
            )

        # Weight placeholders; the weights themselves are created in build().
        # R6: input_rank/feature_dims/non_feature_dims/original_shape are set by
        # BaseMixtureLayer.__init__ (called via super() above) — not re-declared here.
        self.means: Optional[keras.Variable] = None
        self.log_variances: Optional[keras.Variable] = None
        self.mixture_logits: Optional[keras.Variable] = None
        self.covariance_factors: Optional[keras.Variable] = None

    @classmethod
    def validate_config(cls, **kwargs: Any) -> Dict[str, Any]:
        """Validate the constructor arguments that are given, and return them coerced.

        The single source of this layer's argument checks. ``__init__`` calls it with
        every named argument; ``factory.validate_mixture_config`` calls it with the
        keys a caller passed, so the constructor and the factory cannot disagree. It
        validates ONLY the keys present in ``kwargs``.

        The VALUE contract is shared with the rest of the library through
        ``utils.validation``: ``bool`` is refused for every numeric argument, any
        ``numbers.Integral`` / ``numbers.Real`` is accepted and coerced to a builtin
        ``int`` / ``float``, and NaN and infinity are refused. The MESSAGE keeps this
        layer's wording, prefixed with the owner.

        :param kwargs: Any subset of the constructor's validated arguments.
        :type kwargs: Any
        :return: The coerced values, keyed by argument name.
        :rtype: Dict[str, Any]
        :raises ValueError: If any given argument is invalid.
        """
        owner = "GMMLayer"
        validated: Dict[str, Any] = {}

        if "n_components" in kwargs:
            validated["n_components"] = _check_with_core(
                kwargs["n_components"], "n_components", owner, positive_int,
                "must be a positive integer",
            )
        if "temperature" in kwargs:
            validated["temperature"] = _check_with_core(
                kwargs["temperature"], "temperature", owner, positive_float,
                "must be positive",
            )
        if "isometric_regularizer_strength" in kwargs:
            validated["isometric_regularizer_strength"] = _check_with_core(
                kwargs["isometric_regularizer_strength"],
                "isometric_regularizer_strength", owner,
                non_negative_float, "must be non-negative",
            )
        if "variance_floor" in kwargs:
            validated["variance_floor"] = _check_with_core(
                kwargs["variance_floor"], "variance_floor", owner, positive_float,
                "must be positive",
            )
        if "output_mode" in kwargs:
            # DECISION plan-2026-08-26T061816-c515641a/D-012: the legal set is read off
            # THIS class, never from a shared literal.
            validated["output_mode"] = one_of(
                kwargs["output_mode"], "output_mode", owner,
                legal=cls.VALID_OUTPUT_MODES,
            )
        if "covariance_type" in kwargs:
            validated["covariance_type"] = one_of(
                kwargs["covariance_type"], "covariance_type", owner,
                legal=get_args(CovarianceType),
            )
        if "covariance_rank" in kwargs:
            validated["covariance_rank"] = _check_with_core(
                kwargs["covariance_rank"], "covariance_rank", owner, positive_int,
                "must be a positive integer",
            )
        if "cluster_axis" in kwargs:
            validated["cluster_axis"] = _coerce_cluster_axis(kwargs["cluster_axis"])
        if "mixture_parameterization" in kwargs:
            validated["mixture_parameterization"] = one_of(
                kwargs["mixture_parameterization"], "mixture_parameterization", owner,
                legal=get_args(MixtureParameterization),
            )
        if "mixture_coordinate_radius" in kwargs:
            radius = _check_with_core(
                kwargs["mixture_coordinate_radius"], "mixture_coordinate_radius", owner,
                positive_float, "must be positive",
            )
            # An absent key is the constructor default, so the factory refuses it too.
            if kwargs.get("mixture_parameterization", "softmax") == "softmax" and radius != 2.0:
                raise ValueError(
                    f"{owner}: mixture_coordinate_radius={radius} is not read under "
                    "mixture_parameterization='softmax'. Pass "
                    "mixture_parameterization='square_root' or leave the radius at 2.0."
                )
            validated["mixture_coordinate_radius"] = radius

        return validated

    # DECISION plan-2026-07-20T141712-e03557c8/D-007: this property is a pure NAMING seam
    # (self.n_components vs KMeansLayer's self.n_clusters), not a semantic merge. Do NOT
    # rename it to a shared public attribute -- that would break get_config() keys, the
    # registry params, and the byte-unchanged __init__ signature requirement (I2/A5).
    @property
    def _n_prototypes(self) -> int:
        """Prototype count seam read by ``_ClusterAxisMixin`` (see BaseMixtureLayer).

        :return: Number of mixture components.
        :rtype: int
        """
        return self.n_components

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the layer weights.

        :param input_shape: Shape of input tensor as tuple.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If input shape is invalid or incompatible with cluster_axis.
        """
        if len(input_shape) < 2:
            raise ValueError(
                f"Input shape must have at least 2 dimensions, got {len(input_shape)}"
            )

        self.input_rank = len(input_shape)
        self.original_shape = list(input_shape)

        self._setup_cluster_axes()
        self.feature_dims = self._compute_feature_dims(input_shape)
        self.non_feature_dims = self._compute_non_feature_dims()

        # B-13: declare what this layer accepts, so a call with a different cluster-axis
        # size is reported against the LAYER instead of failing deep inside an op. Only
        # the cluster axes are pinned; the batch and every non-feature axis stay free.
        self.input_spec = keras.layers.InputSpec(
            ndim=self.input_rank,
            axes={axis: input_shape[axis] for axis in self.cluster_axis},
        )

        self._initialize_means()

        # Per-dimension log-variances (diagonal covariance, log-space).
        self.log_variances = self.add_weight(
            name="log_variances",
            shape=(self.n_components, self.feature_dims),
            initializer=self.log_variance_initializer,
            trainable=True,
            dtype=self.dtype,
            autocast=False  # mixed-precision: keep float32 for the density math
        )

        # B-09: a log-variance at or below log(variance_floor) starts the parameter
        # INSIDE the clip's saturated branch, where the gradient is exactly zero from
        # both the density and the isometric loss, so the entry can never recover.
        # Warn at build rather than silently accept a dead weight.
        at_floor = self._initial_log_variances_at_floor()
        if at_floor:
            logger.warning(
                f"GMMLayer: {at_floor} of "
                f"{self.n_components * self.feature_dims} initial log-variances sit at "
                f"or below log(variance_floor)={float(np.log(self.variance_floor)):.6g}. "
                f"The variance clip is saturated there and passes exactly zero gradient "
                f"to log_variances, so those entries can never recover. Start "
                f"log_variances above the floor or lower variance_floor."
            )

        # Zero logits, and the coordinates of zero logits: both start at a uniform mixture.
        # The attribute is `mixture_logits` in both modes (D-006 of plan-2026-12-16T123229-904e59a9).
        name, initializer, constraint = "mixture_logits", "zeros", None
        if self.mixture_parameterization == 'square_root':
            name = "mixture_coordinates"
            initializer = SquareRootSimplexInitializer(radius=self.mixture_coordinate_radius)
            constraint = SphereConstraint(self.mixture_coordinate_radius)
        self.mixture_logits = self.add_weight(
            name=name,
            shape=(self.n_components,),
            initializer=initializer,
            constraint=constraint,
            trainable=True,
            dtype=self.dtype,
            autocast=False  # mixed-precision: keep float32 for the density math
        )

        # Low-rank covariance factor U_k, created ONLY for covariance_type='low_rank'.
        # Under 'diagonal' the weight must not exist at all, so existing checkpoints
        # and weight counts stay byte-compatible (invariant I1).
        if self.covariance_type == 'low_rank':
            if self.covariance_rank >= self.feature_dims:
                logger.warning(
                    f"covariance_rank ({self.covariance_rank}) >= feature_dims "
                    f"({self.feature_dims}); the low-rank parameterization is still valid "
                    "but no longer economical -- it costs more parameters than a dense "
                    "covariance would."
                )
            self.covariance_factors = self.add_weight(
                name="covariance_factors",
                shape=(self.n_components, self.feature_dims, self.covariance_rank),
                initializer=self.factor_initializer,
                trainable=True,
                dtype=self.dtype,
                autocast=False  # mixed-precision: matrix solves are MORE fp16-fragile
            )

        super().build(input_shape)

    def _initialize_means(self) -> None:
        """Initialize component-mean variables with the appropriate initializer."""
        initializer = resolve_prototype_initializer(
            self.mean_initializer,
            count=self.n_components,
            count_name='n_components',
            feature_dims=self.feature_dims,
            seed=self.random_seed,
        )

        # autocast=False / explicit dtype: see BaseMixtureLayer's mixed-precision contract.
        self.means = self.add_weight(
            name="means",
            shape=(self.n_components, self.feature_dims),
            initializer=initializer,
            regularizer=self.mean_regularizer,
            trainable=True,
            dtype=self.dtype,
            autocast=False
        )

    def _initial_log_variances_at_floor(self) -> int:
        """How many initial log-variances sit at or below ``log(variance_floor)``.

        Reads the freshly created weight when it can be materialised (an eager
        ``build()``). Inside a ``tf.function`` trace a ``Variable`` cannot be converted
        to numpy, so the check falls back to the initializer's own value for the
        deterministic initializers that can actually start below the floor
        (``Constant``, ``Zeros``, ``Ones``); a random initializer is never re-drawn just
        to compute a warning, because a second draw is a second draw.

        :return: The number of entries at or below the floor; 0 when it cannot be known.
        :rtype: int
        """
        log_floor = float(np.log(self.variance_floor))
        try:
            values = np.asarray(keras.ops.convert_to_numpy(self.log_variances))
        except Exception:  # graph mode: no numpy view of the variable
            constant = _deterministic_initializer_value(self.log_variance_initializer)
            if constant is None:
                return 0
            values = np.full(
                (self.n_components, self.feature_dims), constant, dtype="float32"
            )
        return int(np.sum(values <= log_floor))

    def _effective_variances(self) -> keras.KerasTensor:
        """Compute floored-and-ceiled component variances from log-variance parameters.

        The variance is bounded BELOW by ``variance_floor`` and ABOVE by
        ``_VARIANCE_CEILING`` (R1, D-003) so ``exp(log_variances)`` cannot overflow to
        ``inf`` and produce ``NaN`` responsibilities on a pathological trajectory. The
        exponent is clamped at ``_LOG_VARIANCE_CEILING`` BEFORE the ``exp``, so the
        backward pass stays finite as well: an unclamped ``exp`` of a value above 88.7
        is ``inf`` and ``inf * 0`` (the clip's saturated gradient) is NaN.

        :return: Variance tensor of shape ``(n_components, feature_dims)``.
        :rtype: keras.KerasTensor
        """
        return keras.ops.clip(
            keras.ops.exp(
                keras.ops.minimum(self.log_variances, _LOG_VARIANCE_CEILING)
            ),
            self.variance_floor,
            _VARIANCE_CEILING
        )

    def _log_effective_variances(
        self, variances: Optional[keras.KerasTensor] = None
    ) -> keras.KerasTensor:
        """Log of the floored-and-ceiled component variances (R7).

        Single source for ``log(_effective_variances())``, shared by the diagonal
        density and the isometric-kernel regularization loss.

        :param variances: Already-computed :meth:`_effective_variances` output. ``call``
            computes it once and passes it down, so the value is not recomputed for the
            density and again for the isometric loss; ``None`` computes it here.
        :type variances: Optional[keras.KerasTensor]
        :return: Log-variance tensor of shape ``(n_components, feature_dims)``.
        :rtype: keras.KerasTensor
        """
        if variances is None:
            variances = self._effective_variances()
        return keras.ops.log(variances)

    def _assemble_log_density(
        self,
        mahalanobis: keras.KerasTensor,
        log_det: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Combine a Mahalanobis term and a log-determinant into a Gaussian log-density.

        Shared by both covariance parameterizations, which differ only in HOW the two
        inputs are computed -- the final assembly and the ``D log(2*pi)`` normalization
        constant are identical for any ``Sigma``.

        :param mahalanobis: Quadratic form ``(x-mu)^T Sigma^-1 (x-mu)``, shape
            ``(batch, n_components)``.
        :type mahalanobis: keras.KerasTensor
        :param log_det: Per-component ``log det(Sigma_k)``, shape ``(n_components,)``.
        :type log_det: keras.KerasTensor
        :return: Log-density tensor of shape ``(batch, n_components)``.
        :rtype: keras.KerasTensor
        """
        # Normalization constant D * log(2*pi)
        norm_const = float(self.feature_dims) * float(np.log(2.0 * np.pi))

        # log N(x | mu, Sigma) = -0.5 * (mahalanobis + log_det + D log(2*pi))
        return -0.5 * (mahalanobis + keras.ops.expand_dims(log_det, axis=0) + norm_const)

    def _log_gaussian_density(
        self,
        inputs: keras.KerasTensor,
        variances: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        """Compute Gaussian log-densities of inputs under each component.

        Dispatches on ``self.covariance_type``, a plain Python string fixed at
        construction time. This is a trace-time branch on configuration, not a branch
        on a tensor VALUE, so it is graph-safe.

        :param inputs: Input tensor of shape ``(batch, features)``.
        :type inputs: keras.KerasTensor
        :param variances: Already-computed :meth:`_effective_variances` output, or
            ``None`` to compute it here.
        :type variances: Optional[keras.KerasTensor]
        :return: Log-density tensor of shape ``(batch, n_components)``.
        :rtype: keras.KerasTensor
        """
        if self.covariance_type == 'low_rank':
            return self._log_gaussian_density_low_rank(inputs, variances)
        return self._log_gaussian_density_diagonal(inputs, variances)

    def _log_gaussian_density_diagonal(
        self,
        inputs: keras.KerasTensor,
        variances: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        """Compute diagonal-Gaussian log-densities of inputs under each component.

        :param inputs: Input tensor of shape ``(batch, features)``.
        :type inputs: keras.KerasTensor
        :param variances: Already-computed :meth:`_effective_variances` output, or
            ``None`` to compute it here.
        :type variances: Optional[keras.KerasTensor]
        :return: Log-density tensor of shape ``(batch, n_components)``.
        :rtype: keras.KerasTensor
        """
        # Floored/ceiled variances and matching log-determinant term (R7: log via helper)
        if variances is None:
            variances = self._effective_variances()  # (n_components, features)
        log_variances = self._log_effective_variances(variances)  # (n_components, features)

        # Broadcast: (batch, 1, features) against (1, n_components, features)
        expanded_inputs = keras.ops.expand_dims(inputs, axis=1)
        expanded_means = keras.ops.expand_dims(self.means, axis=0)
        expanded_variances = keras.ops.expand_dims(variances, axis=0)

        # Mahalanobis term: sum_d (x - mu)^2 / var  ->  (batch, n_components)
        squared_diff = keras.ops.square(expanded_inputs - expanded_means)
        mahalanobis = keras.ops.sum(squared_diff / expanded_variances, axis=-1)

        # Log-determinant term: sum_d log var  ->  (n_components,)
        log_det = keras.ops.sum(log_variances, axis=-1)

        return self._assemble_log_density(mahalanobis, log_det)

    def _log_gaussian_density_low_rank(
        self,
        inputs: keras.KerasTensor,
        variances: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        """Compute low-rank-plus-diagonal Gaussian log-densities under each component.

        Implements the factor-analysis covariance ``Sigma_k = diag(d_k) + U_k U_k^T``
        (``d_k`` free per-dimension, NOT the isotropic PPCA special case
        ``d_k = sigma_k^2 * 1``) via the matrix determinant
        lemma and the Woodbury identity, so nothing of size ``(D, D)`` is ever
        materialized. With ``M_k = I_R + U_k^T diag(1/d_k) U_k`` (the ``(R, R)``
        capacitance matrix):

        - ``log det(Sigma_k) = sum_d log d_kd + log det(M_k)``
        - ``(x-mu)^T Sigma_k^-1 (x-mu) = z^T (x-mu) - ||M_k^-1/2 U_k^T z||^2``,
          where ``z = (x-mu) / d_k``.

        # DECISION plan-2026-07-20T141712-e03557c8/D-003: derive BOTH quantities from a single
        # keras.ops.cholesky(M_k). Do NOT switch this to keras.ops.slogdet: (a) slogdet's
        # `sign` output silently yields a plausible-but-wrong log-density if Sigma is ever
        # non-PD, and (b) its batching over a leading axis works empirically here while its
        # own docstring says the input "must be 2D and square" -- an undocumented behavior.
        # Cholesky is safe by construction: variance_floor keeps d_k > 0, so
        # M_k = I + PSD is always PD (invariant I6) and the sign question cannot arise.
        # The correct symbol is keras.ops.linalg.solve_triangular; a top-level
        # keras.ops.triangular_solve does NOT exist.
        # Its batched RHS convention -- a (K,R,R) factor against a (K,R,B) right-hand side
        # with a LEADING batch axis -- is why `w` is transposed to (K,R,B) and back. That
        # convention was the one unverified claim in the plan (assumption A2) and was
        # confirmed empirically before this code was written; a wrong convention would NOT
        # raise, it would silently return a wrong density. The dense-oracle test
        # (test_low_rank_matches_dense_reference) is the standing guard on it -- if that
        # test ever fails, do NOT loosen its tolerance.

        :param inputs: Input tensor of shape ``(batch, features)``.
        :type inputs: keras.KerasTensor
        :param variances: Already-computed :meth:`_effective_variances` output, or
            ``None`` to compute it here.
        :type variances: Optional[keras.KerasTensor]
        :return: Log-density tensor of shape ``(batch, n_components)``.
        :rtype: keras.KerasTensor
        """
        ops = keras.ops

        if variances is None:
            variances = self._effective_variances()              # (K, D), floored > 0
        factors = self.covariance_factors                        # (K, D, R)

        # Centered inputs: (batch, 1, D) - (1, K, D)  ->  (batch, K, D)
        diff = ops.expand_dims(inputs, axis=1) - ops.expand_dims(self.means, axis=0)

        # z = diag(1/d) (x - mu)  ->  (batch, K, D)
        z = diff / ops.expand_dims(variances, axis=0)

        # Diagonal part of the quadratic form: (x-mu)^T diag(1/d) (x-mu)  ->  (batch, K)
        diagonal_quadratic = ops.sum(z * diff, axis=-1)

        # Capacitance matrix M = I_R + U^T diag(1/d) U  ->  (K, R, R). Always PD.
        scaled_factors = factors / ops.expand_dims(variances, axis=-1)   # (K, D, R)
        capacitance = ops.eye(
            self.covariance_rank, dtype=self.variable_dtype
        ) + ops.matmul(ops.transpose(factors, (0, 2, 1)), scaled_factors)

        # Single factorization serving BOTH the log-determinant and the quadratic form.
        cholesky_factor = ops.cholesky(capacitance)               # (K, R, R), lower

        # Woodbury correction: w = U^T z  ->  (batch, K, R)
        projected = ops.einsum('bkd,kdr->bkr', z, factors)

        # solve_triangular wants a leading batch axis on BOTH operands: (K,R,R) vs (K,R,B).
        solved = ops.linalg.solve_triangular(
            cholesky_factor, ops.transpose(projected, (1, 2, 0)), lower=True
        )                                                          # (K, R, batch)
        correction = ops.transpose(ops.sum(ops.square(solved), axis=1))   # (batch, K)

        mahalanobis = diagonal_quadratic - correction              # (batch, K)

        # log det(Sigma) = sum_d log d + 2 * sum_r log L_rr  ->  (K,)
        log_det = ops.sum(ops.log(variances), axis=-1) + 2.0 * ops.sum(
            ops.log(ops.diagonal(cholesky_factor, axis1=-2, axis2=-1)), axis=-1
        )

        return self._assemble_log_density(mahalanobis, log_det)

    def _log_mixing_weights(self) -> keras.KerasTensor:
        """Log mixing weights under the layer's parameterization.

        :return: Log-probability tensor of shape ``(n_components,)``.
        :rtype: keras.KerasTensor
        """
        if self.mixture_parameterization == 'square_root':
            return log_square_root_simplex(self.mixture_logits)
        return keras.ops.log_softmax(self.mixture_logits, axis=-1)

    def _responsibilities(self, log_density: keras.KerasTensor) -> keras.KerasTensor:
        """Compute temperature-scaled posterior responsibilities.

        :param log_density: Log-density tensor of shape ``(batch, n_components)``.
        :type log_density: keras.KerasTensor
        :return: Responsibility probabilities of shape ``(batch, n_components)``.
        :rtype: keras.KerasTensor
        """
        log_mixing = self._log_mixing_weights()  # (n_components,)

        # Joint log-probability: log pi_k + log N(x | k)  ->  (batch, n_components)
        log_joint = keras.ops.expand_dims(log_mixing, axis=0) + log_density

        # Temperature-scaled posterior (exact GMM E-step at temperature == 1)
        return keras.ops.softmax(log_joint / self.temperature, axis=-1)

    def _isometric_regularization_loss(
        self, variances: Optional[keras.KerasTensor] = None
    ) -> keras.KerasTensor:
        """Compute the isometric-kernel regularization loss.

        Penalizes the per-component dispersion of log-variances across feature
        dimensions. What that dispersion MEASURES depends on ``covariance_type``:

        - **``'diagonal'``** -- ``log_variances`` fully determines ``Sigma_k``, so
          minimizing this loss drives the TOTAL covariance toward an isotropic
          (spherical) form ``Sigma_k = sigma_k^2 * I``.
        - **``'low_rank'``** -- ``Sigma_k = diag(d_k) + U_k U_k^T``, and this loss
          reads ``d_k`` only. It therefore regularizes the RESIDUAL DIAGONAL toward
          isotropy and leaves ``U_k`` free to carry anisotropy. Total-covariance
          anisotropy is NOT regularized under this mode.

        Under ``'low_rank'`` the structure is **factor analysis** -- ``d_k`` is a free
        per-dimension diagonal, not a scalar multiple of the identity. (Probabilistic
        PCA is the constrained special case ``d_k = sigma_k^2 * 1``; this layer cannot
        produce it, because this loss only *softly* penalizes the dispersion of
        ``log d_k`` and never enforces isotropy.) That distinction is what makes the
        regularizer and the low-rank factor complementary **by construction** rather
        than by analogy: in factor analysis the split between the diagonal term and the
        low-rank term is **non-identifiable** -- the same ``Sigma_k`` can be expressed
        with anisotropy residing in either term. Penalizing the diagonal's anisotropy
        therefore does not remove anisotropy from the model; it *relocates* it into
        ``U_k``, which is precisely the term with the capacity to represent it.

        # DECISION plan-2026-07-20T141712-e03557c8/D-002: the loss BODY is deliberately
        # identical under both modes -- only this docstring and the __init__ notice
        # distinguish them. Do NOT "fix" the low-rank case by adding a term over
        # U_k's Gram spectrum (the semantically complete Option B): that needs an
        # eigendecomposition or SVD per component per step, a new numerical-stability
        # surface, and a second coefficient -- a permanent complexity charge levied to
        # solve a problem no caller has. Do NOT instead zero the default strength when
        # covariance_type is non-diagonal (Option C); see the __init__ anchor. Do NOT
        # describe this structure as PPCA (Sigma = sigma^2 I + U U^T) -- that was the
        # original, WRONG justification, corrected at step 6. d_k is free per-dimension,
        # so the family is FACTOR ANALYSIS; PPCA is the isotropic-diagonal special case
        # this layer never reaches, since the loss only softly penalizes dispersion of
        # log d_k at default strength 0.01. The complementarity argument does not rest
        # on the PPCA analogy and survives without it: in factor analysis the
        # diagonal/low-rank split is non-identifiable, so penalizing the diagonal's
        # anisotropy PUSHES anisotropy into U rather than removing it from the model.
        # Complementary by construction, not by resemblance to a related model.
        # NOTE the pre-registered falsification (covariance_factors gradients suppressed
        # >10x versus a strength=0.0 control) is TAUTOLOGICAL and cannot fire: this loss
        # reads log_variances only, so d(iso)/dU is a structural zero. See D-006. The
        # standing check is a regression guard against a future Option-B edit, NOT
        # evidence for this reframe.

        :param variances: Already-computed :meth:`_effective_variances` output, or
            ``None`` to compute it here.
        :type variances: Optional[keras.KerasTensor]
        :return: Scalar regularization loss.
        :rtype: keras.KerasTensor
        """
        log_variances = self._log_effective_variances(variances)  # (n_components, features) (R7)

        # Per-component mean log-variance  ->  (n_components, 1)
        mean_log_variance = keras.ops.mean(log_variances, axis=-1, keepdims=True)

        # Mean squared deviation from the per-component mean (anisotropy measure)
        anisotropy = keras.ops.mean(
            keras.ops.square(log_variances - mean_log_variance)
        )

        return self.isometric_regularizer_strength * anisotropy

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Forward pass performing differentiable GMM soft clustering.

        :param inputs: Input tensor with arbitrary shape.
        :type inputs: keras.KerasTensor
        :param training: Boolean indicating training mode. The isometric-kernel
            regularization loss is registered during training.
        :type training: Optional[bool]
        :return: Output tensor based on output_mode.
        :rtype: keras.KerasTensor
        """
        # Cast in / cast out: see BaseMixtureLayer's mixed-precision contract.
        inputs = keras.ops.cast(inputs, self.variable_dtype)

        reshaped_inputs, leading_dims = self._reshape_for_clustering(inputs)

        # One evaluation of the floored/ceiled variances for the WHOLE call: the
        # density and the isometric loss read the same value, so recomputing it
        # twice more (as the pre-fix helpers did) is pure work. The helpers still
        # accept no argument and compute it themselves.
        variances = self._effective_variances()

        log_density = self._log_gaussian_density(reshaped_inputs, variances)
        responsibilities = self._responsibilities(log_density)

        # DECISION plan_2026-06-14_5e80bd3e/D-001: gate the isometric-kernel loss on a
        # graph-safe training factor so it fires for a symbolic training=True tensor
        # (custom @tf.function loop) and is a zero contribution under symbolic-False,
        # never coercing a tensor to a bool. python-True keeps the exact unmasked
        # add_loss; the symbolic path multiplies by the 0/1 factor, built in
        # variable_dtype per the mixed-precision contract.
        # A FROZEN layer registers no aux loss: with every weight non-trainable the term
        # is a constant that contributes no gradient and only rescales the objective of
        # whatever is being trained around the layer.
        if self.isometric_regularizer_strength > 0 and self.trainable:
            training_factor = resolve_training_factor(training, self.variable_dtype)
            if training_factor is not None:
                loss = self._isometric_regularization_loss(variances)
                self.add_loss(
                    loss if isinstance(training_factor, float)
                    else training_factor * loss
                )

        if self.output_mode == 'assignments':
            output = responsibilities
        else:  # output_mode == 'mixture'
            # Reconstruct inputs as responsibility-weighted component means
            output = keras.ops.matmul(responsibilities, self.means)

        return keras.ops.cast(self._reshape_output(output, leading_dims), self.compute_dtype)

    def get_config(self) -> Dict[str, Any]:
        """Get layer configuration for serialization.

        :return: Dictionary containing all layer configuration parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "n_components": self.n_components,
            "temperature": self.temperature,
            "isometric_regularizer_strength": self.isometric_regularizer_strength,
            "variance_floor": self.variance_floor,
            "output_mode": self.output_mode,
            # DECISION plan_2026-06-14_8c7365d0/D-005: serialize the pre-build axis.
            "cluster_axis": self._cluster_axis_arg,
            "mean_initializer": (
                self.mean_initializer if isinstance(self.mean_initializer, str)
                else keras.initializers.serialize(self.mean_initializer)
            ),
            "log_variance_initializer": keras.initializers.serialize(self.log_variance_initializer),
            "mean_regularizer": keras.regularizers.serialize(self.mean_regularizer),
            "random_seed": self.random_seed,
            "covariance_type": self.covariance_type,
            "covariance_rank": self.covariance_rank,
            "factor_initializer": keras.initializers.serialize(self.factor_initializer),
            "mixture_parameterization": self.mixture_parameterization,
            "mixture_coordinate_radius": self.mixture_coordinate_radius,
        })
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GMMLayer":
        """Create a layer instance from its serialized configuration.

        :param config: Configuration dictionary produced by ``get_config``.
        :type config: Dict[str, Any]
        :return: Reconstructed layer instance.
        :rtype: GMMLayer
        """
        config = dict(config)
        if "mean_initializer" in config and not isinstance(config["mean_initializer"], str):
            config["mean_initializer"] = keras.initializers.deserialize(config["mean_initializer"])
        if "log_variance_initializer" in config:
            config["log_variance_initializer"] = keras.initializers.deserialize(
                config["log_variance_initializer"]
            )
        if "factor_initializer" in config:
            config["factor_initializer"] = keras.initializers.deserialize(
                config["factor_initializer"]
            )
        if "mean_regularizer" in config:
            config["mean_regularizer"] = keras.regularizers.deserialize(config["mean_regularizer"])
        return cls(**config)

    @property
    def component_means(self) -> Optional[keras.KerasTensor]:
        """Get current component means.

        :return: Tensor of shape ``(n_components, feature_dims)`` or None if not built.
        :rtype: Optional[keras.KerasTensor]
        """
        return self.means

    @property
    def component_variances(self) -> Optional[keras.KerasTensor]:
        """Get current (floored) component diagonal variances.

        :return: Tensor of shape ``(n_components, feature_dims)`` or None if not built.
        :rtype: Optional[keras.KerasTensor]
        """
        if self.log_variances is None:
            return None
        return self._effective_variances()

    @property
    def mixture_weights(self) -> Optional[keras.KerasTensor]:
        """Get current normalized mixing weights.

        :return: Tensor of shape ``(n_components,)`` or None if not built.
        :rtype: Optional[keras.KerasTensor]
        """
        if self.mixture_logits is None:
            return None
        if self.mixture_parameterization == 'square_root':
            return square_root_simplex(self.mixture_logits)
        return keras.ops.softmax(self.mixture_logits, axis=-1)

    def reset_parameters(
        self,
        new_means: Optional[Any] = None
    ) -> None:
        """Reset the mixture parameters to given values, or redraw them.

        What is restored, exactly:

        - ``means`` — set to ``new_means`` when it is given (any array-like of shape
          ``(n_components, feature_dims)``: a tensor, a numpy array, a list or a
          tuple), otherwise redrawn from an UNSEEDED ``keras.random.normal`` scaled by
          ``_RESET_PROTOTYPE_SCALE`` (0.1).
        - ``log_variances`` — re-drawn from ``log_variance_initializer``. With the
          default ``'zeros'`` that IS unit variance; with an explicit initializer it is
          that initializer's output, which is the layer's initial state (D-005 defines
          reset as "return to the layer's INITIAL state"). Pre-fix this weight was
          zeroed whatever the initializer said, so a ``Constant(-1.0)`` became 0.0.
        - ``mixture_logits`` — uniform mixing weights, the build-time state: zeros under
          ``mixture_parameterization='softmax'``, and every coordinate at
          ``mixture_coordinate_radius * sqrt(1 / n_components)`` under ``'square_root'``.
        - ``covariance_factors`` — under ``covariance_type='low_rank'`` ONLY, re-drawn
          from ``factor_initializer``. Absent under ``'diagonal'``, where the weight
          does not exist.

        .. note::
           This method is **not deterministic** across calls: the ``means`` are
           redrawn from an unseeded ``keras.random.normal`` (so consecutive resets
           yield distinct means — the intended escape-collapse behavior), and under
           ``'low_rank'`` the ``covariance_factors`` are re-drawn from
           ``factor_initializer`` (fresh values unless that initializer carries a
           seed). Only build-time initialization is seed-reproducible.

        :param new_means: Optional array-like of shape ``(n_components, feature_dims)``.
            If None, means are reinitialized with small random values.
        :type new_means: Optional[Any]
        :raises ValueError: If new_means has wrong shape or layer is not built.
        """
        if not self.built:
            raise ValueError("Layer must be built before resetting parameters")

        if new_means is not None:
            expected_shape = (self.n_components, self.feature_dims)
            self.means.assign(
                self._coerce_reset_value(new_means, expected_shape, "new_means")
            )
        else:
            # DECISION plan-2026-07-21T080009-845927c7/D-004: do NOT pass seed=self.random_seed
            # here. keras.random.normal(seed=<int>) is stateless, so a fixed seed makes
            # every reset_parameters() call redraw BIT-IDENTICAL means, defeating the
            # purpose of the no-arg reset (escaping a collapsed/degenerate mixture by
            # drawing genuinely fresh means). Build-time initialization legitimately
            # keeps the seed; only this reset call must omit it.
            new_values = keras.random.normal(
                shape=(self.n_components, self.feature_dims),
                dtype=self.dtype
            ) * _RESET_PROTOTYPE_SCALE
            self.means.assign(new_values)

        # DECISION plan-2026-07-20T141712-e03557c8/D-005: "Reset" means "return to the
        # layer's INITIAL state", so a weight whose initial state is an INITIALIZER's
        # output is re-drawn from that initializer, not zeroed. log_variances used to be
        # zeroed unconditionally, which turned a Constant(-1.0) into 0.0 (measured) -- a
        # different model from the one the layer was built in.
        self.log_variances.assign(
            self.log_variance_initializer(
                shape=(self.n_components, self.feature_dims),
                dtype=self.log_variances.dtype,
            )
        )
        # Uniform mixing is the initial state: zero logits, or equal coordinates on the sphere.
        if self.mixture_parameterization == 'square_root':
            # DECISION plan-2026-12-16T123229-904e59a9/D-016
            # Do NOT assign zeros here as in the softmax branch. An all-zero row of
            # coordinates still READS as uniform, but its gradient is exactly zero and the
            # sphere constraint leaves it at zero: the mixing weights would never train
            # again. See decisions.md D-016.
            uniform = self.mixture_coordinate_radius * float(np.sqrt(1.0 / self.n_components))
            self.mixture_logits.assign(keras.ops.ones_like(self.mixture_logits) * uniform)
        else:
            self.mixture_logits.assign(keras.ops.zeros_like(self.mixture_logits))

        # DECISION plan-2026-07-20T141712-e03557c8/D-005: re-RUN factor_initializer here.
        # Do NOT "simplify" this to zeros_like(self.covariance_factors) to match the two
        # lines above. U = 0 makes the Woodbury correction quadratic in U about the
        # origin, so dL/dU vanishes identically and the weight is permanently untrainable
        # -- the same reason factor_initializer defaults to 'glorot_uniform' and not
        # 'zeros'. "Reset" means "return to the layer's INITIAL state", and the initial
        # state of this weight is the initializer's output, not the additive identity.
        if self.covariance_factors is not None:
            self.covariance_factors.assign(
                self.factor_initializer(
                    shape=(self.n_components, self.feature_dims, self.covariance_rank),
                    dtype=self.covariance_factors.dtype,
                )
            )

# ---------------------------------------------------------------------
