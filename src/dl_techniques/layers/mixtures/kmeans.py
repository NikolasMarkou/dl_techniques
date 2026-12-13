"""
A differentiable K-means clustering layer for deep networks.

This layer embeds a clustering mechanism directly into a neural network as an
**EMA codebook with differentiable assignments** — the VQ-VAE-EMA scheme. Hard
assignment is replaced by a temperature-softmax, so the layer's OUTPUT is
differentiable and gradients flow back into the inputs (and thus into the
encoder before it). The centroids themselves are NOT gradient-trained: they are
``trainable=False`` and are moved only by the in-``call`` momentum/EMA update,
which no optimizer and no ``add_loss`` term touches.

The design incorporates several modern techniques to ensure stable and
effective training within a deep learning context, such as soft assignments,
momentum-based updates, and a novel centroid repulsion mechanism.

Architecture and Core Concepts:

The core of the layer's differentiability lies in its use of "soft
assignments." Instead of assigning each input vector to the single closest
centroid (a non-differentiable `argmin` operation), the layer computes a
probability distribution over all centroids.

Key mechanisms include:

1.  **Soft Assignments:** The layer calculates the squared Euclidean distance
    from an input vector to each of the `K` centroids. These distances are
    then passed through a temperature-controlled softmax function. The
    `temperature` parameter controls the "softness" of the assignment: lower
    temperatures produce sharper, more confident distributions (approaching a
    one-hot encoding), while higher temperatures result in smoother, more
    uncertain assignments.

2.  **EMA Centroid Updates:** During training the centroids are moved toward
    the assignment-weighted average of the batch's input vectors, via an
    exponential moving average applied in-place inside ``call``. This is a
    stochastic, gradient-free stand-in for the discrete re-averaging step of
    standard K-means; it is not backpropagated through, and for a centroid that
    owns no mass in the batch the data-driven pull is zeroed (see
    ``_MIN_CLUSTER_MASS``). It is not held still: residual motion from the
    momentum buffer and from repulsion still applies.

3.  **Momentum and Repulsion:** To stabilize training, the layer includes two
    additional forces. A momentum term smooths the centroid updates over
    time, preventing drastic oscillations. More importantly, a "repulsion
    force" is applied between centroids. This force actively pushes centroids
    apart if their pairwise distance falls below a predefined threshold,
    counteracting the common failure mode of "centroid collapse" where
    multiple centroids converge to the same point in the feature space. This
    encourages the centroids to span the data manifold more effectively.

Mathematical Foundation:

    The soft assignment probability `a_ij` of an input vector `x_i` to a
    centroid `c_j` is calculated as:
    `a_ij = softmax(-||x_i - c_j||² / τ)_j`
    where `τ` is the temperature.

    The per-step delta for a centroid `c_j` combines a mass-gated data pull with a
    repulsive push from the other centroids:
    `u_j = alive_j * ( (Σ_i a_ij * x_i) / (Σ_i a_ij) - c_j ) + Σ_{k≠j} Repel(c_j, c_k)`
    The COMBINED delta — repulsion included — is then smoothed by the momentum
    buffer, and only the smoothed value is applied. See the class docstring for the
    exact three-line form.

References:

    This layer's design synthesizes ideas from the broader field of deep
    clustering and representation learning. While K-means is a classical
    algorithm, its integration into neural networks in a differentiable manner is
    a more recent development.

    -   The concept of soft assignments is related to fuzzy c-means clustering
        and is a common technique in differentiable clustering.
    -   The end-to-end learning of a "codebook" or dictionary of centroids is a
        central idea in methods like Vector-Quantized Variational Autoencoders
        (VQ-VAE), as introduced by van den Oord, A., et al. (2017).
    -   The use of repulsion or other diversity-promoting regularizers on the
        centroids is a technique employed to prevent codebook collapse in such
        models.

"""

import keras
from typing import Optional, Union, Any, Tuple, Dict, ClassVar, FrozenSet

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from ...utils.logger import logger
from ...utils.tensors import resolve_training_factor, pairwise_squared_distance
from ...utils.validation import (
    float_in_range,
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

# ``OutputMode`` and ``Axis`` are imported from ``base.py`` above.

# DECISION plan-2026-08-26T061816-c515641a/D-017: soft assignments never give a cluster
# EXACTLY zero mass, so "dead" needs a threshold, set by the mechanism and not by a
# semantic story. The EMA target below is
# `mean * m/(m + _MASS_EPSILON)`; at _MASS_EPSILON=1e-7 that factor is a smooth sigmoid
# in log-mass with no knee (measured 0.469 at m=8.8e-8, 0.500 at 1e-7, 0.909 at 1e-6,
# 0.999 at 1e-4). NOT 1e-3: uniform mass is `N/K`, and 1e-3 measurably freezes 1024/1024
# and 65536/65536 of a VQ codebook at batch 1. 1e-6 clears _MASS_EPSILON by 11.4x and the
# worst of those (K=65536, N=1 -> 1.526e-5) by 15.3x.
# The threshold is COUPLED to `_MASS_EPSILON`: it only clears the epsilon by 11.4x while
# that epsilon is the 1e-7 below, which is why the epsilon must be a module constant and
# never the mutable `keras.config.epsilon()` global (D-017's rejected alternative (c)).
_MIN_CLUSTER_MASS = 1e-6

# Additive epsilon under the EMA target's denominator. A MODULE CONSTANT, not
# `keras.config.epsilon()`: that global is mutable process-wide (`keras.config.set_epsilon(1e-4)`
# is routine under `mixed_float16`), and at eps=1e-4 a centroid of mass 1e-5 passes the
# `_MIN_CLUSTER_MASS` gate while its target is scaled by m/(m+eps) = 0.09, which puts back
# the origin drag D-006 removed (measured [9.901, 9.901] at 1e-7 against [0.909, 0.909] at
# 1e-4). Mirrors `radial_basis_function._REPULSION_SQRT_EPSILON` (D-014).
_MASS_EPSILON = 1e-7

# Additive epsilon under the repulsion sqrt and under the repulsion scale, so d(sqrt)/dx is
# finite at dist_sq == 0 and the scale never divides by zero. Same reason as
# `_MASS_EPSILON` above: a module constant, never the mutable Keras global.
_REPULSION_EPSILON = 1e-7

# The scale of the fresh normal draw used by `reset_centroids()` when no explicit
# centroids are supplied is `base._RESET_PROTOTYPE_SCALE`, shared with
# `GMMLayer.reset_parameters()`, which used to spell the same 0.1 as a bare literal.

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.mixtures.kmeans")
class KMeansLayer(BaseMixtureLayer):
    """Differentiable K-means layer with momentum and centroid repulsion.

    An EMA codebook with differentiable assignments. The soft assignment
    probability of input ``x_i`` to centroid ``c_j`` is
    ``a_ij = softmax(-||x_i - c_j||^2 / tau)_j`` — differentiable, so gradients
    reach the inputs through the output. The centroids are ``trainable=False``
    and are moved only by this in-place update, run inside ``call`` when
    training (``target_j`` is the assignment-weighted mean of the batch,
    ``alive_j`` is 0 for a centroid with no mass)::

        u   = alive * (target - c) + repulsion(c)
        m   = momentum * m + (1 - momentum) * u
        c  += centroid_lr * m

    Note the nesting: repulsion enters ``u`` and is therefore smoothed INSIDE the
    momentum EMA, not added on top of it.

    **Architecture Overview:**

    .. code-block:: text

        ┌─────────────────────────────────────┐
        │   Input (arbitrary shape)           │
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
        │  Compute ||x - c||^2 distances      │
        └────────────────┬────────────────────┘
                         │
                         ▼
        ┌─────────────────────────────────────┐
        │  Soft assignments:                  │
        │  softmax(-distances / tau)          │
        └────────┬──────────────┬─────────────┘
                 │              │
        (training only)         │
                 ▼              │
        ┌─────────────────┐     │
        │ Update centroids│     │
        │ + momentum      │     │
        │ + repulsion     │     │
        └─────────────────┘     │
                                ▼
        ┌─────────────────────────────────────┐
        │  Output: assignments or mixture     │
        └─────────────────────────────────────┘

    **Three limitations, all measured by reading the shipped code:**

    * *Masks are ignored.* The layer declares no ``supports_masking`` and no
      ``compute_mask``, and nothing in the package does. A padded timestep is a
      real point to the assignment softmax and contributes its full weight to the
      EMA target, so padding drags the centroids. Strip padding before this layer.
    * *Single replica only.* ``_update_centroids`` writes the codebook with
      ``assign``/``assign_add`` inside ``call``, which under ``tf.distribute`` is
      replica-local: each replica sees only its own shard, and the centroids
      diverge across replicas with no all-reduce to reconcile them.
    * *Exactly coincident centroids never separate.* The repulsive force on centroid
      ``j`` from centroid ``k`` is ``scale * (c_j - c_k)``, which is exactly zero for
      a bit-identical pair, so a constant centroid initializer produces a permanently
      collapsed codebook (measured: spread 0.0 after 200 steps at
      ``repulsion_strength=1.0``). ``build()`` warns when the resolved initializer is
      constant. Near-coincident centroids are separated as documented; only the exact
      coincidence is a fixed point.

    :param n_clusters: Number of clusters (K). Must be positive.
    :type n_clusters: int
    :param temperature: Softmax temperature for assignments. Lower values create
        harder assignments. Must be positive. Defaults to 0.1.
    :type temperature: float
    :param momentum: Momentum coefficient for centroid updates. Must be in [0, 1).
        Defaults to 0.9.
    :type momentum: float
    :param centroid_lr: Learning rate for centroid updates. Must be in (0, 1].
        Defaults to 0.1.
    :type centroid_lr: float
    :param repulsion_strength: Strength of repulsive force between centroids.
        Must be non-negative. Defaults to 0.1.
    :type repulsion_strength: float
    :param min_distance: Minimum desired distance between centroids. Must be positive.
        Defaults to 1.0.
    :type min_distance: float
    :param output_mode: Output type: ``'assignments'`` for cluster probabilities or
        ``'mixture'`` for reconstructed inputs using centroids. Defaults to ``'assignments'``.
    :type output_mode: str
    :param cluster_axis: Axis or axes to perform clustering on. Negative values
        are supported. Defaults to -1.
    :type cluster_axis: Union[int, List[int]]
    :param centroid_initializer: Initializer for centroids. Supports ``'orthonormal'``.
        Defaults to ``'orthonormal'``.
    :type centroid_initializer: Union[str, keras.initializers.Initializer]
    :param centroid_regularizer: **Inert — accepted, serialized, and never applied.**
        Centroids are ``trainable=False`` and Keras collects regularizer losses from
        trainable weights only, so ``layer.losses`` stays empty however this is set
        (measured on Keras 3.8.0: an ``L2(1.0)`` evaluating to 4.02 on the centroids
        contributes 0 terms). Setting it emits a warning. It is kept so existing
        configs still deserialize. Contrast ``GMMLayer.mean_regularizer``, which is
        live: GMM's ``means`` are trainable, so its penalty does reach ``layer.losses``.
        Defaults to None.
    :type centroid_regularizer: Optional[keras.regularizers.Regularizer]
    :param random_seed: Random seed for initialization. Defaults to None.
    :type random_seed: Optional[int]
    :param kwargs: Additional keyword arguments for the Layer base class.

    :raises ValueError: If n_clusters is not positive.
    :raises ValueError: If temperature is not positive.
    :raises ValueError: If momentum is not in [0, 1).
    :raises ValueError: If centroid_lr is not in (0, 1].
    :raises ValueError: If repulsion_strength is negative.
    :raises ValueError: If min_distance is not positive.
    :raises ValueError: If output_mode is not ``'assignments'`` or ``'mixture'``.
    """

    #: Legal ``output_mode`` values, declared once on the owning class.
    #: ``factory.validate_mixture_config`` reads it off ``MIXTURE_REGISTRY[type]['class']``.
    VALID_OUTPUT_MODES: ClassVar[FrozenSet[str]] = frozenset({'assignments', 'mixture'})

    def __init__(
        self,
        n_clusters: int,
        temperature: float = 0.1,
        momentum: float = 0.9,
        centroid_lr: float = 0.1,
        repulsion_strength: float = 0.1,
        min_distance: float = 1.0,
        output_mode: OutputMode = 'assignments',
        cluster_axis: Axis = -1,
        centroid_initializer: Union[str, keras.initializers.Initializer] = 'orthonormal',
        centroid_regularizer: Optional[keras.regularizers.Regularizer] = None,
        random_seed: Optional[int] = None,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        # One validation rule for the constructor AND the factory: `validate_config`
        # checks only the keys it is given and returns them coerced, so a numpy count
        # or a numpy float is stored as a builtin int / float and `get_config()` stays
        # JSON-safe. The factory calls the same classmethod with the keys the caller
        # passed, which is why the two can no longer disagree.
        validated = self.validate_config(
            n_clusters=n_clusters,
            temperature=temperature,
            momentum=momentum,
            centroid_lr=centroid_lr,
            repulsion_strength=repulsion_strength,
            min_distance=min_distance,
            output_mode=output_mode,
            cluster_axis=cluster_axis,
        )

        self.n_clusters = validated['n_clusters']
        self.temperature = validated['temperature']
        self.momentum = validated['momentum']
        self.centroid_lr = validated['centroid_lr']
        self.repulsion_strength = validated['repulsion_strength']
        self.min_distance = validated['min_distance']
        self.output_mode = validated['output_mode']
        self._init_cluster_axis(validated['cluster_axis'])
        self.centroid_initializer = resolve_initializer_arg(centroid_initializer)
        self.centroid_regularizer = keras.regularizers.get(centroid_regularizer)
        # DECISION plan-2026-08-26T061816-c515641a/D-015: keep the inert parameter, warn
        # once. Do NOT delete `centroid_regularizer` -- it is in `get_config()`, so every
        # saved config carrying it would fail to deserialize. Do NOT flip `centroids` to
        # trainable to "make it work" (H-4 / D-002: an optimizer would then double-update
        # them alongside the EMA). Re-measured on Keras 3.8.0: `layer.losses == []` while
        # the same regularizer evaluates to 4.02 on those centroids -- the penalty is
        # never collected, so removing this warning restores a silent no-op.
        # "Once" is now literally true: `announce_once` keys the notice per process, so a
        # `from_config` / `clone_model` restore of a saved layer does not re-announce it.
        if self.centroid_regularizer is not None:
            announce_once(
                "kmeans.centroid_regularizer_is_inert",
                "centroid_regularizer has no effect: centroids are trainable=False "
                "(they are updated by the internal EMA, not by an optimizer), and Keras "
                "collects regularizer losses from trainable weights only, so this "
                "penalty never reaches layer.losses. It is kept for serialization "
                "compatibility. GMMLayer's mean_regularizer IS live, because its means "
                "are trainable.",
            )
        self.random_seed = random_seed

        # Weight placeholders; the weights themselves are created in build().
        # R6: input_rank/feature_dims/non_feature_dims/original_shape are set by
        # BaseMixtureLayer.__init__ (called via super() above) — not re-declared here.
        self.centroids: Optional[keras.Variable] = None
        self.centroid_momentum: Optional[keras.Variable] = None

    @classmethod
    def validate_config(cls, **kwargs: Any) -> Dict[str, Any]:
        """Validate the constructor arguments that are given, and return them coerced.

        The single source of this layer's argument checks. ``__init__`` calls it with
        every named argument; ``factory.validate_mixture_config`` calls it with the
        keys a caller passed, so the constructor and the factory cannot disagree about
        what is legal. It validates ONLY the keys present in ``kwargs``.

        The VALUE contract is shared with the rest of the library through
        ``utils.validation``: ``bool`` is refused for every numeric argument, any
        ``numbers.Integral`` / ``numbers.Real`` is accepted and coerced to a builtin
        ``int`` / ``float``, and NaN and infinity are refused. The MESSAGE keeps this
        layer's wording (``"temperature must be positive"``, ``"momentum must be in
        [0, 1)"``, ...), prefixed with the owner.

        :param kwargs: Any subset of the constructor's validated arguments.
        :type kwargs: Any
        :return: The coerced values, keyed by argument name.
        :rtype: Dict[str, Any]
        :raises ValueError: If any given argument is invalid.
        """
        owner = "KMeansLayer"
        validated: Dict[str, Any] = {}

        # DECISION plan-2026-08-26T061816-c515641a/D-008: a `n_clusters: true` config
        # must be refused HERE. `isinstance(True, int)` is True, so without an explicit
        # bool refusal it reaches build() as the integer 1 and dies far away with
        # `ValueError: Cannot convert '(True, 8)' to a shape`. `positive_int` carries
        # that refusal and also admits numpy integers, which the previous `isinstance(int)`
        # check rejected.
        if "n_clusters" in kwargs:
            validated["n_clusters"] = _check_with_core(
                kwargs["n_clusters"], "n_clusters", owner, positive_int,
                "must be a positive integer",
            )
        if "temperature" in kwargs:
            validated["temperature"] = _check_with_core(
                kwargs["temperature"], "temperature", owner, positive_float,
                "must be positive",
            )
        if "momentum" in kwargs:
            validated["momentum"] = _check_with_core(
                kwargs["momentum"], "momentum", owner,
                lambda value, name, who: float_in_range(
                    value, name, who, low=0.0, high=1.0, closed="left"
                ),
                "must be in [0, 1)",
            )
        if "centroid_lr" in kwargs:
            validated["centroid_lr"] = _check_with_core(
                kwargs["centroid_lr"], "centroid_lr", owner,
                lambda value, name, who: float_in_range(
                    value, name, who, low=0.0, high=1.0, closed="right"
                ),
                "must be in (0, 1]",
            )
        if "repulsion_strength" in kwargs:
            validated["repulsion_strength"] = _check_with_core(
                kwargs["repulsion_strength"], "repulsion_strength", owner,
                non_negative_float, "must be non-negative",
            )
        if "min_distance" in kwargs:
            validated["min_distance"] = _check_with_core(
                kwargs["min_distance"], "min_distance", owner, positive_float,
                "must be positive",
            )
        if "output_mode" in kwargs:
            # DECISION plan-2026-08-26T061816-c515641a/D-012: the legal set is read off
            # THIS class, never from a shared literal, so RBF's disjoint vocabulary can
            # never be accepted here and this one can never be accepted there.
            validated["output_mode"] = one_of(
                kwargs["output_mode"], "output_mode", owner,
                legal=cls.VALID_OUTPUT_MODES,
            )
        if "cluster_axis" in kwargs:
            validated["cluster_axis"] = _coerce_cluster_axis(kwargs["cluster_axis"])

        return validated

    # DECISION plan-2026-07-20T141712-e03557c8/D-007: this property is a pure NAMING seam
    # (self.n_clusters vs GMMLayer's self.n_components), not a semantic merge. Do NOT
    # rename it to a shared public attribute -- that would break get_config() keys, the
    # registry params, and the byte-unchanged __init__ signature requirement (I2/A5).
    @property
    def _n_prototypes(self) -> int:
        """Prototype count seam read by ``_ClusterAxisMixin`` (see BaseMixtureLayer).

        :return: Number of centroids.
        :rtype: int
        """
        return self.n_clusters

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
        # size is reported against the LAYER instead of failing deep inside reshape
        # ("Input to reshape is a tensor with 3 values, but the requested shape has 6").
        # Only the cluster axes are pinned: the batch axis and every non-feature axis
        # stay free, which is what keeps a variable-length model working.
        self.input_spec = keras.layers.InputSpec(
            ndim=self.input_rank,
            axes={axis: input_shape[axis] for axis in self.cluster_axis},
        )

        self._initialize_centroids()

        # EMA momentum buffer. autocast=False / explicit dtype: see BaseMixtureLayer's
        # mixed-precision contract -- the assign/assign_add must stay full precision.
        self.centroid_momentum = self.add_weight(
            name="centroid_momentum",
            shape=(self.n_clusters, self.feature_dims),
            initializer="zeros",
            trainable=False,
            dtype=self.dtype,
            autocast=False
        )

        super().build(input_shape)

    def _initialize_centroids(self) -> None:
        """Initialize centroid variables with appropriate initializer."""
        initializer = resolve_prototype_initializer(
            self.centroid_initializer,
            count=self.n_clusters,
            count_name='n_clusters',
            feature_dims=self.feature_dims,
            seed=self.random_seed,
        )

        # A constant initializer makes every centroid bit-identical, and an exactly
        # coincident pair is a FIXED POINT of the repulsion force (`scale * (c_j - c_k)`
        # is zero), so the codebook can never spread. Warn rather than refuse: a caller
        # may be restoring a checkpoint on purpose.
        if isinstance(
            initializer,
            (keras.initializers.Zeros, keras.initializers.Ones, keras.initializers.Constant),
        ):
            logger.warning(
                f"centroid_initializer={type(initializer).__name__} makes all "
                f"{self.n_clusters} centroids coincident, and exactly coincident "
                "centroids are a fixed point of the repulsion force (the force is "
                "proportional to c_j - c_k), so this codebook can never spread. Pass a "
                "random initializer, or reset_centroids() with distinct values."
            )

        # autocast=False / explicit dtype: see BaseMixtureLayer's mixed-precision contract.
        # DECISION plan-2026-07-21T080009-845927c7/D-002: centroids are trainable=False.
        # They are updated ONLY by the internal EMA/momentum/repulsion mechanism in
        # call() (_update_centroids) — the VQ-VAE-EMA scheme this layer's docstring
        # describes as REPLACING gradient-based re-averaging. Do NOT restore
        # trainable=True: an optimizer would then apply a SECOND (gradient) update to
        # centroids per step, double-updating them alongside the EMA step. This mirrors
        # centroid_momentum (also trainable=False).
        self.centroids = self.add_weight(
            name="centroids",
            shape=(self.n_clusters, self.feature_dims),
            initializer=initializer,
            regularizer=self.centroid_regularizer,
            trainable=False,
            dtype=self.dtype,
            autocast=False
        )

    def _compute_distances(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Compute squared Euclidean distances to centroids.

        :param inputs: Input tensor of shape ``(batch, features)``.
        :type inputs: keras.KerasTensor
        :return: Distances tensor of shape ``(batch, n_clusters)``.
        :rtype: keras.KerasTensor
        """
        # R3 (D-002): shared helper. (batch, features) x (n_clusters, features)
        # -> (batch, n_clusters).
        return pairwise_squared_distance(inputs, self.centroids)

    def _soft_assignments(self, distances: keras.KerasTensor) -> keras.KerasTensor:
        """Compute soft cluster assignments using temperature-scaled softmax.

        :param distances: Distance tensor of shape ``(batch, n_clusters)``.
        :type distances: keras.KerasTensor
        :return: Assignment probabilities of shape ``(batch, n_clusters)``.
        :rtype: keras.KerasTensor
        """
        scaled_distances = -distances / self.temperature
        return keras.ops.softmax(scaled_distances, axis=-1)

    def _compute_repulsion_forces(self) -> keras.KerasTensor:
        """Compute repulsive forces between centroids to prevent collapse.

        Returns zeros without touching the centroids when ``repulsion_strength`` is
        0.0: the full path materialises two ``(n_clusters, n_clusters, feature_dims)``
        tensors before multiplying them by the strength, which is pure waste for a
        result that is identically zero (1.0 GiB each at K=1024, D=256).

        :return: Tensor of shape ``(n_clusters, feature_dims)`` containing repulsion vectors.
        :rtype: keras.KerasTensor
        """
        if self.repulsion_strength == 0:
            return keras.ops.zeros_like(self.centroids)

        # (n_clusters, n_clusters, feature_dims)
        centroid_diffs = (keras.ops.expand_dims(self.centroids, axis=1) -
                         keras.ops.expand_dims(self.centroids, axis=0))

        # (n_clusters, n_clusters)
        squared_distances = keras.ops.sum(keras.ops.square(centroid_diffs), axis=-1)

        # Add small epsilon to prevent division by zero on diagonal
        distances = keras.ops.sqrt(squared_distances + _REPULSION_EPSILON)

        # Soft threshold at min_distance -> (n_clusters, n_clusters)
        repulsion_weights = keras.ops.maximum(
            0.0,
            1.0 - distances / self.min_distance
        )

        # (n_clusters, n_clusters, 1)
        repulsion_scale = keras.ops.expand_dims(
            self.repulsion_strength * repulsion_weights / (distances + _REPULSION_EPSILON),
            axis=-1
        )

        # (n_clusters, n_clusters, feature_dims)
        repulsion_vectors = repulsion_scale * centroid_diffs

        # (n_clusters, feature_dims)
        total_repulsion = keras.ops.sum(repulsion_vectors, axis=1)

        return total_repulsion

    def _update_centroids(
        self,
        inputs: keras.KerasTensor,
        assignments: keras.KerasTensor,
        factor: Any = 1.0
    ) -> None:
        """Update centroids using soft assignments with momentum and repulsion.

        :param inputs: Input tensor of shape ``(batch, features)``.
        :type inputs: keras.KerasTensor
        :param assignments: Soft assignment probabilities of shape ``(batch, n_clusters)``.
        :type assignments: keras.KerasTensor
        :param factor: Training factor from ``resolve_training_factor``. The python
            float ``1.0`` (python ``training=True``) takes the exact unmasked path;
            a 0/1 scalar tensor (symbolic training) masks the update so a runtime-False
            flag is a true no-op.
        :type factor: Any
        """
        # (n_clusters, features): (features, batch) @ (batch, n_clusters), transposed.
        # NOT rewritten as `matmul(transpose(assignments), inputs)`: the two spellings
        # are algebraically equal but not bit-identical, and the SC-6 all-alive pin
        # compares against pre-fix values.
        sum_weighted_points = keras.ops.transpose(
            keras.ops.matmul(keras.ops.transpose(inputs), assignments)
        )

        # (1, n_clusters): keepdims keeps the row axis for the transpose below.
        sum_weights = keras.ops.sum(assignments, axis=0, keepdims=True)

        # Per-cluster mass in units of whole data points -> (n_clusters, 1)
        cluster_mass = keras.ops.transpose(sum_weights)

        # (n_clusters, features)
        target_centroids = sum_weighted_points / (
            cluster_mass + _MASS_EPSILON
        )

        # DECISION plan-2026-08-26T061816-c515641a/D-006 (threshold superseded by D-017):
        # gate the DATA-DRIVEN pull by cluster mass. The mechanism is the division above:
        # `target_centroids` is `mean * m/(m+epsilon)`, which for a centroid owning no
        # responsibility is 0/epsilon -> the ORIGIN, so an ungated update drags every dead
        # centroid toward the data manifold until it merges with the live ones (measured:
        # separation 56.46 -> 0.34 in 60 steps). Multiplying by `alive` makes a zero-mass
        # centroid's data term exactly zero. Do NOT raise `_MIN_CLUSTER_MASS` back toward
        # a "semantically nice" value like 1e-3: uniform mass is `N/K`, so 1e-3 freezes an
        # ENTIRE VQ codebook at K>=1024, batch 1 -- a regression against the unmasked code.
        # Do NOT gate `repulsion_forces` too: repulsion is what separates two centroids
        # that are BOTH alive and NEAR-coincident. It does NOT separate an EXACTLY
        # coincident pair -- the force is `scale * (c_j - c_k)`, which is zero when the
        # two centroids are bit-identical -- so a constant centroid initializer yields a
        # permanently collapsed codebook (measured: spread 0.0 after 200 steps at
        # strength 1.0). Do NOT fold the mask into `target_centroids`
        # (e.g. `alive * target`) either -- that pulls a dead centroid to the origin via
        # the `- self.centroids` term instead of zeroing the pull. A masked centroid is
        # NOT frozen: momentum and repulsion still move it (measured 0.011 -> 0.069/10 steps).
        # (n_clusters, 1), exactly 1.0 for every cluster with real mass, so this is a
        # bit-exact no-op on the all-alive path (pinned by SC-6).
        alive = keras.ops.cast(cluster_mass > _MIN_CLUSTER_MASS, cluster_mass.dtype)

        repulsion_forces = self._compute_repulsion_forces()
        update = alive * (target_centroids - self.centroids) + repulsion_forces
        new_momentum = (self.momentum * self.centroid_momentum +
                       (1.0 - self.momentum) * update)

        if isinstance(factor, float):
            # python training=True fast path: exact, unmasked (factor is always 1.0).
            self.centroid_momentum.assign(new_momentum)
            self.centroids.assign_add(self.centroid_lr * self.centroid_momentum)
        else:
            # Symbolic-tensor path: mask both writes by the 0/1 factor so a runtime
            # training=False leaves momentum and centroids unchanged (true no-op).
            masked_momentum = self.centroid_momentum + factor * (
                new_momentum - self.centroid_momentum
            )
            self.centroid_momentum.assign(masked_momentum)
            self.centroids.assign_add(factor * self.centroid_lr * masked_momentum)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Forward pass performing differentiable K-means clustering.

        :param inputs: Input tensor with arbitrary shape.
        :type inputs: keras.KerasTensor
        :param training: Boolean indicating training mode. Centroid updates
            only occur during training.
        :type training: Optional[bool]
        :return: Output tensor based on output_mode.
        :rtype: keras.KerasTensor
        """
        # Cast in / cast out: see BaseMixtureLayer's mixed-precision contract.
        inputs = keras.ops.cast(inputs, self.variable_dtype)

        reshaped_inputs, leading_dims = self._reshape_for_clustering(inputs)
        distances = self._compute_distances(reshaped_inputs)
        assignments = self._soft_assignments(distances)

        # DECISION plan-2026-07-21T080009-845927c7/D-003: compute the output BEFORE the centroid
        # update. `_update_centroids` mutates self.centroids in place via assign_add, so
        # reading self.centroids AFTER it (as the old order did) reconstructed the
        # 'mixture' output from POST-update centroids while `assignments` came from the
        # PRE-update centroids — an intra-call inconsistency. Both must use the same
        # (pre-update) centroid state. Do NOT move this block back below _update_centroids.
        if self.output_mode == 'assignments':
            output = assignments
        else:  # output_mode == 'mixture'
            # Reconstruct inputs using weighted centroids (pre-update, consistent with
            # the assignments computed above).
            output = keras.ops.matmul(assignments, self.centroids)

        # DECISION plan_2026-06-14_5e80bd3e/D-001: gate the EMA update on a graph-safe
        # training factor (None -> skip; 1.0 -> exact python-True path; 0/1 tensor ->
        # masked symbolic path). This fires the update for a symbolic training=True tensor
        # (custom @tf.function loop) AND keeps a symbolic False a true no-op, without ever
        # coercing a tensor to a python bool. Reverting to `if training is True:` silently
        # skips the symbolic case. The factor is built in variable_dtype so the masked
        # update stays float32-consistent (see the mixed-precision contract).
        #
        # A FROZEN layer runs in inference mode, the Keras convention BatchNormalization
        # follows: fine-tuning a model around a frozen codebook must not move it. Pre-fix,
        # `layer.trainable = False` followed by one `layer(x, training=True)` moved the
        # centroids by up to 0.018 and wrote the momentum buffer.
        training_factor = resolve_training_factor(training, self.variable_dtype)
        if training_factor is not None and self.trainable:
            self._update_centroids(reshaped_inputs, assignments, training_factor)

        return keras.ops.cast(self._reshape_output(output, leading_dims), self.compute_dtype)

    def get_config(self) -> Dict[str, Any]:
        """Get layer configuration for serialization.

        :return: Dictionary containing all layer configuration parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "n_clusters": self.n_clusters,
            "temperature": self.temperature,
            "momentum": self.momentum,
            "centroid_lr": self.centroid_lr,
            "repulsion_strength": self.repulsion_strength,
            "min_distance": self.min_distance,
            "output_mode": self.output_mode,
            # DECISION plan_2026-06-14_8c7365d0/D-005: serialize the pre-build axis.
            "cluster_axis": self._cluster_axis_arg,
            "centroid_initializer": (
                self.centroid_initializer if isinstance(self.centroid_initializer, str)
                else keras.initializers.serialize(self.centroid_initializer)
            ),
            # Always serialize (returns None for a None regularizer) for uniformity
            # with GMMLayer.get_config.
            "centroid_regularizer": keras.regularizers.serialize(self.centroid_regularizer),
            "random_seed": self.random_seed
        })
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "KMeansLayer":
        """Create a layer instance from its serialized configuration.

        :param config: Configuration dictionary produced by ``get_config``.
        :type config: Dict[str, Any]
        :return: Reconstructed layer instance.
        :rtype: KMeansLayer
        """
        config = dict(config)
        if "centroid_initializer" in config and not isinstance(config["centroid_initializer"], str):
            config["centroid_initializer"] = keras.initializers.deserialize(
                config["centroid_initializer"]
            )
        if "centroid_regularizer" in config:
            config["centroid_regularizer"] = keras.regularizers.deserialize(
                config["centroid_regularizer"]
            )
        return cls(**config)

    @property
    def cluster_centers(self) -> Optional[keras.KerasTensor]:
        """Get current cluster centers.

        :return: Tensor of shape ``(n_clusters, feature_dims)`` or None if not built.
        :rtype: Optional[keras.KerasTensor]
        """
        return self.centroids

    def reset_centroids(self, new_centroids: Optional[Any] = None) -> None:
        """Reset the codebook to given values, or redraw it.

        What is restored, exactly:

        - ``centroids`` -- set to ``new_centroids`` when it is given (any array-like of
          shape ``(n_clusters, feature_dims)``: a tensor, a numpy array, a list or a
          tuple), otherwise redrawn from an UNSEEDED ``keras.random.normal`` scaled by
          ``_RESET_PROTOTYPE_SCALE`` (0.1).
        - ``centroid_momentum`` -- zeroed, in both branches.

        What is NOT restored: nothing else. The layer has no other state, and
        ``centroid_regularizer`` is inert.

        The no-argument branch is deliberately unseeded (D-009): a fixed integer seed
        makes ``keras.random.normal`` stateless, so repeated resets would return the
        identical draw and the method could not do its only job, escaping a collapsed
        codebook mid-training.

        :param new_centroids: Optional array-like of shape ``(n_clusters, feature_dims)``.
            If None, centroids are reinitialized using random values.
        :type new_centroids: Optional[Any]
        :raises ValueError: If new_centroids has wrong shape or layer is not built.
        """
        if not self.built:
            raise ValueError("Layer must be built before resetting centroids")

        if new_centroids is not None:
            expected_shape = (self.n_clusters, self.feature_dims)
            self.centroids.assign(
                self._coerce_reset_value(new_centroids, expected_shape, "new_centroids")
            )
        else:
            # DECISION plan-2026-07-20T160907-7de371a1/D-009: deliberately UNSEEDED.
            # Do NOT pass `seed=self.random_seed` here for symmetry with
            # `GMMLayer.reset_parameters()`. `keras.random.normal(seed=<int>)` is
            # STATELESS, so a fixed integer seed returns the identical draw on every call:
            # repeated no-arg resets on a seeded layer then produce bit-identical centroids
            # (measured max|a-b| = 0.0 across three calls), defeating this method's only
            # purpose -- escaping a collapsed centroid configuration mid-training.
            #
            # The honest statement of the cost: BUILD-time reproducibility holds
            # (`random_seed` governs build() init), RESET-time reproducibility holds under
            # NO protocol -- `keras.utils.set_random_seed()` does not cover a bare
            # `keras.random.normal(seed=None)` in this Keras/TF version, so build+reset
            # under a fixed global seed differs every run (measured max|a-b| = 0.318,
            # 3/3 runs differ). A layer-held `keras.random.SeedGenerator(self.random_seed)`
            # would satisfy both constraints; it is a recorded FUTURE OPTION, not taken
            # here because it adds a serialized variable and so changes the save/load
            # contract.
            new_values = keras.random.normal(
                shape=(self.n_clusters, self.feature_dims),
                dtype=self.dtype
            ) * _RESET_PROTOTYPE_SCALE
            self.centroids.assign(new_values)

        self.centroid_momentum.assign(keras.ops.zeros_like(self.centroid_momentum))

# ---------------------------------------------------------------------
