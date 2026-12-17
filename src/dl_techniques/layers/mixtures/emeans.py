# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Portions of this file are a port of faiss ``contrib/e_means`` at commit
# fc1095a9314f, used under the MIT license:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
An e-means clustering layer for deep networks.

This layer embeds mini-batch k-means with an exponentially weighted state into a
neural network: an **EMA codebook with hard assignments**. Every input vector is
assigned to its nearest centroid, so the layer's OUTPUT carries no gradient to
the input. The centroids are ``trainable=False`` and are moved only by the
in-``call`` update, which no optimizer and no ``add_loss`` term touches. Use
``KMeansLayer`` when gradients must reach the encoder through the assignment.

Architecture and Core Concepts:

The layer keeps, for every cluster, a position and a *usage* (an exponential
moving average of the number of points the cluster receives). One training call
is one step of the algorithm.

Key mechanisms include:

1.  **Hard Assignments:** Every row of the batch is assigned to its nearest
    centroid (largest dot product against the unit directions when
    ``spherical=True``), against one snapshot of the centroids for the whole
    batch. The output is built from that snapshot, before anything is updated.

2.  **Count-weighted EMA:** A cluster that received points moves towards their
    mean by the share of its new usage that the batch contributed. The step size
    ``alpha`` follows a cosine schedule from ``alpha0`` down to ``0.1 * alpha0``
    over ``total_steps`` updates. A cluster that received nothing keeps its
    position while its usage decays.

3.  **Revival:** Every 5 updates, clusters whose usage fell below a fraction of
    the mean usage are rebuilt by splitting a donor cluster, drawn in proportion
    to usage, into two nearly coincident halves.

4.  **Closing Mean:** Between ``begin_closing_pass()`` and ``finalize()`` the
    layer also records plain per-cluster sums and counts. ``finalize()`` sets
    every cluster that received points to the exact mean of those points.

To cluster an array instead of training inside a model, call :func:`fit_emeans`:
it resolves the recipe, draws the initial rows and the shuffles, runs the epochs
through the layer's own update and applies the closing mean.

Mathematical Foundation:

    With ``n_j`` points of summed value ``s_j`` assigned to cluster ``j`` in a
    batch, usage ``N_j`` and position ``c_j`` become::

        N_j' = (1 - alpha) * N_j + alpha * n_j
        c_j' = c_j + (alpha * n_j / N_j') * (s_j / n_j - c_j)

    At ``alpha == 1`` the old usage of a cluster with points is dropped
    (``N_j' = n_j``) and a cluster without points keeps its usage.

References:

    -   Bessa et al., 2026. e-means: outperforming k-means (in one-tenth the
        epochs). arXiv:2611.09501v1.
    -   The port target is faiss ``contrib/e_means`` at commit ``fc1095a9314f``.
        The tensor operations, and the deliberate deviations from that revision,
        are in :mod:`.emeans_ops`.

"""

import keras
import numbers
import numpy as np
from typing import Any, ClassVar, Dict, FrozenSet, Literal, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from . import emeans_ops
from ...utils.tensors import resolve_training_factor
from ...utils.validation import (
    float_in_range,
    non_negative_float,
    one_of,
    positive_int,
)
from .base import (
    Axis,
    BaseMixtureLayer,
    _check_with_core,
    _coerce_cluster_axis,
    normalize_cluster_axes,
    resolve_initializer_arg,
    resolve_prototype_initializer,
)
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

# ``base.OutputMode`` is not used: it names two modes, and this layer has a third.
EMeansOutputMode = Literal['assignments', 'mixture', 'indices']

# The variable dtypes the update is valid in. A pure float16 or bfloat16 policy makes
# the variables 16-bit, where the initial usage 2^-16 is a float16 subnormal and
# `(1 - alpha) * N + alpha * n` absorbs its increments.
_LEGAL_VARIABLE_DTYPES = frozenset({'float32', 'float64'})

# Key of the revival stream's state in a saved file, next to Keras' index keys.
_RNG_STORE_KEY = 'revival_rng'

# The algorithm's constants (revival cadence, split size, initial usage, default
# threshold) are module constants of ``emeans_ops``, as they are in the reference.

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.mixtures.emeans")
class EMeansLayer(BaseMixtureLayer):
    """E-means layer: hard-assignment mini-batch k-means with an EMA state.

    Each training call assigns the rows of the batch to their nearest centroid,
    returns an output built from those pre-update centroids, and then applies one
    update in place. With ``t`` the number of updates already applied and ``n``,
    ``s`` the per-cluster counts and sums of the batch::

        alpha  = alpha0 * (0.1 + 0.9 * (1 + cos(pi * t / total_steps)) / 2)
        N'     = (1 - alpha) * N + alpha * n
        c'     = c + (alpha * n / N') * (s / n - c)      # clusters with n > 0
        if (t + 1) % 5 == 0: split donors into the clusters with N' < tau * mean(N')
        t      = t + 1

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
        │  Readout: centroids                 │
        │  (unit directions if spherical)     │
        └────────────────┬────────────────────┘
                         │
                         ▼
        ┌─────────────────────────────────────┐
        │  Hard assignment, blockwise argmin  │
        │  against that one snapshot          │
        └────────┬──────────────┬─────────────┘
                 │              │
        (training only)         │
                 ▼              │
        ┌─────────────────┐     │
        │ Closing sums    │     │
        │ EMA update      │     │
        │ Revival (each 5)│     │
        │ step += 1       │     │
        └─────────────────┘     │
                                ▼
        ┌─────────────────────────────────────┐
        │  Output, from the snapshot:         │
        │  assignments, mixture or indices    │
        └─────────────────────────────────────┘

    **Limitations:**

    * *Non-finite rows are skipped.* A row with a NaN or infinite coordinate (after
      the cast to the variable dtype) is labelled 0, whatever the centroids are, and
      contributes nothing to the sums, the counts or the closing mean. The other rows
      of the batch are treated as if it were absent, and a batch with no finite row
      is a step with no points. Finite values large enough to overflow a per-cluster
      sum are not guarded.
    * *No gradient to the input.* The assignment is an argmin in all three output
      modes. A layer placed before this one receives nothing through it.
    * *Masks are ignored.* The layer declares no ``supports_masking`` and no
      ``compute_mask``. A padded timestep is a real point to the assignment, to the
      EMA and to the closing mean. Strip padding before this layer.
    * *Single replica only.* The state is written with ``assign`` inside ``call``,
      which under ``tf.distribute`` is replica-local, with no all-reduce to
      reconcile the replicas.
    * *TF32.* On a GPU with TensorFloat-32 enabled the assignment dot products are
      rounded to TF32, which moves near-tie labels. Disable TF32 in the process
      when that matters.
    * *Batch counts are accumulated in the variable dtype*, so under float32 they
      are exact only up to ``2^24`` rows per cluster per batch.
    * *Freezing is read when the update is traced.* Setting ``trainable = False``
      after a model's train function was built takes effect at the next
      ``compile()``.
    * *The revival random stream is not a weight.* ``.keras`` files, ``.weights.h5``
      files and copies of a model carry its state. ``get_weights()`` /
      ``set_weights()`` (and so ``EarlyStopping(restore_best_weights=True)``) and the
      legacy ``.h5`` format do not, and ``keras.models.clone_model`` starts a new
      stream, from ``random_seed`` or from a fresh seed when it is None.

    :param n_clusters: Number of clusters (K). Must be positive.
    :type n_clusters: int
    :param alpha0: Initial EMA step. Must be in (0, 1]. At 1 the first update
        replaces the state of every cluster that receives points.
    :type alpha0: float
    :param total_steps: Number of training calls the schedule spans. Must be
        positive. Past it, ``alpha`` stays at ``0.1 * alpha0``.
    :type total_steps: int
    :param unused_threshold: A cluster is unused when its usage is below this
        fraction of the mean usage. Must be non-negative; 0 disables revival. None
        resolves at ``build()`` to 0.1, or to 0 when there are at most 2 features.
        Defaults to None.
    :type unused_threshold: Optional[float]
    :param spherical: Assign by largest dot product against the unit directions of
        the centroids. The EMA state stays unnormalized. Input rows are expected to
        be normalized by the caller. Defaults to False.
    :type spherical: bool
    :param assignment_block: Number of centroids scored per matmul. Must be
        positive. Bounds the score buffer at ``(rows, assignment_block)``.
        Defaults to 4096.
    :type assignment_block: int
    :param output_mode: Output type: ``'assignments'`` for one-hot rows of width K,
        ``'mixture'`` for the assigned centroid (the unit direction when spherical),
        or ``'indices'`` for int32 labels without the cluster axes. Defaults to
        ``'assignments'``.
    :type output_mode: str
    :param cluster_axis: Axis or axes to perform clustering on. Negative values
        are supported. Defaults to -1.
    :type cluster_axis: Union[int, List[int]]
    :param centroid_initializer: Initializer for centroids. Supports ``'orthonormal'``.
        Algorithmically e-means starts from random rows of the data, which
        :meth:`reset_centroids` sets. Defaults to ``'orthonormal'``.
    :type centroid_initializer: Union[str, keras.initializers.Initializer]
    :param random_seed: Random seed for initialization and for the revival draws.
        Defaults to None.
    :type random_seed: Optional[int]
    :param kwargs: Additional keyword arguments for the Layer base class.
        ``autocast`` is fixed to False.

    :raises ValueError: If n_clusters, total_steps or assignment_block is not a
        positive integer.
    :raises ValueError: If alpha0 is not in (0, 1].
    :raises ValueError: If unused_threshold is negative.
    :raises ValueError: If spherical is not a bool.
    :raises ValueError: If output_mode is not ``'assignments'``, ``'mixture'`` or
        ``'indices'``.
    :raises ValueError: If random_seed is neither None nor an integer.
    :raises ValueError: If autocast=True is passed.
    """

    #: Legal ``output_mode`` values, declared once on the owning class.
    #: ``factory.validate_mixture_config`` reads it off ``MIXTURE_REGISTRY[type]['class']``.
    VALID_OUTPUT_MODES: ClassVar[FrozenSet[str]] = frozenset(
        {'assignments', 'mixture', 'indices'}
    )

    def __init__(
        self,
        n_clusters: int,
        alpha0: float,
        total_steps: int,
        unused_threshold: Optional[float] = None,
        spherical: bool = False,
        assignment_block: int = 4096,
        output_mode: EMeansOutputMode = 'assignments',
        cluster_axis: Axis = -1,
        centroid_initializer: Union[str, keras.initializers.Initializer] = 'orthonormal',
        random_seed: Optional[int] = None,
        **kwargs: Any
    ) -> None:
        # DECISION plan-2026-12-17T141331-7421668a/D-003: autocast is off and cannot be
        # turned on. Do not let Keras cast the input: under mixed_float16 a value of 70000
        # arrives as inf BEFORE call runs, and the in-call cast cannot undo it, so the
        # statistics would be corrupt. See decisions.md D-003.
        autocast = kwargs.pop("autocast", False)
        if autocast is not False:
            raise ValueError(
                f"EMeansLayer: autocast must be False, got {autocast!r}. The cluster "
                "statistics are accumulated from the input, which autocasting would "
                "round (or overflow) to the compute dtype first."
            )
        super().__init__(autocast=False, **kwargs)

        # One validation rule for the constructor AND the factory: `validate_config`
        # checks only the keys it is given and returns them coerced, so a numpy count
        # or a numpy float is stored as a builtin int / float and `get_config()` stays
        # JSON-safe.
        validated = self.validate_config(
            n_clusters=n_clusters,
            alpha0=alpha0,
            total_steps=total_steps,
            unused_threshold=unused_threshold,
            spherical=spherical,
            assignment_block=assignment_block,
            output_mode=output_mode,
            cluster_axis=cluster_axis,
            random_seed=random_seed,
        )

        self.n_clusters = validated['n_clusters']
        self.alpha0 = validated['alpha0']
        self.total_steps = validated['total_steps']
        self.unused_threshold = validated['unused_threshold']
        self.spherical = validated['spherical']
        self.assignment_block = validated['assignment_block']
        self.output_mode = validated['output_mode']
        self._init_cluster_axis(validated['cluster_axis'])
        self.centroid_initializer = resolve_initializer_arg(centroid_initializer)
        self.random_seed = validated['random_seed']

        # The stream of the revival draws. Its state is NOT an `add_weight` variable.
        self.seed_generator = keras.random.SeedGenerator(self.random_seed)

        # Weight placeholders; the weights themselves are created in build().
        self.centroids: Optional[keras.Variable] = None
        self.usage: Optional[keras.Variable] = None
        self.step: Optional[keras.Variable] = None
        self.pass_sums: Optional[keras.Variable] = None
        self.pass_counts: Optional[keras.Variable] = None
        self.closing_active: Optional[keras.Variable] = None

        # Build-time state: `unused_threshold` resolved against the feature count.
        # Never serialized, so a `None` stays a `None` in `get_config()`.
        self._threshold_resolved: Optional[float] = None
        # Eager copy of the schedule table, filled by the first eager update. Not a
        # weight and not saved.
        self._schedule_eager: Any = None

    @classmethod
    def validate_config(cls, **kwargs: Any) -> Dict[str, Any]:
        """Validate the constructor arguments that are given, and return them coerced.

        The single source of this layer's argument checks. ``__init__`` calls it with
        every named argument, and the factory calls it with the keys a caller passed.
        It validates ONLY the keys present in ``kwargs``.

        The VALUE contract is shared with the rest of the library through
        ``utils.validation``: ``bool`` is refused for every numeric argument, any
        ``numbers.Integral`` / ``numbers.Real`` is accepted and coerced to a builtin
        ``int`` / ``float``, and NaN and infinity are refused.

        :param kwargs: Any subset of the constructor's validated arguments.
        :type kwargs: Any
        :return: The coerced values, keyed by argument name.
        :rtype: Dict[str, Any]
        :raises ValueError: If any given argument is invalid.
        """
        owner = "EMeansLayer"
        validated: Dict[str, Any] = {}

        for name in ("n_clusters", "total_steps", "assignment_block"):
            if name in kwargs:
                validated[name] = _check_with_core(
                    kwargs[name], name, owner, positive_int,
                    "must be a positive integer",
                )
        if "alpha0" in kwargs:
            validated["alpha0"] = _check_with_core(
                kwargs["alpha0"], "alpha0", owner,
                lambda value, name, who: float_in_range(
                    value, name, who, low=0.0, high=1.0, closed="right"
                ),
                "must be in (0, 1]",
            )
        if "unused_threshold" in kwargs:
            threshold = kwargs["unused_threshold"]
            validated["unused_threshold"] = None if threshold is None else _check_with_core(
                threshold, "unused_threshold", owner,
                non_negative_float, "must be None or non-negative",
            )
        if "spherical" in kwargs:
            spherical = kwargs["spherical"]
            if not isinstance(spherical, bool):
                raise ValueError(
                    f"{owner}: spherical must be a bool, got {spherical!r}"
                )
            validated["spherical"] = spherical
        if "output_mode" in kwargs:
            # The legal set is read off THIS class, never from a shared literal: the
            # sibling layers have no 'indices' mode.
            validated["output_mode"] = one_of(
                kwargs["output_mode"], "output_mode", owner,
                legal=cls.VALID_OUTPUT_MODES,
            )
        if "cluster_axis" in kwargs:
            validated["cluster_axis"] = _coerce_cluster_axis(kwargs["cluster_axis"])
        if "random_seed" in kwargs:
            seed = kwargs["random_seed"]
            if seed is not None and (
                isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral)
            ):
                raise ValueError(
                    f"{owner}: random_seed must be None or an integer, got {seed!r}"
                )
            # A builtin int: `keras.random.SeedGenerator` refuses a numpy integer.
            validated["random_seed"] = None if seed is None else int(seed)

        return validated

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
        :raises ValueError: If the dtype policy makes the variables narrower than float32.
        """
        # DECISION plan-2026-12-17T141331-7421668a/D-003: refuse 16-bit variables. Do not
        # relax this to a warning: at float16 the initial usage 2^-16 is a subnormal and
        # the EMA stops moving. mixed_float16 / mixed_bfloat16 keep float32 variables and
        # pass. See decisions.md D-003.
        if self.variable_dtype not in _LEGAL_VARIABLE_DTYPES:
            raise ValueError(
                f"EMeansLayer needs float32 or float64 variables, got "
                f"{self.variable_dtype} from dtype policy {self.dtype_policy.name!r}. "
                "Use float32, float64, mixed_float16 or mixed_bfloat16."
            )
        if len(input_shape) < 2:
            raise ValueError(
                f"Input shape must have at least 2 dimensions, got {len(input_shape)}"
            )

        self.input_rank = len(input_shape)
        self.original_shape = list(input_shape)

        self._setup_cluster_axes()
        self.feature_dims = self._compute_feature_dims(input_shape)
        self.non_feature_dims = self._compute_non_feature_dims()

        # Only the cluster axes are pinned: the batch axis and every non-feature axis
        # stay free, which is what keeps a variable-length model working.
        self.input_spec = keras.layers.InputSpec(
            ndim=self.input_rank,
            axes={axis: input_shape[axis] for axis in self.cluster_axis},
        )

        self._threshold_resolved = emeans_ops.resolve_unused_threshold(
            self.unused_threshold, self.feature_dims
        )

        self._initialize_centroids()

        # autocast=False / explicit dtype: see BaseMixtureLayer's mixed-precision contract.
        # The two counters are int64: a float counter stops advancing at 2^24.
        self.usage = self.add_weight(
            name="usage",
            shape=(self.n_clusters,),
            initializer=keras.initializers.Constant(emeans_ops._INIT_USAGE),
            trainable=False,
            dtype=self.dtype,
            autocast=False
        )
        self.step = self.add_weight(
            name="step",
            shape=(),
            initializer="zeros",
            trainable=False,
            dtype="int64",
            autocast=False
        )
        self.pass_sums = self.add_weight(
            name="pass_sums",
            shape=(self.n_clusters, self.feature_dims),
            initializer="zeros",
            trainable=False,
            dtype=self.dtype,
            autocast=False
        )
        self.pass_counts = self.add_weight(
            name="pass_counts",
            shape=(self.n_clusters,),
            initializer="zeros",
            trainable=False,
            dtype="int64",
            autocast=False
        )
        self.closing_active = self.add_weight(
            name="closing_active",
            shape=(),
            initializer="zeros",
            trainable=False,
            dtype="int64",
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

        # A spherical run starts from unit rows, as the reference does. Wrapped into the
        # initializer, so build() still performs no assign.
        def unit_rows(shape: Any, dtype: Any = None) -> Any:
            return emeans_ops.normalize_rows(initializer(shape, dtype=dtype))

        self.centroids = self.add_weight(
            name="centroids",
            shape=(self.n_clusters, self.feature_dims),
            initializer=unit_rows if self.spherical else initializer,
            trainable=False,
            dtype=self.dtype,
            autocast=False
        )

    def _readout(self) -> keras.KerasTensor:
        """Snapshot of the coordinates that assignment and the output use.

        :return: Tensor ``(n_clusters, feature_dims)``: the centroids, or their unit
            directions when spherical. A later assign to ``centroids`` does not
            change it.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-12-17T141331-7421668a/D-014: every read of state in this class
        # is `keras.ops.copy`. Do not "simplify" to keras.ops.convert_to_tensor: on Keras
        # 3.8 it returns the Variable itself, so in eager a later assign changes the
        # "snapshot" and the output comes from post-update centroids. See decisions.md D-014.
        centroids = keras.ops.copy(self.centroids)
        return emeans_ops.normalize_rows(centroids) if self.spherical else centroids

    def _schedule_for(self, step: Any) -> Any:
        """The schedule table for an update reading ``step``, or None.

        :param step: The layer's step counter, as read by the update.
        :type step: Any
        :return: The cached float64 table in eager execution; None while a graph is
            being traced, where ``scheduled_alpha`` makes a constant of that graph.
        :rtype: Any
        """
        # DECISION plan-2026-12-17T141331-7421668a/D-019: cache the table for eager updates
        # only. Do not hand this tensor to a traced update (it would become a capture of
        # that graph) and do not make it an add_weight (it would be saved, O(total_steps)).
        # See decisions.md D-019.
        if type(step).__name__ != "EagerTensor":
            return None
        if self._schedule_eager is None:
            self._schedule_eager = emeans_ops.schedule_tensor(self.alpha0, self.total_steps)
        return self._schedule_eager

    def _assign_and_update(
        self,
        flat: keras.KerasTensor,
        factor: Any,
        readout: Optional[keras.KerasTensor] = None,
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Assign a batch of rows and, when training, apply one e-means update.

        The only implementation of the update, shared by ``call`` and by any
        host-side driver.

        :param flat: Rows ``(batch, feature_dims)`` in ``variable_dtype``. The batch
            size may be unknown or 0.
        :type flat: keras.KerasTensor
        :param factor: Training factor from ``resolve_training_factor``: ``None`` skips
            the update, the python float ``1.0`` applies it unmasked, a 0/1 scalar
            tensor applies it only where the value is 1. A frozen layer never updates.
        :type factor: Any
        :param readout: The snapshot to assign against, from :meth:`_readout`. None
            takes a fresh one. ``call`` passes its own, because it also builds the
            output from it.
        :type readout: Optional[keras.KerasTensor]
        :return: ``(scores, labels)`` against the pre-update snapshot: ``(batch,)``
            squared distances (``2 - 2 sim`` when spherical) and ``(batch,)`` int32.
            A row with a non-finite coordinate has label 0 and a meaningless score.
        :rtype: Tuple[keras.KerasTensor, keras.KerasTensor]
        """
        if readout is None:
            readout = self._readout()
        finite = keras.ops.all(keras.ops.isfinite(flat), axis=-1)
        flat = keras.ops.where(
            keras.ops.expand_dims(finite, axis=-1), flat, keras.ops.zeros_like(flat)
        )
        scores, labels = emeans_ops.assign_blockwise(
            flat, readout, self.assignment_block, self.spherical
        )
        labels = keras.ops.where(finite, labels, keras.ops.zeros_like(labels))
        if factor is None or not self.trainable:
            return scores, labels

        # `apply` is None on the python training=True path (exact, unmasked) and a
        # boolean scalar on the symbolic path, where it masks every write below.
        apply = None if isinstance(factor, float) else factor > 0

        def masked(new: Any, old: Any) -> Any:
            return new if apply is None else keras.ops.where(apply, new, old)

        step = keras.ops.copy(self.step)
        centroids = keras.ops.copy(self.centroids)
        usage = keras.ops.copy(self.usage)
        sums, counts = emeans_ops.batch_statistics(flat, labels, self.n_clusters, finite)

        # Closing-pass totals. They are taken from the batch statistics, before the EMA,
        # and revival below never touches them.
        closing = keras.ops.copy(self.closing_active) > 0
        if apply is not None:
            closing = keras.ops.logical_and(closing, apply)
        pass_sums = keras.ops.copy(self.pass_sums)
        pass_counts = keras.ops.copy(self.pass_counts)
        self.pass_sums.assign(keras.ops.where(closing, pass_sums + sums, pass_sums))
        self.pass_counts.assign(keras.ops.where(
            closing, pass_counts + keras.ops.cast(counts, "int64"), pass_counts
        ))

        alpha, decay, replace = emeans_ops.scheduled_alpha(
            self.alpha0, step, self.total_steps,
            dtype=self.variable_dtype, table=self._schedule_for(step),
        )
        new_centroids, new_usage = emeans_ops.ema_update(
            centroids, usage, sums, counts, alpha, decay, replace
        )

        if self._threshold_resolved > 0:
            new_centroids, new_usage = self._revive(
                new_centroids, new_usage, step, apply
            )

        self.centroids.assign(masked(new_centroids, centroids))
        self.usage.assign(masked(new_usage, usage))
        self.step.assign_add(1 if apply is None else keras.ops.cast(apply, "int64"))
        return scores, labels

    def _revive(
        self,
        centroids: keras.KerasTensor,
        usage: keras.KerasTensor,
        step: keras.KerasTensor,
        apply: Optional[keras.KerasTensor],
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Revive unused clusters when this update is on the revival cadence.

        Advances ``seed_generator`` only if a split is committed.

        :param centroids: Post-EMA positions ``(n_clusters, feature_dims)``.
        :type centroids: keras.KerasTensor
        :param usage: Post-EMA usage ``(n_clusters,)``.
        :type usage: keras.KerasTensor
        :param step: int64 scalar, the number of updates applied before this one.
        :type step: keras.KerasTensor
        :param apply: None when the update is unconditional, otherwise the boolean
            scalar that masks it.
        :type apply: Optional[keras.KerasTensor]
        :return: ``(centroids, usage)``, unchanged off cadence.
        :rtype: Tuple[keras.KerasTensor, keras.KerasTensor]
        """
        state = self.seed_generator.state
        state_before = keras.ops.copy(state)
        uniforms = keras.random.uniform(
            (self.n_clusters,), dtype="float64", seed=self.seed_generator
        )
        state_after = keras.ops.copy(state)

        on_cadence = keras.ops.equal(
            keras.ops.mod(step + 1, emeans_ops._CHECK_UNUSED_EVERY), 0
        )
        # DECISION plan-2026-12-17T141331-7421668a/D-017: only the pure computation is
        # inside the cond. Do not move the draw above or the state assign below into a
        # branch (they are variable writes), and do not compute the revival unguarded:
        # it cost 78% of a step at k=262144, d=256. See decisions.md D-017.
        revived_centroids, revived_usage, n_split = keras.ops.cond(
            on_cadence,
            lambda: emeans_ops.revive_unused(
                centroids, usage, uniforms, self._threshold_resolved
            ),
            lambda: (centroids, usage, keras.ops.zeros((), dtype="int32")),
        )
        split = keras.ops.logical_and(on_cadence, n_split > 0)
        if apply is not None:
            split = keras.ops.logical_and(split, apply)

        # DECISION plan-2026-12-17T141331-7421668a/D-004: the draw above runs on every
        # step, so the stream position is put back unless a split is committed. Do not
        # drop this assign: the stream would advance off cadence, on a cadence step with
        # nothing to split, and under a symbolic training=False. See decisions.md D-004.
        state.assign(keras.ops.where(split, state_after, state_before))

        return revived_centroids, revived_usage

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Forward pass performing e-means assignment and, when training, one update.

        :param inputs: Input tensor with arbitrary shape.
        :type inputs: keras.KerasTensor
        :param training: Boolean indicating training mode. The state changes only
            during training, and only while the layer is trainable.
        :type training: Optional[bool]
        :return: Output tensor based on output_mode.
        :rtype: keras.KerasTensor
        """
        # Cast in / cast out: see BaseMixtureLayer's mixed-precision contract. The input
        # arrives uncast (autocast is off), so this cast never follows a rounding.
        inputs = keras.ops.cast(inputs, self.variable_dtype)
        reshaped_inputs, leading_dims = self._reshape_for_clustering(inputs)

        # DECISION plan-2026-12-17T141331-7421668a/D-002: ONE snapshot, taken before the
        # update, serves both the assignment and the output. Do not read
        # self.centroids (or call _readout again) for the output below: the update has
        # already moved them by then, and 'mixture' would return post-update centroids
        # for pre-update labels. See decisions.md D-002.
        readout = self._readout()
        _, labels = self._assign_and_update(
            reshaped_inputs,
            resolve_training_factor(training, self.variable_dtype),
            readout,
        )

        if self.output_mode == 'indices':
            return keras.ops.reshape(labels, leading_dims)
        if self.output_mode == 'assignments':
            output = keras.ops.one_hot(labels, self.n_clusters, dtype=self.variable_dtype)
        else:  # output_mode == 'mixture'
            output = keras.ops.take(readout, labels, axis=0)

        return keras.ops.cast(self._reshape_output(output, leading_dims), self.compute_dtype)

    def compute_output_shape(
        self, input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Compute shape of layer output.

        :param input_shape: Shape of input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output tensor shape. ``indices`` drops every cluster axis.
        :rtype: Tuple[Optional[int], ...]
        """
        if self.output_mode != 'indices':
            return super().compute_output_shape(input_shape)
        # From `_cluster_axis_arg`: this method can run before build().
        axes = normalize_cluster_axes(self._cluster_axis_arg, len(input_shape))
        return tuple(dim for i, dim in enumerate(input_shape) if i not in axes)

    def compute_output_spec(
        self, inputs: keras.KerasTensor, training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Declare the shape and dtype of the output for symbolic calls.

        :param inputs: Symbolic input tensor.
        :type inputs: keras.KerasTensor
        :param training: Unused; present to match the signature of ``call``.
        :type training: Optional[bool]
        :return: Symbolic output, int32 for ``indices`` and ``compute_dtype`` otherwise.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-12-17T141331-7421668a/D-005: declare int32 here. Do not drop
        # this override: with compute_output_shape alone Keras declares compute_dtype,
        # and a consumer that trusts it rounds labels (4099 becomes 4100 in float16).
        # See decisions.md D-005.
        dtype = "int32" if self.output_mode == 'indices' else self.compute_dtype
        return keras.KerasTensor(self.compute_output_shape(inputs.shape), dtype=dtype)

    def get_config(self) -> Dict[str, Any]:
        """Get layer configuration for serialization.

        :return: Dictionary containing all layer configuration parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "n_clusters": self.n_clusters,
            "alpha0": self.alpha0,
            "total_steps": self.total_steps,
            "unused_threshold": self.unused_threshold,
            "spherical": self.spherical,
            "assignment_block": self.assignment_block,
            "output_mode": self.output_mode,
            # The pre-build axis, negatives preserved (see BaseMixtureLayer). Copied to
            # a plain list: Keras tracks a list attribute as a TrackedList, and
            # deep-copying that walks into `seed_generator` and fails to pickle.
            "cluster_axis": list(self._cluster_axis_arg),
            "centroid_initializer": (
                self.centroid_initializer if isinstance(self.centroid_initializer, str)
                else keras.initializers.serialize(self.centroid_initializer)
            ),
            "random_seed": self.random_seed
        })
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "EMeansLayer":
        """Create a layer instance from its serialized configuration.

        :param config: Configuration dictionary produced by ``get_config``.
        :type config: Dict[str, Any]
        :return: Reconstructed layer instance.
        :rtype: EMeansLayer
        """
        config = dict(config)
        if "centroid_initializer" in config and not isinstance(config["centroid_initializer"], str):
            config["centroid_initializer"] = keras.initializers.deserialize(
                config["centroid_initializer"]
            )
        return cls(**config)

    def save_own_variables(self, store: Any) -> None:
        """Write the layer's variables and the revival random stream into ``store``.

        The variables keep the index keys Keras gives them. The state of
        ``seed_generator`` is added under ``revival_rng``.

        :param store: Mapping the saver writes this layer's arrays into.
        :type store: Any
        """
        super().save_own_variables(store)
        # DECISION plan-2026-12-17T141331-7421668a/D-004: the stream state is saved and
        # loaded by hand. Do not drop this pair of overrides on the grounds that the
        # state is listed in `non_trainable_variables`: Keras 3.8 saves only the
        # `add_weight` variables, so a reloaded layer would replay its revival draws
        # from the start (and, with random_seed=None, from another seed). See
        # decisions.md D-004.
        store[_RNG_STORE_KEY] = self.seed_generator.state

    def load_own_variables(self, store: Any) -> None:
        """Restore what :meth:`save_own_variables` wrote.

        The keys are checked before anything is assigned, so a refused store leaves
        the layer as it was.

        :param store: Mapping holding this layer's saved arrays.
        :type store: Any
        :raises ValueError: If the keys of ``store`` are not exactly the index keys of
            the layer's variables plus ``revival_rng``.
        """
        variables = self._trainable_variables + self._non_trainable_variables
        expected = [str(index) for index in range(len(variables))] + [_RNG_STORE_KEY]
        found = sorted(store.keys())
        if found != sorted(expected):
            raise ValueError(
                f"Layer {self.name!r} (EMeansLayer, built={self.built}) expected the "
                f"saved keys {expected}, got {found}. The index keys are the layer's "
                f"variables {[v.name for v in variables]} and {_RNG_STORE_KEY!r} is "
                "the state of the revival random stream."
            )
        for index, variable in enumerate(variables):
            variable.assign(store[str(index)])
        self.seed_generator.state.assign(store[_RNG_STORE_KEY])

    @property
    def cluster_centers(self) -> Optional[keras.KerasTensor]:
        """Get current cluster centers.

        :return: Tensor of shape ``(n_clusters, feature_dims)`` or None if not built.
            In spherical mode these are the unit directions; the unnormalized EMA
            positions stay in ``centroids``.
        :rtype: Optional[keras.KerasTensor]
        """
        return self._readout() if self.built else None

    def begin_closing_pass(self) -> None:
        """Start recording per-cluster sums and counts for the closing mean.

        Every training call from here until :meth:`finalize` adds its batch to the
        accumulators, which start at zero. Calling it again restarts the pass.

        :raises ValueError: If the layer is not built.
        """
        if not self.built:
            raise ValueError("Layer must be built before starting a closing pass")
        self.pass_sums.assign(keras.ops.zeros_like(self.pass_sums))
        self.pass_counts.assign(keras.ops.zeros_like(self.pass_counts))
        self.closing_active.assign(1)

    def finalize(self) -> None:
        """End the closing pass and write the closing mean into ``centroids``.

        A cluster that received points during the pass becomes the unweighted mean
        of those points, also if it was revived in between; any other cluster keeps
        its EMA position. In spherical mode every row is normalized.

        :raises ValueError: If the layer is not built or no closing pass is active.
        """
        if not self.built:
            raise ValueError("Layer must be built before finalizing")
        if int(keras.ops.convert_to_numpy(self.closing_active)) != 1:
            raise ValueError(
                "No closing pass is active. Call begin_closing_pass(), run the last "
                "epoch with training=True, then call finalize()."
            )
        self.centroids.assign(emeans_ops.closing_mean(
            keras.ops.copy(self.pass_sums),
            keras.ops.copy(self.pass_counts),
            keras.ops.copy(self.centroids),
            self.spherical,
        ))
        self.closing_active.assign(0)

    def reset_centroids(self, new_centroids: Any) -> None:
        """Start a new run from the given centroids.

        What is restored, exactly:

        - ``centroids``: set to ``new_centroids`` (any array-like of shape
          ``(n_clusters, feature_dims)``), normalized to unit rows when spherical.
        - ``usage``: back to its initial value ``2^-16``.
        - ``step``: zero, so the schedule restarts at ``alpha0``.
        - ``pass_sums``, ``pass_counts``, ``closing_active``: zero, so no closing
          pass is active.

        What is NOT restored: the position of the revival random stream.

        Unlike ``KMeansLayer.reset_centroids`` the argument is required. There is no
        redraw branch: e-means is initialized from random rows of the data, which
        only the caller has, and a random normal draw would be a different algorithm.

        :param new_centroids: Array-like of shape ``(n_clusters, feature_dims)``.
        :type new_centroids: Any
        :raises ValueError: If new_centroids has wrong shape, contains a NaN or
            infinite value, or the layer is not built.
        """
        if not self.built:
            raise ValueError("Layer must be built before resetting centroids")

        values = self._coerce_reset_value(
            new_centroids, (self.n_clusters, self.feature_dims), "new_centroids"
        )
        if not np.isfinite(keras.ops.convert_to_numpy(values)).all():
            raise ValueError(
                "new_centroids contains NaN or infinite values (checked after the "
                f"conversion to {self.variable_dtype}). One NaN centroid sends every "
                "Euclidean label to 0."
            )
        self.centroids.assign(
            emeans_ops.normalize_rows(values) if self.spherical else values
        )
        self.usage.assign(keras.ops.full_like(self.usage, emeans_ops._INIT_USAGE))
        self.step.assign(0)
        self.pass_sums.assign(keras.ops.zeros_like(self.pass_sums))
        self.pass_counts.assign(keras.ops.zeros_like(self.pass_counts))
        self.closing_active.assign(0)

# ---------------------------------------------------------------------


def fit_emeans(
    x: Any,
    k: int,
    nepochs: float = 5,
    batch_law: str = 'auto',
    batch_size: Optional[int] = None,
    alpha0: Optional[float] = None,
    unused_threshold: Optional[float] = None,
    spherical: bool = False,
    max_points_per_centroid: Optional[int] = None,
    seed: int = 1234,
    assignment_block: int = 4096,
) -> Tuple[EMeansLayer, np.ndarray, Dict[str, Any]]:
    """Cluster the rows of an array with e-means.

    A host-side loop around one float32 :class:`EMeansLayer`, following
    ``NumpyEmeans.train`` of the port target: initial centroids are random rows
    (all rows, in order, when there are exactly ``k``), every epoch visits the rows
    in a fresh permutation in batches of the recipe size with the remainder batch
    kept, and the last epoch is the closing pass, whose per-cluster means become
    the centroids. Initial rows and permutations are the ones the reference draws
    for the same ``seed``; revival draws come from the layer's own stream, seeded
    with ``seed``, so they are reproducible but not the reference's.

    The driver is TensorFlow-only (it compiles the update with ``tf.function``).
    The returned layer is plain ``keras.ops``.

    :param x: Array-like ``(n, d)``, converted to float32. With
        ``max_points_per_centroid`` only the kept rows are read, so a memory-mapped
        array, or a lazy one that takes a sorted index array (h5py), is not loaded
        whole. The training rows must be finite in float32. In
        spherical mode the caller normalizes the rows.
    :type x: Any
    :param k: Number of clusters, at most the number of training rows.
    :type k: int
    :param nepochs: Epoch budget, positive, may be fractional. Defaults to 5.
    :type nepochs: float
    :param batch_law: ``'auto'``, ``'quality'`` or ``'throughput'``, see
        :func:`~.emeans_ops.resolve_emeans_recipe`. Defaults to ``'auto'``.
    :type batch_law: str
    :param batch_size: Rows per update; None uses the batch law. Defaults to None.
    :type batch_size: Optional[int]
    :param alpha0: Initial EMA step in (0, 1]; None uses the step law. Defaults to None.
    :type alpha0: Optional[float]
    :param unused_threshold: Revival threshold; 0 disables revival, None picks it
        from ``d``. Defaults to None.
    :type unused_threshold: Optional[float]
    :param spherical: Assign by largest dot product and return unit centroids.
        Defaults to False.
    :type spherical: bool
    :param max_points_per_centroid: When given and ``n > max_points_per_centroid * k``,
        train on a random subset of that many rows, drawn from ``seed``. The recipe
        is resolved for the kept rows. Defaults to None (all rows).
    :type max_points_per_centroid: Optional[int]
    :param seed: Seed of the subset, the initial rows, the permutations and the
        revival draws. An integer in ``[0, 2^32)``. Defaults to 1234.
    :type seed: int
    :param assignment_block: Number of centroids scored per matmul. Defaults to 4096.
    :type assignment_block: int
    :return: ``(layer, labels, info)``. ``layer`` is the fitted layer in ``'indices'``
        mode: ``layer(rows)`` labels new rows and ``layer.cluster_centers`` holds the
        centroids. ``labels`` is int64 ``(n,)``, the assignment of each row during the
        closing pass (made against the moving centroids, so it can differ from
        ``layer(x)``), and -1 for a row the closing pass did not visit: a row left
        out by ``max_points_per_centroid``, or any row outside the prefix when
        ``nepochs < 1``. ``info`` holds ``'recipe'``, the dict of
        :func:`~.emeans_ops.resolve_emeans_recipe`, and ``'objective'``, a float64
        array with the summed squared distance (``2 - 2 sim`` when spherical) of
        each epoch, measured against the moving centroids.
    :rtype: Tuple[EMeansLayer, np.ndarray, Dict[str, Any]]
    :raises ValueError: If ``x`` is not two-dimensional, if there are fewer training
        rows than ``k``, if a training row contains NaN or an infinite value, if
        ``nepochs`` gives a run with no update, or if any other argument is invalid.
        All checks run before the first update.
    """
    owner = "fit_emeans"
    k = positive_int(k, "k", owner)
    if max_points_per_centroid is not None:
        max_points_per_centroid = positive_int(
            max_points_per_centroid, "max_points_per_centroid", owner
        )
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, numbers.Integral)
        or not 0 <= seed < 2 ** 32
    ):
        raise ValueError(f"{owner}: seed must be an integer in [0, 2^32), got {seed!r}")
    seed = int(seed)

    if not hasattr(x, "shape"):
        x = np.asarray(x, dtype=np.float32)
    if len(x.shape) != 2:
        raise ValueError(f"{owner}: x must have shape (n, d), got shape {tuple(x.shape)}")
    n_given, d = int(x.shape[0]), int(x.shape[1])

    # DECISION plan-2026-12-17T141331-7421668a/D-021: convert only what cannot be indexed
    # by rows with an index array (a tf.Tensor refuses one, a DataFrame would select
    # columns). Do not np.asarray every non-ndarray: an h5py or zarr array would be read
    # whole before max_points_per_centroid drops its rows. See decisions.md D-021.
    if not isinstance(x, np.ndarray) and (
        hasattr(x, "numpy") or hasattr(x, "iloc") or not hasattr(x, "__getitem__")
    ):
        x = np.asarray(x)

    # The subset comes first: the scaling laws are functions of the rows trained on.
    keep = None
    if max_points_per_centroid is not None and n_given > max_points_per_centroid * k:
        keep = np.random.default_rng(seed % 2 ** 64).choice(
            n_given, max_points_per_centroid * k, replace=False, shuffle=False
        )
        keep.sort()
    n = n_given if keep is None else len(keep)

    recipe = emeans_ops.resolve_emeans_recipe(
        n, k, d,
        nepochs=nepochs,
        batch_law=batch_law,
        batch_size=batch_size,
        alpha0=alpha0,
        unused_threshold=unused_threshold,
    )
    rows = np.ascontiguousarray(x if keep is None else x[keep], dtype=np.float32)
    non_finite = n - int(np.count_nonzero(np.isfinite(rows).all(axis=1)))
    if non_finite:
        raise ValueError(
            f"{owner}: {non_finite} of the {n} training rows contain NaN or infinite "
            "values (checked after the conversion to float32). Remove or impute them."
        )

    layer = EMeansLayer(
        n_clusters=k,
        alpha0=recipe["alpha0"],
        total_steps=recipe["total_steps"],
        unused_threshold=recipe["unused_threshold"],
        spherical=spherical,
        assignment_block=assignment_block,
        output_mode='indices',
        # Overwritten by the initial rows below, so nothing is drawn here.
        centroid_initializer='zeros',
        random_seed=seed,
        dtype='float32',
    )
    layer.build((None, d))
    layer.reset_centroids(
        rows if n == k else rows[np.random.RandomState(seed).permutation(n)[:k]]
    )

    # DECISION plan-2026-12-17T141331-7421668a/D-008: TensorFlow in this host-side driver
    # only, imported here. Do not replace the loop with model.fit (dummy loss, no
    # trainable weights) or with a NumPy update (a second implementation that drifts),
    # and do not drop the input_signature: every remainder batch would retrace.
    # See decisions.md D-008.
    import tensorflow as tf

    @tf.function(input_signature=[tf.TensorSpec([None, d], tf.float32)])
    def update(batch: Any) -> Any:
        return layer._assign_and_update(batch, 1.0)

    trained_labels = np.full(n, -1, dtype=np.int64)
    objective = []
    size = recipe["batch_size"]
    last = len(recipe["epoch_rows"]) - 1
    for epoch, visited in enumerate(recipe["epoch_rows"]):
        if epoch == last:
            layer.begin_closing_pass()
        order = np.random.RandomState(emeans_ops.epoch_seed(seed, epoch)).permutation(n)
        total = 0.0
        for begin in range(0, visited, size):
            index = order[begin:min(begin + size, visited)]
            scores, batch_labels = update(rows[index])
            total += float(scores.numpy().sum(dtype=np.float64))
            if epoch == last:
                trained_labels[index] = batch_labels.numpy()
        objective.append(total)
    layer.finalize()

    if keep is None:
        labels = trained_labels
    else:
        labels = np.full(n_given, -1, dtype=np.int64)
        labels[keep] = trained_labels

    return layer, labels, {
        "recipe": recipe,
        "objective": np.asarray(objective, dtype=np.float64),
    }

# ---------------------------------------------------------------------
