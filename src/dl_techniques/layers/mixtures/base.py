"""
Shared cluster-axis machinery for the mixture / clustering layers.

This module holds the axis-handling code that ``GMMLayer`` and ``KMeansLayer``
previously carried as verbatim duplicates. Both layers share the exact same
notion of a *cluster axis*: one or more input axes whose dimensions are flattened
into a single feature vector, over which prototypes (mixture components or
centroids) are defined, and which are collapsed to a single prototype axis in the
layer's output. ``EMeansLayer`` subclasses the same base and adds a third output
mode, ``'indices'``, which it handles in its own overrides.

Two classes are provided:

1.  ``_ClusterAxisMixin`` -- a stateless, ``__init__``-free mixin holding the six
    shared methods. It owns no attributes; it *reads* attributes that the
    concrete layer (or ``BaseMixtureLayer``) is responsible for setting.

2.  ``BaseMixtureLayer`` -- the abstract Keras ``Layer`` seat that composes the
    mixin with ``keras.layers.Layer``, declares ``call`` abstract, initializes
    the four build-derived placeholders the mixin reads, and provides
    ``_init_cluster_axis`` for the shared constructor-side axis intake.

Two module-level helpers hold the prototype-initializer handling that the two
concrete layers also carried verbatim: :func:`resolve_initializer_arg`
(``__init__``-time, preserves the ``'orthonormal'`` string) and
:func:`resolve_prototype_initializer` (``build()``-time, resolves it to a
concrete initializer with a documented fallback).

Note on the pre-build / post-build cluster-axis split (load-bearing):

-   ``self._cluster_axis_arg`` is the ORIGINAL constructor value, negative axes
    preserved, never mutated. It is what ``get_config()`` serializes and what
    ``compute_output_shape()`` normalizes locally, because that method may run
    BEFORE ``build()`` during functional-API tracing.
-   ``self.cluster_axis`` is the ``build()``-mutated form: positive and sorted.
    It is what ``build()`` and ``call()`` read.

These two must not be conflated. See the inline ``DECISION`` comments below.

Note on ``RBFLayer``: it is deliberately NOT a member of this hierarchy. It has
no ``cluster_axis`` concept and is left untouched.
"""

import keras
import numpy as np
import numbers
from abc import ABC, abstractmethod
from typing import Optional, List, Any, Tuple, Union, Literal, Sequence

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from ...utils.logger import logger
from ...initializers.orthonormal_initializer import OrthonormalInitializer

# ---------------------------------------------------------------------

# Type aliases shared by ``GMMLayer`` and ``KMeansLayer``, which import them from here.
# ``EMeansLayer`` imports ``Axis`` and declares its own three-value mode literal.
# ``RBFLayer`` deliberately does NOT use ``OutputMode``: it is outside this hierarchy and
# its legal set is the disjoint ``{'basis', 'normalized'}``. See the D-003 amendment in
# ``factory.py`` -- the vocabularies are per class and must stay separate.
OutputMode = Literal['assignments', 'mixture']
Axis = Union[int, Sequence[int]]

# Scale of the fresh normal draw used by the no-argument reset of a prototype weight
# (``KMeansLayer.reset_centroids``, ``GMMLayer.reset_parameters``). Small on purpose: a
# reset seeds prototypes near the origin and lets the update carry them out to the data,
# rather than starting them at unit scale in a direction the data may not occupy. It was
# `_RESET_CENTROID_SCALE` in ``kmeans.py`` and a bare ``0.1`` in ``gmm.py``; one number,
# one name, one home.
_RESET_PROTOTYPE_SCALE = 0.1


# ---------------------------------------------------------------------
# Cluster-axis intake and normalization
# ---------------------------------------------------------------------


def _coerce_cluster_axis(value: Any) -> List[int]:
    """Validate a constructor ``cluster_axis`` and return it as a list of builtin ints.

    Accepts one integer or a non-empty sequence of integers (lists, tuples and numpy
    arrays), including numpy integers, which a config round trip or an array shape can
    produce. Refuses ``bool`` (``isinstance(True, numbers.Integral)`` is True, so a
    YAML ``cluster_axis: true`` would otherwise become axis 1), floats, strings and the
    empty sequence -- the empty sequence used to build happily and then raise
    ``IndexError`` inside ``call``.

    :param value: The constructor's ``cluster_axis`` argument.
    :type value: Any
    :return: The axes as a fresh list of Python ``int``.
    :rtype: List[int]
    :raises ValueError: If the value is not one integer or a non-empty sequence of
        integers.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"cluster_axis must be an integer or a sequence of integers, got bool "
            f"({value!r}). YAML's unquoted `true`/`false` load as bools."
        )
    if isinstance(value, numbers.Integral):
        candidates: List[Any] = [value]
    elif isinstance(value, (str, bytes)):
        raise ValueError(
            f"cluster_axis must be an integer or a sequence of integers, got {value!r}"
        )
    else:
        try:
            candidates = list(value)
        except TypeError:
            raise ValueError(
                "cluster_axis must be an integer or a sequence of integers, got "
                f"{type(value).__name__} ({value!r})"
            ) from None

    if not candidates:
        raise ValueError(
            "cluster_axis must name at least one axis, got an empty sequence"
        )

    axes: List[int] = []
    for item in candidates:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Integral):
            raise ValueError(
                "cluster_axis entries must be integers, got "
                f"{type(item).__name__} ({item!r}) in {value!r}"
            )
        axes.append(int(item))
    return axes


def normalize_cluster_axes(axis_arg: Sequence[int], rank: int) -> List[int]:
    """Normalize a constructor ``cluster_axis`` against a concrete input rank.

    The single source of the normalization, called by BOTH ``_setup_cluster_axes``
    (at ``build()``) and ``compute_output_shape`` (which can run before ``build()``).
    The order of the checks is load-bearing: negatives are resolved first, so
    ``cluster_axis=-3`` on a rank-3 input reaches the batch-axis guard below rather
    than a bare range error.

    :param axis_arg: The as-passed axes, negatives preserved.
    :type axis_arg: Sequence[int]
    :param rank: Rank of the input the axes are normalized against.
    :type rank: int
    :return: The axes as positive, sorted, duplicate-free Python ints.
    :rtype: List[int]
    :raises ValueError: If an axis resolves to the batch axis (0), is out of range,
        or is named twice.
    """
    axes = [axis if axis >= 0 else rank + axis for axis in axis_arg]

    # DECISION plan-2026-08-26T061816-c515641a/D-007: axis 0 is the BATCH axis and can
    # never be a cluster axis. Checked HERE -- after the negative-to-positive
    # normalization above and BEFORE the generic range check below -- because
    # cluster_axis=-3 on a rank-3 input normalizes to 0, and a guard written against
    # the raw constructor value would pass it. Ordered first so axis 0 gets the
    # batch-axis message rather than the shape/range one. Removing this guard restores
    # the measured pre-fix behaviour: on a STATIC-batch model it builds and runs while
    # fitting prototypes ACROSS samples, so perturbing one sample changed another
    # sample's output by 0.787 max abs -- silent cross-sample leakage, not an error.
    if 0 in axes:
        raise ValueError(
            f"cluster_axis resolves to the batch axis (axis 0): "
            f"cluster_axis={list(axis_arg)} normalizes to "
            f"{sorted(axes)} on a rank-{rank} input. "
            f"Clustering over the batch axis breaks batch independence -- "
            f"prototypes are fitted across samples, so one sample's values leak "
            f"into another sample's output. Use a non-batch axis "
            f"(1..{rank - 1}, or the negative aliases "
            f"-1..-{rank - 1})."
        )

    if not all(0 <= axis < rank for axis in axes):
        raise ValueError(f"Invalid cluster_axis: {axes} for input rank {rank}")

    if len(set(axes)) != len(axes):
        raise ValueError(
            f"cluster_axis names a duplicate axis: cluster_axis={list(axis_arg)} "
            f"normalizes to {sorted(axes)} on a rank-{rank} input. A repeated axis "
            f"makes the forward permutation invalid (the transpose would fail inside "
            f"call). Name each axis once."
        )

    return sorted(axes)

def _check_with_core(value: Any, name: str, owner: str, check: Any, core: str) -> Any:
    """Run a shared validation helper and re-raise with this layer's own message core.

    The VALUE contract comes from ``utils.validation`` -- ``bool`` refused, numpy
    integers and reals accepted and coerced to builtin ``int`` / ``float``, NaN and
    infinity refused -- so every layer validates the same way. The MESSAGE keeps the
    wording that layer's callers and tests already read (``"must be positive"``,
    ``"must be in [0, 1)"``, ...), prefixed with the owner.

    :param value: The caller's value.
    :type value: Any
    :param name: Argument name.
    :type name: str
    :param owner: Class name, for the message.
    :type owner: str
    :param check: A ``utils.validation`` helper, called as ``check(value, name, owner)``.
    :type check: Any
    :param core: The rule wording, e.g. ``"must be positive"``.
    :type core: str
    :return: The coerced value.
    :rtype: Any
    :raises ValueError: With the message ``"{owner}: {name} {core}, got {value!r}"``.
    """
    try:
        return check(value, name, owner)
    except ValueError:
        raise ValueError(f"{owner}: {name} {core}, got {value!r}") from None


# ---------------------------------------------------------------------
# One-time process notices
# ---------------------------------------------------------------------

# Keys of the notices already emitted in this process. A notice that describes a
# PROPERTY OF THE CODE (an inert argument, a regularizer that reads the wrong tensor)
# is process-wide information: emitting it again for every construction, every
# ``from_config`` and every ``clone_model`` is noise, and it makes the anchor's
# "warn once" wording false.
_ANNOUNCED: set = set()


def announce_once(key: str, message: str, *, level: str = "warning") -> bool:
    """Log ``message`` through the package logger at most once per process.

    :param key: Stable identifier of the notice; the second call with the same key is
        a no-op.
    :type key: str
    :param message: The full message to log.
    :type message: str
    :param level: Logger method name, ``'warning'`` or ``'info'``.
    :type level: str
    :return: ``True`` when the message was emitted, ``False`` when it was suppressed.
    :rtype: bool
    """
    if key in _ANNOUNCED:
        return False
    _ANNOUNCED.add(key)
    getattr(logger, level)(message)
    return True


def _reset_announcements() -> None:
    """Forget every one-time notice emitted so far.

    Test hook. It exists so the tests that assert on a one-time notice do not depend
    on collection order: without it, whichever test constructs the layer first would
    silently consume the notice and the others would see none.
    """
    _ANNOUNCED.clear()

# ---------------------------------------------------------------------


def resolve_initializer_arg(
    value: Union[str, keras.initializers.Initializer]
) -> Union[str, keras.initializers.Initializer]:
    """Resolve a prototype-initializer constructor argument, preserving ``'orthonormal'``.

    Shared by ``GMMLayer.__init__`` (``mean_initializer``) and
    ``KMeansLayer.__init__`` (``centroid_initializer``). The return value is what
    ``get_config()`` serializes and what :func:`resolve_prototype_initializer`
    consumes at ``build()``, so the string passthrough must survive both.

    :param value: An initializer alias string or an ``Initializer`` instance.
    :type value: Union[str, keras.initializers.Initializer]
    :return: ``value`` unchanged when it is the string ``'orthonormal'`` (any
        case); otherwise ``keras.initializers.get(value)``.
    :rtype: Union[str, keras.initializers.Initializer]
    :raises ValueError: Propagated from ``keras.initializers.get`` for an
        unknown alias.
    """
    # DECISION plan_2026-06-08_57a975d1/D-002: do NOT replace this with a bare
    # keras.initializers.get(value). 'orthonormal' is not a registered keras alias
    # (OrthonormalInitializer registers as
    # dl_techniques.initializers.orthonormal_initializer>OrthonormalInitializer,
    # resolved 2026-08-29 with keras.saving.get_registered_name; it was
    # Custom>OrthonormalInitializer when this was written, and that key is still
    # bound as a legacy alias), so
    # get('orthonormal') raises. Keep the string and let build() resolve it via
    # resolve_prototype_initializer (which handles both the string and an
    # Initializer instance). See D-001.
    if isinstance(value, str) and value.lower() == 'orthonormal':
        return value
    return keras.initializers.get(value)


def resolve_prototype_initializer(
    value: Union[str, keras.initializers.Initializer],
    count: int,
    count_name: str,
    feature_dims: int,
    seed: Optional[int],
) -> keras.initializers.Initializer:
    """Turn a stored prototype-initializer argument into a concrete initializer.

    Shared by ``GMMLayer._initialize_means`` and
    ``KMeansLayer._initialize_centroids``. An orthonormal request is honoured only
    when the prototype matrix is not wider than it is tall, since
    ``OrthonormalInitializer`` cannot produce ``count`` mutually orthonormal rows in
    ``feature_dims`` dimensions.

    Three cases:

    * the string alias ``'orthonormal'`` becomes ``OrthonormalInitializer(seed=seed)``;
    * an ``OrthonormalInitializer`` INSTANCE (or a subclass of one) is returned
      UNCHANGED when it fits -- the caller's ``gain`` and ``seed`` are the caller's,
      and D-013 exists precisely to admit a subclass;
    * any other initializer is returned unchanged, except that a seedless one is
      rebuilt with ``seed`` when the caller passed ``random_seed``.

    The stored constructor value is never modified, so ``get_config()`` still
    serializes what the caller passed.

    :param value: The stored initializer, as produced by
        :func:`resolve_initializer_arg`.
    :type value: Union[str, keras.initializers.Initializer]
    :param count: Number of prototype rows (``n_components`` / ``n_clusters``).
    :type count: int
    :param count_name: The caller's public name for ``count``; used verbatim in
        the fallback warning so each layer reports its own vocabulary.
    :type count_name: str
    :param feature_dims: Width of the prototype matrix.
    :type feature_dims: int
    :param seed: Random seed forwarded to the constructed initializer.
    :type seed: Optional[int]
    :return: ``OrthonormalInitializer(seed=seed)`` when the string alias is given
        and fits; the caller's own orthonormal instance when one is given and fits;
        ``keras.initializers.GlorotNormal(seed=seed)`` (with a logged warning) when
        orthonormal is requested but does not fit; otherwise ``value``, rebuilt with
        ``seed`` when it is seedless and ``seed`` is not ``None``.
    :rtype: keras.initializers.Initializer
    """
    # DECISION plan-2026-08-26T061816-c515641a/D-013: detect orthonormal with isinstance,
    # not a `__class__.__name__ == 'OrthonormalInitializer'` string sniff. MEASURED to agree
    # with the sniff on the string alias, an OrthonormalInitializer instance, GlorotNormal
    # and HeOrthonormalInitializer; it differs only on a SUBCLASS, which the sniff rejected
    # and isinstance accepts. Do NOT restore the sniff: it silently gives a subclass the
    # non-orthonormal path, skipping the count <= feature_dims feasibility check that is the
    # only thing standing between an over-wide request and a failed init.
    is_alias = isinstance(value, str) and value.lower() == 'orthonormal'
    is_orthonormal = is_alias or isinstance(value, OrthonormalInitializer)

    if is_orthonormal:
        if count <= feature_dims:
            # An INSTANCE that fits is the caller's: keep its gain, its seed and its
            # class. Replacing it with a fresh OrthonormalInitializer(seed=seed) threw
            # away all three (measured: OrthonormalInitializer(gain=3.0, seed=7) came
            # back as gain 1.0, seed None, base class).
            return value if not is_alias else OrthonormalInitializer(seed=seed)

        logger.warning(
            f"{count_name} ({count}) > feature_dims ({feature_dims}), "
            "falling back to glorot_normal initializer"
        )
        return keras.initializers.GlorotNormal(seed=seed)

    return _seeded_initializer(value, seed)


def _seeded_initializer(
    value: keras.initializers.Initializer, seed: Optional[int]
) -> keras.initializers.Initializer:
    """Return ``value`` rebuilt with ``seed`` when it is seedless and a seed was asked for.

    ``random_seed`` is documented as the "Random seed for initialization", but it only
    ever reached the orthonormal path: ``KMeansLayer(4, centroid_initializer='glorot_normal',
    random_seed=1)`` built twice gave two different codebooks (measured). The rebuild is
    local to ``build()``; the stored constructor value keeps its own ``seed=None``, so
    ``get_config()`` is unchanged.

    :param value: A non-orthonormal initializer instance.
    :type value: keras.initializers.Initializer
    :param seed: The layer's ``random_seed``; ``None`` returns ``value`` unchanged.
    :type seed: Optional[int]
    :return: ``value``, or a copy of it carrying ``seed``.
    :rtype: keras.initializers.Initializer
    """
    if seed is None or not isinstance(value, keras.initializers.Initializer):
        return value
    try:
        config = value.get_config()
    except Exception:  # a custom initializer without a usable config
        return value
    if not isinstance(config, dict) or config.get("seed", False) is not None:
        return value
    try:
        return type(value).from_config({**config, "seed": seed})
    except Exception:  # an initializer whose from_config rejects a seed
        return value

# ---------------------------------------------------------------------


class _ClusterAxisMixin:
    """Stateless mixin providing shared cluster-axis geometry.

    This class deliberately defines no ``__init__`` and owns no state. It is a
    pure behavior bundle, mixed in ahead of ``keras.layers.Layer`` in the MRO so
    that its methods win over the base ``Layer`` implementations
    (notably ``compute_output_shape``) without perturbing ``Layer.__init__``.

    **Interface contract.** Every method here reads attributes it does not set.
    A host class MUST provide:

    :ivar output_mode: ``'assignments'`` or ``'mixture'``; set in ``__init__``. A
        subclass with a further mode (``EMeansLayer``: ``'indices'``) must handle
        that mode in its own shape and reshape code.
    :ivar _cluster_axis_arg: ``List[int]``, the as-passed constructor axes with
        negative values preserved; set in ``__init__``, never mutated.
    :ivar cluster_axis: ``List[int]``, normalized to positive and sorted by
        ``_setup_cluster_axes()`` during ``build()``.
    :ivar input_rank: ``int``, set in ``build()``.
    :ivar feature_dims: ``int``, set in ``build()``.
    :ivar non_feature_dims: ``List[int]``, set in ``build()``.
    :ivar original_shape: ``List[int]``, set in ``build()``.
    :ivar _n_prototypes: ``int`` property; the per-layer prototype count
        (see ``BaseMixtureLayer._n_prototypes``).

    Failure mode: reading any of the ``build()``-derived attributes before
    ``build()`` has run raises ``TypeError`` on the ``None`` placeholder. The one
    method safe to call pre-build is ``compute_output_shape``, which is written
    against ``_cluster_axis_arg`` precisely for that reason.
    """

    def _setup_cluster_axes(self) -> None:
        """Setup and validate cluster axes.

        :raises ValueError: If any cluster axis resolves to the batch axis, is out of
            range for ``self.input_rank``, or is named twice.
        """
        # DECISION plan_2026-06-14_7384c2e3/D-003: re-derive from the ORIGINAL constructor
        # value (_cluster_axis_arg), not in-place on self.cluster_axis. This makes build()
        # idempotent -- a second build() re-normalizes from the stable source instead of
        # double-shifting an already-positive axis (which would corrupt cluster_axis).
        # The normalization itself lives in `normalize_cluster_axes`, shared with
        # `compute_output_shape`, so the two can never disagree.
        self.cluster_axis = normalize_cluster_axes(self._cluster_axis_arg, self.input_rank)

    def _compute_feature_dims(self, input_shape: Tuple[Optional[int], ...]) -> int:
        """Compute total feature dimensions.

        :param input_shape: Input tensor shape.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Product of dimensions along cluster axes.
        :rtype: int
        :raises ValueError: If input shape is invalid.
        """
        try:
            return int(np.prod([input_shape[axis] for axis in self.cluster_axis]))
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Invalid input shape {input_shape} for cluster axes {self.cluster_axis}: "
                f"every cluster axis needs a static size, got "
                f"{[input_shape[axis] for axis in self.cluster_axis]}"
            ) from e

    def _compute_non_feature_dims(self) -> List[int]:
        """Compute non-feature dimensions.

        :return: List of axes not used for clustering.
        :rtype: List[int]
        """
        return [i for i in range(self.input_rank) if i not in self.cluster_axis]

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Compute shape of layer output.

        :param input_shape: Shape of input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output tensor shape.
        :rtype: Tuple[Optional[int], ...]
        """
        if self.output_mode == 'assignments':
            # Normalize through the SHARED pure function rather than reading
            # self.cluster_axis (which build() mutates negative->positive and which may
            # not be normalized yet during functional-API tracing, when
            # compute_output_shape is called BEFORE build). The function is the same
            # one _setup_cluster_axes uses, so the pre-build and post-build answers
            # cannot disagree -- and a batch axis or an out-of-range axis is refused
            # here too instead of producing a silently wrong shape.
            axes = normalize_cluster_axes(self._cluster_axis_arg, len(input_shape))
            output_shape = list(input_shape)

            # Reverse order so popping does not shift the remaining indices. With one
            # cluster axis the loop is empty and the assignment below does everything.
            for axis in reversed(axes[1:]):
                output_shape.pop(axis)
            output_shape[axes[0]] = self._n_prototypes

            return tuple(output_shape)

        return tuple(input_shape)

    def _reshape_for_clustering(
        self, inputs: keras.KerasTensor
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Reshape input tensor for clustering operations.

        :param inputs: Input tensor.
        :type inputs: keras.KerasTensor
        :return: ``(flat, leading)`` -- ``flat`` has shape
            ``(batch * non_feature_dims, feature_dims)``; ``leading`` is a 1-D
            ``int32`` tensor holding the length of every non-feature axis, in the
            post-transpose order, to be handed to ``_reshape_output``.
        :rtype: Tuple[keras.KerasTensor, keras.KerasTensor]
        """
        # Fast path: the forward permutation is the IDENTITY, so the transpose is a
        # no-op and is skipped. The condition is the permutation itself --
        # `non_feature_dims + cluster_axis == list(range(rank))` -- not "one trailing
        # axis": `cluster_axis=[1, 2]` on a rank-3 input (the image-token layout) is
        # equally an identity permutation and used to pay a full transpose per call.
        # Both lists are sorted, so the concatenation is the identity exactly when every
        # cluster axis is at the end.
        if self.non_feature_dims + self.cluster_axis == list(range(self.input_rank)):
            laid_out = inputs
        else:
            laid_out = keras.ops.transpose(
                inputs, self.non_feature_dims + self.cluster_axis
            )

        # DECISION plan-2026-08-26T061816-c515641a/D-004: read the non-feature axis
        # lengths off the CONCRETE tensor here, AFTER the transpose, and hand them to
        # _reshape_output -- do NOT let that method rebuild them from
        # self.original_shape. original_shape is captured at build() time, so for a
        # layer built against keras.Input(shape=(None, C)) it holds a Python None,
        # and a later concrete call raises ("Can't convert Python sequence with mixed
        # types to Tensor" under model(x); "Failed to convert elements of
        # [-1, None, K] to Tensor" under model.predict(x)). That is ordinary fit /
        # predict usage for any variable-length sequence model. Both forward paths
        # need this: the last-axis fast path skips the transpose on the way IN but
        # its output side is reconstructed identically. See decisions.md D-004.
        leading = keras.ops.stack(
            [
                keras.ops.cast(keras.ops.convert_to_tensor(dim), "int32")
                for dim in keras.ops.shape(laid_out)[: len(self.non_feature_dims)]
            ]
        )
        return keras.ops.reshape(laid_out, [-1, self.feature_dims]), leading

    def _reshape_output(
        self, output: keras.KerasTensor, leading: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Reshape clustering output to match desired output shape.

        :param output: Output tensor from clustering.
        :type output: keras.KerasTensor
        :param leading: 1-D ``int32`` tensor of non-feature axis lengths, as
            returned by ``_reshape_for_clustering`` for this same call.
        :type leading: keras.KerasTensor
        :return: Reshaped output tensor.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-07-20T160907-7de371a1/D-001: this method INVERTS the forward
        # layout move made by _reshape_for_clustering, and that inversion is a TRANSPOSE,
        # not a reshape.
        #
        # The layout contract: _reshape_for_clustering transposes by
        # `perm = non_feature_dims + cluster_axis` and then collapses, so the buffer
        # arriving here is laid out (non_feature_dims..., W) -- W is the prototype count K
        # for 'assignments', or feature_dims for 'mixture'. The DECLARED output order is
        # the ORIGINAL axis order. Those two differ for every cluster_axis except the
        # last-axis fast path. `keras.ops.reshape` is layout-preserving in row-major order;
        # it does NOT reorder axes, so a bare reshape stamps a correct SHAPE onto a
        # wrongly-ordered buffer and scrambles the values whenever K != non_feature_dims.
        #
        # Do NOT replace either transpose below with a bare reshape, and do NOT "simplify"
        # by merging the two branches: they compute genuinely different permutations
        # (insert ONE collapsed axis vs. restore EVERY original cluster axis) and have one
        # call site each. Both perms provably degenerate to the identity on the fast path
        # (cluster_axis == [input_rank-1]), which is what makes backward compatibility
        # structural rather than merely tested. See decisions.md D-001 and D-005.
        n_non_feature = len(self.non_feature_dims)

        def _target(static_tail: List[int]) -> keras.KerasTensor:
            """Undo the ``[-1, W]`` collapse: the measured leading dims, then the tail.

            ``leading`` already carries every non-feature length concretely (see
            D-004 above), so no ``-1`` placeholder and no static lookup is needed.
            """
            return keras.ops.concatenate(
                [leading, keras.ops.convert_to_tensor(static_tail, dtype="int32")],
                axis=0,
            )

        if self.output_mode == 'assignments':
            # Buffer is (non_feature_dims..., K); K sits at source index n_non_feature.
            # Target order places K where cluster_axis[0] sat in the original axis order,
            # i.e. after the `p` non-feature axes that precede it.
            output = keras.ops.reshape(output, _target([self._n_prototypes]))
            p = sum(1 for axis in self.non_feature_dims if axis < self.cluster_axis[0])
            perm = (
                list(range(p))
                + [n_non_feature]
                + list(range(p, n_non_feature))
            )
            return keras.ops.transpose(output, perm)

        # output_mode == 'mixture': the buffer is (non_feature_dims..., cluster_axis...)
        # once uncollapsed per-axis, so restoring the original order is exactly the
        # inverse of the forward `non_feature_dims + cluster_axis` permutation.
        forward_perm = self.non_feature_dims + self.cluster_axis
        output = keras.ops.reshape(
            output,
            _target([self.original_shape[axis] for axis in self.cluster_axis]),
        )
        inv_perm = sorted(range(len(forward_perm)), key=lambda j: forward_perm[j])
        return keras.ops.transpose(output, inv_perm)

# ---------------------------------------------------------------------


class BaseMixtureLayer(_ClusterAxisMixin, keras.layers.Layer, ABC):
    """Abstract base for cluster-axis-aware mixture / clustering layers.

    Deliberately thin. It exists to be the seat where ``_ClusterAxisMixin`` is
    composed with ``keras.layers.Layer`` and where the mixin's ``self.*`` reads
    are declared. It contributes:

    1.  MRO placement -- the mixin precedes ``keras.layers.Layer`` so that
        ``compute_output_shape`` resolves to the mixin's implementation.
    2.  The four shared ``build()``-derived attribute placeholders.
    3.  The abstract contract: ``call`` and the ``_n_prototypes`` property.
    4.  ``_init_cluster_axis`` (constructor-side axis intake) and
        ``_coerce_reset_value`` (the shared conversion-then-shape-check both reset
        methods use).

    This class is intentionally **not** decorated with
    ``@register_dl_technique``. Only concrete, instantiable
    layers are registered; registering an ABC would put an unconstructible entry
    in the Keras custom-object registry. Concrete subclasses carry the decorator.

    Subclasses are responsible for setting ``output_mode`` in their own
    ``__init__`` (their constructor signatures and ``get_config()`` keys differ),
    for calling ``_init_cluster_axis()`` there to set ``cluster_axis`` /
    ``_cluster_axis_arg``, and for calling ``_setup_cluster_axes()`` from
    ``build()``.

    **Mixed-precision contract (the single home for this rationale).** Every
    prototype-bearing weight in this package is created with ``autocast=False``
    and an explicit ``dtype=self.dtype``, and every ``call()`` casts its inputs
    to ``self.variable_dtype`` on entry and its result back to
    ``self.compute_dtype`` on return. Reason: the forward math here
    (``exp`` / ``log`` / ``softmax`` / division, and triangular solves on the
    low-rank path) is numerically unsafe in float16, so it must run in float32
    even under a ``mixed_float16`` policy. Dropping ``autocast=False`` gives an
    autocast float16 weight against float32 inputs and raises
    ``InvalidArgumentError: Sub half vs float``; dropping either cast makes the
    layer emit the wrong dtype for the active policy. Under the default float32
    policy all of it is a no-op. ``RBFLayer`` is deliberately outside this
    hierarchy (see the module docstring) but follows the same contract, and its
    call sites point back to this paragraph rather than inheriting it.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self.input_rank: Optional[int] = None
        self.feature_dims: Optional[int] = None
        self.non_feature_dims: Optional[List[int]] = None
        self.original_shape: Optional[List[int]] = None

    def _coerce_reset_value(
        self, value: Any, expected_shape: Tuple[int, ...], name: str
    ) -> keras.KerasTensor:
        """Convert a reset argument to a tensor and check its shape.

        The conversion comes FIRST, so a list, a tuple or a numpy array is accepted
        (pre-fix, ``reset_centroids([[0.0, 1.0], [1.0, 0.0]])`` raised
        ``AttributeError: 'list' object has no attribute 'shape'``).

        :param value: The caller's value.
        :type value: Any
        :param expected_shape: The shape the weight has.
        :type expected_shape: Tuple[int, ...]
        :param name: The public argument name, used in the error message.
        :type name: str
        :return: ``value`` as a tensor in ``self.variable_dtype``.
        :rtype: keras.KerasTensor
        :raises ValueError: If the converted value does not have ``expected_shape``.
        """
        tensor = keras.ops.convert_to_tensor(value, dtype=self.variable_dtype)
        if tuple(tensor.shape) != tuple(expected_shape):
            raise ValueError(
                f"{name} must have shape {tuple(expected_shape)}, "
                f"got {tuple(tensor.shape)}"
            )
        return tensor

    def _init_cluster_axis(self, cluster_axis: Any) -> None:
        """Store the constructor's ``cluster_axis`` in both of its required forms.

        Called from each concrete layer's ``__init__``. Sets the two attributes
        the mixin reads: ``self.cluster_axis`` (a fresh mutable list, rewritten
        in place to positive-and-sorted form by ``_setup_cluster_axes()`` at
        ``build()``) and ``self._cluster_axis_arg`` (an independent copy of the
        ORIGINAL value, never mutated).

        :param cluster_axis: A single axis index, or a non-empty sequence of them.
            Negative values are preserved as passed.
        :type cluster_axis: Union[int, Sequence[int]]
        :return: ``None``. The two attributes above are set as a side effect.
        :rtype: None
        :raises ValueError: If the value is not one integer or a non-empty sequence
            of integers (see :func:`_coerce_cluster_axis`).
        """
        self.cluster_axis = _coerce_cluster_axis(cluster_axis)
        # DECISION plan_2026-06-14_8c7365d0/D-005: serialize the ORIGINAL (pre-build)
        # cluster_axis, not the build()-mutated positive form. build() rewrites negative
        # axes to positive against input_rank (_setup_cluster_axes), so serializing
        # self.cluster_axis would bake in a rank-specific value -> cross-rank reload picks
        # the wrong logical axis. Stash the constructor value here and emit it in
        # get_config. The list() copy is load-bearing: the two attributes must not alias,
        # or _setup_cluster_axes' in-place sort would mutate the serialized source. The
        # matching D-005 anchors on the get_config() side are a DIFFERENT site and stay.
        self._cluster_axis_arg = list(self.cluster_axis)

    # DECISION plan-2026-07-20T141712-e03557c8/D-007: this property is a pure NAMING seam and
    # nothing more. GMMLayer calls its prototype count `n_components`, KMeansLayer calls
    # it `n_clusters` (as does EMeansLayer); that was the ONLY way the two copies of compute_output_shape and
    # _reshape_output ever differed (4 code lines). Do NOT "simplify" this by renaming
    # either public attribute to a shared name -- both appear in get_config() keys and in
    # MIXTURE_REGISTRY params, so a rename is a breaking public-API and serialization
    # change, and it would force test edits. Do NOT add further abstract members here to
    # absorb other differences either. See decisions.md D-007.
    @property
    @abstractmethod
    def _n_prototypes(self) -> int:
        """Number of prototypes (mixture components / centroids) this layer defines.

        Read by the mixin's shape logic to size the collapsed cluster axis.
        Concrete subclasses return their own public count attribute.

        :return: Prototype count.
        :rtype: int
        """
        ...

    @abstractmethod
    def call(self, inputs: keras.KerasTensor, **kwargs: Any) -> keras.KerasTensor:
        """Forward pass. Implemented by concrete subclasses.

        :param inputs: Input tensor.
        :type inputs: keras.KerasTensor
        :return: Layer output.
        :rtype: keras.KerasTensor
        """
        ...

# ---------------------------------------------------------------------
