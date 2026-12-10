"""
Factorized bit-code output head: ``N`` class probabilities from ``d`` logits.

``RoutingProbabilitiesLayer`` turns ``D`` input features into ``d =
ceil(log2(N))`` decision logits ``z_0 .. z_{d-1}`` and returns the ``N`` class
probabilities of a binary tree walked by those decisions. ``mode`` picks what
makes the decisions:

- ``mode="deterministic"`` (default): a fixed cosine-basis projection. No
  trainable parameters.
- ``mode="trainable"``: an affine projection ``x W + b``.

What the layer computes, exactly:

1. **Padding.** ``output_dim`` is rounded up to the next power of two,
   ``padded_dim = 2**d``. Class ``j`` is the ``j``-th leaf of a complete binary
   tree of depth ``d``; its code is the ``d`` bits of ``j``, most significant
   bit first.

2. **Decision logits.** One logit per tree LEVEL, shared by every node of that
   level. Deterministic mode: ``z_k = <x, w_k>`` with ``w_{k,i} = cos(2*pi *
   (k+1) * i / D)``, L2-normalized per column. Trainable mode: ``z = x W + b``.

3. **Path product.** Leaf ``j`` collects ``sigmoid(z_k)`` where bit ``k`` of
   its code is 1 and ``sigmoid(-z_k)`` where it is 0, over the levels whose
   node is *live* (see the unbalanced-tree caveat). In log space::

       log p_j = sum_k [ pos[k, j] * log_sigmoid(z_k) + neg[k, j] * log_sigmoid(-z_k) ]

   ``pos`` and ``neg`` are ``(d, output_dim)`` 0/1 tables built inside the graph
   from ``arange(output_dim)`` by integer arithmetic on the leaf index (never
   stored as constants), so the whole tree is two matrix products. There is no
   clip, no renormalization and no Python loop over levels. ``output="probs"``
   (default) returns ``exp(log p)``; ``output="log_probs"`` returns ``log p``
   itself, finite at every logit.

What it is NOT, and what that costs:

- **A factorized bit-code head, not a hierarchical softmax.** Every node of a
  level shares one logit, so the output is a product of ``d`` independent
  Bernoullis over the bits of the class index: ``d`` degrees of freedom for
  ``N`` classes. For a power-of-two ``N`` it equals ``softmax(z @ B.T)`` with
  ``B`` the fixed ``N x d`` binary code matrix. Most distributions are not
  reachable (``N = 4``: no setting puts 0.5 on class 0 and 0.5 on class 3).
  Morin and Bengio's hierarchical softmax has one logit per internal node
  (``N - 1`` of them) and is a different model; ``mode="per_node"`` for it is
  not implemented.

- **Neighbouring labels are Hamming neighbours.** Two classes are coupled by the
  number of code bits they share, not by a shared path prefix: class 0 and
  class ``N/2`` differ in one bit just as class 0 and class 1 do. The map from
  class index to code is fixed, so the projection cannot permute classes.
  Language-model token ids carry no such structure.

- **Cost.** ``call`` and ``log_prob`` materialize all ``N`` leaves: compute and
  memory are O(N) per row, and only the parameter count drops to ``D * d``. They
  also build the two ``(d, N)`` 0/1 tables on every call, inside the graph: that
  is O(d * N) work and two ``(d, N)`` transient tensors (160 MB at ``N = 1e6``,
  ``d = 20``, float32) however small the batch, and it is NOT O(1). Measured
  through the layer (``tf.function``, input width 64, batch 4, CPU, 5 fresh
  processes, peak resident set growth) at ``N = 1e6``: trace 0.04 to 0.05 s, first
  run 0.70 to 0.73 s, +453 to +511 MB (median +465 MB), 0.104 to 0.113 s per later
  call. An earlier +325 MB came from building the tables outside the layer and does
  not reproduce through it. The previous form, which embedded the two tables as
  float32 graph constants, took 1.58 s, 7.9 s, +2310 MB and 0.018 s (``N = 2e5``:
  0.13 s / 0.16 s / +210 MB against 0.30 s / 0.49 s / +441 MB), measured with the
  standalone table builder, so its MB are not comparable with the layer's. At
  batch 64 the later call is 0.275 s against 0.180 s. Outputs are identical to the
  last bit. ``label_log_prob`` derives the ``d`` bits of each row's label by
  shifts and masks on the integer label and never forms a ``(d, N)`` table or an
  ``N``-wide tensor: O(d) per row, constant-free graph, the form to use for a
  training loss at a large ``N``. A label outside ``[0, N)`` returns NaN.

- **A non-power-of-two ``output_dim`` gives an unbalanced tree.** A node whose
  right half holds no real class is forced left and carries no probability
  (its table entries are 0, so it adds 0 to the log). Mass on the padded leaves
  is therefore exactly zero and the rows sum to 1 without a renormalization.
  Those forced nodes ignore their level's logit, so the prior at zero logits is
  not uniform over the real classes. Measured as the cross-entropy of uniform
  labels at zero logits against ``ln N``: ``N = 10`` gives 2.495 against 2.303,
  ``N = 33`` gives 4.054 against 3.497. The ratio of the largest to the
  smallest leaf is 4 at ``N = 10``, 32 at ``N = 33`` and 32768 at
  ``N = 32769``, where the last class alone gets 0.5. Prefer an ``output_dim`` at or near a power of two, or set
  ``bias_initializer="balanced"`` (trainable mode): each level's bias becomes
  ``logit(pos_k / (pos_k + neg_k))``, which makes the zero-kernel output exactly
  ``1/N`` for ``N`` of 5, 6, 10 and 33 and only closer to it for ``N = 7``
  (1.9804 to 1.9599 against ``ln 7 = 1.9459``) and ``N = 100``. Deterministic
  mode has no bias, so it keeps the skew; ``logit_scale`` cannot remove it.

- **Input scale matters in deterministic mode.** Every basis column has unit
  norm, so logits scale linearly with ``||x||`` and saturate the sigmoid for
  large inputs. Set ``input_normalization="rms"`` or ``"l2"`` when the upstream
  layer does not normalize. ``"l2"`` has a ceiling: the columns are orthonormal,
  so ``||z||_2 <= 1`` and the most confident class has probability
  ``sigmoid(1/sqrt(d))**d``: 0.150 at ``N = 16``, 0.0042 at ``N = 1024``, where
  the lowest reachable cross-entropy is 5.47 against ``ln N = 6.93``. A head
  that must be confident needs ``logit_scale`` above 1 (``trainable_logit_scale``
  to learn it); ``"rms"`` caps at a value that depends on ``D / d`` instead.

- **The ``probs`` output underflows like ``exp``.** A leaf whose log
  probability is below about -87 (float32) is exactly 0.0 in ``probs`` and
  finite in ``log_probs``; use ``log_probs`` or ``label_log_prob`` for a loss.

- **Under fp16 the output stays float32.** The input itself is widened to at
  least float32 (a never-narrow floor: a float64 policy keeps float64) before
  the normalization, the projection, ``log_sigmoid``, the two matrix products
  and the ``exp``; the weights are created ``autocast=False`` so ``mixed_float16``
  does not hand the projection an fp16 kernel. (Normalizing in fp16 turned an
  all-zero row into NaN and an ``l2`` row of norm 317 into a uniform one.) In fp16 the
  sum of ``d`` log terms keeps three significant digits and ``exp`` of a log
  probability below about -17 is zero. At ``output_dim=50000`` the mean leaf
  mass is 1/50000 = 2.0e-05, below the smallest fp16 normal (6.104e-05), so a
  final cast to fp16 would push most leaves into subnormals and break the
  sum-to-one invariant. Output dtype for a float32 input: float32 gives
  float32, ``mixed_float16`` gives float32, ``mixed_bfloat16`` gives bfloat16,
  float64 gives float64. ``call`` (at the final cast) and
  ``compute_output_spec`` carry the same fork and change together.

- **The cosine basis is orthonormal in the supported regime.** ``build``
  rejects ``input_dim < num_decisions`` outright and logs a warning below
  ``2 * num_decisions``. At ``input_dim >= 2 * num_decisions`` the columns are
  exactly orthonormal, because two columns ``k1 != k2`` can only overlap when
  ``k1 + k2 == input_dim``, which needs ``input_dim <= 2*d - 1``. Below the
  bound two columns alias onto each other and the off-diagonal Gram entry is
  exactly 1.0.

References:
    - Morin, F., & Bengio, Y. (2005). "Hierarchical Probabilistic Neural
      Network Language Model". AISTATS. The contrast: one logit per internal
      node. This layer is not that model.
"""

import keras
import functools
import numpy as np
from typing import Optional, Tuple, Dict, Any, Union, Literal

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger

from .common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
    as_floating,
    axis_is_in_range,
    dtype_name,
    floating_dtype_name,
    normalize_axis,
    require_bool,
    require_finite,
    validate_axis_arg,
    widened_dtype,
)
from dl_techniques.utils.keras_registration import register_dl_technique


#: Values accepted by ``RoutingProbabilitiesLayer(output=...)``.
RoutingOutput = Literal["probs", "log_probs"]

#: ``bias_initializer`` value that picks the balanced prior (see the class docstring).
_BALANCED_BIAS = "balanced"

#: The one input dtype whose result stays float32 (see :func:`_result_dtype`).
_FLOAT32_RESULT_INPUT = "float16"


def _result_dtype(dtype: Any) -> str:
    """Name the dtype the layer returns for an input of ``dtype``.

    The one scoped override of the mixed-precision contract: a float16 input
    keeps a float32 result, because the output must keep summing to 1 and most
    leaves of a large ``output_dim`` are below fp16's smallest normal. Every
    other dtype (bfloat16 has float32's exponent range) is returned unchanged.
    ``call``, ``label_log_prob`` and ``compute_output_spec`` all read this one
    function, so the runtime fork and the symbolic declaration cannot disagree.
    The fork's record is the D-005 entry in the owning plan's ``decisions.md``.

    :param dtype: ``tensor.dtype``, a dtype name or a policy dtype.
    :type dtype: Any
    :return: ``"float32"`` for float16, else the dtype name.
    :rtype: str
    """
    name = dtype_name(dtype)
    return "float32" if name == _FLOAT32_RESULT_INPUT else name


# ---------------------------------------------------------------------
# Cosine basis (module-level, cached)
# ---------------------------------------------------------------------


@functools.lru_cache(maxsize=128)
def _cached_cosine_basis(
        input_dim: int,
        num_decisions: int,
        norm_eps: float = 1e-12,
) -> np.ndarray:
    """Build the L2-normalized cosine basis used by deterministic mode.

    Column ``k`` (0-based) holds ``cos(2*pi * (k+1) * i / input_dim)`` for
    ``i`` in ``0 .. input_dim-1``, divided by its own L2 norm. Built in
    float64 and returned in float64: keeping float64 lets the initializer hand
    a float64 policy the exact basis, and rounding it to float32 once inside
    ``add_weight`` is bit-identical to rounding it twice (measured, delta
    exactly 0.0).

    Columns are orthonormal whenever ``input_dim >= 2 * num_decisions``: two
    columns ``k1 != k2`` can only overlap when ``k1 + k2 == input_dim``, and
    ``k1 + k2`` never exceeds ``2 * num_decisions - 1``. Below that bound a
    pair aliases and the two columns become identical. ``build`` rejects
    ``input_dim < num_decisions`` and warns below ``2 * num_decisions``.

    Cached on all three arguments, so rebuilding a layer of the same shape
    re-uses the array. The cached array is shared by every layer of that
    shape, so it is returned read-only (``flags.writeable`` is False). It is
    handed to ``keras.initializers.Constant``, which copies it on use.

    :param input_dim: Feature dimension ``D``. Number of rows.
    :type input_dim: int
    :param num_decisions: Tree depth ``d``. Number of columns.
    :type num_decisions: int
    :param norm_eps: Added to each column norm before dividing, so a
        zero-norm column cannot divide by zero.
    :type norm_eps: float
    :return: Read-only basis of shape ``(input_dim, num_decisions)``, float64.
    :rtype: np.ndarray
    """
    i = np.arange(input_dim, dtype=np.float64)
    k = np.arange(1, num_decisions + 1, dtype=np.float64)
    basis = np.cos(2.0 * np.pi * np.outer(i, k) / input_dim)
    col_norms = np.sqrt(np.sum(np.square(basis), axis=0, keepdims=True))
    basis = basis / (col_norms + norm_eps)
    basis.setflags(write=False)
    return basis


# ---------------------------------------------------------------------
# Routing tables, built from the leaf index
# ---------------------------------------------------------------------


#: The path arithmetic runs in int32 (the leaf indices, the level weights and the half
#: starts, which reach ``2**depth``), so a larger ``output_dim`` is refused outright.
_MAX_OUTPUT_DIM = 1 << 30


def _level_weights(depth: int) -> np.ndarray:
    """The weight ``2**(depth - 1 - k)`` of level ``k``, as a ``(depth,)`` int32 array.

    The bit of level ``k`` of a leaf is ``(leaf >> (depth-1-k)) & 1``; dividing by this
    weight is that shift. Kept as a numpy constant of a few bytes.
    """
    return (1 << np.arange(depth - 1, -1, -1)).astype(np.int32)


def _path_bits(leaf: Any, weight: Any, output_dim: int) -> Tuple[Any, Any]:
    """Which way each leaf goes at each level, and whether that level's node is live.

    Interface contract. ``leaf``: integer leaf indices, a numpy array or a backend tensor,
    each in ``[0, output_dim)``. ``weight``: integer numpy array of level weights
    ``2**(depth-1-k)`` (see :func:`_level_weights`), shaped so that ``leaf`` and ``weight``
    broadcast. ``output_dim``: ``N``. Returns ``(goes_right, live)``, two boolean arrays of
    the broadcast shape, of the type of ``leaf``. Written with ``//``, ``%``, ``*`` and
    ``<`` only, so the same code serves the in-graph tables, the per-label path and the
    numpy counts of the balanced bias. Never raises; a leaf outside the range gives a
    meaningless but defined answer.

    A real class is one of the first ``N`` leaves, a prefix, so the node of ``leaf`` at a
    level holds a real class in its right half exactly when the first leaf of that half,
    ``(leaf >> (s+1) << (s+1)) + (1 << s)`` for ``s = depth-1-k``, is below ``N``. A node
    that is not live is forced left and contributes ``log 1 = 0``. ``// 2**s`` is ``>> s``
    and ``% 2`` is ``& 1`` for the non-negative indices used here.
    """
    goes_right = (leaf // weight) % 2 == 1
    half_start = (leaf // (2 * weight)) * (2 * weight) + weight
    return goes_right, half_start < output_dim


def _routing_tables(output_dim: int, dtype: str = "float32") -> Tuple[Any, Any]:
    """Build the ``(pos, neg)`` 0/1 tables that turn decision logits into leaf log-probabilities.

    Both tensors have shape ``(d, output_dim)`` with ``d = log2(next_pow2(output_dim))``
    and the given dtype, and are built **inside the graph** by :func:`_path_bits` from
    ``arange(output_dim)``: nothing of size ``(d, N)`` is stored or embedded as a constant.
    ``pos[k, j] = 1`` when leaf ``j`` goes right at level ``k`` and the level-``k`` node on its
    path is *live*; ``neg[k, j] = 1`` when it goes left there and that node is live;
    otherwise both are 0. For a power-of-two ``output_dim`` every node is live and
    ``pos + neg`` is all ones. Cost: O(d * N) work and two ``(d, N)`` tensors per call.

    :param output_dim: Number of real classes ``N``, at least 2.
    :type output_dim: int
    :param dtype: Dtype name of the returned tables.
    :type dtype: str
    :return: ``(pos, neg)``, each ``(d, output_dim)``.
    :rtype: Tuple[keras.KerasTensor, keras.KerasTensor]
    :raises ActivationArgumentError: If ``output_dim`` is below 2.
    """
    if output_dim < 2:
        raise ActivationArgumentError(f"output_dim must be at least 2, got {output_dim}")
    depth = (output_dim - 1).bit_length()
    leaf = keras.ops.arange(output_dim, dtype="int32")[None, :]
    goes_right, live = _path_bits(leaf, _level_weights(depth)[:, None], output_dim)
    pos = keras.ops.cast(keras.ops.logical_and(live, goes_right), dtype)
    neg = keras.ops.cast(
        keras.ops.logical_and(live, keras.ops.logical_not(goes_right)), dtype
    )
    return pos, neg


def _require_output_dim(output_dim: Any, label: str) -> int:
    """Validate a routing ``output_dim`` argument and return it as a Python ``int``.

    Interface contract: ``output_dim`` must be an integer greater than 1; a ``bool``
    is refused (``isinstance(True, int)`` is true) and a ``numpy`` integer is
    accepted. ``label`` is the start of the message (the quoted argument name, with
    its mode if any), so the two constructor branches keep their own wording.

    :param output_dim: The value to check.
    :type output_dim: Any
    :param label: Message prefix, for example ``"The 'output_dim'"``.
    :type label: str
    :return: ``int(output_dim)``.
    :rtype: int
    :raises ActivationArgumentTypeError: If ``output_dim`` is not an integer.
    :raises ActivationArgumentError: If it is an integer of 1 or less, or above ``2**30``.
    """
    message = (
        f"{label} must be an integer greater than 1, but received: {output_dim!r}"
    )
    if isinstance(output_dim, bool) or not isinstance(output_dim, (int, np.integer)):
        raise ActivationArgumentTypeError(message)
    if output_dim <= 1:
        raise ActivationArgumentError(message)
    if output_dim > _MAX_OUTPUT_DIM:
        raise ActivationArgumentError(
            f"{label} must be at most 2**30 = {_MAX_OUTPUT_DIM}: the path arithmetic "
            f"of the layer is int32. Received: {output_dim!r}"
        )
    return int(output_dim)


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.routing_probabilities")
class RoutingProbabilitiesLayer(keras.layers.Layer):
    """
    Factorized bit-code output head: ``N`` class probabilities from ``d`` logits.

    The layer produces ``d = ceil(log2(output_dim))`` decision logits, one per
    level of a binary tree, and returns the leaf probabilities as a product of
    ``sigmoid(+-z_k)`` over the bits of each class index. Class ``j`` is the
    ``j``-th leaf, left to right. Output shape equals the input shape with
    ``axis`` replaced by ``output_dim``, and ``output="probs"`` sums to 1 along
    ``axis``. It has ``d`` degrees of freedom for ``N`` classes and costs O(N)
    compute and memory per row plus an O(d * N) table built per call, except
    through :meth:`label_log_prob`, which is O(d) per row and builds no table.
    The module docstring has the measured cost.

    ``mode`` picks what makes the decisions:

    - ``"deterministic"`` (default): a fixed cosine-basis projection, stored
      as one non-trainable weight. ``output_dim`` may be ``None``, in which
      case ``build`` infers it from the input dimension at ``axis``.
    - ``"trainable"``: a learnable projection with an optional bias.
      ``output_dim`` is required and must be greater than 1.

    **Architecture Overview:**

    .. code-block:: text

        x  [..., D]   `axis` selects the D dimension
                        │
                        ▼
        ┌────────────────────────────────┐
        │ widen to >= float32 (floor)    │  tree dtype
        │ moveaxis: axis -> last         │  (skipped when axis is last)
        └───────────────┬────────────────┘
                        ▼  [..., D]
        ┌────────────────────────────────┐
        │ l2 / rms normalize             │  (optional)
        └───────────────┬────────────────┘
                        ▼
        ┌────────────────────────────────┐
        │ z = x @ kernel (+ bias)        │  weights, autocast=False
        │ z = z * logit_scale            │  (only if not 1.0 / trainable)
        └───────────────┬────────────────┘
                        ▼  z [..., d]
        ┌────────────────────────────────┐
        │ log p = log_sigmoid(z)  @ pos  │  0/1 tables built in the graph
        │       + log_sigmoid(-z) @ neg  │  (d, N), no clip
        └───────────────┬────────────────┘
                        ▼  log p [..., N]
        ┌────────────────────────────────┐
        │ output == "probs"?             │
        └───────┬────────────────┬───────┘
            yes │                │ no
                ▼                ▼
            exp(log p)        log p
                └───────┬────────┘
                        ▼
        ┌────────────────────────────────┐
        │ inputs.dtype == float16?       │
        └───────┬────────────────┬───────┘
            yes │                │ no
                ▼                ▼
          keep float32  cast to input dtype
                └───────┬────────┘
                        ▼
        ┌────────────────────────────────┐
        │ moveaxis: last -> axis         │  (skipped when axis is last)
        └───────────────┬────────────────┘
                        ▼
        p  [..., N]   sums to 1 over the N classes (probs)

    :param output_dim: Number of classes. Required and greater than 1 in
        ``"trainable"`` mode. May be ``None`` in ``"deterministic"`` mode, in
        which case ``build`` sets it from the input dimension at ``axis``.
        ``bool`` is rejected even though it is an ``int`` in Python.
    :type output_dim: Optional[int]
    :param axis: Axis the routing runs along. Defaults to -1.
    :type axis: int
    :param mode: ``"deterministic"`` (default) or ``"trainable"``.
    :type mode: str
    :param kernel_initializer: Initializer for the kernel. Trainable mode
        only. Ignored in deterministic mode, where the kernel is the cosine
        basis.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param bias_initializer: Initializer for the bias. Trainable mode only.
        The string ``"balanced"`` sets ``bias_k = logit(pos_k / (pos_k +
        neg_k))`` (resolved in ``build``), which removes the zero-logit prior
        skew of a non-power-of-two ``output_dim`` for ``N`` of 5, 6, 10 and 33
        and shrinks it elsewhere; all zeros for a power of two. A no-op with
        ``use_bias=False``; named as ignored in deterministic mode.
    :type bias_initializer: Union[str, keras.initializers.Initializer]
    :param kernel_regularizer: Regularizer for the kernel. Trainable mode
        only.
    :type kernel_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param bias_regularizer: Regularizer for the bias. Trainable mode only.
    :type bias_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param kernel_constraint: Constraint on the kernel. Trainable mode only.
    :type kernel_constraint: Optional[Union[str, keras.constraints.Constraint]]
    :param bias_constraint: Constraint on the bias. Trainable mode only.
    :type bias_constraint: Optional[Union[str, keras.constraints.Constraint]]
    :param use_bias: Add a bias to the projection. Trainable mode only. No
        bias variable is created in deterministic mode whatever this is set
        to.
    :type use_bias: bool
    :param input_normalization: ``None`` (default), ``"l2"`` or ``"rms"``.
        Applied along ``axis`` before the projection. ``"l2"`` divides by the
        per-sample L2 norm, ``"rms"`` by the per-sample RMS. Worth setting in
        deterministic mode when the upstream layer does not normalize, because
        cosine-basis logits scale with ``||x||``.
    :type input_normalization: Optional[str]
    :param output: ``"probs"`` (default) returns the class probabilities;
        ``"log_probs"`` returns their logarithms, finite at every logit. Use
        ``"log_probs"`` (or :meth:`label_log_prob`) to build a loss: a
        probability below about 1e-38 underflows to 0.0, its log does not.
    :type output: str
    :param logit_scale: Positive finite factor on the decision logits
        (``z * logit_scale``), 1.0 by default (no op). Lifts the ``l2``
        confidence ceiling of deterministic mode (module docstring). When
        ``trainable_logit_scale`` is True it is the initial value of a scalar
        weight and ``get_config`` writes that initial value; the trained value
        lives in the weights file.
    :type logit_scale: float
    :param trainable_logit_scale: Learn ``logit_scale`` as one scalar weight
        (``logit_scale``), also in deterministic mode, where it is then the only
        trainable weight. It is not constrained to stay positive.
    :type trainable_logit_scale: bool
    :param kwargs: Passed to ``keras.layers.Layer``.

    :raises ActivationArgumentError: From ``__init__`` if ``mode``, ``output`` or
        ``input_normalization`` is not one of the accepted values, if
        ``output_dim`` is an integer of 1 or less, or if ``logit_scale`` is not
        a positive finite number.
        From ``build`` if ``axis`` is out of bounds for the input rank, if the
        dimension at ``axis`` is ``None``, or if deterministic mode gets an
        ``input_dim`` below ``num_decisions``.
    :raises ActivationArgumentTypeError: From ``__init__`` if ``axis`` or
        ``output_dim`` is not an integer, or ``trainable_logit_scale`` is not a
        bool (a ``TypeError`` and a ``ValueError``).

    :ivar kernel: The projection, shape ``(input_dim, num_decisions)``. A
        non-trainable ``cosine_basis`` weight in deterministic mode, a
        trainable ``kernel`` in trainable mode. ``None`` until ``build``.
    :vartype kernel: Optional[keras.Variable]
    :ivar bias: Shape ``(num_decisions,)``. Created only when
        ``mode="trainable"`` and ``use_bias=True``; ``None`` otherwise.
    :vartype bias: Optional[keras.Variable]
    :ivar logit_scale_weight: Scalar weight, created only when
        ``trainable_logit_scale``; ``None`` otherwise.
    :vartype logit_scale_weight: Optional[keras.Variable]
    :ivar padded_output_dim: ``output_dim`` rounded up to a power of two.
        ``None`` until ``build``.
    :vartype padded_output_dim: Optional[int]
    :ivar num_decisions: Tree depth, ``log2(padded_output_dim)``. ``None``
        until ``build``.
    :vartype num_decisions: Optional[int]

    Masking:
        An implicit Keras mask (``Masking``, ``Embedding(mask_zero=True)``) is
        propagated only when ``axis`` lies outside the mask's rank
        (:meth:`compute_mask`); routing over a masked axis returns no mask.

    Note:
        Deterministic mode still stores every trainable-only argument so a
        config round-trip is symmetric. It logs one warning at construction
        only when one of them differs from its default, naming it; a default
        construction and every reload are silent.
    """

    _VALID_MODES = ("deterministic", "trainable")
    _VALID_INPUT_NORMS = (None, "l2", "rms")
    _VALID_OUTPUTS = ("probs", "log_probs")
    # Floor used when L2-normalizing the cosine basis columns, and when
    # normalizing the input in call().
    _BASIS_NORM_EPS = 1e-12

    def __init__(
            self,
            output_dim: Optional[int] = None,
            axis: int = -1,
            mode: str = "deterministic",
            kernel_initializer: Union[str, keras.initializers.Initializer] = "glorot_uniform",
            bias_initializer: Union[str, keras.initializers.Initializer] = "zeros",
            kernel_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
            bias_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
            kernel_constraint: Optional[Union[str, keras.constraints.Constraint]] = None,
            bias_constraint: Optional[Union[str, keras.constraints.Constraint]] = None,
            use_bias: bool = True,
            input_normalization: Optional[str] = None,
            output: RoutingOutput = "probs",
            logit_scale: float = 1.0,
            trainable_logit_scale: bool = False,
            **kwargs: Any
    ) -> None:
        """Validate every argument and store it. No weights are made here.

        Shapes are unknown at this point, so ``axis`` is only type-checked;
        ``build`` range-checks it. See the class docstring for the arguments
        and what each raises.
        """
        super().__init__(**kwargs)

        if mode not in self._VALID_MODES:
            raise ActivationArgumentError(
                f"'mode' must be one of {self._VALID_MODES}, got: {mode!r}"
            )

        if input_normalization not in self._VALID_INPUT_NORMS:
            raise ActivationArgumentError(
                f"'input_normalization' must be one of "
                f"{self._VALID_INPUT_NORMS}, got: {input_normalization!r}"
            )

        if output not in self._VALID_OUTPUTS:
            raise ActivationArgumentError(
                f"'output' must be one of {self._VALID_OUTPUTS}, got: {output!r}"
            )

        # ``require_finite`` rejects bool, nan, inf and non-numbers.
        logit_scale = require_finite("logit_scale", logit_scale, positive=True)
        trainable_logit_scale = require_bool(
            "'trainable_logit_scale'", trainable_logit_scale
        )

        # A bool is rejected (``isinstance(True, int)`` is True) and a numpy
        # integer is accepted and stored as a Python int.
        axis = validate_axis_arg("'axis'", axis)

        if mode == "trainable":
            output_dim = _require_output_dim(
                output_dim, "In 'trainable' mode, 'output_dim'"
            )
        elif output_dim is not None:
            # Deterministic mode. output_dim may be None here; build() fills
            # it in from the input shape.
            output_dim = _require_output_dim(output_dim, "The 'output_dim'")

        # Track the user-provided value separately so get_config() preserves
        # the original ``None`` semantics in deterministic mode (H1).
        self._user_output_dim = output_dim
        self.output_dim = output_dim
        self.axis = axis
        self.mode = mode
        self.use_bias = use_bias
        # Not ``self.output``: that is a Keras ``Layer`` property (the symbolic
        # output of a functional node) with no setter.
        self.output_mode = output
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        # ``"balanced"`` is this layer's own name, not a Keras initializer: it
        # is kept as the string and resolved in ``build`` (it needs the tree).
        self._balanced_bias = (
            isinstance(bias_initializer, str) and bias_initializer == _BALANCED_BIAS
        )
        self.bias_initializer = (
            _BALANCED_BIAS if self._balanced_bias
            else keras.initializers.get(bias_initializer)
        )
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.bias_regularizer = keras.regularizers.get(bias_regularizer)
        self.kernel_constraint = keras.constraints.get(kernel_constraint)
        self.bias_constraint = keras.constraints.get(bias_constraint)
        self.input_normalization = input_normalization
        self.logit_scale = logit_scale
        self.trainable_logit_scale = bool(trainable_logit_scale)

        # Deterministic mode stores the trainable-only kwargs so a config
        # round-trip is symmetric, but they change nothing. Warn only when one
        # of them differs from its default, so the default construction and
        # every reload from a config stay silent.
        #
        # Compare through ``serialize`` so a customized GlorotUniform(seed=42)
        # or a non-default Zeros() is caught. Read only ``class_name`` and
        # ``config``: ``serialize`` also returns ``module`` and
        # ``registered_name``, which are not part of the identity.
        def _init_id(init: keras.initializers.Initializer) -> Tuple[str, Any]:
            cfg = keras.initializers.serialize(init)
            return (cfg.get("class_name"), cfg.get("config"))

        if mode == "deterministic":
            default_kernel_id = _init_id(keras.initializers.GlorotUniform())
            default_bias_id = _init_id(keras.initializers.Zeros())
            ignored = []
            if _init_id(self.kernel_initializer) != default_kernel_id:
                ignored.append("kernel_initializer")
            if self._balanced_bias or _init_id(self.bias_initializer) != default_bias_id:
                ignored.append("bias_initializer")
            if self.kernel_regularizer is not None:
                ignored.append("kernel_regularizer")
            if self.bias_regularizer is not None:
                ignored.append("bias_regularizer")
            if self.kernel_constraint is not None:
                ignored.append("kernel_constraint")
            if self.bias_constraint is not None:
                ignored.append("bias_constraint")
            if ignored:
                logger.warning(
                    f"[{self.name}] mode='deterministic' ignores trainable-only "
                    f"kwargs: {ignored}. They are stored for round-trip "
                    f"serialization but have no effect on layer behavior."
                )
            # ``use_bias`` has no effect at either value, because no bias is
            # ever created in this mode: debug, not a warning.
            logger.debug(
                f"[{self.name}] mode='deterministic' creates no bias; "
                f"use_bias={use_bias} has no effect."
            )

        self.supports_masking = True

        # Computed in build()
        self.padded_output_dim: Optional[int] = None
        self.num_decisions: Optional[int] = None
        self._build_input_shape: Optional[Tuple[Optional[int], ...]] = None

        # Projection weight, shape [input_dim, num_decisions]. Non-trainable
        # cosine basis in deterministic mode, learnable in trainable mode.
        self.kernel = None
        # Trainable mode only.
        self.bias = None
        # Only when ``trainable_logit_scale``; a plain float is used otherwise.
        self.logit_scale_weight = None

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Resolve the tree dimensions and create the projection weight.

        Checks ``axis`` against the input rank, fills in ``output_dim`` if
        deterministic mode left it ``None``, derives ``padded_output_dim`` and
        ``num_decisions``, and creates the kernel and optional bias. The 0/1
        routing tables are not built here: ``call`` builds them in the graph
        from ``output_dim``.

        Returns early if the layer is already built.

        :param input_shape: Shape of the input, including the batch axis.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` is out of bounds for the rank, if
            ``output_dim`` is ``None`` in trainable mode, if the dimension at
            ``axis`` is ``None``, if the resolved ``output_dim`` is 1 or less,
            or if deterministic mode gets ``input_dim < num_decisions``.
        """
        if self.built:
            return

        # Stash shape so get_build_config() can return it for save/load.
        self._build_input_shape = tuple(input_shape)

        # The range predicate is `common.axis_is_in_range`, the SAME function
        # compute_output_shape uses, so the two range checks cannot drift
        # apart. Only the message differs, and deliberately: this one's wording
        # is asserted by
        # TestRoutingProbabilitiesLayer::test_invalid_axis_out_of_bounds.
        input_rank = len(input_shape)
        if not axis_is_in_range(self.axis, input_rank):
            raise ActivationArgumentError(
                f"axis {self.axis} is out of bounds for input shape "
                f"{input_shape}"
            )

        input_dim = input_shape[normalize_axis(self.axis, input_rank)]

        # Infer output_dim if needed (deterministic mode only)
        if self.output_dim is None:
            if self.mode != "deterministic":
                # __init__ rejects this, so reaching here means the layer
                # was mutated after construction.
                raise ActivationArgumentError(
                    "output_dim cannot be None in 'trainable' mode."
                )
            if input_dim is None:
                raise ActivationArgumentError(
                    f"Cannot infer output_dim when the dimension at axis "
                    f"{self.axis} of input_shape is None. Please provide "
                    f"output_dim explicitly."
                )
            self.output_dim = int(input_dim)
            logger.debug(
                f"[{self.name}] Inferred output_dim={self.output_dim} "
                f"from input shape: {input_shape} at axis {self.axis}"
            )

        if self.output_dim <= 1:
            raise ActivationArgumentError(
                f"output_dim must be greater than 1, got {self.output_dim}"
            )

        # Next power of two at or above output_dim. bit_length is exact;
        # a float log2 is not at large vocabularies.
        self.padded_output_dim = 1 << (self.output_dim - 1).bit_length()
        self.num_decisions = self.padded_output_dim.bit_length() - 1

        if input_dim is None:
            raise ActivationArgumentError(
                f"The dimension at axis {self.axis} of input_shape must "
                f"be defined to build the projection kernel, got None."
            )

        # The cosine basis needs enough rows to keep its columns distinct.
        # Below num_decisions it is rank-deficient. Below 2 * num_decisions
        # a pair of columns aliases onto each other and becomes identical
        # (measured: max off-diagonal Gram entry exactly 1.0000), so warn.
        if self.mode == "deterministic":
            if input_dim < self.num_decisions:
                raise ActivationArgumentError(
                    f"In deterministic mode the input dimension at axis "
                    f"{self.axis} ({input_dim}) must be at least "
                    f"num_decisions={self.num_decisions} (= log2 of next "
                    f"power-of-two of output_dim={self.output_dim}); "
                    f"otherwise the cosine basis is rank-deficient."
                )
            if input_dim < 2 * self.num_decisions:
                logger.warning(
                    f"[{self.name}] input_dim={input_dim} is below 2 * "
                    f"num_decisions={2 * self.num_decisions}; cosine basis "
                    f"columns may be near-degenerate (Nyquist regime)."
                )

        logger.debug(
            f"[{self.name}] ({self.mode}) Built for {self.output_dim} "
            f"classes along axis {self.axis}. Padded to "
            f"{self.padded_output_dim}, requiring {self.num_decisions} "
            f"routing decisions."
        )

        # Both modes put a [input_dim, num_decisions] projection on
        # `self.kernel`. The only difference is whether it is trainable.
        #
        # In deterministic mode the cosine basis goes through add_weight with
        # trainable=False, NOT into a plain tensor attribute. A plain tensor
        # created in build() is captured by the FuncGraph that Keras uses for
        # symbolic tracing and reads as "out of scope" when the layer is
        # reused. A non-trainable weight is tracked by the layer and lives
        # outside any transient graph. The routing tables are built inside
        # call(), for the same reason.
        #
        # DECISION plan-2026-12-09T143156-1f87a838/D-027: every weight below is
        # ``autocast=False`` and the input path runs at the tree dtype. Do NOT
        # drop ``autocast=False`` and do NOT cast the input to the compute
        # dtype: under ``mixed_float16`` the kernel was autocast to fp16 and the
        # projection became an fp16 matmul (errors of 1e-4 in the leaf
        # probabilities), and normalizing the fp16 input turned a zero row into
        # NaN and an l2 row of norm 317 into a uniform one. Do NOT pass
        # dtype=self.compute_dtype either: variables belong in the layer's
        # variable_dtype, normally float32; ``_decision_logits`` casts them to
        # the tree dtype itself.
        if self.mode == "deterministic":
            cosine_np = _cached_cosine_basis(
                input_dim, self.num_decisions, self._BASIS_NORM_EPS
            )
            self.kernel = self.add_weight(
                name="cosine_basis",
                shape=(input_dim, self.num_decisions),
                initializer=keras.initializers.Constant(cosine_np),
                trainable=False,
                autocast=False,
            )
        else:
            self.kernel = self.add_weight(
                name="kernel",
                shape=(input_dim, self.num_decisions),
                initializer=self.kernel_initializer,
                regularizer=self.kernel_regularizer,
                constraint=self.kernel_constraint,
                trainable=True,
                autocast=False,
            )
        if self.mode == "trainable" and self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.num_decisions,),
                initializer=(
                    self._balanced_bias_initializer()
                    if self._balanced_bias else self.bias_initializer
                ),
                regularizer=self.bias_regularizer,
                constraint=self.bias_constraint,
                trainable=True,
                autocast=False,
            )
        if self.trainable_logit_scale:
            self.logit_scale_weight = self.add_weight(
                name="logit_scale",
                shape=(),
                initializer=keras.initializers.Constant(self.logit_scale),
                trainable=True,
                autocast=False,
            )

        super().build(input_shape)

    # -----------------------------------------------------------------
    # Core: decision logits, leaf log-probabilities
    # -----------------------------------------------------------------

    def _balanced_bias_initializer(self) -> keras.initializers.Initializer:
        """The ``"balanced"`` bias: ``logit(pos_k / (pos_k + neg_k))`` per level.

        ``pos_k`` and ``neg_k`` count the live leaves that go right and left at
        level ``k``, so ``sigmoid(bias_k)`` is the fraction of the level's live
        leaves on the right. With a zero projection each level then splits its
        mass in proportion to its leaf counts. That makes every leaf exactly
        ``1/N`` where each level's live nodes all split in the same ratio (the
        tested ``N`` of 5, 6, 10 and 33 do), and merely closer to ``1/N`` where
        they do not (``N = 7``, ``100``). A power of two gives all zeros.

        :return: A ``Constant`` initializer of shape ``(num_decisions,)``.
        :rtype: keras.initializers.Initializer
        """
        depth = (self.output_dim - 1).bit_length()
        # numpy on purpose: ``build`` may run inside a traced graph, where a tensor
        # could not be read back. ``_path_bits`` is the one rule for both.
        goes_right, live = _path_bits(
            np.arange(self.output_dim)[None, :],
            _level_weights(depth)[:, None].astype(np.int64),
            self.output_dim,
        )
        # Node 0 of every level is live (its right half starts below N), so both
        # counts are at least 1 and the log is finite.
        bias = np.log((live & goes_right).sum(axis=1, dtype=np.float64)) - np.log(
            (live & ~goes_right).sum(axis=1, dtype=np.float64)
        )
        return keras.initializers.Constant(bias)

    def _decision_logits(
            self, inputs: keras.KerasTensor
    ) -> Tuple[keras.KerasTensor, str]:
        """Project the inputs to the ``d`` decision logits, in the tree dtype.

        Moves ``axis`` to the last position, optionally normalizes along it,
        applies ``x @ kernel (+ bias)`` and widens the result to the tree
        dtype. Builds the layer if it is not built yet, so :meth:`log_prob` and
        :meth:`label_log_prob` also work on a fresh layer.

        :param inputs: Input tensor; the dimension at ``axis`` must equal the
            ``input_dim`` the layer was built for.
        :type inputs: keras.KerasTensor
        :return: ``(z, tree_dtype)``: ``z`` has the input shape with ``axis``
            removed and a trailing dimension ``num_decisions``; ``tree_dtype``
            is ``max(incoming dtype, float32)`` as a dtype name.
        :rtype: Tuple[keras.KerasTensor, str]
        """
        if not self.built:
            self.build(tuple(inputs.shape))

        # The whole input path runs at the TREE dtype: the wider of the incoming
        # dtype and float32, never an absolute target. Under ``mixed_float16``
        # the input arrives as fp16; normalizing it there made ``1e-12`` round
        # to 0 (an all-zero row gave NaN) and ``sum(x**2)`` overflow at norm
        # 256 (an ``l2`` row of norm 317 came out uniform). Widening first
        # removes both. Do NOT write ``cast(x, "float32")``: that fixes fp16 but
        # NARROWS a float64 policy back to float32 precision (measured before:
        # float32 policy 8.0e-08, float64 policy 8.4e-08, identical). An earlier
        # plan's D-007 inlined ``getattr(d, "name", None) or str(d)``;
        # SUPERSEDED 2026-12-09 by ``common.widened_dtype`` / ``dtype_name``,
        # whose names are torch-safe. ``keras.backend.standardize_dtype`` stays
        # banned in ``src/``.
        #
        # A raw backend variable (a ``tf.Variable``) never gets here as one: the callers
        # pass ``inputs`` through ``common.as_floating`` first, which reads it into a
        # tensor. ``moveaxis`` below reads ``x.ndim`` and rejects a variable, and neither
        # ``convert_to_tensor`` nor a same-dtype ``cast`` converts one (measured, D-042;
        # an earlier comment here said ``cast`` did, and the layer crashed at any axis
        # but the last).
        tree_dtype = widened_dtype(inputs.dtype)
        x = keras.ops.cast(inputs, tree_dtype)
        if normalize_axis(self.axis, len(x.shape)) != len(x.shape) - 1:
            x = keras.ops.moveaxis(x, self.axis, -1)

        # Cosine-basis logits scale linearly with ``||x||``; without
        # normalization the sigmoid saturates.
        if self.input_normalization == "l2":
            x = x * keras.ops.rsqrt(
                keras.ops.sum(keras.ops.square(x), axis=-1, keepdims=True)
                + self._BASIS_NORM_EPS
            )
        elif self.input_normalization == "rms":
            x = x * keras.ops.rsqrt(
                keras.ops.mean(keras.ops.square(x), axis=-1, keepdims=True)
                + self._BASIS_NORM_EPS
            )

        # The weights are ``autocast=False``, so they are in their own dtype
        # (float32) here, inside ``__call__`` or not; they follow the tree.
        z = keras.ops.matmul(x, keras.ops.cast(self.kernel, tree_dtype))
        if self.bias is not None:
            z = z + keras.ops.cast(self.bias, tree_dtype)

        if self.logit_scale_weight is not None:
            z = z * keras.ops.cast(self.logit_scale_weight, tree_dtype)
        elif self.logit_scale != 1.0:
            # A Python float takes the dtype of ``z``.
            z = z * self.logit_scale

        # log_sigmoid, both table matrix products and the exp all run at
        # ``tree_dtype``; they must agree or the widening is undone by an
        # implicit promotion. In fp16 the sum of d log terms keeps three
        # significant digits and exp of a log probability below about -17 is
        # exactly zero.
        return z, tree_dtype

    def _leaf_log_probs(self, z: keras.KerasTensor, tree_dtype: str) -> keras.KerasTensor:
        """Leaf log-probabilities ``(..., N)`` from the decision logits ``(..., d)``.

        :param z: Decision logits, trailing dimension ``num_decisions``.
        :type z: keras.KerasTensor
        :param tree_dtype: Dtype name the products run in.
        :type tree_dtype: str
        :return: ``log p`` with trailing dimension ``output_dim``.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-12-09T143156-1f87a838/D-026: two matrix products of
        # log_sigmoid(+-z) against the static 0/1 tables, with no clip and no
        # renormalization. Do NOT go back to clip(sigmoid(z), eps, 1 - eps): its
        # gradient is exactly 0.0 past |z| > 16.1 (loss 31.9, gradient 0.0 at
        # z = 20), and eps**d underflows float32 from d >= 7. Do NOT multiply
        # per-level probabilities in a Python loop either: that is O(N) memory
        # per level, underflows the same way, and its flatten/reshape needed a
        # tensor-valued shape that JAX jit rejects. Do NOT divide by the row sum:
        # the unbalanced tree already puts exactly zero mass on padded leaves.
        # SUPERSEDED 2026-12-10 for the word "static" (D-039): the 0/1 tables are no
        # longer stored arrays; they are built in the graph from arange(N). The rest of
        # this anchor stands.
        # DECISION plan-2026-12-09T143156-1f87a838/D-039: the tables are built in the graph
        # from arange(N) (``_routing_tables``), NOT stored as float32 numpy arrays and
        # embedded as constants. Do NOT go back to a cached ``(d, N)`` numpy table or to
        # bool/int8 constants cast in the graph: at N = 1e6 the float32 constants cost
        # 160 MB of cache and 2.3 GB of peak memory, traced in 1.6 s and ran the first
        # call in 7.9 s; bool constants took 90 s to trace. The in-graph form is
        # identical to the last bit (0.0 difference, N = 5e4, 2e5, 1e6) and measured in
        # decisions.md D-039, with its cost: the tables are rebuilt on every call.
        pos, neg = _routing_tables(self.output_dim, tree_dtype)
        return (
            keras.ops.matmul(keras.ops.log_sigmoid(z), pos)
            + keras.ops.matmul(keras.ops.log_sigmoid(-z), neg)
        )

    def _finish(self, values: keras.KerasTensor, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Cast to :func:`_result_dtype` of the input and put ``axis`` back."""
        values = keras.ops.cast(values, _result_dtype(inputs.dtype))
        if normalize_axis(self.axis, len(values.shape)) != len(values.shape) - 1:
            values = keras.ops.moveaxis(values, -1, self.axis)
        return values

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Route the inputs down the tree and return probabilities or log-probabilities.

        Follow the Architecture Overview in the class docstring.

        :param inputs: Input tensor. The dimension at ``axis`` must equal the
            ``input_dim`` the layer was built for. A non-floating input is promoted to the compute dtype. So is the input of
            :meth:`log_prob` and :meth:`label_log_prob`.
        :type inputs: keras.KerasTensor
        :param training: Accepted for API compatibility and unused. Both
            modes are deterministic: no dropout, no stochastic routing.
        :type training: Optional[bool]
        :return: ``output="probs"``: probabilities summing to 1 along
            ``axis``; ``output="log_probs"``: their logarithms. Same shape as
            ``inputs`` except at ``axis``, which becomes ``output_dim``.
            float32 under a float16 input, the input dtype otherwise.
        :rtype: keras.KerasTensor
        """
        # A non-floating input is promoted to the compute dtype (D-040): Keras autocasts a
        # floating input only, and the arithmetic below needs a float.
        inputs = as_floating(inputs, self.compute_dtype)
        z, tree_dtype = self._decision_logits(inputs)
        log_probs = self._leaf_log_probs(z, tree_dtype)
        values = keras.ops.exp(log_probs) if self.output_mode == "probs" else log_probs
        return self._finish(values, inputs)

    def log_prob(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Log-probabilities of all ``output_dim`` classes, whatever ``output`` is.

        Same shape and dtype as ``call`` returns with ``output="log_probs"``.
        Finite at every logit. Materializes all ``N`` leaves: O(N) per row;
        use :meth:`label_log_prob` when only the label's value is needed.

        :param inputs: Input tensor, as for ``call``. Builds the layer if
            needed.
        :type inputs: keras.KerasTensor
        :return: ``log p`` with ``axis`` replaced by ``output_dim``.
        :rtype: keras.KerasTensor
        """
        # A non-floating input is promoted to the compute dtype (D-040): Keras autocasts a
        # floating input only, and the arithmetic below needs a float.
        inputs = as_floating(inputs, self.compute_dtype)
        z, tree_dtype = self._decision_logits(inputs)
        return self._finish(self._leaf_log_probs(z, tree_dtype), inputs)

    def label_log_prob(
            self,
            inputs: keras.KerasTensor,
            labels: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Log-probability of one given class per row, in O(d) per row.

        Derives the ``d`` bits of each label by shifts and masks on the integer label,
        together with the liveness of each node on its path (see :func:`_path_bits`), and
        never forms a ``(d, N)`` table or the ``N``-wide tensor. The traced graph holds no
        constant larger than the ``d`` level weights, whatever ``output_dim`` is (a test
        asserts it at ``N = 1e6``), so it is the form to use for a cross-entropy at a large
        ``output_dim``. Equals ``log_prob(inputs)`` taken at ``labels`` along ``axis``, in
        the same float32 arithmetic.

        :param inputs: Input tensor, as for ``call``. Builds the layer if
            needed.
        :type inputs: keras.KerasTensor
        :param labels: Integer class indices in ``[0, output_dim)``, shaped
            like ``inputs`` with ``axis`` removed.
        :type labels: keras.KerasTensor
        :return: Log-probabilities of shape ``labels.shape``; float32 under a
            float16 input, the input dtype otherwise. A label below 0 or at or
            above ``output_dim`` (a padded leaf is not a class) gives NaN in its
            row, so a wrong label cannot train silently, and its row gets a zero
            gradient; the other rows are unaffected.
        :rtype: keras.KerasTensor
        :raises ActivationArgumentError: If the static shape of ``labels`` differs from
            ``inputs`` with ``axis`` removed.
        """
        # A non-floating input is promoted to the compute dtype (D-040): Keras autocasts a
        # floating input only, and the arithmetic below needs a float.
        inputs = as_floating(inputs, self.compute_dtype)
        z, tree_dtype = self._decision_logits(inputs)
        batch_shape = tuple(z.shape[:-1])
        label_shape = tuple(labels.shape)
        if len(batch_shape) != len(label_shape) or any(
                a is not None and b is not None and a != b
                for a, b in zip(batch_shape, label_shape)
        ):
            raise ActivationArgumentError(
                f"labels must have shape {batch_shape} (the input shape with "
                f"axis {self.axis} removed), got {label_shape}"
            )
        # The range check runs in int64 so a wide label cannot wrap into range; an
        # invalid label is replaced by 0 for the arithmetic and its row is set to NaN
        # at the end (a select, so the NaN never multiplies into a gradient).
        wide = keras.ops.cast(labels, "int64")
        valid = keras.ops.logical_and(wide >= 0, wide < self.output_dim)
        leaf = keras.ops.cast(
            keras.ops.where(valid, wide, keras.ops.zeros_like(wide)), "int32"
        )[..., None]
        goes_right, live = _path_bits(
            leaf, _level_weights(self.num_decisions), self.output_dim
        )
        per_level = keras.ops.where(
            goes_right, keras.ops.log_sigmoid(z), keras.ops.log_sigmoid(-z)
        )
        values = keras.ops.sum(
            keras.ops.where(live, per_level, keras.ops.zeros_like(per_level)), axis=-1
        )
        values = keras.ops.where(
            valid, values, keras.ops.full_like(values, float("nan"))
        )
        return keras.ops.cast(values, _result_dtype(inputs.dtype))

    def compute_mask(
            self,
            inputs: keras.KerasTensor,
            previous_mask: Optional[keras.KerasTensor] = None
    ) -> Optional[keras.KerasTensor]:
        """Propagate an implicit Keras mask only if ``axis`` lies outside it.

        A mask of rank ``r`` covers the first ``r`` axes of the input (a
        ``Masking`` or ``Embedding(mask_zero=True)`` mask is ``(batch, time)``).
        The layer changes only the extent at ``axis``, so a mask that does not
        reach ``axis`` is still valid for the output. A mask that does reach it
        (``axis=1`` on ``(batch, 6, 4)`` with a ``(batch, 6)`` mask) would
        describe 6 positions of an output that now has ``output_dim`` of them,
        so it is dropped: ``None``.

        :param inputs: The layer input.
        :type inputs: keras.KerasTensor
        :param previous_mask: The mask Keras attached to ``inputs``, or ``None``.
        :type previous_mask: Optional[keras.KerasTensor]
        :return: ``previous_mask`` when ``axis`` is outside its rank, else ``None``.
        :rtype: Optional[keras.KerasTensor]
        """
        if previous_mask is None:
            return None
        if normalize_axis(self.axis, len(inputs.shape)) < len(previous_mask.shape):
            return None
        return previous_mask

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the input shape with ``axis`` replaced by ``output_dim``.

        Works before ``build``. If ``output_dim`` is still ``None`` it is
        inferred from the dimension at ``axis``, matching what ``build``
        will do.

        :param input_shape: Shape of the input, including the batch axis.
        :type input_shape: Tuple[Optional[int], ...]
        :return: The output shape.
        :rtype: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` is out of bounds for the rank of
            ``input_shape``, or if ``output_dim`` is ``None`` and the
            dimension at ``axis`` is also ``None``.
        """
        output_shape = list(input_shape)
        input_rank = len(input_shape)
        # The normalized axis is derived from THIS argument's rank, never
        # cached at build() time: a later call with a different-rank shape,
        # from a wrapper layer or an outer model, would otherwise resolve to
        # the wrong axis. ``self.axis`` is the configured value and the source
        # of truth. ``common.normalize_axis`` / ``axis_is_in_range`` are pure
        # functions of ``(axis, rank)`` and read no layer state.
        if not axis_is_in_range(self.axis, input_rank):
            raise ActivationArgumentError(
                f"axis {self.axis} is out of bounds for input shape "
                f"{input_shape}"
            )

        normalized_axis = normalize_axis(self.axis, input_rank)

        if self.output_dim is not None:
            output_shape[normalized_axis] = self.output_dim
        else:
            # Pre-build deterministic mode with output_dim=None: try to
            # infer from the input shape, matching what build() will do.
            inferred = input_shape[normalized_axis]
            if inferred is None:
                raise ActivationArgumentError(
                    "Cannot compute output shape: output_dim is None and "
                    f"input shape at axis {self.axis} is also None. Pass "
                    "output_dim explicitly or call build() first."
                )
            output_shape[normalized_axis] = inferred

        return tuple(output_shape)

    def compute_output_spec(self, inputs, training=None, **kwargs):
        """Declare the symbolic output spec, overriding the dtype under fp16.

        Keras' default implementation declares the symbolic output dtype as
        ``self.compute_dtype``. Under ``mixed_float16`` that is float16, and
        the surrounding Functional graph would then coerce the float32 tensor
        ``call()`` actually returns back down to fp16, the exact cast
        ``_finish`` avoids. So this declares float32 instead, from the same
        :func:`_result_dtype` that ``call`` uses. An integer or boolean input
        is declared as the compute dtype ``call`` promotes it to
        (:func:`~dl_techniques.layers.activations.common.floating_dtype_name`,
        the rule :func:`~dl_techniques.layers.activations.common.as_floating`
        applies), not as the integer dtype it arrives with.

        Accepts ``training`` and any other keyword Keras forwards to a layer
        call, so ``layer(keras.Input(...), training=False)`` works. Only the
        dtype is overridden; the shape still comes from
        :meth:`compute_output_shape`.

        :param inputs: Symbolic input, or a shape tuple.
        :param training: Accepted and ignored, as in ``call``.
        :param kwargs: Any other call keyword (for example ``mask``); ignored.
        :return: Spec with the routed shape and the declared dtype.
        :rtype: keras.KerasTensor
        """
        input_shape = inputs.shape if hasattr(inputs, "shape") else inputs
        output_shape = self.compute_output_shape(input_shape)
        out_dtype = _result_dtype(self.compute_dtype)
        if out_dtype == dtype_name(self.compute_dtype) and hasattr(inputs, "dtype"):
            # No fork under this policy: match the input dtype AFTER the promotion
            # ``call`` applies (``as_floating``, which decides through
            # ``floating_dtype_name``), as the cast in ``_finish`` does at runtime. An
            # integer or bool input is declared as the compute dtype it becomes; the
            # raw ``inputs.dtype`` declared the integer while ``call`` returned a float.
            out_dtype = floating_dtype_name(inputs.dtype, self.compute_dtype)
        return keras.KerasTensor(output_shape, dtype=out_dtype)

    def get_build_config(self) -> Dict[str, Any]:
        """Return the build-time input shape so the layer can rebuild on load.

        Without this, a layer whose parent's ``build()`` never calls it --
        an attention module that gates routing on a flag, for instance --
        would come back from a ``.keras`` file with no kernel and no bias.

        :return: ``{"input_shape": <shape>}`` if built, otherwise ``{}``.
        :rtype: Dict[str, Any]
        """
        if self.built and self._build_input_shape is not None:
            return {"input_shape": self._build_input_shape}
        return {}

    def build_from_config(self, config: Dict[str, Any]) -> None:
        """Rebuild from the config :meth:`get_build_config` produced.

        Does nothing if the config is empty, which is what an unbuilt layer
        saved.

        :param config: Value returned by :meth:`get_build_config`.
        :type config: Dict[str, Any]
        """
        if config and "input_shape" in config:
            self.build(config["input_shape"])

    def get_config(self) -> Dict[str, Any]:
        """Serialize every constructor argument, in both modes.

        ``output_dim`` is written back as the user supplied it, which may be
        ``None``, not as the value ``build`` resolved. A deterministic-mode
        layer that inferred its ``output_dim`` therefore infers it again
        after a reload, instead of being pinned to whatever shape it first
        saw.

        Trainable-only arguments are serialized in deterministic mode too, so
        the round trip is symmetric.

        :return: Config dict, including the base Layer config.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "output_dim": self._user_output_dim,
            "axis": self.axis,
            "mode": self.mode,
            "use_bias": self.use_bias,
            "input_normalization": self.input_normalization,
            "output": self.output_mode,
            "logit_scale": self.logit_scale,
            "trainable_logit_scale": self.trainable_logit_scale,
            "kernel_initializer": keras.initializers.serialize(
                self.kernel_initializer
            ),
            "bias_initializer": (
                _BALANCED_BIAS if self._balanced_bias
                else keras.initializers.serialize(self.bias_initializer)
            ),
            "kernel_regularizer": keras.regularizers.serialize(
                self.kernel_regularizer
            ),
            "bias_regularizer": keras.regularizers.serialize(
                self.bias_regularizer
            ),
            "kernel_constraint": keras.constraints.serialize(
                self.kernel_constraint
            ),
            "bias_constraint": keras.constraints.serialize(
                self.bias_constraint
            ),
        })
        return config


# ---------------------------------------------------------------------
