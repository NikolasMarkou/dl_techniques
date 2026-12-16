"""
Shared primitives for the ``layers/attention`` package: the attention-mask
bias constant and its dtype rule, ``apply_attention_mask`` (the fp16-safe way
to apply that bias), ``ssmax_logit_mask`` (the same keep, as the ``logit_mask``
of a Scalable-Softmax probability layer), ``validate_head_divisibility``,
``compute_attention_scale``, ``dtype_name``, the head layout pair
``split_heads`` / ``merge_heads``, ``create_qk_norms``,
``NON_LOGIT_PROBABILITY_TYPES`` with ``validate_logit_probability_type``, and
``probability_axis``.

Masking is a pair: ``MASK_BIAS_VALUE`` is only safe inside the dtype
``mask_dtype()`` returns, since ``np.float16(-1e9)`` is ``-inf`` and
``0 * -inf = NaN``. ``apply_attention_mask`` bundles the pair into one call so
a site cannot use half of it, takes the keep predicate itself with no
polarity inference, and by default treats a fully-masked row as keeping
everything rather than producing a NaN softmax (``rescue_axis=None`` opts
out). Adoption of these helpers across sibling modules is partial; a module
that declines one says so in a comment naming what it measured instead.

There is ONE rescue rule, ``_rescued_keep`` (a slice that keeps nothing keeps
everything): ``apply_attention_mask`` builds its bias from it and
``ssmax_logit_mask`` returns it, so the keys a site's softmax is biased away
from and the keys Scalable-Softmax counts as ``n`` cannot disagree. Neither is
a second masking helper; a site passes the same ``keep`` and ``rescue_axis`` to
both. ``ssmax_logit_mask`` answers ``None`` for every strategy that does not
count length (``ProbabilityOutput.needs_length_mask``), so a layer never spells
a probability type to decide.

``validate_head_divisibility`` (17 importers) and ``compute_attention_scale``
(19 importers) are consolidated here. **Those two counts are MECHANICAL.
Re-derive them before editing either**, from the repository root, with an AST
walk over ``layers/`` matching ``ast.ImportFrom`` whose last dotted module
component is ``common`` — a text search over-counts, since both names also
appear in prose (including in this docstring)::

    .venv/bin/python - <<'PY'
    import ast, collections, pathlib
    c = collections.Counter()
    for p in pathlib.Path("src/dl_techniques/layers").rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom):
                if (n.module or "").split(".")[-1] == "common":
                    c.update(a.name for a in n.names)
    print(c["validate_head_divisibility"], c["compute_attention_scale"])
    PY

It prints ``17 19``.

``apply_attention_mask``'s ``rescue_axis`` names the axis the CALLER's softmax
reduces over — never inferred, for the same reason polarity is never inferred.
**TEN of the FOURTEEN adopters** DERIVE the axis from their own
``probability_config`` rather than inheriting the ``-1`` default; the other
four (``beit_attention.py``, ``capsule_routing_attention.py``,
``mean_shift_attention.py``, ``ring_attention.py``) each have their own
documented reason not to: ``capsule_routing`` pins its axis, ``ring`` opts out,
and ``beit`` and ``mean_shift`` have no ``probability_config`` because their
softmax axis is fixed by construction.

Flat: no classes, no registry, no Keras serialization. A Keras
layer imports these the way it imports ``math``.

References:
    - Vaswani et al., 2017. Attention Is All You Need. (https://arxiv.org/abs/1706.03762)
    - ``GUIDE.md`` in this package, section "What lives in ``common.py``".
"""

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import keras

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.norms.factory import create_normalization_layer
from dl_techniques.utils.dtype_policy import mask_sentinel

# ---------------------------------------------------------------------

# DECISION plan-2026-07-27T130643-38c5646a/D-002: only bias inside a
# mask_dtype(...) chain, never the compute dtype -- np.float16(-1e9) is -inf.
# Never write (1 - keep) * MASK_BIAS_VALUE: 0 * -inf = NaN. See decisions.md.
MASK_BIAS_VALUE = mask_sentinel("float32")

# ---------------------------------------------------------------------

def mask_dtype(compute_dtype: str) -> str:
    """Dtype in which a masked softmax / logsumexp chain must be evaluated.

    Always at least float32, whatever the global mixed-precision policy. That is what
    keeps :data:`MASK_BIAS_VALUE` finite, and it keeps the ``logsumexp`` out of fp16. A
    ``float64`` policy is honored rather than silently downcast.

    :param compute_dtype: The layer's compute dtype (e.g. ``'float16'`` under
        ``mixed_float16``).
    :type compute_dtype: str

    :return: ``'float64'`` if the layer already computes in float64, else ``'float32'``.
    :rtype: str
    """
    return "float64" if compute_dtype == "float64" else "float32"


# ---------------------------------------------------------------------

def _rescued_keep(
        logits: Any,
        keep: Any,
        md: str,
        rescue_axis: Optional[Union[int, Sequence[int]]],
        caller: str,
) -> Any:
    """Return ``keep`` as a boolean tensor, with a slice that keeps nothing keeping everything.

    The one home of the rescue rule. :func:`apply_attention_mask` builds its bias from
    the result and :func:`ssmax_logit_mask` hands the same result to the probability
    layer, so the keys a softmax is biased away from and the keys Scalable-Softmax
    counts as ``n`` are decided by one function and cannot drift apart.

    :param logits: The scores the keep belongs to; only its static shape is read.
    :type logits: Any
    :param keep: The keep predicate, any tensor broadcastable against ``logits``.
    :type keep: Any
    :param md: The dtype ``keep`` is cast to for the ``> 0`` comparison
        (:func:`mask_dtype` of the logits).
    :type md: str
    :param rescue_axis: As in :func:`apply_attention_mask`: ``None`` for no rescue, an
        ``int`` or a non-empty tuple/list of ``int`` for the axes the caller's softmax
        reduces over.
    :type rescue_axis: Optional[Union[int, Sequence[int]]]
    :param caller: Name put in front of the error messages.
    :type caller: str
    :return: A boolean tensor of ``keep``'s own shape (not broadcast against
        ``logits``), ``True`` for a position that is attended.
    :rtype: Any
    :raises ValueError: For an invalid ``rescue_axis``, and for a ``keep`` broadcast
        across every named axis (see :func:`apply_attention_mask`).
    """
    kept = keras.ops.cast(keep, md) > 0.0
    if rescue_axis is None:
        return kept
    # D-018: normalize to a tuple of axes once, since keras.layers.Softmax
    # accepts a tuple axis and a deriving site can hand us one.
    axes = tuple(rescue_axis) if isinstance(rescue_axis, (tuple, list)) else (rescue_axis,)
    if not axes or not all(
            isinstance(a, int) and not isinstance(a, bool) for a in axes
    ):
        raise ValueError(
            f"{caller}: rescue_axis={rescue_axis!r} is not an axis. "
            "Pass an int, a non-empty tuple/list of ints (the axes the caller's "
            "softmax reduces over, as `keras.layers.Softmax` spells them), or "
            "None to opt out of the fully-masked-slice rescue."
        )
    # D-017: static shapes only. Rejected only when broadcast (size 1) while
    # logits is genuinely longer -- a length-1 key axis with logits also size 1 is an ordinary single-token sequence, not a mistake.
    keep_shape = tuple(getattr(keep, "shape", ()) or ())
    logits_shape = tuple(getattr(logits, "shape", ()) or ())
    if all(
            -len(keep_shape) <= a < len(keep_shape)
            and -len(logits_shape) <= a < len(logits_shape)
            and keep_shape[a] == 1
            and logits_shape[a] not in (1, None)
            for a in axes
    ):
        raise ValueError(
            f"{caller}: `keep` has shape {keep_shape}, whose extent "
            f"along rescue_axis={rescue_axis} is size 1, while `logits` has "
            f"shape {logits_shape} — so the predicate is broadcast across the "
            "axis the caller's softmax reduces over. Softmax is invariant to a "
            "constant shift of the axis it reduces over, so such a mask cannot "
            "mask anything and would be silently ignored. Broadcast the mask "
            "along the softmax axis, pass the axis this site's softmax actually "
            "reduces over as `rescue_axis=`, or pass `rescue_axis=None` to opt "
            "out of the fully-masked-slice rescue entirely."
        )
    # A row that keeps nothing keeps everything; for a multi-axis softmax a
    # "row" is the joint block over axes, computed by one keras.ops.any call.
    return keras.ops.logical_or(
        kept,
        keras.ops.logical_not(
            keras.ops.any(
                kept,
                axis=axes[0] if len(axes) == 1 else axes,
                keepdims=True,
            )
        ),
    )

# ---------------------------------------------------------------------

def apply_attention_mask(
        logits: Any,
        keep: Any,
        *,
        out_dtype: Optional[str] = None,
        rescue_axis: Optional[Union[int, Sequence[int]]] = -1,
) -> Any:
    """Add the additive attention-mask bias to ``logits`` in a dtype where it is finite.

    Generalizes the one hand-written-correct instance of this pattern in the package
    (``energy_attention.py``, anchor ``plan_2026-07-13_57c9833e/D-009``). The whole
    logits -> bias -> softmax chain runs in :func:`mask_dtype`, and the bias is built
    with ``keras.ops.where`` rather than arithmetic, so ``0 * -inf = NaN`` cannot happen
    at all. That is a structural guarantee, not a consequence of the dtype.

    Architecture:

    .. code-block:: text

          logits [any shape]         keep [broadcastable]
                  │                           │
                  ▼                           ▼
        cast to mask_dtype(..)       kept = cast(keep) > 0
             (>= float32)                     │
                  │              ┌────────────┴────────────┐
                  │              ▼                         ▼
                  │      rescue_axis is None       an int, or a tuple
                  │         (rescue OFF)                   │
                  │              │              reject a keep broadcast
                  │              │              over every named axis
                  │              │                         │
                  │              │              a slice keeping nothing
                  │              │              keeps everything, joint
                  │              │              over the named axes
                  │              └────────────┬────────────┘
                  │                           ▼
                  │       ┌────────────────────────────────────────┐
                  │       │ bias = where(kept, 0, MASK_BIAS_VALUE) │
                  │       └───────────────────┬────────────────────┘
                  │                           │
                  └───────────────────────┬───┘
                                          ▼
                                   logits + bias
                                          │
                             ┌────────────┴────────────┐
                             ▼                         ▼
                     out_dtype is None          out_dtype given
                     -> mask_dtype(..)          -> cast to it
                             │                         │
                             └────────────┬────────────┘
                                          ▼
                              biased logits, for the
                              caller's own softmax

    A ``rescue_axis`` that is neither ``None``, an ``int``, nor a non-empty tuple of
    ``int`` raises before any of the above runs.

    No ``expand_dims``, ``reshape`` or ``repeat`` happens here. Each call site keeps its
    own broadcast and cast order and passes an already-broadcastable ``keep``.

    Degenerate-row semantics (the default). A slice of ``keep`` that keeps nothing
    is treated as keeping everything: it receives no bias at all, and its softmax is a
    finite spread over every key instead of ``softmax(all -inf) = 0/0 = NaN``. This is
    on by default (``rescue_axis=-1``). ``rescue_axis=None`` opts out and restores the
    un-rescued, NaN-capable behavior. The cost of the default is real: a caller whose
    mask is wrong gets finite garbage rather than a loud NaN.

    :param logits: Pre-softmax attention scores, any shape, any float dtype. Cast up to
        ``mask_dtype(...)`` internally; the caller's tensor is not modified.
    :type logits: keras.KerasTensor
    :param keep: The keep predicate, supplied by the call site: any tensor
        broadcastable against ``logits`` whose nonzero / ``True`` entries mean "attend
        to this position". Bool, integer and float masks are all accepted (compared as
        ``> 0`` after casting). No polarity inference is performed — a site whose mask
        spells masking as ``mask == 0`` passes its own inverted expression, and a site
        holding a boolean keep-mask passes it straight through.

        ``keep`` must be binary (``{0, 1}`` / ``{False, True}``).
        The comparison is ``> 0``, so a graded value such as ``0.5`` is a full keep —
        it receives no bias at all. This differs from the
        arithmetic form ``logits + (1 - m) * MASK_BIAS_VALUE`` that this helper
        replaced, which interpolated (``m = 0.5`` gave ``-5e8``, i.e. effectively
        masked). Measured at ``GatedAttention`` in float32 with a masked half of
        ``0.5``: this helper reproduces the all-ones output exactly while the old
        form reproduced the hard-mask output exactly, a difference of 1.81. Soft
        masking is not a supported mode and must not be added: an additive
        ``-inf``-scale bias has no meaningful partial value, and a per-element
        interpolation is the very ``0 * -inf`` arithmetic the D-002 anchor forbids.
        Pinned by ``test_common.py::TestApplyAttentionMaskAssumesABinaryKeep``.
    :type keep: keras.KerasTensor
    :param out_dtype: Dtype of the returned tensor. ``None`` (the default) returns
        ``mask_dtype(...)`` — the safe choice, which keeps the biased logits out of
        fp16 so that even a fully-masked row stays finite. Pass the compute dtype
        explicitly only where the downstream consumer has been verified safe with
        ``-inf`` entries (i.e. every softmax row provably keeps at least one position
        and nothing but a softmax consumes the result).
    :type out_dtype: Optional[str]
    :param rescue_axis: Axis of ``keep`` along which the downstream softmax reduces
        (the key axis). Defaults to ``-1``, i.e. the rescue is on: a slice of
        ``keep`` along the last axis that keeps nothing is treated as keeping
        everything, so an all-``MASK_BIAS_VALUE`` row is never formed and
        ``softmax(all -inf) = 0/0 = NaN`` is structurally impossible.

        Pass ``rescue_axis=None`` to opt out — the un-rescued behavior, in which a
        fully-masked row keeps its full ``MASK_BIAS_VALUE`` bias (finite in
        :func:`mask_dtype`, ``NaN`` after a softmax once cast back to fp16). Opt out
        only where a wrong mask should be a loud failure rather than finite garbage.

        Pass an explicit axis where the downstream softmax does not reduce over the
        last axis. The default is a documented constant, not an inference: this
        function never looks at the rank or shape of ``logits`` to pick an axis. That
        is the same rule as the polarity rule on ``keep`` — the caller states what it
        means, and this helper guesses nothing.

        Note the rescue is evaluated on ``keep``'s own shape, before any broadcast
        against ``logits``, so a rank-2 ``(B, N)`` key mask expanded to ``(B, 1, 1, N)``
        is rescued per batch element, which is what "this mask keeps nothing" means
        for that layout.

        A tuple/list of axes is also accepted, because ``keras.layers.Softmax``
        accepts one and the deriving sites forward it verbatim. The rescue is then
        joint over those axes: a whole reduced block that keeps nothing keeps
        everything. That is the exact generalization, not an approximation. See the
        D-018 comment in the body below.
    :type rescue_axis: Optional[Union[int, Sequence[int]]]

    :raises ValueError: If ``rescue_axis`` is neither ``None``, an ``int``, nor a
        non-empty tuple/list of ``int``. The message names the parameter; an internal
        ``TypeError`` from comparing an ``int`` against a tuple is never an acceptable
        outcome (D-018).
    :raises ValueError: If ``keep`` is broadcast across ``rescue_axis`` — i.e. its
        static extent there is 1 while ``logits`` is statically longer, along every
        named axis. Such a predicate is constant over the block the caller's softmax
        reduces over. Softmax is invariant to a constant shift of that block, so the
        mask provably cannot mask anything, whatever the implementation does.

        It is a hard error rather than a silent no-op because it is a
        shape-error-free caller mistake: a query-axis mask supplied where a key-axis
        mask was expected, or a mask that was never broadcast.

        It is not raised in four cases: ``rescue_axis`` is ``None`` (no softmax axis
        was named); the extent is unknown at trace time; ``logits`` is itself size 1
        along that axis (an ordinary single-token sequence); or, for a multi-axis
        softmax, ``keep`` varies along at least one of the named axes.
        See the D-017 and D-018 comments in ``_rescued_keep``.

    :return: ``logits + bias``, broadcast to the common shape of ``logits`` and
        ``keep``, in ``out_dtype`` if given, else in ``mask_dtype(...)``.
    :rtype: keras.KerasTensor
    """
    # DECISION plan-2026-09-03T033750-9bdf25f4/D-007: the dtype name is read with
    # dtype_name (getattr(d, "name", None) or str(d)), not keras.backend.standardize_dtype (a banned Keras-2 residue) or a bare str(d) (wrong for a tf.DType). See decisions.md.
    md = mask_dtype(dtype_name(logits))
    x = keras.ops.cast(logits, md)
    kept = _rescued_keep(logits, keep, md, rescue_axis, "apply_attention_mask")
    # Both `where` branches are tensors IN `md`: a bare Python `0.0` / `-1e9` pair is
    # promoted to float32 and then collides with float64 logits under a float64 policy.
    bias = keras.ops.where(
        kept,
        keras.ops.zeros_like(x),
        keras.ops.full_like(x, MASK_BIAS_VALUE),
    )
    biased = x + bias
    if out_dtype is not None:
        biased = keras.ops.cast(biased, out_dtype)
    return biased

# ---------------------------------------------------------------------

def ssmax_logit_mask(
        attn_prob: Any,
        logits: Any,
        keep: Any,
        *,
        rescue_axis: Optional[Union[int, Sequence[int]]] = -1,
) -> Optional[Any]:
    """Return the ``logit_mask`` an attention site hands its probability layer, or ``None``.

    Scalable-Softmax scales the logits by ``s * log(n)``. Given no mask it takes ``n``
    from the size of the key axis, which is the PADDED length inside an attention layer
    and, for a causal row, ``K`` instead of ``i + 1``. A site that owns a keep tensor
    passes this function's result as ``logit_mask=`` so that ``n`` counts the kept keys.

    The result is the RESCUED keep, the same one :func:`apply_attention_mask` biases the
    logits with, because a row that keeps nothing is rescued to keep everything there:
    the original keep would give such a row ``n = 0`` while its logits were left
    unbiased. Pass the ``keep`` and ``rescue_axis`` the site gives
    :func:`apply_attention_mask`, and call this with the unbiased or the biased logits
    (only their shape and dtype are read).

    For any other strategy the answer is ``None``: ``ProbabilityOutput`` refuses a
    ``logit_mask`` it cannot apply, and ``softmax`` would gain nothing from one. The
    question "does this strategy count length" stays inside ``ProbabilityOutput``
    (``needs_length_mask``), so no attention layer spells a probability type.

    :param attn_prob: The site's ``ProbabilityOutput``.
    :type attn_prob: Any
    :param logits: The scores the keep belongs to, any float dtype.
    :type logits: Any
    :param keep: The keep predicate of the site, as given to
        :func:`apply_attention_mask`.
    :type keep: Any
    :param rescue_axis: The ``rescue_axis`` of the site's :func:`apply_attention_mask`
        call (``None`` for a keep that provably never drops a whole row).
    :type rescue_axis: Optional[Union[int, Sequence[int]]]
    :return: A boolean tensor of ``keep``'s shape, or ``None`` when ``attn_prob`` does
        not count length.
    :rtype: Optional[Any]
    :raises ValueError: As :func:`apply_attention_mask`, for an invalid ``rescue_axis``
        or a ``keep`` broadcast across it.
    """
    if not attn_prob.needs_length_mask:
        return None
    # DECISION plan-2026-12-09T143156-1f87a838/D-030: return the RESCUED keep from the
    # one rule _rescued_keep, never the raw keep, and keep it the only home of that rule
    # (apply_attention_mask calls it too). A row that keeps nothing is biased nowhere, so
    # it must count every key; the raw keep gives it n = 0 clamped to min_length. Do NOT
    # add a second rescue here and do NOT spell the probability type to decide. See decisions.md.
    return _rescued_keep(
        logits, keep, mask_dtype(dtype_name(logits)), rescue_axis, "ssmax_logit_mask"
    )


def validate_head_divisibility(
        dim: int,
        num_heads: int,
        *,
        dim_name: str = "dim",
        num_heads_name: str = "num_heads",
) -> None:
    """Validate that a model dimension splits evenly across attention heads.

    Multi-head attention reshapes ``(..., dim)`` into ``(..., num_heads, dim //
    num_heads)``; an uneven split silently drops or duplicates features, so this is a
    hard constructor precondition rather than a warning. Call from ``__init__``.

    The ``*_name`` keyword arguments exist so each call site can name its own
    constructor arguments (``hidden_size``, ``embed_dim``, ...) in the error message
    while sharing one implementation.

    :param dim: Total model / embedding dimension to be split across heads.
    :type dim: int
    :param num_heads: Number of attention heads.
    :type num_heads: int
    :param dim_name: Name of the ``dim`` argument as spelled by the calling layer,
        used only in the error message. Defaults to ``'dim'``.
    :type dim_name: str
    :param num_heads_name: Name of the ``num_heads`` argument as spelled by the calling
        layer, used only in the error message. Defaults to ``'num_heads'``.
    :type num_heads_name: str

    :raises ValueError: If ``dim`` is not divisible by ``num_heads``. The message names
        both offending values.

    :return: ``None``. Raises on failure, returns silently on success.
    :rtype: None
    """
    if dim % num_heads != 0:
        raise ValueError(
            f"{dim_name} ({dim}) must be divisible by {num_heads_name} ({num_heads})"
        )


def compute_attention_scale(head_dim: int) -> float:
    """Softmax temperature ``1 / sqrt(head_dim)`` as a plain Python ``float``.

    Call this from ``__init__`` or ``build``, never from ``call()``. The returned
    value is a Python scalar precisely so that it folds into the traced graph as a
    constant; computing it inside ``call()`` with ``keras.ops.sqrt`` would add a live
    op to every forward pass for a quantity that is fixed at construction time. This is
    the standing anchor ``plan_2026-06-14_33b77a7a/D-002``, already pinned in
    ``lighthouse_attention.py``.

    Note the direction: the scale divides the logits (it is ``1/sqrt(d)``, not
    ``sqrt(d)``). Layers storing ``self.scale = sqrt(head_dim)`` and later dividing by
    it are a different convention and must not adopt this helper without checking their
    ``call()``.

    :param head_dim: Per-head dimension (``dim // num_heads``). Expected positive, and
        not re-validated here: adopting this helper at an
        existing call site must not change which exception that site raises. Callers
        validate ``dim`` / ``num_heads`` via :func:`validate_head_divisibility` and their
        own positivity checks in ``__init__``.
    :type head_dim: int

    :return: ``1.0 / sqrt(head_dim)`` as a Python ``float``, never a tensor.
    :rtype: float
    """
    return 1.0 / math.sqrt(float(head_dim))


def dtype_name(x: Any) -> str:
    """The dtype of a tensor as the plain string Keras and :func:`mask_dtype` expect.

    ``getattr(x.dtype, "name", None) or str(x.dtype)``: a ``tf.DType`` and a numpy
    ``dtype`` carry ``.name`` (``'float16'``), while a backend that hands back a bare
    string has no ``.name`` and ``str`` of it is already right. ``str`` alone is wrong
    for a ``tf.DType`` (it renders ``"<dtype: 'float16'>"``), and
    ``keras.backend.standardize_dtype`` is a Keras-2 residue banned across ``src/``.
    Reads ``x.dtype`` only, so it also accepts a ``keras.KerasTensor`` and a symbolic
    tensor inside a traced ``call()``.

    :param x: Any object with a ``.dtype`` attribute: a tensor, a variable, a numpy
        array or a ``keras.KerasTensor``.
    :type x: Any

    :raises AttributeError: If ``x`` has no ``.dtype``. A dtype object itself is not
        accepted; pass the tensor.

    :return: The dtype name, e.g. ``'float16'``, ``'bfloat16'`` or ``'float32'``.
    :rtype: str
    """
    # DECISION plan-2026-11-11T131349-13b28b37/D-025: this is the ONE home of the
    # `getattr(d, "name", None) or str(d)` idiom (equivalence and the banned
    # alternatives: D-007 of plan-2026-09-03T033750-9bdf25f4, cited in
    # apply_attention_mask). Do not re-spell it at a site, a second copy is
    # the duplication this helper removed; a guard in test_common.py walks the
    # package for it.
    return getattr(x.dtype, "name", None) or str(x.dtype)

# ---------------------------------------------------------------------


def split_heads(x: keras.KerasTensor, num_heads: int, head_dim: int) -> keras.KerasTensor:
    """Split a projection ``(B, L, num_heads * head_dim)`` into ``(B, num_heads, L, head_dim)``.

    Pure data movement: a reshape to ``(B, L, num_heads, head_dim)`` and a transpose
    that moves the head axis ahead of the sequence axis. It contains no scaling,
    normalisation, cast or mask, so it is bit-identical to the private reshape and
    transpose it replaces; where a layer multiplies by the attention scale (before or
    after the score matmul) is a separate, numerically visible choice that stays at
    the layer.

    Call it inside ``call()``, on a tensor the layer has just projected. The
    batch axis is passed to the reshape as ``-1`` and the length is read from
    ``keras.ops.shape(x)[1]``, so a static, a dynamic and a ``None`` batch or length
    all work (eager, under ``tf.function`` and in a functional model).

    :param x: A projection output of shape ``(B, L, num_heads * head_dim)``.
    :type x: keras.KerasTensor
    :param num_heads: Number of heads ``H``.
    :type num_heads: int
    :param head_dim: Per-head width of THIS tensor. It is not always the layer's
        ``head_dim``: a layer with a separate value width passes that width for ``v``.
    :type head_dim: int

    :raises Exception: Nothing is validated here. If the last axis of ``x`` is not
        ``num_heads * head_dim`` the backend's own reshape error surfaces (its type
        differs between eager and traced execution).

    :return: The same values as ``(B, num_heads, L, head_dim)``.
    :rtype: keras.KerasTensor
    """
    # DECISION plan-2026-11-11T131349-13b28b37/D-033: the length comes from
    # keras.ops.shape(x)[1] and the batch is -1, so the helper takes no batch_size
    # or seq_len argument. Do NOT pass a static seq_len (it breaks a None length) or a
    # tensor the caller read earlier (it has to be threaded through every call
    # site, which is how each layer grew its own private copy). Do NOT fold the
    # attention scale into this helper: beit scales q BEFORE the matmul and the others
    # after it, which rounds differently. See decisions.md.
    length = keras.ops.shape(x)[1]
    x = keras.ops.reshape(x, (-1, length, num_heads, head_dim))
    return keras.ops.transpose(x, (0, 2, 1, 3))


def merge_heads(x: keras.KerasTensor) -> keras.KerasTensor:
    """Merge ``(B, num_heads, L, head_dim)`` back into ``(B, L, num_heads * head_dim)``.

    The inverse of :func:`split_heads`: a transpose that puts the sequence axis
    back ahead of the head axis, then a reshape that fuses the last two. ``num_heads``
    and ``head_dim`` are read from the tensor, so a layer whose value width differs
    from its key width needs no extra argument. The batch axis is ``-1`` and the
    length comes from ``keras.ops.shape``, like :func:`split_heads`.

    :param x: Per-head attention output of shape ``(B, num_heads, L, head_dim)``.
        The head and width axes must be static.
    :type x: keras.KerasTensor

    :return: The same values as ``(B, L, num_heads * head_dim)``.
    :rtype: keras.KerasTensor
    """
    x = keras.ops.transpose(x, (0, 2, 1, 3))
    shape = keras.ops.shape(x)
    return keras.ops.reshape(x, (-1, shape[1], shape[2] * shape[3]))


# ---------------------------------------------------------------------


def create_qk_norms(
        qk_norm_type: Optional[str],
        qk_norm_kwargs: Optional[Dict[str, Any]],
        suffix: str = "",
) -> Tuple[Optional[keras.layers.Layer], Optional[keras.layers.Layer]]:
    """Create the optional query / key normalization pair of an attention layer.

    The conditional pair: ``qk_norm_type=None`` means "no QK-norm" and returns
    ``(None, None)``; anything else builds two separate, unbuilt instances through
    :func:`~dl_techniques.layers.norms.factory.create_normalization_layer`, the query
    norm first. Assign the result as one statement so Keras tracks q before k::

        self.q_norm, self.k_norm = create_qk_norms(qk_norm_type, qk_norm_kwargs)

    A layer holding two streams calls it twice with a ``suffix`` (``"_1"``,
    ``"_2"``). The names are ``q_norm{suffix}`` and ``k_norm{suffix}``, passed
    through verbatim: they are weight paths, so a rename breaks saved archives.

    Do not use it where the norms are created unconditionally (``GatedAttention``
    defaults ``qk_norm_type`` to a string and has no "off" state): there a ``None``
    type must keep raising the factory's error, and through this helper it would
    silently build a layer without QK-norm.

    :param qk_norm_type: Normalization key understood by the factory
        (``'rms_norm'``, ``'layer_norm'``, ...), or ``None`` for no QK-norm.
    :type qk_norm_type: Optional[str]
    :param qk_norm_kwargs: Keyword arguments forwarded to the factory for BOTH
        norms. ``None`` and ``{}`` are the same. Never mutated.
    :type qk_norm_kwargs: Optional[Dict[str, Any]]
    :param suffix: Appended to ``'q_norm'`` and ``'k_norm'``. Defaults to ``''``.
    :type suffix: str

    :raises ValueError: The factory's error for an unknown ``qk_norm_type`` or
        invalid ``qk_norm_kwargs``. A mistyped type is never read as "off".

    :return: ``(q_norm, k_norm)``, two distinct unbuilt layers, or ``(None, None)``
        when ``qk_norm_type`` is ``None``.
    :rtype: Tuple[Optional[keras.layers.Layer], Optional[keras.layers.Layer]]
    """
    # DECISION plan-2026-11-11T131349-13b28b37/D-034: ONLY ``None`` means "off", and
    # q is created before k, so the order Keras tracks them in (and the order their
    # weights appear in) matches the twelve spellings this replaced. Do NOT adopt it at
    # GatedAttention (unconditional: None would silently drop the norms) and do NOT
    # rename the suffixed names (weight paths). test_common.py::TestCreateQkNorms.
    if qk_norm_type is None:
        return None, None
    kwargs = qk_norm_kwargs or {}
    q_norm = create_normalization_layer(qk_norm_type, name=f"q_norm{suffix}", **kwargs)
    k_norm = create_normalization_layer(qk_norm_type, name=f"k_norm{suffix}", **kwargs)
    return q_norm, k_norm


# ---------------------------------------------------------------------

NON_LOGIT_PROBABILITY_TYPES: Tuple[str, ...] = (
    "routing",
    "deterministic_routing",
    "routing_probabilities",
    "hierarchical",
    "hierarchical_routing",
    "square_root_simplex",
)
"""``ProbabilityOutput`` types that do not take score logits.

The routing and hierarchical types consume features: they need a fixed ``output_dim``
and replace a ``Dense`` layer, so they cannot normalise attention scores whose last
axis is the (dynamic) key length. ``square_root_simplex`` consumes the coordinates of a
free weight and is sign invariant, so a score of -5 would get the weight of +5. Lower case,
as :func:`validate_logit_probability_type` compares after lowering the caller's value.
Every ``ProbabilityOutput`` spelling that builds a routing class is listed, including
the canonical registry key ``routing_probabilities`` that ``ProbabilityOutput`` stores;
``test_common.py::TestValidateLogitProbabilityType`` fails when a spelling is missing.
"""


def validate_logit_probability_type(probability_type: str, layer_name: str) -> None:
    """Reject a ``probability_type`` that cannot normalise attention score logits.

    The check every attention layer that builds its softmax through
    :class:`~dl_techniques.layers.activations.probability_output.ProbabilityOutput`
    runs in ``__init__``: the types in :data:`NON_LOGIT_PROBABILITY_TYPES` are
    refused up front, before any sub-layer is built, with a message that names the
    offending value, the layer and the reason. The comparison is case-insensitive because
    ``ProbabilityOutput`` itself lowercases the type, and so that every spelling is
    refused the way the lowercase one already was.

    This is a deliberate behaviour change, not only a readability fix. Before the
    helper, ten of the thirteen adopting layers compared case-sensitively, so
    ``"Routing"`` and ``"Deterministic_Routing"`` were not refused there. Measured at
    the base commit on CPU: eight of them (``MultiHeadLatentAttention``,
    ``RPCAttention``, ``GatedAttention``, ``LighthouseAttention``,
    ``GroupedQueryAttention``, ``NonLocalAttention``, ``WindowAttention``,
    ``SingleWindowAttention``) built and ran to a finite output with the mixed-case
    spelling, so a configuration that used to run is now an error; two
    (``HopfieldAttention``, ``SharedWeightsCrossAttention``) built and then failed at
    the first call; the mixed-case ``"Hierarchical"`` spellings failed inside
    ``ProbabilityOutput`` at construction with an ``output_dim`` message. The other
    three layers (``CapsuleRoutingSelfAttention``, ``MultiHeadCrossAttention``,
    ``DifferentialMultiHeadAttention``) already lowercased the value.

    :param probability_type: The caller's ``probability_type`` argument, as given.
        A value that is not a ``str`` is not judged here (it is left to
        ``ProbabilityOutput``, which reports it).
    :type probability_type: str
    :param layer_name: The class name of the calling layer, used verbatim in the
        message (``"GroupedQueryAttention"``).
    :type layer_name: str

    :raises ValueError: If ``probability_type.lower()`` is one of
        :data:`NON_LOGIT_PROBABILITY_TYPES`. The message reads
        ``Invalid probability_type '<value>': not supported by <layer_name> ...``.

    :return: ``None``. Raises on failure, returns silently on success.
    :rtype: None
    """
    # DECISION plan-2026-11-11T131349-13b28b37/D-035: the type is lowered ONCE here,
    # so a mixed-case invalid type ("Routing") is refused at every adopting layer. Ten
    # of the thirteen layers compared case-sensitively before and did not refuse it
    # (measured at the base commit: eight ran it, two failed at the first call), a
    # deliberate change that turns a config that used to run into an error (valid
    # configs are untouched: test_common.py::
    # TestValidateLogitProbabilityType). Do NOT re-spell the tuple or the lowering at
    # a layer (an AST guard walks the package) and do NOT drop the "Invalid
    # probability_type" and "not supported" phrases: two layer test files match on them.
    if isinstance(probability_type, str) and (
        probability_type.lower() in NON_LOGIT_PROBABILITY_TYPES
    ):
        if probability_type.lower() == "square_root_simplex":
            reason = (
                "'square_root_simplex' reads the coordinates of a free weight and is "
                "sign invariant, so a large negative score would get a large weight"
            )
        else:
            reason = (
                "The routing/hierarchical types consume features and replace a Dense "
                "layer rather than normalising score logits"
            )
        raise ValueError(
            f"Invalid probability_type '{probability_type}': not supported by "
            f"{layer_name}. {reason}; use one of 'softmax', 'sparsemax', 'threshmax', "
            f"'adaptive' or 'ssmax'."
        )


# ---------------------------------------------------------------------


def probability_axis(probability_config: Optional[Dict[str, Any]]) -> int:
    """Return the softmax axis a layer's ``probability_config`` asks for.

    The value an attention layer passes as ``rescue_axis`` to
    :func:`apply_attention_mask`: the axis its own ``ProbabilityOutput`` reduces
    over, which is the ``"axis"`` entry of the config and ``-1`` when the config is
    ``None``, empty or has no such entry (the same default ``ProbabilityOutput``
    applies). The entry is returned as given; nothing is validated or normalised.

    It is for layers whose score normalisation is built from a caller-supplied
    ``probability_config`` with the axis free. A layer that fixes the axis by its own
    maths (``capsule_routing_attention``: ``-1``, ``-2``, ``-1`` per site, set in
    ``_site_config``) must not use it, and neither may a layer with no
    ``probability_config`` (``beit``, ``mean_shift``).

    :param probability_config: The layer's ``probability_config`` argument, or ``None``.
        Never mutated.
    :type probability_config: Optional[Dict[str, Any]]

    :return: ``probability_config["axis"]`` if present, else ``-1``.
    :rtype: int
    """
    # DECISION plan-2026-11-11T131349-13b28b37/D-035: ONE spelling of the lookup that
    # nine layers wrote as ``(self.probability_config or {}).get("axis", -1)``; the
    # deriver census in test_common.py counts the call-site spelling
    # ``rescue_axis=probability_axis(self.probability_config``. Do NOT use it at
    # capsule_routing (its three axes come from the routing maths, a config value
    # there is overridden) and do NOT clamp or validate here: apply_attention_mask
    # already rejects a size-one rescue axis with its own message.
    return (probability_config or {}).get("axis", -1)
