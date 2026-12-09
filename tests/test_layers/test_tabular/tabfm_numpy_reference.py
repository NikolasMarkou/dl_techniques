"""Independent NumPy transcription of the TabFM forward pass (parity oracle).

This module is an independent float64 transcription of the TabFM PyTorch
forward pass published by Google Research (``google-research/tabfm``, source
under Apache-2.0, read at commit ``dc64ff2caf6c01685fb94fee0e10175615c74628``).
It was written from a question-by-question specification of that source, not
from any Keras layer in this repository and not by copying upstream code: the
formulation below is this repository's own. Upstream line numbers appear in
comments only as pointers (``M:`` is ``tabfm/src/pytorch/model.py``).

It is the shared oracle for the TabFM layer tests
(``tests/test_layers/test_tabular/``) and the model tests
(``tests/test_models/test_tabfm/``). Import it with::

    from tests.test_layers.test_tabular import tabfm_numpy_reference as ref

Contract
--------
* Pure NumPy. No Keras, TensorFlow or torch import. Plain functions, no state.
* Weights live in a ``state_dict``: a ``dict`` mapping the PyTorch parameter and
  buffer names of the official checkpoint (for example
  ``"col_embedder.tf_col.blocks.0.mab1.attn.q_proj.weight"``) to arrays in the
  PyTorch layout (a ``nn.Linear`` weight is ``[out, in]``).
* Every compute function takes ``dtype`` (default ``np.float64``). Inputs, weights
  and every intermediate are cast to ``dtype`` and stay in it: a ``float32`` run
  is float32 end to end, which is what the Keras layers do, so
  ``forward(sd, cfg, inp, np.float32) - forward(sd, cfg, inp, np.float64)`` is the
  float32 rounding noise floor ``g`` of the computation.
* A key-keep mask is a boolean array broadcastable to ``[N, 1, 1, Tk]``; ``True``
  means "may attend". A query row with no kept key yields NaN (upstream's
  behaviour there is not pinned by its source; callers keep ``train_size >= 1``).
* ``param_shapes`` / ``random_state_dict`` / ``make_inputs`` generate the
  PyTorch-named weights and the dict inputs the model takes.
"""

import math
from typing import Dict, Mapping, Optional, Set, Tuple, Union

import numpy as np

Config = Dict[str, object]
StateDict = Dict[str, np.ndarray]
Shapes = Dict[str, Tuple[int, ...]]
DType = Union[type, np.dtype]

# ---------------------------------------------------------------------
# Named constants (each one is a literal of the upstream source)
# ---------------------------------------------------------------------

#: RMSNorm epsilon, the constructor default and never overridden (M:51).
RMS_EPS = 1e-6
#: Truncated literal that scales the query logits (M:148); not ``1/ln(2)`` exact.
QUERY_SCALE_CONSTANT = 1.442695041
#: ``F.softplus`` default threshold: above it the function is the identity.
SOFTPLUS_THRESHOLD = 20.0
#: Value that replaces NaN cells before the embedding (M:733).
NAN_SENTINEL = -100.0
#: Label stored for test rows and padding.
MASKED_LABEL = -100
#: Constants of the tanh GELU (M:36-38).
GELU_COEFFICIENT = 0.044715
GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
#: The hardcoded RoPE base of the row stage (M:254, 504).
ROW_ROPE_BASE = 100000.0
#: Suffixes of the checkpoint entries that are buffers rather than parameters.
BUFFER_SUFFIXES = ("fourier_frequencies", "fourier_frequencies_cat", "rope.freqs")

_CONFIG_KEYS = (
    "embed_dim", "col_num_blocks", "col_nhead", "col_num_inds", "row_num_blocks",
    "row_nhead", "row_num_cls", "icl_num_blocks", "icl_nhead", "ff_factor",
    "num_freq", "feature_group_size", "max_classes", "decoder_hidden",
    "is_classifier", "row_rope_base",
)


# ---------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------


def _task_flag(task: str) -> bool:
    """Map a task name to ``is_classifier``; reject anything else."""
    if task not in ("classification", "regression"):
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")
    return task == "classification"


def tiny_config(task: str = "classification") -> Config:
    """Return the tiny test configuration (the ``tiny`` variant of the Keras model).

    :param task: ``"classification"`` or ``"regression"``.
    :returns: a dict with the keys of the official ``config.json`` that matter
        for the forward pass.
    """
    return dict(
        embed_dim=8, col_num_blocks=2, col_nhead=2, col_num_inds=4,
        row_num_blocks=2, row_nhead=2, row_num_cls=2,
        icl_num_blocks=2, icl_nhead=2, ff_factor=4, num_freq=4,
        feature_group_size=3, max_classes=10, decoder_hidden=None,
        is_classifier=_task_flag(task), row_rope_base=ROW_ROPE_BASE,
    )


def v1_0_0_config(task: str = "classification") -> Config:
    """Return the ``tabfm-1.0.0`` configuration (full width, 1.64 B parameters).

    :param task: ``"classification"`` or ``"regression"``.
    :returns: a dict with the same keys as :func:`tiny_config`.
    """
    return dict(
        embed_dim=256, col_num_blocks=3, col_nhead=4, col_num_inds=256,
        row_num_blocks=3, row_nhead=8, row_num_cls=8,
        icl_num_blocks=24, icl_nhead=8, ff_factor=4, num_freq=32,
        feature_group_size=3, max_classes=10, decoder_hidden=None,
        is_classifier=_task_flag(task), row_rope_base=ROW_ROPE_BASE,
    )


def _dims(config: Mapping[str, object]) -> Dict[str, int]:
    """Derive the widths the architecture computes from a configuration (M:703-716)."""
    missing = [k for k in _CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"config is missing keys: {missing}")
    embed = int(config["embed_dim"])
    icl_dim = embed * int(config["row_num_cls"])
    return dict(
        embed=embed,
        ff=embed * int(config["ff_factor"]),
        icl_dim=icl_dim,
        icl_ff=icl_dim * int(config["ff_factor"]),
        decoder_hidden=int(config["decoder_hidden"] or icl_dim * 2),
    )


# ---------------------------------------------------------------------
# Elementwise and normalisation primitives
# ---------------------------------------------------------------------


def _cast(array: object, dtype: DType) -> np.ndarray:
    """Return ``array`` as an ndarray of ``dtype`` without copying when possible."""
    return np.asarray(array).astype(dtype, copy=False)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    """Root-mean-square norm over the last axis, weight applied inside (M:61-64).

    ``y = x * rsqrt(mean(x**2) + eps) * weight``: no mean subtraction, no bias,
    the weight multiplies directly (it is not ``1 + weight``).

    :param x: input ``[..., D]``.
    :param weight: scale ``[D]``.
    :param eps: stabiliser added to the mean square.
    :returns: array of the dtype of ``x``.
    """
    mean_square = np.mean(np.square(x), axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(mean_square + eps))) * weight


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    """Tanh-approximated GELU, ``0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))``."""
    inner = GELU_SQRT_2_OVER_PI * (x + GELU_COEFFICIENT * x * x * x)
    return 0.5 * x * (1.0 + np.tanh(inner))


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU, ``x * sigmoid(x)`` (overflow of ``exp`` for very negative ``x`` is benign)."""
    with np.errstate(over="ignore"):
        return x / (1.0 + np.exp(-x))


def softplus(x: np.ndarray) -> np.ndarray:
    """``log(1 + exp(x))`` with torch's threshold: the identity above 20."""
    safe = np.minimum(x, SOFTPLUS_THRESHOLD)
    return np.where(x > SOFTPLUS_THRESHOLD, x, np.log1p(np.exp(safe)))


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """``nn.Linear``: ``x @ weight.T + bias`` with ``weight`` of shape ``[out, in]``."""
    return x @ weight.T + bias


def swiglu(
    x: np.ndarray,
    gate_weight: np.ndarray, gate_bias: np.ndarray,
    up_weight: np.ndarray, up_bias: np.ndarray,
    down_weight: np.ndarray, down_bias: np.ndarray,
) -> np.ndarray:
    """Gated feed-forward: ``down(silu(gate(x)) * up(x))``, every Linear biased (M:180-186).

    ``gate`` is upstream ``linear1_gate`` (the activated operand), ``up`` is
    ``linear1`` and ``down`` is ``linear2``. The sandwich norms are NOT part of
    this function (they belong to :func:`mab`).

    :returns: array ``[..., D]`` (the width of ``down``'s output).
    """
    hidden = silu(linear(x, gate_weight, gate_bias)) * linear(x, up_weight, up_bias)
    return linear(hidden, down_weight, down_bias)


def _mlp(sd: StateDict, prefix: str, x: np.ndarray, dtype: DType) -> np.ndarray:
    """Two-Linear MLP ``layers.0 -> gelu(tanh) -> layers.1``; no activation after the last."""
    first = linear(x, _w(sd, f"{prefix}.layers.0.weight", dtype), _w(sd, f"{prefix}.layers.0.bias", dtype))
    return linear(
        gelu_tanh(first),
        _w(sd, f"{prefix}.layers.1.weight", dtype),
        _w(sd, f"{prefix}.layers.1.bias", dtype),
    )


def _w(sd: StateDict, key: str, dtype: DType) -> np.ndarray:
    """Fetch ``sd[key]`` cast to ``dtype``, with a readable error for a missing key."""
    if key not in sd:
        raise KeyError(f"state_dict has no entry {key!r}")
    return _cast(sd[key], dtype)


# ---------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------


def rope_rotate(x: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Interleaved rotary embedding over axis 1 of ``x [N, L, heads, hd]`` (M:89-96).

    The position of element ``l`` is ``l`` (counted from 0 along the sequence
    axis). Channel pairs are ``(2i, 2i+1)`` and share the angle
    ``l * freqs[i]``: ``out[2i] = x[2i] cos - x[2i+1] sin`` and
    ``out[2i+1] = x[2i+1] cos + x[2i] sin``. Every head channel rotates, so
    ``freqs`` has exactly ``hd / 2`` entries. The angles are computed in the
    dtype of ``x``.

    :param x: ``[N, L, heads, hd]``.
    :param freqs: ``[hd / 2]`` frequencies (a checkpoint buffer, never recomputed).
    :returns: rotated array of the shape and dtype of ``x``.
    """
    positions = np.arange(x.shape[1]).astype(x.dtype)
    angles = np.outer(positions, freqs.astype(x.dtype))
    cos = np.repeat(np.cos(angles), 2, axis=-1)[None, :, None, :]
    sin = np.repeat(np.sin(angles), 2, axis=-1)[None, :, None, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated_partner = np.stack((-odd, even), axis=-1).reshape(x.shape)
    return x * cos + rotated_partner * sin


def masked_softmax(logits: np.ndarray, keep: Optional[np.ndarray]) -> np.ndarray:
    """Softmax over the last axis with masked entries set to ``-inf``.

    :param logits: ``[..., Tk]``.
    :param keep: boolean, broadcastable to ``logits``; ``None`` keeps everything.
    :returns: probabilities; a row with no kept entry is NaN.
    """
    if keep is not None:
        logits = np.where(keep, logits, np.asarray(-np.inf, dtype=logits.dtype))
    row_max = logits.max(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = np.exp(logits - row_max)
        return weights / weights.sum(axis=-1, keepdims=True)


def prepare_query_key(
    q: np.ndarray, k: np.ndarray, rope_freqs: Optional[np.ndarray],
    query_ln: np.ndarray, key_ln: np.ndarray, per_dim_scale: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Order of operations on projected heads before the logits (M:138-149).

    RoPE on q and k (when ``rope_freqs`` is given), THEN ``query_ln``/``key_ln``
    (RMSNorm over ``hd``, with their learned weights), THEN q (only) is multiplied
    by ``1.442695041 / sqrt(hd) * softplus(per_dim_scale)``. RoPE and the norm do not
    commute because the norm weight is applied after the rotation.

    :param q: ``[N, Tq, heads, hd]``.
    :param k: ``[N, Tk, heads, hd]``.
    :returns: ``(q, k)`` ready for the plain dot product ``q . k``.
    """
    if rope_freqs is not None:
        q = rope_rotate(q, rope_freqs)
        k = rope_rotate(k, rope_freqs)
    q = rms_norm(q, query_ln)
    k = rms_norm(k, key_ln)
    q = q * (QUERY_SCALE_CONSTANT / math.sqrt(q.shape[-1]) * softplus(per_dim_scale))
    return q, k


def _attention(
    sd: StateDict, prefix: str, query: np.ndarray, key: np.ndarray, value: np.ndarray,
    keep: Optional[np.ndarray], rope_freqs: Optional[np.ndarray], nhead: int, dtype: DType,
) -> np.ndarray:
    """Multi-head attention of M:99-159 on already pre-normed ``query``/``key``/``value``.

    Order: project -> split heads -> :func:`prepare_query_key` -> logits ``q . k``
    (SDPA scale 1.0) -> masked softmax -> weighted values -> merge heads -> ``out_proj``.
    """
    batch, q_len, dim = query.shape
    head_dim = dim // nhead
    q = linear(query, _w(sd, f"{prefix}.q_proj.weight", dtype), _w(sd, f"{prefix}.q_proj.bias", dtype))
    k = linear(key, _w(sd, f"{prefix}.k_proj.weight", dtype), _w(sd, f"{prefix}.k_proj.bias", dtype))
    v = linear(value, _w(sd, f"{prefix}.v_proj.weight", dtype), _w(sd, f"{prefix}.v_proj.bias", dtype))
    q = q.reshape(batch, q_len, nhead, head_dim)
    k = k.reshape(batch, key.shape[1], nhead, head_dim)
    v = v.reshape(batch, value.shape[1], nhead, head_dim)
    q, k = prepare_query_key(
        q, k, rope_freqs,
        _w(sd, f"{prefix}.query_ln.weight", dtype), _w(sd, f"{prefix}.key_ln.weight", dtype),
        _w(sd, f"{prefix}.per_dim_scale", dtype),
    )
    logits = np.einsum("bqnd,bknd->bnqk", q, k)
    weights = masked_softmax(logits, keep)
    merged = np.einsum("bnqk,bknd->bqnd", weights, v).reshape(batch, q_len, dim)
    return linear(merged, _w(sd, f"{prefix}.out_proj.weight", dtype), _w(sd, f"{prefix}.out_proj.bias", dtype))


def mab(
    sd: StateDict, prefix: str, q: np.ndarray, k: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None, keep: Optional[np.ndarray] = None,
    rope_freqs: Optional[np.ndarray] = None, *, nhead: int, dtype: DType = np.float64,
) -> np.ndarray:
    """Multihead attention block with sandwich norms, self or cross (M:201-224).

    ``pre_attn_ln`` (ONE weight) is applied separately to ``q``, ``k`` and ``v``;
    ``k`` and ``v`` default to ``q`` (self-attention). The residual base is the raw
    query. Then ``x = q + post_attn_ln(attn)`` and
    ``x = x + post_ff_ln(linear2(silu(linear1_gate(n)) * linear1(n)))`` with
    ``n = pre_ff_ln(x)``.

    :param sd: state dict holding ``{prefix}.attn.*``, ``{prefix}.pre_attn_ln.weight`` etc.
    :param prefix: block name, for example ``"icl_predictor.tf_icl.blocks.0"``.
    :param q: query input ``[N, Tq, D]``.
    :param k: key input ``[N, Tk, D]`` or ``None``.
    :param v: value input ``[N, Tk, D]`` or ``None``.
    :param keep: key keep-mask broadcastable to ``[N, 1, 1, Tk]`` or ``None``.
    :param rope_freqs: ``[hd / 2]`` RoPE frequencies, or ``None`` for no rotation.
    :param nhead: number of heads (``D % nhead == 0``).
    :param dtype: compute dtype.
    :returns: ``[N, Tq, D]``.
    """
    q = _cast(q, dtype)
    k = q if k is None else _cast(k, dtype)
    v = q if v is None else _cast(v, dtype)
    freqs = None if rope_freqs is None else _cast(rope_freqs, dtype)
    attn_out = _attention(
        sd, f"{prefix}.attn",
        rms_norm(q, _w(sd, f"{prefix}.pre_attn_ln.weight", dtype)),
        rms_norm(k, _w(sd, f"{prefix}.pre_attn_ln.weight", dtype)),
        rms_norm(v, _w(sd, f"{prefix}.pre_attn_ln.weight", dtype)),
        keep, freqs, nhead, dtype,
    )
    x = q + rms_norm(attn_out, _w(sd, f"{prefix}.post_attn_ln.weight", dtype))
    normed = rms_norm(x, _w(sd, f"{prefix}.pre_ff_ln.weight", dtype))
    ff_out = swiglu(
        normed,
        _w(sd, f"{prefix}.linear1_gate.weight", dtype), _w(sd, f"{prefix}.linear1_gate.bias", dtype),
        _w(sd, f"{prefix}.linear1.weight", dtype), _w(sd, f"{prefix}.linear1.bias", dtype),
        _w(sd, f"{prefix}.linear2.weight", dtype), _w(sd, f"{prefix}.linear2.bias", dtype),
    )
    return x + rms_norm(ff_out, _w(sd, f"{prefix}.post_ff_ln.weight", dtype))


def induced_block(
    sd: StateDict, prefix: str, src: np.ndarray, keep: Optional[np.ndarray] = None,
    *, nhead: int, dtype: DType = np.float64,
) -> np.ndarray:
    """Induced set attention block (M:228-249).

    ``hidden = mab1(ind, src, src, keep)`` (the mask limits ``src`` as keys) and
    ``out = mab2(src, hidden, hidden)`` with no mask. ``ind`` is
    ``{prefix}.ind_vectors`` ``[num_inds, D]`` broadcast over the leading axis.

    :param src: ``[N, T, D]``.
    :param keep: key keep-mask over ``src`` rows, broadcastable to ``[N, 1, 1, T]``.
    :returns: ``[N, T, D]``.
    """
    src = _cast(src, dtype)
    inducing = _w(sd, f"{prefix}.ind_vectors", dtype)
    ind = np.broadcast_to(inducing[None], (src.shape[0],) + inducing.shape)
    hidden = mab(sd, f"{prefix}.mab1", ind, src, src, keep, None, nhead=nhead, dtype=dtype)
    return mab(sd, f"{prefix}.mab2", src, hidden, hidden, None, None, nhead=nhead, dtype=dtype)


# ---------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------


def column_stage(
    sd: StateDict, prefix: str, x: np.ndarray, train_size: np.ndarray,
    *, num_blocks: int, nhead: int, dtype: DType = np.float64,
) -> np.ndarray:
    """Column stage: per-column set transformer over the rows (M:431-499).

    Folds ``[B, T, C, E]`` to ``[B*C, T, E]`` (index ``b*C + c``), runs
    ``num_blocks`` induced blocks keyed on the rows ``t < train_size[b]``, then
    ``ln_w(out_w(h))`` (no residual) and unfolds.

    :param x: ``[B, T, C, E]``.
    :param train_size: ``[B]`` number of leading train rows.
    :returns: ``[B, T, C, E]``.
    """
    x = _cast(x, dtype)
    batch, rows, cols, embed = x.shape
    src = x.transpose(0, 2, 1, 3).reshape(batch * cols, rows, embed)
    per_fold_train = np.repeat(np.asarray(train_size), cols)
    keep = (np.arange(rows)[None, :] < per_fold_train[:, None])[:, None, None, :]
    for block in range(num_blocks):
        src = induced_block(sd, f"{prefix}.tf_col.blocks.{block}", src, keep, nhead=nhead, dtype=dtype)
    out = linear(src, _w(sd, f"{prefix}.out_w.weight", dtype), _w(sd, f"{prefix}.out_w.bias", dtype))
    out = rms_norm(out, _w(sd, f"{prefix}.ln_w.weight", dtype))
    return out.reshape(batch, cols, rows, embed).transpose(0, 2, 1, 3)


def row_stage(
    sd: StateDict, prefix: str, x: np.ndarray, d: np.ndarray, *, num_blocks: int,
    nhead: int, num_cls: int, output_full: bool, dtype: DType = np.float64,
) -> np.ndarray:
    """Row stage: per-row encoder over the columns with RoPE (M:502-535).

    Folds ``[B, T, C, E]`` to ``[B*T, C, E]`` (index ``b*T + t``). Keys are the
    columns ``c < d[b] + num_cls`` (the CLS columns and the first ``d`` features).
    Column ``c`` has RoPE position ``c``. The encoder is followed by ``out_ln``.

    :param x: ``[B, T, C, E]`` with the ``num_cls`` CLS columns first.
    :param d: ``[B]`` active feature counts.
    :param output_full: ``True`` returns ``[B, T, C, E]``; ``False`` keeps the
        first ``num_cls`` columns (norm applied to that slice) and flattens them
        CLS-major to ``[B, T, num_cls * E]``.
    :returns: the array described above.
    """
    x = _cast(x, dtype)
    batch, rows, cols, embed = x.shape
    src = x.reshape(batch * rows, cols, embed)
    valid = np.arange(cols)[None, :] < (np.asarray(d, dtype=np.int64) + num_cls)[:, None]
    keep = np.repeat(valid, rows, axis=0)[:, None, None, :]
    freqs = _w(sd, f"{prefix}.tf_row.rope.freqs", dtype)
    for block in range(num_blocks):
        src = mab(sd, f"{prefix}.tf_row.blocks.{block}", src, None, None, keep, freqs, nhead=nhead, dtype=dtype)
    out_ln = _w(sd, f"{prefix}.out_ln.weight", dtype)
    if output_full:
        return rms_norm(src, out_ln).reshape(batch, rows, cols, embed)
    return rms_norm(src[:, :num_cls, :], out_ln).reshape(batch, rows, -1)


def grouping_indices(width: int, d: np.ndarray, group_size: int) -> np.ndarray:
    """Per-batch feature grouping indices ``[B, G, H]`` (M:380-385).

    ``indices[b, i, h] = (h + 2**i - 1) % max(d[b], 1)``: slot ``i`` of column
    ``h`` reads feature ``indices[b, i, h]``; the wrap is over the ACTIVE count
    ``d`` (clamped to at least 1), not over the padded width.

    :param width: padded feature width ``H``.
    :param d: ``[B]`` active feature counts.
    :param group_size: number of slots ``G``.
    :returns: int64 array ``[B, G, H]``.
    """
    safe_d = np.maximum(np.asarray(d, dtype=np.int64), 1)
    offsets = np.asarray([2 ** i - 1 for i in range(group_size)], dtype=np.int64)
    return (np.arange(width)[None, None, :] + offsets[None, :, None]) % safe_d[:, None, None]


def group_features(x: np.ndarray, d: np.ndarray, group_size: int) -> np.ndarray:
    """Gather the grouped features: ``[B, T, H] -> [B, T, H, G]``.

    ``out[b, t, h, i] = x[b, t, grouping_indices(...)[b, i, h]]``.
    """
    indices = grouping_indices(x.shape[-1], d, group_size)  # [B, G, H]
    batch_ix = np.arange(x.shape[0])[:, None, None, None]
    row_ix = np.arange(x.shape[1])[None, :, None, None]
    return x[batch_ix, row_ix, indices.transpose(0, 2, 1)[:, None, :, :]]


def _fourier_features(grouped: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """``[sin(g * f), cos(g * f)]`` concatenated on the last axis: ``[B,T,H,G,2F]`` (M:397)."""
    angles = grouped[..., None] * bank
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=-1)


def cell_embedder(
    sd: StateDict, prefix: str, x: np.ndarray, y: np.ndarray, train_size: np.ndarray,
    cat_mask: Optional[np.ndarray], d: np.ndarray, *, feature_group_size: int,
    is_classifier: bool, dtype: DType = np.float64,
) -> np.ndarray:
    """Cell embedder (M:354-428): ``[B, T, H]`` cells to ``[B, T, H, E]``.

    Each cell reads ``G`` grouped features, expands each with two Fourier banks
    (numeric and categorical, ``sin`` then ``cos``), applies the biased Linear
    PER SLOT and sums the slots, so the effective bias is ``G`` times the Linear
    bias. The categorical branch is chosen per slot by the grouped ``cat_mask``.
    The label embedding is added to the train rows only (``t < train_size``) and
    to every cell of the row; columns ``>= d`` are then zeroed.

    :param x: cells ``[B, T, H]`` (NaN already replaced by the caller).
    :param y: labels ``[B, T]``; classification ids are truncated and clamped
        into ``[0, max_classes - 1]``.
    :param cat_mask: ``[B, H]`` bool, or ``None`` for numeric only.
    :returns: ``[B, T, H, E]``.
    """
    x = _cast(x, dtype)
    grouped = group_features(x, d, feature_group_size)
    bank = _w(sd, f"{prefix}.fourier_frequencies", dtype)
    numeric = linear(
        _fourier_features(grouped, bank),
        _w(sd, f"{prefix}.in_linear.weight", dtype), _w(sd, f"{prefix}.in_linear.bias", dtype),
    )
    if cat_mask is None:
        cell = numeric.sum(axis=-2)
    else:
        bank_cat = _w(sd, f"{prefix}.fourier_frequencies_cat", dtype)
        categorical = linear(
            _fourier_features(grouped, bank_cat),
            _w(sd, f"{prefix}.in_linear_cat.weight", dtype), _w(sd, f"{prefix}.in_linear_cat.bias", dtype),
        )
        grouped_cat = group_features(np.asarray(cat_mask, dtype=dtype)[:, None, :], d, feature_group_size)
        cell = np.where(grouped_cat.astype(bool)[..., None], categorical, numeric).sum(axis=-2)
    if is_classifier:
        table = _w(sd, f"{prefix}.y_embedder_lookup.weight", dtype)
        ids = np.clip(np.trunc(y).astype(np.int64), 0, table.shape[0] - 1)
        y_emb = table[ids]
    else:
        y_emb = _mlp(sd, f"{prefix}.y_embedder_lookup", _cast(y, dtype)[..., None], dtype)
    rows, cols = x.shape[1], x.shape[2]
    is_train = (np.arange(rows)[None, :] < np.asarray(train_size)[:, None])[:, :, None, None]
    out = np.where(is_train, cell + y_emb[:, :, None, :], cell)
    active = (np.arange(cols)[None, :] < np.asarray(d)[:, None])[:, None, :, None]
    return np.where(active, out, np.zeros_like(out))


def icl(
    sd: StateDict, prefix: str, reps: np.ndarray, y: np.ndarray, train_size: np.ndarray,
    *, num_blocks: int, nhead: int, max_classes: int, is_classifier: bool,
    include_top: bool = True, dtype: DType = np.float64,
) -> np.ndarray:
    """In-context learning stage (M:631-679).

    ``r = reps + y_encoder(y) * train_mask``; ``num_blocks`` self-attention blocks
    (no RoPE) whose keys are the train rows only, for train AND test queries;
    ``ln``; then the decoder MLP when ``include_top``.

    :param reps: ``[B, T, icl_dim]`` row representations.
    :param y: labels ``[B, T]``; classification ids outside ``[0, max_classes)``
        give an all-zero one-hot (so only the projection bias remains, then masked).
    :param include_top: ``False`` returns the normed representation ``[B, T, icl_dim]``.
    :returns: logits ``[B, T, max_classes]`` (classification) or ``[B, T, 1]``.
    """
    reps = _cast(reps, dtype)
    rows = reps.shape[1]
    is_train = np.arange(rows)[None, :] < np.asarray(train_size)[:, None]
    if is_classifier:
        y_long = np.trunc(y).astype(np.int64)
        in_range = (y_long >= 0) & (y_long < max_classes)
        mapped = np.where(in_range, y_long, max_classes)
        one_hot = np.eye(max_classes + 1, dtype=dtype)[mapped][..., :max_classes]
        y_enc = linear(
            one_hot,
            _w(sd, f"{prefix}.y_encoder.projection.weight", dtype),
            _w(sd, f"{prefix}.y_encoder.projection.bias", dtype),
        )
    else:
        y_enc = _mlp(sd, f"{prefix}.y_encoder", _cast(y, dtype)[..., None], dtype)
    hidden = reps + y_enc * is_train[..., None]
    keep = is_train[:, None, None, :]
    for block in range(num_blocks):
        hidden = mab(sd, f"{prefix}.tf_icl.blocks.{block}", hidden, None, None, keep, None, nhead=nhead, dtype=dtype)
    normed = rms_norm(hidden, _w(sd, f"{prefix}.ln.weight", dtype))
    if not include_top:
        return normed
    return _mlp(sd, f"{prefix}.decoder", normed, dtype)


def forward(
    sd: StateDict, config: Mapping[str, object], inputs: Mapping[str, np.ndarray],
    dtype: DType = np.float64, include_top: bool = True,
) -> np.ndarray:
    """Full TabFM forward pass (M:728-742).

    :param sd: PyTorch-named state dict (see :func:`random_state_dict`).
    :param config: configuration dict (see :func:`tiny_config`).
    :param inputs: dict with ``x [B,T,H]`` float (NaN allowed), ``y [B,T]`` float,
        ``train_size [B]`` int, ``cat_mask [B,H]`` bool and ``d [B]`` int
        (see :func:`make_inputs`).
    :param dtype: compute dtype of the whole pass.
    :param include_top: ``False`` returns the normed ICL representation.
    :returns: logits ``[B, T, max_classes]`` / ``[B, T, 1]``, or ``[B, T, icl_dim]``.
    """
    train_size = np.asarray(inputs["train_size"])
    d = np.asarray(inputs["d"])
    is_classifier = bool(config["is_classifier"])
    # NaN becomes the -100 sentinel; +/-inf become the dtype's finite extremes (M:733).
    x = np.nan_to_num(_cast(inputs["x"], dtype), nan=NAN_SENTINEL)
    emb = cell_embedder(
        sd, "cell_embedder", x, inputs["y"], train_size, inputs["cat_mask"], d,
        feature_group_size=int(config["feature_group_size"]), is_classifier=is_classifier, dtype=dtype,
    )
    emb = column_stage(
        sd, "col_embedder", emb, train_size,
        num_blocks=int(config["col_num_blocks"]), nhead=int(config["col_nhead"]), dtype=dtype,
    )
    batch, rows = emb.shape[0], emb.shape[1]
    num_cls = int(config["row_num_cls"])
    cls = _w(sd, "cls_tokens", dtype)
    cls = np.broadcast_to(cls[None, None], (batch, rows) + cls.shape)
    emb = np.concatenate([cls, emb], axis=2)
    row_kwargs = dict(
        num_blocks=int(config["row_num_blocks"]), nhead=int(config["row_nhead"]),
        num_cls=num_cls, dtype=dtype,
    )
    emb = row_stage(sd, "row_interactor", emb, d, output_full=True, **row_kwargs)
    emb = column_stage(
        sd, "col_embedder_2", emb, train_size,
        num_blocks=int(config["col_num_blocks"]), nhead=int(config["col_nhead"]), dtype=dtype,
    )
    reps = row_stage(sd, "row_interactor_2", emb, d, output_full=False, **row_kwargs)
    return icl(
        sd, "icl_predictor", reps, np.asarray(inputs["y"]), train_size,
        num_blocks=int(config["icl_num_blocks"]), nhead=int(config["icl_nhead"]),
        max_classes=int(config["max_classes"]), is_classifier=is_classifier,
        include_top=include_top, dtype=dtype,
    )


# ---------------------------------------------------------------------
# Parameter names and shapes
# ---------------------------------------------------------------------


def _linear_shapes(prefix: str, out_dim: int, in_dim: int) -> Shapes:
    return {f"{prefix}.weight": (out_dim, in_dim), f"{prefix}.bias": (out_dim,)}


def _mlp_shapes(prefix: str, in_dim: int, hidden: int, out_dim: int) -> Shapes:
    shapes = _linear_shapes(f"{prefix}.layers.0", hidden, in_dim)
    shapes.update(_linear_shapes(f"{prefix}.layers.1", out_dim, hidden))
    return shapes


def mab_param_shapes(prefix: str, dim: int, nhead: int, ff_dim: int) -> Shapes:
    """PyTorch names and shapes of one attention block (21 tensors).

    :param prefix: block name, as in :func:`mab`.
    :param dim: model width ``D``.
    :param nhead: number of heads (the per-head width is ``D // nhead``).
    :param ff_dim: feed-forward width.
    :returns: ordered dict name -> shape.
    """
    head_dim = dim // nhead
    shapes: Shapes = {}
    for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
        shapes.update(_linear_shapes(f"{prefix}.attn.{proj}", dim, dim))
    shapes[f"{prefix}.attn.query_ln.weight"] = (head_dim,)
    shapes[f"{prefix}.attn.key_ln.weight"] = (head_dim,)
    shapes[f"{prefix}.attn.per_dim_scale"] = (head_dim,)
    for norm in ("pre_attn_ln", "post_attn_ln", "pre_ff_ln", "post_ff_ln"):
        shapes[f"{prefix}.{norm}.weight"] = (dim,)
    shapes.update(_linear_shapes(f"{prefix}.linear1", ff_dim, dim))
    shapes.update(_linear_shapes(f"{prefix}.linear1_gate", ff_dim, dim))
    shapes.update(_linear_shapes(f"{prefix}.linear2", dim, ff_dim))
    return shapes


def param_shapes(config: Mapping[str, object]) -> Shapes:
    """PyTorch ``state_dict`` names and shapes of the whole model, in module order.

    Parameters and buffers are both included; use :func:`is_buffer` to tell them
    apart and :func:`count_params` for the totals. For the ``v1_0_0`` configuration
    this reproduces the official checkpoints: 913 tensors / 1,639,444,522 elements
    (classification) and 918 / 1,647,783,213 (regression).

    :param config: configuration dict (see :func:`tiny_config`).
    :returns: ordered dict name -> shape tuple.
    """
    dims = _dims(config)
    embed, ff, icl_dim = dims["embed"], dims["ff"], dims["icl_dim"]
    group, freqs = int(config["feature_group_size"]), int(config["num_freq"])
    classes = int(config["max_classes"])
    classifier = bool(config["is_classifier"])
    shapes: Shapes = {
        "cell_embedder.fourier_frequencies": (group, freqs),
        "cell_embedder.fourier_frequencies_cat": (group, freqs),
    }
    shapes.update(_linear_shapes("cell_embedder.in_linear", embed, 2 * freqs))
    shapes.update(_linear_shapes("cell_embedder.in_linear_cat", embed, 2 * freqs))
    if classifier:
        shapes["cell_embedder.y_embedder_lookup.weight"] = (classes, embed)
    else:
        shapes.update(_mlp_shapes("cell_embedder.y_embedder_lookup", 1, 6, embed))
    for stage in ("col_embedder", "col_embedder_2"):
        for block in range(int(config["col_num_blocks"])):
            name = f"{stage}.tf_col.blocks.{block}"
            shapes[f"{name}.ind_vectors"] = (int(config["col_num_inds"]), embed)
            for half in ("mab1", "mab2"):
                shapes.update(mab_param_shapes(f"{name}.{half}", embed, int(config["col_nhead"]), ff))
        shapes.update(_linear_shapes(f"{stage}.out_w", embed, embed))
        shapes[f"{stage}.ln_w.weight"] = (embed,)
    shapes["cls_tokens"] = (int(config["row_num_cls"]), embed)
    for stage in ("row_interactor", "row_interactor_2"):
        shapes[f"{stage}.tf_row.rope.freqs"] = (embed // int(config["row_nhead"]) // 2,)
        for block in range(int(config["row_num_blocks"])):
            shapes.update(mab_param_shapes(
                f"{stage}.tf_row.blocks.{block}", embed, int(config["row_nhead"]), ff))
        shapes[f"{stage}.out_ln.weight"] = (embed,)
    for block in range(int(config["icl_num_blocks"])):
        shapes.update(mab_param_shapes(
            f"icl_predictor.tf_icl.blocks.{block}", icl_dim, int(config["icl_nhead"]), dims["icl_ff"]))
    shapes["icl_predictor.ln.weight"] = (icl_dim,)
    hidden = dims["decoder_hidden"]
    if classifier:
        shapes.update(_linear_shapes("icl_predictor.y_encoder.projection", icl_dim, classes))
        shapes.update(_mlp_shapes("icl_predictor.decoder", icl_dim, hidden, classes))
    else:
        shapes.update(_mlp_shapes("icl_predictor.y_encoder", 1, hidden, icl_dim))
        shapes.update(_mlp_shapes("icl_predictor.decoder", icl_dim, hidden, 1))
    return shapes


def is_buffer(key: str) -> bool:
    """``True`` for the checkpoint entries that are buffers: Fourier banks and RoPE frequencies."""
    return key.endswith(BUFFER_SUFFIXES)


def _numel(shape: Tuple[int, ...]) -> int:
    return int(np.prod(shape, dtype=np.int64))


def count_params(shapes: Mapping[str, Tuple[int, ...]]) -> Tuple[int, int, int]:
    """Return ``(tensors, elements, buffer_elements)`` of a shapes dict.

    ``buffer_elements`` is counted WITHIN ``elements`` (it is the part of the total
    that belongs to :func:`is_buffer` keys).
    """
    elements = sum(_numel(shape) for shape in shapes.values())
    buffers = sum(_numel(shape) for key, shape in shapes.items() if is_buffer(key))
    return len(shapes), elements, buffers


# ---------------------------------------------------------------------
# Random state dicts and inputs
# ---------------------------------------------------------------------

_NORM_SUFFIXES = ("ln.weight", "ln_w.weight")


def _draw(key: str, shape: Tuple[int, ...], rng: np.random.Generator, config: Mapping[str, object]) -> np.ndarray:
    """Draw one tensor of ``random_state_dict`` according to what ``key`` is."""
    if key.endswith("rope.freqs"):
        # Close to the 1/base**(2i/hd) formula but not equal to it and still decreasing,
        # so a mutant that recomputes the frequencies changes the output visibly.
        half = shape[0]
        formula = 1.0 / (float(config["row_rope_base"]) ** (np.arange(half) * 2.0 / (2 * half)))
        return formula * (1.0 + 0.05 * rng.uniform(size=shape))
    if key.endswith(("fourier_frequencies", "fourier_frequencies_cat")):
        return rng.standard_normal(shape)
    if key.endswith("per_dim_scale"):
        return rng.normal(0.0, 0.5, shape)
    if key.endswith(".bias"):
        return rng.normal(0.0, 0.2, shape)
    if key.endswith(_NORM_SUFFIXES):
        return 1.0 + 0.1 * rng.standard_normal(shape)
    if key.endswith(("ind_vectors", "cls_tokens", "y_embedder_lookup.weight")):
        return rng.standard_normal(shape)
    if len(shape) == 2:  # nn.Linear weight [out, in]
        return rng.standard_normal(shape) / math.sqrt(shape[1])
    raise ValueError(f"no initialisation rule for {key!r} {shape}")


def random_state_dict(config: Mapping[str, object], rng: np.random.Generator) -> StateDict:
    """Draw a float64 PyTorch-named state dict with exactly the keys of :func:`param_shapes`.

    Every Linear bias is non-zero, ``per_dim_scale`` is non-zero (the checkpoint
    value is a trained one, not the zero init), norm weights are ``1 + noise``,
    Fourier banks are ``N(0, 1)``, and the RoPE frequencies are the
    ``1/base**(2i/hd)`` formula times ``1 + 0.05 * U(0, 1)`` so they stay a
    decreasing, plausible set that differs from the formula.

    :param config: configuration dict.
    :param rng: NumPy generator (consumed in ``param_shapes`` order, so the same
        seed gives the same weights).
    :returns: dict name -> float64 array.
    """
    return {key: _draw(key, shape, rng, config) for key, shape in param_shapes(config).items()}


def make_inputs(
    config: Mapping[str, object], rng: np.random.Generator, *, batch: int = 3,
    rows: int = 11, width: int = 7, train_size: Optional[np.ndarray] = None,
    d: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Draw model inputs that exercise every masking path.

    Defaults for ``batch=3, rows=11, width=7``: ``train_size = [9, 6, 3]`` and
    ``d = [7, 4, 2]`` (different per element, ``d < H`` for two elements, so
    padded columns ``>= d`` exist). Cells are standard normal with NaNs in train and
    test rows, categorical columns hold small integer codes, the padded columns hold
    large garbage, ``cat_mask`` mixes categorical and numeric columns in the active
    range, ``y`` is ``-100`` for test rows (and any padding), classification ids lie
    in ``[0, max_classes)`` and regression targets of train rows are standard normal.

    :param config: configuration dict (only ``is_classifier`` and ``max_classes`` are read).
    :param rng: NumPy generator.
    :param batch: ``B`` (``>= 2``).
    :param rows: ``T``.
    :param width: ``H``.
    :param train_size: optional ``[B]`` override (each in ``[1, T]``).
    :param d: optional ``[B]`` override (each in ``[0, H]``).
    :returns: dict ``x [B,T,H] float64``, ``y [B,T] float64``, ``train_size [B] int64``,
        ``cat_mask [B,H] bool``, ``d [B] int64``.
    """
    if batch < 2:
        raise ValueError("make_inputs needs batch >= 2 so train_size and d can differ")
    if train_size is None:
        train_size = np.round(np.linspace(rows - 2, max(2, rows // 3), batch))
    if d is None:
        d = np.round(np.linspace(width, max(1, width // 3), batch))
    train_size = np.asarray(train_size, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    x = rng.standard_normal((batch, rows, width))
    cat_mask = rng.uniform(size=(batch, width)) < 0.4
    for b in range(batch):
        if d[b] >= 2:  # a mixed active range: column 0 categorical, column 1 numeric
            cat_mask[b, 0], cat_mask[b, 1] = True, False
    codes = rng.integers(0, 5, size=x.shape).astype(np.float64)
    x = np.where(cat_mask[:, None, :], codes, x)
    for b in range(batch):
        for _ in range(3):  # NaN cells in the active range, any row
            x[b, rng.integers(rows), rng.integers(max(int(d[b]), 1))] = np.nan
        x[b, :, int(d[b]):] = 7.0 * rng.standard_normal((rows, width - int(d[b])))  # padded garbage
    if bool(config["is_classifier"]):
        labels = rng.integers(0, int(config["max_classes"]), size=(batch, rows)).astype(np.float64)
    else:
        labels = rng.standard_normal((batch, rows))
    is_train = np.arange(rows)[None, :] < train_size[:, None]
    y = np.where(is_train, labels, float(MASKED_LABEL))
    return dict(x=x, y=y, train_size=train_size, cat_mask=cat_mask, d=d)
