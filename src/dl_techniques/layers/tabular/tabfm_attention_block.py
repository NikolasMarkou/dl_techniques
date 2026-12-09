"""``TabFMAttentionBlock`` -- the sandwich-norm attention block of TabFM.

One transformer block of Google Research's TabFM tabular foundation model
(``google-research/tabfm``, ``tabfm/src/pytorch/model.py``,
``MultiheadAttentionBlock``). This layer mirrors that block exactly, so that the
parameters of one official block map 1:1 onto the variables of one instance
(the map lives in ``dl_techniques.models.tabular.tabfm.official_weights``).
The same block serves three stages of the model: the two attention blocks of
every induced set block of the column stage (cross-attention and
self-attention over the induced points), the row stage (self-attention over
columns with rotary positions) and the in-context-learning stage (self-attention
over rows with a train-row key mask). The induced-set construction itself is
that of the Set Transformer.

The math, in the order the upstream source runs it::

    q_n  = pre_attn_ln(x)                      # x: the query input, also the residual base
    kv_n = pre_attn_ln(kv)                     # the SAME norm weight; kv = x for self-attention
    q, k, v = q_proj(q_n), k_proj(kv_n), v_proj(kv_n)      # all with biases
    split heads                                 # [N, heads, L, head_dim]
    q, k = rope(q), rope(k)                     # only when ``rope_freqs`` is given
    q, k = query_ln(q), key_ln(k)               # RMSNorm over head_dim, learned weights
    q = q * 1.442695041 / sqrt(head_dim) * softplus(per_dim_scale)   # q ONLY, float32
    logits = q . k                              # no further scale
    p = softmax(masked logits); o = merge_heads(p . v)
    x = x + post_attn_ln(out_proj(o))
    x = x + post_ff_ln(linear2(silu(linear1_gate(n)) * linear1(n))),  n = pre_ff_ln(x)

Rotary positions are interleaved: channel pairs ``(2i, 2i+1)`` rotate by the
angle ``position * rope_freqs[i]``, the position being the index along the
sequence axis counted from 0. ``rope_freqs`` is passed in (a checkpoint buffer
the owning stage holds); it is never recomputed here. The angle math runs in
float32 (``statistics_dtype``), as do the softplus scale and the softmax; the
results are cast back to the compute dtype.

Weights (21 variables): ``per_dim_scale`` ``(head_dim,)`` (zeros at init, so the
initial scale is ``1.442695041 * ln 2 / sqrt(head_dim)``), the four ``Dense``
layers ``q_proj`` / ``k_proj`` / ``v_proj`` / ``out_proj`` (kernel + bias), the
six RMSNorm layers ``query_ln`` / ``key_ln`` (over ``head_dim``) and
``pre_attn_ln`` / ``post_attn_ln`` / ``pre_ff_ln`` / ``post_ff_ln`` (over
``dim``; one ``scale`` weight each, no bias), and ``ffn`` (the ``swiglu`` factory
layer with biases: ``gate_proj`` = upstream ``linear1_gate``, ``up_proj`` =
upstream ``linear1``, ``down_proj`` = upstream ``linear2``).

Interface contract (``call``):

* ``inputs``: ``[N, Lq, dim]``, the query input and the residual base.
* ``kv``: ``[N, Lk, dim]`` or ``None`` (self-attention, ``kv = inputs``).
* ``key_keep``: ``None`` or a boolean (or 0/1) tensor broadcastable to the
  logits ``[N, heads, Lq, Lk]`` whose key axis has extent ``Lk``, normally
  ``[N, 1, 1, Lk]``; ``True`` means "this key may be attended". A query that is
  given no kept key at all attends to every key (the repo's
  ``apply_attention_mask`` rescue, finite instead of NaN).
* ``rope_freqs``: ``None`` or a ``[head_dim / 2]`` tensor of frequencies.
* Returns ``[N, Lq, dim]``. A rank other than 3 raises ``ValueError`` at build.

Licence note: the TabFM source code is Apache-2.0, the pretrained weights are
published under a separate non-commercial licence. This module carries no
weights.

References:
    - Google Research, TabFM. https://github.com/google-research/tabfm
      (``tabfm/src/pytorch/model.py``).
    - Lee et al., 2019. Set Transformer: A Framework for Attention-based
      Permutation-Invariant Neural Networks. (https://arxiv.org/abs/1810.00825)
    - Su et al., 2021. RoFormer: Enhanced Transformer with Rotary Position
      Embedding. (https://arxiv.org/abs/2104.09864)
    - Zhang and Sennrich, 2019. Root Mean Square Layer Normalization.
      (https://arxiv.org/abs/1910.07467)
    - Shazeer, 2020. GLU Variants Improve Transformer.
      (https://arxiv.org/abs/2002.05202)
"""

import math
import keras
from typing import Any, Dict, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.initializers.clone import clone_initializer
from dl_techniques.layers.attention.common import (
    apply_attention_mask,
    merge_heads,
    split_heads,
    validate_head_divisibility,
)
from dl_techniques.layers.ffn.factory import create_ffn_layer
from dl_techniques.layers.norms.factory import create_normalization_layer
from dl_techniques.utils.dtype_policy import statistics_dtype
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

#: The truncated literal upstream multiplies the query scale by (``model.py``
#: line 148); it is NOT ``1 / ln 2`` at full precision and must stay this value.
QUERY_SCALE_CONSTANT = 1.442695041

# ---------------------------------------------------------------------


# DECISION plan-2026-12-09T083124-23afd826/D-015: a new class, not
# MultiHeadCrossAttention, TransformerLayer or RotaryPositionEmbedding. None of them
# has separate biased q/k/v, a learned per-dim softplus scale applied to q only, QK
# RMSNorm AFTER the rotation, a sandwich of four norms, or rotary angles read from a
# passed (checkpoint) frequency tensor; D-001 and D-011 hold the measurements. Do NOT
# fuse k and v into one projection or recompute the frequencies from a formula: the
# checkpoint holds bf16-rounded values the formula does not give.
@register_dl_technique("dl_techniques.layers.tabular.tabfm_attention_block")
class TabFMAttentionBlock(keras.layers.Layer):
    """
    TabFM multi-head attention block with sandwich RMSNorms, QK-norm and optional RoPE.

    Self- or cross-attention over rank-3 sequences followed by a SwiGLU
    feed-forward, both as pre-norm/post-norm residual branches. See the module
    docstring for the exact order of operations and the call contract.

    Architecture:

    .. code-block:: text

        x [N, Lq, D]  (query input, residual base)         kv [N, Lk, D]  (default: x)
          |                                                  |
          +-- pre_attn_ln -> q_proj                          +-- pre_attn_ln -> k_proj, v_proj
          |      split heads -> RoPE -> query_ln -> scale q          split heads -> RoPE -> key_ln
          |                    logits = q . k -> key mask -> softmax -> . v
          |                    merge heads -> out_proj -> post_attn_ln
          +--------------------------------------------------------------- (+) --> x
          |
          +-- pre_ff_ln -> swiglu ffn -> post_ff_ln --------------------- (+) --> out [N, Lq, D]

    :param dim: Model width ``D`` of the inputs, the output and every norm.
    :type dim: int
    :param num_heads: Number of attention heads; ``dim`` must be divisible by it.
    :type num_heads: int
    :param ff_dim: Hidden width of the SwiGLU feed-forward.
    :type ff_dim: int
    :param norm_epsilon: Epsilon of every RMSNorm (upstream: ``1e-6``).
    :type norm_epsilon: float
    :param kernel_initializer: Initializer of every kernel. Each ``Dense`` and each
        feed-forward kernel receives its own clone, so they draw independently.
    :type kernel_initializer: str or keras.initializers.Initializer
    :param bias_initializer: Initializer of every bias.
    :type bias_initializer: str or keras.initializers.Initializer
    :param kwargs: Additional ``keras.layers.Layer`` arguments.
    :type kwargs: Any

    :ivar head_dim: ``dim // num_heads``.
    :vartype head_dim: int
    :ivar per_dim_scale: Learned per-head-channel scale parameter ``(head_dim,)``,
        created in ``build``.
    :vartype per_dim_scale: keras.Variable
    :ivar pre_attn_ln: RMSNorm applied to the query input and to the key/value input.
    :ivar q_proj: Query ``Dense`` (biased).
    :ivar k_proj: Key ``Dense`` (biased).
    :ivar v_proj: Value ``Dense`` (biased).
    :ivar query_ln: RMSNorm over ``head_dim`` of the (rotated) queries.
    :ivar key_ln: RMSNorm over ``head_dim`` of the (rotated) keys.
    :ivar out_proj: Output ``Dense`` (biased).
    :ivar post_attn_ln: RMSNorm of the attention branch before the residual add.
    :ivar pre_ff_ln: RMSNorm in front of the feed-forward.
    :ivar ffn: ``swiglu`` feed-forward with biases (``gate_proj``, ``up_proj``, ``down_proj``).
    :ivar post_ff_ln: RMSNorm of the feed-forward branch before the residual add.

    :raises ValueError: At construction, if ``dim``, ``num_heads``, ``ff_dim`` or
        ``norm_epsilon`` is not positive or ``dim`` is not divisible by ``num_heads``.
        At build, if the input is not rank 3 or its last axis is not ``dim``. In
        ``call``, if ``rope_freqs`` is given and ``head_dim`` is odd or ``rope_freqs``
        does not have the static shape ``(head_dim // 2,)``.
    """

    def __init__(
            self,
            dim: int,
            num_heads: int,
            ff_dim: int,
            norm_epsilon: float = 1e-6,
            kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
            bias_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        if dim <= 0:
            raise ValueError(f"dim must be positive; got {dim!r}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive; got {num_heads!r}")
        if ff_dim <= 0:
            raise ValueError(f"ff_dim must be positive; got {ff_dim!r}")
        if norm_epsilon <= 0:
            raise ValueError(f"norm_epsilon must be positive; got {norm_epsilon!r}")
        validate_head_divisibility(dim, num_heads, dim_name="dim", num_heads_name="num_heads")

        self.dim = dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.norm_epsilon = norm_epsilon
        self.head_dim = dim // num_heads
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)

        # Sub-layers are created here with explicit names (the names are weight paths).
        # One initializer instance feeding several sites replays one draw, so each
        # site gets its own clone.
        self.pre_attn_ln = create_normalization_layer(
            'rms_norm', name='pre_attn_ln', epsilon=norm_epsilon)
        self.q_proj = self._dense(dim, 'q_proj')
        self.k_proj = self._dense(dim, 'k_proj')
        self.v_proj = self._dense(dim, 'v_proj')
        self.query_ln = create_normalization_layer(
            'rms_norm', name='query_ln', epsilon=norm_epsilon)
        self.key_ln = create_normalization_layer(
            'rms_norm', name='key_ln', epsilon=norm_epsilon)
        self.out_proj = self._dense(dim, 'out_proj')
        self.post_attn_ln = create_normalization_layer(
            'rms_norm', name='post_attn_ln', epsilon=norm_epsilon)
        self.pre_ff_ln = create_normalization_layer(
            'rms_norm', name='pre_ff_ln', epsilon=norm_epsilon)
        self.ffn = create_ffn_layer(
            'swiglu', name='ffn', output_dim=dim, hidden_dim=ff_dim, use_bias=True,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            bias_initializer=clone_initializer(self.bias_initializer))
        self.post_ff_ln = create_normalization_layer(
            'rms_norm', name='post_ff_ln', epsilon=norm_epsilon)

        self.per_dim_scale = None  # created in build()

    def _dense(self, units: int, name: str) -> keras.layers.Dense:
        """Create one biased ``Dense`` with its own clone of both initializers."""
        return keras.layers.Dense(
            units,
            use_bias=True,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            bias_initializer=clone_initializer(self.bias_initializer),
            name=name,
        )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create ``per_dim_scale`` and build every sub-layer.

        ``kv`` has the same feature width as the query input, so the query shape
        is all the weights depend on.

        :param input_shape: Shape of ``inputs``, ``(N, L, dim)``.
        :type input_shape: tuple of (int or None)
        :raises ValueError: If the input is not rank 3 or its last axis is not ``dim``.
        """
        if self.built:
            return
        input_shape = tuple(input_shape)
        if len(input_shape) != 3:
            raise ValueError(
                f"TabFMAttentionBlock expects rank-3 input (N, L, dim); got shape {input_shape}")
        if input_shape[-1] is not None and input_shape[-1] != self.dim:
            raise ValueError(
                f"the last axis of the input must be dim={self.dim}; got shape {input_shape}")

        token_shape = (input_shape[0], input_shape[1], self.dim)
        head_shape = (input_shape[0], self.num_heads, input_shape[1], self.head_dim)

        self.per_dim_scale = self.add_weight(
            name='per_dim_scale',
            shape=(self.head_dim,),
            initializer='zeros',
            trainable=True,
        )

        self.pre_attn_ln.build(token_shape)
        self.q_proj.build(token_shape)
        self.k_proj.build(token_shape)
        self.v_proj.build(token_shape)
        self.query_ln.build(head_shape)
        self.key_ln.build(head_shape)
        self.out_proj.build(token_shape)
        self.post_attn_ln.build(token_shape)
        self.pre_ff_ln.build(token_shape)
        self.ffn.build(token_shape)
        self.post_ff_ln.build(token_shape)

        super().build(input_shape)

    def _rotate(self, x: keras.KerasTensor, rope_freqs: keras.KerasTensor) -> keras.KerasTensor:
        """Interleaved rotary embedding of ``x [N, heads, L, head_dim]`` over axis 2.

        Channel pair ``(2i, 2i+1)`` of position ``l`` rotates by ``l * rope_freqs[i]``:
        ``out[2i] = x[2i] cos - x[2i+1] sin``, ``out[2i+1] = x[2i+1] cos + x[2i] sin``.
        The angles are computed in float32 and cast to ``x.dtype`` afterwards.
        """
        stat = statistics_dtype(x.dtype)
        length = keras.ops.shape(x)[2]
        positions = keras.ops.cast(keras.ops.arange(length), stat)
        angles = positions[:, None] * keras.ops.cast(rope_freqs, stat)[None, :]
        cos = keras.ops.cast(keras.ops.cos(angles), x.dtype)
        sin = keras.ops.cast(keras.ops.sin(angles), x.dtype)
        pairs = keras.ops.reshape(x, (-1, self.num_heads, length, self.head_dim // 2, 2))
        even = pairs[..., 0]
        odd = pairs[..., 1]
        rotated = keras.ops.stack((even * cos - odd * sin, odd * cos + even * sin), axis=-1)
        return keras.ops.reshape(rotated, (-1, self.num_heads, length, self.head_dim))

    def call(
            self,
            inputs: keras.KerasTensor,
            kv: Optional[keras.KerasTensor] = None,
            key_keep: Optional[keras.KerasTensor] = None,
            rope_freqs: Optional[keras.KerasTensor] = None,
            training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        """Run the block.

        :param inputs: Query input and residual base, ``(N, Lq, dim)``.
        :type inputs: keras.KerasTensor
        :param kv: Key/value input ``(N, Lk, dim)``; ``None`` means self-attention.
        :type kv: keras.KerasTensor or None
        :param key_keep: Boolean (or 0/1) keep-mask broadcastable to
            ``(N, heads, Lq, Lk)`` with key-axis extent ``Lk``, normally ``(N, 1, 1, Lk)``.
            ``None`` attends to every key.
        :type key_keep: keras.KerasTensor or None
        :param rope_freqs: ``(head_dim // 2,)`` rotary frequencies, or ``None`` for no rotation.
        :type rope_freqs: keras.KerasTensor or None
        :param training: Unused (the block has no dropout); accepted for the Keras call API.
        :type training: bool or None
        :raises ValueError: If ``rope_freqs`` is given and ``head_dim`` is odd or its static
            shape is not ``(head_dim // 2,)``.
        :return: ``(N, Lq, dim)``.
        :rtype: keras.KerasTensor
        """
        if rope_freqs is not None:
            if self.head_dim % 2 != 0:
                raise ValueError(
                    f"rotary embedding needs an even head_dim; got head_dim={self.head_dim}")
            freq_shape = tuple(rope_freqs.shape)
            if freq_shape != (self.head_dim // 2,):
                raise ValueError(
                    f"rope_freqs must have shape ({self.head_dim // 2},); got {freq_shape}")

        # The norm weight is shared; the query input, and the key/value input when it
        # is a different tensor, each go through it (a self-attention kv IS the query
        # input, so its normed value is the same tensor and is not recomputed).
        q_n = self.pre_attn_ln(inputs)
        kv_n = q_n if kv is None else self.pre_attn_ln(kv)

        q = split_heads(self.q_proj(q_n), self.num_heads, self.head_dim)
        k = split_heads(self.k_proj(kv_n), self.num_heads, self.head_dim)
        v = split_heads(self.v_proj(kv_n), self.num_heads, self.head_dim)

        # DECISION plan-2026-12-09T083124-23afd826/D-015: the order is RoPE, THEN the
        # QK RMSNorm, THEN the scale on q only (upstream model.py:138-149). RoPE and
        # the norm do not commute (the norm weight acts after the rotation). Do NOT
        # norm first, do NOT scale k, and do NOT divide the logits by sqrt(head_dim)
        # again: the attention scale is already inside ``scale`` below.
        if rope_freqs is not None:
            q = self._rotate(q, rope_freqs)
            k = self._rotate(k, rope_freqs)
        q = self.query_ln(q)
        k = self.key_ln(k)

        stat = statistics_dtype(q.dtype)
        scale = (QUERY_SCALE_CONSTANT / math.sqrt(self.head_dim)) * keras.ops.softplus(
            keras.ops.cast(self.per_dim_scale, stat))
        q = q * keras.ops.cast(scale, q.dtype)

        logits = keras.ops.matmul(q, keras.ops.transpose(k, (0, 1, 3, 2)))
        if key_keep is None:
            logits = keras.ops.cast(logits, stat)
        else:
            # Keeps the softmax chain in float32 and rescues a query with no kept key.
            logits = apply_attention_mask(logits, key_keep)
        weights = keras.ops.softmax(logits, axis=-1)
        context = keras.ops.matmul(keras.ops.cast(weights, v.dtype), v)

        attn = self.out_proj(merge_heads(context))
        x = inputs + self.post_attn_ln(attn)
        return x + self.post_ff_ln(self.ffn(self.pre_ff_ln(x)))

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """The output has the shape of the query input.

        :param input_shape: Shape of ``inputs``.
        :type input_shape: tuple of (int or None)
        :return: ``input_shape`` as a tuple.
        :rtype: tuple of (int or None)
        """
        return tuple(input_shape)

    def get_config(self) -> Dict[str, Any]:
        """Return every constructor argument for serialization.

        :return: Layer configuration.
        :rtype: dict
        """
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "norm_epsilon": self.norm_epsilon,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
        })
        return config

# ---------------------------------------------------------------------
