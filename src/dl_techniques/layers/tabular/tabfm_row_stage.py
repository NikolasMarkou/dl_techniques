"""``TabFMRowStage`` -- the per-row column encoder of TabFM.

The row stage of Google Research's TabFM tabular foundation model
(``google-research/tabfm``, ``tabfm/src/pytorch/model.py``, ``RowInteraction``).
Every (batch element, row) pair is an independent sequence over the ``C`` columns,
which start with ``num_cls`` learned CLS columns followed by the feature columns.
The stage folds ``[B, T, C, E]`` to ``[B * T, C, E]`` (folded index ``b * T + t``),
runs ``num_blocks`` self-attention blocks over the columns with interleaved rotary
positions, and normalises (spec Q3 and Q8)::

    src = fold(x)                                   # [B*T, C, E]
    keep = column < d[b] + num_cls                  # CLS columns + the first d features
    for block: src = block(src, key_keep=keep, rope_freqs=rope_freqs)
    full : out = unfold(out_ln(src))                # [B, T, C, E]
    cls  : out = out_ln(src[:, :num_cls]) -> [B, T, num_cls * E]   # CLS-major

Rotary positions are the column indices, counted from 0: the CLS columns are
positions ``0 .. num_cls - 1`` and feature column ``j`` is position ``num_cls + j``.
The ``head_dim / 2`` frequencies are a non-trainable weight of the stage (the
checkpoint's ``rope.freqs`` buffer, shared by all its blocks). They are initialised
to the formula ``1 / rope_base ** (2 i / head_dim)`` and the official values replace
them when the weights are loaded; the official values are bf16-rounded and so differ
from the formula, which is why the loaded tensor is the source of truth.

Weights (``num_blocks * 21 + 2`` variables): the blocks of
:class:`TabFMAttentionBlock`, ``out_ln`` (one ``scale``) and ``rope_freqs``.

Interface contract (``call``):

* ``inputs``: ``[B, T, C, E]`` with ``E = dim``, the ``num_cls`` CLS columns first.
* ``d``: ``[B]`` integer count of active feature columns per batch element; the
  feature columns ``>= d[b]`` are padding and are never read as keys.
* Returns ``[B, T, C, E]`` when ``output_full`` else ``[B, T, num_cls * E]``. A rank
  other than 4 raises ``ValueError`` at build.

Licence note: the TabFM source code is Apache-2.0, the pretrained weights are
published under a separate non-commercial licence. This module carries no
weights.

References:
    - Google Research, TabFM. https://github.com/google-research/tabfm
      (``tabfm/src/pytorch/model.py``, ``RowInteraction``, ``RoPE``).
    - Su et al., 2021. RoFormer: Enhanced Transformer with Rotary Position
      Embedding. (https://arxiv.org/abs/2104.09864)
"""

import keras
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.initializers.clone import clone_initializer
from dl_techniques.layers.norms.factory import create_normalization_layer
from dl_techniques.layers.tabular.tabfm_attention_block import TabFMAttentionBlock
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.tabular.tabfm_row_stage")
class TabFMRowStage(keras.layers.Layer):
    """
    Row stage: self-attention blocks with rotary positions over the columns of every row.

    See the module docstring for the folding, the mask, the rotary positions and the
    two output forms.

    Architecture:

    .. code-block:: text

        x [B, T, C, E] -- reshape --> [B*T, C, E]      C = num_cls + feature columns
              |
              +-- block_0 ... block_{n-1}  (TabFMAttentionBlock, rope_freqs,
              |                              key mask: column < d[b] + num_cls)
              |
              +-- out_ln (RMSNorm) --> full: [B, T, C, E]
                                       cls : first num_cls columns -> [B, T, num_cls * E]

    :param dim: Embedding width ``E``.
    :type dim: int
    :param num_blocks: Number of attention blocks (upstream: 3).
    :type num_blocks: int
    :param num_heads: Attention heads; ``dim`` must be divisible by it and ``dim // num_heads``
        must be even (rotary pairs).
    :type num_heads: int
    :param ff_dim: Hidden width of every block's SwiGLU feed-forward.
    :type ff_dim: int
    :param num_cls: Number of leading CLS columns (upstream: 8).
    :type num_cls: int
    :param output_full: ``True`` returns every column, ``False`` only the CLS columns
        flattened to ``num_cls * dim``.
    :type output_full: bool
    :param rope_base: Base of the rotary frequency formula the weight is initialised with
        (upstream: ``100000.0``).
    :type rope_base: float
    :param norm_epsilon: Epsilon of every RMSNorm (upstream: ``1e-6``).
    :type norm_epsilon: float
    :param kernel_initializer: Initializer of every kernel; each block receives its own clone.
    :type kernel_initializer: str or keras.initializers.Initializer
    :param bias_initializer: Initializer of every bias.
    :type bias_initializer: str or keras.initializers.Initializer
    :param kwargs: Additional ``keras.layers.Layer`` arguments.
    :type kwargs: Any

    :ivar head_dim: ``dim // num_heads``.
    :vartype head_dim: int
    :ivar blocks: The attention blocks, in order (a flat list, each named ``block_<i>``).
    :vartype blocks: list of TabFMAttentionBlock
    :ivar out_ln: RMSNorm of the output.
    :ivar rope_freqs: Non-trainable rotary frequencies ``(head_dim // 2,)``, created in ``build``.
    :vartype rope_freqs: keras.Variable

    :raises ValueError: At construction, if ``num_blocks``, ``num_cls`` or ``rope_base`` is not
        positive, ``output_full`` is not a bool, ``dim`` is not divisible by ``num_heads`` or
        ``dim // num_heads`` is odd. At build, if the input is not rank 4 or its last axis is
        not ``dim``.
    """

    def __init__(
            self,
            dim: int,
            num_blocks: int,
            num_heads: int,
            ff_dim: int,
            num_cls: int,
            output_full: bool,
            rope_base: float = 100000.0,
            norm_epsilon: float = 1e-6,
            kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
            bias_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive; got {num_blocks!r}")
        if num_cls <= 0:
            raise ValueError(f"num_cls must be positive; got {num_cls!r}")
        if not isinstance(output_full, bool):
            raise ValueError(f"output_full must be a bool; got {output_full!r}")
        if rope_base <= 0:
            raise ValueError(f"rope_base must be positive; got {rope_base!r}")

        self.dim = dim
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_cls = num_cls
        self.output_full = output_full
        self.rope_base = rope_base
        self.norm_epsilon = norm_epsilon
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)

        # A flat list of blocks (a list of lists would lose its weights on load). The first
        # block validates dim, num_heads, ff_dim and norm_epsilon with its own messages.
        self.blocks: List[TabFMAttentionBlock] = [
            TabFMAttentionBlock(
                dim, num_heads, ff_dim,
                norm_epsilon=norm_epsilon,
                kernel_initializer=clone_initializer(self.kernel_initializer),
                bias_initializer=clone_initializer(self.bias_initializer),
                name=f"block_{index}",
            )
            for index in range(num_blocks)
        ]
        self.head_dim = dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"rotary embedding needs an even head_dim; got dim={dim}, num_heads={num_heads} "
                f"(head_dim={self.head_dim})")
        self.out_ln = create_normalization_layer('rms_norm', name='out_ln', epsilon=norm_epsilon)

        self.rope_freqs = None  # created in build()

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create ``rope_freqs`` and build every block and ``out_ln`` at the folded shape.

        :param input_shape: Shape of ``inputs``, ``(B, T, C, dim)``.
        :type input_shape: tuple of (int or None)
        :raises ValueError: If the input is not rank 4 or its last axis is not ``dim``.
        """
        if self.built:
            return
        input_shape = tuple(input_shape)
        if len(input_shape) != 4:
            raise ValueError(
                f"TabFMRowStage expects rank-4 input (B, T, C, dim); got shape {input_shape}")
        if input_shape[-1] is not None and input_shape[-1] != self.dim:
            raise ValueError(
                f"the last axis of the input must be dim={self.dim}; got shape {input_shape}")

        # DECISION plan-2026-12-09T083124-23afd826/D-016: the frequencies are a weight
        # filled by an INITIALIZER, never ``add_weight(initializer='zeros')`` followed by
        # ``.assign(...)``: Keras runs a symbolic build in a StatelessScope that discards
        # the assign, which would leave zero frequencies (the rotation becomes the
        # identity). The initializer closes over a NumPy array, not a tensor computed in
        # build(). The weight is non-trainable (a checkpoint buffer) and the formula is
        # only its starting value: the official bf16-rounded values are loaded over it and
        # are NOT recomputed from ``rope_base`` anywhere (see ``official_weights``).
        formula = 1.0 / (
            float(self.rope_base) ** (np.arange(0, self.head_dim, 2, dtype=np.float64) / self.head_dim))
        self.rope_freqs = self.add_weight(
            name='rope_freqs',
            shape=(self.head_dim // 2,),
            initializer=keras.initializers.Constant(formula),
            trainable=False,
        )

        folded_shape = (None, input_shape[2], self.dim)
        for block in self.blocks:
            block.build(folded_shape)
        self.out_ln.build(folded_shape)
        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            d: keras.KerasTensor,
            training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        """Run the stage.

        :param inputs: ``(B, T, C, dim)``, the ``num_cls`` CLS columns first.
        :type inputs: keras.KerasTensor
        :param d: ``(B,)`` integer number of active feature columns per batch element.
        :type d: keras.KerasTensor
        :param training: Unused (no dropout); accepted for the Keras call API.
        :type training: bool or None
        :return: ``(B, T, C, dim)`` when ``output_full`` else ``(B, T, num_cls * dim)``.
        :rtype: keras.KerasTensor
        """
        shape = keras.ops.shape(inputs)
        batch, rows, cols = shape[0], shape[1], shape[2]

        # Fold [B, T, C, E] -> [B*T, C, E]; folded index = b * T + t (batch major).
        folded = keras.ops.reshape(inputs, (-1, cols, self.dim))

        # The CLS columns are always keys; a feature column is a key only below d[b].
        # DECISION plan-2026-12-09T083124-23afd826/D-016: the bound is d + num_cls, not d
        # (spec Q8, model.py:523-524): the feature columns sit AFTER the num_cls CLS
        # columns, so with ``d`` alone the last num_cls active feature columns would be
        # hidden from every query (and with d < num_cls even some CLS columns).
        valid = keras.ops.less(
            keras.ops.arange(cols)[None, :],
            (keras.ops.cast(d, 'int32') + self.num_cls)[:, None],
        )
        key_keep = keras.ops.reshape(
            keras.ops.broadcast_to(valid[:, None, :], (batch, rows, cols)),
            (-1, 1, 1, cols),
        )

        hidden = folded
        for block in self.blocks:
            hidden = block(hidden, key_keep=key_keep, rope_freqs=self.rope_freqs)

        if self.output_full:
            return keras.ops.reshape(self.out_ln(hidden), (batch, rows, cols, self.dim))
        # The first num_cls columns, CLS-major: flat index = cls * dim + e.
        cls_columns = self.out_ln(hidden[:, :self.num_cls, :])
        return keras.ops.reshape(cls_columns, (batch, rows, self.num_cls * self.dim))

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Full output keeps the input shape, CLS output is ``(B, T, num_cls * dim)``.

        ``d`` does not enter the shape.

        :param input_shape: Shape of ``inputs``.
        :type input_shape: tuple of (int or None)
        :return: The output shape.
        :rtype: tuple of (int or None)
        """
        if self.output_full:
            return tuple(input_shape)
        return (input_shape[0], input_shape[1], self.num_cls * self.dim)

    def get_config(self) -> Dict[str, Any]:
        """Return every constructor argument for serialization.

        :return: Layer configuration.
        :rtype: dict
        """
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "num_blocks": self.num_blocks,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "num_cls": self.num_cls,
            "output_full": self.output_full,
            "rope_base": self.rope_base,
            "norm_epsilon": self.norm_epsilon,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
        })
        return config

# ---------------------------------------------------------------------
