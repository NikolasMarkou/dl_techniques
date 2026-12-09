"""``TabFMColumnStage`` -- the per-column set transformer of TabFM.

The column stage of Google Research's TabFM tabular foundation model
(``google-research/tabfm``, ``tabfm/src/pytorch/model.py``, ``ColEmbedding``).
Every (batch element, column) pair is an independent sequence over the ``T`` rows.
The stage folds ``[B, T, C, E]`` to ``[B * C, T, E]`` (folded index
``b * C + c``), runs ``num_blocks`` induced set attention blocks over the rows
whose inducing points may read only the TRAIN rows (the first ``train_size[b]``
rows of each batch element), projects, normalises and unfolds (spec Q7)::

    src = fold(x)                                  # [B*C, T, E]
    for block: src = induced_block(src, key_keep)  # key_keep: row < train_size[b]
    out = unfold(ln_w(out_w(src)))                 # NO residual around the stage

Because the inducing points are formed from train rows only, a test row never
changes another row's output: it reads the summary but is not part of it.

Weights (``num_blocks * 43 + 3`` variables): the blocks of
:class:`TabFMInducedBlock`, ``out_w`` (kernel + bias) and ``ln_w`` (one ``scale``).

Interface contract (``call``):

* ``inputs``: ``[B, T, C, E]`` with ``E = dim``.
* ``train_size``: ``[B]`` integer count of leading train rows per batch element,
  each ideally ``>= 1`` (a batch element with ``train_size = 0`` has no row the
  inducing points can read and falls back to the repo's mask rescue: finite values).
* Returns ``[B, T, C, E]``. A rank other than 4 raises ``ValueError`` at build.

Licence note: the TabFM source code is Apache-2.0, the pretrained weights are
published under a separate non-commercial licence. This module carries no
weights.

References:
    - Google Research, TabFM. https://github.com/google-research/tabfm
      (``tabfm/src/pytorch/model.py``, ``ColEmbedding``).
    - Lee et al., 2019. Set Transformer: A Framework for Attention-based
      Permutation-Invariant Neural Networks. (https://arxiv.org/abs/1810.00825)
"""

import keras
from typing import Any, Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.initializers.clone import clone_initializer
from dl_techniques.layers.norms.factory import create_normalization_layer
from dl_techniques.layers.tabular.tabfm_induced_block import TabFMInducedBlock
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.tabular.tabfm_column_stage")
class TabFMColumnStage(keras.layers.Layer):
    """
    Column stage: induced set blocks over the rows of every column, keyed on the train rows.

    See the module docstring for the folding, the mask and the output formula.

    Architecture:

    .. code-block:: text

        x [B, T, C, E] -- transpose, reshape --> [B*C, T, E]
              |
              +-- block_0 ... block_{n-1}  (TabFMInducedBlock, key mask: row < train_size[b])
              |
              +-- out_w (Dense E) -- ln_w (RMSNorm)  -- reshape, transpose --> [B, T, C, E]

    :param dim: Embedding width ``E``.
    :type dim: int
    :param num_blocks: Number of induced blocks (upstream: 3).
    :type num_blocks: int
    :param num_heads: Attention heads of every block; ``dim`` must be divisible by it.
    :type num_heads: int
    :param ff_dim: Hidden width of every block's SwiGLU feed-forward.
    :type ff_dim: int
    :param num_inds: Inducing points per block.
    :type num_inds: int
    :param norm_epsilon: Epsilon of every RMSNorm (upstream: ``1e-6``).
    :type norm_epsilon: float
    :param kernel_initializer: Initializer of every kernel; each block and ``out_w`` receive
        their own clone, so equal-shaped kernels draw independently.
    :type kernel_initializer: str or keras.initializers.Initializer
    :param bias_initializer: Initializer of every bias.
    :type bias_initializer: str or keras.initializers.Initializer
    :param kwargs: Additional ``keras.layers.Layer`` arguments.
    :type kwargs: Any

    :ivar blocks: The induced blocks, in order (a flat list, each named ``block_<i>``).
    :vartype blocks: list of TabFMInducedBlock
    :ivar out_w: Output ``Dense`` (biased).
    :ivar ln_w: RMSNorm of the projected output.

    :raises ValueError: At construction, if ``num_blocks``, ``num_inds`` or any width is not
        positive or ``dim`` is not divisible by ``num_heads``. At build, if the input is not
        rank 4 or its last axis is not ``dim``.
    """

    def __init__(
            self,
            dim: int,
            num_blocks: int,
            num_heads: int,
            ff_dim: int,
            num_inds: int,
            norm_epsilon: float = 1e-6,
            kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
            bias_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive; got {num_blocks!r}")
        # The remaining arguments are validated by TabFMInducedBlock below.

        self.dim = dim
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_inds = num_inds
        self.norm_epsilon = norm_epsilon
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)

        # A flat list of blocks (a list of lists would lose its weights on load).
        self.blocks: List[TabFMInducedBlock] = [
            TabFMInducedBlock(
                dim, num_heads, ff_dim, num_inds,
                norm_epsilon=norm_epsilon,
                kernel_initializer=clone_initializer(self.kernel_initializer),
                bias_initializer=clone_initializer(self.bias_initializer),
                name=f"block_{index}",
            )
            for index in range(num_blocks)
        ]
        self.out_w = keras.layers.Dense(
            dim,
            use_bias=True,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            bias_initializer=clone_initializer(self.bias_initializer),
            name='out_w',
        )
        self.ln_w = create_normalization_layer('rms_norm', name='ln_w', epsilon=norm_epsilon)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build every block, ``out_w`` and ``ln_w`` at the folded shape.

        :param input_shape: Shape of ``inputs``, ``(B, T, C, dim)``.
        :type input_shape: tuple of (int or None)
        :raises ValueError: If the input is not rank 4 or its last axis is not ``dim``.
        """
        if self.built:
            return
        input_shape = tuple(input_shape)
        if len(input_shape) != 4:
            raise ValueError(
                f"TabFMColumnStage expects rank-4 input (B, T, C, dim); got shape {input_shape}")
        if input_shape[-1] is not None and input_shape[-1] != self.dim:
            raise ValueError(
                f"the last axis of the input must be dim={self.dim}; got shape {input_shape}")

        folded_shape = (None, input_shape[1], self.dim)
        for block in self.blocks:
            block.build(folded_shape)
        self.out_w.build(folded_shape)
        self.ln_w.build(folded_shape)
        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            train_size: keras.KerasTensor,
            training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        """Run the stage.

        :param inputs: ``(B, T, C, dim)``.
        :type inputs: keras.KerasTensor
        :param train_size: ``(B,)`` integer number of leading train rows per batch element.
        :type train_size: keras.KerasTensor
        :param training: Unused (no dropout); accepted for the Keras call API.
        :type training: bool or None
        :return: ``(B, T, C, dim)``.
        :rtype: keras.KerasTensor
        """
        shape = keras.ops.shape(inputs)
        batch, rows, cols = shape[0], shape[1], shape[2]

        # Fold [B, T, C, E] -> [B*C, T, E]; folded index = b * C + c (batch major).
        folded = keras.ops.reshape(
            keras.ops.transpose(inputs, (0, 2, 1, 3)), (-1, rows, self.dim))

        # DECISION plan-2026-12-09T083124-23afd826/D-016: the key mask is built per batch
        # element ([B, T]) and expanded to the folded axis by broadcast_to + reshape, a
        # pure broadcast with no gather, so that each of a batch element's C columns gets
        # that element's train_size and the mask stays batch major like the fold above.
        # Do NOT use ``tile`` (it repeats the whole [B] vector, so folded index c * B + b
        # would pair column c of element b with another element's train_size), and do NOT
        # build the mask from ``tril``/``triu``.
        train_rows = keras.ops.less(
            keras.ops.arange(rows)[None, :],
            keras.ops.cast(train_size, 'int32')[:, None],
        )
        key_keep = keras.ops.reshape(
            keras.ops.broadcast_to(train_rows[:, None, None, None, :], (batch, cols, 1, 1, rows)),
            (-1, 1, 1, rows),
        )

        hidden = folded
        for block in self.blocks:
            hidden = block(hidden, key_keep=key_keep)
        hidden = self.ln_w(self.out_w(hidden))

        unfolded = keras.ops.reshape(hidden, (batch, cols, rows, self.dim))
        return keras.ops.transpose(unfolded, (0, 2, 1, 3))

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """The output has the shape of ``inputs`` (``train_size`` does not enter the shape).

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
            "num_blocks": self.num_blocks,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "num_inds": self.num_inds,
            "norm_epsilon": self.norm_epsilon,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
        })
        return config

# ---------------------------------------------------------------------
