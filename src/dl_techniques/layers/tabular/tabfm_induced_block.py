"""``TabFMInducedBlock`` -- the induced set attention block of TabFM's column stage.

One ``InducedSelfAttentionBlock`` of Google Research's TabFM tabular foundation
model (``google-research/tabfm``, ``tabfm/src/pytorch/model.py``). A bank of
``num_inds`` learned inducing points first attends to the input set (cross
attention, the points are the queries), producing a small ``hidden`` summary of
the set; the input set then attends to that summary. Cost is linear in the set
length ``T`` instead of quadratic, as in the Set Transformer's ISAB.

The wiring, in the order the upstream source runs it (spec Q6)::

    ind    = ind_vectors                          # [num_inds, dim], broadcast to the batch
    hidden = mab1(query=ind, kv=src, key_mask)    # residual base is ``ind``; keys limited by the mask
    out    = mab2(query=src, kv=hidden)           # residual base is ``src``; NO mask

Both ``mab1`` and ``mab2`` are :class:`TabFMAttentionBlock` (no rotary positions).
The key mask limits only ``mab1``: it selects which rows of ``src`` the inducing
points may read (the column stage passes the train rows). ``mab2`` reads all
``num_inds`` summary points.

Weights (43 variables): ``ind_vectors/register_tokens`` ``(1, num_inds, dim)``
(the upstream ``ind_vectors`` ``[num_inds, dim]`` with a leading axis, see
``official_weights.induced_block_map``) and the 21 variables of each of ``mab1``
and ``mab2``.

Interface contract (``call``):

* ``inputs``: ``[N, T, dim]``, the set and the residual base of ``mab2``.
* ``key_keep``: ``None`` or a boolean (or 0/1) tensor ``[N, 1, 1, T]``; ``True``
  means "the inducing points may read this row". An inducing point is given no
  kept row at all only when the whole set is masked; then it attends to every row
  (the repo's ``apply_attention_mask`` rescue, finite instead of NaN).
* Returns ``[N, T, dim]``. A rank other than 3 raises ``ValueError`` at build.

Licence note: the TabFM source code is Apache-2.0, the pretrained weights are
published under a separate non-commercial licence. This module carries no
weights.

References:
    - Google Research, TabFM. https://github.com/google-research/tabfm
      (``tabfm/src/pytorch/model.py``, ``InducedSelfAttentionBlock``).
    - Lee et al., 2019. Set Transformer: A Framework for Attention-based
      Permutation-Invariant Neural Networks. (https://arxiv.org/abs/1810.00825)
"""

import keras
from typing import Any, Dict, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.initializers.clone import clone_initializer
from dl_techniques.layers.embedding.register_tokens import RegisterTokens
from dl_techniques.layers.tabular.tabfm_attention_block import TabFMAttentionBlock
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.tabular.tabfm_induced_block")
class TabFMInducedBlock(keras.layers.Layer):
    """
    Induced set attention block: inducing points summarise the set, the set reads the summary.

    See the module docstring for the exact wiring and the call contract.

    Architecture:

    .. code-block:: text

        ind_vectors [R, D] -- broadcast to [N, R, D] (RegisterTokens, batch read from src)
              |
              +-- mab1(query=ind, kv=src, key_keep) --> hidden [N, R, D]
                                                          |
        src [N, T, D] ---- mab2(query=src, kv=hidden, no mask) --> out [N, T, D]

    :param dim: Model width ``D``.
    :type dim: int
    :param num_heads: Number of attention heads of both blocks; ``dim`` must be divisible by it.
    :type num_heads: int
    :param ff_dim: Hidden width of the SwiGLU feed-forward of both blocks.
    :type ff_dim: int
    :param num_inds: Number of inducing points ``R``.
    :type num_inds: int
    :param norm_epsilon: Epsilon of every RMSNorm (upstream: ``1e-6``).
    :type norm_epsilon: float
    :param kernel_initializer: Initializer of every kernel. ``mab1`` and ``mab2`` each
        receive their own clone, so they draw independently.
    :type kernel_initializer: str or keras.initializers.Initializer
    :param bias_initializer: Initializer of every bias.
    :type bias_initializer: str or keras.initializers.Initializer
    :param kwargs: Additional ``keras.layers.Layer`` arguments.
    :type kwargs: Any

    :ivar ind_vectors: The inducing-point bank (``RegisterTokens``).
    :ivar mab1: Cross-attention block, inducing points reading the set.
    :vartype mab1: TabFMAttentionBlock
    :ivar mab2: Cross-attention block, the set reading the summary.
    :vartype mab2: TabFMAttentionBlock

    :raises ValueError: At construction, if ``dim``, ``num_heads``, ``ff_dim``, ``num_inds``
        or ``norm_epsilon`` is not positive or ``dim`` is not divisible by ``num_heads``.
        At build, if the input is not rank 3 or its last axis is not ``dim``.
    """

    def __init__(
            self,
            dim: int,
            num_heads: int,
            ff_dim: int,
            num_inds: int,
            norm_epsilon: float = 1e-6,
            kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
            bias_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        if num_inds <= 0:
            raise ValueError(f"num_inds must be positive; got {num_inds!r}")
        # dim, num_heads, ff_dim and norm_epsilon are validated by TabFMAttentionBlock below.

        self.dim = dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_inds = num_inds
        self.norm_epsilon = norm_epsilon
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)

        # Sub-layers are created here with explicit names (the names are weight paths).
        # The blocks come first so that they validate dim, num_heads, ff_dim and
        # norm_epsilon with their own messages. The bank keeps the RegisterTokens default
        # initializer: upstream starts it at zero, but the official values are always
        # loaded, and a zero bank would make every inducing point identical for anyone
        # training from scratch.
        self.mab1 = self._block('mab1')
        self.mab2 = self._block('mab2')
        self.ind_vectors = RegisterTokens(num_inds, dim, name='ind_vectors')

    def _block(self, name: str) -> TabFMAttentionBlock:
        """Create one attention block with its own clone of both initializers."""
        return TabFMAttentionBlock(
            self.dim,
            self.num_heads,
            self.ff_dim,
            norm_epsilon=self.norm_epsilon,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            bias_initializer=clone_initializer(self.bias_initializer),
            name=name,
        )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the inducing-point bank and both attention blocks.

        :param input_shape: Shape of ``inputs``, ``(N, T, dim)``.
        :type input_shape: tuple of (int or None)
        :raises ValueError: If the input is not rank 3 or its last axis is not ``dim``.
        """
        if self.built:
            return
        input_shape = tuple(input_shape)
        if len(input_shape) != 3:
            raise ValueError(
                f"TabFMInducedBlock expects rank-3 input (N, T, dim); got shape {input_shape}")
        if input_shape[-1] is not None and input_shape[-1] != self.dim:
            raise ValueError(
                f"the last axis of the input must be dim={self.dim}; got shape {input_shape}")

        hidden_shape = (input_shape[0], self.num_inds, self.dim)
        self.ind_vectors.build(input_shape)
        self.mab1.build(hidden_shape)
        self.mab2.build(input_shape)
        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            key_keep: Optional[keras.KerasTensor] = None,
            training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        """Run the block.

        :param inputs: The set, ``(N, T, dim)``.
        :type inputs: keras.KerasTensor
        :param key_keep: Boolean (or 0/1) keep-mask ``(N, 1, 1, T)`` over the rows the
            inducing points may read, or ``None`` to read every row. It is applied to
            ``mab1`` only.
        :type key_keep: keras.KerasTensor or None
        :param training: Unused (no dropout); accepted for the Keras call API.
        :type training: bool or None
        :return: ``(N, T, dim)``.
        :rtype: keras.KerasTensor
        """
        inducing = self.ind_vectors(inputs)
        # DECISION plan-2026-12-09T083124-23afd826/D-016: the key mask limits the READ of
        # the set (mab1: inducing points are the queries, ``inputs`` the keys) and
        # nothing else. mab2 reads the num_inds summary points, all of them valid, with
        # NO mask (spec Q6, model.py:245-246). Do NOT pass ``key_keep`` to mab2: its key
        # axis has num_inds entries, not T, and a test row would be hidden from the rows
        # that read the summary instead of from the rows that build it.
        hidden = self.mab1(inducing, kv=inputs, key_keep=key_keep)
        return self.mab2(inputs, kv=hidden)

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """The output has the shape of the input set.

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
            "num_inds": self.num_inds,
            "norm_epsilon": self.norm_epsilon,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
        })
        return config

# ---------------------------------------------------------------------
