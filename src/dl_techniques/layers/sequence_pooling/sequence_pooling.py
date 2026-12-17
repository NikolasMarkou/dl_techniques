"""
A unified and configurable pooling layer for sequence data.

This layer serves as a bridge between sequence encoders (like Transformers or
LSTMs) and downstream tasks that require a fixed-size vector representation.
It transforms a sequence of vectors `(batch, seq_len, hidden_dim)` into a
single summary vector `(batch, output_dim)`. Its core design philosophy is
modularity, offering a wide array of pooling strategies that can be selected,
combined, and experimented with through a single, consistent interface.

Architecture:
    The layer operates on a two-stage principle: strategy execution followed by
    aggregation. First, it applies one or more user-defined pooling
    strategies to the input sequence. These strategies fall into several
    categories:
    -   **Positional:** Selects a vector from a specific position (e.g., the
        first `[CLS]` token).
    -   **Statistical:** Computes a summary statistic over the sequence
        dimension (e.g., mean, max).
    -   **Learnable:** Computes a weighted average of the sequence vectors,
        where the weights are learned during training.

    If multiple strategies are specified, their resulting vectors are combined
    in the second stage using an aggregation method, such as concatenation
    or a weighted sum, to produce the final output vector.

Foundational Mathematics and Concepts:
    The layer implements several key pooling concepts, each with a distinct
    theoretical motivation.

    1.  **Statistical and Positional Pooling:** These are simple, computationally
        efficient methods. Mean pooling (`mean`) averages all token vectors,
        capturing the overall semantic content. Max pooling (`max`) identifies
        the most salient features across the sequence, a technique popularized
        by early CNNs for NLP. Positional pooling (`cls`, `first`) relies on
        the model architecture (e.g., BERT) having learned to embed the
        summary of the entire sequence into a specific token's representation.

    2.  **Attention Pooling (`attention`):** This is a learnable, content-aware
        strategy based on the self-attention mechanism. It learns to assign
        an "importance" score to each element in the sequence and computes a
        weighted average. The process is as follows:
        -   First, each input vector `x_i` is passed through a non-linear
            transformation: `h_i = tanh(W*x_i + b)`.
        -   An unnormalized importance score `e_i` is computed by taking the
            dot product of `h_i` with a learnable context vector `u`:
            `e_i = h_i^T * u`. This context vector `u` can be interpreted as a
            learned query that represents "what is important".
        -   The scores are normalized into weights `a_i` using the softmax
            function: `a_i = softmax(e_i)`.
        -   The final representation is the weighted sum of the original input
            vectors: `v = sum(a_i * x_i)`.
        This allows the model to dynamically focus on the most relevant parts
        of the sequence for a given task.

    3.  **Weighted Pooling (`weighted`):** This provides a simpler, content-
        agnostic learnable pooling. It assigns a learnable scalar weight `p_i`
        to each *position* `i` in the sequence, up to a maximum length. These
        weights are normalized via softmax (or a square-root simplex, see
        `weighted_probability_type`) and used to compute a weighted
        average. Unlike attention, these weights are fixed after training and
        do not depend on the input content, making this method a middle ground
        between simple mean pooling and complex attention pooling.

References:
    -   Lin, Z. et al. (2017). "A Structured Self-attentive Sentence Embedding."
        This paper introduces the self-attentive pooling mechanism that forms
        the basis for the 'attention' strategy.
    -   Conneau, A. et al. (2017). "Supervised Learning of Universal Sentence
        Representations." This work demonstrated the effectiveness of simple
        pooling strategies like max-pooling over BiLSTM outputs for creating
        high-quality sentence embeddings.
    -   Zhang, T. et al. (2020). "Pooling Revisited: Your Receptive Field is
        Suboptimal." Provides a modern analysis comparing various pooling
        methods, highlighting that the optimal strategy is task-dependent.
"""

import numbers
import typing

import keras
import numpy as np
from typing import Optional, Union, Tuple, Dict, Any, Literal, List

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.probability_output import (
    _check_free_weight_type,
)
from dl_techniques.utils.dtype_policy import (
    accumulation_dtype,
    mask_sentinel,
    stability_floor,
)
from dl_techniques.utils.validation import positive_float, positive_int
from .attention_pooling import AttentionPooling
from .weighted_pooling import WeightedPooling, check_square_root_settings
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------
# Type definitions for enhanced type safety
# ---------------------------------------------------------------------

PoolingStrategy = Literal[
    # Positional pooling
    'cls', 'first', 'last', 'middle',
    # Statistical pooling
    'mean', 'max', 'min', 'sum',
    # Advanced statistical
    'mean_max', 'mean_std', 'mean_max_min',
    # Learnable pooling
    'attention', 'multi_head_attention', 'weighted',
    # Top-k pooling
    'top_k_mean', 'top_k_max',
    # Special
    'none', 'flatten'
]

AggregationMethod = Literal['concat', 'add', 'multiply', 'weighted_sum']

#: The strategies whose sub-layer reads ``kernel_initializer``
#: (``AttentionPooling``). ``'weighted'`` and the ``weighted_sum`` aggregation
#: weights initialise at ``'ones'``; every other strategy owns no weight.
_KERNEL_STRATEGIES = frozenset({'attention', 'multi_head_attention'})

STRATEGY_NAMES: Tuple[str, ...] = typing.get_args(PoolingStrategy)
AGGREGATION_NAMES: Tuple[str, ...] = typing.get_args(AggregationMethod)

#: Output width of each strategy as a multiple of ``hidden_dim``. ``'flatten'``
#: (``seq_len * hidden_dim``) and ``'none'`` (the sequence itself) have none.
_WIDTH_MULTIPLE: Dict[str, int] = {
    **{s: 1 for s in STRATEGY_NAMES if s not in ('flatten', 'none')},
    'mean_max': 2,
    'mean_std': 2,
    'mean_max_min': 3,
}


def _strategy_width(
    strategy: str,
    seq_len: Optional[int],
    hidden_dim: Optional[int],
) -> Optional[int]:
    """Return the last-axis width ``strategy`` emits, or ``None`` if unknown.

    Not defined for ``'none'``, which returns the sequence itself.
    """
    if hidden_dim is None:
        return None
    if strategy == 'flatten':
        return None if seq_len is None else seq_len * hidden_dim
    return _WIDTH_MULTIPLE[strategy] * hidden_dim


def check_strategy_config(
    strategy: Union[str, List[str], Tuple[str, ...]],
    aggregation_method: str,
) -> List[str]:
    """Check a strategy selection and return it as a list.

    Interface contract (callers: ``SequencePooling.__init__`` and
    ``factory.validate_sequence_pooling_config``, so a configuration the factory
    accepts is one the layer accepts):

    * ``strategy`` is one name or a list or tuple of names, each in
      :data:`STRATEGY_NAMES`; ``aggregation_method`` is in
      :data:`AGGREGATION_NAMES`, checked for any number of strategies.
    * Two or more strategies: none is named twice (a learnable one would
      share one pooler), none is ``'none'`` (it returns the sequence), and an
      aggregation other than ``'concat'`` needs every output at the same
      width (``'flatten'``, ``seq_len * hidden_dim`` wide, never qualifies).
      Each rule refuses a configuration ``call`` cannot run or would run
      meaninglessly.
    * Returns the strategies as a new ``list``.
    * Raises ``ValueError`` naming the offending value otherwise.

    Args:
        strategy: The ``strategy`` argument as the caller gave it.
        aggregation_method: The ``aggregation_method`` argument.

    Returns:
        The strategy names as a list.

    Raises:
        ValueError: If a name is unknown or the selection is empty.
    """
    strategies = (
        list(strategy) if isinstance(strategy, (list, tuple)) else [strategy]
    )
    if not strategies:
        raise ValueError("SequencePooling: strategy must name at least one strategy.")
    unknown = [s for s in strategies if s not in STRATEGY_NAMES]
    if unknown:
        raise ValueError(
            f"SequencePooling: unknown pooling strategy {unknown!r}; "
            f"expected names from {list(STRATEGY_NAMES)}."
        )
    if aggregation_method not in AGGREGATION_NAMES:
        raise ValueError(
            f"SequencePooling: unknown aggregation_method "
            f"{aggregation_method!r}; expected one of {list(AGGREGATION_NAMES)}."
        )
    if len(strategies) > 1:
        repeated = sorted({s for s in strategies if strategies.count(s) > 1})
        if repeated:
            raise ValueError(
                f"SequencePooling: strategy {repeated} named more than once in "
                f"{strategies}; a learnable strategy would share one pooler."
            )
        if 'none' in strategies:
            raise ValueError(
                f"SequencePooling: 'none' returns the sequence and cannot be "
                f"combined with another strategy; got {strategies}."
            )
        if aggregation_method != 'concat':
            widths = {
                s: ('seq_len * hidden_dim' if s == 'flatten'
                    else f"{_WIDTH_MULTIPLE[s]} * hidden_dim")
                for s in strategies
            }
            if len(set(widths.values())) > 1 or 'flatten' in strategies:
                raise ValueError(
                    f"SequencePooling: aggregation_method={aggregation_method!r} "
                    f"combines the outputs elementwise, so every output needs "
                    f"the same fixed width; got widths {widths}. Use 'concat'."
                )
    return strategies


def _check_exclude_positions(exclude_positions: Optional[List[int]]) -> List[int]:
    """Return ``exclude_positions`` as a list of distinct non-negative ints.

    ``None`` gives ``[]``. A bool, a non-integer, a negative or a repeated
    position raises ``ValueError``: a negative index never matched any
    position (``arange(seq_len) != -1`` is always true, so ``[-1]`` was a
    silent no-op), and negative indexing is refused rather than widened
    (plan-2026-10-14T062616-81938e81 D-123, D-203). Numpy integers are
    accepted and returned as Python ints.
    """
    if exclude_positions is None:
        return []
    if not isinstance(exclude_positions, (list, tuple)):
        raise ValueError(
            f"SequencePooling: exclude_positions must be a list of ints, got "
            f"{type(exclude_positions).__name__} ({exclude_positions!r})."
        )
    checked: List[int] = []
    for pos in exclude_positions:
        if isinstance(pos, (bool, np.bool_)) or not isinstance(pos, numbers.Integral):
            raise ValueError(
                f"SequencePooling: exclude_positions holds {pos!r} "
                f"({type(pos).__name__}); every position must be an int."
            )
        if pos < 0:
            raise ValueError(
                f"SequencePooling: exclude_positions holds {pos}; negative "
                f"positions are refused (no negative indexing)."
            )
        if int(pos) in checked:
            raise ValueError(
                f"SequencePooling: exclude_positions names position {pos} more "
                f"than once."
            )
        checked.append(int(pos))
    return checked

# ---------------------------------------------------------------------
# Main Configurable Pooling Layer
# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.sequence_pooling.sequence_pooling")
class SequencePooling(keras.layers.Layer):
    """Configurable pooling layer supporting multiple strategies for sequences.

    This layer provides a unified interface for positional, statistical,
    learnable, and top-k pooling strategies. One or more strategies can
    be applied simultaneously and their results aggregated via
    concatenation, addition, multiplication, or learned weighted sum.
    Supported strategies include ``cls``, ``first``, ``last``, ``middle``
    (positional); ``mean``, ``max``, ``min``, ``sum`` (statistical);
    ``mean_max``, ``mean_std``, ``mean_max_min`` (combined);
    ``attention``, ``multi_head_attention``, ``weighted`` (learnable);
    ``top_k_mean``, ``top_k_max`` (top-k); and ``none``, ``flatten``
    (special).

    **Architecture Overview:**

    .. code-block:: text

        ┌──────────────────────────────────┐
        │  Input [B, seq_len, hidden_dim]  │
        └──────────────┬───────────────────┘
                       │
            ┌──────────┼──────────┐
            ▼          ▼          ▼
        ┌────────┐ ┌────────┐ ┌────────┐
        │Strat 1 │ │Strat 2 │ │Strat N │
        └───┬────┘ └───┬────┘ └───┬────┘
            │          │          │
            └──────────┼──────────┘
                       ▼
        ┌──────────────────────────────────┐
        │  Aggregation                     │
        │  (concat/add/multiply/weighted)  │
        └──────────────┬───────────────────┘
                       ▼
        ┌──────────────────────────────────┐
        │  Output [B, output_dim]          │
        └──────────────────────────────────┘

    **Positional strategies and the keep-mask:**

    ``last`` returns the LAST KEPT position and ``middle`` the middle of the
    KEPT positions (with ``n`` kept positions, the ``n // 2``-th of them,
    0-based) — both derived from the mask, never from the padded sequence
    length. At ``mask=None`` or an all-keep mask they reduce exactly to
    ``inputs[:, -1, :]`` and ``inputs[:, seq_len // 2, :]``.

    ``cls`` and ``first`` return index 0 BY INTENT, mask or no mask: the caller
    asked for the token at index 0, so a mask covering position 0 does not
    redirect them. This asymmetry between the mask-aware pair and the
    by-intent pair is deliberate; it is pinned by
    ``tests/test_layers/test_sequence_pooling.py::TestPositionalModesIsolateMaskedPositions``.

    The ``last``/``middle`` quantifier above ("never a masked position") was
    MEASURED against this shipped implementation, not inferred: over EVERY
    non-empty keep-mask at ``seq_len = 1..9`` — 1013 masks — both modes
    returned exactly the expected kept token, 0 mismatches (``batch=1``,
    ``hidden_dim=4``, ``float32``, CPU, no ``exclude_positions``). This is the
    ONE home for that figure; do not restate it in a consumer module.

    A FULLY-MASKED row degenerates to index 0 for ``last`` and ``middle``,
    i.e. the returned token is itself masked. This is a deliberate, documented
    degeneration consistent with the rest of the package (no strategy here
    rescues a fully-masked row and none raises); it is not a rescue path.

    Args:
        strategy: Pooling strategy name or list of strategy names.
        exclude_positions: Positions to exclude from pooling. Honoured by EVERY
            strategy except ``none``/``flatten`` (which return the sequence, so
            there is no index to move and no reduction to exclude from). Unlike
            a keep-mask this is an EXPLICIT caller instruction, so it outranks a
            positional mode's default: ``cls``/``first`` with position 0
            excluded return the first NON-excluded position (they still ignore
            the keep-mask). If the exclusions leave no position kept, every
            positional mode degenerates to index 0 — the same documented,
            no-rescue degeneration as a fully-masked row.
        aggregation_method: How to combine multiple strategy outputs.
        attention_hidden_dim: Hidden dimension for attention pooling.
        attention_num_heads: Number of heads for multi-head attention.
        attention_dropout_rate: Dropout rate for attention mechanisms.
        weighted_max_seq_len: Maximum sequence length for weighted pooling.
        top_k: Number of top elements for top-k pooling.
        temperature: Temperature for softmax in learnable strategies.
        use_bias: Whether each attention pooler's ``tanh`` projection has a
            bias.
        kernel_initializer: Initializer for each attention pooler's projection
            kernel and context vector (``attention``,
            ``multi_head_attention``). Every weight of every pooler gets its
            own clone. ``weighted`` and the ``weighted_sum``
            aggregation weights do not read it: both start at ``'ones'`` on
            purpose, so they begin as a plain mean (uniform softmax).
        bias_initializer: Initializer for each attention pooler's projection
            bias. ``weighted`` and the aggregation weights
            have no bias.
        kernel_regularizer: Optional regularizer for the attention kernels and
            context vectors, the ``weighted`` position weights and the
            ``weighted_sum`` aggregation weights (the only weights of the
            latter two, so they take the kernel regularizer).
        bias_regularizer: Optional regularizer for each attention pooler's
            projection bias.
        weighted_probability_type: How the ``weighted`` strategy turns its
            position weights into probabilities: ``'softmax'`` (default) or
            ``'square_root_simplex'``, see ``WeightedPooling``. Any other value
            is refused. With ``weighted`` among the strategies, the second
            also refuses a ``temperature`` other than 1.0 and a
            ``kernel_regularizer``, because both reach the position weights.
    """

    def __init__(
        self,
        strategy: Union[PoolingStrategy, List[PoolingStrategy]] = 'mean',
        exclude_positions: Optional[List[int]] = None,
        aggregation_method: AggregationMethod = 'concat',
        attention_hidden_dim: int = 256,
        attention_num_heads: int = 1,
        attention_dropout_rate: float = 0.0,
        weighted_max_seq_len: int = 512,
        top_k: int = 10,
        temperature: float = 1.0,
        use_bias: bool = True,
        kernel_initializer: Union[str,keras.initializers.Initializer] = 'glorot_uniform',
        bias_initializer: Union[str,keras.initializers.Initializer] = 'zeros',
        kernel_regularizer: Optional[keras.regularizers.Regularizer] = None,
        bias_regularizer: Optional[keras.regularizers.Regularizer] = None,
        weighted_probability_type: str = 'softmax',
        **kwargs: Any
    ) -> None:
        """Initialise the sequence pooling layer."""
        super().__init__(**kwargs)

        # Store ALL configuration (critical for get_config). `strategy` is kept
        # exactly as given for get_config; `self.strategy` is the list form.
        self._strategy_arg = strategy
        self.strategy = check_strategy_config(strategy, aggregation_method)
        self.exclude_positions = _check_exclude_positions(exclude_positions)
        self.aggregation_method = aggregation_method
        owner = 'SequencePooling'
        self.attention_hidden_dim = positive_int(
            attention_hidden_dim, 'attention_hidden_dim', owner)
        self.attention_num_heads = positive_int(
            attention_num_heads, 'attention_num_heads', owner)
        self.attention_dropout_rate = attention_dropout_rate
        self.weighted_max_seq_len = positive_int(
            weighted_max_seq_len, 'weighted_max_seq_len', owner)
        self.top_k = positive_int(top_k, 'top_k', owner)
        self.temperature = positive_float(temperature, 'temperature', owner)
        self.use_bias = use_bias
        # DECISION plan-2026-10-14T062616-81938e81/D-087: resolve the kernel
        # initializer only when a strategy reads it. A seedless Keras random
        # initializer takes a seed from the global Python RNG when it is
        # created, so resolving the 'glorot_uniform' default for a weightless
        # 'mean' pooler shifted every fixed-seed draw after it (the VLM heads
        # passed kernel_initializer='zeros' to dodge it). Do not resolve it
        # unconditionally again; get_config serializes either form.
        if _KERNEL_STRATEGIES.intersection(self.strategy):
            self.kernel_initializer = keras.initializers.get(kernel_initializer)
        else:
            self.kernel_initializer = kernel_initializer
        # The bias initializer follows the same rule: only an attention pooler
        # reads it (D-201).
        if _KERNEL_STRATEGIES.intersection(self.strategy):
            self.bias_initializer = keras.initializers.get(bias_initializer)
        else:
            self.bias_initializer = bias_initializer
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer) if kernel_regularizer else None
        self.bias_regularizer = keras.regularizers.get(bias_regularizer) if bias_regularizer else None

        # Both refusals run here, before the WeightedPooling below is created,
        # so that they name the arguments this class's caller typed. The type
        # is checked for any strategy; the two settings only matter to a
        # `weighted` pooler.
        _check_free_weight_type(
            self, 'weighted_probability_type', weighted_probability_type)
        self.weighted_probability_type = weighted_probability_type
        if ('weighted' in self.strategy
                and weighted_probability_type == 'square_root_simplex'):
            check_square_root_settings(
                owner,
                type_argument='weighted_probability_type',
                temperature=self.temperature,
                regularizer=self.kernel_regularizer,
                regularizer_argument='kernel_regularizer',
            )

        # Create learnable components in __init__ (Golden Rule)
        self.learnable_components: Dict[str, keras.layers.Layer] = {}

        for strat in self.strategy:
            if strat in ['attention', 'multi_head_attention']:
                num_heads = self.attention_num_heads if strat == 'multi_head_attention' else 1
                self.learnable_components[strat] = AttentionPooling(
                    hidden_dim=self.attention_hidden_dim,
                    num_heads=num_heads,
                    dropout_rate=self.attention_dropout_rate,
                    use_bias=self.use_bias,
                    temperature=self.temperature,
                    # AttentionPooling clones the initializers for each of its
                    # weights (D-201), so two poolers handed one instance draw
                    # independently.
                    kernel_initializer=self.kernel_initializer,
                    bias_initializer=self.bias_initializer,
                    kernel_regularizer=self.kernel_regularizer,
                    bias_regularizer=self.bias_regularizer,
                    name=f'{strat}_pooling'
                )
            elif strat == 'weighted':
                self.learnable_components[strat] = WeightedPooling(
                    max_seq_len=self.weighted_max_seq_len,
                    dropout_rate=self.attention_dropout_rate,
                    temperature=self.temperature,
                    initializer='ones',
                    regularizer=self.kernel_regularizer,
                    probability_type=self.weighted_probability_type,
                    name='weighted_pooling'
                )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the layer and all learnable sub-layers.

        Args:
            input_shape: Shape tuple of the input tensor.
        """
        # CRITICAL: Explicitly build all learnable components
        for component in self.learnable_components.values():
            component.build(input_shape)

        # Create aggregation weights for weighted sum
        if len(self.strategy) > 1 and self.aggregation_method == 'weighted_sum':
            self.aggregation_weights = self.add_weight(
                name='aggregation_weights',
                shape=(len(self.strategy),),
                initializer='ones',
                regularizer=self.kernel_regularizer,
                trainable=True
            )

        super().build(input_shape)

    def _apply_mask_and_exclusions(
        self,
        inputs: keras.KerasTensor,
        mask: Optional[keras.KerasTensor] = None
    ) -> Tuple[keras.KerasTensor, Optional[keras.KerasTensor]]:
        """Fold ``exclude_positions`` into the keep-mask.

        This is the SINGLE place where the caller's keep-mask and the caller's
        ``exclude_positions`` are combined into ONE keep predicate. It does not
        touch ``inputs`` at all (the returned tensor is the input unchanged);
        the name is historical.

        :param inputs: Input sequence ``(batch, seq_len, hidden_dim)``, returned
            unchanged.
        :param mask: Optional keep-mask ``(batch, seq_len)``, 1/True = keep.
        :return: ``(inputs, combined_mask)``. ``combined_mask`` is ``None``
            exactly when ``mask`` is ``None`` AND ``exclude_positions`` is
            empty — the condition every caller's no-mask fast path keys on.
        """
        if self.exclude_positions:
            seq_len = keras.ops.shape(inputs)[1]
            if mask is None:
                mask = keras.ops.ones((keras.ops.shape(inputs)[0], seq_len))

            # DECISION plan-2026-07-31T210633-b63a35aa/D-005: no `pos < seq_len`
            # Python guard. `indices != pos` is already a no-op for an
            # out-of-range `pos`, so the guard was redundant AND was a graph
            # trap: under a symbolic `seq_len` it is an `if` on a traced tensor,
            # which AutoGraph rewrites into a `tf.cond` (or raises). Positional
            # modes now reach this method, and they are required to be
            # symbolic-length-safe. Do NOT reinstate the guard.
            indices = keras.ops.arange(seq_len)
            for pos in self.exclude_positions:
                exclusion = keras.ops.cast(indices != pos, mask.dtype)
                mask = mask * exclusion

        return inputs, mask

    def _select_top_k(
        self,
        inputs: keras.KerasTensor,
        mask: Optional[keras.KerasTensor],
        seq_len: keras.KerasTensor
    ) -> Tuple[keras.KerasTensor, Optional[keras.KerasTensor]]:
        """Select the ``top_k`` highest-norm positions and report their validity.

        Shared by the ``top_k_mean`` and ``top_k_max`` branches, which must rank
        and exclude identically or the two strategies drift apart.

        :param inputs: Input sequence ``(batch, seq_len, hidden_dim)``.
        :param mask: Optional keep-mask ``(batch, seq_len)``, 1/True = keep, or
            ``None``.
        :param seq_len: Sequence length (a scalar tensor is fine; this path is
            graph-safe under a symbolic ``seq_len``).
        :return: ``(top_k_embeds, validity)`` where ``top_k_embeds`` is
            ``(batch, k, hidden_dim)`` gathered from the RAW ``inputs`` and
            ``validity`` is ``(batch, k)`` in ``inputs.dtype``, 1.0 for a
            selected position that is genuinely kept and 0.0 for one that is
            masked. ``validity`` is ``None`` exactly when ``mask is None`` and
            the sequence length is static, in which case the caller must
            aggregate over all ``k`` positions unconditionally — that path is
            bit-identical to the pre-F-24 code. Under an unknown length it
            also marks the padding positions as invalid (see the D-021 note
            in the body).
        """
        # DECISION plan-2026-07-31T132403-b3f540cb/D-002: masked positions are
        # excluded in TWO places, and BOTH are required or the leak persists.
        # (i) RANKING - a masked position's norm is forced to a very negative
        #     sentinel so it always sorts LAST. Real norms are sums of squares
        #     and therefore >= 0, so any negative sentinel is strictly below
        #     every kept position; `-1e4` is used because it is finite under
        #     float16 (`float16(-1e9)` is `-inf`).
        # (ii) AGGREGATION - `k` is a BATCH-GLOBAL scalar while the kept count is
        #     PER-ROW, so a row with fewer kept positions than `k` is still
        #     forced to select masked ones. Their validity is gathered at the
        #     SAME indices and used to exclude them from the reduction.
        # Do NOT "simplify" this by clamping `k` to the batch-wide minimum kept
        # count (`ops.min(ops.sum(mask, axis=1))`): it is graph-safe but makes
        # one row's answer depend on the OTHER rows in its batch, and throws
        # away capacity for every row above the minimum.
        # Do NOT drop (i) and keep only (ii) either: without the sentinel a
        # masked position can outrank a kept one whose embedding is near zero.
        if mask is not None:
            mask_expanded = keras.ops.expand_dims(keras.ops.cast(mask, inputs.dtype), -1)
            masked_inputs = inputs * mask_expanded
        else:
            masked_inputs = inputs

        # Superseded in part by plan-2026-10-14T062616-81938e81/D-203: the
        # ranking sentinel is mask_sentinel(compute_dtype), finite in float16
        # (-1e4) and -1e9 in float32; still below every norm (norms are >= 0).
        sentinel = mask_sentinel(self.compute_dtype)
        norms = keras.ops.sum(masked_inputs ** 2, axis=-1)
        if mask is not None:
            norms = keras.ops.where(
                keras.ops.cast(mask, "bool"), norms, keras.ops.cast(sentinel, norms.dtype)
            )

        if inputs.shape[1] is not None:
            k = keras.ops.minimum(self.top_k, seq_len)
            _, top_k_indices = keras.ops.top_k(norms, k=k)
            top_k_embeds = self._take_positions(inputs, top_k_indices)
            validity = None
            if mask is not None:
                validity = self._take_positions(
                    keras.ops.cast(mask, inputs.dtype), top_k_indices
                )
            return top_k_embeds, validity

        # DECISION plan-2026-10-13T035756-5dd4d94d/D-021: an UNKNOWN length
        # (a retrace, e.g. predict at a second length) pads `top_k` positions
        # so that `k` is the constant `self.top_k`. XLA on GPU refuses a
        # `top_k` whose `k` is `minimum(top_k, seq_len)` there. A padded
        # position ranks below every masked one (`-2e4` < the `-1e4` mask
        # sentinel, finite under float16) and is never valid, so it is
        # selected only when `seq_len < top_k`, and is then excluded by the
        # validity the caller already applies.
        # D-203: the pad value is twice the mask sentinel (-2e4 in float16 as
        # before), so a padded position still ranks below every masked one.
        pad = self.top_k
        padded = keras.ops.pad(inputs, [[0, 0], [0, pad], [0, 0]])
        padded_norms = keras.ops.pad(
            norms, [[0, 0], [0, pad]], constant_values=2.0 * sentinel
        )
        _, top_k_indices = keras.ops.top_k(padded_norms, k=self.top_k)
        top_k_embeds = self._take_positions(padded, top_k_indices)
        validity = keras.ops.cast(
            keras.ops.less(top_k_indices, keras.ops.cast(seq_len, 'int32')),
            inputs.dtype
        )
        if mask is not None:
            padded_mask = keras.ops.pad(
                keras.ops.cast(mask, inputs.dtype), [[0, 0], [0, pad]]
            )
            validity = validity * self._take_positions(padded_mask, top_k_indices)
        return top_k_embeds, validity

    def _positional_index(
        self,
        mask: keras.KerasTensor,
        seq_len: keras.KerasTensor,
        *,
        mode: str
    ) -> keras.KerasTensor:
        """Resolve the per-row index selected by a MASK-AWARE positional mode.

        Shared by the ``cls``/``first``, ``middle`` and ``last`` branches, which
        must agree on what "a position exists" means or the modes drift apart
        under the same keep predicate.

        :param mask: COMBINED keep-mask ``(batch, seq_len)``, 1/True = keep —
            the caller's mask and ``exclude_positions`` already folded together
            by :meth:`_apply_mask_and_exclusions`. Must NOT be ``None``: each
            caller keeps a separate no-keep-predicate fast path so the
            ``mask=None``-and-no-exclusions numerics stay bit-identical to the
            pre-F-25 code.
        :param seq_len: Sequence length. A scalar tensor is fine; this path is
            graph-safe and jit-safe under a symbolic ``seq_len``.
        :param mode: ``'first'`` (the first kept position), ``'middle'`` (the
            middle of the KEPT positions) or ``'last'`` (the last KEPT
            position).
        :return: ``(batch,)`` ``int32`` index, safe to feed to
            :meth:`_take_positions`. An EMPTY keep set yields index 0 — a
            DOCUMENTED DEGENERATION (the returned token is itself suppressed),
            not a rescue. This covers both routes into an empty set: a fully
            masked row, and an ``exclude_positions`` that removes every
            remaining kept position.
        :raises ValueError: If ``mode`` is not one of ``'first'``, ``'middle'``
            or ``'last'``.
        """
        # DECISION plan-2026-07-31T210633-b63a35aa/D-001: both modes resolve to
        # `where(keep-predicate, position, -1)` -> `max` -> `maximum(..., 0)`.
        # That shared shape is WHY one helper serves both; it is not a forced
        # unification of two unlike things.
        #
        # `middle` = the middle of the KEPT positions, NOT the geometric
        # midpoint of the padded sequence. The old `ops.shape(inputs)[1] // 2`
        # derived the index from the PADDED length inside a layer whose
        # contract is mask-awareness: under ORDINARY contiguous-prefix padding
        # it returned a PAD token in 19 of 42 measured (S, L) cells (exactly
        # when `L <= S // 2`). Do NOT "restore" a padded-length midpoint.
        #
        # `last` = the LAST KEPT index, NOT `sum(mask) - 1`. Those coincide for
        # a contiguous-prefix mask and for nothing else; with an interior gap
        # (e.g. keep = 110011) `sum(mask) - 1` is 3, which is MASKED, while the
        # last kept index is 5. Do NOT "simplify" back to a count.
        #
        # Do NOT use `ops.argmax` over a one-hot hit vector for `middle`: it
        # works, but it pins behaviour on argmax returning the FIRST maximum,
        # an unstated framework guarantee, and it does not share a shape with
        # `last`. Do NOT use `ops.tril`/`ops.triu` to build the prefix sums —
        # they are graph-mode traps on this stack.
        #
        # The `-1` sentinel is an INDEX, not a logit: it never reaches a
        # softmax and is compared only by integer `max`, so the fp16 concerns
        # that force `-1e4` elsewhere in this package do not apply here.
        # See decisions.md D-001.
        #
        # DECISION plan-2026-07-31T210633-b63a35aa/D-005: `first` was added here
        # rather than beside `inputs[:, 0, :]` so that ALL FOUR positional modes
        # resolve their index through ONE keep predicate. It is the MIRROR of
        # `last` (`where` -> `min` over a `seq_len` sentinel instead of `max`
        # over `-1`); the empty-set fallback needs an explicit `where` because
        # a `minimum(..., seq_len - 1)` clamp would return the LAST position
        # instead of the documented index 0. See decisions.md D-005.
        if mode not in ('first', 'middle', 'last'):
            raise ValueError(
                f"_positional_index: mode must be 'first', 'middle' or 'last', "
                f"got {mode!r}."
            )

        keep = keras.ops.cast(mask, 'bool')
        keep_int = keras.ops.cast(keep, 'int32')
        # `(batch, seq_len)` position grid, broadcast from `(1, seq_len)`.
        positions = keras.ops.zeros_like(keep_int) + keras.ops.expand_dims(
            keras.ops.arange(seq_len, dtype='int32'), 0
        )

        if mode == 'first':
            sentinel = keras.ops.cast(seq_len, 'int32')
            candidates = keras.ops.where(keep, positions, sentinel)
            index = keras.ops.min(candidates, axis=1)
            return keras.ops.where(
                keras.ops.equal(index, sentinel),
                keras.ops.zeros_like(index),
                index
            )

        if mode == 'middle':
            cum = keras.ops.cumsum(keep_int, axis=1)
            target = keras.ops.expand_dims(cum[:, -1] // 2 + 1, -1)
            candidates = keras.ops.where(
                keras.ops.logical_and(keep, cum <= target), positions, -1
            )
        else:
            candidates = keras.ops.where(keep, positions, -1)

        return keras.ops.maximum(keras.ops.max(candidates, axis=1), 0)

    @staticmethod
    def _take_positions(
        sequence: keras.KerasTensor,
        indices: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Gather ``sequence[b, indices[b, ...]]`` for every row ``b``.

        :param sequence: ``(batch, seq_len)`` or
            ``(batch, seq_len, hidden_dim)``.
        :param indices: ``(batch,)`` or ``(batch, k)`` ``int32`` positions
            along axis 1, each in ``[0, seq_len)``.
        :return: ``sequence`` gathered at ``indices``: ``(batch,)`` or
            ``(batch, k)``, followed by ``sequence``'s trailing axes, with the
            gathered values unchanged.
        """
        # DECISION plan-2026-10-13T035756-5dd4d94d/D-020: a flat-row `take`,
        # not `ops.take_along_axis`. On the TensorFlow backend
        # `take_along_axis` broadcasts through `tf.broadcast_dynamic_shape`,
        # and under XLA on GPU a retrace with an unknown sequence length
        # (predict at a second length) refuses it with "BroadcastArgs must be
        # a compile-time constant". The gather is exact, so the pooled values
        # are the same.
        seq_len = keras.ops.cast(keras.ops.shape(sequence)[1], indices.dtype)
        # Row b holds b + 1 after the cumsum, in every column.
        row = keras.ops.cumsum(keras.ops.ones_like(indices), axis=0) - 1
        tail = tuple(
            dim if dim is not None else keras.ops.shape(sequence)[axis]
            for axis, dim in enumerate(sequence.shape[2:], start=2)
        )
        flat = keras.ops.reshape(sequence, (-1,) + tail)
        return keras.ops.take(flat, row * seq_len + indices, axis=0)

    def _apply_single_strategy(
        self,
        strategy: str,
        inputs: keras.KerasTensor,
        mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply a single pooling strategy.

        Args:
            strategy: Name of the pooling strategy.
            inputs: Input sequence tensor.
            mask: Optional boolean mask.
            training: Whether in training mode.

        Returns:
            Pooled tensor.
        """
        batch_size = keras.ops.shape(inputs)[0]
        seq_len = keras.ops.shape(inputs)[1]

        # DECISION plan-2026-07-31T210633-b63a35aa/D-005: `exclude_positions` is
        # HONOURED by the four positional modes. The old gate listed all four
        # alongside `none`/`flatten` and skipped `_apply_mask_and_exclusions`
        # entirely, which made `exclude_positions` a measured `0.000e+00` NO-OP
        # for `cls`/`first`/`last`/`middle` — a silently inert public config key.
        #
        # `none`/`flatten` remain excluded: they return the sequence itself, so
        # there is no index to move and no reduction to exclude a position from.
        #
        # `cls`/`first` fold in the exclusions but NOT the caller's mask
        # (`_apply_mask_and_exclusions(inputs, None)`). The two inputs are not
        # interchangeable: a keep-MASK is inferred padding and does not outrank
        # "give me index 0", while `exclude_positions` is an EXPLICIT caller
        # instruction and does. `test_cls_and_first_return_index_zero_regardless
        # _of_mask` pins the mask half; do NOT pass `mask` here.
        #
        # Do NOT implement this by ZEROING `inputs`: that would change
        # `none`/`flatten`, and would make `cls` return a zero VECTOR instead of
        # a different INDEX. The exclusions must reach `_positional_index` as an
        # additional keep TERM. See decisions.md D-005.
        if strategy in ['cls', 'first']:
            _, keep = self._apply_mask_and_exclusions(inputs, None)
            if keep is None:
                # No exclusions: bit-identical to the pre-H-02 code.
                return inputs[:, 0, :]
            selected = self._positional_index(keep, seq_len, mode='first')
            return self._take_positions(inputs, selected)

        if strategy not in ['none', 'flatten']:
            inputs, mask = self._apply_mask_and_exclusions(inputs, mask)

        if strategy in ['last', 'middle']:
            if mask is None:
                # No keep-predicate FAST PATH (no mask AND no exclusions), kept
                # separate so those numerics stay bit-identical to the pre-F-25
                # code (I1_UNMASKED_GOLDEN).
                if strategy == 'last':
                    return inputs[:, -1, :]
                return inputs[:, seq_len // 2, :]

            selected = self._positional_index(mask, seq_len, mode=strategy)
            return self._take_positions(inputs, selected)

        # Statistical strategies
        elif strategy == 'mean':
            if mask is not None:
                mask_expanded = keras.ops.expand_dims(keras.ops.cast(mask, inputs.dtype), -1)
                masked_inputs = inputs * mask_expanded
                sum_pooled = keras.ops.sum(masked_inputs, axis=1)
                lengths = keras.ops.sum(mask_expanded, axis=1)
                lengths = keras.ops.maximum(lengths, 1.0)
                return sum_pooled / lengths
            else:
                return keras.ops.mean(inputs, axis=1)

        elif strategy == 'max':
            if mask is not None:
                # DECISION plan-2026-08-31T134711-6271592d/D-007
                # This is a REDUCTION, not a softmax: it cannot route through
                # `attention.common.apply_attention_mask` (an additive softmax
                # bias with a rescue). SELECT the sentinel instead of adding
                # it -- `+ (1 - m) * -1e9` is `0 * -inf = NaN` under fp16.
                keep = keras.ops.expand_dims(keras.ops.cast(mask, "bool"), -1)
                sentinel = keras.ops.cast(
                    mask_sentinel(self.compute_dtype), inputs.dtype
                )
                masked_inputs = keras.ops.where(keep, inputs, sentinel)
                return keras.ops.max(masked_inputs, axis=1)
            else:
                return keras.ops.max(inputs, axis=1)

        elif strategy == 'min':
            if mask is not None:
                # DECISION plan-2026-08-31T134711-6271592d/D-007
                # The MIRROR of `max` above, and the sign is the whole point:
                # a `min` reduction needs the sentinel ABOVE every real value,
                # so `mask_sentinel` (negative by contract) is NEGATED. Getting
                # this backwards inverts the pooling while every shape and
                # finiteness assertion still passes.
                keep = keras.ops.expand_dims(keras.ops.cast(mask, "bool"), -1)
                sentinel = keras.ops.cast(
                    -mask_sentinel(self.compute_dtype), inputs.dtype
                )
                masked_inputs = keras.ops.where(keep, inputs, sentinel)
                return keras.ops.min(masked_inputs, axis=1)
            else:
                return keras.ops.min(inputs, axis=1)

        elif strategy == 'sum':
            if mask is not None:
                mask_expanded = keras.ops.expand_dims(keras.ops.cast(mask, inputs.dtype), -1)
                masked_inputs = inputs * mask_expanded
                return keras.ops.sum(masked_inputs, axis=1)
            else:
                return keras.ops.sum(inputs, axis=1)

        # Combined statistical strategies
        elif strategy == 'mean_max':
            mean_pool = self._apply_single_strategy('mean', inputs, mask, training)
            max_pool = self._apply_single_strategy('max', inputs, mask, training)
            return keras.ops.concatenate([mean_pool, max_pool], axis=-1)

        elif strategy == 'mean_std':
            mean_pool = self._apply_single_strategy('mean', inputs, mask, training)
            # DECISION plan-2026-10-14T062616-81938e81/D-203: one floor for
            # both paths, sqrt(maximum(variance, floor)), with the variance in
            # the accumulation dtype. The masked path added a literal 1e-6
            # (subnormal in float16) and the unmasked ops.std had no floor, so
            # a constant sequence gave std 0.001 masked and 0.0 unmasked, with
            # a NaN gradient unmasked. Population variance (ddof 0) in both.
            accum = accumulation_dtype(self.compute_dtype)
            values = keras.ops.cast(inputs, accum)
            if mask is not None:
                mask_expanded = keras.ops.expand_dims(keras.ops.cast(mask, accum), -1)
                masked_inputs = values * mask_expanded
                variance = keras.ops.sum(
                    (masked_inputs - keras.ops.expand_dims(
                        keras.ops.cast(mean_pool, accum), 1)) ** 2 * mask_expanded,
                    axis=1
                )
                lengths = keras.ops.sum(mask_expanded, axis=1)
                lengths = keras.ops.maximum(lengths, 1.0)
                variance = variance / lengths
            else:
                variance = keras.ops.var(values, axis=1)
            std_pool = keras.ops.sqrt(
                keras.ops.maximum(variance, stability_floor(accum, 1e-6))
            )
            std_pool = keras.ops.cast(std_pool, inputs.dtype)
            return keras.ops.concatenate([mean_pool, std_pool], axis=-1)

        elif strategy == 'mean_max_min':
            mean_pool = self._apply_single_strategy('mean', inputs, mask, training)
            max_pool = self._apply_single_strategy('max', inputs, mask, training)
            min_pool = self._apply_single_strategy('min', inputs, mask, training)
            return keras.ops.concatenate([mean_pool, max_pool, min_pool], axis=-1)

        # Learnable strategies
        elif strategy in ['attention', 'multi_head_attention']:
            return self.learnable_components[strategy](
                inputs, mask=mask, training=training
            )

        elif strategy == 'weighted':
            return self.learnable_components[strategy](
                inputs, mask=mask, training=training
            )

        # Top-k strategies
        elif strategy == 'top_k_mean':
            top_k_embeds, validity = self._select_top_k(inputs, mask, seq_len)
            if validity is None:
                return keras.ops.mean(top_k_embeds, axis=1)
            # Divide by the number of VALID selected positions, never by `k`.
            # A fully-masked row floors the denominator at 1 and returns zeros
            # rather than dividing by zero; it is deliberately NOT rescued.
            validity_expanded = keras.ops.expand_dims(validity, -1)
            valid_sum = keras.ops.sum(top_k_embeds * validity_expanded, axis=1)
            valid_count = keras.ops.maximum(
                keras.ops.sum(validity_expanded, axis=1),
                keras.ops.cast(1.0, top_k_embeds.dtype)
            )
            return valid_sum / valid_count

        elif strategy == 'top_k_max':
            top_k_embeds, validity = self._select_top_k(inputs, mask, seq_len)
            if validity is None:
                return keras.ops.max(top_k_embeds, axis=1)
            # Bias the INVALID SELECTED embeddings below every real value before
            # the max, in the `ops.where` SELECTION form: the additive
            # `+ (1 - mask) * -1e9` is `0 * -inf = NaN` once `-1e9` overflows
            # to `-inf` under `mixed_float16`. Same sentinel as the `max`
            # strategy (`utils.dtype_policy.mask_sentinel`, D-203), pinned by
            # `test_fully_masked_row_is_finite_and_documented`.
            # A fully-masked row therefore returns the sentinel itself; it is
            # deliberately NOT rescued (the `max` strategy likewise returns its
            # own sentinel in the same situation).
            validity_expanded = keras.ops.expand_dims(validity, -1)
            biased = keras.ops.where(
                keras.ops.cast(validity_expanded, "bool"),
                top_k_embeds,
                keras.ops.cast(mask_sentinel(self.compute_dtype), top_k_embeds.dtype)
            )
            return keras.ops.max(biased, axis=1)

        # Special strategies. DECISION plan-2026-10-14T062616-81938e81/D-203:
        # with a mask, 'none' and 'flatten' return the padded positions as
        # zeros, so padding never reaches a pooled output (GUIDE 10.1). They
        # still ignore exclude_positions (D-005). Select with ops.where, not a
        # multiply: a NaN or inf in a padded position must not survive.
        elif strategy in ('none', 'flatten'):
            if mask is not None:
                keep = keras.ops.expand_dims(keras.ops.cast(mask, 'bool'), -1)
                inputs = keras.ops.where(
                    keep, inputs, keras.ops.zeros_like(inputs)
                )
            if strategy == 'none':
                return inputs
            return keras.ops.reshape(inputs, (batch_size, -1))

        else:
            raise ValueError(f"Unknown pooling strategy: {strategy}")

    def call(
        self,
        inputs: keras.KerasTensor,
        mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply the configured pooling strategies.

        Args:
            inputs: Input tensor ``(batch, seq_len, hidden_dim)``.
            mask: Optional boolean mask ``(batch, seq_len)``, 1/True = keep.
                Every strategy reads it. ``'none'`` and ``'flatten'`` return
                each masked position as zeros, so padding content never
                reaches their output.
            training: Whether in training mode.

        Returns:
            Pooled features tensor.
        """
        # Apply each strategy
        outputs = []
        for strat in self.strategy:
            output = self._apply_single_strategy(strat, inputs, mask, training)
            outputs.append(output)

        # Return single output if only one strategy
        if len(outputs) == 1:
            return outputs[0]

        # Handle different aggregation methods ('none' never reaches here:
        # check_strategy_config refuses it in a list)
        if self.aggregation_method == 'concat':
            return keras.ops.concatenate(outputs, axis=-1)

        elif self.aggregation_method == 'add':
            result = outputs[0]
            for output in outputs[1:]:
                result = result + output
            return result

        elif self.aggregation_method == 'multiply':
            result = outputs[0]
            for output in outputs[1:]:
                result = result * output
            return result

        elif self.aggregation_method == 'weighted_sum':
            weights = keras.ops.softmax(self.aggregation_weights)
            result = outputs[0] * weights[0]
            for i, output in enumerate(outputs[1:], 1):
                result = result + output * weights[i]
            return result

        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")

    def compute_output_shape(
        self,
        input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Compute output shape based on pooling strategy.

        Args:
            input_shape: Shape tuple of the input.

        Returns:
            Output shape tuple.
        """
        if self.strategy == ['none']:
            return tuple(input_shape)
        widths = [
            _strategy_width(s, input_shape[1], input_shape[-1])
            for s in self.strategy
        ]
        if len(widths) == 1 or self.aggregation_method != 'concat':
            # Non-concat aggregation: every width is equal (checked in __init__).
            return (input_shape[0], widths[0])
        return (input_shape[0], None if None in widths else sum(widths))

    def get_config(self) -> Dict[str, Any]:
        """Return layer configuration for serialization.

        Returns:
            Dictionary containing all constructor parameters.
        """
        config = super().get_config()
        config.update({
            # As given: a string stays a string (D-123 item d). A list comes
            # back as a plain list (Keras tracks the attribute as TrackedList).
            'strategy': (
                self._strategy_arg if isinstance(self._strategy_arg, str)
                else list(self._strategy_arg)),
            'exclude_positions': self.exclude_positions,
            'aggregation_method': self.aggregation_method,
            'attention_hidden_dim': self.attention_hidden_dim,
            'attention_num_heads': self.attention_num_heads,
            'attention_dropout_rate': self.attention_dropout_rate,
            'weighted_max_seq_len': self.weighted_max_seq_len,
            'top_k': self.top_k,
            'temperature': self.temperature,
            'use_bias': self.use_bias,
            'kernel_initializer':(
                keras.initializers.serialize(self.kernel_initializer)
                if isinstance(self.kernel_initializer, keras.initializers.Initializer)
                else self.kernel_initializer),
            'bias_initializer':(
                keras.initializers.serialize(self.bias_initializer)
                if isinstance(self.bias_initializer, keras.initializers.Initializer)
                else self.bias_initializer),
            'kernel_regularizer':keras.regularizers.serialize(self.kernel_regularizer),
            'bias_regularizer':keras.regularizers.serialize(self.bias_regularizer),
            'weighted_probability_type': self.weighted_probability_type,
        })
        return config

# ---------------------------------------------------------------------