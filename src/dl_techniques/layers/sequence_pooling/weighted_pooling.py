"""
Learnable position-weighted pooling layer for sequence data.

This module provides :class:`WeightedPooling`, a learnable pooling layer that
collapses a sequence of token vectors ``(batch, seq_len, embed_dim)`` into a
single summary vector ``(batch, embed_dim)`` using per-position learnable
weights.

A scalar learnable weight is assigned to each position up to ``max_seq_len``.
At inference the weights for the current sequence length are normalised to
probabilities (softmax by default, a square-root simplex on request) and used to
compute a weighted sum. Unlike attention pooling these weights are
content-independent: they capture positional importance patterns rather than
input-dependent relevance, providing a middle ground between simple mean
pooling and full attention pooling.
"""

import keras
from typing import Optional, Union, Tuple, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.probability_output import (
    add_free_weight,
    free_weight_normalizer,
)
from dl_techniques.utils.dtype_policy import mask_sentinel
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.validation import positive_float, positive_int

# ---------------------------------------------------------------------


def check_square_root_settings(
    owner: str,
    *,
    type_argument: str,
    temperature: float,
    regularizer: Optional[keras.regularizers.Regularizer],
    regularizer_argument: str,
) -> None:
    """Refuse the two settings that square-root position weights cannot take.

    Interface contract (callers: ``WeightedPooling.__init__``, ``SequencePooling.__init__``
    and the factory's validator, each with the names its own caller typed).
    Call it only when a ``WeightedPooling`` will run with
    ``'square_root_simplex'``; under ``'softmax'`` both settings are valid.

    Args:
        owner: Class name that opens the message.
        type_argument: What that class calls ``probability_type``.
        temperature: The temperature of the pooler, already checked positive.
        regularizer: The regularizer of the position weights, resolved or not, or None.
        regularizer_argument: What that class calls ``regularizer``.

    Raises:
        ValueError: If ``temperature`` is not 1.0 or ``regularizer`` is not None.
    """
    if temperature != 1.0:
        raise ValueError(
            f"{owner}: temperature={temperature} is not supported with "
            f"{type_argument}='square_root_simplex'. The square-root coordinates "
            f"keep their gradient property only at temperature 1. Leave "
            f"temperature at 1.0 or pass {type_argument}='softmax'."
        )
    if regularizer is not None:
        raise ValueError(
            f"{owner}: {regularizer_argument} is not supported with "
            f"{type_argument}='square_root_simplex'. The coordinates are held on a "
            f"sphere of fixed radius, where an L2 penalty on them is a constant. "
            f"Pass {regularizer_argument}=None or {type_argument}='softmax'."
        )

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.sequence_pooling.weighted_pooling")
class WeightedPooling(keras.layers.Layer):
    """Learnable position-weighted pooling for sequences.

    A scalar learnable weight is assigned to each position up to
    ``max_seq_len``. At inference the weights for the current sequence
    length are normalised to probabilities and used to compute a weighted sum,
    producing a fixed-size vector. Unlike attention pooling these weights
    are content-independent: they capture positional importance patterns
    rather than input-dependent relevance.

    **Architecture Overview:**

    .. code-block:: text

        ┌──────────────────────────────────┐
        │  Input [B, seq_len, embed_dim]   │
        └──────────────┬───────────────────┘
                       │
                       ▼
        ┌──────────────────────────────────┐
        │  w = position_weights[:seq_len]  │
        │  softmax(w / temperature)        │
        │  or w**2 / sum(w**2)             │
        └──────────────┬───────────────────┘
                       │
                       ▼
        ┌──────────────────────────────────┐
        │  Weighted sum over sequence      │
        │  → Output [B, embed_dim]         │
        └──────────────────────────────────┘

    ``probability_type`` picks how the position weights become probabilities:

    - ``'softmax'`` (default): the weight holds logits, read as
      ``softmax(w[:seq_len] / temperature)``.
    - ``'square_root_simplex'``: the weight holds coordinates ``u``, read as
      ``u**2 / sum(u**2)`` over the kept positions of ``u[:seq_len]``. It starts
      at the probabilities softmax would start at, and the whole vector of
      ``max_seq_len`` coordinates is held on a sphere of radius
      ``coordinate_radius``. ``temperature`` must be 1.0 and ``regularizer``
      must be None.

    The square root is opt-in: it was faster at one sequence length and slower
    across two. Both measurements trained only the position weights with Adam,
    1500 steps on one sparse target, then counted the steps to come within a
    total variation of 0.05 of a new one (median of 5 seeds, each type at its
    best learning rate):

    - One length, 512: the square root recovered 3x faster, 20 steps against 60
      for softmax.
    - One vector shared by two lengths, the first target at length 512 beyond
      position 64 and the new one at length 64: the square root recovered about
      4x slower, 130 steps against 30. Its sphere is over the whole vector,
      including the coordinates a short input never reads.

    A sequence longer than ``max_seq_len`` has no weights for its tail. With a
    static length (every eager call, and a functional model built for a fixed
    length) ``call`` raises a ``ValueError`` naming ``max_seq_len``. With an
    unknown length no assert is traced: the run reaches a longer input and the
    backend refuses the broadcast (``Incompatible shapes``). Nothing is
    truncated silently.

    Args:
        max_seq_len: Maximum sequence length for weight allocation.
        dropout_rate: Dropout rate applied to normalised weights.
        temperature: Temperature for weight softmax. Must be 1.0 with
            ``'square_root_simplex'``.
        initializer: Initializer for position weights. It gives the logits
            under both probability types.
        regularizer: Optional regularizer for weights. Must be None with
            ``'square_root_simplex'``.
        probability_type: ``'softmax'`` or ``'square_root_simplex'``; any other
            value is refused.
        coordinate_radius: Radius of the sphere that holds the coordinates of
            ``'square_root_simplex'``. Finite and positive, and 2.0 under
            ``'softmax'``, which does not read it.
    """

    def __init__(
        self,
        max_seq_len: int = 512,
        dropout_rate: float = 0.0,
        temperature: float = 1.0,
        initializer: Union[str, keras.initializers.Initializer] = 'ones',
        regularizer: Optional[keras.regularizers.Regularizer] = None,
        probability_type: str = 'softmax',
        coordinate_radius: float = 2.0,
        **kwargs: Any
    ) -> None:
        """Initialise the weighted pooling layer."""
        super().__init__(**kwargs)

        # Store all configuration (checked here, not first at call time)
        self.max_seq_len = positive_int(max_seq_len, 'max_seq_len', 'WeightedPooling')
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError(
                f"WeightedPooling: dropout_rate must be in [0, 1), got {dropout_rate!r}"
            )
        self.dropout_rate = dropout_rate
        self.temperature = positive_float(temperature, 'temperature', 'WeightedPooling')
        self.initializer = keras.initializers.get(initializer)
        self.regularizer = keras.regularizers.get(regularizer) if regularizer else None

        (
            self.probability_type,
            self.coordinate_radius,
            self.position_normalizer,
        ) = free_weight_normalizer(
            self, probability_type, coordinate_radius, name='position_normalizer'
        )
        if self.probability_type == 'square_root_simplex':
            check_square_root_settings(
                'WeightedPooling',
                type_argument='probability_type',
                temperature=self.temperature,
                regularizer=self.regularizer,
                regularizer_argument='regularizer',
            )

        # Create dropout layer in __init__
        if self.dropout_rate > 0:
            self.dropout = keras.layers.Dropout(self.dropout_rate)
        else:
            self.dropout = None

    def _check_length(self, seq_len: Optional[int]) -> None:
        """Raise if a static ``seq_len`` exceeds ``max_seq_len``.

        Called from ``build`` (a functional model infers shapes without
        running ``call``) and from ``call`` (an already-built layer meeting a
        longer input). A ``None`` length passes; see the class docstring.
        """
        if seq_len is not None and seq_len > self.max_seq_len:
            raise ValueError(
                f"WeightedPooling: the sequence length {seq_len} is longer "
                f"than max_seq_len={self.max_seq_len}; there is one position "
                f"weight per position up to max_seq_len."
            )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build learnable position weights.

        Args:
            input_shape: Shape tuple of the input tensor.

        Raises:
            ValueError: If the static sequence length exceeds ``max_seq_len``.
        """
        self._check_length(input_shape[1])
        # Create learnable position weights: logits, or square-root coordinates
        self.position_weights = add_free_weight(
            self,
            name='position_weights',
            shape=(self.max_seq_len,),
            initializer=self.initializer,
            probability_type=self.probability_type,
            coordinate_radius=self.coordinate_radius,
            regularizer=self.regularizer,
        )
        self.position_normalizer.build(self.position_weights.shape)

        # Build dropout if exists
        if self.dropout is not None:
            # Dropout expects shape (batch, seq_len)
            dropout_shape = (input_shape[0], input_shape[1])
            self.dropout.build(dropout_shape)

        super().build(input_shape)

    def call(
        self,
        inputs: keras.KerasTensor,
        mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply position-weighted pooling.

        Args:
            inputs: Input sequence ``(batch, seq_len, embed_dim)``.
            mask: Optional boolean mask ``(batch, seq_len)``, 1/True = keep.
                A masked position contributes EXACTLY zero to the output.
                A fully-masked row is not rescued: under softmax every logit
                becomes the same sentinel, and the square-root map answers an
                emptied row with ``1 / seq_len``, so under both types the
                weights are uniform and the result is the plain mean over the
                sequence (finite, never NaN). The sibling ``AttentionPooling``
                behaves the same way.
            training: Whether in training mode.

        Returns:
            Pooled output ``(batch, embed_dim)``.
        """
        self._check_length(inputs.shape[1])
        seq_len = keras.ops.shape(inputs)[1]
        square_root = self.probability_type == 'square_root_simplex'

        # Get weights for current sequence length
        weights = self.position_weights[:seq_len]
        if not square_root:
            weights = weights / self.temperature
        logit_mask = None

        # Apply mask if provided
        if mask is not None:
            # DECISION plan-2026-07-31T132403-b3f540cb/D-002: mask the softmax
            # LOGITS with `ops.where` and the finite, fp16-representable `-1e4`
            # sentinel, after broadcasting the shared position weights to
            # (batch, seq_len).
            # Do NOT revert to `weights * cast(mask, dtype)` before the softmax:
            # that sends a masked position in as logit 0, and `softmax(0)`
            # among finite logits is NOT zero, so the masked token keeps real
            # weight in the weighted sum (measured leak 1.129423e+00 where 0.0
            # is required - finding F-24).
            # Do NOT use `-1e9` (the `layers/attention/common.py` value):
            # `float16(-1e9)` is `-inf`, and Do NOT use the additive form
            # `weights + (1 - mask) * bias` either - `0 * -inf` is NaN under
            # `mixed_float16`. The `ops.where` + `-1e4` shape mirrors the
            # in-package precedent in `attention_pooling.py`
            # (`# DECISION plan-2026-07-15T114613-5add9baa/D-001`).
            # The broadcast is load-bearing: `position_weights` is ONE vector
            # shared by the whole batch, while the mask is per-batch-row.
            # Superseded in part by plan-2026-10-14T062616-81938e81/D-203: the
            # sentinel is now mask_sentinel(compute_dtype) (-1e4 in float16 as
            # before, -1e9 in float32), so kept logits below -1e4 no longer
            # lose to a masked position in float32.
            weights = keras.ops.broadcast_to(weights, keras.ops.shape(mask))
            keep = keras.ops.cast(mask, "bool")
            if square_root:
                # DECISION plan-2026-12-17T024929-19412a61/D-004
                # Coordinates are masked through `logit_mask`, logits through the sentinel, and
                # the two do not swap. Do NOT give the coordinates the sentinel: the map squares
                # its input, so -1e9 is the LARGEST coordinate and a masked position takes the
                # whole weight. Do NOT give the softmax logits `logit_mask`:
                # `keras.layers.Softmax` masks by ADDING -1e9, logits spread wider than the
                # rounding step there survive it, and a fully masked row stops being the plain
                # mean. See decisions.md D-004.
                logit_mask = keep
            else:
                neg = keras.ops.cast(mask_sentinel(self.compute_dtype), weights.dtype)
                weights = keras.ops.where(keep, weights, neg)

        # Normalize weights. The square-root normalizer works in the variable
        # dtype and returns it.
        if square_root:
            weights = keras.ops.cast(
                self.position_normalizer(weights, logit_mask=logit_mask),
                self.compute_dtype,
            )
        else:
            weights = self.position_normalizer(weights)

        # Apply dropout
        if self.dropout is not None:
            weights = self.dropout(weights, training=training)

        # Compute weighted sum
        weights_expanded = keras.ops.expand_dims(weights, -1)
        weighted_sum = keras.ops.sum(inputs * weights_expanded, axis=1)

        return weighted_sum

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Compute output shape.

        Args:
            input_shape: Shape tuple of the input.

        Returns:
            Output shape tuple.
        """
        return (input_shape[0], input_shape[-1])

    def get_config(self) -> Dict[str, Any]:
        """Return configuration for serialization.

        Returns:
            Dictionary containing all constructor parameters.
        """
        config = super().get_config()
        config.update({
            'max_seq_len': self.max_seq_len,
            'dropout_rate': self.dropout_rate,
            'temperature': self.temperature,
            'initializer': keras.initializers.serialize(self.initializer),
            'regularizer': keras.regularizers.serialize(self.regularizer),
            'probability_type': self.probability_type,
            'coordinate_radius': self.coordinate_radius,
        })
        return config

# ---------------------------------------------------------------------
