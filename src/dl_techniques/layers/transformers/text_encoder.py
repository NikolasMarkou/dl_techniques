"""
A configurable Transformer text encoder, built by :class:`TextEncoder`.

The layer follows the standard encoder side of the Transformer: every token
attends to every other token, with no causal mask, so each position's output
mixes information from the whole sequence. What differs from a fixed
BERT-style encoder is that embedding type, positional encoding, attention
type, normalization type and position, and FFN type are all constructor
arguments routed through factory components, so one class covers
architectures from classic BERT to a modern RoPE + SwiGLU stack.

Positional encoding includes Rotary Position Embeddings (RoPE), which rotate
the query and key vectors by their absolute position so that a query-key dot
product depends only on their relative position. Note: `positional_type`
values `'rope'`/`'dual_rope'` are validated but not wired into this encoder's
factory attention layers and raise `NotImplementedError` at construction;
use `'learned'` or `'sincos'` for a working model.

References:
    - Vaswani et al., 2017. Attention Is All You Need.
    - Devlin et al., 2018. BERT: Pre-training of Deep Bidirectional
      Transformers for Language Understanding.
    - Su et al., 2021. RoFormer: Enhanced Transformer with Rotary Position
      Embedding.
    - Zhang & Sennrich, 2019. Root Mean Square Layer Normalization.
    - Shazeer, 2020. GLU Variants Improve Transformer.
"""

import keras
from typing import Optional, Union, Tuple, Dict, Any, Literal, Callable, List, get_args

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from ..embedding import create_embedding_layer
from ..sequence_pooling import SequencePooling, PoolingStrategy
from ..norms import create_normalization_layer, NormalizationType
from .transformer import (
    TransformerLayer, AttentionType, NormalizationPositionType, FFNType, geo_block_depth,
)
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.activations.common import resolve_activation, serialize_activation

#: Pooling modes that own weights: only the one built at construction exists.
_LEARNABLE_POOLING_MODES = frozenset({'attention', 'multi_head_attention', 'weighted'})

# ---------------------------------------------------------------------
# Type definitions for enhanced type safety
# ---------------------------------------------------------------------

# F-11: 'shared' is NOT a member -- it was dead code (an alias of 'learned' with
# no tying mechanism) and is now rejected in __init__. See the raise there.
EmbeddingType = Literal['learned', 'factorized']
PositionalType = Literal['learned', 'rope', 'dual_rope', 'sincos']

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.transformers.text_encoder")
class TextEncoder(keras.layers.Layer):
    """
    General-purpose configurable text encoder using factory-based components.

    Constructs a bidirectional Transformer encoder stack with configurable
    word embeddings, positional encodings, attention, normalization, FFN,
    and output pooling. Factory patterns allow replicating architectures
    from classic BERT to modern RoPE + SwiGLU variants.

    Architecture:

    .. code-block:: text

        ┌──────────────────────────────────────────┐
        │  Input Token IDs (B, seq_len)            │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  Word Embedding (learned/factorized)     │
        │  + Token Type Embedding (optional)       │
        │  + Positional Encoding                   │
        │  + [CLS token] (optional)                │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  Embed Norm ─► Embed Dropout             │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  TransformerLayer x depth                │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  [Final Normalization] (pre-norm only)   │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  SequencePooling (cls/mean/max/none)     │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  Output Features                         │
        └──────────────────────────────────────────┘

    :param vocab_size: Vocabulary size.
    :type vocab_size: int
    :param embed_dim: Token embedding dimension.
    :type embed_dim: int
    :param depth: Number of transformer layers. Default: 12.
    :type depth: int
    :param num_heads: Number of attention heads. Default: 12.
    :type num_heads: int
    :param mlp_ratio: MLP expansion ratio. Default: 4.0.
    :type mlp_ratio: float
    :param max_seq_len: Maximum sequence length. Default: 512.
    :type max_seq_len: int
    :param embedding_type: Word embedding strategy, ``'learned'`` or
        ``'factorized'``. Default: ``'learned'``. ``'shared'`` (a tied
        input/output embedding) is REJECTED: this layer has no output
        projection to tie to -- do the tying in the model that owns one.
    :type embedding_type: EmbeddingType
    :param positional_type: Positional encoding strategy. Default: ``'learned'``.
    :type positional_type: PositionalType
    :param attention_type: Attention mechanism type. Default: ``'multi_head'``.
    :type attention_type: AttentionType
    :param normalization_type: Normalization type. Default: ``'layer_norm'``.
    :type normalization_type: NormalizationType
    :param normalization_position: ``'pre'`` or ``'post'``. Default: ``'post'``.
    :type normalization_position: NormalizationPositionType
    :param ffn_type: FFN architecture type. Default: ``'mlp'``.
    :type ffn_type: FFNType
    :param use_token_type_embedding: Add BERT-style segment embeddings.
    :type use_token_type_embedding: bool
    :param type_vocab_size: Token type vocabulary size. Default: 2.
    :type type_vocab_size: int
    :param use_cls_token: Prepend a learnable CLS token.
    :type use_cls_token: bool
    :param output_mode: Pooling strategy for output features.
    :type output_mode: PoolingStrategy
    :param dropout_rate: General dropout rate. Default: 0.1.
    :type dropout_rate: float
    :param attention_dropout_rate: Attention dropout. Default: 0.1.
    :type attention_dropout_rate: float
    :param embed_dropout_rate: Embedding dropout. Default: 0.1.
    :type embed_dropout_rate: float
    :param stochastic_depth_rate: Drop-path rate. Default: 0.0.
    :type stochastic_depth_rate: float
    :param activation: FFN activation. Default: ``'gelu'``.
    :type activation: Union[str, Callable]
    :param use_bias: Whether layers use bias. Default: True.
    :type use_bias: bool
    :param kernel_initializer: Kernel weight initializer.
    :type kernel_initializer: Union[str, initializers.Initializer]
    :param bias_initializer: Bias weight initializer.
    :type bias_initializer: Union[str, initializers.Initializer]
    :param kernel_regularizer: Kernel weight regularizer.
    :type kernel_regularizer: Optional[regularizers.Regularizer]
    :param bias_regularizer: Bias weight regularizer.
    :type bias_regularizer: Optional[regularizers.Regularizer]
    :param initializer_range: Std-dev for weight initialization. Default: 0.02.
    :type initializer_range: float
    :param layer_norm_eps: Normalization epsilon. Default: 1e-12.
    :type layer_norm_eps: float
    :param rope_theta: RoPE theta parameter. Default: 10000.0.
    :type rope_theta: float
    :param rope_percentage: Fraction of dims for RoPE. Default: 1.0.
    :type rope_percentage: float
    :param attention_args: Custom attention layer arguments.
    :type attention_args: Optional[Dict[str, Any]]
    :param norm_args: Custom normalization layer arguments.
    :type norm_args: Optional[Dict[str, Any]]
    :param ffn_args: Custom FFN layer arguments.
    :type ffn_args: Optional[Dict[str, Any]]
    :param embedding_args: Custom embedding layer arguments.
    :type embedding_args: Optional[Dict[str, Any]]
    :param kwargs: Additional keyword arguments for the base Layer.
    :type kwargs: Any

    :raises ValueError: If dimension parameters are invalid, or if
        ``embedding_type`` is not one of ``'learned'`` / ``'factorized'``.
    """

    def __init__(
            self,
            vocab_size: int,
            embed_dim: int,
            depth: int = 12,
            num_heads: int = 12,
            mlp_ratio: float = 4.0,
            max_seq_len: int = 512,
            embedding_type: EmbeddingType = 'learned',
            positional_type: PositionalType = 'learned',
            attention_type: AttentionType = 'multi_head',
            normalization_type: NormalizationType = 'layer_norm',
            normalization_position: NormalizationPositionType = 'post',
            ffn_type: FFNType = 'mlp',
            use_token_type_embedding: bool = False,
            type_vocab_size: int = 2,
            use_cls_token: bool = False,
            output_mode: PoolingStrategy = 'none',
            dropout_rate: float = 0.1,
            attention_dropout_rate: float = 0.1,
            embed_dropout_rate: float = 0.1,
            stochastic_depth_rate: float = 0.0,
            activation: Union[str, Callable] = 'gelu',
            use_bias: bool = True,
            kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
            bias_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
            kernel_regularizer: Optional[keras.regularizers.Regularizer] = None,
            bias_regularizer: Optional[keras.regularizers.Regularizer] = None,
            initializer_range: float = 0.02,
            layer_norm_eps: float = 1e-12,
            rope_theta: float = 10000.0,
            rope_percentage: float = 1.0,
            attention_args: Optional[Dict[str, Any]] = None,
            norm_args: Optional[Dict[str, Any]] = None,
            ffn_args: Optional[Dict[str, Any]] = None,
            embedding_args: Optional[Dict[str, Any]] = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        # Validate inputs
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        if mlp_ratio <= 0.0:
            raise ValueError(f"mlp_ratio must be positive, got {mlp_ratio}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if type_vocab_size <= 0:
            raise ValueError(f"type_vocab_size must be positive, got {type_vocab_size}")
        if not (0.0 <= dropout_rate <= 1.0):
            raise ValueError(f"dropout_rate must be between 0 and 1, got {dropout_rate}")
        if not (0.0 <= attention_dropout_rate <= 1.0):
            raise ValueError(f"attention_dropout_rate must be between 0 and 1, got {attention_dropout_rate}")
        if not (0.0 <= embed_dropout_rate <= 1.0):
            raise ValueError(f"embed_dropout_rate must be between 0 and 1, got {embed_dropout_rate}")
        if initializer_range <= 0:
            raise ValueError(f"initializer_range must be positive, got {initializer_range}")
        if layer_norm_eps <= 0:
            raise ValueError(f"layer_norm_eps must be positive, got {layer_norm_eps}")
        # DECISION plan-2026-07-31T132403-b3f540cb/D-017: reject 'shared', don't
        # implement tying here -- this class has no output projection to tie to.
        # Tying belongs in the model that owns the vocabulary projection (see decisions.md).
        if embedding_type == 'shared':
            raise ValueError(
                "embedding_type='shared' is not supported: TextEncoder has no "
                "output/vocabulary projection to tie the word embedding to, so "
                "there is nothing to share with. Use 'learned' here and perform "
                "the tying in the model that owns the output projection (see "
                "models/common/lm_pretraining/clm.py's tie_weights). "
                "Legal values: 'learned', 'factorized'."
            )
        if embedding_type not in ('learned', 'factorized'):
            raise ValueError(
                f"embedding_type must be one of 'learned', 'factorized', "
                f"got {embedding_type!r}"
            )
        # H-03: `output_mode` is forwarded verbatim to `SequencePooling(strategy=)`.
        # Until this check existed, the ONLY `output_mode` validation was the
        # `use_cls_token` one below, so a typo constructed happily and failed
        # (if at all) much later, inside the pooling layer. The legal set is
        # DERIVED from `PoolingStrategy` -- never restate the literal list here,
        # a value list maintained in two places is a lockstep invariant that
        # drifts the moment a strategy is added.
        _legal_output_modes = get_args(PoolingStrategy)
        if output_mode not in _legal_output_modes:
            raise ValueError(
                f"output_mode must be one of {list(_legal_output_modes)}, "
                f"got {output_mode!r}"
            )
        if not use_cls_token and output_mode == 'cls':
            raise ValueError("output_mode='cls' requires use_cls_token=True")
        if positional_type in ['rope', 'dual_rope'] and rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive, got {rope_theta}")
        if positional_type == 'rope' and not (0.0 < rope_percentage <= 1.0):
            raise ValueError(f"rope_percentage must be in (0, 1], got {rope_percentage}")

        # Store ALL configuration parameters for serialization
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.max_seq_len = max_seq_len
        self.embedding_type = embedding_type
        self.positional_type = positional_type
        self.attention_type = attention_type
        self.normalization_type = normalization_type
        self.normalization_position = normalization_position
        self.ffn_type = ffn_type
        self.use_token_type_embedding = use_token_type_embedding
        self.type_vocab_size = type_vocab_size
        self.use_cls_token = use_cls_token
        self.output_mode = output_mode
        self.dropout_rate = dropout_rate
        self.attention_dropout_rate = attention_dropout_rate
        self.embed_dropout_rate = embed_dropout_rate
        self.stochastic_depth_rate = stochastic_depth_rate
        self.activation = resolve_activation(activation)
        self.use_bias = use_bias
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.bias_regularizer = keras.regularizers.get(bias_regularizer)
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.rope_theta = rope_theta
        self.rope_percentage = rope_percentage
        self.attention_args = attention_args or {}
        self.norm_args = norm_args or {}
        self.ffn_args = ffn_args or {}
        self.embedding_args = embedding_args or {}

        # Computed properties
        self.seq_len = max_seq_len + (1 if use_cls_token else 0)
        self.intermediate_size = int(embed_dim * mlp_ratio)

        # CREATE all sub-layers in __init__ (modern Keras 3 pattern)

        # Create word embeddings
        self._create_word_embeddings()

        # Create token type embeddings if needed
        self.token_type_embeddings = None
        if use_token_type_embedding:
            self.token_type_embeddings = keras.layers.Embedding(
                input_dim=type_vocab_size,
                output_dim=embed_dim,
                mask_zero=False,
                embeddings_initializer=keras.initializers.TruncatedNormal(stddev=initializer_range),
                embeddings_regularizer=kernel_regularizer,
                name='token_type_embeddings'
            )

        # Create positional encodings
        self.positional_embeddings = self._create_positional_embeddings()

        # Create embedding normalization and dropout
        norm_config = {'epsilon': layer_norm_eps, **self.norm_args}
        self.embed_norm = create_normalization_layer(
            normalization_type,
            name='embed_norm',
            **norm_config
        )

        self.embed_dropout_layer = keras.layers.Dropout(
            embed_dropout_rate,
            name='embed_dropout'
        ) if embed_dropout_rate > 0.0 else None

        # Create transformer layers using factory components
        self.transformer_layers = []
        for i in range(depth):
            # Calculate stochastic depth rate (linearly increasing)
            layer_drop_rate = stochastic_depth_rate * i / max(1, depth - 1)

            layer = TransformerLayer(
                hidden_size=embed_dim,
                num_heads=num_heads,
                intermediate_size=self.intermediate_size,
                attention_type=attention_type,
                attention_args=self.attention_args,
                normalization_type=normalization_type,
                normalization_position=normalization_position,
                attention_norm_args=self.norm_args,
                ffn_norm_args=self.norm_args,
                ffn_type=ffn_type,
                ffn_args=self.ffn_args,
                dropout_rate=dropout_rate,
                attention_dropout_rate=attention_dropout_rate,
                use_stochastic_depth=stochastic_depth_rate > 0.0,
                stochastic_depth_rate=layer_drop_rate,
                activation=activation,
                use_bias=use_bias,
                kernel_initializer=keras.initializers.TruncatedNormal(stddev=initializer_range),
                bias_initializer=bias_initializer,
                kernel_regularizer=kernel_regularizer,
                bias_regularizer=bias_regularizer,
                name=f"transformer_layer_{i}"
            )
            self.transformer_layers.append(layer)

        # Create final normalization layer (only for pre-norm)
        self.final_norm = None
        if normalization_position == 'pre':
            self.final_norm = create_normalization_layer(
                normalization_type,
                name="final_norm",
                **norm_config
            )

        # Create pooling layer using SequencePooling
        self.pooling_layer = SequencePooling(
            strategy=output_mode,
            name='output_pooling'
        )

        # CLS token will be created in build()
        self.cls_token = None

        logger.info(f"Created TextEncoder with vocab_size={vocab_size}, embed_dim={embed_dim}, "
                    f"depth={depth}, max_seq_len={max_seq_len}, output_mode={output_mode}")

    def _create_word_embeddings(self) -> None:
        """Create word embedding layer(s) based on the specified strategy."""
        # DECISION plan-2026-08-22T035419-a11304c8/D-055: mask_zero defaults to
        # False; nothing downstream consumes the Embedding auto-mask, so True was numerically inert but warned. See decisions.md.
        base_args = {
            'embeddings_initializer': keras.initializers.TruncatedNormal(stddev=self.initializer_range),
            'embeddings_regularizer': self.kernel_regularizer,
            'mask_zero': False,
        }
        base_args.update(self.embedding_args)

        self.word_embeddings = None
        self.factorized_embed_layer = None
        self.embed_projection_layer = None

        if self.embedding_type == 'learned':
            self.word_embeddings = keras.layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=self.embed_dim,
                name='word_embeddings',
                **base_args
            )
        else:  # factorized
            factorized_dim = min(self.embed_dim, 128)
            factorized_dim = self.embedding_args.get('factorized_dim', factorized_dim)

            self.factorized_embed_layer = keras.layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=factorized_dim,
                embeddings_initializer=keras.initializers.TruncatedNormal(stddev=self.initializer_range),
                embeddings_regularizer=self.kernel_regularizer,
                # DECISION plan-2026-08-22T035419-a11304c8/D-055: same as
                # base_args above -- factorized path drops the unconsumed auto-mask too.
                mask_zero=False,
                name='factorized_embed'
            )
            self.embed_projection_layer = keras.layers.Dense(
                self.embed_dim,
                use_bias=False,
                kernel_initializer=keras.initializers.TruncatedNormal(stddev=self.initializer_range),
                kernel_regularizer=self.kernel_regularizer,
                name='embed_projection'
            )

    def _create_positional_embeddings(self) -> Optional[keras.layers.Layer]:
        """Create positional embedding layer based on the specified type.

        :return: Positional embedding layer or ``None`` for RoPE.
        :rtype: Optional[keras.layers.Layer]
        """
        if self.positional_type == 'learned':
            # Standard learned positional embeddings
            return create_embedding_layer(
                'positional_learned',
                max_seq_len=self.seq_len,
                dim=self.embed_dim,
                dropout_rate=0.0,  # We handle dropout separately
                scale=self.initializer_range,
                name="positional_embeddings"
            )

        elif self.positional_type in ('rope', 'dual_rope'):
            # DECISION plan_2026-06-15_5e7ae321/D-001: raise, don't return None --
            # RoPE isn't wired into the factory attention layers here, so it silently gave a positionless model. See decisions.md.
            raise NotImplementedError(
                f"positional_type='{self.positional_type}' is not implemented in "
                f"TextEncoder: RoPE is not wired into the factory attention layers, "
                f"so it would silently produce a model with no positional information. "
                f"Use positional_type='learned' or 'sincos'."
            )

        else:  # sincos
            # Fixed sinusoidal positional embeddings
            return create_embedding_layer(
                'continuous_sincos',
                dim=self.embed_dim,
                ndim=1,  # 1D sequence positions
                max_wavelength=self.rope_theta,
                name="sincos_positional_embeddings"
            )

    @staticmethod
    def _token_id_shape(input_shape: Any) -> Any:
        """Pick the token-id shape out of whatever ``build`` or ``compute_output_shape`` got.

        :param input_shape: A dict of shapes (key ``'input_ids'``), a list of shapes, or one
            shape given as a tuple or as a list such as ``[batch, seq]``.
        :type input_shape: Union[Tuple, List, Dict]
        :return: The shape of the token ids: a tuple, or ``None`` when ``input_shape`` is.
        :rtype: Optional[Tuple[Optional[int], ...]]
        """
        if isinstance(input_shape, dict):
            return input_shape['input_ids']
        if isinstance(input_shape, list) and input_shape and isinstance(
                input_shape[0], (list, tuple)):
            return input_shape[0]  # a list OF shapes: the first is the token-id shape
        if isinstance(input_shape, list):
            # DECISION plan-2026-12-11T133644-321957aa/D-032: a plain shape stored as a
            # list, ``[batch, seq]``, is what Keras hands ``build`` when it reloads a
            # functional model from ``build_config``. Do NOT read every list as a list of
            # shapes: ``input_shape[0]`` was then the int batch size ("object of type
            # 'int' has no len()") and a ``None`` batch silently skipped every guard.
            return tuple(input_shape)
        return input_shape

    def build(self, input_shape: Union[Tuple[Optional[int], ...], List[Tuple[Optional[int], ...]], Dict[str, Any]]) -> None:
        """Build the text encoder and all sub-layers.

        :param input_shape: Shape tuple(s) or dict of shapes.
        :type input_shape: Union[Tuple, List[Tuple], Dict]
        :raises ValueError: If shape is invalid, or if the STATIC sequence
            length exceeds ``max_seq_len``.
        """
        # Handle multiple input shapes
        if self.built:
            return

        main_input_shape = self._token_id_shape(input_shape)

        if main_input_shape is not None and len(main_input_shape) != 2:
            raise ValueError(
                f"Expected 2D input shape (batch_size, seq_len), got {main_input_shape}"
            )

        # DECISION plan-2026-07-31T132403-b3f540cb/D-018: static seq_len guard
        # stays here, bounded by max_seq_len (not self.seq_len). LIMITATION:
        # cannot fire on a dynamic sequence axis or on a later call to an
        # already-built layer -- callers must bound seq_len themselves, since
        # an out-of-range index reaching the positional embedding fails in a
        # DEVICE-dependent way instead. See decisions.md.
        if main_input_shape is not None and len(main_input_shape) >= 2:
            static_seq_len = main_input_shape[1]
            if static_seq_len is not None and static_seq_len > self.max_seq_len:
                raise ValueError(
                    f"seq_len={static_seq_len} exceeds max_seq_len={self.max_seq_len}. "
                    f"This TextEncoder was configured with max_seq_len="
                    f"{self.max_seq_len}, so its positional encoding covers only "
                    f"{self.max_seq_len} input positions and positions "
                    f"{self.max_seq_len}..{static_seq_len - 1} have no defined "
                    f"encoding. Construct the layer with max_seq_len >= "
                    f"{static_seq_len}, or truncate the input to at most "
                    f"{self.max_seq_len} tokens."
                )

        # Create CLS token weight if needed
        if self.use_cls_token:
            self.cls_token = self.add_weight(
                name="cls_token",
                shape=(1, 1, self.embed_dim),
                initializer=keras.initializers.TruncatedNormal(stddev=self.initializer_range),
                trainable=True
            )

        # Build word embeddings
        if self.word_embeddings is not None:
            self.word_embeddings.build(main_input_shape)
        if self.factorized_embed_layer is not None:
            self.factorized_embed_layer.build(main_input_shape)
            # Compute the symbolic output shape of the first embedding layer
            factorized_shape = self.factorized_embed_layer.compute_output_shape(
                main_input_shape if main_input_shape else (None, None)
            )
            self.embed_projection_layer.build(factorized_shape)


        # Build token type embeddings if present
        if self.token_type_embeddings is not None:
            self.token_type_embeddings.build(main_input_shape)

        # Build positional embeddings if present
        embedding_output_shape = (None, self.seq_len, self.embed_dim)
        if self.positional_embeddings is not None:
            if self.positional_type == 'learned':
                self.positional_embeddings.build(embedding_output_shape)
            else:  # sincos - expects coordinate input
                coord_shape = (None, self.seq_len, 1)
                self.positional_embeddings.build(coord_shape)

        # Build embedding normalization and dropout
        self.embed_norm.build(embedding_output_shape)
        if self.embed_dropout_layer is not None:
            self.embed_dropout_layer.build(embedding_output_shape)

        # Build transformer layers
        for layer in self.transformer_layers:
            layer.build(embedding_output_shape)

        # Build final normalization if present
        if self.final_norm is not None:
            self.final_norm.build(embedding_output_shape)

        # Build pooling layer
        self.pooling_layer.build(embedding_output_shape)

        # Always call parent build at the end
        super().build(input_shape)

    def call(
            self,
            inputs: Union[keras.KerasTensor, Dict[str, keras.KerasTensor]],
            token_type_ids: Optional[keras.KerasTensor] = None,
            attention_mask: Optional[keras.KerasTensor] = None,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Forward pass through the text encoder.

        :param inputs: Token IDs ``(B, seq_len)`` or dict with ``'input_ids'``.
        :type inputs: Union[keras.KerasTensor, Dict]
        :param token_type_ids: Optional segment IDs ``(B, seq_len)``.
        :type token_type_ids: Optional[keras.KerasTensor]
        :param attention_mask: Optional mask ``(B, seq_len)`` or ``(B, seq, seq)``.
        :type attention_mask: Optional[keras.KerasTensor]
        :param training: Training mode flag.
        :type training: Optional[bool]
        :return: Output features (shape depends on ``output_mode``).
        :rtype: keras.KerasTensor
        """
        x, pooling_mask = self._encode(
            inputs, token_type_ids, attention_mask, training
        )
        return self.pooling_layer(x, mask=pooling_mask, training=training)

    def _encode(
            self,
            inputs: Union[keras.KerasTensor, Dict[str, keras.KerasTensor]],
            token_type_ids: Optional[keras.KerasTensor],
            attention_mask: Optional[keras.KerasTensor],
            training: Optional[bool],
    ) -> Tuple[keras.KerasTensor, Optional[keras.KerasTensor]]:
        """Run everything up to pooling.

        Shared by :meth:`call` and the two feature helpers, so none of them
        has to change the pooling layer to reach the sequence.

        :return: ``(sequence, pooling_mask)``: the final hidden states
            ``(B, seq_len, embed_dim)`` (CLS included when configured) and the
            ``(B, seq_len)`` keep-mask for pooling, or ``None`` without a mask.
        :rtype: Tuple[keras.KerasTensor, Optional[keras.KerasTensor]]
        """
        # Extract input_ids and optional token_type_ids from inputs
        if isinstance(inputs, dict):
            input_ids = inputs['input_ids']
            if token_type_ids is None and 'token_type_ids' in inputs:
                token_type_ids = inputs['token_type_ids']
            if attention_mask is None and 'attention_mask' in inputs:
                attention_mask = inputs['attention_mask']
        else:
            input_ids = inputs

        batch_size = keras.ops.shape(input_ids)[0]

        # Word embeddings
        if self.embedding_type == 'factorized':
            x = self.factorized_embed_layer(input_ids, training=training)
            x = self.embed_projection_layer(x, training=training)
        else:
            x = self.word_embeddings(input_ids, training=training)

        # Add token type embeddings if configured
        if self.use_token_type_embedding and self.token_type_embeddings is not None:
            if token_type_ids is None:
                # Default to all zeros (first segment)
                token_type_ids = keras.ops.zeros_like(input_ids)
            type_embeddings = self.token_type_embeddings(token_type_ids, training=training)
            x = x + type_embeddings

        # Add CLS token if configured
        if self.use_cls_token:
            if attention_mask is not None and len(attention_mask.shape) == 3:
                raise ValueError(
                    "TextEncoder: a 3D (batch, query, key) attention_mask is not "
                    "supported with use_cls_token=True (the CLS row and column "
                    "would have to be invented); pass a 2D (batch, seq_len) "
                    "padding mask, or build the encoder without a CLS token."
                )
            cls_tokens = keras.ops.broadcast_to(self.cls_token, (batch_size, 1, self.embed_dim))
            x = keras.ops.concatenate([cls_tokens, x], axis=1)
            # Update attention mask to account for CLS token
            if attention_mask is not None:
                cls_mask = keras.ops.ones((batch_size, 1), dtype=attention_mask.dtype)
                attention_mask = keras.ops.concatenate([cls_mask, attention_mask], axis=1)

        # Add positional embeddings
        if self.positional_embeddings is not None:
            if self.positional_type == 'learned':
                x = self.positional_embeddings(x, training=training)
            else:  # sincos
                # Create position coordinates
                current_seq_len = keras.ops.shape(x)[1]
                # Cast to THIS layer's active compute dtype rather than a
                # hardcoded 'float32', for consistency with the rest of the
                # forward path. Cosmetic only: measured bit-identical under the
                # float32 policy. It does NOT make `positional_type='sincos'`
                # work under mixed_float16 / float64 -- that crash originates
                # inside `layers/embedding/continuous_sin_cos_embedding.py`,
                # which does its own forced float32 cast against an autocast
                # weight, and is out of scope here. Do not add a docstring
                # claiming that gap is closed.
                positions = keras.ops.cast(keras.ops.arange(current_seq_len), dtype=self.compute_dtype)
                positions = keras.ops.expand_dims(positions, axis=-1)  # (seq_len, 1)
                positions = keras.ops.expand_dims(positions, axis=0)  # (1, seq_len, 1)
                positions = keras.ops.broadcast_to(positions, (batch_size, current_seq_len, 1))

                pos_embeddings = self.positional_embeddings(positions, training=training)
                x = x + pos_embeddings

        # Apply embedding normalization and dropout
        x = self.embed_norm(x, training=training)
        if self.embed_dropout_layer is not None:
            x = self.embed_dropout_layer(x, training=training)

        # Apply transformer layers
        for i, layer in enumerate(self.transformer_layers):
            x = layer(
                x, attention_mask=attention_mask, training=training,
                **geo_block_depth(self.normalization_position, i),
            )

        # Apply final normalization if present
        if self.final_norm is not None:
            x = self.final_norm(x, training=training)

        # The pooling keep-mask (batch, seq_len). A 2D mask is one already.
        # DECISION plan-2026-10-14T062616-81938e81/D-205: from a 3D
        # (batch, query, key) mask, a position is kept when ANY query may
        # attend to it. Do NOT read one row: the first row of a causal mask
        # keeps position 0 alone, so every reducing strategy pooled token 0
        # (mean == x[:, 0], measured) and 'none' zeroed the rest.
        pooling_mask = None
        if attention_mask is not None:
            if len(keras.ops.shape(attention_mask)) == 2:
                pooling_mask = attention_mask
            elif len(keras.ops.shape(attention_mask)) == 3:
                pooling_mask = keras.ops.any(
                    keras.ops.cast(attention_mask, 'bool'), axis=1
                )

        return x, pooling_mask

    def _ensure_built(
            self,
            inputs: Union[keras.KerasTensor, Dict[str, keras.KerasTensor]],
    ) -> None:
        """Build from the token-id shape when a helper runs before any call."""
        if not self.built:
            input_ids = inputs['input_ids'] if isinstance(inputs, dict) else inputs
            self.build(tuple(keras.ops.shape(input_ids)))

    def get_sequence_features(
            self,
            inputs: Union[keras.KerasTensor, Dict[str, keras.KerasTensor]],
            token_type_ids: Optional[keras.KerasTensor] = None,
            attention_mask: Optional[keras.KerasTensor] = None,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Get full sequence features regardless of output_mode.

        With an attention mask, every padded position comes back as zeros
        (``SequencePooling('none')``). The pooling layer is not touched.

        :param inputs: Input tensor(s).
        :type inputs: Union[keras.KerasTensor, Dict]
        :param token_type_ids: Optional segment IDs.
        :type token_type_ids: Optional[keras.KerasTensor]
        :param attention_mask: Optional attention mask.
        :type attention_mask: Optional[keras.KerasTensor]
        :param training: Training mode flag.
        :type training: Optional[bool]
        :return: Sequence features ``(B, seq_len, embed_dim)``.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-10-14T062616-81938e81/D-205: never reassign
        # self.pooling_layer.strategy. Swapping it for the call and restoring
        # it raised KeyError for a learnable mode the layer never built, made
        # runtime differ from config, and is not trace-safe. A throwaway
        # weightless SequencePooling('none') draws no seed (D-087).
        self._ensure_built(inputs)
        x, pooling_mask = self._encode(
            inputs, token_type_ids, attention_mask, training
        )
        return SequencePooling(strategy='none')(x, mask=pooling_mask)

    def get_pooled_features(
            self,
            inputs: Union[keras.KerasTensor, Dict[str, keras.KerasTensor]],
            pooling_mode: PoolingStrategy = 'mean',
            token_type_ids: Optional[keras.KerasTensor] = None,
            attention_mask: Optional[keras.KerasTensor] = None,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Get pooled features with a specified pooling strategy.

        ``pooling_mode == output_mode`` returns the encoder's own output. Any
        other weightless strategy pools the sequence with a fresh
        ``SequencePooling``. A learnable one (``attention``,
        ``multi_head_attention``, ``weighted``) exists only if it was built at
        construction, so asking for another raises ``ValueError``; so does
        ``'cls'`` without a CLS token, as at construction.

        :param inputs: Input tensor(s).
        :type inputs: Union[keras.KerasTensor, Dict]
        :param pooling_mode: Pooling strategy to use. Default: ``'mean'``.
        :type pooling_mode: PoolingStrategy
        :param token_type_ids: Optional segment IDs.
        :type token_type_ids: Optional[keras.KerasTensor]
        :param attention_mask: Optional attention mask.
        :type attention_mask: Optional[keras.KerasTensor]
        :param training: Training mode flag.
        :type training: Optional[bool]
        :return: Pooled features ``(B, embed_dim)``.
        :rtype: keras.KerasTensor
        :raises ValueError: For an unknown mode, a learnable mode other than
            ``output_mode``, or ``'cls'`` without a CLS token.
        """
        if pooling_mode == self.output_mode:
            return self(
                inputs=inputs,
                token_type_ids=token_type_ids,
                attention_mask=attention_mask,
                training=training
            )
        if pooling_mode not in get_args(PoolingStrategy):
            raise ValueError(
                f"pooling_mode must be one of {list(get_args(PoolingStrategy))}, "
                f"got {pooling_mode!r}"
            )
        if pooling_mode in _LEARNABLE_POOLING_MODES:
            raise ValueError(
                f"pooling_mode={pooling_mode!r} is learnable, and this encoder "
                f"was built with output_mode={self.output_mode!r}, so it owns no "
                f"trained {pooling_mode!r} pooler. Build the encoder with "
                f"output_mode={pooling_mode!r} to pool this way."
            )
        if pooling_mode == 'cls' and not self.use_cls_token:
            raise ValueError("pooling_mode='cls' requires use_cls_token=True")
        self._ensure_built(inputs)
        x, pooling_mask = self._encode(
            inputs, token_type_ids, attention_mask, training
        )
        return SequencePooling(strategy=pooling_mode)(
            x, mask=pooling_mask, training=training
        )

    def compute_output_shape(self, input_shape: Union[Tuple[Optional[int], ...], List[Tuple[Optional[int], ...]], Dict[str, Any]]) -> \
    Tuple[Optional[int], ...]:
        """Compute the output shape.

        :param input_shape: Input shape(s) or dict.
        :type input_shape: Union[Tuple, List[Tuple], Dict]
        :return: Output shape (depends on ``output_mode``).
        :rtype: Tuple[Optional[int], ...]
        """
        main_input_shape = self._token_id_shape(input_shape)

        batch_size = main_input_shape[0]
        seq_len = main_input_shape[1]
        if self.use_cls_token and seq_len is not None:
            seq_len += 1

        # Create dummy input shape for pooling layer
        transformer_output_shape = (batch_size, seq_len, self.embed_dim)
        return self.pooling_layer.compute_output_shape(transformer_output_shape)

    def get_config(self) -> Dict[str, Any]:
        """Return configuration dictionary for serialization.

        :return: Dictionary containing all constructor parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            'vocab_size': self.vocab_size,
            'embed_dim': self.embed_dim,
            'depth': self.depth,
            'num_heads': self.num_heads,
            'mlp_ratio': self.mlp_ratio,
            'max_seq_len': self.max_seq_len,
            'embedding_type': self.embedding_type,
            'positional_type': self.positional_type,
            'attention_type': self.attention_type,
            'normalization_type': self.normalization_type,
            'normalization_position': self.normalization_position,
            'ffn_type': self.ffn_type,
            'use_token_type_embedding': self.use_token_type_embedding,
            'type_vocab_size': self.type_vocab_size,
            'use_cls_token': self.use_cls_token,
            'output_mode': self.output_mode,
            'dropout_rate': self.dropout_rate,
            'attention_dropout_rate': self.attention_dropout_rate,
            'embed_dropout_rate': self.embed_dropout_rate,
            'stochastic_depth_rate': self.stochastic_depth_rate,
            'activation': serialize_activation(self.activation),
            'use_bias': self.use_bias,
            'kernel_initializer': keras.initializers.serialize(self.kernel_initializer),
            'bias_initializer': keras.initializers.serialize(self.bias_initializer),
            'kernel_regularizer': keras.regularizers.serialize(self.kernel_regularizer),
            'bias_regularizer': keras.regularizers.serialize(self.bias_regularizer),
            'initializer_range': self.initializer_range,
            'layer_norm_eps': self.layer_norm_eps,
            'rope_theta': self.rope_theta,
            'rope_percentage': self.rope_percentage,
            'attention_args': self.attention_args,
            'norm_args': self.norm_args,
            'ffn_args': self.ffn_args,
            'embedding_args': self.embedding_args,
        })
        return config


# ---------------------------------------------------------------------
# Factory Functions for Convenient Encoder Creation
# ---------------------------------------------------------------------


def create_text_encoder(
        vocab_size: int,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        max_seq_len: int = 512,
        embedding_type: EmbeddingType = 'learned',
        positional_type: PositionalType = 'learned',
        attention_type: AttentionType = 'multi_head',
        normalization_type: NormalizationType = 'layer_norm',
        normalization_position: NormalizationPositionType = 'post',
        ffn_type: FFNType = 'mlp',
        **kwargs: Any
) -> TextEncoder:
    """
    Factory function to create a TextEncoder with validated parameters.

    This function provides parameter validation and sensible defaults for creating
    text encoders with different architectural configurations. It supports all
    major transformer variants through configurable components.

    :param vocab_size: Size of the vocabulary.
    :type vocab_size: int
    :param embed_dim: Embedding dimension.
    :type embed_dim: int
    :param depth: Number of transformer layers.
    :type depth: int
    :param num_heads: Number of attention heads.
    :type num_heads: int
    :param max_seq_len: Maximum sequence length.
    :type max_seq_len: int
    :param embedding_type: Type of word embedding strategy.
    :type embedding_type: EmbeddingType
    :param positional_type: Type of positional encoding.
    :type positional_type: PositionalType
    :param attention_type: Type of attention mechanism.
    :type attention_type: AttentionType
    :param normalization_type: Type of normalization.
    :type normalization_type: NormalizationType
    :param normalization_position: Position of normalization layers.
    :type normalization_position: NormalizationPositionType
    :param ffn_type: Type of feed-forward network.
    :type ffn_type: FFNType
    :param kwargs: Additional arguments for TextEncoder constructor.
    :return: Configured TextEncoder instance.
    :rtype: TextEncoder
    :raises ValueError: If any parameter validation fails.
    """
    # Validate basic parameters
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")

    if embed_dim <= 0:
        raise ValueError(f"embed_dim must be positive, got {embed_dim}")

    if depth <= 0 or num_heads <= 0:
        raise ValueError("depth and num_heads must be positive")

    if embed_dim % num_heads != 0:
        raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")

    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

    return TextEncoder(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        embedding_type=embedding_type,
        positional_type=positional_type,
        attention_type=attention_type,
        normalization_type=normalization_type,
        normalization_position=normalization_position,
        ffn_type=ffn_type,
        **kwargs
    )

# ---------------------------------------------------------------------

def create_bert_encoder(
        vocab_size: int = 30522,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        max_seq_len: int = 512,
        **kwargs: Any
) -> TextEncoder:
    """Create BERT-style encoder configuration."""
    return create_text_encoder(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        embedding_type='learned',
        positional_type='learned',
        attention_type='multi_head',
        normalization_type='layer_norm',
        normalization_position='post',
        ffn_type='mlp',
        use_token_type_embedding=True,
        use_cls_token=True,
        output_mode='cls',
        **kwargs
    )

# ---------------------------------------------------------------------

def create_roberta_encoder(
        vocab_size: int = 50265,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        max_seq_len: int = 512,
        **kwargs: Any
) -> TextEncoder:
    """Create RoBERTa-style encoder configuration."""
    return create_text_encoder(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        embedding_type='learned',
        positional_type='learned',
        attention_type='multi_head',
        normalization_type='layer_norm',
        normalization_position='post',
        ffn_type='mlp',
        use_token_type_embedding=False,
        use_cls_token=True,
        output_mode='cls',
        **kwargs
    )

# ---------------------------------------------------------------------

def create_modern_encoder(
        vocab_size: int = 50000,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        max_seq_len: int = 2048,
        **kwargs: Any
) -> TextEncoder:
    """Create modern encoder with advanced components."""
    return create_text_encoder(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        embedding_type='factorized',
        # DECISION plan_2026-06-15_5e7ae321/D-001: 'rope' is not wired into the
        # encoder (would be positionless); use 'learned' for a working model.
        positional_type='learned',
        attention_type='differential',
        normalization_type='rms_norm',
        normalization_position='pre',
        ffn_type='swiglu',
        use_token_type_embedding=False,
        use_cls_token=False,
        output_mode='mean',
        **kwargs
    )

# ---------------------------------------------------------------------

def create_efficient_encoder(
        vocab_size: int = 32000,
        embed_dim: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        max_seq_len: int = 1024,
        **kwargs: Any
) -> TextEncoder:
    """Create efficient encoder for resource-constrained environments."""
    return create_text_encoder(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        embedding_type='factorized',
        # DECISION plan_2026-06-15_5e7ae321/D-001: 'rope' is not wired into the
        # encoder (would be positionless); use 'learned' for a working model.
        positional_type='learned',
        attention_type='multi_head',
        normalization_type='rms_norm',
        normalization_position='pre',
        ffn_type='swiglu',
        stochastic_depth_rate=0.1,
        embedding_args={'factorized_dim': 64},
        **kwargs
    )

# ---------------------------------------------------------------------