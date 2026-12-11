"""An autoregressive language model whose sequence mixer is a Clifford geometric product.

This is the CliffordNet backbone reinterpreted along a sequence axis instead of a
spatial one. The Clifford geometric product between a pointwise detail stream and a
locally aggregated context stream performs both token mixing and channel mixing, so
there is no feed-forward network in the stack, and cost is linear in sequence length
with no attention matrix and no KV cache. Causality follows from the convolutions
being padded on the left only, so position `i` cannot read position `i + 1`; there is
no causal mask to build. The optional global-context branch, which would otherwise see
the whole sequence, is replaced in causal blocks by a cumulative mean over positions
`0..i`. `global_context_period` turns that branch on periodically (every `n`-th block)
independent of the model-level `use_global_context` flag. Normalization defaults to
`mean_centered_rms_norm`, a per-position norm chosen by this library (the CliffordNet
reference code is image-only, BatchNorm2d and LayerNorm2d, and was not followed to the
Qwen3-Next `(1 + scale)` form; fetched 2026-12-11); the causal block rejects a
sequence-reducing norm outright, since it would leak future positions past the
convolutions' padding. Weight tying is on by default: the LM head reuses the
transposed token-embedding matrix. `call()` returns a dict,
`{"logits": (B, seq_len, vocab_size)}`, not a bare tensor.

References:
    - Ji, Z., 2026. CliffordNet: All You Need is Geometric Algebra.
      (https://arxiv.org/abs/2601.06793)
    - Brandstetter et al., 2023. Clifford Neural Layers for PDE Modeling.
      (https://arxiv.org/abs/2209.04934)
    - Press & Wolf, 2017. Using the Output Embedding to Improve Language Models.
      (https://arxiv.org/abs/1608.05859)
    - Touvron et al., 2021. Going Deeper with Image Transformers (CaiT).
      (LayerScale) (https://arxiv.org/abs/2103.17239)
    - Huang et al., 2016. Deep Networks with Stochastic Depth.
      (https://arxiv.org/abs/1603.09382)
"""

import keras
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.drop_path import linear_drop_path_rates
from dl_techniques.layers.embedding.bert_embeddings import BertEmbeddings
from dl_techniques.layers.regularization.stochastic_depth import StochasticDepth
from dl_techniques.layers.geometric.clifford_block import (
    CliMode,
    CtxMode,
    CausalCliffordNetBlock,
)
from dl_techniques.utils.model_build import materialize_sublayers
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.tied_embeddings import tied_embedding_logits

# ---------------------------------------------------------------------------

_DEFAULT_KERNEL_INIT = keras.initializers.TruncatedNormal(stddev=0.02)


@register_dl_technique("dl_techniques.models.cliffordlm.model")
class CliffordNetLM(keras.Model):
    """CliffordNet language model for causal language modeling.

    Adapts the isotropic CliffordNet vision backbone for sequence modeling.
    Token sequences are embedded, processed as ``(B, seq_len, D)`` by
    :class:`CausalCliffordNetBlock` layers, then projected to vocabulary
    logits.

    The causal depthwise convolutions in each block use left-only padding so
    position *i* can only see positions ``<= i``, preserving autoregressive
    causality.

    :param vocab_size: Vocabulary size (including special tokens).
    :param max_seq_length: Maximum sequence length for positional embeddings.
    :param channels: Feature dimensionality D (constant throughout blocks).
    :param depth: Number of CausalCliffordNetBlock layers.
    :param shifts: Channel-shift offsets for sparse rolling product.
    :param cli_mode: Algebraic components (``"inner"``, ``"wedge"``, ``"full"``).
    :param ctx_mode: Context calculation mode (``"diff"`` or ``"abs"``).
    :param use_global_context: Add causal cumulative-mean context branch.
    :param layer_scale_init: Initial LayerScale gamma value.
    :param stochastic_depth_rate: Maximum DropPath rate (linear schedule).
    :param dropout_rate: Embedding and pre-output dropout rate.
    :param tie_word_embeddings: If True, the LM head reuses the (transposed)
        token embedding matrix instead of an independent Dense projection.
        Saves ``vocab_size * channels`` parameters and matches the Press &
        Wolf (2017) recipe used in GPT-2 / small modern LMs. For
        large-scale models the modern preference is untying. Default: True.
    :param use_bias: Whether Dense/projection layers use bias.
    :param kernel_initializer: Kernel initializer for all dense layers.
    :param bias_initializer: Bias initializer for all dense layers.
    :param kernel_regularizer: Optional kernel regularizer.
    :param bias_regularizer: Optional bias regularizer.

    Example:
        .. code-block:: python

            model = CliffordNetLM.from_variant("nano", vocab_size=50261)
            input_ids = keras.random.randint((2, 64), 0, 50261, dtype="int32")
            outputs = model(input_ids)
            print(outputs["logits"].shape)  # (2, 64, 50261)
    """

    LAYERNORM_EPSILON: float = 1e-6

    # Pre-defined variant configurations for NLP.
    # Scaling ladder: channels x depth grows roughly 1.5x per step.
    # Shifts widen as capacity grows so deeper blocks can exploit
    # multi-scale Clifford products. Stochastic depth scales with depth.
    MODEL_VARIANTS: Dict[str, Dict[str, Any]] = {
        "nano": dict(
            channels=128,
            depth=12,
            shifts=[1, 2],
            cli_mode="full",
            ctx_mode="diff",
            use_global_context=False,
            layer_scale_init=1e-5,
            stochastic_depth_rate=0.05,
            kernel_initializer=_DEFAULT_KERNEL_INIT,
        ),
        "mini": dict(
            channels=192,
            depth=12,
            shifts=[1, 2, 4],
            cli_mode="full",
            ctx_mode="diff",
            use_global_context=False,
            layer_scale_init=1e-5,
            stochastic_depth_rate=0.1,
            kernel_initializer=_DEFAULT_KERNEL_INIT,
        ),
        "base": dict(
            channels=384,
            depth=18,
            shifts=[1, 2, 4, 8, 16],
            cli_mode="full",
            ctx_mode="diff",
            use_global_context=False,
            layer_scale_init=1e-5,
            stochastic_depth_rate=0.15,
            kernel_initializer=_DEFAULT_KERNEL_INIT,
        ),
        "large": dict(
            channels=512,
            depth=20,
            shifts=[1, 2, 4, 8, 16],
            cli_mode="full",
            ctx_mode="diff",
            use_global_context=False,
            layer_scale_init=1e-5,
            stochastic_depth_rate=0.2,
            kernel_initializer=_DEFAULT_KERNEL_INIT,
        ),
        "xl": dict(
            channels=768,
            depth=28,
            shifts=[1, 2, 4, 8, 16],
            cli_mode="full",
            ctx_mode="diff",
            use_global_context=False,
            layer_scale_init=1e-5,
            stochastic_depth_rate=0.25,
            kernel_initializer=_DEFAULT_KERNEL_INIT,
        ),
    }

    def __init__(
        self,
        vocab_size: int,
        max_seq_length: int = 512,
        channels: int = 128,
        depth: int = 12,
        shifts: Optional[List[int]] = None,
        cli_mode: CliMode = "full",
        ctx_mode: CtxMode = "diff",
        use_global_context: bool = False,
        global_context_period: Optional[int] = None,
        layer_scale_init: float = 1e-5,
        stochastic_depth_rate: float = 0.1,
        dropout_rate: float = 0.0,
        tie_word_embeddings: bool = True,
        use_bias: bool = True,
        kernel_initializer: Any = "glorot_uniform",
        bias_initializer: Any = "zeros",
        kernel_regularizer: Optional[Any] = None,
        bias_regularizer: Optional[Any] = None,
        normalization_type: str = "mean_centered_rms_norm",
        normalization_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        self.channels = channels
        self.depth = depth
        self.shifts = shifts if shifts is not None else [1, 2]
        self.cli_mode = cli_mode
        self.ctx_mode = ctx_mode
        self.use_global_context = use_global_context
        # Normalize global_context_period: -1 is sentinel for "disabled" (=> None).
        # Validate: must be None, -1, or int >= 1. Other values raise.
        if global_context_period is None or global_context_period == -1:
            self.global_context_period = None
        elif isinstance(global_context_period, bool) or not isinstance(
            global_context_period, int
        ):
            raise ValueError(
                f"global_context_period must be None, -1, or an int >= 1; "
                f"got {global_context_period!r}"
            )
        elif global_context_period < 1:
            raise ValueError(
                f"global_context_period must be None, -1, or an int >= 1; "
                f"got {global_context_period}"
            )
        else:
            self.global_context_period = global_context_period
        self.layer_scale_init = layer_scale_init
        self.stochastic_depth_rate = stochastic_depth_rate
        self.dropout_rate = dropout_rate
        self.tie_word_embeddings = tie_word_embeddings
        self.use_bias = use_bias
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.bias_regularizer = keras.regularizers.get(bias_regularizer)
        self.normalization_type = normalization_type
        self.normalization_kwargs = dict(normalization_kwargs or {})

        # --- Embeddings ---
        self.embeddings = BertEmbeddings(
            vocab_size=vocab_size,
            hidden_size=channels,
            max_position_embeddings=max_seq_length,
            type_vocab_size=None,
            use_token_type_embeddings=False,
            mask_zero=False,
            layer_norm_eps=self.LAYERNORM_EPSILON,
            dropout_rate=dropout_rate,
            normalization_type="layer_norm",
            name="embeddings",
        )

        # --- CliffordNet blocks ---
        drop_rates = linear_drop_path_rates(depth, stochastic_depth_rate)
        _block_kw: Dict[str, Any] = dict(
            channels=channels,
            shifts=self.shifts,
            cli_mode=cli_mode,
            ctx_mode=ctx_mode,
            layer_scale_init=layer_scale_init,
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            normalization_type=self.normalization_type,
            normalization_kwargs=dict(self.normalization_kwargs),
        )

        def _block_uses_global_ctx(idx: int) -> bool:
            # DECISION plan_2026-05-15_fe237831/D-001: when global_context_period
            # is set, periodic positions (1-indexed n, 2n, ...) force True
            # regardless of model-level use_global_context. Non-periodic positions
            # respect the model-level flag. -1 is normalized to None at __init__.
            if (
                self.global_context_period is not None
                and (idx + 1) % self.global_context_period == 0
            ):
                return True
            return use_global_context

        self.clifford_blocks = [
            CausalCliffordNetBlock(
                name=f"clifford_block_{i}",
                use_global_context=_block_uses_global_ctx(i),
                **_block_kw,
            )
            for i in range(depth)
        ]
        # External residual + drop_path (blocks are transform-only now):
        # x = x + StochasticDepth(rate)(block(x)). Built here (not in call())
        # so the sub-layers serialize with the model.
        self.drop_paths = [
            StochasticDepth(
                drop_path_rate=drop_rates[i],
                name=f"clifford_drop_path_{i}",
            )
            for i in range(depth)
        ]

        # --- Output head ---
        self.head_norm = keras.layers.LayerNormalization(
            epsilon=self.LAYERNORM_EPSILON, name="head_norm",
        )
        self.head_dropout = (
            keras.layers.Dropout(dropout_rate, name="head_dropout")
            if dropout_rate > 0.0
            else None
        )
        if tie_word_embeddings:
            self.output_proj = None
            self.output_bias = (
                self.add_weight(
                    name="output_bias",
                    shape=(vocab_size,),
                    initializer=bias_initializer,
                    regularizer=bias_regularizer,
                    trainable=True,
                )
                if use_bias
                else None
            )
        else:
            self.output_proj = keras.layers.Dense(
                vocab_size,
                use_bias=use_bias,
                kernel_initializer=kernel_initializer,
                bias_initializer=bias_initializer,
                kernel_regularizer=kernel_regularizer,
                bias_regularizer=bias_regularizer,
                name="output_proj",
            )
            self.output_bias = None

        logger.info(
            f"Created CliffordNetLM (vocab_size={vocab_size}, "
            f"max_seq_length={max_seq_length}, channels={channels}, "
            f"depth={depth}, shifts={self.shifts}, cli_mode={cli_mode}, "
            f"ctx_mode={ctx_mode}, global_ctx={use_global_context}, "
            f"global_context_period={self.global_context_period}, "
            f"tie_word_embeddings={tie_word_embeddings})"
        )

    def build(self, input_shape: Any) -> None:
        """Materialize every sub-layer from ``input_shape``.

        Without this method CliffordNetLM inherits ``Layer.build``, which marks the
        model built while every sub-layer is still unbuilt -- Keras warns about
        exactly that at ``layers/layer.py:393``. The shared helper traces
        ``call()`` on symbolic inputs, so what gets built cannot drift from what
        gets called.

        :param input_shape: Shape (or nest of shapes) of the input to ``call``.
        """
        if self.built:
            return
        materialize_sublayers(self, input_shape)
        super().build(input_shape)

    def call(
        self,
        input_ids: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> Dict[str, keras.KerasTensor]:
        """Forward pass.

        :param input_ids: Token IDs ``(B, seq_len)``.
        :param training: Whether in training mode.
        :return: Dict with ``"logits"`` key: ``(B, seq_len, vocab_size)``.
        """
        # Token + position embedding -> LayerNorm -> Dropout.
        x = self.embeddings(input_ids, training=training)

        # Apply CausalCliffordNet blocks (external residual + drop_path).
        # ``x`` stays ``(B, seq_len, D)`` — see ``layers/geometric/clifford_block.py``.
        for block, drop_path in zip(self.clifford_blocks, self.drop_paths):
            x = x + drop_path(block(x, training=training), training=training)

        # Output projection
        x = self.head_norm(x, training=training)
        if self.head_dropout is not None:
            x = self.head_dropout(x, training=training)
        if self.tie_word_embeddings:
            logits = tied_embedding_logits(
                x, self.embeddings.word_embeddings.embeddings, bias=self.output_bias,
            )
        else:
            logits = self.output_proj(x)

        return {"logits": logits}

    def compute_output_shape(
        self, input_shape: Tuple[Optional[int], ...],
    ) -> Dict[str, Tuple[Optional[int], ...]]:
        return {"logits": (input_shape[0], input_shape[1], self.vocab_size)}

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "vocab_size": self.vocab_size,
            "max_seq_length": self.max_seq_length,
            "channels": self.channels,
            "depth": self.depth,
            "shifts": self.shifts,
            "cli_mode": self.cli_mode,
            "ctx_mode": self.ctx_mode,
            "use_global_context": self.use_global_context,
            "global_context_period": self.global_context_period,
            "layer_scale_init": self.layer_scale_init,
            "stochastic_depth_rate": self.stochastic_depth_rate,
            "dropout_rate": self.dropout_rate,
            "tie_word_embeddings": self.tie_word_embeddings,
            "use_bias": self.use_bias,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
            "kernel_regularizer": keras.regularizers.serialize(self.kernel_regularizer),
            "bias_regularizer": keras.regularizers.serialize(self.bias_regularizer),
            "normalization_type": self.normalization_type,
            "normalization_kwargs": dict(self.normalization_kwargs),
        })
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "CliffordNetLM":
        for key in ("kernel_regularizer", "bias_regularizer"):
            if config.get(key) and isinstance(config[key], dict):
                config[key] = keras.regularizers.deserialize(config[key])
        return cls(**config)

    @classmethod
    def from_variant(
        cls,
        variant: str,
        vocab_size: int,
        max_seq_length: int = 512,
        **kwargs: Any,
    ) -> "CliffordNetLM":
        """Create a CliffordNetLM from a predefined variant.

        :param variant: One of ``"nano"``, ``"mini"``, ``"base"``, ``"large"``, ``"xl"``.
        :param vocab_size: Vocabulary size.
        :param max_seq_length: Maximum sequence length.
        :param kwargs: Override any default hyperparameter.
        :return: Configured :class:`CliffordNetLM` instance.
        """
        if variant not in cls.MODEL_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. "
                f"Available: {list(cls.MODEL_VARIANTS.keys())}"
            )
        defaults = dict(cls.MODEL_VARIANTS[variant])
        defaults.update(kwargs)
        logger.info(f"Creating CliffordNetLM-{variant.upper()}")
        return cls(
            vocab_size=vocab_size,
            max_seq_length=max_seq_length,
            **defaults,
        )

# ---------------------------------------------------------------------------
