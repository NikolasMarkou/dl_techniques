"""ConvNeXt V2 block: depthwise conv, LayerNorm, and an inverted MLP with
Global Response Normalization.

The block runs a depthwise convolution, LayerNorm, a 4x channel expansion,
GELU, then Global Response Normalization (GRN) before reducing back down.
GRN computes a per-channel L2 norm across the spatial dimensions and rescales
each channel with it, sharpening channel competition that plain LayerNorm
cannot express. That is the change from ConvNeXt V1, together with dropping
the layer scale: the V2 paper found LayerScale "unnecessary when GRN is
applied and can be removed", so this block has none unless ``use_gamma=True``.

This block is only the residual branch: it does not add the skip connection
or apply stochastic depth. See the class docstring for the wiring a caller
must add.

References:
    - Woo et al., 2023. ConvNeXt V2: Co-designing and Scaling ConvNets with
      Masked Autoencoders. (https://arxiv.org/abs/2301.00808)
"""

import copy
import keras
from typing import Optional, Dict, Union, Tuple, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.exact_activations import substitute_exact
from dl_techniques.layers.regularization.layer_scale import LayerScale
from ..norms.global_response_norm import GlobalResponseNormalization
from ...regularizers.soft_orthogonal import SoftOrthonormalConstraintRegularizer
from dl_techniques.utils.activation_serialization import (
    serialize_activation,
    deserialize_activation,
)
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.conv_blocks.convnext_v2_block")
class ConvNextV2Block(keras.layers.Layer):
    """ConvNeXt V2 block with Global Response Normalization.

    Implements the block from "ConvNeXt V2: Co-designing and Scaling ConvNets
    with Masked Autoencoders" (Woo et al., 2023). Extends V1 by inserting a
    Global Response Normalization (GRN) layer after GELU activation, which
    computes per-channel L2 norms across spatial dimensions and applies
    learnable scaling to enhance inter-channel feature competition. The
    computation is ``DepthwiseConv -> LayerNorm -> Conv1x1(4x) -> GELU ->
    GRN -> Dropout -> Conv1x1(reduce)``, followed by ``gamma * x`` only when
    ``use_gamma=True``. Following the paper and ``facebookresearch/ConvNeXt-V2``
    the GRN ``gamma`` and ``beta`` start at zero, so GRN is the identity at
    initialization and the branch starts as a plain inverted MLP. With
    ``use_bias=False`` the GRN has no ``beta`` (only ``gamma``), so the block
    carries no additive weight.

    Architecture:

    .. code-block:: text

        ┌───────────────────────────────────┐
        │  Input (B, H, W, C)               │
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  DepthwiseConv2D (KxK, same)      │
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  LayerNormalization               │
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  Conv2D 1x1 (expand: F*4)         │
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  GELU Activation                  │
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  Global Response Normalization    │  ← V2 innovation
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  Dropout / SpatialDropout         │
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  Conv2D 1x1 (reduce: F)           │
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  gamma * x  (optional, off)       │
        └────────────────┬──────────────────┘
                         ▼
        ┌───────────────────────────────────┐
        │  Output (B, H, W, F)              │
        └───────────────────────────────────┘

    .. important::
        This block is the residual branch only. It does not add the skip
        connection and does not apply stochastic depth. Its
        ``dropout_rate`` / ``spatial_dropout_rate`` are regular dropout
        inside the inverted-bottleneck MLP, not drop-path on the residual.

        The caller adds the residual and drop-path wiring. The pattern used
        in ``models/vision/convnext/convnext_v2.py`` and
        ``models/vision/bias_free_denoisers/bfconvunext.py`` is::

            from dl_techniques.layers.regularization.stochastic_depth import StochasticDepth
            residual = x
            y = ConvNextV2Block(...)(x)
            y = StochasticDepth(drop_path_rate)(y)
            x = keras.layers.add([residual, y])

        Calling this block standalone, e.g. ``x = ConvNextV2Block(...)(x)``,
        drops the residual connection and the stochastic-depth
        regularization. Always wrap it as shown above.

    :param kernel_size: Size of the depthwise convolution kernel. Must be positive.
    :type kernel_size: Union[int, Tuple[int, int]]
    :param filters: Number of output filters/channels. Must be positive.
    :type filters: int
    :param activation: Activation function name. Defaults to ``'gelu'``.
    :type activation: Union[str, keras.layers.Activation]
    :param kernel_regularizer: Optional regularizer for convolution kernels.
    :type kernel_regularizer: Optional[keras.regularizers.Regularizer]
    :param use_bias: Whether to include bias terms. Defaults to ``True``. ``False``
        also drops the GRN offset: the block's ``grn.beta`` is ``None`` and the
        block has no additive weight at all (the bias-free arm, degree-1
        homogeneous with a homogeneous activation and a variance-only norm).
    :type use_bias: bool
    :param dropout_rate: Standard dropout rate. Defaults to 0.0.
    :type dropout_rate: Optional[float]
    :param spatial_dropout_rate: Spatial dropout rate. Defaults to 0.0.
    :type spatial_dropout_rate: Optional[float]
    :param use_gamma: Whether to add the ConvNeXt V1 layer scale after the reduction.
        Defaults to ``False``: the V2 paper (arXiv 2301.00808, Figure 5) drops it as
        redundant once GRN is present, and the reference block has none.
    :type use_gamma: bool
    :param gamma_initial_value: Initial value of every per-channel layer scale, read only
        when ``use_gamma=True``. Defaults to ``1e-6``, the ConvNeXt V1 value (Table 5 of
        arXiv 2201.03545), the only layer scale the ConvNeXt line specifies. Gamma is a
        plain trainable vector: no constraint, no regularizer, so the block contributes no
        term to ``losses`` of its own.
    :type gamma_initial_value: float
    :param use_softorthonormal_regularizer: Whether to apply soft orthonormal
        regularization. Defaults to ``False``.
    :type use_softorthonormal_regularizer: bool
    :param depthwise_initializer: Optional override for the depthwise convolution's
        kernel initializer (a string name or a ``keras.initializers.Initializer``
        instance). ``None`` (default) reproduces the current hardcoded behavior:
        ``TruncatedNormal(mean=0.0, stddev=0.02)``. For an orthonormal depthwise
        init, pass ``keras.initializers.Orthogonal(gain=1.0)``: a depthwise
        ``(K, K, C, 1)`` kernel flattens to a single column, so "orthonormal" here
        means unit-norm (``||w|| = 1.0``); per-channel mutual orthonormality is not
        expressible at channel-multiplier 1. The repo's
        ``OrthonormalInitializer`` / ``HeOrthonormalInitializer`` are 2D-only and
        raise on a 4-D kernel, and ``OrthogonalHypersphereInitializer`` blows the
        norm up, so none of the three works for the depthwise conv; use keras'
        ``Orthogonal(gain=1.0)`` instead. See decisions.md D-002.
    :type depthwise_initializer: Optional[Union[str, keras.initializers.Initializer]]
    :param depthwise_regularizer: Optional override for the depthwise convolution's
        kernel regularizer (a string name or a ``keras.regularizers.Regularizer``
        instance). ``None`` (default) reproduces the current hardcoded behavior:
        ``copy.deepcopy(kernel_regularizer)``.
    :type depthwise_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param kwargs: Additional keyword arguments for the Layer base class.
    """

    EXPANSION_FACTOR = 4
    INITIALIZER_MEAN = 0.0
    INITIALIZER_STDDEV = 0.02
    LAYERNORM_EPSILON = 1e-6
    GRN_EPSILON = 1e-6
    POINTWISE_KERNEL_SIZE = 1
    STRIDES = (1, 1)

    def __init__(
            self,
            kernel_size: Union[int, Tuple[int, int]],
            filters: int,
            activation: Union[str, keras.layers.Activation] = "gelu",
            kernel_regularizer: Optional[keras.regularizers.Regularizer] = None,
            use_bias: bool = True,
            dropout_rate: Optional[float] = 0.0,
            spatial_dropout_rate: Optional[float] = 0.0,
            use_gamma: bool = False,
            gamma_initial_value: float = 1e-6,
            use_softorthonormal_regularizer: bool = False,
            depthwise_initializer: Optional[Union[str, keras.initializers.Initializer]] = None,
            depthwise_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
            normalization_type: str = "layernorm",
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        # Validate inputs
        if isinstance(kernel_size, int):
            if kernel_size <= 0:
                raise ValueError(f"kernel_size must be positive, got {kernel_size}")
        elif isinstance(kernel_size, (tuple, list)):
            if len(kernel_size) != 2 or any(k <= 0 for k in kernel_size):
                raise ValueError(f"kernel_size tuple must have 2 positive values, got {kernel_size}")

        if filters <= 0:
            raise ValueError(f"filters must be positive, got {filters}")

        if dropout_rate is not None and not (0.0 <= dropout_rate <= 1.0):
            raise ValueError(f"dropout_rate must be between 0 and 1, got {dropout_rate}")

        if spatial_dropout_rate is not None and not (0.0 <= spatial_dropout_rate <= 1.0):
            raise ValueError(f"spatial_dropout_rate must be between 0 and 1, got {spatial_dropout_rate}")

        if normalization_type not in ("layernorm", "batchnorm"):
            raise ValueError(
                f"normalization_type must be one of {{'layernorm', 'batchnorm'}}, "
                f"got {normalization_type}"
            )

        # Store configuration parameters
        self.kernel_size = kernel_size
        self.filters = filters
        self.activation_name = deserialize_activation(activation)
        self.kernel_regularizer = kernel_regularizer
        self.use_bias = use_bias
        self.dropout_rate = dropout_rate
        self.spatial_dropout_rate = spatial_dropout_rate
        self.use_gamma = use_gamma
        self.gamma_initial_value = gamma_initial_value
        self.use_softorthonormal_regularizer = use_softorthonormal_regularizer
        # Store the RAW depthwise init/regularizer args verbatim (do NOT pre-resolve to an
        # instance). None => fall back to the current hardcoded behavior at conv-build time;
        # keeping the raw arg lets get_config re-serialize exactly what the caller passed.
        self.depthwise_initializer = depthwise_initializer
        self.depthwise_regularizer = depthwise_regularizer
        self.normalization_type = normalization_type

        # Resolve depthwise init/regularizer with fallback to the historical hardcoded values.
        # When both overrides are None the OFF path is byte-identical to the original.
        _dw_init = (
            self.depthwise_initializer if self.depthwise_initializer is not None
            else keras.initializers.TruncatedNormal(
                mean=self.INITIALIZER_MEAN,
                stddev=self.INITIALIZER_STDDEV
            )
        )
        _dw_reg = (
            self.depthwise_regularizer if self.depthwise_regularizer is not None
            else copy.deepcopy(self.kernel_regularizer)
        )

        # Depthwise convolution layer
        self.conv_1 = keras.layers.DepthwiseConv2D(
            kernel_size=self.kernel_size,
            strides=self.STRIDES,
            padding="same",
            depthwise_initializer=_dw_init,
            use_bias=self.use_bias,
            depthwise_regularizer=_dw_reg,
            name="depthwise_conv"
        )

        # DECISION plan_2026-07-01_8054f023/D-003: direct if/elif, not
        # create_normalization_layer, so the default 'layernorm' path stays byte-identical
        # to the original construction. The 'batchnorm' branch swaps in BiasFreeBatchNorm under the same name. See decisions.md.
        if self.normalization_type == "batchnorm":
            from dl_techniques.layers.norms.bias_free_batch_norm import BiasFreeBatchNorm
            self.norm = BiasFreeBatchNorm(
                epsilon=self.LAYERNORM_EPSILON,
                name="layer_norm"
            )
        else:  # "layernorm" — verbatim original construction, unchanged
            self.norm = keras.layers.LayerNormalization(
                epsilon=self.LAYERNORM_EPSILON,
                center=self.use_bias,
                scale=True,
                name="layer_norm"
            )

        # DECISION plan-2026-10-14T062616-81938e81/D-091: one initializer
        # INSTANCE per pointwise conv. A seedless instance replays one draw at
        # every weight it initializes, so the shared conv_params instance made
        # every block's expand and reduce kernels the same random numbers
        # (r = 1.0, the reduce kernel the expand draw's prefix). Do not put a
        # kernel_initializer instance back into conv_params.
        def pointwise_initializer() -> keras.initializers.Initializer:
            return keras.initializers.TruncatedNormal(
                mean=self.INITIALIZER_MEAN,
                stddev=self.INITIALIZER_STDDEV
            )

        # Prepare convolution parameters (the initializer is per conv, above)
        conv_params = {
            "kernel_size": self.POINTWISE_KERNEL_SIZE,
            "padding": "same",
            "use_bias": self.use_bias,
            "kernel_regularizer": copy.deepcopy(self.kernel_regularizer)
        }

        # Apply soft orthonormal regularizer if requested
        if self.use_softorthonormal_regularizer:
            conv_params["kernel_regularizer"] = (
                SoftOrthonormalConstraintRegularizer(
                    lambda_coefficient=1.0,
                    l1_coefficient=1e-5,
                    l2_coefficient=0.0,
                    use_matrix_scaling=True
                )
            )

        # First pointwise convolution (expansion)
        self.conv_2 = keras.layers.Conv2D(
            filters=self.filters * self.EXPANSION_FACTOR,
            name="expand_conv",
            kernel_initializer=pointwise_initializer(),
            **conv_params
        )

        # Second pointwise convolution (reduction)
        self.conv_3 = keras.layers.Conv2D(
            filters=self.filters,
            name="reduce_conv",
            kernel_initializer=pointwise_initializer(),
            **conv_params
        )

        # Activation layer
        self.activation_layer = keras.layers.Activation(
            substitute_exact(self.activation_name),  # D-277: float64-exact, bit-identical to stock at float32
            name="activation"
        )

        # Global Response Normalization (GRN) - key feature of ConvNeXt V2
        # DECISION plan-2026-11-03T221936-98b866fb/D-036: gamma starts at ZERO, as in the
        # reference (facebookresearch/ConvNeXt-V2 models/utils.py GRN: `self.gamma =
        # nn.Parameter(torch.zeros(1, 1, 1, dim))`, beta zeros too), so GRN is exactly the
        # identity at initialization. Do NOT leave the layer's own default of 'ones' here, and
        # do NOT change that default instead: it is the layer's documented choice and the
        # norms factory, the ConvUNext stem and every other GRN user would move with it for no
        # paper claim on them. The block is where the paper puts the zero init.
        # DECISION plan-2026-11-03T221936-98b866fb/D-039: the GRN offset `beta` follows the
        # block's `use_bias`. A block built with `use_bias=False` has NO `beta` weight, because
        # `beta` is an additive constant and a model that holds one is not bias-free
        # (f(a*x) != a*f(x)), documented exception or not. Do NOT keep a trainable beta on the
        # bias-free arm and list it as an exception (that was D-GAP-1; trained V2 denoisers read
        # a degree-1 error of 1e-2 to 3e-2 through it), and do NOT add a separate `use_beta`
        # argument (a second switch for the same fact, kept in step by hand). With `use_bias=True`
        # the block is the paper's: gamma and beta both at zero.
        self.grn = GlobalResponseNormalization(
            epsilon=self.GRN_EPSILON,
            gamma_initializer="zeros",
            use_beta=self.use_bias,
            name="global_response_norm"
        )

        # Dropout layers
        if self.dropout_rate is not None and self.dropout_rate > 0:
            self.dropout = keras.layers.Dropout(
                self.dropout_rate,
                name="dropout"
            )
        else:
            self.dropout = keras.layers.Lambda(
                lambda x: x,
                name="no_dropout"
            )

        if self.spatial_dropout_rate is not None and self.spatial_dropout_rate > 0:
            self.spatial_dropout = keras.layers.SpatialDropout2D(
                self.spatial_dropout_rate,
                name="spatial_dropout"
            )
        else:
            self.spatial_dropout = keras.layers.Lambda(
                lambda x: x,
                name="no_spatial_dropout"
            )

        # Optional layer scale (off by default: the V2 paper removes it). When asked for
        # it is ConvNextV1Block's: 1e-6, no constraint, no regularizer (D-033, D-036).
        # Constraint=None must be explicit: LayerScale's own default is "non_neg".
        if self.use_gamma:
            self.gamma = LayerScale(
                multiplier_type="CHANNEL",
                regularizer=None,
                initializer=keras.initializers.Constant(self.gamma_initial_value),
                constraint=None,
                name="gamma_scale"
            )
        else:
            self.gamma = keras.layers.Lambda(
                lambda x: x,
                name="no_gamma"
            )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """
        Build the layer and all its sub-layers.

        CRITICAL: Explicitly build each sub-layer for robust serialization.
        This ensures all weight variables exist before weight restoration.

            :param input_shape: Shape tuple of the input tensor.
        """
        # Build sub-layers in computational order for proper shape propagation

        self.conv_1.build(input_shape)

        # Shape after depthwise conv (same as input since stride=1, padding='same')
        post_depthwise_shape = input_shape

        self.norm.build(post_depthwise_shape)

        self.conv_2.build(post_depthwise_shape)

        # Shape after expansion
        expansion_shape = list(post_depthwise_shape)
        expansion_shape[-1] = self.filters * self.EXPANSION_FACTOR
        expansion_shape = tuple(expansion_shape)

        self.activation_layer.build(expansion_shape)

        self.grn.build(expansion_shape)

        self.dropout.build(expansion_shape)
        self.spatial_dropout.build(expansion_shape)

        self.conv_3.build(expansion_shape)

        # Final shape after reduction
        final_shape = list(expansion_shape)
        final_shape[-1] = self.filters
        final_shape = tuple(final_shape)

        self.gamma.build(final_shape)

        # Always call parent build at the end
        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """
        Forward pass of the ConvNextV2 block.

            :param inputs: Input tensor of shape (batch_size, height, width, channels).
            :param training: Boolean indicating whether in training mode.

            :return: Output tensor of shape (batch_size, height, width, filters).
        """
        x = self.conv_1(inputs, training=training)

        x = self.norm(x, training=training)

        x = self.conv_2(x, training=training)

        x = self.activation_layer(x, training=training)

        x = self.grn(x, training=training)

        x = self.dropout(x, training=training)
        x = self.spatial_dropout(x, training=training)

        x = self.conv_3(x, training=training)

        x = self.gamma(x, training=training)

        return x

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """
        Compute the output shape of the ConvNextV2 block.

            :param input_shape: Shape tuple representing input shape
                (batch_size, height, width, channels).

            :return: Output shape tuple (batch_size, height, width, filters).

        """
        if isinstance(input_shape, list):
            return [self.compute_output_shape(shape) for shape in input_shape]

        if len(input_shape) != 4:
            raise ValueError(f"Expected 4D input tensor, got shape: {input_shape}")

        # Extract dimensions (NHWC format)
        batch_size, height, width, _ = input_shape

        # Output channels determined by the filters parameter
        # Height and width remain the same due to stride=1 and padding='same'
        return (batch_size, height, width, self.filters)

    def get_config(self) -> Dict[str, Any]:
        """
        Return configuration for serialization.

        Returns ALL constructor parameters for proper serialization.

            :return: Dictionary containing the layer configuration.
        """
        config = super().get_config()
        config.update({
            "kernel_size": self.kernel_size,
            "filters": self.filters,
            # DECISION plan_2026-06-21_eb7fd829/D-001: serialize a layer-instance
            # activation via keras.layers.serialize so it round-trips; a string activation stays a raw string for checkpoint compat. See decisions.md.
            "activation": serialize_activation(self.activation_name),
            "kernel_regularizer": keras.regularizers.serialize(self.kernel_regularizer),
            "use_bias": self.use_bias,
            "dropout_rate": self.dropout_rate,
            "spatial_dropout_rate": self.spatial_dropout_rate,
            "use_gamma": self.use_gamma,
            "gamma_initial_value": self.gamma_initial_value,
            "use_softorthonormal_regularizer": self.use_softorthonormal_regularizer,
            "depthwise_initializer": keras.initializers.serialize(self.depthwise_initializer),
            "depthwise_regularizer": keras.regularizers.serialize(self.depthwise_regularizer),
            "normalization_type": self.normalization_type,
        })
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ConvNextV2Block":
        """
        Create layer from configuration dictionary.

            :param config: Configuration dictionary.

            :return: ConvNextV2Block instance.
        """
        # Make a copy to avoid modifying the original config
        config_copy = config.copy()

        # Deserialize the kernel_regularizer if it exists
        if "kernel_regularizer" in config_copy and config_copy["kernel_regularizer"] is not None:
            config_copy["kernel_regularizer"] = keras.regularizers.deserialize(
                config_copy["kernel_regularizer"]
            )

        # Deserialize the depthwise init/regularizer overrides when present and non-None
        if "depthwise_initializer" in config_copy and config_copy["depthwise_initializer"] is not None:
            config_copy["depthwise_initializer"] = keras.initializers.deserialize(
                config_copy["depthwise_initializer"]
            )
        if "depthwise_regularizer" in config_copy and config_copy["depthwise_regularizer"] is not None:
            config_copy["depthwise_regularizer"] = keras.regularizers.deserialize(
                config_copy["depthwise_regularizer"]
            )

        return cls(**config_copy)

# ---------------------------------------------------------------------
