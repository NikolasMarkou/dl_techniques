"""Global Response Normalization (GRN), generalized to any input rank from 2 upward.

GRN comes from ConvNeXt V2. It makes channels compete. Each channel is scored by
its own magnitude. That score is divided by the mean score across channels, and
the input is reweighted by the result. Weak channels are damped and strong ones
are amplified.

Computation
-----------

For an input ``X`` of rank ``N >= 2``, with the channel axis last (rank 5 and up,
video or volumetric maps, reduce every axis between batch and channels the same
way; owner item O12):

1. Per-channel score, reduced over axes ``1 .. N - 2``::

       norm_c = sqrt(sum(X_c ** 2) + epsilon)

   ``epsilon`` is added INSIDE the square root, not outside it. So ``norm_c`` is
   never below ``sqrt(epsilon)``, and it is slightly above the exact ``||X_c||_2``.
2. Mean across channels: ``mu = mean(norm_c)``.
3. Normalized score: ``norm'_c = norm_c / (mu + epsilon)``.
4. Output: ``Y = X + gamma * (X * norm') + beta``, with ``gamma`` and ``beta``
   broadcast over the reduced axes.

Rank 2 is a degenerate case. The reduction axes are ``range(1, 1)``, an empty
tuple, and summing over no axis is the identity. ``norm_c`` therefore becomes
``sqrt(x ** 2 + epsilon)``, which is each element's own absolute value. Measured at
float32 on the input ``[[3.0, -4.0]]``: ``norm_c`` is ``[[3.0, 4.0]]``. The
layer OUTPUT on that input is ``[[5.571428, -8.571427]]``, because ``gamma``
initializes to ones and the residual ``X`` is added back.

Masking
-------

``call(inputs, mask=...)`` takes a Keras mask over the leading axes (``(B, T)``
for ``(B, T, C)``, ``(B, H, W)`` for ``(B, H, W, C)``). The score of step 1 then
sums the real positions only, so padding content does not move a real
position, and a masked sample's real positions equal the run on its real part
alone (owner item O11, ``plan-2026-12-11T133644-321957aa/D-013``). The mask is
handed on unchanged. Without a mask the computation is the one above, bit for
bit.

Weights
-------

``gamma`` and ``beta`` have shape ``(1,) * (rank - 1) + (channels,)``. Measured:
a ``(2, 4, 5, 6)`` input gives ``(1, 1, 1, 6)``. Passing ``use_beta=False``
creates no ``beta`` weight at all, leaving the layer with one weight instead of
two.

References
----------

[1] Woo, S., et al. (2023). "ConvNeXt V2: Co-designing and Scaling ConvNets with
    Masked Autoencoders". CVPR 2023, pp. 16133-16142. arXiv:2301.00808
[2] Liu, Z., et al. (2022). "A ConvNet for the 2020s". CVPR 2022.
    arXiv:2201.03545
"""

import keras
from typing import Any, Dict, Optional, Union, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.dtype_policy import statistics_dtype
from dl_techniques.layers.norms._common import (
    require_bool, require_keras_spec, require_positive,
)
from dl_techniques.layers.norms._masking import mask_weights

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.norms.global_response_norm")
class GlobalResponseNormalization(keras.layers.Layer):
    """Global Response Normalization for any input rank from 2 upward.

    Scores each channel by its L2 magnitude over the spatial or sequence axes.
    That score is divided by the mean score across channels, and the input is
    reweighted by the result. A learnable ``gamma`` scales the reweighted term,
    an optional ``beta`` offsets it, and the input is added back as a residual::

        Y = X + gamma * (X * (norm_c / (mean(norm) + epsilon))) + beta

    The output has the same shape as the input.

    **Masking.** The per-channel score is reduced over the spatial or sequence
    axes, so without a mask changing one ``(sample, token)`` slot moves the other
    positions of that sample
    (``test_the_norms_propagate_masks.py::test_the_token_coupled_exclusions_really_leak``).
    Given a Keras mask, ``call()`` sums only the real positions, so
    ``supports_masking`` is ``True`` and the mask is handed on
    (``test_masked_statistics_padding_content_moves_no_real_position``).

    **Architecture Overview:**

    .. code-block:: text

            inputs (X): (B, ..., C)
                            │
                            ├─────────────────────────────────┐
                            │                                 │
                            │                           ┌─────┤
                            │                           │     │
                            ▼                           │     │
           ┌─────────────────────────────────┐          │     │
           │ per-channel L2 over spatial     │          │     │
           │ axes: sqrt(sum(X^2) + epsilon)  │          │     │
           └────────────────┬────────────────┘          │     │
                            │ norm: (B, 1..., C)        │     │
                            ▼                           │     │
           ┌─────────────────────────────────┐          │     │
           │ mean over channels, then        │          │     │
           │ divide: norm / (mean + epsilon) │          │     │
           └────────────────┬────────────────┘          │     │
                            │ norm': (B, 1..., C)       │     │
                            ▼                           ▼     │
           ┌────────────────────────────────────────────────┐ │
           │ gamma * (X * norm')                            │ │
           │ plus beta, when use_beta=True (optional)       │ │
           └───────────────────────┬────────────────────────┘ │
                                   │                          │
                                   ▼                          ▼
           ┌──────────────────────────────────────────────────────┐
           │ residual add: Y = X + transformed                    │
           └──────────────────────────┬───────────────────────────┘
                                      │
                                      ▼
                          output (Y): (B, ..., C)

    :param epsilon: Constant added inside the square root and to the mean before
        dividing. Must be positive. Defaults to 1e-6.
    :type epsilon: float
    :param gamma_initializer: Initializer for the ``gamma`` scale weight.
        Defaults to ``'ones'``. The ConvNeXt V2 paper initializes gamma to zero,
        which makes GRN an identity at initialization; pass ``'zeros'`` to
        reproduce that. ``ConvNextV2Block`` does
        (``plan-2026-11-03T221936-98b866fb/D-036``), so the
        block follows the paper while this layer's default is unchanged.
    :type gamma_initializer: Union[str, keras.initializers.Initializer]
    :param beta_initializer: Initializer for the ``beta`` offset weight. Defaults
        to ``'zeros'``. Ignored when ``use_beta=False``.
    :type beta_initializer: Union[str, keras.initializers.Initializer]
    :param gamma_regularizer: Optional regularizer for ``gamma``.
    :type gamma_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param beta_regularizer: Optional regularizer for ``beta``.
    :type beta_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param activity_regularizer: Optional regularizer for the layer output.
    :type activity_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param use_beta: Whether to create the trainable offset ``beta``. Defaults to
        ``True``, which keeps existing ConvNeXt V2 checkpoints loadable. Pass
        ``False`` for a bias-free layer: no ``beta`` weight is created
        (``layer.beta is None``) and the output becomes
        ``Y = X + gamma * (X * norm')``.
    :type use_beta: bool

    :ivar gamma: Scale weight of shape ``(1,) * (rank - 1) + (channels,)``.
        ``None`` until ``build()`` runs.
    :vartype gamma: Optional[keras.Variable]
    :ivar beta: Offset weight of the same shape as ``gamma``, or ``None`` when
        ``use_beta=False``.
    :vartype beta: Optional[keras.Variable]

    :raises ValueError: If epsilon is not positive.
    :raises ValueError: If the input rank is below 2.
    :raises ValueError: If the channel dimension is undefined.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import GlobalResponseNormalization

        x = keras.random.normal((2, 8, 8, 16))
        y = GlobalResponseNormalization()(x)
    """

    def __init__(
        self,
        epsilon: float = 1e-6,
        gamma_initializer: Union[str, keras.initializers.Initializer] = 'ones',
        beta_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
        gamma_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
        beta_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
        activity_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
        use_beta: bool = True,
        **kwargs: Any
    ) -> None:
        """Initialize the layer.

        :param epsilon: Constant used for numerical stability. Must be positive.
        :type epsilon: float
        :param gamma_initializer: Initializer for the ``gamma`` scale weight.
        :type gamma_initializer: Union[str, keras.initializers.Initializer]
        :param beta_initializer: Initializer for the ``beta`` offset weight.
            Ignored when ``use_beta=False``.
        :type beta_initializer: Union[str, keras.initializers.Initializer]
        :param gamma_regularizer: Regularizer for ``gamma``.
        :type gamma_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
        :param beta_regularizer: Regularizer for ``beta``.
        :type beta_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
        :param activity_regularizer: Regularizer for the layer output.
        :type activity_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
        :param use_beta: Whether to create the trainable offset ``beta``.
            ``False`` creates no ``beta`` weight and drops the additive term.
        :type use_beta: bool
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If epsilon is not positive.
        :raises TypeError: If epsilon is not a real number, use_beta is not a bool,
            or an initializer or regularizer is not a Keras identifier type.
        """
        # activity_regularizer is a base-Layer constructor argument, so it is
        # forwarded rather than assigned afterwards. Plain assignment also works,
        # through the inherited property setter, but forwarding is the idiom the
        # rest of this package uses. Its type is checked first: the base Layer would
        # report a bool as Keras' ValueError.
        super().__init__(
            activity_regularizer=require_keras_spec("activity_regularizer", activity_regularizer),
            **kwargs,
        )

        require_positive("epsilon", epsilon)

        self.epsilon = epsilon
        self.use_beta = require_bool("use_beta", use_beta)
        self.gamma_initializer = keras.initializers.get(
            require_keras_spec("gamma_initializer", gamma_initializer))
        self.beta_initializer = keras.initializers.get(
            require_keras_spec("beta_initializer", beta_initializer))
        self.gamma_regularizer = keras.regularizers.get(
            require_keras_spec("gamma_regularizer", gamma_regularizer))
        self.beta_regularizer = keras.regularizers.get(
            require_keras_spec("beta_regularizer", beta_regularizer))

        self.gamma = None
        self.beta = None

        # With a mask, call() sums the real positions only (owner item O11), so
        # the mask stays valid on the output.
        self.supports_masking = True

        logger.debug(f"Initialized GlobalResponseNormalization with epsilon={epsilon}")

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create ``gamma``, and ``beta`` when ``use_beta`` is set.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :raises ValueError: If the input rank is below 2.
        :raises ValueError: If the channel dimension is undefined.
        """
        if self.built:
            return

        rank = len(input_shape)
        if rank < 2:
            raise ValueError(
                f"Input rank must be at least 2 (batch, [dims...], channels), "
                f"got rank {rank}"
            )

        channels = input_shape[-1]
        if channels is None:
            raise ValueError("The channel/feature dimension (last axis) must be defined.")

        logger.debug(f"Building GlobalResponseNormalization for rank {rank} with {channels} channels")

        # Leading axes are 1 so the weights broadcast over the reduced axes.
        param_shape = (1,) * (rank - 1) + (channels,)

        self.gamma = self.add_weight(
            name="gamma",
            shape=param_shape,
            initializer=self.gamma_initializer,
            regularizer=self.gamma_regularizer,
            trainable=True,
        )
        # use_beta=False drops the trainable offset entirely, leaving the layer
        # with no additive term. The default True keeps existing ConvNeXt V2
        # checkpoints loadable.
        if self.use_beta:
            self.beta = self.add_weight(
                name="beta",
                shape=param_shape,
                initializer=self.beta_initializer,
                regularizer=self.beta_regularizer,
                trainable=True,
            )
        else:
            self.beta = None

        logger.debug("GlobalResponseNormalization build completed")

        super().build(input_shape)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None,
        mask: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        """Apply global response normalization.

        :param inputs: Input tensor of shape ``(batch, ..., channels)``.
        :type inputs: keras.KerasTensor
        :param training: Training-mode flag. Unused; the layer behaves the same
            in both modes and the argument is kept for API compatibility.
        :type training: Optional[bool]
        :param mask: Keras mask marking the real positions, shaped like a
            leading prefix of the input, or ``None``. With a mask the channel
            score sums the real positions only. ``None`` runs the unmasked
            computation unchanged.
        :type mask: Optional[keras.KerasTensor]

        :return: Tensor of the same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        # Statistics dtype: the channel scores are sums of squares over every
        # spatial position. Under mixed_float16 a 56x56 map at RMS 5 overflows
        # fp16 (max 65504) and the output becomes inf/inf. The weights are cast
        # to the same dtype so the reweighting does not drag the result back down.
        out_dtype = inputs.dtype
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        rank = keras.ops.ndim(x_stat)

        # Step 1: L2 norm over the spatial or sequence axes.
        # Rank 3 (batch, seq, features) reduces axis (1,).
        # Rank 4 (batch, h, w, channels) reduces axes (1, 2).
        # Rank 2 (batch, features) reduces an EMPTY tuple. Summing over no axis
        # is the identity, so norm becomes sqrt(x ** 2 + epsilon), the element's own
        # absolute value.
        axes_to_reduce = tuple(range(1, rank - 1))
        squares = keras.ops.square(x_stat)
        if mask is not None:
            # Padding contributes an exact 0 to every channel score.
            squares = squares * mask_weights(mask, x_stat)[0]
        norm = keras.ops.sqrt(
            keras.ops.sum(
                squares,
                axis=axes_to_reduce,
                keepdims=True) + self.epsilon
        )

        # Step 2: divide by the mean norm across channels.
        mean_norm = keras.ops.mean(norm, axis=-1, keepdims=True)
        normalized_norm = norm / (mean_norm + self.epsilon)

        # Step 3: reweight, then add the input back. norm, gamma and beta all
        # broadcast against the input shape.
        transformed = keras.ops.cast(self.gamma, stat_dtype) * (x_stat * normalized_norm)
        if self.beta is not None:
            transformed = transformed + keras.ops.cast(self.beta, stat_dtype)
        output = x_stat + transformed

        return keras.ops.cast(output, out_dtype)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the output shape, which equals the input shape.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :return: The same shape tuple that was passed in.
        :rtype: Tuple[Optional[int], ...]
        """
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the configuration needed to rebuild this layer.

        :return: Dictionary holding every constructor argument.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "epsilon": float(self.epsilon),
            "use_beta": self.use_beta,
            "gamma_initializer": keras.initializers.serialize(self.gamma_initializer),
            "beta_initializer": keras.initializers.serialize(self.beta_initializer),
            "gamma_regularizer": keras.regularizers.serialize(self.gamma_regularizer),
            "beta_regularizer": keras.regularizers.serialize(self.beta_regularizer),
            "activity_regularizer": keras.regularizers.serialize(self.activity_regularizer),
        })
        return config

# ---------------------------------------------------------------------
