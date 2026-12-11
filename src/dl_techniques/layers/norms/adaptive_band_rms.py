"""AdaptiveBandRMSNorm: RMS normalization with an input-adaptive band scale.

``AdaptiveBandRMSNorm`` divides an input by its RMS over the normalization axes, then
multiplies by a scale constrained to ``[1 - max_band_width, 1]``. The scale is
not a free weight. It is computed from the
input's own magnitude, so the layer picks a different point in the band for
different inputs.

Computation
-----------

For an input ``x`` reduced over ``axis``::

    rms           = sqrt(mean(x ** 2) + epsilon)
    normalized    = x / rms
    rms_stats     = mean(rms) over every non-batch axis    -> (batch, 1)
    log_rms       = log(rms_stats)
    band_logits   = Dense(num_params)(log_rms)
    scale         = (1 - max_band_width) + max_band_width * sigmoid(5.0 * band_logits)
    output        = normalized * scale

The log transform is applied to the aggregate RMS before the ``Dense``. RMS
magnitudes are long-tailed, and taking the log compresses that tail into a range
a linear projection handles well.

With a Keras mask (``call(inputs, mask=...)``, owner item O11,
``plan-2026-12-11T133644-321957aa/D-013``) every ``mean`` above that crosses an
axis the mask varies along becomes ``sum(t * w) / max(sum(w), 1)`` over the real
positions ``w``, and ``rms_stats`` averages the real positions only, falling back
to the plain mean for a sample with no real position. Without a mask the
computation is the one above, bit for bit.

The default ``band_initializer="zeros"`` makes the ``Dense`` output zero, and
``sigmoid(0) = 0.5``, so the initial scale is the MIDPOINT of the band, not its
top: the output RMS starts at ``1 - max_band_width / 2`` for every row, to
float32 rounding. Both ends of the band are reachable during training: a
``Dense`` bias of ``-5`` or ``+5`` puts the output RMS within float32 rounding
of ``1 - max_band_width`` or ``1``.

Statistics run in ``statistics_dtype(input_dtype)`` (defined in
``dl_techniques.utils.dtype_policy``). That is float32 for float16 and float32
inputs, and float64 under a float64 policy. A
hardcoded ``"float32"`` would be wrong there: on a float64 input whose
entries collapse onto one float32 value, such as ``[[1e8+1, 1e8+2, 1e8+3,
1e8+4]]``, float32 statistics return a constant row while float64 statistics
keep the entries apart.
``test_the_norm_statistics_follow_the_dtype_policy.py::test_statistics_follow_the_dtype_policy``
pins it.

References
----------

[1] Zhang, B., & Sennrich, R. (2019). "Root Mean Square Layer Normalization."
    Advances in Neural Information Processing Systems, 32.
    https://arxiv.org/abs/1910.07467
"""

import keras
from typing import Any, Dict, Optional, Union, Tuple, List

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.dtype_policy import statistics_dtype
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import BAND_SIGMOID_GAIN
from dl_techniques.layers.norms._common import (
    AxisSpec, canonical_axis, require_keras_spec, require_open_unit, require_positive,
    resolve_axes,
)
from dl_techniques.layers.norms._masking import mask_weights, masked_mean

# ---------------------------------------------------------------------


class _AdaptiveBandRMSBase(keras.layers.Layer):
    """The shared implementation of ``AdaptiveBandRMSNorm`` and ``MeanCenteredAdaptiveBandRMSNorm``.

    A subclass sets ``_CENTER``. When it is ``True`` the input is centered over
    ``axis`` before the RMS is taken; that is the only branch. The two classes
    are siblings, never parent and child, for the reason recorded at
    ``_RMSNormBase`` (DECISION plan-2026-12-11T080448-328a5896/D-003). The
    parameters, weights and errors are documented on the two public classes.
    """

    #: Whether ``call()`` subtracts the mean over ``axis`` first. Set by each
    #: public subclass.
    _CENTER: bool

    def __init__(
        self,
        max_band_width: float = 0.1,
        axis: AxisSpec = -1,
        epsilon: float = 1e-7,
        band_initializer: Union[str, keras.initializers.Initializer] = "zeros",
        band_regularizer: Optional[keras.regularizers.Regularizer] = None,
        **kwargs: Any
    ) -> None:
        """Store the configuration and validate it.

        No weight is created here. The internal ``Dense`` needs the input shape,
        so it is built in ``build()``.

        :param max_band_width: Band thickness, in ``(0, 1)``.
        :type max_band_width: float
        :param axis: Normalization axis or axes.
        :type axis: AxisSpec
        :param epsilon: Positive numerical constant.
        :type epsilon: float
        :param band_initializer: Initializer for the ``Dense`` kernel.
        :type band_initializer: Union[str, keras.initializers.Initializer]
        :param band_regularizer: Regularizer for the ``Dense`` kernel.
        :type band_regularizer: Optional[keras.regularizers.Regularizer]
        :param kwargs: Forwarded to ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If max_band_width or epsilon is out of range.
        :raises TypeError: If axis is not an int or a sequence of ints, or another
            argument has the wrong type (a bool where a number is expected).
        """
        super().__init__(**kwargs)

        # Validate inputs early
        self._validate_config(max_band_width, epsilon)

        # Store ALL configuration - required for get_config()
        self.max_band_width = float(max_band_width)
        self.axis = canonical_axis(axis, allow_sequence=True)
        self.epsilon = epsilon
        self.band_initializer = keras.initializers.get(
            require_keras_spec("band_initializer", band_initializer)
        )
        self.band_regularizer = keras.regularizers.get(
            require_keras_spec("band_regularizer", band_regularizer)
        )

        # Shape computation results (set in build)
        self._param_shape = None
        self._scaling_axes = None

        # The Dense width depends on the input shape, so the sub-layer cannot be
        # created here. build() creates and builds it.
        self.dense_layer = None

        # With a mask, call() reduces over the real positions only (owner item O11),
        # so the mask stays valid on the output.
        self.supports_masking = True

        logger.debug(
            f"Initialized {type(self).__name__}: "
            f"max_band_width={max_band_width}, "
            f"axis={axis}, "
            f"epsilon={epsilon}"
        )

    def _validate_config(self, max_band_width: float, epsilon: float) -> None:
        """Reject an out-of-range band width or a non-positive epsilon.

        ``canonical_axis`` checks the axis TYPE in ``__init__``. Whether the axis
        is in bounds, and whether it names the batch dimension, needs the input
        rank and is checked in ``build()``.

        :param max_band_width: Band thickness to validate.
        :type max_band_width: float
        :param epsilon: Epsilon value to validate.
        :type epsilon: float

        :raises TypeError: If max_band_width or epsilon is not a real number.
        :raises ValueError: If max_band_width is not strictly between 0 and 1.
        :raises ValueError: If epsilon is not positive.
        """
        require_open_unit("max_band_width", max_band_width)
        require_positive("epsilon", epsilon)

    def _compute_param_shape_and_axes(
        self,
        input_shape: Tuple[Optional[int], ...],
        resolved_axes: Tuple[int, ...],
    ) -> Tuple[Tuple[int, ...], List[int]]:
        """Decide the broadcast shape of the scale, and which axes get their own scale.

        The returned ``param_shape`` excludes the batch dimension. Its product is
        the ``Dense`` width. A normalized axis contributes its own size; every
        other non-batch axis contributes 1, so the scale broadcasts along it.

        One case is special. When every non-batch axis is normalized and the rank
        is above 2, ``param_shape`` is all ones and the layer gets a single
        broadcasting scale. That spelling is the only multi-axis one that
        survives a resolution change, because ``units`` is then 1.

        :param input_shape: Shape of the input tensor, including the batch
            dimension.
        :type input_shape: Tuple[Optional[int], ...]
        :param resolved_axes: The axes ``resolve_axes`` returned in ``build()``:
            non-negative, ascending, unique, and never the batch axis. The bounds,
            duplicate and batch-axis checks live there, not here.
        :type resolved_axes: Tuple[int, ...]

        :return: ``(param_shape, scaling_axes)``. ``param_shape`` is the scale's
            shape without the batch dimension; ``scaling_axes`` lists the axes
            that get an independent scale.
        :rtype: Tuple[Tuple[int, ...], List[int]]

        :raises ValueError: If a normalized axis has an undefined (None) size.
        """
        rank = len(input_shape)

        # Check for global normalization (all non-batch axes)
        is_global = (
            rank > 2 and
            len(resolved_axes) == rank - 1
        )

        if is_global:
            # Global normalization: single parameter broadcasts everywhere
            param_shape = [1] * (rank - 1)
            scaling_axes = []
            return tuple(param_shape), scaling_axes

        # Compute parameter shape for non-global cases
        param_shape = []
        scaling_axes = []

        # Start at 1: the batch dimension never gets a scale of its own.
        for i in range(1, rank):
            if i in resolved_axes:
                if input_shape[i] is None:
                    raise ValueError(
                        f"Normalized axis {i} has an undefined (None) size; "
                        f"{type(self).__name__} needs a static dimension to size its "
                        f"scaling Dense layer. Got input_shape={input_shape}."
                    )
                param_shape.append(input_shape[i])
                scaling_axes.append(i)
            else:
                param_shape.append(1)

        return tuple(param_shape), scaling_axes

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create and build the internal ``Dense``, sized from the input shape.

        The ``Dense`` width is the product of ``param_shape``, so it depends on
        the input shape. That is why the sub-layer is created here rather than in
        ``__init__``. It also means a normalized axis whose size varies between
        calls locks the layer to its build-time value; see the class docstring's
        resolution-lock warning.

        The ``Dense`` input is always ``(None, 1)``, because the aggregated
        log-RMS is one number per sample.

        :param input_shape: Shape tuple of the input tensor. The batch dimension
            may be None.
        :type input_shape: Tuple[Optional[int], ...]

        :raises ValueError: If the axis configuration is invalid for this rank.
        """
        # Raises on an axis this input rank cannot have, on a repeated axis and on
        # the batch axis, before anything else runs.
        resolved_axes = resolve_axes(
            self.axis,
            len(input_shape),
            owner=type(self).__name__,
            sort=True,
        )
        if self.built:
            return

        # Compute parameter configuration
        self._param_shape, self._scaling_axes = self._compute_param_shape_and_axes(
            input_shape, resolved_axes
        )

        # Calculate number of scaling parameters needed
        num_params = 1
        for dim in self._param_shape:
            if dim is not None:
                num_params *= dim

        # Create dense layer for log-RMS to scaling-parameter projection
        self.dense_layer = keras.layers.Dense(
            units=num_params,
            kernel_initializer=self.band_initializer,
            kernel_regularizer=self.band_regularizer,
            use_bias=True,
            # The owner's policy, not the global one: a per-layer
            # dtype="float64" would otherwise build this Dense at float32.
            dtype=self.dtype_policy,
            name="band_dense"
        )

        # Build the dense layer explicitly
        # Input is always [batch, 1] for aggregated log-RMS statistics
        log_rms_input_shape = (None, 1)
        self.dense_layer.build(log_rms_input_shape)

        logger.debug(
            f"Built {type(self).__name__}: param_shape={self._param_shape}, "
            f"num_params={num_params}, dense_input_shape={log_rms_input_shape}"
        )

        # Always call parent build at the end
        super().build(input_shape)

    def _aggregate_rms_statistics(
        self,
        rms_tensor: keras.KerasTensor,
        position_weights: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        """Reduce the RMS tensor to one number per sample.

        The ``Dense`` takes a single statistic per sample, so the per-position
        RMS values are averaged over every non-batch axis and reshaped to
        ``(batch, 1)``. This reduction mixes every position of a sample, which is
        why a mask has to reach it: with ``position_weights`` the average runs
        over the real positions only, and a sample with no real position falls
        back to the plain average.

        :param rms_tensor: RMS tensor produced with ``keepdims=True``, so it has
            the same rank as the input.
        :type rms_tensor: keras.KerasTensor
        :param position_weights: 0/1 weights of ``rms_tensor``'s shape marking
            the positions that hold a real entry, or ``None`` without a mask.
        :type position_weights: Optional[keras.KerasTensor]

        :return: Aggregated statistics of shape ``(batch, 1)``.
        :rtype: keras.KerasTensor
        """
        # Aggregate over all non-batch dimensions
        aggregation_axes = list(range(1, len(rms_tensor.shape)))

        if aggregation_axes:
            rms_stats = keras.ops.mean(rms_tensor, axis=aggregation_axes, keepdims=True)
            if position_weights is not None:
                count = keras.ops.sum(
                    position_weights, axis=aggregation_axes, keepdims=True
                )
                rms_stats = keras.ops.where(
                    count > 0,
                    masked_mean(rms_tensor, position_weights, aggregation_axes),
                    rms_stats,
                )
        else:
            # Handle edge case of 1D input (batch,)
            rms_stats = rms_tensor

        # Ensure shape is [batch, 1] for dense layer
        return keras.ops.reshape(rms_stats, [-1, 1])

    def _reshape_scaling_factors(
        self,
        scaling_factors: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Reshape the ``Dense`` output so it broadcasts against the input.

        The target is ``(batch,) + param_shape``, with the batch size read at
        call time so a dynamic batch works.

        :param scaling_factors: Dense output of shape ``(batch, num_params)``.
        :type scaling_factors: keras.KerasTensor

        :return: The same values shaped ``(batch,) + param_shape``.
        :rtype: keras.KerasTensor
        """
        batch_size = keras.ops.shape(scaling_factors)[0]
        target_shape = [batch_size] + list(self._param_shape)
        return keras.ops.reshape(scaling_factors, target_shape)

    def _mean_over_axis(
        self,
        values: keras.KerasTensor,
        weights: Optional[keras.KerasTensor],
    ) -> keras.KerasTensor:
        """Average ``values`` over ``axis``, over the real positions when weighted.

        :param values: Tensor of the input's shape.
        :type values: keras.KerasTensor
        :param weights: 0/1 weights of the input's shape, or ``None`` for the
            plain mean.
        :type weights: Optional[keras.KerasTensor]

        :return: The mean with ``keepdims=True``.
        :rtype: keras.KerasTensor
        """
        if weights is None:
            return keras.ops.mean(values, axis=self.axis, keepdims=True)
        return masked_mean(values, weights, self.axis)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None,
        mask: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        """Apply RMS normalization and the input-adaptive band scale.

        When ``_CENTER`` is set the input is centered over ``axis`` first, and
        the RMS, and therefore the aggregate that drives the ``Dense``, is
        that of the centered tensor.

        :param inputs: Input tensor of any rank from 2 upward. Normalization runs
            along the axes given at construction.
        :type inputs: keras.KerasTensor
        :param training: Forwarded to the internal ``Dense``. That ``Dense`` has
            no training-dependent behaviour, so the two modes agree.
        :type training: Optional[bool]
        :param mask: Keras mask marking the real positions, shaped like a
            leading prefix of the input (``(B, T)`` for ``(B, T, F)``), or
            ``None``. With a mask, every statistic is taken over the real
            positions only, so a real position's output does not depend on the
            padding. ``None`` runs the unmasked computation unchanged.
        :type mask: Optional[keras.KerasTensor]

        :return: Normalized tensor, same shape and dtype as ``inputs``. Its RMS
            lies in ``[1 - max_band_width, 1]``, up to the epsilon term.
        :rtype: keras.KerasTensor
        """
        # Store original dtype for casting back
        out_dtype = inputs.dtype

        # Statistics dtype: float32 at minimum for numerical stability under
        # mixed precision, and float64 when the layer really is float64. A
        # hardcoded "float32" here would silently run the statistics in float32
        # under a float64 policy: a float64 input such as
        # [[1e8+1, 1e8+2, 1e8+3, 1e8+4]] collapses to a constant row
        # (test_statistics_follow_the_dtype_policy pins it). This also
        # feeds the internal Dense at the policy's dtype, so a float64 policy no
        # longer promotes a float32 tensor against a float64 kernel.
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        # DECISION plan-2026-12-11T133644-321957aa/D-013
        # The masked mean is used ONLY for a reduction over an axis the mask
        # varies along. Do NOT route every reduction through masked_mean: at
        # axis=-1 under a (B, T) mask each mean sees one position only, so the
        # plain mean is the exact statistic and keeps the unmasked bits.
        # Do NOT drop the plain-mean fallback in _aggregate_rms_statistics: an
        # all-padding sample has a masked mean of 0 and log(0) poisons the Dense.
        axis_weights = None
        position_weights = None
        if mask is not None:
            weights, mask_rank = mask_weights(mask, x_stat)
            axes = resolve_axes(
                self.axis, len(x_stat.shape), owner=type(self).__name__,
                sort=True,
            )
            if any(axis < mask_rank for axis in axes):
                axis_weights = weights
            # A position of the RMS tensor is real if any entry it reduces is.
            position_weights = keras.ops.max(weights, axis=self.axis, keepdims=True)

        if self._CENTER:
            x_stat = x_stat - self._mean_over_axis(x_stat, axis_weights)

        # Step 1: Compute RMS for normalization
        mean_square = self._mean_over_axis(keras.ops.square(x_stat), axis_weights)

        # DECISION plan-2026-12-11T133644-321957aa/D-021
        # Do NOT restore maximum(sqrt(ms + epsilon), epsilon) (owner item O10): it
        # never bound for epsilon <= 1 (sqrt(ms + epsilon) >= sqrt(epsilon) >=
        # epsilon) and above 1 it was an undocumented floor at epsilon. It cannot
        # guard sqrt(negative) either, since it runs after the sqrt. Without it,
        # grappler may rewrite x / sqrt(y) as x * rsqrt(y) under tf.function: a few
        # float32 ulp against eager, measured and declared, not a defect.
        rms = keras.ops.sqrt(mean_square + self.epsilon)

        # Apply standard RMS normalization
        normalized = x_stat / rms

        # Step 2: Aggregate RMS statistics for dense layer input
        rms_stats = self._aggregate_rms_statistics(rms, position_weights)

        # Step 3: Logarithmic transformation for variance stabilization
        log_rms = keras.ops.log(rms_stats)

        # Step 4: Dense projection to compute adaptive scaling parameters
        band_logits = self.dense_layer(log_rms, training=training)

        # Step 5: Convert to scaling factors in [1 - max_band_width, 1]
        band_activation = keras.ops.sigmoid(BAND_SIGMOID_GAIN * band_logits)
        scale_factors = (1.0 - self.max_band_width) + (
            self.max_band_width * band_activation
        )

        # Step 6: Reshape for broadcasting and apply adaptive scaling
        scale_factors = self._reshape_scaling_factors(scale_factors)
        # DECISION plan-2026-08-25T195813-d5a035ab/D-005: this cast is NOT redundant
        # with the stat_dtype cast above and must not be deleted. dense_layer returns
        # its COMPUTE dtype, float16 under mixed_float16, and `fp32 * fp16` raises
        # InvalidArgumentError (measured). Do NOT hardcode "float32" here: stat_dtype
        # keeps a float64 policy in float64.
        output = normalized * keras.ops.cast(scale_factors, stat_dtype)

        # Cast back to original dtype
        return keras.ops.cast(output, out_dtype)

    def compute_output_shape(
        self,
        input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the output shape, which equals the input shape.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :return: The same shape tuple.
        :rtype: Tuple[Optional[int], ...]
        """
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the constructor arguments needed to rebuild this layer.

        ``axis`` is returned exactly as it was passed, so the config does not
        depend on whether ``build()`` has run.

        :return: Serializable configuration dictionary.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "max_band_width": self.max_band_width,
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "epsilon": float(self.epsilon),
            "band_initializer": keras.initializers.serialize(self.band_initializer),
            "band_regularizer": keras.regularizers.serialize(self.band_regularizer),
        })
        return config

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.norms.adaptive_band_rms")
class AdaptiveBandRMSNorm(_AdaptiveBandRMSBase):
    """Normalize by the root mean square, then scale by an input-adaptive band factor.

    Divides the input by ``sqrt(mean(x ** 2) + epsilon)`` over
    ``axis``, then multiplies by a scale confined to ``[1 - max_band_width, 1]``.
    The scale comes from an internal ``Dense``
    fed with the log of the input's own aggregate RMS, so it moves with the
    input. The output has the same shape and dtype as the input.

    The layer works on any rank from 2 upward, with any axis spelling that does
    not name the batch axis. Its only weights live in the internal ``Dense``,
    which is created in ``build()`` because its width depends on the input shape.

    At the default ``band_initializer="zeros"`` the ``Dense`` output is zero and
    ``sigmoid(0) = 0.5``, so the scale starts at the middle of the band: the
    output RMS is ``1 - max_band_width / 2`` for every row, to float32 rounding.
    A ``Dense`` bias of ``-5`` or ``+5`` puts it within float32 rounding of
    ``1 - max_band_width`` or ``1``, so training reaches both ends of the band.

    Statistics run in ``statistics_dtype(input_dtype)``: float32 at minimum,
    float64 under a float64 policy. The result is cast back to the input dtype
    before it is returned.

    **Masking.** The aggregate RMS that drives the ``Dense`` is reduced over
    every non-batch axis, so ONE scale rescales all of a sample's positions
    together. Without a mask, any position's value reaches every other
    position's output as soon as the ``Dense`` kernel is non-zero, which is the
    trained regime (``test_the_token_coupled_exclusions_really_leak``; the
    default ``band_initializer="zeros"`` pins the ``Dense`` output, so a probe on
    a fresh layer reads ``0.0`` for the wrong reason). Given a Keras mask,
    ``call()`` takes every statistic over the real positions only, so padding
    content moves no real position and a masked sample equals the run on its
    real part (``test_the_norms_propagate_masks.py::test_masked_statistics_*``).
    ``supports_masking`` is therefore ``True`` at every axis, and the mask is
    handed on unchanged.

    .. warning::
        **Resolution lock.** ``build()`` sizes the internal ``Dense`` from the
        PRODUCT of the sizes at the normalized axes. Normalizing an axis whose
        size varies between calls locks the layer to its build-time value.
        Measured: ``axis=(1, 2)`` built on ``(None, 8, 8, 3)`` gives
        ``Dense(units=64)``, and calling that built layer on ``(2, 16, 16, 3)``
        raises ``InvalidArgumentError``. On CPU the message is
        ``Incompatible shapes: [2,16,16,3] vs. [2,8,8,1] [Op:Mul]``; on GPU the
        same op reports ``required broadcastable shapes [Op:Mul]``.

        Two spellings are NOT locked. The default ``axis=-1`` sizes ``units``
        from the channel count, which does not vary. The global case, where every
        non-batch axis is normalized (``axis=(1, 2, 3)`` on a rank-4 input),
        collapses ``param_shape`` to all ones and gives ``units=1``. Measured:
        both accept ``16x16`` after being built at ``8x8``. Use one of them in a
        fully-convolutional model.

    **Architecture Overview:**

    .. code-block:: text

            input: x  (batch, ..., F)
                │
                ▼
        ┌────────────────────────────────────────────────────────────┐
        │ cast inputs to stat_dtype =                                │
        │ statistics_dtype(input dtype)                              │
        └───────┬────────────────────────────────────────────────────┘
                │ x_stat
                ▼
        ┌────────────────────────────────────────────────────────────┐
        │ mean_square = mean(x_stat ** 2) over axis, keepdims=True   │
        │ rms = sqrt(mean_square + epsilon)                          │
        └───────┬────────────────────────────────────────────────────┘
                │ rms: (batch, ..., 1)
                ├─────────────────────────────────┐
                ▼                                 ▼
        ┌───────────────────┐                     │
        │ normalized =      │                     │
        │   x_stat / rms    │                     │
        └───────┬───────────┘                     │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ rms_stats = mean(rms) over every │
                │                 │ non-batch axis, reshaped to      │
                │                 │ (batch, 1)                       │
                │                 └───────────────┬──────────────────┘
                │                                 │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ log_rms = log(rms_stats)         │
                │                 └───────────────┬──────────────────┘
                │                                 │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ band_logits =                    │
                │                 │   dense_layer(log_rms)           │
                │                 └───────────────┬──────────────────┘
                │                                 │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ band = sigmoid(5.0 * band_logits)│
                │                 │ scale = (1 - max_band_width)     │
                │                 │         + max_band_width * band  │
                │                 └───────────────┬──────────────────┘
                │                                 │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ scale_factors = reshape(scale,   │
                │                 │   (batch,) + param_shape)        │
                │                 └───────────────┬──────────────────┘
                ▼                                 ▼
        ┌────────────────────────────────────────────────────────────┐
        │ output = normalized * cast(scale_factors, stat_dtype)      │
        └───────┬────────────────────────────────────────────────────┘
                │
                ▼
        ┌────────────────────────────────────────────────────────────┐
        │ cast back to the input dtype                               │
        └───────┬────────────────────────────────────────────────────┘
                │
                ▼
            output: (batch, ..., F), same shape and dtype as x

    :param max_band_width: Thickness of the band. The scale is confined to
        ``[1 - max_band_width, 1]``. Must satisfy ``0 < max_band_width < 1``.
        Defaults to 0.1.
    :type max_band_width: float
    :param axis: Axis or axes reduced by the RMS statistic. The default -1
        reduces the last dimension. Can be an int or a tuple of ints. Axis 0 is
        rejected in ``build()``.
    :type axis: Union[int, Tuple[int, ...]]
    :param epsilon: Constant added inside the square root. Must be positive.
        Until owner item O10 the RMS was also floored at ``epsilon``, which
        changed the output only for ``epsilon > 1`` (where ``mean_square <
        epsilon ** 2 - epsilon``); every ``epsilon`` now divides by
        ``sqrt(mean_square + epsilon)``, as ``RMSNorm`` does. Defaults to 1e-7.
    :type epsilon: float
    :param band_initializer: Initializer for the internal ``Dense`` KERNEL, the
        weight that multiplies the per-sample log-RMS. The ``Dense`` bias is
        always initialized to zeros; no argument reaches it. The default
        ``"zeros"`` makes the band logits zero for every input, so the scale
        starts at the MIDDLE of the band, not at 1.0. A nonzero kernel makes the
        starting scale depend on the input's magnitude instead: a positive
        constant kernel puts a small-RMS input near the lower edge and a large-RMS
        input near the upper edge. No kernel initializer starts every input at
        the upper edge.
    :type band_initializer: Union[str, keras.initializers.Initializer]
    :param band_regularizer: Regularizer for the internal ``Dense`` kernel.
        Defaults to None.
    :type band_regularizer: Optional[keras.regularizers.Regularizer]
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar max_band_width: The configured band thickness.
    :vartype max_band_width: float
    :ivar axis: The configured normalization axis or axes, kept verbatim.
    :vartype axis: Union[int, Tuple[int, ...]]
    :ivar epsilon: The configured numerical constant.
    :vartype epsilon: float
    :ivar band_initializer: The resolved initializer for the ``Dense`` kernel.
    :vartype band_initializer: keras.initializers.Initializer
    :ivar band_regularizer: The resolved regularizer for the ``Dense`` kernel.
    :vartype band_regularizer: Optional[keras.regularizers.Regularizer]
    :ivar dense_layer: The internal projection, or None until ``build()`` runs.
        It holds every weight this layer owns.
    :vartype dense_layer: Optional[keras.layers.Dense]

    :raises ValueError: If max_band_width is not strictly between 0 and 1.
    :raises ValueError: If epsilon is not positive.
    :raises TypeError: If axis is not an int or a sequence of ints.
    :raises ValueError: If axis names the batch dimension. Raised in ``build()``.
    :raises ValueError: If axis is out of bounds for the input rank. Raised in
        ``build()``.
    :raises ValueError: If a normalized axis has an undefined (None) size. Raised
        in ``build()``.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import AdaptiveBandRMSNorm

        x = keras.random.normal((4, 16, 64))
        y = AdaptiveBandRMSNorm(max_band_width=0.1)(x)
    """

    _CENTER = False

# ---------------------------------------------------------------------
