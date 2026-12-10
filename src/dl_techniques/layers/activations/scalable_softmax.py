"""
Scalable-Softmax (SSMax): softmax whose sharpness grows with the context length.

Softmax over ``n`` logits flattens as ``n`` grows. For a fixed logit gap the
probability of the largest entry falls like ``1 / n``, so an attention head
that is sharp at the training length is diffuse at a longer one, and the
distribution can no longer pick out the few tokens that matter. SSMax rescales
the logits by a factor that grows with ``log n``, which cancels that decay:

.. math::

    \\mathrm{SSMax}(z)_i =
        \\frac{e^{(s \\log n + b)\\, z_i}}{\\sum_j e^{(s \\log n + b)\\, z_j}}

``n`` is the number of valid (unmasked) elements along the softmax axis,
``s`` is a learnable scale and ``b`` is an optional learnable bias. ``b = 0``
is the original formulation.

The only way to say which elements are valid is the explicit argument
``logit_mask``. The word ``mask`` is reserved for Keras: a ``call`` with a
parameter of that name is filled with the implicit ``(batch, time)`` mask of
``Embedding(mask_zero=True)`` or ``Masking``, which is a mask over timesteps and
not over the logits of a row. This layer has no such parameter, carries the
implicit mask to its output unchanged and never reads it.

Two special cases come from freezing ``s`` (``trainable_scale=False``):

* ``scale_initializer="ones"``: fixed ``log n`` scaling.
* ``scale_initializer=Constant(1 / log(L_train))``: ``log_{L_train} n``
  scaling, which is the identity at the training length and so keeps the
  attention entropy of a trained model unchanged there.

The computation widens float16 and bfloat16 to float32 and casts back, and
leaves float32 and float64 in their own dtype. ``scalable_softmax`` is the
functional form and ``ScalableSoftmax`` the layer that owns ``s`` and ``b``.

References:
    - Nakanishi, 2025. Scalable-Softmax Is Superior for Attention.
      (https://arxiv.org/abs/2501.19399)
"""

import keras
from typing import Any, Dict, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .common import (
    ActivationArgumentError,
    as_floating,
    check_axis,
    dtype_name,
    normalize_axis,
    require_bool,
    require_finite,
    validate_axis_arg,
    widened_dtype,
)
from dl_techniques.utils.dtype_policy import mask_sentinel
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.scalable_softmax")
def scalable_softmax(
        logits: Any,
        scale: Union[float, Any],
        axis: int = -1,
        logit_mask: Optional[Any] = None,
        bias: Optional[Union[float, Any]] = None,
        min_length: float = 1.0
) -> Any:
    """Return the Scalable-Softmax probabilities of ``logits`` along ``axis``.

    The reduction runs in float32 for float16 and bfloat16 inputs and in the
    input dtype otherwise, then casts back, so a float64 input stays float64.

    Takes a tensor and returns a tensor. It does not validate ``axis`` or
    coerce ``logits``: an out-of-range ``axis`` surfaces as the backend's own
    reduction error. Use :class:`ScalableSoftmax` for the validated form that
    owns ``scale`` and ``bias``.

    :param logits: Logits ``z``, any shape and rank. A non-floating input is promoted to
        ``keras.config.floatx()``.
    :type logits: Any
    :param scale: Scale ``s``. A float, or a tensor broadcastable to ``logits``.
    :type scale: Union[float, Any]
    :param axis: Axis to normalise along. Defaults to ``-1``. Not range-checked.
    :type axis: int
    :param logit_mask: Optional boolean (or 0/1) mask broadcastable to
        ``logits``, ``True`` / 1 marking a valid position. When given, ``n`` is
        the per-row count of valid positions (``i + 1`` for causal attention)
        and masked positions get probability exactly 0. Without it ``n`` is
        the size of ``axis``.
    :type logit_mask: Optional[Any]
    :param bias: Optional additive bias ``b`` on the multiplier
        ``s * log(n)``. A float, or a tensor broadcastable to ``logits``.
    :type bias: Optional[Union[float, Any]]
    :param min_length: Lower clamp on ``n`` before the logarithm. At the
        default of 1 a row with a single valid position gets multiplier
        ``b``, and a fully masked row does not reach ``log(0)``.
    :type min_length: float
    :return: Probabilities, same shape as ``logits`` and the dtype of ``logits``; an integer
        or boolean ``logits`` gives ``keras.config.floatx()`` (D-040, measured float32). A row emptied by
        ``logit_mask`` (no kept position) is returned as zeros; ``softmax`` and ``harmax``
        return a uniform row for it (measured, D-040).
    :rtype: Any
    """
    # A non-floating input is promoted to ``keras.config.floatx()`` (D-040).
    logits = as_floating(logits, keras.config.floatx())
    input_dtype = dtype_name(logits.dtype)
    reduction_dtype = widened_dtype(logits.dtype)
    x = keras.ops.cast(logits, reduction_dtype)

    keep = None
    keep_float = None
    if logit_mask is not None:
        # Multiplying by ones_like(x) broadcasts the mask to the logits' shape
        # without building a shape tuple, so it works with unknown dimensions.
        keep_float = (
                keras.ops.cast(keras.ops.cast(logit_mask, "bool"), reduction_dtype)
                * keras.ops.ones_like(x)
        )
        keep = keep_float > 0.5
        n = keras.ops.sum(keep_float, axis=axis, keepdims=True)
    else:
        # N is read from the tensor, so it can vary between calls.
        n = keras.ops.cast(keras.ops.shape(x)[axis], reduction_dtype)

    min_length = require_finite("min_length", min_length)
    if min_length < 1.0:
        raise ActivationArgumentError(
            f"min_length must be a finite number >= 1, got {min_length}"
        )
    log_n = keras.ops.log(keras.ops.maximum(n, min_length))

    multiplier = keras.ops.cast(scale, reduction_dtype) * log_n
    if bias is not None:
        multiplier = multiplier + keras.ops.cast(bias, reduction_dtype)

    if keep is not None:
        # Zero the masked logits BEFORE the multiply. Upstream causal masking
        # often leaves -inf there, and the backward pass of `x * multiplier`
        # computes d(multiplier) = sum(grad * x): a zero grad times -inf is
        # NaN, which poisoned the gradient of `scale` and `bias`. Measured
        # with logits [1, 2, -inf, -inf] and a mask: both gradients were nan.
        x = keras.ops.where(keep, x, keras.ops.zeros_like(x))

    scaled = x * multiplier

    if keep is not None:
        # where(), not an additive bias: the sentinel is finite in the
        # reduction dtype and exp() of it is exactly 0.
        scaled = keras.ops.where(keep, scaled, mask_sentinel(reduction_dtype))

    probabilities = keras.ops.softmax(scaled, axis=axis)

    if keep_float is not None:
        # A fully masked row is uniform after the softmax. Zero it.
        probabilities = probabilities * keep_float

    return keras.ops.cast(probabilities, input_dtype)

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.scalable_softmax")
class ScalableSoftmax(keras.layers.Layer):
    """Softmax with a learnable, length-dependent inverse temperature.

    Computes ``softmax((s * log(n) + b) * z)`` along ``axis``, where ``n`` is
    the number of valid positions on that axis. Output shape and dtype equal
    the input's. The layer owns a scale ``s`` and, optionally, a bias ``b``,
    either one scalar each or one per entry along ``head_axis``. Intended as a
    drop-in for the softmax over attention scores shaped
    ``(batch, heads, q_len, k_len)``, but it works for any rank.

    Architecture:

    .. code-block:: text

        z  logits  [..., K]                  logit_mask  (optional, 1 = keep)
                      │                                 │
                      ▼                                 ▼
        ┌───────────────────────────┐     ┌───────────────────────────┐
        │ cast to reduction dtype   │     │ n = sum(logit_mask, axis) │
        └─────────────┬─────────────┘     │ (no logit_mask: n = K)    │
                      │                   └─────────────┬─────────────┘
                      │                                 ▼  [..., 1]
                      │                   ┌───────────────────────────┐
                      │                   │ m = s * log(max(n, 1)) + b│
                      │                   └─────────────┬─────────────┘
                      ▼  [..., K]                       │
        ┌───────────────────────────┐                   │
        │ z * m                     │◄──────────────────┘
        └─────────────┬─────────────┘
                      ▼
        ┌───────────────────────────┐
        │ masked -> sentinel        │  only with a logit_mask
        │ softmax along axis        │
        │ * logit_mask              │  fully masked rows -> 0
        └─────────────┬─────────────┘
                      ▼
        ┌───────────────────────────┐
        │ cast back to input dtype  │
        └─────────────┬─────────────┘
                      ▼
        p  [..., K]   sums to 1 along axis (0 for a fully masked row)

    :param axis: Axis to normalise along (the key axis for attention).
        Defaults to -1. The valid range depends on the rank of the tensor the
        layer is called on, so it is checked in ``build``, ``call`` and
        ``compute_output_shape``; ``__init__`` checks the type.
    :type axis: int
    :param head_axis: If given, ``s`` (and ``b``) get one entry per index along
        this axis, so each attention head learns its own. It must differ from
        ``axis`` and its dimension must be static. ``None`` uses one scalar.
    :type head_axis: Optional[int]
    :param use_bias: Whether to learn the additive bias ``b``. Defaults to
        False, which is the original SSMax.
    :type use_bias: bool
    :param min_length: Lower clamp on ``n`` before the logarithm. Must be at
        least 1. Defaults to 1.0.
    :type min_length: float
    :param trainable_scale: Whether ``s`` is trainable, and the default for
        ``trainable_bias``. The weight is created either way. A non-trainable
        weight is never updated by the optimizer, contributes nothing to
        ``layer.losses`` (its regularizer is not collected) and its constraint
        is only applied after an optimizer step, so with ``False`` the
        regularizer and the constraint do nothing. Defaults to True.
    :type trainable_scale: bool
    :param trainable_bias: Whether ``b`` is trainable. ``None`` (the default)
        follows ``trainable_scale``; the resolved bool is stored and serialized.
        Set it to learn the bias with a frozen scale (the entropy-invariant
        special case plus a learned offset) or the other way round. The same
        remark about the regularizer and the constraint applies. Defaults to
        ``None``.
    :type trainable_bias: Optional[bool]
    :param scale_initializer: Initializer for ``s``. Defaults to ``"ones"``.
        ``Constant(1 / log(L_train))`` with ``trainable_scale=False`` gives
        the entropy-invariant ``log_{L_train} n`` scaling.
    :type scale_initializer: Union[str, keras.initializers.Initializer]
    :param scale_regularizer: Optional regularizer for ``s``.
    :type scale_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param scale_constraint: Optional constraint for ``s``.
    :type scale_constraint: Optional[Union[str, keras.constraints.Constraint]]
    :param bias_initializer: Initializer for ``b``. Defaults to ``"zeros"``.
    :type bias_initializer: Union[str, keras.initializers.Initializer]
    :param bias_regularizer: Optional regularizer for ``b``.
    :type bias_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param bias_constraint: Optional constraint for ``b``.
    :type bias_constraint: Optional[Union[str, keras.constraints.Constraint]]
    :param kwargs: Additional keyword arguments passed to the Layer base class.

    :raises ActivationArgumentTypeError: If ``axis`` or ``head_axis`` is not an
        ``int`` (or is a ``bool``), or ``use_bias``, ``trainable_scale`` or
        ``trainable_bias`` is not a bool. A ``TypeError`` and a ``ValueError``.
    :raises ActivationArgumentError: If ``head_axis == axis`` or ``min_length`` is
        not a finite number >= 1. Raised from ``__init__``.

    Masking: ``supports_masking`` is ``True``. An implicit Keras mask
    (``Embedding(mask_zero=True)``, ``Masking``) is a ``(batch, time)`` mask
    over timesteps; it is carried to the output unchanged and never applied as
    a per-logit mask. The per-logit mask is the explicit argument
    ``logit_mask`` of :meth:`call`, which is how
    :class:`~dl_techniques.layers.activations.probability_output.ProbabilityOutput`
    passes it. Inside an attention layer the caller supplies the keep tensor
    as ``logit_mask`` (``attention.common.ssmax_logit_mask`` builds it from the
    keep the layer gives ``apply_attention_mask``); without it ``n`` is the
    padded length of the axis.

    Input shape:
        Arbitrary, rank 1 or higher. ``axis`` (and ``head_axis``) must address
        one of its dimensions.

    Output shape:
        Same as the input shape.

    Example::

        ssmax = ScalableSoftmax(axis=-1, head_axis=1)
        scores = keras.ops.matmul(q, keras.ops.transpose(k, (0, 1, 3, 2)))
        scores = scores / keras.ops.sqrt(keras.ops.cast(head_dim, scores.dtype))
        weights = ssmax(scores, logit_mask=causal_keep_mask)
    """

    def __init__(
            self,
            axis: int = -1,
            head_axis: Optional[int] = None,
            use_bias: bool = False,
            min_length: float = 1.0,
            trainable_scale: bool = True,
            trainable_bias: Optional[bool] = None,
            scale_initializer: Union[str, keras.initializers.Initializer] = "ones",
            scale_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
            scale_constraint: Optional[Union[str, keras.constraints.Constraint]] = None,
            bias_initializer: Union[str, keras.initializers.Initializer] = "zeros",
            bias_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
            bias_constraint: Optional[Union[str, keras.constraints.Constraint]] = None,
            **kwargs: Any
    ) -> None:
        """Validate the arguments and store them.

        :param axis: Axis to normalise along.
        :type axis: int
        :param head_axis: Axis that gets one ``s`` (and ``b``) per entry, or
            ``None`` for scalars.
        :type head_axis: Optional[int]
        :param use_bias: Whether to learn ``b``.
        :type use_bias: bool
        :param min_length: Lower clamp on ``n``, at least 1.
        :type min_length: float
        :param trainable_scale: Whether ``s`` is trainable.
        :type trainable_scale: bool
        :param trainable_bias: Whether ``b`` is trainable; ``None`` follows
            ``trainable_scale``.
        :type trainable_bias: Optional[bool]
        :param scale_initializer: Initializer for ``s``.
        :type scale_initializer: Union[str, keras.initializers.Initializer]
        :param scale_regularizer: Regularizer for ``s``.
        :type scale_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
        :param scale_constraint: Constraint for ``s``.
        :type scale_constraint: Optional[Union[str, keras.constraints.Constraint]]
        :param bias_initializer: Initializer for ``b``.
        :type bias_initializer: Union[str, keras.initializers.Initializer]
        :param bias_regularizer: Regularizer for ``b``.
        :type bias_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
        :param bias_constraint: Constraint for ``b``.
        :type bias_constraint: Optional[Union[str, keras.constraints.Constraint]]
        :param kwargs: Additional keyword arguments for the Layer base class.
        :raises ActivationArgumentError: See the class docstring. The range of ``axis`` and
            ``head_axis`` depends on the input rank and is validated in
            ``build`` and ``call``, not here.
        """
        super().__init__(**kwargs)

        # `validate_axis_arg` rejects a bool (`isinstance(True, int)` is True, and an
        # unguarded `axis=True` would behave as `axis=1`) and normalizes a NumPy integer
        # scalar to a Python int.
        axis = validate_axis_arg("axis", axis)
        head_axis = validate_axis_arg("head_axis", head_axis, allow_none=True)
        if head_axis is not None and head_axis == axis:
            raise ActivationArgumentError(
                f"head_axis must differ from axis, both are {axis}"
            )
        use_bias = require_bool("use_bias", use_bias)
        trainable_scale = require_bool("trainable_scale", trainable_scale)
        if trainable_bias is not None:
            trainable_bias = require_bool("trainable_bias", trainable_bias)
        min_length = require_finite("min_length", min_length)
        if min_length < 1.0:
            raise ActivationArgumentError(
                f"min_length must be a finite number >= 1, got {min_length}"
            )

        # DECISION plan-2026-12-09T143156-1f87a838/D-029: the per-logit mask is the argument
        # `logit_mask`; `call` has NO parameter named `mask`. Keras fills a `mask` parameter
        # from the input's implicit `_keras_mask`, a (batch, time) timestep mask, which this
        # layer read as a per-logit mask: InvalidArgumentError when T != C, whole class
        # columns silently zeroed when B == T == C (measured on Keras 3.8). Do NOT restore a
        # `mask` parameter and do NOT read `_keras_mask` here; the implicit mask is only
        # carried to the output (supports_masking).
        self.supports_masking = True

        self.axis = axis
        self.head_axis = head_axis
        self.use_bias = use_bias
        self.min_length = float(min_length)
        self.trainable_scale = trainable_scale
        self.trainable_bias = trainable_scale if trainable_bias is None else trainable_bias

        self.scale_initializer = keras.initializers.get(scale_initializer)
        self.scale_regularizer = keras.regularizers.get(scale_regularizer)
        self.scale_constraint = keras.constraints.get(scale_constraint)
        self.bias_initializer = keras.initializers.get(bias_initializer)
        self.bias_regularizer = keras.regularizers.get(bias_regularizer)
        self.bias_constraint = keras.constraints.get(bias_constraint)

        # Created in build()
        self.scale = None
        self.bias = None
        self._num_heads: Optional[int] = None

    def _check_ranks(self, shape: Tuple[Optional[int], ...]) -> None:
        """Check ``axis`` and ``head_axis`` against the rank of ``shape``.

        Shared by ``build``, ``call`` and ``compute_output_shape`` so the
        three cannot drift apart.

        :param shape: Shape tuple of the input tensor.
        :type shape: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` or ``head_axis`` is out of range for
            the rank, or if both address the same dimension.
        """
        ndim = len(shape)
        axis = check_axis(self.axis, shape)
        if self.head_axis is None:
            return
        head_axis = check_axis(self.head_axis, shape, name="head_axis")
        if head_axis == axis:
            raise ActivationArgumentError(
                f"head_axis={self.head_axis} and axis={self.axis} address the "
                f"same dimension of a rank-{ndim} input"
            )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the ``scale`` weight and, with ``use_bias``, the ``bias`` weight.

        Both are scalars, or have shape ``(num_heads,)`` when ``head_axis`` is
        set. They are created whether or not they are trainable; ``trainable_scale``
        and ``trainable_bias`` only decide whether the optimizer may move each.

        :param input_shape: Shape of the logits.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` or ``head_axis`` is out of range, or
            the dimension at ``head_axis`` is undefined.
        """
        if self.built:
            return

        self._check_ranks(input_shape)

        if self.head_axis is None:
            param_shape: Tuple[int, ...] = ()
        else:
            ndim = len(input_shape)
            num_heads = input_shape[normalize_axis(self.head_axis, ndim)]
            if num_heads is None:
                raise ActivationArgumentError(
                    f"The dimension at head_axis={self.head_axis} must be "
                    f"defined, got input shape {tuple(input_shape)}"
                )
            self._num_heads = int(num_heads)
            param_shape = (self._num_heads,)

        self.scale = self.add_weight(
            name="scale",
            shape=param_shape,
            initializer=self.scale_initializer,
            regularizer=self.scale_regularizer,
            constraint=self.scale_constraint,
            trainable=self.trainable_scale
        )

        if self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=param_shape,
                initializer=self.bias_initializer,
                regularizer=self.bias_regularizer,
                constraint=self.bias_constraint,
                trainable=self.trainable_bias
            )

        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None,
            logit_mask: Optional[keras.KerasTensor] = None
    ) -> keras.KerasTensor:
        """Apply Scalable-Softmax to the logits.

        :param inputs: Logits. A non-floating input is promoted to the compute dtype.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :param logit_mask: Optional boolean (or 0/1) mask broadcastable to
            ``inputs``, ``True`` / 1 for a valid position. Defines ``n`` per
            row, and masked positions get probability 0. Not the Keras mask:
            an implicit mask attached to ``inputs`` is carried to the output
            and never read here.
        :type logit_mask: Optional[keras.KerasTensor]
        :return: Probabilities of the same shape as ``inputs`` and, for a floating
            ``inputs``, its dtype; an integer or boolean ``inputs`` gives the compute dtype
            (float32, float16 under ``mixed_float16``, measured).
            A row emptied by ``logit_mask`` is all zeros (``softmax`` and ``harmax``
            return a uniform row for it, measured in D-040).
        :rtype: keras.KerasTensor
        :raises ActivationArgumentError: If ``axis`` or ``head_axis`` is out of range for
            the rank of ``inputs``, or the static size at ``head_axis`` is not
            the one the weights were built for.
        """
        # A non-floating input is promoted to the compute dtype (D-040): Keras autocasts a
        # floating input only, and the arithmetic below needs a float.
        inputs = as_floating(inputs, self.compute_dtype)
        self._check_ranks(inputs.shape)

        scale = self.scale
        bias = self.bias

        if self.head_axis is not None:
            ndim = len(inputs.shape)
            head = normalize_axis(self.head_axis, ndim)
            size = inputs.shape[head]
            if size is not None and size != self._num_heads:
                raise ActivationArgumentError(
                    f"The dimension at head_axis={self.head_axis} is {size} "
                    f"but the layer was built for {self._num_heads}"
                )
            broadcast_shape = [1] * ndim
            broadcast_shape[head] = self._num_heads
            scale = keras.ops.reshape(scale, broadcast_shape)
            if bias is not None:
                bias = keras.ops.reshape(bias, broadcast_shape)

        return scalable_softmax(
            inputs,
            scale,
            axis=self.axis,
            logit_mask=logit_mask,
            bias=bias,
            min_length=self.min_length
        )

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the input shape unchanged, after the same range checks.

        Reads only stored configuration, so it answers correctly on an
        unbuilt layer.

        :param input_shape: Shape of the logits.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape, identical to the input.
        :rtype: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` or ``head_axis`` is out of range for
            ``input_shape``'s rank.
        """
        self._check_ranks(input_shape)
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the layer configuration for serialization.

        :return: Dictionary containing every constructor argument, with the
            initializers, regularizers and constraints serialized.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "axis": self.axis,
            "head_axis": self.head_axis,
            "use_bias": self.use_bias,
            "min_length": self.min_length,
            "trainable_scale": self.trainable_scale,
            "trainable_bias": self.trainable_bias,
            "scale_initializer": keras.initializers.serialize(self.scale_initializer),
            "scale_regularizer": keras.regularizers.serialize(self.scale_regularizer),
            "scale_constraint": keras.constraints.serialize(self.scale_constraint),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
            "bias_regularizer": keras.regularizers.serialize(self.bias_regularizer),
            "bias_constraint": keras.constraints.serialize(self.bias_constraint),
        })
        return config

# ---------------------------------------------------------------------
