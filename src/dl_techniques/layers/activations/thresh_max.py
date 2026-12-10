"""
A softmax variant that suppresses low-confidence classes.

A plain softmax gives every class some probability, including ones the model
clearly rejects. ThreshMax runs a softmax, then multiplies each probability
by a smooth gate that opens above the uniform value ``1/N`` and closes below
it, then renormalizes so the row sums to 1 again.

The gate is ``g = 0.5 * (tanh(slope * (p - 1/N)) + 1)``, applied
element-wise. It is a smooth stand-in for a hard "is this class above
average?" test, which is what makes the layer differentiable.

**"Sparse" here means suppressed, not zero.** ``tanh`` never reaches -1, so
``g`` is never 0 and no output is ever exactly 0. Measured on logits
``[3, 1, 2, 0.5, -1]`` at the default ``slope=10``: the smallest softmax
probability, 1.142147e-02, becomes 3.288895e-04 -- a 34.7x suppression, not
a zero. If you need exact zeros use ``Sparsemax``.

Class order is preserved, because ``g`` is increasing in ``p`` and the
renormalization is a single positive divisor. Relative *magnitudes* are not
preserved: on the same input the ratio between the largest and second
largest probability goes from 2.71828 to 4.22701. The gate stretches the
distribution as well as suppressing its tail.

Uniform input is a fixed point. Every ``p`` equals ``1/N``, so every gate is
exactly 0.5, and renormalization divides the constant back out. Measured on
7 equal logits: the output is 7 copies of 0.14285715. ThreshMax cannot
sparsify a maximum-entropy distribution.

There is no special case for that in the code and none is needed, but the
bound depends on ``slope``. At ``slope=10``, the default, the gated sum before
renormalization bottoms out at 0.500000, hit exactly at uniform input
(measured minimum over 120,000 random logit draws, ``N`` from 2 to 200, logit
scale 0.01 to 5). A larger slope goes lower. At ``slope=50``, the top of the
default ``ValueRangeConstraint(1.0, 50.0)`` and the direction the negative
``L2_custom(-1e-4)`` pushes a trainable slope, a grid search over
``k``-elevated logit families for ``N`` in 2 to 59 bottoms out at 0.34528
(``N=6``, one logit raised by 0.74). That is still more than eleven orders of
magnitude above the default ``epsilon=1e-12`` (the ratio is 3.45e11), so the
denominator never approaches it at any slope the constraint allows.

References:
    - Sparse softmax variants, of which ``Sparsemax`` is the L2-projection
      relative in this same package.
    - Differentiable relaxations: replacing a hard step by ``tanh`` so a
      threshold can be trained through.

"""

import keras
import numpy as np
from typing import Optional, Any, Tuple, Dict, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
    as_floating,
    check_axis,
    constant_initializer_value,
    require_bool,
    require_finite,
    validate_axis_arg,
    warn_if_unbounded_reward,
)
from dl_techniques.utils.logger import logger
from dl_techniques.regularizers.l2_custom import L2_custom
from dl_techniques.constraints.value_range_constraint import ValueRangeConstraint
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

#: The signature default of ``slope``. ``ThreshMax`` compares against it to tell
#: "the caller left ``slope`` alone" from "the caller set it beside an initializer".
_DEFAULT_SLOPE = 10.0

#: The range the default slope constraint clips a trainable slope into.
_DEFAULT_SLOPE_RANGE = (1.0, 50.0)


@register_dl_technique("dl_techniques.layers.activations.thresh_max")
class ThreshMax(keras.layers.Layer):
    """Softmax, then a smooth gate against the uniform probability ``1/N``.

    Computes ``softmax(x)``, multiplies it by
    ``g = 0.5 * (tanh(slope * (p - 1/N)) + 1)``, and renormalizes. Classes
    scoring above ``1/N`` keep most of their mass; classes below it lose most
    of theirs. Output shape equals input shape and each row sums to 1.

    Class order survives, because ``g`` increases with ``p``. Exact zeros do
    not appear: ``tanh`` never reaches -1. This suppresses a tail, it does
    not prune it. Use ``Sparsemax`` if you need true zeros.

    The layer always creates one scalar weight, ``slope``, whether or not
    ``trainable_slope`` is set. With ``trainable_slope=False`` it is a
    non-trainable constant. It carries an implicit Keras mask through unchanged
    (``supports_masking`` is ``True``): the mask is not applied to the logits,
    so a masked position still takes part in the softmax and the gate.

    **Architecture Overview:**

    .. code-block:: text

                      x  logits  [B, ..., N]
                                  │
                                  ▼
            ┌───────────────────────────────────┐
            │ p = softmax(x, axis)              │
            └─────────────────┬─────────────────┘
                              │
                  ┌───────────┴───────────┐
                  │                       │
                  ▼                       ▼
        ┌───────────────────┐   ┌───────────────────┐
        │ p (unchanged)     │   │ d = p - 1/N       │
        │                   │   │ g = (tanh(slope   │
        │                   │   │       * d) + 1)/2 │
        └─────────┬─────────┘   └─────────┬─────────┘
                  │                       │ g in (0, 1)
                  └───────────┬───────────┘
                              │  p_gated = p * g
                              ▼
            ┌───────────────────────────────────┐
            │ p_gated / (sum(p_gated) + eps)    │
            └─────────────────┬─────────────────┘
                              ▼
                      y  [B, ..., N]

    ``N`` is the size of the axis given by ``axis``, read from the input at
    call time. Both branches read the same ``p``; the left one is the tensor
    itself, not a sub-layer.

    **What ``slope`` does, measured at the defaults:** larger ``slope`` makes
    the gate a harder step around ``1/N``, so more mass moves to the classes
    above it. ``slope`` is clipped to ``[1.0, 50.0]`` by an optimizer step, so
    only a trainable slope is ever clipped (a fixed one may sit anywhere
    positive, and the regularizer adds nothing to ``layer.losses`` for it),
    and it is regularized with ``L2_custom(-1e-4)``. The coefficient is negative on purpose: it rewards
    a larger slope, so a trainable slope drifts toward a harder threshold
    over training. Do not flip that sign.

    ``L2_custom`` is a plain sum, ``l2 * sum(w ** 2)``, with no mean option.
    The slope here is one scalar, so the reward is ``-1e-4 * slope ** 2``
    (-0.01 at the default 10, -0.25 at the cap of 50) and does not scale with
    any feature count. (``DifferentiableStep`` has one slope per feature, and
    there the reward grows with the width: see its docstring.) The reward is
    bounded only by the constraint's ``max_value``: a constraint with no finite
    ceiling and a negative coefficient makes the constructor log a warning
    through ``logger.warning`` (never ``warnings.warn``), and nothing then
    stops the slope growing.

    :param axis: Axis to normalize and gate over. Defaults to -1.
    :type axis: int
    :param slope: Starting steepness of the gate. Must be positive. Defaults
        to 10.0. Used only when ``slope_initializer`` is ``None``: giving a
        different ``slope`` beside an explicit initializer raises. See the note
        below.
    :type slope: float
    :param epsilon: Added to the renormalization denominator. Must be
        positive. Defaults to 1e-12.
    :type epsilon: float
    :param trainable_slope: Whether the ``slope`` weight is trained.
        Defaults to False.
    :type trainable_slope: bool
    :param slope_initializer: Initializer for the ``slope`` weight. ``None``
        (the default) means ``Constant(slope)``. An explicit initializer wins.
    :type slope_initializer: Optional[Union[str, keras.initializers.Initializer]]
    :param slope_regularizer: Regularizer for the ``slope`` weight. ``None``
        resolves to ``L2_custom(-1e-4)``.
    :type slope_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param slope_constraint: Constraint on the ``slope`` weight. ``None``
        resolves to ``ValueRangeConstraint(1.0, 50.0)``.
    :type slope_constraint: Optional[Union[str, keras.constraints.Constraint]]
    :param kwargs: Additional keyword arguments passed to the Layer base
        class.

    :raises ActivationArgumentTypeError: If ``axis`` is not an integer (a
        ``bool`` is rejected; a NumPy integer is accepted), or if
        ``trainable_slope`` is not a ``bool``. It is both a ``TypeError`` and a
        ``ValueError``.
    :raises ActivationArgumentError: If ``epsilon`` or ``slope`` is not a positive finite
        number, if ``slope`` differs from its default 10.0 while
        ``slope_initializer`` is given, or if ``trainable_slope`` is set with
        the default constraint and the starting value lies outside
        ``[1.0, 50.0]``. The starting value is ``slope`` when
        ``slope_initializer`` is ``None``, else the value of a constant
        initializer (``Constant``, ``"ones"``, ``"zeros"``); a random
        initializer has no single value and is not checked. Raised from
        ``__init__``. ``call`` and ``compute_output_shape`` raise
        ``ActivationArgumentError`` (a ``ValueError``) when ``axis`` is out of
        range for the input rank.

    :ivar slope_weight: The scalar slope. ``None`` until ``build`` runs.
    :vartype slope_weight: Optional[keras.Variable]

    Note:
        ``slope`` and ``slope_initializer`` are two ways to say the same thing,
        so the constructor takes exactly one. ``slope_initializer=None`` means
        ``Constant(slope)``; an explicit initializer wins, and a ``slope`` other
        than the default 10.0 beside it raises ``ValueError`` instead of being
        silently ignored. Measured: ``ThreshMax(slope=5.0)`` builds a weight of
        5.0, ``ThreshMax(slope_initializer=Constant(2.0))`` builds 2.0,
        ``ThreshMax(slope_initializer="ones")`` builds 1.0 (it used to be read as
        "the default" and replaced by ``slope``), and
        ``ThreshMax(slope=5.0, slope_initializer=Constant(2.0))`` raises.
        ``get_config`` writes ``slope`` always and ``slope_initializer`` as
        ``None`` unless one was given.
    """

    def __init__(
            self,
            axis: int = -1,
            slope: float = _DEFAULT_SLOPE,
            epsilon: float = 1e-12,
            trainable_slope: bool = False,
            # None means Constant(slope); an explicit initializer wins.
            slope_initializer: Optional[Union[str, keras.initializers.Initializer]] = None,
            # None resolves to L2_custom(-1e-4) in the body.
            slope_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
            # None resolves to ValueRangeConstraint(1.0, 50.0) in the body.
            slope_constraint: Optional[Union[str, keras.constraints.Constraint]] = None,
            **kwargs: Any
    ) -> None:
        """Validate the scalars and store the configuration.

        No weight is created here; ``build`` does that. ``slope_regularizer``
        and ``slope_constraint`` default to ``None`` in the signature and are
        resolved in the body, because a mutable default in a signature is
        evaluated once at import and would be shared by every layer in the
        process.

        :param axis: Axis to normalize and gate over. Defaults to -1.
        :type axis: int
        :param slope: Starting steepness of the gate. Must be positive.
            Defaults to 10.0. Stored as ``slope_initial_value``; ``build``
            uses it as ``Constant(slope)`` when ``slope_initializer`` is
            ``None``.
        :type slope: float
        :param epsilon: Added to the renormalization denominator. Must be
            positive. Defaults to 1e-12.
        :type epsilon: float
        :param trainable_slope: Whether the ``slope`` weight is trained.
            Defaults to False.
        :type trainable_slope: bool
        :param slope_initializer: Initializer for the ``slope`` weight.
            ``None`` means ``Constant(slope)``. An explicit initializer wins,
            and ``slope`` must then be left at its default.
        :type slope_initializer: Optional[Union[str, keras.initializers.Initializer]]
        :param slope_regularizer: Regularizer for the ``slope`` weight.
            ``None`` resolves to ``L2_custom(-1e-4)``.
        :type slope_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
        :param slope_constraint: Constraint on the ``slope`` weight. ``None``
            resolves to ``ValueRangeConstraint(1.0, 50.0)``.
        :type slope_constraint: Optional[Union[str, keras.constraints.Constraint]]
        :param kwargs: Additional keyword arguments for the Layer base class.
        :raises ActivationArgumentTypeError: If ``axis`` is not an integer or
            is a ``bool``, or ``trainable_slope`` is not a ``bool``.
        :raises ActivationArgumentError: If ``epsilon`` or ``slope`` is not a positive
            finite number, if ``slope`` is not the default while
            ``slope_initializer`` is given, or if ``trainable_slope`` is set
            with the default constraint and the starting value (``slope``, or
            the value of a constant initializer) lies outside ``[1.0, 50.0]``.
        """
        super().__init__(**kwargs)

        self.axis = validate_axis_arg("axis", axis)
        epsilon = require_finite("epsilon", epsilon, positive=True)
        slope = require_finite("slope", slope, positive=True)
        trainable_slope = require_bool("trainable_slope", trainable_slope)

        # DECISION plan-2026-12-09T143156-1f87a838/D-033
        # `slope` and `slope_initializer` both set the starting slope, so an
        # explicit initializer must come with the default `slope`. Do NOT go back
        # to "the initializer wins and `slope` is silently ignored" (the old
        # default-ones branches in `build` read 'ones' as "unset" and let `slope`
        # replace it, which made `slope_initializer='ones'` mean two things), and
        # do NOT let `slope` win over an explicit initializer: either way one of
        # two config keys lies about the weight.
        if slope_initializer is not None and slope != _DEFAULT_SLOPE:
            raise ActivationArgumentError(
                f"slope={slope} and slope_initializer={slope_initializer!r} "
                f"both set the starting slope, and the initializer would win. "
                f"Pass one of them: slope_initializer=None to start at slope, "
                f"or leave slope at its default {_DEFAULT_SLOPE}."
            )
        initializer = keras.initializers.get(slope_initializer)

        # Resolved here, not in the signature: see this method's docstring.
        if slope_regularizer is None:
            slope_regularizer = L2_custom(-1e-4)
        if slope_constraint is None:
            # A constraint only acts when an optimizer steps. A trainable
            # slope outside the range would therefore be dragged into it on
            # the first update; a fixed slope is never touched, so it may sit
            # anywhere positive. The value checked is the one the weight will
            # actually start at: `slope` when there is no initializer, else the
            # value of a constant initializer (a random one has no single value).
            if trainable_slope:
                start = slope if initializer is None else constant_initializer_value(initializer)
                low, high = _DEFAULT_SLOPE_RANGE
                if start is not None and not low <= start <= high:
                    origin = "" if initializer is None else " (the value of slope_initializer)"
                    raise ActivationArgumentError(
                        f"slope must lie in [{low}, {high}] when trainable_slope=True "
                        f"with the default constraint, got {start}{origin}. The "
                        f"constraint would move it on the first optimizer step; "
                        f"pass a slope_constraint to train outside that range."
                    )
            slope_constraint = ValueRangeConstraint(*_DEFAULT_SLOPE_RANGE)

        self.slope_initial_value = float(slope)
        self.epsilon = float(epsilon)
        self.trainable_slope = trainable_slope
        self.slope_initializer = initializer
        self.slope_regularizer = keras.regularizers.get(slope_regularizer)
        self.slope_constraint = keras.constraints.get(slope_constraint)
        self.slope_weight = None
        # A normalizer keeps its shape, so the incoming mask still describes the
        # output; it is carried, not applied (see the class docstring).
        self.supports_masking = True

        # The reward only exists for a weight the optimizer can move: for a fixed
        # slope the regularizer adds nothing to `layer.losses`.
        if trainable_slope:
            warn_if_unbounded_reward(
                "ThreshMax", self.slope_regularizer, self.slope_constraint
            )

        logger.debug(
            f"Initialized ThreshMax(axis={self.axis}, slope={slope}, "
            f"trainable_slope={trainable_slope})"
        )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the scalar ``slope`` weight.

        The weight is created whether or not ``trainable_slope`` is set; the
        flag only decides whether the optimizer may move it. The constraint
        and regularizer are attached either way, but they act only on a
        trainable weight: the regularizer adds nothing to ``layer.losses`` for
        a non-trainable one (measured: ``layer.losses == []``) and the
        constraint runs only inside an optimizer step.

        The initial value is ``Constant(slope)`` when ``slope_initializer`` is
        ``None``, else the explicit initializer (the constructor refused a
        ``slope`` beside it).

        :param input_shape: Shape of the input tensor. Unused except to
            forward to the base class; the weight is a scalar.
        :type input_shape: Tuple[Optional[int], ...]
        """
        if self.built:
            return

        init = self.slope_initializer
        if init is None:
            init = keras.initializers.Constant(self.slope_initial_value)

        self.slope_weight = self.add_weight(
            name='slope',
            shape=(),
            initializer=init,
            regularizer=self.slope_regularizer,
            constraint=self.slope_constraint,
            trainable=self.trainable_slope
        )

        super().build(input_shape)

    @staticmethod
    def _differentiable_step(
            x: keras.KerasTensor,
            slope: Union[float, keras.KerasTensor] = 1.0,
            shift: Union[float, keras.KerasTensor] = 0.0
    ) -> keras.KerasTensor:
        """Smooth stand-in for a Heaviside step.

        Computes ``(tanh(slope * (x - shift)) + 1) / 2``. The result is in
        the open interval ``(0, 1)`` -- it approaches the endpoints but never
        reaches them, which is why ThreshMax produces no exact zeros.

        :param x: Input tensor.
        :type x: keras.KerasTensor
        :param slope: Steepness. Larger is closer to a hard step.
        :type slope: Union[float, keras.KerasTensor]
        :param shift: Where the output is 0.5.
        :type shift: Union[float, keras.KerasTensor]
        :return: Tensor of the same shape as ``x``, values in ``(0, 1)``.
        :rtype: keras.KerasTensor
        """
        # Python scalars are converted to x's dtype so the arithmetic below
        # broadcasts instead of promoting.
        if isinstance(slope, (int, float)):
            slope = keras.ops.convert_to_tensor(slope, dtype=x.dtype)
        if isinstance(shift, (int, float)):
            shift = keras.ops.convert_to_tensor(shift, dtype=x.dtype)

        scaled_shifted_x = slope * (x - shift)
        return (keras.ops.tanh(scaled_shifted_x) + 1.0) / 2.0

    def _compute_threshmax(
            self,
            x: keras.KerasTensor,
    ) -> keras.KerasTensor:
        """Run :func:`_threshmax` with this layer's axis, slope weight and epsilon.

        :param x: Logits.
        :type x: keras.KerasTensor
        :return: Probabilities summing to 1 over ``self.axis``. Suppressed,
            not zeroed, below ``1/N``.
        :rtype: keras.KerasTensor
        """
        return _threshmax(x, self.axis, self.slope_weight, self.epsilon)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply ThreshMax to the logits.

        :param inputs: Logits. A non-floating input is promoted to the compute dtype.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused here; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Probabilities of the same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        # A non-floating input is promoted to the compute dtype (D-040): Keras autocasts a
        # floating input only, and the arithmetic below needs a float.
        inputs = as_floating(inputs, self.compute_dtype)
        return self._compute_threshmax(inputs)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the output shape, which equals the input shape.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: The same shape tuple, unchanged.
        :rtype: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` is out of range for the
            rank of ``input_shape`` (a ``ValueError``), the same predicate
            :meth:`call` enforces.
        """
        check_axis(self.axis, input_shape)
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        ``slope`` is written from ``slope_initial_value``, the constructor
        argument, not from the current value of the ``slope`` weight. A
        trained slope is restored from the weights file, not from here.

        :return: The base Layer config plus ``axis``, ``slope``,
            ``epsilon``, ``trainable_slope``, and the serialized slope
            initializer (``None`` unless one was given), regularizer and
            constraint.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            'axis': self.axis,
            'slope': self.slope_initial_value,
            'epsilon': self.epsilon,
            'trainable_slope': self.trainable_slope,
            'slope_initializer': keras.initializers.serialize(self.slope_initializer),
            'slope_regularizer': keras.regularizers.serialize(self.slope_regularizer),
            'slope_constraint': keras.constraints.serialize(self.slope_constraint),
        })
        return config

    def __repr__(self) -> str:
        """Return a short representation showing the config and layer name.

        :return: A string such as
            ``ThreshMax(axis=-1, slope=10.0, mode='fixed', name='thresh_max')``.
        :rtype: str
        """
        mode = "learnable" if self.trainable_slope else "fixed"
        return (f"ThreshMax(axis={self.axis}, slope={self.slope_initial_value}, "
                f"mode='{mode}', name='{self.name}')")


# ---------------------------------------------------------------------
# Functional interface
# ---------------------------------------------------------------------


def _threshmax(
        x: keras.KerasTensor,
        axis: int,
        slope: Union[float, keras.KerasTensor],
        epsilon: float,
) -> keras.KerasTensor:
    """
    The ThreshMax computation, in ``x``'s dtype: softmax, gate on the
    deviation from ``1/N``, multiply, renormalize.

    Shared by :meth:`ThreshMax.call` (``slope`` is its slope weight) and by
    :func:`thresh_max` (``slope`` is a Python float), so the function builds
    no layer, holds no variable and keeps a float64 input in float64.

    :param x: Logits.
    :type x: keras.KerasTensor
    :param axis: Axis to normalize and gate over.
    :type axis: int
    :param slope: Gate steepness, a float or a tensor in ``x``'s dtype.
    :type slope: Union[float, keras.KerasTensor]
    :param epsilon: Added to the renormalization denominator.
    :type epsilon: float
    :return: Probabilities summing to 1 over ``axis``.
    :rtype: keras.KerasTensor
    """
    check_axis(axis, x.shape)
    y_soft = keras.activations.softmax(x, axis=axis)

    # N is read from the tensor, so it can vary between calls.
    num_classes = keras.ops.shape(x)[axis]
    uniform_prob = 1.0 / keras.ops.cast(num_classes, x.dtype)
    confidence_diff = y_soft - uniform_prob

    gate = ThreshMax._differentiable_step(confidence_diff, slope=slope, shift=0.0)

    # Multiplicative, not a hard mask: the gate is increasing in p, so
    # class ORDER survives. Ratios between classes do not.
    y_stepped = y_soft * gate

    # No degenerate-case branch needed. The gated sum's floor depends on
    # slope: measured 0.500000 at slope=10 (uniform input) and 0.34528 at
    # slope=50, the top of the default constraint. Both are far above the
    # default epsilon=1e-12. See the module docstring for the sweeps.
    total_sum = keras.ops.sum(y_stepped, axis=axis, keepdims=True)
    return y_stepped / (total_sum + epsilon)


@register_dl_technique("dl_techniques.layers.activations.thresh_max")
def thresh_max(
        x: keras.KerasTensor,
        axis: int = -1,
        slope: Union[float, keras.KerasTensor] = _DEFAULT_SLOPE,
        epsilon: float = 1e-12
) -> keras.KerasTensor:
    """Apply ThreshMax without a layer: a fixed slope, no variable.

    Runs the same computation as :class:`ThreshMax` (:func:`_threshmax`) in
    ``x``'s dtype. It used to build a fresh float32 ``ThreshMax`` per call,
    which narrowed a float64 input to float32 and created a variable inside
    any ``tf.function`` that called it (D-218).

    ``slope`` may be an eager scalar tensor as well as a float. It may not be
    a symbolic ``KerasTensor``: it is converted with ``float()``, which a
    symbolic tensor refuses with a ``TypeError``.

    :param x: Logits. A non-floating input is promoted to ``keras.config.floatx()``.
    :type x: keras.KerasTensor
    :param axis: Axis to normalize and gate over. Defaults to -1.
    :type axis: int
    :param slope: Gate steepness. Must be positive. Defaults to 10.0.
    :type slope: Union[float, keras.KerasTensor]
    :param epsilon: Added to the renormalization denominator. Must be
        positive. Defaults to 1e-12.
    :type epsilon: float
    :return: Probabilities of the same shape as ``x``.
    :rtype: keras.KerasTensor
    :raises ActivationArgumentTypeError: If ``axis`` is not an integer (a
        ``bool`` is rejected; a NumPy integer is accepted). It is both a
        ``TypeError`` and a ``ValueError``.
    :raises ActivationArgumentError: If ``epsilon`` or ``slope`` is not a positive finite
        number, or if ``axis`` is out of range for the rank of ``x``.
    """
    axis = validate_axis_arg("axis", axis)
    epsilon = require_finite("epsilon", epsilon, positive=True)
    # `float()` first: an eager scalar tensor is allowed here, and
    # `require_finite` takes Python numbers.
    if slope is None or isinstance(slope, (bool, np.bool_)):
        raise ActivationArgumentTypeError(
            f"slope must be a positive finite number, got {slope!r}"
        )
    try:
        slope = float(slope)
    except (TypeError, ValueError) as error:
        raise ActivationArgumentTypeError(
            f"slope must be a positive finite number, got {slope!r}"
        ) from error
    slope = require_finite("slope", slope, positive=True)
    # A non-floating input is promoted to ``keras.config.floatx()`` (D-040).
    x = as_floating(x, keras.config.floatx())
    return _threshmax(x, axis, slope, epsilon)

# ---------------------------------------------------------------------
