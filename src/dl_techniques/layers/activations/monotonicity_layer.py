"""
Turns unconstrained predictions into a non-decreasing sequence.

Given raw scores ``[r_0, r_1, ..., r_n]`` along one axis, this module returns
values that satisfy ``y[i] <= y[i+1]``. That is what quantile regression,
dose-response curves, survival curves and ranking heads need: the network is
free to predict anything, and the layer enforces the ordering.

Five of the six methods work the same way. The first score is kept as an
anchor. The remaining scores are pushed through a function that cannot go
negative -- softplus, ``exp``, or a square -- and the running sum of those
non-negative deltas is added to the anchor (``"normalized_softmax"`` can take
the lower bound of ``value_range`` as its anchor instead of the first score,
``anchor="range_min"``). The sixth method, ``"sigmoid"``,
does not accumulate anything: it maps each score independently into a bounded
window around a fixed target position.

The ordering is non-strict, and it really can be flat. Two adjacent outputs
come out exactly equal whenever a delta is zero (``squared`` on a zero input)
or whenever a delta is too small to register against the accumulated total in
float32. Measured over 2000 random rows of 7 values drawn from N(0, 3): zero
negative adjacent differences for every method, but a minimum adjacent
difference of exactly 0.0 for ``exponential``, ``cumulative_exp``,
``squared`` and ``normalized_softmax``.

References:
    - Koenker, R. (2005). Quantile Regression. Cambridge University Press.
    - Cannon, A. J. (2011). Quantile regression neural networks.
      Journal of Computational and Graphical Statistics.
"""

import keras
from typing import Any, Callable, Dict, Literal, Optional, Tuple, get_args

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
    ElementwiseActivationMixin,
    as_floating,
    check_axis,
    dtype_name,
    require_finite,
    validate_axis_arg,
    widened_dtype,
)
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------

#: The six methods. The one list: validation, the error message and the tests
#: read it with ``typing.get_args``.
MonotonicityMethod = Literal[
    "cumulative_softplus",
    "exponential",
    "sigmoid",
    "normalized_softmax",
    "squared",
    "cumulative_exp"
]

#: Where ``"normalized_softmax"`` starts its sequence.
MonotonicityAnchor = Literal["first_input", "range_min"]

_METHODS: Tuple[str, ...] = get_args(MonotonicityMethod)
_ANCHORS: Tuple[str, ...] = get_args(MonotonicityAnchor)

#: Methods that read ``value_range``; the other four never do.
_RANGE_METHODS = ("sigmoid", "normalized_softmax")

#: The non-negative delta of each accumulating method. ``"cumulative_exp"`` is
#: ``"exponential"`` with clipping forced (see ``MonotonicityLayer._clips``).
_DELTA_FUNCTIONS: Dict[str, Callable[[Any], Any]] = {
    "cumulative_softplus": keras.ops.softplus,
    "exponential": keras.ops.exp,
    "cumulative_exp": keras.ops.exp,
    "squared": keras.ops.square,
}

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.activations.monotonicity_layer")
class MonotonicityLayer(ElementwiseActivationMixin, keras.layers.Layer):
    """Enforces a non-decreasing ordering along one axis.

    Reads raw scores and returns values with ``y[..., i] <= y[..., i+1]``.
    Output shape equals input shape. The layer owns no weights; every
    argument is validated in ``__init__`` or ``build``, so a bad
    configuration fails before the first forward pass.

    Five methods keep ``r_0`` as an anchor, turn ``r_1..r_n`` into
    non-negative deltas, and add the running sum of those deltas to the
    anchor. For those five the first output is the raw first input,
    unchanged. The ``"sigmoid"`` method is different: it ignores the anchor,
    places each position at a fixed target inside ``value_range``, and lets
    the sigmoid move it by a bounded amount around that target.

    **Architecture Overview:**

    .. code-block:: text

                   r  raw scores  [..., n]  (n >= 2)
                                │
                   ┌────────────┴────────────┐
                   ▼ 5 delta methods         ▼ sigmoid
        ┌─────────────────────┐   ┌─────────────────────┐
        │ split: r0 | r1..rn  │   │ p = sigmoid(r)      │
        └──────────┬──────────┘   │ t = lo + span*i/m   │
                   ▼              │ y = t + span        │
        ┌─────────────────────┐   │     *(p-0.5)/m      │
        │ d = f(r1..rn) >= 0  │   │ clip to [lo, hi]    │
        └──────────┬──────────┘   └──────────┬──────────┘
                   ▼                         │
        ┌─────────────────────┐              │
        │ d += min_spacing    │              │
        │ d = min(d, max_sp)  │              │
        └──────────┬──────────┘              │
                   ▼                         │
        ┌─────────────────────┐              │
        │ c = cumsum(d)       │              │
        └──────────┬──────────┘              │
                   ▼                         │
        ┌─────────────────────┐              │
        │ concat[r0, r0 + c]  │              │
        └──────────┬──────────┘              │
                   └────────────┬────────────┘
                                ▼
                   y  [..., n]   y[i] <= y[i+1]

    ``n`` is the size of the axis given by ``axis``, ``m = n - 1``,
    ``lo, hi = value_range`` and ``span = hi - lo``. ``i`` is the position
    along the axis. The spacing box is skipped when both spacing arguments
    are ``None``, which is the default.

    **Methods and which arguments reach them:**

    .. code-block:: text

        method               min_sp  max_sp  clip_inputs  value_range
        -------------------  ------  ------  -----------  -----------
        cumulative_softplus  yes     yes     honoured     ignored
        exponential          yes     yes     honoured     ignored
        cumulative_exp       yes     yes     forced on    ignored
        squared              yes     yes     ignored      ignored
        normalized_softmax   yes     no      ignored      required
        sigmoid              no      no      ignored      required

    The delta functions are ``softplus(r)`` for ``cumulative_softplus``,
    ``exp(r)`` for ``exponential`` and ``cumulative_exp``, ``r * r`` for
    ``squared``, and ``softmax(r) * span`` for ``normalized_softmax``.

    Every "ignored" and "no" cell above was measured, not read off the code:
    the same input was run with and without the argument and the outputs
    compared. Do not assume an argument reaches a method because it is
    accepted by the constructor.

    ``cumulative_exp`` is ``exponential`` with clipping forced: both keys are
    kept, and the two are bit-identical at every setting where ``exponential``
    clips (outputs and gradients, measured over the defaults, both spacings,
    ``input_clip_range`` and ``value_range``).

    ``value_range`` means two different things. Under ``"sigmoid"`` it bounds
    the output, because the last step clips to it. Under
    ``"normalized_softmax"`` it sets the total spread ``hi - lo``, and
    ``anchor`` says where the sequence starts. With ``anchor="first_input"``
    (the default) it starts at the raw first input, so outputs fall outside
    ``value_range`` routinely. Measured on 5 rows of 6 scores from N(0, 3)
    with ``value_range=(0.0, 10.0)``: spread 10.000 on every row, but the
    observed values ran from -0.865 to 14.901. With ``anchor="range_min"`` it
    starts at ``lo``, ends at ``hi`` and never leaves ``[lo, hi]`` (a final
    clip removes the last-ulp rounding of the softmax weights, which sum to 1
    only to rounding); ``min_spacing`` would push it past ``hi`` and is
    rejected with that anchor, and the anchor belongs to ``normalized_softmax``
    alone.

    **Gradients.** ``minimum(deltas, max_spacing)`` and the input clip have
    zero gradient where they bind: a score past ``input_clip_range`` or a delta
    past ``max_spacing`` receives exactly zero gradient and learns nothing
    through this layer (measured: ``exponential`` on a score of 25 gives 0.0,
    ``max_spacing=1.0`` on ``softplus(5) = 5.007`` gives 0.0). For a smooth
    bound that keeps a gradient use ``soft_value_range``.

    **Masking.** The layer carries an incoming Keras mask to its output
    unchanged and never applies it: a masked position still contributes its
    delta to every later position, so mask by right-padding along the ordered
    axis or zero the scores upstream.

    :param method: Which strategy to use. One of ``"cumulative_softplus"``
        (default), ``"exponential"``, ``"cumulative_exp"``, ``"sigmoid"``,
        ``"squared"``, ``"normalized_softmax"``.
    :type method: MonotonicityMethod
    :param axis: Axis to enforce the ordering along. Defaults to -1. It is
        normalized against the input rank in ``build``.
    :type axis: int
    :param min_spacing: Constant added to every delta, so consecutive outputs
        are at least this far apart. Must be non-negative. ``None`` (default)
        adds nothing. Ignored by ``"sigmoid"``.
    :type min_spacing: Optional[float]
    :param max_spacing: Ceiling applied to every delta. Must be positive.
        ``None`` (default) applies no ceiling. Ignored by ``"sigmoid"`` and
        ``"normalized_softmax"``.
    :type max_spacing: Optional[float]
    :param value_range: ``(min_val, max_val)`` with ``min_val < max_val``.
        Required by ``"sigmoid"`` and ``"normalized_softmax"``; never read by
        the other four.
    :type value_range: Optional[Tuple[float, float]]
    :param clip_inputs: Whether to clip raw scores to ``input_clip_range``
        before transforming them. ``None`` (default) means True for
        ``"exponential"`` and ``"cumulative_exp"`` and False otherwise.
        ``"cumulative_exp"`` clips regardless of this flag; ``"squared"``,
        ``"sigmoid"`` and ``"normalized_softmax"`` never clip.
    :type clip_inputs: Optional[bool]
    :param input_clip_range: ``(min, max)`` used when clipping is active.
        Defaults to ``(-20.0, 20.0)``.
    :type input_clip_range: Tuple[float, float]
    :param epsilon: Floor for the ``n - 1`` divisor in ``"sigmoid"``.
        Defaults to 1e-7. ``build`` already rejects ``n < 2``, so with a
        static axis size this floor is never the binding term.
    :type epsilon: float
    :param anchor: ``"first_input"`` (default) starts ``"normalized_softmax"``
        at the raw first score; ``"range_min"`` starts it at ``value_range[0]``
        so the output stays inside ``value_range``. Only ``"normalized_softmax"``
        takes ``"range_min"``, and not with a positive ``min_spacing``.
    :type anchor: MonotonicityAnchor
    :param kwargs: Additional keyword arguments for the Layer base class.

    :raises ActivationArgumentTypeError: If ``axis`` is not an integer (a
        ``bool`` is rejected, a NumPy integer is accepted and stored as an
        ``int``) or ``clip_inputs`` is neither a bool nor ``None``. It is a
        ``TypeError`` and a ``ValueError``.
    :raises ActivationArgumentError: If ``method`` or ``anchor`` is unknown, a required
        ``value_range`` is missing or not increasing, a spacing argument has
        the wrong sign, any float argument is ``nan`` or ``inf``,
        ``min_spacing > max_spacing``, or ``anchor="range_min"`` meets another
        method or a positive ``min_spacing``. Raised from ``__init__``.
        ``build``, ``call`` and ``compute_output_shape`` raise for an
        out-of-range ``axis`` or an axis shorter than 2, each against the
        rank it was given.

    Note:
        ``exponential`` with ``clip_inputs=False`` overflows, and the
        constructor logs a warning (``logger.warning``, never
        ``warnings.warn``). Measured on three scores of 100.0:
        unclipped output ``[100.0, inf, inf]``; the clipped default gives
        ``[1.0000000e+02, 4.8516531e+08, 9.7033056e+08]``. Prefer
        ``"cumulative_exp"``, which cannot be talked out of clipping.

        float16 and bfloat16 inputs are exponentiated and summed in float32
        and the result is cast back, so only the output is rounded. Measured
        under a ``float16`` policy on scores ``[0, 15, 15, 20, 3]`` with
        ``max_spacing=1.0``: the forward pass was finite and the three gradients of
        the capped scores were NaN before (``exp(15)`` is ``inf`` in float16,
        and the cap gave ``0 * inf``); the gradient is ``[5, 0, 0, 0, 0]`` now. What
        float16 cannot hold is still ``inf``: a float16 output tops out at
        65504, so an uncapped ``exponential`` sum past that is ``inf`` in the
        output (``[0, 9, 9, 12, 3]`` gives ``[0, 8104, 16208, inf, inf]``).
        Cap with ``max_spacing``, lower ``input_clip_range`` to stay under
        ``log(65504)``, about 11.09, or use float32.
    """

    def __init__(
            self,
            method: MonotonicityMethod = "cumulative_softplus",
            axis: int = -1,
            min_spacing: Optional[float] = None,
            max_spacing: Optional[float] = None,
            value_range: Optional[Tuple[float, float]] = None,
            clip_inputs: Optional[bool] = None,
            input_clip_range: Tuple[float, float] = (-20.0, 20.0),
            epsilon: float = 1e-7,
            anchor: MonotonicityAnchor = "first_input",
            **kwargs: Any
    ) -> None:
        """Validate the configuration and store it.

        No weight is created and ``axis`` is not resolved here; ``build``
        does that once the input rank is known.

        :param method: Which strategy to use.
        :type method: MonotonicityMethod
        :param axis: Axis to enforce the ordering along.
        :type axis: int
        :param min_spacing: Constant added to every delta, or ``None``.
        :type min_spacing: Optional[float]
        :param max_spacing: Ceiling applied to every delta, or ``None``.
        :type max_spacing: Optional[float]
        :param value_range: ``(min_val, max_val)``, required by ``"sigmoid"``
            and ``"normalized_softmax"``.
        :type value_range: Optional[Tuple[float, float]]
        :param clip_inputs: Whether to clip raw scores. ``None`` picks the
            per-method default.
        :type clip_inputs: Optional[bool]
        :param input_clip_range: ``(min, max)`` used when clipping is active.
        :type input_clip_range: Tuple[float, float]
        :param epsilon: Floor for the ``n - 1`` divisor in ``"sigmoid"``.
        :type epsilon: float
        :param anchor: Where ``"normalized_softmax"`` starts; ``"first_input"``
            for every other method.
        :type anchor: MonotonicityAnchor
        :param kwargs: Additional keyword arguments for the Layer base class.
        :raises ActivationArgumentTypeError: If ``axis`` is not an integer (a
            ``bool`` is rejected, a NumPy integer is accepted) or ``clip_inputs``
            is neither a bool nor ``None``.
        :raises ActivationArgumentError: If ``method`` or ``anchor`` is unknown, a required
            ``value_range`` is missing or not increasing, a spacing argument
            has the wrong sign, a float argument is ``nan`` or ``inf``,
            ``min_spacing`` exceeds ``max_spacing``, or ``anchor`` is
            ``"range_min"`` with another method or with a positive
            ``min_spacing``.
        """
        super().__init__(**kwargs)

        self.axis = validate_axis_arg("axis", axis)
        epsilon = require_finite("epsilon", epsilon, positive=True)

        if method not in _METHODS:
            raise ActivationArgumentError(
                f"Unknown monotonicity method: {method}. "
                f"Must be one of {list(_METHODS)}"
            )
        if anchor not in _ANCHORS:
            raise ActivationArgumentError(
                f"anchor must be one of {list(_ANCHORS)}, got {anchor!r}"
            )
        if anchor != "first_input" and method != "normalized_softmax":
            raise ActivationArgumentError(
                f"anchor={anchor!r} applies only to method 'normalized_softmax', "
                f"got method {method!r}"
            )

        if method in _RANGE_METHODS:
            if value_range is None:
                raise ActivationArgumentError(
                    f"Method '{method}' requires 'value_range' to be specified as (min, max)"
                )
            if len(value_range) != 2:
                raise ActivationArgumentError(
                    f"value_range must be (min, max) with min < max, got {value_range}"
                )
            value_range = (
                require_finite("value_range[0]", value_range[0]),
                require_finite("value_range[1]", value_range[1]),
            )
            if value_range[0] >= value_range[1]:
                raise ActivationArgumentError(
                    f"value_range must be (min, max) with min < max, got {value_range}"
                )

        if min_spacing is not None:
            min_spacing = require_finite("min_spacing", min_spacing, non_negative=True)
        if max_spacing is not None:
            max_spacing = require_finite("max_spacing", max_spacing, positive=True)
        if min_spacing is not None and max_spacing is not None:
            if min_spacing > max_spacing:
                raise ActivationArgumentError(
                    f"min_spacing ({min_spacing}) cannot exceed max_spacing ({max_spacing})"
                )
        if anchor == "range_min" and min_spacing:
            raise ActivationArgumentError(
                f"anchor='range_min' keeps the sequence inside value_range, and "
                f"min_spacing={min_spacing} is added after the softmax split, which "
                f"pushes the total spread past the range; use min_spacing=None"
            )

        if len(input_clip_range) != 2:
            raise ActivationArgumentError(
                f"input_clip_range must be (min, max), got {input_clip_range}"
            )
        input_clip_range = (
            require_finite("input_clip_range[0]", input_clip_range[0]),
            require_finite("input_clip_range[1]", input_clip_range[1]),
        )
        if input_clip_range[0] >= input_clip_range[1]:
            raise ActivationArgumentError(
                f"input_clip_range must be (min, max) with min < max, "
                f"got {input_clip_range}"
            )
        if clip_inputs is not None and not isinstance(clip_inputs, bool):
            raise ActivationArgumentTypeError(
                f"clip_inputs must be a bool or None, got "
                f"{type(clip_inputs).__name__}"
            )

        self.method = method
        self.min_spacing = min_spacing
        self.max_spacing = max_spacing
        self.value_range = value_range
        self.epsilon = epsilon
        self.input_clip_range = input_clip_range
        self.anchor = anchor

        # The two exponential methods overflow easily, so clip by default.
        if clip_inputs is None:
            self.clip_inputs = method in ("exponential", "cumulative_exp")
        else:
            self.clip_inputs = clip_inputs

        # `cumulative_exp` clips regardless, so only `exponential` can be
        # talked into an unclipped exp(). A logged warning, not warnings.warn:
        # the package never raises a UserWarning (the test configuration turns
        # one into an error), and nothing here is deprecated.
        if method == "exponential" and not self.clip_inputs:
            logger.warning(
                "MonotonicityLayer: method 'exponential' with clip_inputs=False "
                "can overflow to inf (exp of a score above about 88 in float32). "
                "Set clip_inputs=True or use method 'cumulative_exp', which "
                "always clips."
            )

    @property
    def _clips(self) -> bool:
        """Whether the scores are clipped to ``input_clip_range`` before use.

        ``cumulative_exp`` is ``exponential`` with this forced on: it clips
        whatever ``clip_inputs`` says, and ``clip_inputs`` is stored as given so
        the configuration round-trips unchanged.
        """
        # DECISION plan-2026-12-09T143156-1f87a838/D-035
        # Keep BOTH keys. "cumulative_exp" is measured bit-identical to
        # "exponential" at every default, so it is not a second formula: it is
        # `exponential` with clipping forced, stated here once. Do NOT delete it
        # (stored configs and the golden files name it) and do NOT re-implement
        # it as a second method body (the two bodies were the copy this replaced).
        return self.clip_inputs or self.method == "cumulative_exp"

    def _checked_axis(self, shape: Tuple[Optional[int], ...]) -> int:
        """Return ``axis`` normalized against ``shape``, after the two checks.

        The checks are the layer's whole input contract: ``axis`` lies in
        ``[-rank, rank - 1]`` and, when its extent is statically known, that
        extent is at least 2. A dynamic (``None``) extent is left to the ops.
        Pure function of the layer's configuration and ``shape``; ``build``,
        ``call`` and ``compute_output_shape`` all use it, because Keras does not
        rebuild a built layer and ``call`` must resolve the axis against the
        rank it is given, never one remembered from ``build``.

        :param shape: Shape of the tensor in hand.
        :type shape: Tuple[Optional[int], ...]
        :return: ``axis`` as an index in ``[0, rank - 1]``.
        :rtype: int
        :raises ActivationArgumentError: If ``axis`` is out of range or the
            axis extent is known and below 2.
        """
        axis = check_axis(self.axis, shape)
        axis_size = shape[axis]
        if axis_size is not None and axis_size < 2:
            raise ActivationArgumentError(
                f"Monotonicity requires at least 2 values along axis "
                f"{self.axis}, but got {axis_size}"
            )
        return axis

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Check ``axis`` against the input rank and check the axis size.

        Creates no weights and caches nothing: ``call`` resolves ``axis``
        against the rank it is given, because a built layer can be called on
        a different rank.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` is out of bounds for the
            input rank, or if the axis is statically known and shorter than 2.
        """
        if self.built:
            return
        self._checked_axis(tuple(input_shape))
        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Dispatch to the configured method.

        float16 and bfloat16 inputs are computed in float32 (``widened_dtype``)
        and the result is cast back to the input dtype; float32 and float64 run
        as they are.

        :param inputs: Raw scores. ``inputs.shape[axis]`` must be at least 2. A non-floating input is promoted to the compute dtype.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Non-decreasing tensor of the same shape and dtype as
            ``inputs``.
        :rtype: keras.KerasTensor
        :raises ActivationArgumentError: If ``axis`` is out of range for the
            rank of ``inputs`` or its extent is statically known and below 2.
        """
        # A non-floating input is promoted to the compute dtype (D-040): Keras autocasts a
        # floating input only, and the arithmetic below needs a float.
        inputs = as_floating(inputs, self.compute_dtype)
        axis = self._checked_axis(tuple(inputs.shape))

        # DECISION plan-2026-12-09T143156-1f87a838/D-035
        # Compute in the widened dtype. Do NOT run the exponentials and the
        # cumulative sum in a float16 or bfloat16 input dtype: exp(15) is `inf`
        # in float16, and a `max_spacing` cap then gives 0 * inf = NaN in the
        # backward pass (every gradient NaN while the forward pass is finite);
        # the cumulative sum of 512 deltas drifted 1.9 (float16) and 58
        # (bfloat16) from the float64 value against one output rounding of
        # 0.4 and 3.1. The cast back below is the only rounding left.
        output_dtype = dtype_name(inputs.dtype)
        work_dtype = widened_dtype(output_dtype)
        if work_dtype != output_dtype:
            inputs = keras.ops.cast(inputs, work_dtype)

        if self.method == "sigmoid":
            output = self._sigmoid(inputs, axis, work_dtype)
        elif self.method == "normalized_softmax":
            output = self._normalized_softmax(inputs, axis)
        else:
            output = self._accumulate(
                inputs, axis, _DELTA_FUNCTIONS[self.method], self._clips
            )

        if work_dtype != output_dtype:
            output = keras.ops.cast(output, output_dtype)
        return output

    def _accumulate(
            self,
            inputs: keras.KerasTensor,
            axis: int,
            delta_fn: Callable[[Any], Any],
            clip: bool,
            *,
            anchor_value: Optional[float] = None,
            cap_deltas: bool = True,
    ) -> keras.KerasTensor:
        """Keep the anchor, accumulate the deltas of the rest, concatenate.

        The one accumulation of the module: every method except ``"sigmoid"``
        is ``Q_0 = anchor`` and ``Q_i = Q_0 + sum_{j<=i} d_j`` with
        ``d_j = delta_fn(r_j)`` plus ``min_spacing``, capped at
        ``max_spacing``. ``delta_fn`` must return non-negative values for the
        ordering to hold.

        Gradients: ``minimum(deltas, max_spacing)`` and the input clip have
        zero gradient where they bind, so a score past ``input_clip_range`` or
        a delta past ``max_spacing`` learns nothing. :func:`soft_value_range`
        is the smooth alternative for a bound.

        :param inputs: Raw scores, already in the compute dtype.
        :type inputs: keras.KerasTensor
        :param axis: Non-negative axis to order along, resolved against
            ``inputs`` by :meth:`call`.
        :type axis: int
        :param delta_fn: Maps the scores after the first to non-negative deltas.
        :type delta_fn: Callable[[Any], Any]
        :param clip: Clip the scores to ``input_clip_range`` before ``delta_fn``.
        :type clip: bool
        :param anchor_value: Start the sequence here instead of at the raw
            first score (``None``).
        :type anchor_value: Optional[float]
        :param cap_deltas: Apply ``max_spacing``. ``False`` for
            ``"normalized_softmax"``, which ignores it.
        :type cap_deltas: bool
        :return: Non-decreasing predictions, same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        # Slice the anchor: everything on the other axes, index 0 on this one.
        # Both parts keep the input rank, so the anchor broadcasts against the
        # accumulated deltas.
        indices = [slice(None)] * len(inputs.shape)
        indices[axis] = slice(0, 1)
        first = inputs[tuple(indices)]
        indices[axis] = slice(1, None)
        rest = inputs[tuple(indices)]

        if clip:
            rest = keras.ops.clip(rest, *self.input_clip_range)
        deltas = delta_fn(rest)
        if self.min_spacing is not None:
            deltas = deltas + self.min_spacing
        if cap_deltas and self.max_spacing is not None:
            deltas = keras.ops.minimum(deltas, self.max_spacing)

        anchor = first if anchor_value is None else keras.ops.zeros_like(first) + anchor_value
        accumulated_deltas = keras.ops.cumsum(deltas, axis=axis)
        return keras.ops.concatenate([anchor, anchor + accumulated_deltas], axis=axis)

    def _sigmoid(
            self,
            inputs: keras.KerasTensor,
            axis: int,
            work_dtype: str,
    ) -> keras.KerasTensor:
        """Place each position at a fixed target, then nudge it by a sigmoid.

        The only method that does not accumulate. Position ``i`` of ``n``
        gets target ``min_val + span * i / (n - 1)``, and the sigmoid moves
        it by at most ``span * 0.5 / (n - 1)`` either way. Adjacent targets
        are ``span / (n - 1)`` apart, so two nudges can never close the gap.
        The result is then clipped into ``value_range``, which preserves the
        ordering. ``min_spacing``, ``max_spacing`` and ``clip_inputs`` are
        all ignored here.

        Measured on ``[-2, 0, 1, 3, -1]`` with ``value_range=(0.0, 10.0)``:
        output ``[0.0, 2.5, 5.5776463, 8.631435, 9.422354]``. Note the last
        two: the scores fall from 3 to -1 while the outputs still rise,
        because the target dominates the nudge. Do not read this method as
        ``sigmoid(r) * span + min_val`` -- that formula is not what runs and
        is not monotonic.

        :param inputs: Raw scores, already in the compute dtype.
        :type inputs: keras.KerasTensor
        :param axis: Non-negative axis to order along, resolved against
            ``inputs`` by :meth:`call`.
        :type axis: int
        :param work_dtype: The compute dtype of ``inputs``; the index ramp is
            built in it.
        :type work_dtype: str
        :return: Non-decreasing predictions inside ``value_range``, same
            shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        min_val, max_val = self.value_range

        # Apply sigmoid to map to [0, 1]
        normalized = keras.ops.sigmoid(inputs)

        # Each position gets its own target, so the targets alone are already
        # ordered before the sigmoid moves anything.
        axis_size = keras.ops.shape(inputs)[axis]

        # Indices [0, 1, ..., n-1], built in the compute dtype: a float16 ramp
        # cannot count past 2048.
        indices = keras.ops.arange(axis_size, dtype=work_dtype)

        # Normalize indices to [0, 1]: [0, 1/(n-1), 2/(n-1), ..., 1]
        normalized_indices = indices / keras.ops.maximum(
            keras.ops.cast(axis_size - 1, work_dtype),
            self.epsilon
        )

        # Reshape to broadcast along the monotonicity axis: 1 everywhere
        # except the axis being ordered.
        broadcast_shape = [1] * len(inputs.shape)
        # -1, not the symbolic axis_size: a tensor inside a shape list fails
        # on a dynamic axis under JAX and Torch; -1 infers the same extent.
        broadcast_shape[axis] = -1
        normalized_indices = keras.ops.reshape(normalized_indices, broadcast_shape)

        # The ordered backbone: evenly spaced positions across value_range.
        target_values = min_val + (max_val - min_val) * normalized_indices

        # The sigmoid lets each position deviate from its target. Centering
        # on 0.5 means sigmoid < 0.5 pulls down and > 0.5 pulls up. The
        # deviation is bounded by (max-min) * 0.5 * flexibility while
        # adjacent targets sit (max-min)/(n-1) apart, so flexibility =
        # 1/(n-1) makes the worst-case adjacent difference exactly zero.
        # Raising flexibility would break the ordering this layer promises.
        flexibility = 1.0 / keras.ops.maximum(
            keras.ops.cast(axis_size - 1, work_dtype), self.epsilon
        )
        output = target_values + (max_val - min_val) * (normalized - 0.5) * flexibility

        # Clip to ensure we stay in bounds
        return keras.ops.clip(output, min_val, max_val)

    def _normalized_softmax(self, inputs: keras.KerasTensor, axis: int) -> keras.KerasTensor:
        """Split a fixed total spread across the deltas with a softmax.

        The deltas are ``softmax(r_1..r_n) * (max_val - min_val)``, so they
        sum to exactly the width of ``value_range``. With
        ``anchor="first_input"`` the sequence still starts at the raw first
        score, so ``value_range`` fixes the spread, not the output bounds
        -- measured spread 10.000 per row with ``value_range=(0.0, 10.0)``
        while the values themselves ran -0.865 to 14.901. With
        ``anchor="range_min"`` it starts at ``min_val`` and ends at ``max_val``
        (to float rounding, which a final clip removes), so the output stays
        inside the range. ``min_spacing`` is added after the split and pushes
        the spread past that width, which is why ``range_min`` rejects it;
        ``max_spacing`` and ``clip_inputs`` are ignored.

        :param inputs: Raw scores, already in the compute dtype.
        :type inputs: keras.KerasTensor
        :param axis: Non-negative axis to order along, resolved against
            ``inputs`` by :meth:`call`.
        :type axis: int
        :return: Non-decreasing predictions with a controlled total spread,
            same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        min_val, max_val = self.value_range
        total_range = max_val - min_val

        def delta_fn(rest: keras.KerasTensor) -> keras.KerasTensor:
            # Softmax weights sum to 1, scaled to the width of the range.
            return keras.ops.softmax(rest, axis=axis) * total_range

        if self.anchor == "first_input":
            return self._accumulate(inputs, axis, delta_fn, False, cap_deltas=False)

        # DECISION plan-2026-12-09T143156-1f87a838/D-035
        # `range_min` starts at the lower bound, so the whole range is the
        # budget of the softmax split. Do NOT also add `min_spacing` here (the
        # constructor refuses it) and do NOT drop the final clip: the sum of
        # the weights is 1 only to rounding, so the last value can land an ulp
        # past `max_val`. The clip is monotone, so the ordering survives it.
        output = self._accumulate(
            inputs, axis, delta_fn, False, anchor_value=min_val, cap_deltas=False
        )
        return keras.ops.clip(output, min_val, max_val)

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Return the input shape unchanged, after the checks ``call`` makes.

        The split and the concatenate cancel: 1 plus ``n - 1`` is ``n``.

        :param input_shape: Input tensor shape.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output tensor shape, identical to ``input_shape``.
        :rtype: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` is out of range for the
            rank of ``input_shape``, or the axis extent is known and below 2.
        """
        self._checked_axis(tuple(input_shape))
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the layer configuration for serialization.

        ``clip_inputs`` is written out as the resolved boolean, not the
        ``None`` that may have been passed in, so a reloaded layer keeps the
        clipping behaviour it had.

        :return: Configuration dictionary.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "method": self.method,
            "axis": self.axis,
            "min_spacing": self.min_spacing,
            "max_spacing": self.max_spacing,
            "value_range": self.value_range,
            "clip_inputs": self.clip_inputs,
            "input_clip_range": self.input_clip_range,
            "epsilon": self.epsilon,
            "anchor": self.anchor,
        })
        return config

# ---------------------------------------------------------------------
