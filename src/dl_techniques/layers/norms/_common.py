"""Shared argument validation and statistics helpers for ``layers/norms/``.

Before this module the package carried six copies of the axis type check, six
copies of the sum-of-squares L2 norm and four copies of the band map, and the
copies disagreed: ``RMSNorm(axis=3)`` raised ``IndexError``, ``RMSNorm(axis=-4)``
sized its weight from axis 2 and then failed inside the backend,
``DynamicTanh(axis=[2, 1])`` silently reinterpreted memory, and
``LogitNorm(axis="a")`` constructed and failed later on a string comparison.

Everything here is deliberately small and free of layer state. Each helper raises
before a backend ever sees the value, with the message shape the package uses:
``"<arg> must be <rule>, got <value!r>"``.

See ``decisions.md`` D-006 of plan ``plan-2026-12-11T070325-3daebcd6``.
"""

import numbers
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import keras

__all__ = [
    "AxisSpec",
    "canonical_axis",
    "resolve_axes",
    "require_positive",
    "require_open_unit",
    "require_closed_unit",
    "rms",
    "l2_norm",
    "band_scale",
    "BAND_SIGMOID_GAIN",
    "BAND_TANH_GAIN",
]

#: What every layer in this package accepts for ``axis``.
AxisSpec = Union[int, Sequence[int]]

#: The two gains the band families apply to their logit before the sigmoid/tanh.
#: They were bare ``5.0`` and ``4`` literals in five files.
BAND_SIGMOID_GAIN = 5.0
BAND_TANH_GAIN = 4.0


def canonical_axis(axis: AxisSpec, *, allow_sequence: bool = True) -> Union[int, Tuple[int, ...]]:
    """Validate the TYPE of an axis spec and canonicalize it.

    A ``bool`` is rejected even though it is an ``int`` subclass: ``axis=True``
    means axis 1, which has never been what a caller meant.

    :param axis: An int, or a sequence of ints when the class supports multi-axis
        normalization.
    :type axis: AxisSpec
    :param allow_sequence: Whether a sequence is a legal spelling here.
    :type allow_sequence: bool

    :return: The axis as an ``int``, or as a ``tuple`` of ints.
    :rtype: Union[int, Tuple[int, ...]]

    :raises TypeError: If the spec is a bool, a non-integer, or a sequence where
        the class takes a single int.
    """
    if isinstance(axis, bool):
        raise TypeError(f"axis must be an int or a sequence of ints, got {axis!r}")

    if isinstance(axis, numbers.Integral):
        return int(axis)

    if isinstance(axis, (list, tuple)):
        if not allow_sequence:
            raise TypeError(
                f"axis must be a single int for this layer, got {axis!r}"
            )
        for entry in axis:
            if isinstance(entry, bool) or not isinstance(entry, numbers.Integral):
                raise TypeError(
                    f"every entry of axis must be an int, got {entry!r} in {axis!r}"
                )
        return tuple(int(entry) for entry in axis)

    raise TypeError(
        f"axis must be an int or a sequence of ints, got "
        f"{type(axis).__name__}: {axis!r}"
    )


def resolve_axes(
    axis: AxisSpec,
    rank: int,
    *,
    owner: str,
    forbid_batch: bool = False,
    sort: bool = False,
) -> Tuple[int, ...]:
    """Resolve an axis spec against a known input rank.

    The ORDER of a multi-axis spec is preserved unless ``sort`` is set. Sorting
    is a behaviour change: ``RMSNorm`` keeps a non-ascending tuple on purpose
    (D-004) because its broadcast depends on the order the caller wrote.

    :param axis: The canonicalized axis spec.
    :type axis: AxisSpec
    :param rank: Rank of the input tensor.
    :type rank: int
    :param owner: Class name, used in the error messages.
    :type owner: str
    :param forbid_batch: Whether axis 0 must be refused.
    :type forbid_batch: bool
    :param sort: Whether to sort the resolved axes ascending.
    :type sort: bool

    :return: The resolved, non-negative axes, in input order unless ``sort``.
    :rtype: Tuple[int, ...]

    :raises ValueError: If an axis is out of range, appears twice, or names the
        batch dimension while ``forbid_batch`` is set.
    """
    axes = (axis,) if isinstance(axis, numbers.Integral) else tuple(axis)

    resolved = []
    for entry in axes:
        value = entry + rank if entry < 0 else entry
        if value < 0 or value >= rank:
            raise ValueError(
                f"{owner}: axis {entry} is out of bounds for tensor of dimension "
                f"{rank} (axis must be within [-{rank}, {rank}))"
            )
        if forbid_batch and value == 0:
            raise ValueError(
                f"{owner}: axis 0 (the batch dimension) cannot be normalized, got "
                f"axis={entry!r}"
            )
        resolved.append(value)

    if len(set(resolved)) != len(resolved):
        raise ValueError(
            f"{owner}: axis names the same dimension twice, got axis={axis!r} "
            f"(resolved to {tuple(resolved)})"
        )

    return tuple(sorted(resolved)) if sort else tuple(resolved)


def require_positive(name: str, value: Any) -> float:
    """Return ``value`` as a float after checking it is a positive real.

    :param name: Argument name, used in the error message.
    :type name: str
    :param value: The value to check.
    :type value: Any

    :return: ``float(value)``.
    :rtype: float

    :raises TypeError: If the value is a bool or not a real number.
    :raises ValueError: If the value is not strictly positive.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}: {value!r}"
        )
    result = float(value)
    if not result > 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def require_open_unit(name: str, value: Any) -> float:
    """Return ``value`` as a float after checking it lies strictly inside (0, 1)."""
    result = require_positive(name, value)
    if not result < 1.0:
        raise ValueError(
            f"{name} must be strictly between 0 and 1 (exclusive), got {value!r}"
        )
    return result


def require_closed_unit(name: str, value: Any) -> float:
    """Return ``value`` as a float after checking it lies in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}: {value!r}"
        )
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1 (inclusive), got {value!r}")
    return result


def rms(x_stat: Any, axis: Any, epsilon: float) -> Any:
    """Return ``sqrt(mean(x**2) + epsilon)`` over ``axis``, keepdims=True.

    :param x_stat: The input, already cast to the statistics dtype.
    :type x_stat: keras.KerasTensor
    :param axis: Axis or axes to reduce.
    :type axis: AxisSpec
    :param epsilon: Constant added inside the square root.
    :type epsilon: float

    :return: The RMS, with the reduced axes kept at size 1.
    :rtype: keras.KerasTensor
    """
    mean_square = keras.ops.mean(keras.ops.square(x_stat), axis=axis, keepdims=True)
    return keras.ops.sqrt(mean_square + epsilon)


def l2_norm(x_stat: Any, axis: Any, epsilon: float, form: str = "add") -> Any:
    """Return the L2 norm over ``axis``, keepdims=True, in one of two forms.

    ``add`` is ``sqrt(sum(x**2) + epsilon)``. ``floor`` is
    ``sqrt(max(sum(x**2), epsilon))``, which keeps a finite gradient at an exact
    zero. A class declares its form once and never changes it.

    :param x_stat: The input, already cast to the statistics dtype.
    :type x_stat: keras.KerasTensor
    :param axis: Axis or axes to reduce.
    :type axis: AxisSpec
    :param epsilon: The stabilizer.
    :type epsilon: float
    :param form: ``"add"`` or ``"floor"``.
    :type form: str

    :return: The norm, with the reduced axes kept at size 1.
    :rtype: keras.KerasTensor

    :raises ValueError: If ``form`` is neither ``"add"`` nor ``"floor"``.
    """
    sum_of_squares = keras.ops.sum(keras.ops.square(x_stat), axis=axis, keepdims=True)
    if form == "add":
        return keras.ops.sqrt(sum_of_squares + epsilon)
    if form == "floor":
        return keras.ops.sqrt(keras.ops.maximum(sum_of_squares, epsilon))
    raise ValueError(f"form must be 'add' or 'floor', got {form!r}")


def band_scale(logit: Any, max_band_width: float, gain: float) -> Any:
    """Map a logit to the band ``[1 - max_band_width, 1]``.

    ``(1 - w) + w * sigmoid(gain * logit)``: the logit 0 maps to the band
    midpoint, which is what every band layer starts at.

    :param logit: The band parameter (or the adaptive projection of it).
    :type logit: keras.KerasTensor
    :param max_band_width: The band width ``w``, strictly inside (0, 1).
    :type max_band_width: float
    :param gain: Steepness applied to the logit before the sigmoid.
    :type gain: float

    :return: The scale to multiply the normalized tensor by.
    :rtype: keras.KerasTensor
    """
    return (1.0 - max_band_width) + max_band_width * keras.ops.sigmoid(gain * logit)
