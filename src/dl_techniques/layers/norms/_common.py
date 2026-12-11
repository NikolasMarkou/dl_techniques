"""Shared argument validation for ``layers/norms/``.

The module holds the axis type check (``canonical_axis``), the axis resolver
that ``build()`` runs against the input rank (``resolve_axes``), the layout of
a weight stored in written axis order (``ascending_weight_layout``), the
constructor-argument checkers (``require_positive``, ``require_int``,
``require_open_unit``, ``require_bool``, ``require_choice``,
``require_keras_spec``) and the two gains the band families apply before their
sigmoid or tanh.

Everything here is deliberately small and free of layer state. Each helper
raises before a backend ever sees the value. The package's exception policy
(owner item O7): a wrong TYPE raises ``TypeError``, a wrong VALUE raises
``ValueError``, and the message reads ``"<arg> must be <rule>, got <value!r>"``.
A bool is a wrong type wherever a number is expected. ``resolve_axes``
prefixes its messages with the owning class name.

The decision that created the module is ``plan-2026-12-11T070325-3daebcd6/D-006``.
"""

import math
import numbers
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "AxisSpec",
    "canonical_axis",
    "resolve_axes",
    "ascending_weight_layout",
    "require_positive",
    "require_int",
    "require_open_unit",
    "require_bool",
    "require_choice",
    "require_keras_spec",
    "BAND_SIGMOID_GAIN",
    "BAND_TANH_GAIN",
]

#: What every layer in this package accepts for ``axis``.
AxisSpec = Union[int, Sequence[int]]

#: The two gains the band families apply to their logit before the sigmoid/tanh.
#: One definition each, imported by every band class.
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
    sort: bool = False,
) -> Tuple[int, ...]:
    """Resolve an axis spec against a known input rank.

    Axis 0 is the batch dimension, and every class of the package refuses it
    (owner item O8): a per-sample statistic or weight over it would mix the
    samples of a batch, or size a weight by the batch. A negative axis that
    resolves to 0 (``-rank``) is refused the same way.

    The ORDER of a multi-axis spec is preserved unless ``sort`` is set. A layer
    that sizes a weight by the axes stores it in the written order
    (``plan-2026-08-25T195813-d5a035ab/D-004``) and applies it transposed to
    ascending order (``plan-2026-12-11T133644-321957aa/D-007``), so it needs the
    written order back from here.

    :param axis: The canonicalized axis spec.
    :type axis: AxisSpec
    :param rank: Rank of the input tensor.
    :type rank: int
    :param owner: Class name, used in the error messages.
    :type owner: str
    :param sort: Whether to sort the resolved axes ascending.
    :type sort: bool

    :return: The resolved, non-negative axes, in input order unless ``sort``.
    :rtype: Tuple[int, ...]

    :raises ValueError: If an axis is out of range, appears twice, or names the
        batch dimension.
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
        if value == 0:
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


def ascending_weight_layout(
    resolved_axes: Sequence[int], input_shape: Sequence[Optional[int]]
) -> Tuple[Optional[Tuple[int, ...]], Tuple[Optional[int], ...]]:
    """How to lay a weight stored in WRITTEN axis order onto the input.

    A layer that sizes a weight by ``axis`` stores it with one dimension per
    axis, in the order the caller wrote them
    (``plan-2026-08-25T195813-d5a035ab/D-004``). To multiply the input it is
    transposed by ``perm`` to ascending axis order and then reshaped to
    ``broadcast_shape`` (``plan-2026-12-11T133644-321957aa/D-007``). Callers:
    ``_RMSNormBase`` (``scale``) and ``DynamicTanh`` (``weight`` and ``bias``).

    :param resolved_axes: Non-negative axes as ``resolve_axes(sort=False)``
        returns them.
    :type resolved_axes: Sequence[int]
    :param input_shape: The input shape the layer is built on.
    :type input_shape: Sequence[Optional[int]]

    :return: ``(perm, broadcast_shape)``. ``perm`` is the argsort of
        ``resolved_axes``, or ``None`` when they are already ascending (no
        transpose needed). ``broadcast_shape`` has the input rank, the input's
        size at each axis in ``resolved_axes`` and 1 elsewhere. Never raises.
    :rtype: Tuple[Optional[Tuple[int, ...]], Tuple[Optional[int], ...]]
    """
    order = sorted(range(len(resolved_axes)), key=lambda i: resolved_axes[i])
    perm = None if order == list(range(len(order))) else tuple(order)
    broadcast_shape = tuple(
        input_shape[i] if i in resolved_axes else 1 for i in range(len(input_shape))
    )
    return perm, broadcast_shape


def _require_real(name: str, value: Any) -> float:
    """Return ``float(value)`` for a real number; a bool, a 0-d array or a str is a TypeError."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}: {value!r}"
        )
    return float(value)


def require_positive(name: str, value: Any) -> float:
    """Return ``value`` as a float after checking it is a positive, finite real.

    :param name: Argument name, used in the error message.
    :type name: str
    :param value: The value to check.
    :type value: Any

    :return: ``float(value)``.
    :rtype: float

    :raises TypeError: If the value is a bool or not a real number.
    :raises ValueError: If the value is not strictly positive, or is nan or inf.
    """
    result = _require_real(name, value)
    if not result > 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def require_int(name: str, value: Any, *, minimum: int) -> int:
    """Return ``value`` as an ``int`` after checking it is an integer ``>= minimum``.

    A NumPy integer passes; a bool, a float (even a whole one) or a str does not.

    :param name: Argument name, used in the error message.
    :type name: str
    :param value: The value to check.
    :type value: Any
    :param minimum: The smallest legal value.
    :type minimum: int

    :return: ``int(value)``.
    :rtype: int

    :raises TypeError: If the value is a bool or not an integer.
    :raises ValueError: If the value is below ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}: {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return int(value)


def require_open_unit(name: str, value: Any) -> float:
    """Return ``value`` as a float after checking ``0 < value < 1``.

    :param name: Argument name, used in the error message.
    :type name: str
    :param value: The value to check.
    :type value: Any

    :return: ``float(value)``.
    :rtype: float

    :raises TypeError: If the value is a bool or not a real number.
    :raises ValueError: If the value is not strictly between 0 and 1 (nan included).
    """
    result = _require_real(name, value)
    if not 0.0 < result < 1.0:
        raise ValueError(f"{name} must be between 0 and 1 exclusive, got {value!r}")
    return result


# DECISION plan-2026-12-11T133644-321957aa/D-008
# Do NOT swap these checkers for layers/activations/common.py's require_bool /
# require_finite: they raise ActivationArgumentTypeError, which subclasses BOTH
# ValueError and TypeError so old `except ValueError` handlers keep catching a
# wrong type. That is a compatibility bridge the owner's no-legacy-compat rule
# rejects, and it makes the TypeError/ValueError contract ambiguous. Keep plain
# TypeError here; conformance C11 asserts the exception is NOT also a ValueError.
def require_bool(name: str, value: Any) -> bool:
    """Return ``value`` as a Python ``bool``; a ``numpy.bool_`` passes, ``1`` does not.

    :param name: Argument name, used in the error message.
    :type name: str
    :param value: The value to check.
    :type value: Any

    :return: ``bool(value)``.
    :rtype: bool

    :raises TypeError: If the value is neither a ``bool`` nor a ``numpy.bool_``.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}: {value!r}")
    return bool(value)


def require_choice(name: str, value: Any, choices: Sequence[str]) -> str:
    """Return ``value`` after checking it is one of the string ``choices``.

    :param name: Argument name, used in the error message.
    :type name: str
    :param value: The value to check.
    :type value: Any
    :param choices: The legal strings.
    :type choices: Sequence[str]

    :return: ``value`` unchanged.
    :rtype: str

    :raises TypeError: If the value is not a ``str``.
    :raises ValueError: If the value is a ``str`` outside ``choices``.
    """
    if not isinstance(value, str):
        raise TypeError(
            f"{name} must be a str, one of {tuple(choices)!r}, got "
            f"{type(value).__name__}: {value!r}"
        )
    if value not in choices:
        raise ValueError(f"{name} must be one of {tuple(choices)!r}, got {value!r}")
    return value


def require_keras_spec(name: str, value: Any) -> Any:
    """Check the TYPE of a Keras identifier before ``keras.<module>.get`` resolves it.

    Legal types: ``None``, a ``str`` name, a serialized ``dict`` or a callable (an
    instance or a class). Keras' ``get`` raises ``ValueError`` for ``True`` or ``1.5``;
    this check turns those into a ``TypeError``. An unknown string is the right type
    with a wrong value, so it still reaches Keras and its ``ValueError``.

    :param name: Argument name, used in the error message.
    :type name: str
    :param value: An initializer, regularizer, constraint or activation spec.
    :type value: Any

    :return: ``value`` unchanged, for the caller's ``keras.<module>.get``.
    :rtype: Any

    :raises TypeError: If the value is none of the legal types.
    """
    if value is None or isinstance(value, (str, dict)) or callable(value):
        return value
    raise TypeError(
        f"{name} must be None, a str, a dict or a callable, got "
        f"{type(value).__name__}: {value!r}"
    )
