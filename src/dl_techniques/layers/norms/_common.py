"""Shared argument validation for ``layers/norms/``.

The module holds the axis type check (``canonical_axis``), the axis resolver
that ``build()`` runs against the input rank (``resolve_axes``), the
positive-and-finite check for stabilizers and the other strictly positive
hyperparameters (``require_positive``) and the two gains the band families
apply before their sigmoid or tanh.

Everything here is deliberately small and free of layer state. Each helper
raises before a backend ever sees the value. ``canonical_axis`` and
``require_positive`` use the package's message shape,
``"<arg> must be <rule>, got <value!r>"``; ``resolve_axes`` prefixes its
messages with the owning class name.

The decision that created the module is ``plan-2026-12-11T070325-3daebcd6/D-006``.
"""

import math
import numbers
from typing import Any, Sequence, Tuple, Union

from dl_techniques.utils.logger import logger

__all__ = [
    "AxisSpec",
    "canonical_axis",
    "resolve_axes",
    "require_positive",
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
    forbid_batch: bool = False,
    sort: bool = False,
) -> Tuple[int, ...]:
    """Resolve an axis spec against a known input rank.

    The ORDER of a multi-axis spec is preserved unless ``sort`` is set. Sorting
    is a behaviour change: ``RMSNorm`` keeps a non-ascending tuple on purpose
    (``plan-2026-08-25T195813-d5a035ab/D-004``) because its broadcast depends on
    the order the caller wrote.

    :param axis: The canonicalized axis spec.
    :type axis: AxisSpec
    :param rank: Rank of the input tensor.
    :type rank: int
    :param owner: Class name, used in the error messages.
    :type owner: str
    :param forbid_batch: Whether axis 0 must be refused. When it is not, axis 0
        logs one warning. Call this from ``build()``, which runs once per layer,
        so the factory's throwaway validation construction never logs it.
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
        if value == 0:
            if forbid_batch:
                raise ValueError(
                    f"{owner}: axis 0 (the batch dimension) cannot be normalized, got "
                    f"axis={entry!r}"
                )
            logger.warning(
                "%s: axis=%r resolves to axis 0, the batch dimension, so the "
                "statistics mix the samples of a batch and an output depends on the "
                "batch it arrived in.",
                owner,
                entry,
            )
        resolved.append(value)

    if len(set(resolved)) != len(resolved):
        raise ValueError(
            f"{owner}: axis names the same dimension twice, got axis={axis!r} "
            f"(resolved to {tuple(resolved)})"
        )

    return tuple(sorted(resolved)) if sort else tuple(resolved)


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
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}: {value!r}"
        )
    result = float(value)
    if not result > 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result
