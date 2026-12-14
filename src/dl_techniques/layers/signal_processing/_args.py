"""Argument parsing shared by the ``signal_processing`` layers.

Sigma parsing used to be written four times, once per layer, with four
different rules for ``None``, a non-positive scalar, a bool and a pair: a
scalar ``-3`` was accepted while a pair ``(-3, -3)`` raised, ``NaN`` was
accepted and produced an all-``NaN`` output, and ``GaussianPyramid`` accepted a
bool that ``GaussianFilter`` rejected. Sizes and strides were likewise checked
by hand, so a zero or fractional entry was stored and failed later inside a
backend op.

Every layer now parses through these helpers, so a bad value is a ``ValueError``
at construction and every stored pair is a tuple of builtin values.

Message shape: ``"{Layer}: {name} must be ..., got {value!r}"``. The cores the
existing tests match on ("kernel_size must be length 2", "Invalid sigma value",
"padding must be 'valid', 'same' or 'symmetric'") are preserved.
"""

import math
import numbers
from typing import Any, Optional, Sequence, Tuple

from dl_techniques.utils.logger import warn_once

# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

_PADDINGS = ("valid", "same", "symmetric")


def _prefix(layer: Optional[str]) -> str:
    """Return the ``"{Layer}: "`` prefix for an error message."""
    return f"{layer}: " if layer else ""


def _has_length(value: Any, length: int) -> bool:
    """Return whether ``value`` is a sized, indexable container of ``length``.

    ``str`` and ``bytes`` are excluded: they have a length but are not pairs.
    A NumPy array is accepted even though it is not a ``collections.abc``
    ``Sequence``.

    :param value: The value to inspect.
    :type value: Any
    :param length: The required length.
    :type length: int
    :return: Whether the value can be read as a sequence of that length.
    :rtype: bool
    """
    if isinstance(value, (str, bytes)):
        return False
    return hasattr(value, "__len__") and hasattr(value, "__getitem__") and len(value) == length


def _is_real(value: Any) -> bool:
    """Return whether ``value`` is a real number and not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _is_integral(value: Any) -> bool:
    """Return whether ``value`` is an integer and not a bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


# ---------------------------------------------------------------------
# public helpers
# ---------------------------------------------------------------------

def as_int_pair(
        value: Any,
        name: str,
        *,
        odd: bool = False,
        layer: Optional[str] = None,
) -> Tuple[int, int]:
    """Parse a length-2 pair of positive integers.

    :param value: The argument as given.
    :type value: Any
    :param name: Argument name, for the message.
    :type name: str
    :param odd: Require odd entries (a centred kernel).
    :type odd: bool
    :param layer: Class name, for the message.
    :type layer: Optional[str]
    :return: The pair as a tuple of builtin ints.
    :rtype: Tuple[int, int]
    :raises ValueError: If the value is not a length-2 pair of positive
        integers, or of positive odd integers when ``odd`` is set.
    """
    prefix = _prefix(layer)
    if not _has_length(value, 2):
        raise ValueError(f"{prefix}{name} must be length 2, got {value!r}")

    requirement = "positive odd integers" if odd else "positive integers"
    parsed = []
    for entry in value:
        if not _is_integral(entry) or int(entry) < 1 or (odd and int(entry) % 2 == 0):
            raise ValueError(
                f"{prefix}{name} entries must be {requirement}, got {value!r}"
            )
        parsed.append(int(entry))
    return parsed[0], parsed[1]


def as_sigma_pair(
        value: Any,
        name: str,
        *,
        default: Optional[Tuple[float, float]] = None,
        layer: Optional[str] = None,
) -> Tuple[float, float]:
    """Parse a sigma argument into a pair of finite positive floats.

    ``default`` opts a caller into the legacy rule that ``None`` or a
    non-positive SCALAR means a one-pixel standard deviation. A pair is never
    exempt, and neither is a non-finite value: a ``NaN`` sigma produced an
    all-``NaN`` output rather than an error.

    :param value: The argument as given.
    :type value: Any
    :param name: Argument name, for the message.
    :type name: str
    :param default: Pair returned for ``None`` or a non-positive scalar, or
        ``None`` to reject those values.
    :type default: Optional[Tuple[float, float]]
    :param layer: Class name, for the message.
    :type layer: Optional[str]
    :return: The sigma pair as a tuple of floats.
    :rtype: Tuple[float, float]
    :raises ValueError: If the value is not a finite positive number or a
        length-2 pair of them, and no ``default`` covers it.
    """
    prefix = _prefix(layer)
    requirement = "a finite positive number or a length-2 pair of them"

    def reject() -> None:
        raise ValueError(
            f"{prefix}Invalid sigma value: {value!r}; {name} must be {requirement}"
        )

    if value is None:
        if default is not None:
            return default
        reject()

    if _is_real(value):
        scalar = float(value)
        if not math.isfinite(scalar):
            reject()
        if scalar <= 0.0:
            if default is not None:
                return default
            reject()
        return scalar, scalar

    if _has_length(value, 2):
        entries = []
        for entry in value:
            if not _is_real(entry) or not math.isfinite(float(entry)) or float(entry) <= 0.0:
                reject()
            entries.append(float(entry))
        return entries[0], entries[1]

    reject()


def as_padding(value: Any, *, layer: Optional[str] = None) -> str:
    """Parse a padding argument into its lower-case form.

    :param value: The argument as given.
    :type value: Any
    :param layer: Class name, for the message.
    :type layer: Optional[str]
    :return: One of ``'valid'``, ``'same'``, ``'symmetric'``.
    :rtype: str
    :raises ValueError: If the value is not one of the three names.
    """
    if not isinstance(value, str) or value.lower() not in _PADDINGS:
        raise ValueError(
            f"{_prefix(layer)}padding must be 'valid', 'same' or 'symmetric', "
            f"got {value!r}"
        )
    return value.lower()


def as_positive_int(
        value: Any,
        name: str,
        *,
        minimum: int = 1,
        layer: Optional[str] = None,
) -> int:
    """Parse a positive integer argument.

    :param value: The argument as given.
    :type value: Any
    :param name: Argument name, for the message.
    :type name: str
    :param minimum: Smallest accepted value.
    :type minimum: int
    :param layer: Class name, for the message.
    :type layer: Optional[str]
    :return: The value as a builtin int.
    :rtype: int
    :raises ValueError: If the value is not an integer at least ``minimum``.
    """
    prefix = _prefix(layer)
    if not _is_integral(value):
        raise ValueError(
            f"{prefix}{name} must be an integer >= {minimum}, got {value!r}"
        )
    parsed = int(value)
    if parsed < minimum:
        raise ValueError(f"{prefix}{name} must be >= {minimum}, got {parsed}")
    return parsed


def as_data_format(value: Any, *, layer: Optional[str] = None) -> str:
    """Parse a ``data_format`` argument.

    :param value: The argument as given.
    :type value: Any
    :param layer: Class name, for the message.
    :type layer: Optional[str]
    :return: ``'channels_first'`` or ``'channels_last'``.
    :rtype: str
    :raises ValueError: If the value is neither name.
    """
    if value not in ("channels_first", "channels_last"):
        raise ValueError(
            f"{_prefix(layer)}data_format must be 'channels_first' or "
            f"'channels_last', got {value!r}"
        )
    return value


def as_bool(value: Any, name: str, *, layer: Optional[str] = None) -> bool:
    """Parse a boolean argument.

    :param value: The argument as given.
    :type value: Any
    :param name: Argument name, for the message.
    :type name: str
    :param layer: Class name, for the message.
    :type layer: Optional[str]
    :return: The value.
    :rtype: bool
    :raises ValueError: If the value is not a bool.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{_prefix(layer)}{name} must be a bool, got {value!r}")
    return value


def as_number(value: Any, name: str, *, layer: Optional[str] = None) -> float:
    """Parse a plain numeric argument, rejecting bools and non-finite values.

    :param value: The argument as given.
    :type value: Any
    :param name: Argument name, for the message.
    :type name: str
    :param layer: Class name, for the message.
    :type layer: Optional[str]
    :return: The value as a float.
    :rtype: float
    :raises ValueError: If the value is not a finite real number.
    """
    if not _is_real(value) or not math.isfinite(float(value)):
        raise ValueError(
            f"{_prefix(layer)}{name} must be a finite number, got {value!r}"
        )
    return value


def as_pair(value: Any, name: str, *, layer: Optional[str] = None) -> Tuple[Any, Any]:
    """Parse a length-2 pair whose entries are checked by the caller.

    :param value: The argument as given.
    :type value: Any
    :param name: Argument name, for the message.
    :type name: str
    :param layer: Class name, for the message.
    :type layer: Optional[str]
    :return: The pair as a tuple.
    :rtype: Tuple[Any, Any]
    :raises ValueError: If the value is not a length-2 pair.
    """
    if not _has_length(value, 2):
        raise ValueError(f"{_prefix(layer)}{name} must be length 2, got {value!r}")
    return value[0], value[1]


def warn_inert_argument(layer: str, name: str, effect: str) -> None:
    """Log once that ``name`` is inert for ``layer``.

    One warning per argument name per process, through
    :func:`dl_techniques.utils.logger.warn_once`, so a layer rebuilt by
    ``from_config`` or ``clone_model`` does not re-warn on every construction
    while a genuinely different argument still does. Every docstring line for
    such an argument starts with ``Inert:``.

    :param layer: Class name.
    :type layer: str
    :param name: The inert argument's name.
    :type name: str
    :param effect: What the argument fails to change, as a verb phrase.
    :type effect: str
    """
    warn_once(f"{layer}: Inert: {name} {effect}; a non-default value changes nothing.")


def is_default_initializer(value: Any, default: str) -> bool:
    """Return whether an initializer argument equals its default.

    Compared through the serialized form, so an instance of the default
    initializer does not count as a non-default value.

    :param value: The initializer argument as given.
    :type value: Any
    :param default: The default initializer's name.
    :type default: str
    :return: Whether the two resolve to the same initializer.
    :rtype: bool
    """
    import keras

    return (
        keras.initializers.serialize(keras.initializers.get(value))
        == keras.initializers.serialize(keras.initializers.get(default))
    )


# ---------------------------------------------------------------------

__all__: Sequence[str] = (
    "as_bool",
    "as_data_format",
    "as_int_pair",
    "as_number",
    "as_padding",
    "as_pair",
    "as_positive_int",
    "as_sigma_pair",
    "is_default_initializer",
    "warn_inert_argument",
)
