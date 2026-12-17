"""Argument checks shared across packages.

Five helpers: :func:`positive_int`, the single rule for a count argument,
:func:`positive_float`, its sibling for a scale argument such as a softmax
temperature, :func:`non_negative_float`, the same rule for a weight that may
be exactly 0, :func:`float_in_range`, the same rule for a scale that must sit
inside an interval, and :func:`one_of`, the rule for a string argument that names
one of a fixed set. ``positive_int`` replaced three private copies with three
different refusal sets (``layers/adapters/factory.py``, ``layers/moe/config.py``
and ``layers/heads/validation.py``; plan-2026-10-14T062616-81938e81 D-061,
D-088). ``positive_float`` replaced three missing checks in
``layers/sequence_pooling`` (D-203). ``non_negative_float`` replaced the private
``_check_real`` of ``losses/confidence_penalty_loss.py``. ``float_in_range`` and
``one_of`` replaced the hand-written range and vocabulary checks of the
``layers/mixtures`` layers, which each validated their own way and disagreed with
their own factory; all five layers of that package validate through this module.

All five share ONE contract, so a caller never has to remember which helper is
strict about what:

* ``bool`` and ``np.bool_`` are refused (``isinstance(True, int)`` is True).
* Any ``numbers.Integral`` / ``numbers.Real`` is accepted and returned coerced to
  a builtin ``int`` / ``float``, so ``get_config`` stays JSON-safe.
* NaN and infinity are refused.
* The message names the owner (when given), the argument, the rule and the value.
"""

import math
import numbers
from typing import Any, Iterable, Optional, Sequence

import numpy as np

#: The largest value an int32 tensor dimension can hold. A count becomes a
#: tensor dimension, a one-hot depth or a layer width, all of which
#: TensorFlow represents in int32.
MAX_TENSOR_DIM = 2 ** 31 - 1


def positive_int(value: Any, name: str, owner: Optional[str] = None) -> int:
    """
    Check that a count argument is a positive integer, and return it as one.

    Interface contract (callers, from ``grep -rn "positive_int(" src``: every head
    domain of ``layers/heads`` (``nlp``, ``vision``, ``vlm``) through
    ``layers/heads/validation.py``, ``layers/adapters/factory.py``,
    ``layers/moe/config.py``, ``AttentionPooling``, ``WeightedPooling``,
    ``SequencePooling`` and the sequence-pooling factory in
    ``layers/sequence_pooling``, and the constructors of ``DaSiamRPN``,
    ``DeepSortAppearanceNet``, ``DeepSortResidualBlock``, ``CosineClassifier``,
    ``DepthAnything``, ``RBFProtoNet``, ``CliffordRBFProtoNet``, ``SiamFC``,
    ``SqueezeNetV1``, ``SqueezeNoduleNetV2``, ``VQVAERotationTrick`` and SAM1's
    ``PromptEncoder``):

    * An ``int`` or a numpy integer (a count read from an array shape, a
      ``.npy`` or ``np.argmax``) in ``[1, MAX_TENSOR_DIM]`` is returned as a
      plain Python ``int``. Assign the return value back: a stored
      ``np.int64`` reaches ``get_config`` and ``json.dumps`` raises at save
      time, after training.
    * Anything else raises ``ValueError`` naming ``owner`` (when given) and
      ``name``: ``bool`` and ``np.bool_`` (``True`` would build a size-1
      layer; YAML's unquoted ``true`` loads as one), a float (``16.0``
      included), a string, ``None``, ``0``, negatives, and values above the
      int32 ceiling.

    # DECISION plan-2026-08-26T155709-fb07cf4e/D-008
    Three properties are load-bearing and each looks removable. (1) The bool
    branch names ``np.bool_`` explicitly; do not delete it because the
    integral test below happens to reject it today (measured on numpy 2.0.2:
    ``np.bool_`` is not an ``np.integer``), since that is numpy's hierarchy,
    not this module's. (2) The integral test admits numpy integers
    (``np.int64(4)`` is not an ``int``); a narrow ``int`` check rejected every
    count read from an array. (3) The value is returned coerced with
    ``int(...)``: accepting a numpy integer and storing it verbatim only moves
    the failure to ``model.save()``. Moved here verbatim in substance from
    ``layers/moe/config.py`` by D-088.

    :param value: The caller's value.
    :type value: Any
    :param name: Argument name, for the error message.
    :type name: str
    :param owner: Class or function name, for the error message.
    :type owner: Optional[str]
    :return: ``value`` as a Python ``int``.
    :rtype: int
    :raises ValueError: If ``value`` is not a positive integer within the
        int32 tensor-dimension ceiling.
    """
    who = f"{owner}: " if owner else ""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{who}{name} must be a positive integer, got bool ({value!r}). "
            f"YAML's unquoted `true`/`false` load as bools; quote the value "
            f"or write a number."
        )
    if not isinstance(value, numbers.Integral):
        raise ValueError(
            f"{who}{name} must be a positive integer, got "
            f"{type(value).__name__} ({value!r})"
        )
    value = int(value)
    if value < 1:
        raise ValueError(f"{who}{name} must be a positive integer, got {value}")
    if value > MAX_TENSOR_DIM:
        raise ValueError(
            f"{who}{name} must be <= {MAX_TENSOR_DIM} (the int32 "
            f"tensor-dimension ceiling), got {value}"
        )
    return value


def positive_float(value: Any, name: str, owner: Optional[str] = None) -> float:
    """
    Check that a scale argument is a positive finite number, and return it as one.

    Interface contract (callers: ``AttentionPooling``, ``WeightedPooling`` and
    ``SequencePooling`` in ``layers/sequence_pooling``, for ``temperature``):

    * An ``int``, ``float`` or numpy real number that is finite and ``> 0`` is
      returned as a plain Python ``float`` (so ``get_config`` stays JSON-safe).
    * Anything else raises ``ValueError`` naming ``owner`` (when given) and
      ``name``, in the message family of :func:`positive_int`: ``bool`` and
      ``np.bool_``, a string, ``None``, NaN, an infinity, ``0`` and negatives.
      A temperature of 0 divides the logits by zero (all NaN), and a negative
      one silently inverts the weighting.

    :param value: The caller's value.
    :type value: Any
    :param name: Argument name, for the error message.
    :type name: str
    :param owner: Class or function name, for the error message.
    :type owner: Optional[str]
    :return: ``value`` as a Python ``float``.
    :rtype: float
    :raises ValueError: If ``value`` is not a positive finite number.
    """
    return non_negative_float(value, name, owner, strict=True)


def non_negative_float(
        value: Any, name: str, owner: Optional[str] = None, *, strict: bool = False
) -> float:
    """
    Check that a weight argument is a non-negative finite number, and return it as one.

    The sibling of :func:`positive_float` for an argument where ``0`` is a
    meaningful setting (``entropy_weight=0`` switches a term off,
    ``label_smoothing=0`` is no smoothing).

    Interface contract (callers: ``ConfidencePenaltyLoss`` in
    ``losses/confidence_penalty_loss`` for ``label_smoothing``, ``entropy_weight``
    and ``epsilon``; its range checks stay at the caller):

    * An ``int``, ``float`` or numpy real number that is finite and ``>= 0`` is
      returned as a plain Python ``float``, so ``get_config`` stays JSON-safe (a
      stored ``np.float32`` makes ``json.dumps`` raise at save time).
    * Anything else raises ``ValueError`` naming ``owner`` (when given) and
      ``name``, in the message family of :func:`positive_float`: ``bool`` and
      ``np.bool_`` (``True`` would pass as ``1.0``), a string, ``None``, a list,
      NaN, an infinity and negatives.
    * ``strict=True`` refuses ``0`` as well and says "positive" instead of
      "non-negative" in every message. It is the whole of :func:`positive_float`,
      which calls this function with it, so the rule lives in one body; call
      :func:`positive_float` rather than passing ``strict`` at a call site.

    :param value: The caller's value.
    :type value: Any
    :param name: Argument name, for the error message.
    :type name: str
    :param owner: Class or function name, for the error message.
    :type owner: Optional[str]
    :param strict: Refuse ``0`` too (the :func:`positive_float` rule). Defaults to
        ``False``.
    :type strict: bool
    :return: ``value`` as a Python ``float``.
    :rtype: float
    :raises ValueError: If ``value`` is not a non-negative (``strict``: positive)
        finite number.
    """
    who = f"{owner}: " if owner else ""
    word = "positive" if strict else "non-negative"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{who}{name} must be a {word} number, got bool ({value!r}).")
    if not isinstance(value, numbers.Real):
        raise ValueError(
            f"{who}{name} must be a {word} number, got "
            f"{type(value).__name__} ({value!r})"
        )
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or (strict and value == 0.0):
        raise ValueError(f"{who}{name} must be a {word} finite number, got {value}")
    return value


_CLOSED_INTERVALS = {
    "both": "[{low}, {high}]",
    "left": "[{low}, {high})",
    "right": "({low}, {high}]",
    "neither": "({low}, {high})",
}


def float_in_range(
        value: Any,
        name: str,
        owner: Optional[str] = None,
        *,
        low: float,
        high: float,
        closed: str = "both",
) -> float:
    """
    Check that a scale argument is a finite number inside an interval, and return it as one.

    The interval rule that :func:`positive_float` and :func:`non_negative_float` do
    not cover: a momentum in ``[0, 1)``, a learning rate in ``(0, 1]``, a damping
    factor in ``(0, 2)``. The message spells the interval with the same bracket
    notation the caller declared, so ``closed="left"`` reads ``[0, 1)``.

    Interface contract (callers: the ``layers/mixtures`` layers, for
    ``momentum``, ``centroid_lr``, ``step_size`` and ``alpha0``):

    * An ``int``, ``float`` or numpy real number that is finite and inside the
      interval is returned as a plain Python ``float``.
    * Anything else raises ``ValueError`` naming ``owner`` (when given) and
      ``name``: ``bool`` and ``np.bool_``, a string, ``None``, a list, NaN, an
      infinity and anything outside the interval.
    * ``closed`` must be one of ``"both"``, ``"left"``, ``"right"``, ``"neither"``.

    :param value: The caller's value.
    :type value: Any
    :param name: Argument name, for the error message.
    :type name: str
    :param owner: Class or function name, for the error message.
    :type owner: Optional[str]
    :param low: Lower bound.
    :type low: float
    :param high: Upper bound.
    :type high: float
    :param closed: Which ends are inclusive.
    :type closed: str
    :return: ``value`` as a Python ``float``.
    :rtype: float
    :raises ValueError: If ``value`` is not a finite number inside the interval, or
        ``closed`` is not a known spelling.
    """
    if closed not in _CLOSED_INTERVALS:
        raise ValueError(
            f"closed must be one of {sorted(_CLOSED_INTERVALS)}, got {closed!r}"
        )
    who = f"{owner}: " if owner else ""
    interval = _CLOSED_INTERVALS[closed].format(low=f"{low:g}", high=f"{high:g}")
    rule = f"{who}{name} must be a number in {interval}"

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{rule}, got bool ({value!r}).")
    if not isinstance(value, numbers.Real):
        raise ValueError(
            f"{rule}, got {type(value).__name__} ({value!r})"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{rule}, got {value!r}")

    low_ok = number >= low if closed in ("both", "left") else number > low
    high_ok = number <= high if closed in ("both", "right") else number < high
    if not (low_ok and high_ok):
        raise ValueError(f"{rule}, got {value!r}")
    return number


def one_of(
        value: Any,
        name: str,
        owner: Optional[str] = None,
        *,
        legal: Iterable[Any],
) -> Any:
    """
    Check that a string argument names one of a fixed set, and return it unchanged.

    The vocabulary rule: ``output_mode``, ``covariance_type``, ``kernel``. The legal
    set is printed SORTED so the message is stable across runs and across the order
    in which a caller happened to declare the set.

    Interface contract (callers: the ``layers/mixtures`` layers):

    * A value in ``legal`` is returned unchanged (it is a string, never coerced).
    * Anything else raises ``ValueError`` naming ``owner`` (when given), ``name``,
      the sorted legal set and the offending value. A non-string (``5``,
      ``None``, a list) is refused by the same message; it is not a separate error.

    :param value: The caller's value.
    :type value: Any
    :param name: Argument name, for the error message.
    :type name: str
    :param owner: Class or function name, for the error message.
    :type owner: Optional[str]
    :param legal: The legal values.
    :type legal: Iterable[Any]
    :return: ``value`` unchanged.
    :rtype: Any
    :raises ValueError: If ``value`` is not in ``legal``.
    """
    legal_values: Sequence[Any] = sorted(legal)
    if value in legal_values:
        return value
    who = f"{owner}: " if owner else ""
    raise ValueError(
        f"{who}{name} must be one of {legal_values}, got {value!r}"
    )
