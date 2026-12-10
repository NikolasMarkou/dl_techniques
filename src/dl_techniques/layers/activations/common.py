"""
Shared helpers for this package: activation-argument handling, and the
axis-vs-rank arithmetic that several layers need in more than one method.

Three helpers for handling a layer's ``activation`` argument.

A layer that takes an ``activation`` argument has to cope with four input
forms: a string name, ``None``, a plain callable, and a serialized dict
(which is what a saved config yields). These three functions cover the round
trip:

- :func:`activation_spec` canonicalises the constructor argument into the
  value the layer stores.
- :func:`resolve_activation` turns that stored value into a callable that
  ``call()`` can apply.
- :func:`serialize_activation` turns it back into something JSON can hold,
  for ``get_config``.

Use all three or none. Storing the raw constructor argument instead of
``activation_spec``'s output means a layer rebuilt from a config holds a
different kind of value than one built from scratch, and
:func:`serialize_activation` can no longer round-trip it.

There is ONE resolver. :func:`resolve_activation` reads the package's single
name-to-callable table, :data:`~dl_techniques.layers.activations.gelu_tanh.EXTENDED_ACTIVATIONS`
(the exact ``"gelu"`` and ``"leaky_relu"`` and the three tanh-GELU spellings), and is what
``dl_techniques.layers.activations`` exports. It rejects ``keras.layers.Layer`` instances
unless the caller passes ``allow_layer=True``: the eight modules that always accepted a
Layer (``HierarchicalMLPStem``, ``MobileOneBlock``, ``ReparamLargeKernelConv``,
``GeGLUFFN``, the FastViT components and model, ``TopoLM``, ``BERT``) pass it, everyone
else keeps the stricter default.

Two further helpers, :func:`axis_is_in_range` and :func:`normalize_axis`,
carry the ``axis``/rank arithmetic that ``build``, ``call`` and
``compute_output_shape`` each have to redo. They are pure functions of their
two arguments -- they read no layer state -- so a
``compute_output_shape`` on an UNBUILT layer can call them, and a method can
resolve an axis against the rank of the shape it was HANDED rather than
against a rank cached at build time.

The foundation helpers every layer in the package shares:
:func:`dtype_name`, :func:`widened_dtype` (the one dtype rule, delegating to
``utils.dtype_policy.accumulation_dtype``) and :func:`floating_dtype_name` (what a
non-floating input is promoted to), :func:`validate_axis_arg` and
:func:`check_axis` (the type check and the range check of an ``axis``),
:func:`require_bool`, the two error classes :class:`ActivationArgumentError`
and :class:`ActivationArgumentTypeError`, and
:class:`ElementwiseActivationMixin` (mask propagation for element-wise layers).

Two helpers serve the two layers that train a ``slope`` weight, ``ThreshMax``
and ``DifferentiableStep``, and nothing else (a test pins exactly two call sites
each): :func:`constant_initializer_value` and :func:`warn_if_unbounded_reward`.
"""

import math

import keras
import numpy as np
from typing import (
    Any,
    Callable,
    Optional,
    Sequence,
    Union,
)

from dl_techniques.layers.activations.exact_activations import exact_name
from dl_techniques.layers.activations.gelu_tanh import EXTENDED_ACTIVATIONS
from dl_techniques.utils.activation_serialization import (
    deserialize_activation as _deserialize_activation,
    serialize_activation as _serialize_activation,
)
# `utils/dtype_policy.py` imports only math, keras, numpy and typing, so this
# import cannot cycle back into `layers/` (checked in a fresh process, both
# import orders, by `test_common.py::TestNoImportCycle`).
from dl_techniques.utils.dtype_policy import accumulation_dtype
from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------------

def activation_spec(activation: Any) -> Any:
    """
    Canonicalise an activation spec for storage on the layer.

    ``None`` and strings pass through untouched. A dict goes through
    ``keras.activations.deserialize`` and comes back as a callable. Anything
    else is returned unchanged.

    Store the result on the layer, not the raw constructor argument.

    :param activation: String name, ``None``, serialized dict, or callable.
    :type activation: Any
    :return: Canonical activation spec: ``None``, a string, or a callable.
    :rtype: Any
    """
    # DECISION plan-2026-09-15T034909-a7edc8da/D-002
    # Thin wrapper, not a deletion -- see decisions.md D-002. This module's
    # own historical behavior differs from `activation_serialization.py`'s
    # in the dict branch (`keras.activations.deserialize`, not
    # `keras.saving.deserialize_keras_object`), which is why this one line
    # stays inline rather than delegating: the unified helper's dict path
    # additionally dispatches Layer construction, a form this function's
    # contract has never accepted (`resolve_activation` below rejects a
    # resolved Layer, so a config-carried Layer must never reach that far).
    # DECISION plan-2026-09-15T034909-a7edc8da/D-003
    # MEASURED, not assumed: a full delegation to `deserialize_activation`
    # would raise `TypeError` for an unregistered custom activation dict that
    # `keras.activations.deserialize` (used here) resolves successfully. See
    # decisions.md D-003.
    if isinstance(activation, dict):
        return keras.activations.deserialize(activation)
    return activation


def _not_an_activation(identifier: Any) -> "ActivationArgumentError":
    """The error for a value that resolves to no callable (Keras's own wording)."""
    return ActivationArgumentError(
        f"Could not interpret activation function identifier: {identifier!r}"
    )


def resolve_activation(
        identifier: Any,
        *,
        allow_layer: bool = False,
) -> Callable[[Any], Any]:
    """
    Resolve an activation spec to a callable.

    Checks are applied in the order shown below, and the first match wins.
    ``None`` maps to ``keras.activations.linear``, which is the identity.
    The strings ``"gelu"`` and ``"leaky_relu"`` map to the repo's exact forms
    (``exact_activations.EXACT_ACTIVATIONS``: bit-identical to stock at
    float32, exact at float64) and ``"gelu_tanh"``, ``"gelu_approximate"`` and
    ``"gelu_pytorch_tanh"`` to ``gelu_tanh``, all four through the one table
    :data:`~dl_techniques.layers.activations.gelu_tanh.EXTENDED_ACTIVATIONS`;
    every other string goes through ``keras.activations.get``. Serialized dicts go through
    ``keras.activations.deserialize``. Anything left over must be callable;
    a non-callable value raises ``ValueError``, matching
    ``keras.activations.get``'s contract.

    A ``keras.layers.Layer`` is rejected unless ``allow_layer=True``. A layer
    can own weights, and those weights would be created during ``call()``
    rather than ``build()``, which breaks ``.keras`` weight loading. Use
    ``'leaky_relu'`` or ``keras.activations.silu`` instead. The eight modules
    that accepted a Layer before this function was unified pass
    ``allow_layer=True`` and so keep their old contract; a Layer reaching the
    resolver of a sub-layer they build (an ``MLPBlock`` inside ``FastVitConvMlp``)
    is still rejected there.

    **Architecture Overview:**

    .. code-block:: text

                 activation
                      │
                      ▼
        ┌───────────────────────────┐
        │ is a keras Layer?         │──── yes ──► ValueError, unless
        └─────────────┬─────────────┘            allow_layer=True
                      │ no
                      ▼
        ┌───────────────────────────┐
        │ is None?                  │──── yes ──► activations.linear
        └─────────────┬─────────────┘
                      │ no
                      ▼
        ┌───────────────────────────┐
        │ is a str?                 │──── yes ──► EXTENDED_ACTIVATIONS,
        └─────────────┬─────────────┘            else activations.get
                      │ no
                      ▼
        ┌───────────────────────────┐
        │ is a dict?                │──── yes ──► deserialize
        └─────────────┬─────────────┘
                      │ no
                      ▼
        ┌───────────────────────────┐
        │ is callable?              │──── no ───► ValueError
        └─────────────┬─────────────┘
                      │ yes
                      ▼
             returned unchanged

    The last branch checks ``callable()`` before returning. A non-callable
    value (an int, float, bool, list, ...) raises ``ValueError`` immediately,
    here, rather than deferring to a confusing ``TypeError`` at the call
    site inside ``call()``.

    Interface contract. Input: a string name, ``None``, a serialized dict or a
    callable (a Layer only with ``allow_layer=True``); ``allow_layer`` is
    keyword-only. Returns a callable ``f(tensor) -> tensor``; a string or
    ``None`` never returns a string. Fails with ``ValueError`` and never falls
    back to a different function: the message is Keras's ``Could not interpret
    activation function identifier`` for an unknown or non-callable value, and
    names ``keras Layer instance`` for a rejected Layer.

    :param identifier: String name, ``None``, serialized dict, or callable.
    :type identifier: Any
    :param allow_layer: Accept a ``keras.layers.Layer`` instance (returned
        unchanged) instead of raising. Default ``False``.
    :type allow_layer: bool
    :return: A callable applying the activation.
    :rtype: Callable[[Any], Any]
    :raises ValueError: If ``identifier`` is a ``keras.layers.Layer`` and
        ``allow_layer`` is false, or if it is a non-callable value that is not
        ``None``, a string, or a dict, or a string that names no activation.
    """
    # DECISION plan-2026-09-15T034909-a7edc8da/D-002
    # Partial delegation, not a full one -- see decisions.md D-002. The
    # str/dict resolution stays inline: the unified helper's `str` arm is a
    # passthrough (it returns the STRING unchanged, because its ~60 existing
    # callers store the string itself), whereas this function's contract is
    # to return a CALLABLE -- delegating the str branch would silently hand
    # back a non-callable string. Its `dict` arm goes through
    # `keras.saving.deserialize_keras_object`, which raises for an
    # unregistered custom activation function that `keras.activations.deserialize`
    # (used here) resolves successfully -- MEASURED, not assumed: delegating
    # that branch too would regress a currently-working round-trip. Only the
    # final Layer-rejection raise is unified, by handing the fully-resolved
    # value to `_deserialize_activation`, which is a no-op resolution step
    # for anything that already isn't a dict and applies the one shared raise
    # message if what's left is a `keras.layers.Layer`.
    # DECISION plan-2026-09-15T034909-a7edc8da/D-003
    # MEASURED, not assumed: delegating the str branch would return the bare
    # STRING unchanged instead of a callable, breaking this function's
    # documented "returns a callable" contract. See decisions.md D-003.
    if identifier is None:
        resolved = keras.activations.linear
    elif isinstance(identifier, str):
        # DECISION plan-2026-10-14T062616-81938e81/D-277
        # Do NOT send "gelu" / "leaky_relu" to keras.activations.get: the
        # TensorFlow kernels behind both build their constant in float32, so a
        # float64 layer was off by 5.0e-9 (gelu) or 2.2e-8 relative (slope).
        # The repo forms are bit-identical to stock at float32. See D-277.
        # NOTE 2026-12-10 (plan-2026-12-09T143156-1f87a838/D-040): the slope error is the
        # float32 rounding of the slope, so it depends on the slope and the figure above is
        # one slope's: slope 0.01 gives 2.2e-8 relative and slope 0.2 gives 1.5e-8 relative
        # (the default of `keras.activations.leaky_relu` and `exact_leaky_relu`), both
        # measured on the stock float64 op (scratch_step16_2/leaky_measure_out.txt).
        if identifier in EXTENDED_ACTIVATIONS:
            resolved = EXTENDED_ACTIVATIONS[identifier]
        else:
            resolved = keras.activations.get(identifier)
    elif isinstance(identifier, dict):
        resolved = keras.activations.deserialize(identifier)
        # A dict that deserializes to a non-callable (a stored Layer config read back as
        # its class-name string, say) must fail HERE, as `keras.activations.get` did for
        # the 8 callers that used to go through it: measured by the step-14 canary, a
        # `ReparamLargeKernelConv` config holding a Layer-valued activation moved its
        # failure from `from_config` to a later, less readable one without this check.
        if not callable(resolved):
            raise _not_an_activation(identifier)
    else:
        # DECISION plan-2026-09-15T034909-a7edc8da/D-014
        # Restore the callable() validation `keras.activations.get` provided
        # pre-migration -- see decisions.md D-014. Without this check, a
        # non-callable garbage value (an int, float, bool, list) fell through
        # to `_deserialize_activation(resolved, allow_layer=False)` below,
        # which only rejects a resolved `keras.layers.Layer` and otherwise
        # returns its input UNCHANGED -- so `resolve_activation(7)` returned
        # `7` instead of raising, deferring the failure to a confusing
        # `TypeError: 'int' object is not callable` inside the layer's
        # `call()` instead of an immediate `ValueError` at construction time.
        # This check must run BEFORE the `_deserialize_activation` call so a
        # `keras.layers.Layer` (which IS callable) still reaches that
        # function's own, more specific Layer-rejection message rather than
        # this generic one.
        if not callable(identifier):
            raise _not_an_activation(identifier)
        resolved = identifier
    return _deserialize_activation(resolved, allow_layer=allow_layer)


def serialize_activation(activation: Any) -> Any:
    """
    Serialize an activation spec for ``get_config``.

    ``None`` and strings pass through unchanged. The two exact forms that
    :func:`resolve_activation` returns for ``"gelu"`` and ``"leaky_relu"``
    serialize back to those names, so the pair is a round trip and a layer
    that stores the resolved callable keeps writing the string. Anything else
    goes through ``keras.saving.serialize_keras_object``, so a config holding
    a raw function object is still JSON-serialisable.

    Pass the value :func:`activation_spec` produced, not the raw constructor
    argument.

    :param activation: Canonical activation spec.
    :type activation: Any
    :return: JSON-serialisable representation.
    :rtype: Any
    """
    # DECISION plan-2026-09-15T034909-a7edc8da/D-002
    # Thin wrapper -- see decisions.md D-002. Behaviorally identical to the
    # old inline body: `activation_serialization.serialize_activation`
    # already passes `None`/`str` through unchanged and routes everything
    # else through `keras.saving.serialize_keras_object` for a plain
    # callable, and through the same function for a `Layer` (this module's
    # `resolve_activation` never lets a `Layer` reach storage, so that arm is
    # unreachable here, not a behavior change).
    # DECISION plan-2026-09-15T034909-a7edc8da/D-003
    # This is the one function of the three verified safe for FULL delegation
    # -- see decisions.md D-003.
    # DECISION plan-2026-10-14T062616-81938e81/D-277
    # The inverse of the str branch of resolve_activation: an exact form goes
    # back to its stock name, so about 40 layers that serialize their resolved
    # callable keep a string config. Do NOT drop this: they would write a
    # function dict instead of "gelu". See D-277.
    name = exact_name(activation)
    if name is not None:
        return name
    return _serialize_activation(activation)

# ---------------------------------------------------------------------------

def axis_is_in_range(axis: int, rank: int) -> bool:
    """
    Report whether ``axis`` addresses a real dimension of a rank-``rank`` tensor.

    The legal range is ``[-rank, rank - 1]``: ``rank`` distinct dimensions,
    each reachable by one non-negative and one negative index.

    This is the single predicate behind every axis range check in the package
    that has to run in more than one method. Both call sites in a layer must
    use THIS function rather than re-typing the comparison, so that the two
    cannot drift apart; that drift is the defect the helper exists to prevent.

    Pure function of its arguments. It reads no layer state, so it is safe to
    call from ``compute_output_shape`` on an unbuilt layer.

    Failure mode: none. It raises nothing and never returns anything but a
    ``bool``. Callers own the error message, because the two current callers
    raise deliberately different texts and both texts are asserted by tests.

    :param axis: The configured axis, negative or non-negative.
    :type axis: int
    :param rank: Number of dimensions of the tensor or shape in hand. Must be
        the rank of the shape the CALLER was given, not one cached earlier.
    :type rank: int
    :return: ``True`` if ``-rank <= axis < rank``, else ``False``.
    :rtype: bool
    """
    return -rank <= axis < rank


def normalize_axis(axis: int, rank: int) -> int:
    """
    Convert a possibly-negative ``axis`` to its non-negative equivalent.

    ``-1`` becomes ``rank - 1``, ``-rank`` becomes ``0``, and a non-negative
    axis passes through unchanged.

    Pure function of its arguments, for the same reason as
    :func:`axis_is_in_range`: resolving against the rank actually in hand is
    what makes it correct to call from a method that may see a different rank
    than ``build`` did.

    Failure mode: none, and **no range check**. Out of range in gives out of
    range out (``normalize_axis(5, 3) == 5``). Gate it with
    :func:`axis_is_in_range` first if the value is not already trusted.

    :param axis: The configured axis, negative or non-negative.
    :type axis: int
    :param rank: Number of dimensions of the tensor or shape in hand.
    :type rank: int
    :return: ``axis + rank`` when ``axis < 0``, otherwise ``axis``.
    :rtype: int
    """
    return rank + axis if axis < 0 else axis

# ---------------------------------------------------------------------------


def dtype_name(dtype: Any) -> str:
    """
    Return the bare name of a dtype, whichever backend produced it.

    Reads ``.name`` when the object has one (``tf.DType``, ``numpy.dtype``),
    else ``str(dtype)``, then drops a backend prefix: ``str(torch.float16)`` is
    ``"torch.float16"``, which matches none of the dtype names this package
    compares against, so an inline ``getattr(d, "name", None) or str(d)`` never
    widened a torch tensor. Use this instead of that idiom, and instead of
    ``keras.backend.standardize_dtype`` (banned in ``src/``).

    Contract: takes a dtype (not a tensor), a dtype name or a ``DTypePolicy``;
    returns a ``str``; raises nothing. A ``DTypePolicy`` comes back as its own
    name (``"mixed_float16"``), which :func:`widened_dtype` also accepts.
    Unrelated to ``layers/attention/common.py::dtype_name``, which takes a
    tensor and cannot be imported here without an import cycle.

    :param dtype: ``tensor.dtype``, a dtype name or any backend dtype object.
    :type dtype: Any
    :return: The dtype name without a backend prefix, e.g. ``"float16"``.
    :rtype: str
    """
    name = getattr(dtype, "name", None) or str(dtype)
    return name.rsplit(".", 1)[-1]


def widened_dtype(dtype: Any) -> str:
    """
    Return the dtype a reduction or an exponential should run in.

    ``float16`` and ``bfloat16`` widen to ``"float32"``; every other floating
    dtype is returned unchanged, so a ``float64`` input stays ``float64``. The
    result only widens, never narrows. The rule is the repo's one widening
    policy, ``utils.dtype_policy.accumulation_dtype``; a non-floating dtype
    name (``"int32"``, ``"bool"``) is passed through unchanged, which is this
    function's contract and is not what ``accumulation_dtype`` does (it raises).
    Read it off the tensor's own dtype, not off ``self.compute_dtype``.

    Accepts anything :func:`dtype_name` accepts: a string, a NumPy dtype, a
    ``tf.DType`` or a torch dtype.

    :param dtype: ``tensor.dtype``, or a dtype name.
    :type dtype: Any
    :return: ``"float32"`` for ``float16`` / ``bfloat16``, else the dtype name.
    :rtype: str
    """
    name = dtype_name(dtype)
    try:
        return accumulation_dtype(name)
    except ValueError:
        return name


_FLOATING_DTYPE_NAMES = frozenset({"float16", "bfloat16", "float32", "float64"})


def floating_dtype_name(dtype: Any, default: str) -> str:
    """
    Return ``dtype``'s name when it is a floating dtype, else ``default``.

    Keras autocasts a floating input to a layer's compute dtype and leaves an
    integer or boolean one alone, so a layer that does arithmetic on its input
    has to decide what an integer means. This is that decision in one place:
    promote it to ``default`` (``keras.config.floatx()`` for a function,
    ``self.compute_dtype`` for a layer). Without it an integer input reached
    ``softplus`` (``InvalidArgumentError`` on TensorFlow) or a final cast that
    truncated every probability to ``0``.

    Contract: takes a dtype or a dtype name (anything :func:`dtype_name`
    accepts); returns a ``str`` and raises nothing. ``default`` is returned as
    given, never widened.

    :param dtype: ``tensor.dtype``, or a dtype name.
    :type dtype: Any
    :param default: Name to return when ``dtype`` is not ``float16``,
        ``bfloat16``, ``float32`` or ``float64``.
    :type default: str
    :return: The bare dtype name for a floating dtype, else ``default``.
    :rtype: str
    """
    # DECISION plan-2026-12-09T143156-1f87a838/D-031
    # A non-floating input is PROMOTED to `default`, never rejected and never left alone:
    # `default` is `keras.config.floatx()` for a function (no layer, so no policy to ask)
    # and `self.compute_dtype` for a layer (so an integer input follows `mixed_float16`
    # exactly as the float input does, which Keras autocasts and an integer one it does
    # not). Do NOT hard-code "float32" (it narrows a float64 policy), do NOT cast the
    # integer to the input's own dtype (a final cast back to an integer truncated every
    # probability to 0, measured), and do NOT write a second promotion rule in a layer:
    # call `as_floating`, which is this function plus the cast. See decisions.md D-031, D-040.
    name = dtype_name(dtype)
    return name if name in _FLOATING_DTYPE_NAMES else default


def as_floating(x: Any, default: str) -> Any:
    """
    Return ``x`` as a tensor of a floating dtype: unchanged when it already is one.

    The one place an integer or boolean input to a normalizer becomes a float:
    :func:`floating_dtype_name` decides the dtype, this applies it. A floating
    tensor is returned as the same object, so a float32 path pays nothing. An
    input that is no number at all (``complex``, a string, ``bytes``, an
    ``object`` array) is refused: a cast would drop the imaginary part, or fail
    far from the cause.

    A raw backend variable (a ``tf.Variable``) has no ``ndim``, which
    ``keras.ops.moveaxis`` reads, and neither ``keras.ops.convert_to_tensor`` nor
    a same-dtype ``keras.ops.cast`` converts it (both return the variable), so a
    variable is read into a tensor with ``keras.ops.copy``.

    Interface contract. Input: a tensor, a raw backend variable or an array with
    a ``dtype``, and the dtype name to promote to, ``keras.config.floatx()`` in a
    function and ``self.compute_dtype`` in a layer. Returns a tensor of a
    floating dtype. Raises ``ActivationArgumentTypeError`` (a ``TypeError`` and a
    ``ValueError``) for a dtype that is not ``bool``, an integer or a float; a
    value that cannot be cast fails in the backend.

    :param x: Tensor, variable or array of any numeric dtype.
    :type x: Any
    :param default: Floating dtype name used when ``x`` is not floating.
    :type default: str
    :return: ``x`` itself when it is a floating tensor, else a tensor.
    :rtype: Any
    :raises ActivationArgumentTypeError: If the dtype of ``x`` is ``complex``, a
        string, bytes, ``object`` or any other non-numeric dtype.
    """
    name = dtype_name(x.dtype)
    if name not in _FLOATING_DTYPE_NAMES:
        # `float8_*` and the narrow integers are numbers; `complex*`, `str*`,
        # `bytes*`, `object` and `q*` are not something a cast may truncate.
        if not (name == "bool" or name.startswith(("int", "uint", "float"))):
            raise ActivationArgumentTypeError(
                f"a normalizer takes a real number input (float, integer or bool), got "
                f"dtype {name!r}; a cast would drop or invent values"
            )
        return keras.ops.cast(x, default)
    if not hasattr(x, "ndim"):
        return keras.ops.copy(x)
    return x


def require_finite(
        name: str,
        value: Any,
        *,
        positive: bool = False,
        non_negative: bool = False,
) -> float:
    """
    Validate a scalar hyperparameter and return it as a ``float``.

    Rejects a ``bool`` (``isinstance(True, int)`` is true, and ``True`` would
    otherwise pass as ``1.0``), anything that is not a real number, and
    ``nan`` / ``inf``. A comparison such as ``value <= 0`` is ``False`` for
    ``nan`` and for ``inf``, so those two slip through every sign check unless
    they are rejected first, which is what this does.

    :param name: Parameter name, used in the error message.
    :type name: str
    :param value: The value to check.
    :type value: Any
    :param positive: Also require ``value > 0``.
    :type positive: bool
    :param non_negative: Also require ``value >= 0``.
    :type non_negative: bool
    :return: ``float(value)``.
    :rtype: float
    :raises ActivationArgumentTypeError: If ``value`` is not a real number (a
        ``bool``, a string, ``None``). It is a ``ValueError`` and a ``TypeError``.
    :raises ActivationArgumentError: If ``value`` is ``nan`` or ``inf``, or
        breaks the requested sign constraint. It is a ``ValueError``.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
    ):
        raise ActivationArgumentTypeError(
            f"{name} must be a real number, got "
            f"{type(value).__name__} ({value!r})"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ActivationArgumentError(f"{name} must be finite, got {value}")
    if positive and number <= 0.0:
        raise ActivationArgumentError(f"{name} must be positive, got {value}")
    if non_negative and number < 0.0:
        raise ActivationArgumentError(f"{name} must be non-negative, got {value}")
    return number

# ---------------------------------------------------------------------------


class ActivationArgumentError(ValueError):
    """
    A constructor or call argument of an activation layer is invalid.

    One base class for every argument-validation failure in this package, so a
    caller can catch it without knowing which layer raised. It is a
    ``ValueError`` and not a ``TypeError``: an out-of-range value, a wrong
    length, an unknown name. For a wrong *kind* of value use
    :class:`ActivationArgumentTypeError`.
    """


class ActivationArgumentTypeError(ActivationArgumentError, TypeError):
    """
    An argument has the wrong type (a ``bool`` axis, a ``float`` where an
    ``int`` is required).

    Inherits both ``ValueError`` (through :class:`ActivationArgumentError`) and
    ``TypeError``, so ``except ValueError`` and ``except TypeError`` both
    catch it. Layers that raised ``ValueError`` for a wrong type and layers
    that raised ``TypeError`` for it stay catchable by the same handlers.
    """


def validate_axis_arg(
        name: str,
        axis: Any,
        *,
        allow_none: bool = False,
) -> Optional[int]:
    """
    Validate an ``axis`` constructor argument and return it as a Python ``int``.

    Rejects ``bool`` (``isinstance(True, int)`` is true, and ``True`` would
    otherwise act as axis 1), floats, strings, sequences and, unless
    ``allow_none``, ``None``. Accepts any ``numpy`` integer (what
    ``np.argmax`` and a shape array yield) and converts it, so the stored
    attribute is always a Python ``int`` that ``get_config`` can serialize.

    This is the type check only. The range check needs a rank and belongs in
    ``call`` / ``compute_output_shape``: use :func:`check_axis` there.

    :param name: Argument name for the message (``"axis"``, ``"head_axis"``).
    :type name: str
    :param axis: The value to check.
    :type axis: Any
    :param allow_none: Whether ``None`` is a valid value, returned as ``None``.
    :type allow_none: bool
    :return: ``int(axis)``, or ``None`` when ``axis is None`` and ``allow_none``.
    :rtype: Optional[int]
    :raises ActivationArgumentTypeError: If ``axis`` is not an integer.
    """
    if axis is None and allow_none:
        return None
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        expected = "an integer or None" if allow_none else "an integer"
        raise ActivationArgumentTypeError(
            f"{name} must be {expected}, got {type(axis).__name__}"
        )
    return int(axis)


def check_axis(
        axis: int,
        shape_or_rank: Union[int, Sequence[Optional[int]]],
        *,
        name: str = "axis",
) -> int:
    """
    Check ``axis`` against a rank and return its non-negative equivalent.

    Wraps :func:`axis_is_in_range` and :func:`normalize_axis`, so every layer
    that calls it shares one predicate and one message. Pure function of its
    arguments; safe to call from ``compute_output_shape`` on an unbuilt layer.
    ``axis`` must already be an integer (:func:`validate_axis_arg`).

    :param axis: The configured axis, negative or non-negative.
    :type axis: int
    :param shape_or_rank: The rank of the tensor in hand, or its shape (the
        rank is its length and the shape is added to the message).
    :type shape_or_rank: Union[int, Sequence[Optional[int]]]
    :param name: Argument name for the message.
    :type name: str
    :return: ``axis`` normalized to ``[0, rank - 1]``.
    :rtype: int
    :raises ActivationArgumentError: If ``axis`` is outside ``[-rank, rank - 1]``.
    """
    if isinstance(shape_or_rank, (int, np.integer)):
        rank = int(shape_or_rank)
        shape_text = ""
    else:
        shape = tuple(shape_or_rank)
        rank = len(shape)
        shape_text = f" (shape {shape})"
    if not axis_is_in_range(axis, rank):
        raise ActivationArgumentError(
            f"{name}={axis} is out of range for an input of rank {rank}"
            f"{shape_text}; {name} must be in [{-rank}, {rank - 1}]"
        )
    return normalize_axis(axis, rank)


def require_bool(name: str, value: Any) -> bool:
    """
    Validate a boolean constructor flag and return it as a Python ``bool``.

    Accepts ``bool`` and ``numpy.bool_`` only; ``1``, ``0``, ``"True"`` and
    ``None`` are rejected, because a truthy non-bool stored on a layer
    serializes as something other than what the caller meant.

    :param name: Argument name for the message.
    :type name: str
    :param value: The value to check.
    :type value: Any
    :return: ``bool(value)``.
    :rtype: bool
    :raises ActivationArgumentTypeError: If ``value`` is not a bool.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise ActivationArgumentTypeError(
            f"{name} must be a bool, got {type(value).__name__} ({value!r})"
        )
    return bool(value)


def constant_initializer_value(initializer: Any) -> Optional[float]:
    """
    Return the one number an initializer writes into every element, or ``None``.

    Interface contract. Input: anything ``keras.initializers.get`` accepts (an
    instance, a string name, a serialized dict, ``None``). Returns a Python
    ``float`` for ``Zeros`` (0.0), ``Ones`` (1.0) and a ``Constant`` holding a
    scalar; ``None`` for every other initializer (random ones, a ``Constant``
    holding an array) and for ``None``. Never raises for a valid initializer;
    an unresolvable identifier raises what ``keras.initializers.get`` raises.

    Used to check a starting value against a constraint range before any weight
    exists (``ThreshMax`` and ``DifferentiableStep``). A random initializer has
    no single value, so it cannot be checked and is the caller's to trust.

    :param initializer: The initializer, or its name or serialized form.
    :type initializer: Any
    :return: The constant value, or ``None`` when it is not a scalar constant.
    :rtype: Optional[float]
    """
    resolved = keras.initializers.get(initializer)
    if isinstance(resolved, keras.initializers.Zeros):
        return 0.0
    if isinstance(resolved, keras.initializers.Ones):
        return 1.0
    if isinstance(resolved, keras.initializers.Constant) and np.ndim(resolved.value) == 0:
        return float(resolved.value)
    return None


def warn_if_unbounded_reward(
        layer_name: str,
        regularizer: Any,
        constraint: Any,
        *,
        weight: str = "slope",
) -> bool:
    """
    Log one warning when a negative penalty coefficient meets no finite ceiling.

    A regularizer with a negative ``l1`` or ``l2`` factor (``L2_custom(-1e-3)``)
    rewards a larger weight; only the constraint's ``max_value`` stops the weight
    from growing, and the reported loss falls with it. This logs through
    ``logger.warning``, never ``warnings.warn`` (pytest turns a ``UserWarning``
    into an error), and returns whether it did.

    Interface contract. Input: the two resolved objects the layer stores (a
    ``keras.regularizers.Regularizer`` or ``None``, a ``keras.constraints.Constraint``
    or ``None``). A constraint has a finite ceiling when it exposes a finite
    ``max_value`` (``ValueRangeConstraint``, ``MaxNorm``); ``None`` and every
    other constraint (``NonNeg``) have none. Returns ``True`` after logging,
    ``False`` when nothing is wrong. Never raises.

    :param layer_name: Class name for the message.
    :type layer_name: str
    :param regularizer: The weight's regularizer, or ``None``.
    :type regularizer: Any
    :param constraint: The weight's constraint, or ``None``.
    :type constraint: Any
    :param weight: Weight name for the message.
    :type weight: str
    :return: Whether a warning was logged.
    :rtype: bool
    """
    def is_negative(value: Any) -> bool:
        return isinstance(value, (int, float, np.integer, np.floating)) and value < 0

    rewards_growth = any(
        is_negative(getattr(regularizer, name, None)) for name in ("l1", "l2")
    )
    ceiling = getattr(constraint, "max_value", None)
    has_ceiling = (
        isinstance(ceiling, (int, float, np.integer, np.floating))
        and not isinstance(ceiling, (bool, np.bool_))
        and math.isfinite(ceiling)
    )
    if not rewards_growth or has_ceiling:
        return False
    # DECISION plan-2026-12-09T143156-1f87a838/D-033
    # A `logger.warning` record, NOT `warnings.warn`: pytest runs this repo with
    # `filterwarnings = error::UserWarning`, so a `UserWarning` raised at construction would
    # turn every test (and every user script run under that filter) that builds a layer with
    # the documented negative-L2 default into an exception, while the default itself is
    # deliberate (a negative L2 on the slope is a reward that the constraint ceiling bounds).
    # Do NOT switch it to `warnings.warn` "so it can be filtered", and do NOT raise: the
    # configuration is legal, it is only unbounded without a finite `max_value`. Returning
    # the bool is what lets a test assert the warning without capturing log records.
    # See decisions.md D-033.
    logger.warning(
        f"{layer_name}: the {weight} regularizer has a negative coefficient "
        f"({regularizer!r}), which rewards a larger {weight}, and the "
        f"{weight} constraint ({constraint!r}) has no finite ceiling, so "
        f"nothing stops the {weight} growing and the reported loss falls "
        f"with it. Give the constraint a finite max_value or use a "
        f"non-negative coefficient."
    )
    return True


class ElementwiseActivationMixin:
    """
    Mixin for shape-preserving, element-wise layers: carry the Keras mask and
    keep the shape.

    Put it BEFORE ``keras.layers.Layer`` in the bases. It defines
    ``compute_mask`` (returns the incoming mask unchanged), which makes Keras
    set ``supports_masking`` to ``True`` for the layer, so an implicit mask from
    ``Embedding(mask_zero=True)`` or ``Masking`` flows through with no warning;
    and ``compute_output_shape`` (identity), which works on an unbuilt layer.

    It defines no ``__repr__`` and no ``__init__``, and does not touch
    ``get_config``. Contract for a user: ``call`` must preserve the shape of its
    first argument and must not read the mask. A layer whose OUTPUT changes the
    shape or drops an axis must not use it. A layer that reads an axis to compute
    each element (``SquashLayer``'s norm over capsule vectors) may, because the
    output keeps every position; it overrides ``compute_output_shape`` to add its
    axis check, and a class's own method always wins over the mixin's.
    """

    def compute_mask(self, inputs: Any, mask: Any = None) -> Any:
        """Return ``mask`` unchanged (an element-wise map keeps every position)."""
        return mask

    def compute_output_shape(self, input_shape: Any) -> Any:
        """Return ``input_shape`` unchanged."""
        return input_shape

# ---------------------------------------------------------------------------
