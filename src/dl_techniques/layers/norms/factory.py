"""Config-driven construction of the normalization layers in this package.

``create_normalization_layer(type_string, **kwargs)`` builds one registered
type. Two come from Keras (``layer_norm``, ``batch_norm``); the rest are classes
from this package. The registry is ``_REGISTRY``, and the same names are spelled
out in the ``NormalizationType`` ``Literal``. The counts are asserted in
``tests/test_layers/test_norms/test_factory.py``, not written here: they change
with the Keras version and a stale number in prose is worse than none.

Three things a caller has to know before using this module.

**1. The factory imposes its own epsilon.** Every type that takes an ``epsilon``
gets ``1e-6`` unless the caller passes one. For most bare-constructible types
that is not the class's own default. Rewriting
``keras.layers.BatchNormalization()`` as ``create_normalization_layer('batch_norm')``
divides epsilon by 1000. The full measured table and the reasoning are in
``create_normalization_layer``'s own ``.. warning::``. Pass
``epsilon="class_default"`` (or instantiate the class directly) to get the
class's own default.

**2. Not every type is shape-preserving, and not every type returns a single
tensor.** ``_REGISTRY`` records both per type, and ``get_normalization_info()``
exposes them as ``'shape_preserving'`` and ``'output_arity'``. On a ``(3, 5, 8)``
input at the default ``axis=-1``:
``decoupled_max_logit`` returns a 3-tuple of ``(3, 5)`` tensors,
``dml_plus_center`` a 2-tuple shaped ``(3, 5)`` and ``(3, 5, 1)``, and
``dml_plus_focal`` a single ``(3, 5)`` tensor. A config-driven caller that swaps
``layer_norm`` for one of these does not get a drop-in substitute.
``max_logit_norm`` IS shape-preserving; ``(3, 5, 8)`` stays ``(3, 5, 8)``.

**3. ``get_normalization_info()[t]['parameters']`` is documentation, not a
whitelist.** The validator derives its accepted set from the target class's real
constructor signature, in ``_accepted_params``. For every type the curated list
omits at least one kwarg the factory accepts, and the size of that gap depends on
the installed Keras version. Using the curated list as the whitelist is exactly
the bug ``_accepted_params`` exists to prevent.

Public surface:

* :func:`create_normalization_layer` -- the builder.
* :func:`create_normalization_from_config` -- the same builder from a ``dict``
  carrying a ``'type'`` key.
* :func:`validate_normalization_config` -- raises on a kwarg the target type does
  not accept. The builder calls it for every known type.
* :func:`get_normalization_info` -- per-type description, curated parameter list
  and use case, for documentation and UI purposes.

The registry key set and the ``NormalizationType`` aliases are public API. Adding,
renaming or removing one is a breaking change, and
``tests/test_layers/test_norms/test_factory.py`` plus
``tests/test_layers/test_norms/test_the_norm_factory_family_is_pinned.py`` assert
it.
"""

import keras
import dataclasses
import functools
import inspect
import math
from types import MappingProxyType
from typing import Optional, Dict, Any, Literal, Mapping, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger

from ._common import require_positive

from .rms_norm import RMSNorm
from .bias_free_batch_norm import BiasFreeBatchNorm
from .band_rms import BandRMSNorm
from .adaptive_band_rms import AdaptiveBandRMSNorm
from .band_logit_norm import BandLogitNorm
from .global_response_norm import GlobalResponseNormalization
from .local_response_norm import LocalResponseNormalization
from .logit_norm import LogitNorm
from .max_logit_norm import MaxLogitNorm, DecoupledMaxLogit, DMLPlus
from .dynamic_tanh import DynamicTanh
from .energy_layer_norm import EnergyLayerNorm
from .mean_centered_rms_norm import MeanCenteredRMSNorm
from .qwen3_next_rms_norm import Qwen3NextRMSNorm
from .mean_centered_band_rms_norm import MeanCenteredBandRMSNorm
from .mean_centered_adaptive_band_rms_norm import MeanCenteredAdaptiveBandRMSNorm

# ---------------------------------------------------------------------

NormalizationType = Literal[
    'layer_norm', 'batch_norm', 'bias_free_batch_norm', 'rms_norm', 'mean_centered_rms_norm',
    'qwen3_next_rms_norm',
    'mean_centered_band_rms_norm', 'mean_centered_adaptive_band_rms_norm',
    'band_rms', 'adaptive_band_rms',
    'band_logit_norm', 'global_response_norm', 'local_response_norm',
    'logit_norm', 'max_logit_norm',
    'decoupled_max_logit', 'dml_plus_focal', 'dml_plus_center', 'dynamic_tanh',
    'energy_layer_norm'
]

# ---------------------------------------------------------------------
# Validation whitelist — DERIVED from the real constructors, never hand-maintained.
# ---------------------------------------------------------------------

# `_REGISTRY` below is the single source of truth for the registered types. Its key
# set is the `NormalizationType` literal above. The class map derived from it is kept
# honest by `test_type_to_class_matches_what_the_builder_returns` in
# tests/test_layers/test_norms/test_factory.py, which builds every type and compares
# `type(layer)` against the map.
@dataclasses.dataclass(frozen=True)
class _NormSpec:
    """One registered normalization type.

    Everything structural about a type lives here: the class, how the factory's
    ``epsilon`` binds to it, the kwargs the factory forces, and the output
    contract. The derived sets below and ``_TYPE_TO_CLASS`` are computed from
    ``_REGISTRY``.

    :param cls: The class this key instantiates.
    :type cls: type
    :param epsilon_kwarg: The constructor keyword the factory's ``epsilon``
        binds to, ``None`` when the class has no stabilizer under that name.
    :type epsilon_kwarg: Optional[str]
    :param forced_kwargs: Keyword arguments the factory hard-assigns, which a
        caller may therefore not pass.
    :type forced_kwargs: Mapping[str, Any]
    :param shape_preserving: Whether the output keeps the input shape.
    :type shape_preserving: bool
    :param output_arity: How many tensors ``call()`` returns.
    :type output_arity: int
    """

    cls: type
    epsilon_kwarg: Optional[str] = "epsilon"
    forced_kwargs: Mapping[str, Any] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )
    shape_preserving: bool = True
    output_arity: int = 1


_REGISTRY: Dict[str, _NormSpec] = {
    'layer_norm': _NormSpec(keras.layers.LayerNormalization),
    'batch_norm': _NormSpec(keras.layers.BatchNormalization),
    'bias_free_batch_norm': _NormSpec(BiasFreeBatchNorm),
    'rms_norm': _NormSpec(RMSNorm),
    'mean_centered_rms_norm': _NormSpec(MeanCenteredRMSNorm),
    'qwen3_next_rms_norm': _NormSpec(Qwen3NextRMSNorm),
    'mean_centered_band_rms_norm': _NormSpec(MeanCenteredBandRMSNorm),
    'mean_centered_adaptive_band_rms_norm': _NormSpec(MeanCenteredAdaptiveBandRMSNorm),
    'band_rms': _NormSpec(BandRMSNorm),
    'adaptive_band_rms': _NormSpec(AdaptiveBandRMSNorm),
    'band_logit_norm': _NormSpec(BandLogitNorm),
    'global_response_norm': _NormSpec(GlobalResponseNormalization),
    # LRN names its stabilizer `k` after the paper, and DynamicTanh has none, so
    # there is nothing for the factory's epsilon to bind to.
    'local_response_norm': _NormSpec(LocalResponseNormalization, epsilon_kwarg=None),
    'logit_norm': _NormSpec(LogitNorm),
    'max_logit_norm': _NormSpec(MaxLogitNorm),
    'decoupled_max_logit': _NormSpec(
        DecoupledMaxLogit, shape_preserving=False, output_arity=3
    ),
    'dml_plus_focal': _NormSpec(
        DMLPlus,
        forced_kwargs=MappingProxyType({'component': 'focal'}),
        shape_preserving=False,
    ),
    'dml_plus_center': _NormSpec(
        DMLPlus,
        forced_kwargs=MappingProxyType({'component': 'center'}),
        shape_preserving=False,
        output_arity=2,
    ),
    'dynamic_tanh': _NormSpec(DynamicTanh, epsilon_kwarg=None),
    'energy_layer_norm': _NormSpec(EnergyLayerNorm),
}

#: The class each type instantiates. Derived from ``_REGISTRY``.
_TYPE_TO_CLASS: Dict[str, type] = {key: spec.cls for key, spec in _REGISTRY.items()}

# The validator rejects the next two sets on purpose: such a kwarg builds and then
# does nothing, so a silent accept would hide a caller's mistake.
#: Parameters the factory OVERWRITES, so a caller's value would be clobbered.
_FACTORY_OWNED_PARAMS: Dict[str, frozenset] = {
    key: frozenset(spec.forced_kwargs)
    for key, spec in _REGISTRY.items()
    if spec.forced_kwargs
}

#: Parameters the factory DISCARDS. Passing one constructs fine and does nothing.
_FACTORY_DROPPED_PARAMS: Dict[str, frozenset] = {
    key: frozenset({'epsilon'})
    for key, spec in _REGISTRY.items()
    if spec.epsilon_kwarg is None
}

#: Types with no epsilon at all. An explicit value is logged as ignored.
_EPSILON_FREE_TYPES = frozenset(
    key for key, spec in _REGISTRY.items() if spec.epsilon_kwarg is None
)

_FACTORY_LEVEL_PARAMS = frozenset({'name', 'epsilon'})

#: The one string ``epsilon`` accepts: build the class with its own default
#: (owner item O3, ``plan-2026-12-11T133644-321957aa/D-010``).
_CLASS_DEFAULT = 'class_default'

# Base `keras.layers.Layer` kwargs. Every target class takes `**kwargs` and forwards them,
# so these genuinely build; the validator must not reject what the builder accepts.
_KERAS_BASE_PARAMS = frozenset({'name', 'dtype', 'trainable', 'activity_regularizer', 'autocast'})


@functools.lru_cache(maxsize=None)
def _accepted_params(normalization_type: str) -> frozenset:
    """Return every kwarg ``create_normalization_layer`` accepts for one type.

    The set is DERIVED from ``inspect.signature`` of the target class. It is not a
    hand-maintained list. That distinction is the whole reason this function exists.
    A hand-kept whitelist drifts the moment someone adds a constructor argument, and
    the validator then rejects a parameter the builder accepts. That happened on the
    band and GRN initializers, and on ``gamma_constraint`` for
    ``energy_layer_norm``. The second case is recorded by the
    ``plan_2026-07-14_e5955791/D-004`` anchor inside ``get_normalization_info``'s
    ``'energy_layer_norm'`` entry.

    The set is built in four steps: the target class's own named constructor
    parameters, plus ``_FACTORY_LEVEL_PARAMS``, plus ``_KERAS_BASE_PARAMS``, minus
    ``_FACTORY_OWNED_PARAMS`` and ``_FACTORY_DROPPED_PARAMS`` for that type.

    ``get_normalization_info()[t]['parameters']`` is a separate, curated
    DOCUMENTATION list of the parameters people commonly pass. It is no longer the
    validation whitelist, so it can be incomplete without breaking a caller, and it
    is incomplete for every type.

    :param normalization_type: A registered normalization type. Must be a key of
        ``_TYPE_TO_CLASS``.
    :type normalization_type: str
    :return: The set of accepted keyword-argument names.
    :rtype: frozenset
    :raises KeyError: If ``normalization_type`` is not a registered type. Callers
        check membership first; ``validate_normalization_config`` raises its own
        ``ValueError`` before reaching here.
    """
    cls = _TYPE_TO_CLASS[normalization_type]
    signature = inspect.signature(cls.__init__)
    named = {
        name for name, param in signature.parameters.items()
        if name != 'self'
        and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
    }
    named |= _FACTORY_LEVEL_PARAMS
    named |= _KERAS_BASE_PARAMS
    named -= _FACTORY_OWNED_PARAMS.get(normalization_type, frozenset())
    named -= _FACTORY_DROPPED_PARAMS.get(normalization_type, frozenset())
    return frozenset(named)


# ---------------------------------------------------------------------

def _wants_class_default(epsilon: Any) -> bool:
    """Tell whether an ``epsilon`` argument asks for the class's own default.

    Shared by :func:`create_normalization_layer` and
    :func:`validate_normalization_config`, so the two read the request the same
    way.

    :param epsilon: The caller's ``epsilon``: a number, ``None`` or a str.
    :type epsilon: Any
    :return: ``True`` for the string ``"class_default"``, ``False`` for any
        non-str value (numbers and ``None`` are checked elsewhere).
    :rtype: bool
    :raises TypeError: For any other str, before any layer is built.
    """
    if not isinstance(epsilon, str):
        return False
    if epsilon != _CLASS_DEFAULT:
        raise TypeError(
            f"epsilon must be a real number, None or {_CLASS_DEFAULT!r}, got {epsilon!r}"
        )
    return True


def _construct(
        normalization_type: str,
        name: Optional[str],
        epsilon: Optional[float],
        kwargs: Mapping[str, Any],
) -> keras.layers.Layer:
    """Instantiate one registered type. The single construction path.

    Both :func:`create_normalization_layer` and
    :func:`validate_normalization_config` go through here, so the validator can
    never green-light a configuration the builder would refuse.

    :param normalization_type: A key of ``_REGISTRY``.
    :type normalization_type: str
    :param name: Optional layer name.
    :type name: Optional[str]
    :param epsilon: The factory's stabilizer, already defaulted, or ``None`` to
        bind nothing so the class's own default applies (``"class_default"``).
    :type epsilon: Optional[float]
    :param kwargs: The caller's keyword arguments, unvalidated.
    :type kwargs: Mapping[str, Any]

    :return: The constructed layer.
    :rtype: keras.layers.Layer
    """
    spec = _REGISTRY[normalization_type]
    layer_kwargs = dict(kwargs)
    if name is not None:
        layer_kwargs['name'] = name
    if spec.epsilon_kwarg is not None and epsilon is not None:
        layer_kwargs.setdefault(spec.epsilon_kwarg, epsilon)
        # Checked here as well as in each package class: the two stock Keras
        # classes accept nan and inf. The checked float is what is forwarded, so
        # a NumPy epsilon still gives a JSON-native config in the Keras classes.
        layer_kwargs[spec.epsilon_kwarg] = require_positive(
            spec.epsilon_kwarg, layer_kwargs[spec.epsilon_kwarg])
    layer_kwargs.update(spec.forced_kwargs)
    return spec.cls(**layer_kwargs)


def create_normalization_layer(
        normalization_type: NormalizationType,
        name: Optional[str] = None,
        epsilon: Optional[Union[float, str]] = None,
        **kwargs: Any
) -> keras.layers.Layer:
    """Build one registered normalization layer.

    One entry point for Keras' ``LayerNormalization`` and ``BatchNormalization``
    and for this package's classes. Unknown kwargs raise: for every registered
    type the builder calls
    :func:`validate_normalization_config` first, and that rejects any keyword the
    target class does not declare.

    **Dispatch path:**

    .. code-block:: text

        create_normalization_layer(normalization_type, name,
                                   epsilon, **kwargs)
                                    │
                                    ▼
        ┌─────────────────────────────────────────────────────────┐
        │ a registered type, BEFORE dispatch:                     │
        │     validate_normalization_config(type, **kwargs)       │
        │ an unregistered type skips it                           │
        └───────────────────────────┬─────────────────────────────┘
                                    │
                                    ▼
        ┌─────────────────────────────────────────────────────────┐
        │ epsilon None -> 1e-6; "class_default" -> bind nothing   │
        │ (any other str raises TypeError); a finite value given  │
        │ for a type with no stabilizer logs a warning and is not │
        │ passed, and a nan or inf there raises                   │
        │ an unregistered type raises, naming every supported one │
        └───────────────────────────┬─────────────────────────────┘
                                    │
                                    ▼
        ┌─────────────────────────────────────────────────────────┐
        │ _construct: spec = _REGISTRY[type]                      │
        │   name set only when given                              │
        │   spec.epsilon_kwarg ('epsilon' or None), unless        │
        │   "class_default":                                      │
        │     setdefault(epsilon_kwarg, epsilon), then            │
        │     require_positive on the bound value                 │
        │   spec.forced_kwargs applied (dml_plus_* component)     │
        │   return spec.cls(**layer_kwargs)                       │
        └─────────────────────────────────────────────────────────┘

    .. warning::

       **THIS IS NOT A DROP-IN REPLACEMENT FOR CONSTRUCTING THE LAYER DIRECTLY.**
       The factory imposes its own ``epsilon=1e-6`` on every type that accepts one
       (via ``setdefault``), which for **most bare-constructible registry types**
       is NOT the value that class would have chosen for itself. Factory default
       vs class own default; the guard named below pins every row except
       ``local_response_norm``'s:

       ============================================  =========  =========  =========
       ``normalization_type``                        factory    class own  ratio
       ============================================  =========  =========  =========
       ``batch_norm``, ``layer_norm``                ``1e-6``   ``1e-3``   **1000x**
       ``energy_layer_norm``                         ``1e-6``   ``1e-5``   10x
       ``band_rms``, ``adaptive_band_rms``,          ``1e-6``   ``1e-7``   0.1x
       ``band_logit_norm``, ``logit_norm``,
       ``max_logit_norm``, ``decoupled_max_logit``,
       ``mean_centered_band_rms_norm``,
       ``mean_centered_adaptive_band_rms_norm``
       ``rms_norm``, ``mean_centered_rms_norm``,     ``1e-6``   ``1e-6``   1x
       ``qwen3_next_rms_norm``,
       ``bias_free_batch_norm``,
       ``global_response_norm``
       ``dynamic_tanh``, ``local_response_norm``     (not       n/a        n/a
                                                     passed)
       ``dml_plus_focal``, ``dml_plus_center``       ``1e-6``   n/a        not bare
       ============================================  =========  =========  =========

       So **rewriting ``keras.layers.BatchNormalization()`` as
       ``create_normalization_layer('batch_norm')`` divides epsilon by 1000**,
       silently, and changes inference on every affected layer. This is not
       hypothetical. It was proposed for the ``mobilenet`` and ``cbam`` layers and
       rejected on this measurement
       (``plan-2026-08-22T035419-a11304c8/D-202``). The guard is
       ``tests/test_layers/test_norms/test_the_norm_factory_family_is_pinned.py::
       TestTheFactoryEpsilonIsNotTheLayerDefault``.

       ``epsilon=None`` (omitted) still means the factory default 1e-6, never
       the class default; that silent default is unchanged and the guard above
       still pins it. If you want a layer's own default, pass
       ``epsilon="class_default"`` (or instantiate the class directly): the
       factory then binds nothing, the class's own default applies, and the
       built layer's config stores that float, never the string. The two types
       with no stabilizer treat it as omitted. ``"class_default"`` is the one
       faithful factory spelling of ``keras.layers.BatchNormalization()``.

       ``plan-2026-08-22T035419-a11304c8/D-202`` rejected a class-default
       request on three grounds; owner item O3
       (``plan-2026-12-11T133644-321957aa/D-010``) answers them. (a) The
       divergence D-202 surfaced is the silent one, an omitted epsilon becoming
       1e-6, and that is unchanged; ``"class_default"`` is written at the call
       site, so it cannot happen by accident, and at a site whose type is a
       variable the reader sees the intent though not the number. (b) "18
       setdefault branches" is obsolete: ``_REGISTRY`` holds each type's
       ``epsilon_kwarg``, so the opt-out is one branch. (c) "Instantiate the
       class directly" is not available where the type is a variable, which is
       most call sites outside this package; there the class default was
       reachable only by copying the table above.

    :param normalization_type: Which registered type to build. The names are the
        ``NormalizationType`` literal, the key set of ``_REGISTRY``. Use
        'bias_free_batch_norm' for the variance-only,
        fixed-statistic layer that stays degree-1 homogeneous (``f(a*x) = a*f(x)``)
        at inference, with no ``moving_mean`` and no ``beta``. Bias-free and
        Miyasawa denoisers need that.
    :type normalization_type: NormalizationType
    :param name: Layer name. When ``None`` the layer takes Keras' default naming.
    :type name: Optional[str]
    :param epsilon: Constant for numerical stability. ``None`` (the default) means
        the factory default 1e-6. It binds to the class's own ``epsilon`` keyword
        with ``setdefault``. The string ``"class_default"`` binds nothing, so the
        class's own default applies (a no-op for the two types with no
        stabilizer); any other str raises ``TypeError``.
        This 1e-6 is the FACTORY's choice and differs from most classes' own
        defaults. Read the warning above before relying on it. A NumPy scalar
        (``np.float64(1e-5)``) behaves exactly like a Python float. A 0-d
        array or tensor (``np.array(1e-5)``, ``tf.constant(1e-5)``) is not: every
        type that takes an epsilon raises ``TypeError`` ("must be a real number"),
        while ``dynamic_tanh`` and ``local_response_norm`` log it as ignored and
        drop it like any finite value. Pass ``float(epsilon)``.
    :type epsilon: Optional[Union[float, str]]
    :param kwargs: Keyword arguments forwarded to the target class. Common ones are
        ``axis``, ``center``, ``scale``, ``use_scale``, ``momentum`` (batch_norm and
        bias_free_batch_norm), ``max_band_width``, ``temperature``,
        ``cosine_weight`` and ``alpha_init_value``. Any keyword the
        target class does not declare raises.
    :return: The configured layer. **Not every type is shape-preserving or returns
        a single tensor**; ``get_normalization_info()`` says which. On a
        ``(3, 5, 8)`` input at the default ``axis=-1``: ``decoupled_max_logit``
        returns a **3-tuple** ``(combined score, MaxCosine, MaxNorm)`` of ``(3, 5)``
        tensors;
        ``dml_plus_center`` returns a **2-tuple** ``(MaxNorm score, norm factor)``
        shaped ``(3, 5)`` and ``(3, 5, 1)``; ``dml_plus_focal`` returns a
        **single** ``(3, 5)`` tensor. These reduce the normalized axis away.
        ``max_logit_norm`` does NOT: it reduces with ``keepdims=True`` and then
        divides, so ``(3, 5, 8)`` stays ``(3, 5, 8)``. ``norms/README.md`` carries
        the same table.
    :rtype: keras.layers.Layer
    :raises ValueError: If ``normalization_type`` is not registered. The message
        names every supported type. Measured: ``'definitely_not_a_type'`` gives
        ``Unknown normalization type: 'definitely_not_a_type'. Supported types:
        layer_norm, batch_norm, ...``.
    :raises ValueError: If a kwarg is not accepted for this type. Measured:
        ``create_normalization_layer('layer_norm', bogus=1)`` gives ``Invalid
        parameters for layer_norm: {'bogus'}. Valid parameters: [...]``, listing the
        accepted set. Raised by :func:`validate_normalization_config`.
    :raises ValueError: If a type-specific value is out of range, for example
        ``max_band_width`` outside ``(0, 1)`` or a non-positive ``temperature``.
        Raised by :func:`validate_normalization_config`.
    :raises ValueError: If ``epsilon`` is nan or inf, for every type, including
        the two that drop a finite one.
    :raises TypeError: If the target class rejects a kwarg's type.
    :raises TypeError: If ``epsilon`` is a str other than ``"class_default"``.

    Example:

    .. code-block:: python

        from dl_techniques.layers.norms import create_normalization_layer

        norm = create_normalization_layer('rms_norm', epsilon=1e-8, use_scale=True)
        keras_ln = create_normalization_layer('layer_norm', epsilon=1e-3)
        keras_bn = create_normalization_layer('batch_norm', epsilon='class_default')
    """
    class_default = _wants_class_default(epsilon)
    # DECISION plan-2026-08-18T140459-7991552f/D-017
    # The builder must call the validator. `validate_normalization_config` sat in this
    # module for two plans with no caller, so the only thing between a caller and a
    # wrong layer was whatever the target class did with the key. Keras 3 catches most
    # bad keys itself with "Unrecognized keyword arguments". What it does NOT catch is
    # the keys the target class accepts and this factory then throws away, enumerated
    # by `_FACTORY_OWNED_PARAMS` and `_FACTORY_DROPPED_PARAMS`.
    # WITHOUT the two lines below, `create_normalization_layer('dml_plus_focal',
    # component='center')` built a layer whose `component` was 'focal'. WITH them it
    # raises `ValueError: Invalid parameters for dml_plus_focal: {'component'}`, and
    # that is what HEAD does. The raise is the fix working, not a stale comment.
    # DO NOT replace `_accepted_params` with a hand-written whitelist. It derives from
    # the target class's real `inspect.signature`, and a hand-kept list drifted.
    # DO NOT move this call after dispatch; it must run before `_construct` for every
    # registered type. Unknown types skip validation and reach the unknown-type raise
    # below, whose error names the supported types. The validator's own unknown-type
    # message does not, and tests pin the richer one. The pre-flight that cleared this
    # change, a static sweep and a runtime recorder over the call sites, is
    # plan-2026-08-18T140459-7991552f/D-016.
    if normalization_type in _TYPE_TO_CLASS:
        validate_normalization_config(normalization_type, **kwargs)

    # `epsilon=None` means "not given". A type with no epsilon says so when one was
    # given; every other type falls back to the factory default, 1e-6. A nan or inf
    # is never a valid request, so it raises here as the direct validator call does.
    if epsilon is not None and not class_default and normalization_type in _EPSILON_FREE_TYPES:
        if not math.isfinite(epsilon):
            raise ValueError(f"epsilon must be finite, got {epsilon!r}")
        logger.warning(
            f"create_normalization_layer: '{normalization_type}' has no epsilon; "
            f"epsilon={epsilon} is ignored."
        )
    # DECISION plan-2026-12-11T133644-321957aa/D-010
    # "class_default" binds no epsilon, so the class's own default applies. DO NOT
    # make an omitted epsilon (None) mean the class default as well: that would
    # silently re-tune every call site that leaves epsilon out (the 1000x trap of
    # plan-2026-08-22T035419-a11304c8/D-202, pinned by
    # TestTheFactoryEpsilonIsNotTheLayerDefault). The opt-out is explicit only.
    if class_default:
        epsilon = None
    elif epsilon is None:
        epsilon = 1e-6

    if normalization_type not in _REGISTRY:
        raise ValueError(
            f"Unknown normalization type: '{normalization_type}'. "
            f"Supported types: {', '.join(_REGISTRY)}"
        )

    return _construct(normalization_type, name, epsilon, kwargs)


# ---------------------------------------------------------------------


def get_normalization_info() -> Dict[str, Dict[str, Any]]:
    """Describe every registered normalization type.

    Each entry carries a ``'description'``, a ``'parameters'`` list and a
    ``'use_case'`` string. Intended for documentation, help text and configuration
    UIs.

    .. warning::
       The ``'parameters'`` list is **documentation**, a curated set of the
       parameters callers commonly pass. It is **NOT** the validation whitelist and
       is **NOT** exhaustive. For every type it omits at least one kwarg the
       factory accepts. ``layer_norm`` and ``batch_norm`` omit the most, because
       both accept every Keras ``LayerNormalization`` / ``BatchNormalization``
       kwarg. Nothing in any list is rejected.

       For the accepted set, call :func:`validate_normalization_config`, whose
       whitelist is DERIVED from the target class's real constructor signature. See
       ``_accepted_params``. A hand-maintained whitelist drifted and made the
       validator reject parameters the builder accepts. Deriving it makes that bug
       unrepresentable.

    :return: A dict keyed by normalization type name. Each value is a dict with
        ``'description'``, ``'parameters'`` and ``'use_case'`` keys.
    :rtype: Dict[str, Dict[str, Any]]
    """
    info = {
        'layer_norm': {
            'description': 'Standard Keras LayerNormalization with learnable scale and bias',
            'parameters': ['axis', 'epsilon', 'center', 'scale'],
            'use_case': 'General purpose normalization for transformers and deep networks'
        },
        'batch_norm': {
            'description': 'Standard Keras BatchNormalization with moving statistics',
            'parameters': ['axis', 'epsilon', 'center', 'scale', 'momentum'],
            'use_case': 'Convolutional networks and batch-based training'
        },
        'bias_free_batch_norm': {
            'description': 'Variance-only, fixed-statistic normalization (no moving_mean, no beta); degree-1 homogeneous at inference',
            'parameters': ['axis', 'epsilon', 'momentum', 'use_scale'],
            'use_case': 'Bias-free / homogeneous architectures (e.g. Miyasawa denoisers) requiring f(a*x)=a*f(x) at inference'
        },
        'rms_norm': {
            'description': 'Root Mean Square normalization without centering',
            'parameters': ['axis', 'epsilon', 'use_scale', 'scale_initializer'],
            'use_case': 'Transformers, especially for faster training and inference'
        },
        'mean_centered_rms_norm': {
            'description': 'Mean-centered RMS normalization combining RMSNorm efficiency with LayerNorm stability',
            'parameters': ['axis', 'epsilon', 'use_scale', 'scale_initializer'],
            'use_case': 'Large language models and transformers requiring enhanced training stability'
        },
        'qwen3_next_rms_norm': {
            'description': (
                'Qwen3-Next / Gemma RMS normalization: no centering, gain (1 + scale) '
                'with scale initialized to zeros'
            ),
            'parameters': ['axis', 'epsilon', 'use_scale', 'scale_initializer'],
            'use_case': (
                'Qwen3-Next decoder, final and attention q/k norms; '
                'loading Qwen3-Next or Gemma norm weights as stored'
            )
        },
        'mean_centered_band_rms_norm': {
            'description': 'Combines mean-centering, RMS, and band constraints for maximum stability',
            'parameters': ['max_band_width', 'axis', 'epsilon', 'band_initializer', 'band_regularizer'],
            'use_case': 'Advanced transformer and LLM architectures for ultimate stability and flexibility'
        },
        'mean_centered_adaptive_band_rms_norm': {
            'description': 'Mean-centered RMS with adaptive log-transformed RMS-based scaling',
            'parameters': ['max_band_width', 'axis', 'epsilon', 'band_initializer', 'band_regularizer'],
            'use_case': (
                'Advanced training stability combining mean-centering with input-adaptive scaling'
            )
        },
        'band_rms': {
            'description': 'RMS normalization with bounded magnitude constraints',
            'parameters': ['max_band_width', 'axis', 'epsilon', 'band_initializer', 'band_regularizer'],
            'use_case': 'Training stability in deep networks with gradient control'
        },
        'adaptive_band_rms': {
            'description': 'Adaptive RMS with log-transformed RMS-based scaling',
            'parameters': ['max_band_width', 'axis', 'epsilon', 'band_initializer', 'band_regularizer'],
            'use_case': 'Advanced training stability with adaptive scaling'
        },
        'band_logit_norm': {
            'description': 'Band-constrained logit normalization for classification',
            'parameters': ['max_band_width', 'axis', 'epsilon'],
            'use_case': 'Classification tasks with logit magnitude control'
        },
        'global_response_norm': {
            'description': 'Global Response Normalization from ConvNeXt V2',
            'parameters': ['epsilon', 'gamma_initializer', 'beta_initializer',
                           'gamma_regularizer', 'beta_regularizer', 'activity_regularizer'],
            'use_case': 'ConvNeXt-style architectures and vision_heads models'
        },
        'local_response_norm': {
            'description': 'Local Response Normalization (LRN) from AlexNet 2012: divides each channel by the squared energy of a centred neighbourhood of channels',
            'parameters': ['depth_radius', 'alpha', 'beta', 'k', 'data_format'],
            'use_case': 'AlexNet-faithful CNNs; historical research baselines. NOT a substitute for global_response_norm, which is a different algorithm'
        },
        'logit_norm': {
            'description': 'Temperature-scaled normalization for classification',
            'parameters': ['temperature', 'axis', 'epsilon'],
            'use_case': 'Classification with calibrated confidence estimates'
        },
        'max_logit_norm': {
            'description': 'MaxLogit normalization for out-of-distribution detection',
            'parameters': ['axis', 'epsilon'],
            'use_case': 'OOD detection and uncertainty estimation'
        },
        'decoupled_max_logit': {
            'description': 'Decoupled MaxLogit (DML): a fixed cosine weight plus the logit norm',
            'parameters': ['cosine_weight', 'axis', 'epsilon'],
            'use_case': 'Advanced OOD detection with decoupled learning'
        },
        'dml_plus_focal': {
            'description': 'DML+ focal model for separate model training',
            'parameters': ['axis', 'epsilon'],
            'use_case': 'DML+ framework focal model component'
        },
        'dml_plus_center': {
            'description': 'DML+ center model for separate model training',
            'parameters': ['axis', 'epsilon'],
            'use_case': 'DML+ framework center model component'
        },
        'dynamic_tanh': {
            'description': 'Dynamic Tanh normalization for normalization-free transformers',
            'parameters': ['axis', 'alpha_init_value', 'weight_initializer',
                           'bias_initializer', 'weight_regularizer', 'bias_regularizer',
                           'weight_constraint', 'bias_constraint'],
            'use_case': 'Normalization-free transformer architectures'
        },
        'energy_layer_norm': {
            'description': 'Energy Transformer layer norm (arXiv:2302.07253 eq. 1-2): SCALAR gamma + VECTOR delta; g = dL/dx of a Lagrangian with a PSD Hessian',
            # DECISION plan_2026-07-14_e5955791/D-004 (SUPERSEDED in mechanism, kept for
            # history): 'gamma_constraint' looks redundant here. Keep it. It is a real
            # EnergyLayerNorm ctor kwarg that pins gamma > 0, which is what keeps the
            # Lagrangian's Hessian PSD (see plan_2026-07-13_57c9833e/D-010, in
            # energy_layer_norm.py). It
            # was added to the class and not to this list, so the validator REJECTED a
            # parameter the builder accepted. Adding the string here patched the symptom,
            # not the mechanism. The validator now derives its whitelist from the real
            # ctor signature via `_accepted_params`, so this list is documentation only
            # and cannot break a caller by being incomplete. It is incomplete for
            # every type, and the validator accepts every omitted kwarg anyway.
            'parameters': ['epsilon', 'gamma_initializer', 'delta_initializer',
                           'gamma_constraint'],
            'use_case': 'Energy Transformer blocks, where the norm must be the derivative of a Lagrangian for the energy-descent guarantee to hold'
        }
    }

    # The shape and arity contract is structural, so it comes from the registry
    # rather than from this curated documentation dict.
    for key, entry in info.items():
        spec = _REGISTRY[key]
        entry['shape_preserving'] = spec.shape_preserving
        entry['output_arity'] = spec.output_arity
    return info


# ---------------------------------------------------------------------

def validate_normalization_config(
        normalization_type: NormalizationType,
        **kwargs: Any
) -> bool:
    """Check that a set of kwargs is valid for one normalization type.

    Two stages. First, every provided key must be in ``_accepted_params`` for that
    type. Second, the layer is constructed through the builder's own path,
    ``_construct``, so every value check the target class makes applies (for
    example ``max_band_width`` in ``(0, 1)``), plus a positive, finite check on
    the stabilizer of every type that has one.

    :func:`create_normalization_layer` calls this for every registered type before
    it builds. Calling it directly is useful for validating a config file before a
    model is assembled.

    The unknown-type message here is the poorer of the two in this module. Measured:
    this function gives ``Unknown normalization type: definitely_not_a_type``, while
    the builder's ``else`` arm gives the same prefix followed by the full supported
    list. The builder therefore skips this function for unknown types on purpose,
    and tests pin the richer message.

    :param normalization_type: The type whose kwargs are being validated. Must be a
        registered type.
    :type normalization_type: NormalizationType
    :param kwargs: The keyword arguments to check.
    :return: ``True``. The function reports failure by raising, never by returning
        ``False``.
    :rtype: bool
    :raises ValueError: If ``normalization_type`` is not registered.
    :raises ValueError: If any key is outside the accepted set for the type. The
        message lists both the offending keys and the sorted accepted set.
    :raises ValueError: If a type-specific value check fails.
    :raises TypeError: If ``epsilon`` is a str other than ``"class_default"``,
        which is accepted for every type, as the builder accepts it.
    """
    if normalization_type not in _TYPE_TO_CLASS:
        raise ValueError(f"Unknown normalization type: {normalization_type}")

    # "class_default" is the same request as leaving epsilon out, for the key
    # check too (the two types with no epsilon accept it), and binds nothing below.
    call_kwargs = dict(kwargs)
    class_default = _wants_class_default(call_kwargs.get('epsilon'))
    if class_default:
        del call_kwargs['epsilon']

    # DERIVED from the target class's real signature — NOT from
    # `get_normalization_info()['parameters']`, which is a curated documentation list and
    # drifts. Using a hand-maintained list as the whitelist made this function reject
    # parameters `create_normalization_layer` accepts (see `_accepted_params`).
    # The invariant, pinned by `TestValidatorAgreesWithBuilder`:
    #     anything the BUILDER accepts, the VALIDATOR must accept.
    valid_params = _accepted_params(normalization_type)
    provided_params = set(call_kwargs)

    # Check for invalid parameters
    invalid_params = provided_params - valid_params
    if invalid_params:
        raise ValueError(
            f"Invalid parameters for {normalization_type}: {invalid_params}. "
            f"Valid parameters: {sorted(valid_params)}"
        )

    # One source of truth. The value checks this function used to mirror by hand
    # disagreed with the classes (epsilon, GRN's epsilon, LRN's alpha and
    # depth_radius, a non-int axis). Constructing through the builder's own path
    # cannot drift. `epsilon` is a NAMED parameter of the builder, so it never
    # reaches this function through the builder. A DIRECT call passes it as a
    # kwarg, and forwarding it to the class would reject a configuration the
    # builder accepts (`dynamic_tanh` and `local_response_norm` have no epsilon).
    # Bind it the way the builder does.
    explicit_epsilon = call_kwargs.pop('epsilon', None)
    if class_default:
        bound_epsilon = None
    elif explicit_epsilon is None:
        bound_epsilon = 1e-6
    else:
        bound_epsilon = explicit_epsilon
    # DECISION plan-2026-12-11T080448-328a5896/D-002
    # The throwaway layer gets a fixed private name unless the caller gave one. An
    # unnamed construction takes a Keras auto-name uid, so every unnamed factory layer
    # came out as `rms_norm_1` instead of `rms_norm`, and later names and weight paths
    # shifted. DO NOT pass `None` here, and DO NOT "fix" this by building only once in
    # the builder: plan-2026-08-18T140459-7991552f/D-017 above requires the builder
    # to call this function. Pinned by
    # tests/test_layers/test_norms/test_the_factory_keeps_keras_default_names.py.
    _construct(
        normalization_type,
        None if 'name' in call_kwargs else '_normalization_config_probe',
        bound_epsilon,
        call_kwargs,
    )

    return True


# ---------------------------------------------------------------------


def create_normalization_from_config(config: Dict[str, Any]) -> keras.layers.Layer:
    """Build a normalization layer from a configuration dictionary.

    Pops ``'type'`` from a copy of ``config`` and forwards everything else to
    :func:`create_normalization_layer` as keyword arguments. The caller's dict is
    not mutated. Use this when the configuration arrives from a file or a
    hyperparameter sweep rather than as literal arguments.

    :param config: Must contain a ``'type'`` key naming a registered normalization
        type. Any other key is forwarded, including ``'name'`` and ``'epsilon'``.
    :type config: Dict[str, Any]
    :return: The configured layer, exactly as :func:`create_normalization_layer`
        would return it. The same three types return reduced or tuple outputs.
    :rtype: keras.layers.Layer
    :raises KeyError: If ``'type'`` is missing. Measured message:
        ``Configuration dictionary must contain 'type' key``.
    :raises ValueError: If the type is not registered, or a forwarded key or value
        is rejected. Raised downstream by :func:`create_normalization_layer`.

    Example:

    .. code-block:: python

        from dl_techniques.layers.norms import create_normalization_from_config

        norm = create_normalization_from_config(
            {'type': 'band_rms', 'max_band_width': 0.2, 'epsilon': 1e-7}
        )
    """
    # B13: `create_normalization_from_config(None)` used to raise
    # "argument of type 'NoneType' is not iterable" from the `in` test.
    if not isinstance(config, Mapping):
        raise TypeError(
            f"config must be a mapping containing a 'type' key, got "
            f"{type(config).__name__}: {config!r}"
        )
    if 'type' not in config:
        raise KeyError("Configuration dictionary must contain 'type' key")

    config_copy = dict(config)
    normalization_type = config_copy.pop('type')

    return create_normalization_layer(normalization_type, **config_copy)

# ---------------------------------------------------------------------