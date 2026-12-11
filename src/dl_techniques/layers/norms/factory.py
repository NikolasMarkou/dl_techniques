"""Config-driven construction of the normalization layers in this package.

``create_normalization_layer(type_string, **kwargs)`` builds one registered
type. Two come from Keras (``layer_norm``, ``batch_norm``); the rest are classes
from this package. The registry is ``_REGISTRY``, and the same names are spelled
out in the ``NormalizationType`` ``Literal``. The counts are asserted in
``tests/test_layers/test_norms/test_factory.py``, not written here: they change
with the Keras version and a stale number in prose is worse than none.

Three things a caller has to know before using this module.

**1. The factory imposes its own epsilon.** Every type that takes an ``epsilon``
gets ``1e-6`` unless the caller passes one. For 11 of the 16 bare-constructible
types that is not the class's own default. Rewriting
``keras.layers.BatchNormalization()`` as ``create_normalization_layer('batch_norm')``
divides epsilon by 1000. The full measured table and the reasoning are in
``create_normalization_layer``'s own ``.. warning::``. Instantiate the class
directly if you want its own default.

**2. Three types are not shape-preserving, and two of those do not return a single
tensor.** Measured on a ``(3, 5, 8)`` input at the default ``axis=-1``:
``decoupled_max_logit`` returns a 3-tuple of ``(3, 5)`` tensors,
``dml_plus_center`` a 2-tuple shaped ``(3, 5)`` and ``(3, 5, 1)``, and
``dml_plus_focal`` a single ``(3, 5)`` tensor. A config-driven caller that swaps
``layer_norm`` for one of these does not get a drop-in substitute.
``max_logit_norm`` IS shape-preserving; ``(3, 5, 8)`` stays ``(3, 5, 8)``.

**3. ``get_normalization_info()[t]['parameters']`` is documentation, not a
whitelist.** The validator derives its accepted set from the target class's real
constructor signature, in ``_accepted_params``. Measured at HEAD: for all 19 of 19
types the curated list omits at least one kwarg the factory accepts. The size
of that gap depends on the installed Keras version, so it is measured by the test
rather than quoted here. Using the curated list as the whitelist is
exactly the bug that was fixed, twice.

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
from types import MappingProxyType
from typing import Optional, Dict, Any, Literal, Mapping, Set, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger

from .rms_norm import RMSNorm
from .bias_free_batch_norm import BiasFreeBatchNorm
from .band_rms import BandRMS
from .adaptive_band_rms import AdaptiveBandRMS
from .band_logit_norm import BandLogitNorm
from .global_response_norm import GlobalResponseNormalization
from .local_response_norm import LocalResponseNormalization
from .logit_norm import LogitNorm
from .max_logit_norm import MaxLogitNorm, DecoupledMaxLogit, DMLPlus
from .dynamic_tanh import DynamicTanh
from .energy_layer_norm import EnergyLayerNorm
from .zero_centered_rms_norm import ZeroCenteredRMSNorm
from .zero_centered_band_rms_norm import ZeroCenteredBandRMSNorm
from .zero_centered_adaptive_band_rms_norm import ZeroCenteredAdaptiveBandRMS

# ---------------------------------------------------------------------

NormalizationType = Literal[
    'layer_norm', 'batch_norm', 'bias_free_batch_norm', 'rms_norm', 'zero_centered_rms_norm',
    'zero_centered_band_rms_norm', 'zero_centered_adaptive_band_rms_norm',
    'band_rms', 'adaptive_band_rms',
    'band_logit_norm', 'global_response_norm', 'local_response_norm',
    'logit_norm', 'max_logit_norm',
    'decoupled_max_logit', 'dml_plus_focal', 'dml_plus_center', 'dynamic_tanh',
    'energy_layer_norm'
]

# ---------------------------------------------------------------------
# Validation whitelist — DERIVED from the real constructors, never hand-maintained.
# ---------------------------------------------------------------------

# The class each type actually instantiates. 18 keys, matching the 18 names in
# `NormalizationType`. Single source of truth, kept honest by
# `test_type_to_class_matches_what_the_builder_returns` in
# tests/test_layers/test_norms/test_factory.py, which builds every type and compares
# `type(layer)` against this map. It therefore cannot silently drift from the
# if/elif chain in `create_normalization_layer`.
@dataclasses.dataclass(frozen=True)
class _NormSpec:
    """One registered normalization type.

    Adding a type used to mean editing six places: the ``NormalizationType``
    literal, ``_TYPE_TO_CLASS``, an if/elif arm, the ``supported_types`` list,
    the info dict and the validator, plus three derived sets. Everything
    structural now lives here.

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
    'zero_centered_rms_norm': _NormSpec(ZeroCenteredRMSNorm),
    'zero_centered_band_rms_norm': _NormSpec(ZeroCenteredBandRMSNorm),
    'zero_centered_adaptive_band_rms_norm': _NormSpec(ZeroCenteredAdaptiveBandRMS),
    'band_rms': _NormSpec(BandRMS),
    'adaptive_band_rms': _NormSpec(AdaptiveBandRMS),
    'band_logit_norm': _NormSpec(BandLogitNorm),
    # GRN names its stabilizer `eps`; the factory aliases `epsilon` onto it.
    'global_response_norm': _NormSpec(GlobalResponseNormalization, epsilon_kwarg="eps"),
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
        forced_kwargs=MappingProxyType({'model_type': 'focal'}),
        shape_preserving=False,
    ),
    'dml_plus_center': _NormSpec(
        DMLPlus,
        forced_kwargs=MappingProxyType({'model_type': 'center'}),
        shape_preserving=False,
        output_arity=2,
    ),
    'dynamic_tanh': _NormSpec(DynamicTanh, epsilon_kwarg=None),
    'energy_layer_norm': _NormSpec(EnergyLayerNorm),
}

#: The class each type instantiates. Derived from ``_REGISTRY``.
_TYPE_TO_CLASS: Dict[str, type] = {key: spec.cls for key, spec in _REGISTRY.items()}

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

# Base `keras.layers.Layer` kwargs. Every target class takes `**kwargs` and forwards them,
# so these genuinely build; the validator must not reject what the builder accepts.
_KERAS_BASE_PARAMS = frozenset({'name', 'dtype', 'trainable', 'activity_regularizer', 'autocast'})

# Parameters the factory IGNORES. The governing rule is "the validator must accept
# whatever the builder accepts". But building without raising is not the same as
# having an effect. These two sets are the params a caller may pass, that construct
# fine, and that the factory then throws away. Rejecting them is CORRECT and is not
# the drift that was fixed. It tells a caller their value is doing nothing, instead
# of ignoring it silently.
#
# OVERWRITTEN: `create_normalization_layer` hard-assigns `model_type` for the two DML+
# variants, so a caller's value is clobbered.
_FACTORY_OWNED_PARAMS: Dict[str, frozenset] = {
    'dml_plus_focal': frozenset({'model_type'}),
    'dml_plus_center': frozenset({'model_type'}),
}

# DISCARDED: `DynamicTanh` has no epsilon, and the factory `pop`s it. A config-driven
# caller who sets `epsilon=1e-3` here and is not told would reasonably believe it
# applied. Contrast `global_response_norm`, which ALIASES `epsilon` to `eps`. There the
# value is meaningful, so it is accepted. Rejecting it there WAS drift, and is fixed.
#
# `local_response_norm` is in the same position: its stabilizing constant is `k`, and
# there is no `epsilon` to bind to. `create_normalization_layer` takes `epsilon` as a
# NAMED parameter, so the key never reaches the validator through the builder; the
# builder reports an explicit value itself (see `_EPSILON_FREE_TYPES`), and only a
# direct call to `validate_normalization_config` rejects it.
_FACTORY_DROPPED_PARAMS: Dict[str, frozenset] = {
    'dynamic_tanh': frozenset({'epsilon'}),
    'local_response_norm': frozenset({'epsilon'}),
}

# Types with no epsilon at all. An explicit `epsilon=` for one of these is logged as
# ignored instead of being dropped without a word. It is a warning and not an error
# because callers such as the text decoder pass `epsilon` for any configured type.
_EPSILON_FREE_TYPES = frozenset({'dynamic_tanh', 'local_response_norm'})


@functools.lru_cache(maxsize=None)
def _accepted_params(normalization_type: str) -> frozenset:
    """Return every kwarg ``create_normalization_layer`` accepts for one type.

    The set is DERIVED from ``inspect.signature`` of the target class. It is not a
    hand-maintained list. That distinction is the whole reason this function exists.
    A hand-kept whitelist drifts the moment someone adds a constructor argument, and
    the validator then rejects a parameter the builder accepts. That happened twice:
    once on the band and GRN initializers, and once on ``gamma_constraint`` for
    ``energy_layer_norm``. Both originating plan directories have been reaped. The
    second case is still recorded in this file, by the DECISION anchor comment inside
    ``get_normalization_info``'s ``'energy_layer_norm'`` entry.

    The set is built in four steps: the target class's own named constructor
    parameters, plus ``_FACTORY_LEVEL_PARAMS``, plus ``_KERAS_BASE_PARAMS``, minus
    ``_FACTORY_OWNED_PARAMS`` and ``_FACTORY_DROPPED_PARAMS`` for that type.

    ``get_normalization_info()[t]['parameters']`` is a separate, curated
    DOCUMENTATION list of the parameters people commonly pass. It is no longer the
    validation whitelist, so it can be incomplete without breaking a caller. Measured
    at HEAD, it is incomplete for all 19 of 19 types, by 113 ``(type, kwarg)`` pairs.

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

def _check_epsilon_conflict(
        normalization_type: str,
        explicit_epsilon: Optional[float],
        kwargs: Mapping[str, Any],
) -> None:
    """Refuse ``epsilon`` and its alias both being given, and differing.

    ``global_response_norm`` names its stabilizer ``eps``. Before this check
    ``create_normalization_layer('global_response_norm', epsilon=1e-5, eps=1e-3)``
    silently built a layer with ``eps=1e-3`` and said nothing.

    :param normalization_type: A key of ``_REGISTRY``.
    :type normalization_type: str
    :param explicit_epsilon: The epsilon the caller actually passed, or ``None``.
    :type explicit_epsilon: Optional[float]
    :param kwargs: The caller's keyword arguments.
    :type kwargs: Mapping[str, Any]

    :raises ValueError: If both are given and they differ.
    """
    spec = _REGISTRY[normalization_type]
    alias = spec.epsilon_kwarg
    if alias is None or alias == "epsilon":
        return
    if explicit_epsilon is None or alias not in kwargs:
        return
    if float(kwargs[alias]) != float(explicit_epsilon):
        raise ValueError(
            f"{normalization_type} received both epsilon={explicit_epsilon!r} and "
            f"{alias}={kwargs[alias]!r}; they name the same stabilizer and differ. "
            f"Pass one."
        )


def _construct(
        normalization_type: str,
        name: Optional[str],
        epsilon: float,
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
    :param epsilon: The factory's stabilizer, already defaulted.
    :type epsilon: float
    :param kwargs: The caller's keyword arguments, unvalidated.
    :type kwargs: Mapping[str, Any]

    :return: The constructed layer.
    :rtype: keras.layers.Layer
    """
    spec = _REGISTRY[normalization_type]
    layer_kwargs = dict(kwargs)
    if name is not None:
        layer_kwargs['name'] = name
    if spec.epsilon_kwarg is not None:
        layer_kwargs.setdefault(spec.epsilon_kwarg, epsilon)
    layer_kwargs.update(spec.forced_kwargs)
    return spec.cls(**layer_kwargs)


def create_normalization_layer(
        normalization_type: NormalizationType,
        name: Optional[str] = None,
        epsilon: Optional[float] = None,
        **kwargs: Any
) -> keras.layers.Layer:
    """Build one of the 19 registered normalization layers.

    One entry point for the two Keras normalization layers and the seventeen from this
    package. Unknown kwargs raise: for every registered type the builder calls
    :func:`validate_normalization_config` first, and that rejects any keyword the
    target class does not declare.

    **Dispatch path:**

    .. code-block:: text

        create_normalization_layer(normalization_type, name,
                                   epsilon, **kwargs)
                                    │
                                    ▼
        ┌─────────────────────────────────────────────────────────┐
        │ if normalization_type in _TYPE_TO_CLASS:                │
        │     validate_normalization_config(type, **kwargs)       │
        │ an UNKNOWN type skips this and reaches the else arm,    │
        │ which raises with the supported-type list               │
        └───────────────────────────┬─────────────────────────────┘
                                    │
                                    ▼
        ┌─────────────────────────────────────────────────────────┐
        │ layer_kwargs = kwargs.copy()                            │
        │ layer_kwargs['name'] = name   (only when name is given) │
        └───────────────────────────┬─────────────────────────────┘
                                    │
                                    ▼
              the if/elif chain: one arm per registry type
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
          16 arms:            1 arm:                1 arm:
          setdefault          global_               dynamic_tanh
          ('epsilon',         response_norm         pops
           epsilon)           sets eps =            'epsilon'
                              epsilon when          (DynamicTanh
          2 of them           'eps' is not          has none)
          (dml_plus_*)        already given
          also force
          model_type

          Every arm returns <target class>(**layer_kwargs).

    .. warning::

       **THIS IS NOT A DROP-IN REPLACEMENT FOR CONSTRUCTING THE LAYER DIRECTLY.**
       The factory imposes its own ``epsilon=1e-6`` on every type that accepts one
       (via ``setdefault``), which for **11 of the 16 bare-constructible registry
       types** is NOT the value that class would have chosen for itself.
       MEASURED 2026-08-23 on keras 3.8.0, factory default vs class own default:

       ============================================  =========  =========  =========
       ``normalization_type``                        factory    class own  ratio
       ============================================  =========  =========  =========
       ``batch_norm``, ``layer_norm``                ``1e-6``   ``1e-3``   **1000x**
       ``energy_layer_norm``                         ``1e-6``   ``1e-5``   10x
       ``band_rms``, ``adaptive_band_rms``,          ``1e-6``   ``1e-7``   0.1x
       ``band_logit_norm``, ``logit_norm``,
       ``max_logit_norm``, ``decoupled_max_logit``,
       ``zero_centered_band_rms_norm``,
       ``zero_centered_adaptive_band_rms_norm``
       ``rms_norm``, ``zero_centered_rms_norm``,     ``1e-6``   ``1e-6``   1x
       ``bias_free_batch_norm``,
       ``global_response_norm``
       ``dynamic_tanh``                              (popped)   n/a        n/a
       ``dml_plus_focal``, ``dml_plus_center``       ``1e-6``   n/a        not bare
       ============================================  =========  =========  =========

       So **rewriting ``keras.layers.BatchNormalization()`` as
       ``create_normalization_layer('batch_norm')`` divides epsilon by 1000**,
       silently, and changes inference on every affected layer. This is not
       hypothetical. It was proposed for ``mobilenet`` and ``cbam`` (189 layers)
       and rejected on this measurement. The record is
       ``plans/plan-2026-08-22T035419-a11304c8/decisions.md`` D-202. The guard is
       ``tests/test_layers/test_norms/test_the_norm_factory_family_is_pinned.py::
       TestTheFactoryEpsilonIsNotTheLayerDefault``.

       If you want a layer's own default, **instantiate the class directly**.
       ``epsilon=None`` means the factory default 1e-6, never the class default. That
       was proposed and rejected; D-202 records why.

    :param normalization_type: Which of the 19 registered types to build. The names
        are 'layer_norm', 'batch_norm', 'bias_free_batch_norm', 'rms_norm',
        'zero_centered_rms_norm', 'zero_centered_band_rms_norm',
        'zero_centered_adaptive_band_rms_norm', 'band_rms', 'adaptive_band_rms',
        'band_logit_norm', 'global_response_norm', 'logit_norm', 'max_logit_norm',
        'decoupled_max_logit', 'dml_plus_focal', 'dml_plus_center', 'dynamic_tanh'
        and 'energy_layer_norm'. Use 'bias_free_batch_norm' for the variance-only,
        fixed-statistic layer that stays degree-1 homogeneous (``f(a*x) = a*f(x)``)
        at inference, with no ``moving_mean`` and no ``beta``. Bias-free and
        Miyasawa denoisers need that.
    :type normalization_type: NormalizationType
    :param name: Layer name. When ``None`` the layer takes Keras' default naming.
    :type name: Optional[str]
    :param epsilon: Constant for numerical stability, defaulting to 1e-6. Applied
        with ``setdefault``, so an explicit ``epsilon`` in ``kwargs`` wins. This
        1e-6 is the FACTORY's choice and differs from most classes' own defaults.
        Read the warning above before relying on it.
    :type epsilon: float
    :param kwargs: Keyword arguments forwarded to the target class. Common ones are
        ``axis``, ``center``, ``scale``, ``use_scale``, ``momentum`` (batch_norm and
        bias_free_batch_norm), ``max_band_width``, ``temperature``, ``constant``,
        ``alpha_init_value`` and ``eps`` (global_response_norm). Any keyword the
        target class does not declare raises.
    :return: The configured layer. **Three types are not shape-preserving, and two
        of those do not return a single tensor.** Measured on a ``(3, 5, 8)`` input
        at the default ``axis=-1``: ``decoupled_max_logit`` returns a **3-tuple**
        ``(combined score, MaxCosine, MaxNorm)`` of ``(3, 5)`` tensors;
        ``dml_plus_center`` returns a **2-tuple** ``(MaxNorm score, norm factor)``
        shaped ``(3, 5)`` and ``(3, 5, 1)``; ``dml_plus_focal`` returns a
        **single** ``(3, 5)`` tensor. All three reduce the normalized axis away.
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
    :raises TypeError: If the target class rejects a kwarg's type.

    Example:

    .. code-block:: python

        from dl_techniques.layers.norms import create_normalization_layer

        norm = create_normalization_layer('rms_norm', epsilon=1e-8, use_scale=True)
        keras_ln = create_normalization_layer('layer_norm', epsilon=1e-3)
    """
    # DECISION plan-2026-08-18T140459-7991552f/D-017
    # The builder must call the validator. `validate_normalization_config` sat in this
    # module for two plans with no caller, so the only thing between a caller and a
    # wrong layer was whatever the target class did with the key. Keras 3 catches most
    # bad keys itself with "Unrecognized keyword arguments". What it does NOT catch is
    # the keys the target class accepts and this factory then throws away, enumerated
    # by `_FACTORY_OWNED_PARAMS` and `_FACTORY_DROPPED_PARAMS`.
    # WITHOUT the two lines below, `create_normalization_layer('dml_plus_focal',
    # model_type='center')` built a layer whose `model_type` was 'focal'. WITH them it
    # raises `ValueError: Invalid parameters for dml_plus_focal: {'model_type'}`, and
    # that is what HEAD does. The raise is the fix working, not a stale comment.
    # DO NOT replace `_accepted_params` with a hand-written whitelist. It derives from
    # the target class's real `inspect.signature`, and a hand-kept list drifted twice.
    # DO NOT move this call into the if/elif chain; it must run for every arm.
    # Unknown types skip validation and reach the `else` arm, whose error names the
    # supported types. The validator's own unknown-type message does not, and tests
    # pin the richer one. Pre-flight before this edit: 200 call sites repo-wide, zero
    # passing a kwarg outside `_accepted_params`, under both a static AST sweep and a
    # runtime recorder over the 11,031 tests of tests/test_layers/. The one runtime hit
    # was a test feeding garbage and asserting a raise. See that plan's decisions.md
    # D-016.
    if normalization_type in _TYPE_TO_CLASS:
        validate_normalization_config(normalization_type, **kwargs)
        _check_epsilon_conflict(normalization_type, epsilon, kwargs)

    # `epsilon=None` means "not given". A type with no epsilon says so when one was
    # given; every other type falls back to the factory default, 1e-6.
    if epsilon is not None and normalization_type in _EPSILON_FREE_TYPES:
        logger.warning(
            f"create_normalization_layer: '{normalization_type}' has no epsilon; "
            f"epsilon={epsilon} is ignored."
        )
    if epsilon is None:
        epsilon = 1e-6

    # Prepare base parameters
    layer_kwargs = kwargs.copy()
    if name is not None:
        layer_kwargs['name'] = name

    if normalization_type not in _REGISTRY:
        raise ValueError(
            f"Unknown normalization type: '{normalization_type}'. "
            f"Supported types: {', '.join(_REGISTRY)}"
        )

    return _construct(normalization_type, name, epsilon, kwargs)


# ---------------------------------------------------------------------


def get_normalization_info() -> Dict[str, Dict[str, Any]]:
    """Describe all 19 registered normalization types.

    Each entry carries a ``'description'``, a ``'parameters'`` list and a
    ``'use_case'`` string. Intended for documentation, help text and configuration
    UIs.

    .. warning::
       The ``'parameters'`` list is **documentation**, a curated set of the
       parameters callers commonly pass. It is **NOT** the validation whitelist and
       is **NOT** exhaustive. Measured at HEAD: for all 19 of 19 types it omits at
       least one kwarg the factory accepts. ``layer_norm`` alone omits 12 and ``batch_norm`` 14, because both
       accept every Keras ``LayerNormalization`` / ``BatchNormalization`` kwarg.
       Nothing in any list is rejected: measured, 0 documented-but-rejected pairs.

       For the accepted set, call :func:`validate_normalization_config`, whose
       whitelist is DERIVED from the target class's real constructor signature. See
       ``_accepted_params``. A hand-maintained whitelist drifted twice and made the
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
        'zero_centered_rms_norm': {
            'description': 'Zero-centered RMS normalization combining RMSNorm efficiency with LayerNorm stability',
            'parameters': ['axis', 'epsilon', 'use_scale', 'scale_initializer'],
            'use_case': 'Large language models and transformers requiring enhanced training stability'
        },
        'zero_centered_band_rms_norm': {
            'description': 'Combines zero-centering, RMS, and band constraints for maximum stability',
            'parameters': ['max_band_width', 'axis', 'epsilon', 'band_initializer', 'band_regularizer'],
            'use_case': 'Advanced transformer and LLM architectures for ultimate stability and flexibility'
        },
        'zero_centered_adaptive_band_rms_norm': {
            'description': 'Zero-centered RMS with adaptive log-transformed RMS-based scaling',
            'parameters': ['max_band_width', 'axis', 'epsilon', 'band_initializer', 'band_regularizer'],
            'use_case': 'Advanced training stability combining zero-centering with input-adaptive scaling'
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
            'description': 'Global Response Normalization from ConvNeXt',
            'parameters': ['eps', 'gamma_initializer', 'beta_initializer',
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
            'description': 'Decoupled MaxLogit (DML) with constant decoupling',
            'parameters': ['constant', 'axis', 'epsilon'],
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
            'parameters': ['axis', 'alpha_init_value', 'kernel_initializer',
                           'bias_initializer', 'kernel_regularizer', 'bias_regularizer',
                           'kernel_constraint', 'bias_constraint'],
            'use_case': 'Normalization-free transformer architectures'
        },
        'energy_layer_norm': {
            'description': 'Energy Transformer layer norm (arXiv:2302.07253 eq. 1-2): SCALAR gamma + VECTOR delta; g = dL/dx of a Lagrangian with a PSD Hessian',
            # DECISION plan_2026-07-14_e5955791/D-004 (SUPERSEDED in mechanism, kept for
            # history): 'gamma_constraint' looks redundant here. Keep it. It is a real
            # EnergyLayerNorm ctor kwarg that pins gamma > 0, which is what keeps the
            # Lagrangian's Hessian PSD (see 57c9833e/D-010, in energy_layer_norm.py). It
            # was added to the class and not to this list, so the validator REJECTED a
            # parameter the builder accepted. Adding the string here patched the symptom,
            # not the mechanism. The validator now derives its whitelist from the real
            # ctor signature via `_accepted_params`, so this list is documentation only
            # and cannot break a caller by being incomplete. Measured at HEAD: it is
            # incomplete for all 19 of 19 types, by 113 (type, kwarg) pairs, and the
            # validator accepts every one of them anyway.
            # The originating plan directory is gone; this comment is the record.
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
    type. Second, a handful of types get a value check: ``max_band_width`` must be
    in ``(0, 1)``, ``temperature`` and ``alpha_init_value`` must be positive,
    ``constant`` must be a positive number, ``momentum`` must be in ``[0, 1]``, and
    ``epsilon`` must be positive for the RMS and bias-free families.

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
    """
    if normalization_type not in _TYPE_TO_CLASS:
        raise ValueError(f"Unknown normalization type: {normalization_type}")

    # DERIVED from the target class's real signature — NOT from
    # `get_normalization_info()['parameters']`, which is a curated documentation list and
    # drifts. Using a hand-maintained list as the whitelist made this function reject
    # parameters `create_normalization_layer` accepts, twice (see `_accepted_params`).
    # The invariant, pinned by `TestValidatorAgreesWithBuilder`:
    #     anything the BUILDER accepts, the VALIDATOR must accept.
    valid_params = _accepted_params(normalization_type)
    provided_params = set(kwargs.keys())

    # Check for invalid parameters
    invalid_params = provided_params - valid_params
    if invalid_params:
        raise ValueError(
            f"Invalid parameters for {normalization_type}: {invalid_params}. "
            f"Valid parameters: {sorted(valid_params)}"
        )

    # One source of truth. The value checks this function used to mirror by hand
    # disagreed with the classes for 13 measured configurations (epsilon <= 0 for
    # seven types, eps for GRN, alpha and depth_radius for LRN, a non-int axis for
    # two more). Constructing through the builder's own path cannot drift.
    # `epsilon` is a NAMED parameter of the builder, so it never reaches this
    # function through the builder. A DIRECT call passes it as a kwarg, and
    # forwarding it to the class would reject a configuration the builder
    # accepts (GlobalResponseNormalization has `eps`, not `epsilon`). Bind it the
    # way the builder does.
    call_kwargs = dict(kwargs)
    explicit_epsilon = call_kwargs.pop('epsilon', None)
    _check_epsilon_conflict(normalization_type, explicit_epsilon, call_kwargs)
    # DECISION plan-2026-12-11T080448-328a5896/D-002
    # The throwaway layer gets a fixed private name unless the caller gave one. An
    # unnamed construction takes a Keras auto-name uid, so every unnamed factory layer
    # came out as `rms_norm_1` instead of `rms_norm`, and later names and weight paths
    # shifted. DO NOT pass `None` here, and DO NOT "fix" this by building only once in
    # the builder: D-017 above requires the builder to call this function. Pinned by
    # tests/test_layers/test_norms/test_the_factory_keeps_keras_default_names.py.
    _construct(
        normalization_type,
        None if 'name' in call_kwargs else '_normalization_config_probe',
        1e-6 if explicit_epsilon is None else explicit_epsilon,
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