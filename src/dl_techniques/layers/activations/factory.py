"""
Build any activation layer in this package from a short string key.

``create_activation_layer('mish')`` returns a ``Mish`` layer.
``ACTIVATION_REGISTRY`` maps each key to the class, the parameters that key
requires, and the optional parameters with their factory defaults. The
registry is the source of truth for what exists; ``README.md`` keeps a
derived table of the same keys.

The optional parameters are not typed in by hand. Each entry's
``optional_params`` is read from the signature of ``cls.__init__`` when this
module is imported, so a constructor change reaches the registry without an
edit here; the one deliberate difference is ``_OPTIONAL_OVERRIDES``. A
``None`` default means "the class resolves its own default" (for example
``DifferentiableStep`` reads ``shift_regularizer=None`` as "use mine"); the
entry exists so the strict check below accepts the name.

Three entry points:

- :func:`create_activation_layer` -- the builder. String key plus kwargs.
- :func:`resolve_activation_layer` -- the same, but falls back to
  ``keras.layers.Activation`` for plain Keras names such as ``'sigmoid'``
  that are not registry keys.
- :func:`create_activation_from_config` -- the same, from a dict carrying a
  ``'type'`` key.

Two keys share one class. ``'routing_probabilities'`` and
``'hierarchical_routing'`` both build ``RoutingProbabilitiesLayer``; the
first is the deterministic door, the second the trainable one.

Unknown parameters are rejected, never ignored. Every failure inside
:func:`create_activation_layer` surfaces as a ``ValueError`` naming the
activation type, the class, and the keys you passed. The factory states no
value rule of its own: :func:`validate_activation_config` builds the class and
discards it, so the constructor is the one place a rule lives.
"""

import copy
import inspect

import keras
from typing import Dict, Any, Literal, Optional

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
    resolve_activation,
)
from dl_techniques.utils.logger import logger

# DECISION plan-2026-08-27T103353-60745fe0/D-011
# Every class imported below registers BARE (no `package=`), giving a
# module-independent key. Do NOT add `package=` for guide-v2 s14 Pitfall 3:
# measured 697 bare registrations across src/, 0 colliding keys, and a changed
# key breaks load_model for every stored .keras holding these layers (34/34
# exact round-trip today). Repo-wide migration, not a local edit. See D-011.
#
# SUPERSEDED 2026-08-29 -- the repo-wide migration this anchor asked for HAPPENED.
# The ruling above is kept verbatim; only its cited
# measurement is re-taken, because a measured claim is superseded with a new
# measurement, not silently edited.
#   measured 2026-08-27: 697 bare registrations across src/, 0 colliding keys
#   measured 2026-08-29: 0 bare registrations across src/
#                        (`grep -rc "^@keras.saving.register_keras_serializable()" src/ --include=*.py`),
#                        744 `@register_dl_technique` sites in their place
# Every class imported below now registers PACKAGE-QUALIFIED, e.g.
# `dl_techniques.layers.activations.golu>GoLU`. The key-break the anchor warned
# about did not occur, because `register_dl_technique` also binds the legacy
# `Custom>ClassName` as an alias to the same object: all 21 registered classes
# reachable from this package resolve under BOTH keys to the IDENTICAL object
# (`a is b`), measured 2026-08-29. What remains forbidden is a bare `package=` on
# the stock decorator -- that moves the key WITHOUT minting the alias.
#
# SUPERSEDED 2026-12-09 (plan-2026-12-09T143156-1f87a838, step 3) -- the
# 2026-08-29 count of "21 classes" is stale; the rulings above and in the
# previous note are unchanged. Re-measured with the registry and the package
# exports (`keras.saving.get_registered_name(c)` and
# `get_registered_object('Custom>' + c.__name__)` for every class):
#   measured 2026-12-09: 0 bare registrations across src/ (same grep),
#                        908 `^@register_dl_technique` sites in `src/`
#   measured 2026-12-09: 26 classes (the 24 registry classes of this package,
#                        which excludes the stock `keras.layers.ReLU`, plus
#                        `ProbabilityOutput` and `ExactLeakyReLU`) resolve under
#                        BOTH keys to the IDENTICAL object, 0 do not

from .adaptive_softmax import AdaptiveTemperatureSoftmax
from .basis_function import BasisFunction
from .differentiable_step import DifferentiableStep
from .expanded_activations import (
    GELU, SiLU, xATLU, xGELU, xSiLU, EluPlusOne
)
from .golu import GoLU
from .hard_sigmoid import HardSigmoid
from .hard_swish import HardSwish
from .harmax import HarMax
from .mish import Mish, SaturatedMish
from .monotonicity_layer import MonotonicityLayer
from .relu_k import ReLUK
from .routing_probabilities import RoutingProbabilitiesLayer
from .scalable_softmax import ScalableSoftmax
from .sigsoftmax import SigSoftmax
from .soft_value_range import SoftValueRange
from .sparsemax import Sparsemax
from .squash import SquashLayer
from .square_root_simplex import SquareRootSimplex
from .thresh_max import ThreshMax

# ---------------------------------------------------------------------

# Type definition for Activation types
ActivationType = Literal[
    'adaptive_temperature_softmax',
    'basis_function',
    'differentiable_step',
    'elu_plus_one',
    'gelu',
    'golu',
    'hard_sigmoid',
    'hard_swish',
    'harmax',
    'hierarchical_routing',
    'mish',
    'monotonicity',
    'relu',
    'relu_k',
    'routing_probabilities',
    'saturated_mish',
    'scalable_softmax',
    'sigsoftmax',
    'silu',
    'soft_value_range',
    'sparsemax',
    'squash',
    'square_root_simplex',
    'thresh_max',
    'xatlu',
    'xgelu',
    'xsilu'
]

STRICT_DROPPED_KEY_MARKER: str = "unsupported parameter(s)"
"""Substring every strict-drop rejection message carries.

DUPLICATION, deliberate and gated: the identical literal is defined in every
strict factory (attention, ffn, embedding, sampling, ssm, adapters,
sequence_pooling). It is not centralised
because every candidate home is either a peer package (importing one factory from
another drags that package's whole layer tree into this module's import graph) or
a new shared module (this plan's abstraction budget is 0). The lockstep is NOT
hand-maintained: `tests/test_layers/test_activations/test_activation_factory.py::
TestStrictDroppedKeys::test_marker_is_identical_in_every_factory` finds every
copy in ``src`` and fails if one drifts.
"""

# Base `keras.layers.Layer` kwargs. Every registered activation class takes
# `**kwargs` and forwards them to `Layer.__init__`, so these five build and are
# NOT rejected by the strict check below. `layers/norms/factory.py` holds the
# same frozenset under the same name, copied for the same import-graph reason as
# the marker above and pinned identical by the same test class.
_KERAS_BASE_PARAMS = frozenset(
    {'name', 'dtype', 'trainable', 'activity_regularizer', 'autocast'}
)


# ---------------------------------------------------------------------

# Activation layer registry mapping types to classes and parameter info
ACTIVATION_REGISTRY: Dict[str, Dict[str, Any]] = {
    'adaptive_temperature_softmax': {
        'class': AdaptiveTemperatureSoftmax,
        'description': (
            'Softmax whose logits are multiplied by an entropy-driven inverse '
            'temperature beta = max(polyval(coeffs, H), 1) where H > entropy_threshold '
            '(arXiv 2410.01104).'
        ),
        'required_params': [],
        'use_case': (
            'Keeps softmax outputs sharp over large output spaces, for inputs '
            'with more classes than the model saw in training.'
        )
    },
    'basis_function': {
        'class': BasisFunction,
        'description': 'Implements b(x) = x * sigmoid(x), equivalent to Swish/SiLU.',
        'required_params': [],
        'use_case': 'Used in PowerMLP architectures for smooth, non-linear transformations.'
    },
    'differentiable_step': {
        'class': DifferentiableStep,
        'description': 'Learnable, differentiable approximation of a step function (tanh-based).',
        'required_params': [],
        'use_case': 'Learnable binary gates, soft thresholding, or feature selection.'
    },
    'elu_plus_one': {
        'class': EluPlusOne,
        'description': 'Enhanced ELU activation: ELU(x) + 1 + epsilon.',
        'required_params': [],
        'use_case': 'Ensures outputs are strictly positive, useful for rate parameters in distributions.'
    },
    'gelu': {
        'class': GELU,
        'description': 'Gaussian Error Linear Unit, a smooth, non-monotonic activation.',
        'required_params': [],
        'use_case': 'State-of-the-art activation for Transformer-based models.'
    },
    'golu': {
        'class': GoLU,
        'description': 'Gompertz Linear Unit, a self-gated activation using an asymmetrical Gompertz curve.',
        'required_params': [],
        'use_case': (
            'Asymmetrical self-gated activation intended to create smoother '
            'loss landscapes and improve model generalization.'
        )
    },
    'hard_sigmoid': {
        'class': HardSigmoid,
        'description': 'Hard-sigmoid activation, a computationally efficient approximation of sigmoid.',
        'required_params': [],
        'use_case': 'Efficient gating in mobile networks and squeeze-and-excitation modules.'
    },
    'hard_swish': {
        'class': HardSwish,
        'description': 'Hard-swish activation, a computationally efficient variant of Swish/SiLU.',
        'required_params': [],
        'use_case': 'High-performance activation for mobile-optimized models like MobileNetV3.'
    },
    'harmax': {
        'class': HarMax,
        'description': 'Harmonic-max normalization of distances: d_i^-n / sum_j d_j^-n.',
        'required_params': [],
        'use_case': (
            'Interpretable distance-based output layer trained with harmonic '
            'loss, e.g. HarmonicDense(distances) + HarMax (Baek et al., 2025).'
        )
    },
    'hierarchical_routing': {
        # RoutingProbabilitiesLayer in trainable mode. This key replaced the
        # standalone HierarchicalRoutingLayer.
        'class': RoutingProbabilitiesLayer,
        'description': (
            'Factorized bit-code output head with a trainable projection: '
            'ceil(log2 N) logits give N class probabilities (d degrees of '
            'freedom, O(N) compute per row).'
        ),
        'required_params': ['output_dim'],
        'use_case': (
            'A compact output layer for a very large class count (e.g., a '
            'language-model vocabulary), trained with output="log_probs" or '
            'label_log_prob so the loss costs O(log N) per row.'
        )
    },
    'mish': {
        'class': Mish,
        'description': 'A self-regularized, non-monotonic activation: x * tanh(softplus(x)).',
        'required_params': [],
        'use_case': (
            'Smooth activation that can outperform ReLU and Swish in deep '
            'vision and NLP models.'
        )
    },
    'monotonicity': {
        'class': MonotonicityLayer,
        'description': 'Enforces monotonic (non-decreasing) constraints on predictions.',
        'required_params': [],
        'use_case': 'Quantile regression, survival analysis, dose-response modeling.'
    },
    'relu': {
        'class': keras.layers.ReLU,
        'description': 'Rectified Linear Unit, the most common activation function.',
        'required_params': [],
        'use_case': (
            'Default activation for hidden layers in many types of neural '
            'networks due to its simplicity and effectiveness.'
        )
    },
    'relu_k': {
        'class': ReLUK,
        'description': 'Powered ReLU activation: max(0, x)^k.',
        'required_params': [],
        'use_case': 'Creates more aggressive non-linearities than standard ReLU.'
    },
    'routing_probabilities': {
        'class': RoutingProbabilitiesLayer,
        'description': (
            'Factorized bit-code output head with a fixed cosine-basis '
            'projection: ceil(log2 N) logits give N class probabilities, no '
            'trainable parameters.'
        ),
        'required_params': [],
        'use_case': (
            'A parameter-free output layer that couples classes by the bits '
            'of their index (d degrees of freedom for N classes), useful only '
            'when the class index space already carries such structure.'
        )
    },
    'saturated_mish': {
        'class': SaturatedMish,
        'description': 'Mish variant that smoothly saturates for large positive inputs.',
        'required_params': [],
        'use_case': (
            'Prevents activation explosion in very deep networks by '
            'saturating the Mish function.'
        )
    },
    'scalable_softmax': {
        'class': ScalableSoftmax,
        'description': (
            'Scalable-Softmax (SSMax), softmax((s * log(n) + b) * x) along an '
            'axis, with n the number of valid positions and s, b learnable.'
        ),
        'required_params': [],
        'use_case': (
            'Attention softmax that stays sharp as the context grows beyond '
            'the training length (Nakanishi, 2025).'
        )
    },
    'sigsoftmax': {
        'class': SigSoftmax,
        'description': (
            'Sigmoid-weighted softmax, exp(x) * sigmoid(x) normalized along '
            'an axis, computed in log space.'
        ),
        'required_params': [],
        'use_case': (
            'Output layer that escapes the rank-(d+1) softmax bottleneck '
            'without adding parameters, e.g. language-model heads '
            '(Kanai et al., 2018).'
        )
    },
    'silu': {
        'class': SiLU,
        'description': 'Sigmoid Linear Unit (SiLU/Swish), defined as x * sigmoid(x).',
        'required_params': [],
        'use_case': 'Self-gated activation that often outperforms ReLU in deep networks.'
    },
    'soft_value_range': {
        'class': SoftValueRange,
        'description': (
            'Smooth, monotone softplus map into [min_value, max_value] whose '
            'derivative is never structurally zero.'
        ),
        'required_params': ['min_value'],
        'use_case': (
            'Differentiable stand-in for ops.clip when a hard clip would kill '
            'the gradient outside the interval, e.g. bounded regression heads.'
        )
    },
    'sparsemax': {
        'class': Sparsemax,
        'description': 'Projects logits onto the probability simplex using Euclidean projection (L2).',
        'required_params': [],
        'use_case': (
            'Produces sparse probability distributions (with exact zeros), '
            'ideal for interpretable attention mechanisms.'
        )
    },
    'squash': {
        'class': SquashLayer,
        'description': 'Squashing non-linearity for Capsule Networks.',
        'required_params': [],
        'use_case': (
            'Core non-linearity for Capsule Networks, normalizing vector '
            'outputs to represent probabilities.'
        )
    },
    'square_root_simplex': {
        'class': SquareRootSimplex,
        'description': (
            'Reads probabilities off square-root coordinates: u^2 / sum(u^2). '
            'Sign and scale invariant; the input is a free weight, not logits.'
        ),
        'required_params': [],
        'use_case': (
            'Free categorical weights (HMM transitions, mixing weights, operator '
            'selection) where a softmax logit of a tiny probability would barely move.'
        )
    },
    'thresh_max': {
        'class': ThreshMax,
        'description': 'Sparse softmax variant using a differentiable step function.',
        'required_params': [],
        'use_case': 'Creates sparse, confident probability distributions as an alternative to softmax.'
    },
    'xatlu': {
        'class': xATLU,
        'description': 'Expanded ArcTan Linear Unit with a trainable alpha parameter.',
        'required_params': [],
        'use_case': (
            'Expanded activation with an arctan gate; provides adaptable '
            'gating for specialized tasks.'
        )
    },
    'xgelu': {
        'class': xGELU,
        'description': 'Expanded Gaussian Error Linear Unit with a trainable alpha parameter.',
        'required_params': [],
        'use_case': (
            'Extends GELU with a trainable parameter to adapt the gating '
            'range, enhancing flexibility.'
        )
    },
    'xsilu': {
        'class': xSiLU,
        'description': 'Expanded Sigmoid Linear Unit with a trainable alpha parameter.',
        'required_params': [],
        'use_case': 'Extends SiLU/Swish with a trainable parameter to adapt the gating range.'
    }
}

# The one place a registry default is allowed to differ from its constructor
# default: ``{type: {param: value}}``, applied on top of the derived values.
# 'hierarchical_routing' diverges from RoutingProbabilitiesLayer's own
# constructor default ('deterministic') on purpose. This key is the trainable
# door onto that class; the sibling key 'routing_probabilities' is the
# deterministic one. Do not "correct" it to match the constructor.
# INTENTIONAL_OVERRIDES in tests/test_layers/test_factory_registry_drift.py
# pins this value and fails if it is edited.
_OPTIONAL_OVERRIDES: Dict[str, Dict[str, Any]] = {
    'hierarchical_routing': {'mode': 'trainable'},
}


def _derive_optional_params(
    cls: type,
    required_params: Any,
    overrides: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Read a class's optional parameters and their defaults from its signature.

    Interface contract (one caller: the loop below this function; the tests
    call it on synthetic classes):

    - ``cls``: a class. Its ``__init__`` signature is read; ``self``,
      ``**kwargs``, ``*args``, the names in ``_KERAS_BASE_PARAMS`` and every
      parameter without a default are skipped.
    - ``required_params``: names to leave out because the entry declares them
      required (a parameter with a constructor default may still be required
      by the registry, as ``output_dim`` is for ``hierarchical_routing``).
    - ``overrides``: ``{param: value}`` applied on top. A name that is not a
      derived parameter raises ``ActivationArgumentError`` so a typo or a stale override
      fails at import instead of doing nothing.
    - returns a new plain dict, parameter order as in the signature.
    """
    keyword_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    derived = {
        name: parameter.default
        for name, parameter in inspect.signature(cls.__init__).parameters.items()
        if parameter.kind in keyword_kinds
        and name != 'self'
        and name not in _KERAS_BASE_PARAMS
        and name not in required_params
        and parameter.default is not inspect.Parameter.empty
    }
    unknown = sorted(set(overrides) - set(derived))
    if unknown:
        raise ActivationArgumentError(
            f"{cls.__name__}: override(s) {unknown} name no optional "
            f"constructor parameter (found {sorted(derived)})."
        )
    derived.update(overrides)
    return derived


for _key, _info in ACTIVATION_REGISTRY.items():
    _info['optional_params'] = _derive_optional_params(
        _info['class'], _info['required_params'], _OPTIONAL_OVERRIDES.get(_key, {})
    )


# Public API functions
def get_activation_info() -> Dict[str, Dict[str, Any]]:
    """
    Return the registry contents, one entry per activation type.

    Each entry carries ``description``, ``required_params``,
    ``optional_params`` and ``use_case``.

    The result is a deep copy: mutating a nested ``optional_params`` or
    ``required_params`` leaves ``ACTIVATION_REGISTRY`` alone. (A one-level
    copy used to share them, and after
    ``get_activation_info()['relu_k']['optional_params']['k'] = 99`` the
    factory built ``ReLUK(k=99)``.) The ``class`` entry is the registered
    class itself, not a copy of it.

    :return: One entry per activation type, keyed by type name.
    :rtype: Dict[str, Dict[str, Any]]
    """
    return copy.deepcopy(ACTIVATION_REGISTRY)


def _require_string_type(activation_type: Any) -> None:
    """Raise ``ActivationArgumentTypeError`` unless ``activation_type`` is a ``str`` (B8d).

    Without it an unhashable identifier such as ``['mish']`` reaches the
    registry lookup and escapes as ``TypeError: unhashable type``.
    """
    if not isinstance(activation_type, str):
        raise ActivationArgumentTypeError(
            f"activation_type must be a string registry key, got "
            f"{type(activation_type).__name__}: {activation_type!r}"
        )


def _checked_entry(activation_type: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Return the registry entry after the two generic checks.

    Interface contract: ``activation_type`` must be a ``str`` (the caller
    ran :func:`_require_string_type`); raises ``ActivationArgumentError`` when the key is
    not in ``ACTIVATION_REGISTRY`` or a name in the entry's
    ``required_params`` is absent from ``kwargs``.
    """
    if activation_type not in ACTIVATION_REGISTRY:
        available_types = sorted(list(ACTIVATION_REGISTRY.keys()))
        raise ActivationArgumentError(
            f"Unknown activation type '{activation_type}'. "
            f"Available types: {available_types}"
        )
    entry = ACTIVATION_REGISTRY[activation_type]
    for param in entry['required_params']:
        if param not in kwargs:
            raise ActivationArgumentError(
                f"Missing required parameter '{param}' for activation "
                f"type '{activation_type}'."
            )
    return entry


def validate_activation_config(activation_type: str, **kwargs: Any) -> None:
    """
    Check that ``activation_type`` exists and its parameters build a layer.

    Two generic checks run first: the key is in ``ACTIVATION_REGISTRY`` and
    every name in that entry's ``required_params`` is present in ``kwargs``.
    Then the class is built with the registry defaults overridden by
    ``kwargs`` and the layer is discarded, so every value rule is the
    constructor's own and this function restates none of them.

    Returns ``None`` on success; it raises or it says nothing.

    :func:`create_activation_layer` does not call this (it would build the
    class twice); it runs the same two checks and builds once. Called
    directly, the constructor's own exception comes through unchanged, so a
    wrong type can be a ``TypeError`` (for example ``differentiable_step``
    with ``axis='x'``); called through the factory the same error comes
    back re-wrapped as a ``ValueError``.

    :param activation_type: Registry key to validate.
    :type activation_type: str
    :param kwargs: Parameters to validate against that key.
    :raises ValueError: If ``activation_type`` is not a string, is not a
        registry key, a required parameter is missing, or the constructor
        refuses a value.
    :raises TypeError: If the constructor raises one for a wrong type.
    """
    _require_string_type(activation_type)
    entry = _checked_entry(activation_type, kwargs)
    entry['class'](**{**entry['optional_params'], **kwargs})


def create_activation_layer(
    activation_type: ActivationType,
    name: Optional[str] = None,
    **kwargs: Any
) -> keras.layers.Layer:
    """
    Build one activation layer from its registry key.

    Registry defaults are applied first, then your ``kwargs`` override them.
    A name passed as ``name=`` wins over one passed inside ``kwargs``.

    **Architecture Overview:**

    .. code-block:: text

        activation_type, name, **kwargs
                       │
                       ▼
        ┌──────────────────────────────┐
        │ activation_type is a str     │──► ValueError
        └──────────────┬───────────────┘
                       ▼
        ┌──────────────────────────────┐
        │ registry lookup (.get)       │
        └──────────────┬───────────────┘
                       ▼  entry, or None if unknown
        ┌──────────────────────────────┐
        │ reject undeclared kwargs     │──► ValueError
        └──────────────┬───────────────┘     (carries the marker)
                       ▼
        ┌──────────────────────────────┐
        │ key exists, required present │
        │ defaults, then kwargs        │
        │ apply name=                  │
        └──────────────┬───────────────┘
                       ▼  params
        ┌──────────────────────────────┐
        │ act_class(**params)          │  the constructor validates
        └──────────────┬───────────────┘
                       ▼
              keras.layers.Layer

    The non-string type check and the undeclared-kwarg rejection escape as
    themselves. Everything from the key lookup down sits inside a ``try``
    that catches ``TypeError`` and ``ValueError`` and re-raises one
    ``ValueError`` naming the type, the class and the keys you passed (the
    original exception stays as ``__cause__``). The factory states no value
    rule of its own, so the message after ``Error:`` is the constructor's.

    :param activation_type: Registry key, e.g. ``'mish'`` or ``'sparsemax'``.
    :type activation_type: ActivationType
    :param name: Layer name. Overrides any ``name`` in ``kwargs``.
    :type name: Optional[str]
    :param kwargs: Parameters for that activation type, plus any of
        ``name``, ``dtype``, ``trainable``, ``activity_regularizer``,
        ``autocast``.
    :return: A built activation layer.
    :rtype: keras.layers.Layer
    :raises ValueError: Every failure path. A non-string type or an
        undeclared parameter gives a message that is not re-wrapped (the
        latter carries :data:`STRICT_DROPPED_KEY_MARKER`); an unknown type,
        a missing required parameter, a bad value or a constructor error
        gives a message beginning ``Failed to create <type> layer``.

    Note:
        ``TypeError`` never escapes this function, even though a constructor
        may raise one. Measured:
        ``create_activation_layer('differentiable_step', axis='x')`` and
        ``create_activation_layer('relu_k', k=2.5)`` both
        come back as ``ValueError``, because the ``except`` clause below
        catches ``TypeError`` and re-raises it as ``ValueError``. Catch
        ``ValueError`` alone.
    """
    _require_string_type(activation_type)

    # DECISION plan-2026-08-18T140459-7991552f/D-017
    # Reject undeclared kwargs HERE, before the try, so the re-wrapper below cannot bury the marker.
    # Do NOT restore the old `or k in kwargs` clause (it made the registry side of the filter below
    # unreachable) or drop the _KERAS_BASE_PARAMS exemption (`trainable=`/`dtype=` build today).
    # Not a silent-drop fix -- Keras 3 already rejected the key. See decisions.md D-017.
    _info = ACTIVATION_REGISTRY.get(activation_type)
    if _info is not None:
        _valid_param_names = (
            set(_info['required_params'])
            | set(_info['optional_params'].keys())
            | _KERAS_BASE_PARAMS
        )
        dropped = sorted(set(kwargs) - _valid_param_names)
        if dropped:
            raise ActivationArgumentError(
                f"create_activation_layer('{activation_type}'): "
                f"{len(dropped)} {STRICT_DROPPED_KEY_MARKER} {dropped}. "
                f"'{activation_type}' ({_info['class'].__name__}) accepts only "
                f"{sorted(_valid_param_names)}. Either you mistyped one of "
                f"those names, or you chose the wrong activation_type for the "
                f"parameters you are passing."
            )

    try:
        entry = _checked_entry(activation_type, kwargs)

        # Registry defaults first, then the caller's values.
        params = {**entry['optional_params'], **kwargs}
        if name is not None:
            params['name'] = name

        logger.debug(f"Creating {activation_type} layer. Params: {params}")
        return entry['class'](**params)

    except (TypeError, ValueError) as e:
        # The message carries the constructor's own text; it is raised, not
        # logged as well, so a caller that catches it does not see it twice.
        act_info = ACTIVATION_REGISTRY.get(activation_type)
        class_name = act_info.get('class', type(None)).__name__ if act_info else "Unknown"

        raise ActivationArgumentError(
            f"Failed to create {activation_type} layer ({class_name}). "
            f"Provided keys: {list(kwargs.keys())}. "
            f"Error: {e}"
        ) from e


# ---------------------------------------------------------------------

def resolve_activation_layer(
    activation_type: str,
    name: Optional[str] = None,
    **kwargs: Any
) -> keras.layers.Layer:
    """
    Build an activation layer from either a registry key or a Keras name.

    A registry key goes to :func:`create_activation_layer`. Anything else is
    resolved by :func:`~dl_techniques.layers.activations.common.resolve_activation`
    and wrapped in ``keras.layers.Activation``, which covers the standard Keras
    strings such as ``'sigmoid'``, ``'tanh'``, ``'linear'`` and ``'softmax'``,
    the repo's exact forms (``'leaky_relu'`` gives ``exact_leaky_relu``, never
    Keras's float32-slope kernel) and the three tanh-GELU spellings
    (``'gelu_tanh'``, ``'gelu_approximate'``, ``'gelu_pytorch_tanh'``).

    Use this when a layer's ``activation`` argument should accept both, so a
    caller can write ``'mish'`` or ``'sigmoid'`` without knowing which side
    of the line it falls on.

    ``kwargs`` cannot reach ``keras.layers.Activation``, so on the fallback
    path they are dropped, and a warning naming them is logged.
    Measured: ``resolve_activation_layer('sigmoid')`` returns an
    ``Activation`` layer; ``resolve_activation_layer('mish')`` returns a
    ``Mish`` layer.

    :param activation_type: Either a key in ``ACTIVATION_REGISTRY`` or any
        string ``resolve_activation`` accepts.
    :type activation_type: str
    :param name: Layer name, applied on both paths.
    :type name: Optional[str]
    :param kwargs: Forwarded to :func:`create_activation_layer` for a registry
        key. Ignored for a plain Keras activation.
    :return: A built activation layer.
    :rtype: keras.layers.Layer
    :raises ValueError: If ``activation_type`` is neither a registry key nor a
        name the resolver recognises. The message then comes from
        ``keras.activations.get``, not from this factory.
    """
    if activation_type in ACTIVATION_REGISTRY:
        return create_activation_layer(activation_type, name=name, **kwargs)
    if kwargs:
        logger.warning(
            f"resolve_activation_layer('{activation_type}'): not a registry "
            f"key, so it builds keras.layers.Activation, which takes no "
            f"parameters. Ignoring {sorted(kwargs)}."
        )
    # DECISION plan-2026-12-09T143156-1f87a838/D-036
    # Resolve the name through the package's one resolver, then wrap the CALLABLE: do NOT
    # hand the bare string to keras.layers.Activation. Keras reads "leaky_relu" as its stock
    # float32-slope kernel (the repo's exact form is exact at float64, D-277) and refuses
    # "gelu_tanh", "gelu_approximate" and "gelu_pytorch_tanh" outright; the resolver gives
    # exact_leaky_relu, exact_gelu and gelu_tanh, which are registered and so survive a
    # .keras round trip. The result is still a plain keras.layers.Activation.
    return keras.layers.Activation(resolve_activation(activation_type), name=name)


# ---------------------------------------------------------------------

def create_activation_from_config(config: Dict[str, Any]) -> keras.layers.Layer:
    """
    Build an activation layer from a config dict.

    ``config['type']`` is the registry key. Every other entry is passed to
    :func:`create_activation_layer` as a keyword argument, so
    ``{'type': 'relu_k', 'k': 2}`` builds ``ReLUK(k=2)``. The dict is copied
    before ``'type'`` is popped, so the caller's dict is left alone.

    There is no ``name`` shortcut here. Put ``name`` in the dict like any
    other parameter.

    :param config: Dict with a ``'type'`` key plus that type's parameters.
    :type config: Dict[str, Any]
    :return: A built activation layer.
    :rtype: keras.layers.Layer
    :raises ValueError: If ``config`` is not a dict, has no ``'type'`` key, or
        :func:`create_activation_layer` rejects the rest.
    """
    if not isinstance(config, dict):
        raise ActivationArgumentTypeError(f"config must be a dictionary, got {type(config)}")

    if 'type' not in config:
        raise ActivationArgumentError("Configuration must include a 'type' key")

    config_copy = config.copy()
    activation_type = config_copy.pop('type')

    return create_activation_layer(activation_type, **config_copy)

# ---------------------------------------------------------------------
