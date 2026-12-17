"""
A Factory Method design pattern providing a single, centralized entry point for
creating the clustering / mixture layers in this sub-package
(`RBFLayer`, `KMeansLayer`, `GMMLayer`, `MeanShiftLayer`, `EMeansLayer`). By abstracting the instantiation logic,
it decouples client code from the concrete layer implementations and enables
configuration-driven model construction, mirroring the `attention/`, `norms/`,
and `ffn/` factories.

Architectural Overview:
The factory operates on a registry-based design (`MIXTURE_REGISTRY`). This
registry maps a simple string identifier (the `mixture_type`) to the
corresponding Keras Layer class and its associated metadata (required
parameters, optional parameters with defaults, description, use case).

When called, the factory:
1.  **Validates** the requested `mixture_type` and ensures all required
    hyperparameters are present in ``**kwargs`` (centralized validation).
2.  **Retrieves** the Keras Layer class associated with the type.
3.  **Filters** unknown kwargs so per-type optional params never leak into the
    wrong constructor, then **instantiates** the class.

Supported layers:
-   ``rbf``    — :class:`RBFLayer`, a Radial Basis Function layer with learnable
    centers and a repulsion mechanism that keeps centers separated.
-   ``kmeans`` — :class:`KMeansLayer`, a differentiable soft K-means assignment
    layer with online centroid updates.
-   ``gmm``    — :class:`GMMLayer`, a differentiable Gaussian Mixture layer
    producing soft component responsibilities with an isometric regularizer.
-   ``mean_shift`` — :class:`MeanShiftLayer`, a differentiable mean-shift layer
    that moves every point of a set toward its mode (no required parameters).
-   ``emeans``: :class:`EMeansLayer`, hard-assignment mini-batch k-means with
    exponential moving averages of the cluster statistics and cluster revival.

References:
-   Gamma, E., Helm, R., Johnson, R., & Vlissides, J. (1994). Design
    Patterns: Elements of Reusable Object-Oriented Software. Addison-Wesley.
"""

import copy
import keras
from typing import Dict, Any, Literal, Optional, Sequence, get_args

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from ...utils.logger import logger

from .radial_basis_function import RBFLayer
from .kmeans import KMeansLayer
from .gmm import GMMLayer
from .mean_shift import MeanShiftLayer
from .emeans import EMeansLayer

# ---------------------------------------------------------------------
# Type definition for mixture types
# ---------------------------------------------------------------------

MixtureType = Literal[
    'rbf',
    'kmeans',
    'gmm',
    'mean_shift',
    'emeans',
]

# DECISION plan-2026-07-21T080009-845927c7/D-005: generic keras.layers.Layer constructor
# kwargs that every mixture class accepts and forwards via **kwargs. The per-type
# registry (below) only lists layer-specific params, so without this allowlist
# create_mixture_layer's valid_param_names filter would SILENTLY strip these
# (e.g. dtype='mixed_float16' dropped, layer built as float32, no warning). Mirrors
# norms/factory.py:_KERAS_BASE_PARAMS, the established fix for this exact drop.
_KERAS_BASE_PARAMS = frozenset({'name', 'dtype', 'trainable', 'activity_regularizer', 'autocast'})

# ---------------------------------------------------------------------
# Mixture layer registry mapping types to classes and parameter info
# ---------------------------------------------------------------------


class _FrozenDict(dict):
    """A ``dict`` that refuses every mutation.

    The registry is a module global that is exported in ``__all__``. Pre-fix,
    ``MIXTURE_REGISTRY['gmm']['optional_params']['temperature'] = 999.0`` silently
    re-defaulted every subsequent ``create_mixture_layer('gmm', ...)`` in the process
    (measured: 999.0). D-010 closed that hole for ``get_mixture_info()`` only.

    A real ``dict`` subclass rather than ``types.MappingProxyType``, for two reasons:
    the repo-wide drift guard asserts ``isinstance(optional_params, dict)``, and
    ``copy.deepcopy`` of a mappingproxy raises ``TypeError``, which would break
    ``get_mixture_info()``. ``__deepcopy__`` returns PLAIN containers, so the copy a
    caller receives is an ordinary dict they may edit.
    """

    __slots__ = ()

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            f"{type(self).__name__} is read-only: the mixture registry is a module "
            f"global, and editing it would change every layer built afterwards in the "
            f"process. Call get_mixture_info() for a copy you may edit."
        )

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _refuse

    def __deepcopy__(self, memo: Dict[int, Any]) -> Dict[str, Any]:
        return copy.deepcopy(dict(self), memo)

    def __copy__(self) -> Dict[str, Any]:
        return dict(self)


class _FrozenList(list):
    """A ``list`` that refuses every mutation; the registry's ``required_params``."""

    __slots__ = ()

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            f"{type(self).__name__} is read-only: the mixture registry is a module "
            f"global, and editing it would change every layer built afterwards in the "
            f"process. Call get_mixture_info() for a copy you may edit."
        )

    __setitem__ = __delitem__ = _refuse
    append = extend = insert = pop = remove = clear = sort = reverse = _refuse
    __iadd__ = __imul__ = _refuse

    def __deepcopy__(self, memo: Dict[int, Any]) -> list:
        return copy.deepcopy(list(self), memo)

    def __copy__(self) -> list:
        return list(self)


def _freeze(value: Any) -> Any:
    """Return ``value`` with every dict and list inside it replaced by a read-only one.

    Classes and scalars are returned unchanged, so ``info['gmm']['class'] is GMMLayer``
    still holds through a deep copy.

    :param value: The structure to freeze.
    :type value: Any
    :return: The frozen structure.
    :rtype: Any
    """
    if isinstance(value, dict):
        return _FrozenDict({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return _FrozenList([_freeze(item) for item in value])
    return value


MIXTURE_REGISTRY: Dict[str, Dict[str, Any]] = _freeze({
    'rbf': {
        'class': RBFLayer,
        'description': 'Radial Basis Function layer with learnable centers and inter-center repulsion',
        'required_params': ['units'],
        'optional_params': {
            # Mirrors RBFLayer.__init__ exactly: None means "resolve to 1/feature_dim
            # in build()" (D-001). Restoring a concrete 1.0 here reds
            # test_factory_registry_drift.py -- and would be wrong regardless, since
            # this registry advertises constructor defaults, not resolved values.
            'gamma_init': None,
            'repulsion_strength': 0.1,
            'min_distance': 1.0,
            'center_initializer': 'uniform',
            'center_constraint': None,
            'trainable_gamma': True,
            'safety_margin': 0.2,
            'center_regularizer': None,
            'gamma_regularizer': None,
            # Must mirror RBFLayer.__init__'s default exactly. Omitting it here would
            # make create_mixture_layer's valid_param_names filter SILENTLY DROP a
            # caller-supplied output_mode (test_factory_registry_drift.py also reds).
            'output_mode': 'basis',
        },
        'use_case': 'Localized RBF feature responses; soft prototype / kernel-based representations',
    },
    'kmeans': {
        'class': KMeansLayer,
        'description': 'Differentiable soft K-means layer with online centroid updates and repulsion',
        'required_params': ['n_clusters'],
        'optional_params': {
            'temperature': 0.1,
            'momentum': 0.9,
            'centroid_lr': 0.1,
            'repulsion_strength': 0.1,
            'min_distance': 1.0,
            'output_mode': 'assignments',
            'cluster_axis': -1,
            'centroid_initializer': 'orthonormal',
            'centroid_regularizer': None,
            'random_seed': None,
        },
        'use_case': 'Soft cluster assignments / learned codebooks as a differentiable layer',
    },
    'gmm': {
        'class': GMMLayer,
        'description': 'Differentiable Gaussian Mixture layer with soft responsibilities and isometric regularizer',
        'required_params': ['n_components'],
        'optional_params': {
            'temperature': 1.0,
            'isometric_regularizer_strength': 0.01,
            'variance_floor': 1e-3,
            'output_mode': 'assignments',
            'cluster_axis': -1,
            'mean_initializer': 'orthonormal',
            'log_variance_initializer': 'zeros',
            'mean_regularizer': None,
            'random_seed': None,
            'covariance_type': 'diagonal',
            'covariance_rank': 1,
            'factor_initializer': 'glorot_uniform',
            'mixture_parameterization': 'softmax',
            'mixture_coordinate_radius': 2.0,
        },
        'use_case': 'Soft probabilistic mixture assignments with learnable per-component variances',
    },
    'mean_shift': {
        'class': MeanShiftLayer,
        'description': 'Differentiable mean-shift layer that moves every point of a set toward its density mode',
        'required_params': [],
        'optional_params': {
            'num_steps': 5,
            'bandwidth': 1.0,
            'learnable_bandwidth': True,
            'blurring': True,
            'step_size': 1.0,
            'kernel': 'gaussian',
            'use_projection': False,
            'projection_dim': None,
            'return_affinity': False,
        },
        'use_case': 'Mode seeking and soft clustering of a point set inside a network; read labels out with assign_clusters',
    },
    'emeans': {
        'class': EMeansLayer,
        'description': 'Mini-batch k-means with exponential moving averages of the cluster statistics and cluster revival',
        'required_params': ['n_clusters', 'alpha0', 'total_steps'],
        'optional_params': {
            'unused_threshold': None,
            'spherical': False,
            'assignment_block': 4096,
            'output_mode': 'assignments',
            'cluster_axis': -1,
            'centroid_initializer': 'orthonormal',
            'random_seed': None,
        },
        'use_case': 'Hard cluster labels, one-hot assignments or nearest centroids from codebooks fitted online; no gradient to the input',
    },
})


def _check_registry_literal_consistency(
        literal_types: Sequence[str],
        registry_keys: Sequence[str],
) -> None:
    """
    Assert that the ``MixtureType`` Literal and ``MIXTURE_REGISTRY`` name the
    same set of mixture types.

    :param literal_types: The values of the ``MixtureType`` Literal.
    :type literal_types: Sequence[str]
    :param registry_keys: The keys of ``MIXTURE_REGISTRY``.
    :type registry_keys: Sequence[str]
    :raises RuntimeError: If either side names a type the other does not.
    """
    # DECISION plan-2026-08-26T061816-c515641a/D-011: this must RAISE, and it must
    # raise a real exception rather than use `assert`. INVARIANT: the Literal and the
    # registry are two hand-maintained spellings of one set; a type added to one and
    # not the other is a silent hole (an unregistered Literal value type-checks and
    # then fails at runtime; an unliteralled registry key works but is invisible to
    # every caller reading the type). CONSEQUENCE of downgrading it to `assert`: it is
    # stripped by `python -O`, i.e. absent in exactly the optimized deployment where a
    # silent hole costs the most. Downgrading it to a warning is no better -- nothing
    # reads factory warnings at import time.
    only_in_literal = sorted(set(literal_types) - set(registry_keys))
    only_in_registry = sorted(set(registry_keys) - set(literal_types))
    if only_in_literal or only_in_registry:
        raise RuntimeError(
            f"MixtureType Literal and MIXTURE_REGISTRY disagree. "
            f"In the Literal but not the registry: {only_in_literal}. "
            f"In the registry but not the Literal: {only_in_registry}."
        )


_check_registry_literal_consistency(get_args(MixtureType), tuple(MIXTURE_REGISTRY.keys()))


# ---------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------

def get_mixture_info() -> Dict[str, Dict[str, Any]]:
    """
    Get comprehensive information about all available mixture layer types.

    The returned structure is a deep copy: mutating it -- including its nested
    ``optional_params`` dict -- cannot reach ``MIXTURE_REGISTRY``. The layer
    classes under ``'class'`` are returned by identity, not cloned.

    :return: Dict containing information about each mixture type, including
        description, required_params, optional_params, and use_case.
    :rtype: Dict[str, Dict[str, Any]]
    """
    # DECISION plan-2026-08-26T061816-c515641a/D-010: deepcopy, never `.copy()`.
    # INVARIANT: a caller holding the result of this function cannot mutate the
    # module-global registry. A shallow copy duplicates only the outer dict, so
    # `info['gmm']['optional_params']` stayed the SAME object -- measured: one
    # assignment re-defaulted `temperature` to 999.0 for every subsequent
    # create_mixture_layer call in the process, and leaked across pytest cases.
    # CONSEQUENCE of "optimizing" this back to a shallow copy: that silent
    # process-wide corruption returns. deepcopy is safe on this structure because
    # `copy.deepcopy` returns classes by identity (measured: the copied
    # `info['gmm']['class'] is GMMLayer`), which `create_mixture_from_config` and
    # Keras serializable registration both depend on.
    return copy.deepcopy(MIXTURE_REGISTRY)


def validate_mixture_config(mixture_type: str, **kwargs: Any) -> None:
    """
    Validate mixture layer configuration parameters.

    The factory's validation is the LAYER's validation: after the four structural
    checks below, the keywords are filtered to the ones this type accepts and handed to
    ``cls.validate_config``, the classmethod each layer exposes and its own
    ``__init__`` calls. There is therefore one rule per parameter, not two, and the
    constructor and the factory cannot disagree about what is legal.

    :param mixture_type: Type of mixture layer to validate. Must be a string; it exists
        to reject an unknown or non-string type, so it is typed as ``str`` rather than
        as ``MixtureType``.
    :type mixture_type: str
    :param kwargs: Parameters to validate. Keys this type does not accept are IGNORED
        here (D-009: the factory warns and drops them in ``create_mixture_layer``), so
        a keyword belonging to another type is not an error.
    :raises ValueError: If ``mixture_type`` is not a string or not a known type, a
        required parameter is missing, ``output_mode`` is not in the type's own
        ``VALID_OUTPUT_MODES``, or any accepted parameter is invalid.
    """
    if not isinstance(mixture_type, str):
        raise ValueError(
            f"mixture_type must be a string, got "
            f"{type(mixture_type).__name__} ({mixture_type!r}). "
            f"Available types: {sorted(MIXTURE_REGISTRY.keys())}"
        )

    if mixture_type not in MIXTURE_REGISTRY:
        available_types = sorted(list(MIXTURE_REGISTRY.keys()))
        raise ValueError(
            f"Unknown mixture type '{mixture_type}'. "
            f"Available types: {available_types}"
        )

    mixture_info = MIXTURE_REGISTRY[mixture_type]
    required_params = mixture_info['required_params']

    missing_params = [param for param in required_params if param not in kwargs]
    if missing_params:
        raise ValueError(
            f"Required parameters missing for {mixture_type}: {missing_params}. "
            f"Required: {required_params}"
        )

    mixture_class = mixture_info['class']

    # Validate output_mode. DECISION plan-2026-07-20T160907-7de371a1/D-003: the legal
    # value set is per-mixture_type, NOT shared. RBFLayer reuses the kwarg NAME for
    # house-style consistency but has a disjoint vocabulary ('basis'/'normalized'), as
    # it has no reconstruction-mode analogue to 'mixture'. Do NOT collapse this back to
    # a single shared literal set: that would make the factory REJECT RBF's own legal
    # values with an error naming {'assignments','mixture'}. Do NOT generalize it into
    # MIXTURE_REGISTRY either -- the registry carries no validation-type metadata, so
    # that is schema design, explicitly cut from that plan's scope (F15).
    #
    # DECISION plan-2026-08-26T061816-c515641a/D-012 (AMENDMENT to D-003 above): each layer
    # declares its own `VALID_OUTPUT_MODES` frozenset and the factory reads it off
    # `mixture_info['class']`, so there is no `if mixture_type == 'rbf'` branch here.
    # D-003's invariant is UNCHANGED and now holds by construction: the sets stay SEPARATE,
    # one per owning class, and no union is ever formed. CONSEQUENCE of later hoisting them
    # onto a shared base class or a single Literal: the factory would again reject RBF's own
    # legal 'basis'/'normalized' with an error naming {'assignments','mixture'} -- the exact
    # regression D-003 exists to prevent.
    #
    # This check runs BEFORE the keyword filter below on purpose: `output_mode` is not in
    # MeanShiftLayer's accepted set, so filtering first would turn a deliberate refusal
    # into a silent drop.
    if 'output_mode' in kwargs and kwargs['output_mode'] is not None:
        valid_modes = mixture_class.VALID_OUTPUT_MODES
        if kwargs['output_mode'] not in valid_modes:
            raise ValueError(
                f"output_mode must be one of {sorted(valid_modes)}, "
                f"got '{kwargs['output_mode']}'"
                + (
                    f". {mixture_type} accepts no output_mode at all (its legal set is "
                    f"empty); drop the argument."
                    if not valid_modes else ""
                )
            )

    accepted = (
        set(required_params)
        | set(mixture_info['optional_params'].keys())
        | _KERAS_BASE_PARAMS
    )
    filtered = {key: value for key, value in kwargs.items() if key in accepted}

    mixture_class.validate_config(**filtered)


def create_mixture_layer(
        mixture_type: MixtureType,
        name: Optional[str] = None,
        **kwargs: Any
) -> keras.layers.Layer:
    """
    Factory function for creating mixture layers with a unified interface.

    This function provides a centralized way to create any mixture layer
    supported by this sub-package, with parameter validation, unknown-kwarg
    filtering, and consistent error handling.

    :param mixture_type: Type of mixture layer to create. See ``MixtureType``
        for all supported types ('rbf', 'kmeans', 'gmm', 'mean_shift', 'emeans').
    :type mixture_type: MixtureType
    :param name: Optional name for the layer.
    :type name: Optional[str]
    :param kwargs: Parameters specific to the mixture type. See the individual
        layer documentation for parameter details. A keyword this type does not
        accept is logged as a warning and dropped (D-009).
    :return: Configured mixture layer instance.
    :rtype: keras.layers.Layer
    :raises ValueError: If ``mixture_type`` is not a string or not a known type, a
        required parameter is missing, or any accepted parameter is invalid. Every
        ``TypeError`` / ``ValueError`` raised underneath is re-raised as a
        ``ValueError`` carrying the type, the required and provided parameters and the
        original message.
    """
    try:
        validate_mixture_config(mixture_type, **kwargs)

        mixture_info = MIXTURE_REGISTRY[mixture_type]
        mixture_class = mixture_info['class']

        # Get all valid parameter names for this mixture_type. Union in the generic
        # keras.layers.Layer kwargs (_KERAS_BASE_PARAMS, D-005) so they are forwarded to
        # the layer instead of being silently dropped by the final_params filter below.
        valid_param_names = (
            set(mixture_info['required_params'])
            | set(mixture_info['optional_params'].keys())
            | _KERAS_BASE_PARAMS
        )

        # Defaults first, then user overrides.
        params: Dict[str, Any] = {}
        params.update(mixture_info['optional_params'])
        params.update(kwargs)

        # Filter out any unknown parameters to avoid "Unrecognized keyword arguments" error
        final_params = {key: val for key, val in params.items() if key in valid_param_names}

        # DECISION plan-2026-08-26T061816-c515641a/D-009: WARN on the dropped keys --
        # never raise. INVARIANT: this factory is NON-STRICT by a deliberate cross-plan
        # decision recorded at `plans/SYSTEM.md:185,253` -- a sibling factory was hardened
        # only after a real bug was MEASURED at its call sites, and none was for `mixtures`.
        # CONSEQUENCE of converting this to a raise (under any name -- `strict=`, a marker
        # constant, a config flag): a previously-working caller starts failing for a kwarg
        # that has always been inert, and the SYSTEM.md decision is silently reversed. The
        # silence was the whole defect; the drop is intended.
        dropped_keys = sorted(set(kwargs) - valid_param_names)
        if dropped_keys:
            logger.warning(
                f"create_mixture_layer('{mixture_type}') is DROPPING unknown parameter(s) "
                f"{dropped_keys} -- they will have no effect (check for a typo). "
                f"Accepted parameters for '{mixture_type}': {sorted(valid_param_names)}."
            )

        if name is not None:
            final_params['name'] = name

        for param_name, param_value in sorted(final_params.items()):
            logger.debug(f"  {param_name}: {param_value!r}")

        mixture_layer = mixture_class(**final_params)

        logger.info(f"Created {mixture_type} mixture layer: {mixture_layer.name}")
        return mixture_layer

    except (TypeError, ValueError) as e:
        # `mixture_type` may be unhashable (a list from a config file); the wrapper must
        # not re-raise a TypeError of its own while building the message.
        mixture_info = (
            MIXTURE_REGISTRY.get(mixture_type) if isinstance(mixture_type, str) else None
        )
        if mixture_info:
            required_params = mixture_info.get('required_params', [])
            provided_params = list(kwargs.keys())
            class_name = mixture_info.get('class', type(None)).__name__
            error_msg = (
                f"Failed to create {mixture_type} mixture layer ({class_name}). "
                f"Required parameters: {required_params}. "
                f"Provided parameters: {provided_params}. "
                f"Check parameter compatibility and types. "
                f"Use get_mixture_info() for detailed parameter information. "
                f"Original error: {e}"
            )
        else:
            error_msg = (
                f"Failed to create mixture layer. Unknown mixture type "
                f"'{mixture_type}'. Original error: {e}"
            )

        # No logger.error before the re-raise: log-and-raise prints every handled
        # failure twice, once through the logger and once through the traceback.
        raise ValueError(error_msg) from e


def create_mixture_from_config(config: Dict[str, Any]) -> keras.layers.Layer:
    """
    Create a mixture layer from a configuration dictionary.

    :param config: Configuration dictionary containing a 'type' key and parameters.
    :type config: Dict[str, Any]
    :return: Configured mixture layer instance.
    :rtype: keras.layers.Layer
    :raises ValueError: If 'type' key is missing from config.
    """
    if not isinstance(config, dict):
        raise ValueError(f"config must be a dictionary, got {type(config)}")

    if 'type' not in config:
        raise ValueError("Configuration must include 'type' key")

    config_copy = config.copy()
    mixture_type = config_copy.pop('type')

    logger.debug(
        f"Creating mixture from config - type: {mixture_type}, "
        f"params: {list(config_copy.keys())}"
    )

    return create_mixture_layer(mixture_type, **config_copy)

# ---------------------------------------------------------------------
