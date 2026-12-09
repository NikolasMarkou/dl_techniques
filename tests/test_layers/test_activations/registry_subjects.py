"""Shared subject builder for the registry-wide tests of ``layers/activations``.

**Interface contract.** Import with ``from .registry_subjects import ...``.

* ``SUBJECT_IDS`` -- tuple of ids, one per layer the package registers: every key of
  ``ACTIVATION_REGISTRY`` as ``registry:<key>`` (read live, so a new key is picked up
  without an edit), every ``ProbabilityOutput`` type as ``prob:<type>`` and the one
  registered class that has no registry key as ``exact:ExactLeakyReLU``. The scheme is
  the one the golden harness uses.
* ``build_subject(subject_id, dtype=None, through_factory=True, **overrides)`` -- a NEW
  layer instance. ``dtype`` and ``overrides`` go to the constructor (for a ``registry:``
  subject through ``create_activation_layer``, or straight to the class when
  ``through_factory`` is False, which is what an argument-validation test needs because
  the factory re-raises every constructor error as a ``ValueError``; for a ``prob:``
  subject to ``ProbabilityOutput``). Raises ``KeyError`` for an unknown id.
* ``subject_class(subject_id)`` -- the class ``build_subject`` instantiates.
* ``sample_input(subject_id, shape=(4, 8))`` -- a deterministic float32 array.
* ``subject_params(test_name, ids=SUBJECT_IDS, variants=None)`` -- the ``pytest.param``
  list for a parametrized test. A subject (or ``subject|variant`` pair) listed in
  ``KNOWN_FAILURES[test_name]`` carries ``xfail(strict=True)``; a variant is a tuple
  element or a scalar and is passed to the test as the second argument.

**How the known-failure tables work.** Each entry is a subject that fails a test TODAY,
read from running that test at the commit named in the reason, not from an audit. The
reason ends in ``fixed in step <N>``, the step of ``plans/<plan>/plan.md`` that repairs
it. ``strict=True`` turns the fix into an XPASS failure, so the fixing step must delete
its entries in the same commit. ``test_every_known_failure_names_a_real_subject`` (in
``test_the_layer_contract_holds_for_every_activation.py``) fails when an entry outlives
its subject, since an xfail on a node that no longer exists is silent.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Type

import keras
import numpy as np
import pytest

from dl_techniques.layers.activations.exact_activations import ExactLeakyReLU
from dl_techniques.layers.activations.factory import (
    ACTIVATION_REGISTRY,
    create_activation_layer,
)
from dl_techniques.layers.activations.probability_output import ProbabilityOutput

#: Constructor arguments that a registry entry REQUIRES, by parameter name.
REQUIRED_ARGS: Dict[str, Any] = {"output_dim": 4, "min_value": -1.0}

#: Every ``ProbabilityOutput`` strategy (one per delegate class) and the
#: ``type_config`` it needs. ``routing`` infers its width from the input.
PROBABILITY_TYPES: Dict[str, Dict[str, Any]] = {
    "softmax": {},
    "ssmax": {},
    "sparsemax": {},
    "threshmax": {},
    "adaptive": {},
    "harmax": {},
    "routing": {},
    "hierarchical": {"output_dim": 4},
}

EXACT_ID = "exact:ExactLeakyReLU"

SUBJECT_IDS: Tuple[str, ...] = (
    tuple(f"registry:{key}" for key in sorted(ACTIVATION_REGISTRY))
    + tuple(f"prob:{kind}" for kind in PROBABILITY_TYPES)
    + (EXACT_ID,)
)

PROBABILITY_IDS: Tuple[str, ...] = tuple(f"prob:{kind}" for kind in PROBABILITY_TYPES)


def build_subject(
    subject_id: str,
    dtype: Optional[str] = None,
    through_factory: bool = True,
    **overrides: Any,
):
    """Return a new layer for ``subject_id`` (see the module contract)."""
    kind, _, name = subject_id.partition(":")
    kwargs = dict(overrides)
    if dtype is not None:
        kwargs["dtype"] = dtype
    if kind == "registry":
        info = ACTIVATION_REGISTRY[name]
        required = {
            param: REQUIRED_ARGS[param]
            for param in info["required_params"]
            if param not in kwargs
        }
        if not through_factory:
            return info["class"](**required, **kwargs)
        return create_activation_layer(name, **required, **kwargs)
    if kind == "prob":
        config = dict(PROBABILITY_TYPES[name])
        return ProbabilityOutput(probability_type=name, type_config=config, **kwargs)
    if subject_id == EXACT_ID:
        return ExactLeakyReLU(**kwargs)
    raise KeyError(subject_id)


def subject_class(subject_id: str) -> Type[keras.layers.Layer]:
    """The class ``build_subject`` instantiates for ``subject_id``."""
    kind, _, name = subject_id.partition(":")
    if kind == "registry":
        return ACTIVATION_REGISTRY[name]["class"]
    if kind == "prob":
        return ProbabilityOutput
    if subject_id == EXACT_ID:
        return ExactLeakyReLU
    raise KeyError(subject_id)


def constructor_parameters(subject_id: str) -> List[str]:
    """Named constructor parameters of the subject's class, ``self`` and ``**kwargs`` out."""
    signature = inspect.signature(subject_class(subject_id).__init__)
    return [
        name
        for name, parameter in signature.parameters.items()
        if name != "self"
        and parameter.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    ]


def sample_input(subject_id: str, shape: Sequence[int] = (4, 8)) -> np.ndarray:
    """A deterministic float32 normal sample, the same for every subject."""
    del subject_id  # the input is the same for all subjects by design
    return np.random.default_rng(0).normal(size=tuple(shape)).astype("float32")


# ---------------------------------------------------------------------
# Known failures, measured by running the tests at the commit in each reason
# ---------------------------------------------------------------------

#: Commit the tables were measured at: HEAD after step 1 of the plan, which adopts nothing
#: in the package, so the behaviour is that of db8ba9c61.
_MEASURED_AT = "586c48d73"

_MASK_DROPPED = "Keras drops the implicit mask and emits a UserWarning (no supports_masking)"
_MASK_DROPPED_SILENT = (
    "Keras mask-drop UserWarning raised as error; behind it (warning ignored) the (B, T) "
    "mask zeroes class entries of real rows when B == T == C, rows still sum to 1"
)
_MASK_AS_LOGITS = "InvalidArgumentError: the (B, T) timestep mask is read as a per-logit mask"
_MASK_RAISES = "ProbabilityOutput raises ValueError: probability_type cannot apply a mask"
_AXIS_NUMPY = "a numpy integer axis is rejected at construction"
_AXIS_BOOL = "a bool axis is rejected with ValueError, not TypeError (wrong class)"


def _reason(kind: str, step: int) -> str:
    return f"measured at {_MEASURED_AT}: {kind}; fixed in step {step}"


#: ``{test function name: {subject id or "subject|variant": reason}}``. Entries are
#: deleted by the step named in their reason. A ``prob:`` mask entry names step 7
#: (``ProbabilityOutput``), but the inner strategy layers also need their own
#: ``supports_masking`` (steps 6, 9, 11), so the entry goes with the LAST of them; the
#: strict xfail reports the first step where the subject really passes.
KNOWN_FAILURES: Dict[str, Dict[str, str]] = {
    "test_an_implicit_keras_mask_is_kept_without_a_warning": {
        "registry:adaptive_softmax": _reason(_MASK_DROPPED, 6),
        "registry:basis_function": _reason(_MASK_DROPPED, 10),
        "registry:differentiable_step": _reason(_MASK_DROPPED, 10),
        "registry:elu_plus_one": _reason(_MASK_DROPPED, 10),
        "registry:gelu": _reason(_MASK_DROPPED, 10),
        "registry:golu": _reason(_MASK_DROPPED, 10),
        "registry:hard_sigmoid": _reason(_MASK_DROPPED, 10),
        "registry:hard_swish": _reason(_MASK_DROPPED, 10),
        "registry:harmax": _reason(_MASK_DROPPED, 9),
        "registry:mish": _reason(_MASK_DROPPED, 10),
        "registry:monotonicity": _reason(_MASK_DROPPED, 13),
        "registry:relu_k": _reason(_MASK_DROPPED, 10),
        "registry:saturated_mish": _reason(_MASK_DROPPED, 10),
        "registry:scalable_softmax": _reason(_MASK_AS_LOGITS, 7),
        "registry:sigsoftmax": _reason(_MASK_DROPPED, 9),
        "registry:silu": _reason(_MASK_DROPPED, 10),
        "registry:sparsemax": _reason(_MASK_DROPPED, 9),
        "registry:squash": _reason(_MASK_DROPPED, 10),
        "registry:thresh_max": _reason(_MASK_DROPPED, 11),
        "registry:xatlu": _reason(_MASK_DROPPED, 10),
        "registry:xgelu": _reason(_MASK_DROPPED, 10),
        "registry:xsilu": _reason(_MASK_DROPPED, 10),
        "prob:softmax": _reason(_MASK_AS_LOGITS, 7),
        "prob:ssmax": _reason(_MASK_AS_LOGITS, 7),
        "prob:sparsemax": _reason(_MASK_RAISES, 7),
        "prob:threshmax": _reason(_MASK_RAISES, 7),
        "prob:adaptive": _reason(_MASK_RAISES, 7),
        "prob:harmax": _reason(_MASK_RAISES, 7),
        "prob:routing": _reason(_MASK_RAISES, 7),
        "prob:hierarchical": _reason(_MASK_RAISES, 7),
    },
    "test_probability_output_rows_sum_to_one_on_a_masked_input": {
        "prob:softmax|2x6x8": _reason(_MASK_AS_LOGITS, 7),
        "prob:softmax|8x8x8": _reason(_MASK_DROPPED_SILENT, 7),
        "prob:ssmax|2x6x8": _reason(_MASK_AS_LOGITS, 7),
        "prob:ssmax|8x8x8": _reason(_MASK_DROPPED_SILENT, 7),
        "prob:sparsemax|2x6x8": _reason(_MASK_RAISES, 7),
        "prob:sparsemax|8x8x8": _reason(_MASK_RAISES, 7),
        "prob:threshmax|2x6x8": _reason(_MASK_RAISES, 7),
        "prob:threshmax|8x8x8": _reason(_MASK_RAISES, 7),
        "prob:adaptive|2x6x8": _reason(_MASK_RAISES, 7),
        "prob:adaptive|8x8x8": _reason(_MASK_RAISES, 7),
        "prob:harmax|2x6x8": _reason(_MASK_RAISES, 7),
        "prob:harmax|8x8x8": _reason(_MASK_RAISES, 7),
        "prob:routing|2x6x8": _reason(_MASK_RAISES, 7),
        "prob:routing|8x8x8": _reason(_MASK_RAISES, 7),
        "prob:hierarchical|2x6x8": _reason(_MASK_RAISES, 7),
        "prob:hierarchical|8x8x8": _reason(_MASK_RAISES, 7),
    },
    "test_a_numpy_integer_axis_is_accepted": {
        "registry:differentiable_step": _reason(_AXIS_NUMPY, 11),
        "registry:harmax": _reason(_AXIS_NUMPY, 9),
        "registry:monotonicity": _reason(_AXIS_NUMPY, 13),
        "registry:sigsoftmax": _reason(_AXIS_NUMPY, 9),
        "registry:sparsemax": _reason(_AXIS_NUMPY, 9),
        "registry:squash": _reason(_AXIS_NUMPY, 10),
        "registry:thresh_max": _reason(_AXIS_NUMPY, 11),
    },
    "test_a_bool_axis_is_rejected": {
        "registry:harmax|True": _reason(_AXIS_BOOL, 9),
        "registry:harmax|False": _reason(_AXIS_BOOL, 9),
        "registry:hierarchical_routing|True": _reason(_AXIS_BOOL, 14),
        "registry:hierarchical_routing|False": _reason(_AXIS_BOOL, 14),
        "registry:monotonicity|True": _reason(_AXIS_BOOL, 13),
        "registry:monotonicity|False": _reason(_AXIS_BOOL, 13),
        "registry:routing_probabilities|True": _reason(_AXIS_BOOL, 14),
        "registry:routing_probabilities|False": _reason(_AXIS_BOOL, 14),
        "registry:scalable_softmax|True": _reason(_AXIS_BOOL, 14),
        "registry:scalable_softmax|False": _reason(_AXIS_BOOL, 14),
        "registry:sigsoftmax|True": _reason(_AXIS_BOOL, 9),
        "registry:sigsoftmax|False": _reason(_AXIS_BOOL, 9),
        "registry:sparsemax|True": _reason(_AXIS_BOOL, 9),
        "registry:sparsemax|False": _reason(_AXIS_BOOL, 9),
        "registry:squash|True": _reason(_AXIS_BOOL, 10),
        "registry:squash|False": _reason(_AXIS_BOOL, 10),
        "registry:thresh_max|True": _reason(_AXIS_BOOL, 11),
        "registry:thresh_max|False": _reason(_AXIS_BOOL, 11),
    },
}


def known_failure(test_name: str, key: str) -> Optional[str]:
    """The reason ``key`` is a known failure of ``test_name``, or ``None``."""
    return KNOWN_FAILURES.get(test_name, {}).get(key)


def subject_params(
    test_name: str,
    ids: Iterable[str] = SUBJECT_IDS,
    variants: Optional[Iterable[Any]] = None,
) -> List[Any]:
    """``pytest.param`` list for ``test_name``, known failures marked strict xfail."""
    params = []
    for subject_id in ids:
        for variant in [None] if variants is None else list(variants):
            key = subject_id if variant is None else f"{subject_id}|{_variant_id(variant)}"
            reason = known_failure(test_name, key)
            marks = (
                [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
            )
            values = (subject_id,) if variant is None else (subject_id, variant)
            params.append(pytest.param(*values, id=key, marks=marks))
    return params


def _variant_id(variant: Any) -> str:
    if isinstance(variant, tuple):
        return "x".join(str(part) for part in variant)
    return str(variant)
