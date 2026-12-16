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
  list for a parametrized test, one per subject; a variant is a tuple element or a scalar
  and is passed to the test as the second argument. ``test_name`` is the calling test's
  name, kept so every call site reads the same.
* ``masked_embedding(batch=2, steps=6, features=8)`` -- ``(ids, output)`` of an
  ``Embedding(mask_zero=True)`` (vocabulary 40, ids seeded 3, weights seeded 5): ``ids`` is
  an int array ``(batch, steps)`` whose even rows are padded with 0 from ``steps // 2`` on;
  ``output`` is ``(batch, steps, features)`` float32 with the ``(batch, steps)`` Keras mask
  attached (``_keras_mask``). Deterministic. Nothing is validated; callers pass ``steps >= 2``
  so that the padding is non-empty.

**History.** Step 2 of plan-2026-12-09T143156-1f87a838 wrote the registry-wide tests
first, with a table of strict ``xfail`` entries measured at that commit (71 of them), each
deleted by the step that fixed its subject. Step 14 deleted the last six, so the table
and its marks are gone: every subject passes every test below it.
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
    "sigsoftmax": {},
    "square_root_simplex": {},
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
    """Named constructor parameters of the subject's class, ``self`` and ``**kwargs`` out.

    Read off the first ``__init__`` along the MRO that is not ``keras.layers.Layer``'s
    own. A class that defines none inherits Keras's, whose named parameters
    (``activity_regularizer``, ``autocast``) are not the subject's arguments, so it has
    none (``HardSigmoid`` and ``HardSwish`` since they lost their sub-layer);
    ``ExactLeakyReLU`` reads ``keras.layers.LeakyReLU``'s ``negative_slope``.
    """
    owner = None
    for c in subject_class(subject_id).__mro__:
        if c is keras.layers.Layer:
            break
        if "__init__" in vars(c):
            owner = c
            break
    if owner is None:
        return []
    signature = inspect.signature(owner.__init__)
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


def subject_params(
    test_name: str,
    ids: Iterable[str] = SUBJECT_IDS,
    variants: Optional[Iterable[Any]] = None,
) -> List[Any]:
    """``pytest.param`` list for ``test_name``: one per subject (and variant).

    Every subject passes every cross-cutting test, so nothing is marked (see the module
    docstring, History).
    """
    del test_name
    params = []
    for subject_id in ids:
        for variant in [None] if variants is None else list(variants):
            key = subject_id if variant is None else f"{subject_id}|{_variant_id(variant)}"
            values = (subject_id,) if variant is None else (subject_id, variant)
            params.append(pytest.param(*values, id=key))
    return params


def masked_embedding(batch: int = 2, steps: int = 6, features: int = 8):
    """An ``Embedding(mask_zero=True)`` output with real padding in every other row.

    Returns ``(ids, output)``; see the module docstring for the contract.
    """
    rng = np.random.default_rng(3)
    ids = rng.integers(1, 40, size=(batch, steps))
    ids[::2, steps // 2:] = 0
    embedding = keras.layers.Embedding(
        40,
        features,
        mask_zero=True,
        embeddings_initializer=keras.initializers.RandomNormal(0.0, 1.0, seed=5),
    )
    return ids, embedding(ids)


def _variant_id(variant: Any) -> str:
    if isinstance(variant, tuple):
        return "x".join(str(part) for part in variant)
    return str(variant)
