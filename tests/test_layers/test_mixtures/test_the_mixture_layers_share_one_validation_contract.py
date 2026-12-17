"""Single-claim guard: the five mixture layers share ONE argument-validation contract.

Before the fix each layer validated its own way, and the factory validated a fourth
way on top (B-12):

* ``KMeansLayer(4, temperature=float('nan'))`` -- accepted.
* ``RBFLayer(4, gamma_init=float('nan'))`` -- accepted.
* ``GMMLayer(4, isometric_regularizer_strength=float('nan'))`` -- accepted.
* ``KMeansLayer(4, temperature=True)`` -- accepted (a bool as a scale).
* ``KMeansLayer(4, temperature=np.float32(0.5))`` -- refused ("must be positive, got
  0.5"), although it is a perfectly good float.
* ``RBFLayer(2.5)`` -- accepted, then failed at ``build()``.
* ``KMeansLayer(np.int64(4))`` -- refused, while ``RBFLayer(np.int64(4))`` was accepted.

The contract now is: ``bool`` is refused for every numeric argument, any
``numbers.Integral`` / ``numbers.Real`` is accepted and coerced to a builtin ``int`` /
``float``, and NaN and infinity are refused.
"""

import numpy as np
import pytest

from dl_techniques.layers.mixtures import (
    GMMLayer,
    KMeansLayer,
    MeanShiftLayer,
    RBFLayer,
)
from dl_techniques.layers.mixtures.emeans import EMeansLayer

# The three arguments EMeansLayer requires.
EMEANS_REQUIRED = {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10}


def _emeans_base(param):
    """The required EMeansLayer kwargs, without ``param`` itself."""
    return {key: value for key, value in EMEANS_REQUIRED.items() if key != param}


# (layer class, minimal required kwargs, {param: bad value})
NUMERIC_REFUSALS = [
    (KMeansLayer, {"n_clusters": 4}, "temperature", float("nan")),
    (KMeansLayer, {"n_clusters": 4}, "temperature", True),
    (KMeansLayer, {"n_clusters": 4}, "momentum", float("nan")),
    (KMeansLayer, {"n_clusters": 4}, "momentum", float("inf")),
    (KMeansLayer, {"n_clusters": 4}, "centroid_lr", float("nan")),
    (KMeansLayer, {"n_clusters": 4}, "repulsion_strength", float("inf")),
    (KMeansLayer, {"n_clusters": 4}, "min_distance", True),
    (GMMLayer, {"n_components": 4}, "temperature", float("nan")),
    (GMMLayer, {"n_components": 4}, "isometric_regularizer_strength", float("nan")),
    (GMMLayer, {"n_components": 4}, "variance_floor", float("inf")),
    (GMMLayer, {"n_components": 4}, "variance_floor", True),
    (GMMLayer, {"n_components": 4}, "covariance_rank", 2.5),
    (RBFLayer, {"units": 4}, "gamma_init", float("nan")),
    (RBFLayer, {"units": 4}, "gamma_init", True),
    (RBFLayer, {"units": 4}, "repulsion_strength", float("nan")),
    (RBFLayer, {"units": 4}, "safety_margin", float("inf")),
    (RBFLayer, {"units": 4}, "min_distance", True),
    (MeanShiftLayer, {}, "bandwidth", float("nan")),
    (MeanShiftLayer, {}, "bandwidth", True),
    (MeanShiftLayer, {}, "step_size", float("nan")),
    (MeanShiftLayer, {}, "step_size", float("inf")),
    (MeanShiftLayer, {}, "num_steps", 2.5),
] + [
    (EMeansLayer, _emeans_base(param), param, value)
    for param, value in (
        ("alpha0", float("nan")),
        ("alpha0", float("inf")),
        ("alpha0", True),
        ("unused_threshold", float("nan")),
        ("unused_threshold", float("inf")),
        ("unused_threshold", True),
        ("n_clusters", 2.5),
        ("total_steps", 2.5),
        ("total_steps", True),
        ("assignment_block", 2.5),
        ("assignment_block", True),
        ("random_seed", 2.5),
        ("random_seed", True),
    )
]


@pytest.mark.parametrize(
    "cls,base,param,value", NUMERIC_REFUSALS,
    ids=[f"{cls.__name__}.{param}.{value!r}" for cls, _, param, value in NUMERIC_REFUSALS],
)
def test_a_bool_a_non_finite_number_and_a_float_count_are_refused(cls, base, param, value):
    with pytest.raises(ValueError):
        cls(**base, **{param: value})


# (layer class, minimal kwargs that do NOT include the param, param, numpy value, type)
NUMPY_ACCEPTED = [
    (KMeansLayer, {}, "n_clusters", np.int64(4), int),
    (KMeansLayer, {"n_clusters": 4}, "temperature", np.float32(0.5), float),
    (KMeansLayer, {"n_clusters": 4}, "momentum", np.float64(0.5), float),
    (GMMLayer, {}, "n_components", np.int32(4), int),
    (GMMLayer, {"n_components": 4}, "temperature", np.float32(2.0), float),
    (GMMLayer, {"n_components": 4}, "covariance_rank", np.int64(2), int),
    (RBFLayer, {}, "units", np.int64(4), int),
    (RBFLayer, {"units": 4}, "repulsion_strength", np.float32(0.2), float),
    (MeanShiftLayer, {}, "num_steps", np.int64(3), int),
    (MeanShiftLayer, {}, "bandwidth", np.float32(2.0), float),
] + [
    (EMeansLayer, _emeans_base(param), param, value, expected_type)
    for param, value, expected_type in (
        ("n_clusters", np.int64(4), int),
        ("alpha0", np.float32(0.25), float),
        ("total_steps", np.int32(7), int),
        ("unused_threshold", np.float32(0.2), float),
        ("assignment_block", np.int64(8), int),
        ("random_seed", np.int64(3), int),
    )
]


@pytest.mark.parametrize(
    "cls,base,param,value,expected_type", NUMPY_ACCEPTED,
    ids=[f"{cls.__name__}.{param}" for cls, _, param, _, _ in NUMPY_ACCEPTED],
)
def test_a_numpy_number_is_accepted_and_coerced(cls, base, param, value, expected_type):
    layer = cls(**base, **{param: value})
    stored = getattr(layer, param)
    assert type(stored) is expected_type, (
        f"{cls.__name__}.{param} stored a {type(stored).__name__}; a numpy value must "
        f"be coerced so get_config() stays JSON-safe"
    )


def test_a_float_count_is_refused_everywhere():
    """RBF used to accept ``units=2.5`` and fail at build(); now it fails at once."""
    for cls, kwargs in (
        (KMeansLayer, {"n_clusters": 2.5}),
        (GMMLayer, {"n_components": 2.5}),
        (RBFLayer, {"units": 2.5}),
        (MeanShiftLayer, {"num_steps": 2.5}),
        (EMeansLayer, {**EMEANS_REQUIRED, "n_clusters": 2.5}),
    ):
        with pytest.raises(ValueError):
            cls(**kwargs)


def test_a_bool_count_is_refused_everywhere():
    for cls, kwargs in (
        (KMeansLayer, {"n_clusters": True}),
        (GMMLayer, {"n_components": True}),
        (RBFLayer, {"units": True}),
        (MeanShiftLayer, {"num_steps": True}),
        (EMeansLayer, {**EMEANS_REQUIRED, "n_clusters": True}),
    ):
        with pytest.raises(ValueError):
            cls(**kwargs)


def test_the_coerced_config_is_json_safe():
    """The point of coercing: a stored numpy value would break model.save()."""
    import json

    for layer in (
        KMeansLayer(n_clusters=np.int64(4), temperature=np.float32(0.5)),
        GMMLayer(n_components=np.int32(4), variance_floor=np.float32(1e-3)),
        RBFLayer(units=np.int64(4), repulsion_strength=np.float32(0.2)),
        MeanShiftLayer(num_steps=np.int64(3), bandwidth=np.float32(2.0)),
        EMeansLayer(
            n_clusters=np.int64(4), alpha0=np.float32(0.25), total_steps=np.int32(7),
            unused_threshold=np.float32(0.2), assignment_block=np.int64(8),
            random_seed=np.int64(3),
        ),
    ):
        json.dumps(layer.get_config())


def test_every_layer_exposes_the_same_validator():
    """The factory calls this; it must exist on all five and validate only what it gets."""
    for cls in (KMeansLayer, GMMLayer, RBFLayer, MeanShiftLayer, EMeansLayer):
        assert callable(cls.validate_config), f"{cls.__name__} has no validate_config"
        # No keys -> no checks -> no raise.
        assert cls.validate_config() == {}
