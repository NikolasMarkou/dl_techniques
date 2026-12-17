"""The pooling layers refuse a bad count, rate or position at construction.

Guard for plan-2026-10-14T062616-81938e81 step 5.4 (D-203). Measured at
69b68fe5a: ``AttentionPooling(hidden_dim=0)``, ``AttentionPooling(num_heads=0)``
and ``WeightedPooling(max_seq_len=0)`` constructed; ``SequencePooling('top_k_mean',
top_k=0)`` returned all NaN; ``exclude_positions=[-1]`` was a silent no-op
(``arange(seq_len) != -1`` is always true) and ``[1, 1]``, ``['a']`` and
``[1.5]`` were stored as given; a negative ``dropout_rate`` silently disabled
dropout. Negative indexing is refused, not widened (D-123).

The section on the probability type does the same for the weighted pooler
(plan-2026-12-17T024929-19412a61, step 2), including the name a refusal uses:
``SequencePooling`` refuses under its own argument names.

The last section holds the factory validator to the constructors on dropout
rates (plan-2026-12-17T064646-e42d5256, step 3).
"""

import keras
import numpy as np
import pytest

from dl_techniques.layers.sequence_pooling import (
    SEQUENCE_POOLING_REGISTRY,
    AttentionPooling,
    SequencePooling,
    WeightedPooling,
    create_sequence_pooling_layer,
    validate_sequence_pooling_config,
)
from dl_techniques.layers.sequence_pooling.sequence_pooling import STRATEGY_NAMES

BAD_COUNTS = [0, -1, 2.0, True, None, "4", 2 ** 31]

COUNT_ENTRIES = {
    "attention.hidden_dim": lambda v: AttentionPooling(hidden_dim=v),
    "attention.num_heads": lambda v: AttentionPooling(num_heads=v),
    "weighted.max_seq_len": lambda v: WeightedPooling(max_seq_len=v),
    "sequence.attention_hidden_dim": lambda v: SequencePooling(attention_hidden_dim=v),
    "sequence.attention_num_heads": lambda v: SequencePooling(attention_num_heads=v),
    "sequence.weighted_max_seq_len": lambda v: SequencePooling(weighted_max_seq_len=v),
    "sequence.top_k": lambda v: SequencePooling(strategy="top_k_mean", top_k=v),
}


@pytest.mark.parametrize("entry", sorted(COUNT_ENTRIES))
@pytest.mark.parametrize("value", BAD_COUNTS, ids=repr)
def test_a_count_that_is_not_a_positive_int_is_refused(entry, value):
    with pytest.raises(ValueError, match="must be"):
        COUNT_ENTRIES[entry](value)


@pytest.mark.parametrize("entry", sorted(COUNT_ENTRIES))
def test_a_numpy_count_is_stored_as_a_python_int(entry):
    layer = COUNT_ENTRIES[entry](np.int64(3))
    name = entry.split(".")[1]
    value = getattr(layer, name)
    assert value == 3 and type(value) is int


@pytest.mark.parametrize("rate", [-0.1, 1.0, 1.5])
@pytest.mark.parametrize("cls", [AttentionPooling, WeightedPooling])
def test_a_dropout_rate_outside_zero_to_one_is_refused(cls, rate):
    with pytest.raises(ValueError, match="dropout_rate"):
        cls(dropout_rate=rate)


@pytest.mark.parametrize(
    "positions, match",
    [
        ([-1], "negative"),
        ([0, -2], "negative"),
        ([1, 1], "more than once"),
        (["a"], "must be an int"),
        ([1.5], "must be an int"),
        ([True], "must be an int"),
        ([np.bool_(False)], "must be an int"),
        (3, "must be a list"),
    ],
    ids=["neg", "neg_in_list", "repeat", "str", "float", "bool", "np_bool", "scalar"],
)
def test_a_bad_exclude_positions_is_refused(positions, match):
    with pytest.raises(ValueError, match=match):
        SequencePooling(strategy="mean", exclude_positions=positions)


def test_good_exclude_positions_are_stored_as_python_ints_and_take_effect():
    layer = SequencePooling(strategy="mean", exclude_positions=(np.int64(0), 2))
    assert layer.exclude_positions == [0, 2]
    assert all(type(p) is int for p in layer.exclude_positions)
    x = np.random.default_rng(0).normal(size=(2, 5, 4)).astype("float32")
    np.testing.assert_allclose(
        np.asarray(layer(x)), x[:, [1, 3, 4]].mean(axis=1), rtol=1e-6, atol=1e-6
    )
    assert SequencePooling(strategy="mean").exclude_positions == []


def test_top_k_one_is_the_smallest_accepted_and_is_finite():
    x = np.random.default_rng(0).normal(size=(2, 5, 4)).astype("float32")
    out = np.asarray(SequencePooling(strategy="top_k_mean", top_k=1)(x))
    assert np.isfinite(out).all()


# ---------------------------------------------------------------------
# The probability type of the weighted pooler
# ---------------------------------------------------------------------

SQUARE_ROOT = "square_root_simplex"
ACCEPTED_TYPES = "must be 'softmax' or 'square_root_simplex'"


def _weighted_pooler(**kwargs):
    return lambda: WeightedPooling(max_seq_len=8, **kwargs)


def _sequence_pooler(strategy="weighted", **kwargs):
    return lambda: SequencePooling(strategy=strategy, attention_hidden_dim=4, **kwargs)


PROBABILITY_REFUSALS = {
    "weighted.sparsemax": (
        _weighted_pooler(probability_type="sparsemax"),
        f"^WeightedPooling: probability_type {ACCEPTED_TYPES}, got 'sparsemax'",
    ),
    "weighted.other_case": (
        _weighted_pooler(probability_type="Softmax"),
        f"^WeightedPooling: probability_type {ACCEPTED_TYPES}, got 'Softmax'",
    ),
    "weighted.not_a_string": (
        _weighted_pooler(probability_type=None),
        f"^WeightedPooling: probability_type {ACCEPTED_TYPES}, got None",
    ),
    "weighted.zero_radius": (
        _weighted_pooler(probability_type=SQUARE_ROOT, coordinate_radius=0.0),
        "^WeightedPooling: coordinate_radius must be positive",
    ),
    "weighted.nan_radius": (
        _weighted_pooler(probability_type=SQUARE_ROOT, coordinate_radius=float("nan")),
        "^WeightedPooling: coordinate_radius must be finite",
    ),
    "weighted.inf_radius": (
        _weighted_pooler(probability_type=SQUARE_ROOT, coordinate_radius=float("inf")),
        "^WeightedPooling: coordinate_radius must be finite",
    ),
    "weighted.radius_under_softmax": (
        _weighted_pooler(coordinate_radius=3.0),
        "^WeightedPooling: coordinate_radius=3.0 is not read under probability_type='softmax'",
    ),
    "weighted.temperature_below_one": (
        _weighted_pooler(probability_type=SQUARE_ROOT, temperature=0.7),
        "^WeightedPooling: temperature=0.7 is not supported with "
        "probability_type='square_root_simplex'",
    ),
    "weighted.temperature_above_one": (
        _weighted_pooler(probability_type=SQUARE_ROOT, temperature=2.0),
        "^WeightedPooling: temperature=2.0 is not supported with "
        "probability_type='square_root_simplex'",
    ),
    "weighted.regularizer": (
        _weighted_pooler(probability_type=SQUARE_ROOT, regularizer=keras.regularizers.L2(1e-3)),
        "^WeightedPooling: regularizer is not supported with "
        "probability_type='square_root_simplex'",
    ),
    "weighted.regularizer_by_name": (
        _weighted_pooler(probability_type=SQUARE_ROOT, regularizer="l1"),
        "^WeightedPooling: regularizer is not supported with "
        "probability_type='square_root_simplex'",
    ),
    "sequence.sparsemax": (
        _sequence_pooler(weighted_probability_type="sparsemax"),
        f"^SequencePooling: weighted_probability_type {ACCEPTED_TYPES}, got 'sparsemax'",
    ),
    "sequence.not_a_string": (
        _sequence_pooler(weighted_probability_type=7),
        f"^SequencePooling: weighted_probability_type {ACCEPTED_TYPES}, got 7",
    ),
    "sequence.sparsemax_without_a_weighted_strategy": (
        _sequence_pooler("mean", weighted_probability_type="sparsemax"),
        f"^SequencePooling: weighted_probability_type {ACCEPTED_TYPES}, got 'sparsemax'",
    ),
    "sequence.temperature": (
        _sequence_pooler(weighted_probability_type=SQUARE_ROOT, temperature=0.7),
        "^SequencePooling: temperature=0.7 is not supported with "
        "weighted_probability_type='square_root_simplex'",
    ),
    "sequence.temperature_beside_attention": (
        _sequence_pooler(
            ["attention", "weighted"], weighted_probability_type=SQUARE_ROOT, temperature=0.7
        ),
        "^SequencePooling: temperature=0.7 is not supported with "
        "weighted_probability_type='square_root_simplex'",
    ),
    "sequence.kernel_regularizer": (
        _sequence_pooler(
            weighted_probability_type=SQUARE_ROOT, kernel_regularizer=keras.regularizers.L2(1e-3)
        ),
        "^SequencePooling: kernel_regularizer is not supported with "
        "weighted_probability_type='square_root_simplex'",
    ),
}


@pytest.mark.parametrize("entry", sorted(PROBABILITY_REFUSALS))
def test_a_bad_probability_argument_is_refused_by_name(entry):
    build, match = PROBABILITY_REFUSALS[entry]
    with pytest.raises(ValueError, match=match):
        build()


PROBABILITY_ACCEPTED = {
    "weighted.square_root_at_temperature_one": _weighted_pooler(
        probability_type=SQUARE_ROOT, temperature=1.0, regularizer=None
    ),
    "weighted.square_root_other_radius": _weighted_pooler(
        probability_type=SQUARE_ROOT, coordinate_radius=0.5
    ),
    "weighted.softmax_with_temperature_and_regularizer": _weighted_pooler(
        temperature=0.7, regularizer=keras.regularizers.L2(1e-3)
    ),
    "sequence.softmax_with_temperature_and_regularizer": _sequence_pooler(
        temperature=0.7, kernel_regularizer=keras.regularizers.L2(1e-3)
    ),
    "sequence.no_weighted_strategy_to_read_it": _sequence_pooler(
        "attention",
        weighted_probability_type=SQUARE_ROOT,
        temperature=0.7,
        kernel_regularizer=keras.regularizers.L2(1e-3),
    ),
    "validator.weighted_square_root_other_radius": lambda: validate_sequence_pooling_config(
        "weighted", probability_type=SQUARE_ROOT, coordinate_radius=0.5
    ),
    "validator.weighted_softmax_with_temperature_and_regularizer": (
        lambda: validate_sequence_pooling_config(
            "weighted", temperature=0.7, regularizer=keras.regularizers.L2(1e-3)
        )
    ),
    "validator.sequence_no_weighted_strategy_to_read_it": lambda: validate_sequence_pooling_config(
        "sequence",
        strategy="attention",
        weighted_probability_type=SQUARE_ROOT,
        temperature=0.7,
        kernel_regularizer=keras.regularizers.L2(1e-3),
    ),
}


@pytest.mark.parametrize("entry", sorted(PROBABILITY_ACCEPTED))
def test_the_refusals_leave_the_valid_neighbours_alone(entry):
    PROBABILITY_ACCEPTED[entry]()


@pytest.mark.parametrize(
    "pooling_type, kwargs, match",
    [
        ("weighted", {"probability_type": "sparsemax"}, "probability_type must be one of"),
        ("weighted", {"coordinate_radius": 0.0}, "coordinate_radius must be a positive"),
        ("sequence", {"weighted_probability_type": "sparsemax"},
         "weighted_probability_type must be one of"),
        ("weighted", {"coordinate_radius": 3.0},
         "^WeightedPooling: coordinate_radius=3.0 is not read under probability_type='softmax'"),
        ("weighted", {"probability_type": SQUARE_ROOT, "temperature": 0.7},
         "^WeightedPooling: temperature=0.7 is not supported with "
         "probability_type='square_root_simplex'"),
        ("weighted", {"probability_type": SQUARE_ROOT, "regularizer": keras.regularizers.L2(1e-3)},
         "^WeightedPooling: regularizer is not supported with "
         "probability_type='square_root_simplex'"),
        ("sequence",
         {"strategy": "weighted", "weighted_probability_type": SQUARE_ROOT, "temperature": 0.7},
         "^SequencePooling: temperature=0.7 is not supported with "
         "weighted_probability_type='square_root_simplex'"),
        ("sequence",
         {"strategy": "weighted", "weighted_probability_type": SQUARE_ROOT,
          "kernel_regularizer": keras.regularizers.L2(1e-3)},
         "^SequencePooling: kernel_regularizer is not supported with "
         "weighted_probability_type='square_root_simplex'"),
    ],
    ids=[
        "weighted_type", "weighted_radius", "sequence_type",
        "weighted_radius_under_softmax", "weighted_temperature", "weighted_regularizer",
        "sequence_temperature", "sequence_kernel_regularizer",
    ],
)
def test_the_factory_validator_refuses_them_without_building(pooling_type, kwargs, match):
    with pytest.raises(ValueError, match=match):
        validate_sequence_pooling_config(pooling_type, **kwargs)


# ---------------------------------------------------------------------
# The dropout bound of the factory validator
#
# The constructor is the reference, in both directions. Measured at 91750264d:
# the validator took [0, 1] for both rate arguments, so it passed a rate of 1.0
# that the poolers refuse, and it refused a rate of 1.5 on a mean pooler, which
# builds no dropout and accepts any rate.
# ---------------------------------------------------------------------

# name: (pooling type, arguments, whether the constructor accepts them)
RATE_OF_ONE = {
    "weighted": ("weighted", {"dropout_rate": 1.0}, False),
    "attention": ("attention", {"dropout_rate": 1.0}, False),
    "sequence.mean": ("sequence", {"strategy": "mean", "attention_dropout_rate": 1.0}, True),
    "sequence.attention": (
        "sequence", {"strategy": "attention", "attention_dropout_rate": 1.0}, False
    ),
    "sequence.multi_head_attention": (
        "sequence", {"strategy": "multi_head_attention", "attention_dropout_rate": 1.0}, False
    ),
    "sequence.weighted": (
        "sequence", {"strategy": "weighted", "attention_dropout_rate": 1.0}, False
    ),
    "sequence.mean_and_max": (
        "sequence", {"strategy": ["mean", "max"], "attention_dropout_rate": 1.0}, True
    ),
}

RATES = [-0.1, 0.0, 0.5, 1.0, 1.5, float("nan")]


def _accepts(build):
    try:
        build()
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("case", sorted(RATE_OF_ONE))
def test_the_validator_and_the_constructor_agree_on_a_dropout_rate_of_one(case):
    pooling_type, kwargs, accepted = RATE_OF_ONE[case]
    cls = SEQUENCE_POOLING_REGISTRY[pooling_type]["class"]
    assert _accepts(lambda: cls(**kwargs)) is accepted
    assert _accepts(lambda: validate_sequence_pooling_config(pooling_type, **kwargs)) is accepted


@pytest.mark.parametrize("case", sorted(RATE_OF_ONE))
def test_the_factory_refuses_a_dropout_rate_of_one_before_it_builds(case):
    pooling_type, kwargs, accepted = RATE_OF_ONE[case]
    if accepted:
        layer = create_sequence_pooling_layer(pooling_type, **kwargs)
        assert type(layer) is SEQUENCE_POOLING_REGISTRY[pooling_type]["class"]
        assert layer.attention_dropout_rate == 1.0
        return
    name = "dropout_rate" if "dropout_rate" in kwargs else "attention_dropout_rate"
    # Anchored at the start: a refusal from the constructor begins "Failed to create".
    match = rf"^sequence pooling '{pooling_type}': {name} must be in \[0, 1\), got 1.0$"
    with pytest.raises(ValueError, match=match):
        create_sequence_pooling_layer(pooling_type, **kwargs)


@pytest.mark.parametrize("pooling_type", ["attention", "weighted"])
def test_the_validator_bounds_dropout_rate_where_the_constructor_does(pooling_type):
    cls = SEQUENCE_POOLING_REGISTRY[pooling_type]["class"]
    for rate in RATES:
        validated = _accepts(
            lambda: validate_sequence_pooling_config(pooling_type, dropout_rate=rate)
        )
        assert validated is _accepts(lambda: cls(dropout_rate=rate)), rate


# None leaves `strategy` out, so the registry default and the constructor default
# decide. Every strategy name is here: a new one that builds a dropout fails this
# until the validator bounds its rate.
@pytest.mark.parametrize(
    "strategy", [None, *STRATEGY_NAMES, ["mean", "weighted"], ["max", "attention"]], ids=repr
)
def test_the_validator_bounds_attention_dropout_rate_where_the_constructor_does(strategy):
    chosen = {} if strategy is None else {"strategy": strategy}
    for rate in RATES:
        kwargs = {**chosen, "attention_dropout_rate": rate}
        validated = _accepts(lambda: validate_sequence_pooling_config("sequence", **kwargs))
        assert validated is _accepts(lambda: SequencePooling(**kwargs)), kwargs
