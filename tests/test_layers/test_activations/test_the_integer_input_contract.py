"""Guard: an integer input is promoted by every layer that normalizes, or it is refused loudly.

Keras autocasts a FLOATING input to a layer's compute dtype and leaves an integer one alone,
so a layer that does float arithmetic on its input has to decide what an integer means.
``common.floating_dtype_name`` is the one place that decides (a non-floating input becomes
``keras.config.floatx()`` for a function, the layer's compute dtype for a layer) and
``common.as_floating`` applies it. Before plan-2026-12-09T143156-1f87a838/D-040 only
``HarMax`` and ``SigSoftmax`` used it; the other normalizers raised a backend dtype error
(``InvalidArgumentError`` eager, ``TypeError`` under ``tf.function``).

Three claims, over every subject in ``registry_subjects``:

1. ``PROMOTING`` (every layer that turns a row of logits into a distribution or a monotone
   row, and the two functions with a layer-free form) gives, for an ``int32`` input, the
   SAME array as for the same values cast to the compute dtype: eager, under
   ``tf.function``, and under ``mixed_float16``.
2. Every other subject (the element-wise layers) either works with a finite, non-zero
   result (``WORKS``: ``relu`` keeps the integer dtype, ``relu_k`` and ``differentiable_step``
   return float32, measured) or raises one of the backend's dtype errors (``REFUSES``). It
   never returns silent zeros.
3. Every subject is in exactly one of ``PROMOTING``, ``REFUSES`` and ``WORKS``, and the three
   together are the whole of ``SUBJECT_IDS``, so a new activation fails this file until
   somebody decides which group it belongs to, whether it raises or not (review pass 2: the
   earlier text said so, but ``relu``, ``relu_k`` and ``differentiable_step`` were in neither
   set and passed). The documented rule is in ``GUIDE.md`` ("Integer input").

A fourth claim is about the input TYPE and not the dtype: a promoting layer refuses a
complex or string input with ``ActivationArgumentTypeError`` (``as_floating``) and takes a raw
``tf.Variable`` like the array it holds.
"""

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.activations import (
    ProbabilityOutput,
    RoutingProbabilitiesLayer,
    log_sigsoftmax,
    scalable_softmax,
    sigsoftmax,
    thresh_max,
)
from dl_techniques.layers.activations.common import ActivationArgumentTypeError

from .registry_subjects import (
    PROBABILITY_IDS,
    SUBJECT_IDS,
    build_subject,
    constructor_parameters,
    subject_params,
)

#: The layers that normalize a row (or build a monotone row) and so promote an integer input.
PROMOTING = frozenset(
    {
        "registry:adaptive_temperature_softmax",
        "registry:scalable_softmax",
        "registry:sparsemax",
        "registry:thresh_max",
        "registry:monotonicity",
        "registry:routing_probabilities",
        "registry:hierarchical_routing",
        "registry:harmax",
        "registry:sigsoftmax",
    }
    | set(PROBABILITY_IDS)
)

#: The element-wise layers that refuse an integer input with the backend's dtype error
#: (measured 2026-12-10 on Keras 3.8 / TF 2.18; they are not normalizers and have no row to
#: promote into: the documented rule is that they do not promote).
REFUSES = frozenset(
    {
        "registry:basis_function",
        "registry:elu_plus_one",
        "registry:gelu",
        "registry:golu",
        "registry:hard_sigmoid",
        "registry:hard_swish",
        "registry:mish",
        "registry:saturated_mish",
        "registry:silu",
        "registry:soft_value_range",
        "registry:squash",
        "registry:xatlu",
        "registry:xgelu",
        "registry:xsilu",
        "exact:ExactLeakyReLU",
    }
)

#: The element-wise layers that accept an integer input and return a finite, non-zero result
#: (measured 2026-12-10, ``scratch_step16_3/int_works_probe.txt``): ``relu`` keeps int32,
#: ``relu_k`` and ``differentiable_step`` return float32.
WORKS = frozenset(
    {
        "registry:differentiable_step",
        "registry:relu",
        "registry:relu_k",
    }
)

#: What a backend raises for an integer where only a float is defined.
_BACKEND_DTYPE_ERRORS = (tf.errors.InvalidArgumentError, TypeError, ValueError)

_X_INT = (np.arange(32).reshape(4, 8) % 5).astype("int32")


def _eager(layer, x):
    return np.asarray(layer(x))


def _graph(layer, x):
    return np.asarray(tf.function(lambda value: layer(value))(tf.constant(x)))


@pytest.mark.parametrize("mode", [_eager, _graph], ids=["eager", "graph"])
@pytest.mark.parametrize("subject_id", sorted(PROMOTING))
def test_an_integer_input_gives_the_result_of_the_same_values_as_floats(subject_id, mode):
    layer = build_subject(subject_id)
    expected = mode(layer, _X_INT.astype("float32"))
    got = mode(layer, _X_INT)
    assert got.dtype == expected.dtype, (got.dtype, expected.dtype)
    assert np.all(np.isfinite(got))
    assert np.any(got != 0), "an integer input must not return silent zeros"
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("subject_id", sorted(PROMOTING))
def test_an_integer_input_follows_a_mixed_precision_policy(subject_id):
    layer = build_subject(subject_id, dtype="mixed_float16")
    expected = _eager(layer, _X_INT.astype("float16"))
    got = _eager(layer, _X_INT)
    assert got.dtype == expected.dtype, (got.dtype, expected.dtype)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("int_dtype", ["int32", "int64", "uint8", "bool"])
@pytest.mark.parametrize("policy", ["float32", "float64", "mixed_float16", "mixed_bfloat16"])
@pytest.mark.parametrize("subject_id", sorted(PROMOTING))
def test_the_symbolic_dtype_of_an_integer_input_is_the_dtype_call_returns(
        subject_id, policy, int_dtype
):
    """Review pass 2, WARNING 1: the graph declares what ``call`` returns for an integer input.

    ``RoutingProbabilitiesLayer.compute_output_spec`` declared the integer dtype while
    ``call`` returned the promoted float (48 mismatches over the two routing layers, the
    two routing strategies, four integer dtypes and three policies).
    """
    x = (_X_INT % 2).astype(int_dtype)[:, :8]
    eager = build_subject(subject_id, dtype=policy)(x)
    symbolic = build_subject(subject_id, dtype=policy)(keras.Input((8,), dtype=int_dtype))
    inputs = keras.Input((8,), dtype=int_dtype)
    model = keras.Model(inputs, build_subject(subject_id, dtype=policy)(inputs))
    assert symbolic.dtype == eager.dtype == model(x).dtype, (
        subject_id, policy, int_dtype, symbolic.dtype, eager.dtype
    )


@pytest.mark.parametrize("mode", [_eager, _graph], ids=["eager", "graph"])
@pytest.mark.parametrize("function", [scalable_softmax, thresh_max], ids=lambda f: f.__name__)
def test_the_functions_promote_an_integer_input_to_floatx(function, mode):
    def run(x):
        if mode is _eager:
            return np.asarray(function(x, 1.0) if function is scalable_softmax else function(x))
        return np.asarray(
            tf.function(
                lambda v: function(v, 1.0) if function is scalable_softmax else function(v)
            )(tf.constant(x))
        )

    expected = run(_X_INT.astype(keras.config.floatx()))
    got = run(_X_INT)
    assert got.dtype == np.dtype(keras.config.floatx())
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("name", ["log_prob", "label_log_prob"])
def test_the_routing_log_probability_paths_promote_an_integer_input(name):
    layer = RoutingProbabilitiesLayer(output_dim=5)
    labels = np.array([0, 1, 2, 4], "int32")
    args = (labels,) if name == "label_log_prob" else ()
    expected = np.asarray(getattr(layer, name)(_X_INT.astype("float32"), *args))
    got = np.asarray(getattr(layer, name)(_X_INT, *args))
    assert got.dtype == expected.dtype
    assert np.all(np.isfinite(got))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "subject_id", subject_params("test_an_element_wise_layer_works_or_raises_never_zeros",
                                 ids=[i for i in SUBJECT_IDS if i not in PROMOTING])
)
def test_an_element_wise_layer_works_or_raises_never_zeros(subject_id):
    layer = build_subject(subject_id)
    try:
        got = _eager(layer, _X_INT)
    except _BACKEND_DTYPE_ERRORS:
        assert subject_id in REFUSES, (
            f"{subject_id} raises on an integer input and is in no set. A layer that "
            "normalizes a row must call as_floating and join PROMOTING; an element-wise "
            "layer that cannot take an integer joins REFUSES"
        )
        return
    assert subject_id not in REFUSES, f"{subject_id} no longer raises: move it from REFUSES to WORKS"
    assert subject_id in WORKS, (
        f"{subject_id} takes an integer input and is in no set: add it to WORKS (it works "
        "as is) or make it promote and add it to PROMOTING"
    )
    assert np.all(np.isfinite(got))
    assert np.any(got != 0), "an integer input must not return silent zeros"


def test_every_subject_is_classified_once():
    assert not PROMOTING & REFUSES
    assert not PROMOTING & WORKS
    assert not REFUSES & WORKS
    unlisted = sorted(set(SUBJECT_IDS) - (PROMOTING | REFUSES | WORKS))
    assert not unlisted, f"classify {unlisted} in PROMOTING, REFUSES or WORKS"
    unknown = sorted((PROMOTING | REFUSES | WORKS) - set(SUBJECT_IDS))
    assert not unknown, f"{unknown} name no subject: delete them from the sets"


_NOT_A_REAL_NUMBER = {
    "complex64": lambda: np.ones((4, 8), "complex64"),
    "complex128": lambda: np.ones((4, 8), "complex128"),
    "str": lambda: np.full((4, 8), "a"),
}


@pytest.mark.parametrize("kind", sorted(_NOT_A_REAL_NUMBER))
@pytest.mark.parametrize("subject_id", sorted(PROMOTING))
def test_a_complex_or_string_input_is_refused_not_cast(subject_id, kind):
    """Review pass 2, NOTE 5: ``1+5j`` was cast to ``1.0`` and the layer answered.

    ``HarMax`` and the sigsoftmax functions cast with ``floating_dtype_name`` instead of
    ``as_floating`` and kept the real part (HarMax returned a distribution for complex64).
    """
    with pytest.raises(ActivationArgumentTypeError, match="complex" if kind.startswith("complex") else "str"):
        build_subject(subject_id)(_NOT_A_REAL_NUMBER[kind]())


@pytest.mark.parametrize(
    "function",
    [sigsoftmax, log_sigsoftmax, thresh_max, lambda x: scalable_softmax(x, 1.0)],
    ids=["sigsoftmax", "log_sigsoftmax", "thresh_max", "scalable_softmax"],
)
@pytest.mark.parametrize("kind", sorted(_NOT_A_REAL_NUMBER))
def test_the_functions_refuse_a_complex_or_string_input(function, kind):
    with pytest.raises(ActivationArgumentTypeError):
        function(_NOT_A_REAL_NUMBER[kind]())


def test_an_object_array_is_refused_by_keras_before_the_layer_runs():
    """An ``object`` array never reaches ``call``: Keras cannot make a tensor of it."""
    with pytest.raises(ValueError):
        build_subject("registry:sparsemax")(np.full((4, 8), 1, dtype=object))


_AXIS_SUBJECTS = sorted(
    i for i in PROMOTING if i.startswith("registry:") and "axis" in constructor_parameters(i)
)


@pytest.mark.parametrize("axis", [0, 1, -2], ids=["first", "middle", "negative"])
@pytest.mark.parametrize("variable_dtype", ["float32", "int32"])
@pytest.mark.parametrize("subject_id", _AXIS_SUBJECTS)
def test_a_raw_backend_variable_at_another_axis_is_taken_like_the_array_it_holds(
        subject_id, variable_dtype, axis
):
    """Review pass 2, NOTE 8: ``Sparsemax`` and the routing layers crashed on a ``tf.Variable``.

    ``keras.ops.moveaxis`` reads ``x.ndim``, which a raw variable lacks, and
    ``keras.ops.convert_to_tensor`` returns the variable itself. Rank 3 so that every axis
    is a different permutation; the same layer instance gives both outputs (a trainable
    routing layer's weights are random per instance).
    """
    layer = build_subject(subject_id, axis=axis)
    x = (np.random.default_rng(0).normal(size=(3, 5, 4)) * 2).astype(variable_dtype)
    np.testing.assert_array_equal(np.asarray(layer(tf.Variable(x))), np.asarray(layer(x)))


@pytest.mark.parametrize("axis", [0, 1], ids=["first", "middle"])
@pytest.mark.parametrize("kind", ["sparsemax", "routing", "hierarchical"])
def test_the_wrapper_takes_a_raw_backend_variable_at_another_axis(kind, axis):
    config = {"output_dim": 4, "axis": axis} if kind != "sparsemax" else {"axis": axis}
    layer = ProbabilityOutput(kind, type_config=config)
    x = np.random.default_rng(0).normal(size=(3, 5, 4)).astype("float32")
    np.testing.assert_array_equal(np.asarray(layer(tf.Variable(x))), np.asarray(layer(x)))


@pytest.mark.parametrize("variable_dtype", ["float32", "int32"])
@pytest.mark.parametrize("subject_id", sorted(PROMOTING))
def test_a_raw_backend_variable_at_the_default_axis(subject_id, variable_dtype):
    layer = build_subject(subject_id)
    x = (np.random.default_rng(0).normal(size=(4, 8)) * 2).astype(variable_dtype)
    np.testing.assert_array_equal(np.asarray(layer(tf.Variable(x))), np.asarray(layer(x)))
