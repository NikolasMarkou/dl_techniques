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
   result or raises one of the backend's dtype errors. It never returns silent zeros.
3. The set that raises is pinned (``REFUSES``), so a new activation fails this file until
   somebody decides which group it belongs to. The documented rule is in ``GUIDE.md``
   ("Integer input").
"""

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.activations import (
    RoutingProbabilitiesLayer,
    scalable_softmax,
    thresh_max,
)

from .registry_subjects import (
    PROBABILITY_IDS,
    SUBJECT_IDS,
    build_subject,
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
        assert subject_id in REFUSES, f"{subject_id} raises on an integer input: add it to REFUSES"
        return
    assert subject_id not in REFUSES, f"{subject_id} no longer raises: remove it from REFUSES"
    assert np.all(np.isfinite(got))
    assert np.any(got != 0), "an integer input must not return silent zeros"


def test_every_subject_is_classified_once():
    assert PROMOTING <= set(SUBJECT_IDS)
    assert REFUSES <= set(SUBJECT_IDS)
    assert not PROMOTING & REFUSES
