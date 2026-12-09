"""Guard: every activation layer honours the same Keras layer contract.

One checklist, run over every subject in ``registry_subjects`` (the registry keys, every
``ProbabilityOutput`` type and ``ExactLeakyReLU``):

1. ``get_config()`` names every named constructor argument, so ``from_config`` cannot
   silently restore a default for a knob the caller set.
2. ``from_config(get_config())`` returns a layer with an equal config and, once it holds the
   same weights, an identical output.
3. ``layer(x, training=False)`` works (a ``call`` that does not accept ``training`` breaks
   a Keras model that passes it).
4. ``compute_output_shape`` works on a layer that was never built and agrees with the real
   output shape.
5. A float32 input comes back float32 under the default policy.

The known-failure tables in ``registry_subjects`` carry the subjects that fail a claim today,
each tied to the plan step that repairs it; the last test keeps those tables honest.
"""

import keras
import numpy as np
import pytest

from . import registry_subjects
from .registry_subjects import (
    SUBJECT_IDS,
    build_subject,
    constructor_parameters,
    sample_input,
    subject_params,
)

#: Keys the Keras base class owns; a constructor never names them but ``get_config`` has them.
_BASE_KEYS = frozenset({"name", "trainable", "dtype"})


def _call(layer, subject_id, **kwargs):
    x = keras.ops.convert_to_tensor(sample_input(subject_id))
    return keras.ops.convert_to_numpy(layer(x, **kwargs))


@pytest.mark.parametrize(
    "subject_id", subject_params("test_get_config_names_every_constructor_argument")
)
def test_get_config_names_every_constructor_argument(subject_id):
    config = build_subject(subject_id).get_config()
    missing = [name for name in constructor_parameters(subject_id) if name not in config]
    assert missing == [], f"get_config() omits constructor arguments {missing}"
    assert _BASE_KEYS <= set(config)


@pytest.mark.parametrize(
    "subject_id", subject_params("test_from_config_of_get_config_gives_the_same_layer")
)
def test_from_config_of_get_config_gives_the_same_layer(subject_id):
    original = build_subject(subject_id)
    expected = _call(original, subject_id)

    rebuilt = type(original).from_config(original.get_config())
    assert rebuilt.get_config() == original.get_config()

    _call(rebuilt, subject_id)  # builds the weights
    rebuilt.set_weights(original.get_weights())
    np.testing.assert_array_equal(_call(rebuilt, subject_id), expected)


@pytest.mark.parametrize(
    "subject_id", subject_params("test_the_layer_accepts_training_false")
)
def test_the_layer_accepts_training_false(subject_id):
    layer = build_subject(subject_id)
    np.testing.assert_array_equal(
        _call(layer, subject_id, training=False), _call(layer, subject_id)
    )


@pytest.mark.parametrize(
    "subject_id", subject_params("test_compute_output_shape_works_on_an_unbuilt_layer")
)
def test_compute_output_shape_works_on_an_unbuilt_layer(subject_id):
    unbuilt = build_subject(subject_id)
    shape = tuple(unbuilt.compute_output_shape((None,) + sample_input(subject_id).shape[1:]))

    actual = _call(build_subject(subject_id), subject_id).shape
    assert shape == (None,) + actual[1:]


@pytest.mark.parametrize(
    "subject_id", subject_params("test_a_float32_input_comes_back_float32")
)
def test_a_float32_input_comes_back_float32(subject_id):
    layer = build_subject(subject_id)
    assert _call(layer, subject_id).dtype == np.float32


def test_every_known_failure_names_a_real_subject():
    """A strict xfail on a node that no longer exists is silent: check the tables here."""
    stale = [
        f"{test}: {key}"
        for test, table in registry_subjects.KNOWN_FAILURES.items()
        for key in table
        if key.partition("|")[0] not in SUBJECT_IDS
    ]
    assert stale == []
    unfixed = [
        f"{test}: {key}"
        for test, table in registry_subjects.KNOWN_FAILURES.items()
        for key, reason in table.items()
        if "fixed in step " not in reason
    ]
    assert unfixed == [], "every known failure must name the plan step that fixes it"
