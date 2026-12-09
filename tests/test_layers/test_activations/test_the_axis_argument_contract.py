"""Guard: every activation layer with an ``axis`` argument validates it the same way.

The audit's rule N2: an ``axis`` is an integer. A numpy integer (``np.int64(-1)``, what
``np.argmax`` or a shape read returns) is accepted and stored as a Python ``int``, so the
config stays JSON-serializable; a ``bool`` is rejected with a ``TypeError`` although
``True == 1``, since a flag that reaches an axis is a caller bug.

The layers are built straight from their classes: the factory re-raises every constructor
error as a ``ValueError`` (``factory.py``, reworked in a later step), which would hide the
``TypeError``. The population is derived by signature from the registry (every class whose ``__init__``
has an ``axis`` parameter), so a layer that gains an ``axis`` in a later step is covered
without an edit here.
"""

import keras
import numpy as np
import pytest

from .registry_subjects import (
    SUBJECT_IDS,
    build_subject,
    constructor_parameters,
    sample_input,
    subject_params,
)

AXIS_SUBJECT_IDS = tuple(
    subject_id for subject_id in SUBJECT_IDS if "axis" in constructor_parameters(subject_id)
)


def _output(layer, subject_id):
    return keras.ops.convert_to_numpy(
        layer(keras.ops.convert_to_tensor(sample_input(subject_id)))
    )


def test_the_axis_population_is_not_empty():
    """An empty derived population would pass every test below vacuously."""
    assert AXIS_SUBJECT_IDS


@pytest.mark.parametrize(
    "subject_id",
    subject_params("test_a_numpy_integer_axis_is_accepted", ids=AXIS_SUBJECT_IDS),
)
def test_a_numpy_integer_axis_is_accepted(subject_id):
    reference = build_subject(subject_id, through_factory=False, axis=-1)
    layer = build_subject(subject_id, through_factory=False, axis=np.int64(-1))

    config = layer.get_config()
    assert config["axis"] == -1
    assert type(config["axis"]) is int, type(config["axis"])

    expected = _output(reference, subject_id)
    _output(layer, subject_id)  # builds the weights
    layer.set_weights(reference.get_weights())
    np.testing.assert_array_equal(_output(layer, subject_id), expected)


@pytest.mark.parametrize(
    "subject_id, axis",
    subject_params(
        "test_a_bool_axis_is_rejected", ids=AXIS_SUBJECT_IDS, variants=(True, False)
    ),
)
def test_a_bool_axis_is_rejected(subject_id, axis):
    with pytest.raises(TypeError):
        build_subject(subject_id, through_factory=False, axis=axis)
