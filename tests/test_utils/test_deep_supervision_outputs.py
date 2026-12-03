"""``utils/deep_supervision``: output metadata and the single-output inference model.

A functional model returns the structure it was built with (list, tuple or
dict), and Keras 3.8 hands that structure back as ``model.output``.
"""

import keras
import numpy as np
import pytest

from dl_techniques.utils.deep_supervision import (
    create_inference_model_from_training_model,
    get_model_output_info,
)


def _model(kind: str) -> keras.Model:
    inputs = keras.Input((4,))
    a = keras.layers.Dense(3, name="a")(inputs)
    b = keras.layers.Dense(2, name="b")(inputs)
    outputs = {
        "list": [a, b],
        "tuple": (a, b),
        "dict": {"a": a, "b": b},
        "single": a,
    }[kind]
    return keras.Model(inputs, outputs)


@pytest.mark.parametrize("kind", ["list", "tuple", "dict"])
def test_multi_output_structures_are_deep_supervision(kind):
    info = get_model_output_info(_model(kind))
    assert info["num_outputs"] == 2
    assert info["has_deep_supervision"] is True
    assert [tuple(s) for s in info["output_shapes"]] == [(None, 3), (None, 2)]


def test_a_single_tensor_is_not_deep_supervision():
    info = get_model_output_info(_model("single"))
    assert info["num_outputs"] == 1 and info["has_deep_supervision"] is False


@pytest.mark.parametrize("kind", ["list", "tuple", "dict"])
def test_inference_model_exposes_only_the_primary_output(kind):
    training = _model(kind)
    inference = create_inference_model_from_training_model(training)
    out = inference(np.zeros((1, 4), "float32"))
    assert tuple(out.shape) == (1, 3)


def test_a_single_output_model_is_returned_unchanged():
    model = _model("single")
    assert create_inference_model_from_training_model(model) is model
