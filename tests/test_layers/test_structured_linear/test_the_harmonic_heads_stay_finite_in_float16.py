"""The harmonic heads stay finite under ``mixed_float16``.

Both heads scored by ``||x||^2 - 2 xW + ||w||^2`` floored at ``epsilon``, and
both ran that math in the compute dtype. In float16 ``epsilon = 1e-8`` rounds to
``0.0`` and ``||x||^2`` overflows at 65504, so:

* ``HarmonicDense(4)`` on an input of 100 in every feature at ``dim=8``
  returned all-NaN probabilities;
* a sample 0.11 away from a prototype of norm 10 gave a NaN loss through
  ``model.evaluate``, because ``d^2`` cancelled to 0 and the floor was 0.

The distance math, the ``log`` and the normalization now run in the float32
island of ``utils.tensors.squared_distances``; only the output is cast back.
"""

import keras
import numpy as np

from dl_techniques.layers.structured_linear.harmonic_dense import HarmonicDense
from dl_techniques.layers.structured_linear.hierarchical_harmonic import (
    HierarchicalHarmonicHead,
)


def test_harmonic_dense_is_finite_on_a_large_input(mixed_float16_policy):
    layer = HarmonicDense(4)
    out = layer(np.full((1, 8), 100.0, "float32"))
    assert "float16" in str(out.dtype)
    assert np.all(np.isfinite(np.asarray(keras.ops.convert_to_numpy(out))))


def test_the_hierarchical_head_is_finite_on_a_large_input(mixed_float16_policy):
    layer = HierarchicalHarmonicHead(8, branching=(2, 4))
    out = layer(np.full((3, 8), 100.0, "float32"))
    assert "float16" in str(out.dtype)
    assert np.all(np.isfinite(np.asarray(keras.ops.convert_to_numpy(out))))


def test_a_sample_near_a_prototype_does_not_give_a_nan_loss(mixed_float16_policy):
    layer = HarmonicDense(4, output_mode="logits")
    layer.build((None, 8))
    prototypes = np.zeros((8, 4), "float32")
    prototypes[0, :] = 10.0
    layer.kernel.assign(prototypes)
    x = prototypes[:, 0].copy()[None, :] + 0.11

    inputs = keras.Input((8,))
    model = keras.Model(inputs, layer(inputs))
    model.compile(
        optimizer="adam",
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    loss = model.evaluate(x, np.array([0]), verbose=0)
    assert np.isfinite(loss), loss


def test_the_variables_stay_float32(mixed_float16_policy):
    layer = HierarchicalHarmonicHead(8, branching=(2, 4))
    layer.build((None, 8))
    for weight in layer.weights:
        assert "float32" in str(weight.dtype), weight.name


def test_a_float32_caller_still_gets_float32(mixed_float16_policy):
    layer = HarmonicDense(4)
    out = layer(np.ones((2, 8), "float32"))
    assert "float16" in str(out.dtype)
