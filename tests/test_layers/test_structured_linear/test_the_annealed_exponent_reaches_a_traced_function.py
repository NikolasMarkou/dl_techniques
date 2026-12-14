"""``set_n_per_level`` must reach a traced function, and survive a save.

The exponents used to be a list of Python floats. A traced function captures a
float as a constant, so assigning a new one changed nothing that had already
been traced, and the value was rebuilt from the constructor's ``n`` on reload.
Measured on the shipped layer:

* a functional model's ``predict`` output was unchanged after
  ``set_n_per_level(12.0)``;
* a two-epoch ``fit`` whose callback set 2.0 then 40.0 logged 2.5207 and
  2.5202, while the eager loss at 40.0 on the same batch was 5.87;
* ``set_n_per_level((2.0, 8.0))`` followed by ``from_config(get_config())`` and
  ``build`` gave ``[4.0, 4.0]``.

The exponents are a non-trainable variable now, so every one of those three
behaves.
"""

import numpy as np
import pytest

import keras

from dl_techniques.layers.structured_linear.harmonic_dense import HarmonicDense
from dl_techniques.layers.structured_linear.hierarchical_harmonic import (
    HierarchicalHarmonicHead,
)


def _model(layer, shape=(16,)):
    inputs = keras.Input(shape)
    return keras.Model(inputs, layer(inputs)), layer


def test_a_traced_predict_sees_the_new_exponent():
    head = HierarchicalHarmonicHead(12, branching=(3, 4), n=2.0)
    model, head = _model(head)
    x = np.random.default_rng(0).normal(size=(8, 16)).astype("float32")

    before = model.predict(x, verbose=0)
    head.set_n_per_level(12.0)
    after = model.predict(x, verbose=0)

    assert float(np.abs(before - after).max()) > 1e-6, (
        "the traced predict function still uses the exponent it captured"
    )


def test_a_traced_evaluate_sees_the_new_exponent():
    head = HierarchicalHarmonicHead(12, branching=(3, 4), n=2.0)
    model, head = _model(head)
    model.compile(
        optimizer="adam",
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    x = np.random.default_rng(1).normal(size=(32, 16)).astype("float32")
    y = np.random.default_rng(2).integers(0, 12, size=(32,))

    model.fit(x, y, epochs=1, verbose=0)          # traces the train function
    before = model.evaluate(x, y, verbose=0)     # traces the test function
    head.set_n_per_level(40.0)
    after = model.evaluate(x, y, verbose=0)      # already traced

    assert abs(after - before) > 1e-3, (
        f"the traced evaluate function still uses the captured exponent "
        f"({before} -> {after})"
    )


def test_an_annealed_exponent_survives_a_save_and_load(tmp_path):
    head = HierarchicalHarmonicHead(12, branching=(3, 4), n=2.0)
    model, head = _model(head)
    head.set_n_per_level((2.0, 8.0))
    x = np.random.default_rng(3).normal(size=(8, 16)).astype("float32")
    before = model.predict(x, verbose=0)

    path = tmp_path / "annealed.keras"
    model.save(path)
    reloaded = keras.models.load_model(path)

    assert reloaded.layers[-1].effective_n == [2.0, 8.0]
    np.testing.assert_allclose(
        reloaded.predict(x, verbose=0), before, atol=1e-6, rtol=0
    )


def test_the_exponents_are_a_non_trainable_variable():
    head = HierarchicalHarmonicHead(12, branching=(3, 4))
    head.build((None, 16))
    names = [w.name for w in head.weights]
    assert any("exponents" in name for name in names), names
    assert not any("exponents" in w.name for w in head.trainable_weights)


def test_harmonic_dense_exposes_the_same_hook():
    layer = HarmonicDense(4)
    layer.build((None, 8))
    assert layer.num_levels == 1
    assert layer.effective_n == pytest.approx(8 ** 0.5)
    layer.set_n_per_level(12.0)
    assert layer.effective_n == 12.0
    layer.set_n_per_level([3.0])
    assert layer.effective_n == 3.0
    with pytest.raises(ValueError):
        layer.set_n_per_level([1.0, 2.0])
    with pytest.raises(ValueError):
        layer.set_n_per_level(0.0)


def test_a_traced_harmonic_dense_sees_the_new_exponent():
    layer = HarmonicDense(4, n=2.0)
    model, layer = _model(layer, shape=(8,))
    x = np.random.default_rng(4).normal(size=(6, 8)).astype("float32")
    before = model.predict(x, verbose=0)
    layer.set_n_per_level(20.0)
    after = model.predict(x, verbose=0)
    assert float(np.abs(before - after).max()) > 1e-6


def test_set_n_per_level_still_refuses_an_unbuilt_layer():
    with pytest.raises(ValueError, match="build"):
        HierarchicalHarmonicHead(12, branching=(3, 4)).set_n_per_level(2.0)
    with pytest.raises(ValueError, match="build"):
        HarmonicDense(4).set_n_per_level(2.0)
