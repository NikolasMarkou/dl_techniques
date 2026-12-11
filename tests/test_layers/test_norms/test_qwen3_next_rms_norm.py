"""Tests for ``Qwen3NextRMSNorm``, the ``(1 + scale)`` zeros-init RMSNorm of Qwen3-Next.

The reference is the Hugging Face transformers source fetched for plan
``plan-2026-12-11T133644-321957aa`` (``Qwen3NextRMSNorm(GemmaRMSNorm)``)::

    output = x * rsqrt(mean(x ** 2, -1) + eps) * (1 + weight)    # weight = zeros at init

No mean is subtracted. Each test below checks one clause of that sentence, plus the
package contracts (factory key, serialization, sibling-not-subclass, mixed precision).
"""

import keras
import numpy as np
import pytest

from dl_techniques.layers.norms import (
    MeanCenteredRMSNorm,
    Qwen3NextRMSNorm,
    RMSNorm,
    create_normalization_layer,
    get_normalization_info,
)
from dl_techniques.layers.norms.factory import _REGISTRY


def _reference(x, scale, axis, epsilon):
    """Float64 NumPy reference of the fetched formula, generalized to an axis tuple."""
    x = np.asarray(x, dtype=np.float64)
    mean_square = np.mean(x * x, axis=axis, keepdims=True)
    return x / np.sqrt(mean_square + epsilon) * (1.0 + np.asarray(scale, dtype=np.float64))


def _bits(tensor):
    return keras.ops.convert_to_numpy(tensor).view(np.uint32)


# (input shape, axis, broadcast shape of the scale against the input)
GRID = [
    ((4, 16), -1, (16,)),
    ((2, 5, 8), -1, (8,)),
    ((2, 3, 4, 6), -1, (6,)),
    ((2, 5, 8), (1, 2), (5, 8)),
    ((2, 3, 4, 6), (1, 2), (1, 3, 4, 1)),
]


@pytest.mark.parametrize("shape, axis, broadcast", GRID, ids=[f"{s}-ax{a}" for s, a, _ in GRID])
def test_the_output_matches_the_float64_reference_of_the_fetched_formula(shape, axis, broadcast):
    """Nonzero trained scale, an input with mean 3: the mean must NOT be subtracted."""
    rng = np.random.default_rng(17)
    x = (rng.normal(size=shape) + 3.0).astype("float32")
    layer = Qwen3NextRMSNorm(axis=axis)
    layer.build(shape)
    scale = rng.normal(scale=0.5, size=layer.scale.shape).astype("float32")
    layer.scale.assign(scale)

    got = keras.ops.convert_to_numpy(layer(x)).astype(np.float64)
    want = _reference(x, scale.reshape(broadcast), axis, 1e-6)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_the_scale_starts_at_zero_and_the_output_equals_plain_rms_without_scale_bit_for_bit():
    rng = np.random.default_rng(3)
    for shape, axis, _ in GRID:
        x = (rng.normal(size=shape) * 2.0 + 3.0).astype("float32")
        qwen = Qwen3NextRMSNorm(axis=axis)
        plain = RMSNorm(axis=axis, use_scale=False)
        out_qwen = qwen(x)
        assert np.all(keras.ops.convert_to_numpy(qwen.scale) == 0.0)
        np.testing.assert_array_equal(_bits(out_qwen), _bits(plain(x)))


def test_a_trained_scale_w_equals_rmsnorm_holding_one_plus_w():
    """The stored weight is the offset from 1, so weight decay pulls the gain towards 1."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, 7, 12)).astype("float32")
    w = rng.normal(size=(12,)).astype("float32")
    qwen = Qwen3NextRMSNorm()
    plain = RMSNorm()
    qwen.build(x.shape)
    plain.build(x.shape)
    qwen.scale.assign(w)
    plain.scale.assign(np.float32(1.0) + w)
    np.testing.assert_array_equal(_bits(qwen(x)), _bits(plain(x)))


def test_it_is_not_the_mean_centered_layer():
    """At init the two differ on any input with a nonzero mean (draft 17: 2.577 at mean 3)."""
    rng = np.random.default_rng(11)
    x = (rng.normal(size=(2, 4, 16)) + 3.0).astype("float32")
    diff = np.max(np.abs(
        keras.ops.convert_to_numpy(Qwen3NextRMSNorm()(x))
        - keras.ops.convert_to_numpy(MeanCenteredRMSNorm()(x))
    ))
    assert diff > 1.0


def test_the_default_configuration():
    layer = Qwen3NextRMSNorm()
    config = layer.get_config()
    assert config["axis"] == -1
    assert config["epsilon"] == 1e-6
    assert config["use_scale"] is True
    assert config["scale_initializer"]["class_name"] == "Zeros"


def test_it_is_a_sibling_not_a_subclass_of_either_rms_twin():
    layer = Qwen3NextRMSNorm()
    assert not isinstance(layer, RMSNorm)
    assert not isinstance(layer, MeanCenteredRMSNorm)
    assert not isinstance(RMSNorm(), Qwen3NextRMSNorm)


def test_the_factory_key_builds_it_with_the_factory_epsilon():
    layer = create_normalization_layer("qwen3_next_rms_norm", name="q")
    assert type(layer) is Qwen3NextRMSNorm
    assert layer.epsilon == 1e-6
    assert _REGISTRY["qwen3_next_rms_norm"].shape_preserving
    assert _REGISTRY["qwen3_next_rms_norm"].output_arity == 1
    assert "qwen3_next_rms_norm" in get_normalization_info()


def test_a_keras_archive_round_trip_keeps_weights_and_outputs(tmp_path):
    rng = np.random.default_rng(23)
    x = rng.normal(size=(2, 6, 10)).astype("float32")
    inputs = keras.Input((6, 10))
    model = keras.Model(inputs, Qwen3NextRMSNorm(axis=(1, 2), name="qn")(inputs))
    model.get_layer("qn").scale.assign(rng.normal(size=(6, 10)).astype("float32"))
    before = keras.ops.convert_to_numpy(model(x))

    path = str(tmp_path / "qwen3_next_rms_norm.keras")
    model.save(path)
    loaded = keras.models.load_model(path)

    assert type(loaded.get_layer("qn")) is Qwen3NextRMSNorm
    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(loaded.get_layer("qn").scale),
        keras.ops.convert_to_numpy(model.get_layer("qn").scale),
    )
    np.testing.assert_array_equal(keras.ops.convert_to_numpy(loaded(x)), before)


def test_mixed_float16_is_finite_and_keeps_the_compute_dtype():
    previous = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        rng = np.random.default_rng(29)
        x = (rng.normal(size=(2, 5, 8)) * 300.0).astype("float16")
        for axis in (-1, (1, 2)):
            layer = Qwen3NextRMSNorm(axis=axis)
            layer.build(x.shape)
            layer.scale.assign(rng.normal(size=layer.scale.shape).astype("float32"))
            out = layer(x)
            assert keras.backend.standardize_dtype(out.dtype) == "float16"
            assert np.all(np.isfinite(keras.ops.convert_to_numpy(out)))
    finally:
        keras.mixed_precision.set_global_policy(previous)


def test_a_non_positive_epsilon_is_refused():
    with pytest.raises(ValueError):
        Qwen3NextRMSNorm(epsilon=0.0)
