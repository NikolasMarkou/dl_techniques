"""``MPSLayer`` is a matrix-product state, not a function of ``prod(x)``.

The shipped contraction was ``boundary = boundary @ (x_i * core_i)``. The scalar
``x_i`` factors out of every step, so the whole layer computed

    output = (prod_i x_i) * (ones @ core_1 @ ... @ core_n @ projection) + bias

The input entered only through the product of its features, which is not the
model of Stoudenmire and Schwab: there each feature is first lifted to a local
vector and each core carries a matching physical index. Measured on the shipped
layer: ``(output - bias) / prod(x)`` was constant to a relative spread of
4.9e-07 over 64 random inputs, an input with one zero feature returned exactly
the bias, and at the default init the layer was dead -- ``(max |output|,
max |grad cores|)`` of ``(0.0, 0.0)`` at ``input_dim=64``, because the chain of
small random matrices underflows.

Both facts are pinned here, so a later "simplification" back to the scalar
contraction goes red rather than quietly returning a rank-one function.
"""

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.structured_linear.mps_layer import MPSLayer


def _product_free_output(layer, x):
    """``(output - bias) / prod(x)``, the quantity the old layer made constant."""
    out = np.asarray(layer(x), dtype=np.float64)
    bias = np.asarray(tf.convert_to_tensor(layer.bias_weight), dtype=np.float64)
    return (out - bias) / np.prod(np.asarray(x, dtype=np.float64), axis=1, keepdims=True)


def test_the_output_depends_on_more_than_the_product_of_the_features():
    layer = MPSLayer(
        3,
        bond_dim=4,
        bias_initializer=keras.initializers.Constant(0.3),
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.7, seed=1),
    )
    x = np.random.default_rng(0).uniform(0.5, 1.5, (64, 6)).astype("float32")
    ratio = _product_free_output(layer, x)
    spread = float((ratio.std(axis=0) / np.abs(ratio.mean(axis=0))).max())
    assert spread > 1e-2, (
        f"(output - bias) / prod(x) is constant to {spread}: the input enters "
        f"only through the product of its features"
    )


def test_a_zero_feature_does_not_collapse_the_output_to_the_bias():
    layer = MPSLayer(3, bond_dim=4, bias_initializer="ones")
    x = np.ones((4, 6), dtype="float32")
    x[:, 2] = 0.0
    out = np.asarray(layer(x), dtype=np.float64)
    bias = np.asarray(tf.convert_to_tensor(layer.bias_weight), dtype=np.float64)
    assert float(np.abs(out - bias).max()) > 1e-3, (
        "a zero feature returned exactly the bias, so that feature multiplied "
        "the whole chain instead of selecting a local vector"
    )


def test_the_layer_is_alive_at_input_dim_64():
    layer = MPSLayer(10)
    x = np.random.default_rng(0).normal(size=(32, 64)).astype("float32")
    out = np.asarray(layer(x))
    assert float(np.abs(out).max()) > 1e-6, (
        f"the layer is dead at input_dim=64 (max |output| = "
        f"{float(np.abs(out).max())}): the chain underflows"
    )


def test_the_cores_receive_gradient_at_input_dim_64():
    layer = MPSLayer(10)
    x = tf.random.normal((8, 64))
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(tf.square(layer(x)))
    grad = tape.gradient(loss, layer.cores)
    assert grad is not None
    assert float(np.abs(np.asarray(grad)).max()) > 0.0, (
        "the cores receive no gradient at input_dim=64"
    )


def test_the_cores_carry_a_physical_index():
    layer = MPSLayer(4, bond_dim=8)
    layer.build((None, 6))
    assert tuple(layer.cores.shape) == (6, 2, 8, 8), (
        f"cores are {tuple(layer.cores.shape)}; the physical index is missing"
    )
    assert tuple(layer.projection.shape) == (8, 4)


def test_local_dim_one_keeps_a_linear_feature_map():
    layer = MPSLayer(4, bond_dim=8, local_dim=1)
    layer.build((None, 6))
    assert tuple(layer.cores.shape) == (6, 1, 8, 8)
    out = np.asarray(layer(np.random.default_rng(0).normal(size=(4, 6)).astype("float32")))
    assert np.all(np.isfinite(out))


def test_local_dim_is_validated():
    with pytest.raises(ValueError, match="local_dim"):
        MPSLayer(4, local_dim=3)
    with pytest.raises(ValueError, match="local_dim"):
        MPSLayer(4, local_dim=0)


def test_the_chain_length_does_not_underflow_the_boundary():
    """Per-step normalization: a long chain neither vanishes nor explodes."""
    for input_dim in (4, 64, 256):
        layer = MPSLayer(2, bond_dim=4, seed=0)
        x = np.random.default_rng(1).normal(size=(8, input_dim)).astype("float32")
        out = np.asarray(layer(x))
        assert np.all(np.isfinite(out)), input_dim
        assert float(np.abs(out).max()) > 1e-8, input_dim
