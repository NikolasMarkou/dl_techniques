"""The straight-through estimator must not freeze half the latent weights.

``ste_clip_gradient`` masks the gradient where the SCALED tensor leaves
``[min, max]``. With the default ``weight_scale_method="abs_mean"`` the weights
are scaled by ``1 / mean|W|``, so every weight with ``|w| > mean|W|`` sits
outside ``[-1, 1]`` and receives no gradient at all. Its only way back was
``gamma`` moving, and ``gamma`` is under ``stop_gradient``.

Measured on the shipped layer: 49.2% of the kernel entries had exactly zero
gradient, and after 300 SGD steps 37.9% of the latent weights had never moved
(final loss 30.3, against 0% and 20.8 with the mask off). BitNet's formulation
``w + (quant(w) - w).detach()`` does not mask.

The mask is now per operand: ``ste_clip_gradient`` keeps its meaning and its
default for ACTIVATIONS, and ``ste_clip_weight_gradient`` defaults to ``False``.
"""

import keras
import numpy as np
import tensorflow as tf

from dl_techniques.layers.structured_linear.bitlinear_layer import BitLinear


def _zero_gradient_fraction(layer):
    x = tf.random.normal((64, 32), seed=0)
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(tf.square(layer(x)))
    grad = tape.gradient(loss, layer.kernel)
    return float((np.asarray(grad) == 0).mean())


def test_the_default_does_not_freeze_any_latent_weight():
    layer = BitLinear(16)
    layer.build((None, 32))
    assert _zero_gradient_fraction(layer) == 0.0


def test_the_weight_mask_is_still_available_and_still_freezes_half():
    """Pinned so the interaction stays visible: abs_mean plus the mask."""
    layer = BitLinear(16, ste_clip_weight_gradient=True)
    layer.build((None, 32))
    fraction = _zero_gradient_fraction(layer)
    assert 0.3 < fraction < 0.7, (
        f"the weight mask froze {fraction:.3f} of the kernel; the abs_mean "
        f"scaling is what puts half the weights outside [-1, 1]"
    )


def test_abs_max_scaling_does_not_freeze_anything_even_with_the_mask():
    layer = BitLinear(
        16, ste_clip_weight_gradient=True, weight_scale_method="abs_max"
    )
    layer.build((None, 32))
    assert _zero_gradient_fraction(layer) == 0.0


def test_the_activation_mask_is_unchanged():
    """``ste_clip_gradient`` still masks the ACTIVATIONS, by default."""
    assert BitLinear(16).ste_clip_gradient is True
    assert BitLinear(16).ste_clip_weight_gradient is False


def test_no_latent_weight_stays_frozen_over_a_short_run():
    x = np.random.default_rng(0).normal(size=(128, 32)).astype("float32")
    target = x @ np.random.default_rng(1).normal(size=(32, 16)).astype("float32")

    layer = BitLinear(16, use_bias=False)
    layer.build((None, 32))
    start = np.asarray(keras.ops.convert_to_numpy(layer.kernel)).copy()
    optimizer = keras.optimizers.SGD(learning_rate=0.05)

    for _ in range(60):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(layer(x) - target))
        grads = tape.gradient(loss, layer.trainable_variables)
        optimizer.apply_gradients(zip(grads, layer.trainable_variables))

    end = np.asarray(keras.ops.convert_to_numpy(layer.kernel))
    frozen = float((end == start).mean())
    assert frozen == 0.0, (
        f"{frozen:.3f} of the latent weights never moved: the straight-through "
        f"mask is still cutting the gradient to the saturated half"
    )


def test_the_config_round_trips_the_new_flag():
    layer = BitLinear(16, ste_clip_weight_gradient=True)
    config = layer.get_config()
    assert config["ste_clip_weight_gradient"] is True
    assert config["ste_clip_gradient"] is True
    rebuilt = BitLinear.from_config(config)
    assert rebuilt.ste_clip_weight_gradient is True


def test_the_forward_value_is_unchanged_by_the_flag():
    """The mask is a backward-pass property; the forward grid must not move."""
    layer = BitLinear(8, ste_clip_weight_gradient=True, seed=0)
    layer.build((None, 16))
    x = np.random.default_rng(2).normal(size=(8, 16)).astype("float32")
    masked = np.asarray(layer(x))
    layer.ste_clip_weight_gradient = False
    unmasked = np.asarray(layer(x))
    np.testing.assert_allclose(masked, unmasked, atol=0.0, rtol=0)
