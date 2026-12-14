"""A head's default output is the one a ``from_logits=True`` loss trains on.

``"probs"`` returns ``exp(log_probs)``, and
``SparseCategoricalCrossentropy(from_logits=False)`` clips probabilities to
``[1e-7, 1 - 1e-7]`` before the log. On a confidently wrong sample that clip is
the whole story: the loss saturates at its ceiling and the gradient on the
prototypes is exactly zero, which is precisely where a head needs to learn.
Measured with four prototypes and a sample whose true class is the far one
(``p_true = 9.8e-37``):

===================  ==================  =========================
path                 loss                max |grad| on prototypes
===================  ==================  =========================
``"probs"``          16.118 (the ceiling)  0.0
``"log_probs"``      82.910              128.03
===================  ==================  =========================

The docs used to say the normalized output must NOT go to a ``from_logits=True``
loss because it "normalizes twice". Normalizing log-probabilities that already
sum to 1 is the identity, and the measured equality below is that identity.
"""

import keras
import numpy as np
import tensorflow as tf

from dl_techniques.layers.structured_linear.harmonic_dense import HarmonicDense
from dl_techniques.layers.structured_linear.hierarchical_harmonic import (
    HierarchicalHarmonicHead,
)

# Two prototypes in two dimensions, the true class (2) is the far one.
PROTOTYPES = np.array([[0, 10, 0, -10], [10, 0, -10, 0]], "float32")
X = tf.constant([[0.05, 9.9]])
Y = np.array([2])


def _head(mode):
    head = HierarchicalHarmonicHead(4, branching=(4,), n=16.0, output_mode=mode)
    head.build((None, 2))
    head.member_kernel.assign(PROTOTYPES)
    return head


def _loss_and_gradient(head, from_logits):
    with tf.GradientTape() as tape:
        loss = keras.losses.SparseCategoricalCrossentropy(from_logits=from_logits)(
            Y, head(X)
        )
    return float(loss), float(
        np.abs(tape.gradient(loss, head.member_kernel)).max()
    )


def test_the_default_output_trains_on_a_confidently_wrong_sample():
    head = _head("log_probs")
    loss, grad = _loss_and_gradient(head, from_logits=True)
    assert grad > 1.0, (
        f"the default output gives no gradient on a confidently wrong sample "
        f"(loss {loss}, max |grad| {grad})"
    )


def test_the_probs_path_is_the_one_that_loses_the_gradient():
    """Pinned, not fixed: ``probs`` is an inference output, not a training one."""
    head = _head("probs")
    loss, grad = _loss_and_gradient(head, from_logits=False)
    assert grad == 0.0, (
        f"the probs path no longer saturates (loss {loss}, max |grad| {grad}); "
        f"if the loss changed, this pin is stale"
    )
    assert loss == 16.11809539794922 or abs(loss - 16.118) < 1e-3


def test_a_from_logits_loss_on_the_default_output_is_the_direct_nll():
    head = _head("log_probs")
    log_probs = np.asarray(head(X), dtype=np.float64)
    direct = float(-log_probs[0, Y[0]])
    through_loss, _ = _loss_and_gradient(head, from_logits=True)
    np.testing.assert_allclose(through_loss, direct, atol=1e-5, rtol=0)


def test_the_default_mode_of_each_head_is_a_training_output():
    assert HierarchicalHarmonicHead(4).output_mode == "log_probs"
    assert HarmonicDense(4).output_mode == "logits"


def test_log_probs_and_logits_are_the_same_output():
    a = _head("log_probs")(X)
    b = _head("logits")(X)
    np.testing.assert_allclose(
        np.asarray(a), np.asarray(b), atol=0.0, rtol=0
    )


def test_harmonic_dense_log_probs_is_softmax_of_its_logits():
    layer = HarmonicDense(4, n=2.0, output_mode="logits")
    layer.build((None, 6))
    x = np.random.default_rng(0).standard_normal((3, 6)).astype("float32")
    logits = np.asarray(layer(x), dtype=np.float64)
    layer.output_mode = "log_probs"
    log_probs = np.asarray(layer(x), dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    expected = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    np.testing.assert_allclose(log_probs, expected, atol=1e-6, rtol=0)
