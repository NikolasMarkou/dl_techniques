"""``HierarchicalCrystalLayer`` returns two different models, and says so.

With ``return_hierarchy=False`` the layer returns leaf logits, which a loss
turns into a FLAT softmax over every leaf. With ``return_hierarchy=True`` it
also returns ``joint_probabilities = P(macro) * P(micro | macro)``, a
hierarchical distribution. These are not the same model: the flat softmax
normalizes once over all leaves, the joint normalizes within each group and
multiplies by the group's probability.

Measured on 5000 random inputs (8 groups of 6, 32 dimensions): the two argmaxes
disagree on 7.0% of samples, and the mean total variation between the two
distributions is 0.048.

The dict also mixes logits and probabilities and offers no log-joint, so
training on the joint needs ``log(joint_probabilities)``, which underflows for
a confidently wrong sample exactly where the gradient is needed.
"""

import keras
import numpy as np

from dl_techniques.layers.structured_linear.hierarchical_crystal_layer import (
    HierarchicalCrystalLayer,
)


def _outputs():
    layer = HierarchicalCrystalLayer(8, 6, return_hierarchy=True, seed=0)
    x = np.random.default_rng(0).normal(size=(5000, 32)).astype("float32")
    return layer, x, layer(x)


def test_the_two_outputs_disagree_on_a_measurable_share_of_samples():
    _, _, out = _outputs()
    flat = keras.ops.softmax(out["micro_logits"], axis=-1)
    joint = out["joint_probabilities"]

    disagreement = float(
        (np.argmax(np.asarray(flat), -1) != np.argmax(np.asarray(joint), -1)).mean()
    )
    assert 0.01 < disagreement < 0.25, (
        f"the flat softmax over the leaf logits and the joint distribution "
        f"disagree on {disagreement:.3f} of samples; if they now agree, one of "
        f"the two models changed and this pin is stale"
    )

    variation = float(
        np.abs(np.asarray(flat) - np.asarray(joint)).sum(-1).mean() / 2.0
    )
    assert variation > 1e-3, (
        f"mean total variation {variation:.4f}: the two outputs are the same "
        f"distribution"
    )


def test_both_outputs_are_normalized():
    _, _, out = _outputs()
    np.testing.assert_allclose(
        np.asarray(out["joint_probabilities"]).sum(-1),
        np.ones(5000),
        atol=1e-5,
        rtol=0,
    )
    flat = keras.ops.softmax(out["micro_logits"], axis=-1)
    np.testing.assert_allclose(
        np.asarray(flat).sum(-1), np.ones(5000), atol=1e-5, rtol=0
    )


def test_the_default_output_is_the_leaf_logits():
    layer = HierarchicalCrystalLayer(8, 6, seed=0)
    x = np.random.default_rng(0).normal(size=(16, 32)).astype("float32")
    out = layer(x)
    assert not isinstance(out, dict)
    assert tuple(np.asarray(out).shape) == (16, 48)


def test_the_docstring_says_which_output_to_train_on():
    doc = HierarchicalCrystalLayer.__doc__ or ""
    lowered = doc.lower()
    assert "flat softmax" in lowered, (
        "the class docstring must say that the two outputs are different models"
    )
    assert "log(joint_probabilities)" in doc or "log of the joint" in lowered
