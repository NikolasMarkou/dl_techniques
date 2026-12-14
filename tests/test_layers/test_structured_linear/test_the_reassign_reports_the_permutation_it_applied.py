"""``reassign`` reports the permutation it applied to ``members``.

``reassign`` permutes the COLUMNS of the member kernel so each class keeps its
prototype. Optimizer slot variables for that weight (momentum, the two Adam
moments) are NOT permuted with it, so after a reassignment each class inherits
another class's accumulated statistics -- a mismatch the layer cannot see and
cannot repair, because it has no reference to the optimizer.

Returning the permutation is what lets a caller repair it: the callback that
owns the optimizer can permute or reset the slots. The key is additive;
``"moved"`` keeps its meaning and its type.
"""

import keras
import numpy as np

from dl_techniques.layers.structured_linear.hierarchical_harmonic import (
    HierarchicalHarmonicHead,
)


def test_reassign_returns_the_permutation():
    layer = HierarchicalHarmonicHead(12, branching=(4, 4))
    layer.build((None, 6))
    reps = np.random.default_rng(11).standard_normal((12, 6))
    out = layer.reassign(reps)

    assert set(out) >= {"moved", "permutation"}
    assert isinstance(out["moved"], int)
    permutation = np.asarray(out["permutation"])
    assert permutation.shape == (12,)
    assert sorted(permutation.tolist()) == list(range(12))


def test_the_permutation_is_the_new_slot_of_every_class():
    layer = HierarchicalHarmonicHead(12, branching=(4, 4))
    layer.build((None, 6))
    reps = np.random.default_rng(12).standard_normal((12, 6))
    out = layer.reassign(reps)

    slots = np.asarray(
        keras.ops.convert_to_numpy(layer.slot_of_class), dtype=np.int64
    )
    np.testing.assert_array_equal(np.asarray(out["permutation"]), slots)


def test_the_permutation_reproduces_the_kernel_move():
    """``new[:, permutation[c]] == old[:, old_slot[c]]``, the slot-permutation rule."""
    layer = HierarchicalHarmonicHead(12, branching=(4, 4))
    layer.build((None, 6))
    before = np.asarray(keras.ops.convert_to_numpy(layer.member_kernel), dtype=np.float64)
    old_slot = np.asarray(
        keras.ops.convert_to_numpy(layer.slot_of_class), dtype=np.int64
    )
    reps = np.random.default_rng(13).standard_normal((12, 6))

    out = layer.reassign(reps)
    after = np.asarray(keras.ops.convert_to_numpy(layer.member_kernel), dtype=np.float64)
    permutation = np.asarray(out["permutation"], dtype=np.int64)

    np.testing.assert_allclose(
        after[:, permutation], before[:, old_slot], atol=0.0, rtol=0
    )


def test_moved_counts_the_classes_the_permutation_moved():
    """``moved`` and ``permutation`` must describe the same step."""
    layer = HierarchicalHarmonicHead(12, branching=(4, 4))
    layer.build((None, 6))
    before = np.asarray(
        keras.ops.convert_to_numpy(layer.slot_of_class), dtype=np.int64
    )
    reps = np.random.default_rng(14).standard_normal((12, 6))
    out = layer.reassign(reps)
    permutation = np.asarray(out["permutation"], dtype=np.int64)

    assert out["moved"] == int(np.count_nonzero(permutation != before))
