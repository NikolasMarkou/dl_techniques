"""``beam_call`` must trace with an unknown batch size.

The final reshape built its target from the STATIC ``inputs.shape[:-1]``. Under
``tf.function`` with ``TensorSpec((None, 16))`` that tuple holds ``None``, and
``ops.reshape(probs, (None, k * S1))`` raises
``TypeError: Failed to convert elements of (None, 8) to Tensor``.

The package already has the pattern for this: build the target by tuple
concatenation over ``ops.shape(inputs)``, whose elements are Python ints eagerly
and symbolic scalars when traced.
"""

import numpy as np
import tensorflow as tf

from dl_techniques.layers.structured_linear.hierarchical_harmonic import (
    HierarchicalHarmonicHead,
)


def test_beam_call_traces_with_an_unknown_batch_size():
    head = HierarchicalHarmonicHead(12, branching=(3, 4))
    head.build((None, 16))
    traced = tf.function(
        lambda v: head.beam_call(v, 2),
        input_signature=[tf.TensorSpec((None, 16), tf.float32)],
    )
    probs, ids = traced(tf.ones((5, 16)))
    assert tuple(probs.shape) == (5, 8)
    assert tuple(ids.shape) == (5, 8)


def test_the_traced_beam_call_matches_the_eager_one():
    head = HierarchicalHarmonicHead(12, branching=(3, 4))
    head.build((None, 16))
    x = np.random.default_rng(0).standard_normal((5, 16)).astype("float32")
    eager_probs, eager_ids = head.beam_call(x, 2)
    traced = tf.function(
        lambda v: head.beam_call(v, 2),
        input_signature=[tf.TensorSpec((None, 16), tf.float32)],
    )
    traced_probs, traced_ids = traced(x)
    np.testing.assert_allclose(
        np.asarray(traced_probs), np.asarray(eager_probs), atol=1e-6, rtol=0
    )
    np.testing.assert_array_equal(np.asarray(traced_ids), np.asarray(eager_ids))


def test_beam_call_still_handles_a_rank_three_input():
    """The fix must not flatten a leading axis the caller supplied."""
    head = HierarchicalHarmonicHead(12, branching=(3, 4))
    head.build((None, 16))
    x = np.random.default_rng(1).standard_normal((2, 3, 16)).astype("float32")
    probs, ids = head.beam_call(x, 2)
    assert tuple(probs.shape) == (2, 3, 8)
    assert tuple(ids.shape) == (2, 3, 8)
