"""``squared_distances`` -- the shared float32 island behind every harmonic head.

Two properties are load-bearing and both are measured here: the result is
computed in at least float32 whatever the caller passes (a float16 head used to
produce all-NaN probabilities), and the kernel reduction runs over ``axis=-2``
so a plain ``(dim, P)`` kernel and a batched ``(B, dim, P)`` candidate stack
give the same answer.
"""

import keras
import numpy as np
import pytest
from numpy.testing import assert_allclose

from dl_techniques.utils.tensors import squared_distances


def _reference(x, kernel, epsilon):
    x = np.asarray(x, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    return np.maximum(
        np.sum(x ** 2, axis=-1, keepdims=True)
        - 2.0 * (x @ kernel)
        + np.sum(kernel ** 2, axis=-2, keepdims=True),
        epsilon,
    )


def test_it_matches_a_direct_difference_oracle():
    x = np.random.default_rng(0).normal(size=(5, 6)).astype("float32")
    kernel = np.random.default_rng(1).normal(size=(6, 3)).astype("float32")
    got = np.asarray(keras.ops.convert_to_numpy(squared_distances(x, kernel, 1e-8)))
    direct = np.maximum(
        ((x[:, None, :] - kernel.T[None, :, :]) ** 2).sum(-1), 1e-8
    )
    assert_allclose(got, direct, rtol=1e-4, atol=1e-5)
    assert_allclose(got, _reference(x, kernel, 1e-8), rtol=1e-4, atol=1e-5)


def test_a_batched_kernel_gives_the_same_answer():
    x = np.random.default_rng(2).normal(size=(4, 6)).astype("float32")
    kernel = np.random.default_rng(3).normal(size=(6, 3)).astype("float32")
    batched = np.stack([kernel] * 4)
    got = np.asarray(
        keras.ops.convert_to_numpy(
            squared_distances(x.reshape(4, 1, 6), batched, 1e-8)
        )
    )
    assert got.shape == (4, 1, 3)
    assert_allclose(got[:, 0], _reference(x, kernel, 1e-8), rtol=1e-4, atol=1e-5)


def test_a_float16_caller_is_computed_in_float32():
    x = keras.ops.convert_to_tensor(np.full((1, 8), 100.0, "float16"))
    kernel = keras.ops.convert_to_tensor(np.zeros((8, 4), "float16"))
    out = squared_distances(x, kernel, 1e-8)
    assert keras.ops.dtype(out) == "float32"
    assert np.all(np.isfinite(np.asarray(keras.ops.convert_to_numpy(out))))
    # The floor survives: epsilon=1e-8 is 0.0 in float16.
    assert float(np.asarray(keras.ops.convert_to_numpy(out)).min()) >= 1e-8


def test_a_float64_caller_stays_float64():
    x = keras.ops.convert_to_tensor(np.ones((2, 3), "float64"))
    kernel = keras.ops.convert_to_tensor(np.zeros((3, 2), "float64"))
    assert keras.ops.dtype(squared_distances(x, kernel, 1e-8)) == "float64"


@pytest.mark.parametrize("epsilon", [1e-8, 1e-3])
def test_the_floor_is_applied(epsilon):
    x = np.zeros((2, 3), "float32")
    kernel = np.zeros((3, 2), "float32")
    out = np.asarray(keras.ops.convert_to_numpy(squared_distances(x, kernel, epsilon)))
    assert_allclose(out, epsilon, rtol=1e-6, atol=0)
