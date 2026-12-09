"""Guard: an implicit Keras mask passes through every activation, silently and unchanged.

``Embedding(mask_zero=True)`` and ``Masking`` attach a ``(batch, time)`` mask to a
``(batch, time, features)`` tensor. A layer that does not declare ``supports_masking``
makes Keras drop that mask and emit a ``UserWarning`` ("was passed an input with a mask
attached to it"), which the repo's ``filterwarnings = error::UserWarning`` turns into a
failure. A layer whose ``call`` has a parameter named ``mask`` is worse: Keras fills it with
the TIMESTEP mask, which the layer reads as a per-logit mask.

Measured on Keras 3.8 (plan-2026-12-09T143156-1f87a838, audit item B4):

* ``ScalableSoftmax`` and ``ProbabilityOutput('softmax' | 'ssmax')`` raise on a ``(B, T, C)``
  input when ``T != C``, and read the timestep mask as a per-logit mask when ``B == T == C``
  (Keras 3.8 aligns ``(B, T)`` against ``(B, T, C)`` from the right, so all three must be
  equal): rows still sum to 1 but whole class columns are zeroed, with no error.
* ``ProbabilityOutput`` raises for the six other types: it forwards the implicit mask and
  then refuses it.

Two claims, one test each, over every subject in ``registry_subjects``:

1. the output carries the same mask, no warning is recorded, and the values equal the call
   on the same tensor with no mask attached;
2. for every ``ProbabilityOutput`` type, each row of a masked ``(B, T, C)`` input sums to 1
   and the values equal the unmasked call, in a shape with ``T != C`` and in the
   ``B == T == C`` shape that corrupts silently (there the rows still sum to 1, so the
   equality check is the one that sees the zeroed classes).
"""

import warnings

import keras
import numpy as np
import pytest

from .registry_subjects import (
    PROBABILITY_IDS,
    build_subject,
    subject_params,
)

#: ``(batch, time, classes)``: the first has ``T != C``, the second ``B == T == C``.
_SHAPES = ((2, 6, 8), (8, 8, 8))


def _masked_input(batch: int, steps: int, features: int):
    """An ``Embedding(mask_zero=True)`` output with real padding in every other row."""
    rng = np.random.default_rng(3)
    ids = rng.integers(1, 40, size=(batch, steps))
    ids[::2, steps // 2:] = 0
    embedding = keras.layers.Embedding(
        40,
        features,
        mask_zero=True,
        embeddings_initializer=keras.initializers.RandomNormal(0.0, 1.0, seed=5),
    )
    return ids, embedding(ids)


def _unmasked(tensor):
    """The same values with no ``_keras_mask`` attached."""
    return keras.ops.convert_to_tensor(keras.ops.convert_to_numpy(tensor))


@pytest.mark.parametrize(
    "subject_id", subject_params("test_an_implicit_keras_mask_is_kept_without_a_warning")
)
def test_an_implicit_keras_mask_is_kept_without_a_warning(subject_id):
    layer = build_subject(subject_id)
    ids, masked = _masked_input(2, 6, 8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = layer(masked)

    user_warnings = [str(w.message)[:90] for w in caught if issubclass(w.category, UserWarning)]
    assert user_warnings == []
    mask = getattr(out, "_keras_mask", None)
    assert mask is not None, f"{subject_id} dropped the Keras mask"
    np.testing.assert_array_equal(keras.ops.convert_to_numpy(mask), ids != 0)
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(out),
        keras.ops.convert_to_numpy(layer(_unmasked(masked))),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "subject_id, shape",
    subject_params(
        "test_probability_output_rows_sum_to_one_on_a_masked_input",
        ids=PROBABILITY_IDS,
        variants=_SHAPES,
    ),
)
def test_probability_output_rows_sum_to_one_on_a_masked_input(subject_id, shape):
    batch, steps, classes = shape
    layer = build_subject(subject_id)
    _, masked = _masked_input(batch, steps, classes)

    out = keras.ops.convert_to_numpy(layer(masked))

    assert out.shape[:2] == (batch, steps)
    np.testing.assert_allclose(out.sum(axis=-1), 1.0, rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        out, keras.ops.convert_to_numpy(layer(_unmasked(masked))), rtol=0, atol=0
    )
