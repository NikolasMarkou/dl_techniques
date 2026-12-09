"""Single-claim guard: `RoutingProbabilitiesLayer` runs its tree at a never-narrow dtype FLOOR.

The claim under test, guide rule L-30: `_decision_logits` widens the decision
logits (and with them the log-sigmoids, the two table matmuls and the exp) to
`max(incoming_dtype, float32)`. Never to an absolute `float32`, and never to
nothing.

That single sentence has TWO independent failure directions, so this module
carries TWO independent guards. Each one is RED against the mutation its own
docstring names and GREEN against the other's -- they are not two spellings of
one assertion:

====================================  ==========================================  =========
mutation applied to `_decision_logits`  effect                                      RED guard
====================================  ==========================================  =========
`tree_dtype = "float32"`               floor becomes an absolute target; a float64  A
(the pre-fix form)                     policy is silently narrowed to float32
                                       precision and buys nothing

`tree_dtype = z.dtype`                 widening removed; under fp16 the sum of the  B
(no floor at all)                      log terms keeps three digits and `exp` of a
                                       log probability below about -17 is exactly
                                       zero, so leaves a float32 tree represents
                                       come out as 0.0
====================================  ==========================================  =========

**The oracle.** `path_product_oracle` is a float64 per-leaf path product written
from the definition of the tree, as a recursion over leaf intervals. It shares no
code with the layer's static `(pos, neg)` tables, with its `log_sigmoid`
matmuls, or with the clip the layer used before step 4 of
plan-2026-12-09T143156-1f87a838: it has no table, no bit arithmetic, no clip and
no renormalization, so it cannot agree with the layer by construction. The
previous oracle re-implemented the clip and the divide by the row sum and so
validated the layer against its own implementation.

**Why a separate file rather than `test_routing_probabilities.py`.** Both guards
mutate PROCESS-GLOBAL state -- the mixed-precision policy, and for guard A
`keras.backend.floatx()` as well. `tests/test_layers/conftest.py` says in its own
docstring why that restore belongs in exactly one narrow place; its `dtype_policy`
fixture deliberately does NOT touch `floatx`, which guard A requires (without it a
"float64" arm silently agrees with float32 to eight digits and the guard cannot
fail). Keeping these two in their own module keeps the extra `floatx` teardown
away from the several hundred default-policy parametrizations next door.

The `float64_policy` fixture guard A uses is NOT defined here: it lives in this
directory's `conftest.py`, which is also where its second consumer
(`test_the_gelu_constant_follows_the_input_dtype.py`) reads it from.
"""

import keras
import numpy as np
import pytest

from dl_techniques.layers.activations.routing_probabilities import (
    RoutingProbabilitiesLayer,
)

# --------------------------------------------------------------------------- #
# Shared fixture geometry.
#
# `output_dim=8` is `2 ** 3`, so `padded_output_dim == output_dim`: every leaf of
# the depth-3 tree is a real class and every node is live, which keeps guard A's
# geometry premise simple. (The oracle itself handles any `output_dim`.)
# --------------------------------------------------------------------------- #
INPUT_DIM = 16
OUTPUT_DIM = 8
NUM_DECISIONS = 3
BATCH = 64

# Guard A's tolerance, derived rather than tuned.
#
# The layer performs ~10 float64 roundings per leaf (one matmul of length 16, two
# log-sigmoids, two matmuls against 0/1 tables, a sum of 3 terms, an exp) on
# values bounded by 1; the oracle performs a handful of float64 sigmoids and 3
# products. Each contributes at most one float64 ulp, 2.220e-16, so agreement no
# worse than ~1e-15 is expected; 1e-12 leaves three orders of headroom for a
# backend `log_sigmoid`/`exp` that differs from NumPy's by a few ulp. The number
# that matters is the GAP to the failure it must catch: a tree that ran in
# float32 disagrees with a float64 reference by ~1e-07, five orders ABOVE this
# bound. Any value in [1e-14, 1e-09] would grade these two states identically;
# this is not a knife-edge threshold.
FLOAT64_AGREEMENT_ATOL = 1e-12

# Guard A's second, coarser criterion: the sum-to-one residual under a float64
# policy. The layer does not renormalize, so this is the raw residual of
# `exp(log p)`: float32's floor is ~1e-07, float64's ~1e-16.
FLOAT64_ROWSUM_ATOL = 1e-13


def stable_sigmoid(z):
    """Overflow-free logistic sigmoid on float64 input.

    The naive ``1/(1+exp(-z))`` overflows in ``exp`` at ``z`` around -710. The
    branch below evaluates the algebraically identical form whose exponent
    argument is always non-positive.

    :param z: real-valued array.
    :return: elementwise sigmoid, float64.
    :rtype: numpy.ndarray
    """
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def path_product_oracle(z, output_dim):
    """Leaf probabilities as a float64 per-leaf path product, from the definition.

    **Interface contract.** ``z``: array ``(batch, d)`` of decision logits;
    ``output_dim``: ``N`` with ``2**(d-1) < N <= 2**d``. Returns ``(batch, N)``
    float64 leaf probabilities. Raises nothing for valid input; an ``N`` outside
    that range gives a meaningless but defined result. Used by this file and by
    ``test_routing_probabilities.py``.

    Walks the binary tree over leaf intervals ``[lo, hi)``. The node splitting
    ``[lo, hi)`` at level ``k`` sends mass ``sigmoid(-z_k)`` left and
    ``sigmoid(z_k)`` right. A node whose right half holds no real class
    (``mid >= output_dim``) is forced left and multiplies the mass by 1. Leaf
    ``j`` ends up with the product over its path. No lookup table, no bit
    arithmetic, no clip, no renormalization.
    """
    z = np.asarray(z, dtype=np.float64)
    batch, depth = z.shape
    leaves = np.zeros((batch, output_dim))

    def walk(lo, hi, level, mass):
        if hi - lo == 1:
            leaves[:, lo] = mass
            return
        mid = (lo + hi) // 2
        if mid >= output_dim:
            walk(lo, mid, level + 1, mass)
            return
        walk(lo, mid, level + 1, mass * stable_sigmoid(-z[:, level]))
        walk(mid, hi, level + 1, mass * stable_sigmoid(z[:, level]))

    walk(0, 1 << depth, 0, np.ones(batch))
    return leaves


class TestTheDtypeFloorNeverNarrows:
    """The two directions of the L-30 floor, one guard each."""

    def test_float64_policy_actually_buys_float64_precision(self, float64_policy):
        """GUARD A. RED when the floor is replaced by an absolute `tree_dtype = "float32"`.

        This is the exact pre-fix form. It is invisible to every other test in
        this directory: the output dtype is still float64, nothing raises, and
        the sum-to-one invariant still holds to float32's ~1e-07 -- which is
        precisely the precision a float64 caller asked NOT to be given.
        """
        keras.utils.set_random_seed(0)
        x_np = np.random.default_rng(0).standard_normal(
            (BATCH, INPUT_DIM)
        ).astype("float64")
        x = keras.ops.convert_to_tensor(x_np)

        # Premise: without `set_floatx` this reads float32 and the whole guard
        # degenerates into a float32-vs-float32 comparison that cannot fail.
        assert keras.backend.standardize_dtype(x.dtype) == "float64", (
            "premise violated: the realised input dtype is not float64, so this "
            "guard is measuring the float32 path and cannot detect narrowing"
        )

        layer = RoutingProbabilitiesLayer(output_dim=OUTPUT_DIM, mode="trainable")
        y = layer(x)
        y_np = np.asarray(keras.ops.convert_to_numpy(y))

        assert keras.backend.standardize_dtype(y.dtype) == "float64"
        assert layer.num_decisions == NUM_DECISIONS, (
            f"geometry premise moved: num_decisions={layer.num_decisions}, the "
            f"reference below is written for {NUM_DECISIONS}"
        )
        assert layer.output_dim == layer.padded_output_dim, (
            "geometry premise moved: output_dim is no longer a power of two, so "
            "the mask-free reference below no longer describes this tree"
        )

        z = x_np @ np.asarray(
            keras.ops.convert_to_numpy(layer.kernel), dtype=np.float64
        )
        if layer.bias is not None:
            z = z + np.asarray(
                keras.ops.convert_to_numpy(layer.bias), dtype=np.float64
            )
        expected = path_product_oracle(z, layer.output_dim)
        max_dev = float(np.max(np.abs(y_np - expected)))
        assert max_dev < FLOAT64_AGREEMENT_ATOL, (
            f"the tree did NOT run in float64: max deviation from an independent "
            f"float64 reference is {max_dev:.6e}, above {FLOAT64_AGREEMENT_ATOL:.1e}. "
            f"A deviation near 1e-07 means the decision logits or the tables "
            f"were cast to an absolute float32 instead of the "
            f"max(incoming, float32) floor -- the L-30 defect."
        )

        rowsum_err = float(np.max(np.abs(y_np.sum(axis=-1) - 1.0)))
        assert rowsum_err < FLOAT64_ROWSUM_ATOL, (
            f"max|rowsum-1| is {rowsum_err:.6e} under a float64 policy, above "
            f"{FLOAT64_ROWSUM_ATOL:.1e}. The pre-fix reading was 8.381903e-08, "
            f"float32's floor: the float64 policy bought nothing."
        )

    def test_fp16_widening_still_protects_the_small_leaves(
        self, mixed_float16_policy
    ):
        """GUARD B. RED when the widening is deleted, i.e. `tree_dtype = z.dtype`.

        The hazard is exact: the smallest fp16 subnormal is 6e-08, so `exp` of a
        log probability below about -17 is exactly 0.0 in half precision, and the
        sum of the log terms keeps only three significant digits. A leaf whose
        probability float32 represents perfectly well (1e-26, say) is then
        returned as 0.0, and the row no longer sums to 1.

        This guard exists so the float64 fix cannot be "achieved" by simply
        deleting the cast.
        """
        keras.utils.set_random_seed(0)
        # Scale 3 makes the decision logits a few units wide: some leaves are
        # far below fp16's reach and far above float32's. (A scale of 1e3, which
        # saturated the old clipped sigmoid, would put them below float32's reach
        # too and prove nothing.) The inputs are fp16 and finite.
        x_np = (
            np.random.default_rng(0).standard_normal((BATCH, INPUT_DIM)) * 3.0
        ).astype("float16")
        assert np.all(np.isfinite(x_np)), (
            "premise violated: the fp16 INPUT is already non-finite, so any "
            "NaN in the output would be garbage-in-garbage-out, not a defect"
        )
        x = keras.ops.convert_to_tensor(x_np)
        assert keras.backend.standardize_dtype(x.dtype) == "float16"

        layer = RoutingProbabilitiesLayer(output_dim=OUTPUT_DIM, mode="trainable")
        y = layer(x)
        y_np = np.asarray(keras.ops.convert_to_numpy(y))

        # NON-VACUITY PREMISE. Without this the guard would pass for free on an
        # input whose leaves all fit in half precision. Computed from the
        # layer's weights in float64 by the independent oracle, whatever dtype
        # `call()` chose: some leaf must lie below fp16's reach and above
        # float32's smallest normal.
        z = np.asarray(x_np, dtype=np.float64) @ np.asarray(
            keras.ops.convert_to_numpy(layer.kernel), dtype=np.float64
        )
        if layer.bias is not None:
            z = z + np.asarray(
                keras.ops.convert_to_numpy(layer.bias), dtype=np.float64
            )
        truth = path_product_oracle(z, OUTPUT_DIM)
        n_beyond_fp16 = int(np.sum((truth > 1e-30) & (truth < 1e-8)))
        assert n_beyond_fp16 > 0, (
            "premise violated: no leaf lies between float32 and fp16 reach on "
            "this fixture, so a deleted widening could not zero any leaf and "
            "this guard would pass vacuously"
        )

        n_zero = int(np.sum((y_np == 0.0) & (truth > 1e-30)))
        assert n_zero == 0, (
            f"{n_zero} leaf-mass entries are EXACTLY 0.0 where float32 holds a "
            f"normal value ({n_beyond_fp16} leaves lie beyond fp16's reach). The "
            f"tree ran in float16: exp of a small log probability is 0.0 there. "
            f"The max(incoming, float32) widening is missing."
        )
        assert np.all(np.isfinite(y_np)), "fp16 path produced non-finite output"

        rowsum_err = float(np.max(np.abs(y_np.astype(np.float64).sum(axis=-1) - 1.0)))
        assert rowsum_err < 1e-05, (
            f"max|rowsum-1| is {rowsum_err:.6e} under mixed_float16; the tree "
            f"accumulation is no longer running at the float32 floor"
        )
