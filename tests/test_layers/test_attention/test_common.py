"""
Unit tests for `dl_techniques.layers.attention.common`.

Scope: the shared, class-free primitives of the ``layers/attention`` package —
with the emphasis squarely on :func:`apply_attention_mask`, the fp16-safe additive
mask-bias builder that ten masked attention layers are about to adopt.

**Why these tests are shaped the way they are.**

1.  ``MASK_BIAS_VALUE = -1e9`` is NOT dtype-independent: ``np.float16(-1e9)`` is
    ``-inf``. Every fp16 assertion below is therefore preceded (in
    :class:`TestMaskBiasValueIsTheActualHazard`) by an explicit **anti-vacuity**
    check that the constant really does overflow to ``-inf`` in fp16. Without it a
    "passing" fp16 test proves nothing — it might be passing because the hazard was
    never reached (`plans/LESSONS.md`: an ``N=7`` test once hid an fp16 ``-inf``
    that only appeared at ``N >= 512``).
2.  Every fp16 assertion has a ``float32`` (and ``float64``) **control on the same
    input**, supplied by the shared ``dtype_policy`` fixture in
    ``tests/test_layers/conftest.py``. "fp16 is noisy" must never be able to
    masquerade as "the NaN bug is detected".
3.  Sizes are realistic (``_N = 512`` keys), not toy, for anything that feeds a
    softmax.

The specific defect under guard is the arithmetic form
``logits + (1 - keep) * MASK_BIAS_VALUE`` evaluated in the COMPUTE dtype: under
``mixed_float16`` that is ``0 * -inf = NaN`` at every **unmasked** position, i.e. it
destroys the whole batch even when nothing is masked. ``apply_attention_mask`` must
be structurally immune (``ops.where`` in ``mask_dtype(...)``), and these tests were
observed FAILING against exactly that arithmetic form injected into the helper body.
"""

import keras
import numpy as np
import pytest
from keras import ops

from dl_techniques.layers.attention.common import (
    MASK_BIAS_VALUE,
    NON_LOGIT_PROBABILITY_TYPES,
    apply_attention_mask,
    compute_attention_scale,
    create_qk_norms,
    dtype_name,
    mask_dtype,
    merge_heads,
    probability_axis,
    split_heads,
    ssmax_logit_mask,
    validate_head_divisibility,
    validate_logit_probability_type,
)
from tests.layer_naming import PublicAutoName

# ---------------------------------------------------------------------
# Shapes. `_N` is deliberately large: a masked-softmax hazard that only bites at
# a realistic key count is exactly the kind this suite exists to catch.
# ---------------------------------------------------------------------

_B, _H, _N = 2, 4, 512


def _compute_dtype() -> str:
    """Compute dtype implied by the CURRENT global policy (``float16`` under mixed)."""
    return keras.mixed_precision.global_policy().compute_dtype


def _logits(seed: int = 0) -> np.ndarray:
    """A ``(B, H, N, N)`` block of float32 logits, deterministic."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((_B, _H, _N, _N)).astype("float32") * 4.0


def _as_compute(x: np.ndarray):
    """Round-trip ``x`` through the compute dtype and return (tensor, float32 view).

    Returning the round-tripped float32 view is what lets the expected-value
    reference be built WITHOUT any fp16 rounding slack: the reference is computed
    from the very same bits the helper receives.
    """
    cd = _compute_dtype()
    x_c = x.astype(cd)
    return ops.convert_to_tensor(x_c), x_c.astype("float32")


# ---------------------------------------------------------------------
# Anti-vacuity: prove the hazard is real before testing the defence against it.
# ---------------------------------------------------------------------


class TestMaskBiasValueIsTheActualHazard:
    """The constant must be finite in float32 and ``-inf`` in float16.

    If either of these ever stops holding, every fp16 test below silently stops
    testing anything and must be re-derived.
    """

    def test_fp16_cast_of_mask_bias_value_is_negative_infinity(self):
        with np.errstate(over="ignore"):
            in_fp16 = np.float16(MASK_BIAS_VALUE)
        assert np.isneginf(in_fp16), (
            f"anti-vacuity FAILED: np.float16({MASK_BIAS_VALUE}) == {in_fp16}, not -inf. "
            "The fp16 tests in this file are then vacuous and must be redesigned."
        )

    def test_mask_bias_value_is_finite_in_float32_and_float64(self):
        assert np.isfinite(np.float32(MASK_BIAS_VALUE))
        assert np.isfinite(np.float64(MASK_BIAS_VALUE))

    def test_zero_times_fp16_bias_is_nan(self):
        """The exact arithmetic that the helper must never perform."""
        with np.errstate(over="ignore", invalid="ignore"):
            product = np.float16(0.0) * np.float16(MASK_BIAS_VALUE)
        assert np.isnan(product), (
            "anti-vacuity FAILED: `0 * float16(MASK_BIAS_VALUE)` is not NaN, so the "
            "`(1 - keep) * MASK_BIAS_VALUE` failure mode is not reproducible here."
        )


# ---------------------------------------------------------------------
# The dtype floor.
# ---------------------------------------------------------------------


class TestMaskDtype:
    """``mask_dtype`` is a pure selector: at least float32, float64 honored."""

    @pytest.mark.parametrize(
        "compute, expected",
        [
            ("float16", "float32"),
            ("bfloat16", "float32"),
            ("float32", "float32"),
            ("float64", "float64"),
        ],
    )
    def test_floor(self, compute, expected):
        assert mask_dtype(compute) == expected


# ---------------------------------------------------------------------
# apply_attention_mask
# ---------------------------------------------------------------------


class TestApplyAttentionMaskDtypeContract:
    """Return dtype: ``mask_dtype`` by default, the requested dtype on request."""

    def test_default_out_dtype_is_the_mask_dtype(self, dtype_policy):
        logits, _ = _as_compute(_logits())
        keep = ops.ones((_B, 1, 1, _N), dtype="float32")

        out = apply_attention_mask(logits, keep)

        expected = mask_dtype(_compute_dtype())
        assert keras.backend.standardize_dtype(out.dtype) == expected, (
            f"default out_dtype must be mask_dtype({_compute_dtype()!r}) == {expected!r}, "
            f"got {out.dtype!r}. Returning the compute dtype by default would re-create "
            "`-inf` in fp16 at the caller."
        )

    def test_explicit_out_dtype_is_honored(self, dtype_policy):
        cd = _compute_dtype()
        logits, logits_f32 = _as_compute(_logits())
        keep = ops.ones((_B, 1, 1, _N), dtype="float32")

        out = apply_attention_mask(logits, keep, out_dtype=cd)

        assert keras.backend.standardize_dtype(out.dtype) == cd
        # An all-ones keep masks nothing, so the cast back is lossless-by-construction
        # in every dtype: the result must be the input, exactly.
        np.testing.assert_allclose(
            ops.convert_to_numpy(out).astype("float32"), logits_f32, rtol=0, atol=0
        )


class TestApplyAttentionMaskFiniteness:
    """The core guard: no NaN / no Inf under ANY global dtype policy."""

    def test_all_ones_keep_masks_nothing_and_stays_finite(self, dtype_policy):
        """The hopfield catastrophe: an all-ones mask NaN-ed the entire batch.

        Under the arithmetic form this is ``0 * -inf`` at EVERY position.
        """
        logits, logits_f32 = _as_compute(_logits(seed=1))
        keep = ops.ones((_B, 1, 1, _N), dtype="float32")

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep)).astype("float32")

        assert np.isnan(out).sum() == 0, f"{np.isnan(out).sum()}/{out.size} NaN"
        assert np.isinf(out).sum() == 0, f"{np.isinf(out).sum()}/{out.size} Inf"
        np.testing.assert_allclose(out, logits_f32, rtol=0, atol=0)

    def test_partial_mask_matches_the_reference_bias(self, dtype_policy):
        logits, logits_f32 = _as_compute(_logits(seed=2))
        keep_np = np.ones((_B, 1, 1, _N), dtype="float32")
        keep_np[:, :, :, _N // 2:] = 0.0                       # mask the second half
        keep = ops.convert_to_tensor(keep_np)

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep)).astype("float32")

        assert np.all(np.isfinite(out)), (
            f"{(~np.isfinite(out)).sum()}/{out.size} non-finite entries under policy "
            f"{dtype_policy!r}"
        )
        ref = np.where(keep_np > 0.0, logits_f32, logits_f32 + MASK_BIAS_VALUE)
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

    def test_causal_mask_stays_finite(self, dtype_policy):
        logits, _ = _as_compute(_logits(seed=3))
        causal = np.tril(np.ones((_N, _N), dtype="float32"))[None, None, :, :]
        keep = ops.convert_to_tensor(causal)

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep)).astype("float32")

        assert np.all(np.isfinite(out))

    def test_fully_masked_row_is_finite(self, dtype_policy):
        """A row that keeps NOTHING must still be finite, not NaN.

        Two independent defences make this true and this test passes under either, so
        it is deliberately a pure finiteness/normalization assertion: the ``out_dtype``
        default keeps the row in ``mask_dtype`` where ``-1e9`` is finite, and (since
        step 4c) the ``rescue_axis`` default means the all-``-1e9`` row is not even
        FORMED. What the rescue specifically changes — the row's VALUES — is asserted
        in :class:`TestApplyAttentionMaskRescueAxis`, not here.
        """
        logits, _ = _as_compute(_logits(seed=4))
        keep_np = np.ones((_B, 1, _N, _N), dtype="float32")
        keep_np[:, :, 0, :] = 0.0                              # query row 0 keeps nothing
        keep = ops.convert_to_tensor(keep_np)

        biased = apply_attention_mask(logits, keep)
        probs = ops.convert_to_numpy(ops.softmax(biased, axis=-1)).astype("float32")

        assert np.all(np.isfinite(probs)), (
            f"{(~np.isfinite(probs)).sum()} non-finite softmax entries for a "
            f"fully-masked row under policy {dtype_policy!r}"
        )
        np.testing.assert_allclose(probs[:, :, 0, :].sum(axis=-1), 1.0, rtol=1e-5,
                                   atol=1e-5)

    def test_masked_positions_receive_no_softmax_mass(self, dtype_policy):
        """Semantic guard: the bias must actually suppress the masked positions."""
        logits, _ = _as_compute(_logits(seed=5))
        keep_np = np.ones((_B, 1, 1, _N), dtype="float32")
        keep_np[:, :, :, ::2] = 0.0                            # mask every other key
        keep = ops.convert_to_tensor(keep_np)

        probs = ops.convert_to_numpy(
            ops.softmax(apply_attention_mask(logits, keep), axis=-1)
        ).astype("float32")

        assert np.all(np.isfinite(probs))
        masked_mass = probs[:, :, :, ::2].sum()
        assert masked_mass == pytest.approx(0.0, abs=1e-6), (
            f"masked positions carry {masked_mass} probability mass; the additive bias "
            "did not suppress them"
        )
        np.testing.assert_allclose(probs.sum(axis=-1), 1.0, rtol=1e-5, atol=1e-5)


class TestApplyAttentionMaskKeepDtypes:
    """`keep` arrives as bool, int32, float32 or the compute dtype across the sites."""

    @pytest.mark.parametrize("keep_dtype", ["bool", "int32", "float32", "compute"])
    def test_keep_dtype_is_accepted_and_gives_the_same_answer(
        self, dtype_policy, keep_dtype
    ):
        logits, logits_f32 = _as_compute(_logits(seed=6))
        keep_np = np.ones((_B, 1, 1, _N), dtype="float32")
        keep_np[:, :, :, -8:] = 0.0

        resolved = _compute_dtype() if keep_dtype == "compute" else keep_dtype
        keep = ops.convert_to_tensor(keep_np.astype(resolved))

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep)).astype("float32")

        assert np.all(np.isfinite(out))
        ref = np.where(keep_np > 0.0, logits_f32, logits_f32 + MASK_BIAS_VALUE)
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)


class TestApplyAttentionMaskBroadcasting:
    """`keep` may arrive at any rank BROADCASTABLE against `logits`; result is logits-shaped.

    The helper does no ``expand_dims`` / ``reshape`` / ``repeat`` of its own (invariant
    I3: each of the ten call sites owns — and keeps — its own broadcast and cast order).
    So the ranks exercised here are the *already-broadcastable* ones a site produces,
    and the last test pins the consequence: a raw ``(B, N)`` padding mask is NOT
    broadcastable against ``(B, H, N, N)`` and raises loudly rather than mis-masking.
    """

    @pytest.mark.parametrize("rank", [2, 3, 4])
    def test_broadcast_from_rank(self, dtype_policy, rank):
        logits, logits_f32 = _as_compute(_logits(seed=7))

        base = np.ones((_N,), dtype="float32")
        base[-16:] = 0.0
        if rank == 2:
            keep_np = np.tril(np.ones((_N, _N), dtype="float32"))      # (N, N) causal
        elif rank == 3:
            keep_np = base[None, None, :]                              # (1, 1, N)
        else:
            keep_np = np.broadcast_to(base, (_B, _N)).copy()[:, None, None, :]

        broadcast = np.broadcast_to(keep_np, (_B, _H, _N, _N))

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, ops.convert_to_tensor(keep_np))
        ).astype("float32")

        assert out.shape == (_B, _H, _N, _N)
        assert np.all(np.isfinite(out)), (
            f"non-finite result for rank-{rank} keep under policy {dtype_policy!r}"
        )
        ref = np.where(broadcast > 0.0, logits_f32, logits_f32 + MASK_BIAS_VALUE)
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

    def test_unbroadcastable_keep_raises_rather_than_mis_masking(self, dtype_policy):
        """A raw ``(B, N)`` mask must FAIL, not silently align on the wrong axes.

        This is the invariant-I3 contract made observable: the site is responsible for
        expanding ``(B, N)`` to ``(B, 1, 1, N)``, and forgetting to do so is a loud
        error rather than a mask applied to the query axis.
        """
        logits, _ = _as_compute(_logits(seed=71))
        keep = ops.convert_to_tensor(np.ones((_B, _N), dtype="float32"))

        with pytest.raises(Exception, match="(?i)broadcast"):
            ops.convert_to_numpy(apply_attention_mask(logits, keep))


class TestApplyAttentionMaskDoesNoPolarityInference:
    """Invariant I2: `keep` is taken EXACTLY as given — no guessing, ever."""

    def test_inverting_the_predicate_inverts_the_masking(self, dtype_policy):
        logits, logits_f32 = _as_compute(_logits(seed=8))
        keep_np = np.zeros((_B, 1, 1, _N), dtype="float32")
        keep_np[:, :, :, : _N // 4] = 1.0
        keep = ops.convert_to_tensor(keep_np)
        inverted = ops.convert_to_tensor(1.0 - keep_np)

        a = ops.convert_to_numpy(apply_attention_mask(logits, keep)).astype("float32")
        b = ops.convert_to_numpy(apply_attention_mask(logits, inverted)).astype("float32")

        np.testing.assert_allclose(
            a, np.where(keep_np > 0.0, logits_f32, logits_f32 + MASK_BIAS_VALUE),
            rtol=1e-6, atol=1e-6,
        )
        np.testing.assert_allclose(
            b, np.where(keep_np > 0.0, logits_f32 + MASK_BIAS_VALUE, logits_f32),
            rtol=1e-6, atol=1e-6,
        )

    def test_boolean_predicate_is_used_directly(self, dtype_policy):
        """`capsule_routing_attention.py` passes a raw boolean — no `> 0` at the site."""
        logits, logits_f32 = _as_compute(_logits(seed=9))
        keep_np = np.zeros((_B, 1, 1, _N), dtype="bool")
        keep_np[:, :, :, 3:] = True

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, ops.convert_to_tensor(keep_np))
        ).astype("float32")

        ref = np.where(keep_np, logits_f32, logits_f32 + MASK_BIAS_VALUE)
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)


class TestApplyAttentionMaskRescueAxis:
    """The fully-masked-row rescue, which is ON BY DEFAULT (step 4c, decisions.md D-009).

    ``rescue_axis`` hoists into this helper the predicate-level rescue that
    ``capsule_routing_attention.py`` used to own alone (D-006): a slice of ``keep``
    that keeps NOTHING is treated as keeping EVERYTHING, so an all-``MASK_BIAS_VALUE``
    row — ``-inf`` in fp16, hence ``softmax(all -inf) = 0/0 = NaN`` — is never FORMED.

    Step 4b landed it as an opt-in defaulting to ``None`` so un-migrated sites stayed
    byte-identical; step 4c flipped that on the user's direction ("I care about
    correctness, not backwards compatibility"). Two properties matter as much as the
    rescue itself and are asserted here:

    *   the DEFAULT rescues — a call that passes no ``rescue_axis`` at all gets the
        finite, uniform answer rather than an all-``-inf`` row
        (``test_the_default_rescues``), and ``None`` is now the explicit OPT-OUT
        (``test_the_explicit_opt_out_does_not_rescue``);
    *   the axis is **honored, not hardcoded** — ``test_a_non_last_rescue_axis_is_honored``
        rescues along ``-2`` and would pass just as happily if the implementation
        ignored the argument and always used ``-1``... which is exactly why it asserts
        the ``-1`` answer is DIFFERENT.
    """

    @staticmethod
    def _keep_with_a_dead_row():
        """``(B, 1, N, N)`` float32 keep mask whose query row 0 keeps nothing."""
        keep_np = np.ones((_B, 1, _N, _N), dtype="float32")
        keep_np[:, :, 0, :] = 0.0
        return keep_np

    def test_the_default_rescues(self, dtype_policy):
        """The step-4c flip: NO ``rescue_axis`` argument still rescues the dead row.

        Observed FAILING on the step-4b code (where the default was ``None``): the
        dead row came back as ``logits + MASK_BIAS_VALUE`` everywhere, so the
        ``assert_allclose`` against the UNBIASED logits fired with a ~1e9 mismatch.
        """
        logits, logits_f32 = _as_compute(_logits(seed=11))
        keep = ops.convert_to_tensor(self._keep_with_a_dead_row())

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep)).astype("float32")

        assert np.all(np.isfinite(out)), (
            f"{(~np.isfinite(out)).sum()}/{out.size} non-finite entries under "
            f"{dtype_policy!r}"
        )
        np.testing.assert_allclose(
            out[:, :, 0, :],
            np.broadcast_to(logits_f32[:, :, 0, :], out[:, :, 0, :].shape),
            rtol=0,
            atol=0,
            err_msg=(
                "a default-argument call did NOT rescue the fully-masked row: the "
                "rescue must be the DEFAULT, with `rescue_axis=None` the opt-out"
            ),
        )

    def test_the_default_is_byte_identical_to_the_explicit_rescue_axis(
        self, dtype_policy
    ):
        """The default is exactly ``rescue_axis=-1``, not merely 'close to' it."""
        logits, _ = _as_compute(_logits(seed=12))
        keep = ops.convert_to_tensor(self._keep_with_a_dead_row())

        default = ops.convert_to_numpy(apply_attention_mask(logits, keep))
        explicit = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=-1)
        )
        np.testing.assert_array_equal(default, explicit)

    def test_the_explicit_opt_out_does_not_rescue(self, dtype_policy):
        """``rescue_axis=None`` is the documented OPT-OUT and must still work.

        A site that genuinely wants a fully-masked row to stay fully biased (so a bad
        mask is a loud NaN rather than finite garbage) must be able to ask for it.
        This is the same assertion the pre-4c ``test_the_default_does_not_rescue``
        made, re-aimed at the explicit opt-out instead of at the default.
        """
        logits, logits_f32 = _as_compute(_logits(seed=11))
        keep = ops.convert_to_tensor(self._keep_with_a_dead_row())

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=None)
        ).astype("float32")

        dead = out[:, :, 0, :]
        expected = np.broadcast_to(
            logits_f32[:, :, 0, :] + MASK_BIAS_VALUE, dead.shape
        )
        np.testing.assert_allclose(dead, expected, rtol=1e-6, atol=1e-6)

    def test_a_rescued_row_receives_no_bias_at_all(self, dtype_policy):
        logits, logits_f32 = _as_compute(_logits(seed=13))
        keep = ops.convert_to_tensor(self._keep_with_a_dead_row())

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=-1)
        ).astype("float32")

        assert np.all(np.isfinite(out)), (
            f"{(~np.isfinite(out)).sum()}/{out.size} non-finite entries under "
            f"{dtype_policy!r} — the rescue did not run"
        )
        np.testing.assert_allclose(
            out[:, :, 0, :],
            np.broadcast_to(logits_f32[:, :, 0, :], out[:, :, 0, :].shape),
            rtol=0,
            atol=0,
        )

    def test_a_rescued_row_softmaxes_finitely_in_every_dtype(self, dtype_policy):
        """The whole point: this is the assertion that is NaN without the rescue."""
        logits, _ = _as_compute(_logits(seed=14))
        keep = ops.convert_to_tensor(self._keep_with_a_dead_row())

        probs = ops.convert_to_numpy(
            ops.softmax(
                apply_attention_mask(
                    logits,
                    keep,
                    out_dtype=_compute_dtype(),      # the UNSAFE cast-back, on purpose
                    rescue_axis=-1,
                ),
                axis=-1,
            )
        ).astype("float32")

        assert np.all(np.isfinite(probs)), (
            f"{(~np.isfinite(probs)).sum()} non-finite softmax entries for a "
            f"fully-masked row under {dtype_policy!r}, WITH the rescue and the "
            "compute-dtype cast-back that every batch-A site uses"
        )
        np.testing.assert_allclose(
            probs[:, :, 0, :].sum(axis=-1), 1.0, rtol=1e-3, atol=1e-3
        )

    def test_rows_that_keep_something_are_untouched_by_the_rescue(self, dtype_policy):
        """The rescue must be invisible to every non-degenerate row (bit-exact)."""
        logits, _ = _as_compute(_logits(seed=15))
        causal = np.tril(np.ones((_N, _N), dtype="float32"))[None, None, :, :]
        keep = ops.convert_to_tensor(causal)     # row 0 keeps exactly one key: alive

        without = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=None)
        )
        with_rescue = ops.convert_to_numpy(apply_attention_mask(logits, keep))
        np.testing.assert_array_equal(without, with_rescue)

    def test_a_non_last_rescue_axis_is_honored(self, dtype_policy):
        """The axis is caller-supplied, not inferred — proved by using a different one.

        ``keep`` here has a dead COLUMN (key 0 kept by no query) and a dead ROW
        (query 0 keeps no key). ``rescue_axis=-1`` must revive the row and leave the
        column masked; ``rescue_axis=-2`` must do the opposite. An implementation
        that ignored the argument would make these two identical.
        """
        logits, logits_f32 = _as_compute(_logits(seed=16))
        keep_np = np.ones((_B, 1, _N, _N), dtype="float32")
        keep_np[:, :, 0, :] = 0.0                 # dead query row
        keep_np[:, :, :, 1] = 0.0                 # dead key column
        keep = ops.convert_to_tensor(keep_np)

        by_row = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=-1)
        ).astype("float32")
        by_col = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=-2)
        ).astype("float32")

        # Row rescue: query row 0 is unbiased everywhere.
        np.testing.assert_allclose(
            by_row[:, :, 0, :],
            np.broadcast_to(logits_f32[:, :, 0, :], by_row[:, :, 0, :].shape),
            rtol=0, atol=0,
        )
        # ... while the dead column stays masked for every OTHER query.
        assert np.all(by_row[:, :, 1:, 1] < MASK_BIAS_VALUE / 2.0)

        # Column rescue: the mirror image.
        np.testing.assert_allclose(
            by_col[:, :, :, 1],
            np.broadcast_to(logits_f32[:, :, :, 1], by_col[:, :, :, 1].shape),
            rtol=0, atol=0,
        )
        assert np.all(by_col[:, :, 0, 2:] < MASK_BIAS_VALUE / 2.0)

        assert not np.allclose(by_row, by_col), (
            "anti-vacuity FAILED: rescue_axis=-1 and rescue_axis=-2 gave the same "
            "answer, so this test cannot tell whether the axis is honored at all"
        )

    def test_the_rescue_operates_on_keeps_own_shape_before_broadcasting(
        self, dtype_policy
    ):
        """A rank-4 ``(B, 1, 1, N)`` key mask that keeps nothing revives entirely."""
        logits, logits_f32 = _as_compute(_logits(seed=17))
        keep = ops.zeros((_B, 1, 1, _N), dtype="float32")

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=-1)
        ).astype("float32")

        np.testing.assert_allclose(out, logits_f32, rtol=0, atol=0)

    @pytest.mark.parametrize("keep_dtype", ["bool", "int32", "float32"])
    def test_the_rescue_accepts_every_keep_dtype(self, dtype_policy, keep_dtype):
        logits, logits_f32 = _as_compute(_logits(seed=18))
        keep_np = self._keep_with_a_dead_row()
        keep = ops.convert_to_tensor(keep_np.astype(keep_dtype))

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=-1)
        ).astype("float32")

        np.testing.assert_allclose(
            out[:, :, 0, :],
            np.broadcast_to(logits_f32[:, :, 0, :], out[:, :, 0, :].shape),
            rtol=0, atol=0,
        )

    def test_the_rescue_is_graph_safe_under_tf_function_and_jit(self, dtype_policy):
        """A rescue that only works eagerly is not a fix.

        The rescue must contain NO data-dependent Python branch. This traces it under
        ``tf.function`` with ``jit_compile=True`` and requires the compiled answer to
        match the eager one exactly.
        """
        import tensorflow as tf

        logits, _ = _as_compute(_logits(seed=19))
        keep = ops.convert_to_tensor(self._keep_with_a_dead_row())

        eager = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=-1)
        ).astype("float32")

        @tf.function(jit_compile=True)
        def traced(x, k):
            return apply_attention_mask(x, k, rescue_axis=-1)

        compiled = ops.convert_to_numpy(traced(logits, keep)).astype("float32")

        assert np.all(np.isfinite(compiled))
        np.testing.assert_allclose(compiled, eager, rtol=1e-6, atol=1e-6)


class TestApplyAttentionMaskRejectsASizeOneRescueAxis:
    """A ``keep`` that is CONSTANT along the softmax-reduced axis is rejected (D-017).

    This class exists because of a MEASURED silent-un-masking report: with a
    ``(B, H, Q, 1)`` keep predicate the rescue
    ``kept OR NOT any(kept, axis=-1, keepdims=True)`` is all-``True``, so the mask has
    no effect whatsoever and a ``GatedAttention`` forward came back **bit-identical
    (maxdiff 0.0) to a no-op all-ones mask**.

    The diagnosis matters more than the symptom, and it is asserted rather than
    asserted-about in :meth:`test_a_mask_constant_along_the_reduced_axis_cannot_mask`:
    softmax is invariant to a CONSTANT shift of the row it reduces over, so an
    additive bias that is constant along that axis is mathematically a NO-OP. The
    all-``True`` rescue is not "the identity by accident" — it is the correct rescue
    (every row keeps nothing, therefore every row keeps everything). What is wrong is
    the CALLER: such a mask can never mask anything, in any implementation, so it is
    a shape-error-free mistake (a query-axis mask passed where a key-axis mask was
    expected, or a mask that was never broadcast). Since step 10 the helper says so.
    """

    def test_a_size_one_rescue_axis_raises(self):
        """The C1 guard: a keep whose rescue axis is statically 1 is a hard error."""
        logits = ops.convert_to_tensor(
            np.arange(6, dtype="float32").reshape(2, 3)
        )
        keep = ops.convert_to_tensor(np.array([[1.0], [0.0]], dtype="float32"))

        with pytest.raises(ValueError, match=r"rescue_axis.*size 1"):
            apply_attention_mask(logits, keep)

    def test_a_rank_4_query_only_mask_raises(self):
        """The exact layout the reviewer measured: ``(B, H, Q, 1)``."""
        logits, _ = _as_compute(_logits(seed=41))
        keep_np = np.ones((_B, _H, _N, 1), dtype="float32")
        keep_np[:, :, 5:, :] = 0.0

        with pytest.raises(ValueError, match=r"rescue_axis"):
            apply_attention_mask(logits, ops.convert_to_tensor(keep_np))

    def test_a_mask_constant_along_the_reduced_axis_cannot_mask(self):
        """WHY the raise is correct, measured — not asserted as taste.

        Softmax is shift-invariant, so biasing a whole reduced row by a constant is a
        mathematical no-op. With a REPRESENTABLE constant that is exactly what
        happens (identical probabilities). With ``MASK_BIAS_VALUE`` the row's own
        differences are annihilated by float32 rounding — the ulp at ``1e9`` is 64 —
        so the pre-step-10 output was not "masking", it was a uniform distribution,
        i.e. finite garbage either way.
        """
        row = np.array([[0.0, 1.0, 2.0]], dtype="float32")
        base = ops.convert_to_numpy(
            keras.activations.softmax(ops.convert_to_tensor(row))
        )
        shifted = ops.convert_to_numpy(
            keras.activations.softmax(ops.convert_to_tensor(row - 30.0))
        )
        saturated = ops.convert_to_numpy(
            keras.activations.softmax(
                ops.convert_to_tensor(row + np.float32(MASK_BIAS_VALUE))
            )
        )

        np.testing.assert_allclose(shifted, base, rtol=0, atol=0)
        np.testing.assert_allclose(
            saturated, np.full_like(saturated, 1.0 / 3.0), rtol=0, atol=1e-6
        )

    def test_the_explicit_opt_out_still_accepts_a_size_one_axis(self):
        """``rescue_axis=None`` names NO softmax axis, so the helper cannot judge.

        This is what keeps ``ring_attention.py``'s per-tile opt-out (D-011) working:
        the guard fires only when the caller has told the helper which axis its
        softmax reduces over.
        """
        logits = ops.convert_to_tensor(
            np.arange(6, dtype="float32").reshape(2, 3)
        )
        keep = ops.convert_to_tensor(np.array([[1.0], [0.0]], dtype="float32"))

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=None)
        )
        np.testing.assert_allclose(out[0], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(
            out[1], np.full(3, 3.0 + MASK_BIAS_VALUE, dtype="float32"), rtol=1e-6
        )

    def test_a_size_one_axis_that_is_not_the_rescue_axis_is_accepted(self):
        """Only the NAMED axis is checked — broadcasting over heads stays legal."""
        logits, _ = _as_compute(_logits(seed=42))
        keep = ops.convert_to_tensor(np.ones((_B, 1, _N, _N), dtype="float32"))

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep))
        assert np.all(np.isfinite(out))

    def test_a_genuinely_length_one_axis_is_not_rejected(self):
        """A single-token sequence is ordinary input, not a caller mistake.

        The rejected condition is BROADCAST (size 1 in ``keep`` while ``logits`` is
        longer), not size. A first draft of this guard tested size alone and broke
        ``tests/test_layers/test_transformers/test_text_decoder.py::
        TestTextDecoder::test_single_token_input``, where a one-token decode builds a
        ``(1, 1, 1)`` causal mask against ``(1, H, 1, 1)`` logits — caught by the
        consumer gate, not by this file, which is why the case is pinned here now.
        """
        logits = ops.convert_to_tensor(np.zeros((1, 4, 1, 1), dtype="float32"))
        keep = ops.convert_to_tensor(np.ones((1, 1, 1, 1), dtype="float32"))

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep))
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out, np.zeros((1, 4, 1, 1)), rtol=0, atol=0)

    def test_a_masked_single_key_is_rescued_rather_than_rejected(self):
        """The same shape with the single key MASKED: rescued, still not an error."""
        logits = ops.convert_to_tensor(np.full((1, 2, 1, 1), 3.0, dtype="float32"))
        keep = ops.convert_to_tensor(np.zeros((1, 1, 1, 1), dtype="float32"))

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep))
        np.testing.assert_allclose(out, np.full((1, 2, 1, 1), 3.0), rtol=0, atol=0)

    def test_a_dynamic_rescue_axis_length_is_not_rejected(self):
        """A ``None`` (trace-time-unknown) axis length cannot be judged, so it passes.

        The guard is STATIC by construction: it must never become a data-dependent
        branch (D-008 forbids that — the rescue has to stay graph-safe).
        """
        import tensorflow as tf

        @tf.function(
            input_signature=[
                tf.TensorSpec([2, None], tf.float32),
                tf.TensorSpec([2, None], tf.float32),
            ]
        )
        def traced(x, k):
            return apply_attention_mask(x, k)

        out = ops.convert_to_numpy(
            traced(
                tf.constant(np.arange(6, dtype="float32").reshape(2, 3)),
                tf.constant(np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], "float32")),
            )
        )
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out[1], [3.0, 4.0, 5.0], rtol=1e-6)


class TestApplyAttentionMaskAcceptsAMultiAxisRescueAxis:
    """A TUPLE ``rescue_axis`` is a legal softmax axis and must not be a ``TypeError``.

    ``keras.layers.Softmax`` accepts a tuple ``axis`` and ``ProbabilityOutput``
    forwards ``type_config`` verbatim (``activations/probability_output.py:180``), so
    the eight sites that DERIVE ``rescue_axis`` from their own ``probability_config``
    (D-017) can hand this function a tuple. Before this class existed, that reached the
    D-017 bounds check as a tuple and raised, verbatim::

        TypeError: '<=' not supported between instances of 'int' and 'tuple'

    from ``common.py``'s ``-len(keep_shape) <= rescue_axis`` — a config that had run
    before step 10 (the rescue axis was hard-coded ``-1`` then). A ``TypeError`` from an
    internal comparison is the one outcome that is definitely wrong: it names neither
    the parameter nor the cause.

    The shipped answer GENERALIZES rather than rejects, because the generalization is
    exact: a softmax over axes ``(1, 2)`` reduces over the JOINT block, so
    "a slice that keeps nothing keeps everything" means the joint block, and
    "the predicate is constant along the reduced axis" means constant along EVERY
    named axis. See D-018.
    """

    def test_a_tuple_rescue_axis_is_not_a_type_error(self):
        """RED before D-018: this raised ``TypeError`` from the bounds comparison."""
        logits = ops.convert_to_tensor(
            np.zeros((2, 3, 4, 5), dtype="float32")
        )
        keep = ops.convert_to_tensor(np.ones((2, 3, 4, 5), dtype="float32"))

        out = apply_attention_mask(logits, keep, rescue_axis=(1, 2))
        assert np.all(np.isfinite(ops.convert_to_numpy(out)))

    def test_a_tuple_axis_rescues_over_the_joint_block(self):
        """The rescue is JOINT, not per-axis: a dead ``(axis1, axis2)`` block revives.

        Batch item 0's whole ``(3, 4)`` block at key 0 is masked, so it keeps nothing
        under a softmax reducing over ``(1, 2)`` and must receive NO bias. Batch item 1
        keeps one position in that block, so the rest of it stays masked.
        """
        logits = ops.convert_to_tensor(np.zeros((2, 3, 4, 2), dtype="float32"))
        keep_np = np.ones((2, 3, 4, 2), dtype="float32")
        keep_np[0, :, :, 0] = 0.0            # batch 0, key 0: the whole block is dead
        keep_np[1, :, :, 0] = 0.0
        keep_np[1, 0, 0, 0] = 1.0            # batch 1, key 0: one survivor
        keep = ops.convert_to_tensor(keep_np)

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=(1, 2))
        )

        # Rescued: the dead block gets no bias at all.
        np.testing.assert_allclose(out[0, :, :, 0], np.zeros((3, 4)), rtol=0, atol=0)
        # Not rescued: only the single survivor is unbiased.
        assert out[1, 0, 0, 0] == 0.0
        assert np.all(out[1, 1:, :, 0] == np.float32(MASK_BIAS_VALUE))
        # The unreduced key axis is untouched in both.
        np.testing.assert_allclose(out[:, :, :, 1], np.zeros((2, 3, 4)), rtol=0, atol=0)

    def test_a_per_axis_rescue_would_over_unmask_and_is_not_what_ships(self):
        """Anti-vacuity for the joint rescue: ``rescue_axis=-1`` gives a DIFFERENT answer.

        Without this control the joint-rescue test could pass for the wrong reason.
        Here ONE ``(head, query)`` position masks both of its keys while the joint
        ``(1, 2)`` block still keeps plenty elsewhere. The joint rescue therefore
        leaves that position masked — correctly, the block is not dead — whereas a
        naive last-axis rescue un-masks it. That is the silent OVER-permission the
        joint form avoids.
        """
        logits = ops.convert_to_tensor(np.zeros((2, 3, 4, 2), dtype="float32"))
        keep_np = np.ones((2, 3, 4, 2), dtype="float32")
        keep_np[1, 1, 2, :] = 0.0
        keep = ops.convert_to_tensor(keep_np)

        joint = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=(1, 2))
        )
        per_axis = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=-1)
        )
        assert not np.allclose(joint, per_axis)

    def test_a_list_axis_is_accepted_like_a_tuple(self):
        """``[1, 2]`` and ``(1, 2)`` are the same softmax axis and must agree."""
        logits = ops.convert_to_tensor(np.zeros((2, 3, 4, 2), dtype="float32"))
        keep_np = np.ones((2, 3, 4, 2), dtype="float32")
        keep_np[0, :, :, 0] = 0.0
        keep = ops.convert_to_tensor(keep_np)

        as_tuple = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=(1, 2))
        )
        as_list = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=[1, 2])
        )
        np.testing.assert_allclose(as_list, as_tuple, rtol=0, atol=0)

    def test_a_single_element_tuple_matches_the_bare_int(self):
        """``(-1,)`` must trace to the same numbers as ``-1``."""
        logits, _ = _as_compute(_logits(seed=77))
        keep_np = np.ones((_B, _H, _N, _N), dtype="float32")
        keep_np[:, :, :, 300:] = 0.0
        keep = ops.convert_to_tensor(keep_np)

        bare = ops.convert_to_numpy(apply_attention_mask(logits, keep, rescue_axis=-1))
        tup = ops.convert_to_numpy(apply_attention_mask(logits, keep, rescue_axis=(-1,)))
        np.testing.assert_allclose(tup, bare, rtol=0, atol=0)

    def test_broadcast_across_every_named_axis_raises_a_named_value_error(self):
        """The D-017 rejection generalizes: constant along ALL reduced axes is a no-op.

        This is the exact consumer layout the review measured — a rank-2 key-padding
        mask expanded to ``(B, 1, 1, N)`` at a site whose softmax reduces over
        ``(1, 2)``. The bias is then constant across the whole reduced block, so it
        cannot mask; the error must NAME ``rescue_axis``, not be a ``TypeError``.
        """
        logits = ops.convert_to_tensor(np.zeros((2, 3, 4, 5), dtype="float32"))
        keep = ops.convert_to_tensor(np.ones((2, 1, 1, 5), dtype="float32"))

        with pytest.raises(ValueError, match=r"rescue_axis=\(1, 2\).*size 1"):
            apply_attention_mask(logits, keep, rescue_axis=(1, 2))

    def test_broadcast_across_only_some_named_axes_is_accepted(self):
        """Size 1 along ONE reduced axis still masks, so it must NOT be rejected.

        ``keep`` is size 1 over heads (axis 1) but varies over queries (axis 2), so the
        bias is not constant over the joint block and the mask does real work. A guard
        that fired per-axis would reject a legitimate caller here.
        """
        logits = ops.convert_to_tensor(np.zeros((2, 3, 4, 5), dtype="float32"))
        keep_np = np.ones((2, 1, 4, 5), dtype="float32")
        keep_np[:, :, 2:, :] = 0.0
        keep = ops.convert_to_tensor(keep_np)

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=(1, 2))
        )
        assert np.all(out[:, :, :2, :] == 0.0)
        assert np.all(out[:, :, 2:, :] == np.float32(MASK_BIAS_VALUE))

    def test_a_non_integer_axis_is_a_named_value_error(self):
        """A junk axis must be diagnosed by name, never by an internal ``TypeError``."""
        logits = ops.convert_to_tensor(np.zeros((2, 3), dtype="float32"))
        keep = ops.convert_to_tensor(np.ones((2, 3), dtype="float32"))

        with pytest.raises(ValueError, match=r"rescue_axis"):
            apply_attention_mask(logits, keep, rescue_axis="last")
        with pytest.raises(ValueError, match=r"rescue_axis"):
            apply_attention_mask(logits, keep, rescue_axis=())

    def test_the_consumer_path_no_longer_type_errors(self):
        """End to end at a DERIVING site (D-017 (b)), which is how the crash was found.

        ``GatedAttention(probability_config={"axis": (1, 2)})`` forwards the tuple to
        ``ProbabilityOutput`` AND derives ``rescue_axis`` from it. With a rank-2 mask
        (expanded to ``(B, 1, 1, N)``) the predicate is constant over the reduced
        block, so the right answer is the named ``ValueError`` — previously a
        ``TypeError`` from a comparison inside ``common.py``.
        """
        from dl_techniques.layers.attention.gated_attention import GatedAttention

        layer = GatedAttention(
            dim=32, num_heads=4, probability_config={"axis": (1, 2)}
        )
        x = ops.convert_to_tensor(
            np.random.default_rng(3).standard_normal((2, 6, 32)).astype("float32")
        )
        mask = ops.convert_to_tensor(np.ones((2, 6), dtype="float32"))

        with pytest.raises(ValueError, match=r"rescue_axis"):
            layer(x, attention_mask=mask)


class TestApplyAttentionMaskAssumesABinaryKeep:
    """``keep`` is a BINARY predicate; a fractional value means KEEP (W3).

    The replaced arithmetic form ``logits + (1 - m) * MASK_BIAS_VALUE`` interpolated:
    ``m = 0.5`` produced ``-5e8``, which is "masked" for every practical purpose.
    ``ops.where(cast(keep) > 0, ...)`` does not interpolate, so the same input is now
    FULL KEEP. MEASURED at ``GatedAttention`` in float32 with a masked half of 0.5:
    the new output equals the ALL-ONES output exactly, the old one equalled the HARD
    mask exactly, and the two differ by 1.81 — while the binary control is
    bit-identical. That is a deliberate, documented semantics change and NOT a
    soft-mask feature; these tests pin it so it cannot drift back silently.
    """

    def test_a_fractional_keep_is_full_keep(self):
        logits, logits_f32 = _as_compute(_logits(seed=43))
        keep = ops.convert_to_tensor(
            np.full((_B, 1, _N, _N), 0.5, dtype="float32")
        )

        out = ops.convert_to_numpy(apply_attention_mask(logits, keep)).astype(
            "float32"
        )
        np.testing.assert_allclose(
            out,
            np.broadcast_to(logits_f32, out.shape),
            rtol=0,
            atol=0,
            err_msg=(
                "a fractional keep value must be FULL KEEP (unbiased); it must "
                "never be interpolated into a partial bias"
            ),
        )

    def test_only_exactly_zero_and_negative_values_mask(self):
        logits = ops.convert_to_tensor(
            np.zeros((1, 4), dtype="float32")
        )
        keep = ops.convert_to_tensor(
            np.array([[1.0, 0.5, 0.0, -1.0]], dtype="float32")
        )

        out = ops.convert_to_numpy(
            apply_attention_mask(logits, keep, rescue_axis=None)
        )
        np.testing.assert_allclose(
            out, [[0.0, 0.0, MASK_BIAS_VALUE, MASK_BIAS_VALUE]], rtol=1e-6
        )

    def test_the_binary_precondition_is_documented(self):
        """The precondition must be stated where a caller reads it, not only here."""
        doc = apply_attention_mask.__doc__ or ""
        assert "binary" in doc.lower(), (
            "`apply_attention_mask` must state its BINARY-keep precondition in its "
            "own docstring — a graded mask is silently treated as full keep"
        )


class TestCreateQkNorms:
    """``create_qk_norms``: the one home of the conditional Q/K norm pair.

    Twelve layers used to spell ``if self.qk_norm_type is not None: q = create(...,
    name="q_norm"); k = create(..., name="k_norm") else: None, None``. The helper
    owns the condition, the kwargs defaulting, the q-then-k creation order and the
    names, because the names are weight paths in saved archives.
    """

    def test_an_unset_type_returns_no_norms(self):
        assert create_qk_norms(None, None) == (None, None)
        assert create_qk_norms(None, {"epsilon": 1e-3}, "_1") == (None, None)

    def test_a_set_type_returns_two_distinct_layers_named_q_norm_and_k_norm(self):
        q, k = create_qk_norms("rms_norm", None)
        assert q is not k
        assert (q.name, k.name) == ("q_norm", "k_norm")
        assert type(q) is type(k)

    def test_the_suffix_is_appended_verbatim_to_both_names(self):
        q, k = create_qk_norms("rms_norm", None, "_2")
        assert (q.name, k.name) == ("q_norm_2", "k_norm_2")

    def test_the_kwargs_reach_both_norms(self):
        q, k = create_qk_norms("rms_norm", {"epsilon": 1e-3, "use_scale": False})
        for norm in (q, k):
            assert norm.epsilon == 1e-3
            assert norm.use_scale is False

    def test_an_empty_kwargs_dict_equals_none(self):
        q0, k0 = create_qk_norms("rms_norm", {})
        q1, k1 = create_qk_norms("rms_norm", None)
        assert q0.get_config() == q1.get_config() and k0.get_config() == k1.get_config()

    def test_the_kwargs_dict_is_not_mutated(self):
        kwargs = {"epsilon": 1e-3}
        create_qk_norms("rms_norm", kwargs, "_1")
        assert kwargs == {"epsilon": 1e-3}

    def test_an_unknown_type_raises_the_factory_error(self):
        """A mistyped type must stay loud; it is never read as "no norm"."""
        with pytest.raises(ValueError, match="Unknown normalization type"):
            create_qk_norms("not_a_norm", None)

    def test_the_gated_layer_keeps_raising_for_an_unset_type(self):
        """DECISION plan-2026-11-11T131349-13b28b37/D-034 control.

        ``GatedAttention`` creates its norms unconditionally and does NOT adopt the
        helper: through it ``qk_norm_type=None`` would silently build a layer with no
        Q/K norms. Completion fix 9.3 (plan-2026-12-11T133644-321957aa/D-031) moved the refusal into
        the constructor's own ``qk_norm_type`` check, which raises ``TypeError`` for a
        non-``str``.
        """
        from dl_techniques.layers.attention.gated_attention import GatedAttention

        with pytest.raises(TypeError, match="qk_norm_type must be a str"):
            GatedAttention(dim=32, num_heads=4, qk_norm_type=None)

    def test_the_differential_layer_tracks_q_then_k_for_each_stream(self):
        from dl_techniques.layers.attention.differential_attention import (
            DifferentialMultiHeadAttention,
        )

        layer = DifferentialMultiHeadAttention(
            dim=32, num_heads=2, head_dim=16, qk_norm_type="rms_norm"
        )
        layer(np.zeros((1, 4, 32), "float32"))
        paths = [w.path.split("/")[-2] for w in layer.weights if "norm" in w.path]
        assert paths == ["q_norm_1", "k_norm_1", "q_norm_2", "k_norm_2"]

    def test_the_capsule_layer_creates_its_norms_in_build(self):
        from dl_techniques.layers.attention.capsule_routing_attention import (
            CapsuleRoutingSelfAttention,
        )

        layer = CapsuleRoutingSelfAttention(num_heads=2, key_dim=8, qk_norm_type="rms_norm")
        assert layer.q_norm is None and layer.k_norm is None
        layer(np.zeros((1, 4, 32), "float32"))
        assert (layer.q_norm.name, layer.k_norm.name) == ("q_norm", "k_norm")
        assert layer.q_norm.built and layer.k_norm.built

    def test_no_attention_module_respells_the_pair(self):
        """A second spelling of the pair is the duplication the helper removed.

        AST walk over every module except ``common.py``: a ``create_normalization_layer``
        call whose ``name=`` is ``q_norm*`` / ``k_norm*`` may only remain in the two
        files that are deliberately not Q/K pairs: ``gated_attention`` (unconditional,
        D-034) and ``multi_head_latent_attention`` (a lone ``q_norm`` inside the
        ``q_latent_dim`` branch, no K partner). The walk is proved non-vacuous by the
        control below it.
        """
        offenders = _offenders(
            _is_qk_norm_creation,
            exempt={"gated_attention.py", "multi_head_latent_attention.py"},
        )
        assert not offenders, (
            "a Q/K norm pair is re-spelled; call common.create_qk_norms instead: "
            f"{offenders}"
        )

    def test_the_pair_detector_is_not_blind(self):
        import ast

        hit = ast.parse('n = create_normalization_layer(t, name="k_norm_2", **kw)')
        miss = ast.parse('n = create_normalization_layer(t, name="o_norm", **kw)')
        assert any(_is_qk_norm_creation(n) for n in ast.walk(hit))
        assert not any(_is_qk_norm_creation(n) for n in ast.walk(miss))

    def test_the_adopters_import_the_helper(self):
        import ast
        import pathlib

        import dl_techniques.layers.attention.common as common_mod

        pkg = pathlib.Path(common_mod.__file__).parent
        adopters = (
            "area_attention.py", "capsule_routing_attention.py",
            "differential_attention.py", "grouped_differential_attention.py",
            "group_query_attention.py",
            "hopfield_attention.py", "lighthouse_attention.py",
            "multi_head_cross_attention.py", "non_local_attention.py",
            "ring_attention.py", "rpc_attention.py",
            "shared_weights_cross_attention.py", "single_window_attention.py",
        )
        for name in adopters:
            tree = ast.parse((pkg / name).read_text(encoding="utf-8"))
            imported = {
                a.name
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == "common"
                for a in n.names
            }
            assert "create_qk_norms" in imported, name


# ---------------------------------------------------------------------
# The two pre-existing exports — regression cover only (they had no test file).
# ---------------------------------------------------------------------


class TestTheAdopterCountsAreMechanical:
    """The counts in ``common.py``'s docstring are DERIVED, not remembered.

    History: the same two numbers drifted three ways at once — the module docstring
    said "Seven of the ten adopters", the live ``D-009`` anchor said "Six of them",
    and the plan's own decision log said "seven", while the source said **eight**.
    The commit that claimed to fix the stale count reintroduced it. Prose cannot be
    kept in lockstep by hand, so the count now has exactly one home and this test
    re-derives it from the source on every run.

    The predicates are the ones written verbatim in the docstring, so a reader can
    reproduce them with ``grep`` in one command.
    """

    @staticmethod
    def _attention_sources():
        import pathlib

        import dl_techniques.layers.attention.common as common_mod

        pkg = pathlib.Path(common_mod.__file__).parent
        return sorted(p for p in pkg.glob("*.py") if p.name != "__init__.py")

    def _counts(self):
        import re

        call = re.compile(r"(^|[^._0-9A-Za-z])apply_attention_mask\(")
        adopters, derivers = [], []
        for path in self._attention_sources():
            if path.name == "common.py":
                continue
            text = path.read_text(encoding="utf-8")
            if any(call.search(line) for line in text.splitlines()):
                adopters.append(path.name)
            if "rescue_axis=probability_axis(self.probability_config" in text:
                derivers.append(path.name)
        return adopters, derivers

    def test_there_are_exactly_fourteen_adopters_and_ten_derive_the_axis(self):
        adopters, derivers = self._counts()
        assert len(adopters) == 14, f"adopters drifted: {adopters}"
        assert len(derivers) == 10, f"derivers drifted: {derivers}"
        assert set(derivers) <= set(adopters)

    def test_the_four_non_deriving_adopters_are_the_documented_ones(self):
        """``capsule_routing`` PINS its axis; ``ring`` OPTS OUT; ``beit`` and ``mean_shift`` have no config.

        Each of the four is non-deriving for its OWN documented reason, and none of
        them is an oversight:

        * ``capsule_routing_attention.py`` — PINS the axis in ``__init__`` via
          ``_site_config``, which overrides any caller value, so there is nothing left
          to derive.
        * ``ring_attention.py`` — OPTS OUT per tile (``rescue_axis=None``, D-011); a
          per-tile rescue would un-mask the future under a causal mask.
        * ``beit_attention.py`` — has **no** ``probability_config`` parameter at all.
          It calls ``ops.softmax(..., axis=-1)`` directly, so ``rescue_axis=-1`` is a
          literal *by necessity*, not by oversight. Do not "fix" it by adding a
          ``probability_config`` to that layer's surface just to make this set smaller.
        * ``mean_shift_attention.py`` — has **no** ``probability_config`` parameter
          either: the kernel weights are normalised over the key axis by
          construction, so ``rescue_axis=-1`` is a literal *by necessity*, not by
          oversight, for the same reason as ``beit``.
        """
        adopters, derivers = self._counts()
        assert set(adopters) - set(derivers) == {
            "beit_attention.py",
            "capsule_routing_attention.py",
            "mean_shift_attention.py",
            "ring_attention.py",
        }

    @staticmethod
    def _importers():
        """AST-derive who imports ``validate_head_divisibility`` / ``compute_attention_scale``.

        An ``ast.ImportFrom`` walk over ``src/dl_techniques/layers/``, matching on
        the LAST dotted component of the module being ``common`` so that a relative
        ``from .common import ...`` is counted. This is the identical predicate the
        module docstring prints as a copy-pasteable command, at the identical scope
        -- move the two together.

        The scope is ``layers/``, not ``src/``, for two reasons. It is a superset of
        where every importer actually lives (all of them are in ``layers/attention/``
        itself, measured 2026-08-28: ``src``, ``layers`` and ``layers/attention`` all
        give 12 / 15), and walking all of ``src/`` coupled this suite to files no
        attention change can affect -- a stray invalid escape sequence in
        ``losses/multi_labels_loss.py`` surfaced as a DeprecationWarning attributed to
        THIS node, and a syntax error anywhere under ``src/`` would have turned this
        directory red.

        A text search is NOT usable here and never was: both names appear in prose —
        in ``common.py``'s own docstring, in ``GUIDE.md``, in anchor bodies — so
        ``grep`` counts DISCUSSION as adoption and reads 18 / 19 instead of 12 / 15.
        """
        import ast
        import pathlib

        import dl_techniques.layers.attention.common as common_mod

        # .../src/dl_techniques/layers/attention/common.py -> .../layers
        layers_root = pathlib.Path(common_mod.__file__).parents[1]
        divisibility, scale = [], []
        for path in sorted(layers_root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if (node.module or "").split(".")[-1] != "common":
                    continue
                for alias in node.names:
                    if alias.name == "validate_head_divisibility":
                        divisibility.append(path.name)
                    elif alias.name == "compute_attention_scale":
                        scale.append(path.name)
        return divisibility, scale

    def test_the_module_docstring_states_the_derived_importer_counts(self):
        """The OTHER pair in the same docstring — the one that actually drifted.

        Both counts were one short of the truth (11 / 14 against a real 12 / 15)
        from the day they were written until 2026-08-28, while the ``11 / 8``
        adopter pair four paragraphs below stayed correct for the whole of that
        time. The difference between the two pairs was not care: it was that one
        of them had this file checking it on every run and the other did not.

        No literal ``12`` or ``15`` is asserted here on purpose. Pinning the number
        in the test would give it a SECOND home, which is the defect being fixed —
        the count has exactly one home (the docstring) and this test only checks
        that the one home agrees with the source.
        """
        import dl_techniques.layers.attention.common as common_mod

        divisibility, scale = self._importers()
        # The docstring wraps mid-sentence, so compare against a whitespace-collapsed
        # copy; the assertion is about the words, not about where the lines break.
        doc = " ".join((common_mod.__doc__ or "").split())
        rerun = (
            "Re-derive with the AST walk printed in that same docstring "
            "(the `.venv/bin/python - <<'PY'` block under the 'Those two counts "
            "are MECHANICAL' heading), then update BOTH sentences: the "
            "'(N importers)' pair and the 'It prints ``N M``.' line."
        )
        for name, importers in (
            ("validate_head_divisibility", divisibility),
            ("compute_attention_scale", scale),
        ):
            expected = f"``{name}`` ({len(importers)} importers)"
            assert expected in doc, (
                f"common.py's module docstring no longer states the "
                f"mechanically-derived importer count for {name}: the AST walk "
                f"finds {len(importers)} ({sorted(importers)}), so the docstring "
                f"must contain {expected!r}. " + rerun
            )
        expected_prints = f"It prints ``{len(divisibility)} {len(scale)}``."
        assert expected_prints in doc, (
            "common.py's module docstring shows the derivation command but reports "
            f"the wrong output for it: the AST walk prints "
            f"{len(divisibility)} {len(scale)}, so the docstring must contain "
            f"{expected_prints!r}. " + rerun
        )

    def test_the_module_docstring_states_the_derived_numbers(self):
        """The prose must agree with the source, or this fails loudly.

        This is the anti-drift half: the docstring is the single home of the count,
        so it is the thing that has to be checked against the mechanical derivation.
        """
        import dl_techniques.layers.attention.common as common_mod

        adopters, derivers = self._counts()
        doc = common_mod.__doc__
        words = {
            6: "SIX",
            7: "SEVEN",
            8: "EIGHT",
            9: "NINE",
            10: "TEN",
            11: "ELEVEN",
            12: "TWELVE",
            13: "THIRTEEN",
            14: "FOURTEEN",
            15: "FIFTEEN",
            16: "SIXTEEN",
        }
        assert f"**{words[len(derivers)]} of the {words[len(adopters)]} adopters**" in doc, (
            "common.py's module docstring no longer states the mechanically-derived "
            f"counts ({len(derivers)} of {len(adopters)}). Update the "
            "'MECHANICAL' paragraph — and only that paragraph."
        )

    def test_no_live_decision_anchor_restates_a_count(self):
        """A stale number inside a ``# DECISION`` anchor is the worst place for one.

        The D-009 anchor used to say "Six of them build that softmax from a
        user-supplied ``probability_config``" while the truth was eight. Anchors now
        cite the docstring paragraph instead of repeating a number.
        """
        import pathlib
        import re

        import dl_techniques.layers.attention.common as common_mod

        source = pathlib.Path(common_mod.__file__).read_text(encoding="utf-8")
        anchor_region = source.split("def apply_attention_mask(")[0]
        comment_lines = [
            ln for ln in anchor_region.splitlines() if ln.lstrip().startswith("#")
        ]
        offenders = [
            ln
            for ln in comment_lines
            if re.search(
                r"\b(six|seven|eight|nine|ten)\b\s+(of\s+them|modules|adopters|sites)",
                ln,
                re.IGNORECASE,
            )
        ]
        assert not offenders, (
            "a DECISION anchor restates an adopter count; cite the docstring's "
            f"MECHANICAL paragraph instead: {offenders}"
        )


class TestPreExistingExports:
    """`common.py` had no test module; these pin the other two helpers."""

    def test_validate_head_divisibility_accepts_and_rejects(self):
        assert validate_head_divisibility(64, 8) is None
        with pytest.raises(ValueError, match="must be divisible by"):
            validate_head_divisibility(65, 8)

    def test_validate_head_divisibility_message_names_the_caller_arguments(self):
        with pytest.raises(ValueError, match=r"hidden_size \(65\).*num_kv_heads \(8\)"):
            validate_head_divisibility(
                65, 8, dim_name="hidden_size", num_heads_name="num_kv_heads"
            )

    @pytest.mark.parametrize("head_dim", [1, 32, 64, 128])
    def test_compute_attention_scale_is_a_python_float(self, head_dim):
        scale = compute_attention_scale(head_dim)
        assert isinstance(scale, float)
        assert scale == pytest.approx(1.0 / np.sqrt(head_dim), rel=1e-12)


class TestDtypeName:
    """``dtype_name(x)``: the one home of ``getattr(x.dtype, "name", None) or str(x.dtype)``."""

    @pytest.mark.parametrize("name", ["float16", "bfloat16", "float32", "float64", "int32"])
    def test_a_tensor_reports_its_plain_dtype_name(self, name):
        x = ops.cast(ops.ones((2, 3)), name)
        assert dtype_name(x) == name

    def test_a_numpy_array_reports_its_plain_dtype_name(self):
        assert dtype_name(np.zeros((2,), dtype=np.float16)) == "float16"

    def test_a_keras_tensor_reports_its_plain_dtype_name(self):
        assert dtype_name(keras.Input(shape=(4,), dtype="float16")) == "float16"

    def test_a_dtype_without_a_name_falls_back_to_str(self):
        """A backend handing back a bare string dtype has no ``.name``; ``str`` of it is right."""
        import types

        assert dtype_name(types.SimpleNamespace(dtype="float32")) == "float32"

    def test_a_dtype_whose_name_is_none_falls_back_to_str(self):
        import types

        class _Dt:
            name = None

            def __str__(self):
                return "float16"

        assert dtype_name(types.SimpleNamespace(dtype=_Dt())) == "float16"

    def test_the_result_feeds_mask_dtype(self):
        """The call that every site makes: ``mask_dtype(dtype_name(scores))``."""
        assert mask_dtype(dtype_name(ops.cast(ops.ones((2,)), "float16"))) == "float32"
        assert mask_dtype(dtype_name(ops.cast(ops.ones((2,)), "float64"))) == "float64"

    def test_no_attention_module_respells_the_idiom(self):
        """A second spelling of the idiom is the duplication ``dtype_name`` removed.

        AST walk over every module in the package except ``common.py``: no
        ``getattr(<expr>.dtype, "name", ...)`` call may remain. ``lighthouse_attention``
        takes a dtype itself (``getattr(dtype, "name", ...)``, first argument a bare name,
        not an ``.dtype`` attribute), so it does not match and needs no exemption.
        The walk is proved non-vacuous by the control below it.
        """
        offenders = _offenders(_is_dtype_name_idiom)
        assert not offenders, (
            "the dtype-name idiom is re-spelled; call "
            f"common.dtype_name(x) instead: {offenders}"
        )

    def test_the_idiom_detector_is_not_blind(self):
        import ast

        hit = ast.parse('md = getattr(scores.dtype, "name", None) or str(scores.dtype)')
        miss = ast.parse('md = getattr(dtype, "name", None) or str(dtype)')
        assert any(_is_dtype_name_idiom(n) for n in ast.walk(hit))
        assert not any(_is_dtype_name_idiom(n) for n in ast.walk(miss))


class TestSplitAndMergeHeads:
    """``split_heads`` / ``merge_heads``: pure head-layout data movement."""

    _B, _L, _H, _D = 2, 6, 4, 5

    def _x(self, width=None, dtype=np.float32):
        width = width or self._H * self._D
        return np.random.RandomState(0).randn(self._B, self._L, width).astype(dtype)

    def test_split_matches_an_independent_numpy_reference(self):
        x = self._x()
        want = x.reshape(self._B, self._L, self._H, self._D).transpose(0, 2, 1, 3)
        got = ops.convert_to_numpy(split_heads(ops.convert_to_tensor(x), self._H, self._D))
        assert got.shape == (self._B, self._H, self._L, self._D)
        np.testing.assert_array_equal(got, want)

    def test_merge_matches_an_independent_numpy_reference(self):
        y = np.random.RandomState(1).randn(self._B, self._H, self._L, self._D).astype("float32")
        want = y.transpose(0, 2, 1, 3).reshape(self._B, self._L, self._H * self._D)
        got = ops.convert_to_numpy(merge_heads(ops.convert_to_tensor(y)))
        np.testing.assert_array_equal(got, want)

    def test_merge_inverts_split_for_a_width_that_is_not_the_key_width(self):
        """Capsule routing splits ``v`` with its own width; merge reads it off the tensor."""
        x = self._x(width=self._H * 7)
        back = merge_heads(split_heads(ops.convert_to_tensor(x), self._H, 7))
        np.testing.assert_array_equal(ops.convert_to_numpy(back), x)

    @pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
    def test_the_dtype_is_preserved(self, dtype):
        x = ops.cast(ops.convert_to_tensor(self._x()), dtype)
        assert dtype_name(split_heads(x, self._H, self._D)) == dtype
        assert dtype_name(merge_heads(split_heads(x, self._H, self._D))) == dtype

    @pytest.mark.parametrize("static_length", [True, False])
    def test_a_dynamic_batch_and_length_under_tf_function(self, static_length):
        """The D-033 contract: the helper takes neither a batch nor a length argument.

        With a ``None`` length in the input signature a helper that was handed (or
        read) a static length would fail to trace or reshape to the wrong length.
        """
        import tensorflow as tf

        x = self._x()
        spec = tf.TensorSpec((None, self._L if static_length else None, self._H * self._D), tf.float32)

        @tf.function(input_signature=[spec], autograph=False)
        def roundtrip(t):
            heads = split_heads(t, self._H, self._D)
            return heads, merge_heads(heads)

        heads, merged = roundtrip(tf.constant(x))
        want = x.reshape(self._B, self._L, self._H, self._D).transpose(0, 2, 1, 3)
        np.testing.assert_array_equal(heads.numpy(), want)
        np.testing.assert_array_equal(merged.numpy(), x)

    def test_a_functional_model_with_a_none_length_axis(self):
        heads, width = self._H, self._D

        class _RoundTrip(PublicAutoName, keras.layers.Layer):
            # The helpers are called inside ``call()``, as every attention layer does;
            # on a bare KerasTensor ``keras.ops.reshape`` rejects the ``None`` length.
            def call(self, t):
                return merge_heads(split_heads(t, heads, width))

        inp = keras.Input(shape=(None, self._H * self._D))
        model = keras.Model(inp, _RoundTrip()(inp))
        for length in (3, 9):
            x = np.random.RandomState(length).randn(2, length, self._H * self._D).astype("float32")
            np.testing.assert_array_equal(ops.convert_to_numpy(model(x)), x)

    def test_the_four_layers_use_the_helpers_and_keep_no_private_copy(self):
        """D-033 guard: anchor, beit, differential and capsule routing import both helpers.

        Beit and differential used to hold a private ``_split_heads`` /
        ``_project_to_heads``; a re-introduced copy is the duplication the helpers
        removed. kimi_delta and area deliberately do not adopt them (they interleave
        casts and norms, or use a 5D layout), so they are not in this list.
        """
        import ast
        import pathlib

        import dl_techniques.layers.attention.common as common_mod

        pkg = pathlib.Path(common_mod.__file__).parent
        for name in (
            "anchor_attention.py",
            "beit_attention.py",
            "differential_attention.py",
            "grouped_differential_attention.py",
            "capsule_routing_attention.py",
        ):
            tree = ast.parse((pkg / name).read_text(encoding="utf-8"))
            imported = {
                a.name
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == "common"
                for a in n.names
            }
            assert {"split_heads", "merge_heads"} <= imported, name
            private = [
                n.name
                for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name in {"_split_heads", "_project_to_heads"}
            ]
            assert not private, (name, private)


# The 16 layers that refuse the non-logit types (the five score-level routing spellings and
# ``square_root_simplex``). ``formerly_lowercased`` marks the three that already lowered the type
# before the helper existed; ten compared case-sensitively, so a mixed-case type slipped past them
# (the behaviour D-035 fixes), and ``area`` and ``anchor`` made no check at all.
_VALIDATING_LAYERS = (
    ("anchor_attention", "AnchorAttention", dict(dim=32, num_heads=2), False),
    ("area_attention", "AreaAttention", dict(dim=32, num_heads=2), False),
    ("capsule_routing_attention", "CapsuleRoutingSelfAttention", dict(num_heads=2, key_dim=8), True),
    ("differential_attention", "DifferentialMultiHeadAttention", dict(dim=32, num_heads=2, head_dim=16), True),
    ("grouped_differential_attention", "GroupedDifferentialAttention", dict(dim=32, num_heads=4, head_dim=16), False),
    ("multi_head_cross_attention", "MultiHeadCrossAttention", dict(dim=32, num_heads=2), True),
    ("non_local_attention", "NonLocalAttention", dict(attention_channels=32), False),
    ("hopfield_attention", "HopfieldAttention", dict(num_heads=2, key_dim=8), False),
    ("gated_attention", "GatedAttention", dict(dim=32, num_heads=4), False),
    ("group_query_attention", "GroupedQueryAttention", dict(dim=32, num_heads=4, num_kv_heads=2), False),
    ("lighthouse_attention", "LighthouseAttention",
     dict(dim=128, num_heads=4, num_levels=3, pooling_factor=4, top_k=20), False),
    ("rpc_attention", "RPCAttention", dict(dim=32, num_heads=2, max_pcp_iter=2), False),
    ("shared_weights_cross_attention", "SharedWeightsCrossAttention", dict(dim=32, num_heads=2), False),
    ("single_window_attention", "SingleWindowAttention", dict(dim=32, window_size=4, num_heads=2), False),
    ("multi_head_latent_attention", "MultiHeadLatentAttention",
     dict(dim=32, num_heads=2, kv_latent_dim=8, qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8), False),
    ("window_attention", "WindowAttention", dict(dim=32, window_size=4, num_heads=2), False),
)


def _validating_layer_class(module: str, cls: str):
    import importlib

    return getattr(importlib.import_module(f"dl_techniques.layers.attention.{module}"), cls)


class TestValidateLogitProbabilityType:
    """``validate_logit_probability_type``: the one home of the routing-type refusal.

    Thirteen layers used to carry a private copy of the four-name tuple, each with its own
    message, and only three of them lowered the caller's value first. D-035 makes the
    refusal case-insensitive everywhere (a fix: ``ProbabilityOutput`` lowercases, so
    ``"Routing"`` used to get past ten layers) and keeps every valid configuration as it was.
    """

    def test_the_constant_is_the_non_logit_types(self):
        assert NON_LOGIT_PROBABILITY_TYPES == (
            "routing",
            "deterministic_routing",
            "routing_probabilities",
            "hierarchical",
            "hierarchical_routing",
            "square_root_simplex",
        )

    def test_every_probability_output_spelling_that_builds_a_routing_layer_is_in_the_set(self):
        """Drift guard (D-012): ``ProbabilityOutput`` stores the registry key, so the
        spelling ``routing_probabilities`` reaches an attention layer as readily as
        ``routing``; a new alias for a routing class must not slip past the refusal."""
        from dl_techniques.layers.activations.probability_output import ProbabilityOutput
        from dl_techniques.layers.activations.routing_probabilities import (
            RoutingProbabilitiesLayer,
        )

        def build(spelling):
            try:
                return ProbabilityOutput(spelling)
            except ValueError:  # the hierarchical key refuses a missing output_dim
                return ProbabilityOutput(spelling, type_config={"output_dim": 4})

        routing_spellings = {
            spelling
            for spelling in ProbabilityOutput._SUPPORTED_TYPES
            if isinstance(build(spelling).strategy_layer, RoutingProbabilitiesLayer)
        }
        assert routing_spellings, "no spelling resolves to a routing class: the probe is vacuous"
        assert routing_spellings == set(NON_LOGIT_PROBABILITY_TYPES) - {"square_root_simplex"}

    @pytest.mark.parametrize("name", NON_LOGIT_PROBABILITY_TYPES)
    @pytest.mark.parametrize("spelling", [str.lower, str.upper, str.title])
    def test_each_type_is_refused_in_any_case_with_both_pinned_phrases(self, name, spelling):
        value = spelling(name)
        with pytest.raises(ValueError) as info:
            validate_logit_probability_type(value, "FooAttention")
        message = str(info.value)
        assert "Invalid probability_type" in message  # test_single_window_attention.py
        assert "not supported" in message  # test_multi_head_cross_attention.py
        assert f"'{value}'" in message
        assert "not supported by FooAttention" in message

    def test_each_refusal_states_the_reason_that_holds_for_its_type(self):
        for name in NON_LOGIT_PROBABILITY_TYPES:
            with pytest.raises(ValueError) as info:
                validate_logit_probability_type(name, "FooAttention")
            message = str(info.value)
            coordinates = "coordinates of a free weight" in message
            features = "consume features" in message
            assert coordinates == (name == "square_root_simplex"), message
            assert features == (name != "square_root_simplex"), message

    @pytest.mark.parametrize(
        "value", ["softmax", "Softmax", "sparsemax", "threshmax", "adaptive", "", "route"]
    )
    def test_a_logit_type_and_a_near_miss_pass(self, value):
        assert validate_logit_probability_type(value, "FooAttention") is None

    def test_a_non_string_is_left_to_probability_output(self):
        """The helper judges names, not types; ``ProbabilityOutput`` reports a bad type."""
        assert validate_logit_probability_type(None, "FooAttention") is None

    @pytest.mark.parametrize("module,cls,kwargs,formerly_lowercased", _VALIDATING_LAYERS)
    def test_every_layer_refuses_a_mixed_case_routing_type(
        self, module, cls, kwargs, formerly_lowercased
    ):
        """RED at the previous commit for the ten layers that compared case-sensitively.

        ``formerly_lowercased`` layers raised a layer-specific wording before; the
        shared wording is asserted for every layer so the message cannot drift per layer.
        """
        layer_cls = _validating_layer_class(module, cls)
        with pytest.raises(ValueError, match=f"Invalid probability_type 'Routing': not supported by {cls}"):
            layer_cls(probability_type="Routing", **kwargs)

    @pytest.mark.parametrize("module,cls,kwargs,formerly_lowercased", _VALIDATING_LAYERS)
    @pytest.mark.parametrize("value", ["square_root_simplex", "Square_Root_Simplex"])
    def test_every_layer_refuses_square_root_simplex(
        self, module, cls, kwargs, formerly_lowercased, value
    ):
        layer_cls = _validating_layer_class(module, cls)
        with pytest.raises(ValueError, match=f"Invalid probability_type '{value}': not supported by {cls}"):
            layer_cls(probability_type=value, **kwargs)

    @pytest.mark.parametrize("module,cls,kwargs,formerly_lowercased", _VALIDATING_LAYERS)
    @pytest.mark.parametrize("valid", ["softmax", "Softmax", "adaptive"])
    def test_a_valid_type_still_constructs_at_every_layer(
        self, module, cls, kwargs, formerly_lowercased, valid
    ):
        layer = _validating_layer_class(module, cls)(probability_type=valid, **kwargs)
        assert layer.probability_type == valid

    def test_no_attention_module_respells_the_routing_tuple(self):
        """A second copy of the four-name tuple is the duplication the helper removed.

        AST walk over every attention module except ``common.py``: a tuple, list or set
        literal holding the string ``"deterministic_routing"`` is a re-spelled copy. (Prose
        that names the types sits in docstrings and comments, which are not such nodes.)
        """
        offenders = _offenders(_is_routing_type_collection)
        assert not offenders, (
            "the routing/hierarchical type list is re-spelled; call "
            f"common.validate_logit_probability_type instead: {offenders}"
        )

    def test_the_collection_detector_is_not_blind(self):
        import ast

        hit = ast.parse('bad = {"routing", "deterministic_routing"}')
        also = ast.parse('bad = ("hierarchical", "deterministic_routing")')
        miss = ast.parse('bad = ("softmax", "sparsemax")')
        assert any(_is_routing_type_collection(n) for n in ast.walk(hit))
        assert any(_is_routing_type_collection(n) for n in ast.walk(also))
        assert not any(_is_routing_type_collection(n) for n in ast.walk(miss))

    def test_every_validating_layer_imports_the_helper(self):
        import ast
        import pathlib

        import dl_techniques.layers.attention.common as common_mod

        pkg = pathlib.Path(common_mod.__file__).parent
        for module, _cls, _kwargs, _flag in _VALIDATING_LAYERS:
            tree = ast.parse((pkg / f"{module}.py").read_text(encoding="utf-8"))
            imported = {
                a.name
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == "common"
                for a in n.names
            }
            assert "validate_logit_probability_type" in imported, module


class TestProbabilityAxis:
    """``probability_axis``: the one spelling of "which axis does my softmax reduce over".

    Nine layers wrote ``(self.probability_config or {}).get("axis", -1)`` as the
    ``rescue_axis`` of :func:`apply_attention_mask`. The deriver census in
    ``TestTheAdopterCountsAreMechanical`` now looks for the call-site spelling
    ``rescue_axis=probability_axis(self.probability_config``, so the count of nine cannot
    silently fall to zero when the helper is adopted.
    """

    def test_a_missing_config_and_an_empty_config_give_the_default(self):
        assert probability_axis(None) == -1
        assert probability_axis({}) == -1
        assert probability_axis({"temperature": 0.5}) == -1

    def test_the_axis_entry_is_returned_as_given(self):
        assert probability_axis({"axis": -2}) == -2
        assert probability_axis({"axis": 1, "temperature": 0.5}) == 1

    def test_the_config_is_not_mutated(self):
        config = {"axis": -2}
        probability_axis(config)
        assert config == {"axis": -2}

    @pytest.mark.parametrize(
        "module,cls,kwargs,call_args",
        [
            ("group_query_attention", "GroupedQueryAttention", dict(dim=32, num_heads=4, num_kv_heads=2), ()),
            ("multi_head_cross_attention", "MultiHeadCrossAttention", dict(dim=32, num_heads=2), ()),
        ],
    )
    def test_the_axis_reaches_apply_attention_mask_at_a_deriving_layer(
        self, module, cls, kwargs, call_args, monkeypatch
    ):
        """End to end: the configured axis is what the layer hands to the rescue.

        ``apply_attention_mask`` is spied on, not replaced, and the assertion is on the
        recorded ``rescue_axis`` keyword. With ``axis=-2`` the real call then raises (the
        padding keep mask is size-one along that axis, which ``apply_attention_mask``
        refuses), so the value also demonstrably changed the outcome.
        """
        import importlib

        mod = importlib.import_module(f"dl_techniques.layers.attention.{module}")
        seen = []
        real = mod.apply_attention_mask

        def spy(*args, **kw):
            seen.append(kw.get("rescue_axis"))
            return real(*args, **kw)

        monkeypatch.setattr(mod, "apply_attention_mask", spy)
        x = np.random.RandomState(0).randn(2, 6, 32).astype("float32")
        mask = np.ones((2, 6), "float32")
        mask[0, 4:] = 0
        for config, want in ((None, -1), ({"axis": -1}, -1)):
            seen.clear()
            layer = getattr(mod, cls)(probability_config=config, **kwargs)
            layer(x, attention_mask=mask)
            assert seen == [want], (cls, config, seen)
        seen.clear()
        layer = getattr(mod, cls)(probability_config={"axis": -2}, **kwargs)
        with pytest.raises(ValueError):
            layer(x, attention_mask=mask)
        assert seen == [-2], (cls, seen)

    def test_no_attention_module_respells_the_lookup(self):
        """``<expr>.get("axis", ...)`` outside ``common.py`` is a re-spelled copy.

        Capsule routing builds a config with ``dict(self.probability_config or {})`` and
        pins its own per-site axes; that is not this lookup and is not matched.
        """
        offenders = _offenders(_is_axis_lookup)
        assert not offenders, (
            "the probability_config axis lookup is re-spelled; call "
            f"common.probability_axis instead: {offenders}"
        )

    def test_the_lookup_detector_is_not_blind(self):
        import ast

        hit = ast.parse('a = (self.probability_config or {}).get("axis", -1)')
        miss = ast.parse('a = (self.probability_config or {}).get("temperature", 1.0)')
        assert any(_is_axis_lookup(n) for n in ast.walk(hit))
        assert not any(_is_axis_lookup(n) for n in ast.walk(miss))

    def test_capsule_routing_keeps_its_fixed_axes_and_does_not_import_the_helper(self):
        """The routing maths fixes the capsule axes (``-1``, ``-2``, ``-1``); the helper is not for it."""
        import ast
        import pathlib

        import dl_techniques.layers.attention.common as common_mod

        path = pathlib.Path(common_mod.__file__).parent / "capsule_routing_attention.py"
        imported = {
            a.name
            for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == "common"
            for a in n.names
        }
        assert "probability_axis" not in imported

    def test_the_ten_deriving_layers_import_the_helper(self):
        import ast
        import pathlib

        import dl_techniques.layers.attention.common as common_mod

        pkg = pathlib.Path(common_mod.__file__).parent
        for module in (
            "area_attention", "differential_attention", "gated_attention",
            "grouped_differential_attention", "group_query_attention", "hopfield_attention", "multi_head_cross_attention",
            "multi_head_latent_attention", "rpc_attention", "single_window_attention",
        ):
            tree = ast.parse((pkg / f"{module}.py").read_text(encoding="utf-8"))
            imported = {
                a.name
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == "common"
                for a in n.names
            }
            assert "probability_axis" in imported, module


def _offenders(predicate, exempt=()):
    """``"<file>:<line>"`` of every AST node ``predicate`` accepts in the attention package.

    The one census walker behind the four ``test_no_attention_module_respells_*`` tests.
    It walks every ``*.py`` of ``layers/attention`` except ``common.py`` and the file
    names in ``exempt``, and returns a list that is empty when no module re-spells the
    idiom. ``predicate`` takes one ``ast`` node and returns a bool.
    """
    import ast
    import pathlib

    import dl_techniques.layers.attention.common as common_mod

    pkg = pathlib.Path(common_mod.__file__).parent
    return [
        f"{path.name}:{node.lineno}"
        for path in sorted(pkg.glob("*.py"))
        if path.name != "common.py" and path.name not in exempt
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if predicate(node)
    ]


def _is_axis_lookup(node) -> bool:
    """True for a ``<expr>.get("axis", ...)`` call."""
    import ast

    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and bool(node.args)
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "axis"
    )


def _is_routing_type_collection(node) -> bool:
    """True for a tuple, list or set literal that contains the string ``"deterministic_routing"``."""
    import ast

    return isinstance(node, (ast.Tuple, ast.List, ast.Set)) and any(
        isinstance(e, ast.Constant) and e.value == "deterministic_routing" for e in node.elts
    )


def _is_dtype_name_idiom(node) -> bool:
    """True for a ``getattr(<expr>.dtype, "name", ...)`` call."""
    import ast

    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[0], ast.Attribute)
        and node.args[0].attr == "dtype"
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "name"
    )


def _is_qk_norm_creation(node) -> bool:
    """True for ``create_normalization_layer(..., name="q_norm*" | "k_norm*", ...)``."""
    import ast

    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Name, ast.Attribute))
        and getattr(node.func, "id", getattr(node.func, "attr", None)) == "create_normalization_layer"
    ):
        return False
    return any(
        kw.arg == "name"
        and isinstance(kw.value, ast.Constant)
        and isinstance(kw.value.value, str)
        and kw.value.value.startswith(("q_norm", "k_norm"))
        for kw in node.keywords
    )


class TestSsmaxLogitMask:
    """``ssmax_logit_mask``: the keep a Scalable-Softmax site counts ``n`` from.

    The rescue rule has one home (``_rescued_keep``): ``apply_attention_mask`` builds its
    bias from it and ``ssmax_logit_mask`` returns it. The claim pinned here is the one
    that makes the two agree: the positions a row's bias leaves untouched are exactly the
    positions the mask returns as ``True``, rescued rows included.
    """

    @staticmethod
    def _prob(probability_type):
        from dl_techniques.layers.activations import ProbabilityOutput

        return ProbabilityOutput(probability_type=probability_type)

    @staticmethod
    def _logits_and_keep():
        rng = np.random.RandomState(0)
        logits = ops.convert_to_tensor(rng.randn(2, 3, 4, 6).astype("float32"))
        keep = np.ones((2, 1, 4, 6), "float32")
        keep[0, :, :, 4:] = 0.0          # key padding on batch element 0
        keep[1, :, 2, :] = 0.0           # query row 2 of element 1 keeps nothing
        return logits, ops.convert_to_tensor(keep)

    def test_a_strategy_that_does_not_count_length_gets_none(self):
        logits, keep = self._logits_and_keep()
        for probability_type in ("softmax", "sparsemax", "threshmax", "adaptive", "harmax"):
            assert ssmax_logit_mask(self._prob(probability_type), logits, keep) is None

    def test_ssmax_gets_a_boolean_keep_of_the_keeps_own_shape(self):
        logits, keep = self._logits_and_keep()
        mask = ssmax_logit_mask(self._prob("scalable_softmax"), logits, keep)
        assert mask is not None
        assert tuple(mask.shape) == tuple(keep.shape)
        assert np.asarray(mask).dtype == np.bool_

    def test_the_mask_is_exactly_what_the_bias_leaves_attended(self):
        """A position is kept iff ``apply_attention_mask`` added no bias there."""
        logits, keep = self._logits_and_keep()
        mask = np.asarray(ssmax_logit_mask(self._prob("ssmax"), logits, keep))
        biased = np.asarray(apply_attention_mask(logits, keep))
        untouched = biased == np.asarray(logits)
        np.testing.assert_array_equal(np.broadcast_to(mask, untouched.shape), untouched)

    def test_a_row_that_keeps_nothing_is_rescued_to_keep_everything(self):
        logits, keep = self._logits_and_keep()
        mask = np.asarray(ssmax_logit_mask(self._prob("ssmax"), logits, keep))
        assert mask[1, 0, 2].all()                       # the dead row keeps all six keys
        assert mask[0, 0, 0].tolist() == [True] * 4 + [False] * 2   # padding stays dropped

    def test_rescue_axis_none_returns_the_plain_keep(self):
        logits, keep = self._logits_and_keep()
        mask = np.asarray(
            ssmax_logit_mask(self._prob("ssmax"), logits, keep, rescue_axis=None)
        )
        np.testing.assert_array_equal(mask, np.asarray(keep) > 0)
        assert not mask[1, 0, 2].any()

    def test_a_tuple_axis_rescues_the_joint_block(self):
        logits = ops.convert_to_tensor(np.zeros((1, 2, 3, 3), "float32"))
        keep = ops.convert_to_tensor(np.zeros((1, 2, 3, 3), "float32"))
        mask = np.asarray(
            ssmax_logit_mask(self._prob("ssmax"), logits, keep, rescue_axis=(-2, -1))
        )
        assert mask.all()

    def test_the_errors_of_the_rescue_name_the_caller(self):
        logits, keep = self._logits_and_keep()
        with pytest.raises(ValueError, match="ssmax_logit_mask: rescue_axis="):
            ssmax_logit_mask(self._prob("ssmax"), logits, keep, rescue_axis="last")
        with pytest.raises(ValueError, match="apply_attention_mask: rescue_axis="):
            apply_attention_mask(logits, keep, rescue_axis="last")
        broadcast = ops.convert_to_tensor(np.ones((2, 1, 4, 1), "float32"))
        with pytest.raises(ValueError, match="ssmax_logit_mask: `keep` has shape"):
            ssmax_logit_mask(self._prob("ssmax"), logits, broadcast)

    def test_a_strategy_that_does_not_count_length_never_reaches_the_checks(self):
        """softmax with an invalid axis is answered None, not an error: the bias call raises it."""
        logits, keep = self._logits_and_keep()
        assert ssmax_logit_mask(
            self._prob("softmax"), logits, keep, rescue_axis="last"
        ) is None

    def test_the_mask_makes_n_the_number_of_kept_keys(self):
        """End to end through ProbabilityOutput: the multiplier is s * log(kept)."""
        logits, keep = self._logits_and_keep()
        prob = self._prob("ssmax")
        mask = ssmax_logit_mask(prob, logits, keep)
        with_mask = np.asarray(prob(logits, logit_mask=mask))
        padded = np.asarray(prob(logits))
        # Element 1 keeps all six keys except one dead (rescued) row: same n as the
        # padded length, so only the padded element 0 changes.
        np.testing.assert_allclose(with_mask[1], padded[1], rtol=0, atol=1e-6)
        assert np.abs(with_mask[0, :, :, :4] - padded[0, :, :, :4]).max() > 1e-3
        np.testing.assert_allclose(with_mask[0, :, :, 4:], 0.0, atol=0)

