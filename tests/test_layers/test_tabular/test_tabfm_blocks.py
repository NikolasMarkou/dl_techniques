"""Tests for the TabFM layers (``src/dl_techniques/layers/tabular/tabfm_*.py``).

One test class per layer. ``TestTabFMAttentionBlock`` covers
``TabFMAttentionBlock`` (the sandwich-norm attention block, plan step 5):
construction validation, ``get_config``, explicit ``build`` (21 variables), a
``.keras`` round trip on values, parity against the independent float64 NumPy
transcription of the upstream forward (``tabfm_numpy_reference.mab``) through
``attention_block_map``, masking, the default scale, and XLA.

Parity runs on CPU in float32 with TF32 scoped off (the ``tf32_disabled`` fixture).
The tolerance numbers below were MEASURED on CPU only and carry that scope; they
are not a claim about a GPU.
"""

import json
import os

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.tabular.tabfm_attention_block import (
    QUERY_SCALE_CONSTANT,
    TabFMAttentionBlock,
)
from dl_techniques.models.tabular.tabfm.official_weights import attention_block_map
from tests.test_layers.test_tabular import tabfm_numpy_reference as ref

# The float32 matmul would otherwise run in TF32 on an Ampere GPU. Measured CPU-only.
pytestmark = pytest.mark.usefixtures("tf32_disabled")

# ---------------------------------------------------------------------
# Tolerance
# ---------------------------------------------------------------------

# g_block: the float32-vs-float64 gap of the NumPy reference on one attention block,
# the max over 12 seeds and the three block cases below (decisions.md D-013, measured
# on CPU by scratch_step4/measure_g.py: self-attention with RoPE 1.414e-06, masked
# cross-attention 8.997e-07, ICL-width masked self-attention 1.674e-06; the max is
# pinned). The Keras block runs float32 end to end, so its gap to the float64 reference
# is the same kind of rounding noise. The bar is 10 * g_block, rtol = 0 (D-012, D-013).
G_BLOCK = 1.674e-06
PARITY_ATOL = 10 * G_BLOCK
SEEDS = (0, 1, 2, 3)
NOISE_SEEDS = tuple(range(12))

TINY = ref.tiny_config("classification")
ROPE_KEY = "row_interactor.tf_row.rope.freqs"
BATCH = 3


class Case:
    """One block configuration of the parity grid (a slice of the tiny reference model)."""

    def __init__(self, name, prefix, dim, heads, queries, keys, cross, rope):
        self.name = name
        self.prefix = prefix
        self.dim = dim
        self.heads = heads
        self.ff = dim * int(TINY["ff_factor"])
        self.queries = queries
        self.keys = keys
        self.cross = cross
        self.rope = rope

    def __repr__(self):
        return self.name


CASES = (
    Case("self_rope_masked", "row_interactor.tf_row.blocks.0", 8, 2, 6, 6, False, True),
    Case("cross_masked", "col_embedder.tf_col.blocks.0.mab1", 8, 2, 4, 6, True, False),
    Case("self_masked_icl_width", "icl_predictor.tf_icl.blocks.0", 16, 2, 8, 8, False, False),
)


def _draw(case, seed):
    """Weights (float32-rounded reference state dict) and inputs of one case and seed.

    The random draws are consumed in the order ``scratch_step4/measure_g.py`` used
    (state dict, then q, then kv), so the pinned ``G_BLOCK`` is the gap of these very
    inputs.
    """
    rng = np.random.default_rng(seed)
    sd = ref.random_state_dict(TINY, rng)
    sd32 = {key: value.astype(np.float32) for key, value in sd.items()}
    q = rng.standard_normal((BATCH, case.queries, case.dim)).astype(np.float32)
    kv = rng.standard_normal((BATCH, case.keys, case.dim)).astype(np.float32) if case.cross else None
    n_keys = case.keys if case.cross else case.queries
    counts = np.array([n_keys, max(1, n_keys // 2), 1])
    keep = (np.arange(n_keys)[None, :] < counts[:, None])[:, None, None, :]
    freqs = sd32[ROPE_KEY] if case.rope else None
    return sd32, q, kv, keep, freqs


def _keras_block(sd32, case):
    """A built ``TabFMAttentionBlock`` whose variables are filled through the weight map."""
    block = TabFMAttentionBlock(case.dim, case.heads, case.ff)
    block.build((None, None, case.dim))
    for name, variable, transform in attention_block_map(block, case.prefix):
        value = transform(sd32[name])
        assert tuple(value.shape) == tuple(variable.shape), name
        variable.assign(value)
    return block


def _keras_out(block, q, kv, keep, freqs):
    out = block(q, kv=kv, key_keep=keep, rope_freqs=freqs)
    return keras.ops.convert_to_numpy(out)


def _ref_out(sd32, case, q, kv, keep, freqs, dtype=np.float64):
    return ref.mab(
        sd32, case.prefix, q, kv, kv, keep=keep, rope_freqs=freqs, nhead=case.heads, dtype=dtype)


def _randomized(block, seed):
    """Overwrite every variable with non-trivial values so a round trip is not vacuous."""
    rng = np.random.default_rng(seed)
    for variable in block.weights:
        variable.assign(rng.normal(1.0 if "scale" in variable.path else 0.0, 0.4, variable.shape))


# ---------------------------------------------------------------------


class TestTabFMAttentionBlock:
    """``TabFMAttentionBlock``: contract, serialization, parity and masks."""

    # --- construction -------------------------------------------------

    @pytest.mark.parametrize("kwargs, message", [
        (dict(dim=0, num_heads=2, ff_dim=8), "dim must be positive"),
        (dict(dim=8, num_heads=0, ff_dim=8), "num_heads must be positive"),
        (dict(dim=8, num_heads=2, ff_dim=0), "ff_dim must be positive"),
        (dict(dim=8, num_heads=2, ff_dim=-4), "ff_dim must be positive"),
        (dict(dim=8, num_heads=2, ff_dim=8, norm_epsilon=0.0), "norm_epsilon must be positive"),
        (dict(dim=10, num_heads=4, ff_dim=8), r"dim \(10\) must be divisible by num_heads \(4\)"),
    ])
    def test_construction_validation(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            TabFMAttentionBlock(**kwargs)

    def test_build_rejects_a_wrong_rank_and_a_wrong_width(self):
        with pytest.raises(ValueError, match="rank-3"):
            TabFMAttentionBlock(8, 2, 32).build((None, 8))
        with pytest.raises(ValueError, match="last axis of the input must be dim=8"):
            TabFMAttentionBlock(8, 2, 32).build((None, 5, 6))

    def test_rope_freqs_are_validated_at_call(self):
        x = np.zeros((2, 4, 8), np.float32)
        block = TabFMAttentionBlock(8, 2, 32)
        with pytest.raises(ValueError, match=r"rope_freqs must have shape \(2,\)"):
            block(x, rope_freqs=np.ones(3, np.float32))
        odd = TabFMAttentionBlock(6, 2, 12)  # head_dim 3
        with pytest.raises(ValueError, match="even head_dim"):
            odd(np.zeros((2, 4, 6), np.float32), rope_freqs=np.ones(1, np.float32))

    def test_defaults_and_registered_name(self):
        block = TabFMAttentionBlock(8, 2, 32)
        assert block.head_dim == 4
        assert block.norm_epsilon == 1e-6
        assert QUERY_SCALE_CONSTANT == 1.442695041
        assert keras.saving.get_registered_name(TabFMAttentionBlock) == (
            "dl_techniques.layers.tabular.tabfm_attention_block>TabFMAttentionBlock")
        for name in ("pre_attn_ln", "q_proj", "k_proj", "v_proj", "query_ln", "key_ln",
                     "out_proj", "post_attn_ln", "pre_ff_ln", "ffn", "post_ff_ln"):
            assert getattr(block, name).name == name

    # --- config -------------------------------------------------------

    def test_get_config_round_trip(self):
        block = TabFMAttentionBlock(
            16, 4, 48, norm_epsilon=1e-5,
            kernel_initializer=keras.initializers.RandomNormal(stddev=0.02, seed=3),
            bias_initializer="ones", name="blk")
        config = block.get_config()
        json.dumps(config)  # JSON-safe
        for key in ("dim", "num_heads", "ff_dim", "norm_epsilon", "kernel_initializer",
                    "bias_initializer", "name"):
            assert key in config
        clone = TabFMAttentionBlock.from_config(config)
        assert clone.get_config() == config
        assert (clone.dim, clone.num_heads, clone.ff_dim, clone.norm_epsilon) == (16, 4, 48, 1e-5)

    def test_initializer_instance_is_cloned_per_dense(self):
        block = TabFMAttentionBlock(8, 2, 32, kernel_initializer=keras.initializers.GlorotUniform())
        block.build((None, None, 8))
        kernels = [keras.ops.convert_to_numpy(layer.kernel)
                   for layer in (block.q_proj, block.k_proj, block.v_proj, block.out_proj)]
        for i in range(4):
            for j in range(i + 1, 4):
                assert not np.array_equal(kernels[i], kernels[j])

    # --- build --------------------------------------------------------

    def test_explicit_build_creates_all_21_variables(self):
        block = TabFMAttentionBlock(8, 2, 32)
        assert not block.weights
        block.build((None, None, 8))
        assert len(block.weights) == 21
        names = sorted(w.path.split("/", 1)[1] for w in block.weights)
        assert names == sorted([
            "per_dim_scale",
            "pre_attn_ln/scale", "post_attn_ln/scale", "pre_ff_ln/scale", "post_ff_ln/scale",
            "query_ln/scale", "key_ln/scale",
            "q_proj/kernel", "q_proj/bias", "k_proj/kernel", "k_proj/bias",
            "v_proj/kernel", "v_proj/bias", "out_proj/kernel", "out_proj/bias",
            "ffn/gate_proj/kernel", "ffn/gate_proj/bias", "ffn/up_proj/kernel", "ffn/up_proj/bias",
            "ffn/down_proj/kernel", "ffn/down_proj/bias",
        ])
        shapes = {w.path.split("/", 1)[1]: tuple(w.shape) for w in block.weights}
        assert shapes["per_dim_scale"] == (4,)
        assert shapes["query_ln/scale"] == (4,) and shapes["key_ln/scale"] == (4,)
        assert shapes["pre_attn_ln/scale"] == (8,)
        assert shapes["ffn/gate_proj/kernel"] == (8, 32) and shapes["ffn/down_proj/kernel"] == (32, 8)
        assert all(w.trainable for w in block.weights)
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(block.per_dim_scale), np.zeros(4))

    def test_call_builds_the_same_21_variables_without_an_explicit_build(self):
        block = TabFMAttentionBlock(8, 2, 32)
        block(np.zeros((2, 5, 8), np.float32))
        assert len(block.weights) == 21

    def test_compute_output_shape_is_the_query_shape(self):
        assert TabFMAttentionBlock(8, 2, 32).compute_output_shape((None, 7, 8)) == (None, 7, 8)

    # --- serialization ------------------------------------------------

    def test_keras_round_trip_restores_every_weight_value(self, tmp_path):
        block = TabFMAttentionBlock(8, 2, 32)
        x_in = keras.Input((6, 8))
        kv_in = keras.Input((4, 8))
        keep_in = keras.Input((1, 1, 4), dtype="bool")
        model = keras.Model([x_in, kv_in, keep_in], block(x_in, kv=kv_in, key_keep=keep_in))
        _randomized(block, 11)
        rng = np.random.default_rng(0)
        data = [
            rng.standard_normal((3, 6, 8)).astype(np.float32),
            rng.standard_normal((3, 4, 8)).astype(np.float32),
            (np.arange(4)[None, :] < np.array([4, 2, 1])[:, None])[:, None, None, :],
        ]
        before = keras.ops.convert_to_numpy(model(data))
        path = os.path.join(tmp_path, "block.keras")
        model.save(path)
        loaded = keras.models.load_model(path)
        after = keras.ops.convert_to_numpy(loaded(data))
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=0)
        loaded_block = [layer for layer in loaded.layers if isinstance(layer, TabFMAttentionBlock)][0]
        assert len(loaded_block.weights) == 21
        for original, restored in zip(block.weights, loaded_block.weights):
            np.testing.assert_array_equal(
                keras.ops.convert_to_numpy(original), keras.ops.convert_to_numpy(restored))

    # --- parity -------------------------------------------------------

    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("case", CASES, ids=repr)
    def test_matches_the_float64_reference_through_the_weight_map(self, case, seed):
        sd32, q, kv, keep, freqs = _draw(case, seed)
        block = _keras_block(sd32, case)
        actual = _keras_out(block, q, kv, keep, freqs)
        expected = _ref_out(sd32, case, q, kv, keep, freqs)
        assert actual.shape == expected.shape == (BATCH, case.queries, case.dim)
        np.testing.assert_allclose(actual, expected, atol=PARITY_ATOL, rtol=0)

    @pytest.mark.parametrize("seed", SEEDS)
    def test_parity_without_a_mask_matches_the_reference(self, seed):
        case = CASES[0]
        sd32, q, kv, _, freqs = _draw(case, seed)
        block = _keras_block(sd32, case)
        actual = _keras_out(block, q, kv, None, freqs)
        expected = _ref_out(sd32, case, q, kv, None, freqs)
        np.testing.assert_allclose(actual, expected, atol=PARITY_ATOL, rtol=0)

    def test_the_pinned_g_block_still_bounds_the_float32_noise_floor(self):
        """The reference's own float32-vs-float64 gap on these inputs is the pinned one.

        Re-measures ``g_block`` over 12 seeds and the three cases. The pin is the max of
        exactly this measurement (D-013); a re-measurement above twice the pin means the
        bar ``10 * G_BLOCK`` no longer rests on the noise floor it names.
        """
        worst = 0.0
        for case in CASES:
            for seed in NOISE_SEEDS:
                sd32, q, kv, keep, freqs = _draw(case, seed)
                o32 = _ref_out(sd32, case, q, kv, keep, freqs, dtype=np.float32)
                o64 = _ref_out(sd32, case, q, kv, keep, freqs, dtype=np.float64)
                assert o32.dtype == np.float32
                worst = max(worst, float(np.max(np.abs(o32.astype(np.float64) - o64))))
        assert worst <= 2 * G_BLOCK, worst
        assert worst >= G_BLOCK / 4, worst  # the pin is not stale-high either

    # --- masks --------------------------------------------------------

    def test_a_masked_key_has_exactly_zero_influence(self):
        case = CASES[1]
        sd32, q, kv, keep, freqs = _draw(case, 0)
        block = _keras_block(sd32, case)
        base = _keras_out(block, q, kv, keep, freqs)
        perturbed = kv.copy()
        rng = np.random.default_rng(99)
        masked = ~np.broadcast_to(keep[:, 0, 0, :], kv.shape[:2])
        assert masked.any()
        perturbed[masked] = rng.standard_normal((int(masked.sum()), case.dim)).astype(np.float32) * 50.0
        assert not np.array_equal(perturbed, kv)
        np.testing.assert_allclose(
            _keras_out(block, q, perturbed, keep, freqs), base, atol=0, rtol=0)

    def test_a_kept_key_does_change_the_output(self):
        case = CASES[1]
        sd32, q, kv, keep, freqs = _draw(case, 0)
        block = _keras_block(sd32, case)
        base = _keras_out(block, q, kv, keep, freqs)
        perturbed = kv.copy()
        perturbed[0, 0] += 1.0  # key 0 is kept in every batch element
        assert np.max(np.abs(_keras_out(block, q, perturbed, keep, freqs) - base)) > 100 * PARITY_ATOL

    def test_a_query_with_no_kept_key_stays_finite(self):
        case = CASES[1]
        sd32, q, kv, keep, freqs = _draw(case, 0)
        block = _keras_block(sd32, case)
        none_kept = np.zeros_like(keep)
        out = _keras_out(block, q, kv, none_kept, freqs)
        assert np.isfinite(out).all()

    def test_a_mask_with_a_broadcast_key_axis_is_rejected(self):
        case = CASES[1]
        sd32, q, kv, _, _ = _draw(case, 0)
        block = _keras_block(sd32, case)
        with pytest.raises(ValueError, match="broadcast across"):
            block(q, kv=kv, key_keep=np.ones((BATCH, 1, 1, 1), bool))

    # --- scale --------------------------------------------------------

    def test_the_zero_default_per_dim_scale_gives_the_documented_query_scale(self):
        """Identity projections and a zeroed feed-forward reduce the block to hand NumPy.

        With ``per_dim_scale = 0`` the query factor is
        ``1.442695041 * softplus(0) / sqrt(head_dim)``; the expected output is written
        out here step by step, independently of the reference module.
        """
        dim, length = 4, 3
        block = TabFMAttentionBlock(dim, 1, 8)
        block.build((None, None, dim))
        eye = np.eye(dim, dtype=np.float32)
        for proj in (block.q_proj, block.k_proj, block.v_proj, block.out_proj):
            proj.kernel.assign(eye)
            proj.bias.assign(np.zeros(dim, np.float32))
        block.ffn.down_proj.kernel.assign(np.zeros((8, dim), np.float32))
        block.ffn.down_proj.bias.assign(np.zeros(dim, np.float32))
        x = np.random.default_rng(5).standard_normal((2, length, dim)).astype(np.float32)

        def rms(a):
            return a / np.sqrt(np.mean(a ** 2, axis=-1, keepdims=True) + 1e-6)

        x64 = x.astype(np.float64)
        n = rms(x64)
        q = rms(n) * (1.442695041 * np.log(2.0) / np.sqrt(dim))
        k = rms(n)
        logits = np.einsum("bqd,bkd->bqk", q, k)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        expected = x64 + rms(np.einsum("bqk,bkd->bqd", p, n))

        actual = keras.ops.convert_to_numpy(block(x))
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)

    # --- XLA ----------------------------------------------------------

    def test_jit_compile_matches_eager_at_two_lengths(self):
        """One compiled function with unknown lengths, called at two shapes (CPU)."""
        case = CASES[0]
        sd32, _, _, _, freqs = _draw(case, 0)
        block = _keras_block(sd32, case)
        freqs = tf.constant(freqs)

        @tf.function(jit_compile=True, input_signature=[
            tf.TensorSpec([None, None, case.dim], tf.float32),
            tf.TensorSpec([None, None, case.dim], tf.float32),
            tf.TensorSpec([None, 1, 1, None], tf.bool),
        ])
        def compiled(x, kv, keep):
            return block(x, kv=kv, key_keep=keep, rope_freqs=freqs)

        rng = np.random.default_rng(1)
        for queries, keys in ((6, 6), (9, 4)):
            x = rng.standard_normal((BATCH, queries, case.dim)).astype(np.float32)
            kv = rng.standard_normal((BATCH, keys, case.dim)).astype(np.float32)
            keep = (np.arange(keys)[None, :] < np.array([keys, max(1, keys // 2), 1])[:, None])
            keep = keep[:, None, None, :]
            eager = _keras_out(block, x, kv, keep, freqs)
            jitted = keras.ops.convert_to_numpy(compiled(x, kv, keep))
            np.testing.assert_allclose(jitted, eager, atol=PARITY_ATOL, rtol=0)

    # --- weight map ---------------------------------------------------

    @pytest.mark.parametrize("case", CASES, ids=repr)
    def test_the_weight_map_pairs_each_official_tensor_with_one_variable(self, case):
        block = TabFMAttentionBlock(case.dim, case.heads, case.ff)
        block.build((None, None, case.dim))
        entries = attention_block_map(block, case.prefix)
        shapes = ref.mab_param_shapes(case.prefix, case.dim, case.heads, case.ff)
        names = [name for name, _, _ in entries]
        assert len(entries) == 21
        assert sorted(names) == sorted(shapes)
        assert len({id(variable) for _, variable, _ in entries}) == 21
        assert {id(variable) for _, variable, _ in entries} == {id(w) for w in block.weights}
        for name, variable, transform in entries:
            official = np.arange(int(np.prod(shapes[name])), dtype=np.float32).reshape(shapes[name])
            assert tuple(transform(official).shape) == tuple(variable.shape), name
            is_kernel = name.endswith(".weight") and len(shapes[name]) == 2
            if is_kernel:
                np.testing.assert_array_equal(transform(official), official.T)
            else:
                np.testing.assert_array_equal(transform(official), official)

    def test_the_weight_map_needs_a_built_block(self):
        with pytest.raises(ValueError, match="needs a built block"):
            attention_block_map(TabFMAttentionBlock(8, 2, 32), "blocks.0")
