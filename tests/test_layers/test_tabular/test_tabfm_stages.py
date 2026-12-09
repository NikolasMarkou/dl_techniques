"""Tests for the TabFM stage layers (``src/dl_techniques/layers/tabular/tabfm_*.py``).

``TestTabFMInducedBlock``, ``TestTabFMColumnStage`` and ``TestTabFMRowStage`` (plan
step 6) hold the contract set for the induced set block (43 variables), the column
stage and the row stage: construction validation, ``get_config``, explicit ``build``
(variable counts), a ``.keras`` round trip on values (the row stage's rotary
frequencies included), parity against the independent float64 NumPy transcription of
the upstream forward (``tabfm_numpy_reference.induced_block`` / ``column_stage`` /
``row_stage``) through ``induced_block_map`` / ``column_stage_map`` /
``row_stage_map``, the mask and isolation invariants of each stage, XLA at two sizes,
and a check that each map equals the reference's names and shapes. The attention
block they are built from is tested in ``test_tabfm_blocks.py``.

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

from dl_techniques.layers.tabular.tabfm_column_stage import TabFMColumnStage
from dl_techniques.layers.tabular.tabfm_induced_block import TabFMInducedBlock
from dl_techniques.layers.tabular.tabfm_row_stage import TabFMRowStage
from dl_techniques.models.tabular.tabfm.official_weights import (
    column_stage_map,
    induced_block_map,
    row_stage_map,
)
from tests.test_layers.test_tabular import tabfm_numpy_reference as ref
from tests.test_layers.test_tabular.test_tabfm_blocks import NOISE_SEEDS, SEEDS, _randomized

# The float32 matmul would otherwise run in TF32 on an Ampere GPU. Measured CPU-only.
pytestmark = pytest.mark.usefixtures("tf32_disabled")

TINY = ref.tiny_config("classification")

# g of the three stage layers: the float32-vs-float64 gap of the NumPy reference on the
# very inputs the parity tests draw, the max over seeds 0..11, measured on CPU by
# plans/plan-2026-12-09T083124-23afd826/scratch_step6/measure_g.py (output in
# measure_g.txt; decisions.md D-016): induced block 2.222e-06, column stage 7.010e-06,
# row stage (both outputs) 3.754e-06. The Keras layers run float32 end to end, so their
# gap to the float64 reference is the same kind of rounding noise. Each bar is 10 * g,
# rtol = 0; every mutant must move the output by at least 10 * bar.
G_INDUCED = 2.222e-06
G_COLUMN = 7.010e-06
G_ROW = 3.754e-06
INDUCED_ATOL = 10 * G_INDUCED
COLUMN_ATOL = 10 * G_COLUMN
ROW_ATOL = 10 * G_ROW

DIM = int(TINY["embed_dim"])
FF = DIM * int(TINY["ff_factor"])
COL_HEADS = int(TINY["col_nhead"])
COL_INDS = int(TINY["col_num_inds"])
COL_BLOCKS = int(TINY["col_num_blocks"])
ROW_HEADS = int(TINY["row_nhead"])
ROW_BLOCKS = int(TINY["row_num_blocks"])
NUM_CLS = int(TINY["row_num_cls"])

INDUCED_PREFIX = "col_embedder.tf_col.blocks.0"
#: (batch, set length) of the induced block grid; keys kept per batch element
INDUCED_SHAPE = (3, 7)
INDUCED_KEPT = np.array([7, 4, 1])
#: (batch, rows, columns) of the column stage grid; train rows per batch element
COLUMN_SHAPE = (4, 9, 4)
COLUMN_TRAIN = np.array([9, 7, 4, 1])
#: (batch, rows, columns incl. the CLS columns) of the row stage grid; active features per element
#: (element 0 has no padded column, element 3 has only the CLS columns)
ROW_SHAPE = (4, 5, 8)
ROW_D = np.array([6, 5, 2, 0])

#: The 21 variables of one attention block as ``<sub-layer>/<weight>`` (``w.path`` minus its root).
BLOCK_VARIABLES = (
    "per_dim_scale",
    "pre_attn_ln/scale", "post_attn_ln/scale", "pre_ff_ln/scale", "post_ff_ln/scale",
    "query_ln/scale", "key_ln/scale",
    "q_proj/kernel", "q_proj/bias", "k_proj/kernel", "k_proj/bias",
    "v_proj/kernel", "v_proj/bias", "out_proj/kernel", "out_proj/bias",
    "ffn/gate_proj/kernel", "ffn/gate_proj/bias", "ffn/up_proj/kernel", "ffn/up_proj/bias",
    "ffn/down_proj/kernel", "ffn/down_proj/bias",
)


def _sd32(rng):
    """A tiny-config reference state dict rounded to float32 (what the layers load)."""
    sd = ref.random_state_dict(TINY, rng)
    return {key: value.astype(np.float32) for key, value in sd.items()}


def _fill(entries, sd32):
    """Load a weight map from ``sd32`` into its variables, checking every shape."""
    for name, variable, transform in entries:
        value = transform(sd32[name])
        assert tuple(value.shape) == tuple(variable.shape), name
        variable.assign(value)


def _numpy(tensor):
    return keras.ops.convert_to_numpy(tensor)


def _draw_induced(seed):
    rng = np.random.default_rng(seed)
    sd32 = _sd32(rng)
    batch, length = INDUCED_SHAPE
    src = rng.standard_normal((batch, length, DIM)).astype(np.float32)
    keep = (np.arange(length)[None, :] < INDUCED_KEPT[:, None])[:, None, None, :]
    return sd32, src, keep


def _induced_layer(sd32, prefix=INDUCED_PREFIX):
    layer = TabFMInducedBlock(DIM, COL_HEADS, FF, COL_INDS)
    layer.build((None, None, DIM))
    _fill(induced_block_map(layer, prefix), sd32)
    return layer


def _induced_ref(sd32, src, keep, dtype=np.float64):
    return ref.induced_block(sd32, INDUCED_PREFIX, src, keep, nhead=COL_HEADS, dtype=dtype)


def _draw_column(seed):
    rng = np.random.default_rng(seed)
    sd32 = _sd32(rng)
    batch, rows, cols = COLUMN_SHAPE
    x = rng.standard_normal((batch, rows, cols, DIM)).astype(np.float32)
    return sd32, x, COLUMN_TRAIN.copy()


def _column_layer(sd32, prefix="col_embedder", num_blocks=COL_BLOCKS):
    layer = TabFMColumnStage(DIM, num_blocks, COL_HEADS, FF, COL_INDS)
    layer.build((None, None, None, DIM))
    _fill(column_stage_map(layer, prefix), sd32)
    return layer


def _column_ref(sd32, x, train_size, dtype=np.float64):
    return ref.column_stage(
        sd32, "col_embedder", x, train_size, num_blocks=COL_BLOCKS, nhead=COL_HEADS, dtype=dtype)


def _draw_row(seed):
    rng = np.random.default_rng(seed)
    sd32 = _sd32(rng)
    batch, rows, cols = ROW_SHAPE
    x = rng.standard_normal((batch, rows, cols, DIM)).astype(np.float32)
    return sd32, x, ROW_D.copy()


def _row_layer(sd32, output_full=True, prefix="row_interactor", load_rope=True):
    layer = TabFMRowStage(DIM, ROW_BLOCKS, ROW_HEADS, FF, NUM_CLS, output_full)
    layer.build((None, None, None, DIM))
    entries = row_stage_map(layer, prefix)
    if not load_rope:
        entries = [entry for entry in entries if not entry[0].endswith("rope.freqs")]
    _fill(entries, sd32)
    return layer


def _row_ref(sd32, x, d, output_full=True, prefix="row_interactor", dtype=np.float64):
    return ref.row_stage(
        sd32, prefix, x, d, num_blocks=ROW_BLOCKS, nhead=ROW_HEADS, num_cls=NUM_CLS,
        output_full=output_full, dtype=dtype)


def _roundtrip(layer, inputs, data, tmp_path, filename):
    """Save a functional model around ``layer`` to ``.keras`` and reload it; return both outputs.

    The weights are randomized AFTER the model is built (before that a layer has no
    variables yet and the round trip would compare untouched initial values).
    """
    model = keras.Model(inputs, layer(*inputs))
    assert layer.weights
    _randomized(layer, 11)
    before = _numpy(model(data))
    path = os.path.join(tmp_path, filename)
    model.save(path)
    loaded = keras.models.load_model(path)
    return before, _numpy(loaded(data)), loaded


# ---------------------------------------------------------------------


class TestTabFMInducedBlock:
    """``TabFMInducedBlock``: contract, serialization, parity and the key-mask wiring."""

    # --- construction -------------------------------------------------

    @pytest.mark.parametrize("kwargs, message", [
        (dict(dim=0, num_heads=2, ff_dim=8, num_inds=4), "dim must be positive"),
        (dict(dim=8, num_heads=0, ff_dim=8, num_inds=4), "num_heads must be positive"),
        (dict(dim=8, num_heads=2, ff_dim=0, num_inds=4), "ff_dim must be positive"),
        (dict(dim=8, num_heads=2, ff_dim=8, num_inds=0), "num_inds must be positive"),
        (dict(dim=8, num_heads=2, ff_dim=8, num_inds=-3), "num_inds must be positive"),
        (dict(dim=8, num_heads=2, ff_dim=8, num_inds=4, norm_epsilon=0.0), "norm_epsilon must be positive"),
        (dict(dim=10, num_heads=4, ff_dim=8, num_inds=4), r"dim \(10\) must be divisible by num_heads \(4\)"),
    ])
    def test_construction_validation(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            TabFMInducedBlock(**kwargs)

    def test_build_rejects_a_wrong_rank_and_a_wrong_width(self):
        with pytest.raises(ValueError, match="rank-3"):
            TabFMInducedBlock(8, 2, 32, 4).build((None, 5, 8, 1))
        with pytest.raises(ValueError, match="last axis of the input must be dim=8"):
            TabFMInducedBlock(8, 2, 32, 4).build((None, 5, 6))

    def test_defaults_and_registered_name(self):
        layer = TabFMInducedBlock(8, 2, 32, 4)
        assert layer.norm_epsilon == 1e-6
        assert keras.saving.get_registered_name(TabFMInducedBlock) == (
            "dl_techniques.layers.tabular.tabfm_induced_block>TabFMInducedBlock")
        assert (layer.ind_vectors.name, layer.mab1.name, layer.mab2.name) == ("ind_vectors", "mab1", "mab2")

    # --- config -------------------------------------------------------

    def test_get_config_round_trip(self):
        layer = TabFMInducedBlock(
            16, 4, 48, 6, norm_epsilon=1e-5,
            kernel_initializer=keras.initializers.RandomNormal(stddev=0.02, seed=3),
            bias_initializer="ones", name="induced")
        config = layer.get_config()
        json.dumps(config)
        for key in ("dim", "num_heads", "ff_dim", "num_inds", "norm_epsilon",
                    "kernel_initializer", "bias_initializer", "name"):
            assert key in config
        clone = TabFMInducedBlock.from_config(config)
        assert clone.get_config() == config
        assert (clone.dim, clone.num_heads, clone.ff_dim, clone.num_inds) == (16, 4, 48, 6)

    def test_the_two_attention_blocks_draw_independent_kernels(self):
        layer = TabFMInducedBlock(8, 2, 32, 4, kernel_initializer=keras.initializers.GlorotUniform())
        layer.build((None, None, 8))
        assert not np.array_equal(_numpy(layer.mab1.q_proj.kernel), _numpy(layer.mab2.q_proj.kernel))

    # --- build --------------------------------------------------------

    def test_explicit_build_creates_all_43_variables(self):
        layer = TabFMInducedBlock(8, 2, 32, 4)
        assert not layer.weights
        layer.build((None, None, 8))
        assert len(layer.weights) == 43
        names = sorted(w.path.split("/", 1)[1] for w in layer.weights)
        expected = ["ind_vectors/register_tokens"]
        expected += [f"{half}/{name}" for half in ("mab1", "mab2") for name in BLOCK_VARIABLES]
        assert names == sorted(expected)
        shapes = {w.path.split("/", 1)[1]: tuple(w.shape) for w in layer.weights}
        assert shapes["ind_vectors/register_tokens"] == (1, 4, 8)
        assert all(w.trainable for w in layer.weights)

    def test_call_builds_the_same_43_variables_without_an_explicit_build(self):
        layer = TabFMInducedBlock(8, 2, 32, 4)
        layer(np.zeros((2, 5, 8), np.float32))
        assert len(layer.weights) == 43

    def test_compute_output_shape_is_the_input_shape(self):
        assert TabFMInducedBlock(8, 2, 32, 4).compute_output_shape((None, 7, 8)) == (None, 7, 8)

    # --- serialization ------------------------------------------------

    def test_keras_round_trip_restores_every_weight_value(self, tmp_path):
        layer = TabFMInducedBlock(8, 2, 32, 4)
        inputs = [keras.Input((6, 8)), keras.Input((1, 1, 6), dtype="bool")]
        rng = np.random.default_rng(0)
        data = [
            rng.standard_normal((3, 6, 8)).astype(np.float32),
            (np.arange(6)[None, :] < np.array([6, 3, 1])[:, None])[:, None, None, :],
        ]
        before, after, loaded = _roundtrip(layer, inputs, data, tmp_path, "induced.keras")
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=0)
        restored = [x for x in loaded.layers if isinstance(x, TabFMInducedBlock)][0]
        assert len(restored.weights) == 43
        for original, again in zip(layer.weights, restored.weights):
            np.testing.assert_array_equal(_numpy(original), _numpy(again))

    # --- parity -------------------------------------------------------

    @pytest.mark.parametrize("seed", SEEDS)
    def test_matches_the_float64_reference_through_the_weight_map(self, seed):
        sd32, src, keep = _draw_induced(seed)
        actual = _numpy(_induced_layer(sd32)(src, key_keep=keep))
        expected = _induced_ref(sd32, src, keep)
        assert actual.shape == expected.shape == (*INDUCED_SHAPE, DIM)
        np.testing.assert_allclose(actual, expected, atol=INDUCED_ATOL, rtol=0)

    @pytest.mark.parametrize("seed", SEEDS)
    def test_parity_without_a_mask_matches_the_reference(self, seed):
        sd32, src, _ = _draw_induced(seed)
        actual = _numpy(_induced_layer(sd32)(src))
        np.testing.assert_allclose(actual, _induced_ref(sd32, src, None), atol=INDUCED_ATOL, rtol=0)

    def test_the_pinned_g_still_bounds_the_float32_noise_floor(self):
        """Re-measure the reference's float32-vs-float64 gap over 12 seeds (CPU); see D-016."""
        worst = 0.0
        for seed in NOISE_SEEDS:
            sd32, src, keep = _draw_induced(seed)
            o32 = _induced_ref(sd32, src, keep, dtype=np.float32)
            o64 = _induced_ref(sd32, src, keep, dtype=np.float64)
            assert o32.dtype == np.float32
            worst = max(worst, float(np.max(np.abs(o32.astype(np.float64) - o64))))
        assert worst <= 2 * G_INDUCED, worst
        assert worst >= G_INDUCED / 4, worst

    # --- the key mask limits only the first block ---------------------

    def test_a_masked_row_has_exactly_zero_influence_on_the_summary(self):
        """A masked row is read by nobody as a key: perturbing it moves only its own output."""
        sd32, src, keep = _draw_induced(0)
        layer = _induced_layer(sd32)
        base = _numpy(layer(src, key_keep=keep))
        perturbed = src.copy()
        perturbed[1, 6] += 40.0  # batch element 1 keeps 4 rows; row 6 is masked
        out = _numpy(layer(perturbed, key_keep=keep))
        others = np.ones(src.shape[:2], bool)
        others[1, 6] = False
        np.testing.assert_allclose(out[others], base[others], atol=0, rtol=0)
        assert np.max(np.abs(out[1, 6] - base[1, 6])) > 100 * INDUCED_ATOL  # its own query row moved

    def test_a_kept_row_changes_every_row_of_its_batch_element(self):
        sd32, src, keep = _draw_induced(0)
        layer = _induced_layer(sd32)
        base = _numpy(layer(src, key_keep=keep))
        perturbed = src.copy()
        perturbed[0, 0] += 1.0  # row 0 is kept in every element
        out = _numpy(layer(perturbed, key_keep=keep))
        moved = np.max(np.abs(out[0] - base[0]), axis=-1)
        assert (moved > 100 * INDUCED_ATOL).all()
        np.testing.assert_allclose(out[1:], base[1:], atol=0, rtol=0)

    def test_the_key_mask_is_not_applied_to_the_second_block(self):
        """Hiding rows from the summary must not hide them from their own read of it.

        With two different masks over the SAME set, the masked rows still receive an
        output computed from the summary: it differs from the unmasked output (the
        summary changed) but a masked row is never zeroed or dropped.
        """
        sd32, src, keep = _draw_induced(1)
        layer = _induced_layer(sd32)
        masked = _numpy(layer(src, key_keep=keep))
        unmasked = _numpy(layer(src))
        assert masked.shape == unmasked.shape
        assert np.isfinite(masked).all()
        # element 2 keeps one row: its masked rows still carry their own residual stream
        assert np.max(np.abs(masked[2, 3] - unmasked[2, 3])) > 100 * INDUCED_ATOL
        assert np.max(np.abs(masked[2, 3] - src[2, 3])) > 0

    # --- XLA ----------------------------------------------------------

    def test_jit_compile_matches_eager_at_two_lengths(self):
        sd32, _, _ = _draw_induced(0)
        layer = _induced_layer(sd32)

        @tf.function(jit_compile=True, input_signature=[
            tf.TensorSpec([None, None, DIM], tf.float32),
            tf.TensorSpec([None, 1, 1, None], tf.bool),
        ])
        def compiled(x, keep):
            return layer(x, key_keep=keep)

        rng = np.random.default_rng(1)
        for batch, length in ((3, 7), (2, 5)):
            x = rng.standard_normal((batch, length, DIM)).astype(np.float32)
            keep = (np.arange(length)[None, :] < np.array([length, 2, 1])[:batch, None])[:, None, None, :]
            eager = _numpy(layer(x, key_keep=keep))
            np.testing.assert_allclose(_numpy(compiled(x, keep)), eager, atol=INDUCED_ATOL, rtol=0)

    # --- weight map ---------------------------------------------------

    def test_the_weight_map_equals_the_reference_names_and_shapes(self):
        layer = TabFMInducedBlock(DIM, COL_HEADS, FF, COL_INDS)
        layer.build((None, None, DIM))
        entries = induced_block_map(layer, INDUCED_PREFIX)
        shapes = {name: shape for name, shape in ref.param_shapes(TINY).items()
                  if name.startswith(INDUCED_PREFIX + ".")}
        _assert_map_equals_reference(entries, shapes, layer, expected_count=43)
        by_name = {name: transform for name, _, transform in entries}
        bank = np.arange(COL_INDS * DIM, dtype=np.float32).reshape(COL_INDS, DIM)
        np.testing.assert_array_equal(
            by_name[f"{INDUCED_PREFIX}.ind_vectors"](bank), bank[None])

    def test_the_weight_map_needs_a_built_block(self):
        with pytest.raises(ValueError, match="needs a built block"):
            induced_block_map(TabFMInducedBlock(8, 2, 32, 4), "blocks.0")


def _assert_map_equals_reference(entries, shapes, layer, expected_count):
    """Names/shapes of a map (after the transform) equal the reference's exactly; every name and variable once."""
    names = [name for name, _, _ in entries]
    assert len(entries) == expected_count
    assert len(set(names)) == len(names)
    assert sorted(names) == sorted(shapes)
    assert len({id(variable) for _, variable, _ in entries}) == expected_count
    assert {id(variable) for _, variable, _ in entries} == {id(w) for w in layer.weights}
    for name, variable, transform in entries:
        official = np.arange(int(np.prod(shapes[name])), dtype=np.float32).reshape(shapes[name])
        assert tuple(transform(official).shape) == tuple(variable.shape), name


# ---------------------------------------------------------------------


class TestTabFMColumnStage:
    """``TabFMColumnStage``: contract, serialization, parity, train-row mask and column isolation."""

    # --- construction -------------------------------------------------

    @pytest.mark.parametrize("kwargs, message", [
        (dict(dim=8, num_blocks=0, num_heads=2, ff_dim=8, num_inds=4), "num_blocks must be positive"),
        (dict(dim=0, num_blocks=1, num_heads=2, ff_dim=8, num_inds=4), "dim must be positive"),
        (dict(dim=8, num_blocks=1, num_heads=2, ff_dim=8, num_inds=0), "num_inds must be positive"),
        (dict(dim=8, num_blocks=1, num_heads=2, ff_dim=8, num_inds=4, norm_epsilon=-1.0),
         "norm_epsilon must be positive"),
        (dict(dim=10, num_blocks=1, num_heads=4, ff_dim=8, num_inds=4),
         r"dim \(10\) must be divisible by num_heads \(4\)"),
    ])
    def test_construction_validation(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            TabFMColumnStage(**kwargs)

    def test_build_rejects_a_wrong_rank_and_a_wrong_width(self):
        with pytest.raises(ValueError, match="rank-4"):
            TabFMColumnStage(8, 1, 2, 32, 4).build((None, 5, 8))
        with pytest.raises(ValueError, match="last axis of the input must be dim=8"):
            TabFMColumnStage(8, 1, 2, 32, 4).build((None, 5, 3, 6))

    def test_defaults_and_registered_name(self):
        stage = TabFMColumnStage(8, 2, 2, 32, 4)
        assert stage.norm_epsilon == 1e-6
        assert [block.name for block in stage.blocks] == ["block_0", "block_1"]
        assert (stage.out_w.name, stage.ln_w.name) == ("out_w", "ln_w")
        assert keras.saving.get_registered_name(TabFMColumnStage) == (
            "dl_techniques.layers.tabular.tabfm_column_stage>TabFMColumnStage")

    # --- config -------------------------------------------------------

    def test_get_config_round_trip(self):
        stage = TabFMColumnStage(
            16, 2, 4, 48, 6, norm_epsilon=1e-5,
            kernel_initializer=keras.initializers.RandomNormal(stddev=0.02, seed=3),
            bias_initializer="ones", name="col")
        config = stage.get_config()
        json.dumps(config)
        for key in ("dim", "num_blocks", "num_heads", "ff_dim", "num_inds", "norm_epsilon",
                    "kernel_initializer", "bias_initializer", "name"):
            assert key in config
        clone = TabFMColumnStage.from_config(config)
        assert clone.get_config() == config
        assert (clone.dim, clone.num_blocks, clone.num_inds) == (16, 2, 6)

    def test_equal_width_blocks_draw_independent_kernels(self):
        stage = TabFMColumnStage(8, 2, 2, 32, 4, kernel_initializer=keras.initializers.GlorotUniform())
        stage.build((None, None, None, 8))
        first, second = stage.blocks
        assert not np.array_equal(_numpy(first.mab1.q_proj.kernel), _numpy(second.mab1.q_proj.kernel))
        assert not np.array_equal(_numpy(first.mab1.q_proj.kernel), _numpy(stage.out_w.kernel))

    # --- build --------------------------------------------------------

    @pytest.mark.parametrize("num_blocks", [COL_BLOCKS, 3])
    def test_explicit_build_creates_every_variable(self, num_blocks):
        stage = TabFMColumnStage(8, num_blocks, 2, 32, 4)
        assert not stage.weights
        stage.build((None, None, None, 8))
        assert len(stage.weights) == 43 * num_blocks + 3  # 3 blocks: 132
        assert all(w.trainable for w in stage.weights)
        names = sorted(w.path.split("/", 1)[1] for w in stage.weights)
        expected = ["out_w/kernel", "out_w/bias", "ln_w/scale"]
        for index in range(num_blocks):
            expected.append(f"block_{index}/ind_vectors/register_tokens")
            expected += [f"block_{index}/{half}/{name}" for half in ("mab1", "mab2") for name in BLOCK_VARIABLES]
        assert names == sorted(expected)

    def test_three_blocks_have_132_variables(self):
        stage = TabFMColumnStage(8, 3, 2, 32, 4)
        stage.build((None, None, None, 8))
        assert len(stage.weights) == 132

    def test_call_builds_the_same_variables_without_an_explicit_build(self):
        stage = TabFMColumnStage(8, 2, 2, 32, 4)
        stage(np.zeros((2, 5, 3, 8), np.float32), np.array([5, 2]))
        assert len(stage.weights) == 43 * 2 + 3

    def test_compute_output_shape_is_the_input_shape(self):
        assert TabFMColumnStage(8, 1, 2, 32, 4).compute_output_shape((None, 5, 3, 8)) == (None, 5, 3, 8)

    # --- serialization ------------------------------------------------

    def test_keras_round_trip_restores_every_weight_value(self, tmp_path):
        stage = TabFMColumnStage(8, 2, 2, 32, 4)
        inputs = [keras.Input((6, 3, 8)), keras.Input((), dtype="int32")]
        rng = np.random.default_rng(0)
        data = [rng.standard_normal((3, 6, 3, 8)).astype(np.float32), np.array([6, 3, 1], np.int32)]
        before, after, loaded = _roundtrip(stage, inputs, data, tmp_path, "column.keras")
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=0)
        restored = [x for x in loaded.layers if isinstance(x, TabFMColumnStage)][0]
        assert len(restored.weights) == 43 * 2 + 3
        for original, again in zip(stage.weights, restored.weights):
            np.testing.assert_array_equal(_numpy(original), _numpy(again))

    # --- parity -------------------------------------------------------

    @pytest.mark.parametrize("seed", SEEDS)
    def test_matches_the_float64_reference_through_the_weight_map(self, seed):
        sd32, x, train_size = _draw_column(seed)
        actual = _numpy(_column_layer(sd32)(x, train_size))
        expected = _column_ref(sd32, x, train_size)
        assert actual.shape == expected.shape == (*COLUMN_SHAPE[:2], COLUMN_SHAPE[2], DIM)
        np.testing.assert_allclose(actual, expected, atol=COLUMN_ATOL, rtol=0)

    def test_an_int64_train_size_gives_the_same_output(self):
        sd32, x, train_size = _draw_column(0)
        stage = _column_layer(sd32)
        np.testing.assert_allclose(
            _numpy(stage(x, train_size.astype(np.int64))), _numpy(stage(x, train_size.astype(np.int32))),
            atol=0, rtol=0)

    def test_the_pinned_g_still_bounds_the_float32_noise_floor(self):
        """Re-measure the reference's float32-vs-float64 gap over 12 seeds (CPU); see D-016."""
        worst = 0.0
        for seed in NOISE_SEEDS:
            sd32, x, train_size = _draw_column(seed)
            o32 = _column_ref(sd32, x, train_size, dtype=np.float32)
            o64 = _column_ref(sd32, x, train_size, dtype=np.float64)
            assert o32.dtype == np.float32
            worst = max(worst, float(np.max(np.abs(o32.astype(np.float64) - o64))))
        assert worst <= 2 * G_COLUMN, worst
        assert worst >= G_COLUMN / 4, worst

    # --- train-row mask, row and column isolation ---------------------

    def test_a_test_row_does_not_change_any_other_rows_output(self):
        """Test rows (>= train_size) are not read by the inducing points, so perturbing one moves only itself."""
        sd32, x, train_size = _draw_column(0)
        stage = _column_layer(sd32)
        base = _numpy(stage(x, train_size))
        rows = COLUMN_SHAPE[1]
        for b in range(1, 3):  # elements with train_size 7 and 4
            test_row = int(train_size[b])  # the first test row of element b
            assert test_row < rows
            perturbed = x.copy()
            perturbed[b, test_row] += 40.0
            out = _numpy(stage(perturbed, train_size))
            untouched = np.ones(out.shape[:3], bool)
            untouched[b, test_row] = False
            np.testing.assert_allclose(out[untouched], base[untouched], atol=0, rtol=0)
            assert np.max(np.abs(out[b, test_row] - base[b, test_row])) > 100 * COLUMN_ATOL

    def test_all_test_rows_together_leave_every_train_row_unchanged(self):
        sd32, x, train_size = _draw_column(1)
        stage = _column_layer(sd32)
        base = _numpy(stage(x, train_size))
        perturbed = x.copy()
        rng = np.random.default_rng(5)
        is_test = np.arange(COLUMN_SHAPE[1])[None, :] >= train_size[:, None]
        assert is_test.any()
        perturbed[is_test] = rng.standard_normal((int(is_test.sum()), COLUMN_SHAPE[2], DIM)).astype(np.float32) * 30
        out = _numpy(stage(perturbed, train_size))
        np.testing.assert_allclose(out[~is_test], base[~is_test], atol=0, rtol=0)

    def test_a_train_row_changes_the_test_rows_outputs(self):
        """Liveness arm: train rows ARE read, so a train-row change reaches test rows of its column."""
        sd32, x, train_size = _draw_column(0)
        stage = _column_layer(sd32)
        base = _numpy(stage(x, train_size))
        perturbed = x.copy()
        perturbed[1, 0, 2] += 1.0  # element 1 (train_size 7), train row 0, column 2
        out = _numpy(stage(perturbed, train_size))
        test_rows = out[1, 7:, 2] - base[1, 7:, 2]
        assert (np.max(np.abs(test_rows), axis=-1) > 100 * COLUMN_ATOL).all()
        # the other columns and the other batch elements never see it
        other_columns = [c for c in range(COLUMN_SHAPE[2]) if c != 2]
        np.testing.assert_allclose(out[1][:, other_columns], base[1][:, other_columns], atol=0, rtol=0)
        np.testing.assert_allclose(out[[0, 2, 3]], base[[0, 2, 3]], atol=0, rtol=0)

    def test_columns_and_batch_elements_are_independent_sequences(self):
        sd32, x, train_size = _draw_column(2)
        stage = _column_layer(sd32)
        base = _numpy(stage(x, train_size))
        perturbed = x.copy()
        perturbed[2, :, 1] = np.random.default_rng(3).standard_normal((COLUMN_SHAPE[1], DIM)).astype(np.float32)
        out = _numpy(stage(perturbed, train_size))
        untouched = np.ones(out.shape[:3], bool)
        untouched[2, :, 1] = False
        np.testing.assert_allclose(out[untouched], base[untouched], atol=0, rtol=0)
        assert np.max(np.abs(out[2, :, 1] - base[2, :, 1])) > 100 * COLUMN_ATOL

    def test_each_batch_element_uses_its_own_train_size(self):
        """Swapping two elements' train sizes (and nothing else) changes both elements' outputs."""
        sd32, x, train_size = _draw_column(0)
        stage = _column_layer(sd32)
        swapped = train_size.copy()
        swapped[[1, 2]] = swapped[[2, 1]]
        base = _numpy(stage(x, train_size))
        out = _numpy(stage(x, swapped))
        for b in (1, 2):
            assert np.max(np.abs(out[b] - base[b])) > 100 * COLUMN_ATOL
        np.testing.assert_allclose(out[[0, 3]], base[[0, 3]], atol=0, rtol=0)

    def test_a_batch_element_without_train_rows_stays_finite(self):
        """``train_size = 0``: the repo's mask rescue makes the output finite (documented exception)."""
        sd32, x, train_size = _draw_column(0)
        zero = train_size.copy()
        zero[0] = 0
        out = _numpy(_column_layer(sd32)(x, zero))
        assert np.isfinite(out).all()

    # --- XLA ----------------------------------------------------------

    def test_jit_compile_matches_eager_at_two_sizes(self):
        sd32, _, _ = _draw_column(0)
        stage = _column_layer(sd32)

        @tf.function(jit_compile=True, input_signature=[
            tf.TensorSpec([None, None, None, DIM], tf.float32),
            tf.TensorSpec([None], tf.int32),
        ])
        def compiled(x, train_size):
            return stage(x, train_size)

        rng = np.random.default_rng(1)
        for batch, rows, cols in ((3, 8, 3), (2, 5, 5)):
            x = rng.standard_normal((batch, rows, cols, DIM)).astype(np.float32)
            train_size = np.minimum(np.array([rows, 3, 1], np.int32)[:batch], rows)
            eager = _numpy(stage(x, train_size))
            np.testing.assert_allclose(_numpy(compiled(x, train_size)), eager, atol=COLUMN_ATOL, rtol=0)

    # --- weight map ---------------------------------------------------

    @pytest.mark.parametrize("prefix", ["col_embedder", "col_embedder_2"])
    def test_the_weight_map_equals_the_reference_names_and_shapes(self, prefix):
        stage = TabFMColumnStage(DIM, COL_BLOCKS, COL_HEADS, FF, COL_INDS)
        stage.build((None, None, None, DIM))
        entries = column_stage_map(stage, prefix)
        shapes = {name: shape for name, shape in ref.param_shapes(TINY).items()
                  if name.startswith(prefix + ".")}
        _assert_map_equals_reference(entries, shapes, stage, expected_count=43 * COL_BLOCKS + 3)
        transforms = {name: transform for name, _, transform in entries}
        out_w = np.arange(DIM * DIM, dtype=np.float32).reshape(DIM, DIM)
        np.testing.assert_array_equal(transforms[f"{prefix}.out_w.weight"](out_w), out_w.T)

    def test_the_weight_map_at_full_width_equals_the_reference_names_and_shapes(self):
        """Real ``v1_0_0`` widths (256 wide, 256 inducing points, 3 blocks): 6.4 M parameters, build only."""
        config = ref.v1_0_0_config("classification")
        stage = TabFMColumnStage(256, 3, 4, 1024, 256)
        stage.build((None, None, None, 256))
        entries = column_stage_map(stage, "col_embedder")
        shapes = {name: shape for name, shape in ref.param_shapes(config).items()
                  if name.startswith("col_embedder.")}
        _assert_map_equals_reference(entries, shapes, stage, expected_count=132)

    def test_the_weight_map_needs_a_built_stage(self):
        with pytest.raises(ValueError, match="needs a built stage"):
            column_stage_map(TabFMColumnStage(8, 1, 2, 32, 4), "col_embedder")


# ---------------------------------------------------------------------


class TestTabFMRowStage:
    """``TabFMRowStage``: contract, serialization, parity, column mask, CLS output and rotary frequencies."""

    # --- construction -------------------------------------------------

    @pytest.mark.parametrize("kwargs, message", [
        (dict(dim=8, num_blocks=0, num_heads=2, ff_dim=8, num_cls=2, output_full=True),
         "num_blocks must be positive"),
        (dict(dim=8, num_blocks=1, num_heads=2, ff_dim=8, num_cls=0, output_full=True),
         "num_cls must be positive"),
        (dict(dim=8, num_blocks=1, num_heads=2, ff_dim=8, num_cls=2, output_full="yes"),
         "output_full must be a bool"),
        (dict(dim=8, num_blocks=1, num_heads=2, ff_dim=8, num_cls=2, output_full=True, rope_base=0.0),
         "rope_base must be positive"),
        (dict(dim=0, num_blocks=1, num_heads=2, ff_dim=8, num_cls=2, output_full=True),
         "dim must be positive"),
        (dict(dim=10, num_blocks=1, num_heads=4, ff_dim=8, num_cls=2, output_full=True),
         r"dim \(10\) must be divisible by num_heads \(4\)"),
        (dict(dim=6, num_blocks=1, num_heads=2, ff_dim=8, num_cls=2, output_full=True),
         "even head_dim"),
    ])
    def test_construction_validation(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            TabFMRowStage(**kwargs)

    def test_build_rejects_a_wrong_rank_and_a_wrong_width(self):
        with pytest.raises(ValueError, match="rank-4"):
            TabFMRowStage(8, 1, 2, 32, 2, True).build((None, 5, 8))
        with pytest.raises(ValueError, match="last axis of the input must be dim=8"):
            TabFMRowStage(8, 1, 2, 32, 2, True).build((None, 5, 3, 6))

    def test_defaults_and_registered_name(self):
        stage = TabFMRowStage(8, 2, 2, 32, 2, True)
        assert stage.rope_base == 100000.0
        assert stage.norm_epsilon == 1e-6
        assert stage.head_dim == 4
        assert [block.name for block in stage.blocks] == ["block_0", "block_1"]
        assert stage.out_ln.name == "out_ln"
        assert keras.saving.get_registered_name(TabFMRowStage) == (
            "dl_techniques.layers.tabular.tabfm_row_stage>TabFMRowStage")

    # --- config -------------------------------------------------------

    def test_get_config_round_trip(self):
        stage = TabFMRowStage(
            16, 2, 4, 48, 3, False, rope_base=1234.5, norm_epsilon=1e-5,
            kernel_initializer=keras.initializers.RandomNormal(stddev=0.02, seed=3),
            bias_initializer="ones", name="row")
        config = stage.get_config()
        json.dumps(config)
        for key in ("dim", "num_blocks", "num_heads", "ff_dim", "num_cls", "output_full", "rope_base",
                    "norm_epsilon", "kernel_initializer", "bias_initializer", "name"):
            assert key in config
        clone = TabFMRowStage.from_config(config)
        assert clone.get_config() == config
        assert (clone.num_cls, clone.output_full, clone.rope_base) == (3, False, 1234.5)

    def test_equal_width_blocks_draw_independent_kernels(self):
        stage = TabFMRowStage(8, 2, 2, 32, 2, True, kernel_initializer=keras.initializers.GlorotUniform())
        stage.build((None, None, None, 8))
        assert not np.array_equal(_numpy(stage.blocks[0].q_proj.kernel), _numpy(stage.blocks[1].q_proj.kernel))

    # --- build --------------------------------------------------------

    @pytest.mark.parametrize("num_blocks", [ROW_BLOCKS, 3])
    def test_explicit_build_creates_every_variable(self, num_blocks):
        stage = TabFMRowStage(8, num_blocks, 2, 32, 2, True)
        assert not stage.weights
        stage.build((None, None, None, 8))
        assert len(stage.weights) == 21 * num_blocks + 2  # 3 blocks: 65
        names = sorted(w.path.split("/", 1)[1] for w in stage.weights)
        expected = ["out_ln/scale", "rope_freqs"]
        for index in range(num_blocks):
            expected += [f"block_{index}/{name}" for name in BLOCK_VARIABLES]
        assert names == sorted(expected)
        # the frequencies are the ONE non-trainable weight (a checkpoint buffer)
        assert [w.path.split("/", 1)[1] for w in stage.non_trainable_weights] == ["rope_freqs"]
        assert len(stage.trainable_weights) == 21 * num_blocks + 1
        assert tuple(stage.rope_freqs.shape) == (2,)

    def test_three_blocks_have_65_variables(self):
        stage = TabFMRowStage(8, 3, 2, 32, 2, True)
        stage.build((None, None, None, 8))
        assert len(stage.weights) == 65

    def test_call_builds_the_same_variables_without_an_explicit_build(self):
        stage = TabFMRowStage(8, 2, 2, 32, 2, False)
        stage(np.zeros((2, 3, 5, 8), np.float32), np.array([3, 1]))
        assert len(stage.weights) == 21 * 2 + 2

    def test_compute_output_shape_follows_output_full(self):
        assert TabFMRowStage(8, 1, 2, 32, 2, True).compute_output_shape((None, 5, 7, 8)) == (None, 5, 7, 8)
        assert TabFMRowStage(8, 1, 2, 32, 2, False).compute_output_shape((None, 5, 7, 8)) == (None, 5, 16)

    # --- the rotary frequency weight ----------------------------------

    @pytest.mark.parametrize("dim, heads, base", [(8, 2, 100000.0), (16, 2, 1000.0), (64, 2, 100000.0)])
    def test_rope_freqs_start_as_the_documented_formula(self, dim, heads, base):
        """``1 / base ** (2 i / head_dim)`` written out here, never zeros (the StatelessScope trap)."""
        stage = TabFMRowStage(dim, 1, heads, 2 * dim, 2, True, rope_base=base)
        stage.build((None, None, None, dim))
        head_dim = dim // heads
        expected = np.array([1.0 / base ** (2 * i / head_dim) for i in range(head_dim // 2)])
        np.testing.assert_allclose(_numpy(stage.rope_freqs), expected, rtol=1e-6, atol=0)
        assert expected[0] == 1.0 and (np.diff(expected) < 0).all()

    def test_rope_freqs_survive_a_symbolic_build(self):
        """Built from a ``keras.Input`` (a symbolic trace) the weight is still the formula."""
        stage = TabFMRowStage(8, 1, 2, 32, 2, True)
        x_in, d_in = keras.Input((3, 5, 8)), keras.Input((), dtype="int32")
        keras.Model([x_in, d_in], stage(x_in, d_in))
        np.testing.assert_allclose(
            _numpy(stage.rope_freqs), [1.0, 100000.0 ** -0.5], rtol=1e-6, atol=0)

    @pytest.mark.parametrize("seed", SEEDS)
    def test_the_default_frequencies_alone_match_the_reference_run_on_the_formula(self, seed):
        """Load every tensor EXCEPT the frequencies; the layer's own initial values must equal the formula."""
        sd32, x, d = _draw_row(seed)
        formula = (1.0 / 100000.0 ** (np.arange(0, DIM // ROW_HEADS, 2) / (DIM // ROW_HEADS))).astype(np.float32)
        assert not np.array_equal(formula, sd32["row_interactor.tf_row.rope.freqs"])
        actual = _numpy(_row_layer(sd32, load_rope=False)(x, d))
        sd_formula = dict(sd32, **{"row_interactor.tf_row.rope.freqs": formula})
        np.testing.assert_allclose(actual, _row_ref(sd_formula, x, d), atol=ROW_ATOL, rtol=0)

    # --- serialization ------------------------------------------------

    @pytest.mark.parametrize("output_full", [True, False])
    def test_keras_round_trip_restores_every_weight_value_including_the_frequencies(self, tmp_path, output_full):
        stage = TabFMRowStage(8, 2, 2, 32, 2, output_full)
        inputs = [keras.Input((4, 6, 8)), keras.Input((), dtype="int32")]
        rng = np.random.default_rng(0)
        data = [rng.standard_normal((3, 4, 6, 8)).astype(np.float32), np.array([4, 2, 0], np.int32)]
        before, after, loaded = _roundtrip(stage, inputs, data, tmp_path, f"row_{output_full}.keras")
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=0)
        restored = [x for x in loaded.layers if isinstance(x, TabFMRowStage)][0]
        assert len(restored.weights) == 21 * 2 + 2
        assert restored.output_full is output_full
        # the loaded values, not the initializer's formula, are what the layer holds
        assert not np.allclose(_numpy(stage.rope_freqs), [1.0, 100000.0 ** -0.5])
        np.testing.assert_array_equal(_numpy(stage.rope_freqs), _numpy(restored.rope_freqs))
        for original, again in zip(stage.weights, restored.weights):
            np.testing.assert_array_equal(_numpy(original), _numpy(again))

    # --- parity -------------------------------------------------------

    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("output_full, prefix", [(True, "row_interactor"), (False, "row_interactor_2")])
    def test_matches_the_float64_reference_through_the_weight_map(self, output_full, prefix, seed):
        sd32, x, d = _draw_row(seed)
        actual = _numpy(_row_layer(sd32, output_full, prefix)(x, d))
        expected = _row_ref(sd32, x, d, output_full, prefix)
        shape = (*ROW_SHAPE[:2], ROW_SHAPE[2], DIM) if output_full else (*ROW_SHAPE[:2], NUM_CLS * DIM)
        assert actual.shape == expected.shape == shape
        np.testing.assert_allclose(actual, expected, atol=ROW_ATOL, rtol=0)

    def test_an_int64_d_gives_the_same_output(self):
        sd32, x, d = _draw_row(0)
        stage = _row_layer(sd32)
        np.testing.assert_allclose(
            _numpy(stage(x, d.astype(np.int64))), _numpy(stage(x, d.astype(np.int32))), atol=0, rtol=0)

    def test_the_pinned_g_still_bounds_the_float32_noise_floor(self):
        """Re-measure the reference's float32-vs-float64 gap over 12 seeds, both outputs (CPU); see D-016."""
        worst = 0.0
        for seed in NOISE_SEEDS:
            sd32, x, d = _draw_row(seed)
            for output_full in (True, False):
                o32 = _row_ref(sd32, x, d, output_full, dtype=np.float32)
                o64 = _row_ref(sd32, x, d, output_full, dtype=np.float64)
                assert o32.dtype == np.float32
                worst = max(worst, float(np.max(np.abs(o32.astype(np.float64) - o64))))
        assert worst <= 2 * G_ROW, worst
        assert worst >= G_ROW / 4, worst

    # --- column mask --------------------------------------------------

    @pytest.mark.parametrize("output_full", [True, False])
    def test_a_padded_column_does_not_change_any_kept_column(self, output_full):
        """Columns >= d + num_cls are padding: changing one leaves every kept column bit-identical."""
        sd32, x, d = _draw_row(0)
        stage = _row_layer(sd32, output_full)
        base = _numpy(stage(x, d))
        tested = 0
        for b in range(ROW_SHAPE[0]):
            first_padded = int(d[b]) + NUM_CLS
            if first_padded >= ROW_SHAPE[2]:
                continue  # element 0 has no padded column
            tested += 1
            perturbed = x.copy()
            perturbed[b, :, first_padded:] = np.random.default_rng(b).standard_normal(
                (ROW_SHAPE[1], ROW_SHAPE[2] - first_padded, DIM)).astype(np.float32) * 50.0
            out = _numpy(stage(perturbed, d))
            if output_full:
                np.testing.assert_allclose(out[b][:, :first_padded], base[b][:, :first_padded], atol=0, rtol=0)
                assert np.max(np.abs(out[b][:, first_padded:] - base[b][:, first_padded:])) > 100 * ROW_ATOL
            else:
                np.testing.assert_allclose(out, base, atol=0, rtol=0)
            others = [i for i in range(ROW_SHAPE[0]) if i != b]
            np.testing.assert_allclose(out[others], base[others], atol=0, rtol=0)
        assert tested == 3

    @pytest.mark.parametrize("output_full", [True, False])
    def test_a_kept_column_changes_the_other_kept_columns(self, output_full):
        """Liveness arm: a kept feature column IS read by the CLS columns (and by the other features)."""
        sd32, x, d = _draw_row(0)
        stage = _row_layer(sd32, output_full)
        base = _numpy(stage(x, d))
        perturbed = x.copy()
        perturbed[0, :, NUM_CLS + 1] += 1.0  # element 0 has d = 6, so feature column 1 is kept
        out = _numpy(stage(perturbed, d))
        cls_moved = out[0, :, :NUM_CLS] if output_full else out[0].reshape(ROW_SHAPE[1], NUM_CLS, DIM)
        cls_base = base[0, :, :NUM_CLS] if output_full else base[0].reshape(ROW_SHAPE[1], NUM_CLS, DIM)
        assert np.max(np.abs(cls_moved - cls_base)) > 100 * ROW_ATOL

    def test_the_feature_column_at_the_edge_of_d_is_read(self):
        """The bound is ``d + num_cls``, not ``d``: feature column ``d - 1`` is the last one kept."""
        sd32, x, d = _draw_row(0)
        stage = _row_layer(sd32, False)
        base = _numpy(stage(x, d))
        edge = NUM_CLS + int(d[1]) - 1  # last kept column of element 1 (d = 5)
        perturbed = x.copy()
        perturbed[1, :, edge] += 1.0
        assert np.max(np.abs(_numpy(stage(perturbed, d))[1] - base[1])) > 100 * ROW_ATOL
        perturbed = x.copy()
        perturbed[1, :, edge + 1] += 1.0  # the first padded column
        np.testing.assert_allclose(_numpy(stage(perturbed, d))[1], base[1], atol=0, rtol=0)

    def test_rows_and_batch_elements_are_independent_sequences(self):
        sd32, x, d = _draw_row(1)
        stage = _row_layer(sd32, True)
        base = _numpy(stage(x, d))
        perturbed = x.copy()
        perturbed[1, 2] = np.random.default_rng(4).standard_normal((ROW_SHAPE[2], DIM)).astype(np.float32)
        out = _numpy(stage(perturbed, d))
        untouched = np.ones(out.shape[:2], bool)
        untouched[1, 2] = False
        np.testing.assert_allclose(out[untouched], base[untouched], atol=0, rtol=0)
        assert np.max(np.abs(out[1, 2] - base[1, 2])) > 100 * ROW_ATOL

    def test_a_batch_element_with_no_active_features_keeps_only_the_cls_columns(self):
        """``d = 0`` (element 3 of the grid): only the CLS columns are keys, the output is finite."""
        sd32, x, d = _draw_row(0)
        assert d[3] == 0
        out = _numpy(_row_layer(sd32, True)(x, d))
        assert np.isfinite(out).all()

    # --- the CLS-only output ------------------------------------------

    def test_the_cls_output_is_the_cls_slice_of_the_full_output_in_cls_major_order(self):
        sd32, x, d = _draw_row(0)
        full = _numpy(_row_layer(sd32, True)(x, d))
        cls_only = _numpy(_row_layer(sd32, False)(x, d))
        assert full.shape == (*ROW_SHAPE[:2], ROW_SHAPE[2], DIM)
        assert cls_only.shape == (*ROW_SHAPE[:2], NUM_CLS * DIM)
        np.testing.assert_allclose(cls_only, full[:, :, :NUM_CLS, :].reshape(*ROW_SHAPE[:2], -1), atol=0, rtol=0)
        # the order, by hand: flat index = cls * E + e
        for b, t, k, e in ((0, 0, 0, 0), (0, 1, 1, 3), (1, 4, 1, DIM - 1), (2, 2, 0, 5)):
            assert cls_only[b, t, k * DIM + e] == full[b, t, k, e]

    # --- XLA ----------------------------------------------------------

    @pytest.mark.parametrize("output_full", [True, False])
    def test_jit_compile_matches_eager_at_two_sizes(self, output_full):
        sd32, _, _ = _draw_row(0)
        stage = _row_layer(sd32, output_full)

        @tf.function(jit_compile=True, input_signature=[
            tf.TensorSpec([None, None, None, DIM], tf.float32),
            tf.TensorSpec([None], tf.int32),
        ])
        def compiled(x, d):
            return stage(x, d)

        rng = np.random.default_rng(1)
        for batch, rows, cols in ((3, 4, 7), (2, 6, 5)):
            x = rng.standard_normal((batch, rows, cols, DIM)).astype(np.float32)
            d = np.minimum(np.array([cols - NUM_CLS, 1, 0], np.int32)[:batch], cols - NUM_CLS)
            eager = _numpy(stage(x, d))
            np.testing.assert_allclose(_numpy(compiled(x, d)), eager, atol=ROW_ATOL, rtol=0)

    # --- weight map ---------------------------------------------------

    @pytest.mark.parametrize("prefix", ["row_interactor", "row_interactor_2"])
    def test_the_weight_map_equals_the_reference_names_and_shapes(self, prefix):
        stage = TabFMRowStage(DIM, ROW_BLOCKS, ROW_HEADS, FF, NUM_CLS, True)
        stage.build((None, None, None, DIM))
        entries = row_stage_map(stage, prefix)
        shapes = {name: shape for name, shape in ref.param_shapes(TINY).items()
                  if name.startswith(prefix + ".")}
        _assert_map_equals_reference(entries, shapes, stage, expected_count=21 * ROW_BLOCKS + 2)
        by_name = {name: variable for name, variable, _ in entries}
        assert by_name[f"{prefix}.tf_row.rope.freqs"] is stage.rope_freqs
        assert by_name[f"{prefix}.out_ln.weight"] is stage.out_ln.scale

    def test_the_weight_map_at_full_width_equals_the_reference_names_and_shapes(self):
        """Real ``v1_0_0`` widths (256 wide, 8 heads, 8 CLS columns, 3 blocks): 3.2 M parameters, build only."""
        config = ref.v1_0_0_config("classification")
        stage = TabFMRowStage(256, 3, 8, 1024, 8, True)
        stage.build((None, None, None, 256))
        entries = row_stage_map(stage, "row_interactor_2")
        shapes = {name: shape for name, shape in ref.param_shapes(config).items()
                  if name.startswith("row_interactor_2.")}
        _assert_map_equals_reference(entries, shapes, stage, expected_count=65)
        assert tuple(stage.rope_freqs.shape) == shapes["row_interactor_2.tf_row.rope.freqs"] == (16,)

    def test_the_weight_map_needs_a_built_stage(self):
        with pytest.raises(ValueError, match="needs a built stage"):
            row_stage_map(TabFMRowStage(8, 1, 2, 32, 2, True), "row_interactor")
