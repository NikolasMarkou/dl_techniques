"""Self-test of the TabFM float64 NumPy reference (the parity oracle).

``tabfm_numpy_reference.py`` is the instrument every later TabFM parity test
trusts, so it is tested on its own against numbers that are written out here by
hand and never produced by the reference itself:

* the checkpoint inventory (913 / 1,639,444,522 and 918 / 1,647,783,213 tensors /
  elements, 224 of them buffer elements);
* RMSNorm, tanh GELU and SwiGLU at hand points (a weight multiply, a gate/up
  swap and an erf-GELU each move the result by far more than the tolerance);
* the RoPE delta impulse (interleaved pairing, positions from 0, direction);
* the feature-grouping index table for ``H=5, d=3`` and the cell embedder at
  hand points (sin before cos, offsets 0/1/3, bias counted once per slot,
  categorical selection per slot, label embedding on train rows, padded zeroing);
* behavioural invariants of the whole forward pass at bit level: a perturbed test
  row changes no other row, padded columns change nothing.

Every test here is pure NumPy and CPU-only (no Keras import).
"""

import math

import numpy as np
import pytest

from tests.test_layers.test_tabular import tabfm_numpy_reference as ref

TASKS = ("classification", "regression")
HAND_ATOL = 1e-9

# Official checkpoint headers (printed by scratch_step1/derive_keys.py in the plan
# directory): tensors, elements. 224 buffer elements = 2 * 3 * 32 + 2 * 16.
V1_0_0_TOTALS = {
    "classification": (913, 1_639_444_522),
    "regression": (918, 1_647_783_213),
}
V1_0_0_BUFFER_ELEMENTS = 224


# ---------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------


@pytest.mark.parametrize("task", TASKS)
def test_v1_0_0_param_shapes_reproduce_the_official_checkpoint_totals(task):
    shapes = ref.param_shapes(ref.v1_0_0_config(task))
    tensors, elements, buffer_elements = ref.count_params(shapes)
    assert (tensors, elements) == V1_0_0_TOTALS[task]
    assert buffer_elements == V1_0_0_BUFFER_ELEMENTS
    buffers = sorted(key for key in shapes if ref.is_buffer(key))
    assert buffers == [
        "cell_embedder.fourier_frequencies",
        "cell_embedder.fourier_frequencies_cat",
        "row_interactor.tf_row.rope.freqs",
        "row_interactor_2.tf_row.rope.freqs",
    ]
    assert shapes["cell_embedder.fourier_frequencies"] == (3, 32)
    assert shapes["row_interactor.tf_row.rope.freqs"] == (16,)


def test_block_arithmetic_of_the_findings_holds():
    column = ref.mab_param_shapes("b", 256, 4, 1024)
    row = ref.mab_param_shapes("b", 256, 8, 1024)
    icl_block = ref.mab_param_shapes("b", 2048, 8, 8192)
    assert len(column) == len(row) == len(icl_block) == 21
    assert ref.count_params(column)[1] == 1_053_120
    assert ref.count_params(row)[1] == 1_053_024
    assert ref.count_params(icl_block)[1] == 67_144_448
    one = ref.param_shapes(dict(ref.v1_0_0_config(), icl_num_blocks=1))
    two = ref.param_shapes(dict(ref.v1_0_0_config(), icl_num_blocks=2))
    assert ref.count_params(two)[1] - ref.count_params(one)[1] == 67_144_448


@pytest.mark.parametrize("task", TASKS)
def test_random_state_dict_has_exactly_the_param_shapes_keys_and_shapes(task):
    config = ref.tiny_config(task)
    shapes = ref.param_shapes(config)
    state = ref.random_state_dict(config, np.random.default_rng(0))
    assert list(state) == list(shapes)
    assert {key: value.shape for key, value in state.items()} == shapes
    assert all(value.dtype == np.float64 for value in state.values())


@pytest.mark.parametrize("task", TASKS)
def test_random_state_dict_is_non_degenerate(task):
    config = ref.tiny_config(task)
    state = ref.random_state_dict(config, np.random.default_rng(1))
    for key, value in state.items():
        if key.endswith(".bias") or key.endswith("per_dim_scale"):
            assert np.all(value != 0.0), key
        if key.endswith("ln.weight") or key.endswith("ln_w.weight"):
            assert not np.allclose(value, 1.0, atol=1e-3), key
    half = ref.param_shapes(config)["row_interactor.tf_row.rope.freqs"][0]
    formula = 1.0 / (ref.ROW_ROPE_BASE ** (np.arange(half) * 2.0 / (2 * half)))
    for stage in ("row_interactor", "row_interactor_2"):
        freqs = state[f"{stage}.tf_row.rope.freqs"]
        assert np.all(np.diff(freqs) < 0), "frequencies must stay decreasing"
        assert np.max(np.abs(freqs / formula - 1.0)) > 1e-3, "must differ from the formula"
    assert np.std(state["cell_embedder.fourier_frequencies"]) > 0.3


@pytest.mark.parametrize("task", TASKS)
def test_make_inputs_covers_every_masking_path(task):
    config = ref.tiny_config(task)
    inputs = ref.make_inputs(config, np.random.default_rng(2))
    batch, rows, width = inputs["x"].shape
    assert batch >= 2
    assert len(set(inputs["train_size"].tolist())) == batch
    assert len(set(inputs["d"].tolist())) == batch
    assert inputs["d"].min() < width and inputs["d"].max() <= width
    assert np.isnan(inputs["x"]).any()
    active = np.arange(width)[None, :] < inputs["d"][:, None]
    assert (inputs["cat_mask"] & active).any() and (~inputs["cat_mask"] & active).any()
    is_train = np.arange(rows)[None, :] < inputs["train_size"][:, None]
    assert np.all(inputs["y"][~is_train] == ref.MASKED_LABEL)
    assert np.all(inputs["y"][is_train] != ref.MASKED_LABEL)
    if task == "classification":
        ids = inputs["y"][is_train]
        assert np.all(ids == np.floor(ids)) and ids.min() >= 0 and ids.max() < config["max_classes"]
    else:
        assert np.all(np.isfinite(inputs["y"][is_train]))
    assert inputs["train_size"].min() >= 1 and inputs["train_size"].max() < rows


# ---------------------------------------------------------------------
# Primitives at hand points
# ---------------------------------------------------------------------


def test_rms_norm_at_hand_points():
    # mean(x^2) = (9 + 16) / 2 = 12.5, so y = x / sqrt(12.5) up to eps = 1e-6.
    out = ref.rms_norm(np.array([[3.0, 4.0]]), np.ones(2))
    np.testing.assert_allclose(out, [[3.0 / math.sqrt(12.5), 4.0 / math.sqrt(12.5)]], rtol=0, atol=1e-7)
    # The weight multiplies directly (not 1 + w): ones in, weights out.
    out = ref.rms_norm(np.ones((1, 4)), np.array([2.0, 3.0, 4.0, 5.0]))
    np.testing.assert_allclose(out, [[2.0, 3.0, 4.0, 5.0]], rtol=0, atol=1e-5)
    # eps matters at small scale: x = 1e-3 -> mean square 1e-6 -> divide by sqrt(2e-6).
    out = ref.rms_norm(np.full((1, 2), 1e-3), np.ones(2))
    np.testing.assert_allclose(out, [[1e-3 / math.sqrt(2e-6)] * 2], rtol=0, atol=1e-9)
    assert np.all(ref.rms_norm(np.zeros((1, 3)), np.ones(3)) == 0.0)


def test_gelu_tanh_at_hand_points():
    # Digits from math.tanh in a plain-python session; the erf GELU would give
    # 0.8413447 at x = 1, 1.5e-4 away, so the tanh form is what is pinned.
    x = np.array([0.0, 1.0, -1.0, 2.0, 0.5])
    expected = [0.0, 0.8411919906082768, -0.15880800939172324, 1.954597694087775, 0.34571400982514394]
    np.testing.assert_allclose(ref.gelu_tanh(x), expected, rtol=0, atol=HAND_ATOL)
    assert abs(float(ref.gelu_tanh(np.array([1.0]))[0]) - 0.8413447460685429) > 1e-4
    np.testing.assert_allclose(ref.gelu_tanh(np.array([10.0, -10.0])), [10.0, 0.0], rtol=0, atol=1e-9)


def test_silu_and_softplus_at_hand_points():
    np.testing.assert_allclose(
        ref.silu(np.array([0.0, 1.0, 2.0])),
        [0.0, 0.7310585786300049, 1.7615941559557646], rtol=0, atol=HAND_ATOL)
    np.testing.assert_allclose(
        ref.softplus(np.array([0.0, 25.0, -1.0])),
        [math.log(2.0), 25.0, math.log1p(math.exp(-1.0))], rtol=0, atol=HAND_ATOL)


def test_swiglu_operand_order_and_biases():
    one = np.ones((1, 1))
    zero = np.zeros(1)
    # gate w=1 (activated), up w=2, down w=1: silu(1) * 2; swapped it would be silu(2) * 1.
    out = ref.swiglu(one, one, zero, 2.0 * one, zero, one, zero)
    np.testing.assert_allclose(out, [[1.4621171572600098]], rtol=0, atol=HAND_ATOL)
    # biases on all three Linears: down(silu(1*1+1) * (2*1-1)) = 3 * silu(2) + 0.25.
    out = ref.swiglu(one, one, np.array([1.0]), 2.0 * one, np.array([-1.0]), 3.0 * one, np.array([0.25]))
    np.testing.assert_allclose(out, [[3.0 * 1.7615941559557646 + 0.25]], rtol=0, atol=HAND_ATOL)


def test_masked_softmax_zeroes_masked_keys_and_handles_a_fully_masked_row():
    logits = np.array([[0.0, math.log(2.0), 5.0]])
    out = ref.masked_softmax(logits, np.array([[True, True, False]]))
    np.testing.assert_allclose(out, [[1.0 / 3.0, 2.0 / 3.0, 0.0]], rtol=0, atol=HAND_ATOL)
    assert np.all(np.isnan(ref.masked_softmax(logits, np.zeros((1, 3), dtype=bool))))


# ---------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------


def test_rope_delta_impulse_lands_in_the_interleaved_slots():
    freqs = np.array([0.7, 0.3, 0.1, 0.05])  # hd = 8, four pairs
    length, head_dim = 4, 8

    def rotate(position, channel):
        x = np.zeros((1, length, 1, head_dim))
        x[0, position, 0, channel] = 1.0
        return ref.rope_rotate(x, freqs)

    # Even channel 2 (pair 1) at position 3: (cos, sin)(3 * 0.3) in channels 2 and 3 only.
    out = rotate(3, 2)
    expected = np.zeros_like(out)
    expected[0, 3, 0, 2], expected[0, 3, 0, 3] = math.cos(3 * 0.3), math.sin(3 * 0.3)
    np.testing.assert_allclose(out, expected, rtol=0, atol=HAND_ATOL)
    # Odd channel 5 (pair 2) at position 2: (-sin, cos)(2 * 0.1) in channels 4 and 5.
    out = rotate(2, 5)
    expected = np.zeros_like(out)
    expected[0, 2, 0, 4], expected[0, 2, 0, 5] = -math.sin(2 * 0.1), math.cos(2 * 0.1)
    np.testing.assert_allclose(out, expected, rtol=0, atol=HAND_ATOL)
    # Position 0 is the identity, whatever the frequency.
    np.testing.assert_allclose(rotate(0, 0)[0, 0, 0], np.eye(head_dim)[0], rtol=0, atol=HAND_ATOL)
    # The angle of channel pair i uses freqs[i] and the channel 0 impulse at position 1.
    out = rotate(1, 0)
    np.testing.assert_allclose(out[0, 1, 0, :2], [math.cos(0.7), math.sin(0.7)], rtol=0, atol=HAND_ATOL)
    assert np.all(out[0, 1, 0, 2:] == 0.0)


def test_rope_is_a_rotation_in_the_dtype_of_its_input():
    x = np.random.default_rng(0).standard_normal((2, 5, 3, 8)).astype(np.float32)
    out = ref.rope_rotate(x, np.array([0.7, 0.3, 0.1, 0.05]))
    assert out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-6)


def test_rope_is_applied_before_qk_norm_and_only_q_is_scaled():
    # hd = 2, one head, L = 2, an impulse [1, 0] at position 1, frequency 0.5. RoPE first gives
    # [cos .5, sin .5] (mean square 1/2), the norm then divides by sqrt(1/2 + eps) and applies its
    # learned weight per channel; norm-then-RoPE would give a different pair (impulse mean square
    # 1/2 too, but the non-uniform weight would be rotated afterwards).
    x = np.zeros((1, 2, 1, 2))
    x[0, 1, 0, 0] = 1.0
    query_ln, key_ln = np.array([1.0, 4.0]), np.array([2.0, 3.0])
    per_dim = np.array([0.3, -0.2])
    q, k = ref.prepare_query_key(x, x, np.array([0.5]), query_ln, key_ln, per_dim)
    inv_rms = 1.0 / math.sqrt(0.5 + ref.RMS_EPS)
    rotated = np.array([math.cos(0.5), math.sin(0.5)]) * inv_rms
    scale = 1.442695041 / math.sqrt(2.0) * np.array([math.log1p(math.exp(0.3)), math.log1p(math.exp(-0.2))])
    np.testing.assert_allclose(q[0, 1, 0], rotated * query_ln * scale, rtol=0, atol=HAND_ATOL)
    np.testing.assert_allclose(k[0, 1, 0], rotated * key_ln, rtol=0, atol=HAND_ATOL)  # k is not scaled
    assert np.all(q[0, 0] == 0.0) and np.all(k[0, 0] == 0.0)
    # Without frequencies nothing rotates: the impulse keeps its channel.
    q, _ = ref.prepare_query_key(x, x, None, query_ln, key_ln, per_dim)
    assert q[0, 1, 0, 1] == 0.0 and q[0, 1, 0, 0] > 0.0


def _block_state(task="classification"):
    config = ref.tiny_config(task)
    return ref.random_state_dict(config, np.random.default_rng(11)), "col_embedder.tf_col.blocks.0.mab1"


def test_mab_residual_base_is_the_raw_query_not_the_key_value_input():
    state, prefix = _block_state()
    rng = np.random.default_rng(12)
    q, kv = rng.standard_normal((2, 3, 8)), rng.standard_normal((2, 5, 8))
    # With the attention output projection and the feed-forward output projection zeroed,
    # every branch adds an RMSNorm of zero (exactly zero): the block returns its query.
    for name in ("attn.out_proj", "linear2"):
        state[f"{prefix}.{name}.weight"] = np.zeros_like(state[f"{prefix}.{name}.weight"])
        state[f"{prefix}.{name}.bias"] = np.zeros_like(state[f"{prefix}.{name}.bias"])
    out = ref.mab(state, prefix, q, kv, kv, nhead=2)
    assert out.shape == q.shape
    np.testing.assert_array_equal(out, q)


def test_mab_applies_the_one_pre_attn_ln_to_keys_and_values_too():
    state, prefix = _block_state()
    rng = np.random.default_rng(13)
    q, k, v = rng.standard_normal((3, 2, 4, 8))
    base = ref.mab(state, prefix, q, k, v, nhead=2)
    # pre_attn_ln makes the key and value branches blind to their own scale (up to eps) ...
    np.testing.assert_allclose(ref.mab(state, prefix, q, 7.0 * k, 7.0 * v, nhead=2), base, rtol=0, atol=1e-5)
    # ... while the query is also the residual base, so scaling it changes the output a lot.
    assert np.max(np.abs(ref.mab(state, prefix, 7.0 * q, k, v, nhead=2) - base)) > 1.0


# ---------------------------------------------------------------------
# Grouping and the cell embedder
# ---------------------------------------------------------------------


def test_grouping_index_table_h5_d3_is_written_out_by_hand():
    # (h + offset) % 3 with offsets 2**i - 1 = 0, 1, 3 for h = 0..4.
    expected = np.array([[
        [0, 1, 2, 0, 1],  # slot 0, offset 0
        [1, 2, 0, 1, 2],  # slot 1, offset 1
        [0, 1, 2, 0, 1],  # slot 2, offset 3 (3 % 3 = 0, so it equals slot 0)
    ]])
    got = ref.grouping_indices(5, np.array([3]), 3)
    assert got.shape == (1, 3, 5)
    np.testing.assert_array_equal(got, expected)


def test_grouping_wraps_over_d_clamped_to_one_not_over_the_padded_width():
    np.testing.assert_array_equal(
        ref.grouping_indices(5, np.array([5]), 3),
        [[[0, 1, 2, 3, 4], [1, 2, 3, 4, 0], [3, 4, 0, 1, 2]]])
    np.testing.assert_array_equal(ref.grouping_indices(4, np.array([0]), 3), np.zeros((1, 3, 4), dtype=int))
    both = ref.grouping_indices(5, np.array([3, 2]), 3)
    np.testing.assert_array_equal(both[1], [[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [1, 0, 1, 0, 1]])


def test_group_features_gathers_x_at_the_table_indices():
    x = np.array([[[10.0, 11.0, 12.0, 99.0, 98.0]]])  # [1, 1, 5]; columns 3, 4 are padding
    grouped = ref.group_features(x, np.array([3]), 3)
    assert grouped.shape == (1, 1, 5, 3)
    np.testing.assert_array_equal(grouped[0, 0, :, 0], [10, 11, 12, 10, 11])
    np.testing.assert_array_equal(grouped[0, 0, :, 1], [11, 12, 10, 11, 12])
    np.testing.assert_array_equal(grouped[0, 0, :, 2], [10, 11, 12, 10, 11])


def _cell_state(embed, freqs, classes=3):
    """A hand-made cell embedder state dict: zero Linear weights, zero y table."""
    return {
        "cell.fourier_frequencies": np.zeros((3, freqs)),
        "cell.fourier_frequencies_cat": np.zeros((3, freqs)),
        "cell.in_linear.weight": np.zeros((embed, 2 * freqs)),
        "cell.in_linear.bias": np.zeros(embed),
        "cell.in_linear_cat.weight": np.zeros((embed, 2 * freqs)),
        "cell.in_linear_cat.bias": np.zeros(embed),
        "cell.y_embedder_lookup.weight": np.zeros((classes, embed)),
    }


def _embed(state, x, y, train_size, cat_mask, d):
    return ref.cell_embedder(
        state, "cell", np.asarray(x, dtype=float), np.asarray(y, dtype=float),
        np.asarray(train_size), None if cat_mask is None else np.asarray(cat_mask),
        np.asarray(d), feature_group_size=3, is_classifier=True)


def test_cell_embedder_fourier_order_is_sin_then_cos_over_the_grouped_features():
    state = _cell_state(embed=2, freqs=2)
    bank = np.array([[0.5, 1.5], [2.0, 0.25], [1.0, 3.0]])
    state["cell.fourier_frequencies"] = bank
    # Output 0 reads the first sin feature (index 0), output 1 the first cos (index F = 2).
    state["cell.in_linear.weight"][0, 0] = 1.0
    state["cell.in_linear.weight"][1, 2] = 1.0
    x = [[[0.3, -0.7, 1.1]]]  # H = d = 3, one row, a test row (train_size 0)
    out = _embed(state, x, [[-100]], [0], None, [3])
    values = [0.3, -0.7, 1.1]
    slot_columns = [[0, 1, 2], [1, 2, 0], [0, 1, 2]]  # offsets 0, 1, 3 at (h + off) % 3
    for column in range(3):
        angles = [values[slot_columns[i][column]] * bank[i, 0] for i in range(3)]
        np.testing.assert_allclose(out[0, 0, column, 0], sum(math.sin(a) for a in angles), rtol=0, atol=HAND_ATOL)
        np.testing.assert_allclose(out[0, 0, column, 1], sum(math.cos(a) for a in angles), rtol=0, atol=HAND_ATOL)


def test_cell_embedder_bias_is_per_slot_and_categorical_selection_is_per_slot():
    state = _cell_state(embed=2, freqs=1)
    state["cell.in_linear.bias"] = np.array([1.0, 10.0])
    state["cell.in_linear_cat.bias"] = np.array([100.0, 1000.0])
    # H = 5, d = 3; the first d columns are categorical, numeric, categorical.
    cat_mask = [[True, False, True, False, False]]
    out = _embed(state, np.ones((1, 1, 5)), [[-100]], [0], cat_mask, [3])
    # Slot columns from the hand table: slot0 [0,1,2], slot1 [1,2,0], slot2 [0,1,2].
    # column 0: slots read features (0, 1, 0) = (cat, num, cat) -> 2 cat + 1 num.
    # column 1: (1, 2, 1) = (num, cat, num) -> 1 cat + 2 num.  column 2: (2, 0, 2) -> 3 cat.
    expected = [[201.0, 2010.0], [102.0, 1020.0], [300.0, 3000.0], [0.0, 0.0], [0.0, 0.0]]
    np.testing.assert_allclose(out[0, 0], expected, rtol=0, atol=HAND_ATOL)
    # Without a cat_mask only the numeric branch exists: three slots of the numeric bias.
    out = _embed(state, np.ones((1, 1, 5)), [[-100]], [0], None, [3])
    np.testing.assert_allclose(out[0, 0, :3], [[3.0, 30.0]] * 3, rtol=0, atol=HAND_ATOL)


def test_cell_embedder_adds_the_label_to_train_rows_only_and_zeroes_padded_columns():
    state = _cell_state(embed=2, freqs=1)
    state["cell.y_embedder_lookup.weight"] = np.array([[0.5, -0.5], [0.25, 0.75], [2.0, 3.0]])
    x = np.zeros((1, 3, 4))
    # Row 0: train, class 1.  Row 1: train, label -100 -> clamped to class 0.  Row 2: test.
    out = _embed(state, x, [[1, -100, 2]], [2], None, [2])
    np.testing.assert_allclose(out[0, 0, :2], [[0.25, 0.75]] * 2, rtol=0, atol=HAND_ATOL)
    np.testing.assert_allclose(out[0, 1, :2], [[0.5, -0.5]] * 2, rtol=0, atol=HAND_ATOL)
    assert np.all(out[0, 2] == 0.0)  # a test row gets no label, whatever its y is
    assert np.all(out[0, :, 2:] == 0.0)  # columns >= d are zero, including their label embedding
    # Classes above the table clamp to the last row (index 2).
    out = _embed(state, x, [[7, 7, 7]], [3], None, [1])
    np.testing.assert_allclose(out[0, 0, 0], [2.0, 3.0], rtol=0, atol=HAND_ATOL)


def test_regression_label_embedding_is_an_mlp_with_tanh_gelu():
    state = {
        "cell.fourier_frequencies": np.zeros((3, 1)), "cell.fourier_frequencies_cat": np.zeros((3, 1)),
        "cell.in_linear.weight": np.zeros((1, 2)), "cell.in_linear.bias": np.zeros(1),
        "cell.in_linear_cat.weight": np.zeros((1, 2)), "cell.in_linear_cat.bias": np.zeros(1),
        "cell.y_embedder_lookup.layers.0.weight": np.array([[2.0]]),
        "cell.y_embedder_lookup.layers.0.bias": np.array([-1.0]),
        "cell.y_embedder_lookup.layers.1.weight": np.array([[3.0]]),
        "cell.y_embedder_lookup.layers.1.bias": np.array([0.5]),
    }
    out = ref.cell_embedder(
        state, "cell", np.zeros((1, 1, 1)), np.array([[1.0]]), np.array([1]), None, np.array([1]),
        feature_group_size=3, is_classifier=False)
    # 3 * gelu_tanh(2 * 1 - 1) + 0.5 with gelu_tanh(1) = 0.8411919906082768.
    np.testing.assert_allclose(out[0, 0, 0, 0], 3.0 * 0.8411919906082768 + 0.5, rtol=0, atol=HAND_ATOL)


# ---------------------------------------------------------------------
# The whole forward pass
# ---------------------------------------------------------------------


def _setup(task, seed, **input_kwargs):
    config = ref.tiny_config(task)
    rng = np.random.default_rng(seed)
    state = ref.random_state_dict(config, rng)
    return config, state, ref.make_inputs(config, rng, **input_kwargs)


@pytest.mark.parametrize("task", TASKS)
def test_forward_shapes_and_finiteness(task):
    config, state, inputs = _setup(task, 3)
    batch, rows = inputs["y"].shape
    out = ref.forward(state, config, inputs)
    assert out.shape == (batch, rows, 10 if task == "classification" else 1)
    assert out.dtype == np.float64 and np.all(np.isfinite(out))
    rep = ref.forward(state, config, inputs, include_top=False)
    assert rep.shape == (batch, rows, config["embed_dim"] * config["row_num_cls"])


@pytest.mark.parametrize("task", TASKS)
def test_dtype_argument_genuinely_runs_float32(task):
    config, state, inputs = _setup(task, 4)
    state32 = {key: value.astype(np.float32) for key, value in state.items()}
    out32 = ref.forward(state32, config, inputs, np.float32)
    out64 = ref.forward(state32, config, inputs, np.float64)
    assert out32.dtype == np.float32 and out64.dtype == np.float64
    gap = float(np.max(np.abs(out32.astype(np.float64) - out64)))
    assert 0.0 < gap < 1e-3  # float32 rounding is visible and small


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("seed", [5, 6])
def test_perturbing_one_test_row_leaves_every_other_row_bit_identical(task, seed):
    config, state, inputs = _setup(task, seed)
    base = ref.forward(state, config, inputs)
    rng = np.random.default_rng(seed + 100)
    for b in range(inputs["x"].shape[0]):
        t = int(inputs["train_size"][b])  # the first test row of element b
        perturbed = {key: value.copy() for key, value in inputs.items()}
        perturbed["x"][b, t, :] = 50.0 * rng.standard_normal(perturbed["x"].shape[-1])
        perturbed["y"][b, t] = 3.0  # a real-looking label on a test row is ignored too
        out = ref.forward(state, config, perturbed)
        others = np.ones(base.shape[:2], dtype=bool)
        others[b, t] = False
        assert np.array_equal(out[others], base[others]), f"element {b}, row {t} leaked"
        assert not np.array_equal(out[b, t], base[b, t]), "the perturbed row must itself change"


@pytest.mark.parametrize("task", TASKS)
def test_changing_a_train_label_or_the_categorical_mask_changes_the_output(task):
    config, state, inputs = _setup(task, 7)
    base = ref.forward(state, config, inputs)
    relabelled = {key: value.copy() for key, value in inputs.items()}
    relabelled["y"][0, 0] = 4.0 if task == "classification" else relabelled["y"][0, 0] + 1.0
    assert np.max(np.abs(ref.forward(state, config, relabelled)[0] - base[0])) > 1e-3
    flipped = {key: value.copy() for key, value in inputs.items()}
    flipped["cat_mask"][0, 0] = ~flipped["cat_mask"][0, 0]
    assert np.max(np.abs(ref.forward(state, config, flipped)[0] - base[0])) > 1e-3


@pytest.mark.parametrize("task", TASKS)
def test_padded_columns_never_change_an_output(task):
    config, state, inputs = _setup(task, 8)
    base = ref.forward(state, config, inputs)
    rng = np.random.default_rng(80)
    changed = {key: value.copy() for key, value in inputs.items()}
    width = inputs["x"].shape[-1]
    for b in range(inputs["x"].shape[0]):
        pad = width - int(inputs["d"][b])
        changed["x"][b, :, int(inputs["d"][b]):] = 100.0 * rng.standard_normal((inputs["x"].shape[1], pad))
        changed["cat_mask"][b, int(inputs["d"][b]):] = rng.uniform(size=pad) < 0.5
    assert np.any(changed["x"] != inputs["x"], where=~np.isnan(inputs["x"]))
    assert np.array_equal(ref.forward(state, config, changed), base)


@pytest.mark.parametrize("task", TASKS)
def test_a_batch_element_with_d_zero_is_finite_and_ignores_all_its_features(task):
    config = ref.tiny_config(task)
    rng = np.random.default_rng(9)
    state = ref.random_state_dict(config, rng)
    inputs = ref.make_inputs(config, rng, d=np.array([0, 4, 7]))
    base = ref.forward(state, config, inputs)
    assert np.all(np.isfinite(base))
    changed = {key: value.copy() for key, value in inputs.items()}
    changed["x"][0] = 30.0 * rng.standard_normal(changed["x"][0].shape)
    assert np.array_equal(ref.forward(state, config, changed), base)


def test_key_mask_blocks_exactly_the_non_train_rows_in_the_icl_stage():
    # Perturbing a TRAIN row must reach test rows (they attend to it) ...
    config, state, inputs = _setup("classification", 10)
    base = ref.forward(state, config, inputs)
    changed = {key: value.copy() for key, value in inputs.items()}
    changed["x"][0, 0, :] = 5.0
    out = ref.forward(state, config, changed)
    test_rows = np.arange(inputs["y"].shape[1]) >= inputs["train_size"][0]
    assert np.max(np.abs(out[0, test_rows] - base[0, test_rows])) > 1e-3
    # ... and must not reach another batch element.
    assert np.array_equal(out[1:], base[1:])
