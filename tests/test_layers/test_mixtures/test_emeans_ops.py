"""Tests for ``layers/mixtures/emeans_ops.py`` against a NumPy oracle.

The oracle (``emeans_oracle.py``) transcribes the faiss reference with boolean
indexing; the ops use masked ``keras.ops.where`` on fixed shapes. Parity runs on
float32 inputs: ``g`` is the largest float32-versus-float64 difference of the
oracle itself on the same input set, the bound is ``10 * g`` with ``rtol=0``, and
each ``g`` is printed (run with ``-s``).

Every rule a port can get silently wrong is a ``_check_*`` function. The RED proof
at the bottom injects one mutant per rule and asserts that the same body fails.
"""

import numpy as np
import pytest
import tensorflow as tf
import keras

from dl_techniques.layers.mixtures import emeans_ops as ops
from dl_techniques.utils.tensors import l2_normalize

from . import emeans_oracle as oracle

pytestmark = pytest.mark.usefixtures("tf32_disabled")

MODES = ("eager", "graph", "xla")


def _run(mode, fn, *arrays):
    """Call ``fn`` on tensors built from ``arrays`` and return NumPy results."""
    if mode == "graph":
        fn = tf.function(fn)
    elif mode == "xla":
        fn = tf.function(fn, jit_compile=True)
    out = fn(*[keras.ops.convert_to_tensor(a) for a in arrays])
    if isinstance(out, (tuple, list)):
        return tuple(np.asarray(keras.ops.convert_to_numpy(o)) for o in out)
    return np.asarray(keras.ops.convert_to_numpy(out))


def _assert_parity(name, got, ref64, ref32):
    """``got`` is within ``10 * g`` of the float64 oracle, ``g`` measured here."""
    g = float(np.max(np.abs(ref32.astype(np.float64) - ref64)))
    print(f"g[{name}] = {g:.3e}")
    assert g > 0, f"{name}: the oracle shows no float32 gap, the bound is vacuous"
    assert got.shape == ref64.shape
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref64, rtol=0, atol=10 * g)


# ---------------------------------------------------------------------
# the oracle itself
# ---------------------------------------------------------------------


def test_the_oracle_matches_a_hand_computed_step():
    x = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0], [14.0, 0.0]])
    c = np.array([[0.0, 0.0], [10.0, 0.0]])
    dist, labels, _ = oracle.assign(x, c)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_array_equal(dist, [0.0, 4.0, 0.0, 16.0])
    sums, counts = oracle.batch_statistics(x, labels, 2)
    np.testing.assert_array_equal(sums, [[2.0, 0.0], [24.0, 0.0]])
    np.testing.assert_array_equal(counts, [2.0, 2.0])
    # N = [1, 3], alpha = 0.5: mass = 0.5 N + 0.5 n = [1.5, 2.5], weights [2/3, 2/5],
    # positions 0 + 2/3 * (1 - 0) and 10 + 2/5 * (12 - 10).
    new_c, new_n = oracle.apply_statistics(c, np.array([1.0, 3.0]), sums, counts, 0.5)
    np.testing.assert_allclose(new_n, [1.5, 2.5], rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        new_c, [[2.0 / 3.0, 0.0], [10.8, 0.0]], rtol=0, atol=1e-14
    )


# ---------------------------------------------------------------------
# schedule
# ---------------------------------------------------------------------


def _check_schedule_uses_the_pre_increment_step():
    alpha0, total = 0.375, 40
    alpha, decay, replace = _run(
        "eager", lambda t: ops.scheduled_alpha(alpha0, t, total), np.int64(0)
    )
    assert alpha.dtype == np.float32 and decay.dtype == np.float32
    assert alpha == np.float32(alpha0)
    assert decay == np.float32(1.0 - alpha0)
    assert not replace
    last, _, _ = _run(
        "eager", lambda t: ops.scheduled_alpha(alpha0, t, total), np.int64(total - 1)
    )
    assert last == np.float32(oracle.scheduled_alpha(alpha0, total - 1, total))
    assert last > np.float32(0.1 * alpha0)
    _, zero_decay, first_replaces = _run(
        "eager", lambda t: ops.scheduled_alpha(1.0, t, total), np.int64(0)
    )
    assert first_replaces and zero_decay == 0


def test_schedule_uses_the_pre_increment_step():
    _check_schedule_uses_the_pre_increment_step()


@pytest.mark.parametrize("step", [40, 41, 10_000])
def test_the_schedule_is_clamped_at_total_steps(step):
    alpha, _, _ = _run(
        "eager", lambda t: ops.scheduled_alpha(0.375, t, 40), np.int64(step)
    )
    assert alpha == np.float32(oracle.scheduled_alpha(0.375, 40, 40))


# The first recipe is one where an in-graph float64 cos under XLA changes
# float32(1 - alpha) on two steps; the second is an ordinary short run.
SCHEDULE_RECIPES = ((1.0, 100_003), (0.3173, 977))


def _check_in_graph_alpha_equals_the_python_float64_schedule(mode, recipes):
    for alpha0, total in recipes:
        steps = np.arange(total + 2, dtype=np.int64)
        alpha, decay, replace = _run(
            mode, lambda t: ops.scheduled_alpha(alpha0, t, total), steps
        )
        ref = np.array([oracle.scheduled_alpha(alpha0, int(t), total) for t in steps])
        np.testing.assert_array_equal(alpha, ref.astype(np.float32))
        np.testing.assert_array_equal(decay, (1.0 - ref).astype(np.float32))
        np.testing.assert_array_equal(replace, ref == 1)


@pytest.mark.parametrize("mode", MODES)
def test_in_graph_alpha_equals_the_python_float64_schedule(mode):
    _check_in_graph_alpha_equals_the_python_float64_schedule(mode, SCHEDULE_RECIPES)


def test_replace_is_decided_on_the_float64_alpha():
    # With M = 100003 the float64 alpha at step 1 is below 1 and rounds to 1.0 in float32.
    alpha, decay, replace = _run(
        "eager", lambda t: ops.scheduled_alpha(1.0, t, 100_003), np.int64(1)
    )
    assert alpha == np.float32(1.0)
    assert decay > 0
    assert not replace


# ---------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------


def _dyadic_corpus():
    """Rows whose prescaled sum of squares is exact in any summation order."""
    rows = [[0] * 8]
    for i in range(8):
        row = [0] * 8
        row[i] = 1 if i % 2 else -3
        rows.append(row)
    rows += [
        [1, 0.5, 0.25, 0.25, 0, 0, 0, 0],
        [1, 0.5, 0.5, 0.25, 0.125, 0, 0, 0],
        [-1, 0.75, 0.5, 0, 0, 0, 0, 0],
        [1, 0.125, 0, 0, 0, 0, 0, 0],
        [1, 0.25, 0, 0, 0, 0, 0, 0],
        [1, 0.375, 0.125, 0, 0, 0, 0, 0],
        [1, 0.625, 0.25, 0.125, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0.5, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ]
    base = np.array(rows, dtype=np.float32)
    return np.concatenate([base, base * np.float32(1e-30), base * np.float32(1e30)])


def _check_normalizer_is_bitwise_on_the_dyadic_corpus(mode, normalizer):
    x = _dyadic_corpus()
    expected = oracle.normalize_into(x, dtype="float32")
    assert expected.dtype == np.float32
    got = _run(mode, normalizer, x)
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("mode", ["eager", "graph"])
def test_normalize_rows_is_bitwise_equal_to_normalize_into(mode):
    _check_normalizer_is_bitwise_on_the_dyadic_corpus(mode, ops.normalize_rows)


def test_normalize_rows_is_within_one_ulp_of_normalize_into_under_xla():
    # Measured: XLA's own divide and sqrt move some rows by 5.96e-08 (2**-24).
    x = _dyadic_corpus()
    got = _run("xla", ops.normalize_rows, x)
    expected = oracle.normalize_into(x, dtype="float32")
    np.testing.assert_allclose(got, expected, rtol=0, atol=2.0 ** -23)
    assert not got[~x.any(axis=1)].any()


@pytest.mark.parametrize("mode", ["eager", "graph"])
def test_l2_normalize_is_not_a_substitute_for_normalize_rows(mode):
    """RED proof of the reuse gate: the shared helper fails the same body."""
    with pytest.raises(AssertionError):
        _check_normalizer_is_bitwise_on_the_dyadic_corpus(mode, l2_normalize)


# ---------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------


def _clustered(k=12, d=8, rows=400, seed=0):
    """Centroids in distant groups of three, so block means differ a lot."""
    rng = np.random.default_rng(seed)
    groups = rng.normal(scale=12.0, size=(-(-k // 3), d))
    centroids = np.repeat(groups, 3, axis=0)[:k] + rng.normal(scale=1.5, size=(k, d))
    x = centroids[rng.integers(k, size=rows)] + rng.normal(scale=1.0, size=(rows, d))
    return x.astype(np.float32), centroids.astype(np.float32)


def _check_assignment_matches_the_oracle(mode, block, spherical):
    x, centroids = _clustered()
    if spherical:
        centroids = oracle.normalize_into(centroids, dtype="float32")
    dist, labels = _run(
        mode, lambda a, c: ops.assign_blockwise(a, c, block, spherical), x, centroids
    )
    assert labels.dtype == np.int32 and dist.dtype == np.float32

    ref_dist, ref_labels, table = oracle.assign(x, centroids, spherical)
    _, _, table32 = oracle.assign(x, centroids, spherical, dtype="float32")
    g = float(np.max(np.abs(table32.astype(np.float64) - table)))
    ordered = np.sort(table, axis=1)
    decided = (ordered[:, 1] - ordered[:, 0]) > 10 * g
    assert decided.mean() > 0.9
    np.testing.assert_array_equal(labels[decided], ref_labels[decided])
    print(f"g[assign spherical={spherical}] = {g:.3e}")
    np.testing.assert_allclose(dist, ref_dist, rtol=0, atol=10 * g)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("spherical", [False, True])
@pytest.mark.parametrize("block", [3, 5, 12, 4096])
def test_assignment_matches_the_oracle(block, spherical, mode):
    _check_assignment_matches_the_oracle(mode, block, spherical)


def test_assignment_is_unaffected_by_a_large_common_offset():
    x, centroids = _clustered()
    offset = np.float32(4096.0)
    x, centroids = x + offset, centroids + offset
    _, labels = _run("eager", lambda a, c: ops.assign_blockwise(a, c, 4, False), x, centroids)
    _, ref_labels, table = oracle.assign(x, centroids)
    ordered = np.sort(table, axis=1)
    decided = (ordered[:, 1] - ordered[:, 0]) > 1.0
    assert decided.mean() > 0.9
    np.testing.assert_array_equal(labels[decided], ref_labels[decided])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("spherical", [False, True])
def test_row_chunked_assignment_matches_unchunked_and_the_oracle(spherical, mode, monkeypatch):
    x, centroids = _clustered()
    if spherical:
        centroids = oracle.normalize_into(centroids, dtype="float32")

    def assign(a):
        return ops.assign_blockwise(a, tf.constant(centroids), 5, spherical)

    whole_dist, whole_labels = [v.numpy() for v in assign(tf.constant(x))]

    chunk = 64  # 400 rows: six full pieces and a remainder of 16
    monkeypatch.setattr(ops, "_ASSIGNMENT_CHUNK_ROWS", chunk, raising=False)
    rows_scored = []
    real = ops._block_scores

    def spy(rows, block, sph):
        rows_scored.append(rows.shape[0])
        return real(rows, block, sph)

    monkeypatch.setattr(ops, "_block_scores", spy)
    if mode == "eager":
        fn = assign
    else:
        fn = tf.function(
            assign,
            jit_compile=mode == "xla",
            input_signature=[tf.TensorSpec([None, x.shape[1]], tf.float32)],
        )
    for rows in (400, 128, 65, 11, 0):
        rows_scored.clear()
        dist, labels = [v.numpy() for v in fn(tf.constant(x[:rows]))]
        assert dist.shape == labels.shape == (rows,)
        assert labels.dtype == np.int32
        if mode == "eager" and rows:
            assert max(rows_scored) == min(rows, chunk), rows_scored
        if not rows:
            continue
        ref_dist, ref_labels, table = oracle.assign(x[:rows], centroids, spherical)
        _, _, table32 = oracle.assign(x[:rows], centroids, spherical, dtype="float32")
        g = float(np.max(np.abs(table32.astype(np.float64) - table)))
        ordered = np.sort(table, axis=1)
        decided = (ordered[:, 1] - ordered[:, 0]) > 10 * g
        assert decided.mean() > 0.9
        np.testing.assert_array_equal(labels[decided], ref_labels[decided])
        np.testing.assert_array_equal(labels[decided], whole_labels[:rows][decided])
        np.testing.assert_allclose(dist, ref_dist, rtol=0, atol=10 * g)
        np.testing.assert_allclose(dist, whole_dist[:rows], rtol=0, atol=10 * g)

    if mode != "eager":
        # An unknown batch size cannot be unrolled: the pieces are a loop in the graph.
        graph = fn.get_concrete_function().graph
        assert {"While", "StatelessWhile"} & {op.type for op in graph.get_operations()}


def _check_ties_resolve_to_the_lowest_index(mode, block):
    # Small integers: every product and sum is exact in float32, and the mean of
    # the centroids is exactly zero, so identical centroids get bit-equal scores
    # whatever kernel the matmul picks.
    centroids = np.array(
        [[4, 0], [-4, 0], [0, 4], [4, 0], [0, -4], [0, 4], [-4, 0], [0, -4]],
        dtype=np.float32,
    )
    x = np.array([[5, 1], [-5, 1], [1, 5], [1, -5]], dtype=np.float32)
    dist, labels = _run(
        mode, lambda a, c: ops.assign_blockwise(a, c, block, False), x, centroids
    )
    np.testing.assert_array_equal(labels, [0, 1, 2, 4])
    np.testing.assert_array_equal(dist, np.full(4, 2.0, dtype=np.float32))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("block", [1, 2, 3, 8])
def test_ties_resolve_to_the_lowest_index_across_blocks(block, mode):
    _check_ties_resolve_to_the_lowest_index(mode, block)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("block", [1, 2, 3, 4, 13])
def test_identical_centroids_win_at_the_minimum_distance_up_to_rounding(block, mode):
    """Non-exact data: which copy wins is up to rounding, the distance is not."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(257, 8)).astype(np.float32)
    centroids = np.tile(rng.normal(size=(1, 8)).astype(np.float32), (13, 1))
    dist, labels = _run(
        mode, lambda a, c: ops.assign_blockwise(a, c, block, False), x, centroids
    )
    assert ((labels >= 0) & (labels < 13)).all()
    ref_dist, _, table = oracle.assign(x, centroids)
    _, _, table32 = oracle.assign(x, centroids, dtype="float32")
    g = float(np.max(np.abs(table32.astype(np.float64) - table)))
    np.testing.assert_allclose(dist, ref_dist, rtol=0, atol=10 * g)


def _check_the_argmin_is_taken_before_the_clamp():
    # Rows longer than 1 make 2 - 2 sim negative for both centroids: clamped
    # first, the two would tie at 0 and index 0 would win.
    centroids = np.array([[0.8, 0.6], [1.0, 0.0]], dtype=np.float32)
    x = np.array([[4.0, 0.0]], dtype=np.float32)
    _, labels = _run("eager", lambda a, c: ops.assign_blockwise(a, c, 2, True), x, centroids)
    np.testing.assert_array_equal(labels, [1])


def test_the_argmin_is_taken_before_the_clamp():
    _check_the_argmin_is_taken_before_the_clamp()


@pytest.mark.parametrize("spherical", [False, True])
def test_an_unknown_batch_size_traces_once_and_accepts_an_empty_batch(spherical):
    x, centroids = _clustered(k=7, d=4, rows=40)
    traces = []

    @tf.function(input_signature=[tf.TensorSpec([None, 4], tf.float32)])
    def fn(batch):
        traces.append(1)
        _, labels = ops.assign_blockwise(batch, tf.constant(centroids), 3, spherical)
        return (labels,) + ops.batch_statistics(batch, labels, 7)

    for rows in (40, 11, 0):
        labels, sums, counts = fn(tf.constant(x[:rows]))
        assert labels.shape == (rows,)
        assert float(tf.reduce_sum(counts)) == rows
        assert sums.shape == (7, 4)
    assert len(traces) == 1


# ---------------------------------------------------------------------
# batch statistics
# ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_batch_statistics_match_the_oracle(mode):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1500, 6)).astype(np.float32)
    labels = rng.integers(0, 9, size=1500).astype(np.int32)
    labels[labels == 4] = 5  # leave one cluster empty
    sums, counts = _run(mode, lambda a, b: ops.batch_statistics(a, b, 9), x, labels)
    ref_sums, ref_counts = oracle.batch_statistics(x, labels, 9)
    np.testing.assert_array_equal(counts, ref_counts)
    assert counts[4] == 0 and not sums[4].any()
    _assert_parity(
        "batch sums", sums, ref_sums, oracle.batch_statistics(x, labels, 9, "float32")[0]
    )


# ---------------------------------------------------------------------
# EMA update
# ---------------------------------------------------------------------


def _ema_inputs(k=11, d=5, seed=2):
    rng = np.random.default_rng(seed)
    centroids = rng.normal(size=(k, d)).astype(np.float32)
    usage = rng.uniform(0.5, 6.0, size=k).astype(np.float32)
    counts = rng.integers(1, 9, size=k).astype(np.float32)
    counts[[2, 7]] = 0
    sums = (rng.normal(size=(k, d)) * counts[:, None]).astype(np.float32)
    return centroids, usage, sums, counts


def _ema(mode, centroids, usage, sums, counts, alpha):
    def fn(c, n, s, m):
        step_alpha, decay, replace = ops.scheduled_alpha(alpha, np.int64(0), 10)
        return ops.ema_update(c, n, s, m, step_alpha, decay, replace)

    return _run(mode, fn, centroids, usage, sums, counts)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("alpha", [0.0137, 0.3, 0.91])
def test_ema_update_matches_the_oracle(alpha, mode):
    inputs = _ema_inputs()
    got_c, got_n = _ema(mode, *inputs, alpha)
    ref_c, ref_n = oracle.apply_statistics(*inputs, alpha)
    c32, n32 = oracle.apply_statistics(*inputs, alpha, dtype="float32")
    _assert_parity(f"ema centroids alpha={alpha}", got_c, ref_c, c32)
    _assert_parity(f"ema usage alpha={alpha}", got_n, ref_n, n32)
    np.testing.assert_array_equal(got_c[[2, 7]], inputs[0][[2, 7]])


def _check_alpha_one_keeps_untouched_usage():
    centroids, usage, sums, counts = _ema_inputs()
    got_c, got_n = _ema("eager", centroids, usage, sums, counts, 1.0)
    ref_c, ref_n = oracle.apply_statistics(centroids, usage, sums, counts, 1.0, "float32")
    untouched = counts == 0
    np.testing.assert_array_equal(got_n[untouched], usage[untouched])
    np.testing.assert_array_equal(got_n[~untouched], counts[~untouched])
    np.testing.assert_array_equal(got_n, ref_n)
    np.testing.assert_allclose(got_c, ref_c, rtol=0, atol=2.0 ** -22)


def test_alpha_one_keeps_untouched_usage():
    _check_alpha_one_keeps_untouched_usage()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("alpha", [0.3, 1.0])
def test_ema_update_stays_finite_with_zero_usage(alpha, mode):
    centroids, usage, sums, counts = _ema_inputs()
    usage[:] = 0
    got_c, got_n = _ema(mode, centroids, usage, sums, counts, alpha)
    assert np.isfinite(got_c).all() and np.isfinite(got_n).all()
    ref_c, ref_n = oracle.apply_statistics(centroids, usage, sums, counts, alpha)
    np.testing.assert_allclose(got_c, ref_c, rtol=0, atol=1e-5)
    np.testing.assert_allclose(got_n, ref_n, rtol=0, atol=1e-5)


# ---------------------------------------------------------------------
# revival
# ---------------------------------------------------------------------


def _revive(mode, centroids, usage, uniforms, threshold):
    return _run(
        mode,
        lambda c, n, u: ops.revive_unused(c, n, u, threshold),
        centroids,
        usage,
        uniforms,
    )


def _revival_inputs(k=17, d=5, seed=4):
    """Six dead clusters and eleven live ones, all far from the threshold."""
    rng = np.random.default_rng(seed)
    centroids = rng.normal(size=(k, d)).astype(np.float32)
    usage = rng.uniform(2.0, 9.0, size=k).astype(np.float32)
    usage[rng.choice(k, size=6, replace=False)] = rng.uniform(
        0.001, 0.02, size=6
    ).astype(np.float32)
    uniforms = rng.random(k)
    return centroids, usage, uniforms


def _check_revival_parity(mode):
    for seed in (4, 5, 6):
        centroids, usage, uniforms = _revival_inputs(seed=seed)
        got_c, got_n, got_split = _revive(mode, centroids, usage, uniforms, 0.1)
        ref_c, ref_n, ref_split = oracle.revive(centroids, usage, uniforms, 0.1)
        assert ref_split == 6
        assert int(got_split) == ref_split
        c32, _, _ = oracle.revive(centroids, usage, uniforms, 0.1, dtype="float32")
        _assert_parity(f"revival centroids seed={seed}", got_c, ref_c, c32)
        # Halving is exact, so the usage has no rounding at all.
        np.testing.assert_array_equal(got_n, ref_n)


def _check_revival_with_more_unused_than_donors(mode):
    centroids = np.arange(18, dtype=np.float32).reshape(6, 3) + 1
    usage = np.array([0.001, 60.0, 0.002, 0.003, 40.0, 0.004], dtype=np.float32)
    uniforms = np.random.default_rng(9).random(6)
    got_c, got_n, got_split = _revive(mode, centroids, usage, uniforms, 0.1)
    ref_c, ref_n, ref_split = oracle.revive(centroids, usage, uniforms, 0.1)
    assert int(got_split) == ref_split == 2
    np.testing.assert_allclose(got_c, ref_c, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(got_n, ref_n)
    np.testing.assert_array_equal(got_c[[3, 5]], centroids[[3, 5]])


def _check_nothing_unused_changes_nothing(mode):
    centroids, _, uniforms = _revival_inputs()
    usage = np.linspace(4.0, 6.0, len(centroids)).astype(np.float32)
    got_c, got_n, got_split = _revive(mode, centroids, usage, uniforms, 0.1)
    assert int(got_split) == 0
    np.testing.assert_array_equal(got_c, centroids)
    np.testing.assert_array_equal(got_n, usage)


def _check_threshold_is_strict():
    # Sum 8, k 4, tau 0.25: the limit is exactly 0.5, the usage of cluster 0.
    centroids = np.arange(12, dtype=np.float32).reshape(4, 3) + 1
    usage = np.array([0.5, 2.5, 2.5, 2.5], dtype=np.float32)
    uniforms = np.array([0.3, 0.5, 0.7, 0.9])
    got_c, got_n, got_split = _revive("eager", centroids, usage, uniforms, 0.25)
    assert int(got_split) == 0
    np.testing.assert_array_equal(got_c, centroids)
    np.testing.assert_array_equal(got_n, usage)


def _check_zero_usage_is_never_a_donor():
    # With non-negative usage a zero is always below a positive limit, so the
    # `usage > 0` rule is isolated here with a signed vector whose limit is 0.
    centroids = np.arange(12, dtype=np.float32).reshape(4, 3) + 1
    usage = np.array([-1.0, -1.0, 0.0, 2.0], dtype=np.float32)
    uniforms = np.array([0.3, 0.5, 0.7, 0.9])
    got_c, got_n, got_split = _revive("eager", centroids, usage, uniforms, 0.1)
    ref_c, ref_n, ref_split = oracle.revive(centroids, usage, uniforms, 0.1)
    assert ref_split == 1
    assert int(got_split) == 1
    assert got_n[2] == 0
    np.testing.assert_array_equal(got_c[2], centroids[2])
    np.testing.assert_array_equal(got_n, ref_n)


def _check_threshold_uses_the_post_ema_usage():
    # Before the update the mean usage is small and nothing is below tau * mean;
    # after it cluster 0 has taken 400 points and clusters 1 to 3 are below.
    centroids = np.arange(12, dtype=np.float32).reshape(4, 3) + 1
    usage = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    counts = np.array([400.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sums = centroids * counts[:, None]
    uniforms = np.array([0.3, 0.5, 0.7, 0.9])
    alpha = 0.5
    mid_c, mid_n = _ema("eager", centroids, usage, sums, counts, alpha)
    got_c, got_n, got_split = _revive("eager", mid_c, mid_n, uniforms, 0.1)
    ref_c, ref_n = oracle.apply_statistics(centroids, usage, sums, counts, alpha)
    ref_c, ref_n, ref_split = oracle.revive(ref_c, ref_n, uniforms, 0.1)
    assert ref_split == 1
    assert int(got_split) == ref_split
    np.testing.assert_allclose(got_c, ref_c, rtol=0, atol=1e-5)
    np.testing.assert_allclose(got_n, ref_n, rtol=0, atol=1e-4)


@pytest.mark.parametrize("mode", MODES)
def test_revival_matches_the_oracle(mode):
    _check_revival_parity(mode)
    _check_revival_with_more_unused_than_donors(mode)
    _check_nothing_unused_changes_nothing(mode)
    if mode == "eager":
        _check_threshold_is_strict()
        _check_zero_usage_is_never_a_donor()
        _check_threshold_uses_the_post_ema_usage()


def test_a_zero_threshold_disables_revival():
    centroids, usage, uniforms = _revival_inputs()
    got_c, got_n, got_split = _revive("eager", centroids, usage, uniforms, 0.0)
    assert int(got_split) == 0
    np.testing.assert_array_equal(got_c, centroids)
    np.testing.assert_array_equal(got_n, usage)


def test_a_single_cluster_never_splits():
    centroids = np.ones((1, 3), dtype=np.float32)
    usage = np.array([3.0], dtype=np.float32)
    _, _, got_split = _revive("eager", centroids, usage, np.array([0.5]), 0.1)
    assert int(got_split) == 0


def test_donors_are_sampled_in_proportion_to_usage():
    # One dead cluster and two donors with usage 3 and 1: the first donor must be
    # drawn with probability 3/4. 4000 draws give a standard error of 0.0068.
    usage = np.array([0.0, 3.0, 1.0], dtype=np.float32)
    centroids = np.array([[9.0, 9.0], [1.0, 1.0], [5.0, 5.0]], dtype=np.float32)

    @tf.function
    def fn(u):
        c, _, _ = ops.revive_unused(tf.constant(centroids), tf.constant(usage), u, 0.1)
        return c[0, 0]

    rng = np.random.default_rng(12)
    hits = sum(float(fn(tf.constant(rng.random(3)))) < 3.0 for _ in range(4000))
    assert abs(hits / 4000 - 0.75) < 0.035


def _check_split_sign_convention():
    centroids = np.array([[2.0, 2.0, 2.0, 2.0], [7.0, 7.0, 7.0, 7.0]], dtype=np.float32)
    usage = np.array([8.0, 0.0], dtype=np.float32)
    got_c, got_n, got_split = _revive("eager", centroids, usage, np.array([0.5, 0.5]), 0.1)
    assert int(got_split) == 1
    np.testing.assert_array_equal(got_n, [4.0, 4.0])
    donor, child = got_c[0], got_c[1]
    assert (donor[0::2] < 2.0).all() and (donor[1::2] > 2.0).all()
    assert (child[0::2] > 2.0).all() and (child[1::2] < 2.0).all()
    ref_c, _, _ = oracle.revive(centroids, usage, np.array([0.5, 0.5]), 0.1)
    np.testing.assert_allclose(got_c, ref_c, rtol=0, atol=2.0 ** -21)


def test_split_sign_convention():
    _check_split_sign_convention()


def _check_a_zero_donor_and_its_child_end_up_distinct(mode):
    centroids = np.zeros((2, 3), dtype=np.float32)
    centroids[1] = 7.0
    usage = np.array([8.0, 0.0], dtype=np.float32)
    got_c, _, got_split = _revive(mode, centroids, usage, np.array([0.5, 0.5]), 0.1)
    assert int(got_split) == 1
    donor, child = got_c[0], got_c[1]
    assert not donor.any()
    assert child[0] == np.finfo(np.float32).tiny
    assert not child[1:].any()


@pytest.mark.parametrize("mode", MODES)
def test_a_zero_donor_and_its_child_end_up_distinct(mode):
    _check_a_zero_donor_and_its_child_end_up_distinct(mode)


@pytest.mark.parametrize(
    "value,d,expected",
    [(None, 1, 0.0), (None, 2, 0.0), (None, 3, 0.1), (None, 96, 0.1),
     (0, 96, 0.0), (0.25, 2, 0.25), (np.float32(0.5), 8, 0.5)],
)
def test_resolve_unused_threshold(value, d, expected):
    got = ops.resolve_unused_threshold(value, d)
    assert type(got) is float and got == expected


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True])
def test_resolve_unused_threshold_refuses_a_bad_value(value):
    with pytest.raises(ValueError, match="unused_threshold"):
        ops.resolve_unused_threshold(value, 8)


# ---------------------------------------------------------------------
# closing pass
# ---------------------------------------------------------------------


def _closing_inputs(k=9, d=6, seed=8):
    rng = np.random.default_rng(seed)
    centroids = rng.normal(size=(k, d)).astype(np.float32)
    counts = rng.integers(1, 40, size=k).astype(np.int64)
    counts[[1, 6]] = 0
    sums = (rng.normal(size=(k, d)) * np.maximum(counts, 1)[:, None]).astype(np.float32)
    sums[[1, 6]] = 0
    return sums, counts, centroids


@pytest.mark.parametrize("mode", MODES)
def test_closing_mean_matches_the_oracle(mode):
    sums, counts, centroids = _closing_inputs()
    got = _run(mode, lambda s, n, c: ops.closing_mean(s, n, c, False), sums, counts, centroids)
    assert got.dtype == np.float32
    ref = oracle.finalize(centroids, sums, counts)
    _assert_parity("closing mean", got, ref, oracle.finalize(centroids, sums, counts, "float32"))
    np.testing.assert_array_equal(got[[1, 6]], centroids[[1, 6]])


def _check_spherical_closing_matches_the_oracle(mode):
    sums, counts, centroids = _closing_inputs()
    centroids[1] *= 5.0  # an empty cluster whose EMA position is far from unit length
    centroids[6] = 0.0  # an empty cluster at the origin stays at the origin
    got = _run(mode, lambda s, n, c: ops.closing_mean(s, n, c, True), sums, counts, centroids)
    ref = oracle.spherical_closing(centroids, sums, counts)
    ref32 = oracle.spherical_closing(centroids, sums, counts, "float32")
    _assert_parity("spherical closing", got, ref, ref32)
    assert not got[6].any()
    np.testing.assert_allclose(np.linalg.norm(got[1]), 1.0, rtol=0, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_spherical_closing_matches_the_oracle(mode):
    _check_spherical_closing_matches_the_oracle(mode)


# ---------------------------------------------------------------------
# RED proofs: one injected mutant per rule, run through the same check body
# ---------------------------------------------------------------------


def _mutate_decay_at_alpha_one(patch):
    patch.setattr(ops, "_retained_usage", lambda usage, decay, replace: usage * decay)


def _mutate_one_based_step(patch):
    real = ops.scheduled_alpha
    patch.setattr(
        ops,
        "scheduled_alpha",
        lambda alpha0, step, total, dtype="float32": real(
            alpha0, keras.ops.cast(step, "int64") + 1, total, dtype
        ),
    )


def _mutate_float32_schedule(patch):
    real = ops.scheduled_alpha

    def mutant(alpha0, step, total, dtype="float32"):
        alpha, _, replace = real(alpha0, step, total, dtype)
        return alpha, 1.0 - alpha, replace

    patch.setattr(ops, "scheduled_alpha", mutant)


def _mutate_pre_ema_threshold(patch):
    seen = {}
    real_ema, real_limit = ops.ema_update, ops._unused_threshold_value

    def ema(centroids, usage, *rest):
        seen["usage"] = usage
        return real_ema(centroids, usage, *rest)

    patch.setattr(ops, "ema_update", ema)
    patch.setattr(
        ops,
        "_unused_threshold_value",
        lambda usage, threshold: real_limit(seen.get("usage", usage), threshold),
    )


def _mutate_non_strict_threshold(patch):
    patch.setattr(ops, "_is_unused", lambda usage, limit: usage <= limit)


def _mutate_zero_usage_donor(patch):
    patch.setattr(ops, "_is_donor", lambda unused, usage: keras.ops.logical_and(
        keras.ops.logical_not(unused), usage >= 0))


def _mutate_swapped_split_signs(patch):
    real = ops._split_offset
    patch.setattr(ops, "_split_offset", lambda d, dtype: -real(d, dtype))


def _mutate_no_nudge(patch):
    patch.setattr(ops, "_separate_splits", lambda donor, child: child)


def _mutate_non_strict_block_merge(patch):
    patch.setattr(ops, "_improves", lambda candidate, best: candidate <= best)


def _mutate_clamp_before_argmin(patch):
    real = ops._block_scores

    def mutant(x, centroids, spherical):
        scores = real(x, centroids, spherical)
        if spherical:
            return keras.ops.maximum(2.0 + 2.0 * scores, 0.0)
        xx = keras.ops.sum(keras.ops.square(x), axis=-1, keepdims=True)
        return keras.ops.maximum(scores + xx, 0.0)

    patch.setattr(ops, "_block_scores", mutant)


def _mutate_per_block_centring(patch):
    real = ops._block_scores

    def mutant(x, centroids, spherical):
        centre = keras.ops.mean(centroids, axis=0, keepdims=True)
        return real(x - centre, centroids - centre, spherical)

    patch.setattr(ops, "_block_scores", mutant)


def _mutate_unnormalized_empty_clusters(patch):
    real = ops.normalize_rows

    def mutant(x):
        out = keras.ops.convert_to_numpy(real(x)).copy()
        out[[1, 6]] = keras.ops.convert_to_numpy(x)[[1, 6]]
        return keras.ops.convert_to_tensor(out)

    patch.setattr(ops, "normalize_rows", mutant)


MUTANTS = {
    "decay_at_alpha_one": (
        _mutate_decay_at_alpha_one, _check_alpha_one_keeps_untouched_usage),
    "one_based_step": (
        _mutate_one_based_step, _check_schedule_uses_the_pre_increment_step),
    "float32_schedule": (
        _mutate_float32_schedule,
        lambda: _check_in_graph_alpha_equals_the_python_float64_schedule(
            "eager", SCHEDULE_RECIPES[1:])),
    "pre_ema_threshold": (
        _mutate_pre_ema_threshold, _check_threshold_uses_the_post_ema_usage),
    "non_strict_threshold": (
        _mutate_non_strict_threshold, _check_threshold_is_strict),
    "zero_usage_donor": (
        _mutate_zero_usage_donor, _check_zero_usage_is_never_a_donor),
    "swapped_split_signs": (
        _mutate_swapped_split_signs, _check_split_sign_convention),
    "no_nudge": (
        _mutate_no_nudge,
        lambda: _check_a_zero_donor_and_its_child_end_up_distinct("eager")),
    "non_strict_block_merge": (
        _mutate_non_strict_block_merge,
        lambda: _check_ties_resolve_to_the_lowest_index("eager", 3)),
    "clamp_before_argmin": (
        _mutate_clamp_before_argmin, _check_the_argmin_is_taken_before_the_clamp),
    "per_block_centring": (
        _mutate_per_block_centring,
        lambda: _check_assignment_matches_the_oracle("eager", 3, False)),
    "unnormalized_empty_clusters": (
        _mutate_unnormalized_empty_clusters,
        lambda: _check_spherical_closing_matches_the_oracle("eager")),
}


def test_the_mutant_population_is_complete():
    assert set(MUTANTS) == {
        "decay_at_alpha_one", "one_based_step", "float32_schedule",
        "pre_ema_threshold", "non_strict_threshold", "zero_usage_donor",
        "swapped_split_signs", "no_nudge", "non_strict_block_merge",
        "clamp_before_argmin", "per_block_centring", "unnormalized_empty_clusters",
    }


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_the_check_fails_on_its_mutant(name, monkeypatch):
    mutate, check = MUTANTS[name]
    check()
    with monkeypatch.context() as patch:
        mutate(patch)
        with pytest.raises(AssertionError) as failure:
            check()
    message = " ".join(str(failure.value).split())
    print(f"RED[{name}] {message[:240]}")
    check()
