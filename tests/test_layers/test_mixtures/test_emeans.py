"""Tests for ``layers/mixtures/emeans.py``: the contract of ``EMeansLayer``.

The tensor math itself is checked against a NumPy oracle in ``test_emeans_ops.py``.
This module checks what the layer adds: when state changes and when it must not,
which centroid snapshot the output and the labels come from, the revival cadence
and its random stream, the closing pass, the shape and dtype of each output mode,
what a save and a load restore, and the behaviour under dtype policies, XLA and
``fit``.
"""

import contextlib
import copy
import inspect

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.mixtures import emeans_ops
from dl_techniques.layers.mixtures.emeans import EMeansLayer
from tests.layer_naming import PublicAutoName

from . import emeans_oracle as oracle
from .cluster_axis_oracle import build_cluster_axis_oracle, flat_twin_forward

pytestmark = pytest.mark.usefixtures("tf32_disabled")

MODES = ("assignments", "mixture", "indices")
INIT_USAGE = np.float32(2.0 ** -16)


def _numpy(value):
    return np.asarray(keras.ops.convert_to_numpy(value))


def _make(centroids, **kwargs):
    """A built layer holding exactly ``centroids`` (normalized first if spherical)."""
    centroids = np.asarray(centroids, dtype=np.float32)
    kwargs.setdefault("alpha0", 0.5)
    kwargs.setdefault("total_steps", 40)
    kwargs.setdefault("random_seed", 7)
    layer = EMeansLayer(n_clusters=len(centroids), **kwargs)
    layer.build((None, centroids.shape[1]))
    layer.reset_centroids(centroids)
    return layer


def _train(layer, x):
    return _numpy(layer(np.asarray(x, dtype=np.float32), training=True))


def _rng_state(layer):
    return _numpy(layer.seed_generator.state).copy()


def _snapshot(layer):
    """Every piece of mutable state, the revival stream included."""
    state = {
        name: _numpy(getattr(layer, name)).copy()
        for name in (
            "centroids", "usage", "step", "pass_sums", "pass_counts", "closing_active"
        )
    }
    state["rng"] = _rng_state(layer)
    return state


def _assert_same_state(before, after):
    assert before.keys() == after.keys()
    for name in before:
        np.testing.assert_array_equal(after[name], before[name], err_msg=name)


# Three clusters in 4 dimensions. The batch puts 100 points on each of the first two
# centroids and none on the third, whose usage is therefore far below 0.1 * mean.
DEAD_CENTROIDS = np.array(
    [[4.0, 4.0, 4.0, 4.0], [-4.0, -4.0, -4.0, -4.0], [40.0, 40.0, 40.0, 40.0]],
    dtype=np.float32,
)
DEAD_BATCH = np.repeat(DEAD_CENTROIDS[:2], 100, axis=0)


def _is_next_to_a_donor(row):
    return min(
        np.abs(row - DEAD_CENTROIDS[0]).max(), np.abs(row - DEAD_CENTROIDS[1]).max()
    ) < 0.01


# ---------------------------------------------------------------------
# construction, weights, config
# ---------------------------------------------------------------------


def test_build_creates_the_six_state_variables():
    layer = EMeansLayer(n_clusters=5, alpha0=0.5, total_steps=10)
    layer.build((None, 8))
    found = {
        v.name: (tuple(v.shape), keras.backend.standardize_dtype(v.dtype), v.trainable)
        for v in layer.weights
    }
    assert found == {
        "centroids": ((5, 8), "float32", False),
        "usage": ((5,), "float32", False),
        "step": ((), "int64", False),
        "pass_sums": ((5, 8), "float32", False),
        "pass_counts": ((5,), "int64", False),
        "closing_active": ((), "int64", False),
    }
    assert layer.trainable_weights == []
    assert layer.autocast is False
    np.testing.assert_array_equal(_numpy(layer.usage), np.full(5, INIT_USAGE))
    assert int(_numpy(layer.step)) == 0
    assert int(_numpy(layer.closing_active)) == 0


def test_a_spherical_layer_is_built_with_unit_centroids():
    layer = EMeansLayer(
        n_clusters=5, alpha0=0.5, total_steps=10, spherical=True,
        centroid_initializer=keras.initializers.RandomNormal(stddev=7.0), random_seed=3,
    )
    layer.build((None, 8))
    np.testing.assert_allclose(
        np.linalg.norm(_numpy(layer.centroids), axis=1), 1.0, rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("d,expected", [(2, 0.0), (3, 0.1)])
def test_the_default_threshold_is_resolved_from_the_feature_count(d, expected):
    layer = EMeansLayer(n_clusters=3, alpha0=0.5, total_steps=10)
    layer.build((None, d))
    assert layer._threshold_resolved == expected
    assert layer.get_config()["unused_threshold"] is None


def test_get_config_covers_every_constructor_argument():
    layer = EMeansLayer(
        n_clusters=np.int64(6), alpha0=np.float32(0.25), total_steps=np.int32(9),
        unused_threshold=0.2, spherical=True, assignment_block=4,
        output_mode="indices", cluster_axis=[1, -1],
        centroid_initializer=keras.initializers.RandomNormal(stddev=0.3),
        random_seed=np.int64(11), name="codebook",
    )
    config = layer.get_config()
    parameters = set(inspect.signature(EMeansLayer.__init__).parameters)
    assert parameters - {"self", "kwargs"} <= set(config)
    assert type(config["n_clusters"]) is int and type(config["random_seed"]) is int
    assert type(config["alpha0"]) is float
    assert config["cluster_axis"] == [1, -1]
    rebuilt = EMeansLayer.from_config(config)
    assert rebuilt.get_config() == config
    assert isinstance(rebuilt.centroid_initializer, keras.initializers.RandomNormal)


@pytest.mark.parametrize(
    "override,message",
    [
        ({"n_clusters": 0}, "n_clusters must be a positive integer"),
        ({"n_clusters": True}, "n_clusters must be a positive integer"),
        ({"total_steps": 2.5}, "total_steps must be a positive integer"),
        ({"assignment_block": 0}, "assignment_block must be a positive integer"),
        ({"alpha0": 0.0}, r"alpha0 must be in \(0, 1\]"),
        ({"alpha0": 1.5}, r"alpha0 must be in \(0, 1\]"),
        ({"alpha0": float("nan")}, r"alpha0 must be in \(0, 1\]"),
        ({"unused_threshold": -0.1}, "unused_threshold must be None or non-negative"),
        ({"spherical": 1}, "spherical must be a bool"),
        ({"output_mode": "basis"}, "output_mode"),
        ({"cluster_axis": True}, "cluster_axis must be an integer"),
        ({"random_seed": True}, "random_seed must be None or an integer"),
        ({"random_seed": 1.5}, "random_seed must be None or an integer"),
        ({"autocast": True}, "autocast must be False"),
    ],
    ids=lambda value: repr(value) if isinstance(value, dict) else "",
)
def test_a_bad_constructor_argument_is_refused(override, message):
    kwargs = {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10, **override}
    with pytest.raises(ValueError, match=message):
        EMeansLayer(**kwargs)


def test_cluster_centers_is_none_before_build_and_the_readout_after():
    layer = EMeansLayer(n_clusters=3, alpha0=0.5, total_steps=10)
    assert layer.cluster_centers is None
    layer = _make(DEAD_CENTROIDS, spherical=True)
    np.testing.assert_allclose(
        np.linalg.norm(_numpy(layer.cluster_centers), axis=1), 1.0, rtol=0, atol=1e-6
    )


# ---------------------------------------------------------------------
# output modes, shapes and layouts
# ---------------------------------------------------------------------

K = 5
LAYOUTS = [
    ((6, 8), -1),
    ((3, 8, 7), 1),
    ((2, 2, 3, 4), [1, 3]),
]
LAYOUT_IDS = ["last_axis", "middle_axis", "two_axes"]


@pytest.mark.parametrize("output_mode", ["assignments", "mixture"])
@pytest.mark.parametrize("shape,cluster_axis", LAYOUTS, ids=LAYOUT_IDS)
def test_the_output_layout_matches_the_cluster_axis_oracle(shape, cluster_axis, output_mode):
    x = np.random.RandomState(0).normal(size=shape).astype(np.float32)
    config = {
        "n_clusters": K, "alpha0": 0.5, "total_steps": 10,
        "output_mode": output_mode, "random_seed": 5,
    }
    layer = EMeansLayer(cluster_axis=cluster_axis, **config)
    got = _numpy(layer(x))
    axes = cluster_axis if isinstance(cluster_axis, list) else [cluster_axis]
    expected = build_cluster_axis_oracle(
        x, axes, output_mode, K,
        flat_twin_forward(EMeansLayer, config, ["centroids"], layer),
    )
    assert got.shape == expected.shape
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("shape,cluster_axis", LAYOUTS, ids=LAYOUT_IDS)
def test_indices_are_the_brute_force_labels_without_the_cluster_axes(shape, cluster_axis):
    x = np.random.RandomState(0).normal(size=shape).astype(np.float32)
    layer = EMeansLayer(
        n_clusters=K, alpha0=0.5, total_steps=10, output_mode="indices",
        cluster_axis=cluster_axis, random_seed=5,
    )
    got = _numpy(layer(x))
    centroids = _numpy(layer.centroids)

    def nearest(flat):
        return oracle.assign(flat, centroids)[1][:, None]

    axes = cluster_axis if isinstance(cluster_axis, list) else [cluster_axis]
    with_axis = build_cluster_axis_oracle(x, axes, "assignments", 1, nearest)
    first = sorted(a % len(shape) for a in axes)[0]
    expected = np.squeeze(with_axis, axis=first).astype(np.int32)
    assert got.dtype == np.int32
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("output_mode", MODES)
@pytest.mark.parametrize("shape,cluster_axis", LAYOUTS, ids=LAYOUT_IDS)
def test_the_symbolic_shape_and_dtype_match_the_eager_output(shape, cluster_axis, output_mode):
    x = np.random.RandomState(1).normal(size=shape).astype(np.float32)
    layer = EMeansLayer(
        n_clusters=K, alpha0=0.5, total_steps=10, output_mode=output_mode,
        cluster_axis=cluster_axis, random_seed=5,
    )
    inputs = keras.Input(shape=shape[1:])
    symbolic = layer(inputs)
    model = keras.Model(inputs, symbolic)
    eager = _numpy(model(x))
    assert symbolic.shape == (None,) + eager.shape[1:]
    declared = keras.backend.standardize_dtype(symbolic.dtype)
    assert declared == ("int32" if output_mode == "indices" else "float32")
    assert str(eager.dtype) == declared


@pytest.mark.parametrize("output_mode", MODES)
def test_compute_output_shape_works_before_build(output_mode):
    layer = EMeansLayer(
        n_clusters=K, alpha0=0.5, total_steps=10, output_mode=output_mode, cluster_axis=1
    )
    expected = {
        "assignments": (None, K, 7), "mixture": (None, 8, 7), "indices": (None, 7)
    }
    assert layer.compute_output_shape((None, 8, 7)) == expected[output_mode]
    assert not layer.built


@pytest.mark.parametrize("output_mode", MODES)
def test_a_variable_length_model_runs_at_two_lengths(output_mode):
    layer = EMeansLayer(
        n_clusters=K, alpha0=0.5, total_steps=10, output_mode=output_mode, random_seed=5
    )
    inputs = keras.Input(shape=(None, 8))
    model = keras.Model(inputs, layer(inputs))
    width = {"assignments": (K,), "mixture": (8,), "indices": ()}[output_mode]
    for length in (3, 9):
        x = np.random.RandomState(length).normal(size=(2, length, 8)).astype(np.float32)
        assert _numpy(model(x)).shape == (2, length) + width


@pytest.mark.parametrize("output_mode", MODES)
@pytest.mark.parametrize("training", [False, True])
def test_there_is_no_gradient_to_the_input(training, output_mode):
    layer = _make(DEAD_CENTROIDS, output_mode=output_mode)
    x = tf.constant(DEAD_BATCH + 0.25)
    with tf.GradientTape() as tape:
        tape.watch(x)
        output = layer(x, training=training)
    assert tape.gradient(output, x) is None


# ---------------------------------------------------------------------
# which snapshot the output and the labels come from
# ---------------------------------------------------------------------


def test_the_output_is_computed_before_the_update():
    centroids = np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]], dtype=np.float32)
    layer = _make(centroids, output_mode="mixture")
    x = np.array([[2.0, 2.0, 2.0], [13.0, 13.0, 13.0]], dtype=np.float32)
    output = _train(layer, x)
    np.testing.assert_array_equal(output, centroids)
    assert np.abs(_numpy(layer.centroids) - centroids).min() > 1.0


def test_the_output_is_computed_before_the_update_in_a_graph():
    centroids = np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]], dtype=np.float32)
    layer = _make(centroids, output_mode="mixture")
    x = tf.constant([[2.0, 2.0, 2.0], [13.0, 13.0, 13.0]])
    output = tf.function(lambda t: layer(t, training=True))(x)
    np.testing.assert_array_equal(_numpy(output), centroids)
    assert np.abs(_numpy(layer.centroids) - centroids).min() > 1.0


def test_every_row_of_a_batch_sees_the_pre_update_centroids():
    # The first ten rows pull centroid 0 from 0 to about 4. The last row, at 5.5, is
    # nearest to centroid 1 (at 10) before that move and to centroid 0 after it. The
    # forty rows at 12 keep centroid 1 away from that last row after the update.
    line = np.array([0.0, 10.0, 100.0, 200.0, 300.0], dtype=np.float32)
    centroids = np.stack([line, np.zeros_like(line), np.zeros_like(line)], axis=1)
    rows = np.zeros((51, 3), dtype=np.float32)
    rows[:10, 0] = 4.0
    rows[10:50, 0] = 12.0
    rows[50, 0] = 5.5
    layer = _make(
        centroids, alpha0=1.0, unused_threshold=0.0, assignment_block=2,
        output_mode="indices",
    )
    labels = _train(layer, rows)
    np.testing.assert_array_equal(labels, oracle.assign(rows, centroids)[1])
    after = oracle.assign(rows, _numpy(layer.centroids))[1]
    assert not np.array_equal(labels, after), "the batch does not discriminate"


# ---------------------------------------------------------------------
# the update
# ---------------------------------------------------------------------


def test_the_first_update_uses_alpha0():
    alpha0 = 0.375
    layer = _make(
        np.zeros((1, 3), dtype=np.float32), alpha0=alpha0, total_steps=3,
        unused_threshold=0.0,
    )
    _train(layer, np.ones((4, 3), dtype=np.float32))
    expected = np.float32(1.0 - alpha0) * INIT_USAGE + np.float32(alpha0) * np.float32(4)
    np.testing.assert_array_equal(_numpy(layer.usage), [expected])
    second = oracle.scheduled_alpha(alpha0, 1, 3)
    assert abs(second - alpha0) > 0.05, "the recipe does not separate step 0 from step 1"


@pytest.mark.parametrize("spherical", [False, True])
def test_a_run_without_revival_matches_the_oracle(spherical):
    rng = np.random.RandomState(3)
    k, d, steps, alpha0 = 6, 8, 12, 0.6
    anchors = np.eye(k, d, dtype=np.float32) * 6.0
    init = anchors + rng.normal(scale=0.3, size=(k, d)).astype(np.float32)
    if spherical:
        init = oracle.normalize_into(init, "float32")
    batches = []
    for _ in range(steps):
        rows = anchors[rng.randint(0, k, size=48)] + rng.normal(scale=0.3, size=(48, d))
        if spherical:
            rows = oracle.normalize_into(rows)
        batches.append(rows.astype(np.float32))

    def reference(dtype):
        c = init.astype(dtype)
        n = np.full(k, 2.0 ** -16, dtype=dtype)
        for step, rows in enumerate(batches):
            readout = oracle.normalize_into(c, dtype) if spherical else c
            labels = oracle.assign(rows, readout, spherical, dtype)[1]
            sums, counts = oracle.batch_statistics(rows, labels, k, dtype)
            alpha = oracle.scheduled_alpha(alpha0, step, steps)
            c, n = oracle.apply_statistics(c, n, sums, counts, alpha, dtype)
        return c, n

    layer = _make(
        init, alpha0=alpha0, total_steps=steps, unused_threshold=0.0,
        spherical=spherical, assignment_block=4,
    )
    for rows in batches:
        _train(layer, rows)

    c64, n64 = reference("float64")
    c32, n32 = reference("float32")
    for name, got, ref64, ref32 in (
        ("centroids", _numpy(layer.centroids), c64, c32),
        ("usage", _numpy(layer.usage), n64, n32),
    ):
        g = float(np.max(np.abs(ref32.astype(np.float64) - ref64)))
        print(f"g[layer/{name}/spherical={spherical}] = {g:.3e}")
        assert g > 0
        np.testing.assert_allclose(got, ref64, rtol=0, atol=10 * g, err_msg=name)
    assert int(_numpy(layer.step)) == steps


@pytest.mark.parametrize("mode", ["eager", "graph"])
@pytest.mark.parametrize("spherical", [False, True], ids=["euclidean", "spherical"])
def test_non_finite_rows_contribute_nothing_to_the_state(spherical, mode):
    centroids = np.eye(3, 4, dtype=np.float32) * 8.0
    rng = np.random.RandomState(2)
    clean = (
        np.eye(3, 4)[rng.randint(0, 3, size=60)] * 8.0 + rng.randint(-1, 2, size=(60, 4))
    ).astype(np.float32)
    # NaN, +inf and -inf rows, one bad coordinate or all of them, spread through the batch.
    bad = np.ones((5, 4), dtype=np.float32)
    bad[0, 1] = np.nan
    bad[1, 0] = np.inf
    bad[2, 3] = -np.inf
    bad[3] = np.nan
    bad[4] = np.inf
    where = np.array([0, 13, 27, 41, 64])
    dirty = np.empty((65, 4), dtype=np.float32)
    finite = np.ones(65, dtype=bool)
    finite[where] = False
    dirty[finite], dirty[where] = clean, bad

    kwargs = {"spherical": spherical, "unused_threshold": 0.0, "output_mode": "indices"}
    poisoned, twin = _make(centroids, **kwargs), _make(centroids, **kwargs)
    step, twin_step = _traced_update(poisoned, mode), _traced_update(twin, mode)
    poisoned.begin_closing_pass()
    twin.begin_closing_pass()
    for _ in range(3):
        labels = _numpy(step(tf.constant(dirty)))
        expected = _numpy(twin_step(tf.constant(clean)))
        np.testing.assert_array_equal(labels[finite], expected)
        np.testing.assert_array_equal(labels[~finite], 0)
        state = _snapshot(poisoned)
        for name in ("centroids", "usage", "pass_sums"):
            assert np.isfinite(state[name]).all(), name
        _assert_same_state(_snapshot(twin), state)
    assert state["pass_counts"].sum() == 3 * len(clean)

    # A batch with no finite row at all is a step with no points.
    step(tf.constant(bad))
    twin_step(tf.zeros((0, 4)))
    _assert_same_state(_snapshot(twin), _snapshot(poisoned))


def test_row_chunking_keeps_one_snapshot_and_one_update_per_batch(monkeypatch):
    rng = np.random.RandomState(5)
    centroids = np.eye(4, 6, dtype=np.float32) * 8.0
    x = (centroids[rng.randint(0, 4, size=203)] + rng.randint(-1, 2, size=(203, 6))).astype(
        np.float32
    )
    kwargs = {"alpha0": 1.0, "unused_threshold": 0.0, "output_mode": "indices"}
    whole = _make(centroids, **kwargs)
    whole.begin_closing_pass()
    expected = _train(whole, x)

    monkeypatch.setattr(emeans_ops, "_ASSIGNMENT_CHUNK_ROWS", 32, raising=False)
    rows_scored = []
    real = emeans_ops._block_scores

    def spy(rows, block, spherical):
        rows_scored.append(rows.shape[0])
        return real(rows, block, spherical)

    monkeypatch.setattr(emeans_ops, "_block_scores", spy)
    chunked = _make(centroids, **kwargs)
    chunked.begin_closing_pass()
    labels = _train(chunked, x)
    assert len(rows_scored) == 7 and max(rows_scored) == 32, rows_scored
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(labels, oracle.assign(x, centroids)[1])
    assert int(_numpy(chunked.step)) == 1
    _assert_same_state(_snapshot(whole), _snapshot(chunked))


def test_the_schedule_table_is_converted_once_per_layer(monkeypatch):
    real = emeans_ops._schedule_table
    calls = []

    def spy(alpha0, total_steps):
        calls.append((alpha0, total_steps))
        return real(alpha0, total_steps)

    monkeypatch.setattr(emeans_ops, "_schedule_table", spy)
    layer = _make(DEAD_CENTROIDS, unused_threshold=0.0)
    for _ in range(6):
        _train(layer, DEAD_BATCH)
    assert calls == [(0.5, 40)]

    # The cached table is not state, and a graph traced afterwards builds its own.
    assert len(layer.weights) == 6 and len(layer.non_trainable_variables) == 7
    store = {}
    layer.save_own_variables(store)
    assert sorted(store) == ["0", "1", "2", "3", "4", "5", "revival_rng"]
    for mode in ("graph", "xla"):
        _traced_update(layer, mode)(tf.constant(DEAD_BATCH))
    assert int(_numpy(layer.step)) == 8


def test_spherical_state_stays_unnormalized_between_updates():
    centroids = np.eye(3, 4, dtype=np.float32)
    layer = _make(centroids, spherical=True, unused_threshold=0.0, output_mode="mixture")
    x = np.repeat(np.eye(3, 4, dtype=np.float32) * 3.0, 20, axis=0)
    _train(layer, x)
    np.testing.assert_allclose(
        np.linalg.norm(_numpy(layer.centroids), axis=1), 3.0, rtol=0, atol=1e-3
    )
    np.testing.assert_allclose(
        np.linalg.norm(_numpy(layer(x)), axis=1), 1.0, rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("traced", [False, True], ids=["eager", "graph"])
def test_an_empty_batch_is_one_step_with_no_points(traced):
    layer = _make(DEAD_CENTROIDS, alpha0=0.5)
    _train(layer, DEAD_BATCH)
    before = _snapshot(layer)

    def step(t):
        return layer(t, training=True)

    if traced:
        step = tf.function(
            step, input_signature=[tf.TensorSpec([None, 4], tf.float32)]
        )
    output = step(tf.zeros((0, 4)))
    assert tuple(output.shape) == (0, 3)
    after = _snapshot(layer)
    assert after["step"] == before["step"] + 1
    np.testing.assert_array_equal(after["centroids"], before["centroids"])
    decay = np.float32(1.0 - oracle.scheduled_alpha(0.5, 1, 40))
    np.testing.assert_array_equal(after["usage"], before["usage"] * decay)


def test_a_never_hit_cluster_stays_finite_over_1000_steps():
    layer = _make(DEAD_CENTROIDS, alpha0=0.5, total_steps=1000, unused_threshold=0.0)
    step = tf.function(
        lambda t: layer(t, training=True),
        input_signature=[tf.TensorSpec([None, 4], tf.float32)],
    )
    batch = tf.constant(np.repeat(DEAD_CENTROIDS[:2], 4, axis=0))
    for _ in range(1000):
        step(batch)
    state = _snapshot(layer)
    assert state["step"] == 1000
    assert state["usage"][2] == 0.0, "the usage never underflowed, the case is not reached"
    assert np.isfinite(state["usage"]).all()
    assert np.isfinite(state["centroids"]).all()
    np.testing.assert_array_equal(state["centroids"][2], DEAD_CENTROIDS[2])


# ---------------------------------------------------------------------
# when nothing may change
# ---------------------------------------------------------------------


def _layer_about_to_revive():
    """Four updates done: the next training call splits a donor into cluster 2."""
    layer = _make(DEAD_CENTROIDS)
    for _ in range(4):
        _train(layer, DEAD_BATCH)
    layer.begin_closing_pass()
    return layer


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"training": None}, {"training": False}, {"training": np.False_}],
    ids=["no_flag", "none", "false", "numpy_false"],
)
def test_an_evaluation_call_changes_no_state(kwargs):
    layer = _layer_about_to_revive()
    before = _snapshot(layer)
    layer(DEAD_BATCH, **kwargs)
    _assert_same_state(before, _snapshot(layer))


def test_predict_changes_no_state():
    layer = _layer_about_to_revive()
    inputs = keras.Input(shape=(4,))
    model = keras.Model(inputs, layer(inputs))
    before = _snapshot(layer)
    model.predict(DEAD_BATCH, batch_size=64, verbose=0)
    _assert_same_state(before, _snapshot(layer))


def test_a_symbolic_false_changes_no_state_and_the_same_trace_updates_on_true():
    layer = _layer_about_to_revive()
    traced = tf.function(
        lambda t, flag: layer(t, training=flag),
        input_signature=[
            tf.TensorSpec([None, 4], tf.float32), tf.TensorSpec([], tf.bool)
        ],
    )
    before = _snapshot(layer)
    traced(DEAD_BATCH, False)
    _assert_same_state(before, _snapshot(layer))

    traced(DEAD_BATCH, True)
    after = _snapshot(layer)
    assert traced.experimental_get_tracing_count() == 1
    assert after["step"] == before["step"] + 1
    assert _is_next_to_a_donor(after["centroids"][2])
    assert not np.array_equal(after["rng"], before["rng"])
    assert after["pass_counts"].sum() == len(DEAD_BATCH)


def test_a_frozen_layer_changes_no_state():
    layer = _layer_about_to_revive()
    layer.trainable = False
    before = _snapshot(layer)
    layer(DEAD_BATCH, training=True)
    _assert_same_state(before, _snapshot(layer))


# ---------------------------------------------------------------------
# revival
# ---------------------------------------------------------------------


@pytest.mark.parametrize("traced", [False, True], ids=["eager", "graph"])
def test_revival_fires_on_the_fifth_update_and_not_before(traced):
    layer = _make(DEAD_CENTROIDS)

    def step(t):
        return layer(t, training=True)

    if traced:
        step = tf.function(step)
    batch = tf.constant(DEAD_BATCH)
    for update in range(1, 5):
        step(batch)
        np.testing.assert_array_equal(
            _numpy(layer.centroids)[2], DEAD_CENTROIDS[2], err_msg=f"update {update}"
        )
    step(batch)
    assert _is_next_to_a_donor(_numpy(layer.centroids)[2])
    usage = _numpy(layer.usage)
    assert (usage > 0.3 * usage.max()).all()


def test_revival_is_computed_only_on_cadence_updates(monkeypatch):
    real = emeans_ops.revive_unused
    computed_at = []
    layer = _make(DEAD_CENTROIDS)

    def spy(*args):
        computed_at.append(int(_numpy(layer.step)) + 1)
        return real(*args)

    monkeypatch.setattr(emeans_ops, "revive_unused", spy)
    for _ in range(12):
        _train(layer, DEAD_BATCH)
    assert computed_at == [5, 10]


@pytest.mark.parametrize("traced", [False, True], ids=["eager", "graph"])
def test_the_revival_stream_advances_only_on_a_split(traced):
    layer = _make(DEAD_CENTROIDS)

    def step(t):
        return layer(t, training=True)

    if traced:
        step = tf.function(
            step, input_signature=[tf.TensorSpec([None, 4], tf.float32)]
        )
    start = _rng_state(layer)
    for update in range(1, 5):
        step(tf.constant(DEAD_BATCH))
        np.testing.assert_array_equal(_rng_state(layer), start, err_msg=f"update {update}")
    step(tf.constant(DEAD_BATCH))
    np.testing.assert_array_equal(_rng_state(layer), start + [0, 1])

    # Updates 6 to 10 feed all three clusters evenly: update 10 is on cadence and
    # finds nothing to split.
    layer.reset_centroids(DEAD_CENTROIDS)
    even = tf.constant(np.repeat(DEAD_CENTROIDS, 100, axis=0))
    for update in range(1, 6):
        step(even)
        np.testing.assert_array_equal(
            _rng_state(layer), start + [0, 1], err_msg=f"even update {update}"
        )
    np.testing.assert_array_equal(_numpy(layer.centroids), DEAD_CENTROIDS)


def test_a_zero_threshold_never_revives():
    layer = _make(DEAD_CENTROIDS, unused_threshold=0.0)
    start = _rng_state(layer)
    for _ in range(10):
        _train(layer, DEAD_BATCH)
    np.testing.assert_array_equal(_numpy(layer.centroids)[2], DEAD_CENTROIDS[2])
    np.testing.assert_array_equal(_rng_state(layer), start)


def test_two_layers_with_one_seed_revive_identically():
    first, second = _make(DEAD_CENTROIDS), _make(DEAD_CENTROIDS)
    for _ in range(5):
        _train(first, DEAD_BATCH)
        _train(second, DEAD_BATCH)
    _assert_same_state(_snapshot(first), _snapshot(second))


# ---------------------------------------------------------------------
# closing pass and reset
# ---------------------------------------------------------------------


def test_the_closing_mean_is_the_mean_of_the_points_of_the_pass():
    centroids = np.array([[0.0, 0.0, 0.0], [16.0, 16.0, 16.0], [99.0, 99.0, 99.0]])
    layer = _make(centroids, unused_threshold=0.0)
    _train(layer, np.full((3, 3), 7.0))  # before the pass: must not count
    assert not _numpy(layer.pass_counts).any()
    assert not _numpy(layer.pass_sums).any()

    layer.begin_closing_pass()
    _train(layer, np.array([[1.0] * 3, [15.0] * 3]))
    layer(np.full((5, 3), 2.0))  # evaluation during the pass: must not count
    _train(layer, np.array([[3.0] * 3, [21.0] * 3, [24.0] * 3]))
    np.testing.assert_array_equal(_numpy(layer.pass_counts), [2, 3, 0])
    untouched = _numpy(layer.centroids)[2].copy()

    layer.finalize()
    np.testing.assert_array_equal(
        _numpy(layer.centroids), np.stack([[2.0] * 3, [20.0] * 3, untouched])
    )
    assert int(_numpy(layer.closing_active)) == 0


def test_a_spherical_closing_pass_ends_on_unit_rows():
    layer = _make(np.eye(3, 4), spherical=True, unused_threshold=0.0)
    layer.begin_closing_pass()
    _train(layer, np.eye(2, 4) * 3.0)
    layer.finalize()
    np.testing.assert_allclose(
        _numpy(layer.centroids), np.eye(3, 4), rtol=0, atol=1e-6
    )


def test_a_cluster_revived_in_the_closing_pass_keeps_its_stale_pass_sums():
    layer = _make(DEAD_CENTROIDS)
    layer.begin_closing_pass()
    # One point per batch for cluster 2: it is hit, and still far below the threshold.
    lone = DEAD_CENTROIDS[2:] + 1.0
    batch = np.concatenate([DEAD_BATCH, lone])
    for _ in range(5):
        _train(layer, batch)
    assert _is_next_to_a_donor(_numpy(layer.centroids)[2]), "cluster 2 was not revived"
    np.testing.assert_array_equal(_numpy(layer.pass_counts), [500, 500, 5])
    np.testing.assert_array_equal(_numpy(layer.pass_sums)[2], 5 * lone[0])
    layer.finalize()
    np.testing.assert_array_equal(_numpy(layer.centroids)[2], lone[0])


def test_beginning_a_closing_pass_zeroes_the_accumulators():
    layer = _make(DEAD_CENTROIDS)
    layer.begin_closing_pass()
    _train(layer, DEAD_BATCH)
    layer.begin_closing_pass()
    assert not _numpy(layer.pass_sums).any()
    assert not _numpy(layer.pass_counts).any()
    assert int(_numpy(layer.closing_active)) == 1


def test_finalize_without_a_closing_pass_is_refused():
    layer = _make(DEAD_CENTROIDS)
    with pytest.raises(ValueError, match="No closing pass is active"):
        layer.finalize()
    layer.begin_closing_pass()
    layer.finalize()
    with pytest.raises(ValueError, match="No closing pass is active"):
        layer.finalize()


def test_the_closing_api_needs_a_built_layer():
    layer = EMeansLayer(n_clusters=3, alpha0=0.5, total_steps=10)
    with pytest.raises(ValueError, match="must be built"):
        layer.begin_closing_pass()
    with pytest.raises(ValueError, match="must be built"):
        layer.finalize()
    with pytest.raises(ValueError, match="must be built"):
        layer.reset_centroids(DEAD_CENTROIDS)


def test_reset_centroids_starts_a_new_run():
    layer = _layer_about_to_revive()
    _train(layer, DEAD_BATCH)
    rng = _rng_state(layer)
    values = DEAD_CENTROIDS[::-1] + 1.0
    layer.reset_centroids(values.tolist())
    _assert_same_state(
        {
            "centroids": values,
            "usage": np.full(3, INIT_USAGE),
            "step": np.int64(0),
            "pass_sums": np.zeros((3, 4), dtype=np.float32),
            "pass_counts": np.zeros(3, dtype=np.int64),
            "closing_active": np.int64(0),
            "rng": rng,
        },
        _snapshot(layer),
    )


def test_reset_centroids_normalizes_in_spherical_mode():
    layer = _make(DEAD_CENTROIDS, spherical=True)
    layer.reset_centroids(np.eye(3, 4) * 5.0)
    np.testing.assert_array_equal(_numpy(layer.centroids), np.eye(3, 4))


def test_reset_centroids_refuses_a_wrong_shape():
    layer = _make(DEAD_CENTROIDS)
    with pytest.raises(ValueError, match="new_centroids must have shape"):
        layer.reset_centroids(np.zeros((2, 4)))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "minus_inf"])
def test_reset_centroids_refuses_non_finite_values(value):
    layer = _make(DEAD_CENTROIDS)
    before = _snapshot(layer)
    values = DEAD_CENTROIDS.copy()
    values[1, 2] = value
    with pytest.raises(ValueError, match="new_centroids contains NaN or infinite"):
        layer.reset_centroids(values)
    _assert_same_state(before, _snapshot(layer))


# ---------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------

# Eight live clusters on the coordinate axes and one far-away cluster with no points.
# With this many donors, which one a revival splits depends on the draw, so a replayed
# random stream shows up in the centroids.
RT_CENTROIDS = np.concatenate(
    [np.eye(8, dtype=np.float32) * 10.0, np.full((1, 8), 200.0, dtype=np.float32)]
)
RT_FIRST = np.repeat(RT_CENTROIDS[:8], 50, axis=0)
# The continuation leaves clusters 0 and 1 without points, so update 10 splits again.
RT_NEXT = np.repeat(RT_CENTROIDS[2:8], 50, axis=0)


@keras.saving.register_keras_serializable(package="test_emeans")
class _Wrapper(PublicAutoName, keras.layers.Layer):
    """A custom layer that owns an ``EMeansLayer`` as a sublayer."""

    def __init__(self, inner, **kwargs):
        super().__init__(**kwargs)
        if isinstance(inner, dict):
            inner = keras.saving.deserialize_keras_object(inner)
        self.inner = inner

    def build(self, input_shape):
        if not self.inner.built:
            self.inner.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, training=None):
        return self.inner(inputs, training=training)

    def compute_output_shape(self, input_shape):
        return self.inner.compute_output_shape(input_shape)

    def get_config(self):
        return {**super().get_config(), "inner": keras.saving.serialize_keras_object(self.inner)}


def _find_emeans(owner):
    if isinstance(owner, EMeansLayer):
        return owner
    children = [owner.inner] if isinstance(owner, _Wrapper) else getattr(owner, "layers", [])
    for child in children:
        found = _find_emeans(child)
        if found is not None:
            return found
    return None


def _round_trip_model(seed, nesting="none"):
    layer = EMeansLayer(
        n_clusters=9, alpha0=0.5, total_steps=40, output_mode="mixture", random_seed=seed
    )
    inputs = keras.Input(shape=(8,))
    if nesting == "model":
        inner_inputs = keras.Input(shape=(8,))
        block = keras.Model(inner_inputs, layer(inner_inputs), name="inner")
    elif nesting == "layer":
        block = _Wrapper(layer)
    else:
        block = layer
    model = keras.Model(inputs, block(inputs))
    layer.reset_centroids(RT_CENTROIDS)
    return model, layer


def _train_past_a_revival(layer):
    """Five updates, the last one a revival, with a closing pass open."""
    for _ in range(4):
        _train(layer, RT_FIRST)
    layer.begin_closing_pass()
    _train(layer, RT_FIRST)
    assert _rng_state(layer)[1] == 1, "no split happened, the stream is still at its start"


def _non_trainable(layer):
    return [_numpy(v).copy() for v in layer.non_trainable_variables]


def _through_keras_file(seed, tmp_path, nesting="none"):
    model, layer = _round_trip_model(seed, nesting)
    _train_past_a_revival(layer)
    path = str(tmp_path / "model.keras")
    model.save(path)
    return layer, _find_emeans(keras.models.load_model(path))


def _through_weights_file(seed, tmp_path):
    model, layer = _round_trip_model(seed)
    _train_past_a_revival(layer)
    path = str(tmp_path / "model.weights.h5")
    model.save_weights(path)
    other_model, other = _round_trip_model(seed)
    assert not np.array_equal(_rng_state(other), _rng_state(layer))
    other_model.load_weights(path)
    return layer, other


def _through_config_and_store(seed, tmp_path):
    _, layer = _round_trip_model(seed)
    _train_past_a_revival(layer)
    store = {}
    layer.save_own_variables(store)
    store = {key: _numpy(value).copy() for key, value in store.items()}
    other = EMeansLayer.from_config(layer.get_config())
    other.build((None, 8))
    other.load_own_variables(store)
    return layer, other


def _through_deepcopy(seed, tmp_path):
    model, layer = _round_trip_model(seed)
    _train_past_a_revival(layer)
    return layer, _find_emeans(copy.deepcopy(model))


ROUND_TRIPS = {
    "keras_file": _through_keras_file,
    "weights_h5": _through_weights_file,
    "config_and_store": _through_config_and_store,
    "nested_model": lambda seed, path: _through_keras_file(seed, path, "model"),
    "nested_layer": lambda seed, path: _through_keras_file(seed, path, "layer"),
    "deepcopy": _through_deepcopy,
}


@pytest.mark.parametrize("seed", [7, None], ids=["seed_7", "seed_none"])
@pytest.mark.parametrize("arm", list(ROUND_TRIPS))
def test_round_trip_restores_the_state_and_the_revival_stream(arm, seed, tmp_path):
    original, restored = ROUND_TRIPS[arm](seed, tmp_path)
    assert restored is not None and restored is not original

    np.testing.assert_array_equal(
        _rng_state(restored), _rng_state(original), err_msg="revival stream"
    )
    saved, loaded = _non_trainable(original), _non_trainable(restored)
    # Six add_weight variables, then the state of the seed generator.
    assert len(saved) == len(loaded) == 7
    for index, (want, got) in enumerate(zip(saved, loaded)):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want, err_msg=f"non_trainable_variables[{index}]")

    # The restored layer and the unsaved one continue together, through another split.
    for step in range(1, 11):
        _train(original, RT_NEXT)
        _train(restored, RT_NEXT)
        _assert_same_state(_snapshot(original), _snapshot(restored))
    assert _rng_state(original)[1] >= 2, "the continuation never split again"


def test_round_trip_data_tells_a_replayed_stream_from_a_restored_one():
    # The control for the test above: the same continuation from the same variables,
    # with only the stream put back to its start, ends on other centroids.
    _, original = _round_trip_model(7)
    _, replay = _round_trip_model(7)
    _train_past_a_revival(original)
    _train_past_a_revival(replay)
    _assert_same_state(_snapshot(original), _snapshot(replay))
    replay.seed_generator.state.assign(np.array([7, 0]))
    for _ in range(10):
        _train(original, RT_NEXT)
        _train(replay, RT_NEXT)
    assert not np.array_equal(_numpy(original.centroids), _numpy(replay.centroids))


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda store: store.pop("revival_rng"),
        lambda store: store.pop("5"),
        lambda store: store.update({"6": store.pop("revival_rng")}),
        lambda store: store.update({"extra": np.zeros(2)}),
        lambda store: store.clear(),
    ],
    ids=["no_stream", "no_variable", "stream_under_an_index", "extra_key", "empty"],
)
def test_round_trip_refuses_a_store_with_the_wrong_keys(corrupt):
    _, source = _round_trip_model(7)
    _train_past_a_revival(source)
    store = {}
    source.save_own_variables(store)
    store = {key: _numpy(value).copy() for key, value in store.items()}
    corrupt(store)

    _, target = _round_trip_model(7)
    before = _snapshot(target)
    with pytest.raises(ValueError, match="expected the saved keys") as info:
        target.load_own_variables(store)
    for key in ("'0'", "'5'", "'revival_rng'"):
        assert key in str(info.value)
    _assert_same_state(before, _snapshot(target))


def test_weight_lists_and_clones_do_not_carry_the_revival_stream():
    # The documented limitation: Keras builds both from `weights` or from the config.
    model, layer = _round_trip_model(7)
    _train_past_a_revival(layer)

    other_model, other = _round_trip_model(7)
    other_model.set_weights(model.get_weights())
    np.testing.assert_array_equal(_numpy(other.centroids), _numpy(layer.centroids))
    assert int(_numpy(other.step)) == 5
    np.testing.assert_array_equal(_rng_state(other), [7, 0])

    clone = _find_emeans(keras.models.clone_model(model))
    assert int(_numpy(clone.step)) == 0
    np.testing.assert_array_equal(_rng_state(clone), [7, 0])


@pytest.mark.parametrize("cluster_axis", [-1, [1, -1]], ids=["one_axis", "two_axes"])
def test_the_config_can_be_deep_copied(cluster_axis):
    # Keras deep-copies layer configs, for example when it saves a legacy .h5 file.
    config = EMeansLayer(
        n_clusters=3, alpha0=0.5, total_steps=10, cluster_axis=cluster_axis
    ).get_config()
    assert type(config["cluster_axis"]) is list
    assert copy.deepcopy(config) == config


# ---------------------------------------------------------------------
# precision policies
# ---------------------------------------------------------------------


@contextlib.contextmanager
def _policy(name):
    previous = keras.config.dtype_policy()
    keras.config.set_dtype_policy(name)
    try:
        yield
    finally:
        keras.config.set_dtype_policy(previous)


MIXED = ["mixed_float16", "mixed_bfloat16"]


@pytest.mark.parametrize("policy", MIXED)
def test_indices_stay_exact_int32_under_a_mixed_policy_and_after_a_reload(policy, tmp_path):
    # An odd cluster count puts the mean centroid on an integer, so every score below
    # is exact in float32. 4097 and 4099 are not representable in float16 or bfloat16.
    k = 4101
    centroids = np.zeros((k, 3), dtype=np.float32)
    centroids[:, 0] = np.arange(k)
    expected = np.array([4099, 4097, 4098, 1], dtype=np.int32)
    x = centroids[expected]
    with _policy(policy):
        layer = EMeansLayer(
            n_clusters=k, alpha0=0.5, total_steps=10, unused_threshold=0.0,
            output_mode="indices", centroid_initializer="zeros",
        )
        inputs = keras.Input(shape=(3,), dtype="float32")
        model = keras.Model(inputs, layer(inputs))
        layer.reset_centroids(centroids)
        assert layer.compute_dtype == policy.replace("mixed_", "")
        assert layer.variable_dtype == "float32"
        assert keras.backend.standardize_dtype(model.output.dtype) == "int32"
        got = model.predict(x, verbose=0)
        assert got.dtype == np.int32
        np.testing.assert_array_equal(got, expected)
        path = str(tmp_path / "codes.keras")
        model.save(path)

    loaded = keras.models.load_model(path)
    restored = _find_emeans(loaded)
    assert restored.compute_dtype == policy.replace("mixed_", "")
    assert keras.backend.standardize_dtype(loaded.output.dtype) == "int32"
    got = loaded.predict(x, verbose=0)
    assert got.dtype == np.int32
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("policy", MIXED)
def test_a_value_of_70000_reaches_the_statistics_unrounded(policy):
    # 70000 is inf in float16 and 70144 in bfloat16.
    x = np.full((4, 3), 70000.0, dtype=np.float32)
    with _policy(policy):
        layer = _make(np.zeros((1, 3)), alpha0=1.0, unused_threshold=0.0)
        layer.begin_closing_pass()
        _train(layer, x)
    np.testing.assert_array_equal(_numpy(layer.pass_sums), np.full((1, 3), 280000.0))
    np.testing.assert_array_equal(_numpy(layer.centroids), x[:1])


@pytest.mark.parametrize("policy", MIXED)
def test_the_float_outputs_are_cast_to_the_compute_dtype(policy):
    with _policy(policy):
        for mode in ("assignments", "mixture"):
            layer = _make(DEAD_CENTROIDS, output_mode=mode)
            output = layer(DEAD_BATCH)
            assert keras.backend.standardize_dtype(output.dtype) == policy.replace("mixed_", "")


@pytest.mark.parametrize("policy", ["float16", "bfloat16"])
def test_a_pure_16_bit_policy_is_refused_by_name(policy):
    with _policy(policy):
        layer = EMeansLayer(n_clusters=3, alpha0=0.5, total_steps=10)
        with pytest.raises(ValueError, match=f"got {policy} from dtype policy '{policy}'"):
            layer.build((None, 4))


@pytest.mark.parametrize("policy", MIXED)
def test_autocast_true_is_refused_under_a_mixed_policy(policy):
    with _policy(policy):
        with pytest.raises(ValueError, match="autocast must be False"):
            EMeansLayer(n_clusters=3, alpha0=0.5, total_steps=10, autocast=True)


def test_float64_keeps_the_state_and_the_statistics_in_float64(tmp_path):
    # 1 + 2^-40 rounds to 1 in float32, anywhere on the way.
    value = 1.0 + 2.0 ** -40
    with _policy("float64"):
        layer = EMeansLayer(
            n_clusters=1, alpha0=1.0, total_steps=10, unused_threshold=0.0,
            output_mode="mixture", centroid_initializer="zeros",
        )
        inputs = keras.Input(shape=(3,), dtype="float64")
        model = keras.Model(inputs, layer(inputs))
        layer.begin_closing_pass()
        output = layer(tf.fill((4, 3), tf.constant(value, tf.float64)), training=True)
        assert keras.backend.standardize_dtype(output.dtype) == "float64"
        for name in ("centroids", "usage", "pass_sums"):
            assert _numpy(getattr(layer, name)).dtype == np.float64, name
        np.testing.assert_array_equal(_numpy(layer.pass_sums), np.full((1, 3), 4 * value))
        layer.finalize()
        np.testing.assert_array_equal(_numpy(layer.centroids), np.full((1, 3), value))
        path = str(tmp_path / "float64.keras")
        model.save(path)
    restored = _find_emeans(keras.models.load_model(path))
    assert _numpy(restored.centroids).dtype == np.float64
    np.testing.assert_array_equal(_numpy(restored.centroids), np.full((1, 3), value))


def test_float64_revives_a_dead_cluster():
    with _policy("float64"):
        layer = _make(DEAD_CENTROIDS)
        for _ in range(5):
            _train(layer, DEAD_BATCH)
        assert _numpy(layer.centroids).dtype == np.float64
        assert _is_next_to_a_donor(_numpy(layer.centroids)[2])
        assert _rng_state(layer)[1] == 1


# ---------------------------------------------------------------------
# eager, graph, XLA and fit
# ---------------------------------------------------------------------


def _traced_update(layer, mode):
    def step(t):
        return layer(t, training=True)

    if mode == "eager":
        return step
    return tf.function(
        step,
        jit_compile=mode == "xla",
        input_signature=[tf.TensorSpec([None, layer.feature_dims], tf.float32)],
    )


@pytest.mark.parametrize("spherical", [False, True], ids=["euclidean", "spherical"])
def test_eager_graph_and_xla_agree_with_revival_off(spherical):
    rng = np.random.RandomState(11)
    k, d, steps, alpha0 = 6, 8, 12, 0.6
    anchors = np.eye(k, d, dtype=np.float32) * 6.0
    init = anchors + rng.normal(scale=0.3, size=(k, d)).astype(np.float32)
    if spherical:
        init = oracle.normalize_into(init, "float32")
    batches = []
    for _ in range(steps):
        rows = anchors[rng.randint(0, k, size=48)] + rng.normal(scale=0.3, size=(48, d))
        if spherical:
            rows = oracle.normalize_into(rows)
        batches.append(rows.astype(np.float32))

    def reference(dtype):
        c = init.astype(dtype)
        n = np.full(k, 2.0 ** -16, dtype=dtype)
        for step, rows in enumerate(batches):
            readout = oracle.normalize_into(c, dtype) if spherical else c
            labels = oracle.assign(rows, readout, spherical, dtype)[1]
            sums, counts = oracle.batch_statistics(rows, labels, k, dtype)
            alpha = oracle.scheduled_alpha(alpha0, step, steps)
            c, n = oracle.apply_statistics(c, n, sums, counts, alpha, dtype)
        return {"centroids": c, "usage": n}

    ref64, ref32 = reference("float64"), reference("float32")
    gap = {
        name: float(np.max(np.abs(ref32[name].astype(np.float64) - ref64[name])))
        for name in ref64
    }

    labels, state = {}, {}
    for mode in ("eager", "graph", "xla"):
        layer = _make(
            init, alpha0=alpha0, total_steps=steps, unused_threshold=0.0,
            spherical=spherical, assignment_block=4, output_mode="indices",
        )
        step = _traced_update(layer, mode)
        labels[mode] = np.stack([_numpy(step(tf.constant(rows))) for rows in batches])
        state[mode] = _snapshot(layer)

    for mode in ("graph", "xla"):
        np.testing.assert_array_equal(labels[mode], labels["eager"], err_msg=mode)
        for name in ("step", "pass_sums", "pass_counts", "closing_active", "rng"):
            np.testing.assert_array_equal(
                state[mode][name], state["eager"][name], err_msg=f"{mode}/{name}"
            )
        for name, g in gap.items():
            assert g > 0
            print(f"g[{mode}/{name}/spherical={spherical}] = {g:.3e}")
            np.testing.assert_allclose(
                state[mode][name], state["eager"][name], rtol=0, atol=10 * g,
                err_msg=f"{mode}/{name}",
            )


@pytest.mark.parametrize("mode", ["graph", "xla"])
def test_revival_in_a_compiled_update_has_the_eager_structure(mode):
    # XLA draws other numbers from the same state, so the donor is not compared.
    layer = _make(DEAD_CENTROIDS)
    step = _traced_update(layer, mode)
    for _ in range(4):
        step(tf.constant(DEAD_BATCH))
    np.testing.assert_array_equal(_numpy(layer.centroids)[2], DEAD_CENTROIDS[2])
    np.testing.assert_array_equal(_rng_state(layer), [7, 0])
    step(tf.constant(DEAD_BATCH))
    state = _snapshot(layer)
    assert state["step"] == 5
    np.testing.assert_array_equal(state["rng"], [7, 1])
    assert _is_next_to_a_donor(state["centroids"][2])
    assert np.isfinite(state["centroids"]).all()
    assert (state["usage"] > 0.3 * state["usage"].max()).all()


def test_fit_counts_every_training_batch():
    # The loss reads only the dense head, which does not pass through the layer.
    rng = np.random.RandomState(0)
    x = rng.normal(size=(70, 4)).astype(np.float32)
    x_val = rng.normal(size=(20, 4)).astype(np.float32)
    inputs = keras.Input(shape=(4,))
    layer = EMeansLayer(n_clusters=3, alpha0=0.5, total_steps=40, random_seed=7)
    head = keras.layers.Dense(1, kernel_initializer="ones")
    model = keras.Model(inputs, {"head": head(inputs), "codes": layer(inputs)})
    model.compile(optimizer=keras.optimizers.SGD(0.05), loss={"head": "mse"})
    assert int(_numpy(layer.step)) == 0
    model.fit(
        x, {"head": x[:, :1]}, batch_size=16, epochs=2, verbose=0, shuffle=False,
        validation_data=(x_val, {"head": x_val[:, :1]}),
    )
    # 70 rows in batches of 16 are 5 batches, the last of 6 rows. Validation adds none.
    assert int(_numpy(layer.step)) == 10
    assert not np.array_equal(_numpy(head.kernel), np.ones((4, 1), dtype=np.float32))
