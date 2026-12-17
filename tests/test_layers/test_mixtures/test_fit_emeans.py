"""Tests for the e-means recipe functions and for ``fit_emeans``.

The recipe values are derived here from the scaling laws of the port target, written
out beside each expectation. The fitter is compared end to end, with revival off,
against ``emeans_oracle.train``, which draws the same initial rows and permutations
and imports nothing from the implementation.
"""

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from dl_techniques.layers.mixtures import emeans_ops
from dl_techniques.layers.mixtures.emeans import EMeansLayer, fit_emeans
from dl_techniques.layers.mixtures.emeans_ops import resolve_emeans_recipe

from . import emeans_oracle as oracle

pytestmark = pytest.mark.usefixtures("tf32_disabled")


def _blobs(n, k, d, spread=10.0, seed=0):
    """``n`` float32 rows around ``k`` unit-variance Gaussian blobs."""
    rng = np.random.RandomState(seed)
    centres = rng.normal(0.0, spread, size=(k, d))
    return (centres[np.arange(n) % k] + rng.normal(size=(n, d))).astype(np.float32)


def _centroids(layer):
    return layer.centroids.numpy()


# ---------------------------------------------------------------------
# the laws
# ---------------------------------------------------------------------


def _batch_law(coefficient, n, k, t):
    # B = C_B * k^0.134749 * n^0.876473 * T^0.813344, before rounding and caps
    return coefficient * k ** 0.134749 * n ** 0.876473 * t ** 0.813344


def _alpha_law(n, k, t, b):
    # alpha0 = 0.8244 * k^-0.4617 * B^0.9003 * n^-0.4498 * T^-0.1057, before the clamp
    return 0.8244 * k ** -0.4617 * b ** 0.9003 * n ** -0.4498 * t ** -0.1057


@pytest.mark.parametrize("value,expected", [
    (0.3, 1),     # at or below 1
    (1, 1),
    (2.8, 2),     # 2.8 / 2 = 1.400 < 4 / 2.8 = 1.429
    (2.9, 4),     # 2.9 / 2 = 1.450 > 4 / 2.9 = 1.379
    (3, 4),       # nearest by ratio, not by difference: 3 is as far from 2 as from 4
    (64, 64),
    (500, 512),   # 500 / 256 = 1.95 > 512 / 500 = 1.02
    (700, 512),   # 700 / 512 = 1.367 < 1024 / 700 = 1.463
])
def test_round_power_of_two(value, expected):
    assert emeans_ops.round_power_of_two(value) == expected


def test_the_throughput_recipe_matches_the_laws():
    n, k, t = 100_000, 100, 3
    assert 2048 < _batch_law(0.035134, n, k, t) < 4096
    assert 4096 / _batch_law(0.035134, n, k, t) < _batch_law(0.035134, n, k, t) / 2048
    recipe = resolve_emeans_recipe(n, k, d=64, nepochs=t)
    assert recipe == {
        "batch_size": 4096,
        "alpha0": pytest.approx(_alpha_law(n, k, t, 4096), rel=1e-12),
        "alpha0_source": "step_law",
        "batch_law": "throughput",
        "batch_law_reason": "d > 16",
        "steps_per_pass": 25,               # ceil(100000 / 4096)
        "epoch_rows": [n, n, n],
        "epoch_steps": [25, 25, 25],
        "total_steps": 75,
        "unused_threshold": 0.1,
    }


def test_the_quality_recipe_matches_the_laws():
    n, k, t = 100_000, 100, 3
    assert 256 < _batch_law(0.00439175, n, k, t) < 512
    assert 512 / _batch_law(0.00439175, n, k, t) < _batch_law(0.00439175, n, k, t) / 256
    recipe = resolve_emeans_recipe(n, k, d=8, nepochs=t)
    assert recipe == {
        "batch_size": 512,
        "alpha0": pytest.approx(_alpha_law(n, k, t, 512), rel=1e-12),
        "alpha0_source": "step_law",
        "batch_law": "quality",
        "batch_law_reason": "d <= 16",
        "steps_per_pass": 196,              # ceil(100000 / 512)
        "epoch_rows": [n, n, n],
        "epoch_steps": [196, 196, 196],
        "total_steps": 588,
        "unused_threshold": 0.1,
    }


def test_the_throughput_cap_is_a_power_of_two():
    n, k, t = 1000, 10, 100
    assert emeans_ops.round_power_of_two(_batch_law(0.035134, n, k, t)) == 1024
    # cap = round_pow2(n / 2) = round_pow2(500) = 512, which is above n // 2
    recipe = resolve_emeans_recipe(n, k, d=8, nepochs=t, batch_law="throughput")
    assert recipe["batch_size"] == 512
    assert recipe["batch_law_reason"] == "requested"


def test_the_quality_cap_is_half_the_rows():
    n, k, t = 1000, 10, 1000
    assert emeans_ops.round_power_of_two(_batch_law(0.00439175, n, k, t)) == 512
    # cap = n // 2 = 500, not a power of two
    recipe = resolve_emeans_recipe(n, k, d=64, nepochs=t, batch_law="quality")
    assert recipe["batch_size"] == 500


@pytest.mark.parametrize("d,law", [(16, "quality"), (17, "throughput")])
def test_auto_switches_law_above_16_dimensions(d, law):
    assert resolve_emeans_recipe(10_000, 10, d=d)["batch_law"] == law


@pytest.mark.parametrize("n,k,t,b,expected", [
    (10 ** 9, 10_000, 5, 1, 1e-4),   # the law gives about 1e-6: clamped up
    (1000, 2, 1, 1000, 1.0),         # the law gives about 12: clamped down
])
def test_the_step_law_is_clamped(n, k, t, b, expected):
    raw = _alpha_law(n, k, t, b)
    assert raw < 1e-4 or raw > 1.0
    assert emeans_ops.step_law(n, k, t, b) == expected


@pytest.mark.parametrize("n,t,expected", [
    (5, 1, [5]),
    (5, 3, [5, 5, 5]),
    (5, 2.5, [5, 2, 5]),    # round(0.5 * 5) = round(2.5) = 2, ties to even
    (7, 2.5, [7, 4, 7]),    # round(0.5 * 7) = round(3.5) = 4, ties to even
    (5, 0.4, [2]),          # below one epoch the prefix is the whole run
    (1000, 0.4, [400]),
    (1000, 1.0004, [1000]),  # a fractional part that rounds to 0 rows adds no epoch
])
def test_epoch_rows(n, t, expected):
    assert emeans_ops.epoch_rows(n, t) == expected


@pytest.mark.parametrize("seed,epoch,expected", [
    (1234, 2, 1_234_003_704),   # 1234 * 1000003 + 2, below 2^32
    (5000, 0, 705_047_704),     # 5000 * 1000003 - 2^32
])
def test_epoch_seed(seed, epoch, expected):
    assert emeans_ops.epoch_seed(seed, epoch) == expected


@pytest.mark.parametrize("d,given,expected", [(2, None, 0.0), (3, None, 0.1), (2, 0.25, 0.25)])
def test_the_recipe_resolves_the_revival_threshold(d, given, expected):
    recipe = resolve_emeans_recipe(1000, 5, d=d, unused_threshold=given)
    assert recipe["unused_threshold"] == expected


def test_a_given_alpha0_is_kept():
    recipe = resolve_emeans_recipe(1000, 5, d=8, alpha0=0.3)
    assert (recipe["alpha0"], recipe["alpha0_source"]) == (0.3, "given")


# ---------------------------------------------------------------------
# reference subtleties of the recipe
# ---------------------------------------------------------------------


def test_total_steps_counts_remainder_batches():
    # 1000 rows in batches of 300 are 4 updates (the last has 100 rows), not 3.
    recipe = resolve_emeans_recipe(1000, 10, d=8, nepochs=2, batch_size=300)
    assert recipe["steps_per_pass"] == 4
    assert recipe["epoch_steps"] == [4, 4]
    assert recipe["total_steps"] == 8
    # nepochs=2.5 inserts a 500-row epoch of 2 updates before the closing pass.
    fractional = resolve_emeans_recipe(1000, 10, d=8, nepochs=2.5, batch_size=300)
    assert fractional["epoch_steps"] == [4, 2, 4]
    assert fractional["total_steps"] == 10

    # The fitted layer's schedule spans exactly the updates the run applied,
    # the closing pass included.
    layer, _, info = fit_emeans(
        _blobs(1000, 10, 4), 10, nepochs=2, batch_size=300, unused_threshold=0
    )
    assert layer.total_steps == 8
    assert int(layer.step.numpy()) == 8


def test_subsampling_feeds_the_laws_the_kept_row_count():
    x = _blobs(40_000, 5, 4)
    kept = resolve_emeans_recipe(1000, 5, d=4, nepochs=2)
    full = resolve_emeans_recipe(40_000, 5, d=4, nepochs=2)
    assert kept["batch_size"] != full["batch_size"]
    assert kept["alpha0"] != full["alpha0"]

    layer, _, info = fit_emeans(x, 5, nepochs=2, max_points_per_centroid=200)
    assert info["recipe"] == kept
    assert layer.alpha0 == kept["alpha0"]
    assert int(layer.step.numpy()) == kept["total_steps"]


def test_an_explicit_batch_size_is_used_as_given():
    n, k, t = 100_000, 1000, 3
    recipe = resolve_emeans_recipe(n, k, d=8, nepochs=t, batch_size=777)
    assert recipe["batch_size"] == 777          # no power-of-two rounding
    assert (recipe["batch_law"], recipe["batch_law_reason"]) == (None, None)
    assert recipe["alpha0_source"] == "step_law"
    assert 1e-4 < _alpha_law(n, k, t, 777) < 1.0    # unclamped, so the law is visible
    assert recipe["alpha0"] == pytest.approx(_alpha_law(n, k, t, 777), rel=1e-12)

    # no cap at n / 2; only a batch larger than the data is cut, to n
    assert resolve_emeans_recipe(n, k, d=8, batch_size=60_001)["batch_size"] == 60_001
    assert resolve_emeans_recipe(n, k, d=8, batch_size=n + 5)["batch_size"] == n

    layer, _, info = fit_emeans(
        _blobs(500, 5, 4), 5, nepochs=1, batch_size=333, unused_threshold=0
    )
    assert info["recipe"]["batch_size"] == 333
    assert int(layer.step.numpy()) == 2


@pytest.mark.parametrize("n,k,kwargs,message", [
    (5, 8, {}, r"n=5 and k=8"),
    (100, 4, {"nepochs": 0.004}, r"nepochs=0\.004 over n=100 rows rounds to epoch_rows=\[0\]"),
    (100, 4, {"batch_law": "fastest"}, r"got 'fastest'"),
    (100, 4, {"batch_law": "fastest", "batch_size": 10}, r"got 'fastest'"),
], ids=["fewer_rows_than_clusters", "no_update", "unknown_law", "unknown_law_with_a_batch"])
def test_degenerate_recipes_are_refused(n, k, kwargs, message):
    with pytest.raises(ValueError, match=message):
        resolve_emeans_recipe(n, k, d=3, **kwargs)
    with pytest.raises(ValueError, match=message):
        fit_emeans(_blobs(n, 2, 3), k, **kwargs)


@pytest.mark.parametrize("kwargs,message", [
    ({"nepochs": 0}, "nepochs"),
    ({"nepochs": float("nan")}, "nepochs"),
    ({"batch_size": 0}, "batch_size"),
    ({"batch_size": 12.5}, "batch_size"),
    ({"alpha0": 0.0}, "alpha0"),
    ({"alpha0": 1.5}, "alpha0"),
    ({"unused_threshold": -0.1}, "unused_threshold"),
    ({"max_points_per_centroid": 0}, "max_points_per_centroid"),
    ({"seed": -1}, "seed"),
    ({"seed": 2 ** 32}, "seed"),
    ({"seed": 1.0}, "seed"),
    ({"spherical": "yes"}, "spherical"),
    ({"assignment_block": 0}, "assignment_block"),
])
def test_an_invalid_argument_is_refused_by_name(kwargs, message):
    with pytest.raises(ValueError, match=message):
        fit_emeans(_blobs(100, 4, 3), 4, **kwargs)


@pytest.mark.parametrize("shape", [(100,), (10, 5, 2)])
def test_an_input_that_is_not_a_matrix_is_refused(shape):
    with pytest.raises(ValueError, match=r"x must have shape \(n, d\)"):
        fit_emeans(np.zeros(shape, dtype=np.float32), 4)


# ---------------------------------------------------------------------
# the fitter against the oracle
# ---------------------------------------------------------------------


@pytest.mark.parametrize("n,k,d,kwargs", [
    (600, 12, 5, {"nepochs": 3}),
    (1500, 9, 24, {"nepochs": 2}),
    (803, 10, 6, {"nepochs": 2.5, "batch_size": 97}),
    (900, 8, 6, {"nepochs": 0.4, "batch_size": 50}),
    # At this batch size the step law gives about 0.46, so the given 1.0 is visible.
    (700, 7, 4, {"nepochs": 2, "batch_size": 40, "alpha0": 1.0}),
    (640, 6, 8, {"nepochs": 2, "batch_size": 90, "spherical": True}),
], ids=[
    "quality_law", "throughput_law", "fractional_with_remainders", "below_one_epoch",
    "alpha0_one", "spherical",
])
def test_a_fit_without_revival_matches_the_oracle_end_to_end(n, k, d, kwargs):
    x = _blobs(n, k, d, spread=4.0, seed=3)
    if kwargs.get("spherical"):
        x = oracle.normalize_into(x, "float32")
    want = oracle.train(x, k, seed=11, dtype="float64", **kwargs)
    low = oracle.train(x, k, seed=11, dtype="float32", **kwargs)

    layer, labels, info = fit_emeans(x, k, seed=11, unused_threshold=0, **kwargs)

    visited = want["labels"] >= 0
    bound = 10 * np.abs(low["distance"] - want["distance"])[visited].max()
    assert bound > 0
    clear = visited & (want["gap"] > bound)
    assert clear.sum() >= 0.95 * visited.sum()
    assert labels.dtype == np.int64 and labels.shape == (n,)
    np.testing.assert_array_equal(labels[~visited], -1)
    np.testing.assert_array_equal(labels[clear], want["labels"][clear])

    g = np.abs(low["centroids"].astype(np.float64) - want["centroids"]).max()
    assert g > 0
    difference = np.abs(_centroids(layer).astype(np.float64) - want["centroids"]).max()
    print(f"g={g:.3e} difference={difference:.3e}")
    assert difference <= 10 * g

    # The objective is reported only. The ops score in the matmul form, whose float32
    # error scales with the squared norm of a row, so the bound is derived from that.
    scale = 4 * float((x.astype(np.float64) ** 2).sum(axis=1).max())
    tolerance = 8 * np.finfo(np.float32).eps * (d + 2) * scale * n
    np.testing.assert_allclose(info["objective"], want["objective"], rtol=0, atol=tolerance)


@pytest.mark.parametrize("spherical", [False, True], ids=["euclidean", "spherical"])
def test_the_closing_mean_is_the_mean_of_the_last_pass_rows(spherical):
    k = 12
    x = _blobs(1200, k, 6, spread=3.0, seed=5)
    if spherical:
        x = oracle.normalize_into(x, "float32")
    layer, labels, _ = fit_emeans(
        x, k, nepochs=2, batch_size=128, unused_threshold=0, spherical=spherical, seed=2
    )
    assert labels.min() >= 0

    means = {}
    for dtype in ("float64", "float32"):
        sums, counts = oracle.batch_statistics(x, labels, k, dtype)
        closing = oracle.spherical_closing if spherical else oracle.finalize
        means[dtype] = closing(np.zeros_like(sums), sums, counts, dtype)
    hit = np.bincount(labels, minlength=k) > 0
    assert hit.sum() >= k // 2
    g = np.abs(means["float32"].astype(np.float64) - means["float64"])[hit].max()
    assert g > 0
    np.testing.assert_allclose(
        _centroids(layer)[hit], means["float64"][hit], rtol=0, atol=10 * g
    )
    assert int(layer.closing_active.numpy()) == 0


def test_with_as_many_rows_as_clusters_the_rows_are_the_initial_centroids(monkeypatch):
    seen = []
    original = EMeansLayer.reset_centroids

    def spy(self, new_centroids):
        seen.append(np.array(new_centroids))
        return original(self, new_centroids)

    monkeypatch.setattr(EMeansLayer, "reset_centroids", spy)
    x = _blobs(7, 7, 3)
    fit_emeans(x, 7, nepochs=1, unused_threshold=0)
    np.testing.assert_array_equal(seen[0], x)


# ---------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------


def test_the_same_seed_gives_bitwise_equal_runs_with_revival():
    x = _blobs(2000, 4, 4, seed=1)
    kwargs = dict(k=40, nepochs=3, batch_size=50, alpha0=0.5, seed=9)
    first, first_labels, first_info = fit_emeans(x, **kwargs)
    second, second_labels, second_info = fit_emeans(x, **kwargs)

    state = first.seed_generator.state.numpy()
    assert state[0] == 9 and state[1] > 0, "no split happened: revival is not exercised"
    np.testing.assert_array_equal(second.seed_generator.state.numpy(), state)
    np.testing.assert_array_equal(_centroids(second), _centroids(first))
    np.testing.assert_array_equal(second_labels, first_labels)
    np.testing.assert_array_equal(second_info["objective"], first_info["objective"])


def test_rows_left_out_by_the_cap_get_label_minus_one():
    n, k, per = 1000, 10, 30
    layer, labels, _ = fit_emeans(
        _blobs(n, k, 4), k, nepochs=1, max_points_per_centroid=per, seed=21
    )
    assert int((labels == -1).sum()) == n - per * k
    kept = np.sort(
        np.random.default_rng(21).choice(n, per * k, replace=False, shuffle=False)
    )
    np.testing.assert_array_equal(np.flatnonzero(labels >= 0), kept)


def test_the_cap_does_nothing_when_the_data_is_small_enough():
    _, labels, _ = fit_emeans(_blobs(300, 10, 4), 10, nepochs=1, max_points_per_centroid=30)
    assert labels.min() >= 0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "minus_inf"])
def test_non_finite_input_is_refused_before_the_first_update(value, monkeypatch):
    updates = []
    real = EMeansLayer._assign_and_update

    def spy(self, flat, factor, readout=None):
        updates.append(1)
        return real(self, flat, factor, readout)

    monkeypatch.setattr(EMeansLayer, "_assign_and_update", spy)
    x = _blobs(500, 5, 4)
    x[123, 2] = value
    with pytest.raises(ValueError, match="1 of the 500 training rows contain NaN or infinite"):
        fit_emeans(x, 5, nepochs=1)
    assert updates == []


def test_non_finite_values_in_rows_left_out_by_the_cap_are_not_read():
    x = _blobs(500, 5, 4)
    keep = np.random.default_rng(1234).choice(500, 250, replace=False, shuffle=False)
    dropped = np.setdiff1d(np.arange(500), keep)
    dirty = x.copy()
    dirty[dropped] = np.nan
    clean_fit = fit_emeans(x, 5, nepochs=1, max_points_per_centroid=50)
    dirty_fit = fit_emeans(dirty, 5, nepochs=1, max_points_per_centroid=50)
    np.testing.assert_array_equal(_centroids(dirty_fit[0]), _centroids(clean_fit[0]))
    np.testing.assert_array_equal(dirty_fit[1], clean_fit[1])


@pytest.mark.parametrize("container", [tf.constant, pd.DataFrame])
def test_a_non_array_input_is_subsampled_like_an_array(container):
    x = _blobs(500, 5, 4)
    array_fit = fit_emeans(x, 5, nepochs=1, max_points_per_centroid=50)
    other_fit = fit_emeans(container(x), 5, nepochs=1, max_points_per_centroid=50)
    assert (array_fit[1] == -1).sum() == 250, "the cap does not bind"
    np.testing.assert_array_equal(_centroids(other_fit[0]), _centroids(array_fit[0]))
    np.testing.assert_array_equal(other_fit[1], array_fit[1])


class _LazyRows:
    """An array on disk in miniature: has a shape, reads by index array, never whole."""

    def __init__(self, data):
        self._data = data
        self.shape = data.shape
        self.rows_read = []

    def __getitem__(self, index):
        selected = self._data[index]
        self.rows_read.append(len(selected))
        return selected

    def __array__(self, dtype=None, copy=None):
        raise AssertionError("the whole lazy array was read")


def test_a_lazy_input_is_read_only_at_the_kept_rows():
    x = _blobs(500, 5, 4)
    lazy = _LazyRows(x)
    array_fit = fit_emeans(x, 5, nepochs=1, max_points_per_centroid=50)
    lazy_fit = fit_emeans(lazy, 5, nepochs=1, max_points_per_centroid=50)
    assert lazy.rows_read == [250]
    np.testing.assert_array_equal(_centroids(lazy_fit[0]), _centroids(array_fit[0]))
    np.testing.assert_array_equal(lazy_fit[1], array_fit[1])


def test_the_update_is_traced_once_over_all_batches(monkeypatch):
    bodies = []
    original = EMeansLayer._assign_and_update

    def spy(self, flat, factor, readout=None):
        bodies.append(tf.executing_eagerly())
        return original(self, flat, factor, readout)

    monkeypatch.setattr(EMeansLayer, "_assign_and_update", spy)
    # Batches of 300, 300, 300 and a remainder of 100, twice, plus a 500-row epoch.
    layer, _, info = fit_emeans(_blobs(1000, 10, 4), 10, nepochs=2.5, batch_size=300)
    assert info["recipe"]["epoch_steps"] == [4, 2, 4]
    assert int(layer.step.numpy()) == 10
    assert bodies == [False], "the python body runs once per trace"


def test_the_fitted_layer_labels_rows_by_nearest_centroid():
    x = _blobs(800, 8, 5, seed=4)
    layer, _, _ = fit_emeans(x, 8, nepochs=2, unused_threshold=0)
    predicted = np.asarray(layer(x))
    assert predicted.dtype == np.int32
    _, _, table = oracle.assign(x, _centroids(layer))
    chosen = table[np.arange(len(x)), predicted]
    scale = float((x.astype(np.float64) ** 2).sum(axis=1).max())
    assert np.all(chosen - table.min(axis=1) <= 64 * np.finfo(np.float32).eps * scale)


# ---------------------------------------------------------------------
# integration quality
# ---------------------------------------------------------------------


def _quantization_loss(x, centroids):
    """Mean over the rows of the squared distance to the nearest centroid, float64."""
    rows = x.astype(np.float64)
    best = np.full(len(rows), np.inf)
    for centre in np.asarray(centroids, dtype=np.float64):
        best = np.minimum(best, ((rows - centre) ** 2).sum(axis=1))
    return float(best.mean())


@pytest.mark.integration
def test_emeans_reaches_lloyd25_on_a_synthetic_mixture():
    """e-means at 3 epochs is no worse than Lloyd's k-means at 25 iterations.

    The dataset, the seeds, the loss and the bar (mean Lloyd loss plus two sample
    standard deviations over the seeds) were fixed before e-means was first run on
    this data. Both methods start from the same ``k`` rows. The bar is wide, because
    Lloyd from random rows ends in different local minima: this guards against a
    broken fitter, it is not evidence that e-means beats Lloyd.
    """
    sklearn_cluster = pytest.importorskip("sklearn.cluster")
    n, k, d = 20_000, 50, 8
    rng = np.random.RandomState(0)
    centres = rng.normal(0.0, 10.0, size=(k, d))
    x = (centres[np.arange(n) % k] + rng.normal(0.0, 1.0, size=(n, d))).astype(np.float32)

    lloyd, emeans = [], []
    for seed in range(5):
        init = x[np.random.RandomState(seed).permutation(n)[:k]]
        model = sklearn_cluster.KMeans(
            n_clusters=k, init=init, n_init=1, max_iter=25, tol=0, algorithm="lloyd"
        ).fit(x)
        lloyd.append(_quantization_loss(x, model.cluster_centers_))
        layer, _, _ = fit_emeans(x, k, nepochs=3, seed=seed)
        emeans.append(_quantization_loss(x, _centroids(layer)))

    bar = np.mean(lloyd) + 2 * np.std(lloyd, ddof=1)
    print(f"lloyd={lloyd} emeans={emeans} bar={bar}")
    assert np.mean(emeans) <= bar
