"""Tests for ``dl_techniques.utils.alignment``.

The package used to fail at import (``keras.ops.Tensor`` does not exist in
Keras 3), so nothing here could ever have run before.
"""

import keras
import numpy as np
import pytest

from dl_techniques.utils.alignment import Alignment, AlignmentMetrics
from dl_techniques.utils.alignment import metrics as alignment_metrics
from dl_techniques.utils.alignment import utils as alignment_utils


@pytest.fixture
def feats():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((24, 12)).astype("float32")
    b = (a @ rng.standard_normal((12, 7)) + 0.1 * rng.standard_normal((24, 7))).astype("float32")
    return a, b


KWARGS = {
    "cycle_knn": {"topk": 3},
    "mutual_knn": {"topk": 3},
    "lcs_knn": {"topk": 3},
    "edit_distance_knn": {"topk": 3},
}


@pytest.mark.parametrize("metric", AlignmentMetrics.SUPPORTED_METRICS)
def test_every_metric_runs_and_is_finite(feats, metric):
    a, b = feats
    score = AlignmentMetrics.measure(metric, a, b, **KWARGS.get(metric, {}))
    assert np.isfinite(score)


def test_cknna_distance_agnostic_is_a_scalar_in_unit_range(feats):
    a, b = feats
    score = AlignmentMetrics.cknna(a, b, topk=5, distance_agnostic=True)
    assert 0.0 <= score <= 1.0 + 1e-5
    assert AlignmentMetrics.cknna(a, a, topk=5, distance_agnostic=True) == pytest.approx(1.0, abs=1e-4)


def test_svcca_with_fewer_features_than_cca_dim():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((30, 3)).astype("float32")
    b = rng.standard_normal((30, 4)).astype("float32")
    assert np.isfinite(AlignmentMetrics.svcca(a, b, cca_dim=10))


def test_svcca_is_deterministic(feats):
    a, b = feats
    assert AlignmentMetrics.svcca(a, b) == AlignmentMetrics.svcca(a, b)


@pytest.mark.parametrize("n", [2, 3])
def test_unbiased_cka_refuses_fewer_than_four_samples(n):
    x = np.random.default_rng(2).standard_normal((n, 5)).astype("float32")
    with pytest.raises(ValueError, match="at least 4 samples"):
        AlignmentMetrics.unbiased_cka(x, x)


def test_cka_never_returns_nan_when_the_unbiased_product_is_negative(monkeypatch):
    monkeypatch.setattr(alignment_metrics, "_hsic_unbiased",
                        lambda k, l: keras.ops.convert_to_tensor(-1.0 if k is not l else 1.0))
    x = np.eye(6, dtype="float32")
    assert not np.isnan(AlignmentMetrics.cka(x, x, unbiased=True))


@pytest.mark.parametrize("exact", [True, False])
def test_remove_outliers_clips_to_the_quantile(exact):
    x = np.concatenate([np.ones((10, 9)), np.full((10, 1), 100.0)], axis=1).astype("float32")
    out = keras.ops.convert_to_numpy(alignment_metrics.remove_outliers(x, q=0.8, exact=exact))
    assert out.shape == x.shape
    assert out.max() < 100.0
    assert out.max() >= 1.0


def test_remove_outliers_does_not_need_tensorflow_probability():
    source = open(alignment_metrics.__file__, encoding="utf-8").read()
    assert "tensorflow_probability" not in source
    assert "tf." not in source


def test_multi_layer_reference_features_of_different_widths(feats):
    a, _ = feats
    rng = np.random.default_rng(3)
    layers = [a, rng.standard_normal((24, 7)).astype("float32")]
    other = [rng.standard_normal((24, 5)).astype("float32"), a]
    scorer = Alignment(reference_features=[layers], metric="mutual_knn", topk=3)
    score, (ref_layer, feat_layer) = scorer.score(other)
    assert np.isfinite(score)
    assert (ref_layer, feat_layer) == (0, 1)  # layer 0 of the reference IS feature layer 1
    pairwise, _ = scorer.compute_pairwise_alignment(layers, other)
    assert np.isfinite(pairwise)


def test_set_reference_features_accepts_layer_lists(feats):
    a, b = feats
    scorer = Alignment(metric="mutual_knn", topk=3)
    scorer.set_reference_features([[a, b]])
    assert isinstance(scorer.reference_features[0], list)


def test_from_models_with_layers_of_different_widths():
    def make(width):
        inputs = keras.Input((6,))
        h = keras.layers.Dense(width, name="h")(inputs)
        out = keras.layers.Dense(3, name="out")(h)
        return keras.Model(inputs, out)

    data = np.random.default_rng(4).standard_normal((20, 6)).astype("float32")
    scorer = Alignment.from_models(
        [make(8)], data, layer_names=[["h", "out"]], metric="mutual_knn", topk=3)
    score, _ = scorer.score([data[:, :5], data[:, :4]])
    assert np.isfinite(score)


def test_best_score_keeps_a_negative_maximum(monkeypatch, feats):
    a, b = feats
    monkeypatch.setattr(AlignmentMetrics, "measure", staticmethod(lambda *args, **kw: -0.5))
    scorer = Alignment(reference_features=[a], metric="mutual_knn", topk=3)
    score, _ = scorer.score(b)
    assert score == pytest.approx(-0.5)
    score, _ = alignment_utils.compute_score(a, b, metric="mutual_knn", topk=3)
    assert score == pytest.approx(-0.5)


def test_save_features_to_a_bare_filename(tmp_path, monkeypatch, feats):
    a, _ = feats
    monkeypatch.chdir(tmp_path)
    alignment_utils.save_features(a, "features.npz")
    loaded = alignment_utils.load_features("features.npz")
    np.testing.assert_allclose(keras.ops.convert_to_numpy(loaded), a)
