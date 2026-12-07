"""Guards for ``classification.py`` defects found by the 2026-12-03 audit.

Contract these tests pin: ``class_names[i]`` names class id ``i``. Every plugin
sizes its axes to ``max(len(class_names), max_label + 1)`` and passes the matching
``labels=`` to sklearn, so a class absent from one array (or from both) can neither
crash a panel nor shift a tick label.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dl_techniques.visualization import (  # noqa: E402
    ClassificationReportVisualization,
    ClassificationResults,
    ConfusionMatrixVisualization,
    ErrorAnalysisDashboard,
    MultiModelClassification,
    PerClassAnalysis,
    PlotConfig,
    ROCPRCurves,
    VisualizationContext,
    VisualizationManager,
)
from dl_techniques.visualization.classification import _confidence, _positive_scores  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error::UserWarning")


@pytest.fixture(autouse=True)
def _close_all_figures():
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def make(tmp_path):
    def _make(cls):
        return cls(PlotConfig(), VisualizationContext(experiment_name="", output_dir=tmp_path))
    return _make


def _results(n_true_classes=3, names=None, prob=True, n=200, seed=0, model_name="m"):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, n_true_classes, n)
    y_pred = rng.integers(0, n_true_classes, n)
    y_prob = rng.dirichlet(np.ones(n_true_classes), n) if prob else None
    return ClassificationResults(y_true, y_pred, y_prob, names, model_name)


class TestConfusionMatrix:
    def _texts(self, fig):
        return [t.get_text() for t in fig.axes[0].texts]

    def test_pred_and_all_normalisation_give_real_fractions(self, make):
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 1, 1])
        res = ClassificationResults(y_true, y_pred, None, ["a", "b"], "m")
        plugin = make(ConfusionMatrixVisualization)
        by_pred = self._texts(plugin.create_visualization(res, normalize="pred"))
        by_all = self._texts(plugin.create_visualization(res, normalize="all"))
        # cm = [[3, 1], [0, 2]]; column sums 3, 3; total 6.
        assert by_pred[0] == "3\n(100.0%)"
        assert by_pred[1] == "1\n(33.3%)"
        assert by_all[0] == "3\n(50.0%)"

    def test_no_normalisation_shows_counts_only(self, make):
        res = _results(names=["a", "b", "c"])
        texts = self._texts(make(ConfusionMatrixVisualization).create_visualization(res, normalize=None))
        assert all("%" not in t for t in texts)

    def test_an_unknown_mode_is_refused(self, make):
        with pytest.raises(ValueError, match="normalize"):
            make(ConfusionMatrixVisualization).create_visualization(_results(), normalize="rows")

    def test_a_class_missing_from_both_arrays_keeps_its_tick_label(self, make):
        y_true = np.array([0, 1, 3, 3, 0, 1])
        y_pred = np.array([0, 1, 3, 1, 0, 3])
        res = ClassificationResults(y_true, y_pred, None, ["a", "b", "c", "d"], "m")
        fig = make(ConfusionMatrixVisualization).create_visualization(res)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert labels == ["a", "b", "c", "d"]


class TestClassificationReport:
    def test_a_class_absent_from_the_data_does_not_crash(self, make):
        res = ClassificationResults(
            np.array([0, 1, 0, 1]), np.array([0, 1, 0, 1]), None, ["a", "b", "c"], "m")
        fig = make(ClassificationReportVisualization).create_visualization(res)
        assert fig is not None

    def test_the_default_metric_tuple_works(self, make):
        make(ClassificationReportVisualization).create_visualization(_results(names=["a", "b", "c"]))

    def test_a_multi_model_report_shares_one_colour_scale(self, make):
        good = ClassificationResults(np.array([0, 1] * 10), np.array([0, 1] * 10), None, ["a", "b"], "good")
        mid = _results(2, ["a", "b"], prob=False, model_name="mid")
        fig = make(ClassificationReportVisualization).create_visualization(
            MultiModelClassification({"good": good, "mid": mid}))
        limits = {tuple(c.get_clim()) for ax in fig.axes for c in ax.collections
                  if c.get_array() is not None}
        assert len(limits) == 1, limits
        assert limits != {(0.0, 1.0)}, "the scale should come from the data, not a hard-coded 0..1"


class TestRocPr:
    @pytest.mark.parametrize("shape", [(100,), (100, 1), (100, 2)])
    def test_binary_scores_of_every_shape_render(self, make, shape):
        rng = np.random.default_rng(1)
        prob = rng.random(shape)
        res = ClassificationResults(rng.integers(0, 2, 100), rng.integers(0, 2, 100), prob, None, "m")
        make(ROCPRCurves).create_visualization(res)

    def test_thresholds_of_one_model_are_not_applied_to_the_next(self, make):
        rng = np.random.default_rng(2)
        binary_prob = rng.random((100, 2))
        binary_prob /= binary_prob.sum(1, keepdims=True)
        binary = ClassificationResults(rng.integers(0, 2, 100), rng.integers(0, 2, 100), binary_prob, None, "bin")
        multi = _results(3, model_name="multi")
        fig = make(ROCPRCurves).create_visualization(
            MultiModelClassification({"bin": binary, "multi": multi}),
            plot_type="roc", show_thresholds=True)
        # ``roc_curve`` leads with ``np.inf`` (scikit-learn >= 1.3); non-finite
        # thresholds are skipped, so only the binary model's finite thresholds
        # are annotated (the micro-averaged multi model has none).
        assert len(fig.axes[0].texts) == 4, "only the binary curve has thresholds to annotate"

    def test_probability_free_data_is_refused_loudly(self, make):
        with pytest.raises(ValueError, match="y_prob"):
            make(ROCPRCurves).create_visualization(_results(prob=False))

    def test_visualize_writes_no_file_for_probability_free_data(self, tmp_path):
        manager = VisualizationManager("z", output_dir=tmp_path, timestamp="")
        manager.register_template("roc_pr_curves", ROCPRCurves)
        assert manager.visualize(_results(prob=False), plugin_name="roc_pr_curves") is None
        assert not list(tmp_path.rglob("*.png"))


class TestConfidence:
    def test_a_binary_score_is_a_confidence_in_the_predicted_class(self):
        p = np.array([0.1, 0.2, 0.9])
        np.testing.assert_allclose(_confidence(p), [0.9, 0.8, 0.9])
        np.testing.assert_allclose(_confidence(p[:, None]), [0.9, 0.8, 0.9])

    def test_a_probability_matrix_uses_the_row_maximum(self):
        p = np.array([[0.2, 0.8], [0.6, 0.4]])
        np.testing.assert_allclose(_confidence(p), [0.8, 0.6])

    def test_positive_scores_accepts_every_binary_layout(self):
        np.testing.assert_allclose(_positive_scores(np.array([[0.3, 0.7]])), [0.7])
        np.testing.assert_allclose(_positive_scores(np.array([[0.7]])), [0.7])
        np.testing.assert_allclose(_positive_scores(np.array([0.7])), [0.7])


class TestErrorAnalysis:
    @pytest.mark.parametrize("names", [["a", "b", "c"], [str(i) for i in range(9)], None])
    def test_the_dashboard_renders_whatever_the_name_count(self, make, names):
        rng = np.random.default_rng(3)
        res = ClassificationResults(rng.integers(0, 5, 100), rng.integers(0, 5, 100), None, names, "m")
        assert make(ErrorAnalysisDashboard).create_visualization(res) is not None

    def test_the_hotspot_ticks_cover_every_class(self, make):
        rng = np.random.default_rng(3)
        res = ClassificationResults(rng.integers(0, 5, 100), rng.integers(0, 5, 100), None, ["a", "b", "c"], "m")
        plugin = make(ErrorAnalysisDashboard)
        ax = plt.figure().add_subplot()
        plugin._plot_confusion_hotspots(ax, res)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c", "3", "4"]

    def test_the_dashboard_declines_to_embed(self, make):
        assert make(ErrorAnalysisDashboard).supports_ax is False


class TestPerClassMultiModel:
    def test_the_panels_that_show_one_model_name_it(self, make):
        a = _results(3, ["a", "b", "c"], model_name="first")
        b = _results(3, ["a", "b", "c"], seed=5, model_name="second")
        fig = make(PerClassAnalysis).create_visualization(MultiModelClassification({"first": a, "second": b}))
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        assert any("first" in t for t in texts), texts

    def test_per_class_accuracy_keeps_class_names_in_multi_model_mode(self, make):
        a = _results(3, ["a", "b", "c"], model_name="first")
        b = _results(3, ["a", "b", "c"], seed=5, model_name="second")
        fig = make(PerClassAnalysis).create_visualization(MultiModelClassification({"first": a, "second": b}))
        labels = [t.get_text() for t in fig.axes[1].get_xticklabels()]
        assert labels == ["a", "b", "c"]
