"""Guards for ``training_performance.py`` defects found by the 2026-12-03 audit.

Every test pins a behaviour that was MEASURED broken before the fix (see the plan's
claim ledger): the crashes on ``val_loss=None`` / empty metrics, the bare-``dict``
``can_handle`` ambiguity, index-versus-epoch confusion in ``OverfittingAnalysis``,
and the direction-blind heatmap/ranking in ``PerformanceDashboard``.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import warnings  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dl_techniques.visualization import (  # noqa: E402
    ConvergenceAnalysis,
    LearningRateScheduleVisualization,
    ModelComparison,
    ModelComparisonBarChart,
    OverfittingAnalysis,
    PerformanceDashboard,
    PerformanceRadarChart,
    PlotConfig,
    TrainingCurvesVisualization,
    TrainingHistory,
    VisualizationContext,
)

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


SINGLE = {"epochs": [0, 1, 2], "train_loss": [1.0, 0.5, 0.3], "val_loss": [1.0, 0.6, 0.4]}


class TestCanHandleIsStructural:
    def test_an_empty_dict_is_nobody_s_data(self, make):
        for cls in (TrainingCurvesVisualization, ConvergenceAnalysis, OverfittingAnalysis,
                    ModelComparisonBarChart, PerformanceRadarChart,
                    LearningRateScheduleVisualization):
            assert make(cls).can_handle({}) is False, cls.__name__

    def test_a_metrics_dict_is_not_a_training_history(self, make):
        metrics = {"a": {"acc": 0.9}, "b": {"acc": 0.8}}
        assert not make(TrainingCurvesVisualization).can_handle(metrics)
        assert not make(OverfittingAnalysis).can_handle(metrics)
        assert make(ModelComparisonBarChart).can_handle(metrics)
        assert make(PerformanceRadarChart).can_handle(metrics)

    def test_histories_are_not_a_metrics_dict(self, make):
        histories = {"a": TrainingHistory([0, 1], [1.0, 0.5])}
        assert make(TrainingCurvesVisualization).can_handle(histories)
        assert not make(ModelComparisonBarChart).can_handle(histories)
        assert not make(PerformanceRadarChart).can_handle(histories)

    def test_a_single_history_dict_is_accepted_everywhere_it_is_documented(self, make):
        for cls in (TrainingCurvesVisualization, ConvergenceAnalysis, OverfittingAnalysis):
            plugin = make(cls)
            assert plugin.can_handle(SINGLE), cls.__name__
            plugin.create_visualization(SINGLE)


class TestMissingValidation:
    def test_dashboard_renders_histories_without_val_loss(self, make):
        mc = ModelComparison(
            ["a", "b"], {"a": {"acc": 0.9}, "b": {"acc": 0.8}},
            histories={"a": TrainingHistory([0, 1, 2], [1, .5, .3]),
                       "b": TrainingHistory([0, 1, 2], [1, .6, .4], [1, .7, .5])},
        )
        fig = make(PerformanceDashboard).create_visualization(mc)
        assert fig is not None

    def test_no_legend_warning_without_val_loss(self, make):
        history = TrainingHistory([0, 1, 2], [1.0, 0.5, 0.3])
        make(ConvergenceAnalysis).create_visualization(history)
        make(OverfittingAnalysis).create_visualization(history)
        make(TrainingCurvesVisualization).create_visualization(history, metrics_to_plot=["loss"])

    def test_grad_norms_is_a_plain_list(self, make):
        history = TrainingHistory([0, 1, 2], [1, .5, .3], [1, .6, .4], grad_norms=[1.0, 0.5, 0.2])
        fig = make(ConvergenceAnalysis).create_visualization(history)
        assert fig is not None


class TestEmptyMetrics:
    def test_the_bar_chart_survives_a_model_with_no_metrics(self, make):
        fig = make(ModelComparisonBarChart).create_visualization({"a": {}})
        assert any("No metrics" in t.get_text() for ax in fig.axes for t in ax.texts)

    def test_the_radar_survives_a_model_with_no_metrics(self, make):
        fig = make(PerformanceRadarChart).create_visualization({"a": {}})
        assert fig is not None


class TestLearningRateAxes:
    def test_lr_schedule_draws_on_the_axes_it_is_given(self, make):
        fig, ax = plt.subplots()
        make(LearningRateScheduleVisualization).create_visualization([0.1, 0.05, 0.01], ax=ax)
        assert ax.lines and plt.get_fignums() == [fig.number]

    def test_the_bar_chart_draws_on_the_axes_it_is_given(self, make):
        fig, ax = plt.subplots()
        make(ModelComparisonBarChart).create_visualization({"a": {"acc": 0.9}}, ax=ax)
        assert ax.patches and plt.get_fignums() == [fig.number]


class TestOverfittingUsesEpochValuesNotIndices:
    def test_best_epoch_marker_sits_on_the_minimum_of_a_one_based_curve(self, make):
        history = TrainingHistory(
            list(range(1, 6)), [1, .8, .6, .5, .4], [.9, .7, .6, .65, .7])
        fig = make(OverfittingAnalysis).create_visualization(history, patience=2)
        marker_x = fig.axes[2].collections[0].get_offsets()[0][0]
        assert marker_x == 3, "epoch 3 holds the minimum validation loss"

    def test_overfitting_detected_at_the_first_epoch_is_reported(self, make):
        plugin = make(OverfittingAnalysis)
        assert plugin._detect_overfitting([.1, .2, .3, .4, .5], 3) == 0
        history = TrainingHistory([0, 1, 2, 3, 4], [1, .9, .8, .7, .6], [.1, .2, .3, .4, .5])
        fig = plugin.create_visualization(history, patience=3)
        table = fig.axes[3].tables[0]
        assert table.get_celld()[(1, 2)].get_text().get_text() == "0"


class TestPerformanceDashboardMath:
    def _ax(self):
        return plt.figure().add_subplot()

    def test_heatmap_is_min_max_scaled_even_for_negative_columns(self, make):
        mc = ModelComparison(["a", "b"], {"a": {"score": -2.0}, "b": {"score": 0.0}})
        ax = self._ax()
        make(PerformanceDashboard)._plot_performance_heatmap(ax, mc)
        values = np.asarray(ax.images[0].get_array(), dtype=float)
        assert values.min() >= 0.0 and values.max() <= 1.0
        assert values[0, 0] == 0.0 and values[1, 0] == 1.0

    def test_a_lower_loss_ranks_better(self, make):
        mc = ModelComparison(
            ["good", "bad"],
            {"good": {"loss": 0.1, "acc": 0.9}, "bad": {"loss": 0.9, "acc": 0.5}})
        ax = self._ax()
        make(PerformanceDashboard)._plot_ranking_table(ax, mc)
        cells = ax.tables[0].get_celld()
        assert cells[(1, 0)].get_text().get_text() == "good"
        assert float(cells[(1, 1)].get_text().get_text()) == 1.0

    def test_the_direction_can_be_stated_explicitly(self, make):
        mc = ModelComparison(
            ["x", "y"], {"x": {"score": 1.0}, "y": {"score": 2.0}}, lower_is_better=["score"])
        ax = self._ax()
        make(PerformanceDashboard)._plot_ranking_table(ax, mc)
        assert ax.tables[0].get_celld()[(1, 0)].get_text().get_text() == "x"

    def test_the_statistical_panel_raises_no_deprecation_warning(self, make):
        mc = ModelComparison(["a", "b"], {"a": {"acc": 0.9, "loss": 0.2}, "b": {"acc": 0.8, "loss": 0.4}})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            make(PerformanceDashboard)._plot_statistical_comparison(self._ax(), mc)
