"""Guards for ``regression.py`` defects found by the 2026-12-03 audit and its re-check.

* ``ResidualsPlotVisualization(lowess=True)`` and therefore the whole
  ``RegressionEvaluationDashboard`` raised ``TypeError: Got both 'linewidth' and
  'linewidths'`` on seaborn 0.13 (``train_hkan.py`` hand-rolled figures to avoid it).
* ``MultiModelRegression`` was exported but no plugin accepted it.
* ``QQPlotVisualization`` restyled ``ax.get_lines()[0/1]`` instead of its own lines.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dl_techniques.visualization import (  # noqa: E402
    MultiModelRegression,
    PlotConfig,
    PredictionErrorVisualization,
    QQPlotVisualization,
    RegressionEvaluationDashboard,
    RegressionResults,
    ResidualDistributionVisualization,
    ResidualsPlotVisualization,
    VisualizationContext,
    VisualizationManager,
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


@pytest.fixture
def single():
    rng = np.random.default_rng(0)
    y = rng.normal(size=120)
    return RegressionResults(y, y + rng.normal(scale=0.3, size=120), "model_a")


@pytest.fixture
def multi(single):
    rng = np.random.default_rng(1)
    y = single.y_true
    other = RegressionResults(y, y + rng.normal(scale=0.6, size=120), "model_b")
    return MultiModelRegression({"model_a": single, "model_b": other}, "toy")


class TestTheDashboardRenders:
    def test_the_lowess_residual_plot_renders(self, make, single):
        make(ResidualsPlotVisualization).create_visualization(single, lowess=True)

    def test_the_dashboard_renders_standalone(self, make, single):
        fig = make(RegressionEvaluationDashboard).create_visualization(single)
        assert len(fig.axes) >= 4
        assert "RMSE" in fig._suptitle.get_text()

    def test_the_dashboard_embeds_in_create_dashboard_without_a_stray_figure(self, tmp_path, single):
        manager = VisualizationManager("x", output_dir=tmp_path)
        manager.register_template("regression_dashboard", RegressionEvaluationDashboard)
        before = set(plt.get_fignums())
        fig = manager.create_dashboard({"regression_dashboard": single}, save=False)
        assert set(plt.get_fignums()) == before
        assert len(fig.axes) == 5, "the container cell plus the four panels"
        assert fig._suptitle is None, "an embedded plugin must not title the host figure"


class TestMultiModel:
    @pytest.mark.parametrize("cls", [
        PredictionErrorVisualization, ResidualsPlotVisualization, ResidualDistributionVisualization])
    def test_three_plugins_accept_and_draw_every_model(self, make, multi, cls):
        plugin = make(cls)
        assert plugin.can_handle(multi)
        fig = plugin.create_visualization(multi)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert any("model_a" in t for t in labels) and any("model_b" in t for t in labels), labels

    @pytest.mark.parametrize("cls", [QQPlotVisualization, RegressionEvaluationDashboard])
    def test_the_single_model_plugins_say_so(self, make, multi, cls):
        assert not make(cls).can_handle(multi)


class TestQQPlot:
    def test_it_leaves_lines_it_did_not_draw_alone(self, make, single):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], color="green")
        ax.plot([0, 1], [1, 0], color="green")
        make(QQPlotVisualization).create_visualization(single, ax=ax)
        assert [ln.get_color() for ln in ax.get_lines()[:2]] == ["green", "green"]
        assert len(ax.get_lines()) >= 4


class TestLowess:
    def test_the_local_smoother_recovers_a_line_without_statsmodels(self):
        from dl_techniques.visualization.regression import _lowess
        x = np.linspace(0, 10, 200)
        grid, smooth = _lowess(x, 2.0 * x + 1.0)
        np.testing.assert_allclose(smooth, 2.0 * grid + 1.0, atol=1e-6)
