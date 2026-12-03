"""Guards for ``time_series.py`` defects found by the 2026-12-03 audit."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dl_techniques.visualization import (  # noqa: E402
    ForecastVisualization,
    PlotConfig,
    TimeSeriesEvaluationResults,
    VisualizationContext,
)

pytestmark = pytest.mark.filterwarnings("error::UserWarning")


@pytest.fixture(autouse=True)
def _close_all_figures():
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def plugin(tmp_path):
    return ForecastVisualization(
        PlotConfig(), VisualizationContext(experiment_name="", output_dir=tmp_path))


def _results(levels=None, with_points=False, n=8, horizon=5, seed=0):
    rng = np.random.default_rng(seed)
    quantiles = None
    if levels is not None:
        base = rng.normal(size=(n, 1, horizon))
        spread = np.asarray(levels)[None, :, None] - 0.5
        quantiles = base + spread
    return TimeSeriesEvaluationResults(
        all_inputs=rng.normal(size=(n, 20)),
        all_true_forecasts=rng.normal(size=(n, horizon)),
        all_predicted_forecasts=rng.normal(size=(n, horizon)) if with_points else None,
        all_predicted_quantiles=quantiles,
        model_name="m",
        quantile_levels=list(levels) if levels is not None else None,
    )


def _legend_labels(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


class TestLayout:
    @pytest.mark.parametrize("num_samples", [1, 2, 4, 6])
    def test_any_sample_count_renders(self, plugin, num_samples):
        fig = plugin.create_visualization(_results(with_points=True), num_samples=num_samples)
        assert sum(ax.get_visible() for ax in fig.axes) == num_samples


class TestReproducibility:
    def test_a_seed_picks_the_same_samples_and_the_global_rng_is_untouched(self, plugin):
        data = _results(with_points=True, n=30)
        np.random.seed(123)
        state_before = np.random.get_state()[1].copy()
        titles = []
        for _ in range(2):
            fig = plugin.create_visualization(data, num_samples=4, seed=7)
            titles.append([ax.get_title() for ax in fig.axes if ax.get_visible()])
            plt.close(fig)
        assert titles[0] == titles[1]
        np.testing.assert_array_equal(np.random.get_state()[1], state_before)


class TestQuantileBands:
    def test_an_unsorted_level_list_still_draws_its_band(self, plugin):
        fig = plugin.create_visualization(_results([0.5, 0.1, 0.9]), num_samples=1)
        labels = _legend_labels(fig.axes[0])
        assert any("0.10-0.90" in t for t in labels), labels

    def test_an_asymmetric_level_list_pairs_by_side_of_the_median(self, plugin):
        fig = plugin.create_visualization(_results([0.1, 0.25, 0.5, 0.9]), num_samples=1)
        bands = [t for t in _legend_labels(fig.axes[0]) if "-" in t and "Quantile" in t]
        assert bands == ["0.10-0.90 Quantile"], bands

    def test_nested_bands_use_the_outer_pair_first(self, plugin):
        fig = plugin.create_visualization(
            _results([0.05, 0.25, 0.5, 0.75, 0.95]), num_samples=1)
        bands = [t for t in _legend_labels(fig.axes[0]) if "Quantile" in t]
        assert bands == ["0.05-0.95 Quantile", "0.25-0.75 Quantile"], bands

    def test_a_quantile_array_in_the_wrong_axis_order_is_refused(self, plugin):
        data = _results([0.1, 0.5, 0.9])
        data.all_predicted_quantiles = np.swapaxes(data.all_predicted_quantiles, 1, 2)
        with pytest.raises(ValueError, match="num_samples, n_quantiles, horizon"):
            plugin.create_visualization(data, num_samples=1)


class TestPlotTypeSelection:
    def test_auto_falls_back_to_points_when_levels_are_missing(self, plugin):
        data = _results([0.1, 0.5, 0.9], with_points=True)
        data.quantile_levels = None
        fig = plugin.create_visualization(data, num_samples=1)
        assert "Point Forecast" in _legend_labels(fig.axes[0])

    def test_explicit_quantile_without_levels_is_refused(self, plugin):
        data = _results([0.1, 0.5, 0.9])
        data.quantile_levels = None
        with pytest.raises(ValueError, match="quantile_levels"):
            plugin.create_visualization(data, plot_type="quantile")

    def test_it_declines_to_embed(self, plugin):
        assert plugin.supports_ax is False
