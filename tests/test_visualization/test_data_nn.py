"""Guards for ``data_nn.py``, from the probe-driven audit of 2026-12-03.

Measured before the fix: ``GenericMatrixVisualization`` always raised
(``'#1f77b4' is not a known colormap name``: a hex colour was used as the default
colormap), ``FeatureMapVisualization`` always raised (subplot numbers past the grid),
``ImageComparisonVisualization`` mutated the caller's titles list, and a long tail of
edge inputs raised ``UnboundLocalError`` / ``ValueError`` / ``ZeroDivisionError``.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import warnings  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import keras  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from dl_techniques.visualization import (  # noqa: E402
    ActivationData,
    ActivationVisualization,
    ClassBalanceVisualization,
    DataDistributionAnalysis,
    FeatureMapVisualization,
    GradientData,
    GradientVisualization,
    NetworkArchitectureVisualization,
    PlotConfig,
    VisualizationContext,
    WeightData,
    WeightVisualization,
)
from dl_techniques.visualization.data_nn import (  # noqa: E402
    GenericMatrixVisualization,
    ImageComparisonVisualization,
    ImageData,
    MatrixData,
)

pytestmark = pytest.mark.filterwarnings("error::UserWarning", "error::PendingDeprecationWarning")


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
def rng():
    return np.random.default_rng(0)


class TestDefaultsThatAlwaysRaised:
    def test_the_matrix_heatmap_has_a_real_default_colormap(self, make, rng):
        mat = rng.normal(size=(4, 4))
        make(GenericMatrixVisualization).create_visualization(mat)
        make(GenericMatrixVisualization).create_visualization(MatrixData(mat))

    def test_the_matrix_heatmap_draws_on_the_axes_it_is_given(self, make, rng):
        fig, ax = plt.subplots()
        make(GenericMatrixVisualization).create_visualization(rng.normal(size=(3, 3)), ax=ax)
        assert plt.get_fignums() == [fig.number] and ax.collections

    @pytest.mark.parametrize("n_layers,max_features", [(1, 16), (2, 16), (3, 4), (1, 1)])
    def test_feature_maps_draw_every_requested_map(self, make, rng, n_layers, max_features):
        acts = {f"conv{i}": rng.normal(size=(2, 8, 8, 16)) for i in range(n_layers)}
        data = ActivationData(list(acts), acts)
        fig = make(FeatureMapVisualization).create_visualization(data, max_features=max_features)
        drawn = [ax for ax in fig.axes if ax.images]
        assert len(drawn) == n_layers * min(max_features, 16)

    def test_image_comparison_renders_and_leaves_the_callers_titles_alone(self, make, rng):
        images = [rng.random((8, 8)), rng.random((8, 8, 3)), rng.random((8, 8, 1))]
        titles = ["only one"]
        fig = make(ImageComparisonVisualization).create_visualization(ImageData(images, titles))
        assert titles == ["only one"]
        assert [ax.get_title() for ax in fig.axes if ax.images] == ["only one", "Image 2", "Image 3"]

    def test_an_rgb_image_gets_no_meaningless_colorbar(self, make, rng):
        fig = make(ImageComparisonVisualization).create_visualization([rng.random((8, 8, 3))])
        assert len(fig.axes) == 1


class TestDataDistribution:
    def test_a_one_dimensional_array_is_one_feature(self, make, rng):
        fig = make(DataDistributionAnalysis).create_visualization(rng.normal(size=100))
        assert sum(ax.get_visible() for ax in fig.axes) == 1

    def test_a_frame_with_text_columns_plots_only_the_numeric_ones(self, make):
        frame = pd.DataFrame({"a": np.arange(30.0), "b": ["x"] * 30, "c": np.arange(30.0)[::-1]})
        fig = make(DataDistributionAnalysis).create_visualization(frame)
        assert [ax.get_title() for ax in fig.axes if ax.get_visible()] == ["a", "c"]

    def test_no_numeric_feature_is_refused_clearly(self, make):
        with pytest.raises(ValueError, match="no numeric"):
            make(DataDistributionAnalysis).create_visualization(np.zeros((10, 0)))

    @pytest.mark.parametrize("plot_type", ["box", "violin", "hist", "kde"])
    def test_every_plot_type_renders_without_deprecation_warnings(self, make, rng, plot_type):
        make(DataDistributionAnalysis).create_visualization(
            rng.normal(size=(60, 3)), plot_type=plot_type)


class TestClassBalance:
    def test_classes_missing_from_the_middle_still_get_a_bar_and_a_label(self, make):
        fig = make(ClassBalanceVisualization).create_visualization(
            (np.array([0, 2, 2, 0]), np.array([0, 2])))
        bar_axes = fig.axes[1]
        assert [t.get_text() for t in bar_axes.get_xticklabels()] == ["0", "1", "2"]

    def test_a_test_set_reaching_a_higher_class_is_aligned(self, make):
        fig = make(ClassBalanceVisualization).create_visualization(
            (np.array([0, 1, 1, 0]), np.array([0, 2])))
        assert [t.get_text() for t in fig.axes[1].get_xticklabels()] == ["0", "1", "2"]

    def test_the_imbalance_ratio_ignores_classes_that_never_occur(self, make):
        fig = make(ClassBalanceVisualization).create_visualization(
            (np.array([0, 0, 2, 2]), np.array([0, 2])))
        assert any("Imbalance Ratio: 1.00" in ax.get_title() for ax in fig.axes)


class TestNetworkArchitecture:
    def test_an_unbuilt_model_renders_with_zero_params(self, make):
        model = keras.Sequential([keras.layers.Dense(4), keras.layers.Dense(2)])
        fig = make(NetworkArchitectureVisualization).create_visualization(model)
        assert any("Total Parameters: 0" in t.get_text() for t in fig.axes[0].texts)

    def test_shapes_are_shown_for_a_built_model(self, make):
        model = keras.Sequential([keras.layers.Input((8,)), keras.layers.Dense(4)])
        fig = make(NetworkArchitectureVisualization).create_visualization(model)
        assert any("(None, 4)" in t.get_text() for t in fig.axes[0].texts)

    def test_it_draws_on_the_axes_it_is_given(self, make):
        model = keras.Sequential([keras.layers.Input((8,)), keras.layers.Dense(4)])
        fig, ax = plt.subplots()
        make(NetworkArchitectureVisualization).create_visualization(model, ax=ax)
        assert plt.get_fignums() == [fig.number]


class TestPlotTypeAndLayerValidation:
    @pytest.fixture
    def activations(self, rng):
        acts = {"dense": rng.normal(size=(10, 8)), "conv": rng.normal(size=(10, 6, 6, 4)),
                "seq": rng.normal(size=(10, 5, 7)), "vec": rng.normal(size=(10,))}
        return ActivationData(list(acts), acts, "m")

    def test_every_activation_rank_has_a_heatmap(self, make, activations):
        fig = make(ActivationVisualization).create_visualization(activations, plot_type="heatmap")
        assert len([ax for ax in fig.axes if ax.images]) == 4

    def test_an_unknown_activation_plot_type_names_the_choices(self, make, activations):
        with pytest.raises(ValueError, match="plot_type"):
            make(ActivationVisualization).create_visualization(activations, plot_type="bogus")

    def test_no_layers_is_refused_clearly(self, make):
        for cls, data in ((ActivationVisualization, ActivationData([], {})),
                          (GradientVisualization, GradientData([], {})),
                          (WeightVisualization, WeightData([], {}))):
            with pytest.raises(ValueError, match="no layers"):
                make(cls).create_visualization(data)

    def test_an_unknown_layer_is_named(self, make):
        data = WeightData(["d"], {"d": [np.ones((2, 2))]})
        with pytest.raises(ValueError, match="nope"):
            make(WeightVisualization).create_visualization(data, layers_to_show=["nope"])

    def test_unknown_weight_and_gradient_plot_types_are_refused(self, make):
        with pytest.raises(ValueError, match="plot_type"):
            make(WeightVisualization).create_visualization(
                WeightData(["d"], {"d": [np.ones((2, 2))]}), plot_type="bogus")
        with pytest.raises(ValueError, match="plot_type"):
            make(GradientVisualization).create_visualization(
                GradientData(["a"], {"a": np.ones((2, 2))}), plot_type="bogus")


class TestVanishingGradients:
    def test_all_zero_gradients_draw_without_a_log_scale_warning(self, make):
        data = GradientData(["a", "b"], {"a": np.zeros((4, 4)), "b": np.zeros((2, 2))})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fig = make(GradientVisualization).create_visualization(data)
        assert fig is not None


class TestDashboardEmbedding:
    def test_plugins_that_build_their_own_figure_say_so(self, make):
        for cls in (DataDistributionAnalysis, ClassBalanceVisualization, ActivationVisualization,
                    WeightVisualization, FeatureMapVisualization, GradientVisualization,
                    ImageComparisonVisualization):
            assert make(cls).supports_ax is False, cls.__name__
        assert make(GenericMatrixVisualization).supports_ax is True
        assert make(NetworkArchitectureVisualization).supports_ax is True
