"""Guards for ``dl_techniques.visualization.core`` found by the 2026-12-03 audit.

Each test pins one MEASURED defect:

* ``PlotConfig.get_style_params`` overwrote the ``PUBLICATION`` serif font and every
  ``PRESENTATION`` font size with the dataclass defaults.
* importing ``core`` mutated the process-wide matplotlib style and seaborn palette.
* ``create_dashboard({})`` raised ``ZeroDivisionError``; plugins that ignore ``ax`` opened a
  detached figure that was never closed and left their dashboard cell blank.
* ``visualize(data)`` on ambiguous data raised instead of logging and returning ``None``.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import subprocess
import sys

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from dl_techniques.visualization import (  # noqa: E402
    LearningRateScheduleVisualization,
    PlotConfig,
    PlotStyle,
    TrainingCurvesVisualization,
    TrainingHistory,
    VisualizationManager,
)


@pytest.fixture(autouse=True)
def _close_all_figures():
    plt.close("all")
    yield
    plt.close("all")


class TestStylePrecedence:
    def test_publication_keeps_its_serif_font(self):
        params = PlotConfig(style=PlotStyle.PUBLICATION).get_style_params()
        assert params["font.family"] == "serif"

    def test_presentation_keeps_its_font_sizes(self):
        params = PlotConfig(style=PlotStyle.PRESENTATION).get_style_params()
        assert params["axes.titlesize"] == 20
        assert params["axes.labelsize"] == 16
        assert params["legend.fontsize"] == 14

    def test_an_explicit_field_overrides_the_style(self):
        params = PlotConfig(
            style=PlotStyle.PRESENTATION, title_fontsize=7, font_family="monospace"
        ).get_style_params()
        assert params["axes.titlesize"] == 7
        assert params["font.family"] == "monospace"
        assert params["axes.labelsize"] == 16, "fields left unset must not be touched"


class TestNoImportTimeSideEffects:
    def test_importing_core_leaves_the_global_style_alone(self):
        code = (
            "import matplotlib; matplotlib.use('Agg');"
            "before = (matplotlib.rcParams['axes.grid'], list(matplotlib.rcParams['axes.prop_cycle']));"
            "import dl_techniques.visualization.core;"
            "after = (matplotlib.rcParams['axes.grid'], list(matplotlib.rcParams['axes.prop_cycle']));"
            "assert before == after, (before, after)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
        )
        assert proc.returncode == 0, proc.stderr[-2000:]

    def test_the_style_context_applies_the_look_and_restores_it(self):
        before = (matplotlib.rcParams["axes.grid"], matplotlib.rcParams["axes.titlesize"])
        with PlotConfig().style_context():
            assert matplotlib.rcParams["axes.grid"] is True
        assert (matplotlib.rcParams["axes.grid"], matplotlib.rcParams["axes.titlesize"]) == before


class TestDashboard:
    def test_an_empty_dashboard_is_refused_with_a_clear_message(self, tmp_path):
        manager = VisualizationManager("x", output_dir=tmp_path)
        with pytest.raises(ValueError, match="at least one"):
            manager.create_dashboard({}, save=False)

    def test_plugins_that_ignore_ax_leave_no_open_figure(self, tmp_path):
        manager = VisualizationManager("x", output_dir=tmp_path)
        manager.register_template("training_curves", TrainingCurvesVisualization)
        manager.register_template("lr_schedule", LearningRateScheduleVisualization)
        history = TrainingHistory([0, 1, 2], [1.0, 0.5, 0.3], [1.0, 0.6, 0.4])
        before = set(plt.get_fignums())
        fig = manager.create_dashboard(
            {"training_curves": history, "lr_schedule": [0.1, 0.05, 0.01]}, save=False
        )
        assert set(plt.get_fignums()) == before, "a plugin figure leaked out of the dashboard"
        # lr_schedule honours ax, so its curve is drawn on the dashboard figure itself.
        assert any(ax.lines for ax in fig.axes)

    def test_a_plugin_that_cannot_embed_gets_a_placeholder_not_a_blank_cell(self, tmp_path):
        manager = VisualizationManager("x", output_dir=tmp_path)
        manager.register_template("training_curves", TrainingCurvesVisualization)
        history = TrainingHistory([0, 1, 2], [1.0, 0.5, 0.3])
        fig = manager.create_dashboard({"training_curves": history}, save=False)
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        assert any("training_curves" in t for t in texts), texts


class TestVisualize:
    def test_ambiguous_auto_detection_returns_none(self, tmp_path):
        manager = VisualizationManager("x", output_dir=tmp_path)
        manager.register_plugin(TrainingCurvesVisualization(manager.config, manager.context))
        manager.register_plugin(LearningRateScheduleVisualization(manager.config, manager.context))
        # An empty list is accepted by exactly one plugin; a history by one; this
        # dict of histories is accepted by two, so the manager cannot choose.
        class Both(TrainingCurvesVisualization):
            @property
            def name(self):
                return "both"

        manager.register_plugin(Both(manager.config, manager.context))
        history = TrainingHistory([0, 1], [1.0, 0.5])
        assert manager.visualize(history, save=False) is None

    def test_save_figure_tolerates_a_constrained_layout_figure(self, tmp_path, recwarn):
        manager = VisualizationManager("x", output_dir=tmp_path, timestamp="")
        plugin = TrainingCurvesVisualization(manager.config, manager.context)
        fig, ax = plt.subplots(layout="constrained")
        ax.plot([0, 1])
        plugin.save_figure(fig, "constrained")
        assert (tmp_path / "x" / "constrained.png").exists()
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
