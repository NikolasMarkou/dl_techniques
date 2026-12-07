"""``TrainingCurvesCallback``: non-scalar logs, figure lifecycle, documented layout.

Plan plan-2026-11-11T131349-13b28b37 step 16 (findings row L1). Old behaviour:

* ``float(v)`` ran before the guarded block, so an array, string or ``None``
  value in ``logs`` raised ``TypeError`` / ``ValueError`` out of ``fit``;
* a figure was closed only on the success path;
* the docstring promised ``{output_dir}/training_curves/`` and omitted the
  ``detection`` group, while the code writes ``{output_dir}/{prefix}{group}.png``.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import keras
import matplotlib.axes
import matplotlib.figure
import numpy as np
import pytest

import dl_techniques.callbacks.training_curves as training_curves
from dl_techniques.callbacks.training_curves import (
    TrainingCurvesCallback,
    _group_metrics,
)
from dl_techniques.utils.matplotlib_backend import import_pyplot


def _drive(callback: TrainingCurvesCallback, rows) -> None:
    callback.on_train_begin()
    for epoch, logs in enumerate(rows):
        callback.on_epoch_end(epoch, logs)


# ---------------------------------------------------------------------------
# Non-scalar log values
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [np.array([1.0, 2.0]), "not a number", None],
    ids=["array", "string", "none"],
)
def test_a_non_scalar_log_value_does_not_raise_out_of_fit(tmp_path, bad):
    callback = TrainingCurvesCallback(str(tmp_path))
    rows = [{"loss": 1.0, "weird": bad}, {"loss": 0.5, "weird": bad}]
    _drive(callback, rows)  # old: TypeError / ValueError
    assert (tmp_path / "loss.png").is_file(), "the scalar keys must still be plotted"
    assert not (tmp_path / "other.png").exists(), "the skipped key must not be plotted"
    assert [row["loss"] for row in callback._history] == [1.0, 0.5]
    assert all("weird" not in row for row in callback._history)
    assert callback._epochs == [1, 2]


def test_a_skipped_key_is_reported_once_per_run(tmp_path, caplog):
    callback = TrainingCurvesCallback(str(tmp_path))
    with caplog.at_level("WARNING", logger="dl"):
        _drive(callback, [{"loss": 1.0, "w": np.ones(3)}] * 3)
    skipped = [r for r in caplog.records if "'w'" in r.getMessage()]
    assert len(skipped) == 1, [r.getMessage() for r in caplog.records]


def test_a_non_scalar_value_survives_a_real_fit(tmp_path):
    class _Poison(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs["poison"] = np.array([1.0, 2.0])

    model = keras.Sequential([keras.Input(shape=(2,)), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.01), loss="mse")
    model.fit(
        np.ones((4, 2), "float32"),
        np.zeros((4, 1), "float32"),
        epochs=2,
        verbose=0,
        callbacks=[_Poison(), TrainingCurvesCallback(str(tmp_path))],
    )
    assert (tmp_path / "loss.png").is_file()


# ---------------------------------------------------------------------------
# Figure lifecycle
# ---------------------------------------------------------------------------
def test_figures_are_closed_when_saving_fails(tmp_path, monkeypatch):
    plt = import_pyplot()
    plt.close("all")

    def _boom(self, *a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _boom)
    callback = TrainingCurvesCallback(str(tmp_path))
    _drive(callback, [{"loss": 1.0}])  # failure is swallowed (visualization only)
    assert plt.get_fignums() == [], "the figure leaked into pyplot's registry"


def test_no_figure_is_left_open_after_a_normal_epoch(tmp_path):
    plt = import_pyplot()
    plt.close("all")
    callback = TrainingCurvesCallback(str(tmp_path))
    _drive(callback, [{"loss": 1.0, "val_loss": 1.1}])
    assert plt.get_fignums() == []


# ---------------------------------------------------------------------------
# The documented layout is the real one
# ---------------------------------------------------------------------------
def test_the_files_land_where_the_docstring_says(tmp_path):
    callback = TrainingCurvesCallback(str(tmp_path), file_prefix="run_")
    _drive(callback, [{"loss": 1.0, "map50": 0.1}])
    assert (tmp_path / "run_loss.png").is_file()
    assert (tmp_path / "run_detection.png").is_file()
    assert not (tmp_path / "training_curves").exists()


def test_the_docstrings_name_the_real_path_and_every_group():
    emitted = _group_metrics(
        ["loss", "classification_acc", "segmentation_pix_acc", "map50", "abs_rel", "lr"]
    )
    assert set(emitted) == {
        "loss", "classification", "segmentation", "detection", "depth", "other",
    }
    docs = (training_curves.__doc__ or "") + (TrainingCurvesCallback.__doc__ or "")
    assert "training_curves/" not in (training_curves.__doc__ or ""), (
        "the module docstring still promises a training_curves/ subdirectory"
    )
    assert "{prefix}{group}.png" in (training_curves.__doc__ or "")
    for group in emitted:
        assert f"``{group}.png``" in (TrainingCurvesCallback.__doc__ or ""), group
        assert group in docs


# ---------------------------------------------------------------------------
# Opt-in extras of plan 0cf2bb0d step 4: every one is OFF by default, so the
# video_jepa call (`output_dir`, `frequency` only) draws exactly what it drew.
# ---------------------------------------------------------------------------
VAL_ONLY_KEYS = ["loss", "val_loss", "accuracy", "val_accuracy", "lr", "val_map50", "val_mae"]


def test_the_default_grouping_leaves_a_val_only_key_undrawn_and_is_unchanged():
    # A literal: the grouping every caller had before the opt-in existed.
    assert _group_metrics(VAL_ONLY_KEYS) == {"loss": ["loss"], "classification": ["accuracy"], "other": ["lr"]}
    assert _group_metrics(VAL_ONLY_KEYS, include_val_only=False) == _group_metrics(VAL_ONLY_KEYS)


def test_include_val_only_draws_a_key_with_no_train_twin_under_its_own_group():
    grouped = _group_metrics(VAL_ONLY_KEYS, include_val_only=True)
    assert grouped == {
        "loss": ["loss"],
        "classification": ["accuracy"],
        "detection": ["map50"],
        "other": ["lr", "mae"],
    }
    # A key that HAS a train twin is not listed twice.
    assert sum(col == "loss" for cols in grouped.values() for col in cols) == 1


def test_the_video_jepa_call_draws_no_val_only_curve_and_nothing_at_the_end(tmp_path):
    callback = TrainingCurvesCallback(output_dir=str(tmp_path), frequency=2)
    callback.on_train_begin()
    for epoch in range(3):
        callback.on_epoch_end(epoch, {"loss": 1.0, "val_map50": 0.1})
    callback.on_train_end()
    assert not (tmp_path / "detection.png").exists()
    assert callback._drawn_epochs == 2, "epoch 3 is off the cadence and nothing draws it at the end"


def test_a_val_only_curve_is_written_when_asked(tmp_path):
    callback = TrainingCurvesCallback(str(tmp_path), include_val_only=True)
    _drive(callback, [{"loss": 1.0, "val_map50": 0.1}, {"loss": 0.9, "val_map50": 0.2}])
    assert (tmp_path / "detection.png").is_file()


def test_draw_at_end_draws_the_last_epoch_once_when_it_is_off_the_cadence(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(
        TrainingCurvesCallback, "_save_groups", lambda self: drawn.append(len(self._history))
    )
    callback = TrainingCurvesCallback(str(tmp_path), frequency=2, draw_at_end=True)
    _drive(callback, [{"loss": 1.0}] * 3)
    callback.on_train_end()
    assert drawn == [2, 3]
    callback.on_train_end()
    assert drawn == [2, 3], "the end draw must not repeat for the epochs already on disk"


def test_draw_at_end_is_silent_when_the_last_epoch_was_just_drawn(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(
        TrainingCurvesCallback, "_save_groups", lambda self: drawn.append(len(self._history))
    )
    callback = TrainingCurvesCallback(str(tmp_path), frequency=2, draw_at_end=True)
    _drive(callback, [{"loss": 1.0}] * 4)
    callback.on_train_end()
    assert drawn == [2, 4]


def test_initial_rows_seed_the_curves_and_survive_the_reset_of_a_new_fit(tmp_path):
    rows = ((0, {"loss": 2.0}), (1, {"loss": 1.5}))
    callback = TrainingCurvesCallback(str(tmp_path), initial_rows=rows)
    callback.on_train_begin()
    callback.on_epoch_end(2, {"loss": 1.0})
    assert [row["loss"] for row in callback._history] == [2.0, 1.5, 1.0]
    assert callback._epochs == [1, 2, 3]
    callback.on_train_begin()  # a second fit starts from the same seed, not from the first fit's epochs
    assert callback._epochs == [1, 2] and len(callback._history) == 2


def test_a_one_point_series_is_drawn_with_a_marker(tmp_path, monkeypatch):
    markers = []
    real_plot = matplotlib.axes.Axes.plot

    def recording_plot(ax, *args, **kwargs):
        markers.append(kwargs.get("marker"))
        return real_plot(ax, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", recording_plot)
    _drive(TrainingCurvesCallback(str(tmp_path)), [{"loss": 1.0}])
    assert markers == ["o"], "a one-epoch line has no length: it needs a marker to be visible"
    markers.clear()
    # Two epochs, drawn after each: the first draw has one point, the second two.
    _drive(TrainingCurvesCallback(str(tmp_path)), [{"loss": 1.0}, {"loss": 0.5}])
    assert markers == ["o", None]
