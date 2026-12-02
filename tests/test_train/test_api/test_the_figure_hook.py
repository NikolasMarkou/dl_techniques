"""``TaskTrainer.figure_callbacks`` and the one switch, ``analysis_args.figures`` (plan 2faf890a step 11).

A recording task (a subclass of the real classification task that records what the hook and the
reporter are given and writes one file from each) proves, on real one- and two-epoch fits of
``vit/vit_pico`` on fake CIFAR-10 arrays:

* the hook is called once, with the task's config, the loaded data and the run's existing
  ``visualizations`` directory, and its callbacks run after ``EpochLogLine`` and before the
  dashboard;
* with ``figures=False`` the hook is not called, the reporter is told so, and nothing is written
  under ``visualizations`` (the directory is not even created);
* a task whose figure record has no ``ece`` finishes: the summary writes no ``ece`` key instead of
  raising ``KeyError``, while a classification summary keeps the key where it was;
* the dashboard needs no accuracy key (a segmentation history has ``miou`` and no ``accuracy``),
  and importing its module initialises no TensorFlow device (D-055);
* the generic curves (plan 0cf2bb0d step 4) are written by every fit, sit between the task's figures
  and the dashboard, and draw EVERY key each of the eleven tasks logs: the keys are derived from the
  real task code (``epoch_line_metrics`` of each family's resolved config), not typed here.

The tests write only under ``tmp_path``.
"""

import dataclasses
import inspect
import json
import os
import subprocess
import sys
import textwrap
import types
import typing
from pathlib import Path

import keras
import pytest
from dl_techniques.callbacks.training_curves import TrainingCurvesCallback

import train.api.recipes as recipes
from train.api import fit_callbacks, registry
from train.api.tasks import register_builtin_tasks
from train.api.config import validate
from train.api.tasks.image_classification import (
    ImageClassificationConfig,
    ImageClassificationTrainer,
)
from train.api.trainer import REQUIRED_HOOKS, TaskTrainer
from train.common import classification_run
from train.common.callbacks import EpochLogLine
from train.common.classification_viz import (
    TrainingDashboardCallback,
    render_training_dashboard,
)

from tests.classification_fakes import use_tiny_raw

REPO_ROOT = Path(__file__).resolve().parents[3]


def make_config(out, **changes):
    """Return a validated ``vit/vit_pico`` config on cifar10 with the analyzer off."""
    mapping = {
        "out": str(out),
        "model": "vit/vit_pico",
        "data": {"dataset": "cifar10"},
        "batch_size": 4,
        "epochs": 2,
        "analysis_args": {"model_analysis": False},
    }
    for key, value in changes.items():
        head, _, tail = key.partition(".")
        if tail:
            mapping[head] = {**mapping.get(head, {}), tail: value}
        else:
            mapping[head] = value
    return validate(ImageClassificationConfig, mapping)


@pytest.fixture(scope="module")
def world():
    with pytest.MonkeyPatch.context() as patch:
        use_tiny_raw(patch, n_train=40, n_test=8)
        patch.setattr(registry, "MODELS", {})
        patch.setattr(registry, "TASKS", {})
        recipes.register_builtin_models()
        yield


class Notes:
    """What a :func:`recording_task` saw, in order."""

    def __init__(self):
        self.hook_calls = []
        self.reporter_calls = []
        self.order = []


def recording_task(notes, *, no_ece=False):
    """A classification task that records the figure hook and the reporter, and writes a file in each.

    :param notes: the :class:`Notes` the task fills.
    :param no_ece: when true the reporter returns a figure record without ``ece`` (what a task
        that is not a probability classifier would return).
    """

    class Figure(keras.callbacks.Callback):
        def __init__(self, vis_dir):
            super().__init__()
            self.vis_dir = vis_dir

        def on_epoch_end(self, epoch, logs=None):
            notes.order.append("figure")
            (self.vis_dir / f"recorded_epoch_{epoch + 1}.txt").write_text("x")

    class Recording(ImageClassificationTrainer):
        def figure_callbacks(self, config, data, vis_dir):
            notes.hook_calls.append(
                {
                    "config": config,
                    "data": data,
                    "vis_dir": vis_dir,
                    "existed": Path(vis_dir).is_dir(),
                }
            )
            return [Figure(Path(vis_dir))]

        def evaluate_and_report(self, config, data, fit):
            notes.reporter_calls.append(
                {"figures": config.analysis_args.figures, "vis_dir": fit.vis_dir}
            )
            evaluated = super().evaluate_and_report(config, data, fit)
            if config.analysis_args.figures:
                (fit.vis_dir / "recorded_final.txt").write_text("x")
            if no_ece:
                return dataclasses.replace(
                    evaluated, visualizations={"files": ["recorded_final.txt"], "failed": []}
                )
            return evaluated

    return Recording


@pytest.fixture(scope="module")
def figures_on(world, tmp_path_factory):
    notes = Notes()
    run_dir = tmp_path_factory.mktemp("on") / "run"
    with pytest.MonkeyPatch.context() as patch:
        for cls, name in (
            (EpochLogLine, "epoch_line"),
            (TrainingCurvesCallback, "curves"),
            (TrainingDashboardCallback, "dashboard"),
        ):
            original = cls.on_epoch_end

            def wrapped(self, epoch, logs=None, _original=original, _name=name):
                notes.order.append(_name)
                return _original(self, epoch, logs)

            patch.setattr(cls, "on_epoch_end", wrapped)
        config = make_config(run_dir)
        result = recording_task(notes)(config).run()
    return result, run_dir, config, notes


@pytest.fixture(scope="module")
def figures_off(world, tmp_path_factory):
    notes = Notes()
    run_dir = tmp_path_factory.mktemp("off") / "run"
    config = make_config(run_dir, epochs=1, **{"analysis_args.figures": False})
    result = recording_task(notes)(config).run()
    return result, run_dir, config, notes


# ---------------------------------------------------------------------
# The hook
# ---------------------------------------------------------------------


def test_the_hook_is_optional_and_its_default_returns_nothing(world, tmp_path):
    assert "figure_callbacks" not in REQUIRED_HOOKS
    task = ImageClassificationTrainer(make_config(tmp_path / "run"))
    assert task.figure_callbacks(task.config, object(), tmp_path) == []
    assert TaskTrainer.figure_callbacks(task, task.config, object(), tmp_path) == []


def test_the_hook_is_called_once_with_the_config_the_data_and_the_existing_vis_dir(figures_on):
    _, run_dir, config, notes = figures_on
    (call,) = notes.hook_calls
    # The resolved config (every "auto" replaced), not the requested one.
    assert call["config"].out == config.out and call["config"].model == "vit/vit_pico"
    assert call["config"].analysis_args.figures is True
    assert call["config"].optim_args.lr is not None and call["config"].optim_args.lr != "auto"
    assert call["data"].n_train > 0
    assert call["vis_dir"] == run_dir / "visualizations"
    assert call["existed"] is True


def test_the_files_the_hook_and_the_reporter_write_land_under_vis_dir(figures_on):
    _, run_dir, _, notes = figures_on
    vis = run_dir / "visualizations"
    assert (vis / "recorded_epoch_1.txt").is_file() and (vis / "recorded_epoch_2.txt").is_file()
    assert (vis / "recorded_final.txt").is_file()
    assert notes.reporter_calls == [{"figures": True, "vis_dir": vis}]
    # The classification figures the reporter writes are unchanged.
    for name in ("training_dashboard.png", "confusion_matrix.png", "classification_report.json"):
        assert (vis / name).is_file(), name
    # The generic curves: a classification run logs a loss and the accuracies.
    for name in ("curves_loss.png", "curves_other.png"):
        assert (vis / name).stat().st_size > 0, name


def test_the_task_figure_callbacks_run_after_the_epoch_line_and_before_the_dashboard(figures_on):
    _, _, _, notes = figures_on
    # The curves callback follows the task's figures (they may add keys to `logs`) and precedes the dashboard.
    assert notes.order == ["epoch_line", "figure", "curves", "dashboard"] * 2


# ---------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------


def test_figures_off_does_not_call_the_hook_and_writes_nothing_under_vis_dir(figures_off):
    _, run_dir, _, notes = figures_off
    assert notes.hook_calls == []
    assert notes.reporter_calls == [{"figures": False, "vis_dir": run_dir / "visualizations"}]
    assert not (run_dir / "visualizations").exists()
    assert not [p for p in run_dir.rglob("curves_*")], "figures=False writes no curve either"
    assert not [p for p in run_dir.rglob("recorded_*")]
    summary = json.loads((run_dir / "results_summary.json").read_text())
    assert summary["visualizations"]["files"] == [] and summary["ece"] is None


# ---------------------------------------------------------------------
# A task without ece
# ---------------------------------------------------------------------


def test_a_task_whose_figure_record_has_no_ece_finishes_and_writes_no_ece_key(world, tmp_path):
    notes = Notes()
    run_dir = tmp_path / "run"
    result = recording_task(notes, no_ece=True)(make_config(run_dir, epochs=1)).run()
    assert result.summary_path == run_dir / "results_summary.json"
    summary = json.loads(result.summary_path.read_text())
    assert "ece" not in summary
    assert summary["visualizations"] == {"files": ["recorded_final.txt"], "failed": []}


def _summary(visualizations):
    return classification_run.base_summary(
        {"model": "m"}, {"lr": [0.1], "val_loss": [1.0]}, 1, 1, 1, [], None, None, None, None,
        [0.5], 1.0, visualizations, None, None, {"status": "ok"}, [],
    )


def test_a_classification_summary_keeps_ece_beside_the_figure_record():
    summary = _summary({"files": [], "ece": 0.25, "failed": []})
    keys = list(summary)
    assert summary["ece"] == 0.25
    assert keys.index("ece") + 1 == keys.index("visualizations")
    assert keys.index("fit_wall_seconds") + 1 == keys.index("ece")


def test_a_skipped_classification_record_keeps_ece_as_null():
    summary = _summary({"files": [], "ece": None, "failed": [], "skipped": True})
    assert "ece" in summary and summary["ece"] is None


# ---------------------------------------------------------------------
# The dashboard needs no accuracy
# ---------------------------------------------------------------------

SEGMENTATION_HISTORY = {
    "loss": [1.0, 0.8, 0.7],
    "val_loss": [1.1, 0.9, 0.8],
    "miou": [0.1, 0.2, 0.3],
    "val_miou": [0.1, 0.15, 0.25],
    "lr": [1e-3, 1e-3, 5e-4],
}


def test_the_dashboard_draws_a_history_with_miou_and_no_accuracy(tmp_path):
    out = tmp_path / "dashboard.png"
    panels = render_training_dashboard(
        SEGMENTATION_HISTORY, out, "seg", epoch_times=[1.0, 1.0, 1.0],
        baseline={"loss": 2.0, "miou": 0.0},
    )
    assert panels == ["Loss", "mIoU", "Learning rate", "Generalization gap", "Per-epoch time"]
    assert out.stat().st_size > 0


def test_the_dashboard_draws_a_history_with_nothing_but_a_loss(tmp_path):
    out = tmp_path / "dashboard.png"
    assert render_training_dashboard({"loss": [1.0, 0.5]}, out, "x") == ["Loss"]
    assert out.is_file()


def test_the_dashboard_callback_reads_only_the_keys_the_logs_hold(tmp_path):
    out = tmp_path / "dashboard.png"
    callback = TrainingDashboardCallback(out_path=out, baseline_fn=None)
    callback.on_train_begin()
    for epoch in range(3):
        callback.on_epoch_begin(epoch)
        callback.on_epoch_end(
            epoch,
            {
                "loss": 1.0 - 0.1 * epoch,
                "val_loss": 1.1 - 0.1 * epoch,
                "miou": 0.1 * epoch,
                "val_miou": 0.1 * epoch,
                "lr": 1e-3,
            },
        )
    callback.on_train_end()
    assert set(callback.history) == {"loss", "val_loss", "miou", "val_miou", "lr"}
    assert out.is_file()


def test_importing_the_dashboard_module_initialises_no_tensorflow_device():
    driver = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from tensorflow.python.eager import context as eager

        def initialised():
            return eager.context()._context_handle is not None

        before = initialised()
        import train.common.classification_viz
        after = initialised()
        import keras
        keras.ops.zeros(1)
        print(before, after, initialised())
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", driver],
        capture_output=True, text=True, check=True, timeout=300,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "MPLBACKEND": "Agg"},
    )
    # Before the import, after it, and after a real op (the control: the probe can see an
    # initialised context, so the middle `False` is a measurement and not a blind spot).
    assert done.stdout.split()[-3:] == ["False", "False", "True"], done.stdout + done.stderr


# ---------------------------------------------------------------------
# The curves of every logged key (plan 0cf2bb0d step 4)
# ---------------------------------------------------------------------


def _data_mapping(data_type, tmp_path):
    """The smallest ``data`` mapping a task config accepts: its required keys, first choice each."""
    if typing.get_origin(data_type) is typing.Union:
        data_type = typing.get_args(data_type)[0]
    hints = typing.get_type_hints(data_type)
    mapping = {}
    for field in dataclasses.fields(data_type):
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            kind = hints[field.name]
            if typing.get_origin(kind) is typing.Literal:
                mapping[field.name] = typing.get_args(kind)[0]
            else:  # a list of directories (denoising): one real directory each, distinct
                directory = tmp_path / field.name
                directory.mkdir(parents=True, exist_ok=True)
                mapping[field.name] = [str(directory)]
    return mapping


def _logged_keys_by_task_and_family(tmp_path):
    """``{(task, family): the keys its trainer logs}``, read from the real task code.

    For each family of each registered task: a validated config (the family's first variant, the data
    keys the task requires), and ``epoch_line_metrics`` of the task's trainer class on it. The method
    reads only its config, so it is called on an uninitialised instance, no data and no model built.
    """
    register_builtin_tasks()
    found = {}
    for task, spec in sorted(registry.TASKS.items()):
        config_class = spec.load_config_class()
        trainer = next(
            cls
            for _, cls in inspect.getmembers(inspect.getmodule(config_class), inspect.isclass)
            if issubclass(cls, TaskTrainer) and cls.__module__ == config_class.__module__
        )
        data = _data_mapping(typing.get_type_hints(config_class)["data"], tmp_path / task)
        for model in registry.MODELS.values():
            if task not in model.tasks:
                continue
            variant = sorted(model.load_variants())[0]
            config = validate(
                config_class, {"out": str(tmp_path / "run"), "model": f"{model.family}/{variant}", "data": data}
            )
            found[(task, model.family)] = tuple(trainer.epoch_line_metrics(object.__new__(trainer), config))
    return found


def _columns_drawn(callback, rows):
    """Drive ``callback`` over ``rows`` and return the set of ``log`` keys its figures plot, and the files."""
    drawn = set()
    original = callback._plot_group

    def recording(plt, group_name, columns):
        drawn.update(columns)
        drawn.update(f"val_{column}" for column in columns)
        return original(plt, group_name, columns)

    callback._plot_group = recording
    callback.on_train_begin()
    for epoch, logs in enumerate(rows):
        callback.on_epoch_end(epoch, logs)
    callback.on_train_end()
    return drawn


def test_every_key_every_task_logs_is_drawn_by_the_curves_callback(world, tmp_path):
    keys_by_task_and_family = _logged_keys_by_task_and_family(tmp_path)
    # Every registered task was visited (a task added later without a trainer would fail the derivation).
    assert {task for task, _ in keys_by_task_and_family} == set(registry.TASKS)
    assert len(registry.TASKS) >= 11
    problems = []
    for (task, family), keys in keys_by_task_and_family.items():
        config = types.SimpleNamespace(epochs=3)
        out = tmp_path / "curves" / task / family
        callback = fit_callbacks.curves_callback(config, out)
        rows = [{key: 0.5 + 0.1 * epoch for key in keys} for epoch in range(3)]
        drawn = _columns_drawn(callback, rows)
        problems.extend(f"{task}/{family}: `{key}` is logged and not drawn" for key in keys if key not in drawn)
        if not list(out.glob(f"{fit_callbacks.CURVES_PREFIX}*.png")):
            problems.append(f"{task}/{family}: no curves file written")
    assert problems == []


def test_the_derivation_finds_a_val_only_key_in_the_detection_task(world, tmp_path):
    # The control of the test above: it can see the one kind of key the callback's default drops.
    keys = _logged_keys_by_task_and_family(tmp_path)[("object_detection", "yolo12")]
    assert "val_map50" in keys and "map50" not in keys
    default = TrainingCurvesCallback(str(tmp_path / "default"))
    assert "val_map50" not in _columns_drawn(default, [{key: 0.5 for key in keys}] * 2)


def test_the_curves_of_a_run_longer_than_the_cadence_end_on_its_last_epoch(tmp_path, monkeypatch):
    draws = []
    monkeypatch.setattr(
        TrainingCurvesCallback, "_save_groups", lambda self: draws.append(len(self._history))
    )
    callback = fit_callbacks.curves_callback(types.SimpleNamespace(epochs=45), tmp_path)
    assert callback.frequency == 2  # 45 // 20, the dashboard's cadence
    _columns_drawn(callback, [{"loss": 1.0}] * 3)  # an early stop after epoch 3
    assert draws == [2, 3]


def test_a_resumed_run_draws_the_epochs_before_the_resume(tmp_path):
    resume = types.SimpleNamespace(rows=((0, {"loss": 2.0}), (1, {"loss": 1.0})))
    callback = fit_callbacks.curves_callback(types.SimpleNamespace(epochs=4), tmp_path, resume)
    callback.on_train_begin()
    callback.on_epoch_end(2, {"loss": 0.5})
    assert callback._epochs == [1, 2, 3]
    assert fit_callbacks.curves_callback(types.SimpleNamespace(epochs=4), tmp_path)._initial_rows == ()


# ---------------------------------------------------------------------
# The per-family figures of the classification task (plan 0cf2bb0d step 5)
# ---------------------------------------------------------------------


def _et_config(out, **changes):
    return make_config(out, model="energy_transformer/et_tiny", **changes)


def _read_rows(path):
    import csv

    with open(path, newline="") as handle:
        return list(csv.reader(handle))


@pytest.fixture(scope="module")
def et_runs(world, tmp_path_factory):
    """Two real fits of ``energy_transformer/et_tiny``, figures on and figures off, and the figures-off run once more."""
    root = tmp_path_factory.mktemp("et_runs")
    out = {}
    for label, figures in (("on", True), ("off", False), ("off_again", False)):
        config = _et_config(root / label, **{"analysis_args.figures": figures})
        out[label] = ImageClassificationTrainer(config).run()
    return out


def test_the_family_table_names_exactly_the_energy_transformer_classifier():
    from train.api.tasks import image_classification

    assert sorted(image_classification.FAMILY_FIGURES) == ["energy_transformer"]
    assert image_classification.FAMILY_FIGURES["energy_transformer"] is not None


def test_a_family_with_no_row_gets_no_figure_callback_and_the_energy_transformer_gets_the_trace(world, tmp_path):
    import numpy as np
    import tensorflow as tf

    from train.common.pretrain_run import EnergyTraceCallback

    data = types.SimpleNamespace(
        select_ds=tf.data.Dataset.from_tensor_slices(
            (np.zeros((4, 32, 32, 3), np.float32), np.zeros(4, np.int64))).batch(2))
    vit = ImageClassificationTrainer(make_config(tmp_path / "a"))
    assert vit.figure_callbacks(vit.config, data, tmp_path) == []
    et = ImageClassificationTrainer(_et_config(tmp_path / "b"))
    (trace,) = et.figure_callbacks(et.config, data, tmp_path)
    assert isinstance(trace, EnergyTraceCallback) and trace.csv_path == str(tmp_path / "energy_trace.csv")
    assert trace.probe_inputs.shape == (2, 32, 32, 3), "the first batch of the selection split"
    assert trace.as_figure is True and trace.skip_header_if_file_exists is False
    resumed = ImageClassificationTrainer(_et_config(tmp_path / "c", resume_interrupted=True))
    assert resumed.figure_callbacks(resumed.config, data, tmp_path)[0].skip_header_if_file_exists is True


def test_a_selection_split_that_cannot_be_read_costs_the_figure_and_not_the_run(world, tmp_path, caplog):
    class Broken:
        def __iter__(self):
            raise OSError("the selection split cannot be read")

    et = ImageClassificationTrainer(_et_config(tmp_path / "run"))
    assert et.figure_callbacks(et.config, types.SimpleNamespace(select_ds=Broken()), tmp_path) == []


def test_an_energy_transformer_run_writes_the_energy_trace_one_row_per_epoch(et_runs):
    vis = et_runs["on"].run_dir / "visualizations"
    rows = _read_rows(vis / "energy_trace.csv")
    header, body = rows[0], rows[1:]
    assert header[0] == "epoch" and header[1:] == [f"step_{i}" for i in range(len(header) - 1)] and len(header) > 2
    assert [row[0] for row in body] == ["0", "1"], "one row per epoch, written once, the header once"
    # The probe is re-synced to the live weights every epoch: the trace of epoch 2 is not the trace of epoch 1.
    assert body[0][1:] != body[1][1:]
    assert all(float(value) == float(value) and abs(float(value)) < 1e12 for row in body for value in row[1:])
    assert not list((et_runs["off"].run_dir).rglob("energy_trace.csv")), "figures off writes none"


def test_a_vit_run_writes_no_energy_trace(world, tmp_path):
    result = ImageClassificationTrainer(make_config(tmp_path / "run", epochs=1)).run()
    assert not list(result.run_dir.rglob("energy_trace.csv"))


def test_the_energy_trace_does_not_move_the_run_it_draws(et_runs):
    on, off, again = (et_runs[label].run_dir / "training_log.csv" for label in ("on", "off", "off_again"))
    # The control: two runs of the same request without the figure are byte equal, so a difference would be the figure's.
    assert off.read_bytes() == again.read_bytes()
    assert on.read_bytes() == off.read_bytes()
    numbers = [
        {key: value for key, value in json.loads((et_runs[label].run_dir / "results_summary.json").read_text()).items()
         if key in ("best_epoch", "test_metrics_best", "test_metrics_final", "success_value", "initial_loss")}
        for label in ("on", "off")
    ]
    assert numbers[0] == numbers[1] and numbers[0]["test_metrics_best"]


def _tiny_et_classifier():
    from dl_techniques.models.vision.energy_transformer.model import create_energy_transformer_classifier

    model = create_energy_transformer_classifier("tiny", (32, 32, 3), 4, 10)
    model.build((None, 32, 32, 3))
    return model


def test_the_trace_as_a_figure_restores_the_python_random_state_the_probe_build_advances(tmp_path):
    import random

    import numpy as np

    from train.common.pretrain_run import EnergyTraceCallback

    model = _tiny_et_classifier()
    batch = np.random.default_rng(0).uniform(0, 1, (2, 32, 32, 3)).astype("float32")

    def state_change(as_figure):
        callback = EnergyTraceCallback(batch, str(tmp_path / f"{as_figure}.csv"), as_figure=as_figure)
        callback.set_model(model)
        random.seed(1234)
        before = random.getstate()
        callback.on_epoch_end(0)
        return random.getstate() != before

    assert state_change(False) is True, "the control: the probe's fresh initialisers draw from Python's random"
    assert state_change(True) is False


def test_the_trace_as_a_figure_logs_a_failed_probe_and_the_default_still_raises(tmp_path, monkeypatch):
    import numpy as np

    from train.common.pretrain_run import EnergyTraceCallback

    model = _tiny_et_classifier()
    batch = np.zeros((2, 32, 32, 3), np.float32)

    def boom(self, backbone):
        raise RuntimeError("the probe cannot be built")

    monkeypatch.setattr(EnergyTraceCallback, "_build_probe", boom)
    soft = EnergyTraceCallback(batch, str(tmp_path / "soft.csv"), as_figure=True)
    soft.set_model(model)
    soft.on_epoch_end(0)  # logged, not raised
    assert not (tmp_path / "soft.csv").exists()
    hard = EnergyTraceCallback(batch, str(tmp_path / "hard.csv"))
    hard.set_model(model)
    with pytest.raises(RuntimeError, match="cannot be built"):
        hard.on_epoch_end(0)
