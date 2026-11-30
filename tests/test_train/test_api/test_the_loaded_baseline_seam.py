"""``TaskTrainer.loaded_baseline(config, model, data)``: the one hook a task whose monitor is not a compiled metric needs.

Plan d5e5ea4c (Phase 4m) step 3, D-013 and D-028. Under ``init`` the sequence's epoch zero used to call
``init_from.evaluate_loaded`` (``model.evaluate`` over the selection split) for every task, which can report ``loss``
and the compiled metrics and nothing else: a detection run whose monitor is a mAP written by a callback was refused
with "not a metric the compiled model reports". The hook answers what the loaded weights' epoch zero is:

* the DEFAULT is the very call the sequence made before, with the same three arguments (``model``, ``data``, the
  task's ``initial_loss_hint``) and the answer returned as it came, so no earlier task moves a byte;
* a task that overrides it reaches the run's baseline, the sidecar's ``initial.metrics`` and
  ``init_from.loaded_value`` with every key it answers (the detection task's ``map50``);
* without ``init`` the hook is never asked: ``initial_loss_check`` answers, as it did;
* there is ONE hook and ONE call site (a second hook, or a second direct call of ``evaluate_loaded``, would let two
  epoch-zero paths drift).

The keyword set of the one ``fit`` call is pinned by ``test_the_sequence_seams_default_to_nothing`` (``FIT_KWARGS``)
and is not touched here. The tests write only under ``tmp_path``; no model is trained.
"""

import inspect
import json
import re
import types
from pathlib import Path

import pytest

import train.api as train_api
import train.api.run_sequence as run_sequence
from train.api import init_from
from train.api.errors import ConfigError
from train.api.run_sequence import Run
from train.api.trainer import TaskTrainer

from .test_the_validation_stream_seam import shipped_trainers

HINT = "Lower optim_args.lr, or check the data."
#: The tasks that override ``loaded_baseline`` (class names). The detection task joined in plan-2026-11-29T183107-d5e5ea4c step 8: its monitor is a mAP
#: the instrument computes, which ``model.evaluate`` cannot report.
OVERRIDERS = {"ObjectDetectionTrainer"}


class Stub(TaskTrainer):
    """A trainer with only what ``epoch_zero`` touches; ``loaded_baseline`` is the base class's unless a subclass sets one.

    :ivar calls: ``(hook name, arguments)`` of every epoch-zero question the sequence asked.
    """

    initial_loss_hint = HINT

    def __init__(self):  # the base ``__init__`` wants a config the epoch-zero stage never reads
        self.calls = []

    def initial_loss_check(self, config, model, data):
        self.calls.append(("initial_loss_check", (config, model, data)))
        return {"loss": 2.0, "accuracy": 0.1}, 1.5, False

    def _check_success_metric(self, choices, where, claimed):
        self.success_choices = list(choices)

    def _summary_head(self, *args, **kwargs):
        return {"head": True}


class Answering(Stub):
    """A task that overrides the hook: the loss and a metric no compiled model reports."""

    answer = {"loss": 3.0, "map50": 0.25, "map5095": 0.125}

    def loaded_baseline(self, config, model, data):
        self.calls.append(("loaded_baseline", (config, model, data)))
        return dict(self.answer)


def make_run(trainer, tmp_path, *, init, monitor):
    """A ``Run`` at the start of its epoch-zero stage: a fresh run (``resume`` None) with a model and data stand-in."""
    config = types.SimpleNamespace(metric_args=types.SimpleNamespace(watch_metric=monitor), init=init)
    run_dir = tmp_path / "run"
    run = Run(
        trainer=trainer, family="f", variant="v", run_dir=run_dir, facts=None, config=config, context=None,
        resume=None, complete=None, sidecar_path=run_dir / "checkpoints" / "fit_state.json", experiment_name="e",
    )
    run.model = object()
    run.data = types.SimpleNamespace(n_train=3, n_select=2, n_test=1)
    return run


def initial_metrics(run):
    return json.loads(run.sidecar_path.read_text())["initial"]


# ---------------------------------------------------------------------
# The default is the old call
# ---------------------------------------------------------------------


def test_the_default_is_the_old_call_with_the_models_data_and_the_tasks_hint(monkeypatch):
    seen, answer = [], {"loss": 1.0}
    monkeypatch.setattr(init_from, "evaluate_loaded", lambda *args: seen.append(args) or answer)
    model, data = object(), object()
    assert Stub().loaded_baseline(None, model, data) is answer
    (args,) = seen
    assert len(args) == 3 and args[0] is model and args[1] is data and args[2] == HINT


def test_the_hook_takes_the_config_the_model_and_the_data_and_nothing_else():
    assert list(inspect.signature(TaskTrainer.loaded_baseline).parameters) == ["self", "config", "model", "data"]


def test_no_shipped_task_overrides_the_hook_but_the_ones_named():
    trainers = shipped_trainers()
    assert len(trainers) >= 9, sorted(trainers)
    overriding = {name for name, cls in trainers.items() if cls.loaded_baseline is not TaskTrainer.loaded_baseline}
    assert overriding == OVERRIDERS, "a task that overrides the hook joins OVERRIDERS in the step that adds it"


def test_a_default_task_under_init_gets_the_sequences_old_answer_at_every_place_it_lands(monkeypatch, tmp_path):
    answer = {"loss": 1.25, "accuracy": 0.5}
    monkeypatch.setattr(init_from, "evaluate_loaded", lambda model, data, hint: dict(answer))
    trainer = Stub()
    run = make_run(trainer, tmp_path, init="a-source", monitor="val_accuracy")
    run_sequence.epoch_zero(run)
    assert run.baseline == answer
    assert run.initial_ratio is None and run.init_warning is None
    assert initial_metrics(run) == {"metrics": answer, "ratio": None, "warned": None}
    assert trainer.calls == [], "the default hook is not the task's initial_loss_check"


# ---------------------------------------------------------------------
# A task that overrides it
# ---------------------------------------------------------------------


def test_an_override_reaches_the_runs_baseline_the_sidecar_and_the_monitor_check(tmp_path):
    trainer = Answering()
    run = make_run(trainer, tmp_path, init="a-source", monitor="val_map50")
    run_sequence.epoch_zero(run)
    assert run.baseline == Answering.answer
    assert run.initial_ratio is None and run.init_warning is None
    assert initial_metrics(run)["metrics"] == Answering.answer
    (name, (config, model, data)), = trainer.calls
    assert name == "loaded_baseline"
    assert config is run.config and model is run.model and data is run.data
    assert "val_map50" in trainer.success_choices and "map5095" in trainer.success_choices
    assert run.summary_head == {"head": True}


def test_loaded_value_reads_the_overrides_key_from_the_sidecar(tmp_path):
    trainer = Answering()
    run = make_run(trainer, tmp_path, init="a-source", monitor="val_map50")
    run_sequence.epoch_zero(run)
    assert init_from.loaded_value(run.config, run.run_dir, "map50") == 0.25
    assert init_from.loaded_value(run.config, run.run_dir, "map50", net_of=0.05) == pytest.approx(0.20)
    assert init_from.loaded_value(run.config, run.run_dir, "loss") == 3.0


def test_the_default_still_refuses_a_monitor_the_compiled_model_does_not_report(monkeypatch, tmp_path):
    """What the hook is for: the same monitor is refused under the default and accepted under the override."""
    monkeypatch.setattr(init_from, "evaluate_loaded", lambda model, data, hint: {"loss": 1.0})
    run = make_run(Stub(), tmp_path, init="a-source", monitor="val_map50")
    with pytest.raises(ConfigError, match="not a metric the compiled model reports"):
        run_sequence.epoch_zero(run)


def test_without_init_the_hook_is_never_asked(monkeypatch, tmp_path):
    def forbidden(*args):
        raise AssertionError("evaluate_loaded was called for a run without init")

    monkeypatch.setattr(init_from, "evaluate_loaded", forbidden)
    trainer = Answering()
    run = make_run(trainer, tmp_path, init=None, monitor="val_accuracy")
    run_sequence.epoch_zero(run)
    assert [name for name, _ in trainer.calls] == ["initial_loss_check"]
    assert run.baseline == {"loss": 2.0, "accuracy": 0.1}
    assert run.initial_ratio == 1.5 and run.init_warning is False


# ---------------------------------------------------------------------
# One hook, one call site
# ---------------------------------------------------------------------


def test_there_is_one_hook_and_the_sequence_asks_it_once():
    assert [name for name in dir(TaskTrainer) if "loaded" in name] == ["loaded_baseline"]
    source = inspect.getsource(run_sequence)
    assert source.count("loaded_baseline(") == 1
    assert "evaluate_loaded" not in source


def test_the_only_call_of_evaluate_loaded_in_the_api_is_the_hooks_default():
    package = Path(train_api.__file__).parent
    sites = []
    for path in sorted(package.rglob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"\bevaluate_loaded\(", line) and not line.lstrip().startswith(("def ", "#")):
                sites.append((path.name, number))
    assert [name for name, _ in sites] == ["trainer.py"], sites
