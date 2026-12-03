"""The ``object_detection`` task: the hooks, the two-part bar, real tiny runs through the real sequence, the refusals before the claim.

``train.api.tasks.object_detection.ObjectDetectionTrainer`` (plan-2026-11-29T183107-d5e5ea4c step 6) trains the library YOLOv12 (detection only) on stock
``compile`` and ``fit`` with the library detection loss, and judges the run twice: its best selection AP50 against what a prior detector and the
BatchNorm-calibrated untrained model score plus a margin, AND a floor on the number of classes it detects at the best epoch. A bar that an untrained model, a
prior detector, a model that emits nothing or a model that learned one class could meet is vacuous, so each is judged by the real ``judge`` with the numbers it
would produce, and one real run each way (above the bar, below it) goes through the real sequence on the tiny COCO-layout world of ``_detection_world``:

* the monitor ``val_map50`` reaches the CSV every epoch, the checkpoint and the stopper (the callback sits BEFORE them) and the checkpoint keeps the epoch of its
  HIGHEST value (the library would read the name as a metric to minimise: the direction is pinned);
* ``task.json`` is written before ``fit``, the record passes ``record_problems``, ``best_model.keras`` loads in a process that never imports ``train``;
* there is no ``train_step`` and no ``evaluate`` or ``predict`` call in the task or the run module;
* every refusal (a recipe-fixed value, a precision, a smoke run, a side off the stride, a variant with no bar row, a cache that does not exist, an ``init`` that
  is no run directory) exits 2
  with ``out`` unclaimed.

The runs train ``yolo12/n`` at 64 px (the smallest side it builds at) on 12 images with the recipe's batch patched to 4 and the bar's rows patched to what a
fixture can show; tests write only under ``tmp_path``. The resume is ``test_detection_resume.py``; the registration and the record tables are
``test_detection_task_wiring.py``.
"""

import ast
import inspect
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import keras
import numpy as np
import pytest

from train.api import cli, registry
from train.api.config import validate
from train.api.detection_models import MARGIN_ROWS
from train.api.predictor import record_problems
from train.api.tasks import BUILTIN_TASKS
from train.api.tasks import object_detection as task_module
from train.api.tasks.object_detection import ObjectDetectionConfig, ObjectDetectionTrainer, Verdict, judge, non_finite_terms
from train.api.trainer import REQUIRED_HOOKS, TaskTrainer
from train.common import detection_run

from . import _detection_world as W
from ._detection_world import recipe, request_of, rows, task_world as world  # noqa: F401  (``world`` and ``recipe`` are fixtures)
from ._dino_world import flatten_request, world as registered  # noqa: F401  (``registered`` is a fixture: an empty registry holding every built-in family and task)

# ---------------------------------------------------------------------
# The arithmetic of the bar (no model)
# ---------------------------------------------------------------------


def verdict(**changes) -> Verdict:
    asked = dict(best=0.30, prior=0.05, epoch_zero=0.10, margin=0.05, classes_hit=30, floor=25)
    asked.update(changes)
    return judge(**asked)


def test_a_run_above_the_larger_term_plus_the_margin_with_the_floor_met_passes_and_says_both():
    v = verdict()
    assert v.met and v.part1_met and v.part2_met and v.threshold == 0.10 + 0.05
    assert v.text.startswith("both parts met") and "30 classes" in v.text


@pytest.mark.parametrize(
    "best, prior, zero, margin, met",
    [
        (0.1501, 0.05, 0.10, 0.05, True),
        (0.15, 0.05, 0.10, 0.05, False),                               # 0.10 + 0.05 is 0.15000000000000002 in floats: 0.15 is just BELOW the threshold, not on it
        (0.375, 0.125, 0.25, 0.125, False),                            # exactly representable, the epoch-zero term the larger: the value IS the threshold, a tie misses (strict)
        (float(np.nextafter(0.10 + 0.05, 1.0)), 0.05, 0.10, 0.05, True),
        (0.12, 0.05, 0.10, 0.05, False),                               # epoch zero + margin binds: the margin ignored would pass it
        (0.20, 0.18, 0.10, 0.05, False),                               # the PRIOR binds over epoch zero (0.23): a run below a box at the centre misses
        (0.24, 0.18, 0.10, 0.05, True),
        (0.0, 0.0, 0.0, 0.005, False),                                 # a model that emits nothing: 0.0 is never above a threshold of 0.005
    ],
)
def test_part_one_is_strictly_above_the_larger_of_prior_and_epoch_zero_plus_the_margin(best, prior, zero, margin, met):
    v = verdict(best=best, prior=prior, epoch_zero=zero, margin=margin)
    assert v.part1_met is met and v.part2_met and v.met is met
    assert v.threshold == max(prior, zero) + margin
    assert ("part 1 missed" in v.text) is (not met) and "part 2" not in v.text


@pytest.mark.parametrize("prior, zero, margin", [(0.05, 0.10, 0.05), (0.18, 0.10, 0.05), (0.25, 0.125, 0.125), (0.0, 0.0, 0.005), (0.1, 0.1, 0.1)])
def test_part_one_is_strictly_above_a_threshold_the_value_equals_to_the_last_bit(prior, zero, margin):
    """A tie misses whatever the floats are: the best value is the threshold the verdict itself computes, and ``>=`` in part 1 would pass it (D-004)."""
    tie = max(prior, zero) + margin
    v = verdict(best=tie, prior=prior, epoch_zero=zero, margin=margin)
    assert v.threshold == tie and not v.part1_met and not v.met and "part 1 missed" in v.text
    assert verdict(best=float(np.nextafter(tie, 1.0)), prior=prior, epoch_zero=zero, margin=margin).part1_met


@pytest.mark.parametrize("hit, floor, met", [(25, 25, True), (24, 25, False), (0, 25, False), (79, 25, True)])
def test_part_two_is_the_class_floor_at_the_best_epoch(hit, floor, met):
    v = verdict(classes_hit=hit, floor=floor)
    assert v.part2_met is met and v.part1_met and v.met is met
    assert ("part 2 missed" in v.text) is (not met) and "part 1" not in v.text


def test_a_collapsed_model_with_a_high_ap_on_one_class_meets_part_one_only_and_misses():
    v = verdict(best=0.40, classes_hit=1)
    assert v.part1_met and not v.part2_met and not v.met
    assert "part 2 missed: 1 classes with ground truth have an AP50 above 0" in v.text and "floor is 25" in v.text


def test_a_run_that_meets_one_part_misses_and_a_run_that_meets_neither_names_both():
    both = verdict(best=0.0, classes_hit=0)
    assert not both.part1_met and not both.part2_met and "part 1 missed" in both.text and "part 2 missed" in both.text
    assert verdict(best=0.0).met is False and verdict(classes_hit=3).met is False


def test_a_class_count_that_was_not_read_misses_part_two_by_name():
    v = verdict(classes_hit=None)
    assert not v.part2_met and "was not read" in v.text


@pytest.mark.parametrize("prior, zero, named", [(float("nan"), 0.1, "prior"), (0.1, float("nan"), "epoch zero"), (float("inf"), 0.1, "prior")])
def test_a_bar_term_that_is_not_a_number_has_no_threshold_and_is_named(prior, zero, named):
    v = verdict(best=0.9, prior=prior, epoch_zero=zero)
    assert math.isnan(v.threshold) and not v.part1_met and not v.met and f"the {named}" in v.text
    assert non_finite_terms(prior, zero) and non_finite_terms(0.1, 0.2) == []


# ---------------------------------------------------------------------
# The hooks (no model)
# ---------------------------------------------------------------------


def bare_trainer(variant="n", epochs=60, **state) -> ObjectDetectionTrainer:
    """A trainer with no config and the state ``evaluate_and_report`` leaves (``object.__new__``: the constructor needs a config)."""
    trainer = object.__new__(ObjectDetectionTrainer)
    trainer.config = SimpleNamespace(model=f"yolo12/{variant}", epochs=epochs)
    trainer._prior, trainer._epoch_zero, trainer._classes_hit, trainer._loss = 0.02, 0.01, 30, None
    for key, value in state.items():
        setattr(trainer, key, value)
    return trainer


def test_the_trainer_supplies_every_required_hook_and_names_its_task_and_monitor():
    for name in REQUIRED_HOOKS:
        assert getattr(ObjectDetectionTrainer, name) is not getattr(TaskTrainer, name), name
    assert (ObjectDetectionTrainer.task, ObjectDetectionTrainer.success_metric) == ("object_detection", "val_map50")
    spec = next(s for s in BUILTIN_TASKS if s.name == "object_detection")
    assert spec.config_class.endswith(":ObjectDetectionConfig") and spec.function.endswith(":train_object_detection")


def test_the_monitor_is_the_val_twin_of_a_name_the_baseline_holds_and_the_key_is_a_compiled_name_only():
    trainer = bare_trainer()
    assert trainer.metric_names(None, None) == ["map50", "map5095"]
    assert trainer.epoch_line_metrics(None) == ("loss", "val_loss", "val_map50")
    assert detection_run.MAP_KEYS[0] == ObjectDetectionTrainer.success_metric == "val_map50"


def test_the_compile_options_set_jit_compile_off_explicitly():
    assert bare_trainer().compile_options(None, None) == {"jit_compile": False}


def test_the_library_reads_val_map50_as_a_metric_to_minimise_so_the_direction_is_pinned_in_the_config():
    """The control of D-005: unpinned, the checkpoint would keep the WORST epoch; the metric group pins ``max`` and refuses ``min``."""
    from train.common.callbacks import resolve_monitor_mode

    assert resolve_monitor_mode("val_map50") == "min"
    with pytest.raises(Exception, match="metric_args.watch_mode"):
        validate(ObjectDetectionConfig, {"out": "x", "model": "yolo12/n", "data": {"dataset": "coco"}, "metric_args": {"watch_mode": "min"}})


def test_success_value_is_the_nanmax_of_the_run_and_the_threshold_is_the_larger_term_plus_the_margin():
    trainer = bare_trainer(_prior=0.002, _epoch_zero=0.0005)
    trainer.config = SimpleNamespace(model="yolo12/n", epochs=60, transform_args=None, metric_args=None, debug_args=None)
    assert trainer.success_value({"val_map50": [0.1, 0.4, 0.2, float("nan")]}) == 0.4
    assert trainer.success_threshold(trainer.config) == pytest.approx(0.002 + MARGIN_ROWS["n"].margin)
    trainer._prior = 0.0001
    trainer._epoch_zero = 0.0099
    assert trainer.success_threshold(trainer.config) == pytest.approx(0.0099 + MARGIN_ROWS["n"].margin), "the epoch-zero term binds when it is larger"


def test_the_threshold_before_the_reporting_and_a_non_finite_term_are_refused_not_defaulted():
    with pytest.raises(RuntimeError, match="before the reporting"):
        bare_trainer(_prior=None).success_threshold(SimpleNamespace(model="yolo12/n", epochs=60))
    with pytest.raises(RuntimeError, match="no threshold"):
        bare_trainer(_prior=float("nan")).success_threshold(SimpleNamespace(model="yolo12/n", epochs=60))


def test_bar_is_met_refuses_a_threshold_the_verdict_does_not_agree_with():
    trainer = bare_trainer(_prior=0.002, _epoch_zero=0.001)
    config = trainer.config
    threshold = trainer.success_threshold(config)
    assert trainer.bar_is_met(config, threshold + 0.1, threshold) is True
    assert trainer.bar_is_met(config, threshold - 0.001, threshold) is False
    with pytest.raises(RuntimeError, match="is not the verdict's"):
        trainer.bar_is_met(config, 0.5, threshold + 0.01)


def test_a_variant_with_no_bar_row_and_too_many_epochs_are_refused_by_the_hook_before_the_claim(registered):
    from train.api.args import AutoContext, OptimArgs
    from train.api.errors import ConfigError, ConfigValidationError

    trainer = bare_trainer()
    context = AutoContext(family="yolo12", variant="n", dataset="coco", num_classes=5, image_size=64, defaults=registry.MODELS["yolo12"].recipe("coco", "n"))

    def config(model="yolo12/n", epochs=60, model_args=None):
        return SimpleNamespace(model=model, epochs=epochs, optim_args=OptimArgs().resolve_auto(context), model_args=model_args or {})

    trainer.check_model_args(config(), context)
    with pytest.raises(ConfigError, match="above 60"):
        trainer.check_model_args(config(epochs=61), context)
    with pytest.raises(ConfigError, match="no random-init control"):
        trainer.check_model_args(config(model="yolo12/m", epochs=10), context)
    with pytest.raises(ConfigValidationError, match="model_args.reg_max"):
        trainer.check_model_args(config(model_args={"reg_max": 8}), context)


def test_the_task_and_the_run_module_hold_no_train_step_and_no_evaluate_or_predict_call():
    """The monitor is read by the instrument and the sequence's own validation; a second path (``model.evaluate``, ``predict``) would be a second instrument."""
    for module in (task_module, detection_run):
        tree = ast.parse(inspect.getsource(module))
        defined = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        called = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        assert not defined & {"train_step", "test_step", "predict_step"}, module.__name__
        assert not called & {"evaluate", "test_on_batch", "predict", "predict_on_batch", "train_on_batch"}, (module.__name__, called)


def test_the_module_imports_no_tensorflow_and_no_keras():
    code = "import sys, train.api.tasks.object_detection; print(sorted(m for m in ('tensorflow', 'keras', 'pycocotools') if m in sys.modules))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ":".join(sys.path)})
    assert done.returncode == 0, done.stderr[-400:]
    # `train.api` imports `dl_techniques` for its logger, which may load keras for every task alike; the task module adds none of its own (checked by the help census).
    assert "tensorflow" not in done.stdout and "pycocotools" not in done.stdout, done.stdout


# ---------------------------------------------------------------------
# The refusals before the claim: exit 2, `out` unclaimed
# ---------------------------------------------------------------------


REFUSALS = [
    ({"optim_args.lr": 0.1}, "optim_args.lr"),
    ({"batch_size": 5}, "batch_size"),
    ({"precision": "mixed_float16"}, "precision"),
    ({"debug_args.smoke": True}, "Invalid value for 'debug_args.smoke'"),  # the task's own line: the engine's epochs rule also says "smoke" and fires when the task's does not
    ({"transform_args.image_size": 100}, "multiple of 32"),
    ({"metric_args.watch_mode": "min"}, "watch_mode"),
    ({"metric_args.watch_metric": "val_loss"}, "watch_metric"),
    ({"epochs": 61}, "above 60"),
    ({"model": "yolo12/m"}, "Unknown variant 'm'"),
    ({"analysis_args.conformal_alpha": 0.1}, "conformal"),
    ({"model_args": {"reg_max": 8}}, "model_args.reg_max"),
    ({"data.cache_dir": "no_such_cache_directory_anywhere"}, "not ready"),
    ({"init": "somewhere"}, "somewhere does not exist"),  # `init` is taken since step 8 (test_detection_init.py); a source that is no run directory is refused
]


@pytest.mark.parametrize("changes, said", REFUSALS, ids=[next(iter(c)) for c, _ in REFUSALS])
def test_a_bad_request_exits_two_naming_the_key_and_claims_nothing(recipe, world, tmp_path, capsys, changes, said):
    out = tmp_path / "run"
    changes = {key: (str(tmp_path / value) if key == "data.cache_dir" else value) for key, value in changes.items()}
    code = cli.main(["object_detection", *flatten_request(request_of(world, out, **changes))])
    assert code == 2 and not out.exists(), "a refusal leaves no claimed directory"
    assert said in capsys.readouterr().err


def test_a_bad_request_for_a_smoke_run_is_refused_by_the_configs_own_validation_and_not_left_to_the_engine(world, tmp_path):
    """Without the task's line a smoke request reaches the engine, whose epochs rule refuses it only because the request typed ``epochs``: ``debug_args.smoke`` alone would run."""
    from train.api.errors import ConfigValidationError

    asked = request_of(world, tmp_path / "run", **{"debug_args.smoke": True})
    with pytest.raises(ConfigValidationError, match="Invalid value for 'debug_args.smoke'.*caps the train pool with data.max_samples"):
        validate(ObjectDetectionConfig, asked)


def test_a_selection_split_with_no_non_crowd_annotation_is_refused_before_the_claim(recipe, world, tmp_path, monkeypatch):
    """The cache's slim ground truth is read before the claim: a crowd region is an ignore region, so a set of crowd boxes has nothing to score."""
    import shutil

    from train.api.errors import ConfigError

    cache = tmp_path / "cache"
    shutil.copytree(world.cache, cache)
    gt = next(cache.glob("*/select_gt.json"))
    document = json.loads(gt.read_text())
    for annotation in document["annotations"]:
        annotation["iscrowd"] = 1
    gt.write_text(json.dumps(document))
    asked = request_of(world, tmp_path / "run", **{"data.cache_dir": str(cache)})
    with pytest.raises(ConfigError, match="no non-crowd annotation"):
        ObjectDetectionTrainer(validate(ObjectDetectionConfig, asked)).describe_data(validate(ObjectDetectionConfig, asked))
    assert not (tmp_path / "run").exists()


# ---------------------------------------------------------------------
# Two real runs through the real sequence
# ---------------------------------------------------------------------


class Spy(ObjectDetectionTrainer):
    """The trainer under test with a record of what the sequence built: the callback list and what existed when ``fit`` began."""

    seen = {}

    def _callbacks(self, config, data, run_dir, *rest):
        epoch_line, callbacks = super()._callbacks(config, data, run_dir, *rest)
        outer = type(self)

        class AtTrainBegin(keras.callbacks.Callback):
            def on_train_begin(self, logs=None):
                outer.seen["task_json_at_train_begin"] = (Path(run_dir) / "task.json").is_file()

        callbacks.append(AtTrainBegin())
        outer.seen["callbacks"] = list(callbacks)
        return epoch_line, callbacks


def run_with(world, out, patch, **changes):
    Spy.seen = {}
    config = validate(ObjectDetectionConfig, request_of(world, out, **changes))
    result = Spy(config).run()
    return result, dict(Spy.seen)


@pytest.fixture(scope="module")
def passing(world, registered):
    """One run whose bar is cleared by construction (a margin of -1 and a floor of 0): the files and the numbers of a finished run."""
    with pytest.MonkeyPatch.context() as patch:
        W.patch_the_recipe(patch, margin=-1.0, floor=0)
        out = world.root / "passing"
        result, seen = run_with(world, out, patch)
    return SimpleNamespace(result=result, seen=seen, out=out, summary=json.loads((out / "results_summary.json").read_text()), record=json.loads((out / "task.json").read_text()))


@pytest.fixture(scope="module")
def missing(world, registered):
    """One run whose bar cannot be cleared (a margin of 0.9): it must miss, be kept and say which part."""
    with pytest.MonkeyPatch.context() as patch:
        W.patch_the_recipe(patch, margin=0.9, floor=2)
        out = world.root / "missing"
        code = cli.main(["object_detection", *flatten_request(request_of(world, out, epochs=1))])
    return SimpleNamespace(code=code, out=out, summary=json.loads((out / "results_summary.json").read_text()))


def test_a_run_above_the_bar_succeeds_and_writes_the_files_of_a_run(passing):
    assert passing.result.success is True and passing.summary["success"] is True and passing.summary["status"] == "ok"
    names = {p.name for p in passing.out.iterdir()}
    assert {"best_model.keras", "final_model.keras", "results_summary.json", "task.json", "training_log.csv", "config.json"} <= names
    assert passing.summary["epochs_run"] == W.TASK_EPOCHS and passing.summary["task"] == "object_detection" and passing.summary["dataset"] == "coco"


def test_the_monitor_reaches_the_csv_every_epoch_with_its_twin_and_the_loss(passing):
    table = rows(passing.out)
    assert [r["epoch"] for r in table] == [str(e) for e in range(W.TASK_EPOCHS)]
    for key in ("loss", "val_loss", "val_map50", "val_map5095"):
        assert key in table[0] and all(math.isfinite(float(r[key])) for r in table), key
    assert all(0.0 <= float(r["val_map50"]) <= 1.0 for r in table)


def test_the_callback_sits_before_the_stopper_the_checkpoint_and_the_csv_logger_and_both_stoppers_read_the_key_to_maximise(passing):
    callbacks = passing.seen["callbacks"]
    index = {name: [i for i, c in enumerate(callbacks) if type(c).__name__ == name] for name in
             ("MapCallback", "EarlyStopping", "AtomicModelCheckpoint", "EpochCSVLogger")}
    assert all(len(v) == 1 for v in index.values()), index
    assert index["MapCallback"][0] < min(index["EarlyStopping"] + index["AtomicModelCheckpoint"] + index["EpochCSVLogger"])
    stopper, checkpoint = callbacks[index["EarlyStopping"][0]], callbacks[index["AtomicModelCheckpoint"][0]]
    for callback in (stopper, checkpoint):
        assert callback.monitor == "val_map50" and callback.monitor_op(1.0, 0.5) and not callback.monitor_op(0.5, 1.0), "the direction is max, not the library's min"


def test_task_json_is_written_before_fit_and_the_record_is_valid_and_names_the_worlds_classes(passing):
    assert passing.seen["task_json_at_train_begin"] is True
    assert record_problems(passing.record) == []
    assert passing.record["task"] == "object_detection" and passing.record["class_names"] == list(W.CLASS_NAMES)
    assert passing.record["input_size"] == [W.TASK_SIZE, W.TASK_SIZE] and passing.record["reg_max"] == 16 and passing.record["strides"] == [8, 16, 32]
    assert passing.record["normalize"] == "unit" and passing.record["mean"] == [0.0] * 3 and passing.record["std"] == [1.0] * 3


def test_the_summary_holds_both_parts_of_the_bar_and_the_numbers_behind_them(passing):
    summary, bar = passing.summary, passing.summary["bar"]
    assert summary["success_metric"] == "val_map50" and summary["success_value"] == max(float(r["val_map50"]) for r in rows(passing.out))
    assert bar["met"] is True and bar["part1"]["met"] is True and bar["part2"]["met"] is True
    assert bar["part1"]["success_threshold"] == summary["success_threshold"] == pytest.approx(
        max(summary["prior"]["map50"], summary["epoch_zero"]["map50"]) - 1.0)
    assert summary["margin"]["value"] == -1.0 and summary["floor"]["value"] == 0 and summary["floor"]["classes_with_ground_truth"] == len(W.CLASS_NAMES)
    assert summary["best_epoch"] == int(np.argmax([float(r["val_map50"]) for r in rows(passing.out)])) + 1, "the epoch of the HIGHEST value"
    assert summary["selection"]["best_epoch"] == summary["best_epoch"] and summary["monitor"] == "val_map50" and summary["monitor_mode"] == "max"
    assert abs(summary["best_epoch_reread"]["map50"] - summary["success_value"]) < 1e-3, "the best weights read again are the epoch the CSV logged"


def partial_forward_of(data):
    """``forward_for(model, training=False)``: the instrument's forward of a model that detects the ground truth of only the FIRST k classes with boxes in the selection split, k from 1 to one
    fewer than the classes with boxes, chosen by a digest of the model's weights (so each epoch's weights read their own k and the best epoch's reread, by the same function, reads the same one).
    Training-mode forwards (the calibration) stay the real ones."""
    import hashlib

    real = detection_run.compiled_forward
    truth = W.truth_detections(data)
    present = sorted({int(d[4]) for image in truth for d in image})
    size, classes = data.input_shape[0], len(W.CLASS_NAMES)
    assert len(present) >= 3, "the fixture needs classes to tell the counts apart"

    def forward_for(model, training=False):
        if training:
            return real(model, training=True)
        digest = int(hashlib.sha256(b"".join(np.ascontiguousarray(w).tobytes() for w in model.get_weights())).hexdigest(), 16)
        kept = set(present[: 1 + digest % (len(present) - 1)])
        return W.StubForward(data, [W.encode_detections([d for d in image if int(d[4]) in kept], size, classes) for image in truth])

    return forward_for


@pytest.fixture(scope="module")
def partial(world, registered):
    """A run whose instrument reads :func:`partial_forward_of` (some classes detected, not all, not none), through the real sequence, with the bar cleared by construction."""
    forward_for = partial_forward_of(W.built_data(world.coco, world.cache))
    with pytest.MonkeyPatch.context() as patch:
        W.patch_the_recipe(patch, margin=-1.0, floor=0)
        patch.setattr(detection_run, "compiled_forward", forward_for)
        out = world.root / "partial"
        result, seen = run_with(world, out, patch)
    return SimpleNamespace(result=result, out=out, forward_for=forward_for, summary=json.loads((out / "results_summary.json").read_text()))


def test_part_two_counts_the_classes_above_zero_of_the_best_weights_read_again_and_not_the_classes_with_ground_truth(world, partial):
    """Review pass 1 (R1) and pass 2 (S6). ``judge`` is tested on typed numbers and ``classes_above_zero`` as a function, but nothing tested that the NUMBER the task hands to ``judge`` is that count: a
    refactor that passed ``classes_with_ground_truth`` (or the count at another epoch) shipped green (3 tests passed under that mutant, whose summary read 5 classes above 0 at an AP50
    of 0.0) and let a collapsed detector clear part 2. The first fix read the best weights again but on a run whose weights hit 0 classes, so a count of 0 from anywhere (a constant, the count at
    epoch zero) passed too (mutant M0 survived 4 of 4 tests). Here the run's instrument detects SOME classes (``partial_forward_of``: at least one, not all, a different number for different
    weights), the best weights the run saved are read AGAIN in this process by the instrument, and the count of part 2 and of ``best_epoch_reread`` must be that count, which must lie strictly
    between 0 and the classes with ground truth (so neither a count that is too low nor one that is too high can pass)."""
    data = W.built_data(world.coco, world.cache)
    loaded = keras.models.load_model(partial.out / "best_model.keras")
    again = detection_run.map_of(loaded, data.select_ds, detection_run.ground_truth_of(data), forward=partial.forward_for(loaded))
    hit, with_truth = detection_run.classes_above_zero(again.per_class), detection_run.classes_with_ground_truth(again.per_class)
    assert 1 <= hit < with_truth == partial.summary["floor"]["classes_with_ground_truth"], f"the fixture cannot tell the counts apart: {hit} classes above 0 of {with_truth} with ground truth"
    part2 = partial.summary["bar"]["part2"]
    assert part2["classes_above_zero"] == hit, f"part 2 counted {part2['classes_above_zero']} classes, the best weights read again hit {hit}"
    assert partial.summary["best_epoch_reread"]["classes_above_zero"] == hit
    # Review pass 2 (S2, D-093): the summary also holds the AP50 of each class, so the night can compare class by class with its recomputation on the CPU.
    stored = partial.summary["best_epoch_reread"]["per_class_ap50"]
    assert stored == {str(cat): (float(value) if math.isfinite(value) else None) for cat, value in sorted(again.per_class.items())}
    assert sum(1 for value in stored.values() if value is not None and value > 0.0) == hit


def test_epoch_zero_is_the_calibrated_clones_and_its_numbers_are_in_the_sidecar_and_the_summary(passing):
    summary = passing.summary
    assert summary["initial_loss_sanity_eval"]["loss"] == pytest.approx(summary["epoch_zero"]["loss"]) and summary["init_scale_warning"] is None
    assert 0.1 < summary["initial_loss_ratio"] < 10.0, "a settled clone reads near 1; a saturated eval pass would read in the millions"
    sidecar = json.loads((passing.out / "checkpoints" / "fit_state.json").read_text())
    assert sidecar["initial"]["metrics"].keys() >= {"loss", "map50", "map5095"} and sidecar["initial"]["metrics"]["map50"] == summary["epoch_zero"]["map50"]


def test_the_test_split_is_scored_by_the_same_instrument_for_the_best_and_the_last_weights(passing):
    best, final = passing.summary["test_metrics_best"], passing.summary["test_metrics_final"]
    assert set(best) == set(final) == {"map50", "map5095"} and all(0.0 <= v <= 1.0 for v in (*best.values(), *final.values()))
    assert passing.summary["best_checkpoint_load_error"] is None
    assert passing.summary["n_test"] == W.VAL_IMAGES and passing.summary["n_val"] == W.N_SELECT and passing.summary["n_train"] == W.N_FIT


def test_best_model_keras_loads_in_a_process_that_never_imports_train_and_gives_the_models_output(passing, tmp_path):
    """The loss is the library's (no wrapper class in ``train``), so the file loads wherever ``dl_techniques`` does."""
    probe = np.random.default_rng(0).random((2, W.TASK_SIZE, W.TASK_SIZE, 3)).astype(np.float32)
    np.save(tmp_path / "probe.npy", probe)
    code = textwrap.dedent(f"""
        import os, sys
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import numpy as np, keras
        import dl_techniques.models.vision.yolo12.multitask
        import dl_techniques.losses.yolo12_multitask_loss
        model = keras.models.load_model({str(passing.out / 'best_model.keras')!r})
        out = model(np.load({str(tmp_path / 'probe.npy')!r}), training=False)
        np.save({str(tmp_path / 'out.npy')!r}, np.asarray(out))
        print("TRAIN_IMPORTED" if "train" in sys.modules else "NO_TRAIN", tuple(out.shape))
    """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(Path(task_module.__file__).parents[3]), "HOME": str(Path.home()), "MPLBACKEND": "Agg"})
    assert done.returncode == 0, done.stderr[-800:]
    assert "NO_TRAIN" in done.stdout and "(2, 84, 69)" in done.stdout, done.stdout
    again = keras.models.load_model(passing.out / "best_model.keras")
    assert np.allclose(np.load(tmp_path / "out.npy"), np.asarray(again(probe, training=False)), atol=1e-5)


def test_a_run_below_the_bar_is_kept_exits_one_and_names_the_part(missing):
    assert missing.code == 1
    names = {p.name for p in missing.out.iterdir()}
    assert {"best_model.keras", "final_model.keras", "results_summary.json", "task.json"} <= names, "the training is kept"
    summary = missing.summary
    assert summary["success"] is False and summary["bar"]["met"] is False and summary["bar"]["part1"]["met"] is False
    assert "part 1 missed" in summary["bar"]["verdict"] and summary["margin"]["value"] == 0.9
    assert summary["bar"]["part2"]["floor"] == 2, "the floor of the patched row"


# ---------------------------------------------------------------------
# The per-epoch box overlay (plan 0cf2bb0d step 6)
# ---------------------------------------------------------------------


def test_the_hook_returns_the_overlay_callback_and_costs_only_the_figure_when_the_data_cannot_give_a_batch(world, registered, recipe, tmp_path):
    from train.common.classification_viz import EpochFigureCallback

    config = validate(ObjectDetectionConfig, request_of(world, tmp_path / "run"))
    data = W.built_data(world.coco, world.cache)
    trainer = ObjectDetectionTrainer(config)
    (callback,) = trainer.figure_callbacks(config, data, tmp_path)
    assert isinstance(callback, EpochFigureCallback) and callback.label == "detection overlay"
    assert trainer.figure_callbacks(config, None, tmp_path) == [], "no data: logged, not raised"


def test_a_run_writes_the_overlay_every_epoch_and_the_figure_does_not_move_the_run_it_draws(passing, world, registered):
    """Instrument-equal: ``training_log.csv`` of the run with the figure equals the run of ``passing`` (the same request without it), and the control, a
    second run without it, equals ``passing`` too; the figure's files are there only in the first."""
    with pytest.MonkeyPatch.context() as patch:
        W.patch_the_recipe(patch, margin=-1.0, floor=0)
        _, _ = run_with(world, world.root / "overlay_on", patch, **{"analysis_args.figures": True})
        _, _ = run_with(world, world.root / "overlay_control", patch)
    on, control = world.root / "overlay_on", world.root / "overlay_control"
    names = sorted(p.name for p in (on / "visualizations").glob("epoch_*_detections.png"))
    assert names == [f"epoch_{n:03d}_detections.png" for n in range(1, W.TASK_EPOCHS + 1)]
    assert all((on / "visualizations" / name).stat().st_size > 5000 for name in names)
    assert not (control / "visualizations").exists() and not list(passing.out.glob("visualizations/epoch_*"))
    log = lambda out: (out / "training_log.csv").read_bytes()  # noqa: E731
    assert log(control) == log(passing.out), "the control pair differs: the instrument has no power"
    assert log(on) == log(passing.out)
