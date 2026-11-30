"""``init`` for the ``object_detection`` task: a detection run seeds a detection run of its own family, and no other pair is taken.

plan-2026-11-29T183107-d5e5ea4c Step 8 (D-013, D-014, D-064 to D-066). The family row declares the three class branches of the detection head
(``TransferSpec.head``; Step 5 measured 66 reset and 616 copied for ``n`` at 80 classes either way), ``HEAD_KEYS["object_detection"]`` says the head
means its class NAMES, and the task answers the engine's epoch zero under ``init`` with the instrument's reading of the LOADED weights (the shared hook
``TaskTrainer.loaded_baseline``; the weights are trained, so nothing is calibrated). Pinned here:

* ``preclaim`` (fake source directories, nothing claimed): every other task's source into a detection run and a detection source into every other
  family are refused by name with the engine's declared-sources sentence, on the API and on the command line (exit 2, no device made);
* ``transfer`` (real tiny models saved as archives, the engine's own ``init_from.transfer``): the same classes at another size copy every weight, a
  class change in either direction resets exactly the three class branches and copies the rest, the same count under other names resets them too, and
  another variant is refused with nothing assigned (the counts are derived here from the model's own paths and printed as ``CENSUS`` lines);
* ``split``: the source's seeded fit images counted among this run's selection images, against an oracle that reads the image ids of two real caches;
* ``loaded`` (the hook on a real model): the reading is the model's as it is (no calibration, the live weights untouched), its loss equals an
  independent eager forward and loss, and a non-finite reading is refused;
* ``wire`` (one real tiny source run and one real tiny run started from it, CPU, the world of ``_detection_world``): every weight ``fit`` starts from
  is the source's, the epoch zero of the second run is the source's own best selection reading (not the calibrated clone's), the bar's epoch-zero term
  is that reading and the summary records it as ``loaded_success_value``.

Tests write only under ``tmp_path``.
"""

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import keras
import numpy as np
import pytest

from dl_techniques.utils.logger import logger
from train.api import detection_models as dm, init_from, predictor, registry
from train.api.config import validate
from train.api.detection_args import BOX_FORMAT, DECODE, REG_MAX, RESIZE, STRIDES
from train.api.errors import ConfigError
from train.api.tasks.image_classification import train_image_classification
from train.api.tasks.object_detection import ObjectDetectionConfig, ObjectDetectionTrainer, train_object_detection
from train.api.trainer import TaskTrainer
from train.common import detection_data, detection_run

from . import _detection_world as W
from ._dino_world import flatten_request, world as registered  # noqa: F401  (``registered`` is a fixture: an empty registry holding every built-in family and task)
from .test_init_from_runs import CLASSIFIER, DRIVER, RECORD_KINDS, REPO_ROOT, archive_weights, check_copied, record_of, started_weights, write_source

TASK, FAMILY = "object_detection", "yolo12"
#: The one sentence of a pair the row does not declare: both sides named, then what the target takes.
DECLARED = r"yolo12 takes weights from yolo12 \(object_detection\)$"
#: The class-dependent weights of the head, found by their paths and never by the declaration under test.
HEAD = r"^detection_head/cls_branch_[0-2]/"


# ---------------------------------------------------------------------
# The worlds: a real tiny detector, its record and its archive
# ---------------------------------------------------------------------


def names(count: int) -> List[str]:
    return [f"k{index}" for index in range(count)]


def model_of(classes: int, side: int = 64, variant: str = "n") -> Any:
    keras.backend.clear_session()
    return dm.create_yolo12_detector(variant=variant, num_classes=classes, input_shape=(side, side, 3))


def record_for(class_names: List[str], side: int = 64, variant: str = "n") -> Dict[str, Any]:
    return predictor.build_detection_record(
        model=f"{FAMILY}/{variant}", family=FAMILY, variant=variant, input_size=[side, side], channels=3, class_names=class_names, reg_max=REG_MAX,
        strides=list(STRIDES), box_format=BOX_FORMAT, resize=RESIZE, decode=DECODE)


def saved_source(root: Path, classes: int = 5, side: int = 64, variant: str = "n", class_names: List[str] = None) -> Tuple[init_from.Source, Any]:
    """``(the Source the engine reads, the model it holds)``: a real detector saved as ``best_model.keras`` beside its record."""
    model = model_of(classes, side, variant)
    record = record_for(class_names or names(classes), side, variant)
    write_source(root, record, {})
    model.save(root / "best_model.keras")
    config = json.loads((root / "config.json").read_text())
    return init_from.Source(root, record, config, init_from.file_sha256(root / "best_model.keras"), None, {}), model


def weights_of(model: Any) -> Dict[str, np.ndarray]:
    return {variable.path: np.array(variable) for variable in model.weights}


def head_paths(model: Any) -> List[str]:
    import re

    return sorted(variable.path for variable in model.weights if re.search(HEAD, variable.path))


def transfer(source: init_from.Source, target: Any, class_names: List[str], side: int = 64, variant: str = "n") -> Dict[str, Any]:
    return init_from.transfer(source, target, TASK, FAMILY, variant, record_for(class_names, side, variant))


def census(label: str, block: Dict[str, Any]) -> None:
    moved = block["transfer"]
    logger.info(f"CENSUS yolo12 | {label} | copied {moved['copied']} resampled {len(moved['resampled'])} reset {len(moved['reset'])} "
                f"grown {len(moved['grown'])} dropped {len(moved['dropped'])}")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("detection_init")
    built = W.write_world(root / "coco")
    W.built_cache(built, root / "cache")
    return SimpleNamespace(coco=built, root=root, cache=root / "cache")


@pytest.fixture()
def recipe(monkeypatch, registered):
    """The production tables as the tiny world needs them (a batch of 4, a margin and a floor for 5 classes): a test patches a row, never a knob."""
    W.patch_the_recipe(monkeypatch)


def request_of(world, out, **changes):
    return W.task_request(world.coco, world.cache, out, **changes)


# ---------------------------------------------------------------------
# preclaim: the declarations, and every pair the row does not take
# ---------------------------------------------------------------------


def test_the_head_is_the_class_names_and_a_head_of_other_names_is_not_the_sources():
    assert init_from.HEAD_KEYS[TASK] == ("class_names",)
    record = record_for(names(5))
    assert init_from.head_differs(TASK, record, record_for(names(5))) is False
    assert init_from.head_differs(TASK, record, record_for(names(3))) is True
    assert init_from.head_differs(TASK, record, record_for(list(reversed(names(5))))) is True, "the same five outputs in another order are another head"
    assert init_from.head_differs(TASK, record, record_for(names(5), side=96)) is False, "another size leaves the head's meaning alone"


def test_the_task_states_the_identity_and_the_scaling_of_its_record_and_overrides_every_init_hook(registered):
    for hook in ("init_identity", "init_overlap", "loaded_baseline"):
        assert getattr(ObjectDetectionTrainer, hook) is not getattr(TaskTrainer, hook), hook
    identity = ObjectDetectionTrainer.init_identity(object.__new__(ObjectDetectionTrainer), None, None)
    assert identity == {"normalize": predictor.DETECTION_NORMALIZE}
    spec = registry.MODELS[FAMILY].transfer
    init_from._check_identity(FAMILY, TASK, spec, record_for(names(5)), identity)  # the source's own scaling: no refusal
    with pytest.raises(ConfigError, match=r"the source standardizes its input and this run takes its input in \[0, 1\]"):
        init_from._check_identity(FAMILY, TASK, spec, {**record_for(names(5)), "normalize": "standardize"}, identity)


#: Every other task's record, built by the predictor's own builders.
OTHER_KINDS = sorted(set(RECORD_KINDS) - {TASK})


@pytest.mark.parametrize("kind", OTHER_KINDS)
def test_preclaim_a_source_of_another_task_is_refused_naming_both_sides_and_nothing_is_claimed(recipe, world, tmp_path, kind):
    record = RECORD_KINDS[kind]()
    source = write_source(tmp_path / "source", record, {})
    out = tmp_path / "run"
    sentence = rf"Invalid value for 'init': {record['family']} \({kind}\) cannot seed yolo12 \(object_detection\); " + DECLARED
    request = request_of(world, out)
    request["init"] = str(source)
    with pytest.raises(ConfigError, match=sentence):
        train_object_detection(**request)
    assert not out.exists(), "a pre-claim refusal claimed the run directory"


def test_preclaim_a_detection_source_into_a_family_of_any_other_task_is_refused_naming_both_sides(registered, tmp_path):
    source = write_source(tmp_path / "source", record_for(names(5)), {})
    families = sorted(family for family, row in registry.MODELS.items() if row.tasks[0] != TASK)
    assert len(families) == len(registry.MODELS) - 1 and families, "every family but the detector's"
    for family in families:
        task = registry.MODELS[family].tasks[0]
        trainer = SimpleNamespace(task=task, init_identity=lambda config, context: {})
        with pytest.raises(ConfigError, match=rf"Invalid value for 'init': yolo12 \(object_detection\) cannot seed {family} \({task}\); {family} takes weights from "):
            init_from.read_source(str(source), trainer, None, SimpleNamespace(family=family))


def test_preclaim_a_detection_source_into_a_classifier_run_is_refused_on_the_api_and_claims_nothing(registered, tmp_path):
    source = write_source(tmp_path / "source", record_for(names(5)), {})
    out = tmp_path / "run"
    with pytest.raises(ConfigError, match=r"Invalid value for 'init': yolo12 \(object_detection\) cannot seed vit \(image_classification\); vit takes weights from vit "):
        train_image_classification(out=out, init=str(source), **CLASSIFIER)
    assert not out.exists()


def test_preclaim_no_row_declares_a_detection_source_and_the_detection_row_declares_no_source(registered):
    """The engine's pair table has no row for this task in either direction: a declared pair would claim a transfer nobody measured."""
    assert registry.MODELS[FAMILY].transfer.sources == {}
    declared = {pair for row in registry.MODELS.values() for pair in row.transfer.sources}
    assert declared and (TASK, FAMILY) not in declared and TASK not in {task for task, _ in declared}


def test_preclaim_the_command_line_exits_2_claims_nothing_and_makes_no_device(world, tmp_path):
    source = write_source(tmp_path / "source", RECORD_KINDS["image_classification"](), {})
    out = tmp_path / "run"
    asked = request_of(world, out, init=str(source))
    asked.pop("batch_size")
    done = subprocess.run([sys.executable, "-c", DRIVER, TASK, *flatten_request(asked)], capture_output=True, text=True, timeout=300, cwd=REPO_ROOT,
                          env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "CUDA_VISIBLE_DEVICES": ""})
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"code": 2, "setup_gpu_reached": False, "devices_created": False}, done.stderr[-2000:]
    assert "vit (image_classification) cannot seed yolo12 (object_detection)" in done.stderr and not out.exists()


# ---------------------------------------------------------------------
# transfer: real models, the engine's own transfer
# ---------------------------------------------------------------------


def test_transfer_the_same_classes_at_another_size_copy_every_weight(tmp_path):
    source, trained = saved_source(tmp_path / "source", classes=5, side=64)
    target = model_of(5, side=96)
    block = transfer(source, target, names(5), side=96)
    census("same classes, 64 px to 96 px", block)
    moved = block["transfer"]
    assert moved["copied"] == len(target.weights) == len(trained.weights) > 0
    assert (moved["reset"], moved["dropped"], moved["resampled"], moved["grown"]) == ([], [], [], [])
    assert (block["relation"], block["task"], block["family"], block["variant"], block["pinned"]) == ("same_task", TASK, FAMILY, "n", {})
    assert block["geometry"] == {"input_size": [64, 64], "channels": 3} and block["sha256"] == source.sha256
    after, before = weights_of(target), weights_of(trained)
    assert after.keys() == before.keys()
    for path in after:
        np.testing.assert_array_equal(after[path], before[path], err_msg=path)


@pytest.mark.parametrize("before, after", [(5, 3), (3, 5), (5, 80)], ids=["five-to-three", "three-to-five", "five-to-eighty"])
def test_transfer_a_class_change_resets_exactly_the_three_class_branches_and_copies_the_rest(tmp_path, before, after):
    source, trained = saved_source(tmp_path / "source", classes=before)
    target = model_of(after)
    start = weights_of(target)
    block = transfer(source, target, names(after))
    census(f"classes {before} to {after}", block)
    moved = block["transfer"]
    reset, dropped = head_paths(target), head_paths(trained)
    assert reset and dropped and sorted(moved["reset"]) == reset and sorted(moved["dropped"]) == dropped
    assert moved["copied"] == len(target.weights) - len(reset) and moved["resampled"] == [] and moved["grown"] == []
    end, theirs = weights_of(target), weights_of(trained)
    for path, value in end.items():
        if path in reset:
            np.testing.assert_array_equal(value, start[path], err_msg=f"{path}: a reset weight keeps the target's own initial value")
        else:
            np.testing.assert_array_equal(value, theirs[path], err_msg=path)
    assert any(tuple(start[path].shape) != tuple(theirs[path].shape) for path in reset if path in theirs), "the head really changed shape"


def test_transfer_the_same_count_under_other_names_resets_the_head_though_every_shape_fits(tmp_path):
    source, trained = saved_source(tmp_path / "source", classes=5)
    target = model_of(5)
    start = weights_of(target)
    block = transfer(source, target, list(reversed(names(5))))
    census("the same five classes in another order", block)
    moved = block["transfer"]
    reset = head_paths(target)
    assert sorted(moved["reset"]) == reset and sorted(moved["dropped"]) == head_paths(trained) and len(reset) > 0
    assert moved["copied"] == len(target.weights) - len(reset)
    end, theirs = weights_of(target), weights_of(trained)
    assert all(np.array_equal(end[path], start[path]) for path in reset)
    assert any(not np.array_equal(end[path], theirs[path]) for path in reset), "the head was left as the target's own, not copied"
    other, _ = saved_source(tmp_path / "source2", classes=5)
    again = model_of(5)
    same = transfer(other, again, names(5))
    assert same["transfer"]["reset"] == [] and same["transfer"]["copied"] == len(again.weights)


def test_transfer_another_variant_is_refused_with_nothing_assigned(tmp_path):
    source, _ = saved_source(tmp_path / "source", classes=5, variant="n")
    target = model_of(5, variant="s")
    start = weights_of(target)
    with pytest.raises(ConfigError, match=r"Invalid value for 'init': .*nothing was copied"):
        transfer(source, target, names(5), variant="s")
    end = weights_of(target)
    assert end.keys() == start.keys() and all(np.array_equal(end[path], start[path]) for path in end), "a refusal leaves every target weight as it was"


# ---------------------------------------------------------------------
# split: the source's fit images among this run's selection images
# ---------------------------------------------------------------------


def trainer_of() -> ObjectDetectionTrainer:
    trainer = object.__new__(ObjectDetectionTrainer)
    trainer._loss = None
    return trainer


def source_of(world, seed: int, **data: Any) -> init_from.Source:
    config = {"seed": seed, "data": W.task_data(world.coco, world.cache, **data)}
    return init_from.Source(world.root / "no_such_source", record_for(names(5)), config, "0" * 64, None, {})


def test_split_the_same_seed_and_counts_are_the_same_split(recipe, world):
    data = W.built_data(world.coco, world.cache)
    config = validate(ObjectDetectionConfig, request_of(world, world.root / "unused"))
    block = trainer_of().init_overlap(source_of(world, W.SEED), config, data)
    assert (block["relation"], block["unit"], block["n_select_overlap"], block["n_test_overlap"]) == ("same_split", "images", 0, 0)
    assert block["keys"] == {"seed": W.SEED, "data.root": str(world.coco.root), "data.max_train_images": W.N_FIT, "data.select_images": W.N_SELECT}
    assert init_from.bias_of({"split": block}) == {"selection_biased": False, "test_biased": False, "overlap_unknown": False}


def ids_of(request: Dict[str, Any], split: str) -> np.ndarray:
    return np.load(os.path.join(detection_data.check_cache(**request).path, f"{split}_ids.npy"))


def test_split_another_seed_is_counted_as_the_oracle_reads_it_from_the_two_caches(recipe, world):
    data = W.built_data(world.coco, world.cache)
    config = validate(ObjectDetectionConfig, request_of(world, world.root / "unused"))
    mine = ids_of(W.built_cache(world.coco, world.cache, seed=W.SEED), "select")
    counts = {}
    for seed in range(1, 9):
        theirs = ids_of(W.built_cache(world.coco, world.cache, seed=seed), "fit")
        oracle = len(set(theirs.tolist()) & set(mine.tolist()))
        block = trainer_of().init_overlap(source_of(world, seed), config, data)
        assert (block["relation"], block["unit"], block["n_select_overlap"], block["n_test_overlap"]) == ("overlap", "images", oracle, 0), seed
        assert block["keys"]["seed"] == seed and "give 0" in block["reason"]
        assert init_from.bias_of({"split": block})["selection_biased"] is (oracle > 0)
        counts[seed] = oracle
    assert len(set(counts.values())) > 1 and max(counts.values()) > 0, f"the fixture must show overlaps and non-overlaps, got {counts}"


def test_split_another_image_directory_or_a_source_without_a_seed_is_unknown_never_refused(recipe, world):
    data = W.built_data(world.coco, world.cache)
    config = validate(ObjectDetectionConfig, request_of(world, world.root / "unused"))
    elsewhere = trainer_of().init_overlap(source_of(world, W.SEED, root=str(world.root / "elsewhere")), config, data)
    assert elsewhere["relation"] == "unknown" and "elsewhere" in elsewhere["reason"] and elsewhere["n_select_overlap"] is None
    bare = init_from.Source(world.root / "no_such_source", record_for(names(5)), {}, "0" * 64, None, {})
    assert trainer_of().init_overlap(bare, config, data)["relation"] == "unknown"
    assert init_from.bias_of({"split": elsewhere})["overlap_unknown"] is True


# ---------------------------------------------------------------------
# loaded: the epoch-zero hook on a real model
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def loaded_world(world, registered):
    data = W.built_data(world.coco, world.cache)
    loss = detection_run.build_loss(data.num_classes, data.input_shape[0])
    return SimpleNamespace(data=data, loss=loss)


def test_loaded_the_reading_is_the_models_as_it_is_with_no_calibration_and_the_live_weights_untouched(loaded_world, monkeypatch):
    data, loss = loaded_world.data, loaded_world.loss
    model = model_of(data.num_classes, side=data.input_shape[0])
    trainer = trainer_of()
    trainer._loss = loss

    def never(*args, **kwargs):
        raise AssertionError("a loaded model's statistics are trained: nothing calibrates them")

    monkeypatch.setattr(detection_run, "_calibrate", never)
    monkeypatch.setattr(detection_run, "calibrated_clone", never)
    before = weights_of(model)
    baseline = trainer.loaded_baseline(None, model, data)
    assert set(baseline) == {"loss", "map50", "map5095"} and all(math.isfinite(v) for v in baseline.values())
    after = weights_of(model)
    assert all(np.array_equal(before[path], after[path]) for path in before), "reading the loaded weights changed one of them (a train-mode pass moves the statistics)"
    # An independent loss: an eager forward of the same weights in eval mode, the run's loss on each selection batch, averaged over the batches.
    losses = [float(loss(labels, model(images, training=False))) for images, labels in data.select_ds]
    assert baseline["loss"] == pytest.approx(float(np.mean(losses)), rel=1e-4)
    # And it is not the calibrated clone's reading, which is what a run WITHOUT init takes as epoch zero.
    monkeypatch.undo()
    calibrated, _, _ = trainer.initial_loss_check(None, model, data)
    assert abs(calibrated["loss"] - baseline["loss"]) > 1e-3 * abs(baseline["loss"]), "the loaded reading and the calibrated one are different numbers on an untrained model"


def test_loaded_the_instrument_is_the_runs_own_map_of_the_loaded_weights(loaded_world):
    data = loaded_world.data
    model = model_of(data.num_classes, side=data.input_shape[0])
    trainer = trainer_of()
    trainer._loss = loaded_world.loss
    baseline = trainer.loaded_baseline(None, model, data)
    reading = detection_run.map_of(model, data.select_ds, detection_run.ground_truth_of(data))
    assert baseline["map50"] == reading.ap50 and baseline["map5095"] == reading.ap5095


def test_loaded_a_model_that_says_the_truth_reads_one_and_one_that_says_nothing_reads_zero(loaded_world, monkeypatch):
    """A reading that is a number of the instrument and not a constant: the same hook on a forward that emits the ground truth, and on one that emits nothing.

    The fixture's first-epoch weights read an AP50 of 0.0 (three steps leave the BatchNorm statistics unsettled), so the equality of a source's and a loaded
    reading cannot tell a constant from a reading there; this can.
    """
    data = loaded_world.data
    model = model_of(data.num_classes, side=data.input_shape[0])
    trainer = trainer_of()
    trainer._loss = loaded_world.loss
    size, classes = W.TASK_SIZE, len(W.CLASS_NAMES)
    gt = detection_run.ground_truth_of(data)
    for detections, high in ((W.truth_detections(data), True), ([[] for _ in range(data.n_select)], False)):
        stub = W.StubForward(data, [W.encode_detections(image, size, classes) for image in detections])
        monkeypatch.setattr(detection_run, "compiled_forward", lambda model, training=False, stub=stub: stub)
        baseline = trainer.loaded_baseline(None, model, data)
        reading = detection_run.map_of(model, data.select_ds, gt, forward=stub)
        assert (baseline["map50"], baseline["map5095"]) == (reading.ap50, reading.ap5095)
        assert (baseline["map50"] > 0.9 and baseline["map5095"] > 0.5) if high else (baseline["map50"], baseline["map5095"]) == (0.0, 0.0)


def test_loaded_a_loss_that_was_not_built_and_one_that_is_not_the_models_are_refused(loaded_world):
    data = loaded_world.data
    model = model_of(data.num_classes, side=data.input_shape[0])
    with pytest.raises(RuntimeError, match="before the loss was built"):
        trainer_of().loaded_baseline(None, model, data)
    trainer = trainer_of()
    trainer._loss = detection_run.build_loss(data.num_classes + 1, data.input_shape[0])
    with pytest.raises(ValueError, match="classes"):
        trainer.loaded_baseline(None, model, data)


def test_loaded_non_finite_weights_are_refused_by_name_and_the_hint_is_the_tasks(loaded_world):
    data = loaded_world.data
    model = model_of(data.num_classes, side=data.input_shape[0])
    for variable in model.weights:
        if "cls_branch_2" in variable.path and variable.path.endswith("kernel"):
            variable.assign(np.full(tuple(variable.shape), np.nan, np.float32))
    trainer = trainer_of()
    trainer._loss = loaded_world.loss
    with pytest.raises(RuntimeError, match=r"the loaded weights diverge on this run's data\. Check the images and their boxes"):
        trainer.loaded_baseline(None, model, data)


# ---------------------------------------------------------------------
# wire: one real tiny source run, and one real tiny run started from it
# ---------------------------------------------------------------------


def rows(out: Path) -> List[Dict[str, str]]:
    with open(Path(out) / "training_log.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def run_of(world, out: Path, **changes: Any) -> Any:
    config = validate(ObjectDetectionConfig, request_of(world, out, **changes))
    return ObjectDetectionTrainer(config).run()


def summary_of(out: Path) -> Dict[str, Any]:
    return json.loads((Path(out) / "results_summary.json").read_text())


def sidecar_of(out: Path) -> Dict[str, Any]:
    return json.loads((Path(out) / "checkpoints" / "fit_state.json").read_text())


@pytest.fixture(scope="module")
def source_run(world, registered):
    """One finished 1-epoch run of ``yolo12/n`` on the tiny world (a margin of -1 and a floor of 0, so its bar is cleared by construction)."""
    out = world.root / "source_run"
    with pytest.MonkeyPatch.context() as patch:
        W.patch_the_recipe(patch, margin=-1.0, floor=0)
        keras.backend.clear_session()
        result = run_of(world, out, epochs=1)
    assert result.success is True
    return SimpleNamespace(out=out, summary=summary_of(out), weights=archive_weights(out), rows=rows(out))


@pytest.fixture(scope="module")
def init_run(world, registered, source_run):
    """A 1-epoch run of the same request started from ``source_run`` (seed 42 both, so the same split), with the weights ``fit`` started from."""
    out = world.root / "init_run"
    with pytest.MonkeyPatch.context() as patch:
        W.patch_the_recipe(patch, margin=-1.0, floor=0)
        keras.backend.clear_session()
        with started_weights(ObjectDetectionTrainer) as start:
            result = run_of(world, out, epochs=1, init=str(source_run.out))
    return SimpleNamespace(out=out, result=result, summary=summary_of(out), record=record_of(out), start=dict(start), sidecar=sidecar_of(out))


def test_wire_a_run_from_a_same_family_source_succeeds_and_every_weight_fit_starts_from_is_the_sources(source_run, init_run):
    assert init_run.result.success is True and init_run.summary["status"] == "ok"
    block = init_run.record["init"]
    assert (block["relation"], block["task"], block["family"], block["variant"]) == ("same_task", TASK, FAMILY, "n")
    assert block["source"] == str(source_run.out) and block["sha256"] == init_from.file_sha256(source_run.out / "best_model.keras")
    moved = block["transfer"]
    assert moved["copied"] == len(source_run.weights) == len(init_run.start) > 0, "the same classes at the same size copy every weight"
    assert (moved["reset"], moved["dropped"], moved["resampled"], moved["grown"]) == ([], [], [], [])
    check_copied(block, init_run.start, source_run.weights)
    assert init_run.summary["init"] == block and init_run.summary["epoch_zero_of"] == "init"


def test_wire_the_split_is_the_same_split_and_the_run_is_not_marked_biased(init_run):
    split = init_run.record["init"]["split"]
    assert (split["relation"], split["unit"], split["n_select_overlap"], split["n_test_overlap"]) == ("same_split", "images", 0, 0)
    summary = init_run.summary
    assert (summary["selection_biased"], summary["test_biased"], summary["overlap_unknown"]) == (False, False, False)


def test_wire_epoch_zero_is_the_loaded_weights_reading_and_not_the_calibrated_clones(source_run, init_run):
    best = max(source_run.rows, key=lambda row: float(row["val_map50"]))
    initial = init_run.sidecar["initial"]
    loaded = initial["metrics"]
    assert set(loaded) == {"loss", "map50", "map5095"}
    logger.info(f"CENSUS yolo12 | epoch zero of the init run | map50 {loaded['map50']!r} against the source's best {float(best['val_map50'])!r} | "
                f"loss {loaded['loss']!r} against {float(best['val_loss'])!r}")
    assert loaded["map50"] == pytest.approx(float(best["val_map50"]), abs=1e-6), "the loaded model reads what its source read at the epoch it saved"
    assert loaded["loss"] == pytest.approx(float(best["val_loss"]), rel=1e-4)
    assert float(best["val_map5095"]) == pytest.approx(loaded["map5095"], abs=1e-6)
    zero = source_run.summary["epoch_zero"]
    assert abs(loaded["loss"] - zero["loss"]) > 1e-3 * abs(zero["loss"]), "the source's own epoch zero is the calibrated clone's; the loaded one is another number"
    assert (initial["ratio"], initial["warned"]) == (None, None)
    summary = init_run.summary
    assert summary["initial_loss_ratio"] is None and summary["init_scale_warning"] is None


def test_wire_the_bars_epoch_zero_term_is_the_loaded_reading_and_the_summary_records_it(init_run):
    summary, loaded = init_run.summary, init_run.sidecar["initial"]["metrics"]["map50"]
    assert summary["epoch_zero"]["map50"] == loaded == summary["loaded_success_value"]
    assert summary["epoch_zero"]["loss"] == init_run.sidecar["initial"]["metrics"]["loss"]
    assert summary["success_threshold"] == pytest.approx(max(summary["prior"]["map50"], loaded) + summary["margin"]["value"])
    assert summary["bar"]["part1"]["success_threshold"] == summary["success_threshold"] and summary["bar"]["met"] is True


def test_wire_the_notes_say_the_epoch_zero_is_the_loaded_weights_and_not_a_clone(init_run):
    notes = " | ".join(init_run.summary["notes"])
    assert "loaded weights" in notes and "BatchNorm-calibrated clone's" not in notes
    assert init_from.NOT_JUDGED_UNDER_INIT in notes


def test_wire_a_run_without_init_keeps_the_calibrated_epoch_zero_and_no_loaded_value(source_run):
    summary = source_run.summary
    assert "loaded_success_value" not in summary and "epoch_zero_of" not in summary and "init" not in summary
    assert summary["initial_loss_ratio"] is not None and 0.1 < summary["initial_loss_ratio"] < 10.0


# ---------------------------------------------------------------------
# the bar under init: the loaded reading is the term, the margin still applies
# ---------------------------------------------------------------------


def bare(loaded: float, prior: float = 0.05) -> ObjectDetectionTrainer:
    trainer = object.__new__(ObjectDetectionTrainer)
    trainer.config = SimpleNamespace(model="yolo12/n", epochs=60)
    trainer._prior, trainer._epoch_zero, trainer._classes_hit, trainer._loss = prior, loaded, 30, None
    return trainer


def test_bar_a_good_source_must_be_beaten_by_the_margin_not_merely_matched():
    margin = dm.margin_row("n", 60).margin
    trainer, loaded = bare(0.30), 0.30
    threshold = trainer.success_threshold(trainer.config)
    assert threshold == pytest.approx(loaded + margin)
    assert trainer.bar_is_met(trainer.config, loaded, threshold, loaded=loaded) is False, "holding the source's score is no fine-tune"
    assert trainer.bar_is_met(trainer.config, loaded + margin / 2, threshold, loaded=loaded) is False
    assert trainer.bar_is_met(trainer.config, loaded + margin + 1e-3, threshold, loaded=loaded) is True
    assert bare(0.01).success_threshold(trainer.config) == pytest.approx(0.05 + margin), "a weak source leaves the prior as the binding term"
