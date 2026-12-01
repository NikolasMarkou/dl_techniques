"""The ``object_detection`` task is wired into every table that names a task, in ONE step with its family (plan-2026-11-29T183107-d5e5ea4c step 6).

A task is a row in a dozen places (the task registry, the lazy exports, the family registry, ten per-task tables of the record reader, two command-line
dicts) and a missing row fails late and far away: a record with no ``GEOMETRY_CHECKS`` row is refused by name at ``predict``, a family with no task lists a
model no command trains. This file walks every place and plants each defect a hand-edit makes:

* the family and the task are registered together (the lock-step rule), the family trains exactly this task, and the listing names its two variants;
* the record builder writes a record ``record_problems`` accepts, each key of it is checked (a side off the stride, a stride list that is not increasing, another
  ``normalize`` word, repeated class names, a ``decode`` with a missing key), a resume compares the classes, the geometry and the box convention and nothing
  that is only how the predictor answers;
* the ten tables each hold the row; the predictor and export rows refuse BY NAME until the predictor module is built (never a silent pass); the output check
  holds a model's output of a zero image to the record's anchors, width and classes;
* the command line lists the task, its help prints the keys with no TensorFlow import beyond what every task already pulls, and the function and the config
  have the same keywords.

No model is built and no run is made here; counts are DERIVED from the registry, never copied (D-022).
"""

import copy
import dataclasses
import inspect

import pytest

from train.api import cli, predictor, recipes, registry
from train.api.config import validate
from train.api.detection_args import BOX_FORMAT, DECODE, FAMILY, REG_MAX, RESIZE, STRIDES, TASK
from train.api.errors import ConfigError
from train.api.predictor import (
    DATA_KEYS, DETECTION_OUTPUTS, GEOMETRY_CHECKS, OUTPUT_CHECKS, PREDICTORS, RECORD_KEYS, TASK_TABLES, build_detection_record, check_record, record_differences,
    record_problems,
)
from train.api.tasks import BUILTIN_TASKS, register_builtin_tasks
from train.api.tasks.object_detection import ObjectDetectionConfig, train_object_detection

from ._dino_world import world  # noqa: F401  (a fixture: an empty registry holding every built-in family and task)


def record(**changes):
    asked = dict(
        model="yolo12/n", family=FAMILY, variant="n", input_size=(64, 64), channels=3, class_names=["person", "car", "dog"], reg_max=REG_MAX, strides=STRIDES,
        box_format=BOX_FORMAT, resize=RESIZE, decode=DECODE)
    asked.update(changes)
    return build_detection_record(**asked)


# ---------------------------------------------------------------------
# The registries
# ---------------------------------------------------------------------


def test_the_task_and_its_family_are_registered_together_and_the_family_trains_this_task_only(world):
    assert TASK in registry.TASKS and FAMILY in registry.MODELS
    assert registry.MODELS[FAMILY].tasks == (TASK,)
    assert [spec.name for spec in BUILTIN_TASKS].count(TASK) == 1
    assert registry.list_models(TASK) == [f"{FAMILY}/n", f"{FAMILY}/s"]
    assert not [name for name in registry.list_models("image_classification") if name.startswith(f"{FAMILY}/")], "no other task lists this family"


def test_the_counts_are_the_registrys_and_the_task_row_is_counted_in_each(world):
    """Counts are derived: eleven tasks, the families and the model words of the registry, never typed here (D-022)."""
    assert len(registry.TASKS) == len(BUILTIN_TASKS) and sum(spec.name == TASK for spec in registry.TASKS.values()) == 1
    assert sum(len(spec.tasks) for spec in registry.MODELS.values()) == len(registry.MODELS), "a family trains exactly one task"
    words = registry.list_models()
    assert len(words) == sum(len(spec.load_variants()) for spec in registry.MODELS.values()) and f"{FAMILY}/n" in words


def test_registering_the_family_alone_would_list_a_model_no_command_trains(world, monkeypatch):
    """The lock-step rule's control: the task row removed leaves a family with no task, which the listing cannot say."""
    monkeypatch.setattr(registry, "TASKS", {name: spec for name, spec in registry.TASKS.items() if name != TASK})
    assert FAMILY in registry.MODELS and TASK not in registry.TASKS
    assert [spec.family for spec in registry.MODELS.values() if not set(spec.tasks) <= set(registry.TASKS)] == [FAMILY]


def test_register_builtin_tasks_is_idempotent_and_registers_the_row_once(world):
    before = dict(registry.TASKS)
    register_builtin_tasks()
    recipes.register_builtin_models()
    assert dict(registry.TASKS) == before


def test_the_lazy_names_of_the_package_resolve_to_the_task_and_its_data_group():
    import train.api as api

    assert api.train_object_detection is train_object_detection and api.ObjectDetectionConfig is ObjectDetectionConfig
    assert api.DetectionData.__name__ == "DetectionData" and callable(api.load_detection_data_config)


def test_the_function_and_the_config_have_the_same_keywords():
    config_fields = {field.name for field in dataclasses.fields(ObjectDetectionConfig)}
    assert set(inspect.signature(train_object_detection).parameters) == config_fields


# ---------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------


def test_the_builder_writes_a_record_the_reader_accepts_with_the_keys_of_the_table_in_order():
    built = record()
    assert record_problems(built) == [] and list(built) == list(RECORD_KEYS[TASK])
    assert built["task"] == TASK and built["normalize"] == "unit" and built["mean"] == [0.0] * 3 and built["std"] == [1.0] * 3
    assert built["output"] == DETECTION_OUTPUTS[0] and built["decode"] == DECODE and built["strides"] == [8, 16, 32]
    check_record(built, "task.json")


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"input_size": (100, 100)}, "multiple of the largest stride 32"),
        ({"strides": (16, 8, 32)}, "increasing"),
        ({"strides": ()}, "non-empty list"),
        ({"reg_max": 1}, "'reg_max'"),
        ({"class_names": ["person", "person"]}, "repeats"),
        ({"class_names": []}, "class_names"),
        ({"box_format": "cxcywh"}, "'box_format'"),
        ({"resize": "letterbox"}, "'resize'"),
        ({"decode": {**DECODE, "nms_iou": 1.5}}, "decode.nms_iou"),
        ({"decode": {**DECODE, "max_total": 0}}, "decode.max_total"),
        ({"model": "yolo12/s"}, "'model' is"),
    ],
)
def test_each_key_of_a_bad_record_is_refused_by_name(changes, said):
    asked = dict(
        model="yolo12/n", family=FAMILY, variant="n", input_size=(64, 64), channels=3, class_names=["person", "car", "dog"], reg_max=REG_MAX, strides=STRIDES,
        box_format=BOX_FORMAT, resize=RESIZE, decode=DECODE)
    asked.update(changes)
    lines = record_problems(build_detection_record(**asked))
    assert lines and any(said in line for line in lines), lines


def test_a_record_with_another_normalize_word_a_missing_decode_key_or_a_bad_output_is_refused():
    base = record()
    assert any("'normalize'" in line for line in record_problems({**base, "normalize": "standardize"}))
    broken = copy.deepcopy(base)
    del broken["decode"]["max_total"]
    assert any("'decode'" in line for line in record_problems(broken))
    assert any("'output'" in line for line in record_problems({**base, "output": "logits"}))
    assert any("unknown key" in line for line in record_problems({**base, "extra": 1}))


def test_a_resume_compares_the_classes_the_geometry_and_the_box_convention_and_nothing_that_is_how_the_predictor_answers():
    now = record()
    assert record_differences(now, now) == []
    for changes in ({"class_names": ["person", "car", "cat"]}, {"input_size": (96, 96)}, {"reg_max": 8}, {"strides": (8, 16)}):
        assert record_differences(now, record(**changes)), changes
    assert record_differences(now, record(decode={**DECODE, "score_threshold": 0.5})) == [], "decode is how the predictor answers"
    assert set(DATA_KEYS[TASK]) == set(RECORD_KEYS[TASK]) - {"schema_version", "task", "model", "family", "variant", "decode", "output"}


# ---------------------------------------------------------------------
# The ten tables
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(TASK_TABLES))
def test_every_table_of_the_record_reader_has_a_row_for_the_task(name):
    assert TASK in TASK_TABLES[name], name


def test_a_record_of_a_task_missing_from_a_table_is_refused_naming_the_tasks_it_knows(monkeypatch):
    monkeypatch.delitem(GEOMETRY_CHECKS, TASK)
    lines = record_problems(record())
    assert len(lines) == 1 and "knows" in lines[0] and TASK not in lines[0].split("knows")[1]


def test_the_predictor_the_export_and_the_predict_rows_are_the_predictor_modules_of_the_task():
    assert not hasattr(predictor, "detection_not_yet"), "the row that refused 'not built yet' is gone"
    assert PREDICTORS[TASK].__name__ == "_detection_predictor"
    rule = predictor.EXPORT_RULES[TASK]
    assert rule.shape_of(record()) == (64, 64, 3) and rule.served is not None
    rule.check(record(), "keras", (64, 64, 3))
    with pytest.raises(ConfigError, match="'onnx' of a model of the 'yolo12' family is refused"):
        rule.check(record(), "onnx", (64, 64, 3))
    assert "non-maximum suppression" in rule.note(record())
    assert cli.PREDICT_WRITERS[TASK].__name__ == "_predict_detections"


class Output:
    def __init__(self, shape):
        self.shape = shape


@pytest.mark.parametrize("shape, ok", [((1, 84, 69), True), ((1, 84, 70), False), ((1, 336, 69), False), ((2, 84, 69), False), ((84, 69), False)])
def test_the_output_of_a_zero_image_is_held_to_the_records_anchors_width_and_classes(shape, ok):
    built = record(class_names=[f"c{i}" for i in range(5)])      # 64 px: 64 + 16 + 4 anchors; 4 * 16 + 5 columns
    if ok:
        OUTPUT_CHECKS[TASK](Output(shape), built)
    else:
        with pytest.raises(ConfigError, match="not from one run"):
            OUTPUT_CHECKS[TASK](Output(shape), built)
    with pytest.raises(ConfigError, match="not from one run"):
        OUTPUT_CHECKS[TASK]([Output((1, 84, 69))], built)


@pytest.mark.parametrize(
    "size, anchors",
    [((32, 32), 21), ((96, 96), 189), ((128, 128), 336), ((64, 96), 126)],
    ids=["32px", "96px", "128px", "64x96"],
)
def test_the_output_of_a_zero_image_has_the_anchors_of_the_records_own_size_and_strides(size, anchors):
    """The anchor count is derived from the record, not a constant: a fixture of 64 px alone cannot tell the derivation from the number 84."""
    assert anchors == sum((size[0] // stride) * (size[1] // stride) for stride in STRIDES), "the table is the strides' arithmetic, written out"
    built = record(input_size=size, class_names=[f"c{i}" for i in range(5)])
    OUTPUT_CHECKS[TASK](Output((1, anchors, 69)), built)
    for wrong in (84, anchors + 1, anchors - 1):
        with pytest.raises(ConfigError, match="not from one run"):
            OUTPUT_CHECKS[TASK](Output((1, wrong, 69)), built)


def test_the_input_shape_of_a_record_is_its_size_and_channels():
    assert predictor.input_shape_of(record()) == (64, 64, 3) and predictor.INPUT_KEY[TASK] == "input_size"


# ---------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------


def test_the_command_line_lists_the_task_and_predicts_and_lists_images_for_it():
    assert TASK in cli.DATA_LISTERS and TASK in cli.PREDICT_WRITERS
    assert sorted(cli.DATA_LISTERS) == sorted(cli.PREDICT_WRITERS)


def test_the_task_help_prints_the_keys_of_its_data_and_its_metric_groups(world, capsys):
    assert cli.main([TASK, "help"]) == 0
    text = capsys.readouterr().out
    for key in ("data.dataset", "data.root", "data.cache_dir", "data.max_train_images", "data.select_images", "transform_args.image_size",
                "metric_args.watch_metric", "metric_args.watch_mode", "epochs", "resume_interrupted"):
        assert key in text, key
    assert "max_boxes" not in text and "data.max_samples" not in text, "the cache fixes the box rows and the counts: no such key is offered"


def test_a_plain_request_validates_into_the_config_with_the_recipe_left_to_resolve(world):
    config = validate(ObjectDetectionConfig, {"out": "x", "model": "yolo12/n", "data": {"dataset": "coco"}})
    assert config.epochs == "auto" and config.batch_size == "auto" and config.metric_args.watch_mode == "auto"
