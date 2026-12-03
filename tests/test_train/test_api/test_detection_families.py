"""The ``yolo12`` family of the ``object_detection`` task, its groups and its recipe: adapter, tables, resolver, geometry, bar rows, row.

``train.api.detection_models`` and ``train.api.detection_args`` (plan-2026-11-29T183107-d5e5ea4c, Phase 4m, step 5) adapt the library
``YOLOv12MultiTask`` (detection only) to the factory call the API makes and hold the refusal tables, the recipe, the data group and the bar's
margin and floor rows. Nothing here is registered with a task: the row is built and tested, and ``recipes.register_builtin_models`` takes it
with its ``TaskSpec`` in one commit (step 6, the lock-step rule of 4j D-031). Pinned here:

* the monitor: ``val_map50`` resolves to checkpoint mode ``min`` in the library (the control), so the group pins ``max`` and refuses another
  metric or direction (a run that saved its WORST epoch is the failure);
* the knobs: the offered ones are real fields, every rate, the batch, the optimizer and the schedule are fixed by the recipe and refused by name
  with the recipe's value, every other key a constructor takes is refused or supplied (a census in both directions), a stateful augmentation key
  is refused, mixed precision and the smoke run are refused;
* the geometry: a side that is not a multiple of 32 is refused before the cache is read, by the one rule the family row's ``stride`` also says;
* the pre-claim data check: a missing root, no cache, an incomplete cache or one built for another size, seed or count is refused naming what
  to do, and the class count is READ from the cache's json;
* the bar's rows per variant: ``margin = ceil_to_0.005(max(3 sqrt(2) x control_sd, null_p99))`` and ``floor = ceil_to_5(class-count p99 + 5)``
  equal their arithmetic, a variant or an epoch count with no measured row is refused by name;
* the adapter: a detection-only model, built at the size asked for, with the output width and anchor count the record will state, PROVED
  against the built graph; the family row declares the three class branches as the head and a class change resets exactly them;
* the family row: its task, its variants (``n`` and ``s`` only), refused under every other task and every other family refused under this one,
  and a fresh process that imports both modules and builds the row imports no TensorFlow.

Everything writes under ``tmp_path``.
"""

import dataclasses
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import keras
import pytest

from train.api import detection_args as da, detection_models as dm, recipes, registry
from train.api.args import AutoContext, CheckpointArgs, OptimArgs
from train.api.config import AUTO, validate
from train.api.errors import ConfigError, ConfigValidationError, UnknownModelError
from train.api.segmentation_models import check_image_size
from train.common import detection_data as dd

from . import _detection_world as world_module
from ._detection_world import CLASS_NAMES, N_FIT, N_SELECT, SEED, World, cache_dir, world  # noqa: F401  (``cache_dir`` and ``world`` are fixtures)

REPO_ROOT = Path(__file__).resolve().parents[3]

SPEC = dm.builtin_detection_models()[0]

#: The CPU test size: 64 px (a multiple of 32), five classes. 84 anchors: 8 x 8 + 4 x 4 + 2 x 2.
TEST_SIZE = dict(variant="n", num_classes=5, input_shape=(64, 64, 3))
TEST_ANCHORS = sum((64 // stride) ** 2 for stride in da.STRIDES)


def context(variant: str = "n", image_size: int = 320, num_classes: int = 80) -> AutoContext:
    return AutoContext(
        family=da.FAMILY, variant=variant, dataset=da.DATASET, num_classes=num_classes, image_size=image_size,
        defaults=SPEC.recipe(da.DATASET, variant), epochs=dm.EPOCHS,
    )


def resolve(model_args: Dict[str, Any] = None, **optim: Any) -> Dict[str, Any]:
    """The factory keywords the task's ``check_model_args`` gets from the resolver."""
    ctx = context()
    return SPEC.load_resolver()(ctx, OptimArgs(**optim).resolve_auto(ctx), model_args or {})


def build(**changes: Any):
    return dm.create_yolo12_detector(**{**TEST_SIZE, **changes})


@pytest.fixture(scope="module")
def test_size_model():
    return build()


@pytest.fixture
def registered(monkeypatch):
    """The registry as ``register_builtin_models`` makes it, with the row added when that call does not carry it yet (step 6 does)."""
    monkeypatch.setattr(registry, "MODELS", {})
    monkeypatch.setattr(registry, "TASKS", {})
    recipes.register_builtin_models()
    if da.FAMILY not in registry.MODELS:
        registry.register_model(SPEC)
    return registry


# ---------------------------------------------------------------------
# The monitor: the library resolves val_map50 to MIN, so the group pins MAX
# ---------------------------------------------------------------------


def test_the_library_resolves_val_map50_to_min_which_is_the_trap_the_group_pins():
    from train.common.callbacks import resolve_monitor_mode

    # The control: a checkpoint and a stopper that took this direction would keep the WORST epoch (the D-051 failure of the dino plan).
    assert resolve_monitor_mode(da.WATCH_METRIC) == "min"
    assert da.WATCH_MODE == "max"


def test_the_metric_group_watches_val_map50_and_maximises_it():
    ctx = context()
    group = da.DetectionMetricArgs().resolve_auto(ctx)
    assert (group.watch_metric, group.watch_mode) == (da.WATCH_METRIC, "max") == ("val_map50", "max")
    assert group.problems("metric_args") == []
    # An explicit value equal to the pin is kept (an explicit value is never replaced).
    assert da.DetectionMetricArgs(watch_metric="val_map50", watch_mode="max").resolve_auto(ctx).watch_mode == "max"


@pytest.mark.parametrize(
    "given, key",
    [
        ({"watch_mode": "min"}, "metric_args.watch_mode"),
        ({"watch_metric": "val_loss"}, "metric_args.watch_metric"),
        ({"watch_metric": "val_map5095"}, "metric_args.watch_metric"),
        ({"watch_metric": "val_accuracy", "watch_mode": "min"}, "metric_args.watch_metric"),
    ],
)
def test_the_metric_group_refuses_what_the_bar_cannot_describe(given, key):
    lines = da.DetectionMetricArgs(**given).problems("metric_args")
    assert lines and any(key in line for line in lines), lines
    assert all("val_map50" in line and "max" in line for line in lines)
    # The same refusal through the validator every front door uses, by key.
    with pytest.raises(ConfigValidationError) as raised:
        validate(da.DetectionMetricArgs, given)
    assert f"'{key.split('.')[-1]}'" in str(raised.value)


def test_a_recipe_that_does_not_name_the_mode_leaves_it_unresolved_rather_than_taking_the_librarys_min():
    ctx = dataclasses.replace(context(), defaults={"metric_args": {"watch_metric": da.WATCH_METRIC}})
    assert da.DetectionMetricArgs().resolve_auto(ctx).watch_mode == AUTO


# ---------------------------------------------------------------------
# The knobs: offered, fixed by the recipe, refused
# ---------------------------------------------------------------------

#: What the record names a value for, and where it lives at the front door (plan D-011 and P10).
OFFERED = {
    "epochs": ("recipe", "epochs"), "max_train_images": ("data", "max_train_images"), "select_images": ("data", "select_images"),
    "root": ("data", "root"), "cache_dir": ("data", "cache_dir"), "image_size": ("transform_args", "image_size"),
    "variant": ("model", "yolo12/<variant>"),
}


def test_the_offered_knobs_are_real_fields_and_the_groups_have_no_other():
    fields = {"data": {f.name for f in dataclasses.fields(da.DetectionData)}, "transform_args": {f.name for f in dataclasses.fields(da.DetectionTransformArgs)}}
    for knob, (group, key) in OFFERED.items():
        if group in fields:
            assert key in fields[group], knob
    assert fields["data"] == {"dataset", "format", "root", "cache_dir", "max_train_images", "select_images"}
    assert fields["transform_args"] == {"image_size"}, "no augment key: the flip is stateless and always on, so a switch would be a key nothing reads"
    # Every key of the two groups is offered or is the dataset and its format, which name the one thing this task reads.
    keyed = {f"data.{name}" for name in fields["data"] - {"dataset", "format"}} | {f"transform_args.{name}" for name in fields["transform_args"]}
    offered = {f"{group}.{key}" for group, key in OFFERED.values() if group in fields}
    assert keyed == offered, "a key of the two groups that the record names no value for, or a named one that is not a field"


OPTIM_FIELDS = [f.name for f in dataclasses.fields(OptimArgs)]


def test_every_optimizer_field_is_in_the_recipe_so_every_one_has_a_fixed_value_to_refuse_against():
    assert sorted(dm.RECIPE["optim_args"]) == sorted(OPTIM_FIELDS)
    assert len(OPTIM_FIELDS) == 14


@pytest.mark.parametrize("name", OPTIM_FIELDS)
def test_a_typed_optimizer_value_other_than_the_recipes_is_refused_by_name_with_the_recipes_value(name):
    recipe_value = dm.RECIPE["optim_args"][name]
    if name in ("optimizer", "schedule", "decay_over"):
        other = {"optimizer": "sgd", "schedule": "constant", "decay_over": "post_warmup"}[name]
    else:
        other = 0.5 if recipe_value is None else recipe_value * 2 + 1
    lines = dm.fixed_problems(OptimArgs(**{name: other}), AUTO)
    assert len(lines) == 1 and f"'optim_args.{name}'" in lines[0], lines
    assert repr(recipe_value) in lines[0] and "the recipe fixes it" in lines[0]
    # The same value as the recipe's is no refusal (a run that repeats it is the run that was asked for).
    assert dm.fixed_problems(OptimArgs(**{name: recipe_value}), AUTO) == []


def test_the_batch_is_fixed_and_a_typed_batch_is_refused_unless_it_is_the_recipes():
    assert dm.fixed_problems(OptimArgs(), AUTO) == [] and dm.fixed_problems(OptimArgs(), dm.BATCH_SIZE) == []
    (line,) = dm.fixed_problems(OptimArgs(), 16)
    assert "'batch_size'" in line and str(dm.BATCH_SIZE) in line
    assert len(dm.fixed_problems(OptimArgs(lr=1.0, optimizer="sgd"), 8)) == 3, "every refusal at once"


def test_precision_other_than_float32_and_the_smoke_run_are_refused_by_name():
    assert dm.precision_problems("float32") == []
    for precision in ("mixed_float16", "mixed_bfloat16"):
        (line,) = dm.precision_problems(precision, "")
        assert "'precision'" in line and precision in line
    assert dm.smoke_problems(False) == []
    (line,) = dm.smoke_problems(True)
    assert "'debug_args.smoke'" in line and "data.max_train_images" in line


def test_a_stateful_augmentation_key_is_refused_by_name_and_no_augment_key_is_offered():
    for key in ("stateless_augmentation", "shuffle_buffer", "augment"):
        (line,) = dm.problems_of({key: True})
        assert f"'model_args.{key}'" in line and dm.REFUSED[key] in line and "Unknown key" not in line, key
    assert dm.ALLOWED == (), "no model key is offered: the record names a value for none"


# ---------------------------------------------------------------------
# The tables, held equal to the constructors' signatures in both directions
# ---------------------------------------------------------------------


def test_the_census_classifies_every_parameter_of_the_constructors_in_both_directions():
    census = dm.signature_census()
    assert census == {"unclassified": [], "stale": []}, census
    present = {name for names in dm.factory_signatures().values() for name in names}
    assert {"scale", "reg_max", "tasks", "task_config", "kernel_initializer", "num_detection_classes"} <= present, "the control: the walk really reads them"


def test_the_census_fails_when_a_constructor_gains_a_parameter_no_table_names_and_when_a_table_key_loses_its_parameter():
    signatures = {path: list(names) for path, names in dm.factory_signatures().items()}
    first = next(iter(signatures))
    assert dm.signature_census({**signatures, first: [*signatures[first], "brand_new"]})["unclassified"] == ["brand_new"]
    assert dm.signature_census({path: [n for n in names if n != "reg_max"] for path, names in signatures.items()})["stale"] == ["reg_max"]


def test_the_classes_of_a_key_do_not_overlap_and_every_reason_is_a_phrase():
    assert not (set(dm.ALLOWED) & set(dm.REFUSED)) and not (set(dm.ALLOWED) & set(dm.SUPPLIED)) and not (set(dm.REFUSED) & set(dm.SUPPLIED))
    for table in (dm.REFUSED, dm.SUPPLIED):
        for key, why in table.items():
            assert why and why == why.strip() and not why.endswith("."), (key, why)


@pytest.mark.parametrize("key", sorted(dm.REFUSED))
def test_every_refused_key_is_named_with_its_reason_before_the_claim(key):
    (line,) = dm.problems_of({key: 1})
    assert f"'model_args.{key}'" in line and dm.REFUSED[key] in line and f"not offered by {da.FAMILY!r}" in line
    with pytest.raises(ConfigValidationError, match=f"model_args.{key}"):
        resolve({key: 1})


@pytest.mark.parametrize("key", sorted(dm.SUPPLIED))
def test_a_key_the_task_supplies_is_refused_by_name(key):
    (line,) = dm.problems_of({key: 1})
    assert f"'model_args.{key}'" in line and dm.SUPPLIED[key] in line and "is set by the task" in line


def test_an_unknown_key_is_refused_with_a_suggestion_and_every_refusal_is_named_at_once():
    with pytest.raises(ConfigValidationError) as raised:
        resolve({"scal": "s", "reg_max": 8, "image_size": 64})
    text = str(raised.value)
    assert "Unknown key 'model_args.scal'" in text and "Did you mean 'model_args.scale'?" in text
    assert "model_args.reg_max" in text and "model_args.image_size" in text


def test_no_model_arguments_resolve_to_no_keywords_and_the_adapter_takes_none_from_the_resolver():
    assert resolve() == {}


def test_an_sgd_weight_decay_is_refused_by_the_resolver_too_because_no_regularizer_is_built():
    with pytest.raises(ConfigError, match="would be dropped"):
        resolve(optimizer="sgd", lr=0.01, weight_decay=1e-4, momentum=0.9)


# ---------------------------------------------------------------------
# The recipe
# ---------------------------------------------------------------------


# DECISION plan-2026-12-02T123554-0cf2bb0d/D-047
# The deleted COCO trainer's argparse defaults are LITERALS, each with the line it was read from at BASE ba16da8fb of plan 0cf2bb0d (D-005;
# `scratch_step11/frozen11_coco.tsv`, written by `freeze11_coco.py` from the `add_argument` calls with a constant default). File sha256 of
# src/train/yolo12/train_coco.py (plan 0cf2bb0d) 6c08fea06d3b29f70ca10e027fe2557058a2b77516c89810d1f11a00e0fc01be (git blob
# 3b63d46427395eb68f0f0ab213da9cc8e4b07b47); its `clipnorm=1.0` is a per-variable clip at :593 (AdamW), :597 (SGD) and :600 (Adam). The file
# is deleted; do NOT re-import it, restore it or "refresh" a literal from the recipe: the numbers are what the recipe is held to, and a
# literal that follows the recipe holds nothing. Do NOT turn a literal into a read of the code under test.
FROZEN_COCO_LINES: Dict[str, Tuple[Any, int]] = {
    "--img-size": (640, 488), "--epochs": (50, 492), "--batch-size": (16, 493), "--learning-rate": (1e-4, 494),
    "--weight-decay": (1e-4, 495), "--optimizer": ("adamw", 496), "--max-boxes": (100, 499), "--patience": (10, 503),
}
FROZEN_COCO_CLIPNORM = (1.0, "per variable", (593, 597, 600))


def legacy_defaults() -> Dict[str, Any]:
    """The argparse defaults of the deleted legacy trainer ``train.yolo12.train_coco`` as the frozen literals above (no import)."""
    return {flag: value for flag, (value, _) in FROZEN_COCO_LINES.items()}


def test_the_recipe_is_adamw_at_the_probes_lr_with_the_legacy_decay_and_clip_and_the_fixed_batch():
    optim = dm.RECIPE["optim_args"]
    legacy = legacy_defaults()
    assert legacy["--optimizer"] == optim["optimizer"] == "adamw" and legacy["--weight-decay"] == optim["weight_decay"] == 1e-4
    assert (optim["clipnorm"], optim["global_clipnorm"]) == (FROZEN_COCO_CLIPNORM[0], None), "the legacy clip is per variable at 1.0"
    assert (optim["lr"], optim["warmup_epochs"], optim["schedule"], optim["min_lr_ratio"]) == (0.002, 3, "cosine_decay", 0.01)
    assert (dm.RECIPE["batch_size"], dm.RECIPE["epochs"], dm.JIT_COMPILE) == (64, 60, False)
    assert dm.RECIPE["checkpoint_args"]["early_stopping_patience"] > dm.RECIPE["epochs"], "early stopping never cuts a run the bar was measured for"
    assert dm.RECIPE["metric_args"] == {"watch_metric": "val_map50", "watch_mode": "max"}


def test_the_recipe_values_the_legacy_trainer_does_not_share_are_the_probes_and_are_listed():
    legacy = legacy_defaults()
    assert (legacy["--learning-rate"], legacy["--batch-size"], legacy["--epochs"]) == (1e-4, 16, 50)
    assert (legacy["--img-size"], legacy["--max-boxes"], legacy["--patience"]) == (640, 100, 10)
    assert dm.DIFFERENCES.keys() == {"lr", "batch_size", "epochs", "warmup", "decay_over", "patience", "jit_compile", "image_size", "max_boxes"}
    assert all(reason and reason == reason.strip() for reason in dm.DIFFERENCES.values())


@pytest.mark.parametrize("variant", ["n", "s"])
def test_every_auto_field_of_every_group_is_listed_by_the_recipe_or_derived(variant):
    ctx = context(variant)
    resolved = {
        "optim_args": OptimArgs().resolve_auto(ctx), "metric_args": da.DetectionMetricArgs().resolve_auto(ctx),
        "checkpoint_args": CheckpointArgs().resolve_auto(ctx), "transform_args": da.DetectionTransformArgs().resolve_auto(ctx),
    }
    for name, group in resolved.items():
        left = [f.name for f in dataclasses.fields(group) if getattr(group, f.name) == AUTO]
        assert left == [], (name, left)
    assert resolved["transform_args"].image_size == 320 and resolved["optim_args"].lr == 0.002


def test_a_recipe_key_that_is_no_field_is_named():
    ctx = dataclasses.replace(context(), defaults={**SPEC.recipe(da.DATASET, "n"), "metric_args": {"watch_metrik": "val_map50"}})
    with pytest.raises(ConfigValidationError, match="watch_metrik"):
        da.DetectionMetricArgs().resolve_auto(ctx)


def test_the_recipe_notice_states_the_recipe_and_points_at_the_block_and_quotes_no_figure_of_any_gate():
    (notice,) = dm.recipe_notices_of(da.DATASET)
    level, text = notice
    assert level == "info" and dm.GATE_BLOCK in text and "detection-gate" in dm.GATE_BLOCK
    optim = dm.RECIPE["optim_args"]
    allowed = {f"{optim['lr']:g}", str(dm.BATCH_SIZE), f"{optim['weight_decay']:g}", str(optim["warmup_epochs"]), f"{optim['clipnorm']:g}",
               f"{optim['min_lr_ratio']:g}", str(da.IMAGE_SIZE), str(dm.PROBE_SIZE), str(dm.PROBE_CLASSES), "2017"}
    numbers = set(re.findall(r"\d[\d,.]*\d|\d", text.replace(da.FAMILY, "")))
    assert numbers <= allowed, f"a number in the notice that is no recipe or probe value: {sorted(numbers - allowed)}"
    # The sentences about the basis are history, true after any night; none says a thing is unmeasured or a first measurement.
    assert "chosen by a probe" in text and f"{dm.PROBE_SIZE} px" in text
    for stale in ("unmeasured", "first measurement", "not yet", "was not measured", "has not been measured"):
        assert stale not in text, stale


def test_the_gate_block_names_the_heading_and_markers_of_the_block_step_9_writes():
    assert dm.GATE_BLOCK_HEADING == "Measured: the detection gate"
    assert dm.GATE_BLOCK_MARKERS == ("<!-- detection-gate:begin -->", "<!-- detection-gate:end -->")
    assert dm.GATE_BLOCK_HEADING in dm.GATE_BLOCK


# ---------------------------------------------------------------------
# The bar's rows per variant: arithmetic, and a variant or an epoch count with no row
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "control_sd, null_p99, margin",
    [(3.6e-5, 8.9e-4, 0.005), (1e-3, 0.0049, 0.005), (1e-3, 0.005, 0.005), (1e-3, 0.0051, 0.01), (0.0036, 0.001, 0.02), (0.0, 0.0, 0.0)],
)
def test_the_margin_is_the_larger_of_three_root_two_sd_and_the_null_p99_rounded_up_to_a_half_percent(control_sd, null_p99, margin):
    assert dm.margin_of(control_sd, null_p99) == margin
    assert dm.margin_of(control_sd, null_p99) >= max(3 * math.sqrt(2) * control_sd, null_p99) - 1e-12


@pytest.mark.parametrize("p99, floor", [(15.4, 25), (17.0, 25), (15.0, 20), (15.01, 25), (0.0, 5), (20.0, 25), (20.1, 30)])
def test_the_class_floor_is_the_p99_of_the_null_class_counts_plus_five_rounded_up_to_a_multiple_of_five(p99, floor):
    assert dm.floor_of(p99) == floor


@pytest.mark.parametrize("variant", ["n", "s"])
def test_each_rows_numbers_equal_their_arithmetic_and_the_floor_is_reachable(variant):
    row = dm.MARGIN_ROWS[variant]
    assert row.margin == dm.margin_of(row.control_sd, row.null_p99) == 0.005
    assert row.floor == dm.floor_of(row.class_count_p99) == 25
    assert (row.draws, row.controls, dm.NULL_EPOCHS) == (60, 6, 60)
    assert row.floor <= dm.CLASSES_WITH_GROUND_TRUTH, "the floor is reachable by a model that covers every class the select split holds"
    # The arithmetic is not trivially the rounding grid: the measured spread is far below the margin, which the row says plainly.
    assert max(3 * math.sqrt(2) * row.control_sd, row.null_p99) < row.margin / 4


def test_the_rows_are_per_variant_and_every_variant_has_one_and_no_row_is_carried_to_another():
    assert set(dm.MARGIN_ROWS) == set(dm.VARIANTS) == {"n", "s"}
    assert dm.MARGIN_ROWS["n"] != dm.MARGIN_ROWS["s"], "measured separately: the control spreads differ"
    for variant in ("n", "s"):
        assert dm.margin_row(variant, 20) == dm.MARGIN_ROWS[variant]


@pytest.mark.parametrize("variant", ["m", "l", "x", "", "yolo12"])
def test_a_variant_with_no_measured_row_is_refused_by_name_before_the_claim(variant):
    with pytest.raises(ConfigError, match="no random-init control") as raised:
        dm.margin_row(variant, 10)
    assert "'model'" in str(raised.value) and "never carried over" in str(raised.value)


@pytest.mark.parametrize("epochs, accepted", [(1, True), (2, True), (20, True), (60, True), (61, False), (100, False)])
def test_an_epoch_count_above_the_nulls_longest_measured_run_is_refused_because_the_p99_of_the_best_of_more_draws_is_unmeasured(epochs, accepted):
    if accepted:
        assert dm.margin_row("n", epochs) == dm.MARGIN_ROWS["n"]
    else:
        with pytest.raises(ConfigError, match="'epochs'") as raised:
            dm.margin_row("n", epochs)
        assert str(dm.NULL_EPOCHS) in str(raised.value)


# ---------------------------------------------------------------------
# The geometry: a side that is a multiple of 32, refused before anything is read
# ---------------------------------------------------------------------


@pytest.mark.parametrize("side", [32, 64, 96, 320, 640])
def test_a_multiple_of_32_is_accepted(side):
    assert da.side_problem(side) is None
    da.check_side(side)


@pytest.mark.parametrize("side", [1, 31, 33, 100, 224 + 8, 321])
def test_a_side_that_is_not_a_multiple_of_32_is_refused_naming_the_key_and_the_neighbours(side):
    assert da.side_problem(side)
    with pytest.raises(ConfigError, match="transform_args.image_size") as raised:
        da.check_side(side)
    below = side // 32 * 32
    assert (f"{below} or {below + 32}" if below else "32") in str(raised.value)


@pytest.mark.parametrize("side", [0, -32, 32.0, "320", None, True])
def test_a_side_that_is_not_a_positive_int_is_refused(side):
    assert da.side_problem(side)


def test_the_rule_the_family_row_states_and_the_pure_rule_agree_on_every_side_up_to_700():
    for side in range(1, 700):
        try:
            check_image_size(SPEC, "n", {}, side)
            shared = True
        except ConfigError:
            shared = False
        assert shared == (da.side_problem(side) is None), side
    assert SPEC.stride == da.STRIDE == max(da.STRIDES) == 32


def test_the_strides_and_the_dfl_width_are_the_models_own_so_the_record_can_state_them(test_size_model):
    assert test_size_model.output_shape == (None, TEST_ANCHORS, 4 * da.REG_MAX + 5)
    assert test_size_model.get_config()["reg_max"] == da.REG_MAX


# ---------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------


@pytest.mark.parametrize("variant, total", [("n", 2_788_592), ("s", 10_413_504)])
def test_the_default_models_have_the_parameter_count_of_the_80_class_320_px_detector(variant, total):
    model = dm.create_yolo12_detector(variant=variant, num_classes=80, input_shape=(320, 320, 3))
    assert model.count_params() == total
    assert model.output_shape == (None, 2100, 144), "the output the record will state: 2,100 anchors of 4 x 16 + 80"
    assert len(model.weights) == 682


def test_the_model_at_the_test_size_is_built_in_the_factory_and_is_detection_only(test_size_model):
    assert test_size_model.get_config()["task_config"] == ["detection"]
    assert not isinstance(test_size_model.output_shape, dict) and len(test_size_model.output_shape) == 3, "one tensor, not a dict per task"
    assert test_size_model.built
    assert test_size_model.get_config()["scale"] == "n"


def test_the_small_variant_builds_with_its_own_width(test_size_model):
    small = build(variant="s")
    assert small.get_config()["scale"] == "s" and small.count_params() > test_size_model.count_params()
    assert small.output_shape == test_size_model.output_shape


def test_the_variant_table_is_n_and_s_of_the_libraries_scales():
    from dl_techniques.models.vision.yolo12.feature_extractor import YOLOv12FeatureExtractor

    assert sorted(dm.VARIANTS) == ["n", "s"] and set(dm.VARIANTS) <= set(YOLOv12FeatureExtractor.SCALE_CONFIGS)
    assert all(row == {"scale": name} for name, row in dm.VARIANTS.items())
    assert dm.TABLE_KEYS == ("scale",)


@pytest.mark.parametrize("side", [100, 33, 31])
def test_a_side_that_is_not_a_multiple_of_32_is_refused_by_the_adapter_too(side):
    with pytest.raises(ValueError, match="multiple of 32"):
        build(input_shape=(side, side, 3))


@pytest.mark.parametrize("shape", [(64, 32, 3), (64, 64, 1), (64, 64), (64, 64, 3, 1), (0, 0, 3), (64.0, 64.0, 3), (True, True, 3)])
def test_a_malformed_or_non_square_or_non_rgb_input_shape_is_refused(shape):
    with pytest.raises(ValueError, match="input_shape"):
        build(input_shape=shape)


@pytest.mark.parametrize("classes", [None, 0, -1, 2.5, True, "80"])
def test_a_class_count_that_is_not_a_positive_int_is_refused(classes):
    with pytest.raises(ValueError, match="num_classes"):
        build(num_classes=classes)


def test_an_unknown_variant_and_any_model_key_are_refused_by_name():
    with pytest.raises(ValueError, match="unknown variant 'm'"):
        build(variant="m")
    with pytest.raises(ValueError, match="model_args.reg_max"):
        build(reg_max=8)
    with pytest.raises(ValueError, match="Unknown key 'model_args.bogus'"):
        build(bogus=1)


def test_the_keywords_are_required_not_defaulted():
    with pytest.raises(TypeError):
        dm.create_yolo12_detector(variant="n", num_classes=5)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        dm.create_yolo12_detector(num_classes=5, input_shape=(64, 64, 3))  # type: ignore[call-arg]


def test_a_factory_that_builds_another_size_or_another_class_count_is_refused_by_the_proof(monkeypatch):
    import dl_techniques.models.vision.yolo12.multitask as library

    real = library.create_yolov12_multitask
    monkeypatch.setattr(library, "create_yolov12_multitask", lambda **kw: real(**{**kw, "input_shape": (96, 96, 3)}))
    with pytest.raises(ValueError, match="anchors"):
        build()
    monkeypatch.setattr(library, "create_yolov12_multitask", lambda **kw: real(**{**kw, "num_detection_classes": 7}))
    with pytest.raises(ValueError, match="width"):
        build()
    monkeypatch.setattr(library, "create_yolov12_multitask", lambda **kw: real(**{**kw, "reg_max": 8}))
    with pytest.raises(ValueError, match="width"):
        build()


def test_observe_reads_the_scale_of_a_detection_only_model_and_a_model_of_another_class_or_a_multitask_one_has_none(test_size_model):
    assert dm.observe_yolo12(test_size_model) == {"scale": "n"}
    assert dm.observe_yolo12(build(variant="s")) == {"scale": "s"}
    assert dm.observe_yolo12(keras.Sequential([keras.layers.Input((4,)), keras.layers.Dense(2)])) is None
    from dl_techniques.models.vision.yolo12.multitask import create_yolov12_multitask

    both = create_yolov12_multitask(num_detection_classes=5, num_segmentation_classes=3, input_shape=(64, 64, 3), scale="n", tasks=["detection", "segmentation"])
    assert dm.observe_yolo12(both) is None, "a detection-plus-segmentation model is not what this family builds"


# ---------------------------------------------------------------------
# The transfer declaration: a class change resets exactly the three class branches
# ---------------------------------------------------------------------


def test_the_head_is_the_three_class_branches():
    assert dm.HEAD_PATHS == tuple(f"detection_head/cls_branch_{i}" for i in range(3))
    assert SPEC.transfer == registry.TransferSpec(head=dm.HEAD_PATHS)


def test_a_class_change_resets_exactly_the_declared_branches_and_copies_the_rest():
    from train.api.init_from import _by_path, plan_transfer

    source, target = build(num_classes=5), build(num_classes=3)
    plan = plan_transfer(source, target, SPEC.transfer, head_reset=True)
    target_paths = _by_path(target, "target")
    declared = {path for path in target_paths if any(path == head or path.startswith(head + "/") for head in dm.HEAD_PATHS)}
    assert declared and set(plan.reset) == declared
    assert not plan.missing and not plan.unused
    assert len(plan.copied) + len(plan.reset) == len(target_paths)
    # The control: the class-dependent weights are all inside the declaration (a declaration of the three `*_pred` layers alone would raise).
    source_paths = _by_path(source, "source")
    differing = {path for path in target_paths if path in source_paths and tuple(source_paths[path].shape) != tuple(target_paths[path].shape)}
    assert differing and differing <= declared


def test_the_row_declares_no_source_of_another_task_so_every_cross_pair_is_the_engines_default_refusal():
    # A classifier or a DINO backbone has no entry in `sources`, so `init` from one is refused by the shared engine (step 8 pins the sentences on a
    # registered task); an entry here would be a claim that a transfer from another task was measured, and none was.
    assert SPEC.transfer.sources == {} and SPEC.transfer.pinned == () and SPEC.transfer.fixed == () and SPEC.transfer.positional == ()


def test_the_same_classes_at_another_size_copy_every_weight():
    from train.api.init_from import _by_path, plan_transfer

    source, target = build(num_classes=5), build(num_classes=5, input_shape=(96, 96, 3))
    plan = plan_transfer(source, target, SPEC.transfer, head_reset=False)
    assert not plan.reset and not plan.missing and not plan.unused
    assert len(plan.copied) == len(_by_path(target, "target"))


# ---------------------------------------------------------------------
# The groups: the data, the transform and the facts read from the cache
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(world: World, cache_dir: Path) -> Path:
    # The production max_boxes (64): the group has no key for it, so the request a run makes is the data layer's constant.
    return Path(dd.build_cache(**world_module.request(world, cache_dir, max_boxes=dd.MAX_BOXES)))


def group(world: World, cache_dir: Path, **given: Any) -> da.DetectionData:
    return da.DetectionData(dataset="coco", root=str(world.root), cache_dir=str(cache_dir), max_train_images=N_FIT, select_images=N_SELECT, **given)


def test_the_data_group_is_coco_only_and_its_defaults_are_the_data_layers_own():
    data = da.DetectionData(dataset="coco")
    assert (data.format, data.root, data.cache_dir, data.max_train_images, data.select_images) == ("coco", None, None, None, None)
    request = da.cache_request(data, 320, 42)
    from dl_techniques.datasets.vision.coco_multitask_local import COCO_DEFAULT_ROOT

    assert request == dict(
        root=COCO_DEFAULT_ROOT, cache_dir=dd.DEFAULT_CACHE_DIR, image_size=320, seed=42, max_train_images=dd.DEFAULT_FIT_IMAGES,
        select_images=dd.DEFAULT_SELECT_IMAGES, max_test_images=None, max_boxes=dd.MAX_BOXES)
    assert dd.DEFAULT_FIT_IMAGES == 20000 and dd.DEFAULT_SELECT_IMAGES == 500 and dd.MAX_BOXES == 64
    helps = {f.name: f.metadata["help"] for f in dataclasses.fields(da.DetectionData)}
    assert f"{dd.DEFAULT_FIT_IMAGES:,}" in helps["max_train_images"] and f"{dd.DEFAULT_SELECT_IMAGES:,}" in helps["select_images"]
    assert dd.DEFAULT_CACHE_DIR in helps["cache_dir"]


def test_a_given_group_value_reaches_the_request(world, cache_dir):
    request = da.cache_request(group(world, cache_dir), 32, 7)
    assert request == dict(root=str(world.root), cache_dir=str(cache_dir), image_size=32, seed=7, max_train_images=N_FIT, select_images=N_SELECT,
                           max_test_images=None, max_boxes=dd.MAX_BOXES)


@pytest.mark.parametrize("given", [{"dataset": "voc"}, {"dataset": "coco", "format": "voc"}, {"dataset": "coco", "max_train_images": 0},
                                   {"dataset": "coco", "select_images": -1}, {"dataset": "coco", "max_boxes": 64}, {"dataset": "coco", "max_samples": 5}])
def test_the_group_refuses_another_dataset_or_format_a_count_below_one_and_a_key_it_does_not_have(given):
    with pytest.raises((ConfigValidationError, ConfigError)):
        da.load_detection_data_config(given)


def test_the_data_config_loads_from_a_mapping_an_instance_and_a_yaml_file(tmp_path):
    instance = da.DetectionData(dataset="coco", max_train_images=100)
    assert da.load_detection_data_config(instance) is instance
    assert da.load_detection_data_config({"dataset": "coco", "select_images": 50}).select_images == 50
    (tmp_path / "sub").mkdir()
    path = tmp_path / "sub" / "data.yaml"
    path.write_text("dataset: coco\nroot: ../coco\ncache_dir: /absolute/derived\nmax_train_images: 7\n")
    loaded = da.load_detection_data_config(path)
    assert loaded.root == os.path.normpath(tmp_path / "coco") and loaded.cache_dir == "/absolute/derived" and loaded.max_train_images == 7
    with pytest.raises(ConfigValidationError) as raised:
        da.load_detection_data_config({"dataset": "coco", "root_": "x"})
    assert "root_" in str(raised.value)


def test_the_transform_group_has_the_image_size_and_no_augment_key():
    ctx = context(image_size=320)
    assert da.DetectionTransformArgs().resolve_auto(ctx).image_size == 320
    assert da.DetectionTransformArgs(image_size=64).resolve_auto(ctx).image_size == 64
    assert da.DetectionTransformArgs(image_size=0).problems("transform_args")
    assert [f.name for f in dataclasses.fields(da.DetectionTransformArgs)] == ["image_size"]
    with pytest.raises(ConfigError, match="image_size"):
        da.DetectionTransformArgs().resolve_auto(dataclasses.replace(ctx, image_size=None))


def test_the_facts_read_the_class_count_from_the_cache_not_from_a_number_typed_here(world, cache_dir, built):
    facts = da.detection_facts(group(world, cache_dir), world_module.SIZE, SEED)
    assert (facts.dataset, facts.num_classes, facts.image_size) == ("coco", len(CLASS_NAMES), world_module.SIZE) == ("coco", 5, 32)
    assert facts.num_classes != 80


def test_the_default_size_is_320_when_none_is_asked_and_that_cache_is_then_the_one_looked_for(world, cache_dir, built):
    with pytest.raises(ConfigError, match="no cache for this request"):
        da.detection_facts(group(world, cache_dir), None, SEED)
    assert da.IMAGE_SIZE == 320


@pytest.mark.parametrize("side", [100, 33, 31])
def test_a_side_that_is_not_a_multiple_of_32_is_refused_before_any_file_is_read(tmp_path, side):
    # Neither the root nor the cache directory exists: if the cache were read first, the refusal would be about them.
    data = da.DetectionData(dataset="coco", root=str(tmp_path / "no_such_root"), cache_dir=str(tmp_path / "no_such_cache"))
    with pytest.raises(ConfigError, match="multiple of 32"):
        da.detection_facts(data, side, SEED)


def test_a_root_that_is_not_a_coco_directory_is_refused_naming_the_file(tmp_path):
    data = da.DetectionData(dataset="coco", root=str(tmp_path / "empty_root"), cache_dir=str(tmp_path / "derived"))
    with pytest.raises(ConfigError, match="instances_train2017.json"):
        da.detection_facts(data, 64, SEED)


def test_a_missing_cache_is_refused_naming_the_builder_and_the_caches_that_exist(world, cache_dir, built):
    with pytest.raises(ConfigError, match="build_cache") as raised:
        da.detection_facts(group(world, cache_dir), world_module.SIZE, SEED + 1)
    assert built.name in str(raised.value), "the caches there were built for other requests"


@pytest.mark.parametrize("change, differs", [({"max_train_images": N_FIT - 1}, "max_train_images"), ({"select_images": N_SELECT + 1}, "select_images")])
def test_a_cache_built_for_another_count_is_refused(world, cache_dir, built, change, differs):
    data = dataclasses.replace(group(world, cache_dir), **change)
    with pytest.raises(ConfigError, match="no cache for this request"):
        da.detection_facts(data, world_module.SIZE, SEED)


def test_an_incomplete_cache_is_refused(world, cache_dir, built, tmp_path):
    import shutil

    copy_dir = tmp_path / "derived_copy"
    copy_dir.mkdir()
    shutil.copytree(built, copy_dir / built.name)
    data = group(world, copy_dir)
    assert da.detection_facts(data, world_module.SIZE, SEED).num_classes == 5
    (copy_dir / built.name / "complete.json").unlink()
    with pytest.raises(ConfigError, match="incomplete"):
        da.detection_facts(data, world_module.SIZE, SEED)


def test_a_cache_directory_inside_the_git_tree_is_refused_before_anything_is_written(world):
    inside = REPO_ROOT / "tests" / "this_cache_dir_must_never_exist"
    data = da.DetectionData(dataset="coco", root=str(world.root), cache_dir=str(inside), max_train_images=N_FIT, select_images=N_SELECT)
    with pytest.raises(ConfigError, match="git"):
        da.detection_facts(data, world_module.SIZE, SEED)
    assert not inside.exists()


# ---------------------------------------------------------------------
# The family row
# ---------------------------------------------------------------------


def test_the_row_is_one_family_two_variants_with_its_stride_resolver_observer_and_declared_head():
    (row,) = dm.builtin_detection_models()
    assert (row.family, row.tasks, da.TASK, da.FAMILY) == ("yolo12", ("object_detection",), "object_detection", "yolo12")
    assert sorted(row.load_variants()) == ["n", "s"] and row.load_factory() is dm.create_yolo12_detector
    assert row.load_resolver() is dm.resolve_detection_args and row.load_observer() is dm.observe_yolo12 and row.defaults is dm.RECIPE
    assert row.stride == 32 and row.transfer == registry.TransferSpec(head=dm.HEAD_PATHS) and row.properties == ()
    assert row.recipe(da.DATASET, "n") == row.recipe(da.DATASET, "s"), "no per-variant overlay: both variants train at one recipe"


def test_the_family_trains_this_task_only_and_every_other_family_is_refused_under_it(registered):
    assert registry.parse_model_name("yolo12/n", task=da.TASK) == ("yolo12", "n")
    assert registry.parse_model_name("yolo12/s", task=da.TASK) == ("yolo12", "s")
    others = sorted(set(registry.MODELS) - {da.FAMILY})
    assert len(others) >= 20, "the control: the other families are really registered"
    for family in others:
        with pytest.raises(ConfigError, match=f"the family '{family}' trains"):
            registry.parse_model_name(f"{family}/anything", task=da.TASK)


def test_the_family_is_refused_under_every_other_task(registered):
    tasks = sorted({task for spec in registry.MODELS.values() for task in spec.tasks} - {da.TASK})
    assert len(tasks) >= 9, tasks  # the control: the other tasks are really registered
    for task in tasks:
        with pytest.raises(ConfigError) as raised:
            registry.parse_model_name("yolo12/n", task=task)
        assert f"trains {da.TASK}" in str(raised.value) and repr(task) in str(raised.value)


@pytest.mark.parametrize("variant", ["m", "l", "x", "yolo12_n", "nano"])
def test_a_variant_the_library_has_and_the_family_does_not_offer_is_refused_by_absence(registered, variant):
    with pytest.raises(UnknownModelError, match="variant"):
        registry.parse_model_name(f"yolo12/{variant}", task=da.TASK)
    assert [n for n in registry.list_models() if n.startswith("yolo12/")] == ["yolo12/n", "yolo12/s"]


def test_importing_the_modules_and_building_the_row_imports_no_model_code_and_no_tensorflow():
    code = (
        "import sys\n"
        "from train.api import detection_args, detection_models\n"
        "specs = detection_models.builtin_detection_models()\n"
        "assert [s.family for s in specs] == ['yolo12'] and sorted(specs[0].load_variants()) == ['n', 's']\n"
        "assert specs[0].recipe('coco', 'n')['optim_args']['lr'] == 0.002 and detection_models.recipe_notices_of('coco')\n"
        "assert detection_args.side_problem(320) is None and detection_models.problems_of({}) == []\n"
        "assert detection_models.margin_row('n', 20).margin == 0.005 and detection_models.fixed_problems(detection_models.OptimArgs(), 'auto') == []\n"
        "loaded = sorted(m for m in ('keras', 'tensorflow', 'dl_techniques', 'yaml', 'train.common', 'pycocotools') if m in sys.modules)\n"
        "from train.api import cli\n"
        "lines = cli._field_help_lines(detection_args.DetectionData, 'data') + cli._field_help_lines(detection_args.DetectionMetricArgs, 'metric_args')\n"
        "assert any('data.max_train_images' in line for line in lines) and any('val_map50' in line for line in lines)\n"
        "after = sorted(m for m in ('keras', 'tensorflow', 'yaml', 'train.common', 'pycocotools') if m in sys.modules)\n"
        "print('LOADED', loaded + after)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "CUDA_VISIBLE_DEVICES": ""},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "LOADED []"
