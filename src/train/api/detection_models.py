"""The ``yolo12`` model family of ``python -m train``: the adapter, the refusal tables, the resolver, the recipe, the bar's rows and the row.

One family trains the ``object_detection`` task (its name is :data:`train.api.detection_args.FAMILY`):

``yolo12``
    ``dl_techniques.models.vision.yolo12``: the library ``YOLOv12MultiTask`` with ONLY the detection head, so the model returns one tensor
    ``(batch, anchors, 4 * reg_max + classes)`` of raw DFL box logits and class logits. The loss (``YOLOv12ObjectDetectionLoss``, built for one
    image size, one class count and one ``reg_max``), the decode and the record are the next steps'; this module holds the model and what is
    asked of it.

The registry's row needs a variants table: :data:`VARIANTS` is the API's, ``n`` and ``s`` of the library's five scales. The row is built and
tested HERE and registered with its task, in one commit (the lock-step rule); importing this module imports no model code and no keras.

Interface contract
------------------
``create_yolo12_detector(*, variant, num_classes, input_shape, **model_args)``
    :param variant: a key of :data:`VARIANTS` (``n``, ``s``).
    :param num_classes: a positive int, the data's class count (80 for COCO).
    :param input_shape: ``(size, size, 3)`` of positive ints, ``size`` a multiple of 32.
    :param model_args: nothing is accepted: :data:`ALLOWED` is empty.
    :return: a model BUILT at ``input_shape`` whose output ``(None, anchors, 4 * REG_MAX + num_classes)`` is PROVED against the arguments: the
        anchors are ``sum((size // stride) ** 2)`` over the strides and the width is ``4 * REG_MAX + num_classes``, both computed from the arguments
        and compared with the built graph's own output shape, never with the model's attributes.
    :raises ValueError: for an unknown variant, a bad shape or side, a bad class count, any key :data:`REFUSED` or :data:`SUPPLIED` holds or no
        table knows, and an output the proof does not confirm (:func:`train.api.recipes.build_model` turns it into a ``ConfigError``).
    :raises TypeError: for a missing keyword.

``resolve_detection_args(context, optim_args, model_args)``
    The row's ``resolve_model_args``. :return: the factory keywords, ``{}``: the recipe has no ``model_args`` and none is offered.
    :raises ConfigValidationError: naming EVERY refused key at once (``model_args.<key>`` and why), before the run directory is claimed.
    :raises ConfigError: for an sgd weight decay (no regularizer is built here).

``problems_of(model_args)`` / ``factory_signatures()`` / ``signature_census(signatures=None)``
    :return: one line per refusal of ``model_args`` (``[]`` for none) / ``{callable path: parameters}`` of the two library callables / the
        parameters no table names and the table keys no callable has (``{"unclassified": [...], "stale": [...]}``, :data:`UNSEEN_KEYS` excepted).

``fixed_problems(optim_args, batch_size, prefix="optim_args")``
    :param optim_args: an :class:`~train.api.args.OptimArgs`, resolved or not. :param batch_size: the config's, ``"auto"`` or a count.
    :return: the lines that refuse a value the recipe fixes, one per field whose value is neither ``"auto"`` nor the recipe's, naming the recipe's
        value. Pure, so it holds on the config as typed and on the resolved one alike (the recipe's own value is no refusal).

``precision_problems(precision, prefix="")`` / ``smoke_problems(smoke, prefix="debug_args")``
    :return: the line that refuses a ``precision`` other than ``float32`` / a ``debug_args.smoke`` run; ``[]`` for the accepted value. For the
        task config's ``problems``.

``MarginRow`` / ``MARGIN_ROWS`` / ``margin_of(control_sd, null_p99)`` / ``floor_of(class_count_p99)`` / ``margin_row(variant, epochs)``
    The two measured terms of the bar per variant. ``margin_of`` is ``ceil_to_0.005(max(3 sqrt(2) x control_sd, null_p99))``; ``floor_of`` is
    ``ceil_to_5(class_count_p99 + 5)``. :return: (``margin_row``) the variant's :class:`MarginRow`.
    :raises ConfigError: for a variant with no row (no control and no null were measured for it) and for ``epochs`` above :data:`NULL_EPOCHS`
        (the null's best of more draws is unmeasured): each before the claim.

``observe_yolo12(model)``
    The row's ``observe``. :return: ``{"scale": ...}`` of a detection-only YOLOv12 model, ``None`` for any other model.

``recipe_notices_of(dataset)``
    :return: ``[(level, text)]``: what the recipe is, how its learning rate was chosen and where the gate's numbers are. No gate figure.

``builtin_detection_models()``
    :return: the one :class:`~train.api.registry.ModelSpec` row, freshly built.

Recipe
------
AdamW at lr 0.002 (peak), weight decay 1e-4, a per-variable gradient clip of 1.0, 3 warmup epochs, a cosine to 1 percent of the peak over the
whole run, batch 64, 60 epochs, no weight EMA, ``jit_compile`` off, and a stateless horizontal flip as the only augmentation. The legacy trainer
(``train.yolo12.train_coco``) shares the optimizer, the decay and the clip; :data:`DIFFERENCES` lists the rest with a reason each.

Import rule
-----------
Module scope imports the standard library and ``train.api`` only.
"""

import math
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from . import recipes
from .args import AutoContext, OptimArgs, _is_auto, is_count
from .config import join_path, unknown_key_message
from .denoising_models import named_parameters
from .detection_args import FAMILY, REG_MAX, STRIDE, STRIDES, TASK, WATCH_METRIC, WATCH_MODE, IMAGE_SIZE, side_problem
from .errors import ConfigError, ConfigValidationError
from .registry import ModelSpec, TransferSpec

# ---------------------------------------------------------------------

_HERE = "train.api.detection_models"
_YOLO = "dl_techniques.models.vision.yolo12.multitask"

#: The two named scales: ``scale`` is the one key of the loaded model's ``get_config()`` that tells them apart. The library has three more (m, l,
#: x) that no run measured; the registry's row reads THIS table, so they are refused by absence.
VARIANTS: Dict[str, Dict[str, Any]] = {"n": {"scale": "n"}, "s": {"scale": "s"}}

#: The keys of a variant's table, which the loaded model's ``get_config()`` shows too: what :func:`observe_yolo12` reads.
TABLE_KEYS: Tuple[str, ...] = ("scale",)

# DECISION plan-2026-11-29T183107-d5e5ea4c/D-014
#: The three class branches of the detection head: every weight of the head that depends on the class count lives under one of them (a
#: declaration of the three ``cls_{i}_pred`` layers alone is refused: ``cls_c = max(in_channels, min(num_classes, 100))`` makes the whole of
#: ``cls_branch_0`` of ``n`` class-width dependent).
HEAD_PATHS: Tuple[str, ...] = tuple(f"detection_head/cls_branch_{i}" for i in range(len(STRIDES)))

# ---------------------------------------------------------------------
# What the family offers, refuses and is given
# ---------------------------------------------------------------------

#: The keys of the front door a run may set: the record names a value for each (the plan's rule that a knob is OFFERED only where a measurement
#: names one). Every rate, the batch, the optimizer and the schedule are fixed by the recipe; the rest of the engine's common keys are untouched.
OFFERED_KEYS: Tuple[str, ...] = (
    "epochs", "data.max_train_images", "data.select_images", "data.root", "data.cache_dir", "transform_args.image_size", "model",
)

# DECISION plan-2026-11-29T183107-d5e5ea4c/D-046
# NO model key is offered: `ALLOWED` is empty. The measurement record names a value for no constructor parameter (the variant is `model=yolo12/n`),
# so every parameter of the two library callables is either supplied by the task or REFUSED by name with its reason. A `model_args` key is a claim
# that the task works with it and the gate varies none; the task also builds a detection-only model, so the segmentation and classification heads'
# parameters have no meaning here. Do NOT offer `reg_max` or `kernel_initializer` "for experiments": the loss, the decode, the record and the
# export are built for the model's one DFL width, and a table key is a promise.
#: Keys of ``model_args`` the factory takes.
ALLOWED: Tuple[str, ...] = ()

_BY_VARIANT = "the variant fixes it: choose model=yolo12/<variant>"
_NOT_NAMED = "the measurement record names no value for it, and no run of this task varies it"
_NO_HEAD = "this task builds a detection-only model, so no such head exists"

#: Keys of the constructors and the legacy trainer's flags that are refused whatever their value: ``{key: why}``; ``why`` ends the sentence
#: "model_args.<key> is not offered by <family>: ...".
REFUSED: Dict[str, str] = {
    "scale": _BY_VARIANT,
    "reg_max": f"the loss, the decode and the record are built for {REG_MAX} DFL bins, and {_NOT_NAMED}",
    "kernel_initializer": _NOT_NAMED,
    "name": "the task names the model",
    "num_segmentation_classes": _NO_HEAD,
    "num_classification_classes": _NO_HEAD,
    "segmentation_filters": _NO_HEAD,
    "segmentation_dropout_rate": _NO_HEAD,
    "classification_hidden_dims": _NO_HEAD,
    "classification_dropout_rate": _NO_HEAD,
    "stateless_augmentation": "the task fixes it: the flip is stateless and always on, the reproducible stream is what makes two runs comparable",
    "shuffle_buffer": "the training order is a seeded permutation, not a shuffle buffer: the stream is stateless so that a resume continues it",
    "augment": "the one augmentation is the stateless horizontal flip, always on; there is no switch",
    "max_boxes": "the data layer fixes it (64 label rows per image), and the cache is built for it",
    "jit_compile": "the task compiles without XLA: the loss selects anchors with data-dependent shapes",
    "run_eagerly": "the task compiles a graph; an eager run would also repeat the grouped convolutions' retrace on every call",
}

#: Keywords the task or the API passes to the adapter itself (or that the data layer decides): ``{key: why}``. Naming one in ``model_args`` is
#: refused.
SUPPLIED: Dict[str, str] = {
    "variant": f"model={FAMILY}/<variant> chooses it",
    "input_shape": "it is (image_size, image_size, 3), from transform_args.image_size",
    "image_size": "it is transform_args.image_size",
    "num_classes": "it is the class count of the cache, read from its json",
    "num_detection_classes": "it is the class count of the cache, read from its json",
    "tasks": "the task builds a detection-only model (one output tensor)",
    "task_config": "the task builds a detection-only model (one output tensor)",
}

#: The callables whose signatures :func:`signature_census` classifies: the library's factory and the model it builds.
FACTORIES: Tuple[str, ...] = (f"{_YOLO}:create_yolov12_multitask", f"{_YOLO}:YOLOv12MultiTask")

#: Keys of the tables that no constructor has a parameter of, so the census cannot call them stale: the adapter's own ``variant``, the legacy
#: trainer's flags and the data layer's, which a user may carry over by habit.
UNSEEN_KEYS: Tuple[str, ...] = (
    "variant", "stateless_augmentation", "shuffle_buffer", "augment", "max_boxes", "jit_compile", "run_eagerly", "image_size",
)


def problems_of(model_args: Mapping[str, Any]) -> List[str]:
    """Return one line per refusal of ``model_args``; see the module contract."""
    lines: List[str] = []
    for key, value in model_args.items():
        name = f"model_args.{key}"
        if key in SUPPLIED:
            lines.append(f"Invalid value for {name!r}: {key} is set by the task ({SUPPLIED[key]}), got {value!r}")
        elif key in REFUSED:
            lines.append(f"Invalid value for {name!r}: {key} is not offered by {FAMILY!r} ({REFUSED[key]}), got {value!r}")
        else:
            lines.append(
                f"{unknown_key_message('model_args', key, sorted({*REFUSED, *SUPPLIED}))} {FAMILY!r} offers no model_args key; "
                "every key it knows is refused by name"
            )
    return lines


def factory_signatures() -> Dict[str, List[str]]:
    """Return ``{callable path: named parameters}`` of the library callables behind the family (``**kwargs`` left out)."""
    return {path: named_parameters(path) for path in FACTORIES}


def signature_census(signatures: Optional[Mapping[str, Sequence[str]]] = None) -> Dict[str, List[str]]:
    """Return the constructor parameters no table names and the table keys no constructor has; see the module contract."""
    if signatures is None:
        signatures = factory_signatures()
    offered = {*ALLOWED, *REFUSED, *SUPPLIED}
    present = {name for names in signatures.values() for name in names}
    return {"unclassified": sorted(present - offered), "stale": sorted(offered - present - set(UNSEEN_KEYS))}


# ---------------------------------------------------------------------
# The recipe
# ---------------------------------------------------------------------

#: The longest run the bar's null was measured for (the best of E random-init draws, E up to 60), the default epochs, and a patience that lets the
#: longest run end by itself: early stopping never cuts a run the bar was measured for.
NULL_EPOCHS = 60
EPOCHS = NULL_EPOCHS
BATCH_SIZE = 64
PATIENCE = NULL_EPOCHS + 10
LR = 0.002
WEIGHT_DECAY = 1e-4
CLIPNORM = 1.0
WARMUP_EPOCHS = 3

#: The probe that chose the learning rate: 128 px, a subset of this many classes (both are history, never the gate's setting).
PROBE_SIZE = 128
PROBE_CLASSES = 10

#: The task compiles without XLA (the loss selects anchors by boolean mask, whose shapes depend on the data); read by the task's ``compile_options``.
JIT_COMPILE = False

# DECISION plan-2026-11-29T183107-d5e5ea4c/D-045
# The optimizer is the legacy trainer's (AdamW, decay 1e-4, a PER-VARIABLE clip of 1.0 as `keras.optimizers.AdamW(clipnorm=1.0)`), NOT a global-norm
# clip: the probe that chose the learning rate (P7, P8) ran exactly that, and the plan's sentence "global-norm clip as the legacy trainers use" was
# wrong about both. The cosine runs over the WHOLE run (`decay_over="total"`, every recipe's choice) where the probe decayed over the steps after
# the warmup: `post_warmup` is refused by `check_optim_args` when the warmup is not below the epochs, and the control arm trains 2 epochs against a
# 3-epoch warmup. Measured on the real schedule: the last step is at 1.6 percent of the peak at 60 epochs and 6.4 percent at 20 (the probe's form:
# 1.0 percent at both), and the 2-epoch control ends at 67 percent of the peak, never reaching it. The warmup starts at 1e-8 (the builder's
# constant) where the probe started at 0. Do NOT switch to `global_clipnorm` or `post_warmup` to "match the plan" or "match the probe": the first
# changes the measured optimizer, the second makes the 2-epoch control arm impossible.
RECIPE: Dict[str, Any] = {
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "optim_args": recipes.optim_recipe(
        optimizer="adamw", lr=LR, weight_decay=WEIGHT_DECAY, warmup_epochs=WARMUP_EPOCHS, decay_over="total", clipnorm=CLIPNORM
    ),
    "transform_args": {},
    "metric_args": {"watch_metric": WATCH_METRIC, "watch_mode": WATCH_MODE},
    "checkpoint_args": {"early_stopping_patience": PATIENCE},
    "model_args": {},
    "data": {},
    "per_dataset": {},
    "per_variant": {},
}

#: What the recipe changes against ``train.yolo12.train_coco`` (a test reads the legacy defaults), each with its reason.
DIFFERENCES: Dict[str, str] = {
    "lr": f"{LR:g} against 1e-4: the learning-rate probe's best of three at {PROBE_SIZE} px on {PROBE_CLASSES} classes (the largest value tried)",
    "batch_size": f"{BATCH_SIZE} against 16: the probes' batch, and a batch of the loss's positive assignments that is not noise",
    "epochs": f"{EPOCHS} against 50: the longest run the bar's null was measured for",
    "warmup": f"{WARMUP_EPOCHS} epochs of steps against a tenth of the steps, from 1e-8 against 0: the probes' warmup",
    "decay_over": "the whole run against the steps after the warmup: a run shorter than the warmup must be possible (the 2-epoch control arm)",
    "patience": f"{PATIENCE} against 10: early stopping never cuts a run of {NULL_EPOCHS} epochs",
    "jit_compile": "off against on: the loss's data-dependent shapes, and CPU XLA is known to hide a GPU failure",
    "image_size": f"{IMAGE_SIZE} against 640: the cache's size, and the loss and the record are exact only for a stretch resize",
    "max_boxes": "64 against 100: the smallest of 40, 64 and 100 that drops under 0.05 percent of the train boxes",
}


def fixed_problems(optim_args: OptimArgs, batch_size: Any, prefix: str = "optim_args") -> List[str]:
    """Return the lines that refuse an optimizer field or a batch the recipe fixes; see the module contract."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-046
    # Every rate, the batch, the optimizer and the schedule are fixed by the recipe (P7's rate was measured at one batch and one schedule), and a
    # typed value is refused by name with the recipe's. The test is "not auto and not the recipe's", NOT "not auto": the task config's `problems`
    # runs on the config as typed AND again on the resolved one, where every field holds the recipe's value, so a plain "not auto" would refuse every
    # resolved run. Do NOT move this into the resolver (it is handed the resolved group and cannot tell a typed value from a filled one).
    lines: List[str] = []
    fixed = RECIPE["optim_args"]
    for name, recipe_value in fixed.items():
        value = getattr(optim_args, name)
        if not _is_auto(value) and value != recipe_value:
            lines.append(
                f"Invalid value for {join_path(prefix, name)!r}: {value!r}; the recipe fixes it at {recipe_value!r} (the measured basis of the "
                "bar's margin and of the learning rate), and no run of this task varies it"
            )
    if not _is_auto(batch_size) and batch_size != BATCH_SIZE:
        lines.append(
            f"Invalid value for 'batch_size': {batch_size!r}; the recipe fixes it at {BATCH_SIZE} (the batch the learning rate was measured at), "
            "and no run of this task varies it"
        )
    return lines


def precision_problems(precision: str, prefix: str = "") -> List[str]:
    """Return the line that refuses a ``precision`` other than ``float32``; see the module contract."""
    if precision == "float32":
        return []
    return [
        f"Invalid value for {join_path(prefix, 'precision')!r}: expected float32 for {TASK} (the loss's box and class terms and the DFL softmax "
        f"were never measured in a mixed precision), got {precision!r}"
    ]


def smoke_problems(smoke: Any, prefix: str = "debug_args") -> List[str]:
    """Return the line that refuses a ``debug_args.smoke`` run; see the module contract."""
    if not smoke:
        return []
    return [
        f"Invalid value for {join_path(prefix, 'smoke')!r}: {smoke!r}; a smoke run caps the train pool with data.max_samples, which this task's "
        "data has not: the cache is built for exact counts. Use epochs=1 with data.max_train_images and data.select_images that a small cache "
        "was built for"
    ]


# ---------------------------------------------------------------------
# The bar's rows: the margin and the class floor, per variant
# ---------------------------------------------------------------------

#: Standard deviations of the difference of two random-init draws that the margin clears, and the step the margin rounds up to.
SD_MULTIPLE = 3.0
MARGIN_STEP = 0.005
#: The floor is the p99 of the null's class counts plus this, rounded up to a multiple of it.
FLOOR_STEP = 5

#: Classes with at least one non-crowd box in the 500 selection images of the default request (every other class is excluded from the mean and from
#: the floor): the floor cannot demand more than this many.
CLASSES_WITH_GROUND_TRUTH = 79


class MarginRow(NamedTuple):
    """The measured terms of the bar of one variant, and where they come from.

    :param control_sd: standard deviation of the AP50 of six random-init BN-calibrated models (seeds 42 to 46 and 1337) on the selection split.
    :param null_p99: 99th percentile of ``max over E draws minus one draw`` of the AP50 of 60 such models, E 60 (the larger of the bootstrap and
        the normal fit; the values for E 20, 30 and 40 are not larger).
    :param class_count_p99: 99th percentile of the number of classes with AP50 above 0 over the 60 null draws and the prior detector.
    :param margin: ``margin_of(control_sd, null_p99)`` and :param floor: ``floor_of(class_count_p99)``, stored beside their inputs.
    :param draws: null draws and :param controls: control seeds behind the numbers.
    """

    control_sd: float
    null_p99: float
    class_count_p99: float
    margin: float
    floor: int
    draws: int
    controls: int


def margin_of(control_sd: float, null_p99: float) -> float:
    """Return ``ceil_to_0.005(max(3 sqrt(2) x control_sd, null_p99))``; see the module contract."""
    raw = max(SD_MULTIPLE * math.sqrt(2.0) * control_sd, null_p99)
    return round(math.ceil(round(raw / MARGIN_STEP, 9)) * MARGIN_STEP, 6)


def floor_of(class_count_p99: float) -> int:
    """Return ``ceil_to_5(class_count_p99 + 5)``; see the module contract."""
    return int(math.ceil(round((class_count_p99 + FLOOR_STEP) / FLOOR_STEP, 9)) * FLOOR_STEP)


def _row(control_sd: float, null_p99: float, class_count_p99: float) -> MarginRow:
    return MarginRow(control_sd, null_p99, class_count_p99, margin_of(control_sd, null_p99), floor_of(class_count_p99), 60, 6)


# DECISION plan-2026-11-29T183107-d5e5ea4c/D-016
# DECISION plan-2026-11-29T183107-d5e5ea4c/D-048
# One row PER VARIANT, each from its own draws (probe P9, GPU 0, the real 80-class 320 px configuration, the 500 selection images of seed 42, the
# single-label decode, N_CAL 50). `n` and `s` round to the same margin and floor, because both sit far under the 0.005 grid, not because the table
# is shared: a larger model has its own spread (the `s` control sd is 2.3 times `n`'s). The numbers are typed to 5 significant digits from the
# stored draws; `margin` and `floor` are FUNCTIONS of them (a test pins the arithmetic), so a number cannot move without its derivation. A variant
# with no row is refused before the claim (`margin_row`), and so is an epoch count above the null's longest measured run.
# Do NOT carry one variant's row to another, do NOT type a margin or a floor, and do NOT read this table anywhere but `margin_row`.
MARGIN_ROWS: Dict[str, MarginRow] = {
    "n": _row(control_sd=3.6631e-05, null_p99=8.8508e-04, class_count_p99=15.4),
    "s": _row(control_sd=8.5338e-05, null_p99=7.4364e-04, class_count_p99=17.0),
}


def margin_row(variant: str, epochs: int) -> MarginRow:
    """Return the :class:`MarginRow` of ``variant`` for a run of ``epochs``, refusing what was not measured; see the module contract."""
    if variant not in MARGIN_ROWS:
        raise ConfigError(
            f"Invalid value for 'model': {FAMILY}/{variant}: no random-init control and no null were measured for this variant, so the bar has no "
            f"margin and no class floor (the variants with a measured row are {', '.join(sorted(MARGIN_ROWS))}); a margin is measured for each "
            "variant, never carried over from another"
        )
    if isinstance(epochs, int) and not isinstance(epochs, bool) and epochs > NULL_EPOCHS:
        raise ConfigError(
            f"Invalid value for 'epochs': {epochs!r} is above {NULL_EPOCHS}, the longest run the bar's null was measured for (the best of E "
            "random-init draws grows with E, and no draw count beyond that was measured); train at most that many epochs"
        )
    return MARGIN_ROWS[variant]


# ---------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------


def create_yolo12_detector(*, variant: str, num_classes: int, input_shape: Sequence[Any], **model_args: Any) -> Any:
    """Build the detection-only YOLOv12 at ``input_shape`` and prove its output; see the module contract."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r} of {FAMILY!r}; the variants are {sorted(VARIANTS)}")
    if not is_count(num_classes):
        raise ValueError(f"num_classes must be a positive int, the data's class count, got {num_classes!r}")
    shape = tuple(input_shape)
    if len(shape) != 3 or not all(is_count(side) for side in shape) or shape[0] != shape[1] or shape[2] != 3:
        raise ValueError(f"input_shape must be (size, size, 3), one square RGB image, each a positive int, got {shape!r}")
    reason = side_problem(shape[0])
    if reason is not None:
        raise ValueError(f"input_shape {shape!r}: the side {shape[0]} {reason}")
    lines = problems_of(model_args)
    if lines:
        raise ValueError("; ".join(lines))
    from dl_techniques.models.vision.yolo12.multitask import create_yolov12_multitask

    model = create_yolov12_multitask(
        num_detection_classes=num_classes, input_shape=shape, scale=VARIANTS[variant]["scale"], tasks="detection"
    )
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-049
    # The output the record will state is PROVED against the built GRAPH: the anchors are the sum of the squared grids at the three strides and the
    # width is the DFL logits plus the classes, both computed from the ARGUMENTS and compared with `model.output_shape` (the functional model's own
    # traced shape). A model built for another size or class count would still train and report a finite loss against labels and anchors that do
    # not match it; the loss and the decode are built from these same numbers, and a mismatch here is the cheapest place to stop. Do NOT read the
    # expected numbers off the model's attributes (`reg_max`, `num_detection_classes` agree with themselves by construction), and do NOT skip the
    # check "because the factory is the library's".
    expected_anchors = sum((shape[0] // stride) ** 2 for stride in STRIDES)
    expected_width = 4 * REG_MAX + num_classes
    output = model.output_shape
    if not isinstance(output, tuple) or len(output) != 3:
        raise ValueError(f"the built model has the output {output!r}, not one tensor (batch, anchors, width): this task builds a detection-only model")
    if output[1] != expected_anchors:
        raise ValueError(
            f"the built model has {output[1]} anchors, but an image of {shape[0]} px at the strides {STRIDES} has {expected_anchors}: the loss "
            "and the decode would index the wrong cells"
        )
    if output[2] != expected_width:
        raise ValueError(
            f"the built model's output width is {output[2]}, but {REG_MAX} DFL bins on 4 edges and {num_classes} classes give {expected_width}: "
            "the loss and the decode would read the wrong columns"
        )
    return model


def observe_yolo12(model: Any) -> Optional[Dict[str, Any]]:
    """Return the variant-table keys of a detection-only YOLOv12 ``model``, and ``None`` for any other; see the module contract."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-049
    # The row HAS an `observe`: without it a file of one scale would load under a record naming another (the defect the pretrain rows closed), and
    # a detection-plus-segmentation YOLOv12 is the same class with another head set, so it answers `None`: it is not what this family builds. The
    # read is `get_config()`, the model's own serialization, not a layer walk. Do NOT drop the task test "because the record checks the output":
    # the output check sees the tensor, this one sees the scale.
    try:
        config = model.get_config()
    except (AttributeError, NotImplementedError):
        return None
    if config.get("task_config") != ["detection"] or "scale" not in config or "reg_max" not in config:
        return None
    return {key: config[key] for key in TABLE_KEYS}


# ---------------------------------------------------------------------
# The resolver
# ---------------------------------------------------------------------


def resolve_detection_args(context: AutoContext, optim_args: OptimArgs, model_args: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the adapter's keywords, which are none; see the module contract."""
    # The adapter passes no kernel regularizer, so an sgd decay would be dropped without a word; the other resolvers refuse it too.
    recipes.refuse_dropped_sgd_decay(optim_args, TASK, context.family)
    merged = recipes.merge_model_args(context, optim_args, model_args, {})
    lines = problems_of(merged)
    if lines:
        raise ConfigValidationError(lines)
    return merged


# ---------------------------------------------------------------------
# The notice
# ---------------------------------------------------------------------

# DECISION plan-2026-11-29T183107-d5e5ea4c/D-050
# The notice names WHERE the gate's numbers are and states none of them. It says how the learning rate was chosen (a probe at 128 px on 10
# classes: history, true after any night) and never that anything is "unmeasured" or "a first measurement" (a sentence about what is unmeasured
# goes false the night the gate measures it, and changing it then is a `src/` change that forces the night again, 4k D-015). The heading promises no
# outcome. Do NOT write a figure, a count or a date of the gate here, and do NOT name a variant or an epoch count in the heading: the block's body
# says what ran and what did not.
GATE_BLOCK_HEADING = "Measured: the detection gate"
GATE_BLOCK_MARKERS = ("<!-- detection-gate:begin -->", "<!-- detection-gate:end -->")
#: Where the gate's numbers live: the block of ``src/train/README.md`` between the ``detection-gate`` markers.
GATE_BLOCK = f"the README block {GATE_BLOCK_HEADING!r} (src/train/README.md, between its detection-gate markers)"


def recipe_notices_of(dataset: str) -> List[Tuple[str, str]]:
    """Return the ``(level, text)`` lines on the recipe and where the gate's results are; see the module contract."""
    optim = RECIPE["optim_args"]
    return [(
        "info",
        f"{FAMILY}: the recipe is AdamW at a peak learning rate of {optim['lr']:g}, batch {BATCH_SIZE}, weight decay {optim['weight_decay']:g}, "
        f"{optim['warmup_epochs']} warmup epochs, a cosine to {optim['min_lr_ratio']:g} of the peak over the whole run, a per-variable gradient clip "
        f"of {optim['clipnorm']:g}, no weight EMA, and a stateless horizontal flip as the only augmentation, on COCO 2017 stretched to "
        f"{IMAGE_SIZE} px. The learning rate was chosen by a probe at {PROBE_SIZE} px on a subset of {PROBE_CLASSES} classes, not at that size. "
        f"Which combinations of variant and epochs a gate trained, and what each measured, is in {GATE_BLOCK}; a combination that block does "
        "not list was not trained by a gate, and what the block measured is for the run it trained and is no promise for yours",
    )]


# ---------------------------------------------------------------------
# The row
# ---------------------------------------------------------------------


def builtin_detection_models() -> Tuple[ModelSpec, ...]:
    """Return the one yolo12 family spec, freshly built; see the module contract."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-051
    # The row is built and tested HERE and registered WITH its task: `recipes.register_builtin_models` calls this function in the commit that adds the
    # `object_detection` TaskSpec (step 6), together with the count guards. MEASURED on the dino precedent (4k step 5): registering a family alone
    # turns red the listing tests of `test_every_family_builds_from_its_defaults`, the init census, the family-count sentence of the documents, and
    # makes `python -m train list_models` list a family with no command. Do NOT add the call without the TaskSpec, nor the TaskSpec without the call.
    return (
        ModelSpec(
            family=FAMILY,
            factory=f"{_HERE}:create_yolo12_detector",
            variants_attr=f"{_HERE}:VARIANTS",
            tasks=(TASK,),
            defaults=RECIPE,
            resolve_model_args=f"{_HERE}:resolve_detection_args",
            stride=STRIDE,
            observe=f"{_HERE}:observe_yolo12",
            # A class change resets the three class branches and copies the rest (66 reset and 616 copied for `n` and `s`, 80 classes to any other,
            # either way); the same classes at another size copy every weight (682 of 682).
            transfer=TransferSpec(head=HEAD_PATHS),
        ),
    )
