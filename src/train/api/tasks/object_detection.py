"""The ``object_detection`` task: a config, a trainer and the keyword-only function.

``train_object_detection(...)`` is the function a Python caller uses and the function ``python -m train object_detection key=value ...`` calls, so the two
cannot disagree. It validates its keywords into an :class:`ObjectDetectionConfig` and hands that to :class:`ObjectDetectionTrainer`, a
:class:`~train.api.trainer.TaskTrainer` that supplies the hooks of this task and nothing else (a task overrides hooks, never stages). One family trains it,
``yolo12`` (:mod:`train.api.detection_models`): the library ``YOLOv12MultiTask`` with only the detection head. The model has no ``train_step`` of its own
and neither does the task: a run is stock ``compile`` and ``fit`` with the library detection loss (built for the model's image size, class count and
``reg_max`` by :func:`train.common.detection_run.build_loss`) plus one callback that writes the COCO AP50 of the selection split into the epoch logs.

Interface contract
------------------
``judge(best, prior, epoch_zero, margin, classes_hit, floor)`` and :class:`Verdict`
    The bar as one pure function; ``bar_is_met``, the summary's ``bar`` block and the notes read it. :param best: the best selection ``val_map50``. :param prior:
    the prior detector's AP50. :param epoch_zero: the BatchNorm-calibrated untrained model's AP50. :param margin: the variant's measured margin. :param
    classes_hit: how many classes WITH ground truth in the selection images have an AP50 above 0 at the best epoch. :param floor: the variant's class floor.
    :return: a :class:`Verdict` with the two parts (``part1_met``, ``part2_met``), the threshold ``max(prior, epoch_zero) + margin`` and a sentence that
    names the part(s) missed. A ``prior`` or an ``epoch_zero`` that is not a finite number has no threshold: part 1 is missed, the threshold is NaN and the
    sentence names the term.

``ObjectDetectionConfig``
    Frozen :class:`~train.api.config.StrictConfig`; one field per keyword of the function. ``out``, ``model`` and ``data`` are required. Groups: ``data``
    (:class:`~train.api.detection_args.DetectionData`), ``transform_args`` (the one image size), ``metric_args`` (the monitor and its direction, both
    pinned) and the shared optimizer, checkpoint, logger, analysis and debug groups. Refused before the run directory is claimed: ``analysis_args.conformal_alpha``
    (a conformal set is a set of classes), every optimizer field and the batch that differ from the recipe's, a ``precision`` other than ``float32``,
    ``debug_args.smoke``, a variant with no measured bar row, an ``epochs`` above the longest run the bar's null was measured for, an image side that is not a
    multiple of 32 and a request with no complete cache.

``ObjectDetectionTrainer(config)``
    :class:`~train.api.trainer.TaskTrainer` with ``task = "object_detection"`` and ``success_metric = "val_map50"``.

    What a run is. An epoch is ``steps_per_epoch`` batches of an INFINITE stateless stream (a seeded permutation of the cached images, a flip that mirrors
    the boxes with the image); the selection split is a finite unshuffled pass scored at every epoch end by :func:`train.common.detection_run.map_of`
    (the callback sits BEFORE the stopper, the checkpoint and the CSV logger, which read the key from the epoch logs). Nothing calls ``model.evaluate`` for
    the monitor. A resume derives a fresh train stream from ``(seed, completed steps)`` (``resume_stream``); it is NOT the unkilled run's trajectory.

    The bar has TWO parts and both are required. (1) The best ``val_map50`` of the run is STRICTLY above ``max(prior, epoch_zero) + margin``: the prior is a
    detector that puts each class's mean box at the centre of every image, epoch zero the BatchNorm-calibrated untrained model, the margin the variant's
    measured one. (2) At the best epoch at least ``floor`` classes that HAVE ground truth in the selection images have an AP50 above 0 (the guard against a
    model that learned one or two classes). A model that emits nothing, an untrained model, a prior detector and a run that meets only one part each miss;
    the run is kept, exits 1 and its summary says which part.

    ``init`` takes a run of the same family only (``yolo12``; another task's run, a classifier or a DINO backbone included, is refused before the claim by the
    engine's declared-sources sentence, and a detection run seeds no other task). The same classes copy every weight at any image size; another class
    list resets the three class branches and copies the rest (``HEAD_KEYS``). Epoch zero is then the LOADED weights' reading by ``loaded_baseline``
    (trained statistics, nothing calibrated), the bar's epoch-zero term is that reading (``max(prior, loaded) + margin``) and the summary records it as
    ``loaded_success_value``; ``init_overlap`` counts the source's fit images among this run's selection images.

    ``evaluate_and_report`` reads the best weights on the selection split again (per-class AP50 at the best epoch), scores the best checkpoint (reloaded
    from ``best_model.keras``) and the last epoch's weights on val2017, runs the data-free analysis and saves ``final_model.keras``. ``Evaluation.extras``
    carries ``prior``, ``epoch_zero``, ``margin``, ``floor``, ``best``, ``selection`` and ``bar`` (both parts with their numbers).

    The figures (``analysis_args.figures``). ``figure_callbacks`` is a per-epoch box overlay, ``epoch_NNN_detections.png``: four fixed
    selection images with their ground-truth boxes and the instrument's own detections (epoch 1, every ``max(1, epochs // 20)``, the
    last; :func:`train.common.detection_run.detection_epoch_figure`, plan 0cf2bb0d D-025). It runs one compiled ``training=False``
    forward of the model, so the run's numbers do not move.

``train_object_detection(*, out, model, data, ...)``
    :param out: run directory (a ``str`` or a ``Path``), or ``"auto"``.
    :param model: ``"yolo12/n"`` or ``"yolo12/s"``; ``python -m train list_models task=object_detection`` lists them.
    :param data: a mapping (``{"dataset": "coco"}``), a :class:`~train.api.detection_args.DetectionData`, or the path of a YAML file holding one.
    :param epochs: / ``seed`` / ``devices`` / ``resume_interrupted`` and the groups: as in
        :func:`~train.api.tasks.image_classification.train_image_classification`; ``batch_size`` and every optimizer field are the recipe's and a different
        value is refused; ``precision`` is ``float32`` only.
    :return: the :class:`~train.api.trainer.TrainResult`.
    :raises ConfigValidationError: for every bad key, listed together.
    :raises ConfigError: for a request that cannot be honoured; see :meth:`~train.api.trainer.TaskTrainer.run`.
    :raises RuntimeError: for a diverged or non-finite run.

Import rule
-----------
Module scope imports only the standard library and ``train.api``: ``python -m train object_detection help`` imports this module to print the config's keys
and must stay free of TensorFlow. Every ``keras`` and ``train.common`` name is imported inside a method.
"""

import dataclasses
import functools
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from .. import init_from, recipes, registry
from ..args import AnalysisArgs, AutoContext, CheckpointArgs, DebugArgs, LoggerArgs, OptimArgs
from ..config import (
    AUTO,
    DEFAULT_SEED,
    PATH_FORM,
    RUN_HELP,
    Auto,
    Precision,
    StrictConfig,
    resume_help,
    run_request,
    validate,
)
from ..data_args import DataFacts
from ..detection_args import (
    BOX_FORMAT,
    DECODE,
    FAMILY,
    REG_MAX,
    RESIZE,
    STRIDES,
    TASK,
    WATCH_METRIC,
    DetectionData,
    DetectionMetricArgs,
    DetectionTransformArgs,
    cache_request,
    detection_facts,
    load_detection_data_config,
    read_detection_data_file,
)
from ..detection_models import JIT_COMPILE, fixed_problems, margin_row, precision_problems, recipe_notices_of, smoke_problems
from ..predictor import DETECTION_NORMALIZE, build_detection_record
from ..run_dir import CHECKPOINTS_DIR
from ..trainer import Evaluation, FitState, TaskTrainer, TrainResult, config_problems
from .pretrain import selection_block

# ---------------------------------------------------------------------
# The bar
# ---------------------------------------------------------------------

#: The history key the checkpoint, the stopper and the CSV read, and the compiled metric names its ``val_`` twin comes from.
MAP_NAMES = ("map50", "map5095")


def non_finite_terms(prior: float, epoch_zero: float) -> List[str]:
    """Return the bar's two terms that are not finite numbers, as ``"<name> <value>"`` (``[]`` for none); see :func:`judge`."""
    return [f"{name} {value!r}" for name, value in (("prior", prior), ("epoch zero", epoch_zero)) if not math.isfinite(value)]


@dataclasses.dataclass(frozen=True)
class Verdict:
    """The two parts of the bar with the numbers behind them; see :func:`judge`."""

    threshold: float
    best: float
    classes_hit: Optional[int]
    floor: int
    part1_met: bool
    part2_met: bool
    text: str

    @property
    def met(self) -> bool:
        return self.part1_met and self.part2_met


def judge(*, best: float, prior: float, epoch_zero: float, margin: float, classes_hit: Optional[int], floor: int) -> Verdict:
    """Return the :class:`Verdict` of one run; the bar of the module contract."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-004
    # BOTH parts, each STRICT where it compares a measured number: part 1 is `best > max(prior, epoch_zero) + margin` on plain floats (a pycocotools AP is a
    # float64, so there is no float32 tie band), and the LARGER of the two terms binds (a run must beat what a box at the centre of every image and an untrained
    # model score). Part 2 is the class floor: `classes_hit >= floor`, counting only classes that have ground truth in the images that were scored. Do NOT use
    # `>=` in part 1, do NOT drop the prior or the epoch-zero term, do NOT drop either part, and do NOT count a class with no ground truth (it is NaN and
    # the floor would demand what the split cannot show).
    # A prior or an epoch-zero term that is NOT FINITE has no threshold, and the verdict says so: Python's `max(0.1, nan)` is 0.1 and `max(nan, 0.1)` is nan,
    # so a NaN term would be dropped without a word or poison the bar by position. Do NOT call `max` on the raw terms.
    broken = non_finite_terms(prior, epoch_zero)
    threshold = float("nan") if broken else max(prior, epoch_zero) + margin
    part1 = bool(not broken and best > threshold)
    part2 = bool(classes_hit is not None and classes_hit >= floor)
    words = []
    if broken:
        words.append(f"part 1 missed: the bar has no threshold, the {' and the '.join(broken)} is not a finite number")
    elif not part1:
        words.append(
            f"part 1 missed: best {WATCH_METRIC} {best:.4f} is not above max(prior {prior:.4f}, epoch zero {epoch_zero:.4f}) + margin {margin:.3f} = "
            f"{threshold:.4f}")
    if not part2:
        words.append(
            f"part 2 missed: {classes_hit} classes with ground truth have an AP50 above 0 at the best epoch, the floor is {floor}"
            if classes_hit is not None else "part 2 missed: the best epoch's per-class AP50 was not read")
    text = "both parts met: " + f"best {best:.4f} is above {threshold:.4f} and {classes_hit} classes reach the floor of {floor}" if not words else "; ".join(words)
    return Verdict(threshold, best, classes_hit, floor, part1, part2, text)


# ---------------------------------------------------------------------

_RESUME_ORDER = (
    "the training stream continues on a fresh stream derived from the seed and the steps completed (never epoch 0's order), and the selection and test "
    "streams stay fixed"
)

_STREAM_RULE = (
    "the selection and test streams are keyed on the split seed and never move; the train stream (a seeded permutation of the cached images and a flip that "
    "mirrors the boxes) is keyed on the stream_seed; a resume derives stream_seed from (seed, completed steps), the first 4 bytes of sha256, and the split "
    "never follows it"
)

_CONFORMAL = f"a conformal prediction set is a set of classes for a whole image, which a {TASK} run does not produce; its output is a list of boxes"


@dataclasses.dataclass(frozen=True)
class ObjectDetectionConfig(StrictConfig):
    """Everything an object_detection run is told; see the module contract."""

    out: str = dataclasses.field(metadata={"help": RUN_HELP["out"]})
    model: str = dataclasses.field(
        metadata={"help": f"family/variant, e.g. {FAMILY}/n; python -m train list_models task={TASK} lists them"}
    )
    data: DetectionData = dataclasses.field(
        metadata={
            "help": "the images: data.dataset=coco, with data.root (the COCO 2017 directory) and data.cache_dir (where the cache of this request lives), "
            "data.max_train_images and data.select_images; or the path of a YAML file holding them (data=data.yaml), over which dotted keys win",
            PATH_FORM: read_detection_data_file,
        }
    )
    epochs: Auto[int] = dataclasses.field(default=AUTO, metadata={"help": RUN_HELP["epochs"]})
    batch_size: Auto[int] = dataclasses.field(
        default=AUTO, metadata={"help": "batch size; auto is the recipe's, the only value accepted (the batch the learning rate was measured at)"})
    seed: int = dataclasses.field(default=DEFAULT_SEED, metadata={"help": RUN_HELP["seed"]})
    devices: Auto[Optional[int]] = dataclasses.field(default=AUTO, metadata={"help": RUN_HELP["devices"]})
    precision: Precision = dataclasses.field(
        default="float32",
        metadata={"help": "float32, the only value accepted: the loss's box and class terms and the DFL softmax were never measured in half precision"},
    )
    resume_interrupted: bool = dataclasses.field(
        default=False,
        metadata={"help": resume_help("an epoch of the 20,000-image subset takes minutes", order=_RESUME_ORDER)},
    )
    init: Optional[str] = dataclasses.field(default=None, metadata={"help": RUN_HELP["init"]})
    model_args: Dict[str, Any] = dataclasses.field(default_factory=dict, metadata={"help": RUN_HELP["model_args"]})
    optim_args: OptimArgs = dataclasses.field(default_factory=OptimArgs)
    transform_args: DetectionTransformArgs = dataclasses.field(default_factory=DetectionTransformArgs)
    metric_args: DetectionMetricArgs = dataclasses.field(default_factory=DetectionMetricArgs)
    checkpoint_args: CheckpointArgs = dataclasses.field(default_factory=CheckpointArgs)
    logger_args: LoggerArgs = dataclasses.field(default_factory=LoggerArgs)
    analysis_args: AnalysisArgs = dataclasses.field(default_factory=AnalysisArgs)
    debug_args: DebugArgs = dataclasses.field(default_factory=DebugArgs)

    def problems(self, prefix: str) -> List[str]:
        """Name the top-level fields out of range, a conformal level, a precision, a smoke run and every recipe-fixed value that differs."""
        return [
            *config_problems(self, prefix, no_conformal_for=TASK, because=_CONFORMAL),
            *precision_problems(self.precision, prefix),
            *smoke_problems(self.debug_args.smoke),
            *fixed_problems(self.optim_args, self.batch_size),
        ]


def _variant_of(config: Any) -> str:
    """The variant of ``config.model`` (``partition``, not ``parse_model_name``, which needs a populated registry: the bar is judged by hooks that unit tests
    call on a bare config)."""
    return config.model.partition("/")[2]


class ObjectDetectionTrainer(TaskTrainer):
    """The hooks of an object_detection run; see the module contract.

    :cvar initial_loss_hint: the remedy sentence of the non-finite initial loss refusal.
    :cvar resume_order: what a resume does to the training stream, for the summary's resume note.
    """

    task = TASK
    success_metric = WATCH_METRIC
    resume_order = _RESUME_ORDER
    initial_loss_hint = "Check the images and their boxes: the cache is built from the COCO annotations."

    def __init__(self, config: StrictConfig) -> None:
        super().__init__(config)
        #: The run's detection loss (``build_loss_and_metrics``), checked against the built model before the first read.
        self._loss: Optional[Any] = None
        #: The prior detector's AP50 and the epoch-zero AP50 (the sidecar's), and the best epoch's class counts: set by ``evaluate_and_report``.
        self._prior: Optional[float] = None
        self._epoch_zero: Optional[float] = None
        self._classes_hit: Optional[int] = None

    # -- data and model -------------------------------------------------

    def describe_data(self, config: ObjectDetectionConfig) -> DataFacts:
        size = config.transform_args.image_size
        return detection_facts(config.data, None if size == AUTO else size, config.seed)

    def build_data(self, config: ObjectDetectionConfig, context: AutoContext) -> Any:
        from train.common import detection_data

        request = cache_request(config.data, config.transform_args.image_size, config.seed)
        return detection_data.load_detection_batches(
            **request, batch_size=config.batch_size, eval_batch_size=detection_data.DEFAULT_EVAL_BATCH, stream_seed=None)

    def input_check(self, facts: DataFacts, data: Any) -> None:
        if data.num_classes != facts.num_classes or data.input_shape[0] != facts.image_size:
            raise RuntimeError(
                f"{type(self).__name__}: describe_data said {facts.num_classes} classes at {facts.image_size} px, but build_data loaded "
                f"{data.num_classes} classes at {data.input_shape[0]} px")

    @staticmethod
    def _model_kwargs(config: ObjectDetectionConfig, context: AutoContext) -> Dict[str, Any]:
        """Return the factory's keywords (none): the resolver refuses every ``model_args`` key by name."""
        return registry.MODELS[context.family].load_resolver()(context, config.optim_args, config.model_args)

    def build_model(self, config: ObjectDetectionConfig, context: AutoContext, data: Any) -> Any:
        return recipes.build_model(registry.MODELS[context.family], context.variant, data.num_classes, data.input_shape, self._model_kwargs(config, context))

    def task_record(self, config: ObjectDetectionConfig, context: AutoContext, data: Any) -> Dict[str, Any]:
        """Return the ``object_detection`` ``task.json`` record (schema in :mod:`train.api.predictor`); it needs nothing of the model."""
        height, width, channels = data.input_shape
        return build_detection_record(
            model=config.model, family=context.family, variant=context.variant, input_size=(height, width), channels=channels,
            class_names=list(data.class_names), reg_max=REG_MAX, strides=STRIDES, box_format=BOX_FORMAT, resize=RESIZE, decode=DECODE)

    def used_arguments(self, config: ObjectDetectionConfig, context: AutoContext) -> Dict[str, Any]:
        """Return what the run was built with, for ``config.json``: the model keywords (none) and the rows the bar reads."""
        row = margin_row(_variant_of(config), config.epochs)
        return {"model_args": recipes.serialize_model_args({}), "bar": {"margin": row.margin, "floor": row.floor, "draws": row.draws}}

    def check_model_args(self, config: ObjectDetectionConfig, context: AutoContext) -> None:
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-048
        # A variant with no margin row, or an epoch count above the longest run the null was measured for, is refused HERE, before the claim (exit 2, `out`
        # unclaimed): a run of it would train for hours and then judge itself against a margin nobody measured. Do NOT let the first read of the table
        # (`success_threshold`, after the fit) be the refusal.
        margin_row(_variant_of(config), config.epochs)
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-058
        # The family's own refusals, every refused `model_args` key at once and BEFORE the claim (the resolver runs again at the build, on the same values): a
        # key refused only at the build left a claimed directory behind (found by the first run of the task tests). Do NOT drop this call "because
        # `build_model` makes it".
        self._model_kwargs(config, context)

    # -- compile --------------------------------------------------------

    def metric_names(self, config: ObjectDetectionConfig, facts: DataFacts) -> List[str]:
        # DECISION plan-2026-10-30T132432-a865fa08/D-055: names only; a Keras metric allocates variables and the first eager op would initialise TensorFlow's
        # devices before setup_gpu. `val_map50` is the `val_` twin of `map50`, which the epoch-zero baseline holds.
        return list(MAP_NAMES)

    def build_loss_and_metrics(self, config: ObjectDetectionConfig, data: Any) -> Tuple[Any, List[Any]]:
        from train.common import detection_run

        self._loss = detection_run.build_loss(data.num_classes, data.input_shape[0])
        return self._loss, []

    def compile_options(self, config: ObjectDetectionConfig, spec: registry.ModelSpec) -> Dict[str, Any]:
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-009
        # `jit_compile=False`, explicit: the loss selects anchors by boolean mask (data-dependent shapes), and CPU XLA is known to hide a GPU failure. Do NOT
        # drop the key to "let Keras decide" (Keras 3.8 would pick XLA for a GPU), and do NOT turn it on without a GPU measurement.
        return {"jit_compile": JIT_COMPILE}

    def initial_loss_check(self, config: ObjectDetectionConfig, model: Any, data: Any) -> Tuple[Dict[str, float], float, Optional[bool]]:
        """Return the epoch-0 numbers: the loss and the AP50 and AP50:95 of the BatchNorm-calibrated clone of the untrained model; no verdict on the scale.

        :raises RuntimeError: for a non-finite loss or a reading that failed (NaN): the run diverges or the instrument is broken before training.
        :raises ValueError: for a loss that is not the model's (another size, class count or ``reg_max``).
        """
        from train.common import detection_run

        if self._loss is None:
            raise RuntimeError("initial_loss_check scores the loss compiled for the run; it was asked for before the loss was built")
        detection_run.check_loss(self._loss, model)
        zero = detection_run.epoch_zero(model, data, self._loss)
        return self._finite_baseline(zero.loss, zero.reading, "the model diverges before training"), zero.ratio, None

    def loaded_baseline(self, config: ObjectDetectionConfig, model: Any, data: Any) -> Dict[str, float]:
        """Return the epoch-0 numbers of the LOADED weights of an ``init`` run: their loss and AP50 and AP50:95 on the selection split, as they are.

        :raises RuntimeError: for a non-finite loss or a reading that failed (NaN), or a loss that was not built yet.
        :raises ValueError: for a loss that is not the model's (another size, class count or ``reg_max``).
        """
        from train.common import detection_run

        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-064
        # The engine's epoch zero under `init` is `model.evaluate`, which reports the loss only (the AP50 is written by a callback, so the monitor `val_map50` would be
        # "not a metric the compiled model reports"). The loaded weights are TRAINED, so the reading is the instrument's on the model itself, with nothing calibrated:
        # `epoch_zero` (the calibrated clone) belongs to an untrained model and would replace the source's BatchNorm statistics. Do NOT answer with
        # `initial_loss_check` here, do NOT calibrate, and do NOT fall back to the default `evaluate_loaded`.
        if self._loss is None:
            raise RuntimeError("loaded_baseline scores the loss compiled for the run; it was asked for before the loss was built")
        detection_run.check_loss(self._loss, model)
        loss, reading = detection_run.loaded_zero(model, data, self._loss)
        return self._finite_baseline(loss, reading, "the loaded weights diverge on this run's data")

    def _finite_baseline(self, loss: float, reading: Any, diverged: str) -> Dict[str, float]:
        """Return ``{"loss", "map50", "map5095"}`` of one epoch-zero reading, refusing a non-finite loss (``diverged`` says why) or a failed instrument."""
        if not math.isfinite(loss):
            raise RuntimeError(f"Initial validation loss is {loss}: {diverged}. {self.initial_loss_hint}")
        if not (math.isfinite(reading.ap50) and math.isfinite(reading.ap5095)):
            raise RuntimeError(f"Epoch zero could not be read (AP50 {reading.ap50}, AP50:95 {reading.ap5095}): the instrument failed, see the log")
        return {"loss": loss, "map50": reading.ap50, "map5095": reading.ap5095}

    def init_identity(self, config: ObjectDetectionConfig, context: AutoContext) -> Dict[str, Any]:
        """Return the scaling this run's record will hold, for an ``init`` source: the images are in ``[0, 1]`` whatever the request."""
        # The one family has no `fixed` key (no weight depends on the image size, the channels are the cache's three), so the scaling is all there is to compare.
        return {"normalize": DETECTION_NORMALIZE}

    def init_overlap(self, source: Any, config: ObjectDetectionConfig, data: Any) -> Dict[str, Any]:
        """The source's seeded fit images against this run's selection images (the ``split`` of the ``init`` block), counted by image; see the module contract."""
        import numpy as np

        from train.common import detection_data

        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-065
        # The source's fit rows are rebuilt with the SOURCE's seed and counts (its config.json) and this run's selection rows with this run's, through the one
        # `split_rows`, and intersected: the same four keys are the same split (0 overlap by construction), another seed or count is COUNTED, and anything
        # that cannot be rebuilt (another image directory, a config with no seed, a pool the json cannot hold) is `unknown`, never a refusal. Do NOT rebuild the
        # source's rows from this run's keys (the two cuts would coincide and a biased selection read 0), and do NOT count test images (val2017 is never trained on).
        size = int(data.input_shape[0])
        theirs = source.config.get("data") or {}
        before = cache_request(SimpleNamespace(root=theirs.get("root"), cache_dir=theirs.get("cache_dir"), max_train_images=theirs.get("max_train_images"),
                                               select_images=theirs.get("select_images")), size, source.config.get("seed"))
        ours = cache_request(config.data, size, config.seed)
        if not isinstance(before["seed"], int) or isinstance(before["seed"], bool):
            return init_from.split_block("unknown", "the source's config.json records no integer seed, so its fit images cannot be rebuilt")
        keys = {("seed" if name == "seed" else f"data.{name}"): before[name] for name in ("seed", "root", "max_train_images", "select_images")}
        if all(before[name] == ours[name] for name in ("seed", "root", "max_train_images", "select_images")):
            return init_from.same_split("images", keys)
        if before["root"] != ours["root"]:
            return init_from.split_block(
                "unknown", f"the source read the images of {before['root']} and this run reads {ours['root']}; rows are matched within one COCO directory only")
        meta = detection_data.check_cache(**ours).meta
        try:
            fit = detection_data.split_rows(
                meta["images_in_train_json"], meta["images_in_val_json"], before["seed"], before["max_train_images"], before["select_images"])[0]
        except detection_data.DetectionDataError as exc:
            return init_from.split_block("unknown", f"the source's fit images cannot be rebuilt: {exc}")
        selected = detection_data.split_rows(
            meta["images_in_train_json"], meta["images_in_val_json"], ours["seed"], ours["max_train_images"], ours["select_images"])[1]
        return init_from.counted_split("images", keys, int(np.intersect1d(fit, selected).size), data.n_select, 0, data.n_test)

    def unjudged_note(self, config: ObjectDetectionConfig) -> str:
        return (
            "`init_scale_warning` is null (not judged): `initial_loss_ratio` is the eval loss of the BatchNorm-calibrated clone of the untrained model over "
            "its own train-mode loss on the first selection batch (near 1 when the statistics are settled). The loss of a random detector is not a scale "
            "test, so no verdict is given; a non-finite loss is refused"
        )

    # -- the seams of the shared sequence -------------------------------

    def fit_kwargs(self, config: ObjectDetectionConfig, data: Any) -> Dict[str, Any]:
        # The train stream is INFINITE, so an epoch is `steps_per_epoch` batches by this keyword; the selection stream is a finite pass of stated length.
        return {"steps_per_epoch": data.steps_per_epoch}

    def resume_stream(self, config: ObjectDetectionConfig, data: Any, completed_steps: int) -> Optional[Any]:
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-030
        # A resumed `fit` starts a fresh iterator, so the stream the fresh process built would replay from its first element (epoch 0's order and flips).
        # `with_stream` rebuilds the SAME request on a stream seed derived from `(seed, completed_steps)`: the split, the counts and the selection and test
        # streams do not move, the train stream does. Do NOT return `data` (the replay), do NOT reseed the split, and do NOT set `resume_stream_exact`: this
        # is another stream, not the batches the unkilled run reads next.
        return data.with_stream(completed_steps)

    def _callbacks(
        self, config: ObjectDetectionConfig, data: Any, run_dir: Path, vis_dir: Path, baseline: Dict[str, float], experiment_name: str,
        last_weights: Any, resume: Any = None, best_weights: Optional[List[Any]] = None,
    ) -> Tuple[Any, List[Any]]:
        import keras

        from train.common import detection_run
        from train.common.resume_state import FinishKilledEpoch

        epoch_line, callbacks = super()._callbacks(
            config, data, run_dir, vis_dir, baseline, experiment_name, last_weights, resume, best_weights)
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-005
        # The instrument goes BEFORE the first of the stopper and the killed-epoch finisher: `EarlyStopping` and the checkpoint read the monitor from `logs`,
        # and the CSV logger, which comes after them, freezes its header from the first row it sees. A callback appended after them (`extra_callbacks`)
        # is invisible to all three (measured, P2: no `val_map50` column and the run raising at its end for want of a best_model.keras). The key is also the
        # `val_` twin of a name the epoch-zero baseline holds, and the direction is pinned `max` in `DetectionMetricArgs` (the library reads `val_map50`
        # as a metric to MINIMISE and the checkpoint would keep the WORST epoch). Do NOT use `extra_callbacks`, and do NOT move this after the loop.
        stoppers = [
            index for index, callback in enumerate(callbacks) if isinstance(callback, (keras.callbacks.EarlyStopping, FinishKilledEpoch))]
        callbacks.insert(min(stoppers), detection_run.MapCallback(data))
        return epoch_line, callbacks

    # -- the verdict ----------------------------------------------------

    def success_value(self, hist: Dict[str, List[float]]) -> float:
        """Return the best (the highest) selection ``val_map50`` of the run: the value the checkpoint saved."""
        import numpy as np

        return float(np.nanmax(np.asarray(hist[self.success_metric][self.selection_start_epoch(self.config):], dtype=np.float64)))

    def success_threshold(self, config: ObjectDetectionConfig) -> float:
        """Return ``max(prior, epoch_zero) + margin``; ``evaluate_and_report`` has read the two terms."""
        if self._prior is None or self._epoch_zero is None:
            raise RuntimeError(
                "success_threshold needs the prior detector's AP50 and the epoch-zero AP50, which evaluate_and_report works out; it was asked for before "
                "the reporting")
        broken = non_finite_terms(self._prior, self._epoch_zero)
        if broken:
            raise RuntimeError(f"the bar has no threshold: the {' and the '.join(broken)} is not a finite number")
        return float(max(self._prior, self._epoch_zero) + margin_row(_variant_of(config), config.epochs).margin)

    def _verdict(self, config: ObjectDetectionConfig, reached: float) -> Verdict:
        if self._prior is None or self._epoch_zero is None:
            raise RuntimeError("the verdict needs the prior and epoch-zero AP50, which evaluate_and_report works out")
        row = margin_row(_variant_of(config), config.epochs)
        return judge(best=reached, prior=self._prior, epoch_zero=self._epoch_zero, margin=row.margin, classes_hit=self._classes_hit, floor=row.floor)

    def bar_is_met(self, config: ObjectDetectionConfig, reached: float, threshold: float, loaded: Optional[float] = None) -> bool:
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-004
        # `threshold` is the one the sequence cut (`success_threshold`); the verdict recomputes it from its terms and the two must agree, so a task that changed
        # one and not the other fails loudly instead of judging against a number nobody reported.
        verdict = self._verdict(config, reached)
        if not math.isclose(verdict.threshold, threshold, rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"the bar's threshold {threshold!r} is not the verdict's {verdict.threshold!r}")
        return verdict.met

    # -- the log and the summary ---------------------------------------

    def epoch_line_metrics(self, config: ObjectDetectionConfig) -> Tuple[str, ...]:
        return ("loss", "val_loss", WATCH_METRIC)

    def figure_callbacks(self, config: ObjectDetectionConfig, data: Any, vis_dir: Path) -> List[Any]:
        """Return the per-epoch box overlay of the first fixed selection images; a builder that raises costs the figure and not the run."""
        from train.common.classification_viz import soft_figure_callbacks

        return soft_figure_callbacks(config.model, self._overlay_figure, config, data, vis_dir)

    @staticmethod
    def _overlay_figure(config: ObjectDetectionConfig, data: Any, vis_dir: Path) -> List[Any]:
        from train.common import detection_run

        return [detection_run.detection_epoch_figure(data, vis_dir, config.model)]

    def summary_fields(self, config: ObjectDetectionConfig, data: Any) -> Dict[str, Any]:
        return {
            "max_boxes": data.request["max_boxes"],
            "cache": {"path": data.cache_path, "digest": data.cache_digest},
            "stream": {"seed": data.seed, "stream_seed": data.stream_seed, "rule": _STREAM_RULE},
        }

    def recipe_notices(self, facts: DataFacts, family: str) -> List[Tuple[str, str]]:
        return recipe_notices_of(facts.dataset)

    def task_notes(self, config: ObjectDetectionConfig, baseline: Dict[str, float], ratio: float, data: Any) -> List[str]:
        """Return the object_detection lines of ``results_summary.json``'s ``notes``."""
        from train.common import classification_run

        checkpoint_cfg: CheckpointArgs = config.checkpoint_args
        analysis_cfg: AnalysisArgs = config.analysis_args
        row = margin_row(_variant_of(config), config.epochs)
        epoch_zero = (
            f"initial loss {baseline['loss']:.6g} and the epoch-zero AP50 {baseline['map50']:.6f} are the BatchNorm-calibrated clone's (eval over train loss "
            f"{ratio:.3g}): an untrained detector read in eval mode is saturated, so the live model is never the reference"
            if config.init is None else
            f"under `init` the initial loss {baseline['loss']:.6g} and the epoch-zero AP50 {baseline['map50']:.6f} are the loaded weights' own reading on these "
            "selection images, as they are (trained BatchNorm statistics, nothing calibrated): `epoch_zero` is that reading, so the bar's part 1 is the source's "
            "AP50 plus the margin, and `loaded_success_value` repeats it"
        )
        notes = [
            epoch_zero,
            *classification_run.RUN_NOTES[:2],
            f"`{WATCH_METRIC}` is the COCO AP at IoU 0.5 of the {data.n_select} selection images, scored at every epoch end through a graph-compiled forward "
            "and the repository's decode (one class per anchor, score floor 0.01, per-class NMS at IoU 0.45); `val_loss` is the loss on the same images",
            f"the bar has two parts, and both are required: (1) `success_value`, the best `{WATCH_METRIC}`, is strictly above `success_threshold`, "
            f"max(`prior`, `epoch_zero`) + {row.margin:.3f} (`bar.part1`: the margin is the variant's measured one, `margin_of` in "
            f"`train.api.detection_models`); (2) at least {row.floor} classes with ground truth in the selection images have an AP50 above 0 at the best epoch "
            "(`bar.part2`); a model that emits nothing, an untrained model, a prior detector and a run that meets one part only each miss",
            "`test_metrics_best` is the reloaded best_model.keras and `test_metrics_final` the last epoch's weights, both scored by the same instrument on "
            f"val2017 ({data.n_test} images), which never influenced selection",
        ]
        notes.append(
            "the model analysis is data-free (weights and spectral only; `analyzer.analyzers` lists them)"
            if analysis_cfg.model_analysis else "analysis_args.model_analysis is false: `analyzer.status` is 'skipped'"
        )
        if not checkpoint_cfg.save_best:
            notes.append("checkpoint_args.save_best is false: no best_model.keras was written, so the reload check did not run")
        if not checkpoint_cfg.save_last:
            notes.append("checkpoint_args.save_last is false: no final_model.keras was written and `model_loading_validated` is null")
        return notes

    # -- the reporting --------------------------------------------------

    def run_analysis(
        self, config: ObjectDetectionConfig, model: Any, test_data: Tuple[Any, Any], history: Any, experiment_name: str, run_dir: str
    ) -> Any:
        """Run the data-free analysis (weights and spectral only)."""
        from train.common import run_summary

        # The stock analysis reads the output as class probabilities; this model's output is the packed box and class logits of every anchor.
        return run_summary.data_free_model_analysis(model, test_data, history, experiment_name, run_dir, config.seed)

    def evaluate_and_report(self, config: ObjectDetectionConfig, data: Any, fit: FitState) -> Evaluation:
        """Run the object_detection reporting sequence; see the module contract."""
        import numpy as np

        from train.common import classification_run, detection_run, pretrain_run, run_summary
        from train.common.resume_state import FIT_STATE_NAME, read_fit_state

        checkpoint_cfg: CheckpointArgs = config.checkpoint_args
        analysis_cfg: AnalysisArgs = config.analysis_args
        metric_cfg: DetectionMetricArgs = config.metric_args
        sidecar = fit.run_dir / CHECKPOINTS_DIR / FIT_STATE_NAME
        # The epoch-zero term from the SIDECAR, always (a resume never evaluates the untrained model), and the prior detector from the labels (no model: a
        # resume reads it the same way).
        self._epoch_zero = pretrain_run.epoch_zero_val_loss(sidecar, key="map50")
        initial = read_fit_state(sidecar)["initial"]["metrics"]
        self._prior = detection_run.prior_detector(data).ap50
        broken = non_finite_terms(self._prior, self._epoch_zero)
        if broken:
            raise RuntimeError(
                f"the bar cannot be judged: the {' and the '.join(broken)} is not a finite number (the epoch-zero term is read from {sidecar}); "
                "the training is kept in the run directory")
        score = detection_run.scorer_of(data)
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-054
        # The model holds the BEST weights here (EarlyStopping restored them), which `report_data_free_run` below swaps for the last epoch's: the per-class
        # AP50 the class floor reads is the best epoch's, READ AGAIN on the selection split before the swap, not kept per epoch (a resume would lose the epochs
        # of its first process), and the difference from the logged `val_map50` is a number in the summary. Do NOT keep a per-epoch dict of per-class values
        # and do NOT read the floor from the last epoch's weights.
        at_best = detection_run.map_of(fit.model, data.select_ds, detection_run.ground_truth_of(data))
        self._classes_hit = detection_run.classes_above_zero(at_best.per_class)
        test_best: Optional[Dict[str, float]] = None
        load_error: Optional[str] = None
        max_diff: Optional[float] = None
        if checkpoint_cfg.save_best:
            test_best, load_error, max_diff = classification_run.check_best_checkpoint(
                fit.model, fit.run_dir, data.test_ds, evaluate=score, split_label="Test results")
        images, labels = next(iter(data.select_ds))
        sample = np.asarray(images)[: classification_run.LOAD_CHECK_SAMPLES]
        analysis, test_final, load_check, load_detail = run_summary.report_data_free_run(
            fit.model,
            SimpleNamespace(x_fig=np.asarray(images), y_fig=np.asarray(labels)),
            fit.history,
            fit.run_dir,
            fit.vis_dir,
            fit.experiment_name,
            run_analysis=functools.partial(self.run_analysis, config),
            model_analysis=analysis_cfg.model_analysis,
            eval_batch_size=analysis_cfg.eval_batch_size,
            last_weights=fit.last_weights,
            data=data,
            epochs_run=fit.epochs_run,
            save_last=checkpoint_cfg.save_last,
            load_sample=sample,
            evaluate=score,
        )
        visualizations: Dict[str, Any] = {"files": [], "failed": [], "skipped": not analysis_cfg.figures}
        if analysis_cfg.figures and fit.vis_dir.is_dir():
            visualizations["files"] = sorted(path.name for path in fit.vis_dir.iterdir() if path.is_file())
        hist = {key: [float(v) for v in values] for key, values in fit.history.history.items()}
        start = self.selection_start_epoch(config)
        best = run_summary.best_epoch(hist, metric_cfg.watch_metric, metric_cfg.watch_mode, first_epoch=start)
        reached = self.success_value(hist)
        row = margin_row(_variant_of(config), config.epochs)
        verdict = self._verdict(config, reached)
        with_truth = detection_run.classes_with_ground_truth(at_best.per_class)
        extras: Dict[str, Any] = {
            "prior": {"map50": self._prior, "kind": "every class's mean fit box at the centre of every selection image, scored by the class share"},
            "epoch_zero": {"map50": self._epoch_zero, "map5095": initial.get("map5095"), "loss": initial.get("loss"), "binds": bool(self._epoch_zero > self._prior)},
            "margin": {"value": row.margin, "control_sd": row.control_sd, "null_p99": row.null_p99, "draws": row.draws, "controls": row.controls,
                       "rule": "ceil_to_0.005(max(3 sqrt(2) x control_sd, null_p99))"},
            "floor": {"value": row.floor, "class_count_p99": row.class_count_p99, "classes_with_ground_truth": with_truth,
                      "reachable": bool(row.floor <= with_truth), "rule": "ceil_to_5(class_count_p99 + 5)"},
            "best": reached,
            # `per_class_ap50` (by COCO category id, null for a class with no ground truth) lets a recomputation on another device compare class by class, not only the count (D-093).
            "best_epoch_reread": {"map50": at_best.ap50, "difference": float(abs(at_best.ap50 - reached)),
                                  "classes_above_zero": self._classes_hit,
                                  "per_class_ap50": {str(cat): (float(value) if math.isfinite(value) else None) for cat, value in sorted(at_best.per_class.items())}},
            "selection": selection_block(start, fit.epochs_run, best),
            "bar": {
                "applied": not config.debug_args.smoke,
                "part1": {"success_value": reached, "success_threshold": verdict.threshold, "met": verdict.part1_met},
                "part2": {"met": verdict.part2_met, "classes_above_zero": verdict.classes_hit, "floor": verdict.floor},
                "met": verdict.met,
                "verdict": verdict.text,
            },
        }
        # Under `init` the sequence's epoch zero is the loaded weights' reading (`loaded_baseline`), which the bar's epoch-zero term already is: `bar_is_met` does
        # not add `beats_loaded` (the margin makes part 1 stricter than it), and the summary records the number as `loaded_success_value`.
        return Evaluation(
            loaded=init_from.loaded_value(config, fit.run_dir, "map50"),
            test_metrics_best=test_best,
            best_load_error=load_error,
            checkpoint_max_diff=max_diff,
            conformal=None,
            visualizations=visualizations,
            analysis=analysis,
            test_metrics_final=test_final,
            load_check=load_check,
            load_detail=load_detail,
            extras=extras,
        )


def train_object_detection(
    *,
    out: Union[str, Path],
    model: str,
    data: Union[DetectionData, Mapping[str, Any], str, Path],
    epochs: Union[int, str] = AUTO,
    batch_size: Union[int, str] = AUTO,
    seed: int = DEFAULT_SEED,
    devices: Union[int, str, None] = AUTO,
    precision: str = "float32",
    resume_interrupted: bool = False,
    init: Union[str, Path, None] = None,
    model_args: Optional[Mapping[str, Any]] = None,
    optim_args: Union[OptimArgs, Mapping[str, Any], None] = None,
    transform_args: Union[DetectionTransformArgs, Mapping[str, Any], None] = None,
    metric_args: Union[DetectionMetricArgs, Mapping[str, Any], None] = None,
    checkpoint_args: Union[CheckpointArgs, Mapping[str, Any], None] = None,
    logger_args: Union[LoggerArgs, Mapping[str, Any], None] = None,
    analysis_args: Union[AnalysisArgs, Mapping[str, Any], None] = None,
    debug_args: Union[DebugArgs, Mapping[str, Any], None] = None,
) -> TrainResult:
    """Train a YOLOv12 detector on COCO; see the module contract."""
    recipes.register_builtin_models()
    if isinstance(data, (str, Path)):
        data = load_detection_data_config(data)
    given = run_request(
        out=out, model=model, data=data, epochs=epochs, batch_size=batch_size, seed=seed,
        devices=devices, precision=precision, resume_interrupted=resume_interrupted,
        init=init, model_args=model_args,
        groups={
            "optim_args": optim_args,
            "transform_args": transform_args,
            "metric_args": metric_args,
            "checkpoint_args": checkpoint_args,
            "logger_args": logger_args,
            "analysis_args": analysis_args,
            "debug_args": debug_args,
        },
    )
    config = validate(ObjectDetectionConfig, given)
    return ObjectDetectionTrainer(config).run()
