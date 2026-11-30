"""``predict`` and ``export`` of an ``object_detection`` run (plan-2026-11-29T183107-d5e5ea4c step 7, D-012, D-029, D-060 to D-063).

The task writes a schema-v2 ``task.json`` (kind 11) and a model that returns the raw head ``(batch, anchors, 4 * reg_max + classes)``; what a user
wants is detections. Pinned here on a BatchNorm-calibrated ``yolo12/n`` at 64 px with 5 classes (an untrained model saturated in eval mode would make
every score 1.0 and hide a wrong one), written under ``tmp_path``:

* **predict**: an ``(n, 6)`` float32 array per image, ``x1, y1, x2, y2, score, class``, in the image's ORIGINAL pixels (the inverse of the one stretch the
  scorer uses), equal to the test's own forward plus ``yolo_decode`` plus the inverse; an image's answer does not depend on the images beside it and the
  same bytes give the same bits on every call; an image with nothing above the threshold gives ``(0, 6)``; the CLI writes one ``<stem>.npy`` per image
  and ``index.json`` LAST (a run that fails half way leaves no index);
* **the served layer** (``ServedDecode``, in ``keras.ops``): equals the numpy decode within the P5 bound (``1e-4 x max(1, max|expected|)``, boxes and
  scores each at their own scale) at 128 and 320 px, emits boxes NORMALIZED to the side and sigmoid scores in ``[0, 1]``;
* **export**: ``keras``, ``saved_model`` and ``tflite`` each equal the served function (read back in their own runtime), the record is written beside
  the file, another size and a model that is not the record's are refused BEFORE any file is written, ``onnx`` is refused by name with its cause before any
  file is written, and a CONTROL pins the refusal's premise: the file the unrefused exporter writes is refused by onnxruntime (the day it loads, the
  control fails and says to lift the refusal).
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import keras
import numpy as np
import pytest
from PIL import Image

from dl_techniques.utils.yolo_decode import decode_dfl_logits, decode_predictions, dist_to_xyxy, make_anchors_np, nms_per_class
from train.api import cli, exporting, predictor
from train.api.detection_args import BOX_FORMAT, DECODE, REG_MAX, RESIZE, STRIDES
from train.api.errors import ConfigError
from train.api.exporting import FORMATS, SUFFIX, TFLITE_SIBLING
from train.api.predictor import EXPORT_RULES, PREDICTORS, build_detection_record, load_model

from ._detection_world import encode_detections
from .test_export_roundtrip import read_back

TASK = "object_detection"
SIDE = 64
CLASS_NAMES = ["person", "car", "dog", "cup", "toothbrush"]
#: The bound of the shared tflite check and of P5 (D-029): relative to the largest expected value, never below 1.
RTOL = 1e-4


def record_of(side: int = SIDE, classes: List[str] = CLASS_NAMES, **changes: Any) -> Dict[str, Any]:
    asked = dict(
        model="yolo12/n", family="yolo12", variant="n", input_size=(side, side), channels=3, class_names=classes, reg_max=REG_MAX, strides=STRIDES,
        box_format=BOX_FORMAT, resize=RESIZE, decode=DECODE)
    asked.update(changes)
    return build_detection_record(**asked)


def calibrated_model(side: int, classes: int, seed: int = 0) -> Any:
    """A ``yolo12/n`` whose BatchNorm statistics were settled by train-mode passes (the epoch-zero idea): its eval scores are spread over (0, 1)."""
    from train.api.detection_models import create_yolo12_detector
    from train.common.detection_run import compiled_forward

    keras.utils.set_random_seed(seed)
    model = create_yolo12_detector(variant="n", num_classes=classes, input_shape=(side, side, 3))
    train_mode = compiled_forward(model, training=True)
    rng = np.random.default_rng(seed)
    for _ in range(20):
        train_mode(rng.uniform(0, 1, (8, side, side, 3)).astype(np.float32))
    return model


def pictures() -> Dict[str, np.ndarray]:
    """Three pictures of three shapes: wide, tall and the training size itself (a stretch that is the identity on one axis pair)."""
    rng = np.random.default_rng(7)
    return {"wide": rng.integers(0, 256, (50, 90, 3), dtype=np.uint8), "tall": rng.integers(0, 256, (120, 70, 3), dtype=np.uint8),
            "square": rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8)}


def bound_of(expected: np.ndarray) -> float:
    return RTOL * max(1.0, float(np.abs(expected).max()))


def assert_within_bound(got: np.ndarray, expected: np.ndarray, label: str) -> None:
    """Boxes (the first four columns) and scores (the rest) each against the bound of their OWN scale: a wrong score cannot hide under a box's scale."""
    assert got.shape == expected.shape, label
    for name, part in (("boxes", slice(0, 4)), ("scores", slice(4, None))):
        diff = float(np.abs(got[..., part] - expected[..., part]).max())
        assert diff <= bound_of(expected[..., part]), f"{label}: {name} differ by {diff} against {bound_of(expected[..., part])}"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One calibrated model saved as a run directory (``best_model.keras`` and ``task.json``) and loaded back by ``load_model``."""
    model = calibrated_model(SIDE, len(CLASS_NAMES))
    run = tmp_path_factory.mktemp("detection_run") / "run"
    run.mkdir()
    model.save(str(run / "best_model.keras"))
    (run / "task.json").write_text(json.dumps(record_of()))
    return SimpleNamespace(run=run, model=model, record=record_of(), loaded=load_model(run))


@pytest.fixture(scope="module")
def forward(trained):
    """The test's OWN compiled forward of the model: one batch-1 call is what the predictor must equal."""
    from train.common.detection_run import compiled_forward

    return compiled_forward(trained.model)


def oracle(forward: Any, picture: np.ndarray, record: Dict[str, Any]) -> np.ndarray:
    """What ``predict`` must give for ``picture``, written out from the library decode and nothing of ``train.api``: a PIL bilinear stretch, one forward
    of one image, ``yolo_decode`` with the record's numbers, and the inverse of the stretch (``original / side`` per axis, cut to the picture, a box with no area
    left dropped)."""
    side = record["input_size"][0]
    stretched = np.asarray(Image.fromarray(picture).convert("RGB").resize((side, side), Image.BILINEAR), np.uint8)
    raw = np.asarray(forward(stretched[None].astype(np.float32) * np.float32(1.0 / 255.0)))
    anchors, strides = make_anchors_np((side, side), record["strides"])
    wanted = record["decode"]
    (boxes, scores, classes), = decode_predictions(
        raw, anchors, strides, reg_max=record["reg_max"], num_classes=len(record["class_names"]), score_threshold=wanted["score_threshold"])
    boxes, scores, classes = nms_per_class(
        boxes, scores, classes, iou_threshold=wanted["nms_iou"], max_per_class=wanted["max_per_class"], max_total=wanted["max_total"])
    height, width = picture.shape[:2]
    limit = np.array([width, height, width, height], np.float64)
    out = np.clip(boxes.astype(np.float64) * limit / side, 0.0, limit)
    keep = (out[:, 2] > out[:, 0]) & (out[:, 3] > out[:, 1])
    return np.concatenate([out[keep], scores[keep, None], classes[keep, None]], axis=1).astype(np.float32)


# ---------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------


def test_the_predictor_and_export_rows_are_the_detection_modules_and_no_stub_is_left(trained):
    assert not hasattr(predictor, "detection_not_yet"), "a row that refused 'not built yet' is gone, not kept beside the built one"
    assert type(trained.loaded).__name__ == "DetectionPredictor" and trained.loaded.record == trained.record
    assert PREDICTORS[TASK].__name__ == "_detection_predictor"
    rule = EXPORT_RULES[TASK]
    assert rule.served is not None, "a file that decodes the head is a served function; the default would export the raw head"
    assert rule.shape_of(trained.record) == (SIDE, SIDE, 3)
    rule.check(trained.record, "keras", (SIDE, SIDE, 3))


# ---------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", ["wide", "tall", "square"])
def test_predict_equals_an_independent_forward_decode_and_the_inverse_of_the_stretch_in_the_original_pixels(trained, forward, name):
    picture = pictures()[name]
    answer = trained.loaded.predict(picture[None])["detections"]
    assert isinstance(answer, list) and len(answer) == 1
    got, want = answer[0], oracle(forward, picture, trained.record)
    assert want.shape[0] > 10, "the control: a calibrated model detects many boxes, so an empty answer cannot equal this oracle"
    assert got.dtype == np.float32 and got.shape == want.shape and got.shape[1] == 6
    np.testing.assert_array_equal(got, want)
    height, width = picture.shape[:2]
    assert (got[:, 0] >= 0).all() and (got[:, 2] <= width).all() and (got[:, 1] >= 0).all() and (got[:, 3] <= height).all()
    assert (got[:, 2] > got[:, 0]).all() and (got[:, 3] > got[:, 1]).all()
    assert (got[:, 4] >= DECODE["score_threshold"]).all() and (got[:, 4] <= 1.0).all()
    assert set(np.unique(got[:, 5])) <= set(range(len(CLASS_NAMES))) and (got[:, 5] == np.round(got[:, 5])).all()


def test_a_file_and_the_same_pixels_as_an_array_give_one_answer(trained, tmp_path):
    picture = pictures()["tall"]
    Image.fromarray(picture).save(tmp_path / "tall.png")
    from_file = trained.loaded.predict(str(tmp_path / "tall.png"))["detections"][0]
    from_array = trained.loaded.predict(picture)["detections"][0]
    np.testing.assert_array_equal(from_file, from_array)


def test_the_same_bytes_give_the_same_bits_on_every_call_whatever_stands_beside_the_image(trained):
    # One forward per image (D-061 of this plan, anchored in `detection_predictor.py`): a batch of 4 differs from four batches of 1 by 7e-6 in the raw head
    # (measured), enough to move a score's last bits; the answer for a picture must not depend on the folder it is in.
    named = pictures()
    batch = [named["wide"], named["tall"], named["square"]]
    first = trained.loaded.predict(batch)["detections"]
    second = trained.loaded.predict(batch)["detections"]
    alone = [trained.loaded.predict(picture)["detections"][0] for picture in batch]
    reversed_ = trained.loaded.predict(batch[::-1])["detections"][::-1]
    for one, again, single, other in zip(first, second, alone, reversed_):
        assert one.tobytes() == again.tobytes() == single.tobytes() == other.tobytes()
    assert len({row.tobytes() for row in first}) == 3, "the control: three pictures, three answers"


def test_an_image_with_nothing_above_the_threshold_gives_a_zero_by_six_array(trained):
    quiet = record_of(decode={**DECODE, "score_threshold": 1.0})
    answer = PREDICTORS[TASK](trained.model, quiet).predict(pictures()["wide"])["detections"]
    assert len(answer) == 1 and answer[0].shape == (0, 6) and answer[0].dtype == np.float32


def test_a_head_output_that_says_one_box_comes_back_as_that_box_in_the_original_pixels_with_its_class_and_score(trained):
    stub = PREDICTORS[TASK](trained.model, trained.record)
    stub.forward = lambda x: encode_detections([(8, 8, 40, 40, 2, 0.9)], SIDE, len(CLASS_NAMES))[None]
    answer = stub.predict(np.zeros((100, 200, 3), np.uint8))["detections"][0]
    assert answer.shape == (1, 6) and int(answer[0, 5]) == 2
    np.testing.assert_allclose(answer[0, :4], [8 * 200 / SIDE, 8 * 100 / SIDE, 40 * 200 / SIDE, 40 * 100 / SIDE], atol=0.05)
    assert abs(float(answer[0, 4]) - 0.9) < 1e-3


@pytest.mark.parametrize("bad", [np.nan, np.inf], ids=["nan", "inf"])
def test_a_model_output_that_is_not_finite_is_refused_and_one_of_another_shape_is_refused_as_not_the_records(trained, bad):
    stub = PREDICTORS[TASK](trained.model, trained.record)
    stub.forward = lambda x: np.full((1, 84, 4 * REG_MAX + len(CLASS_NAMES)), bad, np.float32)
    with pytest.raises(ConfigError, match="non-finite"):
        stub.predict(np.zeros((40, 40, 3), np.uint8))
    stub.forward = lambda x: np.zeros((1, 84, 4 * REG_MAX + 3), np.float32)
    with pytest.raises(ConfigError, match="not from one run"):
        stub.predict(np.zeros((40, 40, 3), np.uint8))


def test_a_box_that_the_cut_to_the_picture_leaves_with_no_area_is_dropped_as_the_scorer_drops_it():
    from train.api.detection_predictor import original_pixel_rows

    boxes = np.array([[10.0, 10.0, 30.0, 30.0], [70.0, 10.0, 90.0, 30.0], [-20.0, 5.0, -2.0, 20.0], [60.0, 60.0, 64.0, 64.0]], np.float32)
    rows = original_pixel_rows(boxes, np.array([0.9, 0.8, 0.7, 0.6], np.float32), np.array([1, 2, 3, 4], np.int32), height=32, width=128, size=SIDE)
    assert rows.shape == (2, 6) and rows.dtype == np.float32
    np.testing.assert_allclose(rows[:, :4], [[20.0, 5.0, 60.0, 15.0], [120.0, 30.0, 128.0, 32.0]], atol=1e-4)
    assert rows[:, 5].tolist() == [1.0, 4.0], "the box wholly right of the picture and the one wholly left of it are gone, the class column follows the rows that stay"
    assert original_pixel_rows(boxes[:0], np.zeros(0, np.float32), np.zeros(0, np.int32), height=32, width=128, size=SIDE).shape == (0, 6)


@pytest.mark.parametrize(
    "build, said",
    [
        (lambda tmp: str(tmp / "nope.png"), "is not a file"),
        (lambda tmp: np.zeros((8, 8, 3), np.float32), "uint8"),
        (lambda tmp: np.zeros((4, 4, 4, 3, 1), np.uint8), "image"),
        (lambda tmp: [], "empty"),
    ],
    ids=["missing_file", "float_array", "five_dimensions", "empty_list"],
)
def test_an_unreadable_image_is_refused_by_name(trained, tmp_path, build, said):
    with pytest.raises(ConfigError, match=said):
        trained.loaded.predict(build(tmp_path))


def test_a_file_that_is_no_picture_is_refused_naming_it(trained, tmp_path):
    (tmp_path / "text.png").write_text("not a picture")
    with pytest.raises(ConfigError, match="text.png"):
        trained.loaded.predict(str(tmp_path / "text.png"))


# ---------------------------------------------------------------------
# The command line's output
# ---------------------------------------------------------------------


def write_folder(folder: Path) -> List[Path]:
    folder.mkdir()
    files = []
    for name, picture in pictures().items():
        files.append(folder / f"{name}.png")
        Image.fromarray(picture).save(files[-1])
    return files


def test_the_command_line_writes_one_array_per_image_and_the_index_last(trained, tmp_path, capsys):
    files = sorted(write_folder(tmp_path / "pics"))  # the command line lists a directory sorted
    out = tmp_path / "out"
    assert cli.main(["predict", f"model={trained.run}", f"data={tmp_path / 'pics'}", f"out={out}"]) == 0
    assert capsys.readouterr().out.strip() == str(out)
    assert sorted(path.name for path in out.iterdir()) == sorted(["index.json", *(f"{file.stem}.npy" for file in files)])
    index = json.loads((out / "index.json").read_text())
    assert index["columns"] == ["x1", "y1", "x2", "y2", "score", "class"] and index["class_names"] == CLASS_NAMES
    assert [entry["file"] for entry in index["detections"]] == [f"{file.stem}.npy" for file in files]
    for file, entry in zip(files, index["detections"]):
        array = np.load(out / entry["file"])
        np.testing.assert_array_equal(array, trained.loaded.predict(str(file))["detections"][0])
        assert entry["path"] == str(file) and entry["shape"] == list(array.shape) and entry["count"] == array.shape[0] > 0


def test_a_writer_that_fails_half_way_leaves_its_arrays_and_no_index(trained, tmp_path):
    from train.api.detection_predictor import write_predictions

    files = write_folder(tmp_path / "pics")
    (tmp_path / "pics" / "zzz.png").write_text("not a picture")
    out = tmp_path / "half"
    with pytest.raises(ConfigError, match="zzz.png"):
        write_predictions(trained.loaded, [*files, tmp_path / "pics" / "zzz.png"], out)
    assert sorted(path.name for path in out.iterdir()) == sorted(f"{file.stem}.npy" for file in files), "the index is the LAST file: it says the run finished"


def test_two_images_with_one_stem_and_an_existing_out_are_refused_before_anything_is_written(trained, tmp_path):
    folder = tmp_path / "two"
    (folder / "a").mkdir(parents=True)
    (folder / "b").mkdir()
    for sub in ("a", "b"):
        Image.fromarray(pictures()["wide"]).save(folder / sub / "same.png")
    out = tmp_path / "out_two"
    assert cli.main(["predict", f"model={trained.run}", f"data={folder}", f"out={out}"]) == 2
    assert not out.exists()
    (tmp_path / "taken").mkdir()
    assert cli.main(["predict", f"model={trained.run}", f"data={folder / 'a'}", f"out={tmp_path / 'taken'}"]) == 2


# ---------------------------------------------------------------------
# The served layer
# ---------------------------------------------------------------------


def numpy_decode(raw: np.ndarray, side: int, classes: int) -> np.ndarray:
    """The numpy decode of the library, as the file must give it: boxes normalized by the side, then the sigmoid class scores ``(B, A, 4 + classes)``."""
    anchors, strides = make_anchors_np((side, side), STRIDES)
    boxes = dist_to_xyxy(decode_dfl_logits(raw[..., : 4 * REG_MAX], REG_MAX) * strides, anchors) / side
    return np.concatenate([boxes, 1.0 / (1.0 + np.exp(-raw[..., 4 * REG_MAX :]))], axis=-1)


@pytest.mark.parametrize("side, classes", [(128, 5), (320, 80)])
def test_the_served_layer_equals_the_numpy_decode_within_the_p5_bound_with_boxes_normalized_and_scores_in_the_unit_interval(side, classes):
    from train.common.detection_run import ServedDecode

    anchors = len(make_anchors_np((side, side), STRIDES)[0])
    raw = np.random.default_rng(side).normal(0.0, 3.0, (3, anchors, 4 * REG_MAX + classes)).astype(np.float32)
    layer = ServedDecode(side=side, num_classes=classes, reg_max=REG_MAX, strides=STRIDES)
    got, want = np.asarray(layer(raw)), numpy_decode(raw, side, classes)
    assert got.shape == (3, anchors, 4 + classes) == tuple(layer.compute_output_shape(raw.shape))
    assert_within_bound(got, want, f"{side} px")
    assert got[..., 4:].min() >= 0.0 and got[..., 4:].max() <= 1.0, "scores are checked at their own scale: a logit would leave [0, 1]"
    assert 0.3 < np.abs(got[..., :4]).max() < 5.0, "boxes are normalized to the side, not pixels (a 320 px box would be in the hundreds)"
    # the controls of the bound: a score off by 1e-3 and boxes off by half a cell each exceed it, so a bound this tight bites on both groups
    nudged = want.copy()
    nudged[..., 4:] += 1e-3
    with pytest.raises(AssertionError, match="scores differ"):
        assert_within_bound(nudged, want, "control")
    shifted = want.copy()
    shifted[..., :4] += 4.0 / side
    with pytest.raises(AssertionError, match="boxes differ"):
        assert_within_bound(shifted, want, "control")
    config = layer.get_config()
    assert (config["side"], config["num_classes"], config["reg_max"], config["strides"]) == (side, classes, REG_MAX, list(STRIDES))
    again = ServedDecode.from_config(config)
    np.testing.assert_array_equal(np.asarray(again(raw)), got)


def test_the_served_function_is_the_model_then_the_decode_so_its_boxes_times_the_side_are_the_numpy_decode_of_the_models_output(trained):
    from train.api.detection_predictor import served

    function = served(trained.model, trained.record)
    batch = np.random.default_rng(3).uniform(0, 1, (2, SIDE, SIDE, 3)).astype(np.float32)
    got = np.asarray(function(batch, training=False))
    assert_within_bound(got, numpy_decode(np.asarray(trained.model(batch, training=False)), SIDE, len(CLASS_NAMES)), "served against the decode of the model")
    assert got.shape == (2, 84, 4 + len(CLASS_NAMES)) and got[..., 4:].min() > 0.0 and got[..., 4:].max() < 1.0


# ---------------------------------------------------------------------
# export
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def sample(trained):
    """Eight images and what the served function gives on them: the reference every format is read against."""
    from train.api.detection_predictor import served

    batch = np.random.default_rng(11).uniform(0, 1, (4, SIDE, SIDE, 3)).astype(np.float32)
    return SimpleNamespace(batch=batch, expected=np.asarray(served(trained.model, trained.record)(batch, training=False)))


def export_to(trained: Any, directory: Path, fmt: str, **changes: Any) -> Path:
    name = {"keras": "m.keras", "saved_model": "m_saved_model", "tflite": "m.tflite", "onnx": "m.onnx"}[fmt]
    arguments = dict(model=trained.loaded.model, out=directory / name, format=fmt, input_shape=(SIDE, SIDE, 3), record=trained.record)
    arguments.update(changes)
    return exporting.export(**arguments)


@pytest.mark.parametrize("fmt", ["keras", "saved_model", "tflite"])
def test_each_offered_format_equals_the_served_function_in_its_own_runtime_and_writes_the_record_beside_it(trained, sample, tmp_path, fmt):
    path = export_to(trained, tmp_path, fmt)
    got = np.asarray(read_back(fmt, path, sample.batch))
    assert_within_bound(got, sample.expected, fmt)
    assert got[..., 4:].min() >= 0.0 and got[..., 4:].max() <= 1.0, "the scores of the file, read back, are probabilities"
    assert 0.0 < got[..., :4].max() < 5.0, "the boxes of the file are normalized"
    assert json.loads(Path(f"{path}.task.json").read_text()) == trained.record
    if fmt == "tflite":
        assert b"Flex" not in path.read_bytes(), "built-in operators only (a select-ops file would not run on a device without the Flex delegate)"


def test_the_keras_file_reloads_to_the_same_function_and_names_the_decode_layer(trained, sample, tmp_path):
    path = export_to(trained, tmp_path, "keras")
    reloaded = keras.models.load_model(str(path), compile=False)
    np.testing.assert_array_equal(np.asarray(reloaded(sample.batch, training=False)), sample.expected)
    assert "ServedDecode" in str(keras.saving.serialize_keras_object(reloaded)), "the decode is IN the file (NMS is not)"


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("shape", [(96, 96, 3), (SIDE, 32, 3), (SIDE, SIDE, 1)], ids=["other_size", "other_width", "other_channels"])
def test_another_size_is_refused_in_every_format_before_a_file_is_written(trained, tmp_path, fmt, shape):
    target = tmp_path / "wrong"
    with pytest.raises(ConfigError, match="trained size"):
        export_to(trained, tmp_path, fmt, out=target.with_suffix(SUFFIX.get(fmt) or ""), input_shape=shape)
    assert sorted(path.name for path in tmp_path.iterdir()) == [], "nothing at all: no file, no sibling, no record"


def test_a_model_that_is_not_the_records_is_refused_before_a_file_is_written(trained, tmp_path):
    """The `wrong-sized exports write files` lesson: a model built at 96 px, or for 3 classes, beside the record of 64 px and 5 classes."""
    for side, classes, said in ((96, 5, "96"), (SIDE, 3, "3 classes")):
        stale = calibrated_model(side, classes, seed=1)
        with pytest.raises(ConfigError, match=said):
            exporting.export(model=stale, out=tmp_path / f"stale_{side}_{classes}.keras", format="keras", input_shape=(SIDE, SIDE, 3), record=trained.record)
    assert sorted(path.name for path in tmp_path.iterdir()) == []


def test_onnx_is_refused_by_name_with_its_cause_before_a_file_is_written(trained, tmp_path, capsys):
    from train.api.detection_predictor import EXPORT_REFUSALS

    with pytest.raises(ConfigError, match=r"'onnx' of a model of the 'yolo12' family is refused: .*grouped.*XLA.*onnxruntime") as seen:
        export_to(trained, tmp_path, "onnx")
    assert "choose keras or saved_model, or tflite, which is written only when its own check passes" in str(seen.value), "the alternatives the refusal offers do not say tflite is certain"
    assert sorted(path.name for path in tmp_path.iterdir()) == [], "no .onnx, no record"
    assert list(EXPORT_REFUSALS) == [("yolo12", "onnx")], "one measured cell is refused; the other three are offered"
    assert cli.main(["export", f"model={trained.run}", f"out={tmp_path / 'cli.onnx'}", "format=onnx"]) == 2
    assert not (tmp_path / "cli.onnx").exists() and not (tmp_path / "cli.onnx.task.json").exists()
    assert "grouped" in capsys.readouterr().err


def test_the_refusal_of_onnx_still_has_its_reason_the_file_the_exporter_writes_is_refused_by_onnxruntime(trained, tmp_path):
    """The CONTROL (D-012, D-029). Without a record the exporter has no rule to refuse by, so it writes the file and reports success; onnxruntime must then refuse
    it. The day Keras stops lowering a grouped convolution to an XLA function (or tf2onnx learns to convert it) this test FAILS: lift the refusal in
    ``train.api.detection_predictor.EXPORT_REFUSALS``, offer the cell with a numeric check against the served function and delete this control."""
    onnxruntime = pytest.importorskip("onnxruntime")
    from train.api.detection_predictor import served

    path = exporting.export(model=served(trained.model, trained.record), out=tmp_path / "control.onnx", format="onnx", input_shape=(SIDE, SIDE, 3))
    assert path.is_file() and path.stat().st_size > 1000, "the premise: the exporter reports success and writes a file"
    try:
        onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as error:  # onnxruntime raises its own InvalidGraph, a subclass of Exception
        assert "INVALID_GRAPH" in str(error) or "StatefulPartitionedCall" in str(error), f"refused, but not for the measured cause: {error}"
    else:
        pytest.fail("onnxruntime now LOADS the exported detector: the refusal of onnx has lost its premise; lift EXPORT_REFUSALS, offer the cell and check it")


def test_a_tflite_cell_refused_by_its_own_check_is_not_announced_as_written_by_the_note_the_help_or_the_files_left_behind(trained, tmp_path, monkeypatch, caplog):
    """Review pass 2, S1 and S5 (plan-2026-11-29T183107-d5e5ea4c D-092). The shared export check refuses a ``tflite`` file that differs from the served
    function by more than its allowance (two smoke models were refused at the rehearsals), and the note ``export`` logs beside every file it DOES write, and the
    help of the command, said ``tflite`` is always written. A refusal is planted by a negative allowance (no file is within it); the refused world of the
    rehearsals gave the same exit 2 and the same sentence. After the refusal: the notes of the two files that were written do not say ``tflite`` is written
    without its check, the help says the condition, no ``.tflite`` and no record exist, and the SavedModel it was converted from is the one thing left (kept
    by the shared module's own contract, which never deletes: the README says so)."""
    caplog.set_level(logging.INFO, logger="dl")
    monkeypatch.setattr(exporting, "TFLITE_CHECK_RTOL", -1.0)
    export_to(trained, tmp_path, "keras")
    export_to(trained, tmp_path, "saved_model")
    with pytest.raises(ConfigError, match=r"tflite file converted .* differs from the Keras model by .*was not written"):
        export_to(trained, tmp_path, "tflite")
    notes = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Wrote ")]
    assert len(notes) == 2, notes
    for note in notes:
        assert "tflite are written" not in note and "saved_model and tflite" not in note, note
        assert "tflite is written only when its own check against the served function passes" in note, note
    helped = " ".join(cli.EXPORT_NOTES)
    assert "keras, saved_model and tflite are written" not in helped
    assert "tflite is written only when its own check against the served function passes" in helped
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        ["m.keras", "m.keras.task.json", "m_saved_model", "m_saved_model.task.json", "m.tflite" + TFLITE_SIBLING]), "no .tflite, no record: the SavedModel it came from stays"


def test_the_export_note_says_what_the_file_takes_and_gives_and_what_is_left_to_the_caller(trained):
    note = EXPORT_RULES[TASK].note(trained.record)
    for words in ("(batch, 64, 64, 3)", "[0, 1]", "(batch, 84, 9)", "normalized", "non-maximum suppression", "sigmoid", "onnx", "train package"):
        assert words in note, words
    assert TFLITE_SIBLING not in note
