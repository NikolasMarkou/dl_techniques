"""The ``object_detection`` instrument: ``train.common.detection_run`` (plan-2026-11-29T183107-d5e5ea4c step 6).

The run module holds what a detection run needs beside stock ``compile`` and ``fit``: the mAP instrument ``map_of`` over the selection stream, an epoch
zero that is read on a BatchNorm-calibrated CLONE (an untrained model read in eval mode is saturated, so a bar against it would be a bar against a
degenerate model), the two baselines that the bar adds a margin to (a prior detector and empty detections), the callback that writes ``val_map50`` and
``val_map5095`` every epoch, and the loss factory with its consistency check. An instrument that cannot fail its controls proves nothing, so each control
is a real call of the real function on a model whose output the test fixes:

* **a faithful detector** (the ground truth encoded as a head output and decoded by the repository's decode) scores high, and the mean of its per-class AP50
  is its AP50; **a deranged class map**, **boxes shifted by half a width** and **an empty model** each score near zero (the empty one exactly 0.0, never NaN);
* **a NaN in the model's output** and **a scoring exception** score NaN with the cause logged (the sequence ends such a run as diverged, by design), and a
  selection set with no ground truth is refused BEFORE the model runs;
* the forward is a graph-compiled call (an eager call of this model costs seconds per batch, D-035) and the calibration never touches the live model.

Tests write only under ``tmp_path``; the model is the real ``yolo12/n`` at 64 px (the smallest side it builds at) with 5 classes.
"""

import dataclasses
import hashlib
from types import SimpleNamespace

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.callbacks.coco_map_callback import NoGroundTruth
from train.api.detection_models import create_yolo12_detector
from train.common import detection_data, detection_run as run

from . import _detection_world as W


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("detection_run")
    return W.built_data(W.write_world(root / "coco"), root / "cache")


@pytest.fixture(scope="module")
def model():
    keras.utils.set_random_seed(7)
    return create_yolo12_detector(variant="n", num_classes=len(W.CLASS_NAMES), input_shape=(W.TASK_SIZE, W.TASK_SIZE, 3))


@pytest.fixture(scope="module")
def gt(data):
    return run.ground_truth_of(data)


def weights_digest(model):
    return hashlib.sha256(b"".join(np.ascontiguousarray(w).tobytes() for w in model.get_weights())).hexdigest()


def stub(data, detections=None, **changes):
    """A stub forward whose answer for image ``i`` is the encoding of ``detections[i]`` (the ground truth by default)."""
    truth = W.truth_detections(data) if detections is None else detections
    return W.StubForward(data, [W.encode_detections(d, W.TASK_SIZE, len(W.CLASS_NAMES)) for d in truth])


# ---------------------------------------------------------------------
# The ground truth of a split
# ---------------------------------------------------------------------


def test_the_ground_truth_of_a_split_is_in_stream_order_with_the_models_geometry(data, gt):
    assert gt.image_ids == data.select_ids.tolist() and gt.image_size == W.TASK_SIZE and gt.num_classes == len(W.CLASS_NAMES)
    assert {i: gt.sizes_hw[i] for i in gt.image_ids} == {i: tuple(s) for i, s in zip(data.select_ids.tolist(), data.select_sizes.tolist())}
    assert gt.anchors.shape == (84, 2) and gt.reg_max == 16 and gt.idx_to_cat_id == data.idx_to_cat_id
    test_gt = run.ground_truth_of(data, "test")
    assert test_gt.image_ids == data.test_ids.tolist() and test_gt.coco is data.test_gt


def test_a_split_with_no_ground_truth_is_refused_before_the_model_runs(data):
    """The control that matters: a crowd region is an ignore region, so a selection set that holds only crowd boxes has nothing a detection can score."""
    document = {"images": [{"id": i, "height": 40, "width": 50} for i in data.select_ids.tolist()], "categories": [{"id": c} for c in data.idx_to_cat_id.values()],
                "annotations": [{"id": 1, "image_id": int(data.select_ids[0]), "category_id": 1, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 1}]}
    empty = dataclasses.replace(data, select_gt=detection_data.build_coco(document))
    forward = stub(data)
    with pytest.raises(NoGroundTruth):
        run.map_of(None, empty.select_ds, run.ground_truth_of(empty), forward=forward)
    assert forward.calls == 0, "the model ran before the refusal"


# ---------------------------------------------------------------------
# The instrument and its controls
# ---------------------------------------------------------------------


def test_a_faithful_detector_scores_high_and_the_mean_of_the_per_class_ap50_is_the_ap50(data, gt):
    reading = run.map_of(None, data.select_ds, gt, forward=stub(data))
    assert reading.ap50 > 0.9 and reading.ap5095 > 0.5, reading
    finite = [v for v in reading.per_class.values() if np.isfinite(v)]
    assert len(finite) == len(W.CLASS_NAMES) and np.isclose(np.mean(finite), reading.ap50, atol=1e-9)
    assert run.classes_above_zero(reading.per_class) == len(W.CLASS_NAMES)


def test_a_deranged_class_map_scores_near_zero(data, gt):
    wrong = [[(*d[:4], (d[4] + 1) % len(W.CLASS_NAMES), d[5]) for d in image] for image in W.truth_detections(data)]
    assert run.map_of(None, data.select_ds, gt, forward=stub(data, wrong)).ap50 <= 0.1


def test_boxes_shifted_by_half_a_width_score_near_zero(data, gt):
    shifted = [[(d[0] + (d[2] - d[0]) / 2, d[1], d[2] + (d[2] - d[0]) / 2, d[3], d[4], d[5]) for d in image] for image in W.truth_detections(data)]
    assert run.map_of(None, data.select_ds, gt, forward=stub(data, shifted)).ap50 <= 0.2


def test_a_model_that_emits_nothing_scores_exactly_zero_and_not_nan(data, gt):
    reading = run.map_of(None, data.select_ds, gt, forward=stub(data, [[] for _ in data.select_ids]))
    assert reading.ap50 == 0.0 and reading.ap5095 == 0.0
    assert [v for v in reading.per_class.values()] == [0.0] * len(W.CLASS_NAMES), "a class with ground truth and no detection is a true zero"
    assert run.classes_above_zero(reading.per_class) == 0


def test_a_non_finite_output_scores_nan_and_the_cause_is_logged(data, gt, monkeypatch):
    messages = []
    monkeypatch.setattr(run.logger, "warning", lambda text, *a, **k: messages.append(str(text)))
    bad = stub(data)
    bad.outputs[0, 3, 0] = np.nan
    reading = run.map_of(None, data.select_ds, gt, forward=bad)
    assert np.isnan(reading.ap50) and np.isnan(reading.ap5095) and reading.per_class == {}
    assert any("non-finite" in text for text in messages), messages


def test_a_scoring_exception_scores_nan_and_the_cause_is_logged_never_zero(data, gt, monkeypatch):
    messages = []
    monkeypatch.setattr(run.logger, "warning", lambda text, *a, **k: messages.append(str(text)))

    original = run.score_detections

    def broken(coco, detections, *args, **kwargs):
        if not detections:  # the refusal of a split with no ground truth is made with an empty list, before the model runs
            return original(coco, detections, *args, **kwargs)
        raise RuntimeError("pycocotools exploded")

    monkeypatch.setattr(run, "score_detections", broken)
    reading = run.map_of(None, data.select_ds, gt, forward=stub(data))
    assert np.isnan(reading.ap50) and reading.per_class == {}
    assert any("RuntimeError" in text and "pycocotools exploded" in text for text in messages), messages


def test_a_stream_that_is_shorter_than_the_ground_truth_breaks_the_order_contract(data, gt):
    with pytest.raises(ValueError, match="order contract"):
        run.map_of(None, data.select_ds.take(0), gt, forward=stub(data))


def test_the_forward_of_the_real_model_is_graph_compiled_and_map_of_uses_it(data, gt, model, monkeypatch):
    forward = run.compiled_forward(model)
    assert hasattr(forward, "get_concrete_function"), "an eager call retraces every grouped convolution (D-035)"
    images = next(iter(data.select_ds))[0]
    assert np.allclose(np.asarray(forward(images)), np.asarray(model(images, training=False)), atol=1e-4)
    seen = []
    original = run.compiled_forward
    monkeypatch.setattr(run, "compiled_forward", lambda *a, **k: seen.append(1) or original(*a, **k))
    reading = run.map_of(model, data.select_ds, gt)
    assert seen == [1] and 0.0 <= reading.ap50 <= 1.0


def test_classes_above_zero_counts_only_classes_with_ground_truth(data):
    assert run.classes_above_zero({1: 0.0, 2: 0.3, 3: float("nan"), 4: 1e-9}) == 2, "NaN is a class with no ground truth, 0.0 is a miss"
    assert run.classes_with_ground_truth({1: 0.0, 2: 0.3, 3: float("nan")}) == 2


# ---------------------------------------------------------------------
# Epoch zero and the baselines
# ---------------------------------------------------------------------


def test_the_calibration_uses_fifty_passes_of_eight_images():
    assert (run.N_CAL, run.CAL_BATCH) == (50, 8)


def test_a_calibrated_clone_has_the_weights_of_the_model_and_its_own_batchnorm_statistics_and_the_model_is_untouched(data, model):
    before = weights_digest(model)
    clone = run.calibrated_clone(model, data, n_cal=3)
    assert weights_digest(model) == before, "the live model must be bitwise unchanged by the calibration (M: the calibration applied to the live model)"
    assert clone is not model
    moving = [(a, b) for a, b in zip(model.weights, clone.weights) if "moving_mean" in a.path]
    assert moving and all(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in moving[:3]), "the control: the clone's statistics moved"
    trainable = [(a, b) for a, b in zip(model.trainable_weights, clone.trainable_weights)]
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in trainable), "no gradient step: the trainable weights are the model's"


def test_epoch_zero_reads_the_clone_and_leaves_the_live_model_alone(data, model):
    loss = run.build_loss(len(W.CLASS_NAMES), W.TASK_SIZE)
    before = weights_digest(model)
    zero = run.epoch_zero(model, data, loss)
    assert weights_digest(model) == before
    assert np.isfinite(zero.loss) and zero.loss > 0 and np.isfinite(zero.ratio) and zero.ratio > 0
    assert 0.0 <= zero.reading.ap50 <= 1.0 and 0.0 <= zero.reading.ap5095 <= 1.0
    # The clone is the model with settled statistics: its class logits are of the size of an initialised head's, where the live model's eval pass is saturated.
    assert zero.logit_abs_max < 30.0, zero.logit_abs_max
    live = float(np.abs(np.asarray(run.compiled_forward(model)(next(iter(data.select_ds))[0]))[..., 64:]).max())
    assert live > 10 * zero.logit_abs_max, f"the control: the live model's eval pass is saturated ({live}) and the clone's is not ({zero.logit_abs_max})"


def test_the_prior_detector_is_the_class_share_at_the_mean_box_of_the_fit_labels(data):
    labels = np.load(f"{data.cache_path}/fit_labels.npy").reshape(-1, 5)
    labels = labels[(labels[:, 0] >= 0) & (labels[:, 1:].sum(axis=1) > 0)]
    stats = run.prior_statistics(data)
    assert set(stats) == {int(c) for c in np.unique(labels[:, 0])}
    for cls, (width, height, share) in stats.items():
        rows = labels[labels[:, 0] == cls]
        assert np.isclose(width, (rows[:, 3] - rows[:, 1]).mean()) and np.isclose(height, (rows[:, 4] - rows[:, 2]).mean())
        assert np.isclose(share, len(rows) / len(labels))
    assert np.isclose(sum(s for _, _, s in stats.values()), 1.0)
    prior = run.prior_detector(data)
    assert 0.0 <= prior.ap50 < 0.5 and np.isfinite(prior.ap5095), "a box at the centre of every image is a baseline, not a detector"


# ---------------------------------------------------------------------
# The callback and the seam
# ---------------------------------------------------------------------


def test_the_callback_writes_both_keys_every_epoch_and_a_failure_is_nan_not_zero(data, gt):
    assert run.MAP_KEYS == ("val_map50", "val_map5095")
    callback = run.MapCallback(data, forward=stub(data))
    callback.set_model(object())
    logs = {"loss": 1.0, "val_loss": 2.0}
    callback.on_epoch_end(0, logs)
    assert set(logs) == {"loss", "val_loss", *run.MAP_KEYS} and logs["val_map50"] > 0.9
    again = {"loss": 1.0}
    callback.on_epoch_end(1, again)
    assert set(again) == {"loss", *run.MAP_KEYS}, "the key is written EVERY epoch: the CSV freezes its header from the first row"
    broken = stub(data)
    broken.outputs[:] = np.nan
    nan_logs = {}
    run.MapCallback(data, forward=broken).on_epoch_end(0, nan_logs)
    assert np.isnan(nan_logs["val_map50"]) and np.isnan(nan_logs["val_map5095"])


def test_the_score_seam_picks_the_ground_truth_of_the_stream_it_is_given(data):
    score = run.scorer_of(data, forward=stub(data))
    on_select = score(None, data.select_ds)
    assert set(on_select) == {"map50", "map5095"} and on_select["map50"] > 0.9
    with pytest.raises(ValueError, match="neither the selection nor the test"):
        score(None, data.train_ds)


# ---------------------------------------------------------------------
# The loss factory
# ---------------------------------------------------------------------


def test_the_loss_is_built_for_the_models_size_classes_and_reg_max(model):
    loss = run.build_loss(len(W.CLASS_NAMES), W.TASK_SIZE)
    config = loss.get_config()
    assert (config["num_detection_classes"], tuple(config["input_shape"]), config["reg_max"], config["tasks"]) == (5, (64, 64), 16, ["detection"])
    run.check_loss(loss, model)


@pytest.mark.parametrize("size, classes, reg_max, named", [(96, 5, 16, "anchors"), (64, 7, 16, "classes"), (64, 5, 8, "reg_max")])
def test_a_loss_built_for_another_size_class_count_or_reg_max_is_refused_by_name(model, size, classes, reg_max, named):
    from dl_techniques.losses.yolo12_multitask_loss import create_yolov12_multitask_loss

    loss = create_yolov12_multitask_loss(tasks=["detection"], num_detection_classes=classes, input_shape=(size, size), reg_max=reg_max)
    with pytest.raises(ValueError, match=named):
        run.check_loss(loss, model)


def test_the_loss_and_the_decode_share_their_conventions_a_label_encoded_the_way_the_loss_trains_it_decodes_to_itself(data):
    """Review pass 2 (S7). Every decode of the gate (the library's, the night checker's numpy copy, ``predict``, the exported layer) shares one set of conventions, and a difference between them and the
    way the LOSS encodes its targets would pass all of them: the head would learn boxes that nothing reads back. Here the ground truth boxes of the selection images are encoded as the loss trains the
    head and read back by ``decode_predictions``:

    * the OWN anchors of the detection loss inside ``build_loss`` (``anchors * strides``, built in ``keras.ops`` by its own ``_make_anchors``) equal ``make_anchors_np``'s, and its per-anchor stride equals the decode's;
    * for anchors inside each box, the target distances are the loss's (anchor minus the corner for left and top, corner minus anchor for right and bottom, over the stride, clipped to
      ``[0, reg_max - 1.01]``: the formula of ``YOLOv12MultiTaskLoss.call``, repeated here because the loss computes it inside a traced closure that cannot be called alone), split into the two DFL bins
      with the loss's weights (the head that minimises its cross entropy puts exactly those two probabilities on those two bins);
    * ``decode_predictions`` on that head returns each box (within 1e-3 px), and so does the loss's own ``_dist_to_bbox``."""
    from dl_techniques.utils.yolo_decode import decode_predictions, make_anchors_np
    from train.api.detection_args import REG_MAX, STRIDES

    size, classes = W.TASK_SIZE, len(W.CLASS_NAMES)
    loss = run.build_loss(classes, size)._internal_losses["detection"]
    anchors_px = np.asarray(loss.anchors * loss.strides, np.float64)
    strides_col = np.asarray(loss.strides, np.float64)
    library_anchors, library_strides = make_anchors_np((size, size), STRIDES)
    np.testing.assert_allclose(anchors_px, library_anchors, atol=1e-6, err_msg="the loss and the decode do not put their anchors at the same pixels")
    np.testing.assert_array_equal(strides_col, np.asarray(library_strides, np.float64), err_msg="the loss and the decode do not give an anchor the same stride")
    checked, boxes_seen = 0, 0
    for image in W.truth_detections(data):
        for x1, y1, x2, y2, cls, _ in image:
            box = np.array([x1, y1, x2, y2], np.float64)
            inside = np.where((anchors_px[:, 0] > x1) & (anchors_px[:, 0] < x2) & (anchors_px[:, 1] > y1) & (anchors_px[:, 1] < y2))[0]
            usable = [a for a in inside if max(anchors_px[a, 0] - x1, x2 - anchors_px[a, 0], anchors_px[a, 1] - y1, y2 - anchors_px[a, 1]) / strides_col[a, 0] < REG_MAX - 1.01][:8]
            boxes_seen += 1
            for a in usable:
                ltrb = np.concatenate([anchors_px[a] - box[:2], box[2:] - anchors_px[a]]) / strides_col[a, 0]
                ltrb = np.clip(ltrb, 0, REG_MAX - 1.01)
                left = np.floor(ltrb)
                weight_left, weight_right = left + 1 - ltrb, ltrb - left
                head = np.full((1, len(anchors_px), 4 * REG_MAX + classes), -30.0, np.float32)
                head[..., 4 * REG_MAX:] = -20.0
                for side in range(4):
                    head[0, a, REG_MAX * side + int(left[side])] = np.log(max(weight_left[side], 1e-30))
                    if weight_right[side] > 0:
                        head[0, a, REG_MAX * side + int(left[side]) + 1] = np.log(weight_right[side])
                head[0, a, 4 * REG_MAX + int(cls)] = 5.0
                (decoded, _, which), = decode_predictions(head, library_anchors, library_strides, reg_max=REG_MAX, num_classes=classes)
                assert len(decoded) == 1 and int(which[0]) == int(cls)
                np.testing.assert_allclose(decoded[0], box, atol=1e-3, err_msg="the decode does not read back the box the loss's own target encoding writes")
                by_loss = np.asarray(loss._dist_to_bbox(keras.ops.convert_to_tensor((ltrb * strides_col[a, 0])[None], "float32"), keras.ops.convert_to_tensor(anchors_px[a][None], "float32")))[0]
                np.testing.assert_allclose(by_loss, box, atol=1e-3, err_msg="the loss's own box reading of those distances is not the box")
                checked += 1
    assert boxes_seen >= 3 and checked >= boxes_seen, f"the control must meet real boxes: {boxes_seen} boxes, {checked} anchors checked"


# ---------------------------------------------------------------------
# The per-epoch box overlay (plan 0cf2bb0d step 6; moved from the legacy COCO trainer's ``COCOVisualizationCallback``)
# ---------------------------------------------------------------------


def overlay_over(data, detections, monkeypatch, tmp_path):
    """A detection overlay callback whose model answers with ``detections`` through the stub forward, and the arguments each ``_draw_overlay`` call got."""
    drawn = []
    real = run._draw_overlay

    def spy(path, images, truth, found, names, title):
        drawn.append(SimpleNamespace(path=path, images=images, truth=truth, found=found, names=names, title=title))
        return real(path, images, truth, found, names, title)

    monkeypatch.setattr(run, "_draw_overlay", spy)
    monkeypatch.setattr(run, "compiled_forward", lambda model: stub(data, detections))
    callback = run.detection_epoch_figure(data, tmp_path / "figs", "yolo12/n")
    (tmp_path / "figs").mkdir()
    callback.set_params({"epochs": 3})
    callback.set_model(object())
    return callback, drawn


def test_the_overlay_shows_the_images_with_boxes_first_their_ground_truth_and_the_detections_the_decode_gives(data, monkeypatch, tmp_path):
    truth = W.truth_detections(data)
    callback, drawn = overlay_over(data, truth, monkeypatch, tmp_path)
    callback.on_epoch_end(0, {"val_map50": 0.5})
    (call,) = drawn
    assert call.path.name == "epoch_001_detections.png" and call.path.stat().st_size > 5000
    assert "after epoch 1" in call.title and "val AP50 0.500" in call.title
    boxed = [len(rows) > 0 for rows in call.truth]
    assert boxed == sorted(boxed, reverse=True), "an image with a trained box is shown before one without"
    assert len(call.images) == min(run.OVERLAY_IMAGES, len(data.select_ids)) and call.images.shape[1:] == (W.TASK_SIZE, W.TASK_SIZE, 3)
    for rows, (found_boxes, found_scores, found_classes) in zip(call.truth, call.found):
        assert (rows[:, 0] >= 0).all(), "the ground truth is the label rows that are not padding"
        # every detection drawn is a ground-truth box the stub encoded (the decode and NMS give it back), at its class and the stub's score
        assert np.allclose(found_scores, 0.9, atol=1e-3)
        for box, cls in zip(found_boxes, found_classes):
            same = [np.abs(np.asarray(row[1:5]) * W.TASK_SIZE - box).max() < 0.5 for row in rows if int(row[0]) == int(cls)]
            assert any(same), (box, cls)
    assert sum(len(found[0]) for found in call.found) >= 3, "the control must meet real detections"


def shown_scores(data, scores, monkeypatch, tmp_path):
    """The scores the overlay draws on each image when the model finds one box of each of ``scores`` (best first) on every image."""
    one_image = [(4.0 + 8.0 * k, 4.0 + 6.0 * (k % 3), 12.0 + 8.0 * k, 12.0 + 6.0 * (k % 3), k % len(W.CLASS_NAMES), score) for k, score in enumerate(scores)]
    callback, drawn = overlay_over(data, [one_image] * len(data.select_ids), monkeypatch, tmp_path)
    callback.on_epoch_end(0, {})
    return drawn[0].found


def test_the_overlay_draws_at_most_the_top_five_best_first_clipped_to_the_image(data, monkeypatch, tmp_path):
    scores = [0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35]
    for boxes, shown, _ in shown_scores(data, scores, monkeypatch, tmp_path):
        assert np.allclose(shown, scores[:run.OVERLAY_TOP], atol=1e-3), "the five best, best first; 0.45 and 0.35 are under the five"
        assert (boxes >= 0).all() and (boxes <= W.TASK_SIZE).all(), "clipped to the image"


def test_the_overlay_draws_only_scores_of_the_display_floor_or_more(data, monkeypatch, tmp_path):
    for _, shown, _ in shown_scores(data, [0.9, 0.5, 0.2], monkeypatch, tmp_path):
        assert np.allclose(shown, [0.9, 0.5], atol=1e-3), "0.2 is under the floor of 0.3 and fewer than five are over it"
    assert run.OVERLAY_SCORE == 0.3


def test_an_image_with_no_trained_box_is_shown_after_the_images_that_have_one(data, monkeypatch, tmp_path):
    images, labels = (np.asarray(array) for array in next(iter(data.select_ds)))
    labels = labels.copy()
    labels[0, :, 0] = -1   # the first image of the stream loses its boxes
    unboxed = dataclasses.replace(data, select_ds=tf.data.Dataset.from_tensors((images, labels)))
    callback, drawn = overlay_over(unboxed, [[] for _ in data.select_ids], monkeypatch, tmp_path)
    callback.on_epoch_end(0, {})
    (call,) = drawn
    counts = [len(rows) for rows in call.truth]
    assert counts[-1] == 0 and all(c > 0 for c in counts[:-1]), counts
    assert np.array_equal(call.images[-1], images[0]) and np.array_equal(call.images[0], images[1]), "the unboxed image moved to the end, the others kept their order"


def test_a_box_that_reaches_past_the_image_is_clipped_to_it(data, monkeypatch, tmp_path):
    reaching = [(-6.0, 10.0, 20.0, 40.0, 1, 0.9)]
    callback, drawn = overlay_over(data, [reaching] * len(data.select_ids), monkeypatch, tmp_path)
    monkeypatch.setattr(run, "decode_predictions", lambda output, *args, **keywords: [(np.asarray([[-6.0, 10.0, 20.0, 70.0]], np.float32), np.asarray([0.9], np.float32), np.asarray([1], np.int32))] * len(output))
    callback.on_epoch_end(0, {})
    boxes = drawn[0].found[0][0]
    assert boxes.tolist() == [[0.0, 10.0, 20.0, float(W.TASK_SIZE)]]


def test_the_overlay_of_a_real_model_moves_no_weight_no_statistic_and_no_global_random_state(data, model, tmp_path):
    import random

    callback = run.detection_epoch_figure(data, tmp_path, "yolo12/n")
    callback.set_params({"epochs": 3})
    callback.set_model(model)
    before = (weights_digest(model), random.getstate(), np.random.get_state()[1].copy())
    callback.on_epoch_end(0, {})
    assert callback.failed == {} and callback.written == ["epoch_001_detections.png"]
    assert (tmp_path / "epoch_001_detections.png").stat().st_size > 5000
    assert weights_digest(model) == before[0], "an overlay is a read: the weights and the BatchNorm statistics are as they were"
    assert random.getstate() == before[1] and np.array_equal(np.random.get_state()[1], before[2])
