"""The end-of-run figures and report of a segmentation run.

The per-epoch grid is a Keras callback (``train.common.segmentation_viz.SegmentationGridCallback``,
which the task attaches through its ``figure_callbacks`` hook); this module writes what is drawn once,
after training, from the BEST weights: the predictions of the first test pairs, the per-class scores, the confusion
matrix and the report of the pooled test confusion, the mIoU curve of the whole run, and (when the caller hands it the
last epoch's predictions) the best-versus-final comparison. It is the segmentation sibling of
``train.common.run_summary.write_classification_figures`` and returns a record of the same shape.

Interface contract
------------------
``write_segmentation_figures(vis_dir, images, truths, predictions, confusion, history, best_epoch, class_names,
ignore_index, monitor, final_predictions=None, final_epoch=None)``
    :param vis_dir: the existing ``visualizations`` directory.
    :param images: ``(N, H, W, 3)`` float images in [0, 1] (the rows to draw).
    :param truths: ``(N, H, W)`` class ids of those images, void included.
    :param predictions: ``(N, H, W)`` argmax class ids of the best weights on those images.
    :param confusion: ``(C, C)`` pooled pixel counts over the whole test split, ``[true, predicted]``, void
        left out (``segmentation_run.confusion_from_dataset``).
    :param history: ``{"miou": [...], "val_miou": [...], ...}`` per epoch.
    :param best_epoch: the 1-based epoch the run kept.
    :param class_names: one name per class.
    :param ignore_index: the void value of ``truths``, or ``None``.
    :param monitor: the checkpoint metric, printed in the curve's label.
    :param final_predictions: ``(N, H, W)`` argmax class ids of the LAST epoch's weights on the same ``images``, or
        ``None`` (the default) for a run whose best epoch is the last, where both columns would be the same weights.
    :param final_epoch: the 1-based last epoch, printed in the column title; read only with ``final_predictions``.
    :return: ``{"files": [names written, in order], "failed": [names that raised], "skipped": False, "not_drawn": {}}``.
        The files are ``predictions_best.png``, ``confusion_matrix.png`` (``plot_confusion_counts`` of
        ``train.common.classification_viz`` on the pooled ``confusion``), ``best_vs_final_predictions.png`` (only with
        ``final_predictions``), ``per_class_scores.png``, ``miou_curve.png`` and ``segmentation_report.json``. Each is
        independent: one that raises is logged as a warning and listed in ``failed``, and the others still render.
        ``not_drawn`` is empty here: the caller that withholds ``final_predictions`` writes its reason there. The
        per-epoch grids are written by the callback and are not listed.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from dl_techniques.utils.logger import logger
from train.common import classification_viz
from train.common import segmentation_viz as viz

#: The file and the reason of the one figure a run whose best epoch is the last does not draw (D-029 of plan 49c8bf80).
BEST_VS_FINAL = "best_vs_final_predictions.png"
BEST_IS_LAST = "the best epoch is the last one: both columns would be the same weights"


def last_epoch_predictions(model: Any, weights: List[np.ndarray], images: np.ndarray) -> Optional[np.ndarray]:
    """Return the argmax class ids of ``model`` holding ``weights`` on ``images``, or ``None`` when the pass failed.

    Interface contract. ``model`` holds the BEST weights on entry and holds exactly the same values on return,
    whatever happened: ``weights`` (the last epoch's list, ``LastEpochWeights.weights``) are put in for one
    inference pass and the best ones are put back from a copy taken first. Failure mode: an ``Exception`` of the swap or
    the pass is logged as a warning and gives ``None`` (a figure must not fail the run); an error while putting the
    copy back is not caught.

    :param model: the trained model, on its best weights.
    :param weights: the weight list to predict with, in ``model.get_weights()`` order.
    :param images: ``(N, H, W, 3)`` model inputs.
    :return: ``(N, H, W)`` int class ids, or ``None``.
    """
    # DECISION plan-2026-12-02T123554-0cf2bb0d/D-020
    # The best weights are put back from a copy in a `finally`, bit for bit. Do NOT leave the last epoch's weights
    # in the model: `report_best_weights` and the model analysis that follow read the BEST weights, and
    # `finalize_last_epoch` is what puts the last ones in, after them. Do NOT load `best_model.keras` and keep the
    # model on the last weights instead (the legacy shape): that reloads a file to answer a question the two weight
    # lists in memory already answer, and a failed figure would then leave the wrong weights behind.
    held = model.get_weights()
    try:
        model.set_weights(weights)
        return np.asarray(model(images, training=False)).argmax(axis=-1)
    except Exception as exc:  # noqa: BLE001 - a figure must not fail the run
        logger.warning(f"Visualization {BEST_VS_FINAL} failed: {type(exc).__name__}: {exc}")
        return None
    finally:
        model.set_weights(held)


def write_segmentation_figures(
    vis_dir: Path,
    images: np.ndarray,
    truths: np.ndarray,
    predictions: np.ndarray,
    confusion: np.ndarray,
    history: Dict[str, Sequence[float]],
    best_epoch: int,
    class_names: List[str],
    ignore_index: Optional[int],
    monitor: str,
    final_predictions: Optional[np.ndarray] = None,
    final_epoch: Optional[int] = None,
) -> Dict[str, Any]:
    """Write the end-of-run files; see the module contract."""
    record: Dict[str, Any] = {"files": [], "failed": [], "skipped": False, "not_drawn": {}}
    palette = viz.extended_palette(len(class_names))

    def attempt(name: str, draw: Callable[[], Any]) -> None:
        try:
            draw()
            if (vis_dir / name).is_file():
                record["files"].append(name)
        except Exception as exc:  # noqa: BLE001 - a figure must not fail the run
            logger.warning(f"Visualization {name} failed: {type(exc).__name__}: {exc}")
            record["failed"].append(name)

    attempt("predictions_best.png", lambda: viz.plot_segmentation_grid(
        images, truths, predictions, class_names, vis_dir / "predictions_best.png",
        title=f"best weights (epoch {best_epoch}, by {monitor}), first {len(images)} test pairs",
        palette=palette, ignore_index=ignore_index))
    # DECISION plan-2026-12-02T123554-0cf2bb0d/D-020
    # The confusion figure is drawn from the COUNT matrix (`plot_confusion_counts`), not by `plot_confusion_matrix`, which
    # computes the counts from one label pair per sample: a segmentation test split has tens of millions of pixels. The
    # matrix is the pooled best-weights confusion the report and `per_class_scores.png` already read, so the three agree.
    attempt("confusion_matrix.png", lambda: classification_viz.plot_confusion_counts(
        confusion, class_names, vis_dir / "confusion_matrix.png",
        subtitle="test split, best weights, pixel counts (void left out)"))
    if final_predictions is not None:
        attempt(BEST_VS_FINAL, lambda: viz.plot_best_vs_final_predictions(
            images, truths, predictions, final_predictions, class_names, vis_dir / BEST_VS_FINAL,
            best_label=f"best (epoch {best_epoch})", final_label=f"final (epoch {final_epoch})",
            title=f"best vs final weights, first {len(images)} test pairs", palette=palette, ignore_index=ignore_index))
    attempt("per_class_scores.png", lambda: viz.plot_per_class_scores(
        confusion, class_names, vis_dir / "per_class_scores.png"))
    attempt("miou_curve.png", lambda: viz.plot_miou_curve(
        history, best_epoch, vis_dir / "miou_curve.png", monitor=monitor))
    attempt("segmentation_report.json", lambda: viz.write_segmentation_report(
        confusion, class_names, vis_dir / "segmentation_report.json"))
    return record
