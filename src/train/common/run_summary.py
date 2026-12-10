"""Post-fit helpers shared by the classification trainers (PowerMLP, ConvNeXt).

Both trainers read the same things off a finished ``fit``: which epoch was best,
whether the history is finite, when ``ReduceLROnPlateau`` acted, what the reloaded
``best_model.keras`` scores, which figures rendered, and what the analyzer really wrote
to disk. These used to be trainer-local copies (D-015); each is defined once here and the
differences between the trainers are parameters (``monitor``, ``evaluate``, the
misclassification-grid arguments), not forks.

Interface contracts:

- :func:`best_epoch` -- ``(history, monitor) -> int`` (1-based); ``ValueError`` on a
  non-finite monitored history.
- :func:`non_finite_metrics` -- ``(history, monitor) -> list[str]``; never raises.
- :func:`lr_reduction_epochs` -- ``(lrs) -> list[int]`` (1-based); never raises.
- :func:`load_best_metrics` -- ``(run_dir, evaluate) -> (metrics | None, error | None)``;
  never raises.
- :func:`fail_on_best_load_error` -- ``(run_dir, load_error) -> None``; raises
  ``RuntimeError`` when ``load_error`` is not ``None``. Called after the summary is written.
- :func:`write_classification_figures` -- ``-> {"files", "ece", "failed"}``; never raises
  for a figure or report failure.
- :func:`read_analysis_status` -- ``-> {"status", "loss", "accuracy", "error", "path"}``;
  never raises. :func:`skipped_analysis_status` is the same schema for a run that did not
  call the analyzer.
- :func:`read_data_free_analysis_status` -- ``-> {"status", "analyzers", "error", "path"}``
  for a weights / spectral analysis (which leaves ``model_metrics`` empty, so
  :func:`read_analysis_status` calls it 'missing'); never raises for a file problem.
- :func:`run_data_free_analysis` -- ``(model, sample, labels, history, model_name, run_dir,
  enabled) -> {"status", "analyzers", "error", "path", "seconds"}`` (or the skipped block):
  runs the weights + spectral analysis and reads it back; never raises.
- :func:`data_free_model_analysis` -- ``(model, test_data, history, experiment_name, run_dir, seed) ->
  AnalysisResults | None``: the same weights + spectral configuration as the ``run_analysis`` hook of a
  ``train.api`` task whose output is not class probabilities (denoising, pretrain); the caller reads the
  status back with :func:`read_data_free_analysis_status`.
"""

import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import keras
import numpy as np
import tensorflow as tf
from threadpoolctl import threadpool_limits

from dl_techniques.analyzer import AnalysisConfig
from dl_techniques.utils.logger import logger
from train.common.callbacks import best_checkpoint_path, resolve_monitor_mode
from train.common.classification_viz import (
    plot_calibration,
    plot_confident_errors,
    plot_confusion_matrix,
    plot_per_class_metrics,
)
from train.common.config_io import json_numpy_default
from train.common.evaluation import run_model_analysis


def best_epoch(
    history: Dict[str, List[float]], monitor: str, mode: Optional[str] = None, first_epoch: int = 0
) -> int:
    """1-based epoch that is best under ``monitor`` (direction from ``resolve_monitor_mode``).

    ``mode`` is the direction the checkpoint callbacks were given (``"min"`` or ``"max"``); ``None``
    reads it from the metric's name, as the legacy trainers do. A caller that lets the user override
    the direction passes the resolved one, so the epoch reported is the epoch saved.

    ``first_epoch`` is the 0-based epoch from which the checkpoint callbacks were allowed to save
    (``create_callbacks(selection_start_epoch=...)``); only the epochs from it on compete, and the
    result still counts from epoch 1 of the whole run. 0 (the default) is every epoch. A value past
    the last epoch raises ``ValueError``.

    Raises:
        ValueError: If any monitored value is NaN or infinite. ``np.argmin`` of a
            list holding a NaN returns the NaN's index, so a diverged run would
            otherwise report its NaN epoch as the best one.
    """
    values = np.asarray(history[monitor], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"cannot pick a best epoch: {monitor} has non-finite values {values.tolist()}")
    mode = resolve_monitor_mode(monitor, mode)
    if not 0 <= first_epoch < len(values):
        raise ValueError(f"first_epoch {first_epoch} leaves no epoch of {len(values)} to choose from")
    window = values[first_epoch:]
    return int(np.argmin(window) if mode == "min" else np.argmax(window)) + first_epoch + 1


def non_finite_metrics(history: Dict[str, List[float]], monitor: str) -> List[str]:
    """Names among ``loss`` and ``monitor`` that are empty or hold a NaN / infinity."""
    return [
        key for key in dict.fromkeys(("loss", monitor))
        if not history.get(key) or not np.all(np.isfinite(history[key]))
    ]


def lr_reduction_epochs(lrs: Sequence[float]) -> List[int]:
    """1-based epochs whose learning rate is lower than the previous epoch's.

    ``lrs`` is the ``lr`` history (``LearningRateLogger`` writes the rate used
    DURING each epoch), so an entry ``e`` means ``ReduceLROnPlateau`` acted
    after epoch ``e - 1`` and epoch ``e`` was the first one trained at the lower
    rate. Keras prints that message to stdout, not to the logger, so this is how
    the run's own log and summary learn about it.

    Args:
        lrs: Per-epoch learning rates, epoch 1 first.

    Returns:
        The reduction epochs in ascending order (empty for a constant rate).
    """
    return [i + 1 for i in range(1, len(lrs)) if lrs[i] < lrs[i - 1]]


def load_best_metrics(
        run_dir: Path, evaluate: Callable[[keras.Model], Dict[str, float]]
) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """Evaluate the reloaded ``best_model.keras`` with the trainer's own ``evaluate``.

    The reload keeps the saved compile config, because the ``Evaluate`` seams call
    ``model.evaluate``. A family whose compile config does not reload (forecasting,
    D-024 of plan 3a8319ef) must not use this function.

    Args:
        run_dir: The run directory holding ``best_model.keras``.
        evaluate: ``model -> {metric: float}``; the trainer binds its data and batch size.

    Returns:
        ``(metrics, None)`` on success, ``(None, error_text)`` if the checkpoint
        is missing or does not load. The caller records the error in its summary
        and then calls :func:`fail_on_best_load_error` (D-186).
    """
    path = best_checkpoint_path(str(run_dir))
    # DECISION plan-2026-12-10T072556-dd446df6/D-002: reload WITH the compile config. Do
    # NOT reintroduce compile=False here: the six tasks' Evaluate seams call model.evaluate,
    # which refuses an uncompiled model, and D-186 then fails every run. A task that needs
    # a compile-free reload makes that choice per task, as forecasting does.
    try:
        return evaluate(keras.models.load_model(path)), None
    except Exception as e:  # noqa: BLE001 - reported, not fatal
        logger.warning(f"Could not evaluate best checkpoint {path}: {e}")
        return None, f"{type(e).__name__}: {e}"


def fail_on_best_load_error(run_dir: Path, load_error: Optional[str]) -> None:
    """Fail a finished run whose best checkpoint did not load or evaluate.

    Call it after ``results_summary.json`` is written with ``load_error`` in it.

    Args:
        run_dir: The run directory (named in the message).
        load_error: The error text :func:`load_best_metrics` returned, ``None`` on success.

    Raises:
        RuntimeError: If ``load_error`` is not ``None``.
    """
    # DECISION plan-2026-10-14T062616-81938e81/D-186: a best checkpoint that does not load
    # or evaluate fails the run, AFTER the summary records the error. Do NOT drop this call
    # or make it a warning: the test metrics of the selected weights are missing, and an
    # exit code of 0 reads as a scored run.
    if load_error is not None:
        raise RuntimeError(
            f"{best_checkpoint_path(str(run_dir))} did not load or evaluate: {load_error} "
            f"(the summary is written: {Path(run_dir) / 'results_summary.json'})"
        )


def write_classification_figures(
        vis_dir: Path,
        x_test: np.ndarray,
        y_test: np.ndarray,
        probs: np.ndarray,
        class_names: List[str],
        image_shape: Optional[Tuple[int, ...]] = None,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Render the four end-of-run figures and the classification report.

    ``probs`` MUST be probabilities (softmax of the logits): calibration and confident
    errors read them as such. Each figure is independent: a failure logs a warning and
    the others still render.

    Args:
        vis_dir: Existing output directory.
        x_test: Test inputs, flat ``(N, H*W*C)`` (then ``image_shape`` is required) or
            images ``(N, H, W, C)``.
        y_test: Integer labels ``(N,)``.
        probs: Class probabilities ``(N, C)``.
        class_names: One name per class.
        image_shape, mean, std: Forwarded to ``plot_confident_errors`` (un-standardizing
            and reshaping the misclassification grid).

    Returns:
        ``{"files": [names of the post-fit figure and report files that exist on disk;
        the dashboard is written by the training callback and is not listed], "ece": float | None,
        "failed": [names]}``. A figure that raised is in ``failed``; one that legitimately
        wrote nothing (a perfect classifier has no misclassification grid) is in neither.
    """
    y_pred = np.argmax(probs, axis=-1)
    out: Dict[str, Any] = {"files": [], "ece": None, "failed": []}

    def _attempt(name: str, fn: Callable[[], Any]) -> Any:
        try:
            result = fn()
            if (vis_dir / name).is_file():
                out["files"].append(name)
            return result
        except Exception as e:  # noqa: BLE001 - a figure must not fail the run
            logger.warning(f"Visualization {name} failed: {e}")
            out["failed"].append(name)
            return None

    _attempt("confusion_matrix.png", lambda: plot_confusion_matrix(
        y_test, y_pred, class_names, vis_dir / "confusion_matrix.png"))
    report = _attempt("per_class_metrics.png", lambda: plot_per_class_metrics(
        y_test, y_pred, class_names, vis_dir / "per_class_metrics.png"))
    out["ece"] = _attempt("confidence_calibration.png", lambda: plot_calibration(
        y_test, probs, vis_dir / "confidence_calibration.png"))
    _attempt("misclassifications.png", lambda: plot_confident_errors(
        x_test, y_test, probs, vis_dir / "misclassifications.png",
        image_shape, mean, std, class_names=class_names))

    if report is not None:
        try:
            with open(vis_dir / "classification_report.json", "w") as f:
                json.dump(report, f, indent=2, default=json_numpy_default)
            out["files"].append("classification_report.json")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"classification_report.json failed: {e}")
            out["failed"].append("classification_report.json")
    return out


def read_analysis_status(run_dir: Path, model_name: str) -> Dict[str, Any]:
    """Read ``model_analysis/analysis_results.json`` back from disk.

    ``run_model_analysis`` swallows evaluation errors and logs "completed
    successfully" regardless, so the file is the only trustworthy source.

    Returns:
        ``{"status", "loss", "accuracy", "error", "path"}`` for ``model_name``;
        ``{"status": "missing", ...}`` if the file, the key or the JSON is unusable.
    """
    path = run_dir / "model_analysis" / "analysis_results.json"
    missing: Dict[str, Any] = {"status": "missing", "loss": None, "accuracy": None,
                               "error": None, "path": str(path)}
    try:
        with open(path) as f:
            metrics = json.load(f)["model_metrics"][model_name]
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read analyzer status from {path}: {e}")
        missing["error"] = f"{type(e).__name__}: {e}"
        return missing
    return {
        "status": metrics.get("status", "missing"),
        "loss": metrics.get("loss"),
        "accuracy": metrics.get("accuracy"),
        "error": metrics.get("error"),
        "path": str(path),
    }


# DECISION plan-2026-09-19T224205-49c8bf80/D-009: a DATA-FREE analysis (weights + spectral only,
# calibration / information flow / training dynamics off) leaves ``model_metrics`` EMPTY, so
# ``read_analysis_status`` reports it as 'missing' with ``KeyError: '<model>'`` although the
# analysis succeeded (MEASURED on a real ``run_model_analysis`` file; guard:
# ``test_data_free_status_reads_a_real_analyzer_file_that_read_analysis_status_calls_missing``).
# Do NOT "fix" this by loosening ``read_analysis_status`` (the ConvNeXt trainer relies on its
# strict ``model_metrics`` reading) and do NOT record 'ok' without reading the file.
DATA_FREE_ANALYZER_SECTIONS: Dict[str, str] = {
    "weights": "weight_stats",
    "spectral": "spectral_summary_per_model",
}


def read_data_free_analysis_status(
        run_dir: Path, model_name: str, expected: Sequence[str] = tuple(DATA_FREE_ANALYZER_SECTIONS),
) -> Dict[str, Any]:
    """Read a weights / spectral analysis back from ``model_analysis/analysis_results.json``.

    ``run_model_analysis`` swallows every exception and logs "completed successfully"
    regardless, so what is on disk is the only source of truth. A data-free analysis fills
    ``weight_stats[model_name]`` and ``spectral_summary_per_model[model_name]`` and leaves
    ``model_metrics`` empty, which is why :func:`read_analysis_status` cannot read it.
    Never raises for a file problem (a missing, empty or corrupt file is a returned status).

    Args:
        run_dir: The run directory holding ``model_analysis/``.
        model_name: The key the analysis was run under.
        expected: Analyzers that were requested, names from
            :data:`DATA_FREE_ANALYZER_SECTIONS` (``"weights"``, ``"spectral"``).

    Returns:
        ``{"status", "analyzers", "error", "path"}``. ``analyzers`` lists which of
        ``expected`` wrote a non-empty section for ``model_name`` (in ``expected`` order).
        ``status`` is ``"ok"`` when every expected analyzer wrote, ``"partial"`` when only
        some did, ``"missing"`` when the file is absent or nothing expected wrote,
        ``"unreadable"`` when the file is not a JSON object. ``error`` names the reason
        for every status but ``"ok"``.

    Raises:
        ValueError: If ``expected`` is empty or names an unknown analyzer (a caller bug).
    """
    path = run_dir / "model_analysis" / "analysis_results.json"
    out: Dict[str, Any] = {"status": "missing", "analyzers": [], "error": None, "path": str(path)}
    unknown = [name for name in expected if name not in DATA_FREE_ANALYZER_SECTIONS]
    if unknown or not expected:
        raise ValueError(f"expected must name analyzers from {sorted(DATA_FREE_ANALYZER_SECTIONS)}, got {list(expected)}")
    if not path.is_file():
        out["error"] = f"{path} does not exist"
        return out
    try:
        with open(path) as f:
            results = json.load(f)
        if not isinstance(results, dict):
            raise ValueError(f"top level is {type(results).__name__}, not an object")
    except Exception as e:  # noqa: BLE001 - reported, not fatal
        logger.warning(f"Could not read the analysis from {path}: {e}")
        out["status"] = "unreadable"
        out["error"] = f"{type(e).__name__}: {e}"
        return out

    for name in expected:
        section = results.get(DATA_FREE_ANALYZER_SECTIONS[name])
        if isinstance(section, dict) and section.get(model_name):
            out["analyzers"].append(name)
    absent = [name for name in expected if name not in out["analyzers"]]
    if not absent:
        out["status"] = "ok"
    else:
        out["status"] = "partial" if out["analyzers"] else "missing"
        out["error"] = f"no results for {absent} under model {model_name!r} in {path.name}"
    return out


def skipped_analysis_status() -> Dict[str, Any]:
    """The :func:`read_analysis_status` schema for a run that did not call the analyzer."""
    return {"status": "skipped", "loss": None, "accuracy": None, "error": None, "path": None}


#: The name :func:`failed_analyses` gives a ``run_model_analysis`` that returned ``None``.
MODEL_ANALYSIS_FAILED = "model_analysis"

#: The ``analyzer.status`` of a run whose model status read ``success`` but that has a
#: non-empty ``failed_analyses``: some of what was requested is there, some is not.
PARTIAL_ANALYSIS_STATUS = "partial"


# DECISION plan-2026-10-31T180033-2faf890a/D-020
# The analyzer isolates a failing analysis and carries on, in several places: the calibration
# analyzer logs the exception and skips the model (``calibration_analyzer.py``, F-046), the
# information-flow analyzer skips a model, ``ModelAnalyzer.analyze`` runs every analyzer and
# every figure in isolation (D-027), and ``run_model_analysis`` swallows anything that reaches
# it and returns ``None`` (``evaluation.py``). The analysis then writes a normal-looking file,
# and ``read_analysis_status`` reads only ``model_metrics[model]["status"]``, which is ``ok``
# whatever the other analyses did. This mapping is how a failure becomes visible in the summary.
# Do NOT derive it from ``read_analysis_status`` (it cannot see the other analyses) and do NOT
# remove the isolation: it is deliberate, the silence was the defect. Each place that swallows
# records the exception text in ``AnalysisResults.analysis_failures`` (D-027), so the reason
# is the real one, not the ``FileNotFoundError`` of a results file that was never written.
def failed_analyses(results: Any, model_name: str, run_dir: Optional[Path] = None) -> Dict[str, str]:
    """Name the analyses that were attempted for ``model_name`` and left no result, with the reason.

    Args:
        results: What ``run_model_analysis`` returned: an ``AnalysisResults`` (its
            ``analysis_failures`` is what the analyzer recorded), or ``None`` when the
            analysis raised out of the analyzer.
        model_name: The key the analysis was run under.
        run_dir: The run directory, read only when ``results`` is ``None``: the analyzer
            writes its record before it re-raises, so ``model_analysis/analysis_results.json``
            holds the reason.

    Returns:
        ``{name: reason}``, empty when nothing is missing. A name is an analysis (``weights``,
        ``calibration``, ``information_flow``, ``training_dynamics``, ``spectral``), a figure
        set (``visualizer:<analysis>``, ``visualizer:summary``) or ``analysis`` (a failure
        before any analyzer ran). The reason is ``ExcType: message`` for a swallowed
        exception and a sentence for an analysis that ran and produced nothing. For ``None``
        the key :data:`MODEL_ANALYSIS_FAILED` is present, beside the entries the analyzer
        wrote to its file before it re-raised (none when it never got that far).
    """
    if results is None:
        recorded = _recorded_failures(run_dir, model_name)
        reason = ("an exception left the analyzer after it recorded the reasons named here"
                  if recorded else "the analysis raised before it recorded a reason; see the log")
        return {**recorded, MODEL_ANALYSIS_FAILED: reason}
    return _failures_of(results.analysis_failures, model_name)


def _failures_of(table: Any, model_name: str) -> Dict[str, str]:
    """Flatten the analyzer's ``analysis -> model -> reason`` table to ``analysis -> reason``.

    A ``table`` that is not that shape (a file that was edited, or written by another
    version) yields what can be read and nothing else.
    """
    out: Dict[str, str] = {}
    if not isinstance(table, dict):
        return out
    for analysis, per_model in table.items():
        if not isinstance(per_model, dict):
            continue
        reason = per_model.get(model_name) or per_model.get("*")
        if isinstance(reason, str) and reason:
            out[analysis] = reason
    return out


def _recorded_failures(run_dir: Optional[Path], model_name: str) -> Dict[str, str]:
    """The ``analysis_failures`` of ``<run_dir>/model_analysis/analysis_results.json``, or ``{}``."""
    if run_dir is None:
        return {}
    path = Path(run_dir) / "model_analysis" / "analysis_results.json"
    try:
        with open(path) as f:
            payload = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning(f"Could not read the recorded analysis failures from {path}: {e}")
        return {}
    return _failures_of(payload.get("analysis_failures") if isinstance(payload, dict) else None, model_name)


def data_free_analysis_config() -> AnalysisConfig:
    """Weights and spectral analyses only.

    Calibration, information flow and training dynamics read per-image labels and class
    probabilities of a classifier; on a dense output (a denoised image, per-pixel logits) they
    would measure nothing meaningful (D-005). One place for the choice, used by the
    end-of-run analysis of both ConvUNeXt trainers and the bfunet per-epoch ``--analyzer``.
    """
    return AnalysisConfig(
        analyze_weights=True, analyze_spectral=True, analyze_calibration=False,
        analyze_information_flow=False, analyze_training_dynamics=False, verbose=False,
    )


#: BLAS threads of the end-of-run analysis call (``run_data_free_analysis(limits=...)``'s default).
# DECISION plan-2026-10-14T062616-81938e81/D-243: four, measured: AlexNet 381.7 s at one thread,
# 231.6 s at two, 177.8 s at four (3 repeats, sd <= 1.1 s); a 1.9M-parameter ConvUNext 5.8 / 5.6 /
# 5.7 s. Do NOT go back to one (D-046's value, measured only on the small model) and do NOT remove
# the limit (D-046: 12 threads oversubscribed the host).
DATA_FREE_ANALYSIS_BLAS_THREADS = 4


def remove_empty_summary_dashboard(run_dir: Path, results: Any) -> Optional[str]:
    """Delete the library's empty ``model_analysis/summary_dashboard.png`` of a data-free analysis; return its name.

    :param results: what ``run_model_analysis`` returned (an ``AnalysisResults``).
    :return: ``"summary_dashboard.png"`` when the file existed and was deleted, else ``None`` (no file, or one of the four
        sections its panels read has data, in which case it is kept).
    """
    # DECISION plan-2026-09-19T224205-49c8bf80/D-027: the library always writes
    # ``summary_dashboard.png`` and, with weights + spectral only, all four panels read "No ...
    # data available" (194,788 B in every run). Delete THAT file, ours, in this run's own
    # ``model_analysis/``, after an "ok" read-back, and say so in ``removed``, but (D-040) only
    # while none of the four sections its panels read has data. Do NOT turn the analyzer's own
    # dashboard off (library layout) and do NOT delete by pattern or by file name alone.
    empty_dashboard = run_dir / "model_analysis" / "summary_dashboard.png"
    if empty_dashboard.is_file() and not any(
            (results.model_metrics, results.calibration_metrics, results.confidence_metrics, results.weight_pca)):
        empty_dashboard.unlink()
        return empty_dashboard.name
    return None


def run_data_free_analysis(
        model: keras.Model, sample: np.ndarray, labels: np.ndarray,
        history: "keras.callbacks.History", model_name: str, run_dir: Path, enabled: bool = True,
        limits: int = DATA_FREE_ANALYSIS_BLAS_THREADS,
) -> Dict[str, Any]:
    """Run the end-of-run weights + spectral analysis and read back what reached the disk; never raises.

    ``run_model_analysis`` swallows its own exceptions and logs success regardless, so the
    status comes from :func:`read_data_free_analysis_status`, not from its return value.
    Anything raised on the way is recorded as status ``"error"``: the analysis cannot fail a
    finished run.

    Args:
        model: The fitted in-memory model (the LAST epoch's weights).
        sample: Input array handed to the analyzer as ``x`` (these analyses read weights, not data).
        labels: Its ``y`` (any array of the same length; unused by weights + spectral).
        history: The ``History`` of ``fit``.
        model_name: The key the analysis is stored and read back under.
        run_dir: The run directory; results land in ``<run_dir>/model_analysis/``.
        enabled: ``False`` returns :func:`skipped_analysis_status` without touching the disk.
        limits: BLAS threads for the analyzer call (``threadpoolctl.threadpool_limits``), scoped to
            that call and restored after it, also on an exception.

    Returns:
        :func:`skipped_analysis_status` when disabled, else ``{"status", "analyzers", "error",
        "path", "seconds"}`` with ``status`` ``ok`` / ``partial`` / ``missing`` /
        ``unreadable`` (see :func:`read_data_free_analysis_status`) or ``error``; after an ``ok``
        analysis the library's empty ``summary_dashboard.png`` is deleted and the block gains
        ``"removed": ["summary_dashboard.png"]`` (the key is absent when nothing was removed).
    """
    if not enabled:
        logger.info("Analyzer skipped (--no-model-analysis)")
        return skipped_analysis_status()
    started = time.perf_counter()
    try:
        # DECISION plan-2026-09-19T224205-49c8bf80/D-046: the spectral fits run 12 BLAS threads that
        # oversubscribe the host (14.7-21.0 s against 6.1-6.6 s at one thread, same model and load).
        # Do NOT drop the limit, and do NOT set it process-wide: it is scoped to this one call.
        with threadpool_limits(limits=limits):
            results = run_model_analysis(
                model, (sample, labels), history, model_name, str(run_dir), data_free_analysis_config())
        block = read_data_free_analysis_status(run_dir, model_name)
        if results is None and block["status"] != "ok":
            block["error"] = f"run_model_analysis failed (its exception is in run.log); {block['error']}"
        if block["status"] == "ok" and results is not None:
            removed = remove_empty_summary_dashboard(run_dir, results)
            if removed is not None:
                block["removed"] = [removed]
    except Exception as e:  # noqa: BLE001 - the analysis must not fail a finished run
        logger.warning(f"Analyzer raised: {type(e).__name__}: {e}")
        block = {"status": "error", "analyzers": [], "error": f"{type(e).__name__}: {e}", "path": None}
    block["seconds"] = time.perf_counter() - started
    logger.info(f"Analyzer status (read back from disk): {block['status']} in {block['seconds']:.1f}s")
    return block


def data_free_model_analysis(
        model: keras.Model, test_data: Tuple[Any, Any], history: Any, experiment_name: str,
        run_dir: Any, seed: Optional[int],
) -> Any:
    """Run the weights and spectral analyses only and return what ``run_model_analysis`` returns.

    The body of the ``run_analysis`` hook of the ``train.api`` tasks whose output is not class probabilities
    (``image_denoising``, ``pretrain``): :func:`data_free_analysis_config` with the run's ``seed`` as the
    analyzer's ``random_state`` (so the bootstrap ``pl_pvalue`` is reproducible between runs of one seed), inside
    the BLAS limit of :data:`DATA_FREE_ANALYSIS_BLAS_THREADS`, and the library's empty summary dashboard removed
    after a result. The caller reads the status back with :func:`read_data_free_analysis_status` (the stock
    reader calls a data-free analysis "missing").

    :param test_data: ``(x, y)`` handed to the analyzer; these analyses read the weights, not the data, so ``x``
        may be a list of the model's inputs.
    :param run_dir: the run directory (a ``str`` or a ``Path``); results land in ``<run_dir>/model_analysis/``.
    :return: the ``AnalysisResults``, or ``None`` when the analysis raised (``run_model_analysis`` swallows it).
    """
    config = dataclasses.replace(data_free_analysis_config(), random_state=seed)
    with threadpool_limits(limits=DATA_FREE_ANALYSIS_BLAS_THREADS):
        results = run_model_analysis(model, test_data, history, experiment_name, run_dir, config=config)
    if results is not None:
        remove_empty_summary_dashboard(Path(run_dir), results)
    return results


def initial_loss_ratio(metrics: Dict[str, float], reference_loss: float, hint: str) -> float:
    """Return ``metrics["loss"] / reference_loss``, refusing a non-finite loss.

    The epoch-0 check of the ``train.api`` tasks that compare the untrained model's loss with a reference of their own
    (``image_denoising``: the identity's; ``pretrain``: the constant predictor's); each logs its own line after it.

    :param metrics: the ``{name: float}`` dict of the untrained model's pass over the selection split (``loss`` read).
    :param reference_loss: the reference loss the ratio is taken against.
    :param hint: the remedy sentence appended to the refusal, naming the caller's own options.
    :raises RuntimeError: when the loss is NaN or infinite (raising, so no empty run directory reads as finished).
    """
    loss = metrics["loss"]
    if not np.isfinite(loss):
        raise RuntimeError(f"Initial validation loss is {loss}: the model diverges before training. {hint}")
    return loss / reference_loss


def report_data_free_run(
        model: keras.Model, analysis_sample: Any, history: Any, run_dir: Path, vis_dir: Path, experiment_name: str,
        *, run_analysis: Callable[..., Any], model_analysis: bool, eval_batch_size: int, last_weights: Any, data: Any,
        epochs_run: int, save_last: bool, load_sample: Optional[Any] = None, predict_batch_size: Optional[int] = None,
        evaluate: Optional[Callable[[Any, Any], Dict[str, float]]] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, float]], Any, Optional[Dict[str, Any]]]:
    """Report the best weights, then swap in the last epoch's and report those; the reporting both data-free tasks share.

    The body of ``evaluate_and_report`` of the ``train.api`` tasks whose output is not class probabilities
    (``image_denoising``, ``pretrain``) from the analysis of the BEST weights (still in ``model``) to the last epoch's
    weights scored, saved and reloaded. No figure is drawn (the caller draws its own) and the analyzer status is read
    back with :func:`read_data_free_analysis_status`; a ``failed_analyses`` mapping turns that reader's ``ok`` into
    ``partial`` (``report_best_weights`` promotes only the stock reader's ``success``).

    :param analysis_sample: what ``report_best_weights`` reads as ``data`` (``x_fig`` and ``y_fig``).
    :param run_analysis: the task's ``run_analysis`` bound to its config.
    :param last_weights: ``FitState.last_weights``; ``data`` the task's data object; ``epochs_run`` the epochs trained.
    :param save_last: ``checkpoint_args.save_last``.
    :param load_sample: the input of ``final_model.keras``'s load check, or ``None`` for the legacy sample
        (``finalize_last_epoch(sample=)``).
    :param predict_batch_size: the load check's ``predict`` batch (``finalize_last_epoch(predict_batch_size=)``); ``None`` keeps
        the cap every caller had.
    :param evaluate: the ``(model, dataset) -> {metric: float}`` seam that scores the last epoch's weights on ``data.test_ds``;
        ``None`` (every caller that existed before it) is ``classification_run.evaluate_dict``, ``model.evaluate``. A model whose
        loss must not see a batch outside training (the ``dino`` task: its loss moves a centre in ``call``) passes its own.
    :return: ``(analysis, test_metrics_final, load_check, load_detail)``; ``load_detail`` is ``None`` when empty.
    """
    from train.common import classification_run  # imported here: classification_run imports this module

    # DECISION plan-2026-11-26T224507-e3381378/D-052
    # `evaluate` is the ONE keyword a model whose loss must not see a batch outside training (the dino task: its loss moves a centre inside `call`) needs:
    # the last epoch's weights are scored by the caller's seam, never by `model.evaluate`. `None` is every earlier caller's call, unchanged. Do NOT copy
    # this function into the task, and do NOT default the keyword to anything but the old seam.
    _, analysis = classification_run.report_best_weights(
        model, analysis_sample, history, run_dir, vis_dir, experiment_name, model_analysis,
        run_analysis=run_analysis, name_failed_analyses=True, figures=False,
        analysis_off_hint="analysis_args.model_analysis=false", eval_batch_size=eval_batch_size,
        read_status=read_data_free_analysis_status,
    )
    # DECISION plan-2026-11-12T015747-46e5318f/D-026
    # `report_best_weights` marks only the stock reader's "success" partial; this reader's good status is "ok", so the
    # promotion is made here. Do NOT drop it as redundant with `report_best_weights`: a named failed analysis would then
    # read as a clean run (the denoising and pretrain tasks each carried this comment before D-024 moved the line here).
    if analysis.get("failed_analyses") and analysis["status"] == "ok":
        analysis["status"] = PARTIAL_ANALYSIS_STATUS
    load_detail: Dict[str, Any] = {}
    test_final, load_check = classification_run.finalize_last_epoch(
        model, last_weights, data, run_dir, history, epochs_run,
        evaluate=classification_run.evaluate_dict if evaluate is None else evaluate,
        save=save_last, atomic=True, eval_batch_size=eval_batch_size, exact_reload=True, load_detail=load_detail,
        sample=load_sample, predict_batch_size=predict_batch_size,
    )
    return analysis, test_final, load_check, load_detail or None


# The config attributes every ConvUNeXt-side ``results_summary.json`` records under their own names.
SUMMARY_CONFIG_KEYS = (
    "experiment_name", "variant", "learning_rate", "warmup_epochs", "weight_decay", "batch_size", "seed")


def summary_head(config: Any, run_dir: Path, *, params: int, steps_per_epoch: int,
                 devices: Dict[str, Any]) -> Dict[str, Any]:
    """The summary keys the bfunet trainers and the segmenter share: ``SUMMARY_CONFIG_KEYS`` read off ``config``
    (a missing attribute raises ``AttributeError``), ``epochs`` as ``epochs_requested``, the three ``devices`` keys of
    :func:`describe_devices`, the sizes and ``image_range`` [0, 1] (the CLEAN images, not the noisy input)."""
    # DECISION plan-2026-09-19T224205-49c8bf80/D-051: NOT ``data_range``: that is config.json's string stamp, and a [0, 1]
    # claim about the noisy input is false under --no-clip. Do NOT rename it back or derive it from ``clip_noise``.
    return {
        "run_dir": str(run_dir), "params": int(params), "steps_per_epoch": int(steps_per_epoch),
        "epochs_requested": config.epochs, "image_range": [0.0, 1.0],
        **{key: getattr(config, key) for key in SUMMARY_CONFIG_KEYS},
        **{key: devices[key] for key in ("gpu_name", "tf_visible_devices", "cuda_visible_devices")},
    }


def describe_devices() -> Dict[str, Any]:
    """Which GPU(s) TensorFlow sees in this process, for the run log and the summary.

    The first call enumerates devices, after which a changed ``CUDA_VISIBLE_DEVICES``
    no longer selects a different one; ``gpu_name`` is what TF actually sees, while
    ``cuda_visible_devices`` is only the environment value at call time.

    Returns:
        ``{"cuda_visible_devices", "tf_visible_devices", "gpu_names", "gpu_name"}``;
        ``gpu_name`` is the first visible GPU's name or ``None`` on a CPU-only process.
    """
    gpus = tf.config.list_physical_devices("GPU")
    names = [
        str(tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name))
        for gpu in gpus
    ]
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "tf_visible_devices": [gpu.name for gpu in gpus],
        "gpu_names": names,
        "gpu_name": names[0] if names else None,
    }
