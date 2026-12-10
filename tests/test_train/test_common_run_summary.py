"""Unit tests for ``train.common.run_summary``.

These helpers were trainer-local copies in PowerMLP and ConvNeXt (D-015) and are now
defined once. Each guard below was proven RED by injecting the defect it names
(``findings/red-proofs-iter2.md``, step 11):

- a NaN epoch must not be reported as the best one (``np.argmin`` returns its index)
- an empty or non-finite history is not a healthy run
- ``lr`` is the rate used DURING an epoch, so a drop at 0-based index i is epoch i + 1
- one figure failing must not stop the others, and a failed report writes no report file
- the analyzer status is read back from disk, because ``run_model_analysis`` logs
  "completed successfully" whatever happened
"""

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")

import keras  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pytest  # noqa: E402
import tensorflow as tf  # noqa: E402
from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

from train.common import classification_run, run_summary  # noqa: E402
from train.common.callbacks import best_checkpoint_path  # noqa: E402

FIGURES = {"confusion_matrix.png", "per_class_metrics.png", "confidence_calibration.png",
           "misclassifications.png", "classification_report.json"}


# ---------------------------------------------------------------------
# best_epoch / non_finite_metrics / lr_reduction_epochs
# ---------------------------------------------------------------------


def test_best_epoch_picks_the_lowest_value_one_based() -> None:
    assert run_summary.best_epoch({"val_loss": [0.9, 0.5, 0.7]}, "val_loss") == 2
    assert run_summary.best_epoch({"val_loss": [0.4]}, "val_loss") == 1
    assert run_summary.best_epoch({"val_loss": [0.5, 0.3, 0.3]}, "val_loss") == 2, "a tie is the first epoch"


def test_best_epoch_follows_the_monitor_argument_and_its_direction() -> None:
    """The monitor is a parameter, not a module constant: a rising metric picks its maximum."""
    history = {"val_loss": [0.9, 0.5, 0.7], "val_accuracy": [0.6, 0.7, 0.9]}
    assert run_summary.best_epoch(history, "val_loss") == 2
    assert run_summary.best_epoch(history, "val_accuracy") == 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_best_epoch_refuses_a_non_finite_history(bad) -> None:
    """``np.argmin([nan, 1.0, 0.5]) == 0``: the NaN epoch would be reported as the best."""
    assert int(np.argmin([float("nan"), 1.0, 0.5])) == 0
    with pytest.raises(ValueError, match="non-finite"):
        run_summary.best_epoch({"val_loss": [bad, 1.0, 0.5]}, "val_loss")
    with pytest.raises(ValueError, match="non-finite"):
        run_summary.best_epoch({"val_loss": [1.0, 0.5, bad]}, "val_loss")


def test_non_finite_metrics_names_the_offending_keys() -> None:
    finite = {"loss": [1.0, 0.5], "val_loss": [1.1, 0.6]}
    assert run_summary.non_finite_metrics(finite, "val_loss") == []
    assert run_summary.non_finite_metrics(
        {"loss": [float("nan")], "val_loss": [1.0]}, "val_loss") == ["loss"]
    assert run_summary.non_finite_metrics(
        {"loss": [1.0], "val_loss": [float("inf")]}, "val_loss") == ["val_loss"]
    assert run_summary.non_finite_metrics({}, "val_loss") == ["loss", "val_loss"], (
        "no epoch at all is not a finite run")
    assert run_summary.non_finite_metrics({"loss": [1.0]}, "val_loss") == ["val_loss"], "absent monitor"


def test_non_finite_metrics_checks_the_named_monitor_and_lists_loss_once() -> None:
    history = {"loss": [1.0], "val_accuracy": [float("nan")], "val_loss": [float("nan")]}
    assert run_summary.non_finite_metrics(history, "val_accuracy") == ["val_accuracy"]
    assert run_summary.non_finite_metrics({"loss": [float("nan")]}, "loss") == ["loss"]


def test_lr_reduction_epochs_are_the_epochs_trained_at_a_lower_rate() -> None:
    """1-based; ``lr`` is the rate USED in each epoch, so a drop at index i (0-based)
    is reported as epoch i + 1."""
    reduce = run_summary.lr_reduction_epochs
    assert reduce([3e-4, 3e-4, 1.5e-4, 1.5e-4, 7.5e-5]) == [3, 5]
    assert reduce([3e-4] * 6) == []
    assert reduce([]) == [] and reduce([3e-4]) == []
    assert reduce([1e-3, 5e-4]) == [2]
    assert reduce([1e-3, 2e-3, 1e-3]) == [3], "a rise is not a reduction"


# ---------------------------------------------------------------------
# write_classification_figures
# ---------------------------------------------------------------------


def _predictions(n: int, c: int, accuracy: float = 0.7):
    rng = np.random.default_rng(0)
    y = rng.integers(0, c, n)
    pred = np.where(rng.random(n) < accuracy, y, (y + 1) % c)
    probs = np.full((n, c), 0.02)
    probs[np.arange(n), pred] = 1.0 - 0.02 * (c - 1)
    return rng, y, probs


def _boom(*args, **kwargs):
    raise RuntimeError("figure exploded")


def test_a_failing_figure_is_recorded_and_the_others_still_render(monkeypatch, tmp_path) -> None:
    rng, y, probs = _predictions(80, 10)
    x = rng.normal(size=(80, 784)).astype("float32")
    monkeypatch.setattr(run_summary, "plot_confusion_matrix", _boom)

    out = run_summary.write_classification_figures(
        tmp_path, x, y, probs, [str(i) for i in range(10)],
        (28, 28, 1), np.array([0.1307], "float32"), np.array([0.3081], "float32"))

    assert out["failed"] == ["confusion_matrix.png"]
    assert set(out["files"]) == FIGURES - {"confusion_matrix.png"}
    assert not (tmp_path / "confusion_matrix.png").exists()
    for name in FIGURES - {"confusion_matrix.png"}:
        assert (tmp_path / name).stat().st_size > 0, name
    assert isinstance(out["ece"], float)


@pytest.mark.parametrize("name,patched", [
    ("per_class_metrics.png", "plot_per_class_metrics"),
    ("confidence_calibration.png", "plot_calibration"),
    ("misclassifications.png", "plot_confident_errors"),
])
def test_each_figure_is_isolated_from_every_other(monkeypatch, tmp_path, name, patched) -> None:
    rng, y, probs = _predictions(80, 10)
    x = rng.normal(size=(80, 784)).astype("float32")
    monkeypatch.setattr(run_summary, patched, _boom)

    out = run_summary.write_classification_figures(
        tmp_path, x, y, probs, [str(i) for i in range(10)], (28, 28, 1))

    assert name in out["failed"]
    written = FIGURES - {name}
    if name == "per_class_metrics.png":
        # The report comes from the per-class figure: no figure, no report file.
        written -= {"classification_report.json"}
        assert not (tmp_path / "classification_report.json").exists()
    assert out["failed"] == [name]
    assert set(out["files"]) == written
    if name == "confidence_calibration.png":
        assert out["ece"] is None


def test_the_misclassification_grid_takes_images_without_a_flat_shape(tmp_path) -> None:
    """ConvNeXt hands NHWC images plus mean and std; PowerMLP hands flat rows plus a shape."""
    rng, y, probs = _predictions(60, 10)
    images = rng.normal(size=(60, 8, 8, 3)).astype("float32")
    nhwc_dir = tmp_path / "nhwc"
    nhwc_dir.mkdir()
    out = run_summary.write_classification_figures(
        nhwc_dir, images, y, probs, [str(i) for i in range(10)],
        mean=np.zeros(3, "float32"), std=np.ones(3, "float32"))
    assert out["failed"] == [] and set(out["files"]) == FIGURES
    assert (nhwc_dir / "misclassifications.png").stat().st_size > 0

    flat = images.reshape(60, -1)
    out = run_summary.write_classification_figures(
        tmp_path, flat, y, probs, [str(i) for i in range(10)], (8, 8, 3),
        np.zeros(3, "float32"), np.ones(3, "float32"))
    assert out["failed"] == [] and set(out["files"]) == FIGURES


def test_a_perfect_classifier_has_no_misclassification_grid_and_that_is_not_a_failure(tmp_path) -> None:
    rng, y, _ = _predictions(40, 4)
    perfect = np.eye(4)[y]
    x = rng.normal(size=(40, 4, 4, 1)).astype("float32")
    out = run_summary.write_classification_figures(tmp_path, x, y, perfect, list("abcd"))
    assert out["failed"] == []
    assert not (tmp_path / "misclassifications.png").exists()
    # N5: the summary must not claim a file that was never written.
    assert "misclassifications.png" not in out["files"], out["files"]
    assert set(out["files"]) == FIGURES - {"misclassifications.png"}
    assert all((tmp_path / name).is_file() for name in out["files"])


# ---------------------------------------------------------------------
# read_analysis_status / skipped_analysis_status
# ---------------------------------------------------------------------


def _write_analysis(run_dir: Path, payload) -> None:
    (run_dir / "model_analysis").mkdir()
    (run_dir / "model_analysis" / "analysis_results.json").write_text(
        payload if isinstance(payload, str) else json.dumps(payload))


def test_analyzer_status_success_is_read_back_from_the_file(tmp_path) -> None:
    _write_analysis(tmp_path, {"model_metrics": {"m": {"status": "success", "loss": 0.5, "accuracy": 0.9}}})
    out = run_summary.read_analysis_status(tmp_path, "m")
    assert out == {"status": "success", "loss": 0.5, "accuracy": 0.9, "error": None,
                   "path": str(tmp_path / "model_analysis" / "analysis_results.json")}


def test_analyzer_status_failed_carries_the_error_text(tmp_path) -> None:
    _write_analysis(tmp_path, {"model_metrics": {"m": {"status": "failed", "error": "OOM"}}})
    out = run_summary.read_analysis_status(tmp_path, "m")
    assert out["status"] == "failed" and out["error"] == "OOM"
    assert out["loss"] is None and out["accuracy"] is None


def test_analyzer_status_a_recorded_skipped_passes_through(tmp_path) -> None:
    _write_analysis(tmp_path, {"model_metrics": {"m": {"status": "skipped"}}})
    assert run_summary.read_analysis_status(tmp_path, "m")["status"] == "skipped"


def test_analyzer_status_without_a_status_key_is_missing_not_success(tmp_path) -> None:
    _write_analysis(tmp_path, {"model_metrics": {"m": {"loss": 0.1}}})
    assert run_summary.read_analysis_status(tmp_path, "m")["status"] == "missing"


@pytest.mark.parametrize("payload", [
    None,                                              # no file at all
    "{not json",                                       # unparseable
    {"model_metrics": {}},                             # model absent
    {"other": 1},                                      # section absent
])
def test_analyzer_status_missing_when_the_file_key_or_json_is_unusable(tmp_path, payload) -> None:
    if payload is not None:
        _write_analysis(tmp_path, payload)
    out = run_summary.read_analysis_status(tmp_path, "m")
    assert out["status"] == "missing"
    assert out["error"], "the reason must be recorded"
    assert out["loss"] is None and out["accuracy"] is None


def test_the_skipped_status_has_the_read_back_schema(tmp_path) -> None:
    skipped = run_summary.skipped_analysis_status()
    assert skipped == {"status": "skipped", "loss": None, "accuracy": None, "error": None, "path": None}
    assert set(skipped) == set(run_summary.read_analysis_status(tmp_path, "m"))


# ---------------------------------------------------------------------
# read_data_free_analysis_status (D-009)
# ---------------------------------------------------------------------

def _data_free_payload(model: str = "m", weights: bool = True, spectral: bool = True) -> dict:
    """The sections a weights + spectral ``ModelAnalyzer`` run really fills (MEASURED on a real
    ``analysis_results.json``): ``model_metrics`` stays empty."""
    return {
        "model_metrics": {},
        "weight_stats": {model: {"conv_w0": {"mean": 0.0}}} if weights else {},
        "spectral_summary_per_model": {model: {"alpha": 3.1}} if spectral else {},
        "calibration_metrics": {},
    }


def test_data_free_status_ok_names_the_analyzers_that_wrote(tmp_path) -> None:
    _write_analysis(tmp_path, _data_free_payload())
    out = run_summary.read_data_free_analysis_status(tmp_path, "m")
    assert out == {"status": "ok", "analyzers": ["weights", "spectral"], "error": None,
                   "path": str(tmp_path / "model_analysis" / "analysis_results.json")}


def test_data_free_status_is_partial_when_only_some_expected_analyzers_wrote(tmp_path) -> None:
    _write_analysis(tmp_path, _data_free_payload(spectral=False))
    out = run_summary.read_data_free_analysis_status(tmp_path, "m")
    assert out["status"] == "partial" and out["analyzers"] == ["weights"]
    assert "spectral" in out["error"]
    assert run_summary.read_data_free_analysis_status(tmp_path, "m", expected=("weights",))["status"] == "ok"


@pytest.mark.parametrize("payload", [
    _data_free_payload(weights=False, spectral=False),          # file exists, nothing written
    _data_free_payload(model="other"),                          # written under another model name
    {"model_metrics": {"m": {"status": "success"}}},            # a data-dependent-only file
])
def test_data_free_status_is_missing_when_nothing_expected_wrote(tmp_path, payload) -> None:
    _write_analysis(tmp_path, payload)
    out = run_summary.read_data_free_analysis_status(tmp_path, "m")
    assert out["status"] == "missing" and out["analyzers"] == [] and out["error"]


def test_data_free_status_is_missing_without_a_file_and_unreadable_for_a_corrupt_one(tmp_path) -> None:
    out = run_summary.read_data_free_analysis_status(tmp_path, "m")
    assert out["status"] == "missing" and "does not exist" in out["error"]
    for name, text in (("garbled", "{not json"), ("array", "[1, 2]"), ("empty", "")):
        directory = tmp_path / name
        directory.mkdir()
        _write_analysis(directory, text)
        got = run_summary.read_data_free_analysis_status(directory, "m")
        assert got["status"] == "unreadable" and got["error"] and got["analyzers"] == [], name


@pytest.mark.parametrize("expected", [(), ("calibration",), ("weights", "nope")])
def test_data_free_status_refuses_an_unknown_or_empty_expectation(tmp_path, expected) -> None:
    with pytest.raises(ValueError, match="expected must name"):
        run_summary.read_data_free_analysis_status(tmp_path, "m", expected=expected)


def test_data_free_status_reads_a_real_analyzer_file_that_read_analysis_status_calls_missing(tmp_path) -> None:
    """A REAL ``run_model_analysis`` (weights + spectral, everything data-dependent off) on a
    small conv net: the file it writes is 'ok' for the data-free reader, while the
    classification reader reports 'missing' with a KeyError although the analysis succeeded.
    That disagreement is the reason the data-free reader exists (D-009)."""
    from dl_techniques.analyzer import AnalysisConfig
    from train.common.evaluation import run_model_analysis

    model = keras.Sequential([
        keras.layers.Input((16, 16, 3)),
        keras.layers.Conv2D(16, 3, name="c1"),
        keras.layers.Conv2D(16, 3, name="c2"),
        keras.layers.Conv2D(3, 1, name="head"),
    ])
    history = keras.callbacks.History()
    history.history = {"loss": [1.0, 0.5]}
    config = AnalysisConfig(
        analyze_weights=True, analyze_spectral=True, analyze_calibration=False,
        analyze_information_flow=False, analyze_training_dynamics=False, verbose=False,
    )
    x = np.random.default_rng(0).random((4, 16, 16, 3), dtype=np.float32)
    y = np.zeros((4, 16, 16), dtype=np.uint8)
    assert run_model_analysis(model, (x, y), history, "real", str(tmp_path), config) is not None

    real = run_summary.read_data_free_analysis_status(tmp_path, "real")
    assert real["status"] == "ok" and real["analyzers"] == ["weights", "spectral"], real
    assert run_summary.read_analysis_status(tmp_path, "real")["status"] == "missing"
    assert run_summary.read_data_free_analysis_status(tmp_path, "not_the_model_name")["status"] == "missing"


# ---------------------------------------------------------------------
# run_data_free_analysis (the one end-of-run analysis of both ConvUNeXt trainers)
# ---------------------------------------------------------------------

PANEL_SECTIONS = ("model_metrics", "calibration_metrics", "confidence_metrics", "weight_pca")


def _analysis_results(**filled) -> SimpleNamespace:
    """A stand-in for the ``AnalysisResults`` a weights + spectral analysis returns: the four sections
    the summary dashboard's panels read are empty (MEASURED on a real run), except the ones given."""
    return SimpleNamespace(**{**dict.fromkeys(PANEL_SECTIONS[:3], {}), "weight_pca": None, **filled})


_EMPTY_RESULT = object()


def _analysis_spy(monkeypatch, run_dir, payload=None, returns=_EMPTY_RESULT, raises=None):
    """Replace ``run_summary.run_model_analysis``; it records its arguments and, when ``payload``
    is given, writes the file a real analysis would; ``returns`` defaults to an empty-sections result
    (``None`` is the analyzer's own "it failed" return)."""
    calls = []
    returns = _analysis_results() if returns is _EMPTY_RESULT else returns

    def spy(*args, **kwargs):
        calls.append(args)
        if raises is not None:
            raise raises
        if payload is not None:
            _write_analysis(run_dir, payload)
        return returns

    monkeypatch.setattr(run_summary, "run_model_analysis", spy)
    return calls


def _analyse(tmp_path, **kwargs):
    x, y, history = np.zeros((2, 4, 4, 3), dtype="float32"), np.zeros((2, 4, 4)), keras.callbacks.History()
    return run_summary.run_data_free_analysis(object(), x, y, history, "m", tmp_path, **kwargs)


def test_a_disabled_analysis_is_skipped_without_touching_the_analyzer_or_the_disk(tmp_path, monkeypatch) -> None:
    calls = _analysis_spy(monkeypatch, tmp_path, payload=_data_free_payload())
    assert _analyse(tmp_path, enabled=False) == run_summary.skipped_analysis_status()
    assert calls == [] and list(tmp_path.iterdir()) == []


def test_the_analysis_is_weights_and_spectral_only_and_gets_the_arguments_as_given(tmp_path, monkeypatch) -> None:
    calls = _analysis_spy(monkeypatch, tmp_path, payload=_data_free_payload())
    block = _analyse(tmp_path)
    ((model, data, history, name, directory, config),) = calls
    assert (name, directory, len(data)) == ("m", str(tmp_path), 2) and data[0].shape == (2, 4, 4, 3)
    assert (config.analyze_weights, config.analyze_spectral) == (True, True)
    assert (config.analyze_calibration, config.analyze_information_flow, config.analyze_training_dynamics) == (
        False, False, False)
    assert block["status"] == "ok" and block["analyzers"] == ["weights", "spectral"] and block["seconds"] >= 0.0
    assert set(block) == {"status", "analyzers", "error", "path", "seconds"}


def test_the_status_is_what_reached_the_disk_not_what_the_analyzer_returned(tmp_path, monkeypatch) -> None:
    _analysis_spy(monkeypatch, tmp_path, payload=None, returns="looks fine")
    assert _analyse(tmp_path)["status"] == "missing", "a truthy return with nothing on disk is not ok"
    _analysis_spy(monkeypatch, tmp_path, payload=None, returns=None)
    block = _analyse(tmp_path)
    assert block["status"] == "missing" and "its exception is in run.log" in block["error"]


def test_an_analysis_that_raises_is_recorded_as_error_and_never_propagates(tmp_path, monkeypatch) -> None:
    _analysis_spy(monkeypatch, tmp_path, raises=ValueError("scripted"))
    block = _analyse(tmp_path)
    assert block["status"] == "error" and "ValueError: scripted" in block["error"]
    assert block["analyzers"] == [] and block["seconds"] >= 0.0


def _pool_threads() -> list:
    """The thread count of every BLAS / OpenMP pool loaded in this process, in a stable order."""
    return sorted((pool["filepath"], pool["num_threads"]) for pool in threadpool_info())


def test_the_default_blas_limit_is_the_measured_four() -> None:
    """D-243: AlexNet's end-of-run analysis took 381.7 s at one BLAS thread, 231.6 s at two and
    177.8 s at four (3 repeats each, sd <= 1.1 s); a 1.9M-parameter ConvUNext 5.8 / 5.6 / 5.7 s."""
    assert run_summary.DATA_FREE_ANALYSIS_BLAS_THREADS == 4


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
@pytest.mark.parametrize("limits, expected", [(None, 4), (1, 1), (3, 3)], ids=["default", "one", "three"])
def test_the_analysis_runs_on_its_blas_limit_and_gives_the_pool_back(
        tmp_path, monkeypatch, fails, limits, expected) -> None:
    """D-046, D-243: the analyzer call runs inside ``threadpool_limits(limits)``, by default
    ``DATA_FREE_ANALYSIS_BLAS_THREADS`` (the default pool of 12 threads oversubscribed the host,
    D-046; four beat one by 204 s on AlexNet, D-243). The limit must not leak (training and the
    per-epoch analyzer keep their pools), also when the analysis raises. The pools are set to two
    threads first so the guard can fail on a host that would default to the expected count."""
    seen = []
    _analysis_spy(monkeypatch, tmp_path, payload=_data_free_payload(), raises=ValueError("scripted") if fails else None)
    inner = run_summary.run_model_analysis

    def recording_analysis(*args, **kwargs):
        seen.append(_pool_threads())
        return inner(*args, **kwargs)

    monkeypatch.setattr(run_summary, "run_model_analysis", recording_analysis)
    kwargs = {} if limits is None else {"limits": limits}
    with threadpool_limits(limits=2):
        before = _pool_threads()
        assert before and {count for _, count in before} == {2}, "the test needs pools it can tell apart"
        block = _analyse(tmp_path, **kwargs)
        assert _pool_threads() == before, "the limit leaked out of the analyzer call"
    assert block["status"] == ("error" if fails else "ok")
    assert len(seen) == 1 and {count for _, count in seen[0]} == {expected}, f"not {expected} BLAS threads: {seen}"


def _with_library_files(run_dir, payload, results=None):
    """A spy payload that also writes the library's files: the dashboard, a real figure and
    a same-named file OUTSIDE ``model_analysis/``; returns ``results`` (default: empty sections)."""
    results = _analysis_results() if results is None else results
    (run_dir / "summary_dashboard.png").write_bytes(b"outside")

    def write(*_args, **_kwargs):
        _write_analysis(run_dir, payload)
        for name in ("summary_dashboard.png", "spectral_summary.png"):
            (run_dir / "model_analysis" / name).write_bytes(b"png")
        return results

    return write


def test_the_empty_summary_dashboard_of_an_ok_analysis_is_deleted_and_recorded(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_summary, "run_model_analysis", _with_library_files(tmp_path, _data_free_payload()))
    block = _analyse(tmp_path)
    assert block["status"] == "ok" and block["removed"] == ["summary_dashboard.png"]
    assert not (tmp_path / "model_analysis" / "summary_dashboard.png").exists()
    assert {p.name for p in (tmp_path / "model_analysis").iterdir()} == {
        "analysis_results.json", "spectral_summary.png"}, "only that one file goes"
    assert (tmp_path / "summary_dashboard.png").read_bytes() == b"outside", "never outside model_analysis/"


@pytest.mark.parametrize("section", PANEL_SECTIONS)
def test_a_dashboard_that_a_panel_has_data_for_is_kept(tmp_path, monkeypatch, section) -> None:
    """D-040: the deletion is for the EMPTY figure. Whichever of the four sections the panels read
    holds data, the file is real output (the ConvNeXt reference's own dashboard is such a file)."""
    filled = _analysis_results(**{section: {"m": {"x": 1.0}}})
    monkeypatch.setattr(run_summary, "run_model_analysis",
                        _with_library_files(tmp_path, _data_free_payload(), results=filled))
    block = _analyse(tmp_path)
    assert block["status"] == "ok" and "removed" not in block
    assert (tmp_path / "model_analysis" / "summary_dashboard.png").read_bytes() == b"png"


def test_an_ok_analysis_that_returned_nothing_keeps_the_dashboard(tmp_path, monkeypatch) -> None:
    """The analyzer returned ``None`` (it raised after writing its file): nothing says the figure is empty."""
    write = _with_library_files(tmp_path, _data_free_payload())
    monkeypatch.setattr(run_summary, "run_model_analysis", lambda *a, **k: (write(), None)[1])
    block = _analyse(tmp_path)
    assert block["status"] == "ok" and "removed" not in block
    assert (tmp_path / "model_analysis" / "summary_dashboard.png").exists()


# The empty dashboard the real analyzer writes for weights + spectral only (four "No ... data available"
# panels) is 194,788 B with 1.2 percent of its pixels darker than 250; a dashboard that carries a plotted
# panel is far denser (0.22 on the ConvNeXt reference's real one, 0.41 for the synthetic figure below).
EMPTY_DASHBOARD_MAX_INK = 0.05


def _ink_fraction(png: bytes) -> float:
    """The fraction of a PNG's pixels that are not near-white."""
    return float((np.asarray(Image.open(io.BytesIO(png)).convert("L")) < 250).mean())


def test_the_ink_measure_tells_a_filled_figure_from_the_empty_dashboard() -> None:
    """A figure with a plotted panel must read above the empty-dashboard bound, an all-text one below it."""
    filled, text_only = plt.figure(figsize=(6, 4)), plt.figure(figsize=(6, 4))
    filled.add_subplot().imshow(np.random.default_rng(0).random((20, 20)))
    text_only.text(0.5, 0.5, "No data available", ha="center")
    ink = []
    for fig in (filled, text_only):
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        plt.close(fig)
        ink.append(_ink_fraction(buffer.getvalue()))
    assert ink[0] > 4 * EMPTY_DASHBOARD_MAX_INK and ink[1] < EMPTY_DASHBOARD_MAX_INK, ink


def test_the_dashboard_a_real_weights_and_spectral_analysis_writes_is_the_empty_one_the_gate_deletes(
        tmp_path, monkeypatch) -> None:
    """The gate reads the in-memory ``AnalysisResults``; this checks it against the real analyzer, whose
    ``summary_dashboard.png`` is written and then removed by the trainers' shared function. It is an
    ORACLE for the library's behaviour, not a guard of the gate (the four section cases above are the
    gate's guards): the file is read at the moment it is unlinked and must be the empty figure, so a
    library change that fills the figure from weights or spectral data turns this test red (and the
    deletion it would then be doing is a deletion of real content)."""
    unlinked = []
    unlink = Path.unlink

    def record(self, *args, **kwargs):
        if self.name == "summary_dashboard.png":
            unlinked.append(self.read_bytes())
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", record)
    model = keras.Sequential([
        keras.layers.Input((16, 16, 3)),
        keras.layers.Conv2D(16, 3, name="c1"),
        keras.layers.Conv2D(16, 3, name="c2"),
        keras.layers.Conv2D(3, 1, name="head"),
    ])
    history = keras.callbacks.History()
    history.history = {"loss": [1.0, 0.5]}
    x = np.random.default_rng(0).random((4, 16, 16, 3), dtype=np.float32)
    block = run_summary.run_data_free_analysis(model, x, np.zeros((4, 16, 16), dtype=np.uint8), history, "real", tmp_path)
    assert block["status"] == "ok" and block["removed"] == ["summary_dashboard.png"], block
    assert not (tmp_path / "model_analysis" / "summary_dashboard.png").exists()
    assert (tmp_path / "model_analysis" / "spectral_summary.png").is_file()
    assert len(unlinked) == 1 and _ink_fraction(unlinked[0]) < EMPTY_DASHBOARD_MAX_INK, "the deleted figure had content"


def test_an_analysis_that_did_not_read_back_ok_keeps_every_file_and_has_no_removed_key(
        tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_summary, "run_model_analysis",
                        _with_library_files(tmp_path, _data_free_payload(spectral=False)))
    block = _analyse(tmp_path)
    assert block["status"] == "partial" and "removed" not in block
    assert (tmp_path / "model_analysis" / "summary_dashboard.png").exists()


# ---------------------------------------------------------------------
# load_best_metrics
# ---------------------------------------------------------------------


def test_load_best_metrics_evaluates_the_reloaded_checkpoint(tmp_path) -> None:
    model = keras.Sequential([keras.layers.Input((3,)), keras.layers.Dense(2)])
    model.save(best_checkpoint_path(str(tmp_path)))
    seen = {}

    def evaluate(reloaded):
        seen["model"] = reloaded
        return {"loss": 0.25}

    metrics, error = run_summary.load_best_metrics(tmp_path, evaluate)
    assert metrics == {"loss": 0.25} and error is None
    assert isinstance(seen["model"], keras.Model) and seen["model"] is not model


def test_load_best_metrics_reports_a_missing_checkpoint_instead_of_raising(tmp_path) -> None:
    metrics, error = run_summary.load_best_metrics(tmp_path, lambda m: {"loss": 0.0})
    assert metrics is None and error and "Error" in error


def test_load_best_metrics_reports_an_evaluation_error_instead_of_raising(tmp_path) -> None:
    model = keras.Sequential([keras.layers.Input((3,)), keras.layers.Dense(2)])
    model.save(best_checkpoint_path(str(tmp_path)))

    def evaluate(reloaded):
        raise RuntimeError("bad eval")

    assert run_summary.load_best_metrics(tmp_path, evaluate) == (None, "RuntimeError: bad eval")


def test_load_best_metrics_scores_a_compiled_checkpoint_through_the_real_evaluate_seam(
        tmp_path) -> None:
    """The six tasks' seam is ``classification_run.evaluate_dict``, a ``model.evaluate``.

    A reload with ``compile=False`` (audit commit 1c3c3cfe3) made that call raise
    "You must call compile()" and failed every run of those tasks through D-186. The
    tests above pass a fake ``evaluate`` that never calls ``model.evaluate``.
    """
    model = keras.Sequential([keras.layers.Input((3,)), keras.layers.Dense(2)])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    x = np.arange(12, dtype="float32").reshape(4, 3)
    dataset = tf.data.Dataset.from_tensor_slices((x, np.zeros((4, 2), "float32"))).batch(2)
    # The checkpoint is written during fit, as ModelCheckpoint does: an unfit model saves
    # an unbuilt optimizer, whose reload warns (an error under the pytest filter).
    model.fit(dataset, epochs=1, verbose=0)
    model.save(best_checkpoint_path(str(tmp_path)))

    metrics, error = run_summary.load_best_metrics(
        tmp_path, lambda m: classification_run.evaluate_dict(m, dataset))
    assert error is None, error
    expected = model.evaluate(dataset, verbose=0, return_dict=True)
    assert set(metrics) == {"loss", "mae"} == set(expected), metrics
    assert metrics["loss"] == pytest.approx(float(expected["loss"])), (metrics, expected)


def test_fail_on_best_load_error_raises_naming_the_checkpoint_and_the_error(tmp_path) -> None:
    """D-186: the callers write the summary, then this fails the run."""
    with pytest.raises(RuntimeError) as raised:
        run_summary.fail_on_best_load_error(tmp_path, "OSError: unreadable")
    text = str(raised.value)
    assert best_checkpoint_path(str(tmp_path)) in text and "OSError: unreadable" in text
    assert "results_summary.json" in text


def test_fail_on_best_load_error_is_silent_without_an_error(tmp_path) -> None:
    assert run_summary.fail_on_best_load_error(tmp_path, None) is None


# ---------------------------------------------------------------------
# iter-1/step-8: describe_devices, promoted from the ConvNeXt trainer (second call site)
# ---------------------------------------------------------------------


def test_describe_devices_reports_the_environment_value_and_a_consistent_gpu_name(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    devices = run_summary.describe_devices()
    assert set(devices) == {"cuda_visible_devices", "tf_visible_devices", "gpu_names", "gpu_name"}
    assert devices["cuda_visible_devices"] == "1"
    assert len(devices["gpu_names"]) == len(devices["tf_visible_devices"])
    assert devices["gpu_name"] == (devices["gpu_names"][0] if devices["gpu_names"] else None)


def test_describe_devices_reports_none_when_the_variable_is_unset(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert run_summary.describe_devices()["cuda_visible_devices"] is None


# ---------------------------------------------------------------------
# iter-3/step-1: summary_head, the keys the bfunet trainers and the segmenter share (D-044)
# ---------------------------------------------------------------------

_DEVICES = {"gpu_name": "gpu-x", "tf_visible_devices": ["/gpu:0"], "cuda_visible_devices": "1",
            "gpu_names": ["gpu-x"]}


def _head_config(**overrides) -> SimpleNamespace:
    fields = dict(experiment_name="run_a", variant="tiny", learning_rate=0.003, warmup_epochs=2,
                  weight_decay=0.05, batch_size=16, seed=11, epochs=30)
    return SimpleNamespace(**{**fields, **overrides})


def test_the_summary_head_reads_each_fact_from_the_argument_that_names_it(tmp_path) -> None:
    head = run_summary.summary_head(_head_config(), tmp_path, params=1234, steps_per_epoch=207.0, devices=_DEVICES)
    assert head == {
        "run_dir": str(tmp_path), "params": 1234, "steps_per_epoch": 207, "epochs_requested": 30,
        "image_range": [0.0, 1.0], "experiment_name": "run_a", "variant": "tiny", "learning_rate": 0.003,
        "warmup_epochs": 2, "weight_decay": 0.05, "batch_size": 16, "seed": 11,
        "gpu_name": "gpu-x", "tf_visible_devices": ["/gpu:0"], "cuda_visible_devices": "1",
    }
    assert isinstance(head["steps_per_epoch"], int), "a numpy or float count is written as an int"


@pytest.mark.parametrize("name", run_summary.SUMMARY_CONFIG_KEYS + ("epochs",))
def test_the_summary_head_needs_every_config_attribute_it_records(tmp_path, name) -> None:
    config = _head_config()
    delattr(config, name)
    with pytest.raises(AttributeError, match=name):
        run_summary.summary_head(config, tmp_path, params=1, steps_per_epoch=1, devices=_DEVICES)


def test_the_summary_head_records_the_config_values_not_constants(tmp_path) -> None:
    """Two different configs give two different heads for every config-read key."""
    a = run_summary.summary_head(_head_config(), tmp_path, params=1, steps_per_epoch=1, devices=_DEVICES)
    b = run_summary.summary_head(
        _head_config(experiment_name="b", variant="base", learning_rate=1.0, warmup_epochs=9, weight_decay=2.0,
                     batch_size=3, seed=4, epochs=5), tmp_path, params=1, steps_per_epoch=1, devices=_DEVICES)
    assert [key for key in (*run_summary.SUMMARY_CONFIG_KEYS, "epochs_requested") if a[key] == b[key]] == []


def test_the_initial_loss_ratio_is_the_loss_over_the_reference_and_a_non_finite_loss_is_refused() -> None:
    assert run_summary.initial_loss_ratio({"loss": 3.0, "psnr": 1.0}, 1.5, "a hint") == 2.0
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(RuntimeError, match=r"Initial validation loss is .*: the model diverges before training\. a hint"):
            run_summary.initial_loss_ratio({"loss": bad}, 1.5, "a hint")


def _data_free_run(monkeypatch, tmp_path, analysis, detail, **extra):
    """Call ``report_data_free_run`` over stand-ins of the two ``classification_run`` calls it makes; return what they saw."""
    from train.common import classification_run

    seen = {}

    def report(model, data, history, run_dir, vis_dir, name, model_analysis, **keywords):
        seen["report"] = (model, data, history, run_dir, vis_dir, name, model_analysis, keywords)
        return "figures", dict(analysis)

    def finalize(model, last_weights, data, run_dir, history, epochs_run, **keywords):
        seen["finalize"] = (model, last_weights, data, run_dir, history, epochs_run, keywords)
        keywords["load_detail"].update(detail)
        return {"loss": 0.5}, {"ok": True}

    monkeypatch.setattr(classification_run, "report_best_weights", report)
    monkeypatch.setattr(classification_run, "finalize_last_epoch", finalize)
    out = run_summary.report_data_free_run(
        "model", "sample", "history", tmp_path, tmp_path / "vis", "name", run_analysis=len, model_analysis=True,
        eval_batch_size=8, last_weights="weights", data="data", epochs_run=3, save_last=False, load_sample="load", **extra,
    )
    return out, seen


@pytest.mark.parametrize(
    "analysis, status",
    [
        ({"status": "ok", "failed_analyses": {"spectral": "ValueError: x"}}, "partial"),
        ({"status": "ok"}, "ok"),
        ({"status": "ok", "failed_analyses": {}}, "ok"),
        ({"status": "failed", "failed_analyses": {"analysis": "boom"}}, "failed"),
    ],
    ids=["a named failure promotes ok", "nothing failed", "an empty mapping", "another status stays"],
)
def test_the_data_free_reporting_promotes_ok_to_partial_only_for_a_named_failure(monkeypatch, tmp_path, analysis, status) -> None:
    (got, _, _, _), _ = _data_free_run(monkeypatch, tmp_path, analysis, {})
    assert got["status"] == status


def test_the_data_free_reporting_hands_both_calls_what_the_two_tasks_need(monkeypatch, tmp_path) -> None:
    from train.common import classification_run

    out, seen = _data_free_run(monkeypatch, tmp_path, {"status": "ok"}, {"gap": 0.0})
    assert out == ({"status": "ok"}, {"loss": 0.5}, {"ok": True}, {"gap": 0.0})
    model, data, history, run_dir, vis_dir, name, model_analysis, keywords = seen["report"]
    assert (model, data, history, run_dir, vis_dir, name, model_analysis) == (
        "model", "sample", "history", tmp_path, tmp_path / "vis", "name", True)
    assert keywords == {
        "run_analysis": len, "name_failed_analyses": True, "figures": False,
        "analysis_off_hint": "analysis_args.model_analysis=false", "eval_batch_size": 8,
        "read_status": run_summary.read_data_free_analysis_status,
    }
    *head, final = seen["finalize"]
    assert head == ["model", "weights", "data", tmp_path, "history", 3]
    assert {key: final[key] for key in final if key != "load_detail"} == {
        "evaluate": classification_run.evaluate_dict, "save": False, "atomic": True, "eval_batch_size": 8,
        "exact_reload": True, "sample": "load", "predict_batch_size": None,
    }


def test_the_data_free_reporting_hands_the_load_check_the_predict_batch_it_was_given(monkeypatch, tmp_path) -> None:
    """The static batch of timestral reaches ``finalize_last_epoch`` unchanged; left out it is ``None`` (the cap every older caller had)."""
    _, seen = _data_free_run(monkeypatch, tmp_path, {"status": "ok"}, {}, predict_batch_size=5)
    assert seen["finalize"][-1]["predict_batch_size"] == 5


def test_an_empty_load_detail_is_none_in_the_data_free_reporting(monkeypatch, tmp_path) -> None:
    (_, _, _, detail), _ = _data_free_run(monkeypatch, tmp_path, {"status": "ok"}, {})
    assert detail is None
