"""End-to-end tests of ``src/train/neural_hmm/train_neural_hmm.py``.

Every run goes through the real ``main(argv)`` into a pytest temporary directory
(``--output-dir <tmp> --experiment-name <name>``) with tiny settings: 48 train, 16
validation and 24 test sequences of length 4 to 10, 2 epochs, no per-epoch snapshots. One
module-scoped run per configuration, with a snapshot after each epoch, serves every
assertion about it:

- ``gaussian``: ``neural-hmm`` (unsupervised, no encoder);
- ``categorical``: ``context-transition-hmm`` (unsupervised, input-dependent transitions, conv encoder);
- ``supervised``: ``neural-crf-tagger`` (discriminative, transformer encoder);
- ``exogenous``: ``io-hmm`` (unsupervised, transitions driven by an exogenous input);
- ``square_root``: ``neural-hmm`` with ``--transition-parameterization square_root``.

Mechanisms guarded:

- the run directory holds exactly the documented files, and the summary is strict
  JSON whose numbers are finite;
- ``best_model.keras`` reloads, reproduces the in-memory best weights exactly, and is
  the model the summary's scores come from (re-scored here from the archive); a
  separate run whose best epoch is not its last shows that the exact match comes from
  restoring the best weights;
- the summary's reference numbers are the data module's, on the test split of the
  run's own seed; the unsupervised runs report a matched accuracy only, the supervised
  run a direct one and a conditional NLL;
- the epoch log, the history JSON and the epoch count agree; ``config.json`` holds the
  parsed arguments;
- ``--help`` builds nothing; a reused experiment name (also under the other transition
  parameterization), a bad argument and an ``--encoder`` the preset would ignore are all
  refused BEFORE anything is written;
- a failing figure does not cost the run its results, and ``figures.json`` records its
  exception type and message;
- every run draws the figures that apply to its variant and lists the others as not
  applicable; ``figures.json`` is strict JSON, and each number a figure title quotes
  equals a recomputation from the reloaded ``best_model.keras`` on the test split (the
  per-epoch frame of the best epoch: on the validation slice);
- ``--viz-frequency``: training is bit-identical with the snapshots on and off, the
  recorded epochs follow the flag, every frame is drawn at the same node positions, the
  GIF has one frame per recorded epoch, 0 writes neither, and a snapshot that raises
  stops the recording and nothing else;
- the archive check counts a NaN facing a number as a difference (``inf``), never as 0.

Nothing may be written under repo-root ``results/``: the autouse fixture in
``tests/conftest.py`` fails any test that adds an entry there.
"""

import csv
import hashlib
import json
from pathlib import Path
from typing import Optional, Dict, List, NamedTuple

import keras
import numpy as np
import pytest

import train.neural_hmm.train_neural_hmm as train_nhmm
from train.common.run_artifacts import RUN_ARTIFACT_NAMES
from train.neural_hmm import hmm_figures as hf
from train.neural_hmm.data import (
    majority_rate, true_conditional_nll_per_step, true_nll_per_step,
)

TINY = (
    "--num-train", "48", "--num-val", "16", "--num-test", "24", "--seq-len", "10",
    "--min-seq-len", "4", "--epochs", "2", "--batch-size", "16", "--hidden-dim", "16",
    "--viz-frequency", "0",
)

RUN_ARGS = {
    "gaussian": ("--variant", "neural-hmm", "--obs-type", "gaussian", "--n-states", "3",
                 "--obs-dim", "2"),
    "categorical": ("--variant", "context-transition-hmm", "--obs-type", "categorical", "--n-states", "3",
                    "--vocab-size", "6"),
    "supervised": ("--variant", "neural-crf-tagger", "--obs-type", "gaussian", "--n-states", "3",
                   "--obs-dim", "2", "--separation", "2.0"),
    "exogenous": ("--variant", "io-hmm", "--input-dim", "2", "--obs-type", "gaussian", "--n-states", "3",
                  "--obs-dim", "2"),
    "square_root": ("--variant", "neural-hmm", "--obs-type", "gaussian", "--n-states", "3",
                    "--obs-dim", "2", "--transition-parameterization", "square_root"),
}
RUNS = sorted(RUN_ARGS)
UNSUPERVISED = ("categorical", "exogenous", "gaussian", "square_root")

_EVERY_VARIANT_PNGS = {
    "loss_curve.png", "transitions.png", "state_strip.png", "state_graph.png", "state_cards.png",
    "beliefs.png", "state_usage.png", "training_dashboard.png",
}
#: A discriminative model has no p(x), so it draws neither samples nor a predictive NLL.
_GENERATIVE_ONLY_PNGS = {"generated.png", "surprise.png"}
EXPECTED_PNGS = {
    name: sorted(_EVERY_VARIANT_PNGS | (set() if name == "supervised" else _GENERATIVE_ONLY_PNGS))
    for name in RUNS
}
#: What TINY's two epochs add, recorded at --viz-frequency 1. Not in the summary's ``files``,
#: which lists the PNGs directly in visualizations/.
EPOCH_PNGS = ["per_epoch/epoch_001.png", "per_epoch/epoch_002.png"]
EPOCH_FILES = [*EPOCH_PNGS, "state_graph.gif"]
EXPECTED_FILES = {
    name: {
        "config.json", "run.log", "results_summary.json", "best_model.keras", "training_log.csv",
        "training_history.json", "visualizations/figures.json",
        *(f"visualizations/{file}" for file in [*pngs, *EPOCH_FILES]),
    }
    for name, pngs in EXPECTED_PNGS.items()
}
SUMMARY_KEYS = {
    "model", "variant", "mode", "obs_type", "n_states", "obs_dim", "vocab_size", "input_dim", "encoder_type",
    "hidden_dim", "transition_parameterization", "transition_coordinate_radius", "params", "seq_len", "min_seq_len", "num_train", "num_val", "num_test",
    "test_valid_steps", "separation", "stay_prob", "seed", "jit_compile", "epochs_requested",
    "epochs_run", "best_checkpoint", "nll_kind", "test_nll_per_step", "true_nll_per_step",
    "nll_gap", "viterbi_acc", "viterbi_acc_matched", "state_mapping", "true_viterbi_acc",
    "majority_rate", "state_diagnostics", "fit_seconds", "visualizations", "total_seconds",
}


class Run(NamedTuple):
    """One finished trainer run."""

    run_dir: Path
    argv: List[str]
    summary: Dict


def _no_constants(name: str):
    raise AssertionError(f"results_summary.json holds the non-JSON constant {name}")


def _strict_summary(run_dir: Path) -> Dict:
    return json.loads((run_dir / "results_summary.json").read_text(), parse_constant=_no_constants)


def _files(run_dir: Path) -> set:
    return {p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file()}


def _hashes(run_dir: Path) -> Dict[str, str]:
    return {name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
            for name in sorted(_files(run_dir))}


def _argv(base: Path, name: str, *extra: str) -> List[str]:
    return [*TINY, *extra, "--output-dir", str(base), "--experiment-name", name]


def _numbers(value):
    """Every number in a nested JSON value."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [value]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in _numbers(v)]
    return []


class _LazyRuns:
    """One real run per name, made on first use and kept for the module.

    A trainer defect that crashes one configuration must not turn the other
    configurations' tests into fixture errors. A failed run is remembered and
    re-raised rather than retried into the directory it already started.
    """

    def __init__(self, base: Path) -> None:
        self.base = base
        self._done: Dict[str, object] = {}

    def __getitem__(self, name: str) -> Run:
        if name not in self._done:
            argv = _argv(self.base, name, *RUN_ARGS[name], "--viz-frequency", "1")
            try:
                assert train_nhmm.main(argv) == 0
                self._done[name] = Run(self.base / name, argv, _strict_summary(self.base / name))
            except Exception as error:  # re-raised below, for every test of this run
                self._done[name] = error
        if isinstance(self._done[name], Exception):
            raise self._done[name]
        return self._done[name]


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> _LazyRuns:
    return _LazyRuns(tmp_path_factory.mktemp("nhmm_runs"))


def _test_split(run: Run):
    return train_nhmm.load_splits(train_nhmm.parse_arguments(run.argv))["test"]


# ---------------------------------------------------------------------
# --help
# ---------------------------------------------------------------------


def test_help_prints_usage_and_builds_nothing(monkeypatch, capsys) -> None:
    touched = []

    def _fail(name):
        def sentinel(*args, **kwargs):
            touched.append(name)
            raise AssertionError(f"--help reached {name}")
        return sentinel

    for name in ("create_neural_hmm", "sample_splits", "setup_gpu", "prepare_run_dir", "set_seeds"):
        monkeypatch.setattr(train_nhmm, name, _fail(name))

    with pytest.raises(SystemExit) as exit_info:
        train_nhmm.main(["--help"])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out and "--stay-prob" in out and "neural-crf-tagger" in out
    assert touched == []


# ---------------------------------------------------------------------
# artifacts and summary
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", RUNS)
def test_the_run_directory_holds_exactly_the_documented_files(runs, name) -> None:
    found, expected = _files(runs[name].run_dir), EXPECTED_FILES[name]
    assert found == expected, f"unexpected {sorted(found - expected)}, missing {sorted(expected - found)}"


@pytest.mark.parametrize("name", RUNS)
def test_the_summary_is_strict_json_with_every_key_and_finite_numbers(runs, name) -> None:
    summary = runs[name].summary
    assert set(summary) == SUMMARY_KEYS
    numbers = _numbers(summary)
    assert numbers and all(np.isfinite(n) for n in numbers)
    for key in ("test_nll_per_step", "true_nll_per_step", "viterbi_acc_matched",
                "true_viterbi_acc", "majority_rate"):
        assert isinstance(summary[key], float), key
    assert summary["visualizations"] == {"files": EXPECTED_PNGS[name], "failed": []}
    assert summary["epochs_requested"] == 2 and 1 <= summary["epochs_run"] <= 2
    assert summary["test_valid_steps"] == int(_test_split(runs[name]).mask.sum())


@pytest.mark.parametrize("name", RUNS)
def test_the_summary_records_the_transition_parameterization(runs, name) -> None:
    """The radius is the one the model used (2.0 when the flag is unset), null under softmax."""
    summary = runs[name].summary
    expected = ("square_root", 2.0) if name == "square_root" else ("softmax", None)
    assert (summary["transition_parameterization"], summary["transition_coordinate_radius"]) == expected
    model = keras.models.load_model(runs[name].run_dir / "best_model.keras")
    assert model.transition.parameterization == expected[0]


@pytest.mark.parametrize("name", RUNS)
def test_the_best_model_reloads_exactly_and_is_the_scored_model(runs, name) -> None:
    run = runs[name]
    best = run.summary["best_checkpoint"]
    assert best["file"] == "best_model.keras"
    assert best["reload_exact"] is True and best["reload_max_abs_diff"] == 0.0
    val_loss = [float(row["val_loss"]) for row in csv.DictReader(open(run.run_dir / "training_log.csv"))]
    assert best["epoch"] == int(np.argmin(val_loss)) + 1
    assert best["val_loss"] == pytest.approx(min(val_loss), rel=1e-6)

    model = keras.models.load_model(run.run_dir / "best_model.keras")
    test = _test_split(run)
    scores = train_nhmm.evaluate(model, test, batch_size=16)
    assert -scores["log_likelihood"].sum() / test.mask.sum() == pytest.approx(
        run.summary["test_nll_per_step"], rel=1e-6)
    assert int(model.count_params()) == run.summary["params"]


def test_the_archive_matches_the_model_when_a_later_epoch_is_worse(tmp_path) -> None:
    """``EarlyStopping(restore_best_weights=True)`` is what makes the reload check exact.

    The module-scoped runs cannot show this: in a 2-epoch run the best epoch is usually
    the last one, and the in-memory model then equals the archive with or without the
    restore. This run is built so that a later epoch is worse. The supervised tagger is
    fit to 8 sequences whose observations carry no state information
    (``--separation 0``), so after a few epochs it fits noise and ``val_loss`` rises.
    ``--patience 0`` then stops it one epoch after the best. Measured: ``val_loss``
    falls to its minimum at epoch 4 and rises about 50% at epoch 5 on both the CPU and
    GPU 1. With ``restore_best_weights=False`` the in-memory model would hold epoch 5
    while ``best_model.keras`` holds epoch 4, and the reload check would fail.
    """
    argv = _argv(tmp_path, "overfit", "--variant", "neural-crf-tagger", "--obs-type", "gaussian",
                 "--n-states", "3", "--obs-dim", "2", "--separation", "0.0", "--num-train", "8",
                 "--learning-rate", "0.03", "--epochs", "8", "--patience", "0")
    assert train_nhmm.main(argv) == 0
    summary = _strict_summary(tmp_path / "overfit")
    best = summary["best_checkpoint"]
    # The precondition: without it the check below passes whatever the restore does.
    assert best["epoch"] < summary["epochs_run"], (
        f"the best epoch ({best['epoch']}) is the last ({summary['epochs_run']}): this run "
        "no longer separates the restored weights from the last epoch's")
    assert best["reload_exact"] is True and best["reload_max_abs_diff"] == 0.0


@pytest.mark.parametrize("name", RUNS)
def test_the_reference_numbers_are_the_data_modules_on_the_runs_test_split(runs, name) -> None:
    run, test = runs[name], _test_split(runs[name])
    summary = run.summary
    if name == "supervised":
        expected = true_conditional_nll_per_step(test.true_hmm, test.obs, test.states, test.mask)
        assert summary["nll_kind"] == "conditional"
    else:
        expected = true_nll_per_step(test.true_hmm, test.obs, test.mask, test.inputs)
        assert summary["nll_kind"] == "marginal"
    assert summary["true_nll_per_step"] == pytest.approx(expected, abs=1e-12)
    assert summary["nll_gap"] == pytest.approx(summary["test_nll_per_step"] - expected, abs=1e-12)
    assert summary["majority_rate"] == pytest.approx(majority_rate(test.states), abs=1e-12)
    assert 0.0 <= summary["true_viterbi_acc"] <= 1.0
    assert 0.0 <= summary["viterbi_acc_matched"] <= 1.0
    assert sorted(summary["state_mapping"]) == list(range(3))


def test_the_true_model_decodes_far_better_than_the_base_rate(runs) -> None:
    """A wrong true-model decoder (for example one fed transposed transitions) would not."""
    summary = runs["gaussian"].summary
    assert summary["true_viterbi_acc"] >= 0.95
    assert summary["true_viterbi_acc"] > summary["majority_rate"] + 0.3


@pytest.mark.parametrize("name", UNSUPERVISED)
def test_an_unsupervised_run_reports_only_the_matched_accuracy(runs, name) -> None:
    summary = runs[name].summary
    assert summary["mode"] == "generative" and summary["viterbi_acc"] is None


def test_the_supervised_run_reports_a_direct_accuracy_too(runs) -> None:
    summary = runs["supervised"].summary
    assert summary["mode"] == "discriminative" and summary["encoder_type"] == "transformer"
    assert isinstance(summary["viterbi_acc"], float)
    assert summary["viterbi_acc_matched"] >= summary["viterbi_acc"]


def test_the_presets_resolve_to_their_documented_structure(runs) -> None:
    assert runs["gaussian"].summary["encoder_type"] is None
    assert runs["categorical"].summary["encoder_type"] == "conv"
    assert runs["categorical"].summary["vocab_size"] == 6 and runs["categorical"].summary["obs_dim"] is None
    assert runs["gaussian"].summary["separation"] == 4.0
    assert runs["categorical"].summary["separation"] is None


@pytest.mark.parametrize("name", RUNS)
def test_the_epoch_log_history_and_epoch_count_agree(runs, name) -> None:
    run = runs[name]
    rows = list(csv.DictReader(open(run.run_dir / "training_log.csv")))
    history = json.loads((run.run_dir / "training_history.json").read_text())
    assert len(rows) == run.summary["epochs_run"]
    assert {"loss", "val_loss"} <= set(history)
    np.testing.assert_allclose([float(r["loss"]) for r in rows], history["loss"], rtol=1e-6, atol=0)
    assert all(np.isfinite(float(r["loss"])) and np.isfinite(float(r["val_loss"])) for r in rows)


@pytest.mark.parametrize("name", RUNS)
def test_config_json_records_the_parsed_arguments(runs, name) -> None:
    run = runs[name]
    config = json.loads((run.run_dir / "config.json").read_text())
    assert config == json.loads(json.dumps(vars(train_nhmm.parse_arguments(run.argv))))


def test_run_log_holds_the_run(runs) -> None:
    text = (runs["gaussian"].run_dir / "run.log").read_text()
    assert "Run directory:" in text and "epoch 1:" in text and "Done: neural-hmm" in text


# ---------------------------------------------------------------------
# refusals happen before any write
# ---------------------------------------------------------------------


def test_a_reused_experiment_name_is_refused_and_the_first_run_is_untouched(runs) -> None:
    first = runs["gaussian"]
    before = _hashes(first.run_dir)
    mtimes = {name: (first.run_dir / name).stat().st_mtime_ns for name in before}

    with pytest.raises(FileExistsError, match="Nothing was written"):
        train_nhmm.main(first.argv)

    assert _hashes(first.run_dir) == before
    assert {name: (first.run_dir / name).stat().st_mtime_ns for name in before} == mtimes


@pytest.mark.parametrize("made_under,asked_for", [
    ("gaussian", "square_root"), ("square_root", "softmax"),
])
def test_a_run_directory_is_not_reused_under_the_other_parameterization(runs, made_under, asked_for) -> None:
    """There is no resume, and the reuse refusal does not look at the flags: the same
    name under the other parameterization is refused and the first run is untouched."""
    first = runs[made_under]
    assert first.summary["transition_parameterization"] != asked_for
    before = _hashes(first.run_dir)

    with pytest.raises(FileExistsError, match="Nothing was written"):
        train_nhmm.main([*first.argv, "--transition-parameterization", asked_for])

    assert _hashes(first.run_dir) == before


@pytest.mark.parametrize("artifact", RUN_ARTIFACT_NAMES)
def test_the_refusal_comes_before_any_write(tmp_path, artifact) -> None:
    """A directory holding ONE file of an earlier run: refused, and nothing added.

    The earlier run is fabricated so that the check does not depend on a first run
    succeeding: a refusal placed after ``prepare_run_dir`` would already have written
    (or rewritten) ``config.json`` by the time it raises.
    """
    run_dir = tmp_path / "earlier"
    run_dir.mkdir()
    (run_dir / artifact).write_bytes(b"an earlier run's bytes\n")
    before = _hashes(run_dir)

    raised = None
    try:
        train_nhmm.main(_argv(tmp_path, "earlier"))
    except FileExistsError as error:
        raised = error

    after = _hashes(run_dir)
    assert after == before, (
        f"the trainer wrote into a directory that already held {artifact}: "
        f"before {sorted(before)}, after {sorted(after)}")
    assert raised is not None, f"a directory holding {artifact} was not refused"
    assert artifact in str(raised)


@pytest.mark.parametrize("bad", [
    ("--min-seq-len", "11"),
    ("--stay-prob", "1.0"),
    ("--obs-type", "categorical", "--vocab-size", "2"),
    ("--separation", "-1"),
    ("--learning-rate", "0"),
    ("--num-test", "0"),
    ("--viz-frequency", "-1"),
])
def test_a_bad_argument_is_refused_at_parse_time_before_anything_is_written(tmp_path, bad) -> None:
    with pytest.raises(SystemExit) as exit_info:
        train_nhmm.main(_argv(tmp_path, "bad", *bad))
    assert exit_info.value.code == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad,match", [
    (("--variant", "neural-hmm", "--encoder", "lstm"), "would be ignored"),
    (("--variant", "neural-crf-tagger", "--hidden-dim", "18"), "divisible by num_heads"),
])
def test_a_model_refusal_comes_before_anything_is_written(tmp_path, bad, match) -> None:
    """``--encoder`` on a preset without one, and a width the attention heads cannot split."""
    with pytest.raises(ValueError, match=match):
        train_nhmm.main(_argv(tmp_path, "refused", *bad))
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------
# the archive check cannot be fooled by a NaN
# ---------------------------------------------------------------------


class _Split(NamedTuple):
    obs: np.ndarray
    mask: np.ndarray
    inputs: Optional[np.ndarray] = None


def _fixed_output(**outputs):
    """A stand-in model returning the same output dict for every batch."""
    return lambda inputs, training=False: {k: np.asarray(v, dtype=np.float32) for k, v in outputs.items()}


@pytest.mark.parametrize("a,b,expected", [
    ([0.5, np.nan], [0.5, 0.25], np.inf),        # NaN facing a number
    ([np.nan, 1.0], [np.nan, 1.0], 0.0),         # NaN in both at one place: equal
    ([np.inf, 1.0], [np.inf, 1.0], 0.0),         # equal infinities
    ([np.inf, 1.0], [-np.inf, 1.0], np.inf),     # opposite infinities
    ([1.0, 2.0], [1.0, 2.5], 0.5),
])
def test_the_reload_difference_counts_a_nan_disagreement_as_inexact(a, b, expected) -> None:
    split = _Split(obs=np.zeros((3, 2, 1), np.float32), mask=np.ones((3, 2), np.float32))
    for left, right in ((a, b), (b, a)):
        diff = train_nhmm._max_abs_output_diff(
            _fixed_output(log_emit=left, log_pi=[0.0]), _fixed_output(log_emit=right, log_pi=[0.0]),
            split, batch_size=2)
        assert diff == expected, (left, right, diff)


# ---------------------------------------------------------------------
# figures are fail-soft
# ---------------------------------------------------------------------


class _InjectedFigureError(RuntimeError):
    pass


def test_a_failing_figure_does_not_abort_the_run(monkeypatch, tmp_path) -> None:
    def _raise(*args, **kwargs):
        raise _InjectedFigureError("injected into render_transitions")

    monkeypatch.setattr(train_nhmm, "render_transitions", _raise)
    assert train_nhmm.main(_argv(tmp_path, "figfail", *RUN_ARGS["gaussian"])) == 0
    summary = _strict_summary(tmp_path / "figfail")
    assert summary["visualizations"] == {
        "files": [png for png in EXPECTED_PNGS["gaussian"] if png != "transitions.png"],
        "failed": ["transitions"]}
    assert np.isfinite(summary["test_nll_per_step"])
    assert _figures_json(tmp_path / "figfail")["failed"] == {
        "transitions": "_InjectedFigureError: injected into render_transitions"}


def test_a_failing_new_figure_is_recorded_and_the_others_are_drawn(monkeypatch, tmp_path) -> None:
    def _raise(*args, **kwargs):
        raise _InjectedFigureError("injected into plot_beliefs")

    monkeypatch.setattr(hf, "plot_beliefs", _raise)
    assert train_nhmm.main(_argv(tmp_path, "newfail", *RUN_ARGS["gaussian"])) == 0
    summary = _strict_summary(tmp_path / "newfail")
    others = [png for png in EXPECTED_PNGS["gaussian"] if png != "beliefs.png"]
    assert summary["visualizations"] == {"files": others, "failed": ["beliefs"]}
    record = _figures_json(tmp_path / "newfail")
    assert record["failed"] == {"beliefs": "_InjectedFigureError: injected into plot_beliefs"}
    assert record["written"] == others
    drawn = {"state_graph", "state_cards", "state_usage", "generated", "surprise", "training_dashboard"}
    assert set(record["numbers"]) == set(record["titles"]) == drawn


def test_a_run_without_a_checkpoint_says_so_in_every_figure_title(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(keras.callbacks, "ModelCheckpoint", lambda *a, **k: keras.callbacks.Callback())
    assert train_nhmm.main(_argv(tmp_path, "final", *RUN_ARGS["gaussian"])) == 0
    assert _strict_summary(tmp_path / "final")["best_checkpoint"]["file"] is None
    titles = _figures_json(tmp_path / "final")["titles"]
    assert len(titles) == 7
    for name, title in titles.items():
        assert title.endswith("final weights, not a best checkpoint: val_loss was never finite"), name

# ---------------------------------------------------------------------
# figures.json: what was drawn, and the numbers in the titles
# ---------------------------------------------------------------------


def _figures_json(run_dir: Path) -> Dict:
    def refuse(name: str):
        raise AssertionError(f"figures.json holds the non-JSON constant {name}")

    return json.loads((run_dir / "visualizations" / "figures.json").read_text(), parse_constant=refuse)


@pytest.mark.parametrize("name", RUNS)
def test_figures_json_lists_the_files_and_has_numbers_and_a_title_per_figure(runs, name) -> None:
    record = _figures_json(runs[name].run_dir)
    assert set(record) == {"written", "failed", "not_applicable", "numbers", "titles", "settings"}
    assert record["written"] == sorted([*EXPECTED_PNGS[name], *EPOCH_FILES]) and record["failed"] == {}
    unnumbered = {"loss_curve.png", "transitions.png", "state_strip.png"}
    drawn = {png[:-len(".png")] for png in {*EXPECTED_PNGS[name], *EPOCH_PNGS} - unnumbered}
    assert set(record["numbers"]) == set(record["titles"]) == drawn
    assert not any("final weights" in title for title in record["titles"].values())
    assert record["settings"] == {
        "in_use_fraction": 0.1, "edge_min": 0.05, "graph_top_n": 16, "card_top_n": 8, "dwell_top_n": 4,
        "max_features": 6, "generated_sequences": 128, "viz_frequency": 1,
    }


_NO_LAW = {"state_usage.dwell_law": hf.NO_LAW_VARYING}


@pytest.mark.parametrize("name,expected", [
    ("gaussian", {}), ("square_root", {}), ("categorical", _NO_LAW), ("exogenous", _NO_LAW),
    ("supervised", {
        "state_cards.emission": hf.NO_EMISSION_DENSITY, "beliefs.filtering": hf.NO_FILTERING,
        "state_usage.dwell_law": hf.NO_LAW_POTENTIALS, "generated": hf.NO_SAMPLES, "surprise": hf.NO_PREDICTIVE,
    }),
])
def test_figures_json_names_what_does_not_apply_to_the_variant_and_why(runs, name, expected) -> None:
    assert _figures_json(runs[name].run_dir)["not_applicable"] == expected


class _Scored(NamedTuple):
    """A run's archive on its test split, read back with the model's public methods."""

    model: object
    test: object
    inputs: Dict[str, np.ndarray]
    valid: np.ndarray
    label: np.ndarray  # model label -> the label it is drawn as
    share: np.ndarray  # posterior share of each drawn label
    nll: np.ndarray    # -log_likelihood per sequence, nats
    record: Dict


@pytest.fixture(scope="module")
def scored(runs):
    done: Dict[str, _Scored] = {}

    def get(name: str) -> _Scored:
        if name not in done:
            run = runs[name]
            model = keras.models.load_model(run.run_dir / "best_model.keras")
            test = _test_split(run)
            inputs = {"obs": test.obs, "mask": test.mask}
            if test.inputs is not None:
                inputs["inputs"] = test.inputs
            valid = test.mask > 0
            label = np.arange(3) if name == "supervised" else np.asarray(run.summary["state_mapping"])
            posterior = np.asarray(keras.ops.convert_to_numpy(model.posteriors(inputs)), dtype=np.float64)
            share = np.empty(3)
            share[label] = posterior[valid].sum(axis=0) / valid.sum()
            log_likelihood = model.log_likelihood(
                inputs, test.states) if name == "supervised" else model.log_likelihood(inputs)
            done[name] = _Scored(model, test, inputs, valid, label, share,
                                 -np.asarray(keras.ops.convert_to_numpy(log_likelihood), dtype=np.float64),
                                 _figures_json(run.run_dir))
        return done[name]

    return get


@pytest.mark.parametrize("name", RUNS)
def test_the_states_in_use_in_the_titles_are_counted_from_the_models_posteriors(scored, name) -> None:
    run = scored(name)
    in_use = int((run.share >= 0.1 / 3).sum())
    numbers, titles = run.record["numbers"], run.record["titles"]
    for figure in ("state_graph", "state_cards", "state_usage"):
        assert numbers[figure]["states_in_use"] == in_use and numbers[figure]["n_states"] == 3, figure
        np.testing.assert_allclose(numbers[figure]["occupancy"], run.share, rtol=0, atol=1e-6)
    assert titles["state_graph"] == f"{in_use} of 3 states in use"
    assert titles["state_usage"].startswith(f"{in_use} of 3 states used ")
    assert f"at least {0.1 / 3:.3g}" in titles["state_usage"]


@pytest.mark.parametrize("name", RUNS)
def test_the_beliefs_title_names_the_minimum_median_and_maximum_nll_per_step(scored, name) -> None:
    run = scored(name)
    per_step = run.nll / run.valid.sum(axis=1)
    ranked = np.sort(per_step)
    expected = {"best": ranked[0], "median": ranked[(len(ranked) - 1) // 2], "worst": ranked[-1]}
    numbers, title = run.record["numbers"]["beliefs"], run.record["titles"]["beliefs"]
    for which, value in expected.items():
        assert numbers["nll_per_step"][which] == pytest.approx(value, abs=1e-5), which
        assert per_step[numbers["sequences"][which]] == pytest.approx(value, abs=1e-5), which
        assert f"{which} {numbers['nll_per_step'][which]:.3f}" in title
    assert numbers["test_sequences"] == 24 and "over 24 test sequences" in title
    assert title.startswith("conditional NLL" if name == "supervised" else "NLL")


@pytest.mark.parametrize("name", RUNS)
def test_the_emission_error_in_the_cards_title_is_against_the_true_parameters(scored, name) -> None:
    run = scored(name)
    numbers, title = run.record["numbers"]["state_cards"], run.record["titles"]["state_cards"]
    in_use = run.share >= 0.1 / 3
    if name == "supervised":
        assert "emission_error" not in numbers and title == f"{int(in_use.sum())} of 3 states in use"
        return
    parameters = run.model.emission_parameters(run.inputs)

    def averaged(key: str) -> np.ndarray:
        values = np.asarray(keras.ops.convert_to_numpy(parameters[key]), dtype=np.float64)
        out = np.empty(values.shape[2:])
        out[run.label] = values[run.valid].mean(axis=0)
        return out

    hmm = run.test.true_hmm
    if name == "categorical":
        errors = 0.5 * np.abs(averaged("probs") - hmm.emission_probs).sum(axis=1)
    else:
        errors = np.abs(averaged("mean") - hmm.means).max(axis=1)
    np.testing.assert_allclose(numbers["emission_error_per_state"], errors, rtol=0, atol=1e-5)
    assert numbers["emission_error"] == pytest.approx(errors[in_use].max(), abs=1e-5)
    assert f"({int(in_use.sum())} of 3): {numbers['emission_error']:.3f} " in title


@pytest.mark.parametrize("name", RUNS)
def test_the_cards_dwell_times_come_from_the_evaluated_transition_matrix(scored, name) -> None:
    run = scored(name)
    matrix = np.empty((3, 3))
    matrix[np.ix_(run.label, run.label)] = train_nhmm.evaluate(run.model, run.test, batch_size=16)["transition"]
    numbers = run.record["numbers"]["state_cards"]
    np.testing.assert_allclose(numbers["self_loop"], np.diag(matrix), rtol=0, atol=1e-6)
    for state in range(3):
        key = str(state)
        if name in ("gaussian", "square_root"):
            assert numbers["mean_dwell"][key] == pytest.approx(1.0 / (1.0 - matrix[state, state]), rel=1e-4)
        else:
            assert numbers["mean_dwell"][key] is None and numbers["mean_dwell_reason"][key]
        first = max((other for other in range(3) if other != state), key=lambda other: matrix[state, other])
        assert numbers["successors"][key][0][1] == pytest.approx(matrix[state, first], abs=1e-6)


def _mean_runs(paths: np.ndarray, state: int) -> Optional[float]:
    """Mean length of the runs of ``state``, counted step by step; ``-1`` ends a sequence."""
    lengths = []
    for row in paths:
        current = 0
        for value in [*row, -1]:
            if value == state:
                current += 1
            elif current:
                lengths.append(current)
                current = 0
    return float(np.mean(lengths)) if lengths else None


@pytest.mark.parametrize("name", RUNS)
def test_the_run_lengths_in_the_usage_panels_are_counted_from_the_paths(scored, name) -> None:
    run = scored(name)
    path = np.asarray(keras.ops.convert_to_numpy(run.model.viterbi(run.inputs)[0]))
    path = np.where(run.valid, run.label[np.maximum(path, 0)], -1)
    means = run.record["numbers"]["state_usage"]["mean_run_length"]
    assert sorted(means) == ["0", "1", "2"]
    for key, series in means.items():
        with_law = name in ("gaussian", "square_root")
        assert set(series) == {"Viterbi", "true states"} | ({"learned chain, simulated"} if with_law else set())
        assert series["Viterbi"] == _mean_runs(path, int(key))
        assert series["true states"] == _mean_runs(run.test.states, int(key))


@pytest.mark.parametrize("name", UNSUPERVISED)
def test_the_generated_title_is_the_statistic_of_a_resampling_with_the_same_seed(runs, scored, name) -> None:
    run = scored(name)
    seed = runs[name].summary["seed"]
    obs, _ = hf.sample_sequences(run.model, run.inputs, np.random.default_rng([seed, 2]))
    numbers, title = run.record["numbers"]["generated"], run.record["titles"]["generated"]
    assert numbers["sequences"] == 24 and title.startswith("24 sampled against the same 24 real")
    sampled, real = obs[run.valid], run.test.obs[run.valid]
    if name == "categorical":
        counts = [np.array([(values == symbol).mean() for symbol in range(6)]) for values in (sampled, real)]
        expected = 0.5 * np.abs(counts[0] - counts[1]).sum()
        assert numbers["total_variation"] == pytest.approx(expected, abs=1e-12)
        assert f"differ by {expected:.3f} (total variation)" in title
        return
    sampled, real = sampled.astype(np.float64), real.astype(np.float64)
    difference = np.abs(sampled.mean(axis=0) - real.mean(axis=0)).max()
    ratios = sampled.std(axis=0) / real.std(axis=0)
    ratio = max(ratios, key=lambda value: max(value, 1.0 / value))
    assert numbers["largest_mean_difference"] == pytest.approx(difference, abs=1e-12)
    assert numbers["std_ratio"] == pytest.approx(ratio, abs=1e-12)
    assert f"difference {difference:.3f}, std ratio sampled / real {ratio:.3f}" in title


@pytest.mark.parametrize("name", UNSUPERVISED)
def test_the_surprise_title_is_the_prefix_likelihood_increments_split_at_true_switches(scored, name) -> None:
    """``-log p(x_t | x_<t)`` is recomputed as a difference of two prefix log-likelihoods."""
    run = scored(name)
    steps = run.valid.shape[1]
    prefix = np.zeros((len(run.valid), steps + 1))
    for t in range(steps):
        mask = (run.valid & (np.arange(steps)[None, :] <= t)).astype(np.float32)
        prefix[:, t + 1] = np.asarray(keras.ops.convert_to_numpy(
            run.model.log_likelihood({**run.inputs, "mask": mask})), dtype=np.float64)
    step_nll = -np.diff(prefix, axis=1)
    states = run.test.states
    switch = np.zeros_like(run.valid)
    switch[:, 1:] = run.valid[:, 1:] & (states[:, 1:] != states[:, :-1])
    stay = run.valid & ~switch
    stay[:, 0] = False
    numbers, title = run.record["numbers"]["surprise"], run.record["titles"]["surprise"]
    assert (numbers["switch_steps"], numbers["other_steps"]) == (int(switch.sum()), int(stay.sum()))
    assert numbers["switch_steps"] > 0 and numbers["other_steps"] > 0
    assert numbers["mean_nll_at_switches"] == pytest.approx(step_nll[switch].mean(), abs=1e-3)
    assert numbers["mean_nll_elsewhere"] == pytest.approx(step_nll[stay].mean(), abs=1e-3)
    assert (f"{numbers['mean_nll_at_switches']:.3f} nats at the {numbers['switch_steps']} true state switches, "
            f"{numbers['mean_nll_elsewhere']:.3f} nats at the {numbers['other_steps']} other steps") in title
    sequence = run.record["numbers"]["beliefs"]["sequences"]["median"]
    assert numbers["sequence"] == sequence and numbers["sequence_steps"] == int(run.valid[sequence].sum())
    assert numbers["sequence_nll_sum"] == pytest.approx(run.nll[sequence], abs=1e-4)


@pytest.mark.parametrize("name", RUNS)
def test_the_dashboard_title_quotes_the_history_and_the_summary(runs, scored, name) -> None:
    summary = runs[name].summary
    history = json.loads((runs[name].run_dir / "training_history.json").read_text())
    record = scored(name).record
    numbers, title = record["numbers"]["training_dashboard"], record["titles"]["training_dashboard"]
    best = int(np.argmin(history["val_loss"]))
    assert numbers == {
        "epochs": len(history["loss"]), "best_epoch": best + 1, "best_val_nll": history["val_loss"][best],
        "learning_rate": 3e-3, "true_nll": summary["true_nll_per_step"], "nll_kind": summary["nll_kind"],
    }
    assert title == (
        f"Adam, constant learning rate 0.003\nbest validation NLL {min(history['val_loss']):.4f} at epoch "
        f"{best + 1} of {summary['epochs_run']}; true model {summary['true_nll_per_step']:.4f} on the test split"
    )

# ---------------------------------------------------------------------
# per-epoch snapshots, the frames and state_graph.gif
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", RUNS)
def test_the_frame_of_the_best_epoch_holds_the_best_models_numbers_on_the_validation_slice(
        runs, scored, name) -> None:
    """The best epoch's snapshot was taken on the weights that ``best_model.keras`` holds."""
    run, archive = runs[name], scored(name)
    best = run.summary["best_checkpoint"]["epoch"]
    val = train_nhmm.load_splits(train_nhmm.parse_arguments(run.argv))["val"]
    inputs = train_nhmm._inputs(val, 0, 32)
    valid = inputs["mask"] > 0
    posterior = np.asarray(keras.ops.convert_to_numpy(archive.model.posteriors(inputs)), dtype=np.float64)
    share = np.empty(3)
    share[archive.label] = posterior[valid].sum(axis=0) / valid.sum()
    matrix = train_nhmm.evaluate(archive.model, val, batch_size=16)["transition"]  # 16 sequences: the slice
    entropy = -(matrix * np.log(np.where(matrix > 0, matrix, 1.0))).sum(axis=1).mean()
    if name == "supervised":
        true_nll = true_conditional_nll_per_step(val.true_hmm, val.obs, val.states, val.mask)
    else:
        true_nll = true_nll_per_step(val.true_hmm, val.obs, val.mask, val.inputs)

    key = f"per_epoch/epoch_{best:03d}"
    numbers, title = archive.record["numbers"][key], archive.record["titles"][key]
    np.testing.assert_allclose(numbers["occupancy"], share, rtol=0, atol=1e-6)
    in_use = int((share >= 0.1 / 3).sum())
    assert (numbers["states_in_use"], numbers["n_states"]) == (in_use, 3)
    assert numbers["row_entropy"] == pytest.approx(entropy, abs=1e-6)
    assert numbers["val_nll"] == run.summary["best_checkpoint"]["val_loss"]
    assert numbers["true_val_nll"] == pytest.approx(true_nll, abs=1e-12)
    kind = "conditional NLL" if name == "supervised" else "NLL"
    assert title == (f"epoch {best} of 2: {in_use} of 3 states in use\n"
                     f"validation {kind} per step {numbers['val_nll']:.4f}; true model {true_nll:.4f}")


#: More validation sequences than a snapshot reads, and three epochs.
_SNAPSHOT_ARGS = (*RUN_ARGS["gaussian"], "--num-val", "40", "--epochs", "3")


@pytest.fixture(scope="module")
def without_snapshots(tmp_path_factory) -> Path:
    """The run the snapshot runs are compared with: the same argv at ``--viz-frequency 0``."""
    base = tmp_path_factory.mktemp("nhmm_no_snapshots")

    def refuse(*args, **kwargs):
        raise AssertionError("--viz-frequency 0 took a snapshot")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hf, "epoch_snapshot", refuse)
        assert train_nhmm.main(_argv(base, "off", *_SNAPSHOT_ARGS, "--viz-frequency", "0")) == 0
    return base / "off"


def _archive_arrays(run_dir: Path) -> List[np.ndarray]:
    """Every weight and every optimizer variable of a run's ``best_model.keras``."""
    model = keras.models.load_model(run_dir / "best_model.keras")
    optimizer = [np.asarray(keras.ops.convert_to_numpy(v)) for v in model.optimizer.variables]
    assert len(optimizer) > 2 * len(model.trainable_weights)  # Adam's moments are in the archive
    return [*model.get_weights(), *optimizer]


def test_training_is_bit_identical_with_the_snapshots_on_and_off(
        monkeypatch, tmp_path, without_snapshots) -> None:
    """One run at ``--viz-frequency 1`` against the same argv at 0, with spies on the run at 1.

    The same run shows what its frames are made of: the recorded epochs, the validation
    slice the snapshots read, one set of node positions, and a GIF frame per epoch.
    """
    from PIL import Image

    positions, measured_on, dashboard = [], [], []
    draw, snapshot, plot = hf.draw_epoch_frame, hf.epoch_snapshot, hf.plot_training_dashboard

    def draw_spy(title, numbers, points, matrix, limits):
        positions.append(points.copy())
        return draw(title, numbers, points, matrix, limits)

    def snapshot_spy(model, inputs):
        measured_on.append(inputs)
        return snapshot(model, inputs)

    def plot_spy(out_path, title, numbers, history, snapshots=()):
        dashboard.append([entry["epoch"] for entry in snapshots])
        plot(out_path, title, numbers, history, snapshots)

    monkeypatch.setattr(hf, "draw_epoch_frame", draw_spy)
    monkeypatch.setattr(hf, "epoch_snapshot", snapshot_spy)
    monkeypatch.setattr(hf, "plot_training_dashboard", plot_spy)
    argv = _argv(tmp_path, "on", *_SNAPSHOT_ARGS, "--viz-frequency", "1")
    assert train_nhmm.main(argv) == 0
    on, off = tmp_path / "on", without_snapshots

    summary, record = _strict_summary(on), _figures_json(on)
    assert record["failed"] == {} and summary["epochs_run"] == 3
    history_bytes = (on / "training_history.json").read_bytes()
    assert history_bytes == (off / "training_history.json").read_bytes()
    with_hook, without = _archive_arrays(on), _archive_arrays(off)
    assert len(with_hook) == len(without)
    for index, (a, b) in enumerate(zip(with_hook, without)):
        assert np.array_equal(a, b), f"array {index} of best_model.keras differs"
    assert summary["test_nll_per_step"] == _strict_summary(off)["test_nll_per_step"]

    recorded = [1, 2, 3]
    viz = on / "visualizations"
    assert sorted(p.name for p in (viz / "per_epoch").iterdir()) == [f"epoch_{e:03d}.png" for e in recorded]
    assert dashboard == [recorded]
    history = json.loads(history_bytes)
    for epoch in recorded:
        assert record["numbers"][f"per_epoch/epoch_{epoch:03d}"]["val_nll"] == history["val_loss"][epoch - 1]
    with Image.open(viz / "state_graph.gif") as gif:
        assert gif.n_frames == len(recorded) and gif.info["loop"] == 0

    # Every snapshot read the first 32 of the 40 validation sequences, and nothing else.
    splits = train_nhmm.load_splits(train_nhmm.parse_arguments(argv))
    val, test = splits["val"], splits["test"]
    assert len(measured_on) == 3 and len(val.obs) == 40
    for inputs in measured_on:
        assert np.array_equal(inputs["obs"], val.obs[:32]) and np.array_equal(inputs["mask"], val.mask[:32])

    # One layout, the scored model's, in every frame.
    model = keras.models.load_model(on / "best_model.keras")
    label = np.asarray(summary["state_mapping"])
    matrix = np.empty((3, 3))
    matrix[np.ix_(label, label)] = train_nhmm.evaluate(model, test, batch_size=16)["transition"]
    assert len(positions) == 3
    assert all(np.array_equal(points, positions[0]) for points in positions[1:])
    np.testing.assert_allclose(positions[0], hf.kamada_kawai_layout(hf.edge_lengths(matrix)), rtol=0, atol=1e-4)


def test_viz_frequency_zero_writes_no_frames_and_no_gif_and_says_why(without_snapshots) -> None:
    viz = without_snapshots / "visualizations"
    assert not (viz / "per_epoch").exists() and not (viz / "state_graph.gif").exists()
    record = _figures_json(without_snapshots)
    assert record["not_applicable"] == {"per_epoch": "--viz-frequency 0", "state_graph.gif": "--viz-frequency 0"}
    assert record["failed"] == {} and record["settings"]["viz_frequency"] == 0
    assert record["written"] == EXPECTED_PNGS["gaussian"]


def test_a_snapshot_that_raises_stops_the_recording_and_nothing_else(
        monkeypatch, tmp_path, without_snapshots) -> None:
    calls = []
    snapshot = hf.epoch_snapshot

    def second_call_raises(model, inputs):
        calls.append(None)
        if len(calls) == 2:
            raise _InjectedFigureError("injected into the snapshot of epoch 2")
        return snapshot(model, inputs)

    monkeypatch.setattr(hf, "epoch_snapshot", second_call_raises)
    assert train_nhmm.main(_argv(tmp_path, "snapfail", *_SNAPSHOT_ARGS, "--viz-frequency", "1")) == 0

    run_dir = tmp_path / "snapfail"
    summary, record = _strict_summary(run_dir), _figures_json(run_dir)
    assert summary["epochs_run"] == 3
    assert len(calls) == 2, "the recording went on after its first failure"
    assert record["failed"] == {"per_epoch": "_InjectedFigureError: injected into the snapshot of epoch 2"}
    assert summary["visualizations"] == {"files": EXPECTED_PNGS["gaussian"], "failed": ["per_epoch"]}
    # The frame recorded before the failure is drawn; one frame is not an animation.
    assert record["written"] == sorted([*EXPECTED_PNGS["gaussian"], "per_epoch/epoch_001.png"])
    assert record["not_applicable"] == {"state_graph.gif": "fewer than 2 frames"}
    assert ((run_dir / "training_history.json").read_bytes()
            == (without_snapshots / "training_history.json").read_bytes())


def test_frames_that_cannot_be_drawn_are_recorded_for_both_outputs(monkeypatch, runs, tmp_path) -> None:
    """The two closures of a run's archive, through the trainer's runner; no new fit."""
    def _raise(*args, **kwargs):
        raise _InjectedFigureError("injected into draw_epoch_frame")

    run = runs["gaussian"]
    model = keras.models.load_model(run.run_dir / "best_model.keras")
    splits = train_nhmm.load_splits(train_nhmm.parse_arguments(run.argv))
    scores = train_nhmm.evaluate(model, splits["test"], batch_size=16)
    snapshots = [{"epoch": epoch, "val_nll": 3.0, **hf.epoch_snapshot(model, train_nhmm._inputs(splits["val"]))}
                 for epoch in (1, 2)]
    figures, _, _, _ = hf.trainer_figures(
        model, splits["test"], tmp_path, path=scores["path"], log_likelihood=scores["log_likelihood"],
        labels=np.arange(3), history={"loss": [3.0, 3.0], "val_loss": [3.0, 3.0]}, learning_rate=3e-3,
        nll_kind="marginal", true_nll=3.0, final_weights=False,
        validation=splits["val"], snapshots=snapshots, viz_frequency=1)
    monkeypatch.setattr(hf, "draw_epoch_frame", _raise)
    reasons: Dict[str, str] = {}
    result = train_nhmm.render_figures(
        {name: figures[name] for name in ("per_epoch", "state_graph.gif")}, tmp_path, reasons)
    assert result["failed"] == ["per_epoch", "state_graph.gif"]
    assert reasons == {
        "per_epoch": "_InjectedFigureError: injected into draw_epoch_frame",
        "state_graph.gif": "RuntimeError: the per-epoch frames were not drawn, so there is nothing to animate",
    }
    assert not (tmp_path / "state_graph.gif").exists()
