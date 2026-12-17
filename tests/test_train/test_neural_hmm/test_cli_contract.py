"""CLI contract guard for ``src/train/neural_hmm/train_neural_hmm.py``.

The defect class: a flag is declared, ``--help`` advertises it, and nothing between
argparse and the point of use reads it. Two halves, because parsing alone cannot see
the second hop:

1. **flag -> Namespace**, through the shared driver ``tests/test_train/_cli_contract.py``
   (which documents the three traps it designs out: a probe equal to the default, an
   incomplete row table, two rows sharing a value). The trainer has no config
   dataclass: ``parse_arguments()`` returns the ``argparse.Namespace`` and every
   downstream function reads ``args.<field>``, the hkan shape. So ``build_config`` is
   ``parse_arguments`` and every row but ``--gpu`` is a ``field`` row. ``--vocab-size``
   is driven in a categorical mode, because the default gaussian run refuses it, and
   ``--transition-coordinate-radius`` in a square_root mode, because the default softmax
   run refuses it.
2. **Namespace -> callee** (``wired``): two real tiny runs of ``main()`` with every flag
   off its default, recording what the data sampler, the model factory, the optimizer
   builder, ``fit`` and the early-stopping callback actually received. A flag that is
   parsed and then dropped (``--stay-prob`` never handed to the sampler, say) passes
   half 1 and fails here.
3. **An ignored flag is refused, not dropped**: a data flag the configuration does not
   read (``train.neural_hmm.data.unread_arguments``) exits 2 before anything is
   written when it is given, even at its default value, and is recorded as ``null``
   in the Namespace and in ``config.json`` when it is not. The transition flags have
   their own refusals (a radius under softmax, ``square_root`` on a preset with
   input-dependent transitions, a non-default radius while the clip is on), held to the
   same rule.

``--gpu`` is consumed once in ``main()`` by ``setup_gpu(gpu_id=args.gpu)``;
``test_gpu_flag_reaches_setup_gpu`` drives ``main()`` against a sentinel. Every run is
pointed at ``tmp_path``, never at repo-root ``results/``.
"""

from __future__ import annotations

import json
from typing import Dict, Tuple

import keras
import pytest

import train.neural_hmm.train_neural_hmm as train_nhmm

from .._cli_contract import (  # noqa: TID252 -- shared driver, one level up
    Contract,
    Mode,
    Row,
    assert_row_reaches_config,
    assert_row_value_is_not_the_default,
    cases,
    declared_option_strings,
)

#: One row per declared flag; every probe value is unique across the table and
#: differs from the flag's default (each row is driven alone against its mode's
#: required argv, so each probe also passes the trainer's own range checks on its own).
#: The default observation type is gaussian, where ``--vocab-size`` is refused as
#: ignored, so that one row runs in a categorical mode.
GAUSSIAN_ROWS: Tuple[Row, ...] = (
    Row(("--variant",), ("--variant", "context-transition-hmm"), "variant", "context-transition-hmm"),
    Row(("--obs-type",), ("--obs-type", "categorical"), "obs_type", "categorical"),
    Row(("--n-states",), ("--n-states", "5"), "n_states", 5),
    Row(("--obs-dim",), ("--obs-dim", "7"), "obs_dim", 7),
    Row(("--encoder",), ("--encoder", "gru"), "encoder", "gru"),
    Row(("--hidden-dim",), ("--hidden-dim", "24"), "hidden_dim", 24),
    Row(("--transition-parameterization",), ("--transition-parameterization", "square_root"),
        "transition_parameterization", "square_root"),
    Row(("--seq-len",), ("--seq-len", "41"), "seq_len", 41),
    Row(("--min-seq-len",), ("--min-seq-len", "17"), "min_seq_len", 17),
    Row(("--num-train",), ("--num-train", "333"), "num_train", 333),
    Row(("--num-val",), ("--num-val", "44"), "num_val", 44),
    Row(("--num-test",), ("--num-test", "55"), "num_test", 55),
    Row(("--separation",), ("--separation", "2.75"), "separation", 2.75),
    Row(("--stay-prob",), ("--stay-prob", "0.85"), "stay_prob", 0.85),
    Row(("--epochs",), ("--epochs", "9"), "epochs", 9),
    Row(("--batch-size",), ("--batch-size", "21"), "batch_size", 21),
    Row(("--learning-rate",), ("--learning-rate", "0.0125"), "learning_rate", 0.0125),
    Row(("--gradient-clip-norm",), ("--gradient-clip-norm", "0.625"), "gradient_clip_norm", 0.625),
    Row(("--patience",), ("--patience", "6"), "patience", 6),
    Row(("--seed",), ("--seed", "1234"), "seed", 1234),
    Row(("--viz-frequency",), ("--viz-frequency", "23"), "viz_frequency", 23),
    Row(("--output-dir",), ("--output-dir", "/probe/nhmm-output-dir"), "output_dir",
        "/probe/nhmm-output-dir"),
    Row(("--experiment-name",), ("--experiment-name", "probe-experiment-name"),
        "experiment_name", "probe-experiment-name"),
    # Not a `field` row: consumed once in main() by setup_gpu(gpu_id=args.gpu).
    # This row proves parsing only; test_gpu_flag_reaches_setup_gpu proves the call.
    Row(("--gpu",), ("--gpu", "3"), namespace_dest="gpu", expected=3),
)
CATEGORICAL_ROWS: Tuple[Row, ...] = (
    Row(("--vocab-size",), ("--vocab-size", "13"), "vocab_size", 13),
)
# 2.0 is the one radius the default clip allows; unset is None, so the probe still
# differs from the default. The wired categorical run drives an off-default radius.
SQUARE_ROOT_ROWS: Tuple[Row, ...] = (
    Row(("--transition-coordinate-radius",), ("--transition-coordinate-radius", "2.0"),
        "transition_coordinate_radius", 2.0),
)
IO_HMM_ROWS: Tuple[Row, ...] = (
    # Not a `field` row: parse_arguments() refuses --variant io-hmm without this flag, so
    # the row cannot be driven with its fragment removed. This row proves parsing only;
    # the "--input-dim" wired checks prove it reaches the data and the model.
    Row(("--input-dim",), ("--input-dim", "19"), namespace_dest="input_dim", expected=19),
)
NHMM_ROWS: Tuple[Row, ...] = GAUSSIAN_ROWS + CATEGORICAL_ROWS + SQUARE_ROOT_ROWS + IO_HMM_ROWS

NHMM_TRAINER = Contract(
    name="train.neural_hmm.train_neural_hmm",
    build_parser=lambda monkeypatch: train_nhmm._build_parser(),
    build_config=lambda monkeypatch: train_nhmm.parse_arguments(),
    modes=(
        Mode(id="gaussian", required_argv=(), rows=GAUSSIAN_ROWS),
        Mode(id="categorical", required_argv=("--obs-type", "categorical"), rows=CATEGORICAL_ROWS),
        Mode(id="square_root", required_argv=("--transition-parameterization", "square_root"),
             rows=SQUARE_ROOT_ROWS),
        Mode(id="io_hmm", required_argv=("--variant", "io-hmm"), rows=IO_HMM_ROWS),
    ),
)

CONTRACTS: Tuple[Contract, ...] = (NHMM_TRAINER,)

_CASES, _IDS = cases(CONTRACTS)


# ---------------------------------------------------------------------
# flag -> config (argparse Namespace)
# ---------------------------------------------------------------------


@pytest.mark.parametrize("contract,mode,row", _CASES, ids=_IDS)
def test_flag_reaches_its_config_field(monkeypatch, contract, mode, row) -> None:
    """A flag that parses and arrives nowhere is the silent no-op this guards."""
    assert_row_reaches_config(monkeypatch, contract, mode, row)


@pytest.mark.parametrize("contract,mode,row", _CASES, ids=_IDS)
def test_probe_value_differs_from_the_default(monkeypatch, contract, mode, row) -> None:
    """Trap 1: without this, every row above could pass vacuously."""
    assert_row_value_is_not_the_default(monkeypatch, contract, mode, row)


def test_probe_values_are_mutually_distinct() -> None:
    """Trap 3: two rows sharing a value would hide a cross-wired forward."""
    values = [repr(row.expected) for row in NHMM_ROWS]
    assert len(values) == len(set(values)), sorted(values)


@pytest.mark.parametrize("contract", CONTRACTS, ids=[c.name for c in CONTRACTS])
def test_every_declared_flag_has_a_contract_row(monkeypatch, contract) -> None:
    """A flag added without a row fails here. The count is the parser's, not pasted."""
    declared = declared_option_strings(contract.build_parser(monkeypatch))
    covered = contract.covered_flags
    assert declared == covered, (
        f"{contract.name}: flags with no contract row "
        f"{sorted(declared - covered)}; rows for flags the parser no longer "
        f"declares {sorted(covered - declared)}"
    )
    assert len(NHMM_ROWS) == len(declared), "a flag has two rows"


# ---------------------------------------------------------------------
# --gpu: forwarding needs main(), not just the parser
# ---------------------------------------------------------------------


class _SetupGpuProbe(Exception):
    """Raised by the sentinel so ``main()`` stops at its second statement."""


def test_gpu_flag_reaches_setup_gpu(monkeypatch, tmp_path) -> None:
    """``--gpu 3`` must reach ``setup_gpu(gpu_id=3)`` inside ``main()``, before any write."""
    calls = []

    def _sentinel(*args, **kwargs):
        calls.append((args, kwargs))
        raise _SetupGpuProbe

    monkeypatch.setattr(train_nhmm, "setup_gpu", _sentinel)
    argv = ["--gpu", "3", "--output-dir", str(tmp_path), "--experiment-name", "gpu_probe",
            "--num-train", "8", "--num-val", "4", "--num-test", "4", "--seq-len", "5",
            "--min-seq-len", "2", "--epochs", "1"]
    try:
        train_nhmm.main(argv)
    except _SetupGpuProbe:
        pass

    assert calls == [((), {"gpu_id": 3})], (
        f"--gpu 3 did not reach setup_gpu(gpu_id=3): recorded calls={calls!r}"
    )
    assert not (tmp_path / "gpu_probe").exists(), "setup_gpu ran after the run directory was made"


# ---------------------------------------------------------------------
# an ignored data flag is refused when given, and recorded as null when not
# ---------------------------------------------------------------------

#: (argv, the refused flag). Each refused value is the flag's DEFAULT, so only "was
#: it given" can tell these apart from a run that does not mention the flag; the
#: ``=value`` and abbreviated spellings resolve to the same destination.
IGNORED_FLAGS: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("--vocab-size", "8"), "--vocab-size"),
    (("--vocab-size=8",), "--vocab-size"),
    (("--vocab", "8"), "--vocab-size"),
    (("--obs-type", "categorical", "--obs-dim", "2"), "--obs-dim"),
    (("--obs-type", "categorical", "--separation", "4.0"), "--separation"),
)


@pytest.mark.parametrize("argv,flag", IGNORED_FLAGS, ids=[" ".join(a) for a, _ in IGNORED_FLAGS])
def test_an_ignored_data_flag_is_refused_before_anything_is_written(tmp_path, capsys, argv, flag) -> None:
    # tiny sizes, so that a missing refusal fails in seconds instead of training a default run
    tiny = ("--num-train", "8", "--num-val", "4", "--num-test", "4", "--seq-len", "5",
            "--min-seq-len", "2", "--epochs", "1")
    with pytest.raises(SystemExit) as exit_info:
        train_nhmm.main([*argv, *tiny, "--output-dir", str(tmp_path), "--experiment-name", "ignored"])
    assert exit_info.value.code == 2
    assert f"{flag} would be ignored" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("n_states", ["1", "0"])
@pytest.mark.parametrize("obs_type", ["gaussian", "categorical"])
@pytest.mark.parametrize("variant", sorted(train_nhmm.NeuralHMM.MODEL_VARIANTS))
def test_fewer_than_two_states_is_refused_before_anything_is_written(tmp_path, capsys, variant, obs_type,
                                                                     n_states) -> None:
    """D-029: ``--n-states`` below 2 exits 2 at parse time for every preset, before any
    GPU, data or model work and before the run directory exists, with the model's reason
    (an HMM needs two states). The model refuses it too, but only after setup."""
    tiny = ("--num-train", "8", "--num-val", "4", "--num-test", "4", "--seq-len", "5",
            "--min-seq-len", "2", "--epochs", "1")
    with pytest.raises(SystemExit) as exit_info:
        train_nhmm.main(["--variant", variant, "--obs-type", obs_type, "--n-states", n_states, *tiny,
                         "--output-dir", str(tmp_path), "--experiment-name", "one_state"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert f"--n-states must be >= 2, got {n_states}" in err and "at least two states" in err, err
    assert list(tmp_path.iterdir()) == []
    needed = ("--input-dim", "2") if variant == "io-hmm" else ()
    assert train_nhmm.parse_arguments(["--variant", variant, "--obs-type", obs_type, "--n-states", "2", *needed]).n_states == 2


@pytest.mark.parametrize("argv,nulls", [
    ((), {"vocab_size"}),
    (("--obs-type", "categorical"), {"obs_dim", "separation"}),
])
def test_an_unread_data_flag_that_is_not_given_is_none(argv, nulls) -> None:
    """Exactly the unread data flags are ``None``; every other flag keeps its default."""
    args = vars(train_nhmm.parse_arguments(list(argv)))
    defaults = {action.dest: action.default for action in train_nhmm._build_parser()._actions}
    assert {dest for dest, value in args.items() if value is None and defaults[dest] is not None} == nulls


# ---------------------------------------------------------------------
# the transition flags: refused at parse time, before any run directory
# ---------------------------------------------------------------------

_SQUARE_ROOT = ("--transition-parameterization", "square_root")
_INPUT_DEPENDENT = sorted(name for name, preset in train_nhmm.NeuralHMM.MODEL_VARIANTS.items()
                          if preset["transition"] == "input_dependent")
_STATIC = sorted(set(train_nhmm.NeuralHMM.MODEL_VARIANTS) - set(_INPUT_DEPENDENT))


def _preset_argv(variant: str) -> Tuple[str, ...]:
    return ("--variant", variant, *(("--input-dim", "2") if variant == "io-hmm" else ()))


#: (argv, fragments the error message must hold). The radius 2.0 rows give the value the
#: model would use anyway, so only "was it given" refuses them.
TRANSITION_REFUSALS: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (("--transition-coordinate-radius", "2.0"),
     ("--transition-coordinate-radius would be ignored", "--transition-parameterization square_root")),
    (("--transition-parameterization", "softmax", "--transition-coordinate-radius", "1.5",
      "--gradient-clip-norm", "0"),
     ("--transition-coordinate-radius would be ignored", "--transition-parameterization softmax")),
    *(((*_preset_argv(variant), *_SQUARE_ROOT),
       ("--transition-parameterization square_root needs a preset with static", f"--variant {variant}"))
      for variant in _INPUT_DEPENDENT),
    ((*_SQUARE_ROOT, "--transition-coordinate-radius", "1.5"),
     ("--transition-coordinate-radius 1.5 needs --gradient-clip-norm 0",)),
    ((*_SQUARE_ROOT, "--transition-coordinate-radius", "3.0", "--gradient-clip-norm", "0.25"),
     ("--transition-coordinate-radius 3.0 needs --gradient-clip-norm 0", "got --gradient-clip-norm 0.25")),
    # One ulp above the default: rounded to fewer digits the message would name radius 2,
    # the one value that is allowed with the clip on.
    ((*_SQUARE_ROOT, "--transition-coordinate-radius", "2.0000000000000004"),
     ("--transition-coordinate-radius 2.0000000000000004 needs --gradient-clip-norm 0",)),
    *(((*_SQUARE_ROOT, "--gradient-clip-norm", "0", "--transition-coordinate-radius", value),
       ("--transition-coordinate-radius must be finite and > 0",))
      for value in ("0", "-1", "nan", "inf")),
    *((("--gradient-clip-norm", value), ("--gradient-clip-norm must be finite and >= 0 (0 means no clip)",))
      for value in ("-0.5", "nan", "inf")),
)


def test_the_input_dependent_presets_are_the_two_the_refusal_is_about() -> None:
    """The refusal rows are generated from the presets; an empty list would test nothing."""
    assert _INPUT_DEPENDENT == ["context-transition-hmm", "io-hmm"]


@pytest.mark.parametrize("argv,fragments", TRANSITION_REFUSALS,
                         ids=[" ".join(a) for a, _ in TRANSITION_REFUSALS])
def test_a_transition_flag_is_refused_before_anything_is_written(tmp_path, capsys, argv, fragments) -> None:
    tiny = ("--num-train", "8", "--num-val", "4", "--num-test", "4", "--seq-len", "5",
            "--min-seq-len", "2", "--epochs", "1")
    with pytest.raises(SystemExit) as exit_info:
        train_nhmm.main([*argv, *tiny, "--output-dir", str(tmp_path), "--experiment-name", "refused"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    for fragment in fragments:
        assert fragment in err, err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("argv", [
    *((*_preset_argv(variant), *_SQUARE_ROOT) for variant in _STATIC),
    (*_SQUARE_ROOT, "--transition-coordinate-radius", "2"),
    (*_SQUARE_ROOT, "--transition-coordinate-radius", "1.5", "--gradient-clip-norm", "0"),
    ("--gradient-clip-norm", "0"),
], ids=" ".join)
def test_a_valid_transition_or_clip_configuration_parses(argv) -> None:
    """The other side of the refusals: they do not catch the configurations next to them."""
    train_nhmm.parse_arguments(list(argv))


# ---------------------------------------------------------------------
# Namespace -> callee: two real runs with every flag off its default
# ---------------------------------------------------------------------

#: Every data, model and optimization flag off its default. A gaussian run with an
#: encoder the override can replace (context-transition-hmm: conv -> transformer, the one encoder that
#: reads --seq-len as its position table), and a categorical run for the two flags only
#: a categorical run reads (--obs-type, --vocab-size), whose conv encoder must NOT be
#: handed max_seq_len (the model refuses an unread non-default argument, D-025).
WIRED_RUNS: Dict[str, Tuple[str, ...]] = {
    "gaussian": (
        "--variant", "context-transition-hmm", "--encoder", "transformer", "--n-states", "3", "--obs-dim", "3",
        "--hidden-dim", "12", "--seq-len", "7", "--min-seq-len", "3", "--num-train", "13",
        "--num-val", "5", "--num-test", "6", "--separation", "2.5", "--stay-prob", "0.75",
        "--epochs", "2", "--batch-size", "7", "--learning-rate", "0.004",
        "--gradient-clip-norm", "0.5", "--patience", "4", "--seed", "7", "--viz-frequency", "1",
    ),
    "categorical": (
        "--variant", "autoregressive-neural-hmm", "--encoder", "conv", "--obs-type", "categorical",
        "--n-states", "2", "--vocab-size", "11", "--hidden-dim", "8", "--seq-len", "6",
        "--min-seq-len", "2", "--num-train", "9", "--num-val", "3", "--num-test", "4",
        "--epochs", "1", "--batch-size", "5", "--gradient-clip-norm", "0",
        "--transition-parameterization", "square_root", "--transition-coordinate-radius", "1.5",
    ),
    "exogenous": (
        "--variant", "io-hmm", "--input-dim", "5", "--n-states", "2", "--hidden-dim", "8", "--seq-len", "6",
        "--min-seq-len", "2", "--num-train", "9", "--num-val", "3", "--num-test", "4",
        "--epochs", "1", "--batch-size", "5",
    ),
}


@pytest.fixture(scope="module")
def wired(tmp_path_factory) -> Dict[str, Dict]:
    """What each callee received in each run of :data:`WIRED_RUNS`.

    Every wrapper records its arguments and calls the real thing, so each run is a
    complete run whose files are written into a temporary directory.
    """
    base = tmp_path_factory.mktemp("nhmm_wired")
    real_splits, real_create = train_nhmm.sample_splits, train_nhmm.create_neural_hmm
    real_optimizer, real_seeds, real_fit = (
        train_nhmm.optimizer_builder, train_nhmm.set_seeds, keras.Model.fit)
    seen: Dict[str, Dict] = {}
    for name, argv in WIRED_RUNS.items():
        record: Dict[str, list] = {
            key: [] for key in ("splits", "create", "built", "optimizer", "seeds", "fit")}

        def _splits(sizes, seed, **kwargs):
            record["splits"].append({"sizes": dict(sizes), "seed": seed, **kwargs})
            return real_splits(sizes, seed, **kwargs)

        def _create(variant, **kwargs):
            record["create"].append({"variant": variant, **kwargs})
            record["built"].append(real_create(variant, **kwargs))
            return record["built"][-1]

        def _optimizer(config, learning_rate):
            record["optimizer"].append((dict(config), learning_rate))
            return real_optimizer(config, learning_rate)

        def _seeds(seed):
            record["seeds"].append(seed)
            return real_seeds(seed)

        def _fit(self, x=None, y=None, **kwargs):
            stopping = [c for c in kwargs["callbacks"] if isinstance(c, keras.callbacks.EarlyStopping)]
            record["fit"].append({
                "rows": len(x["obs"]), "val_rows": len(kwargs["validation_data"][0]["obs"]),
                "epochs": kwargs["epochs"], "batch_size": kwargs["batch_size"],
                "patience": [c.patience for c in stopping],
                "learning_rate": float(keras.ops.convert_to_numpy(self.optimizer.learning_rate)),
                "global_clipnorm": self.optimizer.global_clipnorm,
            })
            return real_fit(self, x, y, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(train_nhmm, "sample_splits", _splits)
            patch.setattr(train_nhmm, "create_neural_hmm", _create)
            patch.setattr(train_nhmm, "optimizer_builder", _optimizer)
            patch.setattr(train_nhmm, "set_seeds", _seeds)
            patch.setattr(keras.Model, "fit", _fit)
            assert train_nhmm.main([*argv, "--output-dir", str(base), "--experiment-name", name]) == 0
        record["run_dir"] = base / name
        seen[name] = record
    return seen


def _only(calls: list):
    assert len(calls) == 1, f"expected one call, got {len(calls)}: {calls!r}"
    return calls[0]


def _snapshot_record(run: Dict):
    """The frequency ``figures.json`` records and the epochs it holds frames of."""
    record = json.loads((run["run_dir"] / "visualizations" / "figures.json").read_text())
    epochs = sorted(value["epoch"] for name, value in record["numbers"].items() if name.startswith("per_epoch/"))
    return record["settings"]["viz_frequency"], epochs


#: check -> (what the callee received, what the CLI asked for).
WIRED_CHECKS = {
    "--variant": lambda s: (_only(s["gaussian"]["create"]).get("variant", "<not passed>"), "context-transition-hmm"),
    "--encoder": lambda s: (_only(s["gaussian"]["create"]).get("encoder_type", "<not passed>"), "transformer"),
    "--input-dim (data)": lambda s: (_only(s["exogenous"]["splits"]).get("input_dim", "<not passed>"), 5),
    "--input-dim (model)": lambda s: (_only(s["exogenous"]["create"]).get("input_dim", "<not passed>"), 5),
    "--n-states (data)": lambda s: (_only(s["gaussian"]["splits"]).get("n_states", "<not passed>"), 3),
    "--n-states (model)": lambda s: (_only(s["gaussian"]["create"]).get("n_states", "<not passed>"), 3),
    "--obs-dim (data)": lambda s: (_only(s["gaussian"]["splits"]).get("obs_dim", "<not passed>"), 3),
    "--obs-dim (model)": lambda s: (_only(s["gaussian"]["create"]).get("obs_dim", "<not passed>"), 3),
    "--hidden-dim": lambda s: (_only(s["gaussian"]["create"]).get("hidden_dim", "<not passed>"), 12),
    "--seq-len (data)": lambda s: (_only(s["gaussian"]["splits"]).get("seq_len", "<not passed>"), 7),
    "--seq-len (model position table)": lambda s: (_only(s["gaussian"]["create"]).get("max_seq_len", "<not passed>"), 7),
    "--seq-len (not handed to a conv encoder)": lambda s: (
        _only(s["categorical"]["create"]).get("max_seq_len", "<not passed>"), "<not passed>"),
    "--min-seq-len": lambda s: (_only(s["gaussian"]["splits"]).get("min_seq_len", "<not passed>"), 3),
    "--num-train/--num-val/--num-test": lambda s: (
        _only(s["gaussian"]["splits"]).get("sizes", "<not passed>"), {"train": 13, "val": 5, "test": 6}),
    "--num-train (fit rows)": lambda s: (_only(s["gaussian"]["fit"])["rows"], 13),
    "--num-val (validation rows)": lambda s: (_only(s["gaussian"]["fit"])["val_rows"], 5),
    "--separation": lambda s: (_only(s["gaussian"]["splits"]).get("separation", "<not passed>"), 2.5),
    "--stay-prob": lambda s: (_only(s["gaussian"]["splits"]).get("stay_prob", "<not passed>"), 0.75),
    "--epochs": lambda s: (_only(s["gaussian"]["fit"])["epochs"], 2),
    "--batch-size": lambda s: (_only(s["gaussian"]["fit"])["batch_size"], 7),
    "--learning-rate (builder)": lambda s: (_only(s["gaussian"]["optimizer"])[1], 0.004),
    "--learning-rate (the optimizer fit uses)": lambda s: (
        _only(s["gaussian"]["fit"])["learning_rate"], pytest.approx(0.004)),
    "--gradient-clip-norm (builder)": lambda s: (
        _only(s["gaussian"]["optimizer"])[0]["gradient_clipping_by_norm"], 0.5),
    "--gradient-clip-norm (the optimizer fit uses)": lambda s: (
        _only(s["gaussian"]["fit"])["global_clipnorm"], 0.5),
    "--gradient-clip-norm (0, builder)": lambda s: (
        _only(s["categorical"]["optimizer"])[0]["gradient_clipping_by_norm"], None),
    "--gradient-clip-norm (0, the optimizer fit uses)": lambda s: (
        _only(s["categorical"]["fit"])["global_clipnorm"], None),
    "--transition-parameterization (the built transition)": lambda s: (
        _only(s["categorical"]["built"]).transition.parameterization, "square_root"),
    "--transition-coordinate-radius (the built transition)": lambda s: (
        _only(s["categorical"]["built"]).transition.coordinate_radius, 1.5),
    "--patience": lambda s: (_only(s["gaussian"]["fit"])["patience"], [4]),
    "--viz-frequency": lambda s: (_snapshot_record(s["gaussian"]), (1, [1, 2])),
    "--seed (data)": lambda s: (_only(s["gaussian"]["splits"]).get("seed", "<not passed>"), 7),
    "--seed (model init)": lambda s: (s["gaussian"]["seeds"], [7]),
    "--obs-type (data)": lambda s: (_only(s["categorical"]["splits"]).get("obs_type", "<not passed>"), "categorical"),
    "--obs-type (model)": lambda s: (_only(s["categorical"]["create"]).get("obs_type", "<not passed>"), "categorical"),
    "--vocab-size (data)": lambda s: (_only(s["categorical"]["splits"]).get("vocab_size", "<not passed>"), 11),
    "--vocab-size (model)": lambda s: (_only(s["categorical"]["create"]).get("vocab_size", "<not passed>"), 11),
    "--output-dir/--experiment-name": lambda s: (
        all((s[name]["run_dir"] / "results_summary.json").is_file() for name in WIRED_RUNS), True),
}


def test_config_json_records_the_unread_data_flags_as_null(wired) -> None:
    """The real runs' ``config.json``: ``null`` where the data does not read the flag."""
    gaussian = json.loads((wired["gaussian"]["run_dir"] / "config.json").read_text())
    categorical = json.loads((wired["categorical"]["run_dir"] / "config.json").read_text())
    assert gaussian["vocab_size"] is None
    assert (gaussian["obs_dim"], gaussian["separation"], gaussian["stay_prob"]) == (3, 2.5, 0.75)
    assert categorical["obs_dim"] is None and categorical["separation"] is None
    assert (categorical["vocab_size"], categorical["stay_prob"]) == (11, 0.9)


@pytest.mark.parametrize("check", sorted(WIRED_CHECKS))
def test_a_non_default_flag_reaches_what_it_controls(wired, check) -> None:
    received, asked = WIRED_CHECKS[check](wired)
    assert received == asked, f"{check}: the callee received {received!r}, the CLI asked {asked!r}"


def test_the_wired_probe_values_all_differ_from_the_defaults() -> None:
    """Otherwise a flag that is never forwarded would still 'arrive'."""
    default = vars(train_nhmm.parse_arguments([]))
    for name, argv in WIRED_RUNS.items():
        probe = vars(train_nhmm.parse_arguments(list(argv)))
        set_here = {flag.lstrip("-").replace("-", "_") for flag in argv if flag.startswith("--")}
        same = sorted(key for key in set_here if probe[key] == default[key])
        assert same == [], f"{name}: flags probed at their default value: {same}"


def test_every_data_model_and_optimization_flag_is_wired() -> None:
    """Every flag of the parser is covered by a wired check, a --gpu test or the run dir."""
    flags = declared_option_strings(train_nhmm._build_parser()) - {"--gpu"}
    checked = {part.split(" ")[0] for check in WIRED_CHECKS for part in check.split("/")}
    checked = {flag if flag.startswith("--") else f"--{flag}" for flag in checked}
    assert flags <= checked, f"flags with no wired check: {sorted(flags - checked)}"
