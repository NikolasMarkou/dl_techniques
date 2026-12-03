"""Every ``python -m train time_series_forecasting ...``, ``language_model_pretraining ...`` and ``text_classification ...`` command a
document prints is a command the CLI accepts (D-046; the text commands are plan 7806a290 steps 7 and 13: before them this guard read the
forecasting commands by name, and a misspelled key in a language command passed).

The first two commands of the forecasting section of ``src/train/README.md`` exited 2 with ``Missing required key 'data'`` and no test
ran them. This test reads the documents, takes every such command line (a backslash continuation joined, a shell comment dropped,
the quoting as a shell reads it) and runs it through ``train.api.cli.main`` in this process up to the run directory: the one place
the pre-claim path ends is ``train.api.trainer.open_run``, which is replaced by a function that raises a sentinel, so a command that
PASSES validation reaches the sentinel, a command the CLI refuses returns 2, and nothing is ever claimed or trained.

Pass means: the command returned 0 (the bare command is the help) or reached the sentinel. A command a document broke (a missing
``data.format=builtin``, a key that does not exist) returns 2 and fails by name. The csv the csv command names is written into
``tmp_path`` (the working directory of the test) with enough rows for the recipe's batch.

A command with ``init=<dir>`` names the ``out`` of an earlier documented command (the README trains the source first). Its
source is a stand-in run written in ``tmp_path`` from that earlier command: the forecast record of its model at its lookback and
horizon (the recipe's when it names none), or the language or classification record of its model at its ``data.seq_len`` and ``data.tokenizer``, its
``config.json`` and a placeholder archive, which the pre-claim path hashes and never loads; the ``init`` value is replaced by that
directory. An ``init`` that names no documented ``out`` fails by name: the example ``init=results/tirex_168`` named a run no command
trained and exited 2 on every checkout (the 4g README).

A text command needs two things a fresh checkout lacks: the TFDS reviews and the pinned tokenizer files. The test stands in for both
(see the anchor in the claim test), so it passes on any machine and still names the tokenizer the check was asked for.

A ``beit_tokenizer`` command and a ``pretrain`` command that reads a tokenizer run (``model_args.tokenizer_checkpoint=``) are run the same way
(plan fa94f59c step 9). Each tokenizer run a command names, as ``init=<out>`` or as ``tokenizer_checkpoint=<out>/best_model.keras``, is the ``out`` of a
documented ``beit_tokenizer`` command, whose stand-in is the record the task writes for that very command and an EMPTY archive: both checks
before the claim read the record only. A path no documented command trains, or a file other than ``best_model.keras`` (the file the verdict of the
run describes), fails by name.

An ``object_detection`` command (plan d5e5ea4c step 9) needs the COCO directory and the cache a run reads, which a fresh checkout lacks and the real ones are
gigabytes: the test writes the tiny COCO-layout world of ``_detection_world`` and builds ITS cache with the task's own ``build_cache`` (once for the module), and
replaces exactly the five keys that name the data (``data.root``, ``data.cache_dir``, the two counts and ``transform_args.image_size``); every other key of the
documented command goes through the real parser, the real resolver and the real pre-claim checks (the margin row, the recipe, the size rule, the cache check, the
``init`` source). The ``init`` source of a documented command is the record the task writes for the documented command that trains it, on the same world, and a
placeholder archive.

A command with ``config=<file>`` (plan 0cf2bb0d step 7: the 22 run configs under ``src/train/configs/<task>/``) is NOT run by the cases above, which
read the commands that carry only ``key=value`` tokens; the run-config cases at the end of this file take it: the set of config files equals the set
of config files the documents cite (each cited under the task its directory names), every cited command passes the CLI up to the claim with ``out`` in
``tmp_path`` (the data a fresh checkout lacks is stood in for, the TFDS records and the ImageNet tree by a recorder of the check, the COCO tree by the
tiny COCO world, MegaDepth by the data library's synthetic tree and the DINOv2 file by a placeholder), and the JSON twin of one config loads to the
identical mapping. PyYAML (the optional ``train`` extra) is needed to read a config; without it these cases FAIL with the loader's refusal, they do not skip.
"""

import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import pytest

from train.api import cli, data_args, predictor, registry, segmentation_args, trainer
from train.api import text_models
from train.api.config import load_yaml_mapping, validate
from train.api.tasks.beit_tokenizer import BeitTokenizerConfig, BeitTokenizerTrainer
from train.api.tasks.dino import DinoConfig, DinoTrainer
from train.api.tasks.object_detection import ObjectDetectionConfig, ObjectDetectionTrainer
from train.api.tasks.time_series_forecasting import TimeSeriesForecastingConfig
from train.api.text_args import CLASS_NAMES
from train.api.forecast_models import HORIZON, LOOKBACK
from train.api.text_tokenizer import tokenizer_spec

from . import _detection_world as W
from ._forecast_fixtures import world, write_series_csv  # noqa: F401  (``world`` is a fixture)
from .test_the_front_door_imports_no_legacy_trainer import MOVED_DIRS, moved_twin

ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS = [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "src" / "train" / "README.md", ROOT / "src" / "train" / "AGENTS.md"]
# DECISION plan-2026-12-02T123554-0cf2bb0d/D-032
# The rewritten per-model READMEs of a batch join DOCUMENTS as their batch deletes the scripts they used to document: their config commands are then run up to the
# claim like every other documented command. Do NOT leave a rewritten README out "because src/train/README.md cites the same config": a command that only the per-model
# README prints is unrun, and the set test (every config cited, every cited config existing) holds either way.
MODELS = ROOT / "src" / "train" / "models"  # plan 3567d959: the 18 per-model READMEs sit at src/train/models/<name>/README.md, flat (the seven forecasting ones too)
DOCUMENTS += [MODELS / name / "README.md" for name in ("convunext", "accunet", "convnext", "cliffordnet")]  # the last two: plan 0cf2bb0d step 9
DOCUMENTS += [MODELS / "depth_anything" / "README.md"]  # plan 0cf2bb0d step 11: the one per-model README of the depth, forecasting and detection batch
# Every replaced trainer directory keeps a README that explains training through the run config, and each one is a DOCUMENT: its commands are run up to the claim
# like every other documented command. Do NOT leave one out because ``src/train/README.md`` prints the same config: a command only the per-model README prints is unrun.
DOCUMENTS += [MODELS / name / "README.md" for name in ("vit", "resnet", "beit", "energy_transformer", "dino", "yolo12")]
DOCUMENTS += [MODELS / name / "README.md" for name in ("nbeats", "prism", "xlstm", "ets", "tirex", "timestral", "mdn")]
#: The commands of the segmentation trainers plan 0cf2bb0d deleted: no document prints one.
DELETED_SEGMENTATION_COMMANDS = ("python -m train.convunext.train_convunext_segmentation", "python -m train.accunet.train_accunet")  # plan 0cf2bb0d
# DECISION plan-2026-12-02T123554-0cf2bb0d/D-038
# The classification batch (plan 0cf2bb0d) adds its deleted commands to a SECOND tuple and its own test, matched at a word boundary: ``python -m train.convnext.train_convnext_v2`` (plan 0cf2bb0d) is a prefix of the
# command of the RETAINED MAE script (``train_convnext_v2_mae``), which a README may print. Do NOT merge the tuple into DELETED_SEGMENTATION_COMMANDS and do NOT test by plain substring.
#: The commands of the classification trainers plan 0cf2bb0d step 9 deleted (the vit, resnet, convnext and cliffordnet scripts and the stochastic-mode driver): no document prints one.
DELETED_CLASSIFICATION_COMMANDS = (
    "python -m train.vit.train_vit", "python -m train.resnet.train_resnet",  # plan 0cf2bb0d
    "python -m train.convnext.train_convnext_v1", "python -m train.convnext.train_convnext_v2",  # plan 0cf2bb0d
    "python -m train.convnext.run_stochastic_comparison", "python -m train.cliffordnet.train_cliffordnet",  # plan 0cf2bb0d
)  # plan 0cf2bb0d
# DECISION plan-2026-12-02T123554-0cf2bb0d/D-041
# The self-supervised batch (plan 0cf2bb0d step 10) adds its six deleted commands to a THIRD tuple and its own test, matched at a word boundary like D-038's. The retained
# ``python -m train.graph_energy_transformer.train_classification`` does not contain the deleted Energy Transformer command (the ``graph_`` sits between ``train.`` and
# ``energy_``), so the match never needs to exempt it. Do NOT fold this tuple into the two above and do NOT match by plain substring.
#: The commands of the BEiT, Energy Transformer and DINO trainers plan 0cf2bb0d step 10 deleted: no document prints one.
DELETED_SELF_SUPERVISED_COMMANDS = (
    "python -m train.beit.train_classification", "python -m train.beit.train_mim", "python -m train.beit.train_tokenizer",  # plan 0cf2bb0d
    "python -m train.energy_transformer.train_classification", "python -m train.energy_transformer.train_masked_completion",  # plan 0cf2bb0d
    "python -m train.dino.train_dino",  # plan 0cf2bb0d
)  # plan 0cf2bb0d
# DECISION plan-2026-12-02T123554-0cf2bb0d/D-050
# The depth, forecasting and detection batch (plan 0cf2bb0d step 11) adds its commands to a FOURTH tuple and its own test, matched at a word boundary like D-038's and D-041's.
# The RETAINED ``python -m train.time_series.adaptive_ema.export``, ``python -m train.time_series.deepar.export``, ``train_adaptive_ema``, ``train_deepar`` and
# ``python -m train.models.yolo12.train_multitask`` are not matches of any entry (each entry names its own family), and the older whole-prefix assert on the ``python -m`` prefix of the YOLOv12
# directory (old and moved form, both built from ``MOVED_DIRS``) in the detection vacuity test stays. Do NOT fold this tuple into the three above and do NOT match by plain substring.
#: The commands of the depth, forecasting and detection scripts plan 0cf2bb0d step 11 deleted (the trainers, and the six ``export.py`` that ``python -m train export`` replaces): no document prints one.
DELETED_DEPTH_FORECAST_DETECTION_COMMANDS = (
    "python -m train.depth_anything.train_depth_anything", "python -m train.yolo12.train_coco",  # plan 0cf2bb0d
    "python -m train.time_series.nbeats.train_nbeats", "python -m train.time_series.prism.train_prism",  # plan 0cf2bb0d
    "python -m train.time_series.xlstm.train_xlstm", "python -m train.time_series.ets.train_ets",  # plan 0cf2bb0d
    "python -m train.time_series.tirex.train_tirex", "python -m train.time_series.timestral.train_timestral",  # plan 0cf2bb0d
    "python -m train.time_series.mdn.train_mdn",  # plan 0cf2bb0d
    "python -m train.time_series.nbeats.export", "python -m train.time_series.prism.export", "python -m train.time_series.xlstm.export",  # plan 0cf2bb0d
    "python -m train.time_series.ets.export", "python -m train.time_series.tirex.export", "python -m train.time_series.mdn.export",  # plan 0cf2bb0d
)  # plan 0cf2bb0d


def with_twins(commands: Tuple[str, ...]) -> List[str]:
    """The deleted commands and the same commands at the moved directories (plan 3567d959), the latter built here: a literal twin string would itself be a citation."""
    return [*commands, *(moved_twin(command) for command in commands)]


FORECASTING, LANGUAGE, CLASSIFICATION = "time_series_forecasting", "language_model_pretraining", "text_classification"
TOKENIZER, PRETRAIN = "beit_tokenizer", "pretrain"
DINO, CLASSIFIER = "dino", "image_classification"
#: The recipe's 128 batch needs 21,600 rows of a csv at the default window; the csv the README names is written at this length.
CSV_ROWS = 25_000
OUT, INIT = re.compile(r"(?:^|\s)out=(\S+)"), re.compile(r"(?:^|\s)init=(\S+)")
CONFIG = re.compile(r"(?:^|\s)config=(\S+)")
CHECKPOINT = re.compile(r"(?:^|\s)model_args\.tokenizer_checkpoint=(\S+)")


class Claimed(Exception):
    """Raised where the run directory would be claimed: validation is over."""


def commands(text: str, task: str = FORECASTING) -> List[str]:
    """The argument text after ``<task>`` of every command line in ``text``."""
    joined = re.sub(r"\\\n\s*", " ", text)
    pattern = re.compile(rf"python -m train {task}\b([^`\n]*)")
    return [m.group(1).split(" #")[0].strip() for line in joined.splitlines() for m in pattern.finditer(line)]


def source_name(document: Path) -> str:
    return document.name if document.parent == ROOT else f"{document.parent.name}/{document.name}"


def documented(task: str = FORECASTING) -> List[Tuple[str, str]]:
    """The documented commands of ``task`` that carry no ``config=`` (those are the run-config cases, below)."""
    return [(source_name(document), tail) for document in DOCUMENTS if document.is_file()
            for tail in commands(document.read_text(), task) if not CONFIG.search(tail)]


FOUND = documented()
FOUND_LANGUAGE = documented(LANGUAGE)
FOUND_CLASSIFICATION = documented(CLASSIFICATION)
FOUND_TEXT = [(LANGUAGE, source, tail) for source, tail in FOUND_LANGUAGE] + [(CLASSIFICATION, source, tail) for source, tail in FOUND_CLASSIFICATION]
FOUND_TOKENIZER = documented(TOKENIZER)
#: The ``pretrain`` commands that read a tokenizer run (the others, and the sentences that say a pretrain request is refused, are not run here).
FOUND_PRETRAIN = [(source, tail) for source, tail in documented(PRETRAIN) if CHECKPOINT.search(tail)]
FOUND_TOKENIZER_COMMANDS = [(TOKENIZER, source, tail) for source, tail in FOUND_TOKENIZER] + [(PRETRAIN, source, tail) for source, tail in FOUND_PRETRAIN]
FOUND_DINO = documented(DINO)
DINO_OUTS = {out.group(1) for _, tail in FOUND_DINO if (out := OUT.search(tail))}
#: The ``vit`` pair: the classification commands whose ``init=`` is the ``out`` of a documented ``dino`` command.
FOUND_VIT_PAIR = [(source, tail) for source, tail in documented(CLASSIFIER) if (init := INIT.search(tail)) and init.group(1) in DINO_OUTS]
FOUND_DINO_COMMANDS = [(DINO, source, tail) for source, tail in FOUND_DINO] + [(CLASSIFIER, source, tail) for source, tail in FOUND_VIT_PAIR]


def a_documented_source(name: str, root: Path) -> Path:
    """The stand-in of the run the documented command with ``out=name`` trains, written under ``root``."""
    trained = [tail for _, tail in FOUND if (out := OUT.search(tail)) and out.group(1) == name]
    assert trained, f"init={name} names a run no documented command trains (no command has out={name})"
    args = dict(arg.split("=", 1) for arg in shlex.split(trained[0]) if "=" in arg)
    model = args["model"]
    family, variant = model.split("/")
    record = predictor.build_forecast_record(
        model=model, family=family, variant=variant, lookback=int(args.get("data.lookback", LOOKBACK)),
        horizon=int(args.get("data.horizon", HORIZON)), channels=1, value_cols=None, time_col=None, scale_floor=1e-6,
        decode=family, quantile_levels=None, point_index=None, data_format="builtin", data_sha256=None)
    return stand_in(name, root, model, record)


def stand_in(name: str, root: Path, model: str, record: dict) -> Path:
    """A run directory under ``root`` that holds ``record``, a ``config.json`` and a placeholder archive."""
    source = root / "sources" / Path(name).name
    source.mkdir(parents=True)
    (source / "task.json").write_text(json.dumps(record))
    (source / "config.json").write_text(json.dumps({"model": model, "used": {"model_args": {}}}))
    (source / "best_model.keras").write_bytes(b"a stand-in archive: hashed before the claim, never loaded")
    return source


def a_documented_text_source(name: str, root: Path) -> Path:
    """The stand-in of the run the documented language or classification command with ``out=name`` trains, written under ``root``."""
    trained = [(task, tail) for task, _, tail in FOUND_TEXT if (out := OUT.search(tail)) and out.group(1) == name]
    assert trained, f"init={name} names a run no documented text command trains (no command has out={name})"
    task, tail = trained[0]
    args = dict(arg.split("=", 1) for arg in shlex.split(tail) if "=" in arg)
    family, variant = args["model"].split("/")
    common = dict(model=args["model"], family=family, variant=variant, seq_len=int(args.get("data.seq_len", 256)),
                  tokenizer=tokenizer_spec(args.get("data.tokenizer", "gpt2")).record())
    record = (predictor.build_language_model_record(**common) if task == LANGUAGE
              else predictor.build_text_classification_record(**common, class_names=CLASS_NAMES))
    return stand_in(name, root, args["model"], record)


def a_documented_tokenizer_run(name: str, root: Path, tails: Optional[List[str]] = None) -> Path:
    """The stand-in of the run the documented ``beit_tokenizer`` command with ``out=name`` trains, written under ``root``.

    The record is the one the task writes for THAT command (parsed by the real command line, resolved by the real trainer), and the archive is empty:
    ``init`` reads the record and the file's sha256, and ``beit_mim`` reads the record only, before the claim.
    """
    # DECISION plan-2026-11-25T124419-fa94f59c/D-056
    # The record is written by the real task for the documented command (parsed and resolved by the real code), never built by hand from the
    # geometry and codebook tables: a hand copy would agree with itself, and the pre-claim checks of `init` and of `beit_mim` (the tokenizer run's
    # own patch, size and statistics) would then judge the README against a record the task never writes. Do NOT stand in a placeholder that
    # satisfies the path check alone, and do NOT name a run no documented command trains: that fails here, by name.
    # `tails` are the documented tokenizer commands to look in (the run-config cases pass theirs); the default is the `key=value` ones
    trained = [tail for tail in (tails if tails is not None else [tail for _, tail in FOUND_TOKENIZER]) if (out := OUT.search(tail)) and out.group(1) == name]
    assert trained, f"{name} names a tokenizer run no documented command trains (no `python -m train beit_tokenizer` command has out={name})"
    config_path, raw = cli.parse_task_arguments(BeitTokenizerConfig, shlex.split(trained[0]))
    config = validate(BeitTokenizerConfig, cli.layer_command_line(BeitTokenizerConfig, config_path, raw))
    run = BeitTokenizerTrainer(config)
    family, variant = registry.parse_model_name(config.model, task=run.task)
    resolved, context = run._resolve(run.describe_data(config), family, variant)
    side = resolved.transform_args.image_size
    source = root / "tokenizers" / Path(name).name
    source.mkdir(parents=True)
    (source / "task.json").write_text(json.dumps(run.task_record(resolved, context, SimpleNamespace(input_shape=(side, side, 3)))))
    (source / "config.json").write_text(json.dumps({"model": config.model, "used": {"model_args": {}}}))
    (source / "best_model.keras").write_bytes(b"")
    return source


#: Any task's command line, for the init check below.
ANY_COMMAND = re.compile(r"python -m train [a-z_]+\b([^`\n]*)")


def test_every_documented_init_names_a_documented_out():
    """An ``init=results/<x>`` example of ANY task names the ``out`` of a documented command (the reader can run the source).

    The forecasting, BEiT and depth examples of the ``init`` section each named a source no command trained (D-057).
    """
    tails = [m.group(1).split(" #")[0] for document in DOCUMENTS if document.is_file()
             for m in ANY_COMMAND.finditer(re.sub(r"\\\n\s*", " ", document.read_text()))]
    outs = {out.group(1) for tail in tails if (out := OUT.search(tail))}
    inits = [init.group(1) for tail in tails if (init := INIT.search(tail)) and init.group(1).startswith("results/")]
    assert len(inits) >= 5, f"the init section's examples were not found: {inits}"
    assert [name for name in inits if name not in outs] == []


def test_a_documented_init_names_a_documented_source():
    """Vacuity guard for the stand-in: the README holds a forecasting init command, and its source is documented."""
    names = [init.group(1) for _, tail in FOUND if (init := INIT.search(tail))]
    assert names and all(any((out := OUT.search(tail)) and out.group(1) == name for _, tail in FOUND) for name in names)


def test_the_documents_hold_a_builtin_and_a_csv_command_to_run():
    """Vacuity guard: a reader that found nothing would pass every case below."""
    tails = [tail for _, tail in FOUND]
    assert any("data.format=csv" in tail for tail in tails) and any("model=" in tail and "data.path" not in tail for tail in tails)


@pytest.mark.parametrize("source, tail", FOUND, ids=[f"{source}:{tail[:60] or 'bare'}" for source, tail in FOUND])
def test_a_documented_command_passes_the_cli_up_to_the_claim(source, tail, world, tmp_path, monkeypatch, capsys):
    write_series_csv(tmp_path / "series.csv", rows=CSV_ROWS, columns=["load"], time_col="ts")
    claimed: List[Path] = []

    def open_run(run_dir, resume):
        claimed.append(run_dir)
        raise Claimed(str(run_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "open_run", open_run)
    if init := INIT.search(tail):
        tail = tail.replace(f"init={init.group(1)}", f"init={a_documented_source(init.group(1), tmp_path)}")
    try:
        code = cli.main(["time_series_forecasting", *shlex.split(tail)])
    except Claimed:
        code = None
    error = capsys.readouterr().err
    assert code in (0, None), f"{source}: `python -m train time_series_forecasting {tail}` exited {code}:\n{error[-1500:]}"
    assert code == 0 or len(claimed) == 1, "a command that is not help reaches the claim exactly once, and the claim is never made"


def test_the_documents_hold_the_text_commands_to_run():
    """Vacuity guard: per text task the bare command, a synthetic and an IMDB run; an ``init`` whose source a documented command trains."""
    for found in (FOUND_LANGUAGE, FOUND_CLASSIFICATION):
        tails = [tail for _, tail in found]
        assert "" in tails
        assert any("data.dataset=synthetic" in tail and "data.tokenizer=ascii95" in tail for tail in tails)
        assert any("data.dataset=imdb_reviews" in tail and "data.tokenizer=gpt2" in tail for tail in tails)
    tails = [tail for _, _, tail in FOUND_TEXT]
    inits = [init.group(1) for tail in tails if (init := INIT.search(tail))]
    assert inits and all(any((out := OUT.search(tail)) and out.group(1) == name for tail in tails) for name in inits)
    assert any("model=bert/" in tail for _, tail in FOUND_CLASSIFICATION) and any(INIT.search(tail) for _, tail in FOUND_CLASSIFICATION)


@pytest.mark.parametrize("task, source, tail", FOUND_TEXT, ids=[f"{task}:{source}:{tail[:60] or 'bare'}" for task, source, tail in FOUND_TEXT])
def test_a_documented_text_command_passes_the_cli_up_to_the_claim(task, source, tail, world, tmp_path, monkeypatch, capsys):
    # DECISION plan-2026-11-24T092348-7806a290/D-045
    # The two things a fresh checkout lacks are stood in for: a TFDS directory that holds the file the pre-claim check looks for, and a
    # recorder in place of the pinned-files hash check (test_language_model_pretraining_task.py runs that check against real and wrong
    # directories). Do NOT read the real pinned directory or the real TFDS cache here (the guard would fail on every machine but the
    # author's), and do NOT drop the assertion on the recorder (a command that names a tokenizer must reach the check with that name).
    reviews = tmp_path / "tfds" / "imdb_reviews" / "plain_text" / "1.0.0"
    reviews.mkdir(parents=True)
    (reviews / "dataset_info.json").write_text("{}")
    monkeypatch.setenv("TFDS_DATA_DIR", str(tmp_path / "tfds"))
    asked: List[Tuple[str, object]] = []
    # the check both text tasks make before the claim (`text_models.check_text_window`) reads the name in `text_models`
    monkeypatch.setattr(text_models, "check_tokenizer_dir", lambda name, directory=None: asked.append((name, directory)))
    claimed: List[Path] = []

    def open_run(run_dir, resume):
        claimed.append(run_dir)
        raise Claimed(str(run_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "open_run", open_run)
    if init := INIT.search(tail):
        tail = tail.replace(f"init={init.group(1)}", f"init={a_documented_text_source(init.group(1), tmp_path)}")
    try:
        code = cli.main([task, *shlex.split(tail)])
    except Claimed:
        code = None
    error = capsys.readouterr().err
    assert code in (0, None), f"{source}: `python -m train {task} {tail}` exited {code}:\n{error[-1500:]}"
    assert code == 0 or len(claimed) == 1, "a command that is not help reaches the claim exactly once, and the claim is never made"
    if code is None:
        named = dict(arg.split("=", 1) for arg in shlex.split(tail) if "=" in arg).get("data.tokenizer", "gpt2")
        assert [name for name, _ in asked] == [named], "the pinned-files check ran once, for the tokenizer the command names"


def test_the_documents_hold_the_tokenizer_commands_to_run():
    """Vacuity guard: the bare command, a cifar10 run, an ``init`` whose source a documented tokenizer command trains, and every ``beit_mim``
    command that reads a tokenizer run names the ``best_model.keras`` of a documented one; no command line of the legacy trainer is printed."""
    tails = [tail for _, tail in FOUND_TOKENIZER]
    assert "" in tails and any("data.dataset=cifar10" in tail and "epochs=5" in tail for tail in tails)
    outs = {out.group(1) for tail in tails if (out := OUT.search(tail))}
    inits = [init.group(1) for tail in tails if (init := INIT.search(tail))]
    assert inits and [name for name in inits if name not in outs] == [], "a tokenizer `init` names a run no documented command trains"
    named = [checkpoint.group(1) for _, tail in FOUND_PRETRAIN if (checkpoint := CHECKPOINT.search(tail))]
    assert len(named) >= 2, f"the pretrain section's example and the init section's name a tokenizer run: {named}"
    wrong = [path for path in named if not path.endswith("/best_model.keras") or path[: -len("/best_model.keras")] not in outs]
    assert wrong == [], f"a tokenizer_checkpoint must be the best_model.keras of a documented beit_tokenizer out (those are {sorted(outs)}): {wrong}"
    assert not any(command in document.read_text() for document in DOCUMENTS if document.is_file() for command in with_twins(("python -m train.beit.train_tokenizer",))), (  # plan 0cf2bb0d
        "a document prints a command line of the legacy tokenizer trainer: the command that makes a tokenizer is `python -m train beit_tokenizer`")


@pytest.mark.parametrize("task, source, tail", FOUND_TOKENIZER_COMMANDS, ids=[f"{task}:{source}:{tail[:60] or 'bare'}" for task, source, tail in FOUND_TOKENIZER_COMMANDS])
def test_a_documented_tokenizer_command_passes_the_cli_up_to_the_claim(task, source, tail, world, tmp_path, monkeypatch, capsys):
    claimed: List[Path] = []

    def open_run(run_dir, resume):
        claimed.append(run_dir)
        raise Claimed(str(run_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "open_run", open_run)
    if init := INIT.search(tail):
        tail = tail.replace(f"init={init.group(1)}", f"init={a_documented_tokenizer_run(init.group(1), tmp_path)}")
    if checkpoint := CHECKPOINT.search(tail):
        named = checkpoint.group(1)
        assert named.endswith("/best_model.keras"), f"{source}: tokenizer_checkpoint={named}: a tokenizer run is read by its best_model.keras, the file its verdict describes"
        run = a_documented_tokenizer_run(named[: -len("/best_model.keras")], tmp_path)
        tail = tail.replace(f"tokenizer_checkpoint={named}", f"tokenizer_checkpoint={run / 'best_model.keras'}")
    try:
        code = cli.main([task, *shlex.split(tail)])
    except Claimed:
        code = None
    error = capsys.readouterr().err
    assert code in (0, None), f"{source}: `python -m train {task} {tail}` exited {code}:\n{error[-1500:]}"
    assert code == 0 or len(claimed) == 1, "a command that is not help reaches the claim exactly once, and the claim is never made"


def a_documented_dino_run(name: str, root: Path) -> Path:
    """The stand-in of the run the documented ``dino`` command with ``out=name`` trains, written under ``root``.

    The record is the one the task writes for THAT command (parsed by the real command line, resolved by the real trainer): the classifier's
    pre-claim read of a dino source holds its own patch, its size and its statistics to it, and the archive is hashed there, never loaded.
    """
    # DECISION plan-2026-11-26T224507-e3381378/D-075
    # Same rule as the tokenizer's stand-in (plan fa94f59c D-056): the record is written by the real task for the documented command, never built
    # by hand from the geometry table, so the `init` pair is judged against the record a run writes. Do NOT stand in a placeholder that satisfies
    # the path check alone, and do NOT name a run no documented command trains: that fails here, by name.
    trained = [tail for _, tail in FOUND_DINO if (out := OUT.search(tail)) and out.group(1) == name]
    assert trained, f"{name} names a dino run no documented command trains (no `python -m train dino` command has out={name})"
    config_path, raw = cli.parse_task_arguments(DinoConfig, shlex.split(trained[0]))
    config = validate(DinoConfig, cli.layer_command_line(DinoConfig, config_path, raw))
    run = DinoTrainer(config)
    family, variant = registry.parse_model_name(config.model, task=run.task)
    resolved, context = run._resolve(run.describe_data(config), family, variant)
    side = resolved.transform_args.image_size
    source = root / "dino" / Path(name).name
    source.mkdir(parents=True)
    (source / "task.json").write_text(json.dumps(run.task_record(resolved, context, SimpleNamespace(input_shape=(side, side, 3)))))
    (source / "config.json").write_text(json.dumps({"model": config.model, "used": {"model_args": {}}}))
    (source / "best_model.keras").write_bytes(b"a stand-in archive: hashed before the claim, never loaded")
    return source


def test_the_documents_hold_the_dino_commands_to_run():
    """Vacuity guard: the bare command, a cifar10 smoke run, an Imagenette run, and a ``vit`` pair command whose ``init`` is a documented dino ``out``;
    no command line of the legacy trainer is printed (the command that trains DINO is ``python -m train dino``)."""
    tails = [tail for _, tail in FOUND_DINO]
    assert "" in tails
    assert any("data.dataset=cifar10" in tail and "debug_args.smoke=true" in tail for tail in tails)
    assert any("data.dataset=imagenette" in tail and "model=dino_v1/tiny" in tail for tail in tails)
    assert DINO_OUTS and FOUND_VIT_PAIR, "the init section's pair: a vit classification command whose init is the out of a documented dino command"
    assert all("model=vit/" in tail for _, tail in FOUND_VIT_PAIR)
    assert not any(command in document.read_text() for document in DOCUMENTS if document.is_file() for command in with_twins(("python -m train.dino.train_dino",))), (  # plan 0cf2bb0d
        "a document prints a command line of the legacy DINO trainer: the command that trains DINO is `python -m train dino`")


@pytest.mark.parametrize("task, source, tail", FOUND_DINO_COMMANDS, ids=[f"{task}:{source}:{tail[:60] or 'bare'}" for task, source, tail in FOUND_DINO_COMMANDS])
def test_a_documented_dino_command_passes_the_cli_up_to_the_claim(task, source, tail, world, tmp_path, monkeypatch, capsys):
    claimed: List[Path] = []
    records: List[str] = []

    def open_run(run_dir, resume):
        claimed.append(run_dir)
        raise Claimed(str(run_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "open_run", open_run)
    # A fresh checkout has no TFDS directory: the check is stood in for, and an Imagenette command must reach it (the dino and the classifier read it alike).
    monkeypatch.setattr(data_args, "_check_imagenette_records", lambda: records.append("imagenette"))
    if init := INIT.search(tail):
        tail = tail.replace(f"init={init.group(1)}", f"init={a_documented_dino_run(init.group(1), tmp_path)}")
    try:
        code = cli.main([task, *shlex.split(tail)])
    except Claimed:
        code = None
    error = capsys.readouterr().err
    assert code in (0, None), f"{source}: `python -m train {task} {tail}` exited {code}:\n{error[-1500:]}"
    assert code == 0 or len(claimed) == 1, "a command that is not help reaches the claim exactly once, and the claim is never made"
    if code is None:
        assert bool(records) == ("data.dataset=imagenette" in tail), "an Imagenette command reaches the records check and no other does"


# ---------------------------------------------------------------------
# object_detection (plan d5e5ea4c, step 9)
# ---------------------------------------------------------------------

DETECTION = "object_detection"
FOUND_DETECTION = documented(DETECTION)
DETECTION_OUTS = {out.group(1) for _, tail in FOUND_DETECTION if (out := OUT.search(tail))}
#: The five keys a stand-in COCO world replaces: where the data is, the two counts its cache was built for, and the size. Nothing else of a command is touched.
STAND_IN_KEYS = ("data.root", "data.cache_dir", "data.max_train_images", "data.select_images", "transform_args.image_size")


@pytest.fixture(scope="module")
def a_stand_in_coco(tmp_path_factory):
    """The tiny COCO-layout world and the cache of the task's own request on it, built once for the module (the one expensive thing the commands below share)."""
    root = tmp_path_factory.mktemp("detection_readme")
    coco = W.write_world(root / "coco")
    W.built_cache(coco, root / "cache")
    return SimpleNamespace(coco=coco, root=root, cache=root / "cache")


def on_the_stand_in(tail: str, stand) -> List[str]:
    """The tokens of a documented command with the five data keys replaced by the stand-in world's (a key the command names is dropped first)."""
    tokens = [token for token in shlex.split(tail) if token.split("=", 1)[0] not in STAND_IN_KEYS]
    return tokens + [f"data.root={stand.coco.root}", f"data.cache_dir={stand.cache}", f"data.max_train_images={W.N_FIT}", f"data.select_images={W.N_SELECT}",
                     f"transform_args.image_size={W.TASK_SIZE}"]


def a_documented_detection_run(name: str, root: Path, stand) -> Path:
    """The stand-in of the run the documented ``object_detection`` command with ``out=name`` trains, written under ``root``.

    The record is the one the task writes for THAT command (parsed by the real command line, resolved by the real trainer) on the stand-in world, and the archive is a
    placeholder: the pre-claim read of an ``init`` source reads the record and hashes the file, never loads it.
    """
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-067
    # Same rule as the tokenizer's and the DINO stand-ins (plan fa94f59c D-056, plan e3381378 D-075): the record is written by the real task for the documented command, never built by
    # hand from the geometry table, so the `init` pair is judged against the record a run writes. Do NOT stand in a placeholder that satisfies the path check alone, and do NOT name a
    # run no documented command trains: that fails here, by name.
    trained = [tail for _, tail in FOUND_DETECTION if (out := OUT.search(tail)) and out.group(1) == name]
    assert trained, f"{name} names a detection run no documented command trains (no `python -m train object_detection` command has out={name})"
    config_path, raw = cli.parse_task_arguments(ObjectDetectionConfig, on_the_stand_in(trained[0], stand))
    config = validate(ObjectDetectionConfig, cli.layer_command_line(ObjectDetectionConfig, config_path, raw))
    run = ObjectDetectionTrainer(config)
    family, variant = registry.parse_model_name(config.model, task=run.task)
    resolved, context = run._resolve(run.describe_data(config), family, variant)
    side = resolved.transform_args.image_size
    source = root / "detection" / Path(name).name
    source.mkdir(parents=True)
    (source / "task.json").write_text(json.dumps(run.task_record(resolved, context, SimpleNamespace(input_shape=(side, side, 3), class_names=list(W.CLASS_NAMES)))))
    (source / "config.json").write_text(json.dumps({"model": config.model, "used": {"model_args": {}}}))
    (source / "best_model.keras").write_bytes(b"a stand-in archive: hashed before the claim, never loaded")
    return source


def test_the_documents_hold_the_detection_commands_to_run():
    """Vacuity guard: the bare command (the help), an ``n`` run and an ``s`` run, and an ``init`` pair whose source is a documented ``out`` of the same variant; no command line of the
    legacy trainers is printed (the command that trains a detector is ``python -m train object_detection``)."""
    tails = [tail for _, tail in FOUND_DETECTION]
    assert "" in tails and any("model=yolo12/n" in tail and "init=" not in tail for tail in tails) and any("model=yolo12/s" in tail for tail in tails)
    inits = [(tail, init.group(1)) for tail in tails if (init := INIT.search(tail))]
    assert inits and all(name in DETECTION_OUTS for _, name in inits), f"an init names no documented detection out: {inits} against {sorted(DETECTION_OUTS)}"
    for tail, name in inits:
        source = [other for other in tails if (out := OUT.search(other)) and out.group(1) == name][0]
        assert re.search(r"model=(\S+)", tail).group(1) == re.search(r"model=(\S+)", source).group(1), "a detection `init` pair is of one variant (n into s is refused after the claim)"
    prefix = "python -m " + next(old for old in MOVED_DIRS if old.endswith("/yolo12"))[len("src/"):].replace("/", ".")  # from the map: a literal old path would be a citation
    assert not any(form in document.read_text() for document in DOCUMENTS if document.is_file() for form in with_twins((prefix,))), (
        "a document prints a command line of a legacy YOLOv12 trainer: the command that trains a detector is `python -m train object_detection`")


@pytest.mark.parametrize("source, tail", FOUND_DETECTION, ids=[f"{source}:{tail[:60] or 'bare'}" for source, tail in FOUND_DETECTION])
def test_a_documented_detection_command_passes_the_cli_up_to_the_claim(source, tail, world, a_stand_in_coco, tmp_path, monkeypatch, capsys):
    claimed: List[Path] = []

    def open_run(run_dir, resume):
        claimed.append(run_dir)
        raise Claimed(str(run_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "open_run", open_run)
    tokens = on_the_stand_in(tail, a_stand_in_coco) if tail else []
    if init := INIT.search(tail):
        tokens = [f"init={a_documented_detection_run(init.group(1), tmp_path, a_stand_in_coco)}" if token.startswith("init=") else token for token in tokens]
    try:
        code = cli.main([DETECTION, *tokens])
    except Claimed:
        code = None
    error = capsys.readouterr().err
    assert code in (0, None), f"{source}: `python -m train {DETECTION} {tail}` exited {code}:\n{error[-1500:]}"
    assert code == 0 or len(claimed) == 1, "a command that is not help reaches the claim exactly once, and the claim is never made"


def test_the_documented_python_calls_import_real_names_and_pass_real_keywords(monkeypatch):
    """The two fenced Python blocks of the detection section: the function call names the function's own keywords, and the cache call is the data layer's own request builder
    handed to its own builder (the builder is replaced by a recorder, so nothing is built; the request must bind to its signature and equal ``cache_request``'s)."""
    import ast
    import inspect

    from train.api import detection_args
    from train.api.tasks.object_detection import train_object_detection
    from train.common import detection_data

    text = (ROOT / "src" / "train" / "README.md").read_text()
    section = text[text.index("**`object_detection`** (plan d5e5ea4c"):]
    blocks = re.findall(r"```python\n(.*?)```", section[:section.index("<!-- detection-gate:begin -->")], flags=re.S)
    assert len(blocks) == 2, f"the detection section holds two python blocks, found {len(blocks)}"
    call = ast.parse(blocks[0])
    imported = [alias.name for node in ast.walk(call) if isinstance(node, ast.ImportFrom) for alias in node.names]
    assert imported == ["train_object_detection"] and __import__("train.api", fromlist=["x"]).train_object_detection is train_object_detection
    keywords = [keyword.arg for node in ast.walk(call) if isinstance(node, ast.Call) for keyword in node.keywords]
    assert keywords and set(keywords) <= set(inspect.signature(train_object_detection).parameters), keywords
    seen = {}

    def recorder(**request):
        inspect.signature(detection_data.build_cache).bind(**request)
        seen.update(request)
        return "built"

    monkeypatch.setattr(detection_data, "build_cache", recorder)
    exec(compile(blocks[1], "<readme: the cache call>", "exec"), {})
    assert seen == detection_args.cache_request(detection_args.DetectionData(dataset="coco"), 320, 42), "the documented cache call asks for the request the default run reads"


# ---------------------------------------------------------------------
# run configs (plan 0cf2bb0d, step 7)
# ---------------------------------------------------------------------

CONFIGS = ROOT / "src" / "train" / "configs"
CONFIG_SUFFIXES = (".yaml", ".yml", ".json")
EVERY_COMMAND = re.compile(r"python -m train ([a-z_]+)\b([^`\n]*)")
#: The JSON twin of one config: the same mapping as ``src/train/configs/time_series_forecasting/xlstm.yaml`` (a scalar, a group, a group of one int).
JSON_TWIN = Path(__file__).resolve().parent / "data" / "xlstm.json"
WEIGHTS_ENV = "DL_TECHNIQUES_DINOV2_WEIGHTS_DIR"
#: The datasets whose data a task looks for before the claim and a fresh checkout lacks (the TFDS records, the ImageNet tree): stood in for by a recorder.
CHECKED_DATASETS = {"imagenette", "imagenet", "oxford_pet"}
#: The keys a stand-in MegaDepth tree replaces: where the data is and the split and counts it was built for (the tree holds 9 scenes of 6 pairs).
STAND_IN_DEPTH_KEYS = ("data.root", "data.train_split", "data.n_select", "data.n_test", "data.layout_samples")


def config_commands() -> List[Tuple[str, str, str]]:
    """``(document, task, argument text)`` of every documented command that names a config file."""
    found = []
    for document in DOCUMENTS:
        if document.is_file():
            for line in re.sub(r"\\\n\s*", " ", document.read_text()).splitlines():
                for match in EVERY_COMMAND.finditer(line):
                    tail = match.group(2).split(" #")[0].strip()
                    if CONFIG.search(tail):
                        found.append((source_name(document), match.group(1), tail))
    return found


CONFIG_COMMANDS = config_commands()


def config_files() -> List[Path]:
    return sorted(path for path in CONFIGS.glob("*/*") if path.is_file())


def absolute_config(tail: str) -> str:
    """The command with its ``config=`` path made absolute: a case runs in ``tmp_path``, a document writes the path from the repo root."""
    return CONFIG.sub(lambda match: f" config={ROOT / match.group(1)}", tail).strip()


def with_out(tail: str, out: Path) -> str:
    """The command with ``out=`` put in ``out`` (a documented ``out=results/x`` is replaced, a command with none gets one)."""
    return OUT.sub(f" out={out}", tail).strip() if OUT.search(tail) else f"{tail} out={out}".strip()


@pytest.fixture(scope="module")
def a_stand_in_megadepth(tmp_path_factory):
    """The data library's synthetic MegaDepth tree (9 scenes of 6 pairs at 40 px), written once for the module."""
    from tests.test_train.test_common_depth_data import write_megadepth_tree

    return write_megadepth_tree(tmp_path_factory.mktemp("megadepth_readme"))


def test_the_documents_cite_every_config_and_every_cited_config_exists():
    """Set equality both ways: a config no documented command cites, and a documented command that names a config no file holds, each fail by name.

    A cited config is a pair (the task of the command, the path): a config under ``configs/pretrain/`` cited by a ``python -m train dino`` command is a
    pair that no file makes, so the directory that names the task and the command word cannot drift apart.
    """
    present = {(path.parent.name, path.relative_to(ROOT).as_posix()) for path in config_files()}
    cited = {(task, CONFIG.search(tail).group(1)) for _, task, tail in CONFIG_COMMANDS}
    assert len(present) >= 22, f"the tree holds one config per replaced legacy script (22), found {len(present)}"
    assert sorted(present - cited) == [], "configs that no documented command cites (add `python -m train <task> config=<file>` to a document)"
    assert sorted(cited - present) == [], "documented commands that name a config no file holds under the directory of the command's task"


def test_no_document_prints_a_command_of_a_deleted_segmentation_trainer():
    """The two segmentation scripts were replaced by configs (plan 0cf2bb0d step 8): the command that trains them is `python -m train image_segmentation config=...`."""
    printed = [(source_name(document), command) for document in DOCUMENTS if document.is_file()
               for command in with_twins(DELETED_SEGMENTATION_COMMANDS) if command in document.read_text()]
    assert printed == [], f"a document prints a command line of a deleted segmentation trainer: {printed}"
    assert {document.parent.name for document in DOCUMENTS if document.name == "README.md" and document.is_file()} >= {"convunext", "accunet"}, (
        "the rewritten READMEs of the segmentation batch are documents of this test")


def test_no_document_prints_a_command_of_a_deleted_classification_trainer():
    """The vit, resnet, convnext and cliffordnet scripts were replaced by configs (plan 0cf2bb0d step 9): the command that trains them is `python -m train image_classification config=...`.

    A word-boundary match (plan 0cf2bb0d): ``python -m train.convnext.train_convnext_v2`` is a prefix of the command of the retained MAE script (``train_convnext_v2_mae``), which a README may print.
    """
    printed = [(source_name(document), command) for document in DOCUMENTS if document.is_file()
               for command in with_twins(DELETED_CLASSIFICATION_COMMANDS) if re.search(re.escape(command) + r"(?![\w])", document.read_text())]
    assert printed == [], f"a document prints a command line of a deleted classification trainer: {printed}"
    assert {document.parent.name for document in DOCUMENTS if document.name == "README.md" and document.is_file()} >= {"convnext", "cliffordnet"}, (
        "the rewritten READMEs of the classification batch are documents of this test")


def test_no_document_prints_a_command_of_a_deleted_self_supervised_or_energy_transformer_trainer():
    """The BEiT, Energy Transformer and DINO scripts were replaced by configs (plan 0cf2bb0d step 10): the commands that train them are `python -m train image_classification`,
    `beit_tokenizer`, `pretrain` and `dino` with `config=...`. A word-boundary match, as the classification tuple's; the retained graph_energy_transformer commands are not matches."""
    printed = [(source_name(document), command) for document in DOCUMENTS if document.is_file()
               for command in with_twins(DELETED_SELF_SUPERVISED_COMMANDS) if re.search(re.escape(command) + r"(?![\w])", document.read_text())]
    assert printed == [], f"a document prints a command line of a deleted BEiT, Energy Transformer or DINO trainer: {printed}"
    assert re.search(re.escape(DELETED_SELF_SUPERVISED_COMMANDS[3]) + r"(?![\w])", "python -m train.graph_energy_transformer.train_classification") is None, (
        "the retained graph trainer's command is not a match of the deleted Energy Transformer one")
    assert re.search(re.escape(DELETED_SELF_SUPERVISED_COMMANDS[0]) + r"(?![\w])", "x python -m train.beit.train_classification --help"), "the match fires on a printed command"  # plan 0cf2bb0d


def test_no_document_prints_a_command_of_a_deleted_depth_forecasting_or_detection_trainer():
    """The depth, seven forecasting and COCO detection scripts were replaced by configs, and their six exporters by `python -m train export` (plan 0cf2bb0d step 11): the commands
    that train them are `python -m train depth_estimation`, `time_series_forecasting` and `object_detection` with `config=...`. A word-boundary match; the retained adaptive_ema and
    deepar exporters and the retained multitask YOLO trainer are not matches of any entry."""
    printed = [(source_name(document), command) for document in DOCUMENTS if document.is_file()
               for command in with_twins(DELETED_DEPTH_FORECAST_DETECTION_COMMANDS) if re.search(re.escape(command) + r"(?![\w])", document.read_text())]
    assert printed == [], f"a document prints a command line of a deleted depth, forecasting or detection script: {printed}"
    for kept in ("python -m train.time_series.adaptive_ema.export", "python -m train.time_series.deepar.export", "python -m train.models.yolo12.train_multitask"):
        assert not [c for c in with_twins(DELETED_DEPTH_FORECAST_DETECTION_COMMANDS) if re.search(re.escape(c) + r"(?![\w])", kept)], f"the retained command {kept} is a match"
    assert re.search(re.escape(DELETED_DEPTH_FORECAST_DETECTION_COMMANDS[2]) + r"(?![\w])", "x python -m train.time_series.nbeats.train_nbeats --help"), "the match fires on a printed command"  # plan 0cf2bb0d
    twin = moved_twin(DELETED_DEPTH_FORECAST_DETECTION_COMMANDS[2])
    assert twin != DELETED_DEPTH_FORECAST_DETECTION_COMMANDS[2] and re.search(re.escape(twin) + r"(?![\w])", f"x {twin} --help"), "the match fires on the moved form of a printed command"
    assert {document.parent.name for document in DOCUMENTS if document.name == "README.md" and document.is_file()} >= {"depth_anything"}, (
        "the rewritten README of the depth batch is a document of this test")


def test_the_config_tree_holds_only_configs_in_the_directory_of_a_registered_task(world):
    files = [path for path in CONFIGS.rglob("*") if path.is_file()]
    assert files, "no config under src/train/configs"
    assert [path.relative_to(ROOT).as_posix() for path in files if path.suffix not in CONFIG_SUFFIXES or path.parent.parent != CONFIGS] == []
    assert sorted({path.parent.name for path in files} - set(registry.TASKS)) == [], "a config directory is the NAME of a task"


@pytest.mark.parametrize("source, task, tail", CONFIG_COMMANDS, ids=[f"{task}:{CONFIG.search(tail).group(1).rsplit('/', 1)[-1]}" for _, task, tail in CONFIG_COMMANDS])
def test_a_documented_config_command_passes_the_cli_up_to_the_claim(source, task, tail, world, a_stand_in_coco, a_stand_in_megadepth, tmp_path, monkeypatch, capsys):
    # DECISION plan-2026-12-02T123554-0cf2bb0d/D-027
    # A config command runs through the real parser, the real layering of the file and the command line, the real resolver and the real pre-claim checks of ITS task;
    # only the data a fresh checkout lacks is stood in for, and a stand-in must be REACHED (a recorder), so the file's dataset is the one the check looked for. `out` is put in
    # tmp_path (the config's own `out: auto` would name a directory under results/, which a test never makes). Do NOT stub `trainer.open_run` any earlier than the claim, do NOT
    # skip a config whose data is absent here (it is stood in for, so the case passes on any machine), and do NOT run a config with `out: auto` past the claim: that writes under results/.
    reached: List[str] = []
    claimed: List[Path] = []

    def open_run(run_dir, resume):
        claimed.append(run_dir)
        raise Claimed(str(run_dir))

    weights = tmp_path / "weights"
    for name in ("small", "base", "large"):
        (weights / f"dinov2-{name}").mkdir(parents=True)
        (weights / f"dinov2-{name}" / "model.safetensors").write_bytes(b"a stand-in file: its presence is checked before the claim, never read")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "open_run", open_run)
    monkeypatch.setattr(data_args, "_check_imagenette_records", lambda: reached.append("imagenette"))
    monkeypatch.setattr(data_args, "_check_imagenet_tree", lambda data: reached.append("imagenet"))
    monkeypatch.setattr(segmentation_args, "_pet_records", lambda root: reached.append("oxford_pet") or True)
    monkeypatch.setenv(WEIGHTS_ENV, str(weights))
    config_file = ROOT / CONFIG.search(tail).group(1)
    run_tail = with_out(absolute_config(tail), tmp_path / "run")
    if checkpoint := CHECKPOINT.search(run_tail):
        named = checkpoint.group(1)
        assert named.endswith("/best_model.keras"), f"{source}: tokenizer_checkpoint={named}: a tokenizer run is read by its best_model.keras"
        documented_tokenizers = [absolute_config(other) for _, kind, other in CONFIG_COMMANDS if kind == TOKENIZER]
        run = a_documented_tokenizer_run(named[: -len("/best_model.keras")], tmp_path, documented_tokenizers)
        run_tail = run_tail.replace(f"tokenizer_checkpoint={named}", f"tokenizer_checkpoint={run / 'best_model.keras'}")
    tokens = shlex.split(run_tail)
    if task == DETECTION:
        tokens = on_the_stand_in(run_tail, a_stand_in_coco)
    elif task == "depth_estimation":
        tokens = [token for token in tokens if token.split("=", 1)[0] not in STAND_IN_DEPTH_KEYS] + [
            f"data.root={a_stand_in_megadepth}", "data.train_split=0.6", "data.n_select=8", "data.n_test=8", "data.layout_samples=16"]
    try:
        code = cli.main([task, *tokens])
    except Claimed:
        code = None
    error = capsys.readouterr().err
    assert code in (0, None), f"{source}: `python -m train {task} {tail}` exited {code}:\n{error[-1500:]}"
    assert code == 0 or len(claimed) == 1, "a command that is not help reaches the claim exactly once, and the claim is never made"
    if code is None:
        # A command may override the dataset of its file (plan 0cf2bb0d step 9: the ConvNeXt README's ImageNet command); the data check that is reached is the command's own.
        dataset = next((token.split("=", 1)[1] for token in tokens if token.startswith("data.dataset=")), None) or (load_yaml_mapping(config_file).get("data") or {}).get("dataset")
        assert set(reached) == ({dataset} & CHECKED_DATASETS), f"the data check a stand-in replaced was reached for {sorted(set(reached))}, the config names {dataset!r}"


def test_the_json_twin_of_a_config_loads_to_the_identical_mapping(world):
    """JSON is a YAML subset, so a ``.json`` config needs no reader of its own: the twin of one config is the same mapping, and the command line layers both alike."""
    yaml_file = CONFIGS / "time_series_forecasting" / "xlstm.yaml"
    twin = load_yaml_mapping(JSON_TWIN)
    assert twin == load_yaml_mapping(yaml_file) and twin["model_args"] == {"mlstm_num_heads": 4}
    assert json.loads(JSON_TWIN.read_text()) == twin, "the twin is JSON proper, not YAML that happens to parse"
    layered = [cli.layer_command_line(TimeSeriesForecastingConfig, str(path), {"epochs": "2"}) for path in (yaml_file, JSON_TWIN)]
    assert layered[0] == layered[1] and layered[0]["epochs"] == 2
    assert validate(TimeSeriesForecastingConfig, layered[0]) == validate(TimeSeriesForecastingConfig, layered[1])


# DECISION plan-2026-12-03T123011-3567d959/D-010
# DOCUMENTS names the 18 per-model READMEs at ``src/train/models/<name>/README.md`` and every reader above filters with ``is_file()``: a README moved or a name dropped from the lists would shrink
# the collected cases silently (153 to 79 when the 18 directories moved and this list was not re-keyed) while only the name-set tests of five of them failed. So every document is a file
# (22), none of the 18 old README paths exists, the 18 are exactly the moved directories, and the cases are held at their count at plan 3567d959 as a floor. Do NOT drop the ``is_file()``
# filters in place of these tests, and do NOT lower the floor without naming the command that was removed on purpose.
#: The documented command cases (the six parametrized lists above): 138, which with the 15 single tests made the 153 node ids this file collected before the move.
DOCUMENTED_CASES_FLOOR = 138


def test_every_document_is_a_file_at_its_new_path_and_none_is_left_at_the_old_one():
    assert len(DOCUMENTS) == 22 and [str(path) for path in DOCUMENTS if not path.is_file()] == [], "a document is missing (the readers skip a missing one)"
    assert {path.parent.relative_to(ROOT).as_posix() for path in DOCUMENTS[4:]} == set(MOVED_DIRS.values()), "the 18 per-model READMEs are the moved directories"
    assert [old for old in MOVED_DIRS if (ROOT / old / "README.md").exists()] == [], "a README is still at an old trainer directory"


def test_the_documented_command_cases_do_not_shrink():
    cases = sum(len(found) for found in (FOUND, FOUND_TEXT, FOUND_TOKENIZER_COMMANDS, FOUND_DINO_COMMANDS, FOUND_DETECTION, CONFIG_COMMANDS))
    assert cases >= DOCUMENTED_CASES_FLOOR, f"{cases} documented command cases, the floor is {DOCUMENTED_CASES_FLOOR}: a README lost commands (raise the floor when commands are added)"
