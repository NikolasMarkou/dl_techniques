"""``train.api`` and ``train.common`` import no legacy trainer directory, at module or function level.

The front door (``python -m train``) and the code it shares with every trainer live in ``src/train/api/`` and
``src/train/common/``. A legacy trainer directory (``train.vit``, ``train.beit``, ``train.convunext``, ``train.dino`` and
every other ``src/train/<name>/``) is a script home that plan 0cf2bb0d retires directory by directory. A front door that
imports one cannot outlive it, and the import is usually inside a method (the api keeps TensorFlow out of ``help``), so
it fails only when that code path runs.

* **What counts.** Every ``import`` and ``from ... import`` node at any depth of every ``.py`` file under the two
  directories (``ast.walk``: module scope, a function body, a method, an ``if`` branch, a ``try``), absolute or relative,
  whose target is ``train.<x>`` with ``x`` other than ``api`` or ``common``; a ``from train import x`` counts as
  ``train.x``; and a string-literal ``importlib.import_module("train.<x>...")`` or ``__import__("train.<x>...")`` call.
* **What does not.** Prose: a docstring or a comment may still name a legacy module (a separate census repairs those).
* **Not vacuous.** ``test_the_scan_*`` plant each shape that must and must not count, and ``test_the_scan_reads_the_front_door``
  asserts the walk sees the files and the function-local ``train.common`` imports it exists to cover.

Part (b): no tracked file cites a deleted trainer module (plan 0cf2bb0d, D-013, D-052, D-059)
-------------------------------------------------------------------------------------------
Plan 0cf2bb0d deleted 35 trainer modules (:data:`DELETED_MODULES`; two of them, ``dino/knn_eval.py`` and ``convunext/segmentation_viz.py``,
were moved to ``train.common`` and only their old path is gone). A document, docstring, comment or test that still names one of
them as if it existed is a stale pointer, and nothing else reads prose.

* **What counts as a citation** (:func:`citation_patterns`): the module in four forms, ``python -m train.<dir>.<mod>`` (command),
  ``train.<dir>.<mod>`` (dotted), ``train/<dir>/<mod>`` with or without ``src/`` and ``.py`` (slash) and ``<dir>/<mod>.py`` or the bare
  file name (bare); and the package forms of a directory whose Python files are all gone (``train.<dir>``, ``src/train/<dir>``).
  A name that is still a real file name elsewhere (``common.py``, ``export.py``, ``knn_eval.py``, ``segmentation_viz.py``,
  ``train_classification.py``) is not a bare citation (derived from the tracked files and held by a test); ``train_dino`` and
  ``train_tokenizer`` are still identifiers (the api function and a Keras package name), so they count only with ``.py``.
  Word boundaries keep ``train_convnext_v2_mae``, ``train_dino_extra`` and ``python -m train.graph_energy_transformer.train_classification``
  out.
* **Scope.** Every tracked text file except ``plans/``, ``research/`` (the roadmap ``research/roadmap/2026_train_scripts.md`` is in) and
  this file (:data:`EXEMPT_FILES`: its frozen table must name every deleted module, and a test asserts it is the only exempt file).
* **The exemption.** A line that carries the plan tag ``0cf2bb0d`` (a history sentence naming its provenance) may cite a deleted module,
  bounded two ways so that a tag is never a free pass: in ``tests/`` and ``src/train/configs/`` (frozen parity tables, config
  headers, the deleted-command tuples) each file may carry at most the count of tagged citing lines in :data:`TAGGED_LINES_BY_FILE`,
  and a tagged line in a file not in the map fails; in every other file (markdown and non-test source) the total of tagged citing
  lines is at most :data:`PROSE_TAGGED_LINES_BOUND`, **133 lines, re-measured 2026-12-10 after the docs regenerations fefad02b3 and
  88feedcc0 each dropped one tagged line from ``datasets/AGENTS.md`` and ``utils/AGENTS.md`` (135 once every replaced directory kept a
  README, 143 when plan 0cf2bb0d step 12.1 repaired every untagged one: a directory with a tracked README is no longer gone, so its
  package-slash lines are not citations), held equal to the measured count by a test so that it follows the lines down**. To cite a deleted module in new prose, rewrite the sentence so that it names the config or the commit instead.
* **Not vacuous.** ``test_the_citation_scan_*`` plant each form that must and must not match and ``test_the_judge_*`` plant an
  untagged citation, a tagged line in an unlisted file, a tagged line past a listed file's count, a prose total past the bound, and
  the control (a tagged line inside its file's count passes).

The move to ``train.models`` (plan 3567d959)
--------------------------------------------
The 18 emptied trainer directories moved to ``src/train/models/<name>`` (:data:`MOVED_DIRS`), so a deleted module never existed at the new
path and a live pointer at the old one is stale. The module forms therefore also match the moved twin of every deleted module
(:func:`moved_twin`); the package forms stay derived from the old directories, which flags the old form of every moved directory, live or
history, and never the live ``train.models.<name>``. A ``git show <rev>:<path>`` address is not a citation: it names a path of a pinned
commit. ``test_the_moved_trainers_sit_where_the_map_says`` holds the layout (old directories empty, new ones with their README, exactly
the 18 names, no ``__file__`` read: a ``Path(__file__).parents[N]`` depth would silently point one level too high).
"""

import ast
import posixpath
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Mapping, Sequence, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"

#: The two directories the rule holds for.
SCANNED_DIRS = (SRC / "train" / "api", SRC / "train" / "common")

#: The only ``train`` subpackages the front door may import.
ALLOWED = frozenset({"api", "common"})


def _package_of(path: Path) -> str:
    """Return the dotted package of a module file under ``src/`` (``train.api.tasks`` for ``train/api/tasks/x.py``)."""
    return ".".join(path.relative_to(SRC).parent.parts)


def _targets(node: ast.AST, package: str) -> List[str]:
    """Return the absolute dotted targets of one import node (``from train import x`` gives ``train.x``).

    :param node: an ``ast.Import`` or ``ast.ImportFrom`` node.
    :param package: the dotted package of the file, to resolve a relative import.
    :return: one dotted name per imported thing.
    """
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = node.module or ""
    if node.level:
        parts = package.split(".")
        parts = parts[: len(parts) - (node.level - 1)]
        base = ".".join(parts + ([base] if base else []))
    if base == "train":
        return [f"train.{alias.name}" for alias in node.names]
    return [base]


def _string_import_target(node: ast.Call) -> List[str]:
    """Return the literal dotted name of an ``importlib.import_module`` or ``__import__`` call, else nothing."""
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    if name not in ("import_module", "__import__") or not node.args:
        return []
    first = node.args[0]
    return [first.value] if isinstance(first, ast.Constant) and isinstance(first.value, str) else []


def legacy_imports(source: str, package: str) -> List[Tuple[int, str]]:
    """Return ``(line, target)`` of every import of a ``train`` subpackage other than ``api`` and ``common``.

    :param source: the text of one module.
    :param package: the dotted package it lives in.
    :return: the offending imports at any depth, in file order; an empty list for a clean file.
    """
    found: List[Tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            targets = _targets(node, package)
        elif isinstance(node, ast.Call):
            targets = _string_import_target(node)
        else:
            continue
        for target in targets:
            parts = target.split(".")
            if parts[0] == "train" and len(parts) > 1 and parts[1] not in ALLOWED:
                found.append((node.lineno, target))
    return sorted(found)


def _scanned_files() -> List[Path]:
    return sorted(path for root in SCANNED_DIRS for path in root.rglob("*.py"))


# DECISION plan-2026-12-02T123554-0cf2bb0d/D-017
# This is a SOURCE walk, not an import-time test. The api imports its task and ``train.common`` modules inside methods (so
# ``python -m train help`` stays free of TensorFlow); importing ``train.api`` never reaches those lines, so a test that only
# imports the package passes with a legacy import hiding in a method. Do NOT replace the walk with ``import train.api`` plus a
# ``sys.modules`` check, and do NOT narrow it to module scope.
def test_the_front_door_imports_no_legacy_trainer() -> None:
    """No file under ``src/train/api`` or ``src/train/common`` imports a legacy trainer directory, at any depth."""
    offences = []
    for path in _scanned_files():
        for line, target in legacy_imports(path.read_text(encoding="utf-8"), _package_of(path)):
            offences.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{line} imports {target}")
    assert not offences, "the front door imports a legacy trainer directory:\n" + "\n".join(offences)


def test_the_scan_reads_the_front_door() -> None:
    """The walk covers the tree it names and sees the function-local ``train.common`` imports of a task."""
    files = _scanned_files()
    assert len(files) >= 100
    assert SRC / "train" / "api" / "tasks" / "depth_estimation.py" in files
    assert SRC / "train" / "common" / "depth_run.py" in files
    source = (SRC / "train" / "api" / "tasks" / "depth_estimation.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    local = [
        node
        for func in ast.walk(tree)
        if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(func)
        if isinstance(node, ast.ImportFrom) and node.module == "train.common"
    ]
    assert local, "depth_estimation.py has no function-local `from train.common import ...`: the scan would miss the shape it exists for"


@pytest.mark.parametrize(
    "source",
    [
        "def f():\n    from train.beit.common import load_frozen_tokenizer\n",
        "import train.dino.knn_eval\n",
        "import train.convunext.common as c\n",
        "from train import vit\n",
        "class A:\n    def m(self):\n        if True:\n            from train.depth_anything import train_depth_anything\n",
        "try:\n    from train.energy_transformer.common import EnergyTraceCallback\nexcept ImportError:\n    pass\n",
        "from ...beit import common\n",
        "from ...dino.knn_eval import KNNEvalCallback\n",
        "import importlib\nimportlib.import_module('train.accunet.train_accunet')\n",
        "x = __import__('train.yolo12.train_coco')\n",
        # DECISION plan-2026-12-03T123011-3567d959/D-006
        # ``ALLOWED`` stays {api, common}: the moved trainer directories (``train.models.<name>``) are as forbidden to the front door as the old ones were.
        # Do NOT add ``models`` to the allowed set, and do NOT narrow the check to the old directory names.
        "from train.models.vit import x\n",
        "from train import models\n",
    ],
)
def test_the_scan_flags_each_shape_of_a_legacy_import(source: str) -> None:
    """Module-level, function-local, method-local, branch, ``try``, relative, ``from train import`` and string imports all count."""
    assert legacy_imports(source, "train.api.tasks"), source


@pytest.mark.parametrize(
    "source",
    [
        "import train\n",
        "from train import api, common\n",
        "from train.common import depth_run\n",
        "def f():\n    from train.api.errors import ConfigError\n",
        "from ..dino_args import FAMILY\n",
        "from .. import registry\n",
        "from . import trainer\n",
        "from dl_techniques.models.vision.dino import DINO\n",
        "import importlib\nimportlib.import_module('train.common.depth_run')\n",
        "import importlib\nimportlib.import_module(name)\n",
        '"""Prose naming train.beit.common and train.dino.knn_eval stays prose."""\n# from train.vit import x\n',
    ],
)
def test_the_scan_passes_what_the_front_door_may_import(source: str) -> None:
    """``train.api``, ``train.common``, the package itself, relative imports inside the api, library imports and prose do not count."""
    assert legacy_imports(source, "train.api.tasks") == [], source


# ---------------------------------------------------------------------
# Part (b): no tracked file cites a deleted trainer module
# ---------------------------------------------------------------------

PLAN_TAG = "0cf2bb0d"

# DECISION plan-2026-12-02T123554-0cf2bb0d/D-060
# The list below is a frozen literal, not derived from git at test time: a test cannot see BASE, and a list read from the tree
# would shrink with it. It is ``git diff -M --name-status --diff-filter=DR BASE..13540d351 -- src/train`` without the ``__init__.py``
# files, BASE = ba16da8fb56e4d0fd943be03ac6711b6e2ec895c (``main`` when plan 0cf2bb0d began), 13540d351 = its Step 11. Do NOT
# regenerate it from the tree, and do NOT drop an entry because its name "looks live": a name that is still a real file elsewhere
# is handled by the bare-name rule below, not by removing the module.
DELETED_MODULES: Tuple[str, ...] = (
    "src/train/accunet/train_accunet.py",
    "src/train/beit/common.py",
    "src/train/beit/train_classification.py",
    "src/train/beit/train_mim.py",
    "src/train/beit/train_tokenizer.py",
    "src/train/cliffordnet/train_cliffordnet.py",
    "src/train/convnext/common.py",
    "src/train/convnext/run_stochastic_comparison.py",
    "src/train/convnext/train_convnext_v1.py",
    "src/train/convnext/train_convnext_v2.py",
    "src/train/convunext/common.py",
    "src/train/convunext/train_convunext_segmentation.py",
    "src/train/depth_anything/train_depth_anything.py",
    "src/train/dino/train_dino.py",
    "src/train/energy_transformer/common.py",
    "src/train/energy_transformer/train_classification.py",
    "src/train/energy_transformer/train_masked_completion.py",
    "src/train/resnet/train_resnet.py",
    "src/train/time_series/ets/export.py",
    "src/train/time_series/ets/train_ets.py",
    "src/train/time_series/mdn/export.py",
    "src/train/time_series/mdn/train_mdn.py",
    "src/train/time_series/nbeats/export.py",
    "src/train/time_series/nbeats/train_nbeats.py",
    "src/train/time_series/prism/export.py",
    "src/train/time_series/prism/train_prism.py",
    "src/train/time_series/timestral/train_timestral.py",
    "src/train/time_series/tirex/export.py",
    "src/train/time_series/tirex/train_tirex.py",
    "src/train/time_series/xlstm/export.py",
    "src/train/time_series/xlstm/train_xlstm.py",
    "src/train/vit/train_vit.py",
    "src/train/yolo12/train_coco.py",
    "src/train/dino/knn_eval.py",
    "src/train/convunext/segmentation_viz.py",
)

# DECISION plan-2026-12-03T123011-3567d959/D-005
# The 18 trainer directories plan 3567d959 moved, old path to new, a frozen literal like ``DELETED_MODULES`` (the twin of a deleted module is built from it, so the map must not
# be read from the tree). ``DELETED_MODULES`` is NOT rewritten to the new paths: a module deleted at ``src/train/vit/train_vit.py`` never existed at ``src/train/models/vit/``, and
# rewriting the table would leave every tagged history line unmatched (87 of 234 in the measurement) while the bound still passed. Do NOT derive the package forms from the new
# directories either: they would flag the live ``train.models.vit``.
MOVED_DIRS: Mapping[str, str] = {
    "src/train/vit": "src/train/models/vit",
    "src/train/resnet": "src/train/models/resnet",
    "src/train/beit": "src/train/models/beit",
    "src/train/energy_transformer": "src/train/models/energy_transformer",
    "src/train/dino": "src/train/models/dino",
    "src/train/convunext": "src/train/models/convunext",
    "src/train/accunet": "src/train/models/accunet",
    "src/train/cliffordnet": "src/train/models/cliffordnet",
    "src/train/depth_anything": "src/train/models/depth_anything",
    "src/train/convnext": "src/train/models/convnext",
    "src/train/yolo12": "src/train/models/yolo12",
    "src/train/time_series/nbeats": "src/train/models/nbeats",
    "src/train/time_series/prism": "src/train/models/prism",
    "src/train/time_series/xlstm": "src/train/models/xlstm",
    "src/train/time_series/ets": "src/train/models/ets",
    "src/train/time_series/tirex": "src/train/models/tirex",
    "src/train/time_series/timestral": "src/train/models/timestral",
    "src/train/time_series/mdn": "src/train/models/mdn",
}


def moved_twin(text: str) -> str:
    """Return ``text`` with every moved directory named at its new place, in slash form and dotted form.

    :param text: a path (``src/train/vit/train_vit.py``), a dotted module or a command line naming one.
    :return: the same text with each ``MOVED_DIRS`` old directory replaced by its new one; a text that names none comes back unchanged
        (so a module outside the 18 directories is its own twin). Word-boundary match: ``train/dino_extra`` and ``pretrain/beit_mim`` are not ``train/dino`` and ``train/beit``.
    """
    for old, new in MOVED_DIRS.items():
        for sep in ("/", "."):
            old_form, new_form = (path[len("src/"):].replace("/", sep) for path in (old, new))
            text = re.sub(r"(?<![\w.])" + re.escape(old_form) + r"(?![\w-])", new_form, text)
    return text

#: A name still used as an identifier at HEAD: ``train_dino`` is the api function (``train.api.tasks.dino``), ``train_tokenizer`` the
#: package name of a registered Keras class. They count as a bare citation only as a file name (``train_dino.py``).
LIVE_IDENTIFIERS = frozenset({"train_dino", "train_tokenizer"})

#: Bare file names of deleted modules that are still real file names elsewhere in the tree (measured at HEAD, held by a test).
BARE_NAMES_THAT_ARE_REAL_FILES = frozenset({"common", "export", "knn_eval", "segmentation_viz", "train_classification"})

#: The only file the scan skips: its own table names every deleted module.
EXEMPT_FILES = frozenset({"tests/test_train/test_api/test_the_front_door_imports_no_legacy_trainer.py"})

#: Tagged citing lines per file in the two directories that keep provenance records (frozen parity tables, config headers, the
#: deleted-command tuples). A file not in the map may carry none; a file in it may carry at most its count.
TAGGED_LINES_BY_FILE: Mapping[str, int] = {
"src/train/configs/beit_tokenizer/vq_vae_rotation_imagenette.yaml": 1,
    "src/train/configs/depth_estimation/depth_anything_megadepth.yaml": 1,
    "src/train/configs/dino/dino_v1_imagenette.yaml": 1,
    "src/train/configs/image_classification/beit_imagenette.yaml": 1,
    "src/train/configs/image_classification/cliffordnet_cifar100.yaml": 1,
    "src/train/configs/image_classification/convnext_v1_cifar10.yaml": 1,
    "src/train/configs/image_classification/convnext_v2_cifar10.yaml": 1,
    "src/train/configs/image_classification/energy_transformer_imagenette.yaml": 1,
    "src/train/configs/image_classification/resnet_imagenet.yaml": 1,
    "src/train/configs/image_classification/vit_cifar10.yaml": 1,
    "src/train/configs/image_segmentation/accunet_oxford_pet.yaml": 1,
    "src/train/configs/image_segmentation/convunext_oxford_pet.yaml": 1,
    "src/train/configs/object_detection/yolo12_coco.yaml": 1,
    "src/train/configs/pretrain/beit_mim_imagenette.yaml": 1,
    "src/train/configs/pretrain/et_mim_imagenette.yaml": 1,
    "src/train/configs/time_series_forecasting/ets.yaml": 1,
    "src/train/configs/time_series_forecasting/mdn.yaml": 1,
    "src/train/configs/time_series_forecasting/nbeats.yaml": 1,
    "src/train/configs/time_series_forecasting/prism.yaml": 1,
    "src/train/configs/time_series_forecasting/timestral.yaml": 1,
    "src/train/configs/time_series_forecasting/tirex.yaml": 1,
    "src/train/configs/time_series_forecasting/xlstm.yaml": 1,
    "tests/test_analyzer/test_a_figure_cannot_grow_without_bound.py": 1,
    "tests/test_datasets/test_multi_crop.py": 1,
    "tests/test_losses/test_yolo12_multitask_loss.py": 1,
    "tests/test_models/test_beit/test_the_classifier_summary_prints.py": 1,
    "tests/test_models/test_dino/test_dino_package.py": 3,
    "tests/test_models/test_dino/test_training.py": 1,
    "tests/test_models/test_resnet/test_deep_supervision.py": 1,
    "tests/test_models/test_resnet/test_precision_arm.py": 1,
    "tests/test_models/test_resnet/test_resnet.py": 1,
    "tests/test_models/test_resnet/test_the_readme_deep_supervision_pattern_runs.py": 1,
    "tests/test_train/test_a_broad_handler_outside_main_is_classified.py": 1,
    "tests/test_train/test_a_dataset_reaching_fit_states_its_length.py": 1,
    "tests/test_train/test_a_history_write_follows_the_model_save.py": 1,
    "tests/test_train/test_a_trainer_writes_under_its_output_dir.py": 3,
    "tests/test_train/test_api/accunet_memory_evidence.json": 1,
    "tests/test_train/test_api/seasonal_naive_recorded.json": 1,
    "tests/test_train/test_api/test_beit_mim_reads_a_tokenizer_run.py": 1,
    "tests/test_train/test_api/test_beit_tokenizer_families.py": 2,
    "tests/test_train/test_api/test_depth_task.py": 1,
    "tests/test_train/test_api/test_detection_families.py": 1,
    "tests/test_train/test_api/test_dino_families.py": 1,
    "tests/test_train/test_api/test_dino_task_wiring.py": 1,
    "tests/test_train/test_api/test_every_family_builds_from_its_defaults.py": 2,
    "tests/test_train/test_api/test_forecast_families.py": 1,
    "tests/test_train/test_api/test_pretrain_families.py": 2,
    "tests/test_train/test_api/test_the_forecasting_docs_state_the_numbers_of_the_code.py": 1,
    "tests/test_train/test_api/test_the_imagenet_and_imagenette_recipes.py": 9,
    "tests/test_train/test_api/test_the_readme_commands_run_to_the_claim.py": 20,
    "tests/test_train/test_api/test_the_recipe_reaches_the_run.py": 1,
    "tests/test_train/test_common_args.py": 2,
    "tests/test_train/test_common_image_augment.py": 1,
    "tests/test_train/test_common_load_frozen_tokenizer.py": 1,
    "tests/test_train/test_depth_anything/test_the_target_and_loss_match_the_reference.py": 1,
    "tests/test_train/test_every_trainer_seeds_through_the_shared_helper.py": 1,
    "tests/test_train/test_launchers_select_their_gpu_by_the_d110_rule.py": 1,
    "tests/test_train/test_resnet/test_deep_supervision_helpers_accept_a_subclassed_model.py": 1,
    "tests/test_train/test_the_image_classification_trainers_share_one_ingestion_path.py": 1,
    "tests/test_train/test_the_sgd_weight_decay_has_one_rule.py": 4,
    "tests/test_train/test_the_step2_trainers_read_logits.py": 1,
}

#: Tagged citing lines in every other tracked text file together (markdown and non-test source): measured after step 12.1
#: (135), re-measured 2026-12-10 (133, plan dd446df6) after fefad02b3 and 88feedcc0 removed one tagged line each.
PROSE_TAGGED_LINES_BOUND = 133

_BINARY_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".keras", ".npz", ".npy", ".pt", ".h5", ".zip", ".gz", ".bin", ".pkl",
                    ".ttf", ".woff", ".woff2", ".parquet", ".csv")


def _is_record_file(path: str) -> bool:
    """Files that keep provenance records and are bounded per file: tests and run configs."""
    return path.startswith(("tests/", "src/train/configs/"))


def citation_patterns(modules: Sequence[str], tracked: Iterable[str]) -> Tuple[List[Tuple[str, "re.Pattern[str]"]], Tuple[str, ...]]:
    """Build the citation regexes of the deleted modules.

    :param modules: repo-relative paths of the deleted modules (``src/train/<dir>/<mod>.py``); the module forms also match their :func:`moved_twin`.
    :param tracked: the tracked file paths of the tree being scanned (to find the directories whose files are all gone and the file
        names that are still real).
    :return: ``(patterns, prefilter)``: ``(form, compiled regex)`` pairs with the forms ``command``, ``dotted``, ``slash``,
        ``slash_rel``, ``bare``, ``pkg_dotted`` and ``pkg_slash``, and the substrings one of which a line must hold to be worth matching.
    """
    tracked = list(tracked)
    dirs = {posixpath.dirname(module) for module in modules}
    gone = sorted(d for d in dirs if not any(t.startswith(d + "/") for t in tracked))
    no_python = sorted(d for d in dirs if d not in gone and not any(t.startswith(d + "/") and t.endswith(".py") for t in tracked))
    real_names = {posixpath.basename(t) for t in tracked if t.endswith(".py")}
    stems = {posixpath.basename(module)[:-3] for module in modules}
    bare = sorted(n for n in stems if n + ".py" not in real_names)

    def alt(parts: Iterable[str]) -> str:
        return "(?:" + "|".join(sorted((re.escape(p) for p in parts), key=len, reverse=True)) + ")"

    rels = sorted({m[len("src/"):-3] for module in modules for m in (module, moved_twin(module))})   # train/<dir>/<mod>, old and moved twin
    plain = [n for n in bare if n not in LIVE_IDENTIFIERS]
    live = [n for n in bare if n in LIVE_IDENTIFIERS]
    bare_core = ("(?:" + alt(plain) + r"(?![\w])" + (("|" + alt(live) + r"\.py(?![\w])") if live else "") + ")") if plain else alt(live) + r"\.py(?![\w])"
    specs = [
        ("command", "", alt("python -m " + r.replace("/", ".") for r in rels) + r"(?![\w])"),
        ("dotted", r"(?<![\w])", alt(r.replace("/", ".") for r in rels) + r"(?![\w])"),
        ("slash", r"(?<![\w])(?:src/)?", alt(rels) + r"(?![\w])"),
        ("slash_rel", r"(?<![\w/.-])", alt(r[len("train/"):] + ".py" for r in rels) + r"(?![\w])"),
        ("bare", r"(?<![\w.])", bare_core),
        ("pkg_dotted", r"(?<![\w])", alt(d[len("src/"):].replace("/", ".") for d in gone + no_python) + r"(?![\w])"),
        ("pkg_slash", r"(?<![\w])(?:src/)?", alt(d[len("src/"):] for d in gone) + r"(?![\w])"),
    ]
    # An empty alternation is ``(?:)``, which matches the empty string on every line: a tree in which no deleted module's directory is gone
    # (each keeps its README) has no package-slash citation to find, so the form is left out and not built from nothing.
    if not gone:
        specs = [spec for spec in specs if spec[0] != "pkg_slash"]
    patterns = [(form, re.compile(lookbehind + body)) for form, lookbehind, body in specs]
    prefilter = ("train",) + tuple(n for n in bare if "train" not in n)
    return patterns, prefilter


#: ``git show <rev>:<path>``: an address of a file at a pinned commit, not a pointer into the tree (the rest of its line is still scanned).
GIT_ADDRESS = re.compile(r"git show \S+:\S+")


def citing_lines(text: str, patterns, prefilter: Sequence[str]) -> List[Tuple[int, str, str, bool]]:
    """Return ``(line number, form, matched text, carries the plan tag)`` for each line that cites a deleted module (one row per line)."""
    found = []
    for number, line in enumerate(text.split("\n"), 1):
        scanned = GIT_ADDRESS.sub(" ", line)
        if not any(key in scanned for key in prefilter):
            continue
        for form, pattern in patterns:
            match = pattern.search(scanned)
            if match:
                found.append((number, form, match.group(0), PLAN_TAG in line))
                break
    return found


def judge(rows: Iterable[Tuple[str, int, str, str, bool]], per_file: Mapping[str, int], prose_bound: int) -> List[str]:
    """Apply the exemption rule to ``(path, line, form, matched text, tagged)`` rows and return the problems.

    :param rows: every citing line found, one row per line.
    :param per_file: allowed tagged citing lines per record file (:data:`TAGGED_LINES_BY_FILE`).
    :param prose_bound: allowed tagged citing lines in every other file together.
    :return: one message per violation; empty when the rule holds.
    """
    problems: List[str] = []
    record: Counter = Counter()
    prose = 0
    for path, number, form, hit, tagged in rows:
        if not tagged:
            problems.append(f"{path}:{number} cites the deleted module {hit!r} ({form}); name the config or the commit instead, or drop the line")
        elif _is_record_file(path):
            record[path] += 1
        else:
            prose += 1
    for path, count in sorted(record.items()):
        allowed = per_file.get(path, 0)
        if count > allowed:
            problems.append(f"{path} carries {count} tagged lines that cite a deleted module, its allowance is {allowed} (TAGGED_LINES_BY_FILE)")
    if prose > prose_bound:
        problems.append(f"{prose} tagged lines in markdown and non-test source cite a deleted module, the bound is {prose_bound} (PROSE_TAGGED_LINES_BOUND)")
    return problems


def _tracked_files() -> List[str]:
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout: the tracked file list is unavailable")
    out = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [name for name in out.decode("utf-8").split("\0") if name]


def _in_scope(path: str) -> bool:
    if path in EXEMPT_FILES or path.startswith("plans/") or path.endswith(_BINARY_SUFFIXES):
        return False
    return not path.startswith("research/") or path == "research/roadmap/2026_train_scripts.md"


def scan_tree(tracked: Sequence[str]) -> List[Tuple[str, int, str, str, bool]]:
    """Return the citing rows of every in-scope tracked file."""
    patterns, prefilter = citation_patterns(DELETED_MODULES, tracked)
    rows = []
    for path in tracked:
        if not _in_scope(path):
            continue
        try:
            text = (REPO_ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        rows.extend((path, number, form, hit, tagged) for number, form, hit, tagged in citing_lines(text, patterns, prefilter))
    return rows


def test_no_tracked_file_cites_a_deleted_trainer_module() -> None:
    """Part (b): outside ``plans/`` and ``research/`` nothing cites a deleted module, but on a line that carries the plan tag, within the bounds."""
    problems = judge(scan_tree(_tracked_files()), TAGGED_LINES_BY_FILE, PROSE_TAGGED_LINES_BOUND)
    assert not problems, "a tracked file cites a deleted trainer module:\n" + "\n".join(problems)


def test_the_citation_scan_reads_the_tree() -> None:
    """Not vacuous: the scan sees thousands of files, the frozen table is what the tree no longer holds, and the maps hold only live entries."""
    tracked = _tracked_files()
    assert len([t for t in tracked if _in_scope(t)]) > 2000
    assert len(DELETED_MODULES) == 35 and len(set(DELETED_MODULES)) == 35
    assert not [m for m in DELETED_MODULES if m in set(tracked)], "a module of the deleted table is tracked again"
    assert all(m.startswith("src/train/") and m.endswith(".py") and not m.endswith("__init__.py") for m in DELETED_MODULES)
    assert EXEMPT_FILES == {"tests/test_train/test_api/test_the_front_door_imports_no_legacy_trainer.py"} and all(f in set(tracked) for f in EXEMPT_FILES)
    rows = scan_tree(tracked)
    by_file = Counter(path for path, _, _, _, tagged in rows if tagged and _is_record_file(path))
    assert set(TAGGED_LINES_BY_FILE) == set(by_file), "the map names a file with no tagged citing line, or misses one"
    assert dict(TAGGED_LINES_BY_FILE) == dict(by_file), "a per-file allowance is not the measured count: lower it with the lines"
    assert sum(1 for path, _, _, _, tagged in rows if tagged and not _is_record_file(path)) == PROSE_TAGGED_LINES_BOUND, "the prose bound is the measured count"


def test_a_tree_with_no_gone_directory_has_no_empty_package_pattern() -> None:
    """Every deleted module's directory keeps a tracked README: the package-slash form is left out, not built as an alternation of nothing that matches every line."""
    dirs = {posixpath.dirname(m) for m in DELETED_MODULES}
    tree = [f"{d}/README.md" for d in dirs]
    patterns, prefilter = citation_patterns(DELETED_MODULES, tree)
    assert "pkg_slash" not in [form for form, _ in patterns]
    assert citing_lines("the train log of a run, in src/train/convnext/README.md", patterns, prefilter) == []
    assert citing_lines("package train.vit holds it", patterns, prefilter)[0][1] == "pkg_dotted"            # the dotted package form still counts
    gone_one = citation_patterns(DELETED_MODULES, tree[1:])[0]
    assert "pkg_slash" in [form for form, _ in gone_one]                                                   # control: one gone directory brings it back


def test_a_bare_name_that_is_a_real_file_is_not_a_citation() -> None:
    """Measured, not asserted by hand: the bare names left out are exactly the deleted names that are still real file names at HEAD."""
    tracked = _tracked_files()
    real = {posixpath.basename(t)[:-3] for t in tracked if t.endswith(".py")}
    stems = {posixpath.basename(m)[:-3] for m in DELETED_MODULES}
    assert stems & real == BARE_NAMES_THAT_ARE_REAL_FILES
    text = "see common.py, export.py, knn_eval.py, segmentation_viz.py and train_classification.py in train.common"
    patterns, prefilter = citation_patterns(DELETED_MODULES, tracked)
    assert citing_lines(text, patterns, prefilter) == []
    for name in LIVE_IDENTIFIERS:
        assert any(name in path.read_text(encoding="utf-8") for path in (SRC / "train" / "api").rglob("*.py")), f"{name} is not a live identifier any more"


_FAKE_TREE = ["src/train/gpt2/pretrain.py", "src/train/models/convnext/train_convnext_v2_mae.py", "src/train/models/yolo12/train_multitask.py", "src/train/dino_extra/train_dino_extra.py",
              "src/train/graph_energy_transformer/train_classification.py", "src/train/time_series/deepar/export.py", "src/train/common/knn_eval.py",
              "src/dl_techniques/models/vision/convnext/common.py"]


@pytest.mark.parametrize(
    "line, form",
    [
        ("run python -m train.vit.train_vit --epochs 3", "command"),
        ("import train.convnext.train_convnext_v1 as t", "dotted"),
        ("see src/train/depth_anything/train_depth_anything.py:12", "slash"),
        ("see train/beit/train_mim for it", "slash"),
        ("the file beit/train_tokenizer.py", "slash_rel"),
        ("the script train_ets.py trained it", "bare"),
        ("the script `train_vit` trained it", "bare"),
        ("run_stochastic_comparison drove it", "bare"),
        ("the file train_dino.py", "bare"),
        ("package train.vit holds it", "pkg_dotted"),
        ("under src/train/resnet/ lives", "pkg_slash"),
        ("src/train/dino/knn_eval.py moved", "slash"),
        ("python -m train.time_series.nbeats.export", "command"),
        ("run python -m train.models.vit.train_vit --epochs 3", "command"),                     # the moved twin of a deleted module: it never existed there
        ("import train.models.convnext.train_convnext_v1 as t", "dotted"),
        ("see src/train/models/depth_anything/train_depth_anything.py:12", "slash"),
        ("the file models/beit/train_tokenizer.py", "slash_rel"),
        ("python -m train.convnext.train_convnext_v2_mae --epochs 3", "pkg_dotted"),            # the OLD form of a live moved module
        ("src/train/convnext/README.md", "pkg_slash"),
        ("git show 8b94188fd^:src/train/vit/train_vit.py, then src/train/vit/train_vit.py", "slash"),   # a git address hides nothing else on its line
    ],
)
def test_the_citation_scan_flags_each_form(line: str, form: str) -> None:
    """Each form of each kind of module matches."""
    patterns, prefilter = citation_patterns(DELETED_MODULES, _FAKE_TREE)
    found = citing_lines(line, patterns, prefilter)
    assert found and found[0][1] == form, (line, found)


@pytest.mark.parametrize(
    "line",
    [
        "python -m train.models.convnext.train_convnext_v2_mae --epochs 3",                     # the NEW form of a live moved module
        "python -m train.models.yolo12.train_multitask --help",
        "src/train/models/vit/README.md and the package train.models.vit",
        "dict: `git show 8b94188fd^:src/train/cliffordnet/train_cliffordnet_nlp.py`.",           # a git address names a pinned commit, not a path of the tree
        "the file train_convnext_v2_mae.py",
        "python -m train.graph_energy_transformer.train_classification",
        "src/train/graph_energy_transformer/train_classification.py",
        "python -m train.time_series.deepar.export",
        "from train.common.knn_eval import KNNEvalCallback",
        "from train.api.tasks.dino import train_dino",
        "train_dino(out='x')",
        "package='train_tokenizer'",
        "src/dl_techniques/models/vision/vit/model.py and models/vision/convnext/common.py",
        "the file train_dino_extra.py",
        "python -m train image_classification config=src/train/configs/image_classification/vit_cifar10.yaml",
        "src/train/models/convnext/README.md",
    ],
)
def test_the_citation_scan_passes_what_is_live(line: str) -> None:
    """The retained trainer that shares a prefix, the live identifiers, the real file names, the moved directories at their new place and the front door's own commands are not citations."""
    patterns, prefilter = citation_patterns(DELETED_MODULES, _FAKE_TREE + ["src/train/models/convnext/README.md"])
    assert citing_lines(line, patterns, prefilter) == [], line


def test_the_judge_flags_an_untagged_citation_and_passes_a_tagged_one_inside_its_allowance() -> None:
    """The control (a tagged line inside its file's count passes) and the plants (each way to break the rule fails)."""
    allowance = {"tests/a.py": 2}
    ok = [("tests/a.py", 1, "dotted", "train.vit.train_vit", True), ("tests/a.py", 2, "dotted", "train.vit.train_vit", True), ("README.md", 3, "bare", "train_vit", True)]
    assert judge(ok, allowance, 1) == []                                                      # control
    assert judge(ok + [("README.md", 4, "bare", "train_vit", False)], allowance, 1)           # untagged citation
    assert judge(ok + [("tests/b.py", 1, "bare", "train_vit", True)], allowance, 1)           # tagged line in an unlisted file
    assert judge(ok + [("tests/a.py", 3, "bare", "train_vit", True)], allowance, 1)           # tagged line past a listed file's count
    assert judge(ok + [("README.md", 5, "bare", "train_vit", True)], allowance, 1)            # prose past its bound
    assert judge([("src/train/configs/x.yaml", 1, "bare", "train_vit", True)], allowance, 1)  # a config is a record file, not prose


def test_every_deleted_module_is_flagged_at_its_old_path_and_at_its_moved_twin() -> None:
    """A module deleted at ``src/train/vit/train_vit.py`` never existed at ``src/train/models/vit/``: all 35, in their path and dotted forms, at both places."""
    patterns, prefilter = citation_patterns(DELETED_MODULES, _FAKE_TREE)
    for module in DELETED_MODULES:
        twin = moved_twin(module)
        assert twin != module, module
        for line in (module, twin, twin[len("src/"):-3].replace("/", ".")):
            assert citing_lines(line, patterns, prefilter), line
    assert moved_twin("python -m train.time_series.nbeats.export") == "python -m train.models.nbeats.export"
    assert moved_twin(moved_twin("src/train/vit/train_vit.py")) == "src/train/models/vit/train_vit.py"
    for unmoved in ("src/train/dino_extra/x.py", "pretrain/beit_mim", "src/train/time_series/deepar/export.py", "dl_techniques.train.vit", "train.convunext_x"):
        assert moved_twin(unmoved) == unmoved


def test_the_moved_trainers_sit_where_the_map_says() -> None:
    """The 18 old directories hold no tracked file, each new one holds its README, ``src/train/models`` holds exactly those 18 names and no ``.py`` there reads ``__file__``."""
    # DECISION plan-2026-12-03T123011-3567d959/D-012
    # Twelve ``Path(__file__).parents[N]`` chains in eight other trainer directories find the repo root by depth, and one level deeper they resolve to ``src/`` and write
    # their results to ``src/results/`` without an error. None of them lives in the 18 moved directories; this test keeps it so: a new directory under ``src/train/models`` or a
    # ``__file__`` read in one of its scripts fails here, and the later plan that moves those eight units must change this pin on purpose. Do NOT relax it to "no parents[N]".
    tracked = _tracked_files()
    assert len(MOVED_DIRS) == 18 and len(set(MOVED_DIRS.values())) == 18
    assert [t for t in tracked for old in MOVED_DIRS if t.startswith(old + "/")] == [], "a tracked file is left in an old trainer directory"
    assert [new for new in MOVED_DIRS.values() if f"{new}/README.md" not in set(tracked)] == [], "a moved trainer directory lost its README"
    below = [t[len("src/train/models/"):] for t in tracked if t.startswith("src/train/models/")]
    assert {p.split("/")[0] for p in below if "/" in p} == {new.rsplit("/", 1)[1] for new in MOVED_DIRS.values()}, "src/train/models holds a directory the map does not name"
    assert [p for p in below if "/" not in p] == ["__init__.py"] and (REPO_ROOT / "src/train/models/__init__.py").read_bytes() == b""
    reads = [t for t in tracked if t.startswith("src/train/models/") and t.endswith(".py") and "__file__" in (REPO_ROOT / t).read_text(encoding="utf-8")]
    assert reads == [], f"a script under src/train/models reads __file__ (a depth that moves with the directory): {reads}"
