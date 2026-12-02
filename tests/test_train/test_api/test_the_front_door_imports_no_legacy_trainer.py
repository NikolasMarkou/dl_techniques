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
"""

import ast
from pathlib import Path
from typing import List, Tuple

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
