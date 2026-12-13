"""Single-claim guard: no module under ``layers/mixtures/`` reads the Keras epsilon global.

``keras.config.epsilon()`` / ``keras.backend.epsilon()`` return a MUTABLE PROCESS
GLOBAL. ``keras.config.set_epsilon(1e-4)`` is routine under ``mixed_float16``, and
a layer that reads it silently changes its own numerics for the rest of the
process. ``radial_basis_function.py`` already refuses the global for exactly this
reason (``_REPULSION_SQRT_EPSILON``); this guard extends that rule to the whole
package, so a future module cannot reintroduce it.

The check parses the AST rather than grepping the text: the module docstrings and
the anchors DISCUSS the global by name (``kmeans.py`` explains why it no longer
uses it, ``radial_basis_function.py`` explains why it never did), and a text grep
would red on a comment. Only a real attribute access counts.
"""

import ast
import pathlib

import pytest

MIXTURES_DIR = (
    pathlib.Path(__file__).resolve().parents[3]
    / "src" / "dl_techniques" / "layers" / "mixtures"
)

_EPSILON_OWNERS = {"config", "backend"}


def _epsilon_reads(path: pathlib.Path):
    """Yield ``(lineno, source)`` for every ``<config|backend>.epsilon`` access."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or node.attr != "epsilon":
            continue
        owner = node.value
        name = owner.id if isinstance(owner, ast.Name) else getattr(owner, "attr", None)
        if name in _EPSILON_OWNERS:
            yield node.lineno, ast.unparse(node)


def _sorted_reads(path: pathlib.Path):
    """``ast.walk`` is breadth-first, so order the hits by line before reporting."""
    return sorted(_epsilon_reads(path))


def _module_files():
    files = sorted(MIXTURES_DIR.glob("*.py"))
    assert files, f"no modules found under {MIXTURES_DIR}"
    return files


@pytest.mark.parametrize("path", _module_files(), ids=lambda p: p.name)
def test_no_mixtures_module_reads_the_keras_epsilon_global(path):
    reads = _sorted_reads(path)
    assert not reads, (
        f"{path.name} reads the mutable Keras epsilon global at "
        f"{[line for line, _ in reads]} ({[src for _, src in reads]}). Use a module "
        f"constant: the global moves under keras.config.set_epsilon() and would "
        f"silently change this layer's numerics process-wide."
    )


def test_the_guard_has_subjects():
    """Guard the guard: a moved package would make the parametrization vacuous."""
    names = {path.name for path in _module_files()}
    assert {
        "base.py", "factory.py", "gmm.py", "kmeans.py", "mean_shift.py",
        "mean_shift_ops.py", "radial_basis_function.py",
    } <= names, f"expected the whole package; found {sorted(names)}"


def test_the_guard_detects_a_real_read(tmp_path):
    """RED proof for the instrument itself: a genuine read must be reported."""
    source = tmp_path / "sample.py"
    source.write_text(
        "import keras\n"
        "EPS = keras.config.epsilon()\n"
        "OTHER = keras.backend.epsilon\n"
        "# keras.config.epsilon() in a comment must NOT count\n"
        "DOC = 'keras.config.epsilon() in a string must NOT count'\n",
        encoding="utf-8",
    )
    reads = _sorted_reads(source)
    assert [line for line, _ in reads] == [2, 3], (
        f"the instrument missed a real read or counted a comment: {reads}"
    )
