"""Guard: no docstring or document under ``src/`` presents a removed activation name as live.

The adversarial review of plan-2026-12-09T143156-1f87a838 (WARNING 3) found two outside
documents that still described the API the plan removed: ``window_attention.py`` called
``'adaptive_softmax'`` an alias of ``'adaptive'`` (it raises), and ``layers/ffn/AGENTS.md``
listed ``gelu_tanh.resolve_activation`` (deleted). A grep cannot tell a stale claim from the
sentence that records the removal, so each mention of a removed name must sit within two
lines of a word that says it is gone (``removed``, ``deleted``, ``refused``, ``no longer``,
``SUPERSEDED``, ``not a spelling``, ``is gone``, ``raises``), and the names an ``AGENTS.md``
lists as the contents of an activations module must exist in it.
"""

import importlib
import pathlib
import re

import pytest

import dl_techniques

_SRC = pathlib.Path(dl_techniques.__file__).resolve().parents[1]

#: Quoted spellings that are NOT live (D-012, D-036): the old registry key and the two
#: deleted helpers. A double-quoted ``"adaptive_softmax"`` is the sub-layer NAME and is live.
_REMOVED = re.compile(
    r"'adaptive_softmax'|gelu_tanh\.resolve_activation|expanded_activations\.get_activation"
)
_GONE = re.compile(
    r"removed|deleted|refus|no longer|SUPERSEDED|not a spelling|is gone|are gone|raises|"
    r"unknown|collided|never existed",
    re.IGNORECASE,
)


def _doc_files():
    for path in sorted(_SRC.rglob("*")):
        if path.suffix in {".py", ".md"} and "__pycache__" not in path.parts:
            yield path


def test_every_mention_of_a_removed_name_says_it_is_gone():
    offenders = []
    for path in _doc_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines):
            if not _REMOVED.search(line):
                continue
            window = " ".join(lines[max(0, number - 2): number + 3])
            if not _GONE.search(window):
                offenders.append(f"{path.relative_to(_SRC)}:{number + 1}: {line.strip()[:120]}")
    assert not offenders, "a removed name is presented as live:\n" + "\n".join(offenders)


def test_the_scan_sees_a_stale_claim():
    """Control: the pre-fix sentence of ``window_attention.py`` is caught by the predicate."""
    line = "``'adaptive'`` (a.k.a. ``'adaptive_softmax'``), ``'sparsemax'``, and"
    assert _REMOVED.search(line) and not _GONE.search(line)


_ITEM = re.compile(r"`(dl_techniques\.layers\.activations\.\w+|\.\w+)` \(([^)]*)\)")


def test_the_names_the_ffn_agents_lists_for_the_activation_modules_exist():
    text = (_SRC / "dl_techniques/layers/ffn/AGENTS.md").read_text(encoding="utf-8")
    checked = 0
    for line in text.splitlines():
        if "`dl_techniques.layers.activations.common`" not in line:
            continue
        for module, names in _ITEM.findall(line):
            qualified = (
                module if module.startswith("dl_techniques")
                else "dl_techniques.layers.activations" + module
            )
            owner = importlib.import_module(qualified)
            for name in re.findall(r"`([A-Za-z_][\w.]*)`", names):
                if "." in name:
                    continue
                assert hasattr(owner, name), f"{qualified} has no {name!r}, layers/ffn/AGENTS.md lists it"
                checked += 1
    assert checked >= 6, "the list this test reads moved or changed shape"


def test_window_attention_accepts_every_probability_type_its_docstring_offers():
    from dl_techniques.layers.attention.window_attention import WindowAttention

    doc = " ".join(WindowAttention.__doc__.split())
    offered = re.findall(r"``'(\w+)'``", doc.split(":param probability_type:", 1)[1].split(":type", 1)[0])
    assert {"adaptive", "adaptive_temperature_softmax", "sparsemax", "threshmax", "softmax"} <= set(offered) | {"softmax"}
    refused = {"adaptive_softmax", "routing", "deterministic_routing", "hierarchical", "hierarchical_routing"}
    for name in offered:
        if name in refused:
            with pytest.raises(ValueError):
                WindowAttention(dim=32, window_size=2, num_heads=4, probability_type=name)
        else:
            WindowAttention(dim=32, window_size=2, num_heads=4, probability_type=name)
