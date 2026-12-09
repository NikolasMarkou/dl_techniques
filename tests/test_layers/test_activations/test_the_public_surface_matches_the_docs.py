"""The numbers and lists the activation docs state are the ones the code has.

``src/dl_techniques/layers/activations`` repeated its counts ("43 names", "26 keys",
"47 files", "24 modules") in the package ``README.md``, ``AGENTS.md``, the ``__init__``
docstring and four documents outside the package. Nothing checked them, so they
drifted: ``layers/AGENTS.md`` said 40 names while ``__all__`` held 43, and a constructor
list in ``AGENTS.md`` named one class twice with two different signatures.

The rule this file enforces (plan-2026-12-09T143156-1f87a838 D-017):

* The package's own docs state NO count that the code derives. They name ``__all__`` and
  ``ACTIVATION_REGISTRY`` as the source (``test_the_package_docs_state_no_derived_count``).
* The few counts that live in documents outside the package are asserted here against
  ``len(activations.__all__)`` and ``len(ACTIVATION_REGISTRY)``
  (``test_a_count_quoted_outside_the_package_is_the_code_count``).
* Lists in the docs (registry keys, registered functions, modules, constructor
  defaults, the ``Layer``-suffix and unkeyed-class exceptions, the forbidden-names
  column) are compared with the code that owns them.

This file replaces the ``len(__all__) == 43`` pin that ``test_sigsoftmax.py`` held. A
pinned literal records a number; this file records where the number comes from, so a
new export changes ``__all__`` and the documents that quote it fail together.

Each check is a pure function of ``(text, expected)``; ``TestEachCheckBites`` feeds it a
doc with one number changed and requires a finding. A check that cannot fail would pass
for the wrong reason (a regex that stops matching reads as "no problem").
"""

import ast
import inspect
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import keras
import pytest

from dl_techniques.layers import activations
from dl_techniques.layers.activations import factory

ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "src/dl_techniques/layers/activations"

README = "src/dl_techniques/layers/activations/README.md"
AGENTS = "src/dl_techniques/layers/activations/AGENTS.md"
GUIDE = "src/dl_techniques/layers/activations/GUIDE.md"
PACKAGE_DOCS = (README, AGENTS, GUIDE)

KEYS = "keys"
NAMES = "names"

#: ``(document, regex with ONE capture group, what the number counts)``. Every entry must
#: match exactly once: a reworded sentence fails here instead of silently escaping the check.
QUOTED_OUTSIDE_THE_PACKAGE: Tuple[Tuple[str, str, str], ...] = (
    ("README.md", r"\*\*(\d+) activations\*\* \(`ACTIVATION_REGISTRY`\)", KEYS),
    ("README.md", r"# (\d+) registered activations \(factory\)", KEYS),
    ("src/dl_techniques/layers/README.md", r"and `activations` (\d+)\.", KEYS),
    ("src/dl_techniques/layers/README.md", r"leaky ReLU\. (\d+) factory keys", KEYS),
    ("src/dl_techniques/layers/AGENTS.md", r"\| (\d+) activation types, plus", KEYS),
    ("src/dl_techniques/layers/AGENTS.md", r"`ACTIVATION_REGISTRY` has (\d+) keys", KEYS),
    ("src/dl_techniques/layers/AGENTS.md", r"Curated `__init__` \((\d+) names\)", NAMES),
    ("src/dl_techniques/layers/AGENTS.md", r"`activations` \((\d+) names\)", NAMES),
    (
        "src/dl_techniques/layers/AGENTS.md",
        r"`activations/factory\.py` \| (\d+) \|",
        KEYS,
    ),
)

_NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    "fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty"
)
#: "26 keys", "43 names", "24 `.py` files", "forty-three names", "10 of the 11 functions",
#: "26 layer classes". A bare "83 classes" (a number of softmax classes) is not a count of the code.
COUNT_CLAIM = re.compile(
    rf"\b(?:\d+|{_NUMBER_WORDS})(?:-\w+)?\s+(?:of the \d+\s+)?(?:`?[\w.]+`?\s+)?"
    r"(?:names|keys|files|modules|layer classes|exported classes|functions|methods)\b",
    re.IGNORECASE,
)


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def expected_count(kind: str) -> int:
    return len(factory.ACTIVATION_REGISTRY) if kind == KEYS else len(activations.__all__)


# ----------------------------------------------------------------------- the checks


def quoted_count_problems(text: str, pattern: str, expected: int) -> List[str]:
    """Findings for a count quoted once in ``text``."""
    found = [int(m.group(1)) for m in re.finditer(pattern, text)]
    if len(found) != 1:
        return [f"pattern {pattern!r} matches {len(found)} times, expected once"]
    if found[0] != expected:
        return [f"states {found[0]}, the code has {expected}"]
    return []


def count_claims(text: str) -> List[str]:
    """Every phrase of ``text`` that states how many of something the code holds."""
    return [m.group(0) for m in COUNT_CLAIM.finditer(text)]


def listed_names(line: str) -> Set[str]:
    """Backticked identifiers of ``line`` (a list of keys, functions or classes)."""
    return set(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", line))


def line_starting(text: str, prefix: str) -> str:
    """The one line of ``text`` that starts with ``prefix`` (a list in the docs)."""
    lines = [ln for ln in text.splitlines() if re.sub(r"^\s*[-*]\s+", "", ln).startswith(prefix)]
    assert len(lines) == 1, f"{prefix!r} starts {len(lines)} lines, expected one"
    return lines[0]


def set_difference_problems(documented: Set[str], derived: Set[str]) -> List[str]:
    out = []
    if documented - derived:
        out.append(f"documented but not in the code: {sorted(documented - derived)}")
    if derived - documented:
        out.append(f"in the code but not documented: {sorted(derived - documented)}")
    return out


def split_top_level(arguments: str) -> List[str]:
    """Split ``a=1, b=(2, 3)`` at the commas outside brackets."""
    parts: List[str] = []
    depth = 0
    current = ""
    for ch in arguments:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current.strip())
    return parts


def constructor_problems(paragraph: str, classes: Dict[str, type]) -> List[str]:
    """Compare each ``Name(arg=default, ...)`` of ``paragraph`` with the signature."""
    problems: List[str] = []
    seen: List[str] = []
    for match in re.finditer(r"`([\w/]+)\(([^`]*)\)`", paragraph):
        names, arguments = match.group(1).split("/"), match.group(2)
        for name in names:
            seen.append(name)
            if name not in classes:
                problems.append(f"{name}: not an exported class")
                continue
            parameters = inspect.signature(classes[name].__init__).parameters
            for part in split_top_level(arguments):
                if part == "...":
                    continue
                key, sep, value = part.partition("=")
                key = key.strip()
                if key not in parameters:
                    problems.append(f"{name}: has no parameter {key!r}")
                    continue
                default = parameters[key].default
                if not sep:
                    if default is not inspect.Parameter.empty:
                        problems.append(f"{name}.{key}: documented without a default, has {default!r}")
                    continue
                try:
                    literal = ast.literal_eval(value.strip())
                except (ValueError, SyntaxError):
                    problems.append(f"{name}.{key}: default {value!r} is not a literal")
                    continue
                if default != literal or type(default) is not type(literal):
                    problems.append(f"{name}.{key}: documented {literal!r}, signature {default!r}")
    for name in sorted({n for n in seen if seen.count(n) > 1}):
        problems.append(f"{name}: listed more than once")
    return problems


# ------------------------------------------------------------------ what the code has


def exported_classes() -> Dict[str, type]:
    return {
        n: getattr(activations, n)
        for n in activations.__all__
        if inspect.isclass(getattr(activations, n))
    }


def exported_functions() -> Dict[str, object]:
    return {
        n: getattr(activations, n)
        for n in activations.__all__
        if callable(getattr(activations, n)) and not inspect.isclass(getattr(activations, n))
    }


def registered_functions() -> Set[str]:
    """Exported plain callables Keras knows under a ``package>name`` key."""
    return {
        n
        for n, fn in exported_functions().items()
        if ">" in keras.saving.get_registered_name(fn)
    }


def classes_without_a_registry_key() -> Set[str]:
    behind_a_key = {entry["class"] for entry in factory.ACTIVATION_REGISTRY.values()}
    return {n for n, c in exported_classes().items() if c not in behind_a_key}


_KERAS_BASE_ARGUMENTS = {"self", "kwargs", "activity_regularizer", "trainable", "dtype", "autocast", "name"}


def own_arguments(cls: type) -> List[str]:
    return [p for p in inspect.signature(cls.__init__).parameters if p not in _KERAS_BASE_ARGUMENTS]


# ----------------------------------------------------------------------------- tests


class TestTheCountsLiveInTheCodeNotInTheProse:
    @pytest.mark.parametrize(("document", "pattern", "kind"), QUOTED_OUTSIDE_THE_PACKAGE)
    def test_a_count_quoted_outside_the_package_is_the_code_count(self, document, pattern, kind):
        problems = quoted_count_problems(read(document), pattern, expected_count(kind))
        assert not problems, f"{document}: {problems}"

    @pytest.mark.parametrize("document", PACKAGE_DOCS)
    def test_the_package_docs_state_no_derived_count(self, document):
        found = count_claims(read(document))
        assert not found, (
            f"{document} states a count the code derives; name `__all__` or "
            f"`ACTIVATION_REGISTRY` as the source instead: {found}"
        )

    def test_the_init_docstring_states_no_derived_count(self):
        found = count_claims(activations.__doc__ or "")
        assert not found, f"the __init__ docstring states a count: {found}"

    def test_the_two_sources_are_not_empty(self):
        # A vacuous source would make every comparison above pass for the wrong reason.
        assert len(activations.__all__) > 20
        assert len(factory.ACTIVATION_REGISTRY) > 20


class TestTheListsInTheDocsAreTheListsInTheCode:
    @pytest.mark.parametrize(("document", "prefix"), ((README, "Registry keys:"), (AGENTS, "Registered keys")))
    def test_the_registry_keys_listed_are_the_registry(self, document, prefix):
        documented = listed_names(line_starting(read(document), prefix))
        problems = set_difference_problems(documented, set(factory.ACTIVATION_REGISTRY))
        assert not problems, f"{document}: {problems}"

    def test_the_registry_keys_are_the_activation_type_literal(self):
        from typing import get_args

        assert set(get_args(factory.ActivationType)) == set(factory.ACTIVATION_REGISTRY)

    def test_the_registered_functions_listed_are_the_registered_functions(self):
        line = line_starting(read(README), "**Registered functions**")
        problems = set_difference_problems(listed_names(line.split(":", 1)[1].split(".")[0]), registered_functions())
        assert not problems, problems

    def test_every_module_of_the_package_is_named_in_the_readme_and_agents(self):
        modules = {p.name for p in PKG.glob("*.py")}
        for document in (README, AGENTS):
            named = set(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*\.py)`", read(document)))
            assert not modules - named, f"{document} does not name {sorted(modules - named)}"

    def test_every_module_the_readme_files_section_lists_exists(self):
        files = [ln for ln in read(README).splitlines() if re.match(r"- `\w+\.py`", ln)]
        assert files, "the README has no Files section any more"
        named = set()
        for line in files:
            head = line.split(" - ", 1)[0]
            named |= set(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*\.py)`", head))
        missing = sorted(n for n in named if not (PKG / n).is_file())
        assert not missing, f"README lists modules that do not exist: {missing}"

    def test_every_exported_name_is_named_in_the_readme_or_agents(self):
        text = read(README) + read(AGENTS)
        named = {
            word
            for span in re.findall(r"`([^`\n]+)`", text)
            for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", span)
        }
        missing = sorted(set(activations.__all__) - named)
        assert not missing, f"exported but named in neither document: {missing}"

    def test_the_constructor_defaults_in_agents_are_the_signatures(self):
        text = read(AGENTS)
        start = text.index("Layer constructors (defaults")
        paragraph = text[start: text.index("\n\n", start)]
        problems = constructor_problems(paragraph, exported_classes())
        assert not problems, problems

    def test_every_class_with_arguments_of_its_own_has_a_constructor_entry(self):
        text = read(AGENTS)
        start = text.index("Layer constructors (defaults")
        paragraph = text[start: text.index("\n\n", start)]
        documented = set()
        for match in re.finditer(r"`([\w/]+)\(", paragraph):
            documented |= set(match.group(1).split("/"))
        missing = sorted(
            n for n, c in exported_classes().items()
            if own_arguments(c) and n not in documented
        )
        assert not missing, f"classes with constructor arguments and no entry: {missing}"

    def test_every_test_and_source_path_the_docs_cite_exists(self):
        problems = []
        for document in PACKAGE_DOCS:
            for token in re.findall(r"`((?:tests|src)/[^`\s]+)`", read(document)):
                path = re.sub(r"(::\w+|:\d+(?:-\d+)?)$", "", token).rstrip("/")
                if not (ROOT / path).exists():
                    problems.append(f"{document}: {token}")
        assert not problems, problems

    def test_every_test_file_the_docs_name_alone_exists(self):
        tests = {p.name for p in (ROOT / "tests").rglob("test_*.py")}
        problems = []
        for document in PACKAGE_DOCS:
            for name in re.findall(r"`(test_[A-Za-z0-9_]+\.py)`", read(document)):
                if name not in tests:
                    problems.append(f"{document}: {name}")
        assert not problems, problems


class TestTheGuideRulesDescribeTheExports:
    def test_the_layer_suffix_exceptions_are_the_exported_classes_ending_in_layer(self):
        documented = listed_names(line_starting(read(GUIDE), "Legacy `Layer` suffix"))
        derived = {n for n in exported_classes() if n.endswith("Layer")}
        # `Layer` alone is the word the sentence is about, not a class name.
        problems = set_difference_problems(
            {n for n in documented if n.endswith("Layer") and n != "Layer"}, derived
        )
        assert not problems, problems

    def test_the_unkeyed_classes_are_the_exported_classes_behind_no_registry_key(self):
        line = line_starting(read(GUIDE), "Registered but not keyed")
        documented = listed_names(line.split("):", 1)[1].split(". ")[0])
        problems = set_difference_problems(documented, classes_without_a_registry_key())
        assert not problems, problems

    def test_no_constructor_uses_a_forbidden_name(self):
        rows = [ln for ln in read(GUIDE).splitlines() if ln.startswith("| ") and "Forbidden" not in ln]
        forbidden = set()
        for row in rows:
            cells = [c.strip() for c in row.strip("|").split("|")]
            if len(cells) >= 3:
                forbidden |= listed_names(cells[2])
        assert {"eps", "dim", "channel_axis", "min_val", "mask"} <= forbidden, forbidden
        used = {
            f"{name}.{argument}"
            for name, cls in exported_classes().items()
            for argument in inspect.signature(cls.__init__).parameters
            if argument in forbidden
        }
        assert not used, f"constructor arguments with a forbidden name: {sorted(used)}"

    def test_the_word_mask_is_reserved_for_keras_in_every_call_signature(self):
        offenders = sorted(
            name
            for name, cls in exported_classes().items()
            if issubclass(cls, keras.layers.Layer)
            and "mask" in inspect.signature(cls.call).parameters
        )
        assert not offenders, f"call() takes a parameter named mask: {offenders}"

    def test_the_two_exception_sets_are_not_vacuous(self):
        assert {"SquashLayer", "MonotonicityLayer", "RoutingProbabilitiesLayer"} <= set(activations.__all__)
        assert {"ProbabilityOutput", "ExactLeakyReLU"} == classes_without_a_registry_key()


class TestEachCheckBites:
    """One number or name is changed in the real document text; the check must object."""

    @pytest.mark.parametrize(("document", "pattern", "kind"), QUOTED_OUTSIDE_THE_PACKAGE)
    def test_a_wrong_quoted_count_is_found(self, document, pattern, kind):
        text = read(document)
        match = re.search(pattern, text)
        assert match, f"{document}: {pattern!r} no longer matches"
        wrong = text[: match.start(1)] + str(int(match.group(1)) + 1) + text[match.end(1):]
        assert quoted_count_problems(wrong, pattern, expected_count(kind))

    def test_a_reworded_sentence_is_found(self):
        document, pattern, kind = QUOTED_OUTSIDE_THE_PACKAGE[0]
        assert quoted_count_problems("nothing here", pattern, expected_count(kind))

    @pytest.mark.parametrize("phrase", ["43 names", "26 keys", "24 `.py` files", "forty-three names",
                                        "10 of the 11 functions", "6 methods"])
    def test_a_derived_count_in_prose_is_found(self, phrase):
        assert count_claims(f"The package has {phrase} in it.")

    def test_prose_without_a_count_is_not_flagged(self):
        assert not count_claims("`__all__` is the source of the names; `ACTIVATION_REGISTRY` of the keys.")

    def test_a_missing_and_an_extra_key_are_found(self):
        keys = set(factory.ACTIVATION_REGISTRY)
        assert set_difference_problems(keys - {"mish"}, keys)
        assert set_difference_problems(keys | {"not_a_key"}, keys)

    def test_a_wrong_default_a_phantom_argument_and_a_duplicate_are_found(self):
        classes = exported_classes()
        assert constructor_problems("`GoLU(alpha=2.0)`", classes)
        assert constructor_problems("`GoLU(not_an_argument=1)`", classes)
        assert constructor_problems("`GoLU(alpha=1.0)`, `GoLU(beta=1.0)`", classes)
        assert not constructor_problems("`GoLU(alpha=1.0, beta=1.0, gamma=1.0)`", classes)

    def test_a_float_written_for_an_int_default_is_found(self):
        assert constructor_problems("`ReLUK(k=3.0)`", exported_classes())
        assert not constructor_problems("`ReLUK(k=3)`", exported_classes())

    def test_the_doc_text_is_read_from_the_repository_not_from_a_copy(self):
        assert PKG.is_dir() and (ROOT / README).is_file()
        assert len(read(README)) > 1000
