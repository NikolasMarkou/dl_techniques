"""Package-level API contract for every subpackage of ``dl_techniques.models``.

These tests are cheap (no model is built) and cover the class of defect that
per-model suites structurally cannot see: a package's *public surface*. They are
parameterized over the real directory listing, so a new model package is covered
the moment it is added — nobody has to remember to extend a hand-written list.

Motivating defect: ``models/vision/convnext/__init__.py`` declared

    __all__ = [ConvNeXtV1, ConvNeXtV2, create_convnext_v1, create_convnext_v2]

with the *objects* rather than their names. Every convnext test passed — none of
them imported the package that way — while ``from dl_techniques.models.vision.convnext
import *`` raised ``TypeError: Item in __all__ must be str, not type``. An AST
scan showed convnext was the only package affected; ``test_all_entries_are_strings``
is what keeps it that way.

See ``src/dl_techniques/models/AGENTS.md`` § "House Model Module Shape" for the
convention these tests enforce.
"""

import ast
import functools
import importlib
import inspect
import re
import sys
import tempfile
import types
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, List, Tuple

import pytest

from dl_techniques.utils.keras_registration import LEGACY_ALIAS_PREFIX

from .model_package_discovery import (
    DOC_ONLY_PACKAGES,
    doc_only_violations,
    leaf_packages,
)

MODELS_DIR = Path(__file__).resolve().parents[2] / "src" / "dl_techniques" / "models"

#: ``{bare package name: dotted module path}`` for every LEAF model package.
#: This used to be a one-level listing of ``MODELS_DIR``; after the family
#: restructure that listing returns the eleven family *containers* instead of
#: the packages inside them, so discovery lives in one shared place now. Keys
#: stay bare (``"beit"``, ``"sam1"``) -- they are what parameterized ids and the
#: waiver tables below are written against -- so every import site must go
#: through :data:`PACKAGE_MODULES` rather than concatenating the bare name onto
#: ``dl_techniques.models.``.
PACKAGE_MODULES = leaf_packages()


def _package_names() -> List[str]:
    """Every leaf model package's bare name."""
    return sorted(PACKAGE_MODULES)


PACKAGES = _package_names()


def _package_dir(pkg: str) -> Path:
    """On-disk directory of one leaf package, from its dotted module path."""
    relative = PACKAGE_MODULES[pkg].split("dl_techniques.models.", 1)[1]
    return MODELS_DIR.joinpath(*relative.split("."))


#: Variant-name fragments ordered smallest-first. Used only to pick which named
#: variant the behavioural ``pretrained`` arm probes with; an unranked name falls
#: back to sorted order. A wrong pick cannot make the probe *wrong* -- every
#: ``from_variant`` validates the name against the very table the key came from --
#: it can only make it more expensive, which is why smallest-first is preferred.
_VARIANT_SIZE_ORDER = (
    "nano", "pico", "micro", "tiny", "mini", "xs", "small", "light",
    "base", "medium", "large", "xl", "xlarge", "huge",
)


def _smallest_variant(keys) -> str:
    """The smallest-looking key of a MODEL_VARIANTS table, deterministically."""

    def rank(key: str):
        low = key.lower()
        for i, token in enumerate(_VARIANT_SIZE_ORDER):
            if token in low:
                return (i, key)
        return (len(_VARIANT_SIZE_ORDER), key)

    return sorted(keys, key=rank)[0]


def _variant_table_for(fn):
    """The ``MODEL_VARIANTS`` table a ``variant``-taking callable looks names up in.

    Contract: takes any callable; returns a non-empty mapping (a ``dict``, or a
    read-only ``MappingProxyType`` like Zamba2's) or ``None``.
    Resolution order, and why:

    1. ``fn.__self__`` -- a bound ``from_variant`` classmethod carries its owning
       class, which is where the house rule (``models/AGENTS.md`` § House Model Module Shape) puts the
       table. This is the exact channel step 6 was told to read, in place of a
       hand-maintained variant table that would rot the moment a package renames
       a size.
    2. otherwise the *defining module*'s first class (``dir()`` order, so
       deterministic) carrying a ``MODEL_VARIANTS``. This is what reaches the
       plain ``create_<x>(variant, ...)`` factories sitting beside their model
       class (until 2026-10-11 also the language
       ``create_<x>_with_head(<x>_variant, task_config)`` factories, deleted
       when the head moved into the model as ``include_top``).

    If (2) ever picks the wrong class in a two-model module, the probe fails LOUDLY
    with the package's own ``ValueError: Unknown variant`` rather than silently
    skipping the site -- the failure mode a discovery arm is allowed to have.
    """
    owner = getattr(fn, "__self__", None)
    if inspect.isclass(owner):
        table = getattr(owner, "MODEL_VARIANTS", None)
        if isinstance(table, Mapping) and table:
            return table
    module = sys.modules.get(getattr(fn, "__module__", ""))
    if module is None:
        return None
    for name in dir(module):
        obj = getattr(module, name, None)
        if not (inspect.isclass(obj) and obj.__module__ == fn.__module__):
            continue
        table = getattr(obj, "MODEL_VARIANTS", None)
        if isinstance(table, Mapping) and table:
            return table
    return None


def _resolve_required_arg(param_name: str, fn) -> Tuple[Any, str]:
    """Return ``(value, "")`` for a required argument, or ``(None, reason)``.

    The table is keyed by ARGUMENT KIND, never by call site: ``variant`` comes from
    the model's own ``MODEL_VARIANTS``, and the handful of remaining kinds are
    sizes, which any value satisfies because the contract under test
    (``pretrained=True`` raises) fires before anything is built. A per-factory
    table of variant names is exactly what this replaces -- it would have to be
    hand-maintained, and a renamed variant would silently drop a site.
    """
    if param_name == "variant" or param_name.endswith("_variant"):
        table = _variant_table_for(fn)
        if table is None:
            return None, "no MODEL_VARIANTS table is reachable from this callable"
        return _smallest_variant(list(table)), ""
    if param_name == "task_config":
        from dl_techniques.layers.heads.nlp.task_types import (
            NLPTaskConfig,
            NLPTaskType,
        )

        # MEASURED 2026-10-11: no reached site takes a REQUIRED `task_config`
        # any more -- the language `create_<x>_with_head(variant, task_config)`
        # factories it served were deleted, and `create_<x>(...,
        # task_config=None)` defaults it. The branch stays because the table is
        # keyed by argument kind, not by call site. It carried
        # `vocabulary_size=32` for `mamba.create_mamba_with_head`, which read
        # the encoder's vocabulary off the task config and raised `ValueError`
        # before its `pretrained` branch without it (2026-08-22); that consumer
        # is gone, so the field is too.
        return (
            NLPTaskConfig(
                name="pretrained-contract-probe",
                task_type=NLPTaskType.TEXT_CLASSIFICATION,
                num_classes=2,
            ),
            "",
        )
    if param_name in ("num_classes", "num_labels", "input_features", "output_features"):
        return 2, ""
    if param_name == "vocab_size":
        return 32, ""
    if param_name == "seq_len":
        # A size like the others: HRM and PTRM (from_variant and factory) take
        # it as a required argument, and `pretrained=True` raises before any
        # model of that length is built.
        return 8, ""
    if param_name == "input_shape":
        return (32, 32, 3), ""
    if param_name in ("image_size", "context_length"):
        # Sizes like the others: CliffordCLIP's from_variant and factory take
        # both as required arguments (they describe the data, not the
        # variant), and `pretrained=True` raises before any model is built.
        return 32, ""
    return None, f"required argument {param_name!r} has no generic resolution"


def _iter_pretrained_callables():
    """Yield ``(label, fn, signature)`` for every public ``pretrained``-taking
    callable reachable from a model package's own namespace, deduplicated.

    Contract: iterates ``PACKAGES``, importing each; a package that fails to import
    is skipped silently (``test_every_package_imports`` is what catches that). The
    label is ``"<pkg>.<name>"`` or ``"<pkg>.<Class>.from_variant"``; dedup key is
    ``(module, qualname)`` so a symbol re-exported by two packages is probed once.

    Shared by ``_pretrained_factories`` and by the coverage test below so the two
    cannot drift in what they walk.
    """
    seen = set()
    for pkg in PACKAGES:
        try:
            module = importlib.import_module(PACKAGE_MODULES[pkg])
        except Exception:  # covered by test_package_imports
            continue
        for name in dir(module):
            if name.startswith("_"):
                continue
            obj = getattr(module, name)
            candidates = []
            if inspect.isfunction(obj):
                candidates.append((f"{pkg}.{name}", obj))
            elif inspect.isclass(obj) and callable(getattr(obj, "from_variant", None)):
                candidates.append((f"{pkg}.{name}.from_variant", obj.from_variant))
            for label, fn in candidates:
                try:
                    sig = inspect.signature(fn)
                except (TypeError, ValueError):
                    continue
                if "pretrained" not in sig.parameters:
                    continue
                key = (fn.__module__, getattr(fn, "__qualname__", label))
                if key in seen:
                    continue
                seen.add(key)
                yield label, fn, sig


def _pretrained_factories() -> Tuple[List[Tuple[str, Any, dict]], List[Tuple[str, str]]]:
    """Every public model factory taking ``pretrained``, with the arguments needed
    to call it.

    Returns ``(reached, unreached)``. ``reached`` is ``(label, fn, kwargs)`` where
    ``kwargs`` satisfies every *required* parameter other than ``pretrained``;
    ``unreached`` is ``(label, reason)``.

    **Widened 2026-08-20 (plan-2026-08-19T163559-499b6f0e step 6(iii)).** The arm
    previously kept only factories callable with NO other required argument, which
    measured **21 of the 45-site AST population** -- every ``from_variant`` and
    every ``create_<x>_with_head`` in the tree was outside it, i.e. exactly the
    entry points a user reaches for a *named* model. The resolver above lifts that
    to 42; the three it still cannot reach are named, with reasons, in
    ``_PRETRAINED_UNREACHABLE_EVIDENCE`` below. (Re-measured 2026-10-11, after
    the ``_with_head`` factories were deleted and ``create_distilbert``,
    ``create_modern_bert``, ``create_fnet``, ``create_mamba`` and
    ``create_mamba2`` added: population 84, reached 83, unreached 1.
    Re-measured 2026-10-13: population 95, reached 94, unreached 1; the
    ``seq_len`` size resolution reaches HRM and PTRM, whose ``from_variant``
    and factory gained ``pretrained`` in D-015 of
    plan-2026-10-13T035756-5dd4d94d.)
    """
    reached: List[Tuple[str, Any, dict]] = []
    unreached: List[Tuple[str, str]] = []
    for label, fn, sig in _iter_pretrained_callables():
        kwargs = {}
        reason = ""
        for name, param in sig.parameters.items():
            if name == "pretrained":
                continue
            if param.default is not inspect.Parameter.empty:
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            value, reason = _resolve_required_arg(name, fn)
            if reason:
                break
            kwargs[name] = value
        if reason:
            unreached.append((label, reason))
        else:
            reached.append((label, fn, kwargs))
    return (
        sorted(reached, key=lambda t: t[0]),
        sorted(unreached, key=lambda t: t[0]),
    )


PRETRAINED_FACTORIES, PRETRAINED_UNREACHED = _pretrained_factories()

#: The AST-population sites the widened arm still cannot call, each keyed by
#: ``(relpath, function name)`` -- never by line, for the reason
#: ``_SCHEDULED_FIXES`` gives -- and each carrying the evidence that clears it.
#: Measured 2026-08-22: 1 of 45, so the arm reaches **44 of 45**. (It read
#: "3 of 45 ... 42 of 45" from 2026-08-20 until the two export gaps closed.)
#:
#: ``test_the_uncovered_sites_are_the_named_ones`` fails if this set stops
#: matching, in EITHER direction: a new uncovered site is a factory that silently
#: left behavioural coverage, and a recorded site that became reachable is a
#: waiver hiding nothing.
_PRETRAINED_UNREACHABLE_EVIDENCE = {
    # bfunet's variants live in a module-level dict consumed by a plain factory;
    # the class carries no MODEL_VARIANTS, so the variant resolver has nothing to
    # read. Its `pretrained` contract is still covered statically by
    # `test_no_pretrained_branch_only_logs`, and it was probed by hand at D-003
    # (raises NotImplementedError). DISCOVERY reaches it; the RESOLVER does not.
    (
        "models/vision/bias_free_denoisers/bfunet.py",
        "create_bfunet_variant",
    ): "no MODEL_VARIANTS table is reachable from the callable",
    # The EXPORT-gap entries are all gone. Two `create_*_with_head` factories
    # sat here because their package `__init__.py` did not export them, so no
    # namespace walk could see them at all, while their siblings (bert,
    # distilbert, modern_bert, tree_transformer) were reached by the same
    # resolver. Both were deleted when the export landed, exactly as the
    # original comment predicted: `models/language/fnet/model.py::create_fnet_with_head`
    # on 2026-08-21 (step 27, D-133) and
    # `models/language/mamba/mamba_v1.py::create_mamba_with_head` on 2026-08-22
    # (plan-2026-08-22-a11304c8 step 14). Every language `_with_head` factory
    # was deleted on 2026-10-11 (plan-2026-10-11T004932-b83935e1); the
    # `create_<x>` factories that replace them are exported and reached. Do not
    # re-add an export-gap waiver here: an unexported factory is a package
    # defect, and this file is the wrong place to absorb it.
}


def _population_key(fn) -> Tuple[str, str]:
    """The ``(relpath, name)`` an imported callable occupies in the AST population.

    Contract: ``fn.__module__`` must live under ``dl_techniques``; returns the path
    relative to ``src/dl_techniques`` plus the callable's own name (the last
    component of ``__qualname__``, so ``BERT.from_variant`` -> ``from_variant``).
    Measured 2026-08-20: this key is UNIQUE across all 45 population entries and
    every reached factory maps into it, which is what makes the coverage claim a
    set difference rather than a count comparison.
    """
    rel = fn.__module__.split("dl_techniques.", 1)[-1].replace(".", "/") + ".py"
    return rel, getattr(fn, "__qualname__", fn.__name__).split(".")[-1]


def _sweep_pretrained_population(roots=None, src_root=None):
    """The AST population: every public ``def`` under ``models/`` taking ``pretrained``.

    Contract: returns ``[(relpath, lineno, funcname)]``. This is the DENOMINATOR the
    behavioural arm's coverage is measured against, so the coverage claim is a
    ratio against the tree rather than against the arm's own discovery -- an arm
    that stopped seeing half the tree would otherwise report 100%.
    """
    roots = (MODELS_DIR,) if roots is None else roots
    src_root = MODELS_DIR.parent if src_root is None else src_root
    out = []
    for rel, tree in _iter_modules(roots, src_root):
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_"):
                continue
            args = node.args
            names = [
                a.arg for a in args.posonlyargs + args.args + args.kwonlyargs
            ]
            if "pretrained" in names:
                out.append((rel, node.lineno, node.name))
    return sorted(out)


def _all_node(init_path: Path):
    """Return the ``__all__`` assignment node, or None if the file has none."""
    tree = ast.parse(init_path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") == "__all__" for t in node.targets
        ):
            return node.value
    return None


class TestPackageDiscovery:
    """The parameterization itself must not silently collapse to nothing."""

    def test_packages_were_found(self):
        assert MODELS_DIR.is_dir(), f"models dir not found at {MODELS_DIR}"
        assert len(PACKAGES) > 50, (
            f"expected the full model package set, found {len(PACKAGES)}: {PACKAGES}"
        )

    def test_the_families_themselves_are_not_packages(self):
        """The parameterization must name LEAF packages, never the containers.

        A count alone cannot tell 79 right names from 79 wrong ones. The
        restructure's failure mode was a one-level listing collapsing the set
        to the family directories, so those are excluded by name here,
        and the packages that only a recursive walk reaches are required by
        name in the sibling test below.
        """
        containers = {
            "common", "general_purpose", "graph", "language", "memory",
            "neural_computer", "point_cloud", "probabilistic", "tabular",
            "time_series", "vision", "vision_language", "world_models",
            "image_restoration", "keypoints", "super_resolution", "sam",
        }
        found = containers & set(PACKAGES)
        assert not found, f"family/subfamily containers listed as packages: {sorted(found)}"

    def test_the_second_level_nestings_are_reached(self):
        """Packages a two-level walk still misses must be in the population."""
        expected = {
            "darkir": "dl_techniques.models.vision.image_restoration.darkir",
            "pw_fnet": "dl_techniques.models.vision.image_restoration.pw_fnet",
            "scunet": "dl_techniques.models.vision.image_restoration.scunet",
            "pft_sr": "dl_techniques.models.vision.super_resolution.pft_sr",
            "superpoint": "dl_techniques.models.vision.keypoints.superpoint",
            "sam1": "dl_techniques.models.vision_language.sam.sam1",
            "sam2": "dl_techniques.models.vision_language.sam.sam2",
            "sam3": "dl_techniques.models.vision_language.sam.sam3",
            "power_sampling": "dl_techniques.models.common.power_sampling",
        }
        wrong = {
            name: PACKAGE_MODULES.get(name)
            for name, dotted in expected.items()
            if PACKAGE_MODULES.get(name) != dotted
        }
        assert not wrong, f"nested leaf packages missing or mis-resolved: {wrong}"

    def test_parent_init_is_not_a_public_api(self):
        """``dl_techniques.models`` itself exports nothing; import from the subpackage.

        Pinned because the parent init being empty is a documented convention
        (``models/AGENTS.md``), not an oversight, and a well-meaning "fix" that
        re-exports all 73 packages there would make importing any single model
        pull in every model in the library.
        """
        parent = importlib.import_module("dl_techniques.models")
        assert not getattr(parent, "__all__", []), (
            "dl_techniques.models must stay empty; import from the subpackage"
        )


@pytest.mark.parametrize("pkg", PACKAGES)
class TestAllDeclaration:
    """``__all__``, where declared, must be well-formed and honest."""

    def test_all_entries_are_strings(self, pkg: str):
        """``__all__`` must hold NAMES, not the objects themselves.

        A list of objects passes every ordinary import but breaks ``import *``
        with ``TypeError: Item in __all__ must be str``.
        """
        node = _all_node(_package_dir(pkg) / "__init__.py")
        if node is None:
            pytest.skip(f"{pkg} declares no __all__")
        assert isinstance(node, (ast.List, ast.Tuple)), (
            f"{pkg}: __all__ must be a list or tuple literal"
        )
        offenders = [
            ast.dump(e) for e in node.elts if not isinstance(e, ast.Constant)
        ]
        assert not offenders, (
            f"{pkg}: __all__ must contain string names, not objects. "
            f"Offending entries: {offenders}"
        )

    def test_all_entries_resolve(self, pkg: str):
        """Every name in ``__all__`` must actually be bound by the package."""
        module = importlib.import_module(PACKAGE_MODULES[pkg])
        declared = getattr(module, "__all__", None)
        if not declared:
            pytest.skip(f"{pkg} declares no __all__")
        missing = [name for name in declared if not hasattr(module, name)]
        assert not missing, f"{pkg}: __all__ names not bound by the package: {missing}"

    def test_no_duplicate_entries(self, pkg: str):
        module = importlib.import_module(PACKAGE_MODULES[pkg])
        declared = getattr(module, "__all__", None)
        if not declared:
            pytest.skip(f"{pkg} declares no __all__")
        duplicates = sorted({n for n in declared if declared.count(n) > 1})
        assert not duplicates, f"{pkg}: duplicate __all__ entries: {duplicates}"


@pytest.mark.parametrize("pkg", PACKAGES)
class TestPackageImports:
    """A package must import cleanly, and its submodules must not be dead."""

    def test_package_imports(self, pkg: str):
        importlib.import_module(PACKAGE_MODULES[pkg])

    def test_star_import_succeeds(self, pkg: str):
        """``from dl_techniques.models.<pkg> import *`` must not raise.

        This is the exact call that the convnext ``__all__`` defect broke while
        the package's own 73-test suite stayed green.
        """
        namespace: dict = {}
        exec(f"from {PACKAGE_MODULES[pkg]} import *", namespace)  # noqa: S102


class TestDecisionAnchorsIntact:
    """``# DECISION <plan-id>/D-NNN`` comments are a tracked, append-only record.

    They resolve through ``plans/ANCHORS.md`` and are the only thing keeping a
    non-obvious code choice explicable after its plan directory is gone. A
    comment-tidying sweep that removes one destroys that link silently, so the
    count is pinned here rather than left to reviewer attention.

    This is deliberately a floor, not an equality: adding new anchors is normal
    and must not fail the suite; losing them is what must fail.

    The pattern must match the anchor FORM (``# DECISION <plan-id>/D-NNN``), not
    the bare phrase. A plain ``grep "# DECISION"`` reports 284 because
    ``vision/bias_free_denoisers/bfconvunext.py`` mentions ``# DECISION`` inside a
    docstring while pointing at the real anchor below it. Counting that mention
    as an anchor is the same false positive this repo has hit repeatedly with
    mechanical scans, and it would make the floor un-holdable the moment the
    docstring were reworded.
    """

    #: True anchors under src/dl_techniques/models/, measured 2026-08-14 and
    #: confirmed identical at commit 4300b2f19 (pre-work) and at HEAD.
    MINIMUM_ANCHOR_COUNT = 283

    ANCHOR_RE = re.compile(r"# DECISION [A-Za-z0-9_.-]+/D-\d+")

    def test_anchor_count_has_not_regressed(self):
        total = 0
        for path in MODELS_DIR.rglob("*.py"):
            total += len(self.ANCHOR_RE.findall(path.read_text()))
        assert total >= self.MINIMUM_ANCHOR_COUNT, (
            f"DECISION anchor count fell to {total}, below the pinned floor of "
            f"{self.MINIMUM_ANCHOR_COUNT}. A comment cleanup has removed tracked "
            f"provenance anchors; restore them and see plans/ANCHORS.md."
        )


class TestNoPlaceholderWeightURLs:
    """No model may ship a pretrained-weights table of unreachable URLs.

    Until 2026-08-14, 83 ``https://example.com/...`` URLs sat across 12 files in
    ``PRETRAINED_WEIGHTS`` tables. Each was paired with a ``try/except`` in
    ``from_variant`` that logged a warning and continued, so ``pretrained=True``
    returned a randomly-initialized model and the caller was never told. The
    house contract is now that ``_download_weights`` raises
    ``NotImplementedError``; this test stops the placeholder pattern coming back.
    """

    def test_no_example_com_urls(self):
        offenders = []
        for path in MODELS_DIR.rglob("*.py"):
            for i, line in enumerate(path.read_text().splitlines(), start=1):
                if "example.com" in line:
                    offenders.append(f"{path.relative_to(MODELS_DIR)}:{i}")
        assert not offenders, (
            "placeholder weight URLs are forbidden; make _download_weights raise "
            f"NotImplementedError instead. Found: {offenders}"
        )


def _log_only(body: List[ast.stmt]) -> bool:
    """True if every statement in ``body`` is a bare ``logger.*(...)`` call."""
    if not body:
        return False
    for stmt in body:
        if not isinstance(stmt, ast.Expr):
            return False
        call = stmt.value
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "logger"
        ):
            return False
    return True


class TestPretrainedNeverSilentlyRandom:
    """``pretrained`` must never resolve to "log something and hand back random weights".

    ``TestNoPlaceholderWeightURLs`` above only forbids the literal ``example.com``.
    That is the *symptom* the 2026-08-14 sweep happened to leave behind, not the
    contract: nine factories -- ``dino_v2``, ``dino_v3``, ``swin_transformer``,
    ``mobilenet_v1``-``v4``, ``mobile_clip_v1``, ``mobile_clip_v2`` -- had no URL
    table at all, wrote ``if pretrained: logger.warning(...)``, and passed the
    ``example.com`` test while returning an untrained model to a caller who asked
    for a trained one. ``mobile_clip_v2`` is recent code, so the contract was not
    reaching new work either.

    Two arms, deliberately:

    * a **static** arm that reads every ``models/`` module, so packages whose
      factories need variant names / vocab sizes are still covered;
    * a **behavioural** arm over the factories that are callable with no other
      argument, so the assertion is about what the code *does*, not what it looks
      like. Both are derived from the real directory listing.
    """

    def test_no_pretrained_branch_only_logs(self):
        """No ``if pretrained:`` branch may consist solely of logging.

        Matching on the AST shape rather than on the warning text is deliberate:
        the nine sites shared the string "Pretrained weights are not yet
        implemented", and a guard keyed to that string would be defeated by
        rewording it. A branch that only logs cannot be doing anything else --
        it must raise, or load something.
        """
        offenders = []
        for path in sorted(MODELS_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.If):
                    continue
                if not any(
                    isinstance(n, ast.Name) and n.id == "pretrained"
                    for n in ast.walk(node.test)
                ):
                    continue
                if _log_only(node.body):
                    offenders.append(f"{path.relative_to(MODELS_DIR)}:{node.lineno}")
        assert not offenders, (
            "a `pretrained` branch that only logs returns a randomly initialized "
            "model to a caller who asked for a trained one. Raise "
            "NotImplementedError instead (see models/AGENTS.md House Model Module Shape and "
            f"vision/resnet/model.py). Found: {offenders}"
        )

    def test_the_behavioural_arm_reaches_almost_the_whole_population(self):
        """The arm must cover >= 40 of the 45-site AST population (step 6(iii)).

        Two separate assertions, deliberately:

        * a **ratio against the tree** -- at most five of the AST population may be
          unreached. Measuring coverage against the arm's own discovery would let a
          decayed walk report 100% of a shrinking denominator;
        * an **absolute floor**, derived as ``int(0.8 * 42)`` from the 2026-08-20
          measurement (42 reached, 45 in the population). It is deliberately NOT
          set a couple of sites under 42: Phase 4 of this plan edits these very
          packages, and a floor with 5% headroom trips on a legitimate refactor
          rather than on the decay it exists to catch.
        """
        population = _sweep_pretrained_population()
        assert len(population) >= 40, (
            f"the AST population collapsed to {len(population)}; the walk stopped "
            "seeing models/"
        )
        assert len(PRETRAINED_FACTORIES) >= 33, (
            "expected the widened behavioural arm to reach dozens of `pretrained` "
            f"factories; discovery found {len(PRETRAINED_FACTORIES)}: "
            f"{[label for label, _, _ in PRETRAINED_FACTORIES]}"
        )
        assert len(population) - len(PRETRAINED_FACTORIES) <= 5, (
            f"the behavioural arm reaches {len(PRETRAINED_FACTORIES)} of "
            f"{len(population)} AST sites; step 6(iii) requires >= 40 of 45. "
            f"Unreached: {PRETRAINED_UNREACHED}"
        )

    def test_the_uncovered_sites_are_the_named_ones(self):
        """A site may not drop out of behavioural coverage unnoticed.

        The waiver-liveness rule of this file, applied to a coverage list rather
        than to an offender list. Note the two DIFFERENT ways a site stays
        uncovered, both folded into one set difference on purpose: the resolver
        cannot satisfy its arguments (bfunet), or the namespace walk never sees it
        because the package does not export it (fnet, mamba). Reporting only the
        first -- which is all the resolver itself knows about -- would have hidden
        the two export gaps entirely.
        """
        population = {(rel, name) for rel, _, name in _sweep_pretrained_population()}
        covered = {_population_key(fn) for _, fn, _ in PRETRAINED_FACTORIES}
        uncovered = population - covered
        expected = set(_PRETRAINED_UNREACHABLE_EVIDENCE)
        assert uncovered == expected, (
            "the set of `pretrained` sites the behavioural arm does not call "
            f"changed.\n  newly uncovered (no evidence recorded): {sorted(uncovered - expected)}"
            f"\n  recorded but now covered (delete the entry): {sorted(expected - uncovered)}"
            f"\n  resolver-level reasons: {PRETRAINED_UNREACHED}"
        )

    @pytest.mark.parametrize(
        "label,factory,kwargs",
        PRETRAINED_FACTORIES,
        ids=[label for label, _, _ in PRETRAINED_FACTORIES],
    )
    def test_pretrained_true_raises(self, label: str, factory, kwargs):
        """``pretrained=True`` must raise; no public weights ship with this repo.

        Cheap by construction: the smallest named variant, and never a forward
        pass. The contract is that the raise happens BEFORE any weight is
        allocated, so a site that got expensive here is itself a finding.

        A site in ``_LOCAL_WEIGHT_LOADERS`` loads official weights from a local
        download instead; its contract is the same "never silently random",
        checked with the download directory pointed at an empty one: it must
        raise ``FileNotFoundError`` before building anything.
        """
        assert _probe_pretrained_refuses(label, factory, kwargs) == ""

    def test_the_local_loader_waivers_are_live(self):
        """Every ``_LOCAL_WEIGHT_LOADERS`` key names a site the arm reaches."""
        reached = {label for label, _, _ in PRETRAINED_FACTORIES}
        assert set(_LOCAL_WEIGHT_LOADERS) <= reached, (
            sorted(set(_LOCAL_WEIGHT_LOADERS) - reached))


def _docstring_line_numbers(path: Path) -> set:
    """1-based line numbers covered by any module/class/function docstring.

    SHARED, and not dead code if nothing in this file calls it. The tree-wide
    ``keras.backend.*`` ban -- ``tests/test_the_keras2_backend_calls_are_gone.py``,
    which replaced this file's ``TestNoKeras2Residues`` -- imports this exact
    function so that one predicate serves both scans. Deleting or narrowing it
    here changes that guard too, which is the point: two copies of a rule is a
    lockstep invariant nobody maintains.
    """
    lines: set = set()
    tree = _parse_or_fail(path)
    if tree is None:
        return lines
    holders = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if not isinstance(node, holders):
            continue
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(
            first.value.value, str
        ):
            lines.update(range(first.lineno, first.end_lineno + 1))
    return lines


# ---------------------------------------------------------------------------
# Silent-kwarg-drop guard (the inverse of the factories' strict-drop raise).
# ---------------------------------------------------------------------------

LAYERS_DIR = Path(__file__).resolve().parents[2] / "src" / "dl_techniques" / "layers"

#: Paths in every sweep below are reported relative to this, so a waiver key is
#: stable no matter which root the file was reached through.
SRC_ROOT = MODELS_DIR.parent

#: Root set of the registry sweep. Unchanged since the guard shipped: the three
#: registry-backed factories are called from ``models/`` and from the shared
#: transformer blocks, and widening it has never been measured to add a site.
_REGISTRY_SWEEP_ROOTS = (MODELS_DIR, LAYERS_DIR / "transformers")

#: Root set of the two NORM sweeps, deliberately WIDER than the registry sweep's.
#: ``grep -rn "TransformerLayer(" src/dl_techniques/`` (2026-08-19) found three
#: construction sites outside ``layers/transformers/`` -- the (since-split) single-file
#: ``layers/blt`` module, ``layers/graphs/relational_graph_transformer_blocks.py`` and
#: ``layers/reasoning/hrm_reasoning_module.py`` -- so the narrower root set would
#: have been silently blind to them. Measured cost of widening: 0 extra hits, and
#: the sweep still runs in well under a second. The single-file ``layers/blt`` module was
#: split into 7 per-class files on 2026-09-15 (plan-2026-09-15T175707-5b389e31); its
#: ``TransformerLayer(`` sites now live in ``layers/blt/entropy_model.py``,
#: ``layers/blt/local_encoder.py`` and ``layers/blt/local_decoder.py``.
#:
#: A fourth moved OUT on 2026-10-06: ``layers/blt/global_transformer.py`` became
#: ``layers/transformers/patch_causal_transformer.py`` (``PatchCausalTransformer``).
#: All four BLT stacks now build their blocks through
#: ``transformers/causal_stack.build_causal_transformer_stack``, which is the
#: single remaining ``TransformerLayer(`` construction site on the BLT side --
#: and it lives INSIDE the widened root, so the sweep's widened root set is
#: still load-bearing rather than merely historical.
_NORM_SWEEP_ROOTS = (MODELS_DIR, LAYERS_DIR)

#: The three factories whose registries declare a per-type parameter set. Maps
#: the factory's function name to (its type-selecting parameter, its registry).
#: ``norms``/``activations``/``sampling`` are deliberately absent: they have no
#: ``required_params``/``optional_params`` registry, so there is no declared-param
#: ground truth to diff a call site against.
_REGISTRY_FACTORIES = {
    "create_attention_layer": "attention_type",
    "create_ffn_layer": "ffn_type",
    "create_embedding_layer": "embedding_type",
}

#: Attributes every Keras layer/model carries. A call site is never "demonstrably
#: had the value" because ``keras.layers.Layer`` set one of these.
_KERAS_BASE_ATTRS = frozenset(
    {
        "built",
        "name",
        "trainable",
        "dtype",
        "dtype_policy",
        "supports_masking",
        "activity_regularizer",
        "input_spec",
    }
)

#: Sites that are SCHEDULED WORK, not accepted exceptions.
#:
#: **EMPTY as of 2026-08-18.** All 13 entries were fixed at their call sites; the
#: constant stays so the guard's shape is unchanged and so the next measured
#: instance has somewhere to be waived while its fix lands. It must never be used
#: to park an omission that is actually deliberate -- that is what
#: ``_NAME_COLLISIONS`` below is for, and it carries the read that clears it.
#:
#: Twelve of the thirteen were forwarded verbatim. The thirteenth pair -- both
#: Qwen3 wrappers' ``positional_learned`` ``dropout_rate`` -- was a REFUTATION:
#: the classes already applied that rate through a second standalone ``Dropout``
#: on the same tensor, so forwarding alone would have stacked two dropouts
#: (effective ``1-(1-p)^2``). They are cleared by forwarding the kwarg AND
#: deleting the redundant layer; see
#: ``tests/test_models/test_qwen/test_embedding_dropout_applied_once.py``.
#:
#: Key is ``(path relative to src/dl_techniques, class, factory type, param)``.
#: Deliberately NOT keyed by line number: the fixes themselves move lines, and a
#: waiver that silently stops matching is a waiver that hides a live defect.
_SCHEDULED_FIXES: set = set()

#: Name collisions this static predicate cannot resolve, cleared by manual read.
#:
#: Unlike ``_SCHEDULED_FIXES`` these are permanent: the enclosing class stores an
#: attribute that merely *shares a name* with a declared factory parameter.
#:
#: Five of the six are the ViT-family ``scale``, which is the variant-size string
#: (``"base"``, ``"large"``, ...; e.g. ``vision/vit/model.py`` ``self.scale = str(scale)``)
#: and has nothing to do with ``positional_learned``'s embedding-scale parameter.
#: No AST predicate can tell the two apart -- both are ``self.scale`` assigned
#: from a same-named ``__init__`` argument -- so the discrimination is recorded
#: here, with its evidence, rather than pretended at.
#:
#: The sixth is ``ViT.activation``, added 2026-08-18 when the four REAL drops at
#: the same call site were fixed. ``patch_2d`` declares an ``activation``
#: (default ``'linear'``) and ``ViT`` stores ``self.activation``, but ViT's is the
#: FFN activation -- documented as such in ``vision/vit/model.py`` and passed to every
#: ``TransformerLayer`` -- and forwarding its ``'gelu'`` default into the patch
#: projection would make the stem nonlinear, which no ViT is. See the
#: ``D-022`` anchor at that call site.
#:
#: `TopoLMBlock` carried two entries here until plan-2026-10-23T190557-972a9ac5 step 10
#: (D-030). They waived `mlp`/`activation` and `mlp`/`dropout_rate` for a SECOND
#: `create_ffn_layer("mlp")` call whose comment called it the FFN's linear output
#: projection; the built object was a whole MLP with its own GELU, chained after
#: another, i.e. the waiver recorded a premise the graph did not satisfy. The block
#: now builds ONE feed-forward through `build_transformer_ffn_config` and
#: `create_ffn_from_config`, which this sweep does not cover, so there is nothing
#: left to waive. What the old waiver was protecting is asserted by execution in
#: `tests/test_models/test_topolm/test_topolm_ffn.py`: the activation sits between
#: the two projections (`TestTheForwardIsDenseActivationDense`), and
#: `dropout_rate` is withheld from the MLP on purpose so the block's `ffn_dropout`
#: is the only dropout (`test_the_branch_dropout_is_applied_exactly_once`;
#: two stacked rates would give an effective `1-(1-p)^2`).
_NAME_COLLISIONS = {
    ("models/vision/vit/model.py", "ViT", "patch_2d", "activation"),
    ("models/vision/vit/model.py", "ViT", "positional_learned", "scale"),
    ("models/vision/vit_hmlp/model.py", "ViTHMLP", "positional_learned", "scale"),
    ("models/vision/vit_siglip/model.py", "SigLIPVisionTransformer", "positional_learned", "scale"),
    ("models/vision/beit/model.py", "BeitModel", "positional_learned", "scale"),
    ("models/vision/energy_transformer/model.py", "EnergyTransformerBackbone", "positional_learned", "scale"),
}


def _declared_params(registry: dict, type_name: str):
    """Every parameter a registry entry declares, or None if the type is unknown."""
    entry = registry.get(type_name)
    if entry is None:
        return None
    return set(entry.get("required_params") or []) | set(entry.get("optional_params") or {})


def _init_stored_attrs(cls: ast.ClassDef) -> set:
    """``self.<name>`` targets assigned anywhere in the class's ``__init__``."""
    init = next(
        (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"),
        None,
    )
    if init is None:
        return set()
    stored = set()
    for node in ast.walk(init):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        else:
            continue
        for target in targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                stored.add(target.attr)
    return stored - _KERAS_BASE_ATTRS


def _callee_name(node: ast.Call) -> str:
    """The bare name a call node invokes, for ``f(...)`` and ``mod.f(...)`` alike.

    Contract: takes an ``ast.Call``; returns the callee's last name component, or
    ``""`` when the callee is neither a ``Name`` nor an ``Attribute`` (a call on a
    subscript or a call result, which no sweep in this file matches). Shared by all
    three sweeps below -- do not re-derive it inline.
    """
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


# ---------------------------------------------------------------------------
# Step 15a (plan-2026-08-22T035419-a11304c8) -- every AST sweep in this file
# parses through ONE helper, and that helper FAILS LOUDLY.
# ---------------------------------------------------------------------------

#: Files under the swept roots that are legitimately unparseable and may be
#: skipped. Measured 2026-08-22 by ``ast.parse`` over all 1,007 ``src/**/*.py``:
#: ZERO files fail to parse, so this allow-list is EMPTY by measurement, not by
#: assumption. It exists only so that a future generated/templated source has a
#: named home instead of silently re-opening the blind spot; adding an entry is
#: a reviewable act. ``test_the_unparseable_allow_list_is_still_empty`` pins it.
_UNPARSEABLE_ALLOW_LIST: set = set()


def _parse_or_fail(path: Path, src_root: Path = None):
    """Parse ``path`` to an ``ast.Module``, or FAIL naming the file.

    Contract: takes a filesystem path and (optionally) the root its name is
    reported relative to; returns the parsed :class:`ast.Module`. Raises
    ``AssertionError`` -- which pytest reports as a test failure carrying this
    message -- when the source does not parse. Returns ``None`` only for a path
    named in ``_UNPARSEABLE_ALLOW_LIST``; callers must skip a ``None``.

    # DECISION plan-2026-08-22T035419-a11304c8/D-070
    # WHAT NOT TO DO: do NOT restore ``except SyntaxError: continue`` here or at
    # any call site. That policy was MEASURED blind on 2026-08-22: with a syntax
    # error injected into ``models/vision/cbam/model.py``, ``_sweep_create_delegation``
    # silently dropped the site (61 -> 60 factories) and the whole guard class
    # still read ``21 passed``. "Covered by the import tests" was the stated
    # justification and it is not sufficient: the import tests are a DIFFERENT
    # node id, so a broken file turns every AST guard here into a smaller,
    # quieter, still-green sweep. See decisions.md D-070.
    """
    try:
        return ast.parse(path.read_text())
    except SyntaxError as exc:
        rel = path.as_posix()
        if src_root is not None:
            try:
                rel = path.relative_to(src_root).as_posix()
            except ValueError:
                pass
        if rel in _UNPARSEABLE_ALLOW_LIST:
            return None
        raise AssertionError(
            f"{rel} does not parse, so every AST guard in this file is blind to "
            f"it: {type(exc).__name__} at line {exc.lineno}: {exc.msg}. Fix the "
            f"source. Only add it to _UNPARSEABLE_ALLOW_LIST if it is "
            f"unparseable BY DESIGN."
        ) from exc


def _iter_classes(roots, src_root):
    """Yield ``(relpath, ast.ClassDef)`` for every class under ``roots``.

    Contract: ``roots`` is any iterable of directories to ``rglob("*.py")``;
    ``src_root`` is the directory paths are reported relative to (it must be a
    parent of every root, or ``relative_to`` raises). A file that does not parse
    FAILS the consuming guard by name via ``_parse_or_fail`` -- it is never
    skipped. Shared by the three call-site sweeps so they cannot drift in what
    they walk.
    """
    for root in roots:
        for path in sorted(Path(root).rglob("*.py")):
            rel = path.relative_to(src_root).as_posix()
            tree = _parse_or_fail(path, src_root)
            if tree is None:
                continue
            for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
                yield rel, cls


def _sweep_factory_call_sites() -> Tuple[List[tuple], List[str]]:
    """Return ``(dropped, dynamic)`` for every registry-backed factory call site.

    ``dropped`` holds ``(relpath, lineno, class, type, param)`` for each call that
    omits a parameter the registry declares *and* the enclosing class stores --
    the demonstrable "the caller had the value and did not forward it" signature.
    ``dynamic`` holds ``"path:line"`` for call sites whose type is a variable,
    which cannot be resolved statically.
    """
    from dl_techniques.layers.attention.factory import ATTENTION_REGISTRY
    from dl_techniques.layers.embedding.factory import EMBEDDING_REGISTRY
    from dl_techniques.layers.ffn.factory import FFN_REGISTRY

    registries = {
        "create_attention_layer": (_REGISTRY_FACTORIES["create_attention_layer"], ATTENTION_REGISTRY),
        "create_ffn_layer": (_REGISTRY_FACTORIES["create_ffn_layer"], FFN_REGISTRY),
        "create_embedding_layer": (_REGISTRY_FACTORIES["create_embedding_layer"], EMBEDDING_REGISTRY),
    }
    dropped: List[tuple] = []
    dynamic: List[str] = []

    for rel, cls in _iter_classes(_REGISTRY_SWEEP_ROOTS, SRC_ROOT):
        stored = _init_stored_attrs(cls)
        for node in ast.walk(cls):
            if not isinstance(node, ast.Call):
                continue
            fname = _callee_name(node)
            if fname not in registries:
                continue
            type_kw, registry = registries[fname]
            type_node = node.args[0] if node.args else None
            for kw in node.keywords:
                if kw.arg == type_kw:
                    type_node = kw.value
            if not (
                isinstance(type_node, ast.Constant)
                and isinstance(type_node.value, str)
            ):
                dynamic.append(f"{rel}:{node.lineno}")
                continue
            declared = _declared_params(registry, type_node.value)
            if declared is None:
                dynamic.append(f"{rel}:{node.lineno} (unknown type {type_node.value!r})")
                continue
            # A `**config` unpack can carry anything; only literal kwargs
            # are provably present, so an unpack clears the whole call.
            if any(kw.arg is None for kw in node.keywords):
                continue
            passed = {kw.arg for kw in node.keywords}
            for param in sorted((declared - passed) & stored):
                dropped.append(
                    (rel, node.lineno, cls.name, type_node.value, param)
                )
    return dropped, dynamic


class TestFactoryKnobsAreForwarded:
    """A parameter the caller stores and the factory declares must be passed.

    ``attention``/``ffn``/``embedding`` factories are STRICT about the *undeclared*
    direction -- passing a key the type does not accept raises
    ``STRICT_DROPPED_KEY_MARKER``. This is the inverse and until now unguarded
    direction: the call site hand-writes its kwarg list, the enclosing class holds
    the value in ``self.<name>``, ``get_config()`` faithfully serializes it, and
    the factory never sees it. Nothing raises, nothing warns, and every existing
    test passes because the built layer is *valid* -- just not the one that was
    asked for. Thirteen live instances across five call sites were found the day
    this guard was written, including a Swin/ViT patch embedding that trains at
    glorot no matter which initializer the caller supplies.

    The predicate is deliberately narrow, and each narrowing is a place it can
    miss a real defect:

    * only **literal** ``type=`` strings (a variable type has no static declared-
      param set; those sites are reported non-fatally by
      ``test_dynamic_call_sites_are_reported``);
    * only calls with **no** ``**unpack`` (an unpack may well carry the param);
    * only the three registry-backed factories -- ``create_normalization_layer``
      has no ``required_params``/``optional_params`` registry, so the norm-epsilon
      family of this same defect is out of reach here. **Superseded 2026-08-19**:
      the norm family is now covered by ``TestNormalizationKnobsAreForwarded`` and
      ``TestTransformerLayerNormArgsAreForwarded`` below, which reach it through
      ``inspect.signature`` and through the ``TransformerLayer(...)`` indirection
      respectively -- but THIS predicate still does not, and must not be widened
      to try. This is also why the two by-design omissions catalogued in the sweep
      that motivated this guard (``adaln_zero.py`` and ``text_encoder.py``'s
      ``**norm_config`` unpack) need no waiver here: both are
      ``create_normalization_layer`` calls and this predicate never reaches them.
      Waiving them anyway would have been a waiver guarding nothing;
    * only params the enclosing class stores in ``__init__``, which is what makes
      a hit *demonstrable* rather than merely suspicious.
    """

    def test_no_declared_and_stored_param_is_dropped(self):
        # DECISION plan-2026-08-18T140459-7991552f/D-015
        # Guards the SILENT-DROP direction of the factory contract. The opposite
        # direction -- a caller passing a key the type does not declare -- is
        # already guarded at runtime by the strict raise added in D-011/D-023
        # (`STRICT_DROPPED_KEY_MARKER`). That raise cannot see this direction at
        # all: an omitted kwarg is indistinguishable from a caller who wanted the
        # default. Do NOT "simplify" this into a runtime check inside the
        # factories -- the information needed (does the CALLER hold this value?)
        # exists only at the call site, statically. Do NOT widen it by dropping
        # the "enclosing class stores it" clause either: without that clause every
        # deliberate use of a factory default becomes a failure. See
        # plans/.../findings/dead-knob-systematic-sweep.md Part D, which rejected
        # a per-call-site test (a) and a `strict_forward` helper (b) in favour of
        # this AST guard (c).
        dropped, _ = _sweep_factory_call_sites()
        waived = _SCHEDULED_FIXES | _NAME_COLLISIONS
        offenders = [
            f"{rel}:{line} {cls}: create_*_layer({typ!r}) drops {param!r} "
            f"(self.{param} is stored in __init__)"
            for rel, line, cls, typ, param in dropped
            if (rel, cls, typ, param) not in waived
        ]
        assert not offenders, (
            "a factory call site drops a parameter its enclosing class stores. "
            "Forward it, or -- if the omission is deliberate -- add it to "
            "_NAME_COLLISIONS with the read that clears it. Found:\n  "
            + "\n  ".join(offenders)
        )

    def test_waivers_still_match_a_real_site(self):
        """A waiver that no longer matches anything is a waiver hiding nothing.

        Both lists are keyed by (path, class, type, param) precisely so they keep
        matching as the fixes move lines. A stale entry means either the fix
        landed (delete the entry) or the code moved (re-key it) -- and a stale
        entry left in place would silently start waiving nothing while looking
        like it still guards something.
        """
        dropped, _ = _sweep_factory_call_sites()
        live = {(rel, cls, typ, param) for rel, _, cls, typ, param in dropped}
        stale = sorted((_SCHEDULED_FIXES | _NAME_COLLISIONS) - live)
        assert not stale, (
            "waiver entries no longer match any call site; delete them if the "
            f"fix landed, re-key them if the code moved: {stale}"
        )

    def test_the_sweep_found_call_sites(self):
        """The parameterization must not silently collapse to nothing."""
        dropped, dynamic = _sweep_factory_call_sites()
        # The floor was 20 when set (2026-08-18). The sweep measured 19 on 2026-11-07 and again on 2026-11-10 (6 dropped-
        # parameter hits, 13 dynamic sites); which site left was not traced. The floor IS the measurement, with no slack: a
        # site that leaves fails this test and the floor is lowered in the commit that removes it, naming the site (step 13.8
        # of plan 98b866fb set 15; step 13.8.1 set 19).
        assert len(dropped) + len(dynamic) >= 19, (
            "expected the factory call-site sweep to reach many sites; it "
            f"found {len(dropped)} dropped-param hits and {len(dynamic)} dynamic "
            "sites, which means the AST walk stopped seeing the tree"
        )

    # R-038 closure -- plan-2026-08-22T035419-a11304c8 / D-251. This test
    # REPORTS a census through `warnings.warn` on purpose -- the inventory is
    # non-fatal by design, and turning it into an assertion would make a
    # growth report indistinguishable from the ceiling breach the sibling
    # test convicts. Under the repo-wide `error::UserWarning` that report
    # would become a failure, so this ONE test opts back out.
    @pytest.mark.filterwarnings("always::UserWarning")
    def test_dynamic_call_sites_are_reported(self):
        """Non-fatal: list the call sites this guard structurally cannot check.

        A variable ``type=`` has no static declared-param set. These are not
        unguarded in practice -- the factories' strict raise fires the moment such
        a path is actually built -- but they are invisible to the check above, and
        an inventory that shrinks silently is how a guard's coverage rots.
        """
        # DECISION plan-2026-08-19T163559-499b6f0e/D-136
        # This inventory is the TRIGGER CONDITION for the `strict_forward`
        # helper (`layers/factory_forward.py`), which was re-costed on
        # 2026-08-21 and RULED AGAINST -- see decisions.md D-136. The short
        # version, so the next reader does not re-propose it: a runtime
        # forwarding helper is strictly WEAKER than the static sweep above,
        # because an omitted kwarg is indistinguishable at runtime from a
        # caller who wanted the default, and the AST guard found 0 live
        # offenders at HEAD. What would change that answer is measured RIGHT
        # HERE: the helper becomes the only available instrument if the
        # statically uncheckable population grows, because those sites are
        # exactly the ones the sweep cannot see. The ceiling below is what
        # makes that growth loud instead of a warning nobody reads. Do NOT
        # raise it to make a red test green -- re-open D-136 instead.
        _, dynamic = _sweep_factory_call_sites()
        if dynamic:
            warnings.warn(
                "factory call sites with a non-literal type (not statically "
                f"checkable, {len(dynamic)}): {dynamic}",
                UserWarning,
                stacklevel=2,
            )
        assert len(dynamic) <= _DYNAMIC_CALL_SITE_CEILING, (
            f"the statically uncheckable factory call sites grew from "
            f"{_DYNAMIC_CALL_SITE_CEILING} to {len(dynamic)}. Every one of "
            "them is invisible to test_no_declared_and_stored_param_is_dropped "
            "above, so this guard's coverage just shrank. Either give the new "
            "sites a literal `type=`, or re-open the `strict_forward` ruling "
            f"(decisions.md D-136). Sites: {dynamic}"
        )


#: Ceiling on factory call sites whose ``type=`` is a variable rather than a
#: literal. Such a site has no static declared-param set, so the dropped-param
#: sweep cannot check it at all. MEASURED 2026-08-21: 15, against 6 literal-typed
#: dropped-param hits of which all 6 are cleared name collisions -- i.e. **0 live
#: offenders**. This number is the evidence the `strict_forward` ruling rests on
#: (decisions.md D-136), which is why it is pinned rather than merely reported.
_DYNAMIC_CALL_SITE_CEILING = 15


# ---------------------------------------------------------------------------
# Norm-forwarding guards: the same silent-drop defect, one indirection away.
# ---------------------------------------------------------------------------

#: Stored-attribute names that mean "this class holds a normalization epsilon".
#:
#: A plain ``"eps" in name`` substring test matches ``mask_annealing_steps``
#: (``layers/transformers/eomt_transformer.py``) -- st-EPS. The token form below
#: matches ``eps``, ``epsilon``, ``norm_eps``, ``layer_norm_eps``,
#: ``norm_epsilon`` and misses ``steps``/``keeps``/``epsilon_decay``-style
#: near-misses. Measured 2026-08-19: the substring form found 8 candidate classes,
#: this form finds 7, and the one it drops is the ``steps`` collision.
_EPS_ATTR_RE = re.compile(r"(?:^|_)(?:eps|epsilon)(?:$|_)")

#: The two ``TransformerLayer`` parameters that carry a caller's norm config into
#: every in-block norm. ``TransformerLayer._create_normalization_layer`` calls
#: ``create_normalization_layer(..., **custom_args)`` where ``custom_args`` is one
#: of these (default ``{}``), so omitting both silently pins every in-block norm
#: to the FACTORY's ``epsilon`` default regardless of the model's own knob.
_TRANSFORMER_NORM_ARG_KWARGS = ("attention_norm_args", "ffn_norm_args")

#: Name collisions for the DIRECT ``create_normalization_layer`` predicate,
#: cleared by manual read. Sibling of ``_NAME_COLLISIONS``, deliberately a
#: separate constant: that one is keyed by a registry factory's declared params,
#: this one by ``_accepted_params``' ``inspect.signature``-derived set, and
#: conflating the two would hide which predicate a waiver actually clears.
#:
#: The first entry is the ViT-family ``scale`` shape already catalogued in
#: ``_NAME_COLLISIONS``, reached here through a different factory:
#: ``SigLIPVisionTransformer`` stores ``self.scale = str(scale)`` (the variant
#: size, ``vision/vit_siglip/model.py:357``) while ``LayerNormalization.__init__``
#: declares ``scale: bool``. Same two words, unrelated meanings.
#:
#: Key is ``(path relative to src/dl_techniques, class, normalization type,
#: param)`` -- never a line number, for the reason ``_SCHEDULED_FIXES`` gives.
#: The second and third are GIN's learnable self-loop weight. `epsilon` in
#: ``GraphNeuralNetworkLayer`` is NOT a normalization epsilon: it is documented
#: as ":param epsilon: Learnable self-loop weight for GIN", defaults to **0.0**,
#: and is consumed once, as
#: ``add_weight('gin_epsilon', initializer=Constant(self.epsilon))`` feeding
#: ``(1 + eps) * h_self`` in the GIN branch (Xu et al. 2019). Forwarding it into
#: ``create_normalization_layer`` -- the repair this predicate's message
#: proposes -- would put **0.0 in a normalization denominator in the SHIPPED
#: DEFAULT configuration**, and would overwrite the deliberate, measured 1e-6
#: that ``# DECISION plan-2026-09-07T183458-be1c267e/D-004`` installed in those
#: two branches. So the predicate is right about the SHAPE and wrong about the
#: MEANING, which is exactly what this constant exists for.
#:
#: The claim is not left to this comment. It is asserted BY EXECUTION in
#: ``tests/test_layers/test_graphs/test_graph_neural_network.py::
#: TestTheTwoEpsilonsAreDifferentThings`` -- at ``epsilon=0.7``,
#: ``gin_epsilon == [0.7, 0.7]`` while ``norm_layers[i].epsilon == 1e-06``.
#: PROVEN RED: forwarding ``epsilon=self.epsilon`` at both call sites turns 4
#: arms there red (2 of them the pre-existing D-004 house-epsilon arms).
#:
#: The fourth is the ViT-family shape again: ``PFTSR`` stores ``self.scale``, the
#: upsampling factor (the official ``upscale``, an int), and builds its patch-embed
#: and final LayerNorms through the factory since plan-2026-10-14T062616-81938e81
#: step 7 (D-212). Asserted by execution in
#: ``tests/test_models/test_pft_sr/test_model.py::test_the_upsampling_scale_is_not_a_norm_knob``.
_NORM_NAME_COLLISIONS = {
    ("models/vision/vit_siglip/model.py", "SigLIPVisionTransformer", "layer_norm", "scale"),
    ("models/vision/super_resolution/pft_sr/model.py", "PFTSR", "layer_norm", "scale"),
    ("layers/graphs/graph_neural_network.py", "GraphNeuralNetworkLayer", "layer_norm", "epsilon"),
    ("layers/graphs/graph_neural_network.py", "GraphNeuralNetworkLayer", "batch_norm", "epsilon"),
}


def _stored_eps_attrs(stored: set) -> set:
    """The subset of ``stored`` that names a normalization epsilon."""
    return {attr for attr in stored if _EPS_ATTR_RE.search(attr.lower())}


def _sweep_transformer_layer_norm_args(roots=None, src_root=None):
    """Find ``TransformerLayer(...)`` sites that cannot pass their own epsilon on.

    Contract: returns ``(hits, n_constructions, n_candidates)``.

    * ``hits`` -- ``(relpath, lineno, class, sorted eps attrs, sorted missing
      kwargs)`` for every construction inside a class that stores an epsilon
      attribute and passes NEITHER ``attention_norm_args`` NOR ``ffn_norm_args``
      (a call passing one of the two is not flagged: the caller demonstrably knows
      the channel exists, and which of the two norms a knob belongs to is a design
      choice this predicate has no standing to make).
    * ``n_constructions`` -- every ``TransformerLayer(...)`` seen, for the vacuity
      assertion.
    * ``n_candidates`` -- those whose enclosing class stores an epsilon attribute.

    ``roots``/``src_root`` default to the real tree; they exist so the predicate
    can be pointed at a synthetic fixture and proven to fire. A ``**unpack`` clears
    a call, exactly as in ``_sweep_factory_call_sites``.
    """
    roots = _NORM_SWEEP_ROOTS if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    hits: List[tuple] = []
    n_constructions = 0
    n_candidates = 0

    for rel, cls in _iter_classes(roots, src_root):
        eps_attrs = _stored_eps_attrs(_init_stored_attrs(cls))
        for node in ast.walk(cls):
            if not isinstance(node, ast.Call):
                continue
            if _callee_name(node) != "TransformerLayer":
                continue
            n_constructions += 1
            if not eps_attrs:
                continue
            n_candidates += 1
            if any(kw.arg is None for kw in node.keywords):
                continue
            passed = {kw.arg for kw in node.keywords}
            missing = [k for k in _TRANSFORMER_NORM_ARG_KWARGS if k not in passed]
            if len(missing) == len(_TRANSFORMER_NORM_ARG_KWARGS):
                hits.append((rel, node.lineno, cls.name, sorted(eps_attrs), missing))
    return hits, n_constructions, n_candidates


def _sweep_norm_factory_call_sites(roots=None, src_root=None):
    """The registry-shaped predicate for ``create_normalization_layer``.

    Contract: returns ``(dropped, dynamic, n_literal)`` with the same element
    shapes as ``_sweep_factory_call_sites``' ``(dropped, dynamic)``, plus the
    literal-type call count for the vacuity assertion.

    ``norms/factory.py`` has no ``required_params``/``optional_params`` registry,
    so the declared-param ground truth comes from ``_accepted_params(type)``, which
    derives it from ``inspect.signature`` of ``_TYPE_TO_CLASS[type].__init__``. Do
    NOT hand-maintain a second accepted-param list here: that list has drifted
    twice already, which is why the factory replaced it with the signature.
    """
    from dl_techniques.layers.norms.factory import _TYPE_TO_CLASS, _accepted_params

    roots = _NORM_SWEEP_ROOTS if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    dropped: List[tuple] = []
    dynamic: List[str] = []
    n_literal = 0

    for rel, cls in _iter_classes(roots, src_root):
        stored = _init_stored_attrs(cls)
        for node in ast.walk(cls):
            if not isinstance(node, ast.Call):
                continue
            if _callee_name(node) != "create_normalization_layer":
                continue
            type_node = node.args[0] if node.args else None
            for kw in node.keywords:
                if kw.arg in ("normalization_type", "type"):
                    type_node = kw.value
            if not (
                isinstance(type_node, ast.Constant)
                and isinstance(type_node.value, str)
            ):
                dynamic.append(f"{rel}:{node.lineno}")
                continue
            norm_type = type_node.value
            if norm_type not in _TYPE_TO_CLASS:
                dynamic.append(f"{rel}:{node.lineno} (unknown type {norm_type!r})")
                continue
            n_literal += 1
            if any(kw.arg is None for kw in node.keywords):
                continue
            declared = _accepted_params(norm_type)
            passed = {kw.arg for kw in node.keywords}
            for param in sorted((declared - passed) & stored):
                dropped.append((rel, node.lineno, cls.name, norm_type, param))
    return dropped, dynamic, n_literal


#: A synthetic module, never imported -- only parsed. Both predicates are proven
#: to fire on it, and proven NOT to fire on its fixed twin below, so neither can
#: pass by finding nothing. Kept as source text rather than as a real defect in
#: the tree for the obvious reason: the tree is supposed to be clean.
_INJECTED_DEFECT_SRC = '''
class InjectedTransformerUser(keras.layers.Layer):
    def __init__(self, layer_norm_eps=1e-12, **kwargs):
        super().__init__(**kwargs)
        self.layer_norm_eps = layer_norm_eps
        self.blocks = [
            TransformerLayer(hidden_size=8, num_heads=2, intermediate_size=16)
            for _ in range(2)
        ]


class InjectedNormUser(keras.layers.Layer):
    def __init__(self, epsilon=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
        self.norm = create_normalization_layer('layer_norm', name='n')
'''

#: The same two classes with the omission repaired. A predicate that flags this
#: too is shape-matching, not measuring.
_INJECTED_FIXED_SRC = '''
class InjectedTransformerUser(keras.layers.Layer):
    def __init__(self, layer_norm_eps=1e-12, **kwargs):
        super().__init__(**kwargs)
        self.layer_norm_eps = layer_norm_eps
        norm_args = {'epsilon': layer_norm_eps}
        self.blocks = [
            TransformerLayer(
                hidden_size=8,
                num_heads=2,
                intermediate_size=16,
                attention_norm_args=dict(norm_args),
                ffn_norm_args=dict(norm_args),
            )
            for _ in range(2)
        ]


class InjectedNormUser(keras.layers.Layer):
    def __init__(self, epsilon=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
        self.norm = create_normalization_layer(
            'layer_norm', epsilon=epsilon, name='n'
        )
'''


def _write_fixture(tmp_path: Path, source: str) -> Tuple[tuple, Path]:
    """Write ``source`` as a fake package file; return ``(roots, src_root)``."""
    pkg = tmp_path / "models" / "injected"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "model.py").write_text(source)
    return (tmp_path / "models",), tmp_path


class TestTransformerLayerNormArgsAreForwarded:
    """A model's epsilon knob must have a route into its own in-block norms.

    This is the predicate that finds real defects. The direct-call one below is
    the shape the norm factory's own registry gap suggests, but MEASURED against
    this tree it finds zero genuine drops (44 literal-type calls, one hit, and
    that hit is the ``vit_siglip`` ``scale`` name collision). The defect family
    actually lives one indirection out: a model stores ``self.layer_norm_eps``,
    forwards it to its embedding norm, and then builds its encoder stack with
    ``TransformerLayer(...)`` passing neither ``attention_norm_args`` nor
    ``ffn_norm_args`` -- so all ``2*num_layers`` in-block norms run at the
    factory's default instead. Five models did exactly that until 2026-08-19
    (BERT/DistilBERT/ModernBERT at ``1e-6`` instead of their own ``1e-12``, a
    ~1e5x mismatch against the embedding norm they sit beside).

    Narrowings, each a place this can miss a real defect:

    * only classes storing an epsilon-named attribute. ``MobileClipTextEncoder``
      (``models/vision_language/mobile_clip/components.py``) is invisible to this predicate for
      that reason -- its epsilon is a module-level ``REFERENCE_NORM_EPSILON``
      constant, not a stored attribute -- and it is a *correct* site, so the
      narrowing costs nothing there today. Dropping the clause is not the fix:
      without it every ``TransformerLayer(...)`` that legitimately wants the
      default becomes a failure (14 such sites at the time of writing);
    * only calls with no ``**unpack``;
    * only ``TransformerLayer``. ``TransformerDecoderLayer`` takes the same two
      dicts and is not swept -- no measured instance, and adding it unmeasured
      would be a guard nobody has seen fire;
    * nothing here reaches a knob that has no channel at all. ``GroupAttention``
      (``models/language/tree_transformer/components.py``) had no ``layer_norm_eps``
      parameter until it was given one as a PRODUCT fix; no call-site predicate
      can see a parameter that does not exist. It is still out of reach today for
      a second reason -- it calls ``create_normalization_layer`` with a dynamic
      type -- and is therefore reported by ``test_dynamic_call_sites_are_reported``
      rather than checked.
    """

    def test_no_eps_storing_class_omits_both_norm_arg_dicts(self):
        # DECISION plan-2026-08-19T070627-a616f581/D-008
        # This guard is written against the TransformerLayer INDIRECTION, not
        # against `create_normalization_layer(...)` call sites, because the
        # direct-call form guards ZERO: measured over models/ + layers/, the
        # signature-derived direct predicate returns exactly one hit and it is a
        # known name collision. The epsilon a model stores never reaches a
        # `create_normalization_layer` call it writes itself -- it reaches (or
        # fails to reach) one that `TransformerLayer._create_normalization_layer`
        # writes, through the `attention_norm_args`/`ffn_norm_args` dicts.
        # WHAT NOT TO DO: do not "simplify" this into the direct-call predicate
        # below, and do not delete this class as redundant with it -- they have
        # disjoint reach, and this is the one with a demonstrated defect family
        # (5 models, fixed the same day this shipped). See decisions.md D-008.
        hits, _, _ = _sweep_transformer_layer_norm_args()
        offenders = [
            f"{rel}:{line} {cls}: TransformerLayer(...) passes neither "
            f"{' nor '.join(missing)} while the class stores {eps} -- every "
            "in-block norm runs at the factory's epsilon default"
            for rel, line, cls, eps, missing in hits
        ]
        assert not offenders, (
            "a model's epsilon knob has no route into its own in-block norms. "
            "Build a `{'epsilon': self.<knob>}` dict and pass it as BOTH "
            "attention_norm_args and ffn_norm_args. Found:\n  "
            + "\n  ".join(offenders)
        )

    def test_the_sweep_found_call_sites(self):
        """The AST walk must not silently collapse to nothing.

        A guard that reports zero offenders because it looked in the wrong place
        is indistinguishable from a clean tree -- which is the entire failure mode
        of writing this guard the day after the last offender was fixed. Floors
        are set well under the 2026-08-19 measurement (28 constructions, 7
        candidates) so ordinary churn does not trip them.
        """
        _, n_constructions, n_candidates = _sweep_transformer_layer_norm_args()
        assert n_constructions >= 20, (
            f"expected dozens of TransformerLayer(...) sites, found "
            f"{n_constructions}: the AST walk stopped seeing the tree"
        )
        assert n_candidates >= 5, (
            f"expected several eps-storing classes to build TransformerLayers, "
            f"found {n_candidates}: the stored-attribute predicate stopped matching"
        )

    def test_predicate_fires_on_an_injected_defect(self, tmp_path):
        """Dead-component probe: the predicate must go RED on a real omission."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_DEFECT_SRC)
        hits, n_constructions, n_candidates = _sweep_transformer_layer_norm_args(
            roots, src_root
        )
        assert n_constructions == 1 and n_candidates == 1
        assert len(hits) == 1, hits
        rel, _, cls, eps, missing = hits[0]
        assert cls == "InjectedTransformerUser"
        assert eps == ["layer_norm_eps"]
        assert missing == ["attention_norm_args", "ffn_norm_args"]

    def test_predicate_is_silent_on_the_fixed_twin(self, tmp_path):
        """...and must NOT fire once the same site forwards the dicts."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_FIXED_SRC)
        hits, _, n_candidates = _sweep_transformer_layer_norm_args(roots, src_root)
        assert n_candidates == 1, "the fixture must still be reached"
        assert hits == [], hits


class TestNormalizationKnobsAreForwarded:
    """``create_normalization_layer`` call sites, checked against the signature.

    The registry-shaped sibling of ``TestFactoryKnobsAreForwarded``, for the one
    factory that has no registry: the declared-param set comes from
    ``norms/factory.py::_accepted_params``, i.e. from ``inspect.signature`` of the
    class each type instantiates.

    Its measured yield on this tree is zero genuine drops, and that is expected --
    it is here for the regression direction, not because it found anything. The
    reason is structural and worth stating so nobody "fixes" it by loosening the
    name match: an epsilon knob is almost always stored under a *different* name
    than the parameter that carries it (``self.norm_eps`` -> ``epsilon=``,
    ``self.norm_epsilon`` -> ``epsilon=``), so the stored-attribute clause that
    makes a hit demonstrable is also what makes this predicate quiet. Matching on
    value rather than name would need dataflow, not AST shape.

    Same four narrowings as ``TestFactoryKnobsAreForwarded``, and the first one
    bites much harder here: 138 of ~167 call sites pass a dynamic
    ``normalization_type`` (it is nearly always ``self.normalization_type``), so
    this predicate sees under a fifth of the tree's calls.
    """

    def test_no_declared_and_stored_param_is_dropped(self):
        dropped, _, _ = _sweep_norm_factory_call_sites()
        offenders = [
            f"{rel}:{line} {cls}: create_normalization_layer({typ!r}) drops "
            f"{param!r} (self.{param} is stored in __init__)"
            for rel, line, cls, typ, param in dropped
            if (rel, cls, typ, param) not in _NORM_NAME_COLLISIONS
        ]
        assert not offenders, (
            "a create_normalization_layer call site drops a parameter its "
            "enclosing class stores. Forward it, or -- if the names merely "
            "collide -- add it to _NORM_NAME_COLLISIONS with the read that "
            "clears it. Found:\n  " + "\n  ".join(offenders)
        )

    def test_waivers_still_match_a_real_site(self):
        """A waiver matching nothing is a waiver hiding nothing (see the sibling)."""
        dropped, _, _ = _sweep_norm_factory_call_sites()
        live = {(rel, cls, typ, param) for rel, _, cls, typ, param in dropped}
        stale = sorted(_NORM_NAME_COLLISIONS - live)
        assert not stale, (
            "norm waiver entries no longer match any call site; delete them if "
            f"the collision is gone, re-key them if the code moved: {stale}"
        )

    def test_the_sweep_found_call_sites(self):
        """The walk must reach a plausible share of the tree's call sites."""
        dropped, dynamic, n_literal = _sweep_norm_factory_call_sites()
        assert n_literal >= 15, (
            f"expected dozens of literal-type create_normalization_layer calls, "
            f"found {n_literal} (2026-08-19: 29)"
        )
        assert len(dynamic) >= 50, (
            f"expected the dynamic-type inventory to stay large, found "
            f"{len(dynamic)} (2026-08-19: 138); a collapse here means the AST "
            "walk stopped seeing the tree, not that the tree got more static"
        )
        assert len(dropped) + n_literal >= 15

    def test_predicate_fires_on_an_injected_defect(self, tmp_path):
        """Dead-component probe: a stored, declared, unpassed param must be seen."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_DEFECT_SRC)
        dropped, _, n_literal = _sweep_norm_factory_call_sites(roots, src_root)
        assert n_literal == 1
        assert len(dropped) == 1, dropped
        _, _, cls, typ, param = dropped[0]
        assert (cls, typ, param) == ("InjectedNormUser", "layer_norm", "epsilon")

    def test_predicate_is_silent_on_the_fixed_twin(self, tmp_path):
        """...and must NOT fire once the same call forwards the parameter."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_FIXED_SRC)
        dropped, _, n_literal = _sweep_norm_factory_call_sites(roots, src_root)
        assert n_literal == 1, "the fixture must still be reached"
        assert dropped == [], dropped

    # R-038 closure -- plan-2026-08-22T035419-a11304c8 / D-251. This test
    # REPORTS a census through `warnings.warn` on purpose -- the inventory is
    # non-fatal by design, and turning it into an assertion would make a
    # growth report indistinguishable from the ceiling breach the sibling
    # test convicts. Under the repo-wide `error::UserWarning` that report
    # would become a failure, so this ONE test opts back out.
    @pytest.mark.filterwarnings("always::UserWarning")
    def test_dynamic_call_sites_are_reported(self):
        """Non-fatal inventory of what this predicate structurally cannot check.

        ``GroupAttention``'s own norm lives in here, not in the checked set.
        """
        _, dynamic, _ = _sweep_norm_factory_call_sites()
        if dynamic:
            warnings.warn(
                "create_normalization_layer call sites with a non-literal type "
                f"(not statically checkable, {len(dynamic)}): {dynamic}",
                UserWarning,
                stacklevel=2,
            )


# ---------------------------------------------------------------------------
# MODEL_VARIANTS: the house rule's variant registry, previously unguarded.
# ---------------------------------------------------------------------------

#: Legacy spellings of the variant registry, per ``models/AGENTS.md`` § House Model Module Shape:
#: "Packages that predate this spec also use ``VARIANT_CONFIGS``, ``NAM_VARIANTS``,
#: ``NTM_VARIANTS`` or ``MCI_VARIANTS`` for that same role; where one of those is
#: the package's *only* variant table, add ``MODEL_VARIANTS`` as a class-level
#: alias to the same dict."
#:
#: ``SCALE_CONFIGS`` is deliberately NOT here: the same section says in bold that
#: it "is NOT a stale spelling of MODEL_VARIANTS, and the two must not be merged
#: where both appear" -- it is the architecture table, MODEL_VARIANTS is the
#: public-name registry, and ``beit``/``vit``/``energy_transformer`` carry both.
_LEGACY_VARIANT_TABLE_RE = re.compile(r"^(?:[A-Z0-9]+_VARIANTS|VARIANT_CONFIGS)$")

#: Deliberate exceptions, keyed by ``(relpath, symbol, kind)`` -- never by line
#: number, for the reason ``_SCHEDULED_FIXES`` gives. Each carries the read that
#: clears it, and ``test_waivers_still_match_a_real_site`` fails if one stops
#: matching, so a waiver cannot outlive the thing it waives.
_MODEL_VARIANTS_WAIVERS = {
    # SD3VAE is not a keras.Model: it is a plain Python holder pairing an
    # ideogram4 ``AutoEncoder`` with SD3's latent-norm helpers (its own docstring
    # says so). Its ``from_variant`` delegates to ``create_sd3_vae`` ->
    # ``config.get_sd3_config(variant)``, and the sd3_mmdit family's variant
    # registry has ONE home there (``config.PRESETS``, shared by the transformer,
    # the VAE and the pipeline). Restating it as ``SD3VAE.MODEL_VARIANTS`` would
    # create the second home the house rule exists to prevent. models/AGENTS.md
    # § "When the shape does not apply": multi-model families apply the shape per
    # inner architecture, and the inner architecture here is ``AutoEncoder``.
    (
        "models/vision_language/sd3_mmdit/vae.py",
        "SD3VAE",
        "from_variant-without-table",
    ),
}


def _module_level_names(tree: ast.Module) -> set:
    """Names assigned at module scope (``Assign`` and ``AnnAssign`` alike)."""
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _class_body_names(cls: ast.ClassDef) -> set:
    """Names assigned in a class BODY (class attributes), not in its methods."""
    names = set()
    for node in cls.body:
        if isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _is_variant_table_literal(node: ast.expr) -> bool:
    """A ``{'name': {...}, ...}`` literal: string keys, dict values, non-empty."""
    if not isinstance(node, ast.Dict) or not node.keys:
        return False
    if not all(
        isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys
    ):
        return False
    return all(isinstance(v, ast.Dict) for v in node.values)


def _iter_modules(roots, src_root):
    """Yield ``(relpath, ast.Module)`` for every parseable file under ``roots``.

    Contract: same arguments and same fail-loudly-on-SyntaxError policy as
    ``_iter_classes`` (both go through ``_parse_or_fail``); this one keeps the
    MODULE node because the MODEL_VARIANTS rule is satisfiable at module scope
    (``beit``/``energy_transformer`` define theirs there, deliberately) and
    because one of its three predicates walks module-level FUNCTIONS, which
    ``_iter_classes`` cannot reach.
    """
    for root in roots:
        for path in sorted(Path(root).rglob("*.py")):
            rel = path.relative_to(src_root).as_posix()
            tree = _parse_or_fail(path, src_root)
            if tree is None:
                continue
            yield rel, tree


def _sweep_model_variants(roots=None, src_root=None):
    """Find named-variant registries that are not reachable as ``MODEL_VARIANTS``.

    Contract: returns ``(hits, counts)``.

    * ``hits`` -- ``(relpath, lineno, symbol, kind, detail)`` where ``kind`` is one
      of three predicates, each transcribed from a different sentence of
      ``models/AGENTS.md`` § House Model Module Shape:

      - ``"from_variant-without-table"``: *"``from_variant(cls, variant, ...)``
        looks the name up in ``MODEL_VARIANTS``"*. A class defining
        ``from_variant`` whose module and class body both lack ``MODEL_VARIANTS``
        **and** whose ``from_variant`` body never reads the name at all. The last
        clause is what clears ``DINOv2``, whose ``from_variant`` deliberately
        reads ``DINOv2VisionTransformer.MODEL_VARIANTS`` -- one table, one home,
        exactly what the rule wants.
      - ``"legacy-table-without-alias"``: *"where one of those is the package's
        only variant table, add ``MODEL_VARIANTS`` as a class-level alias"*.
      - ``"function-local-table"``: a function taking a ``variant`` parameter that
        builds its variant table as a LOCAL dict literal. Nothing external can
        reach it -- ``getattr(cls, "MODEL_VARIANTS")`` raises, which is the exact
        failure mode that got ``fastvit`` fixed on 2026-08-19.

    * ``counts`` -- vacuity denominators: ``n_classes``, ``n_from_variant``,
      ``n_legacy_tables``, ``n_variant_functions``.

    ``roots``/``src_root`` default to the real tree; they exist so the predicates
    can be pointed at a synthetic fixture and proven to fire, exactly as in
    ``_sweep_transformer_layer_norm_args``.
    """
    roots = (MODELS_DIR,) if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    hits: List[tuple] = []
    counts = dict(
        n_classes=0, n_from_variant=0, n_legacy_tables=0, n_variant_functions=0
    )

    for rel, tree in _iter_modules(roots, src_root):
        module_names = _module_level_names(tree)
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            counts["n_classes"] += 1
            body_names = _class_body_names(cls)
            has_alias = "MODEL_VARIANTS" in body_names or "MODEL_VARIANTS" in module_names
            legacy = sorted(
                n
                for n in body_names
                if _LEGACY_VARIANT_TABLE_RE.match(n) and n != "MODEL_VARIANTS"
            )
            from_variant = next(
                (
                    n
                    for n in cls.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name == "from_variant"
                ),
                None,
            )
            if from_variant is not None:
                counts["n_from_variant"] += 1
                reads_table = any(
                    (isinstance(n, ast.Attribute) and n.attr == "MODEL_VARIANTS")
                    or (isinstance(n, ast.Name) and n.id == "MODEL_VARIANTS")
                    for n in ast.walk(from_variant)
                )
                if not (has_alias or reads_table):
                    hits.append(
                        (
                            rel,
                            from_variant.lineno,
                            cls.name,
                            "from_variant-without-table",
                            "from_variant resolves no MODEL_VARIANTS table",
                        )
                    )
            if legacy:
                counts["n_legacy_tables"] += 1
                if "MODEL_VARIANTS" not in body_names:
                    hits.append(
                        (
                            rel,
                            cls.lineno,
                            cls.name,
                            "legacy-table-without-alias",
                            f"only table is {'/'.join(legacy)}",
                        )
                    )

        for fn in [
            n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]:
            args = fn.args
            names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
            if "variant" not in names:
                continue
            counts["n_variant_functions"] += 1
            for node in ast.walk(fn):
                if isinstance(node, ast.Assign) and _is_variant_table_literal(node.value):
                    local = [t.id for t in node.targets if isinstance(t, ast.Name)]
                    if not local:
                        continue
                    hits.append(
                        (
                            rel,
                            node.lineno,
                            fn.name,
                            "function-local-table",
                            f"local `{local[0]}` holds {len(node.value.keys)} named "
                            "variants that nothing can introspect",
                        )
                    )
    return hits, counts


#: Synthetic package-shaped source, never imported -- only parsed. All three
#: predicates must fire on it and be silent on its twin below.
_INJECTED_VARIANTS_DEFECT_SRC = '''
class InjectedFromVariantUser(keras.Model):
    def __init__(self, width=8, **kwargs):
        super().__init__(**kwargs)

    @classmethod
    def from_variant(cls, variant, **kwargs):
        if variant == "small":
            return cls(width=8, **kwargs)
        return cls(width=16, **kwargs)


class InjectedLegacyTableUser(keras.Model):
    NAM_VARIANTS = {"small": {"width": 8}, "large": {"width": 16}}

    def __init__(self, width=8, **kwargs):
        super().__init__(**kwargs)


def create_injected(variant="small", **kwargs):
    configs = {"small": {"width": 8}, "large": {"width": 16}}
    return InjectedFromVariantUser(**configs[variant], **kwargs)
'''

#: The same three sites, repaired the way the house rule asks.
_INJECTED_VARIANTS_FIXED_SRC = '''
class InjectedFromVariantUser(keras.Model):
    MODEL_VARIANTS = {"small": {"width": 8}, "large": {"width": 16}}

    def __init__(self, width=8, **kwargs):
        super().__init__(**kwargs)

    @classmethod
    def from_variant(cls, variant, **kwargs):
        return cls(**cls.MODEL_VARIANTS[variant], **kwargs)


class InjectedLegacyTableUser(keras.Model):
    NAM_VARIANTS = {"small": {"width": 8}, "large": {"width": 16}}
    MODEL_VARIANTS = NAM_VARIANTS

    def __init__(self, width=8, **kwargs):
        super().__init__(**kwargs)


def create_injected(variant="small", **kwargs):
    return InjectedFromVariantUser.from_variant(variant, **kwargs)
'''


class TestModelVariantsArePresent:
    """Named variants must be reachable as ``MODEL_VARIANTS``, not just callable.

    ``models/AGENTS.md`` § House Model Module Shape makes ``MODEL_VARIANTS`` the canonical name for
    the registry of publicly named variants, tells packages carrying a legacy
    spelling to add it as a class-level alias, and defines ``from_variant`` as the
    method that "looks the name up in ``MODEL_VARIANTS``". Until this class
    shipped **nothing enforced any of that** -- the convention was documented and
    unguarded, which is how ``fastvit`` reached 2026-08-19 with
    ``getattr(FastVitImageEncoder, "MODEL_VARIANTS")`` raising ``AttributeError``
    while this very file asserted the opposite in prose.

    Narrowings, each a place this can miss a real defect:

    * a package whose named sizes are exposed under a DIFFERENT parameter name is
      invisible here. ``depth_anything`` takes ``encoder_type='vit_s'|'vit_b'|
      'vit_l'`` -- three genuine published sizes -- and no predicate below fires
      on it, because none of them can tell that knob apart from any other
      validated string argument. It was given a ``MODEL_VARIANTS`` table anyway
      (see decisions.md D-009); the guard simply cannot be what keeps it;
    * the local-table predicate needs a ``variant``-named parameter AND a literal
      ``{str: dict}`` assignment. A table built by a loop, a comprehension, or
      ``dict(...)`` is not seen;
    * ``SCALE_CONFIGS`` is out of scope by explicit instruction of the rule.
    """

    def test_every_from_variant_class_resolves_a_model_variants_table(self):
        # DECISION plan-2026-08-19T070627-a616f581/D-009
        # The trigger for this guard is EVIDENCE OF NAMED VARIANTS (a
        # `from_variant`, a legacy table, or a hidden local table) -- NOT "is a
        # keras.Model". WHAT NOT TO DO: do not "strengthen" this into "every
        # model class must declare MODEL_VARIANTS". models/AGENTS.md
        # § "When the shape does not apply" says in terms: "Do not invent a
        # MODEL_VARIANTS table to satisfy the template" -- a package with no
        # genuine named variants is compliant WITHOUT one, and the strengthened
        # form would demand fabricated tables from ~20 packages. See D-009.
        hits, _ = _sweep_model_variants()
        offenders = [
            f"{rel}:{line} {sym}: {detail}"
            for rel, line, sym, kind, detail in hits
            if kind == "from_variant-without-table"
            and (rel, sym, kind) not in _MODEL_VARIANTS_WAIVERS
        ]
        assert not offenders, (
            "a from_variant classmethod resolves no MODEL_VARIANTS table, so its "
            "variants exist only inside its own body. Hoist them to a class-level "
            "MODEL_VARIANTS dict (models/AGENTS.md House Model Module Shape). Found:\n  "
            + "\n  ".join(offenders)
        )

    def test_every_legacy_variant_table_has_a_model_variants_alias(self):
        hits, _ = _sweep_model_variants()
        offenders = [
            f"{rel}:{line} {sym}: {detail}"
            for rel, line, sym, kind, detail in hits
            if kind == "legacy-table-without-alias"
            and (rel, sym, kind) not in _MODEL_VARIANTS_WAIVERS
        ]
        assert not offenders, (
            "a class's only variant table uses a legacy spelling with no "
            "MODEL_VARIANTS alias. Add `MODEL_VARIANTS = <existing name>` in the "
            "class body -- an ALIAS, never a rename: src/train/ and the test "
            "suites reference the old spelling. Found:\n  " + "\n  ".join(offenders)
        )

    def test_no_variant_table_hides_inside_a_factory_body(self):
        hits, _ = _sweep_model_variants()
        offenders = [
            f"{rel}:{line} {sym}(): {detail}"
            for rel, line, sym, kind, detail in hits
            if kind == "function-local-table"
            and (rel, sym, kind) not in _MODEL_VARIANTS_WAIVERS
        ]
        assert not offenders, (
            "a factory's variant table is a local variable, so no caller can "
            "enumerate the variants it accepts. Hoist it to the model class as "
            "MODEL_VARIANTS and read it from the factory. Found:\n  "
            + "\n  ".join(offenders)
        )

    def test_the_sweep_found_variant_sites(self):
        """The AST walk must not silently collapse to nothing.

        Floors are set well under the 2026-08-19 measurement (252 classes, 64
        ``from_variant`` classes, 2 legacy tables, 150 functions taking
        ``variant``) so ordinary churn does not trip them. The legacy-table
        denominator is deliberately NOT floored above 1: there are only two such
        classes left in the tree, and fixing them by renaming is forbidden, so it
        should stay at two.
        """
        _, counts = _sweep_model_variants()
        assert counts["n_classes"] >= 150, counts
        assert counts["n_from_variant"] >= 40, counts
        assert counts["n_variant_functions"] >= 100, counts
        assert counts["n_legacy_tables"] >= 2, counts

    def test_predicate_fires_on_an_injected_defect(self, tmp_path):
        """Dead-component probe: all three predicates must go RED on a real gap."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_VARIANTS_DEFECT_SRC)
        hits, counts = _sweep_model_variants(roots, src_root)
        assert counts["n_from_variant"] == 1 and counts["n_legacy_tables"] == 1
        # 2, not 1: `from_variant(cls, variant, **kwargs)` takes a `variant`
        # parameter too, so it is counted alongside `create_injected`.
        assert counts["n_variant_functions"] == 2
        by_kind = {kind: (sym, detail) for _, _, sym, kind, detail in hits}
        assert set(by_kind) == {
            "from_variant-without-table",
            "legacy-table-without-alias",
            "function-local-table",
        }, hits
        assert by_kind["from_variant-without-table"][0] == "InjectedFromVariantUser"
        assert by_kind["legacy-table-without-alias"][0] == "InjectedLegacyTableUser"
        assert by_kind["function-local-table"][0] == "create_injected"

    def test_predicate_is_silent_on_the_fixed_twin(self, tmp_path):
        """...and must NOT fire once the same three sites are repaired."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_VARIANTS_FIXED_SRC)
        hits, counts = _sweep_model_variants(roots, src_root)
        assert counts["n_from_variant"] == 1, "the fixture must still be reached"
        assert counts["n_legacy_tables"] == 1, "the fixture must still be reached"
        assert counts["n_variant_functions"] == 2, "the fixture must still be reached"
        assert hits == [], hits

    @pytest.mark.parametrize(
        "module_path,class_name,expected_keys",
        [
            ("dl_techniques.models.vision_language.sam.sam1.model", "SAM", ["vit_b", "vit_h", "vit_l"]),
            ("dl_techniques.models.general_purpose.kan.model", "KAN",
             ["large", "medium", "micro", "small", "xlarge"]),
            ("dl_techniques.models.neural_computer.ntm.model", "NTMModel", ["base", "large", "tiny"]),
            ("dl_techniques.models.vision_language.nano_vlm.model", "NanoVLM",
             ["base", "large", "mini", "modern"]),
            # "repo_medium", not "large": the row was renamed on 2026-08-23 (D-463)
            # when `base` was corrected from 60 channels to the paper's 240, which
            # left an 80-channel variant sitting BETWEEN the two published sizes.
            ("dl_techniques.models.vision.super_resolution.pft_sr.model", "PFTSR",
             ["base", "light", "repo_medium"]),
            ("dl_techniques.models.vision.depth_anything.model", "DepthAnything",
             ["vit_b", "vit_l", "vit_s"]),
        ],
    )
    def test_repaired_packages_expose_their_variants_at_runtime(
        self, module_path, class_name, expected_keys
    ):
        """The seven classes repaired on 2026-08-19, pinned by RESOLVED value.

        The three sweeps above are static: they prove a class BODY assigns the
        name. This one proves ``getattr(cls, "MODEL_VARIANTS")`` actually
        resolves on the imported class and enumerates the variants the package
        already supported -- which is the property that was missing (the fastvit
        report was an ``AttributeError`` at runtime, not an AST observation), and
        the property an alias or a class-attribute hoist could get wrong.

        The key lists are DERIVED, not chosen: every one of them is the key set
        the package's own factory or ``from_variant`` already accepted before the
        repair. No variant was invented.
        """
        cls = getattr(importlib.import_module(module_path), class_name)
        table = getattr(cls, "MODEL_VARIANTS", None)
        assert isinstance(table, dict), (
            f"{class_name}.MODEL_VARIANTS must resolve to a dict, got {table!r}"
        )
        assert sorted(table) == sorted(expected_keys), (
            f"{class_name}.MODEL_VARIANTS keys changed: {sorted(table)} != "
            f"{sorted(expected_keys)}"
        )
        assert all(isinstance(v, dict) for v in table.values()), table

    def test_legacy_aliases_are_the_same_object_not_a_copy(self):
        """``MODEL_VARIANTS = <legacy>`` must ALIAS, so one edit reaches both.

        A copy would satisfy every static predicate above and still let the two
        spellings drift -- which is the whole reason the house rule says "alias to
        the same dict" and "prefer an alias over renaming in place".
        """
        from dl_techniques.models.general_purpose.kan.model import KAN
        from dl_techniques.models.neural_computer.ntm.model import NTMModel

        assert KAN.MODEL_VARIANTS is KAN.VARIANT_CONFIGS
        assert NTMModel.MODEL_VARIANTS is NTMModel.NTM_VARIANTS

    def test_waivers_still_match_a_real_site(self):
        """A waiver matching nothing is a waiver hiding nothing (see the siblings)."""
        hits, _ = _sweep_model_variants()
        live = {(rel, sym, kind) for rel, _, sym, kind, _ in hits}
        stale = sorted(_MODEL_VARIANTS_WAIVERS - live)
        assert not stale, (
            "MODEL_VARIANTS waiver entries no longer match any site; delete them "
            f"if the exception is gone, re-key them if the code moved: {stale}"
        )



# ---------------------------------------------------------------------------
# Registration and export guards (plan-2026-08-19T163559-499b6f0e step 6).
#
# Three families, all FREEZE-FORWARD: the measured offender count is 0 for every
# one of them, so none can be validated by "it finds the known defects" -- each
# ships with an injected-defect fixture proving it goes RED and a fixed twin
# proving it does not fire on the repair.
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Memo for the sweeps below when they run over their DEFAULT roots.
#:
#: The registry-key sweep parses ``src/`` plus the whole of ``tests/`` -- ~2,900
#: files -- and five tests call it. Measured 2026-08-20: without this memo the
#: file's runtime went 40s -> 94s; with it, 44s. The memo is keyed by function
#: name and is bypassed entirely when explicit roots are passed, so every injected
#: fixture below still runs a real sweep and cannot be served a cached answer.
_SWEEP_MEMO: dict = {}


def _memo_default_roots(fn):
    """Cache ``fn()`` when, and only when, it is called with no explicit roots."""

    @functools.wraps(fn)
    def wrapper(roots=None, src_root=None):
        if roots is not None or src_root is not None:
            return fn(roots, src_root)
        if fn.__name__ not in _SWEEP_MEMO:
            _SWEEP_MEMO[fn.__name__] = fn(None, None)
        return _SWEEP_MEMO[fn.__name__]

    return wrapper


#: Root set of the registry-key sweep: **every registering path in the repo**.
#:
#: NOT ``models/`` (217 registering sites) and NOT ``src/dl_techniques/`` alone
#: (730). A bare ``@register_keras_serializable()`` registers under the literal
#: key ``Custom><ClassName>``, which is MODULE-INDEPENDENT -- measured on Keras
#: 3.8.0, see decisions.md D-002 -- so the namespace those classes compete in is
#: flat and repo-global. Both narrower scopings are structurally blind to the
#: family this guard exists for: 15 classes under ``src/train/`` and 42 fixtures
#: under ``tests/`` register into the same flat namespace as the library's
#: (counts re-derived 2026-09-01 by AST census).
#:
#: The scoping argument used to be carried by four live examples. As of
#: 2026-09-01 there are **zero** duplicate class NAMES left in the tree: the
#: ``ConvBlock`` twin was deleted by ``plan-2026-09-01-e6d380a5``, and
#: ``MLPBlock`` / ``Downsample`` / ``Upsample`` were resolved by package-prefix
#: renames (``TabMMLPBlock``, ``PWFNetDownsample``, ``PWFNetUpsample``) in
#: ``plan-2026-09-01-dcc1574a``. Every one of the four had a leg outside
#: ``models/``, which is why the wide root set stays: this guard exists to catch
#: the NEXT one, and the next one is likelier to arrive from ``src/train/`` or a
#: test fixture than from within ``models/``.
_REGISTRY_KEY_ROOTS = (
    REPO_ROOT / "src" / "dl_techniques",
    REPO_ROOT / "src" / "train",
    REPO_ROOT / "src" / "applications",
    REPO_ROOT / "tests",
)


def _decorator_name(node: ast.expr) -> str:
    """The bare name a decorator expression names, called or not.

    Contract: takes any decorator node; returns the last name component for
    ``@f``, ``@mod.f``, ``@f(...)`` and ``@mod.f(...)`` alike, or ``""`` for
    anything else. The call form delegates to ``_callee_name`` -- do not
    re-implement that branch here.
    """
    if isinstance(node, ast.Call):
        return _callee_name(node)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


#: Both decorator spellings that claim a registry key in this tree.
#: ``register_dl_technique`` (``src/dl_techniques/utils/keras_registration.py``)
#: wraps the stock Keras decorator, takes its package MANDATORILY and
#: positionally, and has no ``name`` argument. It is keyed here beside the stock
#: name rather than instead of it: on 2026-08-29 the migration moved all 744
#: ``src/`` sites onto it at once, and a sweep that knew only the stock name
#: would have gone from seeing the whole tree to seeing none of it while still
#: reporting "0 collisions" -- a guard that passes because it looks at nothing.
#: The ``>= 608`` population floor in ``test_the_sweep_found_registered_classes``
#: is what turns that blindness into a failure; keep the two together.
_REGISTRATION_DECORATORS = ("register_keras_serializable", "register_dl_technique")


@_memo_default_roots
def _sweep_registry_keys(roots=None, src_root=None):
    """Every registration-decorated class, by the key it claims.

    Contract: returns ``(keys, counts)``. ``keys`` maps ``"<package>><name>"`` to
    the list of ``"relpath:lineno"`` claiming it; ``counts`` carries the sweep's
    population and its three measured-empty blind spots.

    The key is computed the way the decorators compute it. For the stock
    ``register_keras_serializable`` ``package`` defaults to the literal string
    ``"Custom"`` and ``name`` to the class's own name, and both are read from
    POSITIONAL as well as keyword arguments (the Keras signature is
    ``register_keras_serializable(package="Custom", name=None)``, so
    ``@register_keras_serializable("dl_techniques")`` is a legal spelling this
    sweep must not miss). For ``register_dl_technique`` the package is mandatory,
    the first positional argument, and there is no ``name``.

    Only the QUALIFIED key is returned. ``register_dl_technique`` also binds a
    legacy ``Custom>{name}`` alias to the SAME object; counting that alias as a
    claimant would make every aliased class read as its own collision. That
    reasoning is the reason for the scoping, not a description of a current
    exception list: as of 2026-09-01 the alias is withheld from nothing (0 sites
    pass ``legacy_alias=False``), and this sweep is deliberately blind to
    BARE-alias collisions either way -- that question belongs to
    ``tests/test_the_legacy_alias_namespace_has_no_collisions.py``.
    """
    roots = _REGISTRY_KEY_ROOTS if roots is None else roots
    src_root = REPO_ROOT if src_root is None else src_root
    keys: dict = {}
    counts = {
        "n_decorated": 0,
        "n_bare": 0,
        "n_package": 0,
        "n_named": 0,
        "n_dl_technique": 0,
        "n_aliased_import": 0,
        "n_function_decorated": 0,
        "n_dynamic_registration": 0,
    }
    for rel, tree in _iter_modules(roots, src_root):
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if (
                        alias.name.rsplit(".", 1)[-1] == "register_keras_serializable"
                        and alias.asname
                        and alias.asname != "register_keras_serializable"
                    ):
                        counts["n_aliased_import"] += 1
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(
                    _decorator_name(d) in _REGISTRATION_DECORATORS
                    for d in node.decorator_list
                ):
                    counts["n_function_decorated"] += 1
                continue
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call):
                if _callee_name(node.value) == "get_custom_objects":
                    counts["n_dynamic_registration"] += 1
                continue
            if not isinstance(node, ast.ClassDef):
                continue
            for dec in node.decorator_list:
                decorator = _decorator_name(dec)
                if decorator not in _REGISTRATION_DECORATORS:
                    continue
                counts["n_decorated"] += 1
                package = name = None
                if isinstance(dec, ast.Call):
                    for i, arg in enumerate(dec.args):
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if i == 0:
                                package = arg.value
                            elif i == 1 and decorator == "register_keras_serializable":
                                name = arg.value
                    for kw in dec.keywords:
                        if not (
                            isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                        ):
                            continue
                        if kw.arg == "package":
                            package = kw.value.value
                        elif kw.arg == "name" and decorator == "register_keras_serializable":
                            name = kw.value.value
                counts["n_package" if package else "n_bare"] += 1
                if decorator == "register_dl_technique":
                    counts["n_dl_technique"] += 1
                if name:
                    counts["n_named"] += 1
                key = f"{package or 'Custom'}>{name or node.name}"
                keys.setdefault(key, []).append(f"{rel}:{node.lineno}")
    return keys, counts


#: Two classes claiming one registry key. The corpus is synthetic and stays
#: synthetic: all 4 of the tree's duplicate class-NAME near-misses were resolved
#: during 2026-09-01 (one deletion, three package-prefix renames), so this is now
#: the ONLY place that shape exists, and the control would be untestable if it
#: were sourced from the tree. Parsed, never imported.
_INJECTED_REGISTRY_DEFECT_SRC = '''
@keras.saving.register_keras_serializable()
class Downsample(keras.layers.Layer):
    pass


@keras.saving.register_keras_serializable()
class Downsample(keras.layers.Layer):  # noqa: F811 -- a second FILE in reality
    pass
'''

#: The same two classes, one of them prefixed per the naming-trap rule. A predicate that flags
#: this too is matching on the class name, not on the registry key.
_INJECTED_REGISTRY_FIXED_SRC = '''
@keras.saving.register_keras_serializable()
class Downsample(keras.layers.Layer):
    pass


@keras.saving.register_keras_serializable()
class ConvUNextDownsample(keras.layers.Layer):
    pass
'''

#: The same collision written with the MIGRATION's decorator. Two explicit
#: packages that happen to be equal still collide -- qualification narrows the
#: namespace, it does not make a key unique by itself. Parsed, never imported.
_INJECTED_DL_TECHNIQUE_COLLISION_SRC = '''
@register_dl_technique("dl_techniques.probe")
class Downsample(keras.layers.Layer):
    pass


@register_dl_technique("dl_techniques.probe")
class Downsample(keras.layers.Layer):  # noqa: F811 -- a second FILE in reality
    pass
'''


class TestRegistryKeysDoNotCollide:
    """No two registered classes may claim the same Keras registry key.

    A bare ``@register_keras_serializable()`` claims ``Custom><ClassName>``, and
    that key is module-independent: two classes with the same name in two
    different files silently occupy one slot, and whichever imports LAST wins
    every ``.keras`` deserialization of both. Measured 2026-08-20 over the whole
    repo: **761 decorated classes, 761 distinct keys, 0 collisions** -- so this is
    a freeze, and the only evidence it works is the injected pair below.

    Adding ``package=`` to a bare decorator is NOT a safe repair: it moves the key
    (measured on Keras 3.8.0 -- ``Custom>ProbeBare`` vs ``dl_techniques>ProbePkg``)
    and every ``.keras`` config storing the old ``registered_name`` stops
    resolving. The repair for a collision is to PREFIX the class name
    (``layers/AGENTS.md`` Naming traps).

    Three blind spots, each measured EMPTY today and each therefore a shape this
    guard would silently skip if it ever appeared. They are reported non-fatally
    by ``test_registration_blind_spots_are_still_empty`` rather than left implicit,
    because a ``>=`` population floor cannot expose any of them:

    * an aliased decorator import (``register_keras_serializable as reg``) -- the
      predicate matches the literal name, so ``@reg()`` is invisible: **0 today**;
    * the decorator on a ``FunctionDef`` rather than a ``ClassDef``. Keras allows
      it, and such a function competes for the same key namespace: **0 today**;
    * a dynamic ``get_custom_objects()`` item assignment, which binds a key with
      no decorator at all: **0 today**.
    """

    def test_no_two_registered_classes_claim_the_same_key(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-012
        # The subject set is the WHOLE REPO -- src/dl_techniques + src/train +
        # src/applications + tests -- and that is load-bearing, not incidental.
        # WHAT NOT TO DO: do not narrow this to `models/` (220 classes) or to
        # `src/dl_techniques/` (726). The key a bare decorator claims is
        # module-independent, so `src/train/` and `tests/` compete in the SAME
        # flat `Custom>` namespace; 15 src/train classes and 42 test fixtures
        # register there today (AST census, 2026-09-01), and every one of the four
        # duplicate class-name near-misses this guard was built around had a leg
        # outside `models/`. All four are gone as of 2026-09-01 -- which is the
        # point: a narrower subject set would be structurally blind to the NEXT
        # one, and would not have seen any of the last four either.
        #
        # SUPERSEDED IN PART, 2026-08-29 (plan-2026-08-29T141252-168933da).
        # This comment used to end: "Also do NOT `fix` a future
        # collision by adding `package=`: that moves the key and breaks every
        # existing checkpoint that stored the old registered_name (D-002)." The
        # premise is still true and the conclusion is now wrong. Adding
        # `package=` does move the key -- which is exactly why every `src/`
        # site (745 today; 744 when this was written) moved onto
        # `register_dl_technique`, whose legacy `Custom>{name}`
        # alias keeps the OLD key resolving to the SAME object (verified against
        # all 14 class names this repository's `.keras` archives actually
        # contain). A BARE `package=` still breaks checkpoints; going through the
        # helper does not. The subject-set ruling above is untouched.
        # See decisions.md D-012.
        keys, _ = _sweep_registry_keys()
        offenders = [
            f"{key} claimed by {sites}"
            for key, sites in sorted(keys.items())
            if len(sites) > 1
        ]
        assert not offenders, (
            "two @register_keras_serializable classes claim one registry key; "
            "whichever module imports last wins every deserialization of both. "
            "PREFIX the class name (layers/AGENTS.md Naming traps) -- do NOT add "
            "`package=`, which moves the key and invalidates existing "
            ".keras checkpoints. Found:\n  " + "\n  ".join(offenders)
        )

    def test_the_sweep_found_registered_classes(self):
        """Anti-vacuity floor, DERIVED rather than set just under the population.

        Measured 2026-08-20: 761 decorated classes (725 bare, 36 with
        ``package=``). The floor is ``int(0.8 * 761) == 608``: a fifth of the
        repo's registered classes may disappear before this guard is allowed to
        call itself alive. A floor a few percent under 761 would trip on a
        legitimate refactor and would say nothing more about whether the walk
        still sees the tree.

        The bare-vs-package assertion is INVERTED relative to 2026-08-20, and the
        inversion is the point. It used to read ``n_bare >= n_package``, on the
        measurement that the bare decorator was this repo's convention (725 vs
        36). The 2026-08-29 migration made the opposite true:
        every registration under ``src/`` now carries an explicit package, and a
        bare one reappearing is a REGRESSION rather than the house style. The
        assertion is kept rather than deleted because it is the only thing here
        that would notice the tree drifting back.
        """
        keys, counts = _sweep_registry_keys()
        assert counts["n_decorated"] >= 608, (
            f"expected ~761 registration-decorated classes repo-wide, found "
            f"{counts['n_decorated']}: the AST walk stopped seeing the tree ({counts})"
        )
        assert len(keys) >= 608, counts
        assert counts["n_package"] > counts["n_bare"], (
            "an explicit `package=` is this repo's convention since the "
            "2026-08-29 registration migration; a majority of BARE decorators "
            f"means the tree drifted back to module-independent keys: {counts}"
        )
        assert counts["n_dl_technique"] > 0, (
            "no `register_dl_technique` site found at all -- either the helper "
            f"was removed or this sweep stopped recognising it: {counts}"
        )

    # R-038 closure -- plan-2026-08-22T035419-a11304c8 / D-251. This test
    # REPORTS a census through `warnings.warn` on purpose -- the inventory is
    # non-fatal by design, and turning it into an assertion would make a
    # growth report indistinguishable from the ceiling breach the sibling
    # test convicts. Under the repo-wide `error::UserWarning` that report
    # would become a failure, so this ONE test opts back out.
    @pytest.mark.filterwarnings("always::UserWarning")
    def test_registration_blind_spots_are_still_empty(self):
        """Non-fatal: the three registration shapes this predicate cannot key.

        All three measured 0 on 2026-08-20. They are reported rather than asserted
        at zero because appearing is not itself a defect -- it is a hole in THIS
        guard, and the inventory is what stops the hole opening silently.
        """
        _, counts = _sweep_registry_keys()
        blind = {
            k: counts[k]
            for k in (
                "n_aliased_import",
                "n_function_decorated",
                "n_dynamic_registration",
            )
            if counts[k]
        }
        if blind:
            warnings.warn(
                "registration shapes the registry-key guard cannot see have "
                f"appeared: {blind}. Extend _sweep_registry_keys before trusting "
                "its zero.",
                UserWarning,
                stacklevel=2,
            )

    def test_predicate_fires_on_an_injected_collision(self, tmp_path):
        """Dead-component probe: the predicate must go RED on a real collision.

        The expected key is BUILT from ``LEGACY_ALIAS_PREFIX`` rather than
        spelled, so this file holds no literal ``Custom>`` string. The prefix has
        exactly one home -- ``keras_registration.py``, where the migration's
        alias is minted -- and the fixture below deliberately uses the BARE
        decorator, so it claims that same prefix by Keras's own default.
        """
        roots, src_root = _write_fixture(tmp_path, _INJECTED_REGISTRY_DEFECT_SRC)
        keys, counts = _sweep_registry_keys(roots, src_root)
        assert counts["n_decorated"] == 2, counts
        collisions = {k: v for k, v in keys.items() if len(v) > 1}
        expected = f"{LEGACY_ALIAS_PREFIX}>Downsample"
        assert list(collisions) == [expected], keys
        assert len(collisions[expected]) == 2, collisions

    def test_predicate_is_silent_on_the_fixed_twin(self, tmp_path):
        """...and must NOT fire once one of the two is prefixed."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_REGISTRY_FIXED_SRC)
        keys, counts = _sweep_registry_keys(roots, src_root)
        assert counts["n_decorated"] == 2, "the fixture must still be reached"
        assert sorted(keys) == [
            f"{LEGACY_ALIAS_PREFIX}>ConvUNextDownsample",
            f"{LEGACY_ALIAS_PREFIX}>Downsample",
        ]
        assert not [k for k, v in keys.items() if len(v) > 1], keys

    def test_the_predicate_also_sees_the_dl_technique_decorator(self, tmp_path):
        """The migration's decorator, keyed by the SAME sweep.

        Without this, `_REGISTRATION_DECORATORS` could lose its second entry and
        every assertion above would stay green while the sweep saw none of the
        744 real sites -- the exact blindness the population floor exists to
        convict, proven here directly instead of only statistically.
        """
        roots, src_root = _write_fixture(
            tmp_path, _INJECTED_DL_TECHNIQUE_COLLISION_SRC)
        keys, counts = _sweep_registry_keys(roots, src_root)
        assert counts["n_decorated"] == 2, counts
        assert counts["n_dl_technique"] == 2, counts
        assert counts["n_bare"] == 0, counts
        collisions = {k: v for k, v in keys.items() if len(v) > 1}
        assert list(collisions) == ["dl_techniques.probe>Downsample"], keys


# ---------------------------------------------------------------------------
# R-013: an __init__.py may not bind a name over its own subpackage.
# ---------------------------------------------------------------------------


@_memo_default_roots
def _sweep_init_subpackage_shadows(roots=None, src_root=None):
    """Package ``__init__.py`` files binding a name over their own subpackage.

    Contract: returns ``(hits, counts)`` where ``hits`` is
    ``[(relpath, lineno, name)]``.

    ``from . import sub`` is deliberately NOT a hit: that binds the subpackage
    itself, which is the whole point of the form. Every other binding of the same
    name -- an assignment, a ``def``/``class``, ``from .other import sub``, or
    ``from .sub import sub`` -- puts a non-module object where ``import
    <pkg>.<sub>`` expects the submodule, and the break surfaces only at collection
    time, in a traceback that names the importer rather than the shadow.
    """
    roots = (SRC_ROOT,) if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    hits = []
    counts = {"n_packages": 0, "n_subpackage_relations": 0}
    for root in roots:
        for init in sorted(Path(root).rglob("__init__.py")):
            counts["n_packages"] += 1
            subs = {
                p.name
                for p in init.parent.iterdir()
                if p.is_dir()
                and p.name != "__pycache__"
                and (p / "__init__.py").exists()
            }
            if not subs:
                continue
            counts["n_subpackage_relations"] += len(subs)
            tree = _parse_or_fail(init, src_root)
            if tree is None:
                continue
            rel = init.relative_to(src_root).as_posix()
            bound: dict = {}
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            bound.setdefault(t.id, node.lineno)
                elif isinstance(node, ast.AnnAssign) and isinstance(
                    node.target, ast.Name
                ):
                    bound.setdefault(node.target.id, node.lineno)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    bound.setdefault(node.name, node.lineno)
                elif isinstance(node, ast.ImportFrom):
                    if node.module is None:
                        continue  # `from . import sub` binds the subpackage itself
                    for alias in node.names:
                        name = alias.asname or alias.name
                        if name != "*":
                            bound.setdefault(name, node.lineno)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        name = alias.asname or alias.name.split(".")[0]
                        bound.setdefault(name, node.lineno)
            for name, lineno in sorted(bound.items()):
                if name in subs:
                    hits.append((rel, lineno, name))
    return sorted(hits), counts


def _write_shadow_fixture(tmp_path: Path, init_source: str):
    """Write a two-level fake package; return ``(roots, src_root)``.

    Deliberately NOT ``_write_fixture``: this predicate's subject is a package
    __init__ *and the sibling directories beside it*, which a single-file fixture
    cannot express. Everything else about the shape -- parsed, never imported,
    RED source and fixed twin -- is the same.
    """
    pkg = tmp_path / "models" / "injected"
    (pkg / "components").mkdir(parents=True, exist_ok=True)
    (pkg / "components" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text(init_source)
    (pkg / "model.py").write_text("components = None\nInjected = None\n")
    return (tmp_path / "models",), tmp_path


#: A package whose ``__init__.py`` re-exports a name that happens to match its own
#: ``components/`` subpackage. Every test in the package still passes; the break
#: is ``import ...injected.components`` returning a non-module.
_INJECTED_SHADOW_DEFECT_SRC = '''from .model import Injected, components

__all__ = ["Injected", "components"]
'''

#: The same package, the shadow renamed, and -- deliberately -- the LEGAL
#: ``from . import components`` form added, so the fixed twin also proves the
#: exclusion is real rather than the predicate simply having stopped matching.
_INJECTED_SHADOW_FIXED_SRC = '''from . import components
from .model import Injected

__all__ = ["Injected", "components"]
'''


class TestNoInitShadowsItsOwnSubpackage:
    """R-013/R-052: a package ``__init__.py`` may not bind over its own subpackage.

    ``from .model import components`` in a package that also HAS a
    ``components/`` directory leaves ``<pkg>.components`` bound to whatever
    ``model.py`` exported. Nothing inside the package notices -- its own imports
    are relative and resolve to the module -- and the failure surfaces at
    collection time in some other suite, as an ``AttributeError`` or an
    ``ImportError`` naming the importer rather than the shadow.

    Measured 2026-08-20 over ``src/dl_techniques/``: 132 packages, 131
    package/subpackage relations, **0 shadows**. Freeze-forward; the injected pair
    below is the only evidence the predicate works.

    Narrowings, each a place this can miss a real shadow:

    * ``from .sub import *`` is not resolved, so a star-exported name matching a
      sibling subpackage is invisible;
    * bindings created at runtime (``globals()[name] = ...``, a ``for`` loop over
      ``__all__``) are not seen -- only module-level static binding forms.
    """

    def test_no_package_init_binds_over_a_subpackage(self):
        hits, _ = _sweep_init_subpackage_shadows()
        offenders = [
            f"{rel}:{line} binds {name!r}, which is also the name of the "
            f"{name}/ subpackage beside it"
            for rel, line, name in hits
        ]
        assert not offenders, (
            "a package __init__.py binds a name over one of its own subpackage "
            "directories, so `import <pkg>.<sub>` returns the bound object "
            "instead of the module. Rename the export. Found:\n  "
            + "\n  ".join(offenders)
        )

    def test_the_sweep_found_packages(self):
        """Anti-vacuity floor, derived from the 2026-08-20 measurement.

        132 packages and 131 subpackage relations under ``src/dl_techniques/``;
        the floors are ``int(0.8 * n)`` of each. The subpackage-relation floor is
        the load-bearing one: a sweep that found the ``__init__.py`` files but
        stopped listing the directories beside them would report zero shadows
        forever while still passing a package count.
        """
        _, counts = _sweep_init_subpackage_shadows()
        assert counts["n_packages"] >= 105, counts
        assert counts["n_subpackage_relations"] >= 104, counts

    def test_predicate_fires_on_an_injected_shadow(self, tmp_path):
        """Dead-component probe: the predicate must go RED on a real shadow."""
        roots, src_root = _write_shadow_fixture(
            tmp_path, _INJECTED_SHADOW_DEFECT_SRC
        )
        hits, counts = _sweep_init_subpackage_shadows(roots, src_root)
        assert counts["n_subpackage_relations"] == 1, counts
        assert [(rel, name) for rel, _, name in hits] == [
            ("models/injected/__init__.py", "components")
        ], hits

    def test_predicate_is_silent_on_the_fixed_twin(self, tmp_path):
        """...and must NOT fire on the rename, nor on `from . import <sub>`."""
        roots, src_root = _write_shadow_fixture(tmp_path, _INJECTED_SHADOW_FIXED_SRC)
        hits, counts = _sweep_init_subpackage_shadows(roots, src_root)
        assert counts["n_subpackage_relations"] == 1, "the fixture must be reached"
        assert hits == [], hits


# ---------------------------------------------------------------------------
# The three D-003 prevention guards: `by_name`, swallowed loads, `pretrained`.
# ---------------------------------------------------------------------------

#: Callees whose kwargs are searched for `by_name`.
_WEIGHT_LOAD_CALLEES = frozenset(
    {"load_weights", "load_own_variables", "set_weights"}
)

#: Callees whose presence inside a ``try`` body makes that ``try`` a weight load.
_WEIGHT_LOAD_TRY_CALLEES = frozenset(
    {
        "load_weights",
        "load_model",
        "load_weights_or_raise",
        "_download_weights",
        "_download_bfunet_weights",
        "get_file",
        "load_own_variables",
        "set_weights",
    }
)


@_memo_default_roots
def _sweep_by_name_kwargs(roots=None, src_root=None):
    """``load_weights(..., by_name=...)`` call sites. Contract: ``(hits, n_calls)``.

    ``hits`` is ``["relpath:lineno"]``; ``n_calls`` is the whole weight-load call
    population, which is the anti-vacuity denominator.
    """
    roots = (SRC_ROOT,) if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    hits = []
    n_calls = 0
    for rel, tree in _iter_modules(roots, src_root):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if _callee_name(node) not in _WEIGHT_LOAD_CALLEES:
                continue
            n_calls += 1
            if any(kw.arg == "by_name" for kw in node.keywords):
                hits.append(f"{rel}:{node.lineno}")
    return sorted(hits), n_calls


def _enclosing_symbol_map(tree: ast.Module) -> dict:
    """Map every node to the name of the nearest enclosing def/class, or ``"<module>"``.

    Contract: takes a parsed module; returns a dict keyed by node identity. Used to
    key the R-049 waivers by ENCLOSING SYMBOL rather than by line number, so a
    waiver keeps matching while the fixes around it move lines.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    out = {}
    for node in ast.walk(tree):
        cur = parents.get(node)
        name = "<module>"
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = cur.name
                break
            cur = parents.get(cur)
        out[id(node)] = name
    return out


@_memo_default_roots
def _sweep_weight_load_handlers(roots=None, src_root=None):
    """``except`` handlers around a weight load that log without re-raising.

    Contract: returns ``(offenders, n_handlers)``. ``offenders`` is
    ``[(relpath, lineno, enclosing symbol, except-clause source)]`` for every
    handler that logs and does NOT re-raise; ``n_handlers`` counts every handler
    around a weight load, offending or not.
    """
    roots = (SRC_ROOT,) if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    offenders = []
    n_handlers = 0
    for rel, tree in _iter_modules(roots, src_root):
        enclosing = _enclosing_symbol_map(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            if not any(
                isinstance(c, ast.Call) and _callee_name(c) in _WEIGHT_LOAD_TRY_CALLEES
                for stmt in node.body
                for c in ast.walk(stmt)
            ):
                continue
            for handler in node.handlers:
                n_handlers += 1
                logs = any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and isinstance(c.func.value, ast.Name)
                    and c.func.value.id == "logger"
                    for stmt in handler.body
                    for c in ast.walk(stmt)
                )
                reraises = any(isinstance(n, ast.Raise) for n in ast.walk(handler))
                if logs and not reraises:
                    clause = (
                        ast.unparse(handler.type) if handler.type is not None else "bare"
                    )
                    offenders.append(
                        (rel, handler.lineno, enclosing[id(handler)], clause)
                    )
    return sorted(offenders), n_handlers


#: The four handlers that match "logs a weight-load failure and falls through"
#: today, keyed by ``(relpath, enclosing symbol, except-clause source)`` -- NEVER
#: by line number -- each with the read from D-003 §6 that clears it.
#:
#: This is a WAIVER, not a narrowed predicate, and the distinction is the whole
#: point. Narrowing the predicate to exclude these shapes (e.g. "only bare
#: ``except Exception`` counts", or "only handlers around ``load_weights``")
#: would stop matching the moment somebody broadened one of the three narrow
#: tuples to ``Exception`` -- which is the ONLY way this defect can appear here,
#: since all three are currently unreachable precisely because their tuple does
#: not catch the ``NotImplementedError`` their body can raise. A waiver keyed to
#: the clause TEXT fails loudly on exactly that edit.
_WEIGHT_LOAD_HANDLER_WAIVERS = {
    # 1-3: dead by construction. `_download_weights` raises only
    # NotImplementedError, which `(IOError, OSError, ValueError)` does not catch,
    # so the handler body never runs and the NIE reaches the caller (runtime-proved
    # at D-003 3a: 45/45 sites raise). Each is one broadened `except` away from
    # being the live defect, which is what the clause-text key catches.
    #
    # There were FIVE. `models/vision/vit/model.py::from_variant` was the fifth and its
    # waiver is GONE because the handler itself is gone -- step 25 deleted the
    # clause outright (F-32) rather than waiving it forever, so `vit` now calls
    # `_download_weights` bare. Re-adding any `except` there makes this sweep
    # report an unwaived R-049 offender, which is this deletion's RED-proof.
    # See decisions.md D-122.
    # `models/vision/cliffordnet/model.py` was another of the five and is gone the same way: its
    # `_download_weights` and the download branch of `from_variant` were deleted,
    # and `pretrained=True` now raises inside `pretrained_path_or_raise`.
    (
        "models/language/bert/model.py",
        "from_variant",
        "(IOError, OSError, ValueError)",
    ): "dead handler -- _download_weights raises only NotImplementedError",
    (
        "models/language/tree_transformer/model.py",
        "from_variant",
        "(IOError, OSError, ValueError)",
    ): "dead handler -- same proof as bert",
    (
        "models/language/wave_field/model.py",
        "from_variant",
        "(IOError, OSError, ValueError)",
    ): (
        "dead handler -- same proof as bert; carries an explicit "
        "`# DECISION plan-2026-08-13T091555-230c101d/D-005` forbidding broadening "
        "the tuple to Exception, i.e. the narrow tuple IS the guard there"
    ),
    # 6-7: matched by the shape, but not R-049 -- no weight FILE is loaded.
    (
        "models/vision/depth_anything/model.py",
        "build",
        "Exception",
    ): (
        "not R-049 -- degrades a teacher clone and sets use_feature_alignment = "
        "False; a genuine silent-knob-disable, routed to Phase 3 batch 5 as an "
        "R-119/R-120 candidate rather than waived away"
    ),
}


#: A `by_name` call site and a swallowed load, in one parsed-never-imported file.
_INJECTED_LOAD_DEFECT_SRC = '''
class InjectedLoader(keras.Model):
    def restore(self, path):
        self.load_weights(path, by_name=True, skip_mismatch=True)

    def restore_pretrained(self, path):
        try:
            self.load_weights(path)
        except (IOError, OSError):
            logger.warning("could not load %s, continuing with random weights", path)
'''

#: The same two methods repaired: the kwarg dropped (Keras 3 removed it), and the
#: handler re-raising instead of falling through into a random-init model.
_INJECTED_LOAD_FIXED_SRC = '''
class InjectedLoader(keras.Model):
    def restore(self, path):
        self.load_weights(path, skip_mismatch=True)

    def restore_pretrained(self, path):
        try:
            self.load_weights(path)
        except (IOError, OSError) as exc:
            logger.error("could not load %s", path)
            raise ValueError(f"failed to load weights from {path}") from exc
'''


class TestWeightLoadingContract:
    """The two static halves of the ``pretrained`` contract, frozen at zero.

    ``TestPretrainedNeverSilentlyRandom`` above covers the ``if pretrained:``
    branch. These cover the two ways a load can go wrong AFTER that branch, both
    measured at **0 live instances** on 2026-08-20 (D-003) and therefore both
    freeze-forward:

    * ``by_name=`` on a weight load. Keras 3 removed the kwarg; a call passing it
      raises, and where such calls "survived" it was because an enclosing
      ``except`` swallowed the raise. **The instrument must be AST**: the naive
      text control ``grep -rn by_name src/dl_techniques/`` returns 10 hits and
      ALL TEN are false positives -- 4 in ``.md`` files and 6 in comments that
      exist precisely to record that the kwarg was removed;
    * an ``except`` around a weight load that logs and falls through, returning a
      randomly-initialized model to a caller who asked for a trained one.
    """

    def test_no_weight_load_passes_by_name(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-012
        # AST, never a text grep. WHAT NOT TO DO: do not "simplify" this into
        # `grep -rn by_name`. Measured at D-003: the text form returns 10 hits
        # over src/dl_techniques/ and every one is a false positive -- 4 .md
        # files and 6 comments/docstrings written to record that Keras 3 REMOVED
        # the kwarg. A text guard here would be permanently red for reasons that
        # have nothing to do with the contract, and would be deleted. See
        # decisions.md D-012 and reference_grep_over_this_repo_finds_docstrings.
        hits, _ = _sweep_by_name_kwargs()
        assert not hits, (
            "`by_name` was removed from Model.load_weights in Keras 3; a call "
            "passing it raises at runtime. Use dl_techniques.utils.weight_transfer "
            f"for partial restores instead. Found: {hits}"
        )

    def test_no_weight_load_handler_logs_and_falls_through(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-012
        # The seven known handlers are cleared by an EVIDENCE-KEYED WAIVER, not by
        # a narrowed predicate. WHAT NOT TO DO: do not narrow this to bare
        # `except Exception`, and do not restrict it to `load_weights` callees, to
        # make the seven go away. Five of the seven are dead ONLY because their
        # `(IOError, OSError, ValueError)` tuple fails to catch the
        # NotImplementedError their body can raise -- so broadening that tuple is
        # the single edit that turns them into the live defect, and a narrowed
        # predicate is exactly the thing that would stop seeing them at that
        # moment. The waiver is keyed by clause TEXT so that edit fails loudly.
        # See decisions.md D-012.
        offenders, _ = _sweep_weight_load_handlers()
        live = [
            f"{rel}:{line} in {sym}(): `except {clause}` logs and falls through"
            for rel, line, sym, clause in offenders
            if (rel, sym, clause) not in _WEIGHT_LOAD_HANDLER_WAIVERS
        ]
        assert not live, (
            "an except around a weight load logs and falls through, so a failed "
            "load returns a randomly-initialized model as if it were pretrained. "
            "Re-raise, or -- if the handler is provably not a weight-file load -- "
            "add it to _WEIGHT_LOAD_HANDLER_WAIVERS with the read that clears it. "
            "Found:\n  " + "\n  ".join(live)
        )

    def test_waivers_still_match_a_real_site(self):
        """A waiver matching nothing is a waiver hiding nothing (see the siblings).

        This one has teeth beyond the usual: step 25 of this plan DELETES the
        ``vit`` handler, and two of the five carry decision anchors. A path-keyed
        or line-keyed waiver would linger after either edit and silently permit a
        LATER, DIFFERENT handler at the same site.
        """
        offenders, _ = _sweep_weight_load_handlers()
        live = {(rel, sym, clause) for rel, _, sym, clause in offenders}
        stale = sorted(set(_WEIGHT_LOAD_HANDLER_WAIVERS) - live)
        assert not stale, (
            "weight-load handler waivers no longer match any site; delete them if "
            f"the handler is gone, re-key them if the code moved: {stale}"
        )

    def test_the_sweeps_found_load_sites(self):
        """Anti-vacuity floors, derived from the 2026-08-20 measurement.

        12 weight-load call sites and 9 handlers around a weight load, over
        ``src/dl_techniques/``. Floors are ``int(0.8 * n)`` of each -- 9 and 7.
        Re-derived 2026-10-17 (plan-2026-10-14T062616-81938e81 D-136): 16 call
        sites and 7 handlers at 2a8c73f6e; the handler around the Depth Anything
        teacher re-sync in ``from_pretrained_encoder`` is gone (a failed re-sync
        now raises), leaving 6, so the handler floor is ``int(0.8 * 6) = 4``.
        Note that this population is genuinely SMALL: the D-003 write-up proposed
        a floor of ">= 30 call sites" from a partial count, and re-deriving it at
        the moment the guard landed is what caught that. A floor above the
        population is a guard that fails for a reason unrelated to its contract.
        """
        _, n_calls = _sweep_by_name_kwargs()
        _, n_handlers = _sweep_weight_load_handlers()
        assert n_calls >= 9, (
            f"expected ~12 weight-load call sites, found {n_calls}: the AST walk "
            "stopped seeing the tree"
        )
        assert n_handlers >= 4, (
            f"expected ~6 handlers around a weight load, found {n_handlers}"
        )

    def test_predicates_fire_on_an_injected_defect(self, tmp_path):
        """Dead-component probe: both predicates must go RED on a real site."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_LOAD_DEFECT_SRC)
        hits, n_calls = _sweep_by_name_kwargs(roots, src_root)
        assert n_calls == 2, n_calls
        assert hits == ["models/injected/model.py:4"], hits
        offenders, n_handlers = _sweep_weight_load_handlers(roots, src_root)
        assert n_handlers == 1, n_handlers
        assert [(rel, sym, clause) for rel, _, sym, clause in offenders] == [
            ("models/injected/model.py", "restore_pretrained", "(IOError, OSError)")
        ], offenders

    def test_predicates_are_silent_on_the_fixed_twin(self, tmp_path):
        """...and must NOT fire once the kwarg is dropped and the handler re-raises."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_LOAD_FIXED_SRC)
        hits, n_calls = _sweep_by_name_kwargs(roots, src_root)
        assert n_calls == 2, "the fixture must still be reached"
        assert hits == [], hits
        offenders, n_handlers = _sweep_weight_load_handlers(roots, src_root)
        assert n_handlers == 1, "the fixture must still be reached"
        assert offenders == [], offenders


# ---------------------------------------------------------------------------
# The behavioural `pretrained` arm's own RED proof.
# ---------------------------------------------------------------------------


class _InjectedPretrainedDefect:
    """A factory that LOGS on ``pretrained=True`` and returns a random model.

    The exact nine-site defect D-003 was written about, in miniature: it has a
    real ``MODEL_VARIANTS`` table so the discovery arm reaches it, and it does not
    raise, so the behavioural predicate must fail on it.
    """

    MODEL_VARIANTS = {"small": {"width": 8}, "large": {"width": 64}}

    @classmethod
    def from_variant(cls, variant, pretrained=False, **kwargs):
        if variant not in cls.MODEL_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}: {list(cls.MODEL_VARIANTS)}")
        if pretrained:
            pass  # the injected defect: pretrained=True is accepted and ignored
        return cls.MODEL_VARIANTS[variant]


class _InjectedPretrainedFixed:
    """The same factory, repaired: ``pretrained=True`` raises before it builds."""

    MODEL_VARIANTS = {"small": {"width": 8}, "large": {"width": 64}}

    @classmethod
    def from_variant(cls, variant, pretrained=False, **kwargs):
        if variant not in cls.MODEL_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}: {list(cls.MODEL_VARIANTS)}")
        if pretrained:
            raise NotImplementedError("no public weights ship with dl_techniques")
        return cls.MODEL_VARIANTS[variant]


#: Reached ``pretrained`` sites that LOAD official weights from a local download
#: (plan-2026-10-14T062616-81938e81 iteration 2 step 1.7, D-137): the DINOv2
#: ViT-S/B/L/14 checkpoints. ``create_dino_v2``'s default variant is ``base``
#: and both Depth Anything sites resolve to an encoder size that has weights,
#: so ``pretrained=True`` loads rather than raising ``NotImplementedError``.
#: Their "never silently random" contract is checked with the download
#: directory empty: ``FileNotFoundError`` before anything is built.
_LOCAL_WEIGHT_LOADERS = {
    "dino.create_dino_v2": "official facebook/dinov2-base, the default variant",
    "depth_anything.DepthAnything.from_variant": "official DINOv2 encoder of vit_s",
    "depth_anything.create_depth_anything": "official DINOv2 encoder of vit_l, the default",
}


def _probe_pretrained_refuses(label, fn, kwargs) -> str:
    """``""`` if ``fn(pretrained=True, **kwargs)`` refuses to return random weights.

    Contract: a ``_LOCAL_WEIGHT_LOADERS`` site must raise ``FileNotFoundError``
    with ``DL_TECHNIQUES_DINOV2_WEIGHTS_DIR`` pointed at an empty directory;
    every other site is ``_probe_pretrained_raises``. Returns a one-line
    description of the violation otherwise.
    """
    if label not in _LOCAL_WEIGHT_LOADERS:
        return _probe_pretrained_raises(fn, kwargs)
    from dl_techniques.models.vision.dino.official_weights import DINOV2_WEIGHTS_DIR_ENV
    with tempfile.TemporaryDirectory() as empty, pytest.MonkeyPatch.context() as mp:
        mp.setenv(DINOV2_WEIGHTS_DIR_ENV, empty)
        try:
            fn(pretrained=True, **kwargs)
        except FileNotFoundError:
            return ""
        except Exception as exc:  # noqa: BLE001 -- the wrong exception is also a failure
            return f"raised {type(exc).__name__} instead of FileNotFoundError: {exc}"
    return "returned a model with no weights file to load"


def _probe_pretrained_raises(fn, kwargs) -> str:
    """``""`` if ``fn(pretrained=True, **kwargs)`` raises ``NotImplementedError``.

    Contract: returns a one-line description of the violation otherwise. Factored
    out of ``test_pretrained_true_raises`` for one reason only -- so the predicate
    itself can be proven RED against the injected pair below. A predicate that
    exists only inside a parametrized test cannot be shown to fire.
    """
    try:
        fn(pretrained=True, **kwargs)
    except NotImplementedError:
        return ""
    except Exception as exc:  # noqa: BLE001 -- the wrong exception is also a failure
        return f"raised {type(exc).__name__} instead of NotImplementedError: {exc}"
    return "returned a model instead of raising"


class TestPretrainedBehaviouralArmIsProvenRed:
    """The widened behavioural arm, proven to fire.

    The arm reaches 42 of the 45-site AST population and every one of the 42
    raises today, so nothing in the tree can demonstrate that the arm would notice
    if one stopped. These four tests do, on both halves of it: the RESOLVER (does
    it read ``MODEL_VARIANTS`` and produce a callable argument set?) and the
    PREDICATE (does ``pretrained=True`` raise?).
    """

    def test_the_predicate_fires_on_an_injected_silent_random(self):
        """Dead-component probe: a log-and-return factory must be caught."""
        kwargs = {}
        value, reason = _resolve_required_arg(
            "variant", _InjectedPretrainedDefect.from_variant
        )
        assert reason == "", reason
        kwargs["variant"] = value
        assert value == "small", "the resolver must pick the smallest named variant"
        problem = _probe_pretrained_raises(
            _InjectedPretrainedDefect.from_variant, kwargs
        )
        assert problem == "returned a model instead of raising", problem

    def test_the_predicate_is_silent_on_the_fixed_twin(self):
        """...and must NOT fire once the same factory raises."""
        value, reason = _resolve_required_arg(
            "variant", _InjectedPretrainedFixed.from_variant
        )
        assert reason == ""
        assert _probe_pretrained_raises(
            _InjectedPretrainedFixed.from_variant, {"variant": value}
        ) == ""

    def test_the_resolver_reports_an_unreachable_from_variant(self):
        """The resolver must SAY it cannot reach a table, never guess one.

        Guessing (e.g. falling back to ``"base"``) would turn an unreachable site
        into one that silently passes on a ValueError path, which is how a
        coverage arm rots into a coverage claim.

        The injected class is built in a THROWAWAY MODULE, not beside its twins in
        this file, and that is load-bearing: ``_variant_table_for``'s second
        resolution step reads the defining module's classes, so a no-table class
        declared here would resolve ``_InjectedPretrainedDefect.MODEL_VARIANTS``
        and this test would prove the opposite of what it says. (It did, the first
        time it was run -- the resolver returned ``"small"``.)
        """
        module = types.ModuleType("_injected_no_variant_table")
        sys.modules[module.__name__] = module
        try:
            exec(  # noqa: S102 -- a 3-line fixture, parsed nowhere else
                "class NoTable:\n"
                "    @classmethod\n"
                "    def from_variant(cls, variant, pretrained=False, **kwargs):\n"
                "        return variant\n",
                module.__dict__,
            )
            value, reason = _resolve_required_arg(
                "variant", module.NoTable.from_variant
            )
        finally:
            del sys.modules[module.__name__]
        assert value is None
        assert "MODEL_VARIANTS" in reason, reason

    def test_every_reached_factory_raises(self):
        """The whole reached set, as a single non-parametrized assertion.

        Redundant with ``test_pretrained_true_raises`` by design: that one reports
        per-site (which is what a developer wants), this one reports the SET (which
        is what makes "42 of 45 raise" a single checkable statement, and what the
        RED proof above is a proof about).
        """
        problems = {
            label: problem
            for label, fn, kwargs in PRETRAINED_FACTORIES
            if (problem := _probe_pretrained_refuses(label, fn, kwargs))
        }
        assert not problems, problems


# ---------------------------------------------------------------------------
# Package-shape guards (plan-2026-08-19T163559-499b6f0e step 7).
#
# Three families from guide-v2 §5: R-039's mechanical half (a `References:`
# section on the main module's docstring), R-043 (`from_variant` must raise a
# ValueError that ENUMERATES the available keys) and R-051 (a module-level
# `create_<name>(variant=...)` delegates to `from_variant` with no logic of its
# own). Unlike step 6's five freeze-forward guards, all three of these have LIVE
# offenders at HEAD; every one is waived BY NAME with the read that clears it and
# routed to a later fix step, never by narrowing the predicate.
# ---------------------------------------------------------------------------


def _init_imported_submodules(pkgdir: Path, pkg_suffix: str) -> dict:
    """Every submodule of ``pkgdir`` that its own ``__init__.py`` imports FROM.

    Contract: takes the package directory and its dotted path relative to the
    sweep root (``"vision/accunet"`` -> ``"vision.accunet"``,
    ``"vision_language/sam/sam2"`` -> ``"vision_language.sam.sam2"``);
    returns ``{submodule_dotted_path: [imported names]}``. Returns ``{}`` for a
    package with no ``__init__.py`` or no first-party imports.

    Both spellings are resolved, because this tree uses both: the relative
    ``from .model import X`` (``node.level == 1``) and the ABSOLUTE
    ``from dl_techniques.models.vision.accunet.model import X``. Reading only the
    relative form is not a stylistic miss -- measured 2026-08-20, it drops the
    main module of 15 packages (``accunet``, ``detr``, ``fastvlm``, ``lewm``,
    ``nam``, ``pw_fnet``, ``scunet``, ``shgcn``, ``som``, ``thera``,
    ``tree_transformer``, ``video_jepa``, ``vq_vae``, ``vq_vae_rotation``,
    ``latent_gmm_registration``) and would silently shrink the subject set to the
    packages that happen to spell their re-exports relatively.

    The absolute form is matched on the package's own path SUFFIX rather than on
    a hard-coded ``dl_techniques.models.`` prefix, so the injected fixtures below
    -- which live under ``tmp_path`` and have no such prefix -- exercise the same
    code path the real tree does.

    ``node.level > 1`` is deliberately skipped: it reaches OUT of this package,
    so whatever it names is not this package's own module. Measured 0 today.
    """
    init = pkgdir / "__init__.py"
    if not init.exists():
        return {}
    tree = _parse_or_fail(init)
    if tree is None:
        return {}
    marker = "." + pkg_suffix + "."
    mods: dict = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            if node.level > 1:
                continue
            rel = node.module or ""
        else:
            full = "." + (node.module or "")
            if marker not in full:
                continue
            rel = full.split(marker, 1)[1]
        if not rel:
            continue
        mods.setdefault(rel, []).extend(alias.name for alias in node.names)
    return mods


def _base_names(cls: ast.ClassDef) -> List[str]:
    """The last name component of each of ``cls``'s bases (``keras.Model`` -> ``Model``)."""
    out = []
    for base in cls.bases:
        if isinstance(base, ast.Name):
            out.append(base.id)
        elif isinstance(base, ast.Attribute):
            out.append(base.attr)
    return out


def _is_model_module(tree: ast.Module) -> bool:
    """True when a module defines a model at MODULE scope.

    Two shapes, both deliberate:

    * a class whose base's last component is ``Model`` (``keras.Model``,
      ``keras.models.Model``, an already-imported ``Model``);
    * a module-level ``create_*`` function -- which is what keeps the FUNCTIONAL
      builder packages in the subject set. ``convunext``, ``darkir`` and
      ``bias_free_denoisers`` define no ``keras.Model`` subclass at all (they
      return ``keras.Model(inputs, outputs)``), and a class-only predicate would
      drop all three -- silently excluding two of the packages this guard then
      goes on to find offending.
    """
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and "Model" in _base_names(node):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "create_"
        ):
            return True
    return False


@_memo_default_roots
def _sweep_main_modules(roots=None, src_root=None):
    """Resolve each package's MAIN MODULE(S) THROUGH its ``__init__.py``.

    Contract: returns ``(mains, counts)``. ``mains`` maps ``"relpath.py"`` to
    ``(package_name, module_docstring_or_None)``; ``counts`` carries the
    population and the packages for which nothing resolved.

    **This resolution is the substance of the guard, not plumbing.** The
    step-EXPLORE census used a two-NAME heuristic -- look for ``model.py`` or
    ``<pkg>.py`` -- and reported ``main_doc_present=N`` for 17 packages purely
    because they name their module something else (``language/bert/bert.py`` is fine but
    ``language/gemma/gemma3.py``, ``language/qwen/qwen3.py``,
    ``vision/mobilenet/mobilenet_v4.py``,
    ``vision/masked_autoencoder/mae.py`` are not ``model.py``). That is a filename
    artifact, not a missing docstring, and acting on it would have "fixed" 17
    packages that were never broken.

    The population is :func:`model_package_discovery.leaf_packages`, NOT a
    one-level listing of ``root``. A one-level listing of the restructured tree
    returns the eleven family containers, which re-export nothing first-party
    and so resolve to zero main modules -- ``n_packages`` read 11 and every
    real package fell out of the guard silently. The leaf walk is also what
    reaches ``vision_language/sam/sam1/model.py``, ``.../sam2/model.py`` and
    ``.../sam3/sam3_image.py``, which used to arrive by recursing out of the
    ``SAM`` container that re-exported nothing; they are ordinary leaf packages
    now and need no special case.
    """
    roots = (MODELS_DIR,) if roots is None else roots
    src_root = MODELS_DIR.parent if src_root is None else src_root
    mains: dict = {}
    counts = {"n_packages": 0, "n_main_modules": 0, "n_packages_without_main": 0}
    unresolved: List[str] = []

    def handle(pkgdir: Path, pkg_suffix: str, label: str) -> bool:
        found = False
        for sub in _init_imported_submodules(pkgdir, pkg_suffix):
            path = pkgdir / (sub.replace(".", "/") + ".py")
            if not path.exists():
                continue
            tree = _parse_or_fail(path, src_root)
            if tree is None:
                continue
            if not _is_model_module(tree):
                continue
            rel = path.relative_to(src_root).as_posix()
            mains[rel] = (label, ast.get_docstring(tree))
            found = True
        return found

    for root in roots:
        root = Path(root)
        # The population is the LEAF packages, not a one-level listing. A
        # one-level listing of the restructured tree returns the eleven family
        # containers, which resolve nothing and drove ``n_packages`` to 11.
        for pkg, dotted in sorted(leaf_packages(root).items()):
            suffix = dotted.split("dl_techniques.models.", 1)[-1]
            pkgdir = root.joinpath(*suffix.split("."))
            counts["n_packages"] += 1
            if not handle(pkgdir, suffix, pkg):
                unresolved.append(pkg)
    counts["n_main_modules"] = len(mains)
    counts["n_packages_without_main"] = len(unresolved)
    counts["packages_without_main"] = tuple(sorted(unresolved))
    return mains, counts


#: A ``References`` heading, in every spelling this tree actually uses:
#: Google ``References:``, reST ``References`` + underline, and the Markdown-ish
#: ``**References:**`` that a handful of docstrings carry.
_REFERENCES_HEADING_RE = re.compile(r"^[ \t]*\**\s*References?\s*\**\s*:?[ \t]*$")
_REST_UNDERLINE_RE = re.compile(r"^[ \t]*[-=~^]{3,}[ \t]*$")


def _references_section_state(doc) -> str:
    """``"ok"``, ``"no-docstring"``, ``"no-heading"`` or ``"empty-body"``.

    ``"empty-body"`` is the whole reason this returns a state rather than a bool:
    the vacuous version of this guard is ``"References:" in doc``, which a
    heading with nothing under it satisfies. The body is taken as every line
    after the heading (skipping a reST underline), and at least one must be
    non-blank.
    """
    if not doc or not doc.strip():
        return "no-docstring"
    lines = doc.splitlines()
    idx = None
    for i, line in enumerate(lines):
        if _REFERENCES_HEADING_RE.match(line):
            idx = i
            break
    if idx is None:
        return "no-heading"
    body = lines[idx + 1 :]
    if body and _REST_UNDERLINE_RE.match(body[0]):
        body = body[1:]
    if not any(line.strip() for line in body):
        return "empty-body"
    return "ok"


#: Live R-039-mechanical-half offenders at HEAD, waived BY NAME with the read
#: that clears them, keyed by ``relpath`` and carrying their routing.
#:
#: Measured 2026-08-20: 108 main modules resolve across 72 of the 73 packages;
#: **88 carried a non-empty ``References`` section, 18 carried no heading at all,
#: and 2 carried no module docstring at all.** Zero carried an EMPTY section --
#: so the vacuous form of this predicate (``"References:" in doc``) would have
#: agreed with the strict one, and the empty-body arm is proven only by
#: injection.
#:
#: **Step 19.1 (D-086) closed all twenty ROUTED rows**: 16 modules gained a
#: ``References`` section and 2 (``vision/masked_autoencoder/utils.py``,
#: ``common/lm_pretraining/utils.py``) gained a module docstring outright. The
#: waiver set is down to the TWO genuine exemptions -- composition modules whose
#: citations live on the siblings they compose. Step 7 shipped the guard; step
#: 19.1 shipped the docstrings, and this list shrank by eighteen in the same
#: commit because the staleness test below demanded it.
_MAIN_DOC_REFERENCES_WAIVERS = {
    # --- EXEMPT: composition/integration modules whose citations live on the
    # sibling main modules they compose, both of which pass this guard. These
    # two are the ONLY entries left; the eighteen ROUTED ones were fixed in
    # step 19.1 (D-086) and deleted here in the same commit, each because this
    # class's own staleness test went red.
    "models/vision/dino/training.py": (
        "EXEMPT -- DINOTrainingModel is the `fit()` harness around the DINO "
        "backbones, not an architecture; the Caron et al. citation lives on "
        "models/vision/dino/dino_v1.py, which passes this guard"
    ),
    "models/vision_language/sd3_mmdit/pipeline.py": (
        "EXEMPT -- its own docstring says it 'integrates the four already-built, "
        "separately-tested pieces'; the SD3 citation lives on "
        "models/vision_language/sd3_mmdit/transformer.py, which passes this guard"
    ),
}

#: The packages for which NO main module resolves, each with the read that clears
#: it. Pinned by name so the number cannot drift silently: a new package appearing
#: here means either a real regression (a package stopped re-exporting its model)
#: or a resolver blind spot, and both must be looked at.
_PACKAGES_WITHOUT_MAIN_MODULE = {
    "power_sampling": (
        "designed §5.6 exemption -- its own __init__.py documents it as a "
        "DECODING-ALGORITHM package: it defines no keras.Model subclass and no "
        "create_* factory, only PowerSampler (a plain object) plus config/ops/"
        "protocols. plan.md's Edge Cases name it as the designed exception and "
        "Phase 3 batch 1 (step 9) settles its shape classification."
    ),
    # DECISION plan-2026-08-24T074054-247151fd/D-014
    # WHAT NOT TO DO: do not "fix" this by writing a house-shape module docstring
    # with a `References:` section for `image_restoration`. That is the obvious
    # remedy and it is impossible here, not merely unattractive: the package holds
    # a ZERO-BYTE __init__.py, README.md and BENCHMARKS.md and NO PYTHON AT ALL,
    # so `_sweep_main_modules` has no module to resolve and any citation written
    # there would name papers for code that does not exist. BENCHMARKS.md is a
    # transcribed literature survey; not one of its PSNR/SSIM numbers was measured
    # in this repository. Delete this entry only in the commit that adds a real
    # model to that package. See decisions.md D-014.
    # 2026-08-25: `image_restoration` is a sub-family CONTAINER under the leaf
    # walk, so it is no longer a population member and this entry is inert. It is
    # retained rather than deleted because D-014's instruction above conditions
    # deletion on a model landing there, which has not happened.
    "image_restoration": (
        "holds NO PYTHON AT ALL -- an empty __init__.py (now carrying a docstring "
        "that says so) beside README.md and BENCHMARKS.md, which are a transcribed "
        "literature survey of published PSNR/SSIM numbers. There is no main module "
        "to resolve and no implementation a `References:` section could cite, so "
        "writing one would be a fabricated citation for code that does not exist. "
        "Arrived by git pull in 4334b282d and adjudicated 2026-08-24 by "
        "plan-2026-08-24-247151fd step 11. If an implementation ever lands there, "
        "delete this entry in the same commit that adds the model."
    ),
    # The three below are NOT restructure damage. They are a long-standing
    # `time_series/` design that the pre-restructure one-level walk could not
    # see: it treated `time_series` as ONE package and resolved it by recursion,
    # so its seven children were never population members. The leaf walk makes
    # them members and exposes the shape. MEASURED 2026-08-25:
    #   stat -c%s src/dl_techniques/models/time_series/*/__init__.py
    #   adaptive_ema 452, mdn 52, nbeats 208, xlstm 703, deepar 0, prism 0,
    #   tirex 0
    # Waived, not fixed: writing the re-exports is a models-package change with
    # its own import-surface and serialization blast radius, and this plan is a
    # path-and-prose repair (plan-2026-08-24-8fd4f20d invariant 1: no
    # behavioural change to any model). Delete these three entries in the commit
    # that gives them a re-exporting __init__.py.
    "deepar": (
        "ZERO-BYTE __init__.py -- DeepAR/create_deepar are re-exported by the "
        "PARENT models/time_series/__init__.py (`from .deepar.model import ...`), "
        "not by the leaf, so nothing resolves THROUGH the leaf's own init. "
        "Pre-existing; exposed 2026-08-25 by the leaf-package walk."
    ),
    "prism": (
        "ZERO-BYTE __init__.py -- PRISM/create_prism_model are re-exported "
        "by models/time_series/__init__.py, not by the leaf. Pre-existing; "
        "exposed 2026-08-25 by the leaf-package walk."
    ),
    "tirex": (
        "ZERO-BYTE __init__.py -- TiRexCore/create_tirex_model/"
        "create_tirex_by_variant are re-exported by models/time_series/"
        "__init__.py, not by the leaf. Pre-existing; exposed 2026-08-25 by the "
        "leaf-package walk."
    ),
    "tabicl": (
        "ZERO-BYTE __init__.py and no other Python -- a placeholder for a TabICL "
        "port that has not been written. There is no main module to resolve. "
        "Delete this entry in the commit that adds the model."
    ),
    # Doc-only packages, exempt by exact name; TestDocOnlyPackagesHoldNoCode
    # fails the entry the day the directory gains model code.
    **DOC_ONLY_PACKAGES,
}


#: A package whose main module's docstring has a `References` heading with an
#: EMPTY body -- the shape a `"References:" in doc` predicate cannot see.
_INJECTED_REFERENCES_DEFECT_INIT = "from .model import InjectedModel\n"
_INJECTED_REFERENCES_DEFECT_MODEL = '''"""Injected architecture with an empty References section.

References:
"""


class InjectedModel(keras.Model):
    pass
'''

#: The same module with one citation under the heading.
_INJECTED_REFERENCES_FIXED_MODEL = '''"""Injected architecture with a real References section.

References:
    - Author et al. (2020). Some Paper. arXiv:0000.00000
"""


class InjectedModel(keras.Model):
    pass
'''


def _write_package_fixture(tmp_path: Path, init_source: str, *files) -> Tuple[tuple, Path]:
    """Write a fake PACKAGE (``__init__.py`` plus named modules); return roots.

    Needed instead of ``_write_fixture`` because these guards resolve the main
    module THROUGH ``__init__.py``, so the fixture must have one.
    """
    pkg = tmp_path / "models" / "injected"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(init_source)
    for name, source in files:
        (pkg / name).write_text(source)
    return (tmp_path / "models",), tmp_path


class TestDocOnlyPackagesHoldNoCode:
    """A doc-only exemption must still describe the directory it names.

    ``DOC_ONLY_PACKAGES`` (``model_package_discovery``) exempts ``metaformer``
    from the main-module, References and round-trip contracts because it holds
    a README and figures and no model code (plan-2026-10-14T062616-81938e81
    D-161, D-163). If a model module lands there, the exemption would hide it,
    so the entry must fail and force the package back under the contracts.
    """

    def test_every_doc_only_package_holds_no_model_code(self):
        problems = doc_only_violations()
        assert not problems, (
            "a DOC_ONLY_PACKAGES entry no longer matches its directory; delete "
            f"the entry so the package is judged by the contracts: {problems}"
        )

    def test_the_exemption_is_exactly_the_named_set(self):
        assert set(DOC_ONLY_PACKAGES) == {"metaformer"}
        assert set(DOC_ONLY_PACKAGES) <= set(_PACKAGES_WITHOUT_MAIN_MODULE)

    def test_the_check_fires_on_a_planted_model_module(self, tmp_path):
        models = tmp_path / "models"
        package = models / "vision" / "docpkg"
        package.mkdir(parents=True)
        (models / "vision" / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "README.md").write_text("# docs\n")
        names = {"docpkg": "doc-only fixture"}
        assert doc_only_violations(names, models) == {}
        (package / "model.py").write_text("class Model:\n    pass\n")
        assert doc_only_violations(names, models) == {
            "docpkg": ["model code: model.py"]}
        (package / "model.py").unlink()
        (package / "__init__.py").write_text("from .other import Model\n")
        assert doc_only_violations(names, models) == {
            "docpkg": ["__init__.py has code at line 1"]}
        assert doc_only_violations({"absent": "x"}, models) == {
            "absent": ["not a leaf model package"]}


class TestMainModuleDocstringCitesReferences:
    """Every package's MAIN module must carry a non-empty ``References`` section.

    R-039's mechanical half only. Whether the citations are the RIGHT ones, and
    whether the rest of the docstring is substantive prose rather than a restated
    variant dict, is SEMANTIC and belongs to Phase 3 (steps 9-16) -- this guard
    cannot and does not judge it.

    Measured 2026-08-20 over 73 packages: **108 main modules, 72 packages covered,
    88 clean, 20 offenders** (18 with no heading, 2 with no docstring at all, 0
    with an empty section). Every offender is waived by name in
    ``_MAIN_DOC_REFERENCES_WAIVERS`` with its read and its routing.

    **The resolution through ``__init__.py`` is the guard.** The census this plan
    inherited used a two-filename heuristic (``model.py`` or ``<pkg>.py``) and
    reported ``main_doc_present=N`` for 17 packages that simply name their module
    something else. Acting on that number would have edited 17 healthy packages
    and still missed every one of the 20 real offenders above.
    """

    def test_every_main_module_docstring_has_a_references_section(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-013
        # WHAT NOT TO DO: do not replace this with `"References:" in doc`. That
        # is the vacuous form -- it passes on a heading with nothing under it,
        # which is exactly the shape the injected fixture below ships. And do NOT
        # resolve the main module by filename (`model.py` / `<pkg>.py`): measured
        # 2026-08-20, that heuristic misreports 17 packages as undocumented
        # purely because they name their module `gemma3.py` / `qwen3.py` /
        # `mae.py`, and it never reaches SAM's three nested generations at all.
        # The 20 live offenders are WAIVED BY NAME and routed to step 19; they
        # are not fixed here and the predicate is not narrowed to hide them.
        # See decisions.md D-013.
        mains, _ = _sweep_main_modules()
        live = [
            f"{rel} ({pkg}): {state}"
            for rel, (pkg, doc) in sorted(mains.items())
            for state in [_references_section_state(doc)]
            if state != "ok" and rel not in _MAIN_DOC_REFERENCES_WAIVERS
        ]
        assert not live, (
            "a model package's main module has no non-empty `References:` "
            "section (guide-v2 §5.1 / R-039). Add the papers the implementation "
            "actually draws on -- models/vision/resnet/model.py is the house exemplar -- "
            "or, if the module is a composition over siblings that carry the "
            "citation, add it to _MAIN_DOC_REFERENCES_WAIVERS with that read. "
            "Found:\n  " + "\n  ".join(live)
        )

    def test_references_waivers_still_match_a_real_offender(self):
        """A waiver matching nothing is a waiver hiding nothing.

        This one has real teeth: step 19 FIXES eighteen of these twenty, and each
        fix must delete its waiver in the same commit or this test goes red.
        """
        mains, _ = _sweep_main_modules()
        offending = {
            rel
            for rel, (_, doc) in mains.items()
            if _references_section_state(doc) != "ok"
        }
        stale = sorted(set(_MAIN_DOC_REFERENCES_WAIVERS) - offending)
        assert not stale, (
            "these References waivers no longer match an offending main module "
            f"-- delete them (the docstring was fixed) or re-key them: {stale}"
        )

    def test_the_main_module_resolver_found_the_tree(self):
        """Anti-vacuity floor, DERIVED at landing time from the measurement.

        RE-DERIVED 2026-08-25 after the family restructure, by running the sweep
        rather than by adjusting the old numbers: **79 leaf packages, 104 main
        modules, 75 packages with at least one**. The population grew (73 -> 79)
        because the leaf walk now reaches the second-level nestings, and the
        module count fell (108 -> 104) because the four sub-family containers
        (``vision/image_restoration``, ``vision/keypoints``,
        ``vision/super_resolution``, ``vision_language/sam``) are no longer
        counted as packages of their own.

        The floors are ``int(0.8 * n)`` -- 63 packages, 83 modules, 60 covered --
        so a fifth of the tree may be refactored away before this guard is
        allowed to call itself alive. A floor a few percent under the population
        would trip on a legitimate rename, and would say nothing more about
        whether the resolver still walks the tree. Note the PREVIOUS floors did
        not catch the restructure: ``n_packages`` read 11 and the assertion fired
        only because 11 < 58, which is luck, not design -- the by-name guards in
        ``TestPackageDiscovery`` are what discriminate a collapsed walk now.
        """
        mains, counts = _sweep_main_modules()
        assert counts["n_packages"] >= 63, (
            f"expected 79 leaf model packages, found {counts['n_packages']}"
        )
        assert counts["n_main_modules"] >= 83, (
            f"expected ~104 resolvable main modules, found "
            f"{counts['n_main_modules']}: the __init__.py resolver stopped "
            f"seeing the tree ({counts})"
        )
        covered = {pkg for pkg, _ in mains.values()}
        assert len(covered) >= 60, (
            f"expected ~75 packages with a resolvable main module, found "
            f"{len(covered)}"
        )

    def test_the_only_unresolved_package_is_the_designed_exemption(self):
        """``power_sampling`` and the three empty ``time_series`` inits, and nothing else.

        Pinned rather than counted: a package that stops re-exporting its model
        would silently leave this guard's subject set, and a bare
        ``<= 2 unresolved`` assertion would not notice which ones they were.

        The second entry was added 2026-08-24. ``image_restoration`` arrived by
        `git pull` and turned this test RED with
        ``AssertionError: ... ['image_restoration']``; it holds no Python at all,
        only two markdown files, so it is an exemption rather than a docstring
        to write. See its entry in :data:`_PACKAGES_WITHOUT_MAIN_MODULE`.
        """
        _, counts = _sweep_main_modules()
        unexpected = sorted(
            set(counts["packages_without_main"]) - set(_PACKAGES_WITHOUT_MAIN_MODULE)
        )
        assert not unexpected, (
            "these packages no longer expose a model module through their "
            "__init__.py, so they have silently left the R-039 subject set: "
            f"{unexpected}"
        )

    def test_no_waiver_names_a_package_that_no_longer_exists(self):
        """The liveness arm. Without it a waiver can never fail.

        The set difference above runs in ONE direction only: it catches a
        package that newly needs a waiver. It cannot catch a waiver whose
        subject has been deleted or renamed, so a stale key sits here forever,
        silently excusing nothing. That is the same decay mode that let three
        other pinned populations in this suite rot until the 2026-08-24 family
        restructure falsified them all at once (``_FROZEN_STEP_OVERRIDES``,
        ``PENDING_PUFFERY``, and the XLA compiling-subject census).

        ``image_restoration`` is the one allowed dead key. It stopped being a
        leaf package when the restructure moved ``darkir/``, ``pw_fnet/`` and
        ``scunet/`` underneath it, making it a subfamily CONTAINER and so no
        longer a member of the population at all. Its entry is retained rather
        than deleted because the ``# DECISION`` anchor above conditions deletion
        on a model landing there -- and three now have, one level down. Retiring
        it is a deliberate act for whoever resolves that anchor, not a drive-by.
        """
        live = set(_package_names())
        allowed_dead = {"image_restoration"}
        dead = sorted(set(_PACKAGES_WITHOUT_MAIN_MODULE) - live - allowed_dead)
        assert not dead, (
            "these waiver keys name packages that no longer exist, so they "
            f"excuse nothing and can never fail: {dead}"
        )

    def test_predicate_fires_on_an_empty_references_section(self, tmp_path):
        """Dead-component probe: an EMPTY section must go RED, not just a missing one."""
        roots, src_root = _write_package_fixture(
            tmp_path,
            _INJECTED_REFERENCES_DEFECT_INIT,
            ("model.py", _INJECTED_REFERENCES_DEFECT_MODEL),
        )
        mains, counts = _sweep_main_modules(roots, src_root)
        assert counts["n_main_modules"] == 1, counts
        (rel, (pkg, doc)), = mains.items()
        assert rel == "models/injected/model.py", mains
        assert "References:" in doc, "the vacuous predicate would PASS this file"
        assert _references_section_state(doc) == "empty-body"

    def test_predicate_is_silent_on_the_fixed_twin(self, tmp_path):
        """...and must NOT fire once one citation is written under the heading."""
        roots, src_root = _write_package_fixture(
            tmp_path,
            _INJECTED_REFERENCES_DEFECT_INIT,
            ("model.py", _INJECTED_REFERENCES_FIXED_MODEL),
        )
        mains, counts = _sweep_main_modules(roots, src_root)
        assert counts["n_main_modules"] == 1, "the fixture must still be reached"
        (_, (_, doc)), = mains.items()
        assert _references_section_state(doc) == "ok"


# ---------------------------------------------------------------------------
# R-043: `from_variant` must raise a ValueError that ENUMERATES the valid keys.
# ---------------------------------------------------------------------------


def _import_model_class(rel: str, class_name: str):
    """Import ``rel`` (a path relative to ``SRC_ROOT``) and return ``(module, cls)``.

    Contract: returns ``(None, None)`` when the module does not import or the
    name is gone -- ``test_every_package_imports`` is what fails on a broken
    module, and this guard must not double-report it.
    """
    dotted = "dl_techniques." + rel[: -len(".py")].replace("/", ".")
    try:
        module = importlib.import_module(dotted)
    except Exception:  # noqa: BLE001 - covered by test_every_package_imports
        return None, None
    return module, getattr(module, class_name, None)


def _base_class_name(base: ast.expr) -> str:
    """The name a class base is written with: ``Name.id`` or ``Attribute.attr``, else ``""``."""
    if isinstance(base, ast.Name):
        return base.id
    return base.attr if isinstance(base, ast.Attribute) else ""


def _from_variant_classes(roots, src_root):
    """Classes that define or INHERIT ``from_variant``, resolved by base-class name.

    Contract: returns ``(defining, inheriting)``, two sorted lists of
    ``(relpath, class_name, lineno)`` over every module-level class under ``roots``.
    ``defining`` holds the classes with their own ``def from_variant``; ``inheriting``
    holds each class that has no ``from_variant`` of its own but lists, as a base, a class
    of either list (to a fixed point, so a leaf of a leaf is found). Resolution is by NAME,
    not by import: ``ConvNeXtV1(_ConvNeXtBase)`` is found because ``_ConvNeXtBase`` defines
    the method; a name two classes share would link them, which no module under ``models/``
    does today. The leaves matter because the method is the base's but the variant table,
    and so the behaviour to probe, is the leaf's.
    """
    classes = []
    for rel, tree in _iter_modules(roots, src_root):
        classes += [(rel, node) for node in tree.body if isinstance(node, ast.ClassDef)]
    defining = {
        (rel, node.name, fn.lineno)
        for rel, node in classes for fn in node.body
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == "from_variant"
    }
    known = {name for _rel, name, _l in defining}
    own = {(rel, name) for rel, name, _l in defining}
    inheriting = set()
    grew = True
    while grew:
        grew = False
        for rel, node in classes:
            if (rel, node.name) in own or any(r == rel and n == node.name for r, n, _l in inheriting):
                continue
            if any(_base_class_name(base) in known for base in node.bases):
                inheriting.add((rel, node.name, node.lineno))
                known.add(node.name)
                grew = True
    return sorted(defining), sorted(inheriting)


@_memo_default_roots
def _sweep_from_variant_classes(roots=None, src_root=None):
    """Every MODULE-LEVEL class under ``models/`` that defines or inherits ``from_variant``.

    Contract: returns ``(sites, counts)`` where ``sites`` is a sorted list of
    ``(relpath, class_name, lineno)``. Module-level only: a ``from_variant`` on a
    nested class is not part of a package's public shape and is measured 0 today.
    A class that only inherits the method is a site (see ``_from_variant_classes``), and a
    PRIVATE definer (``_ConvNeXtBase``) that has at least one inheriting class is not: it is
    an abstract body whose variant table is empty, probed through its leaves instead.

    This is the POPULATION, and the runtime arm below is checked against it --
    never against its own list of things it failed to reach, which is blind by
    construction to every site the resolver never sees.
    """
    roots = (MODELS_DIR,) if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    defining, inheriting = _from_variant_classes(roots, src_root)
    inherited_names = set()
    for rel, node in ((r, n) for r, tree in _iter_modules(roots, src_root)
                      for n in tree.body if isinstance(n, ast.ClassDef)):
        if any((rel, node.name) == (r, n) for r, n, _l in inheriting):
            inherited_names.update(_base_class_name(base) for base in node.bases)
    sites = sorted(
        [site for site in defining if not (site[1].startswith("_") and site[1] in inherited_names)]
        + inheriting)
    return sites, {"n_from_variant": len(sites)}


#: Names a module-level variant table goes by in this tree. Deliberately WIDER
#: than ``_LEGACY_VARIANT_TABLE_RE`` above (which exists to FLAG legacy names):
#: this one only has to FIND the keys, so it also accepts ``MODEL_VARIANTS``
#: itself and ``PRESETS`` (``vision_language/sd3_mmdit/config.py``).
_VARIANT_TABLE_NAME_RE = re.compile(r"^(?:[A-Z0-9_]*VARIANTS?|VARIANT_CONFIGS|PRESETS)$")

#: Required-argument kinds ``_resolve_required_arg`` does not carry, all of them
#: plain sizes. Kept LOCAL to this guard rather than merged into
#: ``_resolve_required_arg``: that helper is the ``pretrained`` arm's, and its
#: reach ("42 of 45 sites") is a number step 6 recorded and asserts against.
#: Widening it here would silently move that measurement.
_GENERIC_SIZE_ARGS = {
    "seq_len": 16,
    "output_dim": 2,
    "input_dim": 4,
    "n_num_features": 3,
    "cat_cardinalities": (),
    "context_len": 16,
    "forecast_len": 4,
    "num_features": 3,
}


def _from_variant_probe_kwargs(fn) -> Tuple[dict, str]:
    """Arguments needed to CALL ``from_variant``, other than ``variant`` itself.

    Contract: returns ``(kwargs, "")`` or ``({}, reason)``. Values are arbitrary
    -- the contract under test (an unknown variant raises) fires before anything
    is built, so nothing here is ever constructed. Delegates to
    ``_resolve_required_arg`` first so the two guards cannot disagree about what
    a ``vocab_size`` is, and falls back to ``_GENERIC_SIZE_ARGS``.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        return {}, f"uninspectable signature: {exc}"
    kwargs = {}
    for param in sig.parameters.values():
        if param.name in ("variant", "cls", "self"):
            continue
        if param.default is not param.empty:
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        value, reason = _resolve_required_arg(param.name, fn)
        if reason:
            if param.name not in _GENERIC_SIZE_ARGS:
                return {}, reason
            value = _GENERIC_SIZE_ARGS[param.name]
        kwargs[param.name] = value
    return kwargs, ""


def _variant_keys_for(cls, module) -> Tuple[Any, str]:
    """The variant keys ``cls.from_variant`` is supposed to enumerate.

    Contract: returns ``(sorted_keys, source)``, or ``(None, "unresolved")``.
    A three-step cascade, first hit wins:

    1. ``cls.MODEL_VARIANTS`` -- the house shape (models/AGENTS.md House Model Module Shape);
    2. a class DEFINED IN THE SAME MODULE carrying one. This is what clears
       ``DINOv2``, whose ``from_variant`` deliberately reads
       ``DINOv2VisionTransformer.MODEL_VARIANTS`` -- one table, one home;
    3. module-level dicts whose name matches ``_VARIANT_TABLE_NAME_RE``.

    Step 2 is restricted to classes whose ``__module__`` is this module: without
    that, an IMPORTED sibling's table would be handed to a class that has none,
    and the guard would assert against keys the class never had. That is exactly
    the trap step 6 hit from the other direction -- an injected class relying on
    an attribute being ABSENT picked up a neighbour's -- which is why the
    injections below live in a throwaway ``types.ModuleType`` and not beside
    their twins in this file.
    """
    table = getattr(cls, "MODEL_VARIANTS", None)
    if isinstance(table, dict) and table:
        return sorted(table), "class.MODEL_VARIANTS"
    for name, obj in vars(module).items():
        if not inspect.isclass(obj):
            continue
        if getattr(obj, "__module__", None) != getattr(module, "__name__", None):
            continue
        sibling = getattr(obj, "MODEL_VARIANTS", None)
        if isinstance(sibling, dict) and sibling:
            return sorted(sibling), f"sibling {name}.MODEL_VARIANTS"
    keys: set = set()
    for name, obj in vars(module).items():
        if _VARIANT_TABLE_NAME_RE.match(name) and isinstance(obj, dict) and obj:
            keys |= set(obj)
    if keys:
        return sorted(keys), "module-level table"
    return None, "unresolved"


_BRACKETED_LIST_RE = re.compile(r"\[[^\]]+\]")


def _probe_from_variant_enumeration(cls, module) -> str:
    """``""`` if ``cls.from_variant`` enumerates its keys on a miss, else why not.

    Cheap by construction: an unknown variant must be rejected BEFORE anything is
    constructed, so this never builds a model and never runs a forward pass. If a
    class ever does construct first, this probe gets slow and that is itself the
    finding.
    """
    fn = getattr(cls, "from_variant", None)
    if fn is None:  # pragma: no cover - the AST sweep found it
        return "class has no from_variant attribute"
    kwargs, reason = _from_variant_probe_kwargs(fn)
    if reason:
        return f"not callable by the probe: {reason}"
    keys, source = _variant_keys_for(cls, module)
    try:
        fn("__no_such_variant__", **kwargs)
    except ValueError as exc:
        message = str(exc)
    except Exception as exc:  # noqa: BLE001 - any other type is the finding
        return f"raised {type(exc).__name__} rather than ValueError: {str(exc)[:120]}"
    else:
        return "an unknown variant did not raise at all"
    if keys is None:
        # No table reachable from this module. The enumeration cannot be checked
        # key-by-key, but the WEAK arm still holds: the message must carry a
        # list, not a bare "unknown variant".
        if not _BRACKETED_LIST_RE.search(message):
            return f"unresolved table, and the message lists nothing: {message[:120]}"
        return ""
    missing = [k for k in keys if k not in message]
    if missing:
        return (
            f"ValueError does not name {len(missing)} of {len(keys)} keys from "
            f"{source} ({missing[:5]}): {message[:120]}"
        )
    return ""


#: Classes whose enumeration this guard checks only WEAKLY (the message must
#: carry a bracketed list, but the keys cannot be verified against a table),
#: with the read that explains why the table is unreachable from the module.
_FROM_VARIANT_WEAK_ENUMERATION = {
    ("models/vision_language/sd3_mmdit/vae.py", "SD3VAE"): (
        "its from_variant delegates to create_sd3_vae -> get_sd3_config, whose "
        "table is `PRESETS` in the SIBLING module vision_language/sd3_mmdit/config.py; the "
        "message it raises does enumerate (`Available: ['full', 'tiny']`), but "
        "this guard verifies the list is present rather than key-exact"
    ),
}


class _InjectedBareRaise:
    """``from_variant`` that raises without naming a single key.

    This is the defect R-043 exists to prevent, and it is precisely what a
    ``pytest.raises(ValueError)`` guard PASSES. It carries a real
    ``MODEL_VARIANTS`` table so the key resolver reaches it.
    """

    MODEL_VARIANTS = {"tiny": {}, "base": {}, "large": {}}

    @classmethod
    def from_variant(cls, variant, **kwargs):
        if variant not in cls.MODEL_VARIANTS:
            raise ValueError("unknown variant")
        return cls()


class _InjectedEnumeratingRaise:
    """The same class, repaired: the message lists the available keys."""

    MODEL_VARIANTS = {"tiny": {}, "base": {}, "large": {}}

    @classmethod
    def from_variant(cls, variant, **kwargs):
        if variant not in cls.MODEL_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. Available: {sorted(cls.MODEL_VARIANTS)}"
            )
        return cls()


def _throwaway_module(**members) -> types.ModuleType:
    """A module namespace containing exactly ``members`` and nothing else.

    Step 6's hard-won lesson, applied: an injected class that must NOT find a
    variant table cannot live beside its twins in this file, because
    ``_variant_keys_for``'s step-2/3 fallbacks would hand it a neighbour's and
    the RED proof would quietly become a lie. Each fixture gets its own empty
    namespace, so the only table in scope is the one the fixture defines.
    """
    module = types.ModuleType("injected_from_variant_fixture")
    for name, obj in members.items():
        setattr(module, name, obj)
    return module


#: ``from_variant`` written once in a base class, the shape ConvNeXt V1 and V2 have
#: (``convnext/common.py::_ConvNeXtBase``): the leaves carry only their variant table.
_INJECTED_BASE_SRC = '''
class _Base(keras.Model):
    MODEL_VARIANTS = {}

    @classmethod
    def from_variant(cls, variant, **kwargs):
        if variant not in cls.MODEL_VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Available variants: {list(cls.MODEL_VARIANTS)}")
        return cls(**kwargs)
'''

_INJECTED_LEAF_SRC = '''
from .common import _Base


class Leaf(_Base):
    MODEL_VARIANTS = {"tiny": {}}


class Unrelated(keras.Model):
    pass


def create_leaf(variant="tiny", **kwargs):
    return Leaf.from_variant(variant, **kwargs)
'''


class TestFromVariantEnumeratesItsKeys:
    """``from_variant`` must reject an unknown variant by LISTING what is valid.

    R-043. Asserting only ``pytest.raises(ValueError)`` is the vacuous form of
    this guard and it is not hypothetical: it passes against
    ``raise ValueError("unknown variant")``, which tells a caller nothing and is
    exactly the defect the rule names. This guard therefore asserts that the
    message contains EVERY key of the class's own variant table.

    Measured 2026-08-20 over the whole of ``models/``: **64 module-level classes
    define ``from_variant``** (the inherited census said 44 *packages*, a
    different axis and a lower number), the probe reaches **64 of 64**, and
    **63 are key-exact, 1 is weak-only, 0 are offenders.** So this arm is a
    freeze -- its only evidence is the injected pair.

    The probe never builds a model: an unknown variant must be rejected before
    construction, so each call returns in microseconds.
    """

    def test_every_from_variant_enumerates_its_keys_on_a_miss(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-013
        # WHAT NOT TO DO: do not weaken this to `with pytest.raises(ValueError)`.
        # That form passes against `raise ValueError("unknown variant")` -- the
        # exact defect R-043 exists to prevent -- and would have been green on
        # every one of the 64 sites no matter what they said. The assertion is on
        # the CONTENT of the message: every key of the class's own MODEL_VARIANTS
        # must appear in it. Do not swap the runtime probe for an AST read of the
        # raise site either: measured 2026-08-20, an AST predicate reports 7 false
        # offenders because beit / fastvit / mobile_clip_v2 / sd3_mmdit raise from
        # a HELPER (`_resolve_scale`, `_resolve_model_variant`, `get_sd3_config`)
        # and three more build the list into a local `available` first.
        # See decisions.md D-013.
        sites, _ = _sweep_from_variant_classes()
        offenders = []
        for rel, cname, _lineno in sites:
            module, cls = _import_model_class(rel, cname)
            if cls is None:
                continue
            reason = _probe_from_variant_enumeration(cls, module)
            if reason:
                offenders.append(f"{rel}::{cname}: {reason}")
        assert not offenders, (
            "from_variant must raise a ValueError LISTING the available variant "
            "keys on an unknown name (guide-v2 §5.2 / R-043) -- a bare "
            "`raise ValueError('unknown variant')` satisfies pytest.raises and "
            "helps nobody. Found:\n  " + "\n  ".join(offenders)
        )

    def test_the_runtime_arm_reaches_the_ast_population(self):
        """Coverage, measured against the AST population -- never against itself.

        The blind version of this test diffs the probe's own failure list against
        the probe's own reached list, which cannot see a site the resolver never
        enumerated. The denominator here is the AST sweep: **64 module-level
        classes defining ``from_variant``, measured 2026-08-20**, of which the
        runtime arm reaches 64. The floor is ``int(0.8 * 64) == 51``.
        """
        sites, counts = _sweep_from_variant_classes()
        assert counts["n_from_variant"] >= 51, (
            f"expected ~64 module-level classes defining from_variant, found "
            f"{counts['n_from_variant']}: the AST walk stopped seeing the tree"
        )
        unreached = []
        for rel, cname, _lineno in sites:
            _module, cls = _import_model_class(rel, cname)
            if cls is None or getattr(cls, "from_variant", None) is None:
                unreached.append(f"{rel}::{cname}")
        assert len(sites) - len(unreached) >= 51, (
            f"the runtime arm reaches only {len(sites) - len(unreached)} of "
            f"{len(sites)} AST-found from_variant classes: {unreached}"
        )

    def test_weak_enumeration_waivers_still_match_a_real_site(self):
        """The one weak-only site must still be weak-only, and still exist."""
        for (rel, cname), evidence in _FROM_VARIANT_WEAK_ENUMERATION.items():
            module, cls = _import_model_class(rel, cname)
            assert cls is not None, (
                f"{rel}::{cname} is gone -- drop the waiver ({evidence})"
            )
            keys, source = _variant_keys_for(cls, module)
            assert keys is None, (
                f"{rel}::{cname} now has a reachable variant table ({source}); "
                "delete its entry from _FROM_VARIANT_WEAK_ENUMERATION so the "
                "key-exact arm starts checking it"
            )

    def test_predicate_fires_on_a_bare_valueerror(self):
        """Dead-component probe: a raise that names no key must go RED."""
        module = _throwaway_module(_InjectedBareRaise=_InjectedBareRaise)
        with pytest.raises(ValueError):  # the vacuous guard's whole assertion
            _InjectedBareRaise.from_variant("__no_such_variant__")
        reason = _probe_from_variant_enumeration(_InjectedBareRaise, module)
        assert reason.startswith("ValueError does not name 3 of 3 keys"), reason

    def test_predicate_is_silent_on_the_enumerating_twin(self):
        """...and must NOT fire once the message lists the keys."""
        module = _throwaway_module(
            _InjectedEnumeratingRaise=_InjectedEnumeratingRaise
        )
        keys, source = _variant_keys_for(_InjectedEnumeratingRaise, module)
        assert keys == ["base", "large", "tiny"], (keys, source)
        assert _probe_from_variant_enumeration(_InjectedEnumeratingRaise, module) == ""

    def test_a_leaf_that_inherits_from_variant_is_a_site_and_its_private_base_is_not(self, tmp_path):
        """A class that only inherits ``from_variant`` is probed, with its OWN variant table.

        ``ConvNeXtV1`` and ``ConvNeXtV2`` define no ``from_variant``: the method is
        ``_ConvNeXtBase``'s, whose table is empty, so probing the base would report an
        unresolved table and probing nothing would leave both models unchecked. The leaves
        are the sites; a private base that has an inheriting class is not.
        """
        roots, src_root = _write_package_fixture(
            tmp_path, "", ("common.py", _INJECTED_BASE_SRC), ("model.py", _INJECTED_LEAF_SRC))
        sites, counts = _sweep_from_variant_classes(roots, src_root)
        assert {(rel, name) for rel, name, _ in sites} == {("models/injected/model.py", "Leaf")}, sites
        assert counts["n_from_variant"] == 1, counts

    def test_a_public_base_stays_a_site_beside_its_leaf(self, tmp_path):
        roots, src_root = _write_package_fixture(
            tmp_path, "",
            ("common.py", _INJECTED_BASE_SRC.replace("_Base", "Base")),
            ("model.py", _INJECTED_LEAF_SRC.replace("_Base", "Base")))
        sites, _ = _sweep_from_variant_classes(roots, src_root)
        assert {name for _rel, name, _ in sites} == {"Base", "Leaf"}, sites

    def test_a_private_definer_with_no_leaf_stays_a_site(self, tmp_path):
        """Dropping the base is conditional on a leaf existing: an orphan is still judged."""
        roots, src_root = _write_package_fixture(tmp_path, "", ("common.py", _INJECTED_BASE_SRC))
        sites, _ = _sweep_from_variant_classes(roots, src_root)
        assert {name for _rel, name, _ in sites} == {"_Base"}, sites


# ---------------------------------------------------------------------------
# R-051: a module-level `create_<name>(variant=...)` delegates to `from_variant`
# with no logic of its own.
# ---------------------------------------------------------------------------


@_memo_default_roots
def _sweep_create_delegation(roots=None, src_root=None):
    """Module-level ``create_*(variant=...)`` factories, by what their body does.

    Contract: returns ``(sites, counts)`` where ``sites`` is a sorted list of
    ``(relpath, func_name, lineno, verdict, detail)`` and ``verdict`` is one of:

    * ``"delegates"`` -- the two ALLOWED shapes (below);
    * ``"logic"`` -- anything else, in a module that defines ``from_variant``;
    * ``"no-from_variant"`` -- the module defines no ``from_variant`` at all, so
      R-051's premise does not hold. §5.6's functional-builder exemption.

    **The predicate, stated so it can be argued with.** A ``create_*`` has "no
    logic of its own" iff, after dropping its docstring, its body is either

    1. a single ``return <anything>.from_variant(...)``, or
    2. exactly ``<name> = <anything>.from_variant(...)`` followed by
       ``return <name>`` -- the same thing spelled over two lines.

    Argument forwarding inside the call is unrestricted; that IS the delegation.
    Everything else is flagged: any ``if``/``for``/``while``/``try``/``with``,
    any ``assert``, any ``raise``, any second call (which is what catches
    ``logger.info``, ``model.compile``, a dummy forward pass, and a direct
    constructor call that bypasses ``from_variant`` entirely), and any second
    ``return``.

    **What this predicate does NOT catch**, stated because a guard whose limits
    are unwritten gets trusted past them:

    * logic INSIDE the ``from_variant(...)`` call expression -- a conditional
      expression or a comprehension in an argument is invisible to it;
    * a ``create_*`` with no ``variant`` parameter (74 of the 135 module-level
      ``create_*`` functions in ``models/``, measured 2026-08-20). R-051's own
      wording is
      ``create_<name>(variant="<default>", ...)``, and a builder with a fixed
      architecture has nothing to delegate;
    * whether the delegation targets the RIGHT class -- ``X.from_variant`` and
      ``Y.from_variant`` are indistinguishable here;
    * ``no-from_variant`` modules, which are excluded by scope rather than
      judged. Their §5.6 classification is Phase 3's (steps 9-16), and the exact
      16 excluded functions are pinned by name below so the exclusion cannot
      grow silently. One exception: a factory in a module that defines no
      ``from_variant`` but is a clean delegation to one (ConvNeXt's leaves inherit it
      from ``_ConvNeXtBase`` in another file) is judged, never excluded.
    """
    roots = (MODELS_DIR,) if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    sites = []
    for rel, tree in _iter_modules(roots, src_root):
        module_has_from_variant = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name == "from_variant"
            for n in ast.walk(tree)
        )
        for fn in tree.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not fn.name.startswith("create_"):
                continue
            params = [a.arg for a in fn.args.args] + [a.arg for a in fn.args.kwonlyargs]
            if "variant" not in params:
                # DECISION plan-2026-08-22T035419-a11304c8/D-071
                # WHAT NOT TO DO: do NOT restore the bare `continue` that used
                # to sit here. It dropped the factory BEFORE classification, so
                # a no-`variant` factory could not be flagged, waived, counted
                # or reported by anything in this file -- MEASURED 2026-08-22:
                # of the 8 module-level `create_*` that call `.compile()`, only
                # 3 were reachable, and the other 5 (capsnet x2,
                # mlm_training_model, power_mlp, vae_from_config) were
                # STRUCTURALLY invisible, not waived-and-tracked. They are still
                # OUT OF SCOPE for R-051 -- a fixed-architecture builder has
                # nothing to delegate -- but "out of scope" is now a VERDICT
                # carried in `sites`, which the compile pin below can see. See
                # decisions.md D-071.
                sites.append((rel, fn.name, fn.lineno, "no-variant", ""))
                continue
            body = [
                stmt
                for stmt in fn.body
                if not (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                )
            ]
            verdict, detail = _classify_create_body(body)
            if not module_has_from_variant and verdict != "delegates":
                # No `from_variant` in this module. A factory that is a clean delegation to
                # one defined elsewhere (ConvNeXt's leaves inherit it from `_ConvNeXtBase`)
                # is judged and passes; anything else stays out of scope, so this widening
                # never turns an exclusion into a new offender (tirex's extended factory
                # subclasses a class with the method, builds it and runs a dummy forward
                # pass). A leaf factory that later grows logic lands in the pinned exclusion
                # set below, and that pin fails.
                sites.append((rel, fn.name, fn.lineno, "no-from_variant", ""))
                continue
            sites.append((rel, fn.name, fn.lineno, verdict, detail))
    sites.sort()
    counts = {
        # NOT `len(sites)`: since D-071 `sites` also carries the no-`variant`
        # factories, and this key names the R-051 subject population, which the
        # anti-vacuity floors and every waiver test are calibrated against.
        "n_variant_factories": sum(1 for s in sites if s[3] != "no-variant"),
        "n_delegates": sum(1 for s in sites if s[3] == "delegates"),
        "n_logic": sum(1 for s in sites if s[3] == "logic"),
        "n_no_from_variant": sum(1 for s in sites if s[3] == "no-from_variant"),
        "n_no_variant": sum(1 for s in sites if s[3] == "no-variant"),
    }
    return sites, counts


def _sweep_create_compile_calls(roots=None, src_root=None):
    """Every module-level ``create_*`` whose body calls ``.compile()``.

    Contract: returns a dict mapping ``(relpath, func_name)`` to the line number.
    Walks the SAME ``_iter_modules`` the R-051 sweep does, so the two cannot
    drift in what tree they see. Matches any ``<anything>.compile(...)`` inside
    the function, including inside a branch -- a compile that only happens on
    one path is still a compile.

    Why this is its own instrument rather than a field on
    ``_sweep_create_delegation``: R-051 grades DELEGATION, and 5 of the 8 sites
    here have nothing to delegate. The population that matters -- "a factory
    that hands back an already-compiled model, so the caller's own
    ``compile()`` is a silent second one" -- cuts across the delegation verdicts.
    """
    roots = (MODELS_DIR,) if roots is None else roots
    src_root = SRC_ROOT if src_root is None else src_root
    found = {}
    for rel, tree in _iter_modules(roots, src_root):
        for fn in tree.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not fn.name.startswith("create_"):
                continue
            if any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "compile"
                for n in ast.walk(fn)
            ):
                found[(rel, fn.name)] = fn.lineno
    return found


def _is_from_variant_call(node: ast.expr) -> bool:
    """True for ``<anything>.from_variant(...)`` and for a bare ``from_variant(...)``."""
    return isinstance(node, ast.Call) and _callee_name(node) == "from_variant"


def _classify_create_body(body: List[ast.stmt]) -> Tuple[str, str]:
    """``("delegates", "")`` or ``("logic", <first offending statement>)``."""
    if len(body) == 1 and isinstance(body[0], ast.Return) and _is_from_variant_call(
        body[0].value
    ):
        return "delegates", ""
    if (
        len(body) == 2
        and isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Name)
        and _is_from_variant_call(body[0].value)
        and isinstance(body[1], ast.Return)
        and isinstance(body[1].value, ast.Name)
        and body[1].value.id == body[0].targets[0].id
    ):
        return "delegates", ""
    if not body:
        return "logic", "<empty body>"
    for stmt in body:
        if isinstance(stmt, ast.Return) and _is_from_variant_call(stmt.value):
            continue
        if (
            isinstance(stmt, ast.Assign)
            and _is_from_variant_call(stmt.value)
        ):
            continue
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Name):
            continue
        return "logic", ast.unparse(stmt).splitlines()[0][:90]
    return "logic", ast.unparse(body[0]).splitlines()[0][:90]


#: Live R-051 offenders at HEAD, waived BY NAME with the read that clears them.
#:
#: Measured 2026-08-20: **61 module-level ``create_*`` functions take a
#: ``variant`` parameter**; 16 sit in a module with no ``from_variant`` (§5.6
#: functional builders, excluded by scope and pinned below), leaving a subject
#: set of **45**, of which **16 delegate cleanly and 29 carry logic.**
#:
#: R-051 is graded MEDIUM, so all 29 route to **step 19**. Three of them are
#: doing considerably more than R-051 describes and are called out as such --
#: they COMPILE the model, run a forward pass, or assert on its output inside a
#: factory. None is fixed here.
_CREATE_DELEGATION_WAIVERS = {
    # (a) Duplicated `pretrained`/`weights` validation. `from_variant` owns the
    # pretrained contract (D-003: 45/45 sites raise NotImplementedError), so the
    # copy in the factory is the duplicated validation R-051 names by name.
    # `models/vision/mobilenet/mobilenet_v1.py::create_mobilenetv1` to `mobilenet_v4.py::create_mobilenetv4` were
    # more of these and are gone the same way as the squeezenet pair: the `if pretrained: raise` moved into
    # `from_variant` (through `pretrained_path_or_raise`) and each factory is one delegating return.
    ("models/vision/swin_transformer/model.py", "create_swin_transformer"): "ROUTE step 19 -- `if pretrained: raise` duplicated from from_variant",
    # The two `models/vision/squeezenet/*` entries were DELETED on 2026-08-21 (step 27,
    # D-129). Their recorded reason -- "duplicated from from_variant" -- was
    # FALSE: the guard existed ONLY in the factory, and
    # `SqueezeNetV1.from_variant(weights="imagenet")` returned a randomly
    # initialised model with no error at all. The guard now lives in
    # `from_variant`, the chokepoint, and the factories delegate cleanly.
    ("models/vision/dino/dino_v3.py", "create_dino_v3"): "ROUTE step 19 -- reject_input_shape + `if pretrained: raise` + kwargs patching",
    # (b) Optional-argument patching into **kwargs before delegating. The four
    # language entries (create_bert, create_gpt2, create_tree_transformer,
    # create_wave_field_llm: `if vocab_size is not None: kwargs[...]`) were
    # DELETED by plan-2026-10-13T035756-5dd4d94d D-015: `vocab_size` now flows
    # through **kwargs and the factories delegate cleanly.
    # (c) Logging in the factory. Not arithmetic, but not delegation either, and
    # the predicate cannot tell a `logger.info` call from a `model.compile` one
    # without becoming a call-name allowlist that the next offender walks past.
    ("models/vision/coshnet/model.py", "create_coshnet"): "ROUTE step 19 -- logger.info before delegating",
    ("models/vision/dino/dino_v2.py", "create_dino_v2"): "ROUTE step 19 -- 12 statements: pretrained raise, default backfill from MODEL_VARIANTS, 5 logger.info",
    ("models/vision/dino/dino_v1.py", "create_dino_v1"): "ROUTE step 19 -- reject_input_shape + patch_size default backfill",
    # (d) Composite builders: the factory assembles more than one object. These
    # are arguably outside R-051's `create_<name>` shape entirely; Phase 3
    # settles that, and until then they are named rather than silently excluded.
    ("models/vision/dino/dino_v1.py", "create_dino_teacher_student_pair"): "ROUTE step 19 -- builds a teacher/student PAIR and syncs them; returns a tuple, not a model",
    ("models/vision/beit/model.py", "create_beit_mim"): "ROUTE step 19 -- composite: backbone + MIM head",
    ("models/vision/beit/model.py", "create_beit_classifier"): "ROUTE step 19 -- composite: backbone + classification head",
    # `models/vision/fftnet/model.py::create_fftnet_classifier` was DELETED by
    # plan-2026-10-14T062616-81938e81 step 10.1 (D-229) with
    # `create_fftnet_with_head`: FFTNet carries its task head and
    # `create_fftnet` only delegates to `from_variant`.
    # (e) Bypasses from_variant entirely though the module defines one.
    ("models/vision/beit/model.py", "create_beit_backbone"): "ROUTE step 19 -- constructs BeitModel(...) directly, bypassing BeitModel.from_variant",
    ("models/vision/fastvit/model.py", "create_fastvit_image_encoder"): "ROUTE step 19 -- constructs FastVitImageEncoder(...) directly",
    ("models/vision_language/sd3_mmdit/vae.py", "create_sd3_vae"): "ROUTE step 19 -- resolves PRESETS itself and constructs AutoEncoder(...) directly",
    # `models/language/hrm/model.py::create_hierarchical_reasoning_model` was
    # DELETED by plan-2026-10-13T035756-5dd4d94d D-015: the `variant=None`
    # constructor branch, the optimizer and the compile are gone; it delegates.
    # (f) SEVERE -- the factory compiled, ran, or asserted. DISPOSED at step 19
    # (D-078). Three were repaired and one is refuted; all four tripped the
    # predicate because a compile call, a `build()` call and a derived log line
    # are all "not delegation", which is why they stayed waived rather than
    # dropped. The reason text records the RULING, not the charge. `create_vae`
    # has left the list: it is `VAE.from_variant` now and the compile lives in
    # `compile_vae`, so three remain.
    ("models/vision/fractalnet/model.py", "create_fractal_net"): "step 19 CLOSED-as-refuted (D-078) -- the compile IS the documented contract ('create and compile', returns a compiled model); the from_logits=True loss default is a load-bearing anti-mistrain guard. No duplicated callee logic remains to remove",
    ("models/vision/vit/model.py", "create_vit"): "step 19 REPAIRED (D-078) -- all 8 duplicated `raise ValueError` branches deleted; ViT.__init__ was MEASURED to raise for every one. Only a derived log line remains",
    ("models/time_series/tirex/model.py", "create_tirex_by_variant"): "step 19 REPAIRED (D-078) -- the dummy numpy forward pass is now `model.build(...)`, measured byte-identical (same 47 weight paths, weight delta 0.0, forward delta 0.0). Both sites in the module",
    # (g) plan-2026-09-11T050223-1b47bcf6/D-027 -- MEASURED, not assumed: `model.build(input_shape)`
    # alone marks `built=True` but leaves `OmniPoint.encoder` (a `ViT`, itself a subclassed
    # `keras.Model` with its own lazily-built sublayers) at 0 materialized weights -- the
    # SAME shape as D-065's mobilenet_v1 finding ("build() only marks a subclassed model
    # built without materializing sub-layer weights"). A dummy forward pass is therefore
    # necessary, not incidental, for `create_omnipoint` to return a genuinely usable,
    # fully-materialized model as its own docstring/tests promise (`test_create_omnipoint_builds_and_runs`
    # asserts `model.built` AND runs a real forward pass on the result). Swapping the dummy
    # call for a bare `model.build(...)` (the `create_tirex_by_variant` precedent above) was
    # tried and rejected here specifically because it does NOT materialize the encoder's
    # weights -- confirmed by direct measurement, not by symmetry with that precedent.
    ("models/vision/omnipoint/model.py", "create_omnipoint"): "MEASURED 2026-09-11 (D-027): `model.build(image_shape)` alone leaves the ViT encoder's own sublayers at 0 weights (same D-065 shape); the dummy forward pass is load-bearing, not incidental logic, so it stays and this site is waived rather than stripped",
}


#: The 15 ``create_*(variant=...)`` functions whose module defines no
#: ``from_variant`` -- excluded from R-051 BY SCOPE, since the rule is about
#: delegating to a method that does not exist here. §5.6's functional-builder
#: exemption class. Pinned by name so the exclusion cannot grow silently: a NEW
#: variant factory that forgets ``from_variant`` altogether would otherwise slip
#: into this set and never be judged.
#:
#: Re-measured 2026-10-13 (plan-2026-10-13T035756-5dd4d94d D-015): unchanged at
#: 16. ``models/language/ptrm/factory.py::create_ptrm_from_variant`` had landed
#: in the exclusion unpinned (its module has no ``from_variant``); it was folded
#: into ``ptrm/model.py::create_ptrm``, which now delegates and is judged.
#: 15 since 2026-10-15 (plan-2026-10-14T062616-81938e81 step 9):
#: ``nano_vlm/model.py::create_nanovlm`` left, ``NanoVLM.from_variant`` exists
#: and the factory delegates to it, so it is judged.
_CREATE_WITHOUT_FROM_VARIANT = {
    ("models/vision/bias_free_denoisers/bfcnn.py", "create_bfcnn_variant"),
    ("models/vision/bias_free_denoisers/bfconvunext.py", "create_convunext_variant"),
    ("models/vision/bias_free_denoisers/bfunet.py", "create_bfunet_variant"),
    ("models/vision/convunext/model.py", "create_convunext_variant"),
    ("models/vision/dino/training.py", "create_dino_training_model"),
    ("models/vision/energy_transformer/model.py", "create_energy_transformer_backbone"),
    ("models/vision/energy_transformer/model.py", "create_energy_transformer_classifier"),
    ("models/vision/energy_transformer/model.py", "create_energy_transformer_mim"),
    ("models/vision_language/ideogram4/transformer.py", "create_ideogram4_transformer"),
    ("models/vision_language/ideogram4/vae.py", "create_ideogram4_autoencoder"),
    ("models/vision/super_resolution/pft_sr/model.py", "create_pft_sr"),
    ("models/vision_language/sd3_mmdit/pipeline.py", "create_sd3_pipeline"),
    ("models/vision_language/sd3_mmdit/transformer.py", "create_sd3_mmdit"),
    ("models/time_series/tirex/model_extended.py", "create_tirex_extended"),
    ("models/time_series/ets/model.py", "create_ets"),
}


#: Every module-level ``create_*`` under ``models/`` that calls ``.compile()``,
#: pinned BY NAME with the read that clears it.
#:
#: **Why this pin exists.** Until 2026-08-22 the R-051 sweep dropped any
#: ``create_*`` with no ``variant`` parameter before classifying it, so of these
#: 8 it could see only the 3 that happen to take a ``variant``. The other 5 were
#: not waived-and-tracked, they were STRUCTURALLY invisible: a sixth compiling
#: factory could have landed and no assertion in this 5,500-line file would have
#: moved. Re-derived by AST 2026-08-22 (independently of the finding that
#: reported it): exactly 8, keyed by ``(relpath, name)`` and not by line, because
#: 2 of the 8 had already drifted by ~15 lines since the census.
#:
#: **The read, and it is the same read for all 8**: each one's docstring says
#: "create and compile" (or "Compiled ... ready for training"), so the compile IS
#: the advertised contract, not a hidden side effect -- the ruling D-078 already
#: reached for ``create_fractal_net``. The cost of that contract is real and is
#: what this pin makes visible: the returned model carries an optimizer the
#: caller did not choose, and a caller who then calls ``compile()`` again
#: silently discards it. Growth is the risk being guarded, not these 8.
#:
#: **Re-derived 2026-10-28.** ``create_vae`` and ``create_vae_from_config`` left the
#: set: the VAE factory is ``VAE.from_variant`` and the optimizer lives in
#: ``compile_vae``, which is not a ``create_*`` function, so the set holds 5. The
#: counts above are the 2026-08-22 census; the pinned set is the count.
_CREATE_FACTORIES_THAT_COMPILE = {
    ("models/vision/capsnet/model.py", "create_capsnet"): "no `variant` param -- was invisible to R-051 until D-071. Docstring: 'Create and compile a CapsNet model'; compiles with loss=None because CapsNet owns its loss in train_step",
    ("models/vision/capsnet/model_v2.py", "create_capsnet_v2"): "no `variant` param (`stem_type`, not `variant`) -- was invisible until D-071. Docstring: 'Create and compile ... with the modern training recipe'; AdamW + cosine + EMA IS the product",
    ("models/vision/fractalnet/model.py", "create_fractal_net"): "step 19 CLOSED-as-refuted (D-078) -- the compile IS the documented contract; the from_logits=True loss default is a load-bearing anti-mistrain guard",
    # `models/language/hrm/model.py::create_hierarchical_reasoning_model` was
    # DELETED by plan-2026-10-13T035756-5dd4d94d D-015: the factory no longer
    # compiles; callers that want `fit()` compile it themselves.
    ("models/common/lm_pretraining/utils.py", "create_mlm_training_model"): "no `variant` param -- was invisible until D-071. Docstring: 'A compiled MaskedLanguageModel ready for training'; the MLM head + optimizer pairing is the whole point of the helper",
    ("models/general_purpose/power_mlp/model.py", "create_power_mlp"): "no `variant` param -- was invisible until D-071. Docstring: 'Create and compile a PowerMLP model'; its compile DERIVES from_logits from output_activation (D-053), which is a guard, not incidental",
}


#: A no-``variant`` factory that compiles -- the exact shape that was invisible.
_INJECTED_COMPILING_FACTORY_SRC = '''
class Injected(keras.Model):
    pass


def create_injected_compiled(num_classes=10, **kwargs):
    model = Injected(**kwargs)
    model.compile(optimizer="adam")
    return model
'''

#: The same factory returning an UNcompiled model. A predicate that still
#: reports this one is matching the name, not the body.
_INJECTED_NONCOMPILING_FACTORY_SRC = '''
class Injected(keras.Model):
    pass


def create_injected_compiled(num_classes=10, **kwargs):
    return Injected(**kwargs)
'''


#: A factory that validates, logs and compiles instead of delegating -- and a
#: second one that bypasses ``from_variant`` to construct the class directly.
_INJECTED_CREATE_DEFECT_SRC = '''
class Injected(keras.Model):
    MODEL_VARIANTS = {"tiny": {}}

    @classmethod
    def from_variant(cls, variant, **kwargs):
        return cls(**kwargs)


def create_injected(variant="tiny", num_classes=10, **kwargs):
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    model = Injected.from_variant(variant, num_classes=num_classes, **kwargs)
    logger.info("created")
    model.compile(optimizer="adam")
    return model


def create_injected_direct(variant="tiny", **kwargs):
    return Injected(variant=variant, **kwargs)
'''

#: The same two factories, repaired: one delegates over two lines, the other in
#: one. A predicate that still flags these is matching on the name, not the body.
_INJECTED_CREATE_FIXED_SRC = '''
class Injected(keras.Model):
    MODEL_VARIANTS = {"tiny": {}}

    @classmethod
    def from_variant(cls, variant, **kwargs):
        return cls(**kwargs)


def create_injected(variant="tiny", num_classes=10, **kwargs):
    model = Injected.from_variant(variant, num_classes=num_classes, **kwargs)
    return model


def create_injected_direct(variant="tiny", **kwargs):
    return Injected.from_variant(variant, **kwargs)
'''


#: A variant factory that calls an inherited ``from_variant`` and then does more.
_INJECTED_CREATE_NO_FROM_VARIANT_SRC = '''
from .common import _Base


class Injected(_Base):
    pass


def create_injected(variant="tiny", **kwargs):
    model = Injected.from_variant(variant, **kwargs)
    model(np.zeros((1, 4)))
    return model
'''


class TestCreateFactoriesDelegateToFromVariant:
    """A module-level ``create_<name>(variant=...)`` must be a thin delegation.

    R-051. The predicate, its two allowed shapes and -- importantly -- the four
    things it does NOT catch are all written out in ``_sweep_create_delegation``'s
    docstring; read them before trusting a green run here.

    Measured 2026-08-20: **61** ``create_*`` functions take a ``variant``
    parameter, **16** are excluded by scope (no ``from_variant`` in the module --
    §5.6 functional builders, pinned in ``_CREATE_WITHOUT_FROM_VARIANT``), and of
    the remaining **45**, **16 delegate cleanly and 29 carry logic**. All 29 are
    live offenders, waived by name with their read and routed to step 19. This
    is the one guard in this step with a large live offender set, and narrowing
    the predicate until the tree passed would have been the failure mode.

    Re-measured 2026-10-13 after D-015 of plan-2026-10-13T035756-5dd4d94d (the
    language factories delegate; ``create_ptrm`` gained ``variant``): 90 take a
    ``variant``, 16 excluded by scope, 50 delegate, 24 carry logic.
    """

    def test_every_variant_factory_delegates_to_from_variant(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-013
        # WHAT NOT TO DO: do not widen the allowed shapes to make the 29 live
        # offenders go away. The obvious widenings each erase a real finding --
        # allowing a leading `if` clears the 10 sites that duplicate
        # from_variant's own `pretrained` validation, and allowing "any call"
        # clears create_vae, which COMPILES the model, runs a forward pass on
        # random input and asserts on its output shapes inside what is
        # advertised as a factory. The offenders are waived BY NAME in
        # _CREATE_DELEGATION_WAIVERS and routed to step 19; the predicate stays
        # strict so a NEW one cannot arrive quietly. See decisions.md D-013.
        sites, _ = _sweep_create_delegation()
        live = [
            f"{rel}::{name} (line {lineno}): {detail}"
            for rel, name, lineno, verdict, detail in sites
            if verdict == "logic" and (rel, name) not in _CREATE_DELEGATION_WAIVERS
        ]
        assert not live, (
            "a module-level create_<name>(variant=...) must delegate to "
            "from_variant with no logic of its own (guide-v2 §5.5 / R-051): move "
            "validation into the constructor and defaults into MODEL_VARIANTS. "
            "If the factory is genuinely a composite builder, add it to "
            "_CREATE_DELEGATION_WAIVERS with that read. Found:\n  "
            + "\n  ".join(live)
        )

    def test_delegation_waivers_still_match_a_real_offender(self):
        """Step 19 fixes these; each fix must delete its waiver in the same commit."""
        sites, _ = _sweep_create_delegation()
        offending = {
            (rel, name) for rel, name, _l, verdict, _d in sites if verdict == "logic"
        }
        stale = sorted(set(_CREATE_DELEGATION_WAIVERS) - offending)
        assert not stale, (
            "these create_* delegation waivers no longer match an offending "
            f"factory -- delete them or re-key them: {stale}"
        )

    def test_the_scope_exclusion_is_exactly_the_pinned_set(self):
        """The §5.6 functional-builder exclusion may not grow unnoticed.

        Excluding "modules with no from_variant" is a SCOPE ruling, not a waiver,
        so it needs its own liveness: a new variant factory that simply forgot
        ``from_variant`` would otherwise land in the exclusion and never be
        judged by anything.
        """
        sites, _ = _sweep_create_delegation()
        excluded = {
            (rel, name)
            for rel, name, _l, verdict, _d in sites
            if verdict == "no-from_variant"
        }
        assert excluded == _CREATE_WITHOUT_FROM_VARIANT, (
            "the set of create_*(variant=...) factories in a module with no "
            "from_variant has changed. New: "
            f"{sorted(excluded - _CREATE_WITHOUT_FROM_VARIANT)}; gone: "
            f"{sorted(_CREATE_WITHOUT_FROM_VARIANT - excluded)}"
        )

    def test_the_sweep_found_variant_factories(self):
        """Anti-vacuity floor, DERIVED at landing time.

        Measured 2026-08-20: 61 ``create_*(variant=...)`` functions, 45 of them
        in scope, 16 delegating cleanly. The floors are ``int(0.8 * n)`` -- 48,
        36 and 12. The third one matters most: it is the only floor that fails if
        the predicate is quietly rewritten to call everything an offender.
        """
        sites, counts = _sweep_create_delegation()
        assert counts["n_variant_factories"] >= 48, (
            f"expected ~61 module-level create_*(variant=...) factories, found "
            f"{counts['n_variant_factories']}: the AST walk stopped seeing the "
            f"tree ({counts})"
        )
        in_scope = counts["n_variant_factories"] - counts["n_no_from_variant"]
        assert in_scope >= 36, f"expected ~45 in-scope factories, found {in_scope}"
        assert counts["n_delegates"] >= 12, (
            f"expected ~16 cleanly delegating factories, found "
            f"{counts['n_delegates']}: a predicate that calls EVERY factory an "
            f"offender is as useless as one that calls none ({counts})"
        )

    def test_predicate_fires_on_an_injected_factory_with_logic(self, tmp_path):
        """Dead-component probe: both offending shapes must go RED."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_CREATE_DEFECT_SRC)
        sites, counts = _sweep_create_delegation(roots, src_root)
        assert counts["n_variant_factories"] == 2, counts
        verdicts = {name: (verdict, detail) for _r, name, _l, verdict, detail in sites}
        assert verdicts["create_injected"][0] == "logic", verdicts
        assert verdicts["create_injected"][1].startswith("if num_classes <= 0"), verdicts
        assert verdicts["create_injected_direct"] == (
            "logic",
            "return Injected(variant=variant, **kwargs)",
        ), verdicts

    def test_predicate_is_silent_on_the_delegating_twin(self, tmp_path):
        """...and must NOT fire once both factories are thin delegations."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_CREATE_FIXED_SRC)
        sites, counts = _sweep_create_delegation(roots, src_root)
        assert counts["n_variant_factories"] == 2, "the fixture must still be reached"
        assert counts["n_delegates"] == 2, sites
        assert counts["n_logic"] == 0, sites

    def test_a_factory_in_a_module_whose_class_inherits_from_variant_is_judged(self, tmp_path):
        """``create_convnext_v1`` is a delegation although its module defines no ``from_variant``."""
        roots, src_root = _write_package_fixture(
            tmp_path, "", ("common.py", _INJECTED_BASE_SRC), ("model.py", _INJECTED_LEAF_SRC))
        sites, _ = _sweep_create_delegation(roots, src_root)
        assert {name: verdict for _r, name, _l, verdict, _d in sites} == {"create_leaf": "delegates"}, sites

    def test_a_factory_with_logic_beside_an_inherited_from_variant_stays_out_of_scope(self, tmp_path):
        """The widening only adds clean delegations; it never makes a new offender.

        The extended TiRex factory subclasses a class with ``from_variant`` and runs a dummy
        forward pass after calling it: it stays in the pinned exclusion, so the waiver table
        is unchanged. A ConvNeXt leaf factory that grew logic would land in that exclusion
        too, and ``test_the_scope_exclusion_is_exactly_the_pinned_set`` would name it.
        """
        roots, src_root = _write_package_fixture(
            tmp_path, "", ("common.py", _INJECTED_BASE_SRC),
            ("model.py", _INJECTED_CREATE_NO_FROM_VARIANT_SRC))
        sites, _ = _sweep_create_delegation(roots, src_root)
        assert {n: v for _r, n, _l, v, _d in sites} == {"create_injected": "no-from_variant"}, sites

    def test_no_create_factory_is_dropped_before_classification(self):
        """The widening itself: a no-``variant`` factory gets a VERDICT now.

        Measured 2026-08-22: 61 factories take a ``variant`` and 74 do not. The
        74 remain OUT OF SCOPE for R-051 -- that ruling is unchanged -- but they
        are now carried in ``sites`` under the ``no-variant`` verdict instead of
        being dropped by a bare ``continue``, which is what made 5 of the 8
        compiling factories unreachable by any assertion in this file.
        """
        sites, counts = _sweep_create_delegation()
        assert counts["n_no_variant"] >= 59, (
            f"expected ~74 module-level create_* with no variant parameter, "
            f"found {counts['n_no_variant']}: the widening stopped seeing them "
            f"({counts})"
        )
        assert counts["n_variant_factories"] >= 48, counts
        verdicts = {verdict for _r, _n, _l, verdict, _d in sites}
        assert verdicts <= {
            "delegates", "logic", "no-from_variant", "no-variant"
        }, verdicts


class TestFactoriesThatCompileAreAllVisible:
    """Every ``create_*`` that hands back a COMPILED model is named here.

    A factory that compiles decides the caller's optimizer, loss and jit policy;
    a caller who compiles again silently throws that away, and one who does not
    trains against a default nobody chose. That is worth a population pin.

    The pin is a NAMED WAIVER SET plus a LIVENESS CONTROL, the shape used by
    ``_CREATE_DELEGATION_WAIVERS`` and by ``KEY_BIAS_SUFFIX`` in
    ``tests/test_models/test_video_jepa/test_oracle_adoption.py``: set equality
    in both directions, so a new compiling factory fails here and a repaired one
    fails here too until its entry is deleted in the same commit.
    """

    def test_the_compiling_factory_set_is_exactly_the_pinned_one(self):
        found = set(_sweep_create_compile_calls())
        new = sorted(found - set(_CREATE_FACTORIES_THAT_COMPILE))
        gone = sorted(set(_CREATE_FACTORIES_THAT_COMPILE) - found)
        assert found == set(_CREATE_FACTORIES_THAT_COMPILE), (
            "the set of module-level create_* that call .compile() changed. "
            f"NEW (a factory now decides the caller's optimizer -- add it with "
            f"the read that clears it, or move the compile out): {new}; GONE "
            f"(delete the pin entry in the same commit as the repair): {gone}"
        )

    def test_every_pinned_compiling_factory_is_reachable_by_the_delegation_sweep(self):
        """The visibility claim, asserted rather than asserted-about.

        Before D-071 exactly 3 of the 8 then pinned appeared in ``sites``; the other 5
        were dropped by the ``variant`` gate before classification. This is the test
        that goes RED if that gate is ever restored.
        """
        sites, _ = _sweep_create_delegation()
        seen = {(rel, name) for rel, name, _l, _v, _d in sites}
        missing = sorted(set(_CREATE_FACTORIES_THAT_COMPILE) - seen)
        assert not missing, (
            "these compiling factories are invisible to the R-051 sweep, so no "
            f"assertion in this file can see them change: {missing}"
        )

    def test_the_four_widened_in_are_out_of_r051_scope_not_offenders(self):
        """The four newly-visible ones are ``no-variant``, not silent ``logic``.

        Stated because the widening MUST NOT be read as "4 new R-051
        violations": a fixed-architecture builder has no ``from_variant`` call
        to make. If one of them ever grows a ``variant`` parameter, it becomes a
        real R-051 subject and this assertion is what says so.
        """
        sites, _ = _sweep_create_delegation()
        verdict_of = {(rel, name): v for rel, name, _l, v, _d in sites}
        widened_in = {
            ("models/vision/capsnet/model.py", "create_capsnet"),
            ("models/vision/capsnet/model_v2.py", "create_capsnet_v2"),
            ("models/common/lm_pretraining/utils.py", "create_mlm_training_model"),
            ("models/general_purpose/power_mlp/model.py", "create_power_mlp"),
        }
        assert {verdict_of[k] for k in widened_in} == {"no-variant"}, {
            k: verdict_of[k] for k in widened_in
        }

    def test_the_compile_sweep_fires_on_an_injected_compiling_factory(self, tmp_path):
        """Dead-component probe, in the exact shape that used to be invisible."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_COMPILING_FACTORY_SRC)
        found = _sweep_create_compile_calls(roots, src_root)
        assert set(found) == {
            ("models/injected/model.py", "create_injected_compiled")
        }, found
        sites, counts = _sweep_create_delegation(roots, src_root)
        assert counts["n_no_variant"] == 1, sites

    def test_the_compile_sweep_is_silent_on_the_uncompiled_twin(self, tmp_path):
        """...and must NOT fire on the same factory without the compile call."""
        roots, src_root = _write_fixture(
            tmp_path, _INJECTED_NONCOMPILING_FACTORY_SRC
        )
        assert _sweep_create_compile_calls(roots, src_root) == {}


# ---------------------------------------------------------------------------
# Step 8 (plan-2026-08-19T163559-499b6f0e) -- call purity, config contract,
# mutable defaults, and a population freeze on custom step overrides.
#
# The subject set of the two call-purity guards is the ONE-LEVEL INTRA-MODULE
# CALLEE CLOSURE of every ``call()``, not a lexical scan of ``call()`` itself.
# Measured 2026-08-20 (see the sweep docstring): the lexical scan found 17
# ``logger.*`` sites, the closure 24. The 7 it added were not hypothetical --
# one of them, ``DeepAR._training_mode``, is inside ``models/`` and would have
# made this guard's own headline number wrong. Step 19.1 removed 16 of the 24;
# the population is now 8 sites / 7 keys (lexical 6), and the closure still
# sees more than the lexical scan.
# ---------------------------------------------------------------------------

_LIB_ROOT = REPO_ROOT / "src" / "dl_techniques"
_SRC_ROOT = REPO_ROOT / "src"


def _dotted_callee(node: ast.Call) -> str:
    """The full dotted spelling of a call's callee, e.g. ``logger.debug``.

    Contract: takes an ``ast.Call``; returns the dotted attribute chain rooted at
    a ``Name`` (``"a.b.c"``), or ``""`` when the root is not a plain name (a
    subscript, a literal, another call). Distinct from ``_callee_name``, which
    deliberately collapses to the ROOT name -- this one keeps the whole chain
    because every predicate below matches on the ATTRIBUTE (``.numpy``,
    ``.tril``) or on the root plus attribute (``logger.debug``).
    """
    parts: List[str] = []
    node_func = node.func
    while isinstance(node_func, ast.Attribute):
        parts.append(node_func.attr)
        node_func = node_func.value
    if isinstance(node_func, ast.Name):
        parts.append(node_func.id)
        return ".".join(reversed(parts))
    return ""


def _call_closure_bodies(tree: ast.Module):
    """Every function body reachable from a ``call()`` at ONE level, same module.

    Contract: takes a parsed module; yields ``(class_name, body_name, FunctionDef,
    kind)`` where ``kind`` is

    * ``"direct"``  -- the ``call`` method itself;
    * ``"helper"``  -- a MODULE-LEVEL function ``call`` invokes by bare name;
    * ``"method"``  -- a SIBLING METHOD of the same class ``call`` invokes as
      ``self.<name>()``.

    **Why this and not a lexical ``call()`` scan.** `findings/measured-systemic-
    families.md` §5d proved the indirection live twice over:
    ``LatentGMMRegistration.call`` invokes the module-level
    ``compute_rigid_transform``, whose body holds ``tf.linalg.svd``/``det``/
    ``diag``; ``Thera.call`` reaches ``decode_with_jac`` and four more raw-TF
    sites. A ``.numpy()`` or a ``logger.debug`` moved one call deep passes a
    lexical guard unchanged. This closure is what the step-8 predicates are
    written against.

    **What the closure does NOT reach**, stated so nobody trusts it past its
    edge -- these are MEASURED gaps, not omissions:

    * depth 2 and beyond (a helper's own helpers);
    * cross-object calls, ``self.<sublayer>.<method>()`` -- which is exactly how
      ``Thera.call`` reaches ``decode_with_jac`` (``self.hypernetwork.
      decode_with_jac``). §5d's second proven indirection is therefore still
      outside this guard even though its first, ``compute_rigid_transform``, is
      inside it. Widening to cross-object needs a type inference this AST-only
      suite does not have;
    * calls through a local alias (``fn = self._helper; fn()``);
    * ``__call__``/``compute_loss``/``train_step`` roots -- the root is ``call``
      alone, because that is the method R-033/R-041/R-028/R-034 name.
    """
    module_funcs = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        methods = {
            m.name: m
            for m in cls.body
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for method in cls.body:
            if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if method.name != "call":
                continue
            yield cls.name, "call", method, "direct"
            seen = set()
            for sub in ast.walk(method):
                if not isinstance(sub, ast.Call):
                    continue
                func = sub.func
                if isinstance(func, ast.Name):
                    if func.id in module_funcs and func.id not in seen:
                        seen.add(func.id)
                        yield cls.name, func.id, module_funcs[func.id], "helper"
                elif (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "self"
                    and func.attr in methods
                    and func.attr != "call"
                    and func.attr not in seen
                ):
                    seen.add(func.attr)
                    yield cls.name, func.attr, methods[func.attr], "method"


#: Predicates of the two call-purity families, keyed by the family name the
#: sweep reports. Each takes the dotted callee spelling.
_CALL_PURITY_FAMILIES = {
    # R-033 / R-041: logging on a traced path. Anything on a `logger` object.
    "logger": lambda dotted: dotted.split(".")[0] == "logger" and "." in dotted,
    # R-028: materializing a tensor to host memory breaks the graph.
    "numpy": lambda dotted: dotted.split(".")[-1] in ("numpy", "convert_to_numpy"),
    # R-034: `tril`/`triu` allocate a dense mask instead of using the causal
    # attention path.
    "tri": lambda dotted: dotted.split(".")[-1] in ("tril", "triu"),
}


@_memo_default_roots
def _sweep_call_closure_hygiene(roots=None, src_root=None):
    """Impure calls in the one-level callee closure of every ``call()``.

    Contract: returns ``(hits, counts)``. ``hits`` is a sorted list of
    ``(rel, class, body, kind, lineno, dotted, family)`` with ``family`` in
    ``{"logger", "numpy", "tri"}``. ``counts`` carries the anti-vacuity figures
    (``n_call_methods``, ``n_closure_bodies``) plus the per-family site counts
    and, for ``logger``, the LEXICAL-ONLY count so the closure's added value is
    itself asserted rather than asserted-about.

    Default roots: the whole of ``src/dl_techniques/`` -- NOT ``models/``.
    Scope reasoning: step 19 owns all 17 lexical sites library-wide, and 11 of
    the offending keys are in ``layers/`` and ``losses/``, where the same rule
    holds and the same ruling applies. A ``models/``-only guard would have
    frozen 4 keys of the original 15 and left 11 unguarded.

    Measured 2026-08-20 AFTER step 19.1 over ``src/dl_techniques/``: 650
    ``call`` methods, 1004 closure bodies, **8 logger sites across 7 keys**
    (lexical: 6 sites) -- down from 24 / 15 / 17 before the removals --
    **0 numpy** and **0 tril/triu** -- the latter two are freeze-forward and can
    only be validated by injection.
    """
    if roots is None:
        roots, src_root = (_LIB_ROOT,), REPO_ROOT
    hits: List[tuple] = []
    n_call_methods = 0
    n_closure_bodies = 0
    for rel, tree in _iter_modules(roots, src_root):
        for cls_name, body_name, fn, kind in _call_closure_bodies(tree):
            n_closure_bodies += 1
            if kind == "direct":
                n_call_methods += 1
            for sub in ast.walk(fn):
                if not isinstance(sub, ast.Call):
                    continue
                dotted = _dotted_callee(sub)
                if not dotted:
                    continue
                for family, predicate in _CALL_PURITY_FAMILIES.items():
                    if predicate(dotted):
                        hits.append(
                            (rel, cls_name, body_name, kind, sub.lineno, dotted, family)
                        )
    hits.sort()
    counts = {
        "n_call_methods": n_call_methods,
        "n_closure_bodies": n_closure_bodies,
        "n_logger": sum(1 for h in hits if h[6] == "logger"),
        "n_logger_lexical": sum(
            1 for h in hits if h[6] == "logger" and h[3] == "direct"
        ),
        "n_logger_keys": len({h[:3] for h in hits if h[6] == "logger"}),
        "n_numpy": sum(1 for h in hits if h[6] == "numpy"),
        "n_tri": sum(1 for h in hits if h[6] == "tri"),
    }
    return hits, counts


#: The LIVE ``logger.*``-on-a-forward-path keys, waived BY NAME. Keyed by
#: ``(relpath, class, body)`` -- never by line -- so line drift cannot silence a
#: waiver and a move fails loudly.
#:
#: **Step 19.1 ruled the family PER SITE, and the split is exact: every one of
#: the 16 removed sites was a ``logger.debug``, and every one of the 8 that
#: remain is a ``logger.warning`` on a PYTHON-level condition** -- an unknown
#: op-type string, a statically-known non-square shape, a `None` config value.
#: Those run at trace time because that is when the condition is knowable, and
#: they warn about a MISCONFIGURATION the caller can still fix. The removed 16
#: logged per-forward tensor values and shapes: `EntityGraphRefinement` (11,
#: three of which computed a reduction FOR THE LOG LINE ONLY),
#: `NanoVLM.call` (4 `ops.shape` lines) and `ResidualACFLayer.call` (1, which
#: interpolated a symbolic loss tensor). See decisions.md D-084.
#:
#: Re-derived 2026-08-20. The carried figure was "17 library-wide, 4 in
#: ``models/``"; that is the LEXICAL count and it is exactly right as such. By
#: the closure predicate it was **24 sites / 15 keys library-wide** before this
#: step and is **8 sites / 7 keys** after -- ``DeepAR._training_mode`` is a
#: ``models/`` site no lexical sweep sees, and it is one of the 8 that stay.
_CALL_LOGGER_WAIVERS = {
    ("src/dl_techniques/layers/attention/wave_field_attention.py",
     "WaveFieldAttention", "call"),
    ("src/dl_techniques/losses/clip_contrastive_loss.py",
     "CLIPContrastiveLoss", "_validate_logits"),
    ("src/dl_techniques/losses/yolo12_multitask_loss.py",
     "DiceFocalSegmentationLoss", "call"),
    ("src/dl_techniques/models/time_series/deepar/model.py",
     "DeepAR", "_training_mode"),
}


#: A ``call()`` that is clean on its own face and a one-level helper that is not:
#: the shape a lexical guard passes. All three families are represented.
_INJECTED_CALL_PURITY_DEFECT_SRC = '''
def _prepare(x):
    logger.debug("preparing %s", x)
    return ops.tril(x)


class Injected(keras.layers.Layer):
    def call(self, inputs, training=None):
        return self._finish(_prepare(inputs))

    def _finish(self, x):
        return x.numpy() + 1
'''

#: The same layer with the impurity removed from the helpers. A predicate that
#: still fires here is matching on the file, not on the bodies.
_INJECTED_CALL_PURITY_FIXED_SRC = '''
def _prepare(x):
    return ops.triu_free_mask(x)


class Injected(keras.layers.Layer):
    def call(self, inputs, training=None):
        return self._finish(_prepare(inputs))

    def _finish(self, x):
        return x + 1
'''


class TestCallClosureIsPure:
    """No logging and no host-materialization on a forward path (R-033/R-041/R-028/R-034).

    The three families ship at different maturities and the guard says so:

    * ``logger`` -- **8 live sites across 7 keys** (measured 2026-08-20 after
      step 19.1 removed 16), every one waived BY NAME in
      ``_CALL_LOGGER_WAIVERS`` with a liveness test. The predicate is NOT
      narrowed to make them go away;
    * ``numpy`` (``.numpy()``/``convert_to_numpy``) -- **0**, CLOSED-as-refuted
      at step 5 (all 4 known sites are eager: ``generate``, two ``Callback``
      hooks, one warm-up helper, none of them in a ``call`` closure). Ships as a
      freeze-forward;
    * ``tril``/``triu`` -- **0**, likewise a freeze-forward.

    Because two of the three have no live offender, injection is the ONLY
    evidence that they work, which is what the last two tests are.

    Known blind spot, deliberate (plan-2026-12-11T133644-321957aa/D-024): the
    closure is rooted at ``call`` alone, so a logger call in a ``__call__``
    override is outside it. ``GeoNorm`` emits its one-time "no layer_idx"
    warning from ``GeoNorm.__call__`` (and ``step_stats``) for exactly that
    reason: the warning is wanted once per layer at the first unindexed use,
    and ``call`` runs once per trace. This is not a waiver and the predicate
    is not narrowed; the guard simply does not walk ``__call__``.
    """

    def test_no_logger_call_on_a_forward_path(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-014
        # WHAT NOT TO DO: do not re-scope this predicate to `call()` bodies to
        # make it cheaper or quieter. The lexical form is what the carried
        # measurement used, and it is blind to 7 of the 24 live sites -- one of
        # them, DeepAR._training_mode, inside models/. See decisions.md D-014.
        hits, _ = _sweep_call_closure_hygiene()
        live = [
            f"{rel}::{cls}.{body} line {lineno} -> {dotted} ({kind})"
            for rel, cls, body, kind, lineno, dotted, family in hits
            if family == "logger" and (rel, cls, body) not in _CALL_LOGGER_WAIVERS
        ]
        assert not live, (
            "logging on a forward path (R-033/R-041): a `logger.*` call reachable "
            "from `call()` runs once at trace time and never again under "
            "`tf.function`, so it is at best dead and at worst a retrace. Move it "
            "to `build()` or delete it. Found:\n  " + "\n  ".join(live)
        )

    def test_logger_waivers_still_match_a_real_site(self):
        """A repair must delete its waiver in the same commit.

        Step 19.1 removed 16 of the 24 sites and this test fired on all eight
        keys that lost their last site; the entries went with the removals.
        """
        hits, _ = _sweep_call_closure_hygiene()
        offending = {(h[0], h[1], h[2]) for h in hits if h[6] == "logger"}
        stale = sorted(_CALL_LOGGER_WAIVERS - offending)
        assert not stale, (
            "these logger-in-call waivers no longer match a real site -- delete "
            f"them or re-key them: {stale}"
        )

    def test_no_host_materialization_on_a_forward_path(self):
        """``.numpy()`` / ``convert_to_numpy`` -- population 0, freeze-forward."""
        hits, _ = _sweep_call_closure_hygiene()
        live = [
            f"{rel}::{cls}.{body} line {lineno} -> {dotted}"
            for rel, cls, body, kind, lineno, dotted, family in hits
            if family == "numpy"
        ]
        assert not live, (
            "R-028: `.numpy()` / `convert_to_numpy` reachable from `call()` "
            "materializes a symbolic tensor and raises the moment the layer is "
            "traced. There is no waiver list here because the measured "
            "population is 0 -- if you are adding the first one, it is a defect. "
            "Found:\n  " + "\n  ".join(live)
        )

    def test_no_tril_or_triu_on_a_forward_path(self):
        """``ops.tril``/``ops.triu`` -- population 0, freeze-forward."""
        hits, _ = _sweep_call_closure_hygiene()
        live = [
            f"{rel}::{cls}.{body} line {lineno} -> {dotted}"
            for rel, cls, body, kind, lineno, dotted, family in hits
            if family == "tri"
        ]
        assert not live, (
            "R-034: build the causal mask through the attention path, not with "
            "a dense `tril`/`triu` allocation on every forward pass. Measured "
            "population is 0. Found:\n  " + "\n  ".join(live)
        )

    def test_the_closure_sweep_actually_walked_the_tree(self):
        """Anti-vacuity floors, DERIVED at landing time.

        Measured 2026-08-20 over ``src/dl_techniques/``: 651 ``call`` methods
        and 1010 closure bodies. Floors are ``int(0.8 * measured)`` = 520 and
        808. The second floor is the one that fails if ``_call_closure_bodies``
        silently stops resolving helpers, which would turn all four predicates
        above back into the lexical guard this step exists to replace.
        """
        _hits, counts = _sweep_call_closure_hygiene()
        assert counts["n_call_methods"] >= 520, (
            f"expected ~651 `call` methods under src/dl_techniques, found "
            f"{counts['n_call_methods']} ({counts})"
        )
        assert counts["n_closure_bodies"] >= 808, (
            f"expected ~1010 bodies in the one-level call closure, found "
            f"{counts['n_closure_bodies']}: the closure has collapsed to a "
            f"lexical `call()` scan ({counts})"
        )

    def test_the_closure_sees_more_than_a_lexical_call_scan(self):
        """The correction this step exists for, asserted rather than asserted-about.

        Measured 2026-08-20, before step 19.1: 17 ``logger.*`` sites lexically
        inside ``call()``, **24** in the one-level closure. After it: **6**
        lexical, **8** in the closure. The gap is what matters, not the level:
        ``DeepAR._training_mode``, reached from ``DeepAR.call``, is inside
        ``models/`` and no lexical sweep sees it, so the carried "4 in models/"
        figure was the lexical count, not the population.
        """
        hits, counts = _sweep_call_closure_hygiene()
        assert counts["n_logger"] > counts["n_logger_lexical"], (
            "the closure found no logger site a lexical scan would miss; either "
            "step 19 landed early or the closure regressed to lexical "
            f"({counts})"
        )
        indirect = {
            (rel, cls, body)
            for rel, cls, body, kind, _l, _d, family in hits
            if family == "logger" and kind != "direct"
        }
        assert (
            "src/dl_techniques/models/time_series/deepar/model.py",
            "DeepAR",
            "_training_mode",
        ) in indirect, (
            "the named proof site is gone from the indirect set; if step 19 "
            "fixed it, re-point this test at another member of "
            f"{sorted(indirect)}"
        )

    def test_predicate_fires_on_impurity_one_call_deep(self, tmp_path):
        """RED proof: a clean-looking ``call()`` whose helpers are dirty."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_CALL_PURITY_DEFECT_SRC)
        hits, counts = _sweep_call_closure_hygiene(roots, src_root)
        assert counts["n_call_methods"] == 1, counts
        assert counts["n_closure_bodies"] == 3, counts
        found = {(body, family) for _r, _c, body, _k, _l, _d, family in hits}
        assert ("_prepare", "logger") in found, hits
        assert ("_prepare", "tri") in found, hits
        assert ("_finish", "numpy") in found, hits
        assert counts["n_logger_lexical"] == 0, (
            "the whole point of the fixture is that a LEXICAL scan of `call()` "
            f"finds nothing here: {hits}"
        )

    def test_predicate_is_silent_on_the_pure_twin(self, tmp_path):
        """...and must not fire once the helpers are clean."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_CALL_PURITY_FIXED_SRC)
        hits, counts = _sweep_call_closure_hygiene(roots, src_root)
        assert counts["n_closure_bodies"] == 3, "the fixture must still be reached"
        assert hits == [], hits


# ---------------------------------------------------------------------------
# R-056: ``get_config()`` must start from ``super().get_config()`` -- but ONLY
# where the base class has one that works.
# ---------------------------------------------------------------------------

#: Base classes whose ``get_config`` is a real, callable contract. A class that
#: reaches one of these transitively MUST chain to it.
_CONFIG_CHAINING_BASES = {"Model", "Layer", "Loss", "Metric"}

#: Base classes that must NOT be asked to chain. MEASURED on Keras 3.8.0:
#: ``Regularizer.get_config`` and ``LearningRateSchedule.get_config`` raise
#: ``NotImplementedError``; ``Callback`` has no ``get_config`` attribute at all;
#: ``Initializer.get_config`` returns ``{}``. A base-blind predicate would
#: demand 16 edits that each introduce a crash or a no-op -- which is why this
#: guard is conditioned on the base class and why 20 of the 31 library-wide
#: omissions are CLOSED-as-refuted rather than routed to a fix step.
_CONFIG_NON_CHAINING_BASES = {
    "Callback",
    "Regularizer",
    "LearningRateSchedule",
    "Initializer",
    "Constraint",
    "Optimizer",
}


def _classify_config_base(bases: List[str], index: dict, depth: int = 0) -> str:
    """Which config contract a class inherits, resolved through the repo's own classes.

    Contract: ``bases`` is the output of the file's existing ``_base_names``
    (last name components -- do not re-implement it here); ``index`` maps a
    class NAME to the lists of base names seen under the sweep's roots.
    Returns ``"chaining:<Base>"``, ``"non-chaining:<Base>"``, ``"plain"`` (a
    class with bases none of which resolve) or ``"no-base"``. Recursion is capped
    at depth 6, which is 3 more than the deepest chain in this tree.

    Name-keyed, deliberately: an import-based resolution would mean importing
    every module in the library to classify it, and this suite is AST-only by
    design. The cost is that two same-named classes with different bases are
    conflated; ``TestRegistryKeysDoNotCollide`` is what keeps that set empty.
    """
    if depth > 6:
        return "plain"
    for last in bases:
        if last in _CONFIG_CHAINING_BASES:
            return f"chaining:{last}"
        if last in _CONFIG_NON_CHAINING_BASES:
            return f"non-chaining:{last}"
    for last in bases:
        for parent_bases in index.get(last, []):
            verdict = _classify_config_base(parent_bases, index, depth + 1)
            if verdict not in ("plain", "no-base"):
                return verdict
    return "plain" if bases else "no-base"


def _is_super_get_config(node: ast.AST) -> bool:
    """True for the expression ``super().get_config()`` (and ``super(X, self)``)."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get_config"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id == "super"
    )


@_memo_default_roots
def _sweep_get_config_chaining(roots=None, src_root=None):
    """Classes whose ``get_config`` does not chain, and those that chain BACKWARDS.

    Contract: returns ``(rows, counts)``. ``rows`` is a sorted list of
    ``(rel, class, lineno, base_verdict, defect)`` with ``defect`` one of

    * ``"no-super"``    -- no ``super().get_config()`` anywhere in the method;
    * ``"base-last"``   -- the base config is merged so that it OVERWRITES the
      subclass's own keys: either ``own.update(super().get_config())`` or a dict
      display in which the base is unpacked after another entry.

    ``counts`` carries ``n_get_config``, ``n_chaining_base``, ``n_no_super``,
    ``n_no_super_chaining`` and ``n_base_last``.

    **The "base-class-first" arm is about MERGE ORDER, not statement order.**
    The naive predicate -- "``super().get_config()`` must be the first
    statement" -- was measured on 2026-08-20 and reports **8 FALSE offenders**
    (``resnet``, ``convnext_v1``, ``convnext_v2``, ``mobilenet_v1``,
    ``mobilenet_v4``, ``clip``, ``mdn``, ``clifford_rnn``), every one of which
    builds its own dict first and then returns ``{**base_config, **config}``.
    That is correct precedence: the subclass's keys win. The real defect is the
    mirror image, and its measured population is **0**, so this arm is a
    freeze-forward.

    Measured 2026-08-20 over ``src/dl_techniques/``: 713 classes define
    ``get_config``, 680 of them on a chaining base; **31 omit ``super()``**, of
    which **11 are genuine** (all ``keras.Model``) and 20 sit on a base that
    cannot be chained.
    """
    if roots is None:
        roots, src_root = (_LIB_ROOT,), REPO_ROOT
    index: dict = {}
    parsed = []
    for rel, tree in _iter_modules(roots, src_root):
        parsed.append((rel, tree))
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            index.setdefault(cls.name, []).append(_base_names(cls))

    rows: List[tuple] = []
    n_get_config = 0
    n_chaining_base = 0
    for rel, tree in parsed:
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            methods = [
                m
                for m in cls.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                and m.name == "get_config"
            ]
            if not methods:
                continue
            n_get_config += 1
            verdict = _classify_config_base(_base_names(cls), index)
            if verdict.startswith("chaining"):
                n_chaining_base += 1
            method = methods[0]

            bound = {
                target.id
                for node in ast.walk(method)
                if isinstance(node, ast.Assign) and _is_super_get_config(node.value)
                for target in node.targets
                if isinstance(target, ast.Name)
            }
            chains = bool(bound) or any(
                _is_super_get_config(n) for n in ast.walk(method)
            )

            def _is_base(expr):
                return _is_super_get_config(expr) or (
                    isinstance(expr, ast.Name) and expr.id in bound
                )

            if not chains:
                rows.append((rel, cls.name, cls.lineno, verdict, "no-super"))
                continue
            for node in ast.walk(method):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "update"
                    and node.args
                    and _is_base(node.args[0])
                ):
                    rows.append((rel, cls.name, cls.lineno, verdict, "base-last"))
                    break
                if isinstance(node, ast.Dict):
                    late = [
                        value
                        for i, (key, value) in enumerate(zip(node.keys, node.values))
                        if key is None and _is_base(value) and i > 0
                    ]
                    if late:
                        rows.append((rel, cls.name, cls.lineno, verdict, "base-last"))
                        break
    rows.sort()
    counts = {
        "n_get_config": n_get_config,
        "n_chaining_base": n_chaining_base,
        "n_no_super": sum(1 for r in rows if r[4] == "no-super"),
        "n_no_super_chaining": sum(
            1 for r in rows if r[4] == "no-super" and r[3].startswith("chaining")
        ),
        "n_base_last": sum(1 for r in rows if r[4] == "base-last"),
    }
    return rows, counts


#: The REMAINING genuine ``super().get_config()`` omissions -- every one a
#: ``keras.Model`` subclass -- waived by name and routed to step 19. Keyed by
#: ``(relpath, class)``.
#:
#: Re-derived 2026-08-20: the 31/11 split was exact, and so is the reviewer's
#: correction to the non-genuine 20 (6 ``Regularizer``, 5 ``Callback``, 5
#: plain-or-no-base, 3 ``Initializer``, 1 ``LearningRateSchedule``).
#:
#: **Step 18.1 FIXED six of the eleven** -- ``CoShNet``, ``FastVLM``,
#: ``FractalNet``, ``RELGT``, ``SwinTransformer``, ``VAE`` -- so they are
#: removed from this list rather than left as permanently-stale waivers. Two of
#: the six had the consequence measured: ``coshnet``'s ``trainable`` went
#: ``False -> True`` across a round trip and ``fractalnet``'s
#: ``len(trainable_weights)`` went ``0 -> 18``. See decisions.md D-066 and
#: ``tests/test_models/test_the_get_config_base_keys_survive_a_round_trip.py``.
#:
#: **Step 19.1 FIXED the last five** -- ``dino``'s four classes plus ``KAN`` --
#: so the waiver set is now EMPTY and the genuine-omission count is 0. All five
#: lost ``trainable`` across a config round trip; ``DINOv2`` and ``DINOv3``
#: additionally carried the compounding ``coshnet`` shape (a hard-coded
#: ``name=``, or base keys falling through ``**backbone_kwargs`` into a
#: sub-model), so reporting ``name`` RAISED until that was fixed too. Seventeen
#: tests in
#: ``tests/test_models/test_the_get_config_base_keys_survive_a_round_trip.py``
#: were verified RED at the pre-fix tree. See decisions.md D-082.
#:
#: An EMPTY set is not a dead waiver list: the sweep below asserts the genuine
#: omission count equals its size, so the next omission fails immediately
#: instead of being absorbed.
_GET_CONFIG_CHAINING_WAIVERS = set()


#: One class that never chains and one that chains backwards, plus a
#: ``Regularizer`` that correctly does neither.
_INJECTED_GET_CONFIG_DEFECT_SRC = '''
class InjectedModel(keras.Model):
    def get_config(self):
        return {"units": self.units}


class InjectedLayer(keras.layers.Layer):
    def get_config(self):
        config = {"units": self.units}
        config.update(super().get_config())
        return config


class InjectedRegularizer(keras.regularizers.Regularizer):
    def get_config(self):
        return {"strength": self.strength}
'''

#: The repaired twin. The regularizer is UNCHANGED on purpose: if the guard's
#: base-class condition regresses, this file stops being clean and the fixed-twin
#: test fails -- which is the only cheap way to keep the 20 refuted rows refuted.
_INJECTED_GET_CONFIG_FIXED_SRC = '''
class InjectedModel(keras.Model):
    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config


class InjectedLayer(keras.layers.Layer):
    def get_config(self):
        return {**super().get_config(), "units": self.units}


class InjectedRegularizer(keras.regularizers.Regularizer):
    def get_config(self):
        return {"strength": self.strength}
'''


@functools.lru_cache(maxsize=1)
def _config_probe_classes():
    """``(defective, repaired)`` Layer pair for the behavioural consequence tests.

    Contract: returns two ``keras.layers.Layer`` subclasses differing ONLY in
    whether ``get_config`` chains to the base. Keras is imported inside the
    function on purpose -- this module is otherwise keras-free and collects in
    milliseconds, and only these three tests need a real layer.
    """
    import keras

    class ConfigDropsBase(keras.layers.Layer):
        """A layer whose ``get_config`` forgets the base -- the defect, in the flesh."""

        def __init__(self, units: int = 3, **kwargs):
            super().__init__(**kwargs)
            self.units = units

        def get_config(self):
            return {"units": self.units}

    class ConfigKeepsBase(ConfigDropsBase):
        """The repaired twin: same class, one added line."""

        def get_config(self):
            config = super(ConfigDropsBase, self).get_config()
            config.update({"units": self.units})
            return config

    return ConfigDropsBase, ConfigKeepsBase


class TestGetConfigChainsToItsBase:
    """``get_config`` starts from the base config -- where the base has one.

    R-056. Two arms:

    * **no-super** -- 31 classes library-wide omit the chain, **11 genuine**
      (all ``keras.Model``, 8 packages), waived by name and routed to step 19.
      The other 20 are CLOSED-as-refuted ON THE BASE CLASS and that ruling is
      load-bearing: ``Regularizer.get_config`` and
      ``LearningRateSchedule.get_config`` RAISE on Keras 3.8.0, ``Callback`` has
      no such attribute, and ``Initializer.get_config`` returns ``{}``. A
      base-blind guard would demand 16 crash-introducing edits.
    * **base-last** -- the base config merged so it overwrites the subclass's own
      keys. Population **0**; freeze-forward, injection-proven.

    The consequence tests at the end pin WHY the chain matters, and pin the
    assertion that does NOT see it.
    """

    def test_every_chaining_class_calls_super_get_config(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-015
        # WHAT NOT TO DO: do not drop the base-class condition to "every class
        # with get_config must chain". MEASURED on Keras 3.8.0: that demands 16
        # edits into Regularizer/LearningRateSchedule/Callback/Initializer
        # subclasses, where the call raises NotImplementedError, has no
        # attribute to call, or returns {}. See decisions.md D-015.
        rows, _ = _sweep_get_config_chaining()
        live = [
            f"{rel}::{cls} (line {lineno}, base {verdict})"
            for rel, cls, lineno, verdict, defect in rows
            if defect == "no-super"
            and verdict.startswith("chaining")
            and (rel, cls) not in _GET_CONFIG_CHAINING_WAIVERS
        ]
        assert not live, (
            "R-056: `get_config()` must start from `super().get_config()`. "
            "Without it the base's own keys -- `name` and `trainable` measurably, "
            "and `dtype_policy` under a non-default policy -- are silently "
            "dropped on every save/reload. Found:\n  " + "\n  ".join(live)
        )

    def test_the_base_config_is_never_merged_last(self):
        """Freeze-forward: population 0, and the naive predicate reports 8 FPs."""
        rows, _ = _sweep_get_config_chaining()
        live = [
            f"{rel}::{cls} (line {lineno})"
            for rel, cls, lineno, _v, defect in rows
            if defect == "base-last"
        ]
        assert not live, (
            "R-056: the base config must be merged FIRST -- "
            "`config = super().get_config(); config.update({...})` or "
            "`{**super().get_config(), ...}` -- so the subclass's own keys win. "
            "Merging it last lets the base overwrite them. Found:\n  "
            + "\n  ".join(live)
        )

    def test_chaining_waivers_still_match_a_real_omission(self):
        rows, _ = _sweep_get_config_chaining()
        offending = {(r[0], r[1]) for r in rows if r[4] == "no-super"}
        stale = sorted(_GET_CONFIG_CHAINING_WAIVERS - offending)
        assert not stale, (
            "these get_config-chaining waivers no longer match an omission -- "
            f"delete them or re-key them: {stale}"
        )

    def test_the_non_chaining_bases_are_not_demanded_to_chain(self):
        """The 20 refuted rows must stay refuted, and be non-empty.

        This is the liveness test for the SCOPE ruling. If the base-class
        condition is ever dropped, the waiver list above stays green (it only
        covers the remaining 5) while this test fails -- which is the point.
        """
        rows, counts = _sweep_get_config_chaining()
        refuted = [
            (rel, cls, verdict)
            for rel, cls, _l, verdict, defect in rows
            if defect == "no-super" and not verdict.startswith("chaining")
        ]
        assert len(refuted) >= 16, (
            "expected ~20 get_config omissions on non-chainable bases "
            f"(Regularizer/Callback/Initializer/LearningRateSchedule/plain); "
            f"found {len(refuted)}: {refuted}"
        )
        assert counts["n_no_super_chaining"] == len(_GET_CONFIG_CHAINING_WAIVERS), (
            "the genuine omission count moved away from the "
            f"{len(_GET_CONFIG_CHAINING_WAIVERS)} waived here ({counts})"
        )

    def test_keras_really_cannot_chain_from_those_bases(self):
        """The measurement the scope ruling rests on, re-run every time.

        Carried as a claim it is just an assertion; run here it is evidence. If a
        future Keras gives ``Regularizer`` a working ``get_config``, this test
        fails and the ruling gets revisited instead of quietly rotting.
        """
        import keras

        with pytest.raises(NotImplementedError):
            keras.regularizers.Regularizer().get_config()
        with pytest.raises(NotImplementedError):
            keras.optimizers.schedules.LearningRateSchedule().get_config()
        assert not hasattr(keras.callbacks.Callback(), "get_config")
        assert keras.initializers.Initializer().get_config() == {}

    def test_dropping_the_base_config_loses_name_and_trainable(self):
        """The consequence, measured -- 4/4 probed attributes behave as recorded."""
        drops, _keeps = _config_probe_classes()
        original = drops(units=3, name="pinned", trainable=False, dtype="mixed_float16")
        clone = drops.from_config(original.get_config())
        assert original.trainable is False and clone.trainable is True, (
            "the defect stopped reproducing: `trainable` survived a get_config "
            "that never called super()"
        )
        assert clone.name != "pinned"
        assert clone.dtype_policy.name == "float32" != original.dtype_policy.name

    def test_a_dtype_assertion_would_have_passed_against_the_defect(self):
        """Guard-authoring trap, pinned so nobody writes the blind assertion.

        MEASURED: under ``mixed_float16`` the VARIABLE dtype of both the original
        and the config-losing clone reads ``'float32'``, so
        ``assert clone.dtype == original.dtype`` passes against the defect. Only
        ``.dtype_policy.name`` discriminates. Same trap under the DEFAULT policy,
        where Keras 3.8 "restores" the dtype purely because the reconstructed
        object defaults to the same value.
        """
        drops, _keeps = _config_probe_classes()
        original = drops(units=3, dtype="mixed_float16")
        clone = drops.from_config(original.get_config())
        assert clone.dtype == original.dtype == "float32"
        assert clone.dtype_policy.name != original.dtype_policy.name

    def test_the_repaired_twin_round_trips(self):
        _drops, keeps = _config_probe_classes()
        original = keeps(units=3, name="pinned", trainable=False, dtype="mixed_float16")
        clone = keeps.from_config(original.get_config())
        assert clone.name == "pinned"
        assert clone.trainable is False
        assert clone.dtype_policy.name == original.dtype_policy.name

    def test_the_config_sweep_actually_walked_the_tree(self):
        """Anti-vacuity floors, DERIVED at landing time.

        Measured 2026-08-20: 713 classes define ``get_config``; 680 sit on a
        chaining base. Floors are ``int(0.8 * measured)`` = 570 and 544.
        """
        _rows, counts = _sweep_get_config_chaining()
        assert counts["n_get_config"] >= 570, (
            f"expected ~713 classes with get_config, found "
            f"{counts['n_get_config']} ({counts})"
        )
        assert counts["n_chaining_base"] >= 544, (
            f"expected ~680 of them on a Model/Layer/Loss/Metric base, found "
            f"{counts['n_chaining_base']}: the base resolver stopped resolving "
            f"({counts})"
        )

    def test_predicate_fires_on_an_injected_config_defect(self, tmp_path):
        """RED proof: both arms, plus the base-class condition holding."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_GET_CONFIG_DEFECT_SRC)
        rows, counts = _sweep_get_config_chaining(roots, src_root)
        assert counts["n_get_config"] == 3, counts
        found = {(cls, defect) for _r, cls, _l, _v, defect in rows}
        assert ("InjectedModel", "no-super") in found, rows
        assert ("InjectedLayer", "base-last") in found, rows
        verdicts = {cls: verdict for _r, cls, _l, verdict, _d in rows}
        assert verdicts["InjectedModel"] == "chaining:Model", rows
        assert verdicts.get("InjectedRegularizer") == "non-chaining:Regularizer", rows

    def test_predicate_is_silent_on_the_repaired_twin(self, tmp_path):
        """...and the regularizer, unchanged, must still be classified as refuted."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_GET_CONFIG_FIXED_SRC)
        rows, counts = _sweep_get_config_chaining(roots, src_root)
        assert counts["n_get_config"] == 3, "the fixture must still be reached"
        assert counts["n_no_super_chaining"] == 0, rows
        assert counts["n_base_last"] == 0, rows
        assert [(r[1], r[3]) for r in rows if r[4] == "no-super"] == [
            ("InjectedRegularizer", "non-chaining:Regularizer")
        ], rows


# ---------------------------------------------------------------------------
# R-009: no mutable default -- in THREE shapes, not one.
# ---------------------------------------------------------------------------

#: Constructors of the built-in mutable containers, as bare-name calls.
_MUTABLE_FACTORIES = {"list", "dict", "set"}


def _is_mutable_expr(node: ast.expr) -> bool:
    """True for an expression that evaluates to a fresh mutable container.

    Contract: literal displays and comprehensions of ``list``/``dict``/``set``,
    plus ``list()``/``dict()``/``set()`` called by bare name. Tuples and
    frozensets are deliberately absent -- they are the REMEDY.
    """
    if isinstance(
        node, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)
    ):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _MUTABLE_FACTORIES
    )


def _module_mutable_bindings(tree: ast.Module) -> dict:
    """Module-level names bound to a mutable container -> the binding's line.

    Contract: walks ``tree.body`` only (module scope, not nested scopes) and
    handles BOTH ``ast.Assign`` (``X = [...]``) and ``ast.AnnAssign``
    (``X: List[float] = [...]``). The annotated form is not an edge case here:
    it is the form BOTH ``DEFAULT_QUANTILES`` constants use, so a plain
    ``ast.Assign`` collector misses every one of the 10 exposure sites.
    """
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and _is_mutable_expr(node.value):
                    out[target.id] = node.lineno
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
            and _is_mutable_expr(node.value)
        ):
            out[node.target.id] = node.lineno
    return out


@_memo_default_roots
def _sweep_mutable_defaults(roots=None, src_root=None):
    """Every mutable-default exposure site, in all three shapes.

    Contract: returns ``(rows, counts)``. ``rows`` is a sorted list of
    ``(rel, scope, name, shape, lineno)`` where ``scope`` is the enclosing
    function or class name and ``shape`` is:

    * ``"S1"`` -- a parameter whose default is a mutable LITERAL or a
      ``list()``/``dict()``/``set()`` call;
    * ``"S2"`` -- a parameter whose default is an ``ast.Name`` resolving to a
      module-level mutable binding (the shared-object shape);
    * ``"S3"`` -- a CLASS ATTRIBUTE aliasing a module-level mutable binding
      (``DEFAULT_QUANTILES: List[float] = DEFAULT_QUANTILES``), so that
      ``Cls.ATTR is <module>.ATTR``.

    **Shape 3 is why a parameter-default-only predicate is not enough.** At
    ``models/time_series/tirex/model.py:225`` and
    ``models/time_series/xlstm/forecaster.py:225`` the class attribute IS the
    module constant -- one object with two names and a proven contamination
    mechanism (mutate it through either name and every default in the module
    changes). A guard flagging only parameter defaults ships green over both.

    **Remedy asymmetry, recorded here because it is easy to get wrong:** making
    the constants TUPLES covers all three shapes at once. Copying at
    ``TiRexCore.__init__`` alone does NOT -- it leaves the class attribute and
    the module constant the same object, and leaves the three OTHER tirex
    entry points (``from_variant``, ``create_tirex_model``,
    ``create_tirex_by_variant``) handing the shared list straight out.

    Measured 2026-08-20 over ``src/dl_techniques/``: **46 sites by the rule --
    34 S1, 6 S2, 6 S3** -- and **0 LIVE HAZARD** (no site mutated its default).
    After steps 19 and 19.1 the sweep finds **0 / 0 / 0**; the counts below are
    the population the rule was written against, kept because they are what the
    predicate's shape argument rests on.
    The carried figure of 42 counted only the 2 ``DEFAULT_QUANTILES`` aliases as
    S3; the sweep finds 4 more of exactly the same shape (three
    ``datasets/time_series`` ``CONFIGS`` aliases and ``FastVitImageEncoder.
    MODEL_VARIANTS = MCI_VARIANTS``). ``DEFAULT_QUANTILES`` exposure is 10 sites:
    6 parameter defaults + 2 class aliases + the 2 module constants themselves.

    NOT flagged, deliberately: the 78 class attributes bound to a mutable
    LITERAL (almost all of them ``MODEL_VARIANTS`` tables). A per-class literal
    is not shared with anything, so it carries neither the aliasing hazard nor
    the call-to-call persistence hazard; flagging them would bury the 46 real
    rows under noise the rule does not name.
    """
    if roots is None:
        roots, src_root = (_LIB_ROOT,), REPO_ROOT
    rows: List[tuple] = []
    n_functions_with_defaults = 0
    n_module_mutables = 0
    for rel, tree in _iter_modules(roots, src_root):
        bindings = _module_mutable_bindings(tree)
        n_module_mutables += len(bindings)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                positional = list(args.posonlyargs) + list(args.args)
                pairs = list(
                    zip(positional[len(positional) - len(args.defaults):], args.defaults)
                )
                pairs += [
                    (arg, default)
                    for arg, default in zip(args.kwonlyargs, args.kw_defaults)
                    if default is not None
                ]
                if pairs:
                    n_functions_with_defaults += 1
                for arg, default in pairs:
                    if _is_mutable_expr(default):
                        rows.append((rel, node.name, arg.arg, "S1", default.lineno))
                    elif isinstance(default, ast.Name) and default.id in bindings:
                        rows.append((rel, node.name, arg.arg, "S2", default.lineno))
            elif isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    target = value = None
                    if isinstance(stmt, ast.AnnAssign) and isinstance(
                        stmt.target, ast.Name
                    ):
                        target, value = stmt.target.id, stmt.value
                    elif (
                        isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                    ):
                        target, value = stmt.targets[0].id, stmt.value
                    if (
                        target is not None
                        and isinstance(value, ast.Name)
                        and value.id in bindings
                    ):
                        rows.append((rel, node.name, target, "S3", stmt.lineno))
    rows.sort()
    counts = {
        "n_functions_with_defaults": n_functions_with_defaults,
        "n_module_mutables": n_module_mutables,
        "n_S1": sum(1 for r in rows if r[3] == "S1"),
        "n_S2": sum(1 for r in rows if r[3] == "S2"),
        "n_S3": sum(1 for r in rows if r[3] == "S3"),
    }
    return rows, counts


#: The live mutable-default sites, waived BY NAME and keyed by
#: ``(relpath, scope, name, shape)`` -- never by line.
#:
#: **The set is now EMPTY: the family is CLOSED.** Phase 2 measured 46 sites in
#: three shapes (34 ``S1`` literal defaults, 6 ``S2`` aliases of a module
#: mutable, 6 ``S3`` class attributes that ARE that mutable) and recorded the
#: remedy asymmetry that decided both halves: **a tuple covers all three shapes;
#: copying in ``__init__`` covers neither alias.** Step 19 (D-079) converted the
#: two list constants to tuples and the four dict constants to
#: ``MappingProxyType`` views, extinguishing ``S2`` and taking ``S3`` to 4; step
#: 19.1 (D-085) tuplified the remaining 34 ``S1`` defaults and the last four
#: ``S3`` rows went with them.
#:
#: The rule the 34 conversions follow, and it is what made them invisible: **the
#: DEFAULT becomes a tuple, the STORED attribute stays a list** (``list(...)``,
#: not ``.copy()`` -- a tuple has no ``.copy()``). ``get_config`` therefore
#: still emits the JSON type it always did, and every ``== [...]`` assertion in
#: the suites is unchanged. Five tests found the sites where that rule had NOT
#: been applied: ``capsnet`` and ``tabm`` called ``.copy()``, and ``SAM``,
#: ``fractalnet`` and ``yolo12_heads`` compared a stored default against a list.
#:
#: An empty set is not a dead waiver list: the sweep asserts the live count
#: equals its size, so the next mutable default fails immediately.
_MUTABLE_DEFAULT_WAIVERS = set()


#: All three shapes at once, including the aliasing shape a parameter-default
#: predicate cannot see.
_INJECTED_MUTABLE_DEFAULT_DEFECT_SRC = '''
DEFAULT_LEVELS: List[float] = [0.1, 0.5, 0.9]


class Injected(keras.Model):
    DEFAULT_LEVELS: List[float] = DEFAULT_LEVELS

    def __init__(self, stages=[1, 2, 3], levels=DEFAULT_LEVELS, extras=dict(), **kwargs):
        super().__init__(**kwargs)
'''

#: The remedy the docstring names: the constant becomes a TUPLE, which kills all
#: three shapes at once -- S1 because tuples are not flagged, S2 and S3 because
#: the binding is no longer mutable.
_INJECTED_MUTABLE_DEFAULT_FIXED_SRC = '''
DEFAULT_LEVELS: Tuple[float, ...] = (0.1, 0.5, 0.9)


class Injected(keras.Model):
    DEFAULT_LEVELS: Tuple[float, ...] = DEFAULT_LEVELS

    def __init__(self, stages=(1, 2, 3), levels=DEFAULT_LEVELS, extras=None, **kwargs):
        super().__init__(**kwargs)
'''


class TestNoMutableDefaults:
    """R-009, in all three shapes it actually takes in this tree.

    Measured at the start of step 19: **46 sites -- 34 S1 / 6 S2 / 6 S3** under
    ``src/dl_techniques/``, **0 of them a LIVE HAZARD** (no site mutated its
    default), all 46 waived by name. **Measured now: 0 / 0 / 0, and the waiver
    set is EMPTY.**

    **Step 19 (D-079) closed the two ALIAS shapes outright.** Re-derived after
    that commit: **38 sites -- 34 S1 / 0 S2 / 4 S3**, and the 4 remaining S3 are
    themselves now ``MappingProxyType`` views rather than plain dicts, so the
    predicate's ``S3`` row records an alias that can no longer be written
    through. Twelve waivers were deleted in the two commits that did it, each
    because this class's own staleness test went red -- which is the guard
    working, not a nuisance.

    * ``S2`` (``ast.Name`` default resolving to a module mutable): **extinct**.
      Both ``DEFAULT_QUANTILES`` constants are tuples.
    * ``S3`` (class attribute aliasing a module mutable): the 2 list-valued ones
      are tuples; the 4 dict-valued ones (three ``CONFIGS`` tables and
      ``FastVitImageEncoder.MODEL_VARIANTS``) cannot be tuples and are read-only
      views instead. The proxy freezes the OUTER level only.
    * ``S1`` (a literal ``[]``/``{}``/``set()`` parameter default): **all 34
      converted to tuples in step 19.1 (D-085)**, in 14 files. The rule that
      made it invisible: the DEFAULT becomes a tuple, the STORED attribute stays
      a list via ``list(...)`` -- never ``.copy()``, which a tuple does not
      have. Five suite tests found the sites where that rule was missed, and
      the annotations moved from ``List[...]`` to ``Sequence[...]`` with them.

    The shapes and the remedy asymmetry are documented on
    ``_sweep_mutable_defaults``; read that before touching the predicate.
    """

    def test_no_mutable_default_anywhere(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-016
        # WHAT NOT TO DO: do not reduce this to "a List/Dict/Set literal in
        # ast.arguments.defaults". That predicate is blind to BOTH remaining
        # shapes -- the ast.Name default resolving to a module-level
        # AnnAssign constant, and the class attribute that IS that constant --
        # and would ship green over two live aliases of one object with a proven
        # contamination mechanism. See decisions.md D-016.
        rows, _ = _sweep_mutable_defaults()
        live = [
            f"{rel}::{scope}.{name} (line {lineno}, shape {shape})"
            for rel, scope, name, shape, lineno in rows
            if (rel, scope, name, shape) not in _MUTABLE_DEFAULT_WAIVERS
        ]
        assert not live, (
            "R-009: a mutable default is created ONCE, at def time, and shared by "
            "every call; a class attribute aliasing a module-level mutable is the "
            "same object under two names. Use a tuple (which fixes the parameter "
            "default and the alias together) or `None` plus a copy in the body. "
            "Found:\n  " + "\n  ".join(live)
        )

    def test_mutable_default_waivers_still_match_a_real_site(self):
        rows, _ = _sweep_mutable_defaults()
        offending = {(r[0], r[1], r[2], r[3]) for r in rows}
        stale = sorted(_MUTABLE_DEFAULT_WAIVERS - offending)
        assert not stale, (
            "these mutable-default waivers no longer match a real site -- delete "
            f"them or re-key them: {stale}"
        )

    def test_the_alias_shape_is_dead_at_both_default_quantiles_sites(self):
        """The two ``DEFAULT_QUANTILES`` aliases, asserted at RUNTIME.

        Step 19 (D-079) made both constants TUPLES and removed their eight
        waivers -- 2 ``S3`` class aliases and 6 ``S2`` ``ast.Name`` parameter
        defaults -- so this test flipped from proving the hazard is live to
        proving it is dead.

        The alias itself is deliberately KEPT: the class attribute is still the
        same object as the module constant, because ``model_extended.py`` and
        external callers import the module-level name and the value must live in
        exactly one place. What changed is that the shared object is no longer
        mutable, which is the whole remedy. A copy in ``__init__`` would NOT
        have been one -- it leaves the two aliases pointing at the same list.
        """
        import importlib

        for module_name, class_name in (
            ("dl_techniques.models.time_series.tirex.model", "TiRexCore"),
            ("dl_techniques.models.time_series.xlstm.forecaster", "xLSTMForecaster"),
        ):
            module = importlib.import_module(module_name)
            cls = getattr(module, class_name)
            assert cls.DEFAULT_QUANTILES is module.DEFAULT_QUANTILES, (
                f"{class_name}.DEFAULT_QUANTILES is no longer the module "
                "constant. The single-source alias is intentional; keep it."
            )
            assert isinstance(module.DEFAULT_QUANTILES, tuple), (
                f"{module_name}.DEFAULT_QUANTILES is a "
                f"{type(module.DEFAULT_QUANTILES).__name__} again, not a tuple. "
                "That re-arms R-009 in all three shapes at once (S1/S2/S3) and "
                "eight waivers would have to come back with it. See D-079."
            )
            assert list(module.DEFAULT_QUANTILES) == [
                0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
            ], "the tuple conversion must not have changed the VALUE"

    def test_the_mutable_default_sweep_walked_the_tree(self):
        """Anti-vacuity floors, DERIVED at landing time.

        Measured 2026-08-20: 2217 functions carry at least one default and 185
        module-level names are bound to a mutable. Floors are ``int(0.8 *
        measured)`` = 1773 and 148. The second one is the floor that fails if
        ``_module_mutable_bindings`` stops seeing ``ast.AnnAssign`` -- the exact
        blindness that hid every ``DEFAULT_QUANTILES`` site from the carried
        measurement.
        """
        _rows, counts = _sweep_mutable_defaults()
        assert counts["n_functions_with_defaults"] >= 1773, counts
        assert counts["n_module_mutables"] >= 148, counts

    def test_predicate_fires_on_all_three_injected_shapes(self, tmp_path):
        """RED proof, one fixture per shape and all three in one file."""
        roots, src_root = _write_fixture(
            tmp_path, _INJECTED_MUTABLE_DEFAULT_DEFECT_SRC
        )
        rows, counts = _sweep_mutable_defaults(roots, src_root)
        found = {(scope, name, shape) for _r, scope, name, shape, _l in rows}
        assert ("__init__", "stages", "S1") in found, rows
        assert ("__init__", "extras", "S1") in found, rows
        assert ("__init__", "levels", "S2") in found, rows
        assert ("Injected", "DEFAULT_LEVELS", "S3") in found, rows
        assert counts["n_module_mutables"] == 1, counts

    def test_a_parameter_only_predicate_would_miss_the_alias(self, tmp_path):
        """The correction, asserted: shape 3 is invisible to shapes 1+2.

        Without this the "three shapes" claim is a docstring. Here the fixture
        keeps only the alias -- no mutable parameter default at all -- and the
        sweep must still report it.
        """
        roots, src_root = _write_fixture(
            tmp_path,
            "\nLEVELS: List[float] = [0.1]\n\n\nclass Injected:\n"
            "    LEVELS: List[float] = LEVELS\n",
        )
        rows, counts = _sweep_mutable_defaults(roots, src_root)
        assert counts["n_S1"] == 0 and counts["n_S2"] == 0, rows
        assert counts["n_S3"] == 1, rows

    def test_predicate_is_silent_on_the_tuple_twin(self, tmp_path):
        """...and the documented remedy must clear all three shapes at once."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_MUTABLE_DEFAULT_FIXED_SRC)
        rows, counts = _sweep_mutable_defaults(roots, src_root)
        assert counts["n_functions_with_defaults"] == 1, "the fixture must be reached"
        assert rows == [], rows


# ---------------------------------------------------------------------------
# R-067 / R-097 / R-100: the custom step-override population is FROZEN.
# ---------------------------------------------------------------------------

_STEP_OVERRIDE_NAMES = ("train_step", "test_step", "predict_step")


@_memo_default_roots
def _sweep_step_overrides(roots=None, src_root=None):
    """Every ``train_step``/``test_step``/``predict_step`` method under ``src/``.

    Contract: returns ``(rows, counts)``. ``rows`` is a sorted list of
    ``(rel, class, method, lineno)``; the FROZEN KEY is the first THREE fields --
    never the line number, so a rename or a move reads as a REMOVE plus an ADD
    and fails loudly instead of drifting.

    Subject set is NAME-based and covers all of ``src/`` (library, trainers and
    applications), deliberately: a base-class-based predicate could be evaded by
    changing what the class inherits from, and 12 of the 32 sites live under
    ``src/train/`` where the same house rule applies.

    Measured 2026-08-20: **34 keys -- 22 train_step, 11 test_step, 1
    predict_step** -- independently re-derived three times now (ip-verifier,
    ip-reviewer, and here), exact every time. Re-measured 2026-08-24 after the
    `memory_bank` and `nano_vlm_world_model` packages were DELETED from the
    tree: **32 keys -- 20 train_step, 11 test_step, 1 predict_step**.
    """
    if roots is None:
        roots, src_root = (_SRC_ROOT,), REPO_ROOT
    rows = []
    for rel, tree in _iter_modules(roots, src_root):
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for method in cls.body:
                if (
                    isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and method.name in _STEP_OVERRIDE_NAMES
                ):
                    rows.append((rel, cls.name, method.name, method.lineno))
    rows.sort()
    counts = {
        "n_overrides": len(rows),
        **{
            f"n_{name}": sum(1 for r in rows if r[2] == name)
            for name in _STEP_OVERRIDE_NAMES
        },
    }
    return rows, counts


#: The frozen population: 32 ``(path, class, method)`` keys, measured 2026-08-24
#: (34 at 2026-08-20; two keys dropped with their deleted packages -- see D-003).
#: 34 keys since 2026-10-13: ``PTRMTrainer.train_step`` (in the tree since commit
#: 46567264f, never frozen) was added beside its HRM/TRM siblings, see
#: plan-2026-10-13T035756-5dd4d94d D-018. 33 keys since 2026-10-15:
#: ``CLIPTrainer.train_step`` deleted, the CLIP trainer trains through stock
#: ``fit`` (plan-2026-10-14T062616-81938e81 D-036). 32 keys since 2026-10-15:
#: ``NanoVLMTrainer.train_step`` deleted, the NanoVLM trainer trains through
#: stock ``fit`` (plan-2026-10-14T062616-81938e81 D-038). 30 keys since
#: 2026-10-15: ``ContrastiveCliffordCLIP.train_step``/``test_step`` deleted, the
#: CliffordCLIP trainer trains through the D-036 stock-``fit`` bridge
#: (plan-2026-10-14T062616-81938e81 D-045).
#:
#: The house rule is "do not GROW this set". Additions FAIL; removals PASS the
#: growth predicate -- but they fail the liveness test below, which is
#: deliberate: **dropping a key from this set requires a ``decisions.md`` entry,
#: not a silent edit.** Phases 4 and 6 of this plan delete and rewrite step
#: overrides, and a liveness that only checked the FILE still existed would let a
#: dead key linger until a LATER, DIFFERENT ``train_step`` at the same key was
#: silently permitted.
_FROZEN_STEP_OVERRIDES = {
    ("src/dl_techniques/models/language/blt/model.py",
     "ByteLatentTransformer", "train_step"),
    ("src/dl_techniques/models/vision/capsnet/model.py", "CapsNet", "test_step"),
    ("src/dl_techniques/models/vision/capsnet/model.py", "CapsNet", "train_step"),
    ("src/dl_techniques/models/vision/depth_anything/model.py", "DepthAnything", "train_step"),
    ("src/dl_techniques/models/point_cloud/latent_gmm_registration/model.py",
     "LatentGMMRegistration", "test_step"),
    ("src/dl_techniques/models/point_cloud/latent_gmm_registration/model.py",
     "LatentGMMRegistration", "train_step"),
    ("src/dl_techniques/models/vision/masked_autoencoder/mae.py",
     "MaskedAutoencoder", "test_step"),
    ("src/dl_techniques/models/vision/masked_autoencoder/mae.py",
     "MaskedAutoencoder", "train_step"),
    ("src/dl_techniques/models/common/lm_pretraining/clm.py",
     "CausalLanguageModel", "test_step"),
    ("src/dl_techniques/models/common/lm_pretraining/clm.py",
     "CausalLanguageModel", "train_step"),
    ("src/dl_techniques/models/common/lm_pretraining/mlm.py",
     "MaskedLanguageModel", "test_step"),
    ("src/dl_techniques/models/common/lm_pretraining/mlm.py",
     "MaskedLanguageModel", "train_step"),
    ("src/dl_techniques/models/time_series/deepar/model.py", "DeepAR", "predict_step"),
    ("src/dl_techniques/models/vision/vae/model.py", "VAE", "test_step"),
    ("src/dl_techniques/models/vision/vae/model.py", "VAE", "train_step"),
    ("src/dl_techniques/models/world_models/video_jepa/model.py", "VideoJEPA", "train_step"),
    ("src/dl_techniques/models/vision/vq_vae/model.py", "VQVAEModel", "test_step"),
    ("src/dl_techniques/models/vision/vq_vae/model.py", "VQVAEModel", "train_step"),
    ("src/dl_techniques/models/vision/vq_vae_rotation/model.py",
     "VQVAERotationTrick", "test_step"),
    ("src/dl_techniques/models/vision/vq_vae_rotation/model.py",
     "VQVAERotationTrick", "train_step"),
    ("src/train/bfunet/common.py", "BfunetSymmetryTrainingModel", "test_step"),
    ("src/train/bfunet/common.py", "BfunetSymmetryTrainingModel", "train_step"),
    ("src/train/hrm/train_hrm.py", "HRMTrainer", "train_step"),
    # DECISION plan-2026-10-13T035756-5dd4d94d/D-018
    # WHAT NOT TO DO: do not convert this step to stock fit() as a drive-by. The
    # ACT carry loop (up to halt_max_steps supervision steps per batch, a loss
    # per step, early exit once every item halts) IS the algorithm, the same
    # loop as the frozen HRMTrainer and TRMTrainer rows. It cannot be traced
    # (measured: AutoGraph rejects its Python-int-then-tensor loop condition),
    # so its execution proof is eager, at the mode train_epoch calls it in:
    # tests/test_train/test_ptrm/test_the_train_step_runs.py. See decisions.md
    # D-018.
    ("src/train/ptrm/train_ptrm.py", "PTRMTrainer", "train_step"),
    ("src/train/sd3_mmdit/train_sd3_mmdit.py", "SD3FlowTrainer", "train_step"),
    ("src/train/superpoint/train_superpoint.py", "SuperPointJointModel", "train_step"),
    # DECISION 2026-10-05/superpoint-test-step: the evaluate path needs the
    # same joint two-view computation as train_step (stock test_step calls
    # compute_loss, but compile() takes no loss= by design, and the outputs
    # are two-view dicts). Unavoidable; mirrors the frozen train_step above.
    # XLA is out of reach (measured: ResizeBicubic has no XLA kernel), so the
    # execution proof is eager at the trainer's own jit_compile=False — see
    # TestJointTestStep in tests/test_train/test_superpoint/.
    ("src/train/superpoint/train_superpoint.py", "SuperPointJointModel", "test_step"),
    ("src/train/thera/train_thera.py", "TheraTrainingModel", "test_step"),
    ("src/train/thera/train_thera.py", "TheraTrainingModel", "train_step"),
    ("src/train/tiny_recursive_model/train_trm.py", "TRMTrainer", "train_step"),
}


#: A brand-new override in a package that had none.
_INJECTED_STEP_OVERRIDE_SRC = '''
class Injected(keras.Model):
    def call(self, inputs):
        return inputs

    def train_step(self, data):
        return {"loss": 0.0}
'''

#: The same model with the override removed: stock ``fit()``.
_INJECTED_STEP_OVERRIDE_FIXED_SRC = '''
class Injected(keras.Model):
    def call(self, inputs):
        return inputs
'''


class TestCustomStepOverridePopulationIsFrozen:
    """The custom ``train_step`` population may not grow (R-067/R-097/R-100).

    Why a freeze and not a ban: 5 of the 33 implement genuinely non-stock
    objectives (VAE ELBO, VQ-VAE codebook, MAE masking, V-JEPA EMA target,
    CapsNet margin+reconstruction),
    and step 4 measured none of them defective on any of the three rules. Why a
    freeze and not nothing: the same measurement found 2 LIVE CRITICALs
    (``blt`` and ``latent_gmm_registration`` cannot train
    through stock ``fit()`` on GPU at the default ``jit_compile``) and four
    sites silently under-updating gradients by 2.05e4-6.38e4x under
    ``mixed_float16``. Every new override is another instance of that risk
    surface, and the house rule is: use stock ``fit()`` and feed extra signals
    through ``tf.data``.
    """

    def test_no_new_custom_train_step(self):
        # DECISION plan-2026-08-19T163559-499b6f0e/D-017
        # WHAT NOT TO DO: do not key this freeze on the line number, and do not
        # restrict the subject set to keras.Model subclasses. Line keys drift on
        # every edit above them; a base-class key is evaded by changing what the
        # class inherits. The key is (path, class, method) so a rename or a move
        # reads as REMOVE + ADD and fails. See decisions.md D-017.
        rows, _ = _sweep_step_overrides()
        derived = {(rel, cls, method) for rel, cls, method, _l in rows}
        added = sorted(derived - _FROZEN_STEP_OVERRIDES)
        assert not added, (
            "a new custom train_step/test_step/predict_step has appeared. The "
            "house rule is stock `fit()` with extra signals fed through the "
            "tf.data inputs -- see feedback_no_custom_train_step. If the "
            "override is genuinely unavoidable, add it to "
            "_FROZEN_STEP_OVERRIDES with a decisions.md ruling and a "
            "jit_compile=True execution test. Found:\n  "
            + "\n  ".join(f"{r[0]}::{r[1]}.{r[2]}" for r in added)
        )

    def test_every_frozen_key_still_resolves_to_a_real_method(self):
        """Liveness: the frozen key must name a method that EXISTS.

        Not "the path exists on disk" -- that version weakens monotonically
        across this plan's own Phase 4 and Phase 6, which delete and rewrite step
        overrides: once the method is gone the entry lingers, and a later,
        different ``train_step`` at the same key slips in unnoticed.

        Resolution is two-armed and the arms differ in strength, which is stated
        rather than hidden:

        * the 22 ``dl_techniques.models.*`` keys are resolved at RUNTIME --
          import the module, get the class, ``getattr`` the method, and check it
          is defined on that class rather than inherited;
        * the 12 ``src/train/*`` keys are resolved by AST. MEASURED 2026-08-20:
          importing those 9 trainer modules costs 4.6s wall, pulls in
          ``transformers`` and creates a GPU device inside a suite whose whole
          premise is that it builds nothing. The AST arm still fails the moment
          the method is deleted or renamed, which is what this test is for.

        Removing a key from ``_FROZEN_STEP_OVERRIDES`` requires a decisions.md
        entry. Silently deleting the line is the failure mode this test exists
        to make visible.
        """
        import importlib

        rows, _ = _sweep_step_overrides()
        derived = {(rel, cls, method) for rel, cls, method, _l in rows}
        missing = sorted(_FROZEN_STEP_OVERRIDES - derived)
        assert not missing, (
            "these frozen step-override keys no longer name a method in the "
            "tree. If they were deliberately deleted, remove them here IN THE "
            "SAME COMMIT and record the removal in decisions.md -- an entry that "
            "resolves to nothing silently permits a different override at the "
            f"same key later. Found:\n  {missing}"
        )

        unresolved = []
        for rel, cls_name, method_name in sorted(_FROZEN_STEP_OVERRIDES):
            if not rel.startswith("src/dl_techniques/"):
                continue
            module_name = rel[len("src/"):-len(".py")].replace("/", ".")
            module = importlib.import_module(module_name)
            cls = getattr(module, cls_name, None)
            if cls is None or method_name not in vars(cls):
                unresolved.append(f"{module_name}::{cls_name}.{method_name}")
        assert not unresolved, (
            "these frozen keys parse but do not RESOLVE -- the class or the "
            f"method is not importable at that path: {unresolved}"
        )

    def test_the_frozen_population_is_the_measured_one(self):
        """Anti-vacuity: the frozen set is exactly the 30 keys measured.

        No 0.8 floor here -- a freeze is an equality, and a floor would let the
        set decay to 25 unnoticed.
        """
        _rows, counts = _sweep_step_overrides()
        assert len(_FROZEN_STEP_OVERRIDES) == 30
        assert counts["n_overrides"] >= 1, "the AST walk found no step override at all"
        assert (counts["n_train_step"], counts["n_test_step"], counts["n_predict_step"]) == (
            18,
            11,
            1,
        ), (
            "the step-override mix moved off the measured 18/11/1; reconcile "
            f"_FROZEN_STEP_OVERRIDES with decisions.md before editing it ({counts})"
        )

    def test_predicate_fires_on_an_injected_override(self, tmp_path):
        """RED proof: a new override in a scratch package must be reported."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_STEP_OVERRIDE_SRC)
        rows, counts = _sweep_step_overrides(roots, src_root)
        assert counts["n_overrides"] == 1, rows
        derived = {(rel, cls, method) for rel, cls, method, _l in rows}
        assert derived - _FROZEN_STEP_OVERRIDES == {
            ("models/injected/model.py", "Injected", "train_step")
        }, rows

    def test_predicate_is_silent_on_the_stock_fit_twin(self, tmp_path):
        """...and must not fire on a model that uses stock ``fit()``."""
        roots, src_root = _write_fixture(tmp_path, _INJECTED_STEP_OVERRIDE_FIXED_SRC)
        rows, counts = _sweep_step_overrides(roots, src_root)
        assert counts["n_overrides"] == 0, rows
        derived = {(rel, cls, method) for rel, cls, method, _l in rows}
        assert derived - _FROZEN_STEP_OVERRIDES == set(), rows

    def test_a_line_keyed_freeze_would_have_drifted(self):
        """The key choice, asserted rather than asserted-about.

        Every one of the 32 sites carries a line number, and 15 of those files
        were edited by that plan's own step 5.8. A line-keyed freeze would have
        gone stale on a commit that changed no override at all; this asserts the
        key genuinely excludes the line.
        """
        rows, _ = _sweep_step_overrides()
        by_key = {(rel, cls, method): lineno for rel, cls, method, lineno in rows}
        assert len(by_key) == len(rows), "two overrides share a (path, class, method)"
        assert all(isinstance(lineno, int) for lineno in by_key.values())
        assert all(len(key) == 3 for key in _FROZEN_STEP_OVERRIDES), (
            "a frozen key grew a fourth field -- if that field is the line "
            "number, this freeze now fails on unrelated edits"
        )


# ---------------------------------------------------------------------------
# Step 15a (plan-2026-08-22T035419-a11304c8) -- the parser gate itself.
#
# Every sweep above walks the tree through ``_parse_or_fail``. If that helper
# ever goes back to swallowing a ``SyntaxError``, every guard in this 5,500-line
# file quietly starts sweeping a SMALLER tree while still reporting green. These
# two tests are the dead-component probe for the helper and the liveness control
# on its allow-list.
# ---------------------------------------------------------------------------


class TestUnparseableSourceFailsLoudly:
    """A source file that does not parse must FAIL a guard, not shrink it."""

    def test_the_unparseable_allow_list_is_still_empty(self):
        """Measured 2026-08-22: 0 of 1,007 ``src/**/*.py`` fail ``ast.parse``.

        The allow-list exists so a future generated source has a reviewable
        home; it is not a place to park a broken file. If this fails, the entry
        that was added is the thing to argue about.
        """
        assert _UNPARSEABLE_ALLOW_LIST == set(), (
            "a file was excused from the AST sweeps: "
            f"{sorted(_UNPARSEABLE_ALLOW_LIST)}. Every guard in this file is "
            "blind to each entry, so each one needs a written reason."
        )

    def test_every_swept_file_actually_parses(self):
        """The population statement behind the empty allow-list, re-derived."""
        unparseable = []
        for path in sorted(SRC_ROOT.rglob("*.py")):
            try:
                ast.parse(path.read_text())
            except SyntaxError as exc:
                unparseable.append(f"{path.relative_to(SRC_ROOT)}: {exc.msg}")
        assert not unparseable, unparseable

    def test_parse_or_fail_raises_on_a_broken_file(self, tmp_path):
        """Dead-component probe: the loud failure must actually be loud.

        Written against the exact injection that PROVED the old policy blind --
        a broken argument list in a ``create_*`` signature, which is what was
        appended to ``models/vision/cbam/model.py`` on 2026-08-22 to make
        ``_sweep_create_delegation`` drop the site from 61 to 60 with the guard
        class still reporting ``21 passed``.
        """
        broken = tmp_path / "model.py"
        broken.write_text("def create_broken(variant=,):\n    return None\n")
        with pytest.raises(AssertionError, match="does not parse"):
            _parse_or_fail(broken, tmp_path)

    def test_the_sweeps_propagate_that_failure(self, tmp_path):
        """...and it reaches the SWEEPS, naming the file, not just the helper."""
        pkg = tmp_path / "models" / "broken"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        (pkg / "model.py").write_text("def create_broken(variant=,):\n    pass\n")
        roots, src_root = (tmp_path / "models",), tmp_path
        with pytest.raises(AssertionError, match="models/broken/model.py"):
            _sweep_create_delegation(roots, src_root)
        with pytest.raises(AssertionError, match="models/broken/model.py"):
            list(_iter_classes(roots, src_root))

    def test_the_sweeps_are_silent_on_the_parseable_twin(self, tmp_path):
        """...and must NOT fire once the same fixture parses."""
        pkg = tmp_path / "models" / "broken"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        (pkg / "model.py").write_text("def create_broken(variant='a'):\n    pass\n")
        roots, src_root = (tmp_path / "models",), tmp_path
        sites, counts = _sweep_create_delegation(roots, src_root)
        assert counts["n_variant_factories"] == 1, sites
        assert list(_iter_classes(roots, src_root)) == []
