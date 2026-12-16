"""Guard: what a row emptied by ``logit_mask`` returns, per strategy (measured 2026-12-10).

The strategies that share the ``logit_mask`` argument do NOT agree, and this file pins
each answer so a change shows up and the docs (which state it) cannot drift from the code:

* ``scalable_softmax`` returns a row of zeros (``n`` is the count of kept positions, and a
  count of 0 is a row with no probability mass to give).
* ``softmax`` (``keras.layers.Softmax(mask=...)``) and ``harmax`` return a UNIFORM row: every
  dropped entry gets the same sentinel logit, so the softmax of equal logits is ``1 / K``.
* ``square_root_simplex`` returns the same UNIFORM row, over all ``K`` entries and whatever
  the coordinates are, and its log form returns ``-log K``.

``plans/plan-2026-12-09T143156-1f87a838`` D-014 once said "a row emptied by ``logit_mask`` keeps
returning zeros where a strategy supports ``logit_mask``"; D-031 gave ``HarMax`` the
``keras.layers.Softmax`` behaviour and the adversarial review (NOTE 6) found the two
disagreeing. D-040 records the measurement. Inside attention a row cannot be empty (the
layers rescue it), so this reaches direct users of ``logit_mask`` only.
"""

import numpy as np
import pytest

from dl_techniques.layers.activations import (
    HarMax,
    ProbabilityOutput,
    ScalableSoftmax,
    SquareRootSimplex,
    log_square_root_simplex,
    scalable_softmax,
    square_root_simplex,
)

_LOGITS = np.array([[1.0, 2.0, 3.0, 0.5], [1.0, 2.0, 3.0, 0.5]], "float32")
_MASK = np.array([[0, 0, 0, 0], [1, 1, 0, 0]], bool)
_ZEROS = np.zeros(4, "float32")
_UNIFORM = np.full(4, 0.25, "float32")


def _subjects():
    return {
        "ScalableSoftmax": (lambda: ScalableSoftmax()(_LOGITS, logit_mask=_MASK), _ZEROS),
        "scalable_softmax": (
            lambda: np.asarray(scalable_softmax(_LOGITS, 1.0, logit_mask=_MASK)),
            _ZEROS,
        ),
        "HarMax": (lambda: HarMax()(_LOGITS, logit_mask=_MASK), _UNIFORM),
        "ProbabilityOutput(softmax)": (
            lambda: ProbabilityOutput("softmax")(_LOGITS, logit_mask=_MASK),
            _UNIFORM,
        ),
        "ProbabilityOutput(harmax)": (
            lambda: ProbabilityOutput("harmax")(_LOGITS, logit_mask=_MASK),
            _UNIFORM,
        ),
        "ProbabilityOutput(ssmax)": (
            lambda: ProbabilityOutput("ssmax")(_LOGITS, logit_mask=_MASK),
            _ZEROS,
        ),
        "SquareRootSimplex": (
            lambda: SquareRootSimplex()(_LOGITS, logit_mask=_MASK),
            _UNIFORM,
        ),
        "square_root_simplex": (
            lambda: np.asarray(square_root_simplex(_LOGITS, logit_mask=_MASK)),
            _UNIFORM,
        ),
        "exp(log_square_root_simplex)": (
            lambda: np.exp(np.asarray(log_square_root_simplex(_LOGITS, logit_mask=_MASK))),
            _UNIFORM,
        ),
        "ProbabilityOutput(square_root_simplex)": (
            lambda: ProbabilityOutput("square_root_simplex")(_LOGITS, logit_mask=_MASK),
            _UNIFORM,
        ),
    }


@pytest.mark.parametrize("name", list(_subjects()))
def test_the_emptied_row_is_what_the_strategy_documents(name):
    run, expected = _subjects()[name]
    got = np.asarray(run())
    np.testing.assert_allclose(got[0], expected, atol=1e-6, err_msg=name)


@pytest.mark.parametrize("name", list(_subjects()))
def test_a_row_that_keeps_positions_is_untouched_by_the_emptied_one(name):
    """The second row keeps two positions: probability only on them, summing to 1."""
    run, _ = _subjects()[name]
    got = np.asarray(run())
    np.testing.assert_allclose(got[1].sum(), 1.0, atol=1e-6, err_msg=name)
    np.testing.assert_array_equal(got[1][2:], np.zeros(2, "float32"))


def _collapsed(text):
    return " ".join((text or "").split())


@pytest.mark.parametrize(
    "owner, needles",
    [
        (ScalableSoftmax.call, ["emptied by ``logit_mask``", "zeros"]),
        (scalable_softmax, ["emptied by ``logit_mask``", "zeros"]),
        (HarMax, ["emptied by ``logit_mask``", "uniform"]),
        (ProbabilityOutput, ["emptied by ``logit_mask``", "zeros", "uniform"]),
        (SquareRootSimplex, ["emptied by ``logit_mask``", "uniform"]),
        (square_root_simplex, ["emptied by ``logit_mask``", "uniform"]),
        (log_square_root_simplex, ["emptied by ``logit_mask``", "uniform"]),
    ],
    ids=[
        "ScalableSoftmax.call", "scalable_softmax", "HarMax", "ProbabilityOutput",
        "SquareRootSimplex", "square_root_simplex", "log_square_root_simplex",
    ],
)
def test_the_docstring_states_the_measured_behaviour(owner, needles):
    doc = _collapsed(owner.__doc__)
    for needle in needles:
        assert needle in doc, f"{owner!r} docstring lacks {needle!r}"


def test_the_package_documents_state_both_answers():
    import pathlib

    import dl_techniques.layers.activations as package

    root = pathlib.Path(package.__file__).parent
    for name in ("README.md", "AGENTS.md", "GUIDE.md"):
        text = _collapsed((root / name).read_text(encoding="utf-8"))
        assert "emptied by `logit_mask`" in text, f"{name} does not say what an emptied row returns"
        assert "uniform" in text and "zeros" in text, name
