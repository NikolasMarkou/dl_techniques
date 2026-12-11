"""B7: the factory validator and the class validator must agree in BOTH directions.

`validate_normalization_config(t, **kw)` is documented as the pre-flight check for
`create_normalization_layer(t, **kw)`. At HEAD it disagreed with the class in both
directions for two parameters:

- ``decoupled_max_logit`` / ``cosine_weight``: the factory checked only that the value
  is a number, while ``DecoupledMaxLogit._validate_config`` requires
  ``cosine_weight > 0``. So
  ``validate_normalization_config('decoupled_max_logit', cosine_weight=-1)`` returned ``True``
  and the ``ValueError`` only surfaced later, from inside the class.
- ``dynamic_tanh`` / ``alpha_init_value``: the factory required
  ``alpha_init_value > 0`` while ``DynamicTanh.__init__`` checked only ``isinstance``.
  So ``DynamicTanh(alpha_init_value=-0.5)`` constructed happily and produced
  ``tanh(-0.5 * x)`` (and at ``0.0``, the constant-zero layer ``tanh(0 * x)``), a
  configuration the factory refuses.

`test_review_pass2.py::TestFactoryValidateCreateAgreement` already pins the
``dynamic_tanh`` extra-params and ``max_band_width`` bounds direction; this module adds
the two remaining sign checks and pins the message wording so the two sites read
identically.
"""

import pytest

from dl_techniques.layers.norms.dynamic_tanh import DynamicTanh
from dl_techniques.layers.norms.max_logit_norm import DecoupledMaxLogit
from dl_techniques.layers.norms.factory import (
    validate_normalization_config,
    create_normalization_layer,
)


# The two non-positive values that matter: a negative value flips the sign of the
# transform, and exactly 0.0 makes DynamicTanh the constant-zero map (tanh(0 * x) == 0).
NON_POSITIVE = [-1, -0.5, 0, 0.0]


def _validate_accepts(ntype, **kw):
    """True if the factory-level validator accepts the config."""
    try:
        validate_normalization_config(ntype, **kw)
        return True
    except ValueError:
        return False


def _create_accepts(ntype, **kw):
    """True if the factory can actually construct the layer."""
    try:
        create_normalization_layer(ntype, **kw)
        return True
    except Exception:
        return False


class TestCosineWeightSignAgreement:
    """Direction 1: the CLASS already had ``cosine_weight > 0``; the factory did not."""

    @pytest.mark.parametrize("cosine_weight", NON_POSITIVE)
    def test_validate_rejects_non_positive_cosine_weight(self, cosine_weight):
        """RED at HEAD: validate_normalization_config returned True for cosine_weight=-1."""
        with pytest.raises(ValueError, match="cosine_weight must be positive"):
            validate_normalization_config('decoupled_max_logit', cosine_weight=cosine_weight)

    @pytest.mark.parametrize("cosine_weight", NON_POSITIVE)
    def test_class_rejects_non_positive_cosine_weight(self, cosine_weight):
        """Control (GREEN at HEAD): the class-side rule this pass copies upward."""
        with pytest.raises(ValueError, match="cosine_weight must be positive"):
            DecoupledMaxLogit(cosine_weight=cosine_weight)

    @pytest.mark.parametrize("cosine_weight", NON_POSITIVE)
    def test_validate_and_create_agree_on_non_positive_cosine_weight(self, cosine_weight):
        """Both sides must REFUSE — the disagreement itself is the defect."""
        assert _validate_accepts('decoupled_max_logit', cosine_weight=cosine_weight) is False
        assert _create_accepts('decoupled_max_logit', cosine_weight=cosine_weight) is False

    @pytest.mark.parametrize("cosine_weight", [0.8, 1, 1.0, 3.5])
    def test_a_positive_cosine_weight_is_still_accepted_by_both(self, cosine_weight):
        """The tightening must not reject the live, positive call sites."""
        assert validate_normalization_config(
            'decoupled_max_logit', cosine_weight=cosine_weight) is True
        assert _create_accepts('decoupled_max_logit', cosine_weight=cosine_weight) is True

    def test_a_non_numeric_cosine_weight_still_reports_the_type_error(self):
        """The pre-existing type check keeps its own distinct message."""
        # Since B7 the validator constructs, so a non-numeric cosine_weight raises the
        # CLASS's TypeError rather than the factory's old hand-written ValueError.
        with pytest.raises(TypeError):
            validate_normalization_config('decoupled_max_logit', cosine_weight="big")


class TestAlphaInitValueSignAgreement:
    """Direction 2: the FACTORY already had ``alpha_init_value > 0``; the class did not."""

    @pytest.mark.parametrize("alpha", NON_POSITIVE)
    def test_class_rejects_non_positive_alpha(self, alpha):
        """RED at HEAD: DynamicTanh(alpha_init_value=-0.5) constructed successfully."""
        with pytest.raises(ValueError, match="alpha_init_value must be a positive number"):
            DynamicTanh(alpha_init_value=alpha)

    @pytest.mark.parametrize("alpha", NON_POSITIVE)
    def test_validate_rejects_non_positive_alpha(self, alpha):
        """Control (GREEN at HEAD): the factory-side rule this pass copies downward."""
        with pytest.raises(ValueError, match="alpha_init_value must be a positive number"):
            validate_normalization_config('dynamic_tanh', alpha_init_value=alpha)

    @pytest.mark.parametrize("alpha", NON_POSITIVE)
    def test_validate_and_create_agree_on_non_positive_alpha(self, alpha):
        assert _validate_accepts('dynamic_tanh', alpha_init_value=alpha) is False
        assert _create_accepts('dynamic_tanh', alpha_init_value=alpha) is False

    @pytest.mark.parametrize("alpha", [1e-6, 0.1, 0.5, 0.7, 2.0])
    def test_a_positive_alpha_is_still_accepted_by_both(self, alpha):
        """Every live call site in src/ and tests/ passes a positive value."""
        assert validate_normalization_config('dynamic_tanh', alpha_init_value=alpha) is True
        assert _create_accepts('dynamic_tanh', alpha_init_value=alpha) is True
        assert DynamicTanh(alpha_init_value=alpha).alpha_init_value == pytest.approx(alpha)

    @pytest.mark.parametrize("bad", ["invalid", None, [0.5]])
    def test_a_non_numeric_alpha_still_reports_the_type_error(self, bad):
        """The pre-existing type check keeps its own distinct message (pinned by
        ``test_dynamic_tanh.py`` and reached BEFORE the new sign check)."""
        with pytest.raises(ValueError, match="alpha_init_value must be a number"):
            DynamicTanh(alpha_init_value=bad)


class TestValidateStillReturnsTrue:
    """`validate_normalization_config` returns True or raises. Do not change that
    contract — live callers test its return value."""

    def test_return_value_is_literally_true(self):
        assert validate_normalization_config('dynamic_tanh', alpha_init_value=0.5) is True
        assert validate_normalization_config('decoupled_max_logit', cosine_weight=1.0) is True


class TestANonFiniteEpsilonOnAnEpsilonFreeType:
    """``local_response_norm`` and ``dynamic_tanh`` have no epsilon. A direct
    ``validate_normalization_config(t, epsilon=...)`` refuses the key outright; the
    builder takes ``epsilon`` as a named argument and drops a finite value with a
    warning. A nan or inf epsilon is never a valid request, so both refuse it."""

    @pytest.mark.parametrize("norm_type", ["local_response_norm", "dynamic_tanh"])
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")],
                             ids=["nan", "inf", "minus_inf"])
    def test_validate_and_create_both_refuse_it(self, norm_type, bad):
        assert _validate_accepts(norm_type, epsilon=bad) is False
        with pytest.raises(ValueError, match="epsilon must be finite"):
            create_normalization_layer(norm_type, epsilon=bad)

    @pytest.mark.parametrize("norm_type", ["local_response_norm", "dynamic_tanh"])
    def test_a_finite_epsilon_is_still_dropped_by_the_builder(self, norm_type):
        assert _create_accepts(norm_type, epsilon=1e-3) is True
