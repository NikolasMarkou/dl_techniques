"""
Test suite for `layers/activations/common.py`'s activation-argument trio.

Covers the completion-fix for `plan-2026-09-15T034909-a7edc8da` step 7.1
(decisions.md D-014): `resolve_activation`'s final `else` branch had lost the
`callable()` validation `keras.activations.get` used to provide. MEASURED
before the fix: `resolve_activation(7)` returned `7` unchanged instead of
raising, deferring the failure to a confusing `TypeError` inside the layer's
`call()` method rather than an immediate `ValueError` at construction time.
"""

import keras
import pytest

from dl_techniques.layers.activations.common import resolve_activation


class TestResolveActivationRejectsNonCallableGarbage:
    """`resolve_activation` must raise for any non-callable, non-None,
    non-string, non-dict input -- matching `keras.activations.get`'s own
    immediate-raise behavior for garbage identifiers."""

    @pytest.mark.parametrize("garbage", [7, 7.0, [1, 2], True])
    def test_raises_value_error_for_non_callable_garbage(self, garbage):
        with pytest.raises(ValueError, match="Could not interpret activation function identifier"):
            resolve_activation(garbage)

    def test_layer_instance_still_raises_its_own_specific_message(self):
        # A `keras.layers.Layer` IS callable, so it must not be caught by the
        # new callable() guard -- it must still reach the more specific
        # Layer-rejection message from `_deserialize_activation`.
        with pytest.raises(ValueError, match="keras Layer instance"):
            resolve_activation(keras.layers.LeakyReLU(0.1))

    def test_valid_inputs_are_unaffected(self):
        assert resolve_activation(None) is keras.activations.linear
        assert resolve_activation("relu") is keras.activations.relu
        assert resolve_activation(keras.activations.silu) is keras.activations.silu


# ---------------------------------------------------------------------------
# plan-2026-12-09T143156-1f87a838 step 1: the shared foundation helpers.
# Reached through the module object so a missing helper fails ONE test with an
# AttributeError instead of failing the import of this whole file.
# ---------------------------------------------------------------------------

import ast
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import tensorflow as tf

from tests.layer_naming import PublicAutoName
from dl_techniques.layers.activations import common
from dl_techniques.utils.dtype_policy import accumulation_dtype


class _TorchStyleDtype:
    """What ``torch.float16`` looks like to this package: no ``.name``, and a
    ``str`` that carries the backend prefix."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __str__(self) -> str:
        return self._text


class _NamedDtype:
    """A dtype object whose ``.name`` itself carries a backend prefix."""

    name = "torch.bfloat16"


class TestDtypeName:
    """``dtype_name`` turns any backend's dtype spelling into a bare name."""

    @pytest.mark.parametrize(
        "spelling, expected",
        [
            (tf.float16, "float16"),
            (tf.float32, "float32"),
            (tf.float64, "float64"),
            (tf.int32, "int32"),
            (np.dtype("float64"), "float64"),
            ("bfloat16", "bfloat16"),
            ("float32", "float32"),
        ],
    )
    def test_known_spellings(self, spelling, expected):
        assert common.dtype_name(spelling) == expected

    def test_torch_style_str_drops_the_backend_prefix(self):
        # B6: on torch the old idiom returned "torch.float16", so widening
        # never fired.
        assert common.dtype_name(_TorchStyleDtype("torch.float16")) == "float16"

    def test_a_prefixed_name_attribute_is_stripped_too(self):
        assert common.dtype_name(_NamedDtype()) == "bfloat16"

    def test_returns_a_plain_str(self):
        assert type(common.dtype_name(tf.float32)) is str


class TestWidenedDtype:
    """Widen only: half precision goes to float32, nothing ever narrows."""

    def test_torch_style_float16_widens_to_float32(self):
        # B6: this is the claim that was false for the inline idiom.
        assert common.widened_dtype(_TorchStyleDtype("torch.float16")) == "float32"

    @pytest.mark.parametrize(
        "spelling, expected",
        [
            (tf.float16, "float32"),
            ("float16", "float32"),
            (tf.bfloat16, "float32"),
            ("bfloat16", "float32"),
            (tf.float32, "float32"),
            (tf.float64, "float64"),
            ("float64", "float64"),
            (np.dtype("float64"), "float64"),
        ],
    )
    def test_float_dtypes(self, spelling, expected):
        assert common.widened_dtype(spelling) == expected

    @pytest.mark.parametrize(
        "spelling, expected",
        [("int32", "int32"), (tf.int32, "int32"), ("bool", "bool"), (tf.int64, "int64")],
    )
    def test_non_float_names_pass_through_unchanged(self, spelling, expected):
        # Today's contract: an integer dtype is not widened and not rejected.
        assert common.widened_dtype(spelling) == expected

    @pytest.mark.parametrize("name", ["float16", "bfloat16", "float32", "float64"])
    def test_agrees_with_the_repo_wide_accumulation_rule(self, name):
        assert common.widened_dtype(name) == accumulation_dtype(name)


class TestFloatingDtypeName:
    """A floating dtype keeps its own name; anything else becomes the default."""

    @pytest.mark.parametrize(
        "spelling, expected",
        [
            (tf.float16, "float16"),
            ("bfloat16", "bfloat16"),
            (tf.float32, "float32"),
            (np.dtype("float64"), "float64"),
            (_TorchStyleDtype("torch.float16"), "float16"),
        ],
    )
    def test_a_floating_dtype_is_returned_by_name(self, spelling, expected):
        assert common.floating_dtype_name(spelling, "float32") == expected

    @pytest.mark.parametrize(
        "spelling", [tf.int32, "int64", "uint8", "bool", np.dtype("int16"), tf.bool]
    )
    def test_anything_else_becomes_the_default(self, spelling):
        assert common.floating_dtype_name(spelling, "float32") == "float32"
        assert common.floating_dtype_name(spelling, "float16") == "float16"

    def test_the_default_is_returned_as_given_and_not_widened(self):
        assert common.floating_dtype_name("int32", "float16") == "float16"

    def test_returns_a_plain_str(self):
        assert type(common.floating_dtype_name(tf.float32, "float32")) is str


class TestValidateAxisArg:
    def test_accepts_a_python_int_and_returns_it(self):
        out = common.validate_axis_arg("axis", -2)
        assert out == -2 and type(out) is int

    def test_accepts_a_numpy_integer_and_returns_a_python_int(self):
        out = common.validate_axis_arg("axis", np.int64(1))
        assert out == 1 and type(out) is int

    @pytest.mark.parametrize("bad", [True, False, np.bool_(True)])
    def test_rejects_a_bool(self, bad):
        with pytest.raises(common.ActivationArgumentTypeError, match="axis must be an integer"):
            common.validate_axis_arg("axis", bad)

    @pytest.mark.parametrize("bad", [1.0, "1", [1], np.float32(1.0)])
    def test_rejects_non_integers(self, bad):
        with pytest.raises(common.ActivationArgumentTypeError, match="axis must be an integer"):
            common.validate_axis_arg("axis", bad)

    def test_none_is_rejected_unless_allowed(self):
        with pytest.raises(common.ActivationArgumentTypeError, match="axis must be an integer"):
            common.validate_axis_arg("axis", None)
        assert common.validate_axis_arg("axis", None, allow_none=True) is None

    def test_allow_none_still_rejects_a_bool(self):
        with pytest.raises(common.ActivationArgumentTypeError):
            common.validate_axis_arg("axis", True, allow_none=True)

    def test_the_name_argument_reaches_the_message(self):
        with pytest.raises(common.ActivationArgumentTypeError, match="head_axis must be an integer"):
            common.validate_axis_arg("head_axis", 1.5)


class TestCheckAxis:
    @pytest.mark.parametrize("axis, rank, expected", [(0, 3, 0), (2, 3, 2), (-1, 3, 2), (-3, 3, 0)])
    def test_in_range_returns_the_normalized_axis(self, axis, rank, expected):
        assert common.check_axis(axis, rank) == expected

    def test_a_shape_is_read_for_its_rank(self):
        assert common.check_axis(-1, (2, None, 5)) == 2

    @pytest.mark.parametrize("axis", [3, -4, 10])
    def test_out_of_range_raises(self, axis):
        with pytest.raises(common.ActivationArgumentError):
            common.check_axis(axis, 3)

    def test_message_with_a_shape_is_the_one_the_layers_already_use(self):
        with pytest.raises(ValueError) as caught:
            common.check_axis(5, (2, 3, 4))
        assert str(caught.value) == (
            "axis=5 is out of range for an input of rank 3 (shape (2, 3, 4)); "
            "axis must be in [-3, 2]"
        )

    def test_message_with_a_bare_rank_has_no_shape(self):
        with pytest.raises(ValueError) as caught:
            common.check_axis(-4, 3)
        assert str(caught.value) == (
            "axis=-4 is out of range for an input of rank 3; axis must be in [-3, 2]"
        )

    def test_name_argument_is_used_in_the_message(self):
        with pytest.raises(ValueError, match=r"head_axis=7 is out of range .*head_axis must be in"):
            common.check_axis(7, (2, 3), name="head_axis")

    def test_agrees_with_axis_is_in_range_for_every_axis(self):
        for rank in range(1, 5):
            for axis in range(-rank - 2, rank + 2):
                if common.axis_is_in_range(axis, rank):
                    assert common.check_axis(axis, rank) == common.normalize_axis(axis, rank)
                else:
                    with pytest.raises(ValueError):
                        common.check_axis(axis, rank)


class TestRequireBool:
    @pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False)])
    def test_accepts_a_bool_and_returns_a_python_bool(self, value):
        out = common.require_bool("flag", value)
        assert out is bool(value)

    @pytest.mark.parametrize("bad", [1, 0, 1.0, "True", None, [True]])
    def test_rejects_everything_else(self, bad):
        with pytest.raises(common.ActivationArgumentTypeError, match="flag must be a bool"):
            common.require_bool("flag", bad)


class TestErrorClasses:
    def test_base_error_is_a_value_error_only(self):
        assert issubclass(common.ActivationArgumentError, ValueError)
        assert not issubclass(common.ActivationArgumentError, TypeError)

    def test_type_error_class_is_caught_by_both_builtins(self):
        assert issubclass(common.ActivationArgumentTypeError, common.ActivationArgumentError)
        for builtin in (ValueError, TypeError):
            with pytest.raises(builtin):
                raise common.ActivationArgumentTypeError("x")

    def test_base_error_is_not_caught_as_type_error(self):
        with pytest.raises(common.ActivationArgumentError):
            try:
                raise common.ActivationArgumentError("x")
            except TypeError:  # pragma: no cover - must not be reached
                pytest.fail("ActivationArgumentError must not be a TypeError")


def _Doubler():
    """Build the dummy layer lazily so a missing mixin fails one test, not the
    import of this file."""

    class Doubler(common.ElementwiseActivationMixin, keras.layers.Layer):
        def call(self, inputs):
            return inputs * 2.0

    return Doubler()


class _PlainDoubler(PublicAutoName, keras.layers.Layer):
    """The control: the same layer without the mixin."""

    def call(self, inputs):
        return inputs * 2.0

    def compute_output_shape(self, input_shape):
        return input_shape


class TestElementwiseActivationMixin:
    """The mixin carries an implicit Keras mask through and keeps the shape."""

    def test_supports_masking_is_true(self):
        assert _Doubler().supports_masking is True

    def test_compute_mask_returns_the_incoming_mask(self):
        layer = _Doubler()
        mask = np.array([[True, False, True]])
        x = np.ones((1, 3), dtype="float32")
        assert layer.compute_mask(x, mask) is mask
        assert layer.compute_mask(x, None) is None

    def test_compute_output_shape_is_the_identity_on_an_unbuilt_layer(self):
        layer = _Doubler()
        assert not layer.built
        assert layer.compute_output_shape((None, 7, 3)) == (None, 7, 3)

    def test_a_mask_from_an_embedding_survives_without_a_warning(self):
        tokens = keras.Input((5,), dtype="int32")
        embedded = keras.layers.Embedding(10, 4, mask_zero=True)(tokens)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = _Doubler()(embedded)
        assert getattr(out, "_keras_mask", None) is not None

    def test_the_eager_mask_values_are_the_embeddings(self):
        tokens = keras.Input((5,), dtype="int32")
        out = _Doubler()(keras.layers.Embedding(10, 4, mask_zero=True)(tokens))
        model = keras.Model(tokens, out)
        result = model(np.array([[1, 0, 2, 0, 3]], dtype="int32"))
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(result._keras_mask),
            [[True, False, True, False, True]],
        )

    def test_control_without_the_mixin_drops_the_mask_and_warns(self):
        # Proves the warning test above can fail: the same layer minus the
        # mixin warns, and pytest escalates UserWarning to an error.
        tokens = keras.Input((5,), dtype="int32")
        embedded = keras.layers.Embedding(10, 4, mask_zero=True)(tokens)
        with pytest.warns(UserWarning, match="does not support masking"):
            _PlainDoubler()(embedded)

    def test_the_mixin_defines_no_repr(self):
        # D-015: the mixin adds no __repr__; the Keras default stays.
        assert "__repr__" not in vars(common.ElementwiseActivationMixin)


class TestTheMixinAdopters:
    """Step 10 of plan-2026-12-09T143156-1f87a838: the element-wise layers carry the mixin."""

    @staticmethod
    def _adopters():
        from dl_techniques.layers.activations.basis_function import BasisFunction
        from dl_techniques.layers.activations.differentiable_step import DifferentiableStep
        from dl_techniques.layers.activations.expanded_activations import BaseActivation
        from dl_techniques.layers.activations.golu import GoLU
        from dl_techniques.layers.activations.hard_sigmoid import HardSigmoid
        from dl_techniques.layers.activations.hard_swish import HardSwish
        from dl_techniques.layers.activations.mish import Mish, SaturatedMish
        from dl_techniques.layers.activations.relu_k import ReLUK
        from dl_techniques.layers.activations.squash import SquashLayer
        return [
            BasisFunction, BaseActivation, DifferentiableStep, GoLU, HardSigmoid,
            HardSwish, Mish, ReLUK, SaturatedMish, SquashLayer,
        ]

    def test_each_listed_class_has_the_mixin_before_the_keras_base(self) -> None:
        for cls in self._adopters():
            mro = cls.__mro__
            assert common.ElementwiseActivationMixin in mro, cls
            assert mro.index(common.ElementwiseActivationMixin) < mro.index(keras.layers.Layer), cls

    def test_the_gated_layers_inherit_it_through_base_activation(self) -> None:
        from dl_techniques.layers.activations import expanded_activations as ea
        for cls in (ea.GELU, ea.SiLU, ea.xATLU, ea.xGELU, ea.xSiLU, ea.EluPlusOne):
            assert issubclass(cls, common.ElementwiseActivationMixin), cls

    def test_the_adopters_do_not_repeat_the_mixins_identity_shape_rule(self) -> None:
        # A shape-preserving layer without an axis check gets compute_output_shape
        # from the mixin; only the two with an axis check override it.
        with_axis_check = {"DifferentiableStep", "SquashLayer"}
        for cls in self._adopters():
            assert ("compute_output_shape" in vars(cls)) == (cls.__name__ in with_axis_check), cls


class TestTheCustomReprs:
    """D-015: a custom ``__repr__`` goes unless a test asserts it.

    The plan listed four deletions (``ReLUK``, ``Mish``, ``SaturatedMish``,
    ``SquashLayer``) on the premise that none is asserted. ``ReLUK`` is
    (``tests/test_layers/test_relu_k.py::TestReLUK::test_repr_method``), so it stays
    with the three the plan already kept (D-032 records the deviation).
    """

    def test_the_three_unasserted_are_deleted(self) -> None:
        from dl_techniques.layers.activations.mish import Mish, SaturatedMish
        from dl_techniques.layers.activations.squash import SquashLayer
        for cls in (Mish, SaturatedMish, SquashLayer):
            assert "__repr__" not in vars(cls), cls

    def test_the_four_asserted_ones_stay(self) -> None:
        from dl_techniques.layers.activations.basis_function import BasisFunction
        from dl_techniques.layers.activations.relu_k import ReLUK
        from dl_techniques.layers.activations.soft_value_range import SoftValueRange
        from dl_techniques.layers.activations.thresh_max import ThreshMax
        for cls in (BasisFunction, ReLUK, SoftValueRange, ThreshMax):
            assert "__repr__" in vars(cls), cls


# ---------------------------------------------------------------------------
# The dtype-idiom census. Each later step removes its module from the
# allowlist in the same commit; success criterion 7 is an empty allowlist.
# ---------------------------------------------------------------------------

_PACKAGE_DIR = (
    pathlib.Path(__file__).resolve().parents[3]
    / "src" / "dl_techniques" / "layers" / "activations"
)

_DTYPE_NAMES = frozenset({"float16", "bfloat16", "float32", "float64"})

#: Package modules that still spell the inline dtype idiom or a dtype string
#: compare. Exact: a module missing here but spelling the idiom fails, and so
#: does a module listed here that no longer spells it. ``common.py`` is the
#: home of the helpers and is not scanned.
#: ``monotonicity_layer`` is NOT here although the plan's step 1 text listed
#: it: it spells no dtype idiom today (it never widens); step 13 adds the
#: widening through ``widened_dtype``.
#: Empty since step 12 of plan-2026-12-09T143156-1f87a838 (``soft_value_range``
#: moved to ``dtype_name`` and ``widened_dtype``): success criterion 7.
INLINE_DTYPE_IDIOM_ALLOWLIST: frozenset = frozenset()


def _source_of(node: ast.AST) -> str:
    return ast.unparse(node)


def _is_name_or_str_idiom(node: ast.AST) -> bool:
    """``getattr(d, "name", None) or str(d)`` (the BoolOp, any operand order)."""
    if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)):
        return False
    has_getattr = any(
        isinstance(v, ast.Call)
        and isinstance(v.func, ast.Name) and v.func.id == "getattr"
        and len(v.args) >= 2
        and isinstance(v.args[1], ast.Constant) and v.args[1].value == "name"
        for v in node.values
    )
    has_str = any(
        isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "str"
        for v in node.values
    )
    return has_getattr and has_str


def _is_dtype_string_compare(node: ast.AST) -> bool:
    """A comparison of something dtype-like against a dtype-name string, or a
    tuple/list/set of them (``x == "float16"``, ``name in ("float16", ...)``)."""
    if not isinstance(node, ast.Compare):
        return False
    operands = [node.left, *node.comparators]

    def holds_dtype_names(operand: ast.AST) -> bool:
        if isinstance(operand, ast.Constant):
            return operand.value in _DTYPE_NAMES
        if isinstance(operand, (ast.Tuple, ast.List, ast.Set)):
            return any(holds_dtype_names(e) for e in operand.elts)
        return False

    if not any(holds_dtype_names(o) for o in operands):
        return False
    return any(
        not holds_dtype_names(o) and "dtype" in _source_of(o)
        for o in operands
    )


def spells_the_inline_dtype_idiom(source: str) -> bool:
    """Report whether the CODE of ``source`` (not its docstrings or comments)
    spells the inline dtype idiom or a dtype string compare."""
    tree = ast.parse(source)
    return any(
        _is_name_or_str_idiom(node) or _is_dtype_string_compare(node)
        for node in ast.walk(tree)
    )


def _modules_spelling_the_idiom() -> frozenset:
    found = set()
    for path in sorted(_PACKAGE_DIR.glob("*.py")):
        if path.stem in ("common", "__init__"):
            continue
        if spells_the_inline_dtype_idiom(path.read_text(encoding="utf-8")):
            found.add(path.stem)
    return frozenset(found)


class TestInlineDtypeIdiomCensus:
    def test_the_allowlist_is_empty(self):
        """Success criterion 7: no package module spells the inline idiom."""
        assert INLINE_DTYPE_IDIOM_ALLOWLIST == frozenset()

    def test_the_modules_spelling_the_idiom_are_exactly_the_allowlist(self):
        found = _modules_spelling_the_idiom()
        assert found == INLINE_DTYPE_IDIOM_ALLOWLIST, (
            f"new spellers (adopt common.widened_dtype/dtype_name instead): "
            f"{sorted(found - INLINE_DTYPE_IDIOM_ALLOWLIST)}; "
            f"listed but clean (delete from the allowlist): "
            f"{sorted(INLINE_DTYPE_IDIOM_ALLOWLIST - found)}"
        )

    # The detector is checked on synthetic sources so an empty finding can
    # never mean "the scanner sees nothing".
    @pytest.mark.parametrize(
        "source",
        [
            'n = getattr(x.dtype, "name", None) or str(x.dtype)\n',
            'n = str(x.dtype) or getattr(x.dtype, "name", None)\n',
            'if input_dtype in ("float16", "bfloat16"):\n    pass\n',
            'if self.compute_dtype == "float16":\n    pass\n',
            'cap = 600.0 if work_dtype == "float64" else 80.0\n',
        ],
    )
    def test_detector_flags_each_spelling(self, source):
        assert spells_the_inline_dtype_idiom(source)

    @pytest.mark.parametrize(
        "source",
        [
            '"""getattr(d, "name", None) or str(d) and dtype == "float16"."""\n',
            '# n = getattr(d, "name", None) or str(d)\nx = 1\n',
            'n = common.widened_dtype(x.dtype)\n',
            'mode = "float16"\nok = mode == "float16"\n',
            'ok = kind == "float16"\n',
        ],
    )
    def test_detector_ignores_docstrings_comments_and_unrelated_compares(self, source):
        assert not spells_the_inline_dtype_idiom(source)

    def test_common_py_is_the_home_and_is_not_on_the_allowlist(self):
        assert "common" not in INLINE_DTYPE_IDIOM_ALLOWLIST


# ---------------------------------------------------------------------------
# D-007 import-cycle check: common.py imports utils.dtype_policy, so both
# import orders must work in a fresh process.
# ---------------------------------------------------------------------------

class TestNoImportCycle:
    @pytest.mark.parametrize(
        "first",
        [
            "dl_techniques.layers.activations",
            "dl_techniques.layers.attention",
            "dl_techniques.layers.activations.common",
        ],
    )
    def test_fresh_process_import_order(self, first):
        code = f"import {first}; import dl_techniques.layers.activations, dl_techniques.layers.attention"
        done = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True, text=True, timeout=300,
            env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3"},
        )
        assert done.returncode == 0, done.stderr[-2000:]


# ---------------------------------------------------------------------------
# plan-2026-12-09T143156-1f87a838 step 11: the two slope helpers, each with
# exactly two call sites (ThreshMax and DifferentiableStep).
# ---------------------------------------------------------------------------

import logging


class TestConstantInitializerValue:
    """`constant_initializer_value(initializer)`: the one number an initializer
    writes into every element, or `None` when it is not a constant."""

    @pytest.mark.parametrize(
        "initializer, expected",
        [
            (keras.initializers.Constant(3.0), 3.0),
            (keras.initializers.Constant(2), 2.0),
            (keras.initializers.Zeros(), 0.0),
            (keras.initializers.Ones(), 1.0),
            ("zeros", 0.0),
            ("ones", 1.0),
            (keras.initializers.serialize(keras.initializers.Constant(7.5)), 7.5),
        ],
    )
    def test_a_constant_gives_its_value_as_a_float(self, initializer, expected):
        value = common.constant_initializer_value(initializer)
        assert value == expected
        assert type(value) is float

    @pytest.mark.parametrize(
        "initializer",
        [
            None,
            "glorot_uniform",
            keras.initializers.RandomNormal(seed=1),
            keras.initializers.Constant(np.arange(3, dtype="float32")),
        ],
    )
    def test_anything_else_gives_none(self, initializer):
        assert common.constant_initializer_value(initializer) is None


class TestWarnIfUnboundedReward:
    """`warn_if_unbounded_reward(layer_name, regularizer, constraint)`: a negative
    coefficient rewards a bigger weight, and only a finite ceiling stops it."""

    @staticmethod
    def _call(regularizer, constraint, caplog):
        caplog.clear()
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            with caplog.at_level(logging.WARNING, logger="dl"):
                warned = common.warn_if_unbounded_reward("Probe", regularizer, constraint)
        assert not [w for w in emitted if issubclass(w.category, UserWarning)]
        logged = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert bool(logged) == warned
        return warned, logged

    def test_a_negative_coefficient_without_a_ceiling_warns_once_naming_the_layer(self, caplog):
        from dl_techniques.constraints.value_range_constraint import ValueRangeConstraint
        from dl_techniques.regularizers.l2_custom import L2_custom
        warned, logged = self._call(L2_custom(-1e-3), ValueRangeConstraint(1.0), caplog)
        assert warned and len(logged) == 1
        assert "Probe" in logged[0].getMessage()
        assert "ceiling" in logged[0].getMessage()

    def test_no_constraint_at_all_is_no_ceiling(self, caplog):
        from dl_techniques.regularizers.l2_custom import L2_custom
        assert self._call(L2_custom(-1e-3), None, caplog)[0]

    def test_a_negative_l1_factor_counts_and_nonneg_is_no_ceiling(self, caplog):
        # Keras L1 and L2 refuse a negative factor, so a stub carries the attribute.
        class _Reward:
            l1 = -1e-3

        assert self._call(_Reward(), keras.constraints.NonNeg(), caplog)[0]

    def test_a_finite_ceiling_is_quiet(self, caplog):
        from dl_techniques.constraints.value_range_constraint import ValueRangeConstraint
        from dl_techniques.regularizers.l2_custom import L2_custom
        assert not self._call(L2_custom(-1e-3), ValueRangeConstraint(1.0, 10.0), caplog)[0]

    @pytest.mark.parametrize("regularizer", [None, "positive", "zero"])
    def test_a_non_negative_regularizer_is_quiet(self, regularizer, caplog):
        from dl_techniques.regularizers.l2_custom import L2_custom
        chosen = {None: None, "positive": L2_custom(1e-3), "zero": L2_custom(0.0)}[regularizer]
        assert not self._call(chosen, None, caplog)[0]


class TestTheSlopeHelpersHaveExactlyTwoCallSites:
    """Each helper is shared by `ThreshMax` and `DifferentiableStep` and by nothing else."""

    @staticmethod
    def _call_sites(helper: str):
        sites = []
        for path in sorted(_PACKAGE_DIR.glob("*.py")):
            if path.stem == "common":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    func = node.func
                    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                    if name == helper:
                        sites.append(path.name)
        return sites

    @pytest.mark.parametrize("helper", ["constant_initializer_value", "warn_if_unbounded_reward"])
    def test_the_helper_is_called_once_by_each_slope_layer(self, helper):
        assert sorted(self._call_sites(helper)) == ["differentiable_step.py", "thresh_max.py"]
