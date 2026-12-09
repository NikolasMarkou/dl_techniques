"""
Test suite for the activation factory's strict-drop guard
(`layers/activations/factory.py`).

Covers N-01 of plan-2026-08-18T140459-7991552f:

- an undeclared kwarg is rejected with a NAMED, factory-level message carrying
  ``STRICT_DROPPED_KEY_MARKER``;
- base ``keras.layers.Layer`` kwargs (``trainable``, ``dtype``) are exempted and
  still build -- the non-regression pin, because these DID build before the
  hardening and a strict-to-registry-keys-only check would have broken them;
- the strict-drop marker literal and the Keras base-parameter set are identical
  in every ``src`` module that defines them (found by a walk, not a list).

Registry-vs-constructor DRIFT is deliberately NOT re-tested here. It already has a
home: `tests/test_layers/test_factory_registry_drift.py` covers `activations`
(and now `sampling`) in all three directions -- missing, phantom, and mismatched
defaults -- with wrapper resolution this file could not reproduce. A second copy
would be the duplication this plan exists to remove.

WHAT THIS SUITE DOES NOT CLAIM. The plan premise was that
``create_activation_layer``'s ``or k in kwargs`` filter clause let an undeclared
kwarg through SILENTLY. Measured at HEAD, it did not: Keras 3's own
``Layer.__init__`` already raised ``Unrecognized keyword arguments passed to
Mish`` for ``create_activation_layer('mish', bogus_param=1)``. The unreachable
filter was real; the silent construction was not. What changed is the QUALITY and
the ORIGIN of the diagnostic (named type, named keys, the accepted set) plus the
registry-drift door -- so the assertions below pin the message, not a
before/after behavioural difference that does not exist. See decisions.md D-017.
"""

import inspect
import logging
import typing

import keras
import numpy as np
import pytest

from tests.layer_naming import PublicAutoName
from dl_techniques.layers.activations.factory import (
    ACTIVATION_REGISTRY,
    STRICT_DROPPED_KEY_MARKER,
    ActivationType,
    _KERAS_BASE_PARAMS,
    _OPTIONAL_OVERRIDES,
    _derive_optional_params,
    create_activation_layer,
    resolve_activation_layer,
    validate_activation_config,
)


class TestStrictDroppedKeys:
    """Pins N-01: undeclared kwargs raise a named factory-level error."""

    @pytest.mark.parametrize("activation_type", sorted(ACTIVATION_REGISTRY))
    def test_undeclared_kwarg_raises_with_marker(self, activation_type):
        """Every registered type rejects an undeclared key by the same rule.

        Parameterized over the WHOLE registry rather than a hand-picked sample:
        a check that only visits three types cannot see a registry entry added
        later, which is the drift this guard exists to stop.
        """
        # `match=` is NOT used: the marker literal contains `(s)`, which the
        # regex engine reads as a capture group, so `match=` would silently
        # test for "parameters" and fail against the real message. The sibling
        # factories' suites assert containment for the same reason.
        with pytest.raises(ValueError) as exc:
            create_activation_layer(
                activation_type, definitely_not_an_activation_argument=1
            )
        assert STRICT_DROPPED_KEY_MARKER in str(exc.value), str(exc.value)

    def test_message_names_the_type_the_key_and_the_accepted_set(self):
        """A diagnostic that does not say WHAT is accepted is not a diagnostic.

        This is the whole value of the change (the pre-existing Keras message
        named neither the factory nor the registry), so it is asserted directly
        rather than inferred from the fact that something raised.
        """
        with pytest.raises(ValueError) as exc:
            create_activation_layer('mish', bogus_param=1)
        message = str(exc.value)
        assert "create_activation_layer('mish')" in message
        assert "bogus_param" in message
        assert "Mish" in message
        assert "accepts only" in message

    @pytest.mark.parametrize("base_param, value", [
        ("trainable", False),
        ("dtype", "float32"),
    ])
    def test_keras_base_params_are_exempt_and_still_build(self, base_param, value):
        """NON-REGRESSION pin, not a feature test.

        Both of these built at HEAD (measured). A hardening step that tightened
        the filter to registry keys only would have broken them, turning a
        guard into a regression. If someone later removes the
        `_KERAS_BASE_PARAMS` exemption, this fails.
        """
        layer = create_activation_layer('mish', **{base_param: value})
        assert isinstance(layer, keras.layers.Layer)

    def test_declared_params_still_reach_the_layer(self):
        """The guard must not reject what the registry declares.

        Without this the suite would be satisfied by a factory that rejects
        EVERYTHING -- the classic vacuous-guard shape.
        """
        layer = create_activation_layer('relu_k', k=5)
        assert layer.k == 5

    def test_unknown_activation_type_keeps_its_own_error(self):
        """The strict block must fall through for an unregistered type.

        `ACTIVATION_REGISTRY.get()` returns None there, so the existing
        `validate_activation_config` message (which lists the available types)
        is what a caller sees. Pinned because the strict check runs first and
        could easily have swallowed it.
        """
        with pytest.raises(ValueError, match="Unknown activation type"):
            create_activation_layer('not_a_real_activation')

    def test_resolve_activation_layer_inherits_the_guard(self):
        """`resolve_activation_layer` delegates for registry types.

        It is the wrapper most call sites actually use, so the guard has to be
        reachable through it or 28 of the 28 measured call sites bypass it.
        """
        with pytest.raises(ValueError) as exc:
            resolve_activation_layer('mish', bogus_param=1)
        assert STRICT_DROPPED_KEY_MARKER in str(exc.value), str(exc.value)

    def test_plain_keras_activation_path_is_untouched(self):
        """`resolve_activation_layer('sigmoid')` never enters the factory."""
        layer = resolve_activation_layer('sigmoid')
        assert isinstance(layer, keras.layers.Activation)

    def test_marker_is_identical_in_every_factory(self):
        """Every copy of the marker literal in ``src`` must stay in lockstep.

        `STRICT_DROPPED_KEY_MARKER` is defined once per strict factory because
        every candidate shared home is either a peer package -- importing one
        factory from another drags its whole layer tree into the importer's
        graph -- or a new module. A hand-maintained "keep these equal"
        invariant is a defect; this test is what makes it not one. It FINDS the
        copies (a module-level assignment in any ``src`` file) instead of
        listing them: the earlier hand list named five and missed the ssm and
        adapters copies (plan-2026-10-14T062616-81938e81 D-200).
        """
        copies = _module_level_literals("STRICT_DROPPED_KEY_MARKER")
        assert len(copies) >= 8, f"the walk found only {sorted(copies)}"
        assert "layers/sequence_pooling/factory.py" in copies
        assert set(copies.values()) == {STRICT_DROPPED_KEY_MARKER}, (
            f"the strict-drop marker has drifted between factories: {copies}"
        )

    def test_keras_base_param_set_is_identical_in_every_factory(self):
        """Every copy of `_KERAS_BASE_PARAMS` in ``src`` is the same set.

        Same lockstep argument as the marker above, same reason it is found
        by a walk instead of trusted to a list.
        """
        copies = _module_level_literals("_KERAS_BASE_PARAMS")
        assert len(copies) >= 5, f"the walk found only {sorted(copies)}"
        assert "layers/sequence_pooling/factory.py" in copies
        assert set(copies.values()) == {_KERAS_BASE_PARAMS}, (
            f"the Keras base-parameter set has drifted between factories: {copies}"
        )


class _InjectedProbe(PublicAutoName, keras.layers.Layer):
    """A hand-built registry entry's class: one optional argument, identity forward."""

    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        self.scale = scale

    def call(self, inputs):
        return inputs


class TestTheFactoryValidatesByConstruction:
    """Step 3 of plan-2026-12-09T143156-1f87a838 (DN6, DN10, C2, B8d).

    ``validate_activation_config`` no longer restates each constructor's checks:
    it builds the class with the merged parameters and discards it, so a
    constructor rule is enforced by the factory without a second copy of it.
    """

    @pytest.mark.parametrize("bad", [["mish"], {"a": 1}, 3, None, ("mish",)])
    def test_a_non_string_type_is_a_value_error(self, bad):
        """B8d: an unhashable identifier used to escape as ``TypeError``."""
        with pytest.raises(ValueError):
            create_activation_layer(bad)
        with pytest.raises(ValueError):
            validate_activation_config(bad)

    @pytest.mark.parametrize("activation_type, kwargs", [
        # Each of these passed the old hand-written validation and was refused
        # only later, by the constructor, inside create_activation_layer.
        ("hierarchical_routing", {"output_dim": 4, "mode": "bogus"}),
        ("scalable_softmax", {"min_length": 0.5}),
        ("differentiable_step", {"shift_initializer": "bogus"}),
    ])
    def test_validate_refuses_what_the_constructor_refuses(
            self, activation_type, kwargs):
        with pytest.raises((ValueError, TypeError)):
            validate_activation_config(activation_type, **kwargs)
        with pytest.raises(ValueError):
            create_activation_layer(activation_type, **kwargs)

    def test_validate_accepts_what_the_constructor_accepts(self):
        """The old copy refused a numpy integer axis the class takes."""
        validate_activation_config("scalable_softmax", axis=np.int64(-1))
        layer = create_activation_layer("scalable_softmax", axis=np.int64(-1))
        assert layer.axis == -1

    def test_validate_still_checks_the_two_generic_rules(self):
        with pytest.raises(ValueError, match="Unknown activation type"):
            validate_activation_config("not_a_real_activation")
        with pytest.raises(ValueError, match="Missing required parameter 'min_value'"):
            validate_activation_config("soft_value_range")
        assert validate_activation_config("soft_value_range", min_value=0.0) is None

    def test_a_hand_built_registry_entry_still_builds(self, monkeypatch):
        """Two other test files install an entry like this one (plain dict, shape fixed)."""
        monkeypatch.setitem(ACTIVATION_REGISTRY, "__injected_probe__", {
            "class": _InjectedProbe,
            "description": "test-only",
            "required_params": [],
            "optional_params": {"scale": 2.0},
            "use_case": "test-only",
        })
        assert create_activation_layer("__injected_probe__").scale == 2.0
        assert create_activation_layer("__injected_probe__", scale=3.0).scale == 3.0
        with pytest.raises(ValueError, match="scale must be positive"):
            create_activation_layer("__injected_probe__", scale=-1.0)
        with pytest.raises(ValueError, match="scale must be positive"):
            validate_activation_config("__injected_probe__", scale=-1.0)
        with pytest.raises(ValueError) as exc:
            create_activation_layer("__injected_probe__", bogus=1)
        assert STRICT_DROPPED_KEY_MARKER in str(exc.value)

    def test_the_constructor_error_is_re_raised_as_a_value_error(self):
        """The contract of ``create_activation_layer`` is unchanged: ValueError only."""
        with pytest.raises(ValueError, match="Failed to create differentiable_step layer") as exc:
            create_activation_layer("differentiable_step", axis="x")
        assert isinstance(exc.value.__cause__, TypeError)
        with pytest.raises(TypeError):
            validate_activation_config("differentiable_step", axis="x")

    def test_a_failure_logs_no_error_record(self, caplog):
        """The exception carries the message; logging it as well reported it twice."""
        with caplog.at_level(logging.DEBUG, logger="dl"):
            with pytest.raises(ValueError):
                create_activation_layer("differentiable_step", axis="x")
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    def test_construction_logs_at_debug_not_info(self, caplog):
        with caplog.at_level(logging.INFO, logger="dl"):
            create_activation_layer("mish")
        assert not [r for r in caplog.records if "Creating" in r.getMessage()]
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="dl"):
            create_activation_layer("mish")
        assert [r for r in caplog.records
                if "Creating mish" in r.getMessage() and r.levelno == logging.DEBUG]


class TestTheRegistryDerivesItsOptionalParams:
    """C2: ``optional_params`` comes from each constructor's signature at import."""

    def test_activation_type_is_exactly_the_registry_keys(self):
        """N5, D-020: a test, not an import-time assert."""
        assert set(typing.get_args(ActivationType)) == set(ACTIVATION_REGISTRY)

    def test_the_derivation_reads_a_signature(self):
        class Synthetic(keras.layers.Layer):
            def __init__(self, needed, a=1, b=None, *, c="x", name=None,
                         dtype=None, **kwargs):
                super().__init__(name=name, dtype=dtype, **kwargs)

        assert _derive_optional_params(Synthetic, ["needed"], {}) == {
            "a": 1, "b": None, "c": "x",
        }
        assert _derive_optional_params(Synthetic, ["needed"], {"a": 2}) == {
            "a": 2, "b": None, "c": "x",
        }

    def test_an_override_for_a_missing_parameter_fails_loudly(self):
        """A typo in the override table must not become a silent no-op."""
        with pytest.raises(ValueError, match="zzz"):
            _derive_optional_params(_InjectedProbe, [], {"zzz": 1})

    def test_a_required_parameter_is_never_optional(self):
        derived = _derive_optional_params(_InjectedProbe, ["scale"], {})
        assert "scale" not in derived

    def test_every_registry_class_default_reaches_its_entry(self):
        """Every named constructor argument with a default is in the entry, with that default.

        The drift guard compares the two sides too, but it is blind to a
        derivation that returned an empty dict; this reads the signature itself.
        """
        for key, info in ACTIVATION_REGISTRY.items():
            signature = inspect.signature(info["class"].__init__)
            for name, parameter in signature.parameters.items():
                if (name == "self" or name in _KERAS_BASE_PARAMS
                        or name in info["required_params"]
                        or parameter.kind in (parameter.VAR_KEYWORD,
                                              parameter.VAR_POSITIONAL)):
                    continue
                expected = _OPTIONAL_OVERRIDES.get(key, {}).get(name, parameter.default)
                assert info["optional_params"][name] == expected, (key, name)

    def test_each_override_is_live(self):
        """An override equal to the constructor default is dead weight; one for a
        key that is gone, or a parameter the class dropped, is a stale record."""
        assert _OPTIONAL_OVERRIDES, "an empty table means this test checks nothing"
        for key, overrides in _OPTIONAL_OVERRIDES.items():
            info = ACTIVATION_REGISTRY[key]
            defaults = {
                name: parameter.default
                for name, parameter in
                inspect.signature(info["class"].__init__).parameters.items()
            }
            for name, value in overrides.items():
                assert info["optional_params"][name] == value, (key, name)
                assert defaults[name] != value, (
                    f"{key}.{name}: the override equals the constructor default"
                )

    def test_the_trainable_door_keeps_output_dim_required_and_mode_trainable(self):
        info = ACTIVATION_REGISTRY["hierarchical_routing"]
        assert info["required_params"] == ["output_dim"]
        assert "output_dim" not in info["optional_params"]
        assert info["optional_params"]["mode"] == "trainable"
        assert ACTIVATION_REGISTRY["routing_probabilities"][
            "optional_params"]["mode"] == "deterministic"


def _module_level_literals(name):
    """``{path under src/dl_techniques: value}`` of every module-level ``name = <literal>``.

    A ``frozenset({...})`` call is read as the frozenset of its literal argument.
    """
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[3] / "src" / "dl_techniques"
    found = {}
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if name not in text:
            continue
        for node in ast.parse(text).body:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            if not any(isinstance(t, ast.Name) and t.id == name for t in targets):
                continue
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id == "frozenset"):
                literal = frozenset(ast.literal_eval(value.args[0]))
            else:
                literal = ast.literal_eval(value)
            found[path.relative_to(root).as_posix()] = literal
    return found


# ---------------------------------------------------------------------
# plan-2026-12-09T143156-1f87a838 step 14: B5, the fallback goes through the one resolver.
# Each test below was run RED against the parent commit (80ffaff19).
# ---------------------------------------------------------------------


class TestTheFallbackResolvesThroughTheOneResolver:
    """No raw ``"gelu"`` or ``"leaky_relu"`` string reaches ``keras.layers.Activation``."""

    def test_leaky_relu_is_the_exact_form_not_the_stock_kernel(self):
        from dl_techniques.layers.activations import exact_leaky_relu

        layer = resolve_activation_layer("leaky_relu")
        assert layer.activation is exact_leaky_relu
        assert layer.activation is not keras.activations.leaky_relu

    def test_the_result_is_still_a_plain_keras_activation_layer(self):
        for name in ("linear", "sigmoid", "leaky_relu", "gelu_tanh", "tanh", "softmax"):
            if name in ACTIVATION_REGISTRY:
                continue
            assert type(resolve_activation_layer(name)) is keras.layers.Activation, name
        assert type(resolve_activation_layer("linear")) is keras.layers.Activation

    def test_the_name_is_applied_on_the_fallback_path(self):
        assert resolve_activation_layer("leaky_relu", name="act_x").name == "act_x"

    def test_an_unknown_name_still_raises_a_value_error(self):
        with pytest.raises(ValueError, match="Could not interpret activation function identifier"):
            resolve_activation_layer("no_such_activation")

    def test_kwargs_are_still_dropped_with_a_warning_on_the_fallback(self, caplog):
        with caplog.at_level(logging.WARNING):
            layer = resolve_activation_layer("leaky_relu", axis=3)
        assert type(layer) is keras.layers.Activation
        assert any("Ignoring" in record.getMessage() for record in caplog.records)

    @pytest.mark.parametrize("name", ["leaky_relu", "gelu_tanh", "linear"])
    def test_the_layer_survives_a_keras_round_trip_with_equal_output(self, name, tmp_path):
        x = np.linspace(-3.0, 3.0, 24, dtype="float32").reshape(4, 6)
        model = keras.Sequential([keras.layers.Input((6,)), resolve_activation_layer(name)])
        path = tmp_path / f"{name}.keras"
        model.save(path)
        reloaded = keras.models.load_model(path)
        assert type(reloaded.layers[-1]) is keras.layers.Activation
        assert reloaded.layers[-1].activation is model.layers[-1].activation
        np.testing.assert_array_equal(np.asarray(model(x)), np.asarray(reloaded(x)))

    def test_the_stored_leaky_relu_applies_its_slope_in_float64(self):
        """The reason for the exact form (D-277): stock builds its slope in float32, so
        ``0.2`` applies as ``0.20000000298...`` at float64. The activation the layer holds
        must equal the float64 formula. (The fallback drops ``dtype=``, so the callable is
        what carries the claim, not the layer's compute dtype.)"""
        x_np = np.array([-1.0, -2.5, 0.0, 3.0], dtype="float64")
        activation = resolve_activation_layer("leaky_relu").activation
        got = np.asarray(activation(keras.ops.convert_to_tensor(x_np, dtype="float64")))
        np.testing.assert_array_equal(got, np.where(x_np > 0, x_np, 0.2 * x_np))
