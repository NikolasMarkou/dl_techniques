"""
Test suite for the normalization factory (`norms/factory.py`).

Covers:
- construct-all: every NormalizationType key builds a usable keras Layer.
- F1 (plan_2026-06-15_2485b951): validate_normalization_config accepts the
  band/GRN initializer+regularizer params (previously false-rejected).
- create_normalization_from_config round-trip.
- known validation failures still raise.
"""

import json

import keras
import numpy as np
import pytest
from keras import ops

from dl_techniques.constraints.value_range_constraint import ValueRangeConstraint
from dl_techniques.layers.norms.factory import (
    create_normalization_layer,
    create_normalization_from_config,
    validate_normalization_config,
    get_normalization_info,
)

ALL_TYPES = [
    "layer_norm", "batch_norm", "rms_norm", "mean_centered_rms_norm",
    "mean_centered_band_rms_norm", "mean_centered_adaptive_band_rms_norm",
    "band_rms", "adaptive_band_rms", "band_logit_norm", "global_response_norm",
    "logit_norm", "max_logit_norm", "decoupled_max_logit", "dml_plus_focal",
    "dml_plus_center", "dynamic_tanh", "energy_layer_norm", "qwen3_next_rms_norm",
]


class TestFactoryConstruction:
    @pytest.mark.parametrize("norm_type", ALL_TYPES)
    def test_construct_all(self, norm_type):
        layer = create_normalization_layer(norm_type, name=f"n_{norm_type}")
        assert isinstance(layer, keras.layers.Layer)

    def test_info_covers_all_types(self):
        info = get_normalization_info()
        # every factory-dispatchable type except the two Keras built-ins+aliases
        # is described; all 16 keys should be present.
        for t in ALL_TYPES:
            assert t in info, f"{t} missing from get_normalization_info()"

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError):
            create_normalization_layer("does_not_exist")

    def test_the_literal_and_the_registry_hold_the_same_keys(self):
        """The factory docs point at ``NormalizationType`` for the key list."""
        import typing

        from dl_techniques.layers.norms.factory import NormalizationType, _REGISTRY

        literal_keys = typing.get_args(NormalizationType)
        assert len(literal_keys) == len(set(literal_keys))
        assert set(literal_keys) == set(_REGISTRY)


class TestF1ValidateWhitelist:
    """Pins F1: regularizer/initializer params must be accepted by validate."""

    def test_band_rms_accepts_regularizer(self):
        assert validate_normalization_config(
            "band_rms",
            max_band_width=0.1,
            band_initializer="zeros",
            band_regularizer=keras.regularizers.L2(1e-5),
        )

    def test_adaptive_band_rms_accepts_regularizer(self):
        assert validate_normalization_config(
            "adaptive_band_rms",
            band_regularizer=keras.regularizers.L1(1e-4),
        )

    def test_grn_accepts_regularizers(self):
        assert validate_normalization_config(
            "global_response_norm",
            gamma_regularizer=keras.regularizers.L2(1e-5),
            beta_regularizer=None,
            activity_regularizer=None,
        )

    def test_invalid_param_still_rejected(self):
        with pytest.raises(ValueError):
            validate_normalization_config("dynamic_tanh", epsilon=1e-6)


class TestEpsilonOnTypesThatHaveNone:
    """`epsilon` is a named parameter of the factory, so the validator never sees
    it and the factory used to drop it for `dynamic_tanh` and
    `local_response_norm` without a word."""

    @pytest.mark.parametrize("norm_type", ["dynamic_tanh", "local_response_norm"])
    def test_an_explicit_epsilon_is_reported_as_ignored(self, norm_type, monkeypatch):
        from dl_techniques.layers.norms import factory as factory_module

        messages = []
        monkeypatch.setattr(
            factory_module.logger, "warning",
            lambda message, *args, **kwargs: messages.append(str(message)),
        )
        layer = create_normalization_layer(norm_type, epsilon=1e-3)

        assert isinstance(layer, keras.layers.Layer)
        assert any(norm_type in m and "epsilon" in m for m in messages), messages

    @pytest.mark.parametrize("norm_type", ["dynamic_tanh", "local_response_norm"])
    def test_no_report_when_epsilon_is_left_out(self, norm_type, monkeypatch):
        from dl_techniques.layers.norms import factory as factory_module

        messages = []
        monkeypatch.setattr(
            factory_module.logger, "warning",
            lambda message, *args, **kwargs: messages.append(str(message)),
        )
        create_normalization_layer(norm_type)
        assert messages == []

    def test_the_other_types_keep_the_factory_default_and_honour_an_explicit_value(self):
        assert create_normalization_layer("rms_norm").epsilon == 1e-6
        assert create_normalization_layer("layer_norm").epsilon == 1e-6
        assert create_normalization_layer("layer_norm", epsilon=1e-3).epsilon == 1e-3
        assert create_normalization_layer("global_response_norm", epsilon=1e-3).epsilon == 1e-3

    def test_local_response_norm_rejects_epsilon_in_the_validator_like_dynamic_tanh(self):
        with pytest.raises(ValueError):
            validate_normalization_config("local_response_norm", epsilon=1e-6)


def _registry_keys():
    from dl_techniques.layers.norms.factory import _REGISTRY

    return sorted(_REGISTRY)


def _own_epsilon(norm_type):
    """The class's own default for the keyword the factory binds, read from the
    class signature (so the two DML+ keys, which cannot be built bare, count too).
    ``None`` for a type with no stabilizer."""
    import inspect

    from dl_techniques.layers.norms.factory import _REGISTRY

    spec = _REGISTRY[norm_type]
    if spec.epsilon_kwarg is None:
        return None
    return inspect.signature(spec.cls.__init__).parameters[spec.epsilon_kwarg].default


class TestTheClassDefaultEpsilonOptOut:
    """Owner item O3 (plan-2026-12-11T133644-321957aa/D-010): ``epsilon="class_default"``
    builds every key with the class's own default epsilon. The omitted epsilon still
    means the factory's 1e-6 (``TestTheFactoryEpsilonIsNotTheLayerDefault``)."""

    def test_every_registry_key_is_covered(self):
        assert len(_registry_keys()) == 20

    @pytest.mark.parametrize("norm_type", _registry_keys())
    def test_class_default_gives_the_class_own_epsilon(self, norm_type, monkeypatch):
        from dl_techniques.layers.norms import factory as factory_module

        messages = []
        monkeypatch.setattr(
            factory_module.logger, "warning",
            lambda message, *args, **kwargs: messages.append(str(message)),
        )
        layer = create_normalization_layer(norm_type, epsilon="class_default")
        own = _own_epsilon(norm_type)
        config = layer.get_config()
        if own is None:
            # No stabilizer: the same as leaving epsilon out, and nothing logged.
            omitted = create_normalization_layer(norm_type)
            config.pop("name")
            expected = omitted.get_config()
            expected.pop("name")
            assert config == expected
            assert messages == []
            return
        assert isinstance(own, float) and own > 0
        stored = config["epsilon"]
        assert type(stored) is float and stored == own
        json.dumps(config)

    @pytest.mark.parametrize("norm_type", _registry_keys())
    def test_the_validator_accepts_class_default(self, norm_type):
        assert validate_normalization_config(norm_type, epsilon="class_default") is True

    @pytest.mark.parametrize(
        "norm_type,own", [("batch_norm", 1e-3), ("layer_norm", 1e-3),
                          ("energy_layer_norm", 1e-5), ("band_rms", 1e-7),
                          ("rms_norm", 1e-6)],
    )
    def test_the_keras_and_package_defaults_are_the_measured_ones(self, norm_type, own):
        assert create_normalization_layer(norm_type, epsilon="class_default").epsilon == own

    def test_a_json_config_can_ask_for_the_class_default(self):
        config = json.loads(json.dumps({"type": "batch_norm", "epsilon": "class_default"}))
        layer = create_normalization_from_config(config)
        assert layer.epsilon == 1e-3
        assert layer.get_config()["epsilon"] == 1e-3

    @pytest.mark.parametrize("norm_type", _registry_keys())
    @pytest.mark.parametrize("bad", ["bogus", "", "CLASS_DEFAULT"])
    def test_any_other_string_is_a_type_error(self, norm_type, bad):
        with pytest.raises(TypeError, match="epsilon must be"):
            create_normalization_layer(norm_type, epsilon=bad)
        with pytest.raises(TypeError, match="epsilon must be"):
            validate_normalization_config(norm_type, epsilon=bad)

    def test_the_omitted_epsilon_is_still_the_factory_default(self):
        assert create_normalization_layer("batch_norm").epsilon == 1e-6
        assert create_normalization_layer("band_rms").epsilon == 1e-6


class TestEnergyLayerNormGammaConstraint:
    """G-03: the validator and the BUILDER must agree about the layer's own signature.

    `plan_2026-07-13_57c9833e`/D-010 added the `gamma_constraint` ctor kwarg to
    `EnergyLayerNorm` (it pins `gamma > 0`, on which the energy-descent guarantee rests)
    but never added it to this registry entry's `parameters` list. Result:
    `create_normalization_layer` ACCEPTED the kwarg while `validate_normalization_config`
    REJECTED it -- so any caller who validated before building was locked out of the one
    constraint the layer's own docstring tells them to use. See decisions.md D-004.
    """

    def test_validate_accepts_gamma_constraint(self):
        """RED at HEAD: ValueError: Invalid parameters for energy_layer_norm."""
        assert validate_normalization_config(
            "energy_layer_norm",
            gamma_constraint=ValueRangeConstraint(min_value=1e-3),
        )

    def test_validated_config_round_trips_onto_the_built_gamma(self):
        """Validation passing is NOT the property that matters -- the constraint ARRIVING is.

        A registry entry could name the param and the builder still drop it on the floor.
        Assert on the BUILT variable, not on the validator's return value.
        """
        constraint = ValueRangeConstraint(min_value=1e-3)
        assert validate_normalization_config(
            "energy_layer_norm", gamma_constraint=constraint
        )

        layer = create_normalization_layer(
            "energy_layer_norm", gamma_constraint=constraint, name="eln_c"
        )
        layer.build((2, 8, 16))

        assert layer.gamma.constraint is constraint, (
            "validate() passed and create() accepted the kwarg, but the built `gamma` "
            "variable carries no constraint -- the parameter was silently dropped."
        )

        # And it must BITE: a negative gamma is clipped back above the floor. `gamma > 0`
        # is what makes the Lagrangian's Hessian PSD (57c9833e/D-010).
        layer.gamma.assign(ops.convert_to_tensor(-5.0, dtype=layer.gamma.dtype))
        clipped = float(ops.convert_to_numpy(layer.gamma.constraint(layer.gamma)))
        assert clipped >= 1e-3, f"the constraint did not clip a negative gamma ({clipped})"


class TestFromConfig:
    def test_from_config_roundtrip(self):
        config = {
            "type": "mean_centered_band_rms_norm",
            "max_band_width": 0.08,
            "epsilon": 1e-6,
            "axis": -1,
        }
        layer = create_normalization_from_config(config)
        x = ops.convert_to_tensor(np.random.randn(4, 16).astype("float32"))
        assert tuple(layer(x).shape) == (4, 16)

    def test_missing_type_raises(self):
        with pytest.raises(KeyError):
            create_normalization_from_config({"max_band_width": 0.1})


# ---------------------------------------------------------------------
# The validator/builder agreement guard.
#
# Root cause this pins: `validate_normalization_config` used to whitelist kwargs from a
# HAND-MAINTAINED list (`get_normalization_info()[t]['parameters']`). Every time someone
# added a constructor argument to a layer and did not also edit that list, the validator
# began rejecting a parameter the builder happily accepts. That happened at least twice
# (F1/plan_2026-06-15_2485b951, then `gamma_constraint` on `energy_layer_norm`), and a
# behavioural audit then found **19** live disagreements across `layer_norm` (7),
# `batch_norm` (9), `global_response_norm` (2 incl. `epsilon`) and `dynamic_tanh`
# (`epsilon`). The whitelist is now DERIVED from the real ctor signature, so the drift is
# unrepresentable — these tests exist to keep it that way.
#
# NOTE ON THE PREDECESSOR GUARD: `test_registry_keys_are_real_ctor_args` in
# tests/test_layers/test_attention/test_attention_factory.py is inert three independent
# ways, any one fatal: (a) it lives in the ATTENTION package and never covered norms at
# all; (b) it only checks `declared - accepted` (PHANTOM drift), so it structurally cannot
# see the MISSING drift that is the actual bug; (c) it `pytest.skip`s on `**kwargs`, and
# 18/18 norm classes take `**kwargs`. Nothing below skips, and both drift directions are
# checked. A guard that skips its subjects is worse than no guard: it looks like coverage.
# ---------------------------------------------------------------------

from dl_techniques.layers.norms.factory import (  # noqa: E402
    _TYPE_TO_CLASS,
    _FACTORY_OWNED_PARAMS,
    _FACTORY_DROPPED_PARAMS,
    _accepted_params,
)

# Params the factory constructs with but then IGNORES (overwrites or discards). The
# validator rejects these ON PURPOSE -- see the comments on those two dicts. "Builds
# without raising" is NOT the same as "has an effect", and conflating the two is what
# made the first draft of this guard demand that `dynamic_tanh` accept a silently-dropped
# `epsilon`. An existing test caught it.
def _ignored_params(norm_type):
    return (_FACTORY_OWNED_PARAMS.get(norm_type, frozenset())
            | _FACTORY_DROPPED_PARAMS.get(norm_type, frozenset()))

# A representative value per parameter name, used to actually BUILD the layer. Only needs
# to be type-plausible; construction is what is under test, not numerics.
_PROBE_VALUES = {
    'axis': -1, 'epsilon': 1e-5, 'center': True, 'scale': True,
    'momentum': 0.9, 'synchronized': False, 'rms_scaling': False,
    'use_scale': True, 'use_beta': True, 'use_gamma': True,
    'scale_initializer': 'ones', 'scale_regularizer': None,
    'beta_initializer': 'zeros', 'gamma_initializer': 'ones',
    'beta_regularizer': None, 'gamma_regularizer': None,
    'beta_constraint': None, 'gamma_constraint': None,
    'moving_mean_initializer': 'zeros', 'moving_variance_initializer': 'ones',
    'max_band_width': 0.2, 'band_initializer': 'zeros', 'band_regularizer': None,
    'band_constraint': None, 'temperature': 1.0, 'cosine_weight': 1.0,
    'alpha_init_value': 0.5, 'delta_initializer': 'zeros',
    # LocalResponseNormalization (LRN). `data_format` takes the string spelling
    # rather than the Keras-internal `channels_last` constant, so the probe also
    # exercises the public argument a caller would actually write.
    'depth_radius': 3, 'alpha': 2e-4, 'beta': 0.6, 'k': 2.0,
    'data_format': 'channels_last',
    'weight_initializer': 'ones', 'bias_initializer': 'zeros',
    'weight_regularizer': None, 'bias_regularizer': None,
    'weight_constraint': None, 'bias_constraint': None,
    'activity_regularizer': None, 'trainable': True, 'dtype': 'float32',
    'autocast': True, 'name': 'probe',
}


def _params_under_test(norm_type):
    """Every accepted param for a type that we have a probe value for."""
    return sorted(p for p in _accepted_params(norm_type) if p in _PROBE_VALUES)


class TestValidatorAgreesWithBuilder:
    """THE invariant: anything the BUILDER accepts, the VALIDATOR must accept.

    This is the bug, stated directly. It is checked per (type, parameter) rather than in
    aggregate so a failure names the exact parameter that drifted.
    """

    @pytest.mark.parametrize("norm_type", sorted(_TYPE_TO_CLASS))
    def test_every_accepted_param_is_probeable(self, norm_type):
        """The probe table must cover the type, or the tests below are vacuous.

        Without this, adding a ctor param with no probe value would silently shrink the
        test's subject set to nothing and the suite would stay green. That is exactly the
        'guard that skips its subjects' failure mode the predecessor guard shipped.
        """
        accepted = _accepted_params(norm_type)
        uncovered = accepted - set(_PROBE_VALUES)
        assert not uncovered, (
            f"'{norm_type}' accepts {sorted(uncovered)} but the probe table has no value "
            f"for them, so they are UNTESTED. Add them to _PROBE_VALUES."
        )
        assert _params_under_test(norm_type), f"no params under test for '{norm_type}'"

    @pytest.mark.parametrize("norm_type", sorted(_TYPE_TO_CLASS))
    def test_validator_accepts_everything_the_builder_accepts(self, norm_type):
        """MISSING drift — the actual bug. Builds, then validates, each param."""
        disagreements = []
        ignored = _ignored_params(norm_type)
        for param in _params_under_test(norm_type):
            if param in ignored:
                continue  # deliberately rejected -- see test_factory_ignored_params_are_rejected
            kwargs = {param: _PROBE_VALUES[param]}
            try:
                create_normalization_layer(norm_type, **kwargs)
            except Exception:
                continue  # builder rejects it too -> no disagreement, not our concern
            try:
                validate_normalization_config(norm_type, **kwargs)
            except ValueError:
                disagreements.append(param)
        assert not disagreements, (
            f"validate_normalization_config('{norm_type}', ...) REJECTS "
            f"{disagreements}, which create_normalization_layer() accepts. The validator "
            f"and the builder disagree about this layer's own signature."
        )

    @pytest.mark.parametrize("norm_type", sorted(_TYPE_TO_CLASS))
    def test_documented_parameters_are_really_accepted(self, norm_type):
        """PHANTOM drift — a documented param the layer does not take."""
        documented = set(get_normalization_info()[norm_type]['parameters'])
        phantom = documented - _accepted_params(norm_type)
        assert not phantom, (
            f"get_normalization_info()['{norm_type}'] documents {sorted(phantom)}, which "
            f"{_TYPE_TO_CLASS[norm_type].__name__} does not accept."
        )

    @pytest.mark.parametrize("norm_type", sorted(_TYPE_TO_CLASS))
    def test_type_to_class_matches_what_the_builder_returns(self, norm_type):
        """_TYPE_TO_CLASS must not drift from create_normalization_layer's if/elif chain.

        The derived whitelist is only correct if the map names the class the builder
        really instantiates. Without this, the map could rot and the validator would
        derive its whitelist from the wrong class.
        """
        layer = create_normalization_layer(norm_type)
        assert type(layer) is _TYPE_TO_CLASS[norm_type], (
            f"create_normalization_layer('{norm_type}') returns "
            f"{type(layer).__name__}, but _TYPE_TO_CLASS says "
            f"{_TYPE_TO_CLASS[norm_type].__name__}."
        )

    def test_typos_are_still_rejected(self):
        """Deriving the whitelist must not make the validator permissive."""
        with pytest.raises(ValueError, match="Invalid parameters"):
            validate_normalization_config("rms_norm", epsilonn=1e-5)

    @pytest.mark.parametrize(
        "norm_type", sorted(set(_FACTORY_OWNED_PARAMS) | set(_FACTORY_DROPPED_PARAMS))
    )
    def test_factory_ignored_params_are_rejected(self, norm_type):
        """Params the factory OVERWRITES or DISCARDS must still be rejected.

        `component` is hard-assigned by the factory for the DML+ variants; `epsilon` is
        popped for `dynamic_tanh`. Both CONSTRUCT fine, so a naive 'the validator must
        accept whatever builds' rule would wrongly accept them -- and then a caller who
        sets the value would never learn it does nothing. Rejecting is CORRECT, not drift.
        """
        for param in _ignored_params(norm_type):
            probe = 'focal' if param == 'component' else _PROBE_VALUES[param]
            with pytest.raises(ValueError, match="Invalid parameters"):
                validate_normalization_config(norm_type, **{param: probe})


class TestBuilderCallsItsOwnValidator:
    """Pins N-02 of plan-2026-08-18T140459-7991552f.

    `validate_normalization_config` lived in this module for two plans and the
    builder never called it. The observable consequence is NOT "an undeclared
    kwarg is silently dropped" -- Keras 3's `Layer.__init__` already rejects an
    unrecognized key, so a typo raised before this change too, just with a
    message naming neither the factory nor the accepted set. The consequence
    that was real, and is the RED below, is the class of keys the target class
    ACCEPTS and this factory then throws away: `_FACTORY_OWNED_PARAMS` and
    `_FACTORY_DROPPED_PARAMS`. `_accepted_params` already subtracted them; only
    the validator knew, and nothing asked it.
    """

    def test_factory_owned_param_is_rejected_not_silently_clobbered(self):
        """THE RED. Measured at HEAD, before the fix:

            create_normalization_layer('dml_plus_focal', component='center')

        returned a `DMLPlus` with `layer.component == 'focal'`. No raise, no
        warning -- the caller's value was overwritten by the factory's hard
        assignment and they were never told.
        """
        with pytest.raises(ValueError, match="Invalid parameters"):
            create_normalization_layer('dml_plus_focal', component='center')

    def test_the_clobber_is_the_thing_being_prevented(self):
        """Guards against a vacuous reading of the test above.

        If someone "fixes" the raise by letting `component` through, this fails
        instead: the factory still hard-assigns, so the caller's value would be
        silently ignored again. Pinned as the property, not the exception.
        """
        with pytest.raises(ValueError):
            layer = create_normalization_layer('dml_plus_focal',
                                               component='center')
            assert layer.component == 'center', (
                "component reached the layer -- if the factory no longer "
                "clobbers it, delete the rejection instead of loosening it"
            )

    @pytest.mark.parametrize(
        "norm_type", sorted(set(_FACTORY_OWNED_PARAMS) | set(_FACTORY_DROPPED_PARAMS))
    )
    def test_builder_now_agrees_with_validator_on_ignored_params(self, norm_type):
        """The builder must reject exactly what the validator rejects.

        The sibling `test_factory_ignored_params_are_rejected` asserts this of
        the VALIDATOR. Before this change the BUILDER disagreed with it for
        every one of these params. `epsilon` is unreachable through kwargs (it
        is a named parameter of the builder), so only the OWNED set is
        exercisable here -- asserted, not assumed, so the parametrization
        cannot quietly become empty.
        """
        owned = _FACTORY_OWNED_PARAMS.get(norm_type, frozenset())
        dropped = _FACTORY_DROPPED_PARAMS.get(norm_type, frozenset())
        assert owned or dropped, f"no ignored params for '{norm_type}'"
        for param in owned:
            probe = 'focal' if param == 'component' else _PROBE_VALUES[param]
            with pytest.raises(ValueError, match="Invalid parameters"):
                create_normalization_layer(norm_type, **{param: probe})

    def test_builder_rejects_a_typo_with_a_named_message(self):
        with pytest.raises(ValueError, match="Invalid parameters"):
            create_normalization_layer("rms_norm", epsilonn=1e-5)

    def test_unknown_type_still_gets_the_richer_message(self):
        """The validator is deliberately NOT consulted for an unknown type.

        Its own unknown-type message does not list the supported types; the
        builder's `else` arm does, and `test_unknown_type_raises` plus callers
        depend on reaching it. The strict call is gated on `_TYPE_TO_CLASS`
        membership precisely so this still happens.
        """
        with pytest.raises(ValueError, match="Supported types"):
            create_normalization_layer("does_not_exist")

    @pytest.mark.parametrize("norm_type", ALL_TYPES)
    def test_no_type_became_unconstructible(self, norm_type):
        """Over-rejection control.

        A validator wired into the builder is one bad whitelist away from
        making a whole type unbuildable, which is the widest-blast-radius way
        this change could fail. Note that `epsilon` and `name` bind to the
        builder's own named parameters and never enter `kwargs`, so this pins
        constructibility; the strict path itself is exercised by the rejection
        tests above and by `TestValidatorAgreesWithBuilder`, which drives every
        real ctor param of every type through the builder.
        """
        layer = create_normalization_layer(
            norm_type, epsilon=1e-5, name=f"ok_{norm_type}"
        )
        assert isinstance(layer, keras.layers.Layer)


# ---------------------------------------------------------------------
# B13: one definition of each factory constant
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["_FACTORY_OWNED_PARAMS", "_FACTORY_DROPPED_PARAMS", "_EPSILON_FREE_TYPES"]
)
def test_each_factory_constant_is_assigned_once(name):
    """The registry-derived definition must be the one in effect, not a hand-kept copy."""
    import ast
    import inspect

    from dl_techniques.layers.norms import factory

    tree = ast.parse(inspect.getsource(factory))
    targets = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets.append(node.target.id)
    assert targets.count(name) == 1, f"{name} is assigned {targets.count(name)} times"


# ---------------------------------------------------------------------
# A non-finite epsilon is refused for every type that has one
# ---------------------------------------------------------------------


def _epsilon_carrying_types():
    from dl_techniques.layers.norms.factory import _REGISTRY

    return sorted(key for key, spec in _REGISTRY.items() if spec.epsilon_kwarg is not None)


@pytest.mark.parametrize("norm_type", _epsilon_carrying_types())
@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "minus_inf"]
)
def test_a_non_finite_epsilon_is_refused(norm_type, bad):
    """Before step 5, 16 types accepted ``epsilon=nan`` and 17 accepted ``inf``."""
    with pytest.raises(ValueError, match="epsilon"):
        create_normalization_layer(norm_type, epsilon=bad)
    with pytest.raises(ValueError, match="epsilon"):
        validate_normalization_config(norm_type, epsilon=bad)


@pytest.mark.parametrize("norm_type", _epsilon_carrying_types())
def test_a_numpy_epsilon_is_forwarded_as_a_python_float(norm_type):
    """The factory checks a NumPy epsilon and forwards the checked float, so the
    stored config is JSON-native for every class, the two stock Keras classes
    included (before step 5.3 they stored the raw ``np.float32``)."""
    from dl_techniques.layers.norms.factory import _REGISTRY

    key = _REGISTRY[norm_type].epsilon_kwarg
    config = create_normalization_layer(norm_type, epsilon=np.float32(1e-5)).get_config()
    assert type(config[key]) is float
    json.dumps(config)


# ---------------------------------------------------------------------
# O6 and #17: the owner's renames, with no alias left behind
# ---------------------------------------------------------------------

_RENAMED_CLASSES = {
    # old class name -> (new class name, new module, factory key or None)
    "ZeroCenteredRMSNorm": ("MeanCenteredRMSNorm", "mean_centered_rms_norm",
                            "mean_centered_rms_norm"),
    "ZeroCenteredBandRMSNorm": ("MeanCenteredBandRMSNorm", "mean_centered_band_rms_norm",
                                "mean_centered_band_rms_norm"),
    "ZeroCenteredAdaptiveBandRMS": ("MeanCenteredAdaptiveBandRMSNorm",
                                    "mean_centered_adaptive_band_rms_norm",
                                    "mean_centered_adaptive_band_rms_norm"),
    "BandRMS": ("BandRMSNorm", "band_rms", "band_rms"),
    "AdaptiveBandRMS": ("AdaptiveBandRMSNorm", "adaptive_band_rms", "adaptive_band_rms"),
}
_OLD_MODULES = ["zero_centered_rms_norm", "zero_centered_band_rms_norm",
                "zero_centered_adaptive_band_rms_norm"]
_OLD_KEYS = ["zero_centered_rms_norm", "zero_centered_band_rms_norm",
             "zero_centered_adaptive_band_rms_norm"]


class TestTheOwnerRenamesHaveNoAliases:
    """D-002 and D-005 of plan-2026-12-11T133644-321957aa: new names only."""

    @pytest.mark.parametrize("old", sorted(_RENAMED_CLASSES))
    def test_the_new_class_is_exported_and_registered_under_its_module(self, old):
        import importlib

        import dl_techniques.layers.norms as norms

        new, module, key = _RENAMED_CLASSES[old]
        cls = getattr(norms, new)
        assert cls.__name__ == new
        assert getattr(importlib.import_module(f"dl_techniques.layers.norms.{module}"), new) is cls
        assert keras.saving.get_registered_name(cls) == (
            f"dl_techniques.layers.norms.{module}>{new}")
        assert type(create_normalization_layer(key)) is cls

    @pytest.mark.parametrize("old", sorted(_RENAMED_CLASSES))
    def test_the_old_class_name_is_gone(self, old):
        import dl_techniques.layers.norms as norms

        assert not hasattr(norms, old)
        assert old not in norms.__all__
        with pytest.raises(ImportError):
            exec(f"from dl_techniques.layers.norms import {old}", {})

    @pytest.mark.parametrize("module", _OLD_MODULES)
    def test_the_old_module_is_gone(self, module):
        import importlib

        with pytest.raises(ImportError):
            importlib.import_module(f"dl_techniques.layers.norms.{module}")

    @pytest.mark.parametrize("key", _OLD_KEYS)
    def test_the_old_factory_key_is_refused(self, key):
        with pytest.raises(ValueError, match="Unknown normalization type"):
            create_normalization_layer(key)
        with pytest.raises(ValueError, match="Unknown normalization type"):
            validate_normalization_config(key)

    def test_global_response_norm_keeps_its_key_and_takes_epsilon(self):
        from dl_techniques.layers.norms import GlobalResponseNormalization

        layer = create_normalization_layer("global_response_norm", epsilon=1e-3)
        assert type(layer) is GlobalResponseNormalization
        config = layer.get_config()
        assert config["epsilon"] == 1e-3 and "eps" not in config
        assert GlobalResponseNormalization(epsilon=1e-4).epsilon == 1e-4
        assert validate_normalization_config("global_response_norm", epsilon=1e-4)

    @pytest.mark.parametrize("cls_name, new_kwargs, old_kwargs", [
        ("GlobalResponseNormalization", {"epsilon": 1e-5}, {"eps": 1e-5}),
        ("DynamicTanh",
         {"weight_initializer": "ones", "weight_regularizer": None,
          "weight_constraint": None},
         {"kernel_initializer": "ones"}),
        ("DecoupledMaxLogit", {"cosine_weight": 2.0}, {"constant": 2.0}),
        ("DMLPlus", {"component": "center"}, {"model_type": "center"}),
    ])
    def test_a_renamed_argument_round_trips_and_the_old_spelling_is_refused(
            self, cls_name, new_kwargs, old_kwargs):
        import dl_techniques.layers.norms as norms

        cls = getattr(norms, cls_name)
        layer = cls(**new_kwargs)
        config = layer.get_config()
        for key in new_kwargs:
            assert key in config
        for key in old_kwargs:
            assert key not in config
        json.dumps(config)
        assert cls.from_config(config).get_config() == config
        # DMLPlus needs its required argument, so the old spelling is the only stray key.
        base = {"component": "focal"} if cls_name == "DMLPlus" else {}
        with pytest.raises(ValueError, match="Unrecognized keyword arguments"):
            cls(**old_kwargs, **base)

    def test_the_dml_plus_keys_force_component(self):
        assert create_normalization_layer("dml_plus_focal").component == "focal"
        assert create_normalization_layer("dml_plus_center").component == "center"
        refused = r"Invalid parameters for dml_plus_focal: \{'component'\}"
        with pytest.raises(ValueError, match=refused):
            create_normalization_layer("dml_plus_focal", component="center")
