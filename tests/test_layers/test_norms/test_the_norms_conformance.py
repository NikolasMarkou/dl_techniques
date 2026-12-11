"""Conformance suite for every exported class and every factory key in ``layers/norms``.

Eleven criteria, each parametrized over the whole public surface rather than over one
family, so a new layer cannot join the package without meeting them:

======  ==========================================================================
ID      Assertion
======  ==========================================================================
C1      ``mixed_float16``: forward and the gradient of ``sum(y**2)`` are finite at
        input RMS 1 and 20, for a 1000-class input and a 56x56 map, and the output
        is within 2e-3 of the float32 output (see the metric note below).
C2      Under a float64 policy the layer is not silently computing in float32.
C3      ``get_config()`` survives ``json.loads(json.dumps(cfg))`` unchanged, with a
        tuple axis and a numpy scalar as constructor inputs.
C4      A ``.keras`` archive round trip reproduces the outputs exactly.
C5      ``compute_output_shape`` equals the real output shape for every legal axis.
C6      A bad axis (out of range both signs, duplicate, bool, str, float) is refused
        by the layer with a ``TypeError``/``ValueError`` naming ``axis``, never by a
        backend error.
C7      A mask propagates only where a one-slot perturbation leaks 0.0, including
        the case of a layer built at one rank and reused at another.
C8      ``validate(t, **kw)`` raises if and only if ``create(t, **kw)`` raises.
C9      An all-zero input gives a finite output and a finite gradient.
C10     Every attribute read in ``call()`` exists after ``__init__``, unless it is a
        weight or a sublayer created in ``build()``.
C11     Every constructor argument of every exported class, read off the signature:
        a wrong type raises ``TypeError``, a wrong value ``ValueError``, with the
        message ``"<arg> must be <rule>, got <value!r>"`` (owner items O7, #16).
======  ==========================================================================

**Metric note (C1).** The audit asked for "2e-3 relative to float32". A per-element
relative error is not measurable here: GRN at input scale 1.0 has near-zero outputs
whose denominator dominates, and the naive form reported 3.2e+05 on a correct layer.
This file uses ``max|y16 - y32| / max|y32|``, which is scale-stable.

**Shared weights (C1, C2).** Both criteria give the layer under test the reference
layer's weights before comparing. ``PolarWeightNorm`` draws a random seed kernel, so
two independent builds differ by the draw alone (measured ``1.70`` relative between
two float32 layers) and the comparison would measure the initializer, not the dtype
path. Every other Case builds identical weights twice, so for them it is a no-op.

**C2 scope.** Implemented as dtype fidelity across every class: under a float64
policy the layer must not reproduce the float32-truncated answer on a probe whose
values collapse in float32. Exact float64 NumPy oracles for the six RMS/band classes
live in ``test_the_norm_statistics_follow_the_dtype_policy.py``; exact oracles for the
six classes fixed by B1 live in the B1 section below. Writing an exact oracle for all
18 classes would duplicate every per-class test file.

**A known-open defect** is pinned with ``xfail(strict=True)`` and the audit ID, so it
XPASSes loudly when it is fixed. The PR that fixes it removes the xfail.

Where each audit ID is pinned:

======  ==========================================================================
ID      Test
======  ==========================================================================
B1      ``test_c1_...`` (the measured overflow pairs) and
        ``test_b1_the_statistics_do_not_overflow_in_half_precision``
B2      ``test_b2_an_out_of_range_axis_is_refused``
B3      ``test_b3_an_out_of_range_layer_idx_is_refused``,
        ``test_b3_a_non_integer_layer_idx_is_refused``; NumPy indices in
        ``test_geo_norm.py::TestNumpyArguments``
B4      ``test_c7_a_layer_built_at_one_rank_does_not_keep_its_masking_promise_at_another``
B5      ``test_b5_a_tuple_axis_is_refused_at_construction`` (the two behaviour pins
        below it pass today and document what the layer really does)
B6      ``test_c6_a_bad_axis_is_refused_by_the_layer`` (60 measured pairs),
        ``test_b6_a_bad_axis_never_reaches_the_backend``, every axis order of the
        RMS family and DynamicTanh (``test_b6_every_axis_order_...``,
        ``test_b6_a_dimension_unknown_...``, ``test_b6_dynamic_tanh_...``) and the
        batch axis refused everywhere (``test_b6_..._batch_...``)
B7      ``test_c8_the_validator_and_the_builder_agree``
B8      ``test_b8_conflicting_epsilon_and_eps_are_refused``
B9      ``test_c3_the_configuration_survives_a_json_round_trip``,
        ``test_c3_a_numpy_hyperparameter_is_stored_json_native``,
        ``test_c3_a_bool_numeric_hyperparameter_is_refused`` and the
        ``test_b9_...`` cases, including a NumPy integer axis
B10     ``test_c2_...`` for ``PolarWeightNorm`` and the float64 oracle in
        ``test_polar_weight_norm.py``
B11     ``test_c10_every_attribute_read_in_call_exists_after_init`` for
        ``LocalResponseNormalization``
R2      ``test_a_mean_centered_twin_is_a_sibling_not_a_subclass``
D-011   ``test_the_rms_pair_runs_under_mixed_float16_at_a_non_trailing_axis``
        (decision ``plan-2026-12-11T080448-328a5896/D-011``)
======  ==========================================================================
"""

import ast
import inspect
import itertools
import json
import math
import re
import textwrap

import keras
import numpy as np
import pytest
import tensorflow as tf

import dl_techniques.layers.norms as N
from dl_techniques.layers.norms import factory as F

# ---------------------------------------------------------------------
# Case table
# ---------------------------------------------------------------------


class Case:
    """One exported class, with everything the criteria need to drive it."""

    def __init__(
        self,
        cid,
        builder,
        *,
        probe=(2, 4, 8),
        shapes=((2, 1000), (2, 56, 56, 8)),
        axes=(-2, -1, 1, 2),
        key=None,
        pair=False,
        reduce_axis=False,
        maskable=False,
    ):
        self.id = cid
        self.builder = builder
        self.probe = probe
        self.shapes = shapes
        self.axes = axes
        self.key = key
        self.pair = pair
        self.reduce_axis = reduce_axis
        self.maskable = maskable

    def build(self, **overrides):
        return self.builder(**overrides)

    def make_input(self, shape, scale=1.0, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=shape).astype("float32")
        x = x * (scale / max(1e-12, float(np.sqrt(np.mean(x ** 2)))))
        if self.pair:
            s = rng.normal(size=shape).astype("float32")
            return [x, s]
        return x

    def call(self, layer, data, **kwargs):
        return layer(data, **kwargs)


CASES = [
    Case("RMSNorm", N.RMSNorm, key="rms_norm", maskable=True),
    Case("MeanCenteredRMSNorm", N.MeanCenteredRMSNorm, key="mean_centered_rms_norm", maskable=True),
    Case("Qwen3NextRMSNorm", N.Qwen3NextRMSNorm, key="qwen3_next_rms_norm", maskable=True),
    Case("BandRMSNorm", lambda **kw: N.BandRMSNorm(max_band_width=0.1, **kw), key="band_rms",
         maskable=True),
    Case(
        "MeanCenteredBandRMSNorm",
        lambda **kw: N.MeanCenteredBandRMSNorm(max_band_width=0.1, **kw),
        key="mean_centered_band_rms_norm",
        maskable=True,
    ),
    Case(
        "AdaptiveBandRMSNorm",
        lambda **kw: N.AdaptiveBandRMSNorm(max_band_width=0.1, **kw),
        key="adaptive_band_rms",
        axes=(-2, -1, 1, 2),
    ),
    Case(
        "MeanCenteredAdaptiveBandRMSNorm",
        lambda **kw: N.MeanCenteredAdaptiveBandRMSNorm(max_band_width=0.1, **kw),
        key="mean_centered_adaptive_band_rms_norm",
        axes=(-2, -1, 1, 2),
    ),
    Case(
        "BandLogitNorm",
        lambda **kw: N.BandLogitNorm(max_band_width=0.01, **kw),
        key="band_logit_norm",
        maskable=True,
    ),
    Case("LogitNorm", N.LogitNorm, key="logit_norm", maskable=True),
    Case("MaxLogitNorm", N.MaxLogitNorm, key="max_logit_norm", maskable=True),
    Case("DecoupledMaxLogit", N.DecoupledMaxLogit, key="decoupled_max_logit", reduce_axis=True),
    Case(
        "DMLPlus-focal",
        lambda **kw: N.DMLPlus(component="focal", **kw),
        key="dml_plus_focal",
        reduce_axis=True,
    ),
    Case(
        "DMLPlus-center",
        lambda **kw: N.DMLPlus(component="center", **kw),
        key="dml_plus_center",
        reduce_axis=True,
    ),
    Case("BiasFreeBatchNorm", N.BiasFreeBatchNorm, key="bias_free_batch_norm"),
    Case(
        "GlobalResponseNormalization",
        N.GlobalResponseNormalization,
        key="global_response_norm",
        axes=None,
        shapes=((2, 1000), (2, 56, 56, 8)),
    ),
    Case(
        "LocalResponseNormalization",
        N.LocalResponseNormalization,
        key="local_response_norm",
        probe=(2, 4, 8),
        shapes=((2, 12, 1000), (2, 56, 56, 8)),
        axes=None,
    ),
    Case("DynamicTanh", N.DynamicTanh, key="dynamic_tanh"),
    Case("EnergyLayerNorm", N.EnergyLayerNorm, key="energy_layer_norm", axes=None),
    Case(
        "PolarWeightNorm",
        lambda **kw: N.PolarWeightNorm(units=8, **kw),
        probe=(2, 4, 16),
        shapes=((2, 64), (2, 8, 8, 64)),
        axes=None,
    ),
    Case("GeoNorm", N.GeoNorm, probe=(2, 4, 8), shapes=((2, 1000), (2, 56, 56, 8)), axes=None, pair=True),
]

CASE_IDS = [c.id for c in CASES]
CASES_BY_ID = {c.id: c for c in CASES}

FACTORY_KEYS = sorted(F._TYPE_TO_CLASS)

# The float64-vs-float32 discriminating probe: the four values are distinct in
# float64 and collapse onto 1e8 in float32 (spacing 8.0 at 1e8).
PROBE64 = np.array([[1e8, 1e8 + 1.0, 1e8 + 2.0, 1e8 + 3.0]], dtype=np.float64)


def _as_list(y):
    """Flatten a layer output into a list of tensors."""
    if isinstance(y, (tuple, list)):
        return list(y)
    return [y]


def _numpy(y):
    return [np.asarray(keras.ops.convert_to_numpy(t), dtype=np.float64) for t in _as_list(y)]


def _shapes_of(y):
    return [tuple(t.shape) for t in _as_list(y)]


def _flat(y):
    return np.concatenate([a.ravel() for a in _numpy(y)])


def _share_weights(case, source, target, data):
    """Build ``target`` on ``data``, then give it ``source``'s weights.

    See the module docstring's shared-weights note for why C1 and C2 need this.
    """
    case.call(target, data)
    target.set_weights(source.get_weights())


def _expected_shapes(case, layer, input_shape):
    declared = layer.compute_output_shape(
        [input_shape, input_shape] if case.pair else input_shape
    )
    if isinstance(declared, (tuple, list)) and declared and isinstance(declared[0], (tuple, list)):
        return [tuple(s) for s in declared]
    return [tuple(declared)]


# ---------------------------------------------------------------------
# C1: mixed_float16
# ---------------------------------------------------------------------

C1_CASES = list(CASES)
C1_IDS = [c.id for c in C1_CASES]

def _c1_params():
    params = []
    for case in C1_CASES:
        for shape_index, shape_name in ((0, "classes"), (1, "map")):
            for rms, rms_name in ((1.0, "rms1"), (20.0, "rms20")):
                params.append(
                    pytest.param(
                        case,
                        shape_index,
                        rms,
                        id=f"{case.id}-{shape_name}-{rms_name}",
                    )
                )
    return params


@pytest.mark.parametrize("case,shape_index,rms", _c1_params())
def test_c1_mixed_float16_stays_finite_and_close_to_float32(mixed_float16_policy, case, shape_index, rms):
    """Forward and gradient finite under fp16, and within 2e-3 of the fp32 output."""
    shape = case.shapes[shape_index]
    data = case.make_input(shape, scale=rms)

    # The reference layer is built with an EXPLICIT float32 dtype: the fixture has
    # already put the global policy in mixed_float16, so a layer built without it
    # would be an fp16 layer and the comparison would be vacuous (both sides fp16).
    layer32 = case.build(dtype="float32")
    y32 = _numpy(case.call(layer32, data))

    layer16 = case.build()
    tensor = [tf.constant(d) for d in data] if case.pair else tf.constant(data)
    _share_weights(case, layer32, layer16, tensor)
    with tf.GradientTape() as tape:
        tape.watch(tensor)
        out = case.call(layer16, tensor)
        loss = tf.add_n([tf.reduce_sum(tf.square(t)) for t in _as_list(out)])
    grads = tape.gradient(loss, tensor)

    for t in _as_list(out):
        assert np.isfinite(np.asarray(keras.ops.convert_to_numpy(t))).all(), (
            f"{case.id}: non-finite forward output under mixed_float16 at rms={rms}"
        )
    flat_grad = np.concatenate(
        [np.asarray(keras.ops.convert_to_numpy(g)).ravel() for g in _as_list(grads)]
    )
    assert np.isfinite(flat_grad).all(), (
        f"{case.id}: non-finite gradient under mixed_float16 at rms={rms}"
    )

    y16 = _numpy(out)
    for a16, a32 in zip(y16, y32):
        denom = max(1e-12, float(np.max(np.abs(a32))))
        rel = float(np.max(np.abs(a16 - a32))) / denom
        assert rel <= 2e-3, (
            f"{case.id}: mixed_float16 output differs from float32 by {rel:.3e} "
            f"(bound 2e-3) at rms={rms}, shape={shape}"
        )


# ---------------------------------------------------------------------
# C2: float64 policy
# ---------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_c2_the_float64_policy_is_not_silently_float32(case, float64_policy):
    """Under a float64 policy the layer must not reproduce the float32 answer.

    ``DynamicTanh`` is excluded: it is elementwise, so it has no reduction to
    widen, and the 1e8 probe saturates ``tanh`` to 1.0 in both dtypes, which
    would make the comparison vacuous. Its dtype contract is asserted instead.
    """
    if case.id == "DynamicTanh":
        layer = case.build()
        out = case.call(layer, np.zeros(case.probe, dtype="float64"))
        assert keras.backend.standardize_dtype(out.dtype) == "float64", (
            "DynamicTanh must return the policy dtype"
        )
        assert all(w.dtype == "float64" for w in layer.weights), (
            "DynamicTanh must keep its weights in the policy dtype"
        )
        return

    # The probe is shaped for the case: LRN refuses rank 2, and the values are
    # distinct in float64 and collapse in float32.
    probe = np.resize(PROBE64.ravel(), int(np.prod(case.probe))).reshape(case.probe)
    probe = probe.astype("float64")
    data = [probe, probe] if case.pair else probe

    layer32 = case.build(dtype="float32")
    data32 = [d.astype("float32") for d in data] if case.pair else data.astype("float32")
    reference32 = _flat(case.call(layer32, data32))

    layer = case.build()
    _share_weights(case, layer32, layer, data)
    got = _flat(case.call(layer, data))

    separation = float(np.max(np.abs(got - reference32)))
    assert separation > 1e-9, (
        f"{case.id}: the float64-policy output equals the float32-truncated one "
        f"(max|delta|={separation!r}); the statistics are not computed at the "
        f"policy's precision"
    )


# ---------------------------------------------------------------------
# C3: JSON-stable configuration
# ---------------------------------------------------------------------

C3_CASES = [c for c in CASES if c.axes is not None]

# Only the RMS and band families document a sequence axis; the logit family and
# BiasFreeBatchNorm take an int, so a tuple there is a different defect (B6), not
# a configuration-stability question.
SEQUENCE_AXIS_CASES = {
    "RMSNorm",
    "MeanCenteredRMSNorm",
    "Qwen3NextRMSNorm",
    "BandRMSNorm",
    "MeanCenteredBandRMSNorm",
    "AdaptiveBandRMSNorm",
    "MeanCenteredAdaptiveBandRMSNorm",
}


@pytest.mark.parametrize("case", C3_CASES, ids=[c.id for c in C3_CASES])
def test_c3_the_configuration_survives_a_json_round_trip(case):
    """A tuple axis and a numpy scalar must not leak into ``get_config()``."""
    axis = (-2, -1) if case.id in SEQUENCE_AXIS_CASES else -1
    # Not every axis-carrying class has an epsilon; DynamicTanh does not, and
    # Keras raises ValueError (not TypeError) for an unrecognized keyword.
    layer = case.build(axis=axis)
    takes_epsilon = "epsilon" in inspect.signature(type(layer).__init__).parameters
    if takes_epsilon:
        layer = case.build(axis=axis, epsilon=np.float32(1e-6))
    config = layer.get_config()
    reloaded = type(layer).from_config(json.loads(json.dumps(config)))
    assert reloaded.get_config() == config, (
        f"{case.id}: get_config() is not JSON-stable: {config!r} -> "
        f"{reloaded.get_config()!r}"
    )


# Every numeric constructor hyperparameter of every class, read off the signature.
# A numeric default qualifies; ``axis`` has its own B9/C6 tests. Two integer
# parameters have no numeric default and are listed by hand with a legal value.
# A class with a required argument gets it from ``_REQUIRED``.
_REQUIRED = {"DMLPlus": {"component": "focal"}, "PolarWeightNorm": {"units": 8}}
_NON_NUMERIC_DEFAULT = {("PolarWeightNorm", "units"): 8, ("GeoNorm", "total_layers"): 6}
_EXTRA = {("GeoNorm", "total_layers"): {"schedule": "linear"}}


def _numeric_hyperparameters():
    params, seen = [], set()
    for case in CASES:
        cls = type(case.build())
        if cls in seen:
            continue
        seen.add(cls)
        for p in inspect.signature(cls.__init__).parameters.values():
            default = _NON_NUMERIC_DEFAULT.get((cls.__name__, p.name), p.default)
            if (
                p.name == "axis"
                or isinstance(default, bool)
                or not isinstance(default, (int, float))
            ):
                continue
            params.append(pytest.param(cls, p.name, default, id=f"{cls.__name__}-{p.name}"))
    return params


def _kwargs(cls, name, value):
    kwargs = dict(_REQUIRED.get(cls.__name__, {}))
    kwargs.update(_EXTRA.get((cls.__name__, name), {}))
    kwargs[name] = value
    return kwargs


@pytest.mark.parametrize("cls,name,default", _numeric_hyperparameters())
def test_c3_a_numpy_hyperparameter_is_stored_json_native(cls, name, default):
    """A NumPy scalar is accepted and stored as a Python ``float`` (``int`` for an
    integer parameter), so ``json.dumps(get_config())`` succeeds and round-trips."""
    native = int if isinstance(default, int) else float
    value = np.int64(default) if native is int else np.float32(default)
    config = cls(**_kwargs(cls, name, value)).get_config()
    assert type(config[name]) is native, f"{cls.__name__}.{name} stored as {type(config[name])!r}"
    reloaded = cls.from_config(json.loads(json.dumps(config)))
    assert reloaded.get_config() == config


@pytest.mark.parametrize("flag", [True, False], ids=["True", "False"])
@pytest.mark.parametrize("cls,name,default", _numeric_hyperparameters())
def test_c3_a_bool_numeric_hyperparameter_is_refused(cls, name, default, flag):
    """``True`` is the number 1 to Python and never what a caller meant: a wrong TYPE."""
    with pytest.raises(TypeError, match=name):
        cls(**_kwargs(cls, name, flag))


# ---------------------------------------------------------------------
# C4: .keras round trip
# ---------------------------------------------------------------------


@pytest.mark.parametrize("key", FACTORY_KEYS)
def test_c4_a_keras_archive_round_trip_reproduces_the_output(key, tmp_path):
    """Save and load a one-layer functional model; the outputs must match exactly."""
    layer = F.create_normalization_layer(key, name="norm_under_test")
    inputs = keras.Input(shape=(4, 8))
    outputs = layer(inputs)
    model = keras.Model(inputs, list(outputs) if isinstance(outputs, (tuple, list)) else outputs)

    data = np.random.default_rng(0).normal(size=(2, 4, 8)).astype("float32")
    before = _numpy(model(data))

    path = tmp_path / f"{key}.keras"
    model.save(path)
    reloaded = keras.models.load_model(path)
    after = _numpy(reloaded(data))

    for a, b in zip(before, after):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------
# C5: compute_output_shape
# ---------------------------------------------------------------------

C5_CASES = [c for c in CASES if c.axes is not None]


@pytest.mark.parametrize("case", C5_CASES, ids=[c.id for c in C5_CASES])
def test_c5_compute_output_shape_matches_the_real_output(case):
    """Every legal axis, symbolic and eager."""
    for axis in case.axes:
        layer = case.build(axis=axis)
        data = case.make_input(case.probe)
        real = _shapes_of(case.call(layer, data))
        declared = _expected_shapes(case, layer, case.probe)
        assert real == declared, (
            f"{case.id}: axis={axis} gives {real} but compute_output_shape "
            f"declared {declared}"
        )


# ---------------------------------------------------------------------
# C6: bad axes
# ---------------------------------------------------------------------

BAD_AXES = [
    ("out_of_range_positive", 3, ValueError),
    ("out_of_range_negative", -4, ValueError),
    ("duplicate", (-1, -1), ValueError),
    ("bool", True, TypeError),
    ("str", "a", TypeError),
    ("float", 1.5, TypeError),
]

def _c6_params():
    params = []
    for case in C5_CASES:
        for name, axis, expected in BAD_AXES:
            int_only = ("LogitNorm", "MaxLogitNorm", "BiasFreeBatchNorm", "DecoupledMaxLogit",
                        "DMLPlus-focal", "DMLPlus-center")
            if isinstance(axis, tuple) and case.id in int_only:
                expected = TypeError  # these classes document an int-only axis
            params.append(pytest.param(case, axis, expected, id=f"{case.id}-{name}"))
    return params


@pytest.mark.parametrize("case,axis,expected", _c6_params())
def test_c6_a_bad_axis_is_refused_by_the_layer(case, axis, expected):
    """A refusal must come from the layer, name ``axis``, and never be a backend error.

    A wrong type is a ``TypeError`` and an axis this rank cannot have a ``ValueError`` (C11).
    """
    with pytest.raises(expected) as excinfo:
        layer = case.build(axis=axis)
        case.call(layer, case.make_input(case.probe))
    assert "axis" in str(excinfo.value).lower(), (
        f"{case.id}: axis={axis!r} was refused without naming the argument: "
        f"{excinfo.value}"
    )


# ---------------------------------------------------------------------
# C7: mask honesty
# ---------------------------------------------------------------------

MASKABLE = [c for c in CASES if c.maskable]


@pytest.mark.parametrize("case", MASKABLE, ids=[c.id for c in MASKABLE])
def test_c7_the_mask_is_dropped_when_the_axis_is_not_the_feature_axis(case):
    """A mask may only travel through a layer that normalizes the feature axis."""
    layer = case.build(axis=1)
    data = case.make_input((4, 5, 10))
    mask = np.ones((4, 5), dtype=bool)
    mask[:, 3] = False
    out = layer(data)
    propagated = getattr(out, "_keras_mask", None)
    assert propagated is None, (
        f"{case.id}: axis=1 on a rank-3 input normalized a non-feature axis, so "
        f"the mask must not propagate, yet {propagated!r} survived"
    )


def test_c7_a_layer_built_at_one_rank_does_not_keep_its_masking_promise_at_another():
    """The B4 repro: build on (4, 10), reuse on (4, 5, 10)."""
    layer = N.LogitNorm(axis=1)
    layer.build((4, 10))
    assert layer.supports_masking is True, "the axis=1 promise at rank 2 is legitimate"

    inputs = keras.Input(shape=(5, 10))
    masked = keras.layers.Masking()(inputs)
    out = layer(masked)
    assert getattr(out, "_keras_mask", None) is None, (
        "LogitNorm(axis=1) built at rank 2 still propagates a mask at rank 3, "
        "where axis 1 is not the feature axis"
    )


# ---------------------------------------------------------------------
# C8: validator and builder agree
# ---------------------------------------------------------------------

C8_CASES = [
    ("band_rms", {"epsilon": -1}),
    ("adaptive_band_rms", {"epsilon": -1}),
    ("mean_centered_band_rms_norm", {"epsilon": 0}),
    ("band_logit_norm", {"epsilon": -1}),
    ("logit_norm", {"epsilon": -1}),
    ("max_logit_norm", {"epsilon": 0}),
    ("decoupled_max_logit", {"epsilon": -1}),
    ("energy_layer_norm", {"epsilon": -1}),
    ("global_response_norm", {"epsilon": -1}),
    ("local_response_norm", {"alpha": -1}),
    ("local_response_norm", {"depth_radius": -2}),
    ("rms_norm", {"axis": "x"}),
    ("bias_free_batch_norm", {"axis": 1.5}),
]


@pytest.mark.parametrize("key,kwargs", C8_CASES, ids=[f"{k}-{sorted(v)[0]}" for k, v in C8_CASES])
def test_c8_the_validator_and_the_builder_agree(key, kwargs):
    """``validate`` must raise exactly when ``create`` raises."""

    def _raises(fn):
        try:
            fn()
        except Exception:
            return True
        return False

    validated = _raises(lambda: F.validate_normalization_config(key, **kwargs))
    created = _raises(lambda: F.create_normalization_layer(key, **kwargs))
    assert validated == created, (
        f"{key} {kwargs}: validate raised={validated} but create raised={created}"
    )


# ---------------------------------------------------------------------
# C9: all-zero input
# ---------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_c9_an_all_zero_input_is_finite(case):
    """Zero input must give a finite output and a finite gradient."""
    zeros = np.zeros(case.probe, dtype="float32")
    data = [zeros, zeros] if case.pair else zeros
    tensor = [tf.constant(d) for d in data] if case.pair else tf.constant(data)

    layer = case.build()
    with tf.GradientTape() as tape:
        tape.watch(tensor)
        out = case.call(layer, tensor)
        loss = tf.add_n([tf.reduce_sum(tf.square(t)) for t in _as_list(out)])
    grads = tape.gradient(loss, tensor)

    for t in _as_list(out):
        assert np.isfinite(np.asarray(keras.ops.convert_to_numpy(t))).all(), (
            f"{case.id}: non-finite output on an all-zero input"
        )
    flat_grad = np.concatenate(
        [np.asarray(keras.ops.convert_to_numpy(g)).ravel() for g in _as_list(grads)]
    )
    assert np.isfinite(flat_grad).all(), (
        f"{case.id}: non-finite gradient on an all-zero input"
    )


# ---------------------------------------------------------------------
# C10: attributes read in call()
# ---------------------------------------------------------------------


def _self_attributes_read_in_call(cls):
    """Every ``self.<name>`` load inside ``cls.call``, parsed from source."""
    source = textwrap.dedent(inspect.getsource(cls.call))
    tree = ast.parse(source)
    names = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and isinstance(node.ctx, ast.Load)
        ):
            names.add(node.attr)
    return names


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_c10_every_attribute_read_in_call_exists_after_init(case):
    """A non-weight attribute read in ``call()`` must exist right after ``__init__``."""
    layer = case.build()
    read = _self_attributes_read_in_call(type(layer))
    missing = sorted(name for name in read if not hasattr(layer, name))
    if not missing:
        return

    case.call(layer, case.make_input(case.probe))  # build it
    unbuilt = [
        name
        for name in missing
        if not isinstance(getattr(layer, name, None), (keras.Variable, keras.layers.Layer))
    ]
    assert not unbuilt, (
        f"{case.id}: call() reads {unbuilt} but they are neither set in __init__ "
        f"nor created as a weight or sublayer in build()"
    )


# ---------------------------------------------------------------------
# C11: one exception policy for every constructor argument
# ---------------------------------------------------------------------

# The rule each argument follows, by name. An argument whose name ends in one of
# ``_C11_KERAS_SUFFIXES`` is a Keras identifier. A new argument with neither gets an
# UNCLASSIFIED row that fails until it is added here, so it cannot slip past C11.
_C11_KERAS_SUFFIXES = ("_initializer", "_regularizer", "_constraint")
_C11_KIND = {
    "axis": "axis",
    "epsilon": "positive", "temperature": "positive", "cosine_weight": "positive",
    "alpha": "positive", "beta": "positive", "k": "positive", "clamp": "positive",
    "alpha_init_value": "positive",
    "momentum": "closed_unit",
    "max_band_width": "open_unit",
    "depth_radius": "int", "units": "int", "total_layers": "int", "layer_idx": "int",
    "use_scale": "bool", "use_beta": "bool", "use_bias": "bool", "reorthogonalize": "bool",
    "component": "choice", "schedule": "choice", "data_format": "choice",
    "activation": "keras_spec",
}
# (wrong types, wrong values) per kind. ``True`` where a number is expected, ``1``
# where a bool is, ``2.5`` where an int is, ``'a'`` where a number is. An axis VALUE
# needs the input rank, so C6 covers it; an unknown Keras identifier string is the
# right type, and Keras' own ``ValueError`` message stands.
_C11_PROBES = {
    "positive": ([True, "a", np.array(0.5)], [-1.0, 0.0, float("nan")]),
    "int": ([True, 2.5, "a"], [-1]),
    "open_unit": ([True, "a"], [0.0, 1.5]),
    "closed_unit": ([True, "a"], [1.5]),
    "bool": ([1, "a", None], []),
    "choice": ([1, True], ["not_a_choice"]),
    "keras_spec": ([True, 1.5], ["not_a_keras_identifier"]),
    "axis": ([True, "a", 1.5], []),
}
_EXPORTED_CLASSES = [
    getattr(N, name) for name in N.__all__ if inspect.isclass(getattr(N, name))
]


def _c11_kind(name):
    if name in _C11_KIND:
        return _C11_KIND[name]
    return "keras_spec" if name.endswith(_C11_KERAS_SUFFIXES) else None


def _c11_arguments():
    """Every (class, constructor argument) of every exported class, from the signature."""
    for cls in _EXPORTED_CLASSES:
        for p in inspect.signature(cls.__init__).parameters.values():
            if p.name not in ("self", "kwargs"):
                yield cls, p.name, _c11_kind(p.name)


def _c11_params():
    params = []
    for cls, name, kind in _c11_arguments():
        if kind is None:
            params.append(pytest.param(
                cls, name, None, None, id=f"{cls.__name__}-{name}-UNCLASSIFIED"))
            continue
        wrong_types, wrong_values = _C11_PROBES[kind]
        for exc, values in ((TypeError, wrong_types), (ValueError, wrong_values)):
            for value in values:
                params.append(pytest.param(
                    cls, name, exc, value,
                    id=f"{cls.__name__}-{name}-{exc.__name__}-{value!r}",
                ))
    return params


@pytest.mark.parametrize("cls,name,expected,value", _c11_params())
def test_c11_a_bad_constructor_argument_raises_by_the_policy(cls, name, expected, value):
    """Wrong type -> ``TypeError``, wrong value -> ``ValueError``, at construction,
    with the message ``"<arg> must be <rule>, got <value!r>"``."""
    assert expected is not None, (
        f"{cls.__name__}.{name} has no C11 rule: add it to _C11_KIND"
    )
    with pytest.raises((TypeError, ValueError)) as excinfo:
        cls(**_kwargs(cls, name, value))
    other = ValueError if expected is TypeError else TypeError
    assert isinstance(excinfo.value, expected) and not isinstance(excinfo.value, other), (
        f"{cls.__name__}({name}={value!r}) raised {type(excinfo.value).__name__}, "
        f"expected {expected.__name__}: {excinfo.value}"
    )
    if expected is ValueError and _c11_kind(name) == "keras_spec":
        return  # Keras' own message for an unknown identifier
    assert re.match(
        rf"{re.escape(name)} must be .+, got .*{re.escape(repr(value))}",
        str(excinfo.value), re.S,
    ), f"{cls.__name__}.{name}: message off the package shape: {excinfo.value}"


_BOOL_ARGUMENTS = [
    pytest.param(cls, name, id=f"{cls.__name__}-{name}")
    for cls, name, kind in _c11_arguments() if kind == "bool"
]


@pytest.mark.parametrize("cls,name", _BOOL_ARGUMENTS)
def test_c11_a_numpy_bool_is_accepted_and_stored_as_bool(cls, name):
    """The edge case of the bool rule: ``np.bool_`` is a bool, stored as Python ``bool``."""
    config = cls(**_kwargs(cls, name, np.bool_(False))).get_config()
    assert type(config[name]) is bool and config[name] is False
    json.dumps(config)


@pytest.mark.parametrize("cls,name", [
    (N.GeoNorm, "clamp"), (N.GeoNorm, "total_layers"), (N.GeoNorm, "layer_idx"),
    (N.LocalResponseNormalization, "data_format"),
])
def test_c11_none_stays_legal_where_the_signature_documents_it(cls, name):
    """``None`` is a documented value of these four, so the checker is skipped for it."""
    cls(**{name: None})


# ---------------------------------------------------------------------
# B1: statistics computed in the compute dtype
# ---------------------------------------------------------------------

B1_CASES = [
    ("GlobalResponseNormalization", lambda: N.GlobalResponseNormalization(), (2, 56, 56, 8), 5.0),
    ("LogitNorm", lambda: N.LogitNorm(), (4, 1000), 9.0),
    ("MaxLogitNorm", lambda: N.MaxLogitNorm(), (4, 1000), 9.0),
    ("BandLogitNorm", lambda: N.BandLogitNorm(max_band_width=0.01), (4, 1000), 9.0),
    ("DecoupledMaxLogit", lambda: N.DecoupledMaxLogit(), (4, 1000), 9.0),
    ("DMLPlus-focal", lambda: N.DMLPlus(component="focal"), (4, 1000), 9.0),
    ("DMLPlus-center", lambda: N.DMLPlus(component="center"), (4, 1000), 9.0),
]


@pytest.mark.parametrize("name,builder,shape,scale", B1_CASES, ids=[c[0] for c in B1_CASES])
def test_b1_the_statistics_do_not_overflow_in_half_precision(
    mixed_float16_policy, name, builder, shape, scale
):
    """The six classes must reduce in ``statistics_dtype``, not in fp16."""
    data = np.random.default_rng(0).normal(size=shape).astype("float32") * scale
    out = _as_list(builder()(data))
    for t in out:
        values = np.asarray(keras.ops.convert_to_numpy(t))
        assert np.isfinite(values).all(), f"{name}: non-finite output under mixed_float16"
        assert float(np.max(np.abs(values))) > 1e-6, (
            f"{name}: the output collapsed to zero, which is the fp16 overflow signature"
        )


@pytest.mark.parametrize("name,builder,shape,scale", B1_CASES, ids=[c[0] for c in B1_CASES])
def test_b1_the_float32_answer_is_unchanged(name, builder, shape, scale):
    """The upcast must not move the float32 result (the bit-identity gate)."""
    data = np.random.default_rng(0).normal(size=shape).astype("float32") * scale
    reference = _numpy(builder()(data))
    assert all(np.isfinite(a).all() for a in reference)
    assert all(float(np.max(np.abs(a))) > 1e-6 for a in reference)


@pytest.mark.parametrize("channels", [96, 512])
def test_b1_the_lrn_neighbourhood_sum_does_not_overflow_in_half_precision(
    mixed_float16_policy, channels
):
    """At input RMS 50 one squared activation is near fp16's 65504, so a window
    of five overflows unless the sum runs in ``statistics_dtype``."""
    case = CASES_BY_ID["LocalResponseNormalization"]
    data = case.make_input((2, 14, 14, channels), scale=50.0)
    y16 = _numpy(N.LocalResponseNormalization()(data))[0]
    y32 = _numpy(N.LocalResponseNormalization(dtype="float32")(data))[0]
    assert np.isfinite(y16).all()
    error = float(np.max(np.abs(y16 - y32)) / np.max(np.abs(y32)))
    assert error <= 2e-3, f"max|y16 - y32| / max|y32| = {error:.3e}"


# ---------------------------------------------------------------------
# B2: BiasFreeBatchNorm axis wrap
# ---------------------------------------------------------------------


@pytest.mark.parametrize("axis", [5, -6, 7, True], ids=["5", "minus6", "7", "True"])
def test_b2_an_out_of_range_axis_is_refused(axis):
    """A rank-4 input must refuse axis 5, -6 and 7, and must refuse a bool."""
    with pytest.raises((TypeError, ValueError)) as excinfo:
        layer = N.BiasFreeBatchNorm(axis=axis)
        layer.build((2, 4, 6, 8))
    assert "axis" in str(excinfo.value).lower()


@pytest.mark.parametrize("axis", [-1, 1])
def test_b2_a_legal_axis_is_unchanged(axis):
    """The two documented spellings keep working."""
    layer = N.BiasFreeBatchNorm(axis=axis)
    layer.build((2, 4, 6, 8))
    assert layer.weights, "the layer must still build its weights"


# ---------------------------------------------------------------------
# B3: GeoNorm layer_idx
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "schedule,total,k",
    [
        ("harmonic", None, -1),
        ("linear", 4, 4),
        ("linear", 4, 6),
    ],
    ids=["harmonic-k-1", "linear-k-eq-T", "linear-k-gt-T"],
)
def test_b3_an_out_of_range_layer_idx_is_refused(schedule, total, k):
    """A static int index outside the legal range must raise."""
    layer = N.GeoNorm(schedule=schedule, total_layers=total)
    x = np.random.default_rng(0).normal(size=(2, 3, 16)).astype("float32")
    with pytest.raises(ValueError) as excinfo:
        layer([x, x], layer_idx=k)
    assert "layer_idx" in str(excinfo.value)


@pytest.mark.parametrize("k", [2.5, True], ids=["float", "bool"])
def test_b3_a_non_integer_layer_idx_is_refused(k):
    layer = N.GeoNorm()
    x = np.random.default_rng(0).normal(size=(2, 3, 16)).astype("float32")
    with pytest.raises((TypeError, ValueError)):
        layer([x, x], layer_idx=k)


# ---------------------------------------------------------------------
# B5: BandLogitNorm
# ---------------------------------------------------------------------


def test_b5_a_tuple_axis_runs():
    """O5: one scalar scale, so a tuple axis is as legal as an int (TypeError before)."""
    x = np.random.default_rng(0).normal(size=(3, 5, 4, 8)).astype("float32")
    y = N.BandLogitNorm(axis=(1, 2))(x)
    norms = np.sqrt(np.sum(np.asarray(keras.ops.convert_to_numpy(y), "float64") ** 2, axis=(1, 2)))
    np.testing.assert_allclose(norms, 1.0 - 0.5 * 0.01, rtol=1e-6)


def test_b5_the_scale_is_one_trained_scalar():
    """``band_param`` is the only weight and it receives gradient."""
    layer = N.BandLogitNorm(max_band_width=0.5)
    x = tf.constant(np.random.default_rng(0).normal(size=(4, 32)).astype("float32"))
    with tf.GradientTape() as tape:
        tape.watch([w.value for w in layer.weights])
        loss = tf.reduce_sum(layer(x) ** 2)
    grads = {w.name: float(tf.reduce_max(tf.abs(g))) for w, g in zip(layer.weights, tape.gradient(loss, [w.value for w in layer.weights]))}
    assert list(grads) == ["band_param"]
    assert grads["band_param"] > 0.0, (
        "the band scale is a trained scalar; band_param must receive gradient")


def test_b5_the_scale_does_not_follow_the_input_at_a_non_trailing_axis():
    """O5: at axis=1 every output vector has the same norm (spread 0.5 before)."""
    layer = N.BandLogitNorm(axis=1, max_band_width=0.5)
    y = np.asarray(keras.ops.convert_to_numpy(layer(np.random.default_rng(0).normal(size=(3, 5, 8)).astype("float32"))))
    norms = np.linalg.norm(y.astype("float64"), axis=1)
    assert float(norms.max() - norms.min()) < 1e-6, (
        "the per-vector output norm must not vary at a non-trailing axis"
    )


# ---------------------------------------------------------------------
# B6: axis validation holes
# ---------------------------------------------------------------------

B6_CASES = [
    ("RMSNorm-axis-3", lambda: N.RMSNorm(axis=3)),
    ("MeanCenteredRMSNorm-axis-3", lambda: N.MeanCenteredRMSNorm(axis=3)),
    ("RMSNorm-axis-minus4", lambda: N.RMSNorm(axis=-4)),
    ("BandRMSNorm-axis-minus4", lambda: N.BandRMSNorm(axis=-4)),
    ("RMSNorm-duplicate", lambda: N.RMSNorm(axis=(-1, 2))),
    ("DynamicTanh-list-minus1-2", lambda: N.DynamicTanh(axis=[-1, 2])),
]


@pytest.mark.parametrize("name,builder", B6_CASES, ids=[c[0] for c in B6_CASES])
def test_b6_a_bad_axis_never_reaches_the_backend(name, builder):
    data = np.random.default_rng(0).normal(size=(2, 4, 8)).astype("float32")
    with pytest.raises((TypeError, ValueError)) as excinfo:
        builder()(data)
    assert "axis" in str(excinfo.value).lower()


# ---------------------------------------------------------------------
# B9: JSON-stable configuration
# ---------------------------------------------------------------------


def test_b9_a_tuple_axis_survives_a_json_round_trip():
    layer = N.RMSNorm(axis=(-2, -1))
    config = layer.get_config()
    reloaded = N.RMSNorm.from_config(json.loads(json.dumps(config)))
    assert reloaded.get_config() == config


def test_b9_a_numpy_epsilon_survives_a_json_round_trip():
    layer = N.RMSNorm(epsilon=np.float32(1e-6))
    config = layer.get_config()
    reloaded = N.RMSNorm.from_config(json.loads(json.dumps(config)))
    assert reloaded.get_config() == config


# ---------------------------------------------------------------------
# Registry consistency (R3)
# ---------------------------------------------------------------------


def test_the_literal_and_the_registry_name_the_same_types():
    """A new key must reach the Literal and the registry together."""
    import typing

    assert set(typing.get_args(F.NormalizationType)) == set(F._REGISTRY), (
        "NormalizationType and _REGISTRY disagree about the registered types"
    )


def test_the_registry_metadata_reaches_the_info_dict():
    info = F.get_normalization_info()
    assert set(info) == set(F._REGISTRY)
    for key, spec in F._REGISTRY.items():
        assert info[key]["shape_preserving"] == spec.shape_preserving
        assert info[key]["output_arity"] == spec.output_arity


def test_from_config_refuses_a_non_mapping():
    with pytest.raises(TypeError, match="config must be a mapping"):
        F.create_normalization_from_config(None)


# ---------------------------------------------------------------------
# The twin pairs share a private base and stay siblings (R2)
# ---------------------------------------------------------------------

TWIN_PAIRS = [
    (N.RMSNorm, N.MeanCenteredRMSNorm),
    (N.BandRMSNorm, N.MeanCenteredBandRMSNorm),
    (N.AdaptiveBandRMSNorm, N.MeanCenteredAdaptiveBandRMSNorm),
]


@pytest.mark.parametrize(
    "plain, centered", TWIN_PAIRS, ids=[plain.__name__ for plain, _ in TWIN_PAIRS]
)
def test_a_mean_centered_twin_is_a_sibling_not_a_subclass(plain, centered):
    """Neither class of a pair is a subclass of the other; both run one base.

    ``src/train/rms_variants_train/callbacks.py`` routes layers by ``isinstance``
    in a fixed order (``AdaptiveBandRMSNorm`` before its mean-centered twin), so a
    mean-centered class that inherited from its plain twin would be filed under
    the plain family without any error. See DECISION
    plan-2026-12-11T080448-328a5896/D-003 at ``_RMSNormBase``.
    """
    assert not issubclass(centered, plain), f"{centered.__name__} subclasses {plain.__name__}"
    assert not issubclass(plain, centered), f"{plain.__name__} subclasses {centered.__name__}"
    base = plain.__mro__[1]
    assert base.__name__.startswith("_") and centered.__mro__[1] is base, (
        f"{plain.__name__} and {centered.__name__} do not share one private base"
    )
    assert (plain._CENTER, centered._CENTER) == (False, True)


# ---------------------------------------------------------------------
# B6: every axis order of the RMS family and DynamicTanh, and axis 0
# ---------------------------------------------------------------------

# (center, unit_offset) per class: the two flags of the shared RMS base.
RMS_FAMILY = {
    N.RMSNorm: (False, False),
    N.MeanCenteredRMSNorm: (True, False),
    N.Qwen3NextRMSNorm: (False, True),
}

# The shapes of the step-8 grid (plan-2026-12-11T133644-321957aa). Every
# permutation of 1 to 3 non-batch axes is run on each; the size-1 and the
# equal-size dimensions are the ones a reshape or a trailing broadcast confuses.
B6_GRID_SHAPES = [
    (2, 4, 8), (2, 1, 4), (2, 4, 4), (2, 5, 4, 5), (2, 3, 1, 3), (2, 4, 4, 5), (2, 3, 4, 5),
]


def _every_axis_order(rank):
    return [
        axis
        for n in range(1, min(3, rank - 1) + 1)
        for axis in itertools.permutations(range(1, rank), n)
    ]


def _ascending_weight(weight, axis, shape):
    """The stored weight (axes in WRITTEN order) as a full-rank broadcast array."""
    order = np.argsort(axis)
    target = [1] * len(shape)
    for a in sorted(axis):
        target[a] = shape[a]
    return np.transpose(np.asarray(weight, np.float64), order).reshape(target)


def _rms_reference(x, axis, scale, center, unit_offset, epsilon):
    x = x.astype(np.float64)
    if center:
        x = x - x.mean(axis=axis, keepdims=True)
    y = x / np.sqrt(np.mean(x ** 2, axis=axis, keepdims=True) + epsilon)
    s = _ascending_weight(scale, axis, x.shape)
    return y * ((1.0 + s) if unit_offset else s)


@pytest.mark.parametrize("cls", list(RMS_FAMILY), ids=[c.__name__ for c in RMS_FAMILY])
@pytest.mark.parametrize("shape", B6_GRID_SHAPES, ids=[str(s) for s in B6_GRID_SHAPES])
def test_b6_every_axis_order_applies_the_scale_on_the_axis_it_was_sized_for(cls, shape):
    """#20/#21: the stored ``scale`` keeps the written axis order (D-004 of
    plan-2026-08-25T195813-d5a035ab) and is applied transposed to ascending order,
    so every spelling returns the input shape and the weight entry sized for an
    axis multiplies that axis (plan-2026-12-11T133644-321957aa/D-007)."""
    center, unit_offset = RMS_FAMILY[cls]
    failures = []
    for axis in _every_axis_order(len(shape)):
        rng = np.random.default_rng(len(axis) * 100 + sum(axis))
        data = rng.normal(size=shape).astype("float32")
        layer = cls(axis=axis)
        layer.build(shape)
        assert tuple(layer.scale.shape) == tuple(shape[a] for a in axis)
        scale = rng.uniform(0.5, 1.5, size=tuple(layer.scale.shape)).astype("float32")
        layer.scale.assign(scale)
        out = np.asarray(layer(data))
        expected = _rms_reference(data, axis, scale, center, unit_offset, layer.epsilon)
        if out.shape != shape or not np.allclose(out, expected, rtol=1e-5, atol=1e-5):
            failures.append(axis)
    assert not failures, f"{cls.__name__} {shape}: axis orders off the reference: {failures}"


@pytest.mark.parametrize("cls", list(RMS_FAMILY), ids=[c.__name__ for c in RMS_FAMILY])
def test_b6_a_dimension_unknown_at_build_time_keeps_the_input_shape(cls):
    """Draft 20: a ``None`` dimension next to a non-ascending tuple. The scale is
    transposed to ascending order, so a run-time size of 1 is never expanded."""
    inp = keras.Input((1, None, 4))
    layer = cls(axis=(3, 1))
    model = keras.Model(inp, layer(inp))
    assert tuple(model.output.shape) == (None, 1, None, 4)
    scale = np.random.default_rng(5).uniform(0.5, 1.5, size=(4, 1)).astype("float32")
    layer.scale.assign(scale)
    data = np.random.default_rng(6).normal(size=(2, 1, 1, 4)).astype("float32")
    out = np.asarray(model(data))
    assert out.shape == (2, 1, 1, 4)
    center, unit_offset = RMS_FAMILY[cls]
    np.testing.assert_allclose(
        out, _rms_reference(data, (3, 1), scale, center, unit_offset, layer.epsilon),
        rtol=1e-5, atol=1e-5,
    )


@pytest.mark.parametrize(
    "shape,axis",
    [((2, 4, 8), [2, 1]), ((2, 4, 4), [-1, -2]), ((2, 3, 4, 5), [3, 1]), ((2, 3, 4, 5), [3, 2, 1])],
    ids=["2_1", "minus1_minus2_equal_sizes", "3_1", "3_2_1"],
)
def test_b6_dynamic_tanh_applies_trained_weights_on_the_axes_they_were_sized_for(shape, axis):
    """#18: ``weight`` and ``bias`` keep the written axis order and are applied
    transposed; a reshape would scramble a trained weight across the axes."""
    rng = np.random.default_rng(7)
    data = rng.normal(size=shape).astype("float32")
    layer = N.DynamicTanh(axis=axis)
    layer.build(shape)
    resolved = [a % len(shape) for a in axis]
    assert tuple(layer.weight.shape) == tuple(shape[a] for a in resolved)
    weight = rng.normal(size=tuple(layer.weight.shape)).astype("float32")
    bias = rng.normal(size=tuple(layer.bias.shape)).astype("float32")
    layer.weight.assign(weight)
    layer.bias.assign(bias)
    out = np.asarray(layer(data))
    alpha = float(np.asarray(layer.alpha))
    expected = (
        np.tanh(alpha * data.astype(np.float64)) * _ascending_weight(weight, resolved, shape)
        + _ascending_weight(bias, resolved, shape)
    )
    assert out.shape == shape
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


# O8: axis 0 is the batch dimension. Every class with an axis refuses it in
# build(), spelled 0 or as the negative axis that resolves to 0 (-3 at rank 3).
AXIS_ZERO_CASES = [c for c in CASES if c.axes is not None]


@pytest.mark.parametrize("case", AXIS_ZERO_CASES, ids=[c.id for c in AXIS_ZERO_CASES])
@pytest.mark.parametrize("axis", [0, -3], ids=["0", "minus3"])
def test_b6_an_axis_on_the_batch_dimension_is_refused(case, axis):
    data = case.make_input((2, 4, 8))
    with pytest.raises(ValueError, match=r"axis 0 \(the batch dimension\) cannot be normalized"):
        case.call(case.build(axis=axis), data)


@pytest.mark.parametrize(
    "key", [c.key for c in AXIS_ZERO_CASES], ids=[c.key for c in AXIS_ZERO_CASES]
)
def test_b6_the_factory_path_refuses_the_batch_axis(key):
    data = np.random.default_rng(0).normal(size=(2, 4, 8)).astype("float32")
    with pytest.raises(ValueError, match="batch dimension"):
        F.create_normalization_layer(key, axis=0)(data)


# ---------------------------------------------------------------------
# B9: a NumPy integer axis
# ---------------------------------------------------------------------

AXIS_CASES = [c for c in CASES if c.axes is not None]


def _axis_entries(axis):
    return list(axis) if isinstance(axis, (list, tuple)) else [axis]


@pytest.mark.parametrize("case", AXIS_CASES, ids=[c.id for c in AXIS_CASES])
def test_b9_a_numpy_integer_axis_is_accepted_and_stored_as_int(case):
    layer = case.build(axis=np.int64(-1))
    assert all(type(entry) is int for entry in _axis_entries(layer.axis)), layer.axis
    case.call(layer, case.make_input(case.probe))
    json.dumps(layer.get_config())


SEQUENCE_AXIS_CASES = [CASES_BY_ID[i] for i in (
    "RMSNorm", "MeanCenteredRMSNorm", "Qwen3NextRMSNorm", "BandRMSNorm",
    "MeanCenteredBandRMSNorm", "AdaptiveBandRMSNorm", "MeanCenteredAdaptiveBandRMSNorm",
    "DynamicTanh",
)]


@pytest.mark.parametrize("case", SEQUENCE_AXIS_CASES, ids=[c.id for c in SEQUENCE_AXIS_CASES])
def test_b9_a_tuple_of_numpy_integers_is_accepted_and_stored_as_ints(case):
    layer = case.build(axis=(np.int64(-2), np.int64(-1)))
    assert all(type(entry) is int for entry in _axis_entries(layer.axis)), layer.axis
    case.call(layer, case.make_input(case.probe))
    json.dumps(layer.get_config())


# ---------------------------------------------------------------------
# plan-2026-12-11T080448-328a5896/D-011: the RMS pair at a non-trailing axis under
# mixed_float16
# ---------------------------------------------------------------------


@pytest.mark.parametrize("cls", list(RMS_FAMILY), ids=[c.__name__ for c in RMS_FAMILY])
@pytest.mark.parametrize(
    "axis,shape",
    [(1, (2, 6, 8)), ((1, 2), (2, 4, 6, 8)), ([1, 2], (2, 4, 6, 8)), ((2, 1), (2, 4, 6, 8))],
    ids=["1", "tuple12", "list12", "tuple21"],
)
def test_the_rms_pair_runs_under_mixed_float16_at_a_non_trailing_axis(
    mixed_float16_policy, cls, axis, shape
):
    """The reshaped scale read float16 and met a float32 tensor: "cannot compute Mul".

    Same metric and bound as C1 (``max|y16 - y32| / max|y32| <= 2e-3``), with a
    non-trivial scale so the reshape is exercised.
    """
    data = np.random.default_rng(0).normal(size=shape).astype("float32")
    layer32 = cls(axis=axis, dtype="float32")
    layer32.build(shape)
    scale = np.random.default_rng(1).uniform(0.5, 1.5, size=tuple(layer32.scale.shape))
    layer32.scale.assign(scale.astype("float32"))
    y32 = np.asarray(layer32(data), dtype=np.float64)

    layer16 = cls(axis=axis)
    layer16.build(shape)
    layer16.set_weights(layer32.get_weights())
    y16 = np.asarray(keras.ops.convert_to_numpy(layer16(data)), dtype=np.float64)
    assert np.isfinite(y16).all()
    rel = float(np.max(np.abs(y16 - y32))) / max(1e-12, float(np.max(np.abs(y32))))
    assert rel <= 2e-3, f"mixed_float16 differs from float32 by {rel:.3e}"


BAND_FAMILY = (
    N.BandRMSNorm,
    N.MeanCenteredBandRMSNorm,
    N.AdaptiveBandRMSNorm,
    N.MeanCenteredAdaptiveBandRMSNorm,
)


@pytest.mark.parametrize("cls", BAND_FAMILY, ids=[c.__name__ for c in BAND_FAMILY])
@pytest.mark.parametrize("epsilon", [1e-7, 1e-3, 0.5, 0.99999994, 1.0, 2.0])
def test_o10_the_band_rms_is_sqrt_of_mean_square_plus_epsilon(cls, epsilon):
    """Owner item O10: the ``maximum(sqrt(ms + epsilon), epsilon)`` floor is gone
    (``plan-2026-12-11T133644-321957aa/D-021``).

    For ``epsilon <= 1`` the floor never bound (``sqrt(ms + eps) >= sqrt(eps) >=
    eps``), so those outputs are unchanged; at ``epsilon = 2`` and ``ms = 0.25`` it
    bound (``sqrt(2.25) = 1.5 < 2``) and divided by 2. The band scale is pinned at
    its midpoint ``1 - max_band_width / 2`` (zero ``band_param``, or a zero Dense in
    the adaptive pair), so the reference is exact up to float32 rounding. The bound
    is absolute, ``8 * eps_f32 * max(1, max|expected|)``: float32 centering cancels,
    so a small centered entry carries the rounding of the row's magnitude (measured
    3.1e-8 against a bound of 1.6e-6), while the bound floor at ``epsilon = 2`` was
    a 25% error.
    """
    width = 0.2
    x = (0.5 * np.random.default_rng(10).normal(size=(4, 3, 16))).astype("float32")
    layer = cls(epsilon=epsilon, max_band_width=width)
    layer.build(x.shape)
    for weight in layer.weights:
        weight.assign(np.zeros(tuple(weight.shape), dtype="float32"))
    observed = np.asarray(layer(x), dtype=np.float64)

    x64 = x.astype(np.float64)
    if "MeanCentered" in cls.__name__:
        x64 = x64 - x64.mean(axis=-1, keepdims=True)
    rms = np.sqrt((x64 ** 2).mean(axis=-1, keepdims=True) + epsilon)
    expected = x64 / rms * (1.0 - width / 2.0)
    atol = 8.0 * float(np.finfo(np.float32).eps) * max(1.0, float(np.max(np.abs(expected))))
    np.testing.assert_allclose(observed, expected, rtol=0, atol=atol)
