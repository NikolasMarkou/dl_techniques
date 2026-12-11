"""Guard: ``GatedAttention`` normalizes q and k PER HEAD over ``head_dim``.

The Hugging Face ``Qwen3NextAttention`` builds ``self.q_norm = Qwen3NextRMSNorm(self.head_dim)``
and applies it to ``query_states.view(hidden_shape)`` with the comment "only on the head dim!",
so each head is its own RMS statistic and the weight is one ``(head_dim,)`` vector shared by all
heads (fetched source,
``plans/plan-2026-12-11T133644-321957aa/scratch_step3/consumer_sources.txt``).
Before completion fix 3.1 this layer normalized the whole ``attention_dim`` (q) and ``kv_dim`` (k)
before the head reshape, so one head's scale leaked into every other head's statistic and the
weights were ``(attention_dim,)`` / ``(kv_dim,)``.

The norm layers are observed from inside a real forward pass (a spy on each norm's ``call``), so
the assertions describe how the layer applies them, and the expected values come from an
independent NumPy implementation of the Hugging Face formula, not from the norm layers.
"""

import os
import tempfile

import keras
import numpy as np
import pytest

from dl_techniques.layers.attention.gated_attention import GatedAttention

DIM, HEADS, SEQ, BATCH = 48, 4, 6, 2


def _layer(**kw):
    params = dict(dim=DIM, num_heads=HEADS, max_seq_len=32)
    params.update(kw)
    return GatedAttention(**params)


def _x(seed=0):
    return np.random.default_rng(seed).normal(size=(BATCH, SEQ, DIM)).astype("float32")


def _randomize_norm_scales(layer, seed=3):
    """Give every q/k norm weight a distinct non-trivial value (any shape)."""
    rng = np.random.default_rng(seed)
    for norm in (layer.q_norm, layer.k_norm):
        for w in norm.weights:
            w.assign(0.3 * rng.standard_normal(tuple(w.shape)).astype(w.dtype))


def _spy(norm):
    """Record (input, output) of every call of ``norm``; returns the list and an undo."""
    seen = []
    original = norm.call

    def spy(x, *args, **kwargs):
        out = original(x, *args, **kwargs)
        seen.append((x, out))
        return out

    norm.call = spy
    return seen, lambda: setattr(norm, "call", original)


def _hf_reference(x, weight, eps):
    """Qwen3NextRMSNorm over the last axis in float64: x / sqrt(mean(x^2) + eps) * (1 + w)."""
    x = np.asarray(x, dtype="float64")
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms * (1.0 + np.asarray(weight, "float64"))


class TestWeightShape:
    @pytest.mark.parametrize("kwargs", [
        {},
        {"num_kv_heads": 2},
        {"num_kv_heads": 1},
        {"head_dim": 20, "num_kv_heads": 2},
    ])
    def test_q_and_k_norm_weights_are_one_head_dim_vector_shared_by_all_heads(self, kwargs):
        layer = _layer(**kwargs)
        layer.build((None, SEQ, DIM))
        for norm in (layer.q_norm, layer.k_norm):
            assert norm.weights, "the norm holds no weight; the assertion would be vacuous"
            for w in norm.weights:
                assert tuple(w.shape) == (layer.head_dim,), (norm.name, w.shape)

    def test_v_norm_is_unchanged_and_still_spans_kv_dim(self):
        layer = _layer(num_kv_heads=2)
        layer.build((None, SEQ, DIM))
        for w in layer.v_norm.weights:
            assert tuple(w.shape) == (layer.kv_dim,)


class TestFormula:
    @pytest.mark.parametrize("kwargs", [
        {},
        {"num_kv_heads": 2},
        {"head_dim": 20, "num_kv_heads": 2},
    ])
    def test_q_and_k_match_an_independent_per_head_numpy_rmsnorm_with_one_plus_weight(self, kwargs):
        layer = _layer(**kwargs)
        layer(_x())
        _randomize_norm_scales(layer)
        q_seen, undo_q = _spy(layer.q_norm)
        k_seen, undo_k = _spy(layer.k_norm)
        try:
            layer(_x(1))
        finally:
            undo_q()
            undo_k()

        for norm, seen, heads in ((layer.q_norm, q_seen, layer.num_heads),
                                  (layer.k_norm, k_seen, layer.num_kv_heads)):
            assert len(seen) == 1
            x_in, x_out = (keras.ops.convert_to_numpy(t) for t in seen[0])
            # The norm sees (batch, seq, heads, head_dim), not the flat projection width.
            assert x_in.shape == (BATCH, SEQ, heads, layer.head_dim), x_in.shape
            expected = _hf_reference(x_in, keras.ops.convert_to_numpy(norm.scale), norm.epsilon)
            np.testing.assert_allclose(x_out, expected, atol=2e-6, rtol=0.0)
            assert np.max(np.abs(expected - x_in)) > 1e-2, "vacuous: the norm changed nothing"

    def test_a_head_does_not_see_the_other_heads_scale(self):
        """Per-head means head h's output ignores head h' entirely; the whole-width form leaked."""
        layer = _layer()
        layer(_x())
        seen, undo = _spy(layer.q_norm)
        try:
            layer(_x(2))
        finally:
            undo()
        x_in = keras.ops.convert_to_numpy(seen[0][0])
        bumped = x_in.copy()
        bumped[:, :, 1, :] *= 50.0                     # blow up head 1 only
        out = keras.ops.convert_to_numpy(layer.q_norm(keras.ops.convert_to_tensor(bumped)))
        base = keras.ops.convert_to_numpy(layer.q_norm(keras.ops.convert_to_tensor(x_in)))
        for h in (0, 2, 3):
            np.testing.assert_allclose(out[:, :, h, :], base[:, :, h, :], atol=0.0, rtol=0.0)
        # RMS norm is scale invariant per head, so head 1 is unchanged too; the point is the others.
        np.testing.assert_allclose(out[:, :, 1, :], base[:, :, 1, :], atol=1e-5, rtol=0.0)

    @pytest.mark.parametrize("qk_norm_type", ["rms_norm", "layer_norm", "mean_centered_rms_norm"])
    def test_every_axis_minus_one_qk_norm_type_is_applied_per_head(self, qk_norm_type):
        """One rule for every ``qk_norm_type``: the norm is built for ``head_dim`` and applied to
        the ``(batch, seq, heads, head_dim)`` tensor, so a type reducing over its last axis is
        per head."""
        layer = _layer(qk_norm_type=qk_norm_type, num_kv_heads=2)
        layer(_x())
        assert layer.qk_norm_type == qk_norm_type
        for norm in (layer.q_norm, layer.k_norm):
            for w in norm.weights:
                assert tuple(w.shape) == (layer.head_dim,), (qk_norm_type, norm.name, w.shape)
        seen, undo = _spy(layer.q_norm)
        try:
            layer(_x(1))
        finally:
            undo()
        assert tuple(seen[0][0].shape) == (BATCH, SEQ, HEADS, layer.head_dim)


class TestSerialization:
    def test_config_round_trip_rebuilds_the_per_head_weights(self):
        layer = _layer(num_kv_heads=2)
        layer(_x())
        rebuilt = GatedAttention.from_config(layer.get_config())
        rebuilt(_x())
        assert [tuple(w.shape) for w in rebuilt.q_norm.weights] == [(layer.head_dim,)]
        assert [tuple(w.shape) for w in rebuilt.k_norm.weights] == [(layer.head_dim,)]

    def test_keras_archive_round_trip_reproduces_the_output(self):
        inp = keras.Input(shape=(SEQ, DIM))
        layer = _layer(num_kv_heads=2, name="ga")
        model = keras.Model(inp, layer(inp))
        _randomize_norm_scales(layer)
        x = _x(4)
        before = keras.ops.convert_to_numpy(model(x))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.keras")
            model.save(path)
            loaded = keras.models.load_model(path)
        after = keras.ops.convert_to_numpy(loaded(x))
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=0.0)
        assert np.max(np.abs(before)) > 1e-3
        norm_shapes = {tuple(w.shape) for w in loaded.get_layer("ga").q_norm.weights}
        assert norm_shapes == {(layer.head_dim,)}


class TestMixedPrecision:
    def test_the_per_head_norm_runs_in_float16_and_matches_the_float64_reference(
        self, dtype_policy
    ):
        if dtype_policy == "float64":
            pytest.skip(
                "float64 stays out of this layer: RoPE rejects a float64 policy (pre-existing)")
        layer = _layer(num_kv_heads=2)
        layer(_x())
        _randomize_norm_scales(layer)
        q_seen, undo_q = _spy(layer.q_norm)
        try:
            out = layer(_x(5))
        finally:
            undo_q()
        expected_dtype = keras.mixed_precision.global_policy().compute_dtype
        assert keras.backend.standardize_dtype(out.dtype) == expected_dtype
        assert np.isfinite(keras.ops.convert_to_numpy(out).astype("float64")).all()
        x_in, x_out = (keras.ops.convert_to_numpy(t).astype("float64") for t in q_seen[0])
        assert x_in.shape[-2:] == (HEADS, layer.head_dim)
        expected = _hf_reference(
            x_in, keras.ops.convert_to_numpy(layer.q_norm.scale), layer.q_norm.epsilon)
        atol = 5e-3 if expected_dtype == "float16" else 2e-6
        np.testing.assert_allclose(x_out, expected, atol=atol, rtol=0.0)


# ---------------------------------------------------------------------------
# Completion fix 9.3 (plan-2026-12-11T133644-321957aa/D-030): only norms that normalize each
# (batch, seq, head) vector on its own are legal q/k norms. The probe below is the
# measurement the allow-list rests on.
# ---------------------------------------------------------------------------

REFUSED_QK_NORM_TYPES = [
    "batch_norm",             # batch statistics: one row's output depends on the others
    "bias_free_batch_norm",   # same
    "global_response_norm",   # pools over every spatial axis, here sequence and heads
    "decoupled_max_logit",    # returns three tensors
    "dml_plus_focal",         # drops the last axis
    "dml_plus_center",        # returns two tensors
]


def _is_per_vector(key):
    """Measured: output at ``(b, s, h)`` depends on the input at ``(b, s, h)`` alone, in both
    modes, and the norm returns one tensor of the input's shape."""
    from dl_techniques.layers.norms.factory import create_normalization_layer

    x = np.random.RandomState(0).randn(2, 3, 4, 8).astype("float32") + 0.5
    moved = x.copy()
    moved[0, 0, 0, :] += 1.0
    for training in (False, True):
        norm = create_normalization_layer(key, name="probe")
        norm.build(x.shape)
        first = norm(x, training=training)
        if isinstance(first, (list, tuple)) or tuple(first.shape) != x.shape:
            return False
        second = norm(moved, training=training)
        leak = np.abs(np.asarray(first) - np.asarray(second))
        leak[0, 0, 0, :] = 0.0
        if leak.max() != 0.0:
            return False
    return True


class TestQkNormTypeMustNormalizeEachHeadVectorAlone:
    def test_the_allow_list_is_exactly_the_per_vector_registry_keys(self):
        """A registry key added later is classified by measurement, not by hand."""
        from dl_techniques.layers.attention.gated_attention import GATED_QK_NORM_TYPES
        from dl_techniques.layers.norms.factory import _REGISTRY

        measured = {key for key in _REGISTRY if _is_per_vector(key)}
        assert set(GATED_QK_NORM_TYPES) == measured
        assert set(REFUSED_QK_NORM_TYPES) == set(_REGISTRY) - measured

    @pytest.mark.parametrize("qk_norm_type", REFUSED_QK_NORM_TYPES)
    def test_a_norm_that_pools_other_axes_is_refused_at_construction(self, qk_norm_type):
        message = r"qk_norm_type must be one of .*got '%s'" % qk_norm_type
        with pytest.raises(ValueError, match=message):
            _layer(qk_norm_type=qk_norm_type)

    def test_the_default_and_every_allowed_type_still_run(self):
        from dl_techniques.layers.attention.gated_attention import GATED_QK_NORM_TYPES

        assert _layer().qk_norm_type == "qwen3_next_rms_norm"
        for qk_norm_type in GATED_QK_NORM_TYPES:
            out = _layer(qk_norm_type=qk_norm_type, num_kv_heads=2)(_x())
            assert tuple(out.shape) == (BATCH, SEQ, DIM), qk_norm_type
            assert np.isfinite(keras.ops.convert_to_numpy(out)).all(), qk_norm_type

    def test_a_non_string_type_is_a_type_error(self):
        with pytest.raises(TypeError, match="qk_norm_type must be a str"):
            _layer(qk_norm_type=["rms_norm"])

    @pytest.mark.parametrize("axis", [1, 2, (1, 3), (2,), 0])
    def test_an_axis_other_than_the_last_is_refused(self, axis):
        with pytest.raises(ValueError, match="qk_norm_kwargs axis"):
            _layer(qk_norm_type="rms_norm", qk_norm_kwargs={"axis": axis})

    @pytest.mark.parametrize("axis", [-1, 3, (-1,), (3,)])
    def test_the_last_axis_spelled_either_way_is_accepted(self, axis):
        out = _layer(qk_norm_type="rms_norm", qk_norm_kwargs={"axis": axis})(_x())
        assert tuple(out.shape) == (BATCH, SEQ, DIM)


# ---------------------------------------------------------------------------
# Completion fix 9.5 (plan-2026-12-11T133644-321957aa/D-032): `axis` is not the only
# constructor argument that moves the normalized axis. `local_response_norm` takes
# `data_format`; 'channels_first' makes it treat axis 1 of (batch, seq, heads, head_dim),
# the SEQUENCE axis, as channels, so every q/k is normalized over neighbouring and future tokens.
# ---------------------------------------------------------------------------

# Every constructor parameter of the 14 allowed norm classes, split by what it does to the axis.
AXIS_SELECTING_PARAMS = {"axis", "data_format"}
AXIS_NEUTRAL_PARAMS = {
    "alpha", "alpha_init_value", "band_initializer", "band_regularizer", "beta",
    "beta_constraint", "beta_initializer", "beta_regularizer", "bias_constraint",
    "bias_initializer", "bias_regularizer", "center", "delta_initializer", "depth_radius",
    "epsilon", "gamma_constraint", "gamma_initializer", "gamma_regularizer", "k",
    "max_band_width", "rms_scaling", "scale", "scale_initializer", "temperature",
    "use_scale", "weight_constraint", "weight_initializer", "weight_regularizer",
}


def _allowed_constructor_params():
    import inspect

    from dl_techniques.layers.attention.gated_attention import GATED_QK_NORM_TYPES
    from dl_techniques.layers.norms.factory import _REGISTRY

    found = {}
    for key in sorted(GATED_QK_NORM_TYPES):
        parameters = inspect.signature(_REGISTRY[key].cls.__init__).parameters
        found[key] = {n for n in parameters if n not in ("self", "name", "kwargs")}
    return found


class TestNoQkNormKwargMovesTheNormalizedAxis:
    def test_every_constructor_parameter_of_an_allowed_norm_is_classified(self):
        """A new parameter (or a new allowed key) must be classified as axis-selecting or
        axis-neutral here, so a second `data_format` cannot slip past the guard unseen."""
        for key, names in _allowed_constructor_params().items():
            unclassified = names - AXIS_SELECTING_PARAMS - AXIS_NEUTRAL_PARAMS
            assert not unclassified, (key, sorted(unclassified))

    def test_only_local_response_norm_takes_data_format(self):
        owners = {k for k, n in _allowed_constructor_params().items() if "data_format" in n}
        assert owners == {"local_response_norm"}

    def test_channels_first_makes_the_norm_itself_mix_sequence_positions(self):
        """The measurement the refusal rests on: at channels_first the sequence axis is the
        channel axis, so moving one (b, s, h) vector moves the norm output at other tokens."""
        from dl_techniques.layers.norms.factory import create_normalization_layer

        x = np.random.RandomState(0).randn(2, 3, 4, 8).astype("float32") + 0.5
        moved = x.copy()
        moved[0, 0, 0, :] += 1.0
        reach = {}
        for data_format in ("channels_last", "channels_first"):
            norm = create_normalization_layer(
                "local_response_norm", name="probe", data_format=data_format)
            norm.build(x.shape)
            leak = np.abs(np.asarray(norm(x)) - np.asarray(norm(moved)))
            leak[0, 0, 0, :] = 0.0
            reach[data_format] = float(leak.max())
        assert reach["channels_last"] == 0.0
        assert reach["channels_first"] > 1e-5

    @pytest.mark.parametrize("data_format", ["channels_first", "NCHW", ""])
    def test_a_data_format_other_than_channels_last_is_refused(self, data_format):
        with pytest.raises(ValueError, match="data_format"):
            _layer(qk_norm_type="local_response_norm",
                   qk_norm_kwargs={"data_format": data_format})

    def test_channels_last_spelled_or_defaulted_is_accepted_and_per_vector(self):
        for kwargs in (None, {}, {"data_format": "channels_last"}, {"data_format": None}):
            layer = _layer(qk_norm_type="local_response_norm", qk_norm_kwargs=kwargs)
            out = layer(_x())
            assert tuple(out.shape) == (BATCH, SEQ, DIM), kwargs
            assert layer.q_norm.data_format == "channels_last", kwargs

    def test_a_channels_first_keras_default_is_refused_too(self):
        """Leaving `data_format` out means the Keras image data format; under channels_first
        that is the same leak, so the guard reads the effective value."""
        previous = keras.config.image_data_format()
        keras.config.set_image_data_format("channels_first")
        try:
            with pytest.raises(ValueError, match="data_format"):
                _layer(qk_norm_type="local_response_norm")
            _layer(qk_norm_type="rms_norm")
        finally:
            keras.config.set_image_data_format(previous)

    def test_the_refusal_also_holds_through_the_factory_and_from_config(self):
        from dl_techniques.layers.attention.factory import create_attention_layer

        bad = {"qk_norm_type": "local_response_norm",
               "qk_norm_kwargs": {"data_format": "channels_first"}}
        with pytest.raises(ValueError, match="data_format"):
            create_attention_layer("gated", dim=DIM, num_heads=HEADS, **bad)
        config = _layer().get_config()
        config.update(bad)
        # Keras re-raises a constructor error from from_config as a TypeError naming it.
        with pytest.raises(TypeError, match="data_format must be 'channels_last'"):
            GatedAttention.from_config(config)
