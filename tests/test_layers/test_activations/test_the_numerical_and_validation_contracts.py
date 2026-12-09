"""Guards for the numerical and validation defects found in the activations audit.

Each test pins one defect that was reproduced on the pre-fix code:

- gradient ``NaN`` from an overflowing ``exp`` (``BasisFunction``, ``GoLU``),
- ``float16`` ``NaN`` in ``HarMax`` / ``SquashLayer`` under ``mixed_float16``,
- ``NaN`` gradients of ``scalable_softmax`` with ``-inf`` logits plus a mask,
- ``MonotonicityLayer`` ordering the wrong axis after a rank change,
- ``bool`` / ``nan`` / ``inf`` slipping through constructor checks,
- ``ProbabilityOutput`` and the factory swallowing misuse silently.
"""

import numpy as np
import keras
import pytest
import tensorflow as tf

from dl_techniques.layers import activations
from dl_techniques.layers.activations import (
    AdaptiveTemperatureSoftmax, BasisFunction, DifferentiableStep, GoLU,
    HarMax, MonotonicityLayer, ProbabilityOutput, ReLUK, SaturatedMish,
    SoftValueRange, SquashLayer, ThreshMax, create_activation_layer,
    get_activation_info, resolve_activation_layer, saturated_mish,
    scalable_softmax, soft_value_range, thresh_max, validate_activation_config,
)
from dl_techniques.layers.activations.common import require_finite, widened_dtype

NAN = float("nan")
INF = float("inf")


def _grad(layer, x: np.ndarray) -> np.ndarray:
    x = tf.constant(x)
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = tf.reduce_sum(layer(x))
    return tape.gradient(loss, x).numpy()


# ---------------------------------------------------------------------
# exp overflow in the backward pass
# ---------------------------------------------------------------------


class TestGradientsStayFiniteAtVeryNegativeInputs:
    @pytest.mark.parametrize("layer_cls", [BasisFunction, GoLU])
    @pytest.mark.parametrize("dtype", ["float32", "float16"])
    def test_gradient_is_finite_far_below_the_overflow_point(self, layer_cls, dtype):
        x = np.array([-1000.0, -100.0, -20.0, -12.0, -5.0, 0.0, 5.0], dtype="float32")
        grad = _grad(layer_cls(dtype=dtype), x)
        assert np.all(np.isfinite(grad)), grad
        assert grad[0] == 0.0 and grad[1] == 0.0

    def test_basis_function_equals_swish(self):
        x = np.linspace(-9, 9, 41).astype("float32")
        np.testing.assert_allclose(
            BasisFunction()(x).numpy(), x / (1.0 + np.exp(-x)), rtol=1e-6, atol=1e-7
        )

    def test_golu_forward_matches_the_written_formula(self):
        x = np.linspace(-9, 9, 41).astype("float64")
        want = x * 1.3 * np.exp(-0.7 * np.exp(-1.5 * x))
        got = GoLU(alpha=1.3, beta=0.7, gamma=1.5, dtype="float64")(x).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize("kwargs", [
        {"alpha": -1.0}, {"beta": 0.0}, {"gamma": -2.0},
        {"alpha": NAN}, {"beta": INF}, {"gamma": True},
    ])
    def test_golu_rejects_what_the_factory_rejects(self, kwargs):
        with pytest.raises(ValueError):
            GoLU(**kwargs)


# ---------------------------------------------------------------------
# float16 under mixed precision
# ---------------------------------------------------------------------


class TestMixedFloat16StaysFinite:
    def test_harmax_zero_distance_is_not_nan(self):
        out = HarMax(dtype="mixed_float16")(tf.constant([[0.0, 1.0, 2.0]], "float16"))
        assert out.dtype == tf.float16
        assert np.all(np.isfinite(out.numpy()))
        np.testing.assert_allclose(out.numpy().sum(-1), 1.0, atol=1e-3)

    def test_squash_large_norm_is_not_nan(self):
        out = SquashLayer(dtype="mixed_float16")(tf.constant([[300.0, 0.0]], "float16"))
        assert out.dtype == tf.float16
        assert np.all(np.isfinite(out.numpy()))
        assert abs(float(out.numpy()[0, 0]) - 1.0) < 1e-2

    def test_adaptive_softmax_confident_row_is_finite(self):
        x = tf.constant([[9000.0, 0.0, -9000.0, 3.0]], "float16")
        out = AdaptiveTemperatureSoftmax(dtype="mixed_float16")(x)
        assert out.dtype == tf.float16
        assert np.all(np.isfinite(out.numpy()))

    def test_widened_dtype_only_widens(self):
        assert widened_dtype("float16") == "float32"
        assert widened_dtype("bfloat16") == "float32"
        assert widened_dtype("float32") == "float32"
        assert widened_dtype("float64") == "float64"
        assert widened_dtype(tf.float16) == "float32"
        assert widened_dtype(tf.float64) == "float64"


# ---------------------------------------------------------------------
# scalable_softmax with -inf logits and a mask
# ---------------------------------------------------------------------


class TestScalableSoftmaxMaskedGradients:
    @pytest.mark.parametrize("valid", [1, 2])
    def test_scale_and_bias_gradients_are_finite(self, valid):
        x = tf.constant([[1.0, 2.0, -np.inf, -np.inf]])
        mask = tf.constant([[1] * valid + [0] * (4 - valid)])
        scale, bias = tf.Variable(0.5), tf.Variable(0.5)
        with tf.GradientTape() as tape:
            y = scalable_softmax(x, scale, logit_mask=mask, bias=bias)
            loss = tf.reduce_sum(y * tf.constant([[1.0, 2.0, 3.0, 4.0]]))
        grads = tape.gradient(loss, [scale, bias])
        assert np.all(np.isfinite(y.numpy()))
        for g in grads:
            assert np.isfinite(g.numpy())


# ---------------------------------------------------------------------
# MonotonicityLayer rank handling
# ---------------------------------------------------------------------


class TestMonotonicityFollowsTheRankOfEachCall:
    @pytest.mark.parametrize("method", ["cumulative_softplus", "exponential", "squared"])
    def test_a_built_layer_called_at_another_rank_orders_the_right_axis(self, method):
        layer = MonotonicityLayer(method=method, axis=-1)
        layer(tf.random.normal((2, 3, 5), seed=1))
        out = layer(tf.random.normal((2, 3, 4, 5), seed=2)).numpy()
        assert out.shape == (2, 3, 4, 5)
        assert np.all(np.diff(out, axis=-1) >= 0.0)

    def test_sigmoid_method_on_a_dynamic_axis(self):
        layer = MonotonicityLayer(method="sigmoid", axis=1, value_range=(0.0, 1.0))
        inp = keras.Input((None, 4))
        model = keras.Model(inp, layer(inp))
        out = model(tf.random.normal((2, 6, 4))).numpy()
        assert np.all(np.diff(out, axis=1) >= 0.0)

    def test_out_of_range_axis_raises_in_call_and_compute_output_shape(self):
        layer = MonotonicityLayer(axis=3)
        with pytest.raises(ValueError, match="out of bounds"):
            layer(tf.zeros((2, 3, 4)))
        with pytest.raises(ValueError, match="out of bounds"):
            MonotonicityLayer(axis=3).compute_output_shape((2, 3, 4))

    def test_short_axis_raises_in_compute_output_shape(self):
        with pytest.raises(ValueError, match="at least 2"):
            MonotonicityLayer(axis=-1).compute_output_shape((4, 1))

    def test_no_cached_axis_attribute_is_left_behind(self):
        layer = MonotonicityLayer()
        layer(tf.zeros((2, 5)))
        assert not hasattr(layer, "axis_normalized")


# ---------------------------------------------------------------------
# bool / nan / inf rejection
# ---------------------------------------------------------------------


class TestConstructorsRejectBoolNanInf:
    @pytest.mark.parametrize("build", [
        lambda: ReLUK(k=True),
        lambda: DifferentiableStep(axis=True),
    ])
    def test_bool_is_a_type_error(self, build):
        with pytest.raises(TypeError):
            build()

    @pytest.mark.parametrize("build", [
        lambda: SquashLayer(axis=True),
        lambda: MonotonicityLayer(axis=False),
        lambda: ThreshMax(axis=True),
        lambda: HarMax(n=NAN),
        lambda: HarMax(n=INF),
        lambda: HarMax(epsilon=NAN),
        lambda: HarMax(epsilon=INF),
        lambda: SquashLayer(epsilon=NAN),
        lambda: SaturatedMish(alpha=NAN),
        lambda: SaturatedMish(beta=INF),
        lambda: ThreshMax(slope=NAN),
        lambda: ThreshMax(slope=INF),
        lambda: ThreshMax(epsilon=INF),
        lambda: MonotonicityLayer(epsilon=NAN),
        lambda: MonotonicityLayer(min_spacing=INF),
        lambda: MonotonicityLayer(max_spacing=NAN),
        lambda: MonotonicityLayer(method="sigmoid", value_range=(0.0, INF)),
        lambda: MonotonicityLayer(input_clip_range=(-NAN, 1.0)),
        lambda: SoftValueRange(min_value=0.0, sharpness=NAN),
        lambda: SoftValueRange(min_value=0.0, sharpness=INF),
        lambda: SoftValueRange(min_value=NAN),
        lambda: SoftValueRange(min_value=0.0, max_value=INF),
        lambda: AdaptiveTemperatureSoftmax(max_beta=NAN),
        lambda: AdaptiveTemperatureSoftmax(max_beta=INF),
        lambda: AdaptiveTemperatureSoftmax(max_beta=0.5),
        lambda: AdaptiveTemperatureSoftmax(entropy_threshold=NAN),
        lambda: AdaptiveTemperatureSoftmax(epsilon=0.0),
        lambda: AdaptiveTemperatureSoftmax(epsilon=-1e-7),
        lambda: AdaptiveTemperatureSoftmax(epsilon=0.5),
        lambda: AdaptiveTemperatureSoftmax(epsilon=NAN),
        lambda: AdaptiveTemperatureSoftmax(polynomial_coeffs=[]),
        lambda: AdaptiveTemperatureSoftmax(polynomial_coeffs=[1.0, NAN]),
    ])
    def test_value_error(self, build):
        with pytest.raises(ValueError):
            build()

    def test_one_element_coefficient_list_is_a_constant_temperature(self):
        layer = AdaptiveTemperatureSoftmax(polynomial_coeffs=[0.5])
        assert layer.polynomial_coeffs == [0.5]

    def test_functional_forms_share_the_validation(self):
        x = tf.constant([[0.1, 0.2, 0.7]])
        with pytest.raises(ValueError):
            soft_value_range(x, min_value=0.0, sharpness=NAN)
        with pytest.raises(ValueError):
            thresh_max(x, slope=INF)
        with pytest.raises(ValueError):
            thresh_max(x, axis=True)

    def test_require_finite_contract(self):
        assert require_finite("x", 3) == 3.0
        assert require_finite("x", np.float32(2.5)) == 2.5
        for bad in (True, False, NAN, INF, -INF, "1.0", None, np.bool_(True)):
            with pytest.raises(ValueError):
                require_finite("x", bad)
        with pytest.raises(ValueError):
            require_finite("x", 0.0, positive=True)
        with pytest.raises(ValueError):
            require_finite("x", -1.0, non_negative=True)
        assert require_finite("x", 0.0, non_negative=True) == 0.0


# ---------------------------------------------------------------------
# ThreshMax
# ---------------------------------------------------------------------


class TestThreshMaxAxisAndSlope:
    def test_out_of_range_axis_is_a_value_error_not_an_index_error(self):
        with pytest.raises(ValueError, match="out of range"):
            ThreshMax(axis=99)(tf.ones((2, 4)))
        with pytest.raises(ValueError, match="out of range"):
            ThreshMax(axis=99).compute_output_shape((2, 4))
        with pytest.raises(ValueError, match="out of range"):
            thresh_max(tf.ones((2, 4)), axis=-3)

    def test_trainable_slope_outside_the_default_constraint_is_rejected(self):
        with pytest.raises(ValueError, match=r"\[1.0, 50.0\]"):
            ThreshMax(slope=100.0, trainable_slope=True)

    def test_fixed_slope_may_sit_outside_the_constraint(self):
        layer = ThreshMax(slope=100.0, trainable_slope=False)
        layer(tf.ones((2, 4)))
        assert float(layer.slope_weight.numpy()) == 100.0

    def test_fixed_slope_adds_no_regularization_loss(self):
        layer = ThreshMax(trainable_slope=False)
        layer(tf.ones((2, 4)))
        assert layer.losses == []


# ---------------------------------------------------------------------
# compute_output_shape mirrors call / build
# ---------------------------------------------------------------------


class TestComputeOutputShapeMirrorsTheChecks:
    def test_adaptive_rank_one(self):
        with pytest.raises(ValueError, match="at least 2D"):
            AdaptiveTemperatureSoftmax().compute_output_shape((5,))

    def test_squash_axis_range(self):
        with pytest.raises(ValueError, match="out of range"):
            SquashLayer(axis=4).compute_output_shape((2, 3))
        with pytest.raises(ValueError, match="out of range"):
            SquashLayer(axis=4)(tf.zeros((2, 3)))

    def test_differentiable_step_axis_range_and_unknown_dim(self):
        with pytest.raises(ValueError, match="out of bounds"):
            DifferentiableStep(axis=5).compute_output_shape((2, 3))
        with pytest.raises(ValueError, match="must be defined"):
            DifferentiableStep(axis=-1).compute_output_shape((2, None))
        assert DifferentiableStep(axis=None).compute_output_shape((2, None)) == (2, None)


# ---------------------------------------------------------------------
# standalone functions
# ---------------------------------------------------------------------


class TestStandaloneFunctions:
    def test_saturated_mish_function_defaults_to_the_layer_plateau(self):
        x = np.linspace(-6.0, 12.0, 61).astype("float64")
        fn = saturated_mish(tf.constant(x), alpha=3.0, beta=0.5).numpy()
        layer = SaturatedMish(dtype="float64")(tf.constant(x)).numpy()
        np.testing.assert_allclose(fn, layer, rtol=1e-12, atol=1e-14)
        assert abs(float(fn[-1]) - 2.986535) < 1e-4

    def test_huge_alpha_does_not_overflow_the_constant(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            layer = SaturatedMish(alpha=800.0)
        assert layer.mish_at_alpha == pytest.approx(800.0)

    @pytest.mark.parametrize("module, name", [
        ("mish", "mish"), ("mish", "saturated_mish"), ("thresh_max", "thresh_max"),
    ])
    def test_function_is_exported_and_registered(self, module, name):
        assert name in activations.__all__
        fn = getattr(activations, name)
        key = f"dl_techniques.layers.activations.{module}>{name}"
        assert keras.saving.get_registered_object(key) is fn


# ---------------------------------------------------------------------
# ProbabilityOutput
# ---------------------------------------------------------------------


class TestProbabilityOutputMisuse:
    @pytest.mark.parametrize("ptype", ["sparsemax", "threshmax", "adaptive", "sigsoftmax"])
    def test_logit_mask_on_a_strategy_that_cannot_use_it_raises(self, ptype):
        layer = ProbabilityOutput(probability_type=ptype)
        x = tf.constant([[1.0, 2.0, 3.0, 4.0]])
        mask = tf.constant([[1, 1, 0, 0]])
        with pytest.raises(ValueError, match="cannot apply a logit_mask"):
            layer(x, logit_mask=mask)
        assert layer(x).shape == (1, 4)

    @pytest.mark.parametrize("ptype", ["softmax", "ssmax", "harmax"])
    def test_logit_mask_still_reaches_softmax_ssmax_and_harmax(self, ptype):
        layer = ProbabilityOutput(probability_type=ptype)
        out = layer(
            tf.constant([[1.0, 2.0, 3.0, 4.0]]), logit_mask=tf.constant([[1, 1, 0, 0]])
        )
        np.testing.assert_allclose(out.numpy()[0, 2:], 0.0, atol=1e-6)

    @pytest.mark.parametrize("bad", [None, 3, ["softmax"]])
    def test_non_string_type_is_a_value_error(self, bad):
        with pytest.raises(ValueError, match="must be a string"):
            ProbabilityOutput(probability_type=bad)

    def test_softmax_rejects_unknown_type_config_keys(self):
        with pytest.raises(ValueError, match="accepts only"):
            ProbabilityOutput("softmax", type_config={"axis": -1, "temperature": 2.0})
        ProbabilityOutput("softmax", type_config={"axis": 1})


# ---------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------


class TestFactoryHardening:
    def test_get_activation_info_is_a_deep_copy(self):
        info = get_activation_info()
        info["relu_k"]["optional_params"]["k"] = 99
        info["golu"]["required_params"].append("zzz")
        fresh = get_activation_info()
        assert fresh["relu_k"]["optional_params"]["k"] != 99
        assert "zzz" not in fresh["golu"]["required_params"]
        assert create_activation_layer("relu_k").k != 99

    def test_resolve_activation_layer_warns_when_it_drops_kwargs(self, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            layer = resolve_activation_layer("sigmoid", axis=3)
        assert isinstance(layer, keras.layers.Activation)
        assert any("Ignoring" in r.getMessage() for r in caplog.records)

    # Every case below is refused by the CONSTRUCTOR now (step 3 of
    # plan-2026-12-09T143156-1f87a838): `validate_activation_config` builds the class
    # and states no rule of its own. One case left with that change: `relu` with
    # `max_value=True`, which only a factory rule refused; the stock
    # `keras.layers.ReLU` takes it as 1.0 and this package does not police a stock class.
    @pytest.mark.parametrize("activation_type, kwargs", [
        ("relu_k", {"k": True}),
        ("differentiable_step", {"axis": True}),
        ("golu", {"alpha": NAN}),
        ("golu", {"alpha": "1.0"}),
        ("golu", {"gamma": INF}),
        ("harmax", {"n": NAN}),
        ("harmax", {"axis": True}),
        ("soft_value_range", {"min_value": None}),
        ("soft_value_range", {"min_value": 0.0, "sharpness": NAN}),
        ("saturated_mish", {"alpha": NAN}),
        ("thresh_max", {"epsilon": 0.0}),
        ("thresh_max", {"slope": NAN}),
        ("thresh_max", {"axis": True}),
        ("thresh_max", {"slope": 100.0, "trainable_slope": True}),
        ("sparsemax", {"axis": True}),
        ("sigsoftmax", {"axis": 1.5}),
        ("squash", {"axis": True}),
        ("squash", {"epsilon": -1.0}),
        ("scalable_softmax", {"min_length": 0.0}),
        ("scalable_softmax", {"use_bias": "yes"}),
        ("scalable_softmax", {"head_axis": True}),
        ("scalable_softmax", {"axis": True}),
        ("monotonicity", {"min_spacing": -1.0}),
        ("monotonicity", {"min_spacing": 2.0, "max_spacing": 1.0}),
        ("monotonicity", {"method": "sigmoid", "value_range": (1.0, 0.0)}),
        ("monotonicity", {"method": "sigmoid", "value_range": (0.0, NAN)}),
        ("adaptive_temperature_softmax", {"epsilon": 0.0}),
        ("adaptive_temperature_softmax", {"polynomial_coeffs": []}),
        ("adaptive_temperature_softmax", {"max_beta": 0.5}),
        ("hierarchical_routing", {"output_dim": True}),
    ])
    def test_validate_rejects(self, activation_type, kwargs):
        with pytest.raises((ValueError, TypeError)):
            validate_activation_config(activation_type, **kwargs)

    def test_validate_never_leaks_a_raw_type_error_for_numbers(self):
        for activation_type, kwargs in [
            ("golu", {"alpha": "1.0"}),
            ("soft_value_range", {"min_value": None}),
        ]:
            with pytest.raises(ValueError):
                validate_activation_config(activation_type, **kwargs)

    def test_validate_accepts_the_defaults(self):
        for activation_type in get_activation_info():
            info = get_activation_info()[activation_type]
            kwargs = {p: 0.0 for p in info["required_params"]}
            if activation_type in ("hierarchical_routing",):
                kwargs["output_dim"] = 4
            if activation_type in ("monotonicity", "routing_probabilities"):
                continue
            validate_activation_config(activation_type, **kwargs)


# ---------------------------------------------------------------------
# 2026-12-03 audit: defects that reproduced on the pre-fix code
# ---------------------------------------------------------------------


class TestSecondAuditValidation:
    def test_probability_output_rejects_reserved_type_config_keys(self):
        with pytest.raises(ValueError, match="name"):
            ProbabilityOutput("sparsemax", type_config={"name": "mine"})
        with pytest.raises(ValueError, match="mode"):
            ProbabilityOutput(
                "hierarchical", type_config={"output_dim": 5, "mode": "trainable"}
            )

    def test_monotonicity_rejects_a_reversed_clip_range(self):
        with pytest.raises(ValueError, match="min < max"):
            MonotonicityLayer(method="exponential", input_clip_range=(20.0, -20.0))
        with pytest.raises(ValueError, match="min < max"):
            validate_activation_config(
                "monotonicity", input_clip_range=(20.0, -20.0)
            )

    def test_monotonicity_rejects_a_non_bool_clip_inputs(self):
        with pytest.raises(ValueError, match="clip_inputs"):
            MonotonicityLayer(method="squared", clip_inputs="false")
        with pytest.raises(ValueError, match="clip_inputs"):
            validate_activation_config("monotonicity", clip_inputs="false")

    @pytest.mark.parametrize("slope", [True, None, "x"])
    def test_thresh_max_function_rejects_a_non_number_slope(self, slope):
        with pytest.raises(ValueError):
            thresh_max(np.ones((1, 3), "float32"), slope=slope)

    def test_thresh_max_function_still_takes_an_eager_scalar_tensor(self):
        out = thresh_max(np.ones((1, 3), "float32"), slope=tf.constant(5.0))
        assert out.shape == (1, 3)

    def test_soft_value_range_rejects_a_non_bool_relative_sharpness(self):
        with pytest.raises(ValueError, match="relative_sharpness"):
            SoftValueRange(min_value=0.0, max_value=1.0, relative_sharpness="false")
        with pytest.raises(ValueError, match="relative_sharpness"):
            validate_activation_config(
                "soft_value_range", min_value=0.0, max_value=1.0,
                relative_sharpness="false",
            )

    def test_factory_rejects_a_non_bool_trainable_slope(self):
        with pytest.raises(ValueError, match="trainable_slope"):
            validate_activation_config("thresh_max", trainable_slope="x")

    @pytest.mark.parametrize("beta", [0.0, -1.0, NAN])
    def test_saturated_mish_function_validates_alpha_and_beta(self, beta):
        with pytest.raises(ValueError, match="beta"):
            saturated_mish(np.ones((2,), "float32"), beta=beta)
        with pytest.raises(ValueError, match="alpha"):
            saturated_mish(np.ones((2,), "float32"), alpha=0.0)

    def test_scalable_softmax_function_validates_min_length(self):
        with pytest.raises(ValueError, match="min_length"):
            scalable_softmax(np.ones((1, 4), "float32"), scale=1.0, min_length=0.0)

    def test_scalable_softmax_layer_accepts_numpy_scalars(self):
        from dl_techniques.layers.activations.scalable_softmax import ScalableSoftmax
        layer = ScalableSoftmax(
            axis=np.int64(-1), head_axis=np.int64(1), min_length=np.float32(2.0)
        )
        assert layer.axis == -1 and type(layer.axis) is int
        assert layer.head_axis == 1 and type(layer.head_axis) is int
        assert layer.min_length == 2.0

    def test_adaptive_softmax_compute_output_shape_accepts_a_dynamic_class_axis(self):
        """The class axis needs no static extent (step 6, B1); the rank still must be 2 or more."""
        assert AdaptiveTemperatureSoftmax().compute_output_shape((None, None)) == (None, None)
        assert AdaptiveTemperatureSoftmax().compute_output_shape((None, 4)) == (None, 4)
        with pytest.raises(ValueError, match="at least 2D"):
            AdaptiveTemperatureSoftmax().compute_output_shape((4,))

    def test_factory_rejects_a_non_sequence_polynomial_coeffs_with_value_error(self):
        with pytest.raises(ValueError, match="polynomial_coeffs"):
            validate_activation_config("adaptive_temperature_softmax", polynomial_coeffs=5)
