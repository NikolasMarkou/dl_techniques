"""
Comprehensive test suite for the DifferentiableStep layer.

This test suite follows the modern Keras 3 testing patterns from the
"Complete Guide to Modern Keras 3 Custom Layers and Models" ensuring
robust validation of all layer functionality, including its scalar and
per-axis modes.
"""

import pytest
import tempfile
import os
import numpy as np
import keras
from typing import Any, Dict

# Import the layer to test
from dl_techniques.layers.activations.differentiable_step import DifferentiableStep

# TensorFlow for gradient testing
import tensorflow as tf
from tests.optimizer_state import build_optimizer_state


class TestDifferentiableStep:
    """Comprehensive test suite for the DifferentiableStep layer."""

    @pytest.fixture
    def scalar_config(self) -> Dict[str, Any]:
        """Configuration for scalar mode testing."""
        return {
            'axis': None,
            'slope_initializer': keras.initializers.Constant(2.0),
            'shift_initializer': keras.initializers.Constant(0.5)
        }

    @pytest.fixture
    def per_axis_config(self) -> Dict[str, Any]:
        """Configuration for per-axis mode testing."""
        return {
            'axis': -1,
            'slope_initializer': 'ones',
            'shift_initializer': 'zeros'
        }

    @pytest.fixture
    def sample_input_2d(self) -> keras.KerasTensor:
        """Sample 2D input for basic testing."""
        return keras.ops.convert_to_tensor(
            np.linspace(-2.0, 2.0, 40).reshape(4, 10).astype('float32')
        )

    @pytest.fixture
    def sample_input_3d(self) -> keras.KerasTensor:
        """Sample 3D input for sequence/image testing."""
        return keras.random.normal(shape=(2, 8, 16), seed=44)

    def test_initialization(self, scalar_config, per_axis_config):
        """Test layer initialization with valid parameters."""
        # Test scalar mode
        scalar_layer = DifferentiableStep(**scalar_config)
        assert scalar_layer.axis is None
        assert not scalar_layer.built

        # Test per-axis mode
        per_axis_layer = DifferentiableStep(**per_axis_config)
        assert per_axis_layer.axis == -1
        assert not per_axis_layer.built

    @pytest.mark.parametrize("config_fixture", ["scalar_config", "per_axis_config"])
    def test_forward_pass(self, config_fixture, sample_input_2d, request):
        """Test forward pass and building for both scalar and per-axis modes."""
        config = request.getfixturevalue(config_fixture)
        layer = DifferentiableStep(**config)

        output = layer(sample_input_2d)

        # Check layer is built
        assert layer.built

        # Check output shape
        assert output.shape == sample_input_2d.shape

        # Check output is in the valid range (0, 1)
        output_np = keras.ops.convert_to_numpy(output)
        assert np.all(output_np > 0), "All outputs should be > 0"
        assert np.all(output_np < 1), "All outputs should be < 1"

    @pytest.mark.parametrize("config_fixture", ["scalar_config", "per_axis_config"])
    def test_serialization_cycle(self, config_fixture, sample_input_2d, request):
        """CRITICAL TEST: Full serialization cycle for both modes."""
        config = request.getfixturevalue(config_fixture)

        # Create model with custom layer
        inputs = keras.Input(shape=sample_input_2d.shape[1:])
        outputs = DifferentiableStep(**config)(inputs)
        model = keras.Model(inputs, outputs)

        # Get original prediction
        original_pred = model(sample_input_2d)

        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.keras')
            model.save(filepath)

            loaded_model = keras.models.load_model(filepath)
            loaded_pred = loaded_model(sample_input_2d)

            # Verify identical predictions
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(original_pred),
                keras.ops.convert_to_numpy(loaded_pred),
                rtol=1e-6, atol=1e-6,
                err_msg=f"Predictions differ after serialization for config: {config}"
            )

    @pytest.mark.parametrize("config_fixture", ["scalar_config", "per_axis_config"])
    def test_config_completeness(self, config_fixture, request):
        """Test that get_config contains all __init__ parameters."""
        config = request.getfixturevalue(config_fixture)
        layer = DifferentiableStep(**config)
        retrieved_config = layer.get_config()

        # Check all config parameters are present
        assert 'axis' in retrieved_config
        assert 'slope_initializer' in retrieved_config
        assert 'shift_initializer' in retrieved_config

    def test_gradients_flow(self, per_axis_config, sample_input_2d):
        """Test gradient computation for inputs and trainable variables."""
        layer = DifferentiableStep(**per_axis_config)

        tf_input = tf.convert_to_tensor(keras.ops.convert_to_numpy(sample_input_2d))

        # FIX: Use persistent=True to allow multiple gradient calls
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(tf_input)
            output = layer(tf_input)
            loss = tf.reduce_mean(tf.square(output))

        # Check gradients w.r.t input
        grad_input = tape.gradient(loss, tf_input)
        assert grad_input is not None, "Gradients w.r.t input should not be None"
        assert np.any(grad_input.numpy() != 0), "Input gradients should not be all zero"

        # Check gradients w.r.t trainable variables
        grad_vars = tape.gradient(loss, layer.trainable_variables)
        assert len(grad_vars) == 2  # slope and shift
        for grad in grad_vars:
            assert grad is not None, "Trainable variable gradients should not be None"
            assert np.any(grad.numpy() != 0), "Variable gradients should not be all zero"

    def test_slope_effect(self, sample_input_2d):
        """Test that a higher slope creates a sharper transition."""
        gentle_layer = DifferentiableStep(slope_initializer=keras.initializers.Constant(1.0))
        sharp_layer = DifferentiableStep(slope_initializer=keras.initializers.Constant(10.0))

        gentle_output = gentle_layer(sample_input_2d)
        sharp_output = sharp_layer(sample_input_2d)

        # Sharp output should be closer to the extremes (0 or 1)
        dist_from_center_gentle = keras.ops.mean(keras.ops.abs(gentle_output - 0.5))
        dist_from_center_sharp = keras.ops.mean(keras.ops.abs(sharp_output - 0.5))

        assert keras.ops.convert_to_numpy(dist_from_center_sharp) > \
               keras.ops.convert_to_numpy(dist_from_center_gentle)

    def test_shift_effect(self):
        """Test that the shift parameter correctly moves the step's center."""
        layer = DifferentiableStep(shift_initializer=keras.initializers.Constant(0.5))

        # Input centered at the shift value
        center_input = keras.ops.convert_to_tensor([[0.5]])
        # Input below and above the shift value
        side_inputs = keras.ops.convert_to_tensor([[-1.0, 2.0]])

        center_output = layer(center_input)
        side_outputs = layer(side_inputs)

        # Output at shift center should be ~0.5
        np.testing.assert_allclose(keras.ops.convert_to_numpy(center_output), [[0.5]], atol=1e-7)

        # Output below shift should be < 0.5, above should be > 0.5
        side_outputs_np = keras.ops.convert_to_numpy(side_outputs)
        assert side_outputs_np[0, 0] < 0.5
        assert side_outputs_np[0, 1] > 0.5

    def test_edge_cases(self):
        """Test error conditions for initialization."""
        with pytest.raises(TypeError, match="axis must be an integer or None"):
            DifferentiableStep(axis='invalid')

    def test_build_validation(self, sample_input_2d):
        """Test build method validation for axis and input shape."""
        # Test out-of-bounds axis
        layer = DifferentiableStep(axis=2)
        with pytest.raises(ValueError, match="axis=2 is out of range"):
            layer.build(sample_input_2d.shape)

        # Test undefined dimension on the specified axis
        layer = DifferentiableStep(axis=-1)
        # FIX: Make regex more robust to match the layer's helpful error message
        with pytest.raises(ValueError, match="dimension for axis .* must be defined"):
            layer.build((4, None))


class TestDifferentiableStepIntegration:
    """Integration tests for DifferentiableStep in complete models."""

    @pytest.mark.parametrize("axis_mode", [-1])
    def test_in_gating_model(self, axis_mode):
        """Test layer in a complete gating model for both modes."""
        # Fix seeds for reproducibility across test orderings
        np.random.seed(42)
        keras.utils.set_random_seed(42)

        inputs = keras.Input(shape=(64,))
        features = keras.layers.Dense(32, activation='relu')(inputs)

        # Gate controls which features pass through
        gate = DifferentiableStep(axis=axis_mode)(features)

        gated_features = keras.layers.multiply([features, gate])
        outputs = keras.layers.Dense(10, activation='softmax')(gated_features)

        model = keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy')

        # Test with dummy data
        dummy_x = keras.random.normal((16, 64))
        dummy_y = keras.utils.to_categorical(np.random.randint(0, 10, 16))

        # Should be trainable
        history = model.fit(dummy_x, dummy_y, epochs=1, verbose=0)
        assert len(history.history['loss']) == 1

        # Should produce valid predictions
        predictions = model.predict(dummy_x, verbose=0)
        assert predictions.shape == (16, 10)

    @pytest.mark.parametrize("axis_mode", [-1])
    def test_serialization_in_complete_model(self, axis_mode):
        """Test serialization of a complete model with the layer."""
        # Fix seeds for reproducibility across test orderings
        np.random.seed(43)
        keras.utils.set_random_seed(43)

        inputs = keras.Input(shape=(20,))
        x = keras.layers.Dense(32)(inputs)
        outputs = DifferentiableStep(axis=axis_mode)(x)

        model = keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='mse')

        test_input = keras.random.normal((8, 20))
        original_output = model.predict(test_input, verbose=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'complete_model.keras')
            # The optimizer's slot variables are allocated lazily, so a compiled-but-
            # unfitted model would otherwise save an optimizer the reload cannot match.
            # See tests/optimizer_state.py (D-016).
            build_optimizer_state(model)
            model.save(filepath)

            loaded_model = keras.models.load_model(filepath)
            loaded_output = loaded_model.predict(test_input, verbose=0)

            np.testing.assert_allclose(
                original_output,
                loaded_output,
                rtol=1e-6, atol=1e-6,
                err_msg=f"Model predictions should match after serialization for axis={axis_mode}"
            )


# ---------------------------------------------------------------------
# plan-2026-12-09T143156-1f87a838 step 11 (D-033): D2 slope regularizer and
# constraint as arguments, B8c constant initializer against the range.
# ---------------------------------------------------------------------

import logging
import warnings

from dl_techniques.constraints.value_range_constraint import ValueRangeConstraint
from dl_techniques.layers.activations import factory
from dl_techniques.regularizers.l2_custom import L2_custom


def _slope_reward(layer: DifferentiableStep) -> float:
    return float(keras.ops.convert_to_numpy(L2_custom(-1e-3)(layer.slope)))


class TestTheSlopeRewardScalesWithTheFeatureCount:
    """D2, measured on the real layer: `L2_custom` is a plain sum, not a mean."""

    @pytest.mark.parametrize("features, at_init, at_cap", [
        (1, -0.001, -0.1),
        (16, -0.016, -1.6),
        (256, -0.256, -25.6),
        (1024, -1.024, -102.4),
    ])
    def test_the_reward_is_minus_1e_3_times_the_squared_slope_summed_over_features(
            self, features, at_init, at_cap) -> None:
        layer = DifferentiableStep(axis=-1)
        layer(np.zeros((2, features), dtype="float32"))
        assert float(keras.ops.convert_to_numpy(layer.losses[0])) == pytest.approx(at_init, rel=1e-5)
        layer.slope.assign(np.full(layer.slope.shape, 10.0, dtype="float32"))
        assert _slope_reward(layer) == pytest.approx(at_cap, rel=1e-5)

    def test_l2_custom_has_no_mean_option(self) -> None:
        import inspect
        assert list(inspect.signature(L2_custom.__init__).parameters) == ["self", "l2"]
        assert float(keras.ops.convert_to_numpy(
            L2_custom(-1e-3)(keras.ops.ones((1024,))))) == pytest.approx(-1.024, rel=1e-6)


class TestTheSlopeRegularizerAndConstraintAreArguments:
    def test_the_defaults_are_the_old_hard_coded_ones(self) -> None:
        layer = DifferentiableStep()
        assert isinstance(layer.slope_regularizer, L2_custom)
        assert layer.slope_regularizer.l2 == -1e-3
        assert isinstance(layer.slope_constraint, ValueRangeConstraint)
        assert (layer.slope_constraint.min_value, layer.slope_constraint.max_value) == (1.0, 10.0)
        layer.build((None, 3))
        assert layer.slope.constraint is layer.slope_constraint

    def test_each_is_used_by_the_weight_and_serialized(self) -> None:
        layer = DifferentiableStep(
            slope_regularizer=L2_custom(5e-3),
            slope_constraint=ValueRangeConstraint(0.5, 4.0),
        )
        layer.build((None, 3))
        assert layer.slope.constraint.max_value == 4.0
        config = layer.get_config()
        assert "slope_regularizer" in config and "slope_constraint" in config
        rebuilt = DifferentiableStep.from_config(config)
        assert rebuilt.slope_regularizer.l2 == 5e-3
        assert (rebuilt.slope_constraint.min_value, rebuilt.slope_constraint.max_value) == (0.5, 4.0)
        assert rebuilt.get_config() == config

    def test_the_default_config_round_trips(self) -> None:
        config = DifferentiableStep().get_config()
        assert config["slope_regularizer"]["config"] == {"l2": -1e-3}
        assert DifferentiableStep.from_config(config).get_config() == config

    def test_the_factory_lists_and_forwards_both(self) -> None:
        optional = factory.get_activation_info()["differentiable_step"]["optional_params"]
        assert "slope_regularizer" in optional and "slope_constraint" in optional
        layer = factory.create_activation_layer(
            "differentiable_step", slope_constraint=ValueRangeConstraint(1.0, 3.0))
        assert layer.slope_constraint.max_value == 3.0

    def test_a_positive_regularizer_adds_a_positive_loss(self) -> None:
        layer = DifferentiableStep(slope_regularizer=L2_custom(1e-3))
        layer(np.zeros((2, 4), dtype="float32"))
        assert float(keras.ops.convert_to_numpy(layer.losses[0])) > 0.0

    def test_a_saved_model_keeps_both(self, tmp_path) -> None:
        inputs = keras.Input(shape=(6,))
        model = keras.Model(inputs, DifferentiableStep(
            slope_constraint=ValueRangeConstraint(1.0, 6.0))(inputs))
        path = str(tmp_path / "m.keras")
        model.save(path)
        restored = keras.saving.load_model(path)
        assert restored.layers[1].slope_constraint.max_value == 6.0
        x = np.random.default_rng(0).standard_normal((3, 6)).astype("float32")
        np.testing.assert_array_equal(model.predict(x, verbose=0), restored.predict(x, verbose=0))


class TestAConstantSlopeInitializerIsCheckedAgainstTheRange:
    """B8c. RED at the parent: `slope_initializer="zeros"` built a layer that
    outputs a constant 0.5 until the first optimizer step moves the slope."""

    @pytest.mark.parametrize("initializer", [
        "zeros", keras.initializers.Constant(0.5), keras.initializers.Constant(20.0),
    ])
    def test_a_value_outside_the_range_raises_at_construction(self, initializer) -> None:
        with pytest.raises(ValueError, match="slope_initializer"):
            DifferentiableStep(slope_initializer=initializer)

    @pytest.mark.parametrize("initializer", [
        "ones", keras.initializers.Constant(1.0), keras.initializers.Constant(10.0),
        keras.initializers.Constant(2.5), "glorot_uniform",
    ])
    def test_a_value_inside_the_range_or_a_random_initializer_is_accepted(self, initializer) -> None:
        DifferentiableStep(slope_initializer=initializer)

    def test_the_range_is_the_one_of_the_constraint_in_force(self) -> None:
        DifferentiableStep(
            slope_initializer="zeros", slope_constraint=ValueRangeConstraint(0.0, 10.0))
        with pytest.raises(ValueError, match="slope_initializer"):
            DifferentiableStep(
                slope_initializer=keras.initializers.Constant(5.0),
                slope_constraint=ValueRangeConstraint(6.0, 10.0))

    def test_the_factory_reports_it_as_a_value_error(self) -> None:
        with pytest.raises(ValueError, match="slope_initializer"):
            factory.create_activation_layer("differentiable_step", slope_initializer="zeros")


class TestTheUnboundedRewardWarning:
    @staticmethod
    def _build(caplog, **kwargs):
        caplog.clear()
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            with caplog.at_level(logging.WARNING, logger="dl"):
                DifferentiableStep(**kwargs)
        assert not [w for w in emitted if issubclass(w.category, UserWarning)]
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    def test_no_ceiling_with_the_default_negative_regularizer_warns_once(self, caplog) -> None:
        messages = self._build(caplog, slope_constraint=ValueRangeConstraint(1.0))
        assert len(messages) == 1 and "DifferentiableStep" in messages[0]

    def test_the_defaults_a_ceiling_and_a_positive_regularizer_are_quiet(self, caplog) -> None:
        assert self._build(caplog) == []
        assert self._build(caplog, slope_constraint=ValueRangeConstraint(1.0, 3.0)) == []
        assert self._build(
            caplog, slope_constraint=ValueRangeConstraint(1.0),
            slope_regularizer=L2_custom(1e-3)) == []


class TestAxisThroughTheHelpers:
    def test_a_numpy_integer_axis_is_accepted_and_stored_as_an_int(self) -> None:
        layer = DifferentiableStep(axis=np.int64(-1))
        assert type(layer.axis) is int and layer.axis == -1
        layer(np.zeros((2, 3), dtype="float32"))
        assert layer.get_config()["axis"] == -1

    @pytest.mark.parametrize("bad", [True, False, 1.5, "x"])
    def test_a_bool_or_non_integer_axis_is_a_type_error_and_a_value_error(self, bad) -> None:
        with pytest.raises(TypeError, match="axis must be an integer or None"):
            DifferentiableStep(axis=bad)
        with pytest.raises(ValueError, match="axis must be an integer or None"):
            DifferentiableStep(axis=bad)

    def test_compute_output_shape_uses_the_same_range_message(self) -> None:
        with pytest.raises(ValueError, match="axis=5 is out of range"):
            DifferentiableStep(axis=5).compute_output_shape((2, 3))

    def test_the_mask_is_carried(self) -> None:
        assert DifferentiableStep().supports_masking is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])