"""
Test suite for RoutingProbabilitiesLayer.

Tests for the factorized bit-code output head: shapes, normalization, the
log-space core, the log-probability API, serialization, mixed precision and
XLA equivalence. The shared oracle (a float64 per-leaf path product that uses
no code of the layer) is defined next to the log-space tests below.
"""

import pytest
import numpy as np
import tensorflow as tf
import keras
import logging
import os
import tempfile

from dl_techniques.layers.activations import routing_probabilities as routing_module
from dl_techniques.layers.activations.routing_probabilities import RoutingProbabilitiesLayer

from .test_the_dtype_floor_never_narrows import path_product_oracle


# ==============================================================================
# Test Suite
# ==============================================================================


class TestRoutingProbabilitiesLayer:
    """
    Test suite for the non-trainable RoutingProbabilitiesLayer implementation.

    This suite tests the deterministic, parameter-free mode of the bit-code head
    with flexible axis support.
    """

    @pytest.mark.parametrize(
        "output_dim, expected_padded, expected_decisions",
        [
            (2, 2, 1),  # Minimum valid dimension (power of 2)
            (3, 4, 2),  # Small non-power-of-2
            (7, 8, 3),  # Non-power-of-2 just under a power of 2
            (8, 8, 3),  # Power of 2
            (17, 32, 5),  # Non-power-of-2 just over a power of 2
            (1000, 1024, 10),  # Larger, more realistic dimension
        ]
    )
    def test_initialization_with_explicit_output_dim(
            self, output_dim: int, expected_padded: int, expected_decisions: int
    ) -> None:
        """Test initialization with explicit output_dim parameter."""
        layer = RoutingProbabilitiesLayer(output_dim=output_dim)
        assert isinstance(layer, keras.layers.Layer)
        assert layer.output_dim == output_dim
        assert layer.axis == -1  # Default axis
        # Before build, these should be None
        assert layer.padded_output_dim is None
        assert layer.num_decisions is None
        assert layer.kernel is None

        # After build
        inputs = tf.random.normal([1, 16])
        layer(inputs)
        assert layer.padded_output_dim == expected_padded
        assert layer.num_decisions == expected_decisions
        assert layer.kernel is not None

    @pytest.mark.parametrize("axis", [-1, -2, 0, 1, 2])
    def test_initialization_with_axis_parameter(self, axis: int) -> None:
        """Test initialization with different axis values."""
        layer = RoutingProbabilitiesLayer(output_dim=10, axis=axis)
        assert layer.axis == axis
        assert isinstance(layer, keras.layers.Layer)

    def test_initialization_without_output_dim(self) -> None:
        """Test initialization without output_dim (to be inferred)."""
        layer = RoutingProbabilitiesLayer()
        assert layer.output_dim is None
        assert layer.axis == -1  # Default
        assert layer.padded_output_dim is None
        assert layer.num_decisions is None

        # Build with specific input shape
        inputs = tf.random.normal([1, 10])
        output = layer(inputs)

        # output_dim should be inferred as 10
        assert layer.output_dim == 10
        assert layer.padded_output_dim == 16  # Next power of 2
        assert layer.num_decisions == 4
        assert output.shape == (1, 10)

    def test_invalid_initialization(self) -> None:
        """Test that invalid parameters raise appropriate errors."""
        with pytest.raises(ValueError, match="must be an integer greater than 1"):
            RoutingProbabilitiesLayer(output_dim=1)
        with pytest.raises(ValueError, match="must be an integer greater than 1"):
            RoutingProbabilitiesLayer(output_dim=0)
        with pytest.raises(ValueError, match="must be an integer greater than 1"):
            RoutingProbabilitiesLayer(output_dim=-5)

    def test_invalid_axis_type(self) -> None:
        """Test that non-integer axis raises error."""
        with pytest.raises(ValueError, match="must be an integer"):
            RoutingProbabilitiesLayer(output_dim=10, axis=1.5)
        with pytest.raises(ValueError, match="must be an integer"):
            RoutingProbabilitiesLayer(output_dim=10, axis="last")

    def test_invalid_axis_out_of_bounds(self) -> None:
        """Test that out-of-bounds axis raises error during build."""
        layer = RoutingProbabilitiesLayer(output_dim=10, axis=5)
        inputs = tf.random.normal([2, 3, 4])  # 3D input

        with pytest.raises(ValueError, match="axis .* is out of bounds"):
            layer(inputs)

    def test_invalid_inference_none_input_dim(self) -> None:
        """Test that build fails when trying to infer from None dimension."""
        layer = RoutingProbabilitiesLayer()  # output_dim not provided

        with pytest.raises(ValueError, match="Cannot infer output_dim"):
            # Try to build with unknown last dimension
            layer.build((None, None))

    def test_invalid_inference_none_dimension_at_axis(self) -> None:
        """Test that build fails when axis dimension is None and output_dim not provided."""
        layer = RoutingProbabilitiesLayer(axis=1)  # output_dim not provided

        with pytest.raises(ValueError, match="Cannot infer output_dim"):
            # Try to build with None at axis 1
            layer.build((2, None, 4))

    @pytest.mark.parametrize("batch_size, input_features", [(1, 8), (4, 16), (32, 64)])
    def test_build_process(self, batch_size: int, input_features: int) -> None:
        """Test that the layer builds properly without trainable weights."""
        output_dim = 10
        layer = RoutingProbabilitiesLayer(output_dim=output_dim)
        inputs = tf.random.normal([batch_size, input_features])

        assert not layer.built
        output = layer(inputs)
        assert layer.built

        # Critical: Layer should have NO trainable weights
        assert len(layer.trainable_weights) == 0
        # Only one non-trainable weight (cosine basis). The routing tables are
        # a cached numpy function of output_dim, converted at call time, so
        # they occupy no checkpoint slot.
        assert len(layer.non_trainable_weights) == 1

        # Kernel should be precomputed (cosine basis)
        assert layer.kernel is not None
        assert layer.kernel.shape == (input_features, layer.num_decisions)

    @pytest.mark.parametrize(
        "batch_size, input_features, output_dim",
        [
            (1, 8, 5),  # Small and simple
            (4, 16, 10),  # Original test case
            (32, 64, 128),  # Larger, all powers of 2
            (7, 21, 33),  # Awkward, non-power-of-2 dimensions
        ]
    )
    def test_output_shapes_2d(
            self, batch_size: int, input_features: int, output_dim: int
    ) -> None:
        """Test that output shapes are computed correctly for 2D inputs."""
        layer = RoutingProbabilitiesLayer(output_dim=output_dim)
        inputs = tf.random.normal([batch_size, input_features])
        output = layer(inputs)

        expected_shape = (batch_size, output_dim)
        assert output.shape == expected_shape
        computed_shape = layer.compute_output_shape(inputs.shape)
        assert computed_shape == expected_shape

    @pytest.mark.parametrize(
        "input_shape, axis, output_dim, expected_shape",
        [
            ((2, 10), -1, 5, (2, 5)),  # 2D, last axis
            ((2, 10), 1, 5, (2, 5)),  # 2D, explicit last axis
            ((2, 3, 10), -1, 5, (2, 3, 5)),  # 3D, last axis
            ((2, 10, 3), 1, 5, (2, 5, 3)),  # 3D, middle axis
            ((2, 10, 3), -2, 5, (2, 5, 3)),  # 3D, middle axis (negative)
            ((4, 5, 6, 10), -1, 8, (4, 5, 6, 8)),  # 4D, last axis
            ((4, 5, 10, 6), 2, 8, (4, 5, 8, 6)),  # 4D, third axis
            ((4, 10, 5, 6), -3, 8, (4, 8, 5, 6)),  # 4D, second axis (negative)
        ]
    )
    def test_output_shapes_multidimensional(
            self,
            input_shape: tuple,
            axis: int,
            output_dim: int,
            expected_shape: tuple
    ) -> None:
        """Test output shapes for multi-dimensional inputs with various axes."""
        layer = RoutingProbabilitiesLayer(output_dim=output_dim, axis=axis)
        inputs = tf.random.normal(input_shape)
        output = layer(inputs)

        assert output.shape == expected_shape
        computed_shape = layer.compute_output_shape(inputs.shape)
        assert computed_shape == expected_shape

    @pytest.mark.parametrize(
        "batch_size, input_features, output_dim",
        [(1, 8, 5), (4, 16, 10), (32, 64, 128), (7, 21, 33)]
    )
    def test_output_is_normalized_2d(
            self, batch_size: int, input_features: int, output_dim: int
    ) -> None:
        """Test that the output is a valid probability distribution for 2D inputs."""
        layer = RoutingProbabilitiesLayer(output_dim=output_dim)
        inputs = tf.random.normal([batch_size, input_features])
        output = layer(inputs)

        sums = tf.reduce_sum(output, axis=-1).numpy()
        assert np.allclose(sums, 1.0, atol=1e-6), \
            f"Probabilities don't sum to 1: {sums}"

    @pytest.mark.parametrize(
        "input_shape, axis",
        [
            ((4, 10), -1),
            ((4, 10), 1),
            ((2, 3, 10), -1),
            ((2, 10, 3), 1),
            ((2, 10, 3), -2),
            ((4, 5, 6, 10), 2),
        ]
    )
    def test_output_is_normalized_multidimensional(
            self, input_shape: tuple, axis: int
    ) -> None:
        """Test normalization for multi-dimensional inputs along specified axis."""
        layer = RoutingProbabilitiesLayer(axis=axis)
        inputs = tf.random.normal(input_shape)
        output = layer(inputs)

        # Normalize axis for reduction
        normalized_axis = axis if axis >= 0 else len(input_shape) + axis
        sums = tf.reduce_sum(output, axis=normalized_axis).numpy()

        assert np.allclose(sums, 1.0, atol=1e-6), \
            f"Probabilities don't sum to 1 along axis {axis}: {sums}"

    @pytest.mark.parametrize("output_dim", [2, 5, 10, 32, 100])
    def test_output_values_in_valid_range(self, output_dim: int) -> None:
        """Test that all output probabilities are in [0, 1] range."""
        layer = RoutingProbabilitiesLayer(output_dim=output_dim)
        inputs = tf.random.normal([16, 32])
        output = layer(inputs).numpy()

        assert np.all(output >= 0.0), "Found negative probabilities"
        assert np.all(output <= 1.0), "Found probabilities > 1"
        assert np.all(output > 0.0), "Found zero probabilities at moderate logits"

    def test_deterministic_behavior(self) -> None:
        """Test that the layer produces deterministic outputs (no randomness)."""
        layer = RoutingProbabilitiesLayer(output_dim=10)
        inputs = tf.constant([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])

        # Run multiple times with same input
        output_1 = layer(inputs)
        output_2 = layer(inputs)
        output_3 = layer(inputs)

        # All outputs should be identical
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output_1),
            keras.ops.convert_to_numpy(output_2),
            rtol=1e-6, atol=1e-6,
            err_msg="Outputs should be deterministic"
        )
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output_2),
            keras.ops.convert_to_numpy(output_3),
            rtol=1e-6, atol=1e-6,
            err_msg="Outputs should be deterministic"
        )

    def test_different_inputs_produce_different_outputs(self) -> None:
        """Test that different inputs produce different probability distributions."""
        layer = RoutingProbabilitiesLayer(output_dim=10)

        inputs_1 = tf.constant([[1.0, 2.0, 3.0, 4.0, 5.0]])
        inputs_2 = tf.constant([[5.0, 4.0, 3.0, 2.0, 1.0]])

        output_1 = layer(inputs_1).numpy()
        output_2 = layer(inputs_2).numpy()

        # Outputs should be different
        assert not np.allclose(output_1, output_2, atol=1e-3), \
            "Different inputs should produce different outputs"

    def test_power_of_2_output_dim(self) -> None:
        """Test handling of power-of-2 output dimensions (no renormalization)."""
        for output_dim in [2, 4, 8, 16, 32]:
            layer = RoutingProbabilitiesLayer(output_dim=output_dim)
            inputs = tf.random.normal([8, 16])
            output = layer(inputs)

            assert output.shape == (8, output_dim)
            # Should still be normalized
            sums = tf.reduce_sum(output, axis=-1).numpy()
            assert np.allclose(sums, 1.0, atol=1e-6)

    def test_non_power_of_2_output_dim(self) -> None:
        """Test handling of non-power-of-2 output dimensions (with renormalization)."""
        for output_dim in [3, 5, 7, 13, 17, 100]:
            layer = RoutingProbabilitiesLayer(output_dim=output_dim)
            inputs = tf.random.normal([8, 16])
            output = layer(inputs)

            assert output.shape == (8, output_dim)
            # Should be normalized after slicing and renormalization
            sums = tf.reduce_sum(output, axis=-1).numpy()
            assert np.allclose(sums, 1.0, atol=1e-6)

    @pytest.mark.parametrize("output_dim", [2, 10, 32, 100])
    def test_stability_with_extreme_inputs(self, output_dim: int) -> None:
        """Test that the layer handles extreme inputs without producing zeros or NaNs."""
        layer = RoutingProbabilitiesLayer(output_dim=output_dim)

        # Test with very large inputs
        large_inputs = tf.ones((4, 16)) * 100.0
        output_large = layer(large_inputs).numpy()
        assert np.all(output_large > 0), \
            "Output contains zero probabilities with large inputs"
        assert not np.any(np.isnan(output_large)), \
            "Output contains NaN with large inputs"

        # Test with very small inputs
        small_inputs = tf.ones((4, 16)) * -100.0
        output_small = layer(small_inputs).numpy()
        assert np.all(output_small > 0), \
            "Output contains zero probabilities with small inputs"
        assert not np.any(np.isnan(output_small)), \
            "Output contains NaN with small inputs"

        # Test with zero inputs
        zero_inputs = tf.zeros((4, 16))
        output_zero = layer(zero_inputs).numpy()
        assert np.all(output_zero > 0), \
            "Output contains zero probabilities with zero inputs"
        assert not np.any(np.isnan(output_zero)), \
            "Output contains NaN with zero inputs"

    def test_decision_weights_properties(self) -> None:
        """Test that decision weight patterns are properly constructed."""
        layer = RoutingProbabilitiesLayer(output_dim=10)
        inputs = tf.random.normal([1, 16])
        layer(inputs)  # Build layer

        # Check shape: kernel is (input_dim, num_decisions)
        assert layer.kernel.shape == (16, layer.num_decisions)

        # Check that each decision column has unit L2 norm
        for i in range(layer.num_decisions):
            weights = layer.kernel[:, i]
            norm = tf.sqrt(tf.reduce_sum(tf.square(weights))).numpy()
            assert np.isclose(norm, 1.0, atol=1e-5), \
                f"Decision {i} weights are not normalized: norm={norm}"

    def test_serialization(self) -> None:
        """Test serialization and deserialization of the layer."""
        original_layer = RoutingProbabilitiesLayer(
            output_dim=12,
            axis=-1,
            output="log_probs",
            name="test_routing"
        )
        # Build the layer
        inputs = tf.random.normal([1, 16])
        original_layer(inputs)

        config = original_layer.get_config()
        recreated_layer = RoutingProbabilitiesLayer.from_config(config)

        assert recreated_layer.name == original_layer.name
        assert recreated_layer.output_dim == original_layer.output_dim
        assert recreated_layer.axis == original_layer.axis
        assert recreated_layer.output_mode == original_layer.output_mode == "log_probs"

    def test_serialization_with_custom_axis(self) -> None:
        """Test serialization with non-default axis."""
        original_layer = RoutingProbabilitiesLayer(
            output_dim=10,
            axis=1,
            name="routing_axis1"
        )
        # Build with 3D input
        inputs = tf.random.normal([2, 15, 4])
        original_output = original_layer(inputs)

        config = original_layer.get_config()
        recreated_layer = RoutingProbabilitiesLayer.from_config(config)

        recreated_output = recreated_layer(inputs)
        assert recreated_layer.axis == 1

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(original_output),
            keras.ops.convert_to_numpy(recreated_output),
            rtol=1e-6, atol=1e-6,
            err_msg="Recreated layer should produce same output"
        )

    def test_serialization_without_output_dim(self) -> None:
        """Test serialization when output_dim was inferred."""
        original_layer = RoutingProbabilitiesLayer(name="inferred_routing")
        # Build with inferred output_dim
        inputs = tf.random.normal([1, 10])
        original_output = original_layer(inputs)

        config = original_layer.get_config()
        recreated_layer = RoutingProbabilitiesLayer.from_config(config)

        # After building recreated layer, it should infer the same output_dim
        recreated_output = recreated_layer(inputs)
        assert recreated_layer.output_dim == 10

        # Outputs should match
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(original_output),
            keras.ops.convert_to_numpy(recreated_output),
            rtol=1e-6, atol=1e-6,
            err_msg="Recreated layer should produce same output"
        )

    @pytest.mark.parametrize("input_features, output_dim", [(16, 10), (64, 33)])
    def test_model_save_load(self, input_features: int, output_dim: int) -> None:
        """Test saving and loading a model with the RoutingProbabilitiesLayer."""
        inputs = keras.Input(shape=(input_features,))
        x = keras.layers.Dense(32, activation='relu')(inputs)
        outputs = RoutingProbabilitiesLayer(
            output_dim=output_dim,
            name="routing_output"
        )(x)
        model = keras.Model(inputs=inputs, outputs=outputs)

        input_data = tf.random.normal([4, input_features])
        original_prediction = model.predict(input_data, verbose=0)

        with tempfile.TemporaryDirectory() as tmpdirname:
            model_path = os.path.join(tmpdirname, "model.keras")
            model.save(model_path)
            loaded_model = keras.models.load_model(model_path)
            loaded_prediction = loaded_model.predict(input_data, verbose=0)

            np.testing.assert_allclose(
                original_prediction,
                loaded_prediction,
                rtol=1e-6, atol=1e-6,
                err_msg="Loaded model should produce same predictions"
            )
            assert isinstance(
                loaded_model.get_layer("routing_output"),
                RoutingProbabilitiesLayer
            )

    def test_model_save_load_with_inferred_output_dim(self) -> None:
        """Test saving/loading a model where output_dim was inferred."""
        input_features = 16

        inputs = keras.Input(shape=(input_features,))
        logits = keras.layers.Dense(10)(inputs)
        # output_dim will be inferred as 10
        outputs = RoutingProbabilitiesLayer(name="routing_output")(logits)
        model = keras.Model(inputs=inputs, outputs=outputs)

        input_data = tf.random.normal([4, input_features])
        original_prediction = model.predict(input_data, verbose=0)

        with tempfile.TemporaryDirectory() as tmpdirname:
            model_path = os.path.join(tmpdirname, "model.keras")
            model.save(model_path)
            loaded_model = keras.models.load_model(model_path)
            loaded_prediction = loaded_model.predict(input_data, verbose=0)

            np.testing.assert_allclose(
                original_prediction,
                loaded_prediction,
                rtol=1e-6, atol=1e-6,
                err_msg="Loaded model with inferred output_dim should match"
            )

    def test_model_save_load_with_custom_axis(self) -> None:
        """Test saving/loading model with non-default axis."""
        inputs = keras.Input(shape=(8, 15))
        outputs = RoutingProbabilitiesLayer(
            output_dim=10,
            axis=1,
            name="routing_output"
        )(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)

        input_data = tf.random.normal([2, 8, 15])
        original_prediction = model.predict(input_data, verbose=0)

        with tempfile.TemporaryDirectory() as tmpdirname:
            model_path = os.path.join(tmpdirname, "model.keras")
            model.save(model_path)
            loaded_model = keras.models.load_model(model_path)
            loaded_prediction = loaded_model.predict(input_data, verbose=0)

            # axis=1 modifies dimension at index 1: (2, 8, 15) -> (2, 10, 15)
            assert loaded_prediction.shape == (2, 10, 15)
            np.testing.assert_allclose(
                original_prediction,
                loaded_prediction,
                rtol=1e-6, atol=1e-6,
                err_msg="Loaded model with custom axis should match"
            )

    def test_gradient_flow_through_inputs(self) -> None:
        """Test that gradients flow through the layer to upstream layers."""
        # Create a simple model with trainable dense layer before routing
        inputs = keras.Input(shape=(16,))
        x = keras.layers.Dense(32, activation='relu', name='dense_layer')(inputs)
        outputs = RoutingProbabilitiesLayer(output_dim=10)(x)
        model = keras.Model(inputs=inputs, outputs=outputs)

        # The routing layer has no weights, but the dense layer does
        assert len(model.trainable_weights) == 2  # kernel and bias from dense

        input_data = tf.random.normal([4, 16])
        target_data = tf.one_hot(tf.constant([0, 1, 2, 3]), depth=10)

        with tf.GradientTape() as tape:
            predictions = model(input_data, training=True)
            loss = keras.losses.categorical_crossentropy(target_data, predictions)
            loss = tf.reduce_mean(loss)

        # Gradients should flow to the dense layer weights
        grads = tape.gradient(loss, model.trainable_weights)
        assert len(grads) == 2, "Should have gradients for dense layer weights"
        for grad in grads:
            assert grad is not None, "Gradient should not be None"
            assert not np.all(grad.numpy() == 0), \
                "Gradients should not be all zero"

    def test_no_trainable_parameters(self) -> None:
        """Test that the layer itself has no trainable parameters."""
        layer = RoutingProbabilitiesLayer(output_dim=10)
        inputs = tf.random.normal([1, 16])
        layer(inputs)

        assert len(layer.trainable_weights) == 0, \
            "RoutingProbabilitiesLayer should have no trainable weights"
        # One non-trainable weight (cosine basis only). The routing tables are
        # a cached numpy function of output_dim, converted at call time.
        assert len(layer.non_trainable_weights) == 1, \
            "Deterministic mode should have one non-trainable weight"

    @pytest.mark.parametrize(
        "batch_size, input_dim, output_dim",
        [
            (16, 8, 5),  # Original case
            (32, 32, 17),  # Larger, non-power-of-2 case
            (8, 16, 2),  # Minimum output dimension
        ]
    )
    def test_in_training_loop(
            self, batch_size: int, input_dim: int, output_dim: int
    ) -> None:
        """Test that the layer works in a training loop (training upstream layers)."""
        model = keras.Sequential([
            keras.Input(shape=(input_dim,)),
            keras.layers.Dense(16, activation='relu'),
            RoutingProbabilitiesLayer(output_dim=output_dim)
        ])
        model.compile(optimizer="adam", loss="categorical_crossentropy")

        x_train = tf.random.normal([batch_size, input_dim])
        y_train_indices = tf.random.uniform(
            [batch_size], 0, output_dim, dtype=tf.int32
        )
        y_train = tf.one_hot(y_train_indices, depth=output_dim)

        initial_loss = model.evaluate(x_train, y_train, verbose=0)

        # Train for a few epochs
        history = model.fit(x_train, y_train, epochs=5, batch_size=4, verbose=0)

        final_loss = model.evaluate(x_train, y_train, verbose=0)

        # Loss should decrease (upstream Dense layer is learning)
        assert final_loss < initial_loss, \
            f"Loss should decrease: initial={initial_loss}, final={final_loss}"
        assert not np.isnan(final_loss), "Loss became NaN during training"

        # Check that all losses are finite
        assert all(np.isfinite(history.history['loss'])), \
            "Training losses should all be finite"

    def test_comparison_across_different_input_dimensions(self) -> None:
        """Test that the layer works with various input dimensions."""
        output_dim = 10

        for input_dim in [4, 8, 16, 32, 64, 128]:
            layer = RoutingProbabilitiesLayer(output_dim=output_dim)
            inputs = tf.random.normal([8, input_dim])
            output = layer(inputs)

            assert output.shape == (8, output_dim)
            sums = tf.reduce_sum(output, axis=-1).numpy()
            assert np.allclose(sums, 1.0, atol=1e-6)

    def test_batch_independence(self) -> None:
        """Test that each sample in a batch is processed independently."""
        layer = RoutingProbabilitiesLayer(output_dim=10)

        # Define inputs
        input_1 = tf.constant([[1.0, 2.0, 3.0, 4.0]])
        input_2 = tf.constant([[5.0, 6.0, 7.0, 8.0]])

        # Process individually. The first call builds the layer.
        output_1_individual = layer(input_1)
        output_2_individual = layer(input_2)

        # Process as a batch (re-uses the same built layer)
        inputs_batch = tf.concat([input_1, input_2], axis=0)
        outputs_batch = layer(inputs_batch)

        # Results should match
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output_1_individual),
            keras.ops.convert_to_numpy(outputs_batch[0:1, :]),
            rtol=1e-5, atol=3e-5,
            err_msg="First batch item should match individual processing"
        )
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output_2_individual),
            keras.ops.convert_to_numpy(outputs_batch[1:2, :]),
            rtol=1e-5, atol=3e-5,
            err_msg="Second batch item should match individual processing"
        )

    def test_after_a_dense_layer_like_a_softmax(self) -> None:
        """Both heads, placed after a Dense layer, give valid distributions."""
        input_features = 16
        output_dim = 10

        # Model with softmax
        inputs = keras.Input(shape=(input_features,))
        logits = keras.layers.Dense(output_dim)(inputs)
        outputs_softmax = keras.layers.Activation('softmax')(logits)
        model_softmax = keras.Model(inputs=inputs, outputs=outputs_softmax)

        # Model with hierarchical routing
        inputs2 = keras.Input(shape=(input_features,))
        logits2 = keras.layers.Dense(output_dim)(inputs2)
        outputs_routing = RoutingProbabilitiesLayer(output_dim=output_dim)(logits2)
        model_routing = keras.Model(inputs=inputs2, outputs=outputs_routing)

        # Both should work similarly in structure
        input_data = tf.random.normal([8, input_features])

        pred_softmax = model_softmax(input_data)
        pred_routing = model_routing(input_data)

        # Both should produce valid probability distributions
        assert pred_softmax.shape == pred_routing.shape
        assert np.allclose(np.sum(pred_softmax.numpy(), axis=-1), 1.0, atol=1e-6)
        assert np.allclose(np.sum(pred_routing.numpy(), axis=-1), 1.0, atol=1e-6)

    def test_inference_mode_matches_training_mode(self) -> None:
        """Test that training and inference modes produce identical results."""
        layer = RoutingProbabilitiesLayer(output_dim=10)
        inputs = tf.random.normal([8, 16])

        output_training = layer(inputs, training=True)
        output_inference = layer(inputs, training=False)

        # Since layer is deterministic and has no dropout/etc, outputs should match
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output_training),
            keras.ops.convert_to_numpy(output_inference),
            rtol=1e-6, atol=1e-6,
            err_msg="Training and inference modes should produce identical outputs"
        )

    # -------------------------------------------------------------------------
    # Tests for multi-dimensional inputs and axis functionality
    # -------------------------------------------------------------------------

    @pytest.mark.parametrize(
        "input_shape, axis",
        [
            ((4, 10), -1),  # 2D, last axis
            ((4, 10), 1),   # 2D, explicit axis
            ((2, 3, 10), -1),  # 3D, last axis
            ((2, 10, 3), 1),   # 3D, middle axis
            ((2, 10, 3), -2),  # 3D, middle axis (negative)
            ((4, 5, 6, 10), -1),  # 4D, last axis
            ((4, 5, 10, 6), 2),   # 4D, third axis
            ((4, 10, 5, 6), 1),   # 4D, second axis
        ]
    )
    def test_axis_functionality(self, input_shape: tuple, axis: int) -> None:
        """Test that axis parameter works correctly for various shapes."""
        layer = RoutingProbabilitiesLayer(axis=axis)
        inputs = tf.random.normal(input_shape)
        output = layer(inputs)

        # Output shape should match input except at the specified axis
        assert output.shape == input_shape

        # Verify normalization along the correct axis
        normalized_axis = axis if axis >= 0 else len(input_shape) + axis
        sums = tf.reduce_sum(output, axis=normalized_axis).numpy()
        assert np.allclose(sums, 1.0, atol=1e-6), \
            f"Not normalized along axis {axis}"

    def test_negative_axis_normalization(self) -> None:
        """``axis=-2`` on a rank-3 input routes along axis 1, like ``axis=1``."""
        inputs = tf.random.normal([2, 10, 5])
        negative = RoutingProbabilitiesLayer(output_dim=8, axis=-2)
        positive = RoutingProbabilitiesLayer(output_dim=8, axis=1)
        out_negative = negative(inputs)
        out_positive = positive(inputs)

        # The deterministic kernel is a pure function of the shape, so the two
        # layers carry the same weights and must agree element by element.
        assert out_negative.shape == (2, 8, 5)
        np.testing.assert_array_equal(out_negative.numpy(), out_positive.numpy())

    @pytest.mark.parametrize(
        "input_shape, axis, output_dim",
        [
            ((4, 15), 1, 10),        # 2D
            ((2, 3, 15), 2, 10),     # 3D, last axis
            ((2, 15, 3), 1, 10),     # 3D, middle axis
            ((4, 5, 15, 6), 2, 10),  # 4D, third axis
        ]
    )
    def test_axis_with_explicit_output_dim(
            self,
            input_shape: tuple,
            axis: int,
            output_dim: int
    ) -> None:
        """Test axis functionality with explicit output_dim."""
        layer = RoutingProbabilitiesLayer(output_dim=output_dim, axis=axis)
        inputs = tf.random.normal(input_shape)
        output = layer(inputs)

        # Build expected output shape
        expected_shape = list(input_shape)
        normalized_axis = axis if axis >= 0 else len(input_shape) + axis
        expected_shape[normalized_axis] = output_dim

        assert output.shape == tuple(expected_shape)

        # Verify normalization
        sums = tf.reduce_sum(output, axis=normalized_axis).numpy()
        assert np.allclose(sums, 1.0, atol=1e-6)

    def test_3d_input_axis_last(self) -> None:
        """Test 3D input with routing on last axis."""
        batch, seq_len, features = 4, 8, 10
        layer = RoutingProbabilitiesLayer(output_dim=5, axis=-1)

        inputs = tf.random.normal([batch, seq_len, features])
        output = layer(inputs)

        assert output.shape == (batch, seq_len, 5)

        # Check normalization for each position in sequence
        for i in range(seq_len):
            sums = tf.reduce_sum(output[:, i, :], axis=-1).numpy()
            assert np.allclose(sums, 1.0, atol=1e-6)

    def test_3d_input_axis_middle(self) -> None:
        """Test 3D input with routing on middle axis."""
        batch, classes, features = 4, 10, 8
        layer = RoutingProbabilitiesLayer(output_dim=5, axis=1)

        inputs = tf.random.normal([batch, classes, features])
        output = layer(inputs)

        assert output.shape == (batch, 5, features)

        # Check normalization along axis 1
        sums = tf.reduce_sum(output, axis=1).numpy()
        assert np.allclose(sums, 1.0, atol=1e-6)

    def test_4d_input_various_axes(self) -> None:
        """Test 4D input with routing on various axes."""
        # output_dim=3 -> num_decisions=2; the smallest dim in ``shape`` is
        # 2 (axis 0), which equals num_decisions and is the minimum the
        # cosine-basis rank check accepts.
        shape = (2, 3, 4, 10)
        output_dim = 3

        for axis in range(-4, 4):
            layer = RoutingProbabilitiesLayer(output_dim=output_dim, axis=axis)
            inputs = tf.random.normal(shape)
            output = layer(inputs)

            # Calculate expected shape
            expected_shape = list(shape)
            normalized_axis = axis if axis >= 0 else len(shape) + axis
            expected_shape[normalized_axis] = output_dim

            assert output.shape == tuple(expected_shape), \
                f"Failed for axis {axis}"

            # Verify normalization
            sums = tf.reduce_sum(output, axis=normalized_axis).numpy()
            assert np.allclose(sums, 1.0, atol=1e-6), \
                f"Not normalized for axis {axis}"

    def test_axis_consistency_across_calls(self) -> None:
        """Test that the same axis produces consistent results."""
        layer = RoutingProbabilitiesLayer(output_dim=8, axis=1)
        inputs = tf.constant([
            [[1.0, 2.0, 3.0, 4.0, 5.0] for _ in range(10)]
            for _ in range(2)
        ])

        output_1 = layer(inputs)
        output_2 = layer(inputs)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output_1),
            keras.ops.convert_to_numpy(output_2),
            rtol=1e-6, atol=1e-6,
            err_msg="Outputs should be consistent across calls"
        )

    def test_different_axes_produce_different_outputs(self) -> None:
        """Test that using different axes produces different outputs."""
        inputs = tf.random.normal([2, 10, 10])

        layer_axis_1 = RoutingProbabilitiesLayer(output_dim=8, axis=1)
        layer_axis_2 = RoutingProbabilitiesLayer(output_dim=8, axis=2)

        output_axis_1 = layer_axis_1(inputs)  # Shape: (2, 8, 10)
        output_axis_2 = layer_axis_2(inputs)  # Shape: (2, 10, 8)

        # Shapes should be different
        assert output_axis_1.shape != output_axis_2.shape
        assert output_axis_1.shape == (2, 8, 10)
        assert output_axis_2.shape == (2, 10, 8)

    def test_sequence_classification_use_case(self) -> None:
        """Test typical sequence classification use case."""
        # Simulate: (batch, sequence_length, features) -> (batch, sequence_length, classes)
        batch_size, seq_len, feature_dim = 8, 16, 32
        num_classes = 10

        inputs = keras.Input(shape=(seq_len, feature_dim))
        x = keras.layers.Dense(64, activation='relu')(inputs)
        # Apply routing to get probabilities for each position in sequence
        outputs = RoutingProbabilitiesLayer(output_dim=num_classes, axis=-1)(x)

        model = keras.Model(inputs=inputs, outputs=outputs)

        test_input = tf.random.normal([batch_size, seq_len, feature_dim])
        predictions = model(test_input)

        assert predictions.shape == (batch_size, seq_len, num_classes)

        # Each position should have valid probability distribution
        for b in range(batch_size):
            for s in range(seq_len):
                probs = predictions[b, s, :].numpy()
                assert np.allclose(np.sum(probs), 1.0, atol=1e-6)
                assert np.all(probs > 0) and np.all(probs <= 1.0)

    def test_image_feature_map_use_case(self) -> None:
        """Test using routing on image feature maps."""
        # Simulate: (batch, height, width, channels) -> (batch, height, width, classes)
        batch, h, w, channels = 4, 8, 8, 64
        num_classes = 10

        inputs = keras.Input(shape=(h, w, channels))
        # Apply routing along channel dimension
        outputs = RoutingProbabilitiesLayer(output_dim=num_classes, axis=-1)(inputs)

        model = keras.Model(inputs=inputs, outputs=outputs)

        test_input = tf.random.normal([batch, h, w, channels])
        predictions = model(test_input)

        assert predictions.shape == (batch, h, w, num_classes)

        # Each spatial location should have valid probability distribution
        sums = tf.reduce_sum(predictions, axis=-1).numpy()
        assert np.allclose(sums, 1.0, atol=1e-6)


# ==============================================================================
# Mixed-precision (fp16/bf16) regression tests — B-1 / B-2 / D-005
# ==============================================================================


class TestRoutingProbabilitiesMixedPrecision:
    """
    Mixed-precision regression suite.

    Targets findings B-1 (fp16 underflow before fp32 cast) and B-2 (fp16 final
    output cast) plus the D-005 conditional cast scoped to ``float16`` only.

    Under ``mixed_float16`` the leaf probabilities of a deep tree fall below
    the smallest fp16 normal (~6.1e-5), and the exp of a log probability below
    about -17 is exactly zero in fp16. The tree therefore runs at float32 and
    the output is returned as float32, so the sum-to-one invariant survives:
    individual leaf probabilities at vocab~50K (~1.5e-5) would otherwise round
    to subnormals or 0 although the fp32 computation is a valid distribution.
    """

    @pytest.fixture(autouse=True)
    def _restore_global_policy(self):
        """Ensure each test restores the global policy on teardown."""
        original = keras.mixed_precision.global_policy().name
        try:
            yield
        finally:
            keras.mixed_precision.set_global_policy("float32")
            # Sanity: restore to whatever was active before, in case some other
            # test/fixture had set a non-default policy.
            if original != keras.mixed_precision.global_policy().name:
                keras.mixed_precision.set_global_policy(original)

    def test_fp16_deterministic_deep_tree_no_underflow(self) -> None:
        """
        Deterministic mode at vocab=65536 (deepest tree, num_decisions=16) under
        mixed_float16 with very-negative logits.

        Every leaf must remain strictly positive when summed in fp32 and the
        distribution must sum to one within tolerance. No NaN/Inf allowed.
        Output dtype must be fp32 (D-005: fp16 input → fp32 output override).
        """
        keras.mixed_precision.set_global_policy("mixed_float16")

        vocab = 65536
        feat = 32
        layer = RoutingProbabilitiesLayer(output_dim=vocab, mode="deterministic")

        # Deepest tree (d = 16). Use fp16 input directly (typical under mixed_float16 a Dense above
        # would already be producing fp16). Build with a Keras Input to exercise
        # the auto-cast path the same way real models do.
        inp = keras.Input(shape=(feat,), dtype="float16")
        out = layer(inp)
        assert out.dtype == "float32", (
            f"Under fp16 input, output must remain fp32 (D-005); got {out.dtype}"
        )

        model = keras.Model(inputs=inp, outputs=out)
        x = tf.fill((2, feat), tf.constant(-50.0, dtype=tf.float16))
        y = model(x).numpy()

        assert not np.any(np.isnan(y)), "fp16 path produced NaN"
        assert not np.any(np.isinf(y)), "fp16 path produced Inf"
        assert np.all(y >= 0.0), "negative probability in fp16 path"
        sums = y.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-5)
        # B-1/B-2 regression: what we forbid is "all zeros + NaN sum".
        assert np.all(sums > 0.0)

    def test_fp16_trainable_large_vocab_sum_to_one(self) -> None:
        """
        Trainable mode at vocab=50261 padded=65536 (real LM scale) under
        mixed_float16 with ones input.

        Every leaf probability ~ 1/50261 ~ 2e-5 < smallest fp16 normal.
        Without the fp32 sigmoid path AND without the D-005 output override,
        either the inner accumulation underflows or the final cast clobbers
        each leaf to zero.

        Must produce sum-to-one within tolerance, no NaN, fp32 output.
        """
        keras.mixed_precision.set_global_policy("mixed_float16")

        vocab = 50261
        feat = 64
        layer = RoutingProbabilitiesLayer(
            output_dim=vocab, mode="trainable", use_bias=True
        )

        inp = keras.Input(shape=(feat,), dtype="float16")
        out = layer(inp)
        assert out.dtype == "float32", (
            f"Under fp16 input, output must remain fp32 (D-005); got {out.dtype}"
        )

        model = keras.Model(inputs=inp, outputs=out)
        x = tf.ones((2, feat), dtype=tf.float16)
        y = model(x).numpy()

        assert not np.any(np.isnan(y)), "fp16 trainable path produced NaN"
        assert not np.any(np.isinf(y)), "fp16 trainable path produced Inf"
        assert np.all(y >= 0.0)
        sums = y.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-5)
        # No row should be all-zero (the symptom of B-2 fp16 cast clobbering).
        assert np.all(sums > 0.5), (
            "leaf masses underflowed: sum collapsed below 0.5 — "
            "B-1/B-2 regression"
        )

    def test_bf16_output_dtype_matches_input(self) -> None:
        """
        bf16 has fp32-like range, so the D-005 override is scoped to fp16 only.
        Under mixed_bfloat16 the output dtype must match the input dtype (bf16),
        and the distribution must still be valid.
        """
        keras.mixed_precision.set_global_policy("mixed_bfloat16")

        vocab = 8
        feat = 4
        layer = RoutingProbabilitiesLayer(output_dim=vocab, mode="deterministic")
        inp = keras.Input(shape=(feat,), dtype="bfloat16")
        out = layer(inp)
        assert out.dtype == "bfloat16", (
            f"bf16 input must yield bf16 output (D-005 fp16-only override); "
            f"got {out.dtype}"
        )

        model = keras.Model(inputs=inp, outputs=out)
        x = tf.ones((2, feat), dtype=tf.bfloat16)
        y = tf.cast(model(x), tf.float32).numpy()

        assert not np.any(np.isnan(y))
        assert not np.any(np.isinf(y))
        assert np.all(y >= 0.0)
        # bf16 has ~3 decimal digits of precision; relax tolerance accordingly.
        np.testing.assert_allclose(y.sum(axis=-1), 1.0, atol=1e-2)


    def test_log_probs_output_keeps_the_float16_fork(self) -> None:
        """``output="log_probs"`` follows the same float32 fork as ``probs``."""
        keras.mixed_precision.set_global_policy("mixed_float16")
        layer = RoutingProbabilitiesLayer(output_dim=10, output="log_probs")
        inp = keras.Input(shape=(16,), dtype="float16")
        out = layer(inp)
        assert out.dtype == "float32"
        y = keras.Model(inp, out)(tf.ones((2, 16), dtype=tf.float16)).numpy()
        assert y.dtype == np.float32 and np.all(np.isfinite(y))
        np.testing.assert_allclose(np.exp(y).sum(axis=-1), 1.0, atol=1e-5)


# ==============================================================================
# compute_output_shape rank-mismatch regression — B-3
# ==============================================================================


class TestComputeOutputShapeRankMismatch:
    """B-3: compute_output_shape must always recompute the normalized axis.

    Pre-fix, the layer cached the normalized axis at build() time. When
    a caller later invoked ``compute_output_shape`` with a different-rank
    shape (common in wrapper layers / outer model graphs), the cached axis
    pointed at the wrong dimension and the returned shape was wrong.
    """

    def test_axis_neg_one_after_build_with_different_rank(self) -> None:
        """Build with rank-2; query rank-3 with axis=-1."""
        layer = RoutingProbabilitiesLayer(output_dim=16, axis=-1)
        layer.build((None, 16))
        # Query with a different-rank shape; axis=-1 must resolve to dim 2.
        out_shape = layer.compute_output_shape((None, 8, 16))
        assert out_shape == (None, 8, 16)

    def test_axis_neg_one_after_build_with_higher_rank(self) -> None:
        """Build with rank-2; query rank-4."""
        layer = RoutingProbabilitiesLayer(output_dim=10, axis=-1)
        layer.build((None, 64))
        out_shape = layer.compute_output_shape((None, 4, 5, 64))
        # axis=-1 resolves to index 3 of rank 4; output_dim replaces it.
        assert out_shape == (None, 4, 5, 10)

    def test_positive_axis_consistent_across_ranks(self) -> None:
        """Build with rank-3 axis=1; query rank-3 again — axis stable."""
        layer = RoutingProbabilitiesLayer(output_dim=4, axis=1)
        layer.build((None, 4, 8))
        out_shape = layer.compute_output_shape((None, 4, 8))
        assert out_shape == (None, 4, 8)


# ==============================================================================
# Validation regression — H-2
# ==============================================================================


class TestOutputDimValidation:
    """H-2: ``isinstance(True, int)`` is True; ensure bool is rejected."""

    def test_output_dim_true_rejected_trainable(self) -> None:
        with pytest.raises(ValueError, match="output_dim"):
            RoutingProbabilitiesLayer(output_dim=True, mode="trainable")

    def test_output_dim_false_rejected_trainable(self) -> None:
        with pytest.raises(ValueError, match="output_dim"):
            RoutingProbabilitiesLayer(output_dim=False, mode="trainable")

    def test_output_dim_true_rejected_deterministic(self) -> None:
        with pytest.raises(ValueError, match="output_dim"):
            RoutingProbabilitiesLayer(output_dim=True, mode="deterministic")




# ---------------------------------------------------------------------
# XLA / graph equivalence (guide rule L-39)
#
# What can differ between eager and `jit_compile=True` for this layer:
#
#   * `moveaxis` / `take` / the two table matmuls must lower under XLA;
#   * a policy-dependent `if inputs.dtype == "float16"` branch (the output fork)
#     that returns float32 instead of the compute dtype is resolved at TRACE
#     time, so a decision that is right in eager and wrong under `tf.function`
#     is invisible to every other test in this file, all of which run eagerly.
#
# TF32 ATTRIBUTION, so the tolerance below is not mistaken for slack. Measured
# on the previous per-level-loop form of this layer, `output_dim=5,
# mode='deterministic'`, one fixed input, `max|eager - xla|` was
#   3.28e-04  GPU, TF32 ON  (the default regime)
#   5.96e-08  GPU, TF32 OFF
#   8.94e-08  CPU
# i.e. the entire gap was TensorFloat-32 in the projection matmul, which eager
# and XLA do not apply identically, not an XLA lowering defect. The log-space
# form adds two more float32 matmuls (the 0/1 tables), which TF32 would round
# too; that GPU figure has not been re-measured (this suite runs on CPU), so
# `1e-03` is kept and the CPU deviation is what the test below measures.
# ---------------------------------------------------------------------

_XLA_ATOL = 1e-03


class TestRoutingProbabilitiesXLAEquivalence:
    """`jit_compile=True` must lower this layer AND agree with eager."""

    @pytest.mark.parametrize(
        "output_dim,mode",
        [
            (8, "trainable"),
            (5, "trainable"),
            (8, "deterministic"),
            (5, "deterministic"),
        ],
    )
    def test_jit_compiled_matches_eager(
        self, output_dim, mode, assert_xla_matches_eager
    ):
        """The log-space tree compiles under XLA and returns the eager answer.

        `output_dim=5` is deliberately NOT a power of two: it is the case where
        `padded_output_dim` (8) exceeds it and the forced-left rows of the
        routing tables are live. A table that was constant-folded wrongly
        changes the output by O(0.1).
        """
        keras.utils.set_random_seed(0)
        x = np.random.default_rng(0).standard_normal((64, 16)).astype("float32")

        layer = RoutingProbabilitiesLayer(output_dim=output_dim, mode=mode)
        assert_xla_matches_eager(
            layer, x, _XLA_ATOL, f"routing[{output_dim},{mode}]"
        )

        # Structural checks under the TRACED graph specifically. These are
        # TF32-insensitive, so they carry the load the tolerance above cannot.
        @tf.function(jit_compile=True)
        def _traced(t):
            return layer(t)

        y = np.asarray(
            keras.ops.convert_to_numpy(
                _traced(keras.ops.convert_to_tensor(x))
            ),
            dtype=np.float64,
        )
        assert y.shape == (64, output_dim), (
            f"XLA returned {y.shape}, expected (64, {output_dim}): the routed "
            f"shape did not survive tracing"
        )
        assert np.all(y >= 0.0), "XLA path produced negative probability mass"
        rowsum_err = float(np.max(np.abs(y.sum(axis=-1) - 1.0)))
        assert rowsum_err < 1e-05, (
            f"max|rowsum-1| is {rowsum_err:.6e} under jit_compile=True; the "
            f"traced tree is no longer a distribution"
        )

    def test_the_float16_output_fork_survives_tracing(
        self, assert_xla_matches_eager, mixed_float16_policy
    ):
        """The D-005 `if inputs.dtype == 'float16'` branch is a TRACE-time decision.

        Under `mixed_float16` this layer deliberately returns **float32** rather
        than the compute dtype, because at a large `output_dim` most leaf masses
        fall below fp16's smallest normal and casting back would flush them to
        zero. That fork is resolved while the graph is being traced; if it were
        ever rewritten as something XLA folds differently, the traced graph would
        silently emit float16 and this arm is the only thing that would notice.

        The input is scaled so the decision logits are a few units wide: some
        leaf probabilities are then below fp16's reach (exp of a log probability
        under about -17 is 0 in half precision) and well inside float32's, so a
        tree that ran in fp16 under tracing would show exact zeros. The
        tolerance is deliberately loose: this arm's claims are the output DTYPE
        and the absence of zeroed leaves, not precision.
        """
        keras.utils.set_random_seed(0)
        x = (
            np.random.default_rng(0).standard_normal((64, 16)) * 3.0
        ).astype("float16")
        assert np.all(np.isfinite(x)), (
            "premise violated: the fp16 INPUT is already non-finite"
        )

        layer = RoutingProbabilitiesLayer(output_dim=8, mode="trainable")
        x_t = keras.ops.convert_to_tensor(x)
        eager = layer(x_t)
        assert keras.backend.standardize_dtype(eager.dtype) == "float32", (
            "premise: the D-005 fp16 fork should already return float32 eagerly"
        )

        @tf.function(jit_compile=True)
        def _traced(t):
            return layer(t)

        traced = _traced(x_t)
        assert keras.backend.standardize_dtype(traced.dtype) == "float32", (
            f"under jit_compile=True the layer returned "
            f"{keras.backend.standardize_dtype(traced.dtype)!r} on a float16 "
            f"input; the D-005 output fork did not survive tracing"
        )

        y = np.asarray(keras.ops.convert_to_numpy(traced), dtype=np.float64)
        # NON-VACUITY PREMISE, from the layer's weights in float64 and none of
        # its code: some leaves must be below fp16's reach (about 6e-8) yet far
        # above float32's smallest normal, or a tree that ran in fp16 could not
        # zero anything and this arm would pass for free.
        truth = path_product_oracle(_decision_logits_numpy(layer, x), 8)
        assert float(truth.min()) < 1e-8 and float(truth.min()) > 1e-30, (
            "premise violated: no leaf lies between float32 and fp16 reach"
        )
        representable = truth > 1e-30
        assert np.all(y[representable] > 0.0), (
            "the traced fp16 path has exactly-zero leaf mass where float32 "
            "has a normal value: the float32 widening inside call() was "
            "constant-folded away"
        )
        assert_xla_matches_eager(layer, x, 1e-01, "routing[fp16-fork]")



# ==============================================================================
# Log-space core (plan-2026-12-09T143156-1f87a838, step 4): gradients, log-prob
# API, an oracle that shares no code with the layer
# ==============================================================================


def _decision_logits_numpy(layer, x):
    """``x @ kernel (+ bias)`` in float64, read from the layer's own weights."""
    z = np.asarray(x, dtype=np.float64) @ np.asarray(
        keras.ops.convert_to_numpy(layer.kernel), dtype=np.float64
    )
    if layer.bias is not None:
        z = z + np.asarray(keras.ops.convert_to_numpy(layer.bias), dtype=np.float64)
    return z


def _trainable_layer_with_weights(output_dim, input_dim, seed, **kwargs):
    """Trainable layer, built, with reproducible random kernel and bias."""
    layer = RoutingProbabilitiesLayer(
        output_dim=output_dim, mode="trainable", **kwargs
    )
    layer.build((None, input_dim))
    rng = np.random.default_rng(seed)
    layer.kernel.assign(
        (rng.standard_normal(layer.kernel.shape) * 0.5).astype("float32")
    )
    layer.bias.assign(
        (rng.standard_normal(layer.bias.shape) * 0.5).astype("float32")
    )
    return layer


def _saturated_layer(bias, **kwargs):
    """Trainable layer whose decisions are exactly ``bias`` for any input."""
    bias = np.asarray(bias, dtype="float32")
    layer = RoutingProbabilitiesLayer(
        output_dim=1 << len(bias), mode="trainable", **kwargs
    )
    layer.build((None, 1))
    layer.kernel.assign(np.zeros((1, len(bias)), dtype="float32"))
    layer.bias.assign(bias)
    return layer


class TestSaturatedDecisionsKeepTheirGradient:
    """B3: the old clip gave an exactly zero gradient past ``|z| > 16.1``."""

    @pytest.mark.parametrize("logit, label", [(20.0, 0), (-20.0, 3)])
    def test_the_gradient_at_a_saturated_wrong_decision_is_not_zero(
            self, logit, label
    ) -> None:
        """Both decisions sit at ``logit`` and the label needs the other way.

        ``loss = -log p[label] = 40`` and ``d loss / d z_k = sigmoid(z_k)`` for
        ``logit = 20`` (and ``-(1 - sigmoid(z_k))`` for ``-20``), magnitude 1.
        The clipped layer returned loss 32.2 and a gradient of exactly 0.0.
        """
        layer = _saturated_layer([logit, logit])
        x = tf.ones((1, 1))
        with tf.GradientTape() as tape:
            probs = layer(x)
            loss = -tf.math.log(probs[:, label])
        grads = tape.gradient(loss, layer.trainable_weights)
        bias_grad = grads[1].numpy()
        np.testing.assert_allclose(np.abs(bias_grad), 1.0, atol=1e-4)
        assert abs(float(loss[0]) - 40.0) < 1e-3

    def test_log_probs_at_d_10_saturated_are_finite_and_exact(self) -> None:
        """``d = 10`` and every logit 20: log p of leaf j is ``-20 * zero_bits(j)``.

        The old layer returned exactly 0.0 for 386 of 1024 leaves. The log
        output keeps every leaf finite, which is what a loss needs.
        """
        layer = _saturated_layer([20.0] * 10, output="log_probs")
        lp = layer(tf.ones((1, 1))).numpy()[0]
        zero_bits = np.array([10 - bin(j).count("1") for j in range(1024)])
        assert np.all(np.isfinite(lp))
        np.testing.assert_allclose(lp, -20.0 * zero_bits, atol=1e-3)

    def test_probs_underflow_only_where_exp_of_the_log_prob_does(self) -> None:
        """``output="probs"`` is ``exp(log_probs)``, so a float32 zero means log p < -87."""
        probs_layer = _saturated_layer([20.0] * 10)
        probs = probs_layer(tf.ones((1, 1))).numpy()[0]
        zero_bits = np.array([10 - bin(j).count("1") for j in range(1024)])
        assert np.all(np.isfinite(probs))
        assert np.all(probs[zero_bits * 20.0 < 80.0] > 0.0)
        assert abs(float(probs.sum()) - 1.0) < 1e-6


class TestLogProbApi:
    """``output``, ``log_prob`` and ``label_log_prob``."""

    @pytest.mark.parametrize("output_dim", [3, 10, 33])
    def test_log_prob_is_the_log_of_the_probabilities(self, output_dim) -> None:
        layer = _trainable_layer_with_weights(output_dim, 16, seed=output_dim)
        x = np.random.default_rng(1).standard_normal((6, 16)).astype("float32")
        probs = layer(x).numpy()
        np.testing.assert_allclose(
            layer.log_prob(x).numpy(), np.log(probs), atol=2e-5, rtol=0.0
        )

    @pytest.mark.parametrize("output_dim", [3, 10, 33])
    def test_the_log_probs_output_equals_log_prob(self, output_dim) -> None:
        layer = _trainable_layer_with_weights(output_dim, 16, seed=output_dim)
        log_layer = RoutingProbabilitiesLayer.from_config(
            {**layer.get_config(), "output": "log_probs"}
        )
        log_layer.build((None, 16))
        log_layer.set_weights(layer.get_weights())
        x = np.random.default_rng(2).standard_normal((6, 16)).astype("float32")
        np.testing.assert_allclose(
            log_layer(x).numpy(), layer.log_prob(x).numpy(), atol=0.0, rtol=0.0
        )

    @pytest.mark.parametrize("output_dim", [3, 10, 33])
    def test_label_log_prob_is_the_log_prob_of_the_label(self, output_dim) -> None:
        layer = _trainable_layer_with_weights(output_dim, 16, seed=output_dim)
        x = np.random.default_rng(3).standard_normal((9, 16)).astype("float32")
        labels = np.arange(9) % output_dim
        full = layer.log_prob(x).numpy()
        picked = layer.label_log_prob(x, labels).numpy()
        np.testing.assert_allclose(
            picked, full[np.arange(9), labels], atol=1e-5, rtol=0.0
        )

    def test_label_log_prob_on_a_rank_3_input_with_a_non_last_axis(self) -> None:
        layer = RoutingProbabilitiesLayer(output_dim=10, axis=1)
        x = np.random.default_rng(4).standard_normal((2, 12, 3)).astype("float32")
        labels = np.array([[0, 9, 4], [7, 7, 1]])
        full = layer.log_prob(x).numpy()
        assert full.shape == (2, 10, 3)
        picked = layer.label_log_prob(x, labels).numpy()
        assert picked.shape == (2, 3)
        expected = np.take_along_axis(full, labels[:, None, :], axis=1)[:, 0, :]
        np.testing.assert_allclose(picked, expected, atol=1e-5, rtol=0.0)

    def test_label_log_prob_gradient_matches_the_full_path(self) -> None:
        layer = _trainable_layer_with_weights(10, 16, seed=5)
        x = tf.constant(
            np.random.default_rng(5).standard_normal((4, 16)).astype("float32")
        )
        labels = tf.constant([0, 3, 9, 5])
        with tf.GradientTape() as tape:
            loss = -tf.reduce_sum(layer.label_log_prob(x, labels))
        fast = tape.gradient(loss, layer.trainable_weights)
        with tf.GradientTape() as tape:
            full = layer.log_prob(x)
            loss = -tf.reduce_sum(tf.gather(full, labels, batch_dims=1))
        slow = tape.gradient(loss, layer.trainable_weights)
        for a, b in zip(fast, slow):
            np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-5, rtol=0.0)

    def test_label_log_prob_at_a_large_output_dim(self) -> None:
        layer = RoutingProbabilitiesLayer(output_dim=65536, mode="trainable")
        x = np.random.default_rng(6).standard_normal((4, 32)).astype("float32")
        labels = np.array([0, 1, 40000, 65535])
        full = layer.log_prob(x).numpy()
        np.testing.assert_allclose(
            layer.label_log_prob(x, labels).numpy(),
            full[np.arange(4), labels],
            atol=1e-4,
            rtol=0.0,
        )

    def test_label_log_prob_rejects_labels_of_the_wrong_shape(self) -> None:
        layer = RoutingProbabilitiesLayer(output_dim=10)
        x = np.zeros((4, 16), dtype="float32")
        with pytest.raises(ValueError, match="labels"):
            layer.label_log_prob(x, np.zeros((3,), dtype="int32"))

    def test_an_unknown_output_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="'output' must be one of"):
            RoutingProbabilitiesLayer(output_dim=10, output="logits")

    def test_output_survives_a_config_round_trip(self) -> None:
        layer = RoutingProbabilitiesLayer(output_dim=10, output="log_probs")
        assert layer.get_config()["output"] == "log_probs"
        assert RoutingProbabilitiesLayer.from_config(layer.get_config()).output_mode == "log_probs"

    def test_the_clip_and_the_renormalization_are_gone(self) -> None:
        """D-002: ``epsilon`` and ``normalize`` are removed outright, not no-ops."""
        for kwarg in ({"epsilon": 1e-7}, {"normalize": True}):
            with pytest.raises((TypeError, ValueError)):
                RoutingProbabilitiesLayer(output_dim=10, **kwarg)
        config = RoutingProbabilitiesLayer(output_dim=10).get_config()
        assert "epsilon" not in config and "normalize" not in config


class TestForwardMatchesAnIndependentOracle:
    """The tables and the two matmuls compute the tree's path products."""

    @pytest.mark.parametrize("mode", ["deterministic", "trainable"])
    @pytest.mark.parametrize("output_dim", [2, 3, 8, 10, 16, 33, 1000])
    def test_leaf_probabilities_equal_the_path_product(self, mode, output_dim) -> None:
        depth = (1 << (output_dim - 1).bit_length()).bit_length() - 1
        input_dim = max(2 * depth, 16) + 3
        if mode == "trainable":
            layer = _trainable_layer_with_weights(output_dim, input_dim, seed=output_dim)
        else:
            layer = RoutingProbabilitiesLayer(output_dim=output_dim, mode=mode)
        x = np.random.default_rng(output_dim).standard_normal((5, input_dim)).astype("float32")
        y = layer(x).numpy().astype(np.float64)
        expected = path_product_oracle(_decision_logits_numpy(layer, x), output_dim)
        assert y.shape == expected.shape
        assert float(np.max(np.abs(y - expected))) < 1e-7

    def test_the_tables_of_an_unbalanced_tree_are_the_hand_derived_ones(self) -> None:
        """N=3, d=2: leaf 2 goes right at level 0 and is forced at level 1."""
        pos, neg = routing_module._routing_tables(3)
        np.testing.assert_array_equal(pos, [[0, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(neg, [[1, 1, 0], [1, 0, 0]])
        assert pos.dtype == np.float32 and neg.dtype == np.float32


class TestCachedArraysAreReadOnly:
    """Routing bug 10: a cached array shared by every layer must not be writable."""

    def test_the_routing_tables_are_read_only(self) -> None:
        for table in routing_module._routing_tables(10):
            assert not table.flags.writeable
            with pytest.raises(ValueError):
                table[0, 0] = 5.0

    def test_the_cosine_basis_is_read_only(self) -> None:
        basis = routing_module._cached_cosine_basis(16, 4)
        assert not basis.flags.writeable
        with pytest.raises(ValueError):
            basis[0, 0] = 5.0


class TestConstructionLogsOnlyWhatMatters:
    """Routing bug 9: the deterministic-mode warning fired on every construction."""

    def test_default_construction_logs_no_warning(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="dl"):
            RoutingProbabilitiesLayer()
            RoutingProbabilitiesLayer(output_dim=10, mode="deterministic")
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_a_reload_logs_no_warning(self, caplog) -> None:
        config = RoutingProbabilitiesLayer(output_dim=10).get_config()
        with caplog.at_level(logging.WARNING, logger="dl"):
            RoutingProbabilitiesLayer.from_config(config)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_a_trainable_only_kwarg_in_deterministic_mode_is_named(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="dl"):
            RoutingProbabilitiesLayer(
                output_dim=10, kernel_regularizer=keras.regularizers.L2(1e-3)
            )
        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(messages) == 1 and "kernel_regularizer" in messages[0]


class TestSymbolicCall:
    """Routing bug 1: ``compute_output_spec`` rejected ``training``."""

    def test_a_keras_input_called_with_training(self) -> None:
        out = RoutingProbabilitiesLayer(output_dim=10)(keras.Input((16,)), training=False)
        assert tuple(out.shape) == (None, 10)

    def test_compute_output_spec_accepts_training_and_extra_keywords(self) -> None:
        layer = RoutingProbabilitiesLayer(output_dim=10)
        spec = layer.compute_output_spec(keras.Input((16,)), training=True, mask=None)
        assert tuple(spec.shape) == (None, 10)


# ==============================================================================
# Step 5: tree-dtype input path, mask, balanced bias, logit scale
# ==============================================================================


def _float32_reference(layer_kwargs, x_float32, weights=None):
    """Output of the same layer under the float32 policy, as a numpy array.

    ``weights``: optional ``set_weights`` list so a trainable layer shares the
    weights of the layer under test. The global policy must be float32 here.
    """
    layer = RoutingProbabilitiesLayer(**layer_kwargs)
    layer.build((None, x_float32.shape[-1]))
    if weights is not None:
        layer.set_weights(weights)
    return keras.ops.convert_to_numpy(layer(x_float32)).astype("float64")


class TestTheInputPathRunsInTheTreeDtype:
    """Routing bug 2: normalization and the projection ran in fp16 under ``mixed_float16``."""

    def test_a_zero_row_with_l2_gives_a_finite_uniform_output(
            self, mixed_float16_policy) -> None:
        """RED before: ``np.float16(1e-12) == 0``, so ``rsqrt(0) * 0`` is NaN."""
        layer = RoutingProbabilitiesLayer(output_dim=8, input_normalization="l2")
        y = keras.ops.convert_to_numpy(
            layer(np.zeros((2, 16), dtype="float16"))
        ).astype("float64")
        assert np.all(np.isfinite(y))
        np.testing.assert_allclose(y, 1.0 / 8, rtol=0, atol=1e-7)

    @pytest.mark.parametrize("norm", ["l2", "rms"])
    def test_a_large_norm_row_is_normalized_not_saturated(
            self, norm, mixed_float16_policy) -> None:
        """RED before for ``l2``: ``sum(x**2)`` overflowed fp16 at norm 317 and the row came out uniform."""
        rng = np.random.default_rng(3)
        x = rng.standard_normal((3, 16)).astype("float32")
        x = (x / np.linalg.norm(x, axis=-1, keepdims=True) * 317.0).astype("float16")
        kwargs = dict(output_dim=8, input_normalization=norm)
        layer = RoutingProbabilitiesLayer(**kwargs)
        y = keras.ops.convert_to_numpy(layer(x)).astype("float64")

        keras.mixed_precision.set_global_policy("float32")
        expected = _float32_reference(kwargs, x.astype("float32"))
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-6)
        # Not the uniform row the overflow produced.
        assert np.ptp(y, axis=-1).min() > 1e-3

    def test_the_trainable_projection_matches_float32_under_mixed_float16(
            self, mixed_float16_policy) -> None:
        """RED before: the kernel was autocast to fp16 and the matmul ran in fp16."""
        rng = np.random.default_rng(5)
        x = rng.standard_normal((4, 24)).astype("float16")
        kwargs = dict(output_dim=10, mode="trainable", use_bias=True)
        layer = RoutingProbabilitiesLayer(**kwargs)
        layer.build((None, 24))
        layer.set_weights([
            rng.standard_normal(layer.kernel.shape).astype("float32"),
            rng.standard_normal(layer.bias.shape).astype("float32"),
        ])
        assert layer.kernel.dtype == "float32" and layer.bias.dtype == "float32"
        weights = layer.get_weights()
        y = keras.ops.convert_to_numpy(layer(x)).astype("float64")

        keras.mixed_precision.set_global_policy("float32")
        expected = _float32_reference(kwargs, x.astype("float32"), weights)
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-6)

    def test_a_mixed_float16_model_round_trips_through_a_keras_file(
            self, mixed_float16_policy, tmp_path) -> None:
        """The weights are ``autocast=False``; a saved and reloaded model gives the same output."""
        rng = np.random.default_rng(9)
        x = rng.standard_normal((4, 24)).astype("float16")
        inp = keras.Input((24,), dtype="float16")
        out = RoutingProbabilitiesLayer(
            output_dim=10, mode="trainable", logit_scale=1.5,
            trainable_logit_scale=True,
        )(inp)
        model = keras.Model(inp, out)
        expected = keras.ops.convert_to_numpy(model(x))
        path = str(tmp_path / "routing_mixed.keras")
        model.save(path)
        reloaded = keras.models.load_model(path)
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(reloaded(x)), expected)
        layer = reloaded.layers[-1]
        assert [w.dtype for w in layer.weights] == ["float32"] * len(layer.weights)
        assert layer.dtype_policy.name == "mixed_float16"


class TestComputeMask:
    """Routing bug 7: a mask over the routed axis was propagated to an output with a new extent there."""

    def test_masking_then_a_routed_axis_inside_the_mask_carries_no_mask(self) -> None:
        """RED before: the output (None, 8, 4) carried the (None, 6) mask."""
        inp = keras.Input((6, 4))
        masked = keras.layers.Masking()(inp)
        out = RoutingProbabilitiesLayer(output_dim=8, axis=1)(masked)
        assert tuple(out.shape) == (None, 8, 4)
        assert getattr(out, "_keras_mask", None) is None

    def test_the_eager_path_drops_the_mask_too(self) -> None:
        x = np.ones((2, 6, 4), dtype="float32")
        x[:, 3] = 0.0
        masked = keras.layers.Masking()(x)
        assert masked._keras_mask is not None
        out = RoutingProbabilitiesLayer(output_dim=8, axis=1)(masked)
        assert getattr(out, "_keras_mask", None) is None

    @pytest.mark.parametrize("axis", [-1, 2])
    def test_a_routed_axis_outside_the_mask_keeps_the_mask(self, axis) -> None:
        """Positive control: the routed axis is the feature axis, the mask is (batch, time)."""
        inp = keras.Input((6, 16))
        masked = keras.layers.Masking()(inp)
        out = RoutingProbabilitiesLayer(output_dim=8, axis=axis)(masked)
        mask = getattr(out, "_keras_mask", None)
        assert mask is not None and tuple(mask.shape) == (None, 6)

    def test_no_mask_in_no_mask_out(self) -> None:
        layer = RoutingProbabilitiesLayer(output_dim=8, axis=1)
        assert layer.compute_mask(keras.Input((6, 4)), None) is None


class TestBalancedBias:
    """Improvement c: ``bias_initializer="balanced"`` removes the prior skew of an unbalanced tree."""

    @pytest.mark.parametrize("output_dim", [10, 33])
    def test_cross_entropy_on_uniform_labels_is_ln_n(self, output_dim) -> None:
        d = (output_dim - 1).bit_length()
        layer = RoutingProbabilitiesLayer(
            output_dim=output_dim, mode="trainable", bias_initializer="balanced",
            kernel_initializer="zeros",
        )
        layer.build((None, 3))
        log_p = keras.ops.convert_to_numpy(layer.log_prob(np.zeros((1, 3), "float32")))
        assert log_p.shape == (1, output_dim) and d == layer.num_decisions
        np.testing.assert_allclose(-log_p.mean(), np.log(output_dim), rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(layer(np.zeros((1, 3), "float32"))),
            1.0 / output_dim, rtol=0, atol=1e-6,
        )

    @pytest.mark.parametrize("output_dim, skew", [(10, 2.495), (33, 4.054)])
    def test_the_documented_unbalanced_prior_skew_numbers(self, output_dim, skew) -> None:
        """The docstring's numbers: zero logits, uniform labels, cross-entropy against ``ln N``."""
        layer = RoutingProbabilitiesLayer(
            output_dim=output_dim, mode="trainable", kernel_initializer="zeros",
        )
        layer.build((None, 3))
        log_p = keras.ops.convert_to_numpy(layer.log_prob(np.zeros((1, 3), "float32")))
        assert round(float(-log_p.mean()), 3) == skew
        assert skew > np.log(output_dim) + 0.19

    def test_the_bias_values_are_the_logit_of_the_live_right_fraction(self) -> None:
        """N=10: level 0 has 2 right leaves of 10 (logit 0.2 = -ln 4), every other level is even."""
        layer = RoutingProbabilitiesLayer(
            output_dim=10, mode="trainable", bias_initializer="balanced")
        layer.build((None, 3))
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(layer.bias),
            [-np.log(4.0), 0.0, 0.0, 0.0], rtol=0, atol=1e-6,
        )

    def test_it_is_a_moment_match_not_a_promise_of_uniformity(self) -> None:
        """N=7 measured: 1.9804 (zeros) -> 1.9599 (balanced) against ``ln 7 = 1.9459``."""
        ce = {}
        for init in ("zeros", "balanced"):
            layer = RoutingProbabilitiesLayer(
                output_dim=7, mode="trainable", bias_initializer=init,
                kernel_initializer="zeros")
            layer.build((None, 3))
            log_p = keras.ops.convert_to_numpy(layer.log_prob(np.zeros((1, 3), "float32")))
            ce[init] = float(-log_p.mean())
        assert round(ce["zeros"], 4) == 1.9804 and round(ce["balanced"], 4) == 1.9599
        assert np.log(7) + 1e-3 < ce["balanced"] < ce["zeros"]

    def test_it_round_trips_through_the_config_and_a_keras_file(self, tmp_path) -> None:
        layer = RoutingProbabilitiesLayer(
            output_dim=10, mode="trainable", bias_initializer="balanced")
        assert layer.get_config()["bias_initializer"] == "balanced"
        clone = RoutingProbabilitiesLayer.from_config(layer.get_config())
        assert clone.get_config()["bias_initializer"] == "balanced"
        inp = keras.Input((8,))
        model = keras.Model(inp, layer(inp))
        path = str(tmp_path / "balanced.keras")
        model.save(path)
        x = np.random.default_rng(0).standard_normal((3, 8)).astype("float32")
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(keras.models.load_model(path)(x)),
            keras.ops.convert_to_numpy(model(x)),
        )

    def test_use_bias_false_makes_it_a_no_op(self) -> None:
        layer = RoutingProbabilitiesLayer(
            output_dim=10, mode="trainable", bias_initializer="balanced", use_bias=False)
        layer.build((None, 3))
        assert layer.bias is None

    def test_deterministic_mode_names_it_as_ignored(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="dl"):
            RoutingProbabilitiesLayer(output_dim=10, bias_initializer="balanced")
        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(messages) == 1 and "bias_initializer" in messages[0]

    def test_an_unknown_initializer_name_still_raises(self) -> None:
        with pytest.raises(ValueError):
            RoutingProbabilitiesLayer(
                output_dim=10, mode="trainable", bias_initializer="balancd")


class TestLogitScale:
    """Improvement d: an opt-in scale on the decision logits lifts the ``l2`` confidence ceiling."""

    @staticmethod
    def _top_point(layer, depth):
        """The unit-norm input whose logits are all ``1/sqrt(d)``: the l2 arm's best point."""
        layer.build((None, 32))
        k = keras.ops.convert_to_numpy(layer.kernel)
        return (k @ np.ones((depth, 1), "float32") / np.sqrt(depth)).T.astype("float32")

    def test_the_documented_l2_ceiling_numbers(self) -> None:
        """Max class probability is ``sigmoid(1/sqrt(d))**d``: N=16 gives 0.150, N=1024 gives 0.0042."""
        for output_dim, depth, ceiling in ((16, 4, 0.150), (1024, 10, 0.0042)):
            layer = RoutingProbabilitiesLayer(output_dim=output_dim, input_normalization="l2")
            x = self._top_point(layer, depth)
            y = keras.ops.convert_to_numpy(layer(x))
            assert abs(float(y.max()) - ceiling) < 5e-4
            assert y.argmax() == output_dim - 1
            np.testing.assert_allclose(
                y.max(), (1.0 / (1.0 + np.exp(-1.0 / np.sqrt(depth)))) ** depth,
                rtol=1e-5, atol=0)
        # The best cross-entropy the head can reach on N=1024: 5.47 against ln N = 6.93.
        assert round(-np.log((1.0 / (1.0 + np.exp(-1.0 / np.sqrt(10)))) ** 10), 2) == 5.47
        assert round(float(np.log(1024)), 2) == 6.93

    def test_a_logit_scale_lifts_the_ceiling(self) -> None:
        default = RoutingProbabilitiesLayer(output_dim=16, input_normalization="l2")
        scaled = RoutingProbabilitiesLayer(
            output_dim=16, input_normalization="l2", logit_scale=8.0)
        x = self._top_point(default, 4)
        y_default = keras.ops.convert_to_numpy(default(x)).max()
        scaled.build((None, 32))
        y_scaled = keras.ops.convert_to_numpy(scaled(x)).max()
        assert y_default < 0.16 and y_scaled > 0.9

    def test_the_scale_multiplies_the_decision_logits(self) -> None:
        kwargs = dict(output_dim=8, mode="trainable", kernel_initializer="glorot_uniform")
        base = RoutingProbabilitiesLayer(**kwargs)
        base.build((None, 12))
        scaled = RoutingProbabilitiesLayer(logit_scale=3.0, **kwargs)
        scaled.build((None, 12))
        scaled.set_weights(base.get_weights())
        x = np.random.default_rng(1).standard_normal((4, 12)).astype("float32")
        z = _decision_logits_numpy(base, x)
        expected = np.exp(np.log(path_product_oracle(3.0 * z, 8)))
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(scaled(x)), expected, rtol=0, atol=2e-7)

    def test_default_adds_no_weight_and_no_op(self) -> None:
        layer = RoutingProbabilitiesLayer(output_dim=8, mode="trainable")
        layer.build((None, 12))
        assert [w.name for w in layer.weights] == ["kernel", "bias"]

    def test_a_trainable_scale_is_one_scalar_weight_with_a_gradient(self) -> None:
        layer = RoutingProbabilitiesLayer(
            output_dim=8, mode="trainable", logit_scale=2.5, trainable_logit_scale=True)
        layer.build((None, 12))
        names = [w.name for w in layer.trainable_weights]
        assert names == ["kernel", "bias", "logit_scale"]
        scale = layer.trainable_weights[-1]
        assert tuple(scale.shape) == () and float(keras.ops.convert_to_numpy(scale)) == 2.5
        x = np.random.default_rng(2).standard_normal((4, 12)).astype("float32")
        labels = np.array([0, 3, 5, 7])
        with tf.GradientTape() as tape:
            loss = -keras.ops.mean(layer.label_log_prob(tf.constant(x), labels))
        grad = tape.gradient(loss, scale)
        assert grad is not None and float(grad) != 0.0

    def test_a_trainable_scale_in_deterministic_mode_is_the_only_weight_that_trains(self) -> None:
        layer = RoutingProbabilitiesLayer(
            output_dim=8, logit_scale=2.0, trainable_logit_scale=True)
        layer.build((None, 12))
        assert [w.name for w in layer.trainable_weights] == ["logit_scale"]

    def test_the_config_round_trips_and_a_file_keeps_the_trained_value(self, tmp_path) -> None:
        layer = RoutingProbabilitiesLayer(
            output_dim=10, mode="trainable", logit_scale=2.0, trainable_logit_scale=True)
        config = layer.get_config()
        assert config["logit_scale"] == 2.0 and config["trainable_logit_scale"] is True
        assert RoutingProbabilitiesLayer.from_config(config).get_config() == config
        inp = keras.Input((8,))
        model = keras.Model(inp, layer(inp))
        layer.logit_scale_weight.assign(3.25)
        path = str(tmp_path / "scale.keras")
        model.save(path)
        reloaded = keras.models.load_model(path).layers[-1]
        assert float(keras.ops.convert_to_numpy(reloaded.logit_scale_weight)) == 3.25

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True, "2"])
    def test_a_non_positive_or_non_finite_scale_is_rejected(self, bad) -> None:
        with pytest.raises(ValueError):
            RoutingProbabilitiesLayer(output_dim=8, logit_scale=bad)

    def test_a_non_bool_trainable_flag_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            RoutingProbabilitiesLayer(output_dim=8, trainable_logit_scale="yes")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
