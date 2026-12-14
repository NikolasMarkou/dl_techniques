import pytest
import numpy as np
import tensorflow as tf
import keras
from dl_techniques.layers.activations.exact_activations import exact_gelu
from keras import ops, layers, models, initializers, regularizers
import tempfile
import os
from typing import Any, Dict, Tuple

from dl_techniques.layers.structured_linear.kanvolution import KANvolution


# --- Test Class ---
class TestKANvolution:
    """
    Comprehensive and modern test suite for the KANvolution layer.
    This suite follows modern Keras 3 testing best practices and covers
    all aspects of Kolmogorov-Arnold Network convolution functionality.
    """

    # --- Fixtures for Reusability ---
    @pytest.fixture
    def layer_config(self) -> Dict[str, Any]:
        """Provides a standard configuration for a small, testable layer."""
        return {
            'filters': 16,
            'kernel_size': 3,
            'grid_size': 8,
        }

    @pytest.fixture
    def advanced_config(self) -> Dict[str, Any]:
        """Provides an advanced configuration with all parameters."""
        return {
            'filters': 32,
            'kernel_size': (5, 3),
            'grid_size': 16,
            'strides': (1, 1),  # Fixed: can't have both strides>1 and dilation>1
            'padding': 'valid',
            'dilation_rate': (1, 2),
            'activation': 'gelu',
            'use_bias': True,
            'kernel_regularizer': regularizers.L2(1e-4),
            'bias_regularizer': regularizers.L1(1e-5),
        }

    @pytest.fixture
    def sample_input_small(self) -> tf.Tensor:
        """Provides a small sample input tensor for testing."""
        return tf.random.normal(shape=(2, 16, 16, 4))

    @pytest.fixture
    def sample_input_large(self) -> tf.Tensor:
        """Provides a larger sample input tensor for advanced testing."""
        return tf.random.normal(shape=(4, 32, 32, 8))

    # ===============================================
    # 1. Initialization and Build Tests
    # ===============================================
    def test_initialization_defaults(self, layer_config):
        """Tests layer initialization with default parameters."""
        layer = KANvolution(**layer_config)
        assert not layer.built
        assert layer.filters == 16
        assert layer.kernel_size == (3, 3)
        assert layer.grid_size == 8
        assert layer.strides == (1, 1)
        assert layer.padding == 'same'
        assert layer.dilation_rate == (1, 1)
        # `None` resolves to the linear identity via `activations/common.py`,
        # like every sibling layer (BitLinear, OrthoBlock, RFFKernelLayer).
        assert layer.activation is keras.activations.linear
        assert layer.use_bias is True

    def test_initialization_with_int_kernel_size(self):
        """Tests initialization with integer kernel size."""
        layer = KANvolution(filters=8, kernel_size=5, grid_size=4)
        assert layer.kernel_size == (5, 5)

    def test_initialization_with_tuple_kernel_size(self):
        """Tests initialization with tuple kernel size."""
        layer = KANvolution(filters=8, kernel_size=(3, 5), grid_size=4)
        assert layer.kernel_size == (3, 5)

    def test_initialization_with_int_strides(self):
        """Tests initialization with integer strides."""
        layer = KANvolution(filters=8, kernel_size=3, strides=2)
        assert layer.strides == (2, 2)

    def test_initialization_with_tuple_strides(self):
        """Tests initialization with tuple strides."""
        layer = KANvolution(filters=8, kernel_size=3, strides=(2, 3))
        assert layer.strides == (2, 3)

    def test_initialization_with_advanced_config(self, advanced_config):
        """Tests initialization with all advanced parameters."""
        layer = KANvolution(**advanced_config)
        assert layer.filters == 32
        assert layer.kernel_size == (5, 3)
        assert layer.grid_size == 16
        assert layer.strides == (1, 1)
        assert layer.padding == 'valid'
        assert layer.dilation_rate == (1, 2)
        assert layer.activation is exact_gelu  # D-277: "gelu" resolves to the exact form
        assert layer.kernel_regularizer is not None
        assert layer.bias_regularizer is not None

    def test_build_process(self, layer_config, sample_input_small):
        """Tests that the layer and all its weights are built correctly."""
        layer = KANvolution(**layer_config)
        assert not layer.built

        # Build the layer by calling it
        output = layer(sample_input_small)

        assert layer.built
        assert layer.control_points is not None
        assert layer.w_spline is not None
        assert layer.w_silu is not None
        assert layer.bias is not None  # use_bias=True by default
        assert layer.grid is not None

    def test_weight_shapes_after_build(self, layer_config, sample_input_small):
        """Tests that weights have correct shapes after building."""
        layer = KANvolution(**layer_config)
        layer(sample_input_small)  # Build the layer

        input_channels = sample_input_small.shape[-1]

        # Check control points shape
        expected_control_shape = (layer.filters, input_channels, *layer.kernel_size, layer.grid_size + 1)
        assert layer.control_points.shape == expected_control_shape

        # Check combination weights shapes
        expected_weight_shape = (layer.filters, input_channels, *layer.kernel_size)
        assert layer.w_spline.shape == expected_weight_shape
        assert layer.w_silu.shape == expected_weight_shape

        # Check bias shape
        if layer.use_bias:
            assert layer.bias.shape == (layer.filters,)

        # Check grid shape
        assert layer.grid.shape == (layer.grid_size + 1,)

    def test_build_without_bias(self, sample_input_small):
        """Tests building with use_bias=False."""
        layer = KANvolution(filters=8, kernel_size=3, use_bias=False)
        layer(sample_input_small)

        assert layer.built
        assert layer.bias is None

    # ===============================================
    # 2. Parameter Validation Tests
    # ===============================================
    def test_invalid_filters_raises_error(self):
        """Tests that invalid filters parameter raises ValueError."""
        with pytest.raises(ValueError, match="filters must be a positive integer"):
            KANvolution(filters=0, kernel_size=3)

        with pytest.raises(ValueError, match="filters must be a positive integer"):
            KANvolution(filters=-5, kernel_size=3)

    def test_invalid_grid_size_raises_error(self):
        """Tests that invalid grid_size parameter raises ValueError."""
        with pytest.raises(ValueError, match="grid_size must be"):
            KANvolution(filters=8, kernel_size=3, grid_size=1)

        with pytest.raises(ValueError, match="grid_size must be"):
            KANvolution(filters=8, kernel_size=3, grid_size=0)

    def test_invalid_kernel_size_raises_error(self):
        """Tests that invalid kernel_size parameter raises ValueError."""
        with pytest.raises(ValueError, match="kernel_size must be a positive integer"):
            KANvolution(filters=8, kernel_size=0)

        with pytest.raises(ValueError, match="kernel_size must be a positive integer"):
            KANvolution(filters=8, kernel_size=-3)

        with pytest.raises(ValueError, match="kernel_size must be a positive integer"):
            KANvolution(filters=8, kernel_size=(3, 0))

    def test_invalid_strides_raises_error(self):
        """Tests that invalid strides parameter raises ValueError."""
        with pytest.raises(ValueError, match="strides must be a positive integer"):
            KANvolution(filters=8, kernel_size=3, strides=0)

        with pytest.raises(ValueError, match="strides must be a positive integer"):
            KANvolution(filters=8, kernel_size=3, strides=(2, 0))

    def test_invalid_padding_raises_error(self):
        """Tests that invalid padding parameter raises ValueError."""
        with pytest.raises(ValueError, match="padding must be one of"):
            KANvolution(filters=8, kernel_size=3, padding='invalid')

    def test_invalid_input_shape_during_build(self):
        """Tests that invalid input shape during build raises ValueError."""
        layer = KANvolution(filters=8, kernel_size=3)

        # Test with 3D input (should be 4D)
        with pytest.raises(ValueError, match="Expected 4D input shape"):
            layer.build((None, 16, 8))

        # Test with None channels
        with pytest.raises(ValueError, match="Input channels dimension must be defined"):
            layer.build((None, 16, 16, None))

    # ===============================================
    # 3. Forward Pass Tests
    # ===============================================
    @pytest.mark.parametrize("filters", [8, 16, 32])
    @pytest.mark.parametrize("kernel_size", [3, (3, 5), (5, 3)])
    @pytest.mark.parametrize("grid_size", [4, 8, 16])
    def test_forward_pass_variations(self, filters, kernel_size, grid_size, sample_input_small):
        """Tests forward pass with various parameter combinations."""
        layer = KANvolution(filters=filters, kernel_size=kernel_size, grid_size=grid_size)
        output = layer(sample_input_small, training=False)

        # Check output shape
        expected_batch_size = sample_input_small.shape[0]
        assert output.shape[0] == expected_batch_size
        assert output.shape[-1] == filters
        assert len(output.shape) == 4  # Should remain 4D

        # Check for valid output (no NaN or inf)
        assert not np.any(np.isnan(ops.convert_to_numpy(output)))
        assert not np.any(np.isinf(ops.convert_to_numpy(output)))

    @pytest.mark.parametrize("padding", ['same', 'valid'])
    @pytest.mark.parametrize("strides", [1, 2, (1, 2), (2, 1)])
    def test_forward_pass_padding_strides(self, padding, strides, sample_input_small):
        """Tests forward pass with different padding and stride configurations."""
        layer = KANvolution(filters=16, kernel_size=3, padding=padding, strides=strides)
        output = layer(sample_input_small, training=False)

        assert len(output.shape) == 4
        assert output.shape[0] == sample_input_small.shape[0]
        assert output.shape[-1] == 16
        assert not np.any(np.isnan(ops.convert_to_numpy(output)))

    @pytest.mark.parametrize("activation", [None, 'relu', 'gelu', 'swish'])
    def test_forward_pass_activations(self, activation, sample_input_small):
        """Tests forward pass with different activation functions."""
        layer = KANvolution(filters=8, kernel_size=3, activation=activation)
        output = layer(sample_input_small, training=False)

        assert output.shape == (sample_input_small.shape[0], 16, 16, 8)
        assert not np.any(np.isnan(ops.convert_to_numpy(output)))

        if activation == 'relu':
            # ReLU should produce non-negative outputs
            assert np.all(ops.convert_to_numpy(output) >= 0)

    def test_forward_pass_training_vs_inference(self, layer_config, sample_input_small):
        """Tests that layer behaves consistently in training vs inference mode."""
        layer = KANvolution(**layer_config)

        output_train = layer(sample_input_small, training=True)
        output_infer = layer(sample_input_small, training=False)

        assert output_train.shape == output_infer.shape
        assert not np.any(np.isnan(ops.convert_to_numpy(output_train)))
        assert not np.any(np.isnan(ops.convert_to_numpy(output_infer)))

        # Outputs should be identical for this layer (no dropout)
        np.testing.assert_allclose(
            ops.convert_to_numpy(output_train),
            ops.convert_to_numpy(output_infer),
            rtol=1e-6, atol=1e-6
        )

    # ===============================================
    # 4. Output Shape Computation Tests
    # ===============================================
    @pytest.mark.parametrize("input_shape", [
        (None, 32, 32, 3),
        (4, 64, 64, 16),
        (1, 28, 28, 1),
    ])
    def test_compute_output_shape_same_padding(self, input_shape):
        """Tests output shape computation with 'same' padding."""
        layer = KANvolution(filters=16, kernel_size=3, strides=1, padding='same')
        output_shape = layer.compute_output_shape(input_shape)

        expected_shape = (input_shape[0], input_shape[1], input_shape[2], 16)
        assert output_shape == expected_shape

    @pytest.mark.parametrize("input_shape,strides,expected_height,expected_width", [
        ((None, 32, 32, 3), (2, 2), 16, 16),
        ((4, 64, 64, 16), (2, 1), 32, 64),
        ((1, 28, 28, 1), (1, 2), 28, 14),
    ])
    def test_compute_output_shape_same_padding_with_strides(self, input_shape, strides, expected_height,
                                                            expected_width):
        """Tests output shape computation with 'same' padding and various strides."""
        layer = KANvolution(filters=8, kernel_size=3, strides=strides, padding='same')
        output_shape = layer.compute_output_shape(input_shape)

        expected_shape = (input_shape[0], expected_height, expected_width, 8)
        assert output_shape == expected_shape

    @pytest.mark.parametrize("input_shape,kernel_size,expected_height,expected_width", [
        ((None, 32, 32, 3), 3, 30, 30),
        ((4, 64, 64, 16), 5, 60, 60),
        ((1, 28, 28, 1), (3, 5), 26, 24),
    ])
    def test_compute_output_shape_valid_padding(self, input_shape, kernel_size, expected_height, expected_width):
        """Tests output shape computation with 'valid' padding."""
        layer = KANvolution(filters=12, kernel_size=kernel_size, strides=1, padding='valid')
        output_shape = layer.compute_output_shape(input_shape)

        expected_shape = (input_shape[0], expected_height, expected_width, 12)
        assert output_shape == expected_shape

    def test_compute_output_shape_invalid_input_raises_error(self):
        """Tests that invalid input shape raises ValueError."""
        layer = KANvolution(filters=8, kernel_size=3)

        with pytest.raises(ValueError, match="Expected 4D input shape"):
            layer.compute_output_shape((None, 16, 8))  # 3D instead of 4D

    # ===============================================
    # 5. Serialization Test (The Gold Standard)
    # ===============================================
    def test_full_serialization_cycle_basic(self, layer_config, sample_input_small):
        """Tests full serialization cycle with basic configuration."""
        inputs = layers.Input(shape=sample_input_small.shape[1:])
        outputs = KANvolution(**layer_config)(inputs)
        model = models.Model(inputs, outputs)

        original_prediction = model(sample_input_small, training=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_kanvolution_basic.keras")
            model.save(filepath)

            loaded_model = models.load_model(filepath)
            loaded_prediction = loaded_model(sample_input_small, training=False)

            np.testing.assert_allclose(
                ops.convert_to_numpy(original_prediction),
                ops.convert_to_numpy(loaded_prediction),
                rtol=1e-6, atol=1e-6,
                err_msg="Predictions should match after serialization cycle"
            )

    def test_full_serialization_cycle_advanced(self, advanced_config, sample_input_large):
        """Tests full serialization cycle with advanced configuration."""
        inputs = layers.Input(shape=sample_input_large.shape[1:])
        outputs = KANvolution(**advanced_config)(inputs)
        model = models.Model(inputs, outputs)

        original_prediction = model(sample_input_large, training=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_kanvolution_advanced.keras")
            model.save(filepath)

            loaded_model = models.load_model(filepath)
            loaded_prediction = loaded_model(sample_input_large, training=False)

            np.testing.assert_allclose(
                ops.convert_to_numpy(original_prediction),
                ops.convert_to_numpy(loaded_prediction),
                rtol=1e-6, atol=1e-6,
                err_msg="Predictions should match after serialization cycle"
            )

    def test_serialization_preserves_all_parameters(self, advanced_config):
        """Tests that all parameters are preserved during serialization."""
        original_layer = KANvolution(**advanced_config)
        config = original_layer.get_config()
        reconstructed_layer = KANvolution.from_config(config)

        # Check that all important parameters are preserved
        assert reconstructed_layer.filters == original_layer.filters
        assert reconstructed_layer.kernel_size == original_layer.kernel_size
        assert reconstructed_layer.grid_size == original_layer.grid_size
        assert reconstructed_layer.strides == original_layer.strides
        assert reconstructed_layer.padding == original_layer.padding
        assert reconstructed_layer.dilation_rate == original_layer.dilation_rate
        assert reconstructed_layer.activation == original_layer.activation
        assert reconstructed_layer.use_bias == original_layer.use_bias

    # ===============================================
    # 6. Gradient Flow and Training Tests
    # ===============================================
    def test_gradient_flow(self, layer_config, sample_input_small):
        """Tests gradient flow through the KANvolution layer."""
        layer = KANvolution(**layer_config)
        x_var = tf.Variable(sample_input_small)

        with tf.GradientTape() as tape:
            output = layer(x_var, training=True)
            loss = ops.mean(ops.square(output))

        gradients = tape.gradient(loss, layer.trainable_variables)

        assert len(gradients) > 0, "No gradients were computed."

        # Every trainable weight is in the forward path since D-052 wired the
        # B-spline in; before that, `control_points`' gradient was None here and
        # this comment said so.
        assert all(g is not None for g in gradients), (
            "some trainable weight got no gradient: "
            f"{[v.name for v, g in zip(layer.trainable_variables, gradients) if g is None]}"
        )
        non_none_gradients = [g for g in gradients if g is not None]

        # Check that non-None gradients are not all zeros
        for grad in non_none_gradients:
            grad_numpy = ops.convert_to_numpy(grad)
            assert not np.allclose(grad_numpy, 0), "Gradient should not be all zeros."

    def test_trainable_weights_count(self, layer_config, sample_input_small):
        """Tests that the layer has the expected number of trainable weights."""
        layer = KANvolution(**layer_config)
        layer(sample_input_small)  # Build the layer

        # Expected weights: control_points, w_spline, w_silu, bias (if use_bias)
        expected_count = 4 if layer.use_bias else 3
        assert len(layer.trainable_variables) == expected_count

        # Verify that all weights exist and have correct shapes
        assert layer.control_points is not None
        assert layer.w_spline is not None
        assert layer.w_silu is not None
        if layer.use_bias:
            assert layer.bias is not None

    def test_model_training_loop_integration(self, layer_config):
        """Tests that KANvolution can be used in a standard training loop."""
        model = models.Sequential([
            layers.InputLayer(shape=(28, 28, 1)),
            KANvolution(**layer_config),
            layers.GlobalAveragePooling2D(),
            layers.Dense(10)
        ])

        model.compile(
            optimizer='adam',
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        )

        # Create dummy training data
        x_train = tf.random.normal((32, 28, 28, 1))
        y_train = tf.random.uniform([32], 0, 10, dtype=tf.int32)

        # Train for one epoch
        history = model.fit(x_train, y_train, epochs=1, batch_size=8, verbose=0)

        assert 'loss' in history.history
        assert not np.isnan(history.history['loss'][0]), "Loss became NaN during training."

    # ===============================================
    # 7. B-spline Specific Tests
    # ===============================================
    def test_bspline_basis_computation(self, layer_config, sample_input_small):
        """
        Tests B-spline basis function computation.

        This is a unit test of the basis itself; ``call()`` consumes it on the
        extracted patches (D-052).
        """
        layer = KANvolution(**layer_config)
        layer(sample_input_small)  # Build the layer

        # Test with normalized input values
        test_input = ops.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        basis_weights = layer._compute_bspline_basis(test_input)

        # Check shape
        assert basis_weights.shape == (5, layer.grid_size + 1)

        # Check that weights are normalized (sum to 1)
        weight_sums = ops.sum(basis_weights, axis=-1)
        np.testing.assert_allclose(
            ops.convert_to_numpy(weight_sums),
            1.0,
            rtol=1e-6, atol=1e-6,
            err_msg="B-spline basis weights should sum to 1"
        )

        # Check that weights are non-negative
        assert np.all(ops.convert_to_numpy(basis_weights) >= 0)

    def test_bspline_basis_edge_cases(self, layer_config, sample_input_small):
        """
        Tests B-spline basis function with edge cases.

        The basis is on the forward path (D-052), so its clamping behaviour is
        load-bearing.
        """
        layer = KANvolution(**layer_config)
        layer(sample_input_small)  # Build the layer

        # Test with values outside [-1, 1] range (should be clamped)
        test_input = ops.array([-2.0, 2.0, 0.0])
        basis_weights = layer._compute_bspline_basis(test_input)

        # Should still produce valid normalized weights
        weight_sums = ops.sum(basis_weights, axis=-1)
        np.testing.assert_allclose(
            ops.convert_to_numpy(weight_sums),
            1.0,
            rtol=1e-6, atol=1e-6
        )

    # ===============================================
    # 8. Regularization Tests
    # ===============================================
    def test_kernel_regularization_applied(self, sample_input_small):
        """Tests that kernel regularization is properly applied."""
        layer = KANvolution(
            filters=8,
            kernel_size=3,
            kernel_regularizer=regularizers.L2(1e-3)
        )

        # Build and get regularization losses
        output = layer(sample_input_small)
        reg_losses = layer.losses

        assert len(reg_losses) > 0, "Regularization losses should be present."

        # Regularization loss should be positive
        total_reg_loss = sum(reg_losses)
        assert ops.convert_to_numpy(total_reg_loss) > 0

    def test_bias_regularization_applied(self, sample_input_small):
        """Tests that bias regularization is properly applied."""
        layer = KANvolution(
            filters=8,
            kernel_size=3,
            bias_regularizer=regularizers.L1(1e-3)
        )

        # Build and get regularization losses
        output = layer(sample_input_small)
        reg_losses = layer.losses

        assert len(reg_losses) > 0, "Regularization losses should be present."

    # ===============================================
    # 9. CNN Architecture Integration Tests
    # ===============================================
    def test_kan_cnn_architecture(self, sample_input_small):
        """Tests KANvolution in a complete CNN architecture."""
        inputs = layers.Input(shape=sample_input_small.shape[1:])

        # Build a simple CNN with KANvolution layers
        x = KANvolution(filters=16, kernel_size=3, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = KANvolution(filters=32, kernel_size=3, strides=2, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = KANvolution(filters=64, kernel_size=3, activation='relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        outputs = layers.Dense(10, activation='softmax')(x)

        model = models.Model(inputs, outputs)

        # Test forward pass
        prediction = model(sample_input_small, training=False)
        assert prediction.shape == (sample_input_small.shape[0], 10)
        assert not np.any(np.isnan(ops.convert_to_numpy(prediction)))

        # Test that predictions are valid probabilities (sum to 1)
        pred_sums = ops.sum(prediction, axis=-1)
        np.testing.assert_allclose(
            ops.convert_to_numpy(pred_sums),
            1.0,
            rtol=1e-6, atol=1e-6
        )

    def test_mixed_kan_standard_conv(self, sample_input_small):
        """Tests mixing KANvolution with standard Conv2D layers."""
        inputs = layers.Input(shape=sample_input_small.shape[1:])

        x = layers.Conv2D(filters=16, kernel_size=3, activation='relu')(inputs)
        x = KANvolution(filters=32, kernel_size=3, activation='gelu')(x)
        x = layers.Conv2D(filters=64, kernel_size=3, activation='relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        outputs = layers.Dense(1)(x)

        model = models.Model(inputs, outputs)

        prediction = model(sample_input_small, training=False)
        assert prediction.shape == (sample_input_small.shape[0], 1)
        assert not np.any(np.isnan(ops.convert_to_numpy(prediction)))

    # ===============================================
    # 10. Performance and Edge Case Tests
    # ===============================================
    def test_every_kan_component_exists_and_is_reached(self, layer_config, sample_input_small):
        """
        Tests that every advertised KAN component is created AND consumed.

        Until 2026-08-22 this test was named ``test_simplified_implementation_note``
        and documented the opposite: the forward path built effective kernels
        ``w_spline + w_silu`` and never touched ``control_points``, ``grid`` or
        ``_compute_bspline_basis``. See decisions.md D-052; the behavioural pins
        live in ``test_the_kan_actually_splines.py``.
        """
        layer = KANvolution(**layer_config)

        # Get the effective kernel computation
        output = layer(sample_input_small, training=False)

        # Verify the layer has all the KAN components even if not fully utilized
        assert layer.control_points is not None, "Control points should be created"
        assert layer.w_spline is not None, "Spline weights should be created"
        assert layer.w_silu is not None, "SiLU weights should be created"
        assert layer.grid is not None, "Grid points should be created"

        # Verify forward pass produces valid output
        assert output.shape[0] == sample_input_small.shape[0]
        assert output.shape[-1] == layer.filters
        assert not np.any(np.isnan(ops.convert_to_numpy(output)))

        # The B-spline IS applied to input patches and control_points IS read;
        # `test_the_kan_actually_splines.py` pins that behaviourally.

    @pytest.mark.parametrize("batch_size", [1, 4, 16])
    def test_different_batch_sizes(self, batch_size, layer_config):
        """Tests layer with different batch sizes."""
        sample_input = tf.random.normal((batch_size, 16, 16, 4))
        layer = KANvolution(**layer_config)

        output = layer(sample_input, training=False)

        assert output.shape[0] == batch_size
        assert output.shape[-1] == layer_config['filters']
        assert not np.any(np.isnan(ops.convert_to_numpy(output)))

    def test_very_small_input(self, layer_config):
        """Tests layer with very small input dimensions."""
        small_input = tf.random.normal((2, 4, 4, 2))
        layer = KANvolution(filters=8, kernel_size=3, padding='valid')

        output = layer(small_input, training=False)

        # With 4x4 input and 3x3 kernel with valid padding, output should be 2x2
        assert output.shape == (2, 2, 2, 8)
        assert not np.any(np.isnan(ops.convert_to_numpy(output)))

    def test_large_grid_size(self, sample_input_small):
        """Tests layer with large grid size for B-splines."""
        layer = KANvolution(filters=8, kernel_size=3, grid_size=64)

        output = layer(sample_input_small, training=False)

        assert output.shape[0] == sample_input_small.shape[0]
        assert output.shape[-1] == 8
        assert not np.any(np.isnan(ops.convert_to_numpy(output)))


# ----------------------------------------------------------------------
# Per-site initializer cloning (plan-2026-09-07T161712-985e4d31/D-003)
# ----------------------------------------------------------------------

def _prefix_pearson_r(bigger, smaller) -> float:
    """Correlate ``smaller`` against ``bigger``'s flattened PREFIX.

    Two weights drawn from one shared seedless initializer instance are the
    same underlying random sample even when their shapes differ: the shorter
    draw is the longer draw's prefix, up to the initializer's own fan-based
    scale factor. Bit-comparison cannot see that (the scales differ, and the
    shapes do not even match), so the oracle is scale-invariant correlation on
    the overlap.

    :param bigger: The weight with the larger number of elements.
    :param smaller: The weight with the smaller (or equal) number of elements.
    :return: Pearson r over ``smaller.size`` elements. ~1.0 means one sample
        was replayed at both sites; ~0 means the two draws are independent.
    :rtype: float
    """
    a = np.asarray(ops.convert_to_numpy(bigger)).reshape(-1)
    b = np.asarray(ops.convert_to_numpy(smaller)).reshape(-1)
    assert b.size <= a.size, "pass the larger weight first"
    return float(np.corrcoef(a[:b.size], b)[0, 1])


class TestInitializerAliasing:
    """``build()`` must draw every kernel weight from its OWN initializer clone.

    Scope of the claim, stated exactly: per-site cloning gives independent
    draws for a RANDOM SEEDLESS initializer. There are three exemptions, all of
    them correct behaviour rather than defects:

    1. a caller-supplied SEEDED instance (e.g. ``GlorotUniform(seed=7)``) --
       ``clone_initializer`` reproduces an explicit seed deliberately and by
       contract (``src/dl_techniques/initializers/clone.py``), so the clones
       stay tied (``test_a_seeded_initializer_still_aliases_by_contract`` and
       ``test_a_seeded_initializer_reproduces_the_shared_instance_draw``);
    2. a DETERMINISTIC initializer (``'zeros'``, ``'ones'``, ``Constant``, and
       ``Identity`` where the weight is 2-D) -- it holds no random state, so
       every site is bit-identical and that is exactly what it is meant to do
       (``test_a_deterministic_initializer_is_identical_at_every_site``);
    3. a CUSTOM initializer whose ``get_config()``/``from_config()`` round trip
       raises -- ``clone_initializer`` then falls back to ``copy.deepcopy``,
       which copies the already-resolved seed rather than drawing a new one,
       so such a site can silently stay tied. Untested here because it is a
       property of ``clone_initializer`` itself, not of this layer; it is
       named so a caller passing a custom initializer is not misled by the
       sentence above.

    Callers who want reproducibility WITHOUT the tie should seed the process
    with ``keras.utils.set_random_seed()`` and leave the initializer seedless.

    What is NOT the criterion: matching SHAPES. An earlier revision of this
    suite asserted that ``control_points`` (rank 5) could never coincide with
    the rank-4 ``w_spline``/``w_silu`` pair because their shapes differ. That is
    refuted: one shared seedless ``glorot_uniform`` drawing ``(8, 4, 3, 3, 7)``
    and then ``(8, 4, 3, 3)`` -- the exact pre-fix order -- gives Pearson
    r = 0.999999999999998 between the second draw and the first's flattened
    prefix, the two differing only by the fan-based scale ``sqrt(5)``; with a
    non-scaling ``RandomUniform`` the smaller draw is BIT-IDENTICAL to the
    larger one's prefix. So all three kernel weights are cloned.
    """

    @staticmethod
    def _built(input_shape=(None, 16, 16, 4), **kwargs):
        layer = KANvolution(**kwargs)
        layer.build(input_shape)
        return layer

    @staticmethod
    def _np(w):
        return ops.convert_to_numpy(w)

    def test_w_spline_and_w_silu_are_independent_draws(self):
        """The library default: ``w_spline`` vs ``w_silu`` at init.

        Both are ``(filters, in_channels, kh, kw)``, so their shapes coincide
        unconditionally -- by construction, not at a particular config -- and one
        shared seedless instance replays the same draw at both sites. Note the
        direction: shape coincidence is what makes the replay BIT-identical and
        therefore visible to ``array_equal``. It is NOT what causes the sites to
        share a sample; they would share one at any shapes (class docstring). They are
        the coefficients of two DIFFERENT basis functions in
        ``K(x) = w_spline * B(x) + w_silu * SiLU(x)``, so an identical init is a
        real symmetry defect, not a harmless duplicate.

        Exact for a seedless initializer; the exception is a seeded one (see the
        class docstring).
        """
        keras.utils.set_random_seed(1234)
        layer = self._built(filters=8, kernel_size=3)
        spline, silu = self._np(layer.w_spline), self._np(layer.w_silu)
        # Anti-vacuity: the arm is only meaningful while the shapes coincide.
        assert spline.shape == silu.shape == (8, 4, 3, 3)
        assert not np.array_equal(spline, silu), (
            "w_spline and w_silu are bit-identical: one seedless initializer "
            "instance was replayed at both add_weight sites. Clone per site "
            "(initializers/clone.py). Note a SEEDED initializer is a documented "
            "exemption and would legitimately be identical."
        )

    @staticmethod
    def _own_replay(layer, weight_name):
        """What the weight would be had ``build`` passed the bare attribute.

        ``control_points`` is fed by ``control_points_initializer``; the two
        kernel weights by ``kernel_initializer``, drawn in Keras'
        ``(kh, kw, C, F)`` layout and transposed into storage.
        """
        weight = TestInitializerAliasing._np(getattr(layer, weight_name))
        if weight_name == 'control_points':
            return weight, np.asarray(
                layer.control_points_initializer(shape=weight.shape)
            )
        filters, channels, kh, kw = weight.shape
        drawn = np.asarray(
            layer.kernel_initializer(shape=(kh, kw, channels, filters))
        )
        return weight, np.transpose(drawn, (3, 2, 0, 1))

    @pytest.mark.parametrize(
        'weight_name', ['control_points', 'w_spline', 'w_silu']
    )
    def test_no_kernel_weight_is_the_shared_instance_replay(self, weight_name):
        """Per-site guard: no kernel weight is what its own attribute draws.

        The attribute stays the caller's object and is never used directly at
        an ``add_weight`` site. A seedless Keras 3 instance replays its
        self-assigned seed on every call, so drawing from it here at a weight's
        own shape reproduces exactly what that site would have got had
        ``build()`` passed the bare attribute. Bit-equality therefore means that
        site is un-cloned -- and this arm sees it one site at a time, which the
        pairwise correlation arm cannot: cloning EITHER member of a pair already
        decorrelates it.

        Exact for a random seedless initializer; see the class docstring for the
        three exemptions (the seeded one is pinned by
        ``test_a_seeded_initializer_reproduces_the_shared_instance_draw``, which
        asserts the opposite result for the opposite reason).
        """
        keras.utils.set_random_seed(1234)
        layer = self._built(filters=8, kernel_size=3, grid_size=6)
        weight, replay = self._own_replay(layer, weight_name)
        assert not np.array_equal(weight, replay), (
            f"{weight_name} is bit-identical to what its own initializer "
            "attribute draws at that shape, so it was built from the bare "
            "attribute rather than its own per-site initializer."
        )

    def test_the_three_kernel_weights_are_independent_draws(self):
        """No two kernel weights are the same random sample -- shapes or not.

        The refuted rule this arm replaces said differing SHAPES made
        ``control_points`` safe. They do not: a shared seedless instance replays
        one underlying sample at every site, so the shorter draw is the longer
        draw's prefix up to a fan-based scale, and bit-comparison is blind to
        it. This arm therefore correlates each pair on its overlap. Measured
        pre-fix for the ``control_points``/``w_spline`` order: r =
        0.999999999999998, ratio ``sqrt(5)``.
        """
        keras.utils.set_random_seed(1234)
        layer = self._built(filters=8, kernel_size=3, grid_size=6)
        cp = self._np(layer.control_points)
        spline, silu = self._np(layer.w_spline), self._np(layer.w_silu)
        # Anti-vacuity: the oracle needs control_points to be the longer draw,
        # and the pair to be equal-length.
        assert cp.shape == (8, 4, 3, 3, 7)
        assert spline.shape == silu.shape == (8, 4, 3, 3)
        for name, r in (
            ('control_points/w_spline', _prefix_pearson_r(cp, spline)),
            ('control_points/w_silu', _prefix_pearson_r(cp, silu)),
            ('w_spline/w_silu', _prefix_pearson_r(spline, silu)),
        ):
            assert abs(r) < 0.5, (
                f"{name} are the same random sample (r = {r}): one seedless "
                "initializer instance was replayed at both add_weight sites. "
                "Differing shapes do NOT protect a site -- the shorter draw is "
                "the longer draw's prefix, up to a fan-based scale."
            )

    @pytest.mark.parametrize(
        'init', ['zeros', 'ones', initializers.Constant(0.3)]
    )
    def test_a_deterministic_initializer_is_identical_at_every_site(self, init):
        """Exemption 2, pinned: identical weights are CORRECT here, not a defect.

        ``'zeros'``/``'ones'``/``Constant`` hold no per-instance random state,
        so cloning them is a no-op and every site comes out bit-identical. This
        is the positive control for the class docstring's central claim: it goes
        RED if anyone "strengthens" that claim to "cloning always makes weights
        differ", which is the direction this suite has already been wrong in
        once.
        """
        keras.utils.set_random_seed(1234)
        layer = self._built(
            filters=8, kernel_size=3, grid_size=6, kernel_initializer=init,
            control_points_initializer=init,
        )
        cp = self._np(layer.control_points).reshape(-1)
        spline = self._np(layer.w_spline).reshape(-1)
        silu = self._np(layer.w_silu).reshape(-1)
        assert np.array_equal(spline, silu)
        assert np.array_equal(cp[:spline.size], spline), (
            "a deterministic initializer must produce the same values at every "
            "site; cloning it is a no-op by construction"
        )

    def test_a_seeded_initializer_reproduces_the_shared_instance_draw(self):
        """Exemption 1, the same oracle, pointing the other way.

        With a SEEDED initializer, ``clone_initializer`` reproduces the seed on
        purpose, so every cloned site draws EXACTLY what the shared attribute
        would have drawn. That is the contract, not a defect; this arm is the
        inverse of ``test_no_kernel_weight_is_the_shared_instance_replay`` and
        makes the exemption executable rather than merely written down.
        """
        keras.utils.set_random_seed(1234)
        layer = self._built(
            filters=8,
            kernel_size=3,
            grid_size=6,
            kernel_initializer=initializers.GlorotUniform(seed=7),
            control_points_initializer=initializers.GlorotUniform(seed=7),
        )
        for weight_name in ('control_points', 'w_spline', 'w_silu'):
            weight, replay = self._own_replay(layer, weight_name)
            assert np.array_equal(weight, replay), (
                f"{weight_name} no longer reproduces the seeded shared "
                "instance's draw: clone_initializer's seeded contract changed, "
                "and every comment and docstring written around it is now wrong"
            )

    def test_a_seeded_initializer_still_aliases_by_contract(self):
        """Documented limitation, pinned: a SEEDED initializer stays aliased.

        ``clone_initializer`` reproduces an explicit seed on purpose
        (``initializers/clone.py:60-65``), so per-site cloning does NOT break
        symmetry here. A RED on this arm means that contract changed and every
        comment, docstring and sibling assertion written around it is now wrong.
        The reproducibility idiom that does NOT alias is
        ``keras.utils.set_random_seed()`` with a seedless initializer.
        """
        keras.utils.set_random_seed(1234)
        layer = self._built(
            filters=8,
            kernel_size=3,
            kernel_initializer=initializers.GlorotUniform(seed=7),
        )
        spline, silu = self._np(layer.w_spline), self._np(layer.w_silu)
        assert spline.shape == silu.shape == (8, 4, 3, 3)
        assert np.array_equal(spline, silu), (
            "a seeded initializer no longer replays across add_weight sites: "
            "clone_initializer's seeded contract changed"
        )

    def test_cloning_leaves_the_serialized_initializers_untouched(self):
        """The clone belongs at the ``add_weight`` site, never on the attribute.

        ``self.kernel_initializer``/``self.bias_initializer`` must remain the
        caller's own objects so ``get_config()`` still serializes what was
        passed in.
        """
        kern = initializers.GlorotUniform(seed=7)
        bias = initializers.RandomNormal(stddev=0.5)
        layer = self._built(
            filters=8,
            kernel_size=3,
            kernel_initializer=kern,
            bias_initializer=bias,
        )
        assert layer.kernel_initializer is kern
        assert layer.bias_initializer is bias
        cfg = layer.get_config()
        assert cfg['kernel_initializer'] == initializers.serialize(kern)
        assert cfg['bias_initializer'] == initializers.serialize(bias)
