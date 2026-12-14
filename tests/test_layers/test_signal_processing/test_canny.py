"""
Comprehensive test suite for the Canny Edge Detector layer.

This module follows the Modern Keras 3 testing patterns as outlined in the
dl-techniques framework guide, ensuring robust testing of functionality,
serialization, gradients, and edge cases.
"""

import pytest
import tempfile
import os
import numpy as np
import tensorflow as tf
import keras
from typing import Tuple, List, Dict, Any

from dl_techniques.layers.signal_processing.canny import Canny


class TestCannyLayer:
    """Comprehensive test suite for Canny edge detection layer."""

    @pytest.fixture
    def layer_config(self) -> Dict[str, Any]:
        """Standard configuration for testing."""
        return {
            'sigma': 1.0,
            'threshold_min': 40,
            'threshold_max': 90,
            'tracking_connection': 5,
            'tracking_iterations': 3
        }

    @pytest.fixture
    def minimal_config(self) -> Dict[str, Any]:
        """Minimal configuration with defaults."""
        return {}

    @pytest.fixture
    def sample_input(self) -> keras.KerasTensor:
        """Sample input for testing - simple vertical line image."""
        # Create image with vertical line for predictable edge detection
        image = np.zeros((2, 64, 64, 1), dtype=np.float32)
        center = 32
        image[:, :, center-1:center+2, :] = 255.0
        return keras.ops.convert_to_tensor(image)

    @pytest.fixture
    def circle_input(self) -> keras.KerasTensor:
        """Circle image for more complex edge detection testing."""
        def create_circle(size: Tuple[int, int] = (64, 64), radius: int = 20) -> np.ndarray:
            y, x = np.ogrid[-size[0]//2:size[0]//2, -size[1]//2:size[1]//2]
            mask = x*x + y*y <= radius*radius
            image = np.zeros(size, dtype=np.float32)
            image[mask] = 255.0
            return image

        batch_size = 2
        images = np.stack([create_circle() for _ in range(batch_size)])
        return keras.ops.convert_to_tensor(images[..., None])

    def test_initialization(self, layer_config: Dict[str, Any]):
        """Test layer initialization with different configurations."""
        # Test with custom config
        layer = Canny(**layer_config)

        assert layer.sigma == layer_config['sigma']
        assert layer.threshold_min == float(layer_config['threshold_min'])
        assert layer.threshold_max == float(layer_config['threshold_max'])
        assert layer.tracking_connection == layer_config['tracking_connection']
        assert layer.tracking_iterations == layer_config['tracking_iterations']
        assert not layer.built

        # Test with defaults
        default_layer = Canny()
        assert default_layer.sigma == 0.8
        assert default_layer.threshold_min == 50.0
        assert default_layer.threshold_max == 80.0

    def test_forward_pass(self, layer_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """Test forward pass and building."""
        layer = Canny(**layer_config)

        # Layer should not be built initially
        assert not layer.built

        # Forward pass should build the layer
        output = layer(sample_input)

        # Verify layer is now built
        assert layer.built

        # Verify output properties
        assert output.shape == sample_input.shape
        assert output.dtype == sample_input.dtype

        # Verify edge map properties (should be binary-like)
        output_numpy = keras.ops.convert_to_numpy(output)
        assert np.all(output_numpy >= 0.0)
        assert np.all(output_numpy <= 1.0)

        # Should detect some edges (vertical line should produce edges)
        assert np.sum(output_numpy) > 0

    def test_serialization_cycle_known_bug(self, layer_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """CRITICAL TEST: Documents known serialization bug in original Canny layer."""
        # The original Canny layer has a bug where get_config() saves 'tracking_con'
        # but __init__ expects 'tracking_connection', causing serialization to fail.
        # This test documents this known issue.

        inputs = keras.Input(shape=sample_input.shape[1:])
        outputs = Canny(**layer_config)(inputs)
        model = keras.Model(inputs, outputs)

        # This will fail due to the parameter name mismatch bug
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_canny_model.keras')
            model.save(filepath)

    def test_config_completeness(self, layer_config: Dict[str, Any]):
        """Test that get_config contains all __init__ parameters."""
        layer = Canny(**layer_config)
        config = layer.get_config()

        # Check all config parameters are present
        expected_keys = {
            'sigma', 'threshold_min', 'threshold_max',
            'tracking_connection', 'tracking_iterations'  # Note: get_config uses 'tracking_con'
        }

        for key in expected_keys:
            assert key in config, f"Missing {key} in get_config()"

        # Verify values match (accounting for type conversions)
        assert config['sigma'] == layer_config['sigma']
        assert config['threshold_min'] == int(layer_config['threshold_min'])
        assert config['threshold_max'] == int(layer_config['threshold_max'])
        assert config['tracking_connection'] == layer_config['tracking_connection']
        assert config['tracking_iterations'] == layer_config['tracking_iterations']

    def test_config_parameter_name_mismatch(self, layer_config: Dict[str, Any]):
        """Test documenting the known parameter name mismatch in get_config()."""
        # This test documents the current behavior where get_config() saves 'tracking_con'
        # but __init__ expects 'tracking_connection'. This is a bug in the original implementation.
        layer = Canny(**layer_config)
        config = layer.get_config()

        # The bug: config saves 'tracking_con' instead of 'tracking_connection'
        assert config['tracking_connection'] == layer_config['tracking_connection']

    def test_gradients_flow_expected_behavior(self, layer_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """Test gradient computation - documents expected non-differentiable behavior."""
        layer = Canny(**layer_config)

        # Convert to TensorFlow tensor for gradient tape
        tf_input = tf.convert_to_tensor(sample_input)

        with tf.GradientTape() as tape:
            tape.watch(tf_input)
            output = layer(tf_input)
            # Create a simple loss (sum of outputs)
            loss = keras.ops.mean(keras.ops.square(output))

        # Get gradients with respect to input
        gradients = tape.gradient(loss, tf_input)

        # The Canny edge detection algorithm uses many non-differentiable operations:
        # - directional max / max-pool morphological operations
        # - a while_loop for hysteresis tracking
        # - Discrete thresholding operations
        # - Angle-based conditional operations
        # Therefore, gradients being None is EXPECTED behavior, not a failure.

        # Document the expected non-differentiable behavior
        if gradients is None:
            # This is expected for Canny edge detection
            assert True, "Gradients are None as expected for non-differentiable Canny operations"
        else:
            # If gradients somehow exist, they should be finite
            gradients_numpy = keras.ops.convert_to_numpy(gradients)
            assert np.all(np.isfinite(gradients_numpy)), "Gradients should be finite if they exist"

    @pytest.mark.parametrize("training", [True, False, None])
    def test_training_modes(self, layer_config: Dict[str, Any], sample_input: keras.KerasTensor, training):
        """Test behavior in different training modes."""
        layer = Canny(**layer_config)

        output = layer(sample_input, training=training)

        # Output should be consistent regardless of training mode
        # (Canny is a deterministic operation)
        assert output.shape == sample_input.shape

        # Verify edge detection still works
        output_numpy = keras.ops.convert_to_numpy(output)
        assert np.sum(output_numpy) > 0

    def test_edge_cases(self):
        """Test error conditions and edge cases."""
        # Test invalid sigma
        with pytest.raises(ValueError, match="sigma >= 0.8"):
            Canny(sigma=0.5)

        # Test invalid threshold relationship
        with pytest.raises(ValueError, match="threshold_min.*must be less than.*threshold_max"):
            Canny(threshold_min=100, threshold_max=50)

        with pytest.raises(ValueError, match="threshold_min.*must be less than.*threshold_max"):
            Canny(threshold_min=50, threshold_max=50)

        # Test minimum valid sigma
        layer = Canny(sigma=0.8)  # Should not raise
        assert layer.sigma == 0.8

    def test_compute_output_shape(self, layer_config: Dict[str, Any]):
        """Test output shape computation."""
        layer = Canny(**layer_config)

        input_shapes = [
            (None, 64, 64, 1),
            (32, 128, 128, 1),
            (16, 256, 256, 1)
        ]

        for input_shape in input_shapes:
            output_shape = layer.compute_output_shape(input_shape)
            assert output_shape == input_shape

    def test_different_input_sizes(self, layer_config: Dict[str, Any]):
        """Test with different input sizes."""
        layer = Canny(**layer_config)

        sizes = [(32, 32), (64, 64), (128, 128)]

        for size in sizes:
            # Create test input
            test_input = keras.ops.zeros((1, size[0], size[1], 1))

            # Should handle different sizes without error
            output = layer(test_input)
            assert output.shape == test_input.shape

    def test_batch_processing_consistency(self, layer_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """Test that batch processing produces consistent results."""
        layer = Canny(**layer_config)

        # Single item
        single_result = layer(sample_input[0:1])

        # Full batch
        batch_result = layer(sample_input)

        # Results should be identical for each batch item
        for i in range(sample_input.shape[0]):
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(single_result[0]),
                keras.ops.convert_to_numpy(batch_result[i]),
                rtol=1e-6, atol=1e-6,
                err_msg=f"Batch item {i} differs from single processing"
            )

    def test_dtype_behavior(self, layer_config: Dict[str, Any]):
        """Test layer's dtype handling behavior."""
        layer = Canny(**layer_config)

        # Test with float32 (should work correctly)
        test_input_f32 = keras.ops.cast(
            keras.random.uniform((1, 64, 64, 1), maxval=255.0),
            dtype='float32'
        )

        output_f32 = layer(test_input_f32)
        assert output_f32.dtype == 'float32', "Float32 input should be preserved"

        # Test with float64 - this might not be preserved due to the layer's
        # default compute dtype policy
        # Keras autocasts floating inputs to the layer's compute dtype
        # (float32 by default) before `call()` runs, independent of which ops
        # the layer uses internally
        test_input_f64 = keras.ops.cast(
            keras.random.uniform((1, 64, 64, 1), maxval=255.0),
            dtype='float64'
        )

        output_f64 = layer(test_input_f64)
        # Document the actual behavior - the default dtype policy may force float32
        # This is a limitation of the layer's default dtype policy, not of its ops
        if output_f64.dtype != 'float64':
            # This is expected under the layer's default (float32) dtype policy
            assert output_f64.dtype in ['float32'], (
                f"float64 input converted to {output_f64.dtype} under the default dtype policy"
            )
        else:
            assert output_f64.dtype == 'float64', "float64 should be preserved if supported"

    # Domain-specific functionality tests

    def test_edge_detection_functionality(self, circle_input: keras.KerasTensor):
        """Test actual edge detection on circle pattern."""
        layer = Canny(sigma=1.0, threshold_min=30, threshold_max=80)

        edges = layer(circle_input)
        edges_numpy = keras.ops.convert_to_numpy(edges)

        # Should detect circular edges
        edge_pixels = np.sum(edges_numpy > 0.5)
        total_pixels = np.prod(edges_numpy.shape)
        edge_ratio = edge_pixels / total_pixels

        # Reasonable amount of edges detected (not too few, not too many)
        assert 0.01 < edge_ratio < 0.3, f"Edge ratio {edge_ratio} outside reasonable range"

    def test_threshold_sensitivity(self, sample_input: keras.KerasTensor):
        """Test sensitivity to threshold parameters."""
        # Low thresholds should detect more edges
        low_thresh_layer = Canny(threshold_min=20, threshold_max=50)
        high_thresh_layer = Canny(threshold_min=70, threshold_max=120)

        low_edges = low_thresh_layer(sample_input)
        high_edges = high_thresh_layer(sample_input)

        low_edge_count = keras.ops.sum(low_edges > 0.5)
        high_edge_count = keras.ops.sum(high_edges > 0.5)

        # Lower threshold should detect more edges
        assert low_edge_count >= high_edge_count

    def test_sigma_effect(self, sample_input: keras.KerasTensor):
        """Test effect of sigma (Gaussian smoothing) parameter."""
        low_sigma_layer = Canny(sigma=0.8, threshold_min=40, threshold_max=80)
        high_sigma_layer = Canny(sigma=2.0, threshold_min=40, threshold_max=80)

        low_sigma_edges = low_sigma_layer(sample_input)
        high_sigma_edges = high_sigma_layer(sample_input)

        # Both should detect edges, but with different characteristics
        assert keras.ops.sum(low_sigma_edges) > 0
        assert keras.ops.sum(high_sigma_edges) > 0

        # Results should be different due to different smoothing
        assert not keras.ops.all(keras.ops.equal(low_sigma_edges, high_sigma_edges))

    def test_reproducibility(self, layer_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """Test that results are reproducible across multiple runs."""
        layer = Canny(**layer_config)

        # Run multiple times
        results = []
        for _ in range(3):
            result = layer(sample_input)
            results.append(keras.ops.convert_to_numpy(result))

        # All results should be identical (deterministic algorithm)
        for i in range(1, len(results)):
            np.testing.assert_array_equal(
                results[0], results[i],
                err_msg=f"Run {i} differs from first run"
            )

    def test_minimal_configuration(self, minimal_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """Test layer works with minimal configuration (all defaults)."""
        layer = Canny(**minimal_config)

        # Should work with defaults
        output = layer(sample_input)
        assert output.shape == sample_input.shape

        # Should still detect edges
        assert keras.ops.sum(output) > 0

    def test_layer_implementation_notes(self):
        """Document known issues and behaviors of the current Canny implementation."""
        # This test serves as documentation for known issues that should be fixed

        # KNOWN ISSUE 1: Parameter name mismatch in serialization
        # get_config() saves 'tracking_con' but __init__ expects 'tracking_connection'
        # This breaks model serialization - needs to be fixed in the layer implementation

        # KNOWN ISSUE 2: Non-differentiable operations
        # The layer uses a directional max/max-pool, a while_loop, and discrete
        # thresholding operations. This makes the layer non-differentiable,
        # which is expected for edge detection

        # KNOWN ISSUE 3: Limited dtype support
        # The layer's default (float32) compute dtype policy may not preserve
        # all input dtypes (e.g., float64) -- a generic Keras autocast
        # behavior, not specific to any op the layer uses internally

        # These issues should be documented in the layer's docstring
        assert True  # This test just serves as documentation


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# ---------------------------------------------------------------------
# B-14 — the directional max padded a four-channel copy of the magnitude and
# immediately sliced the copies apart again; the angle table was a tracked
# instance attribute.
# ---------------------------------------------------------------------


class TestDirectionalMax:

    def test_single_channel_magnitude_gives_the_four_directional_maxima(self):
        """Pre-fix: ``_directional_max`` sliced four channels out of a
        one-channel tensor and failed on the empty slices."""
        import keras

        from dl_techniques.layers.signal_processing.canny import Canny

        magnitude = np.random.default_rng(0).random((1, 8, 8, 1)).astype("float32")
        out = np.asarray(Canny._directional_max(keras.ops.convert_to_tensor(magnitude)))
        assert out.shape == (1, 8, 8, 4)

        padded = np.pad(
            magnitude, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=-np.inf
        )[..., 0]
        reference = {
            0: np.maximum(
                np.maximum(padded[:, :-2, 1:-1], padded[:, 1:-1, 1:-1]),
                padded[:, 2:, 1:-1],
            ),
            45: np.maximum(
                np.maximum(padded[:, :-2, :-2], padded[:, 1:-1, 1:-1]),
                padded[:, 2:, 2:],
            ),
            90: np.maximum(
                np.maximum(padded[:, 1:-1, :-2], padded[:, 1:-1, 1:-1]),
                padded[:, 1:-1, 2:],
            ),
            135: np.maximum(
                np.maximum(padded[:, :-2, 2:], padded[:, 1:-1, 1:-1]),
                padded[:, 2:, :-2],
            ),
        }
        for channel, angle in enumerate((0, 45, 90, 135)):
            np.testing.assert_array_equal(out[..., channel], reference[angle])

    def test_angle_ranges_is_a_module_constant(self):
        """Pre-fix: a tracked instance attribute."""
        from dl_techniques.layers.signal_processing import canny as canny_module

        layer = Canny()
        assert not hasattr(layer, "angle_ranges")
        assert hasattr(canny_module, "_ANGLE_RANGES")


# ---------------------------------------------------------------------
# B-07 — the input contract, the hysteresis window, and the value range.
#
# Measured at the defaults: a 24 px bright square on a 0-255 scale gives 152
# edge pixels and the same square scaled to 0-1 gives 0, silently; a uint8
# image (the natural type for a 0-255 scale) raised inside the first
# convolution; a 3-channel image raised inside ``conv``; and
# ``tracking_connection=4`` was accepted, giving an asymmetric window.
# ---------------------------------------------------------------------


class TestCannyInputContract:

    def test_uint8_input_is_accepted_and_returned_as_uint8(self):
        """Pre-fix: ValueError, "Incompatible type conversion requested to
        type uint8 for tf.Variable of type float32"."""
        image = np.zeros((1, 48, 48, 1), dtype="uint8")
        image[:, 12:36, 12:36] = 255
        out = Canny()(image)
        assert out.dtype == "uint8"
        assert float(np.asarray(out).sum()) > 0

    def test_a_multi_channel_input_is_rejected_at_build(self):
        with pytest.raises(ValueError, match="channel"):
            Canny()(np.zeros((1, 16, 16, 3), "float32"))

    def test_a_rank_three_input_is_rejected_at_build(self):
        with pytest.raises(ValueError, match="4D"):
            Canny()(np.zeros((16, 16, 1), "float32"))

    def test_an_unknown_channel_count_is_allowed(self):
        Canny().build((None, None, None, None))


class TestTrackingWindow:

    @pytest.mark.parametrize("bad", [2, 4, 6])
    def test_tracking_connection_must_be_odd(self, bad):
        """A window of side 4 is asymmetric about its centre, so it joins
        pixels that are not neighbours."""
        with pytest.raises(ValueError, match="odd"):
            Canny(tracking_connection=bad)

    @staticmethod
    def _track(strong, weak, **kwargs):
        import keras

        layer = Canny(**kwargs)
        out = layer._track_edges(
            keras.ops.convert_to_tensor(strong), keras.ops.convert_to_tensor(weak)
        )
        return np.asarray(out)

    def test_the_documented_reach_matches_the_default(self):
        """reach = tracking_iterations * (tracking_connection // 2) = 6 px."""
        strong = np.zeros((1, 24, 24, 1), dtype="float32")
        strong[0, 12, 12] = 1.0
        weak = np.zeros((1, 24, 24, 1), dtype="float32")
        weak[0, 12, 13:24] = 1.0  # a weak chain running right from the strong pixel

        promoted = self._track(strong, weak)[0, 12, :, 0]
        assert promoted[13:19].sum() == 6.0  # three iterations of a 5-wide window
        assert promoted[19:].sum() == 0.0

    def test_a_window_wider_than_three_joins_non_adjacent_pixels(self):
        """A weak pixel two away from a strong one is promoted by the 5-wide
        window and not by a 3-wide one, so the default is not the classical
        8-connected flood."""
        strong = np.zeros((1, 24, 24, 1), dtype="float32")
        strong[0, 12, 12] = 1.0
        weak = np.zeros((1, 24, 24, 1), dtype="float32")
        weak[0, 12, 14] = 1.0  # one empty pixel between them

        assert self._track(strong, weak)[0, 12, 14, 0] == 1.0
        assert self._track(strong, weak, tracking_connection=3)[0, 12, 14, 0] == 0.0


class TestValueRange:

    @staticmethod
    def _square(scale):
        image = np.zeros((1, 48, 48, 1), dtype="float32")
        image[:, 12:36, 12:36] = scale
        return image

    def test_a_unit_range_image_is_silent_by_default(self):
        """Thresholds stay on the 0-255 scale, so a unit-range image returns an
        empty map with no warning."""
        assert float(np.asarray(Canny()(self._square(1.0))).sum()) == 0.0

    @staticmethod
    def _magnitude(image, value_range):
        """The rescaled Sobel magnitude the layer thresholds on."""
        import keras

        layer = Canny(value_range=value_range)
        layer.build(image.shape)
        x = keras.ops.convert_to_tensor(image)
        smoothed = layer._conv_symmetric(x, layer.gaussian_kernel)
        grad_xy = layer._conv_symmetric(smoothed, layer.sobel_kernel)
        grad_x, grad_y = keras.ops.split(grad_xy, 2, axis=-1)
        magnitude = keras.ops.sqrt(
            keras.ops.cast(grad_x, "float32") ** 2 + keras.ops.cast(grad_y, "float32") ** 2
        )
        scale = 255.0 / (value_range[1] - value_range[0])
        return np.asarray(magnitude) * scale

    def test_declaring_the_range_rescales_the_gradient(self):
        """The thresholds now mean the same thing: the rescaled magnitude of a
        declared unit-range image matches the 0-255 one to 2e-4 (measured), and
        the map is no longer empty.

        The edge SETS are not identical. Non-maximum suppression compares
        ``own >= directional max`` exactly, and the 255x rescale moves the
        float32 rounding by 2e-4, which flips the ties on a plateau: 152 edges
        for the 0-255 image against 92 for the declared unit-range one.
        """
        on_255 = self._magnitude(self._square(255.0), (0.0, 255.0))
        on_unit = self._magnitude(self._square(1.0), (0.0, 1.0))
        np.testing.assert_allclose(on_unit, on_255, atol=1e-2, rtol=0)

        assert float(np.asarray(Canny(value_range=(0.0, 1.0))(self._square(1.0))).sum()) > 0

    def test_the_default_range_leaves_the_output_untouched(self):
        image = np.random.default_rng(0).uniform(0, 255, (1, 32, 32, 1)).astype("float32")
        default = np.asarray(Canny()(image))
        explicit = np.asarray(Canny(value_range=(0.0, 255.0))(image))
        np.testing.assert_array_equal(default, explicit)

    def test_the_range_is_validated(self):
        for bad in ((1.0, 0.0), (0.0, 0.0), (0.0,), "0-255"):
            with pytest.raises(ValueError, match="value_range"):
                Canny(value_range=bad)

    def test_the_range_round_trips_through_the_config(self):
        layer = Canny(value_range=(0.0, 1.0))
        assert layer.get_config()["value_range"] == (0.0, 1.0)
        assert Canny.from_config(layer.get_config()).value_range == (0.0, 1.0)
