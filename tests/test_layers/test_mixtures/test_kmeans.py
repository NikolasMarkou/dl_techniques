"""
Test suite for KMeansLayer implementation.

This module provides comprehensive tests for the differentiable K-means clustering layer,
covering initialization, forward passes, training behavior, serialization, and edge cases.

The tests are designed to work with Keras 3.x and avoid TensorFlow-specific operations
to ensure compatibility across different backends (TensorFlow, JAX, PyTorch).
"""

import os
import tempfile
import pytest
import numpy as np
import keras
from keras import ops
from typing import Dict, Any, List, Tuple, Union

from dl_techniques.layers.mixtures.kmeans import KMeansLayer
from .cluster_axis_oracle import (
    build_cluster_axis_oracle,
    flat_twin_forward,
    leading_dims as _leading_dims,
)


# R-038 closure -- plan-2026-08-22T035419-a11304c8 / D-251.
# Keras `ops/nn.py:907` advises that a softmax over a size-1 axis always returns
# exactly 1.0. Every site in this module feeds that axis a size of 1 ON PURPOSE
# -- single class, single token, single head, single anchor, single cluster,
# minimum sequence length -- so the advisory describes the test's own input, not
# a defect. Suppressed HERE rather than in `pyproject.toml` so an ACCIDENTAL
# size-1 softmax anywhere else still fails under `error::UserWarning`.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:You are using a softmax over axis:UserWarning"),
]


# Test fixtures
@pytest.fixture
def random_seed() -> int:
    """Fixture for consistent random numbers across tests.

    Returns:
        Random seed value for reproducible tests
    """
    return 42


@pytest.fixture
def basic_config() -> Dict[str, Any]:
    """Fixture for basic layer configuration.

    Returns:
        Dictionary containing basic KMeansLayer configuration
    """
    return {
        "n_clusters": 4,
        "temperature": 0.1,
        "output_mode": "assignments",
        "cluster_axis": -1,
        "centroid_initializer": "glorot_normal"  # Use standard initializer for tests
    }


@pytest.fixture
def sample_data_2d() -> keras.KerasTensor:
    """Generate 2D sample data for testing.

    Returns:
        Sample tensor of shape (batch_size, features)
    """
    # Create deterministic test data
    np.random.seed(42)
    data = np.random.normal(0, 1, (32, 64)).astype(np.float32)
    return keras.ops.convert_to_tensor(data)


@pytest.fixture
def sample_data_4d() -> keras.KerasTensor:
    """Generate 4D sample data for testing (e.g., image-like data).

    Returns:
        Sample tensor of shape (batch_size, height, width, channels)
    """
    np.random.seed(42)
    data = np.random.normal(0, 1, (8, 28, 28, 3)).astype(np.float32)
    return keras.ops.convert_to_tensor(data)


class TestKMeansLayerInitialization:
    """Test suite for KMeansLayer initialization."""

    def test_valid_initialization(self, basic_config: Dict[str, Any]) -> None:
        """Test layer initialization with valid parameters.

        Args:
            basic_config: Basic configuration dictionary
        """
        layer = KMeansLayer(**basic_config)

        assert layer.n_clusters == basic_config["n_clusters"]
        assert layer.temperature == basic_config["temperature"]
        assert layer.output_mode == basic_config["output_mode"]
        assert layer.cluster_axis == [basic_config["cluster_axis"]]

    def test_orthonormal_initializer_fallback(self, random_seed: int) -> None:
        """Test that orthonormal initializer works and falls back appropriately."""
        from dl_techniques.initializers.orthonormal_initializer import OrthonormalInitializer

        # Test case where orthonormal should work (n_clusters <= feature_dims)
        layer_small = KMeansLayer(
            n_clusters=4,
            centroid_initializer=OrthonormalInitializer(seed=random_seed),
            random_seed=random_seed
        )

        # Build with small feature dimension
        test_input = keras.ops.ones((1, 10))  # 10 features, 4 clusters
        _ = layer_small(test_input)

        # Should use orthonormal initialization
        assert layer_small.centroids is not None

        # Test case where it should fall back (n_clusters > feature_dims)
        layer_large = KMeansLayer(
            n_clusters=20,  # More clusters than features
            centroid_initializer=OrthonormalInitializer(seed=random_seed),
            random_seed=random_seed
        )

        # Build with small feature dimension
        test_input_small = keras.ops.ones((1, 5))  # 5 features, 20 clusters
        _ = layer_large(test_input_small)

        # Should fall back to glorot_normal
        assert layer_large.centroids is not None

    @pytest.mark.parametrize("invalid_param,invalid_value,expected_error", [
        ("n_clusters", 0, "n_clusters must be a positive integer"),
        ("n_clusters", -1, "n_clusters must be a positive integer"),
        ("n_clusters", "invalid", "n_clusters must be a positive integer"),
        ("temperature", 0, "temperature must be positive"),
        ("temperature", -0.1, "temperature must be positive"),
        ("momentum", -0.1, "momentum must be in \\[0, 1\\)"),
        ("momentum", 1.5, "momentum must be in \\[0, 1\\)"),
        ("centroid_lr", 0, "centroid_lr must be in \\(0, 1\\]"),
        ("centroid_lr", 1.5, "centroid_lr must be in \\(0, 1\\]"),
        ("repulsion_strength", -0.1, "repulsion_strength must be non-negative"),
        ("min_distance", 0, "min_distance must be positive"),
        ("min_distance", -1, "min_distance must be positive"),
        # B4: the message is now generated from KMeansLayer.VALID_OUTPUT_MODES,
        # sorted for stability, and quotes the offending value.
        ("output_mode", "invalid",
         r"output_mode must be one of \['assignments', 'mixture'\], got 'invalid'")
    ])
    def test_invalid_initialization(
        self,
        invalid_param: str,
        invalid_value: Any,
        expected_error: str,
        basic_config: Dict[str, Any]
    ) -> None:
        """Test layer initialization with invalid parameters.

        Args:
            invalid_param: Parameter name to make invalid
            invalid_value: Invalid value to use
            expected_error: Expected error message substring
            basic_config: Basic valid configuration
        """
        invalid_params = {**basic_config, invalid_param: invalid_value}

        with pytest.raises(ValueError, match=expected_error):
            KMeansLayer(**invalid_params)

    def test_custom_initializers_and_regularizers(self) -> None:
        """Test custom initializers and regularizers."""
        custom_initializer = keras.initializers.RandomNormal(stddev=0.5)
        custom_regularizer = keras.regularizers.L2(0.01)

        layer = KMeansLayer(
            n_clusters=5,
            centroid_initializer=custom_initializer,
            centroid_regularizer=custom_regularizer
        )

        assert layer.centroid_initializer == custom_initializer
        assert layer.centroid_regularizer == custom_regularizer


class TestKMeansLayerShapes:
    """Test suite for KMeansLayer shape handling."""

    @pytest.mark.parametrize("input_shape,cluster_axis,expected_feature_dims", [
        ((32, 64), -1, 64),
        ((32, 28, 28, 3), -1, 3),
        ((32, 100, 128), 1, 100),
        ((32, 28, 28, 3), [1, 2], 28 * 28),
        ((16, 10, 20, 30), [1, 2, 3], 10 * 20 * 30)
    ])
    def test_build_with_different_shapes(
        self,
        input_shape: Tuple[int, ...],
        cluster_axis: Union[int, List[int]],
        expected_feature_dims: int,
        basic_config: Dict[str, Any]
    ) -> None:
        """Test layer building with different input shapes and clustering axes.

        Args:
            input_shape: Input tensor shape
            cluster_axis: Axis or axes to cluster on
            expected_feature_dims: Expected feature dimensions
            basic_config: Basic layer configuration
        """
        config = {**basic_config, "cluster_axis": cluster_axis}
        layer = KMeansLayer(**config)

        # Create input tensor
        inputs = keras.ops.ones(input_shape)

        # Build layer by calling it
        output = layer(inputs)

        # Check that layer built correctly
        assert layer.built
        assert layer.feature_dims == expected_feature_dims
        assert layer.centroids.shape == (basic_config["n_clusters"], expected_feature_dims)

    def test_compute_output_shape_assignments(self, basic_config: Dict[str, Any]) -> None:
        """Test output shape computation for assignments mode."""
        layer = KMeansLayer(**basic_config)

        # Single axis clustering
        input_shape = (32, 64)
        expected_shape = (32, basic_config["n_clusters"])
        computed_shape = layer.compute_output_shape(input_shape)
        assert computed_shape == expected_shape

        # Multi-axis clustering
        layer_multi = KMeansLayer(**{**basic_config, "cluster_axis": [1, 2]})
        input_shape_multi = (32, 28, 28, 3)
        expected_shape_multi = (32, basic_config["n_clusters"], 3)
        computed_shape_multi = layer_multi.compute_output_shape(input_shape_multi)
        assert computed_shape_multi == expected_shape_multi

    def test_compute_output_shape_mixture(self, basic_config: Dict[str, Any]) -> None:
        """Test output shape computation for mixture mode."""
        config = {**basic_config, "output_mode": "mixture"}
        layer = KMeansLayer(**config)

        input_shape = (32, 64)
        expected_shape = input_shape  # Same as input for mixture mode
        computed_shape = layer.compute_output_shape(input_shape)
        assert computed_shape == expected_shape


class TestKMeansLayerForwardPass:
    """Test suite for KMeansLayer forward pass behavior."""

    @pytest.mark.parametrize("output_mode", ["assignments", "mixture"])
    def test_output_modes(
        self,
        output_mode: str,
        sample_data_2d: keras.KerasTensor,
        basic_config: Dict[str, Any]
    ) -> None:
        """Test different output modes produce correct outputs.

        Args:
            output_mode: Output mode to test
            sample_data_2d: Sample 2D input data
            basic_config: Basic layer configuration
        """
        config = {**basic_config, "output_mode": output_mode}
        layer = KMeansLayer(**config)

        output = layer(sample_data_2d)

        if output_mode == "assignments":
            # Check that outputs are valid probabilities
            assert output.shape == (sample_data_2d.shape[0], basic_config["n_clusters"])

            # Check that assignments sum to 1 (within tolerance)
            assignment_sums = ops.sum(output, axis=-1)
            expected_sums = ops.ones_like(assignment_sums)

            # Use numpy for assertion since keras ops might not have allclose
            assert np.allclose(
                ops.convert_to_numpy(assignment_sums),
                ops.convert_to_numpy(expected_sums),
                rtol=1e-5
            )

            # Check range [0, 1]
            assert ops.convert_to_numpy(ops.min(output)) >= 0
            assert ops.convert_to_numpy(ops.max(output)) <= 1

        else:  # mixture mode
            # Check output shape matches input shape
            assert output.shape == sample_data_2d.shape

    def test_different_temperatures(
        self,
        sample_data_2d: keras.KerasTensor,
        basic_config: Dict[str, Any]
    ) -> None:
        """Test that temperature affects assignment softness.

        Args:
            sample_data_2d: Sample 2D input data
            basic_config: Basic layer configuration
        """
        # Remove temperature from config to avoid duplicate
        config_base = {k: v for k, v in basic_config.items() if k != 'temperature'}

        # Low temperature (harder assignments)
        layer_hard = KMeansLayer(**config_base, temperature=0.01)
        output_hard = layer_hard(sample_data_2d)

        # High temperature (softer assignments)
        layer_soft = KMeansLayer(**config_base, temperature=1.0)
        output_soft = layer_soft(sample_data_2d)

        # Compute entropy of assignments
        eps = 1e-7
        hard_entropy = -ops.mean(
            ops.sum(output_hard * ops.log(output_hard + eps), axis=-1)
        )
        soft_entropy = -ops.mean(
            ops.sum(output_soft * ops.log(output_soft + eps), axis=-1)
        )

        # Hard assignments should have lower entropy
        assert ops.convert_to_numpy(hard_entropy) < ops.convert_to_numpy(soft_entropy)

    def test_training_vs_inference_mode(
        self,
        sample_data_2d: keras.KerasTensor,
        basic_config: Dict[str, Any]
    ) -> None:
        """Test behavior difference between training and inference modes.

        Args:
            sample_data_2d: Sample 2D input data
            basic_config: Basic layer configuration
        """
        layer = KMeansLayer(**basic_config, random_seed=42, centroid_lr=0.5)  # Higher LR for visible changes

        # Get initial centroids
        _ = layer(sample_data_2d, training=False)  # Build layer
        initial_centroids = ops.convert_to_numpy(layer.centroids)

        # Multiple training steps to ensure visible changes
        for _ in range(5):
            _ = layer(sample_data_2d, training=True)
        updated_centroids = ops.convert_to_numpy(layer.centroids)

        # Centroids should have changed during training
        centroid_changes = np.abs(updated_centroids - initial_centroids)
        max_change = np.max(centroid_changes)
        assert max_change > 1e-3, f"Max centroid change {max_change} too small - centroids not updating"

        # Reset centroids - should produce different values
        layer.reset_centroids()
        reset_centroids = ops.convert_to_numpy(layer.centroids)

        # Check reset produced different values
        reset_vs_initial = np.abs(reset_centroids - initial_centroids)
        reset_vs_updated = np.abs(reset_centroids - updated_centroids)

        # At least one should be significantly different
        assert (np.max(reset_vs_initial) > 1e-3 or np.max(reset_vs_updated) > 1e-3), \
            "Reset centroids should be different from previous values"


class TestKMeansLayerTraining:
    """Test suite for KMeansLayer training dynamics."""

    def test_centroid_updates_with_momentum(
        self,
        sample_data_2d: keras.KerasTensor,
        basic_config: Dict[str, Any]
    ) -> None:
        """Test that centroids update correctly with momentum.

        Args:
            sample_data_2d: Sample 2D input data
            basic_config: Basic layer configuration
        """
        layer = KMeansLayer(**basic_config, momentum=0.9, centroid_lr=0.3, random_seed=42)  # Higher LR

        # Initial forward pass to build layer
        _ = layer(sample_data_2d, training=False)
        initial_centroids = ops.convert_to_numpy(layer.centroids)
        initial_momentum = ops.convert_to_numpy(layer.centroid_momentum)

        # Should start with zero momentum
        assert np.allclose(initial_momentum, 0, atol=1e-6)

        # Multiple training steps to accumulate momentum
        for _ in range(3):
            _ = layer(sample_data_2d, training=True)

        updated_centroids = ops.convert_to_numpy(layer.centroids)
        updated_momentum = ops.convert_to_numpy(layer.centroid_momentum)

        # Check for visible changes
        centroid_change = np.max(np.abs(updated_centroids - initial_centroids))
        momentum_change = np.max(np.abs(updated_momentum - initial_momentum))

        assert centroid_change > 1e-3, f"Centroids should change during training (change: {centroid_change})"
        assert momentum_change > 1e-6, f"Momentum should accumulate during training (change: {momentum_change})"

    def test_repulsion_forces(self, basic_config: Dict[str, Any]) -> None:
        """Test that repulsion forces prevent centroid collapse.

        Args:
            basic_config: Basic layer configuration
        """
        # Create layer with strong repulsion
        layer = KMeansLayer(
            **basic_config,
            repulsion_strength=0.5,  # Moderate strength
            min_distance=1.0,
            centroid_lr=0.2,  # Higher learning rate
            random_seed=42
        )

        # Create data that might cause collapse (all points similar)
        similar_data = keras.ops.ones((32, 64)) * 0.1 + keras.random.normal((32, 64)) * 0.01

        # Get initial centroid distances
        _ = layer(similar_data, training=False)  # Build layer
        initial_centroids = ops.convert_to_numpy(layer.centroids)

        # Multiple training steps with potentially collapsing data
        for _ in range(10):
            _ = layer(similar_data, training=True)

        # Check that centroids maintain reasonable separation
        final_centroids = ops.convert_to_numpy(layer.centroids)

        # Compute pairwise distances between centroids
        distances = []
        for i in range(final_centroids.shape[0]):
            for j in range(i + 1, final_centroids.shape[0]):
                dist = np.linalg.norm(final_centroids[i] - final_centroids[j])
                distances.append(dist)

        # Should have reasonable separation (not collapsed)
        min_distance = min(distances) if distances else 1.0
        mean_distance = np.mean(distances) if distances else 1.0

        assert min_distance > 0.05, f"Minimum centroid distance too small: {min_distance}"
        assert mean_distance > 0.1, f"Mean centroid distance too small: {mean_distance}"


class TestKMeansLayerSerialization:
    """Test suite for KMeansLayer serialization and deserialization."""

    def test_get_config(self, basic_config: Dict[str, Any]) -> None:
        """Test layer configuration serialization.

        Args:
            basic_config: Basic layer configuration
        """
        layer = KMeansLayer(**basic_config)
        config = layer.get_config()

        # Check all important parameters are saved
        assert config["n_clusters"] == basic_config["n_clusters"]
        assert config["temperature"] == basic_config["temperature"]
        assert config["output_mode"] == basic_config["output_mode"]
        assert config["cluster_axis"] == [basic_config["cluster_axis"]]

    def test_from_config(self, basic_config: Dict[str, Any]) -> None:
        """Test layer recreation from configuration.

        Args:
            basic_config: Basic layer configuration
        """
        original_layer = KMeansLayer(**basic_config)
        config = original_layer.get_config()

        # Recreate layer from config
        recreated_layer = KMeansLayer.from_config(config)

        # Check all parameters match
        assert recreated_layer.n_clusters == original_layer.n_clusters
        assert recreated_layer.temperature == original_layer.temperature
        assert recreated_layer.output_mode == original_layer.output_mode
        assert recreated_layer.cluster_axis == original_layer.cluster_axis

    def test_build_config_serialization(self, sample_data_2d: keras.KerasTensor, basic_config: Dict[str, Any]) -> None:
        """Test build configuration serialization for model saving.

        Args:
            sample_data_2d: Sample 2D input data
            basic_config: Basic layer configuration
        """
        layer = KMeansLayer(**basic_config)

        # Build the layer
        _ = layer(sample_data_2d)

        # Get build config
        build_config = layer.get_build_config()
        assert "input_shape" in build_config
        assert build_config["input_shape"] == sample_data_2d.shape

        # Test building from config
        new_layer = KMeansLayer(**basic_config)
        new_layer.build_from_config(build_config)

        assert new_layer.built
        assert new_layer.feature_dims == layer.feature_dims


class TestKMeansLayerEdgeCases:
    """Test suite for KMeansLayer edge cases and error handling."""

    def test_single_cluster(self, sample_data_2d: keras.KerasTensor) -> None:
        """Test behavior with single cluster.

        Args:
            sample_data_2d: Sample 2D input data
        """
        layer = KMeansLayer(n_clusters=1, centroid_initializer="glorot_normal")
        output = layer(sample_data_2d)

        # All assignments should be 1.0 for single cluster
        expected = ops.ones_like(output)
        assert np.allclose(
            ops.convert_to_numpy(output),
            ops.convert_to_numpy(expected),
            rtol=1e-5
        )

    def test_more_clusters_than_samples(self) -> None:
        """Test behavior when n_clusters > batch_size."""
        # Small batch, many clusters
        small_data = keras.random.normal((2, 10))
        layer = KMeansLayer(n_clusters=5, centroid_initializer="glorot_normal")

        # Should still work without errors
        output = layer(small_data, training=True)
        assert output.shape == (2, 5)

    def test_reset_centroids_functionality(self, sample_data_2d: keras.KerasTensor, basic_config: Dict[str, Any]) -> None:
        """Test centroid reset functionality.

        Args:
            sample_data_2d: Sample 2D input data
            basic_config: Basic layer configuration
        """
        layer = KMeansLayer(**basic_config)

        # Build layer
        _ = layer(sample_data_2d)
        original_centroids = ops.convert_to_numpy(layer.centroids)

        # Reset with custom values
        new_centroids = keras.random.normal((basic_config["n_clusters"], sample_data_2d.shape[-1]))
        layer.reset_centroids(new_centroids)

        # Check centroids changed
        reset_centroids = ops.convert_to_numpy(layer.centroids)
        assert np.allclose(reset_centroids, ops.convert_to_numpy(new_centroids))

        # Reset without providing new values (reinitialize with random)
        layer.reset_centroids()
        reinitialized_centroids = ops.convert_to_numpy(layer.centroids)

        # Check that reinitialized values are different
        diff_from_reset = np.abs(reinitialized_centroids - reset_centroids)
        diff_from_original = np.abs(reinitialized_centroids - original_centroids)

        # Should be different from both previous states
        assert np.max(diff_from_reset) > 1e-3, "Reinitialized centroids should differ from reset centroids"
        assert np.max(diff_from_original) > 1e-3, "Reinitialized centroids should differ from original centroids"

    def test_repeated_reset_centroids_redraws_on_a_seeded_layer(
        self, sample_data_2d: keras.KerasTensor
    ) -> None:
        """D-009: repeated no-arg resets must produce DIFFERENT centroids each time,
        including on a layer built with an explicit ``random_seed``.

        This is the test that the previous ``seed=self.random_seed`` version could not
        fail, because it only ever compared two *fresh instances* and never called
        ``reset_centroids()`` twice on one. ``keras.random.normal(seed=<int>)`` is
        stateless, so a fixed seed returns the identical draw on every call: the
        seeded version made every reset after the first a bit-identical no-op
        (measured max|a-b| = 0.0), destroying the method's only real use -- escaping a
        collapsed centroid configuration mid-training.
        """
        feature_dims = int(sample_data_2d.shape[-1])
        layer = KMeansLayer(n_clusters=4, random_seed=42)
        _ = layer(sample_data_2d)

        draws = []
        for _i in range(3):
            layer.reset_centroids()
            draws.append(ops.convert_to_numpy(layer.centroids).copy())

        assert draws[0].shape == (4, feature_dims)

        for i in range(len(draws)):
            for j in range(i + 1, len(draws)):
                spread = float(np.max(np.abs(draws[i] - draws[j])))
                assert spread > 1e-6, (
                    f"reset_centroids() calls {i} and {j} returned bit-identical "
                    f"centroids (max|a-b| = {spread}). A reset that returns the same "
                    "values every time is not a reset -- do NOT pass "
                    "seed=self.random_seed to the keras.random.normal call."
                )

    def test_cluster_centers_property(self, sample_data_2d: keras.KerasTensor, basic_config: Dict[str, Any]) -> None:
        """Test cluster_centers property access.

        Args:
            sample_data_2d: Sample 2D input data
            basic_config: Basic layer configuration
        """
        layer = KMeansLayer(**basic_config)

        # Before building, should be None
        assert layer.cluster_centers is None

        # After building, should return centroids
        _ = layer(sample_data_2d)
        centers = layer.cluster_centers

        assert centers is not None
        assert centers.shape == (basic_config["n_clusters"], sample_data_2d.shape[-1])

        # Should be the same as centroids attribute
        assert np.allclose(
            ops.convert_to_numpy(centers),
            ops.convert_to_numpy(layer.centroids)
        )

    def test_invalid_centroid_reset(self, sample_data_2d: keras.KerasTensor, basic_config: Dict[str, Any]) -> None:
        """Test error handling in centroid reset.

        Args:
            sample_data_2d: Sample 2D input data
            basic_config: Basic layer configuration
        """
        layer = KMeansLayer(**basic_config)

        # Should raise error if layer not built
        with pytest.raises(ValueError, match="Layer must be built"):
            layer.reset_centroids()

        # Build layer
        _ = layer(sample_data_2d)

        # Should raise error with wrong shape
        wrong_shape_centroids = keras.random.normal((basic_config["n_clusters"], 10))  # Wrong feature dim
        with pytest.raises(ValueError, match="new_centroids must have shape"):
            layer.reset_centroids(wrong_shape_centroids)


class TestKMeansLayerIntegration:
    """Test suite for KMeansLayer integration with Keras models."""

    def test_in_sequential_model(self, basic_config: Dict[str, Any]) -> None:
        """Test KMeansLayer integration in Sequential model.

        Args:
            basic_config: Basic layer configuration
        """
        model = keras.Sequential([
            keras.layers.Input(shape=(64,)),
            keras.layers.Dense(128, activation='relu'),
            KMeansLayer(**basic_config),
            keras.layers.Dense(10, activation='softmax')
        ])

        # Test compilation
        model.compile(optimizer='adam', loss='categorical_crossentropy')

        # Test forward pass
        test_input = keras.random.normal((16, 64))
        output = model(test_input)

        assert output.shape == (16, 10)

    def test_in_functional_model(self, basic_config: Dict[str, Any]) -> None:
        """Test KMeansLayer integration in Functional API model.

        Args:
            basic_config: Basic layer configuration
        """
        inputs = keras.layers.Input(shape=(64,))
        x = keras.layers.Dense(128, activation='relu')(inputs)
        x = KMeansLayer(**basic_config)(x)
        outputs = keras.layers.Dense(10, activation='softmax')(x)

        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy')

        # Test forward pass
        test_input = keras.random.normal((16, 64))
        output = model(test_input)

        assert output.shape == (16, 10)


class TestKMeansLayerGraphAndRoundTrip:
    """Graph-compatibility and full model round-trip tests (regression oracle).

    Guards the iter-1 fixes: graph-safe ``training is True`` guard,
    build-independent ``compute_output_shape``, idempotent ``_setup_cluster_axes``,
    and the ``from_config`` serialization contract.
    """

    def test_graph_mode_symbolic_training(self, basic_config: Dict[str, Any]) -> None:
        """call() must trace under @tf.function with a SYMBOLIC training flag.

        Regression for the bare ``if training:`` graph-breaker.
        """
        import tensorflow as tf

        layer = KMeansLayer(**basic_config)
        x = tf.constant(np.random.normal(0, 1, (8, 64)).astype(np.float32))

        @tf.function
        def run(inp, training):
            return layer(inp, training=training)

        # Symbolic tensor training flag — bare `if training:` would raise
        # OperatorNotAllowedInGraphError here.
        y_train = run(x, tf.constant(True))
        y_infer = run(x, tf.constant(False))
        assert tuple(y_train.shape) == (8, 4)
        assert tuple(y_infer.shape) == (8, 4)

    def test_symbolic_training_drives_centroid_update(self, basic_config: Dict[str, Any]) -> None:
        """Custom @tf.function loop with a SYMBOLIC training flag must update centroids
        under True and be a true no-op under False (the foot-gun fix).
        """
        import tensorflow as tf

        layer = KMeansLayer(**basic_config)
        x = tf.constant(np.random.normal(0, 1, (16, 64)).astype(np.float32))
        layer.build((16, 64))

        @tf.function
        def step(inp, training):
            return layer(inp, training=training)

        c0 = ops.convert_to_numpy(layer.centroids).copy()
        step(x, tf.constant(True))
        c1 = ops.convert_to_numpy(layer.centroids).copy()
        assert not np.allclose(c0, c1), "symbolic training=True must move centroids"

        # Reset and confirm symbolic False leaves centroids AND momentum untouched.
        layer.centroids.assign(c0)
        m0 = ops.convert_to_numpy(layer.centroid_momentum).copy()
        step(x, tf.constant(False))
        assert np.allclose(c0, ops.convert_to_numpy(layer.centroids)), \
            "symbolic training=False must not move centroids"
        assert np.allclose(m0, ops.convert_to_numpy(layer.centroid_momentum)), \
            "symbolic training=False must not move the momentum buffer"

    @pytest.mark.parametrize("output_mode", ["assignments", "mixture"])
    def test_mixed_float16_forward(self, output_mode: str) -> None:
        """Forward must run under a mixed_float16 policy (float32 distance/softmax math,
        compute_dtype output) without the autocast half-vs-float Sub crash.
        """
        original_policy = keras.mixed_precision.global_policy()
        try:
            keras.mixed_precision.set_global_policy("mixed_float16")
            layer = KMeansLayer(
                n_clusters=4, output_mode=output_mode, centroid_initializer="glorot_normal"
            )
            x = np.random.normal(0, 1, (8, 16)).astype(np.float32)
            y = layer(x)
            assert keras.backend.standardize_dtype(y.dtype) == "float16"
            y_np = np.asarray(ops.convert_to_numpy(y), dtype=np.float32)
            assert not np.isnan(y_np).any() and not np.isinf(y_np).any()
            assert keras.backend.standardize_dtype(layer.centroids.dtype) == "float32"
        finally:
            keras.mixed_precision.set_global_policy(original_policy)

    def test_keras_model_round_trip(self, basic_config: Dict[str, Any]) -> None:
        """Full .keras save/load round-trip must reconstruct an identical layer."""
        import os
        import tempfile

        inputs = keras.layers.Input(shape=(64,))
        outputs = KMeansLayer(**basic_config)(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)

        x = np.random.normal(0, 1, (8, 64)).astype(np.float32)
        y_before = ops.convert_to_numpy(model(x))

        path = os.path.join(tempfile.mkdtemp(), "kmeans_model.keras")
        model.save(path)
        reloaded = keras.models.load_model(path)
        y_after = ops.convert_to_numpy(reloaded(x))

        np.testing.assert_allclose(y_before, y_after, atol=1e-6)

    def test_compute_output_shape_before_build_multi_axis(self) -> None:
        """compute_output_shape must be correct PRE-build, incl. multi/negative axes."""
        layer = KMeansLayer(n_clusters=5, cluster_axis=[-2, -1], output_mode="assignments")
        # Never built — must still infer correctly from input rank.
        assert layer.compute_output_shape((8, 3, 16)) == (8, 5)
        # And it must agree with a real forward pass.
        y = layer(np.random.normal(0, 1, (8, 3, 16)).astype(np.float32))
        assert tuple(y.shape) == (8, 5)

    def test_setup_cluster_axes_idempotent(self) -> None:
        """Repeated axis normalization must be stable (no double-shift corruption)."""
        layer = KMeansLayer(n_clusters=4, cluster_axis=[-2, -1])
        layer.input_rank = 3
        layer._setup_cluster_axes()
        first = list(layer.cluster_axis)
        layer._setup_cluster_axes()
        second = list(layer.cluster_axis)
        assert first == second == [1, 2]


# ------------------------------------------------- cluster_axis value layout
# plan-2026-07-20T160907-7de371a1 / D-001: the reshape-scramble fix in
# base.py::_reshape_output. Every test below uses ASYMMETRIC shapes -- K differs
# from every non-feature dim and the non-feature dims are mutually distinct.
# Symmetric shapes (K == non_feature) degenerate the defect into a pure
# transposition and are exactly what hid it from the entire pre-existing suite.

_KMEANS_PARAMS = ("centroids",)


def _kmeans_common(n_clusters: int, output_mode: str) -> Dict[str, Any]:
    """Config shared by a cluster-axis layer and its flat 2-D twin."""
    return {
        "n_clusters": n_clusters,
        "temperature": 0.5,
        "output_mode": output_mode,
        "random_seed": 42,
    }


class TestKMeansClusterAxisLayout:
    """The declared axis order must carry the CORRECT VALUES, not just the shape."""

    @pytest.mark.parametrize(
        "shape,cluster_axis,n_clusters",
        [
            # multi-axis: the case D-010 named
            ((2, 5, 7, 4), [1, 2], 3),
            # off-end SINGLE axis: D-010 wrongly claimed this was already correct
            ((2, 5, 7, 4), [1], 3),
            ((2, 5, 7, 4), [2], 6),
            # three cluster axes on rank 5 -- the formula's least-tested regime
            ((2, 5, 7, 4, 6), [1, 2, 3], 9),
            # leading + trailing, non-contiguous
            ((2, 5, 7, 4), [1, 3], 6),
            # rank-3 [-2,-1]: the non-feature set is {batch} only (degenerate perm)
            ((2, 5, 7), [-2, -1], 4),
            # last-axis fast path -- must stay correct through the same oracle
            ((2, 5, 7, 4), [-1], 3),
        ],
    )
    @pytest.mark.parametrize("output_mode", ["assignments", "mixture"])
    def test_matches_independent_oracle(
        self,
        shape: Tuple[int, ...],
        cluster_axis: List[int],
        n_clusters: int,
        output_mode: str,
    ) -> None:
        """Layer output must equal a per-slice NumPy oracle, element-wise.

        Summing to 1 along the component axis is necessary but NOT sufficient: a
        wrong-but-consistent permutation still sums to 1 everywhere. This asserts
        every element's position.
        """
        x = np.random.RandomState(7).normal(size=shape).astype("float32")
        common = _kmeans_common(n_clusters, output_mode)

        layer = KMeansLayer(cluster_axis=cluster_axis, **common)
        y = np.asarray(ops.convert_to_numpy(layer(x)), dtype=np.float64)

        expected = build_cluster_axis_oracle(
            x,
            cluster_axis,
            output_mode,
            n_clusters,
            flat_twin_forward(KMeansLayer, common, _KMEANS_PARAMS, layer),
        )

        assert y.shape == expected.shape, (
            f"shape contract broke: {y.shape} vs oracle {expected.shape}"
        )
        np.testing.assert_allclose(
            y, expected, rtol=1e-6, atol=1e-6,
            err_msg=(
                f"cluster_axis={cluster_axis} output_mode={output_mode}: values are "
                "in the wrong positions -- _reshape_output did not invert the "
                "_reshape_for_clustering transpose"
            ),
        )

    @pytest.mark.parametrize("output_mode", ["assignments", "mixture"])
    def test_fast_path_reduces_to_a_bare_reshape(self, output_mode: str) -> None:
        """I1/SC5: on ``cluster_axis=-1`` the new permutation IS the identity.

        This compares the fixed ``_reshape_output`` against the OLD algorithm --
        a bare ``reshape`` into the declared shape -- on the fast path only. That
        is the exact claim backward compatibility rests on, asserted directly
        rather than inferred from a re-run of the same code against itself.

        The final sub-assertion proves this instrument actually fires: on a
        multi-axis layer the very same comparison must DISAGREE, because there
        the permutation is not the identity. A check that cannot fail is worse
        than no check.
        """
        shape, k = (2, 5, 7, 4), 3
        layer = KMeansLayer(
            n_clusters=k, cluster_axis=-1, output_mode=output_mode, random_seed=42,
        )
        layer.build(shape)

        width = k if output_mode == "assignments" else layer.feature_dims
        n_rows = int(np.prod(shape[:-1]))
        # arange, so ANY misplacement is visible; float32 for exact comparison.
        buffer = np.arange(n_rows * width, dtype="float32").reshape(n_rows, width)

        declared = list(shape)
        declared[-1] = width
        bare_reshape = buffer.reshape(declared)

        got = np.asarray(ops.convert_to_numpy(layer._reshape_output(buffer, _leading_dims(layer, shape))))
        np.testing.assert_array_equal(
            got, bare_reshape,
            err_msg=(
                "the fast-path permutation is NOT the identity -- backward "
                "compatibility for cluster_axis=-1 is broken"
            ),
        )

        # Falsifiability control: the same comparison on a non-fast path must differ.
        multi = KMeansLayer(
            n_clusters=k, cluster_axis=[1, 2], output_mode=output_mode,
            random_seed=42,
        )
        multi.build(shape)
        m_width = k if output_mode == "assignments" else multi.feature_dims
        m_rows = shape[0] * shape[3]
        m_buffer = np.arange(m_rows * m_width, dtype="float32").reshape(m_rows, m_width)
        m_got = np.asarray(ops.convert_to_numpy(multi._reshape_output(m_buffer, _leading_dims(multi, shape))))
        assert not np.array_equal(
            m_got.reshape(-1), m_buffer.reshape(-1)
        ), (
            "multi-axis _reshape_output returned the raw buffer order, i.e. it "
            "performed a bare reshape -- the transpose is missing"
        )

    @pytest.mark.parametrize("cluster_axis", [[1, 2], [1], [-1]])
    def test_functional_build_with_dynamic_batch(
        self, cluster_axis: List[int]
    ) -> None:
        """A3: the added ops.transpose must be graph-safe at batch ``None``.

        Every EXPLORE probe ran eagerly, so this is the plan's one unverified
        assumption. The intermediate reshape puts ``-1`` in the batch slot only;
        if the transpose lost the ``None`` through shape inference, or if any
        non-batch dim were dynamic, the functional build would raise here.
        """
        shape, k = (5, 7, 4), 3  # batch is left unspecified
        common = _kmeans_common(k, "assignments")
        inputs = keras.Input(shape=shape)
        layer = KMeansLayer(cluster_axis=cluster_axis, **common)
        model = keras.Model(inputs=inputs, outputs=layer(inputs))

        # Symbolic shape must carry a None batch, not a baked-in constant.
        assert model.output_shape[0] is None, (
            "the batch dimension was made static by the reshape/transpose"
        )

        # Predict at two DIFFERENT batch sizes; both must be correct, and the
        # second must not reuse the first's baked-in extent.
        for batch in (3, 8):
            x = np.random.RandomState(batch).normal(
                size=(batch,) + shape
            ).astype("float32")
            y = np.asarray(ops.convert_to_numpy(model.predict(x, verbose=0)),
                           dtype=np.float64)

            expected = build_cluster_axis_oracle(
                x, cluster_axis, "assignments", k,
                flat_twin_forward(KMeansLayer, common, _KMEANS_PARAMS, layer),
            )
            assert y.shape == expected.shape
            np.testing.assert_allclose(
                y, expected, rtol=1e-5, atol=1e-5,
                err_msg=f"dynamic-batch predict wrong at batch={batch}",
            )

    def test_multi_axis_survives_save_load(self) -> None:
        """SC14: a multi-axis layer must round-trip with its value layout intact."""
        shape, k = (2, 5, 7, 4), 3
        x = np.random.RandomState(3).normal(size=shape).astype("float32")

        inputs = keras.Input(shape=shape[1:])
        layer = KMeansLayer(
            n_clusters=k, cluster_axis=[1, 2], output_mode="assignments",
            random_seed=42,
        )
        model = keras.Model(inputs=inputs, outputs=layer(inputs))
        y_before = np.asarray(ops.convert_to_numpy(model(x)))

        path = os.path.join(tempfile.mkdtemp(), "kmeans_multi_axis.keras")
        model.save(path)
        reloaded = keras.models.load_model(path)
        y_after = np.asarray(ops.convert_to_numpy(reloaded(x)))

        np.testing.assert_allclose(y_before, y_after, rtol=1e-6, atol=1e-6)



# ------------------------------------------------- batch-axis rejection (E2)

class TestKMeansBatchAxisRejection:
    """``cluster_axis`` must never resolve to the batch axis.

    Guards A2 / ``plan-2026-08-26T061816-c515641a/D-007``. Pre-fix, the STATIC
    batch spelling built and ran, mixing samples together, and the
    DYNAMIC batch spelling raised a shape-blaming message that never named
    axis 0. Both are asserted here on the MESSAGE, not merely on the class.
    """

    @staticmethod
    def _layer(cluster_axis: Any) -> KMeansLayer:
        return KMeansLayer(
            n_clusters=3,
            cluster_axis=cluster_axis,
            output_mode="assignments",
            random_seed=42,
        )

    @staticmethod
    def _assert_names_the_batch_axis(message: str, as_passed: str) -> None:
        assert "batch axis" in message, (
            f"the rejection must NAME the batch axis; got: {message!r}"
        )
        assert "batch independence" in message, (
            f"the rejection must state the consequence; got: {message!r}"
        )
        assert as_passed in message, (
            f"the rejection must echo the as-passed cluster_axis {as_passed}; "
            f"got: {message!r}"
        )

    @pytest.mark.parametrize(
        "cluster_axis,as_passed",
        [
            (0, "[0]"),        # the plain spelling
            (-3, "[-3]"),      # normalizes to 0 on rank 3 -- a positive-only guard misses it
            ([0, 2], "[0, 2]"),  # multi-axis spelling that INCLUDES the batch axis
        ],
    )
    def test_static_batch_rejects_the_batch_axis(
        self, cluster_axis: Any, as_passed: str
    ) -> None:
        """Pre-fix this BUILT AND RAN, clustering across samples."""
        inputs = keras.Input(batch_shape=(4, 6, 8))
        with pytest.raises(ValueError) as excinfo:
            self._layer(cluster_axis)(inputs)
        self._assert_names_the_batch_axis(str(excinfo.value), as_passed)

    @pytest.mark.parametrize(
        "cluster_axis,as_passed",
        [(0, "[0]"), (-3, "[-3]"), ([0, 2], "[0, 2]")],
    )
    def test_dynamic_batch_rejects_the_batch_axis(
        self, cluster_axis: Any, as_passed: str
    ) -> None:
        """Pre-fix this raised, but blamed the SHAPE and never named axis 0."""
        inputs = keras.Input(shape=(6, 8))
        with pytest.raises(ValueError) as excinfo:
            self._layer(cluster_axis)(inputs)
        self._assert_names_the_batch_axis(str(excinfo.value), as_passed)

    @pytest.mark.parametrize("cluster_axis", [-1, 1, [1, 2]])
    def test_a_legal_axis_still_builds_and_runs(self, cluster_axis: Any) -> None:
        """The guard must not pass by rejecting everything."""
        x = np.random.RandomState(0).normal(size=(4, 6, 8)).astype("float32")
        y = self._layer(cluster_axis)(keras.ops.convert_to_tensor(x))
        assert y.shape[0] == 4, "the batch axis was consumed by a legal cluster_axis"

# ------------------------------------- constructor + rank guards (E5, A4/A6)

class TestKMeansConstructorAndRankGuards:
    """A4/A6: `n_clusters=True` and a rank-1 input must fail at the right place.

    Pre-fix measurements (recorded verbatim in the plan's RED-Proof Ledger):

    * ``KMeansLayer(n_clusters=True)`` did **not** raise at construction; the layer
      was returned and ``build((4, 8))`` later died with
      ``ValueError: Cannot convert '(True, 8)' to a shape.``
    * ``KMeansLayer(n_clusters=3).build((8,))`` raised a ValueError that blamed the
      *cluster axis*, never the rank:
      ``cluster_axis resolves to the batch axis (axis 0): cluster_axis=[-1]
      normalizes to [0] on a rank-1 input ...`` -- with a degenerate
      ``Use a non-batch axis (1..0, ...)`` tail, because a rank-1 input has no
      legal cluster axis at all.
    """

    def test_a_bool_n_clusters_is_rejected_at_construction(self) -> None:
        """`isinstance(True, int)` is True, so a config `n_clusters: true` got through."""
        with pytest.raises(ValueError, match="n_clusters must be a positive integer"):
            KMeansLayer(n_clusters=True)

    def test_a_rank_1_input_reports_the_rank_not_the_cluster_axis(self) -> None:
        """The rank guard must fire BEFORE `_setup_cluster_axes` (which blamed axis 0)."""
        layer = KMeansLayer(n_clusters=3)
        with pytest.raises(ValueError) as excinfo:
            layer.build((8,))
        message = str(excinfo.value)
        assert "at least 2 dimensions" in message, (
            f"the rank guard must name the rank requirement; got: {message!r}"
        )
        assert "got 1" in message, (
            f"the rank guard must report the actual rank; got: {message!r}"
        )
        assert "cluster_axis" not in message, (
            "a rank-1 input must not be reported as a cluster-axis problem; "
            f"got: {message!r}"
        )

    def test_the_factory_still_rejects_a_bool_count(self) -> None:
        """Regression pin only -- `factory.py`'s count check was already GREEN pre-fix."""
        from dl_techniques.layers.mixtures.factory import create_mixture_layer

        with pytest.raises(ValueError, match="n_clusters must be a positive integer"):
            create_mixture_layer("kmeans", n_clusters=True)


class TestKMeansCentroidRegularizerIsInert:
    """B3: `centroid_regularizer` is dead config, and setting it must SAY so.

    Measured on Keras 3.8.0 with a control probe: regularizer penalties are
    collected from trainable weights only. `centroids` is `trainable=False`
    (D-002), so `KMeansLayer(centroid_regularizer=L2(1.0)).losses == []` while the
    regularizer object itself evaluates to 4.0175 on those same centroids. The
    review's claim that it INFLATES the loss is refuted; it contributes nothing.
    """

    def test_setting_a_centroid_regularizer_warns_that_it_has_no_effect(self, caplog) -> None:
        """RED pre-fix: `got 0 warnings: []` -- the no-op was completely silent."""
        import logging

        from dl_techniques.layers.mixtures.base import _reset_announcements

        # The notice is emitted ONCE PER PROCESS (D-015, "warn once"), so a test that
        # asserts on it must forget the previous one or it depends on collection order.
        _reset_announcements()

        with caplog.at_level(logging.WARNING, logger="dl"):
            KMeansLayer(n_clusters=4, centroid_regularizer=keras.regularizers.L2(1.0))

        records = caplog.records
        warnings = [
            r for r in records
            if r.levelno == logging.WARNING and "centroid_regularizer" in r.message
        ]
        assert len(warnings) == 1, (
            f"expected exactly one warning naming centroid_regularizer, "
            f"got {len(warnings)}: {[r.message for r in records]}"
        )
        assert "no effect" in warnings[0].message

    def test_no_warning_when_the_regularizer_is_left_unset(self, caplog) -> None:
        """The default path must stay quiet -- a per-construction warning is noise."""
        import logging

        with caplog.at_level(logging.WARNING, logger="dl"):
            KMeansLayer(n_clusters=4)

        records = caplog.records
        assert not [
            r for r in records
            if r.levelno == logging.WARNING and "centroid_regularizer" in r.message
        ], f"the default construction must not warn; got {[r.message for r in records]}"

    def test_the_regularizer_contributes_nothing_to_layer_losses(self) -> None:
        """Regression pin (green pre-fix): the inertness itself, plus a live control.

        Without the GMM half this asserts nothing -- an empty `losses` list is also
        what a blind instrument returns.
        """
        from dl_techniques.layers.mixtures.gmm import GMMLayer

        inputs = np.random.RandomState(0).randn(8, 6).astype("float32")

        kmeans = KMeansLayer(n_clusters=4, centroid_regularizer=keras.regularizers.L2(1.0))
        kmeans(inputs, training=True)
        assert kmeans.centroids.trainable is False
        assert kmeans.losses == [], (
            f"centroids are trainable=False, so Keras collects nothing; got {kmeans.losses}"
        )
        assert float(keras.regularizers.L2(1.0)(kmeans.centroids)) > 0.0, (
            "control: the regularizer OBJECT does compute a real penalty -- it is "
            "Keras that never collects it"
        )

        gmm = GMMLayer(n_components=4, mean_regularizer=keras.regularizers.L2(1.0))
        gmm(inputs, training=True)
        assert gmm.means.trainable is True
        assert any(float(loss) > 0.0 for loss in gmm.losses), (
            "control: GMM's means ARE trainable, so its mean_regularizer is live -- "
            f"the asymmetry the docstrings record; got {[float(l) for l in gmm.losses]}"
        )


# --------------------------------------------------- the epsilon global (B-01)

class TestTheDeadCentroidGateIgnoresTheKerasEpsilon:
    """B-01: `keras.config.epsilon()` is a MUTABLE PROCESS GLOBAL, not a constant.

    ``_update_centroids`` divided the EMA target by ``cluster_mass + eps`` and
    ``_compute_repulsion_forces`` added ``eps`` under its sqrt and under its
    scale. ``keras.config.set_epsilon(1e-4)`` is routine under ``mixed_float16``
    (the default policy in that regime is a 1e-4 epsilon in several stacks), and
    at ``eps = 1e-4`` a centroid of mass ``1e-5`` clears the ``_MIN_CLUSTER_MASS``
    gate while its target is scaled by ``m / (m + eps) = 0.09`` -- the origin drag
    that D-006 removed is back.

    Measured pre-fix, K=2, one point carrying mass 1e-5 on centroid 1 which sits
    at ``[10, 20]``: ``eps=1e-7`` gives ``[9.901, 9.901]``, ``eps=1e-4`` gives
    ``[0.909, 0.909]``.
    """

    @staticmethod
    def _one_update(epsilon: float) -> np.ndarray:
        """Run one centroid update under ``epsilon`` and return centroid 1."""
        keras.config.set_epsilon(epsilon)
        layer = KMeansLayer(
            2, repulsion_strength=0.0, momentum=0.0, centroid_lr=1.0
        )
        layer.build((None, 2))
        layer.reset_centroids(np.array([[10.0, 10.0], [10.0, 20.0]], "float32"))
        layer._update_centroids(
            ops.convert_to_tensor(np.array([[10.0, 10.0]], "float32")),
            ops.convert_to_tensor(np.array([[1.0 - 1e-5, 1e-5]], "float32")),
            1.0,
        )
        return np.array(layer.centroids)[1].copy()

    def test_dead_centroid_gate_is_independent_of_keras_epsilon(self) -> None:
        original = keras.config.epsilon()
        try:
            default = self._one_update(1e-7)
            inflated = self._one_update(1e-4)
        finally:
            keras.config.set_epsilon(original)

        np.testing.assert_allclose(
            default, [9.90099, 9.90099], rtol=0, atol=1e-5,
            err_msg="the eps=1e-7 reference moved; the fixture is stale",
        )
        assert np.array_equal(default, inflated), (
            "the centroid update depended on the process-global Keras epsilon: "
            f"eps=1e-7 gave {default.tolist()} and eps=1e-4 gave {inflated.tolist()}"
        )

    def test_the_default_epsilon_path_is_unchanged(self) -> None:
        """The module constants must equal the historical global value (1e-7)."""
        from dl_techniques.layers.mixtures import kmeans as kmeans_module

        assert kmeans_module._MASS_EPSILON == 1e-7
        assert kmeans_module._REPULSION_EPSILON == 1e-7


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# ------------------------------------------------------ repulsion (B-07 1 + 2)

class TestRepulsionAtZeroStrengthIsSkipped:
    """B-07: ``_compute_repulsion_forces`` ran on every training step at strength 0.0.

    It builds two ``(K, K, D)`` float32 tensors before multiplying them by
    ``repulsion_strength = 0.0``, so the default-off path pays the full memory bill
    (1.0 GiB each at K=1024, D=256) for a result that is identically zero.
    """

    def test_repulsion_is_skipped_at_zero_strength(self) -> None:
        layer = KMeansLayer(4, repulsion_strength=0.0)
        layer.build((None, 8))

        forces = np.array(layer._compute_repulsion_forces())
        assert forces.shape == (4, 8)
        np.testing.assert_array_equal(forces, np.zeros((4, 8), "float32"))

        # The short circuit must not READ the centroids. A NaN codebook is the probe:
        # the pre-fix path multiplies 0.0 by a NaN difference vector and returns NaN.
        layer.centroids.assign(np.full((4, 8), np.nan, "float32"))
        skipped = np.array(layer._compute_repulsion_forces())
        assert np.isfinite(skipped).all(), (
            "at strength 0.0 the repulsion still read the centroids; the (K, K, D) "
            f"work was not skipped (got {skipped.tolist()})"
        )
        np.testing.assert_array_equal(skipped, np.zeros((4, 8), "float32"))

    def test_the_probe_is_a_real_control(self) -> None:
        """At a non-zero strength the same NaN codebook DOES propagate -- the probe works."""
        layer = KMeansLayer(4, repulsion_strength=0.5)
        layer.build((None, 8))
        layer.centroids.assign(np.full((4, 8), np.nan, "float32"))
        assert not np.isfinite(np.array(layer._compute_repulsion_forces())).all()


class TestExactlyCoincidentCentroidsAreAFixedPoint:
    """B-07: two centroids at the SAME point never separate, whatever the strength.

    The force on centroid ``j`` from centroid ``k`` is ``scale * (c_j - c_k)``, which
    is exactly zero for an exactly coincident pair. The D-006 anchor said repulsion
    "separates two centroids that are BOTH alive and coincident"; that is true only for
    NEAR-coincident centroids. A constant centroid initializer therefore yields a
    permanently collapsed codebook.
    """

    def test_exactly_coincident_centroids_are_a_documented_fixed_point(self) -> None:
        layer = KMeansLayer(2, repulsion_strength=1.0, centroid_initializer="glorot_normal")
        layer.build((None, 16))
        layer.reset_centroids(np.full((2, 16), 0.3, "float32"))

        x = ops.convert_to_tensor(
            np.random.RandomState(2).normal(size=(8, 16)).astype("float32")
        )
        for _ in range(200):
            layer(x, training=True)

        gap = float(np.abs(np.array(layer.centroids)[0] - np.array(layer.centroids)[1]).max())
        assert gap == 0.0, (
            f"two exactly coincident centroids separated to {gap!r}; the documented "
            "fixed point moved, so the docstring and this pin are now stale"
        )

    def test_a_constant_initializer_warns_at_build(self, caplog) -> None:
        """A constant codebook is the degenerate case the fixed point makes permanent."""
        import logging

        with caplog.at_level(logging.WARNING, logger="dl"):
            KMeansLayer(4, centroid_initializer="zeros").build((None, 8))

        warnings = [
            record for record in caplog.records
            if record.levelno == logging.WARNING and "coincident" in record.message
        ]
        assert len(warnings) == 1, (
            f"expected exactly one warning naming the coincident-codebook fixed point, "
            f"got {len(warnings)}: {[r.message for r in caplog.records]}"
        )

    def test_a_random_initializer_does_not_warn(self, caplog) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="dl"):
            KMeansLayer(4, centroid_initializer="glorot_normal").build((None, 8))

        assert not [
            record for record in caplog.records
            if record.levelno == logging.WARNING and "coincident" in record.message
        ]


# ------------------------------------------------ the one-time notice (B-14, D-015)

class TestTheInertRegularizerNoticeIsEmittedOnce:
    """B-14: the D-015 anchor says "warn once"; the code warned on EVERY construction.

    Three constructions emitted three warnings, and so did every ``from_config`` and
    every ``clone_model``, so restoring a saved model printed the same notice once per
    layer. The notice is process-wide information, not per-instance information.
    """

    @staticmethod
    def _reset() -> None:
        from dl_techniques.layers.mixtures.base import _reset_announcements

        _reset_announcements()

    def test_three_constructions_emit_one_warning(self, caplog) -> None:
        import logging

        self._reset()
        with caplog.at_level(logging.WARNING, logger="dl"):
            for _ in range(3):
                KMeansLayer(n_clusters=2, centroid_regularizer=keras.regularizers.L2(1.0))

        warnings = [
            record for record in caplog.records
            if record.levelno == logging.WARNING and "centroid_regularizer" in record.message
        ]
        assert len(warnings) == 1, (
            f"expected exactly one warning for three constructions, got {len(warnings)}: "
            f"{[r.message for r in caplog.records]}"
        )

    def test_a_reloaded_config_does_not_warn_again(self, caplog) -> None:
        import logging

        self._reset()
        layer = KMeansLayer(n_clusters=2, centroid_regularizer=keras.regularizers.L2(1.0))

        # caplog captures the WHOLE test item, so drop the first construction's record
        # before measuring what from_config adds.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dl"):
            KMeansLayer.from_config(layer.get_config())

        assert not [
            record for record in caplog.records
            if record.levelno == logging.WARNING and "centroid_regularizer" in record.message
        ], "from_config re-announced a notice the process already saw"

    def test_the_reset_hook_restores_the_notice(self, caplog) -> None:
        """The hook exists so the warning tests are order-independent."""
        import logging

        self._reset()
        with caplog.at_level(logging.WARNING, logger="dl"):
            KMeansLayer(n_clusters=2, centroid_regularizer=keras.regularizers.L2(1.0))
            self._reset()
            KMeansLayer(n_clusters=2, centroid_regularizer=keras.regularizers.L2(1.0))

        warnings = [
            record for record in caplog.records
            if record.levelno == logging.WARNING and "centroid_regularizer" in record.message
        ]
        assert len(warnings) == 2, (
            f"the reset hook did not restore the notice; got {len(warnings)} warnings"
        )


# ------------------------------------- the identity transpose is skipped (B-14)

class TestTheIdentityTransposeIsSkipped:
    """B-14: ``_reshape_for_clustering`` took the no-transpose path for ONE trailing axis.

    The condition was ``len(cluster_axis) == 1 and cluster_axis[0] == rank - 1``, so
    ``cluster_axis=[1, 2]`` on a rank-3 input -- the image-token layout, where the
    transpose permutation is the identity -- still ran a full transpose of the input
    on every call. The general condition is that the forward permutation is the
    identity: ``non_feature_dims + cluster_axis == list(range(rank))``.
    """

    @staticmethod
    def _transpose_calls(layer, inputs):
        calls = []
        original = keras.ops.transpose

        def counting(*args, **kwargs):
            calls.append(args[1] if len(args) > 1 else kwargs.get("axes"))
            return original(*args, **kwargs)

        keras.ops.transpose = counting
        try:
            flat, leading = layer._reshape_for_clustering(inputs)
        finally:
            keras.ops.transpose = original
        return calls, flat, leading

    def test_a_trailing_multi_axis_cluster_takes_the_fast_path(self) -> None:
        layer = KMeansLayer(3, cluster_axis=[1, 2])
        layer.build((None, 4, 16))
        inputs = ops.convert_to_tensor(
            np.random.RandomState(0).normal(size=(2, 4, 16)).astype("float32")
        )

        calls, flat, leading = self._transpose_calls(layer, inputs)

        assert calls == [], f"the identity permutation still transposed: {calls}"
        # non_feature_dims is [0] here, so the batch axis is the only row axis.
        assert tuple(flat.shape) == (2, 64)
        np.testing.assert_array_equal(
            np.array(leading), [2],
            err_msg="the fast path must produce the same leading dims",
        )

    def test_a_leading_cluster_axis_still_transposes(self) -> None:
        layer = KMeansLayer(3, cluster_axis=1)
        layer.build((None, 4, 16))
        inputs = ops.convert_to_tensor(
            np.random.RandomState(1).normal(size=(2, 4, 16)).astype("float32")
        )

        calls, flat, _ = self._transpose_calls(layer, inputs)

        assert calls == [[0, 2, 1]], f"expected the forward permutation, got {calls}"
        assert tuple(flat.shape) == (32, 4)

    def test_the_flat_rows_are_the_same_either_way(self) -> None:
        """The fast path must return exactly the rows the transpose would have."""
        layer = KMeansLayer(3, cluster_axis=[1, 2])
        layer.build((None, 4, 16))
        raw = np.random.RandomState(2).normal(size=(2, 4, 16)).astype("float32")
        inputs = ops.convert_to_tensor(raw)

        _, flat, _ = self._transpose_calls(layer, inputs)

        expected = np.reshape(
            np.transpose(raw, layer.non_feature_dims + layer.cluster_axis), (-1, 64)
        )
        np.testing.assert_array_equal(np.array(flat), expected)


# ----------------------------------------- the prototype initializer (B-03)

class TestThePrototypeInitializerIsNotReplaced:
    """B-03: ``resolve_prototype_initializer`` replaced the caller's initializer.

    An ``OrthonormalInitializer(gain=3.0, seed=7)`` instance went in and a fresh
    ``OrthonormalInitializer(seed=random_seed)`` came out -- a different object, the
    default gain, the caller's seed lost -- and a SUBCLASS instance, the case D-013
    exists to admit, came out as the base class. Separately, ``random_seed`` was
    ignored for every non-orthonormal initializer, although the docstring calls it the
    "Random seed for initialization".
    """

    def test_orthonormal_instance_is_not_replaced(self) -> None:
        from dl_techniques.initializers.orthonormal_initializer import OrthonormalInitializer
        from dl_techniques.layers.mixtures.base import resolve_prototype_initializer

        instance = OrthonormalInitializer(gain=3.0, seed=7)
        resolved = resolve_prototype_initializer(instance, 4, "n_clusters", 16, None)

        assert resolved is instance, "the caller's instance was replaced"
        assert resolved.gain == 3.0
        assert resolved.seed == 7

    def test_orthonormal_subclass_is_preserved(self) -> None:
        from dl_techniques.initializers.orthonormal_initializer import OrthonormalInitializer
        from dl_techniques.layers.mixtures.base import resolve_prototype_initializer

        class Scaled(OrthonormalInitializer):
            pass

        instance = Scaled(gain=2.0, seed=3)
        resolved = resolve_prototype_initializer(instance, 4, "n_clusters", 16, None)

        assert resolved is instance
        assert type(resolved) is Scaled

    def test_an_over_wide_orthonormal_instance_still_falls_back(self) -> None:
        """The feasibility check is the reason D-013 uses isinstance; it must survive."""
        from dl_techniques.initializers.orthonormal_initializer import OrthonormalInitializer
        from dl_techniques.layers.mixtures.base import resolve_prototype_initializer

        instance = OrthonormalInitializer(gain=3.0, seed=7)
        resolved = resolve_prototype_initializer(instance, 32, "n_clusters", 16, None)

        assert isinstance(resolved, keras.initializers.GlorotNormal)

    def test_random_seed_reproduces_build_for_alias_initializers(self) -> None:
        first = KMeansLayer(4, centroid_initializer="glorot_normal", random_seed=1)
        first.build((None, 16))
        second = KMeansLayer(4, centroid_initializer="glorot_normal", random_seed=1)
        second.build((None, 16))

        np.testing.assert_array_equal(
            np.array(first.centroids), np.array(second.centroids),
            err_msg="random_seed did not make an alias initializer reproducible",
        )

    def test_the_stored_initializer_is_not_mutated(self) -> None:
        """The seed is applied to the weight's initializer, not to the config value."""
        layer = KMeansLayer(4, centroid_initializer="glorot_normal", random_seed=1)
        layer.build((None, 16))

        assert layer.centroid_initializer.get_config()["seed"] is None, (
            "build() rewrote the stored initializer, so get_config() would now "
            "serialize a seed the caller never passed"
        )
        assert layer.get_config()["random_seed"] == 1

    def test_an_unseeded_layer_is_unchanged(self) -> None:
        """Without random_seed the initializer is returned exactly as stored."""
        from dl_techniques.layers.mixtures.base import resolve_prototype_initializer

        instance = keras.initializers.get("glorot_normal")
        assert resolve_prototype_initializer(instance, 4, "n_clusters", 16, None) is instance

    def test_an_initializer_without_a_seed_key_is_returned_unchanged(self) -> None:
        from dl_techniques.layers.mixtures.base import resolve_prototype_initializer

        instance = keras.initializers.Constant(0.5)
        resolved = resolve_prototype_initializer(instance, 4, "n_clusters", 16, 1)
        assert resolved is instance


# ------------------------------------------------ cluster_axis intake (B-08)

class TestClusterAxisIntake:
    """B-08: the constructor accepted cluster_axis values that only failed later.

    Measured on a rank-3 input ``(None, 4, 16)``:

    ==========================  ===================================================
    ``cluster_axis``           pre-fix behaviour
    ==========================  ===================================================
    ``[1, 1]``, ``[-1, 2]``    ``build()`` succeeds; the first call dies inside
                              ``transpose`` ("axes must be a valid permutation")
    ``[]``                     ``build()`` succeeds; ``IndexError`` in ``call``
    ``True``                   accepted, and treated as axis 1
    ``np.int64(-1)``           ``TypeError: 'numpy.int64' object is not iterable``
    ``[1.0]``                  "Invalid input shape (None, 4, 16) for cluster axes
                              [1.0]" -- a wrong diagnosis
    ``-5`` (pre-build shape)   ``compute_output_shape`` returns ``(None, 3, 16)``
    ``0`` (pre-build shape)    ``compute_output_shape`` returns ``(3, 4, 16)`` -- the
                              batch axis replaced
    ==========================  ===================================================

    Every one of those must now raise ``ValueError`` at construction or at
    ``build()``, never inside ``call`` and never silently.
    """

    @staticmethod
    def _layer(cluster_axis):
        return KMeansLayer(3, cluster_axis=cluster_axis)

    def test_a_duplicate_axis_is_refused_at_build(self) -> None:
        for cluster_axis in ([1, 1], [-1, 2]):
            layer = self._layer(cluster_axis)
            with pytest.raises(ValueError, match="duplicate"):
                layer.build((None, 4, 16))

    def test_an_empty_axis_list_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="at least one axis"):
            self._layer([])

    def test_a_bool_axis_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="integers"):
            self._layer(True)

    def test_a_float_axis_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="integers"):
            self._layer([1.0])

    def test_a_numpy_integer_axis_is_accepted_and_coerced(self) -> None:
        layer = self._layer(np.int64(-1))
        assert layer.cluster_axis == [-1]
        assert type(layer.cluster_axis[0]) is int
        layer.build((None, 4, 16))
        assert layer.cluster_axis == [2]

    def test_a_tuple_axis_is_accepted(self) -> None:
        layer = self._layer((1, 2))
        assert layer.cluster_axis == [1, 2]
        layer.build((None, 4, 16))
        assert layer.cluster_axis == [1, 2]

    def test_an_out_of_range_axis_is_refused_before_build(self) -> None:
        layer = self._layer(-5)
        with pytest.raises(ValueError, match="Invalid cluster_axis"):
            layer.compute_output_shape((None, 4, 16))

    def test_the_batch_axis_is_refused_before_build(self) -> None:
        layer = self._layer(0)
        with pytest.raises(ValueError) as excinfo:
            layer.compute_output_shape((None, 4, 16))
        message = str(excinfo.value)
        assert "batch axis" in message and "batch independence" in message
        assert "[0]" in message, f"the as-passed axis must be echoed; got {message!r}"

    def test_a_legal_axis_still_reports_its_shape_before_build(self) -> None:
        layer = KMeansLayer(5, cluster_axis=[-2, -1], output_mode="assignments")
        assert layer.compute_output_shape((8, 3, 16)) == (8, 5)

    def test_the_normalization_is_one_function(self) -> None:
        """Both call sites must agree: the pure function is the single source."""
        from dl_techniques.layers.mixtures.base import normalize_cluster_axes

        assert normalize_cluster_axes([-2, -1], 3) == [1, 2]
        assert normalize_cluster_axes([2, 1], 3) == [1, 2]
        assert normalize_cluster_axes([-1], 4) == [3]

    def test_a_dynamic_cluster_axis_reports_the_static_size_rule(self) -> None:
        layer = KMeansLayer(3, cluster_axis=1)
        with pytest.raises(ValueError, match="static size"):
            layer.build((None, None, 16))


# ------------------------------------------------- a frozen layer (B-02)

class TestAFrozenLayerDoesNotMoveItsCodebook:
    """B-02: ``layer.trainable = False`` still moved the centroids.

    Measured pre-fix: a 4-cluster layer over D=16, frozen, called once with
    ``training=True`` moved ``centroids`` by up to 0.018 and wrote the momentum
    buffer. The Keras convention (BatchNormalization) is that a frozen layer runs in
    inference mode, so fine-tuning a model around a frozen codebook silently changed
    the codebook.
    """

    def test_frozen_layer_does_not_update_centroids(self) -> None:
        layer = KMeansLayer(4)
        layer.build((None, 16))
        layer.trainable = False

        x = ops.convert_to_tensor(
            np.random.RandomState(0).normal(size=(8, 16)).astype("float32")
        )
        before = np.array(layer.centroids).copy()
        momentum_before = np.array(layer.centroid_momentum).copy()

        layer(x, training=True)

        np.testing.assert_array_equal(np.array(layer.centroids), before)
        np.testing.assert_array_equal(np.array(layer.centroid_momentum), momentum_before)

    def test_a_trainable_layer_still_updates(self) -> None:
        """The control: the guard must not disable the update for a normal layer."""
        layer = KMeansLayer(4)
        layer.build((None, 16))

        x = ops.convert_to_tensor(
            np.random.RandomState(0).normal(size=(8, 16)).astype("float32")
        )
        before = np.array(layer.centroids).copy()
        layer(x, training=True)

        assert np.abs(np.array(layer.centroids) - before).max() > 0.0

    def test_the_forward_output_of_a_frozen_layer_is_unchanged(self) -> None:
        """Freezing must not change what the layer computes, only what it writes."""
        layer = KMeansLayer(4)
        layer.build((None, 16))
        x = ops.convert_to_tensor(
            np.random.RandomState(1).normal(size=(8, 16)).astype("float32")
        )

        trainable_out = np.array(layer(x, training=False))
        layer.trainable = False
        frozen_out = np.array(layer(x, training=True))

        np.testing.assert_array_equal(trainable_out, frozen_out)


# ------------------------------------------------------- reset semantics (B-10)

class TestResetCentroidsAcceptsAnyArrayLike:
    """B-10: ``reset_centroids`` read ``value.shape`` before converting it.

    ``reset_centroids([[0.0, 1.0], [1.0, 0.0]])`` raised
    ``AttributeError: 'list' object has no attribute 'shape'``, although the method's
    only requirement is the shape.
    """

    def test_a_list_is_accepted(self) -> None:
        layer = KMeansLayer(2)
        layer.build((None, 2))
        layer.reset_centroids([[0.0, 1.0], [1.0, 0.0]])
        np.testing.assert_allclose(
            np.array(layer.centroids), [[0.0, 1.0], [1.0, 0.0]], rtol=0, atol=1e-7
        )

    def test_a_numpy_array_is_still_accepted(self) -> None:
        layer = KMeansLayer(2)
        layer.build((None, 2))
        layer.reset_centroids(np.array([[0.0, 1.0], [1.0, 0.0]], "float32"))
        np.testing.assert_allclose(
            np.array(layer.centroids), [[0.0, 1.0], [1.0, 0.0]], rtol=0, atol=1e-7
        )

    def test_a_wrong_shape_is_still_refused(self) -> None:
        layer = KMeansLayer(2)
        layer.build((None, 2))
        with pytest.raises(ValueError, match="new_centroids must have shape"):
            layer.reset_centroids([[0.0, 1.0, 2.0], [1.0, 0.0, 2.0]])

    def test_an_unbuilt_layer_is_still_refused(self) -> None:
        with pytest.raises(ValueError, match="Layer must be built"):
            KMeansLayer(2).reset_centroids()

    def test_the_reset_scale_is_the_shared_prototype_scale(self) -> None:
        from dl_techniques.layers.mixtures.base import _RESET_PROTOTYPE_SCALE

        assert _RESET_PROTOTYPE_SCALE == 0.1


# ------------------------------------------------- input_spec (B-13)

class TestAShapeMismatchIsReportedByTheLayer:
    """B-13: a built layer called with a different shape failed deep inside an op.

    Measured pre-fix: a K-means built with D=16 and called with D=8 raised
    "Input to reshape is a tensor with 3 values, but the requested shape has 6" from
    ``reshape``; RBF raised "Incompatible shapes: [2,1,8] vs. [3,16]" from ``sub``. The
    layer now declares an ``input_spec``, so Keras reports the mismatch against the
    layer instead.
    """

    def test_a_wrong_feature_width_is_refused(self) -> None:
        layer = KMeansLayer(4)
        layer.build((None, 16))
        with pytest.raises(ValueError) as excinfo:
            layer(ops.zeros((2, 8)))
        message = str(excinfo.value)
        assert "incompatible" in message.lower() or "not equal to the specified" in message, (
            f"the mismatch must be reported by the layer; got {message!r}"
        )

    def test_a_wrong_rank_is_refused(self) -> None:
        layer = KMeansLayer(4)
        layer.build((None, 4, 16))
        with pytest.raises(ValueError):
            layer(ops.zeros((2, 16)))

    def test_a_different_batch_or_non_cluster_axis_is_still_accepted(self) -> None:
        layer = KMeansLayer(4)
        layer.build((None, None, 16))
        # A concrete call with a different batch size and a different non-cluster axis.
        out = layer(ops.zeros((3, 7, 16)))
        assert tuple(out.shape) == (3, 7, 4)

    def test_the_spec_names_the_cluster_axis(self) -> None:
        layer = KMeansLayer(4, cluster_axis=1)
        layer.build((None, 8, 16))
        assert layer.input_spec is not None
        assert layer.input_spec.ndim == 3
        assert layer.input_spec.axes == {1: 8}
