"""
Test suite for ConvNextV2 block implementation.

This module provides comprehensive tests for:
- ConvNextV2Block layer initialization and configuration
- Layer behavior under different configurations and parameters
- Output shape computation and validation
- Training vs inference behavior with dropout
- Serialization and deserialization (including build configs)
- Model integration, compilation, and training
- Model save/load functionality (weights and Keras format)
- Global Response Normalization (GRN) feature validation
- Gradient flow and regularization effects
- Edge cases and error handling
- Parametrized testing for various configurations
"""

import pytest
import tensorflow as tf
import numpy as np
import keras
from typing import Dict, Any

from dl_techniques.layers.conv_blocks.convnext_v2_block import ConvNextV2Block


# Test fixtures
@pytest.fixture
def sample_inputs() -> tf.Tensor:
    """Generate sample input tensor."""
    tf.random.set_seed(42)
    return tf.random.normal((2, 32, 32, 64))


@pytest.fixture
def default_params() -> Dict[str, Any]:
    """Default parameters for ConvNextV2Block."""
    return {
        "kernel_size": 7,
        "filters": 64,
        "activation": "gelu",
        "kernel_regularizer": keras.regularizers.L2(0.01),
        "use_bias": True,
        "dropout_rate": 0.1,
        "spatial_dropout_rate": 0.1,
        "use_gamma": True,
        "use_softorthonormal_regularizer": False,
    }


@pytest.fixture
def minimal_params() -> Dict[str, Any]:
    """Minimal parameters for ConvNextV2Block."""
    return {
        "kernel_size": 7,
        "filters": 64,
    }


# ConvNextV2Block tests
def test_block_initialization(default_params: Dict[str, Any]) -> None:
    """Test initialization of ConvNextV2Block."""
    block = ConvNextV2Block(**default_params)

    assert block.kernel_size == default_params["kernel_size"]
    assert block.filters == default_params["filters"]
    assert block.activation_name == default_params["activation"]
    assert block.use_bias == default_params["use_bias"]
    assert block.dropout_rate == default_params["dropout_rate"]
    assert block.spatial_dropout_rate == default_params["spatial_dropout_rate"]
    assert block.use_gamma == default_params["use_gamma"]
    assert block.use_softorthonormal_regularizer == default_params["use_softorthonormal_regularizer"]


def test_block_minimal_initialization(minimal_params: Dict[str, Any]) -> None:
    """Test initialization with minimal parameters."""
    block = ConvNextV2Block(**minimal_params)

    assert block.kernel_size == minimal_params["kernel_size"]
    assert block.filters == minimal_params["filters"]
    assert block.activation_name == "gelu"
    assert block.use_bias is True
    assert block.dropout_rate == 0.0
    assert block.spatial_dropout_rate == 0.0
    assert block.use_gamma is False
    assert block.use_softorthonormal_regularizer is False


def test_block_output_shape(sample_inputs: tf.Tensor, default_params: Dict[str, Any]) -> None:
    """Test if block preserves input shape when using same padding and stride=1."""
    block = ConvNextV2Block(**default_params)
    outputs = block(sample_inputs)

    assert outputs.shape == sample_inputs.shape


def test_block_compute_output_shape(sample_inputs: tf.Tensor, default_params: Dict[str, Any]) -> None:
    """Test compute_output_shape method."""
    block = ConvNextV2Block(**default_params)

    computed_shape = block.compute_output_shape(sample_inputs.shape)
    expected_shape = (sample_inputs.shape[0], sample_inputs.shape[1], sample_inputs.shape[2], default_params["filters"])
    assert computed_shape == expected_shape


def test_block_training_behavior(sample_inputs: tf.Tensor, default_params: Dict[str, Any]) -> None:
    """Test block behavior in training vs inference modes."""
    block = ConvNextV2Block(**default_params)

    # Training mode
    train_output = block(sample_inputs, training=True)

    # Inference mode
    inference_output = block(sample_inputs, training=False)

    # Outputs should be different due to dropout
    assert not np.allclose(train_output.numpy(), inference_output.numpy())


def test_block_without_dropout(sample_inputs: tf.Tensor) -> None:
    """Test block without dropout."""
    block = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        activation="gelu",
        dropout_rate=0.0,  # Explicitly set to 0.0
        spatial_dropout_rate=0.0,  # Explicitly set to 0.0
        use_gamma=True
    )

    # Training and inference outputs should be the same when no dropout is used
    train_output = block(sample_inputs, training=True)
    inference_output = block(sample_inputs, training=False)

    assert np.allclose(train_output.numpy(), inference_output.numpy(), rtol=1e-5, atol=1e-5)


def test_block_with_none_dropout(sample_inputs: tf.Tensor) -> None:
    """Test block with None dropout rates."""
    block = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        activation="gelu",
        dropout_rate=None,  # None instead of 0.0
        spatial_dropout_rate=None,  # None instead of 0.0
        use_gamma=True
    )

    # Training and inference outputs should be the same when no dropout is used
    train_output = block(sample_inputs, training=True)
    inference_output = block(sample_inputs, training=False)

    assert np.allclose(train_output.numpy(), inference_output.numpy(), rtol=1e-5, atol=1e-5)


def test_block_serialization(default_params: Dict[str, Any], sample_inputs: tf.Tensor) -> None:
    """Test serialization of ConvNextV2Block."""
    # Create and build the original block
    original_block = ConvNextV2Block(**default_params)
    original_block.build(sample_inputs.shape)  # Build the layer

    # Get config and recreate from config
    config = original_block.get_config()
    build_config = original_block.get_build_config()

    restored_block = ConvNextV2Block.from_config(config)
    restored_block.build_from_config(build_config)

    # Check if the key properties match
    assert restored_block.kernel_size == original_block.kernel_size
    assert restored_block.filters == original_block.filters
    assert restored_block.activation_name == original_block.activation_name
    assert restored_block.use_bias == original_block.use_bias
    assert restored_block.dropout_rate == original_block.dropout_rate
    assert restored_block.spatial_dropout_rate == original_block.spatial_dropout_rate
    assert restored_block.use_gamma == original_block.use_gamma
    assert restored_block.use_softorthonormal_regularizer == original_block.use_softorthonormal_regularizer

    # Check that both blocks are built
    assert original_block.built
    assert restored_block.built

    # Check that restored block's config has the same keys as original
    restored_config = restored_block.get_config()
    assert set(restored_config.keys()) == set(config.keys())


def test_block_serialization_with_regularizer(default_params: Dict[str, Any], sample_inputs: tf.Tensor) -> None:
    """Test serialization with kernel regularizer."""
    # Create block with regularizer
    regularizer_params = default_params.copy()
    regularizer_params["kernel_regularizer"] = keras.regularizers.L2(0.01)

    original_block = ConvNextV2Block(**regularizer_params)
    original_block.build(sample_inputs.shape)  # Build the layer

    # Get config and recreate from config
    config = original_block.get_config()
    build_config = original_block.get_build_config()

    restored_block = ConvNextV2Block.from_config(config)
    restored_block.build_from_config(build_config)

    # Check that regularizer is properly serialized/deserialized
    assert restored_block.kernel_regularizer is not None
    assert isinstance(restored_block.kernel_regularizer, keras.regularizers.L2)
    assert restored_block.built


def test_block_build_configuration(default_params: Dict[str, Any], sample_inputs: tf.Tensor) -> None:
    """Test get_build_config and build_from_config methods."""
    # Create and build the original block
    original_block = ConvNextV2Block(**default_params)
    original_block.build(sample_inputs.shape)

    # Get build config
    build_config = original_block.get_build_config()

    # Check that build config contains input_shape
    assert "input_shape" in build_config
    assert build_config["input_shape"] == sample_inputs.shape

    # Create new block and build from config
    new_block = ConvNextV2Block(**default_params)
    new_block.build_from_config(build_config)

    # Check that new block is built
    assert new_block.built


@pytest.mark.parametrize("activation", ["relu", "gelu", "swish", "silu"])
def test_block_activations(activation: str, sample_inputs: tf.Tensor) -> None:
    """Test different activation functions."""
    block = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        activation=activation,
        dropout_rate=None,
        spatial_dropout_rate=None
    )

    output = block(sample_inputs)
    assert not tf.reduce_any(tf.math.is_nan(output))


@pytest.mark.parametrize("kernel_size", [3, 5, 7, 9])
def test_different_kernel_sizes(kernel_size: int, sample_inputs: tf.Tensor) -> None:
    """Test different kernel sizes."""
    block = ConvNextV2Block(
        kernel_size=kernel_size,
        filters=64,
        activation="gelu",
        dropout_rate=0.0,
        spatial_dropout_rate=0.0
    )

    output = block(sample_inputs)
    assert output.shape == sample_inputs.shape


@pytest.mark.parametrize("filters", [32, 64, 128, 256])
def test_block_filter_counts(filters: int, sample_inputs: tf.Tensor) -> None:
    """Test different filter counts."""
    block = ConvNextV2Block(
        kernel_size=7,
        filters=filters,
        dropout_rate=0.0,
        spatial_dropout_rate=0.0
    )

    output = block(sample_inputs)

    # Output should have the specified number of filters
    expected_shape = (sample_inputs.shape[0], sample_inputs.shape[1], sample_inputs.shape[2], filters)
    assert output.shape == expected_shape


def test_block_gradient_flow(sample_inputs: tf.Tensor, default_params: Dict[str, Any]) -> None:
    """Test gradient flow through the block."""
    block = ConvNextV2Block(**default_params)

    with tf.GradientTape() as tape:
        output = block(sample_inputs, training=True)
        loss = tf.reduce_mean(output)

    gradients = tape.gradient(loss, block.trainable_variables)

    # Check if gradients exist for all trainable variables
    assert all(g is not None for g in gradients)

    # Check if we have trainable variables
    assert len(block.trainable_variables) > 0


def test_gamma_scaling(sample_inputs: tf.Tensor) -> None:
    """Test the effect of the gamma scaling parameter."""
    # Block with gamma scaling
    with_gamma = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        use_gamma=True,
        dropout_rate=None,  # Disable dropout to ensure deterministic output
        spatial_dropout_rate=None
    )

    # Block without gamma scaling
    without_gamma = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        use_gamma=False,
        dropout_rate=None,  # Disable dropout to ensure deterministic output
        spatial_dropout_rate=None
    )

    # Process the same inputs
    out_with_gamma = with_gamma(sample_inputs)
    out_without_gamma = without_gamma(sample_inputs)

    # Outputs should be different
    assert not np.allclose(out_with_gamma.numpy(), out_without_gamma.numpy())


def test_softorthonormal_regularizer(sample_inputs: tf.Tensor) -> None:
    """Test the effect of soft orthonormal regularizer."""
    # Block with soft orthonormal regularizer
    ortho_block = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        use_softorthonormal_regularizer=True,
        dropout_rate=0.0,
        spatial_dropout_rate=0.0
    )

    # Block without soft orthonormal regularizer
    regular_block = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        use_softorthonormal_regularizer=False,
        dropout_rate=0.0,
        spatial_dropout_rate=0.0
    )

    # Process the same inputs
    ortho_output = ortho_block(sample_inputs)
    regular_output = regular_block(sample_inputs)

    # Both should produce valid outputs
    assert not tf.reduce_any(tf.math.is_nan(ortho_output))
    assert not tf.reduce_any(tf.math.is_nan(regular_output))


def test_model_compilation_and_training(sample_inputs: tf.Tensor, default_params: Dict[str, Any]) -> None:
    """Test compiling and training a model with ConvNextV2Block."""
    inputs = keras.Input(shape=sample_inputs.shape[1:])
    x = ConvNextV2Block(**default_params)(inputs)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(10, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    # Create dummy labels
    labels = tf.random.uniform((sample_inputs.shape[0],), 0, 10, dtype=tf.int32)

    # Test training for one step
    history = model.fit(sample_inputs, labels, epochs=1, verbose=0)
    assert len(history.history["loss"]) == 1


def test_model_save_load_keras_format(sample_inputs: tf.Tensor, default_params: Dict[str, Any], tmp_path) -> None:
    """Test saving and loading a model in Keras format with ConvNextV2Block."""
    # Create a simple model with the block
    inputs = keras.Input(shape=sample_inputs.shape[1:])
    block = ConvNextV2Block(**default_params)
    outputs = block(inputs)
    model = keras.Model(inputs=inputs, outputs=outputs)

    # Generate output before saving
    original_output = model(sample_inputs, training=False).numpy()

    # Save model in Keras format
    save_path = str(tmp_path / "model.keras")
    model.save(save_path)

    # Import all necessary custom objects
    from dl_techniques.layers.regularization.layer_scale import LayerScale
    from dl_techniques.regularizers.soft_orthogonal import SoftOrthonormalConstraintRegularizer
    from dl_techniques.constraints.value_range_constraint import ValueRangeConstraint
    from dl_techniques.layers.norms.global_response_norm import GlobalResponseNormalization

    # Load model with custom objects
    loaded_model = keras.models.load_model(
        save_path,
        custom_objects={
            "ConvNextV2Block": ConvNextV2Block,
            "LayerScale": LayerScale,
            "SoftOrthonormalConstraintRegularizer": SoftOrthonormalConstraintRegularizer,
            "ValueRangeConstraint": ValueRangeConstraint,
            "GlobalResponseNormalization": GlobalResponseNormalization,
        }
    )

    # Generate output after loading
    loaded_output = loaded_model(sample_inputs, training=False).numpy()

    # Outputs should be identical
    assert np.allclose(original_output, loaded_output, rtol=1e-5, atol=1e-5)


def test_error_handling_invalid_input_shape(default_params: Dict[str, Any]) -> None:
    """Test error handling for invalid input shapes."""
    block = ConvNextV2Block(**default_params)

    # Test with 3D input (should raise ValueError)
    with pytest.raises(ValueError, match="Expected 4D input tensor"):
        block.compute_output_shape((32, 32, 64))  # Missing batch dimension

    # Test with 2D input (should raise ValueError)
    with pytest.raises(ValueError, match="Expected 4D input tensor"):
        block.compute_output_shape((32, 64))


def test_model_integration(sample_inputs: tf.Tensor, default_params: Dict[str, Any]) -> None:
    """Test integrating the ConvNextV2Block into a Keras model."""
    inputs = keras.Input(shape=sample_inputs.shape[1:])
    block = ConvNextV2Block(**default_params)
    outputs = block(inputs)

    model = keras.Model(inputs=inputs, outputs=outputs)

    # Test forward pass
    result = model(sample_inputs)
    assert result.shape == sample_inputs.shape


def test_model_save_load(sample_inputs: tf.Tensor, default_params: Dict[str, Any], tmp_path) -> None:
    """Test saving and loading a model with ConvNextV2Block."""
    # Create a simple model with the block
    inputs = keras.Input(shape=sample_inputs.shape[1:])
    block = ConvNextV2Block(**default_params)
    outputs = block(inputs)
    model = keras.Model(inputs=inputs, outputs=outputs)

    # Generate output before saving
    original_output = model(sample_inputs, training=False).numpy()

    # Save model
    save_path = str(tmp_path / "model.weights.h5")
    model.save_weights(save_path)

    # Load model
    model.load_weights(save_path)

    # Generate output after loading
    loaded_output = model(sample_inputs, training=False).numpy()

    # Outputs should be identical
    assert np.allclose(original_output, loaded_output, rtol=1e-5, atol=1e-5)


def test_compute_output_shape_list_input() -> None:
    """Test compute_output_shape with list of shapes."""
    block = ConvNextV2Block(
        kernel_size=7,
        filters=128,
    )

    input_shapes = [(None, 32, 32, 64), (None, 16, 16, 64)]
    output_shapes = block.compute_output_shape(input_shapes)

    expected_shapes = [(None, 32, 32, 128), (None, 16, 16, 128)]
    assert output_shapes == expected_shapes


def test_compute_output_shape_invalid_input() -> None:
    """Test compute_output_shape with invalid input."""
    block = ConvNextV2Block(
        kernel_size=7,
        filters=128,
    )

    with pytest.raises(ValueError, match="Expected 4D input tensor"):
        block.compute_output_shape((32, 32))


def test_constants() -> None:
    """Test that all constants are properly defined."""
    assert ConvNextV2Block.EXPANSION_FACTOR == 4
    assert ConvNextV2Block.INITIALIZER_MEAN == 0.0
    assert ConvNextV2Block.INITIALIZER_STDDEV == 0.02
    assert ConvNextV2Block.LAYERNORM_EPSILON == 1e-6
    assert ConvNextV2Block.GRN_EPSILON == 1e-6
    assert ConvNextV2Block.POINTWISE_KERNEL_SIZE == 1


def test_global_response_normalization_feature(sample_inputs: tf.Tensor) -> None:
    """Test that Global Response Normalization is properly integrated."""
    block = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        dropout_rate=0.0,
        spatial_dropout_rate=0.0
    )

    # Build the block to initialize GRN
    _ = block(sample_inputs)

    # Check that GRN layer exists and is properly configured
    assert hasattr(block, 'grn')
    assert block.grn is not None

    # Verify GRN is built
    assert block.grn.built


def test_grn_vs_no_grn_difference(sample_inputs: tf.Tensor) -> None:
    """Test that GRN makes a difference in the output (key V2 feature)."""
    # Since we can't easily disable GRN in the current implementation,
    # we test that the GRN layer produces different outputs than identity
    block = ConvNextV2Block(
        kernel_size=7,
        filters=64,
        dropout_rate=0.0,
        spatial_dropout_rate=0.0,
        use_gamma=False  # Disable gamma to focus on GRN effect
    )

    # Process inputs
    output = block(sample_inputs)

    # GRN should produce valid, non-NaN outputs
    assert not tf.reduce_any(tf.math.is_nan(output))

    # Outputs should not be identical to inputs (transformation occurred)
    assert not np.allclose(output.numpy(), sample_inputs.numpy())



# ConvNeXt V2 (arXiv 2301.00808, "ConvNeXt V2 / Impact of GRN"): "LayerScale becomes unnecessary when
# GRN is applied and can be removed". facebookresearch/ConvNeXt-V2 models/convnextv2.py Block has no
# gamma, and models/utils.py GRN starts `gamma` and `beta` at zeros, so GRN is the identity at
# initialization. Plan plan-2026-11-03T221936-98b866fb step 10c (D-036). The optional layer scale
# (`use_gamma=True`) takes the ConvNeXt V1 values (D-031 item 2): 1e-6, no cap, no penalty.
PAPER_LAYER_SCALE = 1e-6


def _grn_weights(block: ConvNextV2Block):
    """Return the built GRN's (gamma, beta) as float32 arrays."""
    return (keras.ops.convert_to_numpy(block.grn.gamma),
            keras.ops.convert_to_numpy(block.grn.beta))


def test_a_block_has_no_layer_scale_by_default() -> None:
    """The default builds no `LayerScale`, no `gamma_scale` weight, and says so in its config."""
    from dl_techniques.layers.regularization.layer_scale import LayerScale

    block = ConvNextV2Block(kernel_size=7, filters=16)
    block.build((None, 8, 8, 16))

    assert block.use_gamma is False
    assert block.get_config()["use_gamma"] is False
    assert not any(isinstance(layer, LayerScale) for layer in block._flatten_layers())
    assert [w.path for w in block.weights if "gamma_scale" in w.path] == []


def test_the_grn_gamma_and_beta_start_at_zero() -> None:
    """The block builds its GRN the way the reference does: gamma zeros, beta zeros."""
    block = ConvNextV2Block(kernel_size=7, filters=16)
    block.build((None, 8, 8, 16))
    gamma, beta = _grn_weights(block)

    assert gamma.shape == (1, 1, 1, 64) and beta.shape == (1, 1, 1, 64)
    assert np.all(gamma == 0.0)
    assert np.all(beta == 0.0)


def test_a_fresh_grn_returns_its_input_exactly() -> None:
    """With gamma and beta at zero, GRN adds `0 * (x * norm) + 0` to `x`: identical, atol 0.

    The liveness arm sets gamma away from zero and the same call stops being the identity, so
    the equality above cannot be a probe that cannot see the GRN term.
    """
    block = ConvNextV2Block(kernel_size=7, filters=16)
    block.build((None, 8, 8, 16))
    rng = np.random.default_rng(11)
    x = (rng.normal(size=(2, 8, 8, 64)) * 5.0).astype("float32")

    fresh = keras.ops.convert_to_numpy(block.grn(x))
    assert np.array_equal(fresh, x)

    block.grn.gamma.assign(np.full((1, 1, 1, 64), 0.5, dtype="float32"))
    live = keras.ops.convert_to_numpy(block.grn(x))
    assert not np.allclose(live, x, rtol=0.0, atol=1e-3)


def test_the_grn_layer_default_is_left_alone() -> None:
    """D-031 item 1: the zero init is the block's choice; the layer's own default stays ones."""
    from dl_techniques.layers.norms.global_response_norm import GlobalResponseNormalization

    layer = GlobalResponseNormalization()
    layer.build((None, 4, 4, 8))

    assert np.all(keras.ops.convert_to_numpy(layer.gamma) == 1.0)


def test_a_live_grn_gamma_keeps_the_block_degree_one_homogeneous_and_a_live_beta_does_not() -> None:
    """Bias-free property of the zeros init (I8): `GRN(a * x) == a * GRN(x)` at beta = 0.

    Fresh GRN is the identity, which is homogeneous for any reason, so the check sets gamma live.
    Liveness arm: a non-zero beta is an additive offset, and the same probe reads a large gap.
    """
    block = ConvNextV2Block(kernel_size=7, filters=16)
    block.build((None, 8, 8, 16))
    rng = np.random.default_rng(12)
    x = rng.normal(size=(2, 8, 8, 64)).astype("float32")
    block.grn.gamma.assign(rng.uniform(0.3, 1.0, size=(1, 1, 1, 64)).astype("float32"))

    def relative_gap(alpha: float) -> float:
        fx = keras.ops.convert_to_numpy(block.grn(x))
        f_ax = keras.ops.convert_to_numpy(block.grn(alpha * x))
        return float(np.max(np.abs(f_ax - alpha * fx)) / np.max(np.abs(alpha * fx)))

    assert max(relative_gap(0.5), relative_gap(3.0)) < 1e-4

    block.grn.beta.assign(np.full((1, 1, 1, 64), 0.3, dtype="float32"))
    assert max(relative_gap(0.5), relative_gap(3.0)) > 1e-2


def test_a_bias_free_block_has_no_grn_beta_and_a_biased_block_keeps_it() -> None:
    """D-039: the GRN offset follows the block's `use_bias`; no second switch exists."""
    free = ConvNextV2Block(kernel_size=7, filters=16, use_bias=False)
    free.build((None, 8, 8, 16))
    assert free.grn.use_beta is False and free.grn.beta is None
    assert [w.path for w in free.weights if w.path.endswith("beta")] == []
    assert not any(w.path.endswith("/bias") for w in free.weights)
    assert free.get_config()["use_bias"] is False
    assert "use_beta" not in free.get_config()

    rebuilt = ConvNextV2Block.from_config(free.get_config())
    rebuilt.build((None, 8, 8, 16))
    assert rebuilt.grn.beta is None

    biased = ConvNextV2Block(kernel_size=7, filters=16)
    biased.build((None, 8, 8, 16))
    assert biased.grn.use_beta is True and biased.grn.beta is not None


def _bias_free_block(**overrides) -> ConvNextV2Block:
    params = dict(
        kernel_size=7, filters=16, use_bias=False, normalization_type="batchnorm",
        activation=keras.layers.LeakyReLU(negative_slope=0.1),
    )
    params.update(overrides)
    block = ConvNextV2Block(**params)
    block.build((None, 8, 8, 16))
    return block


def _move_every_weight(block: ConvNextV2Block, seed: int) -> None:
    """Live weights (I8): every kernel perturbed, GRN gamma away from its zero init."""
    rng = np.random.default_rng(seed)
    for w in block.trainable_weights:
        value = keras.ops.convert_to_numpy(w)
        if w is block.grn.gamma:
            value = rng.uniform(0.3, 1.0, size=value.shape).astype("float32")
        else:
            value = value + rng.normal(0.0, 0.2 * (np.std(value) + 1e-3), value.shape).astype("float32")
        w.assign(value)


def _homogeneity_gap(block: ConvNextV2Block, x: np.ndarray, alpha: float) -> float:
    fx = keras.ops.convert_to_numpy(block(x, training=False))
    f_ax = keras.ops.convert_to_numpy(block(alpha * x, training=False))
    return float(np.max(np.abs(f_ax - alpha * fx)) / np.max(np.abs(alpha * fx)))


def test_a_bias_free_block_on_live_weights_is_homogeneous_and_a_planted_beta_breaks_it() -> None:
    """I8 on LIVE weights (not the zero init, which passes for any reason), RED control beside it."""
    block = _bias_free_block()
    rng = np.random.default_rng(3)
    for _ in range(10):  # moves the variance-only norm's running statistic
        block((rng.standard_normal((4, 8, 8, 16)) * 2.0).astype("float32"), training=True)
    _move_every_weight(block, seed=5)
    assert float(np.min(np.abs(keras.ops.convert_to_numpy(block.grn.gamma)))) >= 0.3
    x = (rng.standard_normal((2, 8, 8, 16)) * 2.0).astype("float32")

    assert max(_homogeneity_gap(block, x, a) for a in (0.5, 3.0)) < 1e-4

    block.grn.beta = np.full((1, 1, 1, 64), 0.3, dtype="float32")  # the additive term the old block built
    assert max(_homogeneity_gap(block, x, a) for a in (0.5, 3.0)) > 1e-2


def test_an_archive_that_holds_a_grn_beta_for_a_bias_free_block_is_refused_by_layer_name(tmp_path) -> None:
    """D-039, I9, I10: a file written when every V2 block had a beta cannot load into the fixed block.

    The archive is made the way the old code made it: a bias-free block whose GRN was built with
    its beta (the weights hold a `beta`, the recorded config says `use_bias: false`). Loading it
    must fail naming the GRN layer, never load into a graph without the weight, and no flag
    restores the beta.
    """
    from dl_techniques.layers.norms.global_response_norm import GlobalResponseNormalization

    inputs = keras.Input(shape=(8, 8, 16))
    block = ConvNextV2Block(kernel_size=7, filters=16, use_bias=False, name="blk")
    block.grn = GlobalResponseNormalization(
        epsilon=block.GRN_EPSILON, gamma_initializer="zeros", use_beta=True, name="global_response_norm")
    path = str(tmp_path / "old_bias_free_v2.keras")
    keras.Model(inputs, block(inputs)).save(path)

    with pytest.raises(ValueError, match=r"global_response_norm.*expected 1 variables, but received 2"):
        keras.models.load_model(path, compile=False)


def test_an_archive_written_by_the_fixed_block_loads_exactly(tmp_path) -> None:
    inputs = keras.Input(shape=(8, 8, 16))
    model = keras.Model(inputs, ConvNextV2Block(kernel_size=7, filters=16, use_bias=False, name="blk")(inputs))
    _move_every_weight(model.get_layer("blk"), seed=1)
    x = np.random.default_rng(2).normal(size=(2, 8, 8, 16)).astype("float32")
    path = str(tmp_path / "fixed.keras")
    model.save(path)

    loaded = keras.models.load_model(path, compile=False)

    assert np.array_equal(keras.ops.convert_to_numpy(model(x)), keras.ops.convert_to_numpy(loaded(x)))


def test_the_optional_layer_scale_takes_the_papers_values() -> None:
    """`use_gamma=True` starts at 1e-6 with no constraint and no penalty (V1's values, D-031)."""
    block = ConvNextV2Block(kernel_size=7, filters=16, use_gamma=True)
    block.build((None, 8, 8, 16))

    assert block.gamma_initial_value == PAPER_LAYER_SCALE
    assert block.get_config()["gamma_initial_value"] == PAPER_LAYER_SCALE
    scale = keras.ops.convert_to_numpy(block.gamma.gamma)
    assert scale.shape == (16,) and np.all(scale == np.float32(PAPER_LAYER_SCALE))
    assert block.gamma.constraint is None
    assert block.gamma.regularizer is None
    assert block.gamma.gamma.constraint is None
    assert block.losses == []


def test_an_explicit_layer_scale_value_is_still_honoured() -> None:
    block = ConvNextV2Block(kernel_size=7, filters=16, use_gamma=True, gamma_initial_value=0.25)
    block.build((None, 8, 8, 16))

    assert np.all(keras.ops.convert_to_numpy(block.gamma.gamma) == np.float32(0.25))


@pytest.mark.parametrize(
    "removed", ["GAMMA_L2_REGULARIZATION", "GAMMA_INITIAL_VALUE", "GAMMA_MIN_VALUE", "GAMMA_MAX_VALUE"]
)
def test_the_old_layer_scale_constants_are_gone(removed: str) -> None:
    """Nothing keeps the cap, the floor, the penalty or the old init reachable (no shim)."""
    assert not hasattr(ConvNextV2Block, removed)


# What a V2 block saved before step 10c wrote into its archive: every constructor argument at the
# value the old default had (layer scale on, started at 1.0).
OLD_ARCHIVE_BLOCK_CONFIG = {
    "kernel_size": 7,
    "filters": 8,
    "activation": "gelu",
    "kernel_regularizer": None,
    "use_bias": True,
    "dropout_rate": 0.0,
    "spatial_dropout_rate": 0.0,
    "use_gamma": True,
    "gamma_initial_value": 1.0,
    "use_softorthonormal_regularizer": False,
    "depthwise_initializer": None,
    "depthwise_regularizer": None,
    "normalization_type": "layernorm",
}


def _old_archive_model(tmp_path):
    """Build, fill with non-initial weights and save a one-block model from the old config."""
    rng = np.random.default_rng(3)
    inputs = keras.Input(shape=(8, 8, 8))
    block = ConvNextV2Block.from_config(dict(OLD_ARCHIVE_BLOCK_CONFIG, name="blk"))
    model = keras.Model(inputs, block(inputs))
    for variable in model.weights:
        variable.assign(rng.normal(scale=0.3, size=variable.shape).astype("float32"))
    batch = rng.normal(size=(2, 8, 8, 8)).astype("float32")
    expected = keras.ops.convert_to_numpy(model(batch, training=False))
    path = str(tmp_path / "old.keras")
    model.save(path)
    return path, batch, expected


def test_an_old_archive_reloads_its_own_graph_and_predicts_exactly(tmp_path) -> None:
    """The archive's config records `use_gamma: true` and `gamma_initial_value: 1.0`: it rebuilds
    that graph, restores the layer scale and the GRN gamma (non-zero, away from both inits), and
    predicts the same numbers. The default changed; a recorded value still wins."""
    path, batch, expected = _old_archive_model(tmp_path)
    reloaded = keras.models.load_model(path)
    block = reloaded.get_layer("blk")

    assert block.use_gamma is True and block.gamma_initial_value == 1.0
    assert block.gamma.constraint is None
    assert not np.allclose(keras.ops.convert_to_numpy(block.grn.gamma), 0.0)
    assert np.array_equal(keras.ops.convert_to_numpy(reloaded(batch, training=False)), expected)


def test_an_archive_that_needs_the_layer_scale_but_does_not_record_it_is_refused_by_layer_name(
        tmp_path) -> None:
    """A model that depended on the old default `use_gamma=True` without recording it would
    rebuild without a layer scale. Its weight file still holds one: the load fails naming the
    layer, and nothing falls back to the old default (I9, I10)."""
    import json
    import zipfile

    path, _, _ = _old_archive_model(tmp_path)
    stripped = str(tmp_path / "stripped.keras")
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(stripped, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "config.json":
                config = json.loads(data)

                def drop(node):
                    if isinstance(node, dict):
                        if node.get("class_name", "").endswith("ConvNextV2Block"):
                            node["config"]["use_gamma"] = False
                        for value in node.values():
                            drop(value)
                    elif isinstance(node, list):
                        for value in node:
                            drop(value)

                drop(config)
                data = json.dumps(config)
            target.writestr(name, data)

    with pytest.raises(ValueError, match="no_gamma"):
        keras.models.load_model(stripped)


class TestDepthwiseInitRegularizer:
    """Tests for the depthwise_initializer / depthwise_regularizer pass-through (Step 1)."""

    CHANNELS = 16
    KERNEL = 7

    def _build_block(self, **overrides):
        params = dict(kernel_size=self.KERNEL, filters=self.CHANNELS)
        params.update(overrides)
        block = ConvNextV2Block(**params)
        block.build((None, 32, 32, self.CHANNELS))
        return block

    def test_off_path_byte_identical_no_kernel_reg(self) -> None:
        """SC2: params unset (None) reproduces TruncatedNormal(0,0.02) + None regularizer."""
        block = self._build_block()
        dw_cfg = block.conv_1.get_config()

        init = dw_cfg["depthwise_initializer"]
        assert init["class_name"] == "TruncatedNormal"
        assert init["config"]["mean"] == 0.0
        assert init["config"]["stddev"] == 0.02

        # No kernel_regularizer -> deepcopy(None) -> None
        assert dw_cfg["depthwise_regularizer"] is None

    def test_off_path_byte_identical_with_kernel_reg(self) -> None:
        """SC2: with kernel_regularizer set and depthwise params unset, the depthwise
        regularizer equals deepcopy(kernel_regularizer)."""
        block = self._build_block(kernel_regularizer=keras.regularizers.L2(0.01))
        dw_cfg = block.conv_1.get_config()

        init = dw_cfg["depthwise_initializer"]
        assert init["class_name"] == "TruncatedNormal"
        assert init["config"]["mean"] == 0.0
        assert init["config"]["stddev"] == 0.02

        reg = dw_cfg["depthwise_regularizer"]
        assert reg is not None
        assert reg["class_name"] == "L2"
        assert np.isclose(reg["config"]["l2"], 0.01)

    def test_on_path_orthonormal_unit_norm_and_roundtrip(self, tmp_path) -> None:
        """SC3: Orthogonal(gain=1.0) init + L2 regularizer; unit-norm kernel; .keras round-trip."""
        block = ConvNextV2Block(
            kernel_size=self.KERNEL,
            filters=self.CHANNELS,
            depthwise_initializer=keras.initializers.Orthogonal(gain=1.0),
            depthwise_regularizer=keras.regularizers.L2(1e-4),
        )
        inputs = keras.Input(shape=(32, 32, self.CHANNELS))
        outputs = block(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)

        x = tf.random.normal((2, 32, 32, self.CHANNELS))
        original_output = model(x, training=False).numpy()

        # Depthwise kernel flattens to a single column -> unit norm under Orthogonal(gain=1.0)
        dw_kernel = block.conv_1.get_weights()[0]
        assert np.isclose(np.linalg.norm(dw_kernel.reshape(-1)), 1.0, atol=1e-3)

        # The depthwise regularizer override is carried on the sub-layer
        dw_cfg = block.conv_1.get_config()
        assert dw_cfg["depthwise_regularizer"]["class_name"] == "L2"

        # get_config re-emits the serialized override; round-trips through from_config
        cfg = block.get_config()
        assert cfg["depthwise_initializer"]["class_name"] == "Orthogonal"
        assert cfg["depthwise_regularizer"]["class_name"] == "L2"
        rebuilt = ConvNextV2Block.from_config(cfg)
        assert isinstance(rebuilt.depthwise_initializer, keras.initializers.Orthogonal)
        assert isinstance(rebuilt.depthwise_regularizer, keras.regularizers.L2)

        # Full .keras save/load round-trip
        save_path = str(tmp_path / "model.keras")
        model.save(save_path)
        loaded_model = keras.models.load_model(save_path)
        loaded_output = loaded_model(x, training=False).numpy()
        assert np.allclose(original_output, loaded_output, atol=1e-4)

    def test_unsupported_repo_initializers_raise(self) -> None:
        """SC4 (D-002): repo 2D-only orthonormal initializers RAISE on a 4-D depthwise kernel."""
        from dl_techniques.initializers import OrthonormalInitializer, HeOrthonormalInitializer

        with pytest.raises(ValueError):
            self._build_block(depthwise_initializer=OrthonormalInitializer())

        with pytest.raises(ValueError):
            self._build_block(depthwise_initializer=HeOrthonormalInitializer())


class TestActivationSerialization:
    """Tests for layer-instance activation serialization + string backward-compat (Step 1/2).

    Guards that an `activation=keras.layers.LeakyReLU(negative_slope=0.1)` *instance*
    survives `get_config`/`from_config` and a full `.keras` save/load, while a plain
    string activation (e.g. ``"gelu"``) keeps serializing as the raw string (byte-identical
    backward compat with existing checkpoints).
    """

    CHANNELS = 8
    KERNEL = 7

    def _input(self):
        np.random.seed(0)
        return np.random.randn(2, 8, 8, self.CHANNELS).astype("float32")

    def _build_block(self, **overrides):
        params = dict(
            kernel_size=self.KERNEL,
            filters=self.CHANNELS,
            dropout_rate=0.0,
            spatial_dropout_rate=0.0,
        )
        params.update(overrides)
        return ConvNextV2Block(**params)

    def test_leaky_relu_instance_get_config_roundtrip(self) -> None:
        """LeakyReLU(0.1) instance: get_config emits a dict; from_config rebuilds equal block."""
        x = self._input()
        block = self._build_block(activation=keras.layers.LeakyReLU(negative_slope=0.1))
        out_a = block(x, training=False).numpy()

        config = block.get_config()
        assert isinstance(config["activation"], dict)

        rebuilt = ConvNextV2Block.from_config(config)
        # Share weights so outputs are comparable (config alone carries no weights).
        rebuilt.build((None, 8, 8, self.CHANNELS))
        rebuilt.set_weights(block.get_weights())
        out_b = rebuilt(x, training=False).numpy()

        assert np.allclose(out_a, out_b, atol=1e-6)

    def test_leaky_relu_instance_keras_save_load(self, tmp_path) -> None:
        """Full .keras save/load with LeakyReLU(0.1); blocks are registered, no custom_objects."""
        x = self._input()
        inputs = keras.Input(shape=(8, 8, self.CHANNELS))
        block = self._build_block(activation=keras.layers.LeakyReLU(negative_slope=0.1))
        outputs = block(inputs)
        model = keras.Model(inputs=inputs, outputs=outputs)

        original_output = model(x, training=False).numpy()

        save_path = str(tmp_path / "m.keras")
        model.save(save_path)
        reloaded = keras.models.load_model(save_path)
        loaded_output = reloaded(x, training=False).numpy()

        assert np.allclose(original_output, loaded_output, atol=1e-5)

    def test_slope_threaded_through_activation(self) -> None:
        """Two blocks differing only in LeakyReLU negative_slope produce different outputs,
        proving the alpha is actually threaded into the activation."""
        x = self._input()
        block_a = self._build_block(activation=keras.layers.LeakyReLU(negative_slope=0.1))
        block_b = self._build_block(activation=keras.layers.LeakyReLU(negative_slope=0.5))

        block_a.build((None, 8, 8, self.CHANNELS))
        block_b.build((None, 8, 8, self.CHANNELS))
        # Identical weights -> any output difference is due to the activation slope alone.
        block_b.set_weights(block_a.get_weights())

        out_a = block_a(x, training=False).numpy()
        out_b = block_b(x, training=False).numpy()

        assert not np.allclose(out_a, out_b, atol=1e-6)

    def test_string_activation_backward_compat(self) -> None:
        """Default (gelu) and explicit string activations serialize as the raw string, not a dict."""
        default_block = self._build_block()
        default_cfg = default_block.get_config()
        assert default_cfg["activation"] == "gelu"
        assert not isinstance(default_cfg["activation"], dict)

        relu_block = self._build_block(activation="relu")
        relu_cfg = relu_block.get_config()
        assert relu_cfg["activation"] == "relu"
        assert not isinstance(relu_cfg["activation"], dict)


class TestNormalizationTypeOption:
    """Step 10b: additive ``normalization_type`` ('layernorm' default | 'batchnorm').

    The 'batchnorm' branch swaps the pre-activation LayerNorm slot for the
    variance-only ``BiasFreeBatchNorm`` (D-001/D-003/D-004); the V2 GRN path is
    untouched by this param. Covers: build/forward, ``get_config`` round-trip,
    byte-identical default (LayerNormalization named "layer_norm"), invalid-value
    ValueError, INFERENCE homogeneity of a LeakyReLU(0.1) + use_bias=False
    batchnorm block (the GRN is set live first: it starts at gamma=0, beta=0, the
    identity, which would make the probe vacuous), and a ``.keras`` round-trip. All homogeneity / round-trip checks run at
    ``training=False`` on CPU.
    """

    CHANNELS = 16
    KERNEL = 7

    def _build(self, **overrides):
        params = dict(
            kernel_size=self.KERNEL, filters=self.CHANNELS,
            dropout_rate=0.0, spatial_dropout_rate=0.0,
        )
        params.update(overrides)
        block = ConvNextV2Block(**params)
        block.build((None, 8, 8, self.CHANNELS))
        return block

    def test_batchnorm_builds_and_forwards(self) -> None:
        from dl_techniques.layers.norms.bias_free_batch_norm import BiasFreeBatchNorm
        block = self._build(normalization_type="batchnorm")
        assert isinstance(block.norm, BiasFreeBatchNorm)
        x = np.random.RandomState(0).randn(2, 8, 8, self.CHANNELS).astype("float32")
        y = block(x, training=False).numpy()
        assert y.shape == (2, 8, 8, self.CHANNELS)
        assert not np.any(np.isnan(y))

    def test_default_is_layernorm_named_layer_norm(self) -> None:
        block = self._build()  # default 'layernorm'
        assert isinstance(block.norm, keras.layers.LayerNormalization)
        assert block.norm.name == "layer_norm"
        # The 'batchnorm' branch keeps the SAME layer name for checkpoint compat.
        bn = self._build(normalization_type="batchnorm")
        assert bn.norm.name == "layer_norm"

    def test_get_config_round_trips_normalization_type(self) -> None:
        block = self._build(normalization_type="batchnorm")
        cfg = block.get_config()
        assert cfg["normalization_type"] == "batchnorm"
        rebuilt = ConvNextV2Block.from_config(cfg)
        assert rebuilt.normalization_type == "batchnorm"
        # Default omitted -> serializes as 'layernorm'.
        assert self._build().get_config()["normalization_type"] == "layernorm"

    def test_invalid_normalization_type_raises(self) -> None:
        with pytest.raises(ValueError, match="normalization_type"):
            ConvNextV2Block(kernel_size=7, filters=16, normalization_type="rmsnorm")

    def test_batchnorm_block_homogeneous_at_inference(self) -> None:
        block = self._build(
            normalization_type="batchnorm",
            activation=keras.layers.LeakyReLU(negative_slope=0.1),
            use_bias=False,
        )
        shape = (4, 8, 8, self.CHANNELS)
        rng = np.random.default_rng(4)
        # A fresh GRN is the identity (gamma 0): a live gamma makes the probe see the GRN term.
        block.grn.gamma.assign(np.full(block.grn.gamma.shape, 0.5, dtype="float32"))
        # Populate running_var so the inference statistic is data-meaningful.
        for _ in range(20):
            block((rng.standard_normal(shape) * 2.0).astype("float32"), training=True)

        x = (rng.standard_normal(shape) * 2.0).astype("float32")
        fx = block(x, training=False).numpy()
        max_rel = 0.0
        for alpha in (0.5, 2.0):
            f_ax = block(alpha * x, training=False).numpy()
            denom = max(float(np.max(np.abs(alpha * fx))), 1e-8)
            rel = float(np.max(np.abs(f_ax - alpha * fx)) / denom)
            max_rel = max(max_rel, rel)
        assert max_rel < 1e-3, (
            f"batchnorm block (LeakyReLU, use_bias=False) not degree-1 homogeneous "
            f"at inference: max rel_err={max_rel:.3e}"
        )

    def test_batchnorm_block_keras_round_trip(self, tmp_path) -> None:
        inputs = keras.Input(shape=(8, 8, self.CHANNELS))
        block = ConvNextV2Block(
            kernel_size=self.KERNEL, filters=self.CHANNELS,
            normalization_type="batchnorm",
            activation=keras.layers.LeakyReLU(negative_slope=0.1),
            use_bias=False, dropout_rate=0.0, spatial_dropout_rate=0.0,
        )
        outputs = block(inputs)
        model = keras.Model(inputs, outputs)
        rng = np.random.default_rng(6)
        for _ in range(10):
            model((rng.standard_normal((2, 8, 8, self.CHANNELS)) * 2.0).astype("float32"),
                  training=True)
        x = (rng.standard_normal((2, 8, 8, self.CHANNELS)) * 2.0).astype("float32")
        y_before = model(x, training=False).numpy()

        save_path = str(tmp_path / "block_bn.keras")
        model.save(save_path)
        loaded = keras.models.load_model(save_path)
        y_after = loaded(x, training=False).numpy()
        assert np.allclose(y_before, y_after, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__])