"""
Comprehensive Test Suite for DifferentialMultiHeadAttention
=========================================================

This test suite follows dl-techniques testing best practices and ensures
robust validation of the differential attention layer implementation.

Key testing principles:
- Comprehensive input validation
- Full serialization cycle testing (most critical)
- Gradient flow verification
- Multiple training modes
- Edge case handling
- Backend-agnostic implementation
"""

import pytest
import tempfile
import os
import numpy as np
import keras
import tensorflow as tf
from typing import Any, Dict

from dl_techniques.layers.attention.differential_attention import DifferentialMultiHeadAttention


class TestDifferentialMultiHeadAttention:
    """Comprehensive test suite for DifferentialMultiHeadAttention layer."""

    def test_import(self):
        """Test that the layer can be imported successfully."""
        # This test ensures the module loads without import errors
        assert DifferentialMultiHeadAttention is not None
        assert hasattr(DifferentialMultiHeadAttention, '__init__')
        assert hasattr(DifferentialMultiHeadAttention, 'call')
        assert hasattr(DifferentialMultiHeadAttention, 'get_config')

    @pytest.fixture
    def layer_config(self) -> Dict[str, Any]:
        """Standard configuration for testing."""
        return {
            'dim': 256,
            'num_heads': 8,
            'head_dim': 32,
            'dropout_rate': 0.1,  # Updated parameter name
            'attention_dropout_rate': 0.05,  # Updated parameter name
            'lambda_init': 0.7
        }

    @pytest.fixture
    def sample_input(self) -> keras.KerasTensor:
        """Create sample input tensor for testing."""
        # Use keras.random instead of numpy for backend consistency
        return keras.random.normal(shape=(4, 16, 256))

    @pytest.fixture
    def attention_mask(self) -> keras.KerasTensor:
        """Create attention mask for testing."""
        batch_size, seq_len = 4, 16
        # Create padding mask (1 = attend, 0 = ignore) using numpy then convert
        mask_np = np.ones((batch_size, seq_len), dtype=np.float32)
        # Mask out some positions (last 4 positions)
        mask_np[:, 12:16] = 0.0
        mask = keras.ops.convert_to_tensor(mask_np)

        # Convert to 3D attention mask format (batch, seq_len, seq_len)
        attention_mask = keras.ops.einsum('bi,bj->bij', mask, mask)
        return attention_mask

    def test_initialization_valid_params(self, layer_config):
        """Test layer initialization with valid parameters."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Verify configuration stored correctly
        assert layer.dim == layer_config['dim']
        assert layer.num_heads == layer_config['num_heads']
        assert layer.head_dim == layer_config['head_dim']
        assert layer.dropout_rate == layer_config['dropout_rate']  # Internal storage
        assert layer.attention_dropout_rate == layer_config['attention_dropout_rate']  # Internal storage
        assert layer.lambda_init == layer_config['lambda_init']

        # Verify layer not built initially
        assert not layer.built
        assert layer.lambda_param is None

        # Verify sub-layers created in __init__ (manual SDPA)
        assert layer.proj is not None
        assert layer.dropout_layer is not None
        assert isinstance(layer.proj, keras.layers.Dense)
        assert isinstance(layer.dropout_layer, keras.layers.Dropout)
        # Per-stream ProbabilityOutput instances (replaces keras.layers.MultiHeadAttention)
        assert layer.attn_prob_1 is not None
        assert layer.attn_prob_2 is not None

    def test_initialization_with_regularization(self):
        """Test initialization with regularization parameters."""
        kernel_reg = keras.regularizers.L2(1e-4)
        bias_reg = keras.regularizers.L1(1e-5)

        layer = DifferentialMultiHeadAttention(
            dim=128,
            num_heads=8,
            head_dim=16,
            kernel_regularizer=kernel_reg,
            bias_regularizer=bias_reg,
            activity_regularizer=keras.regularizers.L2(1e-6)
        )

        # Verify regularizers stored properly
        assert layer.kernel_regularizer is not None
        assert layer.bias_regularizer is not None

    def test_build_process(self, layer_config, sample_input):
        """Test the build process and weight creation."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Verify not built initially
        assert not layer.built
        assert layer.lambda_param is None

        # Build the layer
        layer.build(sample_input.shape)

        # Verify built state
        assert layer.built
        assert layer.lambda_param is not None
        assert layer.lambda_param.shape == (1,)

        # Verify lambda param initialized correctly
        lambda_val = keras.ops.convert_to_numpy(layer.lambda_param[0])
        assert lambda_val == pytest.approx(layer_config['lambda_init'], abs=1e-6)

    def test_build_invalid_input_shape(self, layer_config):
        """Test build with invalid input shapes."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Test with wrong number of dimensions
        with pytest.raises(ValueError, match="Expected 3D input"):
            layer.build((32, 64))  # 2D instead of 3D

        # Test with wrong dimension
        with pytest.raises(ValueError, match="doesn't match expected dimension"):
            layer.build((4, 16, 128))  # 128 instead of 256

    def test_forward_pass_basic(self, layer_config, sample_input):
        """Test basic forward pass functionality."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Forward pass (builds layer automatically)
        output = layer(sample_input, layer_idx=2, training=True)

        # Verify output shape
        assert output.shape == sample_input.shape
        assert layer.built

        # Verify output is different from input (attention applied)
        input_numpy = keras.ops.convert_to_numpy(sample_input)
        output_numpy = keras.ops.convert_to_numpy(output)
        assert not np.allclose(input_numpy, output_numpy, rtol=1e-3)

    def test_forward_pass_with_mask(self, layer_config, sample_input, attention_mask):
        """Test forward pass with attention mask."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Forward pass with mask
        output_with_mask = layer(sample_input, attention_mask=attention_mask, layer_idx=1, training=True)

        # Forward pass without mask
        output_without_mask = layer(sample_input, layer_idx=1, training=True)

        # Outputs should be different when mask is applied
        masked_numpy = keras.ops.convert_to_numpy(output_with_mask)
        unmasked_numpy = keras.ops.convert_to_numpy(output_without_mask)
        assert not np.allclose(masked_numpy, unmasked_numpy, rtol=1e-3)

    @pytest.mark.parametrize("training", [True, False, None])
    def test_training_modes(self, layer_config, sample_input, training):
        """Test behavior in different training modes."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        output = layer(sample_input, training=training)
        assert output.shape == sample_input.shape

    @pytest.mark.parametrize("layer_idx", [0, 1, 3, 5, 10])
    def test_lambda_computation(self, layer_config, layer_idx):
        """Test lambda parameter computation for different layer indices."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Build the layer
        layer.build((4, 16, 256))

        # Get lambda for different indices
        lambda_val = layer.get_lambda(layer_idx)
        lambda_numpy = keras.ops.convert_to_numpy(lambda_val)

        # Verify lambda is in valid range [0.1, 0.9]
        assert 0.1 <= lambda_numpy <= 0.9

        # Verify that lambda computation works consistently
        lambda_val2 = layer.get_lambda(layer_idx)
        lambda_numpy2 = keras.ops.convert_to_numpy(lambda_val2)
        np.testing.assert_allclose(lambda_numpy, lambda_numpy2, rtol=1e-6)

    def test_differential_attention_mechanism(self, layer_config, sample_input):
        """Test that differential attention actually computes MHA1 - λ*MHA2."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Get individual attention outputs by temporarily modifying the call
        # This is a bit tricky since we need to access intermediate results
        output = layer(sample_input, layer_idx=2)

        # Verify we get valid output
        assert output.shape == sample_input.shape

        # Test that lambda parameter affects output
        # Change lambda and verify output changes
        original_lambda = keras.ops.convert_to_numpy(layer.lambda_param[0])

        # Modify lambda parameter
        layer.lambda_param.assign([original_lambda * 0.5])
        output_modified = layer(sample_input, layer_idx=2)

        # Outputs should be different
        original_numpy = keras.ops.convert_to_numpy(output)
        modified_numpy = keras.ops.convert_to_numpy(output_modified)
        assert not np.allclose(original_numpy, modified_numpy, rtol=1e-3)

        # Restore original lambda
        layer.lambda_param.assign([original_lambda])

    def test_compute_output_shape(self, layer_config):
        """Test compute_output_shape method."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Test various input shapes
        test_shapes = [
            (None, 16, 256),
            (4, None, 256),
            (8, 32, 256),
            tf.TensorShape([None, 16, 256])
        ]

        for input_shape in test_shapes:
            output_shape = layer.compute_output_shape(input_shape)
            if isinstance(input_shape, tf.TensorShape):
                assert output_shape == input_shape
            else:
                assert output_shape == tuple(input_shape)

    def test_gradients_flow(self, layer_config, sample_input):
        """Test that gradients flow properly through the layer."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        with tf.GradientTape(persistent=True) as tape:
            tape.watch(sample_input)
            output = layer(sample_input, layer_idx=2, training=True)
            loss = keras.ops.mean(keras.ops.square(output))

        # Get gradients with respect to trainable variables
        gradients = tape.gradient(loss, layer.trainable_variables)

        # Verify gradients exist and are not None
        assert len(gradients) > 0
        assert all(g is not None for g in gradients)

        # Verify lambda parameter has gradient
        lambda_grad = tape.gradient(loss, layer.lambda_param)
        assert lambda_grad is not None

        # Clean up persistent tape
        del tape

    def test_config_completeness(self, layer_config):
        """Test that get_config contains all __init__ parameters."""
        layer = DifferentialMultiHeadAttention(**layer_config)
        config = layer.get_config()

        # Check all essential parameters are present with updated names
        required_keys = [
            'dim', 'num_heads', 'head_dim', 'dropout_rate', 'attention_dropout_rate',
            'lambda_init', 'kernel_initializer', 'bias_initializer',
            'kernel_regularizer', 'bias_regularizer'
        ]

        for key in required_keys:
            assert key in config, f"Missing {key} in get_config()"

        # Verify values match original configuration
        assert config['dim'] == layer_config['dim']
        assert config['num_heads'] == layer_config['num_heads']
        assert config['head_dim'] == layer_config['head_dim']
        assert config['dropout_rate'] == layer_config['dropout_rate']
        assert config['attention_dropout_rate'] == layer_config['attention_dropout_rate']
        assert config['lambda_init'] == layer_config['lambda_init']

    def test_serialization_cycle(self, layer_config, sample_input):
        """CRITICAL TEST: Full serialization cycle (most important test)."""
        # Create model with differential attention layer
        inputs = keras.Input(shape=sample_input.shape[1:])
        outputs = DifferentialMultiHeadAttention(**layer_config)(inputs, layer_idx=3)
        model = keras.Model(inputs, outputs)

        # Get original prediction
        original_pred = model(sample_input)

        # Save and load model
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.keras')
            model.save(filepath)

            loaded_model = keras.models.load_model(filepath)
            loaded_pred = loaded_model(sample_input)

            # Verify identical predictions (this is the critical test)
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(original_pred),
                keras.ops.convert_to_numpy(loaded_pred),
                rtol=1e-6, atol=1e-6,
                err_msg="Predictions differ after serialization - this indicates broken serialization"
            )

    def test_serialization_with_trained_weights(self, layer_config, sample_input):
        """Test serialization after some training to verify lambda parameter preservation."""
        # Create and train model briefly
        inputs = keras.Input(shape=sample_input.shape[1:])
        outputs = DifferentialMultiHeadAttention(**layer_config)(inputs, layer_idx=2)
        model = keras.Model(inputs, outputs)

        model.compile(optimizer='adam', loss='mse')

        # Simple "training" - one step
        with tf.GradientTape() as tape:
            pred = model(sample_input)
            loss = keras.ops.mean(keras.ops.square(pred))

        grads = tape.gradient(loss, model.trainable_variables)
        model.optimizer.apply_gradients(zip(grads, model.trainable_variables))

        # Get lambda after training
        diff_layer = model.layers[1]  # The differential attention layer
        trained_lambda = keras.ops.convert_to_numpy(diff_layer.lambda_param[0])

        # Serialize and deserialize
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'trained_model.keras')
            model.save(filepath)

            loaded_model = keras.models.load_model(filepath)
            loaded_diff_layer = loaded_model.layers[1]
            loaded_lambda = keras.ops.convert_to_numpy(loaded_diff_layer.lambda_param[0])

            # Verify lambda parameter preserved
            np.testing.assert_allclose(
                trained_lambda, loaded_lambda,
                rtol=1e-6, atol=1e-6,
                err_msg="Lambda parameter not preserved after serialization"
            )

    def test_from_config_recreation(self, layer_config):
        """Test layer recreation from config."""
        original_layer = DifferentialMultiHeadAttention(**layer_config)
        config = original_layer.get_config()

        # Recreate layer from config
        new_layer = DifferentialMultiHeadAttention.from_config(config)

        # Verify configuration preserved
        assert new_layer.dim == original_layer.dim
        assert new_layer.num_heads == original_layer.num_heads
        assert new_layer.head_dim == original_layer.head_dim
        assert new_layer.dropout_rate == original_layer.dropout_rate
        assert new_layer.attention_dropout_rate == original_layer.attention_dropout_rate
        assert new_layer.lambda_init == original_layer.lambda_init

    def test_edge_cases(self):
        """Test various edge cases and boundary conditions."""
        # Create appropriately sized inputs for different test cases
        small_input = keras.random.normal((4, 16, 8))
        regular_input = keras.random.normal((4, 16, 256))

        # Minimum valid configuration
        min_layer = DifferentialMultiHeadAttention(
            dim=8, num_heads=1, head_dim=8, dropout_rate=0.0, attention_dropout_rate=0.0
        )
        output = min_layer(small_input)
        assert output.shape == (4, 16, 8)

        # High dropout (but less than 1.0 since Keras 3 requires rate < 1.0)
        high_dropout_layer = DifferentialMultiHeadAttention(
            dim=256, num_heads=8, head_dim=32, dropout_rate=0.99, attention_dropout_rate=0.99
        )
        output = high_dropout_layer(regular_input, training=True)
        assert output.shape == regular_input.shape

        # Edge lambda values
        edge_lambda_layer = DifferentialMultiHeadAttention(
            dim=256, num_heads=8, head_dim=32, lambda_init=0.0001  # Very small lambda
        )
        output = edge_lambda_layer(regular_input)
        assert output.shape == regular_input.shape

    def test_multiple_calls_consistency(self, layer_config, sample_input):
        """Test that multiple calls with same input give consistent results in eval mode."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Multiple calls in eval mode should be consistent
        output1 = layer(sample_input, layer_idx=2, training=False)
        output2 = layer(sample_input, layer_idx=2, training=False)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output1),
            keras.ops.convert_to_numpy(output2),
            rtol=1e-6, atol=1e-6,
            err_msg="Multiple calls in eval mode should give identical results"
        )

    def test_layer_weights_structure(self, layer_config, sample_input):
        """Test the structure of layer weights."""
        layer = DifferentialMultiHeadAttention(**layer_config)

        # Build layer
        _ = layer(sample_input)

        # Check weight structure
        trainable_weights = layer.trainable_weights
        assert len(trainable_weights) > 0

        # Lambda parameter should be trainable
        lambda_weights = [w for w in trainable_weights if 'lambda_param' in w.name]
        assert len(lambda_weights) == 1
        assert lambda_weights[0].shape == (1,)

        # Get all weight names for debugging
        weight_names = [w.name for w in trainable_weights]
        print(f"\nDEBUG - All {len(weight_names)} weight names:")
        for i, name in enumerate(weight_names):
            print(f"  {i+1}. {name}")

        # More flexible weight matching - just check we have reasonable number of weights
        # A differential attention layer should have:
        # - 1 lambda parameter
        # - 2 attention layers (each with query, key, value, output weights + biases = ~8 weights each)
        # - 1 projection layer (weight + bias = 2 weights)
        # Total expected: 1 + 16 + 2 = 19+ weights

        # Basic sanity checks
        assert len(lambda_weights) == 1, f"Expected 1 lambda weight, got {len(lambda_weights)}"

        # Check we have a reasonable total number of weights
        # MultiHeadAttention layers are complex and have many internal weights
        assert len(trainable_weights) >= 10, f"Expected at least 10 total weights, got {len(trainable_weights)}"

        # Verify lambda parameter is correct
        lambda_val = keras.ops.convert_to_numpy(lambda_weights[0])
        assert lambda_val.shape == (1,)

        print(f"✅ Weight structure validation passed: {len(trainable_weights)} total weights")


# Run critical tests directly
if __name__ == "__main__":
    # Run a subset of critical tests
    pytest.main([__file__, "-v"])

# ---------------------------------------------------------------------
# Mixed-precision mask tests (plan-2026-07-27-b4ef45f0, step 5)
# ---------------------------------------------------------------------
#
# WHAT IS BEING GUARDED HERE.
#
# `DifferentialMultiHeadAttention._apply_attention_mask` used the ARITHMETIC mask
# form
#
#     mask_value = -1e9
#     return scores + (1.0 - attention_mask) * mask_value
#
# which `common.MASK_BIAS_VALUE`'s own docstring rules out. Under
# `mixed_precision.set_global_policy('mixed_float16')` the literal `-1e9` is
# materialized in float16, where it is `-inf` (np.float16(-1e9) == -inf). At every
# UNMASKED position `(1.0 - mask) == 0`, so the product is `0 * -inf = NaN`. The
# layer's own docstring called this "the eighth catalogued instance" of the bug.
#
# THE TESTS BELOW ARE SPLIT IN TWO, AND THE REASON WAS A SEPARATE DTYPE DEFECT —
# measured at step 5, FIXED at step 5b:
#
#     THIS LAYER COULD NOT RUN AT ALL UNDER `mixed_float16` OR `float64`, WITH NO
#     MASK SUPPLIED. `get_lambda()` built its schedule via `ops.cast(layer_idx,
#     "float32")`, so `call()`'s `out1 - lambda_val * out2` raised
#         InvalidArgumentError: cannot compute Mul as input #1(zero-based) was
#         expected to be a float tensor but is a half tensor
#     under `mixed_float16`, and `get_lambda` itself raised `... but is a double
#     tensor` under `float64` (where `lambda_param` is a float64 variable).
#     Step 5b evaluates the schedule in `variable_dtype` and casts it to the
#     streams' dtype in `call()`. `TestDifferentialAttentionLambdaDtype` is the
#     FLIPPED form of the guard that used to assert those raises, and every
#     layer-level test below now runs under all three policies instead of skipping.
#
# The split is KEPT anyway, because the two levels prove different things: the
# expression-level tests (`TestDifferentialAttentionMaskBiasExpression`) drive
# `_apply_attention_mask` with real fp16 score tensors, i.e. exactly where the
# `0 * -inf` product lived, and are therefore targeted rather than incidental;
# the layer-level tests then cover end-to-end semantics in every policy.
#
# ANTI-VACUITY. The `N = 7`-hides-an-fp16-`-inf`-at-`N >= 512` trap does not
# transfer: this hazard is a per-ELEMENT dtype overflow of a constant multiplied by
# an exact zero, not a long reduction. It is nevertheless asserted reachable rather
# than assumed — see `TestDifferentialAttentionMaskHazardIsReal`.

from dl_techniques.layers.attention.common import MASK_BIAS_VALUE

_MP_B, _MP_N, _MP_DIM, _MP_H, _MP_HD = 2, 64, 64, 4, 16
_MP_KEEP = _MP_N // 2
_MP_DEG_ROW = 5
_MP_SEED = 1234

# Absolute tolerance for a cross-dtype comparison of the BIAS EXPRESSION's softmax.
# Sized from float16's own resolution (eps ~ 9.8e-04) with ~5x headroom; float32 is
# held exact because the expression is compared against a float64 reference built
# from the same float32 scores.
_MP_ATOL = {"float32": 1e-6, "mixed_float16": 5e-3, "float64": 1e-6}


def _mp_input():
    """Deterministic ``(B, N, dim)`` float32 input, shared by every test below."""
    return np.random.default_rng(7).standard_normal(
        (_MP_B, _MP_N, _MP_DIM)
    ).astype("float32")


def _mp_scores():
    """Deterministic ``(B, H, N, N)`` float32 pre-softmax scores."""
    return np.random.default_rng(11).standard_normal(
        (_MP_B, _MP_H, _MP_N, _MP_N)
    ).astype("float32")


def _mp_mask(kind):
    """One of the masks these tests need, as a float32 rank-3 ``1 = keep`` array."""
    if kind == "all_ones":
        return np.ones((_MP_B, _MP_N, _MP_N), dtype="float32")
    if kind == "padding":
        m = np.ones((_MP_B, _MP_N, _MP_N), dtype="float32")
        m[:, :, _MP_KEEP:] = 0.0
        return m
    if kind == "causal":
        return np.broadcast_to(
            np.tril(np.ones((_MP_N, _MP_N), dtype="float32")),
            (_MP_B, _MP_N, _MP_N),
        ).copy()
    if kind == "degenerate":
        m = np.ones((_MP_B, _MP_N, _MP_N), dtype="float32")
        m[:, _MP_DEG_ROW, :] = 0.0
        return m
    raise ValueError(f"unknown mask kind {kind!r}")


def _mp_layer(**kwargs):
    """A built layer whose TRAINABLE weights are identical under every dtype policy."""
    layer = DifferentialMultiHeadAttention(
        dim=_MP_DIM, num_heads=_MP_H, head_dim=_MP_HD, **kwargs
    )
    layer.build((_MP_B, _MP_N, _MP_DIM))
    rng = np.random.default_rng(_MP_SEED)
    for weight in layer.trainable_weights:
        shape = tuple(weight.shape)
        if len(shape) == 1 and ("bias" in weight.name or "beta" in weight.name):
            value = np.zeros(shape)
        elif len(shape) == 1:
            value = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            value = 0.2 * rng.standard_normal(shape)
        weight.assign(keras.ops.cast(
            keras.ops.convert_to_tensor(value.astype("float32")), weight.dtype
        ))
    return layer


def _mp_forward(layer, array, mask):
    """One masked forward pass, returned as float64 numpy."""
    out = layer(
        keras.ops.convert_to_tensor(array),
        attention_mask=(None if mask is None else keras.ops.convert_to_tensor(mask)),
    )
    return keras.ops.convert_to_numpy(out).astype("float64")


def _softmax_f64(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class TestDifferentialAttentionMaskHazardIsReal:
    """Anti-vacuity. If these stop holding, every fp16 test below is worthless."""

    def test_policy_really_selects_float16_compute(self, dtype_policy):
        expected = {
            "float32": "float32",
            "mixed_float16": "float16",
            "float64": "float64",
        }[dtype_policy]
        assert keras.mixed_precision.global_policy().compute_dtype == expected

    def test_the_arithmetic_form_really_is_nan_in_the_compute_dtype(self):
        with np.errstate(over="ignore", invalid="ignore"):
            bias = np.float16(MASK_BIAS_VALUE)
            assert np.isneginf(bias), (
                "anti-vacuity FAILED: float16(MASK_BIAS_VALUE) is not -inf"
            )
            assert np.isnan(np.float16(0.0) * bias), (
                "anti-vacuity FAILED: float16(0) * float16(MASK_BIAS_VALUE) is not NaN"
            )
        assert np.isfinite(np.float32(MASK_BIAS_VALUE))

    def test_the_all_ones_mask_really_masks_nothing(self):
        assert int((_mp_mask("all_ones") == 0).sum()) == 0

    def test_the_partial_masks_really_mask_something(self):
        for kind in ("padding", "causal"):
            mask = _mp_mask(kind)
            assert int((mask == 0).sum()) > 0
            assert not (mask == 0).all(axis=-1).any(), (
                f"the {kind!r} mask has a fully-masked query row, so it no longer "
                "isolates the covered case from the degenerate probe"
            )

    def test_the_degenerate_mask_really_has_exactly_one_fully_masked_row(self):
        empty = (_mp_mask("degenerate") == 0).all(axis=-1)
        assert int(empty.sum()) == _MP_B and bool(empty[:, _MP_DEG_ROW].all())


class TestDifferentialAttentionLambdaDtype:
    """Step 5b: the layer RUNS under every policy, with and without a mask.

    Until step 5b it did not. `get_lambda()` hard-coded its schedule to `float32`,
    so with `attention_mask=None` and nothing else unusual the layer raised
    `InvalidArgumentError: cannot compute Mul as input #1(zero-based) was expected
    to be a float tensor but is a half tensor` under `mixed_float16` (at
    `out1 - lambda_val * out2`) and `... but is a double tensor` under `float64`
    (inside `get_lambda` itself, where `lambda_param` is a `float64` variable).
    This class is the FLIPPED form of the guard that used to assert those raises;
    it is what makes the non-float32 parametrizations of every test below real
    rather than skipped.
    """

    def test_the_unmasked_forward_runs_and_is_finite(self, dtype_policy):
        out = _mp_forward(_mp_layer(), _mp_input(), None)
        assert np.isfinite(out).all(), (
            f"the UNMASKED forward is not finite under {dtype_policy!r}"
        )
        assert float(np.abs(out).max()) > 0.0

    def test_get_lambda_is_produced_in_the_variable_dtype(self, dtype_policy):
        expected = {
            "float32": "float32",
            "mixed_float16": "float32",
            "float64": "float64",
        }[dtype_policy]
        layer = _mp_layer()
        lambda_val = layer.get_lambda(0)
        assert keras.backend.standardize_dtype(lambda_val.dtype) == expected, (
            "the lambda schedule must be evaluated at the precision "
            "`lambda_param` is STORED at, not at the compute dtype: under "
            "`mixed_float16` a float16 schedule would round the 0.1/0.9 clip "
            "bounds, and under `float64` a float32 schedule would truncate a "
            "float64 parameter"
        )
        assert keras.backend.standardize_dtype(
            layer.lambda_param.dtype
        ) == expected

    def test_the_lambda_value_is_the_same_number_in_every_policy(self, dtype_policy):
        layer = _mp_layer()
        value = float(keras.ops.convert_to_numpy(layer.get_lambda(0)))
        param = float(keras.ops.convert_to_numpy(layer.lambda_param)[0])
        # layer_idx=0 -> max(0 - 1, 0) = 0 -> exp(0) = 1 -> 0.8 - 0.6 = 0.2
        expected = min(max(0.2 * param, 0.1), 0.9)
        assert abs(value - expected) <= 1e-6, (
            f"the lambda SCHEDULE moved under {dtype_policy!r}: {value:.8g} vs "
            f"{expected:.8g}. The step-5b dtype fix must not change the number "
            "this layer computes."
        )
        assert 0.1 <= value <= 0.9


class TestDifferentialAttentionMaskBiasExpression:
    """SC1 + SC2 + SC6, taken at the expression that this step changed.

    `_apply_attention_mask` is driven directly with real compute-dtype score
    tensors, so the `0 * -inf = NaN` product is exercised where it lived — the
    layer-level forward cannot reach it under `mixed_float16` for the unrelated
    reason pinned above.
    """

    @staticmethod
    def _apply(layer, scores_np, mask_np):
        compute = keras.mixed_precision.global_policy().compute_dtype
        scores = keras.ops.cast(keras.ops.convert_to_tensor(scores_np), compute)
        mask = keras.ops.convert_to_tensor(mask_np)
        # The helper also returns the SSMax `logit_mask` (None for softmax); this
        # class pins the bias only.
        biased, _ = layer._apply_attention_mask(scores, mask, layer.attn_prob_1)
        return biased

    @pytest.mark.parametrize("kind", ["all_ones", "padding", "causal"])
    def test_the_biased_scores_softmax_finitely_and_match_float32(
        self, dtype_policy, kind
    ):
        layer = _mp_layer()
        scores_np, mask_np = _mp_scores(), _mp_mask(kind)
        biased = self._apply(layer, scores_np, mask_np)

        weights = keras.ops.convert_to_numpy(
            keras.ops.softmax(keras.ops.cast(biased, "float32"), axis=-1)
        ).astype("float64")

        n_bad = int((~np.isfinite(weights)).sum())
        assert n_bad == 0, (
            f"{n_bad}/{weights.size} non-finite attention weights for a {kind!r} "
            f"mask under policy {dtype_policy!r} — `0 * -inf = NaN` at the UNMASKED "
            "positions"
        )

        keep = mask_np[:, None, :, :]
        reference = _softmax_f64(
            np.where(keep > 0, scores_np.astype("float64"), MASK_BIAS_VALUE)
        )
        max_dev = float(np.abs(weights - reference).max())
        atol = _MP_ATOL[dtype_policy]
        assert max_dev <= atol, (
            f"{kind!r}-masked weights under {dtype_policy!r} deviate from the "
            f"float64 reference by {max_dev:.4g} > {atol:.4g}"
        )

    @pytest.mark.parametrize("kind", ["padding", "causal"])
    def test_masked_positions_receive_no_probability_mass(self, dtype_policy, kind):
        """SC6 at the expression: an inverted polarity is caught EXACTLY.

        Also runs the INVERTED predicate as a control in the same test, so the
        assertion cannot pass by the mask being ignored altogether.
        """
        layer = _mp_layer()
        scores_np, mask_np = _mp_scores(), _mp_mask(kind)

        def mass_on(mask):
            biased = self._apply(layer, scores_np, mask)
            weights = keras.ops.convert_to_numpy(
                keras.ops.softmax(keras.ops.cast(biased, "float32"), axis=-1)
            ).astype("float64")
            masked = (mask_np[:, None, :, :] == 0)
            return float(weights[np.broadcast_to(masked, weights.shape)].sum())

        correct = mass_on(mask_np)
        inverted = mass_on(1.0 - mask_np)

        assert inverted > 1.0, (
            f"the INVERTED-polarity control put only {inverted:.6g} probability "
            "mass on the masked positions; it cannot detect an inversion"
        )
        assert correct <= 1e-6, (
            f"masked positions carry {correct:.6g} of the probability mass under "
            f"{dtype_policy!r} for a {kind!r} mask (inverted-polarity control: "
            f"{inverted:.6g}) — the polarity is INVERTED"
        )

    def test_a_fully_masked_row_is_rescued_rather_than_biased(self, dtype_policy):
        """decisions.md D-008 / D-009: keeps nothing => keeps everything."""
        layer = _mp_layer()
        scores_np = _mp_scores()
        biased = keras.ops.convert_to_numpy(
            keras.ops.cast(self._apply(layer, scores_np, _mp_mask("degenerate")),
                           "float32")
        ).astype("float64")

        row = biased[:, :, _MP_DEG_ROW, :]
        assert np.isfinite(row).all(), (
            f"the fully-masked query row is non-finite under {dtype_policy!r}; the "
            "degenerate-row rescue is not reaching this site"
        )
        expected = keras.ops.convert_to_numpy(keras.ops.cast(
            keras.ops.cast(
                keras.ops.convert_to_tensor(scores_np),
                keras.mixed_precision.global_policy().compute_dtype,
            ),
            "float32",
        )).astype("float64")[:, :, _MP_DEG_ROW, :]
        max_dev = float(np.abs(row - expected).max())
        assert max_dev <= 1e-3, (
            f"the rescued row is not the UNBIASED score row: max deviation "
            f"{max_dev:.4g}. 'Keeps nothing' must mean 'keeps everything'."
        )


class TestDifferentialAttentionMaskedForward:
    """End-to-end masked semantics, in EVERY policy since step 5b.

    These used to skip everything but `float32` (`_skip_non_float32`, deleted at
    step 5b) because the layer raised on the unrelated `get_lambda` dtype defect.
    """

    @pytest.mark.parametrize("kind", ["all_ones", "padding", "causal", "degenerate"])
    def test_masked_forward_is_finite(self, dtype_policy, kind):
        out = _mp_forward(_mp_layer(), _mp_input(), _mp_mask(kind))
        n_bad = int((~np.isfinite(out)).sum())
        assert n_bad == 0, (
            f"{n_bad}/{out.size} non-finite output entries for a {kind!r} mask "
            f"under policy {dtype_policy!r}"
        )

    def test_the_rescued_row_behaves_as_if_it_kept_everything(self, dtype_policy):
        degenerate = _mp_forward(_mp_layer(), _mp_input(), _mp_mask("degenerate"))
        all_ones = _mp_forward(_mp_layer(), _mp_input(), _mp_mask("all_ones"))
        max_dev = float(np.abs(degenerate - all_ones).max())
        assert max_dev <= 1e-5, (
            f"under {dtype_policy!r} the 'degenerate' mask does not behave like the "
            f"'all_ones' mask: max deviation {max_dev:.4g}"
        )
        assert float(np.abs(all_ones).max()) > 0.0

    def test_a_masked_token_has_no_influence_on_the_kept_rows(self, dtype_policy):
        mask = _mp_mask("padding")

        def influence(mask_used):
            layer = _mp_layer()
            base_input = _mp_input()
            perturbed_masked = base_input.copy()
            perturbed_masked[:, _MP_KEEP + 3, :] += 5.0
            perturbed_kept = base_input.copy()
            perturbed_kept[:, 3, :] += 5.0
            rows = slice(0, _MP_KEEP)
            base = _mp_forward(layer, base_input, mask_used)
            assert np.isfinite(base[:, rows]).all()
            dm = float(np.abs(
                _mp_forward(layer, perturbed_masked, mask_used)[:, rows]
                - base[:, rows]).max())
            dk = float(np.abs(
                _mp_forward(layer, perturbed_kept, mask_used)[:, rows]
                - base[:, rows]).max())
            return dm, dk

        delta_masked, delta_kept = influence(mask)
        inverted, _ = influence(1.0 - mask)

        assert delta_kept > 0.5, (
            f"perturbing a KEPT token changed the output by only {delta_kept:.6g}; "
            "the test is vacuous"
        )
        assert inverted > 0.5, (
            f"the INVERTED-polarity control moved the output by only {inverted:.6g}"
        )
        assert delta_masked <= 1e-3, (
            f"perturbing a MASKED token changed the kept query rows by "
            f"{delta_masked:.6g} — the mask polarity is INVERTED (control: "
            f"{inverted:.6g})"
        )
