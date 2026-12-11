"""
Comprehensive Tests for Qwen3 Next Model Implementation

This module provides comprehensive tests for the Qwen3 Next model, including:
- Basic functionality tests with hybrid block structure (3x GatedLinearAttentionBlock + 1x GatedAttention)
- Configuration variants optimized for single GPU testing
- Block-level MoE configuration and testing
- Serialization/deserialization with full architecture support
- Factory functions and utilities
- Error handling and edge cases
- Performance validation for hybrid architecture

All tests use small model configurations to keep memory usage low for single GPU environments.
"""

import pytest
import numpy as np
import tempfile
import os
from typing import Dict, Any

import keras

from dl_techniques.models.language.qwen.qwen3_next import (
    Qwen3Next,
    Qwen3NextBlock,
    create_qwen3_next,
)
from dl_techniques.layers.heads.nlp import NLPTaskConfig, NLPTaskType
from dl_techniques.layers.transformers import GatedLinearAttentionBlock

from ..knob_sensitivity_oracle import assert_structural_knob_changes_weights
from .test_qwen3 import QwenIncludeTopCases

class TestQwen3NextModelBasic:
    """Test basic Qwen3 Next model functionality with hybrid block structure."""

    @pytest.fixture
    def tiny_config(self) -> Dict[str, Any]:
        """Create a tiny model configuration for fast testing."""
        return {
            'vocab_size': 1000,
            'hidden_size': 128,
            'num_layers': 2,  # 2 blocks = 8 effective layers (6 DeltaNet + 2 Attention)
            'num_attention_heads': 8,
            'num_key_value_heads': 2,
            'max_seq_len': 512,
            'num_experts': 1,  # No MoE for basic tests
            'num_experts_per_tok': 1,
            'dropout_rate': 0.1,
        }

    @pytest.fixture
    def mini_config_with_moe(self) -> Dict[str, Any]:
        """Create a mini model configuration with MoE for testing."""
        return {
            'vocab_size': 800,
            'hidden_size': 96,
            'num_layers': 3,  # 3 blocks = 12 effective layers
            'num_attention_heads': 6,
            'num_key_value_heads': 2,
            'max_seq_len': 256,
            'num_experts': 4,
            'num_experts_per_tok': 2,
            'moe_intermediate_size': 64,
            'dropout_rate': 0.0,
        }

    @pytest.fixture
    def sample_input(self) -> keras.KerasTensor:
        """Create sample input tensor for testing."""
        return keras.ops.convert_to_tensor(
            np.random.randint(0, 800, size=(2, 32)),
            dtype='int32'
        )

    def test_model_creation(self, tiny_config: Dict[str, Any]):
        """Test basic model creation and initialization."""
        model = Qwen3Next(**tiny_config)

        # Check model attributes
        assert model.vocab_size == tiny_config['vocab_size']
        assert model.hidden_size == tiny_config['hidden_size']
        assert model.num_layers == tiny_config['num_layers']
        assert len(model.blocks) == tiny_config['num_layers']
        assert model.head_dim == tiny_config['hidden_size'] // tiny_config['num_attention_heads']

        # Check embedding layer
        assert model.embeddings.input_dim == tiny_config['vocab_size']
        assert model.embeddings.output_dim == tiny_config['hidden_size']

        # The final norm is the (1 + scale) Qwen3-Next RMSNorm (HF Qwen3NextModel.norm)
        from dl_techniques.layers.norms import Qwen3NextRMSNorm
        assert model.normalization_type == "qwen3_next_rms_norm"
        assert type(model.final_norm) is Qwen3NextRMSNorm

        # Check blocks are Qwen3NextBlock instances
        for i, block in enumerate(model.blocks):
            assert isinstance(block, Qwen3NextBlock), f"Block {i} is not a Qwen3NextBlock"

        # Check LM head
        assert model.lm_head is not None
        assert model.lm_head.units == tiny_config['vocab_size']

    def test_block_structure(self, mini_config_with_moe: Dict[str, Any]):
        """Test that each block has correct structure (3 DeltaNet + 1 Attention)."""
        model = Qwen3Next(**mini_config_with_moe)

        for i, block in enumerate(model.blocks):
            # Check block has correct components
            assert hasattr(block, 'delta_norms'), f"Block {i} missing delta_norms"
            assert hasattr(block, 'delta_layers'), f"Block {i} missing delta_layers"
            assert hasattr(block, 'delta_moe_layers'), f"Block {i} missing delta_moe_layers"
            assert hasattr(block, 'attention_norm'), f"Block {i} missing attention_norm"
            assert hasattr(block, 'attention_layer'), f"Block {i} missing attention_layer"
            assert hasattr(block, 'attention_moe'), f"Block {i} missing attention_moe"

            # Check correct number of delta layers (3)
            assert len(block.delta_norms) == 3, f"Block {i} should have 3 delta norms"
            assert len(block.delta_layers) == 3, f"Block {i} should have 3 delta layers"
            assert len(block.delta_moe_layers) == 3, f"Block {i} should have 3 delta MoE layers"

            # Check delta layers are GatedLinearAttentionBlock
            for j, delta_layer in enumerate(block.delta_layers):
                assert isinstance(delta_layer, GatedLinearAttentionBlock), f"Block {i} delta layer {j} is not GatedLinearAttentionBlock"

            # Check attention layer is GatedAttention
            from dl_techniques.layers.attention.gated_attention import GatedAttention
            assert isinstance(block.attention_layer, GatedAttention), f"Block {i} attention layer is not GatedAttention"

    def test_model_forward_pass(self, tiny_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """Test forward pass through the model."""
        model = Qwen3Next(**tiny_config)

        # Forward pass
        output = model(sample_input)

        # Check output shape
        expected_shape = (sample_input.shape[0], sample_input.shape[1], tiny_config['vocab_size'])
        assert output.shape == expected_shape

        # Check output is not NaN or infinite
        output_np = keras.ops.convert_to_numpy(output)
        assert not np.any(np.isnan(output_np)), "Output contains NaN values"
        assert not np.any(np.isinf(output_np)), "Output contains infinite values"

        # Check output values are reasonable for logits
        assert np.all(np.abs(output_np) < 100), "Logits are too large"

    def test_model_with_moe(self, mini_config_with_moe: Dict[str, Any]):
        """Test model with Mixture of Experts at block level."""
        model = Qwen3Next(**mini_config_with_moe)

        # Check MoE configuration
        assert model.num_experts == mini_config_with_moe['num_experts']
        assert model.num_experts_per_tok == mini_config_with_moe['num_experts_per_tok']

        # Check each block has MoE layers
        for i, block in enumerate(model.blocks):
            # Check delta MoE layers
            for j, delta_moe in enumerate(block.delta_moe_layers):
                if delta_moe is not None:
                    from dl_techniques.layers.moe import MixtureOfExperts
                    assert isinstance(delta_moe, MixtureOfExperts), f"Block {i} delta MoE {j} is not MixtureOfExperts"

            # Check attention MoE layer
            if block.attention_moe is not None:
                from dl_techniques.layers.moe import MixtureOfExperts
                assert isinstance(block.attention_moe,
                                  MixtureOfExperts), f"Block {i} attention MoE is not MixtureOfExperts"

        # Test forward pass with MoE
        sample_input = keras.ops.convert_to_tensor(
            np.random.randint(0, mini_config_with_moe['vocab_size'], size=(2, 24)),
            dtype='int32'
        )
        output = model(sample_input, training=True)

        expected_shape = (2, 24, mini_config_with_moe['vocab_size'])
        assert output.shape == expected_shape

        # Check output quality
        output_np = keras.ops.convert_to_numpy(output)
        assert not np.any(np.isnan(output_np)), "MoE model output contains NaN"
        assert not np.any(np.isinf(output_np)), "MoE model output contains infinite values"

    def test_training_mode(self, tiny_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """Test model behavior in training vs inference mode."""
        tiny_config_with_dropout = tiny_config.copy()
        tiny_config_with_dropout['dropout_rate'] = 0.3
        model = Qwen3Next(**tiny_config_with_dropout)

        # Training mode
        output_train = model(sample_input, training=True)

        # Inference mode
        output_inference = model(sample_input, training=False)

        # Check shapes are the same
        assert output_train.shape == output_inference.shape

        # Convert to numpy for comparison
        output_train_np = keras.ops.convert_to_numpy(output_train)
        output_inference_np = keras.ops.convert_to_numpy(output_inference)

        # With dropout, training and inference should be different
        if tiny_config_with_dropout['dropout_rate'] > 0:
            relative_diff = np.abs(output_train_np - output_inference_np) / (np.abs(output_inference_np) + 1e-8)
            mean_diff = np.mean(relative_diff)
            assert mean_diff > 1e-6, f"Training and inference outputs are too similar with dropout: {mean_diff}"

    def test_dictionary_input_format(self, tiny_config: Dict[str, Any]):
        """Test model handles dictionary input format."""
        model = Qwen3Next(**tiny_config)

        batch_size, seq_len = 2, 32
        input_ids = keras.ops.convert_to_tensor(
            np.random.randint(0, tiny_config['vocab_size'], size=(batch_size, seq_len)),
            dtype='int32'
        )
        attention_mask = keras.ops.ones((batch_size, seq_len), dtype='int32')

        # Test dictionary input
        dict_input = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

        output_dict = model(dict_input)

        # Test tensor input
        output_tensor = model(input_ids, attention_mask=attention_mask)

        # Outputs should be identical
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output_dict),
            keras.ops.convert_to_numpy(output_tensor),
            rtol=1e-6, atol=1e-6,
            err_msg="Dictionary and tensor input should produce identical outputs"
        )

    def test_return_dict_format(self, tiny_config: Dict[str, Any], sample_input: keras.KerasTensor):
        """Test model's return_dict functionality."""
        model = Qwen3Next(**tiny_config)

        # Test return_dict=False (default)
        output_tensor = model(sample_input, return_dict=False)

        # Test return_dict=True
        output_dict = model(sample_input, return_dict=True)
        assert isinstance(output_dict, dict)
        assert 'logits' in output_dict

        # Logits should be identical
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output_tensor),
            keras.ops.convert_to_numpy(output_dict['logits']),
            rtol=1e-6, atol=1e-6,
            err_msg="Tensor and dict return formats should have identical logits"
        )


class TestQwen3NextModelConfigurations:
    """Test various model configurations for single GPU testing."""

    def test_model_variants(self):
        """Test different model variants from MODEL_VARIANTS."""
        # Test tiny variant (smallest)
        model_tiny = Qwen3Next.from_variant("tiny")
        assert model_tiny.vocab_size == 151936
        assert model_tiny.hidden_size == 512
        assert model_tiny.num_layers == 3  # 3 blocks = 12 effective layers
        assert model_tiny.num_experts == 4

        # Test small variant
        model_small = Qwen3Next.from_variant("small")
        assert model_small.vocab_size == 151936
        assert model_small.hidden_size == 1024
        assert model_small.num_layers == 6  # 6 blocks = 24 effective layers
        assert model_small.num_experts == 8

        # Test 80b variant (configuration only, too large to instantiate)
        try:
            model_80b = Qwen3Next.from_variant("80b", num_layers=1, hidden_size=64)  # Override to tiny size
            assert model_80b.vocab_size == 151936
        except Exception:
            pytest.skip("80b variant too large even with overrides")

    def test_different_head_configurations(self):
        """The head layout must reach the attention projections.

        The logits shape is ``(1, 16, vocab_size)`` under every layout, and
        ``model.head_dim == hidden_size // num_attention_heads`` is a knob ECHO
        of a value the constructor computed and stored. The head layout is
        structural -- ``num_key_value_heads`` sets the K/V projection width --
        so the weight-shape signature is the discriminating fact.
        """
        configs = [
            # Standard configuration
            {'num_attention_heads': 8, 'num_key_value_heads': 8, 'hidden_size': 128},
            # Grouped query attention
            {'num_attention_heads': 8, 'num_key_value_heads': 2, 'hidden_size': 128},
            # Extreme GQA
            {'num_attention_heads': 6, 'num_key_value_heads': 1, 'hidden_size': 120},
        ]

        def _build(config):
            model_config = {
                'vocab_size': 500,
                'hidden_size': config['hidden_size'],
                'num_layers': 2,
                'num_attention_heads': config['num_attention_heads'],
                'num_key_value_heads': config['num_key_value_heads'],
                'max_seq_len': 256,
                
                'num_experts': 1,
                'num_experts_per_tok': 1,
            }
            model = Qwen3Next(**model_config)
            model(keras.ops.zeros((1, 16), dtype='int32'))
            return model

        builders = {i: (lambda c=c: _build(c)) for i, c in enumerate(configs)}
        sigs = assert_structural_knob_changes_weights(
            builders, knob="head configuration")
        # Stronger than "different": GQA (config 1) shares K/V across query
        # heads, so at the SAME hidden_size it must hold strictly FEWER
        # parameters than full multi-head attention (config 0).
        params = [sum(int(np.prod(w)) for w in sigs[i]) for i in (0, 1)]
        assert params[1] < params[0], (
            "num_key_value_heads=2 did not shrink the K/V projections relative "
            f"to num_key_value_heads=8: {params[1]} vs {params[0]} parameters"
        )

        for config in configs:
            model_config = {
                'vocab_size': 500,
                'hidden_size': config['hidden_size'],
                'num_layers': 2,
                'num_attention_heads': config['num_attention_heads'],
                'num_key_value_heads': config['num_key_value_heads'],
                'max_seq_len': 256,
                'num_experts': 1,  # No MoE for simplicity
                'num_experts_per_tok': 1,
            }

            model = Qwen3Next(**model_config)
            sample_input = keras.ops.convert_to_tensor(
                np.random.randint(0, 500, size=(1, 16)),
                dtype='int32'
            )
            output = model(sample_input)

            assert output.shape == (1, 16, model_config['vocab_size'])

            # Check head_dim is computed correctly
            expected_head_dim = config['hidden_size'] // config['num_attention_heads']
            assert model.head_dim == expected_head_dim

    def test_different_moe_configurations(self):
        """The MoE layout must reach the parameterisation.

        ``model.num_experts == ...`` and its sibling are knob ECHOES of stored
        kwargs. The expert count is structural: each expert is its own set of
        FFN weights, so the signature and the parameter count carry the claim.
        """
        base_config = {
            'vocab_size': 600,
            'hidden_size': 96,
            'num_layers': 2,
            'num_attention_heads': 6,
            'num_key_value_heads': 2,
            'max_seq_len': 256,
        }

        moe_configs = [
            # No MoE: one dense FFN of width moe_intermediate_size per slot
            # (D-014). Before D-014 a dense block built no FFN, so the default
            # width (1408) went unread; it now has to be set for the order.
            {'num_experts': 1, 'num_experts_per_tok': 1, 'moe_intermediate_size': 64},
            # Small MoE
            {'num_experts': 4, 'num_experts_per_tok': 2, 'moe_intermediate_size': 64},
            # Larger MoE
            {'num_experts': 8, 'num_experts_per_tok': 2, 'moe_intermediate_size': 96},
        ]

        def _build(moe_config):
            model = Qwen3Next(**{**base_config, **moe_config})
            model(keras.ops.zeros((1, 16), dtype='int32'), training=False)
            return model

        builders = {i: (lambda m=m: _build(m)) for i, m in enumerate(moe_configs)}
        sigs = assert_structural_knob_changes_weights(
            builders, knob="MoE configuration")
        # Stronger than "different": more experts means strictly more
        # parameters. A dropped MoE config would leave all three identical.
        params = [sum(int(np.prod(w)) for w in sigs[i]) for i in range(len(moe_configs))]
        assert params == sorted(params) and params[0] < params[-1], (
            f"num_experts did not grow the parameter count: {params}"
        )

        for moe_config in moe_configs:
            config = {**base_config, **moe_config}
            model = Qwen3Next(**config)

            sample_input = keras.ops.convert_to_tensor(
                np.random.randint(0, 600, size=(1, 16)),
                dtype='int32'
            )
            output = model(sample_input, training=True)

            assert output.shape == (1, 16, config['vocab_size'])

            # Check MoE configuration
            assert model.num_experts == moe_config['num_experts']
            assert model.num_experts_per_tok == moe_config['num_experts_per_tok']

    def test_stochastic_depth_configuration(self):
        """Test stochastic depth configuration."""
        config = {
            'vocab_size': 500,
            'hidden_size': 64,
            'num_layers': 3,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'max_seq_len': 256,
            'num_experts': 1,
            'num_experts_per_tok': 1,
            'use_stochastic_depth': True,
            'stochastic_depth_rate': 0.1
        }

        model = Qwen3Next(**config)

        # Check stochastic depth is enabled
        assert model.use_stochastic_depth is True
        assert model.stochastic_depth_rate == 0.1

        # Check blocks have stochastic depth
        for block in model.blocks:
            assert hasattr(block, 'stochastic_depth_layers')

        sample_input = keras.ops.convert_to_tensor(
            np.random.randint(0, 500, size=(2, 16)),
            dtype='int32'
        )

        # Should work in both training and inference
        output_train = model(sample_input, training=True)
        output_inference = model(sample_input, training=False)

        assert output_train.shape == output_inference.shape


class TestQwen3NextModelSerialization:
    """Test model serialization and deserialization."""

    @pytest.fixture
    def serializable_config(self) -> Dict[str, Any]:
        """Create a config for serialization testing."""
        return {
            'vocab_size': 500,
            'hidden_size': 64,
            'num_layers': 2,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'max_seq_len': 256,
            'num_experts': 4,
            'num_experts_per_tok': 2,
            'moe_intermediate_size': 64,
            'dropout_rate': 0.1,
        }

    def test_get_config_completeness(self, serializable_config: Dict[str, Any]):
        """Test that get_config returns all necessary parameters."""
        model = Qwen3Next(**serializable_config)
        config = model.get_config()

        # Check all important parameters are present
        expected_keys = {
            'vocab_size', 'hidden_size', 'num_layers', 'num_attention_heads',
            'num_key_value_heads', 'max_seq_len',
            'num_experts', 'num_experts_per_tok', 'moe_intermediate_size',
            'norm_eps', 'dropout_rate', 'initializer_range',
            'normalization_type', 'ffn_type', 'use_stochastic_depth',
            'stochastic_depth_rate'
        }

        for key in expected_keys:
            assert key in config, f"Missing key in config: {key}"
            assert config[key] == getattr(model, key), f"Config mismatch for {key}"

    def test_serialization_cycle_standard(self, serializable_config: Dict[str, Any]):
        """Test full serialization and deserialization cycle for standard model."""
        # Remove MoE for standard test
        config = serializable_config.copy()
        config['num_experts'] = 1
        config['num_experts_per_tok'] = 1

        # Create original model
        original_model = Qwen3Next(**config)
        sample_input = keras.ops.convert_to_tensor(
            np.random.randint(0, 500, size=(2, 20)),
            dtype='int32'
        )
        original_output = original_model(sample_input)

        # Save and load model
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'qwen3_next_standard_test.keras')
            original_model.save(model_path)
            loaded_model = keras.models.load_model(model_path)

            # Test loaded model
            loaded_output = loaded_model(sample_input)

            # Outputs should be identical
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(original_output),
                keras.ops.convert_to_numpy(loaded_output),
                rtol=1e-6, atol=1e-6,
                err_msg="Original and loaded standard model outputs should match"
            )

    def test_serialization_cycle_moe(self, serializable_config: Dict[str, Any]):
        """Test serialization cycle for MoE model."""
        # Create original MoE model
        original_model = Qwen3Next(**serializable_config)
        sample_input = keras.ops.convert_to_tensor(
            np.random.randint(0, 500, size=(2, 20)),
            dtype='int32'
        )
        original_output = original_model(sample_input, training=False)

        # Save and load model
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'qwen3_next_moe_test.keras')
            original_model.save(model_path)
            loaded_model = keras.models.load_model(model_path)

            # Test loaded model
            loaded_output = loaded_model(sample_input, training=False)

            # Outputs should be very close (some variance due to MoE)
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(original_output),
                keras.ops.convert_to_numpy(loaded_output),
                rtol=1e-5, atol=1e-5,
                err_msg="Original and loaded MoE model outputs should match"
            )

    def test_config_reconstruction(self, serializable_config: Dict[str, Any]):
        """Test model can be reconstructed from config."""
        original_model = Qwen3Next(**serializable_config)
        config = original_model.get_config()

        # Remove base model keys that aren't constructor arguments
        model_keys = {'name', 'trainable', 'dtype'}
        for key in model_keys:
            config.pop(key, None)

        # Create new model from config
        reconstructed_model = Qwen3Next.from_config(config)

        # Test same architecture
        assert reconstructed_model.vocab_size == original_model.vocab_size
        assert reconstructed_model.hidden_size == original_model.hidden_size
        assert reconstructed_model.num_layers == original_model.num_layers
        assert len(reconstructed_model.blocks) == len(original_model.blocks)
        assert reconstructed_model.num_experts == original_model.num_experts


class TestQwen3NextModelFactories:
    """Test factory functions and utilities."""

    def test_main_factory_functionality(self):
        """`create_qwen3_next` returns the class itself, headless or headed."""
        num_labels = 5
        vocab_size = 1000
        batch = {
            "input_ids": keras.ops.convert_to_tensor(
                np.random.randint(0, 151936, size=(2, 32)), dtype='int32'),
            "attention_mask": keras.ops.ones((2, 32), dtype='int32'),
        }

        # 1. A language model from a variant: the class, returning logits
        gen_model = create_qwen3_next("tiny")
        assert type(gen_model) is Qwen3Next
        assert gen_model.include_top is False
        assert gen_model(batch).shape == (2, 32, 151936)

        # 2. A sequence classifier from the same variant: the class, headed
        clf_model = create_qwen3_next(
            "tiny",
            include_top=True,
            task_config=NLPTaskConfig(
                name="clf", task_type=NLPTaskType.TEXT_CLASSIFICATION,
                num_classes=num_labels),
        )
        assert type(clf_model) is Qwen3Next
        assert clf_model.lm_head is None
        assert clf_model(batch).shape == (2, num_labels)

        # 3. Overrides of variant keys reach the model itself
        custom_model = create_qwen3_next(
            "tiny",
            hidden_size=256,  # Override
            num_layers=1,     # Override
            vocab_size=vocab_size
        )
        assert custom_model.hidden_size == 256
        assert custom_model.num_layers == 1
        assert custom_model.vocab_size == vocab_size

        # 4. A custom configuration goes to the class: `Qwen3Next(**config)`
        custom_config = {
            'vocab_size': vocab_size,
            'hidden_size': 128,
            'num_layers': 2,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'max_seq_len': 128,
            'num_experts': 1,
            'num_experts_per_tok': 1,
        }
        dict_model = Qwen3Next(**custom_config)
        assert dict_model.hidden_size == 128
        assert dict_model.vocab_size == vocab_size

    def test_head_knobs_reach_the_task_head(self):
        """Pooling and dropout are the head's own knobs, set at construction."""
        num_labels = 3
        batch = {
            "input_ids": keras.ops.convert_to_tensor(
                np.random.randint(0, 151936, size=(2, 24)), dtype='int32'),
            "attention_mask": keras.ops.ones((2, 24), dtype='int32'),
        }
        clf = NLPTaskConfig(
            name="clf", task_type=NLPTaskType.TEXT_CLASSIFICATION,
            num_classes=num_labels)

        # "mean" pooling through `head_config_overrides`
        mean_pool_model = create_qwen3_next(
            "tiny",
            include_top=True,
            task_config=clf,
            head_config_overrides={"pooling_type": "mean"},
        )
        assert mean_pool_model.task_head.pooling_type == "mean"
        assert mean_pool_model(batch).shape == (2, num_labels)

        # The head's dropout is the task config's `dropout_rate`
        dropout_model = create_qwen3_next(
            "tiny",
            include_top=True,
            task_config=NLPTaskConfig(
                name="clf", task_type=NLPTaskType.TEXT_CLASSIFICATION,
                num_classes=num_labels, dropout_rate=0.5),
        )
        assert dropout_model.task_head.dropout.rate == 0.5

    def test_model_variant_configurations(self):
        """Test that MODEL_VARIANTS have correct configurations."""
        variants = ["tiny", "small", "80b", "80b_a3b"]

        for variant in variants:
            assert variant in Qwen3Next.MODEL_VARIANTS
            config = Qwen3Next.MODEL_VARIANTS[variant]

            # Check required fields
            assert 'vocab_size' in config
            assert 'hidden_size' in config
            assert 'num_layers' in config
            assert 'num_attention_heads' in config
            assert 'num_key_value_heads' in config
            assert 'description' in config

            # Check reasonable values
            assert config['vocab_size'] > 0
            assert config['hidden_size'] > 0
            assert config['num_layers'] > 0
            assert config['num_attention_heads'] > 0
            assert config['num_key_value_heads'] > 0

            # Check head consistency
            assert config['hidden_size'] % config['num_attention_heads'] == 0
            assert config['num_attention_heads'] % config['num_key_value_heads'] == 0


class TestQwen3NextModelErrorHandling:
    """Test error handling and edge cases."""

    def test_invalid_vocab_size(self):
        """Test error handling for invalid vocabulary size."""
        with pytest.raises(ValueError, match="vocab_size must be positive"):
            Qwen3Next(
                vocab_size=0,
                hidden_size=128,
                num_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2
            )

        with pytest.raises(ValueError, match="vocab_size must be positive"):
            Qwen3Next(
                vocab_size=-100,
                hidden_size=128,
                num_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2
            )

    def test_invalid_hidden_size(self):
        """Test error handling for invalid hidden size."""
        with pytest.raises(ValueError, match="hidden_size must be positive"):
            Qwen3Next(
                vocab_size=1000,
                hidden_size=-128,
                num_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2
            )

    def test_mismatched_heads_and_hidden_size(self):
        """Test error handling for mismatched heads and hidden size."""
        with pytest.raises(ValueError, match="hidden_size .* must be divisible by num_attention_heads"):
            Qwen3Next(
                vocab_size=1000,
                hidden_size=129,  # Not divisible by 4
                num_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2
            )

    def test_mismatched_heads_and_kv_heads(self):
        """Test error handling for mismatched heads and KV heads."""
        with pytest.raises(ValueError, match="num_attention_heads .* must be divisible by num_key_value_heads"):
            Qwen3Next(
                vocab_size=1000,
                hidden_size=120,  # Divisible by 6
                num_layers=2,
                num_attention_heads=6,  # NOT divisible by 4
                num_key_value_heads=4
            )

    def test_invalid_num_layers(self):
        """Test error handling for invalid number of layers."""
        with pytest.raises(ValueError, match="num_layers must be positive"):
            Qwen3Next(
                vocab_size=1000,
                hidden_size=128,
                num_layers=0,
                num_attention_heads=4,
                num_key_value_heads=2
            )

    def test_invalid_expert_configuration(self):
        """Test error handling for invalid expert configuration."""
        with pytest.raises(ValueError, match=r"num_experts_per_tok \(\d+\) cannot exceed num_experts \(\d+\)"):
            Qwen3Next(
                vocab_size=1000,
                hidden_size=128,
                num_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_experts=4,
                num_experts_per_tok=8  # More than num_experts
            )

    def test_invalid_dropout_rate(self):
        """Test error handling for invalid dropout rate."""
        with pytest.raises(ValueError, match="dropout_rate must be"):
            Qwen3Next(
                vocab_size=1000,
                hidden_size=128,
                num_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                dropout_rate=1.5  # Invalid > 1.0
            )

    def test_unknown_variant(self):
        """Test error handling for unknown model variant."""
        with pytest.raises(ValueError, match="Unknown variant"):
            Qwen3Next.from_variant('invalid_variant')

    def test_invalid_factory_parameters(self):
        """Test error handling in the main factory function."""
        # A head without a task
        with pytest.raises(ValueError, match="include_top=True needs a task_config"):
            create_qwen3_next("tiny", include_top=True)

        tiny = dict(vocab_size=64, hidden_size=32, num_layers=1,
                    num_attention_heads=4, num_key_value_heads=2,
                    max_seq_len=16, num_experts=1, num_experts_per_tok=1,
                    moe_intermediate_size=64)

        # A class count below 1 is refused at construction, in the config
        # itself or in a dict task_config the model converts
        for count in (0, -1):
            with pytest.raises(ValueError, match="positive integer"):
                NLPTaskConfig(name="clf", task_type=NLPTaskType.TEXT_CLASSIFICATION,
                              num_classes=count)
            with pytest.raises(ValueError, match="positive integer"):
                create_qwen3_next("tiny", **tiny, include_top=True, task_config={
                    "name": "clf", "task_type": "text_classification",
                    "num_classes": count})

        # An unknown pooling type is refused by the head, at construction
        # (plan-2026-10-14T062616-81938e81 D-062; it used to wait for the call)
        with pytest.raises(ValueError, match="pooling_type must be one of"):
            create_qwen3_next(
                "tiny", **tiny, include_top=True,
                task_config=NLPTaskConfig(
                    name="clf", task_type=NLPTaskType.TEXT_CLASSIFICATION,
                    num_classes=3),
                head_config_overrides={"pooling_type": "bogus"})


class TestQwen3NextModelPerformance:
    """Test model performance characteristics for single GPU."""

    def test_effective_layer_counting(self):
        """Test that effective layer count is correct (4 per block)."""
        config = {
            'vocab_size': 500,
            'hidden_size': 64,
            'num_layers': 3,  # 3 blocks
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'max_seq_len': 256,
            'num_experts': 1,
            'num_experts_per_tok': 1,
        }

        model = Qwen3Next(**config)

        # Should have 3 blocks
        assert len(model.blocks) == 3

        # Each block should have 3 delta + 1 attention = 4 effective layers
        total_effective_layers = 0
        for block in model.blocks:
            total_effective_layers += 3  # delta layers
            total_effective_layers += 1  # attention layer

        assert total_effective_layers == 12  # 3 blocks × 4 layers = 12

    def test_moe_parameter_scaling(self):
        """Test MoE increases parameters appropriately."""
        base_config = {
            'vocab_size': 800,
            'hidden_size': 96,
            'num_layers': 2,
            'num_attention_heads': 6,
            'num_key_value_heads': 2,
            'max_seq_len': 256,
        }

        # Model without MoE: one dense FFN per slot, as wide as one expert
        # (D-014; before it the dense block had no FFN and the width was unread).
        config_no_moe = {**base_config, 'num_experts': 1, 'num_experts_per_tok': 1,
                         'moe_intermediate_size': 64}
        model_no_moe = Qwen3Next(**config_no_moe)

        # Model with MoE
        config_with_moe = {
            **base_config,
            'num_experts': 4,
            'num_experts_per_tok': 2,
            'moe_intermediate_size': 64,
        }
        model_with_moe = Qwen3Next(**config_with_moe)

        # Build models
        sample_input = keras.ops.convert_to_tensor(
            np.random.randint(0, 800, size=(1, 16)),
            dtype='int32'
        )
        _ = model_no_moe(sample_input)
        _ = model_with_moe(sample_input)

        # Count parameters
        no_moe_params = sum(keras.ops.size(w) for w in model_no_moe.trainable_variables)
        with_moe_params = sum(keras.ops.size(w) for w in model_with_moe.trainable_variables)

        # MoE should significantly increase parameter count
        assert with_moe_params > no_moe_params

        # But should still be reasonable for single GPU testing
        assert int(with_moe_params) < 3_000_000  # 3M parameter limit

    def test_forward_pass_efficiency(self):
        """Test forward pass runs efficiently."""
        import time

        # Create small efficient model
        model = Qwen3Next.from_variant("tiny")

        # Create input
        inputs = keras.ops.convert_to_tensor(
            np.random.randint(0, model.vocab_size, size=(4, 64)),
            dtype='int32'
        )

        # Warmup
        for _ in range(3):
            _ = model(inputs)

        # Time forward passes
        start_time = time.time()
        num_runs = 10
        for _ in range(num_runs):
            _ = model(inputs)

        avg_time = (time.time() - start_time) / num_runs

        # Should be fast on single GPU
        assert avg_time < 10.0, f"Forward pass too slow: {avg_time:.4f}s"

    def test_different_sequence_lengths(self):
        """Test model handles different sequence lengths efficiently."""
        model = Qwen3Next.from_variant("tiny")

        # Test different sequence lengths
        sequence_lengths = [16, 32, 64, 128, 256, 512]

        for seq_len in sequence_lengths:
            if seq_len <= model.max_seq_len:
                inputs = keras.ops.convert_to_tensor(
                    np.random.randint(0, model.vocab_size, size=(2, seq_len)),
                    dtype='int32'
                )

                output = model(inputs)
                assert output.shape[1] == seq_len

                # Check output quality
                output_np = keras.ops.convert_to_numpy(output)
                assert not np.any(np.isnan(output_np))
                assert not np.any(np.isinf(output_np))

    def test_memory_usage_scaling(self):
        """Test memory usage scaling with model size."""
        configs = [
            # Tiny
            {'hidden_size': 32, 'num_layers': 1, 'num_attention_heads': 4},
            # Small
            {'hidden_size': 64, 'num_layers': 2, 'num_attention_heads': 4},
            # Medium (for single GPU)
            {'hidden_size': 96, 'num_layers': 2, 'num_attention_heads': 6},
        ]

        param_counts = []

        for config in configs:
            base_config = {
                'vocab_size': 500,
                'num_key_value_heads': 2,
                'max_seq_len': 256,
                'num_experts': 1,
                'num_experts_per_tok': 1,
                **config
            }

            model = Qwen3Next(**base_config)

            # Build model
            sample_input = keras.ops.convert_to_tensor(
                np.random.randint(0, 500, size=(1, 16)),
                dtype='int32'
            )
            _ = model(sample_input)

            # Count parameters
            param_count = sum(keras.ops.size(w) for w in model.trainable_variables)
            param_counts.append(int(param_count))

        # Parameters should increase with model size
        assert param_counts[0] < param_counts[1] < param_counts[2]


class TestQwen3NextIntegration:
    """Test integration and end-to-end functionality."""

    def test_end_to_end_training_simulation(self):
        """Test complete training simulation on tiny model."""
        # Create tiny dataset
        batch_size, seq_len = 2, 16
        vocab_size = 1024

        # Create very small model for training test (reduced from "tiny" to fit RTX 4070 GPU)
        model = create_qwen3_next(
            "tiny",
            vocab_size=vocab_size,
            hidden_size=128,
            num_layers=1,
            num_experts=2,
            max_seq_len=64,
        )

        # Compile model
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=1e-3),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy']
        )

        inputs = {
            "input_ids": keras.ops.convert_to_tensor(
                np.random.randint(0, vocab_size, size=(batch_size, seq_len)),
                dtype='int32'
            ),
            "attention_mask": keras.ops.ones((batch_size, seq_len), dtype='int32'),
        }
        targets = keras.ops.convert_to_tensor(
            np.random.randint(0, vocab_size, size=(batch_size, seq_len)),
            dtype='int32'
        )

        # Run a few training steps
        for step in range(3):
            metrics = model.train_on_batch(inputs, targets, return_dict=True)
            loss = float(keras.ops.convert_to_numpy(metrics['loss']))
            assert isinstance(loss, (float, np.floating))
            assert loss >= 0

    def test_model_summary_information(self):
        """Test model summary and logging."""
        model = Qwen3Next.from_variant("tiny")

        # Test summary doesn't crash
        try:
            model.summary()
        except Exception as e:
            pytest.fail(f"Model summary failed: {e}")

        # Test model provides useful info
        assert hasattr(model, 'vocab_size')
        assert hasattr(model, 'hidden_size')
        assert hasattr(model, 'num_layers')
        assert hasattr(model, 'blocks')

        # Check block structure
        assert len(model.blocks) == model.num_layers

        # Each block should be properly configured
        for i, block in enumerate(model.blocks):
            assert hasattr(block, 'dim')
            assert hasattr(block, 'num_heads')
            assert block.dim == model.hidden_size

    def test_attention_mask_functionality(self):
        """Test attention mask is properly handled."""
        model = Qwen3Next.from_variant("tiny")

        batch_size, seq_len = 2, 32
        input_ids = keras.ops.convert_to_tensor(
            np.random.randint(0, model.vocab_size, size=(batch_size, seq_len)),
            dtype='int32'
        )

        # Create attention mask with some padding
        attention_mask = keras.ops.ones((batch_size, seq_len), dtype='int32')
        # Mask out last 8 tokens for second sequence
        attention_mask = keras.ops.scatter_update(
            attention_mask,
            [[1, 24], [1, 25], [1, 26], [1, 27], [1, 28], [1, 29], [1, 30], [1, 31]],
            np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
        )

        # Forward pass with mask
        output_with_mask = model(input_ids, attention_mask=attention_mask)

        # Forward pass without mask
        output_without_mask = model(input_ids)

        # Outputs should be different
        output_diff = keras.ops.mean(keras.ops.abs(output_with_mask - output_without_mask))
        assert float(output_diff) > 1e-6, "Attention mask should affect outputs"


class TestQwen3NextCausalMasking:
    """Qwen3Next is a decoder-only causal LM and must not attend to the future.

    Ported from ``test_qwen3.py::TestQwen3CausalMasking``, which this file had no
    counterpart to. MEASURED 2026-08-21: **the string ``causal`` did not occur
    ANYWHERE in this module** -- ``grep -c -i causal`` returned 0 -- while
    ``Qwen3Next.call`` builds a ``build_causal_attention_mask`` under a comment
    saying "without this every token attended to every future token."

    The one causal-looking fixture in this directory does not close the gap.
    ``test_components.py:148`` builds a ``tf.linalg.band_part`` lower-triangular
    mask, but its only consumer, ``test_forward_pass_with_attention_mask``
    (:328), asserts a SHAPE and non-NaN-ness -- **satisfied identically by that
    mask's own inverse**, i.e. by an anti-causal model.

    ``test_attention_mask_effect`` in this file is the same shape one level up:
    "masked output != unmasked output" is true of ANY mask, an inverted one
    included.

    This is a MISSING GUARD OVER A CORRECT PATH. The leak is exactly 0.0 at HEAD;
    what was absent was anything that would notice if it stopped being.

    Three arms, per the house causal contract:

    1. changing the LAST token must not move ANY earlier logit (exact 0.0);
    2. it must move its OWN logits (else arm 1 is a model ignoring its input);
    3. **negative control** -- the same two sequences pushed through the SAME
       BUILT blocks with an all-ones ATTEND mask must let the perturbation reach
       the prefix. Without arm 3, arm 1's zero could be explained by anything.

    MEASURED (GPU, ``CUDA_VISIBLE_DEVICES=1``): leak ``0.000000e+00``, signal
    ``1.744376e-01``, all-attend control leak ``2.677717e-01``. ``dropout_rate``
    is pinned to 0.0 and ``training=False`` is explicit; a single stochastic draw
    between the two forward passes would make arm 1 nonzero for a reason that has
    nothing to do with masking.
    """

    CFG = {
        'vocab_size': 512,
        'hidden_size': 128,
        'num_layers': 2,
        'num_attention_heads': 8,
        'num_key_value_heads': 2,
        'max_seq_len': 64,
        'num_experts': 1,
        'num_experts_per_tok': 1,
        'dropout_rate': 0.0,
    }
    LAST = 7

    @staticmethod
    def _pair():
        """Two sequences differing ONLY in the final position."""
        a = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int32)
        b = np.array([[1, 2, 3, 4, 5, 6, 7, 99]], dtype=np.int32)
        return a, b

    def _logits(self):
        keras.utils.set_random_seed(1234)
        model = Qwen3Next(**self.CFG)
        a, b = self._pair()
        la = keras.ops.convert_to_numpy(model(a, training=False))
        lb = keras.ops.convert_to_numpy(model(b, training=False))
        return model, la, lb

    def test_future_does_not_affect_past(self):
        _, la, lb = self._logits()
        for pos in range(self.LAST):
            leak = float(np.abs(la[0, pos] - lb[0, pos]).max())
            assert leak == 0.0, (
                f"position {pos} moved by {leak:.6e} when only position "
                f"{self.LAST} changed -- the future is leaking into the past"
            )

    def test_the_probe_is_not_vacuous(self):
        """The perturbation must actually change SOMETHING."""
        _, la, lb = self._logits()
        delta = float(np.abs(la[0, self.LAST] - lb[0, self.LAST]).max())
        assert delta > 1e-3, (
            f"changing position {self.LAST} moved its own logits by only "
            f"{delta:.6e}; the causality assertion above would be vacuous"
        )

    def test_without_the_mask_the_same_tokens_do_leak(self):
        """Negative control: the isolation is due to the MASK, same weights."""
        model, _, _ = self._logits()
        a, b = self._pair()

        def _forward_unmasked(ids):
            h = model.embeddings(ids)
            batch, seq = keras.ops.shape(h)[0], keras.ops.shape(h)[1]
            allow = keras.ops.ones((batch, seq, seq), dtype="bool")
            for block in model.blocks:
                h = block(h, attention_mask=allow, training=False)
            return keras.ops.convert_to_numpy(model.lm_head(model.final_norm(h)))

        ua, ub = _forward_unmasked(a), _forward_unmasked(b)
        leak = float(np.abs(ua[0, :self.LAST] - ub[0, :self.LAST]).max())
        assert leak > 1e-3, (
            f"even with an all-attend mask the prefix did not move (max |delta| "
            f"= {leak:.6e}); the masked run's agreement would then not be "
            f"attributable to the causal mask"
        )



class TestQwen3NextIncludeTop(QwenIncludeTopCases):
    """``Qwen3Next`` with ``include_top`` (1 block: 76 backbone weights, measured).

    The cases are shared with ``Qwen3`` (``test_qwen3.IncludeTopCases``).
    ``num_experts=1``: under sparse top-k routing (2 experts, top 1) a padded
    token moves the real positions' states by about 1e-7, float32 rounding
    from the experts' changed gather sizes, not a leak (measured; see
    ``QWEN3_NEXT_CONFIG`` in ``test_causal_classification_pooling.py``), which
    would blur the exact padding cases here. One expert routes densely: since
    D-014 (plan-2026-10-13T035756-5dd4d94d) it is one dense SwiGLU FFN of width
    ``moe_intermediate_size`` at each of the block's 4 slots, 3 kernels each,
    so the backbone went from 64 weights (no feed-forward at all) to 76.
    """

    CLS = Qwen3Next
    KW = dict(hidden_size=32, num_layers=1, num_attention_heads=4,
              num_key_value_heads=2, max_seq_len=16, num_experts=1,
              num_experts_per_tok=1, moe_intermediate_size=64,
              dropout_rate=0.0)
    FACTORY = staticmethod(create_qwen3_next)
    WRAPPED_NAME = "qwen3_next_backbone"
    N_BACKBONE = 76


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])