# Qwen3 Next: Mixture of Experts Language Model

An implementation of the Qwen3 Next architecture featuring Mixture of Experts (MoE) with the correct block structure: 3x Gated DeltaNet + 1x Gated Attention per block, each with individual Qwen3-Next RMSNorm (`qwen3_next_rms_norm`) and MoE layers.

## Overview

Qwen3 Next represents an advancement in transformer architecture by incorporating both Mixture of Experts and novel attention mechanisms. The model uses a unique block structure that combines linear-complexity Gated DeltaNet layers with traditional Gated Attention, achieving high parameter counts while maintaining computational efficiency through sparse activation patterns.

### Key Architecture Features

- **Hybrid Block Structure**: Each block contains 3x Gated DeltaNet + 1x Gated Attention layers
- **Sparse Mixture of Experts**: `80b_a3b` has 512 experts per MoE layer with 10 routed per token (see Model Variants)
- **Gated DeltaNet**: Linear-complexity attention alternative with delta rule mechanism
- **Gated Attention**: Enhanced multi-head attention with Qwen3-Next RMSNorm on Q and K, mean-centered RMSNorm on V, and partial RoPE
- **Individual Layer Processing**: Each layer has its own normalization and MoE
- **Qwen3-Next RMSNorm** (`Qwen3NextRMSNorm`): `x / rms(x) * (1 + scale)` with `scale` initialized to zeros and no mean subtraction, the Hugging Face `Qwen3NextRMSNorm` (a `GemmaRMSNorm`). "Zero-centered" in the Qwen3-Next model card means this gain stored as an offset from 1, so weight decay pulls it towards 1. It is not `MeanCenteredRMSNorm`, which subtracts the activation mean.

## Architecture Diagram

```
Input Processing:
    Token IDs (vocab_size=151k) → Token Embeddings → RoPE Position Encoding
                                        ↓
Qwen3Next Block (repeated N times):
    ┌─ Qwen3NextRMSNorm → Gated DeltaNet → MoE → ⊕ (residual)
    ├─ Qwen3NextRMSNorm → Gated DeltaNet → MoE → ⊕ (residual)
    ├─ Qwen3NextRMSNorm → Gated DeltaNet → MoE → ⊕ (residual)
    └─ Qwen3NextRMSNorm → Gated Attention → MoE → ⊕ (residual)
                                        ↓
Output Processing:
    Final Qwen3NextRMSNorm → Linear Projection → Logits (vocab_size=151k)
```

### Detailed Layer Structure

Each Qwen3Next block contains 4 sub-layers, each following this pattern:
1. **Qwen3NextRMSNorm** for input normalization
2. **Core Layer** (either Gated DeltaNet or Gated Attention)
3. **Mixture of Experts** for specialized processing
4. **Residual Connection** back to the input

So each sub-layer computes `x + FFN(mixer(norm(x)))`: the MoE, or with `num_experts=1` the dense FFN, sits inside the mixer's residual and has no norm or residual of its own. The upstream Qwen3-Next decoder layer has two residual steps instead, `x + mixer(norm1(x))` and then `x + mlp(norm2(x))`. The dense FFN takes the MoE's place here so that both paths of this implementation have the same placement (D-014).

**Gated DeltaNet Features:**
- Linear complexity O(L×D²) vs quadratic O(L²×D) attention
- Delta rule mechanism for targeted memory updates
- Adaptive gating (α, β parameters) for memory control
- Short convolution for position-based addressing

**Gated Attention Features:**
- Scaled dot-product attention with partial RoPE
- Output gating with sigmoid activation
- Multi-head attention with configurable head dimensions

## Model Variants

| Variant | Blocks | Effective Layers | Trainable parameters (built) | Hidden Size | Experts | Active Experts/Token | `moe_intermediate_size` | Context Length | Description |
|---------|--------|------------------|--------------------|-------------|---------|----------------------|-------------------------|----------------|-------------|
| `80b_a3b` | 12 | 48 | 80.03B | 2048 | 512 | 10 | 512 | 262144 | The released Qwen3-Next-80B-A3B config values |
| `80b` | 12 | 48 | 3.37B | 2048 | 1 (no MoE) | 1 | 5632 | 8192 | Dense: 12 blocks, one dense FFN per sublayer |
| `small` | 6 | 24 | 863M | 1024 | 8 | 2 | 704 | 2048 | 6 blocks for experimentation |
| `tiny` | 3 | 12 | 199M | 512 | 4 | 1 | 352 | 1024 | 3 blocks |

*Note: "Blocks" refers to Qwen3Next blocks (3 DeltaNet + 1 Attention each). "Effective Layers" is the total number of individual processing layers. Every value except "Trainable parameters (built)" is read from `Qwen3Next.MODEL_VARIANTS` in `qwen3_next.py`. "Trainable parameters (built)" counts the trainable weights of what this implementation builds from those values (vocabulary 151936), excluding the non-trainable RoPE `cos_cached`/`sin_cached` buffers (403M of `count_params()` for `80b_a3b`, 6.3M for `80b`, under 0.4M for `small` and `tiny`), measured on CPU: exact for `small` and `tiny`; for the two 80b variants extrapolated from 1- and 2-block builds, a method that reproduces the exact `small` and `tiny` counts (80b_a3b: 2- and 3-expert builds give the per-expert count). Each expert is a SwiGLU of hidden width `moe_intermediate_size`, as in the Hugging Face Qwen3-Next config; with one expert (`80b`) each of a block's four sublayers has one dense SwiGLU FFN of that width instead. Trainable weights per token, counting only the `num_experts_per_tok` routed experts of each MoE layer (router, attention, embeddings and `lm_head` in full): 80b_a3b 4.23B, small 552M, tiny 179M. This implementation has no shared expert and unties `lm_head` from the token table, so it is not the released model's parameterization. Before 2026-10-13 (D-014) the trainable counts were 234.6B, 1.71B, 901M and 210M: each expert was sized by `ffn_expansion_factor = max(1, moe_intermediate_size // hidden_size)` through SwiGLU's 2/3 rule (an 80b_a3b expert was 1536 wide, not 512), and the dense `80b` built no feed-forward at all. Archives of those shapes are refused by `from_variant(pretrained=...)` and by `keras.models.load_model`.*

## Installation

```bash
pip install dl-techniques keras>=3.8.0 tensorflow>=2.18.0
```

## Quick Start

### Basic Usage

```python
import keras
from dl_techniques.models.language.qwen.qwen3_next import Qwen3Next

# Create the tiny model for experimentation
model = Qwen3Next.from_variant("tiny")

# Next-token logits
input_ids = keras.random.randint((1, 128), 0, 151936, dtype="int32")
logits = model(input_ids)
print(f"Output shape: {logits.shape}")  # (1, 128, 151936)

# Print detailed model information
model.summary()
```

### Text Generation

`create_qwen3_next(variant, pretrained=False, **kwargs)` forwards to
`Qwen3Next.from_variant` and returns the `Qwen3Next` itself; without a task head it is the
language model.

```python
import keras
from dl_techniques.models.language.qwen.qwen3_next import create_qwen3_next

# A language model from the 'tiny' variant
model = create_qwen3_next("tiny")

# Compile for next-token training (the model returns logits)
model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=1e-4),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
)

# Use for inference
input_ids = keras.random.randint((2, 64), 0, 151936, dtype="int32")
attention_mask = keras.ops.ones((2, 64), dtype="int32")
logits = model({"input_ids": input_ids, "attention_mask": attention_mask})
```

### Classification Fine-tuning

A classifier is the same class with a task head (`include_top=True` and a `task_config`),
pooling the last position kept by `attention_mask` by default.

```python
from dl_techniques.layers.heads.nlp import NLPTaskConfig, NLPTaskType

# Create a 2-class classifier
classifier = create_qwen3_next(
    "tiny",
    include_top=True,
    task_config=NLPTaskConfig(
        name="sst2", task_type=NLPTaskType.TEXT_CLASSIFICATION, num_classes=2),
)

# Compile for classification (the head returns logits)
classifier.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=2e-5),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"]
)

# Train on your classification data
# classifier.fit({"input_ids": ids, "attention_mask": mask}, labels, epochs=3)
```

## Advanced Configuration

### Custom Model Configuration

```python
import keras
import numpy as np
from dl_techniques.models.language.qwen.qwen3_next import Qwen3Next
from dl_techniques.models.language.qwen.components import Qwen3NextBlock
from dl_techniques.layers.moe import MoEConfig, ExpertConfig, GatingConfig

# Qwen3Next takes no MoEConfig: it builds one per block from three arguments,
# num_experts, num_experts_per_tok (the gating top_k) and
# moe_intermediate_size (each expert's FFN hidden width, used verbatim).
model = Qwen3Next(
    vocab_size=1000,
    hidden_size=256,
    num_layers=2,  # 2 blocks = 8 effective layers
    num_attention_heads=4,
    num_key_value_heads=2,
    max_seq_len=128,
    num_experts=16,
    num_experts_per_tok=4,
    moe_intermediate_size=1024,  # each expert: 256 -> 1024 -> 256
    normalization_type="qwen3_next_rms_norm",
    use_stochastic_depth=True,
    stochastic_depth_rate=0.1,
)
logits = model(np.ones((2, 16), dtype="int32"))
print(logits.shape)  # (2, 16, 1000)
moe = model.blocks[0].attention_moe
print(moe.num_experts, moe.gating_config.top_k)  # 16 4
print(moe.experts[0].ffn_block.hidden_dim)  # 1024

# A custom MoEConfig goes to a Qwen3NextBlock, the model's building block
moe_config = MoEConfig(
    num_experts=16,
    expert_config=ExpertConfig(
        ffn_config={
            "type": "swiglu",
            "output_dim": 256,  # must equal the block's dim
            "hidden_dim": 1024,
        }
    ),
    gating_config=GatingConfig(top_k=4, gating_type="linear"),
)
block = Qwen3NextBlock(dim=256, num_heads=4, max_seq_len=128, moe_config=moe_config)
hidden = block(keras.random.normal((2, 16, 256)))
print(hidden.shape)  # (2, 16, 256)
print(block.attention_moe.num_experts)  # 16

# A dense block: one FFN at each of the 4 slots instead of a MoE layer.
# Qwen3Next(num_experts=1) builds its blocks this way, with
# hidden_dim=moe_intermediate_size. With neither config a block has no FFN.
dense_block = Qwen3NextBlock(
    dim=256, num_heads=4, max_seq_len=128,
    ffn_config={"type": "swiglu", "output_dim": 256, "hidden_dim": 1024},
)
print(dense_block(keras.random.normal((2, 16, 256))).shape)  # (2, 16, 256)
print(dense_block.attention_ffn.hidden_dim)  # 1024
```

### Manual Configuration

```python
# Full manual configuration
model = Qwen3Next(
    vocab_size=151936,
    hidden_size=1024,
    num_layers=6,  # 6 blocks = 24 effective layers (18 DeltaNet + 6 Attention)
    num_attention_heads=16,
    num_key_value_heads=4,
    num_experts=8,
    num_experts_per_tok=2,
    max_seq_len=4096,
    normalization_type="qwen3_next_rms_norm",
    dropout_rate=0.1,
    use_stochastic_depth=True,
    stochastic_depth_rate=0.05
)
```

## Performance Characteristics

### Computational Efficiency

The hybrid MoE architecture provides significant computational savings:

- **Linear Complexity**: Gated DeltaNet provides O(L) scaling vs O(L²) attention
- **Active Parameters**: the share of built trainable weights used per token is 5.3% for `80b_a3b`, 64% for `small` and 90% for `tiny` (measured, see the variant table note); embeddings and `lm_head` dominate the small variants
- **Memory Usage**: Linear scaling with active parameters, constant memory for sequence length
- **Throughput**: ~10-30x improvement over dense models of equivalent capacity
- **Expert Specialization**: Each layer's MoE develops specialized processing capabilities

### Resource Requirements

| Variant | GPU Memory (Inference) | GPU Memory (Training) | Recommended Hardware |
|---------|----------------------|---------------------|-------------------|
| `tiny` | ~2GB | ~4GB | Consumer GPU (RTX 3060+) |
| `small` | ~6GB | ~12GB | Professional GPU (RTX 4080+) |
| `80b_a3b` | ~40GB | ~80GB+ | Multi-GPU setup (A100+) |

### Layer-wise Complexity

For a model with L sequence length, D hidden dimension, H heads:

| Layer Type | Complexity | Memory | Active Parameters |
|------------|------------|---------|-------------------|
| Gated DeltaNet | O(L×D²) | O(H×D²) | ~25% of layer params |
| Gated Attention | O(L²×D) | O(L²×H) | ~100% of layer params |
| MoE (per layer) | O(L×D×k/E) | O(D²×k) | k/E ratio of experts |

*Where k = experts per token, E = total experts*

## Training and Fine-tuning

### Pre-training

```python
# Pre-training setup with expert load balancing
model = Qwen3Next.from_variant("small")

# Custom training loop with MoE-specific considerations
import tensorflow as tf

@tf.function
def train_step(batch):
    with tf.GradientTape() as tape:
        logits = model(batch["input_ids"], training=True)
        
        # Standard language modeling loss
        lm_loss = keras.losses.sparse_categorical_crossentropy(
            batch["labels"], logits, from_logits=True
        )
        
        # MoE auxiliary losses are automatically included via model.losses
        aux_loss = sum(model.losses) if model.losses else 0.0
        total_loss = tf.reduce_mean(lm_loss) + aux_loss
    
    gradients = tape.gradient(total_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    return {
        "total_loss": total_loss,
        "lm_loss": tf.reduce_mean(lm_loss),
        "aux_loss": aux_loss
    }
```

### Fine-tuning Best Practices

- **Learning Rates**: Use lower rates (1e-5 to 5e-5) for fine-tuning
- **Layer-wise Learning Rates**: Consider different rates for DeltaNet vs Attention layers
- **Expert Monitoring**: Monitor expert utilization patterns during training
- **Memory Management**: Use gradient checkpointing for large models
- **Stochastic Depth**: Enable for better regularization in deep variants

## Technical Specifications

### Architecture Details

- **Block Structure**: 3 Gated DeltaNet + 1 Gated Attention per block
- **Normalization**: `qwen3_next_rms_norm` for the block pre-norms, the final norm and the gated-attention Q/K norms (per head over `head_dim`, one `(head_dim,)` weight shared by all heads, as in HF `Qwen3NextAttention`); `mean_centered_rms_norm` for the gated-attention V norm and the Gated DeltaNet Q/K/V norms, where the reference has no norm of this form
- **Position Encoding**: Rotary Position Embeddings (RoPE) with configurable theta
- **Expert Networks**: SwiGLU-based feed-forward networks
- **Activation Functions**: SiLU in DeltaNet, configurable in experts
- **Initialization**: Truncated normal with configurable standard deviation

### Mathematical Foundation

**Gated DeltaNet Update Rule:**
```
S_t = α_t * (S_{t-1} + β_t * V_t * K_t^T) + (1-α_t) * S_{t-1}
Output_t = Q_t @ S_t + V_residual_t
```

**Gated Attention:**
```
Q,K,V = Linear_projections(RMSNorm(X))
Q_rope, K_rope = RoPE(Q, K)  # Partial RoPE
Attention_out = Attention(Q_rope, K_rope, V)
Output = σ(Gate_proj(Attention_out)) ⊙ Attention_out
```

**MoE Gating (per layer):**
```
Gate_scores = Softmax(X·W_gate)
Selected_experts = TopK(Gate_scores, k=experts_per_token)
Output = Σᵢ Gate_scores[i] · Expert_i(X) for i in Selected_experts
```

## Model Serialization

```python
# Save model (includes all MoE experts and layer states)
model = Qwen3Next.from_variant("small")
model.save("qwen3_next_small.keras")

# Load model (automatic layer registration)
loaded_model = keras.models.load_model("qwen3_next_small.keras")

# Verify architecture
loaded_model.summary()
```

## Benchmarks and Performance

### Model Statistics

| Variant | Total Layers | DeltaNet Layers | Attention Layers | MoE Instances | Experts : Active |
|---------|--------------|-----------------|------------------|---------------|------------------|
| `tiny` | 12 | 9 | 3 | 12 | 4 : 1 |
| `small` | 24 | 18 | 6 | 24 | 8 : 2 |
| `80b` | 48 | 36 | 12 | 0 | no MoE (48 dense FFNs) |
| `80b_a3b` | 48 | 36 | 12 | 48 | 512 : 10 |

## Expert Utilization Analysis

```python
# Monitor expert usage (example for debugging/analysis)
def analyze_expert_usage(model):
    """Analyze expert utilization across all blocks."""
    total_experts = 0
    active_experts = 0
    
    for i, block in enumerate(model.blocks):
        print(f"\nBlock {i}:")
        
        # Check DeltaNet MoE layers
        for j, moe_layer in enumerate(block.delta_moe_layers):
            if moe_layer is not None:
                stats = moe_layer.get_expert_utilization()
                print(f"  DeltaNet {j} MoE: {stats}")
                total_experts += stats.get('num_experts', 0)
                active_experts += stats.get('top_k', 0)
        
        # Check Attention MoE layer
        if block.attention_moe is not None:
            stats = block.attention_moe.get_expert_utilization()
            print(f"  Attention MoE: {stats}")
            total_experts += stats.get('num_experts', 0)
            active_experts += stats.get('top_k', 0)
    
    sparsity = total_experts / active_experts if active_experts > 0 else 0
    print(f"\nOverall Sparsity Ratio: {sparsity:.1f}:1")

# Usage
model = Qwen3Next.from_variant("small")
analyze_expert_usage(model)
```

## Qwen3 vs Qwen3 Next: Architectural Evolution

### Key Improvements in Qwen3 Next

#### 1. **Hybrid Attention Architecture**
- **Qwen3**: Pure multi-head attention throughout
- **Qwen3 Next**: 3:1 ratio of linear Gated DeltaNet to quadratic Gated Attention
- **Benefit**: Linear complexity for most layers while maintaining attention quality

#### 2. **Enhanced Normalization**
- **Qwen3**: Standard RMS normalization
- **Qwen3 Next**: RMS normalization with a zero-initialized `(1 + scale)` gain
- **Benefit**: Better training dynamics and gradient flow

#### 3. **Optimized Expert Configuration**
- **Qwen3**: Higher activation ratios, less efficient sparsity
- **Qwen3 Next**: Fine-tuned sparsity ratios per layer type
- **Benefit**: Better parameter efficiency with maintained performance

#### 4. **Layer-wise Specialization**
- **Qwen3**: Uniform layer structure
- **Qwen3 Next**: Different layer types optimized for different functions
- **Benefit**: DeltaNet for memory/retrieval, Attention for complex reasoning

### Performance Comparison

This table describes the released Qwen3-235B-A22B and Qwen3-Next-80B-A3B models, not this implementation. Its parameter rows are the sizes those models' names state. Its speed, memory and cost rows cite no source and were not measured in this repository. This implementation's `80b_a3b` builds 80.03B trainable parameters and uses 4.23B per token (see the Model Variants note): it has no shared expert, and its `lm_head` is not tied to the token table.

| Metric | Released Qwen3 235B-A22B | Released Qwen3 Next 80B-A3B | Improvement |
|--------|-----------------|---------------------|-------------|
| **Parameters** | 235B | 80B | 66% reduction |
| **Active/Token** | ~22B | ~3B | 86% reduction |
| **Inference Speed** | Baseline | 2-3x faster | Significant speedup |
| **Memory Usage** | High | 70% reduction | Substantial savings |
| **Training Cost** | Baseline | 75% reduction | Major cost savings |

The hybrid architecture allows Qwen3 Next to achieve competitive performance with dramatically reduced computational requirements, making it more accessible for research and deployment.
