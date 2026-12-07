# Common Model-Agnostic Machinery

Path: `src/dl_techniques/models/common`
Purpose: Shared model-agnostic utilities across families - LM pre-training wrappers and inference-time power sampling.

## Scope

This directory contains two independent leaf packages, each documented in its own `AGENTS.md`:

- `lm_pretraining/` - `MaskedLanguageModel` (MLM), `CausalLanguageModel` (CLM), factory `create_mlm_training_model`, visualizer `visualize_mlm_predictions`. Both are `keras.Model` subclasses.
- `power_sampling/` - `PowerSampler` (plain Python class, no Keras), `PowerSamplingConfig` (dataclass), `TokenizerProtocol`, `LogitsFn`, `make_logits_fn`, `make_batch_logits_fn`, `VLMForwardAdapter`, `_log_softmax`, `_nucleus_sample`.

**No re-exports from `common/__init__.py`** - import from leaf packages. The `__init__.py` carries only a docstring.

## Architecture

### lm_pretraining

Two pre-training wrappers, model-agnostic (require `hidden_size` + `last_hidden_state` output):

| Wrapper | Objective | Backbone | Head | Key features |
|---------|-----------|----------|------|--------------|
| `MaskedLanguageModel` | Masked LM (BERT/RoBERTa) | Encoder | Dense(H,gelu)->Dropout->LN->Dense(V), no tying | Dynamic masking per step, 80/10/10 corruption, TF-only `train_step` |
| `CausalLanguageModel` | Next-token (GPT) | Decoder | Tied to input embeddings (heuristic search) or untied Dense | Causality probe at build, `skip_head`, `pre_shifted`, injectable `loss_fn`, `aggregate_backbone_losses` |

Factory `create_mlm_training_model` returns compiled `MaskedLanguageModel`. Visualizer `visualize_mlm_predictions` logs original/masked/reconstructed.

### power_sampling

Inference-time algorithm, no weights, no Keras model. `PowerSampler` driven by injected `LogitsFn` (single + optional batched) and `TokenizerProtocol`.

**MCMC loop** (`mcmc_power_sample` / `max_swap`):
1. Generate block at temperature T (`naive_temp_generate`), record proposal + target log-probs.
2. Draw `mcmc_steps` cut points `idx ~ U[c, t-1]` once per block.
3. Batch proposals from **current** `gen` (`_batch_proposals` -> `_batched_generate`).
4. MH acceptance in order: reject -> next proposal; accept -> `gen=proposal`, splice log-probs, **discard rest of batch, re-generate**.
5. Repeat for each block (block sizes from `_block_sizes`, remainder to leading blocks).

**Proposal distribution** (`_sample_token`):
1. Mask `special_token_ids` to `-1e9`.
2. Sign-aware repetition penalty: divide logit by `repetition_penalty` if `>=0`, multiply if `<0`.
3. Temperature scaling: `/ temperature`.
4. Nucleus (top-p): truncate, renormalize, sample.
5. Returns `(token_id, log_prob_norm, log_prob_unnorm)` where `log_prob_norm` = log-prob under **truncated renormalized nucleus** (proposal density), `log_prob_unnorm` = `base_log_prob / temperature` (target density under `p^alpha`).

**Max-swap**: deterministic, accepts iff `sum(target_prop) > sum(target_cur)`.

**Model-call indirection** (`forward.py`):
- `make_logits_fn`: single-sequence `List[int] -> float32[V]`. Variable-length or fixed-shape (right-pad to `ctx_len` with `pad_id`). Dict input for VLMs via `extra_inputs`. Pure NumPy gather.
- `make_batch_logits_fn`: batched `List[List[int]] -> float32[B, V]`. Right-pads variable-length batch to max. NumPy fancy indexing.
- `VLMForwardAdapter`: binds VLM + fixed image + `text_slice_start` (vision token count). `.as_logits_fn()` / `.as_batch_logits_fn()`.

**Config** (`config.py`): `PowerSamplingConfig` dataclass. Algorithm params (temperature, mcmc_steps, block_num, max_tokens, top_p, repetition_penalty, repetition_window) + identity fields (special_token_ids, cls_token_id, pad_token_id, ctx_len). Defaults empty/`None` - no GPT-2/CliffordNet defaults.

**Protocols** (`protocols.py`): `TokenizerProtocol` (runtime_checkable Protocol, only `encode`/`decode`). `LogitsFn = Callable[[np.ndarray], np.ndarray]`.

**Ops** (`ops.py`): `_log_softmax` (stable), `_nucleus_sample` (returns `(token_id, log_prob)` under truncated renormalized nucleus). Exported for test numerics.

## Key files

| File | Role |
|------|------|
| `lm_pretraining/mlm.py` | `MaskedLanguageModel` |
| `lm_pretraining/clm.py` | `CausalLanguageModel` |
| `lm_pretraining/utils.py` | `create_mlm_training_model`, `visualize_mlm_predictions` |
| `lm_pretraining/__init__.py` | Exports MLM/CLM + factory + visualizer |
| `power_sampling/sampler.py` | `PowerSampler` |
| `power_sampling/forward.py` | `make_logits_fn`, `make_batch_logits_fn`, `VLMForwardAdapter` |
| `power_sampling/config.py` | `PowerSamplingConfig` |
| `power_sampling/protocols.py` | `TokenizerProtocol`, `LogitsFn` |
| `power_sampling/ops.py` | `_log_softmax`, `_nucleus_sample` |
| `power_sampling/__init__.py` | Exports all public symbols |
| `__init__.py` | Docstring only |

## Public interface

### lm_pretraining

```python
from dl_techniques.models.common.lm_pretraining import (
    MaskedLanguageModel, CausalLanguageModel,
    create_mlm_training_model, visualize_mlm_predictions,
)
```

See `lm_pretraining/AGENTS.md` for full signatures.

### power_sampling

```python
from dl_techniques.models.common.power_sampling import (
    PowerSampler, PowerSamplingConfig,
    TokenizerProtocol, LogitsFn,
    make_logits_fn, make_batch_logits_fn, VLMForwardAdapter,
    _log_softmax, _nucleus_sample,
)
```

See `power_sampling/AGENTS.md` for full signatures.

## Data shapes

### lm_pretraining
- Inputs: `{"input_ids": int32[B, T], "attention_mask": int32[B, T]?}`
- MLM labels: full `input_ids` (int32[B, T]), mask as `sample_weight` (bool[B, T])
- CLM labels: shifted `input_ids[:, 1:]` (int32[B, T-1]), `loss_weights` from `attention_mask[:, 1:]` or `None`
- Logits: `float32[B, T, V]` (MLM) or `float32[B, T-1, V]` (CLM)

### power_sampling
- `LogitsFn` input: `int32[T]` / `int32[1, T]` (single) or `List[List[int]]` (batched)
- `LogitsFn` output: `float32[V]` (single) / `float32[B, V]` (batched)
- Model output: `{"logits": float32[B, T, V]}` (dict) or bare `float32[B, T, V]` (tensor, `logits_key=None`)
- VLM input: `{image_key: image, token_key: int32[B, T]}`
- Tokenizer: `encode(str) -> List[int]`, `decode(List[int]) -> str`

## Invariants and constraints

### lm_pretraining
- TensorFlow backend only (`tf.GradientTape` in `train_step`/`test_step`).
- MLM: dynamic masking per step - validation loss noisy by construction.
- CLM: causality probe at `build`; bidirectional backbone raises `ValueError`.
- CLM: weight tying heuristic - falls back to untied `Dense` with warning.
- CLM: `skip_head=True` + `output_key` expects backbone output dict with that key.
- CLM: `pre_shifted=True` => `loss_weights=None` (packed pipeline no padding).
- CLM: `aggregate_backbone_losses` adds `sum(backbone.losses)` to SAME scalar for gradients and tracker - guarded on `backbone.losses` truthiness.
- Compiled metric named `"loss"` or `"accuracy"` dropped (name collision).
- Serialization: `.keras` via `register_dl_technique`.

### power_sampling
- **No Keras model** - `PowerSampler` is plain Python class, no registration, no `build`, no `get_config`.
- No TensorFlow import at module load - only NumPy. Forward on model's device; sampling math NumPy on CPU.
- `pad_token_id` required when `ctx_len` set OR `mcmc_steps >= 2` (eager check).
- Batched proposals span rejections only - on acceptance, rest discarded, re-generated from new state.
- Cut points drawn once per block - `idx ~ Uniform[c, t-1]` independent of chain state.
- `text_slice_start` for VLM is caller's responsibility - must equal vision token count.
- `generate_standard` config immutability - per-call overrides via `dataclasses.replace` in `try/finally`.
- `_nucleus_sample` returns proposal density (truncated renormalized nucleus), NOT full-vocabulary log-softmax.

## Dependencies

### lm_pretraining
Internal: `dl_techniques.utils.logger`, `dl_techniques.utils.keras_registration`, `dl_techniques.utils.sequence_length_guard`, `dl_techniques.utils.tied_embeddings`, `dl_techniques.layers.activations.exact_activations`, `dl_techniques.utils.masking.strategies`, `dl_techniques.utils.model_build`, `dl_techniques.utils.activation_serialization`.
External: `keras`, `tensorflow`, `numpy`, `typing`.

### power_sampling
Internal: `dl_techniques.utils.logger`.
External: `numpy`, `dataclasses`, `typing`, `time`, `random`.
No `tensorflow`, `keras`, tokenizer imports at module load.

## Failure modes

### lm_pretraining
| Symptom | Cause |
|---------|-------|
| `ValueError: encoder must have 'hidden_size'` | Backbone missing required attribute |
| Compiled metric never appears | Name collides with `"loss"` or `"accuracy"` |
| `ValueError: count_params isn't built` | Call encoder on batch before factory |
| `KeyError: 'hidden_states'` from NLP head | Rename `last_hidden_state` to `hidden_states` |
| CLM raises future leak | Backbone is bidirectional; probe working |
| Padding tokens masked/scored | No `attention_mask` supplied |
| Loss is `NaN` | Lower LR, clip gradients, check token ids |

### power_sampling
| Symptom | Cause |
|---------|-------|
| `ValueError: pad_token_id required` | Eager check; supply pad_id or `mcmc_steps=1` or inject `logits_fn` |
| `ValueError: logits_key not found` | Model output missing key; pass correct `logits_key` or `None` |
| `ValueError: gather_idx out of range` | Wrong `text_slice_start` for VLM |
| Acceptance ratio ~0 | Proposal/target too far apart; raise temp, lower mcmc_steps, or `max_swap` |
| VLM output garbage | Wrong `text_slice_start` |
| Leading space in decoded text | Tokenizer BPE artifact |

## Working here

- **Do not add re-exports to `common/__init__.py`** - leaf packages are the public API.
- Docstring style: Sphinx/reST (follow child packages).
- No `print` - use `dl_techniques.utils.logger`.
- `lm_pretraining`: Keras 3 patterns, `register_dl_technique`, `get_config` round-trip.
- `power_sampling`: Pure NumPy post-logit, no Keras/TensorFlow in sampling math, no serialization.
- Tests: `tests/test_models/test_lm_pretraining/` and `tests/test_models/test_power_sampling/`. Run scoped.
- When adding a new utility to `common/`: create leaf package, add `__init__.py` with exports, add `README.md` and `AGENTS.md`, update this file's Scope and Architecture sections.