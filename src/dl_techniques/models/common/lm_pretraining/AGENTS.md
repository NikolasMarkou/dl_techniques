# Language-Model Pre-training Wrappers (MLM and CLM)

Path: `src/dl_techniques/models/common/lm_pretraining`
Purpose: Model-agnostic pre-training wrappers for masked and causal language modeling objectives.

## Scope

This package contains two Keras Model subclasses (`MaskedLanguageModel`, `CausalLanguageModel`) and two utilities (`create_mlm_training_model`, `visualize_mlm_predictions`). It does NOT contain any backbone architectures - backbones live in `models/language/`, `models/vision_language/`, etc. The wrappers are model-agnostic: they require only `hidden_size` and a dict output with `last_hidden_state`.

## Architecture

### MaskedLanguageModel (mlm.py)

- Wraps an encoder, applies dynamic masking per step, predicts original ids at masked positions.
- Head: `Dense(H, gelu) -> Dropout -> LayerNorm -> Dense(V)`. No weight tying to encoder embeddings.
- `train_step` / `test_step` use `tf.GradientTape` (TF backend only).
- Corruption: 80% `[MASK]`, 10% random vocab, 10% unchanged. All three scored.
- Loss: dense CE over all positions, reduced by boolean selection mask as `sample_weight`.
- `call()` runs encoder on inputs as given - no masking applied.

### CausalLanguageModel (clm.py)

- Wraps a decoder, shifts batch by one, projects hidden states to vocab logits.
- Output head: tied to backbone input embeddings when found (heuristic search: `get_embedding_matrix`, `token_embeddings`, `embedding`, `embeddings.word_embeddings`, `embeddings`); else untied `Dense` with warning.
- Causality probe at `build`: two forward passes differing at position `t = seq_len//2`; if any earlier position moves by more than `causality_tolerance` (default 0.0), raises `ValueError`.
- `skip_head=True`: backbone returns logits directly (plain tensor or dict with `output_key`). No head built, no `hidden_size` required.
- `pre_shifted=True`: dataset already yields `(input_ids, labels)` shifted by one; `train_step`/`test_step` skip internal shift, `loss_weights=None`.
- `loss_fn`: injectable `keras.losses.Loss` replacing default CE (e.g., focal, label-smoothing).
- `aggregate_backbone_losses=True`: adds `sum(backbone.losses)` to CE/`loss_fn` scalar in `train_step`/`test_step` before gradients and metrics.

### Factory and Visualizer (utils.py)

- `create_mlm_training_model(encoder, vocab_size, mask_token_id, special_token_ids, mlm_config, optimizer_config)`: builds `MaskedLanguageModel`, compiles with AdamW, returns ready-to-train model. Does not compile metrics (name collision with internal `"accuracy"` tracker).
- `visualize_mlm_predictions(mlm_model, inputs, tokenizer, num_samples=4)`: applies masking, gets predictions, logs original/masked/reconstructed text.

## Key files

| File | Role | Notes |
|------|------|-------|
| `mlm.py` | `MaskedLanguageModel` | Main MLM pre-trainer class |
| `clm.py` | `CausalLanguageModel` | Main CLM pre-trainer class |
| `utils.py` | Factory + visualizer | `create_mlm_training_model`, `visualize_mlm_predictions` |
| `__init__.py` | Exports | `MaskedLanguageModel`, `CausalLanguageModel`, `create_mlm_training_model`, `visualize_mlm_predictions` |

## Public interface

### MaskedLanguageModel

```python
MaskedLanguageModel(
    encoder: keras.Model,           # required, must have hidden_size + last_hidden_state output
    vocab_size: int,                # required
    mask_ratio: float = 0.15,
    mask_token_id: int = 103,
    random_token_ratio: float = 0.1,
    unchanged_ratio: float = 0.1,
    special_token_ids: Optional[List[int]] = None,
    mlm_head_activation: str = "gelu",
    initializer_range: float = 0.02,
    mlm_head_dropout_rate: float = 0.1,
    layer_norm_eps: float = 1e-12,
    **kwargs,
) -> MaskedLanguageModel
```

Validated at construction: `vocab_size > 0`, `0 < mask_ratio <= 1`, `0 <= mask_token_id < vocab_size`, `random_token_ratio + unchanged_ratio <= 1`, `initializer_range > 0`, `0 <= mlm_head_dropout_rate < 1`. Raises `ValueError` if encoder lacks `hidden_size`.

Metrics property returns `[loss_tracker, acc_metric]` + compiled metrics (name-deduped: compiled metrics named `"loss"` or `"accuracy"` are dropped with warning).

Methods: `call(inputs, training) -> logits[B,T,V]`, `train_step(data) -> {loss, accuracy}`, `test_step(data) -> {loss, accuracy}`, `compute_loss(y, y_pred, sample_weight) -> scalar`, `get_config() -> dict`, `from_config(config) -> MaskedLanguageModel`.

### CausalLanguageModel

```python
CausalLanguageModel(
    backbone: keras.Model,          # required, decoder with hidden_size + last_hidden_state (unless skip_head)
    vocab_size: int,                # required
    initializer_range: float = 0.02,
    tie_weights: bool = True,
    skip_head: bool = False,
    pre_shifted: bool = False,
    loss_fn: Optional[keras.losses.Loss] = None,
    aggregate_backbone_losses: bool = False,
    verify_causality: bool = True,
    causality_tolerance: float = 0.0,
    causality_probe_plain_tensor: bool = False,
    output_key: Optional[str] = None,
    **kwargs,
) -> CausalLanguageModel
```

Validated: `vocab_size > 0`, `initializer_range > 0`, `hidden_size` required when `skip_head=False`. Raises `ValueError` if causality probe finds leakage.

Methods: `call(inputs, training) -> logits[B,T,V]`, `train_step(data) -> {loss, accuracy, perplexity}`, `test_step(data) -> {loss, accuracy, perplexity}`, `compute_loss(y, y_pred, sample_weight) -> scalar`, `get_config() -> dict`, `from_config(config) -> CausalLanguageModel`.

### Factory and Visualizer

```python
create_mlm_training_model(
    encoder: keras.Model,
    vocab_size: int,
    mask_token_id: int,
    special_token_ids: Optional[List[int]] = None,
    mlm_config: Optional[Dict] = None,
    optimizer_config: Optional[Dict] = None,
) -> MaskedLanguageModel

visualize_mlm_predictions(
    mlm_model: MaskedLanguageModel,
    inputs: Dict[str, keras.KerasTensor],
    tokenizer: Any,
    num_samples: int = 4,
) -> None
```

## Data shapes

- Inputs: `{"input_ids": int32[B, T], "attention_mask": int32[B, T]?}` (attention_mask optional)
- MLM labels: full uncorrupted `input_ids` (int32[B, T]), mask as `sample_weight` (bool[B, T])
- CLM labels: shifted `input_ids[:, 1:]` (int32[B, T-1]), `loss_weights` from `attention_mask[:, 1:]` or `None`
- Logits: `float32[B, T, V]` (MLM) or `float32[B, T-1, V]` (CLM)

## Invariants and constraints

- MLM: `train_step`/`test_step` are TF-only (`tf.GradientTape`). No non-TF backend support.
- MLM: dynamic masking per step - same example corrupted differently every epoch.
- CLM: causality probe runs at `build`; a bidirectional backbone fails loudly.
- CLM: weight tying is heuristic - falls back to untied `Dense` with warning if embedding matrix not found.
- CLM: `skip_head=True` + `output_key` set expects backbone output dict with that key.
- CLM: `pre_shifted=True` implies `loss_weights=None` (packed pipeline has no padding mask).
- CLM: `aggregate_backbone_losses` adds `sum(backbone.losses)` to the SAME scalar used for gradients and loss tracker - guarded on `backbone.losses` truthiness.
- Compiled metric named `"loss"` or `"accuracy"` is dropped (name collision with internal trackers).
- Serialization: all classes registered via `register_dl_technique("dl_techniques.models.lm_pretraining.mlm")` / `...clm`. Use `.keras` format.

## Dependencies

Internal:
- `dl_techniques.utils.logger` - centralized logging
- `dl_techniques.utils.keras_registration` - `register_dl_technique`
- `dl_techniques.utils.sequence_length_guard` - `SequenceLengthError`, `drop_cached_step_functions`
- `dl_techniques.utils.tied_embeddings` - `tied_embedding_logits`
- `dl_techniques.layers.activations.exact_activations` - `substitute_exact` (MLM)
- `dl_techniques.utils.masking.strategies` - `apply_mlm_masking` (MLM)
- `dl_techniques.utils.model_build` - `materialize_sublayers` (MLM)
- `dl_techniques.utils.activation_serialization` - `serialize_activation`/`deserialize_activation` (MLM)

External: `keras`, `tensorflow`, `numpy`, `typing`.

## Failure modes

| Symptom | Cause |
|---------|-------|
| `ValueError: encoder must have 'hidden_size'` | Backbone missing required attribute |
| Compiled metric never appears in logs | Name collides with `"loss"` or `"accuracy"`; rename it |
| `ValueError: count_params isn't built` from factory | Call encoder on a batch before passing to factory |
| `KeyError: 'hidden_states'` from NLP head | Rename `last_hidden_state` to `hidden_states` in encoder output |
| CLM raises future leak | Backbone is bidirectional; probe working as designed |
| Padding tokens masked and scored | No `attention_mask` supplied; padding excluded only when present |
| Loss is `NaN` | Lower LR to 1e-5, clip gradients to 0.5, check token ids in range |

## Working here

- Docstring style: Sphinx/reST (follow `mlm.py` and `clm.py`).
- Registration: `@register_dl_technique("dl_techniques.models.lm_pretraining.mlm")` / `...clm`.
- No `print` statements - use `dl_techniques.utils.logger`.
- `keras.ops` for backend-agnostic ops, not raw `tf`.
- `get_config` round-trips all constructor args; `from_config` deserializes backbone and loss_fn.
- Tests live in `tests/test_models/test_lm_pretraining/`. Run scoped: `pytest tests/test_models/test_lm_pretraining/ -vvv`.
- When adding a new pre-training objective: create new module, register class, export from `__init__.py`, add factory if appropriate, add tests.