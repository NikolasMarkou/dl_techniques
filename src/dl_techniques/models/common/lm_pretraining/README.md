# Language-Model Pre-training Wrappers (MLM and CLM)

Model-agnostic pre-training wrappers for language backbones: `MaskedLanguageModel` (bidirectional masked objective) and `CausalLanguageModel` (next-token objective). Point either at a backbone that satisfies its small contract and it handles corruption or shifting, the loss, and the metrics.

## What it is for

This package provides two pre-training wrappers that turn any compatible backbone into a pre-trainer. `MaskedLanguageModel` wraps an encoder and corrupts its input on the fly (dynamic masking, RoBERTa-style) to train it to reconstruct corrupted positions. `CausalLanguageModel` wraps a decoder and shifts inputs against labels by one position to train next-token prediction. Both are model-agnostic: they require only a `hidden_size` attribute and a `call` returning `{"last_hidden_state": ...}`. After pre-training you keep the backbone and drop the head. The package also ships a factory `create_mlm_training_model` that returns a compiled model and a visualizer `visualize_mlm_predictions` for inspecting checkpoint quality.

## How it works

```
input_ids  ->  dynamic masking (per step)  ->  encoder  ->  last_hidden_state (B, T, H)
           ->  MLM head: Dense(H, gelu) -> Dropout -> LayerNorm -> Dense(vocab_size)
           ->  masked cross-entropy against the ORIGINAL ids
```

`MaskedLanguageModel`: each `train_step` draws a fresh Bernoulli mask over non-special positions. Selected positions are corrupted 80% to `[MASK]`, 10% to a random vocab id, 10% left unchanged - all three groups are scored so the encoder cannot use `[MASK]` as a tell. Labels are the full uncorrupted tensor; the boolean mask is passed as `sample_weight` to the dense cross-entropy, giving `loss = sum(CE * mask) / max(sum(mask), 1)`. The head is `Dense(H, gelu) -> Dropout -> LayerNorm -> Dense(V)`. No weight tying to input embeddings.

```
input_ids  ->  shift by one  ->  backbone  ->  last_hidden_state (B, T-1, H)
           ->  output head (tied to input embeddings if found)  ->  logits (B, T-1, V)
           ->  cross-entropy with label-aligned mask
```

`CausalLanguageModel`: `train_step` shifts the batch by one (`x = ids[:, :-1]`, `y = ids[:, 1:]`), runs the backbone, projects hidden states to vocabulary logits. The output head is tied to the backbone's input embedding matrix when it can be located (heuristic search over `get_embedding_matrix`, `token_embeddings`, `embedding`, `embeddings.word_embeddings`, `embeddings`); otherwise an untied `Dense` is used. A causality probe runs at `build` time: two forward passes over sequences differing at one position, checking that all earlier hidden states are unchanged. A bidirectional backbone raises `ValueError` rather than training on leaked targets. Supports `skip_head=True` for backbones that already return logits, `pre_shifted=True` for pre-shifted datasets, injectable `loss_fn`, and aggregation of `backbone.losses` (e.g., HNet's auxiliary term).

## Files

- `mlm.py` - `MaskedLanguageModel` class: masked language model pre-trainer.
- `clm.py` - `CausalLanguageModel` class: causal/next-token language model pre-trainer.
- `utils.py` - Factory `create_mlm_training_model` and visualizer `visualize_mlm_predictions`.
- `__init__.py` - Exports `MaskedLanguageModel`, `CausalLanguageModel`, `create_mlm_training_model`, `visualize_mlm_predictions`.

## How to use it

```python
import keras
import numpy as np
import tensorflow as tf

from dl_techniques.models.language.bert.model import BERT
from dl_techniques.models.common.lm_pretraining import MaskedLanguageModel

VOCAB, SEQ = 500, 32

encoder = BERT.from_variant("tiny", vocab_size=VOCAB, max_position_embeddings=SEQ)

mlm_model = MaskedLanguageModel(
    encoder=encoder,
    vocab_size=VOCAB,
    mask_token_id=4,
    special_token_ids=[0, 1, 2, 3],
)

mlm_model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=5e-5, weight_decay=0.01),
    metrics=[keras.metrics.SparseCategoricalAccuracy(name="mlm_accuracy")],
)

rng = np.random.default_rng(0)
ids = rng.integers(5, VOCAB, (8, SEQ)).astype("int32")
attention_mask = np.ones((8, SEQ), dtype="int32")
train_dataset = tf.data.Dataset.from_tensor_slices(
    {"input_ids": ids, "attention_mask": attention_mask}
).batch(4)

history = mlm_model.fit(train_dataset, epochs=1, verbose=0)
print(sorted(history.history))  # ['accuracy', 'loss', 'mlm_accuracy']

mlm_model.encoder.save("encoder.keras")
```

With a real tokenizer: `vocab_size=tokenizer.vocab_size`, `mask_token_id=tokenizer.mask_token_id`, `special_token_ids=tokenizer.all_special_ids`.

Factory (returns a compiled model):

```python
from dl_techniques.models.common.lm_pretraining import create_mlm_training_model

encoder = BERT.from_variant("tiny", vocab_size=500, max_position_embeddings=32)
encoder({"input_ids": ids[:1], "attention_mask": attention_mask[:1]})  # build it

mlm_model = create_mlm_training_model(
    encoder=encoder,
    vocab_size=500,
    mask_token_id=4,
    special_token_ids=[0, 1, 2, 3],
    mlm_config={"mask_ratio": 0.15},
    optimizer_config={"learning_rate": 5e-5, "weight_decay": 0.01},
)
mlm_model.fit(train_dataset, epochs=1, verbose=0)
```

## Things to know

- Backend: TensorFlow only. `train_step` uses `tf.GradientTape` directly.
- Dynamic masking: validation loss is noisy by construction (fresh corruption per step). Compare trends, not epochs.
- `call()` does no masking - it scores inputs as given, so `predict()` works on a sequence you masked yourself.
- Compiled metric named `"accuracy"` collides with the internal tracker and is dropped with a warning. Name yours differently (e.g., `"mlm_accuracy"`).
- Special tokens `[CLS]`, `[SEP]`, `[PAD]` are never masked. Padding is excluded only when `attention_mask` is supplied.
- `CausalLanguageModel` causality probe: pass `causality_probe_plain_tensor=True` for backbones whose `call` takes a plain tensor (Zamba2, HNet). Default dict probe works for gemma/qwen/mamba/GPT2/WaveFieldLLM.
- Weight tying in CLM falls back to untied `Dense` with a warning if no embedding matrix is found.
- Serialization: every class is registered via `register_dl_technique`. Use `.keras`, not `.h5`. No `custom_objects` needed if your encoder is also registered.