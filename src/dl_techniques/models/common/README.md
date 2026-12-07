# Common Model-Agnostic Machinery

Shared infrastructure used across model families. Nothing here is an architecture - these are reusable components that wrap or drive backbones from other packages.

## What it is for

This package holds two independent, model-agnostic utilities:

1. **`lm_pretraining/`** - Pre-training wrappers that turn any compatible backbone into a masked language model (`MaskedLanguageModel`) or causal language model (`CausalLanguageModel`) pre-trainer. The wrappers handle corruption/shifting, the loss, and metrics. After pre-training you keep the backbone and drop the head.

2. **`power_sampling/`** - Inference-time power sampling for any causal LM/VLM. Draws trajectories from `p^alpha` (alpha = 1/temperature) via an autoregressive Metropolis-Hastings refinement loop. No extra training, no reward model, no weights of its own. Model-agnostic via injected `LogitsFn`, tokenizer-agnostic via `TokenizerProtocol`.

Import from the leaf package, not from here - family packages carry no re-exports by design.

```
src/dl_techniques/models/common/
├── lm_pretraining/      # MLM/CLM pre-training wrappers
│   ├── mlm.py           # MaskedLanguageModel
│   ├── clm.py           # CausalLanguageModel
│   ├── utils.py         # create_mlm_training_model, visualize_mlm_predictions
│   └── __init__.py
└── power_sampling/      # Inference-time power sampling
    ├── sampler.py       # PowerSampler
    ├── forward.py       # make_logits_fn, make_batch_logits_fn, VLMForwardAdapter
    ├── config.py        # PowerSamplingConfig
    ├── protocols.py     # TokenizerProtocol, LogitsFn
    ├── ops.py           # _log_softmax, _nucleus_sample
    └── __init__.py
```

## How it works

### lm_pretraining

`MaskedLanguageModel` wraps an encoder, applies dynamic masking per step (80% `[MASK]`, 10% random, 10% unchanged), predicts original ids at masked positions. Head: `Dense(H, gelu) -> Dropout -> LayerNorm -> Dense(V)`. No weight tying. Loss: dense CE reduced by boolean mask as `sample_weight`.

`CausalLanguageModel` wraps a decoder, shifts batch by one, projects hidden states to vocab logits. Output head tied to backbone input embeddings when found (heuristic search); else untied `Dense` with warning. Causality probe at `build`: two forward passes differing at one position, raises `ValueError` if earlier positions move. Supports `skip_head=True` (backbone returns logits), `pre_shifted=True` (pre-shifted dataset), injectable `loss_fn`, `aggregate_backbone_losses=True` (adds `sum(backbone.losses)`).

### power_sampling

`PowerSampler` generates one block of tokens, then samples `mcmc_steps` cut points, re-generates from each cut point, and accepts/rejects via Metropolis-Hastings. Batching spans rejections only - on acceptance, rest of batch discarded and re-generated from new state.

```
prompt -> tokenize -> [CLS?] -> gen = prompt
for each block:
    naive_temp_generate -> append block at temp T
    draw K cut points idx ~ U[c, t-1]
    batch proposals from CURRENT gen
    MH in order: reject -> next proposal; accept -> gen=proposal, splice log-probs, discard rest, re-batch
return gen[strip:]
```

Proposal distribution: special-token masking -> sign-aware repetition penalty -> temperature scaling -> nucleus (top-p) sampling. Proposal log-prob is under truncated renormalized nucleus (the density the token was drawn from). Target log-prob is `base_log_prob / temperature` (density under `p^alpha`).

Three methods: `standard` (plain nucleus), `power` (MCMC), `max_swap` (deterministic greedy limit).

Model-call indirection: `make_logits_fn`/`make_batch_logits_fn` turn any callable model into `LogitsFn` closure. `VLMForwardAdapter` binds fixed image + `text_slice_start` (vision token count) for VLMs.

Pure NumPy post-logit; forward runs on model's device. No KV cache. No `keras.Model` subclass - stateless, no serialization.

## Files

- `lm_pretraining/` - MLM/CLM pre-training wrappers (see `lm_pretraining/README.md`)
- `power_sampling/` - Inference-time power sampling (see `power_sampling/README.md`)
- `__init__.py` - Docstring only, no re-exports

## How to use it

### MLM pre-training

```python
from dl_techniques.models.language.bert.model import BERT
from dl_techniques.models.common.lm_pretraining import MaskedLanguageModel

encoder = BERT.from_variant("tiny", vocab_size=500, max_position_embeddings=32)
mlm_model = MaskedLanguageModel(
    encoder=encoder,
    vocab_size=500,
    mask_token_id=4,
    special_token_ids=[0, 1, 2, 3],
)
mlm_model.compile(optimizer=keras.optimizers.AdamW(5e-5, weight_decay=0.01))
mlm_model.fit(train_dataset, epochs=1)
mlm_model.encoder.save("encoder.keras")
```

### CLM pre-training

```python
from dl_techniques.models.common.lm_pretraining import CausalLanguageModel

clm_model = CausalLanguageModel(
    backbone=decoder_backbone,
    vocab_size=50257,
    tie_weights=True,
    verify_causality=True,
)
clm_model.compile(optimizer=keras.optimizers.AdamW(5e-5))
clm_model.fit(train_dataset, epochs=1)
```

### Power sampling

```python
from dl_techniques.models.common.power_sampling import PowerSampler, PowerSamplingConfig

config = PowerSamplingConfig(
    temperature=0.25, mcmc_steps=10, block_num=8, max_tokens=100,
    pad_token_id=0,  # required for mcmc_steps >= 2
)
sampler = PowerSampler(model, tokenizer, config)
text, info = sampler.generate_text("The theory of relativity states that", method="power")
```

## Things to know

- **No re-exports from `common/__init__.py`** - import from the leaf package: `from dl_techniques.models.common.lm_pretraining import MaskedLanguageModel` and `from dl_techniques.models.common.power_sampling import PowerSampler`.
- **`lm_pretraining` is TensorFlow-backend only** - `train_step` uses `tf.GradientTape` directly.
- **`power_sampling` has no Keras model** - `PowerSampler` is a plain Python class, no `@register_dl_technique`, no `build`, no `get_config`. Reconstruct by re-instantiating.
- **`power_sampling` requires `pad_token_id`** when `ctx_len` is set OR `mcmc_steps >= 2` (eager check in `PowerSampler.__init__`).
- **VLM `text_slice_start` is caller's responsibility** - must equal vision-token sequence length.
- **Serialization**: `lm_pretraining` classes use `.keras` format via `register_dl_technique`. `power_sampling` has nothing to serialize.