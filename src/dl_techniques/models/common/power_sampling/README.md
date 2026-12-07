# Power Sampling: Inference-Time Reasoning for Any Causal LLM/VLM

**Power sampling** draws trajectories from the *power distribution* `p^alpha` (`alpha = 1/temperature`) instead of the base distribution `p`, using an autoregressive **Metropolis-Hastings refinement loop** to improve *global* trajectory quality rather than *local* per-token confidence.

It is an inference-time method: no extra training, no reward model, no weights of its own. **There is no model class in this package and no `create_*` factory** - nothing here subclasses `keras.Model`. It is model-agnostic (any callable LM/VLM behind an injected `logits_fn`) and tokenizer-agnostic (anything satisfying `TokenizerProtocol`).

## What it is for

Standard autoregressive decoding samples one token at a time from `p`. Low-temperature sampling sharpens the distribution, but only *locally*:

```
p_T(x_t | x_<t)  ∝  p(x_t | x_<t)^(1/T)

Asks: "How likely is THIS token, right now?"
Failure: a confident-but-wrong early token greedily commits the model
         to a globally poor trajectory.
```

Pushing `T` toward 0 to chase quality collapses generation toward greedy decoding, destroying diversity and exploration. Power sampling instead reweights whole sequences:

```
p_alpha(x_1..x_n)  ∝  p(x_1..x_n)^alpha,  alpha = 1/T

Asks: "If I pick this token, how GOOD are the futures?"
```

It keeps the proposal temperature in a usable range and lets the **MH acceptance rule** do the trajectory-level sharpening, so high `alpha` improves coherence without zeroing out diversity.

## How it works

The engine generates one block of tokens at a time. After each block it samples `mcmc_steps` cut points, re-generates from each cut point to the end, and accepts or rejects each via Metropolis-Hastings.

```
prompt ──► tokenize ──► [optional CLS prepend] ──► gen = prompt

for each block:
   naive_temp_generate  ──► append this block's tokens at temperature T,
                            recording proposal and target log-probs
   sample K = mcmc_steps cut points, ONCE per block:  idx_k ~ U[c, t-1]
   batch the proposals STILL OWED, all cut from the CURRENT gen
                            ── one batched forward per generation step ──
   Metropolis-Hastings, in order:
       reject ──► state unchanged; consume the next queued proposal
       accept ──► gen = proposal, splice its log-probs,
                  DISCARD the rest of the batch and re-generate

return gen[strip:]     (strip the CLS prefix only if one was added)
```

**Why the batch is discarded on acceptance.** Batching spans a run of *rejections* only: a rejection leaves the chain state unchanged, so proposals queued behind it are still valid draws from `q(.|x)`. An *acceptance* moves the state, so everything queued behind it would have been drawn from a state the chain never occupied. Expected batched forward rounds per block: `1 + (number of acceptances)` - one at 0% acceptance, `mcmc_steps` at 100%.

Cut points are pre-drawn because `idx ~ Uniform[c, t-1]` does not depend on the chain state. The *continuations* do, and are not pre-drawn across an acceptance.

Per-block token counts come from `_block_sizes(max_tokens, block_num)`, which distributes the remainder so every block gets at least one token and they sum exactly to `max_tokens` - `_block_sizes(10, 4)` is `[3, 3, 2, 2]`, not four blocks of 2. `block_num > max_tokens` is clamped down with a warning.

## Files

- `sampler.py` - `PowerSampler` class: main entry point, three generation methods.
- `forward.py` - `make_logits_fn`, `make_batch_logits_fn`, `VLMForwardAdapter`: turn any callable model into a `LogitsFn` closure.
- `config.py` - `PowerSamplingConfig`: dataclass with algorithm hyperparameters and tokenizer/model identity fields.
- `protocols.py` - `TokenizerProtocol`, `LogitsFn`: duck-typed interfaces decoupling sampler from concrete models/tokenizers.
- `ops.py` - `_log_softmax`, `_nucleus_sample`: pure-NumPy sampling primitives (exported for test numerics).
- `__init__.py` - Exports all public symbols.
- `README.md` - This file.

## How to use it

```python
from dl_techniques.models.common.power_sampling import (
    PowerSampler, PowerSamplingConfig,
)

model = build_my_causal_lm()      # any callable returning {"logits": float32[B,T,V]}
tokenizer = get_my_tokenizer()    # any object with encode(str)->List[int], decode(List[int])->str

config = PowerSamplingConfig(
    temperature=0.25,             # alpha = 4
    mcmc_steps=10,
    block_num=8,
    max_tokens=100,
    pad_token_id=0,               # REQUIRED at mcmc_steps >= 2 - see Configuration
)
sampler = PowerSampler(model, tokenizer, config)

text, info = sampler.generate_text("The theory of relativity states that", method="power")
print(text)
print(f"acceptance: {info['acceptance_ratio']:.1%} | alpha: {info['alpha']} | {info['elapsed_s']:.1f}s")
```

### VLM example

```python
from dl_techniques.models.common.power_sampling import (
    PowerSampler, PowerSamplingConfig, VLMForwardAdapter,
)

adapter = VLMForwardAdapter(
    vlm, image,
    image_key="images", token_key="text_tokens",
    text_slice_start=196,               # CALLER-supplied vision-token count
    logits_key="logits",
)
config = PowerSamplingConfig(temperature=0.25, mcmc_steps=6, block_num=6,
                             max_tokens=64, pad_token_id=0)
sampler = PowerSampler(vlm, tokenizer, config, logits_fn=adapter.as_logits_fn())
text, info = sampler.generate_text("Describe the image:", method="power")
```

### Generation methods

| Method | Returns | `info` keys |
|--------|---------|-------------|
| `generate_standard(prompt, temperature=0.85, top_p=0.92, max_tokens=100, repetition_penalty=1.3)` | `(List[int], Dict)` | `elapsed_s`, `tokens_generated`, `tok_per_s` |
| `mcmc_power_sample(prompt, temperature=None, mcmc_steps=None, max_tokens=None, block_num=None)` | `(List[int], Dict)` | `acceptance_ratio`, `acceptances`, `total_steps`, `elapsed_s`, `alpha` |
| `max_swap(prompt, ... same overrides ...)` | `(List[int], Dict)` | same, minus `alpha` |
| `generate_text(prompt, method="power", **kwargs)` | `(str, Dict)` | dispatch + decode |

`generate_text` accepts `method` in `{"standard", "power", "max_swap"}` and raises `ValueError` on anything else. `None` overrides fall back to config values.

## Configuration Reference

`PowerSamplingConfig` is a plain `@dataclass` - not a Keras component, no registration, no `get_config`.

| Field | Default | Meaning |
|-------|---------|---------|
| `temperature` | `0.25` | Proposal temperature; power exponent is `alpha = 1/temperature`. |
| `mcmc_steps` | `10` | MH proposals generated and evaluated per block. |
| `block_num` | `16` | Generation blocks; refinement runs after each. |
| `max_tokens` | `512` | Total tokens, split across blocks by `_block_sizes`. |
| `top_p` | `0.92` | Nucleus threshold for the proposal distribution. |
| `repetition_penalty` | `1.3` | Sign-aware penalty on recently generated tokens. |
| `repetition_window` | `50` | How many recent tokens it considers. |
| `special_token_ids` | `set()` | Ids masked to `-1e9`. Empty by default - supply your model's. |
| `cls_token_id` | `None` | Token prepended to every prompt. `None` => no prepend, nothing stripped. |
| `pad_token_id` | `None` | Right-padding id. **Required when `ctx_len` is set OR `mcmc_steps >= 2`**. |
| `ctx_len` | `None` | Fixed context length for fixed-shape models. `None` => variable-length, unpadded. |

**The identity fields carry no GPT-2 / CliffordNet defaults.** They are empty/`None` so the engine drives any model; restoring hard-coded ids would silently mis-mask every other model.

## Things to know

- **GPU forward / CPU NumPy split.** The model forward runs on whatever device the model uses; everything after the logits - `_log_softmax`, masking, repetition penalty, nucleus sampling, the MH test - is NumPy on CPU. This keeps the sampling math out of the compiled graph and avoids retraces.
- **No KV cache.** Every forward pass recomputes all positions. Designed for offline/batch inference, not real-time streaming.
- **`pad_token_id` is required in two cases**, both refused eagerly by `PowerSampler.__init__`:
  - `ctx_len` is set (fixed-shape forward passes), **and**
  - `mcmc_steps >= 2` on the wrapped-model path - MCMC proposals are re-generated from random cut points, so the proposal batch holds prefixes of unequal length and must be right-padded to the batch maximum.
- **`text_slice_start` for VLMs** is the caller's responsibility and must equal the vision-token sequence length. A wrong value gathers logits from inside the vision prefix and produces garbage.
- **Statelessness:** `PowerSampler` owns no weights and is not a `keras.Model` - no registration, no `build`, no `get_config`. Reconstruct by re-instantiating.
- **`generate_standard` does not mutate `self.config`:** per-call overrides go through a transient `dataclasses.replace` copy restored in a `finally` block.
- **Cost model:** roughly `(1 + mcmc_steps)`x the `standard` baseline at 0% acceptance. Acceptances add speculative waste: proposals queued behind an accepted one are thrown away.

## Troubleshooting

| Symptom | Cause |
|---------|-------|
| Acceptance ratio near 0 | Proposal and target distributions too far apart. Raise `temperature`, reduce `mcmc_steps`, or use `max_swap`. |
| `ValueError: pad_token_id is required when mcmc_steps >= 2` | Working as intended. Supply a pad id, or drop to `mcmc_steps=1`. |
| `ValueError: logits_key='logits' not found` | Model does not return a dict keyed `"logits"`. Bare tensor: `logits_key=None`. Different key: pass it. |
| VLM output is garbage | Wrong `text_slice_start` - must equal vision-token sequence length. |
| Decoded text has leading space | Tokenizer artifact (BPE encodes leading space into first token). |

## References

- Karan, A. & Du, Y., 2025. *Reasoning with Sampling: Your Base Model is Smarter Than You Think*. https://arxiv.org/abs/2510.14901
- Bou Ammar, H. et al., 2026. *Scalable Power Sampling for LLM Reasoning*. https://arxiv.org/abs/2601.21590