# Power Sampling: Inference-Time Reasoning for Any Causal LLM/VLM

Path: `src/dl_techniques/models/common/power_sampling`
Purpose: Model-agnostic, tokenizer-agnostic inference-time power sampling (MCMC over trajectories) for any causal LM/VLM.

## Scope

This package contains **no `keras.Model` subclasses** and no `create_*` factory. It is a pure inference-time decoding algorithm implemented in NumPy on top of an injected `LogitsFn` closure. The sampler is decoupled from any concrete model or tokenizer via `TokenizerProtocol` and `LogitsFn`. It works with any callable LM/VLM returning logits, including CliffordNetLM, GPT-2, generic HF models, and VLMs (via `VLMForwardAdapter`).

Exports: `PowerSampler`, `PowerSamplingConfig`, `TokenizerProtocol`, `LogitsFn`, `make_logits_fn`, `make_batch_logits_fn`, `VLMForwardAdapter`, `_log_softmax`, `_nucleus_sample`.

## Architecture

### PowerSampler (sampler.py)

Main entry point. Driven by:
- Single-position `LogitsFn` (`_logits_fn`)
- Optional batched `LogitsFn` (`_batch_logits_fn`) - built automatically when a model is passed, falls back to looping single fn when only a closure is injected
- `TokenizerProtocol` object (encode/decode only)

**MCMC block loop** (mcmc_power_sample / max_swap):
1. `naive_temp_generate`: generate one block of tokens at temperature T, recording proposal log-probs (`log_probs_norm`) and target log-probs (`log_probs_unnorm = alpha * base_log_prob`).
2. Draw `mcmc_steps` cut points `idx ~ Uniform[c, t-1]` once per block (c = context length, t = current sequence length).
3. Batch proposals still owed, all cut from the **current** `gen`.
4. MH acceptance in order: reject -> state unchanged, consume next proposal; accept -> `gen = proposal`, splice log-probs, **discard rest of batch and re-generate**.
5. Repeat for each block.

**Proposal distribution** (`_sample_token`):
1. Special-token masking: `logits[sid] = -1e9` for `sid in special_token_ids`.
2. Sign-aware repetition penalty: for recent tokens in window, divide logit by `repetition_penalty` if `>= 0`, multiply if `< 0`.
3. Temperature scaling: `logits / temperature`.
4. Nucleus (top-p): keep smallest set with cumulative prob >= `top_p`, renormalize, sample.
5. Returns `(token_id, log_prob_norm, log_prob_unnorm)` where `log_prob_norm` is the log-prob under the **truncated, renormalized** nucleus (the proposal density), and `log_prob_unnorm` is `base_log_prob / temperature` (the target density under `p^alpha`).

**Max-swap** (`max_swap`): deterministic greedy limit. Accepts proposal iff trajectory log-prob strictly improves: `log_r = sum(target_prop) - sum(target_cur) > 0`.

**Standard generation** (`generate_standard`): plain nucleus sampling baseline. Uses transient `dataclasses.replace` of config for per-call `top_p`/`repetition_penalty` overrides, restored in `finally`.

### Model-call indirection (forward.py)

- `make_logits_fn(model, ctx_len, pad_id, logits_key, position, text_slice_start, extra_inputs, token_key) -> LogitsFn`: single-sequence closure mapping `List[int]` -> `float32[V]`. Handles variable-length (no `ctx_len`) or fixed-shape (right-pad to `ctx_len` with `pad_id`). Dict input when `extra_inputs` provided (VLM). Gather index: `text_slice_start + (real - 1)` for `position=-1` (last real token). Pure NumPy indexing, no `tf.gather_nd`.
- `make_batch_logits_fn(...)`: batched version, `List[List[int]]` -> `float32[B, V]`. Right-pads variable-length batch to max length when `ctx_len=None`. Numpy fancy indexing `logits[np.arange(B), idx]`.
- `VLMForwardAdapter`: binds a VLM, fixed image, and `text_slice_start` (vision token count). `.as_logits_fn()` / `.as_batch_logits_fn()` return closures bound to the fixed image.

### Config (config.py)

`PowerSamplingConfig` - plain `@dataclass`. No Keras registration, no `build`/`get_config`. Algorithm hyperparameters (temperature, mcmc_steps, block_num, max_tokens, top_p, repetition_penalty, repetition_window) plus tokenizer/model identity fields (special_token_ids, cls_token_id, pad_token_id, ctx_len). Identity fields default empty/`None` - no GPT-2/CliffordNet defaults.

### Protocols (protocols.py)

- `TokenizerProtocol` (runtime_checkable Protocol): only `encode(str) -> List[int]` and `decode(List[int]) -> str`. Vocab metadata intentionally NOT in protocol - supplied via config.
- `LogitsFn = Callable[[np.ndarray], np.ndarray]`: maps token-id array to single logit vector for target position.

### Ops (ops.py)

- `_log_softmax(logits) -> np.ndarray`: numerically stable log-softmax.
- `_nucleus_sample(logits, top_p) -> Tuple[int, float]`: samples token, returns `(token_id, log_prob)` where log_prob is under the **truncated, renormalized** nucleus (the proposal density). Exported for test numerics.

## Key files

| File | Role | Notes |
|------|------|-------|
| `sampler.py` | `PowerSampler` | Main class, three generation methods |
| `forward.py` | `make_logits_fn`, `make_batch_logits_fn`, `VLMForwardAdapter` | Model-call indirection |
| `config.py` | `PowerSamplingConfig` | Dataclass config |
| `protocols.py` | `TokenizerProtocol`, `LogitsFn` | Duck-typed interfaces |
| `ops.py` | `_log_softmax`, `_nucleus_sample` | Pure-NumPy primitives |
| `__init__.py` | Exports | All public symbols |

## Public interface

### PowerSampler

```python
PowerSampler(
    model_or_logits_fn,           # callable model OR pre-built LogitsFn
    tokenizer: TokenizerProtocol, # encode/decode
    config: Optional[PowerSamplingConfig] = None,
    *,
    logits_fn: Optional[LogitsFn] = None,  # explicit closure override
) -> PowerSampler
```

Methods:
- `generate_standard(prompt, temperature=0.85, top_p=0.92, max_tokens=100, repetition_penalty=1.3) -> (List[int], Dict)`
- `mcmc_power_sample(prompt, temperature=None, mcmc_steps=None, max_tokens=None, block_num=None) -> (List[int], Dict)`
- `max_swap(prompt, temperature=None, mcmc_steps=None, max_tokens=None, block_num=None) -> (List[int], Dict)`
- `generate_text(prompt, method="power", **kwargs) -> (str, Dict)` - dispatch + decode
- `_forward(token_ids) -> np.ndarray[V]` - single forward
- `_forward_batch(batch_token_ids) -> np.ndarray[B, V]` - batched forward
- `_sample_token(logits, temperature, recent_tokens) -> (token_id, log_prob_norm, log_prob_unnorm)`
- `_batched_generate(prefixes, num_tokens_list, temperature) -> (seqs, log_probs_norm, log_probs_unnorm)`
- `_batch_proposals(gen, indices, t, temperature) -> (proposals, lp_props, target_lp_props)`
- `_block_sizes(max_tokens, block_num) -> List[int]` - static method, remainder distributed to leading blocks

### Model-call indirection

```python
make_logits_fn(
    model, ctx_len=None, pad_id=None, logits_key="logits",
    position=-1, text_slice_start=0, extra_inputs=None, token_key="text_tokens"
) -> LogitsFn

make_batch_logits_fn(...) -> Callable[[List[List[int]]], np.ndarray]

VLMForwardAdapter(
    model, image, *,
    image_key="images", token_key="text_tokens",
    text_slice_start, logits_key="logits", ctx_len=None, pad_id=None
)
# .as_logits_fn() -> LogitsFn
# .as_batch_logits_fn() -> Callable[[List[List[int]]], np.ndarray]
```

### Config

```python
@dataclass
class PowerSamplingConfig:
    temperature: float = 0.25
    mcmc_steps: int = 10
    block_num: int = 16
    max_tokens: int = 512
    top_p: float = 0.92
    repetition_penalty: float = 1.3
    repetition_window: int = 50
    special_token_ids: Set[int] = field(default_factory=set)
    cls_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None
    ctx_len: Optional[int] = None
```

### Protocols

```python
@runtime_checkable
class TokenizerProtocol(Protocol):
    def encode(self, text: str) -> List[int]: ...
    def decode(self, ids: List[int]) -> str: ...

LogitsFn = Callable[[np.ndarray], np.ndarray]
```

### Ops

```python
_log_softmax(logits: np.ndarray) -> np.ndarray
_nucleus_sample(logits: np.ndarray, top_p: float) -> Tuple[int, float]
```

## Data shapes

- `LogitsFn` input: `int32[T]` or `int32[1, T]` (single) / `List[List[int]]` (batched)
- `LogitsFn` output: `float32[V]` (single) / `float32[B, V]` (batched)
- Model output expected: `{"logits": float32[B, T, V]}` (dict) or bare `float32[B, T, V]` (tensor, `logits_key=None`)
- VLM model input: `{image_key: image, token_key: int32[B, T]}` (dict)
- Tokenizer: `encode(str) -> List[int]`, `decode(List[int]) -> str`

## Invariants and constraints

- **No Keras model subclass** - `PowerSampler` is a plain Python class, no `@register_dl_technique`, no `build`, no `get_config`.
- **No TensorFlow import at module load** - only NumPy. Forward runs on model's device; sampling math is NumPy on CPU.
- **`pad_token_id` required** when `ctx_len` is set OR `mcmc_steps >= 2` on wrapped-model path. Checked eagerly in `__init__` and `_require_pad_id_for_batched_proposals`.
- **Batched proposals span rejections only** - on acceptance, rest of batch discarded and re-generated from new state.
- **Cut points drawn once per block** - `idx ~ Uniform[c, t-1]` does not depend on chain state.
- **`text_slice_start` for VLM** is caller's responsibility - must equal vision-token sequence length.
- **`generate_standard` config immutability** - per-call overrides via `dataclasses.replace` in `try/finally`.
- **`_nucleus_sample` returns proposal density** - log-prob under truncated renormalized nucleus, NOT full-vocabulary log-softmax. This is the `q(x|x')/q(x'|x)` factor in MH ratio.

## Dependencies

Internal:
- `dl_techniques.utils.logger` - centralized logging

External: `numpy`, `dataclasses`, `typing`, `time`, `random`.

No `tensorflow`, `keras`, or tokenizer library imports at module load.

## Failure modes

| Symptom | Cause |
|---------|-------|
| `ValueError: pad_token_id is required when mcmc_steps >= 2` | Eager check in `__init__`; supply pad_id or use `mcmc_steps=1` or inject `logits_fn`. |
| `ValueError: logits_key='logits' not found` | Model output dict missing key; pass correct `logits_key` or `logits_key=None` for bare tensor. |
| `ValueError: gather_idx out of range` | `text_slice_start` + `real` exceeds model output sequence length; check VLM vision-token count. |
| Acceptance ratio ~0 | Proposal/target too far apart; raise temperature, lower mcmc_steps, or use `max_swap`. |
| VLM output garbage | Wrong `text_slice_start` (must equal vision token count). |
| Leading space in decoded text | Tokenizer artifact (BPE leading space encoding). |

## Working here

- Docstring style: Sphinx/reST (follow existing files).
- No `print` - use `dl_techniques.utils.logger`.
- Pure NumPy post-logit; no Keras/TensorFlow in sampling math.
- No model weights, no serialization, no `get_config`.
- Tests: `tests/test_models/test_power_sampling/` (keras-free mock suite). Run: `pytest tests/test_models/test_power_sampling/ -vvv`.
- When changing proposal distribution: update both `_sample_token` and `_nucleus_sample` numerics; tests pin exact values.
- When changing MH acceptance: verify chain discipline (batch discard on acceptance, cut points re-drawn per block, not across acceptance).
- When adding a new generation method: follow `mcmc_power_sample` pattern, add to `generate_text` dispatch.