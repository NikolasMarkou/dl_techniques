# Attention Layer Implementation Guide

This guide establishes the architectural standards, coding conventions, and best practices for implementing new attention layers within the `dl_techniques` framework.

**Goal:** Ensure all attention mechanisms—whether standard, efficient, or experimental—share a consistent API, utilize shared infrastructure (RoPE, Norms, Probability), and integrate seamlessly with the framework's modular ecosystem.

---

## 1. Core Design Philosophy

### The "Factory First" Approach
The framework relies on centralized factories to ensure consistency, serialization safety, and global configuration management. Your attention layer should not reinvent wheels; it should assemble existing, high-quality components.

*   **Do not** implement custom positional encodings if the **Embedding Module** already provides them.
*   **Do not** write custom probability functions if the **Probability Module** covers them.
*   **Do not** hardcode MLP blocks if the **FFN Module** offers a configurable equivalent.

### Keras 3.0 Compliance
*   **Separation of Concerns:** Create sub-layers in `__init__`, build them in `build()`, execute in `call()`.
*   **Serialization:** Every layer must be decorated with
    `@register_dl_technique("dl_techniques.layers.attention.<module>")`, imported from
    `dl_techniques.utils.keras_registration`, and implement a complete `get_config()`.

    ```python
    import keras
    from dl_techniques.utils.keras_registration import register_dl_technique

    @register_dl_technique("dl_techniques.layers.attention.multi_head_attention")
    class MultiHeadAttention(keras.layers.Layer):
        ...
    ```

    `keras.saving.get_registered_name(MultiHeadAttention)` resolves to
    `dl_techniques.layers.attention.multi_head_attention>MultiHeadAttention` (verified
    2026-08-29). The package string is the defining module's dotted path; only under
    `dl_techniques.models` is anything stripped (its 13 family directories and its 4 subfamily
    containers `image_restoration`, `keypoints`, `super_resolution`, `sam`), because a family is
    a filing decision rather than a namespace.

    **Never a bare `@keras.saving.register_keras_serializable()`.** Its key is `Custom>ClassName`,
    independent of the defining module, so two same-named classes claim one registry slot and
    whichever imports last silently wins every deserialization of both. The helper additionally
    binds `Custom>ClassName` as a legacy alias, which is why pre-2026-08-29 archives still load.
*   **Backend Agnostic:** Use `keras.ops` for all tensor manipulations. Avoid `tf.*` or `torch.*` specific calls.

---

## 2. API Standards & Naming Conventions

To resolve inconsistencies found in legacy layers, strictly adhere to these parameter names:

| Parameter Concept | Standard Name | Forbidden Names |
| :--- | :--- | :--- |
| **Model Dimension** | `dim` | `channels`, `attention_channels`, `units` |
| **Head Count** | `num_heads` | `heads`, `n_heads` |
| **Head Dimension** | `head_dim` | `key_dim`, `value_dim` (unless distinct) |
| **Dropout** | `dropout_rate` | `dropout`, `attn_dropout` |
| **Query Projection** | `query_proj` | `w_q`, `q_dense`, `q_linear` |
| **Output Projection** | `output_proj` | `w_o`, `o_dense`, `proj_dense` |

> **Carve-out — `channels` in the CNN family.** The table above governs *model dimensions*. The
> CNN-family layers (`channel`, `spatial`, `cbam`, `non_local`, `tripse1..4`) legitimately keep
> `channels`, because their argument is a real **channel count** of a `(batch, H, W, channels)`
> feature map, not a model/embedding dimension. This is an intentional, documented exception
> (`README.md`, "Available Attention Types" and "Layer-Specific Parameters"), it is part of the
> frozen factory surface, and it is **not** to be renamed. The general rule stands for every
> sequence-shaped layer.

### Standard Constructor Signature
```python
def __init__(
    self,
    dim: int,
    num_heads: int,
    head_dim: Optional[int] = None,
    dropout_rate: float = 0.0,
    use_bias: bool = False,
    # ... layer specific args ...
    **kwargs
)
```

---

## 3. Shared Components & Available Infrastructure

**CRITICAL:** Do not re-implement foundational logic. Check the specific modules below before writing custom code.

### 3.1. Probability Outputs (Attention Scores)
When calculating attention scores ($QK^T$), **never** hardcode `Softmax`. Use the unified `ProbabilityOutput` wrapper. This allows the user to easily switch between standard attention (`softmax`), sparse attention (`sparsemax`, `threshmax`), or entropy-aware attention (`adaptive`) via configuration.

**Usage:**
```python
from dl_techniques.layers.activations import ProbabilityOutput

# In __init__
self.score_activation = ProbabilityOutput(
    probability_type=score_activation_type, # e.g. "softmax"
    type_config=score_activation_config,    # e.g. {"axis": -1}
    name='score_activation'
)

# In call()
attn_weights = self.score_activation(scores)
```

**Supported Probability Types & Configurations:**

| Type | Description | Relevant Config (`type_config`) | Use Case |
| :--- | :--- | :--- | :--- |
| **`softmax`** | Standard exponential normalization. | `{'axis': -1}` | Standard Attention (Transformer). |
| **`sparsemax`** | Euclidean projection to simplex. Outputs exact zeros. | `{'axis': -1}` | Sparse Attention (Interpretability). |
| **`threshmax`** | Differentiable confidence thresholding. | `{'slope': 10.0, 'trainable_slope': False}` | Hard Gating / Noise Filtration. |
| **`adaptive`** | Entropy-driven inverse temperature, `softmax(z * max(polyval(c, H), 1))` where `H > 0.5` (arXiv 2410.01104). | `{'axis': -1, 'entropy_threshold': 0.5, 'max_beta': None}` | Keeping scores sharp over many keys. |
| **`ssmax`** | Scalable-Softmax, `softmax((s*log(n)+b)*z)`, learnable `s`, `b`. | `{'axis': -1, 'head_axis': 1, 'use_bias': False}` | Long context, sharpness that does not decay with the key length. |

*(Note: `ssmax` takes `n` from the `logit_mask` passed to `ProbabilityOutput`, otherwise from the size of the score axis. Attention layers that own a keep tensor pass the same keep they give `apply_attention_mask` as `logit_mask` through `ssmax_logit_mask` (section 3), so inside them `n` is the number of kept keys of the row: padding a batch does not change the unpadded rows, and a causal row has `i + 1`. A row that keeps nothing is rescued to keep everything and so has `n = K`. Layers with no keep tensor still see the padded key length: `non_local` (additive mask), `anchor`, `shared_weights_cross` and `mobile_mqa` (no mask read), the second `rpc` call and the routing and aggregation sites of `capsule_routing`; `rpc` and the convolutions around `area` change the output with the padded length for a reason other than `n`, measured with the softmax arm of `tests/test_layers/test_attention/test_the_ssmax_length_ignores_padding.py`. `head_axis=1` gives one scale per head for `(B, H, Q, K)` scores.)*

*(Note: `routing` and `hierarchical` types exist but are generally used for Mixture-of-Experts gating or classification heads, not internal attention scores).*

### 3.2. Embeddings & RoPE (`dl_techniques.layers.embedding`)
For relative positional encoding, use the embedding factory. Do not implement complex rotation math manually.

**Available RoPE Types:** 
*   `rope`: Standard Rotary Position Embedding.
*   `dual_rope`: For architectures splitting global/local contexts (e.g., Gemma).
*   `continuous_rope`: For 3D/spatial data.

```python
# ✅ CORRECT
from dl_techniques.layers.embedding import create_embedding_layer

# In __init__
self.rope = create_embedding_layer(
    'rope', 
    head_dim=self.head_dim, 
    max_seq_len=self.max_seq_len
)

# In call()
q_rotated = self.rope(q)
```

### 3.3. Internal Feed-Forward Logic (`dl_techniques.layers.ffn`)
If your attention mechanism requires complex internal gating, mixing, or compatibility functions (beyond simple linear projections), use the FFN factory.

**Available FFN Types:** `mlp`, `glu`, `geglu`, `swiglu`, `differential`, `gated_mlp`, `logic`, etc.

```python
# ✅ CORRECT: For a complex gating mechanism inside attention
from dl_techniques.layers.ffn import create_ffn_layer

self.gate_generator = create_ffn_layer(
    'glu', 
    hidden_dim=dim, 
    output_dim=dim
)
```

### 3.4. Normalization (`dl_techniques.layers.norms`)
Never hardcode `LayerNormalization`.

```python
# ✅ CORRECT
from dl_techniques.layers.norms import create_normalization_layer
self.norm = create_normalization_layer('layer_norm', axis=-1)
```

### 3.5. What lives in `common.py`

`dl_techniques/layers/attention/common.py` is this package's single home for the small,
provably-identical primitives that were previously re-derived across a dozen modules. It is
deliberately **flat**: thirteen module-level names, **no classes, no registry, no Keras
registration**. Import from it the way you would import `math`.

```python
from .common import (
    MASK_BIAS_VALUE,
    mask_dtype,
    apply_attention_mask,
    ssmax_logit_mask,
    validate_head_divisibility,
    compute_attention_scale,
    dtype_name,
    split_heads,
    merge_heads,
    create_qk_norms,
    NON_LOGIT_PROBABILITY_TYPES,
    validate_logit_probability_type,
    probability_axis,
)
```

Each entry below states its contract **and its limits**. The limits are not stylistic advice —
each one was established by measurement during the normalization sweep, and several sites
legitimately decline to adopt a helper for the reasons given.

#### `compute_attention_scale(head_dim) -> float`

Returns the softmax temperature `1 / sqrt(head_dim)` as a plain **Python float**.

*   **Call it from `__init__` or `build()`, NEVER from `call()`.** The Python scalar folds into
    the traced graph as a constant; computing it per call with `keras.ops.sqrt` adds a live op
    to every forward pass for a value fixed at construction time. Standing anchor
    `plan_2026-06-14_33b77a7a/D-002`.
*   **Adoption requires a bit-identity probe, not algebraic reasoning.** `1/sqrt(x)` has several
    spellings in the wild and they are *not* all bit-identical. Measured across 27 realistic head
    dims:

    | Existing spelling | Bit-identical to the helper? |
    | :--- | :--- |
    | `1.0 / math.sqrt(float(x))` | yes (0/27 mismatches) |
    | `1.0 / np.sqrt(x)` | yes (0/27 mismatches) |
    | `1.0 / (x ** 0.5)` | yes (0/27 mismatches) |
    | `x ** -0.5` | **NO — 16/27 last-ULP mismatches**, including `x = 2, 8, 32, 128` |

    `1.0 / (x ** 0.5)` performs a correctly-rounded square root followed by a correctly-rounded
    division; `x ** -0.5` goes through `pow` with a negative exponent and rounds once. Different
    rounding path, not a different formula. Family-resemblance reasoning ("both use `**`, so both
    must behave the same") gives the wrong answer here. **Probe before you swap.**
*   **Reciprocal only.** The helper computes `1/sqrt(d)` — a value the logits are *multiplied* by.
    A layer storing `self.scale = sqrt(head_dim)` and later **dividing** by it uses the opposite
    convention and must not adopt the helper without rewriting its `call()`.
    (`wave_field_attention.py` is such a site and is intentionally left alone.)

#### `dtype_name(x) -> str`

Returns the dtype of a tensor as a plain string (`'float16'`), the form `mask_dtype` and
`apply_attention_mask(out_dtype=...)` expect. It is `getattr(x.dtype, "name", None) or str(x.dtype)`:
a `tf.DType` renders as `"<dtype: 'float16'>"` under bare `str`, and `keras.backend.standardize_dtype`
is a banned Keras-2 residue. Pass the tensor, not a dtype. Every attention layer calls it; the idiom is
not re-spelled at a site (`test_common.py::TestDtypeName` walks the package). `lighthouse_attention.py`
takes a dtype object, not a tensor, so it keeps its own `getattr`.

#### `split_heads(x, num_heads, head_dim)` and `merge_heads(x)`

`split_heads` turns a projection `(B, L, num_heads * head_dim)` into `(B, num_heads, L, head_dim)`
(reshape, then transpose `(0, 2, 1, 3)`); `merge_heads` is its inverse and reads the head count and
width off the tensor, so a value tensor with its own width needs no extra argument.

*   **Pure data movement, nothing else.** No scale, norm, cast or mask lives in either helper, so
    they are bit-identical to the private reshape and transpose they replaced (outputs, weight
    paths and seeded draws equal at `atol=0` for float32 and mixed_float16, eager, under
    `tf.function` with a dynamic batch and length, and in a functional model with a `None` length).
*   **The batch is `-1` and the length comes from `keras.ops.shape(x)[1]`.** Do not pass a static
    length (a `None` length breaks) or thread a `batch_size`/`seq_len` through the call site.
    Call the helpers inside `call()`, not on a bare `KerasTensor`.
*   **Adopters:** `anchor_attention.py` (standard and hierarchical paths), `beit_attention.py`,
    `differential_attention.py`, `grouped_differential_attention.py`, `capsule_routing_attention.py` (q/k with `actual_key_dim`, v with
    `actual_value_dim`). `kimi_delta_attention.py` interleaves casts, L2 norms and softplus with the
    reshape and transposes tensors of other ranks, and `area_attention.py` uses a 5D layout, so
    neither adopts. The other modules that hand-roll the same split were not converted.

#### `create_qk_norms(qk_norm_type, qk_norm_kwargs, suffix="") -> (q_norm, k_norm)`

Builds the optional query/key norm pair: `(None, None)` when `qk_norm_type is None`, otherwise two
distinct unbuilt layers from `create_normalization_layer`, query first, named `q_norm{suffix}` and
`k_norm{suffix}` (weight paths, so passed through verbatim). Assign it as one statement,
`self.q_norm, self.k_norm = create_qk_norms(...)`, so Keras tracks q before k.

*   **Adopters (13 files, 15 pairs):** `area`, `capsule_routing` (inside `build()`), `differential` and
    `grouped_differential` (two pairs each, suffixes `_1` and `_2`), `group_query`, `hopfield`, `lighthouse`, `multi_head_cross`,
    `non_local`, `ring`, `rpc`, `shared_weights_cross`, `single_window`. Outputs, weight paths and
    order, and seeded values are equal at `atol=0` to the spelled-out blocks they replaced.
*   **Do NOT adopt where the norms are unconditional.** `gated_attention.py` defaults `qk_norm_type`
    to a string and has no "off" state; through the helper a `None` type would silently build a layer
    without QK-norm instead of raising the factory's error. `multi_head_latent_attention.py` creates a
    lone `q_norm` inside its `q_latent_dim` branch (no K partner) and `kv_norm`; neither is a pair.
    `test_common.py::TestCreateQkNorms` walks the package for a re-spelled pair.

#### `validate_logit_probability_type(probability_type, layer_name)` and `NON_LOGIT_PROBABILITY_TYPES`

Refuses the `ProbabilityOutput` types that do not take score logits: the ones that consume
features (`routing`, `deterministic_routing`, `routing_probabilities`, `hierarchical`,
`hierarchical_routing`) and `square_root_simplex`, which reads the coordinates of a free weight
and is sign invariant (the tuple is `NON_LOGIT_PROBABILITY_TYPES`). The value is lowered once, so `"Routing"` is refused too, for
consistency with the lowercase spelling that was already refused; the message
is `Invalid probability_type '<x>': not supported by <layer_name> ...`, and the phrases
`Invalid probability_type` and `not supported` are matched by two layer test files, so keep them.

*   **Adopters (16):** `anchor`, `area`, `capsule_routing`, `differential`, `grouped_differential`, `gated`, `group_query`,
    `hopfield`, `lighthouse`, `multi_head_cross`, `multi_head_latent`, `non_local`, `rpc`, `shared_weights_cross`,
    `single_window`, `window`. `anchor` and `area` refused nothing before they adopted the helper.
    Ten of the first fourteen compared case-sensitively before, so a mixed-case invalid type
    (`"Routing"`, `"Deterministic_Routing"`) was not refused there. Measured at the base commit: eight
    built and ran it (`multi_head_latent`, `rpc`, `gated`, `group_query`, `lighthouse`, `non_local`,
    `window`, `single_window`), two built and failed at the first call (`hopfield`,
    `shared_weights_cross`). A config that used to run is now an error: a deliberate change, valid
    configurations are unchanged.
*   A value that is not a `str` is not judged here; `ProbabilityOutput` reports it.
*   Do NOT re-spell the tuple at a layer: `test_common.py::TestValidateLogitProbabilityType` walks the
    package for it.

#### `probability_axis(probability_config)`

The axis a layer's own score normalisation reduces over, for `apply_attention_mask(..., rescue_axis=...)`:
`probability_config["axis"]` when present, else `-1`. Written
`rescue_axis=probability_axis(self.probability_config)`; `TestTheAdopterCountsAreMechanical` counts that
spelling to derive the layers that take the axis from their config (nine).

*   **Do NOT use it at `capsule_routing_attention.py`**: its axes (`-1`, `-2`, `-1`) are fixed per site by
    the routing maths. `beit` and `mean_shift` have no `probability_config` at all.

#### `validate_head_divisibility(dim, num_heads, *, dim_name=..., num_heads_name=...)`

Raises `ValueError` when `dim % num_heads != 0`. The `dim_name` / `num_heads_name` keywords let
each call site name **its own** constructor arguments (`hidden_size`, `embed_dim`, ...) in the
message while sharing one implementation.

*   **Do NOT adopt where the local check is conditional.** Several layers only validate when
    `head_dim is None` (i.e. when the head dimension is being derived); an unconditional helper
    call changes which inputs raise.
*   **Do NOT adopt where the local message carries a trailing clause telling the caller the actual
    fix** (e.g. "... or pass `head_dim` explicitly"). That clause is the useful half of the
    message.
*   Three files declined on exactly these grounds and carry a cross-reference comment instead:
    `gated_attention.py`, `linear_attention.py`, `capsule_routing_attention.py`.
*   Tests use `pytest.raises(..., match=...)`. Grep the file's test module for `match=` before
    swapping a message.

#### `MASK_BIAS_VALUE` + `mask_dtype(compute_dtype)`

A **pair**. `MASK_BIAS_VALUE = -1e9` is the additive bias applied to masked logits;
`mask_dtype()` returns the dtype the masked softmax/logsumexp chain must be evaluated in
(`float32`, or `float64` if the layer already computes there). Using the constant without the
dtype helper reintroduces the hazard it exists to prevent.

*   **fp16 hazard:** `np.float16(-1e9) == -inf` (verified, not assumed). Materialize the bias in
    `mask_dtype(...)`, run logits → bias → softmax there, and cast back at the end.
*   **Adopting the shared *constant* does not make a mask site safe.** The arithmetic form is
    itself the bug:

    ```python
    # ❌ WRONG — under mixed_float16, -1e9 -> -inf, so every UNMASKED position
    #            evaluates 0 * -inf = NaN. The whole output goes NaN even when
    #            the supplied mask masks nothing at all.
    scores = scores + (1.0 - mask) * MASK_BIAS_VALUE

    # ✅ CORRECT — cannot produce 0 * inf at all; the failure mode is removed
    #             structurally, not merely numerically.
    scores = scores + keras.ops.where(mask > 0, 0.0, MASK_BIAS_VALUE)
    ```

    **You should not be writing either line by hand.** As of
    `plan-2026-07-27T183600-b4ef45f0` the ten sites that carried the wrong form have all
    migrated to `apply_attention_mask` (below), which is the prescribed way to apply an
    attention mask in this package. `MASK_BIAS_VALUE` / `mask_dtype` remain exported for
    `energy_attention.py`'s private-alias contract and for a site that genuinely needs to build
    a bias by hand.

#### `apply_attention_mask(logits, keep, *, out_dtype=None, rescue_axis=-1)`

*Signature note: `rescue_axis` is `int | Sequence[int] | None`; `-1` is the default, `None` the opt-out.*

**The prescribed way to apply an attention mask.** It performs the `ops.where` bias
application that `MASK_BIAS_VALUE` / `mask_dtype` only describe, inside `mask_dtype(...)`,
so the `0 * -inf = NaN` product cannot be formed at all.

```python
from .common import apply_attention_mask

# `mask` is this site's own already-broadcast `1 = keep` mask. Its own
# expand_dims / reshape / repeat / cast sequence is unchanged and stays above.
scores = apply_attention_mask(scores, mask, out_dtype=scores_dtype)
```

*   **Polarity is the CALLER's job — the helper never infers it.** `keep` is the *keep
    predicate*: any tensor broadcastable to `logits` whose nonzero/True entries mean "attend
    here". Pass your site's own spelling **verbatim**. `rpc_attention.py` spells it
    `ops.not_equal(mask, 0)` because its native convention is `mask == 0` means masked;
    `capsule_routing_attention.py` passes a raw boolean straight through; the other nine pass
    their `1 = keep` float mask. A uniform `mask > 0` rewrite **inverts** masking at two of the
    eleven sites with **no shape error and no exception** — the layer then attends only to padding
    and a finiteness test happily passes. That is why the predicate is an argument.
*   **`out_dtype=None` (the default) returns in `mask_dtype(...)`,** keeping the whole
    logits → bias → softmax chain at ≥ float32. Pass the compute dtype explicitly only where the
    downstream consumer is verified safe with `-inf` entries — which is the common case, because
    a `keras.layers` softmax sub-layer with `autocast=True` would drag a float32 tensor back to
    float16 anyway.
*   **`rescue_axis=-1` (the default) turns on the degenerate-row rescue:** a slice of the key
    axis that keeps NOTHING is treated as keeping EVERYTHING, so no all-`-inf` softmax row is
    ever formed. `rescue_axis=None` is the explicit opt-out. The axis is **never inferred** — a
    softmax that reduces elsewhere must name its own axis, for the same reason polarity is not
    inferred. `rescue_axis` may be an `int` **or a tuple/list of ints** (`keras.layers.Softmax`
    accepts a tuple `axis`), in which case the rescue is *joint* over those axes — a whole
    reduced block that keeps nothing keeps everything (D-018).
*   **A `keep` that cannot mask is a `ValueError`, not a silent no-op (D-017).** If `keep` is
    statically size 1 along *every* named `rescue_axis` while `logits` is longer there, the bias
    is constant along the axis the softmax reduces over — and softmax is invariant to a constant
    shift of that axis, so the mask provably has no effect *in any implementation*. That layout
    (a `(B, H, Q, 1)` query-axis mask where a key-axis mask was expected) now raises. A genuinely
    length-1 key axis — single-token decode, `logits` size 1 too — is ordinary input and is not
    rejected, and neither is an extent that is unknown at trace time, so the guard is a
    static-shape diagnostic rather than a runtime contract.
*   **The count of adopters lives in exactly one place.** `common.py`'s module docstring carries
    it together with the two `grep` commands that derive it, pinned by
    `test_common.py::TestTheAdopterCountsAreMechanical`. Do not restate it here or in an anchor.
*   **Counter-example, and the reason the axis is explicit: `ring_attention.py`.** Its online
    softmax processes one key-axis *tile* at a time, so inside the loop a "row" is a tile, not
    the full key axis. A per-tile `rescue_axis=-1` reads every entirely-masked tile as
    degenerate and **un-masks the future** under a causal mask — measured by injection at
    **24.14** movement in a query block that should not have been able to see the perturbed
    token, while every finiteness test in the module still passed. Ring therefore passes
    `rescue_axis=None` per tile and rescues **once, over the full key axis, before** its block
    loop.
*   **Do not add a second masking helper to `common.py`.** The rescue lives in one private
    function (`_rescued_keep`) precisely so there is exactly one implementation; a sibling helper
    is a named STOP condition in that plan's complexity budget. `ssmax_logit_mask` (below) is not
    one: it returns that same rescued keep.

#### `ssmax_logit_mask(attn_prob, logits, keep, *, rescue_axis=-1)`

Returns the rescued keep as the `logit_mask` of a Scalable-Softmax probability layer, or `None`
when `attn_prob.needs_length_mask` is false (every strategy but `scalable_softmax`). Scalable-Softmax
scales the logits by `s * log(n)`; without a `logit_mask` it reads `n` from the size of the key axis,
which inside an attention layer is the padded length and, for a causal row, `K` instead of `i + 1`.

```python
logit_mask = ssmax_logit_mask(self.attn_prob, scores, keep, rescue_axis=probability_axis(self.probability_config))
scores = apply_attention_mask(scores, keep, out_dtype=scores_dtype, rescue_axis=probability_axis(self.probability_config))
attn = self.attn_prob(scores, logit_mask=logit_mask)
```

*   **Pass the same `keep` and the same `rescue_axis` as `apply_attention_mask`.** The result is the
    RESCUED keep: a row that keeps nothing is biased nowhere by `apply_attention_mask`, so it must count
    `n = K`; the raw keep would give it `n = 0`. A layer whose keep provably never empties a row
    (`lighthouse`, causal with the diagonal kept) passes `rescue_axis=None`.
*   **A layer never spells a probability type to decide.** `needs_length_mask` of `ProbabilityOutput`
    is the one place that knows which strategy counts length.
*   **Covered**: `multi_head_cross` (so `multi_head` and `perceiver`), `differential`,
    `grouped_differential`, `group_query`, `multi_head_latent`, `gated`, `area`, `hopfield`,
    `single_window` (so `window`), the first site of `capsule_routing`, and `lighthouse` (its local
    causal keep). Guard: `tests/test_layers/test_attention/test_the_ssmax_length_ignores_padding.py`.
*   **One measured exception to "just adopt it":** the helper *adds* the bias. A site that
    previously *replaced* the score with `-1e9` is indistinguishable in float32/float16 (one ULP
    at 1e9 is 64) but differs in float64. That bit the `rpc_attention.py` migration; see D-005.

---

## 4. Implementation Patterns

### Pattern A: The Wrapper (Preferred)
If your layer is a variation of standard attention (e.g., specific masking, cross-modal setup), wrap `MultiHeadCrossAttention` or standard `keras.layers.MultiHeadAttention`.

### Pattern B: The Monolith (For Novel Architectures)
If the mathematical operation is fundamentally different (e.g., `RingAttention`, `LinearAttention`, `KimiDeltaAttention`), implement from scratch using `keras.ops`.

**Example:**
```python
import keras 
from dl_techniques.layers.activations import ProbabilityOutput
from dl_techniques.utils.keras_registration import register_dl_technique

@register_dl_technique("dl_techniques.layers.attention.my_new_attention")
class MyNewAttention(keras.layers.Layer):
    def __init__(self, dim, num_heads, prob_type="softmax", prob_config=None, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.prob_type = prob_type
        self.prob_config = prob_config or {}
        
        # 1. Define Sub-layers (Unbuilt)
        self.query_proj = keras.layers.Dense(dim, name="query_proj")
        
        # Use ProbabilityOutput for score normalization
        self.score_activation = ProbabilityOutput(
            probability_type=self.prob_type,
            type_config=self.prob_config
        ) 
        self.output_proj = keras.layers.Dense(dim, name="output_proj")
        
    def build(self, input_shape):
        # 2. Build Sub-layers Explicitly
        B, L, D = input_shape
        self.query_proj.build(input_shape)
        # Build probability layer (assuming scores shape B, H, L, L)
        self.score_activation.build((B, self.num_heads, L, L)) 
        self.output_proj.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, mask=None):
        # 3. Use keras.ops for logic
        q = self.query_proj(inputs)
        # ... calculation of scores ...
        attn_weights = self.score_activation(scores) # Apply Softmax/Sparsemax/etc
        # ... application to values ...
        return self.output_proj(out)
        
    def get_config(self):
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "num_heads": self.num_heads,
            "prob_type": self.prob_type,
            "prob_config": self.prob_config
        })
        return config
```

---

## 5. Factory Integration Checklist

When adding a new layer, you must update `dl_techniques/layers/attention/factory.py`.

1.  **Define Type Literal:** Add your layer string to `AttentionType`.
2.  **Update Registry:** Add mapping in `ATTENTION_REGISTRY`.
3.  **Define Params:** Add parameter definitions to the same `ATTENTION_REGISTRY` entry.
    *   Define `required_params` (validation will fail if missing).
    *   Define `optional_params` with defaults.

**Example `ATTENTION_REGISTRY` entry:**
```python
'my_new_attention': {
    'class': MyNewAttention,
    'required_params': ['dim', 'num_heads'],
    'optional_params': {
        'dropout_rate': 0.0,
        'prob_type': 'softmax',     # Expose probability type
        'prob_config': None,        # Expose probability config
        'use_bias': True
    }
}
```

---

## 6. Common Pitfalls to Avoid

1.  **Implicit Reshaping:** Do not assume 3D inputs (`B, S, D`). If your layer supports Vision (4D), handle it explicitly or validate/raise error in `build`.
2.  **Hardcoded Integers:** Avoid magic numbers for head dimensions. Calculate them dynamically: `self.head_dim = dim // num_heads`.
3.  **Missing `get_config`:** If you add a parameter to `__init__`, you **must** add it to `get_config`.
4.  **Mixed Backends:** Never import `torch` or `tensorflow` directly inside the layer unless absolutely necessary for a specific backend-only optimization.
5.  **Ignoring Factories:** Hardcoding `keras.activations.softmax` instead of `ProbabilityOutput`, or hardcoding manual RoPE math instead of `create_embedding_layer('rope')`.

---

## 7. Migration of Legacy Layers

If refactoring an existing layer found in the codebase:
1.  Rename `channels` -> `dim` — **except** in the CNN family (`channel`, `spatial`, `cbam`,
    `non_local`, `tripse*`), where `channels` is a real channel count and is a deliberate,
    frozen carve-out. See the note under section 2's naming table.
2.  Replace manual `BatchNormalization` with `create_normalization_layer`.
3.  **Replace manual `Softmax` calls with `ProbabilityOutput` (defaulting to 'softmax').**
4.  **Replace manual RoPE math with `create_embedding_layer('rope')`**.
5.  Adopt the shared masking / validation / scale primitives from `common.py` (section 3.5)
    instead of re-deriving them — **but only after checking that adoption is behavior-neutral
    at your call site**, per the limits documented there.
6.  Ensure `build()` builds *all* sub-layers.

**Known deferred de-duplication:** several modules still hand-roll their own Q/K/V head reshape
and scaled-dot-product scoring. The head layout (`split_heads` / `merge_heads`) is now shared where
it is pure data movement (anchor, beit, differential, capsule routing; see section 3.5): reshaping and
transposing do not change numerics. What still differs between modules, and still keeps a shared
`scaled_dot_product_attention` out of `common.py`, is the **scale placement** (beit multiplies `q` by
the scale before the matmul, the others multiply the scores after it) and the mask and softmax
sequencing. Unifying those changes rounding, so it needs a plan that verifies per-file numeric
equivalence.