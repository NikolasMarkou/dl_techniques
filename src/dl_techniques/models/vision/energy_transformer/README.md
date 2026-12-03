# Energy Transformer — Image Models

Keras 3 implementation of the image models from **Hoover et al., "Energy Transformer", NeurIPS 2023** ([arXiv:2302.07253](https://arxiv.org/abs/2302.07253)): a masked-image-completion model (the paper's §3 model) and a classifier that shares the same trunk.

The Energy Transformer replaces the usual stack of transformer blocks with **one** block that defines a single scalar energy `E(g)` over the token states and then runs `T` steps of gradient descent on it. Attention and the Hopfield feed-forward are not two sequential sub-layers; they are two additive terms of that one energy. The forward pass *is* the optimization.

These two models exist to give the `EnergyTransformer` block (`layers/transformers/energy_transformer.py`) real consumers, and to demonstrate that a trunk pretrained by masked completion transfers into a classifier.

---

## Contents

1. [Architecture](#1-architecture)
2. [The data contract](#2-the-data-contract-read-this-before-writing-a-trainer)
3. [The 90/10 rule](#3-the-9010-rule)
4. [No custom `train_step`](#4-no-custom-train_step)
5. [Variants and measured cost](#5-variants-and-measured-cost)
6. [Hyperparameters](#6-hyperparameters-paper-table-4)
7. [Usage](#7-usage)
8. [Known limitations](#8-known-limitations)
9. [Tests](#9-tests)
10. [Citation](#10-citation)

---

## 1. Architecture

One shared trunk, two heads.

```
image (B, H, W, C)              input_mask (B, N) bool   [MIM only]
      |                                |
PatchEmbedding2D  ---------------------+
      |                                |
      v                                v
(B, N, D)  ----------------->  MaskTokenApply   (skipped when no mask is passed,
      |                                |         but ALWAYS created AND built)
      +--------------------------------+
                      |
              PositionalEmbedding (learned)
                      |
              EnergyTransformer  (ONE block, T=12 internal descent steps
                      |           on ONE scalar energy)
                (B, N, D) tokens
                /              \
    decoder_norm                head_norm
    decoder_proj                head_pool (mean over tokens)
        |                       head_dense
        v                           |
(B, N, P*P*C)                       v
   patch pixels             (B, num_classes) logits
```

| Class | Role |
|---|---|
| `EnergyTransformerBackbone` | patch-embed -> (optional learnable MASK token) -> learnable positional embedding -> ONE `EnergyTransformer` block unrolling `T=12` descent steps -> `(B, N, D)` |
| `EnergyTransformerMIM` | backbone -> `LayerNorm` -> **affine** `Dense(P*P*C)` -> `(B, N, P*P*C)` raw (normalized) patch pixels |
| `EnergyTransformerClassifier` | the SAME backbone -> `LayerNorm` -> mean-pool over tokens -> `Dense(num_classes)` **logits** |

The MIM decoder is a single affine projection on purpose: the reconstruction quality is meant to come from the energy descent in the trunk, not from a deep decoder.

### Why the two trunks are weight-identical

`MaskTokenApply` is created **and built** by every backbone, including the classifier's, which never calls it. That is the authoring guide's §9 "ALWAYS CREATE / CONDITIONALLY USE" rule, and it is what keeps the MIM trunk and the classifier trunk weight-identical so that `load_weights_from_checkpoint(..., skip_prefixes=("decoder_", "head_"))` transfers the trunk 1:1. Removing the "dead" mask token from the classifier would silently break the warm-start.

### Why mean-pool and not a CLS token

The classifier pools with a mean over tokens, not a CLS token.

A CLS token makes `N = 197` in the classifier versus `N = 196` in the MIM model. That changes the shape of the learnable positional-embedding table and **breaks the trunk transfer outright** — i.e. it destroys the exact capability the classifier exists to demonstrate. On top of that, the ET block has no CLS concept at all: nothing in `EnergyTransformer` / `EnergyAttention` / `HopfieldNetwork` special-cases a distinguished token, and `attn_self=False` (the paper's image default) masks the diagonal, so a CLS token could not even attend to itself. The paper uses a CLS token only in the *graph* variant.

Mean-pool costs zero parameters and transfers cleanly.

---

## 2. The data contract (read this before writing a trainer)

**This is the load-bearing part.** The masked-completion objective needs the occlusion mask to reach the **loss**, not just the model. It does so as a Keras `sample_weight`, supplied as the third element of each `tf.data` batch by `dl_techniques.datasets.vision.masked_patches`:

```python
((image, input_mask), target_patches, loss_weight)

image           (B, H, W, C)   float32   the UNMODIFIED image
input_mask      (B, N)         bool      True -> substitute the learnable MASK token
target_patches  (B, N, P)      float32   P = patch_size * patch_size * C
loss_weight     (B, N)         float32   1{i in S} * (N / n_loss)
```

with `sum_i loss_weight_i == N` per sample. Compile with a stock `loss="mse"`.

### Why the `N / n_loss` scale is exact

`keras.losses.mse` **reduces the last (patch-pixel) axis first**, leaving a `(B, N)` per-token loss. Keras' default `sum_over_batch_size` reduction then divides the weighted sum by `B * N` — **not** by `B * N * P`. Since the weights sum to `N` per sample and are zero off the loss set `S`:

```
sum_{b,i} w_i * l_{b,i} / (B * N)  ==  mean_b [ mean_{i in S} MSE(recon_i, target_i) ]
```

Verified at `N=196` against a numpy reference: delta `0.000e+00`. The dead-mask control (replace `loss_weight` with all-ones) changes the reported loss (1.012808 -> 1.083901), so the weights are demonstrably not being dropped, and `d(loss)/d(recon_i)` is **exactly 0.0** for every `i` outside `S`.

> **WARNING — do not swap in a loss that does not reduce the last axis.** The `N / n_loss` scale factor is derived from the fact that `mse` collapses the `P` axis *before* the reduction. A loss that leaves the `P` axis intact (or one with `reduction="sum"`, or a per-pixel weighting) changes the denominator and **silently rescales the loss**. Nothing errors; the curve still descends; the number just means something else. If you change the loss, re-derive the scale factor and re-run the numpy control.

---

## 3. The 90/10 rule

Two distinct sets are involved, and they are **not** the same set (paper §3):

* the **loss set** `S` — `n_loss = round(mask_ratio * N)` tokens drawn per sample. These are the tokens the reconstruction loss is computed on.
* the **input mask** — a random `n_input = round(mask_token_frac * n_loss)` subset of `S` (default `mask_token_frac = 0.9`). Only these tokens are actually occluded by the learnable MASK token in the model input.

The remaining ~10% of `S` **keep their true patch embedding but still count in the loss**. The paper reports that the Hopfield network only learns meaningful filters when un-occluded patches are present in the loss.

So `input_mask` is a **strict subset** of the loss set by construction (`input_mask ⊊ loss_set`), and the two masks are not interchangeable. A config where rounding collapses `n_input == n_loss` (which deletes the 10% signal) is **rejected at construction time**, not silently accepted.

At imagenette 224/16 (`N=196`, `mask_ratio=0.5`): `n_loss = 98`, `n_input = 88`, 10 un-occluded loss tokens.

---

## 4. No custom `train_step`

There is **no** `train_step`, `test_step` or `compute_loss` override anywhere in this model package, in the trainers, or in the dataset transform — and none may be added. The masking travels through `sample_weight`, which is Keras' sanctioned channel for "which elements count in the loss", so stock `compile` + `fit` does the whole job and every stock callback, metric and checkpoint works unmodified.

This is deliberate and it is **enforced by a test**: a grep for `def train_step|def test_step|def compute_loss` over the model package, the trainers and `masked_patches.py` must return **0 hits**.

---

## 5. Variants and measured cost

All variants share the paper's image defaults: `T=12` descent steps, `step_size (alpha) = 0.1`, `beta = None` (resolved to `1/sqrt(head_dim)`), `attn_self=False` (ET-Full), `hopfield_activation='relu'`. Note `head_dim` is fixed at 64 across scales — it is **not** `embed_dim // num_heads`, because ET attention has no value matrix and the head dimension is a free parameter.

| Variant | `embed_dim` | `num_heads` | `head_dim` | `hopfield_dim` | Params (224/16, N=196, MIM) | Peak GPU memory |
|---|---|---|---|---|---|---|
| `tiny` | 192 | 3 | 64 | 768 | 555,457 | 1167.8 MiB |
| `small` | 384 | 6 | 64 | 1536 | 1,552,513 | 2040.8 MiB |
| `base` | 768 | 12 | 64 | 3072 | 4,873,729 | 3998.9 MiB |

> **Execution mode matters — never quote a bare number.** The memory figures above were **measured** under **stock `fit` in graph mode**, batch size 32, `N=196` (224/16), on an **RTX 4070 (12 GB)**. All three variants fit with headroom (`base` uses ~1/3 of the card). An eager or `jit_compile` figure would differ; a `run_eagerly` figure is a debug number and must be labelled as such.

Backward memory is **linear in `T`** because the descent is unrolled. Raising `--num-steps` raises memory proportionally.

Reference throughput (same mode, `tiny`, batch 32, RTX 4070): 91 ms/step; input pipeline 1142 img/s vs training 352 img/s, so the run is GPU-bound, not I/O-bound, even with imagenette records on a spinning disk.

### `mixed_float16` works — and is SLOWER than `float32`. It buys memory, not speed.

Under a global `keras.mixed_precision.set_global_policy('mixed_float16')` the models now train correctly (this was **not** true before — see below), and the fp16 loss curve tracks the fp32 one to ~`1e-6`. But it is **~8 % slower**:

| Policy | ms/step |
|---|---|
| `float32` | **10.6** |
| `mixed_float16` | **11.5** |

*(Measured under `fit`'s default **graph + `jit_compile=True`** path — `tiny`, `N=196`, RTX 4070. Never quote either number without naming that mode.)*

The model is **latency-bound, not FLOP-bound**: `T=12` unrolled descent steps are a long serial chain of small ops, so the fp16 tensor cores have nothing to bite on. And the block itself now computes in `float32` under a mixed policy (below), so the bulk of the arithmetic never becomes fp16 anyway. Use `mixed_float16` if you need the **memory**; do not expect a speedup.

### D-010 — the ET block runs in `variable_dtype`, on purpose. Do not "optimize" the cast away.

`EnergyTransformerBackbone` builds its `EnergyTransformer` block with `dtype=self.dtype_policy.variable_dtype` (not `.dtype_policy`) and casts the tokens into and back out of it. Under `float32`/`float64` those casts are provable no-ops (`variable_dtype == compute_dtype`; the jitted graph of the cast contains no `Cast` op at all), so the fp32 path is bit-identical by construction. Under `mixed_float16` they force the block to compute in `float32`.

**Why**, and what NOT to do instead:

* `EnergyLayerNorm`'s backward pass forms `(var + eps)^(-3/2)`. In fp16 that intermediate **overflows 65504** whenever `eps < 65504^(-2/3) ≈ 6.1e-4`. At the default `eps = 1e-5` it is ~`3.2e7` → `inf`, and `0 * inf` → `NaN`. The occlusion mask is what supplies the near-constant (`var ≈ 0`) tokens that reach the cliff, and **XLA** (which `fit` enables by default) is what keeps the intermediate in fp16 — the same computation is finite eagerly and at `jit_compile=False`.
* The result was a **silent** dead trainer: every gradient non-finite → `LossScaleOptimizer` rejected 100 % of steps (scale collapsed `2^15` → `2.3e-41`) → **all 13 weights moved by exactly 0.0** over 150 steps, while the loss stayed finite, `TerminateOnNaN` never fired, and the energy trace still descended. Nothing errored. The model simply never learned.
* **Do NOT remove the cast** to "save a copy". That reinstates the overflow.
* **Do NOT raise `norm_epsilon` to `1e-3`** to make fp16 fast again. It *does* clear the overflow — and it silently trains a **different network**: the norm's Jacobian ceiling is `gamma / sqrt(eps)`, so `1e-5 → 1e-3` cuts it **10x**, while leaving you sitting 2x from a cliff you are now depending on. A fix that makes fp16 and fp32 disagree silently is worse than the bug.

A backward-pass fp16 guard (`test_model.py`, weights must MOVE + the loss scale must not collapse) locks this in. The pre-existing fp16 test was **forward-only**, which is exactly why every guard missed it.

---

## 6. Hyperparameters (paper Table 4)

The recipes' defaults (`pretrain` and `image_classification`; the two legacy trainers' too, before plan 0cf2bb0d deleted them) are the paper's image settings:

| Hyperparameter | Default |
|---|---|
| Optimizer | AdamW |
| Learning rate | `5e-4` |
| Weight decay | `0.05` (via `optimizer_builder` only — **never** also a `kernel_regularizer=L2`, that is double decay) |
| LR schedule | cosine decay |
| Warmup epochs | `2` |
| **Gradient clipping (global norm)** | **`1.0`** |
| Descent steps `T` | `12` |
| Step size `alpha` | `0.1` |
| Mask ratio | `0.5` |
| Mask-token fraction | `0.9` |

### Gradient clipping is load-bearing

The paper reports the model **fails to train at learning rates above `1e-4` without gradient clipping**. The reason is structural: the energy descent is unrolled `T=12` times, so the backward pass composes 12 Jacobians and the gradient norm spikes. Do **not** set `--gradient-clipping 0` "to simplify" and then raise the learning rate — that exact combination is the paper's documented failure mode.

---

## 7. Usage

### Model construction

```python
from dl_techniques.models.vision.energy_transformer import (
    create_energy_transformer_mim,
    create_energy_transformer_classifier,
)

mim = create_energy_transformer_mim('tiny', input_shape=(224, 224, 3), patch_size=16)
mim.compile(optimizer='adamw', loss='mse')   # the sample_weight does the masking

clf = create_energy_transformer_classifier(
    'tiny', input_shape=(224, 224, 3), patch_size=16, num_classes=10,
)
clf.compile(
    optimizer='adamw',
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),  # head emits LOGITS
    metrics=['accuracy'],
)
```

### 1. Masked-completion pretraining

```bash
MPLBACKEND=Agg .venv/bin/python -m train pretrain config=src/train/configs/pretrain/et_mim_imagenette.yaml
```

(The `python -m train.energy_transformer.train_masked_completion` script this section used to print was deleted by plan 0cf2bb0d; its flags are the keys of the `pretrain` task, tabled in `src/train/README.md`.) The run directory `out` holds `best_model.keras`, `training_log.csv` and `visualizations/energy_trace.csv`.

`energy_trace.csv` holds the per-epoch `(T+1)` energy trace, read **out of graph** by `EnergyTraceCallback` (a probe backbone rebuilt with `return_energy=True` and re-synced from the live weights every epoch). The energy is `float32` by design and must never reach a possibly-fp16 head — both model classes **raise** if handed a `return_energy=True` backbone.

### 2. Classification, warm-started from the pretrained trunk

```bash
MPLBACKEND=Agg .venv/bin/python -m train image_classification \
    config=src/train/configs/image_classification/energy_transformer_imagenette.yaml \
    init=<the out of the et_mim run above>
```

(The `python -m train.energy_transformer.train_classification` script this section used to print was deleted by plan 0cf2bb0d.) `init=` transfers the `et_backbone` trunk from the MIM checkpoint by name, skipping the MIM `decoder_*` head. The transfer is **asserted, not logged**:

* `et_backbone` must appear in `report.loaded` — a 0-layer transfer aborts the run rather than training from random init while the command line says "pretrained";
* a trunk shape mismatch (the two runs were built from different variant / image-size / patch-size / num-steps configs) is **fatal**, because `strict=False` would otherwise merely record it and leave the trunk at init.

The backbone config must match between the two runs, or the transfer is refused.

---

## 8. Known limitations

Read these before trusting a number from this package.

### 8.1 `--gpu` counts within `CUDA_VISIBLE_DEVICES`

The trainers (the two legacy Energy Transformer ones were deleted by plan 0cf2bb0d, so this is the rule of the retained trainers; `python -m train` takes `devices=`) call `setup_gpu(config.gpu)` (`src/train/common/gpu.py`) before anything lists a
device, so `--gpu N` takes effect. When `CUDA_VISIBLE_DEVICES` is exported, `N` indexes into that
list: `CUDA_VISIBLE_DEVICES=1 ... --gpu 0` runs on physical GPU 1, and `--gpu 1` there raises
`ValueError`. When the variable is unset, `N` names a physical GPU. Without `--gpu` the environment
is left alone. Exporting the variable alone remains the simplest way to pick a GPU:

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m train pretrain config=src/train/configs/pretrain/et_mim_imagenette.yaml ...
```

An earlier version of this section said the flag did nothing, because the variable was written
after TensorFlow was imported; that was refuted (plan-2026-10-14T062616-81938e81 D-110, guard
`tests/test_train/test_common_setup_gpu_respects_visible_devices.py`).

### 8.2 The warm-start is wired and bit-exact, but its BENEFIT is unproven

The transfer itself is proven: the classifier's trunk weights come out **bit-exact** equal to the MIM checkpoint's (max |Δ| = 0.0), the head is untouched, and all four failure paths raise.

Whether the pretraining **helps** is **not established**. One measured pair, 1 epoch of MIM pretraining on imagenette, `tiny`:

| Run | val_accuracy |
|---|---|
| warm (`--pretrained-encoder` of the deleted trainer; `init=` now) | 0.28202 |
| cold (random init) | 0.26101 |

A +2.1 point delta that is **not evidence**: one seed, negligible pretraining (a single epoch on 9,469 images), the whole run sits inside the LR warmup, and the *cold* run's training loss was marginally lower. **Do not read this as validation of the pretraining objective.** A real answer needs a proper pretraining budget and multiple seeds.

### 8.3 A 1-epoch run never leaves LR warmup

`warmup_epochs` defaults to `2`. A 1-epoch run therefore trains entirely inside the warmup ramp and never reaches the nominal learning rate. That is fine for a smoke test and **wrong for judging quality**. Any quality claim needs a run long enough to clear warmup.

### 8.4 `EnergyLayerNorm` is not fp16-safe under XLA — a LATENT, REPO-WIDE bug

The fix described in §5 is **consumer-side**: these two models step around the defect by running the block in `float32` under a mixed policy. The defect itself is still there, in `layers/norms/energy_layer_norm.py`, untouched (this work is under a zero-`layers/`-modification budget).

**So: any OTHER consumer of `EnergyLayerNorm` / `EnergyTransformer` that runs `mixed_float16` + XLA and feeds it near-constant tokens has this bug today.** Near-constant means `var ≈ 0` on a row: PAD rows, all-zero cells, an occluded/masked token, a collapsed early activation. The symptom is not a crash — it is a model that trains to nothing while the loss curve looks plausible.

Worse, the layer's docstring currently tells the next reader **not to look**: it states "It is *not* an fp16 flush-to-zero bug ... do not 'fix' either". That claim was verified **eagerly** and does not survive XLA.

**Follow-up owed (out of scope here):** fix it at the source — compute the norm's backward in `float32`, or floor `epsilon` to `6.1e-4` under an fp16 policy — and correct that docstring to name the `(var + eps)^(-3/2)` overflow.

### 8.5 Graph variants — binary-adjacency B + C-lite, plus opt-in eq.-25 weighted adjacency

The paper's graph models now have a home: **`models/graph/graph_energy_transformer/`** ships variant B (node anomaly detection, `GraphAnomalyDetector`) and a variant C-lite (graph classification, `GraphClassifier`), both riding the existing **binary 0/1 keep-mask** as a rank-3 `(B, N, N)` `attention_mask` by default — that default path adds **no new hand-derived gradient**. They reuse this package's consumer-side fp16/XLA fix (the block runs in `variable_dtype`) verbatim.

The paper's **eq.-25 WEIGHTED learned adjacency** (`Ŵ = Conv2D(X ⊗ X) ⊙ A′`) is now **implemented, opt-in** via `use_weighted_adjacency=True` (**Branch A**). Because the paper computes `Ŵ` **once per block** (eq.-27 iterates tokens, never re-derives `Ŵ`), it is a per-call constant hoisted out of the descent loop like the keep-mask, entering the energy multiplicatively (`logit = β·A·Ŵ + M`). This required a real edit to `EnergyAttention`'s closed-form gradient (`omega_eff = softmax·keep·Ŵ` in `term_q`/`term_k`), oracle-verified at N=64/1024 and proven RED. It is a faithful interpretation of eq.-25's multiplicative form; end-to-end accuracy vs the paper's variant-C baselines is a separate, un-run campaign. Default-off keeps every existing consumer byte-identical. See `models/graph/graph_energy_transformer/README.md` §3.2.

---

## 9. Tests

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m pytest \
    tests/test_datasets/test_masked_patches.py \
    tests/test_models/test_energy_transformer/ \
    tests/test_train/test_common_energy_trace_header.py -q
```

Covers: the 90/10 rule and `sum w == N`; **patch-order agreement** (an identity-kernel `PatchEmbedding2D` reproduces `patchify_targets` **bit-exactly** — a scrambled patch order would still descend, so this is proven, not assumed); the `.keras` round-trip (deterministic output **and** equal weight count — an output-only compare can miss a dropped weight on a dead path); the energy trace is `float32`, finite and non-increasing at `N=196` even under `mixed_float16`; the masked loss through stock `fit`; and every CLI flag of both trainers reaching `TrainingConfig` (fail-closed — a flag added later is RED by default).

Also covered (until plan 0cf2bb0d deleted the legacy trainer and its `test_warm_start.py`; the api's `init=` is covered by `tests/test_train/test_api/test_init_from_runs.py`): the **warm-start** — the trunk transfers **bit-exactly** from the MIM checkpoint (`assert_array_equal`, max |Δ| = 0.0, from a pre-transfer distance of 7.9e-2), the head is untouched, and the three ways the transfer can silently do nothing (skip-everything, a garbage checkpoint, a config-mismatched checkpoint) all raise; and the **backward-pass fp16 guard** (weights must actually MOVE under `mixed_float16` + XLA, and the loss scale must not collapse) — the guard whose absence let §5's dead trainer ship.

Every guard in that suite was **proven RED** under an injected defect before being accepted, including a dead-component injection: bypassing the ET block makes the overfit loss 7.0x worse, so the block is demonstrably load-bearing.

One test is a `strict` xfail: "a trainable ET block overfits at least 2x faster than a frozen one" is **false** — a frozen block overfits ~2x *faster*, because a random-init ET block is already a strong token mixer and training it concurrently makes the trunk non-stationary under the decoder. That criterion measured memorization speed, not gradient usefulness; the dead-component control is the test that actually answers the question. The xfail is kept rather than deleted so the falsification stays visible.

---

## 10. Citation

```bibtex
@inproceedings{hoover2023energy,
  title     = {Energy Transformer},
  author    = {Hoover, Benjamin and Liang, Yuchen and Pham, Bao and
               Panda, Rameswar and Strobelt, Hendrik and Chau, Duen Horng and
               Zaki, Mohammed J. and Krotov, Dmitry},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023},
  eprint    = {2302.07253}
}
```
