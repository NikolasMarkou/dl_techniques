# Metrics Module

The `dl_techniques.metrics` module provides specialized evaluation metrics for deep learning models. It contains both streaming Keras metrics (for batch-by-batch accumulation during training) and pool-level NumPy functions (for whole-dataset evaluation).

## What it is for

Standard Keras metrics cover basic classification and regression. This module adds metrics for specialized tasks: language model perplexity and bits-per-token, contrastive vision-language alignment (CLIP), probabilistic calibration (Brier scores), depth estimation, keypoint matching, text generation quality (BLEU, ROUGE, CIDEr), embedding space diagnostics, spatial autocorrelation, and coverage estimation for verifier-scored sampling. It solves the problem of evaluating architectures where the metric cannot be computed incrementally or requires domain-specific logic.

## How it works

The module splits into two paradigms:

**Streaming Keras Metrics** - Subclasses of `keras.metrics.Metric` that implement `update_state`, `result`, `reset_state`, and `get_config`. They use `keras.ops` for backend-agnostic tensor operations and are decorated with `@register_dl_technique` for serialization. These plug directly into `model.compile(metrics=[...])`.

**Pool-Level Functions** - Pure Python/NumPy functions for metrics that require the entire dataset: corpus-level n-gram statistics (CIDEr, corpus-BLEU), embedding geometry (SVD for anisotropy/uniformity), ranking against a candidate pool (MRR, nDCG), permutation tests for spatial autocorrelation, and unbiased coverage estimators (pass@k). These are called explicitly after collecting predictions.

```text
         Training / Evaluation
                    │
                    ▼
    ┌─────────────────────────────────┐
    │ Model produces predictions      │
    └─────────────────────────────────┘
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
┌───────────────┐       ┌─────────────────┐
│ Streaming     │       │ Pool-Level      │
│ Keras Metric  │       │ NumPy Function  │
│ update_state  │       │ called on full  │
│ result()      │       │ prediction set  │
└───────────────┘       └─────────────────┘
        │                       │
        ▼                       ▼
   Logged per batch        Single scalar /
                           dict of results
```

## Files

- `brier_score.py` - `BrierScore` (binary/multi-label) and `CategoricalBrierScore` (multi-class) with sparse fast path for segmentation.
- `capsule_accuracy.py` - `CapsuleAccuracy` based on capsule vector L2 lengths.
- `clip_accuracy.py` - `CLIPAccuracy` and `CLIPRecallAtK` for contrastive vision-language models; expect dict output with `logits_per_image` and `logits_per_text`.
- `depth_metrics.py` - Monocular depth metrics (`AbsRelMetric`, `DeltaThresholdMetric`, `SqRelMetric`, `RMSEMetric`, `RMSELogMetric`); expect concatenated `[depth, mask]` ground truth.
- `embedding_quality.py` - Pool-level ranking (`ndcg_at_k`, `mrr_at_k`, `recall_at_k`) and geometry diagnostics (`anisotropy`, `uniformity`, `effective_rank`).
- `generation_metrics.py` - Corpus-level text metrics: `bleu`, `rouge`, `chrf`, `meteor`, `cider`, and unified `generation_report`. No external NLTK/SacreBLEU dependencies.
- `half_precision_top_k.py` - `HalfPrecisionTopKAccuracy` casting logits to float32 before top-k to avoid Keras `InTopKV2` crash on float16/bfloat16.
- `hrm_metrics.py` - `HRMMetrics` aggregator for Hierarchical Reasoning Models; not a Keras metric, used in custom `train_step`.
- `keypoint_matching.py` - `KeypointMatchMetric` for LightGlue-style matchers; computes precision/recall/F1 from log assignments, excludes label `-2`.
- `llm_metrics.py` - `BitsPerToken`, `BitsPerCharacter` (float32 accumulators for AMP safety); probe helpers `self_bleu`, `distinct_n`.
- `multi_label_metrics.py` - `MultiLabelMetrics` for precision/recall/F1 across independent binary classes with background exclusion.
- `pass_at_k.py` - Unbiased `pass_at_k` and `pass_at_k_curve` using `scipy.special.gammaln`; avoids float64 overflow from binomial coefficients.
- `perplexity_metric.py` - `Perplexity` (exp of cross-entropy) streaming metric and functional `perplexity`; supports `ignore_class` for padding.
- `primary_output_metrics.py` - `PrimaryOutputAccuracy`, `PrimaryOutputTopKAccuracy` routing only index-0 output of multi-output models.
- `probabilistic_forecast_metrics.py` - `CoverageMetric`, `SharpnessMetric` for quantile forecasts via `low_index`/`high_index` slices.
- `psnr_metric.py` - `PsnrMetric` for deep supervision; auto-slices `y_pred[0]` if model returns a list.
- `sequence_metrics.py` - `SequenceAccuracy` (all-or-nothing per sequence) and `BitErrorRate` (fraction of wrong bits).
- `spatial_autocorrelation.py` - Moran's I (`morans_i_grid`, `morans_i`, permutation test) for 2-D/3-D maps; Queen contiguity, no dense matrices.
- `ssim_metric.py` - `SsimMetric` wrapping `tf.image.ssim`; TensorFlow backend only.
- `time_series_metrics.py` - `SMAPE`, `PerHorizonError`, and helpers for per-horizon forecasting evaluation.
- `topographic.py` - Equivariance metrics for Topographic-VAEs: `equivariance_error`, `capcorr_correlation` via periodic cross-correlation.
- `topographic_selectivity.py` - Post-hoc measurement chain: `contrast_tmap`, `grow_clusters`, `fdr_across_layers` (Benjamini-Hochberg across all layers jointly).
- `void_aware_accuracy.py` - `VoidAwareAccuracy` excluding `ignore_index` from denominator; fixes `SparseCategoricalAccuracy` scoring void as incorrect.

## How to use it

Streaming metrics in `model.compile`:

```python
import keras
from dl_techniques.metrics import (
    Perplexity, BitsPerToken, CLIPAccuracy, CLIPRecallAtK,
    CategoricalBrierScore, VoidAwareAccuracy, PsnrMetric
)

# Language modeling
model.compile(
    optimizer='adamw',
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[
        Perplexity(from_logits=True, ignore_class=-100, name='ppl'),
        BitsPerToken(from_logits=True, ignore_class=-100, name='bpt'),
    ]
)

# Contrastive vision-language
metrics = [
    CLIPAccuracy(direction='i2t', name='i2t_acc'),
    CLIPAccuracy(direction='t2i', name='t2i_acc'),
    CLIPRecallAtK(k=5, direction='i2t', name='i2t_r5'),
]
clip_model.compile(optimizer='adamw', loss=CLIPContrastiveLoss(), metrics=metrics)

# Segmentation with void class
seg_model.compile(
    optimizer='adamw',
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[VoidAwareAccuracy(ignore_index=255, name='acc_no_void')]
)
```

Pool-level evaluation after collecting predictions:

```python
import numpy as np
from dl_techniques.metrics import (
    generation_report, ranking_metrics, pass_at_k,
    morans_i_grid, anisotropy, uniformity
)

# Text generation
report = generation_report(candidates, references, max_order=4, cider_variant='d')
print(report['scaled']['bleu'], report['scaled']['cider'], report['scaled']['rougeLsum'])

# Embedding quality
embeds = np.load('embeddings.npy')  # (N, D)
ranks = ranking_metrics(embeds, ground_truth_indices, k=10)
print(ranks['mrr_at_k'], ranks['ndcg_at_k'])

# Coverage (pass@k)
outcomes = np.array([[1, 0, 1], [0, 0, 0]], dtype=float)  # (problems, samples)
print(pass_at_k(outcomes, k=2))  # unbiased estimator

# Spatial autocorrelation
maps = np.random.randn(10, 32, 32)  # (samples, H, W)
mi = morans_i_grid(maps)  # returns per-sample Moran's I
```

## Things to know

- All streaming metrics use `keras.ops` for backend portability (TF, JAX, PyTorch). `SsimMetric` is the exception and requires TensorFlow backend.
- Constructor arguments must be saved as instance attributes before `super().__init__()` and exposed in `get_config()` for serialization.
- Pool-level functions are not Keras metrics and cannot be used in `model.compile`. Call them explicitly on full prediction arrays.
- `pass_at_k` uses `scipy.special.gammaln` for the unbiased estimator; do not replace with `math.comb` (overflows float64).
- `generation_metrics` has no NLTK or SacreBLEU dependencies; ROUGE-Lsum uses a global per-token hit budget to prevent F1 > 1.0.
- `CategoricalBrierScore` has a sparse algebraic fast path (`sparse_labels=True`) for segmentation to avoid OOM from one-hot expansion.
- `spatial_autocorrelation` uses Queen contiguity (l-infinity neighbourhood) exclusively and takes unthresholded maps only.
- `topographic_selectivity` applies Benjamini-Hochberg FDR correction jointly across all layers, never per-layer.
- Tests live in `tests/test_metrics/`. When modifying pool-level metrics, test edge cases: all-zero matrices, fully collapsed vectors, NaN/Inf outputs.