# Metrics Package

Path: `src/dl_techniques/metrics`
Purpose: Streaming Keras metrics and pool-level NumPy evaluation functions for specialized deep learning tasks.

## Scope

This package contains 20 metric implementation files plus `__init__.py`. It covers:
- **Streaming Keras metrics** (subclasses of `keras.metrics.Metric`): perplexity, bits-per-token, CLIP accuracy/recall, Brier scores, depth metrics, keypoint matching, PSNR, SSIM, void-aware accuracy, half-precision top-k, capsule accuracy, sequence accuracy, primary output routing, probabilistic forecast metrics, multi-label metrics.
- **Pool-level NumPy functions**: text generation (BLEU, ROUGE, chrF, METEOR, CIDEr), embedding quality (ranking + geometry), pass@k coverage, spatial autocorrelation (Moran's I), topographic equivariance/selectivity, time-series forecasting metrics.

What is NOT here: standard Keras metrics (accuracy, AUC, etc.), loss functions (see `losses/`), model architectures (see `models/`), or training callbacks (see `callbacks/`).

## Architecture

Two paradigms with a strict boundary:

```mermaid
flowchart TD
    subgraph Streaming[Streaming Keras Metrics]
        direction TB
        SM1[keras.metrics.Metric subclass]
        SM2[update_state / result / reset_state / get_config]
        SM3[keras.ops for backend-agnostic ops]
        SM4[@register_dl_technique decorator]
        SM1 --> SM2 --> SM3 --> SM4
    end

    subgraph Pool[Pool-Level Functions]
        direction TB
        PL1[Plain Python / NumPy functions]
        PL2[Require full dataset / candidate pool]
        PL3[SVD, ranking, corpus stats, permutation tests]
        PL4[Called explicitly, not in model.compile]
        PL1 --> PL2 --> PL3 --> PL4
    end

    Model[Model.predict / model.compile] --> Streaming
    Model --> Pool
```

**Serialization**: All streaming metrics use `@register_dl_technique("dl_techniques.metrics.<module_name>")` from `dl_techniques.utils.keras_registration`. Constructor args saved as attributes before `super().__init__()` and exposed in `get_config()`.

**Backend compliance**: Streaming metrics use `keras.ops` (never raw `tf.*`). Shape checks use static `.shape` (not `ops.shape`) to avoid graph-mode `OperatorNotAllowedInGraphError` on unknown dims. Denominators use `keras.config.epsilon()` or `ops.maximum` clipping; `ops.divide_no_nan` where appropriate.

**Pool-level constraints**: No unbounded state accumulation in Keras metrics. If a metric needs SVD (embedding geometry), corpus-level IDF (CIDEr), ranking against full pool (MRR/nDCG), or cross-sequence correlation (topographic), it is a plain function.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public API re-exports | All 80+ symbols listed in `__all__` |
| `brier_score.py` | BrierScore, CategoricalBrierScore | Sparse fast path: `||p||^2 - 2p_c + 1` |
| `clip_accuracy.py` | CLIPAccuracy, CLIPRecallAtK | Expects dict with `logits_per_image`, `logits_per_text` |
| `depth_metrics.py` | 5 depth metrics + `align_scale_and_shift` | `y_true` = concat `[depth, mask]` |
| `embedding_quality.py` | Ranking + geometry diagnostics | `rank_of_ground_truth` uses pessimistic tie-breaking |
| `generation_metrics.py` | Corpus BLEU/ROUGE/chrF/METEOR/CIDEr | No NLTK/SacreBLEU deps; ROUGE-Lsum global hit budget |
| `half_precision_top_k.py` | HalfPrecisionTopKAccuracy | Casts to float32 before top-k (Keras InTopKV2 bug) |
| `hrm_metrics.py` | HRMMetrics aggregator | Not a Keras metric; for custom train_step |
| `keypoint_matching.py` | KeypointMatchMetric | Excludes label `-2` (ignored/padded keypoints) |
| `llm_metrics.py` | BitsPerToken, BitsPerCharacter | Float32 accumulators for AMP safety |
| `multi_label_metrics.py` | MultiLabelMetrics | Background exclusion support |
| `pass_at_k.py` | pass_at_k, pass_at_k_curve | Unbiased estimator via `scipy.special.gammaln` |
| `perplexity_metric.py` | Perplexity, perplexity() | `ignore_class` for padding; functional + streaming |
| `primary_output_metrics.py` | PrimaryOutputAccuracy, PrimaryOutputTopKAccuracy | Routes only index-0 output |
| `probabilistic_forecast_metrics.py` | CoverageMetric, SharpnessMetric | `low_index`/`high_index` slices on last axis |
| `psnr_metric.py` | PsnrMetric | Auto-slices `y_pred[0]` for deep supervision |
| `sequence_metrics.py` | SequenceAccuracy, BitErrorRate | All-or-nothing sequence; bit error rate |
| `spatial_autocorrelation.py` | Moran's I functions | Queen contiguity; 2-D/3-D; no dense N×N matrices |
| `ssim_metric.py` | SsimMetric | `tf.image.ssim` wrapper; TF backend only |
| `time_series_metrics.py` | SMAPE, PerHorizonError | Per-horizon tracking |
| `topographic.py` | equivariance_error, capcorr_correlation | Periodic cross-correlation |
| `topographic_selectivity.py` | t-maps, FDR correction | Benjamini-Hochberg across all layers jointly |
| `void_aware_accuracy.py` | VoidAwareAccuracy | Excludes `ignore_index` from denominator |

## Public interface

**Streaming metrics (classes)** - all importable from `dl_techniques.metrics`:
- `Perplexity(from_logits=True, ignore_class=-100, name='perplexity')` → `result()` scalar
- `BitsPerToken(from_logits=True, ignore_class=-100, name='bpt')` → `result()` scalar
- `BitsPerCharacter(from_logits=True, ignore_class=-100, name='bpc')` → `result()` scalar
- `CLIPAccuracy(direction='i2t'|'t2i', name)` → `result()` scalar
- `CLIPRecallAtK(k, direction='i2t'|'t2i', name)` → `result()` scalar
- `BrierScore(from_logits=True, name)` → `result()` scalar
- `CategoricalBrierScore(from_logits=True, sparse_labels=False, name)` → `result()` scalar
- `AbsRelMetric(name)`, `DeltaThresholdMetric(threshold=1.25, name)`, `SqRelMetric(name)`, `RMSEMetric(name)`, `RMSELogMetric(name)` → `result()` scalar
- `KeypointMatchMetric(name)` → `result()` dict with `precision`, `recall`, `f1`
- `PsnrMetric(max_val=1.0, name)` → `result()` scalar
- `SsimMetric(max_val=1.0, filter_size=11, filter_sigma=1.5, k1=0.01, k2=0.03, name)` → `result()` scalar (TF only)
- `VoidAwareAccuracy(ignore_index=255, name)` → `result()` scalar
- `HalfPrecisionTopKAccuracy(k=5, name)` → `result()` scalar
- `CapsuleAccuracy(name)` → `result()` scalar
- `SequenceAccuracy(threshold=0.5, name)` → `result()` scalar
- `BitErrorRate(threshold=0.5, name)` → `result()` scalar
- `PrimaryOutputAccuracy(name)`, `PrimaryOutputTopKAccuracy(k=5, name)` → `result()` scalar
- `CoverageMetric(low_index, high_index, name)` → `result()` scalar
- `SharpnessMetric(low_index, high_index, name)` → `result()` scalar
- `MultiLabelMetrics(num_classes, threshold=0.5, exclude_background=False, name)` → `result()` dict
- `HRMMetrics(ignore_index=-100)` → `update_state(y_true, y_pred)`, `result()` dict, `reset_state()`

**Pool-level functions** - all importable from `dl_techniques.metrics`:
- `generation_report(candidates, references, max_order=4, cider_variant='d')` → dict with `scaled` and `unscaled` metrics
- `ranking_metrics(embeddings, ground_truth_indices, k=10)` → dict with `mrr_at_k`, `ndcg_at_k`, `recall_at_k`
- `ndcg_at_k(embeddings, gt_indices, k)`, `mrr_at_k(...)`, `recall_at_k(...)`, `recall_at_ks(...)`
- `anisotropy(embeddings)`, `uniformity(embeddings)`, `effective_rank(embeddings)`, `alignment(embeddings, labels)`
- `pass_at_k(outcomes, k, estimator='unbiased')` → float; `pass_at_k_curve(outcomes)` → dict
- `morans_i_grid(maps)`, `morans_i(weights, values)`, `morans_i_permutation_test(...)`, `morans_i_summary(...)`
- `equivariance_error(maps, shifts)`, `capcorr_correlation(maps, shifts)`, `capcorr_per_capsule(...)`, `observed_roll(...)`
- `contrast_tmap(activations, labels)`, `grow_clusters(tmap, threshold)`, `cluster_response(...)`, `fdr_bh(pvals)`, `fdr_across_layers(pval_lists)`, `profile_consistency(...)`
- `SMAPE(y_true, y_pred)`, `PerHorizonError(y_true, y_pred)`, `calculate_comprehensive_metrics(...)`, `horizon_profile(...)`, `per_horizon_metrics(...)`

## Data shapes

| Metric | y_true | y_pred | Notes |
| --- | --- | --- | --- |
| CLIP metrics | unused (diagonal is GT) | dict: `logits_per_image` (B,B), `logits_per_text` (B,B) | |
| Depth metrics | (B, H, W, 2) = [depth, mask] | (B, H, W, 1) or (B, H, W) | mask=1 valid |
| KeypointMatchMetric | (B, N, 3) [x,y,log_assignment] | (B, M, 3) [x,y,log_assignment] | label -2 ignored |
| VoidAwareAccuracy | (B, H, W) or (B, H, W, 1) int | (B, H, W, C) logits/probs | ignore_index excluded |
| CategoricalBrierScore sparse | (B, H, W) int | (B, H, W, C) logits | sparse_labels=True |
| Perplexity / BitsPerToken | (B, T) int | (B, T, V) logits | ignore_class masks padding |
| Probabilistic forecast | (B, H) or (B, H, 1) | (B, 2*Q) or (B, Q, 2) | low_index/high_index select quantiles |
| SequenceAccuracy | (B, T) int | (B, T) or (B, T, V) | binarized at threshold |
| Spatial autocorrelation | (H, W) or (D, H, W) float | - | unthresholded maps |
| Topographic equivariance | (B, C, H, W) | - | periodic cross-corr on shifts |

## Invariants and constraints

1. **Streaming vs pool boundary is hard**. Never convert a pool-level function to a Keras metric by accumulating unbounded state (e.g., collecting all embeddings in `update_state`). The memory grows without bound and breaks distributed training.

2. **Serialization contract**: Every streaming metric must have `@register_dl_technique("dl_techniques.metrics.<module>")`, save all `__init__` args as attributes before `super().__init__()`, and implement `get_config()` returning those args.

3. **Graph-mode shape safety**: In `update_state`, branch on `tensor.shape` (static tuple) not `ops.shape(tensor)` (runtime). Unknown dims (`None`) cannot be used as Python booleans. See `primary_output_metrics._true_class_indices` for the pattern.

4. **Numerical stability**: All denominators use `keras.config.epsilon()` or `ops.maximum(denom, eps)`. Use `ops.divide_no_nan(num, denom)` where appropriate.

5. **Pool-level tie-breaking**: `embedding_quality.rank_of_ground_truth` uses pessimistic tie-breaking (worst rank among ties) to penalize collapsed encoders. Do not change to optimistic or random.

6. **pass@k estimator**: The unbiased estimator uses `scipy.special.gammaln`. Never replace with `math.comb` or `scipy.special.comb` - overflows float64 for standard budgets (n=100+).

7. **ROUGE-Lsum hit budget**: `generation_metrics` uses a global per-token hit budget to prevent F1 > 1.0. Do not remove.

8. **Spatial autocorrelation contiguity**: Queen contiguity (l-infinity, 8-neighbour in 2D, 26-neighbour in 3D) is mandatory to match spatial loss objectives. Do not switch to Rook (4-neighbour).

9. **FDR correction scope**: `topographic_selectivity.fdr_across_layers` pools p-values across ALL layers before Benjamini-Hochberg. Per-layer correction inflates false positives.

10. **SSIM backend**: `SsimMetric` wraps `tf.image.ssim` and only works with TensorFlow backend. No JAX/PyTorch fallback.

## Dependencies

**Internal**:
- `dl_techniques.utils.keras_registration.register_dl_technique` - serialization registry
- `dl_techniques.utils.logger` - centralized logging (no print statements)

**External (runtime)**:
- `tensorflow` >= 2.18, `keras` >= 3.8 - base framework
- `numpy`, `scipy` (for `gammaln`, `special` functions) - pool-level math
- `scikit-learn` - only in `topographic_selectivity` for t-test utilities
- `pandas` - not directly used in metrics but in test fixtures

**External (test only)**:
- `pytest`, `pytest-cov` - test runner

## Failure modes

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `OperatorNotAllowedInGraphError` in `update_state` | Used `ops.shape(tensor)[-1] > 1` on unknown dim | Branch on `tensor.shape[-1]` static value; handle `None` explicitly |
| `NaN` in metric result | Division by zero without epsilon clipping | Add `keras.config.epsilon()` or `ops.maximum(denom, eps)` |
| `ValueError: cannot reshape` in `CategoricalBrierScore` | `sparse_labels=True` but labels not integer class indices | Ensure labels are int32/int64 class indices, not one-hot |
| `AttributeError: 'list' object has no attribute 'shape'` in `PsnrMetric` | Model returns list of outputs (deep supervision) | Metric auto-slices `y_pred[0]`; ensure list[0] is primary output |
| `RuntimeError: TF backend required` for `SsimMetric` | Running on JAX/PyTorch backend | Switch to TF backend or use alternative metric |
| `OverflowError` in `pass_at_k` | Replaced `gammaln` with `math.comb` | Revert to `scipy.special.gammaln` unbiased estimator |
| `F1 > 1.0` in ROUGE-Lsum | Removed global hit budget | Restore global per-token hit budget logic |
| Memory OOM in training | Accumulating full embeddings in streaming metric | Move to pool-level function; call after `model.predict` |

## Working here

**Adding a new streaming metric**:
1. Create file in `metrics/` (e.g., `my_metric.py`)
2. Subclass `keras.metrics.Metric`, implement `update_state`, `result`, `reset_state`, `get_config`
3. Use `keras.ops` for all tensor ops; branch on static `.shape`
4. Decorate with `@register_dl_technique("dl_techniques.metrics.my_metric")`
5. Save all `__init__` args as attributes before `super().__init__()`
6. Export from `__init__.py` (add to imports and `__all__`)
7. Add tests in `tests/test_metrics/test_my_metric.py`

**Adding a new pool-level function**:
1. Create file in `metrics/` (e.g., `my_pool_metric.py`)
2. Write pure Python/NumPy function(s) - no Keras metric subclass
3. Handle edge cases: empty inputs, all-zero, collapsed vectors → return NaN/0 explicitly
4. Export from `__init__.py`
5. Add tests in `tests/test_metrics/test_my_pool_metric.py` with deterministic edge cases

**Modifying existing metrics**:
- Run scoped tests: `pytest tests/test_metrics/test_<name>.py -vvv`
- For pool-level changes, verify edge cases: all-zero matrices, fully collapsed vectors, NaN/Inf outputs
- For streaming changes, verify serialization round-trip: `model.save()`, `keras.models.load_model()`
- Check graph-mode: test under `@tf.function(autograph=False)` or Keras 3 equivalent

**Commands**:
```bash
# Run metrics tests only
pytest tests/test_metrics/ -vvv

# Single file
pytest tests/test_metrics/test_brier_score.py -vvv

# Check serialization registry for collisions
pytest tests/test_serialization_registry.py -vvv
```

**Style**: Match existing docstring style in each file (mixed Google/Sphinx in this package). Do not convert wholesale. New files: follow `perplexity_metric.py` (Sphinx/reST) for streaming metrics; follow `embedding_quality.py` (Google) for pool-level functions.