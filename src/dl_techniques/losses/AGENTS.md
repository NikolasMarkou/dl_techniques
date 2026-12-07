# Losses Package

Path: `src/dl_techniques/losses`
Purpose: Serializable Keras 3 loss objects plus plain-function helpers for specialized deep learning tasks.

## Scope

This package contains 57 implementation files plus `__init__.py` and `_per_sample.py`. It covers 15+ domains:
- **Regression/forecasting**: Huber, MASE, SMAPE, MQLoss, QuantileLoss, MultistepLoss
- **Metric-as-loss (AnyLoss)**: 15 differentiable metrics (F1, FBeta, MCC, IoU, Dice, Tversky, etc.)
- **Calibration**: BrierScoreLoss, SpiegelhalterZLoss, CombinedCalibrationLoss (binary only)
- **Confidence regularizers**: ConfidencePenaltyLoss, DecoupledInformationLoss, FocalUncertaintyLoss
- **Self-supervised/contrastive**: DINOLoss, iBOTPatchLoss, KoLeoLoss, CLIPContrastiveLoss, SigLIPContrastiveLoss, SymmetricInfoNCELoss, FeatureAlignmentLoss
- **Generative**: WassersteinLoss, DDPMHybridLoss, FlowMatchingVelocityLoss, TopographicVAELoss
- **Segmentation**: SegmentationWrapperLoss, sparse-target (SparseDiceLoss), multi-label (PerChannelBinaryLoss), SAM family (SAMMaskLoss, SAM2GatedMaskLoss, Sam3DetectionLoss)
- **Detection**: YOLOv12MultiTaskLoss, CliffordDetectionLoss
- **Tracking**: SiamFCLogisticLoss, DaSiamRPNClsLoss, DaSiamRPNRegLoss, MambaLCTBoxLoss
- **Keypoints**: SuperPointDetectorLoss, SuperPointDescriptorLoss, LightGlueLoss
- **Depth/3D**: AffineInvariantLoss, ChamferLoss, OmniPointCombinedLoss + ray/distance/scale losses
- **Image restoration**: CharbonnierLoss, FrequencyLoss, EdgeLoss, VGGLoss, EnhanceLoss, DarkIRCompositeLoss, LPIPSLoss
- **Language modeling**: MaskedCausalLMLoss, PrefixMaskedCausalLMLoss, FocalCausalLMLoss, HarmonicCausalLMLoss, HRMLoss, NanoVLMLoss, StableMaxCrossEntropy
- **Clustering/metric learning**: ClusteringLoss, MeanShiftInstanceLoss, SoftmarginTripletLoss, magnet_loss_fn
- **Tabular/utilization**: TabMLoss, MANNUtilizationLoss, GNNUtilizationLoss
- **Module-only**: jacobian_symmetry, thera_jacobian_tv, segmentation_metrics backends, SAM 2/3 internals

What is NOT here: standard Keras losses (MSE, CE, etc.), metrics (see `metrics/`), model architectures (see `models/`).

## Architecture

```mermaid
flowchart TD
    subgraph Loss[Keras Loss Subclass]
        direction TB
        L1[keras.losses.Loss]
        L2[call(y_true, y_pred) -> (batch,)]
        L3[get_config() -> dict]
        L4[@register_dl_technique]
        L1 --> L2 --> L3 --> L4
    end

    subgraph Packing[Packed Tensor Contract]
        direction TB
        P1[One loss object sees one tensor]
        P2[Multiple inputs packed into y_true or y_pred]
        P3[Pack/unpack helpers in same module]
        P1 --> P2 --> P3
    end

    subgraph State[State on Loss]
        direction TB
        S1[Variables NOT checkpointed]
        S2[Variables NOT trained by fit]
        S3[State updates on validation]
        S4[Schedulable scalars = keras.Variable]
        S1 --> S2 --> S3 --> S4
    end

    Model[Model] --> Loss
    Loss --> Packing
    Loss --> State
```

**Serialization**: All `Loss` subclasses use `@register_dl_technique("dl_techniques.losses.<module>")` from `dl_techniques.utils.keras_registration`. Constructor args saved before `super().__init__()` and exposed in `get_config()`. Round-trip: `cls.from_config(loss.get_config())` must work.

**Backend compliance**: Use `keras.ops` (never raw `tf.*`) except where documented (SSIM, py_function, Jacobian). New files use `import keras` and qualify at call site.

**Packed tensors**: A loss needing multiple tensors takes ONE packed tensor. Pack/unpack helpers are the single source of truth in the loss module:
- `pack_student_teacher` (DINO)
- `pack_matches` (LightGlue)
- `PACKED_*` constants (SAM 3)
- `DDPMHybridLoss`'s `y_true` layout

**State rules**: Loss-owned variables are not saved by `.keras` checkpoints. Carry state in `get_config()` (DINO center, AdaptiveSigLIP temperature). State in `call()` updates on validation. Schedulable scalars must be `keras.Variable` with a setter.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public API re-exports | 190+ symbols in `__all__` |
| `_per_sample.py` | `PerSampleCallMixin` | Shared `__call__` guard for Keras mask + per-timestep sample_weight on `(batch,)` rows |
| `affine_invariant_loss.py` | AffineInvariantLoss | Scale/shift-invariant L1; masked reads validity from y_true last channel |
| `any_loss.py` | AnyLoss framework | Diff confusion matrix `A(p)=sigmoid(L*(p-0.5))`, 15 metric losses, WeightedCrossEntropyWithAnyLoss |
| `brier_spiegelhalters_ztest_loss.py` | Calibration losses | BrierScoreLoss, SpiegelhalterZLoss (2 Z-stats), CombinedCalibrationLoss |
| `capsule_margin_loss.py` | CapsuleMarginLoss | + analyze_margin_loss_components |
| `clip_contrastive_loss.py` | CLIPContrastiveLoss | Symmetric over dict/tuple; direct call only |
| `clustering_loss.py` | ClusteringLoss | Returns `(batch,)`: intra-cluster MSE + batch uniform penalty (batch-coupled) |
| `colbert_loss.py` | ColBERT v1/v2 | v1: pairwise softmax CE (pos at idx 0); v2: log-target KL distillation |
| `confidence_penalty_loss.py` | ConfidencePenaltyLoss | CE - entropy_weight*H(p); uniform 1/K = outlier exposure; replaced GoodhartAwareLoss |
| `ddpm_hybrid_loss.py` | DDPMHybridLoss | LEARNED_RANGE: epsilon MSE + variational bound with frozen mean |
| `decoupled_information_loss.py` | DecoupledInformationLoss | CE - cond entropy - batch marginal entropy |
| `dino_loss.py` | DINOLoss, iBOTPatchLoss, KoLeoLoss | Center EMA in call, schedulable teacher_temp Variable, center in get_config |
| `feature_alignment_loss.py` | FeatureAlignmentLoss | Margin-thresholded cosine (Depth Anything Eq 9) |
| `focal_causal_lm_loss.py` | FocalCausalLMLoss | Focal token CE; rows scaled to token-pool mean (batch-coupled) |
| `focal_uncertainty_loss.py` | FocalUncertaintyLoss | Categorical focal - per-sample entropy |
| `harmonic_loss.py` | HarmonicCausalLMLoss, harmonic_logits | -(n/2)*log(||x-w||^2+eps) in float32+ |
| `hrm_loss.py` | HRMLoss, StableMaxCrossEntropy | LM + Q-halt/Q-continue BCE; reduction="none" load-bearing |
| `image_restoration_loss.py` | Charbonnier, Frequency, Edge, VGG, Enhance, DarkIR | SSIM gated (<11x11 raises); VGG/LPIPS extractor in half, distance in float32 |
| `infonce_loss.py` | SymmetricInfoNCELoss | Single-tower; positives positional; batch of 1 raises |
| `jacobian_symmetry.py` | jacobian_symmetry_penalty | Stochastic double-VJP; forces float32, training=False |
| `lightglue_loss.py` | LightGlueLoss | Layer-weighted NLL (call) + token-confidence BCE in logit space (compute) |
| `lpips_loss.py` | LPIPSLoss | Frozen VGG16/19; lazy extractor build |
| `masked_causal_lm_loss.py` | MaskedCausalLMLoss, PrefixMaskedCausalLMLoss | Masked token CE; row scaling couples via batch token count |
| `multi_labels_loss.py` | PerChannelBinaryLoss, WeightedBinary*, DiceLossPerChannel | Adaptive per-channel weighting from batch class presence |
| `multistep_loss.py` | MultistepLoss, create_multistep_loss | ADAM: mseh/tmse/gtmse/msce over horizon; gtmse = first-order surrogate |
| `nano_vlm_loss.py` | NanoVLMLoss | Shifted next-token CE on trailing labels; same coupling as MaskedCausalLMLoss |
| `omnipoint_losses.py` | OmniPointCombinedLoss + 6 ray/distance/scale losses | Scale alignment uses GT ray; finite-diff normal/Laplacian |
| `quantile_loss.py` | MQLoss, QuantileLoss | Vectorized multi-quantile; normalize with scale floor at 1.0 |
| `reid_cosine_loss.py` | SoftmarginTripletLoss, magnet_loss_fn | Batch-hard triplet; magnet is NumPy batch-level |
| `sam2_video_loss.py` | SAM2GatedMaskLoss, mask_presence_gate | GT-gated mask loss, focal in logit space, object-score BCE, IoU, frame_sum |
| `sam3_detection_loss.py` | Sam3DetectionLoss | Hungarian matcher + 6-term detection; tf.py_function -> no XLA |
| `sam_mask_loss.py` | SAMMaskLoss, SAMIoULoss | Focal+dice via layout adapters; match_mask_axis owns GT/round alignment |
| `segmentation_loss.py` | SegmentationLosses, LossConfig | Scalar returns (kept for SAM 1); create_loss_function deprecated |
| `segmentation_metrics.py` | Per-sample + scalar IoU, Dice, Tversky, focal | Backend for SegmentationLosses, DiceLossPerChannel, sparse losses |
| `segmentation_wrapper_loss.py` | SegmentationWrapperLoss | Serializable name-dispatched wrapper |
| `sparse_segmentation_loss.py` | SparseDiceLoss, SparseFocalLoss, SparseCeDiceLoss | Logits (B,H,W,C) + sparse int targets with ignore_index |
| `siamese_tracking_loss.py` | SiamFC, DaSiamRPN, create_siamfc_label | SiamFC ignore ring; DaSiamRPN packed masks |
| `siglip_contrastive_loss.py` | SigLIP, AdaptiveSigLIP, HybridContrastiveLoss | Factory default learnable temp differs from class default |
| `sparsemax_loss.py` | SparsemaxLoss | Fenchel-Young; boundary cast to self.dtype load-bearing |
| `superpoint_loss.py` | SuperPointDetectorLoss, SuperPointDescriptorLoss | 65-class detector CE; descriptor double hinge (compute = real corr) |
| `tabm_loss.py` | TabMLoss | Ensemble; one value per input row in both sharing modes |
| `topographic_vae_loss.py` | TopographicVAELoss | ELBO with two KL terms; u pair conditional; read effective_beta |
| `utilization_loss.py` | MANNUtilizationLoss, GNNUtilizationLoss | Anti-collapse; honor (batch,time)/(batch,entities) mask; GNN row-local |
| `wasserstein_loss.py` | WassersteinLoss, WGAN-GP, compute_gradient_penalty | 1-D Wasserstein divergence; GP sums non-batch axes |
| `yolo12_multitask_loss.py` | YOLOv12MultiTaskLoss + factories | Rank-routed: 2=cls, 3=det, 4=seg; legacy_packages=("yolov12_losses",) |

## Public interface

All importable from `dl_techniques.losses` (190+ symbols):

**Regression/forecasting**: `HuberLoss`, `MASELoss`, `SMAPELoss`, `MQLoss`, `QuantileLoss`, `MultistepLoss`, `create_multistep_loss`, `MULTISTEP_AGGREGATIONS`, `mase_metric`, `smape_metric`, `ScaledMseLoss`

**Metric-as-loss (AnyLoss)**: `AnyLoss`, `ApproximationFunction`, `AccuracyLoss`, `PrecisionLoss`, `RecallLoss`, `SpecificityLoss`, `F1Loss`, `FBetaLoss`, `BalancedAccuracyLoss`, `GeometricMeanLoss`, `YoudenJLoss`, `MCCLoss`, `CohenKappaLoss`, `IoULoss`, `DiceLoss`, `TverskyLoss`, `FocalTverskyLoss`, `WeightedCrossEntropyWithAnyLoss`

**Calibration**: `BrierScoreLoss`, `SpiegelhalterZLoss`, `CombinedCalibrationLoss`, `BrierScoreMetric`, `SpiegelhalterZMetric`

**Contrastive/SSL**: `CLIPContrastiveLoss`, `SigLIPContrastiveLoss`, `AdaptiveSigLIPLoss`, `HybridContrastiveLoss`, `create_siglip_loss`, `create_adaptive_siglip_loss`, `create_hybrid_loss`, `SymmetricInfoNCELoss`, `create_symmetric_infonce_loss`, `DINOLoss`, `iBOTPatchLoss`, `KoLeoLoss`, `FeatureAlignmentLoss`

**Generative**: `WassersteinLoss`, `WassersteinGradientPenaltyLoss`, `WassersteinDivergence`, `compute_gradient_penalty`, `create_wgan_losses`, `create_wgan_gp_losses`, `DDPMHybridLoss`, `FlowMatchingVelocityLoss`, `TopographicVAELoss`, `REQUIRED_PREDICTION_KEYS`, `VARIANCE_PREDICTION_KEYS`

**Segmentation/SAM**: `SegmentationWrapperLoss`, `create_segmentation_wrapper_loss`, `SegmentationLossConfig`, `SegmentationLosses`, `create_segmentation_loss_function`, `SAMMaskLoss`, `SAMIoULoss`, `to_dice_layout`, `to_focal_layout`, `SAM2GatedMaskLoss`, `mask_presence_gate`, `Sam3DetectionLoss`, `SparseDiceLoss`, `SparseCeDiceLoss`, `SparseFocalLoss`, `PerChannelBinaryLoss`, `WeightedBinaryCrossEntropyLoss`, `WeightedBinaryFocalLoss`, `DiceLossPerChannel`, `create_multilabel_segmentation_loss`

**Confidence regularizers**: `ConfidencePenaltyLoss`, `analyze_confidence_penalty_loss`, `DecoupledInformationLoss`, `analyze_decoupled_information_loss`, `FocalUncertaintyLoss`, `analyze_focal_uncertainty_loss`

**Detection**: `YOLOv12MultiTaskLoss`, `create_yolov12_multitask_loss`, `create_yolov12_coco_loss`, `create_yolov12_crack_loss`, `CliffordDetectionLoss`

**Tracking**: `SiamFCLogisticLoss`, `create_siamfc_label`, `DaSiamRPNClsLoss`, `DaSiamRPNRegLoss`, `MambaLCTBoxLoss`

**Keypoints**: `SuperPointDetectorLoss`, `SuperPointDescriptorLoss`, `LightGlueLoss`, `lightglue_nll`, `lightglue_confidence_loss`, `pack_matches`, `unpack_matches`

**Depth/3D**: `AffineInvariantLoss`, `ChamferLoss`, `RayDirectionLoss`, `PointDistanceLoss`, `MetricScaleLoss`, `MaskLoss`, `NormalConsistencyLoss`, `LocalConsistencyLoss`, `OmniPointCombinedLoss`, `compute_optimal_scale`

**Image restoration**: `CharbonnierLoss`, `FrequencyLoss`, `EdgeLoss`, `VGGLoss`, `EnhanceLoss`, `DarkIRCompositeLoss`, `LPIPSLoss`

**Language modeling**: `MaskedCausalLMLoss`, `PrefixMaskedCausalLMLoss`, `FocalCausalLMLoss`, `HarmonicCausalLMLoss`, `harmonic_logits`, `HRMLoss`, `StableMaxCrossEntropy`, `create_hrm_loss`, `NanoVLMLoss`

**Clustering/metric learning**: `ClusteringLoss`, `ClusteringMetrics`, `ClusteringMetricsCallback`, `compute_clustering_metrics`, `MeanShiftInstanceLoss`, `SoftmarginTripletLoss`, `magnet_loss_fn`

**Tabular/utilization**: `TabMLoss`, `MANNUtilizationLoss`, `GNNUtilizationLoss`

**Module-only** (import from module):
- `jacobian_symmetry.jacobian_symmetry_penalty`
- `thera_jacobian_tv.thera_tv_penalty`, `thera_total_loss`
- `segmentation_metrics.*`
- `sam2_video_loss.SAM2ObjectScoreLoss`, `SAM2IoULoss`, `select_lowest_loss_mask`
- `sam3_detection_loss` pack constants and helpers

## Data shapes

| Loss | y_true | y_pred | Notes |
| --- | --- | --- | --- |
| CLIP/SigLIP | unused (diag is GT) | dict: `logits_per_image` (B,B), `logits_per_text` (B,B) | Direct call |
| DINO / iBOT | ignored | (B, 2*out_dim) from `pack_student_teacher` | |
| LightGlue | packed via `pack_matches` | packed via `pack_matches` | |
| DDPMHybridLoss | (B, C*3) noise/x_start/t | (B, C) epsilon pred | Channel-packed |
| SAM 3 | `PACKED_*` constants | `PACKED_*` constants | Uses `tf.py_function` |
| SegmentationWrapper | (B, H, W) int or (B, H, W, C) | (B, H, W, C) logits | Name-dispatched |
| Sparse segmentation | (B, H, W) int with ignore_index | (B, H, W, C) logits | Returns (batch,) per image |
| Multi-label seg | (B, H, W, C) 0/1 | (B, H, W, C) logits | PerChannelBinaryLoss: batch-coupled weights |
| YOLOv12 multi-task | per-task targets | per-task outputs | Rank-routed: 2=cls, 3=det, 4=seg |
| AffineInvariant | (B, H, W, 2) [depth, mask] | (B, H, W, 1) or (B, H, W) | masked=True reads last channel |
| OmniPoint | tuple of tensors | tuple of tensors | `OmniPointCombinedLoss` callable over tuples |
| Masked CE losses | (B, T) int with ignore_index | (B, T, V) logits | Row scaling via batch token count |
| HRMLoss | (B, T) int | (B, T, V) logits + halt/continue | LM + Q-halt + Q-continue |
| ClusteringLoss | (B, D) embeddings | (B, D) embeddings | Intra-cluster MSE + batch balance penalty |
| MANN/GNN Util | (B, T, D) / (B, E, D) memory | (B, T, D) / (B, E, D) memory | Honor (batch,time)/(batch,entities) mask |
| Triplet/ColBERT | varies | varies | See module docstrings |

## Invariants and constraints

1. **call() returns `(batch,)`** - never a scalar. Keras multiplies by `sample_weight` before reducing. Scalar returns break `reduction=` and produce wrong but plausible numbers. `tests/test_losses/test_the_premature_scalar_family_is_pinned.py` accounts for every `Loss` subclass.

2. **One loss object sees one tensor** - `compile(loss=obj)` with dict model output broadcasts `obj` across leaves and raises `KeyError`. Pack multiple inputs into one `y_true` or `y_pred`. Pack/unpack helpers are the single source of truth in the loss module.

3. **Serialization round-trip** - `cls.from_config(loss.get_config())` must work. Constructor must accept `reduction` (or `**kwargs`). If `reduction` hard-coded in `super().__init__`, override `from_config` to pop it (YOLOv12 sub-losses share `_FixedNoReductionConfig`). Store float hyperparams as Python floats, not float32 tensors (changes 0.05 to 0.0500000007); DINO uses float64 storage.

4. **State on loss**: variables not checkpointed (carry in `get_config()`), not trained (put learnable params in model), updated on validation (document it), schedulable scalars must be `keras.Variable` with setter.

5. **Mask/sample_weight on `(batch,)` rows**: Keras multiplies mask and `sample_weight` into rows. Against `(batch,)` a mask of `y_pred.shape[:-1]` or `(batch, time)` weight is a shape error or silent mis-weighting. `PerSampleCallMixin` in `_per_sample.py` is the shared `__call__` guard for 5 per-sample losses (`PerChannelBinaryLoss`, `ClusteringLoss`, `DiceLossPerChannel`, `MANNUtilizationLoss`, `GNNUtilizationLoss`): `(batch,)` mask left to Keras as 0/1 weight; MANN/GNN honor `(batch, time)` / `(batch, entities)` mask in per-row means; any other mask or non-scalar/`(batch,)`/`(batch, 1)` `sample_weight` raises `ValueError`. Direct `call()` is not guarded.

6. **Batch-coupled terms**: Some losses carry a whole-batch term. Zeroing a row's `sample_weight` removes its own contribution but the row still shifts others through the batch term. These losses: DINO/iBOT center, KoLeo, DecoupledInformationLoss diversity, MultistepLoss("gtmse"), calibration Z-stats, ClusteringLoss (balance penalty = batch stat repeated), PerChannelBinaryLoss (channel weights from batch class presence), MANNUtilizationLoss (temporal variance term), token-mean LM losses (NanoVLM, MaskedCausalLM, FocalCausalLM, HRM LM term). Each needs a per-loss test asserting the drop-row identity with the batch statistic computed over the FULL batch.

7. **Graph safety**: Never branch on tensor values. Branch only on static shapes or config. Keep constant tables as NumPy, convert inside `call()`.

8. **Numerics**: Compute `log`, `exp`, large sums in at least float32. Read dtype name via `getattr(dtype, "name", None) or str(dtype)` - never `keras.backend.standardize_dtype` (banned). Stay in logit space: prefer `softplus(-x) + x * (1 - t)` and `log_softmax` over clipping probabilities. Use backbone's own `preprocess_input` (Keras VGG expects caffe preprocessing).

9. **Registration**: Every `Loss` subclass carries `@register_dl_technique("dl_techniques.losses.<module>")`, never bare `register_keras_serializable`. Re-keying needs `legacy_packages=(...)` (YOLOv12: `yolov12_losses`; OmniPoint: per-class keys). `tests/test_losses/test_the_losses_package_surface_is_consistent.py` fails on any registered key not matching module path.

10. **Factories raise on unknown kwargs** (e.g., `create_multistep_loss`).

11. **Imports**: New files use `import keras` and qualify at call site. Leave existing `from keras import ops` files alone. `losses/` must not import from `models/` except `doc_scanner_flow_sequence_loss.py`. `import tensorflow` only where documented: `jacobian_symmetry`, `wasserstein_loss`, `image_restoration_loss` (SSIM), `sam3_detection_loss` (`py_function`).

12. **Docstrings**: Both Google `Args:` and Sphinx `:param` styles are live. Match the file you edit; never convert wholesale. Cite reference implementation and paper equation for every transcribed formula, sign every divergence.

## Dependencies

**Internal**:
- `dl_techniques.utils.keras_registration.register_dl_technique` - serialization registry
- `dl_techniques.utils.logger` - centralized logging (no print statements)
- `dl_techniques.utils.temperature_scaling.fit_temperature` - post-hoc calibration for confidence penalty

**External (runtime)**:
- `tensorflow` >= 2.18, `keras` >= 3.8 - base framework
- `numpy`, `scipy` - math, special functions
- `scikit-learn` - only in specific losses if needed

**External (test only)**:
- `pytest`, `pytest-cov` - test runner

## Failure modes

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `KeyError` in `compile(loss=obj)` with dict output | Single loss object broadcast across dict leaves | Pack tensors into one `y_true`/`y_pred`; use pack helpers |
| Plausible wrong loss value, `reduction=` has no effect | `call()` returns scalar instead of `(batch,)` | Fix `call()` to return per-sample values; add test from `test_the_premature_scalar_family_is_pinned.py` |
| `.keras` load fails with `custom_objects` missing | Loss not registered or key mismatch | Ensure `@register_dl_technique("dl_techniques.losses.<module>")`; check `test_the_losses_package_surface_is_consistent.py` |
| Old `.keras` archive won't load with `compile=True` | Loss class re-keyed without `legacy_packages` | Add `legacy_packages=("old_package",)` to `@register_dl_technique` |
| `ValueError` on mask/sample_weight | Wrong shape for `(batch,)` rows | Use `PerSampleCallMixin` for per-sample losses; ensure mask/sample_weight is scalar, `(batch,)`, or `(batch, 1)` |
| `NaN` gradient with `ops.clip` on probabilities | Zero gradient outside clip range | Stay in logit space: use `softplus(-x) + x*(1-t)` and `log_softmax` |
| `InvalidArgumentError` under `mixed_float16` with VGG/LPIPS | Extractor runs in half precision | Run extractor in float32, compute distance in float32 (see `image_restoration_loss.py`, `lpips_loss.py`) |
| `AttributeError` on `keras.backend.standardize_dtype` | Banned function used | Read dtype name via `getattr(dtype, "name", None) or str(dtype)` |
| XLA compile fails on SAM 3 | Uses `tf.py_function` | Set `jit_compile=False` on model or trainer |
| Loss state not restored after reload | Variables not in `get_config()` | Carry required state in `get_config()` (DINO center, AdaptiveSigLIP temp) |
| Validation shifts adaptive temperature | State updates in `call()` run on validation | Document this; known limitation for AdaptiveSigLIPLoss |

## Working here

**Adding a new loss**:
1. Create file in `losses/` (e.g., `my_loss.py`)
2. Subclass `keras.losses.Loss`, implement `call(self, y_true, y_pred)` returning `(batch,)` and `get_config()`
3. Use `keras.ops` for all tensor ops; branch on static shapes only
4. Decorate with `@register_dl_technique("dl_techniques.losses.my_loss")`
5. Save all `__init__` args as attributes before `super().__init__()`
6. Accept `reduction` in `__init__` (or `**kwargs`); if hard-coding, override `from_config` to pop it
7. Store float hyperparams as Python floats (not float32 tensors)
8. If needing multiple tensors, define pack/unpack helpers in same module as single source of truth
9. If per-sample loss behind masked layer, inherit `PerSampleCallMixin` from `_per_sample.py`
10. Export from `__init__.py` (add to imports and `__all__`)
11. Add tests in `tests/test_losses/test_my_loss.py`: per-sample shape, serialization round-trip, mask/sample_weight handling, batch-coupled term identity if applicable

**Modifying existing losses**:
- Run scoped tests: `pytest tests/test_losses/test_<name>.py -vvv`
- Verify serialization round-trip: `model.save()`, `keras.models.load_model()`
- Check graph-mode: test under `@tf.function(autograph=False)` or Keras 3 equivalent
- For batch-coupled losses, verify drop-row identity with full-batch statistic
- For masked losses, test `keras_mask_probe.py` patterns

**Commands**:
```bash
# Run losses tests only
pytest tests/test_losses/ -vvv

# Single file
pytest tests/test_losses/test_dino_loss.py -vvv

# Check serialization registry consistency
pytest tests/test_losses/test_the_losses_package_surface_is_consistent.py -vvv

# Check premature scalar family
pytest tests/test_losses/test_the_premature_scalar_family_is_pinned.py -vvv

# Mask/sample_weight probes
pytest tests/test_losses/keras_mask_probe.py -vvv
```

**Style**: Match existing docstring style in each file (mixed Google/Sphinx). Do not convert wholesale. New files: follow `dino_loss.py` (Sphinx/reST) for losses with complex state; follow `focal_uncertainty_loss.py` (Google) for simpler losses.