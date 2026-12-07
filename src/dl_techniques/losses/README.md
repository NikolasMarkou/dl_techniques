# Losses Module

The `dl_techniques.losses` module provides a comprehensive collection of serializable Keras 3 loss functions for specialized deep learning tasks. Every loss is a `keras.losses.Loss` subclass registered with `@register_dl_technique`, so models save and reload without `custom_objects`.

## What it is for

Standard Keras losses cover basic regression and classification. This module adds losses for: self-supervised learning (DINO, CLIP, SigLIP, iBOT), metric learning (InfoNCE, triplet, clustering), probabilistic forecasting (MASE, MQLoss, quantile, multistep), metric-as-loss (differentiable F1, IoU, MCC, Dice), calibration (Brier, Spiegelhalter Z-test), confidence regularizers (entropy penalties, decoupled information), generative (Wasserstein GAN, DDPM, flow matching, topographic VAE), segmentation (SAM family, sparse targets, multi-label), detection (YOLOv12, SAM 3, Clifford), tracking (SiamFC, DaSiamRPN, MambaLCT), depth/3D (affine invariant, Chamfer, OmniPoint), image restoration (perceptual, frequency, VGG/LPIPS), language modeling (masked CE, focal, harmonic, HRM), and tabular/utilization regularizers.

## How it works

All losses inherit from `keras.losses.Loss` and implement `call(self, y_true, y_pred)` returning shape `(batch,)` - one value per sample. Keras multiplies this by `sample_weight` before reducing, so a scalar return breaks `reduction=` and yields a plausible wrong number.

```text
                 Model Output
                      │
                      ▼
         ┌──────────────────────────┐
         │ Loss.call(y_true, y_pred)│  Returns (batch,) per-sample
         └──────────────────────────┘
                      │
                      ▼
         ┌────────────────────────────┐
         │ Keras applies sample_weight│  values * weight per row
         └────────────────────────────┘
                      │
                      ▼
         ┌───────────────────────────┐
         │ Reduction (sum/mean/none) │  Final scalar for optimizer
         └───────────────────────────┘
```

**Key constraints:**
- `call()` returns `(batch,)` never a scalar
- Pack multiple tensors into one (`y_true` or `y_pred`) - Keras broadcasts a single loss object across dict outputs and raises `KeyError`
- Loss-owned variables are not checkpointed; carry state in `get_config()`
- A `Loss` is not a tracked layer; its `trainable` variables never optimize via `fit()`
- State updated in `call()` also runs on validation batches

## Files

- `_per_sample.py` - `PerSampleCallMixin` shared `__call__` guard for Keras masks and per-timestep `sample_weight` on `(batch,)` rows.
- `affine_invariant_loss.py` - Scale/shift-invariant L1 after median/MAD normalization. `masked=True` reads validity from last channel of `y_true` (Depth Anything V1).
- `any_loss.py` - AnyLoss framework: differentiable confusion matrix via `A(p) = sigmoid(L * (p - 0.5))`, 15 metric losses (Accuracy, Precision, Recall, F1, FBeta, MCC, IoU, Dice, Tversky, etc.), `WeightedCrossEntropyWithAnyLoss`. Global batch confusion matrix → scalar returns.
- `brier_spiegelhalters_ztest_loss.py` - Binary calibration: `BrierScoreLoss`, `SpiegelhalterZLoss` (two Z-statistics: weighted and calibration-in-the-large), `CombinedCalibrationLoss`. Penalty is `relu(Z^2 - 1) / N` per row.
- `capsule_margin_loss.py` - CapsNet margin loss + `analyze_margin_loss_components`.
- `chamfer_loss.py` - Symmetric Chamfer distance, O(N*M) pairwise matrix.
- `clifford_detection_loss.py` - `YOLOv12ObjectDetectionLoss` with configurable strides; inherits `from_config` override.
- `clip_contrastive_loss.py` - Symmetric CLIP loss over dict/tuple of logit matrices. Direct call only.
- `clustering_loss.py` - `ClusteringLoss` returns `(batch,)`: intra-cluster MSE + batch-level uniform penalty (batch-coupled). Also metrics dataclass and callback.
- `colbert_loss.py` - ColBERT v1 pairwise softmax CE over `nway` MaxSim (positive at index 0), v2 log-target KL distillation.
- `confidence_penalty_loss.py` - `ConfidencePenaltyLoss`: CE minus `entropy_weight * H(p)` per row (Pereyra 2017). Uniform `1/K` target = outlier exposure (Hendrycks 2019). Replaced `GoodhartAwareLoss`. Includes `analyze_confidence_penalty_loss`.
- `ddpm_hybrid_loss.py` - DDPM `LEARNED_RANGE`: epsilon MSE + variational bound with frozen mean. `y_true` packs noise, `x_start`, `t`.
- `decoupled_information_loss.py` - CE minus per-sample conditional entropy minus batch-marginal entropy + `analyze_decoupled_information_loss`.
- `dino_loss.py` - `DINOLoss` / `iBOTPatchLoss` (center EMA inside `call`, schedulable `teacher_temp` Variable, center in `get_config`), `KoLeoLoss`. `pack_student_teacher` is single source of truth for layout.
- `doc_scanner_flow_sequence_loss.py` - DocScanner Eq. 9-14 (arXiv:2110.14968v2). Only module importing from `models/`.
- `feature_alignment_loss.py` - Margin-thresholded cosine alignment (Depth Anything Eq. 9: step at margin, not hinge).
- `flow_matching_velocity_loss.py` - Velocity MSE for rectified flow.
- `focal_causal_lm_loss.py` - Focal token CE with ignore index. Rows scaled so batch mean = token-pool mean (coupled via batch-wide token count).
- `focal_uncertainty_loss.py` - Categorical focal loss minus per-sample entropy + `analyze_focal_uncertainty_loss`.
- `harmonic_loss.py` - `harmonic_logits(x, w, n, eps) = -(n/2) * log(||x - w||^2 + eps)` in float32+, `HarmonicCausalLMLoss` (`from_logits=True` fixed).
- `hrm_loss.py` - HRM: LM term + Q-halt/Q-continue BCE. `StableMaxCrossEntropy` per-token by design; `reduction="none"` load-bearing.
- `huber_loss.py` - Huber reduced over all non-batch axes.
- `image_restoration_loss.py` - `CharbonnierLoss`, `FrequencyLoss`, `EdgeLoss`, `VGGLoss`, `EnhanceLoss`, `DarkIRCompositeLoss`. SSIM gated on weight (tf.image.ssim raises < 11x11). VGG/LPIPS run extractor in half, distance in float32.
- `infonce_loss.py` - Single-tower symmetric InfoNCE. Positives positional; batch of 1 raises.
- `jacobian_symmetry.py` - Stochastic double-VJP Jacobian-asymmetry penalty. Forces float32, `training=False`. No TF context at import.
- `lightglue_loss.py` - LightGlue layer-weighted balanced NLL (`call`) + token-confidence BCE in logit space (`compute` for `add_loss`).
- `lpips_loss.py` - LPIPS perceptual distance over frozen VGG16/19. Lazy extractor build.
- `mambalct_loss.py` - `l1_weight * L1 + giou_weight * (1 - GIoU)` over per-frame boxes, averaged over clip per row.
- `mase_loss.py` - MASE: per-row numerator, batch-global naive denominator.
- `masked_causal_lm_loss.py` - Masked token CE + prefix alias. Row scaling couples via batch-wide token count.
- `mean_shift_instance_loss.py` - Per-row pull/push instance embedding. Subsamples to `max_points` only when N static.
- `multi_labels_loss.py` - `PerChannelBinaryLoss` (adaptive per-channel weighting from batch class presence; batch-coupled), element-wise `WeightedBinaryFocalLoss`, `WeightedBinaryCrossEntropyLoss`, `DiceLossPerChannel` (row-local via `segmentation_metrics.dice_per_sample`), factory.
- `multistep_loss.py` - ADAM aggregations: `mseh` / `tmse` / `gtmse` / `msce` over horizon. `gtmse` is first-order surrogate about detached batch mean, exact in value and gradient. Factory raises on unknown kwargs.
- `nano_vlm_loss.py` - Shifted next-token CE on trailing label-length positions (drops vision prefix). Same row coupling as `MaskedCausalLMLoss`.
- `omnipoint_losses.py` - OmniPoint ray/distance/scale decoupling, finite-difference normal/Laplacian consistency, mask BCE, `compute_optimal_scale`, tuple-in `OmniPointCombinedLoss`. Scale alignment uses GT ray.
- `quantile_loss.py` - Single-quantile `MQLoss`, vectorized multi-quantile `QuantileLoss` (normalized, scale floored at 1.0).
- `reid_cosine_loss.py` - Batch-hard softmargin triplet loss + NumPy `magnet_loss_fn` (batch-level by design).
- `sam2_video_loss.py` - GT-gated SAM 2 mask loss (focal in logit space), object-score BCE, IoU loss, `frame_sum`.
- `sam3_detection_loss.py` - SAM 3 Hungarian matcher + six-term detection loss. Packed layout constants. Uses `tf.py_function` → XLA incompatible.
- `sam_mask_loss.py` - `SAMMaskLoss` (focal + dice via layout adapters), `SAMIoULoss`. `match_mask_axis` owns GT/round alignment.
- `scaled_mse_loss.py` - MSE after resizing `y_true` to each prediction scale (deep supervision).
- `segmentation_loss.py` - `LossConfig`, `SegmentationLosses` calculator (scalar returns, kept for SAM 1). `create_loss_function` deprecated.
- `segmentation_metrics.py` - Per-sample and scalar IoU, Dice, Tversky, focal-Tversky, focal, CE backends.
- `segmentation_wrapper_loss.py` - Serializable name-dispatched wrapper over `SegmentationLosses`.
- `sparse_segmentation_loss.py` - `SparseDiceLoss`, `SparseFocalLoss`, `SparseCeDiceLoss` on logits `(B,H,W,C)` + sparse int targets with `ignore_index`. One-hot internally, call `dice_per_sample` / `focal_per_sample`. Returns `(batch,)` per image.
- `siamese_tracking_loss.py` - SiamFC logistic (ignore ring), DaSiamRPN cls/reg (packed masks), `create_siamfc_label`.
- `siglip_contrastive_loss.py` - SigLIP, adaptive SigLIP, hybrid with cross-modal denoising penalty (not score matching). Factory default for learnable temp differs from class default.
- `smape_loss.py` - SMAPE in [0, 200], per sample.
- `sparsemax_loss.py` - Fenchel-Young sparsemax loss. Boundary cast to `self.dtype` load-bearing.
- `superpoint_loss.py` - 65-class detector CE + descriptor double hinge (`compute` takes real correspondence; `call` assumes identity).
- `tabm_loss.py` - TabM ensemble loss, one value per input row in both sharing modes.
- `thera_jacobian_tv.py` - THERA `mean(|J|)` aliasing penalty + `recon + tv_weight * TV` combiner.
- `topographic_vae_loss.py` - Topographic VAE ELBO with two KL terms. `u` pair is conditional; half pair raises. Read `effective_beta`.
- `utilization_loss.py` - `MANNUtilizationLoss`, `GNNUtilizationLoss`: anti-collapse regularizers returning `(batch,)`. Honor `(batch, time)` / `(batch, entities)` mask. GNN row-local; MANN couples via temporal-variance term.
- `wasserstein_loss.py` - WGAN critic/generator losses, `compute_gradient_penalty` (sums non-batch axes, rank >= 2), 1-D Wasserstein divergence, factories.
- `yolo12_multitask_loss.py` - YOLOv12 detection (TAL + CIoU + DFL), Dice+Focal segmentation, classification focal, rank-routed multi-task orchestrator. Re-keyed with `legacy_packages=("yolov12_losses",)`.

## How to use it

Basic regression/classification:
```python
from dl_techniques.losses import F1Loss, HuberLoss

model.compile(optimizer="adam", loss=F1Loss(amplifying_scale=73.0), metrics=["accuracy"])
model.compile(optimizer="adam", loss=HuberLoss(delta=1.5), metrics=["mae"])
```

Confidence penalty with outlier exposure:
```python
import numpy as np
import keras
from dl_techniques.losses import ConfidencePenaltyLoss
from dl_techniques.utils.temperature_scaling import fit_temperature

num_classes = 10
loss = ConfidencePenaltyLoss(label_smoothing=0.1, entropy_weight=0.1)

y_in_onehot = keras.ops.one_hot(y_in, num_classes)
y_oe = np.full((len(x_oe), num_classes), 1.0 / num_classes, dtype="float32")
x = np.concatenate([x_in, x_oe])
y = np.concatenate([y_in_onehot, y_oe])
w = np.concatenate([np.ones(len(x_in)), np.full(len(x_oe), 0.5)]).astype("float32")

model.compile(optimizer="adam", loss=loss)
model.fit(x, y, sample_weight=w, epochs=...)

T = fit_temperature(val_logits, val_labels)  # integer labels
calibrated = keras.ops.softmax(test_logits / T)
```

AnyLoss (metric-as-loss):
```python
from dl_techniques.losses import FBetaLoss, WeightedCrossEntropyWithAnyLoss, F1Loss

f2 = FBetaLoss(beta=2.0)
combined = WeightedCrossEntropyWithAnyLoss(
    anyloss=F1Loss(from_logits=True), alpha=0.7, from_logits=True
)
```

Contrastive (direct call, not `compile` for dict outputs):
```python
from dl_techniques.losses import CLIPContrastiveLoss

per_sample = CLIPContrastiveLoss().call(
    None, {"logits_per_image": image_logits, "logits_per_text": text_logits}
)
```

DINO:
```python
from dl_techniques.losses import DINOLoss

dino_loss = DINOLoss(out_dim=65536)
model.compile(optimizer="adam", loss=dino_loss)
model.fit(train_ds, epochs=100)  # no validation_data
dino_loss.set_teacher_temp(0.07)
```

Segmentation:
```python
import keras
from dl_techniques.losses import SegmentationWrapperLoss, SegmentationLossConfig

loss = SegmentationWrapperLoss(
    "focal_tversky", SegmentationLossConfig(num_classes=19, focal_gamma=2.5)
)
model.compile(optimizer="adam", loss=loss)
model.save("seg.keras")
reloaded = keras.models.load_model("seg.keras")  # no custom_objects
```

Multistep forecasting:
```python
from dl_techniques.losses import MultistepLoss, create_multistep_loss

model.compile(optimizer="adam", loss=MultistepLoss("gtmse", h=12))
model.compile(optimizer="adam", loss=create_multistep_loss("msce", h=4))
```

Wasserstein GAN (hand-written loop):
```python
import tensorflow as tf
from dl_techniques.losses import create_wgan_gp_losses, compute_gradient_penalty

critic_loss_fn, generator_loss_fn = create_wgan_gp_losses(lambda_gp=10.0)

with tf.GradientTape() as tape:
    w_loss = critic_loss_fn(labels, critic_scores)  # labels: 1 real, 0 fake
    gp = compute_gradient_penalty(critic, real_images, fake_images)
    total = w_loss + gp
grads = tape.gradient(total, critic.trainable_variables)
optimizer.apply_gradients(zip(grads, critic.trainable_variables))
```

YOLOv12 multi-task:
```python
from dl_techniques.losses import create_yolov12_multitask_loss

loss = create_yolov12_multitask_loss(
    tasks=["detection", "segmentation"],
    num_detection_classes=80,
    num_segmentation_classes=80,
    input_shape=(640, 640),
)
model.compile(optimizer="adam", loss=loss)
```

## Things to know

- **Every streaming metric uses `keras.ops`** for backend portability (TF, JAX, PyTorch). Exceptions: `SsimMetric` requires TF; `jacobian_symmetry`, `wasserstein_loss`, `image_restoration_loss` (SSIM), `sam3_detection_loss` (`py_function`) import `tensorflow` explicitly.
- **`call()` returns `(batch,)`** - one value per sample. Scalar returns break `reduction=` and produce wrong but plausible numbers.
- **Pack multiple tensors** into one `y_true` or `y_pred` - Keras broadcasts a single loss object across dict outputs and raises `KeyError`.
- **Loss-owned variables are not checkpointed** - carry required state in `get_config()` (e.g., DINO center, AdaptiveSigLIP temperature).
- **A `Loss` is not a tracked layer** - its `trainable` variables never optimize via `fit()`. Put learnable parameters in the model.
- **State in `call()` updates on validation too** - document this (DINOLoss does).
- **Schedulable scalars** must be `keras.Variable` with a setter; Python floats constant-fold into the traced step.
- **Graph safety**: never branch on tensor values; only on static shapes or config. Keep constant tables as NumPy, convert inside `call()`.
- **Numerics**: compute `log`, `exp`, large sums in at least float32. Read dtype name via `getattr(dtype, "name", None) or str(dtype)` - never `keras.backend.standardize_dtype` (banned). Stay in logit space: prefer `softplus(-x) + x * (1 - t)` and `log_softmax` over clipping probabilities. Use backbone's own `preprocess_input` (Keras VGG expects caffe preprocessing).
- **Registration**: every `Loss` subclass carries `@register_dl_technique("dl_techniques.losses.<module>")`, never bare `register_keras_serializable`. Re-keying needs `legacy_packages=(...)` (YOLOv12, OmniPoint).
- **Factories raise on unknown kwargs** (e.g., `create_multistep_loss`).
- **Tests** in `tests/test_losses/`. Key guards: `test_the_premature_scalar_family_is_pinned.py` (accounts for every Loss subclass), `test_the_losses_package_surface_is_consistent.py` (registration keys), `keras_mask_probe.py` (mask/sample_weight handling).