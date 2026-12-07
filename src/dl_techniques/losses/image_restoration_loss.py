"""
DarkIR Loss Functions for Low-Light Image Enhancement and Restoration.

This module provides a comprehensive suite of specialized loss functions designed
for training deep learning models on low-light image enhancement, denoising, and
general image restoration tasks. All implementations are optimized for Keras 3.8.0
with TensorFlow 2.18.0 backend, following NHWC (Batch, Height, Width, Channels)
data format conventions.

Loss Functions
--------------

CharbonnierLoss
    Robust L1 loss variant using smooth approximation: sqrt((y_true - y_pred)^2 + ε^2).
    Provides reduced sensitivity to outliers compared to standard L1 loss, making it
    ideal for pixel-level reconstruction in image restoration tasks.

FrequencyLoss
    FFT-based loss that compares amplitude spectra in the frequency domain. Designed
    to restore high-frequency details (edges, textures) that are often lost in
    low-light conditions. Uses keras.ops.fft2 for backend-agnostic execution.

EdgeLoss
    Laplacian of Gaussian (LoG) approximation loss that emphasizes edge preservation.
    Computes loss on high-frequency residuals after Gaussian smoothing using depthwise
    convolution, ensuring sharp edges in enhanced images.

VGGLoss
    Perceptual loss using multi-scale VGG19 features pre-trained on ImageNet. Extracts
    features from five hierarchical layers (block1-5 conv1) and computes weighted L1
    distance. Ensures semantic and perceptual similarity beyond pixel-level accuracy.

EnhanceLoss
    Deep supervision loss for multi-scale training. Combines VGG perceptual loss with
    L1 pixel loss on dynamically downsampled ground truth to match intermediate
    low-resolution predictions from encoder-decoder architectures.

DarkIRCompositeLoss
    Main composite loss combining Charbonnier (pixel accuracy), SSIM (structural
    similarity), and optional VGG perceptual loss. Provides balanced optimization
    for low-light enhancement with configurable component weights.

Usage Example
-------------
>>> import keras
>>> from dl_techniques.losses.image_restoration_loss import DarkIRCompositeLoss, FrequencyLoss
>>>
>>> # Basic composite loss for training
>>> loss_fn = DarkIRCompositeLoss(
...     charbonnier_weight=1.0,
...     ssim_weight=0.2,
...     perceptual_weight=0.1
... )
>>>
>>> # Frequency loss for detail restoration
>>> freq_loss = FrequencyLoss(loss_weight=0.5, norm='l1')
>>>
>>> # Compile model
>>> model.compile(
...     optimizer=keras.optimizers.Adam(learning_rate=1e-4),
...     loss=loss_fn
... )

Input Requirements
------------------
- All loss functions expect NHWC format: (batch_size, height, width, channels)
- Images should be normalized to [0, 1] range for optimal performance
- VGGLoss specifically requires RGB images with 3 channels
- Minimum image size: 32x32 pixels (recommended: 128x128 or larger)

Backend Compatibility
---------------------
- Primary backend: TensorFlow 2.18.0
- Most operations use keras.ops for backend-agnostic execution
- Exceptions: SSIM (tf.image.ssim) - no keras.ops equivalent available
- FFT operations: keras.ops.fft2 for frequency domain analysis

Performance Considerations
--------------------------
- VGGLoss: Adds ~30% computational overhead due to feature extraction
- FrequencyLoss: FFT operations are memory-intensive for large images (>512x512)
- EdgeLoss: Minimal overhead (~5%) via depthwise convolution
- Recommended batch size: 8-16 for 256x256 images on 16GB GPU

Citation
--------
If you use these loss functions in research, please cite the original DarkIR paper:

    @inproceedings{feijoo2025darkir,
      title={DarkIR: Robust Low-Light Image Restoration},
      author={Feijoo, Daniel and Benito, Juan C. and Garcia, Alvaro and Conde, Marcos V.},
      booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and
                 Pattern Recognition (CVPR)},
      year={2025},
      eprint={2412.13443},
      archivePrefix={arXiv}
    }

Notes
-----
- All losses are serializable via register_dl_technique (the shared
  registration helper)
- Thread-safe for multi-GPU training with tf.distribute strategies
- Compatible with mixed precision training (fp16/bf16)
- VGG19 weights are automatically downloaded on first use (~550MB)
"""

import keras
import tensorflow as tf

import numpy as np

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.image_restoration_loss")
class CharbonnierLoss(keras.losses.Loss):
    """
    Charbonnier Loss (Robust L1 Loss).

    Provides smooth approximation to L1 loss, reducing sensitivity to outliers.
    Formula: sqrt((y_true - y_pred)^2 + epsilon^2)

    Args:
        epsilon: Small constant for numerical stability. Default: 1e-3
        reduction: Type of reduction to apply. Default: "sum_over_batch_size"
        name: Name of the loss function. Default: "charbonnier_loss"

    Input shape:
        - y_true: (batch_size, height, width, channels)
        - y_pred: (batch_size, height, width, channels)

    Output shape:
        - Scalar loss value (if reduction is applied) or (batch_size,)
    """

    def __init__(
        self,
        epsilon: float = 1e-3,
        reduction: str = "sum_over_batch_size",
        name: str = "charbonnier_loss",
        **kwargs
    ):
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.epsilon = epsilon

    def call(
        self,
        y_true: keras.KerasTensor,
        y_pred: keras.KerasTensor
    ) -> keras.KerasTensor:
        """
        Compute Charbonnier loss.

        Args:
            y_true: Ground truth images
            y_pred: Predicted images

        Returns:
            Loss tensor
        """
        diff = y_true - y_pred
        loss = keras.ops.sqrt(keras.ops.square(diff) + (self.epsilon ** 2))
        return keras.ops.mean(loss, axis=[1, 2, 3])

    def get_config(self) -> dict:
        """Return configuration for serialization."""
        config = super().get_config()
        config.update({"epsilon": self.epsilon})
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.image_restoration_loss")
class FrequencyLoss(keras.losses.Loss):
    """
    Frequency Loss using FFT amplitude comparison.

    Computes L1/L2 distance between FFT amplitudes to restore high-frequency
    details in images. Uses keras.ops.fft2 for backend-agnostic execution.

    Args:
        loss_weight: Scalar weight for this loss component. Default: 1.0
        norm: Distance metric, either 'l1' or 'l2'. Default: 'l1'
        reduction: Type of reduction to apply. Default: "sum_over_batch_size"
        name: Name of the loss function. Default: "frequency_loss"

    Raises:
        ValueError: If ``norm`` is not exactly ``'l1'`` or ``'l2'``.

    Input shape:
        - y_true: (batch_size, height, width, channels)
        - y_pred: (batch_size, height, width, channels)

    Output shape:
        - Scalar loss value (if reduction is applied) or (batch_size,)

    Notes:
        - FFT is computed per channel independently
        - Input images should be normalized to [0, 1] range
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        norm: str = 'l1',
        reduction: str = "sum_over_batch_size",
        name: str = "frequency_loss",
        **kwargs
    ):
        super().__init__(reduction=reduction, name=name, **kwargs)
        # DECISION plan-2026-11-11T131349-13b28b37/D-029: `call` used to treat
        # every string that was not 'l1' as l2, so a typo ('L1', 'l3', 'mse')
        # silently trained against the wrong distance. Do NOT restore that
        # else-branch; refuse the config here.
        if norm not in ("l1", "l2"):
            raise ValueError(f"norm must be 'l1' or 'l2', got {norm!r}")
        self.loss_weight = loss_weight
        self.norm = norm

    def call(
        self,
        y_true: keras.KerasTensor,
        y_pred: keras.KerasTensor
    ) -> keras.KerasTensor:
        """
        Compute frequency loss via FFT amplitude comparison.

        Args:
            y_true: Ground truth images
            y_pred: Predicted images

        Returns:
            Weighted frequency loss
        """
        # Transpose to (batch, channels, height, width) so FFT is over (height, width)
        # keras.ops.fft2 computes FFT over the last two axes.
        y_true_nchw = keras.ops.transpose(y_true, (0, 3, 1, 2))
        y_pred_nchw = keras.ops.transpose(y_pred, (0, 3, 1, 2))

        # Create zero imaginary parts
        # Note: fft2 expects tuple of (real, imag)
        zeros_true = keras.ops.zeros_like(y_true_nchw)
        zeros_pred = keras.ops.zeros_like(y_pred_nchw)

        fft_true_real, fft_true_imag = keras.ops.fft2((y_true_nchw, zeros_true))
        fft_pred_real, fft_pred_imag = keras.ops.fft2((y_pred_nchw, zeros_pred))

        # Compute amplitude spectrum: sqrt(real^2 + imag^2)
        # Add epsilon for numerical stability
        amp_true = keras.ops.sqrt(
            keras.ops.square(fft_true_real) + keras.ops.square(fft_true_imag) + 1e-8
        )
        amp_pred = keras.ops.sqrt(
            keras.ops.square(fft_pred_real) + keras.ops.square(fft_pred_imag) + 1e-8
        )

        # Compute distance in frequency domain
        diff = amp_true - amp_pred

        if self.norm == 'l1':
            # Mean over Channels(1), Height(2), Width(3) -> result (Batch,)
            loss = keras.ops.mean(keras.ops.abs(diff), axis=[1, 2, 3])
        else:  # l2
            loss = keras.ops.mean(keras.ops.square(diff), axis=[1, 2, 3])

        return loss * self.loss_weight

    def get_config(self) -> dict:
        """Return configuration for serialization."""
        config = super().get_config()
        config.update({
            "loss_weight": self.loss_weight,
            "norm": self.norm
        })
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.image_restoration_loss")
class EdgeLoss(keras.losses.Loss):
    """
    Edge Loss via Laplacian of Gaussian approximation.

    Emphasizes edges by computing loss on high-frequency residuals after
    Gaussian smoothing. Simplified from full Laplacian pyramid for efficiency.

    Args:
        loss_weight: Scalar weight for this loss component. Default: 1.0
        channels: Number of image channels. Default: 3
        reduction: Type of reduction to apply. Default: "sum_over_batch_size"
        name: Name of the loss function. Default: "edge_loss"

    Input shape:
        - y_true: (batch_size, height, width, channels)
        - y_pred: (batch_size, height, width, channels)

    Output shape:
        - Scalar loss value (if reduction is applied) or (batch_size,)
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        channels: int = 3,
        reduction: str = "sum_over_batch_size",
        name: str = "edge_loss",
        **kwargs
    ):
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.loss_weight = loss_weight
        self.channels = channels

        # Build Gaussian kernel for edge detection.
        # Stored as a NumPy array to avoid binding a backend tensor to the
        # active FuncGraph at construction time (see losses/AGENTS.md graph
        # safety rule). Converted to a tensor inside `_gaussian_blur`.
        k = np.array([0.05, 0.25, 0.4, 0.25, 0.05], dtype="float32")
        kernel_2d = np.outer(k, k).reshape(5, 5, 1, 1)  # (5, 5, 1, 1)
        self._kernel_numpy = np.tile(
            kernel_2d, (1, 1, self.channels, 1)
        ).astype("float32")  # (5, 5, channels, 1)

    @property
    def kernel(self) -> keras.KerasTensor:
        """The Gaussian kernel as a backend tensor (converted from NumPy on access)."""
        return keras.ops.convert_to_tensor(self._kernel_numpy)

    def _gaussian_blur(self, img: keras.KerasTensor) -> keras.KerasTensor:
        """
        Apply Gaussian blur using depthwise convolution.

        Args:
            img: Input image tensor

        Returns:
            Blurred image tensor
        """
        # Pad to maintain size (5x5 kernel requires pad=2)
        img_padded = keras.ops.pad(
            img,
            [[0, 0], [2, 2], [2, 2], [0, 0]],
            mode="reflect"
        )

        # Apply depthwise convolution
        kernel = keras.ops.convert_to_tensor(self._kernel_numpy)
        blurred = keras.ops.depthwise_conv(
            img_padded,
            kernel,
            strides=(1, 1),
            padding="valid"
        )

        return blurred

    def call(
        self,
        y_true: keras.KerasTensor,
        y_pred: keras.KerasTensor
    ) -> keras.KerasTensor:
        """
        Compute edge loss via Laplacian of Gaussian.

        Args:
            y_true: Ground truth images
            y_pred: Predicted images

        Returns:
            Weighted edge loss
        """
        # Compute high-frequency components (edges)
        edge_true = y_true - self._gaussian_blur(y_true)
        edge_pred = y_pred - self._gaussian_blur(y_pred)

        # MSE on edge maps
        loss = keras.ops.mean(
            keras.ops.square(edge_true - edge_pred),
            axis=[1, 2, 3]
        )

        return loss * self.loss_weight

    def get_config(self) -> dict:
        """Return configuration for serialization."""
        config = super().get_config()
        config.update({
            "loss_weight": self.loss_weight,
            "channels": self.channels
        })
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.image_restoration_loss")
class VGGLoss(keras.losses.Loss):
    """
    Perceptual Loss using VGG19 features.

    Extracts features from multiple VGG19 layers and computes weighted L1
    distance for perceptual similarity. Uses ImageNet pre-trained weights.

    Scale: the VGG19 weights are fed the input they were trained on, Keras's
    own caffe-mode preprocessing (RGB to BGR, 0..255, per-channel mean
    subtraction), not torch-style mean/std on [0, 1]. Activations are therefore
    about 35x larger than under the previous preprocessing, and so is this
    loss. ``EnhanceLoss.vgg_weight`` (0.01) and
    ``DarkIRCompositeLoss.perceptual_weight`` (``--perceptual-weight`` default
    0.01 in ``train.darkir``) were not retuned: no recorded tuning run exists
    for either, so a run that depends on the old magnitude must scale its
    weight down by about 35x.

    Mixed precision: under the ``mixed_float16`` policy the VGG19 extractor runs
    in float16 and its features are cast to float32 before the distance, so the
    loss is a float32 tensor. Before this cast the loss raised
    ``InvalidArgumentError`` (a float32 accumulator plus a half term).

    Args:
        loss_weight: Overall scalar weight for this loss. Default: 1.0
        reduction: Type of reduction to apply. Default: "sum_over_batch_size"
        name: Name of the loss function. Default: "vgg_loss"

    Input shape:
        - y_true: (batch_size, height, width, 3) - RGB images in [0, 1]
        - y_pred: (batch_size, height, width, 3) - RGB images in [0, 1]

    Output shape:
        - Scalar loss value (if reduction is applied) or (batch_size,)

    Notes:
        - Input images are expected to be in [0, 1] range
        - Internal preprocessing is ``keras.applications.vgg19.preprocess_input``
          applied to the image scaled to [0, 255]
        - VGG model is frozen (non-trainable)
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        reduction: str = "sum_over_batch_size",
        name: str = "vgg_loss",
        **kwargs
    ):
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.loss_weight = loss_weight
        # Layer-specific weights (increasing importance for deeper layers)
        self.layer_weights = [1.0/32, 1.0/16, 1.0/8, 1.0/4, 1.0]

        # Load VGG19 without top classification layers
        vgg = keras.applications.VGG19(
            include_top=False,
            weights="imagenet"
        )
        vgg.trainable = False

        # Extract features from multiple layers
        # Using first conv layer of each block for perceptual features
        layer_names = [
            'block1_conv1',  # Early features (64 channels)
            'block2_conv1',  # (128 channels)
            'block3_conv1',  # (256 channels)
            'block4_conv1',  # (512 channels)
            'block5_conv1'   # Deep features (512 channels)
        ]

        outputs = [vgg.get_layer(name).output for name in layer_names]
        self.vgg_model = keras.Model(inputs=vgg.input, outputs=outputs)
        self.vgg_model.trainable = False

    def _preprocess(self, x: keras.KerasTensor) -> keras.KerasTensor:
        """
        Preprocess images for VGG19.

        Args:
            x: Input images in [0, 1] range

        Returns:
            Caffe-preprocessed images (BGR, 0..255, mean-subtracted).
        """
        # DECISION plan-2026-11-11T131349-13b28b37/D-004
        # The Keras VGG19 weights were trained on caffe-preprocessed input.
        # Do NOT normalize with torch-style ImageNet mean/std on [0, 1]: that
        # shrinks every activation (and this loss) about 35x. See
        # tests/test_losses/test_image_restoration_loss.py
        # (test_preprocess_is_the_vgg19_caffe_preprocessing).
        return keras.applications.vgg19.preprocess_input(x * 255.0)

    def call(
        self,
        y_true: keras.KerasTensor,
        y_pred: keras.KerasTensor
    ) -> keras.KerasTensor:
        """
        Compute perceptual loss using VGG19 features.

        Args:
            y_true: Ground truth images
            y_pred: Predicted images

        Returns:
            Weighted perceptual loss
        """
        # Preprocess inputs
        y_true_norm = self._preprocess(y_true)
        y_pred_norm = self._preprocess(y_pred)

        # VGG19 has 5 max-pooling layers (2x2, stride 2). Inputs smaller than
        # 16x16 will crash inside block5_conv1's pooling. Check static shape
        # when known; dynamic shapes will surface a TF error naturally.
        for name, t in (("y_true", y_true_norm), ("y_pred", y_pred_norm)):
            if t.shape[1] is not None and t.shape[2] is not None:
                if t.shape[1] < 16 or t.shape[2] < 16:
                    raise ValueError(
                        f"VGGLoss requires {name} spatial dims >= 16x16, "
                        f"got {t.shape[1]}x{t.shape[2]}."
                    )

        # Extract multi-scale features
        feat_true = self.vgg_model(y_true_norm)
        feat_pred = self.vgg_model(y_pred_norm)

        # Compute weighted L1 loss across all layers
        loss = keras.ops.convert_to_tensor(0.0, dtype="float32")
        for i, (ft, fp) in enumerate(zip(feat_true, feat_pred)):
            # Under mixed_float16 the VGG features are half: cast so the float32
            # accumulator can add them and the mean does not sum in half.
            ft = keras.ops.cast(ft, "float32")
            fp = keras.ops.cast(fp, "float32")
            layer_loss = keras.ops.mean(
                keras.ops.abs(ft - fp),
                axis=[1, 2, 3]
            )
            loss = loss + self.layer_weights[i] * layer_loss

        return loss * self.loss_weight

    def get_config(self) -> dict:
        """Return configuration for serialization."""
        config = super().get_config()
        config.update({"loss_weight": self.loss_weight})
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.image_restoration_loss")
class EnhanceLoss(keras.losses.Loss):
    """
    Deep Supervision Loss for intermediate feature outputs.

    Combines VGG perceptual loss and L1 pixel loss on downsampled ground truth
    to match low-resolution intermediate features. Used for multi-scale training.

    Args:
        loss_weight: Weight for L1 component. Default: 1.0
        vgg_weight: Weight for VGG component. Default: 0.01
        scale_factor: Downsampling factor (not used, kept for compatibility). Default: 8
        reduction: Type of reduction to apply. Default: "sum_over_batch_size"
        name: Name of the loss function. Default: "enhance_loss"

    Input shape:
        - y_true: (batch_size, H_high, W_high, channels) - High-res ground truth
        - y_pred: (batch_size, H_low, W_low, channels) - Low-res prediction

    Output shape:
        - Scalar loss value (if reduction is applied) or (batch_size,)
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        vgg_weight: float = 0.01,
        scale_factor: int = 8,
        reduction: str = "sum_over_batch_size",
        name: str = "enhance_loss",
        **kwargs
    ):
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.loss_weight = loss_weight
        self.vgg_weight = vgg_weight
        self.scale_factor = scale_factor

        # Initialize sub-losses with no reduction (we handle it or pass through)
        self.vgg_loss = VGGLoss(loss_weight=1.0, reduction="none")
        self.l1_loss = keras.losses.MeanAbsoluteError(reduction="none")

    def call(
        self,
        y_true: keras.KerasTensor,
        y_pred: keras.KerasTensor
    ) -> keras.KerasTensor:
        """
        Compute enhance loss for deep supervision.

        Args:
            y_true: High-resolution ground truth
            y_pred: Low-resolution intermediate prediction

        Returns:
            Combined perceptual and pixel loss (per sample)
        """
        # Downsample ground truth to match prediction resolution
        pred_shape = keras.ops.shape(y_pred)
        h, w = pred_shape[1], pred_shape[2]

        gt_low_res = keras.ops.image.resize(
            y_true,
            (h, w),
            interpolation="bilinear"
        )

        # Compute loss components
        # vgg_loss returns (Batch,)
        perceptual = self.vgg_loss(gt_low_res, y_pred)

        # l1_loss returns (Batch, Height, Width) because of reduction="none"
        pixel_wise_map = self.l1_loss(gt_low_res, y_pred)

        # Reduce pixel_wise to (Batch,) by averaging over spatial dimensions
        # to match the scale/semantics of perceptual loss (which is mean over spatial)
        pixel_wise = keras.ops.mean(pixel_wise_map, axis=[1, 2])

        # Combine losses
        total_loss = (self.vgg_weight * perceptual) + (self.loss_weight * pixel_wise)

        return total_loss

    def get_config(self) -> dict:
        """Return configuration for serialization."""
        config = super().get_config()
        config.update({
            "loss_weight": self.loss_weight,
            "vgg_weight": self.vgg_weight,
            "scale_factor": self.scale_factor
        })
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.image_restoration_loss")
class DarkIRCompositeLoss(keras.losses.Loss):
    """
    Composite Loss for DarkIR training.

    Combines multiple loss components optimized for low-light image enhancement:
    - Charbonnier (robust L1) for pixel accuracy
    - SSIM for structural similarity
    - Optional VGG perceptual loss for semantic quality

    Args:
        charbonnier_weight: Weight for Charbonnier loss. Default: 1.0
        ssim_weight: Weight for SSIM loss. Default: 0.2
        perceptual_weight: Weight for VGG loss (0 to disable). Default: 0.0
        reduction: Type of reduction to apply. Default: "sum_over_batch_size"
        name: Name of the loss function. Default: "darkir_composite_loss"

    Input shape:
        - y_true: (batch_size, height, width, channels)
        - y_pred: (batch_size, height, width, channels)

    Output shape:
        - Scalar loss value (if reduction is applied) or (batch_size,)

    Notes:
        - SSIM computation uses TensorFlow backend (not available in keras.ops)
        - SSIM loss only computed if ssim_weight > 0. This matters beyond the
          saved compute: `tf.image.ssim` raises on inputs smaller than its
          11x11 window, so `ssim_weight=0.0` is what makes this loss usable on
          low-resolution auxiliary outputs.
        - VGG loss only computed if perceptual_weight > 0
    """

    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        ssim_weight: float = 0.2,
        perceptual_weight: float = 0.0,
        reduction: str = "sum_over_batch_size",
        name: str = "darkir_composite_loss",
        **kwargs
    ):
        super().__init__(name=name, reduction=reduction, **kwargs)
        self.charbonnier_weight = charbonnier_weight
        self.ssim_weight = ssim_weight
        self.perceptual_weight = perceptual_weight

        # Initialize component losses
        self.charb_loss = CharbonnierLoss(reduction="none")

        # Only create VGG loss if needed
        if perceptual_weight > 0:
            self.vgg_loss = VGGLoss(loss_weight=1.0, reduction="none")
        else:
            self.vgg_loss = None

    def call(
        self,
        y_true: keras.KerasTensor,
        y_pred: keras.KerasTensor
    ) -> keras.KerasTensor:
        """
        Compute composite loss.

        Args:
            y_true: Ground truth images
            y_pred: Predicted images

        Returns:
            Weighted sum of all loss components
        """
        # Pixel-level loss (Charbonnier) - returns (B,)
        loss = self.charbonnier_weight * self.charb_loss(y_true, y_pred)

        # Structural similarity loss (1 - SSIM)
        # Note: SSIM is not available in keras.ops, using TF backend.
        # DECISION plan-2026-08-14T233721-d4f9beb2/D-044: gated on the weight,
        # exactly as the perceptual term below already is. `tf.image.ssim`'s
        # 11x11 Gaussian window RAISES on any side shorter than 11 px, so an
        # ungated call made `ssim_weight=0.0` a term the caller could not
        # actually switch off: it still decided whether the loss was usable at
        # all. Do not "simplify" this back to an unconditional call — the
        # bottleneck deep-supervision head in `models/vision/image_restoration/darkir/` supervises maps
        # as small as 4x4.
        if self.ssim_weight > 0:
            ssim_val = tf.image.ssim(y_true, y_pred, max_val=1.0)
            loss = loss + self.ssim_weight * (1.0 - ssim_val)

        # Perceptual loss (optional) - returns (B,)
        if self.vgg_loss is not None:
            loss = loss + self.perceptual_weight * self.vgg_loss(y_true, y_pred)

        return loss

    def get_config(self) -> dict:
        """Return configuration for serialization."""
        config = super().get_config()
        config.update({
            "charbonnier_weight": self.charbonnier_weight,
            "ssim_weight": self.ssim_weight,
            "perceptual_weight": self.perceptual_weight
        })
        return config

# ---------------------------------------------------------------------