"""Segmentation Loss Functions Module.

This module implements various loss functions for semantic segmentation tasks,
based on the paper "Loss Functions in the Era of Semantic Segmentation: A Survey and Outlook".

The implementation includes pixel-level, region-level, boundary-level, and combination losses,
with proper type hints and error handling.

Key Features:
    - Type-safe implementations with proper error checking
    - Configurable parameters for each loss function
    - Comprehensive documentation and examples
    - Memory-efficient tensor operations

The core per-sample metric implementations live in ``segmentation_metrics.py``;
this module provides the ``LossConfig`` dataclass, the ``SegmentationLosses``
calculator class (which returns scalar batch means for SAM compatibility), and
the legacy ``create_loss_function`` factory (deprecated, use
``SegmentationWrapperLoss`` directly).
"""

import dataclasses
import keras
from dataclasses import dataclass
from typing import Optional, Any, Dict

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.keras_registration import register_dl_technique

# Import the per-sample backend; SegmentationLosses uses the *_scalar variants
# to preserve the historical scalar (batch-mean) behavior required by SAM.
from dl_techniques.losses.segmentation_metrics import (
    dice_scalar,
    tversky_scalar,
    focal_tversky_scalar,
    focal_scalar,
    cross_entropy_scalar,
    _prepare_probs,
    _log_probs_from_logits,
)

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.losses.segmentation_loss")
@dataclass
class LossConfig:
    """Configuration for loss function parameters.

    Args:
        num_classes: Number of segmentation classes
        smooth_factor: Smoothing factor to prevent division by zero
        focal_gamma: Focusing parameter for focal loss
        focal_alpha: Balancing parameter for focal loss
        tversky_alpha: False positive weight for Tversky loss
        tversky_beta: False negative weight for Tversky loss
        focal_tversky_gamma: Focal parameter for Focal Tversky loss
        combo_alpha: Weight for Dice component in Combo loss
        combo_beta: Weight for CE component in Combo loss
        boundary_theta: Distance threshold for boundary loss
        from_logits: Whether ``y_pred`` holds logits. Every loss then reads
            probabilities as a sigmoid of a one-channel map or a softmax over
            the channel axis; cross-entropy and focal read log-probabilities
            in log space, without the probability clip. Defaults to False
            (probabilities, the behaviour before this field existed).
    """
    num_classes: int
    smooth_factor: float = 1e-6
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7
    focal_tversky_gamma: float = 1.3
    combo_alpha: float = 0.5
    combo_beta: float = 0.5
    boundary_theta: float = 1.5
    from_logits: bool = False

    # ---------------------------------------------------------------------
    # Keras serialization hooks — keeps LossConfig usable as a serializable
    # field of SegmentationWrapperLoss. See plan_2026-05-10_17633038 / D-002.
    # ---------------------------------------------------------------------

    def get_config(self) -> Dict[str, Any]:
        """Return a JSON-friendly dict of all dataclass fields.

        Returns:
            Configuration dictionary with all dataclass field values.
        """
        return dataclasses.asdict(self)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "LossConfig":
        """Reconstruct a LossConfig from its serialized dict.

        Args:
            config: Configuration dictionary produced by `get_config`.

        Returns:
            A new LossConfig instance equivalent to the original.
        """
        return cls(**config)


class SegmentationLosses:
    """Implementation of various segmentation loss functions.

    This class provides implementations of multiple loss functions commonly used
    in semantic segmentation tasks, including Cross-Entropy, Dice, Focal,
    Tversky, and various combinations.

    Args:
        config: LossConfig instance containing loss function parameters

    Raises:
        ValueError: If invalid configuration parameters are provided

    Example:
        >>> config = LossConfig(num_classes=3, focal_gamma=2.0)
        >>> losses = SegmentationLosses(config)
        >>> dice_loss = losses.dice_loss(y_true, y_pred)
    """

    def __init__(self, config: LossConfig) -> None:
        """Initialize the SegmentationLosses class.

        Args:
            config: Configuration parameters for loss functions
        """
        self._validate_config(config)
        self.config = config
        logger.info(f"Initialized SegmentationLosses with {config.num_classes} classes")

    def _validate_config(self, config: LossConfig) -> None:
        """Validate the configuration parameters.

        Args:
            config: LossConfig instance to validate

        Raises:
            ValueError: If any parameter is invalid
        """
        if config.num_classes < 1:
            raise ValueError(f"num_classes must be positive, got {config.num_classes}")
        if config.smooth_factor <= 0:
            raise ValueError(f"smooth_factor must be positive, got {config.smooth_factor}")
        if config.focal_gamma < 0:
            raise ValueError(f"focal_gamma must be non-negative, got {config.focal_gamma}")
        if not 0 <= config.focal_alpha <= 1:
            raise ValueError(f"focal_alpha must be in [0, 1], got {config.focal_alpha}")
        if config.tversky_alpha < 0 or config.tversky_beta < 0:
            raise ValueError(f"Tversky parameters must be non-negative")
        if config.combo_alpha < 0 or config.combo_beta < 0:
            raise ValueError(f"Combo parameters must be non-negative")
        if not isinstance(config.from_logits, bool):
            raise ValueError(f"from_logits must be a bool, got {config.from_logits!r}")

    @staticmethod
    def _validate_inputs(
            y_true: Any,
            y_pred: Any,
            weights: Optional[Any] = None
    ) -> None:
        """Validate input tensors.

        Args:
            y_true: Ground truth tensor
            y_pred: Prediction tensor
            weights: Optional weight tensor

        Raises:
            ValueError: If inputs have invalid shapes or types
        """
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch: y_true shape {y_true.shape} != "
                f"y_pred shape {y_pred.shape}"
            )
        if weights is not None and weights.shape[-1] != y_true.shape[-1]:
            raise ValueError(
                f"Weight dimension mismatch: weights shape {weights.shape} != "
                f"num_classes {y_true.shape[-1]}"
            )

    def cross_entropy_loss(
            self,
            y_true: Any,
            y_pred: Any,
            weights: Optional[Any] = None
    ) -> Any:
        """Implement weighted cross-entropy loss.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)
            weights: Optional class weights (num_classes,)

        Returns:
            Weighted cross-entropy loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        self._validate_inputs(y_true, y_pred, weights)
        return cross_entropy_scalar(y_true, y_pred, weights, from_logits=self.config.from_logits)

    def dice_loss(
            self,
            y_true: Any,
            y_pred: Any
    ) -> Any:
        """Implement Dice loss.

        The Dice loss is based on the Dice coefficient, which measures the overlap
        between predicted and ground truth segmentations.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)

        Returns:
            Dice loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        self._validate_inputs(y_true, y_pred)
        return dice_scalar(
            y_true, y_pred, from_logits=self.config.from_logits, smooth=self.config.smooth_factor)

    def focal_loss(
            self,
            y_true: Any,
            y_pred: Any
    ) -> Any:
        """Implement Focal loss (single-sided, SAM-compatible version).

        This is the legacy single-sided focal loss that only computes the
        positive class term: -alpha * (1-p)^gamma * log(p). It ignores the
        negative class term -(1-alpha) * p^gamma * log(1-p).

        This version is kept for SAM 1 compatibility (SAMMaskLoss uses it).
        For Lin et al.'s multi-class focal loss with no ``alpha`` (``gamma = 0`` is
        the cross-entropy) use ``segmentation_metrics.focal_per_sample`` or the
        sparse-target ``SparseFocalLoss``.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)

        Returns:
            Focal loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        self._validate_inputs(y_true, y_pred)
        y_true = keras.ops.cast(y_true, "float32")

        if self.config.from_logits:
            log_p = _log_probs_from_logits(y_pred)
            y_pred = keras.ops.exp(log_p)
        else:
            epsilon = 1e-7
            y_pred = keras.ops.clip(y_pred, epsilon, 1.0 - epsilon)
            log_p = keras.ops.log(y_pred)

        cross_entropy = -y_true * log_p
        focal_factor = keras.ops.power(1.0 - y_pred, self.config.focal_gamma)

        focal_ce = self.config.focal_alpha * focal_factor * cross_entropy
        return keras.ops.mean(keras.ops.sum(focal_ce, axis=-1))

    def tversky_loss(
            self,
            y_true: Any,
            y_pred: Any
    ) -> Any:
        """Implement Tversky loss.

        Tversky loss is a generalization of Dice loss that allows for different
        weighting of false positives and false negatives.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)

        Returns:
            Tversky loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        self._validate_inputs(y_true, y_pred)
        return tversky_scalar(
            y_true, y_pred,
            alpha=self.config.tversky_alpha,
            beta=self.config.tversky_beta,
            from_logits=self.config.from_logits,
            smooth=self.config.smooth_factor,
        )

    def focal_tversky_loss(
            self,
            y_true: Any,
            y_pred: Any
    ) -> Any:
        """Implement Focal Tversky loss.

        Combines the benefits of both Focal loss and Tversky loss by applying
        the focal mechanism to the Tversky index.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)

        Returns:
            Focal Tversky loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        # DECISION plan-2026-11-11T131349-13b28b37/D-029: this was the only one
        # of the nine losses with no shape check; (2,8,8,3) vs (2,8,8,1)
        # returned a number instead of raising.
        self._validate_inputs(y_true, y_pred)
        return focal_tversky_scalar(
            y_true, y_pred,
            alpha=self.config.tversky_alpha,
            beta=self.config.tversky_beta,
            gamma=self.config.focal_tversky_gamma,
            from_logits=self.config.from_logits,
            smooth=self.config.smooth_factor,
        )

    def lovasz_softmax_loss(
            self,
            y_true: Any,
            y_pred: Any
    ) -> Any:
        """Implement Lovász-Softmax loss.

        The Lovász-Softmax loss is based on the Lovász extension of submodular
        losses for multi-class segmentation.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)

        Returns:
            Lovász-Softmax loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        self._validate_inputs(y_true, y_pred)

        def lovasz_grad(gt_sorted: Any) -> Any:
            """Compute Lovász gradient.

            Args:
                gt_sorted: Sorted ground truth values

            Returns:
                Lovász gradient tensor
            """
            gts = keras.ops.sum(gt_sorted)
            intersection = gts - keras.ops.cumsum(gt_sorted, axis=0)
            union = gts + keras.ops.cumsum(1.0 - gt_sorted, axis=0)
            jaccard = 1.0 - intersection / (union + self.config.smooth_factor)

            # Compute differences for gradient
            jaccard_diff = keras.ops.concatenate([
                jaccard[0:1],
                jaccard[1:] - jaccard[:-1]
            ], axis=0)
            return jaccard_diff

        y_true = keras.ops.cast(y_true, "float32")
        y_pred = _prepare_probs(y_pred, self.config.from_logits)
        losses = []

        for c in range(self.config.num_classes):
            target_c = y_true[..., c]
            pred_c = y_pred[..., c]

            # Flatten tensors for sorting
            target_flat = keras.ops.reshape(target_c, [-1])
            pred_flat = keras.ops.reshape(pred_c, [-1])

            # Compute per-pixel errors and sort by descending error
            # (following Berman et al. "The Lovász-Softmax loss")
            errors = keras.ops.abs(target_flat - pred_flat)
            sorted_indices = keras.ops.argsort(-errors)
            errors_sorted = keras.ops.take(errors, sorted_indices)
            target_sorted = keras.ops.take(target_flat, sorted_indices)

            grad = lovasz_grad(target_sorted)
            loss_c = keras.ops.sum(errors_sorted * grad)
            losses.append(loss_c)

        return keras.ops.mean(keras.ops.stack(losses))

    def combo_loss(
            self,
            y_true: Any,
            y_pred: Any
    ) -> Any:
        """Implement Combo loss (combination of Dice and Cross-Entropy).

        Combo loss combines the benefits of both Dice loss and Cross-Entropy loss
        for better segmentation performance.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)

        Returns:
            Combo loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        dice = self.dice_loss(y_true, y_pred)
        ce = self.cross_entropy_loss(y_true, y_pred)
        return (
                self.config.combo_alpha * dice +
                self.config.combo_beta * ce
        )

    def boundary_loss(
            self,
            y_true: Any,
            y_pred: Any
    ) -> Any:
        """Implement a boundary-weighted squared error (a heuristic).

        This is NOT the Boundary loss of Kervadec et al. (2019), which integrates
        the prediction against a signed distance map of the ground truth. Here
        the weight map is the central-difference gradient magnitude of the mask
        (zero-padded, so the image border counts as an edge), and the loss is
        ``mean(boundary_map * (1 - y_pred)^2)``. Measured on a 2-class 16x16
        square: perfect 0.0805, shifted 5 px 0.1014, inverted 0.1607, all-zeros
        0.2413, and an all-ones prediction in every channel 0.0000, so it does
        not rank every wrong mask above the right one.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)

        Returns:
            Boundary loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        self._validate_inputs(y_true, y_pred)
        y_true = keras.ops.cast(y_true, "float32")

        # Compute boundary map using gradient magnitude
        # This is a simplified version using difference operations instead of convolution
        def compute_boundary_map(mask: Any) -> Any:
            """Compute boundary map using difference-based edge detection.

            Args:
                mask: Input mask tensor

            Returns:
                Boundary map tensor
            """
            # Use simple differences to approximate gradients
            # Pad the tensor to handle boundaries
            padded_mask = keras.ops.pad(mask, [[0, 0], [1, 1], [1, 1], [0, 0]], mode='constant')

            # Compute gradients using differences
            grad_x = padded_mask[:, 1:-1, 2:, :] - padded_mask[:, 1:-1, :-2, :]
            grad_y = padded_mask[:, 2:, 1:-1, :] - padded_mask[:, :-2, 1:-1, :]

            # Compute gradient magnitude
            magnitude = keras.ops.sqrt(grad_x**2 + grad_y**2 + self.config.smooth_factor)

            return magnitude

        boundary_map = compute_boundary_map(y_true)
        y_pred = _prepare_probs(y_pred, self.config.from_logits)

        # Normalize boundary map
        boundary_map = keras.ops.clip(boundary_map, 0, self.config.boundary_theta)
        boundary_map = boundary_map / self.config.boundary_theta

        boundary_loss = keras.ops.mean(boundary_map * keras.ops.square(1 - y_pred))
        return boundary_loss

    def hausdorff_distance_loss(
            self,
            y_true: Any,
            y_pred: Any
    ) -> Any:
        """Implement a Hausdorff-style heuristic (NOT a Hausdorff distance).

        Three max-pool dilations stand in for a distance transform; the result
        is the batch mean of the larger of two dilated-mask maxima. Measured on
        a 2-class 16x16 square, the value is 1.0 for a perfect, a shifted and
        an inverted prediction (it saturates whenever any mass lies inside the
        3-step dilation) and 0.0 for an all-zeros prediction, so it is
        minimized by an EMPTY mask.

        Args:
            y_true: Ground truth labels (batch_size, height, width, num_classes)
            y_pred: Predicted probabilities, or logits when ``config.from_logits``
                (batch_size, height, width, num_classes)

        Returns:
            Approximated Hausdorff Distance loss tensor

        Raises:
            ValueError: If input tensors have invalid shapes
        """
        # DECISION plan-2026-11-11T131349-13b28b37/D-014
        # Do NOT offer this as a training objective and do NOT "fix" it with more
        # dilation iterations: a real version needs a signed-distance map
        # (precomputed in the data pipeline, or a ``py_function``), which is a
        # separate design. the api's ``loss_args.name`` does not list it.
        self._validate_inputs(y_true, y_pred)
        y_true = keras.ops.cast(y_true, "float32")

        # Simplified distance approximation using difference operations
        def approximate_distance_transform(mask: Any) -> Any:
            """Approximate distance transform using morphological operations.

            Args:
                mask: Input mask tensor

            Returns:
                Approximated distance transform
            """
            # Use iterative dilation approximation with difference operations
            result = mask
            for iteration in range(3):  # Apply multiple iterations for distance approximation
                # Pad tensor for boundary handling
                padded = keras.ops.pad(result, [[0, 0], [1, 1], [1, 1], [0, 0]], mode='constant')

                # Approximate dilation using maximum of neighboring pixels
                dilated = keras.ops.maximum(
                    keras.ops.maximum(
                        keras.ops.maximum(padded[:, :-2, 1:-1, :], padded[:, 2:, 1:-1, :]),
                        keras.ops.maximum(padded[:, 1:-1, :-2, :], padded[:, 1:-1, 2:, :])
                    ),
                    result
                )
                result = dilated

            return result

        y_pred = _prepare_probs(y_pred, self.config.from_logits)
        dt_true = approximate_distance_transform(y_true)
        dt_pred = approximate_distance_transform(y_pred)

        # Compute approximate Hausdorff distances
        hd_true_pred = keras.ops.max(dt_true * y_pred, axis=[1, 2])
        hd_pred_true = keras.ops.max(dt_pred * y_true, axis=[1, 2])

        # Symmetric Hausdorff distance
        hd = keras.ops.maximum(hd_true_pred, hd_pred_true)
        return keras.ops.mean(hd)


def create_loss_function(
        loss_name: str,
        config: Optional[LossConfig] = None
) -> keras.losses.Loss:
    """Create a Keras loss function from the specified loss.

    .. deprecated:: 2026
        Use :class:`dl_techniques.losses.SegmentationWrapperLoss` directly
        or :func:`dl_techniques.losses.create_segmentation_wrapper_loss`
        instead. This factory is a backward-compat shim and will be removed
        in a future release.

    Args:
        loss_name: Name of the loss function to create. Available options:
            'cross_entropy', 'dice', 'focal', 'tversky', 'focal_tversky',
            'lovasz', 'combo', 'boundary', 'hausdorff'
        config: Optional LossConfig instance for loss parameters

    Returns:
        Keras loss function ready to use in model compilation

    Raises:
        ValueError: If loss_name is not recognized

    Example:
        >>> config = LossConfig(num_classes=3, focal_gamma=2.0)
        >>> loss_fn = create_loss_function('focal', config)
        >>> model.compile(optimizer='adam', loss=loss_fn)
    """
    # DEPRECATED: this factory delegates to SegmentationWrapperLoss.
    # Use SegmentationWrapperLoss or create_segmentation_wrapper_loss directly.
    import warnings
    warnings.warn(
        "create_loss_function is deprecated; use SegmentationWrapperLoss "
        "or create_segmentation_wrapper_loss directly",
        DeprecationWarning,
        stacklevel=2,
    )

    # DECISION plan_2026-05-10_17633038/D-002 — this factory now delegates to
    # `SegmentationWrapperLoss` (defined in `segmentation_wrapper_loss.py`).
    # Validation + ValueError on unknown `loss_name` lives there as the single
    # source of truth, so this function stays a thin backward-compat shim.
    # Local import avoids any future top-level import cycle.
    from dl_techniques.losses.segmentation_wrapper_loss import SegmentationWrapperLoss

    if config is None:
        config = LossConfig(num_classes=1)  # Default single-class config
        logger.info("Using default LossConfig with single class")

    logger.info(f"Created {loss_name} loss function")
    return SegmentationWrapperLoss(loss_name, config)

# ---------------------------------------------------------------------
