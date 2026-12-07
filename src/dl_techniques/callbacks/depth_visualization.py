"""
Depth estimation visualization callbacks.

Keras callbacks for monitoring monocular depth estimation training:

- :class:`DepthPredictionGridCallback` — saves RGB | GT depth | predicted
  depth comparison grids at regular intervals.
- :class:`DepthMetricsCurveCallback` — plots training/validation metric
  curves (loss, AbsRel, delta accuracy) during training.

Both callbacks write PNG images to a configurable output directory and
are model-agnostic — they work with any depth estimator that takes an
RGB tensor and outputs a single-channel depth map.
"""

import gc
from pathlib import Path
from typing import Any, Dict, List, Optional

import keras
import numpy as np

# ------------------------------------------------------------------------------
# local imports
# ------------------------------------------------------------------------------

from dl_techniques.metrics.depth_metrics import align_scale_and_shift
from dl_techniques.utils.logger import logger
# Lazy-import matplotlib to avoid import-time side effects; the shared importer
# defaults the backend to Agg when MPLBACKEND is unset, and respects MPLBACKEND
# when the caller set one.
from dl_techniques.utils.matplotlib_backend import import_pyplot

# ------------------------------------------------------------------------------

class DepthPredictionGridCallback(keras.callbacks.Callback):
    """Save RGB | GT depth | predicted depth comparison grids.

    At the end of every *frequency* epochs, runs the model on a fixed
    set of validation samples and saves a 3-row comparison grid:

    - Row 1: RGB input (de-normalized to ``[0, 1]``)
    - Row 2: Ground-truth depth (invalid pixels shown in gray)
    - Row 3: Predicted depth, after per-image least-squares scale-and-shift
      alignment to the ground truth (``align_scale_and_shift``)

    Rows 2 and 3 share one colour range per sample, the ground truth's valid
    range, so they are comparable whatever unit the target is in. The aligned
    prediction is what a relative-depth model (one trained with a
    scale-and-shift-invariant loss) can be judged by; for a model whose output
    is already in the target's units the alignment is close to the identity.

    The callback is model-agnostic — it calls ``self.model(rgb)`` and
    expects a single-channel depth output.

    The arrays are cut to their first ``max_samples`` at construction, so the
    forward pass, the alignment and the logged MSE run on the plotted samples
    only, not on the whole validation set.

    Args:
        val_rgb: Validation RGB tensor ``(N, H, W, 3)``, the model's input; shown
            in row 1 as ``[-1, 1]`` unless ``display_rgb`` is given. Only the
            first ``max_samples`` are kept.
        val_depth: Validation target tensor ``(N, H, W, 1)``, any range.
        val_mask: Validation mask tensor ``(N, H, W, 1)`` with 1=valid.
        output_dir: Directory for saving grid PNGs.
        frequency: Save every *frequency* epochs.  Defaults to 5.  Must be
            >= 1, otherwise ``ValueError`` is raised.
        max_samples: Maximum number of samples in the grid.
            Defaults to 8.
        title: Title prefix for the grid.  Defaults to
            ``"Depth Estimation"``.
        display_rgb: The same images in ``[-1, 1]`` for row 1, when
            ``val_rgb`` is the model's input in another convention (e.g.
            ImageNet-standardized). ``None`` shows ``val_rgb``.
    """

    def __init__(
        self,
        val_rgb: Any,
        val_depth: Any,
        val_mask: Any,
        output_dir: str,
        frequency: int = 5,
        max_samples: int = 8,
        title: str = "Depth Estimation",
        display_rgb: Optional[Any] = None,
    ) -> None:
        super().__init__()
        if frequency < 1:
            raise ValueError(f"frequency must be >= 1, got {frequency}")
        # DECISION plan-2026-11-11T131349-13b28b37/D-020: cache only the plotted
        # samples. Slicing at plot time (the old shape) ran the model, the
        # scale-and-shift alignment and the MSE on the whole validation set.
        self.val_rgb = None if val_rgb is None else val_rgb[:max_samples]
        self.display_rgb = None if display_rgb is None else display_rgb[:max_samples]
        self.val_depth = val_depth[:max_samples]
        self.val_mask = val_mask[:max_samples]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frequency = frequency
        self.max_samples = max_samples
        self.title = title

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        if (epoch + 1) % self.frequency != 0:
            return
        if self.val_rgb is None:
            return

        try:
            pred_depth = self.model(self.val_rgb, training=False)

            # Deep supervision: use primary (full-res) output only
            if isinstance(pred_depth, (list, tuple)):
                pred_depth = pred_depth[0]
            elif isinstance(pred_depth, dict):
                # A multi-head model returns a dict keyed by head name; the
                # primary head is the one without an ``_aux_`` suffix.  Prefer an explicit
                # ``depth`` key if present.
                if "depth" in pred_depth:
                    pred_depth = pred_depth["depth"]
                else:
                    primary = [k for k in pred_depth if "_aux_" not in k]
                    if primary:
                        pred_depth = pred_depth[primary[0]]
                    else:
                        logger.warning(
                            "DepthPredictionGridCallback: no primary depth head found "
                            f"in output dict (keys: {list(pred_depth.keys())}); skipping."
                        )
                        return

            pred_depth = align_scale_and_shift(
                pred_depth, self.val_depth, self.val_mask)

            # Log masked MSE (of the aligned prediction) for quick monitoring
            valid_count = float(keras.ops.sum(self.val_mask))
            if valid_count > 0.0:
                masked_mse = (
                    keras.ops.sum(
                        keras.ops.square(pred_depth - self.val_depth) * self.val_mask
                    ) / valid_count
                )
                logger.info(
                    f"Epoch {epoch + 1} depth monitor — "
                    f"aligned masked MSE: {float(masked_mse):.6f}"
                )

            self._save_grid(epoch + 1, pred_depth)

            del pred_depth
            gc.collect()
        except Exception as e:
            logger.warning(
                f"Depth grid callback error at epoch {epoch + 1}: {e}"
            )

    def _save_grid(
        self,
        epoch: int,
        pred_depth: Any,
    ) -> None:
        """Render and save a 3-row comparison grid."""
        plt = import_pyplot()
        fig = None
        try:
            n = min(self.max_samples, self.val_rgb.shape[0])
            fig, axes = plt.subplots(3, n, figsize=(2.5 * n, 7.5))
            fig.suptitle(
                f"{self.title} — Epoch {epoch}",
                fontsize=16, y=0.98,
            )

            # Handle single-sample edge case (axes shape differs)
            if n == 1:
                axes = axes[:, np.newaxis]

            rgb_np = np.array(self.val_rgb if self.display_rgb is None else self.display_rgb)
            gt_np = np.array(self.val_depth)
            mask_np = np.array(self.val_mask)
            pred_np = np.array(pred_depth)

            for i in range(n):
                # RGB: [-1, 1] → [0, 1]
                rgb_img = np.clip((rgb_np[i] + 1.0) / 2.0, 0, 1)

                # GT and aligned prediction on the GT's valid range → [0, 1];
                # invalid GT pixels in gray.
                gt = gt_np[i].squeeze(-1)
                m = mask_np[i].squeeze(-1)
                lo, hi = (
                    (float(gt[m > 0].min()), float(gt[m > 0].max()))
                    if np.any(m > 0) else (0.0, 1.0)
                )
                span = max(hi - lo, 1e-12)
                gt_vis = np.where(m > 0, np.clip((gt - lo) / span, 0, 1), 0.5)
                pred = pred_np[i].squeeze(-1)
                pred_vis = np.clip((pred - lo) / span, 0, 1)

                labels = ["RGB", "GT Depth", "Predicted"]
                images = [rgb_img, gt_vis, pred_vis]
                cmaps = [None, "viridis", "viridis"]

                for row, (img, cmap) in enumerate(zip(images, cmaps)):
                    axes[row, i].imshow(img, cmap=cmap, vmin=0, vmax=1)
                    if i == 0:
                        axes[row, i].set_ylabel(
                            labels[row], fontsize=12, rotation=0,
                            ha="right", va="center",
                        )
                    axes[row, i].axis("off")

            plt.tight_layout()
            plt.subplots_adjust(top=0.92, left=0.10)
            path = self.output_dir / f"epoch_{epoch:03d}_depth.png"
            plt.savefig(str(path), dpi=150, bbox_inches="tight")
        except Exception as e:
            logger.warning(f"Failed to save depth grid: {e}")
        finally:
            if fig is not None:
                try:
                    plt.close(fig)
                except Exception:
                    pass
            gc.collect()

# ------------------------------------------------------------------------------

class DepthMetricsCurveCallback(keras.callbacks.Callback):
    """Plot training/validation metric curves during training.

    Collects specified metric values from the Keras ``logs`` dict at the
    end of each epoch and periodically saves a multi-panel plot showing
    the evolution of each metric over training.

    Args:
        output_dir: Directory for saving curve PNGs.
        train_metrics: List of training metric keys to track
            (e.g. ``["loss", "abs_rel", "delta_1.25"]``).
        val_metrics: List of validation metric keys to track
            (e.g. ``["val_loss", "val_abs_rel", "val_delta_1.25"]``).
            If ``None``, auto-generated by prepending ``"val_"`` to
            each training metric.

    Each value is plotted at the epoch it was logged at: a validation metric
    that Keras logged only after epochs 2, 4, 6 is drawn at x = 2, 4, 6. The
    history is emptied when a ``fit`` begins.
        frequency: Save plots every *frequency* epochs.  Defaults to 5.  Must
            be >= 1, otherwise ``ValueError`` is raised.
    """

    def __init__(
        self,
        output_dir: str,
        train_metrics: Optional[List[str]] = None,
        val_metrics: Optional[List[str]] = None,
        frequency: int = 5,
    ) -> None:
        super().__init__()
        if frequency < 1:
            raise ValueError(f"frequency must be >= 1, got {frequency}")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frequency = frequency

        if train_metrics is None:
            train_metrics = ["loss", "abs_rel", "delta_1.25"]
        if val_metrics is None:
            val_metrics = [f"val_{m}" for m in train_metrics]

        self.train_keys = list(train_metrics)
        self.val_keys = list(val_metrics)
        self._reset_history()

    def _reset_history(self) -> None:
        """Empty ``history`` and its parallel ``epochs`` (1-based epoch of each value)."""
        keys = self.train_keys + self.val_keys
        self.history: Dict[str, List[float]] = {k: [] for k in keys}
        self.epochs: Dict[str, List[int]] = {k: [] for k in keys}

    def on_train_begin(self, logs: Optional[Dict] = None) -> None:
        self._reset_history()

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        if logs is None:
            logs = {}

        for key in self.history:
            if key in logs:
                self.history[key].append(float(logs[key]))
                self.epochs[key].append(epoch + 1)

        if (epoch + 1) % self.frequency == 0:
            self._create_plots(epoch + 1)

    def _create_plots(self, epoch: int) -> None:
        """Render metric curves as a multi-panel figure."""
        plt = import_pyplot()
        fig = None
        try:
            # Pair train/val metrics for plotting
            pairs = list(zip(self.train_keys, self.val_keys))
            n_panels = len(pairs)
            if n_panels == 0:
                return

            fig, axes = plt.subplots(
                1, n_panels, figsize=(5 * n_panels, 4), squeeze=False,
            )

            for idx, (train_key, val_key) in enumerate(pairs):
                ax = axes[0, idx]
                train_vals = self.history.get(train_key, [])
                val_vals = self.history.get(val_key, [])

                # DECISION plan-2026-11-11T131349-13b28b37/D-020: x is the epoch
                # each value was logged at. Do not plot against range(1, n + 1):
                # a metric logged every second epoch would be drawn at 1, 2, 3.
                if train_vals:
                    ax.plot(self.epochs[train_key], train_vals, label="train")
                if val_vals:
                    ax.plot(self.epochs[val_key], val_vals, label="val")

                ax.set_title(train_key)
                ax.set_xlabel("Epoch")
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)

            fig.suptitle(f"Training Metrics — Epoch {epoch}", fontsize=14)
            plt.tight_layout()
            path = self.output_dir / f"epoch_{epoch:03d}_metrics.png"
            plt.savefig(str(path), dpi=100, bbox_inches="tight")
        except Exception as e:
            logger.warning(f"Failed to create metric curve plots: {e}")
        finally:
            if fig is not None:
                try:
                    plt.close(fig)
                except Exception:
                    pass
            gc.collect()

# ------------------------------------------------------------------------------

