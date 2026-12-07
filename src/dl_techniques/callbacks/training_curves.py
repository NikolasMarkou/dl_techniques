"""Training curves callback — save per-epoch metric curves as PNGs.

After every ``frequency`` epochs, scans ``logs`` (the dict Keras passes into
:meth:`on_epoch_end`) across the full training history, groups metrics into
- total / task losses,
- classification metrics,
- segmentation metrics,
- detection metrics,
- depth metrics,
- anything else,

and writes one PNG per group to ``{output_dir}/{prefix}{group}.png`` (``prefix``
is the ``file_prefix`` argument, empty by default).  Files are overwritten each
time so the latest snapshot is always at a stable path (e.g. ``loss.png``,
``classification.png`` directly under ``output_dir``).

A log value that is not a scalar (an array, a string, ``None``) is skipped, with
one warning per key per run; the scalar keys of the same epoch are still plotted.

Model-agnostic — reacts only to the keys present in ``logs`` and their
``val_`` counterparts.  Safe to use alongside ``CSVLogger`` — both observe
the same dict.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import keras

# ------------------------------------------------------------------------------
# local imports
# ------------------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.matplotlib_backend import import_pyplot

# ------------------------------------------------------------------------------

def _group_metrics(keys: List[str], include_val_only: bool = False) -> Dict[str, List[str]]:
    """Bucket metric keys into semantic groups based on name prefixes.

    Keys with a ``val_`` twin are detected automatically and plotted together.

    :param keys: every key the history holds, train and ``val_``.
    :param include_val_only: when true, a ``val_X`` key whose train twin ``X`` is not in ``keys`` (a metric
        only the validation pass computes, such as ``val_map50``) is bucketed under the name ``X``, so its
        curve is drawn. False (the default) leaves such a key undrawn: the grouping every existing caller
        reads is unchanged.
    :return: the non-empty groups, each a list of the TRAIN-side names (``X``); the plot adds ``val_X``.
    """
    train_keys = [k for k in keys if not k.startswith("val_") and k != "epoch"]
    if include_val_only:
        present = set(train_keys)
        train_keys += sorted(
            {k[4:] for k in keys if k.startswith("val_") and k != "val_epoch"} - present
        )
    groups: Dict[str, List[str]] = {
        "loss": [],
        "classification": [],
        "segmentation": [],
        "detection": [],
        "depth": [],
        "other": [],
    }
    for k in train_keys:
        if k == "loss" or k.endswith("_loss"):
            # total / per-task loss → "loss" group, except per-head metric-style
            # suffixes keep with their head.
            if "classification" in k:
                groups["classification"].append(k)
            elif "segmentation" in k:
                groups["segmentation"].append(k)
            elif "detection" in k:
                groups["detection"].append(k)
            elif "depth" in k:
                groups["depth"].append(k)
            else:
                groups["loss"].append(k)
        elif "segmentation" in k or "pix_acc" in k:
            groups["segmentation"].append(k)
        elif "classification" in k or any(
            tok in k for tok in ("accuracy", "acc", "top_k", "perplexity", "macro_f1", "auc", "brier", "precision", "recall")
        ):
            groups["classification"].append(k)
        elif "detection" in k or k in ("map50", "map5095"):
            groups["detection"].append(k)
        elif any(tok in k for tok in ("abs_rel", "sq_rel", "rmse", "delta_")):
            groups["depth"].append(k)
        else:
            groups["other"].append(k)

    return {name: cols for name, cols in groups.items() if cols}


class TrainingCurvesCallback(keras.callbacks.Callback):
    """Save metric/loss curves as PNGs every ``frequency`` epochs.

    :param output_dir: Directory to write PNGs into.  Created if missing.
    :param frequency: Save every N epochs.  Defaults to 1.  Must be >= 1.
    :param file_prefix: PNG filename prefix (useful when running multiple
        concurrent callbacks).  Defaults to empty string.
    :param include_val_only: Also draw a ``val_X`` key that has no train twin ``X`` (``val_map50``, a metric
        computed only on the validation pass), grouped by the name ``X``.  Defaults to ``False``, which
        keeps the grouping of :func:`_group_metrics` exactly as it was.
    :param draw_at_end: Also draw once in ``on_train_end`` when the last completed epoch is not the one
        the PNGs on disk show (an early stop, or a run whose length is off the cadence), so the files always
        show the final state.  Defaults to ``False`` (draw on the cadence only, as before).
    :param initial_rows: ``(epoch_index, logs)`` pairs of the epochs a resumed run already finished (zero-based
        epoch, as ``train.common.resume_state.ResumePoint.rows``).  The curves start from them instead of from
        nothing.  Defaults to ``None`` (a fresh run).

    Emits one PNG per non-empty metric group:
      - ``loss.png`` — total & un-grouped losses
      - ``classification.png`` — classification head losses + metrics
      - ``segmentation.png`` — segmentation head losses + metrics
      - ``detection.png`` — detection head losses + ``map50`` / ``map5095``
      - ``depth.png`` — depth-specific metrics
      - ``other.png`` — anything else

    :raises ValueError: If ``frequency`` is below 1, naming the value.
    """

    def __init__(
        self,
        output_dir: str,
        frequency: int = 1,
        file_prefix: str = "",
        include_val_only: bool = False,
        draw_at_end: bool = False,
        initial_rows: Optional[Sequence[Tuple[int, Mapping[str, float]]]] = None,
    ) -> None:
        super().__init__()
        if frequency < 1:
            raise ValueError(f"frequency must be >= 1, got {frequency}")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frequency = int(frequency)
        self.file_prefix = file_prefix
        self.include_val_only = bool(include_val_only)
        self.draw_at_end = bool(draw_at_end)
        self._drawn_epochs = 0
        self._initial_rows = tuple((int(e), dict(r)) for e, r in (initial_rows or ()))
        # Accumulated per-epoch history.  Keras doesn't hand us the full
        # history via logs; we build it up ourselves.
        self._history: List[Dict[str, float]] = []
        self._epochs: List[int] = []
        self._skipped_keys: Set[str] = set()
        logger.info(
            f"TrainingCurvesCallback: every {frequency} epochs → {self.output_dir}"
        )

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Start the curves over for this run."""
        # DECISION plan-2026-11-11T131349-13b28b37/D-021: reset per run. Do not
        # keep appending across fits: a second run then plots at epochs
        # [1, 2, 1, 2] as one curve. Pinned by test_state_resets_between_fits.py.
        self._history = [dict(row) for _, row in self._initial_rows]
        self._epochs = [epoch + 1 for epoch, _ in self._initial_rows]
        self._skipped_keys = set()
        self._drawn_epochs = 0

    def on_epoch_end(
        self, epoch: int, logs: Optional[Dict[str, Any]] = None
    ) -> None:
        if logs is None:
            return
        # Snapshot (shallow) so later mutations by other callbacks don't
        # retroactively affect our history.
        row: Dict[str, float] = {}
        for key, value in logs.items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                # Not a scalar: skip the key, never raise out of ``fit``.
                if key not in self._skipped_keys:
                    self._skipped_keys.add(key)
                    logger.warning(
                        f"TrainingCurvesCallback: log key {key!r} holds a "
                        f"{type(value).__name__}, not a scalar; it is not plotted"
                    )
        self._history.append(row)
        self._epochs.append(epoch + 1)  # 1-indexed for display

        if (epoch + 1) % self.frequency != 0:
            return
        self._draw()

    def on_train_end(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Draw the final state when asked to and the last epoch is not already on disk."""
        if self.draw_at_end and len(self._history) != self._drawn_epochs:
            self._draw()

    def _draw(self) -> None:
        """Write the PNGs from the history so far; a failure is logged, never raised."""
        try:
            self._save_groups()
            self._drawn_epochs = len(self._history)
        except Exception as e:
            # Never crash training because of a visualization failure.
            logger.warning(f"TrainingCurvesCallback plot failed: {e}")
        finally:
            gc.collect()

    def _save_groups(self) -> None:
        plt = import_pyplot()
        # All keys ever seen (train and val) across history.
        all_keys = sorted({k for row in self._history for k in row.keys()})
        groups = _group_metrics(all_keys, self.include_val_only)

        for group_name, columns in groups.items():
            self._plot_group(plt, group_name, columns)

    def _plot_group(self, plt, group_name: str, columns: List[str]) -> None:
        if not columns:
            return
        ncols = min(3, len(columns))
        nrows = (len(columns) + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False
        )
        try:
            for idx, col in enumerate(columns):
                r, c = divmod(idx, ncols)
                ax = axes[r][c]
                train_y = [row.get(col) for row in self._history]
                val_col = f"val_{col}"
                val_y = [row.get(val_col) for row in self._history]

                xs = self._epochs
                # Mask None values so matplotlib doesn't crash.
                tx, ty = zip(*[(x, y) for x, y in zip(xs, train_y) if y is not None]) if any(
                    v is not None for v in train_y
                ) else ([], [])
                vx, vy = zip(*[(x, y) for x, y in zip(xs, val_y) if y is not None]) if any(
                    v is not None for v in val_y
                ) else ([], [])

                color = f"C{idx}"
                # A one-point series (the first epoch) is a line of no length: give it a marker.
                if tx:
                    ax.plot(tx, ty, "-", color=color, label="train", linewidth=1.8,
                            marker="o" if len(tx) == 1 else None)
                if vx:
                    ax.plot(vx, vy, "--", color=color, label="val", linewidth=1.8, alpha=0.85,
                            marker="o" if len(vx) == 1 else None)

                ax.set_xlabel("epoch")
                ax.set_ylabel(col)
                ax.set_title(col, fontsize=10)
                ax.grid(True, alpha=0.3)
                if tx or vx:
                    ax.legend(fontsize=8)
            # hide unused subplots
            for idx in range(len(columns), nrows * ncols):
                r, c = divmod(idx, ncols)
                axes[r][c].axis("off")

            fig.suptitle(
                f"{group_name.capitalize()} curves (epoch {self._epochs[-1]})",
                fontsize=12,
            )
            fig.tight_layout()
            path = self.output_dir / f"{self.file_prefix}{group_name}.png"
            fig.savefig(path, dpi=100)
        finally:
            plt.close(fig)
        logger.info(f"Saved {group_name} curves → {path}")

# ------------------------------------------------------------------------------

