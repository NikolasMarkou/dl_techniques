"""
Training and Performance Visualization Templates
=================================================

Ready-made templates for visualizing training dynamics, model performance,
and experiment comparisons.
"""

import dataclasses
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional, Any, Union, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .core import (
    VisualizationPlugin,
    CompositeVisualization,
    PlotConfig,
    VisualizationContext,
    legend_if_labelled,
)

# ---------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------

@dataclass
class TrainingHistory:
    """Container for training history data.

    ``grad_norms`` is one global gradient norm per epoch (a flat list), the shape
    ``ConvergenceAnalysis`` plots.
    """

    epochs: List[int]
    train_loss: List[float]
    val_loss: Optional[List[float]] = None
    train_metrics: Optional[Dict[str, List[float]]] = None
    val_metrics: Optional[Dict[str, List[float]]] = None
    grad_norms: Optional[List[float]] = None

    def __post_init__(self):
        if self.train_metrics is None:
            self.train_metrics = {}
        if self.val_metrics is None:
            self.val_metrics = {}
        if self.grad_norms is None:
            self.grad_norms = []


@dataclass
class ModelComparison:
    """Container for comparing multiple models.

    ``lower_is_better`` names the metrics where a smaller value wins. ``None``
    infers it from the metric name (loss, error, latency, ...).
    """

    model_names: List[str]
    metrics: Dict[str, Dict[str, float]]  # model_name -> metric_name -> value
    histories: Optional[Dict[str, TrainingHistory]] = None
    predictions: Optional[Dict[str, np.ndarray]] = None
    lower_is_better: Optional[List[str]] = None


# ---------------------------------------------------------------------
# Input normalisation helpers
# ---------------------------------------------------------------------

_LOWER_IS_BETTER_TOKENS = (
    "loss", "error", "err", "mse", "mae", "rmse", "mape", "latency",
    "time", "params", "flops", "size", "memory", "cost",
)

_HISTORY_FIELDS = {f.name for f in dataclasses.fields(TrainingHistory)}


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.number)) and not isinstance(x, bool)


def _is_history_dict(data: Any) -> bool:
    """A single history as a plain dict (the callback shape): has epochs and train_loss."""
    return isinstance(data, dict) and 'epochs' in data and 'train_loss' in data


def _is_history_mapping(data: Any) -> bool:
    """A non-empty ``{name: TrainingHistory}`` mapping."""
    return (isinstance(data, dict) and len(data) > 0
            and all(isinstance(v, TrainingHistory) for v in data.values()))


def _is_history_like(data: Any) -> bool:
    return (isinstance(data, TrainingHistory)
            or _is_history_mapping(data)
            or _is_history_dict(data))


def _is_metrics_mapping(data: Any) -> bool:
    """A non-empty ``{model: {metric: number}}`` mapping."""
    return (isinstance(data, dict) and len(data) > 0
            and all(isinstance(v, dict) and all(_is_number(x) for x in v.values())
                    for v in data.values()))


def _as_histories(data: Any) -> Dict[str, TrainingHistory]:
    """Normalise every accepted history input to ``{name: TrainingHistory}``."""
    if isinstance(data, TrainingHistory):
        return {"Model": data}
    # Check the mapping form first: a ``{name: TrainingHistory}`` dict whose
    # keys happen to include ``"epochs"``/``"train_loss"`` must not be mistaken
    # for a single-history dict.
    if _is_history_mapping(data):
        return dict(data)
    if _is_history_dict(data):
        return {"Model": TrainingHistory(**{k: v for k, v in data.items() if k in _HISTORY_FIELDS})}
    raise ValueError(
        "expected a TrainingHistory, a history dict with 'epochs' and 'train_loss', "
        "or a non-empty {name: TrainingHistory} mapping"
    )


def _is_lower_better(metric: str, override: Optional[List[str]]) -> bool:
    if override is not None:
        return metric in override
    name = metric.lower()
    return any(token in name for token in _LOWER_IS_BETTER_TOKENS)


def _metric_names(metrics_dict: Dict[str, Dict[str, float]]) -> List[str]:
    return sorted({m for model_metrics in metrics_dict.values() for m in model_metrics})


def _empty_figure(figsize: Tuple[float, float], message: str, ax: Optional[plt.Axes] = None) -> plt.Figure:
    """A figure (or the given axes) carrying only a centred note."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    ax.text(0.5, 0.5, message, ha='center', va='center', transform=ax.transAxes)
    ax.set_axis_off()
    return fig


def _log_safe_plot(ax: plt.Axes, x, y, log: bool = True, **kwargs) -> None:
    """Plot ``(x, y)`` on a log scale only when ``y`` is non-empty and all-positive.

    Loss / gradient-norm / learning-rate series can legitimately contain zeros or
    negatives (ELBO, cosine loss, zero LR), which would make ``semilogy`` emit a
    ``UserWarning`` that this repository promotes to an error.
    """
    y = list(y)
    if log and y and all(v > 0 for v in y):
        ax.semilogy(x, y, **kwargs)
    else:
        ax.plot(x, y, **kwargs)


def _tied_ranks(values: List[float]) -> List[float]:
    """Average ranks (1 = smallest) with tied values sharing the mean rank."""
    n = len(values)
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(n, dtype=float)
    sorted_vals = np.asarray(values)[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks.tolist()


# ---------------------------------------------------------------------
# Training Visualization Templates
# ---------------------------------------------------------------------

class TrainingCurvesVisualization(VisualizationPlugin):
    """Visualization for training curves with multiple metrics."""

    supports_ax = False

    @property
    def name(self) -> str:
        return "training_curves"

    @property
    def description(self) -> str:
        return "Visualize training and validation curves for loss and metrics"

    def can_handle(self, data: Any) -> bool:
        return _is_history_like(data)

    def create_visualization(
            self,
            data: Union[TrainingHistory, Dict[str, TrainingHistory]],
            ax: Optional[plt.Axes] = None,
            metrics_to_plot: Optional[List[str]] = None,
            smooth_factor: float = 0.0,
            show_best_epoch: bool = True,
            **kwargs
    ) -> plt.Figure:
        """
        Create training curves visualization.

        Args:
            data: Training history data
            ax: Accepted for interface compatibility; this plugin builds its own
                multi-panel figure (``supports_ax`` is False).
            metrics_to_plot: Specific metrics to plot (None = all)
            smooth_factor: Smoothing factor for curves (0-1)
            show_best_epoch: Whether to mark best validation epoch
        """
        histories = _as_histories(data)

        # Determine metrics to plot
        if metrics_to_plot is None:
            all_metrics = set()
            for hist in histories.values():
                all_metrics.update(hist.train_metrics.keys())
                if hist.val_metrics:
                    all_metrics.update(hist.val_metrics.keys())
            metrics_to_plot = ["loss"] + sorted(list(all_metrics))

        n_metrics = len(metrics_to_plot)
        if n_metrics == 0:
            return _empty_figure(self.config.fig_size, 'No metrics to plot', ax)

        # Create subplots
        cols = min(3, n_metrics)
        rows = (n_metrics + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        axes = np.atleast_1d(axes).flatten()

        # Plot each metric
        for idx, metric in enumerate(metrics_to_plot):
            ax_sub = axes[idx]

            for model_name, hist in histories.items():
                color = self.config.color_scheme.get_model_color(model_name, list(histories.keys()).index(model_name))

                # Plot training data
                if metric == "loss":
                    train_data = hist.train_loss
                    val_data = hist.val_loss
                else:
                    train_data = hist.train_metrics.get(metric, [])
                    val_data = hist.val_metrics.get(metric, []) if hist.val_metrics else []

                if train_data:
                    train_smooth = self._smooth_curve(train_data, smooth_factor)
                    train_epochs = hist.epochs[:len(train_smooth)]
                    ax_sub.plot(train_epochs, train_smooth,
                                label=f"{model_name} (train)", color=color, linewidth=2)

                if val_data:
                    val_smooth = self._smooth_curve(val_data, smooth_factor)
                    val_epochs = hist.epochs[:len(val_smooth)]
                    ax_sub.plot(val_epochs, val_smooth,
                                label=f"{model_name} (val)", color=color,
                                linewidth=2, linestyle='--')

                    # Mark best epoch on the smoothed curve so the marker sits on
                    # the plotted line instead of being detached from it.
                    if show_best_epoch and metric == "loss":
                        best_idx = int(np.argmin(val_smooth))
                        best_idx = min(best_idx, len(val_epochs) - 1)
                        ax_sub.scatter(val_epochs[best_idx], val_smooth[best_idx],
                                       color=color, s=100, zorder=5, marker='*',
                                       edgecolors='black', linewidth=1)

            ax_sub.set_title(metric.replace('_', ' ').title())
            ax_sub.set_xlabel('Epoch')
            ax_sub.set_ylabel('Value')
            legend_if_labelled(ax_sub, fontsize=8)
            ax_sub.grid(True, alpha=0.3)

            # Log scale for loss only when every value is positive (and present);
            # ELBO / negative log-likelihood / cosine losses can be <= 0.
            if metric == "loss":
                all_loss = []
                for hist in histories.values():
                    all_loss.extend([v for v in hist.train_loss if v is not None])
                    if hist.val_loss:
                        all_loss.extend([v for v in hist.val_loss if v is not None])
                if all_loss and all(v > 0 for v in all_loss):
                    ax_sub.set_yscale('log')

        # Hide unused subplots
        for idx in range(n_metrics, len(axes)):
            axes[idx].set_visible(False)

        fig.suptitle('Training History', fontsize=16, fontweight='bold')
        fig.tight_layout()
        fig._tight_layout_applied = True

        return fig

    def _smooth_curve(self, values: List[float], factor: float) -> np.ndarray:
        """Apply exponential smoothing to curve."""
        if factor <= 0:
            return np.array(values)

        smoothed = []
        for i, val in enumerate(values):
            if i == 0:
                smoothed.append(val)
            else:
                smoothed.append(factor * smoothed[-1] + (1 - factor) * val)
        return np.array(smoothed)


class LearningRateScheduleVisualization(VisualizationPlugin):
    """Visualization for learning rate schedules."""

    @property
    def name(self) -> str:
        return "lr_schedule"

    @property
    def description(self) -> str:
        return "Visualize learning rate schedule over training"

    def can_handle(self, data: Any) -> bool:
        """
        Check if this plugin can handle the given data.

        Accepts:
        - A non-empty list of numeric values (learning rates)
        - A non-empty dict where values are lists of numeric values
        """
        if isinstance(data, list):
            return len(data) > 0 and all(_is_number(x) for x in data)

        if isinstance(data, dict):
            return len(data) > 0 and all(
                isinstance(v, list) and all(_is_number(x) for x in v)
                for v in data.values()
            )

        return False

    def create_visualization(
            self,
            data: Union[List[float], Dict[str, List[float]]],
            ax: Optional[plt.Axes] = None,
            show_phases: bool = True,
            phase_boundaries: Optional[List[int]] = None,
            **kwargs
    ) -> plt.Figure:
        """Create learning rate schedule visualization."""

        fig, ax = self._resolve_axes(ax, figsize=self.config.fig_size)

        # Handle single or multiple schedules
        if isinstance(data, list):
            schedules = {"Learning Rate": data}
        else:
            schedules = data

        for idx, (name, lr_values) in enumerate(schedules.items()):
            color = self.config.color_scheme.get_model_color(name, idx)
            epochs = range(len(lr_values))
            ax.plot(epochs, lr_values, label=name, color=color, linewidth=2)

        # Add phase boundaries if provided
        if show_phases and phase_boundaries:
            for boundary in phase_boundaries:
                ax.axvline(x=boundary, color='red', linestyle='--', alpha=0.5)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        all_lr = [v for schedule in schedules.values() for v in schedule if v is not None]
        if all_lr and all(v > 0 for v in all_lr):
            ax.set_yscale('log')
        legend_if_labelled(ax)
        ax.grid(True, alpha=0.3)

        return fig


# ---------------------------------------------------------------------
# Model Comparison Templates
# ---------------------------------------------------------------------

class ModelComparisonBarChart(VisualizationPlugin):
    """Bar chart comparison of model metrics."""

    @property
    def name(self) -> str:
        return "model_comparison_bars"

    @property
    def description(self) -> str:
        return "Compare models using grouped bar charts"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, ModelComparison) or _is_metrics_mapping(data)

    def create_visualization(
            self,
            data: Union[ModelComparison, Dict[str, Dict[str, float]]],
            ax: Optional[plt.Axes] = None,
            metrics_to_show: Optional[List[str]] = None,
            sort_by: Optional[str] = None,
            show_values: bool = True,
            **kwargs
    ) -> plt.Figure:
        """Create model comparison bar chart."""

        # Convert to ModelComparison if needed
        if isinstance(data, dict):
            model_names = list(data.keys())
            metrics_dict = data
        else:
            model_names = data.model_names
            metrics_dict = data.metrics

        # Determine metrics to show
        if metrics_to_show is None:
            metrics_to_show = _metric_names(metrics_dict)

        if not metrics_to_show:
            return _empty_figure(self.config.fig_size, 'No metrics available', ax)

        # Sort models if requested
        if sort_by and sort_by in metrics_to_show:
            lower = _is_lower_better(sort_by, getattr(data, 'lower_is_better', None))
            model_names = sorted(model_names,
                                 key=lambda m: metrics_dict.get(m, {}).get(sort_by, 0),
                                 reverse=not lower)

        # Prepare data for plotting
        n_models = len(model_names)
        n_metrics = len(metrics_to_show)
        x = np.arange(n_models)
        width = 0.8 / n_metrics

        fig, ax = self._resolve_axes(ax, figsize=self.config.fig_size)

        # Plot bars for each metric
        for i, metric in enumerate(metrics_to_show):
            values = [metrics_dict.get(model, {}).get(metric, 0) for model in model_names]
            offset = (i - n_metrics / 2) * width + width / 2
            bars = ax.bar(x + offset, values, width, label=metric,
                          alpha=0.8, edgecolor='black', linewidth=0.5)

            # Add value labels on bars
            if show_values:
                for bar, val in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, height,
                            f'{val:.3f}', ha='center', va='bottom',
                            fontsize=8)

        ax.set_xlabel('Models')
        ax.set_ylabel('Metric Value')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        legend_if_labelled(ax, loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')

        if ax is None:
            fig.tight_layout()
        return fig


class PerformanceRadarChart(VisualizationPlugin):
    """Radar chart for multi-metric model comparison."""

    supports_ax = False  # needs a polar projection of its own

    @property
    def name(self) -> str:
        return "performance_radar"

    @property
    def description(self) -> str:
        return "Compare models using radar charts"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, ModelComparison) or _is_metrics_mapping(data)

    def create_visualization(
            self,
            data: Union[ModelComparison, Dict[str, Dict[str, float]]],
            ax: Optional[plt.Axes] = None,
            metrics_to_show: Optional[List[str]] = None,
            normalize: bool = True,
            **kwargs
    ) -> plt.Figure:
        """Create radar chart comparison."""

        # Convert to ModelComparison if needed
        if isinstance(data, dict):
            model_names = list(data.keys())
            metrics_dict = data
        else:
            model_names = data.model_names
            metrics_dict = data.metrics

        # Determine metrics
        if metrics_to_show is None:
            metrics_to_show = _metric_names(metrics_dict)

        if not metrics_to_show:
            return _empty_figure((10, 10), 'No metrics available')

        # Prepare data
        angles = np.linspace(0, 2 * np.pi, len(metrics_to_show), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

        for idx, model in enumerate(model_names):
            raw_values = [metrics_dict.get(model, {}).get(metric, 0) for metric in metrics_to_show]

            # Normalize if requested. A lower-is-better metric is flipped so a
            # higher radial value always means a better model. A metric whose
            # max is <= 0 (or that is all ties) scores 0.5 on every axis rather
            # of collapsing to zero or going negative.
            if normalize:
                normed = []
                for metric, v in zip(metrics_to_show, raw_values):
                    max_val = max(metrics_dict.get(m, {}).get(metric, 0) for m in model_names)
                    if max_val <= 0:
                        nv = 0.5
                    else:
                        nv = v / max_val
                    if _is_lower_better(metric, getattr(data, 'lower_is_better', None)):
                        nv = 1.0 - nv
                    normed.append(nv)
                values = normed
            else:
                values = list(raw_values)

            values += values[:1]  # Complete the circle

            color = self.config.color_scheme.get_model_color(model, idx)
            ax.plot(angles, values, 'o-', linewidth=2, label=model, color=color)
            ax.fill(angles, values, alpha=0.25, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics_to_show)
        ax.set_ylim(0, 1 if normalize else None)
        ax.set_title('Model Performance Radar Chart', y=1.08)
        legend_if_labelled(ax, loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

        return fig


# ---------------------------------------------------------------------
# Convergence Analysis Templates
# ---------------------------------------------------------------------

class ConvergenceAnalysis(CompositeVisualization):
    """Comprehensive convergence analysis visualization."""

    @property
    def name(self) -> str:
        return "convergence_analysis"

    @property
    def description(self) -> str:
        return "Analyze training convergence patterns"

    def can_handle(self, data: Any) -> bool:
        return _is_history_like(data)

    def __init__(self, config: PlotConfig, context: VisualizationContext):
        super().__init__(config, context)
        self.add_subplot("Loss Convergence", self._plot_loss_convergence)
        self.add_subplot("Gradient Flow", self._plot_gradient_flow)
        self.add_subplot("Validation Gap", self._plot_validation_gap)
        self.add_subplot("Convergence Rate", self._plot_convergence_rate)

    def create_visualization(
            self,
            data: Any,
            ax: Optional[plt.Axes] = None,
            **kwargs
    ) -> plt.Figure:
        # Four panels fit a 2x2 grid; the inherited default (3 columns) would
        # leave two blank cells.
        return super().create_visualization(data, ax=ax, layout=(2, 2), **kwargs)

    def _plot_loss_convergence(self, ax: plt.Axes, data: Any, **kwargs):
        """Plot loss convergence patterns."""
        histories = _as_histories(data)

        for idx, (name, hist) in enumerate(histories.items()):
            color = self.config.color_scheme.get_model_color(name, idx)

            _log_safe_plot(ax, hist.epochs[:len(hist.train_loss)], hist.train_loss,
                           label=f"{name} (train)", color=color, alpha=0.7)
            if hist.val_loss:
                _log_safe_plot(ax, hist.epochs[:len(hist.val_loss)], hist.val_loss,
                               label=f"{name} (val)", color=color, linestyle='--')

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (log scale)')
        legend_if_labelled(ax, fontsize=8)
        ax.grid(True, alpha=0.3)

    def _plot_gradient_flow(self, ax: plt.Axes, data: Any, **kwargs):
        """Plot gradient flow magnitude over time."""
        histories = _as_histories(data)
        plotted_anything = False

        for idx, (name, hist) in enumerate(histories.items()):
            if hist.grad_norms:
                grad_data = list(hist.grad_norms)
                # Align epochs with potentially fewer/more grad_norm points.
                n_grad = min(len(grad_data), len(hist.epochs))
                epochs_for_grads = hist.epochs[-n_grad:]
                grad_plot = grad_data[-n_grad:]

                color = self.config.color_scheme.get_model_color(name, idx)
                _log_safe_plot(ax, epochs_for_grads, grad_plot, log=True,
                               label=name, color=color, linewidth=2)
                plotted_anything = True

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Global Gradient Norm (L2)')
        ax.grid(True, which="both", ls="--", alpha=0.3)

        if plotted_anything:
            legend_if_labelled(ax, fontsize=8)
        else:
            ax.text(0.5, 0.5,
                    'Gradient Flow\n(No gradient data found)',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=9, color='gray')

    def _plot_validation_gap(self, ax: plt.Axes, data: Any, **kwargs):
        """Plot gap between training and validation loss."""
        histories = _as_histories(data)

        for idx, (name, hist) in enumerate(histories.items()):
            if hist.val_loss:
                color = self.config.color_scheme.get_model_color(name, idx)

                # Pair the series over their common length
                n = min(len(hist.val_loss), len(hist.train_loss), len(hist.epochs))
                gap = np.array(hist.val_loss[:n]) - np.array(hist.train_loss[:n])
                epochs = hist.epochs[:n]

                ax.plot(epochs, gap, label=name, color=color, linewidth=2)
                ax.fill_between(epochs, 0, gap,
                                where=(gap > 0), alpha=0.3, color=color)

        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation - Training Loss')
        legend_if_labelled(ax, fontsize=8)
        ax.grid(True, alpha=0.3)

    def _plot_convergence_rate(self, ax: plt.Axes, data: Any, **kwargs):
        """Plot convergence rate (loss reduction per epoch)."""
        histories = _as_histories(data)

        for idx, (name, hist) in enumerate(histories.items()):
            color = self.config.color_scheme.get_model_color(name, idx)

            if len(hist.train_loss) > 1:
                loss_diff = np.diff(hist.train_loss)
                rate = -loss_diff  # Negative because loss should decrease
                n_rate = min(len(rate), len(hist.epochs) - 1)
                epochs = hist.epochs[1:1 + n_rate]
                ax.plot(epochs, rate[:n_rate], label=name, color=color, alpha=0.7)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss Reduction Rate')
        legend_if_labelled(ax, fontsize=8)
        ax.grid(True, alpha=0.3)

# ---------------------------------------------------------------------
# Overfitting Detection Template
# ---------------------------------------------------------------------

class OverfittingAnalysis(VisualizationPlugin):
    """Visualization for detecting and analyzing overfitting."""

    supports_ax = False

    @property
    def name(self) -> str:
        return "overfitting_analysis"

    @property
    def description(self) -> str:
        return "Detect and visualize overfitting patterns"

    def can_handle(self, data: Any) -> bool:
        return _is_history_like(data)

    def create_visualization(
            self,
            data: Union[TrainingHistory, Dict[str, TrainingHistory]],
            ax: Optional[plt.Axes] = None,
            patience: int = 10,
            **kwargs
    ) -> plt.Figure:
        """Create overfitting analysis visualization.

        ``ax`` is accepted for interface compatibility; this plugin builds its
        own 2x2 figure (``supports_ax`` is False).

        Epoch positions always come from ``hist.epochs``; ``_detect_overfitting``
        and ``argmin`` return list indices, which are translated before plotting.
        """
        histories = _as_histories(data)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 1. Loss curves with overfitting regions
        ax = axes[0, 0]
        for idx, (name, hist) in enumerate(histories.items()):
            color = self.config.color_scheme.get_model_color(name, idx)

            ax.plot(hist.epochs[:len(hist.train_loss)], hist.train_loss,
                    label=f"{name} (train)", color=color)
            if hist.val_loss:
                ax.plot(hist.epochs[:len(hist.val_loss)], hist.val_loss,
                        label=f"{name} (val)", color=color, linestyle='--')

                # Detect overfitting point
                overfit_idx = self._detect_overfitting(hist.val_loss, patience)
                if overfit_idx is not None:
                    overfit_idx = min(overfit_idx, len(hist.epochs) - 1)
                    overfit_epoch = hist.epochs[overfit_idx]
                    ax.axvline(x=overfit_epoch, color=color, alpha=0.5, linestyle=':')
                    # y as a fraction of the axes height, x in epochs: a data-range
                    # label would leave the axes (and blow up a tight bbox) when the
                    # loss is nearly constant. ``va='top'`` keeps the rotated label
                    # inside the axes instead of clipping above the title.
                    ax.text(overfit_epoch, 0.9,
                            f'Overfit @ {overfit_epoch}',
                            transform=ax.get_xaxis_transform(),
                            rotation=90, fontsize=8, color=color,
                            va='top')

        ax.set_title('Loss Curves with Overfitting Detection')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        legend_if_labelled(ax, fontsize=8)
        ax.grid(True, alpha=0.3)

        # 2. Generalization gap over time
        ax = axes[0, 1]
        for idx, (name, hist) in enumerate(histories.items()):
            if hist.val_loss:
                color = self.config.color_scheme.get_model_color(name, idx)
                n = min(len(hist.val_loss), len(hist.train_loss), len(hist.epochs))
                gap = np.array(hist.val_loss[:n]) - np.array(hist.train_loss[:n])
                ax.plot(hist.epochs[:n], gap, label=name, color=color, linewidth=2)

        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax.set_title('Generalization Gap')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Val Loss - Train Loss')
        legend_if_labelled(ax, fontsize=8)
        ax.grid(True, alpha=0.3)

        # 3. Early stopping points
        ax = axes[1, 0]
        for idx, (name, hist) in enumerate(histories.items()):
            if hist.val_loss:
                color = self.config.color_scheme.get_model_color(name, idx)
                best_idx = int(np.argmin(hist.val_loss))
                best_idx = min(best_idx, len(hist.epochs) - 1)
                ax.scatter(hist.epochs[best_idx], hist.val_loss[best_idx],
                           color=color, s=100, label=f"{name} (best)")
                ax.plot(hist.epochs[:len(hist.val_loss)], hist.val_loss,
                        color=color, alpha=0.3)

        ax.set_title('Optimal Stopping Points')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation Loss')
        legend_if_labelled(ax, fontsize=8)
        ax.grid(True, alpha=0.3)

        # 4. Overfitting metrics summary
        ax = axes[1, 1]
        metrics_data = []
        for name, hist in histories.items():
            if hist.val_loss:
                overfit_idx = self._detect_overfitting(hist.val_loss, patience)
                best_idx = int(np.argmin(hist.val_loss))
                n = min(len(hist.val_loss), len(hist.train_loss))
                if n == 0:
                    continue
                final_gap = hist.val_loss[n - 1] - hist.train_loss[n - 1]
                best_epoch = hist.epochs[min(best_idx, len(hist.epochs) - 1)]
                overfit_epoch = (hist.epochs[min(overfit_idx, len(hist.epochs) - 1)]
                                 if overfit_idx is not None else 'No')
                metrics_data.append([
                    name[:15],
                    best_epoch,
                    overfit_epoch,
                    f"{final_gap:.3f}"
                ])

        if metrics_data:
            table = ax.table(cellText=metrics_data,
                             colLabels=['Model', 'Best Epoch', 'Overfit Epoch', 'Final Gap'],
                             cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1.2, 1.5)

        ax.axis('off')
        ax.set_title('Overfitting Metrics Summary')

        fig.suptitle('Overfitting Analysis', fontsize=16, fontweight='bold')
        fig.tight_layout()

        return fig

    def _detect_overfitting(self, val_loss: List[float], patience: int) -> Optional[int]:
        """Return the list INDEX where overfitting begins, or None."""
        if patience <= 0:
            return None
        best_loss = float('inf')
        patience_counter = 0
        for epoch, loss in enumerate(val_loss):
            if np.isfinite(loss) and loss < best_loss:
                best_loss = loss
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= patience:
                # Never return a negative index (which would index the last
                # epoch) when a leading NaN/inf delays the first improvement.
                return max(epoch - patience, 0)
        return None


# ---------------------------------------------------------------------
# Performance Summary Dashboard
# ---------------------------------------------------------------------

class PerformanceDashboard(VisualizationPlugin):
    """Comprehensive performance dashboard."""

    supports_ax = False

    @property
    def name(self) -> str:
        return "performance_dashboard"

    @property
    def description(self) -> str:
        return "Complete performance analysis dashboard"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, ModelComparison)

    def __init__(self, config: PlotConfig, context: VisualizationContext):
        super().__init__(config, context)

    def create_visualization(
            self,
            data: ModelComparison,
            ax: Optional[plt.Axes] = None,
            metric_to_display: Optional[str] = None,
            **kwargs
    ) -> plt.Figure:
        """
        Create comprehensive performance dashboard.

        Args:
            data: ModelComparison data
            ax: Accepted for interface compatibility; this plugin builds its own
                multi-panel figure (``supports_ax`` is False).
            metric_to_display: Specific metric to display in metric comparison (None = all metrics)
        """

        fig = plt.figure(figsize=(16, 12))
        gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

        # 1. Training curves (if available)
        if data.histories:
            ax1 = fig.add_subplot(gs[0, :2])
            self._plot_training_curves(ax1, data.histories)
        else:
            ax1 = fig.add_subplot(gs[0, :2])
            ax1.text(0.5, 0.5, 'No training history recorded',
                     ha='center', va='center', transform=ax1.transAxes)
            ax1.set_axis_off()
            ax1.set_title('Validation Loss Comparison')

        # 2. Metric comparison bars
        ax2 = fig.add_subplot(gs[0, 2])
        self._plot_metric_bars(ax2, data, metric_to_display)

        # 3. Performance heatmap
        ax3 = fig.add_subplot(gs[1, :2])
        self._plot_performance_heatmap(ax3, data)

        # 4. Ranking table
        ax4 = fig.add_subplot(gs[1, 2])
        self._plot_ranking_table(ax4, data)

        # 5. Statistical comparison
        ax5 = fig.add_subplot(gs[2, :])
        self._plot_statistical_comparison(ax5, data)

        fig.suptitle('Performance Dashboard', fontsize=18, fontweight='bold')
        return fig

    def _plot_training_curves(self, ax: plt.Axes, histories: Dict[str, TrainingHistory]):
        """Plot validation loss curves of the models that recorded one."""
        for idx, (name, hist) in enumerate(histories.items()):
            if not hist.val_loss:
                continue
            color = self.config.color_scheme.get_model_color(name, idx)
            ax.plot(hist.epochs[:len(hist.val_loss)], hist.val_loss,
                    label=name, color=color, linewidth=2)

        ax.set_title('Validation Loss Comparison')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        if not legend_if_labelled(ax):
            ax.text(0.5, 0.5, 'No validation loss recorded',
                    ha='center', va='center', transform=ax.transAxes)
        ax.grid(True, alpha=0.3)

    def _plot_metric_bars(self, ax: plt.Axes, data: ModelComparison,
                          metric_to_display: Optional[str] = None):
        """
        Plot metrics as bars.

        Shows ``metric_to_display`` alone, or every metric as grouped bars.
        """
        # Get all available metrics
        all_metrics = set()
        for model_metrics in data.metrics.values():
            all_metrics.update(model_metrics.keys())

        if not all_metrics:
            ax.text(0.5, 0.5, 'No metrics available',
                   ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            return

        # Determine which metrics to display
        if metric_to_display:
            # User specified a metric
            if metric_to_display not in all_metrics:
                # Metric not found - show available metrics
                ax.text(0.5, 0.5,
                       f'Metric "{metric_to_display}" not found.\nAvailable: {", ".join(sorted(all_metrics))}',
                       ha='center', va='center', transform=ax.transAxes)
                ax.axis('off')
                return
            metrics_to_show = [metric_to_display]
        else:
            # No metric specified - show all metrics
            metrics_to_show = sorted(list(all_metrics))

        n_models = len(data.model_names)
        n_metrics = len(metrics_to_show)

        if n_metrics == 1:
            # Single metric - simple bar chart
            metric = metrics_to_show[0]
            values = [data.metrics.get(model, {}).get(metric, 0) for model in data.model_names]
            colors = [self.config.color_scheme.get_model_color(m, i)
                     for i, m in enumerate(data.model_names)]

            bars = ax.bar(range(n_models), values, color=colors, alpha=0.7)
            ax.set_xticks(range(n_models))
            ax.set_xticklabels(data.model_names, rotation=45, ha='right')
            ax.set_title(f'{metric.title()} Comparison')
            ax.set_ylabel(metric.title())

            # Add value labels
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                       f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        else:
            # Multiple metrics - grouped bar chart
            x = np.arange(n_models)
            width = 0.8 / n_metrics

            for i, metric in enumerate(metrics_to_show):
                values = [data.metrics.get(model, {}).get(metric, 0) for model in data.model_names]
                offset = (i - n_metrics / 2) * width + width / 2
                bars = ax.bar(x + offset, values, width, label=metric, alpha=0.8)

                # Add value labels for smaller sets
                if n_models <= 3 and n_metrics <= 3:
                    for bar, val in zip(bars, values):
                        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                               f'{val:.2f}', ha='center', va='bottom', fontsize=7)

            ax.set_xticks(x)
            ax.set_xticklabels(data.model_names, rotation=45, ha='right')
            ax.set_title('Metrics Comparison')
            ax.set_ylabel('Value')
            legend_if_labelled(ax, fontsize=8)

        ax.grid(True, alpha=0.3, axis='y')

    @staticmethod
    def _scores(data: ModelComparison) -> Tuple[List[str], np.ndarray]:
        """Min-max scores in ``[0, 1]``, one column per metric, 1 = best.

        A lower-is-better metric is flipped so that a higher score always means
        a better model. A metric every model ties on scores 0.5; a value a model
        did not report is NaN.
        """
        metrics = _metric_names(data.metrics)
        matrix = np.full((len(data.model_names), len(metrics)), np.nan)
        for i, model in enumerate(data.model_names):
            for j, metric in enumerate(metrics):
                if metric in data.metrics[model]:
                    matrix[i, j] = data.metrics[model][metric]

        scores = np.full_like(matrix, np.nan)
        for j, metric in enumerate(metrics):
            column = matrix[:, j]
            known = ~np.isnan(column)
            if not known.any():
                continue
            lo, hi = column[known].min(), column[known].max()
            scaled = np.full(column.shape, 0.5) if hi == lo else (column - lo) / (hi - lo)
            if _is_lower_better(metric, data.lower_is_better):
                scaled = 1.0 - scaled
            scores[:, j] = np.where(known, scaled, np.nan)
        return metrics, scores

    def _plot_performance_heatmap(self, ax: plt.Axes, data: ModelComparison):
        """Plot per-metric min-max scores (green = better, direction-aware)."""
        metrics, scores = self._scores(data)

        if not metrics:
            ax.text(0.5, 0.5, 'No metrics available',
                    ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            return

        im = ax.imshow(np.ma.masked_invalid(scores), cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(metrics, rotation=45, ha='right')
        ax.set_yticks(range(len(data.model_names)))
        ax.set_yticklabels(data.model_names)
        ax.set_title('Performance Heatmap (min-max scaled, green = better)')

        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def _plot_ranking_table(self, ax: plt.Axes, data: ModelComparison):
        """Plot model ranking table (average rank over the metrics, 1 = best)."""
        metrics = _metric_names(data.metrics)
        if not data.model_names or not metrics:
            ax.text(0.5, 0.5, 'No models to rank', ha='center', va='center',
                    transform=ax.transAxes)
            ax.set_axis_off()
            return

        rankings: Dict[str, List[float]] = {model: [] for model in data.model_names}

        for metric in metrics:
            model_values = [
                (model, data.metrics.get(model, {}).get(metric))
                for model in data.model_names
                if metric in data.metrics.get(model, {})
            ]
            if not model_values:
                continue
            lower = _is_lower_better(metric, data.lower_is_better)
            ordered = sorted(model_values, key=lambda x: x[1], reverse=not lower)
            # Average ranks so tied values share the same rank instead of being
            # ordered arbitrarily by insertion order.
            ranks = _tied_ranks([v for _, v in ordered])
            if not lower:
                # Invert so a larger value is the better (rank-1) model.
                ranks = [len(ranks) + 1 - r for r in ranks]
            for (model, _), r in zip(ordered, ranks):
                rankings[model].append(float(r))

        # Create table data
        table_data = []
        for model in data.model_names:
            ranks = rankings[model]
            avg_rank = float(np.mean(ranks)) if ranks else float('nan')
            table_data.append([model[:15], f"{avg_rank:.1f}"])

        table_data.sort(key=lambda x: (np.isnan(float(x[1])), float(x[1])))

        table = ax.table(cellText=table_data,
                         colLabels=['Model', 'Avg Rank'],
                         cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 2)

        ax.axis('off')
        ax.set_title('Model Rankings')

    def _plot_statistical_comparison(self, ax: plt.Axes, data: ModelComparison):
        """Box plot of each model's min-max scores across the metrics."""
        _, scores = self._scores(data)

        all_values = [row[~np.isnan(row)] for row in scores]
        if not any(len(v) for v in all_values):
            ax.text(0.5, 0.5, 'No metrics available',
                    ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            return

        labels = [model[:15] for model in data.model_names]
        bp = ax.boxplot(all_values, tick_labels=labels, patch_artist=True)

        # Color boxes
        for patch, model in zip(bp['boxes'], data.model_names):
            color = self.config.color_scheme.get_model_color(
                model, data.model_names.index(model))
            patch.set_facecolor(color)
            patch.set_alpha(0.5)

        ax.set_title('Distribution of Scaled Scores per Model (1 = best)')
        ax.set_ylabel('Scaled score')
        ax.set_xlabel('Models')
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

# ---------------------------------------------------------------------
