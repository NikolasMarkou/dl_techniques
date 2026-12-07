"""
Classification and Evaluation Visualization Templates
======================================================

Ready-made templates for classification tasks, confusion matrices,
ROC curves, and model evaluation visualizations.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import textwrap
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.gridspec import GridSpecFromSubplotSpec
from typing import Dict, List, Optional, Any, Union, Sequence
from dataclasses import dataclass
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, accuracy_score
)

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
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
class ClassificationResults:
    """Container for classification results."""

    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: Optional[np.ndarray] = None
    class_names: Optional[List[str]] = None
    model_name: Optional[str] = None


@dataclass
class MultiModelClassification:
    """Container for comparing multiple classification models."""

    results: Dict[str, ClassificationResults]
    dataset_name: Optional[str] = None


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

def _axis_classes(class_names, n_classes: int) -> list:
    """Return exactly ``n_classes`` tick labels for ``n_classes`` data points.

    ``class_names[i]`` names class id ``i``. A list shorter than the number of
    classes the data reaches is padded with plain indices and a longer one is
    trimmed, so neither direction can make ``set_xticklabels`` or ``ax.bar``
    raise ``shape mismatch``.
    """
    if class_names is None:
        return [str(i) for i in range(n_classes)]
    names = [str(n) for n in class_names]
    if len(names) >= n_classes:
        return names[:n_classes]
    return names + [str(i) for i in range(len(names), n_classes)]


def _class_axis(results: ClassificationResults):
    """Return ``(labels, names)`` for every class axis of ``results``.

    ``labels`` is ``arange(n)`` with ``n = max(len(class_names), max_label + 1)``;
    pass it as ``labels=`` to sklearn so a class missing from one array, or from
    both, still owns its row, column and tick label.

    Labels must be numeric (strings are not supported by the class-axis
    arithmetic). Negative labels (e.g. ``-1`` for "ignore/unknown") are allowed:
    they are excluded from the class axis (sklearn/bincount never see them).
    """
    y_true = np.asarray(results.y_true)
    y_pred = np.asarray(results.y_pred)
    if y_true.size == 0 and y_pred.size == 0:
        raise ValueError("classification results are empty")
    if not (
        np.issubdtype(y_true.dtype, np.number)
        and np.issubdtype(y_pred.dtype, np.number)
    ):
        raise ValueError(
            "class labels must be numeric; string labels are not supported by "
            "the class-axis arithmetic"
        )
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    max_label = int(max(y_true.max(initial=-1), y_pred.max(initial=-1)))
    if results.class_names is not None:
        n = max(max_label + 1, len(results.class_names))
    else:
        n = max_label + 1
    n = max(n, 1)
    labels = np.arange(n)
    names = _axis_classes(results.class_names, n)
    return labels, names


def _positive_scores(y_prob: np.ndarray) -> np.ndarray:
    """Positive-class score of a binary model: ``(N,)``, ``(N, 1)`` or ``(N, 2)``."""
    prob = np.asarray(y_prob)
    if prob.ndim == 2:
        return prob[:, 1] if prob.shape[1] >= 2 else prob[:, 0]
    return prob


def _confidence(y_prob: np.ndarray) -> np.ndarray:
    """Confidence in the PREDICTED class.

    A binary score ``p`` (shape ``(N,)`` or ``(N, 1)``) is the positive-class
    probability, so the confidence of the class actually predicted is
    ``max(p, 1 - p)``; a probability matrix uses its row maximum.
    """
    prob = np.asarray(y_prob)
    if prob.ndim == 2 and prob.shape[1] == 1:
        prob = prob[:, 0]
    if prob.ndim == 1:
        return np.maximum(prob, 1.0 - prob)
    return prob.max(axis=1)


# ---------------------------------------------------------------------
# Confusion Matrix Templates
# ---------------------------------------------------------------------

class ConfusionMatrixVisualization(VisualizationPlugin):
    """Enhanced confusion matrix visualization."""

    NORMALIZATIONS = ('true', 'pred', 'all', None)

    @property
    def name(self) -> str:
        return "confusion_matrix"

    @property
    def description(self) -> str:
        return "Visualize confusion matrices with detailed annotations"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, (ClassificationResults, MultiModelClassification))

    def create_visualization(
            self,
            data: Union[ClassificationResults, MultiModelClassification],
            ax: Optional[plt.Axes] = None,
            normalize: Optional[str] = 'true',  # 'true', 'pred', 'all', None
            show_percentages: bool = True,
            show_counts: bool = True,
            cmap: str = 'Blues',
            **kwargs
    ) -> plt.Figure:
        """
        Create confusion matrix visualization.

        Args:
            data: Classification results
            ax: Optional matplotlib axes to plot on.
            normalize: ``'true'`` (rows sum to 1), ``'pred'`` (columns sum to 1),
                ``'all'`` (the whole matrix sums to 1) or ``None`` (raw counts)
            show_percentages: Show the normalised value in cells (needs ``normalize``)
            show_counts: Show raw counts in cells
            cmap: Colormap to use
        """
        if normalize not in self.NORMALIZATIONS:
            raise ValueError(
                f"normalize must be one of {self.NORMALIZATIONS}, got {normalize!r}")

        if isinstance(data, ClassificationResults):
            owns_figure = ax is None
            if owns_figure:
                # Give single plots more room
                fig, ax = plt.subplots(figsize=(10, 8))
            else:
                fig = ax.get_figure()
            self._single_confusion_matrix(ax, data, normalize, show_percentages, show_counts, cmap)
            if owns_figure:
                fig.tight_layout()
                fig._tight_layout_applied = True
            return fig
        else:
            return self._multi_confusion_matrix(
                data, ax=ax, normalize=normalize,
                show_percentages=show_percentages, show_counts=show_counts, cmap=cmap,
            )

    @staticmethod
    def _normalise(cm: np.ndarray, normalize: Optional[str]):
        """Return ``(matrix, title_suffix)`` for the requested normalisation."""
        cm = cm.astype('float')
        if normalize == 'true':
            return cm / (cm.sum(axis=1, keepdims=True) + 1e-10), ' (Row Normalized)'
        if normalize == 'pred':
            return cm / (cm.sum(axis=0, keepdims=True) + 1e-10), ' (Column Normalized)'
        if normalize == 'all':
            return cm / (cm.sum() + 1e-10), ' (Normalized by Total)'
        return cm, ''

    def _single_confusion_matrix(
            self,
            ax: plt.Axes,
            results: ClassificationResults,
            normalize: Optional[str],
            show_percentages: bool,
            show_counts: bool,
            cmap: str
    ):
        """Create single confusion matrix on a given axis."""
        fig = ax.get_figure()

        labels, classes = _class_axis(results)
        cm = confusion_matrix(results.y_true, results.y_pred, labels=labels)
        cm_norm, title_suffix = self._normalise(cm, normalize)

        im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap)
        fig.colorbar(im, ax=ax)

        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.set_yticklabels(classes)

        thresh = cm_norm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                text_parts = []
                if show_counts:
                    text_parts.append(f'{cm[i, j]}')
                if show_percentages and normalize is not None:
                    text_parts.append(f'({cm_norm[i, j]:.1%})')

                text = '\n'.join(text_parts)

                ax.text(j, i, text,
                        ha="center", va="center",
                        color="white" if cm_norm[i, j] > thresh else "black",
                        fontsize=8)  # Reduced font size for better fit

        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')

        model_name = results.model_name if results.model_name else "Model"
        ax.set_title(f'{model_name}{title_suffix}')

    def _multi_confusion_matrix(
            self,
            data: MultiModelClassification,
            ax: Optional[plt.Axes] = None,
            normalize: Optional[str] = 'true',
            show_percentages: bool = True,
            show_counts: bool = True,
            cmap: str = 'Blues'
    ) -> plt.Figure:
        """Create multiple confusion matrices for comparison with a better layout.

        When ``ax`` is provided (dashboard cell) the matrices are laid out with a
        nested ``GridSpec`` inside that axis instead of allocating a new figure,
        so the host dashboard cell is not left blank.
        """
        n_models = len(data.results)
        if n_models == 0:
            fig, ax0 = plt.subplots(figsize=(6, 4))
            ax0.text(0.5, 0.5, "No models to compare", ha='center', va='center')
            ax0.set_axis_off()
            return fig

        # Use a max of 2 columns to give each plot more space
        cols = 2 if n_models > 1 else 1
        rows = (n_models + cols - 1) // cols

        owns_figure = ax is None
        if owns_figure:
            # Adjust figure size for better readability
            fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 6.5 * rows))
            axes = np.array(axes).flatten()  # Handles all cases (1, 2, 3, 4 models) cleanly
        else:
            fig = ax.get_figure()
            ax.axis('off')
            from matplotlib.gridspec import GridSpecFromSubplotSpec
            gs_sub = GridSpecFromSubplotSpec(
                rows, cols, subplot_spec=ax.get_subplotspec(), hspace=0.3, wspace=0.3
            )
            axes = np.array([fig.add_subplot(gs_sub[i]) for i in range(rows * cols)])

        sorted_models = sorted(data.results.items())

        for idx, (model_name, results) in enumerate(sorted_models):
            self._single_confusion_matrix(axes[idx], results, normalize, show_percentages, show_counts, cmap)

        # Hide any unused subplots
        for idx in range(n_models, len(axes)):
            axes[idx].set_visible(False)

        if owns_figure:
            dataset_name = data.dataset_name if data.dataset_name else "Dataset"
            fig.suptitle(f'Confusion Matrices Comparison - {dataset_name}',
                         fontsize=16, fontweight='bold')

            # Use tight_layout with padding for the suptitle
            fig.tight_layout(rect=[0, 0.03, 1, 0.95])
            fig._tight_layout_applied = True

        return fig


# ---------------------------------------------------------------------
# ROC and PR Curve Templates
# ---------------------------------------------------------------------

class ROCPRCurves(VisualizationPlugin):
    """ROC and Precision-Recall curves visualization."""

    @property
    def name(self) -> str:
        return "roc_pr_curves"

    @property
    def description(self) -> str:
        return "Visualize ROC and Precision-Recall curves"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, (ClassificationResults, MultiModelClassification))

    def create_visualization(
            self,
            data: Union[ClassificationResults, MultiModelClassification],
            ax: Optional[plt.Axes] = None,
            plot_type: str = 'both',  # 'roc', 'pr', 'both'
            show_thresholds: bool = False,
            **kwargs
    ) -> plt.Figure:
        """Create ROC and/or PR curves.

        Raises:
            ValueError: if no model carries ``y_prob``; there is nothing to draw.
        """
        results_dict = self._results_dict(data)
        if not any(r.y_prob is not None for r in results_dict.values()):
            raise ValueError(
                "ROCPRCurves needs y_prob: none of the models supplied probabilities")

        if ax is not None and plot_type == 'both':
            # In a dashboard context, cannot plot both on one axis.
            # Default to showing the ROC curve, which is more common.
            plot_type = 'roc'

        owns_figure = ax is None
        if plot_type == 'both':
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            self._plot_roc_curves(axes[0], results_dict, show_thresholds)
            self._plot_pr_curves(axes[1], results_dict, show_thresholds)
        elif plot_type == 'roc':
            if owns_figure:
                fig, ax = plt.subplots(figsize=(8, 6))
            else:
                fig = ax.get_figure()
            self._plot_roc_curves(ax, results_dict, show_thresholds)
        else:  # pr
            if owns_figure:
                fig, ax = plt.subplots(figsize=(8, 6))
            else:
                fig = ax.get_figure()
            self._plot_pr_curves(ax, results_dict, show_thresholds)

        if owns_figure:
            fig.suptitle('Model Performance Curves', fontsize=14, fontweight='bold')
            fig.tight_layout()
        return fig

    @staticmethod
    def _results_dict(data: Any) -> Dict[str, ClassificationResults]:
        if isinstance(data, ClassificationResults):
            return {data.model_name or "Model": data}
        return data.results

    @staticmethod
    def _curve_inputs(results: ClassificationResults):
        """Return ``(y, scores, is_binary, pos_label)``; multi-class is micro-averaged."""
        prob = np.asarray(results.y_prob)
        if prob.ndim == 2 and prob.shape[1] > 2:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(results.y_true, classes=range(prob.shape[1]))
            return y_bin.ravel(), prob.ravel(), False, None
        y_true = np.asarray(results.y_true)
        pos_label = None
        if np.unique(y_true).size == 2:
            # Binary labels may be arbitrary (e.g. {1, 2} or {-1, 1}); sklearn's
            # roc_curve / precision_recall_curve need an explicit pos_label then.
            # Treat the larger label as the positive class.
            pos_label = np.unique(y_true)[-1]
        return y_true, _positive_scores(prob), True, pos_label

    def _plot_roc_curves(self, ax: plt.Axes, results_dict: Dict[str, ClassificationResults],
                         show_thresholds: bool):
        """Plot ROC curves."""

        for idx, (model_name, results) in enumerate(results_dict.items()):
            if results.y_prob is None:
                logger.warning(f"ROCPRCurves: '{model_name}' has no y_prob, skipped")
                continue

            y, scores, is_binary, pos_label = self._curve_inputs(results)
            fpr, tpr, thresholds = roc_curve(y, scores, pos_label=pos_label)
            roc_auc = auc(fpr, tpr)

            color = self.config.color_scheme.get_model_color(model_name, idx)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f'{model_name} (AUC = {roc_auc:.3f})')

            # Mark thresholds if requested (binary only: micro-averaged curves have none)
            if show_thresholds and is_binary:
                n_points = min(10, len(thresholds))
                indices = np.linspace(0, len(thresholds) - 1, n_points, dtype=int)
                ax.scatter(fpr[indices], tpr[indices], color=color, s=30, alpha=0.6)
                for i in indices[::2]:  # Show every other threshold
                    # roc_curve sets thresholds[0] to np.inf (scikit-learn >= 1.3);
                    # skip non-finite thresholds so nothing renders as "inf".
                    if not np.isfinite(thresholds[i]):
                        continue
                    ax.annotate(f'{thresholds[i]:.2f}',
                                (fpr[i], tpr[i]), fontsize=7)

        # Plot diagonal
        ax.plot([0, 1], [0, 1], color='navy', linestyle='--', linewidth=1)

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves')
        legend_if_labelled(ax, loc="lower right")
        ax.grid(True, alpha=0.3)

    def _plot_pr_curves(self, ax: plt.Axes, results_dict: Dict[str, ClassificationResults],
                        show_thresholds: bool):
        """Plot Precision-Recall curves."""

        for idx, (model_name, results) in enumerate(results_dict.items()):
            if results.y_prob is None:
                continue

            y, scores, is_binary, pos_label = self._curve_inputs(results)
            precision, recall, thresholds = precision_recall_curve(y, scores, pos_label=pos_label)
            pr_auc = auc(recall, precision)

            color = self.config.color_scheme.get_model_color(model_name, idx)
            ax.plot(recall, precision, color=color, linewidth=2,
                    label=f'{model_name} (AUC = {pr_auc:.3f})')

            # Mark thresholds if requested (binary only)
            if show_thresholds and is_binary:
                n_points = min(10, len(thresholds))
                indices = np.linspace(0, len(thresholds) - 1, n_points, dtype=int)
                ax.scatter(recall[indices], precision[indices],
                           color=color, s=30, alpha=0.6)

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curves')
        legend_if_labelled(ax, loc="lower left")
        ax.grid(True, alpha=0.3)


# ---------------------------------------------------------------------
# Classification Report Visualization
# ---------------------------------------------------------------------

class ClassificationReportVisualization(VisualizationPlugin):
    """Visual representation of classification reports."""

    @property
    def name(self) -> str:
        return "classification_report"

    @property
    def description(self) -> str:
        return "Visualize classification reports as heatmaps"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, (ClassificationResults, MultiModelClassification))

    def create_visualization(
            self,
            data: Union[ClassificationResults, MultiModelClassification],
            ax: Optional[plt.Axes] = None,
            metrics: Sequence[str] = ('precision', 'recall', 'f1-score'),
            **kwargs
    ) -> plt.Figure:
        """Create classification report visualization."""
        metrics = list(metrics)

        if isinstance(data, ClassificationResults):
            owns_figure = ax is None
            if owns_figure:
                fig, ax = plt.subplots(figsize=(10, 6))
            else:
                fig = ax.get_figure()
            self._single_report(ax, data, metrics)
            if owns_figure:
                fig.tight_layout()
                fig._tight_layout_applied = True
            return fig
        else:
            return self._multi_report(data, ax=ax, metrics=metrics)

    @staticmethod
    def _report_frame(results: ClassificationResults, metrics: List[str]) -> pd.DataFrame:
        """Per-class rows of ``metrics``; every class id owns a row, even if absent."""
        labels, classes = _class_axis(results)
        report = classification_report(
            results.y_true, results.y_pred,
            labels=labels, target_names=classes,
            output_dict=True, zero_division=0,
        )
        return pd.DataFrame(report).transpose().loc[classes, metrics].astype(float)

    def _single_report(self, ax: plt.Axes, results: ClassificationResults, metrics: List[str],
                       vmin: float = 0.0, vmax: float = 1.0):
        """Create single classification report on a given axis."""
        df_filtered = self._report_frame(results, metrics)

        sns.heatmap(df_filtered, annot=True, fmt='.2f',
                    cmap='RdYlGn', vmin=vmin, vmax=vmax, ax=ax,
                    cbar_kws={'label': 'Score'})

        ax.set_title(f'Classification Report - {results.model_name or "Model"}')
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Classes')

    def _multi_report(
            self,
            data: MultiModelClassification,
            ax: Optional[plt.Axes] = None,
            metrics: Optional[List[str]] = None
    ) -> plt.Figure:
        """Create comparison of classification reports on one shared colour scale.

        When ``ax`` is provided (dashboard cell) the reports are laid out with a
        nested ``GridSpec`` inside that axis instead of allocating a new figure,
        so the host dashboard cell is not left blank.
        """
        if metrics is None:
            metrics = ['precision', 'recall', 'f1-score']

        n_models = len(data.results)
        if n_models == 0:
            fig, ax0 = plt.subplots(figsize=(6, 4))
            ax0.text(0.5, 0.5, "No models to compare", ha='center', va='center')
            ax0.set_axis_off()
            return fig

        owns_figure = ax is None
        if owns_figure:
            fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 6))
            axes = np.atleast_1d(axes)
        else:
            fig = ax.get_figure()
            ax.axis('off')
            from matplotlib.gridspec import GridSpecFromSubplotSpec
            gs_sub = GridSpecFromSubplotSpec(1, n_models, subplot_spec=ax.get_subplotspec(), wspace=0.3)
            axes = np.array([fig.add_subplot(gs_sub[i]) for i in range(n_models)])

        frames = [self._report_frame(results, metrics) for results in data.results.values()]
        vmin = min(float(f.min().min()) for f in frames)
        vmax = max(float(f.max().max()) for f in frames)
        if vmin == vmax:
            vmin, vmax = min(vmin, 0.0), max(vmax, 1.0)

        # Plot each model's report
        for idx, (model_name, results) in enumerate(data.results.items()):
            ax_sub = axes[idx]
            self._single_report(ax_sub, results, metrics, vmin=vmin, vmax=vmax)
            ax_sub.set_title(model_name)
            ax_sub.set_xlabel('Metrics' if idx == 0 else '')
            ax_sub.set_ylabel('Classes' if idx == 0 else '')

        if owns_figure:
            fig.suptitle('Classification Reports Comparison', fontsize=14, fontweight='bold')
            fig.tight_layout()
            fig._tight_layout_applied = True

        return fig


# ---------------------------------------------------------------------
# Per-Class Performance Analysis
# ---------------------------------------------------------------------

class PerClassAnalysis(CompositeVisualization):
    """Detailed per-class performance analysis."""

    @property
    def name(self) -> str:
        return "per_class_analysis"

    @property
    def description(self) -> str:
        return "Analyze performance for each class separately"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, (ClassificationResults, MultiModelClassification))

    def __init__(self, config: PlotConfig, context: VisualizationContext):
        super().__init__(config, context)
        self.add_subplot("Class Distribution", self._plot_class_distribution)
        self.add_subplot("Per-Class Accuracy", self._plot_per_class_accuracy)
        self.add_subplot("Class Confusion", self._plot_class_confusion)
        self.add_subplot("Hardest Examples", self._plot_hardest_examples)

    def create_visualization(
            self,
            data: Any,
            ax: Optional[plt.Axes] = None,
            **kwargs
    ) -> plt.Figure:
        # Four panels fit a 2x2 grid; the inherited default (3 columns) would
        # leave two blank cells.
        if isinstance(data, MultiModelClassification) and not data.results:
            fig, ax0 = plt.subplots(figsize=(6, 4))
            ax0.text(0.5, 0.5, "No models to compare", ha='center', va='center')
            ax0.set_axis_off()
            return fig
        return super().create_visualization(data, ax=ax, layout=(2, 2), **kwargs)

    _axis_classes = staticmethod(_axis_classes)

    @staticmethod
    def _shown_result(data: Any, ax: plt.Axes) -> ClassificationResults:
        """The result a single-model panel draws; a multi-model panel names its model."""
        if isinstance(data, ClassificationResults):
            return data
        model_name, results = next(iter(data.results.items()))
        ax.text(0.02, 0.98, f'Model: {model_name}', transform=ax.transAxes,
                ha='left', va='top', fontsize=8, alpha=0.8)
        return results

    def _plot_class_distribution(self, ax: plt.Axes, data: Any, **kwargs):
        """Plot distribution of classes in predictions vs true."""

        results = self._shown_result(data, ax)
        labels, classes = _class_axis(results)
        n_classes = len(labels)

        y_true = np.asarray(results.y_true)
        y_pred = np.asarray(results.y_pred)

        # ``np.bincount`` requires non-negative ids. Negative labels (e.g. -1
        # for "ignore/unknown") are shifted up so they fall outside the class
        # axis slice and are excluded from the counts, matching the behaviour
        # of ``confusion_matrix`` (which drops labels absent from ``labels``).
        offset = 0
        if y_true.size and int(y_true.min()) < 0:
            offset = max(offset, -int(y_true.min()))
        if y_pred.size and int(y_pred.min()) < 0:
            offset = max(offset, -int(y_pred.min()))
        true_counts = np.bincount(
            y_true + offset, minlength=n_classes + offset
        )[offset : offset + n_classes]
        pred_counts = np.bincount(
            y_pred + offset, minlength=n_classes + offset
        )[offset : offset + n_classes]

        x = np.arange(n_classes)
        width = 0.35

        ax.bar(x - width / 2, true_counts, width, label='True', alpha=0.8)
        ax.bar(x + width / 2, pred_counts, width, label='Predicted', alpha=0.8)

        ax.set_xlabel('Class')
        ax.set_ylabel('Count')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha='right')
        legend_if_labelled(ax)
        ax.grid(True, alpha=0.3, axis='y')

    def _plot_per_class_accuracy(self, ax: plt.Axes, data: Any, **kwargs):
        """Plot accuracy for each class."""

        if isinstance(data, MultiModelClassification):
            all_results = list(data.results.items())
            if not all_results:
                ax.text(0.5, 0.5, "No models to compare", ha='center', va='center')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_ylim([0, 1])
                return
            n_classes = max(len(_class_axis(r)[0]) for _, r in all_results)
            # Prefer class_names from the first model that defines them.
            class_names = None
            for _, r in all_results:
                if r.class_names is not None:
                    class_names = r.class_names
                    break
            classes = _axis_classes(class_names, n_classes)
            for idx, (model_name, results) in enumerate(all_results):
                accuracies = self._calculate_per_class_accuracy(results, n_classes)
                color = self.config.color_scheme.get_model_color(model_name, idx)
                ax.plot(range(len(accuracies)), accuracies, 'o-',
                        label=model_name, color=color, linewidth=2)
        else:
            accuracies = self._calculate_per_class_accuracy(data)
            classes = _axis_classes(data.class_names, len(accuracies))
            # Labelled: an unlabelled bar would make the legend call below warn.
            ax.bar(
                range(len(accuracies)), accuracies, alpha=0.8, label='Per-class accuracy'
            )

        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.set_xlabel('Class')
        ax.set_ylabel('Accuracy')
        ax.set_ylim([0, 1])
        ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
        legend_if_labelled(ax)
        ax.grid(True, alpha=0.3)

    def _calculate_per_class_accuracy(
            self, results: ClassificationResults, n_classes: Optional[int] = None
    ) -> List[float]:
        """Calculate accuracy for each class id (0 for a class with no true samples)."""

        if n_classes is None:
            n_classes = len(_class_axis(results)[0])
        y_true = np.asarray(results.y_true)
        y_pred = np.asarray(results.y_pred)
        accuracies = []

        for class_id in range(n_classes):
            mask = y_true == class_id
            if mask.sum() > 0:
                accuracies.append((y_pred[mask] == class_id).sum() / mask.sum())
            else:
                accuracies.append(0)

        return accuracies

    def _plot_class_confusion(self, ax: plt.Axes, data: Any, **kwargs):
        """Plot which classes are confused with each other."""

        results = self._shown_result(data, ax)
        labels, classes = _class_axis(results)

        cm = confusion_matrix(results.y_true, results.y_pred, labels=labels)

        # Remove diagonal (correct predictions)
        cm_no_diag = cm.copy()
        np.fill_diagonal(cm_no_diag, 0)

        # Find most confused pairs
        confused_pairs = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if i != j and cm_no_diag[i, j] > 0:
                    confused_pairs.append((i, j, cm_no_diag[i, j]))

        confused_pairs.sort(key=lambda x: x[2], reverse=True)

        # Plot top confused pairs
        top_n = min(10, len(confused_pairs))
        if top_n > 0:
            pairs_labels = [f'{classes[p[0]]}→{classes[p[1]]}' for p in confused_pairs[:top_n]]
            values = [p[2] for p in confused_pairs[:top_n]]

            ax.barh(range(top_n), values, alpha=0.8)
            ax.set_yticks(range(top_n))
            ax.set_yticklabels(pairs_labels)
            # Rank #1 (most confused) at the top, not the bottom.
            ax.invert_yaxis()
            ax.set_xlabel('Number of Confusions')
            ax.set_title('Most Confused Class Pairs')
        else:
            ax.text(0.5, 0.5, 'No confusions found',
                    ha='center', va='center', transform=ax.transAxes)

        ax.grid(True, alpha=0.3, axis='x')

    def _plot_hardest_examples(self, ax: plt.Axes, data: Any, **kwargs):
        """Identify hardest examples based on prediction confidence."""

        results = self._shown_result(data, ax)

        if results.y_prob is not None:
            confidence = _confidence(results.y_prob)

            # Find incorrectly classified samples
            incorrect_mask = np.asarray(results.y_true) != np.asarray(results.y_pred)

            if incorrect_mask.sum() > 0:
                incorrect_confidence = confidence[incorrect_mask]

                # Plot distribution
                ax.hist(incorrect_confidence, bins=20, alpha=0.8, edgecolor='black')
                ax.set_xlabel('Prediction Confidence')
                ax.set_ylabel('Number of Misclassified Samples')
                ax.set_title('Confidence Distribution of Errors')
                ax.axvline(x=incorrect_confidence.mean(), color='r',
                           linestyle='--', label=f'Mean: {incorrect_confidence.mean():.2f}')
                legend_if_labelled(ax)
            else:
                ax.text(0.5, 0.5, 'No misclassifications found',
                        ha='center', va='center', transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, 'No probability data available',
                    ha='center', va='center', transform=ax.transAxes)

        ax.grid(True, alpha=0.3)


# ---------------------------------------------------------------------
# Error Analysis Dashboard
# ---------------------------------------------------------------------

class ErrorAnalysisDashboard(VisualizationPlugin):
    """Comprehensive error analysis dashboard."""

    supports_ax = False

    @property
    def name(self) -> str:
        return "error_analysis"

    @property
    def description(self) -> str:
        return "Detailed analysis of prediction errors"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, ClassificationResults)

    def create_visualization(
            self,
            data: ClassificationResults,
            ax: Optional[plt.Axes] = None,
            show_examples: bool = False,
            x_data: Optional[np.ndarray] = None,
            **kwargs
    ) -> plt.Figure:
        """Create error analysis dashboard (always on a figure of its own; ``ax`` is ignored)."""
        fig = plt.figure(figsize=(16, 12))
        gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

        # 1. Error rate by class
        ax1 = fig.add_subplot(gs[0, :])
        self._plot_error_rate_by_class(ax1, data)

        # 2. Confidence analysis for errors
        ax2 = fig.add_subplot(gs[1, 0])
        self._plot_error_confidence(ax2, data)

        # 3. Error types
        ax3 = fig.add_subplot(gs[1, 1])
        self._plot_error_types(ax3, data)

        # 4. Confusion hotspots
        ax4 = fig.add_subplot(gs[1, 2])
        self._plot_confusion_hotspots(ax4, data)

        # 5. Error examples (if data provided)
        if show_examples and x_data is not None:
            ax5_container = fig.add_subplot(gs[2, :])
            self._plot_error_examples(fig, ax5_container, data, x_data)
        else:
            # Summary statistics
            ax5 = fig.add_subplot(gs[2, :])
            self._plot_error_summary(ax5, data)

        model_name = data.model_name if data.model_name else "Model"
        fig.suptitle(f'Error Analysis - {model_name}', fontsize=16, fontweight='bold')

        return fig

    @staticmethod
    def _per_class_errors(data: ClassificationResults):
        """Return ``(names, error_rates, support)`` with one entry per class id."""
        labels, names = _class_axis(data)
        y_true = np.asarray(data.y_true)
        y_pred = np.asarray(data.y_pred)
        error_rates, support = [], []
        for class_id in labels:
            mask = y_true == class_id
            n = int(mask.sum())
            support.append(n)
            error_rates.append(float((y_pred[mask] != class_id).sum() / n) if n else 0.0)
        return names, error_rates, support

    def _plot_error_rate_by_class(self, ax: plt.Axes, data: ClassificationResults):
        """Plot error rate for each class."""

        classes, error_rates, support = self._per_class_errors(data)
        x = np.arange(len(classes))

        # Color bars by error rate
        colors = ['red' if e > 0.5 else 'orange' if e > 0.2 else 'green'
                  for e in error_rates]

        bars = ax.bar(x, error_rates, color=colors, alpha=0.7, edgecolor='black')

        # Add support as text
        for bar, sup in zip(bars, support):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height,
                    f'n={sup}', ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Class')
        ax.set_ylabel('Error Rate')
        ax.set_title('Error Rate by Class')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')

    def _plot_error_confidence(self, ax: plt.Axes, data: ClassificationResults):
        """Analyze confidence of errors."""

        if data.y_prob is None:
            ax.text(0.5, 0.5, 'No probability data',
                    ha='center', va='center', transform=ax.transAxes)
            return

        confidence = _confidence(data.y_prob)

        # Split by correct/incorrect
        correct_mask = np.asarray(data.y_true) == np.asarray(data.y_pred)

        ax.hist([confidence[correct_mask], confidence[~correct_mask]],
                bins=20, label=['Correct', 'Incorrect'],
                alpha=0.7, color=['green', 'red'])

        ax.set_xlabel('Prediction Confidence')
        ax.set_ylabel('Count')
        ax.set_title('Confidence Distribution')
        legend_if_labelled(ax)
        ax.grid(True, alpha=0.3)

    def _plot_error_types(self, ax: plt.Axes, data: ClassificationResults):
        """Categorize types of errors."""

        # Simple categorization based on confidence
        if data.y_prob is not None:
            confidence = _confidence(data.y_prob)
            incorrect_mask = np.asarray(data.y_true) != np.asarray(data.y_pred)

            if incorrect_mask.sum() > 0:
                incorrect_conf = confidence[incorrect_mask]

                # Categorize errors
                high_conf_errors = (incorrect_conf > 0.8).sum()
                med_conf_errors = ((incorrect_conf > 0.5) & (incorrect_conf <= 0.8)).sum()
                low_conf_errors = (incorrect_conf <= 0.5).sum()

                categories = ['High Conf\n(>0.8)', 'Med Conf\n(0.5-0.8)', 'Low Conf\n(≤0.5)']
                values = [high_conf_errors, med_conf_errors, low_conf_errors]
                colors = ['darkred', 'orange', 'yellow']

                ax.pie(values, labels=categories, colors=colors, autopct='%1.1f%%')
                ax.set_title('Error Types by Confidence')
            else:
                ax.text(0.5, 0.5, 'No errors found',
                        ha='center', va='center', transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, 'No probability data',
                    ha='center', va='center', transform=ax.transAxes)

    def _plot_confusion_hotspots(self, ax: plt.Axes, data: ClassificationResults):
        """Show hotspots in confusion matrix."""

        labels, classes = _class_axis(data)
        cm = confusion_matrix(data.y_true, data.y_pred, labels=labels)

        # Normalize by row (true class)
        cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)

        # Set diagonal to 0 to focus on errors
        np.fill_diagonal(cm_norm, 0)

        # Plot heatmap
        im = ax.imshow(cm_norm, cmap='Reds', aspect='auto')

        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)

        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Error Hotspots')

        ax.get_figure().colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def _plot_error_examples(
            self,
            fig: plt.Figure,
            ax_container: plt.Axes,
            data: ClassificationResults,
            x_data: np.ndarray
    ):
        """Show examples of errors within a container axis."""
        _, names = _class_axis(data)
        incorrect_mask = np.asarray(data.y_true) != np.asarray(data.y_pred)
        incorrect_indices = np.where(incorrect_mask)[0]

        ax_container.set_title('Error Examples')
        ax_container.axis('off')

        if len(incorrect_indices) > 0:
            # Show up to 10 examples
            n_examples = min(10, len(incorrect_indices))

            # Create a nested GridSpec within the container axis
            gs_sub = GridSpecFromSubplotSpec(1, n_examples, subplot_spec=ax_container.get_subplotspec())

            for i in range(n_examples):
                idx = incorrect_indices[i]
                ax_sub = fig.add_subplot(gs_sub[i])

                # Show the erroneous sample, handling image and tabular data.
                if len(x_data.shape) == 4:  # (N, H, W, C)
                    if x_data.shape[3] == 1:
                        ax_sub.imshow(x_data[idx, :, :, 0], cmap='gray')
                    elif x_data.shape[3] in (3, 4):
                        ax_sub.imshow(x_data[idx])
                    else:
                        # Unsupported channel count: cannot render as an image.
                        ax_sub.text(0.5, 0.5,
                                    f'Unsupported image channels: {x_data.shape[3]}',
                                    ha='center', va='center', transform=ax_sub.transAxes)
                        ax_sub.set_axis_off()
                elif len(x_data.shape) == 3:  # (N, H, W)
                    ax_sub.imshow(x_data[idx], cmap='gray')
                elif len(x_data.shape) == 2:  # (N, F) tabular: plot the feature row
                    ax_sub.plot(x_data[idx], color='blue', linewidth=1)
                    ax_sub.set_xlabel('Feature')
                    ax_sub.set_ylabel('Value')
                    ax_sub.grid(True, alpha=0.3)
                else:  # 1D or higher-dimensional: show a note
                    ax_sub.text(0.5, 0.5, 'Non-image data', ha='center', va='center',
                                transform=ax_sub.transAxes)
                    ax_sub.set_axis_off()

                true_label = names[int(data.y_true[idx])]
                pred_label = names[int(data.y_pred[idx])]

                ax_sub.set_title(f'T:{true_label}\nP:{pred_label}', fontsize=8)
                ax_sub.axis('off')
        else:
            ax_container.text(0.5, 0.5, 'No errors found',
                              ha='center', va='center', transform=ax_container.transAxes)

    def _plot_error_summary(self, ax: plt.Axes, data: ClassificationResults):
        """Show error summary statistics."""

        # Calculate metrics
        total_samples = len(data.y_true)
        total_errors = int((np.asarray(data.y_true) != np.asarray(data.y_pred)).sum())
        accuracy = accuracy_score(data.y_true, data.y_pred)

        # Per-class errors
        names, error_rates, support = self._per_class_errors(data)
        class_errors = [
            (names[i], int(round(rate * sup)), sup)
            for i, (rate, sup) in enumerate(zip(error_rates, support)) if sup > 0
        ]

        # Sort by error count
        class_errors.sort(key=lambda x: x[1], reverse=True)

        # Create summary text
        summary_text = textwrap.dedent(f"""
        ERROR SUMMARY
        =============
        Total Samples: {total_samples}
        Total Errors: {total_errors}
        Error Rate: {total_errors / total_samples:.2%}
        Accuracy: {accuracy:.2%}

        Top Error Classes:
        """)

        for i, (class_name, errors, support_n) in enumerate(class_errors[:5]):
            summary_text += f"\n  {i + 1}. {class_name}: {errors}/{support_n} errors ({errors / support_n:.1%})"

        ax.text(0.1, 0.9, summary_text, transform=ax.transAxes,
                fontsize=11, verticalalignment='top', family='monospace')
        ax.axis('off')
