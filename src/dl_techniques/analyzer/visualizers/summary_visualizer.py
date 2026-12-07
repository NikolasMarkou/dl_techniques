"""
Summary Dashboard Visualization Module

Creates comprehensive summary dashboard with key insights across all analyses.
Provides an integrated view of model performance, training dynamics, calibration,
and confidence metrics in a single dashboard layout with centralized legend management.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from typing import List, Dict, Any, Optional
from matplotlib.figure import Figure


# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .base import BaseVisualizer
from ..utils import find_model_metric, truncate_model_name, format_metric
from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------

# Figure Layout Constants
FIGURE_SIZE = (14, 10)
GRID_HSPACE = 0.35
GRID_WSPACE = 0.25
GRID_HEIGHT_RATIOS = [1, 1]
GRID_WIDTH_RATIOS = [1.2, 1]
SUBPLOT_TOP = 0.93
SUBPLOT_BOTTOM = 0.07
SUBPLOT_LEFT = 0.08
SUBPLOT_RIGHT = 0.92  # Increased from 0.88 to bring plots closer to legend

# Text Styling Constants
TITLE_FONT_SIZE = 18
TABLE_FONT_SIZE = 5
TABLE_HEADER_FONT_SIZE = 9
NO_DATA_MESSAGE_FONT_SIZE = 12
ANNOTATION_FONT_SIZE = 8
EXPLANATORY_NOTE_FONT_SIZE = 7

# Table Styling Constants
TABLE_SCALE_X = 1
TABLE_SCALE_Y = 1.8
TABLE_CELL_HEIGHT = 0.08
TABLE_HEADER_COLOR = '#E8E8E8'
COLOR_LIGHTEN_FACTOR = 0.8

# Plot Styling Constants
SCATTER_SIZE_MEDIUM = 150
SCATTER_SIZE_SMALL = 50
ALPHA_HIGH = 0.8
ALPHA_MEDIUM = 0.6
ALPHA_LOW = 0.3
ALPHA_REFERENCE = 0.7
LINE_WIDTH_THICK = 2
LINE_WIDTH_MEDIUM = 1.5
GRID_LINE_WIDTH = 0.5

# Calibration Performance Constants
GOOD_ECE_THRESHOLD = 0.05
GOOD_BRIER_THRESHOLD = 0.15
CALIBRATION_AXIS_MIN = 0.0
# Multiclass Brier score is in [0, 2]; ECE is in [0, 1].
# Use adaptive limits based on data instead of hardcoded max.

# Annotation Position Constants
ANNOTATION_X_CENTER = 0.5
ANNOTATION_Y_CENTER = 0.5

# Violin Plot Constants
VIOLIN_ALPHA = 0.6
VIOLIN_EDGE_ALPHA = 0.8

# Largest ratio between the two principal-component spans for which an equal-aspect
# box is still meaningful. Above it the axes box would be squashed towards zero
# height, which is both unreadable and (at the limit) fatal to `savefig`. See D-033.
EQUAL_ASPECT_MAX_SPAN_RATIO = 1e3


# ---------------------------------------------------------------------

# DECISION plan-2026-09-02T062406-e2aa52ef/D-004
# The dashboard used to call `find_model_metric(..., 0.0)`, which turned the
# analyzer's deliberate `None` back into `0.0` and printed `accuracy 0.000 /
# loss 0.000` for a model that was never evaluated — silently undoing the
# sentinel removal one layer up, in the artifact a reader trusts most.
# Do NOT reintroduce a numeric default to keep the column formattable: a real
# `0.0` must stay printable as `0.000`, which is exactly why the ABSENCE needs a
# non-numeric rendering. See decisions.md D-004.
class SummaryVisualizer(BaseVisualizer):
    """
    Creates comprehensive summary dashboard visualization with centralized legend.

    This visualizer generates a 2x2 grid dashboard containing:
    1. Performance metrics table with training insights
    2. Model similarity plot based on weight PCA
    3. Confidence distribution profiles across models
    4. Calibration performance landscape comparison

    The dashboard adapts based on available data (e.g., training history presence).
    """

    def create_visualizations(self) -> None:
        """
        Create a comprehensive summary dashboard with training insights and single legend.

        Generates a 2x2 subplot layout containing key model analysis results.
        The layout dynamically adapts based on available analysis data.
        """
        # Create figure with optimized layout for dashboard presentation
        fig: Figure = plt.figure(figsize=FIGURE_SIZE)
        gs = plt.GridSpec(
            2, 2,
            figure=fig,
            hspace=GRID_HSPACE,
            wspace=GRID_WSPACE,
            height_ratios=GRID_HEIGHT_RATIOS,
            width_ratios=GRID_WIDTH_RATIOS
        )

        # Performance metrics table (top-left, wider for readability)
        ax1: Axes = fig.add_subplot(gs[0, 0])
        self._plot_performance_table(ax1)

        # Model similarity analysis (top-right)
        ax2: Axes = fig.add_subplot(gs[0, 1])
        self._plot_model_similarity(ax2)

        # Confidence distribution profiles (bottom-left)
        ax3: Axes = fig.add_subplot(gs[1, 0])
        self._plot_confidence_profile_summary(ax3)

        # Calibration performance comparison (bottom-right)
        ax4: Axes = fig.add_subplot(gs[1, 1])
        self._plot_calibration_performance_summary(ax4)

        # Add single figure-level legend
        models_with_data = self._get_models_with_data()
        if models_with_data:
            self._create_figure_legend(fig, title="Models", specific_models=models_with_data)

        # Configure overall dashboard styling
        plt.suptitle(
            'Model Analysis Summary Dashboard',
            fontsize=TITLE_FONT_SIZE,
            fontweight='bold'
        )
        fig.subplots_adjust(top=SUBPLOT_TOP, bottom=SUBPLOT_BOTTOM,
                            left=SUBPLOT_LEFT, right=SUBPLOT_RIGHT)

        # Save and cleanup
        if self.config.save_plots:
            self._save_figure(fig, 'summary_dashboard')
        plt.close(fig)

    def _get_models_with_data(self) -> List[str]:
        """Get models that have data in any of the analysis results."""
        models_with_data = set()

        # Collect models from various analysis results
        if hasattr(self.results, 'model_metrics') and self.results.model_metrics:
            models_with_data.update(self.results.model_metrics.keys())
        if hasattr(self.results, 'calibration_metrics') and self.results.calibration_metrics:
            models_with_data.update(self.results.calibration_metrics.keys())
        if hasattr(self.results, 'confidence_metrics') and self.results.confidence_metrics:
            models_with_data.update(self.results.confidence_metrics.keys())
        if hasattr(self.results, 'weight_pca') and self.results.weight_pca:
            if 'labels' in self.results.weight_pca:
                models_with_data.update(self.results.weight_pca['labels'])

        # Return sorted list for consistency
        return self._sort_models_consistently(list(models_with_data))

    def _plot_performance_table(self, ax: Axes) -> None:
        """
        Create a comprehensive performance table including training metrics.

        Args:
            ax: Matplotlib axes object for the table visualization.

        Notes:
            Table structure adapts based on training data availability:
            - With training data: Final Acc, Best Acc, Loss, ECE, Brier, Conv Speed, Overfit
            - Without training data: Accuracy, Loss, ECE, Brier Score, Mean Entropy
        """
        # Prepare table data structure with consistent model ordering
        table_data: List[List[str]] = []

        # Determine table headers based on available training metrics
        if (self.results.training_metrics and
                self.results.training_metrics.peak_performance):
            headers = [
                'Model', 'Final Acc', 'Best Acc', 'Loss',
                'ECE', 'Brier', 'Conv Speed', 'Overfit'
            ]
        else:
            headers = [
                'Model', 'Accuracy', 'Loss', 'ECE',
                'Brier Score', 'Mean Entropy'
            ]

        # Process each model's metrics using consistent ordering
        #
        # DECISION plan-2026-10-05-analyzer-audit/F-077
        # `row_data[0]` holds the DISPLAY name, but `_create_styled_table` used it as the
        # colour key too. `_get_model_color` looks the name up in `self.model_colors`,
        # which is keyed by the FULL name, so any model longer than 12 characters missed
        # and fell back to the literal '#333333' -- EVERY long-named model was drawn in
        # the same grey, and therefore indistinguishable, in a tool whose entire purpose is
        # comparing models. Two long names rendered identically rather than wrongly.
        #
        # The real name is carried alongside for styling. Do NOT "fix" this by
        # un-truncating the display cell: the truncation exists so the name does not
        # overflow the table.
        row_models: List[str] = []
        for model_name in self._sort_models_consistently(list(self.results.model_metrics.keys())):
            # truncate model name to never overflow from the table
            display_name = truncate_model_name(model_name)
            row_data: List[str] = [display_name]
            row_models.append(model_name)
            model_metrics: Dict[str, Any] = self.results.model_metrics.get(
                model_name, {}
            )

            if (self.results.training_metrics and
                    self.results.training_metrics.peak_performance):
                # Enhanced table with training insights
                self._add_training_metrics_to_row(
                    row_data, model_name, model_metrics
                )
            else:
                # Standard table without training data
                self._add_standard_metrics_to_row(
                    row_data, model_name, model_metrics
                )

            table_data.append(row_data)

        # Create and style the performance table. F-077: the display->real name map is
        # what lets a truncated row keep its model's colour.
        self._create_styled_table(ax, table_data, headers, row_models)

    def _add_training_metrics_to_row(
            self,
            row_data: List[str],
            model_name: str,
            model_metrics: Dict[str, Any]
    ) -> None:
        """
        Add training-specific metrics to table row.

        Args:
            row_data: List to append metric values to.
            model_name: Name of the current model.
            model_metrics: Dictionary containing model performance metrics.
        """
        # Final accuracy from evaluation
        accuracy_keys = [
            'accuracy', 'compile_metrics', 'val_accuracy',
            'categorical_accuracy', 'sparse_categorical_accuracy'
        ]
        final_acc = find_model_metric(model_metrics, accuracy_keys)
        row_data.append(format_metric(final_acc))

        # Best accuracy from training history
        peak_performance = self.results.training_metrics.peak_performance.get(
            model_name, {}
        )
        best_acc = peak_performance.get('val_accuracy')  # None if not available
        row_data.append(format_metric(best_acc))

        # Loss value
        loss = find_model_metric(model_metrics, ['loss'])
        row_data.append(format_metric(loss))

        # Calibration metrics
        calibration_metrics = self.results.calibration_metrics.get(
            model_name, {}
        )
        # DECISION plan-2026-10-31T180033-2faf890a/D-020
        # No calibration entry (the analysis failed or was off) prints 'n/a', never 0.0:
        # a default of 0.0 read as a perfectly calibrated model, and a per-pixel run whose
        # calibration raised showed ECE 0.000 / Brier 0.000. Do NOT restore `.get(.., 0.0)`.
        row_data.extend([
            format_metric(calibration_metrics.get('ece')),
            format_metric(calibration_metrics.get('brier_score')),
        ])

        # Training efficiency metrics
        # 'n/a' when the metric was not computed (no validation accuracy, no train loss),
        # never a default 0 / +0.000.
        conv_speed = self.results.training_metrics.epochs_to_convergence.get(model_name)
        overfit = self.results.training_metrics.overfitting_index.get(model_name)
        row_data.extend([
            'n/a' if conv_speed is None else f'{conv_speed}',
            format_metric(overfit, signed=True),
        ])

    def _add_standard_metrics_to_row(
            self,
            row_data: List[str],
            model_name: str,
            model_metrics: Dict[str, Any]
    ) -> None:
        """
        Add standard metrics to table row (without training data).

        Args:
            row_data: List to append metric values to.
            model_name: Name of the current model.
            model_metrics: Dictionary containing model performance metrics.
        """
        # Accuracy metric
        accuracy_keys = [
            'accuracy', 'compile_metrics', 'val_accuracy',
            'categorical_accuracy', 'sparse_categorical_accuracy'
        ]
        acc = find_model_metric(model_metrics, accuracy_keys)
        row_data.append(format_metric(acc))

        # Loss metric
        loss = find_model_metric(model_metrics, ['loss'])
        row_data.append(format_metric(loss))

        # Calibration metrics
        calibration_metrics = self.results.calibration_metrics.get(
            model_name, {}
        )
        # 'n/a' for a missing entry, as above (plan-2026-10-31T180033-2faf890a/D-020).
        row_data.extend([
            format_metric(calibration_metrics.get('ece')),
            format_metric(calibration_metrics.get('brier_score')),
        ])

        # Confidence entropy from confidence metrics
        confidence_metrics = self.results.confidence_metrics.get(
            model_name, {}
        )
        row_data.append(format_metric(confidence_metrics.get('mean_entropy')))

    def _create_styled_table(
            self,
            ax: Axes,
            table_data: List[List[str]],
            headers: List[str],
            row_models: Optional[List[str]] = None,
    ) -> None:
        """
        Create and style the performance metrics table.

        Args:
            ax: Matplotlib axes object for the table.
            table_data: 2D list containing table cell data.
            headers: List of column header strings.
            row_models: The FULL model name of each data row, in row order, for the
                colour lookup. Without it a truncated name misses ``self.model_colors``
                and every long-named model renders in the same fallback grey (F-077);
                keyed by row, so colliding truncated names stay distinct.
        """

        if not table_data:
            ax.text(
                ANNOTATION_X_CENTER, ANNOTATION_Y_CENTER,
                "No performance metrics available\n(Evaluation requires test data)",
                ha='center', va='center',
                transform=ax.transAxes,
                fontsize=NO_DATA_MESSAGE_FONT_SIZE
            )
            ax.set_title("Performance Metrics") # Still give the plot a title
            ax.axis('off')
            return # Exit early to prevent the crash

        # Create the table with proper positioning
        table = ax.table(
            cellText=table_data,
            colLabels=headers,
            cellLoc='center',
            loc='center',
            bbox=[0, 0, 1, 1]
        )

        # Configure table typography
        table.auto_set_font_size(False)
        table.set_fontsize(TABLE_FONT_SIZE)
        table.scale(TABLE_SCALE_X, TABLE_SCALE_Y)

        # Style header row with consistent formatting
        for i in range(len(headers)):
            header_cell = table[(0, i)]
            header_cell.set_facecolor(TABLE_HEADER_COLOR)
            header_cell.set_text_props(weight='bold', fontsize=TABLE_HEADER_FONT_SIZE)
            header_cell.set_height(TABLE_CELL_HEIGHT)

        # Style data rows with model-specific colors using consistent ordering
        for i, row_data in enumerate(table_data, 1):
            # F-077: the colour lookup needs the FULL model name; `row_data[0]` is the
            # truncated display string. The name is taken by ROW INDEX, not through a
            # display-name -> model map: two models whose truncated names collide
            # overwrote each other in that map and the first row took the second's colour.
            model_name = row_models[i - 1] if row_models else row_data[0]
            model_color = self._get_model_color(model_name)
            light_color = self._lighten_color(model_color, COLOR_LIGHTEN_FACTOR)

            # Apply styling to each cell in the row
            for j in range(len(headers)):
                cell = table[(i, j)]
                cell.set_facecolor(light_color)
                cell.set_height(TABLE_CELL_HEIGHT)

                # Configure text properties based on column type
                if j == 0:  # Model name column
                    cell.set_text_props(weight='bold', fontsize=TABLE_HEADER_FONT_SIZE)
                else:  # Metric columns
                    cell.set_text_props(fontsize=TABLE_FONT_SIZE)

        # Remove axes for clean table presentation
        ax.axis('off')

    def _plot_calibration_performance_summary(self, ax: Axes) -> None:
        """
        Plot calibration performance comparison using fixed thresholds.

        Args:
            ax: Matplotlib axes object for the calibration plot.

        Notes:
            Uses established calibration thresholds:
            - ECE < 0.05 (5%) indicates good calibration
            - Brier < 0.15 indicates good probabilistic performance
        """
        if not self.results.calibration_metrics:
            self._plot_no_data_message(
                ax,
                'No calibration data available',
                'Calibration Performance'
            )
            return

        # Extract calibration metrics for all models using consistent ordering
        # DECISION plan-2026-12-03-analyzer-audit/multilabel-visuals
        # A model without a top-1 ECE (`ece` is None for a multi-label head) has no
        # position on this landscape. It is left off and named in a note, never plotted
        # at a substituted 0.0: `metrics.get('ece', 0.0)` returns the stored None.
        models = []
        ece_values: List[float] = []
        brier_values: List[float] = []
        off_landscape: List[str] = []

        for model_name in self._sort_models_consistently(list(self.results.calibration_metrics.keys())):
            metrics = self.results.calibration_metrics[model_name]
            ece, brier = metrics.get('ece'), metrics.get('brier_score')
            if ece is None or brier is None:
                off_landscape.append(model_name)
                continue
            models.append(model_name)
            ece_values.append(ece)
            brier_values.append(brier)

        if not models:
            self._plot_no_data_message(
                ax,
                'n/a (multi-label head: no top-1 ECE)',
                'Calibration Performance'
            )
            return

        # Create scatter plot for ECE vs Brier Score comparison
        for i, model in enumerate(models):
            color = self._get_model_color(model)
            ax.scatter(
                ece_values[i], brier_values[i],
                s=SCATTER_SIZE_SMALL, color=color, alpha=ALPHA_HIGH,
                edgecolors='black', linewidth=LINE_WIDTH_MEDIUM
            )

        # Add reference lines for calibration quality assessment
        if ece_values and brier_values:
            self._add_calibration_reference_lines(ax)
            self._add_calibration_quadrant_labels(ax)

        if off_landscape:
            ax.text(0.99, 0.01, 'n/a (no top-1 ECE): ' + ', '.join(off_landscape),
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=7,
                    style='italic')

        # Configure plot aesthetics and labels
        ax.set_xlabel('Expected Calibration Error (ECE) - Lower is Better')
        ax.set_ylabel('Brier Score - Lower is Better')
        ax.set_title('Calibration Performance Landscape')
        # REMOVED: Individual legend - using figure-level legend
        ax.grid(True, which='both', linestyle='--', linewidth=GRID_LINE_WIDTH)

        # Set adaptive axis limits with margin for visibility.
        # ECE is in [0, 1]; multiclass Brier is in [0, 2].
        if ece_values and brier_values:
            ece_max = max(ece_values)
            brier_max = max(brier_values)
            ax.set_xlim(left=CALIBRATION_AXIS_MIN, right=max(1.0, ece_max * 1.1))
            ax.set_ylim(bottom=CALIBRATION_AXIS_MIN, top=max(1.0, brier_max * 1.1))
        else:
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)

    def _add_calibration_reference_lines(self, ax: Axes) -> None:
        """
        Add reference lines for calibration quality thresholds.

        Args:
            ax: Matplotlib axes object to add reference lines to.
        """
        # Add visual reference lines for performance benchmarks
        ax.axvline(
            GOOD_ECE_THRESHOLD,
            color='darkgreen',
            linestyle='--',
            alpha=ALPHA_REFERENCE,
            label=f'Good ECE (<{GOOD_ECE_THRESHOLD})'
        )
        ax.axhline(
            GOOD_BRIER_THRESHOLD,
            color='darkgreen',
            linestyle='--',
            alpha=ALPHA_REFERENCE,
            label=f'Good Brier (<{GOOD_BRIER_THRESHOLD})'
        )

    def _add_calibration_quadrant_labels(self, ax: Axes) -> None:
        """
        Add interpretative labels for calibration performance quadrants.

        Args:
            ax: Matplotlib axes object to add quadrant labels to.
        """
        # Good calibration and certainty quadrant
        ax.text(
            GOOD_ECE_THRESHOLD / 2, GOOD_BRIER_THRESHOLD / 2,
            'Good Calibration\nGood Certainty',
            ha='center', va='center', color='darkgreen',
            alpha=ALPHA_HIGH, fontsize=TABLE_FONT_SIZE, weight='bold'
        )

    def _plot_model_similarity(self, ax: Axes) -> None:
        """
        Plot model similarity based on weight space PCA analysis.

        Args:
            ax: Matplotlib axes object for the similarity plot.

        Notes:
            Visualizes models in 2D PCA space of concatenated weight statistics.
            Distance between points indicates similarity in weight distributions.
        """
        if not self.results.weight_pca:
            self._plot_no_data_message(
                ax,
                'No weight PCA data available',
                'Model Similarity (Weight Space)'
            )
            return

        # Extract PCA results
        components = self.results.weight_pca['components']
        labels = self.results.weight_pca['labels']
        explained_var = self.results.weight_pca['explained_variance']

        # Validate PCA component dimensionality
        if len(components) == 0 or len(components[0]) < 2:
            self._plot_no_data_message(
                ax,
                'Insufficient PCA components for visualization',
                'Model Similarity (Weight Space)'
            )
            return

        # Create scatter plot with model-specific colors using consistent ordering
        sorted_indices = [labels.index(model) for model in self._sort_models_consistently(labels) if model in labels]

        for idx in sorted_indices:
            label = labels[idx]
            comp = components[idx]
            color = self._get_model_color(label)
            ax.scatter(
                comp[0], comp[1], c=[color],
                s=SCATTER_SIZE_MEDIUM, alpha=ALPHA_HIGH,
                edgecolors='black', linewidth=LINE_WIDTH_THICK
            )

            # Add connecting lines to origin for reference
            ax.plot(
                [0, comp[0]], [0, comp[1]],
                '--', color=color, alpha=ALPHA_LOW
            )

        # Mark origin point
        ax.scatter(0, 0, c='black', s=SCATTER_SIZE_SMALL, marker='x')

        # Configure plot labels and styling
        # `explained_variance` is None when every model's fingerprint is
        # identical, so the fraction of variance explained is undefined (0/0).
        # Label the axis honestly rather than formatting a NaN as 'nan%'.
        if explained_var is None:
            ax.set_xlabel('PC1 (n/a)')
            ax.set_ylabel('PC2 (n/a)')
        else:
            ax.set_xlabel(f'PC1 ({explained_var[0]:.1%})')
            ax.set_ylabel(
                f'PC2 ({explained_var[1]:.1%})' if len(explained_var) > 1 else 'PC2'
            )
        ax.set_title('Model Similarity (Concatenated Weight Statistics)')
        # REMOVED: Individual legend - using figure-level legend
        ax.grid(True, alpha=ALPHA_LOW)

        # DECISION plan-2026-09-01T225724-e79ad4bd/D-033
        # Equal aspect is requested ONLY when both principal components actually span
        # a range. Do NOT restore the unconditional
        # `ax.set_aspect('equal', adjustable='box')`: with `adjustable='box'` a zero
        # PC2 span collapses the AXES BOX to zero height, `transAxes` becomes singular,
        # and matplotlib raises `LinAlgError: Singular matrix` from
        # `_update_title_position` during `savefig` — losing the WHOLE dashboard, not
        # just this panel. A PCA over exactly two models always has zero PC2 spread
        # (two points span rank 1), so the two-model case — the commonest comparison
        # this package exists for — lost `summary_dashboard.png` on every run.
        # See decisions.md D-033.
        xs = [0.0] + [float(components[idx][0]) for idx in sorted_indices]
        ys = [0.0] + [float(components[idx][1]) for idx in sorted_indices]
        pc1_span = max(xs) - min(xs)
        pc2_span = max(ys) - min(ys)
        spans = sorted((pc1_span, pc2_span))
        if spans[0] > 0.0 and spans[1] / spans[0] <= EQUAL_ASPECT_MAX_SPAN_RATIO:
            ax.set_aspect('equal', adjustable='box')
        else:
            logger.debug(
                "Model similarity plot: the principal components are not commensurate "
                f"(PC1 span {pc1_span:g}, PC2 span {pc2_span:g}); leaving the default "
                "aspect so the axes box keeps a usable height."
            )

    def _plot_confidence_profile_summary(self, ax: Axes) -> None:
        """
        Plot confidence distribution summary across models.

        Args:
            ax: Matplotlib axes object for the confidence profile plot.

        Notes:
            Uses violin plots to show confidence distribution shapes.
            Includes mean annotations for quick comparison.
        """
        # Prepare confidence data for visualization using consistent ordering
        confidence_data: List[Dict[str, Any]] = []

        undefined: List[str] = []
        for model_name in self._sort_models_consistently(list(self.results.confidence_metrics.keys())):
            confidences = self._top1_confidence(model_name)
            if confidences is None:
                logger.warning(
                    f"No top-1 confidence for model {model_name}"
                )
                undefined.append(model_name)
                continue

            # Extract confidence values for this model
            for conf in confidences:
                confidence_data.append({
                    'Model': model_name,
                    'Confidence': conf
                })

        if confidence_data:
            self._create_confidence_violin_plot(ax, confidence_data)
        else:
            multilabel_only = bool(undefined) and set(undefined) <= set(self._multilabel_models())
            self._plot_no_data_message(
                ax,
                'n/a (multi-label head: no single winning class)' if multilabel_only
                else 'No confidence data available',
                'Confidence Distribution Profiles'
            )

    def _create_confidence_violin_plot(
            self,
            ax: Axes,
            confidence_data: List[Dict[str, Any]]
    ) -> None:
        """
        Create violin plot for confidence distributions.

        Args:
            ax: Matplotlib axes object for the violin plot.
            confidence_data: List of dictionaries containing model confidence data.
        """
        df = pd.DataFrame(confidence_data)
        model_order = self._sort_models_consistently(list(df['Model'].unique()))

        # Create violin plot with distribution statistics
        confidence_arrays = [df[df['Model'] == m]['Confidence'].values for m in model_order]
        try:
            parts = ax.violinplot(
                confidence_arrays,
                positions=range(len(model_order)),
                showmeans=True,
                showmedians=True
            )
        except (np.linalg.LinAlgError, ValueError) as e:
            logger.warning(f"Violin plot failed (likely zero-variance data): {e}. Falling back to box plot.")
            ax.boxplot(confidence_arrays, positions=range(len(model_order)), showmeans=True)
            ax.set_ylabel('Confidence (Max Probability)')
            ax.set_title('Confidence Distribution Profiles (Box Plot Fallback)')
            ax.grid(True, alpha=ALPHA_LOW, axis='y')
            ax.set_xticks([])
            ax.set_xlabel('')
            return

        # Style violin plots with model-specific colors
        for i, model in enumerate(model_order):
            color = self._get_model_color(model)
            parts['bodies'][i].set_facecolor(color)
            parts['bodies'][i].set_alpha(VIOLIN_ALPHA)

        # Style violin plot components
        for partname in ['cmeans', 'cmaxes', 'cmins', 'cbars', 'cmedians']:
            if partname in parts:
                parts[partname].set_color('black')
                parts[partname].set_alpha(VIOLIN_EDGE_ALPHA)

        # Remove the x-axis labels and ticks. The dashboard uses a shared legend.
        ax.set_xticks([])
        ax.set_xlabel('') # Clear the x-axis label

        # Add mean confidence annotations for quick reference
        for i, model in enumerate(model_order):
            model_data = df[df['Model'] == model]['Confidence']
            mean_conf = model_data.mean()
            ax.text(
                i, mean_conf, f'{mean_conf:.3f}',
                ha='center', va='bottom', fontsize=ANNOTATION_FONT_SIZE,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=ALPHA_HIGH)
            )

        # Configure plot styling and labels
        ax.set_ylabel('Confidence (Max Probability)')
        ax.set_title('Confidence Distribution Profiles')
        ax.grid(True, alpha=ALPHA_LOW, axis='y')

        # Removed model mapping annotation

    def _plot_no_data_message(
            self,
            ax: Axes,
            message: str,
            title: str
    ) -> None:
        """
        Display a standardized no-data message on an axes.

        Args:
            ax: Matplotlib axes object to display message on.
            message: Text message to display.
            title: Title for the subplot.
        """
        ax.text(
            ANNOTATION_X_CENTER, ANNOTATION_Y_CENTER, message,
            ha='center', va='center',
            transform=ax.transAxes, fontsize=NO_DATA_MESSAGE_FONT_SIZE
        )
        ax.set_title(title)
        ax.axis('off')