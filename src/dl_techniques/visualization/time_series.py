"""
Time Series Forecasting Visualization Templates
==============================================

Ready-made templates for visualizing time series forecasting results,
including point forecasts, prediction intervals, and model performance.
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Optional, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .core import VisualizationPlugin, legend_if_labelled

# ---------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------


@dataclass
class TimeSeriesEvaluationResults:
    """
    Container for time series forecasting evaluation results.

    This structure holds all necessary data to visualize and compare
    model forecasts against ground truth.
    """
    # The complete test datasets
    all_inputs: np.ndarray  # Shape: (num_samples, input_length)
    all_true_forecasts: np.ndarray  # Shape: (num_samples, forecast_length)

    # Model predictions (can be optional)
    all_predicted_forecasts: Optional[np.ndarray] = None  # Point forecasts (e.g., median)
    all_predicted_quantiles: Optional[np.ndarray] = None  # Quantile forecasts

    # Metadata
    model_name: Optional[str] = "Model"
    quantile_levels: Optional[List[float]] = None


# ---------------------------------------------------------------------
# Time Series Visualization Templates
# ---------------------------------------------------------------------


class ForecastVisualization(VisualizationPlugin):
    """
    Comprehensive visualization for time series forecasts.

    This plugin can visualize point forecasts, probabilistic forecasts with
    quantile-based uncertainty bands, and compare them against the ground truth.
    It always draws several panels on a figure of its own, so it cannot be
    embedded in a dashboard cell (``supports_ax`` is False).
    """

    supports_ax = False

    @property
    def name(self) -> str:
        return "forecast_visualization"

    @property
    def description(self) -> str:
        return "Visualize time series forecasts with point and quantile predictions"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, TimeSeriesEvaluationResults)

    def create_visualization(
            self,
            data: TimeSeriesEvaluationResults,
            ax: Optional[plt.Axes] = None,
            num_samples: int = 6,
            plot_type: str = 'auto',  # 'auto', 'point', 'quantile'
            seed: Optional[int] = None,
            **kwargs
    ) -> plt.Figure:
        """
        Create the forecast visualization.

        Args:
            data: TimeSeriesEvaluationResults data container.
            ax: Ignored: this plugin creates its own multi-panel figure.
            num_samples: Number of random samples to plot.
            plot_type: ``'auto'`` plots quantile bands when both
                ``all_predicted_quantiles`` and ``quantile_levels`` exist, else
                point forecasts when present; ``'point'`` or ``'quantile'`` force one.
            seed: Seed of the generator that picks the samples (``None`` = fresh
                entropy). The global NumPy RNG is never touched.

        Raises:
            ValueError: ``plot_type='quantile'`` without quantiles and levels, or
                quantiles not shaped ``(num_samples, n_quantiles, horizon)``.
        """
        if data.all_inputs.shape[0] == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No data available for visualization.", ha='center')
            return fig

        # Validate sample-count alignment across all arrays up front.
        n_samples = data.all_inputs.shape[0]
        if data.all_true_forecasts.shape[0] != n_samples:
            raise ValueError(
                "all_inputs and all_true_forecasts must have the same number of "
                f"samples, got {n_samples} and {data.all_true_forecasts.shape[0]}")
        if (data.all_predicted_forecasts is not None
                and data.all_predicted_forecasts.shape[0] != n_samples):
            raise ValueError(
                "all_predicted_forecasts must have the same number of samples as "
                f"all_inputs, got {n_samples} and {data.all_predicted_forecasts.shape[0]}")
        if (data.all_predicted_quantiles is not None
                and data.all_predicted_quantiles.shape[0] != n_samples):
            raise ValueError(
                "all_predicted_quantiles must have the same number of samples as "
                f"all_inputs, got {n_samples} and {data.all_predicted_quantiles.shape[0]}")

        has_quantiles = (data.all_predicted_quantiles is not None
                         and data.quantile_levels is not None
                         and len(data.quantile_levels) > 0)
        if plot_type == 'auto':
            plot_type_to_use = 'quantile' if has_quantiles else 'point'
        else:
            plot_type_to_use = plot_type
        if plot_type_to_use == 'quantile' and not has_quantiles:
            raise ValueError(
                "plot_type='quantile' needs both all_predicted_quantiles and quantile_levels")

        levels, quantile_preds = None, None
        if plot_type_to_use == 'quantile':
            levels, quantile_preds = self._sorted_quantiles(data)

        # Create figure layout
        total_samples = data.all_inputs.shape[0]
        n_plot = max(1, min(num_samples, total_samples))
        cols = min(3, n_plot)
        rows = (n_plot + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
        axes = np.atleast_1d(axes).flatten()

        # Select random samples
        rng = np.random.default_rng(seed)
        sample_indices = rng.choice(total_samples, size=n_plot, replace=False)

        for i, sample_idx in enumerate(sample_indices):
            ax_sub = axes[i]
            input_seq = data.all_inputs[sample_idx]
            true_forecast = data.all_true_forecasts[sample_idx]
            input_len = len(input_seq)
            forecast_len = len(true_forecast)

            # Time axes
            input_x = np.arange(-input_len, 0)
            forecast_x = np.arange(0, forecast_len)

            # Plot input and true forecast
            ax_sub.plot(input_x, input_seq, color='blue', label='Input')
            ax_sub.plot(forecast_x, true_forecast, color='black', linewidth=2, label='True Forecast')
            ax_sub.axvline(x=0, color='gray', linestyle='--', alpha=0.7)

            # Plot predictions
            if plot_type_to_use == 'quantile':
                self._plot_quantiles(ax_sub, levels, quantile_preds[sample_idx], forecast_x)
            elif plot_type_to_use == 'point' and data.all_predicted_forecasts is not None:
                predicted_forecast = data.all_predicted_forecasts[sample_idx]
                ax_sub.plot(forecast_x, predicted_forecast, color='red', linewidth=2, label='Point Forecast')

            ax_sub.set_title(f'Sample {sample_idx}')
            legend_if_labelled(ax_sub)
            ax_sub.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(len(sample_indices), len(axes)):
            axes[i].set_visible(False)

        fig.suptitle(f'Forecast Visualization - {data.model_name}', fontsize=16)
        fig.tight_layout()
        return fig

    @staticmethod
    def _sorted_quantiles(data: TimeSeriesEvaluationResults):
        """Return ``(levels, predictions)`` with the levels ascending.

        ``predictions`` is ``(num_samples, n_quantiles, horizon)`` reordered to match.
        """
        levels = np.asarray(data.quantile_levels, dtype=float)
        preds = np.asarray(data.all_predicted_quantiles)
        horizon = data.all_true_forecasts.shape[1]
        expected = (data.all_inputs.shape[0], len(levels), horizon)
        if preds.shape != expected:
            raise ValueError(
                f"all_predicted_quantiles must be shaped (num_samples, n_quantiles, horizon) "
                f"= {expected}, got {preds.shape}")
        order = np.argsort(levels)
        return levels[order], preds[:, order, :]

    @staticmethod
    def _plot_quantiles(ax: plt.Axes, levels: np.ndarray, predictions: np.ndarray,
                        forecast_x: np.ndarray):
        """Shade nested bands and draw the median.

        ``levels`` is ascending and ``predictions`` is ``(n_quantiles, horizon)``.
        Levels below 0.5 are paired outermost-first with levels above 0.5; a level
        with no partner on the other side of the median gets no band.
        """
        colors = ['lightcoral', 'lightblue', 'lightgreen', 'orange']
        lower = [i for i, q in enumerate(levels) if q < 0.5]
        upper = [i for i, q in enumerate(levels) if q > 0.5][::-1]

        for band, (lo, hi) in enumerate(zip(lower, upper)):
            ax.fill_between(
                forecast_x, predictions[lo], predictions[hi],
                alpha=max(0.4 - band * 0.08, 0.1), color=colors[band % len(colors)],
                label=f'{levels[lo]:.2f}-{levels[hi]:.2f} Quantile'
            )

        # Median: the level closest to 0.5
        if levels.size == 0:
            return
        median_idx = int(np.argmin(np.abs(levels - 0.5)))
        label = 'Median Forecast' if abs(levels[median_idx] - 0.5) <= 0.05 \
            else f'Quantile {levels[median_idx]:.2f}'
        ax.plot(forecast_x, predictions[median_idx], label=label, color='red', linewidth=2)
