"""
Regression Visualization Templates
==================================

Ready-made templates for analyzing regression models, including
residual analysis, prediction error plots, and normality checks.
"""

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import scipy.stats as stats
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Tuple, Union
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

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
class RegressionResults:
    """Container for regression evaluation results.

    ``feature_names`` is carried metadata for callers; no plugin reads it.
    """

    y_true: np.ndarray
    y_pred: np.ndarray
    model_name: Optional[str] = None
    feature_names: Optional[List[str]] = None

    def __post_init__(self):
        # Ensure arrays are flat
        self.y_true = np.array(self.y_true).flatten()
        self.y_pred = np.array(self.y_pred).flatten()


@dataclass
class MultiModelRegression:
    """Container for comparing multiple regression models."""

    results: Dict[str, RegressionResults]
    dataset_name: Optional[str] = None


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

def _iter_models(
        data: Union[RegressionResults, MultiModelRegression]
) -> List[Tuple[str, RegressionResults]]:
    """``[(name, results)]`` for either container."""
    if isinstance(data, MultiModelRegression):
        return list(data.results.items())
    return [(data.model_name or "Model", data)]


def _lowess(x: np.ndarray, y: np.ndarray, frac: float = 2.0 / 3.0,
            n_grid: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    """Locally weighted linear regression (tricube weights) on a grid.

    A small numpy implementation so ``lowess=True`` does not depend on the
    optional ``statsmodels`` package (which ``seaborn.residplot(lowess=True)``
    needs and which is not installed). It has no robustness iterations.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    grid = np.linspace(x.min(), x.max(), n_grid)
    smooth = np.empty_like(grid)
    if n < 3:
        # Too few points for a local linear fit; fall back to linear
        # interpolation instead of over-running ``np.argpartition``.
        return grid, np.interp(grid, x, y)
    k = max(3, min(n, int(np.ceil(frac * n))))
    for i, x0 in enumerate(grid):
        dist = np.abs(x - x0)
        idx = np.argpartition(dist, k - 1)[:k]
        h = dist[idx].max()
        h = h if h > 0 else 1.0
        w = (1 - (dist[idx] / h) ** 3) ** 3
        sw = np.sqrt(np.clip(w, 0, None))
        if sw.sum() <= 0:
            # All neighbours sit at the bandwidth edge so every tricube weight
            # vanishes; fall back to the local mean rather than returning 0.0.
            smooth[i] = float(np.mean(y[idx]))
            continue
        design = np.stack([np.ones(k), x[idx] - x0], axis=1) * sw[:, None]
        coef, *_ = np.linalg.lstsq(design, y[idx] * sw, rcond=None)
        smooth[i] = coef[0]
    return grid, smooth


def _accepts_either(data: Any) -> bool:
    return isinstance(data, (RegressionResults, MultiModelRegression))


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² score that returns ``nan`` instead of warning on < 2 samples."""
    if len(y_true) < 2:
        return float('nan')
    return r2_score(y_true, y_pred)


# ---------------------------------------------------------------------
# Prediction Error Templates
# ---------------------------------------------------------------------

class PredictionErrorVisualization(VisualizationPlugin):
    """Visualize Predicted vs. Actual values."""

    @property
    def name(self) -> str:
        return "prediction_error"

    @property
    def description(self) -> str:
        return "Scatter plot of Predicted vs Actual values (Identity Plot)"

    def can_handle(self, data: Any) -> bool:
        return _accepts_either(data)

    def create_visualization(
            self,
            data: Union[RegressionResults, MultiModelRegression],
            ax: Optional[plt.Axes] = None,
            show_identity: bool = True,
            **kwargs
    ) -> plt.Figure:
        """
        Create prediction error visualization.

        Args:
            data: Regression results (one model, or several overlaid)
            ax: Optional matplotlib axes
            show_identity: Whether to show the perfect prediction line (y=x)
        """
        fig, ax = self._resolve_axes(ax, figsize=self.config.fig_size)
        models = _iter_models(data)
        single = isinstance(data, RegressionResults)
        if not models:
            ax.text(0.5, 0.5, "No models to compare", ha='center', va='center')
            ax.set_axis_off()
            return fig

        for idx, (name, res) in enumerate(models):
            r2 = _safe_r2(res.y_true, res.y_pred)
            r2_str = f'{r2:.3f}' if np.isfinite(r2) else 'N/A'
            color = (self.config.color_scheme.primary if single
                     else self.config.color_scheme.get_model_color(name, idx))
            label = 'Predictions' if single else f'{name} ($R^2$={r2_str})'
            ax.scatter(res.y_true, res.y_pred, alpha=0.6,
                       color=color, edgecolor='white', linewidth=0.5, label=label)

        if show_identity:
            min_val = min(min(r.y_true.min(), r.y_pred.min()) for _, r in models)
            max_val = max(max(r.y_true.max(), r.y_pred.max()) for _, r in models)
            padding = (max_val - min_val) * 0.05
            line_range = [min_val - padding, max_val + padding]
            ax.plot(line_range, line_range, 'k--', alpha=0.7, label='Perfect Fit')

        ax.set_xlabel('True Values')
        ax.set_ylabel('Predicted Values')
        if single:
            r2 = _safe_r2(data.y_true, data.y_pred)
            r2_str = f'{r2:.3f}' if np.isfinite(r2) else 'N/A'
            ax.set_title(f'Prediction Error - {models[0][0]} ($R^2$={r2_str})')
        else:
            ax.set_title('Prediction Error')

        legend_if_labelled(ax)
        ax.grid(True, alpha=0.3)

        return fig


# ---------------------------------------------------------------------
# Residual Analysis Templates
# ---------------------------------------------------------------------

class ResidualsPlotVisualization(VisualizationPlugin):
    """Visualize residuals against predicted values."""

    @property
    def name(self) -> str:
        return "residuals_plot"

    @property
    def description(self) -> str:
        return "Plot residuals vs predicted values to check for heteroscedasticity"

    def can_handle(self, data: Any) -> bool:
        return _accepts_either(data)

    def create_visualization(
            self,
            data: Union[RegressionResults, MultiModelRegression],
            ax: Optional[plt.Axes] = None,
            lowess: bool = False,
            **kwargs
    ) -> plt.Figure:
        """
        Create residuals plot.

        Args:
            data: Regression results (one model, or several overlaid)
            ax: Optional matplotlib axes
            lowess: If True, draws a locally weighted regression line (useful for
                    detecting non-linearity); see :func:`_lowess`
        """
        fig, ax = self._resolve_axes(ax, figsize=self.config.fig_size)
        models = _iter_models(data)
        single = isinstance(data, RegressionResults)

        for idx, (name, res) in enumerate(models):
            residuals = res.y_true - res.y_pred
            color = (self.config.color_scheme.secondary if single
                     else self.config.color_scheme.get_model_color(name, idx))
            label = None if single else name

            ax.scatter(res.y_pred, residuals, alpha=0.6,
                       color=color, edgecolor='white', linewidth=0.5, label=label)

            if lowess:
                grid, smooth = _lowess(res.y_pred, residuals)
                ax.plot(grid, smooth, color='red' if single else color, linewidth=2)

        ax.axhline(0, color='black', linestyle='--', linewidth=1)

        ax.set_xlabel('Predicted Values')
        ax.set_ylabel('Residuals')
        ax.set_title('Residuals vs Predicted')
        if not single:
            legend_if_labelled(ax)
        ax.grid(True, alpha=0.3)

        return fig


class ResidualDistributionVisualization(VisualizationPlugin):
    """Visualize the distribution of residuals."""

    @property
    def name(self) -> str:
        return "residual_distribution"

    @property
    def description(self) -> str:
        return "Histogram and KDE of residuals to check normality"

    def can_handle(self, data: Any) -> bool:
        return _accepts_either(data)

    def create_visualization(
            self,
            data: Union[RegressionResults, MultiModelRegression],
            ax: Optional[plt.Axes] = None,
            bins: int = 30,
            **kwargs
    ) -> plt.Figure:
        """Create residual distribution plot (models overlaid in multi-model mode)."""
        fig, ax = self._resolve_axes(ax, figsize=self.config.fig_size)
        models = _iter_models(data)
        single = isinstance(data, RegressionResults)

        for idx, (name, res) in enumerate(models):
            residuals = res.y_true - res.y_pred
            color = (self.config.color_scheme.info if single
                     else self.config.color_scheme.get_model_color(name, idx))

            # Plot Histogram
            sns.histplot(residuals, kde=True, bins=bins, ax=ax,
                         color=color, edgecolor='black', alpha=0.6 if single else 0.4,
                         label=None if single else name)

            # Add mean line
            mean_res = np.mean(residuals)
            mean_label = f'Mean: {mean_res:.3f}' if single else f'{name} mean: {mean_res:.3f}'
            ax.axvline(mean_res, color='red' if single else color, linestyle='--', label=mean_label)

        ax.set_xlabel('Residual Value')
        ax.set_ylabel('Frequency')
        ax.set_title('Residual Distribution')
        legend_if_labelled(ax)
        ax.grid(True, alpha=0.3)

        return fig


class QQPlotVisualization(VisualizationPlugin):
    """Q-Q Plot to check for normality of residuals."""

    @property
    def name(self) -> str:
        return "qq_plot"

    @property
    def description(self) -> str:
        return "Quantile-Quantile plot of residuals"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, RegressionResults)

    def create_visualization(
            self,
            data: RegressionResults,
            ax: Optional[plt.Axes] = None,
            **kwargs
    ) -> plt.Figure:
        """Create Q-Q plot."""
        fig, ax = self._resolve_axes(ax, figsize=self.config.fig_size)

        residuals = data.y_true - data.y_pred

        # Compute the quantiles and draw them ourselves, so the styled artists are
        # exactly the ones this plot added (probplot(plot=ax) leaves no handle).
        (osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
        ax.plot(osm, osr, linestyle='none', marker='o', alpha=0.6,
                markerfacecolor=self.config.color_scheme.primary, markeredgecolor='white')
        ax.plot(osm, slope * osm + intercept, color='red')

        ax.set_xlabel('Theoretical Quantiles')
        ax.set_ylabel('Ordered Values')
        ax.set_title('Q-Q Plot (Residuals)')
        ax.grid(True, alpha=0.3)

        return fig


# ---------------------------------------------------------------------
# Composite Dashboard
# ---------------------------------------------------------------------

class RegressionEvaluationDashboard(CompositeVisualization):
    """Comprehensive regression analysis dashboard."""

    @property
    def name(self) -> str:
        return "regression_dashboard"

    @property
    def description(self) -> str:
        return "4-plot dashboard for regression analysis"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, RegressionResults)

    def __init__(self, config: PlotConfig, context: VisualizationContext):
        super().__init__(config, context)
        self.add_subplot("Prediction Error", self._plot_pred_error)
        self.add_subplot("Residuals vs Predicted", self._plot_residuals)
        self.add_subplot("Residual Distribution", self._plot_dist)
        self.add_subplot("Q-Q Plot", self._plot_qq)

    def _plot_pred_error(self, ax: plt.Axes, data: RegressionResults, **kwargs):
        """Wrapper for PredictionErrorVisualization."""
        viz = PredictionErrorVisualization(self.config, self.context)
        viz.create_visualization(data, ax=ax, **kwargs)

    def _plot_residuals(self, ax: plt.Axes, data: RegressionResults, **kwargs):
        """Wrapper for ResidualsPlotVisualization."""
        viz = ResidualsPlotVisualization(self.config, self.context)
        viz.create_visualization(data, ax=ax, lowess=True, **kwargs)

    def _plot_dist(self, ax: plt.Axes, data: RegressionResults, **kwargs):
        """Wrapper for ResidualDistributionVisualization."""
        viz = ResidualDistributionVisualization(self.config, self.context)
        viz.create_visualization(data, ax=ax, **kwargs)

    def _plot_qq(self, ax: plt.Axes, data: RegressionResults, **kwargs):
        """Wrapper for QQPlotVisualization."""
        viz = QQPlotVisualization(self.config, self.context)
        viz.create_visualization(data, ax=ax, **kwargs)

    def create_visualization(
            self,
            data: RegressionResults,
            ax: Optional[plt.Axes] = None,
            **kwargs
    ) -> plt.Figure:
        """
        Create the 2x2 composite and add a metrics line.

        On a figure of its own the line is the suptitle; inside a dashboard cell
        (``ax`` given) it titles that cell, so the host figure is left alone.
        """
        # Create the standard composite layout (2x2)
        fig = super().create_visualization(data, ax=ax, layout=(2, 2), **kwargs)

        rmse = np.sqrt(mean_squared_error(data.y_true, data.y_pred))
        mae = mean_absolute_error(data.y_true, data.y_pred)
        r2 = _safe_r2(data.y_true, data.y_pred)
        r2_str = f'{r2:.4f}' if np.isfinite(r2) else 'N/A'

        metrics_text = (f"Model: {data.model_name or 'Unknown'} | "
                        f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2_str}")

        if ax is None:
            fig.suptitle(f"Regression Analysis Dashboard\n{metrics_text}",
                         fontsize=14, fontweight='bold')
            # Adjust layout to make room for the larger title
            fig.tight_layout(rect=[0, 0.03, 1, 0.92])
            fig._tight_layout_applied = True
        else:
            ax.set_title(f"Regression Analysis Dashboard\n{metrics_text}", fontsize=11)

        return fig
