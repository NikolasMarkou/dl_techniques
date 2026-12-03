"""
Base Visualizer Interface

Abstract base class for all visualizers with centralized legend management.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from ..data_types import AnalysisResults
from ..config import AnalysisConfig
from ..utils import lighten_color
from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------

# A saved figure may not grow past this many pixels on a side. The largest figure
# the package makes is about 4,200 x 3,000 px; a tight bounding box beyond this means
# an artist sits far outside its axes (one such label produced a 4,215 x 18,346,848 px
# canvas and a 37 GB allocation).
MAX_FIGURE_SIDE_PIXELS = 30_000

# Legend styling constants
LEGEND_FONT_SIZE = 9
LEGEND_TITLE_FONT_SIZE = 11
LEGEND_MARKER_SIZE = 8
LEGEND_LINE_WIDTH = 2
LEGEND_ALPHA = 0.9
LEGEND_FRAME_ALPHA = 0.95
LEGEND_BORDER_WIDTH = 1

# Legend positioning constants - Reduced distance from plots
LEGEND_BBOX_X = 1.005  # Reduced from 1.02 to bring legend closer
LEGEND_BBOX_Y = 1.0
LEGEND_ANCHOR = 'upper left'

# ---------------------------------------------------------------------

class BaseVisualizer(ABC):
    """Abstract base class for all visualizers with centralized legend management."""

    def __init__(self, results: AnalysisResults, config: AnalysisConfig,
                 output_dir: Path, model_colors: Dict[str, str]):
        """
        Initialize the visualizer.

        Args:
            results: Analysis results to visualize
            config: Analysis configuration
            output_dir: Output directory for saving plots
            model_colors: Consistent color mapping for models
        """
        self.results = results
        self.config = config
        self.output_dir = output_dir
        self.model_colors = model_colors

        # Create consistent model ordering for all visualizers
        self.model_order = self._get_consistent_model_order()

    def _get_consistent_model_order(self) -> List[str]:
        """
        Get a consistent ordering of models across all visualizations.

        Returns:
            List of model names in consistent order (alphabetically sorted)
        """
        # Get all available models from different analysis results
        all_models = set()

        # Collect models from various analysis results
        if self.results.model_metrics:
            all_models.update(self.results.model_metrics.keys())
        if self.results.weight_stats:
            all_models.update(self.results.weight_stats.keys())
        if self.results.calibration_metrics:
            all_models.update(self.results.calibration_metrics.keys())
        if self.results.confidence_metrics:
            all_models.update(self.results.confidence_metrics.keys())
        if self.results.information_flow:
            all_models.update(self.results.information_flow.keys())
        if self.results.training_history:
            all_models.update(self.results.training_history.keys())
        if self.results.fisher_summary_per_model:
            all_models.update(self.results.fisher_summary_per_model.keys())
        # A spectral-only run has no other source of model names: without these the
        # spectral visualizer's legend (filtered against `model_order`) came out empty.
        if self.results.spectral_summary_per_model:
            all_models.update(self.results.spectral_summary_per_model.keys())
        if (self.results.spectral_analysis is not None
                and not self.results.spectral_analysis.empty):
            all_models.update(self.results.spectral_analysis['model_name'].unique())

        # Return alphabetically sorted list for consistency
        return sorted(list(all_models))

    def _create_figure_legend(self, fig: plt.Figure,
                            title: str = "Models",
                            include_all_models: bool = True,
                            specific_models: Optional[List[str]] = None) -> None:
        """
        Create a single legend for the entire figure with consistent model representation.

        Args:
            fig: The matplotlib figure to add the legend to
            title: Title for the legend
            include_all_models: Whether to include all available models or only those with data
            specific_models: Specific list of models to include in legend (overrides other options)
        """
        # Determine which models to include in legend.
        # DECISION plan-2026-10-05-analyzer-audit/F-087
        # `include_all_models` is a real, load-bearing parameter — this `else` is the ONLY
        # consumer of `False` — so it stays. What was wrong was the base default of
        # `_get_models_with_data`, which made this branch indistinguishable from the one
        # above it for any subclass that had not overridden it; that method is now
        # `@abstractmethod` (see below), so `False` is guaranteed to differ from `True`.
        if specific_models:
            models_to_include = [m for m in specific_models if m in self.model_order]
        elif include_all_models:
            models_to_include = self.model_order
        else:
            # Only include models that have data in current visualization
            models_to_include = self._get_models_with_data()

        if not models_to_include:
            logger.debug("No models available for legend creation")
            return

        # Create legend elements
        legend_elements = []
        for model_name in models_to_include:
            color = self.model_colors.get(model_name, '#333333')

            # Create a patch for the legend (circle marker with line color)
            legend_element = mpatches.Patch(
                facecolor=color,
                edgecolor='black',
                linewidth=LEGEND_BORDER_WIDTH,
                alpha=LEGEND_ALPHA,
                label=model_name
            )
            legend_elements.append(legend_element)

        # Add the legend to the figure
        legend = fig.legend(
            handles=legend_elements,
            title=title,
            bbox_to_anchor=(LEGEND_BBOX_X, LEGEND_BBOX_Y),
            loc=LEGEND_ANCHOR,
            fontsize=LEGEND_FONT_SIZE,
            title_fontsize=LEGEND_TITLE_FONT_SIZE,
            framealpha=LEGEND_FRAME_ALPHA,
            edgecolor='black',
            fancybox=True,
            shadow=True
        )

        # Style the legend title
        legend.get_title().set_fontweight('bold')

        logger.debug(f"Created figure legend with {len(legend_elements)} models")

    @abstractmethod
    def _get_models_with_data(self) -> List[str]:
        """
        Get the models that have data for THIS visualization, in ``model_order``.

        Every concrete visualizer overrides this, because "has data" is
        visualization-specific: a model can have calibration results and no spectral
        ones. It is abstract rather than defaulted for that reason — the old base
        implementation returned ``self.model_order`` (all models), which is what the
        ``include_all_models=True`` branch of :meth:`_create_legend` already does, so
        the base default could only ever return a model that has no data, under a name
        that claimed it did. Anything relying on the lenient default now has to say so
        explicitly.

        Returns:
            Model names with data for this visualization, ordered by ``model_order``.
        """

    def _top1_confidence(self, model_name: str) -> Optional[np.ndarray]:
        """The per-sample winning-class probability of a model, when it is defined.

        DECISION plan-2026-12-03-analyzer-audit/multilabel-visuals. A multi-label head has
        no single winning class, so ``compute_confidence_statistics`` publishes
        ``max_probability`` as an all-NaN vector (the key is present, so a bare
        ``'max_probability' in metrics`` test passes and the NaNs reach ``violinplot``).
        Callers must ask for the finite values instead and show "n/a" when there are none.

        Args:
            model_name: The model.

        Returns:
            The finite confidences, or None when the model has none (absent key, or an
            undefined, all-NaN, top-1 confidence).
        """
        metrics = self.results.confidence_metrics.get(model_name)
        if not metrics or 'max_probability' not in metrics:
            return None
        values = np.asarray(metrics['max_probability'], dtype=float)
        values = values[np.isfinite(values)]
        return values if values.size else None

    def _multilabel_models(self) -> List[str]:
        """Models whose calibration was scored under the multi-label convention.

        Returns:
            Model names, in the consistent model order.
        """
        return self._sort_models_consistently([
            name for name, metrics in self.results.calibration_metrics.items()
            if metrics.get('multilabel')
        ])

    def _get_model_color(self, model_name: str) -> str:
        """
        Get consistent color for a model.

        Args:
            model_name: Name of the model

        Returns:
            Hex color string for the model
        """
        return self.model_colors.get(model_name, '#333333')

    def _sort_models_consistently(self, models: List[str]) -> List[str]:
        """
        Sort a list of models according to the consistent ordering.

        Args:
            models: List of model names to sort

        Returns:
            Sorted list of model names
        """
        # Create ordering lookup
        order_lookup = {model: i for i, model in enumerate(self.model_order)}

        # Sort according to the consistent order
        return sorted(models, key=lambda x: order_lookup.get(x, float('inf')))

    @abstractmethod
    def create_visualizations(self) -> None:
        """Create all visualizations for this analyzer."""
        pass

    def _save_figure(self, fig: plt.Figure, name: str,
                     directory: Optional[Path] = None) -> None:
        """Save figure with configured settings.

        Args:
            fig: The figure.
            name: File stem; the extension comes from ``config.save_format``.
            directory: Target directory; defaults to ``output_dir``. Per-layer plots pass
                their own sub-directory instead of bypassing this method.
        """
        try:
            filepath = (directory or self.output_dir) / f"{name}.{self.config.save_format}"
            tight = fig.get_tightbbox()
            width_px = tight.width * self.config.dpi
            height_px = tight.height * self.config.dpi
            if max(width_px, height_px) > MAX_FIGURE_SIDE_PIXELS:
                raise ValueError(
                    f"figure {name!r} would be {width_px:.0f} x {height_px:.0f} px at "
                    f"dpi {self.config.dpi}, past the {MAX_FIGURE_SIDE_PIXELS} px limit; "
                    f"an artist lies far outside its axes"
                )
            fig.savefig(filepath, dpi=self.config.dpi, bbox_inches='tight',
                        facecolor='white', edgecolor='none', pad_inches=0.1)
            logger.info(f"Saved plot: {filepath}")
        except Exception as e:
            logger.error(f"Could not save figure {name}: {e}")

    def _lighten_color(self, color: str, factor: float) -> tuple:
        """Lighten a color by interpolating towards white."""
        return lighten_color(color, factor)