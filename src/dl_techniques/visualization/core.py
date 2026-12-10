"""
Visualization Framework Core Module
====================================

A modular, extensible visualization framework for machine learning experiments.
Provides a plugin-based architecture for creating various types of visualizations
with ready-made templates and full customization support.
"""

from __future__ import annotations


import json
import logging
import contextlib
import warnings
import seaborn as sns
import numpy as np
from cycler import cycler
from enum import Enum
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union, Callable, Type

# The base look (seaborn whitegrid + husl palette) is applied by
# ``base_style_context`` only (``PlotConfig.style_context`` builds on it).
# Importing this module must not mutate the process-wide matplotlib/seaborn state.
BASE_STYLE = 'seaborn-v0_8-whitegrid'
BASE_PALETTE = 'husl'

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger


# DECISION plan-2026-12-10T072556-dd446df6/D-006: the base look is a context, never
# an import-time plt.style.use (c28d6d69f removed that leak on purpose: importing a
# library must not restyle the host's figures). A figure that must keep this look
# (train.topolm.plotting: tick-free colour bar, Liberation Sans, husl first line, all
# pinned) wraps its own drawing in this context. Do not reintroduce the global call
# to make such figures right again, and do not copy the style/palette pair into a
# second helper.
@contextlib.contextmanager
def base_style_context():
    """Apply the base look (``BASE_STYLE`` + the ``BASE_PALETTE`` colour cycle).

    The one home of the look ``plt.style.use`` + ``sns.set_palette`` used to set
    at import time. Callers wrap the code that builds AND saves a figure in it (or
    decorate the drawing function with ``@base_style_context()``), so the figure
    does not depend on the host process's rc state. Takes no arguments, yields
    nothing, raises nothing of its own, and restores every rc value it changed on
    exit. Users: :meth:`PlotConfig.style_context`, ``train.topolm.plotting``.
    """
    palette = cycler(color=sns.color_palette(BASE_PALETTE).as_hex())
    with plt.style.context(BASE_STYLE):
        with plt.rc_context({'axes.prop_cycle': palette}):
            yield

# ---------------------------------------------------------------------
# Configuration Classes
# ---------------------------------------------------------------------

class PlotStyle(Enum):
    """Available plot styles."""
    MINIMAL = "minimal"
    SCIENTIFIC = "scientific"
    DARK = "dark"
    PRESENTATION = "presentation"
    PUBLICATION = "publication"


@dataclass
class ColorScheme:
    """Color scheme configuration for visualizations."""

    primary: str = "#1f77b4"
    secondary: str = "#ff7f0e"
    success: str = "#2ca02c"
    warning: str = "#d62728"
    info: str = "#9467bd"
    background: str = "#ffffff"
    grid: str = "#e0e0e0"
    text: str = "#333333"

    # Model/experiment specific colors
    model_colors: Dict[str, str] = field(default_factory=dict)

    # Categorical palette for multiple items
    palette: List[str] = field(default_factory=lambda: [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
    ])

    def get_model_color(self, model_name: str, index: int = 0) -> str:
        """Get color for a specific model."""
        if model_name in self.model_colors:
            return self.model_colors[model_name]
        return self.palette[index % len(self.palette)]


@dataclass
class PlotConfig:
    """Configuration for plot appearance and behavior.

    The font fields default to ``None``, meaning "use the size of the chosen
    :class:`PlotStyle`". A value set here overrides the style.
    """

    # Figure settings
    fig_size: Tuple[float, float] = (12, 8)
    save_dpi: int = 300

    # Style settings
    style: PlotStyle = PlotStyle.SCIENTIFIC
    color_scheme: ColorScheme = field(default_factory=ColorScheme)

    # Font settings (None = take the value from ``style``)
    font_family: Optional[str] = None
    title_fontsize: Optional[float] = None
    label_fontsize: Optional[float] = None
    tick_fontsize: Optional[float] = None
    legend_fontsize: Optional[float] = None

    # Layout settings
    tight_layout: bool = True

    # Save settings
    save_format: str = "png"
    transparent_background: bool = False
    bbox_inches: str = "tight"

    def get_style_params(self) -> Dict[str, Any]:
        """Get matplotlib rcParams for the configured style.

        The style's own values are applied first; only the font fields the caller
        set explicitly override them.
        """
        base_fonts = {
            'axes.titlesize': 16,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
        }
        style_map = {
            PlotStyle.MINIMAL: {
                **base_fonts,
                'axes.spines.top': False,
                'axes.spines.right': False,
                'axes.grid': False,
                'xtick.top': False,
                'ytick.right': False,
            },
            PlotStyle.SCIENTIFIC: {
                **base_fonts,
                'axes.grid': True,
                'grid.alpha': 0.3,
                'axes.axisbelow': True,
            },
            PlotStyle.DARK: {
                **base_fonts,
                'figure.facecolor': '#2b2b2b',
                'axes.facecolor': '#2b2b2b',
                'axes.edgecolor': 'white',
                'axes.labelcolor': 'white',
                'text.color': 'white',
                'xtick.color': 'white',
                'ytick.color': 'white',
                'grid.color': '#555555',
            },
            PlotStyle.PRESENTATION: {
                'font.size': 14,
                'axes.titlesize': 20,
                'axes.labelsize': 16,
                'xtick.labelsize': 14,
                'ytick.labelsize': 14,
                'legend.fontsize': 14,
                'lines.linewidth': 2.5,
            },
            PlotStyle.PUBLICATION: {
                'font.family': 'serif',
                'font.serif': ['Times New Roman'],
                'font.size': 10,
                'axes.titlesize': 12,
                'axes.labelsize': 10,
                'xtick.labelsize': 9,
                'ytick.labelsize': 9,
                'legend.fontsize': 9,
                'axes.linewidth': 0.5,
                'lines.linewidth': 1,
                'patch.linewidth': 0.5,
                'grid.linewidth': 0.5,
            }
        }

        params = dict(style_map[self.style])

        overrides = {
            'font.family': self.font_family,
            'axes.titlesize': self.title_fontsize,
            'axes.labelsize': self.label_fontsize,
            'xtick.labelsize': self.tick_fontsize,
            'ytick.labelsize': self.tick_fontsize,
            'legend.fontsize': self.legend_fontsize,
        }
        params.update({k: v for k, v in overrides.items() if v is not None})

        return params

    def resolved_title_fontsize(self) -> float:
        """Title size in points: the explicit field, else the style's value."""
        if self.title_fontsize is not None:
            return float(self.title_fontsize)
        return float(self.get_style_params()['axes.titlesize'])

    @contextlib.contextmanager
    def style_context(self):
        """Context manager applying the base look and this config's style.

        Everything it changes (the whitegrid style, the husl palette, the style
        params) is restored on exit, so nothing leaks into the host process.
        """
        with base_style_context():
            with plt.rc_context(self.get_style_params()):
                yield


@dataclass
class VisualizationContext:
    """Context information for visualization generation."""

    experiment_name: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime('%Y%m%d_%H%M%S'))
    output_dir: Path = field(default_factory=lambda: Path("visualizations"))
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_save_path(self, filename: str, subdir: Optional[str] = None) -> Path:
        """Get full save path for a file."""
        save_dir = self.output_dir
        if self.experiment_name:
            save_dir = save_dir / self.experiment_name
        if self.timestamp:
            save_dir = save_dir / self.timestamp
        if subdir:
            save_dir = save_dir / subdir

        save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir / filename


# ---------------------------------------------------------------------
# Base Classes
# ---------------------------------------------------------------------

class VisualizationPlugin(ABC):
    """Abstract base class for visualization plugins."""

    #: Whether ``create_visualization(data, ax=ax)`` draws on the given axes.
    #: ``VisualizationManager.create_dashboard`` draws a placeholder instead of
    #: calling a plugin that sets this to ``False``.
    supports_ax: bool = True

    def __init__(self, config: PlotConfig, context: VisualizationContext):
        """
        Initialize the visualization plugin.

        Args:
            config: Plot configuration
            context: Visualization context
        """
        self.config = config
        self.context = context

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of this visualization plugin."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Return a description of this visualization plugin."""
        pass

    @abstractmethod
    def can_handle(self, data: Any) -> bool:
        """
        Check if this plugin can handle the given data.

        Args:
            data: Data to visualize

        Returns:
            True if this plugin can handle the data
        """
        pass

    @abstractmethod
    def create_visualization(
            self,
            data: Any,
            ax: Optional[plt.Axes] = None,
            **kwargs
    ) -> plt.Figure:
        """
        Create the visualization.

        Args:
            data: Data to visualize
            ax: Optional matplotlib axes to plot on.
            **kwargs: Additional arguments

        Returns:
            The created figure
        """
        pass

    @staticmethod
    def _resolve_axes(
            ax: Optional[plt.Axes],
            figsize: Optional[Tuple[float, float]] = None,
            **subplot_kw: Any
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Return ``(fig, ax)``: the given axes' figure, or a new single-axes figure."""
        if ax is not None:
            return ax.get_figure(), ax
        fig, new_ax = plt.subplots(figsize=figsize, subplot_kw=subplot_kw or None)
        return fig, new_ax

    def save_figure(self, fig: plt.Figure, name: str, subdir: Optional[str] = None) -> Path:
        """
        Save a figure with proper configuration.

        Args:
            fig: Figure to save
            name: Base name for the file
            subdir: Optional subdirectory

        Returns:
            Path where figure was saved
        """
        filename = f"{name}.{self.config.save_format}"
        save_path = self.context.get_save_path(filename, subdir)

        # A figure that already has a layout engine (constrained/compressed) must
        # not be re-laid-out by tight_layout. A figure the plugin already laid out
        # itself (e.g. ``fig.tight_layout(rect=[...])`` to leave room for a
        # suptitle) is marked with ``_tight_layout_applied`` and must not be
        # re-laid-out without a rect, or the plugin's spacing is clobbered.
        if (
            self.config.tight_layout
            and fig.get_layout_engine() is None
            and not getattr(fig, "_tight_layout_applied", False)
        ):
            fig.tight_layout()

        fig.savefig(
            save_path,
            dpi=self.config.save_dpi,
            format=self.config.save_format,
            transparent=self.config.transparent_background,
            bbox_inches=self.config.bbox_inches,
            pad_inches=0.1
        )

        logger.info(f"Saved figure to {save_path}")
        return save_path


class CompositeVisualization(VisualizationPlugin):
    """Base class for composite visualizations that combine multiple plots."""

    def __init__(self, config: PlotConfig, context: VisualizationContext):
        super().__init__(config, context)
        self.subplots: List[Tuple[str, Callable]] = []

    def add_subplot(self, name: str, plot_func: Callable) -> None:
        """Add a subplot to this composite visualization."""
        self.subplots.append((name, plot_func))

    def create_visualization(
            self,
            data: Any,
            ax: Optional[plt.Axes] = None,
            layout: Optional[Tuple[int, int]] = None,
            default_cols: int = 3,
            **kwargs
    ) -> plt.Figure:
        """Create a composite visualization with multiple subplots."""
        if not self.subplots:
            raise ValueError("No subplots added to composite visualization")

        n_plots = len(self.subplots)
        if layout is None:
            cols = min(default_cols, n_plots)
            rows = (n_plots + cols - 1) // cols
            layout = (rows, cols)

        if ax is not None:
            # We are drawing inside a subplot provided by a dashboard.
            # Use GridSpecFromSubplotSpec to create a nested layout.
            fig = ax.get_figure()
            ax.axis('off')  # Hide the container axis ticks and labels

            # Create a nested GridSpec within the provided ax
            from matplotlib.gridspec import GridSpecFromSubplotSpec
            gs_sub = GridSpecFromSubplotSpec(*layout, subplot_spec=ax.get_subplotspec(), hspace=0.3, wspace=0.3)

            axes_list = [fig.add_subplot(gs_sub[i]) for i in range(n_plots)]

            for idx, (name, plot_func) in enumerate(self.subplots[:n_plots]):
                ax_sub = axes_list[idx]
                plot_func(ax_sub, data, **kwargs)
                ax_sub.set_title(name,
                                 fontsize=self.config.resolved_title_fontsize() * 0.8)  # Slightly smaller titles for subplots

        else:
            # Original behavior: create a new figure if no axis is provided.
            fig, axes = plt.subplots(*layout, figsize=self.config.fig_size)
            axes_list = np.atleast_1d(axes).flatten()

            for idx, (name, plot_func) in enumerate(self.subplots[:n_plots]):
                ax_sub = axes_list[idx]
                plot_func(ax_sub, data, **kwargs)
                ax_sub.set_title(name, fontsize=self.config.resolved_title_fontsize())

            # Hide unused subplots
            for idx in range(n_plots, len(axes_list)):
                axes_list[idx].set_visible(False)

        return fig


# ---------------------------------------------------------------------
# Visualization Manager
# ---------------------------------------------------------------------

class VisualizationManager:
    """
    Central manager for all visualizations.

    This class provides a plugin-based architecture for managing different
    types of visualizations. It automatically discovers and loads visualization
    plugins, handles data routing, and manages the visualization pipeline.
    """

    def __init__(
            self,
            experiment_name: str,
            output_dir: Union[str, Path] = "visualizations",
            config: Optional[PlotConfig] = None,
            auto_discover: bool = True,
            timestamp: Optional[str] = None,
    ):
        """
        Initialize the visualization manager.

        Args:
            experiment_name: Name of the experiment
            output_dir: Base directory for saving visualizations
            config: Plot configuration (uses defaults if None)
            auto_discover: Whether to auto-discover plugins
            timestamp: Override timestamp for output path. Pass ``""``
                to save directly into ``output_dir`` without a
                timestamp subdirectory.
        """
        self.config = config or PlotConfig()
        ctx_kwargs: Dict[str, Any] = dict(
            experiment_name=experiment_name,
            output_dir=Path(output_dir),
        )
        if timestamp is not None:
            ctx_kwargs["timestamp"] = timestamp
        self.context = VisualizationContext(**ctx_kwargs)

        self.plugins: Dict[str, VisualizationPlugin] = {}
        self.templates: Dict[str, Type[VisualizationPlugin]] = {}

        if auto_discover:
            self._discover_plugins()

    def register_plugin(self, plugin: VisualizationPlugin) -> None:
        """Register a visualization plugin."""
        self.plugins[plugin.name] = plugin
        logger.info(f"Registered plugin: {plugin.name}")

    def register_template(self, name: str, template_class: Type[VisualizationPlugin]) -> None:
        """Register a visualization template class."""
        self.templates[name] = template_class
        logger.info(f"Registered template: {name}")

    def create_plugin_from_template(self, template_name: str) -> VisualizationPlugin:
        """Create a plugin instance from a template."""
        if template_name not in self.templates:
            raise ValueError(f"Template '{template_name}' not found")

        template_class = self.templates[template_name]
        return template_class(self.config, self.context)

    @contextlib.contextmanager
    def style_context(self):
        """Context manager for applying this manager's style settings."""
        with self.config.style_context():
            yield

    def visualize(
            self,
            data: Any,
            plugin_name: Optional[str] = None,
            save: bool = True,
            show: bool = False,
            filename: Optional[str] = None,
            **kwargs
    ) -> Optional[plt.Figure]:
        """
        Create a visualization for the given data.

        Args:
            data: Data to visualize
            plugin_name: Specific plugin to use (auto-detect if None)
            save: Whether to save the figure
            show: Whether to show the figure
            filename: Optional custom filename for saving (defaults to plugin name)
            **kwargs: Additional arguments for the plugin

        Returns:
            The created figure, or None if no suitable plugin found
        """
        # Find suitable plugin
        if plugin_name:
            if plugin_name not in self.plugins:
                # Try to create from template. ``register_plugin`` keys the
                # plugin by ``plugin.name``, so a template key that disagrees
                # with the class's own ``name`` would otherwise miss the
                # lookup with a bare ``KeyError``. Keep the created instance
                # directly instead of re-indexing by ``plugin_name``.
                try:
                    plugin = self.create_plugin_from_template(plugin_name)
                    self.register_plugin(plugin)
                except ValueError:
                    logger.error(f"Plugin or template '{plugin_name}' not found")
                    return None
            else:
                plugin = self.plugins[plugin_name]
        else:
            # Auto-detect suitable plugin
            try:
                plugin = self._find_suitable_plugin(data)
            except ValueError as e:
                logger.error(str(e))
                return None
            if not plugin:
                logger.warning("No suitable plugin found for data")
                return None

        # Create visualization with style context. Track figures opened during
        # the call so a plugin that creates a figure and then raises does not
        # leak it into matplotlib state.
        fig = None
        opened_before = set(plt.get_fignums())
        try:
            with self.style_context():
                fig = plugin.create_visualization(data, **kwargs)

                if save:
                    # Use provided filename or default to plugin name
                    save_name = filename if filename else plugin.name
                    plugin.save_figure(fig, save_name)

                if show:
                    plt.show()
                else:
                    plt.close(fig)

                return fig

        except Exception as e:
            logger.error(f"Error creating visualization with {plugin.name}: {e}")
            if fig is not None:
                plt.close(fig)
            # Close any figure the plugin opened internally but never returned.
            for num in set(plt.get_fignums()) - opened_before:
                plt.close(num)
            return None

    def create_dashboard(
            self,
            data: Dict[str, Any],
            layout: Optional[Dict[str, Tuple[int, int]]] = None,
            save: bool = True,
            show: bool = False
    ) -> plt.Figure:
        """
        Create a dashboard with multiple visualizations.

        Args:
            data: Dictionary mapping plugin names to their data
            layout: Optional layout specification
            save: Whether to save the dashboard
            show: Whether to show the dashboard

        Returns:
            The created dashboard figure
        """
        if not data:
            raise ValueError("create_dashboard needs at least one plugin entry in `data`")

        if not layout:
            n_plots = len(data)
            cols = min(3, n_plots)
            rows = (n_plots + cols - 1) // cols
        else:
            rows = max(pos[0] for pos in layout.values()) + 1
            cols = max(pos[1] for pos in layout.values()) + 1

        with self.style_context():
            fig = plt.figure(figsize=(self.config.fig_size[0] * cols, self.config.fig_size[1] * rows))
            gs = fig.add_gridspec(rows, cols, hspace=0.3, wspace=0.3)

            used_slots: set = set()
            for idx, (plugin_name, plugin_data) in enumerate(data.items()):
                if layout and plugin_name in layout:
                    row, col = layout[plugin_name]
                else:
                    # Fall back to the next free grid slot so an explicit
                    # layout entry can never be overwritten by auto-placement.
                    row, col = None, None
                    for r in range(rows):
                        for c in range(cols):
                            if (r, c) not in used_slots:
                                row, col = r, c
                                break
                        if row is not None:
                            break
                    if row is None:
                        # Grid is full; leave remaining entries unrendered.
                        break
                used_slots.add((row, col))

                ax = fig.add_subplot(gs[row, col])

                # Get or create plugin (cache it so subsequent lookups hit).
                if plugin_name in self.plugins:
                    plugin = self.plugins[plugin_name]
                else:
                    try:
                        plugin = self.create_plugin_from_template(plugin_name)
                        self.register_plugin(plugin)
                    except ValueError:
                        logger.warning(f"Plugin '{plugin_name}' not found")
                        self._placeholder(ax, f"{plugin_name}\n(not found)")
                        continue

                # Validate the plugin can actually render this data.
                if not plugin.can_handle(plugin_data):
                    logger.warning(
                        f"Plugin '{plugin_name}' cannot handle the data for "
                        f"dashboard cell ({row}, {col})"
                    )
                    self._placeholder(ax, f"{plugin_name}\n(cannot handle data)")
                    continue

                if not plugin.supports_ax:
                    logger.warning(
                        f"Plugin '{plugin_name}' cannot draw on a dashboard cell; "
                        f"render it with visualize() instead"
                    )
                    self._placeholder(ax, f"{plugin_name}\n(cannot be embedded in a dashboard)")
                    continue

                # Create visualization in subplot; close any figure the plugin
                # opened for itself so it cannot outlive the dashboard.
                opened_before = set(plt.get_fignums())
                try:
                    plugin.create_visualization(plugin_data, ax=ax)
                except Exception as e:
                    logger.error(f"Error creating visualization for {plugin_name}: {e}")
                    self._placeholder(ax, f"{plugin_name}\n(failed: see log)")
                finally:
                    for num in set(plt.get_fignums()) - opened_before:
                        plt.close(num)

            if save:
                if self.config.tight_layout and fig.get_layout_engine() is None:
                    # tight_layout warns on axes created via nested GridSpec
                    # (dashboard cells embedding multi-panel plugins); those
                    # cells are laid out by GridSpec, not tight_layout, so the
                    # warning is benign but this repo promotes UserWarning to
                    # an error under pytest.
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        fig.tight_layout()
                save_path = self.context.get_save_path(f"dashboard.{self.config.save_format}")
                fig.savefig(
                    save_path,
                    dpi=self.config.save_dpi,
                    format=self.config.save_format,
                    transparent=self.config.transparent_background,
                    bbox_inches=self.config.bbox_inches,
                    pad_inches=0.1
                )

            if show:
                plt.show()
            else:
                plt.close(fig)

        return fig

    @staticmethod
    def _placeholder(ax: plt.Axes, text: str) -> None:
        """Fill a dashboard cell with a centred note instead of leaving it blank."""
        ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()

    def _find_suitable_plugin(self, data: Any) -> Optional[VisualizationPlugin]:
        """
        Find a suitable plugin for the given data.

        Raises:
            ValueError: If multiple plugins can handle the data (ambiguous case)

        Returns:
            The suitable plugin, or None if no plugin can handle the data
        """
        suitable_plugins = []

        for plugin in self.plugins.values():
            if plugin.can_handle(data):
                suitable_plugins.append(plugin)

        if len(suitable_plugins) == 0:
            return None
        elif len(suitable_plugins) == 1:
            return suitable_plugins[0]
        else:
            # Multiple plugins can handle the data - force disambiguation
            plugin_names = [p.name for p in suitable_plugins]
            raise ValueError(
                f"Multiple plugins can handle this data type: {plugin_names}. "
                f"Please specify the plugin_name parameter to disambiguate."
            )

    def _discover_plugins(self) -> None:
        """Auto-discover and load available plugins."""
        # This would scan for plugin modules and auto-load them
        # For now, we'll manually register built-in templates
        pass

    def get_available_plugins(self) -> List[str]:
        """Get list of available plugin names."""
        return list(self.plugins.keys())

    def get_available_templates(self) -> List[str]:
        """Get list of available template names."""
        return list(self.templates.keys())

    def save_metadata(self, metadata: Dict[str, Any]) -> None:
        """Save metadata about the visualizations."""
        self.context.metadata.update(metadata)
        metadata_path = self.context.get_save_path("metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(self.context.metadata, f, indent=2, default=str)
        logger.info(f"Saved metadata to {metadata_path}")


# ---------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------

def setup_logging(level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def legend_if_labelled(ax: plt.Axes, **kwargs: Any) -> Optional[Any]:
    """Draw a legend only when ``ax`` holds labelled artists.

    A bare ``ax.legend()`` on an axes with nothing labelled emits a
    ``UserWarning`` ("No artists with labels found"), which this repository's
    pytest configuration promotes to an error.
    """
    handles, _ = ax.get_legend_handles_labels()
    if not handles:
        return None
    return ax.legend(**kwargs)


def create_color_palette(n_colors: int, palette_type: str = "husl") -> List[str]:
    """Create a color palette with n colors."""
    return sns.color_palette(palette_type, n_colors).as_hex()


def adjust_lightness(color: str, amount: float = 0.5) -> str:
    """
    Adjust the lightness of a color.

    Args:
        color: Hex color string
        amount: Amount to adjust (0=black, 1=white, 0.5=unchanged)

    Returns:
        Adjusted hex color string
    """
    import matplotlib.colors as mc
    import colorsys

    amount = min(1.0, max(0.0, amount))
    # ``mc.to_rgb`` handles named colors ('red', 'C0'), hex strings and RGB
    # tuples alike; ``mc.hex2color`` only accepts hex.
    c = mc.to_rgb(color)
    c = colorsys.rgb_to_hls(*c)
    c = colorsys.hls_to_rgb(c[0], amount, c[2])
    return mc.to_hex(c)