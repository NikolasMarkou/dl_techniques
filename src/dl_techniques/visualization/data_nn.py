"""
Data Distribution and Neural Network Visualization Templates
=============================================================

Ready-made templates for data analysis, distribution visualization,
and neural network specific visualizations.
"""

import keras
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from dataclasses import dataclass, field
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from typing import Dict, List, Optional, Tuple, Any, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .core import VisualizationPlugin
from .classification import _axis_classes

# ---------------------------------------------------------------------

LAYER_COLORS = {
    'Dense': 'blue',
    'Conv2D': 'green',
    'MaxPooling2D': 'red',
    'Dropout': 'gray',
    'BatchNormalization': 'purple',
    'Flatten': 'orange',
    'InputLayer': 'lightblue',
    'Input': 'lightblue'
}

# ---------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------

@dataclass
class DatasetInfo:
    """Container for dataset information."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: Optional[np.ndarray] = None
    y_test: Optional[np.ndarray] = None
    feature_names: Optional[List[str]] = None
    class_names: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ActivationData:
    """Container for neural network activation data."""

    layer_names: List[str]
    activations: Dict[str, np.ndarray]  # layer_name -> activations
    model_name: Optional[str] = None


@dataclass
class WeightData:
    """Container for neural network weight data."""

    layer_names: List[str]
    weights: Dict[str, List[np.ndarray]]  # layer_name -> [weights, biases]
    model_name: Optional[str] = None


@dataclass
class GradientData:
    """Container for neural network gradient data."""

    layer_names: List[str]
    gradients: Dict[str, np.ndarray]  # layer_name -> gradients
    model_name: Optional[str] = None


@dataclass
class GradientTopologyData:
    """Container for gradient topology data."""
    model: keras.Model
    gradients: List[Any]
    model_name: Optional[str] = None

@dataclass
class MatrixData:
    """Container for a generic 2D matrix for visualization."""
    matrix: np.ndarray
    title: Optional[str] = "Matrix Visualization"
    xlabel: Optional[str] = "X-axis"
    ylabel: Optional[str] = "Y-axis"
    xticklabels: Optional[List[str]] = None
    yticklabels: Optional[List[str]] = None


@dataclass
class ImageData:
    """Container for comparing multiple images."""
    images: List[np.ndarray]
    titles: List[str] = field(default_factory=list)
    super_title: Optional[str] = "Image Comparison"

# ---------------------------------------------------------------------
# Gradient Topology Visualizer
# ---------------------------------------------------------------------

class GradientTopologyVisualizer:
    """
    Visualizes model topology and gradient flow as a heatmap.

    This class creates a topological connectivity matrix where each cell
    represents the gradient magnitude between connected layers, then
    maps it to a fixed NxN size for visualization.
    """

    def __init__(
            self,
            model: keras.Model,
            target_size: int = 64,
            aggregation: str = 'norm'
    ) -> None:
        self.model = model
        self.target_size = target_size
        self.aggregation = aggregation
        self._layer_map: Dict[str, int] = {}
        # This map will link a variable's memory ID to its parent layer's name.
        self._var_id_to_layer_name: Dict[int, str] = {}
        self._build_maps()

    def _build_maps(self) -> None:
        """
        Build robust mappings from layer names to indices and from the memory ID
        of each weight to its parent layer's name.
        """
        for idx, layer in enumerate(self.model.layers):
            self._layer_map[layer.name] = idx
            # Create a complete map of every weight's memory ID to its owner.
            # This is the most reliable way to link variables back to layers.
            for weight in layer.weights:
                self._var_id_to_layer_name[id(weight)] = layer.name

    def _aggregate_gradient(self, gradient: Any) -> float:
        """
        Aggregate a gradient tensor to a single scalar value.
        """
        if gradient is None:
            return 0.0

        grad_array = keras.ops.convert_to_numpy(gradient)

        if self.aggregation == 'norm':
            return float(np.linalg.norm(grad_array))
        elif self.aggregation == 'mean':
            return float(np.abs(grad_array).mean())
        elif self.aggregation == 'max':
            return float(np.abs(grad_array).max())
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation}")

    def _compute_layer_gradients(
            self,
            gradients: List[Any]
    ) -> Dict[str, float]:
        """
        Map gradients to layers using the robust ID-based map and compute aggregates.
        """
        trainable_vars = self.model.trainable_variables

        if len(gradients) != len(trainable_vars):
            warnings.warn(
                f"Number of gradients ({len(gradients)}) does not match "
                f"trainable variables ({len(trainable_vars)})"
            )

        layer_gradients: Dict[str, List[float]] = {}

        for grad, var in zip(gradients, trainable_vars):
            # Use the variable's memory ID to perform a reliable lookup.
            layer_name = self._var_id_to_layer_name.get(id(var))

            if layer_name is None:
                warnings.warn(
                    f"Could not map variable '{var.name}' to any layer via its ID. "
                    "This is unexpected. Skipping."
                )
                continue

            if layer_name not in layer_gradients:
                layer_gradients[layer_name] = []

            layer_gradients[layer_name].append(self._aggregate_gradient(grad))

        # Aggregate the collected gradients for each layer into a single value.
        aggregated = {}
        for layer_name, grad_values in layer_gradients.items():
            if grad_values:
                aggregated[layer_name] = np.mean(grad_values)
            else:
                aggregated[layer_name] = 0.0

        return aggregated

    def _build_topology_matrix(
            self,
            layer_gradients: Dict[str, float]
    ) -> np.ndarray:
        """
        Build a topology connectivity matrix with gradient information.
        """
        num_layers = len(self.model.layers)
        topology_matrix = np.zeros((num_layers, num_layers), dtype=np.float32)

        for layer_idx, layer in enumerate(self.model.layers):
            layer_grad = layer_gradients.get(layer.name, 0.0)
            topology_matrix[layer_idx, layer_idx] = layer_grad

            if hasattr(layer, '_inbound_nodes') and layer._inbound_nodes:
                for node in layer._inbound_nodes:
                    if hasattr(node, 'inbound_layers'):
                        for inbound_layer in node.inbound_layers:
                            if inbound_layer.name in self._layer_map:
                                inbound_idx = self._layer_map[inbound_layer.name]
                                inbound_grad = layer_gradients.get(
                                    inbound_layer.name, 0.0
                                )
                                connection_weight = (layer_grad + inbound_grad) / 2.0
                                topology_matrix[inbound_idx, layer_idx] = connection_weight
                                topology_matrix[layer_idx, inbound_idx] = connection_weight
        return topology_matrix

    def _resize_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """
        Resize matrix to target size by mapping, not interpolating.
        """
        if matrix.shape[0] == self.target_size:
            return matrix

        if matrix.shape[0] == 0:
            return np.zeros((self.target_size, self.target_size))

        resized_matrix = np.zeros(
            (self.target_size, self.target_size), dtype=matrix.dtype
        )
        scale = self.target_size / matrix.shape[0]

        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                if matrix[r, c] != 0:
                    r_start = int(r * scale)
                    c_start = int(c * scale)
                    r_end = int((r + 1) * scale)
                    c_end = int((c + 1) * scale)

                    if r_end == r_start:
                        r_end += 1
                    if c_end == c_start:
                        c_end += 1

                    resized_matrix[r_start:r_end, c_start:c_end] = matrix[r, c]

        return resized_matrix

    def create_gradient_heatmap(
            self,
            gradients: List[Any],
            title: str = "Gradient Topology Heatmap",
            cmap: str = "viridis",
            figsize: Tuple[int, int] = (10, 8),
            show_colorbar: bool = True,
            log_scale: bool = True,
            save_path: Optional[str] = None
    ) -> Tuple[plt.Figure, plt.Axes, np.ndarray]:
        """
        Create a heatmap visualization of gradient topology.
        """
        layer_gradients = self._compute_layer_gradients(gradients)

        if not layer_gradients:
            warnings.warn("No layer gradients were computed. The matrix will be empty.")
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'No gradient data to display.', ha='center', va='center')
            return fig, ax, np.zeros((self.target_size, self.target_size))

        topology_matrix = self._build_topology_matrix(layer_gradients)
        resized_matrix = self._resize_matrix(topology_matrix)

        if log_scale:
            resized_matrix = np.log1p(resized_matrix)

        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(
            resized_matrix, cmap=cmap, aspect='auto', interpolation='nearest'
        )
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(
            f"Layer Space (mapped to {self.target_size}x{self.target_size})",
            fontsize=11
        )
        ax.set_ylabel(
            f"Layer Space (mapped to {self.target_size}x{self.target_size})",
            fontsize=11
        )

        if show_colorbar:
            cbar = plt.colorbar(im, ax=ax)
            scale_label = "Log(Gradient Magnitude + 1)" if log_scale else "Gradient Magnitude"
            cbar.set_label(scale_label, fontsize=11)

        ax.grid(False)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        return fig, ax, resized_matrix

    def get_statistics(self, gradients: List[Any]) -> Dict[str, Any]:
        """
        Compute statistics about the gradient topology.
        """
        layer_gradients = self._compute_layer_gradients(gradients)
        topology_matrix = self._build_topology_matrix(layer_gradients)

        sparsity = (
            np.sum(topology_matrix == 0) / topology_matrix.size
            if topology_matrix.size > 0 else 1.0
        )

        stats = {
            'num_layers': len(self.model.layers),
            'num_trainable_layers': len(layer_gradients),
            'total_gradient_magnitude': sum(layer_gradients.values()),
            'mean_gradient_magnitude': (
                np.mean(list(layer_gradients.values())) if layer_gradients else 0.0
            ),
            'max_gradient_magnitude': (
                max(layer_gradients.values()) if layer_gradients else 0.0
            ),
            'min_gradient_magnitude': (
                min(layer_gradients.values()) if layer_gradients else 0.0
            ),
            'matrix_sparsity': sparsity,
            'layer_gradients': layer_gradients,
            'original_matrix_shape': topology_matrix.shape,
            'resized_matrix_shape': (self.target_size, self.target_size)
        }
        return stats

# ---------------------------------------------------------------------
# Data Distribution Templates
# ---------------------------------------------------------------------

class DataDistributionAnalysis(VisualizationPlugin):
    """Comprehensive data distribution analysis (always on a figure of its own)."""

    supports_ax = False

    @property
    def name(self) -> str:
        return "data_distribution"

    @property
    def description(self) -> str:
        return "Analyze and visualize data distributions"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, (DatasetInfo, np.ndarray, pd.DataFrame))

    def create_visualization(
            self,
            data: Union[DatasetInfo, np.ndarray, pd.DataFrame],
            features_to_plot: Optional[List[int]] = None,
            plot_type: str = 'auto',  # 'hist', 'kde', 'box', 'violin', 'auto'
            **kwargs
    ) -> plt.Figure:
        """Create data distribution visualization."""

        # Convert to numpy array if needed
        if isinstance(data, DatasetInfo):
            x_data = data.x_train
            feature_names = data.feature_names
        elif isinstance(data, pd.DataFrame):
            numeric = data.select_dtypes(include='number')
            x_data = numeric.values
            feature_names = list(numeric.columns)
        else:
            x_data = np.asarray(data)
            feature_names = None

        # A 1-D array is one feature; higher ranks are flattened per sample
        if x_data.ndim == 1:
            x_data = x_data[:, None]
        elif x_data.ndim > 2:
            x_data = x_data.reshape(x_data.shape[0], -1)

        # Select features to plot
        if features_to_plot is None:
            features_to_plot = list(range(min(12, x_data.shape[1])))

        n_features = len(features_to_plot)
        if n_features == 0:
            raise ValueError("no numeric features to plot")
        cols = min(4, n_features)
        rows = (n_features + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
        axes = np.atleast_1d(axes).flatten()

        for idx, feat_idx in enumerate(features_to_plot):
            ax = axes[idx]
            data_col = x_data[:, feat_idx]

            # Choose plot type
            if plot_type == 'auto':
                if len(np.unique(data_col)) < 20:
                    plot_type_use = 'hist'
                else:
                    plot_type_use = 'kde'
            else:
                plot_type_use = plot_type

            # Create plot
            if plot_type_use == 'hist':
                ax.hist(data_col, bins=30, edgecolor='black', alpha=0.7)
                ax.set_ylabel('Frequency')
            elif plot_type_use == 'kde':
                try:
                    kde = gaussian_kde(data_col)
                    x_range = np.linspace(data_col.min(), data_col.max(), 100)
                    ax.fill_between(x_range, kde(x_range), alpha=0.5)
                    ax.plot(x_range, kde(x_range), linewidth=2)
                    ax.set_ylabel('Density')
                except (np.linalg.LinAlgError, ValueError):
                    # constant or degenerate column: a KDE is undefined
                    ax.hist(data_col, bins=30, edgecolor='black', alpha=0.7)
                    ax.set_ylabel('Frequency')
            elif plot_type_use == 'box':
                ax.boxplot(data_col, orientation='vertical')
                ax.set_ylabel('Value')
            elif plot_type_use == 'violin':
                ax.violinplot([data_col], orientation='vertical', showmeans=True)
                ax.set_ylabel('Value')

            # Labels
            if feature_names:
                ax.set_title(f'{feature_names[feat_idx]}')
            else:
                ax.set_title(f'Feature {feat_idx}')

            ax.set_xlabel('Value' if plot_type_use in ['hist', 'kde'] else '')

            # Add statistics
            mean_val = np.mean(data_col)
            std_val = np.std(data_col)
            if plot_type_use in ('hist', 'kde'):
                ax.axvline(mean_val, color='red', linestyle='--', alpha=0.5)
            ax.text(0.02, 0.98, f'μ={mean_val:.2f}\nσ={std_val:.2f}',
                    transform=ax.transAxes, va='top', fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)

        fig.suptitle('Data Distribution Analysis', fontsize=14, fontweight='bold')
        fig.tight_layout()

        return fig


class ClassBalanceVisualization(VisualizationPlugin):
    """Visualize class balance and imbalance in datasets (own figure; no ``ax``)."""

    supports_ax = False

    @property
    def name(self) -> str:
        return "class_balance"

    @property
    def description(self) -> str:
        return "Visualize class distribution and balance"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, (DatasetInfo, tuple))

    def create_visualization(
            self,
            data: Union[DatasetInfo, Tuple[np.ndarray, np.ndarray]],
            show_percentages: bool = True,
            **kwargs
    ) -> plt.Figure:
        """Create class balance visualization."""

        # Extract labels
        if isinstance(data, DatasetInfo):
            y_train = data.y_train
            y_test = data.y_test
            class_names = data.class_names
        else:
            y_train = data[0]
            y_test = data[1] if len(data) > 1 else None
            class_names = None

        # Handle one-hot encoded labels
        if len(y_train.shape) == 2:
            y_train = np.argmax(y_train, axis=1)
        if y_test is not None and len(y_test.shape) == 2:
            y_test = np.argmax(y_test, axis=1)

        # Every class id up to the largest label either split reaches owns a bar,
        # so a class missing from the middle (or only in the test split) neither
        # shifts a label nor breaks the shape of the second split's bars.
        y_train = np.asarray(y_train).astype(int)
        y_test = None if y_test is None else np.asarray(y_test).astype(int)
        n_classes = int(y_train.max()) + 1
        if y_test is not None:
            n_classes = max(n_classes, int(y_test.max()) + 1)
        if class_names is not None:
            n_classes = max(n_classes, len(class_names))
        names = _axis_classes(class_names, n_classes)

        if y_test is not None:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        else:
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes = list(axes) + [None]

        # 1. Training set distribution
        ax = axes[0]
        train_counts = np.bincount(y_train, minlength=n_classes)
        colors = plt.cm.Set3(np.linspace(0, 1, n_classes))

        present = train_counts > 0
        ax.pie(
            train_counts[present],
            labels=[n for n, keep in zip(names, present) if keep],
            autopct='%1.1f%%' if show_percentages else '',
            colors=colors[present],
            startangle=90
        )

        ax.set_title('Training Set Distribution')

        # 2. Bar chart comparison
        ax = axes[1]
        x = np.arange(n_classes)
        width = 0.35

        bars1 = ax.bar(x - width / 2 if y_test is not None else x,
                       train_counts, width,
                       label='Train', alpha=0.8, color='blue')

        if y_test is not None:
            test_counts = np.bincount(y_test, minlength=n_classes)
            bars2 = ax.bar(x + width / 2, test_counts, width,
                           label='Test', alpha=0.8, color='orange')

        # Add value labels
        for bars in [bars1] + ([bars2] if y_test is not None else []):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height,
                        f'{int(height)}', ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Class')
        ax.set_ylabel('Count')
        ax.set_title('Class Distribution Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # 3. Imbalance ratio (if test set available)
        if y_test is not None:
            ax = axes[2]

            # Calculate imbalance metrics
            # Only classes that occur count: a class absent from the training set
            # would make the ratio infinite.
            occurring = train_counts[train_counts > 0]
            imbalance_ratio = occurring.max() / occurring.min()

            # Visualize as a gauge
            self._plot_imbalance_gauge(ax, imbalance_ratio)
            ax.set_title(f'Imbalance Ratio: {imbalance_ratio:.2f}')

        fig.suptitle('Class Balance Analysis', fontsize=14, fontweight='bold')
        fig.tight_layout()

        return fig

    def _plot_imbalance_gauge(self, ax: plt.Axes, ratio: float):
        """Plot imbalance ratio as a gauge."""

        # Define thresholds
        thresholds = [(1, 1.5, 'Balanced', 'green'),
                      (1.5, 3, 'Slight Imbalance', 'yellow'),
                      (3, 10, 'Moderate Imbalance', 'orange'),
                      (10, float('inf'), 'Severe Imbalance', 'red')]

        # Find current level
        for min_val, max_val, label, color in thresholds:
            if min_val <= ratio < max_val:
                current_level = label
                current_color = color
                break

        # Create semi-circular gauge
        theta = np.linspace(np.pi, 0, 100)
        r_outer = 1.0
        r_inner = 0.7

        # Background
        ax.fill_between(theta, r_inner, r_outer, color='lightgray', alpha=0.3)

        # Colored sections
        section_size = np.pi / len(thresholds)
        for i, (_, _, _, color) in enumerate(thresholds):
            theta_section = np.linspace(np.pi - i * section_size,
                                        np.pi - (i + 1) * section_size, 20)
            ax.fill_between(theta_section, r_inner, r_outer, color=color, alpha=0.5)

        # Indicator
        if ratio > 10:
            ratio = 10  # Cap for visualization
        angle = np.pi - (np.pi * np.log10(ratio) / np.log10(10))
        ax.plot([0, np.cos(angle)], [0, np.sin(angle)], 'k-', linewidth=3)
        ax.scatter([np.cos(angle)], [np.sin(angle)], s=100, color='black', zorder=5)

        ax.text(0, -0.3, current_level, ha='center', fontsize=12,
                fontweight='bold', color=current_color)

        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.5, 1.2)
        ax.set_aspect('equal')
        ax.axis('off')


# ---------------------------------------------------------------------
# Neural Network Architecture Visualization
# ---------------------------------------------------------------------

class NetworkArchitectureVisualization(VisualizationPlugin):
    """Visualize neural network architecture."""

    @property
    def name(self) -> str:
        return "network_architecture"

    @property
    def description(self) -> str:
        return "Visualize neural network layer structure"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, keras.Model) or hasattr(data, 'layers')

    def create_visualization(
            self,
            data: keras.Model,
            ax: Optional[plt.Axes] = None,
            show_params: bool = True,
            show_shapes: bool = True,
            orientation: str = 'vertical',  # 'vertical' or 'horizontal'
            **kwargs
    ) -> plt.Figure:
        """Create network architecture visualization.

        An unbuilt layer reports 0 parameters; shapes are shown for layers whose
        symbolic ``output`` exists (built functional and Sequential models).
        """

        fig, ax = self._resolve_axes(ax, figsize=(14, 10))

        # Extract layer information
        layers_info = []
        for layer in data.layers:
            info = {
                'name': layer.name,
                'type': layer.__class__.__name__,
                'params': layer.count_params() if layer.built else 0,
                'output_shape': self._output_shape(layer),
            }
            layers_info.append(info)

        n_layers = len(layers_info)

        if orientation == 'vertical':
            self._plot_vertical_architecture(ax, layers_info, show_params, show_shapes)
        else:
            self._plot_horizontal_architecture(ax, layers_info, show_params, show_shapes)

        ax.set_title(f'Network Architecture - {data.name if hasattr(data, "name") else "Model"}',
                     fontsize=14, fontweight='bold')
        ax.axis('off')

        # Add summary statistics
        total_params = sum(info['params'] for info in layers_info)
        ax.text(0.02, 0.02, f'Total Parameters: {total_params:,}',
                transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

        return fig

    @staticmethod
    def _output_shape(layer: keras.layers.Layer) -> Optional[Tuple]:
        """Symbolic output shape of ``layer``, or None when it has no single output."""
        try:
            return tuple(layer.output.shape)
        except (AttributeError, ValueError, RuntimeError):
            return None

    def _plot_vertical_architecture(self, ax: plt.Axes, layers_info: List[Dict],
                                    show_params: bool, show_shapes: bool):
        """Plot architecture vertically."""

        n_layers = len(layers_info)
        y_positions = np.linspace(0.9, 0.1, n_layers)
        x_center = 0.5

        for i, (layer_info, y_pos) in enumerate(zip(layers_info, y_positions)):
            # Get color
            layer_type = layer_info['type']
            color = LAYER_COLORS.get(layer_type, 'lightgray')

            # Draw layer box
            width = 0.2
            height = 0.05
            rect = FancyBboxPatch(
                (x_center - width / 2, y_pos - height / 2),
                width, height,
                boxstyle="round,pad=0.01",
                facecolor=color, edgecolor='black',
                alpha=0.7, linewidth=1
            )
            ax.add_patch(rect)

            # Layer name
            ax.text(x_center, y_pos, layer_info['name'][:20],
                    ha='center', va='center', fontsize=9, fontweight='bold')

            # Layer type
            ax.text(x_center - width / 2 - 0.02, y_pos, layer_type,
                    ha='right', va='center', fontsize=8, style='italic')

            # Parameters
            if show_params:
                ax.text(x_center + width / 2 + 0.02, y_pos,
                        f"{layer_info['params']:,} params",
                        ha='left', va='center', fontsize=8)

            # Shape
            if show_shapes and layer_info['output_shape']:
                shape_str = str(layer_info['output_shape'])
                ax.text(x_center, y_pos - height / 2 - 0.02, shape_str,
                        ha='center', va='top', fontsize=7, color='gray')

            # Connection line
            if i < n_layers - 1:
                ax.plot([x_center, x_center],
                        [y_pos - height / 2, y_positions[i + 1] + height / 2],
                        'k-', alpha=0.5, linewidth=1)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    def _plot_horizontal_architecture(self, ax: plt.Axes, layers_info: List[Dict],
                                      show_params: bool, show_shapes: bool):
        """Plot architecture horizontally."""
        n_layers = len(layers_info)
        x_positions = np.linspace(0.1, 0.9, n_layers)
        y_center = 0.5

        for i, (layer_info, x_pos) in enumerate(zip(layers_info, x_positions)):
            layer_type = layer_info['type']
            color = LAYER_COLORS.get(layer_type, 'lightgray')

            width, height = 0.1, 0.4
            rect = FancyBboxPatch((x_pos - width / 2, y_center - height / 2), width, height,
                                  boxstyle="round,pad=0.01", facecolor=color,
                                  edgecolor='black', alpha=0.7, linewidth=1)
            ax.add_patch(rect)

            ax.text(x_pos, y_center, layer_type, ha='center', va='center',
                    fontsize=9, fontweight='bold', rotation=90)
            ax.text(x_pos, y_center - height / 2 - 0.02, layer_info['name'][:15],
                    ha='center', va='top', fontsize=8, style='italic')

            if show_params:
                ax.text(x_pos, y_center + height / 2 + 0.02, f"{layer_info['params']:,}",
                        ha='center', va='bottom', fontsize=8, rotation=45)
            if show_shapes and layer_info['output_shape']:
                ax.text(x_pos + width / 2 + 0.01, y_center, str(layer_info['output_shape']),
                        ha='left', va='center', fontsize=7, color='gray', rotation=-45)

            if i < n_layers - 1:
                ax.plot([x_pos + width / 2, x_positions[i + 1] - width / 2],
                        [y_center, y_center], 'k-', alpha=0.5, linewidth=1)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)


# ---------------------------------------------------------------------
# Activation Visualization Templates
# ---------------------------------------------------------------------

class ActivationVisualization(VisualizationPlugin):
    """Visualize neural network activations (own figure; no ``ax``)."""

    supports_ax = False

    PLOT_TYPES = ('distribution', 'heatmap', 'stats')

    @property
    def name(self) -> str:
        return "activations"

    @property
    def description(self) -> str:
        return "Visualize layer activations"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, ActivationData)

    def create_visualization(
            self,
            data: ActivationData,
            layers_to_show: Optional[List[str]] = None,
            plot_type: str = 'distribution',  # 'distribution', 'heatmap', 'stats'
            **kwargs
    ) -> plt.Figure:
        """Create activation visualization."""

        if plot_type not in self.PLOT_TYPES:
            raise ValueError(f"plot_type must be one of {self.PLOT_TYPES}, got {plot_type!r}")

        if layers_to_show is None:
            layers_to_show = list(data.activations.keys())[:6]

        n_layers = len(layers_to_show)
        if n_layers == 0:
            raise ValueError("no layers to show: ActivationData holds no activations")

        if plot_type == 'distribution':
            fig, axes = plt.subplots(2, (n_layers + 1) // 2,
                                     figsize=(12, 8))
            axes = axes.flatten()

            for idx, layer_name in enumerate(layers_to_show):
                ax = axes[idx]
                activations = data.activations[layer_name].flatten()

                # Plot distribution
                ax.hist(activations, bins=50, alpha=0.7, edgecolor='black')
                ax.axvline(0, color='red', linestyle='--', alpha=0.5)

                # Statistics
                mean_act = np.mean(activations)
                std_act = np.std(activations)
                ax.axvline(mean_act, color='blue', linestyle='--', alpha=0.5)

                ax.set_title(f'{layer_name}')
                ax.set_xlabel('Activation Value')
                ax.set_ylabel('Frequency')

                # Add text
                ax.text(0.02, 0.98,
                        f'μ={mean_act:.3f}\nσ={std_act:.3f}\n% dead={np.mean(activations == 0):.1%}',
                        transform=ax.transAxes, va='top', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

            # Hide unused
            for idx in range(n_layers, len(axes)):
                axes[idx].set_visible(False)

        elif plot_type == 'heatmap':
            fig, axes = plt.subplots(1, n_layers, figsize=(3 * n_layers, 4))
            axes = np.atleast_1d(axes)

            for idx, layer_name in enumerate(layers_to_show):
                ax = axes[idx]
                image, xlabel, ylabel = self._as_image(data.activations[layer_name])
                im = ax.imshow(image, cmap='hot', aspect='auto')
                if xlabel:
                    ax.set_xlabel(xlabel)
                if ylabel:
                    ax.set_ylabel(ylabel)

                ax.set_title(layer_name)
                fig.colorbar(im, ax=ax, fraction=0.046)

        elif plot_type == 'stats':
            # Statistical summary
            fig, ax = plt.subplots(figsize=(12, 6))

            stats_data = []
            for layer_name in layers_to_show:
                acts = data.activations[layer_name].flatten()
                stats_data.append({
                    'Layer': layer_name[:15],
                    'Mean': np.mean(acts),
                    'Std': np.std(acts),
                    'Min': np.min(acts),
                    'Max': np.max(acts),
                    '% Zero': np.mean(acts == 0) * 100,
                    '% Positive': np.mean(acts > 0) * 100
                })

            df = pd.DataFrame(stats_data)

            # Plot as grouped bar chart
            df_plot = df.set_index('Layer')[['Mean', 'Std', '% Zero']]
            df_plot.plot(kind='bar', ax=ax, rot=45)

            ax.set_title('Activation Statistics Summary')
            ax.set_ylabel('Value')
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3, axis='y')

        model_name = data.model_name if data.model_name else "Model"
        fig.suptitle(f'Activation Analysis - {model_name}',
                     fontsize=14, fontweight='bold')
        fig.tight_layout()

        return fig

    @staticmethod
    def _as_image(activations: np.ndarray):
        """A 2-D view of activations of any rank, with axis labels.

        4-D (batch, H, W, C): mean over batch and channels; 3-D (batch, steps,
        features): mean over the batch; 2-D: up to 100 samples; 1-D: one row;
        higher ranks: flattened per sample.
        """
        acts = np.asarray(activations)
        if acts.ndim == 4:
            return np.mean(acts, axis=(0, 3)), None, None
        if acts.ndim == 3:
            return np.mean(acts, axis=0), 'Features', 'Steps'
        if acts.ndim == 2:
            return acts[:min(100, len(acts))], 'Neurons', 'Samples'
        if acts.ndim == 1:
            return acts[None, :], 'Samples', None
        return acts.reshape(acts.shape[0], -1)[:100], 'Values', 'Samples'


# ---------------------------------------------------------------------
# Weight Visualization Templates
# ---------------------------------------------------------------------

class WeightVisualization(VisualizationPlugin):
    """Visualize neural network weights (own figure; no ``ax``)."""

    supports_ax = False

    PLOT_TYPES = ('distribution', 'matrix', 'filters')

    @property
    def name(self) -> str:
        return "weights"

    @property
    def description(self) -> str:
        return "Visualize layer weights and biases"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, (WeightData, keras.Model))

    def create_visualization(
            self,
            data: Union[WeightData, keras.Model],
            layers_to_show: Optional[List[str]] = None,
            plot_type: str = 'distribution',  # 'distribution', 'matrix', 'filters'
            **kwargs
    ) -> plt.Figure:
        """Create weight visualization."""

        if plot_type not in self.PLOT_TYPES:
            raise ValueError(f"plot_type must be one of {self.PLOT_TYPES}, got {plot_type!r}")

        # Extract weight data if model
        if isinstance(data, keras.Model):
            weight_data = self._extract_weights(data)
        else:
            weight_data = data

        if layers_to_show is None:
            layers_to_show = list(weight_data.weights.keys())[:6]

        n_layers = len(layers_to_show)
        if n_layers == 0:
            raise ValueError("no layers to show: the model has no weights")
        missing = [name for name in layers_to_show if name not in weight_data.weights]
        if missing:
            raise ValueError(
                f"layers {missing} have no weights; available: {list(weight_data.weights)}")

        if plot_type == 'distribution':
            fig, axes = plt.subplots(2, (n_layers + 1) // 2, figsize=(12, 8))
            axes = axes.flatten()

            for idx, layer_name in enumerate(layers_to_show):
                ax = axes[idx]
                weights_list = weight_data.weights[layer_name]

                if len(weights_list) > 0:
                    weights = weights_list[0].flatten()

                    # Plot distribution
                    ax.hist(weights, bins=50, alpha=0.7, color='blue',
                            edgecolor='black', label='Weights')

                    # Plot bias if available
                    if len(weights_list) > 1:
                        biases = weights_list[1].flatten()
                        ax.hist(biases, bins=30, alpha=0.5, color='red',
                                edgecolor='black', label='Biases')

                    ax.axvline(0, color='black', linestyle='--', alpha=0.5)
                    ax.set_title(f'{layer_name}')
                    ax.set_xlabel('Value')
                    ax.set_ylabel('Frequency')
                    ax.legend(fontsize=8)

                    # Statistics
                    ax.text(0.02, 0.98,
                            f'μ={np.mean(weights):.3f}\nσ={np.std(weights):.3f}',
                            transform=ax.transAxes, va='top', fontsize=8,
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

            # Hide unused
            for idx in range(n_layers, len(axes)):
                axes[idx].set_visible(False)

        elif plot_type == 'matrix':
            fig, axes = plt.subplots(1, n_layers, figsize=(3 * n_layers, 4))
            axes = np.atleast_1d(axes)

            for idx, layer_name in enumerate(layers_to_show):
                ax = axes[idx]
                weights_list = weight_data.weights[layer_name]

                if len(weights_list) > 0:
                    weights = weights_list[0]

                    # Visualize weight matrix
                    if len(weights.shape) == 2:
                        im = ax.imshow(weights, cmap='RdBu_r', aspect='auto')
                    elif len(weights.shape) == 4:  # Conv weights - FIXED
                        # Average over input channels for proper visualization
                        if weights.shape[2] > 1:
                            # Average across input channels (axis=2)
                            w_averaged = np.mean(weights, axis=2)  # Shape: (h, w, out_channels)
                            # Select first few output filters
                            w_reshaped = w_averaged[:, :, :min(16, weights.shape[3])]
                        else:
                            # Single input channel
                            w_reshaped = weights[:, :, 0, :min(16, weights.shape[3])]
                        im = ax.imshow(self._arrange_filters(w_reshaped),
                                       cmap='RdBu_r', aspect='auto')
                    else:
                        ax.text(0.5, 0.5, f'rank-{weights.ndim} weights\nnot drawn',
                                ha='center', va='center', transform=ax.transAxes)
                        ax.set_title(layer_name[:20])
                        ax.set_axis_off()
                        continue

                    ax.set_title(layer_name[:20])
                    fig.colorbar(im, ax=ax, fraction=0.046)

        elif plot_type == 'filters':
            # For convolutional layers, show filters - FIXED
            # Pre-filter to only include convolutional layers
            conv_layers_to_show = []
            for layer_name in layers_to_show:
                weights_list = weight_data.weights[layer_name]
                if len(weights_list) > 0 and len(weights_list[0].shape) == 4:
                    conv_layers_to_show.append(layer_name)

            if not conv_layers_to_show:
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.text(0.5, 0.5, 'No convolutional layers found',
                       ha='center', va='center', transform=ax.transAxes)
                ax.axis('off')
            else:
                n_conv_layers = len(conv_layers_to_show)
                fig = plt.figure(figsize=(12, 3 * ((n_conv_layers + 3) // 4)))
                n_cols = min(4, n_conv_layers)
                n_rows = (n_conv_layers + n_cols - 1) // n_cols

                for plot_idx, layer_name in enumerate(conv_layers_to_show, 1):
                    weights = weight_data.weights[layer_name][0]  # Conv2D weights
                    ax = fig.add_subplot(n_rows, n_cols, plot_idx)

                    # Show first 16 filters
                    n_filters = min(16, weights.shape[3])
                    filter_grid = self._create_filter_grid(weights, n_filters)

                    ax.imshow(filter_grid, cmap='gray')
                    ax.set_title(f'{layer_name[:15]}\n({n_filters} filters)')
                    ax.axis('off')

        model_name = weight_data.model_name or "Model"
        fig.suptitle(f'Weight Analysis - {model_name}',
                     fontsize=14, fontweight='bold')
        fig.tight_layout()

        return fig

    def _extract_weights(self, model: keras.Model) -> WeightData:
        """Extract weights from a Keras model."""

        layer_names = []
        weights_dict = {}

        for layer in model.layers:
            if layer.get_weights():
                layer_names.append(layer.name)
                weights_dict[layer.name] = layer.get_weights()

        return WeightData(
            layer_names=layer_names,
            weights=weights_dict,
            model_name=model.name if hasattr(model, 'name') else None
        )

    def _arrange_filters(self, filters: np.ndarray) -> np.ndarray:
        """Arrange filters in a grid for visualization."""

        n_filters = filters.shape[2]
        n_cols = int(np.ceil(np.sqrt(n_filters)))
        n_rows = int(np.ceil(n_filters / n_cols))

        h, w = filters.shape[:2]
        grid = np.zeros((h * n_rows, w * n_cols))

        for i in range(n_filters):
            row = i // n_cols
            col = i % n_cols
            grid[row * h:(row + 1) * h, col * w:(col + 1) * w] = filters[:, :, i]

        return grid

    def _create_filter_grid(self, weights: np.ndarray, n_filters: int) -> np.ndarray:
        """Create a grid of filters for visualization."""

        n_cols = int(np.ceil(np.sqrt(n_filters)))
        n_rows = int(np.ceil(n_filters / n_cols))

        h, w = weights.shape[:2]

        # Create grid with padding
        pad = 1
        grid = np.ones(((h + pad) * n_rows + pad,
                        (w + pad) * n_cols + pad)) * 0.5

        for i in range(n_filters):
            row = i // n_cols
            col = i % n_cols

            # Get filter (average over input channels)
            if weights.shape[2] > 1:
                filter_img = np.mean(weights[:, :, :, i], axis=2)
            else:
                filter_img = weights[:, :, 0, i]

            # Normalize
            filter_img = (filter_img - filter_img.min()) / (filter_img.max() - filter_img.min() + 1e-8)

            # Place in grid
            row_start = (h + pad) * row + pad
            col_start = (w + pad) * col + pad
            grid[row_start:row_start + h, col_start:col_start + w] = filter_img

        return grid


# ---------------------------------------------------------------------
# Feature Map Visualization
# ---------------------------------------------------------------------

class FeatureMapVisualization(VisualizationPlugin):
    """Visualize convolutional feature maps (own figure; no ``ax``)."""

    supports_ax = False

    @property
    def name(self) -> str:
        return "feature_maps"

    @property
    def description(self) -> str:
        return "Visualize CNN feature maps"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, ActivationData)

    def create_visualization(
            self,
            data: ActivationData,
            sample_idx: int = 0,
            layers_to_show: Optional[List[str]] = None,
            max_features: int = 16,
            **kwargs
    ) -> plt.Figure:
        """Create feature map visualization."""

        if layers_to_show is None:
            # Find conv layers
            conv_layers = []
            for layer_name, acts in data.activations.items():
                if len(acts.shape) == 4:  # Batch, H, W, Channels
                    conv_layers.append(layer_name)
            layers_to_show = conv_layers[:4]

        if not layers_to_show:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, 'No convolutional layers found',
                    ha='center', va='center')
            ax.axis('off')
            return fig

        n_layers = len(layers_to_show)
        fig = plt.figure(figsize=(12, 3 * n_layers))
        # One row of the outer grid per layer; each layer's maps get a grid of
        # their own, so the per-layer column counts cannot collide.
        outer = GridSpec(n_layers, 1, figure=fig, hspace=0.35)

        for layer_idx, layer_name in enumerate(layers_to_show):
            activations = data.activations[layer_name]

            if len(activations.shape) != 4:
                continue

            # Get activations for specific sample
            sample_acts = activations[sample_idx]
            n_features = min(max_features, sample_acts.shape[-1])

            # Create grid
            n_cols = int(np.ceil(np.sqrt(n_features)))
            n_rows = int(np.ceil(n_features / n_cols))
            inner = GridSpecFromSubplotSpec(
                n_rows, n_cols, subplot_spec=outer[layer_idx], wspace=0.05, hspace=0.05)

            for i in range(n_features):
                ax = fig.add_subplot(inner[i])

                ax.imshow(sample_acts[:, :, i], cmap='viridis', aspect='auto')
                ax.axis('off')

                if i == 0:
                    ax.set_title(f'{layer_name[:20]}', fontsize=10, loc='left')

        fig.suptitle(f'Feature Maps (Sample {sample_idx})',
                     fontsize=14, fontweight='bold')

        return fig


# ---------------------------------------------------------------------
# Gradient Visualization
# ---------------------------------------------------------------------

class GradientVisualization(VisualizationPlugin):
    """Visualize gradients during training (own figure; no ``ax``)."""

    supports_ax = False

    PLOT_TYPES = ('flow', 'distribution', 'vanishing')

    #: Smallest norm drawn on the log axis; an exactly-zero gradient (the case
    #: this plot exists to expose) sits here instead of making the axis empty.
    NORM_FLOOR = 1e-12

    @property
    def name(self) -> str:
        return "gradients"

    @property
    def description(self) -> str:
        return "Visualize gradient flow and magnitudes"

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, GradientData)

    def create_visualization(
            self,
            data: GradientData,
            plot_type: str = 'flow',  # 'flow', 'distribution', 'vanishing'
            **kwargs
    ) -> plt.Figure:
        """Create gradient visualization."""

        if plot_type not in self.PLOT_TYPES:
            raise ValueError(f"plot_type must be one of {self.PLOT_TYPES}, got {plot_type!r}")

        layer_names = data.layer_names
        gradients = data.gradients
        n_layers = len(layer_names)
        if n_layers == 0:
            raise ValueError("no layers to show: GradientData holds no gradients")

        if plot_type == 'flow':
            fig, ax = plt.subplots(figsize=(12, 6))

            # Calculate gradient norms
            grad_norms = []
            for layer_name in layer_names:
                grad = gradients[layer_name]
                norm = np.linalg.norm(grad.flatten())
                grad_norms.append(norm)

            # Plot gradient flow
            x = range(n_layers)
            grad_norms = [max(norm, self.NORM_FLOOR) for norm in grad_norms]
            ax.plot(x, grad_norms, 'o-', linewidth=2, markersize=8)

            # Color by magnitude
            for i, (norm, layer) in enumerate(zip(grad_norms, layer_names)):
                if norm < 1e-6:
                    color = 'red'  # Vanishing
                elif norm > 100:
                    color = 'orange'  # Exploding
                else:
                    color = 'green'  # Healthy
                ax.scatter([i], [norm], color=color, s=100, zorder=5)

            ax.set_xlabel('Layer')
            ax.set_ylabel('Gradient Norm')
            ax.set_title('Gradient Flow Through Network')
            ax.set_yscale('log')
            ax.set_xticks(x)
            ax.set_xticklabels([l[:10] for l in layer_names], rotation=45, ha='right')
            ax.grid(True, alpha=0.3)

            # Add reference lines
            ax.axhline(y=1e-6, color='red', linestyle='--', alpha=0.5,
                       label='Vanishing threshold')
            ax.axhline(y=100, color='orange', linestyle='--', alpha=0.5,
                       label='Exploding threshold')
            ax.legend()

        elif plot_type == 'distribution':
            fig, axes = plt.subplots(2, (n_layers + 1) // 2,
                                     figsize=(12, 8))
            axes = axes.flatten()

            for idx, layer_name in enumerate(layer_names[:len(axes)]):
                ax = axes[idx]
                grads = gradients[layer_name].flatten()

                ax.hist(grads, bins=50, alpha=0.7, edgecolor='black')
                ax.axvline(0, color='red', linestyle='--', alpha=0.5)

                ax.set_title(f'{layer_name[:20]}')
                ax.set_xlabel('Gradient Value')
                ax.set_ylabel('Frequency')

                # Add statistics
                ax.text(0.02, 0.98,
                        f'μ={np.mean(grads):.2e}\nσ={np.std(grads):.2e}',
                        transform=ax.transAxes, va='top', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

            # Hide unused
            for idx in range(n_layers, len(axes)):
                axes[idx].set_visible(False)

        elif plot_type == 'vanishing':
            fig, ax = plt.subplots(figsize=(10, 6))

            # Analyze gradient vanishing
            vanishing_scores = []
            for layer_name in layer_names:
                grad = gradients[layer_name].flatten()
                # Score based on how many gradients are near zero
                vanishing = np.mean(np.abs(grad) < 1e-6)
                vanishing_scores.append(vanishing * 100)

            colors = ['red' if v > 50 else 'orange' if v > 20 else 'green'
                      for v in vanishing_scores]

            bars = ax.bar(range(n_layers), vanishing_scores, color=colors, alpha=0.7)

            ax.set_xlabel('Layer')
            ax.set_ylabel('% Vanishing Gradients')
            ax.set_title('Gradient Vanishing Analysis')
            ax.set_xticks(range(n_layers))
            ax.set_xticklabels([l[:10] for l in layer_names], rotation=45, ha='right')
            ax.axhline(y=50, color='red', linestyle='--', alpha=0.5)
            ax.axhline(y=20, color='orange', linestyle='--', alpha=0.5)
            ax.set_ylim([0, 100])
            ax.grid(True, alpha=0.3, axis='y')

            # Add value labels
            for bar, val in zip(bars, vanishing_scores):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

        fig.suptitle('Gradient Analysis', fontsize=14, fontweight='bold')
        fig.tight_layout()

        return fig


# ---------------------------------------------------------------------
# Gradient Topology Visualization
# ---------------------------------------------------------------------

class GradientTopologyVisualization(VisualizationPlugin):
    """
    Visualize gradient flow through the model's topology as a heatmap.
    """

    supports_ax = False

    @property
    def name(self) -> str:
        return "gradient_topology"

    @property
    def description(self) -> str:
        return "Creates a heatmap of gradient flow across the model's layer connections."

    def can_handle(self, data: Any) -> bool:
        return isinstance(data, GradientTopologyData)

    def create_visualization(
        self,
        data: GradientTopologyData,
        ax: Optional[plt.Axes] = None,
        **kwargs
    ) -> plt.Figure:
        """
        Create a gradient topology heatmap.

        Args:
            data: A GradientTopologyData object containing the model and gradients.
            ax: Optional matplotlib axes. Note: This is ignored as this visualization
                creates its own complex figure.
            **kwargs: Additional arguments for the heatmap, such as:
                target_size (int): Target size for the NxN heatmap.
                aggregation (str): 'norm', 'mean', or 'max'.
                log_scale (bool): Use log scale for gradients.
                title (str): Plot title.
                cmap (str): Colormap.
        """
        if ax is not None:
            warnings.warn(
                f"{self.name} creates its own figure and will ignore the provided 'ax' argument."
            )

        # Extract relevant kwargs for the visualizer
        visualizer_kwargs = {
            'target_size': kwargs.get('target_size', 64),
            'aggregation': kwargs.get('aggregation', 'norm')
        }
        heatmap_kwargs = {
            'title': kwargs.get('title', f"Gradient Topology - {data.model_name or 'Model'}"),
            'cmap': kwargs.get('cmap', 'viridis'),
            'log_scale': kwargs.get('log_scale', True)
        }

        # Initialize the visualizer
        visualizer = GradientTopologyVisualizer(
            model=data.model,
            **visualizer_kwargs
        )

        # The visualizer's method returns fig, ax, matrix. We just need the fig.
        fig, _, _ = visualizer.create_gradient_heatmap(
            gradients=data.gradients,
            **heatmap_kwargs
        )

        return fig

# ---------------------------------------------------------------------
# Generic Data Visualization Templates
# ---------------------------------------------------------------------


class GenericMatrixVisualization(VisualizationPlugin):
    """Visualize a generic 2D matrix as a heatmap."""

    @property
    def name(self) -> str:
        return "generic_matrix"

    @property
    def description(self) -> str:
        return "Visualize a generic 2D matrix (e.g., correlation) as a heatmap"

    def can_handle(self, data: Any) -> bool:
        is_2d_ndarray = isinstance(data, np.ndarray) and data.ndim == 2
        return isinstance(data, MatrixData) or is_2d_ndarray

    def create_visualization(
            self,
            data: Union[MatrixData, np.ndarray],
            ax: Optional[plt.Axes] = None,
            **kwargs
    ) -> plt.Figure:
        """
        Create a heatmap visualization for a 2D matrix.

        Args:
            data: A MatrixData object or a raw 2D numpy array.
            ax: Optional matplotlib axes to plot on.
            **kwargs: Additional arguments like title, xlabel, ylabel,
                      annot, fmt, cmap, xticklabels, yticklabels.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.config.fig_size)
        else:
            fig = ax.get_figure()

        # Unpack data and kwargs
        if isinstance(data, MatrixData):
            matrix = data.matrix
            title = kwargs.get('title', data.title)
            xlabel = kwargs.get('xlabel', data.xlabel)
            ylabel = kwargs.get('ylabel', data.ylabel)
            xticklabels = kwargs.get('xticklabels', data.xticklabels)
            yticklabels = kwargs.get('yticklabels', data.yticklabels)
        else:
            matrix = data
            title = kwargs.get('title', 'Matrix Visualization')
            xlabel = kwargs.get('xlabel', 'X-axis')
            ylabel = kwargs.get('ylabel', 'Y-axis')
            xticklabels = kwargs.get('xticklabels')
            yticklabels = kwargs.get('yticklabels')

        annot = kwargs.get('annot', True)
        fmt = kwargs.get('fmt', '.2f')
        cmap = kwargs.get('cmap', 'viridis')

        # Plot heatmap
        sns.heatmap(
            matrix,
            ax=ax,
            cmap=cmap,
            annot=annot,
            fmt=fmt,
            xticklabels=xticklabels if xticklabels is not None else 'auto',
            yticklabels=yticklabels if yticklabels is not None else 'auto',
        )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        return fig


class ImageComparisonVisualization(VisualizationPlugin):
    """Compare multiple images side-by-side."""

    supports_ax = False

    @property
    def name(self) -> str:
        return "image_comparison"

    @property
    def description(self) -> str:
        return "Display multiple images side-by-side for comparison"

    def can_handle(self, data: Any) -> bool:
        is_list_of_arrays = (
            isinstance(data, list) and
            all(isinstance(item, np.ndarray) for item in data)
        )
        return isinstance(data, ImageData) or is_list_of_arrays

    def create_visualization(
            self,
            data: Union[ImageData, List[np.ndarray]],
            ax: Optional[plt.Axes] = None,
            **kwargs
    ) -> plt.Figure:
        """
        Create a side-by-side comparison of images.

        Args:
            data: An ImageData object or a list of numpy arrays.
            ax: Optional matplotlib axes. Note: This plugin creates its own
                figure with multiple subplots and will ignore this argument.
            **kwargs: Additional arguments like titles, cmap, super_title.
        """
        if ax is not None:
            warnings.warn(
                f"{self.name} creates its own figure and will ignore "
                "the provided 'ax' argument."
            )

        if isinstance(data, ImageData):
            images = data.images
            titles = list(kwargs.get('titles', data.titles))
            super_title = kwargs.get('super_title', data.super_title)
        else:
            images = data
            titles = list(kwargs.get('titles', []))
            super_title = kwargs.get('super_title', 'Image Comparison')

        n_images = len(images)
        if n_images == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, 'No images to display', ha='center', va='center')
            return fig

        # Ensure titles list matches number of images
        if len(titles) < n_images:
            titles.extend([f'Image {i+1}' for i in range(len(titles), n_images)])

        fig, axes = plt.subplots(1, n_images, figsize=(4 * n_images, 4))
        axes = np.atleast_1d(axes)

        cmap = kwargs.get('cmap', 'gray')

        for i, (img, title) in enumerate(zip(images, titles)):
            ax_sub = axes[i]
            # Handle single-channel images correctly
            if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
                im = ax_sub.imshow(img.squeeze(), cmap=cmap)
            else:
                im = ax_sub.imshow(img)

            ax_sub.set_title(title)
            ax_sub.axis('off')
            # A colour bar explains scalar data; an RGB image has no scalar scale
            if im.get_array().ndim == 2:
                fig.colorbar(im, ax=ax_sub, fraction=0.046, pad=0.04)

        if super_title:
            fig.suptitle(super_title, fontsize=self.config.resolved_title_fontsize() * 1.2)

        return fig