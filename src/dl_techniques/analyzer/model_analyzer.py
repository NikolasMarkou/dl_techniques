"""Orchestrate a multi-faceted analysis of deep learning models.

This class serves as the central coordinator for a comprehensive model
analysis toolkit. It is designed not as a monolithic analyzer, but as a
facade that delegates tasks to a suite of specialized, modular components.
This architecture provides a unified interface for executing complex,
multi-dimensional evaluations of Keras models, moving beyond simple
performance metrics to reveal deeper insights into model behavior, training
quality, and generalization potential.

The analysis pipeline is initiated by the `analyze` method, which follows a
structured lifecycle:
1.  **Data Preparation**: Caches model predictions on a sampled subset of
    data to prevent redundant computations across data-dependent analyses.
2.  **Delegation to Analyzers**: Iteratively invokes specialized analyzer
    classes (e.g., `SpectralAnalyzer`, `CalibrationAnalyzer`), each
    responsible for computing a distinct set of metrics.
3.  **Result Aggregation**: Consolidates all computed metrics into a
    structured `AnalysisResults` object.
4.  **Visualization**: Passes the aggregated results to corresponding
    visualizer classes to generate publication-quality plots.
5.  **Serialization**: Exports all raw metrics to a JSON file for
    reproducibility and external use.

Foundational Mathematics & Concepts
----------------------------------
The `ModelAnalyzer` orchestrates several analyses, each grounded in
specific mathematical principles to diagnose different aspects of a model:

-   **Spectral Analysis (WeightWatcher)**: This analysis is based on the
    principle that the weight matrices of well-trained deep neural networks
    exhibit statistical properties predicted by Random Matrix Theory and
    heavy-tailed self-regularization. It examines the Empirical Spectral
    Density (ESD) of layer weight matrices (W), specifically the eigenvalues
    of the correlation matrix WW^T. The core insight is that the tail of
    the ESD can be accurately modeled by a truncated power-law distribution,
    P(λ) ~ λ^(-α). The power-law exponent, α, serves as a powerful proxy for
    generalization quality, often without requiring test data. Following
    WeightWatcher, an α between 2.0 and 6.0 indicates a well-trained ("good")
    model, while α < 2.0 indicates over-training (a very heavy-tailed spectrum)
    and α > 6.0 indicates under-training. This module also computes SVD-based metrics like stable
    rank and concentration scores (Gini coefficient) to measure the
    distribution of information within the weights.

-   **Calibration Analysis**: This assesses the reliability of a model's
    probabilistic predictions. It primarily uses the Expected Calibration
    Error (ECE), which measures the discrepancy between a model's confidence
    and its accuracy. ECE is calculated by partitioning predictions into M
    confidence bins and computing the weighted average of the difference
    between each bin's accuracy (acc(B_m)) and confidence (conf(B_m)):
    ECE = Σ_{m=1 to M} (|B_m|/n) * |acc(B_m) - conf(B_m)|.
    A lower ECE indicates better calibration. The Brier score is also used
    as a proper scoring rule that measures both calibration and resolution.

-   **Information Flow Analysis**: This analysis diagnoses network pathologies
    like information bottlenecks. A key metric is the 'effective rank' of a
    layer's activation matrix (A). The effective rank is derived from the
    singular values (σ_i) of A, computed via Singular Value Decomposition
    (SVD). It is calculated as the exponential of the Shannon entropy of the
    normalized singular values, providing a measure of the dimensionality of
    the feature space learned by the layer. A sharp drop in effective rank
    between layers can indicate a bottleneck where information is lost.

-   **Hyperparameter Optimization (Pareto Analysis)**: For comparing multiple
    models (e.g., from a hyperparameter sweep), the `create_pareto_analysis`
    method implements a multi-objective optimization concept. It identifies
    the 'Pareto front' of models that represent the best possible trade-offs
    between competing objectives, such as maximizing validation accuracy
    while minimizing overfitting. A solution is Pareto-optimal if it is
    impossible to improve one objective without worsening another.

References
----------
1.  Martin, C., & Mahoney, M. W. (2019). Predicting the Generalization
    Gap in Deep Networks with Margin Distributions. ICLR.
2.  Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration
    of modern neural networks. ICML.
3.  Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good
    probabilities with supervised learning. ICML.

"""

import dataclasses
import json
import keras
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Union, Any, Set

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .config import AnalysisConfig
from .data_types import DataInput, AnalysisResults
from .utils import (find_pareto_front, normalize_metric, DataSampler, make_rng,
                    recursively_get_layers,
                    OutputStatistics, to_full_precision, reduced_precision_epsilon,
                    OUTPUT_ACTIVATION_SOFTMAX, OUTPUT_ACTIVATION_SIGMOID,
                    OUTPUT_ACTIVATION_LOGITS)
from . import spectral_metrics, spectral_utils
from .constants import ACC_PATTERNS, SmoothingMethod

from .analyzers.weight_analyzer import WeightAnalyzer
from .analyzers.calibration_analyzer import CalibrationAnalyzer
from .analyzers.information_flow_analyzer import InformationFlowAnalyzer
from .analyzers.training_dynamics_analyzer import TrainingDynamicsAnalyzer
from .analyzers.spectral_analyzer import SpectralAnalyzer
from .analyzers.fisher_analyzer import FisherAnalyzer
from .fisher_metrics import FisherSignal

from .visualizers.weight_visualizer import WeightVisualizer
from .visualizers.summary_visualizer import SummaryVisualizer
from .visualizers.calibration_visualizer import CalibrationVisualizer
from .visualizers.information_flow_visualizer import InformationFlowVisualizer
from .visualizers.training_dynamics_visualizer import TrainingDynamicsVisualizer
from .visualizers.spectral_visualizer import SpectralVisualizer
from .visualizers.fisher_visualizer import FisherVisualizer

from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------

# Time formatting
TIMESTAMP_FORMAT: str = '%Y%m%d_%H%M%S'

# Expanded color palette for consistent model visualization with 20 distinct colors
MODEL_COLOR_PALETTE: List[str] = [
    '#1f77b4',  # Blue
    '#ff7f0e',  # Orange
    '#2ca02c',  # Green
    '#d62728',  # Red
    '#9467bd',  # Purple
    '#8c564b',  # Brown
    '#e377c2',  # Pink
    '#bcbd22',  # Olive
    '#17becf',  # Cyan
    '#000000',  # Black
    '#7f7f7f',  # Gray
    '#ff1493',  # Deep Pink
    '#00ced1',  # Dark Turquoise
    '#ffd700',  # Gold
    '#dc143c',  # Crimson
    '#4682b4',  # Steel Blue
    '#32cd32',  # Lime Green
    '#ff4500',  # Orange Red
    '#da70d6',  # Orchid
    '#20b2aa'   # Light Sea Green
]

# Analysis type identifiers
ANALYSIS_TYPE_WEIGHTS: str = 'weights'
ANALYSIS_TYPE_CALIBRATION: str = 'calibration'
ANALYSIS_TYPE_INFORMATION_FLOW: str = 'information_flow'
ANALYSIS_TYPE_TRAINING_DYNAMICS: str = 'training_dynamics'
ANALYSIS_TYPE_SPECTRAL: str = 'spectral'
ANALYSIS_TYPE_FISHER: str = 'fisher'

# Analysis types that require input data to function
DATA_REQUIRED_ANALYSES: Set[str] = {ANALYSIS_TYPE_CALIBRATION, ANALYSIS_TYPE_INFORMATION_FLOW,
                                    ANALYSIS_TYPE_FISHER}

# Keys of `AnalysisResults.analysis_failures` that are not an analysis type
VISUALIZER_FAILURE_PREFIX: str = 'visualizer:'
ANALYSIS_FAILED_OUTSIDE_AN_ANALYZER: str = 'analysis'

# File naming constants
DEFAULT_RESULTS_FILENAME: str = "analysis_results.json"

# Metric name patterns for evaluation standardization
ACCURACY_METRIC_PATTERNS: List[str] = [
    'compile_metrics',
    'categorical_accuracy',
    'sparse_categorical_accuracy'
]

# Default directory naming
OUTPUT_DIR_PREFIX: str = "analysis_"

# Status indicators for model processing
STATUS_SUCCESS: str = 'success'
STATUS_EVALUATION_FAILED: str = 'evaluation_failed'
STATUS_ERROR: str = 'error'
STATUS_UNKNOWN: str = 'unknown'

# Cache entry keys
CACHE_KEY_LOGITS: str = 'logits'

CACHE_KEY_PREDICTIONS: str = 'predictions'
CACHE_KEY_X_DATA: str = 'x_data'
CACHE_KEY_Y_DATA: str = 'y_data'
CACHE_KEY_MULTI_INPUT: str = 'multi_input'
CACHE_KEY_STATUS: str = 'status'
CACHE_KEY_ERROR: str = 'error'
CACHE_KEY_PIXEL_COUNTS: str = 'pixel_counts'

# Per-pixel (mask) models, plan-2026-10-31T180033-2faf890a/D-020. A model whose static
# output has this many axes or more takes `_cache_pixel_predictions`; every other model
# takes the original lines of `_cache_predictions` untouched.
PER_PIXEL_MIN_RANK: int = 4
PER_PIXEL_BATCH_SIZE: int = 16
# `AnalysisConfig` fields only the per-pixel path reads. They reach the published `config`
# block only when that path ran, so an artifact of a rank-2 model is byte-for-byte what it
# was before the fields existed.
PER_PIXEL_CONFIG_FIELDS: frozenset = frozenset({'ignore_label', 'max_pixels'})
# `AnalysisConfig` fields that reach the published `config` block only when they are set
# (plan-2026-10-31T180033-2faf890a/D-040): an artifact of a run that never set one is what it
# was before the field existed.
SET_ONLY_CONFIG_FIELDS: frozenset = frozenset({'prediction_batch_size'})


def _training_metrics_hold(results: AnalysisResults, model_name: str) -> bool:
    """Whether any per-model table of the training metrics has an entry for ``model_name``."""
    metrics = results.training_metrics
    return metrics is not None and any(
        model_name in value for value in vars(metrics).values() if isinstance(value, dict))


# What "this analysis produced a result for this model" means, one test per analysis type
# (plan-2026-10-31T180033-2faf890a step 14.3). `weight_pca` is cross-model and is not one of
# them: a single model never has one.
RESULT_PRODUCED = {
    ANALYSIS_TYPE_WEIGHTS: lambda r, m: bool(r.weight_stats.get(m)),
    ANALYSIS_TYPE_CALIBRATION: lambda r, m: m in r.calibration_metrics,
    ANALYSIS_TYPE_INFORMATION_FLOW: lambda r, m: m in r.information_flow,
    ANALYSIS_TYPE_TRAINING_DYNAMICS: _training_metrics_hold,
    ANALYSIS_TYPE_SPECTRAL: lambda r, m: m in r.spectral_summary_per_model,
    # A failed Fisher model keeps a `fisher_summary_per_model` row (status 'failed'), so the
    # test is for a COMPLETED output; the failure then reaches `analysis_failures` like
    # every other analysis'.
    ANALYSIS_TYPE_FISHER: lambda r, m: m in r.fisher_outputs,
}

# Visualization parameters
PARETO_SCATTER_SIZE: int = 100
PARETO_STAR_SIZE: int = 200
PARETO_LINE_WIDTH: int = 2
PARETO_ALPHA: float = 0.7
PARETO_STAR_ALPHA: float = 0.5

# Default metric values
DEFAULT_METRIC_VALUE: float = 0.0

# DECISION plan-2026-09-01T225724-e79ad4bd/D-036
# `accuracy` is reported as None when it is UNKNOWN, never as
# `DEFAULT_METRIC_VALUE`. 0.0 is a value a real classifier can produce, so a 0.0
# sentinel is indistinguishable from a model that got every sample wrong — the
# same failure D-010 fixed for `pl_pvalue` and D-019 for a truncated spectrum.
# Do NOT "tidy" these Nones back to 0.0 to keep the column float-typed.
# See decisions.md D-036.
ACCURACY_UNAVAILABLE: None = None

# DECISION plan-2026-09-02T062406-e2aa52ef/D-003
# The SAME argument, for `loss`. D-036 removed the 0.0 sentinel for `accuracy`
# and left it in place here, so one record reported the accuracy honestly as
# `None` and the loss as `0.0` — a PERFECT score — for a model that was never
# evaluated at all. Do NOT restore `DEFAULT_METRIC_VALUE` on a failure branch to
# keep the column float-typed; read `status` before reading the number.
# See decisions.md D-003.
LOSS_UNAVAILABLE: None = None

#: Keras metric classes that measure classification accuracy. Resolution is by
#: CLASS first because Keras 3 reports the aggregated compiled metric under the
#: name ``compile_metrics``, which no substring rule over ``'acc'`` can match.
_ACCURACY_METRIC_CLASSES = tuple(
    cls for cls in (
        getattr(keras.metrics, name, None) for name in (
            "Accuracy", "BinaryAccuracy", "CategoricalAccuracy",
            "SparseCategoricalAccuracy", "TopKCategoricalAccuracy",
            "SparseTopKCategoricalAccuracy",
        )
    ) if isinstance(cls, type)
)

# JSON serialization parameters
JSON_INDENT: int = 2

# DECISION plan-2026-09-01T225724-e79ad4bd/D-040
# Stamp every saved artifact so it is self-identifying. `per_class_ece` changed
# MEANING while keeping its key (masked top-1 ECE -> Kull classwise ECE, D-015),
# so an older `analysis_results.json` compares silently against a different
# quantity. BUMP this whenever a published key changes meaning or is removed —
# an added key alone does not need a bump. An artifact with no `schema_version`
# predates the stamp. See decisions.md D-040.
# Bumped 2 -> 3 by plan-2026-09-02T041737-e85f2027/D-005: `trap_threshold` is now
# `lambda_plus + c_TW*lambda_plus*M^(-2/3)*f(Q)` rather than
# `lambda_plus + c_TW*sqrt((1/sqrt(Q))*lambda_plus^(2/3)*M^(-2/3))`. It is a
# different function of the same spectrum, not a rescaling of the old one, and
# `has_trap`, `num_rand_spikes`, `trap_severity` and `trap_severity_label` move
# with it.
# Bumped 3 -> 4 by plan-2026-09-02T062406-e2aa52ef/D-003: `loss` is now `null`
# rather than `0.0` for a model whose evaluation failed, and `weight_stats[m][w]`
# carries `status`/`degenerate_fields` with substituted rather than NaN moments.
# An artifact written before the bump reports an unevaluated model's loss as a
# perfect 0.0, so the two cannot be compared without reading this stamp.
# Bumped 4 -> 5 by the Fisher analysis: the artifact gains `fisher_summary`,
# `fisher_summary_per_model`, `fisher_gradient_recall`, `fisher_token_level` and
# `fisher_persistence` (and, only under `json_include_fisher_raw`, the per-parameter
# `fisher_analysis` table). Existing keys keep their meaning.
RESULTS_SCHEMA_VERSION: int = 5


# ---------------------------------------------------------------------

def _analyzer_version() -> str:
    """Return the analyzer package version, or ``'unknown'``.

    Read lazily and defensively: `dl_techniques.analyzer.__init__` imports this
    module, so a module-level `from . import __version__` would be circular.

    Returns:
        The `dl_techniques.analyzer.__version__` string, or `'unknown'` if it
        cannot be read.
    """
    try:
        from dl_techniques import analyzer as _analyzer_package
        return str(getattr(_analyzer_package, '__version__', 'unknown'))
    except Exception:  # pragma: no cover - defensive
        return 'unknown'


def _iter_leaf_metrics(metric: Any, _depth: int = 0) -> Any:
    """Yield the leaf ``keras.metrics.Metric`` objects under ``metric``.

    Keras 3 wraps the compiled metrics in a ``CompileMetrics`` container whose
    own ``.metrics`` holds the user's metric objects, so a flat read of
    ``model.metrics`` never sees them. Recursion is depth-capped because a
    ``Metric`` is not required to have an acyclic ``.metrics`` graph.

    Args:
        metric: A ``keras.metrics.Metric``, a ``keras.Model``, or any object
            exposing a ``metrics`` list.
        _depth: Internal recursion depth; not part of the contract.

    Yields:
        Leaf metric objects, i.e. those with no non-empty ``.metrics`` list.
    """
    children = getattr(metric, 'metrics', None)
    if _depth < 4 and isinstance(children, (list, tuple)) and children:
        for child in children:
            yield from _iter_leaf_metrics(child, _depth + 1)
    elif _depth > 0:
        yield metric


def _flat_metric_results(model: keras.Model) -> Dict[str, float]:
    """Read the compiled metrics under the names the caller compiled them with.

    Args:
        model: A compiled Keras model whose metric state is already populated
            (i.e. immediately after ``evaluate``).

    Returns:
        Mapping ``metric name -> float``. Empty if the model exposes no
        ``get_metrics_result`` or if any value refuses to become a float; this
        is a best-effort enrichment and must never fail an evaluation.
    """
    getter = getattr(model, 'get_metrics_result', None)
    if not callable(getter):
        return {}
    try:
        raw = getter()
    except Exception as e:  # pragma: no cover - defensive
        logger.debug(f"get_metrics_result() failed for {model.name}: {e}")
        return {}
    flat: Dict[str, float] = {}
    for name, value in (raw or {}).items():
        try:
            flat[str(name)] = float(value)
        except (TypeError, ValueError):
            continue
    return flat


def _resolve_accuracy(model: keras.Model,
                      metric_dict: Dict[str, Any]) -> Optional[float]:
    """Find the accuracy the model was compiled with, or ``None``.

    Resolution order: by metric CLASS (authoritative — it survives any renaming
    the user or Keras applies), then by name over ``ACC_PATTERNS``.

    Args:
        model: The evaluated model.
        metric_dict: Metric name -> value for this evaluation, already flattened.

    Returns:
        The accuracy as a float, or ``None`` when the model has no accuracy
        metric. ``None`` and not ``0.0``: see the ``ACCURACY_UNAVAILABLE``
        anchor.
    """
    if _ACCURACY_METRIC_CLASSES:
        try:
            for metric in _iter_leaf_metrics(model):
                if not isinstance(metric, _ACCURACY_METRIC_CLASSES):
                    continue
                name = getattr(metric, 'name', None)
                if name in metric_dict:
                    try:
                        return float(metric_dict[name])
                    except (TypeError, ValueError):
                        pass
                try:
                    return float(metric.result())
                except Exception:  # pragma: no cover - defensive
                    continue
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"accuracy resolution by class failed: {e}")

    for name, value in metric_dict.items():
        lowered = str(name).lower()
        if not any(pattern in lowered for pattern in ACC_PATTERNS):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue

    return ACCURACY_UNAVAILABLE


# ---------------------------------------------------------------------


def _first_sample(x_data: Union[np.ndarray, Dict[str, np.ndarray]]) -> Any:
    """The first input of ``x_data`` (an array or a dict of arrays), as a batch of one.

    Args:
        x_data: The sampled inputs.

    Returns:
        ``x_data[:1]``, or the dict of such slices; ``None`` when there is nothing to take.
    """
    if isinstance(x_data, dict):
        return {k: v[:1] for k, v in x_data.items()} if x_data else None
    return x_data[:1] if len(x_data) else None


class ModelAnalyzer:
    """
    Model analyzer with training dynamics and improved visualizations.

    This is the main coordinator class that orchestrates all analysis and
    visualization components. It supports multiple types of analysis including
    weight distribution analysis, model calibration assessment, information
    flow analysis, training dynamics evaluation, and spectral analysis.

    The analyzer is designed to handle both single-input and multi-input models,
    with special handling and warnings for multi-input architectures that may
    have limited compatibility with certain analyses.

    Attributes:
        models (Dict[str, keras.Model]): Dictionary mapping model names to Keras models
        config (AnalysisConfig): Configuration object controlling analysis behavior
        output_dir (Path): Directory where results and visualizations are saved
        results (AnalysisResults): Container for all analysis results
        model_colors (Dict[str, str]): Consistent color mapping for visualizations
        analyzers (Dict[str, Any]): Dictionary of analysis modules
    """

    def __init__(
        self,
        models: Dict[str, keras.Model],
        config: Optional[AnalysisConfig] = None,
        output_dir: Optional[Union[str, Path]] = None,
        training_history: Optional[Dict[str, Dict[str, List[float]]]] = None,
        fisher_signal: Optional[FisherSignal] = None
    ) -> None:
        """
        Initialize the analyzer.

        Args:
            models: Dictionary mapping model names to Keras models. At least one model
                   must be provided.
            config: Analysis configuration object. If None, default configuration is used.
            output_dir: Output directory for plots and results. If None, creates timestamped
                       directory automatically.
            training_history: Optional training history for each model, used for training
                            dynamics analysis. Should map model names to dictionaries
                            containing metric histories.
            fisher_signal: Callables and models the Fisher analysis needs for its gradient
                          arm or a custom likelihood (reward, teacher, nu log-probability,
                          sampler). Kept out of ``config`` because ``save_results``
                          serializes every public config field.

        Raises:
            ValueError: If no models are provided in the models dictionary.
        """
        if not models:
            raise ValueError("At least one model must be provided")

        self.models: Dict[str, keras.Model] = models
        self.config: AnalysisConfig = config or AnalysisConfig()
        self._fisher_signal: Optional[FisherSignal] = fisher_signal

        # Create output directory with timestamp if not provided
        if output_dir is None:
            timestamp = datetime.now().strftime(TIMESTAMP_FORMAT)
            output_dir = f"{OUTPUT_DIR_PREFIX}{timestamp}"
        self.output_dir: Path = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set up plotting style based on configuration
        self.config.setup_plotting_style()

        # Initialize results container
        self.results: AnalysisResults = AnalysisResults(config=self.config)

        # Store training history if provided for training dynamics analysis
        if training_history:
            self.results.training_history = training_history

        # Cache for storing model predictions to avoid redundant computation
        # Structure: {model_name: {predictions: array, x_data: array, y_data: array, ...}}
        self._prediction_cache: Dict[str, Dict[str, Any]] = {}

        # Track multi-input models for special handling
        # Multi-input models require different data handling and may have limited analysis support
        self._multi_input_models: Set[str] = set()
        self._identify_multi_input_models()

        # Models whose predictions took the per-pixel path in `_cache_predictions`.
        self._per_pixel_models: Set[str] = set()

        # Initialize model colors for consistent visualization across all plots
        self.model_colors: Dict[str, str] = {}
        self._setup_model_colors()

        # Initialize all analyzer modules
        self._init_analyzers()

        logger.info(f"ModelAnalyzer initialized with {len(models)} models")
        if self._multi_input_models:
            logger.info(f"Detected multi-input models: {self._multi_input_models}")

    def _identify_multi_input_models(self) -> None:
        """
        Identify models with multiple inputs for special handling.

        Multi-input models require different data preprocessing and may not be
        compatible with all analysis types. This method identifies such models
        early to provide appropriate warnings and handling.
        """
        for model_name, model in self.models.items():
            try:
                # Check if model has multiple input tensors
                if hasattr(model, 'inputs') and len(model.inputs) > 1:
                    self._multi_input_models.add(model_name)
                    logger.debug(f"Model {model_name} identified as multi-input ({len(model.inputs)} inputs)")
            except Exception as e:
                logger.debug(f"Could not determine input structure for {model_name}: {e}")

    def _setup_model_colors(self) -> None:
        """
        Set up consistent colors for models across all visualizations.

        Assigns colors from a predefined palette to ensure consistent
        representation of models across different plots and analyses.
        Colors are assigned alphabetically by model name for consistency.
        """
        # Sort model names for consistent color assignment across runs
        model_names = sorted(self.models.keys())

        # Cycle through color palette if we have more models than colors
        color_palette = MODEL_COLOR_PALETTE[:len(model_names)]
        if len(model_names) > len(MODEL_COLOR_PALETTE):
            # Extend palette by repeating colors if necessary
            color_palette = (MODEL_COLOR_PALETTE * ((len(model_names) // len(MODEL_COLOR_PALETTE)) + 1))[:len(model_names)]

        self.model_colors = dict(zip(model_names, color_palette))

    def __enter__(self) -> 'ModelAnalyzer':
        """Enter a scope whose exit undoes this analyzer's global style mutation.

        Returns:
            ModelAnalyzer: This analyzer, unchanged.
        """
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        """Restore the matplotlib rcParams captured at construction.

        Args:
            exc_type: Exception class, if the scope is leaving on an exception.
            exc_value: Exception instance, if any.
            traceback: Traceback, if any.

        Returns:
            bool: Always ``False`` — no exception is suppressed.
        """
        # DECISION plan-2026-09-01T225724-e79ad4bd/D-039
        # This is the ONLY shipped path that undoes `setup_plotting_style`'s
        # process-global matplotlib mutation. `ModelAnalyzer.__init__` calls
        # `setup_plotting_style()` unconditionally, and rcParams outlive the
        # object, so a plain `ModelAnalyzer(...)` still leaks the style for the
        # rest of the process BY DESIGN — every visualizer reads the global
        # state and `create_pareto_analysis` RETURNS a Figure the caller may
        # save later, so scoping the style with `rc_context` would silently
        # strip `savefig.dpi` from that figure (D-029). Callers who care use
        # `with ModelAnalyzer(...) as analyzer:` or call
        # `config.restore_plotting_style()` themselves. Do NOT move the restore
        # into `analyze()`: the dashboard and pareto helpers run after it.
        # See decisions.md D-039.
        self.config.restore_plotting_style()
        return False

    def _init_analyzers(self) -> None:
        """
        Initialize all analyzer instances.

        Creates instances of all available analyzers with the current
        models and configuration. Each analyzer is responsible for
        one type of analysis (weights, calibration, etc.).
        """
        self.analyzers: Dict[str, Any] = {
            ANALYSIS_TYPE_WEIGHTS: WeightAnalyzer(self.models, self.config),
            ANALYSIS_TYPE_CALIBRATION: CalibrationAnalyzer(self.models, self.config),
            ANALYSIS_TYPE_INFORMATION_FLOW: InformationFlowAnalyzer(self.models, self.config),
            ANALYSIS_TYPE_TRAINING_DYNAMICS: TrainingDynamicsAnalyzer(self.models, self.config),
            ANALYSIS_TYPE_SPECTRAL: SpectralAnalyzer(self.models, self.config),
            ANALYSIS_TYPE_FISHER: FisherAnalyzer(self.models, self.config, self._fisher_signal),
        }

    def analyze(
        self,
        data: Optional[Union[DataInput, tuple, Any]] = None,
        analysis_types: Optional[Set[str]] = None
    ) -> AnalysisResults:
        """
        Run comprehensive or selected analyses on models.

        This is the main entry point for running analyses. It coordinates
        data preprocessing, analysis execution, visualization creation,
        and result serialization.

        Args:
            data: Input data for analyses that require it. Can be DataInput object,
                 tuple of (x_data, y_data), or any object with x_data/y_data attributes.
                 Required for calibration and information flow analyses.
            analysis_types: Set of analysis types to run. If None, runs analyses
                          based on configuration flags. Valid types: 'weights',
                          'calibration', 'information_flow', 'training_dynamics', 'spectral', 'fisher'.

        Returns:
            AnalysisResults object containing all computed metrics, statistics,
            and analysis outputs.

        Raises:
            ValueError: If data is required for selected analyses but not provided.
        """
        # Determine which analyses to run based on config if not specified
        if analysis_types is None:
            analysis_types = {
                ANALYSIS_TYPE_WEIGHTS if self.config.analyze_weights else None,
                ANALYSIS_TYPE_CALIBRATION if self.config.analyze_calibration else None,
                ANALYSIS_TYPE_INFORMATION_FLOW if self.config.analyze_information_flow else None,
                ANALYSIS_TYPE_TRAINING_DYNAMICS if self.config.analyze_training_dynamics else None,
                ANALYSIS_TYPE_SPECTRAL if self.config.analyze_spectral else None,
                ANALYSIS_TYPE_FISHER if self.config.analyze_fisher else None,
            }
            # Remove None values from the set
            analysis_types.discard(None)

        # Validate that data is provided for analyses that require it
        if analysis_types & DATA_REQUIRED_ANALYSES and data is None:
            raise ValueError(f"Data is required for: {analysis_types & DATA_REQUIRED_ANALYSES}")

        logger.info(f"Running analyses: {analysis_types}")

        # Convert data to standard DataInput format for consistent handling
        if data is not None:
            if isinstance(data, tuple):
                data = DataInput.from_tuple(data)
            elif not isinstance(data, DataInput):
                data = DataInput.from_object(data)

        # Cache model predictions if needed for data-dependent analyses
        # This avoids redundant computation across different analyses
        try:
            if data is not None and analysis_types & DATA_REQUIRED_ANALYSES:
                self._cache_predictions(data)
        except Exception as e:
            # Nothing was computed yet, but the cause is written down before it propagates.
            self._record_exception(ANALYSIS_FAILED_OUTSIDE_AN_ANALYZER, e)
            self.save_results()
            raise

        # DECISION plan-2026-10-31T180033-2faf890a/D-027
        # One analysis raising must not lose the others' results, and no analysis that
        # raises or produces nothing may be silent. Each analyzer runs in isolation: its
        # exception is recorded in `results.analysis_failures`, the remaining analyses
        # and the figures still run, the file is written, and the FIRST exception is
        # re-raised at the end, so a direct caller of `analyze()` still sees it (a bug in
        # an analyzer is not swallowed; it is also no longer the only trace of the run).
        # Do NOT write the file after the figures only: a figure that crashed used to take
        # every computed result with it (the file was never written).
        first_error: Optional[Exception] = None
        attempted: List[str] = []
        raised: Set[str] = set()
        for analysis_type in analysis_types:
            if analysis_type in self.analyzers:
                analyzer = self.analyzers[analysis_type]

                # Check if analyzer requires data and skip if not available
                if analyzer.requires_data() and data is None:
                    logger.warning(f"Skipping {analysis_type} analysis - requires data")
                    continue

                # Special handling for multi-input models
                # Some analyses may have limited functionality with multi-input architectures
                if (analyzer.requires_data() and
                    analysis_type in [ANALYSIS_TYPE_CALIBRATION, ANALYSIS_TYPE_INFORMATION_FLOW] and
                    self._multi_input_models):
                    # Every model in self.models is analyzed, so every multi-input model
                    # is affected. Intersecting with `analysis_types` compared
                    # analysis-type names against MODEL names and was always empty.
                    affected_models = self._multi_input_models
                    logger.warning(f"Limited {analysis_type} analysis for multi-input models: {affected_models}")

                # Execute the analysis
                attempted.append(analysis_type)
                try:
                    analyzer.analyze(self.results, data, self._prediction_cache)
                except Exception as e:
                    logger.error(f"The {analysis_type} analysis raised: {type(e).__name__}: {e}",
                                 exc_info=True)
                    self._record_exception(analysis_type, e)
                    raised.add(analysis_type)
                    first_error = first_error or e
                    continue

                if analysis_type == ANALYSIS_TYPE_CALIBRATION:
                    self._record_pixel_counts()

        self._record_missing_results(attempted)

        # The numbers are on disk before any figure is drawn.
        self.save_results()

        # Generate visualizations for completed analyses
        self._create_visualizations(analysis_types - raised)

        # Create comprehensive summary dashboard
        self._create_summary_dashboard_isolated()

        if any(name.startswith(VISUALIZER_FAILURE_PREFIX) for name in self.results.analysis_failures):
            self.save_results()  # a figure failure is part of the record
        if first_error is not None:
            raise first_error

        return self.results

    def _record_exception(self, analysis: str, error: Exception) -> None:
        """Record a raised exception as the reason ``analysis`` left no result.

        Args:
            analysis: The analysis name.
            error: The exception; its type and text are the reason.
        """
        self.results.record_failure(analysis, '*', f"{type(error).__name__}: {error}")

    def _record_missing_results(self, attempted: List[str]) -> None:
        """Name every attempted analysis that left no result for a model.

        An analyzer that swallows an exception has recorded the cause already (the first
        reason wins). What is left is an analysis that ran and produced nothing, which gets
        a plain sentence, so "requested" and "produced" are compared, not assumed.

        Args:
            attempted: The analysis types that ran (not those skipped for lack of data).
        """
        for analysis_type in attempted:
            produced = RESULT_PRODUCED.get(analysis_type)
            if produced is None or '*' in self.results.analysis_failures.get(analysis_type, {}):
                continue
            for model_name in self.models:
                if not produced(self.results, model_name):
                    self.results.record_failure(
                        analysis_type, model_name,
                        "the analysis ran and produced no result for this model")

    def _infer_output_activation(
            self, model_name: str, predictions: np.ndarray) -> str:
        """Decide what a model's final layer emits.

        Args:
            model_name: Name of the model, used only for the log line.
            predictions: The model's raw output array.

        Returns:
            One of ``'softmax'``, ``'sigmoid'`` or ``'logits'``. Only ``'logits'``
            is softmaxed by the caller.
        """
        statistics = OutputStatistics()
        if self.config.output_activation is None:
            statistics.update(predictions)
        return self._activation_from_statistics(model_name, statistics)

    def _activation_from_statistics(
            self, model_name: str, statistics: OutputStatistics) -> str:
        """The decision of :meth:`_infer_output_activation`, from statistics already collected.

        Args:
            model_name: Name of the model, used only for the log line.
            statistics: The raw output of the model folded in batch by batch. Read only when
                the user did not pin ``config.output_activation``.

        Returns:
            One of ``'softmax'``, ``'sigmoid'`` or ``'logits'``.
        """
        if self.config.output_activation is not None:
            return self.config.output_activation

        # The decision (and its D-032 rationale) lives in
        # `utils.classify_output_activation`, shared with the Fisher analyzer.
        activation, reason = statistics.classify()

        logger.info(
            f"{model_name}: inferred output activation '{activation}' "
            f"({reason}). Set config.output_activation to override.")
        return activation

    @staticmethod
    def _probabilities_from_scores(
            scores: np.ndarray, activation: str, reduced_precision: bool) -> np.ndarray:
        """Turn full-precision raw scores into class probabilities.

        Args:
            scores: Raw model output, ``float32`` or wider (see ``to_full_precision``).
            activation: ``'softmax'``, ``'sigmoid'`` or ``'logits'``.
            reduced_precision: Whether the model emitted 16-bit floats. A 16-bit softmax
                row sums to 1 only within a few epsilons of its dtype, which the
                calibration analyzer's multi-label test (1e-3) reads as independent
                sigmoids, so such rows are renormalised in ``float32``.

        Returns:
            Probabilities, same shape as ``scores``. Logits are softmaxed; a softmax or
            sigmoid output is returned as it is, except for the 16-bit renormalisation.
        """
        if activation == OUTPUT_ACTIVATION_LOGITS:
            return np.array(keras.ops.softmax(scores, axis=-1))
        if reduced_precision and activation == OUTPUT_ACTIVATION_SOFTMAX:
            return scores / scores.sum(axis=-1, keepdims=True)
        return scores

    def _cache_predictions(self, data: DataInput) -> None:
        """
        Cache model predictions to avoid redundant computation.

        Pre-computes and stores model predictions and evaluations to be reused
        across different analyses. Uses DataSampler to robustly handle various
        input formats (Arrays, Dicts, TF Datasets) and enforces sampling limits.

        Args:
            data: Input data containing x_data and y_data for predictions.
        """
        logger.info("Preparing data for analysis...")

        # Use the robust DataSampler to handle TF Datasets, Dicts, and large arrays
        # This returns a new DataInput with clean numpy arrays of size <= n_samples
        sampled_data = DataSampler.sample(
            data, self.config.n_samples, rng=make_rng(self.config.random_state))

        x_data = sampled_data.x_data
        y_data = sampled_data.y_data

        if isinstance(x_data, dict) and not x_data:
            raise ValueError("x_data is an empty dictionary — no input data available for analysis.")
        sample_size = len(x_data) if not isinstance(x_data, dict) else len(next(iter(x_data.values())))
        logger.info(f"Using {sample_size} samples for analysis.")

        logger.info("Caching model predictions...")

        for model_name, model in tqdm(self.models.items(), desc="Computing predictions"):
            try:
                # DECISION plan-2026-10-31T180033-2faf890a/D-020
                # A model that emits one class vector per pixel, `(N, H, W, C)`, gets
                # its OWN cache entry: flattened to `(P, C)` / `(P,)` with void dropped,
                # so the calibration analyzer below runs UNCHANGED on a rank-2 cache.
                # Do NOT widen `calibration_analyzer.py` to understand rank 4: it reads
                # `shape[1]` (here H) as the class count in a dozen places and the
                # F-046/F-047 label-encoding anchors guard it. Do NOT hand it the full
                # `(N, H, W, C)` array either: measured, it raises on the multi-hot
                # test and a one-hot mask gives a WRONG ECE (0.5375 for a hand 0.35).
                # Every model of rank < 4 takes the original lines below.
                if self.outputs_per_pixel(model, sample=_first_sample(x_data)):
                    self._prediction_cache[model_name] = self._cache_pixel_predictions(
                        model_name, model, x_data, y_data)
                    self._per_pixel_models.add(model_name)
                    continue

                # Run prediction
                predictions = model.predict(
                    x_data, batch_size=self.config.prediction_batch_size, verbose=0)

                # Calibration needs probabilities, so a logit head must be
                # softmaxed. Which head this is comes from the config when the user
                # pinned it, and is inferred otherwise.
                activation = self._infer_output_activation(model_name, predictions)

                # A model under a mixed-precision policy emits float16/bfloat16. Its
                # softmax is taken in float32 (a float16 one is imprecise enough to fail
                # the multi-label test downstream) and a 16-bit softmax output is
                # renormalised in float32; a float32/float64 model is passed through
                # untouched, so its numbers are the ones it always had.
                reduced = reduced_precision_epsilon(np.asarray(predictions).dtype) is not None
                predictions = to_full_precision(predictions)
                probabilities = self._probabilities_from_scores(predictions, activation, reduced)
                # Already-normalized outputs, softmax or sigmoid alike, are used as they
                # are. We do not hold logits for them: inverting the activation would
                # invent a scale the model never had.
                logits = predictions if activation == OUTPUT_ACTIVATION_LOGITS else None

                self._prediction_cache[model_name] = {
                    CACHE_KEY_PREDICTIONS: np.array(probabilities),
                    CACHE_KEY_LOGITS: np.array(logits) if logits is not None else None,
                    CACHE_KEY_X_DATA: x_data,
                    CACHE_KEY_Y_DATA: y_data,
                    CACHE_KEY_MULTI_INPUT: model_name in self._multi_input_models,
                    CACHE_KEY_STATUS: STATUS_SUCCESS
                }
            except Exception as e:
                logger.error(f"Failed to cache predictions for {model_name}: {e}", exc_info=True)
                self._prediction_cache[model_name] = {
                    CACHE_KEY_PREDICTIONS: None,
                    CACHE_KEY_LOGITS: None,
                    CACHE_KEY_X_DATA: x_data,
                    CACHE_KEY_Y_DATA: y_data,
                    CACHE_KEY_ERROR: f"{type(e).__name__}: {e}",
                    CACHE_KEY_STATUS: STATUS_ERROR
                }

        self._evaluate_models(x_data, y_data)

    @staticmethod
    def outputs_per_pixel(model: keras.Model, sample: Optional[Any] = None) -> bool:
        """Whether a model's output holds one class vector per pixel.

        Args:
            model: The model to inspect.
            sample: Optional input (one image or a few), an array or a dict of arrays. Read
                only when the model has no static ``output_shape`` (a subclassed model
                that was never given an input signature raises on it): the model is then
                called once on the sample and the rank of what it returns decides. A model
                that has a static shape never sees the sample.

        Returns:
            ``True`` for a single-output model whose output has ``PER_PIXEL_MIN_RANK`` axes
            or more. ``False`` for everything else: a multi-output model (its
            ``output_shape`` is a collection of shapes), a rank-2 model, and a model whose
            shape is unknown and either got no sample or fails on it; those keep the
            original path.
        """
        try:
            shape = model.output_shape
        except (AttributeError, ValueError, RuntimeError):
            return ModelAnalyzer._sample_output_is_per_pixel(model, sample)
        return (
            isinstance(shape, (tuple, list))
            and len(shape) >= PER_PIXEL_MIN_RANK
            and all(dim is None or isinstance(dim, int) for dim in shape)
        )

    @staticmethod
    def _sample_output_is_per_pixel(model: keras.Model, sample: Optional[Any]) -> bool:
        """``outputs_per_pixel`` for a model with no static output shape: ask it.

        Args:
            model: The model.
            sample: The input to call the model on, or ``None``.

        Returns:
            ``True`` when one call in inference mode returns a single array of rank
            ``PER_PIXEL_MIN_RANK`` or more; ``False`` for no sample, a call that raises, or
            any other output (several outputs, a lower rank).
        """
        if sample is None:
            return False
        try:
            output = model(sample, training=False)
            return len(keras.ops.shape(output)) >= PER_PIXEL_MIN_RANK
        except Exception as e:  # noqa: BLE001 - the original path then reports the real failure
            logger.debug(f"Could not probe '{model.name}' for a per-pixel output: {e}")
            return False

    def _cache_pixel_predictions(
            self,
            model_name: str,
            model: keras.Model,
            x_data: Union[np.ndarray, Dict[str, np.ndarray]],
            y_data: np.ndarray,
    ) -> Dict[str, Any]:
        """Build the cache entry of a per-pixel model: ``(P, C)`` scores, ``(P,)`` labels.

        The model predicts ``PER_PIXEL_BATCH_SIZE`` images at a time. Pixels whose label
        equals ``config.ignore_label`` are dropped and ``config.max_pixels`` of the rest are
        kept by an exactly uniform draw without replacement: every pixel gets a random key and
        the smallest keys survive across batches, so memory stays at ``O(max_pixels * C)``
        however many images there are. The draw is seeded by ``config.random_state``; the kept
        pixels are returned in image order.

        What the model emits (logits, softmax, sigmoid) is decided ONCE, from every pixel of
        every batch (``OutputStatistics``), the way a rank-2 model is decided from all of its
        rows, and then applied to the kept pixels. Deciding from the first batch let a logits
        model whose first 16 images scored inside ``[0, 1]`` skip its softmax (Brier 13.2).
        A 16-bit output (mixed precision) is read in ``float32``. A single-channel output
        ``(N, ..., 1)`` is a binary mask: it becomes two classes ``[1 - p, p]`` (``p`` is the
        sigmoid of a logit, or the output itself when it is a probability).

        Args:
            model_name: Name of the model, used for the log lines.
            model: A model whose output is ``(N, ..., C)`` with rank 4 or more.
            x_data: The sampled inputs, an array or a dict of arrays.
            y_data: Class-index labels of shape ``predictions.shape[:-1]``, or the same
                with a trailing axis of 1.

        Returns:
            A cache entry as `_cache_predictions` builds, with ``predictions`` of shape
            ``(P, C)`` (``(P, 2)`` for a single channel), ``y_data`` of shape ``(P,)``, no
            logits, and a ``pixel_counts`` dict holding ``pixels_total``, ``pixels_void`` and
            ``pixels_used``.

        Raises:
            ValueError: If a label array does not have the shape of the prediction minus
                its class axis (the shapes of the whole arrays are named), if
                ``max_pixels`` is below 1, or if no pixel is left once void is dropped. The
                caller records the model as failed.
        """
        max_pixels = int(self.config.max_pixels)
        if max_pixels < 1:
            raise ValueError(f"AnalysisConfig.max_pixels must be at least 1, got {max_pixels}")
        ignore = self.config.ignore_label
        rng = make_rng(self.config.random_state)
        labels = np.asarray(y_data)
        n_images = (len(next(iter(x_data.values()))) if isinstance(x_data, dict)
                    else len(x_data))

        statistics = OutputStatistics()
        kept_scores = kept_labels = kept_keys = kept_index = None
        total = void = offset = 0
        for start in range(0, n_images, PER_PIXEL_BATCH_SIZE):
            stop = start + PER_PIXEL_BATCH_SIZE
            batch_x = ({k: v[start:stop] for k, v in x_data.items()}
                       if isinstance(x_data, dict) else x_data[start:stop])
            raw = np.asarray(model.predict(batch_x, verbose=0))

            batch_y = labels[start:stop]
            if batch_y.ndim == raw.ndim and batch_y.shape[-1] == 1:
                batch_y = batch_y[..., 0]
            if batch_y.shape != raw.shape[:-1]:
                expected = (n_images, *raw.shape[1:-1])
                raise ValueError(
                    f"per-pixel labels of shape {tuple(labels.shape)} do not match the "
                    f"predictions of shape {(n_images, *raw.shape[1:])}: expected labels of "
                    f"shape {expected} (a trailing axis of 1 is squeezed)")

            statistics.update(raw)
            scores = to_full_precision(raw)
            flat_scores = scores.reshape(-1, scores.shape[-1])
            flat_labels = batch_y.reshape(-1)
            flat_index = np.arange(offset, offset + flat_labels.size)
            offset += flat_labels.size
            total += flat_labels.size
            if ignore is not None:
                labelled = flat_labels != ignore
                void += int(flat_labels.size - labelled.sum())
                flat_scores, flat_labels, flat_index = (
                    flat_scores[labelled], flat_labels[labelled], flat_index[labelled])

            keys = rng.random(flat_labels.size)
            if kept_labels is not None:
                flat_scores = np.concatenate([kept_scores, flat_scores])
                flat_labels = np.concatenate([kept_labels, flat_labels])
                flat_index = np.concatenate([kept_index, flat_index])
                keys = np.concatenate([kept_keys, keys])
            if flat_labels.size > max_pixels:
                smallest = np.argpartition(keys, max_pixels - 1)[:max_pixels]
                flat_scores, flat_labels, flat_index, keys = (
                    flat_scores[smallest], flat_labels[smallest],
                    flat_index[smallest], keys[smallest])
            kept_scores, kept_labels, kept_index, kept_keys = (
                flat_scores, flat_labels, flat_index, keys)

        if kept_labels is None or kept_labels.size == 0:
            raise ValueError(
                f"no labelled pixel is left for '{model_name}': {total} pixels, {void} equal "
                f"ignore_label={ignore}")
        activation = self._activation_from_statistics(model_name, statistics)
        if activation == OUTPUT_ACTIVATION_SIGMOID and kept_scores.shape[-1] > 1:
            # Independent per-class probabilities with class-index masks: the calibration
            # analyzer would answer "a multi-label head needs an indicator matrix", which
            # reads as a fault of the labels. Say what was seen instead.
            raise ValueError(
                f"'{model_name}' emits independent per-class probabilities per pixel (values in "
                f"[0, 1] whose rows do not sum to 1, {kept_scores.shape[-1]} classes) but the "
                f"labels are class indices: per-pixel calibration needs a softmax or logits head. "
                f"Set AnalysisConfig.output_activation to 'logits' if these scores are logits "
                f"that happen to lie in [0, 1].")
        order = np.argsort(kept_index)
        kept_scores = kept_scores[order]
        if kept_scores.shape[-1] == 1:
            # One channel is a binary mask: the score is P(class 1), whatever form it takes.
            positive = (np.array(keras.ops.sigmoid(kept_scores))
                        if activation == OUTPUT_ACTIVATION_LOGITS else kept_scores)
            probabilities = np.concatenate([1.0 - positive, positive], axis=-1)
        else:
            probabilities = self._probabilities_from_scores(
                kept_scores, activation, statistics.reduced_precision)
        counts = {
            'pixels_total': int(total),
            'pixels_void': int(void),
            'pixels_used': int(kept_labels.size),
        }
        logger.info(
            f"{model_name}: per-pixel calibration on {counts['pixels_used']} of "
            f"{counts['pixels_total']} pixels ({counts['pixels_void']} void, "
            f"max_pixels={max_pixels})")
        return {
            CACHE_KEY_PREDICTIONS: probabilities,
            CACHE_KEY_LOGITS: None,
            CACHE_KEY_X_DATA: x_data,
            CACHE_KEY_Y_DATA: kept_labels[order],
            CACHE_KEY_MULTI_INPUT: model_name in self._multi_input_models,
            CACHE_KEY_STATUS: STATUS_SUCCESS,
            CACHE_KEY_PIXEL_COUNTS: counts,
        }

    def _record_pixel_counts(self) -> None:
        """Copy each per-pixel model's pixel counts into its ``calibration_metrics``.

        A model with no calibration entry (the analysis failed) gets none; a rank-2 model's
        entry is never touched.
        """
        for model_name, entry in self._prediction_cache.items():
            counts = entry.get(CACHE_KEY_PIXEL_COUNTS)
            if counts and model_name in self.results.calibration_metrics:
                self.results.calibration_metrics[model_name].update(counts)

    def _evaluate_models(self, x_data: Union[np.ndarray, Dict[str, np.ndarray]], y_data: np.ndarray) -> None:
        """Evaluate models and store performance metrics.

        Args:
            x_data: Input data for evaluation (can be dict or array).
            y_data: Target data for evaluation.
        """
        for model_name, model in self.models.items():
            # DECISION plan-2026-09-02T062406-e2aa52ef/D-005
            # ONLY the foreign call is wrapped. The post-processing below used to
            # sit inside this same `try`, so an analyzer-side
            # `KeyError`/`AttributeError` in `_flat_metric_results` or
            # `_resolve_accuracy` was downgraded to one log line and a
            # `status: 'error'` record that looks exactly like a bad model — the
            # failure `information_flow_analyzer.py:232-241` re-raises to prevent.
            # Do NOT re-widen this `try` to cover the post-processing, and do NOT
            # narrow the inner `(ValueError, TypeError, RuntimeError)` tuple:
            # those are legitimate per-model conditions (uncompiled model, bad
            # metric signature, string labels) that must stay isolated so one
            # model cannot abort `analyze()`. See decisions.md D-005.
            try:
                metrics = model.evaluate(x_data, y_data, verbose=0)
            except (ValueError, TypeError, RuntimeError) as eval_error:
                # `exc_info=True`: the traceback is the ONLY thing that names the
                # loss or metric that raised. Without it a
                # `dtype='string' is not a valid dtype for Keras type promotion`
                # is unattributable.
                logger.warning(
                    f"Model evaluation failed for {model_name}: {eval_error}",
                    exc_info=True)
                self.results.model_metrics[model_name] = {
                    # DECISION plan-2026-09-01T225724-e79ad4bd/D-036 and
                    # plan-2026-09-02T062406-e2aa52ef/D-003
                    # None, not 0.0 — a failed evaluation must not be
                    # readable as "this model scored zero", nor as a
                    # flawless loss. See D-036 and D-003.
                    'loss': LOSS_UNAVAILABLE,
                    'accuracy': ACCURACY_UNAVAILABLE,
                    CACHE_KEY_STATUS: STATUS_EVALUATION_FAILED,
                    CACHE_KEY_ERROR: str(eval_error)
                }
                continue
            except Exception as e:
                # MEASURED: a multi-output model given a single `y` raises
                # `KeyError` from Keras `compile_utils.py:553` — inside
                # `evaluate`, so it is a per-model condition, not an analyzer bug.
                logger.warning(
                    f"Could not evaluate model {model_name}: {e}", exc_info=True)
                self.results.model_metrics[model_name] = {
                    # DECISION plan-2026-09-01T225724-e79ad4bd/D-036 and
                    # plan-2026-09-02T062406-e2aa52ef/D-003 — None, not 0.0.
                    'loss': LOSS_UNAVAILABLE, 'accuracy': ACCURACY_UNAVAILABLE,
                    CACHE_KEY_STATUS: STATUS_ERROR, CACHE_KEY_ERROR: str(e)
                }
                continue

            metric_names = getattr(model, 'metrics_names', ['loss'])
            metric_dict = {CACHE_KEY_STATUS: STATUS_SUCCESS}

            if isinstance(metrics, (list, tuple)):
                for i, name in enumerate(metric_names):
                    if i < len(metrics):
                        metric_dict[name] = float(metrics[i])
            else:
                metric_dict[metric_names[0] if metric_names else 'loss'] = float(metrics)

            # DECISION plan-2026-09-01T225724-e79ad4bd/D-036
            # `model.metrics_names` in Keras 3 is `['loss', 'compile_metrics']`
            # — the compiled metrics are AGGREGATED under one opaque name, so
            # the per-metric names the caller compiled with are simply absent
            # from it. `get_metrics_result()` is where those names survive
            # (measured: `{'accuracy': 0.0625, 'loss': 2.4128}` for a model
            # compiled with `metrics=["accuracy"]`). Merge it in rather than
            # replacing `metric_dict`: `compile_metrics` is a published key
            # that `summary_visualizer.py` reads. See decisions.md D-036.
            metric_dict.update(_flat_metric_results(model))
            metric_dict['accuracy'] = _resolve_accuracy(model, metric_dict)

            self.results.model_metrics[model_name] = metric_dict

    def _create_visualizations(self, analysis_types: Set[str]) -> None:
        """
        Create visualizations for completed analyses.

        Instantiates and runs appropriate visualizers for each analysis type
        that was executed. Each visualizer is responsible for creating
        its specific set of plots and charts.

        Args:
            analysis_types: Set of analysis types that were completed and need visualization.
        """
        # Mapping of analysis types to their corresponding visualizer classes
        visualizers = {
            ANALYSIS_TYPE_WEIGHTS: WeightVisualizer,
            ANALYSIS_TYPE_CALIBRATION: CalibrationVisualizer,
            ANALYSIS_TYPE_INFORMATION_FLOW: InformationFlowVisualizer,
            ANALYSIS_TYPE_TRAINING_DYNAMICS: TrainingDynamicsVisualizer,
            ANALYSIS_TYPE_SPECTRAL: SpectralVisualizer,
            ANALYSIS_TYPE_FISHER: FisherVisualizer,
        }

        # Create visualizations for each completed analysis. A figure that raises is
        # recorded and the other figures still draw: the numbers are already on disk.
        for analysis_type in analysis_types:
            if analysis_type in visualizers:
                visualizer_class = visualizers[analysis_type]
                try:
                    visualizer = visualizer_class(
                        self.results, self.config, self.output_dir, self.model_colors
                    )
                    visualizer.create_visualizations()
                except Exception as e:
                    logger.error(f"The {analysis_type} figures raised: {type(e).__name__}: {e}",
                                 exc_info=True)
                    self._record_exception(VISUALIZER_FAILURE_PREFIX + analysis_type, e)

    def _create_summary_dashboard_isolated(self) -> None:
        """``create_summary_dashboard``, with a failure recorded instead of lost."""
        try:
            self.create_summary_dashboard()
        except Exception as e:
            logger.error(f"The summary dashboard raised: {type(e).__name__}: {e}", exc_info=True)
            self._record_exception(VISUALIZER_FAILURE_PREFIX + 'summary', e)

    def create_summary_dashboard(self) -> None:
        """
        Create summary dashboard visualization.

        Generates a comprehensive overview dashboard that combines key insights
        from all completed analyses into a single, easy-to-interpret visualization.
        """
        visualizer = SummaryVisualizer(
            self.results, self.config, self.output_dir, self.model_colors
        )
        visualizer.create_visualizations()

    def save_results(self, filename: str = DEFAULT_RESULTS_FILENAME) -> None:
        """
        Save analysis results to JSON file.

        Serializes all analysis results into a JSON format for later review
        or programmatic access. Handles numpy arrays and pandas DataFrames
        appropriately for JSON serialization.

        Args:
            filename: Name of the output JSON file. Defaults to "analysis_results.json".
        """
        # DECISION plan-2026-09-01T225724-e79ad4bd/D-029
        # Serialize the DECLARED public fields, by iterating `dataclasses.fields`.
        # Do NOT go back to `self.config.__dict__` minus a literal
        # `'_original_rcParams'`: that filter is name-specific, so every other private
        # attribute (and every attribute a caller happens to set) leaked into the
        # artifact. MEASURED: a `config._probe_private_state` assignment reached the
        # published `config` block. See decisions.md D-029.
        serializable_config = {
            f.name: getattr(self.config, f.name)
            for f in dataclasses.fields(self.config)
            if not f.name.startswith('_')
            # plan-2026-10-31T180033-2faf890a/D-020: the per-pixel fields appear only when
            # the per-pixel path ran, so a rank-2 artifact is unchanged.
            and (f.name not in PER_PIXEL_CONFIG_FIELDS or self._per_pixel_models)
            and (f.name not in SET_ONLY_CONFIG_FIELDS or getattr(self.config, f.name) is not None)
        }

        # Compile all results into a single dictionary structure
        results_dict = {
            'schema_version': RESULTS_SCHEMA_VERSION,
            'analyzer_version': _analyzer_version(),
            'timestamp': self.results.analysis_timestamp,
            'config': serializable_config,
            'model_metrics': self.results.model_metrics,
            'weight_stats': self.results.weight_stats,
            'weight_pca': self.results.weight_pca,
            'calibration_metrics': self.results.calibration_metrics,
            'confidence_metrics': self.results.confidence_metrics,
            'information_flow': self.results.information_flow,
            # DECISION plan-2026-09-01T225724-e79ad4bd/D-037
            # Every `effective_rank` in `information_flow` is bounded above by
            # this batch, so an artifact that omits it cannot be compared with
            # another run. See decisions.md D-037.
            'information_flow_batch_size': self.results.information_flow_batch_size,
            'activation_stats': self.results.activation_stats,
            'training_metrics': (self._serialize_training_metrics()
                               if self.results.training_metrics else None),
            'spectral_summary': self.results.spectral_summary,
            'spectral_summary_per_model': self.results.spectral_summary_per_model,
            'spectral_recommendations': self.results.spectral_recommendations,
            'multi_input_models': list(self._multi_input_models),
        }
        if self.results.analysis_failures:
            # Present only when something failed, so the file of a clean run is unchanged.
            results_dict['analysis_failures'] = self.results.analysis_failures

        # DECISION plan-2026-09-01T225724-e79ad4bd/D-028
        # `json_include_raw_esds` was serialized into the artifact's `config` block
        # while NOTHING read it, so the output advertised a knob that did nothing and
        # `README.md` documented behaviour the code never had. Do NOT emit these
        # unconditionally: one entry per analyzed layer, each a full eigenvalue
        # spectrum. See decisions.md D-028.
        if self.config.json_include_raw_esds:
            if self.results.spectral_esds:
                results_dict['spectral_esds'] = self.results.spectral_esds
            if self.results.spectral_rand_esds:
                results_dict['spectral_rand_esds'] = self.results.spectral_rand_esds

        # DECISION plan-2026-10-05-analyzer-audit/F-040
        # Everything below operates on a DEEP-ish COPY of the containers it prunes.
        # `results_dict['activation_stats']` used to BE `self.results.activation_stats`
        # and `results_dict['confidence_metrics']` the same object, so `del
        # stats['sample_activations']` below permanently destroyed the live
        # `AnalysisResults`: a second `save_results()` found the data gone, and
        # re-saving with `json_include_per_sample_data=True` could never recover it.
        # Serialization is a READ of the results and must not be a write to them.
        if not self.config.json_include_per_sample_data:
            pruned_confidence = {}
            for model_name, metrics in results_dict.get('confidence_metrics', {}).items():
                pruned_metrics = {}
                for key, value in metrics.items():
                    if isinstance(value, np.ndarray) and value.ndim == 1:
                        # Replace array with summary statistics
                        pruned_metrics[key] = {
                            'mean': float(np.mean(value)),
                            'std': float(np.std(value)),
                            'median': float(np.median(value)),
                            'min': float(np.min(value)),
                            'max': float(np.max(value))
                        }
                    else:
                        pruned_metrics[key] = value  # Keep non-array values
                pruned_confidence[model_name] = pruned_metrics
            results_dict['confidence_metrics'] = pruned_confidence

            # Prune sample_activations from a COPY of activation_stats.
            for layers in results_dict.get('activation_stats', {}).values():
                for stats in layers.values():
                    if isinstance(stats, dict):
                        stats.pop('sample_activations', None)

        # Fisher analysis. Everything here is built into NEW containers, so serializing
        # is a read of `self.results` (F-040). The per-parameter table and the
        # parameter-sized token arrays are one entry per parameter and are emitted only
        # when `json_include_fisher_raw` asks for them.
        if self.results.fisher_summary_per_model:
            results_dict['fisher_summary'] = self.results.fisher_summary
            results_dict['fisher_summary_per_model'] = self.results.fisher_summary_per_model
            results_dict['fisher_gradient_recall'] = self.results.fisher_gradient_recall
            raw = self.config.json_include_fisher_raw
            results_dict['fisher_token_level'] = {
                model: {k: v for k, v in token.items()
                        if raw or not (isinstance(v, np.ndarray) and v.ndim == 1)}
                for model, token in self.results.fisher_token_level.items()}
            if self.results.fisher_persistence is not None:
                results_dict['fisher_persistence'] = self.results.fisher_persistence.to_dict(
                    orient='records')
            if raw and self.results.fisher_analysis is not None:
                table = self.results.fisher_analysis.copy()
                table['variable_path'] = table['variable_path'].astype(str)
                results_dict['fisher_analysis'] = table.to_dict(orient='records')

        # Add spectral analysis DataFrame if it exists
        if self.results.spectral_analysis is not None:
            results_dict['spectral_analysis'] = self.results.spectral_analysis.to_dict(orient='records')

        def convert_numpy(obj: Any) -> Any:
            """
            Recursively convert numpy types and pandas DataFrames to JSON-serializable formats.

            DECISION plan-2026-10-05-analyzer-audit/F-072: there is no per-key skip set
            here. `AnalysisResults._non_serializable_fields` is gone (F-071): it contained
            exactly one member — its own name — so the filter could only ever remove the
            field it was defined on, and nothing in the package ever called
            `add_non_serializable_field`. `save_results` builds its payload from DECLARED
            fields and prunes only what its own config flags name, so a stray private key
            cannot leak. Do NOT reintroduce a skip set without a caller.

            Args:
                obj: Object to convert, may contain nested numpy arrays or pandas DataFrames.

            Returns:
                JSON-serializable version of the object.
            """
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.bool_):
                # `np.bool_` is neither `np.integer` nor `np.floating`, so it fell through
                # every branch here to `return obj`, and `json.dump` then raised
                # "Object of type bool is not JSON serializable" MID-WRITE — leaving a
                # TRUNCATED, unparseable artifact that looks like a real file. It reaches
                # this function from any numpy bool a metric dict happens to hold, and from
                # a pandas column that pandas has typed `bool` rather than `object`.
                return bool(obj)
            elif isinstance(obj, (np.floating, float)):
                # Strict JSON has no NaN/Infinity literals. A failed spectral fit
                # leaves NaN in the erg columns, so a bare `NaN` token used to be
                # written and the artifact could not be read by any strict parser.
                # `None` is the analyzer's "not computed" value in JSON.
                value = float(obj)
                return None if not np.isfinite(value) else value
            elif isinstance(obj, np.ndarray):
                # Recurse into the list rather than returning it: `tolist()` keeps
                # NaN/inf as Python floats, which `allow_nan=False` rejects
                # MID-WRITE. That left a TRUNCATED, unparseable artifact on disk
                # (measured 17544 bytes, `Expecting value: line 647 column 27`) —
                # strictly worse than no file at all, because it looks like one.
                return convert_numpy(obj.tolist())
            elif isinstance(obj, pd.DataFrame):
                return obj.to_dict()
            elif isinstance(obj, dict):
                # F-072: no per-key skip set; see the anchor above.
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj

        # Convert all numpy types and complex objects to JSON-serializable format
        results_dict = convert_numpy(results_dict)

        # Write results to file with error handling
        try:
            filepath = self.output_dir / filename
            with open(filepath, 'w') as f:
                # allow_nan=False makes any non-finite value that escaped
                # convert_numpy fail loudly instead of writing an unparseable file.
                json.dump(results_dict, f, indent=JSON_INDENT, allow_nan=False)
            logger.info(f"Saved results to: {filepath}")
        except Exception as e:
            logger.error(f"Could not save results: {e}")

    def _serialize_training_metrics(self) -> Dict[str, Any]:
        """
        Serialize training metrics for JSON storage.

        Extracts and formats training metrics data structure for JSON serialization,
        ensuring all nested objects are properly handled.

        Returns:
            Dictionary containing serializable training metrics data.
        """
        metrics = self.results.training_metrics
        # DECISION plan-2026-10-05-analyzer-audit/F-041
        # Emit ALL EIGHT declared `TrainingMetrics` fields. `stability_cv` and
        # `relative_overfitting_index` were dropped here, which defeated the whole point
        # of D-030: those two exist specifically because the raw keys are in LOSS UNITS
        # and therefore not comparable across models with different loss functions — the
        # multi-architecture case this package advertises. An artifact that omits them
        # cannot be compared across architectures at all, which is the one thing a
        # reader opens it to do. `smoothed_curves` is included too, so the plotted curves
        # are reproducible from the artifact.
        # Do NOT prune this dict back to five keys: `dataclasses.fields` is the honest
        # source and this hand-written list is what drifted.
        return {
            'epochs_to_convergence': dict(metrics.epochs_to_convergence),
            'training_stability_score': dict(metrics.training_stability_score),
            'stability_cv': dict(metrics.stability_cv),
            'overfitting_index': dict(metrics.overfitting_index),
            'relative_overfitting_index': dict(metrics.relative_overfitting_index),
            'peak_performance': metrics.peak_performance,
            'final_gap': dict(metrics.final_gap),
            'smoothed_curves': {
                model: {name: np.asarray(values)
                        for name, values in curves.items()}
                for model, curves in metrics.smoothed_curves.items()
            },
        }

    def get_summary_statistics(self) -> Dict[str, Any]:
        """
        Get summary statistics of the analysis.

        Compiles key metrics and statistics from all completed analyses into
        a structured summary format for easy programmatic access and reporting.

        Returns:
            Dictionary keyed by analysis CATEGORY, never by model name. The keys are
            ``n_models``, ``n_multi_input_models``, ``multi_input_models``,
            ``analyses_performed``, ``model_performance``, ``calibration_summary``,
            ``confidence_summary``, ``weight_summary``, ``training_summary``,
            ``spectral_summary`` (the cross-model aggregate) and
            ``spectral_summary_per_model``. Per-model numbers live one level down, so
            the address of a model's ECE is
            ``summary['calibration_summary'][model_name]['ece']`` and
            ``summary[model_name]`` does not exist.
        """
        summary = {
            'n_models': len(self.models),
            'n_multi_input_models': len(self._multi_input_models),
            'multi_input_models': list(self._multi_input_models),
            'analyses_performed': [],
            'model_performance': {},
            'calibration_summary': {},
            'confidence_summary': {},  # Separate confidence summary for clarity
            'weight_summary': {},
            'training_summary': {},
            # Cross-model aggregate, kept for backwards compatibility.
            'spectral_summary': self.results.spectral_summary,
            # Per-model spectral summaries, keyed by model name.
            'spectral_summary_per_model': self.results.spectral_summary_per_model
        }

        # Determine which analyses were actually performed based on results
        if any(self.results.weight_stats.values()):
            summary['analyses_performed'].append('weight_analysis')
        if self.results.calibration_metrics:
            summary['analyses_performed'].append('calibration_analysis')
        if self.results.confidence_metrics:
            summary['analyses_performed'].append('confidence_analysis')
        if self.results.information_flow:
            summary['analyses_performed'].append('information_flow_analysis')
        if self.results.training_metrics:
            summary['analyses_performed'].append('training_dynamics_analysis')
        if self.results.spectral_analysis is not None:
            summary['analyses_performed'].append('spectral_analysis')
        if self.results.fisher_outputs:
            summary['analyses_performed'].append('fisher_analysis')


        # Compile model performance summaries
        for model_name, metrics in self.results.model_metrics.items():
            summary['model_performance'][model_name] = {
                # DECISION plan-2026-09-01T225724-e79ad4bd/D-036
                # Default None, not DEFAULT_METRIC_VALUE. Before this fix every
                # normally-compiled Keras 3 model reported accuracy 0.0 here at
                # status='success' (measured: 0.0 against a real 0.2750000).
                # See decisions.md D-036.
                'accuracy': metrics.get('accuracy', ACCURACY_UNAVAILABLE),
                # DECISION plan-2026-09-02T062406-e2aa52ef/D-003 — None, not 0.0.
                'loss': metrics.get('loss', LOSS_UNAVAILABLE),
                CACHE_KEY_STATUS: metrics.get(CACHE_KEY_STATUS, STATUS_UNKNOWN)
            }

        # Compile calibration summaries
        for model_name, metrics in self.results.calibration_metrics.items():
            summary['calibration_summary'][model_name] = {
                'ece': metrics.get('ece', DEFAULT_METRIC_VALUE),
                'brier_score': metrics.get('brier_score', DEFAULT_METRIC_VALUE),
            }

        # Compile confidence summaries
        for model_name, metrics in self.results.confidence_metrics.items():
            max_prob_values = metrics.get('max_probability', [DEFAULT_METRIC_VALUE])
            summary['confidence_summary'][model_name] = {
                'mean_entropy': metrics.get('mean_entropy', DEFAULT_METRIC_VALUE),
                'mean_confidence': float(np.mean(max_prob_values)),
                # The producer is compute_prediction_entropy_stats, which writes
                # 'std_entropy'; the reported key stays 'entropy_std' for callers.
                'entropy_std': metrics.get('std_entropy', DEFAULT_METRIC_VALUE)
            }

        # Compile weight summaries
        for model_name, weight_stats in self.results.weight_stats.items():
            # Calculate total parameters from weight tensor shapes
            n_params = sum(np.prod(s['shape']) for s in weight_stats.values())
            summary['weight_summary'][model_name] = {
                'total_parameters': n_params,
                'n_weight_tensors': len(weight_stats)
            }

        # Compile training summaries if available
        if self.results.training_metrics:
            for model_name in self.models:
                peak_performance = self.results.training_metrics.peak_performance.get(model_name, {})
                summary['training_summary'][model_name] = {
                    'epochs_to_convergence': self.results.training_metrics.epochs_to_convergence.get(
                        model_name, DEFAULT_METRIC_VALUE),
                    'overfitting_index': self.results.training_metrics.overfitting_index.get(
                        model_name, DEFAULT_METRIC_VALUE),
                    'peak_accuracy': peak_performance.get('val_accuracy', DEFAULT_METRIC_VALUE)
                }

        return summary

    def create_pareto_analysis(self, save_plot: bool = True) -> Optional[plt.Figure]:
        """
        Create Pareto front analysis for hyperparameter sweep scenarios.

        Generates a Pareto front analysis that helps identify optimal models
        based on multiple competing objectives (accuracy, overfitting, convergence speed).
        Useful for hyperparameter sweeps or model comparison scenarios.

        Args:
            save_plot: Whether to automatically save the generated plot to the output directory.

        Returns:
            matplotlib Figure object containing the Pareto analysis plots, or None
            if insufficient data is available for the analysis.

        Note:
            Requires training metrics to be available. Analysis needs at least
            the number of models specified in config.pareto_analysis_threshold.
        """
        # Verify training metrics are available
        if not self.results.training_metrics or not self.results.training_metrics.peak_performance:
            logger.warning("No training metrics available for Pareto analysis")
            return None

        # Collect data for Pareto analysis
        models = []
        peak_accuracies = []
        overfitting_indices = []
        convergence_speeds = []

        # Extract metrics for all models with training data
        for model_name in sorted(self.models.keys()):
            if model_name in self.results.training_metrics.peak_performance:
                models.append(model_name)
                peak_accuracies.append(
                    self.results.training_metrics.peak_performance[model_name].get(
                        'val_accuracy', DEFAULT_METRIC_VALUE)
                )
                overfitting_indices.append(
                    self.results.training_metrics.overfitting_index.get(
                        model_name, DEFAULT_METRIC_VALUE)
                )
                convergence_speeds.append(
                    self.results.training_metrics.epochs_to_convergence.get(
                        model_name, DEFAULT_METRIC_VALUE)
                )

        # Check if we have enough models for meaningful Pareto analysis
        if len(models) < self.config.pareto_analysis_threshold:
            logger.warning(f"Need at least {self.config.pareto_analysis_threshold} models for Pareto analysis")
            return None

        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Plot 1: Peak Accuracy vs Overfitting Index with convergence speed as color
        scatter = ax1.scatter(
            overfitting_indices, peak_accuracies,
            c=convergence_speeds, s=PARETO_SCATTER_SIZE, alpha=PARETO_ALPHA,
            cmap='viridis', edgecolors='black', linewidth=1
        )

        # Find and plot Pareto front
        # Note: We negate overfitting index because we want to minimize it (maximize -overfitting)
        pareto_indices = find_pareto_front(
            np.array(overfitting_indices) * -1,  # Minimize overfitting (negate for maximization)
            np.array(peak_accuracies)  # Maximize accuracy
        )

        # Highlight Pareto optimal models
        pareto_x = [overfitting_indices[i] for i in pareto_indices]
        pareto_y = [peak_accuracies[i] for i in pareto_indices]
        ax1.plot(pareto_x, pareto_y, 'r--', alpha=PARETO_STAR_ALPHA, linewidth=PARETO_LINE_WIDTH)
        ax1.scatter(pareto_x, pareto_y, color='red', s=PARETO_STAR_SIZE, marker='*',
                   edgecolors='black', linewidth=PARETO_LINE_WIDTH, zorder=5, label='Pareto Optimal')

        # Add labels for Pareto optimal models
        for idx in pareto_indices:
            ax1.annotate(models[idx], (overfitting_indices[idx], peak_accuracies[idx]),
                        xytext=(5, 5), textcoords='offset points', fontsize=8,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=PARETO_ALPHA))

        # The axis is RAW loss units. The RANKING is safe - `find_pareto_front` and
        # `normalize_metric` are monotone / min-max - but the POSITIONS are only
        # comparable within a sweep sharing one loss function. See D-030; the
        # scale-free `relative_overfitting_index` is on `TrainingMetrics`.
        ax1.set_xlabel(
            'Overfitting Index (raw loss units; lower is better)\n'
            'comparable only across models sharing a loss function')
        ax1.set_ylabel('Peak Validation Accuracy')
        ax1.set_title('Pareto Front: Accuracy vs Overfitting')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # Add colorbar for convergence speed
        cbar1 = plt.colorbar(scatter, ax=ax1)
        cbar1.set_label('Convergence Speed (epochs)', rotation=270, labelpad=20)

        # Plot 2: Model ranking heatmap
        # Create normalized metrics matrix for comparison
        metrics_matrix = np.array([
            normalize_metric(peak_accuracies, higher_better=True),
            normalize_metric(overfitting_indices, higher_better=False),
            normalize_metric(convergence_speeds, higher_better=False)
        ])

        # Create heatmap
        im = ax2.imshow(metrics_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

        # Configure heatmap axes
        ax2.set_xticks(range(len(models)))
        ax2.set_xticklabels(models, rotation=45, ha='right')
        ax2.set_yticks(range(3))
        ax2.set_yticklabels(['Peak Accuracy', 'Low Overfitting', 'Fast Convergence'])
        ax2.set_title('Normalized Performance Metrics')

        # Add text annotations to heatmap cells
        for i in range(3):
            for j in range(len(models)):
                ax2.text(j, i, f'{metrics_matrix[i, j]:.2f}',
                         ha='center', va='center', color='black', fontsize=8)

        # Add colorbar for normalized scores
        cbar2 = plt.colorbar(im, ax=ax2)
        cbar2.set_label('Normalized Score', rotation=270, labelpad=20)

        # Finalize plot
        plt.suptitle('Pareto Analysis for Model Selection', fontsize=16, fontweight='bold')
        plt.tight_layout()

        # Save plot if requested and configuration allows
        if save_plot and self.config.save_plots:
            summary_visualizer = SummaryVisualizer(
                self.results, self.config, self.output_dir, self.model_colors
            )
            summary_visualizer._save_figure(fig, 'pareto_analysis')

        return fig

    def create_smoothed_model(
        self,
        model_name: str,
        method: str = 'detX',
        percent: float = 0.8,
        save_path: Optional[str] = None
    ) -> keras.Model:
        """
        Create a smoothed version of a model using SVD truncation.

        Requires spectral analysis to have been run first.

        Args:
            model_name: Name of the model to smooth (must be in self.models).
            method: Smoothing method ('svd', 'detX', or 'lambda_min').
            percent: Percentage of singular values to keep for 'svd' method.
            save_path: Optional path to save the smoothed model.

        Returns:
            A new Keras model with smoothed weights.
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found in analyzer.")
        if (self.results.spectral_analysis is None or
            model_name not in self.results.spectral_esds):
            raise RuntimeError("Run spectral analysis first via analyzer.analyze() with analyze_spectral=True.")

        original_model = self.models[model_name]
        model_details = self.results.spectral_analysis[
            self.results.spectral_analysis['model_name'] == model_name
        ]
        model_esds = self.results.spectral_esds[model_name]

        smoothed_model = keras.models.clone_model(original_model)
        smoothed_model.set_weights(original_model.get_weights())

        # Use recursive flat list for correct layer indexing (matches spectral analyzer)
        all_layers = recursively_get_layers(smoothed_model)

        for _, row in model_details.iterrows():
            layer_id = int(row['layer_id'])
            if layer_id >= len(all_layers):
                logger.warning(f"Layer index {layer_id} out of range for smoothed model, skipping")
                continue
            layer = all_layers[layer_id]
            layer_type = spectral_utils.infer_layer_type(layer)

            # The bias slots are deliberately discarded: the write-back below goes
            # through the layer's own weight list, so no (kernel, bias) rebuild happens.
            has_weights, old_weights, _, _ = spectral_utils.get_layer_weights_and_bias(layer)
            if not has_weights: continue

            if method == SmoothingMethod.DETX:
                evals = model_esds.get(layer_id, np.array([]))
                num_smooth = spectral_metrics.compute_detX_constraint(evals)
            elif method == SmoothingMethod.LAMBDA_MIN:
                # DECISION plan-2026-10-05-analyzer-audit/F-043
                # `num_pl_spikes` is -1 on a FAILED fit, and on a TRUNCATED spectrum it
                # is a partial tail count rather than a rank. Either way it is not a
                # component count. The old `int(row.get('num_pl_spikes', ...))` passed
                # -1 straight to `smooth_matrix`, whose `s[n_comp:] = 0` then evaluated
                # `s[-1:] = 0` — it ZEROED THE SMALLEST singular value, i.e. the exact
                # opposite of smoothing, silently and with no warning. Fall back to half
                # the eigenvalue count, which is the documented intent of this branch, and
                # clamp into `[1, num_evals]` so no sentinel can reach the kernel.
                num_evals = int(row.get('num_evals', 0) or 0)
                spikes = row.get('num_pl_spikes', None)
                try:
                    spikes = int(spikes)
                except (TypeError, ValueError):
                    spikes = -1
                if spikes <= 0 or num_evals <= 0:
                    logger.warning(
                        f"Layer {layer_id} ({layer.name}): method='lambda_min' has no "
                        f"usable num_pl_spikes (got {spikes!r}); keeping half of "
                        f"{num_evals} components instead.")
                    num_smooth = num_evals // 2
                else:
                    num_smooth = min(spikes, num_evals)
            else:
                num_smooth = int(percent * row.get('num_evals', 0))
            # Never let a non-positive or over-long component count reach
            # `smooth_matrix`, whatever the branch computed.
            num_smooth = max(1, min(int(num_smooth), int(row.get('num_evals', 0) or 1)))

            logger.info(f"Layer {layer_id} ({layer.name}): keeping {num_smooth} components")
            Wmats, _, _, _ = spectral_utils.get_weight_matrices(old_weights, layer_type)
            if not Wmats: continue

            W_smoothed = spectral_metrics.smooth_matrix(Wmats[0], num_smooth)
            new_weights = spectral_utils.restore_kernel_shape(
                W_smoothed, old_weights.shape, layer_type)

            # Write back through the layer's OWN weight list rather than rebuilding it
            # from (kernel, bias). `has_bias` is False for LSTM/GRU even though those
            # layers hold three tensors, so the rebuilt list was the wrong length and
            # `set_weights` raised, aborting the whole call. Replacing element 0 in
            # place is correct for every layer type.
            current_weights = layer.get_weights()
            current_weights[0] = new_weights
            layer.set_weights(current_weights)

        if save_path:
            smoothed_model.save(save_path)
            logger.info(f"Saved smoothed model to {save_path}")

        return smoothed_model

# ---------------------------------------------------------------------