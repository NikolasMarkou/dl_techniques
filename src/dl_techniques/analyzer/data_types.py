"""
Data Type Definitions for Model Analyzer
"""

import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple, Union, NamedTuple


class DataInput(NamedTuple):
    """Structured data input type."""
    x_data: Union[np.ndarray, Dict[str, Any]]
    y_data: np.ndarray

    @classmethod
    def from_tuple(cls, data: Tuple[np.ndarray, np.ndarray]) -> 'DataInput':
        """Create from tuple."""
        return cls(x_data=data[0], y_data=data[1])

    @classmethod
    def from_object(cls, data: Any) -> 'DataInput':
        """Create from an object carrying either documented attribute spelling.

        Two spellings are documented and both are accepted. ``x_data``/``y_data``
        is the spelling promised by ``README.md`` and by
        ``ModelAnalyzer.analyze``'s docstring, and it takes priority; the
        ``x_test``/``y_test`` spelling promised by this method's own former
        docstring is kept as a fallback so existing callers keep working.

        Args:
            data: Any object exposing ``x_data``/``y_data`` or ``x_test``/``y_test``.

        Returns:
            DataInput: The extracted inputs and targets.

        Raises:
            AttributeError: If the object carries neither spelling.
        """
        if hasattr(data, 'x_data') and hasattr(data, 'y_data'):
            return cls(x_data=data.x_data, y_data=data.y_data)
        if hasattr(data, 'x_test') and hasattr(data, 'y_test'):
            return cls(x_data=data.x_test, y_data=data.y_test)
        raise AttributeError(
            f"{type(data).__name__} exposes neither x_data/y_data nor "
            f"x_test/y_test; DataInput.from_object accepts either spelling."
        )


@dataclass
class TrainingMetrics:
    """Container for computed training metrics.

    Attributes:
        epochs_to_convergence: Number of epochs to reach 95% of peak performance
        training_stability_score: Standard deviation of recent validation losses (lower = more stable).
                          RAW LOSS UNITS - not comparable across models with different loss functions.
        stability_cv: `training_stability_score / mean(recent validation losses)`, the coefficient of
                          variation. Scale-free, so it IS comparable across loss functions. Absent
                          when the mean recent loss is zero.
        overfitting_index: Average gap between validation and training loss in final third of training
                          Positive values indicate overfitting, negative indicate underfitting.
                          RAW LOSS UNITS - not comparable across models with different loss functions.
        relative_overfitting_index: `overfitting_index / train_final`, the gap as a fraction of the
                          final training loss. Scale-free, so it IS comparable across loss functions.
                          Absent when the final training loss is zero.
        peak_performance: Best validation metrics achieved during training with epoch info
        final_gap: Difference between validation and training loss at end of training
        smoothed_curves: Smoothed versions of training curves for cleaner visualization
    """
    epochs_to_convergence: Dict[str, int] = field(default_factory=dict)
    training_stability_score: Dict[str, float] = field(default_factory=dict)
    # DECISION plan-2026-09-01T225724-e79ad4bd/D-030
    # The scale-free companions are ADDITIVE. Do NOT replace the raw keys with them:
    # the raw numbers are what a single-loss sweep wants, and `find_pareto_front` /
    # `normalize_metric` are monotone, so the raw ranking is already correct there.
    # See decisions.md D-030.
    stability_cv: Dict[str, float] = field(default_factory=dict)
    overfitting_index: Dict[str, float] = field(default_factory=dict)
    relative_overfitting_index: Dict[str, float] = field(default_factory=dict)
    peak_performance: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    final_gap: Dict[str, float] = field(default_factory=dict)
    smoothed_curves: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)


@dataclass
class AnalysisResults:
    """
    Container for all analysis results.

    FIXED: All attributes are now properly declared to eliminate dynamic injection.
    This makes the contract explicit and prevents AttributeError issues.
    """

    # Model performance
    model_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Activation analysis (now part of information flow)
    activation_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Weight analysis
    weight_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    weight_pca: Optional[Dict[str, Any]] = None
    weight_stats_layer_order: Dict[str, List[str]] = field(default_factory=dict)

    # Calibration analysis
    calibration_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    reliability_data: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    # Mixed by construction, hence `Any`: `compute_confidence_statistics` returns
    # per-sample ARRAYS (`max_probability`, `margin`, `simpson_index`, `gini_coefficient`,
    # and under multilabel `label_mae` / `mean_predicted_probability` /
    # `predicted_positive_rate`), while `compute_prediction_entropy_stats` adds the
    # SCALAR summaries (`mean_entropy`, `std_entropy`, `median_entropy`, `max_entropy`,
    # `min_entropy`) beside its own per-sample `entropy` array. `Dict[str, np.ndarray]`
    # was wrong for the scalars and would mislead a reader into calling `.shape` on them.
    confidence_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Information flow
    information_flow: Dict[str, Any] = field(default_factory=dict)
    # DECISION plan-2026-09-01T225724-e79ad4bd/D-037
    # The ONE capture batch size used for every model in the run. `effective_rank`
    # is bounded above by it, so a reader comparing two models' information flow
    # must be able to see that both were measured at the same batch. None means
    # information flow was not run. See decisions.md D-037.
    information_flow_batch_size: Optional[int] = None

    # Training history and dynamics
    training_history: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)
    training_metrics: Optional[TrainingMetrics] = None

    # Spectral analysis (WeightWatcher)
    spectral_analysis: Optional[pd.DataFrame] = None
    # Aggregate over the layers of ALL models at once. Retained for backwards
    # compatibility; prefer `spectral_summary_per_model`, which does not mix models.
    spectral_summary: Dict[str, Any] = field(default_factory=dict)
    spectral_summary_per_model: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    spectral_recommendations: Dict[str, List[str]] = field(default_factory=dict)
    spectral_esds: Dict[str, Dict[int, np.ndarray]] = field(default_factory=dict)
    spectral_rand_esds: Dict[str, Dict[int, np.ndarray]] = field(default_factory=dict)

    # Fisher analysis (arXiv:2609.36262). `fisher_outputs` is the source of truth (flat
    # arrays in the canonical coordinate order); `fisher_analysis` is the per-parameter
    # table derived from it, so it holds a second copy of the arrays.
    fisher_outputs: Dict[str, Any] = field(default_factory=dict)
    # Columns: model_name, variable_path, flat_index, fisher_value, standard_error,
    # gradient_value (NaN when the gradient arm did not run), gradient_rank (1 = largest |g|).
    fisher_analysis: Optional[pd.DataFrame] = None
    # Run-level facts: the sample plan and its fingerprint, the shared batch size, models.
    fisher_summary: Dict[str, Any] = field(default_factory=dict)
    fisher_summary_per_model: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # model -> token-level arm outputs (group matrices, ratios, parameter-sized arrays).
    fisher_token_level: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # model -> q -> Recall(q). The random baseline is q.
    fisher_gradient_recall: Dict[str, Dict[float, float]] = field(default_factory=dict)
    # Only when the persistence arm ran.
    fisher_persistence: Optional[pd.DataFrame] = None

    # Analyses that were attempted and left no result, plan-2026-10-31T180033-2faf890a
    # step 14.3 (review-iter-1 concern 2). Analysis name (an `ANALYSIS_TYPE_*`, or
    # `visualizer:<type>` for a figure that raised, or `analysis` for a failure outside any
    # one analyzer) -> model name (`*` when the failure is not one model's) -> the reason:
    # `ExcType: message` when an exception was swallowed, a plain sentence when the analysis
    # ran and produced nothing. Empty for a run in which every attempted analysis produced
    # its result, and then absent from the published file (use `record_failure` to write).
    analysis_failures: Dict[str, Dict[str, str]] = field(default_factory=dict)

    # Metadata
    analysis_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    config: Optional['AnalysisConfig'] = None  # Forward reference

    def record_failure(self, analysis: str, model_name: str, reason: str) -> None:
        """Record that ``analysis`` left no result for ``model_name``; the first reason wins.

        Args:
            analysis: The analysis name (see ``analysis_failures``).
            model_name: The model, or ``'*'`` when the failure is not one model's.
            reason: Why: ``ExcType: message`` for a swallowed exception, else a sentence.
                The analyzers record the exception text at the place they swallow it, so a
                later generic "produced no result" never overwrites the real cause.
        """
        self.analysis_failures.setdefault(analysis, {}).setdefault(model_name, reason)

    def __post_init__(self):
        """Post-initialization to set up any derived fields.

        DECISION plan-2026-10-05-analyzer-audit/F-071: this method's three
        `isinstance(..., dict)` repairs were DEAD. Every field it checked
        (`weight_stats_layer_order`, `activation_stats`, `information_flow`) is declared
        `Dict[...]` with a `default_factory=dict`, so a caller who passed a non-dict was
        a caller who defeated the type annotation deliberately, and `WeightAnalyzer` /
        `InformationFlowAnalyzer` both assign fresh dicts rather than mutating one.
        Keeping a runtime repair for a type error is a second, silently-different code
        path. Do NOT restore it as "defensive"; fix the caller.
        """