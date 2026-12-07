"""Public API for ``dl_techniques.metrics``.

Streaming Keras metrics (subclasses of ``keras.metrics.Metric``) and pool-level
NumPy functions are re-exported here so that ``from dl_techniques.metrics import ...``
works for every documented entry point.
"""

from dl_techniques.metrics.brier_score import (
    BrierScore,
    CategoricalBrierScore,
)
from dl_techniques.metrics.capsule_accuracy import CapsuleAccuracy
from dl_techniques.metrics.clip_accuracy import (
    CLIPAccuracy,
    CLIPRecallAtK,
)
from dl_techniques.metrics.depth_metrics import (
    AbsRelMetric,
    DeltaThresholdMetric,
    RMSELogMetric,
    RMSEMetric,
    SqRelMetric,
)
from dl_techniques.metrics.embedding_quality import (
    alignment,
    anisotropy,
    effective_rank,
    embedding_norm_stats,
    l2_normalize,
    mrr_at_k,
    ndcg_at_k,
    rank_of_ground_truth,
    ranking_metrics,
    recall_at_k,
    recall_at_ks,
    uniformity,
    zca_whiten,
)
from dl_techniques.metrics.generation_metrics import (
    ngrams,
    whitespace_tokenize,
    generation_report,
)
from dl_techniques.metrics.half_precision_top_k import HalfPrecisionTopKAccuracy
from dl_techniques.metrics.hrm_metrics import HRMMetrics
from dl_techniques.metrics.keypoint_matching import KeypointMatchMetric
from dl_techniques.metrics.llm_metrics import (
    BitsPerCharacter,
    BitsPerToken,
    aggregate_probe_metrics,
    distinct_n,
    self_bleu,
)
from dl_techniques.metrics.multi_label_metrics import MultiLabelMetrics
from dl_techniques.metrics.pass_at_k import (
    pass_at_k,
    pass_at_k_curve,
    per_problem_pass_at_k,
)
from dl_techniques.metrics.perplexity_metric import (
    Perplexity,
    perplexity,
)
from dl_techniques.metrics.primary_output_metrics import (
    PrimaryOutputAccuracy,
    PrimaryOutputTopKAccuracy,
)
from dl_techniques.metrics.probabilistic_forecast_metrics import (
    CoverageMetric,
    SharpnessMetric,
)
from dl_techniques.metrics.psnr_metric import PsnrMetric
from dl_techniques.metrics.sequence_metrics import (
    BitErrorRate,
    SequenceAccuracy,
)
from dl_techniques.metrics.spatial_autocorrelation import (
    grid_weights,
    grid_weights_nd,
    label_islands,
    mesh_weights,
    morans_i,
    morans_i_grid,
    morans_i_permutation_test,
    morans_i_summary,
)
from dl_techniques.metrics.ssim_metric import SsimMetric
from dl_techniques.metrics.time_series_metrics import (
    SMAPE,
    PerHorizonError,
    calculate_comprehensive_metrics,
    horizon_profile,
    per_horizon_metrics,
)
from dl_techniques.metrics.topographic import (
    capcorr_correlation,
    capcorr_per_capsule,
    equivariance_error,
    observed_roll,
)
from dl_techniques.metrics.topographic_selectivity import (
    cluster_response,
    contrast_tmap,
    fdr_across_layers,
    fdr_bh,
    grow_clusters,
    label_islands as t_label_islands,
    profile_consistency,
)
from dl_techniques.metrics.void_aware_accuracy import VoidAwareAccuracy

__all__ = [
    # brier_score
    "BrierScore",
    "CategoricalBrierScore",
    # capsule_accuracy
    "CapsuleAccuracy",
    # clip_accuracy
    "CLIPAccuracy",
    "CLIPRecallAtK",
    # depth_metrics
    "AbsRelMetric",
    "DeltaThresholdMetric",
    "RMSELogMetric",
    "RMSEMetric",
    "SqRelMetric",
    # embedding_quality
    "alignment",
    "anisotropy",
    "effective_rank",
    "embedding_norm_stats",
    "l2_normalize",
    "mrr_at_k",
    "ndcg_at_k",
    "rank_of_ground_truth",
    "ranking_metrics",
    "recall_at_k",
    "recall_at_ks",
    "uniformity",
    "zca_whiten",
    # generation_metrics
    "ngrams",
    "whitespace_tokenize",
    "generation_report",
    # half_precision_top_k
    "HalfPrecisionTopKAccuracy",
    # hrm_metrics
    "HRMMetrics",
    # keypoint_matching
    "KeypointMatchMetric",
    # llm_metrics
    "BitsPerCharacter",
    "BitsPerToken",
    "aggregate_probe_metrics",
    "distinct_n",
    "self_bleu",
    # multi_label_metrics
    "MultiLabelMetrics",
    # pass_at_k
    "pass_at_k",
    "pass_at_k_curve",
    "per_problem_pass_at_k",
    # perplexity_metric
    "Perplexity",
    "perplexity",
    # primary_output_metrics
    "PrimaryOutputAccuracy",
    "PrimaryOutputTopKAccuracy",
    # probabilistic_forecast_metrics
    "CoverageMetric",
    "SharpnessMetric",
    # psnr_metric
    "PsnrMetric",
    # sequence_metrics
    "BitErrorRate",
    "SequenceAccuracy",
    # spatial_autocorrelation
    "grid_weights",
    "grid_weights_nd",
    "label_islands",
    "mesh_weights",
    "morans_i",
    "morans_i_grid",
    "morans_i_permutation_test",
    "morans_i_summary",
    # ssim_metric
    "SsimMetric",
    # time_series_metrics
    "SMAPE",
    "PerHorizonError",
    "calculate_comprehensive_metrics",
    "horizon_profile",
    "per_horizon_metrics",
    # topographic
    "capcorr_correlation",
    "capcorr_per_capsule",
    "equivariance_error",
    "observed_roll",
    # topographic_selectivity
    "cluster_response",
    "contrast_tmap",
    "fdr_across_layers",
    "fdr_bh",
    "grow_clusters",
    "t_label_islands",
    "profile_consistency",
    # void_aware_accuracy
    "VoidAwareAccuracy",
]
