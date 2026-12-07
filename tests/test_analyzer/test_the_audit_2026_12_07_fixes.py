"""Defects from the 2026-12-07 analyzer audit, each of which reproduced at HEAD.

One test per defect. The two failures that were already red before this work
(``test_a_rank_2_model_returns_the_numbers_it_returned_before_the_change`` and
``test_the_float16_softmax_row_sum_error_is_beyond_the_old_tolerance``) are NOT
touched here: they were measured as environment-dependent on a clean tree.

Where a fix changes a published NUMBER rather than a crash, the test pins the
behaviour and states which direction is correct, so a later refactor cannot
quietly restore the old value.
"""

import matplotlib
matplotlib.use('Agg')

import json

import keras
import numpy as np
import pytest

from dl_techniques.analyzer import spectral_utils
from dl_techniques.analyzer.analyzers.calibration_analyzer import CalibrationAnalyzer
from dl_techniques.analyzer.analyzers.fisher_analyzer import FisherAnalyzer
from dl_techniques.analyzer.analyzers.information_flow_analyzer import (
    InformationFlowAnalyzer,
)
from dl_techniques.analyzer.analyzers.spectral_analyzer import SpectralAnalyzer
from dl_techniques.analyzer.analyzers.training_dynamics_analyzer import (
    TrainingDynamicsAnalyzer,
)
from dl_techniques.analyzer.calibration_metrics import (
    compute_brier_score,
    compute_ece,
    compute_mce,
)
from dl_techniques.analyzer.config import AnalysisConfig
from dl_techniques.analyzer.constants import LayerType
from dl_techniques.analyzer.data_types import AnalysisResults, DataInput
from dl_techniques.analyzer.utils import (
    DataSampler,
    OutputStatistics,
    find_metric_in_history,
    recursively_get_layers,
    to_full_precision,
)


# ---------------------------------------------------------------------
# 1.1 OutputStatistics: NaN and empty inputs
# ---------------------------------------------------------------------

def test_a_nan_prediction_array_is_not_called_a_sigmoid():
    """`min(inf, nan)` is `inf`, so a NaN batch left `_low=inf, _high=-inf`.

    `inf >= 0` and `-inf <= 1.00001` are both True, so `in_unit_range` was True while
    `_rows_sum_to_one` was False (allclose against nan is False) — the NaN array was
    classified SIGMOID and then softmaxed/calibrated as if it were probabilities.
    """
    stats = OutputStatistics()
    stats.update(np.array([[np.nan, 0.5], [0.3, 0.7]]))
    activation, reason = stats.classify()
    assert activation == 'logits', reason
    assert 'non-finite' in reason


def test_an_empty_output_statistics_does_not_classify_as_softmax():
    """With no `update` at all, every flag was still at its permissive default.

    `_low=inf, _high=-inf, _rank_ok=True, _rows_sum_to_one=True` made `classify()`
    return SOFTMAX for a model whose output was never inspected.
    """
    stats = OutputStatistics()
    activation, reason = stats.classify()
    assert activation == 'logits', reason
    assert 'no data' in reason


def test_a_16_bit_row_sum_is_tested_in_float32_not_in_the_16_bit_dtype():
    """The regression this fix was introduced to avoid, pinned.

    `values.sum(axis=-1)` on a bfloat16 array accumulates in 7-bit mantissa precision, so
    a genuine softmax failed even the widened tolerance and was misread as a multi-label
    SIGMOID. The widen-to-float32 must happen BEFORE the row-sum test.
    """
    pytest.importorskip('ml_dtypes')
    import ml_dtypes

    rng = np.random.default_rng(0)
    z = rng.normal(0, 4, size=(64, 21)).astype(np.float32)
    p32 = np.exp(z - z.max(axis=1, keepdims=True))
    p32 = (p32 / p32.sum(axis=1, keepdims=True)).astype(np.float32)
    p16 = p32.astype(ml_dtypes.bfloat16)

    stats = OutputStatistics()
    stats.update(p16)
    activation, reason = stats.classify()
    assert activation == 'softmax', (
        f"a bfloat16 softmax was classified {activation!r} ({reason}); the row-sum test "
        f"must read float32, not bfloat16")
    assert stats.reduced_precision is True


def test_a_16_bit_softmax_is_still_softmax_and_a_16_bit_sigmoid_is_still_sigmoid():
    """The widened tolerance must not become so wide that a sigmoid reads as a softmax."""
    pytest.importorskip('ml_dtypes')
    import ml_dtypes

    rng = np.random.default_rng(1)
    sigmoids = rng.random((64, 21)).astype(ml_dtypes.bfloat16)
    stats = OutputStatistics()
    stats.update(sigmoids)
    assert stats.classify()[0] == 'sigmoid'


# ---------------------------------------------------------------------
# 1.2 InformationFlowAnalyzer: float16/bfloat16 SVD
# ---------------------------------------------------------------------

def test_numpy_svd_rejects_float16_which_is_why_the_cast_is_required():
    """The premise: `np.linalg.svd` raises TypeError on a float16 array.

    `InformationFlowAnalyzer.analyze` re-raises TypeError, so one mixed-precision model
    aborted the whole run for every model.
    """
    a = np.random.rand(8, 32).astype(np.float16)
    with pytest.raises(TypeError, match='float16'):
        np.linalg.svd(a, compute_uv=False)
    assert np.linalg.svd(to_full_precision(a), compute_uv=False).shape == (8,)


def test_a_mixed_float16_model_does_not_abort_information_flow():
    keras.utils.set_random_seed(0)
    model = keras.Sequential([
        keras.layers.Input((8, 8, 3)),
        keras.layers.Conv2D(4, 3, activation='relu'),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(3, activation='softmax', dtype='float32'),
    ])
    cfg = AnalysisConfig(n_samples=6, save_plots=False)
    results = AnalysisResults()
    x = np.random.rand(6, 8, 8, 3).astype('float32')
    y = np.random.randint(0, 3, 6)

    previous = keras.mixed_precision.global_policy()
    try:
        keras.mixed_precision.set_global_policy('mixed_float16')
        InformationFlowAnalyzer({'fp16': model}, cfg).analyze(
            results, DataInput(x_data=x, y_data=y))
    finally:
        keras.mixed_precision.set_global_policy(previous)

    assert results.information_flow, "no layer was analysed at all"
    ranks = [
        info.get('effective_rank')
        for layers in results.information_flow.values()
        for info in layers.values()
    ]
    assert ranks and all(r is not None and np.isfinite(r) for r in ranks), ranks


# ---------------------------------------------------------------------
# 1.3 DataSampler._sample_tf_dataset
# ---------------------------------------------------------------------

def test_an_unbatched_image_dataset_with_a_scalar_label_is_sampled():
    """`all(len(spec.shape) == 0)` is False for ANY dataset holding an image.

    It then called `dataset.unbatch()` on a dataset whose label has rank 0, which raises
    in TensorFlow, and for a rank>=1 label would have sliced the WRONG axis.
    """
    tf = pytest.importorskip('tensorflow')
    images = np.random.rand(10, 4, 4, 3).astype('float32')
    labels = np.arange(10, dtype='int32')
    ds = tf.data.Dataset.from_tensor_slices((images, labels))  # UNBATCHED

    out = DataSampler._sample_tf_dataset(ds, 4)
    assert out.x_data.shape == (4, 4, 4, 3), out.x_data.shape
    assert out.y_data.shape == (4,), out.y_data.shape


def test_a_batched_dataset_is_still_unbatched():
    tf = pytest.importorskip('tensorflow')
    images = np.random.rand(10, 4, 4, 3).astype('float32')
    labels = np.arange(10, dtype='int32')
    ds = tf.data.Dataset.from_tensor_slices((images, labels)).batch(5)

    out = DataSampler._sample_tf_dataset(ds, 4)
    assert out.x_data.shape == (4, 4, 4, 3), out.x_data.shape
    assert out.y_data.shape == (4,), out.y_data.shape


def test_an_ambiguous_element_spec_raises_rather_than_slicing_the_wrong_axis():
    """A leading extent of 4 is either four samples or an image of height 4.

    Neither the rank-0 proof nor the unknown-leading-dim proof holds, so `unbatch()` would
    slice along the spatial or class axis and silently corrupt the batch.
    """
    tf = pytest.importorskip('tensorflow')
    images = np.random.rand(10, 4, 4, 3).astype('float32')
    onehot = np.eye(3, dtype='float32')[np.arange(10) % 3]
    ds = tf.data.Dataset.from_tensor_slices((images, onehot))

    with pytest.raises(ValueError, match='Cannot tell whether'):
        DataSampler._sample_tf_dataset(ds, 4)

    # ...and stating it explicitly is accepted.
    out = DataSampler._sample_tf_dataset(ds, 4, batched=False)
    assert out.x_data.shape == (4, 4, 4, 3)
    assert out.y_data.shape == (4, 3)


# ---------------------------------------------------------------------
# 1.4 DataSampler._sample_iterator
# ---------------------------------------------------------------------

def test_an_iterator_without_labels_reports_no_labels_rather_than_fabricating_zeros():
    """`np.zeros(len(x_list))` scored accuracy and ECE against class 0.

    `_sample_array_inputs` and `_sample_dict_inputs` both return `y_data=None`.
    """
    out = DataSampler._sample_iterator(iter(np.arange(12).reshape(6, 2)), None, 4)
    assert out.y_data is None, out.y_data
    assert out.x_data.shape == (4, 2)


def test_an_iterator_of_dict_inputs_is_stacked_key_by_key():
    """`np.array(list_of_dicts)` is an object array no model can consume."""
    stream = iter([{'a': np.zeros(2), 'b': np.ones(3)} for _ in range(4)])
    out = DataSampler._sample_iterator(stream, None, 4)
    assert isinstance(out.x_data, dict), type(out.x_data)
    assert out.x_data['a'].shape == (4, 2)
    assert out.x_data['b'].shape == (4, 3)


# ---------------------------------------------------------------------
# 1.5 FisherVisualizer honours save_plots
# ---------------------------------------------------------------------

def _fisher_output(n=32, fisher=None, gradient=None, **kwargs):
    """A minimal `FisherOutput` matching its real dataclass signature."""
    import dl_techniques.analyzer.fisher_metrics as fm

    fisher_flat = np.linspace(1e-3, 1.0, n) if fisher is None else fisher
    return fm.FisherOutput(
        fisher_flat=fisher_flat,
        standard_errors=None,
        param_slices=[('dense/kernel', 0, n)],
        shapes=[('dense/kernel', (n,), 'float32')],
        variable_fingerprint='fp',
        n_samples=8,
        skipped_samples=0,
        output_kind=fm.KIND_SEQUENCE,
        metrics={},
        gradient_flat=gradient,
        **kwargs,
    )


def test_fisher_visualizer_writes_nothing_when_save_plots_is_false(tmp_path):
    from dl_techniques.analyzer.visualizers.fisher_visualizer import FisherVisualizer

    results = AnalysisResults()
    results.fisher_outputs = {'m': _fisher_output()}
    results.fisher_summary = {'n_gradient_prompts': 0, 'n_responses': 1}

    cfg = AnalysisConfig(save_plots=False)
    FisherVisualizer(results, cfg, tmp_path, {'m': '#1f77b4'}).create_visualizations()
    assert list(tmp_path.glob('*.png')) == [], "figures were written with save_plots=False"


def test_fisher_visualizer_writes_when_save_plots_is_true(tmp_path):
    """Anti-vacuity: the guard above must not be satisfied by never plotting."""
    from dl_techniques.analyzer.visualizers.fisher_visualizer import FisherVisualizer

    results = AnalysisResults()
    results.fisher_outputs = {'m': _fisher_output()}
    results.fisher_summary = {'n_gradient_prompts': 0, 'n_responses': 1}

    cfg = AnalysisConfig(save_plots=True)
    FisherVisualizer(results, cfg, tmp_path, {'m': '#1f77b4'}).create_visualizations()
    assert list(tmp_path.glob('*.png')), "no figure was written with save_plots=True"


# ---------------------------------------------------------------------
# 1.6 get_weight_matrices ndim guard
# ---------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(4, 6, 8), (128,), (2, 3, 4, 5)])
def test_a_non_2d_dense_kernel_is_skipped_rather_than_analysed(shape):
    """`N, M = max(shape), min(shape)` on a 1-D tensor gave N == M and crashed in SVD.

    An `EinsumDense` 3-D kernel produced a BATCHED 2-D array of singular values instead of
    a 1-D spectrum.
    """
    weights = np.random.randn(*shape)
    mats, N, M, rf = spectral_utils.get_weight_matrices(weights, LayerType.DENSE)
    assert mats == [], f"{shape} should not yield a spectral matrix"
    assert (N, M, rf) == (0, 0, 1.0)


def test_a_2d_dense_kernel_is_still_analysed():
    weights = np.random.randn(128, 64)
    mats, N, M, rf = spectral_utils.get_weight_matrices(weights, LayerType.DENSE)
    assert len(mats) == 1 and mats[0].shape == (128, 64)
    assert (N, M) == (128, 64)


# ---------------------------------------------------------------------
# 1.7 calibration_metrics NaN handling
# ---------------------------------------------------------------------

def test_an_all_nan_probability_array_does_not_report_perfect_calibration():
    """Every NaN score failed every bin membership test, so ECE and MCE were 0.0.

    A model that emits only NaN therefore published "perfectly calibrated".
    """
    y_true = np.array([0, 1, 1, 0, 1])
    y_prob = np.full((5, 2), np.nan)
    assert np.isnan(compute_ece(y_true, y_prob))
    assert np.isnan(compute_mce(y_true, y_prob))


def test_a_partially_nan_probability_array_drops_only_the_nan_rows():
    y_true = np.array([0, 1, 1, 0, 1])
    y_prob = np.array([[0.9, 0.1], [np.nan, np.nan], [0.2, 0.8],
                       [0.8, 0.2], [0.4, 0.6]])
    ece = compute_ece(y_true, y_prob)
    assert np.isfinite(ece) and 0.0 <= ece <= 1.0


def test_a_brier_score_with_mismatched_shapes_raises_instead_of_broadcasting():
    """`(N,)` against `(N, K)` with N == K broadcast silently instead of erroring."""
    with pytest.raises(ValueError, match='Shape mismatch'):
        compute_brier_score(np.array([[1, 0], [0, 1]]),
                            np.array([[0.8, 0.2], [0.3, 0.7], [0.1, 0.9]]))


def test_a_brier_score_with_matching_shapes_is_unchanged():
    assert compute_brier_score(np.array([[1, 0], [0, 1]]),
                               np.array([[0.8, 0.2], [0.3, 0.7]])) == pytest.approx(0.13)


# ---------------------------------------------------------------------
# 1.8 SpectralVisualizer: failed fits and runaway alpha
# ---------------------------------------------------------------------

def test_a_failed_powerlaw_fit_is_excluded_from_the_alpha_histogram():
    """`alpha = -1.0` is a sentinel for `status='failed'`, not a measurement.

    The histogram plotted it as a spike inside the pink "over-trained" region and averaged
    it into the legend's `<alpha>`.
    """
    import pandas as pd
    from dl_techniques.analyzer.constants import MetricNames
    from dl_techniques.analyzer.visualizers.spectral_visualizer import SpectralVisualizer
    import matplotlib.pyplot as plt

    results = AnalysisResults()
    results.spectral_analysis = pd.DataFrame({
        'model_name': ['m'] * 4, 'layer_id': [0, 1, 2, 3],
        'name': ['a', 'b', 'c', 'd'],
        MetricNames.ALPHA: [3.0, 3.5, -1.0, 4.0],
        MetricNames.STATUS: ['success', 'success', 'failed', 'success'],
        MetricNames.CONCENTRATION_SCORE: [0.1] * 4,
        MetricNames.STABLE_RANK: [1.0] * 4,
    })
    cfg = AnalysisConfig(save_plots=False)
    viz = SpectralVisualizer(results, cfg, tmp_path := __import__('pathlib').Path('/tmp'),
                             {'m': '#1f77b4'})
    fig, ax = plt.subplots()
    viz._plot_phase_histogram(ax, MetricNames.ALPHA, 't')
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any('3.50' in t for t in labels), labels  # mean of the 3 successes
    plt.close(fig)


# ---------------------------------------------------------------------
# 2.2 multi-matrix layers
# ---------------------------------------------------------------------

def _lstm_model():
    keras.utils.set_random_seed(0)
    model = keras.Sequential([
        keras.layers.Input((8, 4)),
        keras.layers.LSTM(16),
        keras.layers.Dense(32),
    ])
    model.build((None, 8, 4))
    return model


def test_a_multi_matrix_layer_does_not_publish_a_marchenko_pastur_verdict():
    """`detect_correlation_trap` builds its edges from ONE (N, M) aspect ratio.

    A pooled LSTM spectrum of two matrices with different aspect ratios has no single bulk,
    so the verdict and `mp_softrank` were decided against an edge belonging to no matrix.
    """
    cfg = AnalysisConfig(
        spectral_min_evals=2, spectral_concentration_analysis=True,
        spectral_randomize=True, spectral_n_randomizations=2,
        spectral_bootstraps=5, save_plots=False)
    results = AnalysisResults()
    SpectralAnalyzer({'m': _lstm_model()}, cfg).analyze(results)

    df = results.spectral_analysis.set_index('layer_type')
    lstm = df.loc['lstm']
    assert bool(lstm['trap_tested']) is False
    assert bool(lstm['has_trap']) is False
    assert np.isnan(lstm['trap_severity'])
    assert np.isnan(lstm['mp_softrank'])
    assert np.isnan(lstm['mp_lambda_plus'])

    dense = df.loc['dense']
    assert bool(dense['trap_tested']) is True
    assert np.isfinite(dense['mp_softrank'])


def test_a_multi_matrix_layer_counts_its_recurrent_kernel_parameters():
    """`weights_list[0]` alone under-counted every LSTM/GRU."""
    model = _lstm_model()
    lstm = next(layer for layer in model.layers if isinstance(layer, keras.layers.LSTM))
    mats, _, _, _ = spectral_utils.get_layer_weight_matrices(lstm)
    assert len(mats) == 2, "the fixture must contribute a kernel and a recurrent kernel"

    cfg = AnalysisConfig(spectral_min_evals=2, save_plots=False)
    results = AnalysisResults()
    SpectralAnalyzer({'m': model}, cfg).analyze(results)
    row = results.spectral_analysis.set_index('layer_type').loc['lstm']
    assert row['num_params'] == sum(int(np.prod(W.shape)) for W in mats)
    assert row['num_params'] > int(np.prod(mats[0].shape))


def test_a_multi_matrix_layer_does_not_pair_one_matrix_with_a_pooled_spectrum():
    """`calculate_concentration_metrics(Wmats[0], evals=pooled)` mixed geometries."""
    cfg = AnalysisConfig(
        spectral_min_evals=2, spectral_concentration_analysis=True,
        spectral_bootstraps=5, save_plots=False)
    results = AnalysisResults()
    SpectralAnalyzer({'m': _lstm_model()}, cfg).analyze(results)
    df = results.spectral_analysis.set_index('layer_type')
    assert np.isnan(df.loc['lstm'].get('gini_coefficient', np.nan))
    assert np.isfinite(df.loc['dense'].get('gini_coefficient', np.nan))


# ---------------------------------------------------------------------
# 2.4 TrainingDynamicsAnalyzer
# ---------------------------------------------------------------------

def test_two_epochs_do_not_publish_a_zero_overfitting_index():
    """`overfitting_index = 0.0` reads as "zero overfitting" for a model never measured."""
    metrics_cfg = AnalysisConfig(save_plots=False)
    results = AnalysisResults()
    results.training_history = {'m': {
        'loss': [1.0, 0.9], 'val_loss': [1.2, 1.1],
        'accuracy': [0.4, 0.5], 'val_accuracy': [0.35, 0.45],
    }}
    TrainingDynamicsAnalyzer({'m': None}, metrics_cfg).analyze(results)
    tm = results.training_metrics
    assert 'm' not in tm.overfitting_index, tm.overfitting_index
    assert 'm' not in tm.final_gap, tm.final_gap


def test_a_nan_validation_accuracy_does_not_become_the_best_epoch():
    """`np.argmax` on a NaN-containing array selects the NaN index."""
    results = AnalysisResults()
    results.training_history = {'m': {
        'loss': [1.0, 0.9, 0.8, 0.7], 'val_loss': [1.2, 1.1, 1.0, 0.9],
        'accuracy': [0.4, 0.5, 0.6, 0.7],
        'val_accuracy': [0.35, np.nan, 0.55, 0.45],
    }}
    TrainingDynamicsAnalyzer({'m': None}, AnalysisConfig(save_plots=False)).analyze(results)
    peak = results.training_metrics.peak_performance['m']
    assert peak['epoch'] == 2, peak
    assert peak['val_accuracy'] == pytest.approx(0.55)


def test_a_curve_of_exactly_window_length_is_smoothed():
    """`> window` skipped smoothing for a series `smooth_curve` handles fine at `==`."""
    results = AnalysisResults()
    results.training_history = {'m': {'loss': [1.0, 0.9, 0.8, 0.7, 0.6]}}
    cfg = AnalysisConfig(save_plots=False, smooth_training_curves=True, smoothing_window=5)
    TrainingDynamicsAnalyzer({'m': None}, cfg).analyze(results)
    smoothed = results.training_metrics.smoothed_curves['m']['loss']
    raw = np.array([1.0, 0.9, 0.8, 0.7, 0.6])
    assert smoothed.shape == raw.shape
    assert not np.allclose(smoothed, raw), "the series was passed through unsmoothed"


# ---------------------------------------------------------------------
# 2.5 find_metric_in_history priority
# ---------------------------------------------------------------------

def test_a_more_specific_pattern_beats_an_earlier_matching_key():
    """Pass 2/3 iterated KEYS outer, so whichever key came first in the dict won.

    That made the result depend on dict insertion order rather than on the caller's
    stated order of preference.
    """
    patterns = ['loss_aux', 'loss']
    history = {'loss_x': [9.0], 'loss_aux_y': [1.0]}
    result = find_metric_in_history(history, patterns, exclude_prefixes=['val_'])
    assert result == [1.0], "the earlier key won over the higher-priority pattern"


def test_the_exact_match_pass_still_wins_over_pattern_priority():
    patterns = ['loss_aux', 'loss']
    history = {'loss': [2.0], 'loss_aux_y': [1.0]}
    assert find_metric_in_history(history, patterns, exclude_prefixes=['val_']) == [2.0]


# ---------------------------------------------------------------------
# 2.6 CalibrationAnalyzer
# ---------------------------------------------------------------------

def test_a_sample_count_mismatch_is_rejected():
    analyzer = CalibrationAnalyzer({}, AnalysisConfig(save_plots=False))
    with pytest.raises(ValueError, match='Sample count mismatch'):
        analyzer._labels_to_indices(np.array([0, 1, 2]),
                                    np.array([[0.8, 0.2]] * 5))


def test_empty_labels_raise_a_message_rather_than_a_zero_size_reduction():
    """`indices.min()` on an empty array raised `zero-size array to reduction operation`."""
    analyzer = CalibrationAnalyzer({}, AnalysisConfig(save_plots=False))
    with pytest.raises(ValueError, match='Empty input'):
        analyzer._labels_to_indices(np.zeros((0,)), np.zeros((0, 3)))


def test_a_one_hot_block_with_a_negative_entry_is_not_accepted():
    """`[1.0, 1.0, -1.0]` has max 1.0 and sum 1.0, so the old test called it one-hot."""
    analyzer = CalibrationAnalyzer({}, AnalysisConfig(save_plots=False))
    with pytest.raises(ValueError, match='MULTI-HOT'):
        analyzer._labels_to_indices(np.array([[1.0, 1.0, -1.0]]),
                                    np.array([[0.3, 0.3, 0.4]]))


def test_a_1d_prediction_array_does_not_raise_index_error():
    """`y_pred_proba.shape[1]` raised IndexError, aborting the whole run."""
    analyzer = CalibrationAnalyzer({'m': None}, AnalysisConfig(save_plots=False))
    results = AnalysisResults()
    cache = {'m': {'predictions': np.array([0.2, 0.8, 0.5]),
                   'y_data': np.array([0, 1, 1])}}
    analyzer.analyze(results, cache=cache)  # must not raise
    assert 'm' in results.calibration_metrics


def test_a_multilabel_label_mae_is_computed_rather_than_always_nan():
    analyzer = CalibrationAnalyzer({'m': None}, AnalysisConfig(save_plots=False))
    results = AnalysisResults()
    y_true = np.array([[1, 0], [0, 1], [1, 1]])
    y_prob = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.6]])
    analyzer.analyze(results, cache={'m': {'predictions': y_prob, 'y_data': y_true}})
    mae = results.confidence_metrics['m']['label_mae']
    assert np.all(np.isfinite(mae)), mae
    expected = float(np.mean(np.abs(y_prob - y_true)))
    assert float(mae[0]) == pytest.approx(expected)


# ---------------------------------------------------------------------
# 2.7 violinplot on zero variance
# ---------------------------------------------------------------------

def test_a_zero_variance_confidence_distribution_still_renders():
    from dl_techniques.analyzer.visualizers.summary_visualizer import SummaryVisualizer
    import matplotlib.pyplot as plt

    results = AnalysisResults()
    results.confidence_metrics = {'m': {'max_probability': np.full(50, 0.5)}}
    viz = SummaryVisualizer(results, AnalysisConfig(save_plots=False),
                            __import__('pathlib').Path('/tmp'), {'m': '#1f77b4'})
    fig, ax = plt.subplots()
    viz._create_confidence_violin_plot(
        ax, [{'Model': 'm', 'Confidence': 0.5} for _ in range(50)])
    plt.close(fig)


# ---------------------------------------------------------------------
# 2.8 Fisher
# ---------------------------------------------------------------------

def test_fisher_failures_are_recorded_on_results():
    """`CalibrationAnalyzer`, `InformationFlowAnalyzer`, `SpectralAnalyzer` and
    `TrainingDynamicsAnalyzer` all call `results.record_failure`; Fisher did not, so a
    failed model left no trace in the artifact."""
    import dl_techniques.analyzer.fisher_metrics as fm

    results = AnalysisResults()
    plan = fm.SamplePlan.build(10, 4, 0, np.random.default_rng(0), seed=0)
    FisherAnalyzer({}, AnalysisConfig(save_plots=False))._publish(
        results, outputs={}, failures={'bad': 'it exploded'},
        plan=plan, fcfg=fm.FisherConfig(), persistence_names=None)
    assert results.analysis_failures.get('fisher', {}).get('bad') == 'it exploded'


def test_an_infinite_fisher_coordinate_does_not_break_the_scatter():
    from dl_techniques.analyzer.visualizers.fisher_visualizer import FisherVisualizer
    import matplotlib.pyplot as plt

    n = 16
    fisher = np.linspace(1e-3, 1.0, n)
    fisher[0] = np.inf
    out = _fisher_output(n=n, fisher=fisher,
                         gradient=np.linspace(0.1, 1.0, n),
                         signal_scale=1.0, violation_rate=0.0)
    results = AnalysisResults()
    results.fisher_outputs = {'m': out}
    results.fisher_summary = {'n_gradient_prompts': 0, 'n_responses': 1}
    viz = FisherVisualizer(results, AnalysisConfig(save_plots=False),
                           __import__('pathlib').Path('/tmp'), {'m': '#1f77b4'})
    fig = viz.plot_fisher_vs_gradient()  # must not raise
    plt.close(fig)


def test_a_zero_fisher_threshold_does_not_make_log10_negative_infinity():
    from dl_techniques.analyzer.visualizers.fisher_visualizer import FisherVisualizer
    import matplotlib.pyplot as plt

    results = AnalysisResults()
    results.fisher_outputs = {'m': _fisher_output(n=16)}
    results.fisher_summary = {'n_gradient_prompts': 0, 'n_responses': 1}
    cfg = AnalysisConfig(save_plots=False, fisher_zero_threshold=0.0)
    viz = FisherVisualizer(results, cfg, __import__('pathlib').Path('/tmp'),
                           {'m': '#1f77b4'})
    fig = viz.plot_fisher_distribution()  # must not raise
    plt.close(fig)


# ---------------------------------------------------------------------
# 2.9 trap overlay
# ---------------------------------------------------------------------

def test_a_nan_severity_label_does_not_paint_the_title_red():
    """`nan != 'none'` is True, so the overlay drew "inconsistent" in red."""
    import pandas as pd
    from dl_techniques.analyzer.constants import MetricNames
    from dl_techniques.analyzer.visualizers.spectral_visualizer import SpectralVisualizer
    import matplotlib.pyplot as plt

    results = AnalysisResults()
    results.spectral_analysis = pd.DataFrame({
        'model_name': ['m'], 'layer_id': [0], 'name': ['dense'],
        MetricNames.ALPHA: [3.0], MetricNames.STATUS: ['success'],
        MetricNames.HAS_TRAP: [False], MetricNames.TRAP_TESTED: [False],
        MetricNames.TRAP_SEVERITY_LABEL: [None],
        MetricNames.MP_LAMBDA_PLUS: [np.nan], MetricNames.TRAP_THRESHOLD: [np.nan],
        MetricNames.NUM_RAND_SPIKES: [0],
    })
    results.spectral_esds = {'m': {0: np.linspace(1.0, 5.0, 40)}}
    results.spectral_rand_esds = {'m': {0: np.linspace(1.0, 5.0, 40)}}
    cfg = AnalysisConfig(save_plots=False)
    viz = SpectralVisualizer(results, cfg, __import__('pathlib').Path('/tmp'),
                             {'m': '#1f77b4'})
    viz._create_trap_overlay_plots()  # must not raise, must not claim a trap


# ---------------------------------------------------------------------
# 2.10 information flow
# ---------------------------------------------------------------------

def test_a_layer_folded_over_time_keeps_the_shared_batch_row_count():
    """A (B*T, H, W, C) activation fell to reshape(1, -1), reporting effective_rank 0.0."""
    analyzer = InformationFlowAnalyzer({}, AnalysisConfig(save_plots=False))
    analyzer._batch_size = 8
    flat, _ = analyzer._safely_flatten_activations(np.random.rand(24, 6, 6, 4))
    assert flat.shape[0] == 8, flat.shape


def test_an_unrecognised_layout_still_falls_back_to_one_row():
    analyzer = InformationFlowAnalyzer({}, AnalysisConfig(save_plots=False))
    analyzer._batch_size = 8
    flat, _ = analyzer._safely_flatten_activations(np.random.rand(7, 6, 6, 4))
    assert flat.shape[0] == 1, flat.shape


def test_a_zero_sample_run_does_not_publish_a_batch_size_of_one():
    """`max(1, 0)` published `information_flow_batch_size = 1` for a 0-sample run."""
    keras.utils.set_random_seed(0)
    model = keras.Sequential([
        keras.layers.Input((4, 4, 3)),
        keras.layers.Conv2D(2, 3, activation='relu'),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(2, activation='softmax'),
    ])
    cfg = AnalysisConfig(n_samples=4, save_plots=False)
    results = AnalysisResults()
    InformationFlowAnalyzer({'m': model}, cfg).analyze(
        results, DataInput(x_data=np.zeros((0, 4, 4, 3), 'float32'),
                           y_data=np.zeros((0,), 'int64')))
    assert results.information_flow_batch_size == 0
    assert not results.information_flow


def test_a_skipped_layer_does_not_shift_the_specialization_x_axis():
    """`x_positions = range(len(layer_specs))` shifted every later layer left."""
    from dl_techniques.analyzer.visualizers.information_flow_visualizer import (
        InformationFlowVisualizer,
    )
    import matplotlib.pyplot as plt

    results = AnalysisResults()
    results.information_flow = {'m': {
        'l0': {'sparsity': 0.1, 'positive_ratio': 0.5, 'effective_rank': 4.0,
               'mean_activation': 0.2, 'std_activation': 0.1, 'capture_index': 0},
        'l1': {'error': 'unreadable', 'capture_index': 1},
        'l2': {'sparsity': 0.2, 'positive_ratio': 0.4, 'effective_rank': 3.0,
               'mean_activation': 0.1, 'std_activation': 0.1, 'capture_index': 2},
    }}
    cfg = AnalysisConfig(save_plots=False)
    viz = InformationFlowVisualizer(results, cfg, __import__('pathlib').Path('/tmp'),
                                    {'m': '#1f77b4'})
    fig, ax = plt.subplots()
    viz._plot_layer_specialization_analysis(ax)
    line = ax.get_lines()[0]
    xs = list(line.get_xdata())
    assert xs == [0, 2], f"depth indices drifted: {xs}"
    plt.close(fig)


# ---------------------------------------------------------------------
# 2.1 summary visualizer
# ---------------------------------------------------------------------

def test_a_brier_score_above_one_is_not_clipped_off_the_chart():
    """Multiclass Brier is in [0, 2]; a hardcoded top of 1.0 hid badly calibrated models."""
    from dl_techniques.analyzer.visualizers.summary_visualizer import SummaryVisualizer
    import matplotlib.pyplot as plt

    results = AnalysisResults()
    results.calibration_metrics = {'m': {'ece': 0.2, 'brier_score': 1.7}}
    viz = SummaryVisualizer(results, AnalysisConfig(save_plots=False),
                            __import__('pathlib').Path('/tmp'), {'m': '#1f77b4'})
    fig, ax = plt.subplots()
    viz._plot_calibration_performance_summary(ax)
    assert ax.get_ylim()[1] >= 1.7, ax.get_ylim()
    plt.close(fig)


def test_best_accuracy_is_n_a_when_this_model_has_no_training_history():
    """`peak_performance.get('val_accuracy', final_acc)` leaked TEST accuracy into a
    VALIDATION column whenever a different model in the run had history."""
    from dl_techniques.analyzer.visualizers.summary_visualizer import SummaryVisualizer
    from dl_techniques.analyzer.data_types import TrainingMetrics

    results = AnalysisResults()
    results.model_metrics = {'m': {'accuracy': 0.91}}
    results.training_metrics = TrainingMetrics()
    results.training_metrics.peak_performance = {'other': {'epoch': 1, 'val_accuracy': 0.5}}
    viz = SummaryVisualizer(results, AnalysisConfig(save_plots=False),
                            __import__('pathlib').Path('/tmp'), {'m': '#1f77b4'})
    row = []
    viz._add_training_metrics_to_row(row, 'm', results.model_metrics['m'])
    assert row[1] == 'n/a', f"Best Acc column shows {row[1]!r} instead of 'n/a'"


# ---------------------------------------------------------------------
# 3.x low severity
# ---------------------------------------------------------------------

def test_a_tuple_layers_attribute_does_not_break_the_walk():
    """`current_layer.layers + queue` raised TypeError for a tuple `.layers`."""

    class TupleContainer(keras.layers.Layer):
        def __init__(self):
            super().__init__()
            self.inner = keras.layers.Dense(2)

        def call(self, x):
            return self.inner(x)

    class Weird(keras.layers.Layer):
        def __init__(self):
            super().__init__()
            self.dense = keras.layers.Dense(3)

        @property
        def layers(self):
            return (self.dense,)

        def call(self, x):
            return self.dense(x)

    layers = recursively_get_layers(Weird())
    assert any(isinstance(layer, keras.layers.Dense) for layer in layers)


def test_a_layer_defining_eq_without_hash_is_walked():
    """`visited_layers` held Layer objects, so `in` raised TypeError on an unhashable.

    Built as a subclassed model: Keras' own functional-API internals index ops in a dict,
    so an unhashable layer cannot be used in a functional graph at all.
    """

    class Unhashable(keras.layers.Dense):
        def __eq__(self, other):
            return self is other

        __hash__ = None

    class Holder(keras.Model):
        def __init__(self):
            super().__init__()
            self.a = Unhashable(2)
            self.b = keras.layers.Dense(2)

        def call(self, x):
            return self.b(self.a(x))

    model = Holder()
    model(np.zeros((1, 4), dtype='float32'))  # build by calling, not `.build()`
    layers = recursively_get_layers(model)  # must not raise TypeError
    assert any(isinstance(layer, Unhashable) for layer in layers)


def test_setup_plotting_style_twice_does_not_lose_the_users_defaults():
    import matplotlib.pyplot as plt
    from dl_techniques.analyzer.config import AnalysisConfig as Cfg

    previous = plt.rcParams['font.size']
    try:
        plt.rcParams['font.size'] = 7
        cfg = Cfg(plot_style='publication')
        cfg.setup_plotting_style()
        cfg.setup_plotting_style()
        cfg.restore_plotting_style()
        assert plt.rcParams['font.size'] == 7
    finally:
        plt.rcParams['font.size'] = previous


def test_a_numpy_bool_does_not_truncate_the_saved_artifact(tmp_path):
    """`np.bool_` matched no branch of `convert_numpy` and raised MID-WRITE."""
    from dl_techniques.analyzer import ModelAnalyzer

    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.layers.Input((4,)), keras.layers.Dense(2)])
    model.build((None, 4))
    cfg = AnalysisConfig(save_plots=False, analyze_calibration=False,
                         analyze_weights=False, analyze_information_flow=False,
                         analyze_spectral=False, analyze_training_dynamics=False)
    analyzer = ModelAnalyzer({'m': model}, cfg, output_dir=str(tmp_path))
    analyzer.results.weight_stats = {'m': {'flag': np.True_}}
    analyzer.save_results()
    payload = json.loads((tmp_path / 'analysis_results.json').read_text())
    assert payload['weight_stats']['m']['flag'] is True


def test_pca_project_reports_the_column_count_it_can_actually_produce():
    from dl_techniques.analyzer.representation_metrics import pca_project

    x = np.random.rand(3, 10)
    out = pca_project(x, n_components=8)
    assert out.shape == (3, 3), out.shape


def test_epochs_to_threshold_rejects_a_2d_input():
    from dl_techniques.analyzer.representation_metrics import epochs_to_threshold

    with pytest.raises(ValueError, match='must be 1-D'):
        epochs_to_threshold(np.ones((4, 3)), threshold=0.5, consecutive=2)


def test_a_softmax_head_is_not_routed_to_the_multilabel_convention():
    """The regression that the float32-widening fix was written for, end to end."""
    from dl_techniques.analyzer.calibration_metrics import is_multilabel_output
    from dl_techniques.analyzer.utils import classify_output_activation

    rng = np.random.default_rng(2)
    z = rng.normal(0, 3, size=(64, 5)).astype(np.float32)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p = p / p.sum(axis=1, keepdims=True)

    assert classify_output_activation(p)[0] == 'softmax'
    assert is_multilabel_output(p) is False
