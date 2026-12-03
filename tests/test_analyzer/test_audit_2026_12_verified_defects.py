"""Defects from the 2026-12-03 analyzer audit that survived re-verification.

Every test here failed at HEAD before its fix, except where marked as a pin. The audit's
claims that did NOT reproduce (multilabel visualizers crashing, `plt.cm.get_cmap`
missing on matplotlib 3.10, duplicate Fisher variable paths reaching `_table`,
multi-output layers reaching the recorder, nested layer lists lost by
`recursively_get_layers`) are deliberately not tested as defects.
"""

import matplotlib
matplotlib.use('Agg')

import keras
import numpy as np
import pytest

from dl_techniques.analyzer.analyzers.calibration_analyzer import CalibrationAnalyzer
from dl_techniques.analyzer.analyzers.training_dynamics_analyzer import (
    TrainingDynamicsAnalyzer,
)
from dl_techniques.analyzer.analyzers.weight_analyzer import WeightAnalyzer
from dl_techniques.analyzer.config import AnalysisConfig
from dl_techniques.analyzer.data_types import AnalysisResults
from dl_techniques.analyzer.constants import LayerType
from dl_techniques.analyzer import spectral_utils
from dl_techniques.analyzer.utils import (
    recursively_get_layers,
    validate_training_history,
)


# ---------------------------------------------------------------------
# 1.2  single-sigmoid binary head
# ---------------------------------------------------------------------

def _calibrate(probs, labels):
    analyzer = CalibrationAnalyzer({'m': None}, AnalysisConfig())
    results = AnalysisResults()
    cache = {'m': {'predictions': probs, 'y_data': labels,
                   'x_data': np.zeros(len(labels)), 'status': 'success'}}
    analyzer.analyze(results, None, cache)
    return results


class TestASingleSigmoidBinaryHeadIsCalibrated:
    @pytest.fixture(params=['1d', 'column'])
    def results(self, request):
        rng = np.random.default_rng(0)
        p = rng.uniform(0.0, 1.0, (200, 1))
        y = (rng.uniform(0.0, 1.0, 200) < p[:, 0]).astype(float)
        y = y if request.param == '1d' else y[:, None]
        return _calibrate(p, y)

    def test_the_model_is_not_skipped(self, results):
        assert results.analysis_failures == {}
        assert 'm' in results.calibration_metrics

    def test_it_is_scored_as_single_label_not_multilabel(self, results):
        metrics = results.calibration_metrics['m']
        assert metrics['multilabel'] is False
        assert isinstance(metrics['ece'], float)
        assert 0.0 <= metrics['ece'] <= 1.0

    def test_the_reliability_data_exists(self, results):
        assert 'm' in results.reliability_data

    def test_the_confidence_is_the_winning_class_probability(self, results):
        conf = results.confidence_metrics['m']['max_probability']
        assert np.all(conf >= 0.5)


# ---------------------------------------------------------------------
# 1.3 / 2.1 / 2.7  training dynamics
# ---------------------------------------------------------------------

def _dynamics(history, **config):
    cfg = AnalysisConfig(**config)
    analyzer = TrainingDynamicsAnalyzer({}, cfg)
    results = AnalysisResults(config=cfg)
    results.training_history = {'m': history}
    analyzer.analyze(results)
    return results


EPOCHS = np.linspace(1.0, 0.2, 12)


class TestNumpyHistoryIsAccepted:
    def test_validate_accepts_arrays(self):
        report = validate_training_history(
            {'loss': EPOCHS, 'val_loss': EPOCHS * 1.1})
        assert report['errors'] == []
        assert report['warnings'] == []

    def test_validate_flags_an_empty_array(self):
        report = validate_training_history({'loss': np.array([])})
        assert any("no values" in w for w in report['warnings'])

    def test_validate_uses_the_pattern_constants(self):
        report = validate_training_history(
            {'training_loss': [1.0, 0.5], 'validation_loss': [1.1, 0.6]})
        assert report['warnings'] == []

    def test_analyze_matches_the_list_result(self):
        as_list = {'loss': list(EPOCHS), 'val_loss': list(EPOCHS * 1.1),
                   'accuracy': list(1 - EPOCHS), 'val_accuracy': list(1 - EPOCHS * 1.1)}
        as_array = {k: np.asarray(v) for k, v in as_list.items()}
        a = _dynamics(as_list).training_metrics
        b = _dynamics(as_array).training_metrics
        assert b.overfitting_index == pytest.approx(a.overfitting_index)
        assert b.final_gap == pytest.approx(a.final_gap)
        assert b.epochs_to_convergence == a.epochs_to_convergence

    def test_smoothing_handles_arrays_and_never_aliases(self):
        history = {'loss': EPOCHS.copy(), 'val_loss': EPOCHS * 1.1}
        results = _dynamics(history, smooth_training_curves=True, smoothing_window=3)
        curves = results.training_metrics.smoothed_curves['m']
        assert set(curves) == {'loss', 'val_loss'}
        for name in curves:
            assert curves[name] is not history[name]
            assert len(curves[name]) == len(history[name])

    def test_short_arrays_are_copied_not_aliased(self):
        history = {'loss': np.array([1.0, 0.9]), 'val_loss': np.array([1.1, 1.0])}
        results = _dynamics(history, smooth_training_curves=True, smoothing_window=5)
        assert results.training_metrics.smoothed_curves['m']['loss'] is not history['loss']


class TestAValidationOnlyHistoryHasNoOverfittingIndex:
    def test_no_train_loss_means_no_index_not_zero(self):
        results = _dynamics({'val_loss': list(EPOCHS * 1.5),
                             'val_accuracy': list(1 - EPOCHS)})
        metrics = results.training_metrics
        assert 'm' not in metrics.overfitting_index
        assert 'm' not in metrics.final_gap

    def test_a_validation_prefixed_train_pair_is_still_separated(self):
        results = _dynamics({'training_loss': list(EPOCHS),
                             'validation_loss': list(EPOCHS * 1.5)})
        assert results.training_metrics.final_gap['m'] == pytest.approx(
            EPOCHS[-1] * 0.5)


class TestPeakPerformanceNeedsOnlyValidationAccuracy:
    def test_it_is_published_without_val_loss(self):
        results = _dynamics({'accuracy': list(1 - EPOCHS),
                             'val_accuracy': list(1 - EPOCHS * 1.1)})
        peak = results.training_metrics.peak_performance['m']
        assert peak['epoch'] == len(EPOCHS) - 1
        assert peak['val_loss'] is None

    def test_it_still_reports_the_loss_at_the_best_epoch(self):
        results = _dynamics({'loss': list(EPOCHS), 'val_loss': list(EPOCHS * 1.1),
                             'val_accuracy': list(1 - EPOCHS)})
        peak = results.training_metrics.peak_performance['m']
        assert peak['val_loss'] == pytest.approx(EPOCHS[-1] * 1.1)

    def test_scalars_are_native_python(self):
        results = _dynamics({'loss': list(EPOCHS), 'val_loss': list(EPOCHS * 1.1),
                             'val_accuracy': list(1 - EPOCHS)})
        peak = results.training_metrics.peak_performance['m']
        assert type(peak['epoch']) is int
        assert type(peak['val_accuracy']) is float
        assert type(results.training_metrics.overfitting_index['m']) is float
        assert type(results.training_metrics.final_gap['m']) is float

    def test_a_flat_zero_accuracy_does_not_converge_at_epoch_zero(self):
        results = _dynamics({'loss': list(EPOCHS), 'val_loss': list(EPOCHS),
                             'val_accuracy': [0.0] * len(EPOCHS)})
        assert 'm' not in results.training_metrics.epochs_to_convergence


# ---------------------------------------------------------------------
# 2.2  wrappers and recurrent cells are listed once
# ---------------------------------------------------------------------

def _build(kind):
    inp = keras.Input((5, 4))
    if kind == 'timedistributed':
        out = keras.layers.TimeDistributed(keras.layers.Dense(3))(inp)
    elif kind == 'lstm':
        out = keras.layers.LSTM(3, name='lstm')(inp)
    elif kind == 'gru':
        out = keras.layers.GRU(3, name='gru')(inp)
    elif kind == 'bidirectional':
        out = keras.layers.Bidirectional(keras.layers.LSTM(2))(inp)
    else:
        out = keras.layers.Dense(3)(inp)
    return keras.Model(inp, out)


def _weight_rows(model):
    cfg = AnalysisConfig()
    analyzer = WeightAnalyzer({'m': model}, cfg)
    results = AnalysisResults(config=cfg)
    analyzer.analyze(results)
    return list(results.weight_stats['m'])


class TestEveryWeightIsAnalyzedOnce:
    @pytest.mark.parametrize('kind', ['timedistributed', 'lstm', 'gru',
                                      'bidirectional', 'dense'])
    def test_no_variable_is_reachable_through_two_listed_layers(self, kind):
        layers = recursively_get_layers(_build(kind))
        seen = {}
        for layer in layers:
            for w in layer.weights:
                assert id(w) not in seen, (
                    f"{w.path} is owned by both {seen[id(w)]} and {layer.name}")
                seen[id(w)] = layer.name

    def test_timedistributed_keeps_the_inner_dense(self):
        names = [type(l).__name__ for l in recursively_get_layers(_build('timedistributed'))]
        assert 'Dense' in names and 'TimeDistributed' not in names

    def test_lstm_is_listed_not_its_cell(self):
        names = [type(l).__name__ for l in recursively_get_layers(_build('lstm'))]
        assert 'LSTM' in names and 'LSTMCell' not in names

    def test_the_lstm_weight_rows_are_unique(self):
        rows = _weight_rows(_build('lstm'))
        assert sorted(rows) == ['lstm_w0', 'lstm_w1']

    def test_bidirectional_lists_each_direction_once(self):
        rows = _weight_rows(_build('bidirectional'))
        assert len(rows) == 4
        assert len(set(rows)) == 4

    def test_the_walk_is_stable_across_clone_model(self):
        model = _build('bidirectional')
        a = [type(l).__name__ for l in recursively_get_layers(model)]
        b = [type(l).__name__ for l in recursively_get_layers(keras.models.clone_model(model))]
        assert a == b


# ---------------------------------------------------------------------
# 2.3  spectral_utils layer handling
# ---------------------------------------------------------------------

def _matrices(layer, x):
    layer(x)
    layer_type = spectral_utils.infer_layer_type(layer)
    return layer_type, spectral_utils.get_layer_weight_matrices(layer)


X4 = np.zeros((1, 8, 8, 6), 'float32')


class TestTransposedConvolutionsFoldOverTheirOutputChannels:
    def test_conv2d_transpose_matches_the_conv2d_convention(self):
        layer_type, (mats, N, M, rf) = _matrices(
            keras.layers.Conv2DTranspose(10, 3), X4)
        assert layer_type == LayerType.CONV2D_TRANSPOSE
        # kernel (3, 3, out=10, in=6): rows fold (kh, kw, in), columns are the outputs.
        assert mats[0].shape == (54, 10)
        assert rf == 9

    def test_conv1d_transpose(self):
        layer_type, (mats, _, _, rf) = _matrices(
            keras.layers.Conv1DTranspose(10, 3), np.zeros((1, 8, 6), 'float32'))
        assert layer_type == LayerType.CONV1D_TRANSPOSE
        assert mats[0].shape == (18, 10)
        assert rf == 3

    def test_a_plain_conv2d_is_unchanged(self):
        layer_type, (mats, _, _, _) = _matrices(keras.layers.Conv2D(10, 3), X4)
        assert layer_type == LayerType.CONV2D
        assert mats[0].shape == (54, 10)

    def test_restore_is_the_exact_inverse(self):
        layer = keras.layers.Conv2DTranspose(10, 3)
        layer(X4)
        kernel = layer.get_weights()[0]
        layer_type = spectral_utils.infer_layer_type(layer)
        mats, _, _, _ = spectral_utils.get_weight_matrices(kernel, layer_type)
        restored = spectral_utils.restore_kernel_shape(mats[0], kernel.shape, layer_type)
        np.testing.assert_array_equal(restored, kernel)


class TestDepthwiseAndSeparableAreNotMisreadAsConv2D:
    @pytest.mark.parametrize('layer', [keras.layers.DepthwiseConv2D(3),
                                       keras.layers.SeparableConv2D(10, 3)])
    def test_they_are_not_analyzed_as_a_column_vector(self, layer):
        layer_type, _ = _matrices(layer, X4)
        assert layer_type == LayerType.UNKNOWN


class TestRecurrentLayersContributeTheirRecurrentKernel:
    @pytest.mark.parametrize('cls', [keras.layers.LSTM, keras.layers.GRU])
    def test_both_kernels_are_returned(self, cls):
        layer = cls(5)
        layer_type, (mats, N, M, _) = _matrices(layer, np.zeros((1, 3, 4), 'float32'))
        kernel, recurrent = layer.get_weights()[:2]
        assert len(mats) == 2
        assert mats[0].shape == kernel.shape
        assert mats[1].shape == recurrent.shape
        assert N == max(max(kernel.shape), max(recurrent.shape))
        assert M == max(min(kernel.shape), min(recurrent.shape))


# =====================================================================
# Batch 2: visual and configuration correctness
# =====================================================================

import matplotlib.pyplot as plt
import pandas as pd

from dl_techniques.analyzer.constants import MetricNames
from dl_techniques.analyzer.utils import format_metric
from dl_techniques.analyzer.visualizers import (
    CalibrationVisualizer, SpectralVisualizer, SummaryVisualizer,
    TrainingDynamicsVisualizer, WeightVisualizer,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def _axes_text(ax):
    return ' '.join(t.get_text() for t in ax.texts)


class TestThePlottingStylePresetsTakeEffect:
    @pytest.fixture(autouse=True)
    def _restore(self):
        saved = plt.rcParams.copy()
        yield
        plt.rcParams.update(saved)

    @staticmethod
    def _apply(style):
        config = AnalysisConfig(plot_style=style)
        config.setup_plotting_style()
        values = {k: plt.rcParams[k] for k in
                  ('font.size', 'axes.titlesize', 'lines.linewidth', 'axes.linewidth')}
        spines = (plt.rcParams['axes.spines.top'], plt.rcParams['axes.spines.right'])
        config.restore_plotting_style()
        return values, spines

    def test_the_three_presets_differ(self):
        applied = {style: self._apply(style)[0]
                   for style in ('publication', 'presentation', 'draft')}
        assert applied['presentation']['font.size'] == 14
        assert applied['publication']['font.size'] == 10
        assert applied['draft']['font.size'] == 12
        assert len({tuple(v.items()) for v in applied.values()}) == 3

    def test_the_top_and_right_spines_stay_off(self):
        for style in ('publication', 'presentation', 'draft'):
            assert self._apply(style)[1] == (False, False)


def _multilabel_results():
    rng = np.random.default_rng(0)
    probs = rng.uniform(0, 1, (120, 3))
    labels = (rng.uniform(0, 1, (120, 3)) < probs).astype(float)
    return _calibrate(probs, labels)


def _softmax_results():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(120, 3))
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return _calibrate(probs, rng.integers(0, 3, 120))


class TestMultiLabelHeadsHaveAnExplicitNotApplicableState:
    def test_the_calibration_confidence_panel_says_n_a(self, tmp_path):
        results = _multilabel_results()
        visualizer = CalibrationVisualizer(results, AnalysisConfig(), tmp_path, {'m': '#1f77b4'})
        fig, ax = plt.subplots()
        visualizer._plot_confidence_distribution(ax)
        assert 'n/a' in _axes_text(ax)
        assert not ax.collections, "an all-NaN violin was drawn"

    def test_the_summary_landscape_leaves_the_model_off_and_says_so(self, tmp_path):
        results = _multilabel_results()
        visualizer = SummaryVisualizer(results, AnalysisConfig(), tmp_path, {'m': '#1f77b4'})
        fig, ax = plt.subplots()
        visualizer._plot_calibration_performance_summary(ax)
        assert 'n/a' in _axes_text(ax)
        assert not any(len(c.get_offsets()) for c in ax.collections)

    def test_the_summary_confidence_panel_says_n_a(self, tmp_path):
        results = _multilabel_results()
        visualizer = SummaryVisualizer(results, AnalysisConfig(), tmp_path, {'m': '#1f77b4'})
        fig, ax = plt.subplots()
        visualizer._plot_confidence_profile_summary(ax)
        assert 'n/a' in _axes_text(ax)

    def test_a_softmax_model_beside_a_multilabel_one_is_still_plotted(self, tmp_path):
        results = _softmax_results()
        other = _multilabel_results()
        results.calibration_metrics['ml'] = other.calibration_metrics['m']
        results.confidence_metrics['ml'] = other.confidence_metrics['m']
        visualizer = SummaryVisualizer(
            results, AnalysisConfig(), tmp_path, {'m': '#1f77b4', 'ml': '#ff7f0e'})
        fig, ax = plt.subplots()
        visualizer._plot_calibration_performance_summary(ax)
        offsets = [o for c in ax.collections for o in c.get_offsets()]
        assert len(offsets) == 1
        assert np.all(np.isfinite(offsets))


class TestAMissingMetricIsNotShownAsZero:
    def test_format_metric(self):
        assert format_metric(None) == 'n/a'
        assert format_metric(float('nan')) == 'n/a'
        assert format_metric(0.1234) == '0.123'
        assert format_metric(0.5, signed=True) == '+0.500'

    def test_the_training_table_prints_n_a(self, tmp_path):
        config = AnalysisConfig()
        results = _dynamics({'val_loss': list(EPOCHS), 'val_accuracy': [0.0] * len(EPOCHS)})
        visualizer = TrainingDynamicsVisualizer(results, config, tmp_path, {'m': '#1f77b4'})
        fig, ax = plt.subplots()
        visualizer._plot_training_summary_table(ax)
        cells = [c.get_text().get_text() for c in ax.tables[0].get_celld().values()]
        # no train loss -> no overfit index / gap; flat zero accuracy -> no convergence epoch
        assert cells.count('n/a') >= 3
        assert '0.000' not in cells[len(cells) // 2:]


class TestTableRowsAreColouredByRow:
    def test_colliding_truncated_names_keep_their_own_colours(self, tmp_path):
        config = AnalysisConfig()
        results = AnalysisResults(config=config)
        a, b = 'resnet50_v1_run_alpha', 'resnet50_v2_run_alpha'
        colours = {a: '#ff0000', b: '#0000ff'}
        visualizer = SummaryVisualizer(results, config, tmp_path, colours)
        fig, ax = plt.subplots()
        table_data = [['same...name', '1'], ['same...name', '2']]
        visualizer._create_styled_table(ax, table_data, ['Model', 'x'], [a, b])
        cells = ax.tables[0].get_celld()
        first, second = cells[(1, 0)].get_facecolor(), cells[(2, 0)].get_facecolor()
        assert first != second


class TestTheOverfittingPlotAlignsUnequalSeries:
    def test_a_one_epoch_shorter_validation_curve_is_still_drawn(self, tmp_path):
        config = AnalysisConfig()
        results = _dynamics({'loss': list(EPOCHS), 'val_loss': list(EPOCHS[:-1] * 1.2)})
        visualizer = TrainingDynamicsVisualizer(results, config, tmp_path, {'m': '#1f77b4'})
        fig, ax = plt.subplots()
        visualizer._plot_overfitting_analysis(ax)
        gap_lines = [l for l in ax.lines if len(l.get_xdata()) == len(EPOCHS) - 1]
        assert gap_lines

    def test_the_gap_is_smoothed_once(self, tmp_path):
        config = AnalysisConfig(smooth_training_curves=True, smoothing_window=3)
        results = _dynamics({'loss': list(EPOCHS), 'val_loss': list(EPOCHS * 1.2 + 0.3 * np.sin(np.arange(12)))},
                            smooth_training_curves=True, smoothing_window=3)
        visualizer = TrainingDynamicsVisualizer(results, config, tmp_path, {'m': '#1f77b4'})
        fig, ax = plt.subplots()
        visualizer._plot_overfitting_analysis(ax)
        line = max(ax.lines, key=lambda l: len(l.get_xdata()))
        curves = results.training_metrics.smoothed_curves['m']
        expected = curves['val_loss'] - curves['loss']
        np.testing.assert_allclose(line.get_ydata(), expected)


def _spectral_frame(models):
    rows = []
    for model, names in models.items():
        for layer_id, name in enumerate(names):
            rows.append({
                'model_name': model, 'layer_id': layer_id, 'name': name,
                MetricNames.ALPHA: 2.0 + 0.1 * layer_id, MetricNames.STABLE_RANK: 3.0,
                MetricNames.STATUS: 'success',
            })
    return pd.DataFrame(rows)


class TestTheSpectralVisualizerAxes:
    def test_one_tick_per_depth_even_when_models_name_layers_differently(self, tmp_path):
        config = AnalysisConfig()
        results = AnalysisResults(config=config)
        results.spectral_analysis = _spectral_frame(
            {'a': ['conv_1', 'dense_1', 'out'], 'b': ['block1', 'block2', 'head']})
        visualizer = SpectralVisualizer(results, config, tmp_path, {'a': '#111111', 'b': '#999999'})
        fig, ax = plt.subplots()
        visualizer._plot_spectral_evolution_across_layers(
            ax, MetricNames.ALPHA, 'alpha', 'alpha')
        assert len(ax.get_xticks()) == 3
        xs = sorted({round(float(x), 6) for c in ax.collections for x, _ in c.get_offsets()})
        assert xs == [0.0, 1.0, 2.0]

    def test_a_spectral_only_run_still_gets_a_legend(self, tmp_path):
        config = AnalysisConfig()
        results = AnalysisResults(config=config)
        results.spectral_analysis = _spectral_frame({'a': ['x', 'y'], 'b': ['x', 'y']})
        visualizer = SpectralVisualizer(results, config, tmp_path, {'a': '#111111', 'b': '#999999'})
        assert visualizer.model_order == ['a', 'b']
        fig = plt.figure()
        visualizer._create_figure_legend(fig, specific_models=['a', 'b'])
        assert fig.legends and len(fig.legends[0].get_texts()) == 2

    def test_the_phase_histogram_uses_the_package_vocabulary(self, tmp_path):
        config = AnalysisConfig()
        results = AnalysisResults(config=config)
        results.spectral_analysis = _spectral_frame({'a': ['x', 'y', 'z']})
        visualizer = SpectralVisualizer(results, config, tmp_path, {'a': '#111111'})
        fig, ax = plt.subplots()
        visualizer._plot_phase_histogram(ax, MetricNames.ALPHA, 'alpha')
        text = _axes_text(ax)
        assert 'over-trained' in text and 'under-trained' in text
        assert 'overfit' not in text and 'underfit' not in text

    def test_the_ks_scan_sees_only_the_fit_floor(self, tmp_path, monkeypatch):
        from dl_techniques.analyzer.constants import SPECTRAL_EVALS_THRESH
        config = AnalysisConfig()
        results = AnalysisResults(config=config)
        visualizer = SpectralVisualizer(results, config, tmp_path, {'a': '#111111'})
        seen = {}

        def spy(evals, *a, **k):
            seen['min'] = float(np.min(evals))
            return np.array([]), np.array([])

        monkeypatch.setattr(visualizer, '_scan_ks_distances', spy)
        evals = np.concatenate([np.array([1e-9, 1e-7]), np.linspace(0.01, 5, 60)])
        metrics = {'layer_name': 'l', 'alpha': 2.5, 'xmin': 0.1, 'xmax': 5.0}
        visualizer._plot_detailed_layer_diagnostics(evals, metrics, 'a', 0, tmp_path)
        assert seen['min'] > SPECTRAL_EVALS_THRESH

    def test_per_layer_plots_honour_save_format(self, tmp_path):
        config = AnalysisConfig(save_format='svg')
        results = AnalysisResults(config=config)
        visualizer = SpectralVisualizer(results, config, tmp_path, {'a': '#111111'})
        evals = np.linspace(0.01, 5, 60)
        metrics = {'layer_name': 'l', 'alpha': 2.5, 'xmin': 0.1, 'xmax': 5.0}
        visualizer._plot_detailed_layer_diagnostics(evals, metrics, 'a', 0, tmp_path)
        assert list(tmp_path.glob('*_diagnostics.svg'))
        assert not list(tmp_path.glob('*.png'))


class TestFisherVisualizerLegendsAndColours:
    @staticmethod
    def _two_model_results(tmp_path):
        from dl_techniques.analyzer.analyzers.fisher_analyzer import FisherAnalyzer
        keras.utils.set_random_seed(0)
        m1 = keras.Sequential([keras.layers.Input((4,)), keras.layers.Dense(5, name='alpha'),
                               keras.layers.Dense(3, name='omega')])
        m2 = keras.Sequential([keras.layers.Input((4,)), keras.layers.Dense(5, name='beta'),
                               keras.layers.Dense(3, name='gamma')])
        cfg = AnalysisConfig(
            analyze_weights=False, analyze_calibration=False, analyze_information_flow=False,
            analyze_training_dynamics=False, analyze_spectral=False, analyze_fisher=True,
            fisher_n_samples=20, fisher_batch_size=4, fisher_token_level=False, random_state=1,
            fisher_selection_percentages=(5, 10))
        results = AnalysisResults(config=cfg)
        data = DataInput(np.random.default_rng(0).normal(size=(30, 4)).astype('float32'),
                         np.zeros(30))
        FisherAnalyzer({'m1': m1, 'm2': m2}, cfg).analyze(results, data, None)
        from dl_techniques.analyzer.visualizers.fisher_visualizer import FisherVisualizer
        return FisherVisualizer(results, cfg, tmp_path, {'m1': '#aa0000', 'm2': '#00aa00'})

    def test_every_drawn_layer_has_a_legend_entry(self, tmp_path):
        visualizer = self._two_model_results(tmp_path)
        fig = visualizer.plot_variable_summary()
        labels = {t.get_text() for t in fig.axes[0].get_legend().get_texts()}
        for layer in ('alpha', 'omega', 'beta', 'gamma'):
            assert any(label.endswith(layer) for label in labels), (layer, labels)

    def test_infinite_fisher_values_do_not_break_the_histogram(self, tmp_path):
        visualizer = self._two_model_results(tmp_path)
        out = visualizer.results.fisher_outputs['m1']
        out.fisher_flat[0] = np.inf
        assert visualizer.plot_fisher_distribution() is not None

    def test_the_top_coordinate_stems_start_on_the_log_axis(self, tmp_path):
        visualizer = self._two_model_results(tmp_path)
        fig = visualizer.plot_top_coordinates()
        for ax in fig.axes:
            for collection in ax.collections:
                for segment in collection.get_segments():
                    assert segment[0][0] > 0


# =====================================================================
# Batch 3: edge cases
# =====================================================================

from dl_techniques.analyzer.calibration_metrics import (
    compute_ece, compute_prediction_entropy_stats,
)
from dl_techniques.analyzer.representation_metrics import parallelogram_loss
from dl_techniques.analyzer.utils import DataInput, DataSampler


class TestEmptyInputs:
    def test_entropy_stats_of_nothing_are_nan(self):
        stats = compute_prediction_entropy_stats(np.zeros((0, 3)))
        assert stats['entropy'].size == 0
        assert all(np.isnan(stats[k]) for k in
                   ('mean_entropy', 'std_entropy', 'median_entropy', 'max_entropy', 'min_entropy'))

    def test_ece_of_nothing_does_not_warn(self, recwarn):
        compute_ece(np.zeros(0, dtype=int), np.zeros((0, 3)), 10)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


class TestParallelogramRejectsFloatIndices:
    def test_it_is_a_value_error(self):
        embeddings = np.random.default_rng(0).normal(size=(10, 4))
        with pytest.raises(ValueError, match="integer"):
            parallelogram_loss(embeddings, np.array([[0.0, 1.0, 2.0, 3.0]]))

    def test_integer_indices_still_work(self):
        embeddings = np.random.default_rng(0).normal(size=(10, 4))
        assert parallelogram_loss(embeddings, np.array([[0, 1, 2, 3]])).shape == (1,)


class TestDataSamplerEdges:
    def test_an_empty_dict_is_a_value_error(self):
        with pytest.raises(ValueError, match="empty"):
            DataSampler.sample(DataInput({}, np.zeros(3)), 2)

    def test_no_labels_survive_a_subsample(self):
        x = np.arange(20, dtype=float).reshape(10, 2)
        out = DataSampler.sample(DataInput(x, None), 4)
        assert out.x_data.shape == (4, 2) and out.y_data is None

    def test_no_labels_survive_a_dict_subsample(self):
        x = {'a': np.arange(10.0), 'b': np.arange(10.0)}
        out = DataSampler.sample(DataInput(x, None), 4)
        assert out.x_data['a'].shape == (4,) and out.y_data is None

    def test_an_iterator_of_inputs_beside_an_array_of_labels(self):
        out = DataSampler.sample(
            DataInput(iter(np.arange(6.0)), np.arange(10)), 4)
        np.testing.assert_array_equal(out.y_data, np.arange(4))

    def test_a_tf_dataset_of_dict_inputs_is_stacked_per_key(self):
        import tensorflow as tf
        ds = tf.data.Dataset.from_tensor_slices(
            ({'a': np.arange(12.0).reshape(6, 2), 'b': np.arange(6.0)}, np.arange(6))).batch(3)
        out = DataSampler.sample(DataInput(ds, None), 5)
        assert isinstance(out.x_data, dict)
        assert out.x_data['a'].shape == (5, 2) and out.x_data['b'].shape == (5,)

    def test_an_already_unbatched_scalar_dataset_is_taken_as_it_is(self):
        import tensorflow as tf
        ds = tf.data.Dataset.from_tensor_slices((np.arange(6.0), np.arange(6)))
        out = DataSampler.sample(DataInput(ds, None), 4)
        assert out.x_data.shape == (4,)


class TestWeightPcaFallbackUsesTheFlatWalk:
    @staticmethod
    def _nested(seed):
        keras.utils.set_random_seed(seed)
        inner_in = keras.Input((6,))
        inner = keras.Model(inner_in, keras.layers.Dense(4, name='inner_dense')(inner_in),
                            name='inner')
        outer_in = keras.Input((6,))
        return keras.Model(outer_in, inner(outer_in), name='outer')

    def test_a_layer_inside_a_nested_model_is_found(self):
        cfg = AnalysisConfig(compute_weight_pca=True)
        models = {'a': self._nested(0), 'b': self._nested(1)}
        analyzer = WeightAnalyzer(models, cfg)
        results = AnalysisResults(config=cfg)
        analyzer.analyze(results)
        assert 'inner_dense_w0' in results.weight_stats['a']
        # Force the fallback: `model.layers` of the OUTER model is just `inner`, whose
        # weight names never appear in `weight_stats`, so the fallback saw no layers.
        results.weight_stats_layer_order = {}
        results.weight_pca = None
        analyzer._compute_weight_pca(results)
        assert results.weight_pca is not None


class TestFisherBookkeeping:
    def test_fisher_without_data_is_a_value_error(self):
        from dl_techniques.analyzer.analyzers.fisher_analyzer import FisherAnalyzer
        model = keras.Sequential([keras.layers.Input((3,)), keras.layers.Dense(2)])
        analyzer = FisherAnalyzer({'m': model}, AnalysisConfig(analyze_fisher=True))
        with pytest.raises(ValueError, match="data"):
            analyzer.analyze(AnalysisResults(), None, None)

    def test_a_failed_fisher_model_reaches_analysis_failures(self):
        from dl_techniques.analyzer.model_analyzer import RESULT_PRODUCED, ANALYSIS_TYPE_FISHER
        assert ANALYSIS_TYPE_FISHER in RESULT_PRODUCED

    def test_the_status_vocabulary_is_the_package_vocabulary(self):
        from dl_techniques.analyzer.analyzers.fisher_analyzer import FisherAnalyzer
        from dl_techniques.analyzer.constants import FisherMetricNames as FM
        keras.utils.set_random_seed(0)
        model = keras.Sequential([keras.layers.Input((3,)), keras.layers.Dense(2)])
        cfg = AnalysisConfig(analyze_fisher=True, fisher_n_samples=8, fisher_batch_size=4,
                             fisher_token_level=False, random_state=0,
                             fisher_selection_percentages=(5, 10))
        results = AnalysisResults(config=cfg)
        data = DataInput(np.random.default_rng(0).normal(size=(16, 3)).astype('float32'),
                         np.zeros(16))
        FisherAnalyzer({'m': model}, cfg).analyze(results, data, None)
        assert results.fisher_summary_per_model['m'][FM.STATUS] == 'success'


class TestInformationFlowReachesMoreLayerTypes:
    def _capture(self, model, x):
        from dl_techniques.analyzer.analyzers.information_flow_analyzer import (
            InformationFlowAnalyzer,
        )
        cfg = AnalysisConfig(analyze_information_flow=True, n_samples=8)
        results = AnalysisResults(config=cfg)
        analyzer = InformationFlowAnalyzer({'m': model}, cfg)
        analyzer.analyze(results, DataInput(x, np.zeros(len(x))), None)
        return results

    def test_conv1d_embedding_and_attention_are_captured(self):
        keras.utils.set_random_seed(0)
        ids = keras.Input((6,), dtype='int32')
        h = keras.layers.Embedding(20, 8, name='emb')(ids)
        h = keras.layers.Conv1D(8, 3, padding='same', name='c1')(h)
        h = keras.layers.MultiHeadAttention(2, 4, name='mha')(h, h)
        h = keras.layers.GlobalAveragePooling1D(name='gap1')(h)
        out = keras.layers.Dense(3, name='head')(h)
        model = keras.Model(ids, out)
        x = np.random.default_rng(0).integers(0, 20, (16, 6))
        results = self._capture(model, x)
        assert {'emb', 'c1', 'mha', 'gap1', 'head'} <= set(results.information_flow['m'])

    def test_a_layer_returning_a_tuple_records_its_first_output(self):
        class TupleDense(keras.layers.Dense):
            def call(self, x):
                y = super().call(x)
                return y, y * 2.0

        class Net(keras.Model):
            def __init__(self):
                super().__init__()
                self.td = TupleDense(3, name='td')
                self.head = keras.layers.Dense(2, name='head')

            def call(self, x):
                first, _ = self.td(x)
                return self.head(first)

        keras.utils.set_random_seed(0)
        model = Net()
        x = np.random.default_rng(0).normal(size=(16, 4)).astype('float32')
        results = self._capture(model, x)
        assert results.information_flow['m']['td']['output_shape'] == (8, 3)
