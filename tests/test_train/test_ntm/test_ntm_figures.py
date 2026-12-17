"""Tests for the NTM figure suite (``src/train/ntm/ntm_figures.py``).

Everything here runs on a tiny, UNTRAINED model and writes into ``tmp_path``.
A figure's value is that it is written and that its numbers are the model's own,
not that the model is any good, so the assertions are on files, shapes and
hand-computed metrics.

The one defect this module pins is the addressing extractor: ``keras.layers.RNN``
reports only the FINAL state, so the per-timestep weighting an addressing figure
draws has to be recovered by stepping the cell the way the RNN does. A wrong
state index would still return an array of plausible shape, so the assertions
here check the weights are real distributions (rows sum to ~1) and not just the
right rank.
"""

import os

import numpy as np
import pytest

import keras

from train.ntm import ntm_figures
from train.ntm.config import CopyTaskConfig
from train.ntm.data_generators import CopyTaskGenerator, TaskData
from train.ntm.ntm_figures import (
    collect_addressing,
    dead_slots,
    find_ntm_cell,
    fuse_task_input,
    mask_per_timestep_accuracy,
    masked_diagnostics,
    masked_metrics,
    plot_accuracy_by_position,
    plot_accuracy_by_timestep,
    plot_addressing_heatmap,
    plot_copy_predictions,
    plot_length_generalization,
    plot_memory_usage,
    plot_per_task_metrics,
    plot_task_predictions,
    render_final_figures,
    render_multitask_figures,
    state_slice_offsets,
    task_metrics,
    weight_entropy,
)
from train.ntm.train_multitask import (
    CONTINUOUS_TASKS,
    MultitaskNTMConfig,
    build_eval_batches,
    create_multitask_ntm_model,
)

SEQ = 6
VEC = 4
ROWS = 8


def _copy_model(input_dim: int, output_dim: int) -> keras.Model:
    """A tiny untrained copy-task model on a DYNAMIC time axis."""
    from dl_techniques.layers.memory import create_ntm

    inputs = keras.Input(shape=(None, input_dim), name="input_sequence")
    ntm = create_ntm(memory_size=16, memory_dim=8, output_dim=output_dim,
                     controller_dim=16, return_sequences=True)
    outputs = keras.layers.Activation("sigmoid", name="binary_output")(ntm(inputs))
    return keras.Model(inputs, outputs, name="tiny_copy_task_ntm")


@pytest.fixture
def copy_fixture():
    """A tiny real copy-task batch and an untrained model that accepts it."""
    config = CopyTaskConfig(sequence_length=SEQ, vector_size=VEC,
                            num_samples=ROWS, random_seed=0)
    data = CopyTaskGenerator(config).generate()
    model = _copy_model(data.inputs.shape[2], data.targets.shape[2])
    # Build the model (and its cell) before addressing is asked for.
    model.predict(data.inputs[:2], verbose=0)
    return data, model, config


class TestAddressingExtraction:
    """The per-timestep weighting the addressing figures draw."""

    def test_find_ntm_cell_resolves_the_functional_model(self, copy_fixture):
        _, model, _ = copy_fixture
        cell = find_ntm_cell(model)
        assert hasattr(cell, "config")
        assert cell.config.memory_size == 16

    def test_collect_addressing_returns_real_distributions(self, copy_fixture):
        data, model, _ = copy_fixture
        cell = find_ntm_cell(model)

        addressing = collect_addressing(cell, data.inputs[:2])

        read = addressing["read_weights"]
        write = addressing["write_weights"]
        assert read.shape == (1, 2, data.inputs.shape[1], 16)
        assert write.shape == (1, 2, data.inputs.shape[1], 16)
        assert addressing["memory"].shape == (2, 16, 8)

        # A weighting is a distribution over the slots, so each step's mass is ~1.
        np.testing.assert_allclose(read.sum(axis=-1), 1.0, atol=1e-3)
        np.testing.assert_allclose(write.sum(axis=-1), 1.0, atol=1e-3)

    def test_state_offsets_follow_the_documented_order(self, copy_fixture):
        _, model, _ = copy_fixture
        config = find_ntm_cell(model).config
        memory, read, write = state_slice_offsets(config)
        # lstm: two controller states, then memory, then one read vector and one
        # read weight, then the write weight.
        assert memory == 2
        assert read == 4
        assert write == 5

    def test_entropy_is_lower_for_a_sharper_distribution(self):
        sharp = np.zeros((1, 1, 1, 4), dtype=np.float32)
        sharp[..., 0] = 1.0
        flat = np.full((1, 1, 1, 4), 0.25, dtype=np.float32)

        assert weight_entropy(sharp).mean() < weight_entropy(flat).mean()

    def test_dead_slots_finds_the_never_addressed_slot(self):
        weights = np.zeros((1, 1, 1, 4), dtype=np.float32)
        weights[..., 0] = 1.0

        mask = dead_slots(weights)

        assert mask.tolist() == [False, True, True, True]


class TestMaskedMetrics:
    """The masked metrics the figures caption themselves with."""

    def _case(self):
        # 2 rows, 3 steps, 2 features; step 0 supervised, target 1, prediction 0.9.
        predictions = np.full((2, 3, 2), 0.9, dtype=np.float32)
        targets = np.zeros((2, 3, 2), dtype=np.float32)
        targets[:, 0, :] = 1.0
        masks = np.zeros((2, 3), dtype=np.float32)
        masks[:, 0] = 1.0
        return predictions, targets, masks

    def test_masked_metrics_are_hand_computable(self):
        predictions, targets, masks = self._case()

        result = masked_metrics(predictions, targets, masks)

        assert result["bit_accuracy"] == pytest.approx(1.0)
        assert result["sequence_accuracy"] == pytest.approx(1.0)
        assert result["num_evaluated"] == 2

    def test_per_timestep_accuracy_is_nan_off_the_mask(self):
        predictions, targets, masks = self._case()

        per_step = mask_per_timestep_accuracy(predictions, targets, masks)

        assert per_step[0] == pytest.approx(1.0)
        assert np.isnan(per_step[1])

    def test_a_wrong_supervised_bit_lowers_both_metrics(self):
        predictions, targets, masks = self._case()
        predictions[0, 0, 0] = 0.0  # one bit wrong in row 0

        result = masked_metrics(predictions, targets, masks)

        assert result["bit_accuracy"] == pytest.approx(3.0 / 4.0)
        assert result["sequence_accuracy"] == pytest.approx(0.5)


class TestCopyFigures:
    """Each copy-task figure is written, and the suite collects failures."""

    def test_each_single_figure_writes_a_file(self, copy_fixture, tmp_path):
        data, model, _ = copy_fixture
        cell = find_ntm_cell(model)
        window = ntm_figures.mask_region(data.masks)

        written = [
            plot_copy_predictions(model, data, str(tmp_path / "copy_predictions.png"), n_rows=3, n_worst=2),
            plot_accuracy_by_position(model, data, str(tmp_path / "accuracy_by_position.png")),
            plot_accuracy_by_timestep(model, data, str(tmp_path / "accuracy_by_timestep.png")),
            plot_addressing_heatmap(model, data.inputs[:2], str(tmp_path / "addressing.png"),
                                    window=window),
            plot_memory_usage(model, data.inputs[:2], str(tmp_path / "memory_usage.png")),
        ]

        assert cell is not None
        for path in written:
            assert os.path.exists(path), path

    def test_masked_diagnostics_quotes_the_models_own_metrics(self, copy_fixture):
        data, model, _ = copy_fixture

        report = masked_diagnostics(model, data)

        predictions = np.asarray(model.predict(data.inputs, verbose=0))
        expected = masked_metrics(predictions, data.targets, data.masks)
        assert report["bit_accuracy"] == pytest.approx(expected["bit_accuracy"])
        assert report["sequence_accuracy"] == pytest.approx(expected["sequence_accuracy"])
        assert len(report["per_timestep_accuracy"]) == data.inputs.shape[1]
        assert report["num_slots"] == 16
        assert 0 <= report["dead_write_slots"] <= 16

    def test_length_generalization_sweeps_beyond_the_train_length(self, copy_fixture, tmp_path):
        data, model, config = copy_fixture
        generator = CopyTaskGenerator(config)

        path = plot_length_generalization(
            model, generator, SEQ, str(tmp_path / "length.png"),
            lengths=[SEQ, 2 * SEQ], num_samples=4,
        )

        assert os.path.exists(path)

    def test_render_final_figures_writes_the_suite_and_a_diagnostics_block(
            self, copy_fixture, tmp_path):
        data, model, config = copy_fixture

        result = render_final_figures(
            model, data, str(tmp_path), generator=CopyTaskGenerator(config),
            train_length=SEQ, num_length_samples=4,
        )

        names = {os.path.basename(path) for path in result["written"]}
        assert {"copy_predictions.png", "accuracy_by_position.png",
                "accuracy_by_timestep.png", "addressing_heatmap.png",
                "memory_usage.png", "length_generalization.png"} <= names
        assert result["failed"] == {}
        assert "bit_accuracy" in result["diagnostics"]
        assert "output_phase_accuracy" in result["diagnostics"]

    def test_a_raising_figure_is_collected_not_fatal(self, copy_fixture, tmp_path, monkeypatch):
        data, model, config = copy_fixture

        def boom(*args, **kwargs):
            raise RuntimeError("figure blew up")

        monkeypatch.setattr(ntm_figures, "plot_accuracy_by_timestep", boom)

        result = render_final_figures(model, data, str(tmp_path), generator=CopyTaskGenerator(config),
                                      train_length=SEQ, num_length_samples=4)

        assert "accuracy_by_timestep" in result["failed"]
        assert "RuntimeError: figure blew up" == result["failed"]["accuracy_by_timestep"]
        # The rest of the suite still ran.
        assert any(os.path.basename(path) == "copy_predictions.png" for path in result["written"])

    def test_the_length_figure_is_skipped_without_a_generator(self, copy_fixture, tmp_path):
        data, model, _ = copy_fixture

        result = render_final_figures(model, data, str(tmp_path))

        names = {os.path.basename(path) for path in result["written"]}
        assert "length_generalization.png" not in names


class TestMultitaskFigures:
    """The multi-task figures, on a tiny untrained multi-task NTM."""

    @pytest.fixture
    def multitask_fixture(self):
        config = MultitaskNTMConfig(
            memory_size=16, memory_dim=8, controller_dim=16, batch_size=4,
            max_seq_length=20, max_vector_size=10, num_eval_samples=4,
        )
        model = create_multitask_ntm_model(config)
        batches = build_eval_batches(config, 4)
        return config, model, batches

    def test_fuse_task_input_appends_the_one_hot(self):
        sequence = np.zeros((2, 5, 3), dtype=np.float32)

        fused = fuse_task_input(sequence, num_tasks=6, task_id=2)

        assert fused.shape == (2, 5, 9)
        assert np.all(fused[:, :, 3:][..., 2] == 1.0)

    def test_task_metrics_returns_one_value_per_task(self, multitask_fixture):
        config, model, batches = multitask_fixture

        metrics = task_metrics(model, batches, CONTINUOUS_TASKS, config.num_tasks)

        assert set(metrics) == set(config.task_map)
        assert all(np.isfinite(value) for value in metrics.values())

    def test_per_task_metrics_handles_an_empty_result(self, tmp_path):
        path = plot_per_task_metrics({}, CONTINUOUS_TASKS, str(tmp_path / "per_task.png"))
        assert os.path.exists(path)

    def test_render_multitask_figures_writes_the_suite(self, multitask_fixture, tmp_path):
        config, model, batches = multitask_fixture
        metrics = task_metrics(model, batches, CONTINUOUS_TASKS, config.num_tasks)

        result = render_multitask_figures(
            model, metrics, batches, CONTINUOUS_TASKS, config.num_tasks, str(tmp_path),
            viz_task="copy",
        )

        names = {os.path.basename(path) for path in result["written"]}
        assert {"per_task_metrics.png", "task_predictions.png",
                "addressing_heatmap.png", "memory_usage.png"} <= names
        assert result["failed"] == {}
        assert result["diagnostics"]["viz_task"] == "copy"

    def test_a_bad_viz_task_is_recorded_not_fatal(self, multitask_fixture, tmp_path):
        config, model, batches = multitask_fixture
        metrics = task_metrics(model, batches, CONTINUOUS_TASKS, config.num_tasks)

        result = render_multitask_figures(
            model, metrics, batches, CONTINUOUS_TASKS, config.num_tasks, str(tmp_path),
            viz_task="not_a_task",
        )

        assert "addressing_heatmap" in result["failed"]

    def test_task_predictions_writes_a_panel_per_task(self, multitask_fixture, tmp_path):
        config, model, batches = multitask_fixture

        path = plot_task_predictions(model, batches, str(tmp_path / "task_predictions.png"),
                                     config.num_tasks, CONTINUOUS_TASKS)

        assert os.path.exists(path)
