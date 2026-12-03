# xlstm - xLSTM forecasting training

xLSTM (`dl_techniques.models.time_series.xlstm`; variants `tiny`, `small`; model README `src/dl_techniques/models/time_series/xlstm/README.md`) revisits the LSTM with exponential gating and a matrix memory; the forecaster here (`xLSTMForecaster`) gives a point forecast or, when asked, a quantile one. It is trained by the `time_series_forecasting` task of `python -m train` (`src/train/api/tasks/time_series_forecasting.py`) from the run config
`src/train/configs/time_series_forecasting/xlstm.yaml`. The script and the exporter that lived here were deleted; this directory now holds only this README. The keys of the task are
`python -m train time_series_forecasting`; the reference is `src/train/README.md`, the forecasting task.

## The command

```bash
# The config: xlstm/small on the synthetic series bank, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/xlstm.yaml

# A variation, a named run
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/xlstm.yaml model=xlstm/tiny model_args.quantile_levels=[0.1,0.5,0.9] out=results/xlstm_run

# Smoke run
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/xlstm.yaml epochs=1 data.steps_per_epoch=20 out=results/xlstm_smoke
```

The config sets `model: xlstm/small`, `model_args.mlstm_num_heads: 4` (the old script's value; the library's small row has 8, and the key keeps the model the script trained) and the synthetic series bank
(`data.format: builtin`). The small row is embed 128, 4 layers, an mLSTM ratio of 0.5 and dropout 0.1. The recipe: lookback 168, horizon 24, batch 128, 10 epochs of 500 steps, AdamW at 1e-4, a global clip of 1.0, a
one-epoch warmup and a point head. Differences from the old script, on purpose: 10 epochs of 500 steps (old 200 of 1,000) and a one-epoch warmup (old 1,000 steps).

## Keys that replace the old flags

Flags all seven forecasting scripts had: `--experiment_name` and `--result_dir` are `out`; `--seed` is `seed`; `--n_samples` is `data.series_length` (points per synthetic series; the old default was
10,000); `--epochs` and `--batch_size` are `epochs` and `batch_size`; `--steps_per_epoch` is `data.steps_per_epoch`; `--learning_rate`, `--optimizer` and `--gradient_clip_norm` are `optim_args.lr`,
`optim_args.optimizer` and `optim_args.global_clipnorm`; `--no-warmup`, `--warmup_steps` and `--warmup_start_lr` are `optim_args.warmup_epochs` (0 for none; the warmup is counted in epochs now, the old one in steps) and
`optim_args.warmup_start_lr`; `--max_patterns_per_category` is `data.patterns` (a list of generator pattern names; the per-category cap is not a key); `--visualize_every_n_epochs`, `--plot_top_k_patterns`,
`--no-deep-analysis`, `--analysis_frequency` and `--analysis_start_epoch` are `analysis_args.figures`, `analysis_args.model_analysis` and `analysis_args.epoch_analysis_every` (the pattern ranking and the top-k plot
are not keys); `--gpu` is `devices` or `CUDA_VISIBLE_DEVICES`.

| Old flag (default) | New key | Status |
|---|---|---|
| `--input_length` (`168`), `--prediction_length` (`24`) | `data.lookback`, `data.horizon` | renamed keys, same value |
| `--embed_dim` (`128`), `--num_layers` (`4`), `--mlstm_ratio` (`0.5`), `--mlstm_num_heads` (`4`), `--dropout_rate` (`0.1`) | `model_args.<the same name>` | renamed, same value (the config sets 4 heads) |
| `--use_quantile_head` | `model_args.quantile_levels=[...]` | a list of levels gives the quantile head, for one channel only; `model_args.use_quantile_head` is refused |
| `--multistep_loss`, `--multistep_h` | none | not offered: `loss_args.name` takes `mae`, `mse` or `mase` only |
| `--no-onnx`, `--onnx_opset_version` | none | not carried: `python -m train export` writes the formats |

## Results and files

A run writes the run directory of every task (`config.json`, `config_requested.json`, `run.log`, `training_log.csv`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`; `src/train/README.md`,
"The run directory") plus `visualizations/forecast_test.png` and `visualizations/epoch_NNN_forecast.png` (the first six fixed selection windows, drawn on the dashboard's cadence). The best epoch is the lowest
`val_mae` on fixed selection windows and the last slice of every series is scored once after training. The bar is the smallest of the naive-last forecast, the seasonal-naive forecast and the untrained model, all on the selection windows; a run whose best `val_mae` is not below it exits 1.
`python -m train predict model=<run dir> data=<csv, .npy or .npz> out=forecast.json` forecasts from a file; `python -m train export model=<run dir> out=<path> format=<keras|saved_model|tflite|onnx>` replaces the
old per-model exporter and writes a file that takes raw windows `(batch, lookback, channels)` and returns the forecast in the series' own units (`src/train/README.md`, the forecasting task).
To train on a csv instead of the synthetic bank, give `data.format=csv data.path=<file>` (`python -m train time_series_forecasting` lists the data keys).
