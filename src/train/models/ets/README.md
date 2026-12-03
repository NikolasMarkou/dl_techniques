# ets - exponential smoothing (ETS) forecasting training

ETS (`dl_techniques.models.time_series.ets`; variants `ANN`, `AAN`, `AAA`; model README `src/dl_techniques/models/time_series/ets/README.md`) is an additive single-source-of-error exponential-smoothing model with trainable smoothing parameters, in `ANN` (local level), `AAN` (local trend) and `AAA` (additive seasonal) form. It has a handful of scalar parameters. It is trained by the `time_series_forecasting` task of `python -m train` (`src/train/api/tasks/time_series_forecasting.py`) from the run config
`src/train/configs/time_series_forecasting/ets.yaml`. The script and the exporter that lived here were deleted; this directory now holds only this README. The keys of the task are
`python -m train time_series_forecasting`; the reference is `src/train/README.md`, the forecasting task.

## The command

```bash
# The config: ets/ANN on the synthetic series bank, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/ets.yaml

# A variation, a named run
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/ets.yaml model=ets/AAA model_args.seasonal_period=24 out=results/ets_run

# Smoke run
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/ets.yaml epochs=1 data.steps_per_epoch=20 out=results/ets_smoke
```

The config sets `model: ets/ANN` (level only) and the synthetic series bank (`data.format: builtin`). The recipe: lookback 168, horizon 24, AdamW at 5e-2 (the old value, kept because one scalar parameter does not move at
1e-4), batch 128, a global clip of 1.0, the library's alpha 0.3. Differences from the old script, on purpose: 10 epochs of 500 steps (old 50 of 100) and no warmup (old 1,000 steps, kept off at this rate).
`jit_compile=true` is refused for `ets`: XLA cannot take its gradient.

## Keys that replace the old flags

Flags all seven forecasting scripts had: `--experiment_name` and `--result_dir` are `out`; `--seed` is `seed`; `--n_samples` is `data.series_length` (points per synthetic series; the old default was
10,000); `--epochs` and `--batch_size` are `epochs` and `batch_size`; `--steps_per_epoch` is `data.steps_per_epoch`; `--learning_rate`, `--optimizer` and `--gradient_clip_norm` are `optim_args.lr`,
`optim_args.optimizer` and `optim_args.global_clipnorm`; `--no-warmup`, `--warmup_steps` and `--warmup_start_lr` are `optim_args.warmup_epochs` (0 for none; the warmup is counted in epochs now, the old one in steps) and
`optim_args.warmup_start_lr`; `--max_patterns_per_category` is `data.patterns` (a list of generator pattern names; the per-category cap is not a key); `--visualize_every_n_epochs`, `--plot_top_k_patterns`,
`--no-deep-analysis`, `--analysis_frequency` and `--analysis_start_epoch` are `analysis_args.figures`, `analysis_args.model_analysis` and `analysis_args.epoch_analysis_every` (the pattern ranking and the top-k plot
are not keys); `--gpu` is `devices` or `CUDA_VISIBLE_DEVICES`.

| Old flag (default) | New key | Status |
|---|---|---|
| `--variant` (`ANN`) | `model=ets/<variant>` (`ANN`, `AAN`, `AAA`) | renamed, same value |
| `--input_length` (`168`), `--prediction_length` (`24`) | `data.lookback`, `data.horizon` | renamed keys, same value |
| `--seasonal_period`, `--alpha_init` (`0.3`), `--beta_init` (`0.1`), `--gamma_init` (`0.1`) | `model_args.<the same name>` | renamed, same value |
| `--multistep_loss`, `--multistep_h` | none | not offered: `loss_args.name` takes `mae`, `mse` or `mase` only |
| `--no-normalize` | none | not a key: every window is standardized by its own context in the data layer, once |
| `--track_per_horizon` | none | not carried |
| `--no-onnx`, `--onnx_opset_version` | none | not carried: `python -m train export` writes the formats |

## Results and files

A run writes the run directory of every task (`config.json`, `config_requested.json`, `run.log`, `training_log.csv`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`; `src/train/README.md`,
"The run directory") plus `visualizations/forecast_test.png` and `visualizations/epoch_NNN_forecast.png` (the first six fixed selection windows, drawn on the dashboard's cadence). The best epoch is the lowest
`val_mae` on fixed selection windows and the last slice of every series is scored once after training. The bar is the smallest of the naive-last forecast, the seasonal-naive forecast and the untrained model, all on the selection windows; a run whose best `val_mae` is not below it exits 1.
`python -m train predict model=<run dir> data=<csv, .npy or .npz> out=forecast.json` forecasts from a file; `python -m train export model=<run dir> out=<path> format=<keras|saved_model|tflite|onnx>` replaces the
old per-model exporter and writes a file that takes raw windows `(batch, lookback, channels)` and returns the forecast in the series' own units (`src/train/README.md`, the forecasting task).
To train on a csv instead of the synthetic bank, give `data.format=csv data.path=<file>` (`python -m train time_series_forecasting` lists the data keys).
