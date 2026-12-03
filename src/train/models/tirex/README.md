# tirex - TiRex forecasting training

TiRex (`dl_techniques.models.time_series.tirex`; variants `tiny`, `small`, `medium`, `large`; model README `src/dl_techniques/models/time_series/tirex/README.md`) is a TiRex-inspired probabilistic forecaster whose encoder layers can be an LSTM, a Transformer or a fused hybrid; it forecasts a set of quantiles, and the trainer trains the core model. It is trained by the `time_series_forecasting` task of `python -m train` (`src/train/api/tasks/time_series_forecasting.py`) from the run config
`src/train/configs/time_series_forecasting/tirex.yaml`. The script and the exporter that lived here were deleted; this directory now holds only this README. The keys of the task are
`python -m train time_series_forecasting`; the reference is `src/train/README.md`, the forecasting task.

## The command

```bash
# The config: tirex/small on the synthetic series bank, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/tirex.yaml

# A variation, a named run
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/tirex.yaml model=tirex/medium data.horizon=48 out=results/tirex_run

# Smoke run
MPLBACKEND=Agg .venv/bin/python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/tirex.yaml model=tirex/tiny epochs=1 data.steps_per_epoch=20 out=results/tirex_smoke
```

The config sets `model: tirex/small`, `model_args.patch_size: 4` (the old script's value; the library's small row has 12, and the key keeps the model the script trained; 168 divides by 4) and the synthetic series
bank (`data.format: builtin`). The recipe: lookback 168, horizon 24, nine quantile levels, batch 128, 10 epochs of 500 steps, AdamW at 1e-4, a global clip of 1.0 and a one-epoch warmup. Differences from the old
script, on purpose: lookback 168 (old 256), 10 epochs of 500 steps (old 200 of 1,000) and a one-epoch warmup (old 1,000 steps).

## Keys that replace the old flags

Flags all seven forecasting scripts had: `--experiment_name` and `--result_dir` are `out`; `--seed` is `seed`; `--n_samples` is `data.series_length` (points per synthetic series; the old default was
10,000); `--epochs` and `--batch_size` are `epochs` and `batch_size`; `--steps_per_epoch` is `data.steps_per_epoch`; `--learning_rate`, `--optimizer` and `--gradient_clip_norm` are `optim_args.lr`,
`optim_args.optimizer` and `optim_args.global_clipnorm`; `--no-warmup`, `--warmup_steps` and `--warmup_start_lr` are `optim_args.warmup_epochs` (0 for none; the warmup is counted in epochs now, the old one in steps) and
`optim_args.warmup_start_lr`; `--max_patterns_per_category` is `data.patterns` (a list of generator pattern names; the per-category cap is not a key); `--visualize_every_n_epochs`, `--plot_top_k_patterns`,
`--no-deep-analysis`, `--analysis_frequency` and `--analysis_start_epoch` are `analysis_args.figures`, `analysis_args.model_analysis` and `analysis_args.epoch_analysis_every` (the pattern ranking and the top-k plot
are not keys); `--gpu` is `devices` or `CUDA_VISIBLE_DEVICES`.

| Old flag (default) | New key | Status |
|---|---|---|
| `--variant` (`small`) | `model=tirex/<variant>` (`tiny`, `small`, `medium`, `large`) | renamed, same value |
| `--input_length` (`256`), `--prediction_length` (`24`) | `data.lookback`, `data.horizon` | renamed keys; the config uses 168 for the lookback |
| `--patch_size` (`4`) | `model_args.patch_size` | renamed key, same value (set in the config) |
| `--model_type` (`core`) | none | not carried: the task trains the `core` model; `extended` is refused |
| `--no-onnx`, `--onnx_opset_version` | none | not carried: `python -m train export` writes the formats |

## Results and files

A run writes the run directory of every task (`config.json`, `config_requested.json`, `run.log`, `training_log.csv`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`; `src/train/README.md`,
"The run directory") plus `visualizations/forecast_test.png` and `visualizations/epoch_NNN_forecast.png` (the first six fixed selection windows, drawn on the dashboard's cadence). The best epoch is the lowest
`val_mae` on fixed selection windows and the last slice of every series is scored once after training. The bar is the smallest of the naive-last forecast, the seasonal-naive forecast and the untrained model, all on the selection windows; a run whose best `val_mae` is not below it exits 1.
`python -m train predict model=<run dir> data=<csv, .npy or .npz> out=forecast.json` forecasts from a file; `python -m train export model=<run dir> out=<path> format=<keras|saved_model|tflite|onnx>` replaces the
old per-model exporter and writes a file that takes raw windows `(batch, lookback, channels)` and returns the forecast in the series' own units (`src/train/README.md`, the forecasting task).
To train on a csv instead of the synthetic bank, give `data.format=csv data.path=<file>` (`python -m train time_series_forecasting` lists the data keys).
