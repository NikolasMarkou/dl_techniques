# dino - DINOv1 self-supervised training

DINO (`dl_techniques.models.vision.dino`; the trainer uses the `dino_v1` family, variants `tiny` and `small`; model README `src/dl_techniques/models/vision/dino/README.md`) trains a Vision Transformer
without labels: a student network predicts the output distribution of a teacher that is an exponential moving average of the student, from different multi-crop views of one image, and the teacher's outputs
are centred and sharpened to prevent collapse. It is trained by the `dino` task of `python -m train` (`src/train/api/tasks/dino.py`) from the run config `src/train/configs/dino/dino_v1_imagenette.yaml`.
The script that lived here was deleted; this directory now holds only this README. The keys of the task are `python -m train dino`; the reference, with the measured gates, is the `dino` section of
`src/train/README.md`.

## The command

```bash
# The config: dino_v1/small on Imagenette, 60 epochs at batch 32, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train dino config=src/train/configs/dino/dino_v1_imagenette.yaml

# The tiny variant, a named run
MPLBACKEND=Agg .venv/bin/python -m train dino config=src/train/configs/dino/dino_v1_imagenette.yaml model=dino_v1/tiny out=results/dino_tiny_imagenette

# Smoke run: one epoch on at most 512 images
MPLBACKEND=Agg .venv/bin/python -m train dino config=src/train/configs/dino/dino_v1_imagenette.yaml debug_args.smoke=true out=results/dino_smoke
```

The config sets `out: auto`, `model: dino_v1/small` (384 wide, 12 blocks, 6 heads) and `data.dataset: imagenette`. Every other value is the recipe's (`src/train/api/dino_models.py`): batch 32, AdamW at 5e-4,
weight decay 0.04, 10 warmup epochs, a global clip of 3.0, cosine decay to 0.01 of the peak, 4 local crops, a teacher temperature held at 0.04, the teacher's EMA warmed up over 1 epoch, a 4,096-wide head, and
96 px crops at patch 16 (a 6 x 6 grid). Four values differ on purpose from the old script's defaults: 60 epochs (old 100), patience 70 (old 30, so early stopping never ends a run of the recipe), a 4,096-wide
head (old 65,536) and a 96 px crop (old 224; every view, the local crops too, is rendered at `transform_args.image_size`). The run is judged by a k-NN probe of the student's features, with a two-part bar
against constant and untrained features (`dino_knn_top1_k20`); a run that misses it exits 1.

## Keys that replace the old flags

Flags the script shared with the other self-supervised scripts: `--dataset` is `data.dataset` (`cifar10`, `imagenette`); `--batch-size`, `--epochs`, `--seed` keep their names; `--validation-split` and
`--max-samples` are `data.validation_split` and `data.max_samples`; `--learning-rate`, `--optimizer`, `--lr-schedule`, `--warmup-epochs`, `--weight-decay` are `optim_args.lr`, `.optimizer`, `.schedule`,
`.warmup_epochs`, `.weight_decay`; `--gradient-clipping` is `optim_args.global_clipnorm`; `--early-stopping-patience` is `checkpoint_args.early_stopping_patience`; `--output-dir` and `--experiment-name` are
`out`; `--gpu` is `devices` or `CUDA_VISIBLE_DEVICES`; `--max-steps` is not offered (`data.max_samples` caps the pool). `--no-augmentation` has no key: the multi-crop augmentation is fixed.

| Old flag (default) | New key | Status |
|---|---|---|
| `--variant` (`small`) | `model=dino_v1/small` or `dino_v1/tiny` | same value; `base`, `large` and `giant` are not offered (no measured margin row) |
| `--global-crop-size`, `--local-crop-size` (`224`) | `transform_args.image_size` | merged: one side for every crop; the config uses 96 |
| `--n-local-crops`, `--patch-size` | `data.n_local_crops`, `data.patch_size` | renamed keys |
| `--dino-out-dim` (`65536`) | `model_args.dino_out_dim` | renamed key; the config uses 4096, at least 2 |
| `--teacher-temp`, `--teacher-temp-final`, `--ema-warmup-epochs` | `model_args.teacher_temp`, `model_args.teacher_temp_final`, `model_args.ema_warmup_epochs` | renamed keys |
| `--student-temp`, `--center-momentum`, `--ema-decay-start`, `--ema-decay-end` | none | refused by name: the measurement record names no value; the task uses 0.1, 0.9, 0.996 and 0.9999 |
| `--ema-warmup-steps` | none | refused: an absolute step count is a constant of one scale; use `model_args.ema_warmup_epochs` |
| `--teacher-temp-warmup-epochs`, `--stateless-augmentation` | none | refused: the task fixes them (30 epochs, stateless augmentation on) |
| `--source-image-size` | none | refused: every crop is decoded at `transform_args.image_size` |
| `--knn-eval-every`, `--knn-bank-batches`, `--knn-query-batches`, `--knn-temperature` | none | refused: the task fixes the probe to every epoch, a bank of 64 batches, up to 32 query batches and the paper's temperature |
| `--random-init-repeats` | none | not carried: the task runs no zero-step control |
| `--smoke` | `debug_args.smoke=true` | another preset: one epoch on at most 512 train samples (the script's was tiny, 96 px, 2 epochs, 5 steps) |

The refusals are `REFUSED` and `SUPPLIED` in `src/train/api/dino_models.py`, each with its reason; any other `model_args` key is refused by name before the run directory is claimed.

## Results and files

Each run writes the run directory of every task (`config.json`, `config_requested.json`, `run.log`, `training_log.csv`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`,
`visualizations/`, `checkpoints/`; `src/train/README.md`, "The run directory"). `best_model.keras` is the whole training model (student, teacher and both heads), chosen on `dino_knn_top1_k20` of a held-out
slice of train; `results_summary.json` carries the two parts of the bar (`bar.part1`, `bar.part2`), the constant-feature baseline and the epoch-zero probe. A `vit` classifier can start from the student with
`init=<the dino run's directory>`; a `dino` run takes no `init` itself. `python -m train predict` and `export` read the run directory.

## History: measured gates of the task

The Phase 4k and 4l gates (Imagenette and CIFAR-10, `tiny` and `small`, 60 epochs) are in `src/train/README.md`, "Measured: the dino gate" and "Measured: the dino gate of Phase 4l". The bar was met by the runs
of the recipe. A `vit` classifier started from the 60-epoch student scored 0.1332 lower in test accuracy than one trained from scratch on average over 3 matched seeds (range -0.1557 to -0.1108): the pair
verdict is LOSES, and it was reported, not tuned. Nothing was measured against the old script's own runs.
