# convunext - ConvUNext semantic-segmentation training (Oxford-IIIT Pet, 3 classes)

Trains `create_convunext` (`use_bias=True`, `output_channels=3`, a linear head that emits logits)
as a per-pixel classifier on Oxford-IIIT Pet: pet / background / border. It is trained by the
`image_segmentation` task of `python -m train` (`src/train/api/tasks/image_segmentation.py`) from the run config
`src/train/configs/image_segmentation/convunext_oxford_pet.yaml`. This directory holds only this README: the script
`train_convunext_segmentation.py`, its orchestrator `common.py` and the package file were deleted in plan 0cf2bb0d (the figures and the grid callback moved to
`src/train/common/segmentation_viz.py` in the same plan). The sections below are the key table that replaces the old flags,
what the front door does not offer and why, the data, and the measured runs of the deleted script, kept as history.

## How it relates to its neighbours

- **`src/train/models/convnext/` (the classifier).** A separate trainer of the same ConvNeXt family. The segmentation task shares the
  run-directory contract, the callbacks and the summary helpers with every other task of `python -m train` through
  `src/train/common/`, and does not reuse the classification figures, which read probabilities per image.
- **`src/train/bfunet/` (the denoiser).** The bias-free ConvUNeXt DENOISER (`use_bias=False`,
  noisy image in, clean image out) is trained by `src/train/bfunet/train_convunext_denoiser.py`
  and stays there; it shares a `common.py` with the unet and bfcnn denoisers, which is why it
  was not moved. The segmentation arm here is the biased arm of the same model.
- **The model** is `src/dl_techniques/models/vision/convunext/model.py`; its README is next to it.
- **The task** is documented once, in `src/train/README.md` ("`image_segmentation`": data, recipes, losses, the figures, the success bar).

## Quick start

Repo root, `.venv` active, GPU chosen with `CUDA_VISIBLE_DEVICES` (see "GPU selection"). The
dataset is read from the local TFDS cache and never downloaded; set `TFDS_DATA_DIR` to the
directory that holds `oxford_iiit_pet/4.0.0` if it is not your default.

```bash
# The defaults: variant tiny, 128 px, 30 epochs, batch 16, whole train split, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train image_segmentation config=src/train/configs/image_segmentation/convunext_oxford_pet.yaml

# A named short run: 2 epochs on 1600 train images
MPLBACKEND=Agg .venv/bin/python -m train image_segmentation config=src/train/configs/image_segmentation/convunext_oxford_pet.yaml epochs=2 data.max_samples=1600 out=results/my_segmentation_run

# Smoke run: 64 train images at 64 px, 2 epochs
MPLBACKEND=Agg .venv/bin/python -m train image_segmentation config=src/train/configs/image_segmentation/convunext_oxford_pet.yaml transform_args.image_size=64 epochs=2 data.max_samples=64 batch_size=8 out=results/convunext_seg_smoke

# The keys of the task, their types and defaults
MPLBACKEND=Agg .venv/bin/python -m train image_segmentation
```

The config holds `out: auto` (a new directory per run), `model: convunext/tiny` and `data.dataset: oxford_pet`; every other value is the
recipe's (`train/api/recipes.py`), and a key on the command line wins over the file. A reused `out` is refused before anything is
written; `python -m train image_segmentation` with no keys prints the key list and allocates no GPU and no directory. The same config
as JSON works too (JSON is a subset of YAML; see "Run configs" in `src/train/README.md`).

## Keys that replace the old flags

The old script took 18 flags. Each is a key of the task now, or is not offered (next section).

| Old flag (default) | New key (default now) | Note |
|---|---|---|
| `--variant` (`tiny`) | `model=convunext/<variant>` (`convunext/tiny`) | `tiny`, `small`, `base`, `large`, `xlarge` (the keys of `CONVUNEXT_CONFIGS`) |
| `--image-size` (`128`) | `transform_args.image_size` (`128`) | one int or `[height, width]`; each side a multiple of `2 ** depth` of the variant (tiny and small 8, base and large 16, xlarge 32), refused before the run otherwise |
| `--validation-split` (`0.1`) | `data.validation_split` (null, the loader's `0.1`) | the fraction of the TRAIN split held out, seeded, to select the best epoch; strictly inside (0, 1) |
| `--max-samples` (none) | `data.max_samples` (null) | caps the train pool (fit and selection together); the test split is never capped |
| `--epochs` (`30`) | `epochs` (`30`) | the cosine spans this many |
| `--batch-size` (`16`) | `batch_size` (`16`) | the fit split must hold at least one batch |
| `--learning-rate` (`0.001`) | `optim_args.lr` (`0.001`) | peak learning rate |
| `--weight-decay` (`0.0001`) | `optim_args.weight_decay` (`0.0001`) | decoupled AdamW decay |
| `--warmup-epochs` (`0`) | `optim_args.warmup_epochs` (`0`) | linear warmup before the cosine |
| `--patience` (`10`) | `checkpoint_args.early_stopping_patience` (`10`) | on the watched metric |
| `--monitor` (`val_loss`) | `metric_args.watch_metric` (**`val_miou`**, a maximum) | the default changed on purpose (next section); `metric_args.watch_metric=val_loss` is the old default, `val_accuracy` is the third choice |
| `--seed` (`42`) | `seed` (`42`) | weights, shuffling, augmentation and the split |
| `--model-analysis` / `--no-model-analysis` (on) | `analysis_args.model_analysis` (`true`) | the end-of-run ModelAnalyzer into `model_analysis/` |
| `--output-dir`, `--experiment-name` | `out` (`auto` in the config) | a path, or `auto` for a new name under `results/`; a name that already holds a run is refused |
| `--gpu` | `devices` (all visible), or `CUDA_VISIBLE_DEVICES` | counts within an exported `CUDA_VISIBLE_DEVICES` |
| not a flag: AdamW, `clipnorm=1.0`, cosine to 1%, flip, plain cross-entropy | `optim_args.optimizer`, `optim_args.clipnorm`, `optim_args.schedule` and `optim_args.min_lr_ratio`, `transform_args.augment`, `loss_args.name` | the recipe's values are the old script's; the keys are new, and `loss_args.name` also offers `dice`, `ce_dice` and `focal` |
| `--viz-freq` (`1`), `--viz-samples` (`4`) | none | see below |

## What the front door does not offer, and what differs

- **`--viz-freq` and `--viz-samples` are not keys.** The per-epoch grid is four fixed pairs after every epoch (`GRID_SAMPLES = 4`,
  `GRID_EVERY = 1` in `api/tasks/image_segmentation.py`, the old defaults), plus the untrained model as `epoch_000`. A cadence key
  would be a knob nobody measured; the generic curves and the dashboard already follow the run.
- **The grid shows TEST pairs, the old grid showed validation images.** `val_miou` is scored on the selection split; the grid
  and the end-of-run figures draw the first test pairs, and the title of the grid says so ("the pairs shown are test pairs").
- **The monitor is `val_miou`.** Keras' `val_loss` is a mean of per-batch valid-pixel means weighted by images, not the pooled pixel
  cross-entropy, and three seeds of the old default recipe showed the final weights beating the `val_loss` checkpoint (Loops 3 to 5
  below, the `val_miou` peak 6 to 9 epochs after the `val_loss` best). The success verdict is `val_miou` as well, so the epoch kept and the
  number judged are one metric. This is the one value of the config that differs from the script's default (`src/train/README.md`,
  "Recipes" of the segmentation task).
- **The run directory and the summary are the task's, not the old script's.** One shared layout for every task (`task.json`,
  `config.json`, `config_requested.json`, `run.log`, `training_log.csv`, `best_model.keras`, `final_model.keras`,
  `results_summary.json`, `visualizations/`, `model_analysis/`, `checkpoints/`); the summary keys of a segmentation run are listed in
  `src/train/README.md`. `trivial_baseline` is `majority_class_baseline`, the absence of `best_vs_final_predictions.png` is stated under
  `visualizations.not_drawn`, and the figure `per_class_metrics.png` is `per_class_scores.png`. Nothing in the tree reads the old summary.
- **Deep supervision and a softmax head were never offered** and still are not: the model is built with
  `use_bias=True`, `final_activation=linear` and `output_channels=3` by the adapter, and `model_args` may not set them (refused by key).
- **Resume and export are new**: `resume_interrupted=true` continues a killed run, `python -m train predict` and `export` read the run
  directory (`src/train/README.md`). The old script had neither.

## Data

- **Oxford-IIIT Pet 4.x** from the local TFDS cache (version 4.0.0 only); the task never downloads. 3680 train and 3669 test images. If the cache
  is missing or the wrong version, the run is refused before the run directory is claimed, with a message naming `TFDS_DATA_DIR`.
- **3 classes**: TFDS mask values 1, 2, 3 minus 1 give 0 `pet`, 1 `background`, 2 `border`. There is no void label.
- **Resize** to `transform_args.image_size` squares: images bilinear with antialiasing (rounded to a byte), masks nearest neighbour (no
  invented class value), stored as uint8 arrays in memory and scaled to [0, 1] in the pipeline.
- **Split**: a seeded slice of the TRAIN split is the selection set (drives early stopping and checkpoint selection); the rest is the fit
  split. The TEST split is read only after `fit` and selects nothing. `data.max_samples` caps the train pool only, so test numbers
  are comparable across runs.
- The horizontal flip is a STATELESS draw, a function of the loader's seed and the element's seed pair, applied to the image and the mask
  together, so the batches of every epoch are reproducible from `seed` whatever order the parallel map workers run in. The old script
  needed that fix too: a stateful `tf.random.uniform` in its map assigned the flips in worker-scheduling order and changed the batches
  between two same-seed runs (measured on the old script: at least 39 of 90 batches differed between two builds of its old pipeline).
  Files of images and masks, and a CSV, are other data sources of the same task (`src/train/README.md`).

## What mIoU means here

`mIoU` is the mean over classes of `TP / (true + predicted - TP)` computed from a pixel
confusion matrix; a class with no true and no predicted pixel has no IoU and is left out of the
mean (the `keras.metrics.MeanIoU` convention). Read a mIoU next to `majority_class_baseline`: the mIoU of predicting the majority class
of the selection split for every pixel (its pixel accuracy is that class's share of pixels, its mIoU that share divided by 3). A segmenter that
does not beat it, or that predicts one class, has learned nothing about the image, and the run's success bar is that baseline (or
`metric_args.success_threshold`). `accuracy` is pixel accuracy and is dominated by the large classes; per-class IoU (and the `border`
class in particular, a thin band) is the honest view.

## GPU selection

`CUDA_VISIBLE_DEVICES` exported in the shell is the supported control. `devices=N` also works and counts within it: with
`CUDA_VISIBLE_DEVICES=1`, `devices=0` runs on physical GPU 1. `run.log` names the devices the run saw.

## What a run writes, besides the shared run directory

`visualizations/` (with `analysis_args.figures` true and a test split): `training_dashboard.png`, the generic curves (`curves_*.png`),
`epoch_000_seg_grid.png` (the UNTRAINED model) and `epoch_NNN_seg_grid.png` after every epoch (image | ground truth | prediction, one palette
with a legend, each prediction title carrying that row's pixel accuracy, the figure title the selection mIoU), and at the end, for the
best weights, `predictions_best.png`, `miou_curve.png`, `per_class_scores.png`, `confusion_matrix.png` (pixel counts and row-normalized
recall over the whole test split) and `segmentation_report.json` (the same per-class numbers plus the confusion, strict JSON with null where
undefined), and `best_vs_final_predictions.png` (image | ground truth | best weights | last-epoch weights) when the best epoch is not the last
(`visualizations.not_drawn` says why it is missing otherwise). `model_analysis/` holds the weights and spectral analyses only (the stock
calibration, information-flow and training-dynamics analyses read per-image probabilities). Every figure is fail-soft: one that raises is
recorded under `visualizations.failed` and the run goes on. The summary keys are listed in `src/train/README.md`.

## Tests

```bash
# the task: recipes against the old script's frozen defaults, data, refusals, the run
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_image_segmentation_task.py -q
# the figures (confusion matrix, best versus final) and the grid callback
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_segmentation_figures.py tests/test_train/test_common_segmentation_viz.py -q
# the config command reaches the run claim
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_the_readme_commands_run_to_the_claim.py -q
# the model's minimum image size
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_models/test_convunext/test_model.py -q -k min_image_size
```

`test_the_convunext_recipe_is_the_legacy_trainers_defaults_but_for_the_monitor` compares the recipe with the old script's `SegTrainingConfig`
defaults, frozen as literals with their lines and the file's sha256 at the base of plan 0cf2bb0d.

## Measured runs (history of a deleted trainer)

**These runs were made with the ConvUNext segmentation script that plan 0cf2bb0d replaced by the run config above** (the module `train.convunext.train_convunext_segmentation` and its orchestrator, both deleted, plan 0cf2bb0d). They are records of finished runs, kept as history: the flags in them are the old script's (the table above maps each to its key), the file names are its run directory's, and no code in the tree reproduces its summary. The plan's own parity measurement of the api against it is in `src/train/README.md`.

**Loops 1 to 4 below were measured on the old ConvNeXt V2 block and on GPU 1 (RTX 4070); "Loop 5" re-measures them on the corrected block.**
Until plan 98b866fb step 10c (D-036) the V2 block that `create_convunext` builds by default started a layer scale at 1e-4 (the
model passes that value), clipped it to `[1e-6, 1.0]`, added an L2 of `1e-5` to it, and started its GRN `gamma` at ones; the paper and the reference
code have no layer scale and start GRN at zero. The numbers in Loops 1 to 4 are kept as the record of those runs and of what each audit
found, not as the current behaviour of the recipe. The headline of every loop is repeated on the corrected block in Loop 5, on GPU 0 (RTX 4090), and where
the two disagree Loop 5 is the number.

### Loop 1 (before the loop-2 fixes)

Two runs, audited in plan step 5 (`plans/plan-2026-09-19T224205-49c8bf80/findings/audit-loop-1-seg.md`),
run names `convunext_audit_seg_l1` and `convunext_audit_seg_l1_rerun` (both under `results/`, which
is untracked). Command (only the name differs), on GPU 1 (RTX 4070), commit `2c9050f57`.

The flags were `--variant tiny --image-size 128 --epochs 2 --batch-size 16 --max-samples 1600 --viz-freq 1`, with `--experiment-name convunext_audit_seg_l1` (and `..._l1_rerun`).

1440 fit images, 160 validation images, the full 3669-image test split, 90 steps per epoch, seed
42, every other flag at its default. Both runs exited 0 with `status: "ok"`. These are two epochs:
the schedule spanned 180 steps and the validation loss was still falling, so they show the wiring
works, not what the recipe reaches.

| Test split, best weights (= final, epoch 2) | `..._l1` | `..._l1_rerun` | Majority-class baseline |
|---|---|---|---|
| mIoU | 0.4296 | 0.4272 | 0.1924 |
| pixel accuracy | 0.7280 | 0.7262 | 0.5772 |
| IoU pet / background / border | 0.4898 / 0.7021 / 0.0970 | 0.4910 / 0.7007 / 0.0899 | 0 / 0.5772 / 0 |
| val mIoU, epoch 1 then 2 | 0.3901, 0.4284 | 0.3896, 0.4269 | |
| val loss, epoch 1 then 2 | 0.7113, 0.6530 | 0.7179, 0.6565 | |
| `epoch_times` (s) | 83.30, 9.59 | 84.60, 9.64 | |
| `fit_wall_seconds` | 95.84 | 97.28 | |

Test mIoU is 2.2 times the baseline in both runs and all three classes are predicted, but `border`
(a thin band, 11 to 12 percent of the pixels) is barely learned: IoU about 0.09 to 0.10, recall
0.11. A numpy recompute of the confusion matrix from the saved `best_model.keras` equalled the
summary's exactly. Wall clock: the first epoch is 74 s of graph build (steady epoch 9.6 s);
`test_eval_seconds` was 59.3 and 58.5 s and the analyzer 16.6 and 17.9 s. The test evaluation
figure predates the `final_reused_best` change, which scores the split once when the best epoch is
the last one (it was scored twice in these runs although both blocks were identical).

Difference between these two same-seed runs (n = 2, measured BEFORE the stateless-flip fix, so
it is not a noise floor of the current code): 0.0024 in test mIoU, 0.0018 in pixel accuracy,
0.0028 in test loss, 0.0071 in `border` IoU. The loop-2 measurement below replaces it as the
reference: the spread between SEEDS is 0.0174, 7.3 times larger.

A separate measurement on `jit_compile` (tiny, 128 px, batch 16, 20 steps on synthetic batches, GPU 1,
one process per row; a probe script, not a run directory):

| | first step | steady step |
|---|---|---|
| default (XLA) | 73.4 s, 73.5 s, 73.3 s | 0.086 s |
| `jit_compile=False` | 51.3 s, 51.5 s | 0.287 s |

Turning XLA off saves about 22 s of build and costs about 0.2 s per step, so it breaks even near
110 steps (a little over one epoch at 90 steps) and loses beyond; the default is unchanged.

### Loop 2 (the fixed code of iteration 1, then the loop-2 fixes)

Every number below was read from the named run's `results_summary.json` or `training_log.csv`
when this section was written; the run directories are under `results/` (untracked). Audit note:
`plans/plan-2026-09-19T224205-49c8bf80/findings/audit-loop-2.md`. Same command as loop 1 (tiny,
128 px, 2 epochs, batch 16, `--max-samples 1600`, `--viz-freq 1`), GPU 1, one job at a time,
1440 fit / 160 validation images, the full 3669-image test split. All exited 0 with
`status: "ok"`, `best_epoch == epochs_run == 2`, `final_reused_best: true`.

| Run (test split, best weights) | Seed | mIoU | Pixel acc. | IoU pet / background / border | `epoch_times` (s) | `fit_wall_seconds` | `test_eval_seconds` |
|---|---|---|---|---|---|---|---|
| `convunext_audit_seg_l2` | 42 | 0.4281 | 0.7277 | 0.4947 / 0.7027 / 0.0870 | 81.82, 9.77 | 94.90 | 34.09 |
| `convunext_audit_seg_l2_s1` | 1 | 0.4392 | 0.7304 | 0.4959 / 0.7044 / 0.1174 | 84.27, 9.56 | 97.10 | 33.74 |
| `convunext_audit_seg_l2_s2` | 2 | 0.4455 | 0.7339 | 0.5072 / 0.7071 / 0.1222 | 82.34, 9.82 | 95.38 | 34.06 |

**Seed spread, not a same-seed floor.** Across the three seeds test mIoU spans 0.0174 (0.4281 to
0.4455; sample standard deviation 0.0088), `border` IoU 0.035 (0.0870 to 0.1222). A seed changes the
initial weights AND the validation split, so this is the spread of the recipe over seeds; it is not
the run-to-run variation of one seed. At this 2-epoch recipe a difference between two
configurations below about 0.02 mIoU on one seed is not attributable. The trivial baseline is 0.1924
in all three (a majority-class predictor).

**Same seed, fixed code (`convunext_audit_seg_l2_fix`, seed 42, commit `1fb374e81`).** Test mIoU
0.42811 against 0.42812 in `..._l2` (1.7e-5 apart), per-class IoU identical to four decimals,
test loss 0.66023 against 0.66021. `test_eval_seconds` 34.09 to 26.18: the test split is scored in
ONE prediction pass now. The two runs differ in the evaluation code as well as in the run, so this
pair says the same-seed difference is far below the seed spread, not that two runs are bit-identical
(the GPU kernel non-determinism in "Open items" is unchanged). `visualizations.seconds` 1.29 to 3.40
because the per-epoch grid seconds are now counted, and `best_vs_final_predictions.png` is absent
(`visualizations.skipped` names it) since the best epoch is the last; `analyzer.removed` is
`["summary_dashboard.png"]` and that file is gone from `model_analysis/`.

**The 10-epoch probe (`convunext_probe_seg_l2_10ep`).** Seed 42, whole train split (3312 fit / 368
validation images, 207 steps per epoch), every other flag at its default:

The flags were `--variant tiny --image-size 128 --epochs 10 --batch-size 16 --experiment-name convunext_probe_seg_l2_10ep`.

Test mIoU 0.6579 (pixel accuracy 0.8611, loss 0.3584), per-class IoU pet / background / border
0.7446 / 0.8519 / 0.3771, 3.4 times the trivial baseline. `fit_wall_seconds` 291.3, the whole
process 371.6 s (measured around the process, not stored in the run directory); epoch 1 93.39 s,
epochs 2 to 10 about 20.5 to 21.6 s. Verdicts, on rules written before the run:

| Question | Rule | Measured | Verdict |
|---|---|---|---|
| Is `border` stuck? | test border IoU below 0.20 | 0.3771 (recall 0.462, precision 0.672) | No: above even the 0.35 upper edge of "lagging"; no class weight or Dice term is indicated |
| Does the LR anneal? | `lr_last_step` at most 2e-5 and CSV `lr` falls every epoch | `lr_last_step` 1.0001e-05, ten strictly falling CSV values | Yes |
| Is mIoU still rising? | `val_miou` at epoch 10 exceeds the value at epoch 5 by 0.01 | 0.6480 against 0.5930 (+0.0550) | Yes by the rule, but flat at the end: `val_miou` 0.6487 at epoch 9, 0.6480 at epoch 10 (0.6056 at epoch 6) |

`val_miou` by epoch: 0.4113, 0.4881, 0.5367, 0.5810, 0.5930, 0.6056, 0.6251, 0.6432, 0.6487,
0.6480. The 10-epoch cosine has run its course; whether the 30-epoch default ends above 0.648 is not
measured (only 10 epochs, one seed). The predicted `border` share is still below the true 12.3
percent (8.5 percent), so `border` is under-predicted by a third, not collapsed as in the 2-epoch
runs (2.6 to 3.4 percent).

Wall clock: `run.log` timestamps put the `final_model.keras` save plus `validate_model_loading` at
11.7 s in `..._l2` (12.8 s in loop 1); `analyzer.seconds` 9.5, 13.3, 9.5 in the three seeds and
18.7 in `..._fix`.

### Loop 3 (same-seed floor, the default 30-epoch recipe)

Every number below was read from the named run's `results_summary.json` or `training_log.csv`
when this section was written; the run directories are under `results/` (untracked). Audit note:
`plans/plan-2026-09-19T224205-49c8bf80/findings/audit-loop-3.md`. GPU 1, one job at a time.

**The same-seed floor.** Three runs of the loop-2 command at seed 42 on the fixed code
(`convunext_audit_seg_l3`, `_rep1`, `_rep2`; tiny, 128 px, 2 epochs, batch 16, `--max-samples 1600`,
`--viz-freq 1`):

| Run | Test mIoU (best weights) | IoU pet / background / border | Test loss | `epoch_times` (s) | `fit_wall_seconds` | `test_eval_seconds` |
|---|---|---|---|---|---|---|
| `convunext_audit_seg_l3` | 0.428110 | 0.494694 / 0.702653 / 0.086982 | 0.660235 | 83.11, 9.71 | 96.29 | 25.28 |
| `convunext_audit_seg_l3_rep1` | 0.428109 | 0.494705 / 0.702655 / 0.086967 | 0.660236 | 84.44, 9.55 | 97.44 | 25.48 |
| `convunext_audit_seg_l3_rep2` | 0.428123 | 0.494720 / 0.702670 / 0.086979 | 0.660208 | 84.22, 9.48 | 97.21 | 26.12 |

The test mIoU range is 0.000014, and 0.000017 over the five seed-42 runs of the fixed code
(`convunext_audit_seg_l2` 0.428124, `convunext_audit_seg_l2_fix` 0.428107 and the three above; three
code states). That is about a thousandth of the loop-2 seed spread (0.0174, n = 3): the spread in "Loop 2" is a
seed effect (a seed changes the initial weights and the fit/validation split), not run-to-run noise.
The same-seed floor is the GPU kernel non-determinism of "Open items" (weights differ at the 1e-6 level
after 20 steps, measured in iteration 1; test mIoU differs by about 1e-5 after 180 steps (2 epochs of 90), measured here); before the stateless flip of iteration 1 the same pair differed by
0.0024. So a change of about 1e-4 mIoU on a fixed seed and split is attributable in a 2-epoch run,
unless the change alters how the random number generators are consumed (an added layer, a different
initialiser draw order), which makes it a different-seed comparison.

**The default recipe, once (`convunext_probe_seg_l3_default`).** Seed 42, `--variant tiny --image-size 128
--batch-size 16` and every other flag at its default: 30 epochs planned, patience 10, cosine LR 1e-3,
whole train split (3312 fit / 368 validation images, 207 steps per epoch), the full 3669-image test
split. Exit 0, `status: "ok"`, 28 epochs run, `fit_wall_seconds` 675.15, `test_eval_seconds` 48.73
(two scored passes, best and final), `analyzer.seconds` 22.10. Epoch 1 took 95.76 s, epochs 2 to 28 19.80
to 20.86 s (mean 20.30). Verdicts, on rules written before the run:

| Question | Rule | Measured | Verdict |
|---|---|---|---|
| Did it run to the end? | `epochs_run` 30, else early stop | `stopped_early` true after epoch 28 of 30 (patience 10 on `val_loss`) | Early stop: it fired exactly 10 epochs after the best epoch (18 + 10), saved 2 epochs and did not change the scored checkpoint |
| Is the best epoch the last? | `best_epoch == epochs_run` | `best_epoch` 18 of 28 | No: the best-versus-final path ran on a real segmentation run |
| Overfit? | `val_loss` last minus best at least 0.02 with train loss lower | 0.3316 - 0.2990 = +0.0327; train loss 0.1736 against 0.2383 | Yes |
| Plateau? | `val_miou` range over the last 10 epochs below 0.01 | 0.0150 (epochs 19 to 28); 0.0033 over epochs 24 to 28 | No by the rule; the last four epochs are flat (0.7109, 0.7114, 0.7109, 0.7102) |
| Above the 10-epoch probe? | test mIoU above 0.6579 by more than the 0.0174 seed spread | 0.7100 (best), 0.7197 (final) | Above (0.0521 and 0.0618, 3.0 and 3.6 times the seed spread; the same-seed floor is 1.4e-5). Same seed and split, only the epoch count and so the schedule differ |
| Is `border` stuck? | test border IoU below 0.20 | 0.4593 (best), 0.4726 (final); recall 0.568 / 0.586, precision 0.706 / 0.710; predicted share 9.87 / 10.14 percent against 12.29 percent | No (the 10-epoch probe: 0.3771) |
| Does the LR anneal? | `lr_last_step` at most 2e-5 and CSV `lr` falls every epoch | `lr_last_step` 2.0869e-05 (4.3 percent above the line), CSV `lr` strictly falling from 1.0000e-03 to 3.4227e-05 | Borderline: the run stopped at step 5796 of 6210, and the 1e-5 floor is reached only at step 6210 |

Best weights (`best_model.keras`, epoch 18) against the final weights on the test split (60,112,896
pixels, both confusion matrices sum to it, `miou == miou_from_confusion`):

| | IoU pet / background / border | mIoU | Pixel accuracy | Test loss |
|---|---|---|---|---|
| best (epoch 18) | 0.7883 / 0.8824 / 0.4593 | 0.7100 | 0.8866 | 0.3061 |
| final (epoch 28) | 0.7985 / 0.8880 / 0.4726 | 0.7197 | 0.8911 | 0.3302 |

**The `val_loss` checkpoint scores below the final weights here.** `val_loss` selects the epoch whose
weights every headline number is scored on, and it turns at epoch 18 and then rises while `val_miou`
keeps improving to epoch 26 (0.7114). On the test split the final weights beat the best ones by 0.0097 mIoU,
0.0133 border IoU and 0.0045 pixel accuracy and lose only on cross-entropy (0.3302 against 0.3061), which is
over-confidence and not worse masks. One seed: the 0.0097 gap is exact for this run (both checkpoints come from it; the same-seed floor of
the test mIoU is 1.4e-5), and whether its sign generalizes across seeds was measured in loop 4 (seeds 43 and 44 of the
default recipe, "Loop 4": the final weights win by 0.0200 and 0.0049, in all three seeds). It is a finding and the default was not changed: the monitor stays `val_loss` (a new
default monitor would change a measured default); `--monitor val_miou` is the opt-in. Only the best weights get the confusion and per-class figures (their
titles say so); the final weights' confusion is in `results_summary.json` (`test_metrics_final`).

**Best differs from final: what appeared.** `final_reused_best` false; `test_metrics_final` differs from
`test_metrics_best`; `best_vs_final_predictions.png` is present (four images, two visibly different prediction
columns); `visualizations.skipped` is `{}` and `failed` `[]`; 35 files listed and 35 on disk (34 PNG and
`segmentation_report.json`); `analyzer.removed` is `["summary_dashboard.png"]`. The TensorFlow retracing
warning that loop 2 saw once in a denoiser run with best differing from final was not reproduced here: no
`retracing` line in the 1.5 MB stdout. The two scored passes cost 48.73 s against about 26 s for one.

### Loop 4 (the default recipe at seeds 43 and 44, the `--monitor` flag, the final confirmation)

Every number below was read from the named run's `results_summary.json` or `training_log.csv` when this section was written; the run directories are under `results/` (untracked). Audit note: `plans/plan-2026-09-19T224205-49c8bf80/findings/audit-loop-4.md`. All runs use the segmentation trainer's stateless input pipeline (there is no `--deterministic-data` here); GPU 1, one job at a time.

**The default recipe at three seeds: does the `val_loss` checkpoint lose to the final weights?** Runs `convunext_probe_seg_l4_default_s43` and `_s44` are the command of `convunext_probe_seg_l3_default` (`--variant tiny --image-size 128 --batch-size 16`, nothing else) with `--seed 43` and `--seed 44` (walls 782.5 s and 797.3 s, exit 0, `status` ok, no `retracing` line, `failed` empty). The rule was written before the runs: the direction repeats iff the final weights beat the checkpoint by at least 0.003 test mIoU in all three seeds, the mean gap is at least 0.005, and `val_miou` peaks after the `val_loss` best epoch in all three.

| Seed | Epochs run (planned 30) / best epoch | Test mIoU best checkpoint / final weights | Gap (final minus best) | Border IoU best / final | `val_loss` best -> last | `val_miou` peak |
|---|---|---|---|---|---|---|
| 42 (`convunext_probe_seg_l3_default`) | 28 / 18, early stop | 0.7100 / 0.7197 | +0.0097 | 0.4593 / 0.4726 | 0.2990 -> 0.3316 | 0.7114 at epoch 26 |
| 43 (`convunext_probe_seg_l4_default_s43`) | 29 / 19, early stop | 0.7015 / 0.7215 | +0.0200 | 0.4310 / 0.4732 | 0.3242 -> 0.3564 | 0.7029 at epoch 27 |
| 44 (`convunext_probe_seg_l4_default_s44`) | 30 / 21, ran all 30 | 0.7104 / 0.7153 | +0.0049 | 0.4562 / 0.4653 | 0.3072 -> 0.3378 | 0.7058 at epoch 30 |

The gaps are 0.0097, 0.0200 and 0.0049 (mean 0.0115, smallest 1.6 times the threshold); the `val_miou` peak comes 8, 8 and 9 epochs after the `val_loss` best. **Verdict: the direction repeats.** The border IoU gap has the same sign in all three (+0.0133, +0.0422, +0.0092) and `val_loss` rises by 0.0306 to 0.0327 after its best while the train loss keeps falling. Limits: three seeds (all three agreeing has a one in four chance by luck under a coin-flip sign); each gap is exact for its run (both checkpoints come from one run, the same-seed floor is 1.4e-5) but varies 4-fold between seeds; **no checkpoint is saved at the `val_miou` peak, so the test mIoU at that epoch was not measured**: the table supports "the final weights beat the `val_loss` checkpoint", not "selecting by `val_miou` beats both". The default monitor stays `val_loss`; `--monitor val_miou` is the opt-in (flag table above).

**The `--monitor` flag end to end.** `convunext_audit_seg_l4_monitor` (the loop-2 command plus `--monitor val_miou`): the summary's `monitor` is `val_miou`, `best_epoch` 2 (`val_miou` 0.3930 then 0.4265), `best_checkpoint_max_abs_diff` 0.0, `final_reused_best` true, test mIoU 0.428112, and the mIoU curve labels the marker `best epoch 2 (by val_miou)`. In a 2-epoch run both criteria pick epoch 2 (`val_loss` 0.6995 then 0.6565), so this run shows the flag reaching the checkpoint, the early stop, the summary and the figures, not a different selection; the different selection is pinned by a test on two real tiny runs where the criteria disagree by construction. No 30-epoch run with the flag exists.

**Final confirmation of the loop-2 command at seed 42 (two-epoch runs, same-seed floor).** `convunext_audit_seg_l4` (code before the flag): test mIoU 0.428131, IoU pet / background / border 0.494730 / 0.702678 / 0.086985, test loss 0.660195, epochs 79.72 and 9.52 s, fit 92.66 s, `test_eval_seconds` 24.57. `convunext_audit_seg_l4b` (the code with the flag, default monitor): 0.428122, 0.494720 / 0.702670 / 0.086978, 0.660209. Against the expected 0.428110 +/- 0.00003 (twice the same-seed range of 1.4e-5) both pass (+0.000021 and +0.000012); they differ from each other by 8.5e-6, so the flag does not move the default. The six seed-42 runs of the fixed code (`convunext_audit_seg_l3` and its two repeats, `_l4`, `_l4b`, `_l4_monitor`) span 0.428109 to 0.428131 (0.000022). `analyzer.seconds` is 6.99, 6.54 and 6.65 s in these runs and 6.57 to 6.75 s in the two 30-epoch runs (16.06 to 18.01 s in the three loop-3 two-epoch runs before the one-thread limit). All: `status` ok, `visualizations.failed` empty, `analyzer.removed` `["summary_dashboard.png"]`, 68 keys, `image_range` `[0.0, 1.0]`.

### Loop 5 (the corrected ConvNeXt V2 block, plan 98b866fb step 10c)

Every number below was read from the named run's `results_summary.json` or `training_log.csv` (copies with sha256 in the plan's
`scratch_step10c/runs/`; the directories are `results/p4b_s10c_legseg_*`). Same commands as Loops 2 to 4 (tiny, 128 px, batch 16, `--viz-freq 1`,
`--max-samples 1600` for the 2-epoch runs), the code at commit `3a63e7bb7`, **GPU 0 (RTX 4090) one job at a time**, so a number is not comparable
to a Loop 1 to 4 number at the second decimal: the SAME old code on this card gives a different mIoU than it gave on GPU 1 (the control below).

**The 2-epoch command, three seeds** (1440 fit / 160 validation images, the 3669-image test split):

| Run | Seed | Test mIoU | Pixel acc. | IoU pet / background / border | `fit_wall_seconds` |
|---|---|---|---|---|---|
| `legseg_l2_s42` | 42 | 0.4449 | 0.7412 | 0.5202 / 0.7170 / 0.0977 | 87.2 |
| `legseg_l2_s1` | 1 | 0.4711 | 0.7501 | 0.5309 / 0.7244 / 0.1582 | 87.0 |
| `legseg_l2_s2` | 2 | 0.4528 | 0.7398 | 0.5148 / 0.7139 / 0.1297 | 88.3 |

The seed spread is 0.0262 (Loop 2, old block, GPU 1: 0.0174). **Same-seed control on this card:** the OLD code (the pristine export of `fcf2866d8`) gives
0.438084, 0.438086 and 0.438091 at seed 42 (range 1.0e-5, the Loop 3 floor of 1.4e-5), against 0.4281 on GPU 1, so the device moves this
command by 0.01 and the block by +0.0068 at seed 42 (0.4449 against 0.4381), well inside the seed spread: **not attributable**. **The same-seed floor is no longer
1e-5 on the corrected block**: three runs of the command at seed 42 give 0.444933, 0.443914 and 0.444914 (range 0.00102; two of the three agree to 2e-5). The old layer scale
(1e-4) damped every residual branch, and with it the GPU kernel non-determinism of "Open items"; the V2 branch now starts at full scale, so the same
non-determinism reaches the output. A difference below about 0.001 mIoU on a fixed
seed is not attributable in a 2-epoch run on the corrected block (it was 1e-4 before).

**The 10-epoch probe** (`legseg_10ep_s42`, whole train split, seed 42): test mIoU 0.6818 (Loop 2: 0.6579), pixel accuracy 0.8743, IoU pet / background / border
0.7682 / 0.8692 / 0.4081 (0.7446 / 0.8519 / 0.3771), `val_miou` 0.4535 at epoch 1 to 0.6767 at epoch 10, flattening at the end (0.6762 at epoch 9).

**The default recipe at three seeds** (`legseg_default_s42`, `_s43`, `_s44`: `--variant tiny --image-size 128 --batch-size 16`, nothing else; 30 epochs planned, patience 10 on
`val_loss`, whole train split, the full test split; no `--deterministic-data`):

| Seed | Epochs run / best epoch | Test mIoU best checkpoint / final weights | Gap (final minus best) | Border IoU best / final | `val_loss` best -> last | `val_miou` peak |
|---|---|---|---|---|---|---|
| 42 | 26 / 16, early stop | 0.7182 / 0.7290 | +0.0108 | 0.4643 / 0.4823 | 0.2903 -> 0.3402 | 0.7226 at epoch 25 |
| 43 | 28 / 18, early stop | 0.7100 / 0.7229 | +0.0128 | 0.4525 / 0.4710 | 0.3060 -> 0.3561 | 0.7169 at epoch 25 |
| 44 | 28 / 18, early stop | 0.7233 / 0.7253 | +0.0020 | 0.4830 / 0.4760 | 0.2950 -> 0.3503 | 0.7201 at epoch 24 |

Mean test mIoU 0.7172 for the `val_loss` checkpoint and 0.7257 for the final weights (Loop 4, old block: 0.7073 and 0.7188). The Loop 4 rule (the direction repeats iff the final weights beat the
checkpoint by at least 0.003 in all three seeds, the mean gap is at least 0.005 and `val_miou` peaks after the `val_loss` best in all three) **is met by two seeds and a mean (+0.0085,
the `val_miou` peak 9, 7 and 6 epochs after the `val_loss` best) but not by seed 44 (+0.0020, and its border IoU gap is -0.0070)**: the final weights beat the checkpoint in
all three seeds, by less than before and by an amount that varies 6-fold between seeds. The monitor stays `val_loss`; `--monitor val_miou` is still unmeasured on 30 epochs. Run times: `fit_wall_seconds` 432.5, 422.8 and 430.6 (Loop 4: 675 to 797 on the RTX 4070).

## Open items

- The training defaults are the ConvNeXt trainer's, untuned for segmentation. `border` is not stuck:
  the 10-epoch probe reaches test IoU 0.3771 (2-epoch runs 0.087 to 0.122), so no class weight is justified by the evidence of the old script's
  runs; the task now also offers `loss_args.name=ce_dice`, `dice` and `focal`, none measured on this model. On the corrected V2 block ("Loop 5") the 30-epoch default stops at epoch 26 to 28,
  ends at test mIoU 0.7100 to 0.7233 (best weights) and 0.7229 to 0.7290 (final), above the 10-epoch probe's 0.6818, with `border` IoU 0.4525 to 0.4830
  (best) and 0.4710 to 0.4823 (final). The final weights beat the `val_loss` checkpoint in three of three seeds
  (gaps 0.0108, 0.0128, 0.0020; old block, "Loop 4": 0.0097, 0.0200, 0.0049); that is why the task's monitor is `val_miou`. Whether the
  `val_miou` checkpoint gains test mIoU over the final weights was not measured on the old script (no checkpoint was saved at the `val_miou` peak and no 30-epoch run used the old flag);
  the api's own Pet run (`src/train/README.md`, "Measured on Oxford-IIIT Pet": `convunext/tiny`, best `val_miou` 0.720 at epoch 23, test mIoU 0.725) is the
  measurement of the task as it is now.
- Two same-seed runs can still differ. The input batches are reproducible (tested), but a
  measurement on this model (20 steps from one seed on the SAME numpy batches, two builds, GPU 1)
  left 172 of 172 weight tensors not bit-identical, largest absolute difference 3.6e-6 to 4.4e-6:
  GPU kernel non-determinism (convolution backward / XLA), not investigated further. The
  same-seed spread was 0.000014 test mIoU on the old V2 block (n = 3, "Loop 3"; 1.0e-5 again on GPU 0, "Loop 5") and is
  0.00102 on the corrected block (n = 3, "Loop 5"), because the corrected branch is no longer damped by a layer scale of 1e-4;
  the seed spread is 0.0262 (n = 3, "Loop 5"; 0.0174 on the old block).
