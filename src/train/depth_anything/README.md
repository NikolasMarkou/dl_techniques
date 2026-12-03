# Depth Anything Training

Depth estimation for `dl_techniques.models.vision.depth_anything.DepthAnything` on MegaDepth RGB+depth pairs, trained through the
front door: `python -m train depth_estimation`. The per-model script (`train_depth_anything.py`, with its argparse flags) was deleted by
plan 0cf2bb0d; this README is the guide to the run config that replaced it,
`src/train/configs/depth_estimation/depth_anything_megadepth.yaml`. The keys of the task are `python -m train help depth_estimation`;
`src/train/README.md` holds the depth task section, "What differs from the legacy trainer", and the flag-by-flag table that maps each flag
of the deleted script to its key ("The depth, forecasting and COCO scripts, flag by flag").

> The encoder is DINOv2 (`dl_techniques.models.vision.dino.DINOv2VisionTransformer`, ViT-*/14), as in the paper. The decoder ends in a
> ReLU, as the reference head does. The official DINOv2 encoder weights load by default (`model_args.pretrained`, the paper's start: the
> head then trains at 10x the encoder's rate). Every dataset feeds ImageNet-standardized RGB, the encoder's training input. The task trains
> the labeled step only: the semi-supervised branch of the library model (unlabeled batches, CutMix, the EMA teacher) is not run by the
> front door and its keys are refused by name.

## Quick start

```bash
# Smoke run (one epoch on at most 512 train pairs)
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg .venv/bin/python -m train depth_estimation \
    config=src/train/configs/depth_estimation/depth_anything_megadepth.yaml \
    model=depth_anything/vit_s debug_args.smoke=true

# The config's own run (vit_l, the legacy script's default model; the recipe's 252 px, batch 8, 30 epochs of 100 steps)
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg .venv/bin/python -m train depth_estimation \
    config=src/train/configs/depth_estimation/depth_anything_megadepth.yaml

# The measured recipe: vit_s on a pretrained start, with a result directory of your choice
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg .venv/bin/python -m train depth_estimation \
    config=src/train/configs/depth_estimation/depth_anything_megadepth.yaml \
    model=depth_anything/vit_s out=results/depth_vit_s_seed42 seed=42

# A random-encoder start, to test the pipeline only
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg .venv/bin/python -m train depth_estimation \
    config=src/train/configs/depth_estimation/depth_anything_megadepth.yaml \
    model=depth_anything/vit_s model_args.pretrained=false epochs=10 batch_size=4
```

`MPLBACKEND=Agg` is required to avoid X11 crashes on headless/remote systems. Select the GPU with the `CUDA_VISIBLE_DEVICES` export and
leave `devices` unset: the key counts within the visible devices, so without an export an index picks a GPU of the whole machine. Never run
two GPU jobs in parallel on this machine.

## What a run does

- Loads MegaDepth RGB+depth pairs via `train.common.megadepth.MegaDepthDataset`.
  Three rules there, each fixed on 2026-10-17 (plan-2026-10-14T062616-81938e81,
  iteration 2):
  - The training augmentation is a horizontal flip only, the reference's only
    labeled-image augmentation (arXiv 2401.10891, section 4.1). Up-down flips and
    90-degree rotations kept a random-init model at a nearly constant map: on the
    RTX 4070, `vit_s`, 1500 steps, training loss 1.26 and held-out Pearson 0.05,
    against 0.82 and 0.23 with the flip only (D-124). Every run before that date
    trained with them.
  - A crop whose valid depth is one constant is skipped like a crop with too few
    valid pixels. Part of MegaDepth stores ordinal depth (2.0 or 5.0 on every
    valid pixel); its target is all zeros, scores exactly 1.0 for any prediction
    and has no gradient (D-125). The first validation files of a small run are
    mostly such maps (60 of 94 in scene `0001`).
  - Batch `i` reads files `i*B .. i*B+B-1` once each. Before the fix, a batch read
    every other file and overlapped the next batch by half (D-126).
  - At 518 px crops and `data.min_valid_ratio` 0.1, 18.9% of training draws
    and 24.3% of validation files had no qualifying crop. A training batch refills
    a rejected file from the files after its window. Validation keeps only the
    files whose fixed crop qualifies, so each is scored once per evaluation; before
    2026-10-20 about a quarter of the validation files were scored twice (D-197). A
    batch in which no crop qualifies raises with the file names; it used to be one
    all-zero sample (D-194).
- Splits MegaDepth by scene with `split_megadepth_pairs`: `round(n_scenes * (1 -
  data.train_split))` scenes, spread evenly over the sorted scene list, are validation
  scenes, the rest training scenes, and no scene is in both. The task deals the validation scenes
  alternately into a selection split (it picks the best epoch and sets the bar) and a test split
  (scored once after the fit): three scene groups, where the deleted script reported on one
  validation split. `data.max_train_files` is taken evenly across the training scenes. Until 2026-10-17
  the legacy trainer took the first `max_train_files + max_val_files` pairs in scene order
  and split that list at 90%: the defaults covered scenes `0000`-`0004` of 195, and
  the validation pairs came from scene `0004`, whose other images were in training
  (D-129).
- The labeled batch trains as loaded: the horizontal flip above is its only
  augmentation, as in the paper (`transform_args.augment=none` turns it off). Until 2026-10-17
  `DepthAnything.train_step` also CutMixed and jittered every labeled batch (D-131).
- Builds a `DepthAnything` model through the family adapter `train/api/depth_models.py`.
- Supervises the Depth Anything V1 relative-depth target (arXiv 2401.10891,
  section 3.1): `MegaDepthDataset` turns each depth map into disparity `1 / t`
  normalized to `[0, 1]` per map over its valid pixels
  (`train.common.megadepth.normalized_disparity`; nearest valid pixel 1,
  farthest 0). The model's final projection ends in a ReLU, as in the reference
  head, so its output range `[0, inf)` contains the target's.
- Compiles the paper's **affine-invariant mean absolute error** (eq. 1-3,
  `build_depth_loss` of `train.common.depth_run` = `AffineInvariantLoss(masked=True)`): per map, prediction
  and target are each shifted by their median and divided by their mean absolute
  deviation over the valid pixels, then compared with L1. It is invariant to the
  prediction's scale and shift. Until 2026-10-16 the target was min-max depth in
  `[-1, 1]` (half of it below what the ReLU can output) and the loss a masked L1
  plus gradient matching on the raw output; runs before that date trained a
  different objective.
- Compiles the five depth metrics from `dl_techniques.metrics.depth_metrics`
  (`build_depth_metrics` of `train.common.depth_run`). They take `MegaDepthDataset`'s two-channel
  `y_true = concat([disparity, mask], -1)` whole, mask invalid pixels
  themselves, and score the prediction after per-image least-squares
  scale-and-shift alignment (`align_scale_and_shift`), so their values are on
  the normalized-disparity scale, not metric depth.
  Until 2026-10-16 a `_DepthOnlyMetricWrapper` sliced the mask channel off
  first, which left no valid pixel: every metric column of every run since the
  legacy trainer was added (b9dccdcea, 2026-05-10) reads 0.0.
- Draws the depth metric curves and the prediction grids of `dl_techniques.callbacks.depth_visualization`
  every `MONITOR_EVERY_N_EPOCHS` epochs (`analysis_args.figures=false` turns them off).
- Optimizer: `AdamW` through the task's optimizer options, cosine decay with warmup. **Does not**
  combine a `kernel_regularizer` with `AdamW.weight_decay` (avoids double weight decay; the
  adapter refuses `model_args.kernel_regularizer`). From a pretrained start the head
  (`model.decoder`) trains at 10x the encoder's rate through `LRMultiplierAdamW` (the table
  `decoder_lr_multipliers` of `train.common.depth_run`).
- A start from an earlier run: `init=<a depth run's out>` copies every layer of the checkpoint except
  the decoder, which is skipped by the name of `model.decoder` (`depth_head`) and so starts
  freshly initialized (`train/api/init_from.py`). The log states `<n> of <m> kernels loaded` for the student,
  and the run stops when the student was not loaded (before the teacher had its own name, a name-keyed load
  filled the teacher and left the student random under a "loaded 1 layer" report).

## Keys

The depth keys of the config and the deleted script's flags they replace (the full list is `python -m train help depth_estimation`):

| Key | Default of the config | Replaces | Notes |
|---|---|---|---|
| `data.root` | `/media/arxwn/data0_4tb/datasets/megadepth` | `--megadepth-root` | MegaDepth root, read in place. |
| `data.train_split` | `0.9` | `--train-split` | Share of the scenes that train; the rest validate (at least 3 scenes). |
| `data.min_valid_ratio` | `0.1` | `--min-valid-ratio` | Minimum fraction of valid depth pixels for a crop to be a sample. |
| `data.max_train_files` | `10000` | `--max-train-files` | Cap on training pairs, taken evenly across the training scenes. |
| `data.n_select`, `data.n_test` | `128`, `256` | `--max-val-files`, `--validation-steps` | Fixed selection and test crops, rounded down to whole batches. |
| `data.steps_per_epoch` | `100` | `--steps-per-epoch` | Batches of the infinite train stream in an epoch. |
| `model` | `depth_anything/vit_l` | `--encoder-type` | `depth_anything/vit_s`, `vit_b` or `vit_l`. |
| `model_args.pretrained` | `true` | `--pretrained-encoder` | The official DINOv2 weights of the variant (`facebook/dinov2-{small,base,large}`, a local download; see the model README, "Pretrained encoder"), loaded strictly. `false` is a random start. |
| `init` | none | `--init-from` | A depth run's directory; every weight but the decoder's is copied and the official DINOv2 file is not read. |
| `epochs`, `batch_size` | recipe | `--epochs`, `--batch-size` | The recipe: 30 epochs of 100 steps, batch 8. |
| `transform_args.image_size` | `252` | `--patch-size` | Crop side, a multiple of 14 (the paper trains at 518). |
| `optim_args.lr` | `5e-6` pretrained, `2e-4` random | `--learning-rate` | The encoder's rate; from a pretrained start the head trains at 10x it. An explicit value wins. |
| `optim_args.weight_decay`, `optim_args.global_clipnorm` | `1e-5`, `1.0` | `--weight-decay`, `--gradient-clipping` | AdamW decoupled decay; the global gradient clip. |
| `optim_args.warmup_epochs`, `optim_args.schedule` | `1`, `cosine_decay` | `--warmup-epochs`, `--lr-schedule` | |
| `checkpoint_args.early_stopping_patience` | `30` | `--early-stopping-patience` | Epochs without `val_loss` improvement. |
| `seed` | `42` | `--seed` | Seeds the weights, the split and the augmentation. |
| `out` | `auto` | `--output-dir`, `--experiment-name` | The run directory; `auto` names one under `results/`. |
| `devices` | unset | `--gpu` | Index within the visible devices (D-110); select the GPU with `CUDA_VISIBLE_DEVICES` instead. |

Not carried, and refused by name when given: `--encoder-kind` and `--use-feature-alignment` (the real encoder and no alignment term, `FORCED`),
`--enable-semi-supervised`, `--cutmix-prob`, `--color-jitter-strength`, `--unlabeled-image-glob` and the `--ema-*` flags (the
semi-supervised branch), and `--pretrained-encoder-weights` (a standalone encoder file; `init` reads a run directory).

### Learning rate

The paper (arXiv 2401.10891, section 4.1) trains the *pretrained* encoder at 5e-6 and
the randomly initialised decoder at 10 times that. The task does the same from a
pretrained start (`model_args.pretrained`, the default, or `init`): `optim_args.lr` (default 5e-6)
is the encoder's rate and every head variable trains at 10x it (`LRMultiplierAdamW`). From a
random start every variable trains at one rate, default 2e-4.

**Pretrained start, measured** (plan-2026-10-14T062616-81938e81 D-140; RTX 4070; with the
legacy trainer that plan 0cf2bb0d deleted, at the recipe the config now carries):
the official DINOv2-small, `vit_s`, 252 px, batch 8,
30 x 100 = 3,000 steps, 1 warm-up epoch then cosine, encoder 5e-6 / head 5e-5,
weight decay 1e-5, clip 1.0, 10,000 training pairs from 176 scenes. Held out: 64 crops
spread over all 19 validation scenes (no scene shared with training), inference mode,
the masked affine-invariant loss and the per-crop Pearson correlation on valid pixels
(mean +- SEM over the 64 crops). Baselines on the same crops: a constant, and the
average layout of 512 training targets (mask-weighted mean; the plain mean scores
1.061 +- 0.051 / Pearson 0.408).

| Seed | Held-out loss | Pearson | Constant | Average layout | Model minus layout | Best val_loss (epoch) |
|---|---|---|---|---|---|---|
| 42 | 0.570 +- 0.041 | 0.813 +- 0.023 | 1.000 | 1.045 +- 0.051 (Pearson 0.418) | -0.475 +- 0.043 | 0.522 (28) |
| 43 | 0.593 +- 0.042 | 0.810 +- 0.023 | 1.000 | 1.045 +- 0.051 | -0.452 +- 0.046 | 0.502 (28) |
| 44 | 0.588 +- 0.044 | 0.802 +- 0.026 | 1.000 | 1.045 +- 0.051 | -0.456 +- 0.043 | 0.486 (28) |

Across seeds: loss 0.584 (sd 0.012), Pearson 0.808 (sd 0.006). Every seed is below 1.0,
below the average layout by about ten of its standard errors, and above 0.5 in Pearson.
Only the paper's rate was run; no other pretrained-start rate was measured.

**From scratch, measured: the model learns the average depth layout, not the image.**
With the same head, data and split, a random-init encoder at 3,000 steps scores a
held-out loss of 1.034 to 1.042 (+- 0.055) and Pearson 0.39 to 0.40 at 5e-5, 2e-4 and
1e-3 (256 px, the patch-16 encoder of the time; D-132), against 1.047 +- 0.052 /
Pearson 0.413 for the average layout of 512 training targets on the same crops; its
predictions correlate 0.96 to 0.97 with that layout. It does memorise one batch
(loss 0.200, Pearson 0.969 at 600 steps, D-128), so it can fit images; at these
budgets it does not generalise past the mean layout. Train from scratch only to test
the pipeline; keep `model_args.pretrained` on for depth.

The from-scratch default 2e-4 is unchanged (D-115): measured on the RTX 4070, `vit_s`,
batch 4, 256 px, 10 epochs of 40 steps, 1 warm-up epoch, 512 training and 58
validation pairs, one run per rate:

| LR | train loss, epoch 1 -> 10 | mean of last 3 | val loss, epoch 1 -> 10 | mean of last 3 | best val |
|---|---|---|---|---|---|
| 5e-6 | 1.688 -> 1.493 | 1.481 | 1.682 -> 1.495 | 1.533 | 1.495 |
| 5e-5 | 1.659 -> 1.340 | 1.324 | 1.972 -> 1.452 | 1.404 | 1.351 |
| 2e-4 | 1.578 -> 1.304 | 1.292 | 1.686 -> 1.378 | 1.459 | 1.314 |
| 1e-3 | 1.504 -> 1.307 | 1.288 | 1.845 -> 1.359 | 1.413 | 1.359 |

5e-6 trains measurably slower from random weights; 5e-5 to 1e-3 are not separable,
here or at 3,000 steps (D-132). A constant prediction scores exactly 1.0 under this loss.

## Output layout

A run writes the files of every task into its `out` directory: `config_requested.json`, `config.json`, `run.log`, `training_log.csv`,
`results_summary.json`, `task.json` (the input size and the standardization a model needs to be used without its config),
`best_model.keras`, `final_model.keras`, the metric curves and prediction grids, the model analysis and `checkpoints/`
(`src/train/README.md`, "The run directory"). The legacy script's `training_history.json`, `training_summary.txt` and
`model_inference.keras` are not written; `python -m train predict` and `python -m train export` read a run directory.

## Known Issues — depth quality

Even with this task working end-to-end, **do not expect publishable Depth
Anything numbers**:

1. **The encoder is DINOv2 ViT-*/14, as in the paper** (since 2026-10-17; it
   was the in-tree `ViT` at patch 16 before). `transform_args.image_size` must be a multiple
   of 14 (252 by default, 518 in the paper). Its official weights
   (`facebook/dinov2-{small,base,large}`) load from a local download through
   `DepthAnything.from_variant(..., pretrained=True)`, strictly (see the model
   README, "Pretrained encoder"). `init=<a depth run>` loads a saved run instead; with
   `model_args.pretrained=false` and no `init` the initialization is random.
2. **MegaDepth ground truth is sparse** (Structure-from-Motion). Even a
   correctly trained Depth Anything model will produce dense depth maps
   that look *qualitatively* good but disagree with sparse SfM ground
   truth on non-Lambertian / textureless regions.

## Reference implementation

The depth task is the only Pattern-5 (depth-estimation) trainer in the repo. Its shape —
config, callback wiring, optimizer setup, MegaDepth dataset usage —
comes from the former CliffordNet depth trainer, from which it differs in:

- Single-output model (no deep supervision), so no `_MultiScaleDataset` or
  `DeepSupervisionWeightScheduler`.
- Metrics take MegaDepth's two-channel `y_true = concat([disparity, mask], -1)`
  directly; the depth metrics read the mask channel themselves.
- `init` skips the decoder by `model.decoder.name` (`depth_head`), not by the
  `head_` prefix CliffordNet used. The legacy trainer skipped the literal `dpt_decoder` until 2026-10-15, a name
  no layer carried, so the decoder was transferred as well.
