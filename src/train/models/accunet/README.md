# ACC-UNet Training

Trains `dl_techniques.models.vision.accunet.AccUNet` (the multi-class `create_acc_unet_multiclass`, linear logits) as a per-pixel
classifier. It is trained by the `image_segmentation` task of `python -m train` (`src/train/api/tasks/image_segmentation.py`) from the run
config `src/train/configs/image_segmentation/accunet_oxford_pet.yaml`. This directory holds only this README: the script
`train_accunet.py` and the package file were deleted in plan 0cf2bb0d. The task is documented once, in `src/train/README.md`
(`image_segmentation`: data, recipes, losses, the figures, the success bar).

## Quick start

Repo root, `.venv` active, GPU chosen with `CUDA_VISIBLE_DEVICES`. Oxford-IIIT Pet is read from the local TFDS cache and never downloaded; set
`TFDS_DATA_DIR` to the directory that holds `oxford_iiit_pet/4.0.0` if it is not your default.

```bash
# The defaults: variant base (32 filters, 3 MLFC iterations), 128 px, 30 epochs, batch 8, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train image_segmentation config=src/train/configs/image_segmentation/accunet_oxford_pet.yaml

# A short run on a few images (a smoke test: the task has no synthetic data, data.max_samples serves it)
MPLBACKEND=Agg .venv/bin/python -m train image_segmentation config=src/train/configs/image_segmentation/accunet_oxford_pet.yaml epochs=1 batch_size=4 transform_args.image_size=64 data.max_samples=64 out=results/accunet_smoke

# The keys of the task, their types and defaults
MPLBACKEND=Agg .venv/bin/python -m train image_segmentation
```

The config holds `out: auto` (a new directory per run), `model: accunet/base` and `data.dataset: oxford_pet`; every other value is the recipe's
(`train/api/recipes.py`), and a key on the command line wins over the file. Other data (a folder of images and masks, or a CSV) takes the same
model with `data.format=folder` or `csv` (`src/train/README.md`).

## Keys that replace the old flags

| Old flag (default) | New key (default now) | Note |
|---|---|---|
| `--data-mode` (`synthetic`) | `data.dataset=oxford_pet`, or `data.format=folder` / `csv` | the synthetic mode is not offered (below) |
| `--num-classes` (`1`) | `data.num_classes` or `data.class_names` for file data; Pet has 3 | a one-channel (binary, sigmoid) model is not built (below) |
| `--input-channels` (`3`) | none | the data's: `model_args.input_channels` is refused by key |
| `--image-size` (`128`) | `transform_args.image_size` (`128`) | one int or `[height, width]`; each side a multiple of 16, refused before the run otherwise |
| `--num-samples` | none | synthetic data only |
| `--max-train-samples` | `data.max_samples` (null) | caps the train pool (fit and selection together); the test split is never capped |
| `--max-val-samples` | `data.validation_split` (null, the loader's `0.1`) | the selection set is a seeded fraction of the train split |
| `--base-filters` (`32`), `--mlfc-iterations` (`3`) | `model_args.base_filters`, `model_args.mlfc_iterations` | `model=accunet/base` already carries 32 and 3 |
| `--epochs` (`30`) | `epochs` (`30`) | |
| `--batch-size` (`16`) | `batch_size` (**`8`**) | batch 16 runs out of memory on a 24 GB card (below) |
| `--lr` (`1e-4`) | `optim_args.lr` (`1e-4`) | not scaled for the smaller batch |
| `--weight-decay` (`1e-4`) | `optim_args.weight_decay` (`1e-4`) | decoupled AdamW decay |
| `--warmup-epochs` (`2.0`) | `optim_args.warmup_epochs` (`2`) | an int number of epochs |
| `--lr-schedule` (`cosine_decay`) | `optim_args.schedule` (`cosine_decay`) | `exponential_decay` and `constant` are the other values |
| `--gradient-clipping` (`1.0`) | `optim_args.global_clipnorm` (`1.0`) | the global gradient norm, as the old builder's |
| `--loss` (`combo`) | `loss_args.name` (**`ce`**) | `ce`, `dice`, `ce_dice` or `focal` (below) |
| `--monitor` (`val_loss`) | `metric_args.watch_metric` (**`val_miou`**, a maximum) | `val_loss` and `val_accuracy` are the other values |
| `--early-stopping-patience` (`15`) | `checkpoint_args.early_stopping_patience` (`15`) | |
| `--grid-every-n-epochs` (`5`) | none | the grid is four fixed test pairs after every epoch |
| `--seed` (`42`) | `seed` (`42`) | weights, split and augmentation |
| `--output-dir` | `out` (`auto` in the config) | a path, or `auto` for a new name under `results/` |
| `--gpu` | `devices`, or `CUDA_VISIBLE_DEVICES` | counts within an exported `CUDA_VISIBLE_DEVICES` |
| `--init-from <file>.keras` | `init=<run directory of an earlier python -m train run>` | see below |

## What the front door does not offer, and what differs

- **No synthetic data mode** (`--data-mode synthetic`, the old default). It was a smoke device: random shapes that need no dataset. The task
  has no such data; `data.max_samples` caps a real dataset for a smoke run and `debug_args.smoke=true` runs one epoch on at most 512 samples.
- **No one-channel (binary) model, and the Pet mask has three classes.** The old `oxford_pets` mode collapsed Oxford-IIIT Pet to ONE foreground
  class (`num_classes=1`, a sigmoid head, BCE and Dice). The api's `oxford_pet` keeps the three classes `pet`, `background` and `border`, and the
  `accunet` family builds `create_acc_unet_multiclass`, whose output channels are the class count (above 1). A two-class mask of your own is `data.num_classes=2`. So the config does not reproduce
  the old binary task, and the old binary numbers are not comparable with a run of the new one.
- **Four losses, not eight.** `loss_args.name` takes `ce` (the default), `dice`, `ce_dice` and `focal`. The old `focal_tversky`, `tversky`,
  `lovasz` and `boundary` are not offered (each needs its own measurement on this task before it earns a key), and `hausdorff` never was:
  the package's `hausdorff_distance_loss` is a saturating heuristic that an empty mask minimizes, so a flag that steers a user to it is refused. The old
  default `combo` (0.5 dice plus 0.5 cross-entropy on one-hot targets, no void label) is closest to `ce_dice` (the same two terms at weight 1
  each, per image, void left out); the recipe trains the plain `ce`, so its numbers are not the old script's.
- **The monitor is `val_miou`**, not `val_loss`: Keras' `val_loss` is a mean of per-batch valid-pixel means weighted by images, not the pooled
  pixel cross-entropy, and `val_miou` is the number the run's success is judged on (`src/train/README.md`, "Recipes" of the segmentation task). The old `--monitor val_dice` has no key.
- **The batch is 8.** Batch 16, the old default, runs out of memory at the first training step on a 24 GB card (`[16,128,128,128]` in
  `decoder_l3_block*`), in the old script and in this task alike; batch 8 peaks at 7.6 GB. The measured rows are in
  `tests/test_train/test_api/accunet_memory_evidence.json`, judged by the rule of `tests/test_train/test_api/memory_fit_evidence.json`, and held by
  `tests/test_train/test_api/test_the_accunet_recipe_batch_is_the_measured_memory_fit.py`.
- **`--init-from <file>.keras` became `init=<run directory>`.** The old flag loaded a `.keras` file by layer names through
  `dl_techniques.utils.weight_transfer`; `init=` reads the run directory of an earlier `python -m train` run (its `task.json`) and refuses a
  family, class list or input shape it does not take (`src/train/README.md`, "Starting from an earlier run"). A bare `.keras` file from the old script is not read.
- **The grid shows TEST pairs and `--grid-every-n-epochs` is not a key**; the run directory is the shared one of every task, not the old
  `results/accunet_<model_name>_<timestamp>/` with `training.csv`, `model_best.keras`, `tensorboard/` and `viz/`. Artifacts of a run are listed in
  `src/train/README.md`; the segmentation-specific ones are those of `src/train/models/convunext/README.md` ("What a run writes").

## Input-size contract

AccUNet requires `H, W` divisible by 16 (see `src/dl_techniques/models/vision/accunet/README.md` section 7). The task enforces this: a
`transform_args.image_size` side that is not a multiple of 16 is refused before the run directory is claimed.

## Loss and output

AccUNet emits logits (since 2026-10-17), so every loss is built on logits: a softmax over the class channels and cross-entropy in log space.
Models saved by the old script before 2026-10-17 hold a sigmoid or softmax layer and do not load. `loss_args.name=ce` is Keras' sparse
cross-entropy on logits with the void value left out; `dice`, `ce_dice` and `focal` score one value per image (`src/train/README.md`, "Losses").

## Reproducibility

`seed` (default 42) seeds the weights, the split and the augmentation. The input pipeline is stateless (a horizontal flip drawn from the seed and the
element's seed pair), so the batches of a run are a function of the seed.

## Tests

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_image_segmentation_task.py -q
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_the_accunet_recipe_batch_is_the_measured_memory_fit.py -q
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_the_readme_commands_run_to_the_claim.py -q
```

The recipe is compared with the old script's `AccUNetTrainingConfig` defaults, frozen as literals with their lines and the file's sha256 at the base of plan 0cf2bb0d.

## History

The old script had no measured-runs section. The one run measurement of this model is the batch-8 smoke of the task (3 epochs, `val_miou` 0.31, 0.41,
0.47; `src/train/README.md`) and the memory rows above. The old script's own tests (a multi-class run, the one-hot synthetic labels, compile on logits, the
absence of `hausdorff` from `--loss`) were deleted with it (plan 0cf2bb0d); the api's `accunet` rows are covered by the task tests above.
