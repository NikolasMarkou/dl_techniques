# cliffordnet - CliffordNet image-classification training (CIFAR-10, CIFAR-100, Imagenette, ImageNet-1k)

Trains `CliffordNet` and `HierarchicalCliffordNet`, the attention-free, FFN-free vision backbones whose blocks fuse a detail stream
and a depthwise-conv context stream through `SparseRollingGeometricProduct` + `GatedGeometricResidual`
(`src/dl_techniques/layers/geometric/clifford_block.py`; the variant tables and parameter counts are in
`src/dl_techniques/models/vision/cliffordnet/README.md`). It is trained by the `image_classification` task of `python -m train`
(`src/train/api/tasks/image_classification.py`) from the run config
`src/train/configs/image_classification/cliffordnet_cifar100.yaml`. This directory holds only this README: the script
`train_cliffordnet.py` and the package file were deleted in plan 0cf2bb0d (the language-model, CLIP, CC3M and downsampling-ablation
scripts that once lived here were removed in `8b94188fd`; the CLIP trainer in `src/train/clip/` is a different, generic one). The sections
below are the key table that replaces the old flags, what the front door does not offer and why, the recipe, the data, and the measured
runs of the deleted script, kept as history.

Reference: Brandstetter, J. et al. (2025). *CliffordNet: All You Need is Geometric Algebra*. arXiv:2601.06793v2.

## Quick start

Repo root, `.venv` active, GPU chosen with `CUDA_VISIBLE_DEVICES`. CIFAR comes from the local Keras cache, Imagenette from the local TFDS
records (`TFDS_DATA_DIR`) and ImageNet from the extracted tree; nothing is downloaded.

```bash
# The defaults: nano, CIFAR-100, 200 epochs, batch 128, the paper recipe, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/cliffordnet_cifar100.yaml

# Another preset of the same family, on CIFAR-10
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/cliffordnet_cifar100.yaml model=cliffordnet/lite data.dataset=cifar10 out=results/cliffordnet_lite_cifar10

# The hierarchical model (stages of 3, 4 and 5 blocks at widths 32, 64 and 128), with the data-free epoch analysis every 10 epochs
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/cliffordnet_cifar100.yaml model=cliffordnet_hier/hier_345 analysis_args.epoch_analysis_every=10

# A custom isotropic architecture: a preset with its architecture keys overridden (the old `--variant custom`)
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/cliffordnet_cifar100.yaml model_args.channels=192 model_args.depth=16 'model_args.shifts=[1,2,4,8]'

# Smoke run: 512 train images, 2 epochs
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/cliffordnet_cifar100.yaml epochs=2 data.max_samples=512 batch_size=32 out=results/cliffordnet_smoke

# The keys of the task, their types and defaults
MPLBACKEND=Agg .venv/bin/python -m train image_classification
```

The config holds `out: auto` (a new directory per run), `model: cliffordnet/nano` and `data.dataset: cifar100`; every other value is the
recipe's (`train/api/recipes.py`), and a key on the command line wins over the file. A reused `out` is refused before anything is written;
`python -m train image_classification` with no keys prints the key list and allocates no GPU and no directory. The same config as JSON works
too (JSON is a subset of YAML; see "Run configs" in `src/train/README.md`).

## Variants

`model=cliffordnet/<variant>` takes a preset of `CliffordNet.MODEL_VARIANTS`: `nano` (the config's), `lite`, `lite_g`, `nano_g`,
`cn_12_3`, `cn_18_5`, `cn_32_3` (the paper's CliffordNet-32), `cn_32_5` and `cn_64_5` (the paper's CliffordNet-64);
`model=cliffordnet_hier/hier_345` takes the one preset of `HierarchicalCliffordNet.MODEL_VARIANTS` (stages of 3, 4 and 5 blocks at widths
32, 64 and 128, the authors' constructor defaults). The old `custom` and `custom_hier` variants are a preset plus `model_args` keys now (the
factory lets an architecture argument override the preset): `model_args.channels`, `model_args.depth`, `model_args.shifts` for an isotropic
model, `model_args.stage_depths`, `model_args.stage_dims`, `model_args.shifts` for a hierarchical one. A key the factory does not take is
refused by name before the run directory is claimed. The default DropPath is 0.3, 0.4 for `cn_64_5` and 0.1 for the hierarchical family
(the recipe's `model_args.stochastic_depth_rate`; a key you give wins).

## Keys that replace the old flags

The old script took 38 flags (the shared base parser's included). Each is a key of the task now, or is not offered (next section).

| Old flag (default) | New key (default now) | Note |
|---|---|---|
| `--dataset` (`cifar100`) | `data.dataset` (`cifar100` in the config) | `cifar10`, `cifar100`, `imagenette`, `imagenet` (the task also takes `mnist`) |
| `--variant` (`nano`) | `model=cliffordnet/<variant>` or `cliffordnet_hier/hier_345` | see Variants |
| `--epochs` (`200`) | `epochs` (`200`) | the cosine spans this many |
| `--batch-size` (`128`) | `batch_size` (`128` on CIFAR; 8, and 16 for the hierarchical family, on Imagenette and ImageNet) | the batch of the large-image recipes is the measured memory fit, not the old 128 (`src/train/README.md`, "Recipes on ImageNet and Imagenette") |
| `--learning-rate` (`1e-3`) | `optim_args.lr` (`1e-3`) | peak; not scaled with the batch |
| `--weight-decay` (`0.1`) | `optim_args.weight_decay` (`0.1`) | AdamW, decoupled |
| `--warmup-epochs` (`0`) | `optim_args.warmup_epochs` (`0`) | linear warmup; the paper uses none |
| `--lr-schedule` (`cosine`) | `optim_args.schedule` (`cosine_decay`) | `cosine_decay`, `exponential_decay`, `constant` |
| `--patience` (`30`) | `checkpoint_args.early_stopping_patience` (`30`) | early stopping on `val_accuracy` (`metric_args.watch_metric`) |
| `--image-size` (`224`) | `transform_args.image_size` (the data's own: 32 on CIFAR, 224 otherwise) | Imagenette and ImageNet only; see "Image size and memory" |
| `--validation-split` (`0.1`) | `data.validation_split` (null, the loader's `0.1`) | CIFAR and Imagenette; refused with ImageNet |
| `--holdout-per-class` (`10`) | `data.holdout_per_class` (null, the loader's `10`) | ImageNet only |
| `--imagenet-root`, `--devkit-dir` | `data.imagenet_root`, `data.devkit_dir` | ImageNet only |
| `--eval-samples` (`2000`) | `data.eval_samples` (null, the loader's `2000`) | Imagenette and ImageNet only: test images kept for the figures and the analysis |
| `--max-samples` (none) | `data.max_samples` (null) | caps the train pool; the test split is never capped |
| `--channels`, `--depth`, `--shifts` | `model_args.channels`, `model_args.depth`, `model_args.shifts` | an isotropic architecture (see Variants) |
| `--stage-depths`, `--stage-dims` | `model_args.stage_depths`, `model_args.stage_dims` | a hierarchical architecture |
| `--cli-mode`, `--ctx-mode`, `--use-global-context` | `model_args.cli_mode`, `model_args.ctx_mode`, `model_args.use_global_context` | a key you do not give takes the preset's value |
| `--layer-scale-init` (`1e-5`) | `model_args.layer_scale_init` (the model's `1e-5`) | |
| `--stochastic-depth-rate` | `model_args.stochastic_depth_rate` (the recipe's, per variant) | maximum DropPath, ramped linearly over depth |
| `--dropout-rate` (`0.0`) | `model_args.dropout_rate` (the model's `0.0`) | |
| `--augment` | `transform_args.augment` (`cifar_autoaugment` on CIFAR, `none` otherwise) | a preset of `train.common.image_augment` |
| `--random-erasing-prob` (`0.25`) | `transform_args.random_erasing_prob` (`0.25` with `cifar_autoaugment`, else `0`) | refused without `cifar_autoaugment` |
| `--conformal-alpha` (`0.1`, ImageNet), `--no-conformal` | `analysis_args.conformal_alpha` (null: off) | a value in (0, 1) turns the conformal sets on for any dataset (see below) |
| `--epoch-analysis-every` (`0`) | `analysis_args.epoch_analysis_every` (`0`) | the data-free weight and spectral analysis every N epochs into `epoch_analysis/` |
| `--output-dir`, (a timestamped name) | `out` (`auto` in the config) | a path, or `auto` for a new name under `results/`; a name that already holds a run is refused |
| `--seed` (`42`) | `seed` (`42`) | weights, shuffling, augmentation and the split |
| `--gpu` | `devices` (a GPU index inside the visible ones), or `CUDA_VISIBLE_DEVICES` | `CUDA_VISIBLE_DEVICES` exported in the shell is the supported control |
| `--show-plots`, `--lr-schedule` of the base parser | none | the old script did not read `--show-plots`; `--lr-schedule` is `optim_args.schedule` above |
| `--train-steps`, `--eval-every-steps` | none | see below |
| `--label-smoothing` (`0.0`) | none | see below |

## What the front door does not offer, and what differs

- **No step-based training (`--train-steps`, `--eval-every-steps`).** The old script could run exactly N optimizer steps as `N // K`
  virtual epochs of `K` steps, with the cosine spanning N steps. The task trains in epochs only (the house rule of the roadmap, section 2):
  a budget is `epochs` with the recipe's batch, and `data.max_samples` makes an epoch short. The old CIFAR epoch at batch 32 was 1,406 steps,
  an Imagenette epoch 266 at batch 32.
- **No label smoothing (`--label-smoothing`).** The task builds a plain sparse cross-entropy on logits, a loss with no key to change it
  (`test_the_loss_the_task_builds_has_no_smoothing`). The old script offered an opt-in smoothing (default 0, the paper's recipe uses none)
  through the ConvNeXt trainer's `SmoothedSparseCategoricalCrossentropy`, which is deleted with that trainer. The measured effect of
  smoothing on the ConvNeXt trainer is in `src/train/models/convnext/README.md` (no attributable accuracy change on CIFAR-10).
- **Conformal prediction sets are off unless asked for.** The old script fitted them by default on ImageNet only; the task fits them for any
  dataset when `analysis_args.conformal_alpha` is given, on the whole test split (the model was selected on a held-out slice of train).
  They land in `conformal.json` and `conformal_model.keras`.
- **`--variant custom` and `custom_hier` are not variants**; they are the overrides of the Variants section.
- **The run directory and the summary are the task's, not the old script's.** One shared layout for every task (`task.json`, `config.json`,
  `config_requested.json`, `run.log`, `training_log.csv`, `best_model.keras`, `final_model.keras`, `results_summary.json`,
  `visualizations/`, `model_analysis/`, `checkpoints/`); the dashboard, `confusion_matrix.png`, `per_class_metrics.png`,
  `confidence_calibration.png`, `misclassifications.png` and `classification_report.json` are in `visualizations/`. The old
  `cliffordnet_<variant>_<dataset>_final.keras` and `training_summary.txt` are `final_model.keras` and `results_summary.json`; nothing in the
  tree reads the old names. A failed step raises and the run exits non-zero. The summary keys are listed in `src/train/README.md`.
- **Resume, export and `init` are new**: `resume_interrupted=true` continues a killed run, `python -m train predict` and `export` read the run
  directory, and `init=<run>` starts from an earlier run's weights (`src/train/README.md`). The old script had none of them.

## Recipe

The defaults are the recipe of arXiv:2601.06793v2 and its authors' `train.py` (github.com/ParaMind2025/CAN); the api's recipe carries them
(`train/api/recipes.py`, with the old script's line for each value):

| | Paper v2 / authors | The recipe |
|---|---|---|
| epochs / batch | 200 / 128 | 200 / 128 (on CIFAR) |
| optimizer | AdamW, lr 1e-3, weight decay 0.1 | same, decay decoupled (no L2 regularizer) |
| warm-up | none | none (`optim_args.warmup_epochs=0`) |
| schedule | cosine annealing to 0, per epoch | cosine to 1e-5 (alpha 0.01), per step |
| DropPath | 0.3; 0.4 for `cn_64_5` | same (`model_args.stochastic_depth_rate`) |
| augmentation | AutoAugment CIFAR-10, crop pad 4, flip, random erasing 0.25 | `cifar_autoaugment` (the CIFAR default): torchvision's `AutoAugmentPolicy.CIFAR10` (the authors' call), 25 sub-policies, 10 magnitude bins, fill 0 |
| loss | cross-entropy, no label smoothing | same |

The optimizer and schedule come from `optimizer_builder` and `learning_rate_schedule_builder`; the loss is the stock
`SparseCategoricalCrossentropy(from_logits=True)` and the model emits logits.

## Data and the split

All four datasets go through `train.common.classification_data.load_classification_data`, with one protocol: a held-out slice of train
selects (validation each epoch, early stopping, the best checkpoint), and the dataset's own test split scores the best checkpoint once.

| Dataset | Selection slice | Test split | Notes |
|---|---|---|---|
| `cifar10`, `cifar100` | seeded `data.validation_split` of train (default 0.1) | the 10,000 test images | 32 px. Default augmentation `cifar_autoaugment`. |
| `imagenette` | seeded `data.validation_split` of train | the 3,925 labelled validation records | Prepared TFDS records under `$TFDS_DATA_DIR`, never downloaded. Random-resized-crop and flip at `transform_args.image_size`. |
| `imagenet` | `data.holdout_per_class` images per class (default 10, 10,000 images) | the 50,000 official val images | the extracted tree and the devkit that labels val. |

Imagenette and ImageNet use ImageNet mean and std, the loader's random-resized-crop and flip, and `augment=none` unless a preset is asked for
on top. `data.eval_samples` (default 2000, Imagenette and ImageNet only) is the number of test images kept in memory for the end-of-run
figures, the model analysis and the save/reload check; the final evaluation uses the whole split.

### Image size and memory

The isotropic variants keep the full input resolution in every block, so a large image is expensive: the old script's `nano` at 224 px and
batch 32 asked XLA for a 34.6 GB buffer and ran out of memory on the 24 GB RTX 4090, and the old README told the user to pass
`--image-size 128` for Imagenette and ImageNet. The api's recipe instead takes the batch that was measured to fit at 224 px (8, and 16 for
the hierarchical family; `src/train/README.md`, "Memory fit"), and `transform_args.image_size=128` with a larger `batch_size` is the other
way to a fit. The CIFAR sets keep 32 px.

## History: the measured runs of the deleted script

The runs below were made by `train_cliffordnet.py` (deleted by plan 0cf2bb0d); the numbers describe that script at the code state named in
`src/train/README.md`, and no run since has repeated them. They are a record, not a claim about the front door, whose own parity with the old
script is in `src/train/README.md` ("Parity", on CIFAR-10 for `cliffordnet/nano` and `cliffordnet_hier/hier_345`: PASS for both, means within
0.0033 and 0.0004 of the legacy trainer's, against its own run-to-run spread of 0.017 and 0.007).

- The old script's outputs were `cliffordnet_<variant>_<dataset>_<timestamp>/` with `config.json`, `training_log.csv`,
  `training_history.json`, `best_model.keras` (best `val_accuracy` on the selection slice), the final weights, `visualizations/`,
  `model_analysis/`, `epoch_analysis/` (with the epoch-analysis flag), `conformal.json` and `conformal_model.keras` (ImageNet), and a
  `training_summary.txt`.
- The old `--epoch-analysis-every N` ran the data-free analyzer before training (`epoch_000`), after epoch 1, then at N, 2N, ...: the key
  `analysis_args.epoch_analysis_every` does the same.

## Tests

```bash
# the recipes (what each family resolves to on ImageNet and Imagenette) against the old script's frozen defaults, and one optimizer step of each
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_the_imagenet_and_imagenette_recipes.py -q
# the classification run end to end, the hooks, the recipe reaching the run
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_image_classification_end_to_end.py -q
# the config command reaches the run claim
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_the_readme_commands_run_to_the_claim.py -q
```

The model's own tests are in `tests/test_models/test_cliffordnet/`. Scope pytest to the files you touch; the full suite takes about 1.5 hours.
