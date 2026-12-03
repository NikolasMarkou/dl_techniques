# convnext - ConvNeXt V1 / V2 classification training

The two supervised ConvNeXt families (`dl_techniques.models.vision.convnext.convnext_v1` and `.convnext_v2`) are trained on **MNIST**,
**CIFAR-10**, **CIFAR-100**, **ImageNet-1k** (and Imagenette) by the `image_classification` task of `python -m train`
(`src/train/api/tasks/image_classification.py`), from the run configs
`src/train/configs/image_classification/convnext_v1_cifar10.yaml` and `convnext_v2_cifar10.yaml`. Plan 0cf2bb0d deleted the scripts that used to live here (`common.py`,
`train_convnext_v1.py`, `train_convnext_v2.py` and the comparison driver `run_stochastic_comparison.py`, all plan 0cf2bb0d). What stays in this directory is this README, the package marker `__init__.py` and `train_convnext_v2_mae.py`, the MAE pretraining
script, which is **not** a normalized trainer and has no config (see "The MAE trainer"). The sections below are the key table that replaces the old
flags, what the front door does not offer and why, what the recipe is, and the measured runs of the deleted scripts, kept as history.

Every run writes a self-contained run directory with a strict-JSON `results_summary.json`, so a number quoted anywhere can be traced to a file the
trainer itself wrote.

---

## Quick start

Repo root, `.venv` active, GPU chosen with `CUDA_VISIBLE_DEVICES` (see "GPU selection"). MNIST and CIFAR come from the local Keras cache
(`~/.keras/datasets`), Imagenette from the local TFDS records, ImageNet from the extracted tree; nothing is downloaded.

```bash
# V1, CIFAR-10, the 2-stage cifar10 variant, 100 epochs (the recipe's defaults, strides 2), a new directory under results/
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m train image_classification config=src/train/configs/image_classification/convnext_v1_cifar10.yaml

# V2 (GRN blocks), CIFAR-100 (drop path and dropout are 0.2 for this dataset), a named run
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m train image_classification config=src/train/configs/image_classification/convnext_v2_cifar10.yaml data.dataset=cifar100 out=results/my_c100_v2

# A 4-stage variant: the default strides 2 gives the standard 32 -> 16 -> 8 -> 4 -> 2 schedule (see "Geometry" and "Choosing strides")
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m train image_classification config=src/train/configs/image_classification/convnext_v1_cifar10.yaml model=convnext_v1/tiny

# Smoke run: 512 samples, 2 epochs
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m train image_classification config=src/train/configs/image_classification/convnext_v1_cifar10.yaml epochs=2 data.max_samples=512 out=results/convnext_smoke

# ImageNet-1k from the extracted tree (tiny and strides 4 are the ImageNet recipe)
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m train image_classification config=src/train/configs/image_classification/convnext_v1_cifar10.yaml model=convnext_v1/tiny data.dataset=imagenet epochs=90 batch_size=128 optim_args.warmup_epochs=5

# The keys of the task, their types and defaults
MPLBACKEND=Agg .venv/bin/python -m train image_classification
```

The config holds `out: auto`, `model: convnext_v1/cifar10` (or `convnext_v2/cifar10`) and `data.dataset: cifar10`; every other value comes from the
recipe (`train/api/recipes.py`), and a key on the command line wins over the file. A reused `out` is refused before anything is written, and
`python -m train image_classification` with no keys prints the key list and allocates no GPU and no directory. The V1 variants are `cifar10`, `tiny`,
`small`, `base`, `large`, `xlarge`; the V2 ones `cifar10`, `atto`, `femto`, `pico`, `nano`, `tiny`, `base`, `large`, `huge`
(`python -m train list_models` prints them). One GPU job at a time.

---

## Keys that replace the old flags

The old scripts took the same flags except `--variant`. Each is a key of the task now, or is not offered (next section).

| Old flag (default) | New key (default now) | Note |
|---|---|---|
| `--dataset` (`cifar10`) | `data.dataset` (`cifar10` in the config) | `mnist`, `cifar10`, `cifar100`, `imagenet`; the task also takes `imagenette` (new: the old trainer refused it) |
| `--variant` (`cifar10`; `tiny` for ImageNet) | `model=convnext_v1/<variant>`, `model=convnext_v2/<variant>` | the config names `cifar10`; an ImageNet run names `tiny` itself |
| `--validation-split` (`0.1`) | `data.validation_split` (null, the loader's `0.1`) | CIFAR, MNIST and Imagenette; refused with ImageNet |
| `--holdout-per-class` (`10`) | `data.holdout_per_class` (null, the loader's `10`) | ImageNet only |
| `--imagenet-root`, `--devkit-dir` | `data.imagenet_root`, `data.devkit_dir` | ImageNet only |
| `--image-size` (`224`) | `transform_args.image_size` | ImageNet and Imagenette |
| `--eval-samples` (`2000`) | `data.eval_samples` (null, the loader's `2000`) | test images kept in memory for the figures, `ece` and the analysis; the test metrics use the whole split |
| `--max-samples` (none) | `data.max_samples` (null) | caps the train pool; the test split is never capped |
| `--kernel-size` (`7`) | `model_args.kernel_size` | depthwise convolution kernel |
| `--strides` (`2`; `4` for ImageNet) | `model_args.strides` (the recipe's, per dataset) | stem patch AND every stage downsample (one knob; "Geometry") |
| `--drop-path-rate` (per dataset) | `model_args.drop_path_rate` (`0.1`; `0.2` for CIFAR-100) | maximum stochastic-depth rate |
| `--dropout-rate` (per dataset) | `model_args.dropout_rate` (`0.1` for MNIST and CIFAR-10, `0.2` for CIFAR-100, `0` for ImageNet and Imagenette) | inside each block |
| `--stochastic-mode` (`depth`) | `model_args.stochastic_mode` (`depth`) | `gradient` is reachable here, measured; see below |
| `--use-gamma`, `--no-use-gamma` | `model_args.use_gamma` (V1 on, V2 off: the model's own) | "Layer scale" |
| `--epochs` (`100`) | `epochs` (`100`) | the cosine spans this many |
| `--batch-size` (`64`) | `batch_size` (`64`) | |
| `--learning-rate` (`0.001`) | `optim_args.lr` (`1e-3`) | peak |
| `--weight-decay` (`0.0001`) | `optim_args.weight_decay` (`1e-4`) | decoupled AdamW, never also an L2 regularizer |
| `--lr-schedule` (`cosine`) | `optim_args.schedule` (`cosine_decay`) | `cosine_decay`, `exponential_decay`, `constant` |
| `--warmup-epochs` (`0`) | `optim_args.warmup_epochs` (`0`) | linear warmup before the cosine; strictly below `epochs` |
| `--patience` (`50`) | `checkpoint_args.early_stopping_patience` (`50`) | early stopping on `val_loss` (`metric_args.watch_metric`) |
| `--seed` (`42`) | `seed` (`42`) | weights, shuffling, augmentation and the splits |
| `--epoch-analysis` (off) | `analysis_args.epoch_analysis_every` (`0`) | N epochs between the data-free analyses |
| `--model-analysis`, `--no-model-analysis` (on) | `analysis_args.model_analysis` (`true`) | the end-of-run `ModelAnalyzer` into `model_analysis/` |
| `--conformal-alpha [ALPHA]` (off) | `analysis_args.conformal_alpha` (null: off) | a value in (0, 1); it fits the sets on the whole test split |
| `--output-dir`, `--experiment-name` | `out` (`auto` in the config) | a path, or `auto` for a new name under `results/`; a name that already holds a run is refused |
| `--gpu` | `devices` (a GPU index inside the visible ones), or `CUDA_VISIBLE_DEVICES` | see "GPU selection" |
| `--label-smoothing` (`0.0`) | none | see below |

The recipe's values are the old scripts' defaults, line for line (`train/api/recipes.py` cites the line of each), and
`tests/test_train/test_api/test_the_imagenet_and_imagenette_recipes.py` pins them against the values frozen from the `common.py` that plan 0cf2bb0d deleted. None of them
was measured for this model, and some are arguable (a weight decay of `1e-4` is small for AdamW on a ConvNeXt, a patience of 50 cannot fire in a short
run, there is no warmup by default). They are kept so the runs measure what a user got; a change to any default belongs to a measured comparison.

## What the front door does not offer, and what differs

- **No label smoothing (`--label-smoothing`).** The old flag was an opt-in loss (`SmoothedSparseCategoricalCrossentropy`, defined in the `common.py` that plan 0cf2bb0d deleted, default 0). The task builds a plain `SparseCategoricalCrossentropy(from_logits=True)` and has no key to change it
  (`test_the_loss_the_task_builds_has_no_smoothing` pins that). The measured effect of the old flag (5 epochs, seed 42, `a = 0.1`, runs 4a and 4b
  below) was no attributable accuracy change on CIFAR-10 (0.7174 inside the 0.7150 to 0.7255 band of the unsmoothed runs), +0.7 to +1.2 points top-1
  and about +1.5 points top-5 on CIFAR-100 (borderline against the 0.5-point run noise), and a clear calibration change: the most confident
  predictions cap near 0.97, the models become under-confident, ECE 0.0866 against 0.012 to 0.0136 (CIFAR-10) and 0.0965 against 0.0436 to 0.0552
  (CIFAR-100). Whether smoothing pays off at more epochs is not measured, and nothing in the recipe depended on it.
- **`stochastic_mode=gradient` is not the recipe, and the config does not carry it; it is a model argument.** The old flag was one of the two
  regularizers of the comparison driver (below). `model_args.stochastic_mode=gradient` reaches the same model constructor and trains (a 1-epoch probe
  on CPU ran to the end in plan 0cf2bb0d step 9). The driver that trained the two modes under one seed and compared them is deleted: run the command
  twice with `model_args.stochastic_mode=depth` and `=gradient` and the same `seed`, and compare the two `results_summary.json`.
- **No step-based training.** The task trains in epochs only; `data.max_samples` makes an epoch short.
- **MNIST is not augmented by the recipe** (the old pad-4 random crop without a flip has no preset in `train.common.image_augment`, so the recipe's
  `transform_args.augment` for MNIST is `none`); CIFAR-10 and CIFAR-100 get `flip_pad_crop`, the old crop plus flip. The MNIST input is repeated to
  three channels as before.
- **The run directory and the summary are the task's**: the one layout shared by every task (`task.json`, `config.json`, `config_requested.json`,
  `run.log`, `training_log.csv`, `best_model.keras`, `final_model.keras`, `results_summary.json`, `visualizations/`, `model_analysis/`,
  `checkpoints/`). Its keys are listed in `src/train/README.md`; the old per-script key table is not carried. A failed step raises and the run exits
  non-zero. `resume_interrupted=true`, `python -m train predict` and `export`, and `init=<run>` are new and are described there.
- **A reused `out` is refused** as the old `--experiment-name` was, before anything is written.

The recipe selects on `val_loss` (inherited from the PowerMLP trainer, not a measured preference), keeps the cosine over the whole run
(`steps_per_epoch = n_train // batch_size`, the incomplete last batch dropped), turns on `TerminateOnNaN` and checks the untrained loss against
`ln(num_classes)` before `fit`. The data protocol is the old one: a seeded held-out slice of train selects, the dataset's own test split scores the
best checkpoint once, and the per-channel mean and std of the dataset standardize every split. ImageNet selects on `data.holdout_per_class` images per
class taken out of train, the official 50,000 val images are the test set, and a random-resized crop and flip are the train augmentation.

---

## Geometry: `strides` is one knob

The stem is a `strides x strides` convolution at stride `strides` with `"valid"` padding (`"same"` when `strides == 1`), giving `n // strides`; every
downsample between stages is `"same"`, giving `ceil(n / strides)`. There is no separate stem stride.

| Input | Stages | `strides` | Feature map per stage |
|---|---|---|---|
| 32x32 | 4 | 2 (default) | 16, 8, 4, 2 |
| 32x32 | 4 | 4 | 8, 2, 1, 1 |
| 32x32 | 2 (`cifar10` variant) | 2 (default) | 16, 8 |
| 32x32 | 2 (`cifar10` variant) | 4 | 8, 2 |
| 28x28 (MNIST) | 4 | 2 (default) | 14, 7, 4, 2 |
| 28x28 (MNIST) | 2 (`cifar10` variant) | 2 (default) | 14, 7 |
| 28x28 (MNIST) | 4 | 4 | 7, 2, 1, 1 |
| 224x224 (ImageNet) | 4 | 4 (ImageNet default) | 56, 28, 14, 7 |

`model_args.strides=4` builds and trains on 32x32 four-stage models, but the last two stages run on a single pixel, so the spatial mixing of the
depthwise convolution there is degenerate. The default 2 gives the usual `32 -> 16 -> 8 -> 4 -> 2` schedule for `tiny/small/base/...` and no stage
below 2x2 on any of the three small datasets.

## Layer scale and the stochastic modes

The V1 block's layer scale starts at `1e-6`, as in the ConvNeXt paper (arXiv 2201.03545, Table 5) and in
`facebookresearch/ConvNeXt`, and has no constraint and no penalty (before plan 98b866fb step 10b it started at
1.0, was clipped to `[1e-6, 1.0]` and carried an L2 of `1e-5`). Measured cost at the short schedule of the deleted script (plan 0cf2bb0d):
the v1 script (deleted, plan 0cf2bb0d) on CIFAR-10 with the `cifar10` variant for 20 epochs, seeds 42 and 43, best `val_accuracy` on
the 5,000-image selection split 0.855 and 0.850 with the old block, 0.817 and 0.815 with the paper's, so 3.8 and
3.5 points lower (test accuracy 2.5 and 1.0 points lower). The final mean layer scales per block are 0.06 to 0.18 against 0.57 to
0.95 before: the paper's initial value is meant for a 300-epoch schedule with a 20-epoch warmup, and a 20-epoch cosine
at `1e-3` has not grown them yet. The paper's setting is kept and nothing restores the old one. A checkpoint saved
before the change loads and predicts exactly as before; fine-tuning it trains under the current rule (no cap, no
floor, no L2). Evidence: plan `scratch_step10b/gpu_effect_legacy.txt`.

`model_args.use_gamma` is the key of this section. The V2 block has no layer scale by default (plan 98b866fb step 10c): the ConvNeXt V2 paper (arXiv 2301.00808, "LayerScale becomes
unnecessary when GRN is applied and can be removed") and `facebookresearch/ConvNeXt-V2` `models/convnextv2.py` have none, and
the GRN `gamma` and `beta` start at zero (`models/utils.py`), so a fresh GRN returns its input exactly and a fresh V2 branch is a plain
inverted MLP. Before the change the V2 block started a layer scale at 1.0, clipped it to `[1e-6, 1.0]`, added an L2 of `1e-5` to
it and started the GRN `gamma` at ones. `model_args.use_gamma=true` on a V2 model builds V1's layer scale (starts at `1e-6`, no cap, no
penalty). `config.json` and `results_summary.json` record the resolved `use_gamma`. A V2 checkpoint saved before the change
rebuilds the layer scale its own config recorded (`use_gamma: true`) and predicts exactly as before; one that depended on the old
default without recording it is refused at load by the layer's name, and the model's `pretrained=` path refuses it naming
`use_gamma`. Fine-tuning such a file trains under the current rule (no cap, no floor, no L2).

Measured cost of the V2 change at the short schedule of the deleted script (plan 0cf2bb0d): the v2 script (deleted, plan 0cf2bb0d) on CIFAR-10 with the `cifar10` variant for 20
epochs (the first 30-epoch run projected above the protocol's 0.40 hour per run and was cut to 20 in every arm), seeds 42 and 43,
best `val_accuracy` on the 5,000-image selection split 0.842 and 0.846 with the old block (layer scale 1.0, capped, L2, GRN gamma
ones), 0.847 and 0.834 with the paper's, so +0.5 and -1.1 points (mean -0.3, the two signs differ: not attributable at the
1-point rule); test accuracy of the best weights 0.840 and 0.833 against 0.836 and 0.818. Unlike V1 (above), V2 pays nothing
measurable for dropping the layer scale, which is the paper's finding for V2. Evidence: plan `scratch_step10c/gpu_effect_legacy.txt`.

### `stochastic_mode`: `depth` vs `gradient`

Both are threaded to the model constructor and are two different regularizers, not two implementations of the same one:

- **`depth` -> `StochasticDepth`**: per-sample Bernoulli drop of the entire residual branch with the `/keep_prob` rescale (classic drop path).
- **`gradient` -> `StochasticGradient`**: forward-identity; only the gradient through the branch is stochastically `stop_gradient`-ed.

The one measured pair (history, of the deleted script and its comparison driver, plan 0cf2bb0d): CIFAR-10, `cifar10` variant, V1, 5 epochs, seed 42,
`gradient` reached test accuracy 0.7052 against the mean 0.7231 of two `depth` seeds (1.8 points lower, about 3.6 times the seed spread of 0.49) at
about 12% slower steady epochs (run 3c below). That is one pair at one short schedule: it is not a claim about which mode is better.

---

## GPU selection

**`CUDA_VISIBLE_DEVICES` exported in the shell is the supported control**, and `devices=<index>` picks a GPU inside the visible ones; there is no
`--gpu` flag. The check is in the record: the summary stores `gpu_name` and `tf_visible_devices` (what TensorFlow actually used) next to
`cuda_visible_devices`, and the run log names them before data loading. Without either control, memory growth is enabled on every visible GPU;
training is single-device.

---

---

## The MAE trainer (`train_convnext_v2_mae.py`): NOT normalized

`train_convnext_v2_mae.py` (MAE self-supervised pretraining, then two fine-tuning stages) was
left untouched by the audit that normalized V1/V2 (whose scripts were then replaced by the run configs above, plan 0cf2bb0d). It is out of scope of every contract above:
none of the run-directory, summary, validation-split or schedule statements of the config sections above applies
to it. Known issues, read off the code:

- **Test-set validation.** `validation_data=(x_test, ...)` drives early stopping and the
  checkpoints in all three `fit` calls (pretraining and both fine-tuning stages), so the
  reported test accuracy was selected on itself.
- **No run-directory contract.** No `--output-dir` / `--experiment-name`, no `config.json`, no
  `results_summary.json`, no reused-name refusal; the directory is
  `results/mae_convnext_<dataset>_<variant>_<timestamp>` (CWD-relative), and the callbacks nest
  extra timestamped directories inside it. The summary is free text (`training_summary.txt`).
- **Analyzer default on.** `create_callbacks` is called without `include_analyzer=False`, so the
  per-epoch `EpochAnalyzerCallback` runs on the MAE model and on both classifier stages.
- `--run-analysis` is `store_true` with `default=True`, so it is a no-op; only `--no-analysis`
  does anything. `--gpu` comes from the shared base parser.
- The fine-tune classifier calls the encoder with `training=False`, so the "unfrozen" stage
  trains with drop path and dropout disabled.
- `--strides` still defaults to 4 here, unlike the recipe (2 on CIFAR and MNIST, measured
  10.6 points better on CIFAR-10; see "Choosing strides"), so its geometry and its numbers are
  not comparable to the config's at default flags.

Use it as research code; do not read its numbers as comparable to the V1/V2 runs of the config.

---

## Tests

Scoped to what this package touches (never run the full suite; see the repository `AGENTS.md`):

```bash
# the recipes of the ImageNet and Imagenette families against the frozen values of the deleted scripts, and one optimizer step of each
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_the_imagenet_and_imagenette_recipes.py -q

# the classification run end to end, and the hooks it pins
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_image_classification_end_to_end.py -q

# the config commands of the documents reach the run claim
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_train/test_api/test_the_readme_commands_run_to_the_claim.py -q
```

The model's own tests are in `tests/test_models/test_convnext/`. The old `tests/test_train/test_convnext/` (the script's CLI contract, its tiny
end-to-end run, the schedule, split and geometry guards, and the `SmoothedSparseCategoricalCrossentropy` tests) was deleted with the script (plan 0cf2bb0d).

---

## History: measured results of the deleted scripts

Every number below was copied from a `results_summary.json` (or the run's `training_log.csv`) written by the deleted ConvNeXt scripts (plan 0cf2bb0d), the
trainers of the two versions that the Command column calls `v1` and `v2` (the `train_convnext_v1` and `train_convnext_v2` scripts, deleted by plan 0cf2bb0d),
at the code state named in the row. `results/` is untracked, so the run directory is named for each row. No run since has repeated them; the front door's
own parity with these scripts on CIFAR-10 (`convnext_v1/cifar10`, `convnext_v2/cifar10`, 20 epochs, three seeds each) is the "Parity" block of
`src/train/README.md` (PASS for both: API minus legacy -0.0025 and +0.0061 on the best `val_accuracy`, within each family's own spread). Numbers from earlier
code states are kept only when labelled as such.

| Run | Command (GPU 0, RTX 4090, seed 42 unless the command says otherwise) | Test acc | Test loss | ECE | Epoch times (s) | Notes |
|---|---|---|---|---|---|---|
| `convnext_v1_cifar10_cifar10_iter1_run1` | `v1 --dataset cifar10 --variant cifar10 --epochs 5` (2.23M params, strides 4, feature maps 8x8 then 2x2, batch 64, cosine 1e-3) | 0.6148 | 1.0911 | 0.0124 | 84.0, 13.1, 11.9, 12.2, 12.4 | Code state of the iteration-1 audit. Val acc 0.6078. Best epoch = last epoch (5), loss still falling. Wall 198 s: fit 138 s, post-fit 41 s. |
| `convnext_v1_cifar10_cifar10_strides2_iter2_run2a` | `v1 --dataset cifar10 --variant cifar10 --epochs 5 --strides 2` (2.00M params, 2,004,586, feature maps 16x16 then 8x8, depths 5, 5, dims 96, 192, batch 64, cosine 1e-3, 703 steps per epoch) | 0.7206 | 0.8134 | 0.0136 | 63.7, 13.6, 13.7, 14.0, 14.3 | Code state HEAD after `25e4afc84`. Val acc 0.7154, fit 124.0 s. Best epoch = last epoch (5). Paired with run 1 in "Choosing strides". |
| `convnext_v2_cifar10_cifar10_strides2_iter2_run2b` | `v2 --dataset cifar10 --variant cifar10 --epochs 5 --strides 2` (2.02M params, 2,016,106, feature maps 16x16 then 8x8, depths 5, 5, dims 96, 192, batch 64, cosine 1e-3, 703 steps per epoch) | 0.7098 | 0.8386 | 0.0084 | 73.8, 14.7, 15.1, 15.3, 15.3 | Code state HEAD after `25e4afc84`. Val acc 0.7136, fit 139.0 s. Best epoch = last epoch (5). The 1.1-point gap to 2a is one seed each and not attributable to V1 versus V2. |
| `convnext_v1_cifar10_cifar10_seed43_iter3_run3a` | `v1 --variant cifar10 --dataset cifar10 --epochs 5 --seed 43 (default strides 2)` | 0.7255 | 0.8009 | 0.0117 | 63.9, 13.7, 14.4, 14.3, 14.5 | Seed 43. Against 2a (seed 42) only the seed differs: 0.5 points test accuracy, 1.2 points val accuracy. Code state HEAD after 21fe4af47. |
| `convnext_v1_cifar10_cifar10_gradient_iter3_run3c` | `v1 --variant cifar10 --dataset cifar10 --epochs 5 --stochastic-mode gradient --no-model-analysis` | 0.7052 | 0.8452 | 0.0169 | 64.8, 15.7, 15.7, 15.7, 15.7 | Gradient mode: 1.8 points below the mean of the two depth-mode seeds (0.7231), about 3.6 times the seed spread of 0.49, and about 12% slower steady epochs. Code state HEAD after 21fe4af47. |
| `convnext_v1_cifar10_cifar10_bs256_iter3_run3d` | `v1 --variant cifar10 --dataset cifar10 --epochs 5 --batch-size 256 --learning-rate 2e-3 --no-model-analysis` | 0.6677 | 0.9505 | 0.0136 | 56.8, 7.6, 7.5, 7.7, 7.7 | 175 steps per epoch: steady epochs 1.85x faster, 5.5 points worse at equal epochs; fit wall time only 27% shorter because about 50 s is the fixed compile. Code state HEAD after 21fe4af47. |
| `convnext_v1_cifar10_cifar10_warmup1_iter3_run3e` | `v1 --variant cifar10 --dataset cifar10 --epochs 5 --warmup-epochs 1 --no-model-analysis` | 0.7150 | 0.8197 | 0.0165 | 73.1, 14.0, 14.0, 14.5, 14.2 | One warmup epoch (lr at epoch start 1e-8, 1e-3, 8.55e-4, 5.05e-4, 1.55e-4). Within noise of the no-warmup runs; epoch 1 about 9 s slower. Code state HEAD after 21fe4af47. |
| `convnext_v1_cifar10_cifar10_warmup1_iter3_run3e2` | `same command as run 3e, run again after the figure fixes` | 0.7208 | 0.8108 | 0.0120 | 73.6, 14.1, 14.2, 14.4, 14.3 | Same seed and command as 3e: 0.7208 vs 0.7150, so identical-seed GPU runs differ by about 0.6 points. |
| `convnext_v1_cifar100_cifar10_iter3_run3b` | `v1 --variant cifar10 --dataset cifar100 --epochs 5` | 0.3905 (top-5 0.6921) | 2.4209 | 0.0552 | 65.1, 14.3, 14.7, 14.9, 14.3 | CIFAR-100, 5 epochs, before the 100-class figure fixes (its per-class and confusion figures were unreadable). |
| `convnext_v1_cifar100_cifar10_iter3_run3b2` | `same command as run 3b, run again after the figure fixes` | 0.3851 (top-5 0.6916) | 2.4093 | 0.0436 | 65.2, 14.5, 14.8, 14.6, 14.8 | Same seed and command as 3b: 0.3851 vs 0.3905. Figures readable (worst/best 15 classes, confusion pairs, CIFAR-100 names). |
| `convnext_v1_cifar10_cifar10_ls01_iter4_run4a` | `v1 --variant cifar10 --dataset cifar10 --epochs 5 --label-smoothing 0.1` | 0.7174 | 1.1432 | 0.0866 | 63.4, 14.1, 14.4, 14.3, 14.2 | Label smoothing 0.1, code state HEAD after d3ceb1de3. Accuracy is inside the 0.7150-0.7255 band of the unsmoothed runs (no attributable change). The loss (smoothed target, not comparable with the unsmoothed rows) and the ECE 0.0866 (about 7x the unsmoothed 0.012-0.0136, an under-confident model) are the visible effects. |
| `convnext_v1_cifar100_cifar10_ls01_iter4_run4b` | `v1 --variant cifar10 --dataset cifar100 --epochs 5 --label-smoothing 0.1 --no-model-analysis` | 0.3972 (top-5 0.7072) | 2.8060 | 0.0965 | 64.1, 14.5, 14.8, 14.5, 14.9 | Label smoothing 0.1 on CIFAR-100 against 3b/3b2 (0.3905 / 0.3851 top-1, 0.6921 / 0.6916 top-5): top-1 +0.7 to +1.2 points, top-5 +1.5 points (borderline against the 0.5-point run noise), ECE 0.0965 vs 0.0552 / 0.0436. Loss not comparable. |
| `convnext_v1_mnist_cifar10_iter4_run4c` | `v1 --variant cifar10 --dataset mnist --epochs 3 --no-model-analysis` | 0.9924 | 0.0367 | 0.0014 | 66.6, 16.9, 16.9 | First MNIST run of the normalized trainer: 28x28 at the default strides 2 gives 14x14 then 7x7 maps; epoch 1 66.6 s (XLA compile), steady 16.9 s. |
| `convnext_v2_cifar10_tiny_iter4_run4d` | `v2 --variant tiny --dataset cifar10 --epochs 2 --no-model-analysis` | 0.4477 | 1.5718 | 0.0313 | 135.1, 27.2 | First 4-stage run (27.9M params, maps 16, 8, 4, 2; V2 at the final code state). Two epochs only: epoch 1 135.1 s (XLA compile of the larger step), steady 27.2 s. |

Seed and run-to-run noise: two runs that differ only in the seed (2a vs 3a) differ by 0.5 points of test accuracy, and two runs with the identical seed and command (3b vs 3b2, 3e vs 3e2) by 0.5 to 0.6 points (GPU non-determinism). The identical-seed re-runs also moved the ECE (3b 0.0552 vs 3b2 0.0436), so ECE differences of about 1 point are not attributable either. Differences below about 1 point in this table are not attributable. The strides effect (run 1 vs 2a, 10.6 points) and the batch-256 loss (5.5 points) are far outside that band; the V1 vs V2 gap (1.1 points) and warmup are not.

Reading the epoch times: epoch 1 is much slower than the rest because the XLA-compiled train step
is built on the first batch, and it is not step time (steady state is 17 to 18 ms per step at batch
64), so per-epoch cost comparisons use epochs 2 onward. Only the run-1 row predates the fix described
next (it used 704 steps per epoch); every later row uses 703.

**First epoch (measured, GPU 0, 2-epoch probes on the full CIFAR-10 data, cifar10 variant, batch
64, seed 42, `findings/iter2-f1-epoch1.md`).** Keras compiles the train step with XLA by default
here. The first epoch cost 80.5 s against 12.1 s for the second, in two parts: 47.5 s before the
first train step returned (the XLA compile of the whole step) and 20.7 s at the very last step of
the epoch, when the incomplete 8-sample batch (45000 % 64) forced a second compile. The train
pipeline therefore drops the incomplete last batch (`steps_per_epoch = n_train // batch_size`, 703
here; the pool is reshuffled every epoch so no sample is permanently left out), which brought epoch
1 to 58.0 s. What remains is the one-time compile of the first step, about 45 s, and it is a fixed
cost of the run, not a per-epoch one. Ruled out by measurement: the input pipeline (0.4 s to the
first batch on CPU, 0.6 s per epoch), the end-of-epoch validation (0.2 s), cuDNN autotuning
(`TF_CUDNN_USE_AUTOTUNE=0` and `XLA_FLAGS=--xla_gpu_autotune_level=0` left the first step at 46.5 s
and 44.8 s), and turning XLA off (`jit_compile=False`: 30 s to the first step but 89 ms per step
for the whole run, five times slower). GPU utilization is about 1 percent during the compile and
15 to 20 percent in steady state (a small model at batch 64 is launch bound, not compute bound).

The console progress bar's train metrics are a second average of the running mean and read
lower than `training_log.csv` (epoch 1: bar 0.3152 vs CSV 0.3709 accuracy); the CSV, the summary and
the dashboard are the reference.

### Choosing strides

The default of the deleted script (and the recipe's, for CIFAR and MNIST) changed from 4 to 2 on one paired measurement (CIFAR-10, `cifar10` variant, V1,
5 epochs, seed 42, batch 64, cosine 1e-3, GPU 0):

| Run directory | `strides` | Feature maps | Params | Test acc | Test loss | Steady epoch |
|---|---|---|---|---|---|---|
| `results/convnext_v1_cifar10_cifar10_iter1_run1` | 4 | 8x8, 2x2 | 2,229,226 | 0.6148 | 1.0911 | about 12.4 s |
| `results/convnext_v1_cifar10_cifar10_strides2_iter2_run2a` | 2 | 16x16, 8x8 | 2,004,586 | 0.7206 | 0.8134 | about 13.9 s |

That is +10.6 accuracy points and -0.28 test loss for about 12 percent more time per steady
epoch (epochs 2 to 5, mean) and 10 percent fewer parameters. It is a single seed per arm; seed
noise is measured separately (the run-3a repeat of the strides-2 arm), and a gap this size is far
above any plausible seed spread but is not a statement about differences of a point or two. The two
runs were measured at slightly different code states (run 1 before the LR log point moved, the
`drop_remainder` pipeline change and the step count 704 to 703; run 2a after them); none of those
changes what is trained beyond 8 dropped samples per epoch, so the pairing holds to that extent.
What is not measured: 4-stage variants (only the `cifar10` variant was paired), CIFAR-100, MNIST,
and longer runs. Pass `model_args.strides=4` to reproduce the old default.
