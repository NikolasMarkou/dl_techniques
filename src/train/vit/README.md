# vit - Vision Transformer classification training

`ViT` (`dl_techniques.models.vision.vit`; scales `vit_pico`, `vit_tiny`, `vit_small`, `vit_base`, `vit_large`, `vit_huge`; model README `src/dl_techniques/models/vision/vit/README.md`) is trained
on CIFAR-10, CIFAR-100, Imagenette, MNIST or ImageNet-1k by the `image_classification` task of `python -m train` (`src/train/api/tasks/image_classification.py`), from the run config
`src/train/configs/image_classification/vit_cifar10.yaml`. The per-model script and its flags were deleted; this directory now holds only this README, which maps the old
flags to the keys of the task. The keys, their types and defaults are `python -m train image_classification`; the full reference is `src/train/README.md`.

## The command

```bash
# The config: vit_pico on CIFAR-10, the recipe's 50 epochs at batch 128, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/vit_cifar10.yaml

# A larger scale on CIFAR-100, a named run
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/vit_cifar10.yaml model=vit/vit_small data.dataset=cifar100 out=results/vit_small_cifar100

# Smoke run: 512 samples, 2 epochs
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/vit_cifar10.yaml epochs=2 data.max_samples=512 out=results/vit_smoke
```

The config sets three keys: `out: auto`, `model: vit/vit_pico` and `data.dataset: cifar10`. Every other value is the recipe's (`src/train/api/recipes.py`, which carries the old script's values): 50 epochs,
batch 128, AdamW at a peak 3e-4, cosine decay, 5 warmup epochs, weight decay 0.05, a global gradient clip of 1.0, patience 15 on `val_accuracy`, seed 42, dropout 0.1 and attention dropout 0.1, and the
`cifar_light` augmentation on CIFAR. A key on the command line wins over the file. `python -m train image_classification` with no keys prints the key list and starts nothing. Choose the GPU with
`CUDA_VISIBLE_DEVICES`; one GPU job at a time.

## Keys that replace the old flags

| Old flag (default) | New key | Status |
|---|---|---|
| `--dataset` (`cifar10`) | `data.dataset` | same value in the config; the task also takes `mnist` and `imagenette` (new rows, `src/train/README.md` "Recipes on ImageNet and Imagenette") |
| `--variant` (`vit_pico`) | `model=vit/<variant>` | same value |
| `--image-size`, `--patch-size` (auto) | `transform_args.image_size`, `model_args.patch_size` | same rule: patch 4 on a side of at most 32 px that 4 divides, 16 otherwise; a patch that does not tile the side is refused before the run |
| `--dropout`, `--attention-dropout` (`0.1`) | `model_args.dropout_rate`, `model_args.attention_dropout_rate` | renamed keys, same value |
| `--epochs`, `--batch-size` (`50`, `128`) | `epochs`, `batch_size` | same value |
| `--learning-rate`, `--weight-decay` (`3e-4`, `0.05`) | `optim_args.lr`, `optim_args.weight_decay` | renamed keys, same value |
| `--optimizer` (`adamw`), `--lr-schedule` (`cosine_decay`), `--warmup-epochs` (`5`) | `optim_args.optimizer`, `optim_args.schedule`, `optim_args.warmup_epochs` | renamed keys, same value; the task also takes `adam` and `rmsprop` |
| `--early-stopping-patience` (`15`) | `checkpoint_args.early_stopping_patience` | renamed key, same value |
| `--success-threshold` (auto) | `metric_args.success_threshold` | renamed key; auto is twice chance, kept between 0.05 and 0.95, as before |
| `--no-augmentation` | `transform_args.augment=none` | renamed key; on ImageNet and Imagenette the loader's random-resized-crop and flip stay on (no key turns them off) |
| `--validation-split`, `--max-samples`, `--holdout-per-class` | `data.validation_split`, `data.max_samples`, `data.holdout_per_class` | renamed keys, same meaning (`data.holdout_per_class` is ImageNet only) |
| `--imagenet-root`, `--devkit-dir` | `data.imagenet_root`, `data.devkit_dir` | renamed keys |
| `--conformal-alpha` (`0.1`, ImageNet), `--no-conformal` | `analysis_args.conformal_alpha` | new default: null, off; a value in (0, 1) turns the sets on for any dataset |
| `--output-dir`, `--experiment-name` | `out` | a path, or `auto` for a new name under `results/`; a name that already holds a run is refused |
| `--seed` (`42`) | `seed` | same value |
| `--gpu` | `devices`, or `CUDA_VISIBLE_DEVICES` | the shell export is the supported control |
| `--pretrained` (a `.keras` path) | `init=<a python -m train run directory>` | refused as written: `model_args.pretrained` other than false is rejected; `init` copies the weights of an earlier run (a `dino` run can seed a `vit`) |
| `--num-classes`, `--monitor-every` | none | not keys: the dataset has its own classes; the figures follow the task's cadence and `analysis_args.figures=false` turns them off |

## Not carried over

- **A `.keras` weights file as the start.** The old flag took a bare file; `init` takes a run directory with its `task.json`, so the architecture is checked before the first weight is copied.
- **Conformal sets by default.** They are off unless `analysis_args.conformal_alpha` is given.
- **A choice of loss.** The task builds a plain sparse cross-entropy on logits, as the old script did; there is no key for smoothing.

## Results and files

A run writes the run directory of every task: `config_requested.json`, `config.json`, `run.log`, `training_log.csv`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`,
`visualizations/` (the dashboard, the confusion matrix and the per-class and calibration figures), `model_analysis/` and `checkpoints/` (`src/train/README.md`, "The run directory"). The best epoch is
chosen on `val_accuracy` of a held-out slice of train; the dataset's test split is scored once after training. A run that ends below its success bar exits 1.
`resume_interrupted=true` continues a killed run, and `python -m train predict` and `python -m train export` read the run directory.

## History: measured parity of the deleted script

On `vit_pico`, CIFAR-10, 10 epochs, three seeds each, the means of the task and of the old script differed by less than a tolerance taken from the old script's own run-to-run spread
(`src/train/README.md`, "Parity"). That says no difference larger than the machine's repeat noise, not equality. The ImageNet recipe (50 epochs, a week or more on the one GPU) was not run.
