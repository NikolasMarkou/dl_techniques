# resnet - ResNet classification training

`ResNet` (`dl_techniques.models.vision.resnet`; variants `resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`; model README `src/dl_techniques/models/vision/resnet/README.md`) is trained on
ImageNet-1k, Imagenette, CIFAR-10, CIFAR-100 or MNIST by the `image_classification` task of `python -m train` (`src/train/api/tasks/image_classification.py`), from the run config
`src/train/configs/image_classification/resnet_imagenet.yaml`. The per-model script, which read ImageNet only, was deleted; this directory now holds only this README. The keys, their
types and defaults are `python -m train image_classification`; the full reference is `src/train/README.md`.

## The command

```bash
# The config: resnet50 on ImageNet-1k, 100 epochs at batch 256 (about two weeks; NOT RUN, see src/train/README.md)
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/resnet_imagenet.yaml

# resnet18 on Imagenette, the recipe's 200 epochs at batch 128 and a peak lr of 0.05, a named run
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/resnet_imagenet.yaml model=resnet/resnet18 data.dataset=imagenette out=results/resnet18_imagenette

# Smoke run on Imagenette: 512 samples, 2 epochs
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/resnet_imagenet.yaml model=resnet/resnet18 data.dataset=imagenette epochs=2 data.max_samples=512 out=results/resnet_smoke
```

The config sets `out: auto`, `model: resnet/resnet50` and `data.dataset: imagenet`. Every other value is the recipe's (`src/train/api/recipes.py`, with the old script's line for each): SGD with momentum
0.9 at a peak 0.1, weight decay 1e-4 applied as an L2 penalty of 5e-5 on convolution and dense kernels (Keras' `L2(l)` has the gradient `2 l w`, so this is the paper's decay), 100 epochs, batch 256, cosine
decay, 5 warmup epochs, patience 15 on `val_loss`, no gradient clip, 224 px, the loader's random-resized-crop and flip plus colour jitter on ImageNet. The Imagenette and CIFAR rows are new (the old
script could not train on them), derived by rules written in `src/train/README.md`; CIFAR images take the CIFAR stem. The ImageNet tree and its devkit are read in place (`data.imagenet_root`).

## Keys that replace the old flags

| Old flag (default) | New key | Status |
|---|---|---|
| `--variant` (`resnet50`) | `model=resnet/<variant>` | same value |
| `--image-size` (`224`) | `transform_args.image_size` | renamed key, same value |
| `--epochs`, `--batch-size` (`100`, `256`) | `epochs`, `batch_size` | same value on ImageNet |
| `--learning-rate`, `--weight-decay` (`0.1`, `1e-4`) | `optim_args.lr`, `optim_args.weight_decay` | renamed keys, same value |
| `--optimizer` (`sgd`), `--lr-schedule` (`cosine_decay`), `--warmup-epochs` (`5`) | `optim_args.optimizer`, `optim_args.schedule`, `optim_args.warmup_epochs` | renamed keys, same value; the task also takes `rmsprop` |
| `--early-stopping-patience` (`15`) | `checkpoint_args.early_stopping_patience` | renamed key, same value |
| `--max-samples`, `--holdout-per-class` | `data.max_samples`, `data.holdout_per_class` | renamed keys, same meaning |
| `--imagenet-root`, `--devkit-dir` | `data.imagenet_root`, `data.devkit_dir` | renamed keys |
| `--no-augmentation` | `transform_args.augment=none` | renamed key; the loader's crop and flip stay on, and no key turns them off |
| `--conformal-alpha` (`0.1`), `--no-conformal` | `analysis_args.conformal_alpha` | new default: null, off; the old script fitted the sets by default |
| `--output-dir`, `--experiment-name` | `out` | a path, or `auto` for a new name under `results/`; a name that already holds a run is refused |
| `--seed` (`42`) | `seed` | same value |
| `--gpu` | `devices`, or `CUDA_VISIBLE_DEVICES` | the shell export is the supported control |
| `--pretrained` | none | refused: `model_args.pretrained` other than false is rejected, and the model has no downloadable weights; `init=<a run directory>` starts from an earlier run |
| `--enable-deep-supervision`, `--no-deep-supervision`, `--deep-supervision-schedule` | none | refused, see below |
| `--num-classes`, `--monitor-every` | none | not keys: the dataset has its own classes; the figures follow the task's cadence and `analysis_args.figures=false` turns them off |

## Not carried over

- **Deep supervision.** The classification task's model has one logits output, which `predict`, `export` and the run record rely on, and the old loss-weight schedule is not offered. A ResNet is trained here
  with its one output.
- **A weight file as the start.** The old `--pretrained` flag was a switch for downloadable weights, which the model does not have; `init=<a run directory>` starts from an earlier run of the task instead.

## Results and files

A run writes the run directory of every task: `config_requested.json`, `config.json`, `run.log`, `training_log.csv`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`,
`visualizations/`, `model_analysis/` and `checkpoints/` (`src/train/README.md`, "The run directory"). The best epoch is chosen on `val_loss` of a held-out slice of train (ImageNet: 10 images per class); the
official 50,000 validation images are the test set, scored once after training. `checkpoint_args.backup_every_steps` bounds the loss of a kill on a long run, and `resume_interrupted=true` continues it.

## History: measured runs of the deleted script

Decay and clip (`resnet18`, Imagenette at 128 px, 30 epochs, a 946-image selection split, RTX 4090): best selection accuracy 0.8150 and 0.8224 with `L2(1e-4)` and a global clip of 1.0 (seeds 42, 43), 0.8478
and 0.8404 with `L2(5e-5)` and no clip; the clip alone cost 3.4 and 1.4 points, the doubled decay changed it by -1.3 and +0.3 points (not attributable). On one ImageNet subset (12,800 images, 50 steps) the
task and the old script agreed on the parameter count (11,699,112), the first four batches and the untrained loss, and differed in the selection loss for a reason that was not established; no parity claim was
made (`src/train/README.md`, "What the `resnet` decay and clip changes did to a run").
