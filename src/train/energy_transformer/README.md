# energy_transformer - Energy Transformer classification and masked-completion training

The Energy Transformer (`dl_techniques.models.vision.energy_transformer`, Hoover et al., NeurIPS 2023; variants `et_tiny`, `et_small`, `et_base`; model README
`src/dl_techniques/models/vision/energy_transformer/README.md`) replaces the stack of transformer blocks by one block that defines a scalar energy over the token states and runs `T` steps of gradient descent
on it. Two tasks of `python -m train` train it, each from a run config: the classifier (`image_classification`, family `energy_transformer`) and the masked-completion pretraining (`pretrain`, family
`et_mim`). The two scripts and the shared module that lived here were deleted; this directory now holds only this README. The keys of each task are `python -m train <task>`; the reference is
`src/train/README.md`, whose section "The BEiT, Energy Transformer and DINO scripts, flag by flag" holds the same tables with the other two families.

## The commands

```bash
# Classifier: et_tiny on Imagenette, 200 epochs at batch 128, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/energy_transformer_imagenette.yaml

# Masked completion: et_tiny on Imagenette, 100 epochs at batch 32
MPLBACKEND=Agg .venv/bin/python -m train pretrain config=src/train/configs/pretrain/et_mim_imagenette.yaml

# Smoke run of the classifier: 512 samples, 2 epochs
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/energy_transformer_imagenette.yaml epochs=2 data.max_samples=512 out=results/et_smoke
```

Both configs set `out: auto`, the model (`energy_transformer/et_tiny`, `et_mim/et_tiny`) and `data.dataset: imagenette`. Every other value is the recipe's. Classifier: AdamW at 5e-4, weight decay 0.05, 2 warmup
epochs, a global gradient clip of 1.0, 12 energy steps, dropout 0, patience 15; epochs 200 and batch 128 differ on purpose from the old defaults (100 and 32) and are the `vit` recipe's. Pretraining: the same
optimizer, 100 epochs at batch 32, 224 px at patch 16, `data.mask_ratio` 0.5 of the patches in the loss and `data.mask_token_frac` 0.9 of those hidden in the input. A classifier starts from a pretrain run with
`init=<the pretrain run's directory>` (the trunk is copied by name, the decoder dropped, the head fresh); the Energy Transformer's position table is not resampled, so the two runs must share the image size and patch.

## Keys that replace the old flags

Flags both scripts had: `--dataset` is `data.dataset`; `--image-size` is `transform_args.image_size`; `--batch-size`, `--epochs`, `--seed` keep their names; `--validation-split` and `--max-samples` are
`data.validation_split` and `data.max_samples`; `--learning-rate`, `--optimizer`, `--lr-schedule`, `--warmup-epochs`, `--weight-decay` are `optim_args.lr`, `.optimizer`, `.schedule`, `.warmup_epochs`,
`.weight_decay`; `--early-stopping-patience` is `checkpoint_args.early_stopping_patience`; `--output-dir` and `--experiment-name` are `out`; `--gpu` is `devices` or `CUDA_VISIBLE_DEVICES`.

| Old flag (script) | New key | Status |
|---|---|---|
| `--variant` (`tiny`) | `model=energy_transformer/et_tiny`, `et_small`, `et_base`; `model=et_mim/<the same>` | renamed value, same variant |
| `--patch-size` | `model_args.patch_size` (classifier), `data.patch_size` (`pretrain`) | renamed; auto is 4 on a side of at most 32 px that 4 divides, 16 otherwise; a patch that does not tile the side is refused before the run |
| `--num-steps` (`12`) | `model_args.num_steps` | renamed key, same value |
| `--dropout-rate` (`0.0`) | `model_args.dropout_rate` | renamed key, same value (classifier) |
| `--gradient-clipping` (`1.0`) | `optim_args.global_clipnorm` | renamed key, same value; a null clip is refused because the unrolled descent needs it |
| `--no-augmentation` | `transform_args.augment=none` (classifier), `transform_args.augment=false` (`pretrain`) | renamed |
| `--mask-ratio` (`0.5`), `--mask-token-frac` (`0.9`) | `data.mask_ratio`, `data.mask_token_frac` | renamed keys, same value; refused for `beit_mim` |
| `--pretrained-encoder` | `init=<a pretrain run's directory>` | renamed; `model_args.pretrained` other than false is refused |
| `--max-steps` | none | not offered: `data.max_samples` caps the train pool, and `debug_args.smoke=true` runs one epoch on at most 512 samples |
| `--num-classes` | none | not a key: the dataset has its own |

## Refused or not carried over

- **Classifier `model_args`:** `kernel_regularizer`, `include_top`, `name` and `use_shared_relative_position_bias` are refused by name with their reasons (the constructor does not take them). An SGD weight decay
  is refused because the factory builds no penalty.
- **Masks:** the old masked-completion script drew its selection and test masks from a shared stateful generator, so the same weights scored a different `val_loss` each pass (0.37 percent spread over four passes
  on CPU); the task fixes them, keyed on the seed, the split and the row.
- **Export:** `python -m train export` refuses `tflite` for an Energy Transformer classifier and for `et_mim`; `keras`, `saved_model` and `onnx` are written.

## Results and files

Each run writes the run directory of every task (`config.json`, `config_requested.json`, `run.log`, `training_log.csv`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`,
`visualizations/`, `checkpoints/`; `src/train/README.md`, "The run directory"). While `analysis_args.figures` is true, an Energy Transformer run also writes `visualizations/energy_trace.csv`: the energy descent of one
fixed selection batch, one row per epoch. The classifier is chosen on `val_accuracy`, the pretraining on `val_loss` of a held-out slice of train, and the test split is scored once after training. History: the Phase 4h gate
(a pretrain source, the classifier from it and from scratch) is in `src/train/README.md`, "Measured: the Phase 4h gate"; its Energy Transformer arm started from the source and did not beat scratch, and the
README reports it.
