# beit - BEiT classification, tokenizer and masked-image-modelling training

BEiT (`dl_techniques.models.vision.beit`; variants `beit_tiny`, `beit_small`, `beit_base`, `beit_large`; model README `src/dl_techniques/models/vision/beit/README.md`) is a pre-norm Vision Transformer
pretrained by predicting the discrete code ids that a frozen tokenizer gives to masked patches. Three stages train it, each a task of `python -m train` with its own run config: the classifier
(`image_classification`), the stage-0 tokenizer (`beit_tokenizer`, the rotation-trick VQ-VAE, `src/dl_techniques/models/vision/vq_vae_rotation/README.md`) and the masked-image-modelling run (`pretrain`).
The three scripts and the shared module that lived here were deleted; this directory now holds only this README. The keys of each task are `python -m train <task>`; the reference is
`src/train/README.md`, whose section "The BEiT, Energy Transformer and DINO scripts, flag by flag" holds the same tables with the other two families.

## The commands

```bash
# Classifier: beit_base on Imagenette, 200 epochs at batch 128
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/beit_imagenette.yaml

# The tokenizer, then the MIM run that reads it: the second command names the first one's best_model.keras
MPLBACKEND=Agg .venv/bin/python -m train beit_tokenizer config=src/train/configs/beit_tokenizer/vq_vae_rotation_imagenette.yaml out=results/beit_tokenizer_imagenette
MPLBACKEND=Agg .venv/bin/python -m train pretrain config=src/train/configs/pretrain/beit_mim_imagenette.yaml model_args.tokenizer_checkpoint=results/beit_tokenizer_imagenette/best_model.keras

# Smoke run of the classifier: 512 samples, 2 epochs
MPLBACKEND=Agg .venv/bin/python -m train image_classification config=src/train/configs/image_classification/beit_imagenette.yaml model=beit/beit_tiny epochs=2 data.max_samples=512 out=results/beit_smoke
```

The `beit_mim` run is refused before anything is claimed when `model_args.tokenizer_checkpoint` is missing, is not a `.keras` file, or does not match the geometry of the run (the tokenizer's patch, size and
statistics are read from its `task.json`). A classifier starts from a pretrain run with `init=<the pretrain run's directory>`: the trunk is copied by name, the decoder dropped and the head fresh.

## The three configs

All three set `out: auto` (a new directory under `results/`), the model and `data.dataset: imagenette`; every other value is the recipe's (`src/train/api/recipes.py`, `pretrain_models.py`, `tokenizer_models.py`).

- `beit_imagenette.yaml`: `model: beit/beit_base`; AdamW at 5e-4, weight decay 0.05, 5 warmup epochs, global clip 1.0, drop path 0.1, dropout 0, patience 15. Epochs 200 and batch 128 differ on purpose from the
  old defaults (100 and 32): they are the `vit` recipe's.
- `vq_vae_rotation_imagenette.yaml`: `model: vq_vae_rotation/small` (the one variant: 128 hidden channels, 2 residual blocks, an embedding of 32); 50 epochs, batch 32, AdamW at 5e-4, 2 warmup epochs, clip 1.0,
  8,192 codes at 224 px and patch 16, monitor `val_reconstruction_loss`.
- `beit_mim_imagenette.yaml`: `model: beit_mim/beit_base`; 100 epochs, batch 32, AdamW at 1.5e-3, 10 warmup epochs, clip 3.0, drop path 0.1. The mask counts follow the grid (75 patches in blocks of at
  least 16 of the 196) and the loss is the reference's (each example's masked tokens weigh `N / n_masked`), so a `val_loss` is not comparable with the old script's.

## Keys that replace the old flags

Flags all three scripts had: `--dataset` is `data.dataset`; `--image-size` is `transform_args.image_size`; `--batch-size`, `--epochs`, `--seed` are the same names; `--validation-split`, `--max-samples` are
`data.validation_split`, `data.max_samples`; `--learning-rate`, `--optimizer`, `--lr-schedule`, `--warmup-epochs`, `--weight-decay` are `optim_args.lr`, `.optimizer`, `.schedule`, `.warmup_epochs`,
`.weight_decay`; `--gradient-clipping` is `optim_args.global_clipnorm` (a global norm); `--early-stopping-patience` is `checkpoint_args.early_stopping_patience`; `--output-dir` and `--experiment-name` are `out`;
`--gpu` is `devices` or `CUDA_VISIBLE_DEVICES`. `--max-steps` is not offered: use `data.max_samples`, or `debug_args.smoke=true` for one epoch on at most 512 samples.

| Old flag (script) | New key | Status |
|---|---|---|
| `--variant` (classifier `base`, MIM `base`) | `model=beit/<variant>`, `model=beit_mim/<variant>` | same value |
| `--patch-size` (classifier, MIM) | `model_args.patch_size`; `data.patch_size` for `pretrain` and `beit_tokenizer` | renamed; auto is 4 on a side of at most 32 px that 4 divides, 16 otherwise |
| `--drop-path-rate` (`0.1`), `--dropout-rate` (`0.0`) | `model_args.drop_path_rate`, `model_args.dropout_rate` | renamed keys, same value |
| `--pretrained-encoder` | `init=<a pretrain run's directory>` | renamed; `model_args.pretrained` other than false is refused |
| `--no-augmentation` | `transform_args.augment=none` (classifier), `transform_args.augment=false` (`pretrain`, `beit_tokenizer`) | renamed |
| `--tokenizer-checkpoint` (MIM) | `model_args.tokenizer_checkpoint` | renamed; it names the `best_model.keras` of a tokenizer run |
| `--num-mask-patches` (`75`), `--min-mask-patches-per-block` (`16`) | `data.num_mask_patches`, `data.min_mask_patches_per_block` | renamed; auto scales 75 and 16 of 196 patches to the grid |
| `--downsample-factor` (tokenizer) | `data.patch_size` | renamed; it divides `transform_args.image_size` |
| `--num-embeddings` (`8192`), `--embedding-dim`, `--hidden-channels`, `--num-res-blocks`, `--commitment-cost`, `--use-ema` | `model_args.<the same name>` | renamed; the codebook is 512 on CIFAR-10 and 8,192 on Imagenette when not typed |
| `--num-classes` | none | not a key: the dataset has its own |

## Refused or not carried over

- **Classifier `model_args`:** `kernel_regularizer`, `include_top`, `name` and `use_shared_relative_position_bias` are refused by name with their reasons (the factory takes no regularizer, the library does not
  implement the shared bias); an SGD weight decay is refused because the factory builds no penalty.
- **Tokenizer `model_args`:** the encoder, decoder, gradient mode, distance mode, k-means start, dead-code reset and the two extra loss terms of the constructor are refused by name (`src/train/api/tokenizer_models.py`).
- **Masks:** the old MIM script drew its selection and test masks from a shared stateful generator, so the same weights scored a different `val_loss` each pass; the task fixes them.

## Results and files

Each run writes the run directory of every task (`config.json`, `config_requested.json`, `run.log`, `training_log.csv`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`,
`visualizations/`, `checkpoints/`; `src/train/README.md`, "The run directory"). The tokenizer's verdict has two parts, both required: its reconstruction beats a constant image and an untrained model, and its
codes are used (a perplexity floor). `python -m train predict` and `export` read the run directory. History: the gate numbers of the pretrain sources, of both classifiers from them and from scratch, and of the
tokenizer are in `src/train/README.md` ("Measured: the Phase 4h gate", "Measured: the tokenizer gate").
