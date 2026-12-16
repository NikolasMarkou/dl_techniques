# Datasets Module

The `dl_techniques.datasets` module provides data loading, generation, and preprocessing utilities across multiple domains: computer vision (classification, detection, segmentation, tracking, re-identification), natural language processing (Wikipedia, byte-level CLM), document analysis (rectification, restoration), time series forecasting, graph learning, robotics, synthetic data generation, and ARC reasoning tasks.

## What it is for

Standard Keras/TFDS loaders cover common benchmarks. This module adds: specialized vision pipelines (COCO multi-task, ADE20K full release, ImageNet-1k from raw files, Imagenette from TFDS records), masked patch / multi-crop / transform sequences for self-supervised learning, Siamese tracking and re-identification generators, byte-level packed CLM primitives (vocab_size=256), DocScanner geometric ground truth (synthetic warps + UVDoc corpus), DocRes photometric tasks (5 prompt types), time series framework with domain datasets (Favorita, M4, Long Horizon), graph datasets (TUDataset, fraud detection), PushT robotics, BDD100K video, synthetic drone video, ARC reasoning corpus, and a universal Hugging Face Hub streaming loader.

## How it works

The module is organized as top-level domain modules plus subpackages for larger domains:

```text
dl_techniques.datasets
├── Top-level modules (single-file utilities)
│   ├── universal_dataset_loader.py  # HF Hub streaming for text/image/audio
│   ├── simple_2d.py                 # Synthetic 2D classification/regression
│   ├── patch_transforms.py          # Image patch extraction/transforms
│   ├── tabular.py                   # Tabular dataset utilities
│   ├── sut.py                       # SUT-Crack dataset (TF vectorized)
│   ├── vqa_dataset.py               # VQA for nanoVLM (Cauldron format)
│   ├── nlp.py                       # Wikipedia/HF text helpers
│   ├── byte_lm.py                   # Byte-level packed CLM (vocab=256)
│   ├── byte_patch.py                # Byte patch utilities
│   ├── cardinality.py               # Cardinality estimation utilities
│   ├── synthetic_shapes.py          # Synthetic shape generators
│   ├── bdd100k_video.py             # BDD100K video loader
│   ├── synthetic_drone_video.py     # Synthetic drone video sequences
│   ├── pusht_hdf5.py                # PushT robotics HDF5 loader
├── arc/                             # Abstraction & Reasoning Corpus
│   ├── arc_converters.py            # Task format converters
│   ├── arc_keras.py                 # Keras-compatible ARC dataset
│   ├── arc_utilities.py             # Grid utilities, visualization
├── vision/                          # Computer vision loaders
│   ├── classification.py            # DatasetSpec constants (MNIST, CIFAR, ImageNet, etc.)
│   ├── imagenet2012.py              # ImageNet-1k from raw train/val dirs
│   ├── imagenette.py                # Imagenette from TFDS records
│   ├── emnist.py                    # EMNIST: 6 MATLAB splits -> .npz, keras loader
│   ├── ade20k.py                    # Full ADE20K release (3688 classes)
│   ├── coco.py                      # COCO detection/segmentation
│   ├── coco_semantic.py             # COCO instance -> semantic masks
│   ├── coco_multitask_local.py      # Local multi-task COCO variant
│   ├── tracking.py                  # Siamese tracking pairs (COCO/synthetic)
│   ├── reid.py                      # Person re-ID (synthetic + Market1501)
│   ├── masked_patches.py            # MAE/BEiT masking map functions
│   ├── beit_masking.py              # BEiT-specific masking
│   ├── multi_crop.py                # DINO multi-crop (2 global + N local)
│   ├── multi_crop_video.py          # Video multi-crop extension
│   ├── transform_sequences.py       # Topographic VAE factor sequences
│   ├── augment_hook.py              # Seeded augmentation protocol
│   ├── splits.py                    # Seeded train/select/test arithmetic
│   ├── crops.py                     # Crop utilities (flip_and_pad_crop)
├── document_rectification/          # DocScanner dewarping (geometric GT)
│   ├── synthetic_warp.py            # Synthetic warped pages (exact invertible)
│   ├── uvdoc.py                     # UVDoc corpus reader (HDF5 .mat files)
├── document_restoration/            # DocRes photometric tasks
│   ├── dtsprompt.py                 # 5 prompt generators (shared background estimator)
│   ├── tasks.py                     # TASKS table: prompt, channels, loss, postproc
├── time_series/                     # Time series forecasting framework
│   ├── base.py                      # Base dataset class
│   ├── config.py                    # Configuration dataclasses
│   ├── generator.py                 # Data generators
│   ├── pipeline.py                  # Preprocessing pipelines
│   ├── normalizer.py                # Normalization strategies
│   ├── utils.py                     # Helpers
│   ├── favorita.py                  # Favorita grocery sales
│   ├── m4.py                        # M4 competition datasets
│   ├── long_horizon.py              # Long horizon forecasting datasets
├── graphs/                          # Graph learning datasets
│   ├── tudataset.py                 # TUDataset loader
│   ├── fraud.py                     # Fraud detection graph dataset
```

## Files

### Top-level modules
- `universal_dataset_loader.py` - Unified HF Hub streaming loader (`load_dataset_streaming`) for text, image, audio with configurable preprocessing.
- `simple_2d.py` - Synthetic 2D dataset generators: `make_classification`, `make_regression`, `make_moons`, `make_circles`, `make_blobs` with configurable noise, clusters, dimensions.
- `patch_transforms.py` - Image patch utilities: `extract_patches`, `reconstruct_from_patches`, `patch_shuffle`, `random_patch_mask` for MAE-style preprocessing.
- `tabular.py` - Tabular utilities: `load_csv_dataset`, `TabularPreprocessor` (categorical encoding, normalization, missing value handling).
- `sut.py` - SUT-Crack dataset loader: TF-optimized vectorized loading from TFRecords, returns `(image, mask)` pairs for crack segmentation.
- `vqa_dataset.py` - VQA processor for nanoVLM: loads The Cauldron format, handles image-text-question triplets, supports packing for CLM.
- `nlp.py` - Wikipedia/HF text helpers: `load_wikipedia_train_val` (streaming, returns raw UTF-8 strings), article count estimation, shard utilities.
- `byte_lm.py` - Byte-level packed CLM primitives (vocab_size=256): `text_to_byte_ids`, `byte_ids_to_text`, `pack_byte_windows`, `build_byte_clm_dataset`, `estimate_byte_clm_steps_per_epoch`. Measured constants: `DEFAULT_AVG_BYTES_PER_ARTICLE=3054`, `DEFAULT_WIKIPEDIA_TOTAL_BYTES=19_567_594_259` over 41 Arrow shards.
- `byte_patch.py` - Byte patch extraction for byte-level vision/language models.
- `cardinality.py` - Cardinality estimation utilities for dataset sizing.
- `synthetic_shapes.py` - Synthetic geometric shape generators (polygons, circles, stars) for debugging.
- `bdd100k_video.py` - BDD100K video dataset loader for driving scene understanding.
- `synthetic_drone_video.py` - Synthetic drone video sequence generator with controllable trajectories.
- `pusht_hdf5.py` - PushT robotics HDF5 dataset loader for robotic manipulation tasks.

### arc/
- `arc_converters.py` - Converts ARC tasks to/from JSON, grid representations, and Keras-compatible formats.
- `arc_keras.py` - `ARCDataset` class: `tf.data.Dataset` pipeline for ARC tasks with optional augmentation.
- `arc_utilities.py` - Grid utilities: `plot_task`, `grid_to_image`, color mapping, task statistics.

### vision/
- `classification.py` - Single source of truth for labelled-image dataset constants: `DatasetSpec` (class count, train size, native shape, per-channel mean/std of [0,1] images, class names) for `mnist`, `cifar10`, `cifar100`, `imagenette`, `imagenet`. `CLASSIFICATION_DATASETS` dict, `get_spec`, `CIFAR10_MEAN/STD`, `CIFAR100_MEAN/STD`, `MNIST_MEAN/STD`. Guarded by `tests/test_datasets/test_the_dataset_statistics_have_one_home.py`.
- `imagenet2012.py` - ImageNet-1k from extracted `train/<wnid>/` + flat `val/`. `load_imagenet2012` returns batched `(image, label)` + counts + wnid names. Class index = sorted train wnids. Val labels from ILSVRC2012 devkit (`meta.mat` + ground truth txt). File list cached under `<root>/.index/`. Finite, no `repeat()`. `augment_color` on [0,1] pixels. Used by `train_capsnet`, `train_alexnet`, `image_classification` task.
- `imagenette.py` - Imagenette (10 ImageNet classes) from TFDS `imagenette/320px-v2`. `load_imagenette(split, ImagenetteConfig)` serves `train` (minus selection), `select` (seeded validation_split of train, no augment), `test` (labelled val). Encoded JPEGs held in memory once. `crop_policy`: `random_resized_crop` (ImageNet recipe) or `resize`. `read_imagenette_records` is only TFDS touch. `imagenette_examples` is unbatched stage shared with self-supervised trainers.
- `emnist.py` - EMNIST, the six MATLAB splits (`balanced`, `byclass`, `bymerge`, `digits`, `letters`, `mnist`). `convert_emnist(source_root, out, variants)` (the body of `python -m train convert emnist`) writes one `.npz` per split plus `mapping.json` (the one home of the class names and the measured statistics) and a generated `README.md`; `read_emnist_arrays(variant, root)` reads one split, `find_prepared_emnist(root)` is the path-only pre-claim check, and `load_emnist(split, EMNISTConfig)` serves `train` / `select` (seeded `validation_split` of train, never augmented) / `test` with `normalize="standardize"|"unit"`, `channels=1|3` and the `augment_hook` protocol. THREE measured traps: the MAT files store the images TRANSPOSED (one `transpose(0, 2, 1)` puts them upright; the "transpose then flip left-right" snippet is wrong), `letters` labels are 1-based (all six splits are served 0-based), and `emnist-mnist` is NOT `keras.datasets.mnist` (same sizes, different images). NumPy + SciPy only; TensorFlow is imported inside the pipeline functions.
- `ade20k.py` - FULL ADE20K release (2021_17_01, 3688 classes; not SceneParse150). `decode_class_ids` reads RGB `_seg.png` as `(R // 10) * 256 + G`. `list_release(root)` pairs JPEGs and masks. `read_object_names` reads `objects.txt` (latin-1, 1599 classes). `class_pixel_counts` counts pixels. `official_mapping` = MIT SceneParse150 set. `frequency_mapping` = top-k by pixel count. `ClassMapping.lut()` sends other ids + 0 to void 255 (mmsegmentation `reduce_zero_label`). NumPy + PIL only, no TF. Convert command: `python -m train convert ade20k`.
- `coco.py` - COCO 2017 detection/segmentation loader.
- `coco_semantic.py` - COCO instance annotations rasterized to semantic mask (bg=0, 80 things=1..80 by category-id, void=255). `category_table`, `annotation_region` (polygon/RLE via `pycocotools` lazy import), `rasterize` (crowd=void, conflict=void, duplicate=keep). Not COCO-Stuff. NumPy only. Convert: `python -m train convert coco`.
- `coco_multitask_local.py` - Local multi-task COCO variant combining detection, segmentation, keypoints.
- `tracking.py` - Siamese tracker pair pipeline: `coco_tracking_generator` (COCO boxes) or `synthetic_tracking_generator` (seeded synthetic). Context-square exemplar/search crops, SiamFC radius labels, RPN anchor matching, grid packing. `build_mambalct_clip_example` for MambaLCT. NumPy/SciPy at module scope; TF/TFDS lazy.
- `reid.py` - Person re-identification: `synthetic_reid_generator` (seeded identities), `read_market1501_split` (standard on-disk, junk skipped), disjoint-identity val splits, CMC/mAP evaluation. NumPy + Pillow-lazy.
- `masked_patches.py` - MAE masking: `make_masked_patch_map_fn` (per-sample element_map_fn, new mask each pass), `make_stateless_masked_patch_map_fn` (mask keyed on `(seed, salt, row_index)` for cross-pass comparison).
- `beit_masking.py` - BEiT masking: `make_stateless_beit_mim_map_fn` (weight `mask * N / n_masked`).
- `multi_crop.py` - DINO multi-crop: `make_multi_crop_map_fn` (2 global + N local views). Local views rendered at global pixel resolution; `local_crop_size != global_crop_size` raises `NotImplementedError`.
- `multi_crop_video.py` - Video extension of multi-crop for video SSL.
- `transform_sequences.py` - Topographic VAE factor sequences (Keller & Welling 2022 A.8/A.9): MNIST (rotation/colour/scale) and dSprites (orientation/x/y/scale). Exactly one factor varies per sequence; ground-truth value returned for CapCorr correlation. Pure NumPy warps (`_affine_warp`, `_bilinear_sample`, `_hsl_to_rgb`) - `gen_image_ops.image_projective_transform_v3` measured non-deterministic. dSprites `.npz` cached on data volume (never deleted). `latents_values` is `(N, 6)` REAL values, not one-hot.
- `augment_hook.py` - Protocol for train augmentation hooks: plain `(image, label)` map or `@seeded (seed, image, label)` map on [0,1] image after crop, before normalization. `with_hook` / `apply_hook` / `seed_stream` give each element own seed from `tf.data.Dataset.random(seed, rerandomize_each_iteration=True)`. Used by `ImagenetteConfig`, `ImageNet2012Config`.
- `splits.py` - Seeded train/select/test arithmetic: `split_sizes`, `seeded_split_indices` shared by MNIST, CIFAR, Imagenette.
- `crops.py` - Crop utilities: `flip_and_pad_crop` takes `int32[2]` seed for stateless operation.

### document_rectification/
- `synthetic_warp.py` - Synthetic warped-page generator. NumPy + SciPy only (suite guard). Warp = composition of closed-form-invertible primitives (shear couplings, one homography, one fit affine). Backward map `f_gt` (rectified grid -> distorted pixel coords, channel 0 x) and forward map `g` are BOTH exact, never fitted. `load_rgb` imports Pillow lazily (data extra). Direction convention critical: "render by gathering through supervised map" gives OPPOSITE direction; emitting as `f_gt` is silent inversion.
- `uvdoc.py` - UVDoc corpus reader/densifier. Same `(f_gt, g, mask)` contract as `synthetic_warp`. Measured facts: every `.mat` is MATLAB v7.3 = HDF5 (`scipy.io.loadmat` refuses; `h5py` reads, returns axes REVERSED). `grid2d` is 89x61 control lattice, channel 0 x, absolute pixels of 488x712 distorted frame, domain = rectified page (already backward map, needs densifying not inverting). Half of 182,492 members are `__MACOSX/` forks (must skip). Densification = regular-grid interpolating spline (not TPS). Forward map `g` fitted via `scipy.interpolate.griddata` (linear inside hull, nearest outside) - only genuinely approximate step. NumPy + SciPy at module scope; `h5py` and `Pillow` lazy in functions that need them.

### document_restoration/
- `dtsprompt.py` - Five DTSPrompt generators: `deshadow_prompt`, `appearance_prompt`, `deblur_prompt`, `binarization_prompt`, `dewarp_prompt`. All built on ONE shared `estimate_background` primitive. **NumPy + SciPy only** - must not import `cv2` or `skimage` (not in pyproject.toml; suite guard enforces). Tests may import them as OpenCV parity oracle.
- `tasks.py` - Single `TASKS` table binding task name to: prompt generator, supervised output-channel count, loss name, post-processing mode. Nothing else branches on DocRes task string.

### time_series/
- `base.py` - `TimeSeriesDataset` base class with config-driven setup.
- `config.py` - `TimeSeriesConfig` dataclass: `prediction_length`, `context_length`, `freq`, `normalization`, `num_workers`, etc.
- `generator.py` - `TimeSeriesGenerator`: sliding window, stride, batch generation from pandas/numpy.
- `pipeline.py` - Preprocessing pipelines: missing value imputation, outlier clipping, feature engineering.
- `normalizer.py` - Normalization strategies: `StandardNormalizer`, `MinMaxNormalizer`, `RobustNormalizer`, `InstanceNormalizer`, per-series or global.
- `utils.py` - Helpers: date parsing, frequency inference, seasonal decomposition.
- `favorita.py` - Favorita grocery sales dataset loader.
- `m4.py` - M4 competition dataset loader (yearly, quarterly, monthly, weekly, daily, hourly).
- `long_horizon.py` - Long horizon forecasting datasets (ETT, Weather, Traffic, Electricity, etc.).

### graphs/
- `tudataset.py` - TUDataset loader: downloads and parses TU Dortmund graph kernels datasets.
- `fraud.py` - Fraud detection graph dataset: synthetic or real transaction graphs with labels.

## How to use it

Classification (ImageNet/Imagenette/CIFAR):
```python
from dl_techniques.datasets.vision import load_imagenette, ImagenetteConfig, get_spec

config = ImagenetteConfig(batch_size=128, image_size=224, crop_policy="random_resized_crop", augment=True)
train_ds, val_ds, test_ds = load_imagenette("train", config), load_imagenette("select", config), load_imagenette("test", config)

spec = get_spec("imagenette")  # DatasetSpec with mean/std, class names, etc.
```

Byte-level CLM:
```python
from dl_techniques.datasets import load_wikipedia_train_val, build_byte_clm_dataset
from dl_techniques.datasets.byte_lm import estimate_byte_clm_steps_per_epoch

train_texts, val_texts = load_wikipedia_train_val(streaming=True)
train_ds = build_byte_clm_dataset(train_texts, seq_len=1024, batch_size=32)
steps = estimate_byte_clm_steps_per_epoch(num_articles=10000, seq_len=1024, batch_size=32)
```

COCO semantic segmentation:
```python
from dl_techniques.datasets.vision.coco_semantic import list_release, rasterize

images, masks = list_release("/path/to/coco")
semantic_mask = rasterize(annotations, height, width)  # void=255
```

DocScanner synthetic warps:
```python
from dl_techniques.datasets.document_rectification.synthetic_warp import generate_warped_page

image, f_gt, g, mask = generate_warped_page(page_image, seed=42)
# f_gt: backward map (rectified -> distorted), g: forward map (distorted -> rectified)
```

DocRes photometric tasks:
```python
from dl_techniques.datasets.document_restoration import dtsprompt, tasks

prompt_fn = tasks.TASKS["deblur"]["prompt_fn"]
prompt, channels = prompt_fn(image)  # returns prompt image and output channel count
loss_name = tasks.TASKS["deblur"]["loss"]  # e.g., "charbonnier"
```

Time series (Favorita):
```python
from dl_techniques.datasets.time_series import FavoritaDataset, TimeSeriesConfig

config = TimeSeriesConfig(prediction_length=28, context_length=56, freq="D")
dataset = FavoritaDataset(config)
train_ds, val_ds, test_ds = dataset.get_datasets()
```

ARC reasoning:
```python
from dl_techniques.datasets.arc import ARCDataset

arc_ds = ARCDataset(data_dir="/path/to/arc", split="training", augment=True)
for task in arc_ds.take(1):
    print(task["input_grids"], task["output_grids"])
```

Universal HF Hub streaming:
```python
from dl_techniques.datasets import load_dataset_streaming

ds = load_dataset_streaming("wikitext", "wikitext-103-raw-v1", split="train", text_column="text")
for batch in ds.take(10):
    print(batch["text"])
```

## Things to know

- `__init__.py` is empty - import from submodules directly (e.g., `from dl_techniques.datasets.vision import classification`).
- Vision dataset statistics (mean/std, class counts) have ONE home in `vision/classification.py`. Guarded by test.
- Imagenette uses TFDS records (`imagenette/320px-v2`) - never downloads. ImageNet-1k reads from raw extracted directories.
- EMNIST (MATLAB v5, `scipy.io.loadmat`) stores images TRANSPOSED: one `transpose(0, 2, 1)` per image serves them upright (`emnist.py` module docstring has the measurement against `keras.datasets.mnist`). `letters` labels are 1-based where the other five splits are 0-based, and all six are served 0-based. The `[0, 1]` statistics live in the generated `mapping.json`, recomputed by test, not typed in code.
- ADE20K is the FULL release (3688 classes), not SceneParse150. Class decoding: `(R // 10) * 256 + G` from RGB `_seg.png`.
- COCO semantic rasterization: crowd regions = void (255), conflicting pixels = void, duplicate same class = keep. Uses `pycocotools` lazily.
- DocScanner warp direction: `f_gt` is backward map (rectified grid -> distorted coords). This is OPPOSITE of "gather through supervised map" convention. Read `synthetic_warp.py` docstring before changing.
- UVDoc `.mat` files are MATLAB v7.3 = HDF5. `h5py` returns axes REVERSED. `grid2d` is already backward map (89x61 control lattice).
- DocRes: 5 tasks share ONE `estimate_background` primitive. `dtsprompt.py` must not import `cv2`/`skimage`. `tasks.TASKS` is single source of truth for task config.
- Byte-level CLM: `byte_lm.py` consumes raw UTF-8 strings from `nlp.py`'s `load_wikipedia_train_val`. Measured constants over 41 Wikipedia Arrow shards.
- Time series: config-driven via `TimeSeriesConfig`. Domain datasets (Favorita, M4, Long Horizon) inherit from `TimeSeriesDataset`.
- ARC: `ARCDataset` provides `tf.data.Dataset` pipeline. Grid utilities in `arc_utilities.py`.
- Transform sequences (Topographic VAE): pure NumPy warps for determinism. dSprites `.npz` cached on data volume (never deleted).
- Multi-crop (DINO): local views rendered at global pixel resolution. `local_crop_size != global_crop_size` raises `NotImplementedError`.
- Augmentation hooks: `@seeded` protocol gives each element own seed from `tf.data.Dataset.random(seed, rerandomize_each_iteration=True)`.
- Tests in `tests/test_datasets/` - flat for top-level modules (e.g., `test_byte_lm.py` for `byte_lm.py`).