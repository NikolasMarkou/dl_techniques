# Datasets Package

Path: `src/dl_techniques/datasets`
Purpose: Data loading, generation, and preprocessing utilities for vision, NLP, documents, time series, graphs, robotics, and synthetic data.

## Scope

This package contains 15 top-level modules plus 4 subpackages (`arc/`, `vision/`, `document_rectification/`, `document_restoration/`, `time_series/`, `graphs/`). It covers:

- **Vision**: Classification (ImageNet, CIFAR, MNIST, Imagenette, the six EMNIST splits), detection/segmentation (COCO, ADE20K), tracking (Siamese), re-ID (Market1501), self-supervised (masked patches, multi-crop, BEiT, transform sequences), augmentation hooks.
- **NLP**: Wikipedia/HF streaming, byte-level packed CLM (vocab=256), VQA (Cauldron format).
- **Documents**: DocScanner geometric GT (synthetic warps + UVDoc), DocRes photometric tasks (5 prompts).
- **Time series**: Config-driven framework with Favorita, M4, Long Horizon domain datasets.
- **Graphs**: TUDataset, fraud detection.
- **Robotics/synthetic**: PushT HDF5, BDD100K video, synthetic drone video, synthetic shapes, SUT-Crack.
- **ARC**: Abstraction & Reasoning Corpus converters, Keras dataset, utilities.
- **Universal**: HF Hub streaming loader for text/image/audio.

What is NOT here: model architectures (see `models/`), losses (see `losses/`), metrics (see `metrics/`), training scripts (see `train/`).

## Architecture

```mermaid
flowchart TD
    subgraph TopLevel[Top-Level Modules]
        direction TB
        UDL[universal_dataset_loader.py]
        S2D[simple_2d.py]
        PT[patch_transforms.py]
        TAB[tabular.py]
        SUT[sut.py]
        VQA[vqa_dataset.py]
        NLP[nlp.py]
        BLM[byte_lm.py]
        BP[byte_patch.py]
        CAR[cardinality.py]
        SYN[synthetic_shapes.py]
        BDD[bdd100k_video.py]
        SDV[synthetic_drone_video.py]
        PUSH[pusht_hdf5.py]
    end

    subgraph Vision[vision/]
        direction TB
        CLS[classification.py: DatasetSpec constants]
        IN12[imagenet2012.py: raw ImageNet-1k]
        INET[imagenette.py: TFDS Imagenette]
        EMN[emnist.py: 6 MATLAB splits, convert + loader]
        ADE[ade20k.py: full ADE20K]
        COCO[coco.py, coco_semantic.py, coco_multitask_local.py]
        TRK[tracking.py: Siamese pairs]
        REID[reid.py: person re-ID]
        MASK[masked_patches.py, beit_masking.py]
        MC[multi_crop.py, multi_crop_video.py]
        TS[transform_sequences.py: Topographic VAE]
        AH[augment_hook.py: seeded protocol]
        SPL[splits.py: seeded arithmetic]
        CRP[crops.py: flip_and_pad_crop]
    end

    subgraph DocRect[document_rectification/]
        direction TB
        SW[synthetic_warp.py: exact invertible warps]
        UVD[uvdoc.py: UVDoc HDF5 corpus]
    end

    subgraph DocRest[document_restoration/]
        direction TB
        DTP[dtsprompt.py: 5 prompts, 1 background estimator]
        TSK[tasks.py: TASKS table]
    end

    subgraph TimeSeries[time_series/]
        direction TB
        BASE[base.py: TimeSeriesDataset]
        CFG[config.py: TimeSeriesConfig]
        GEN[generator.py: sliding windows]
        PIPE[pipeline.py: preprocessing]
        NOR[normalizer.py: strategies]
        UTIL[utils.py: helpers]
        DOM[favorita.py, m4.py, long_horizon.py]
    end

    subgraph Graphs[graphs/]
        direction TB
        TU[tudataset.py]
        FR[fraud.py]
    end

    subgraph ARC[arc/]
        direction TB
        AC[arc_converters.py]
        AK[arc_keras.py]
        AU[arc_utilities.py]
    end
```

## Key files

### Top-level
| File | Role | Notes |
| --- | --- | --- |
| `universal_dataset_loader.py` | HF Hub streaming loader | `load_dataset_streaming(dataset, config, split, text_column)` |
| `simple_2d.py` | Synthetic 2D generators | `make_classification`, `make_regression`, `make_moons`, `make_circles`, `make_blobs` |
| `patch_transforms.py` | Patch utilities | `extract_patches`, `reconstruct_from_patches`, `patch_shuffle`, `random_patch_mask` |
| `tabular.py` | Tabular utilities | `load_csv_dataset`, `TabularPreprocessor` (encoding, normalization, missing values) |
| `sut.py` | SUT-Crack loader | TF-optimized vectorized from TFRecords, returns `(image, mask)` |
| `vqa_dataset.py` | VQA for nanoVLM | Cauldron format, image-text-question triplets, CLM packing |
| `nlp.py` | Wikipedia/HF text helpers | `load_wikipedia_train_val` (streaming, raw UTF-8), article counts, shards |
| `byte_lm.py` | Byte-level packed CLM | `text_to_byte_ids`, `byte_ids_to_text`, `pack_byte_windows`, `build_byte_clm_dataset`, `estimate_byte_clm_steps_per_epoch`; measured constants over 41 Arrow shards |
| `byte_patch.py` | Byte patch extraction | For byte-level vision/language models |
| `cardinality.py` | Cardinality estimation | Dataset sizing utilities |
| `synthetic_shapes.py` | Geometric shape generators | Polygons, circles, stars for debugging |
| `bdd100k_video.py` | BDD100K video loader | Driving scene understanding |
| `synthetic_drone_video.py` | Synthetic drone video | Controllable trajectories |
| `pusht_hdf5.py` | PushT robotics HDF5 | Robotic manipulation tasks |

### arc/
| File | Role | Notes |
| --- | --- | --- |
| `arc_converters.py` | Format converters | JSON, grid representations, Keras-compatible |
| `arc_keras.py` | `ARCDataset` class | `tf.data.Dataset` pipeline with optional augmentation |
| `arc_utilities.py` | Grid utilities | `plot_task`, `grid_to_image`, color mapping, statistics |

### vision/
| File | Role | Notes |
| --- | --- | --- |
| `classification.py` | **Single source of truth** for dataset constants | `DatasetSpec` (class count, train size, native shape, per-channel mean/std of [0,1] images, class names) for mnist/cifar10/cifar100/imagenette/imagenet. `CLASSIFICATION_DATASETS`, `get_spec`, `CIFAR10_MEAN/STD`, `CIFAR100_MEAN/STD`, `MNIST_MEAN/STD`. Guarded by test. |
| `imagenet2012.py` | ImageNet-1k from raw dirs | `load_imagenet2012` -> batched (image, label) + counts + wnid names. Class index = sorted train wnids. Val labels from ILSVRC2012 devkit (`meta.mat` + ground truth txt). File list cached in `<root>/.index/`. Finite, no `repeat()`. `augment_color` on [0,1]. Used by `train_capsnet`, `train_alexnet`, `image_classification` task. |
| `imagenette.py` | Imagenette from TFDS | `load_imagenette(split, ImagenetteConfig)` -> `train` (minus selection), `select` (seeded val_split of train, no augment), `test` (labelled val). JPEGs in memory once. `crop_policy`: `random_resized_crop` or `resize`. `read_imagenette_records` only TFDS touch. `imagenette_examples` shared with self-supervised trainers. |
| `emnist.py` | EMNIST, 6 MATLAB splits prepared as `.npz` | `convert_emnist(source_root, out, variants)` = the body of `python -m train convert emnist`; `read_emnist_arrays(variant, root)` is the ONE read seam of the loader; `find_prepared_emnist(root)` is path-only (pre-claim); `load_emnist(split, EMNISTConfig)` serves `train`/`select`/`test` per the shared split protocol, `normalize="standardize"|"unit"`, `channels=1|3`, `augment_hook`. THREE measured traps: the MAT file stores the images TRANSPOSED (ONE `transpose(0, 2, 1)`; "transpose then fliplr" is WRONG), `letters` labels are 1-based (served 0-based), `emnist-mnist` is NOT `keras.datasets.mnist`. `mapping.json` is the ONE home of the class names (the source's ASCII column) and of the `[0, 1]` statistics. NumPy + SciPy at module scope, TF imported inside the pipeline functions. Convert: `python -m train convert emnist`. |
| `ade20k.py` | Full ADE20K (3688 classes) | `decode_class_ids`: `(R // 10) * 256 + G` from RGB `_seg.png`. `list_release` pairs JPEGs/masks. `read_object_names` reads `objects.txt` (latin-1, 1599 classes). `class_pixel_counts`. `official_mapping` = SceneParse150. `frequency_mapping` = top-k. `ClassMapping.lut()` -> void 255 (mmsegmentation `reduce_zero_label`). NumPy+PIL only, no TF. Convert: `python -m train convert ade20k`. |
| `coco_semantic.py` | COCO instance -> semantic | Background 0, 80 things 1..80 by category-id, void 255. `category_table`, `annotation_region` (polygon/RLE via lazy `pycocotools`), `rasterize` (crowd=void, conflict=void, duplicate=keep). Not COCO-Stuff. NumPy only. Convert: `python -m train convert coco`. |
| `coco_multitask_local.py` | Local multi-task COCO | Detection + segmentation + keypoints |
| `tracking.py` | Siamese tracking pairs | `coco_tracking_generator` (COCO boxes) or `synthetic_tracking_generator` (seeded). Context-square crops, SiamFC radius labels, RPN anchor matching, grid packing. `build_mambalct_clip_example`. NumPy/SciPy module scope; TF/TFDS lazy. |
| `reid.py` | Person re-ID | `synthetic_reid_generator` (seeded), `read_market1501_split` (junk skipped), disjoint-identity val splits, CMC/mAP. NumPy + Pillow-lazy. |
| `masked_patches.py` | MAE masking | `make_masked_patch_map_fn` (per-sample, new mask each pass), `make_stateless_masked_patch_map_fn` (mask keyed on `(seed, salt, row_index)` for cross-pass comparison). |
| `beit_masking.py` | BEiT masking | `make_stateless_beit_mim_map_fn` (weight `mask * N / n_masked`). |
| `multi_crop.py` | DINO multi-crop | `make_multi_crop_map_fn` (2 global + N local). Local views at global pixel resolution; `local_crop_size != global_crop_size` raises `NotImplementedError`. |
| `multi_crop_video.py` | Video multi-crop | Extension for video SSL |
| `transform_sequences.py` | Topographic VAE factor sequences | MNIST (rotation/colour/scale) + dSprites (orientation/x/y/scale). One factor varies per sequence; GT value returned for CapCorr. Pure NumPy warps (`_affine_warp`, `_bilinear_sample`, `_hsl_to_rgb`) - TF op measured non-deterministic. dSprites `.npz` cached on data volume (never deleted). `latents_values` = `(N, 6)` REAL values, not one-hot. |
| `augment_hook.py` | Seeded augmentation protocol | Plain `(image, label)` or `@seeded (seed, image, label)` on [0,1] image after crop, before norm. `with_hook`/`apply_hook`/`seed_stream` from `tf.data.Dataset.random(seed, rerandomize_each_iteration=True)`. Used by `ImagenetteConfig`, `ImageNet2012Config`. |
| `splits.py` | Seeded train/select/test | `split_sizes`, `seeded_split_indices` shared by MNIST, CIFAR, Imagenette. |
| `crops.py` | Crop utilities | `flip_and_pad_crop` takes `int32[2]` seed for stateless op. |

### document_rectification/
| File | Role | Notes |
| --- | --- | --- |
| `synthetic_warp.py` | Synthetic warped pages | NumPy+SciPy only (suite guard). Warp = closed-form-invertible primitives (shear couplings, one homography, one fit affine). `f_gt` (backward: rectified -> distorted) and `g` (forward: distorted -> rectified) BOTH exact. `load_rgb` lazy Pillow (data extra). **Direction critical**: "gather through supervised map" gives OPPOSITE direction; emitting as `f_gt` is silent inversion. |
| `uvdoc.py` | UVDoc corpus reader | Same `(f_gt, g, mask)` contract. `.mat` = MATLAB v7.3 = HDF5 (`scipy.io.loadmat` refuses; `h5py` reads, axes REVERSED). `grid2d` = 89x61 control lattice, ch0 x, absolute pixels of 488x712, domain = rectified page (already backward map, needs densifying). 182,492 members, half `__MACOSX/` forks (skip). Densification = regular-grid interpolating spline (not TPS). `g` fitted via `griddata` (linear inside, nearest outside) - only approximate step. NumPy+SciPy module scope; `h5py`/`Pillow` lazy. |

### document_restoration/
| File | Role | Notes |
| --- | --- | --- |
| `dtsprompt.py` | 5 DTSPrompt generators | `deshadow_prompt`, `appearance_prompt`, `deblur_prompt`, `binarization_prompt`, `dewarp_prompt`. All built on ONE shared `estimate_background`. **NumPy+SciPy only** - must not import `cv2`/`skimage` (not in pyproject.toml; suite guard). Tests may import as OpenCV oracle. |
| `tasks.py` | Single `TASKS` table | Binds task name to: prompt generator, output channels, loss name, postproc mode. Nothing else branches on DocRes task string. |

### time_series/
| File | Role | Notes |
| --- | --- | --- |
| `base.py` | `TimeSeriesDataset` base | Config-driven setup |
| `config.py` | `TimeSeriesConfig` | `prediction_length`, `context_length`, `freq`, `normalization`, `num_workers` |
| `generator.py` | `TimeSeriesGenerator` | Sliding window, stride, batch generation from pandas/numpy |
| `pipeline.py` | Preprocessing pipelines | Missing value imputation, outlier clipping, feature engineering |
| `normalizer.py` | Normalization strategies | `StandardNormalizer`, `MinMaxNormalizer`, `RobustNormalizer`, `InstanceNormalizer` (per-series or global) |
| `utils.py` | Helpers | Date parsing, frequency inference, seasonal decomposition |
| `favorita.py` | Favorita grocery sales | Domain dataset |
| `m4.py` | M4 competition | Yearly/quarterly/monthly/weekly/daily/hourly |
| `long_horizon.py` | Long horizon datasets | ETT, Weather, Traffic, Electricity, etc. |

### graphs/
| File | Role | Notes |
| --- | --- | --- |
| `tudataset.py` | TUDataset loader | Downloads/parses TU Dortmund graph kernels datasets |
| `fraud.py` | Fraud detection graphs | Synthetic/real transaction graphs with labels |

## Public interface

**Top-level** (import from `dl_techniques.datasets`):
- `load_dataset_streaming(dataset_name, config_name, split, text_column)` from `universal_dataset_loader`
- `make_classification`, `make_regression`, `make_moons`, `make_circles`, `make_blobs` from `simple_2d`
- `extract_patches`, `reconstruct_from_patches`, `patch_shuffle`, `random_patch_mask` from `patch_transforms`
- `load_csv_dataset`, `TabularPreprocessor` from `tabular`
- `load_sut_crack` from `sut`
- `process_vqa_dataset` from `vqa_dataset`
- `load_wikipedia_train_val`, `estimate_wikipedia_articles`, `get_wikipedia_shard_info` from `nlp`
- `text_to_byte_ids`, `byte_ids_to_text`, `pack_byte_windows`, `build_byte_clm_dataset`, `estimate_byte_clm_steps_per_epoch`, `DEFAULT_AVG_BYTES_PER_ARTICLE`, `DEFAULT_WIKIPEDIA_TOTAL_BYTES` from `byte_lm`
- `extract_byte_patches` from `byte_patch`
- `estimate_cardinality` from `cardinality`
- `generate_synthetic_shapes` from `synthetic_shapes`
- `load_bdd100k_video` from `bdd100k_video`
- `generate_synthetic_drone_video` from `synthetic_drone_video`
- `load_pusht_hdf5` from `pusht_hdf5`

**Subpackages** (import from module):
- `arc`: `convert_arc_task`, `ARCDataset`, `plot_task`, `grid_to_image`
- `vision.classification`: `DatasetSpec`, `CLASSIFICATION_DATASETS`, `get_spec`, `CIFAR10_MEAN/STD`, `CIFAR100_MEAN/STD`, `MNIST_MEAN/STD`
- `vision.imagenet2012`: `load_imagenet2012`, `augment_color`
- `vision.imagenette`: `load_imagenette`, `ImagenetteConfig`, `imagenette_examples`, `read_imagenette_records`
- `vision.emnist`: `load_emnist`, `EMNISTConfig`, `emnist_examples`, `read_emnist_arrays`, `find_prepared_emnist`, `convert_emnist`, `read_emnist_mat`, `EMNIST_VARIANTS`, `EMNIST_SPECS`, `EMNISTData`, `EMNISTArrays`, `EmnistError`
- `vision.ade20k`: `decode_class_ids`, `list_release`, `read_object_names`, `class_pixel_counts`, `official_mapping`, `frequency_mapping`, `ClassMapping`
- `vision.coco_semantic`: `category_table`, `annotation_region`, `rasterize`
- `vision.tracking`: `coco_tracking_generator`, `synthetic_tracking_generator`, `build_mambalct_clip_example`
- `vision.reid`: `synthetic_reid_generator`, `read_market1501_split`, `disjoint_identity_split`, `cmc_map_evaluation`
- `vision.masked_patches`: `make_masked_patch_map_fn`, `make_stateless_masked_patch_map_fn`
- `vision.beit_masking`: `make_stateless_beit_mim_map_fn`
- `vision.multi_crop`: `make_multi_crop_map_fn`
- `vision.transform_sequences`: `get_mnist_transform_sequence`, `get_dsprites_transform_sequence`
- `vision.augment_hook`: `with_hook`, `apply_hook`, `seed_stream`, `SeededAugmentHook`
- `vision.splits`: `split_sizes`, `seeded_split_indices`
- `vision.crops`: `flip_and_pad_crop`
- `document_rectification.synthetic_warp`: `generate_warped_page`
- `document_rectification.uvdoc`: `read_uvdoc_sample`, `densify_uvdoc_grid`
- `document_restoration.dtsprompt`: `deshadow_prompt`, `appearance_prompt`, `deblur_prompt`, `binarization_prompt`, `dewarp_prompt`, `estimate_background`
- `document_restoration.tasks`: `TASKS`
- `time_series`: `TimeSeriesDataset`, `TimeSeriesConfig`, `TimeSeriesGenerator`, `StandardNormalizer`, `MinMaxNormalizer`, `RobustNormalizer`, `InstanceNormalizer`, `FavoritaDataset`, `M4Dataset`, `LongHorizonDataset`
- `graphs`: `load_tudataset`, `load_fraud_dataset`

## Data shapes

| Module | Output | Notes |
| --- | --- | --- |
| `load_wikipedia_train_val` | `(train_texts, val_texts)` | Raw UTF-8 strings, streaming |
| `build_byte_clm_dataset` | `tf.data.Dataset` | Elements: `{"input_ids": (seq_len,), "labels": (seq_len,)}` uint8 |
| `load_imagenette` | `tf.data.Dataset` | `(image, label)` batched, image in [0,1] |
| `load_emnist` | `EMNISTData` (`tf.data.Dataset` + counts) | `(image, label)` batched, `(28, 28, channels)`; `normalize="standardize"` for `[0,1]` statistics |
| `read_emnist_arrays` | `EMNISTArrays` | `x_train` `(N, 28, 28)` `uint8`, `y_*` 0-based `uint8`, `writers_*` `uint16`, `class_names`, `mean`/`std` |
| `convert_emnist` | `str` (the output directory) | one `<out>/emnist_<variant>.npz` per split + `mapping.json` + a generated `README.md` |
| `load_imagenet2012` | `tf.data.Dataset` | `(image, label)` batched, image in [0,1] + counts + wnid names |
| `list_release` (ADE20K/COCO) | `(image_paths, mask_paths)` | Paired lists |
| `rasterize` (COCO semantic) | `(H, W)` uint8 | 0=bg, 1..80=things, 255=void |
| `generate_warped_page` | `(image, f_gt, g, mask)` | `f_gt`: (H, W, 2) float32 backward map; `g`: (H, W, 2) forward; `mask`: (H, W) bool |
| `uvdoc` sample | `(f_gt, g, mask)` | Same contract; `f_gt` from 89x61 grid2d densified |
| `dtsprompt` generators | `(prompt_image, num_channels)` | Prompt in [0,1], channels = supervised output dim |
| `TimeSeriesGenerator` | `tf.data.Dataset` | `(context, target)` windows: `(context_length, features)`, `(prediction_length, features)` |
| `ARCDataset` | `tf.data.Dataset` | `{"input_grids": ..., "output_grids": ..., "task_id": ...}` |
| `coco_tracking_generator` | `tf.data.Dataset` | `(exemplar, search, labels)` for SiamFC/DaSiamRPN |

## Invariants and constraints

1. **`__init__.py` is empty** - import from submodules directly. Do not add re-exports here.

2. **Vision dataset statistics have ONE home** - `vision/classification.py` owns `DatasetSpec` for MNIST, CIFAR10/100, Imagenette, ImageNet (mean/std of [0,1] training images, class counts, shapes, names). `imagenet2012.py` defines ImageNet's pair once and `classification.py` references it. `tests/test_datasets/test_the_dataset_statistics_have_one_home.py` guards this and re-derives values from data.

3. **Imagenette never downloads** - uses TFDS `imagenette/320px-v2` under `$TFDS_DATA_DIR`. ImageNet-1k reads from raw extracted `train/<wnid>/` + flat `val/`.

4. **ADE20K is FULL release** - 2021_17_01, 3688 classes (not SceneParse150). Class decoding: `(R // 10) * 256 + G` from RGB `_seg.png`. NumPy + PIL only, no TensorFlow import.

5. **COCO semantic rasterization rules** - Background 0, 80 things 1..80 by category-id, void 255. Crowd region = void. Pixel claimed by two classes = void. Same class twice = keep. Annotation order doesn't matter. Uses `pycocotools` lazily (not declared dependency).

6. **DocScanner warp direction is critical** - `f_gt` = backward map (rectified grid -> distorted pixel coords, channel 0 x). `g` = forward map (distorted -> rectified). The usual "render by gathering through supervised map" convention produces the OPPOSITE direction. Emitting it as `f_gt` is a silent inversion with no shape/dtype/unit/range symptom. Read `synthetic_warp.py` docstring before changing warp family.

7. **UVDoc `.mat` files are MATLAB v7.3 = HDF5** - `scipy.io.loadmat` refuses them; `h5py` reads and returns EVERY AXIS REVERSED. `grid2d` is 89x61 control lattice, channel 0 x, absolute pixels of 488x712 distorted frame, domain = rectified page (already backward map, needs densifying not inverting). Half of 182,492 members are `__MACOSX/` resource forks (must skip). Densification = regular-grid interpolating spline (not TPS). Forward map `g` fitted via `griddata` (linear inside hull, nearest outside) - only genuinely approximate step.

8. **DocRes: 5 tasks share ONE `estimate_background`** - `dtsprompt.py` must not import `cv2` or `skimage` (not in `pyproject.toml`; suite guard enforces). Tests may import them as OpenCV parity oracle. `tasks.TASKS` is single source of truth for task config (prompt fn, output channels, loss name, postproc mode). Nothing else branches on DocRes task string.

9. **Byte-level CLM constants are MEASURED** - `DEFAULT_AVG_BYTES_PER_ARTICLE=3054` and `DEFAULT_WIKIPEDIA_TOTAL_BYTES=19_567_594_259` measured over all 41 staged Wikipedia Arrow shards, not inherited from 440-tokens/article heuristic. `byte_lm.py` consumes raw UTF-8 strings from `nlp.py`'s `load_wikipedia_train_val`; bytes derived downstream exactly as tokens are.

10. **Time series is config-driven** - `TimeSeriesConfig` dataclass drives `TimeSeriesDataset` base class. Domain datasets (Favorita, M4, Long Horizon) inherit from base.

11. **Transform sequences use pure NumPy for determinism** - `gen_image_ops.image_projective_transform_v3` measured non-deterministic (three identical processes returned sums of 0.0, 0.0, then correct value). `_affine_warp`, `_bilinear_sample`, `_hsl_to_rgb` replace it. `tests/test_datasets/test_transform_sequences.py` guards determinism across processes. dSprites `.npz` cached on data volume (never deleted). `latents_values` = `(N, 6)` REAL values, not one-hot. No `color_values` key.

12. **Multi-crop (DINO): local views at global pixel resolution** - `local_crop_size != global_crop_size` raises `NotImplementedError` (positional-embedding interpolation not implemented).

13. **Augmentation hooks use `@seeded` protocol** - Each element gets own seed from `tf.data.Dataset.random(seed, rerandomize_each_iteration=True)` (reproducible per seed, new each epoch). `with_hook` / `apply_hook` / `seed_stream` implement this.

14. **Tests in `tests/test_datasets/`** - Flat for top-level modules: `byte_lm.py` tested by `test_byte_lm.py`, mirroring `test_masked_patches.py` etc.

15. **The EMNIST MATLAB files store the images TRANSPOSED** - `dataset.<side>.images` is `(N, 784)` and a row read as `(28, 28)` is the glyph turned a quarter turn. The ONE transform is a per-image `transpose(0, 2, 1)`; the widely copied "transpose and then flip left-right" snippet is WRONG for these files. Measured against `keras.datasets.mnist` (the per-class mean images of `emnist-mnist`, full train split): 0.48 to 0.95, mean 0.80, after the transpose; 0.21 to 0.88, mean 0.46, for the file's own layout; 0.29 to 0.85, mean 0.64, for transpose+fliplr. The transpose wins on all ten digits, and `tests/test_datasets/test_emnist.py::TestThePreparedSplits::test_the_transpose_puts_the_glyphs_upright_against_keras_mnist` holds it there. A fixture can see it too: `tests/emnist_fakes.write_mat` stores the release's layout, and the conversion test asserts the exact glyph.

16. **`letters` labels are 1-based; `emnist-mnist` is not `keras.datasets.mnist`** - the five other splits are 0-based, and a label is mapped to its CLASS INDEX through the source's own `mapping[:, 0]`, so every split is SERVED 0-based (the shift is recorded as `first_label`). `emnist-mnist` has MNIST's sizes (60,000/10,000) but not its images: the `[0, 1]` train mean is 0.17330445 against the Keras array's 0.13066048. Do not use one as a stand-in for the other in a comparison.

17. **`mapping.json` is the ONE home of the EMNIST class names and statistics** - the class names are the ASCII column of the source's own mapping table (`chr(mapping[i, 1])`), never a typed tuple, and `mean`/`std` are the measured `[0, 1]` train statistics. The converter writes them, `read_emnist_arrays` reads them, and a test recomputes the pair from the arrays the record describes. Do not add `EMNIST_MEAN`/`EMNIST_STD` module constants beside it: there are six splits and six hand-typed pairs would be six copies of a measured quantity (contrast `vision/classification.py`, where the ONE home for the four in-memory datasets is a spec).

18. **`convert emnist` writes INSIDE its `root`** - `_check_roots(root, out, allow_inside=True)`, which only `convert emnist` passes, because its source is six files at the top level of `root` so a fresh subdirectory cannot collide with one (ade20k's and coco's source is a whole release tree and keeps the strict rule). `out == root` is still refused by both `_check_roots` and `emnist.convert_emnist`. `convert emnist` also does NOT use the per-image manifest of the two mask datasets: its resume key is each source file's sha256, recorded in `mapping.json` beside the arrays.

## Dependencies

**Internal**:
- `dl_techniques.utils.logger` - centralized logging
- `dl_techniques.utils.keras_registration` - not used directly (no Keras layers here)

**External (runtime)**:
- `tensorflow` >= 2.18, `keras` >= 3.8 - for `tf.data.Dataset` pipelines
- `numpy`, `scipy` - core math, interpolation, HDF5 via `h5py`
- `pandas` - time series data handling
- `Pillow` - image loading (lazy import in `synthetic_warp.py`, `reid.py`, `uvdoc.py`; declared in `data` extra)
- `h5py` - UVDoc HDF5 reading (lazy import, `data` extra)
- `pycocotools` - COCO RLE/polygon (lazy import in `coco_semantic.py`, not declared dependency)
- `tensorflow_datasets` - Imagenette only (lazy import)

**External (test only)**:
- `pytest`, `pytest-cov` - test runner
- `opencv-python`, `scikit-image` - only in tests as OpenCV parity oracle for `dtsprompt.py`

## Failure modes

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `FileNotFoundError` on ImageNet val | ILSVRC2012 devkit missing (`meta.mat` + ground truth txt) | Provide devkit; train never needs it |
| `ValueError: local_crop_size != global_crop_size` | DINO multi-crop config mismatch | Set `local_crop_size == global_crop_size` or implement positional-embedding interpolation |
| `scipy.io.loadmat` fails on UVDoc `.mat` | Files are MATLAB v7.3 = HDF5 | Use `h5py` (see `uvdoc.py`) |
| `EmnistError: ... does not hold the EMNIST MATLAB files` | The source directory is missing a split, or `variants=all` (the default) was asked of a partial release | Give the directory that holds all six `emnist-<variant>.mat`, or name the splits with `variants=` |
| `EmnistError: ... cannot be read as a MATLAB v5 file` | A v7.3/HDF5 file under an EMNIST name | The release is v5; `scipy.io.loadmat` reads it and `h5py` cannot. Find the real v5 file |
| `FileNotFoundError: ... mapping.json is missing` | The splits are not prepared under that root | `python -m train convert emnist root=<MATLAB dir> out=<that root>` |
| A converted EMNIST glyph is turned, or a flip is "fixed" into the conversion | The MAT file stores the transpose; a flip is an inversion nobody asked for | The transform is ONE `transpose(0, 2, 1)`; read the `emnist.py` docstring before touching it |
| `EmnistError: ... the mapping's first column` | A hand-built or truncated MATLAB file | The table's first column must run from `first_label` for `num_classes` rows |
| `KeyError` on ADE20K class ID | Using SceneParse150 mapping on full release | Use `official_mapping` or `frequency_mapping`; `ClassMapping.lut()` handles void |
| Silent wrong warp direction | Emitting forward map as `f_gt` | `f_gt` = backward (rectified -> distorted); read `synthetic_warp.py` docstring |
| `ImportError: cv2` / `skimage` in `dtsprompt.py` | Module imports banned dependencies | Remove imports; use NumPy/SciPy only; tests import as oracle |
| Non-deterministic transform sequences | Using `gen_image_ops.image_projective_transform_v3` | Use `_affine_warp` / `_bilinear_sample` / `_hsl_to_rgb` (pure NumPy) |
| `pycocotools` not found at runtime | Lazy import in `coco_semantic.py` | Install `pycocotools` for COCO semantic conversion |
| dSprites `.npz` missing | Cached on data volume, not in git | Download to `/media/arxwn/data0_4tb/datasets/dsprites/` (19 MB) |
| Byte CLM steps wrong | Using token heuristic instead of measured byte constants | Use `DEFAULT_AVG_BYTES_PER_ARTICLE=3054`, `DEFAULT_WIKIPEDIA_TOTAL_BYTES=19_567_594_259` |

## Working here

**Adding a new top-level dataset module**:
1. Create file in `datasets/` (e.g., `my_dataset.py`)
2. Implement loading/generation functions with clear signatures and type hints
3. Use `keras.ops` / `tf.data` for TensorFlow integration; NumPy/SciPy for pure preprocessing
4. Follow existing patterns: config dataclasses for complex loaders, lazy imports for heavy deps
5. Add docstring with measured constants (not heuristics) and data contracts
6. Export from `__init__.py` if needed (but `__init__.py` stays empty per convention)
7. Add tests in `tests/test_datasets/test_my_dataset.py`

**Adding a new vision submodule**:
1. Create file in `datasets/vision/` (e.g., `my_vision_dataset.py`)
2. If it defines dataset constants (mean/std, class counts), add to `vision/classification.py` `DatasetSpec` and `CLASSIFICATION_DATASETS` - this is the ONE home
3. Implement `load_my_dataset(split, config)` returning `tf.data.Dataset` of `(image, label)` or task-specific tuples
4. Use `vision.splits.seeded_split_indices` for train/select/test arithmetic
5. Support `augment_hook` protocol for training augmentation
6. Add tests in `tests/test_datasets/test_my_vision_dataset.py`

**Modifying existing datasets**:
- Run scoped tests: `pytest tests/test_datasets/test_<name>.py -vvv`
- For vision constants: verify `tests/test_datasets/test_the_dataset_statistics_have_one_home.py` passes
- For DocScanner: run `tests/test_datasets/test_backward_map_convention.py` (holds synthetic_warp + uvdoc together)
- For transform sequences: run `tests/test_datasets/test_transform_sequences.py` (guards determinism across processes)
- For byte CLM: verify measured constants against Wikipedia Arrow shards if data changes

**Commands**:
```bash
# Run dataset tests only
pytest tests/test_datasets/ -vvv

# Single file
pytest tests/test_datasets/test_byte_lm.py -vvv

# Vision constants guard
pytest tests/test_datasets/test_the_dataset_statistics_have_one_home.py -vvv

# DocScanner convention guard
pytest tests/test_datasets/test_backward_map_convention.py -vvv

# Transform sequences determinism
pytest tests/test_datasets/test_transform_sequences.py -vvv
```

**Style**: Match existing docstring style in each file (mixed Google/Sphinx). New files: follow `imagenette.py` (Sphinx/reST) for vision loaders; follow `dtsprompt.py` (Google) for pure NumPy/SciPy modules.