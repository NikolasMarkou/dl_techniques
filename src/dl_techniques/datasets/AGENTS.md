# Datasets Package

Data loading, generation, and preprocessing utilities for various domains.

## Structure

### Top-level Modules
- `universal_dataset_loader.py` — Unified Hugging Face Hub streaming loader for multiple dataset types (text, image, audio)
- `simple_2d.py` — Synthetic 2D dataset generators (classification/regression)
- `patch_transforms.py` — Image patch extraction and transformation utilities
- `tabular.py` — Tabular dataset utilities
- `sut.py` — SUT-Crack dataset loader (TF-optimized, vectorized processing)
- `vqa_dataset.py` — VQA dataset processor for nanoVLM training (supports The Cauldron format)
- `nlp.py` — Wikipedia / HF text dataset helpers (`load_wikipedia_train_val`, packed-CLM article counts, shard utilities)
- `byte_lm.py` — byte-level packed-CLM primitives for `vocab_size=256` models
  (`text_to_byte_ids`, `byte_ids_to_text`, `pack_byte_windows`,
  `build_byte_clm_dataset`, `estimate_byte_clm_steps_per_epoch`). Consumes the
  raw UTF-8 strings `nlp.py`'s `load_wikipedia_train_val` already returns —
  bytes are derived downstream of text exactly as tokens are. It is the byte
  sibling of `train.common.nlp`'s tiktoken pipeline, which has **no** byte
  path; `estimate_byte_clm_steps_per_epoch` mirrors
  `train.common.nlp.estimate_clm_steps_per_epoch`'s contract in byte units
  rather than extending it, because `dl_techniques` must not import `train`.
  `DEFAULT_AVG_BYTES_PER_ARTICLE = 3054` and
  `DEFAULT_WIKIPEDIA_TOTAL_BYTES = 19_567_594_259` are MEASURED over all 41
  staged Wikipedia Arrow shards, not inherited from the 440-tokens/article
  heuristic.
- `bdd100k_video.py` — BDD100K video dataset loader
- `synthetic_drone_video.py` — Synthetic drone-video sequence generator
- `pusht_hdf5.py` — PushT robotics HDF5 dataset loader

### Subpackages
- `arc/` — ARC (Abstraction and Reasoning Corpus) dataset support:
  - `arc_converters.py`, `arc_keras.py`, `arc_utilities.py`
- `vision/` — Computer vision dataset loaders:
  - `coco.py` — COCO dataset, `coco_multitask_local.py` — local multi-task COCO
    variant
  - `classification.py` — the one home of the labelled-image datasets' constants: a
    frozen `DatasetSpec` per dataset (`mnist`, `cifar10`, `cifar100`, `imagenette`, `imagenet`: class count,
    train size, native shape, per-channel mean/std of the [0, 1] training images, class names)
    in `CLASSIFICATION_DATASETS`, `get_spec`, and `CIFAR10_MEAN` / `CIFAR100_MEAN` / `MNIST_MEAN`
    (and `_STD`). ImageNet's pair is defined once in `imagenet2012.py` and referenced.
    A trainer imports the names; `tests/test_datasets/test_the_dataset_statistics_have_one_home.py`
    guards that and re-derives the values from the data.
  - `imagenette.py` — Imagenette (10 ImageNet classes) from the prepared TFDS records
    (`imagenette/320px-v2` under `$TFDS_DATA_DIR`, never downloaded): `load_imagenette(split,
    ImagenetteConfig)` serves `"train"` (minus the selection rows), `"select"` (a seeded
    `validation_split` slice of train, never augmented) and `"test"` (the labelled validation
    split). The encoded jpegs are held in memory once; `crop_policy` is `"random_resized_crop"`
    (the ImageNet recipe) or `"resize"`. `read_imagenette_records` is the only TFDS touch and the
    test seam. `imagenette_examples(split, config)` is the unbatched stage under it (the same decode
    and crop path serves `train.common.image_streams`, the self-supervised trainers' loader).
  - `ade20k.py` — the FULL ADE20K release (2021_17_01, 3,688 classes; not the SceneParse150 benchmark): `decode_class_ids`
    reads an RGB `_seg.png` as `(R // 10) * 256 + G`, `list_release(root)` pairs the JPEGs and masks (never entering an
    image's instance directory), `read_object_names` reads `objects.txt` (latin-1; 1,599 of the classes), `class_pixel_counts`
    counts pixels over files. `official_mapping(names)` is the MIT SceneParse150 set (`SCENE_PARSE_150`: the benchmark's
    `objectInfo150.txt` names and `mapFromADE.txt` ids, checked against the release's names) and `frequency_mapping(counts,
    names, k)` the `k` classes with most pixels; a `ClassMapping.lut()` sends every other id and 0 to the void value 255
    (mmsegmentation's `reduce_zero_label`). numpy and PIL only, never unpickles, never imports TensorFlow. The command that
    writes masks and CSVs is `python -m train convert ade20k` (`train/api/convert.py`).
  - `coco_semantic.py` — COCO 2017 INSTANCE annotations rasterized to a semantic mask (background 0, the 80 things 1 to 80 in
    category-id order, void 255): `category_table`, `annotation_region` (polygon, uncompressed or compressed run lengths, through
    `pycocotools`, imported on use and not a declared dependency) and `rasterize` (a crowd region is void, a pixel two classes
    claim is void, one class twice keeps it, the order of the annotations does not matter). Not COCO-Stuff. numpy only
    otherwise, no TensorFlow. The command is `python -m train convert coco` (`train/api/convert.py`).
  - `augment_hook.py` — the protocol of the loaders' train-augmentation hook: a plain
    `(image, label)` map or a `@seeded` `(seed, image, label)` one, always on the [0, 1] image
    after the crop and before normalization; `with_hook` / `apply_hook` / `seed_stream` give every
    element its own seed from `tf.data.Dataset.random(seed, rerandomize_each_iteration=True)`
    (reproducible per seed, new each epoch). `ImagenetteConfig.augment_hook` and
    `ImageNet2012Config.augment_hook` take one (they need `augment=True`); the operations live in
    `train.common.image_augment`. `crops.flip_and_pad_crop` takes an `int32[2]` seed to be stateless.
  - `splits.py` — the seeded train / selection / test arithmetic (`split_sizes`,
    `seeded_split_indices`) that MNIST, CIFAR and Imagenette share.
  - `imagenet2012.py` — ImageNet-1k read straight from the extracted
    `train/<wnid>/` + flat `val/` layout (:func:`load_imagenet2012`, returns
    batched `(image, label)` plus counts and wnid class names). Class index =
    sorted train wnids; val labels come from the ILSVRC2012 devkit
    (`meta.mat` + `ILSVRC2012_validation_ground_truth.txt`, translated
    `ILSVRC id -> wnid -> index`, the ids are NOT sorted-wnid order) and raise
    `FileNotFoundError` when the devkit is absent; train never needs it. The
    file list is cached under `<root>/.index/`. Finite dataset, no `repeat()`.
    `augment_color` adds brightness/contrast/saturation/hue on [0, 1] pixels.
    Used through `train.common.imagenet` and `train.common.classification_data` by `train_capsnet` and `train_alexnet`, and by the
    `image_classification` task of `python -m train` (which replaced the `train_resnet`, `train_vit`, `train_cliffordnet` and `train_convnext` scripts in plan 0cf2bb0d).
    Tested by `tests/test_datasets/test_imagenet2012.py`. TensorFlow and
    SciPy at module scope.
  - `tracking.py` — Siamese-tracker pair pipeline over COCO boxes
    (:func:`coco_tracking_generator`) or seeded synthetic targets
    (:func:`synthetic_tracking_generator`): context-square exemplar/search
    crops, SiamFC radius labels, RPN anchor matching and grid packing.
    Tested by `tests/test_datasets/test_tracking.py`. NumPy + SciPy at
    module scope; TensorFlow/TFDS imported lazily. Also ships
    :func:`build_mambalct_clip_example`, the MambaLCT clip builder
    (centered template plus jittered search frames with per-frame boxes).
  - `reid.py` — person re-identification data: seeded synthetic identities
    (:func:`synthetic_reid_generator`), the standard on-disk Market1501
    reader (:func:`read_market1501_split`, junk identities skipped by
    default), disjoint-identity validation splits and CMC/mAP evaluation.
    Tested by `tests/test_datasets/test_reid.py`. NumPy + Pillow-lazy at
    module scope.
  - `masked_patches.py` — `make_masked_patch_map_fn`, the per-sample
    `element_map_fn` for masked-image-modelling objectives (one shared
    generator, so a row gets a new mask on every pass), and
    `make_stateless_masked_patch_map_fn`, the same element with the mask keyed
    on `(seed, salt, row index)` for a stream whose loss is compared across
    passes; `beit_masking.py` holds the BEiT counterpart
    `make_stateless_beit_mim_map_fn` (weight `mask * N / n_masked`)
  - `transform_sequences.py` — transformation SEQUENCES for the Topographic VAE
    (Keller & Welling 2022 Sections A.8/A.9): MNIST over rotation / colour /
    scale and dSprites over orientation / x / y / scale, each a sequence where
    exactly one factor varies and the ground-truth value is returned alongside so
    `metrics/topographic.py`'s CapCorr has something to correlate against. The
    warps are **pure NumPy**: `gen_image_ops.image_projective_transform_v3` was
    tried first and MEASURED non-deterministic in this build (three identical
    processes returned sums of 0.0, 0.0 and then the correct value), so
    `_affine_warp` / `_bilinear_sample` / `_hsl_to_rgb` replace it and
    `tests/test_datasets/test_transform_sequences.py` guards the determinism
    across processes. The dSprites `.npz` is cached under
    `/media/arxwn/data0_4tb/datasets/dsprites/` and is **never deleted** — it
    lives on a data volume, not in git, and re-downloading is 19 MB each time.
    Its `latents_values` is an `(N, 6)` array of REAL values, not one-hot, and
    there is no `color_values` key.
  - `multi_crop.py` — `make_multi_crop_map_fn`, the DINO multi-crop
    (2 global + N local views) `element_map_fn`; local views are rendered at the
    global pixel resolution, so `local_crop_size != global_crop_size` raises
    `NotImplementedError` (positional-embedding interpolation is not implemented)
- `document_restoration/` — DocRes document-restoration data utilities:
  - `dtsprompt.py` — the five DTSPrompt generators (`deshadow_prompt`,
    `appearance_prompt`, `deblur_prompt`, `binarization_prompt`,
    `dewarp_prompt`) built on ONE shared `estimate_background` primitive.
    **numpy + scipy only — this module must not import `cv2` or `skimage`**
    (neither is declared in `pyproject.toml`; both merely happen to be
    installed). A suite guard enforces it; the tests may and do import them as
    the OpenCV parity oracle.
  - `tasks.py` — the single `TASKS` table binding each task name to its prompt
    generator, supervised output-channel count, loss name and post-processing
    mode. Nothing else in the tree branches on a DocRes task string.
- `document_rectification/` — DocScanner **dewarping** data utilities. A sibling
  of `document_restoration/`, not part of it: that package owns DocRes's
  photometric tasks (`(image, prompt, restored)`), this one owns geometric
  ground truth (`(image, f_gt, mask)`). The shared piece — `dtsprompt`'s
  `base_coordinate_grid` — is imported, not copied.
  - `synthetic_warp.py` — the synthetic warped-page generator. **numpy + scipy
    only at module scope**, same house rule as `dtsprompt.py`, plus `PIL`:
    Pillow is declared only in the `data` extra, so the single file-touching
    helper `load_rgb` imports it lazily. A suite guard enforces all three.
    Its warp is a composition of **closed-form-invertible** primitives (shear
    couplings, one homography, one fit affine), so the backward map `f_gt`
    (rectified grid -> distorted pixel coords, channel 0 `x`) and the forward
    map `g` are BOTH exact and neither is ever fitted. Read the module
    docstring before changing the warp family: the usual "render the image by
    gathering through the map you supervise on" recipe pins down the OPPOSITE
    direction, and emitting it as `f_gt` is a silent inversion with no shape,
    dtype, unit or range symptom.
  - `uvdoc.py` — the UVDoc corpus reader and densifier, emitting the SAME
    `(f_gt, g, mask)` contract as `synthetic_warp.py` (one shared assertion in
    `tests/.../backward_map_convention.py` holds the two together). MEASURED
    facts about the corpus, none of them assumed: every `.mat` is **MATLAB
    v7.3, i.e. HDF5** (`scipy.io.loadmat` refuses it; `h5py` reads it and
    returns every axis REVERSED); `grid2d` is an **89x61 control lattice**,
    channel 0 `x`, valued in absolute pixels of the 488x712 distorted frame,
    whose domain is the RECTIFIED page — so it is already the backward map and
    needs densifying, not inverting; half of `UVDoc_final.zip`'s 182,492
    members are `__MACOSX/` resource forks every listing must skip.
    Densification is a **regular-grid** interpolating spline, not a TPS. The
    forward map `g` IS fitted (`scipy.interpolate.griddata`, linear inside the
    hull, nearest outside) and is **the one genuinely approximate step in the
    whole port** — bounded, measured, and gated by a rejection path. numpy +
    scipy at module scope; `h5py` and `Pillow` are `data`-extra only and are
    imported inside the two functions that need them, which the same suite
    guard enforces.
- `time_series/` — Time series dataset framework:
  - `base.py` — Base dataset class, `config.py` — dataset configuration
  - `generator.py` — Data generators, `pipeline.py` — preprocessing pipelines
  - `normalizer.py` — Normalization strategies, `utils.py` — helpers
  - Domain datasets: `favorita.py`, `m4.py`, `long_horizon.py`

## Conventions

- `__init__.py` is empty — import from submodules directly
- Time series datasets follow a base class pattern with config-driven setup
- Vision datasets provide standard train/val/test splits

## Testing

Tests in `tests/test_datasets/` (if present) or integration tests within model test suites.
The `tests/test_datasets/` tree is FLAT for top-level modules — `byte_lm.py` is tested by
`tests/test_datasets/test_byte_lm.py`, mirroring `test_masked_patches.py` and friends.
