# Training

One directory per runnable pipeline (see `AGENTS.md` for the patterns, `GUIDE.md` for the defect
guards, `REPO_MAP.md` at the repo root for which trainer trains which model). Most are run as
`python -m train.<model>.train_<script>`; the two scripts kept in the 18 directories of the package `train.models` are run as
`python -m train.models.<model>.<script>`. One is run as `python -m train`.

## `python -m train` and `train.api`

A key=value command line over strict configs. It has eleven tasks, `image_classification`
(families `vit`, `resnet`, `convnext_v1`, `convnext_v2`, `cliffordnet`, `cliffordnet_hier`, `beit`, `energy_transformer`),
`image_segmentation` (families `convunext`, `accunet`, `resnet_seg`, `convnext_seg`), `image_denoising`
(families `bfcnn`, `bfunet`, `bfconvunext`, `convunext_biased`, `scunet`), `pretrain` (families `et_mim`, `beit_mim`),
`time_series_forecasting` (families `nbeats`, `prism`, `tirex`, `xlstm`, `ets`, `timestral`, `mdn`) and
`depth_estimation` (family `depth_anything`), `language_model_pretraining` (family `gpt2_lm`), `text_classification`
(families `bert`, `gpt2`), `beit_tokenizer` (family `vq_vae_rotation`), `dino` (family `dino_v1`) and `object_detection` (family `yolo12`), and the same code is a Python function. Run it from the repo root with `.venv`, with
`MPLBACKEND=Agg` on a headless machine.

```bash
python -m train help                         # commands and tasks; imports no TensorFlow
python -m train list_models task=image_classification
python -m train image_classification         # every key of the task, its type and default
python -m train image_classification out=auto model=vit/vit_pico data.dataset=cifar10 epochs=10
```

```python
from train.api import list_models, train_image_classification, load_model, export
result = train_image_classification(out="auto", model="vit/vit_pico", data={"dataset": "cifar10"})
list_models(task="image_classification")  # "family/variant" names, "vit/vit_pico" among them
```

**Commands**: `help`, `list_tasks`, `list_models`, `export`, `predict`, `convert`, and each registered task.
`-v` anywhere logs at DEBUG. `<command> help` prints that command's keys.

**A family trains one task**: each family lists the task it trains, and `model=` is checked against the task
before the data, the recipe or the run directory: `python -m train image_classification model=<a segmentation
family>/<variant>` exits 2 with the task the family trains and the families of this one, and the same holds the other
way round. The four segmentation families, `convunext`, `accunet`, `resnet_seg` and `convnext_seg`
(`train/api/segmentation_models.py`), train `image_segmentation`. Their `image_size` is an int (a square) or
`[height, width]`, each side a multiple of the family's stride: `2 ** depth` for ConvUNext (8 for `tiny` and `small`,
16 for `base` and `large`, 32 for `xlarge`, following a `depth` in `model_args`), 16 for AccUNet, 32 for `resnet_seg`
(8 with `model_args.stem_type=cifar`) and 16 for `convnext_seg` (4 for its `cifar10` variant), each measured by building
the variant. Measured on CPU: all build at a non-square size and return the input's size. AccUNet itself refuses a
side that is not a multiple of 16; ConvUNext does not (it resizes its decoder to its skips), so for it the rule is the
task's choice, made so that the skips meet the upsampled maps; the backbone families build at a size that is no
multiple and return a map of another size (ResNet18 at 50 px gives 64x64), which the rule refuses before the run.

**`image_segmentation`**: pairs of an image and a mask of class ids.

```bash
python -m train image_segmentation out=auto model=convunext/tiny data.dataset=oxford_pet epochs=30
python -m train image_segmentation out=auto model=accunet/base data.format=folder \
    data.train_images=imgs data.train_masks=masks data.num_classes=2 transform_args.image_size=128
```

* **Data**: `oxford_pet` (the local TFDS cache, never downloaded; three classes `pet`, `background`, `border`; no
  void), a `folder` of two directories joined by file stem, or a `csv` with an `image` and a `mask` column. Masks are
  single-channel PNGs of class ids; `data.ignore_index` names the void value, which is left out of the loss, `accuracy`,
  `miou`, the baseline and the analyzer. File data needs `transform_args.image_size` (files have no native size); Pet
  takes 128 from the recipe. The EXIF orientation is applied to images and masks alike. Pet is read at ONE TFDS version,
  `oxford_iiit_pet/4.0.0` (`segmentation_data.PET_TFDS_VERSION`, held equal to the installed builder's by a test): a
  directory that holds only another version is refused before the run directory is claimed. A 16-bit grey image keeps
  its high byte (`value >> 8`: 0..65535 becomes 0..255, a 12-bit image therefore reaches only 0..15, since the scale is
  fixed and never the image's own range) in training and in `predict` alike, a 16-bit RGB PNG is read by PIL with its
  high byte, and a mode `F` image, or a 32-bit `I` image with a value outside 0..65535, is refused by name: PIL's own
  conversion clipped them to white. **Refused before `fit`:** a 1-bit mask with `data.ignore_index=255` (a 1-bit PNG
  reads as 0 and 255, so every foreground pixel would be void and the run would train on one class; the message names
  the collision), and a declared class that has no pixel in any mask of the fit split (named, with the usual cause:
  `data.class_names`, a void value that is also a class, or a `data.max_samples` cut).
* **Black and white masks** (plan 98b866fb step 4, D-016): a mask stored as exactly 0 and 255 is refused by default, and the
  message points at `data.mask_threshold` (`T`, `0 < T < 255`), which reads a pixel ABOVE `T` (strictly: a pixel equal to `T` is
  background) as class 1 and the rest as class 0, for an 8-bit grey and a 1-bit PNG alike (equal classes, tested). It needs
  exactly 2 classes and no `data.ignore_index`, and is refused by key before the run directory is claimed for a palette mask
  (an index is not an intensity) and a 16-bit mask (its scale is unknown). The one decoder applies it, so the pre-claim sample,
  the checks, the pipelines and the class counts all see the classes; `task.json` records it, the data fingerprint includes it,
  and a resume with another value is refused naming `mask_threshold`. `predict` is unaffected (the key is for masks only).
  Example: `python -m train image_segmentation model=convunext/tiny data.format=folder data.train_images=... data.train_masks=...
  data.num_classes=2 data.mask_threshold=127 transform_args.image_size=128`.
* **Converting ADE20K** (plan 98b866fb step 5, D-017): the ADE20K on disk is the FULL 2021_17_01 release (3,688 classes in
  RGB `_seg.png` files coded `(R // 10) * 256 + G`), not the 150-class SceneParse150 benchmark, so it cannot be read as masks.
  `python -m train convert ade20k root=<release> out=<new dir>` writes, OUTSIDE the source tree, one 8-bit PNG of class
  indices per image (`255` is void), `train.csv` and `val.csv` (columns `image` and `mask`; `image` is the original JPEG,
  never copied), `mapping.json` (every class with its release ids and names, its pixels and images in train and val, the
  coverage) and a YAML data file that `python -m train image_segmentation data=<out>/data.yaml model=convunext/tiny
  transform_args.image_size=256` reads (`val.csv`, the benchmark's 2,000 validation images, is the TEST split; the selection
  split is a slice of train). A capped run is `data=<out>/data.yaml data.max_samples=4000` (the command line wins over the file,
  see Keys above). `mapping=official` (the default) is the MIT SceneParse150 class set
  through the benchmark's own id table (`objectInfo150.txt` and `convertFromADE/mapFromADE.txt` of CSAILVision/sceneparsing,
  held in `dl_techniques.datasets.vision.ade20k.SCENE_PARSE_150`), checked against the release's `objects.txt`: it is refused,
  naming the class, if a class's release names share no synonym with the benchmark's. Class 0 of the benchmark ("other
  objects"), the unlabelled pixels and the 3,538 release classes outside the 150 all become the void value, which is what
  mmsegmentation's `reduce_zero_label` does to the benchmark's own PNGs. `mapping=frequency k=N` instead takes the `N` classes
  with the most TRAIN pixels (a counting pass over every train mask comes first, kept in `pixel_counts.json`). The command is
  resumable and deletes nothing: `manifest.jsonl` records each finished image, a rerun skips a mask whose file exists at the
  recorded size, every file is written to `<name>.tmp` and moved into place, and `root`, `mapping` or `k` changed on a resume
  is refused naming the key. An `out` inside `root`, or around it, is refused; so is a non-empty directory that holds no
  manifest. A pair whose JPEG and mask differ in size, whose JPEG carries an EXIF orientation, or that cannot be decoded is
  excluded and listed in `mapping.json`. **This is not the SceneParse150 benchmark**: the training split here is the
  release's 25,574 images (25,258 `ADE_train_` and 316 `ADE_frame_` video frames; the benchmark's is 20,210) at full size,
  where the benchmark rescaled every image to a short side of at most 512, and the annotations are the release's own; an
  mIoU measured on it is not comparable to published numbers. A class has to have a pixel in the fit split (`data.max_samples` cuts it), or the run is refused before `fit`.
  **Measured, untuned** (plan 98b866fb step 8, D-019; the real conversion took 3 min 11 s with 8 workers for 27,574 images and
  250 MB of masks): `data.max_samples=4000` (fit 3,600, selection 400, test the 2,000 `val.csv` images, which no cap reaches), `convunext/tiny`, 256 by 256 px, batch 16, 10 epochs on one RTX 4090: best `val_miou`
  0.0572 at epoch 10 (the curve flattens: 0.0568 at epoch 9; the majority-class baseline is 0.0012), test mIoU 0.0521, test pixel accuracy 0.534; 55 of the
  150 classes have a test IoU above 0 and 23 above 0.1 (`sky` 0.820, `road` 0.523, `building` 0.506, `grass` 0.472). 9.7 minutes of `fit`. A smoke-scale result of
  a 1.9M-parameter model on 14% of the training images, not a score. **Re-run on the corrected ConvNeXt V2 block** (plan 98b866fb step 10c, D-037; the run
  of step 8 measured 0.0343, 0.0320, 0.465 and 32 classes above 0 on the old block, whose layer scale started at 1e-4 under an L2 and a cap and whose GRN started at ones): same command, same seed. The cap has a floor: class 106 (`canopy`) has no pixel in the
  fit split of `max_samples=1000` (seed 42), which the run refuses before `fit` naming the class; 2000 and above hold all 150.
* **Converting COCO** (plan 98b866fb step 6, D-018): the COCO 2017 on disk has instance annotations only (no stuff, no panoptic file),
  so `python -m train convert coco root=<coco_2017> out=<new dir>` can write semantic masks of `background` (class 0, every
  pixel that is no annotated thing, stuff included), the 80 things (1 to 80, in category-id order) and void 255, with the same
  outputs, manifest, resume and refusals as `convert ade20k`. It needs `pycocotools` (installed in the project environment,
  NOT a declared dependency; a missing one exits 2 naming it). The rules: a crowd region (`iscrowd=1`) is void, as the COCO
  evaluation ignores it; a pixel covered by instances of two DIFFERENT classes is void and one class twice keeps its class
  (the torchvision segmentation reference voids every overlap, and cocostuffapi and panopticapi raise on one); the result does
  not depend on the order of the annotations. Images with no annotation are kept as all-background masks. `val2017` is the
  TEST split of the data file, as in ADE20K. **This is not COCO-Stuff (171 classes) or COCO panoptic**: its mIoU is not
  comparable to published numbers, and most of its pixels are class 0.
  **Measured, untuned** (step 8, D-019; the real conversion took 39 min 1 s with 8 workers for 123,287 images and 427 MB of
  masks): `data.max_samples=4000` (fit 3,600, selection 400, test all 5,000 `val.csv` images: the cap bounds the train pool only, D-022,
  and the run was repeated at the iteration 1 gate for that; below 3,000 class 79, `hair drier`, has no pixel in the fit split and the run is
  refused), `convunext/tiny`, 256 px, batch 16, 5 epochs: best `val_miou` 0.0138 against a majority-class baseline of 0.0091 (on the
  selection split), test mIoU 0.0122, test pixel accuracy 0.727 (predicting background everywhere scores 0.719 and a mIoU of
  0.0089 on the 5,000 test images, 0.723 and 0.0091 on the selection split): the model learned the background and `person` (IoU 0.214)
  and 9 other classes above 0 (`zebra` 0.016, `banana` 0.014). **Re-run on the corrected ConvNeXt V2 block** (step 10c, D-037; the old block gave 0.0118, 0.0106, 0.721,
  `person` 0.123 and 5 other classes above 0): same command, same seed.
* **Converting EMNIST**: the six MATLAB files of the release (`emnist-{balanced,byclass,bymerge,digits,letters,mnist}.mat`,
  MATLAB v5, read with `scipy.io.loadmat`) are a classification dataset, so
  `python -m train convert emnist root=<the MATLAB directory> out=<dir>` writes ARRAYS, not masks: one
  `emnist_<variant>.npz` per split (`x_train`, `y_train`, `x_test`, `y_test` and the writer ids), a `mapping.json` that is
  the one home of the class names and of the measured `[0, 1]` train statistics, and a generated `README.md`. A subdirectory
  of `root` is allowed for `out` (the source is six files at its top level, so a fresh `out` beside them collides with
  nothing); `out` equal to `root` is refused. `variants=all` (the default) is ALL SIX: a directory holding some of them is
  refused, naming the files it lacks; `variants=balanced,digits` converts a subset, and a later run of another subset keeps
  the entries of the splits it does not name. It is resumable without the mask manifest: each `.npz` is written to `.tmp` and
  moved into place, and a split whose source file's sha256 is unchanged is not converted again (the digest is the resume key,
  so another source file with the same name IS converted again). Read the result with
  `dl_techniques.datasets.vision.emnist.load_emnist`. Three measured traps the conversion handles for you: the MAT files
  store the images TRANSPOSED (one `transpose(0, 2, 1)`; the common "transpose then flip left-right" snippet is wrong),
  `letters` labels are 1-based where the other five splits are 0-based (all six are served 0-based), and `emnist-mnist` is
  NOT `keras.datasets.mnist` (same 60,000/10,000 sizes, different images; its `[0, 1]` train mean is 0.17330445 against
  0.13066048). **Measured**: the full conversion of all six splits took 3 min 54 s and wrote 731 MB, 264 MB of them
  `emnist_byclass.npz` and 264 MB `emnist_bymerge.npz` (deflated `uint8`, against 1.77 GB of pixels) on 2026-12-16.
* **SUT-Crack** (pavement cracks, `pavement_defect/SUT-Crack/segmentation/{Original Image,Ground Truth}`; plan 98b866fb step 7,
  D-007). **Measured**: 130 pairs joined by the stem (`1` to `130`), JPEG photographs and 1-bit PNG masks of 3024 by 4032 pixels
  holding exactly {0, 255}. 119 JPEGs are stored 4032 by 3024 with EXIF orientation 6 (the loader turns them upright, so
  image and mask are both portrait, 3024 wide by 4032 high) and 11 are stored upright. After `data.mask_threshold=127` the crack
  is 1.32% of all pixels (0.32% to 9.36% per image, no image without a crack), so predicting background everywhere scores a
  mIoU of about 0.49 and a pixel accuracy of about 0.987. There is no test split in the folder, so a `folder` run has the
  selection split only (no test metrics, no figures, no analyzer):
  ```bash
  python -m train image_segmentation out=auto model=convunext/tiny data.format=folder \
      data.train_images="<root>/Original Image" data.train_masks="<root>/Ground Truth" \
      'data.class_names=["background","crack"]' data.mask_threshold=127 'transform_args.image_size=[512,384]' \
      epochs=20 batch_size=4
  ```
  For a held-out test split, list one: **the stems divisible by 5 (every fifth in numeric order, 26 pairs) are the test listing and
  the other 104 are train**, with no random state; `validation_split` 0.1 of train is the selection split (10 pairs, so 94 fit
  pairs), and the test split never selects. The listing is two CSV files, by absolute path:
  ```python
  import csv, pathlib
  src, out = pathlib.Path("<root>"), pathlib.Path("sut_crack")  # <root> holds "Original Image" and "Ground Truth"
  out.mkdir()
  stems = sorted(int(p.stem) for p in (src / "Original Image").glob("*.jpg"))
  for name, keep in (("train", lambda s: s % 5 != 0), ("test", lambda s: s % 5 == 0)):
      with open(out / f"{name}.csv", "w", newline="") as f:
          w = csv.writer(f)
          w.writerow(["image", "mask"])
          w.writerows((src / "Original Image" / f"{s}.jpg", src / "Ground Truth" / f"{s}.png") for s in stems if keep(s))
  ```
  ```bash
  python -m train image_segmentation out=auto model=convunext/tiny data.format=csv \
      data.train_csv=sut_crack/train.csv data.test_csv=sut_crack/test.csv \
      'data.class_names=["background","crack"]' data.mask_threshold=127 'transform_args.image_size=[512,384]' \
      epochs=20 batch_size=4
  ```
  `[512,384]` is `[height, width]`: the portrait 4:3 shape at about 1/8 of the photograph. **Batch 4 is measured** (D-036's rule: 20
  real steps on this data, GPU 0, the recipe's other values): 16 runs out of memory (it asks for 27.6 GB), 8 completes 22 steps
  with a peak of 18,014 MiB but with one allocator garbage collection (so it does not fit by the rule), 4 completes 23 steps at
  9,888 MiB with none (0.27 s per step). **Measured, untuned, one seed** (`convunext/tiny`, 1.94M parameters, 20 epochs
  asked, the recipe's learning rate 1e-3 left alone, RTX 4090): all 20 epochs ran (patience 10 did not fire) and the best
  epoch was 11; best `val_miou` 0.6548 against a majority-class baseline of 0.4903 on the 10 selection pairs (the curve is noisy:
  0.61 to 0.65 from epoch 5 on, ten images), **test mIoU 0.7072** (best weights; 0.7121 final weights) and test pixel accuracy
  0.9910 against 0.9872 for predicting background everywhere. Test IoU per class: background 0.9909, **crack 0.4234** (precision
  0.699, recall 0.518; the prediction follows the long cracks and adds small spots, see `visualizations/predictions_best.png`).
  460 s of `fit`. A one-seed result on 26 test photographs of a 94-pair fit split, not a benchmark: the split rule is this
  repository's own, so it is not comparable to a published SUT-Crack number. **Re-run on the corrected ConvNeXt V2 block** (step 10c, D-037); the step 7 run on the
  old block stopped after 15 epochs (best epoch 5) with `val_miou` 0.6666, test mIoU 0.7155 (0.7071 final), pixel accuracy 0.9907 and crack IoU 0.4403.
* **Recipes** are the legacy trainers' defaults (`train.convunext`, `train.accunet`, both deleted by plan 0cf2bb0d; the defaults are frozen with their lines in `tests/test_train/test_api/test_image_segmentation_task.py`): AdamW, 30 epochs, batch 16, a
  horizontal flip; ConvUNext lr 1e-3, AccUNet lr 1e-4 with 2 warmup epochs. Three values differ on purpose. The monitor is
  `val_miou`, a maximum; both legacy trainers default to `val_loss`. AccUNet trains the cross-entropy, where its
  legacy trainer trains `combo` (0.5 dice + 0.5 cross-entropy, one-hot targets, no void label); `loss_args.name=ce_dice` is
  the same two terms at weight 1 each, per image, with void left out, and the run log says so. And **AccUNet's batch is 8**: batch
  16 runs out of memory at the first step on a 24 GB card (RTX 4090 with 17.4 GB free) in the legacy trainer and in this
  task alike, batch 8 peaks at 7.6 GB (20 steps, no allocator collection; `tests/test_train/test_api/accunet_memory_evidence.json`).
  The learning rate stays 1e-4, not scaled for the batch: the legacy trainer has no batch rule, and the batch-8
  smoke (3 epochs) learned, `val_miou` 0.31, 0.41, 0.47.
* **Backbone families `resnet_seg` and `convnext_seg`** (plan 98b866fb step 2, D-012): the classifier's own factory with
  `include_top=False` and ONE `SegmentationHead` on its last feature map, in one functional model (`Input -> backbone ->
  segmentation_head`), an FCN-32s-shaped network (Long et al. 2015, arXiv 1411.4038, section 4.1: a single stream, the
  classifier's final map predicts, in-network learned upsampling) with no skip connection. They are the coarse baseline of
  the task, not a competitor of the U-Nets: the paper's own table has FCN-32s at 59.4 mean IU against 62.7 for FCN-8s, and
  DeepLab v3 (arXiv 1706.05587, section 3.1) states that an output stride of 16 gives coarser maps than 8. The variants are
  the classifiers' own (`resnet/resnet18` .. `resnet152`; `cifar10`, `tiny` .. `xlarge`; one table, not a copy), the
  head is the library's `SegmentationHead` with EVERY setting passed (`use_skip_connections=False`, `use_attention=False`,
  `use_ffn=False`, `dropout_rate=0.0`, `normalization_type=layer_norm`, `activation_type=gelu`,
  `hidden_dim=min(256, backbone channels)`: 256 is the head's default and the width of DeepLab v3's ASPP; the head's own
  defaults changed once, `use_ffn=True` and `dropout_rate=0.1`, and a test fails when the head gains a knob). **Stride**,
  measured by building every variant at 128x256: ResNet 32 (8 with `model_args.stem_type=cifar`); ConvNeXt V1
  `strides ** len(depths)`, because the model uses ONE `strides` for the patchify stem and every downsampler (the paper
  uses 4 and 2, a stride of 32): the classifier's `strides=4` gives 256 and a 1x1 map at 128x256, so `convnext_seg` sets
  `strides=2`, which gives 16 (4 for `cifar10`, which has two stages). A `model_args.strides` whose total is no power of two is
  refused by name, as are a bad `stem_type` and the keys the adapter sets (`include_top`, `head_config_overrides`,
  `pretrained`, `name`, and for ResNet `enable_deep_supervision`). `load_model` tells the families and variants apart by the
  nested backbone's own layers (`ResNet`: `blocks_per_stage`, `filters_per_stage`, `block_type`; `ConvNeXtV1`: `depths`,
  `dims`); a ConvNeXt V2 body under a `convnext_seg` record is refused. **Recipes** have no legacy source: the optimizer
  settings are ConvUNext's (AdamW, lr 1e-3, weight decay 1e-4, no warmup, per-variable clipnorm 1, cosine to 1%), 30
  epochs, patience 10, a flip, `val_miou`, Pet at 128 px: the same data, loss and pipeline, an untuned starting point and
  not a result. **`optim_args.optimizer=sgd` with a positive `optim_args.weight_decay` is refused for every segmentation family**
  (exit 2 before `open_run`, the message names both keys): sgd's decay is an L2 penalty on the model's kernels, the
  segmentation task builds none, and the two backbone families end in a head that takes no kernel regularizer, so the number would
  be dropped without a word (it was, before plan 98b866fb D-047); use `optim_args.weight_decay=null` or the AdamW the recipes use.
  Both backbone families keep them, `convnext_seg` included, for every variant. **The `convnext_seg` rate was
  1e-4 (1e-3 for `cifar10`) while the V1 block's layer scale started at 1.0, and is 1e-3 now** (plan 98b866fb step 10b, D-034):
  on that old layer scale `tiny` stayed at the pixel prior at 1e-3 (test mIoU 0.370 and 0.370, seeds 42 and 43), and reached 0.597
  and 0.601 at 1e-4. With the paper's layer scale (start 1e-6, no cap, no penalty) `tiny` trains at 1e-3 and is ahead of 1e-4 on both
  seeds, test mIoU 0.550 against 0.507 (seed 42) and 0.537 against 0.529 (seed 43), and `cifar10` is ahead at 1e-3, 0.673
  against 0.628 (seed 44): modest and uneven margins (0.043, 0.009, 0.045), and every number is lower than on the old layer scale
  at its best rate (`tiny` 0.55 against 0.60, `cifar10` 0.67 against 0.67 at 1e-3, 0.63 against 0.67 at 1e-4). The rows are in
  `tests/test_train/test_api/convnext_seg_lr_evidence.json`, held by a test. `small`, `base`, `large` and `xlarge` have been
  measured at neither rate and take the same 1e-3: a first run of one that stalls at the pixel prior should try a lower rate.
  Every `convnext_seg` number in this section was measured on the paper's layer scale in step 10b. Step 10c changes ConvNeXt V2 only
  and `convnext_seg` is V1: built at the same seed, `convnext_seg/cifar10` and `convnext_seg/tiny` give identical weights and identical
  outputs before and after it (`scratch_step10c/convnext_seg_unchanged_{head,fix}.json`), so those runs were not repeated. The ConvUNext
  numbers below (Pet, SUT-Crack, ADE20K, COCO) are V2 and were re-measured by step 10c.
  **Measured on Oxford-IIIT Pet** (30 epochs, 128 px, batch 16, RTX 4090, the recipes as shipped; majority-class baseline
  0.199): `resnet_seg/resnet18` (12.8M parameters, 8 minutes) best `val_miou` 0.631 at epoch 28, test mIoU 0.633;
  `convnext_seg/tiny` (30.0M, 15 minutes) 0.544 at epoch 28, test 0.550 (seed 42, the paper's layer scale at lr 1e-3; the old
  layer scale at 1e-4 gave 0.597 and 0.597). Both are the coarse baseline, not a U-Net's
  score: `convunext/tiny` through the same task (1.94M parameters, 12 minutes, seed 42) reaches best `val_miou` 0.720 at epoch 23,
  test mIoU 0.725 (the pristine fcf2866d8 code, whose V2 block had the old layer scale and GRN init, gave 0.715 and 0.720 on the
  same command: +0.005 and +0.004, not attributable at the 0.01 rule; step 10c, D-037). **Batch 16**, measured by D-036's procedure (20 real steps on Pet at 128 px on the 24 GB card, with another
  session's two `llama-server` processes holding 15.9 GB of it; `tests/test_train/test_api/backbone_seg_memory_evidence.json`):
  16 fits `resnet18`, `resnet50`, `resnet152`, `convnext_seg/cifar10` and `convnext_seg/tiny` (peaks 1.4 to 2.8 GB);
  `convnext_seg/base` needs batch 8 (16 completes with an allocator collection) and `convnext_seg/xlarge` did not fit at any
  batch from 16 down to 1 on the card as it was shared (it asked 9.0 GiB at batch 16 and 5.1 GiB at 8; from batch 4 down the
  353M parameters, their optimizer state and the workspace had already taken the 8.6 GiB that were free). `init=` takes a
  classification run of the backbone's family (`resnet` for `resnet_seg`, `convnext_v1` for `convnext_seg`): its weights land
  under `backbone/` and `segmentation_head` starts fresh (see "Starting from an earlier run" below); the classes' own `pretrained=<path>`
  does load the backbone (9 layers for `resnet18`, 25 for `convnext_v1/tiny`), which these families refuse as a model
  argument for now.
* **Losses** (`loss_args.name`, plan 98b866fb step 3, D-014): `ce` (the default, Keras' sparse cross-entropy on logits with
  the void value left out), `dice`, `ce_dice` and `focal` (`dl_techniques.losses.sparse_segmentation_loss`, logits and sparse
  targets, a void pixel changes neither value nor gradient). `dice` is the soft Dice of MONAI's `DiceLoss` at its defaults
  (and nnU-Net's formula): per image, per class, the mean over ALL classes (background included, which nnU-Net's trainer
  leaves out with `do_bg=False`), a linear denominator and
  `loss_args.dice_smooth` (default 1e-5, MONAI's, which nnU-Net's trainer also passes; must be positive) in numerator and denominator. `focal` is Lin et al.'s focal loss
  (arXiv 1708.02002, eq. 4) in its softmax form, `-(1 - p_t)^gamma log p_t`, `loss_args.focal_gamma` default 2 (0 is the
  cross-entropy); there is no `alpha`, which balances the two classes of a sigmoid problem and would only rescale a softmax
  pixel. `ce_dice` is the per-image cross-entropy plus `dice`, weights 1 and 1 (nnU-Net's `DC_and_CE_loss`). **One value per
  image**: the three new losses average the valid pixels of each image and Keras averages the images, while `ce` is Keras'
  mean over the BATCH's valid pixels, so with void they weight images against pixels and their values are not comparable
  to `ce`'s (no void: equal). A knob the chosen loss does not read (`dice_smooth` for `focal`, `focal_gamma` for `dice`,
  either for `ce`) exits 2 naming the key. For any loss but `ce` the summary's `init_scale_warning` is `null` and a note
  names the loss: ln(C) is the cross-entropy of a uniform prediction and describes no other loss. The AccUNet recipe stays
  `ce`; to train what its legacy trainer calls `combo` use `loss_args.name=ce_dice`.
* **What `val_loss` is**: Keras averages the cross-entropy of a batch over its valid pixels and then averages the
  batches weighted by images, so `loss` and `val_loss` are NOT the cross-entropy pooled over every valid pixel; with a void
  label the two differ whenever the void share differs between batches. `accuracy` and `miou` ARE pooled over every valid
  pixel. That is why the best epoch is chosen by `val_miou`, and the summary says it in `notes`.
* **Success** is the best `val_miou` strictly above the bar, which is `metric_args.success_threshold` when you give one
  (then reaching it is enough) and else the mIoU of predicting the majority class of the selection split for every valid
  pixel, stated in the summary as `majority_class_baseline`. A run that cannot beat a constant has not learned a
  segmentation, and a model that predicts the majority class everywhere scores exactly that baseline, so "above" is
  compared in `float32` (Keras' dtype) with a band of 16 `float32` steps of the baseline (about 1e-6): a bare `>=` of
  the `float32` metric against the `float64` baseline called such a model a success in 8 of 20 measured cases. The
  summary's notes say so.
* **The reload check** (`model_loading_validated`, and `model_loading_check` for what it measured) reloads
  `final_model.keras` and compares it with the model that wrote it: the weights must be EQUAL array by array, and the
  scores must differ by at most `1e-5 + rtol * (the largest score)`, with `rtol` 3e-4, the reloaded model predicting through
  the SAME call path as the one in memory. The absolute 1e-5 of the classification check is wrong for scores of scale 220
  (AccUNet's correct file differed by 0.3 on the RTX 4090 and was reported false with a true `success` and no note). The
  difference that remained after a relative tolerance was a difference of call paths, not of rounding: `load_model(compile=False)`
  runs no `compile`, so Keras resolves `jit_compile="auto"` to XLA on a GPU, while AccUNet's own `compile` forces XLA off (its
  backward pass cannot compile), and under TF32 the same weights differed by 1.7% to 15% of the largest score between the two
  paths (2 of the 4 AccUNet loss cells of the iteration 1 gate reported `ok_reload_unverified` with equal weights). The check now
  copies the in-memory model's `jit_compile` and `run_eagerly` onto the reloaded one before it predicts. Measured on the RTX 4090 with
  short real fits (`tests/test_train/test_api/reload_call_path_evidence.json`): a correct file differs by exactly 0.0 through one path in
  all seven probes (AccUNet with TF32 on and off, ConvUNext, `resnet_seg`, `convnext_seg`), against up to 5.5e-2 through the old two
  paths; of the 27 cells of the gate that were not AccUNet, and so already on one path, 26 show 0.0 and one 2.8e-5 (XLA's autotuning
  between two compilations). 3e-4 is ten times that worst, and 6.7 times under the smallest wrong file seen, ONE kernel scaled by 1.01
  (0.0020 of the largest score); every planted wrong file (that, noise, a fresh initialisation) is false by its outputs and by its weights, and the
  weights are compared exactly because no output tolerance sees a change under its own size. The summary's `model_loading_check` says the largest difference, the tolerance, whether
  the weights were equal, the argmax agreement, whether TF32 was on and the `jit_compile` both models used. **Whenever the check is false** the status is
  `ok_reload_unverified` (not `ok`) and a note says what was measured; the run's other numbers stand.
* A conformal level (`analysis_args.conformal_alpha`) is refused: a segmentation run has no set of classes per image.
* **Figures** (`analysis_args.figures`, and only with a test split): `visualizations/` gets a grid of four fixed
  test pairs after every epoch (`epoch_NNN_seg_grid.png`, NNN 000 being the untrained model: image, ground truth,
  prediction), the training dashboard, and at the end, for the BEST weights, `predictions_best.png`, `miou_curve.png`,
  `per_class_scores.png`, `confusion_matrix.png` and `segmentation_report.json`, the last three being the pooled confusion over every pixel of
  the test split (its mIoU and pixel accuracy equal `test_metrics_best`'s), and, when the best epoch is not the last, `best_vs_final_predictions.png`
  (image, ground truth, the prediction of the best weights and of the last epoch's weights, on the same pairs as `predictions_best.png`). Void is drawn grey, listed as `void` in the
  legend and left out of every row's pixel accuracy. More than three classes get a longer palette whose first three
  colours are the Pet trainer's; a legend of more than 24 classes lists the first ones shown and says how many more;
  more than 12 classes draw IoU bars only. The model analysis takes the per-pixel path: void is dropped before the
  calibration, which reads a uniform sample of at most 100,000 pixels.

**`image_denoising`** (plan d483ffab): a blind denoiser trained on folders of clean images; the pipeline adds the noise. The clean
image is the target, so there is no label, no class and no test split in the usual sense. Pixels are in `[0, 1]`, sigma is on that
scale (`sigma_255 = 255 * sigma`) and the model has no sigma input. `out`, `model`, `data.train_dirs` and `data.val_dirs` are
required (directories searched recursively for png, jpg, jpeg and bmp files).

```bash
python -m train list_models task=image_denoising
python -m train image_denoising              # every key of the task, its type and default
python -m train image_denoising out=auto model=bfconvunext/tiny epochs=24 transform_args.patch_size=64 \
    'data.train_dirs=["/media/arxwn/data0_4tb/datasets/coco_2017/train2017","/media/arxwn/data0_4tb/datasets/div2k/train"]' \
    'data.val_dirs=["/media/arxwn/data0_4tb/datasets/div2k/validation"]' \
    'data.test_dirs=["kodak24=/media/arxwn/data0_4tb/datasets/kodak24","cbsd68=/media/arxwn/data0_4tb/datasets/CBSD68/original"]'
```

```python
from train.api import train_image_denoising, load_model
result = train_image_denoising(out="auto", model="bfconvunext/tiny", data={"train_dirs": ["<dir>"], "val_dirs": ["<dir>"]})
denoised = load_model("<run>/final_model.keras").predict("noisy.png")["denoised"][0]   # raw float32, the input's size
```

* **Families** (`train/api/denoising_models.py`; each trains this task only: `python -m train image_denoising model=vit/vit_pico` exits 2 naming
  the families of this task, and the other ten tasks refuse these five the same way). `bfcnn`, `bfunet` and `bfconvunext` are bias-free (`ModelSpec.properties` holds
  `"bias_free"`: no additive constant anywhere, so `f(a x) = a f(x)`; the three are checked, see Homogeneity below);
  `convunext_biased` (ConvUNext with `use_bias=true`, its own family because the segmentation family forces
  `output_channels` to the class count) and `scunet` carry constants and are never checked. `scunet` has no variants table in the
  library, which publishes one network: `SCUNET_VARIANTS` is this API's, `base` the published network and `tiny` and `small`
  smaller ones nobody tuned.

| Family | Bias-free | Variants | Each side of an image must be a multiple of | Batch of the recipe |
|---|---|---|---|---|
| `bfcnn` | yes | `tiny` `small` `base` `large` `xlarge` | 1 (no stride) | 16 |
| `bfunet` | yes | `tiny` `small` `base` `large` `xlarge` | `2 ** depth`: 8 for `tiny` and `small`, 16 for `base` and `large`, 32 for `xlarge` | 16, `base` 4 |
| `bfconvunext` | yes | `tiny` `small` `base` `large` `xlarge` | the same as `bfunet` | 16, `base` 4 |
| `convunext_biased` | no | `tiny` `small` `base` `large` `xlarge` | the same as `bfunet` | 16, `base` 4 |
| `scunet` | no | `tiny` `small` `base` | 1 (it pads to 64 inside) | 8 |

`transform_args.patch_size` must be a multiple of the family's number (refused before the run directory is claimed, with the
stride named); `predict` and `export` pad to it themselves. Every recipe is the legacy denoiser's optimizer: AdamW, lr 1e-3,
weight decay 4e-3, a global clip norm of 1.0, cosine over the whole run, 100 epochs. The bias-free recipes build what the legacy
trainers build (batchnorm, LeakyReLU with slope 0.1, the trainable Gabor stem of the two U-Nets, ConvNeXt v1 blocks).
`compile_options` returns `{"jit_compile": False}` for `bfunet`, `bfconvunext` and
`convunext_biased` under `precision=mixed_float16` (XLA rejects the gradient of their bilinear upsampling, measured on an RTX 4090 in step 2, which covered all five families) and
nothing for `bfcnn`, `scunet` or float32. `mixed_bfloat16` was not measured and gets the default.
* **Keys with a default** (the rest are the shared groups; `python -m train image_denoising` lists all):

| Key | Default | What it does |
|---|---|---|
| `data.max_train_files` | `10000` | files used per epoch, split equally over `data.train_dirs` (a directory with fewer files repeats them, so COCO does not drown DIV2K); `null` uses every file once |
| `data.max_val_files` | `500` | validation files, a subset chosen by `data.val_seed` alone |
| `data.test_dirs` | `null` | held-out sets scored on whole images after training, each `<directory>` or `<name>=<directory>` |
| `data.noise_kind` | `"additive"` | `additive`, `multiplicative` or `composite` (formulas below) |
| `data.noise_sigma_min` | `0.0` | lowest sigma of a patch |
| `data.noise_sigma_max` | `0.25` | the last value of the curriculum's upper bound, and the upper bound of the validation sigma |
| `data.noise_sigma_max_start` | `0.025` | the upper bound at epoch 0 |
| `data.noise_composite_ratio` | `null` | composite noise only (`null` reads 0.5, the legacy ratio); refused for another kind |
| `data.noise_clip` | `false` | clip the noisy input to `[0, 1]` |
| `data.curriculum_schedule` | `"linear"` | `linear`, `cosine` or `exp` |
| `data.curriculum_epochs` | `"auto"` | epochs the upper bound takes to reach `data.noise_sigma_max`; auto is `max(1, round(0.8 * epochs))` |
| `data.val_seed` | `0` | seed of the validation crops, sigmas, noise and files; not tied to `seed` |
| `transform_args.patch_size` | `256` | side of the square crops, at least 16 (SSIM's window is 11 pixels) |
| `transform_args.patches_per_image` | `4` | crops per decoded image per epoch (and fixed crops per validation image) |
| `transform_args.augment` | `"auto"` | `none`, `flip` or `dihedral`; auto is the recipe's, a flip for folder data |
| `transform_args.channels` | `3` | 1 (grey) or 3 (RGB): every image is decoded to this many channels |
| `metric_args.watch_metric` | `"auto"` | the metric that picks the best epoch inside the selection window, which starts at the curriculum's last epoch whatever the metric; auto is `val_psnr`; accepted: `val_psnr`, `val_ssim`, `val_mae`, `val_loss` (fixed validation set) and the training `loss`, `psnr`, `mae`, `ssim` (noisier: fresh noise draws each epoch) |
| `metric_args.success_gain_db` | `"auto"` | auto is 1.0 dB, an inferred number and not a literature value |
| `metric_args.test_sigmas_255` | `[15.0, 25.0, 50.0]` | noise levels, on the 0-255 scale, of the held-out cells |
| `optim_args.warmup_epochs` | `"auto"` | `max(1, round(0.1 * epochs))` for a cosine schedule (the legacy rule: 10 at the recipe's 100 epochs), 0 for a constant one |

The loss is `loss_args.name=mse`, with `mae` and `charbonnier` as the other choices (a bias-free family accepts `mse` only).
`analysis_args.conformal_alpha` is refused (a conformal set is a set of classes, and a denoiser has none), and so is a
`data.curriculum_epochs` above `epochs`. The validation split is batched at `batch_size`, so `analysis_args.eval_batch_size`
moves no validation number.
* **Defaults that differ from the legacy trainers** (`train.bfunet.train_convunext_denoiser` and its siblings), each on purpose.
  (1) `data.noise_clip` is false, where the legacy trainers clip the noisy input by default: the clip makes the noise non-Gaussian near 0
  and 1 (on a Kodak crop it changed 0.09, 0.50, 4.48 and 8.85 percent of the pixels at `sigma_255` 15, 25, 50 and 63.75), and the
  residual of a bias-free denoiser is the score of the noisy-image density (Miyasawa, Tweedie) only for additive noise that is not
  clipped. The output is never clipped either, except where a PNG is written. `score_identity` in the summary says whether the
  reading holds for the run. (2) The noise is stateless and the epoch is finite: every random number is a function of a seed,
  every file is decoded once before `fit`, a flat black image leaves the list (logged), and an epoch is exactly
  `files * transform_args.patches_per_image` patches; the legacy pipeline is an endless stream of stateful `tf.random` draws.
  (3) Validation is fixed: crops, sigmas and noise are keyed on `(data.val_seed, index)`, so `val_psnr` is a function of the weights
  alone (equal across epochs, across a resume and across the seeds of the training stream); the legacy validation draws fresh noise
  every epoch from a file set that depends on the seed. `val_psnr` is the mean over patches of each patch's PSNR at `max_val` 1,
  capped at 70 dB per patch, the statistic of the legacy `val_psnr_metric` column. (4) `data.curriculum_epochs` is 0.8 of the
  epochs, where the legacy curriculum spans all of them, and the checkpoint is selected only from the curriculum's last epoch (the
  selection window below). (5) The patience of `checkpoint_args.early_stopping_patience` (the recipe's 100) counts from the window's start, and the
  legacy trainers switch early stopping off; the warmup follows the epochs as the legacy rule does (`max(1, round(0.1 * epochs))`),
  not as the recipe's fixed 10 would. (6) `transform_args.augment` is a
  flip, where the legacy augmentation is dihedral (flips and quarter turns; `transform_args.augment=dihedral` draws the same kind of
  patch, and the two were not compared bit for bit).
* **Noise.** A patch's sigma is uniform in `[data.noise_sigma_min, u]`, where `u` is the curriculum's upper bound for the epoch
  (`data.noise_sigma_max_start` to `data.noise_sigma_max` over `data.curriculum_epochs`, shaped by `data.curriculum_schedule`);
  the validation sigma is uniform in `[data.noise_sigma_min, data.noise_sigma_max]`. With `n`, `n'` standard normal and `s` the patch's sigma:
  `additive` is `y = x + n s`, `multiplicative` is `y = x (1 + n s)` and `composite` is `y = x (1 + n s) + n' r s` with `r` from
  `data.noise_composite_ratio`. Each is a pure function of `(clean, sigma, seed)`, with a test of its variance against the formula.
  Any family may train on any kind; only additive noise keeps the residual a score, and the held-out cells below follow the run's kind.
* **The selection window.** The checkpoint saves nothing and early stopping counts nothing before epoch `data.curriculum_epochs - 1`
  (0-based), so the model that is selected has trained on the full noise range it is scored on. A run of 24 epochs has a
  curriculum of 19, a window of 6 epochs from index 18. Runs of 1, 2 and 3 epochs have windows of 1, 1 and 2 (reported, not refused).
  `final_model.keras` is the deliverable; the summary's `selection` block holds `start_epoch`, `window_epochs`, `curriculum_epochs`,
  `best_epoch` and `final_is_best`, and `best_epoch` is the best of the window, the epoch `best_model.keras` holds. The verdict:
  `success_value` is the best `val_psnr` of the window minus `input_psnr` (the PSNR of the noisy validation set, taken by running an
  identity model through the same metric objects before `fit`), `success_threshold` is `metric_args.success_gain_db`, and a run that
  does not clear it exits 1 with both numbers in the summary. The epoch-0 check is the ratio of the untrained model's loss to the
  identity's (`initial_loss_ratio`) with no verdict on the initialization: an untrained denoiser's ratio depends on the noise range far
  more than on the scale of its weights.
* **Held-out cells** (`data.test_dirs`, `metric_args.test_sigmas_255`). Every set is listed and decoded once before `fit`; a file
  that is also a train or validation file is refused before the run directory is claimed. After `fit` the best weights and then the
  final weights score every WHOLE image of every set at every sigma (reflect pad to the family's multiple, eager forward pass, crop
  back; the noise from a fixed seed that is not `seed`, so both models see the same noisy image, which the code checks every run).
  `held_out[set][sigma]` is `{input_psnr, best_psnr, final_psnr, n}`, with sigma keys `"15"`, `"25"`, `"50"`, and `held_out_info`
  holds the protocol (noise kind, clip, ratio, seed, size multiple, `skipped_images`); no key averages over sets or levels. An image
  past the memory rule (1.6 GB per padded megapixel against 8.0 GB, measured for a base U-Net without XLA; no image of the four
  gate sets is within a factor of five) is named and skipped, never tiled silently. Without `data.test_dirs`, `held_out` says
  `skipped` and why. A set is `<name>=<directory>` or a bare directory named by its last component (`CBSD68/original` would be
  "original"), and may not be called `status`, `reason` or `sigmas_255`.
* **The homogeneity report** (`homogeneity` in the summary; bias-free families only). Refused before the claim, with `out` absent:
  every `model_args` key that can put a constant into the model (per-family tables in `denoising_models.py`, held equal to the
  factories' signatures by a census test: a norm other than batchnorm, an activation outside the positively homogeneous ones, `use_bias`,
  a centered supervision norm, deep supervision), and any `loss_args.name` but `mse`. After the build, before `compile`: a static scan
  of the layers and weights, and a numeric probe on a CLONE of the model with every layer scale at 1 and random running variances
  (`f(a x)` against `a f(x)` at alphas 0.3, 1.3, 3.7 and 6.1, TF32 off, tolerance 1e-3 of the largest `a f(x)`; the clone restores every
  random state, so the probe does not move same-seed weights). A failure there exits 2 with the run directory claimed. At the end the
  probe reads the best and the final weights; a failed reading makes `success` false, names `homogeneity_best` or
  `homogeneity_final` in `success_blocked_by`, exits 1 and keeps the models. `homogeneity.status` is `passed`, `passed_static_only`,
  `failed` or, for `convunext_biased` and `scunet`, `not_applicable` (the check never runs there). The numeric readings are taken at
  `float32` only: the tolerance is a float32 number (a clean `bfcnn` under `mixed_float16` reads 1.3e-3 on CPU), so under any other
  precision the static scan runs, the readings say `skipped` with the reason and the status is `passed_static_only`.
* **`task.json` and the stamps.** The record is `schema_version`, `task`, `model`, `family`, `variant`, `channels`, `size_multiple`,
  `data_range` (`"[0,1]"`) and `output` (`images`), plus `variant_overrides` when the recipe changes a key of the variant's table; it
  has no input size (the model's input is `(None, None, channels)`) and no mean or std. A resume compares `channels` and `data_range`
  with the data it loads, and the held-out sets are not compared (the request check already refuses another `data.test_dirs`). The
  top level of `config.json` also carries the keys the pre-API readers look for: `data_range`, `patch_size`, `channels`,
  `val_image_dirs`, `noise_type`, `noise_sigma_min`, `sigma_max_end` and, for `bfconvunext` only, `convnext_version`. Without
  `data_range` the gate of `dl_techniques.utils.denoiser_provenance` refuses the checkpoint; without `val_image_dirs`
  `eval_per_pixel_uncertainty` falls back to its own default directories with no error. Each stamp is a copy of a config value, held
  equal by a test, and removing one breaks the path it serves.
* **Analysis and figures.** The analysis is data-free (weights and spectral only): the stock calibration, information-flow and
  training-dynamics analyses read class probabilities, which an image is not, so the summary has no `ece`. With `analysis_args.figures`
  true, `visualizations/` gets `epoch_NNN_triptych.png` (noisy, denoised, clean and the removed residual of a fixed batch),
  `psnr_vs_sigma.png` (one panel per held-out set), `residual_whiteness.png` and a `training_dashboard.png` with a PSNR panel. The two ConvUNext families (`bfconvunext`, `convunext_biased`) also get the library's bottleneck monitor: the deepest latent of the
  model on the noisy patches of the triptych, as `epoch_NNNN_bottleneck_first.png` and `epoch_NNNN_bottleneck_energy.png` (a grid of channels on a fixed colour
  scale) every `epochs // 20` epochs and once more at the end, and `bottleneck_health.png` (mean, standard deviation, norm, dead-channel share and sparsity per epoch).
* **Predict and tiling.** `load_model` returns a `DenoisingPredictor`; `predict(x)` takes a path, a PIL image or an array (or a list)
  and returns `{"denoised": [...]}`, ALWAYS a list, one raw `float32` array per input at that input's size, not clipped, not
  standardized. The image is reflect-padded to the family's multiple, the model runs eagerly with `training=False` (a compiled call
  builds one XLA program per new size, 3 to 44 seconds and up to 17 GB, measured in step 2), and the result is cropped back.
  `DenoisingPredictor.predict(x, tile=128, tile_overlap=32)` cuts the padded image into tiles of one size (both numbers multiples of
  the family's multiple) and blends them with fixed linear ramps over the overlap, so a homogeneous model stays homogeneous; a pass
  that runs out of memory raises a `ConfigError` that names `tile`. **The command line has no `tile` key**: `predict` has exactly
  `model`, `data` and `out`, so `python -m train predict model=<run> data=<image or directory> out=<new directory>` predicts whole
  images and writes one `<stem>.png` per input (the raw output clipped to `[0, 1]` and rounded to 8 bits: the one place the output is
  clipped) and, last, `index.json` (`images` with `path`, `image` and `size`, and a `png` sentence).
* **Export** (`python -m train export model=<run> out=<path> format=...`): the file takes float32 images in `[0, 1]` of a free
  height and width (no mean, no std, no sigma input) and returns the denoised image raw. Measured on untrained weights, 40 cells (five
  families, four formats, a free and a fixed size, CPU, relative to the Keras output): 36 export and match to 2.3e-6 at most; four
  are refused with a stated reason before anything is written. Each refusal has a test that builds the file it prevents and shows
  the reason still true, so a converter that is fixed turns the test red.

| Family | Format | Size | Refused because |
|---|---|---|---|
| `bfunet`, `bfconvunext`, `convunext_biased` | `tflite` | fixed | the interpreter resizes its input without an error and a U-Net then returns numbers that are 1.0, 0.98 and 0.65 (relative) off at another size |
| `scunet` | `onnx` | free | it runs only where both sides are multiples of 64 (a Tile node fails at 96x80, 100x100 and 65x65); a fixed-size onnx of `scunet` works, and so do its `saved_model` and `tflite` |

The command line exports a free size, so the SCUNet onnx is the one refused cell it can reach; a fixed size is the Python
function's. The onnx of a trained bias-free model needed a guard (D-034, found by the gate): `tf2onnx`'s grappler pass aborts the
whole process on a `BiasFreeBatchNorm` whose `gamma` is not 1, which an untrained model never shows, so `train.api.exporting` skips
that pass for a model that holds the layer. The gate re-ran the export of a trained `bfconvunext` and a trained `scunet` in every
format the table allows, and all matched Keras within 1e-3 (the largest relative error 1.97e-6).
* **The eval scripts stay scripts** (they read an API run through the stamps above): `python -m train.bfunet.eval_psnr_vs_noise`
  (the paired PSNR-over-sigma sweep of any number of models, `--model name=path` repeated, `--full-image`, `--no-clip`) and
  `python -m train.bfunet.eval_per_pixel_uncertainty --checkpoint <run>/best_model.keras` (conformal intervals and SURE maps). Both
  load all five families; `--init-from` has a legacy builder to load into for `bfcnn`, `bfunet` and `bfconvunext` only, and
  `DenoiserPrior` loads `bfconvunext` at `dynamic` (it reads the `convnext_version` stamp) and the other four at `fixed256`
  only. The legacy trainers and their README remain; `src/train/bfunet/README.md` has their flags.

**Measured: the denoising gate** (plan d483ffab step 14, RTX 4090, the worktree code). Five families of `tiny`, one recipe, with
`data.train_dirs` COCO train2017 plus DIV2K train at `data.max_train_files=1200`, `data.val_dirs` DIV2K validation at
`data.max_val_files=100`, `epochs=24` (curriculum 19, window 6), batch 16, 64 px crops, 4 per image, seed 42, additive unclipped
noise, float32, four held-out sets (`kodak24`, `cbsd68`, `mcmaster`, `urban100`) at `metric_args.test_sigmas_255` left at its three levels:

```bash
python -m train image_denoising out=results/p4c_s14_gate_bfcnn model=bfcnn/tiny epochs=24 batch_size=16 seed=42 \
    transform_args.patch_size=64 transform_args.patches_per_image=4 data.max_train_files=1200 data.max_val_files=100 \
    'data.train_dirs=["/media/arxwn/data0_4tb/datasets/coco_2017/train2017","/media/arxwn/data0_4tb/datasets/div2k/train"]' \
    'data.val_dirs=["/media/arxwn/data0_4tb/datasets/div2k/validation"]' \
    'data.test_dirs=["kodak24=/media/arxwn/data0_4tb/datasets/kodak24","cbsd68=/media/arxwn/data0_4tb/datasets/CBSD68/original","mcmaster=/media/arxwn/data0_4tb/datasets/mcmaster/color","urban100=/media/arxwn/data0_4tb/datasets/urban100/Urban100_HR"]'
```

`bfcnn`, `bfunet` and `convunext_biased` ran that command line; `bfconvunext` and `scunet` ran the same request through the command
line's trainer class (`ImageDenoisingTrainer`) in a process the kill stage could signal.

The bar was written before the first run (D-032): every one of the 5 families x 4 sets x 3 levels = 60 cells, for the best and for
the final model (120 comparisons), must beat its own noisy input strictly, with no averaging and no tolerance. **All 120 passed**
(`best_model.keras` is the final model in every run: `final_is_best` true), and so did the ten-run smoke of 5 epochs (the five
families, `bfconvunext` under multiplicative and composite noise, `bfunet` with `data.noise_clip=true`, `bfunet` and `bfcnn` under
`mixed_float16`). The families, the bar's worst cell and the cost (parameters by `count_params()`, FLOPs by the TensorFlow v1
profiler on a frozen graph, the method of `research/papers/bfunet/measure_efficiency.py`, the 256 px to 64 px ratio 16.00 in every
row):

| Family | Params | GFLOPs at 64 px | GFLOPs at 256 px | Validation gain over the noisy input (dB) | `kodak24` at `sigma_255` 25, input to final (dB) | Worst cell of the 12, gain (dB) |
|---|---|---|---|---|---|---|
| `bfcnn/tiny` | 39,616 | 0.324 | 5.180 | +8.19 | 20.17 to 29.86 | `urban100` 15, +4.70 |
| `bfunet/tiny` | 1,020,528 | 0.752 | 12.035 | +6.37 | 20.17 to 28.57 | `urban100` 15, +1.92 |
| `bfconvunext/tiny` | 1,930,176 | 1.229 | 19.666 | +10.09 | 20.17 to 29.33 | `urban100` 15, +3.73 |
| `convunext_biased/tiny` | 1,941,315 | 1.215 | 19.446 | +10.05 | 20.17 to 29.94 | `urban100` 15, +5.65 |
| `scunet/tiny` | 1,388,246 | 0.755 | 12.083 | +7.92 | 20.17 to 29.55 | `urban100` 15, +3.85 |

Read it as "every family learns to beat its input on every set and level of this recipe", not as a ranking: 7,200 steps is a
short recipe, the bar is low by construction (D-032 says so), the validation input is 21.47 dB, and nothing here was tuned. The
bias-free runs report `homogeneity.status` `passed`. The kill stage ran for `bfconvunext/tiny` and `scunet/tiny`: a SIGKILL inside the
selection window (epoch index 20, 150 of 300 batches), a resume of the same request, unique and contiguous CSV rows, sigma by
absolute epoch, and the restored `val_psnr` equal to the last finished epoch's row (difference 0 dB and 3.8e-6 dB). Predict at the
images' own sizes (24 Kodak and 68 CBSD68 images, all the sizes right), export and the provenance loads were run on both. The
smoke found that five epochs are not enough for `bfunet` to beat its input (-1.7 dB, in float32, float16 and with clipped noise), and
that a 5-epoch multiplicative run reads -1.0 dB against an input of 30.4 dB; neither is held to the bar.

**Parity with the legacy trainer: a MISS at 3 of 7 gated scalars** (plan d483ffab step 15, rule D-007, with the user's ruling D-036
that the gate runs as written). The two arms: the legacy `train.bfunet.train_convunext_denoiser` (`tiny`, v1, batchnorm; seeds 42,
43, 44 and 42 again) and `python -m train image_denoising model=bfconvunext/tiny` (seeds 42, 43, 44), the same network (1,930,176
parameters; the layers are equal one by one, and the API model adds one weight-free float32 cast layer at its output), 30 epochs of 100 steps from 400 files, 4 crops each, batch 16, 64 px, 50 validation files, on
GPU 0:

    python -m train.bfunet.train_convunext_denoiser --variant tiny --convnext-version v1 --block-normalization batchnorm \
        --patch-size 64 --epochs 30 --steps-per-epoch 100 --validation-steps 20 --max-train-files 400 --max-val-files 50 \
        --batch-size 16 --patches-per-image 4 --viz-freq 10 --seed 42 --experiment-name p4c_s15_legacy_s42 --output-dir results

```bash
python -m train image_denoising out=results/p4c_s15_api_s42 model=bfconvunext/tiny epochs=30 batch_size=16 seed=42 \
    transform_args.patch_size=64 transform_args.patches_per_image=4 data.max_train_files=400 data.max_val_files=50 \
    'data.train_dirs=["/media/arxwn/data0_4tb/datasets/coco_2017/train2017","/media/arxwn/data0_4tb/datasets/div2k/train"]' \
    'data.val_dirs=["/media/arxwn/data0_4tb/datasets/div2k/validation"]' \
    data.noise_clip=true data.curriculum_epochs=30 data.noise_sigma_min=0
```

The API arm sets three keys on purpose (`data.noise_clip=true`, `data.curriculum_epochs=30`, `data.noise_sigma_min=0`) so that it
trains the legacy recipe. The rule: `T = max(range of the three legacy seeds, |L42 - L42 repeat|)` per scalar, written before the
first API run; a scalar passes when `|mean(API) - mean(legacy)| <= T`. The gated scalars are the last `val_psnr` and the final
models' whole-image PSNR on `kodak24` and `cbsd68` at `sigma_255` 15, 25 and 50, all seven models scored by one paired invocation:

    python -m train.bfunet.eval_psnr_vs_noise --model legacy_s42=<run>/final_model.keras --model api_s42=<run>/final_model.keras \
        --dataset kodak24=/media/arxwn/data0_4tb/datasets/kodak24 --dataset cbsd68=/media/arxwn/data0_4tb/datasets/CBSD68/original \
        --sigmas-255 15 25 50 --num-samples 100 --seed 42 --full-image --output-dir results --experiment-name p4c_s15_eval_all

(one `--model` per final model, seven in all; the noisy input is clipped, no `--no-clip`, because both arms trained on clipped noise.)

| Scalar (dB) | Legacy mean | API mean | API minus legacy | T | Verdict |
|---|---|---|---|---|---|
| last `val_psnr` | 29.549 | 29.858 | +0.309 | 0.234 | MISS |
| `kodak24` at 15 | 27.466 | 28.822 | +1.356 | 1.162 | MISS |
| `kodak24` at 25 | 24.573 | 26.272 | +1.699 | 2.474 | PASS |
| `kodak24` at 50 | 17.028 | 19.152 | +2.124 | 4.315 | PASS |
| `cbsd68` at 15 | 27.398 | 28.396 | +0.998 | 0.907 | MISS |
| `cbsd68` at 25 | 24.940 | 26.161 | +1.221 | 1.653 | PASS |
| `cbsd68` at 50 | 18.229 | 20.010 | +1.781 | 3.621 | PASS |

**This is the plan's verdict: not a pass.** The API arm is above the legacy mean on all seven scalars, and three miss their T. Read
the four passes as weak: six of the seven T exceed 0.5 dB (0.9 to 4.3 dB), because the legacy models themselves differ by that much
on whole images between seeds (the final models of seeds 42, 43 and 44 score 19.0, 14.7 and 17.4 dB on `kodak24` at 50), so a port
difference below a few dB cannot be seen there; only the last `val_psnr` (T 0.234) discriminates at a useful level, and it is one of
the three misses. The runs were not repeated and no recipe was tuned (D-036). The verdict stays MISS, and the miss is classified as a
**pipeline effect** (the validation set, plus a small augmentation and stream effect) and not as a defect of the port (D-037). The arms
are not the same pipeline: (1) a stateful endless stream against a finite stateless epoch (which crops of which file are seen, and
when); (2) the legacy dihedral augmentation against the API's flip, which the arm did not override; (3) the validation file set, which
is the legacy's 50 files that depend on the seed (24 to 29 of them are shared with the API's fixed set) against the API's one fixed set, and 320
against 200 patches, so `val_psnr` levels differ between arms by something that is not the weights; (4) the initial weights.

**The matched-set rescore** (a CPU probe after the verdict, not a gated scalar): all seven final models (four legacy, three API) scored
on the API's fixed validation patches (50 DIV2K validation files, 4 crops, clip on, sigma U(0, 0.25)) for `val_seed` 0, 1 and 2. API
minus legacy is +0.135, +0.129 and +0.105 dB, all inside T 0.234 and inside the legacy seed range on that set (0.243); at `val_seed` 0
the legacy models read 29.875, 29.661 and 29.632 (mean 29.723) and the API models 29.930, 29.933 and 29.711 (mean 29.858). The legacy
seed-42 model scores 29.652 on its own seed-dependent set and 29.875 on the API's, so the legacy sets are about 0.2 dB harder. The probe
reproduces the API runs' logged last `val_psnr` (29.930, 29.933, 29.711 against the CSV's 29.928, 29.933, 29.714), so the metric is
computed as logged. Leakage was checked and excluded (train is COCO train2017 plus DIV2K train and validation is DIV2K validation; a
shared resolved path is refused; the validation seeds are disjoint from the training stream; the held-out cells score every model on
identical noisy images). What the rescore does not settle: the residual +0.10 to +0.14 dB agrees with the patch-mode cells below and
with the flip against dihedral difference (2), but an API arm with `transform_args.augment=dihedral` is the one remaining key-level
control, and it was not run.

Supplementary and NOT gated (they do not change the verdict): the same invocation in patch mode (`--patch-size 64`, 100 crops per
set, no `--full-image`) gives a T of at most 0.40 dB on all six cells and the API arm within it on all six (differences from -0.064
to +0.292 dB); and three legacy models score 29.97, 29.76 and 29.63 dB on 6 Kodak images at `sigma_255` 25 when applied to 64-px tiles, against
26.98, 27.80 and 25.35 dB on the same noisy images whole, so the 64-px-trained models are not consistent between tiles and whole
images: a hypothesis for the spread of the whole-image cells, not a finding.

**Limits of the task, as found.**
* The numeric homogeneity probe is skipped under half precision (the tolerance is a float32 number), so a trained offset in a
  `mixed_float16` bias-free run is caught by the static scan only, and `homogeneity.status` says `passed_static_only`.
* A `.keras` file copied away from its `config.json` is refused by the provenance gate and by the readers that use it (the gate
  reads the file beside the model). A `val_image_dirs` stamp written as a relative path stays relative, and the reader is run from
  its own working directory.
* `eval_per_pixel_uncertainty` clips its noise always, so on a run trained with `data.noise_clip=false` its numbers describe clipped
  noise, not the run's. The task's own held-out noise is not byte-equal to `eval_psnr_vs_noise`'s either: stateless per-image
  seeds against a sequential `RandomState` agree in distribution, not in value.
* The command line has no `tile` key (above); `tile` and `tile_overlap` are keyword arguments of `DenoisingPredictor.predict`.
* A fixed-shape `tflite` file of a U-Net family is wrong at another size, and the SCUNet onnx with a free size works only at
  multiples of 64: both are refused (the export table).
* `convunext_biased` and `scunet` have no legacy `--init-from` target, and `DenoiserPrior` `dynamic` is `bfconvunext` only. On an API
  model `fixed256` is a plain load, not locked to 256.
* Multiplicative and composite noise have a variance test and a smoke, and no parity evidence: `eval_psnr_vs_noise` is additive only.
* SCUNet's `tiny` and `small` variants and its recipe are this API's and untuned; the gate shows that `scunet/tiny` trains past its
  input, not how good it is. No denoising number here is a benchmark.
* Three help lines were written for the other tasks and say nothing about this one: `optim_args.warmup_epochs` does not say that auto
  follows the epochs here (above), `analysis_args.conformal_alpha` names only segmentation as refusing a level (denoising refuses
  it too), and `analysis_args.eval_batch_size` describes the splits of the other tasks (the validation split is batched at `batch_size`).
* **The gate bar is low.** "Every held-out cell above its noisy input" cannot tell a learned denoiser from a smoothing filter, and it did
  not discriminate a weak family: `bfunet/tiny` (about 1.0M parameters) sits below `bfcnn/tiny` (about 39k) on validation (+6.37
  against +8.19 dB over the input) and on every held-out cell, and still passes. Only `bfconvunext/tiny` has a reference comparison
  (the parity run above); `bfcnn`, `bfunet`, `convunext_biased` and `scunet` have none, so a defect of a few dB in one of them would pass.
* **Best against final was never exercised on a real run.** In all 8 real runs (the 5 gate runs and the 3 API parity runs) the best
  epoch is the last one (`final_is_best` true; the parity runs have a one-epoch window). The selection window, the early stop and the
  resume of a best epoch before the kill are proven on planted curves and on killed runs of a fixture, not on a real run where they differ.
* **Half precision and the other noise kinds have little evidence.** A `mixed_float16` bias-free run gets the static scan only
  (`passed_static_only`) and was run only for `bfunet` and `bfcnn`, in the 5-epoch smoke. Multiplicative and composite noise ran only in
  that smoke (the multiplicative run ended 1.0 dB below its input); clipped noise ran there and in the additive parity arm, not in the
  24-epoch gate.

**`pretrain`** (plan 46e5318f; the record, `predict`, `export` and `init` are plan 5c6cc105): masked-image pretraining on CIFAR-10 or Imagenette; the labels are not used. The family chooses the
method (there is no `method` key): `et_mim` completes the pixels of masked patches (ET masked completion) and `beit_mim`
predicts the code ids that a frozen stage-0 tokenizer gives the masked patches (BEiT masked image modelling). `out`, `model` and
`data.dataset` are required, and a `beit_mim` run also needs `model_args.tokenizer_checkpoint`. A seeded slice of the train rows selects
the best epoch, as in the other tasks, and the test split is scored once after `fit`.

```bash
python -m train list_models task=pretrain
python -m train pretrain                     # every key of the task, its type and default
python -m train pretrain out=auto model=et_mim/et_tiny data.dataset=cifar10 epochs=12
# the tokenizer is a beit_tokenizer run: "The tokenizer" below trains one, and its best_model.keras is the file this key takes
python -m train pretrain out=auto model=beit_mim/beit_tiny data.dataset=cifar10 epochs=12 \
    model_args.tokenizer_checkpoint=results/beit_tok_c10/best_model.keras
```

```python
from train.api import train_pretrain
result = train_pretrain(out="auto", model="et_mim/et_tiny", data={"dataset": "cifar10"}, epochs=12)
```

* **Families** (`train/api/pretrain_models.py`; the variants are the keys of each model module's `MODEL_VARIANTS`, and
  `python -m train list_models task=pretrain` prints them). Each family trains this task only: a `vit/vit_pico` model given to `pretrain`
  exits 2 naming the families of this task, and the other ten tasks refuse these two the same way. The names before plan 5c6cc105,
  `energy_transformer` and `beit`, are the classifiers of `image_classification` now, with no alias (Limits).

| Family | Method | Variants | Recipe (the legacy trainer's) |
|---|---|---|---|
| `et_mim` | `et_masked` | `et_tiny` `et_small` `et_base` | AdamW, lr 5e-4, 2 warmup epochs, global clip 1.0, `model_args.num_steps` 12 |
| `beit_mim` | `beit_mim` | `beit_tiny` `beit_small` `beit_base` `beit_large` | AdamW, lr 1.5e-3, 10 warmup epochs, global clip 3.0, `model_args.drop_path_rate` 0.1 |

Both recipes also hold 100 epochs, batch 32, weight decay 0.05, cosine decay over the whole run to 0.01 of the peak, and a patience of 15
(`ET_RECIPE` and `BEIT_RECIPE` in `pretrain_models.py`; a test reads the legacy `TrainingConfig` of each trainer and holds them equal).
The geometry follows the dataset: `cifar10` is 32 px at patch 4 (an 8 x 8 grid, N = 64 patches), `imagenette` 224 px at patch 16
(14 x 14, N = 196). The ET masks are `data.mask_ratio` 0.5 of the patches in the loss and `data.mask_token_frac` 0.9 of those hidden in
the input, which is 32 and 29 of 64 patches on CIFAR-10 and 98 and 88 of 196 on Imagenette (counted from
`dl_techniques.datasets.vision.masked_patches`). The BEiT mask is in blocks, 24 patches in blocks of at least 5 on the 8 x 8 grid and
75 in blocks of at least 16 on the 14 x 14 one (the auto rule below).
* **Keys of the task** (`python -m train pretrain` lists all, with their help; the groups `optim_args`, `checkpoint_args`,
  `logger_args`, `analysis_args` and `debug_args`, and `epochs`, `batch_size`, `seed`, `devices`, `precision`, `resume_interrupted`
  and `init`, are the shared ones and mean what they mean for the other tasks, except where this section says otherwise; `init`
  takes an earlier run of the same family only, see "Starting from an earlier run").
  Required: `out`, `model`, `data.dataset` (`cifar10` or `imagenette`) and, for `beit_mim`, `model_args.tokenizer_checkpoint`.

| Key | Default | Read at |
|---|---|---|
| `data.format` | `"builtin"` | `check_builtin_sources` (through `pretrain_facts` of `api/pretrain_args.py`); `PretrainTrainer.build_data` refuses another value |
| `data.validation_split` | `null` | `PretrainTrainer.build_data`, then `image_streams.load_image_streams`; null is the loader's 0.1 |
| `data.max_samples` | `null` | `PretrainTrainer.build_data`, then `image_streams.load_image_streams` (the test split is never capped); `debug_args.smoke` sets 512 when null |
| `data.patch_size` | `"auto"` | `PretrainData.resolve_auto` (it must divide `transform_args.image_size`), `PretrainTrainer.build_model` (the model's patch), `pretrain_data.load_pretrain_batches` (the masks); auto is 4 for cifar10 and 16 for imagenette |
| `data.mask_ratio` | `"auto"` | `PretrainData.resolve_auto`, `pretrain_data.load_pretrain_batches`, then `make_stateless_masked_patch_map_fn`; et_mim only, auto is 0.5 |
| `data.mask_token_frac` | `"auto"` | the same path as `data.mask_ratio`; et_mim only, auto is 0.9 |
| `data.num_mask_patches` | `"auto"` | `resolve_mask_counts` of `api/pretrain_args.py` (through `PretrainData.resolve_auto`), then `make_stateless_beit_mim_map_fn`; beit_mim only, an explicit value above N is refused by name |
| `data.min_mask_patches_per_block` | `"auto"` | the same path as `data.num_mask_patches`; beit_mim only, at most `data.num_mask_patches` |
| `transform_args.image_size` | `"auto"` | `PretrainTransformArgs.resolve_auto`, `PretrainTrainer.describe_data`, `PretrainTrainer.build_data`; auto is 32 for cifar10 and 224 for imagenette |
| `metric_args.watch_metric` | `"auto"` | `PretrainMetricArgs.resolve_auto`, `fit_callbacks.build_callbacks`, `PretrainTrainer.evaluate_and_report`; auto is `val_loss`, the only value accepted (the success bar is a statement about the minimum `val_loss`, so the saved checkpoint must be that epoch; `loss`, the train loss, and any other metric are refused by key before the run directory is claimed) |
| `metric_args.watch_mode` | `"auto"` | `PretrainMetricArgs.resolve_auto` (read from the metric's name); auto is `min`, the only value accepted (`val_loss` is a loss, and the bar is its minimum; `max` is refused by key) |

`transform_args.augment` is true for this task (flip and pad-crop of the TRAIN stream only, read by `PretrainTrainer.build_data`
and passed to `load_image_streams`; the classification task's group of that name holds auto, and the knob-docs test reads the first group it finds, so the row
is not in the table above).
`analysis_args.conformal_alpha` is refused (`PretrainConfig.problems`: a conformal set is a set of classes). There is no `loss_args`
group: the loss follows the method (ET: the mean squared error of the patch pixels; BEiT: the sparse categorical cross-entropy of the
code ids on logits). `optim_args.optimizer=sgd` with a positive `optim_args.weight_decay` is refused, because the adapters build no L2
penalty and the decay would be dropped (`pretrain_models.resolve_pretrain_args`; the denoising and segmentation resolvers do the same). A key of the
other family (`data.num_mask_patches` on `et_mim`, `model_args.num_steps` on `beit_mim`) is refused by name before the run
directory is claimed, and so is a `model_args` key the model takes from the task (`patch_size`, `input_shape`, `vocab_size`).
`debug_args.smoke` runs one epoch on at most 512 train samples and applies no bar (`success` and `success_threshold` are null).
* **Defaults that differ from the legacy trainers** (`train.energy_transformer.train_masked_completion` and `train.beit.train_mim`, both deleted by plan 0cf2bb0d),
  each on purpose. (1) The selection and test masks are FIXED (the next bullet): the legacy trainers draw them from a shared stateful
  generator (`tf.random.Generator` for ET, the global `random` module for BEiT), so the same weights score a different `val_loss` on
  every pass (0.37 percent spread over four passes of one set of ET weights, measured on CPU before the port). (2) The global
  gradient clip stays on: both recipes carry it as `optim_args.global_clipnorm` (1.0 and 3.0, the legacy numbers; never a per-variable
  `optim_args.clipnorm`, which leaves the global norm unbounded), and an `et_mim` run with `optim_args.global_clipnorm=null`
  is refused by name (`recipes.require_global_clip`, which the `energy_transformer` classifier calls too), because the energy descent is unrolled (`model_args.num_steps` of it, 12 in the recipe) and the paper reports
  that the model fails to train at a learning rate above 1e-4 without the clip. (3) The BEiT loss is the reference's: each example's
  masked tokens weigh `N / n_masked`, so `val_loss` is the mean over examples of the per-example masked-token cross-entropy. The
  legacy weight is the bare mask, which makes `val_loss` that mean times the mask fraction (0.375, that is 24 of 64, in a probe), so a
  legacy BEiT `val_loss` and this one differ by a factor of the mask fraction. The ET loss is the patch MSE weighted `N / n_loss`
  on the loss patches, the legacy scale. (4) The BEiT mask counts follow the grid: the legacy 75 patches cannot be drawn on 64, so the
  legacy default fails at config time on CIFAR-10. The auto rule keeps the recipe's fractions, `num_mask_patches` is
  `max(1, round(75 / 196 * N))` (24 at N = 64) and `min_mask_patches_per_block` is `max(1, round(16 / 196 * N))` (5), the minimum
  clamped to the budget. Block masking can under-fill: 4.50 percent of 2,000 draws at (24, 5) on the 8 x 8 grid (mean shortfall 1.03
  patches, no empty mask), 31.45 percent at (75, 16) on 14 x 14. The weight makes an under-filled mask score on the same scale, and an
  empty mask weighs 0. LIMIT: an empty mask still counts as an example of loss 0 in the batch mean, so it dilutes `val_loss` (a probe
  with empty masks: Keras reported 4.4455 where the mean over the examples that masked something was 6.6683). At the default auto mask
  counts the measured share of empty masks is 0 on the 8 x 8 and 14 x 14 grids, so this bites only on tiny grids; the task does
  not refuse one. (5) An epoch is `n_train // batch_size` steps of an endless stream, the legacy arithmetic (1,406 steps on
  CIFAR-10 and 266 on Imagenette at batch 32); `fit` is given `steps_per_epoch` and `validation_steps` by the task (the seam below), and
  Keras keeps ONE iterator across the epochs of a `fit`, so the counter the train masks are keyed on keeps climbing. (6) The legacy
  trainers have no resume, no run-directory guard and no verdict; this task has all three.
* **The masks are fixed, and keyed.** A mask is a pure function of a key, with no generator state. The selection and test masks are
  keyed on `(seed, split, row position of the finite pass)` and never on the stream seed; the train mask is keyed on
  `(stream seed, "train", counter)`; the three splits use three salts, so one seed gives three different mask sequences. ET draws
  `tf.random.stateless_uniform` on a hash of `(seed, salt)` with the index folded in. BEiT draws a block mask from
  `random.Random(f"{seed}:{salt}:{index}")` inside `tf.numpy_function` (`random` hashes a string seed with sha512, so it does not
  depend on `PYTHONHASHSEED`), through the `rng=` argument that `BeitMaskingGenerator.__call__` takes, so concurrent calls share no
  state. The consequence is that `val_loss` is a function of the weights alone: the epoch-zero pass, every epoch's validation pass,
  the best-checkpoint reload check (the gap in the summary is exactly 0.0, not a tolerance) and a resume all score the same weights
  the same. The regime measured: CPU, `tf.data` with `AUTOTUNE`, two `evaluate` passes equal with `==`; a digest of 500 BEiT masks
  equal in three interpreter processes with other `PYTHONHASHSEED` values; the weights a resume restores scoring exactly the
  `val_loss` the killed run logged for them. Equality on a GPU is not claimed here (the gate below is the first GPU measurement).
  Without the per-call `rng=`, a shared generator whose state is swapped per call corrupted 291 to 363 of 2,000 masks per pass at
  `sys.setswitchinterval(1e-6)` and none at the interpreter's default interval, so the concurrency test sets that interval.
* **The tokenizer** (BEiT only). `model_args.tokenizer_checkpoint` is the `.keras` file of a stage-0 `VQVAERotationTrick`: the `best_model.keras` of a `beit_tokenizer` run
  (the task below says why that file); the run reads its code ids as targets and takes `vocab_size` from its codebook. The key is required, and a request without it, or with a
  path that does not exist or does not end in `.keras`, exits 2 before the run directory is claimed with a sentence that names `python -m train beit_tokenizer` (no model file is
  read at that point). When the file sits beside the `task.json` of a `beit_tokenizer` run, that record is read too (JSON only, before the claim) and held to this run: another
  `data.patch_size`, `transform_args.image_size`, `mean` or `std` than the tokenizer was trained at is refused naming both values and the tokenizer run, and so is a record that
  fails its own check. The record is looked for beside the file's RESOLVED path, so a symlink to a run's `best_model.keras` is checked like the file; a file with no sibling record (a tokenizer of
  the legacy `train.beit.train_tokenizer` (deleted, plan 0cf2bb0d), or a copy of `best_model.keras` made without its `task.json`) gets NO check of its statistics before the claim and only the checks after it (the grid proof and the usage floor): keep `task.json` beside the file. The grid is proved at build
  time, after the claim, by a real forward pass at the run's `transform_args.image_size`: the expected grid is the patches', never the tokenizer's own `downsample_factor`, so a
  tokenizer built at another size or another down-sample is refused naming the file and the size, and a `.keras` file that is not a `VQVAERotationTrick` is refused by name. The
  grid must be the patches': `cifar10` is 32 px at patch 4 and `imagenette` 224 px at patch 16, which is what `beit_tokenizer` trains by default.

```bash
python -m train beit_tokenizer out=results/beit_tok_c10 model=vq_vae_rotation/small data.dataset=cifar10 epochs=5
```

  **The usage floor.** Over the masked positions of the selection split (one pass of the tokenizer) the run counts the distinct codes
  and takes the perplexity, `exp` of the entropy of the code histogram (the number of equally used codes it is worth), and the top-1
  share; they go to the summary's `tokenizer` block with the `floor`. A perplexity below 64 effective codes
  (`pretrain_run.MIN_TOKENIZER_PERPLEXITY`, entropy below ln 64 = 4.159 nats by more than `pretrain_run.ENTROPY_ROUNDING_TOLERANCE`, 1e-9 nats; 64 equally used codes pass) is REFUSED after the claim, with the measured numbers in
  the message, because the bar of a near-constant target is vacuous and the legacy tokenizer trainer logs no usage that would show a
  collapse. Where 64 comes from (plan 46e5318f, D-007 and D-019): two stage-0 tokenizers made by the legacy trainer on CIFAR-10 at 32
  px, down-sample 4, 512 codes, measured on the 5,000-image selection split. Over all 320,000 positions the 5-epoch one has 508
  distinct codes, a top-1 share of 3.37 percent, entropy 5.8628 nats and perplexity 351.7, and over the masked positions of the auto
  rule (the ones the floor reads) 507 distinct codes and perplexity 354.8. The 1-epoch one, whose learning rate never left its 2-epoch
  warmup, has 350 distinct codes, a top-1 share of 16.23 percent, entropy 3.1495 nats and perplexity 23.3 over all positions, and 285
  distinct codes and perplexity 24.7 over the masked ones. 64 sits 2.6 times above the weak one and 5.5 times below the strong one at
  the masked positions. It is absolute and not a share of the codebook, because what keeps the bar meaningful is how many distinct targets the
  stream has (10 percent of an 8,192-code book would refuse fine tokenizers). It rests on those two tokenizers only, and it refuses
  the 1-epoch one, which is not collapsed (its unigram bar is 3.2051 nats against ln 512 = 6.2383): a floor of 4 effective codes would
  have admitted it. A one-code tokenizer is refused either way.
  The estimate depends on how many positions are counted, that is on the size of the selection split: a perplexity cannot exceed the
  number of positions, and a small sample reads low for a healthy tokenizer. The 5-epoch tokenizer reads 59.0 over 96 positions
  (`data.max_samples=40`, 4 selection images, 68 distinct codes: REFUSED), 116.1 over 240, 195.6 over 480, 259.5 over 1,223 and 354.5 over
  11,977 (`data.max_samples=5000`). The refusal therefore names the positions and the distinct codes it counted and says the estimate is
  limited by the split size, so a small `data.max_samples` is not blamed on the tokenizer alone. The `beit_tokenizer` task counts the same perplexity over ALL positions of its own
  selection split (320,000 on CIFAR-10 at the defaults) where `beit_mim` counts the masked ones of its own, and the two counts differ: on the two tokenizers above the masked one
  is 0.9 and 6.0 percent above the all-positions one (354.8 against 351.7, 24.7 against 23.3), so a tokenizer near 64 can clear the floor in one count and miss it in the other.
* **The bar and its baseline** (D-009). `success_metric` is `val_loss`. `success_value` is the lowest `val_loss` of the selection
  window (the whole run, as `selection_start_epoch` is 0), `success_threshold` is `min(baseline, epoch-zero val_loss)` and the bar is
  STRICTLY below, compared in float32 (the base class's `>=` reads a loss backwards, and a model that equals the constant predictor must
  not meet the bar). Met is exit 0, missed is exit 1 with both numbers in `results_summary.json`. The baseline is the `val_loss` of a
  CONSTANT Keras model compiled with the run's own loss and evaluated on the same fixed selection stream, measured in `build_data`
  (a resume measures it again and gets the same number): for ET the zero-patch predictor (`baseline.kind` `zero_patches`; the images are
  standardized, so zero is the dataset mean; 0.9995 on a 512-image CIFAR-10 slice), for BEiT constant logits equal to the log of the
  in-sample frequency of each code over the masked selection positions (`unigram_codes`, the best constant predictor on that stream; its
  `val_loss` is the entropy of the masked codes up to the per-example weighting, 5.8716 nats for the 5-epoch tokenizer against ln 512 = 6.2383). Comparing through the same loss and the
  same batch aggregation means the bar and `val_loss` cannot differ by a reduction. The epoch-zero term is the `val_loss` of the untrained
  model, read from `checkpoints/fit_state.json` (`initial.metrics.loss`) by `evaluate_and_report` and never from memory, because a resume
  never evaluates the untrained model; `epoch_zero.binds` in the summary says whether it was the smaller term. It did not bind in the
  measured runs: a random-init ET scored 2.28 to 3.01 over five initialization seeds against 0.9995, and a random-init `beit_tiny`
  6.26 to 6.28 over three against 5.8716, so there the threshold is the baseline and the term is a guard. Because a random initialization sits above the constant predictor,
  `initial_loss_ratio` was above 1 in those runs, and no verdict is given on the initialization (`init_scale_warning` is null with a note). The
  summary also carries `method`, `mask` (patch size, grid and the four mask keys), `stream`, `selection`
  and `tokenizer` (null for ET). The run directory is the shared contract: `task.json` (the record, below), `config.json`, `config_requested.json`,
  `run.log`, `training_log.csv`, `training_history.json`, `best_model.keras`, `final_model.keras`, `results_summary.json`,
  `visualizations/` (`training_dashboard.png`, and for ET `energy_trace.csv`, the energy descent of one fixed selection batch per
  epoch with one header across a resume; both only while `analysis_args.figures` is true), `model_analysis/` (while `analysis_args.model_analysis` is true; data-free: weights and
  spectral analyses only, since the stock ones read class probabilities), `checkpoints/` and `run.lock`.
* **The stream seed on a resume, and what it costs.** The train stream is endless and a resumed `fit` starts a fresh iterator, which
  would replay epoch 0 (the order, the masks and the augmentation), as the loaders of the three image tasks do. This task rebuilds the stream:
  after the backup pair is settled, the shared sequence calls the task's `resume_stream` with `completed_steps = start *
  steps_per_epoch + (batch + 1 if batch else 0)` (the formula the resume already checks against the backup's optimizer steps), and the
  task rebuilds the same request on a stream seed of `int.from_bytes(sha256(f"{seed}:{completed_steps}")[:4], "big")`. A fresh run's
  stream seed is `seed` itself (`stream.stream_seed` in the summary). Only the stream seed moves: the split keeps `seed`, so no
  selection row ever reaches the train stream, and the selection and test masks stay fixed. A run killed twice reads a third distinct
  stream. The cost: a resumed run is NOT the unkilled run's continuation, its data order is a function of the completed-step count and
  not of the stream the killed run would have read, so the replay of the unkilled stream is not reproduced; the resumed process loads the
  data twice (`build_data` builds it and measures the baseline again, then `resume_stream` rebuilds the full request on the new stream
  seed, `PretrainBatches.with_stream`), so a kill plus its resume reads the data three times in total; and a killed epoch is still lost and trained again from its first batch unless
  `checkpoint_args.backup_every_steps` bounds the loss (then only the batches the last copy had not taken run). **Augmentation and
  reproducibility.** With `transform_args.augment` true (the default) the augmented train PIXELS are not reproduced by one seed. On
  CIFAR-10 the cause is the stateful ops: its augmentation is the plain hook `flip_pad_crop(seed=stream)`
  (`train/common/image_streams.py`), which calls `tf.image.random_flip_left_right(seed=)` and `tf.image.random_crop(seed=)`
  (`dl_techniques/datasets/vision/crops.py`) inside a map with `num_parallel_calls=AUTOTUNE` (`augment_hook.with_hook`), so the scheduling
  order of the parallel calls decides which op draws which number: a same-seed rerun of an augmented CIFAR-10 run in a fresh process is
  NOT bit-reproducible (the review measured one hook and one seed in three fresh processes: three different digests at AUTOTUNE, three
  equal ones at `num_parallel_calls=1`). On Imagenette the augmentation is the seeded hook, whose per-element seeds come from
  `tf.data.Dataset.random` with `rerandomize_each_iteration` (`dl_techniques/datasets/vision/augment_hook.py`), so two iterators of one stream seed differ in their
  pixels there, by design. What stays deterministic on both: the masks, the shuffle and the stream-seed derivation, and the resume tests
  and the exactness claims here run unaugmented. The help of
  `resume_interrupted` says it in one clause: "the training masks and the shuffle continue on a fresh stream derived from the seed and
  the steps completed, never epoch 0's order and never a selection row, and the selection and test masks stay fixed" (the other tasks
  say "the data order replays epoch 0's"), and the summary's resume note carries the same clause (`TaskTrainer.resume_order`).
* **The record, `predict` and `export`** (plan 5c6cc105, D-003, D-009, D-023). A pretrain run writes `task.json` (schema version 2,
  the sixth record kind) with `schema_version`, `task`, `model`, `family`, `variant`, `input_size` (`[height, width]`), `channels`
  (3), `normalize` (`standardize`), `mean` and `std` (what the streams standardize with: CIFAR-10's own statistics, ImageNet's for
  Imagenette), `patch_size`, `tokenizer` (the sha256 of the tokenizer file for `beit_mim`, null for `et_mim`) and `output`
  (`patch_embeddings`); a resume compares the seven from `input_size` to `tokenizer`. `load_model` refuses a record that names
  another family or variant than the file's backbone (the classifier rows' observers, D-042), for example `Invalid task.json
  <run>/task.json: it names the variant 'et_small' of 'et_mim' but <run>/best_model.keras is not that variant (scale is "tiny"
  in the model, "small" in 'et_small'); the file and the model are not from one run`. `predict model=<run dir or .keras>
  data=<image or directory> out=<new directory>` answers the BACKBONE's patch-token embeddings, not what the run optimized (no
  reconstructed pixels for ET, no code logits for BEiT): per image `<stem>.npy`, float32 `(N, D)`, one row per patch in row-major
  order, BEiT's class-token row dropped (N = 64 at 32 px and patch 4, 196 at 224 px and patch 16; D = 192 for `et_tiny` and
  `beit_tiny`), and LAST `index.json` (`{"output", "note", "embeddings": [{"path", "file", "shape"}]}`); two images with one stem
  are refused before the model is loaded. A path is decoded by TensorFlow (3 channels, no EXIF orientation), divided by 255,
  resized bilinearly to `input_size` and standardized with the record's `mean` and `std` (`image_streams.evaluation_transform`,
  the evaluation stream's own). `export` writes the same function, standardized pixels `(batch, height, width, 3)` in and
  `(batch, N, D)` out, at the trained size only (another `input_shape` is refused: `... is not the trained size (32, 32, 3) (height,
  width, channels) of this pretrain model; its backbone takes only the size it was built at, so it is exported at that size and a
  file of another size would be a new model`). Measured on the CPU on a 1-epoch run of each family at 32 px and patch 4 (Step 4 of
  the plan): every file written is within 4.0e-7 of the predictor over the scale (`beit_mim` tflite 1.8e-7). One cell of the 8 is
  refused before anything is written: `Invalid value for 'format': 'tflite' of a model of the 'et_mim' family is refused: the TFLite
  converter of TensorFlow 2.18 mistranslates the Hopfield update of every energy-descent step (einsum, relu, einsum), so the file is
  about 0.07 of the scale off after one step and 0.56 after 12, with built-in and with select operators alike, and the numeric check
  would refuse it; choose keras, saved_model or onnx` (the check measured 0.935 against an allowed 0.000167, D-024). The
  `energy_transformer` classifier's tflite is refused for the same cause, because its built-in file is written with no check (D-030):
  `Invalid value for 'format': 'tflite' of a model of the 'energy_transformer' family is refused: the TFLite converter of TensorFlow
  2.18 mistranslates the Hopfield update of every energy-descent step (einsum, relu, einsum), so the file is about 0.07 of the scale
  off after one step and 0.56 after 12, with built-in and with select operators alike, and a classifier's built-in file is written
  with no numeric check, so it would be wrong without a word (0.53 of the scale on et_tiny); choose keras, saved_model or onnx`.
* **Limits of the task.**
  * No DINO here: it has no `validation_data` (its centering is state that an evaluate pass mutates), a k-NN probe as its validation and EMA
    callbacks, so it is a task of its own, `dino` (Phase 4k, its section below). Imagenette and CIFAR-10 only (`data.format` has the one value `builtin`).
  * The rename has no alias (plan 5c6cc105, D-002), and the runs made before it pay for it. `python -m train pretrain
    model=energy_transformer/et_tiny` exits 2 before the claim with `Invalid value for 'model': the family 'energy_transformer'
    trains image_classification, not 'pretrain'; the families of 'pretrain' are beit_mim, et_mim` (`beit/beit_tiny` the same with
    `'beit'`). A pretrain run made before the rename wrote no `task.json`, so it is no `init` source (`Invalid value for 'init':
    <run>/task.json does not exist; a source is a python -m train run, which writes it before its first epoch (legacy trainer runs
    and runs made before their task wrote one have none)`) and cannot be predicted from or exported, and a resume under the new
    name is refused by name (`Cannot resume <run>: it is a pretrain run recorded before its family was renamed ...`, D-052; the
    old name is refused as a classifier's before that). Its `best_model.keras` still loads in Keras.
  * The floor rests on two tokenizers, and both are gone from `results/` (the `beit_tokenizer` gate is the third measurement it asked for).
  * The recipe's learning rate and batch are doubted, not measured, and `run.log` says so (a recipe notice): ET lr 5e-4 is the paper's
    Table 4 value at a batch of 768, 24 times the batch here, and BEiT lr 1.5e-3 is the recipe's at a global batch of 2,048 (128 on 16
    GPUs), neither scaled to batch 32. The legacy trainers are not a parity arbiter (no ET or BEiT run existed to compare with), and
    no parity is claimed.
  * The BEiT stream is input-bound on the CPU: the tokenizer runs inside `tf.data` at batch 1, 1,894 images per second with
    augmentation, so one CIFAR-10 epoch of 1,406 steps of 32 images takes 23.8 seconds of input (1,406 x 32 / 1,894), plus the 3.2 seconds of the
    5,000-image selection pass, at least 27 seconds before any model compute (12 epochs: 5.4 minutes; the GPU gate's G3 epochs after
    the first took 89.8 seconds on average in the final gate, model compute included, with the host's CPU loaded by other processes; 53.5 seconds in the earlier one);
    ET's stream costs 2.5 seconds per epoch. Measured on the CPU with the GPU hidden.
  * The exact-equality claims above were measured on the CPU only.
* **Gate numbers** (plan 46e5318f, Step 17.11: the GPU measurement on the code that ships, commit 87083cf81 of the branch; the runs and the rows below name
  the families as they were named then, `energy_transformer` for today's `et_mim` and `beit` for `beit_mim`). Five runs on GPU 0, an RTX 4090, one job at a time (the two G4 rows are each a killed run and its resume), each
  `python -m train pretrain` with `out`, `model`, `data.dataset` and `epochs` as the table gives them, `CUDA_VISIBLE_DEVICES=0` and no `--gpu`; the log of
  every run names the device and the worktree `src` as the origin of `dl_techniques` and `train`. The bar (D-017) was written before the first run: it is the
  bar of the section above (the best `val_loss` strictly below `min(baseline, epoch-zero)`), judged from each run's own fixed selection stream, and for the
  5-epoch Imagenette run it gates on "learns something" only (every `val_loss` finite, the best below the epoch-zero value, one energy-trace header,
  `optim_args.global_clipnorm` still 1.0) and reports the zero-predictor bar. Every number is read from the run's `results_summary.json` and
  `training_log.csv` by script. A step time is the median of Keras's progress-bar ms per step, then the mean seconds of the epochs after the first
  (the first holds the XLA compile and the first pass: 41.4 s, 48.2 s and 190.9 s on G1, G2 and G3; the two kill-and-resume rows give the ms only, their epochs are cut by the kill); memory is the
  peak of the run's own process in `nvidia-smi`, sampled every second. An earlier gate on commit ba4e32e49 (21 files of `src` older than the code these numbers come from) read the same bar and also met it in all five runs; parameters, baselines and thresholds are the same floats in both, the best `val_loss` differed (the cause was not isolated: GPU nondeterminism or the code changes) (G1 0.1743, G2 1.0225, G3 3.7712, G4 ET 0.2728, G4 BEiT 4.3424; here G1 0.1742, G2 1.0096, G3 3.7632, G4 ET 0.2793, G4 BEiT 4.3458, G1 -0.1 percent, G2 -1.3 percent, G3 -0.2 percent, G4 ET +2.4 percent, G4 BEiT +0.1 percent), the untrained `val_loss` of G2 and of the ET kill run moved in the sixth or seventh digit (G2 2.0297486782073975 before, 2.029759407043457 now), and the epochs of G3 and of the BEiT kill-and-resume run took 89.8 s and 86.8 s here against 53.5 s and 53.8 s there, with processes of other projects loading the host's CPU during these runs (load average 23 to 31), so the step and epoch times of the BEiT rows are not a clean measurement of the model.

| Arm | Task | Epochs | Params | Step, epoch | Baseline | Epoch zero | Threshold | Best `val_loss` | Verdict | Final is best | Peak GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | `energy_transformer/et_tiny`, cifar10 | 12 | 252,913 | 13 ms, 18.0 s | 1.0041 (zero_patches) | 2.3379 | 1.0041 | 0.1742 | exit 0, success true | true | 2.4 GiB |
| G2 | `energy_transformer/et_tiny`, imagenette (224 px, patch 16) | 5 | 555,457 | 24 ms, 7.3 s | 1.6403 (zero_patches) | 2.0298 | 1.6403 | 1.0096 | exit 0, success true | true | 1.9 GiB |
| G3 | `beit/beit_tiny`, cifar10, the 5-epoch tokenizer | 12 | 5,457,872 | 63 ms, 89.8 s | 5.8716 (unigram_codes) | 6.2661 | 5.8716 | 3.7632 | exit 0, success true | true | 2.7 GiB |
| G4 ET | `energy_transformer/et_tiny`, cifar10, killed in epoch 2, resumed | 4 | 252,913 | 11 ms | 1.0041 (zero_patches) | 2.3379 | 1.0041 | 0.2793 | exit 0, success true | true | 2.4 GiB |
| G4 BEiT | `beit/beit_tiny`, cifar10, killed in epoch 2, resumed | 4 | 5,457,872 | 53 ms | 5.8716 (unigram_codes) | 6.2661 | 5.8716 | 4.3458 | exit 0, success true | true | 2.7 GiB |

  No arm missed its bar. G1: 0.1742 against a zero predictor of 1.0041 (the untrained model scores 2.3379); its test loss on the reloaded best checkpoint is 0.1743. G2: 1.0096 against 1.6403 and an epoch-zero 2.0298 (the zero-predictor bar is met at 5 epochs, reported only), the energy trace has 1 header and 5 rows, the recorded global clip is 1.0. G3: 3.7632 against a unigram bar of 5.8716 (ln 512 = 6.2383), usage floor passed with 507 distinct codes, perplexity 354.8. In every run the epoch-zero term did not bind (the threshold is the baseline). The best epoch is the last one in all five runs, so none of them had stopped improving when its budget ended; `val_loss` rose between consecutive epochs 0 times in G1, 0 in G2 and 0 in G3.
  The exactness claims above, now on the GPU: the best checkpoint's reload gap is exactly 0.0 in all five runs; the zero-predictor baseline is the same float in G1 and in the ET kill run (1.0040831565856934 and 1.0040831565856934); the untrained `val_loss` is not the same float across two processes with one seed in either family: ET 2.3379111289978027 in G1 and 2.3379108905792236 in the ET kill run (relative difference 1.0e-07), BEiT 6.2661356925964355 in G3 and 6.266140460968018 in the BEiT kill run (7.6e-07), so equality across processes on the GPU is measured for the baseline and not for the untrained model's `val_loss` (the earlier gate's ET pair was equal, its BEiT pair was not).
  **Legacy rescore (Step 18, report only, no parity claimed, D-012).** The legacy trainer (`train.energy_transformer.train_masked_completion`, deleted by plan 0cf2bb0d, `et_tiny`, cifar10, 12 epochs, its own defaults and stateful masks, 252,913 parameters like G1) was run once and its `best_model.keras` scored on the API's fixed selection stream under the API's loss: 0.17493 against 0.17435 for the earlier gate's G1 best checkpoint scored the same way (the control reproduces that run's logged 0.17435 to 3e-8; the final gate's G1 logged 0.17422 and was not rescored); on the test stream 0.17504 against 0.17450. The two runs differ in their train masks and streams, so the numbers are reported and not graded.
  **Kill and resume (G4).** Each run was started with `checkpoint_args.backup_every_steps=300`, its PID recorded, and sent SIGKILL (that PID only) when the backup's metadata first read epoch 2 batch 299, that is after 2 CSV rows and 300 batches of the third epoch (the process exit status was 137); the same command with `resume_interrupted=true` then finished with exit 0 in ET and exit 0 in BEiT. The copy held 3112 optimizer steps (2 x 1,406 + 300), the final copy 5624 (4 x 1,406): no step lost or run twice after the copy. The CSV has one row per epoch (0 to 3) and the two rows written before the kill are unchanged. The learning rate the CSV records at each epoch start equals the run's own schedule evaluated at 0, 1,406, 3,112 and 4,218 steps, exactly, in both families: `optimizer.iterations == epoch * steps_per_epoch` at the starts of epochs 0, 1 and 3, and the epoch the kill landed in starts from the copy, at 2 x 1,406 + 300 (the documented behaviour of `backup_every_steps`), so for that one epoch the equation reads plus 300. The first three train batches of the resumed process were not read back from the real fit (it was not traced); the stream its stream seed gives (`with_stream(3112)`), digested the way the CPU resume test does on the real CIFAR-10 unaugmented, differs from epoch 0's stream at all three batches in both families.
* **Follow-up plans**: starting a run from an earlier run's weights is in the code and its GPU gate has run (Phase 4g,
  `init`, "Starting from an earlier run" below, with the gate under "Measured: the `init` gate"; design and decisions in
  `research/roadmap/20261117_train_api_init_from.md`). The pretrain record with `predict` and `export`, and the `beit` and
  `energy_transformer` classifiers a pretrain run seeds through `init`, are in the code and their GPU gate has run (Phase 4h,
  plan 5c6cc105, with the gate under "Measured: the Phase 4h gate" below). `language_model_pretraining` and `text_classification`, the
  two language tasks, are in the code and their GPU gate has run (Phase 4i, with the gate under "Measured: the language gate" below). `beit_tokenizer`, the ninth task, trains
  the tokenizer that `beit_mim` reads: it is in the code and its GPU gate has run (Phase 4j, plan fa94f59c, with the gate under "Measured: the tokenizer gate" below). `dino`, the tenth task, trains the DINOv1 self-supervised ViT and seeds a `vit` classifier: it is in the code and its GPU gate has run (Phase 4k, plan e3381378, with the gate under "Measured: the dino gate" below), and Phase 4l (plan e37ac803, branch `train-api/phase-4l`: code done, its GPU gate has run, numbers under "Measured: the dino gate of Phase 4l" below) extends that gate; which combinations and lengths it trained, and what each measured, is in that second block. `object_detection`, the eleventh task, trains a YOLOv12 detector on a seeded COCO subset and judges it by its AP50: it is in the code (Phase 4m, plan d5e5ea4c: code done, its GPU gate has run, with the block "Measured: the detection gate" below, which holds its numbers). `load_model`, `export`, `list_models` and
  `list_tasks` were built in the earlier phases and stay on `train.api` (since plan 98c9aac5 `list_tasks` and `list_models` register the
  built-in tasks and families themselves, so they answer in a fresh process), and the repo map entry is `REPO_MAP.md`, section "Entry points".

**`time_series_forecasting`** (plan 3a8319ef): trains a forecaster on windows of a series, either a synthetic bank of the library's
generator patterns or one csv of your own. `out`, `model` and `data` are required (every key of `data` has a default, but the group `data` itself must be named: `data.format=builtin` is the synthetic bank); `data.lookback` and `data.horizon` come from the family's recipe. The family chooses the model. Every series is cut BY TIME into a training slice, a slice that selects the best epoch and a
slice scored once after `fit`, and the verdict is a bar against two baselines and the untrained model (below). The run is
reproducible, resumable, and `predict` and `export` work on its run directory.

```bash
python -m train list_models task=time_series_forecasting
python -m train time_series_forecasting     # every key of the task, its type and default
python -m train time_series_forecasting out=auto model=nbeats/base data.format=builtin epochs=10
python -m train time_series_forecasting out=auto model=prism/tiny data.format=builtin 'model_args.quantile_levels=[0.1,0.5,0.9]'
python -m train time_series_forecasting out=auto model=nbeats/small data.format=csv data.path=series.csv \
    'data.value_cols=["load"]' data.time_col=ts
```

```python
from train.api import train_time_series_forecasting
result = train_time_series_forecasting(out="auto", model="nbeats/base", data={"lookback": 168, "horizon": 24})
```

* **Families** (`train/api/forecast_models.py`; the variants are the keys of each family's variants table, `python -m train list_models
  task=time_series_forecasting` prints them). Each family trains this task only; `model=vit/vit_pico` exits 2 naming the families of
  this task, and the other ten tasks refuse these seven the same way. Every row is held to its library factory's signature by
  `signature_census`: a key the family offers is passed through (and may override a variant's value), a key it refuses or forces is
  named in the refusal, and a key the adapter takes from the data (`lookback`, `horizon`, the channels) is refused as `model_args`.

| Family | Variants | Head and output | Channels | Loss |
|---|---|---|---|---|
| `nbeats` | `tiny` `small` `base` | point; the forecast branch only (the model returns forecast and residual) | any | MAE |
| `prism` | `tiny` `small` `base` `large` | point, or quantile with `model_args.quantile_levels` | any | MAE, or the pinball loss |
| `tirex` | `tiny` `small` `medium` `large` | quantile, 9 levels (0.1 to 0.9) | 1 | the pinball loss |
| `xlstm` | `tiny` `small` | point, or quantile with `model_args.quantile_levels` | any for a point head, 1 for a quantile one | MAE, or the pinball loss |
| `ets` | `ANN` `AAN` `AAA` | point; one smoothing parameter per component | 1 | MAE |
| `timestral` | `5M` `28M` `123M` `209M` | quantile, 21 levels; built at a static batch (the data drops the remainder) | any | the model's own objective |
| `mdn` | `tiny` `small` `base` | a mixture over the horizon; the point is its mean | 1 | the mixture's negative log-likelihood |

  A family with a fixed loss refuses `loss_args.name` by name; a point head takes `mae`, `mse` or `mase` (the per-batch
  approximation `MASELoss`, whose value moves with batch composition). `timestral` forecasts one patch of 32 points at a time, so a
  `data.horizon` above its patch size (32 unless `model_args.patch_size` says otherwise) is refused: its `call` is the forecaster's first block only up to one patch, and a longer horizon would
  grade a frame the model was never trained in (measured: horizon 48 differs from the library's multi-block forecaster by 2.54 on a
  scale of 16, steps 1 to 32 by 0.0). The model's own normalization is OFF for `nbeats`, `tirex` and `xlstm` (`use_normalization` is
  forced, and a user value is refused as a double normalization); `prism` and `mdn` have none and need the data layer; `ets` and
  `timestral` are equivariant themselves. A model regularizer (`kernel_regularizer` and its kin) is refused for the families that
  have one (the optimizer's decay is the only decay), and so is `use_quantile_head` (the head follows `model_args.quantile_levels`).
  **Refused by name, with the measured reason** (raised before the claim, one sentence each, a test per family): `deepar`, because its
  trained graph is teacher-forced, so `call` takes a window that CONTAINS the horizon (changing the horizon values moved `mu` at the
  horizon positions by up to 0.659), an exported `serve` function would take the answer as its input, and its forecast path is an eager
  Monte-Carlo loop no export format carries; `adaptive_ema`, a regime and slope filter whose outputs have no horizon axis, so a
  forecast and the bar "beats naive" are undefined for it.
* **Recipes** (`RECIPES`, one per family in `train/api/forecast_models.py`, derived by script from the specs): AdamW, 10
  epochs, batch 128, `data.lookback` 168 and `data.horizon` 24, weight decay 0.004, one warmup epoch, cosine over the whole run to
  0.01 of the peak, a GLOBAL gradient clip of 1.0 (never a per-variable `optim_args.clipnorm`), early stopping after 10 epochs without a
  better `val_mae`, learning rate 1e-4 except `ets` (5e-2, no warmup: one scalar parameter did not move at 1e-4, 20 steps at 1e-3
  moved its `mae` from 1.0069 to 1.0066) and `mdn` (5e-4). An epoch is `data.steps_per_epoch` steps, 500 at the defaults, so a default
  run is 5,000 steps. The numbers are the legacy trainers' where those agree with the measured ones and the measured ones where they
  do not; the next bullet names each difference.
* **Keys of the task** (`python -m train time_series_forecasting` lists all, with their help; the groups `optim_args`,
  `checkpoint_args`, `logger_args`, `analysis_args` and `debug_args`, and `epochs`, `batch_size`, `seed`, `devices`, `precision`,
  `resume_interrupted` and `init`, are the shared ones and mean what they mean for the other tasks, except where this section says
  otherwise). Required: `out`, `model` and `data`; the group `data` itself must be named (`data.format=builtin` is the synthetic bank), and a csv run also needs `data.format` and `data.path`.

| Key | Default | Read at |
|---|---|---|
| `data.format` | `"builtin"` | `check_forecast_data` (through `TimeSeriesData.resolve_auto`, before the claim), `TimeSeriesForecastingTrainer.check_model_args` (a csv gives the channel count), `forecast_data.load_forecast_batches` |
| `data.path` | `null` | `forecast_series.read_csv_series`, from `check_forecast_data`, `TimeSeriesForecastingTrainer.check_model_args` and `forecast_data.load_forecast_batches`; csv only, refused for `builtin` |
| `data.value_cols` | `null` | `forecast_series.read_csv_series`; csv only; null is every column except the time column and an unnamed index column |
| `data.time_col` | `null` | `forecast_series.read_csv_series`, again by `ForecastPredictor` for a csv given to `predict` (the record's `time_col`); csv only; null means row order is time |
| `data.lookback` | `"auto"` | `TimeSeriesData.resolve_auto` (the recipe's 168), `check_forecast_data`, `geometry_problems`, `window_problems` (the family's measured minimum, before the claim), the adapters through `TimeSeriesForecastingTrainer.build_model`, `forecast_data.load_forecast_batches` |
| `data.horizon` | `"auto"` | the same path as `data.lookback` (the recipe's 24); a `timestral` run is refused above its patch size and an `nbeats` run below 2 (`window_problems`) |
| `data.realizations` | `4` | `forecast_data.build_bank`; builtin only |
| `data.series_length` | `10000` | `forecast_data.build_bank`, `check_forecast_data` (a synthetic series is split like a csv of that many rows); builtin only |
| `data.patterns` | `null` | `forecast_data.load_forecast_batches` (an unknown name is refused); builtin only; null is every pattern (each draws at its own noise level; there is no noise key) |
| `data.select_fraction` | `0.15` | `forecast_series.split_bounds`, `check_forecast_data`; with `data.test_fraction` it must leave a train slice |
| `data.test_fraction` | `0.15` | `forecast_series.split_bounds`, `check_forecast_data` |
| `data.n_select` | `null` | `forecast_series.check_split_sizes` (before the claim) and `forecast_data.load_forecast_batches`, rounded DOWN to whole batches; fewer than one batch is refused; null is 8 windows per series (builtin) or every window of the segment whose targets do not overlap (csv) |
| `data.n_test` | `null` | the same path as `data.n_select` |
| `data.steps_per_epoch` | `null` | `forecast_data.load_forecast_batches`, then `TimeSeriesForecastingTrainer.fit_kwargs`; null is the number of train windows over the batch size, at most 500 |
| `data.max_samples` | `null` | `forecast_data.load_forecast_batches`; caps the train windows an epoch is sized from when `data.steps_per_epoch` is null, never the selection or test windows |
| `transform_args.scale_floor` | `1e-06` | `TimeSeriesForecastingTrainer.build_data`, then `forecast_data.context_stats_np`; recorded in `task.json` and read again by `predict` and `export`; the flatness threshold of a context and of the flat-window check of a csv (`forecast_series.check_csv_level`) |
| `metric_args.watch_metric` | `"auto"` | `ForecastMetricArgs.resolve_auto`, `fit_callbacks.build_callbacks`; auto is `val_mae`, the only value accepted (the bar is about the minimum `val_mae`, so the saved checkpoint must be that epoch) |
| `metric_args.watch_mode` | `"auto"` | the same path; auto is `min`, the only value accepted |

  Two rows are not in the table, because the knob-docs test reads the first group that has the field and `data.dataset` is the
  classification task's there and `loss_args.name` the denoising task's: `data.dataset` is `"synthetic"`, the only value (read by
  `TimeSeriesData.problems` and `forecast_facts`; a csv is named by `data.path`), and `loss_args.name` is `null`, the family's own
  loss (read by `TimeSeriesForecastingTrainer.build_loss_and_metrics` and, through `loss_problem`, by
  `TimeSeriesForecastingTrainer.check_model_args`).
  `jit_compile` is a key of the task itself (default `false`, read by `TimeSeriesForecastingTrainer.compile_options`, which passes
  it to the ONE `compile` call, and by `TimeSeriesForecastingTrainer.check_model_args`). `analysis_args.conformal_alpha` is refused (a conformal set is a set of
  classes; the interval forecast of this task is a quantile head). `debug_args.smoke` runs one epoch on at most 512 train samples
  and applies no bar. `precision` must be `float32`: `mixed_float16` and `mixed_bfloat16` are REFUSED by name before the run directory
  is claimed (D-041). Measured on `nbeats/tiny`, a run under either policy trains, writes its `task.json` and passes its own reload
  check (the training process has the mixed policy), and then `load_model` (so `predict` and `export`) refuses the run's own
  `best_model.keras` in a float32 process: a float16 against float32 clash in the layers (`InvalidArgumentError`, a half tensor met a
  float tensor), which the refusal used to report as a wrong lookback. The same file runs under a mixed global policy, so the cause is
  the process and not the file; a forecaster that cannot be predicted from is not offered.
* **Defaults that differ from the legacy trainers** (`train.time_series.*`), each on purpose. (1) The reconstruction term is NOT
  ported: the legacy N-BEATS trainer adds a term whose target is the INPUT, so minimizing it pushes the backcasts toward zero and it is a
  defect, not a regularizer (test MAE of 400 steps on one seed, with the term 0.7575 and without 0.7704, inside one seed's noise); the
  task trains the stock `NBeatsNet` on its forecast branch alone (`compile(loss=[loss, None])`, the metrics a list of lists), and
  `check_model_loading` compares every output of a list or tuple model, not the first only. Keras warns that two kernels of `nbeats`
  receive no gradient: expected, named in `run.log`. (2) Standardization is by the CONTEXT only. The legacy processor standardizes the
  whole window with the horizon included, so the future leaks into the statistics (on its windows a zero predictor scored a mean
  squared error of 1.1678 against naive-last's 1.4737, which only the leaked statistics explain) and N-BEATS then normalized a second time inside
  `call`. Here each window is divided by the mean and the population standard deviation of its context per channel, and its target by
  the same numbers, in ONE place (the data layer, `forecast_data.standardize_tf`, with a numpy twin `context_stats_np` that `predict`
  calls and a keras-ops twin `context_stats_ops` that the export calls; tests hold each twin equal to the tf function). (3) The context is centred on its FIRST value before its mean and std are taken, and the scale is the
  population std of the context (D-040, which replaced the floor `max(std, 1e-3 * mean|context|)` of the first version). The
  differences of nearby numbers are exact, so the float32 function the export runs and the float64 numpy function `predict` runs
  standardize a window to the same values at ANY level (the first version centred on the mean of the raw float32 values: a file
  forecast 0.25 of a window std away from `predict` at a level of 1e5 over a std of 8, and 5.8 at 1e6), and the scale does not depend on the level. A context is FLAT when
  `std <= max(1.18e-38, transform_args.scale_floor * mean|context|)` (the default floor is 1e-6, about eight float32 steps of relative resolution; the one absolute term is float32's smallest normal number, 1.18e-38, because below it the runtimes disagree on what a denormal is: TensorFlow flushes it to 0, numpy and onnxruntime keep it, and the decision reads a denormal as 0, as TensorFlow does (D-050). There is no larger absolute guard: the std is computed as `span * std(deviation / span)`, `span` the largest deviation about the first value, which is the plain std without squaring a raw deviation, so float32 resolves a window spread down to 1.18e-38. The two earlier guards, 1e-15 and 1e-18, existed because the float32 function squared raw deviations and TensorFlow's float32 CPU kernels flush a square below 1.2e-38 to 0, so a window near 1e-18 was flat in the file and standardized by `predict`, 7e15 window stds apart; with the scale-invariant std the four files are within 6e-6 of a window std of `predict` at window spreads from 1e-33 to 1e-19 and from 1e16 to 1e35 (128 windows per cell: the largest is 5.5e-6, the tflite file at 1e-30, and 4.3e-6 beyond 1e16; a second sample of 512 windows per cell, two seeds of 256, gave 4.8e-6 and 5.8e-6, still within 6e-6; the first measurement, on 16 windows, had given 4e-6 and 3e-6; beyond 1e16 the bound of `predict` was lifted in the probe only)): its scale
  is then 1.0, the series' own unit, so a flat zero context (the absolute floor of 1e-8 that the first version used turned one
  `sparse_events` window into a standardized target of 1.08e9) and a flat context at any level give the raw deviation of the target.
  What this gives, and where it stops: shift invariance holds while a window's std is above `transform_args.scale_floor` (1e-06) times its mean |x|, that is while the level over the std is below 1e6. Inside the bound a window shifted by a constant is standardized to the same numbers and forecast shifted by it (measured through `predict` on float64 windows of all nine decode rows of the table below, 7 windows per row with a std about 5.8: the forecast of the window shifted by 0, 50, 1e3, 1e5 and 1e6 is the shifted forecast to 2.4e-11 of a window std at most, the last at a level over the std of 1.7e5; the stated bound for every row is 1e-7 of a window std, because one float32 rounding of a standardized input that a shift happens to flip is of that order and no row was measured above it (a probe once saw 6.0e-8 on a longer-trained `xlstm` point at +1e5; it was not reproduced, and 3,600 windows of `nbeats`, `tirex` and `xlstm` point at +1e5 gave 3.3e-12 at most); at 1e7 and 1e9 the window is flat and the same probe gives 0.064 (`nbeats`) and 0.38 (`prism`) window stds, the same at both levels because a flat window is forecast from its raw deviations, and the other heads at 1e9 gave 0.03 to 3.6). Beyond the bound the window is FLAT: a flat window is trained and scored in the series' raw units, not standardized, and `predict` returns `flat`, one bool per window, so the caller sees which windows were forecast that way. Measured at a std of about 8: the three twins agree with a float128 oracle to 6e-8 (numpy, tf) and 1.8e-7
  (float32 function) of a standardized value at levels 0, 50, 1e3, 1e5 and 1e6; a float32 `keras` or `saved_model` file (nbeats and prism quantile measured) agrees with `predict` on the same windows
  to 1e-4 of the window std plus one float32 step of the forecast itself; at 1e6 that step is 0.0625, 0.8 percent of this std, so a float32 window
  at 1e6 carries its own rounding and no float32 function can forecast it better (inside the bound `predict` of float64 windows holds the shift to 1e-7 of a std for every decode row). `lookback` must be at least 2 (one context value has no spread: refused by name before the claim). There are two kinds of flat window and the csv check tells them apart: an EXACTLY constant window (std 0: a solar outage, a policy rate held for months, a slow seller, zeros, a fixed covariate column) is genuine, is scored in raw units, counted in the summary and flagged by `predict`, and is never refused; a RESOLUTION-flat window (std above 0 but not above the threshold: the level is too large for float32 to resolve the spread, a series near 1e12 moving by 8 or a random walk plus a daily sine shifted by 1e7) is what the refusal is for, so a csv is refused before
  the claim when more than 10% of the windows of a segment (train, select or test, at stride `data.horizon` and at the resolved `data.lookback` and
  `data.horizon`) are resolution-flat, with a sentence naming the segment, the count, the rows of the first such window and the remedies that work. Where the level of the column is too large against its spread: subtract the level (the series mean, or a trend) from the column first and add it back to the forecast, or give the model the first or the seasonal difference of the column, which removes a constant level exactly (measured: a random walk plus a daily sine shifted by 1e7, 1e9 and 1e12 is refused, and its first and 24-lag differences are accepted and equal the unshifted ones to the float64 ulp of the shift; the model then forecasts differences, not values). Where only the float32 floor binds (a window spread at or below 1.18e-38 that the relative term does not flatten: a stretch decayed to nothing inside a column of peak 1): multiply the column by a power of ten, that is change its unit (its peak must stay at most 1e15), or set the stretch to exactly 0, which is a constant stretch and never refused; `transform_args.scale_floor` sets the relative term only and cannot lower this one. There is no gap handling, so rows cannot be cut out. The one override is `transform_args.scale_floor`, which the check reads and which lowers the RELATIVE term only: at 0 a series at 1e7 over a window std of 1 is accepted and trains, but its exported files carry the float32 rounding of the level, about one window std at a level of 1e7 over a std of 1 (measured on a trained nbeats, level -1e7, std 1: the four files are 1.06 window stds from `predict` on the float64 windows and 0.5 on their float32 cast), so the override is stated and not advised. The flag of `predict`, the loader's count in the summary, the check and the training function read ONE decision (D-049): `forecast_series.flat_contexts` for the flag and the count (through `served_flat` and `context_spread`), `context_stats_np` for `predict`'s scale, and the tf twin `standardize_tf`, which trains and scores `val_mae`, the baselines and the bar, and the keras-ops twin `context_stats_ops` write the same comparison with the same constant, which a test holds equal at the threshold and one float32 ulp either side. So the summary's `flat_windows` counts exactly the windows that were scored in the series' own unit (before, `standardize_tf` read the float64 window and the count the float32 value: 3 counted against 0 scored on a csv with 5 windows 0.1 percent above the threshold; and TensorFlow's cast flushed a float32 denormal to 0 while the count kept it: on a csv whose 72 select windows had a std of 1.0001 times 1.18e-38 the summary said 0 flat and the scoring treated 38 as flat, D-050; both read 0 for a denormal now). The exported file is handed RAW FLOAT32 windows, so the decision is taken on the float32 value of the window, while the anchor, the offset and the std stay float64 (a shift is still held to the float64 limit); only `resolution=True`, the csv check's question about the spread the file cannot hold, reads the float64 data as written (at 1e12 a float32 cell is 65,536 apart and a spread of 5.6 rounds to one value). Measured (24 cells of 8,000 to 16,000 windows: 1 and 3 channels, lookbacks 32, 168, 512 and 1,024, levels 3, 1e9 and 9e14, eight distances from 1e-6 to 1e-3 either side of the threshold): the decision, the numpy float32 twin that onnxruntime runs and the float32 TensorFlow function that the keras, saved_model and tflite files run disagree only within about 1e-5 of the threshold, as a relative distance of the window's std measured on the float32 values (the std of the float32 cells against the threshold of the float32 cells; the largest distance of a disagreement in any cell was 1.0e-5, at 3 channels and lookback 1,024, and every cell of 1 channel stayed within 1.4e-7); a count of disagreements is not stated as a rate, because it depends on the number of channels and on how many windows a probe puts at the threshold (none of 16,000 at lookback 32, up to 40 of 8,000 at 3 channels and lookback 1,024); `standardize_tf` agrees with it on 3,600 of 3,600 windows at three levels; and through four trained export files (nbeats, 256 windows per cell on each of two seeds) the files are 0.14 to 0.35 window std from `predict` on float64 windows (the largest gap over the 512 windows of each of 45 cells: levels -1e5, 1e-11, 100, 1e12 and 9.99e14, nine distances from 0.3 percent below to 1 percent above the threshold; the first measurement, on 16 windows, was exceeded on 64, and a measurement on 128 windows by a second sample of 128, so these are largest values seen and not bounds), the rounding of the float32 input at a level a million times the std, and a window that `predict` flags flat is forecast by every file to about 3e-7 of its forecast (or of 1 where that is smaller; the largest seen was 2.6e-7 in 512 windows per cell over two seeds, and 3.8e-7 once in a further sample of 128 windows, so the figure is an order of magnitude and not a bound; the onnx file at 1.0001 and 1.1 times 1.18e-38 is the exception, below). The one place where a file differs from `predict` is float32's smallest normal number. A float32 value below 1.18e-38 (a denormal) is 0 in the decision of training, scoring, the count, the flag and `predict` (`served_values`, which does what TensorFlow's cast and arithmetic do, D-050): the float32 TensorFlow function that the keras, saved_model and tflite files run decides as they do on every one of 2,000 windows per cell at spreads of 0.3 to 10 times 1.18e-38 and lookbacks 8, 32 and 168 (before, 470 to 841 of 1,000 windows disagreed with the scoring at 1.0001 times it), while onnxruntime keeps a denormal, so the numpy float32 twin of its arithmetic decides differently for a window whose spread is within 1.3 times 1.18e-38 (1,153 of 2,000 windows at 1.0001 times it at lookback 168, 3 of 2,000 at 1.3 times at lookback 8, none at 1.5 times; the onnx file itself flags 0 windows differently from `predict` from 1.3 times up, `t4_files_after.log`). What the three TensorFlow-based files also do is flush the CELLS of a window that are below 1.18e-38 while `predict` and training keep them, so at level 0 they forecast a window that is not flat differently: the largest gap over the windows of a cell is up to about 9 window stds at spreads from 0.9 to 1.5 times 1.18e-38 (4 to 9 in every sample measured, with no steady fall over that range: it differs from one seed to the next: 1.1 times gave 6.8 on one seed and about 5 on three others), about 2 at 3 to 3.5 times, 0.3 to 0.6 at 10 times, 0.01 to 0.03 at 100 times, 0.01 to 0.05 at 1e-36 and under 4e-6 at 1e-33 (128 windows per cell, and 512 windows per cell over two seeds); the onnx file is within about 5e-6 of a window std of `predict` at every spread from 1.0001 times 1.18e-38 up, for the windows that `predict` standardizes (the largest seen was 5.3e-6 in 512 windows per cell over two seeds; at 1.0001 and 1.1 times onnx standardizes windows that `predict` flags flat and differs from `predict` on those by up to 0.0073 of the forecast). A flat window has no scale: its forecast is the model's output at about zero input, in raw units, added to the last level (an exactly constant window, or one whose spread the level hides), which means little where the series' unit is far from 1: a flat window of a series written at 1e-11 is forecast about 2.6e8 times its own level, by `predict` and by all four files alike (measured on a trained nbeats: -0.0026 at the first step of an all-zero window). A column whose nonzero max |x| is outside [1e-12, 1e15] is refused before the claim too: that is the range this task trains and serves in, and no longer a float32 limit (the files were measured finite and within 6e-6 of a window std of `predict` at window spreads of 1e-33 to 1e-19 and 1e16 to 1e35 at lookback 32, 128 windows per cell); inside the range the limit is per window and not per column. `predict` refuses a window with a cell above 1e15 in magnitude by name, the same bound as a training column (D-049; before it refused only above float32's maximum, 3.4e38, while the squares guard made every file return infinity or NaN from spreads of 1e19), though the files are measured finite beyond it. The numpy twin is `context_stats_np` (returns the anchor, the offset from it and the scale), the tf twin `standardize_tf`
  and the keras-ops twin `context_stats_ops`; tests hold each equal to the numpy one.
  (4) No stacked L2: the legacy kernel regularizers and the AdamW decay both decayed the weights; here the optimizer's decay is the
  only one and `sgd` with a positive decay is refused (the adapters build no L2 penalty). (5) Warmup is in epochs (`optim_args.warmup_epochs`,
  as in every task), the legacy one in steps (1,000 on the command line, 5,000 in the dataclass): the recipe's one epoch is 500 steps. (6) `jit_compile` is `false`
  for every family unless you ask: Keras 3.8 resolves `auto` to XLA whenever a GPU is present, so a GPU run and a CPU run would build
  different graphs, and a GPU-only defect hides under CPU tests. Measured on GPU 0, batch 128: `false` costs 3.6x (`timestral`) to 11.4x
  (`xlstm`, 484 ms against 42.5 ms a step) per step, `tirex` resolves `auto` to off anyway, and `ets` FAILS under XLA
  (`InvalidArgumentError` in the gradient of its loop), so `jit_compile=true` is refused for `ets` and is an opt-in for the rest.
  (7) `tirex`, `nbeats` and `xlstm` normalization is forced off (see Families). (8) Ten epochs of 500 steps (the legacy epoch counts
  are not used): 400 steps already beat the bar by 6.9 to 8.7 percent for three seeds and 100 and 200 steps do not, so no default is
  shorter. (9) The validation windows are fixed, not a fresh noise draw, and the whole stream is stateless (the next two bullets);
  the legacy path was data-bound (274 ms a batch of 128 against about 60 ms of model compute).
* **The data, and what validation does NOT prove.** The bank is `data.realizations` independent draws of every pattern of
  `TimeSeriesGenerator` (69 patterns, so 276 series of 10,000 points at the defaults), each a pure function of
  `(seed, pattern, realization)` (a fresh generator per series, a sha256-derived seed: the same bank in any process and any
  `PYTHONHASHSEED`; a non-finite series is dropped and counted in the summary's `series_dropped`, an all-dropped bank is a named
  error). Every series is split by time, rows 0 to 7,000 train, 7,000 to 8,500 select, 8,500 to 10,000 test at the defaults, and every
  window, context and target, lies inside ONE segment, so no validation window overlaps a training one. A train window is a
  stride-1 window of the train segment, drawn by `tf.random.stateless_uniform` keyed on `(stream seed, counter)` (a `Dataset.range`
  counter stream; no `from_generator`). The selection windows are `data.n_select` fixed windows, 8 per series: 2,176 at the defaults
  (276 x 8 = 2,208 rounded down to 17 batches of 128), a function of `(seed, split, index)` and of `batch_size` (the windows are a prefix of one
  sequence cut to whole batches, so the count follows the batch: 2,176, 2,208, 2,200 and 2,048 at batch 128, 32, 100 and 512, and the baselines and the bar
  are computed on the windows of the run, so `val_mae` is comparable between runs of ONE batch size), so `val_mae` is a function of the
  weights alone. **What this does NOT prove.** Train, selection and test series come from the same 69 archetypes and the same noise
  draws' neighbours (two realizations of a seasonal pattern correlate at 0.987 to 0.995), and validation is temporal within each series (a validation window is the FUTURE of a
  series the model trained on), and a periodic pattern (`energy_consumption`: 5 of the 2,176 selection windows at seeds 42 and 7) can hold a selection window with an exact
  twin among the train windows of another realization: beating the baselines is a check that the wiring and the learning work, not a claim about unseen real
  series or unseen patterns. Four realizations were chosen by measurement (the standard error of the baseline mean on the selection
  windows 0.0107 against 0.0179 at two; no train-versus-select gap at two, four or eight); do not lower it to two (the bar then flips
  on seed noise) or raise it without measuring the bank build (about 3 s at four).
* **A csv.** `data.format=csv` reads ONE wide table, a row per time step: `data.path`; `data.value_cols` (each column numeric and finite,
  they become the channels; null is every column except `data.time_col` and an unnamed index column); `data.time_col` (optional; when
  given it must be strictly increasing, else the run is refused, and when absent the row order IS time). The rows are cut into train,
  select and test segments by `data.select_fraction` and `data.test_fraction`, every window lies inside one segment, the selection
  and test windows have non-overlapping targets (stride `data.horizon`) and the train windows stride 1. A flat window is scored in the column's own unit, so for a series that is constant for stretches (a held policy rate) `val_mae`, the baselines and the bar depend on the unit the csv is written in: the same rate in percent and in basis points, 41 of 52 selection windows flat, gives a naive-last MAE of 0.012 and 1.202 (measured), and a run whose selection windows are mostly flat says so in its summary notes. **Refused by name before the
  claim and before TensorFlow loads** (`train/api/forecast_series.py`, pandas and numpy only): a missing file or column; a column that
  is not numeric (a column with one text cell is refused, not dropped, which a numeric selection would do silently); a non-finite
  cell (`inf` included; a blank line INSIDE the series is a missing cell refused with its row, not a skipped row that would shift the series by one step, while blank lines before the header (after the UTF-8 byte-order mark of a spreadsheet's "CSV UTF-8", if the file has one) and after the last row shift nothing and are ignored; a text cell, a whitespace-only line included, is refused with its row and the cell as written); an unsorted, repeated or unparseable time column; a segment shorter than `data.lookback + data.horizon`; a
  selection or test segment that holds fewer than one batch of non-overlapping windows, with the row count it needs in the message
  (21,600 rows at the defaults: 168 + 24 x 128 = 3,240 rows per segment over 0.15); a request of more selection or test windows than a
  csv segment holds; a csv whose select segment is constant in every value column (every window is flat, naive-last and seasonal-naive
  score exactly 0 and the bar could be neither met nor judged); a csv of which more than 10% of the windows of a segment are resolution-flat (the level hides the spread; a constant stretch is not refused), and a value column outside the float32 range
  (see the standardization above); more channels than the family takes. Not offered:
  a long format with an id column, gap handling, resampling. A resume refuses a changed file (the fingerprint holds the sha256 of its
  bytes and every window key, and `task.json` records the same sha256).
* **What is refused before the claim, and what is not** (D-041, D-042). Before `out` is claimed and before TensorFlow loads
  (`TimeSeriesForecastingTrainer.check_model_args` and `TimeSeriesForecastingConfig.problems`): `precision` other than `float32`; a
  `data.lookback` below the family's measured minimum, a number of the variant (`forecast_models.window_problems`, the
  `FamilyRow.min_lookback` rows, measured by building each variant at decreasing lookbacks: `prism` tiny 8, small 31, base 31, large 61;
  `ets/AAA` needs `model_args.seasonal_period` plus 1; an `ets/AAA` run without `model_args.seasonal_period` (an int of at least 2) is refused by name; every other measured variant builds at 2, the floor of every family); a
  `data.horizon` below 2 for `nbeats` (its seasonality stack has `horizon // 2` harmonics); `data.n_select` or `data.n_test` of fewer
  than one batch, and a `data.patterns` subset whose 8 windows per series are fewer than one batch; for a csv, a segment of fewer than
  one batch of windows, more windows asked than a segment holds and a constant select segment (`forecast_series.check_split_sizes`, the
  functions the loader calls). `tirex` large and `timestral` 28M, 123M and 209M were not built when the minimums were measured and take
  the floor; the minimum of a prism moves with `model_args` that change its `tree_depth` or `num_wavelet_levels`, which the table does not
  know, so such a run is refused by the library at the build. **Still refused after the claim** (exit 2 with `out` in use), because the
  refusal needs the generator or a standardized window, which load TensorFlow: an unknown `data.patterns` name; the default window count
  (8 per series) of `data.patterns` null against the batch size, because the generator names the patterns; a bank series that is
  non-finite (it is dropped, and the run is refused only when none is left); and a select set that is flat in SOME windows only, where
  the baselines (numbers of standardized windows) come out 0.
* **The bar** (D-008, D-037, D-038 of plan 3a8319ef). `success_metric` is `val_mae`, the mean absolute error of the point forecast
  (the median of a quantile head) in context-standardized units, so it is scale-free across series. `success_value` is the lowest
  `val_mae` of the selection window, `success_threshold` is `min(naive-last, seasonal-naive, epoch-zero)` and the bar is met only when
  `success_value` is more than `TIE_ULPS * max(1, ceil(sqrt(n_batches / 16)))` float32 steps
  (16 up to 16 select batches, 32 at the 17 of the defaults, 192 at 2,048; `forecast_run.tie_band`, the width `TIE_ULPS` imported from
  `segmentation_run`, `n_batches` the batch count of the selection windows) BELOW the threshold, both read as float32: equal or within the band is a miss (D-043: the float32 accumulation of the
  compiled metric drifts with the number of selection windows, measured at +20 steps at 262,144 windows, outside a fixed 16), so a model that outputs the naive-last forecast cannot pass by rounding (it scored one float32 step under its
  float64 baseline on 2 of 8 seeds before the band). Met is exit 0, missed is exit 1 with the numbers in `results_summary.json`. The
  three terms are measured on the SAME fixed selection windows the checkpoint is selected on, never on the test windows: naive-last
  repeats the last context value; seasonal-naive picks, per window, the period from 1 to `min(lookback // 2, lookback - horizon)` with the lowest backtest MAE
  over the context's last `horizon` points and repeats it (`forecast_run.seasonal_naive`, moved from the legacy `timestral` trainer
  unchanged, which now imports it); both are numpy and know no model, computed in `build_data` (a resume computes them again and gets
  the same numbers); the epoch-zero value is the untrained model's `val_mae`, read from `checkpoints/fit_state.json` by
  `evaluate_and_report` and never from memory, because a resume never evaluates the untrained model. `epoch_zero.binds` in the summary
  says whether it was the smallest term. For `ets` it can be: its untrained forecast (ANN, 0.837) sat below naive-last (0.9218), so the
  bar there means "beat the untrained model", and a miss is reported, not softened. There is no `success_threshold` field (the
  pretrain task has none either): a bar a caller can weaken says less. `nbeats/base` on the default bank, CPU, one seed (step 8 of
  the plan, before the gate): `val_mae` 0.5792 after 10 epochs, 30.2 percent below the better baseline. The summary also carries `baselines` (`naive_last`, `seasonal_naive`,
  `context_mean`, which is reported and not in the bar, and `n_windows`), `epoch_zero`, `canonical_metrics` for the selection and
  the test windows (MAE, RMSE, sMAPE, rMAE against naive, MASE scaled by the context's own one-step differences, and for a quantile
  head coverage and sharpness), `lookback`, `horizon`, `channels`, `n_series`, `series_dropped`, `segments`, `flat_windows` (the flat select and test windows, and the share `train_fraction` of the train segment's windows at stride `data.horizon` that are flat: a flat window is scored in the series' raw units, so a non-zero count says part of `val_mae` is not in standardized units; a constant channel, a fixed covariate, makes every window flat, and `predict` flags the same windows; when more than half of the selection windows are flat a note says `val_mae`, the baselines and the bar are mostly in the data's own unit and change when the column is rescaled) and `stream`; the run
  directory is the shared one plus `task.json`, `visualizations/forecast_test.png` (one forecast figure of the test windows) and `visualizations/epoch_NNN_forecast.png` (the first six fixed SELECTION windows, channel 0: context, target, the point forecast and, for a quantile head, the band from the lowest to the highest level, drawn through the run's decode row after epoch 1, every `epochs // 20` epochs and at the end, the title carrying that epoch's `val_mae`). The legacy trainers' model-specific plots (the mixture density of `mdn`, the four-dimensional bands of `prism`, learning-curve PNGs per model) are not offered: the decode row turns every family into one point and one band, and the generic curves (`curves_<group>.png`) draw the logged keys.
* **The stream seed on a resume.** The train stream is endless and a resumed `fit` starts a fresh iterator, which would replay epoch
  0's windows. The task rebuilds the stream (`TimeSeriesForecastingTrainer.resume_stream`): the shared sequence passes
  `completed_steps = start * steps_per_epoch + (batch + 1 if batch else 0)` and the task returns the data on a stream seed of
  `int.from_bytes(sha256(f"{seed}:{completed_steps}")[:4], "big")` (`derive_stream_seed`, the pretrain task's function). Only the
  stream seed moves: the bank, the split, the counts and the selection and test windows keep `seed`, so no selection window ever
  reaches the train stream and the bar stays comparable across a kill. The cost: a resumed run is NOT the unkilled run's
  continuation (its data order is a function of the completed-step count), and a killed epoch is trained again from its first batch
  unless `checkpoint_args.backup_every_steps` bounds the loss. `run.log` carries `stream seed S, first train batch sha256 D`, computed
  from the pure map at counters 0 to 2, so a resumed run is seen to differ from epoch 0's stream; the summary's `stream` block holds
  both. The help of `resume_interrupted` says it in one clause (`TaskTrainer.resume_order`).
* **`predict`.** `python -m train predict model=<run dir or .keras> data=<csv, .npy or .npz> out=forecast.json` writes ONE new JSON
  file (`out` must not exist): `task`, `model`, `data`, `lookback`, `horizon`, `channels`, `quantile_levels`, `point`, `quantiles` and `flat`.
  A csv gives the LAST `lookback` rows of the record's `value_cols`, after the loader's own check that the record's `time_col` is strictly increasing (a newest-first export is refused, not forecast from its oldest rows; a run that named no time column skips the check); a `.npy` or the one array of a `.npz` is `(lookback, channels)` or
  `(N, lookback, channels)`; a directory is refused by name ("a directory, not a file"), exit 2. From Python,
  `load_model(...)` returns a `ForecastPredictor` and `ForecastPredictor.predict(x)` takes an array, a list of windows (each an array or
  a csv path) or a csv path and returns `{"point", "quantiles", "quantile_levels", "flat"}`: `point` is `(N, horizon, channels)` float64 in the
  series' OWN units (the median for a quantile head), `quantiles` is `(N, horizon, channels, Q)` and the levels are the record's, and
  both are `None` for a point head, and `flat` is a bool `(N,)`, True for a window whose context is flat in a channel, a constant channel included (a flat window has no scale: it is forecast in the series' raw units, the model's output at about zero input added to the last level, which means little where the series' unit is far from 1; the summary's `flat_windows` counts exactly these, a float32 denormal cell reading 0 in the count as in the scoring, D-050). A window is forecast from its own context statistics only (the numpy twin), so a window scaled by a constant gives the forecast
  scaled by it and a window shifted by a constant gives the forecast shifted by it while its `flat` stays False, that is while its std is above `scale_floor` times its mean |x| (see the
  standardization above for the measured bound). A window of another length or
  channel count, a non-finite cell, a cell above 1e15 in magnitude, an empty input and a csv with a missing column are named errors; a model whose output disagrees
  with the record (decode row, head, levels, median, horizon, channels) is refused at load.
* **`export`.** The file takes RAW float32 windows `(batch, lookback, channels)` in the series' own units and returns the forecast
  `(batch, horizon, channels)` in the same units; the standardization and its inverse, and the decode of the family's output, are
  inside it (`ExportRule.served`, `ServedForecaster`, one registered layer that the `keras` archive also holds). **The `keras` file
  needs the train package importable** (the source tree on the path, or an editable install): `ServedForecaster` is a class of the
  train package, which the wheel does not ship (`packages.find` takes `dl_techniques*` only), so `keras.saving.load_model` of the file in
  an interpreter without `train` stops with Keras's own `Could not deserialize class 'ServedForecaster' because its parent module
  train.common.forecast_run cannot be imported` (a test loads all nine files in a fresh interpreter that imports
  `train.common.forecast_run` and `keras`, and pins that sentence for an interpreter without `train`). `saved_model`, `tflite` and `onnx` carry
  no such class. The library function `train.api.export(format="keras", input_shape=...)` holds `input_shape` to the record's window
  like the other formats (the command line has no such key). A quantile head returns `{"point", "quantiles"}` from `saved_model` and `keras` and the point from `tflite` and
  `onnx`; a `timestral` file takes ONE window per call. A window whose std is not above `max(1.18e-38, scale_floor * mean|x|)` is flat in the file and in `predict` alike (it has no scale, so it is forecast in the series' raw units: the model's output at about zero input added to the last level, which means little where the series' unit is far from 1); both decide on the float32 value of the window, in which a denormal (a value below 1.18e-38) reads 0, and disagree only within about 1e-5 of the threshold (a relative distance of the std, measured on the float32 values), except that the onnx file, which keeps a denormal, decides differently for a window whose spread is within 1.3 times 1.18e-38, and that the keras, saved_model and tflite files flush the cells below 1.18e-38 that `predict` keeps (measured, see the standardization above). The matrix, derived from `check_export` (36 cells, 31 export and 5 are refused by
  name, before anything is written):

| Decode row | `keras` | `saved_model` | `tflite` | `onnx` |
|---|---|---|---|---|
| `nbeats`, `prism_point`, `prism_quantile`, `tirex`, `mdn` | yes | yes | yes | yes |
| `xlstm_point`, `xlstm_quantile` | yes | yes | yes | REFUSED |
| `ets` | yes | yes | yes | REFUSED |
| `timestral` | yes | yes | REFUSED | REFUSED |

  The five refusals and their measured reasons: `tflite` of `timestral` (the converter stops at `Cumsum` with built-in operators and at
  `Asinh` with select TF operators); `onnx` of `timestral` (the file is written and onnxruntime cannot initialize it); `onnx` of both
  `xlstm` rows (onnxruntime `InvalidGraph` at a `Pad` in an mLSTM block's causal convolution); `onnx` of `ets` (the converter cannot
  find a `while` output). `tflite` of `tirex`, `xlstm` and `ets` uses select TF operators, so the file needs the Flex delegate. Every onnx export under numpy 2 with tf2onnx 1.16 logs a tf2onnx ERROR line (`np.cast` was removed in the NumPy 2.0 release): that tf2onnx calls a name numpy removed, skips its constant-folding rewrite and writes the file, which matches Keras as measured; the export logs one warning naming the pair (D-046), and when the same error reaches the export it is refused by name (numpy below 2, or a tf2onnx built for numpy 2, removes it). Every
  cell that exports matched Keras on the CPU: the worst gap, as a share of the window's standard
  deviation, was 3.4e-6 for `saved_model`, 5.3e-5 for `tflite` and 7.1e-5 for `onnx` (measured in plan 3a8319ef, tiny models of every
  family at `(None, 64, 1)`).
* **Limits of the task.** No `deepar` and no `adaptive_ema` (above); `timestral` only up to one patch of horizon; a long-format csv,
  gaps and resampling are not offered; `analysis_args.conformal_alpha` is refused; the model analysis is data-free (weights and
  spectral only, since the stock analyses read class probabilities) and for `ets`, with one parameter, the analyzer finds nothing and the
  summary says `skipped`; mixed precision is refused (see the keys above); the numbers are in context-standardized units, so a `val_mae` is not in the
  series' units (`predict` is). Beating the baselines on the synthetic bank is a learning check (see "What this does NOT prove"), and
  the recipe's learning rate and batch were measured on `nbeats` only; the other families run the same recipe unless the table says
  otherwise and carry no tuning claim.
* **Gate numbers** (plan 3a8319ef: the GPU measurement of this task, run on HEAD `c4cffe8fa` of the branch `train-api/phase-4e`; this is the final gate, run on the code HEAD `c4cffe8fabccc0539169051cc949f070bc4073a0`; the commits after that HEAD change this README, comments, docstrings, formatting, one equivalent check (`is_count`) and where one help paragraph lives, and no behaviour (checked by targeted tests, D-053); the first gate, run on HEAD `1904f07a8` before the standardization redesign, the flat rule and the band function, is superseded and every number below replaces its numbers). Every run on GPU 0, an RTX 4090, one job at a time, `CUDA_VISIBLE_DEVICES=0` and no `--gpu`; the log of each names the device and the worktree `src` as the origin of `dl_techniques` and `train`.
  The bar is the one above (best `val_mae` more than the tie band of float32 steps under the smallest of naive-last, seasonal-naive and epoch-zero, all on the same fixed selection windows; the band is 32 steps at the 17 select batches of G1 and the G3 runs, `forecast_run.tie_band`) and was written before the first run: G1 and G2 are gated and G4 reports its verdict; G3 records the verdict of each family and gates none (300 steps are too few to expect every family to meet it). A miss is reported as it is, with no re-run. Every number is read from the run's `results_summary.json`, `training_log.csv` and log by script. A step time is the median over epochs of Keras's ms per step, then the mean seconds of the epochs after the first (which include the validation pass); the host was shared (a CPU-only pytest run during G1 and the G2 kill, two foreign GPU processes from the G2 resume on), so these are not the 35 ms the earlier quiet-host measurement gave for `nbeats/base`. Memory is nvidia-smi's figure for the run's own process, sampled every second.

| Arm | Task | Epochs | Params | Step, epoch | Baselines | Epoch zero | Threshold | Best `val_mae` | Verdict | Final is best | Peak GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | `nbeats/base`, synthetic bank | 20 of 500 steps | 2,326,272 | 54 ms, 25.7 s | naive-last 0.8857, seasonal-naive 0.8303 | 4.9937 | 0.8303 (seasonal-naive) | 0.5571 | met, exit 0 | true | 526 MiB |
| G2 | `nbeats/base`, killed in epoch 3 and resumed | 6 of 500 steps (the 4 epochs of the resumed process timed) | 2,326,272 | 70 ms, 39.2 s | naive-last 0.8857, seasonal-naive 0.8303 | 4.9937 | 0.8303 (seasonal-naive) | 0.5967 | met, exit 0 | true | 526 MiB |
| G3 | one run of each other family, 3 epochs of 100 steps (verdict recorded, not gated) | 3 of 100 steps (each) | prism point 7,168; prism quantile 5,090; tirex 347,288; xlstm point 235,232; xlstm quantile 238,352; ets 1; timestral 5,208,992; mdn 142,197 | prism point 48 ms, 4.3 s; prism quantile 48 ms, 3.4 s; tirex 59 ms, 4.9 s; xlstm point 655 ms, 62.2 s; xlstm quantile 657 ms, 64.8 s; ets 199 ms, 18.7 s; timestral 167 ms, 14.5 s; mdn 37 ms, 2.7 s | naive-last 0.8857, seasonal-naive 0.8303 (the windows of G1, all eight) | prism point 1.0076; prism quantile 1.7379; tirex 2.7795; xlstm point 1.1869; xlstm quantile 1.3164; ets 0.8019; timestral 1.2227; mdn 0.9971 | prism point 0.8303; prism quantile 0.8303; tirex 0.8303; xlstm point 0.8303; xlstm quantile 0.8303; ets 0.8019; timestral 0.8303; mdn 0.8303 | prism point 0.9915; prism quantile 1.0367; tirex 0.9030; xlstm point 0.9458; xlstm quantile 0.9764; ets 0.7885; timestral 0.6113; mdn 0.6619 | prism point missed; prism quantile missed; tirex missed; xlstm point missed; xlstm quantile missed; ets met; timestral met; mdn met | prism point true; prism quantile true; tirex true; xlstm point true; xlstm quantile true; ets false; timestral true; mdn true | prism point 530 MiB; prism quantile 530 MiB; tirex 702 MiB; xlstm point 5010 MiB; xlstm quantile 5010 MiB; ets 452 MiB; timestral 1426 MiB; mdn 462 MiB |
| G4 | `nbeats/tiny`, a csv written from the bank | 20 of 63 steps | 73,024 | 52 ms, 2.2 s | naive-last 1.2432, seasonal-naive 0.3822 | 1.5340 | 0.3822 (seasonal-naive) | 0.1544 | met, exit 0 | false | 404 MiB |

  G1 met the bar by 32.9 percent under the better baseline (best 0.5571 against 0.8303; the best epoch is the last, so it had not stopped improving; the test windows score 0.5705 MAE on the best weights, rMAE 0.6192). G4 met it by 59.6 percent (its best epoch was epoch 17 of 20, not the last). In G3, 3 of 8 families met the bar at 300 steps (ets, timestral, mdn) and 5 missed it (prism point, prism quantile, tirex, xlstm point, xlstm quantile); the `ets` bar is its own untrained value (0.8019, below naive-last), so it means beating the untrained model. The best checkpoint's reload gap is exactly 0.0 in all 12 runs.
  **jit_compile (G3).** `xlstm/tiny` with `jit_compile=true` ran at 66 ms per step against 655 ms at the default, 9.9 times faster, with nearly the same untrained value (1.1866 and 1.1869); `ets/ANN` with `jit_compile=true` exited 2 in 6 s with the named refusal and created no run directory.
  **Kill and resume (G2).** `checkpoint_args.backup_every_steps=100`; the recorded PID was sent SIGKILL (that PID only) when the CSV held 2 rows and the backup's metadata first read epoch 2 batch 99, inside the third epoch; the same command with `resume_interrupted=true` finished with exit 0. The copy held 1100 optimizer steps (2 x 500 + 100) and the final copy 3000 (6 x 500): no step lost or run twice after the copy. The CSV has one row per epoch (0 to 5), the two rows written before the kill are unchanged, and the learning rate it records at each epoch start equals the run's own schedule at the step count the process had settled at (epoch 2, the killed epoch, starts at 1100 rather than 1000, as `backup_every_steps` documents). The first-batch digest of the killed process is `551e739ed829253c...` (stream seed 42) and that of the resumed process `34c39c6781bc477c...` (stream seed 1850174256, `derive_stream_seed(42, 1100)`): they differ. The final `val_mae` 0.5967 is under the bar of 0.8303. Not shown: that the real resumed `fit` read exactly the logged windows (the CPU test pins that on fakes), and GPU training is not bit-reproducible across processes (the untrained `val_mae` is the same float in G1 and G2, the epoch-0 trained one is not).
  **Predict and export of G1 and G4 (CPU).** `python -m train predict` of the G1 `best_model.keras` and run directory and of the G4 run directory (a csv and an array) exited 0 and equals `ForecastPredictor` to 4e-16 (float64 JSON). All eight export cells (keras, saved_model, tflite, onnx for each run) exited 0 and matched `ForecastPredictor` on raw windows: the worst gap, as a share of the window's standard deviation, was 1.6e-06 for `keras`, 1.6e-06 for `saved_model`, 2.2e-06 for `tflite` and 2.1e-06 for `onnx` (tolerances 3e-5, 3e-5, 5e-4, 5e-4), and the same windows scaled by 1000 and shifted by 50 gave gaps of the same size (2.6e-06 or less), so the files do the standardization themselves. No `nbeats` cell is refused, so no named refusal was exercised there.
  **A longer G3 (informational, not gated).** `prism/tiny`, `tirex/tiny` and `xlstm/tiny`, each with `epochs=4 data.steps_per_epoch=500 jit_compile=true` (2,000 steps, GPU 0): prism best `val_mae` 0.7706 against a threshold of 0.8303, met (per epoch 0.9901, 0.8456, 0.7838, 0.7706); tirex best `val_mae` 0.7471 against a threshold of 0.8303, met (per epoch 0.8698, 0.7964, 0.7614, 0.7471); xlstm best `val_mae` 0.8060 against a threshold of 0.8303, met (per epoch 0.9330, 0.8789, 0.8168, 0.8060). The same three families missed the bar at 300 steps without jit (G3 above); at 2,000 steps with jit all three met it, so 300 steps were too few for them; the run is a single seed and says nothing about the two quantile variants.
  The G4 csv is 3,000 rows of `trend_daily_seasonal` and `multi_seasonal` from the bank with a timestamp column; at the recipe's batch of 128 a file that size is refused by name (the selection segment must hold one batch of non-overlapping windows), so G4 ran at batch 32 with lookback 48 and horizon 12.

**`depth_estimation`** (plan 9c7b9096): trains a monocular depth model on MegaDepth, read in place. The one family is
`depth_anything` (a DINOv2 encoder and a DPT head), and its output is relative disparity per pixel (larger is nearer), defined up to
a scale and a shift per image, not metric depth. `out`, `model` and `data` are required (every key of `data` has a default, but the
group itself must be named: `data.format=builtin` is MegaDepth at its default root). The encoder starts from the official DINOv2
weights unless `model_args.pretrained=false`. The scenes are split three ways: train scenes, selection scenes that pick the best
epoch and set the bar, and test scenes scored once after `fit`. The run is reproducible, resumable, and `predict` and `export` work on
its run directory.

```bash
python -m train list_models task=depth_estimation
python -m train depth_estimation     # every key of the task, its type and default
python -m train depth_estimation out=auto model=depth_anything/vit_s data.format=builtin
python -m train depth_estimation out=auto model=depth_anything/vit_s data.root=/data/megadepth
```

```python
from train.api import train_depth_estimation
result = train_depth_estimation(out="auto", model="depth_anything/vit_s", data={"format": "builtin"})
```

* **Family** (`train/api/depth_models.py`; `python -m train list_models task=depth_estimation` prints the variants). `depth_anything`
  trains this task only: `model=vit/vit_pico` exits 2 naming it, and the other ten tasks refuse it the same way. Its variants are
  `vit_s`, `vit_b` and `vit_l` (DINOv2 small, base and large). The adapter is held to the factory's signature by `signature_census`:
  it offers one key, `model_args.pretrained`; it supplies `variant`, `encoder_type` and `image_shape` itself (the last from
  `transform_args.image_size`); it forces `encoder_kind` to `"real"`, `use_feature_alignment` to false, `include_top` to true and
  `input_value_range` to null; and it refuses `dpt_features`, `dpt_out_channels`, `output_channels`, `kernel_initializer`,
  `kernel_regularizer`, `loss_weights`, `cutmix_prob`, `color_jitter_strength`, `enable_semi_supervised` and `encoder` by name, before
  the claim.
* **Recipe** (`RECIPE` in `train/api/depth_models.py`, the setting the legacy trainer's gate measured): AdamW at 5e-6 for the encoder
  with the DPT head at 10x (below), 30 epochs of `data.steps_per_epoch` 100 steps (3,000 steps), batch 8, 252 px crops (an 18 x 18 grid
  of 14 px DINOv2 patches), weight decay 1e-5, one warmup epoch, cosine over the whole run to 0.01 of the peak, a GLOBAL gradient clip of
  1.0, and a patience of 30, so early stopping never ends a run of the recipe. `vit_b` and `vit_l` take the same recipe. Measured at
  batch 8 on an RTX 4090, on batches already in memory: `vit_s` steps in 172 ms and peaks at 3.49 GiB of GPU memory, `vit_b` 190 ms
  and 9.51 GiB, `vit_l` 410 ms and 16.65 GiB; only `vit_s` was trained. From random weights (`model_args.pretrained=false`) an `auto`
  `optim_args.lr` is 2e-4, the legacy from-scratch rate, and the head gets no 10x.
* **Keys of the task** (`python -m train depth_estimation` lists all, with their help; the groups `optim_args`, `checkpoint_args`,
  `logger_args`, `analysis_args` and `debug_args`, and `epochs`, `batch_size`, `seed`, `devices`, `precision`, `resume_interrupted`
  and `init`, are the shared ones and mean what they mean for the other tasks, except where this section says otherwise). The
  table holds this task's own values; some keys of `data` have other ones in the forecasting task.

<!-- keys-of: depth_estimation -->
| Key | Default | Read at |
|---|---|---|
| `data.format` | `"builtin"` | `DepthEstimationTrainer.build_data`; the only format |
| `data.dataset` | `"megadepth"` | `DepthData.problems`; the only dataset |
| `data.root` | `"/media/arxwn/data0_4tb/datasets/megadepth"` | `depth_facts` (a directory whose scenes give at least 3 validation scenes, before the claim), `depth_data.load_depth_batches`; read in place, never copied |
| `data.train_split` | `0.9` | `depth_facts` and `depth_data.deal_megadepth_scenes`: the share of the scenes that train, the legacy split (176 train and 19 validation scenes of 195) |
| `data.max_train_files` | `10000` | `DepthEstimationTrainer.build_data`, then `depth_data.load_depth_batches`: the train files the stream draws from, taken evenly across the train scenes; null keeps all of them (121,190) |
| `data.max_samples` | `null` | `DepthEstimationTrainer.build_data`: a smoke cap on the same list, the smaller of the two wins; it never caps the selection or test crops |
| `data.n_select` | `128` | `depth_data.load_depth_batches`: the fixed selection crops, rounded down to whole batches (16 batches of 8) |
| `data.n_test` | `256` | the same path; the fixed test crops |
| `data.layout_samples` | `512` | `depth_data.load_depth_batches`: the train targets averaged into the layout baseline |
| `data.min_valid_ratio` | `0.1` | `depth_data.DepthStream` and the fixed crops: the share of valid depth pixels a crop needs |
| `data.steps_per_epoch` | `100` | `depth_data.load_depth_batches`, then `DepthEstimationTrainer.fit_kwargs` |
| `data.workers` | `8` | `depth_data.DepthStream`: the processes that read the train stream; 0 reads in the training process |
| `transform_args.image_size` | `"auto"` | `DepthTransformArgs.resolve_auto` (the recipe's 252), `DepthTransformArgs.problems` (a multiple of 14), then the data and the adapter's `image_shape` |
| `transform_args.augment` | `"flip"` | `DepthEstimationTrainer.build_data`: a horizontal flip of every train sample with probability 0.5, never of a selection or test crop; `none` turns it off |
| `metric_args.watch_metric` | `"auto"` | `DepthMetricArgs.problems`, `fit_callbacks.build_callbacks`; auto is `val_loss`, the only value accepted |
| `metric_args.watch_mode` | `"auto"` | the same path; auto is `min`, the only value accepted |

  `jit_compile` is not a key: `DepthEstimationTrainer.compile_options` passes `false` to the ONE `compile` call, because Keras 3.8
  resolves `auto` to XLA whenever a GPU is present, so a GPU run and a CPU run would build different graphs. The price, measured on an
  RTX 4090 at batch 8 on batches in memory: 172 ms a step against 41 ms under XLA (4.2x), plus a compile per process under XLA; a
  streamed run waits on the disk for much of each step, so the gap shrinks there. `precision` must be `float32`, refused by name before
  the claim (the masked median of the loss was never measured in a mixed precision). `analysis_args.conformal_alpha` is refused (a
  conformal set is a set of classes). `debug_args.smoke` runs one epoch on at most 512 train files and applies no bar. The run
  directory is the shared one plus `task.json` and, every 5 epochs, `visualizations/epoch_NNN_depth.png` (8 selection crops spread evenly
  over the set, crop `i * n_select // 8`, which at the defaults are 8 of the 10 selection scenes: image, target and the prediction
  after its per-crop scale and shift).
* **The scenes, and why the selection numbers are not held out.** `train.common.megadepth.split_megadepth_scenes` deals the 195 scenes
  of MegaDepth by the legacy rule, 176 train and 19 validation scenes at `data.train_split` 0.9, no scene on both sides. The validation
  scenes, sorted by name, are dealt alternately into 10 selection scenes and 9 test scenes (`depth_data.deal_megadepth_scenes`; fewer
  than 3 validation scenes are refused before the claim). The selection crops pick the best epoch and set the bar, so the best
  selection `val_loss` is the minimum over epochs of a noisy number, measured on the crops that chose it: it is biased low and is not
  an estimate of the error on new scenes. The test crops, from scenes that neither train nor select, are scored ONCE on the best
  weights after `fit`, into the summary's `held_out` block (loss, the per-crop Pearson over valid pixels, the constant and the layout
  on the same crops, and the paired model-minus-layout difference, each with its standard error). The legacy trainer had one
  validation split for both jobs: on its three gate seeds its best `val_loss` was 0.048, 0.091 and 0.102 below the held-out loss of
  the same weights on other crops of the same scenes. Here the two sets are different scenes, so their difference mixes the selection
  bias with scene-to-scene variation (in the 1,000-step run below the test crops scored lower than the selection crops).
* **The crops and the stream.** A selection or test crop is the crop of pool file `j` under a generator keyed on `(seed, salt, j)`,
  the pool being 4 files per crop (512 for the selection crops, 1,024 for the test crops) taken evenly across the group's scenes; a
  file whose crop has too few valid pixels or a constant valid depth is passed over (41.8 and 31.4 percent of the files read at these
  counts). Crop `i` scans forward from pool file `i * pool / n`; once that scan has passed the last pool file, a crop takes the lowest
  unused file whose crop qualifies, so a group is refused (when the data is built, naming the count) only when fewer of its pool
  files qualify than the crops asked for. The crops are read once into read-only arrays (465 MiB; two builds gave equal sha256), and
  never depend on the stream seed. Train sample `counter` draws its file, crop and flip from a generator keyed on
  `(stream seed, train salt, counter)`, trying up to 64 files: measured on the train list at 1.218 to 1.272 files per sample, the
  share of draws giving no crop is at most p = 1 - 1/1.272 = 0.214, so a sample fails with odds of at most 0.214^64, about 1.3e-43,
  and a list in which no file qualifies raises an error naming the counter and the stream seed. Train batch `i` is samples `i * batch` to `i * batch + batch - 1`: an infinite `PyDataset` read by `data.workers`
  processes, so a batch is a function of its key and not of the process that read it. The layout is the mask-weighted per-pixel mean
  of `data.layout_samples` train targets (46 s to build). Every RGB input is ImageNet-standardized, the input the official DINOv2 was
  trained on.
* **The bar.** `success_metric` is `val_loss`, the masked affine-invariant loss of Depth Anything V1 on the fixed selection crops (the
  compiled `abs_rel`, `sq_rel`, `rmse`, `rmse_log` and `delta_1.25` score the prediction after a per-crop scale and shift, on the
  normalized-disparity scale, not the paper's metric depth). `success_value` is the lowest `val_loss` of the run, and
  `success_threshold` is the minimum of three terms, all on the same selection crops: the CONSTANT baseline (a constant map scores 1.0
  under this loss), the average LAYOUT baseline (the layout map, under the compiled loss) and EPOCH ZERO, the untrained model's
  `val_loss`, read from `checkpoints/fit_state.json` and never from memory, because a resume never evaluates the untrained model. The
  bar is met only when `success_value` is STRICTLY below the threshold by more than `forecast_run.tie_band` float32 steps (16 at 16
  selection batches; `forecast_run.beats_bar`). Met is exit 0, missed is exit 1 with the numbers in `results_summary.json`, which also
  carries `baselines`, `epoch_zero` (the value and whether it was the smallest term) and `held_out`. There is no override. Measured on
  the crops of the default seed: constant 1.0, layout 1.0194 on the selection crops and 1.0687 on the test crops (layout Pearson
  0.427 and 0.402), epoch zero 1.5539, so the constant term binds. A `vit_s` run of 1,000 steps (10 epochs of 100) from the official
  weights on an RTX 4090 reached a best of 0.6597 on the selection crops (0.918 after the first 100 steps); its test crops scored 0.6377
  +- 0.023, Pearson 0.757, and 0.431 +- 0.027 below the layout on the same crops (paired).
* **The pretrained start, and its refusal.** `model_args.pretrained` is true unless set: the encoder loads the official DINOv2 weights
  of its size from `<dir>/dinov2-<size>/model.safetensors` (`small`, `base` or `large`), `<dir>` being
  `/media/arxwn/data0_4tb/datasets/pretrained/dinov2` or the directory in `DL_TECHNIQUES_DINOV2_WEIGHTS_DIR`. A missing file exits 2
  BEFORE the run directory is claimed (`depth_models.check_weights`), with a message naming the path, the environment variable, the
  download URL and `model_args.pretrained=false`; there is no fallback to a random encoder. From random weights a run trains, but the
  legacy measurement found that the model then learns little beyond the average layout (held-out loss 1.034 to 1.042 against 1.047 for
  the layout, its predictions correlating 0.96 to 0.97 with it), so the bar is expected to be missed, and the miss is reported. A
  pretrained start takes `optim_args.optimizer=adamw` only (the head table below is an AdamW feature); another optimizer is refused by
  name before the claim.
* **The head at 10x, through the `optimizer_options` seam.** From a pretrained start every trainable variable of the DPT head (60 on
  `vit_s`) learns at 10 times the encoder's rate, since the encoder is pretrained and the head is random. The task returns
  `{"lr_multipliers": table}` from `TaskTrainer.optimizer_options(config, model)`, the table built by the legacy trainer's own
  `decoder_lr_multipliers`, and the shared `build_optimizer_and_schedule` builds an `LRMultiplierAdamW` from it, so the schedule, the
  warmup and the clip are the ones every task gets. From random weights the table is empty and the optimizer is the plain AdamW of the
  other tasks. The table is not saved: every process, resumed or not, builds it again from its own model through
  `optimizer_options`, and a resume then loads the backup (`checkpoints/backup/latest.weights.h5`) into that optimizer, which restores
  its slot values and its step count.
* **The stream seed on a resume.** The train stream is infinite and a resumed `fit` asks it for batch 0 again, which would replay
  epoch 0's samples. `DepthEstimationTrainer.resume_stream` returns the data on a stream seed of
  `int.from_bytes(sha256(f"{seed}:{completed_steps}")[:4], "big")` (`derive_stream_seed`, the pretrain task's function), with
  `completed_steps` the steps the backup holds. Only the stream seed moves: the scenes, the selection and test crops and the layout
  keep `seed`, so no selection or test scene reaches the train stream and the bar stays comparable across a kill. The cost: a resumed
  run is not the unkilled run's continuation, and a killed epoch is trained again from its first batch. A resume of this task uses
  the backup taken at each epoch end only: `checkpoint_args.backup_every_steps` is refused by name before the run directory is
  claimed, because a resume from a backup taken inside an epoch ends that epoch early, and Keras 3.8 then fails the next epoch when
  the train data is a `keras.utils.PyDataset`, as this task's stream is (`on_epoch_begin was called twice`; the other tasks train on
  `tf.data`, which takes the same early end). The summary's `stream` block records `seed`, `stream_seed` and the rule.
* **`predict`.** `python -m train predict model=<run dir or .keras> data=<image or directory> out=<new directory>` writes one
  `<stem>.npy` per image, the float32 relative-disparity map at the image's own size, and, LAST, `index.json`. Each image is resized
  bilinearly to the trained size in `task.json` and standardized as in training, and the map is resized back bilinearly. The trained
  size is square (`transform_args.image_size` on each side), so a non-square image is squashed to it, its aspect ratio not kept, and
  its map is stretched back to the image's own height and width. From Python,
  `load_model(...)` returns a `DepthPredictor`, and `DepthPredictor.predict(x)` (a path, a PIL image, an array or a list of them)
  returns `{"disparity": [...]}`, always a list. Two images with one stem are refused before the model is loaded, and a model whose
  size or output disagrees with the record is refused at load. A map is relative: compare maps after a per-image scale and shift,
  never as depth.
* **`export`.** All four formats, `keras`, `saved_model`, `tflite` and `onnx`, at the trained size ONLY. The file takes float32 images
  `(batch, height, width, 3)` at the `input_size` of `<out>.task.json`, pixels scaled to [0, 1] and then ImageNet-standardized, and
  returns `(batch, height, width, 1)` relative disparity at that size; resizing to and from the picture is the caller's (`predict` does
  both). A `keras` file is the trained model itself and traces nothing, so it ignores `input_shape`: from Python,
  `export(format="keras", input_shape=<another size>)` writes the trained-size model and its record without a word (the command line
  always passes the record's size). In `saved_model`, `tflite` and `onnx`, any other size is refused by name before anything is
  written (`depth_predictor.check_export`), for two measured reasons. The
  encoder's position embedding is built for the grid of the trained size (325 tokens at 252 px: 18 x 18 patches and the class token),
  so the model itself raises at 266 px (362 tokens). And asked for another size, the `saved_model`, `tflite` and `onnx` converters
  WRITE a file anyway: for a 28 px model asked at 42 px, a file that fails when it is run, and at 30 px a file that answers a 30 px
  image with a 28 x 28 map and no error. The model is never rebuilt at another size. Each format must match Keras within its band, a
  share of the map's largest value: `keras` exactly, `saved_model` 1e-5, `tflite` 5e-5, `onnx` 3e-5. Measured on the CPU, the
  pretrained `vit_s` at 252 px (largest value 526.6) gave 2.90e-6, 1.25e-5 and 7.23e-6 for those three, a trained one 1.82e-6,
  6.54e-6 and 2.20e-6, and a 28 px test model 7.76e-7, 1.16e-6 and 8.62e-7.
* **What differs from the legacy trainer** (`train.depth_anything.train_depth_anything`, deleted by plan 0cf2bb0d; its defaults are the frozen literals `FROZEN_DEPTH_LINES` of `tests/test_train/test_api/test_depth_task.py`), each on purpose. (1) The recipe is the
  setting the legacy gate measured, not the legacy dataclass's: `vit_s` at 252 px, batch 8, 30 epochs of 100 steps, one warmup epoch
  and a pretrained start, against `vit_l` at 518 px, batch 16, 100 epochs, 5 warmup epochs, a patience of 20 and a random start (that
  gate reached a held-out loss of 0.570, 0.593 and 0.588 on three seeds, Pearson 0.813, 0.810 and 0.802, against 1.045 for the layout,
  on an RTX 4070). (2) Three scene groups, not two: the legacy trainer selects and reports on one validation split (1,000 files, 200
  validation steps). (3) A bar, and exit 1 on a miss; the legacy trainer has none. (4) Every sample is a function of a key, so a run is
  reproducible and resumable; the legacy crops come from the global numpy generator and the legacy trainer has no resume. (5)
  `jit_compile` is false, passed explicitly; the legacy `compile` passes none, so on a GPU it runs under XLA. The loss and metrics
  (`build_depth_loss`, `build_depth_metrics`) and the head table (`decoder_lr_multipliers`) live in `train.common.depth_run` (moved there from the legacy trainer by plan 0cf2bb0d, which imported them back until it was deleted), and
  the ImageNet standardization and the scene deal come from `train.common.megadepth`, which the legacy trainer used too.
* **Limits of the task.** One dataset (MegaDepth, read in place) and one family; no metric depth; one size per model (`predict`
  resizes, `export` refuses another size in `saved_model`, `tflite` and `onnx`, and a `keras` file is the trained model and ignores
  `input_shape`); `float32` only; the model analysis is data-free (weights and spectral only, since the stock
  analyses read class probabilities); `init_scale_warning` is not judged (a random head on the pretrained encoder starts at 1.55 times
  the constant baseline and then trains). Only `vit_s` was trained; `vit_b` and `vit_l` were built and stepped, and carry no claim. The
  selection and test sets are 10 and 9 scenes of one dataset, so a held-out number says the model learned depth on MegaDepth scenes it
  never saw, not that it generalizes beyond MegaDepth.
* **Gate numbers.**
<!-- depth-gate:begin -->
  The gate ran on the code HEAD `4b095dca8b8cadb08d0bd8f7fb20d7161799af8a` of the branch `train-api/phase-4f`; the commits after it
  change only this README, comments and docstrings under `src/` (each changed `.py` file parses to the gate HEAD's syntax tree
  once docstrings are dropped, so its code is the gate's), tests, and a roadmap note under `research/`. One job at a time on GPU 0,
  an RTX 4090, with `CUDA_VISIBLE_DEVICES=0` and no `--gpu`; each log names the HEAD and the worktree `src` as the origin of
  `dl_techniques` and `train`, and each GPU log the device. Every number below is read by script from the runs' `results_summary.json`, `training_log.csv` and logs.
  **G1, the recipe** (`python -m train depth_estimation out=<dir> model=depth_anything/vit_s data.format=builtin seed=42`: `vit_s` at
  252 px, batch 8, 30 epochs of 100 steps, the official DINOv2-small start, seed 42). The threshold terms on the 128 selection crops are
  the constant 1.0, the layout 1.0194 and epoch zero 1.5539, so the threshold is 1.0, the constant's. The best selection `val_loss` is
  0.6022, at epoch 23 of 30: the bar is met, exit 0. The 256 test crops of 9 test scenes, scored once on the best weights: loss 0.5937
  +- 0.0229, Pearson 0.7817 +- 0.0169; on the same crops the constant scores 1.0 and the layout 1.0687 +- 0.0270 (layout Pearson
  0.4022); paired model minus layout -0.4750 +- 0.0285 (+- one standard error, n 256). A step took 247 ms: the median epoch after the
  first divided by its 100 steps, an epoch including the 16-batch selection pass and the callbacks. The first epoch, which builds the
  graph, took 151.4 s, and the early epochs were slower while the disk cache warmed (61.0 s for the second, 22.6 s for the last). Peak
  GPU memory 3382.7 MiB as TensorFlow counts it (4506 MiB for the process in `nvidia-smi`, the CUDA context included); wall time 1,264 s
  (21.1 minutes) from start to exit.
  **G2, a kill and a resume** (the G1 command with `epochs=6`). SIGKILL of the recorded process at batch 38 of 100 of epoch 3 of 6,
  after the backup taken at the end of epoch 2; its 8 data worker processes ended with it (0 left). The same command with
  `resume_interrupted=true` resumed after epoch 2 and trained on stream seed 3735533950 (`derive_stream_seed(42, 200)`) where the killed
  process had trained on 42; no digest of a train batch of the resumed process occurs in the killed one, so the first batches differ. It
  finished: `training_log.csv` holds 6 rows, the 2 written before the kill unchanged; the best selection `val_loss` is 0.7102, at epoch
  6 of 6, under the threshold 1.0, exit 0; test loss 0.6908 +- 0.0221, Pearson 0.7418, model minus layout -0.3779 +- 0.0259 (n 256); 252
  ms a step, peak GPU memory 3787.7 MiB, the resumed process's wall time 276 s.
  **GPU numbers are not bit-reproducible.** A run is reproducible in its samples, not in its weights: G1 and G2 have one seed, their
  baselines are the same floats, and the untrained model's `val_loss` on the same selection crops is 1.55387 in G1 and 1.55389 in G2;
  after the first epoch it is 0.9489 and 0.9375. A rerun of the recipe gives close numbers, not equal ones.
  **P, `predict` and `export` of the G1 run directory on the CPU.** `python -m train predict` on 4 images, one from each of 4 test
  scenes, exited 0 and wrote 4 float32 maps, each at its image's own size and equal to `DepthPredictor.predict` on the same file.
  `python -m train export` exited 0 in all four formats, and on those images at 252 px each file matched the Keras model within its
  band, as a share of the map's largest value (6539.3): `keras` 0.0 (exact), `saved_model` 7.5e-7 (band 1e-5), `tflite` 1.9e-6 (band
  5e-5), `onnx` 1.2e-6 (band 3e-5).
  Beside the legacy gate quoted above (held-out loss 0.570 to 0.593 and Pearson 0.802 to 0.813 over three seeds, on other crops of its
  validation scenes, layout 1.045 there), G1's test loss is 0.5937 and its Pearson 0.7817, on scenes that neither trained nor selected,
  with one seed (layout 1.0687 here); the crops differ, so the two are not a paired comparison and no parity is claimed.
<!-- depth-gate:end -->

**`language_model_pretraining`** (plan 7806a290, Phase 4i, first half): trains the library's GPT-2 as a causal language model on windows cut
from tokenized documents. `out`, `model` and `data.dataset` are required. It is built and tested on a CPU, and **its GPU gate has run** (its numbers are in the
one block for the phase's two tasks, after the `text_classification` section below).

```bash
python -m train list_models task=language_model_pretraining
python -m train language_model_pretraining     # every key of the task, its type and default
# offline and CPU-sized: the synthetic bank read as characters, a 64-wide model of 2 blocks
python -m train language_model_pretraining out=results/lm_synthetic model=gpt2_lm/tiny data.dataset=synthetic data.tokenizer=ascii95 \
    data.seq_len=32 data.max_samples=200 epochs=3 batch_size=16 optim_args.lr=3e-3 \
    model_args.embed_dim=64 model_args.depth=2 model_args.num_heads=2
# the local IMDB reviews with the GPT-2 BPE (needs the pinned tokenizer files and the TFDS reviews: "The tokenizer" below)
python -m train language_model_pretraining out=auto model=gpt2_lm/tiny data.dataset=imdb_reviews data.tokenizer=gpt2 data.seq_len=256 epochs=12
```

```python
from train.api import train_language_model_pretraining
result = train_language_model_pretraining(out="auto", model="gpt2_lm/tiny", data={"dataset": "imdb_reviews"})
```

* **Family** (`train/api/text_models.py`). `gpt2_lm` trains this task only: a family of another task given here exits 2 naming the families of
  this one, and the other ten tasks refuse `gpt2_lm` the same way. Its variants are the keys of the library's `GPT2.MODEL_VARIANTS`: `tiny`
  (256 wide, 4 blocks, 4 heads, a position table of 512 rows), `small` (768, 12, 12), `medium` (1,024, 24, 16), `large` (1,280, 36, 20) and
  `xl` (1,600, 48, 25), the last four with 1,024 rows. The model is a FUNCTIONAL `keras.Model`: float32 token ids in, a cast to int32 inside
  the graph, the library GPT-2 (a layer named `gpt2_backbone`, the key `init` transfers by), logits `(seq_len, vocab_size)` out. `compile`
  is the stock sparse categorical cross entropy from logits and `fit` the stock one: the library's `CausalLanguageModel` owns a custom
  `train_step` and is not used, and `tests/test_train/test_api/test_language_model_pretraining_task.py` holds its loss equal to the compiled
  one. `vocab_size` is the tokenizer's, never the library's default of 100,277, and `model_args` cannot set it.
* **Recipe** (`LM_RECIPE`): AdamW at 3e-4, weight decay 0.01, 1 warmup epoch, cosine decay over the whole run, a global gradient clip of 1.0,
  batch 16, 10 epochs, patience 5. No run measured the recipe until the language gate: its numbers are in "Measured: the language gate" below, `run.log` carries a recipe
  notice that names that block and calls them starting values, not a tuned recipe, and the gate reported what they give, with no tuning.
* **Keys of the task** (`python -m train language_model_pretraining` lists all, with their help; the shared groups and top-level keys mean
  what they mean for the other tasks). `data.dataset` is required: `synthetic` (an offline bank of seeded documents) or `imdb_reviews` (the
  local TFDS reviews, never downloaded). `transform_args` has no key (the token ids are the data) and there is no `loss_args` group.

<!-- keys-of: language_model_pretraining -->
| Key | Default | Read at |
|---|---|---|
| `data.format` | `"builtin"` | `TextData`; the only value |
| `data.tokenizer` | `"gpt2"` | `tokenizer_spec`, `check_tokenizer_dir` (before the claim), `text_data.open_tokenizer`; `ascii95` or `gpt2` |
| `data.tokenizer_dir` | `null` | `check_tokenizer_dir` (before the claim), `open_tokenizer`: where the two BPE files are, which `predict` reads there too (the record's `tokenizer_dir`, or the pinned copy when that directory is gone and the pinned files hash to the record's); null is the pinned copy; refused for `ascii95` |
| `data.seq_len` | `256` | `LanguageModelPretrainingTrainer.check_model_args` (at most the variant's `max_seq_len`, before the claim), `build_data` (a window is `seq_len + 1` ids) |
| `data.validation_split` | `0.1` | `text_data.lm_split`: the share of the train DOCUMENTS held out to select the best epoch |
| `data.max_samples` | `null` | `text_data.corpus_documents`: the first N documents of each split in read order (synthetic: 600 train and 150 test when null, else N and max(1, N // 4)); `debug_args.smoke` sets 512 when null |
| `metric_args.watch_metric` | `"auto"` | `LanguageMetricArgs.problems`, `fit_callbacks.build_callbacks`; auto is `val_loss`, the only value accepted |
| `metric_args.watch_mode` | `"auto"` | the same path; auto is `min`, the only value accepted |

  `debug_args.smoke` runs one epoch (with `data.max_samples` 512 when it is null) and applies no bar. `analysis_args.conformal_alpha` is
  refused (a conformal set is a set of classes) and `precision` other than `float32` was not run for this task. `model_args` offers the
  backbone's size and regularization keys (`ALLOWED`, held to the factory's signature by `signature_census`); `vocab_size`, `input_shape`,
  `variant` and the library GPT-2's head keys (`include_top`, `task_config`, `pad_token_id`, `head_type`, `pretrained` and the rest of
  `REFUSED`) are refused by name.
* **Generation probe** (`analysis_args.figures`): `visualizations/generation_probes/probes.jsonl` gets one line per probe round, at the end of every `epochs // 20`-th epoch (every epoch up to 39 epochs; the step is the optimizer's own `iterations`, so a resumed run counts on): the three prompts of the legacy GPT-2 trainer ("The United States of America is a", "In mathematics, a prime number is", "Albert Einstein was born in") each continued by 40 sampled tokens (temperature 0.85, nucleus 0.92, repetition penalty 1.3 divided: the legacy defaults; the legacy 100 tokens became 40 because a probe is eager, one forward pass a token), with the text, the speed and the training loss. It is `train.common.generation_probe.GenerationProbeCallback` with the run's own opened tokenizer as its encoder (no adapter class) and its own seeded generator, so it moves no number of the run (the task's test compares `training_log.csv` with and without it), and a round that raises is logged and the fit goes on. Not offered (a legacy key with no replacement, by D-006 of plan 0cf2bb0d): the prompts, the token budget and the sampling values are fixed, and there is no step-level `step_loss.png`.
* **The data and the stream.** The corpus is tokenized once into memory (IMDB: 25,000 train and 25,000 test reviews, 7,491,889 and 7,320,543
  gpt2 ids). The train reviews are split by DOCUMENT: review `i` selects the best epoch when `sha256(f"{seed}:select:{i}")`, read as a unit
  float, is below `data.validation_split`, so the split is a function of `(seed, i)` and never follows the stream; the corpus's own test
  reviews are scored once, after `fit`. Epoch `e` orders the train documents by sha256 keys of `(seed, e, position)`, writes an end-of-text
  id after each, cuts windows of `seq_len + 1` ids (inputs and targets shifted by one; the tail shorter than a window is dropped) and orders
  the windows the same way (not numpy's generator, which no release promises to keep). An epoch is `n_windows // batch_size` steps, batch
  `i` is a function of `(seed, i)` alone, and the selection and test windows are fixed, so `val_loss` is a function of the weights alone.
  IMDB at the defaults (gpt2, `seq_len` 256, batch 16, seed 42): 22,502 train and 2,498 selection reviews, 26,328 train windows (1,645 steps
  an epoch), 2,920 selection windows (183 batches), 28,581 test windows. A resume CONTINUES the stream at the settled step, also from a copy
  taken inside an epoch: its first batch is the one the unkilled run reads there (a test kills a run twice and compares digests of the
  batches `fit` reads), where the other stream tasks derive a new stream seed. So the four sentences about a resume from such a copy (the
  help of `resume_interrupted` and of `checkpoint_args.backup_every_steps`, the `Resume:` log line, the summary note) say, for this task,
  that the remaining batches come "from the stream at the step that backup holds (the batches the unkilled run reads next)", so no example
  repeats and none is missed, and not, as for every other task, "from a fresh pass of the data" with examples repeated and missed: the
  task sets `TaskTrainer.resume_stream_exact`, which the others leave `False`.
* **The bar and its two baselines.** `success_value` is the lowest `val_loss` of the selection windows and `success_threshold` the smaller of
  two numbers: the UNIGRAM, the entropy of the selection targets (what a model that ignores its context can do; counted from the token
  counts and never evaluated, since a constant model over 50,261 ids is 0.4 GB of logits a forward; 7.1161 nats, perplexity 1,231.6, on the
  IMDB windows above), and the untrained model's `val_loss` (epoch zero, read from the fit sidecar, so a resume judges the same number). The
  bar is STRICTLY below, in float32, by more than the tie band of the repo's loss bar, `forecast_run.tie_band(n_batches)` (64 float32 steps
  at those 183 batches, about 3e-5 nats): a model that merely equals the unigram misses it, and so does a compiled constant unigram model,
  which Keras scores a few float32 steps either side of the analytic value. Met is exit 0, missed exit 1; `results_summary.json` holds
  `baseline`, `epoch_zero` (and whether it `binds`), `documents`, `stream` and `perplexity` (the exponential of each loss).
* **The tokenizer, and the pinned files.** `data.tokenizer` is `ascii95` (offline, a character tokenizer: 101 ids, no file) or
  `gpt2` (tiktoken's BPE: 50,257 ids, the end-of-text id 50,256 among them, then `cls`, `sep`, `pad` and `mask` at 50,257 to 50,260, so
  `vocab_size` is 50,261, the layout of the legacy GPT-2 trainers); `cl100k_base` is not offered (a 100,277-wide logits tensor). The record
  holds the tokenizer's fields, its file hashes and one digest, which `init` and a resume compare. tiktoken keeps its BPE files in
  `/tmp/data-gym-cache`, which a reboot can wipe, so real runs read a pinned copy, `/media/arxwn/data0_4tb/datasets/tiktoken_cache`
  (`data.tokenizer_dir` names another): two read-only files named by the sha1 of their URL, `6c7ea1a7e38e3a7f062df639a5b80947f075ffe6`
  (`encoder.json`, 1,042,301 bytes) and `6d1cbeee0f20b3d9449abfede4726ed8212e3aee` (`vocab.bpe`, 456,318 bytes), beside a `cl100k_base`
  file the tasks do not use. Before the run directory is claimed their sha256 are checked against `GPT2_FILES` in
  `train/api/text_tokenizer.py`: a missing or different file is refused by name with the pinned hash, with no fallback to `/tmp` or the
  network, and before tiktoken's loader, which DELETES a cache file whose hash differs. To restore the pin, `cp -n` those two files from a kept
  copy (`/tmp/data-gym-cache` while it exists, or a directory that a `get_encoding("gpt2")` call with a network filled) and check their sha256.
  To give the legacy trainers tiktoken's own cache back after a reboot, copy the two files into `/tmp/data-gym-cache`. Do not point
  `TIKTOKEN_CACHE_DIR` at the pinned directory: it is writable, so that loader could delete a file there; the tasks set it themselves, for one call.
* **The record.** A run writes `task.json` (schema version 2, the seventh record kind) before its first epoch: `seq_len`, `encoding`,
  `n_vocab`, `vocab_size`, `eot_id`, `pad_id`, `tokenizer` (the digest), `tokenizer_files`, `tokenizer_dir` (if set: `predict` reads the BPE files there, or from
  the pinned copy when it is gone) and `output` (`next_token_logits`); a resume compares `seq_len`, `encoding`, `vocab_size` and `tokenizer`, and the corpus digest (`corpus_sha256`).
* **`predict`**: `python -m train predict model=results/lm_synthetic data=documents.jsonl out=predictions.json` reads one `.txt` file (a
  document per line) or one `.jsonl` file (a `{"text": ...}` object per line) and writes one JSON file, last, with per document `n_tokens`,
  `mean_nll` (nats per predicted id), `perplexity` and `next_tokens` (the five most likely ids after the last, each with `token`, `text` and
  `probability`). It scores by the training windows' rule: the ids and an end-of-text id are cut into consecutive windows of `seq_len + 1`,
  the first id of a window is context only, a short last window is padded and scored on its real positions, so a document that is exactly
  one window gets the `val_loss` Keras reports for it. It generates no text.
* **`export`**: `python -m train export model=results/lm_synthetic out=lm.onnx format=onnx` writes `keras`, `saved_model`, `tflite` or
  `onnx` at the trained `seq_len` only (another length, and a `vocab_size` of 2^24 or more, are refused by name before a file is written).
  The file takes float32 token ids `(batch, seq_len)`, each a whole number written as a float (`3.0`, not `3`; the model casts in its graph,
  exact below 2^24 = 16,777,216), right-padded with the pad id, and returns the raw logits `(batch, seq_len, vocab_size)`. Every cell
  converts, and the tflite check feeds valid ids (a file wrong only above id 0 is refused). Measured on the CPU on the trained 64-wide run
  above, each file is within 1.5e-6 of the largest logit (`keras` 0.0, `saved_model` 1.4e-6, `tflite` 1.5e-6, `onnx` 1.0e-6), where the
  export check and its tests allow 1e-4.
* **What is refused, and the message.** Before the run directory is claimed (exit 2, nothing claimed) unless said:

| Case | Message |
|---|---|
| a family of another task | `Invalid value for 'model': the family 'vit' trains image_classification, not 'language_model_pretraining'; the families of 'language_model_pretraining' are gpt2_lm` |
| `data.seq_len` above the position table | `Invalid value for 'data.seq_len': 1024 is above the 512 rows of the position table of gpt2_lm/tiny (max_seq_len), so the model cannot be built at it; lower data.seq_len, or raise model_args.max_seq_len` |
| a tokenizer directory that is missing, or holds a file of another hash | `Invalid value for 'data.tokenizer_dir': '<dir>' is not a directory; the tokenizer reads its BPE files from it (the pinned copy is /media/arxwn/data0_4tb/datasets/tiktoken_cache)`; `... '<dir>/6c7ea1a7e38e3a7f062df639a5b80947f075ffe6' has sha256 <found>, not the pinned 196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783: it is not the file this tokenizer was built from ...` |
| `imdb_reviews` with no TFDS records | `Invalid value for 'data.dataset': imdb_reviews reads the TFDS records under '<dir>/imdb_reviews/plain_text', and none are there (TFDS directory '<dir>' from $TFDS_DATA_DIR); nothing is downloaded. Set TFDS_DATA_DIR to the directory that holds imdb_reviews/` |
| `init` from another tokenizer or vocabulary | `Invalid value for 'init': gpt2_lm sizes its weights by the model's vocabulary size and the tokenizer (data.tokenizer, as its digest); the source trained at 101 and <digest>, this run asks for 50261 and <digest>` |
| `init` from another family or task | `Invalid value for 'init': tirex (time_series_forecasting) cannot seed gpt2_lm (language_model_pretraining); gpt2_lm takes weights from gpt2_lm (language_model_pretraining)` |
| after the claim: fewer train windows than a batch | `Invalid argument for the data loader: the train stream holds 8 rows per epoch, fewer than one batch of 16: lower the batch size, raise data.max_samples, or lower the validation share. The run directory <out> was claimed before this failed, ...` (a selection or test part with no window is refused at the same point) |

* **Limits.** The corpus lives in memory, so there is no Wikipedia-scale run through this command (`train.gpt2.pretrain` stays for that), and
  `data.max_samples` caps the test split too, so a capped run's test score is on fewer documents. Only the built-in corpora and the two
  tokenizers are offered. The recipe's numbers are starting values, not tuned: what they give is in "Measured: the language gate" below. The equalities claimed here (the same `val_loss` across passes, epochs and a resume; the
  batches of a resume) were measured on the CPU only.

**`text_classification`** (plan 7806a290, Phase 4i, second half): trains a BERT or a GPT-2 as a classifier of labelled texts. `out`, `model` and
`data.dataset` are required. It is built and tested on a CPU, and **its GPU gate has run** (its numbers are in the block that ends this section).

```bash
python -m train list_models task=text_classification
python -m train text_classification     # every key of the task, its type and default
# offline and CPU-sized: the synthetic labelled bank read as characters, a 64-wide model of 2 blocks
python -m train text_classification out=results/cls_synthetic model=gpt2/tiny data.dataset=synthetic data.tokenizer=ascii95 \
    data.seq_len=32 data.max_samples=200 epochs=3 batch_size=16 optim_args.lr=3e-3 \
    model_args.embed_dim=64 model_args.depth=2 model_args.num_heads=2
python -m train text_classification out=results/bert_synthetic model=bert/tiny data.dataset=synthetic data.tokenizer=ascii95 \
    data.seq_len=32 data.max_samples=200 epochs=3 batch_size=16 optim_args.lr=3e-3 \
    model_args.hidden_size=64 model_args.num_layers=2 model_args.num_heads=2 model_args.intermediate_size=128
# the local IMDB reviews with the GPT-2 BPE (needs the pinned tokenizer files and the TFDS reviews: "The tokenizer" of the language section)
python -m train text_classification out=auto model=gpt2/tiny data.dataset=imdb_reviews data.tokenizer=gpt2 data.seq_len=256 epochs=8
```

```python
from train.api import train_text_classification
result = train_text_classification(out="auto", model="gpt2/tiny", data={"dataset": "imdb_reviews"})
```

* **Families** (`train/api/text_models.py`). `bert` and `gpt2` train this task only: a family of another task given here, `gpt2_lm` included, exits
  2 naming these two, and the other ten tasks refuse `bert` and `gpt2` the same way. `model` has no default: `bert` is the library's encoder
  classifier the phase assumed, and `gpt2` the only one a language-model run can seed (`init`, below). Both are FUNCTIONAL `keras.Model`s: float32
  token ids in, a cast to int32 inside the graph, the library backbone (a layer named `bert_backbone` or `gpt2_backbone`, the key `init` transfers
  by) and the library's sentiment head (`task_head`), the logits of the classes out; `compile` and `fit` are the stock ones. `bert` is read at the
  `[CLS]` position, its attention mask derived inside the graph from the pad id; `gpt2` at the last position the pad id leaves, so a right-padded
  row answers as its text does (a test pads one text to two lengths and holds the logits equal). The variants of `bert` are the keys of
  `BERT.MODEL_VARIANTS`: `tiny` (256 wide, 4 blocks, 4 heads), `small` (512, 6, 8), `base` (768, 12, 12) and `large` (1,024, 24, 16), each with a
  position table of 512 rows; those of `gpt2` are the language section's. The vocabulary, the pad id and the `[CLS]` id are the tokenizer's, so
  `model_args` cannot set them, nor the head and its pooling (`include_top`, `task_config`, `head_config_overrides`), nor, for `gpt2`, the keys of a
  language-model head (`tie_word_embeddings`, `head_type`, ...): each is refused by name.
* **Recipe** (`CLASSIFIER_RECIPE`, both families): AdamW at 3e-4, weight decay 0.01, 1 warmup epoch, cosine decay over the whole run, a global
  gradient clip of 1.0, batch 32, 8 epochs, patience 4. No run measured the recipe until the language gate: its numbers are in "Measured: the language gate" below, `run.log`
  carries a recipe notice that names that block and says what the bar is (the majority-class share of the selection split plus three binomial standard errors of it), and the gate reported what the numbers give, with no tuning.
* **Keys of the task** (`python -m train text_classification` lists all, with their help; the shared groups and top-level keys mean what they mean
  for the other tasks, and `data` is the language task's `TextData`). `data.dataset` is required: `synthetic` (an offline labelled bank: 60 percent
  class `neg`, each text with cue words of its class) or `imdb_reviews` (the local TFDS reviews, `neg` 0 and `pos` 1, never downloaded).
  `transform_args` has no key (the token ids are the data) and there is no `loss_args` group.

<!-- keys-of: text_classification -->
| Key | Default | Read at |
|---|---|---|
| `data.format` | `"builtin"` | `TextData`; the only value |
| `data.tokenizer` | `"gpt2"` | `tokenizer_spec`, `check_tokenizer_dir` (before the claim), `text_data.open_tokenizer`; `ascii95` or `gpt2`; the pinned BPE files and their restore are the language section's, and the record holds the digest that `init` and a resume compare |
| `data.tokenizer_dir` | `null` | `check_tokenizer_dir` (before the claim), `open_tokenizer`: where the two BPE files are, which `predict` reads there too (the record's `tokenizer_dir`, or the pinned copy when that directory is gone and the pinned files hash to the record's); null is the pinned copy; refused for `ascii95` |
| `data.seq_len` | `256` | `check_text_window` (at most the position table, before the claim), `text_data.encode_rows` (a row is `seq_len` ids) |
| `data.validation_split` | `0.1` | `text_data.class_split`: the share of the train DOCUMENTS held out to select the best epoch |
| `data.max_samples` | `null` | `text_data.corpus_documents` (the language row's rule); `debug_args.smoke` sets 512 when null |
| `metric_args.watch_metric` | `"auto"` | `ClassifierMetricArgs.problems`, `fit_callbacks.build_callbacks`; auto is `val_accuracy`, the only value accepted |
| `metric_args.watch_mode` | `"auto"` | the same path; auto is `max`, the only value accepted |

  `debug_args.smoke` runs one epoch and applies no bar. `analysis_args.conformal_alpha` is refused and `precision` other than `float32` was not run.
* **The data and the rows.** The corpus is tokenized once into memory (IMDB: 25,000 train and 25,000 test reviews, 12,500 of each class in each,
  20,589 of the 50,000 longer than the 255 ids a row keeps at 256; at the defaults, gpt2 with batch 32 and seed 42: 22,502 train rows, 703 steps an
  epoch, 2,498 selection rows, 79 batches, and 25,000 test rows). The train reviews are split by DOCUMENT with the language task's rule, so for one
  seed and one `data.validation_split` the two tasks select the same documents (a test holds it); the corpus's own test reviews are scored once,
  after `fit`. A row is `[CLS]`, the first `seq_len - 1` ids of the review and the pad id up to `seq_len`: a longer review loses its tail. Epoch `e`
  puts the train rows, each with its label, in an order keyed on sha256 of `(seed, e, row)` by ONE index array, so a row never trains under another
  review's label (a test follows a labelled row through every epoch); batch `i` is a function of `(seed, i)` and the selection and test rows are
  fixed, so `val_accuracy` is a function of the weights alone. A resume continues the stream at the settled step, as the language task's does (the
  task sets `resume_stream_exact`, so the four sentences about a resume from a copy taken inside an epoch say so for it too).
* **The bar is the share plus a margin.** `success_value` is the highest `val_accuracy` of the selection rows and `success_threshold` the share of their
  majority class, counted from their labels, plus three binomial standard errors of that share on those rows, `3 * sqrt(share * (1 - share) / rows)`, at
  most half the way to 1.0 (so the bar is attainable). IMDB: `pos` is 1,256 of the 2,498 selection rows above, so 0.5028 + 0.0300 = 0.5328, which a model
  that guesses clears in 0.44 percent of 8-epoch runs (the bare share let 97.9 percent through); the 19 selection rows of the first command above hold 12
  `neg` and 7 `pos`: 0.6316, a margin capped at 0.1842, a bar of 0.8158. The bar is STRICTLY above it, in float32 and with no band: a model that answers one
  class to every row scores the share to the last bit and misses it, and under `init` the best value must also beat the loaded weights' epoch-zero accuracy.
  Met is exit 0, missed exit 1. It says the model learned something, not how much: the gate below reports each arm's best `val_accuracy`, the accuracy of
  its best checkpoint on the test reviews (`test_metrics_best`), the share and the margin. `results_summary.json` holds `baseline` (the class, its share,
  `margin`, `standard_errors`, `rows`), `class_counts` and `documents` by part, `corpus_sha256`, `truncated_documents` and `stream`.
* **The record.** A run writes `task.json` (schema version 2, the eighth record kind) before its first epoch: the language record's `seq_len`,
  `encoding`, `n_vocab`, `vocab_size`, `eot_id`, `pad_id`, `tokenizer`, `tokenizer_files` and `tokenizer_dir`, then `cls_id`, `class_names`, `layout`
  (`cls_head_pad`: a row is `[CLS]`, the head of the text, pad) and `output` (`logits`); a resume compares `seq_len`, `encoding`, `vocab_size`,
  `tokenizer` and `class_names`, and the corpus digest. The `init` block rides in it, so a resume reports it without opening the source.
* **`predict`**: `python -m train predict model=results/cls_synthetic data=reviews.jsonl out=predictions.json` reads one `.txt` file (a document per
  line) or one `.jsonl` file (a `{"text": ...}` object per line), as the language task does, and writes one JSON list, last, of `{"index", "labels",
  "scores"}` per document: the class names best first and their softmax probabilities (the image classifier's shape). A text becomes a row by the
  function that made the training rows, so a text longer than `seq_len - 1` ids loses its tail, with no word in the file; an empty line is refused
  by its number.
* **`export`**: `python -m train export model=results/cls_synthetic out=cls.onnx format=onnx` writes `keras`, `saved_model`, `tflite` or `onnx` at
  the trained `seq_len` only (another length, through the Python function's `input_shape`, and a `vocab_size` of 2^24 or more, are refused by name
  before a file is written). The file takes float32 token ids `(batch, seq_len)`, each a whole number written as a float, in the row layout above,
  and returns the raw logits `(batch, classes)` in the order of `class_names` in `<out>.task.json`, with no softmax. No cell is refused: a test
  converts each of the 16 (both families, a tiny build and a build at the 50,261-id vocabulary, four formats) and holds the file within the export
  check's tolerance of the model on valid rows. Measured on the CPU on the trained 64-wide run above, each file is within 3.4e-7 of the model's
  largest logit, 1.15 (`keras` 0.0, `saved_model` 2.6e-7, `tflite` 3.4e-7, `onnx` 1.0e-7), where the check allows 1e-4.
* **What is refused, and the message.** Before the run directory is claimed (exit 2, nothing claimed) unless said; a tokenizer directory that is
  missing or holds a file of another hash, and `imdb_reviews` without TFDS records, are refused as in the language section:

| Case | Message |
|---|---|
| a family of another task, `gpt2_lm` included | `Invalid value for 'model': the family 'vit' trains image_classification, not 'text_classification'; the families of 'text_classification' are bert, gpt2`; and `gpt2` under the language task: `... 'model': the family 'gpt2' trains text_classification, not 'language_model_pretraining'; the families of 'language_model_pretraining' are gpt2_lm` |
| `data.seq_len` above the position table, or below 2 | `Invalid value for 'data.seq_len': 1024 is above the 512 rows of the position table of bert/tiny (max_position_embeddings), so the model cannot be built at it; lower data.seq_len, or raise model_args.max_position_embeddings`; `Invalid value for 'data.seq_len': a row is [CLS] and at least one token, expected an int of at least 2, got 1` |
| `init` from a language-model run into `bert` | `Invalid value for 'init': gpt2_lm (language_model_pretraining) cannot seed bert (text_classification); bert takes weights from bert (text_classification)` |
| `init` from another tokenizer or vocabulary | `Invalid value for 'init': gpt2 sizes its weights by the model's vocabulary size and the tokenizer (data.tokenizer, as its digest); the source trained at 101 and <digest>, this run asks for 50261 and <digest>` |
| `init` from a classifier run into the language task, or from `bert` into `gpt2` | `Invalid value for 'init': gpt2 (text_classification) cannot seed gpt2_lm (language_model_pretraining); gpt2_lm takes weights from gpt2_lm (language_model_pretraining)`; `... 'init': bert (text_classification) cannot seed gpt2 (text_classification); gpt2 takes weights from gpt2 (text_classification) or gpt2_lm (language_model_pretraining)` |
| a key of `gpt2`'s language-model head | `Invalid value for 'model_args.tie_word_embeddings': tie_word_embeddings is not offered by 'gpt2' (it ties the language-model head to the embeddings, and a classifier has no language-model head), got False` |
| `metric_args.watch_metric` other than `val_accuracy`, `analysis_args.conformal_alpha` | `Invalid value for 'metric_args.watch_metric': expected auto or 'val_accuracy', got 'val_loss'; ...`; `Invalid value for 'analysis_args.conformal_alpha': a conformal prediction set is the image classifier's calibrated set, which a text_classification run does not produce; ...` |
| after the claim: a part with no document of a class, or fewer train rows than a batch | `Invalid argument for the data loader: the selection documents (1 of them) hold no document of class 0: the majority share and the accuracy would be about fewer classes than the model has; raise data.max_samples or change data.validation_split. The run directory <out> was claimed before this failed, ...`; `Invalid argument for the data loader: the train stream holds 72 rows per epoch, fewer than one batch of 128: ...` |

* **Limits.** As the language task's (the corpus lives in memory, `data.max_samples` caps the test split too, only the built-in corpora and the two
  tokenizers are offered, the equalities were measured on the CPU only), and: two classes, `neg` and `pos`; `predict` has no `top_k` or `threshold`
  (a Python caller slices the lists); the analysis is data-free, with no calibration, conformal or information-flow report; the recipe's numbers
  are starting values, not tuned, and what they give is in "Measured: the language gate" below.

<!-- language-gate:begin -->
**Measured: the language gate** (plan 7806a290: `language_model_pretraining` on the IMDB reviews, then `text_classification`
from that run and from scratch, and `predict` and `export` of both). Run on the code HEAD
`93512320402070ab62a0c262f32517b2f976f202` of the branch `train-api/phase-4i` (the commits after it change under `src/` only
this README and 0 files under `tests/`), one job at a time, at the recipes' rates and seed 42: no optimizer key and no batch key
is on any command line, so the batch is 16 for the language model and 32 for the classifiers. The four training runs ran on an
NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, no `--gpu`), `predict` and `export` on the CPU. Each log names the HEAD and
the worktree `src` as the origin of `dl_techniques` and `train`; the three pinned tokenizer files and the language run's
`best_model.keras` kept their sha256 through every job. With none of the new rows used nothing changed: three CPU reference runs
(API classification, the legacy convnext trainer, API segmentation) reproduce the runs recorded before Phase 4g exactly
(`GOLDEN: EXACT for api, convnext, seg`), the `checkpoint` key that Phase 4g renamed `init` aside. Before those, the same night
ran this work's targeted tests on the CPU at that HEAD: 109 pytest commands, which overlap (a file run whole and again by
selector, or named by more than one command), so 5,577 test executions (5,573 passed, 4 skipped, none failed) of 5,320 distinct
tests, of which 5,316 passed and 4 were skipped, and 108 of 108 planted mutants made their tests fail (0 survived, 0 specs
stale, not run), so the Phase A verdict was PASS. Every one of the gate's 70 claims holds (9 further checks, marked extra in
`plans/plan-*-7806a290/scratch_gate/gate_numbers.md`, hold too). A first night (`p4i_gate_<arm>_37e2697b`) found 2 holes in
tests (planted faults that no test caught) and a wrongly defined claim (it read the typed `optim_args` from `config.json`, which
holds the resolved ones, where the request as typed is `config_requested.json`, so 4 runs counted as misses): both were fixed,
and the 4 run directories of that night remain in `results/`. The predictions below are reported apart. Every number is read by
script from the runs' own files and the night's logs. Step is the median epoch after the first over its steps, peak memory
TensorFlow's GPU allocator peak. The bar of a classifier is the majority-class share of its selection split (0.5028) plus its
margin (0.0300), three binomial standard errors of the share capped at half the way to a perfect score, so the table reports
each arm's best `val_accuracy` and the accuracy of its best checkpoint on the test reviews beside it.

| Arm | Run | Init | Bar | Loaded weights at epoch zero | Best (epoch of) | Test (best checkpoint) | Verdict | Step | Peak memory | Wall |
|---|---|---|---|---|---|---|---|---|---|---|
| `lm_imdb` | `gpt2_lm/tiny`, imdb_reviews, the `gpt2` tokenizer (50,261 ids), windows of 256, 12 epochs | - | `val_loss` below min(unigram 7.1161, untrained 10.8626) | - | 4.4454 (9 of 12) | 4.5678 (loss) | met, exit 0 | 27.3 ms | 2,575.6 MiB | 722 s |
| `cls_gpt2_init` | `gpt2/tiny`, imdb_reviews, 8 epochs, from `lm_imdb` | `cross_task`, `same_split`: copied 54, reset 8, dropped 0 | `val_accuracy` above 0.5328 and above the loaded weights | 0.5380 | 0.8719 (1 of 5) | 0.8526 | met, exit 0 | 19.5 ms | 1,040.6 MiB | 198 s |
| `cls_gpt2_scratch` | `gpt2/tiny`, imdb_reviews, 8 epochs | - | `val_accuracy` above 0.5328 | - | 0.8603 (2 of 6) | 0.8291 | met, exit 0 | 18.1 ms | 1,038.1 MiB | 209 s |
| `cls_bert_scratch` | `bert/tiny`, imdb_reviews, 8 epochs | - | `val_accuracy` above 0.5328 | - | 0.8655 (2 of 6) | 0.8219 | met, exit 0 | 20.4 ms | 1,307.2 MiB | 223 s |

**The language model.** `lm_imdb` trained 12 epochs of windows of 256 ids over the 22,502 train documents that the split left it
(26,328 windows; 2,498 documents and 2,920 windows select the best epoch, 28,581 windows score the test reviews). Its best
`val_loss` 4.4454 at epoch 9 is below the unigram's 7.1161 and the untrained 10.8626: a perplexity of 85.24 on the selection
windows against the unigram's 1,231.60 (0.069 of it) and 96.34 on the test windows. The prediction written before the run, at
least 30 percent below the unigram's perplexity (a ratio of at most 0.7), held.

**The classifiers.** `cls_gpt2_init` started from `lm_imdb`: copied 54 weights path for path, reset the 8 of its head and
dropped 0, the counts of the production-order census at the gate's geometry (54 weights in the source, 62 in the target),
relation `cross_task`, split `same_split`. Its loaded weights scored 0.5380 at epoch zero, its best `val_accuracy` was 0.8719
and its test accuracy 0.8526. `cls_gpt2_scratch` reached 0.8603 (test 0.8291) and `cls_bert_scratch` 0.8655 (test 0.8219).
**Predictions** (written before the runs; reported, not counted among the claims): the init arm's best `val_accuracy` on the
selection split was above the scratch arm's and its test accuracy above the scratch arm's, so the prediction that it would be
above held; nothing was tuned or run again. The BERT arm had no prediction: it is reported next to the two `gpt2` arms (the plan
flagged the assumption that a BERT classifier is the family wanted).

**`predict` and `export`** of both runs, on the CPU: 22 checks, all holding. `predict` on the first 8 IMDB test reviews (2,211
tokens in all) gave the language model's `mean_nll` of every review within 1e-4 of an independent float64 computation from the
run's best model on the same windows (largest gap 0.0) and of the loss the run compiled with (largest gap 5.4e-7); `export`
wrote 8 files, the four formats of each run, each answered the same reviews within the check's bound, 1e-4 times the largest
absolute value (25.26 for the language model, 2.109 for the classifier). The largest absolute difference from the model's own
output, in the order `keras`, `saved_model`, `tflite`, `onnx`: 0.0, 3.5e-5, 5.7e-5, 1.0e-4 for `lm_imdb` and 2.4e-7, 5.7e-7,
9.5e-7, 1.3e-6 for `cls_gpt2_init`. The first night added only `p4i_gate_<arm>_37e2697b` and this one only
`p4i_gate_<arm>_93512320` run directories to `results/`, and nothing was removed: it held 21 entries before the first night, 25
before this one and 29 after it.
<!-- language-gate:end -->

**`beit_tokenizer`** (plan fa94f59c, Phase 4j): trains the BEiT stage-0 tokenizer, the library `VQVAERotationTrick` that `beit_mim` loads as its frozen tokenizer, to
reconstruct CIFAR-10 or Imagenette images through a codebook: one code per `data.patch_size` x `data.patch_size` cell, so the code grid is `transform_args.image_size /
data.patch_size` on a side. `out`, `model` and `data.dataset` are required. It is built and tested on a CPU, and **its GPU gate has run** (its numbers are in the block that ends this
section).

```bash
python -m train list_models task=beit_tokenizer
python -m train beit_tokenizer                 # every key of the task, its type and default
python -m train beit_tokenizer out=results/beit_tok_smoke model=vq_vae_rotation/small data.dataset=cifar10 debug_args.smoke=true
python -m train beit_tokenizer out=results/beit_tok_c10 model=vq_vae_rotation/small data.dataset=cifar10 epochs=5
```

```python
from train.api import train_beit_tokenizer
result = train_beit_tokenizer(out="auto", model="vq_vae_rotation/small", data={"dataset": "cifar10"}, epochs=5)
```

* **Family and recipe** (`train/api/tokenizer_models.py`). `vq_vae_rotation` trains this task only: a family of another task given here exits 2 naming the families of this
  one, and the other ten tasks refuse `vq_vae_rotation` the same way. The library has no named scales, so the one variant is the API's, `small`: 128 hidden channels, 2
  residual blocks and an embedding of 32 (the legacy trainer's defaults), 2,004,003 parameters in 47 weights at 32 px with 512 codes. The model is the class itself, with its
  own `train_step` and `test_step`: the task adds no step and compiles with no loss and no metric, because the file it saves must be the `VQVAERotationTrick` that `beit_mim`
  loads. Six `model_args` are offered (`num_embeddings`, `embedding_dim`, `hidden_channels`, `num_res_blocks`, `commitment_cost`, `use_ema`), 4 are given by the task and 15
  more are refused by name before the claim, each with its reason (`kmeans_init` and `dead_code_threshold`, the remedies for a collapsed codebook, because no run measured
  them through this task; `encoder` and `decoder`, which the task builds); a census holds the three tables equal to the constructor's signature. Every offered key is held, before the
  claim, to the type its constructor declares, and a bool is no int and no float: a width or an embedding size that is not a positive int, a count of residual blocks that is not an
  int, a commitment cost that is not a number of at least 0 and a `use_ema` that is not `true` or `false` in lowercase are refused (the command line keeps `False` or `no` as text,
  which the library reads as true and builds the opposite model; a count of residual blocks under 0 builds as none and is left alone). The recipe is the legacy
  trainer's, held equal by a test that reads its `TrainingConfig`: AdamW at 5e-4, weight decay 0.05, 2 warmup epochs, cosine decay over the whole run to 0.01 of the peak, a
  global gradient clip of 1.0, batch 32, 50 epochs, patience 15; the command above passes `epochs=5`, as the lost tokenizer below had. The geometry follows the dataset: `cifar10` is 32 px at patch 4 (grid 8 x 8,
  512 codes) and `imagenette` is 224 px at patch 16 (grid 14 x 14, 8,192 codes). The `cifar10` row is the pairing every `beit_mim` gate used, not the legacy command line's (a
  down-sample of 8, a 4 x 4 grid that `beit_mim` refuses at its patch of 4, and 8,192 codes); the `imagenette` row is the legacy default at its geometry, which no run in
  this repository had trained before the gate below (the recipe notice in `run.log` points at the block "Measured: the tokenizer gate", which holds what the 4j gate measured on Imagenette). Whether
  this recipe reaches the floor below with a linear decoder is what the gate block below measured, once on each dataset; the bar still says it, run by run.
* **Keys of the task** (`python -m train beit_tokenizer` lists all, with their help; the shared groups and top-level keys mean what they mean for the other tasks). `data.dataset`
  is required (`cifar10` or `imagenette`); `transform_args` is the `pretrain` task's group (the image size and the augmentation of the TRAIN stream); there is no `loss_args` group.

<!-- keys-of: beit_tokenizer -->
| Key | Default | Read at |
|---|---|---|
| `data.format` | `"builtin"` | `TokenizerData`; the only value |
| `data.validation_split` | `null` | `BeitTokenizerTrainer.build_data`, then `tokenizer_data.load_tokenizer_batches`; null is the loader's 0.1 |
| `data.max_samples` | `null` | the same path (the test split is never capped); `debug_args.smoke` sets 512 when null |
| `data.patch_size` | `"auto"` | `TokenizerData.resolve_auto`, `check_geometry` (a power of 2, at least 2, that divides `transform_args.image_size`, before the claim), `BeitTokenizerTrainer.build_model`; auto is 4 for cifar10 and 16 for imagenette |
| `transform_args.image_size` | `"auto"` | `BeitTokenizerTrainer.describe_data`, `BeitTokenizerTrainer.build_data`; auto is 32 for cifar10 and 224 for imagenette |
| `transform_args.augment` | `true` | `BeitTokenizerTrainer.build_data`: flip and pad-crop of the TRAIN stream only |
| `metric_args.watch_metric` | `"auto"` | `TokenizerMetricArgs.resolve_auto`, `fit_callbacks.build_callbacks`; auto is `val_reconstruction_loss`, the only value accepted (`val_loss` carries the quantizer's terms, which a constant image's score has none of) |
| `metric_args.watch_mode` | `"auto"` | the same path; auto is `min`, the only value accepted |

  `debug_args.smoke` runs one epoch on at most 512 train samples and applies no bar (`success` and `success_threshold` are null; both parts of the bar are still reported).
  `analysis_args.conformal_alpha` is refused (a conformal set is a set of classes) and so is a `precision` other than `float32` (the quantizer's nearest-code search and its
  codebook update were never measured in half precision); `optim_args.optimizer=sgd` with a positive `optim_args.weight_decay` is refused, because the adapter builds no L2 penalty.
* **The bar has two parts, and both are required.** `success_value` is the lowest `val_reconstruction_loss` of the selection window: the mean over batches of the squared error
  between a standardized image and its reconstruction through the codebook, without the quantizer's terms. (1) It is STRICTLY below `success_threshold`, the smaller of the
  constant image's score and the untrained model's (`epoch_zero`, read from the fit sidecar), in float32 and beyond `forecast_run.tie_band` steps (64 at the 157 selection
  batches of CIFAR-10 at the defaults): a compiled constant model scores a few float32 steps either side of its analytic score, so a bare `<` or `<=` would call one a success.
  The baseline is the lower of the best per-channel constant and the in-sample mean image of the selection images, in the metric's own mean over batches: 1.0049 and 0.9874 on
  the CIFAR-10 selection split (5,000 rows of seed 42), so the baseline is the mean image's. (2) The codes the BEST weights give to every position of every selection image (5,000 images x 64 cells = 320,000 positions), counted once after `fit` by one eager pass, meet
  TWO floors. The pooled perplexity is at least the floor of 64 effective codes: the one definition `beit_mim` refuses by (`pretrain_run.usage_meets_floor`, "The usage floor"
  above). At 32 px and patch 4 the grid has 64 cells, so a code that is the cell index and nothing else, whatever the image, has a pooled perplexity of exactly 64 and meets it.
  The PER-CELL perplexity, exp of the mean over the grid's cells of the entropy of each cell's codes (`tokenizer_data.per_cell_usage`), is at least 8 (`tokenizer_data.MIN_PER_CELL_PERPLEXITY`):
  that code is worth 1 per cell, the cell index plus one image-wide bit 2 and two bits 4, and the two 750-step linear-head arms of the probe that chose the decoder were worth
  36.07 and 46.53 per cell (39.04 and 51.73 pooled; the lost 4h tokenizer's per-cell number died with its file, at least 5.5 by the entropy bound on its pooled 354.8 over 64 cells). 8 is the power of 2 nearest the geometric
  mean of 2 and 36.07: 4 times above the best code that carries one bit and 4.5 times under the trained arms. A constant model, a collapsed codebook, a code that describes position
  only and a tokenizer that meets one part only each miss: exit 1, the run kept, and `results_summary.json` says which (`reconstruction` with `beats_bar`, `codebook_usage` with
  `meets_floor` and `per_cell_meets_floor`, the two perplexities beside `baseline`, `epoch_zero` and `selection`). A selection split of fewer positions than the pooled floor cannot show it
  and is refused by name after the data is read (raise `data.max_samples`); one of fewer than 16 images (`tokenizer_data.MIN_PER_CELL_IMAGES`, derived in its comment from the saved codes of the two trained arms) reads the per-cell
  number low (it is at most the number of images, and lower still on a small split for a good tokenizer), so the run says so in a warning when its data is built and reports the
  miss (`data.max_samples` of 160 at the default split of 0.1 is the first that does not warn).
* **`best_model.keras` is the file `beit_mim` takes.** The checkpoint is selected on `val_reconstruction_loss` alone, so `best_model.keras` holds the epoch the verdict judged:
  the bar and `codebook_usage` are its weights'. `final_model.keras` is written too and is the last epoch's, which the verdict does not describe (the 4h gate read a
  `final_model.keras`); `beit_mim` loads either, so give it `best_model.keras`. A later epoch that spreads the codes more but reconstructs worse is not the one judged.
* **The decoder's last layer is linear.** The library's auto decoder used to end in a sigmoid, and every tokenizer the legacy trainer made before this change has it. The
  streams are standardized, so 52.0 percent of their pixels lie below 0 and 18.5 percent above 1, out of the `[0, 1]` a sigmoid can give, and the best output confined to
  `[0, 1]` scores 0.5339 on the selection split; 750 steps from the same weights gave `val_reconstruction_loss` 0.1440 and 0.1410 (two seeds) against 0.5778 and 0.5766
  (`src/dl_techniques/models/vision/vq_vae_rotation/README.md` has the rest). A file written before the change carries its sigmoid decoder in its own config and loads
  unchanged, with its sigmoid, and `beit_mim` takes it as before; a tokenizer made now has other codes than every earlier one.
* **The record, `predict` and `export`.** A run writes `task.json` (schema version 2, the ninth record kind) before its first epoch: `input_size`, `channels`, `normalize`,
  `mean`, `std`, `patch_size`, `num_embeddings` and `output` (`code_ids`); a resume compares the six from `input_size` to `patch_size`. `predict model=<run> data=<image or
  directory> out=<new directory>` writes one int32 `.npy` of shape `(8, 8)` per image (the code of each cell, row-major; the image is resized to the trained side) and LAST
  `index.json`. `export` writes image to code ids (standardized pixels `(batch, 32, 32, 3)` in, int32 `(batch, 8, 8)` out) at the trained size only, in `keras`,
  `saved_model`, `tflite` and `onnx`; all four convert. Measured on the CPU: 4 models (the 2,004,003-parameter default and one of 23,819, each untrained and trained) x 4
  formats, 720,896 positions compared with Keras's, none differs; through the real command line 8 cells (32,768 positions) equal `predict`. The limit is the argmin's: a
  position whose two nearest codes are within float32 rounding of each other can take the other code in a file of another runtime. Exact duplicates take the lowest in every
  format; a codebook BUILT to be all pairs 1e-7 to 1e-4 apart differs from Keras at 0.01 to 12.4 percent of the positions in the SavedModel, TFLite and ONNX files (the tflite export compares
  128 positions with Keras's and refuses a file that differs there, so it sees such a flip by chance only). No trained tokenizer showed it, and the export note says it. The `keras` file holds a layer of the `train` package (`TokenizerCodes`), so it loads only where `train` is importable. 720,896 positions, 23,819 parameters and 12.4 percent are recorded measurements of this phase's export probe, which no test repeats (the tests hold the cells and the limit, not these counts).
* **`init`** takes a `beit_tokenizer` run only. The row fixes the input channels, the image size, the patch and the codebook size: another one is refused before the claim,
  naming both values. A width, a depth, an embedding size or an EMA codebook that differs is no key of the record, and the engine refuses it after the claim (complete or
  raise). Every weight of the default model copies (47 of 47, none reset). **The image size is refused by policy, not by shape, and the refusal says so**: a convolutional tokenizer has no weight that
  depends on it, 47 of 47 copy into a 64 px model too (measured), so the sentence is the family row's own (`policy`, below) and not the engine's "sizes its weights by", which would
  be false here; a different size is a different code grid, which `beit_mim` reads, and lifting the refusal is two entries of the family row (the `fixed` tuple and the `policy` entry) and its census test. Epoch zero is the
  LOADED weights' `val_reconstruction_loss` and the threshold `min(baseline, loaded)`, still strictly below: a fine-tune that moves no weight misses on the reconstruction part.
  A `beit_mim` run is no `init` source of a tokenizer, and a tokenizer is none of `beit_mim`'s (it takes `model_args.tokenizer_checkpoint`).
* **The tokenizer of the Phase 4h gate is lost.** The `beit_source` and `beit_mim_from_beit_mim` arms of the 4h gate read `results/p4d_tokenizer_cifar10_e5/final_model.keras`, made by
  the legacy trainer. It is gone (74 of the 95 run directories of `results/` vanished on 2026-11-24, cause unknown, and the backup taken that day holds only the 21 that were left), and its sha256,
  `cdb578c78471b4198b502401c9c0db153f613df8816dc96b20ab66bb1bdfd3f8`, survives only in the `task.json` of those two runs. The rows of the 4h gate stay as evidence about THAT file.
  A tokenizer trained now has another sha256 (a GPU run is not bit-reproducible, and the decoder is linear now), so the 4h figures (`val_loss` 3.7778 and 3.6336, the unigram
  bar 5.8716, the perplexity 354.8) are NOT reproduced by a `beit_mim` run on it.
* **What is refused, and the message.** Before the run directory is claimed (exit 2, nothing claimed) unless said; a message quoted with `<run>`, `<out>` or `...` is abbreviated there, and each piece between those marks is the code's own, in that order:

| Case | Message |
|---|---|
| a family of another task | `Invalid value for 'model': the family 'vit' trains image_classification, not 'beit_tokenizer'; the families of 'beit_tokenizer' are vq_vae_rotation` |
| a patch that is not a power of 2 | `Invalid value for 'data.patch_size': 3 is not a power of 2: the encoder is a stack of stride-2 convolutions, so one code can only describe a cell whose side is a power of 2 (transform_args.image_size is 32); the patch must be a power of 2, at least 2, that divides the image side` |
| a patch of 1 | `Invalid value for 'data.patch_size': 1 is below 2: the encoder is a stack of stride-2 convolutions, so a patch of 1 leaves it no stage, and this task asks for a code that describes a cell of at least 2 x 2 pixels, not one pixel (transform_args.image_size is 32); the patch must be a power of 2, at least 2, that divides the image side` |
| `model_args.num_embeddings=32` | `Invalid value for 'model_args.num_embeddings': 32 is below the 64 effective codes the bar asks of a tokenizer: a codebook of 32 codes cannot reach a perplexity above 32, so the run could never meet it; expected at least 64, or set debug_args.smoke=true for a run with no bar` |
| `model_args.kmeans_init=true` | `Invalid value for 'model_args.kmeans_init': kmeans_init is not offered by 'vq_vae_rotation' (the k-means warm start is a remedy for a collapsed codebook, and no run of this task measured it; the bar reports a collapse), got True` |
| `model_args.hidden_channels=0` (a value the library rejects after the claim) | `Invalid value for 'model_args.hidden_channels': expected a positive int, got 0` |
| `model_args.use_ema=False` (the library would read the text as true) | `Invalid value for 'model_args.use_ema': expected true or false, in lowercase (the command line keeps any other spelling, such as False or no, as a string, and the library reads a string as true), got 'False'` |
| `init` from another patch, size or codebook | `Invalid value for 'init': vq_vae_rotation sizes its weights by data.patch_size; the source trained at 4, this run asks for 8` (the codebook: `... by the codebook size (model_args.num_embeddings); the source trained at 512, this run asks for 256`; the size, which the weights would copy, is the row's own sentence: `Invalid value for 'init': beit_tokenizer holds transform_args.image_size to the source's by policy, not because a weight depends on it: the source trained at [32, 32], this run asks for [64, 64]; a different size is a different code grid (the image size over data.patch_size), which is what a beit_mim run reads, and every weight of this convolutional tokenizer would copy, so this is the task's choice and not a limit of the weights: it is the policy entry of the family row in train/api/tokenizer_models.py`) |
| `init` from a `beit_mim` run | `Invalid value for 'init': beit_mim (pretrain) cannot seed vq_vae_rotation (beit_tokenizer); vq_vae_rotation takes weights from vq_vae_rotation (beit_tokenizer)` |
| a `beit_mim` run at another patch than its tokenizer run's | `Invalid value for 'model_args.tokenizer_checkpoint': <run>/best_model.keras belongs to the beit_tokenizer run in <run>, which was trained at data.patch_size 4, and this run asks for data.patch_size 8; a beit_mim run reads the code of each patch of its own standardized images, so give a tokenizer trained at this run's values ...` |
| after the claim: `init` from a source of another width | `Invalid argument for the init transfer: Invalid value for 'init': 44 of 47 weights of vq_vae_rotation/small have no source weight of their shape and no declared rule: enc_down_0/enc_down_0_conv1/kernel: target (4, 4, 3, 64) float32, source (4, 4, 3, 128) float32; ... nothing was copied (paths without the model's root). The run directory <out> was claimed before this failed, ...` |

* **Limits.** The recipe is measured with a linear decoder only by the gate's runs below (one 5-epoch run on each dataset, a repeat, a one-epoch control and an `init` run on `cifar10`, one seed): nothing about a longer run or another seed. **The bar does not test locality:** the two floors count
  how the codes vary across images and cells, not whether a code describes its own patch (one image-wide id repeated at every cell, say the image's cluster among 128, has the same
  pooled and per-cell perplexity and meets both: `test_an_image_wide_code_repeated_at_every_cell_meets_both_floors_so_the_floors_do_not_test_locality`), so the reconstruction part, which
  asks only to be strictly below the constant image, is the only evidence of local content. No per-epoch usage reaches the CSV or the history
  (the perplexity is counted once, after `fit`), and the checkpoint is not selected on it. A resume continues a fresh stream, not the unkilled run's next batches
  (`resume_stream_exact` stays false). The equalities claimed (the same `val_reconstruction_loss` across passes, epochs and a resume; the reload gap) were measured on the CPU;
  on a GPU the transposed-convolution engine can differ in the last bits, so the reload gap is reported, never asserted 0. `keras.datasets.cifar10.load_data()`
  rewrites its extracted files on every call, so two processes that read the real CIFAR-10 rows in the same moment can read a half-written batch file (seen once in this phase;
  the files were intact afterwards): start the tokenizer run and any other CIFAR-10 run one after the other.

<!-- tokenizer-gate:begin -->
**Measured: the tokenizer gate** (plan fa94f59c: `beit_tokenizer` on `cifar10`, a control that should miss, a repeat, an `init`
pair, a first Imagenette run, a `beit_mim` run from the new tokenizer, and the refusal, `predict` and `export` on the CPU). Run
on the code HEAD `69d4f7aab8f2593fa7c0218218610cb080c845e1` of the branch `train-api/phase-4j` (the commits after it change
under `src/` only `src/train/AGENTS.md` and `src/train/README.md`, and 2 files under `tests/`:
`tests/test_train/test_api/test_text_classification_task.py` and
`tests/test_train/test_api/test_the_forecasting_docs_state_the_numbers_of_the_code.py`), one job at a time, at the recipes'
rates and seed 42: no optimizer key and no batch key is on any command line, so the batch is 32 for the tokenizer and 32 for
`beit_mim`. The test file `tests/test_train/test_api/test_text_classification_task.py` differs only in that its registration
check no longer pins the task as the last one registered, the one check of the night's Phase A that failed (below). The test
file `tests/test_train/test_api/test_the_forecasting_docs_state_the_numbers_of_the_code.py` differs only in that it pins the
words of the documents that say the tokenizer gate has run, which the block's own commit writes. The six training runs ran on an
NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, no `--gpu`), the refusal, `predict` and `export` on the CPU. Each log names
the HEAD and the worktree `src` as the origin of `dl_techniques` and `train`; the `best_model.keras` and the `final_model.keras`
of `tok_cifar10` kept their sha256 through every job. With none of the new rows used nothing changed: three CPU reference runs
(API classification, the legacy convnext trainer, API segmentation) reproduce the runs recorded before Phase 4g exactly
(`GOLDEN: EXACT for api, convnext, seg`), the `checkpoint` key that Phase 4g renamed `init` aside. Before those, the same night
ran this work's targeted tests on the CPU at that HEAD: 107 pytest commands, which overlap, so 5,568 test executions (5,559
passed, 1 failed, 8 skipped) of 5,177 distinct tests, of which 5,168 passed, 1 failed and 8 were skipped, and 129 of 129 planted
mutants made their tests fail (0 survived, 0 specs stale, not run), so the Phase A verdict was FAIL. The failed test,
`test_the_task_and_both_families_are_registered_and_each_family_trains_this_task_only` in
`tests/test_train/test_api/test_text_classification_task.py`, pinned its task as the last one registered, which this phase's
ninth task made stale; it is the test file named above, changed in the one commit after the gate HEAD, and run again on the CPU
at the block's HEAD it gave 73 passed and 0 failed. Every one of the gate's 90 claims holds (6 further checks, marked extra in
`plans/plan-*-fa94f59c/scratch_gate/gate_numbers.md`, hold too). The predictions below were written before any run and are
reported apart. Every number is read by script from the runs' own files and the night's logs. The bar has two parts, both
required: the lowest `val_reconstruction_loss` of the selection window strictly below the smaller of the constant image's score
(0.9874 for the mean image, 1.0049 for the best per-channel constant) and the untrained model's, AND a perplexity of the best
weights over all selection positions of at least 64 pooled over the positions AND of at least 8 per cell (the exponential of the
mean over the grid's cells of the entropy of each cell's codes). Step is the median epoch after the first over its steps (for
the one-epoch control, its only epoch, which includes the first epoch's tracing), peak memory TensorFlow's GPU allocator peak.

| Arm | Run | Bar | Best `val_reconstruction_loss` (epoch of) | Perplexity: pooled, per cell (distinct codes) | Verdict | Step | Peak memory | Wall |
|---|---|---|---|---|---|---|---|---|
| `tok_cifar10` | `vq_vae_rotation/small`, cifar10, 5 epochs | reconstruction below 0.9874, perplexity at least both floors | 0.0828 (4 of 5) | 393.50, 328.91 (506) | met, exit 0 | 7.1 ms | 1,005.5 MiB | 128 s |
| `tok_cifar10_repeat` | the same command again, 5 epochs | the same bar (0.9874) | 0.0824 (5 of 5) | 358.40, 303.01 (500) | met, exit 0 | 7.0 ms | 1,005.5 MiB | 123 s |
| `tok_cifar10_e1` | the same, 1 epoch | the same bar (0.9874) | 0.1791 (1 of 1) | 27.56, 26.07 (271) | missed, exit 1 | 23.6 ms | 1,005.5 MiB | 77 s |
| `tok_cifar10_init` | 4 epochs from `tok_cifar10` (`same_task`, `same_split`, copied 47) | reconstruction below 0.08279 (the loaded weights 0.08279), perplexity at least both floors | 0.08277 (1 of 4) | 388.59, 325.92 (504) | met, exit 0 | 6.7 ms | 999.4 MiB | 113 s |
| `tok_imagenette` | `vq_vae_rotation/small`, imagenette, 5 epochs (a recipe never run before) | reconstruction below 1.6175, perplexity at least both floors | 0.2616 (5 of 5) | 112.67, 93.67 (692) | met, exit 0 | 73.3 ms | 3,894.5 MiB | 205 s |
| `beit_mim_from_tok` | `beit_mim/beit_tiny`, cifar10, 12 epochs, the tokenizer `tok_cifar10/best_model.keras` | `val_loss` below the unigram bar 5.9887 (untrained 6.2679) | 3.9779 | 398.91 on 119,730 masked positions | met, exit 0 | 43.5 ms | 1,308.2 MiB | 972 s |

**The tokenizer.** `tok_cifar10` met the bar (reconstruction met, pooled floor met, per-cell floor met): best 0.0828 against
0.9874, perplexity 393.50 pooled and 328.91 per cell over its 506 used codes; the independent recomputation from the file
(`check_tokenizer_usage.py`) gives 393.50 pooled and 328.91 per cell for `best_model.keras` and, beside it and not claimed,
368.07 and 310.12 for `final_model.keras` (501 codes). **Predictions** (reported, not counted among the claims): `tok_cifar10`
(best at most 0.1410, perplexity at least the floor and the per-cell perplexity at least its own floor) held; `tok_cifar10_e1`
(perplexity under the floor with the reconstruction part met) held: its reconstruction met, its pooled floor missed, its
per-cell floor met; `tok_cifar10_init` (best below the loaded weights' value beyond the tie band) held: best 0.08277 against the
loaded weights' 0.08279, a gain of 1.3e-5 where the tie band is 64 float32 steps of that value; the best epoch was the first and
no epoch after it improved on it, so what the pair shows is that the loaded weights are a valid start whose first epoch gains a
little, not that more epochs gain more. The repeat of the first command differs from it by 0.0004 in the best value and 35.10 in
the perplexity (reported, not claimed); `tok_imagenette`, whose recipe had never run, met the bar (reconstruction met, pooled
floor met, per-cell floor met) with no prediction written. It fitted the card: the process held at most 8,608 MiB of the card by
the periodic samples of `nvidia-smi` (TensorFlow's allocator peak, in the table, is lower), and its wall of 205 s was far under
the 2,400 s the plan estimated. Nothing was tuned or run again.

**`beit_mim` from the new tokenizer.** `beit_mim_from_tok` read `tok_cifar10/best_model.keras` (its `task.json` names that
file's sha256): best `val_loss` 3.9779 against the unigram bar 5.9887 of the codes, a ratio of 0.6642; the prediction (below 0.8
of the bar, the lost-tokenizer 4h arm having reached 0.6434) held. `beit_mim` counts the tokenizer's usage over the masked
positions it reads, 119,730 of them: 398.91. The 4h rows stay evidence about the lost file and are not reproduced.

**On the CPU.** `beit_mim_refused` (the same command at `data.patch_size` 8 against a tokenizer trained at 4) exited 2 before
any run directory existed, naming both patch sizes. `predict` and `export` of `tok_cifar10` ran 5 commands and 7 checks, all
holding: the code grids of 8 `cifar10` test images (512 positions, 254 distinct codes) equal an independent encoder's at every
position, and so does each of the four exported files. The gate added only `p4j_gate_<arm>_69d4f7aa` run directories to
`results/`, and nothing was removed: it held 29 entries before and 35 after.
<!-- tokenizer-gate:end -->

**`dino`** (plan e3381378, Phase 4k): trains a DINOv1 self-supervised ViT, the library `DINOTrainingModel` (a student, an EMA teacher, two projection heads and
multi-crop views) against the library `DINOLoss` (which keeps its centre inside), on the images of CIFAR-10 or Imagenette, and judges it by a k-NN probe of its features. A
label is read by the probe alone. `out`, `model` and `data.dataset` are required. It is built and tested on a CPU, and **its GPU gate has run** (its numbers are in the block that ends this
section).

```bash
python -m train list_models task=dino
python -m train dino                      # every key of the task, its type and default
python -m train dino out=results/dino_smoke model=dino_v1/tiny data.dataset=cifar10 debug_args.smoke=true
python -m train dino out=results/dino_inette model=dino_v1/tiny data.dataset=imagenette
# the student of that run starts a classifier of its own width and depth (the `init` pair below)
python -m train image_classification out=results/vit_from_dino model=vit/vit_tiny data.dataset=imagenette init=results/dino_inette
```

```python
from train.api import train_dino
result = train_dino(out="auto", model="dino_v1/tiny", data={"dataset": "imagenette"})
```

* **Family and recipe** (`train/api/dino_models.py`). `dino_v1` trains this task only: a family of another task given here exits 2 naming the families of this one, and the other
  nine tasks refuse `dino_v1` the same way. The library's `DINOv1.MODEL_VARIANTS` has five rows and the API offers two: `tiny` (192 wide, 12 blocks, 3 heads)
  and `small` (384 wide, 12 blocks, 6 heads). The default model (`tiny`, 96 px, patch 16, 4 local crops, a 4,096-wide head) has 23,316,864 parameters in 314 weights, the student's 157
  and the teacher's 157. Four `model_args` are offered (`dino_out_dim`, `teacher_temp`, `teacher_temp_final`, `ema_warmup_epochs`), 8 are given by the task and 31 more are refused by
  name before the claim, each with its reason (a knob is offered only where the measurement record names a value for it; `ema_warmup_steps` is a constant of one scale, so the
  warmup is in epochs); a census holds the three tables equal to the constructors' signatures. The recipe is the legacy trainer's, held equal at the shared fields by a test that
  reads its `TrainingConfig` (the epochs, the patience, the crop size, the head's width and the probe's sizes are the differences it lists): AdamW at 5e-4, weight decay 0.04, 10 warmup epochs, cosine decay over the whole run to 0.01 of the peak, a
  global gradient clip of 3.0, batch 32, 60 epochs, patience 70, a 4,096-wide head, 4 local crops, the teacher temperature held at 0.04 and the teacher's EMA warmed up over 1 epoch.
  That is the improved arm of the measurement record (`research/2026_dino_ssl_measurements.md`) with its warmup counted in epochs: its 295 steps were one epoch of one dataset and
  batch, and an epoch of Imagenette is 266 steps at the data protocol of this code. The geometry follows the dataset: `cifar10` is 32 px at patch 4 (grid 8 x 8) and `imagenette` is 96 px
  at patch 16 (grid 6 x 6), the record's scale (the legacy trainer's 224 px was never run). Every view, the local crops too, is rendered at `transform_args.image_size`.
* **Keys of the task** (`python -m train dino` lists all, with their help; the shared groups and top-level keys mean what they mean for the other tasks). `data.dataset` is required
  (`cifar10` or `imagenette`); `transform_args` holds the one key `image_size` (there is no `augment` key: the multi-crop map applies the DINO augmentations itself); there is no `loss_args` group.

<!-- keys-of: dino -->
| Key | Default | Read at |
|---|---|---|
| `data.format` | `"builtin"` | `DinoData`; the only value |
| `data.validation_split` | `null` | `DinoTrainer.build_data`, then `train.common.dino_data.load_dino_batches`; null is the loader's 0.1 |
| `data.max_samples` | `null` | the same path (the test split is never capped); `debug_args.smoke` sets 512 when null |
| `data.patch_size` | `"auto"` | `DinoData.resolve_auto`, `train.api.dino_args.check_geometry` (a power of 2 that divides `transform_args.image_size` and leaves at least 5 tokens per view, before the claim); auto is 4 for cifar10 and 16 for imagenette |
| `data.n_local_crops` | `"auto"` | `DinoData.resolve_auto`, `DinoTrainer.build_model`; at least 1; auto is 4 |
| `transform_args.image_size` | `"auto"` | `DinoTrainer.describe_data`, `DinoTrainer.build_data`; auto is 32 for cifar10 and 96 for imagenette |
| `metric_args.watch_metric` | `"auto"` | `DinoMetricArgs.resolve_auto`, `fit_callbacks.build_callbacks`; auto is `dino_knn_top1_k20`, the only value accepted (a run has no `val_loss`) |
| `metric_args.watch_mode` | `"auto"` | the same path; auto is `max`, the only value accepted |

  `debug_args.smoke` runs one epoch on at most 512 train samples and applies no bar (`success` and `success_threshold` are null; both parts of the bar are still reported).
  Refused before the claim, each by name: `analysis_args.conformal_alpha` (a conformal set is a set of classes), a `precision` other than `float32`, a constant schedule and
  `checkpoint_args.backup_every_steps` (table below); `optim_args.optimizer=sgd` with a positive `optim_args.weight_decay` is refused, because the adapter builds no L2 penalty; and a
  `model_args.ema_warmup_epochs` that is not below the run's `epochs` (the teacher would never start moving and stay at its initial weights for the whole run), for a fresh run and a resume alike,
  except under `debug_args.smoke`: that run is one epoch with no bar, so the recipe's one-epoch warmup leaves its teacher frozen. A warmup below the epochs can still round to every step of the run
  (`ema_warmup_epochs=59.999` at 60 epochs of 266 steps is 15,960 warmup steps of 15,960): that is refused too, once the data has loaded (the epoch's length is known only then) and before the model is
  built, as the sequence's own exit-2 refusal that names the claimed directory; a smoke run is exempt from it as well.
* **The bar has two parts, and both are required.** (1) `success_value` is the best `dino_knn_top1_k20` of the selection window (the checkpoint's epoch, not the mean of the last
  three the legacy record used) and it is STRICTLY above `success_threshold`, `max(baseline, epoch zero) + margin`, in k-NN accuracy units, where `baseline` is the accuracy of
  constant features against the real labels and epoch zero is the untrained model's probe (over six seeds, the baseline and epoch zero ranges are 0.0909 to 0.1110 and 0.2780 to 0.3055 on Imagenette with `tiny`
  on the bank's first construction, 0.0825 to 0.1152 and 0.2727 to 0.2960 on Imagenette with `small` and 0.0840 to 0.1045 and 0.2324 to 0.2578 on cifar10 with `tiny`, both on the shipped bank). No float32
  tie band applies: an accuracy moves in steps of 1 over the queries (1/946 on Imagenette). The margin is 0.050 for Imagenette with `tiny`, 0.085 for cifar10 with `tiny` and 0.045 for Imagenette with `small` (one row per dataset and variant, read only through `margin_row`
  in `train/api/tasks/dino.py`), and each is a function of two measured spreads of a random-init model's probe (`margin_of` in the same file, so a constant cannot move without its arithmetic):
  three times the square root of two times the standard deviation over six seeds (0.0103, 0.0198 and 0.0082, which is 0.0437, 0.0840 and 0.0348), and the 99th percentile of the best of 60
  random-init draws above the epoch-zero value (0.0487, 0.0416 and 0.0433; the bias of a best-of-60 is 0.0206 on average on Imagenette with `tiny`), rounded up to 0.005. On Imagenette the second
  binds with both variants, and the first margin of `tiny`, 0.045, was raised to 0.050 for it, while the small variant's 0.0433 rounds up to 0.045; on cifar10 the first binds; the record's two trained runs gained 0.1426 and 0.1693 on this probe over their zero-step control, about three times the margin.
  (2) At every epoch of the selection window `dino_collapse_flag` is 0 and `dino_teacher_entropy_is_centered` is 1 (a NaN is an offence: the flag misses exactly-zero features and
  never trips on a NaN entropy). A random-init model, a constant-feature model, a collapsed teacher and a run that meets one part only each miss: exit 1, the run kept, and
  `results_summary.json` says which (`bar.part1` and `bar.part2`, with the first offending epoch and its reason, beside `baseline`, `epoch_zero`, `margin`, `best`, `last3_mean`,
  `collapse_max` and `selection`). An `epoch zero` term that is not a finite number (it is read from `fit_state.json`: a hand-edited or damaged file) or a `baseline` term that is not (it is computed from the real labels of the
  bank and the queries and never read from a file, so only the probe's own arithmetic could make it so) has no threshold: the report is refused before any
  scoring naming the term and the training is kept, and the verdict function itself calls it a miss of part 1 and never drops the term.
* **No validation data, and why `evaluate` is never called.** `DINOLoss` moves its centre inside `call`, and Keras calls the loss in `evaluate` and on validation batches, so one
  validation pass would move the centre with a finite loss and a clean exit. The task passes no `validation_data` (the one hook this phase added to the shared sequence,
  `validation_stream`, returns the selection stream for every other task and nothing here), never calls `model.evaluate` or `test_on_batch`, and a spy test counts that the loss's centre moves
  exactly the steps of an epoch. **Epoch zero** is therefore the untrained model's probe computed on the frozen networks directly, with the loss of ONE multi-crop batch through a
  throwaway loss with a zero centre: the run's centre, weights, optimizer step and random state are untouched. `init_scale_warning` is null (a DINO loss at random initialisation is no
  scale test); a non-finite loss is refused.
* **The probe.** Every epoch, at 64 bank batches and up to 32 query batches (2,048 bank rows and 946 query rows, 30 batches, on Imagenette), the student's CLS features of the first
  bank batches of the fit rows vote on the first selection batches, k = 10 and 20, through one compiled feature extractor (3.4 times faster than the eager one with the same votes). It writes seven keys
  into every epoch's logs, so into `training_log.csv`: `dino_knn_top1_k10`, `dino_knn_top1_k20`, `dino_feat_mean_cos`, `dino_teacher_entropy`, `dino_teacher_entropy_norm`,
  `dino_teacher_entropy_is_centered` and `dino_collapse_flag`. The monitor is finite every epoch (a skipped epoch would write NaN, and a NaN monitor marks a run diverged), so the cadence is not a knob, and the bank is never cut to
  save time (the margin was derived at this estimator). The bank and the queries are cached once: epoch zero, every epoch, the reload check of `best_model.keras` and the test split (read
  once after `fit`, by the best and the last weights) use the same extractor and the same rows. The selection and test rows, the queries and the bank are a function of `seed` alone: the bank is the first fit rows in the split's seeded order and not a shuffle, so the process's TensorFlow global seed does not reach it (a fit pool shorter than the bank repeats its rows); the training shuffle and crops follow a stream seed. **A diverged student is caught by its loss, not by the probe:** a student whose weights are NaN gives a finite chance accuracy (the k-NN of NaN features), so only the NaN `loss` (`TerminateOnNaN` and the non-finite check of `loss` and the monitor) ends the run as `diverged`, exit 1, with no bar applied.
* **`best_model.keras` is the whole training model.** The checkpoint is selected on `dino_knn_top1_k20`, so the file is the epoch the verdict judged: the student, the teacher and both
  heads, with the loss's centre in its compile config. `final_model.keras` is the last epoch's. `predict` and `export` DERIVE the feature model from it at every load: the student's post-final-norm
  CLS token (never the head's output), image in, embedding out. `predict model=<run> data=<image or directory> out=<new directory>` writes one float32 `.npy` of shape `(192,)` per image for
  `tiny` and LAST `index.json`. `export` writes the feature model at the trained size only, in `keras`, `saved_model`, `tflite` and `onnx`; all four convert, and through the real command on a real
  default-size run the worst difference from Keras was 3.2e-6 against an allowed 4.1e-4 (a recorded measurement: the tests hold the cells and the tolerance, not that figure). The `keras` file holds library layers only, so
  it loads where `train` cannot be imported; a SavedModel (and the directory beside a tflite file) also carries the training model's weights, the teacher's and the heads', so it is 117 MB against 22 MB for the other files.
  The record is the tenth record kind: a run writes `task.json` (schema version 2, the tenth record kind) before its first epoch: `input_size`, `channels`, `normalize`, `mean`, `std`,
  `patch_size`, `n_local_crops`, `dino_out_dim`, `embedding_dim` and `output` (`cls_embeddings`); a resume compares the seven from `input_size` to `n_local_crops`.
* **Resume.** `resume_interrupted=true` with the same `out` and request continues a killed run. The loss's centre, which no weights file carries, is restored from `dino_centre.npy` in
  `checkpoints/`, written atomically at every epoch end; the teacher's EMA position is read from the optimizer's step, so it survives; the training stream continues on a fresh
  stream derived from the seed and the steps completed, never epoch 0's order, and the selection, test and probe streams stay fixed. `checkpoint_args.backup_every_steps` is refused by
  name: a mid-epoch copy would pair the weights of a step with the centre of the last epoch end. A resume is NOT the unkilled run's trajectory (`resume_stream_exact` stays false), and a kill
  between the weights copy and the centre file leaves the centre one epoch off (ahead of the weights, stated here). The centre file carries no epoch stamp: the bound of one epoch holds because the centre is written before the weights copy and a copy that fails raises and ends the run, so no later epoch writes a newer centre over weights that were never saved. A resume that only reports (training had finished) restores the centre from the file before it scores the test split, so `test_metrics_best` and `test_metrics_final` are scored against the last epoch's centre; the bar's own columns come from the history and never from the centre.
* **`init`.** A `dino` run seeds a `vit` classification run by its student: `transformer_block_N` renamed `transformer_layer_N` (any number of digits), the projection head dropped, the
  classification head fresh, the patch taken from the source's record. `vit/vit_tiny` after `dino_v1/tiny` at 96 px and patch 16 copies 150, resets 2 (the classification head) and drops 7 (the projection head); a `vit` of another width (`vit/vit_small` after `dino_v1/tiny`) is refused after the claim by the weight check, because the target's width is in the library's `ViT` scale table and not in a table a record key can be compared with before the claim: the message names the first weight that does not fit and the directory the claim leaves holds `config.json`, `config_requested.json`, `run.lock` and `run.log` only. **A `dino` run is no `init` target**, for any source, refused before the claim with the reason named: its model holds a student and a
  teacher at the same weight paths, so a copy would need a teacher re-sync this task does not do, and epoch zero under `init` would call `model.evaluate`. A resume never reads the source.
* **What is refused, and the message.** Before the run directory is claimed (exit 2, nothing claimed); a message quoted with `<run>`, `<out>` or `...` is abbreviated there, and each piece between those marks is the code's own, in that order:

| Case | Message |
|---|---|
| a family of another task | `Invalid value for 'model': the family 'vit' trains image_classification, not 'dino'; the families of 'dino' are dino_v1` |
| `data.patch_size=3` | `Invalid value for 'data.patch_size': 3 is not a power of 2: the offered patches (16 at 96 px, 4 at 32 px) are, and no run used another (transform_args.image_size is 96); the patch must be a power of 2 that divides the image side and leaves at least 5 tokens per view` |
| `model_args.student_temp=0.2` | `Invalid value for 'model_args.student_temp': student_temp is not offered by 'dino_v1' (the measurement record names no value for it, and no run of this task varies it (the task uses 0.1)), got 0.2` |
| `model_args.teacher_temp_final=0.03` below `model_args.teacher_temp` | `Invalid value for 'model_args.teacher_temp_final': 0.03 is below teacher_temp 0.04: it is the END of a warmup that starts at teacher_temp (the record ran 0.04 to 0.04 and the paper 0.04 to 0.07, neither falls), and no run measured a falling schedule` |
| `model_args.ema_warmup_epochs=60` at 60 epochs | `Invalid value for 'model_args.ema_warmup_epochs': 60 is not below the run's 60 epochs, so the teacher's EMA would never start and the teacher would stay at its initial weights for the whole run, a configuration no run measured; use a value below 60 (the recipe's is 1.0) or train more epochs` |
| `precision=mixed_float16` | `Invalid value for 'precision': expected float32 for dino (the loss's centre update and the teacher's EMA were never measured in a mixed precision), got 'mixed_float16'` |
| `optim_args.schedule=constant` | `Invalid value for 'optim_args.schedule': 'constant' adds a ReduceLROnPlateau(monitor='val_loss') to the run, and a dino run has no validation data, so it would warn at the end of every epoch and never act; use 'cosine_decay', the recipe's` |
| `checkpoint_args.backup_every_steps=100` | `Invalid value for 'checkpoint_args.backup_every_steps': 100; a copy in the middle of an epoch would pair the weights of that step with the loss's centre of the last epoch end (the centre is not in the weights file and moves with every batch), so a resume from it would train on a centre the weights never had; leave it null: a run is backed up at every epoch end` |
| any `init` into a `dino` run (a `dino`, a `beit_mim`, a `vit`) | `` Invalid value for 'init': a dino run is no `init` target: its model holds a student and a teacher at the same weight paths, so a copy would need a teacher re-sync that this task does not do, and epoch zero under `init` would call `model.evaluate`, which advances the loss's centre; a dino run can seed a `vit` classification run of its own width and depth instead (model=vit/vit_tiny after dino_v1/tiny) `` |
| `init` from a `dino` run into another classifier, for example `model=resnet/resnet18` | `Invalid value for 'init': dino_v1 (dino) cannot seed resnet (image_classification); resnet takes weights from resnet (image_classification)` |

* **Limits.** **Which combinations a gate trained:** the combinations a gate trained are those the two blocks below list (the first trained Imagenette with `tiny` at 30 epochs; the second says
  which combinations the 4l night added), and a combination they do not list was not trained by a gate. **The margin rows** are one per dataset and variant, each from the random-init spreads measured for
  it: Imagenette with `tiny` from the 4k plan (six seeds and a null of 60 draws, on the bank's first construction); cifar10 with `tiny` from the same plan, kept: plan e37ac803 measured it again on the shipped
  bank (0.0096 over six seeds, a 99th percentile of 0.0441 over 60 draws, which give 0.045), a null can raise a margin and never lower one, so the row stays 0.085; Imagenette with `small` from plan e37ac803
  alone (0.0082 over six seeds, 0.0433 over 60 draws, on the shipped bank). A combination with no row, `dino_v1/small` on cifar10, is refused before the claim, exit 2, with the reason "no random-init control and no null were measured for this variant on this dataset, so the bar has no margin",
  a smoke run of it is refused too (a smoke run applies no bar, but its summary and its verdict still read the margin of their row), and its row is never read from another variant's. The improved arm's numbers in the record (the 0.1426 and 0.1693 above) were measured at the legacy data protocol and its 295 EMA steps; this code's recipe at the data protocol of
  this repository is measured by the gate below only, and the first run at it is no repeat of the record's. The margins of the two `tiny` rows and the ranges of the bar's two terms for Imagenette with `tiny` were measured on the probe bank's first construction (the first pass of a shuffled stream; the `small` row and the cifar10 ranges were measured on the shipped bank); the shipped bank is the first rows of the split's seeded order, another uniform draw of the same rows, and a 30-draw random-init control on it has the same spread and a mean 0.0095 above the 60-draw null's, about 4 standard errors (the plan's record holds it), and the 60-draw null of the Imagenette `tiny` row was not repeated on it. A run shortened below the record's length can miss a margin it nearly meets (the record: 8 epochs of
  EMA warmup alone gained 0.017). The best of up to 60 probes is optimistic by the best-of-N bias the margin already contains, and `last3_mean` is reported beside it. The bar judges
  features a k-NN reads; it says nothing about a linear probe or a fine-tune. No `train_step`, no `validation_data` and no `evaluate` touch a DINO model, and the legacy trainer (`train/dino/train_dino.py`, deleted by plan 0cf2bb0d) was unchanged until then: the one change to its probe (`train/common/knn_eval.py`) is an opt-in switch that is off by default.

A second block below this one, "Measured: the dino gate of Phase 4l" (plan e37ac803: its GPU gate has run), extends it; this block is the 4k night's record and is not rewritten.

<!-- dino-gate:begin -->
**Measured: the dino gate** (plan e3381378: `dino` on Imagenette with the tiny variant at the recipe, a control run of one epoch
(its teacher warmup typed at half an epoch, because the recipe's warmup of one epoch is refused for a one-epoch run), the main
run and its repeat, a `vit` classifier from the student of the main run and the same classifier from scratch, and the refusal,
`predict` and `export` on the CPU). Run on the code HEAD `41b07337d6e06ea197ce816a47861a1954642b07` of the branch
`train-api/phase-4k` (the commits after it change under `src/` only `src/train/AGENTS.md` and `src/train/README.md`, and 1 file
under `tests/`: `tests/test_train/test_api/test_the_forecasting_docs_state_the_numbers_of_the_code.py`), one job at a time, at
the recipes' rates: no optimizer key and no batch key is on any command line, so the batch is 32 for dino and 128 for the vit
pair. The test file `tests/test_train/test_api/test_the_forecasting_docs_state_the_numbers_of_the_code.py` differs only in that
it pins the words of the documents that say the dino gate has not run, which the block's own commit changes to say it has. The
runs ran on an NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, no `--gpu`), the refusal, `predict` and `export` on the CPU.
Each log names the HEAD and the worktree `src` as the origin of `dl_techniques` and `train`; the `best_model.keras` and the
`final_model.keras` of `dino_main` kept their sha256 through every job. With none of the new rows used nothing changed: three
CPU reference runs (API classification, the legacy convnext trainer, API segmentation) reproduce the runs recorded before Phase
4g exactly (`GOLDEN: EXACT for api, convnext, seg`), the `checkpoint` key that Phase 4g renamed `init` aside. The night ran in
two launches on that HEAD, the GPU phase first and alone, then the CPU phases, so the order of this paragraph is the reading's
and not the clock's. The second launch ran this work's targeted tests on the CPU at that HEAD: 85 pytest commands, which
overlap, so 5,943 test executions (5,938 passed, 0 failed, 5 skipped) of 5,691 distinct tests, of which 5,686 passed, 0 failed
and 5 were skipped, and 129 of 129 planted mutants made their tests fail (0 survived, 0 specs stale, not run), so the Phase A
verdict was PASS. Of the gate's claims, 93 hold, none misses and none lacks data (4 further checks, marked extra in
`plans/plan-*-e3381378/scratch_gate/gate_numbers.md`, hold too); those claims are the checks of the files and the code
predictions only, and the result predictions are not among them: of the eight result predictions four held, three were not
measured at this run's length (they were made for the record's) and one missed (see the paragraph on the predictions below). The
predictions below were written before any run, the code ones are held to claims and the result ones are reported apart. Every
number is read by script from the runs' own files and the night's logs.

**The wall rule.** The epochs of the main run and its repeat were chosen by a rule written before any run, from the first run's
own numbers: `dino_e1` measured a step of 119.5 ms and 77.0 s of its one epoch after the steps (the rule took that time to be
the k-NN probe, the best-checkpoint save and the log files, and to recur at every epoch), 117.9 s outside the epoch (the data
and model build, the untrained probe, the test split scored four times, the analysis, one trace) and 225.0 s in all, so the
projection of a run of 30 epochs is 3,382 s and of the whole of Phase C 9,988 s against the limit of 10,800 s: the main run took
30 epochs and the repeat ran. An epoch's 266 steps took 31.8 s by that step, and the rule added the 77.0 s to every epoch. That
is shorter than the 60 epochs of the record and of the recipe, so the result predictions about the main run are reported as
unmeasured at that length: nothing between a few and the full number of epochs was measured for the improved arm at this
protocol.

**What the rule got wrong.** The rule was applied as it was written before the run, and it was not changed or run again; its
projection overshot. `dino_e1` was one cold epoch: its first step alone took 78 s by Keras' own progress line (the trace and
compile of the training step), which is almost all of the 77.0 s the rule took for the time after the steps of every epoch, so
the rule charged every epoch with a cost that only the first epoch has. In `dino_main` the first epoch took 106.5 s and every
other epoch from 22.3 s to 26.8 s (median 24.4 s), the k-NN probe and the callbacks included; in `dino_repeat` the first epoch
took 111.6 s and the others 24.0 s to 28.0 s (median 25.8 s). The projection of a run of 30 epochs was 3,382 s; `dino_main` took
1,015 s and `dino_repeat` 1,070 s, so the projection was about 3.3 times too long for `dino_main` and 3.2 for `dino_repeat`. At
those steady epochs a run of 60 epochs, the record's length, would have taken about 1,746 s at `dino_main`'s steady epochs or
1,845 s at `dino_repeat`'s, and the control, those two runs and the pair of `vit` runs together about 4,838 s against the limit
of 10,800 s, so the record's length would probably have fit. That is a projection from the 30-epoch runs and not a measurement:
no run of that length was made.

| Arm | Run | Best `dino_knn_top1_k20` (epoch of) | Epoch zero | Best minus epoch zero | First part, second part | Verdict | Epoch wall per step | Peak memory | Wall |
|---|---|---|---|---|---|---|---|---|---|
| `dino_e1` | `dino_v1/tiny`, imagenette, 1 epoch: the control that should miss | 0.2833 (1 of 1) | 0.2696 | 0.0137 | missed, met | missed, exit 1 | 402.5 ms (its only epoch) | 1,524.5 MiB | 225 s |
| `dino_main` | the same command, 30 epochs, seed 42 | 0.3932 (22 of 30) | 0.2696 | 0.1237 | met, met | met, exit 0 | 91.6 ms | 1,524.5 MiB | 1,015 s |
| `dino_repeat` | the same command, 30 epochs, seed 43 | 0.4006 (24 of 30) | 0.2791 | 0.1216 | met, met | met, exit 0 | 97.1 ms | 1,524.5 MiB | 1,070 s |

| Arm | Run | Best selection accuracy (epoch of) | Test accuracy of the best checkpoint | Verdict | Epoch wall per step | Peak memory | Wall |
|---|---|---|---|---|---|---|---|
| `vit_from_dino` | `vit/vit_tiny`, imagenette, 10 epochs, `init` from `dino_main` | 0.4038 (10 of 10) | 0.4043 | met, exit 0 | 92.6 ms | 983.8 MiB | 521 s |
| `vit_scratch` | the same command with no `init` | 0.4450 (9 of 10) | 0.4410 | met, exit 0 | 90.1 ms | 972.1 MiB | 501 s |

**The `Epoch wall per step` column** is not the time of a training step. Each cell is the median wall time of the epochs after
the first, as the epoch lines of the run's log print them, divided by the 266 steps of a dino epoch or the 66 of a vit epoch, so
the k-NN probe and the callbacks of the dino rows and the validation pass of the vit rows are inside it. `dino_e1` has no epoch
after the first, so its cell is its only epoch (the trace of the first step inside it) divided by its steps, and it is not
comparable with the rows below it. The wall rule's step of 119.5 ms is another quantity again: the time per training step as
Keras' own progress lines of that first epoch give it.

**The bar.** It has two parts, both required: the best `dino_knn_top1_k20` of the selection window strictly above the larger of
the constant-feature baseline and the untrained model's probe by a margin of 0.050 (a function of the spread of a random-init
model's probe, `margin_of` in `train/api/tasks/dino.py`), AND at every epoch of the window the collapse flag clear and the
teacher's entropy centred. `dino_main` met it (the first part met, the second met): its best 0.3932 against a threshold of
0.3196 (the baseline of constant features 0.0920, the untrained model 0.2696), a gain of 0.1237 over the untrained model, where
the record's improved arm, under another data protocol and another number of EMA steps, gained 0.1426 and 0.1693 over its own
control: this is the first time the improved arm was run at this code's data protocol, so the record's gains are the comparison
and were not the target, and they are not gains of one length: the record's are gains after 60 epochs, and this gate's, 0.1237
for the main run and 0.1216 for the repeat, are gains after 30 epochs. The independent recomputation of that best epoch from
`best_model.keras` (`check_dino_run.py`: a fresh process, a numpy k-NN) gives 0.3932, 0.00 query votes from the CSV's value. The
control run of one epoch, `dino_e1`, missed the bar (the first part missed, the second met): a best of 0.2833 against an
untrained 0.2696, a gain of 0.0137, which the recomputation puts 0.00 query votes from the CSV's. The repeat `dino_repeat`, at
the next seed, met the bar (the first part met, the second met): best 0.4006 against an untrained 0.2791, a gain of 0.1216, 1.00
query votes between its recomputation and its CSV; the two main seeds' gains differ by 0.0021.

**Predictions** (written in `arms.sh` before any run, reported and never retuned). About the code, held to claims: `task.json`
before `fit` held; the CSV with every probe key in every row and no `val_` column held; epoch zero inside the widened range of
the control (its seeds and the draws on the shipped bank) held; the recomputed best epoch within one query vote of the CSV held;
each exit code following the bar held; the `init` pair copying every backbone weight with the head reset held (150 copied, 2
reset, 7 dropped, `cross_task`, `same_split`); the refusal of a dino run as an `init` target held; each export within its check
held. About the results: `dino_e1` missing the bar with a gain under the margin held; `dino_main` meeting the bar was not
measured at this run's length; its gain near the record's was not measured at this run's length; the maximum mean cosine of the
features below the collapse bound (0.33 and, for the repeat, 0.39) held; the minimum normalised entropy of the teacher above its
bound (0.812 and 0.819) held; the best over the mean of the last three epochs (0.0159 and 0.0028) held; the spread between the
two seeds was not measured at this run's length; the classifier from DINO against the one from scratch missed.

**The `init` pair.** `vit_from_dino` read `dino_main/best_model.keras` (its `task.json` names that file's sha256), copied 150
weights, reset 2 (the classification head) and dropped 7 (the projection head): best selection accuracy 0.4038 against 0.4450
for `vit_scratch`, the run from DINO below the scratch run by 0.0412, where the prediction was a gain of at least 0.03. That
prediction MISSED: it is reported as it came out, with no retune and no second run. On the test split the best checkpoints score
0.4043 and 0.4410. The two runs differ in `init` and nothing else. This is one pair at one seed: it says what this run did, not
that a DINO start beats a scratch start in general.

**On the CPU.** `dino_init_refused` (a dino run given a dino run as its `init`) exited 2 before any run directory existed, with
the sentence that a dino run is no `init` target. `predict` and `export` of `dino_main` ran 5 commands and 7 checks, all
holding: the embeddings of 8 Imagenette test images, at their native sizes, equal an independent forward of the student's
feature model within a bound of 0.000447, and so does each of the four exported files, the largest difference being 1.43e-6. The
gate added only `p4k_gate_<arm>_41b07337` run directories to `results/`, and nothing was removed: it held 35 entries before and
40 after.

**What the gate did not measure.** `cifar10` and the `small` variant were not trained (their rows are configurations and the
`cifar10` margin comes from a random-init null alone), the run is one tiny model at one data scale and not the paper's, its main
run is shorter than the record's length, a k-NN probe says nothing about a linear probe or a fine-tune beyond the one `vit` pair
above, and the best of the epochs is optimistic by the gap to the last three printed above.
<!-- dino-gate:end -->

<!-- dino-gate-4l:begin -->
**Measured: the dino gate of Phase 4l** (plan e37ac803: the second dino gate: the recipe at its own length of 60 epochs on
Imagenette with the tiny variant at matched seeds, a `vit` classifier started from the student of each seed and the same
classifier from scratch, cifar10 with the tiny variant and Imagenette with the small variant, each with a short control and a
main run, the refusal of a dino run as an `init` target and `predict` and `export` on the CPU). Run on the code HEAD
`c1f44020ae691f3f083d1c3bc28cb26e2f968b61` of the branch `train-api/phase-4l` (the three commits after it change under `src/`
only `src/train/AGENTS.md` and `src/train/README.md`, and 1 file under `tests/`:
`tests/test_train/test_api/test_the_forecasting_docs_state_the_numbers_of_the_code.py`), one job at a time, at the recipes'
rates: no optimizer key and no batch key is on any command line, so the batch is 32 for dino and 128 for the vit arms. The test
file `tests/test_train/test_api/test_the_forecasting_docs_state_the_numbers_of_the_code.py` differs only in that it holds the
flag that says whether the second dino gate has run, which the commit that first wrote this block set, and the status words of
the documents that state it. The three commits after the gate HEAD change documents and, under `tests/`, only the one file named
above: they also changed `REPO_MAP.md`, `research/roadmap/20261117_train_api_init_from.md` and
`research/roadmap/2026_train_scripts.md` outside `src/`. The runs ran on an NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`,
no `--gpu`), the refusal, `predict` and `export` on the CPU. Each log names the HEAD and the worktree `src` as the origin of
`dl_techniques` and `train`; the `best_model.keras` and the `final_model.keras` of every source run kept their sha256 through
every job. With none of the new rows used nothing changed: three CPU reference runs (API classification, the legacy convnext
trainer, API segmentation) reproduce the runs recorded before Phase 4g exactly (`GOLDEN: EXACT for api, convnext, seg`), the
`checkpoint` key that Phase 4g renamed `init` aside. Before those, the same night ran this work's targeted tests on the CPU at
that HEAD: 51 pytest commands, which overlap, so 3,164 test executions (3,161 passed, 0 failed, 3 skipped) of 3,148 distinct
tests, of which 3,145 passed, 0 failed and 3 were skipped, and 176 of 176 planted mutants made their tests fail (0 survived, 0
specs stale, not run), so the Phase A verdict was PASS. Of the gate's claims, 281 hold, one misses, named with its numbers in
the paragraph of the tier it belongs to and none lacks data (4 further checks, marked extra in
`plans/plan-*-e37ac803/scratch_gate/gate_numbers.md`, hold too); those claims are the checks of the files and the code
predictions only, and the result predictions are not among them (see the paragraph on the predictions below). Every number is
read by script from the runs' own files and the night's logs. The script that writes this block stopped on every claim that
missed; it was changed after the night, in this work's last step, to state the one miss of the night (the wiring run's) from the
night's files and to go on stopping on any other miss, and nothing it reads was changed; a later fix to it changed only how
three sentences of this block are worded (the count of the commits after the gate HEAD, the gain outside its range and the runs
that peaked at the end), with no number of the night touched.

**What this block supersedes.** It extends the block above, which is the Phase 4k night's record and is not rewritten, and it
replaces three of that block's statements: the account of the wall rule (the 4k rule priced every epoch with the cold first
epoch of a one-epoch run, so it cut the main arms to 30 epochs; the rule used here prices a steady epoch from a job with at
least two), the three result predictions that block reports as not measured at its run's length (they are scored below at the
run's own length of 60 epochs), and the sentence that cifar10 and the small variant were not trained by a gate (each combination
whose run is listed below was).

**The first tier: Imagenette with the tiny variant.** The five `vit` runs from scratch ran first, then the recipe's own 60-epoch
dino run of each seed that ran and, for each, the `vit` classifier started from the student of the SAME seed. Matched seeds keep
the split relation `same_split`, so no pair is selection-biased.

| Arm | Run | Best `dino_knn_top1_k20` (epoch of) | Epoch zero | Best minus epoch zero | First part, second part | Verdict | Epoch wall per step | Peak memory | Wall | Recompute gap (query votes) |
|---|---|---|---|---|---|---|---|---|---|---|
| `dino60_s42` | `dino_v1/tiny`, imagenette, the recipe's command, seed 42, 60 epochs | 0.4323 (48 of 60) | 0.2696 | 0.1628 | met, met | met, exit 0 | 87.9 ms | 1,527.5 MiB | 1,792 s | 0.00 |
| `dino60_s43` | `dino_v1/tiny`, imagenette, the recipe's command, seed 43, 60 epochs | 0.4651 (55 of 60) | 0.2791 | 0.1860 | met, met | met, exit 0 | 88.0 ms | 1,524.5 MiB | 1,805 s | 0.00 |
| `dino60_s44` | `dino_v1/tiny`, imagenette, the recipe's command, seed 44, 60 epochs | 0.4947 (59 of 60) | 0.2770 | 0.2178 | met, met | met, exit 0 | 89.8 ms | 1,524.6 MiB | 1,810 s | 0.00 |

| Arm | Run | Test accuracy of the final weights | Best selection accuracy | Verdict | Epoch wall per step | Peak memory | Wall |
|---|---|---|---|---|---|---|---|
| `vit_scratch_s42` | `vit/vit_tiny`, imagenette, from scratch, seed 42, 30 epochs | 0.6166 | 0.6099 | met, exit 0 | 90.3 ms | 972.1 MiB | 568 s |
| `vit_scratch_s43` | `vit/vit_tiny`, imagenette, from scratch, seed 43, 30 epochs | 0.6250 | 0.6522 | met, exit 0 | 89.9 ms | 972.1 MiB | 478 s |
| `vit_scratch_s44` | `vit/vit_tiny`, imagenette, from scratch, seed 44, 30 epochs | 0.6178 | 0.6311 | met, exit 0 | 92.9 ms | 972.1 MiB | 640 s |
| `vit_scratch_s45` | `vit/vit_tiny`, imagenette, from scratch, seed 45, 30 epochs | 0.6089 | 0.6374 | met, exit 0 | 89.4 ms | 972.1 MiB | 636 s |
| `vit_scratch_s46` | `vit/vit_tiny`, imagenette, from scratch, seed 46, 30 epochs | 0.6308 | 0.6311 | met, exit 0 | 91.2 ms | 972.1 MiB | 637 s |
| `vit_from_dino_s42` | `vit/vit_tiny`, imagenette, `init` from the DINO run of the same seed, seed 42, 30 epochs | 0.4889 | 0.4905 | met, exit 0 | 86.0 ms | 983.8 MiB | 601 s |
| `vit_from_dino_s43` | `vit/vit_tiny`, imagenette, `init` from the DINO run of the same seed, seed 43, 30 epochs | 0.4813 | 0.5095 | met, exit 0 | 91.7 ms | 983.8 MiB | 660 s |
| `vit_from_dino_s44` | `vit/vit_tiny`, imagenette, `init` from the DINO run of the same seed, seed 44, 30 epochs | 0.4894 | 0.5148 | met, exit 0 | 93.9 ms | 983.8 MiB | 637 s |

**The n rule** (written before the run) read the spread of the five scratch runs: the sample sd is 0.0084, the proxy of the
paired sd (the square root of two times it) 0.0119, against the largest paired sd that a gap of the planned size separates with
three pairs (0.0161), four (0.0251) and five (0.0322), so the number of pairs was 3.

| Pair | From DINO, test accuracy of the final weights | From scratch | Difference (DINO minus scratch) | Best selection accuracies (DINO, scratch) |
|---|---|---|---|---|
| seed 42 | 0.4889 | 0.6166 | -0.1276 | 0.4905, 0.6099 |
| seed 43 | 0.4813 | 0.6250 | -0.1437 | 0.5095, 0.6522 |
| seed 44 | 0.4894 | 0.6178 | -0.1284 | 0.5148, 0.6311 |

**The pair verdict** (LOSES; the rule written before the run, computed by `pair_verdict.py` from the test accuracy of the final
weights of each matched pair, the best selection accuracy printed beside it and deciding nothing). A `vit` classifier started
from the 60-epoch DINO student scored 0.1332 lower than the one trained from scratch on average over 3 matched seeds (-0.1557 to
-0.1108). The prediction of at least 0.03 above missed, in the wrong direction. Nothing was retuned or re-run.

**The 60-epoch runs.** The 60-epoch runs met the bar (best minus epoch zero 0.1628, 0.1860 and 0.2178 against the margin 0.050);
the gain outside (MISSED) the range 0.1159 to 0.1960 written for 60 epochs (`dino60_s44` gained 0.2178 against an upper bound of
0.1960); the spread over seeds is 0.0550 against at most 0.05 (MISSED). A 60-epoch run took 1,792 to 1,810 s of wall against the
1,750 to 1,846 s the corrected rule projected from the 4k runs. The tier took 10,482 s of its ceiling of 18,000 s.

The three predictions carried from the first dino block, with their numbers over the 60-epoch runs: the largest mean cosine of
the features at any epoch was 0.3850 against a bound below 0.6, the smallest normalised entropy of the teacher 0.7385 against a
bound above 0.5, and the best over the mean of the last three epochs was at most 0.0049 against at most 0.03.

NOT RUN: `dino60_s45`: the n rule found that pair unnecessary at the spread of the scratch runs; no number of it is reported.
NOT RUN: `vit_from_dino_s45`: the n rule found that pair unnecessary at the spread of the scratch runs; no number of it is
reported. NOT RUN: `dino60_s46`: the n rule found that pair unnecessary at the spread of the scratch runs; no number of it is
reported. NOT RUN: `vit_from_dino_s46`: the n rule found that pair unnecessary at the spread of the scratch runs; no number of
it is reported.

**The second tier: cifar10 with the tiny variant.** A short control run first (it must miss the bar, and its second epoch prices
the steady epoch the tier's wall rule reads), then the main run and its repeat at the epochs the rule chose.

| Arm | Run | Best `dino_knn_top1_k20` (epoch of) | Epoch zero | Best minus epoch zero | First part, second part | Verdict | Epoch wall per step | Peak memory | Wall | Recompute gap (query votes) |
|---|---|---|---|---|---|---|---|---|---|---|
| `c10_e2` | `dino_v1/tiny`, cifar10, the short control, seed 42, 2 epochs | 0.2910 (2 of 2) | 0.2490 | 0.0420 | missed, met | missed, exit 1 | 56.7 ms | 3,805.0 MiB | 406 s | 0.00 |
| `c10_main` | `dino_v1/tiny`, cifar10, the main run, seed 42, 30 epochs | 0.4600 (29 of 30) | 0.2490 | 0.2109 | met, met | met, exit 0 | 54.9 ms | 3,818.0 MiB | 2,718 s | 1.00 |
| `c10_repeat` | `dino_v1/tiny`, cifar10, the repeat at the next seed, seed 43, 30 epochs | 0.4590 (30 of 30) | 0.2383 | 0.2207 | met, met | met, exit 0 | 55.1 ms | 3,816.9 MiB | 2,673 s | 0.00 |

**The tier's wall rule** (the steady epoch of the short control, 79.7 s, priced a run of E epochs as the overhead plus the
first-epoch extra plus E steady epochs) chose 30 epochs, and the repeat ran: a run projected 2,638 s and the tier 6,896 s
against its ceiling of 12,600 s.

cifar10 with the tiny variant, 30 epochs: `c10_main` met the bar (best minus epoch zero 0.2109 against the margin 0.085). At the
next seed, 30 epochs: `c10_repeat` met the bar (best minus epoch zero 0.2207 against the margin 0.085). The 2-epoch control
missed the bar (0.0420 against 0.085). Its steady epoch took 79.7 s against the 69 to 186 s the findings estimated. The tier
took 5,838 s of its ceiling of 12,600 s.

**The third tier: Imagenette with the small variant.** A short control run first (it must miss the bar, and its second epoch
prices the steady epoch the tier's wall rule reads), then the main run and its repeat at the epochs the rule chose.

| Arm | Run | Best `dino_knn_top1_k20` (epoch of) | Epoch zero | Best minus epoch zero | First part, second part | Verdict | Epoch wall per step | Peak memory | Wall | Recompute gap (query votes) |
|---|---|---|---|---|---|---|---|---|---|---|
| `small_e2` | `dino_v1/small`, imagenette, the short control, seed 42, 2 epochs | 0.3076 (2 of 2) | 0.2801 | 0.0275 | missed, met | missed, exit 1 | 143.9 ms | 3,057.1 MiB | 318 s | 0.00 |
| `small_main` | `dino_v1/small`, imagenette, the main run, seed 42, 60 epochs | 0.4281 (53 of 60) | 0.2801 | 0.1480 | met, met | met, exit 0 | 125.8 ms | 3,057.1 MiB | 2,545 s | 0.00 |
| `small_repeat` | `dino_v1/small`, imagenette, the repeat at the next seed, seed 43, 60 epochs | 0.4440 (60 of 60) | 0.2907 | 0.1533 | met, met | met, exit 0 | 126.7 ms | 3,057.1 MiB | 2,554 s | 0.00 |

**The tier's wall rule** (the steady epoch of the short control, 38.3 s, priced a run of E epochs as the overhead plus the
first-epoch extra plus E steady epochs) chose 60 epochs, and the repeat ran: a run projected 2,537 s and the tier 6,856 s
against its ceiling of 10,800 s.

Imagenette with the small variant, 60 epochs: `small_main` met the bar (best minus epoch zero 0.1480 against the margin 0.045).
At the next seed, 60 epochs: `small_repeat` met the bar (best minus epoch zero 0.1533 against the margin 0.045). The 2-epoch
control missed the bar (0.0275 against 0.045). Its steady epoch took 38.3 s against the 26 to 81 s the findings estimated. Its
transfer to `vit_small` copied 150 weights, reset 2 and dropped 7 (split `same_split`); the run trained 1 epoch and claims
nothing else. The claim on this run MISSED as the script scored it. With the warning taken out of its log every other clause
holds (the source and its sha256, the relation, the split, the counts and the heads), which is everything the registered words
of the prediction name (the counts, the relation and the hash); the clause that failed is one the scored claim added to those
words, that the log carries no warning that the learning rate never leaves its warmup. The log carries it 1 time, because this
run trains 1 epoch under a warmup of 20 epochs, which is what the warning says. The miss is reported as scored, not re-scored,
and the run was not repeated. The tier took 6,097 s of its ceiling of 10,800 s.

**On the CPU.** `dino_init_refused` (a dino run given a dino run as its `init`) exited 2 before any run directory existed, with
the sentence that a dino run is no `init` target. `predict` and `export` of `dino60_s42` ran 5 commands and 7 checks, all
holding: the embeddings of 8 Imagenette test images, at their native sizes, equal an independent forward of the student's
feature model within a bound of 0.00041, and so does each of the four exported files, the largest difference being 1.67e-6. The
gate added only `p4l_gate_<arm>_c1f44020` run directories to `results/`, and nothing was removed: it held 40 entries before and
58 after.

**Predictions** (written in `arms.sh` before any run, reported and never retuned). About the code, held to claims: `task.json`
before `fit` held; the CSV with every probe key in every row and no `val_` column held; epoch zero inside the widened range of
its control held; the recomputed best epoch within one query vote of the CSV held; each exit code following the bar held; each
matched `init` pair of the same seed, `same_split`, copying every backbone weight with the head reset and no warmup warning
held; the small wiring run's counts, relation, split and hash, scored with its log free of the warmup warning missed; the
refusal of a dino run as an `init` target held; each export within its check held; the small variant's parameter counts held;
the HEAD of every log and the growth of `results/` by gate runs only held. About the results: the full-length runs meeting the
bar held; their gains inside the record's range missed; the spread of the first two seeds held; the maximum mean cosine of the
features below the collapse bound held; the minimum normalised entropy of the teacher above its bound held; the best over the
mean of the last three epochs held; the delta at the run's length against the shorter run's, informed by the 4k data held; the
later seeds and the spread over all missed; the wall of a dino run in the rule's range held; the wall of a vit run held; the
classifier from DINO beating the one from scratch missed; the short cifar10 control missing the bar held; the cifar10 main run
meeting it held; its flag and centring held; the spread of its two seeds held; its steady epoch in the findings' range held; the
short small control missing the bar held; the small main run meeting it held; its flag and centring held; the spread of its two
seeds held; its steady epoch in the findings' range held.

**What the gate did not measure.** The vit pair is 30 epochs under a warmup it can leave, which is a short schedule: a longer
fine-tune is not measured, and nor is a linear probe, paper scale, mixed precision or another backbone. A pair for the small
variant was not run (the wiring run claims the transfer counts only), the cifar10 and the small variants were each trained at
one data scale and at two seeds at most, the best of the epochs is optimistic by the gap to the last three printed above, and
the margin of cifar10 is the 4k row (carried unchanged by the rule of a null that can raise a margin and never lower one: the
measured figure on the shipped bank is in the README's limits paragraph). Which runs the caveat touches: `c10_repeat` at epoch
30 of 30 and `small_repeat` at epoch 60 of 60 reached the best at the last epoch of their runs and `dino60_s44` at epoch 59 of
60 and `c10_main` at epoch 29 of 30 reached it one epoch before the last, so for those the schedule ended at the best epoch
seen, and nothing here says where a longer run would stop; every other dino run of the gate (the short controls aside) peaked at
an earlier epoch, so the epochs after their best did not score above it.
<!-- dino-gate-4l:end -->

**`object_detection`** (plan d5e5ea4c, Phase 4m: code done, its GPU gate has run): trains the repository's YOLOv12 detector, detection head only, on a seeded 20,000-image subset of
COCO 2017 train2017 stretched to 320 px, and judges it by the COCO AP at IoU 0.5 (AP50) of 500 other train2017 images; the mean AP over IoU 0.5 to 0.95 (AP50:95) is reported beside it. `out`, `model`
and `data.dataset` are required. It is built and tested on a CPU. The block that ends this section holds what the GPU gate measured.

```bash
python -m train list_models task=object_detection
python -m train object_detection                      # every key of the task, its type and default
python -m train object_detection out=results/det_n model=yolo12/n data.dataset=coco
python -m train object_detection out=results/det_s model=yolo12/s data.dataset=coco epochs=30
# a run of the same variant starts from the first (the `init` pair below)
python -m train object_detection out=results/det_n_next model=yolo12/n data.dataset=coco epochs=10 init=results/det_n
```

```python
from train.api import train_object_detection
result = train_object_detection(out="auto", model="yolo12/n", data={"dataset": "coco"})
```

The cache the commands read is built once, by this call, before the first run (a run never builds it):

```python
from train.api.detection_args import DetectionData, cache_request
from train.common.detection_data import build_cache
build_cache(**cache_request(DetectionData(dataset="coco"), 320, 42))
```

* **Family and recipe** (`train/api/detection_models.py`). `yolo12` trains this task only: a family of another task given here exits 2 naming the families of this one, and the other ten tasks refuse
  `yolo12` the same way. The library's `YOLOv12MultiTask` has five scales and the API offers two: `n` (2,788,592 parameters) and `s` (10,413,504), both at 80 classes in 682 weights. The model is built with
  its detection head only, so it returns one tensor of raw DFL box logits and class logits, `(batch, 2100, 144)` at 320 px (2,100 anchors at the strides 8, 16 and 32, and 4 x 16 + 80 columns); the adapter
  proves the anchors and the width against the built graph. No `model_args` key is offered: 7 keys are given by the task and 16 are refused by name with their reasons (the six legacy flags a user may carry over among them), and a census holds the
  two tables equal to the signatures of the two library callables in both directions. The recipe is AdamW at a peak learning rate of 0.002, weight decay 1e-4, a per-variable gradient clip of 1.0 (the legacy
  trainer `train.yolo12.train_coco`'s clip, deleted by plan 0cf2bb0d, not a global-norm one), 3 warmup epochs, a cosine to 0.01 of the peak over the whole run (the warmup is inside it, so a run shorter than the warmup exists), batch 64, 60 epochs,
  patience 70, no weight EMA, `jit_compile` off (the loss selects anchors by a boolean mask whose shapes depend on the data), `float32` only, and a stateless horizontal flip that mirrors the boxes with the image as the
  only augmentation: no mosaic, no letterbox, no multi-scale. Every rate, the batch, the optimizer and the schedule are the recipe's: a field that differs is refused by name, naming the recipe's value. The 9
  differences from the legacy trainer, each with its reason, are `DIFFERENCES` in `detection_models.py`.
* **Data and the cache** (`train/common/detection_data.py`). `data.root` is the COCO 2017 directory (`/media/arxwn/data0_4tb/datasets/coco_2017`, read only: `annotations/instances_train2017.json`,
  `instances_val2017.json`, `train2017/`, `val2017/`). A run reads a CACHE of it, at one square size: every image stretched whole onto the square (PIL bilinear, the one stretch that the cache, `predict` and the scorer
  share), its labels `(64, 5)` as `[class, x1, y1, x2, y2]` normalized and padded with -1 (the first 64 non-crowd boxes), its COCO id and original size, and the
  ground truth of the two held-out splits with every annotation in it. A crowd region is ground truth only (an ignore region for the scorer) and is never a trained box. A seeded cut of train2017 gives
  `data.max_train_images` fit images (20,000) and `data.select_images` other ones (500), disjoint; the 5,000 images of val2017 are the test split, scored once, after `fit`. The 80 classes are read from the json. The
  cache is `<data.cache_dir>/coco<size>_<digest>/` (`data.cache_dir` is `/media/arxwn/data0_4tb/derived`; a directory inside a git tree is refused) and holds 25,500 images of 320 x 320 x 3 bytes, 7.83 GB. Its name
  carries a digest of the size, the resize function, the seed, the counts, the 64 label rows and the size and modification time of the two jsons, and the content is checked against it: a request for another
  size, seed or count is refused naming the inputs that differ. Every file is written under a partial name and renamed, an existing file is never rewritten, nothing is deleted, and `complete.json` is written last. **A
  run never builds the cache**: with none, an incomplete one or one built for another request it exits 2 before the claim, saying what to do. In the data probe 87 of the 849,949 train boxes fell past the 64 label rows (0.01 percent), and the probe projected a cold build of the 25,500 images
  from the rotating disk at 45.3 images per second, 9.4 minutes, from 2,000 images (recorded measurements of the data probe, which no test repeats). The two real cold builds (seeds 42 and 43) took 719 s and 699 s, 35.4
  and 36.5 images per second, about 12 minutes each, so they ran 28 and 24 percent longer than the projection (recorded measurements of those two builds, which no test repeats); the refusal that asks for a cache states the
  build time of the request's own image count (fit, selection and test) at the measured 35 to 36 images per second.
* **Keys of the task** (`python -m train object_detection` lists all, with their help; the shared groups and top-level keys mean what they mean for the other tasks). `data.dataset` is required (`coco`).
  `transform_args` holds the one key `image_size`, a multiple of 32 (the strides 8, 16 and 32: any other side fails inside the model at build with an unreadable concatenation error, so it is refused before the claim), and
  the cache is built for one size, so another size needs its own cache. There is no `augment` key and no `loss_args` group, and `batch_size` and every `optim_args` field are the recipe's.

<!-- keys-of: object_detection -->
| Key | Default | Read at |
|---|---|---|
| `data.format` | `"coco"` | `DetectionData`; the only value |
| `data.root` | `null` | `train.api.detection_args.cache_request`; null is the COCO directory above |
| `data.cache_dir` | `null` | the same function; null is the derived directory above |
| `data.max_train_images` | `null` | the same function; null is 20,000, and the cache holds exactly this many fit images |
| `data.select_images` | `null` | the same function; null is 500 |
| `transform_args.image_size` | `"auto"` | `train.api.detection_args.detection_facts`; auto is 320, the size of the cache |
| `metric_args.watch_metric` | `"auto"` | `DetectionMetricArgs`; auto is `val_map50`, the only value accepted |
| `metric_args.watch_mode` | `"auto"` | the same class; auto is `max`, the only value accepted |

* **Box overlay** (`analysis_args.figures`): `visualizations/epoch_NNN_detections.png` after epoch 1, every `epochs // 20` epochs and at the end: four fixed selection images (the first four of the first selection batch that carry a trained box, in stream order; nothing is sampled, so no random generator moves), each with its ground-truth boxes (green, solid, class) and the detections the instrument's own decode and per-class NMS give at a score of 0.3 or more, the five best (red, dashed, class and score), clipped to the image, the title carrying that epoch's `val_map50`. Moved from the legacy COCO trainer's `COCOVisualizationCallback`; the legacy segmentation panel is not moved (the task trains the detection head only) and the legacy decode (no NMS) is replaced by the instrument's. One graph-compiled `training=False` forward of the model per drawn epoch: no weight, BatchNorm statistic or random number changes (the task's test compares `training_log.csv` with and without the figure).

  `debug_args.smoke` is refused (the sequence's smoke cap, `data.max_samples`, means nothing for a cache built for exact counts: use `epochs=1` with counts a small cache was built for), and so are
  `analysis_args.conformal_alpha` (a conformal set is a set of classes) and every `precision` but `float32`; the refusals are in the table below.
* **The instrument** (`train/common/detection_run.py`, `dl_techniques/callbacks/coco_map_callback.py`). `val_map50` and `val_map5095` are written into every epoch's logs, so into `training_log.csv`, by a callback that sits before the
  stopper, the checkpoint and the CSV logger, with `val_loss` of the same 500 images beside them. The model runs through a graph-compiled forward (an eager call retraces every grouped convolution), the one decode of the
  repository (`dl_techniques/utils/yolo_decode.py`: one class per anchor, score floor 0.01, per-class non-maximum suppression at IoU 0.45, 100 per class and 300 per image) turns the output into boxes, the one inverse of the
  stretch maps them to each image's original pixels, and `pycocotools` scores them against a ground truth built by the same reader that built the labels. `pycocotools` is the scorer of the legacy `COCOMAPCallback`, whose
  scoring is now lifted into `score_detections` and called by both. **A model that emits nothing scores 0.0, never NaN. A model output that is not finite, or an exception of the scoring, gives NaN with the cause in
  `run.log`, which ends the run as diverged** (the sequence reads a NaN monitor that way), and a selection split with no non-crowd annotation is refused before the claim. Classes with no ground truth in the
  evaluated images are left out of the mean and of the floor. What the tests hold: on the tiny world a faithful detector scores above 0.9, deranged class ids at most 0.1 and boxes shifted by half a width at most 0.2, a model that emits nothing exactly 0.0, and a
  selection split of crowd regions only is refused before the model runs; and the lifted scorer equals an oracle copy of the old callback within 1e-9 on 100 images. The instrument probe on 100 val2017 images gave 1.0 for the ground truth fed in
  as detections, 0.0 for empty detections, 0.0 for deranged class ids, 0.019 for boxes shifted by half a width, 0.0 for `cxcywh` read as `xyxy`, and 1.0 for a detection inside a crowd region where the same box with no
  crowd flag scored 0.2525 (recorded measurements of the instrument probe, which no test repeats). **The decodes share their conventions.** The library decode, the independent numpy decode that the night's checker runs, `predict` and the exported layer all read the head with one set of conventions (the box as distances left, top, right and bottom from an anchor centre at `(i + 0.5) x stride`, the stride order, `reg_max` DFL bins `0` to `reg_max - 1` taken as an expectation, one sigmoid score per class), so their agreement with each other does not show that those are the conventions the loss trains the head with. The test `test_the_loss_and_the_decode_share_their_conventions_a_label_encoded_the_way_the_loss_trains_it_decodes_to_itself` holds that: the loss's own anchors equal the decode's, and the ground-truth boxes of the tiny world, encoded the way the loss encodes its targets, come back from the decode (and from the loss's own box reading) within 1e-3 px; on the real cache the training labels of the 500 selection images scored AP50 1.000000 as detections, and the same labels with x and y swapped 0.0347 (recorded measurement of the first review probe of this phase, which no test repeats).
* **Epoch zero is a calibrated clone.** An untrained detector read in eval mode is saturated (its class logits reach 4e8 to 4e9, every anchor is above the score floor, and its eval loss is 1.7e8 to 1.2e9 against about 25 in
  training mode), so it is not a reference. Epoch zero is the instrument's reading of a throwaway CLONE of the freshly built model whose BatchNorm moving statistics were set by 50 train-mode forward passes of 8 of the
  first 64 selection images (no gradient, no weight change); the clone's class logits then stay under 1 (0.5 to 0.8 in the probe) and its eval loss is 0.91 of its train-mode loss (the logit, loss and ratio figures are recorded measurements of the calibration probe, which no test repeats). The live model, its
  weights and its seed generators are bitwise untouched. The six control models and the 60 null draws that the margin comes from were calibrated by the same number of passes (50) and the same batch of 8, but on the first 64 val2017 images, where a run calibrates on the first 64 SELECTION images that it then scores: the bar compares like with like in the passes and not in the images. Measured on 6 random-init draws (seeds 1 to 6, the real seed-42 selection images, paired), calibrating on the selection images instead moved the AP50 by +1.8e-5 on average (1.28e-4 to 1.46e-4) and by 6.0e-5 at most, in either direction (3 draws higher, 3 lower), at most 1.2 percent of the margin of 0.005 (recorded measurements of the review probe of this phase, which no test repeats). The summary's `epoch_zero` holds the loss, AP50 and AP50:95 of that clone, and whether it was the larger term of the bar.
* **The bar has two parts, and both are required.** (1) `success_value`, the best selection `val_map50` (the epoch `best_model.keras` holds), is STRICTLY above `success_threshold`, `max(prior, epoch zero) + margin`.
  The prior is the AP50 of a detector that puts each class's mean fit box at the centre of every image and scores it by the class's share; epoch zero is the clone above; the margin is
  `ceil_to_0.005(max(3 sqrt(2) x control_sd, null_p99))` (`margin_of` in `train/api/tasks/dino.py`, the one function both bars use, read through `margin_row` in `train/api/detection_models.py`), from six random-init calibrated models scored through the same instrument
  (`control_sd`: 3.6631e-05 for `n`, 8.5338e-05 for `s`, and 3 sqrt(2) times it is 0.000155 and 0.000362) and 60 random-init calibrated draws (`null_p99`, the 99th percentile of the best of E draws above a single
  draw, E up to 60: 8.8508e-04 and 7.4364e-04). Both round up to 0.005, so the margin is set by the rounding step and not by the noise: the larger term is 5.6 times under it for `n` and 6.7 times for `s`. (2) At the best epoch at least `floor`
  classes that have ground truth in the 500 images have an AP50 above 0: `floor_of` is `ceil_to_5(class_count_p99 + 5)` with the 99th percentile of the number of classes the 60 random draws and the prior reach (15.4 and
  17.0), which is 25 of the 79 classes that have a non-crowd box among the 500 images. It is the guard against a model that learned one or two classes. A random-init model, an empty model, the prior detector, a
  model that learned one class only and a run that meets one part only each miss: exit 1, the run kept, and `results_summary.json` says which (`bar.part1` and `bar.part2`, beside `prior`, `epoch_zero`, `margin`,
  `floor`, `best`, `best_epoch_reread` and `selection`). `best_epoch_reread` is the AP50, the number of classes above 0 and the AP50 of each class (`per_class_ap50`, by COCO category id, `null` for a class with no ground truth) read again from the best weights at the end, with the difference of the AP50 from the logged value. A term that is not a finite number
  has no threshold: part 1 is missed and the text names the term.
* **What the gate will and will not show.** From scratch, in short runs, a YOLOv12 learns almost nothing on COCO: the learning-rate probe (10 classes, 128 px, 2,000 images, 15 epochs) reached AP50 0.0066, 0.0123 and 0.0223 at
  learning rates 3e-4, 1e-3 and 2e-3, and the assigner probe (30 epochs) 0.0296 and 0.0302 for the legacy loss and 0.0336 and 0.0299 for the reference form, with 3 classes above 0 for the legacy loss; the classes that carried it
  were person and dining table (recorded measurements of the two probes, which no test repeats). The margin of 0.005 is set by the rounding step (above). So the gate shows that the wiring works and the metric moves, and a run that crosses the bar crossed a small margin on a
  weak detector. It does not show that the detector is good, that 0.002 is the best learning rate for 320 px, or anything about the published AP of the reference recipe, which trains far longer at a larger size and was not run here.
  What the gate measured is in its block.
* **Choices a reader meets, and what they cost.** The clip is per variable at 1.0, as the legacy trainer's, not a global-norm clip: the learning-rate probe ran that optimizer. The learning rate 0.002 is the best of
  a grid of three, so it is at the edge of the grid, chosen at 128 px on 10 classes and not at the size of the run. The assigner is the library's legacy one: the reference form (`score^1.0 x iou^6.0`, top-13 inside the box) gained
  0.0019 AP50 against a threshold of 0.01 (the larger of the probe's seed spread, 0.0037, and 0.01), so it was not adopted. The decode is single-label (one class per anchor): the multi-label form gained 0.0018 against the
  same threshold. The lifted scorer cuts a box that overhangs the left or top edge to the image, where the legacy callback kept its unclipped width and so shifted it inward, so a `val_map50` that the legacy
  `COCOMAPCallback` recorded is not comparable to this task's on a model that emits such boxes.
* **Resume.** `resume_interrupted=true` with the same `out` and request continues a killed run. Weights and optimizer are restored by the shared sequence, and the training stream is derived from the seed and the steps
  completed, so the resumed run is NOT the unkilled run's trajectory (`resume_stream_exact` stays false). The loss holds no state that a mid-epoch copy could pair with older weights, so `checkpoint_args.backup_every_steps`
  is accepted (a real SIGKILL chain with a mid-epoch copy resumes in a test).
* **The record, `predict` and `export`.** The record is the eleventh record kind: a run writes `task.json` (schema version 2, the eleventh record kind) before its first epoch: `class_names`, `input_size`, `channels`,
  `normalize`, `mean`, `std`, `reg_max`, `strides`, `box_format`, `resize`, `decode` and `output` (`box_and_class_logits`); a resume compares the ten from `class_names` to `resize`. `predict model=<run> data=<image or directory> out=<new directory>` writes one float32 `<stem>.npy` of shape `(n, 6)` per image, the columns `x1, y1, x2, y2, score, class`, in the ORIGINAL
  pixels of the image, and LAST `index.json` (`columns`, `class_names`, the count of each); an image with nothing above the score floor gives `(0, 6)`. The image is stretched by the cache's stretch and mapped back by its
  inverse, and a box the cut to the picture leaves without area is dropped, so what is written is what the scorer scores. The model runs on ONE image at a time: an image's detections do not depend on the folder it
  is in, and the same bytes give the same bits. `export` writes a served model at the trained size only (another size is refused before a file is written) that takes pixels in [0, 1] and returns `(batch, 2100,
  84)` at 320 px: for each anchor the box `x1, y1, x2, y2` normalized to [0, 1] of the side, not clipped, then the 80 class scores after a sigmoid. Non-maximum suppression, the score threshold, the multiplication
  by the original size and the clip are left to the caller; the export note says so. **`keras` and `saved_model` are written, `tflite` is written when the export's own check passes, and `onnx` is refused by name**: Keras 3.8 lowers every grouped `Conv2D`
  (the stem and every class branch have one) to an XLA-compiled function that `tf2onnx` cannot convert, so the exporter writes a file, reports success, and `onnxruntime` then refuses to load it
  (INVALID_GRAPH). A control test exports the served model through the unrefused path and expects `onnxruntime` to refuse it; the day it loads, that test fails and says to lift the refusal. **`tflite` is not unconditional**: `export`
  compares the converted file with an eager call of the served function on a check batch and, when the two differ by more than `1e-4 x max(1, the largest value)` (`TFLITE_CHECK_RTOL`), refuses the cell (exit 2, with the numbers; no `.tflite` file and no `task.json` beside it are written, but the SavedModel that the converter read, `<out>.saved_model`, stays beside the requested path, because `export` never deletes a file it wrote: a retry is refused until it is moved away). The help of `export` and the note it logs beside every file it writes say the same.
  Two models of 3 and 4 optimizer steps, whose BatchNorm statistics were not settled, were refused at 0.175 and 0.227 against 0.000825, the same 4-step model with its statistics calibrated was written, and a model of 120 steps was written
  (recorded measurements of the gate rehearsals, which no test repeats); whether a trained 320 px model passes is read at the gate, which reports a refusal with its numbers (the plan required `keras` and `saved_model` and offered `tflite` only if it matches). Measured through the real `export` function at
  128 and 320 px on the CPU: the worst difference from the served function was 0.0 for `keras`, 7.2e-7 on boxes and 1.5e-6 on scores for `saved_model`, and 1.7e-6 and 4.7e-6 for `tflite` (built-in operators only,
  no `Flex`), against bounds of 1.8e-4 to 2.9e-4 on boxes and 1e-4 on scores; these are recorded measurements of the export probe, which no test repeats (the tests hold the bounds). The `.keras` file names `ServedDecode`,
  a layer of the `train` package, so it loads only where `train` is importable (a SavedModel and a tflite file carry no Python class). `best_model.keras` of a run is the raw model and loads without `train`. A model that
  is not the record's (another size, anchor count or class count) is refused before a file is written.
* **`init`.** An `object_detection` run seeds an `object_detection` run of the same variant, and no other pair is taken. The same classes copy every weight at any image size: 682 of 682 for `n` and `s` (nothing in a
  convolutional detector depends on the side). Another class list resets the three class branches of the head, `detection_head/cls_branch_0` to `2` (66 weights), copies the other 616 and drops the source's 66: the
  head is the record's `class_names` (the same names in another order reset it too). Every other pair is refused before the claim, with nothing claimed, by the engine's sentence that names both sides and what
  the target takes: `vit (image_classification) cannot seed yolo12 (object_detection); yolo12 takes weights from yolo12 (object_detection)`, for a classifier, a DINO backbone or any other task's run, and a
  detection run into any other family the same way. No warm start from a classifier or a DINO backbone is declared, because none was measured. **`n` into `s` (or `s` into `n`) is refused after the claim**, by the weight check
  (656 of 682 weights have no source weight of their shape, nothing is assigned), and leaves a claimed run directory with its config and log but no weights: the variant is not a record key that a pre-claim comparison reads. Under `init` the epoch zero is the instrument's reading of the LOADED weights as they are (trained BatchNorm statistics, nothing calibrated), the bar's epoch-zero term is that reading
  (`max(prior, loaded AP50) + margin`, so a fine-tune must beat its source by the margin, and the summary repeats it as `loaded_success_value`), and the split is counted by the seeded cut (`same_split` for the same seed and counts). Under a class change that loaded reading is taken with the three class branches reset: their BatchNorm statistics are back at mean 0 and variance 1 and
  are not calibrated (the loaded model is read as it is). That did not saturate it in the one case measured, which is a 128 px source with 10 classes and an AP50 of 0.03: the one trained detector on disk (`n`, 10 classes, 128 px, from the assigner probe), moved into 5 classes by the production transfer, read class logits up to 4.0
  with its eval loss 1.007 times its train-mode loss and an AP50 of 0.0052 on the 5 classes, where the same model with its class branches calibrated read 4.9, 1.009 and 0.0062 and a fresh uncalibrated model read 3.9e8 and 5.0e6 (the calibration bounds are 30
  and 2.0); in that case the term was a weak reference after a class change, not a degenerate one. No probe read a class change out of a trained 320 px run, and the gate has no class-change arm, so the term there may be weaker or stronger (recorded measurements of the review probe of this phase, which no test repeats).
* **What is refused, and the message.** Before the run directory is claimed (exit 2, nothing claimed); a message quoted with `<run>`, `<out>` or `...` is abbreviated there, and each piece between those marks is the code's own, in that order:

| Case | Message |
|---|---|
| a family of another task | `Invalid value for 'model': the family 'vit' trains image_classification, not 'object_detection'; the families of 'object_detection' are yolo12` |
| `model=yolo12/m` | `Unknown variant 'm' for family 'yolo12'. Run 'python -m train list_models' for the variants.` |
| `epochs=100` | `Invalid value for 'epochs': 100 is above 60, the longest run the bar's null was measured for (...); train at most that many epochs` |
| `transform_args.image_size=100` | `Invalid value for 'transform_args.image_size': 100 is not a multiple of 32: the detector's feature maps are at strides 8, 16, 32, and ...; use 96 or 128` |
| `optim_args.lr=0.01` | `Invalid value for 'optim_args.lr': 0.01; the recipe fixes it at 0.002 (the measured basis of the bar's margin and of the learning rate), and no run of this task varies it` |
| `batch_size=32` | `Invalid value for 'batch_size': 32; the recipe fixes it at 64 (the batch the learning rate was measured at), and no run of this task varies it` |
| `model_args.reg_max=8` | `Invalid value for 'model_args.reg_max': reg_max is not offered by 'yolo12' (the loss, the decode and the record are built for 16 DFL bins, ...), got 8` |
| `precision=mixed_float16` | `Invalid value for 'precision': expected float32 for object_detection (the loss's box and class terms and the DFL softmax were never measured in a mixed precision), got 'mixed_float16'` |
| `metric_args.watch_mode=min` | `Invalid value for 'metric_args.watch_mode': expected auto or 'max', got 'min'; the success bar is a statement about the best val_map50 of the selection split, ...` |
| `init` from a classifier run | `Invalid value for 'init': vit (image_classification) cannot seed yolo12 (object_detection); yolo12 takes weights from yolo12 (object_detection)` |

* **Limits.** The task trains at 320 px on a 20,000-image subset of train2017, with a stretch resize, one horizontal flip and no mosaic, letterbox or multi-scale training, for at most 60 epochs: it is not
  the reference recipe, and nothing here is a claim against its AP. The bar's margin and floor are measured on random-init models and a prior detector and say nothing about a model that has learned. The
  learning rate was chosen by a probe at 128 px on 10 classes. `n` and `s` are offered and `m`, `l` and `x` are not. A variant or an `epochs` that the null has no row for is refused, never carried over. One dataset, COCO 2017,
  is read, through a cache that a user builds once and that is never deleted by the code. A detection run seeds only a detection run, and a detection model is no source of another task. The
  legacy trainer `train.yolo12.train_coco` was deleted by plan 0cf2bb0d (`src/train/configs/object_detection/yolo12_coco.yaml` replaces it, the flag table is below); `train.models.yolo12.train_multitask` (moved with its directory) is unchanged, and the library loss and decode this task calls are the ones it calls. The overlay callback moved to `train/common/detection_run.py`.

The block that ends this section, "Measured: the detection gate" (plan d5e5ea4c: its GPU gate has run), holds the numbers of the Phase 4m gate and the HEAD they were measured on.

<!-- detection-gate:begin -->
**Measured: the detection gate** (plan d5e5ea4c: the gate of the detection task: a two-epoch control and a main run of
`yolo12/n` on a COCO subset of 20,000 fit and 500 selection images at 320 px, a repeat of the main run at the next seed, a
two-epoch run started from the main run, a two-epoch wiring run of `yolo12/s`, the refusal of a classification run as an `init`,
and `predict` and `export` on the CPU). Run on the code HEAD `8f486fad35913561a65ff20a44c883e91cb5b756` of the branch
`train-api/phase-4m`, one job at a time, at the recipe's rates: no optimizer key and no batch key is on any command line, so the
batch is 64 and the learning rate 0.002. The test files `tests/test_callbacks/test_coco_map_callback.py`,
`tests/test_train/test_api/test_detection_task.py` and `tests/test_train/test_api/test_detection_task_wiring.py` differ only in
that their guard tests were strengthened in the test-only fix round after the night: planted mutants had survived Phase A, and
the files of that fix round, run again on the CPU with the same mutants, make every one of them fail (the proof is recorded in
this plan's `scratch_gate` directory), with no change under `src/`. The test file
`tests/test_train/test_api/test_the_forecasting_docs_state_the_numbers_of_the_code.py` differs only in that it holds the flag
that says whether the detection gate has run, the status words of the documents that state it, and a guard test of this block's
own restart, rerun and failed-Phase-A words. The five commits after the gate HEAD change only `src/train/AGENTS.md` and
`src/train/README.md` under `src/`, `REPO_MAP.md`, `research/roadmap/20261117_train_api_init_from.md` and
`research/roadmap/2026_train_scripts.md` outside `src/` and `tests/`, and 4 files under `tests/` (the ones named above). The
runs ran on an NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, no `--gpu`), the refusal, `predict` and `export` on the CPU;
every GPU job started only with the free GPU memory of its own arm (13,312 MiB for `n`, 21,504 MiB for `s`). For `n` that floor
is above the largest peak of the framework's allocator that an arm's own log reports (11,912 MiB) and not above the largest peak
of the process read from nvidia-smi (18,856 MiB, shown per run in the table below); for `s` it is above the allocator's (19,419
MiB) and above the process's (20,144 MiB). The floor is a start condition and no guarantee against another tenant of the card.
The data were the caches of seed 42 and seed 43 (`coco320_b1c0264e1fa91e1d` and `coco320_eba70a32109ce529`), whose complete
marker and digest were checked before the first job and again at the end. Each log names the HEAD and the worktree `src` as the
origin of `dl_techniques` and `train`; the `best_model.keras` and the `final_model.keras` of every source run kept their sha256
through every job. With none of the new rows used nothing changed: three CPU reference runs (API classification, the legacy
convnext trainer, API segmentation) reproduce the runs recorded before Phase 4g exactly (`GOLDEN: EXACT for api, convnext,
seg`), the `checkpoint` key that Phase 4g renamed `init` aside. Before those, the same night ran this work's targeted tests on
the CPU at that HEAD: 92 pytest commands, which overlap, so 5,739 test executions (5,736 passed, 0 failed, 3 skipped) of 5,622
distinct tests, of which 5,619 passed, 0 failed and 3 were skipped, and 142 of 146 planted mutants made their tests fail (4
survived, 0 specs stale, not run), so the Phase A verdict was FAIL, the night's own verdict, which stays: four planted mutants
survived, S12, B1, B9 and T5, because their guard tests were too weak to fail under them, and the test-only fix round after the
night (its test files are named above) makes all four of them RED on the CPU, with no change under `src/`. Of the gate's claims,
132 hold, none misses and none lacks data (3 further checks, marked extra in
`plans/plan-*-d5e5ea4c/scratch_gate/gate_numbers.md`, hold too); those claims are the checks of the files and the code
predictions only, and the result predictions are not among them (see the paragraph on the predictions below). Every number is
read by script from the runs' own files and the night's logs.

**The restart.** The night did not run in one piece: `night_status.txt` holds 3 `START night batch` lines for the HEAD
`8f486fad`, so the batch was launched that many times on the same HEAD, and a later launch skips by their done markers the jobs
that had finished. The first launch was stopped while `det_init` was running: its `start` line has no `ended` line in that
launch, and the directory it had claimed, `p4m_gate_det_init_8f486fad`, holds no `results_summary.json` and no
`best_model.keras`; `gate.sh` never reuses or deletes a claimed directory, so it was kept as it is and the finished run is
`p4m_gate_det_init_8f486fad_r2`, the one every number of `det_init` in this block is read from. The second launch was refused by
the pre-claim validation (`validate_arms.sh`) before any job started: its check `det_init_future` failed. That check expects
`det_init` to refuse an `init` that names a run directory which does not exist yet, which cannot hold once the directory of
`det_main` exists; the validation of the restart skips it when the source's directory exists and says so in a NOTE line of its
log, and the validation as a whole, that check included, had passed on this HEAD before the first job of the night ran. The last
launch ran `det_init` and `det_s_e2` and skipped, by their done markers, `det_e2`, `det_main`, `det_init_cross_refused`,
`predict_export` and `det_repeat`.

**How the length was chosen.** The wall rule, written before any run, took the steady epoch of `det_e2` (119.5 s, the median of
the epochs after the first), its first-epoch extra (352.3 s: the trace and the compile) and its overhead (393.7 s: the
epoch-zero reading, the best epoch read again and the two test passes), priced one run at 30 epochs at 4,330 s, and two runs
with `det_init`, `det_s_e2` and a slack of 1,200 s at 12,996 s of the 14,400 s ceiling of Phase C's own clock, and chose 30
epochs, and the repeat ran. `det_main` took 4,823 s, 1.11 times the projection.

| Arm | Run | Best `val_map50` (epoch of) | Epoch zero | Prior detector | Margin | Threshold | Classes above zero (floor) | First part, second part | Verdict | Test AP50 (best checkpoint) | Step wall | Peak GPU memory (nvidia-smi, the process) | Wall | Recompute gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `det_e2` | `yolo12/n`, the two-epoch control, seed 42, 2 epochs | 0.0011 (2 of 2) | 0.0000 | 0.0001 | 0.0050 | 0.0051 | 6 of 25 | missed, missed | missed, exit 1 | 0.0006 | 382.9 ms | 18,856 MiB | 985 s | 0.00000 |
| `det_main` | `yolo12/n`, the main run, seed 42, 30 epochs | 0.0411 (24 of 30) | 0.0000 | 0.0001 | 0.0050 | 0.0051 | 40 of 25 | met, met | met, exit 0 | 0.0271 | 427.6 ms | 18,856 MiB | 4,823 s | 0.00003 |
| `det_repeat` | `yolo12/n`, the repeat at the next seed, seed 43, 30 epochs | 0.0444 (23 of 30) | 0.0002 | 0.0002 | 0.0050 | 0.0052 | 38 of 25 | met, met | met, exit 0 | 0.0231 | 407.5 ms | 18,856 MiB | 4,750 s | 0.00002 |
| `det_init` | `yolo12/n`, the run started from `det_main`, seed 42, 2 epochs | 0.0378 (1 of 2) | 0.0411 | 0.0001 | 0.0050 | 0.0461 | 43 of 25 | missed, met | missed, exit 1 | 0.0256 | 462.7 ms | 18,856 MiB | 1,270 s | 0.00000 |
| `det_s_e2` | `yolo12/s`, the wiring run of the larger variant, seed 42, 2 epochs | 0.0018 (2 of 2) | 0.0001 | 0.0001 | 0.0050 | 0.0051 | 13 of 25 | missed, missed | missed, exit 1 | 0.0011 | 583.9 ms | 20,144 MiB | 1,032 s | 0.00001 |

**Outcomes.** `det_e2` missed both parts of the bar: its best `val_map50` 0.0011 (epoch 2 of 2) is not above the threshold
0.0051, the larger of the prior detector's 0.0001 and the epoch-zero 0.0000 plus the margin 0.0050, and 6 of the 79 classes with
ground truth have an AP50 above zero, below the floor of 25. `det_main` met the bar: its best `val_map50` 0.0411 (epoch 24 of 30)
is above the threshold 0.0051, the larger of the prior detector's 0.0001 and the epoch-zero 0.0000 plus the margin 0.0050,
and 40 of the 79 classes with ground truth in the selection images have an AP50 above zero at the best epoch, against the floor
of 25. `det_repeat` met the bar: its best `val_map50` 0.0444 (epoch 23 of 30) is above the threshold 0.0052, the larger of the
prior detector's 0.0002 and the epoch-zero 0.0002 plus the margin 0.0050, and 38 of the 80 classes with ground truth in the
selection images have an AP50 above zero at the best epoch, against the floor of 25. `det_init` missed the first part of the
bar: its best `val_map50` 0.0378 (epoch 1 of 2) is not above the threshold 0.0461, the larger of the prior detector's 0.0001 and
the epoch-zero 0.0411 plus the margin 0.0050; 43 of the 79 classes with ground truth have an AP50 above zero at the best epoch,
against the floor of 25. `det_s_e2` missed both parts of the bar: its best `val_map50` 0.0018 (epoch 2 of 2) is not above the
threshold 0.0051, the larger of the prior detector's 0.0001 and the epoch-zero 0.0001 plus the margin 0.0050, and 13 of the 79
classes with ground truth have an AP50 above zero, below the floor of 25.

**On val2017.** On val2017, which selected nothing, the best checkpoint of `det_main` scores AP50 0.0271 and `map5095` 0.0154,
below its selection AP50 by 0.0139; its last weights score 0.0281. On val2017, which selected nothing, the best checkpoint of
`det_repeat` scores AP50 0.0231 and `map5095` 0.0128, below its selection AP50 by 0.0213; its last weights score 0.0252.

**The instrument's own checks.** For each of the 5 arms that trained, `check_detection_run.py` read the best checkpoint again in
a fresh CPU process and found the class count of the second part of the bar equal to the run's own, and an independent numpy
decode of the raw output, written in that script from the head and sharing no code with the library decode (it shares the
library's conventions, which a test of the repository ties to the loss's own), equal to the library decode on all 500 selection
images of every arm: the same candidates and classes (a class that ties with the best within the score bound counts as the
same), the largest box difference 8.23e-5 px against a bound of 0.01 and the largest score difference 9.10e-8 against 1e-5; the
recomputed AP50 against the CSV's is the last column of the table.

**The init arm.** `det_init` (2 epochs) started from the best weights of `det_main`: it copied 682 of 682 weights and reset 0,
its relation to the source was same_task with the split same_split, and its epoch-zero `val_map50` 0.0411 is `det_main`'s best
0.0411, 0.00000 apart (the loaded weights, read as they are).

**The wiring run.** `det_s_e2` trained `yolo12/s` (10,413,504 parameters, the count of the built model) for 2 epochs against the
margin 0.0050 and the floor 25 of its own row; it claims wiring only, and it missed the bar.

**On the CPU.** `det_init_cross_refused` (a classification run as the `init` of a detection run) exited 2 before any run
directory existed, with the sentence that names both sides and what a detector takes. `predict` and `export` of `det_main` ran 5
commands and 7 checks, all holding: the detections of 8 val2017 images, at their native sizes, equal an independent forward,
decode and stretch inverse to within 0.01 px (the largest difference 0) and 0.0001 in score, and each of the three exported
files equals an independent numpy decode of the raw head to within the bound (0.00012 on the boxes, 0.0001 on the scores), the
largest differences being 1.31e-6 and 1.95e-6; the `onnx` request exited 2 with its cause, nothing written. The gate added only
`p4m_gate_<arm>_8f486fad` run directories (and, for an arm whose first attempt was stopped, the directory of its rerun, which
has the suffix `_r<N>`) to `results/`, and nothing was removed: it held 58 entries before and 64 after, the six added being
`p4m_gate_det_e2_8f486fad`, `p4m_gate_det_init_8f486fad`, `p4m_gate_det_init_8f486fad_r2`, `p4m_gate_det_main_8f486fad`,
`p4m_gate_det_repeat_8f486fad` and `p4m_gate_det_s_e2_8f486fad`.

**Predictions** (written in `arms.sh` before any run, reported and never retuned). About the code, held to claims: `task.json`
before `fit` and the CSV with its three metrics in every row held; epoch zero inside the widened range of its controls held; the
recomputed best epoch within the band of the CSV and the perfect control held; each exit code following the bar held; the
summaries carrying both parts, the row of the variant and the threshold as the sum of its terms held; the init arm copying every
weight, same split, its epoch zero equal to the source's best held; the parameter count of the wiring run held; the refusal of a
classification run as an init held; each export within its check and the refused onnx request held; every GPU job under its
floor held; the HEAD of every log, the growth of `results/` by gate runs only and the cache as recorded held. About the results:
the two-epoch control missing the bar held; the wiring run of `s` missing it held; the main run meeting both parts held; its
best value at least twice the margin held; the spread of the repeat held; the val2017 AP50 near the selection value held; the
init arm missing the bar held; the steady epoch of the control in its range held; the main run's wall within the band of the
rule's projection held.

**What the gate did not measure.** A from-scratch YOLOv12 was trained here at 320 px on 20,000 images, at one learning rate that
a probe chose at 128 px on 10 classes, for the lengths printed above and at two seeds at most. The gate did not measure a longer
schedule, a larger subset, the reference's larger input size, mosaic or letterbox augmentation, mixed precision, a second
dataset, a detector with a pretrained backbone or any comparison with a published AP. The best of the epochs is optimistic by
its distance from the last epochs, which this block does not print; the margin 0.0050 is set by the rounding step of its grid
and not by the noise, and the floor 25 is one that random models nearly reach, so a run that clears both shows that the metric
moves and the wiring holds, not that the detector is good.
<!-- detection-gate:end -->

**Keys**: `key=value` tokens; a dot reaches a group (`optim_args.lr=3e-4`, `data.dataset=cifar10`);
`config=run.yaml` loads a file first and the command line wins over it. A value is read by
the field's type (`true`/`false`, `3e-4`, `null`, JSON for a list or mapping; a string is verbatim). A list is JSON with every text
quoted, and the whole token goes in single quotes for the shell (the list `["pet","background"]` for `data.class_names`);
`[pet,background]` is refused with that sentence in the message, for every list and mapping key of every task. An unknown key, a wrong type or a bad choice is refused with the list of all
problems and a "did you mean". `auto` asks for the family's recipe default.
`data.format` is `builtin` (the library's datasets), `folder` (`data.train_dir`, one directory of
images per class, optional `data.test_dir`) or `csv` (`data.train_csv`, columns `path` and `label`).
**A data file and dotted keys are two layers of one group** (plan 98b866fb 7.1, D-021): `data=<file>` is the path of a YAML
file holding the group, and `data.<key>=` tokens put over it, key by key, so a capped or tweaked run needs no copy of the file.
The same rule holds for all eleven tasks and for the `data: <file>` of a `config=` file; the lowest layer is the `config=` file, then
the group's file, then the dotted keys, and the file's `format` reads dotted keys that state none (`data.path_column=` after a
csv file); a `data.format=` that differs from the file's is refused naming both formats (give a file of that format, or every key on the command line with no file). A key given twice on the command line, a file twice, or a file together with a JSON object for the group is still
refused as a repeated key. `config.json` records the resolved values, as for every key, and not which layer a value came from.
```bash
python -m train image_classification out=auto model=vit/vit_pico data=cifar_100.yaml data.max_samples=2000
python -m train image_segmentation out=auto model=convunext/tiny data=<out>/data.yaml data.max_samples=4000 'transform_args.image_size=[256,256]'
```

**Run configs** (plan 0cf2bb0d). The legacy per-model training scripts that the tasks above replace are run, and tested, as checked-in
config files: `src/train/configs/<task>/<family>_<dataset>.yaml`, one file per replaced script. The TASK is named by the directory (a
config holds no `task` key, because the task is the command word, so a file serves the one command its directory names), and the file is the
`config=` file of that command, the lowest layer, with the command line over it. Paths are relative to the repo root, as every `config=`
path is. The 22 commands (the BEiT MIM run needs a tokenizer run first, so its two commands are one chain with a fixed `out`):

```bash
python -m train image_classification config=src/train/configs/image_classification/vit_cifar10.yaml
python -m train image_classification config=src/train/configs/image_classification/resnet_imagenet.yaml
python -m train image_classification config=src/train/configs/image_classification/cliffordnet_cifar100.yaml
python -m train image_classification config=src/train/configs/image_classification/convnext_v1_cifar10.yaml
python -m train image_classification config=src/train/configs/image_classification/convnext_v2_cifar10.yaml
python -m train image_classification config=src/train/configs/image_classification/beit_imagenette.yaml
python -m train image_classification config=src/train/configs/image_classification/energy_transformer_imagenette.yaml
python -m train image_segmentation config=src/train/configs/image_segmentation/convunext_oxford_pet.yaml
python -m train image_segmentation config=src/train/configs/image_segmentation/accunet_oxford_pet.yaml
python -m train beit_tokenizer config=src/train/configs/beit_tokenizer/vq_vae_rotation_imagenette.yaml out=results/beit_tokenizer_imagenette
python -m train pretrain config=src/train/configs/pretrain/beit_mim_imagenette.yaml model_args.tokenizer_checkpoint=results/beit_tokenizer_imagenette/best_model.keras
python -m train pretrain config=src/train/configs/pretrain/et_mim_imagenette.yaml
python -m train dino config=src/train/configs/dino/dino_v1_imagenette.yaml
python -m train depth_estimation config=src/train/configs/depth_estimation/depth_anything_megadepth.yaml
python -m train object_detection config=src/train/configs/object_detection/yolo12_coco.yaml
python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/nbeats.yaml
python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/prism.yaml
python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/xlstm.yaml
python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/ets.yaml
python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/tirex.yaml
python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/timestral.yaml
python -m train time_series_forecasting config=src/train/configs/time_series_forecasting/mdn.yaml
```

A config holds `out: auto` (a new directory per run, so a repeat never collides), `model` and the data group: the model, the variant
and the dataset are the script's own defaults, and the header comment of the file names the script and the line of each. Every other value
is the recipe's, which carries the script's values with their lines; where a recipe value differs from the script's default on purpose, the
header names the row of this README that says so, and the table below lists the keys. Two configs also carry one `model_args` key because
the library's variant row differs from the script's default and no document said so: `xlstm` carries `mlstm_num_heads: 4` (the
library's small row has 8) and `tirex` carries `patch_size: 4` (its small row has 12). A key on the command line wins over the file
(`... config=<file> epochs=2 data.max_samples=256 out=results/mine`). A run that needs data outside the checkout (the TFDS records,
the ImageNet tree, MegaDepth and the DINOv2 weights, the COCO tree and its cache) is refused before the claim when it is missing, exactly as
a command with no config is.

A config may be a JSON file instead: JSON is a subset of YAML, `config=` reads both through the same loader, and
`tests/test_train/test_api/test_the_readme_commands_run_to_the_claim.py` holds the JSON twin of one config equal to its YAML. Reading a
config needs PyYAML, the optional extra `train` of `pyproject.toml` (`pip install -e .[train]`); without it the command is refused with exit 2
naming the extra, and the tests that read a config fail with that message, they do not skip. `src/train/` is not part of the installed wheel,
so the config files are not package data.

| Config | Replaces | Keys that differ from the script's defaults, on purpose | Stated in |
|---|---|---|---|
| `image_classification/vit_cifar10` | `vit/train_vit.py` (deleted, plan 0cf2bb0d) | none | |
| `image_classification/resnet_imagenet` | `resnet/train_resnet.py` (deleted, plan 0cf2bb0d) | none; the deep-supervision flags are not offered | the refusals below |
| `image_classification/cliffordnet_cifar100` | `cliffordnet/train_cliffordnet.py` (deleted, plan 0cf2bb0d) | none on CIFAR-100 (on ImageNet and Imagenette the batch is measured) | "Recipes on ImageNet and Imagenette" |
| `image_classification/convnext_v1_cifar10`, `convnext_v2_cifar10` | `convnext/train_convnext_v1.py`, `train_convnext_v2.py` (deleted, plan 0cf2bb0d) | none; `--stochastic-mode gradient` is not carried (it is `model_args.stochastic_mode=gradient`) | the refusals below |
| `image_classification/beit_imagenette`, `energy_transformer_imagenette` | `beit/train_classification.py`, `energy_transformer/train_classification.py` (deleted, plan 0cf2bb0d) | `epochs`, `batch_size` | "Recipes on ImageNet and Imagenette" |
| `image_segmentation/convunext_oxford_pet` | `convunext/train_convunext_segmentation.py` (deleted, plan 0cf2bb0d) | the monitor | "Recipes" of the segmentation task |
| `image_segmentation/accunet_oxford_pet` | `accunet/train_accunet.py` (deleted, plan 0cf2bb0d) | `batch_size`, the monitor, the loss, the data | "Recipes" of the segmentation task, the refusals below |
| `beit_tokenizer/vq_vae_rotation_imagenette` | `beit/train_tokenizer.py` (deleted, plan 0cf2bb0d) | none | the flag table below |
| `pretrain/beit_mim_imagenette`, `et_mim_imagenette` | `beit/train_mim.py`, `energy_transformer/train_masked_completion.py` (deleted, plan 0cf2bb0d) | the masks and the loss | "Defaults that differ from the legacy trainers" of the pretrain task |
| `dino/dino_v1_imagenette` | `dino/train_dino.py` (deleted, plan 0cf2bb0d) | `epochs`, patience, the head width, the crop size | "Family and recipe" of the dino task |
| `depth_estimation/depth_anything_megadepth` | `depth_anything/train_depth_anything.py` (deleted, plan 0cf2bb0d) | `epochs`, `batch_size`, lr, warmup, patience, image size, a pretrained start | "What differs from the legacy trainer" of the depth task |
| `object_detection/yolo12_coco` | `yolo12/train_coco.py` (deleted, plan 0cf2bb0d) | `epochs`, `batch_size`, lr, patience, image size | "Family and recipe" of the detection task |
| `time_series_forecasting/nbeats`, `prism`, `xlstm`, `ets`, `tirex`, `timestral`, `mdn` | `time_series/<family>/train_<family>.py` and `export.py` (deleted, plan 0cf2bb0d; `python -m train export` replaces the exporters) | `epochs`, warmup; the batch (prism, mdn), the lookback and horizon (tirex, timestral, mdn), the activation and dropout (nbeats), no warmup (ets) | "Defaults that differ from the legacy trainers" of the forecasting task |

What a config does not carry, each with its reason: ResNet deep supervision (the classification task's model has one logits output for
`predict`, `export` and the record, and the legacy loss-weight schedule is not offered); CliffordNet step-based training (`--train-steps`;
the api trains in epochs only); ConvNeXt `--stochastic-mode gradient` (measured 1.8 points below depth mode and 12 percent slower, in the
5-epoch CIFAR-10 pair of `src/train/models/convnext/README.md`); the AccUNet synthetic data mode (a smoke device; `data.max_samples` serves smoke
runs) and its binary Pet mask: the legacy `oxford_pets` mode collapsed Oxford-IIIT Pet to one foreground class, the api's `oxford_pet` has
the three classes `pet`, `background` and `border`; DINO variants base, large and giant (no measured margin row); YOLOv12 scales m, l and x
(memory not measured) and its segmentation head (the detection task trains detection only); the MDN multi-task embedding (no multi-task
series bank). The seven legacy scripts below stay and get no config, each for the reason given: `bfunet/train_unet_denoiser.py`,
`train_bfcnn_denoiser.py` and `train_convunext_denoiser.py` (the api's parity against them is a recorded miss, and four evaluation scripts
and five paper scripts import their modules); `gpt2/pretrain.py` (two retained pretrainers import it) and `gpt2/finetune.py` (it continues a
`.keras` of that trainer, which `init` cannot read); `bert/finetune.py` (`deploy.py` imports it) and `bert/wikipedia/finetune.py` (both
fine-tune an encoder that only the legacy masked-language pretrainers produce, and the api has no such task).

**A README in every replaced directory.** A directory whose trainer a run config replaced keeps a `README.md` that says how to train that model through the config: the one command, the config and what it sets, a table from each old flag to its new key (or to the reason it is refused), what is not carried over, and the files a run writes. They are the 18 directories of the package `train.models` (`src/train/models/<name>/`, flat by leaf name, `train.models.<name>` as a python path): `vit/`, `resnet/`, `beit/`, `energy_transformer/`, `dino/`, `yolo12/` (which also documents the retained multi-task trainer, run by file path: `python src/train/models/yolo12/train_multitask.py`), `nbeats/`, `prism/`, `xlstm/`, `ets/`, `tirex/`, `timestral/` and `mdn/`, beside the older `convnext/` (which also holds the retained `train_convnext_v2_mae.py`), `convunext/`, `accunet/`, `cliffordnet/` and `depth_anything/`. Every other trainer directory is still at the top level of `src/train/`. Their commands are run up to the claim by `tests/test_train/test_api/test_the_readme_commands_run_to_the_claim.py`, as the commands of this file are.

**The BEiT, Energy Transformer and DINO scripts, flag by flag (plan 0cf2bb0d).** The six scripts of the `beit`, `energy_transformer` and `dino`
trainer directories (their classification, MIM, tokenizer, masked-completion and DINO trainers) are deleted, and with them the two shared
`common` modules of the first two directories (the pieces other code used, `load_frozen_tokenizer`, `EnergyTraceCallback`, the optimizer builder and the
dataset constants, live in `train.common`). Each of the three directories keeps a README of its own (`src/train/models/beit/README.md`, `src/train/models/energy_transformer/README.md`, `src/train/models/dino/README.md`) that carries the flag table of its scripts beside its commands; the tables here are the same. The `--flag`
column is the script's flag as of BASE `ba16da8fb`; the defaults the new commands take are the configs', not the scripts', where the "Keys
that differ" column above says so. Frozen copies of the scripts' defaults, each with the source line and the file's sha256, are literals of
`tests/test_train/test_api/test_the_imagenet_and_imagenette_recipes.py`, `test_beit_tokenizer_families.py`, `test_pretrain_families.py` and
`test_dino_families.py`.

Flags all six scripts had:

| Flag | Now |
|---|---|
| `--dataset` | `data.dataset` (`cifar10`, `imagenette`; `image_classification` also takes `mnist`, `cifar100` and `imagenet`) |
| `--image-size` | `transform_args.image_size` (auto: 224 for imagenette, 32 for cifar10); for `dino` it is the side of EVERY crop, global and local |
| `--batch-size`, `--epochs` | `batch_size`, `epochs` |
| `--no-augmentation` | `transform_args.augment=none` on `image_classification`, `transform_args.augment=false` on `beit_tokenizer` and `pretrain`; `dino` has no key (its augmentation is the multi-crop map, fixed) |
| `--validation-split`, `--max-samples` | `data.validation_split`, `data.max_samples` |
| `--learning-rate`, `--optimizer`, `--lr-schedule`, `--warmup-epochs` | `optim_args.lr`, `optim_args.optimizer`, `optim_args.schedule`, `optim_args.warmup_epochs` |
| `--weight-decay` | `optim_args.weight_decay`; an sgd decay on the `beit` and `energy_transformer` classifiers is refused before the claim, as the scripts refused it |
| `--gradient-clipping` | `optim_args.global_clipnorm` (a GLOBAL norm; `clipnorm` is the per-variable clip, another thing; the `energy_transformer` classifier refuses a null global clip) |
| `--early-stopping-patience` | `checkpoint_args.early_stopping_patience` |
| `--max-steps` | not offered: no run caps its steps; `data.max_samples` caps the train pool and `debug_args.smoke=true` is one epoch on at most 512 train samples |
| `--output-dir`, `--experiment-name` | `out` (a run directory; `out=auto` makes one under `results/`) |
| `--seed` | `seed` |
| `--gpu` | `devices` (an index inside the visible devices); the config files never set it |

The BEiT and Energy Transformer classification scripts (task `image_classification`):

| Flag | Now |
|---|---|
| `--variant` | `model=beit/beit_tiny`, `beit_small`, `beit_base` or `beit_large`; `model=energy_transformer/et_tiny`, `et_small` or `et_base` |
| `--patch-size` | `model_args.patch_size` (auto: 4 at a side of at most 32 px that 4 divides, 16 otherwise; one that does not divide the side is refused before the claim) |
| `--drop-path-rate`, `--dropout-rate`, `--num-steps` | `model_args.drop_path_rate` (`beit`), `model_args.dropout_rate`, `model_args.num_steps` (`energy_transformer`) |
| `--num-classes` | not a key: the dataset has its own |
| `--pretrained-encoder` | `init=<a pretrain run's out>` (the encoder is transferred by name, as the script's guard did); `model_args.pretrained` other than false is refused |
| refused whatever the value | `model_args.kernel_regularizer`, `include_top`, `name`, `use_shared_relative_position_bias` (each with its reason in the message; `src/train/api/recipes.py`, `NOT_OFFERED`) |

The BEiT tokenizer script (task `beit_tokenizer`):

| Flag | Now |
|---|---|
| `--downsample-factor` | `data.patch_size` (the side of the cell one code describes; it divides `transform_args.image_size`) |
| `--num-embeddings`, `--embedding-dim`, `--hidden-channels`, `--num-res-blocks`, `--commitment-cost`, `--use-ema` | `model_args.<the same name>` (the codebook is 512 for cifar10 and 8192 for imagenette when not typed) |
| not carried | the encoder, decoder, gradient mode, distance mode, k-means start, dead-code reset and the two extra loss terms of the constructor are refused by name with a reason (`src/train/api/tokenizer_models.py`, `REFUSED`) |

The BEiT MIM and Energy Transformer masked-completion scripts (task `pretrain`, `model=beit_mim/<variant>` or `et_mim/<variant>`):

| Flag | Now |
|---|---|
| `--variant` | `model=beit_mim/beit_tiny`, `beit_small`, `beit_base`, `beit_large`; `model=et_mim/et_tiny`, `et_small`, `et_base` |
| `--patch-size` | `data.patch_size` (must divide `transform_args.image_size`; auto 4 for cifar10, 16 for imagenette) |
| `--tokenizer-checkpoint` | `model_args.tokenizer_checkpoint=<a beit_tokenizer run's out>/best_model.keras` (checked against that run's `task.json` before the claim) |
| `--num-mask-patches`, `--min-mask-patches-per-block` | `data.num_mask_patches`, `data.min_mask_patches_per_block` (`beit_mim` only; auto scales the recipe's 75 and 16 of 196 patches to the grid) |
| `--mask-ratio`, `--mask-token-frac` | `data.mask_ratio`, `data.mask_token_frac` (`et_mim` only; refused for `beit_mim`) |
| `--drop-path-rate`, `--num-steps` | `model_args.drop_path_rate` (`beit_mim`), `model_args.num_steps` (`et_mim`) |
| masks | the scripts drew the selection and test masks from a shared stateful generator, so the same weights scored a different `val_loss` each pass; the task fixes them (item (1) of "Defaults that differ from the legacy trainers" of the pretrain task) |

The DINO script (task `dino`):

| Flag | Now |
|---|---|
| `--variant` | `model=dino_v1/tiny` or `dino_v1/small`; `base`, `large` and `giant` are not offered (no measured margin row) |
| `--global-crop-size`, `--local-crop-size` | `transform_args.image_size` (every view is rendered at one resolution; the config uses 96, the script defaulted to 224) |
| `--n-local-crops`, `--patch-size` | `data.n_local_crops`, `data.patch_size` |
| `--dino-out-dim` | `model_args.dino_out_dim` (at least 2; the config uses 4096, the script defaulted to 65536) |
| `--teacher-temp`, `--teacher-temp-final`, `--ema-warmup-epochs` | `model_args.teacher_temp`, `model_args.teacher_temp_final`, `model_args.ema_warmup_epochs` |
| `--student-temp`, `--center-momentum`, `--ema-decay-start`, `--ema-decay-end` | refused by name: the measurement record names no value for them; the task uses 0.1, 0.9, 0.996 and 0.9999 |
| `--ema-warmup-steps` | refused: an absolute step count is a constant of one scale; use `model_args.ema_warmup_epochs` |
| `--teacher-temp-warmup-epochs`, `--stateless-augmentation` | refused: the task fixes them (30 epochs, and stateless augmentation on) |
| `--source-image-size` | refused: the record names it only in an 8-epoch diagnostic arm; every crop is decoded at `transform_args.image_size` |
| `--knn-eval-every`, `--knn-bank-batches`, `--knn-query-batches`, `--knn-temperature` | refused: the task fixes the probe to every epoch, a bank of 64 batches, up to 32 query batches and the paper's temperature, the estimator the bar's margin was derived at |
| `--random-init-repeats` | not carried: the task runs no zero-step control (the probe is built with none) |
| `--smoke` | `debug_args.smoke=true`, which is one epoch on at most 512 train samples and is another preset than the script's (tiny, 96 px, 2 epochs, 5 steps) |

The refusals of `dino` are `REFUSED` and `SUPPLIED` in `src/train/api/dino_models.py`, each with its reason, and are what a `model_args` key the table does not offer prints.

**The depth, forecasting and COCO scripts, flag by flag (plan 0cf2bb0d).** The depth script, the seven forecasting scripts (`nbeats`, `prism`, `xlstm`, `ets`, `tirex`, `mdn`, `timestral`) and the COCO detection script are deleted,
and with them the six exporters of the first six forecasting families (`python -m train export model=<a run's directory> out=<path> format=<keras|saved_model|tflite|onnx>`
writes the same four formats for every family and refuses the cells that do not work, by name and with the measured reason: `tflite` of `timestral`, `onnx` of
`timestral`, `xlstm` and `ets`). The pieces other code used (the depth loss, metrics and head table in `train.common.depth_run`, the detection overlay in
`train.common.detection_run`, `seasonal_naive` in `train.common.forecast_run`) already lived in `train.common`. `src/train/models/depth_anything/README.md` is the depth config guide.
The `--flag` column is the script's flag as of BASE `ba16da8fb`. Frozen copies of the scripts' defaults, each with the source line and the file's sha256, are literals
of `tests/test_train/test_api/test_depth_task.py` (`FROZEN_DEPTH_LINES`), `test_forecast_families.py` (`FROZEN_FORECAST_LINES`, `FROZEN_FORECAST_CLI`) and
`test_detection_families.py` (`FROZEN_COCO_LINES`). Retained and untouched: `time_series/adaptive_ema/`, `time_series/deepar/` (with their `export.py`) and `models/yolo12/train_multitask.py`.

The depth script (task `depth_estimation`, `src/train/configs/depth_estimation/depth_anything_megadepth.yaml`):

| Flag | Now |
|---|---|
| `--megadepth-root`, `--train-split`, `--max-train-files`, `--min-valid-ratio` | `data.root`, `data.train_split`, `data.max_train_files`, `data.min_valid_ratio` |
| `--max-val-files`, `--validation-steps` | `data.n_select` and `data.n_test` (fixed crops of the validation scenes, rounded down to whole batches; the legacy 1,000 files and 200 steps are not a key) |
| `--encoder-type` | `model=depth_anything/vit_s`, `vit_b` or `vit_l` (`model_args.encoder_type` is refused: the variant is it) |
| `--epochs`, `--batch-size`, `--seed` | `epochs`, `batch_size`, `seed` |
| `--patch-size` | `transform_args.image_size` (a multiple of 14; the recipe's 252, the script's 518) |
| `--learning-rate`, `--weight-decay`, `--warmup-epochs`, `--lr-schedule`, `--gradient-clipping` | `optim_args.lr`, `optim_args.weight_decay`, `optim_args.warmup_epochs`, `optim_args.schedule`, `optim_args.global_clipnorm` (the decoder takes 10x the lr from a pretrained start, through the task) |
| `--early-stopping-patience`, `--steps-per-epoch` | `checkpoint_args.early_stopping_patience`, `data.steps_per_epoch` |
| `--pretrained-encoder` | `model_args.pretrained` (true by default: the official DINOv2 weights; false is a random start) |
| `--init-from` | `init=<a depth run's out>` (the decoder is not copied: the head is the family's own) |
| `--pretrained-encoder-weights` | not carried: `init` reads a run directory, not a standalone encoder file |
| `--encoder-kind`, `--use-feature-alignment` | refused by name (`FORCED` in `src/train/api/depth_models.py`: the real DINOv2 encoder and no alignment term) |
| `--enable-semi-supervised`, `--cutmix-prob`, `--color-jitter-strength`, `--unlabeled-image-glob`, `--ema-schedule`, `--ema-decay-start`, `--ema-decay-end`, `--ema-warmup-steps` | not carried: the semi-supervised branch is refused by name (`REFUSED`), the task trains the labeled step only |
| `--monitor-every` | not a key: the figures run at `MONITOR_EVERY_N_EPOCHS` of `train.common.depth_run`; `analysis_args.figures` turns them off |
| `--output-dir`, `--experiment-name` | `out` |
| `--gpu` | `devices` |

The COCO detection script (task `object_detection`, `src/train/configs/object_detection/yolo12_coco.yaml`):

| Flag | Now |
|---|---|
| `--scale` | `model=yolo12/n` or `yolo12/s`; `m`, `l` and `x` are not offered |
| `--img-size` | `transform_args.image_size` (a multiple of 32; the recipe's 320, the script's 640; a cache is built for one size) |
| `--detection-classes`, `--segmentation-classes` | not keys: 80 COCO classes, and the model has its detection head only |
| `--epochs`, `--seed` | `epochs`, `seed` |
| `--batch-size`, `--learning-rate`, `--weight-decay`, `--optimizer` | the recipe fixes them (64, 0.002, 1e-4, adamw) and refuses another value naming the recipe's: `batch_size`, `optim_args.lr`, `optim_args.weight_decay`, `optim_args.optimizer` |
| `--patience` | `checkpoint_args.early_stopping_patience` (the recipe's 70, the script's 10) |
| `--cache-dir`, `--limit-train-samples` | `data.cache_dir`, `data.max_train_images` (a count needs a cache built for it) |
| `--max-boxes`, `--shuffle-buffer`, `--run-eagerly`, `--weights-name`, `--confidence-threshold` | not offered: the cache and the input pipeline fix them, `jit_compile` is off, and the run writes `best_model.keras` and `final_model.keras` |
| `--no-visualizations`, `--visualization-freq`, `--viz-samples` | `analysis_args.figures` (on or off; the cadence is the task's) |
| `--save-dir` | `out` |
| `--gpu` | `devices` |

The seven forecasting scripts (task `time_series_forecasting`, `src/train/configs/time_series_forecasting/<family>.yaml`, `model=<family>/<variant>`). Flags all seven had:

| Flag | Now |
|---|---|
| `--experiment_name`, `--result_dir` | `out` |
| `--seed` | `seed` |
| `--n_samples` | `data.series_length` (points per synthetic series; the legacy 10,000, mdn 5,000) |
| `--epochs`, `--batch_size` | `epochs`, `batch_size` (each config states the script's value where the recipe differs) |
| `--steps_per_epoch` | `data.steps_per_epoch` |
| `--learning_rate`, `--optimizer`, `--gradient_clip_norm` | `optim_args.lr`, `optim_args.optimizer`, `optim_args.global_clipnorm` (the legacy 1,000-step warmup is `optim_args.warmup_epochs`, one epoch here) |
| `--no-warmup`, `--warmup_steps`, `--warmup_start_lr` | `optim_args.warmup_epochs` (0 for none, as `--no-warmup` gave; the warmup is in epochs and the scripts' was in steps, item (5) of "Defaults that differ from the legacy trainers" of the forecasting task), `optim_args.warmup_start_lr` |
| `--max_patterns_per_category` | `data.patterns` (a list of generator pattern names; the per-category cap is not a key) |
| `--visualize_every_n_epochs`, `--plot_top_k_patterns`, `--no-deep-analysis`, `--analysis_frequency`, `--analysis_start_epoch` | `analysis_args.figures`, `analysis_args.model_analysis`, `analysis_args.epoch_analysis_every` (the pattern ranking and the top-k plot are not keys) |
| `--gpu` | `devices` |

Flags of some of the seven:

| Flag (script) | Now |
|---|---|
| `--backcast_length`, `--forecast_length` (nbeats); `--input_length`, `--prediction_length` (the others) | `data.lookback`, `data.horizon` (the configs carry each script's values; mdn forecasts one step) |
| `--variant` (ets, tirex, timestral), `--preset` (prism) | `model=ets/ANN`, `AAN`, `AAA`; `model=tirex/tiny`, `small`, `medium`, `large`; `model=timestral/5M`, `28M`, `123M`, `209M`; `model=prism/tiny`, `small`, `base`, `large` |
| `--stack_types`, `--hidden_layer_units`, `--dropout_rate`, `--hidden_dim`, `--num_layers`, `--tree_depth`, `--num_wavelet_levels`, `--embed_dim`, `--mlstm_ratio`, `--mlstm_num_heads`, `--seasonal_period`, `--alpha_init`, `--beta_init`, `--gamma_init`, `--patch_size`, `--num_mixtures` | `model_args.<the same name>` (the allowed names of each family are `ALLOWED` in `src/train/api/forecast_models.py`) |
| `--use_quantile_head` (prism, xlstm), `--no_monotonicity` (prism) | `model_args.quantile_levels` (a list gives the quantile head; `use_quantile_head` is refused, the levels decide) and `model_args.enforce_monotonicity` |
| `--model_type` (tirex), `--task_embedding_dim`, `--no-attention` (mdn) | not carried: the task trains the `core` TiRex and the single-task MDN (the multi-task embedding has no series bank) |
| `--no-symmetric-averaging`, `--no-clip-nonnegative` (timestral) | not carried: the decode row of `timestral` is held to the released settings (D-009 of plan 2026-11-13T105600-3a8319ef) |
| `--no-normalize` (nbeats, prism, ets) | not a key: every window is standardized by its context in the data layer (item (2) of "Defaults that differ from the legacy trainers" of the forecasting task) |
| `--multistep_loss`, `--multistep_h` (nbeats, prism, xlstm, ets) | `loss_args.name` offers `mae`, `mse` and `mase` only; the multistep family (`mseh`, `tmse`, `gtmse`, `msce`) is not offered |
| `--reconstruction_loss_weight` (nbeats) | not carried: the term pushes the backcasts toward zero (item (1) of the same list) |
| `--track_per_horizon` (ets) | not carried: the metrics of the task are `mae` and `mse` over the horizon |
| `--no-onnx`, `--onnx_opset_version` (prism, xlstm, ets, tirex) | `python -m train export model=<run directory> out=<path> format=onnx` (the opset is the exporter's) |
| `--gpu` and the `export.py` flags (`--model_path`, `--opset_version`, `--verify`, `--output_key`) | `devices`; `export` takes `run`, `format` and verifies every file against the run's own forecast |

The tests of the deleted scripts (`tests/test_train/test_timestral/`, and five files of `tests/test_train/test_depth_anything/` that held the script's init-from, learning-rate and command wiring) are replaced by the task tests of `tests/test_train/test_api/` (`test_depth_task.py`, `test_forecast_families.py`, `test_detection_families.py`); the files of `tests/test_train/test_depth_anything/` that test the shared code (`train.common.megadepth`, `train.common.depth_run`) stay.

The deleted per-trainer tests (`tests/test_train/test_beit/`, `test_energy_transformer/`, `test_dino/`, and the self-supervised half of the selection-slice guard) held the scripts' CLI wiring, warm start and training loops; their successors are the task tests of `tests/test_train/test_api/` (the families, the task wiring, `init`, the resume tests). The two pieces that moved with their code live on as `tests/test_train/test_common_load_frozen_tokenizer.py` and `tests/test_train/test_common_energy_trace_header.py`.

**The run directory**: `out=auto` makes `results/<timestamp>...`; an existing `out` is refused,
nothing is overwritten or deleted. A run writes `config_requested.json` (what was asked),
`config.json` (resolved), `run.log`, `training_log.csv`, `results_summary.json`, `task.json`
(class names, input shape, mean and std: what a model needs to be used without its config; a segmentation, denoising, forecasting, depth, `pretrain`, language-model or text-classification run writes the keys of its own record),
`best_model.keras`, `final_model.keras`, the figures and analysis, and `checkpoints/`
(`backup/`, `fit_state.json`) and `run.lock` for resume. `run.lock` is a kernel `flock` held for the
life of the run and released when the process ends, a SIGKILL included, so two resumes cannot both run
and a reused pid blocks nobody; the pid in the file is a label for the refusal message.

**Resume**: `resume_interrupted=true` with the same `out` and the same request continues a killed
run. It is refused for a finished run (one with a `results_summary.json`), another request, other data, a live
process holding the run, or a torn backup; `devices` and `analysis_args.eval_batch_size` may differ. The training data
order replays epoch 0's, except for `pretrain`, `time_series_forecasting` and `depth_estimation`, which train a resumed run on a fresh stream, and `language_model_pretraining` and `text_classification`, which continue the stream where the killed run stopped (their sections above), and a half-done epoch is trained again (the key's help lists the rest).
A run killed **before** a code change that alters training (step 10b of plan 98b866fb: the ConvNeXt V1 layer scale starts at 1e-6 and is
no longer clamped or decayed; step 10c: ConvNeXt V2 blocks have no layer scale by default and a zero GRN gamma; step 10d: the CIFAR-10
AutoAugment policy; step 10e: the ResNet decay and clip) and resumed **after** it continues under the new rules: its early epochs trained
under the old ones and its later epochs train under the new ones, and nothing in the run records which epoch changed. Start such a run again.
A run whose **training finished and whose reporting died** (the sidecar says `fit_finished`, there is no summary: the
figures, the analyzer, the conformal sets or the final evaluation raised, for example out of memory), or whose
**process died between the last epoch and `fit` returning** (every epoch ended, or early stopping had waited out its
patience; no `fit_finished` yet: the window holds the dashboard's last draw and the restore of the best weights), is
not trained again: the same command with `resume_interrupted=true` skips `fit` and runs only the reporting, from
`best_model.keras` (the best weights), `checkpoints/backup/latest.weights.h5` (the last epoch's weights, which were
only in memory) and `training_log.csv` (read, never written: its sha256 is the same before and after). The last
epoch's weights are used only when that backup is the epoch-end copy of the epochs that ran (metadata epoch and
batch 0, optimizer step count epochs times steps); a missing, torn, mid-epoch or older copy is refused with exit 2
naming `latest.weights.h5`, nothing is changed, and the previous `.bkp` copy is never put in its place, because a
final model one epoch old would look like the final model. An existing `final_model.keras` is written over, and
it holds what a whole run's holds: the last epoch's weights and the last epoch's optimizer state (moments and step
count, restored from the same backup copy). The summary says `reporting_resumed: true`, `epoch_times` and `fit_wall_seconds` are null (no epoch ran in that segment),
`best_checkpoint_max_abs_diff` compares `best_model.keras` with itself, and a second resume is refused. The reason a
reporting died is an `ERROR` line of `run.log` (exception type and message) that ends with a sentence saying
whether `resume_interrupted=true` can run the reporting again, worded from the checks the resume applies (a run
with `checkpoint_args.save_best=false` has no best checkpoint, so the line says the resume would be refused and
why); an exception of `fit` is logged the same way (`Training failed: ...`), a `SystemExit` or `KeyboardInterrupt`
is not logged as a failure, and the command exits 1. If the analyzer of a reporting-only resume writes nothing, the
summary says that `analyzer.path` names the earlier segment's file. For folder and CSV data the sidecar holds a fingerprint of the
files: `data.fingerprint=listing` (the default) hashes every file's relative path, class and size, in listing
order, and opens no file (a CSV whose rows were reordered splits differently, so it is another listing), so two
same-sized files swapped, or a pixel edited, go unseen; `data.fingerprint=content` also hashes every
file's bytes, streamed, which reads all the data once (a pass over the disk tree, minutes on a large one on a
spinning disk; the seconds go to `run.log`). A resume refuses a changed mode or digest, and a sidecar written before the rows were hashed in listing order
(no `data_fingerprint_scheme`).

**Starting from an earlier run: `init`** (plan 0fd54b91, `train/api/init_from.py`; the design and its decisions are in
`research/roadmap/20261117_train_api_init_from.md`; pretrain and its two classifiers are plan 5c6cc105, below). `init=<run directory>`
names an earlier `python -m train` run whose weights start this one, for every task but one (`pretrain`, `language_model_pretraining`, `beit_tokenizer` and `object_detection` from a run of the same family
only, `text_classification` from a run of the same family or, for `gpt2`, of `gpt2_lm`, and `image_classification` for `vit` also from a `dino` run); `dino` takes none (it is only a source). A relative path starts at the repo root, as `out` does, and `train_<task>(init=...)`
takes a str or a `Path`. It replaced `checkpoint`, which is gone with no alias: `checkpoint=` on the command line, in a
`config=` file or in a YAML mapping is refused by name, and a Python call with `checkpoint=` is a `TypeError`. The run builds its
own model from its own config, then, before `compile`, copies the source's `best_model.keras` into it one weight at a time,
keyed by its Keras variable path without the model's root (its name, or the component every weight shares). Every weight of the new model is copied, resampled by a
rule its family declares (`vit_pos_bicubic`: the ViT position table and BEiT's optional absolute one, torch's bicubic without
antialiasing; `beit_relpos_cubic`: BEiT's relative bias tables, below; each to a larger grid only), or left fresh as a declared head or as a block a deeper variant adds; every source weight is used or
dropped as a declared head. Anything else is refused before the first weight is copied. The optimizer is always fresh, at the
recipe's learning rates (no fine-tune rate is measured in this repository), and nothing is frozen.

```bash
# the same task at a new size and other class names: patch 4 kept, the position table resampled, the head reset
python -m train image_classification out=results/vit_c10_32 model=vit/vit_pico data.dataset=cifar10
python -m train image_classification out=results/vit_inette_64 model=vit/vit_pico data.dataset=imagenette \
    transform_args.image_size=64 init=results/vit_c10_32
# a deeper variant: the blocks vit_tiny adds start fresh
python -m train image_classification out=results/vit_tiny_c10 model=vit/vit_tiny data.dataset=cifar10 init=results/vit_c10_32
# another task: a classifier's backbone into its segmenter (the classifier must take its input in [0, 1])
python -m train image_classification out=results/convnext_c10 model=convnext_v1/cifar10 data.dataset=cifar10 \
    transform_args.normalize=unit
python -m train image_segmentation out=results/convnext_seg_pet model=convnext_seg/cifar10 data.dataset=oxford_pet \
    init=results/convnext_c10
# a tokenizer into another run of the same family (the size, the patch and the codebook size must agree)
python -m train beit_tokenizer out=results/beit_tok_c10 model=vq_vae_rotation/small data.dataset=cifar10 epochs=5
python -m train beit_tokenizer out=results/beit_tok_c10_more model=vq_vae_rotation/small data.dataset=cifar10 epochs=4 init=results/beit_tok_c10
# a pretrain run's trunk into its classifier (the record's patch kept, the decoder dropped, the head fresh)
python -m train pretrain out=results/beit_mim_c10 model=beit_mim/beit_tiny data.dataset=cifar10 \
    model_args.tokenizer_checkpoint=results/beit_tok_c10/best_model.keras
python -m train image_classification out=results/beit_c10 model=beit/beit_tiny data.dataset=cifar10 init=results/beit_mim_c10
# forecasting at a longer lookback
python -m train time_series_forecasting out=results/tirex_168 model=tirex/tiny data.format=builtin
python -m train time_series_forecasting out=results/tirex_336 model=tirex/tiny data.format=builtin data.lookback=336 \
    init=results/tirex_168
# depth at a higher resolution
python -m train depth_estimation out=results/depth_252 model=depth_anything/vit_s data.format=builtin
python -m train depth_estimation out=results/depth_364 model=depth_anything/vit_s data.format=builtin \
    transform_args.image_size=364 init=results/depth_252
# a language model into another run of the same family: the window may change, the vocabulary and the tokenizer may not
python -m train language_model_pretraining out=results/lm_synthetic_64 model=gpt2_lm/tiny data.dataset=synthetic data.tokenizer=ascii95 \
    data.seq_len=64 data.max_samples=200 epochs=3 batch_size=16 optim_args.lr=3e-3 \
    model_args.embed_dim=64 model_args.depth=2 model_args.num_heads=2 init=results/lm_synthetic
# a dino run's student into a classifier of its own width and depth (the patch comes from the source's record)
python -m train dino out=results/dino_inette model=dino_v1/tiny data.dataset=imagenette
python -m train image_classification out=results/vit_from_dino model=vit/vit_tiny data.dataset=imagenette init=results/dino_inette
# a language model into a classifier of the same decoder: the trunk copied path for path, the head fresh (the model sizes must agree)
python -m train text_classification out=results/cls_gpt2_from_lm model=gpt2/tiny data.dataset=synthetic data.tokenizer=ascii95 \
    data.seq_len=32 data.max_samples=200 epochs=3 batch_size=16 optim_args.lr=3e-3 \
    model_args.embed_dim=64 model_args.depth=2 model_args.num_heads=2 init=results/lm_synthetic
```

What each kind moves, derived on the smallest variants by the engine on the real models: `vit_pico` from 32 px and 10 classes
to 64 px and 100 classes copies 77 weights, resamples `pos_embed/pos_embedding` from (1, 65, 192) to (1, 257, 192) and resets
the 2 head weights; `vit_pico` to `vit_tiny` copies 80 and grows 72, `resnet18` to `resnet34` copies 102 and grows 80;
`convnext_v1/cifar10` into `convnext_seg/cifar10` copies 98 under `backbone/`, drops the classifier's 4 head weights and resets
the 18 of `segmentation_head`; `resnet/resnet18` into `resnet_seg/resnet18` copies 100 when the classifier was built with
`model_args.stem_type=imagenet` (the 32 px recipe resolves the cifar stem, which the segmenter never builds, and the weight check
refuses it); `convnext_v1` into `convnext_seg` likewise needs equal `strides`: the segmenter builds at 2, the classifier's
`mnist`, `cifar10` and `cifar100` recipes train at 2 and its `imagenet` and `imagenette` recipes at 4, so a source of those
two is refused after the claim unless the segmenter is given `model_args.strides=4`; `convunext/tiny` (segmentation) into
`convunext_biased/tiny` (denoising) and back copies 156 and resets
`final_output`; `tirex/tiny` from lookback 168 to 336 copies 47 of 47; `depth_anything/vit_s` at another size copies 235 of 235
(the DINOv2 table is resampled inside the model at call time); `gpt2_lm/tiny` (64 wide, 2 blocks) from windows of 32 tokens to 64 copies
30 of 30 and resets none (no weight depends on the window), and into `gpt2/tiny` of the same sizes, a classifier, copies the same 30 and resets
the 8 weights of `task_head`, dropping none (an `lm_head` an untied source holds is dropped, not refused); `dino_v1/tiny` into `vit/vit_tiny` at 96 px and patch 16 copies 150, resets the 2 weights of `classification_head` and drops
the 7 of `dino_projection_head` (the student's backbone, see `dino`). Those five, the two pretrain pairs
below and that language-model pair are the eight declared cross-task pairs (the ConvUNext pair counts once each way); any other pair, and a
width change (`convnext_v2` atto to femto: 139 of 140 weights differ), are refused, `bert` has no cross-task source (an encoder cannot start
from a causal decoder), and a language-model run into it is refused by the declared-sources sentence (the table of the `text_classification` section).
A `beit_tokenizer` run takes an
earlier run of its own task only, so it is no pair: `vq_vae_rotation/small` copies 47 of 47 and resets none at its own size, and the engine would copy all 47 into a 64 px model too,
which `init` refuses by policy (see `beit_tokenizer`).

**Pretrain and its two classifiers** (plan 5c6cc105). `beit_mim` (pretrain) seeds `beit` and `et_mim` seeds `energy_transformer`
(image_classification): the trunk (`beit_backbone`, `et_backbone`) is copied, the decoder is dropped (`decoder_norm` and
`decoder_head` or `decoder_proj`) and the classifier head is fresh: 220 copied, 4 reset and 4 dropped on `beit_tiny` at 32 px and
patch 4, and 9, 4 and 4 on `et_tiny`. The classifier takes the source record's `patch_size` as a pin (D-036); a typed
`model_args.patch_size` must repeat it. So a 64 px `beit` from a 32 px source keeps patch 4, has a 16x16 grid and resamples the
relative position bias table of each of its 12 layers from (228, 3) to (964, 3) (208 copied); such a pin is a notice in
`run.log` (`init: the source's record pins patch_size 4 (the recipe gives 16 at 64 px), so this run cuts its 64 px input into
16x16 = 256 tokens`, D-053). unilm's rule grows a grid of W x W patches to at most `ceil(2 (1.5^(W - 1) - 1))` (3 cannot grow, 4
reaches 5, 8 reaches 33, D-046): past it the ratio of its geometric grid stops at its upper bound 1.5 and the source grid no
longer spans the target, so every outer displacement takes the value at the source's edge (FITPACK clamps to its knots; nothing
is extrapolated, D-051). unilm's published fine-tunes (14x14 to 24x24 patches) stay far inside the reach (388) and no reference
measures a growth past it, so a larger grid is refused, before the claim from the two runs' sizes (a CIFAR trunk at 32 px and
patch 4 into a 224 px `beit`: 3136 tokens) and by the rule itself after it. `model_args.use_mean_pooling=false`
adds a trunk `beit_backbone/final_norm`: set on both runs the pair transfers (222 copied, 2 reset, 4 dropped); set on one only, the
weight check refuses it (`2 of 224 weights of beit have no source weight of their shape and no declared rule: ...` on the
classifier only, `2 of 226 weights of the source run are neither used nor dropped by a declared rule: ...` on the source only, D-031).
`beit_relpos_cubic` is the rule BEiT's authors fine-tune with: unilm's `beit/run_class_finetuning.py`, lines 351-411 at commit
`5255d52de86dad642810f5849dd357769346c1d7`, which fits, per head, a cubic spline through the source displacements set on a
geometric grid and reads it at the integer target displacements, the 3 class-token rows copied. That code calls scipy's
`interp2d`, which SciPy removed in 1.14.0 (`.venv` has 1.15.1), so the rule uses `RectBivariateSpline(kx=3, ky=3, s=0)`;
`tests/test_train/test_api/data/beit_relpos_reference.npz` holds the output of unilm's lines run verbatim (by
`tests/test_train/test_api/data/generate_beit_relpos_reference.py`, under scipy 1.13.1 and torch 2.7.0), and the rule is held to
it at 1e-6 on 5 cases (measured 0.0, the 3 rows bit-equal). No reference resizes the Energy Transformer's position table, so an
`energy_transformer` on another grid is refused before the claim (below, D-055). `et_mim` and `beit_mim` take a run of their own family
only, at the same `transform_args.image_size`, `data.patch_size` and channels (checked before the claim); their decoder is
their head, copied when the two records' `tokenizer`, `mean` and `std` agree (for `et_mim`, whose `tokenizer` is null, the
statistics alone, D-048) and fresh otherwise
(`beit_tiny` with another tokenizer: 220 copied, 4 reset).

**What is refused, and the message.** Before the run directory is claimed (exit 2, nothing claimed):

| Case | Message |
|---|---|
| `checkpoint` given | `Unknown key 'checkpoint': it was replaced by 'init', which takes the directory of an earlier run (python -m train <task> help)` |
| a resume of a run recorded with `checkpoint` | `Cannot resume <run>: the run was recorded before 'init' replaced 'checkpoint' (its config_requested.json holds 'checkpoint'), so it cannot be resumed. Start a new run with another 'out', and pass init=<run> if its weights are wanted (init reads its best_model.keras)` |
| a file, not a directory | `Invalid value for 'init': <path> is a file; give the run directory that holds it (init reads task.json, config.json and best_model.keras)` |
| no `task.json` | `Invalid value for 'init': <run>/task.json does not exist; a source is a python -m train run, which writes it before its first epoch (legacy trainer runs and runs made before their task wrote one have none)` |
| no `best_model.keras` | `Invalid value for 'init': <run> holds no best_model.keras (the run ended before its first epoch)` |
| a pair not declared | `Invalid value for 'init': <family> (<task>) cannot seed <family> (<task>); <family> takes weights from <its declared sources>`, for example `beit (image_classification) cannot seed beit_mim (pretrain); beit_mim takes weights from beit_mim (pretrain)` |
| a source no declared pair names, for example a language model into a `vit` | `Invalid value for 'init': gpt2_lm (language_model_pretraining) cannot seed vit (image_classification); vit takes weights from vit (image_classification) or dino_v1 (dino)` |
| a geometry the family sizes its weights by | `Invalid value for 'init': nbeats sizes its weights by data.lookback; the source trained at 168, this run asks for 336 (families of time_series_forecasting that keep every weight across a data.lookback change: ets, timestral, tirex, xlstm)`; every key that differs is named: `et_mim sizes its weights by transform_args.image_size and data.patch_size; the source trained at [32, 32] and 4, this run asks for [224, 224] and 16` |
| another input scaling | `Invalid value for 'init': the source standardizes its input and this run takes its input in [0, 1] (transform_args.normalize)` |
| a resume of a pretrain run recorded before the rename | `Cannot resume <run>: it is a pretrain run recorded before its family was renamed (energy_transformer to et_mim, beit to beit_mim), so its config_requested.json names 'energy_transformer/et_tiny', which no pretrain request can name, and it cannot be resumed. Start a new run with another 'out'; it cannot be an init source either (it has no task.json)` (D-052) |
| a BEiT grid past its rule's reach | `Invalid value for 'init': the source's grid of 8x8 patches (32 px at patch_size 4, which init keeps) would become 56x56 at 224 px, 3136 tokens; unilm's rule grows the relative position bias table of a grid of 8x8 patches to at most 33x33 (past it the ratio of the rule's geometric grid stops at its upper bound 1.5 and the source grid no longer spans the target, so every outer target displacement takes the value at the source's edge; unilm's published fine-tunes grow 14x14 patches to 24x24, far inside the reach of 14 (388), and no reference measures a fine-tune past it); ask for transform_args.image_size of at most 132 px` |
| another grid that no position rule makes (D-055) | the same first sentence, then: an Energy Transformer grid change, `the Energy Transformer position table cannot change its grid: no reference rule resamples it (the Energy Transformer paper describes no fine-tuning at another resolution); train this run at the source's grid (its image_size and patch_size)`; a smaller BEiT grid, `BEiT's relative position bias table: only a larger grid is resampled (unilm's rule grows a grid; for a smaller one its search for the ratio stops at its lower bound)`; a BEiT grid below 3x3 patches on either side, `BEiT's relative position bias table: the rule resamples no grid below 3x3 patches` |
| a pinned argument changed (checked first: a typed patch never gets a grid sentence) | `Invalid value for 'model_args.patch_size': the source was built with patch_size=4 and init keeps the source's architecture` |
| a classifier `model_args.pretrained` other than false | `Invalid value for 'model_args.pretrained': only false is offered, got True; a classifier is built with fresh weights (a path is not offered, and no official weights are read); init takes a run directory` |
| depth `model_args.pretrained` under `init` | `Invalid value for 'model_args.pretrained': init replaces every weight, so the official weights would be read and overwritten` (for `false`: `so no official weights are read and the run keeps the warm-start rate with the head at 10x; remove model_args.pretrained`) |

After the claim, before any weight is copied (exit 2, the claimed directory is kept, as for any error after the claim): `Invalid value for
'init': <n> of <m> weights of <family/variant> have no source weight of their shape and no declared rule: <the first 5 paths,
both shapes> (+<k> more); nothing was copied (paths without the model's root)`, and the same for the other direction (`...
of the source run are neither used nor dropped by a declared rule`); a smaller ViT grid, `vit pos_embed would shrink its grid
from 16x16 to 8x8; only a larger grid is resampled (bicubic, no antialiasing)`; other heads, `BEiT
relative_position_bias_table (228, 3) cannot become (964, 4); only its number of rows (the grid of patches) may change`; a
weight two resample keys match, `<path> matches <n> resample keys of the family (<keys>); a weight takes one rule`. The BEiT
and Energy Transformer grid changes of the table above are refused by their rules too (`BEiT relative_position_bias_table would
resample a grid of 4x4 patches to 8x8; ...`), which a run meets before the claim since D-055 (the rules stay for a direct
caller). The archive is hashed before the claim and again after the copy, and a run whose `best_model.keras` changed in between
stops before it trains, naming both sha256.

**The head** is copied only when the two `task.json` records say it means the same thing: classification, text classification,
segmentation and detection `class_names` equal as ordered lists (the same names in another order reset it), denoising `channels`, forecasting `horizon`,
`head`, `quantile_levels` and `channels`, pretrain `tokenizer`, `mean` and `std`; depth always copies (one output), a language model has no head to reset (its fixed tokenizer makes every source's embedding mean the same ids) and neither has a tokenizer (the codebook and both convolution stacks are the model). Otherwise the family's declared head is fresh and
the source's is dropped; across tasks the head is always fresh. A channel change of the input is a stem change and refused,
except for `timestral`, whose weights do not depend on it.

**Pins and resume.** Where the recipe derives an architecture argument from the size or the dataset (vit, beit and
energy_transformer `patch_size`, resnet `stem_type`, convnext_v1 and convnext_v2 `strides`), the target takes the source's value from the source's `config.json`
(`used.model_args`), or from a source of another task the value its record holds (a pretrain record's `patch_size`); a `model_args` value equal to it is accepted, another is refused, so `vit_pico` at 64 px keeps patch 4.
Depth under `init`: the factory is called with `pretrained` false, the official weights are neither read nor checked, and the
warm-start rate (5e-6, the DPT head at 10x) is kept. A resume, full or reporting-only, never reads the source (it may be moved
or deleted): the pins come from the run's own `task.json` `init` block and the backup restores every weight. `init` is a
compared resume key, so the resume repeats the same text; a resume with `init` of a run whose `task.json` has no block is
refused before the claim.

**Split overlap is counted, never refused.** After the data is built, each task compares the source's training data with this
run's selection and test data, by the source's own split keys, and records `split` in the `init` block: `same_split` (counts
0), `different_data` (counts 0), `overlap` (`n_select_overlap`, `n_test_overlap`, and a reason naming the keys that would give
0) or `unknown` (the reason). The unit is the task's: rows for classification, segmentation, pretrain and the tokenizer (both seeded cuts rebuilt with
each run's own `seed`, `data.validation_split` and `data.max_samples`; the test rows are another split; another built-in
dataset is `different_data`; Imagenette against ImageNet, ImageNet itself, and file data under other paths or of another
fingerprint are `unknown`),
files for denoising (every file of the source's `data.train_dirs` among this run's validation and held-out files), windows for
forecasting (another `seed`, `data.series_length`, `data.patterns` or `data.realizations`, or another csv file, is `unknown`: the
deterministic patterns barely move with the seed and a shorter series is the start of a longer one; other fractions count the
windows that start inside the source's train segment)
scenes for depth (the source's train scenes among this run's selection and test scenes), images for detection (the source's seeded fit images, rebuilt from its seed and counts, among this run's selection images) and documents for the two text tasks (the source's
train documents among this run's selection documents, rebuilt from the source's seed, split and cap; `unknown` when this run's own `data.max_samples` hides
how many a capped source read, or, under equal keys, when the source's `data_fingerprint` is none or another corpus's (a classifier compares a language run's by its documents alone); a classifier seeded from a language run on the
synthetic bank is `different_data` (other texts, same numbers), and on `imdb_reviews` equal keys over one corpus are `same_split` and other keys are counted exactly). A CIFAR-10 source trained at
seed 42 seeds a run at seed 43: 4,531 of its 5,000 selection rows were trained on. `results_summary.json` then sets
`selection_biased`, `test_biased` (a count above 0) and `overlap_unknown`, the log line `init split: <relation>: <reason>` is a
warning, and the success line ends in `(selection-biased)`, `(selection-biased, test-biased)` or `(split overlap unknown)`. No
exit code changes.

**The bar under `init`.** The epoch-zero evaluation is of the loaded weights (`Evaluate of the loaded weights before fit: val
<metric> <value>, ...`), so `initial_loss_ratio` and `init_scale_warning` are null and the summary's notes say why.
Classification, text classification, segmentation and denoising, whose bars a good source meets at epoch 0, also need the best success value (the best of all the epochs, so the band below is a rounding band and not a noise margin)
strictly above the loaded weights' epoch-zero value (read from the fit sidecar, so a resume judges the same number), by more
than 16 float32 steps (`forecast_run.tie_band(1)`); a fine-tune that only holds its source's score is a miss, exit 1.
Forecasting, depth, pretrain, language models and tokenizers keep `min(..., epoch zero)`, whose epoch-zero term is now the loaded weights (pretrain's
bar stays strictly below in float32, with no tie band; the language and the tokenizer bars are strictly below beyond the loss tie band, and a fine-tune that
moves no weight scores the loaded value and misses; the tokenizer's second part, the floor, is judged on the best weights as always).
Detection's bar is neither list: its epoch-zero term is the loaded weights' own AP50 (nothing calibrated), so a fine-tune must beat `max(prior, loaded AP50) + margin`, the margin of the variant's row.

**What the run records.** `task.json` and `results_summary.json` carry the `init` block: `source` (absolute), `file`,
`sha256`, `task`, `family`, `variant`, `geometry` (with `patch_size` from a pretrain source, `seq_len` and `vocab_size` from a text source, `num_embeddings` from a tokenizer source), `relation` (`same_task` or `cross_task`), `pinned`, `transfer` (`copied`, a
count; `resampled`, with path, rule and both shapes; `reset`, `grown`, `dropped`, path lists) and `split`. The summary adds
`epoch_zero_of: "init"`, the three flags and, for classification, text classification, segmentation, denoising and detection, `loaded_success_value` (the
loaded weights' epoch-zero `accuracy`, `miou`, PSNR gain or AP50, the value the bar had to beat; forecasting, depth, pretrain and the
language task hold it in their `epoch_zero` block). `predict` and `export` of a fine-tuned run are those of any run of its task at its own trained
size; they read only the run's own files, and `export` carries the block into `<out>.task.json`.

<!-- init-gate:begin -->
**Measured: the `init` gate.** Run on the code HEAD `473d3082a` of the branch `train-api/phase-4g` (the commits after it change
no file under `src/` or `tests/` but this README), one job at a time, at the recipes' learning rates: the GPU runs on an NVIDIA
GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, no `--gpu`), the G4 runs on the CPU. Each log names the HEAD and the worktree `src`
as the origin of `dl_techniques` and `train`; each source's `best_model.keras` kept its sha256. With `init` unset nothing
changed: three CPU reference runs (API classification, the legacy convnext trainer, API segmentation) reproduce the runs
recorded before this work exactly (`GOLDEN: EXACT for api, convnext, seg`), the `checkpoint` key renamed `init` aside. Every
number is read by script from the runs' own files and the gate's logs. Step is the median epoch after the first over its steps,
peak memory TensorFlow's GPU allocator peak (G4 overlap: its one epoch, and the process's resident peak); no run grew a block.

| Arm | Run | Copied, resampled, reset, dropped | Relation, split | Bar | Loaded weights at epoch zero | Best (epoch of) | Verdict | Step | Peak memory | Wall |
|---|---|---|---|---|---|---|---|---|---|---|
| G1 | `depth_anything/vit_s`, megadepth, 252 to 364 px, batch 8, 15 epochs, seed 42, from the depth gate's G1 run above | 235, 0, 0, 0 | `same_task`, `same_split` | `val_loss` below min(constant 1.0, layout 0.9786, loaded) | 0.5637, binds | 0.5344 (14 of 15) | met, exit 0 | 360.8 ms | 7,026.4 MiB | 998 s |
| G2a | `convnext_v1/cifar10`, cifar10, `transform_args.normalize=unit`, 15 epochs | - | - | `val_accuracy` above 0.2 | - | 0.7604 (15 of 15) | met, exit 0 | 23.5 ms | 1,361.8 MiB | 393 s |
| G2b | `convnext_seg/cifar10`, oxford_pet at 128 px, 20 epochs, from G2a | 98, 0, 18, 4 | `cross_task`, `different_data` | `val_miou` above 0.1993 and above the loaded weights | 0.1831 | 0.7103 (16 of 20) | met, exit 0 | 51.9 ms | 3,001.7 MiB | 443 s |
| G3a | `vit/vit_pico`, cifar10 at 32 px, 30 epochs | - | - | `val_accuracy` above 0.2 | - | 0.7914 (30 of 30) | met, exit 0 | 23.3 ms | 1,576.1 MiB | 439 s |
| G3b | `vit/vit_pico`, imagenette, 32 to 64 px, 30 epochs, from G3a | 77, 1, 2, 2 | `same_task`, `different_data` | `val_accuracy` above 0.2 and above the loaded weights | 0.0391 | 0.8076 (29 of 30) | met, exit 0 | 84.3 ms | 4,235.2 MiB | 408 s |
| G4 overlap | `vit/vit_pico`, cifar10, seed 43, 1 epoch on the CPU, from G3a (seed 42) | 80, 0, 0, 0 | `same_task`, `overlap` | `val_accuracy` above 0.2 and above the loaded weights | 0.8340 | 0.8320 (1 of 1) | missed, exit 1 | 2,166.5 ms | host 8,739 MiB | 999 s |
| G5a | `convunext/tiny`, oxford_pet, 20 epochs | - | - | `val_miou` above 0.1993 | - | 0.7087 (20 of 20) | met, exit 0 | 72.5 ms | 3,626.8 MiB | 571 s |
| G5b | `convunext_biased/tiny` (denoising), 1,200 COCO and DIV2K files, 64 px patches, 24 epochs, from G5a | 156, 0, 2, 2 | `cross_task`, `unknown` | PSNR gain above 1.0 dB and above the loaded weights | -35.2792 dB | 10.1597 (23 of 24) | met, exit 0 | 53.3 ms | 800.1 MiB | 913 s |
| G6 | `tirex/tiny`, builtin bank, lookback 168 to 336, 4 epochs of 500 steps, from the forecasting gate's longer G3 tirex run above | 47, 0, 0, 0 | `same_task`, `same_split` | `val_mae` below min(naive-last 0.8435, seasonal-naive 0.7160, loaded) | 0.8554, does not bind | 0.6429 (4 of 4) | met, exit 0 | 50.4 ms | 310.7 MiB | 158 s |

G1's test block, scored once on the best weights over 256 crops of 9 test scenes: loss 0.5304 +- 0.0213, Pearson 0.8014; the
layout scores 1.0512 on the same crops (Pearson 0.4129). G3b resampled `pos_embed/pos_embedding` from 65 to 257 rows, kept the
source's `patch_size` 4, and reset the head, since Imagenette's class names are not those of cifar10. It reads Imagenette
because a larger ViT grid needs a dataset that is resized: cifar100 images are 32 px and in-memory datasets are not resized, so
`transform_args.image_size=64` on cifar100 is refused before the claim. G5b's bar is on the PSNR gain over the noisy input.

**G4.** `nbeats/base` asking for `data.lookback=336` from the forecasting gate's G1 run, trained at 168, exited 2 after 10 s
with the geometry message of the table above and claimed no directory. The overlap run counted that its source trained on 4,531
of its 5,000 selection rows (the seeded permutations of the two seeds, rebuilt independently, give 4,531) and on 0 of its 10,000
test rows, so `selection_biased` is true and the success line ends in `(selection-biased)`. Its loaded weights scored
`val_accuracy` 0.8340 on those rows and one epoch reached 0.8320, so the run exited 1: the bar under `init` refusing a fine-tune
that did not improve on its source, whose selection score the overlap inflates. That exit is the rule working, not a fault. The
gate added only `p4g_gate_*` run directories to `results/`: 76 entries before, 85 after.
<!-- init-gate:end -->

<!-- pretrain-gate:begin -->
**Measured: the Phase 4h gate** (plan 5c6cc105: the pretrain sources, the two classifiers from them and from scratch, pretrain
from pretrain, the Energy Transformer refusal, `predict` and `export`). Run on the code HEAD `14f3ef3a6` of the branch
`train-api/phase-4h` (the commits after it change no code under `src/`, only this README and a comment line of
`run_sequence.py`, and under `tests/` only the README command test and the export read-back of `test_pretrain_record.py`), one
job at a time, at the recipes' learning rates and seed 42: the GPU runs on an NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`,
no `--gpu`), the refusal and `predict` and `export` on the CPU. Each log names the HEAD and the worktree `src` as the origin of
`dl_techniques` and `train`; the two sources' `best_model.keras` and the tokenizer kept their sha256 through every job. With
none of the new rows used nothing changed: three CPU reference runs (API classification, the legacy convnext trainer, API
segmentation) reproduce the runs recorded before Phase 4g exactly (`GOLDEN: EXACT for api, convnext, seg`), the `checkpoint` key
that Phase 4g renamed `init` aside. Before those, the same night ran this work's targeted tests on the CPU at that HEAD: 67
pytest commands, which overlap (a file run whole and again by selector, or named by more than one command), so 5,937 test
executions (5,932 passed, 1 failed, 4 skipped) of 3,177 distinct tests, of which 3,174 passed, 1 failed and 2 were skipped, each
with one outcome in every command that ran it (the failure, in `test_the_readme_commands_run_to_the_claim.py`: this README's
forecasting `init` example named a run that no command trained, wrong since Phase 4g wrote the `init` section; the example now
trains its source first), and 73 of 73 planted mutants made their tests fail (1 stale spec, not run). Every one of the gate's 84
claims holds; the predictions below are reported apart. Every number is read by script from the runs' own files and the night's
logs. Step is the median epoch after the first over its steps, peak memory TensorFlow's GPU allocator peak.

| Arm | Run | Copied, resampled, reset, dropped | Relation, split | Bar | Loaded weights at epoch zero | Best (epoch of) | Verdict | Step | Peak memory | Wall |
|---|---|---|---|---|---|---|---|---|---|---|
| `et_source` | `et_mim/et_tiny`, cifar10 at 32 px, patch 4, 12 epochs | - | - | `val_loss` below min(zero patches 1.0041, untrained 2.3379) | - | 0.1751 (12 of 12) | met, exit 0 | 11.4 ms | 1,027.9 MiB | 363 s |
| `beit_source` | `beit_mim/beit_tiny`, cifar10 at 32 px, patch 4, tokenizer `p4d_tokenizer_cifar10_e5` (lost: see `beit_tokenizer`), 12 epochs | - | - | `val_loss` below min(unigram codes 5.8716, untrained 6.2661) | - | 3.7778 (12 of 12) | met, exit 0 | 57.9 ms | 1,308.2 MiB | 1,293 s |
| `et_cls_init` | `energy_transformer/et_tiny`, cifar10, 20 epochs, from `et_source` | 9, 0, 4, 4 | `cross_task`, `same_split` | `val_accuracy` above 0.2 and above the loaded weights | 0.1022 | 0.5598 (19 of 20) | met, exit 0 | 20.0 ms | 1,738.2 MiB | 352 s |
| `et_cls_scratch` | `energy_transformer/et_tiny`, cifar10, 20 epochs | - | - | `val_accuracy` above 0.2 | - | 0.5988 (20 of 20) | met, exit 0 | 19.6 ms | 1,738.1 MiB | 374 s |
| `beit_cls_init` | `beit/beit_tiny`, cifar10, 20 epochs, from `beit_source` | 220, 0, 4, 4 | `cross_task`, `same_split` | `val_accuracy` above 0.2 and above the loaded weights | 0.0724 | 0.8660 (19 of 20) | met, exit 0 | 49.1 ms | 2,297.3 MiB | 969 s |
| `beit_cls_scratch` | `beit/beit_tiny`, cifar10, 20 epochs | - | - | `val_accuracy` above 0.2 | - | 0.7220 (19 of 20) | met, exit 0 | 45.7 ms | 2,297.4 MiB | 948 s |
| `beit_cls_64_init` | `beit/beit_tiny`, imagenette, 32 to 64 px, patch 4 from the source's record, 10 epochs, from `beit_source` | 208, 12, 4, 4 | `cross_task`, `different_data` | `val_accuracy` above 0.2 and above the loaded weights | 0.1533 | 0.7791 (10 of 10) | met, exit 0 | 176.4 ms | 6,546.2 MiB | 790 s |
| `beit_cls_64_scratch` | `beit/beit_tiny`, imagenette at 64 px, `model_args.patch_size=4`, 10 epochs | - | - | `val_accuracy` above 0.2 | - | 0.6575 (10 of 10) | met, exit 0 | 165.1 ms | 6,545.7 MiB | 745 s |
| `et_mim_from_et_mim` | `et_mim/et_tiny`, cifar10, 4 epochs, from `et_source` | 13, 0, 0, 0 | `same_task`, `same_split` | `val_loss` below min(zero patches 1.0041, loaded) | 0.1751, binds | 0.1783 (4 of 4) | missed, exit 1 | 10.0 ms | 1,027.6 MiB | 181 s |
| `beit_mim_from_beit_mim` | `beit_mim/beit_tiny`, cifar10, the source's tokenizer, 4 epochs, from `beit_source` | 224, 0, 0, 0 | `same_task`, `same_split` | `val_loss` below min(unigram codes 5.8716, loaded) | 3.7778, binds | 3.6336 (2 of 4) | met, exit 0 | 62.4 ms | 1,300.8 MiB | 690 s |

Each `init` arm's copied, resampled, reset and dropped counts are the ones the production-order census of
`test_init_from_families.py` derives in the same night's tests, and its `task.json` and summary hold the same `init` block.
`beit_cls_64_init` kept the source record's `patch_size` 4 where the recipe gives 16 at 64 px, so it cut its input into 16 x 16
= 256 tokens (a notice in its `run.log`), and resampled the relative position bias table of each of its 12 layers from (228, 3)
to (964, 3) with `beit_relpos_cubic`; its split is `different_data`, since the source trained on cifar10.

**Predictions** (written before the runs; reported, not counted among the claims). `beit` from its MIM source beat its scratch
control: best `val_accuracy` 0.8660 against 0.7220 on cifar10 (test accuracy 0.8595 against 0.7272), and 0.7791 against 0.6575
at 64 px on Imagenette (test 0.7743 against 0.6685; no prediction was written for this pair). `energy_transformer` from its MIM
source did not: 0.5598 against 0.5988 (test 0.5670 against 0.5987), a missed prediction, reported as measured; nothing was tuned
or run again.

**Pretrain from pretrain.** Both arms copied every weight of their source (13 and 224), the decoder included, since each pair of
records agrees on `tokenizer`, `mean` and `std`, and at epoch zero the loaded weights scored the source's best `val_loss` to the
last bit, 0.17507707 and 3.7777965 (the selection masks are fixed by seed, split and row, so the value depends on the weights
alone); that value is the term of the bar that binds. `beit_mim` went below it, 3.6336 at its epoch 2, exit 0. `et_mim` did not:
its `val_loss` was 0.1891 after the first epoch and 0.1783 after the last, above the loaded 0.1751, so it exited 1, a missed
prediction. The bar under `init` exists to fail a fine-tune that does not improve on its source, so that exit is the rule
working, not a fault. Both arms kept their source's optimizer settings, so each ran its schedule again from the warmup (a rate
here is the one at an epoch's first step): `et_mim` was back at its lr 5e-4 after 2 epochs, where `et_source` had begun its last
epoch at 7.75e-5; the 10 warmup epochs of `beit_mim` outlast the run (its `run.log` warns that the rate never reaches 1.5e-3),
so it began its last epoch at 4.50e-4, where `beit_source` had begun its last at 1.47e-3. The gate did not test whether this
difference decided the two outcomes.

**The refusal.** `energy_transformer/et_tiny` at 64 px on Imagenette from `et_source` exited 2 after 11 s on the CPU, before the
claim: no run directory was created and no weight was copied. The error names the source's grid of 8 x 8 patches (32 px at
`patch_size` 4, which `init` keeps) and the 16 x 16 grid of 256 tokens it would become, then says `the Energy Transformer
position table cannot change its grid: no reference rule resamples it (the Energy Transformer paper describes no fine-tuning at
another resolution); train this run at the source's grid (its image_size and patch_size)`.

**`predict` and `export`** of both sources, on the CPU: 20 checks, all holding. `predict` on 8 cifar10 test images wrote, for
each source, one float32 `.npy` of shape (64, 192) per image, a row per patch of the 8 x 8 grid, and `index.json` last. `export`
wrote 7 cells, each with a `<out>.task.json` equal to its run's `task.json`, and each answered the same images within the
check's bound, 1e-4 times the largest absolute value in `predict`'s arrays (56.89 for `et_mim`, 6.383 for `beit_mim`). The
largest absolute difference from those arrays, in the order `keras`, `saved_model`, `tflite`, `onnx`: 0.0, 3.1e-5, refused,
3.1e-5 for `et_mim` and 0.0, 1.9e-6, 6.0e-6, 2.9e-6 for `beit_mim`. The refused cell, `tflite` of `et_mim`, exited 2 and wrote
nothing (the pretrain section above gives its reason).

Both `energy_transformer` runs end with the status `ok_reload_unverified`: their `final_model.keras` reloaded with outputs up to
1.2e-3 and 9.9e-4 apart, where their `run.log` allows 1e-5 (TF32 on). Their `best_model.keras`, which the test accuracies above
are read from, scored the test split as the in-memory best weights did (largest gap 0.0 and 0.0); every other run ends `ok`, and
no claim of the gate reads the status. The gate added only `p4h_gate_<arm>_14f3ef3a` run directories to `results/`: 85 entries
before, 95 after.
<!-- pretrain-gate:end -->

**Figures, analysis and TensorBoard**: five keys decide what is written besides the models and the
summary. The region between the markers below is read by
`tests/test_train/test_api/test_the_knob_docs_name_real_keys.py`, which checks the config keys (and any `=value`), the
defaults in the table, the hook names and signatures, the file paths and the output file names it mentions against the
code, and the cost table against its evidence file, so a stale one of those fails the test. It does not check the
wording of a description (what a knob writes or needs) or any number that is not a cost in that table; the test's
docstring lists what is unchecked.

<!-- knobs:begin -->
| Key | Default | What it does |
|---|---|---|
| `analysis_args.figures` | `true` | Writes `visualizations/`: `training_dashboard.png` (redrawn after epoch 1, about 20 times per run, and at the end), the curves of every key the task logs (one `curves_<group>.png` per group of loss, classification, segmentation, detection, depth and other, redrawn about 20 times per run and at the end, so `val_map50`, `val_mae`, the k-NN and `abs_rel` are drawn and not only in `training_log.csv`), then after the best weights are loaded `confusion_matrix.png`, `per_class_metrics.png`, `confidence_calibration.png`, `misclassifications.png` and `classification_report.json` (these five need a test split). Beside those: an `image_segmentation` run with a test split also writes `confusion_matrix.png` (the pooled pixel confusion of the best weights over the whole test split, counts and row-normalized, void left out) and, when the best epoch is not the last, `best_vs_final_predictions.png` (image, ground truth, best weights, last-epoch weights; `visualizations.not_drawn` in the summary says why it is missing otherwise); an `energy_transformer` classification run writes `energy_trace.csv` (the energy of one fixed selection batch at each step of the descent, one row per epoch, one header across a resume); a `bfconvunext` or `convunext_biased` denoising run writes `bottleneck_health.png`, `epoch_NNNN_bottleneck_first.png` and `epoch_NNNN_bottleneck_energy.png` (the deepest latent of the model on the noisy patches of the triptych, every `epochs // 20` epochs and once more at the end, with `final` in the place of the epoch number); a `time_series_forecasting` run writes `epoch_NNN_forecast.png` (the first six fixed selection windows through the decode row, on the dashboard's cadence); an `object_detection` run writes `epoch_NNN_detections.png` (four fixed selection images with ground-truth and detected boxes, on the same cadence); a `language_model_pretraining` run writes `generation_probes/probes.jsonl` (sampled text after three fixed prompts at the end of every `epochs // 20`-th epoch, one line per round). `false` writes none of them and `ece` in the summary is null |
| `analysis_args.model_analysis` | `true` | Runs the full model analyzer once, after training, on the best weights, into `model_analysis/` (`analysis_results.json` and seven PNGs: weights, spectral, information flow, calibration, training dynamics and the summary dashboard). Needs a test split. `false` leaves `analyzer.status` at `skipped` |
| `analysis_args.epoch_analysis_every` | `0` | `N > 0` runs the data-free epoch analyzer (weights and spectral only) before training into `epoch_analysis/epoch_000/` (the untrained model), after epoch 1 into `epoch_001/`, then at epochs N, 2N, ... into `epoch_NNN/`. `0` is off. A failure on a built model stops the fit, so no snapshot is silently missing. A resumed run does not redo `epoch_000` and `epoch_001` |
| `analysis_args.conformal_alpha` | `null` | A level strictly between 0 and 1 (0.1 aims at 90% coverage) writes `conformal.json` and `conformal_model.keras` (outputs logits, probabilities and set membership), calibrated on the test split. `null` skips it and the summary's `conformal` is null. A level with no test split is skipped with a note |
| `analysis_args.eval_batch_size` | `"auto"` | Images per pass of the predictions made after training: the figures' predictions (every dataset, folder and csv included), the model analyzer's predictions (it caps its own 32 at this value when this is lower; its information-flow pass sizes its own batch from the analyzer's memory budget and does not read it) and the final-model load check (the same cap), and the validation and test splits of the in-memory datasets (CIFAR, MNIST). The validation and test splits of ImageNet, Imagenette, folder and csv data are batched at `batch_size` and ignore it. `auto` is the recipe's value, and 256 where the recipe says nothing, so a default run evaluates exactly as before. The cliffordnet recipes on ImageNet and Imagenette set the batch they train at (8 for `cliffordnet`, 16 for `cliffordnet_hier`), because 256 images of 224 px ask 18 GB. Those recipe values are keyed to the dataset: folder and csv data take 256 whatever the family or the image size (a run on files of 224 px or more with a family whose ImageNet recipe sets a batch logs a warning naming `batch_size` and this key). It changes no weight, and it may differ when a run is resumed |
| `checkpoint_args.backup_every_steps` | `null` | `N >= 2` (and below the steps of an epoch) also writes the resume backup after every N-th batch inside an epoch, so a kill loses at most N batches of training; `null` backs up at each epoch end only. A resume continues the killed epoch on the weights of the last copy and runs only the batches that copy had not taken, from a fresh pass of the data (some examples of that epoch repeat and some are missed; `language_model_pretraining` and `text_classification` continue their stream instead, so none repeats and none is missed); the optimizer's step count and the learning rate of every step are the unkilled run's, and that epoch's row holds the train metrics of its remaining batches only. Each copy writes the weights and optimizer state twice (the previous copy is kept); the cost per save is in the backup table of the ImageNet section. Refused for `depth_estimation` (its section says why) |
| `logger_args.tensorboard` | `{}` | `{}` writes TensorBoard event files into `tensorboard/` (`train/` and `validation/`); `null` turns them off; a dict with keys is refused, because no TensorBoard option is wired |
| `optim_args.optimizer` | `"auto"` | the recipe's optimizer, or `adamw`, `adam`, `sgd` or `rmsprop`. A switch away from the recipe's needs an explicit `optim_args.lr`, and every option that belongs to the recipe's optimizer only resolves to none. `rmsprop` takes `optim_args.momentum` and `optim_args.epsilon`, and refuses `optim_args.beta_1`, `optim_args.beta_2` and `optim_args.weight_decay` (its decay would be an L2 penalty on the model, which only sgd is given), as the legacy BEiT, Energy Transformer and DINO trainers refused a decay under it |
| `optim_args.schedule` | `"auto"` | the schedule after warmup: `cosine_decay` (the recipes'), `exponential_decay` or `constant`. `exponential_decay` falls from `optim_args.lr` to `optim_args.lr * optim_args.min_lr_ratio` over the decay length (`optim_args.decay_over`), so `optim_args.min_lr_ratio` is its decay rate and must be above 0. The legacy parsers listed `exponential_decay` but gave the builder no decay rate, so the choice raised a KeyError at every run: there was no legacy value to carry (D-018 of plan 0cf2bb0d) |

Measured cost, one run each, so a difference of a few seconds is inside the noise. Setup: `vit/vit_pico` on 240 fake
CIFAR-10 images (240 test images), 3 epochs, batch 16, CPU with one thread. Each row turns on the one setting, against a
base run with figures, model analysis and epoch analysis off and TensorBoard on (the `base` row, wall seconds of the whole
call); the TensorBoard row is the base run against one with TensorBoard off. The cost grows with the number of layers and
test images. The durations of the knobs are stated only in this table, and `test_the_knob_docs_name_real_keys.py` recomputes every row from
`tests/test_train/test_api/knob_cost_evidence.json` (a copy of the measurement in the untracked
`plans/plan-2026-10-31T180033-2faf890a/scratch_step13/measure_out.txt`; the test does not re-measure it).

<!-- costs:begin -->
| Setting | Extra wall seconds | Output, MB |
|---|---|---|
| `base` | 68.0 | - |
| `analysis_args.epoch_analysis_every=1` | 29.3 | 6.4 |
| `analysis_args.model_analysis=true` | 23.4 | 3.1 |
| `analysis_args.figures=true` | 6.9 | 0.4 |
| `analysis_args.conformal_alpha=0.1` | 4.2 | 32.6 |
| `logger_args.tensorboard={}` | 3.0 | 0.2 |
<!-- costs:end -->

`epoch_analysis_every=1` writes four snapshots (`epoch_000` to `epoch_003`). The `conformal_model.keras` of the conformal
row is a full copy of the model. The `base` row is the whole call, not an extra, and the TensorBoard row is inside the
noise of one run each.

**A failed analysis is named, with its reason.** The analyzer isolates a failing analysis and carries on, so
a run can write a normal-looking `model_analysis/` after one of its parts failed. For this task the summary's
`analyzer` block gains `summary.analyzer.failed_analyses`, an object that maps each name to its reason, only when
it is not empty (a clean run writes the same keys as before), and `run.log` carries a WARNING. A name is an
analysis that was attempted and left no result (`weights`, `calibration`, `information_flow`,
`training_dynamics`, `spectral`), a figure set that raised (`visualizer:calibration`, `visualizer:summary`, and so
on), `analysis` (a failure before any analyzer ran) or `model_analysis` (the whole call raised and returned
nothing). The reason is `ExcType: message` of the swallowed exception, or a sentence for an analysis that ran and
produced nothing (spectral on a model whose layers all have fewer than `spectral_min_evals` = 10 eigenvalues
says so). When any analysis is named, `summary.analyzer.status` reads `partial` instead of `success`; `error`,
`missing` and the other statuses are unchanged. The analyzer writes `model_analysis/analysis_results.json` before
it draws any figure, so a figure that crashed loses no computed number; the file gains an `analysis_failures`
object only when something failed. In the analyzer's summary dashboard a missing ECE or Brier prints `n/a`, not 0.0.

**For a task author**: the trainer calls two optional hooks and one required one for this output. They are
documented at their definitions in `api/trainer.py`: `TaskTrainer.figure_callbacks(config, data, vis_dir)`
returns per-epoch figure callbacks (called only while `analysis_args.figures` is true, placed after the
epoch log line and before the dashboard); `TaskTrainer.run_analysis(config, model, test_data, history, experiment_name, run_dir)`
returns what the model analyzer returns, `None` when it raised; `TaskTrainer.evaluate_and_report(config, data, fit)`
is the required end-of-run sequence that calls them. `src/train/AGENTS.md` has the rules.

**Every run also ships a picture of its own model**, while `analysis_args.figures` is true: the shared
`create_callbacks` attaches `ModelGraphCallback`, which writes into `visualizations/` a
`model_graph.png` (the layer tree as boxes, drawn with matplotlib, so a picture needs NO graphviz),
a `model_graph.md` (the same layers as a Mermaid block, which renders with nothing installed, and as a
table), a `model_graph.dot` (graphviz source), a `model_graph.keras` (the model's dataflow graph as a
functional twin of its own layers, the file a graph viewer reads) and a `model_graph.json` (what was
written, what was not, and why); a `model_graph_graphviz.png`/`.svg` needs `pydot` and the graphviz
`dot` binary and a `saved_model/` needs a model TensorFlow can export, so a machine without them gets
the refusal in that JSON. A tensor output is refused nothing by this: an artifact that cannot be
written is recorded, never raised, and never costs the run.
<!-- knobs:end -->

**Predict**: `python -m train predict model=<run dir or .keras> data=<image or directory> out=pred.json`
writes a new JSON list of `{"path", "labels", "scores"}`, every class best first. A directory is
searched recursively. `out` must not exist. A segmentation run and a denoising run write a new directory of PNG
files and an `index.json` instead (the segmentation paragraph below and `image_denoising` above), a forecasting run takes a csv or a `.npy` or `.npz` of windows and writes one JSON file of forecasts (`time_series_forecasting` above), a depth run writes a new directory of float32 `.npy` relative-disparity maps and an `index.json` (`depth_estimation` above), and a
`pretrain` run a new directory of float32 `.npy` patch-token embeddings and an `index.json` (`pretrain` above). **On ImageNet the `labels` are WordNet ids** such as `n01806143`, not
words, and so are the `class_names` of `task.json`. The loader sorts the 1,000 ids and takes the position as the class
index; the devkit's `meta.mat` maps an id to its words:

```python
from scipy.io import loadmat
rows = [r for r in loadmat("<imagenet_root>/devkit/meta.mat", squeeze_me=True)["synsets"] if int(r["num_children"]) == 0]
words = {str(r["WNID"]): str(r["words"]) for r in rows}      # "n02012849" -> "crane"
```

The names stay ids because the words repeat, and the predictor refuses a record whose class names repeat (`'class_names'
repeats ...`). Measured on the real devkit (`meta.mat`, 1,000 leaf synsets): 998 distinct first words; `crane` is two classes
(`n02012849`, the bird, and `n03126707`, the machine; their whole `words` strings are equal too) and `maillot` is two
(`n03710637` and `n03710721`, whose strings differ: `maillot` and `maillot, tank suit`). Use the id as the key. Through the Python `Predictor`, a colour array or PIL image given to a
grey model (MNIST) is made grey on its 8-bit pixels with the loader's own rule, `(9797 R + 19234 G + 3737 B) >> 15`
(libpng's weights as `tf.io.decode_image(channels=1)` uses them), so a PNG gives the loader's pixels exactly (checked
within 1e-5, measured 0). **Measured limit:** a JPEG given as a path is read by the loader's decoder and is exact, but
a JPEG that was already decoded to an array or a PIL image has lost the Y plane the decoder takes its grey from, and
PIL's and TensorFlow's JPEG decoders differ, so its grey is off the loader's by up to 14 levels of 255 on random
colour noise at quality 75 (mean 0.56; 13 and 1.15 at quality 95) and by 1 to 2 levels (mean 0.5 to 0.6, about
0.002) on smooth images: above 1e-5, and not removable from the decoded pixels.
A 16-bit grey PIL image (`I;16` and its byte-order variants) is converted as the decoder reads the same file, each
sample's high byte, and is equal to the loader on it; PIL's `I` and `F` (32-bit integers and floats) are refused with a
`ConfigError` naming the mode, because the loader reads no file of that depth. A 16-bit RGB or RGBA PNG opens in PIL as
8-bit, which cannot be told from an 8-bit file, so for a grey model it is within 1 level of 255 of the loader (measured; a
path is exact). `load_model` refuses, at load, a `task.json` whose `task` is not one this reader knows or that its family
does not train, whose family or variant is not the model's (a classification family by its class and `get_config()`, a segmentation
family by its layers; see the segmentation paragraph), or whose `input_shape` (`input_size` for a segmentation run) the model does not take, whose `mean` is outside 0 to 1 or whose `std` is
outside 1e-6 to 1 (the images are standardized from the range 0 to 1; a `mean` of 1e30 used to predict NaN without an error),
and a `.keras` zip with no `config.json` or no weights, each with a `ConfigError` naming the problem. **Limit:** the class
names are checked for their count and for repeats, never for their order, so a `task.json` whose names are a permutation of
the right ones loads and reports the wrong name for the swapped classes; nothing in the file or the model can tell. A run whose `model_args` change a key of its variant's table
(`depth` of `cliffordnet/nano`, `blocks_per_stage` of `resnet/resnet18`, `depths` of a convnext) records those keys in an
optional `variant_overrides` object of `task.json`, written only when there is one; `predict` and `export` then compare
the model with the variant plus those changes (and `export` copies the object into `<out>.task.json`). A ViT's `scale`
cannot be overridden: choose the variant (`model=vit/vit_tiny`); the request is refused before the run directory is made.

**Predict for a segmentation run** (D-080, `train.api.segmentation_predictor`): `load_model` returns a
`SegmentationPredictor` when the record's `task` is `image_segmentation`, and `predict model=<run dir or .keras>
data=<image or directory> out=<new directory>` writes `<stem>.png` for each image, the class id of every pixel
(8 bit; 16 bit above 255 classes), and, LAST, `index.json` (`{"class_names", "masks": [{"path", "mask", "size"}]}`). A
mask has the size of its image after the EXIF orientation is applied, not the model's: the decoder is the training
pipeline's (`segmentation_data.image_to_rgb`, one function for a path and a PIL image), the image is resized to
`input_size` bilinearly as in training, and the model's logits are resized BILINEARLY to the image's size before the
argmax (a nearest-neighbour resize of the argmax is blocky and drops the margin between classes; a hand fixture whose
two answers differ pins it). The resize runs in pieces of classes when `height * width * classes` passes 2^26 floats and
the pieces give the answer of one piece. From Python, `SegmentationPredictor.predict(x)` takes a path, a PIL image or an
array (RGBA loses its alpha, grey is repeated, a floating array must lie in [0, 1] and is rounded to its byte) or a list
of them, and returns `{"masks": [...], "class_names": [...]}` ALWAYS as a list (a mask is already 2-D). A run that fails
half way leaves the PNGs it wrote and no `index.json`; two images with one stem (`a/cat.png`, `b/cat.jpg`) and a record
whose `output` is `logits` are refused before the model is loaded. **What `load_model` checks of a segmentation file (D-088, which replaces the limit D-080 stated):** the two
families are functional models with no class and no table keys in their config, but they share no layer class, so
`ModelSpec.observe` reads the layers. A file that holds no layer of the family the record names (a `convunext/tiny`
file under an `accunet/base` record, or the reverse) is refused naming the layers it does hold, and the variant keys
the layers show must equal the record's table plus its recorded `variant_overrides`: ConvUNext's `depth` (the count of
`DownsampleAndSkip`), `initial_filters` (the width of `ConvStem`), `blocks_per_level` and `convnext_version`; AccUNet's
`base_filters` and `mlfc_iterations`. It also checks that the variant is in the table, that each override is a table
key, and that the model takes `input_size` and gives one score per class name per pixel at that size. What it cannot see:
ConvUNext's `drop_path_rate` (no layer shows it) and a `model_args` key outside the table (`kernel_size`), because
rebuilding the variant to compare weight shapes was rejected (such a key changes the shapes and the record does not carry
it) and so was comparing `model.name` (`model_args.model_name` renames it); two variants that differ only there are not
told apart, and neither are two runs of one family and variant with the same class count.

**`task.json` is schema version 2** (D-073, `train.api.predictor`): a classification record has the keys and the order
of version 1 and only `schema_version` changed; a segmentation record has `input_size` as `[height, width]` (not
necessarily square), `channels`, `ignore_index`, `mask_threshold` and `output` where a classification record has
`input_shape` and `eval_transform`; a denoising record has `channels`, `size_multiple`, `data_range` and `output` and no class names,
statistics or input size (see `image_denoising`); a forecasting record has `lookback`, `horizon`, `channels`, `value_cols`, `time_col`, `scale_floor`, `head`, `quantile_levels`, `point_index`, `decode`, `data_format` and `data_sha256` and no class names, statistics or input size (see `time_series_forecasting`); a depth record has `input_size` (`[height, width]`, the size the model is built at), `channels` (3), `normalize` (`imagenet`) and `output` (`relative_disparity`) and no class names or statistics (see `depth_estimation`); a pretrain record has `input_size`, `channels` (3), `normalize` (`standardize`), `mean`, `std`, `patch_size`, `tokenizer` and `output` (`patch_embeddings`) and no class names (see `pretrain`). `load_model` holds a forecasting record to its model: `lookback` and `channels` against the input the model was BUILT for (every family, a mismatch is a named error that names the field), and the decode row, head, levels, median, horizon and channels against what the model outputs; `time_col` is the time column the run checked, and `predict` of a csv checks the order with the loader's own function (null: the rows are the time order). `scale_floor` is not checked against the model: the model does not carry it, so a hand-edited value cannot be detected, and it changes every forecast (it is the flatness threshold of the standardization). A record of version 1 is refused, in one sentence that names the file and says the
run has to be trained again, by `predict`, by `export` and by `resume_interrupted=true` (the last before the data is
loaded). There is no converter and no reader: a run directory made before this change cannot be predicted from, exported
or resumed (its files are not touched, and `best_model.keras` still loads in Keras).

**Export**: `python -m train export model=<run dir or .keras> out=<path> format=keras|saved_model|tflite|onnx`
writes one new file (a directory for `saved_model`) and `<out>.task.json` beside it, and prints
only the path on stdout. Input contract: float32 `(batch, height, width, channels)` pixels scaled
to `[0, 1]` then standardized, `(x - mean) / std`, with the mean and std in `<out>.task.json`;
the output is raw logits, one per class name in that file for a classifier, `(batch, classes)`. **A forecasting run** exports raw windows `(batch, lookback, channels)` and returns the forecast in the series' own units, and refuses five of its 36 cells by name (`time_series_forecasting` above). **A depth run** exports all four formats at its trained size and refuses any other size by name in the three traced formats (a `keras` file is the trained model and ignores `input_shape`; `depth_estimation` above). **A pretrain run** exports the backbone's patch-token embeddings at its trained size only and refuses `et_mim` tflite; an `energy_transformer` classifier refuses tflite (`pretrain` above). **A segmentation run**
(D-081) exports the same four formats and the output is one score per class per pixel, `(batch, height, width, classes)`,
at the `input_size` of `<out>.task.json` (a version 2 record, the run's own, byte for byte): height and width are fixed
to it and may differ, only the batch is free, and the mask is the argmax over the last axis after the caller resizes the
scores to the picture (`python -m train predict` does that). Measured on CPU, ConvUNext `tiny` and AccUNet at 32x64 in
all four formats: 2e-6 at most against Keras on scores of scale 1, two calls of an artifact equal, `tflite` with built-in
operators only (no Flex); ConvUNext `tiny` with the real Oxford-IIIT Pet weights of the step-28 run on 16 real test
images at 128x128 and, the same weights in a copy built at 128x256, at 128x256: 5e-6 at most on scores of scale 7, every
argmax equal in all four formats. Serving on a GPU is again a different computation: Keras on the GPU against the CPU files, same weights and images, differs by up to 8.2e-3 on scores of scale 7.7 and 1 pixel in 9,400 has another argmax (agreement 0.999893); no format changes that. A `mixed_float16` run returns half-precision scores (Keras does), and a model that
computes in `bfloat16` is refused as `tflite` by name, as a classifier is. Other pixel ranges give numbers and
no error. A `tflite` file of a CliffordNet needs the Flex delegate (a WARNING says so). The check `export` makes of such a
file runs the Keras model on the CPU, as the interpreter does, so a GPU machine compares CPU with CPU (the tolerance is
unchanged: 1e-4 of the logits' scale, and a file that really differs is still refused). **Serving on a GPU is a different
computation from the CPU's**: it differs from the CPU's by about 1e-3 in the logits. Measured on the ImageNet gate's `cliffordnet/nano`, the same weights run on the GPU and on the CPU: up to 1.1e-3 on logits of scale 3.6 for 16 real validation images (5.8e-4 on scale 3.0 for 16 noise images), argmaxes equal on all 16 of each. No export format changes that.

**A trained AccUNet's `saved_model` against Keras depends on the device the comparison runs on** (plan 98b866fb step 1, `scratch_step1/accunet_export_regimes.json`; the iteration 3 gate had read 1.7% of the scale, 2.29 on 135, with the GPU visible). One `saved_model` of the real Pet weights of `train_api_review3_accunet_pet_b8` (scores up to 220.5), exported by a CPU process and again by a GPU process, run on 16 real test images at 128x128, against Keras in the same regime: on the CPU 9.2e-4 (4.2e-6 of the scale, argmax agreement 1.0, so inside the 1e-4 `RTOL`); on the GPU with TF32 on (the RTX 4090's default) 9.3 to 9.4 (4.2% to 4.3% of the scale, agreement 0.9957 to 0.9963); on the GPU with TF32 off 2.5e-3 (1.1e-5, agreement 1.0). Against Keras on the CPU as the reference, the TF32 file differs by 2.6 to 2.8 (1.2% to 1.3%). The export is not at fault, the device's arithmetic is: a comparison of an export with Keras belongs on the CPU, as the `tflite` check already does (D-042), and the exported file is the same bytes whichever process wrote it. ConvUNext's GPU gap is a hundredth of that (8.2e-3 on scores of scale 7.7, 1.1e-3 of the scale, step 31).

**EXIF orientation and a segmentation prediction** (plan 98b866fb step 1, `scratch_step1/exif_stability.json`, 16 real Pet test photographs, CPU, ConvUNext `tiny` and AccUNet `base`, 3 epochs each, plus the 20-epoch ConvUNext and a second AccUNet): a picture and the same decoded array stored rotated with EXIF orientation 6 (a PNG, lossless) decode to equal arrays and give equal logits and equal masks, for all four runs; a test pins it. A JPEG that was rotated and encoded again is a different array (mean difference 1.4 of 255) and the prediction moves with the array, not with the orientation: against the upright file, ConvUNext agrees on 99.8% of the pixels (99.9% for a re-encode with no rotation at all), AccUNet on 92.7% to 92.9% (93.1% to 94.3% with no rotation), so about 40 times as many pixels change for AccUNet. This is a property of those AccUNet weights under a second JPEG generation, not of the EXIF handling.

**Exit codes**: 0 success; 2 a request that cannot be honoured (bad key, value, path, data,
resume), found before the run directory is claimed whenever it can be seen without loading the data (the few that need
the loaded data, such as a `checkpoint_args.backup_every_steps` not below the steps of an epoch, come after the claim and
say so), and before TensorFlow is imported only for the checks the command line makes itself (an unknown key, a value out
of range, a missing path of `predict` or `export`: 0.04 s). Everything that needs the model name or the data comes after
the import, because naming a model imports its family's module and that imports TensorFlow (measured, one run each, no
GPU: a missing `data.imagenet_root` exits 2 after 3.2 s, a bad `metric_args.watch_metric` after 4.0 s, a resume of a missing
run after 3.9 s). Checking the model name without importing the family was judged not worth the registry change. 1 a run
that finished without reaching its
success threshold, or any unexpected failure (a traceback). `data.dataset=imagenet` and `imagenette` look at
the disk before the run directory is made, with path tests only: a missing `data.imagenet_root`, a root
without `train/` or `val/`, a devkit (`data.devkit_dir`, or `devkit/` under the root) without `meta.mat` or
`ILSVRC2012_validation_ground_truth.txt`, and no `imagenette/320px-v2` records under `$TFDS_DATA_DIR` (or
`~/tensorflow_datasets`) each exit 2 with a message that names the key and the path looked at.

**Recipes on ImageNet and Imagenette**: each of the eight classification families has an entry for `imagenet` and for
`imagenette` in its recipe, so the notice `No recipe overlay for <family> on <dataset>` is printed only for a
dataset a family has no entry for (`mnist` for `vit`, `resnet`, both cliffordnet families, `beit` and `energy_transformer`). What a run on one of
these pairs resolves to, with every value `auto`:

| Family | Dataset | Epochs | Batch | Optimizer | Peak lr | Weight decay | Warmup epochs | Augment | Smoothing | Image size | Patience | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vit | imagenet | 50 | 128 | adamw | 3e-4 | 0.05 | 5 | none | 0 | 224 | 15 | legacy (deleted, plan 0cf2bb0d): `vit/train_vit.py:67,83-89,98,290` |
| vit | imagenette | 200 | 128 | adamw | 3e-4 | 0.05 | 20 | none | 0 | 224 | 15 | new: rules E, W below |
| resnet | imagenet | 100 | 256 | sgd | 0.1 | 1e-4 as `L2(5e-5)` | 5 | none, loader colour jitter | 0 | 224 | 15 | legacy (deleted, plan 0cf2bb0d): `resnet/train_resnet.py:61,74-80,87,345` |
| resnet | imagenette | 200 | 128 | sgd | 0.05 | 1e-4 as `L2(5e-5)` | 10 | none | 0 | 224 | 15 | new: rules E, B, L, W |
| convnext_v1, convnext_v2 | imagenet | 100 | 64 | adamw | 1e-3 | 1e-4 | 0 | none | 0 | 224 | 50 | legacy (deleted, plan 0cf2bb0d): `convnext/common.py:155,160-165,258-265` |
| convnext_v1, convnext_v2 | imagenette | 100 | 64 | adamw | 1e-3 | 1e-4 | 0 | none | 0 | 224 | 50 | new (the legacy trainer refuses Imagenette): rules E, M |
| cliffordnet | imagenet | 200 | 8 | adamw | 1e-3 | 0.1 | 0 | none | 0 | 224 | 30 | legacy (deleted, plan 0cf2bb0d) except the batch (legacy 128): `cliffordnet/train_cliffordnet.py:241-246,611,652-664,681`, `common/args.py:345`; batch measured, see Memory fit |
| cliffordnet | imagenette | 200 | 8 | adamw | 1e-3 | 0.1 | 0 | none | 0 | 224 | 30 | legacy (deleted, plan 0cf2bb0d) except the batch (legacy 128): `cliffordnet/train_cliffordnet.py:247-251,611,652-664,681`; batch measured, see Memory fit |
| cliffordnet_hier | imagenet | 200 | 16 | adamw | 1e-3 | 0.1 | 0 | none | 0 | 224 | 30 | legacy except the batch (legacy 128): same lines as `cliffordnet`; batch measured, see Memory fit |
| cliffordnet_hier | imagenette | 200 | 16 | adamw | 1e-3 | 0.1 | 0 | none | 0 | 224 | 30 | legacy except the batch (legacy 128): same lines as `cliffordnet`; batch measured, see Memory fit |
| beit | imagenet | 50 | 128 | adamw | 5e-4 | 0.05 | 5 | none | 0 | 224 | 15 | the optimizer of `beit/train_classification.py` (deleted, plan 0cf2bb0d), the epochs and batch of `vit` (plan 5c6cc105 D-028) |
| beit | imagenette | 200 | 128 | adamw | 5e-4 | 0.05 | 5 | none | 0 | 224 | 15 | the same |
| energy_transformer | imagenet | 50 | 128 | adamw | 5e-4 | 0.05 | 2 | none | 0 | 224 | 15 | the optimizer of `energy_transformer/train_classification.py` (deleted, plan 0cf2bb0d), the epochs and batch of `vit` (D-028) |
| energy_transformer | imagenette | 200 | 128 | adamw | 5e-4 | 0.05 | 2 | none | 0 | 224 | 15 | the same |

"Augment none" adds nothing to the loader's own random-resized-crop and flip, which every ImageNet and Imagenette
run has (`resnet` on ImageNet adds the loader's colour jitter through `imagenet_augment_color`, which the loader
refuses for Imagenette). "Smoothing" is the label smoothing of the loss, 0 everywhere: the task builds a plain sparse
cross-entropy, `vit` has no smoothing (`vit/train_vit.py:290`, deleted, plan 0cf2bb0d; its `label_smoothing` field, which only refused a nonzero value, is deleted with its flag), the `label_smoothing` field of `resnet/train_resnet.py` (deleted, plan 0cf2bb0d)
(default 0.1, never read by its loss) is deleted with its flag, and the other two trainers default to 0. "Image size" is the dataset's own 224 (`transform_args.image_size`
can change it). Other values of the recipes: ViT uses patch 16 at 224 with dropout 0.1 and attention dropout 0.1
(`vit/train_vit.py:79-80,426-428`, deleted, plan 0cf2bb0d); the patch of `vit`, `beit` and `energy_transformer` is 4 at a side of at most 32 px that 4
divides (CIFAR's 32, MNIST's 28; a 16 px run went from one patch of 16 to 16 patches of 4, D-047) and 16 otherwise, and a patch
that does not tile the side is refused before the claim (`Invalid value for 'model_args.patch_size': 'vit' cuts its input into
square patches of 16 px (model_args.patch_size), which do not tile the image side of 30 px (transform_args.image_size); ask for a
patch that divides the side, or a side it divides`); the sgd weight decay of `resnet` is an L2 penalty on the model, of strength
`wd / 2`
because Keras' `L2(l)` has the gradient `2 * l * w` and He et al.'s SGD weight decay `wd` adds `wd * w` to it (before step 10e of plan 98b866fb
the penalty was `L2(wd)`, twice the paper's decay), and it reaches convolution and dense kernels only, where torchvision's reference
trainer decays every parameter by default (BatchNorm scale and shift and the dense bias, 0.09 percent of `resnet18`'s parameters, get none: Goyal et al. 2017, arXiv 1706.02677 section 4.2, apply no decay to the BatchNorm coefficients, and the "no bias decay" rule of Bag of Tricks, He et al. 2019, arXiv 1812.01187, decays only the weights of convolution and fully connected layers, which is this rule);
`resnet` has no gradient clip (the legacy trainer's global clip of 1.0 is deleted from both arms: neither He et al. 2015 nor torchvision's
reference trainer clips); adamw decays in the optimizer (the legacy `resnet` trainer under `--optimizer adamw` builds no penalty and hands the optimizer the typed `--weight-decay`, since step 13.2 of plan 98b866fb; before it built the `wd / 2` penalty as well and left the optimizer its own default 0.004); `convnext_v1` and `convnext_v2` use strides 4, drop path 0.1 and dropout 0 on both datasets; stochastic
depth is 0.3 for `cliffordnet` (0.4 for `cn_64_5`) and 0.1 for `cliffordnet_hier`; `beit` and `energy_transformer` use patch 16 at
224, dropout 0, a global clip of 1.0 and drop path 0.1 (`beit`) or 12 energy steps (`energy_transformer`), and log one notice naming
what no run measured (`recipes.recipe_notices_of`), without the clauses about a number the request typed (`batch_size`, `epochs`
or a smoke run, `optim_args.optimizer` or `lr`, `transform_args.augment`; D-044). The cliffordnet batches are measured, not
legacy (Memory fit, below). The table is pinned, value by value, by
`tests/test_train/test_api/test_the_imagenet_and_imagenette_recipes.py`, which also reads the legacy trainers'
own defaults and compares.

**What the `resnet` decay and clip changes did to a run** (step 10e of plan 98b866fb; `resnet/resnet18`, Imagenette at 128 px,
`transform_args.image_size=128 epochs=30`, the recipe otherwise, RTX 4090, 30 epochs, a selection split of 946 images so one image is
0.11 points; before = the recipe with `L2(1e-4)` and a global clip of 1.0, after = `L2(5e-5)` and no clip). Best selection accuracy,
seeds 42 and 43: before 0.8150 and 0.8224, after 0.8478 and 0.8404 (+3.3 and +1.8 points); test accuracy at the best epoch 0.7997 and
0.8196 before, 0.8270 and 0.8316 after. The same tree with one old setting put back through `optim_args` shows where it came from: the old
clip alone (`optim_args.global_clipnorm=1.0`) costs 3.4 and 1.4 points against the new recipe, the doubled decay alone
(`optim_args.weight_decay=2e-4`) changes it by -1.3 and +0.3 points (not attributable), and both put back reproduce the old run (seed 42:
0.8150 against 0.8150). So at this length the doubled decay cost nothing measurable, and the clip cost about two points; a 30-epoch run
of a small model is not a statement about the 100-epoch ImageNet recipe.

**The `resnet` legacy trainer and the API on ImageNet** (step 11 of plan 98b866fb, no parity claim; the trainer was deleted by plan 0cf2bb0d). `resnet/train_resnet.py` reads ImageNet
only: `TrainingConfig.imagenet_root` is checked by `require_imagenet_root` and `train_resnet_imagenet` loads the dataset `"imagenet"`, with no
`--dataset` flag, so only the API can train a `resnet` on Imagenette or CIFAR-10. Both arms apply the decay as `L2(wd / 2)` on the kernels
(`train.common.optimizer.sgd_weight_decay_regularizer`) and neither clips the gradient. On one subset (`resnet18`, 224 px, batch 256, seed 42,
12,800 training images, 5,000 held-out selection images, 50 steps, `warmup_epochs=0`, RTX 4090) the two paths agree on the parameter count
(11,699,112), on the sha256 of the images and labels of the first four batches, and on the untrained inference-mode loss (104.9541, 15.2 times ln 1000,
both with the BatchNorm moving statistics still at their start values); the running training loss of the 50 steps differs by at most 0.008
(a repeat of the legacy arm differs from the first by 0.009), and after the epoch the training loss is 7.6176 and 7.6150 (legacy, twice) against
7.6148 (API). The selection loss is 7.577 and 7.651 (legacy, twice) against 7.827 (API), selection accuracy 0.0026 and 0.0020 against 0.0026:
the API value is 0.213 above the mean of the two legacy runs (7.614) and 0.176 above the higher one, 2.4 times their spread of 0.074, so it
lies outside both, and the cause is not established (only the first four of the 50 training batches were hashed, so the equality of the data
covers those and the 5,000 selection images). The model is at chance, so the gap says nothing about which path trains better. One epoch of 50 steps cannot rank the paths.

**The four Imagenette pairs that have no legacy trainer** (`vit`, `resnet`, `convnext_v1`, `convnext_v2`) get values
from these rules, each a derivation from a legacy value or a cited recipe, not from a run: no run of these four pairs
has been made, so read them as starting points. Only `cliffordnet` has an Imagenette parity run (the nano variant at 128 px and batch 32, see Parity below).

| Rule | Value | Basis |
|---|---|---|
| E, epochs | 200 for `vit` and `resnet` at batch 128, 100 for `convnext` at batch 64 | The fit split is 8,523 images (9,469 train records less 946 held out), 66 steps an epoch at batch 128 and 133 at batch 64, so 200 and 100 epochs are 13,200 and 13,300 steps: the step count of the one legacy Imagenette recipe, `cliffordnet` at 200 epochs (`cliffordnet/train_cliffordnet.py:664`, deleted, plan 0cf2bb0d). The ImageNet epochs (50, 100) would be 3,300 and 6,600 steps |
| B, batch | `vit` 128 and `convnext` 64 unchanged; `resnet` 128 | `resnet`'s 256 is 33 steps an epoch on this split (`resnet/train_resnet.py:61`, deleted, plan 0cf2bb0d) |
| L, learning rate | `resnet` 0.05; the others unchanged | linear scaling of the SGD rate with the batch, 0.1 x 128 / 256 (Goyal et al. 2017, "Accurate, Large Minibatch SGD"); the adamw rates are the legacy ones at the legacy batch |
| W, warmup | `vit` 20 epochs, `resnet` 10, `convnext` 0 | the legacy share of the schedule: `vit` 5 of 50 epochs (`vit/train_vit.py:83,87`), `resnet` 5 of 100 (`resnet/train_resnet.py:74,78`), `convnext` none (`convnext/common.py:264`), all deleted by plan 0cf2bb0d |
| Weight decay, patience, dropout | the legacy values (`resnet`: `wd` 1e-4 applied as `L2(wd / 2)`, the paper's strength) | no cited recipe changes them with the size of the data |
| M, `convnext` model arguments | strides 4, drop path 0.1, dropout 0 | the legacy table's only 224 px row (`convnext/common.py:155,160-165`, deleted, plan 0cf2bb0d), the ConvNeXt-T values; without an entry the factory would apply drop path 0 |

**Memory fit** (measured, GPU 0; `beit` and `energy_transformer` are not measured, and their recipe notice says so): for the smallest variant of each of the six other families on both datasets, for
`cliffordnet/lite` (the factory's default variant) and `cliffordnet/cn_64_5` (its largest), and for `resnet/resnet50`
(the legacy ImageNet trainer's default variant), 20 real train steps ran through `python -m train image_classification`
on an RTX 4090 (24,564 MiB; 717 MiB in use when idle), with XLA as Keras sets it (`jit_compile` auto; the logs show the
XLA cluster compiled), the recipe's own values except `batch_size`, and `epochs=1` on a `data.max_samples` that gives 20
steps. "Allocator peak" is the run's own `GPU peak on` log line (`tf.config.experimental.get_memory_info`, read right
after `fit`, so the validation pass is in it); "Device" is the highest `nvidia-smi` `memory.used` sampled every half
second. The device figure is always above the peak plus the idle use (the allocator holds a pool larger than its peak, and
the CUDA context and kernels sit outside it) and, once a model has a big temporary, the pool grows to about 22,600 MiB,
92% of the card, so Device is a ceiling and not a headroom measure. **The rule:** a batch fits when it completes 20 steps
with the allocator peak at or under 20,000 MiB, the device at or under 23,000 MiB, and no allocator garbage-collection or
out-of-memory line in the log (TensorFlow degrades silently otherwise: `Garbage collection: deallocate free memory
regions` means the allocator reached the card's limit and recovered, which is a run with no margin). The batch is halved
from the recipe's until one fits. An OOM was observed in each failed row below, not inferred: the process died on
`Out of memory while trying to allocate N bytes` or on an allocator `ran out of memory` line. On ImageNet the rows near 100
images per second are limited by the disk (the first read of those files, below); the rows that repeat a
`data.max_samples` read the same files from the page cache.

<!-- memory:begin -->
| Model | Dataset | Image | Batch | Allocator peak, MiB | Device, MiB | Steps | Seconds per step | Images per second | Result |
|---|---|---|---|---|---|---|---|---|---|
| `vit/vit_pico` | imagenet | 224 | 128 | 3,235 | 6,293 | 20 | 1.330 | 96.3 | fits |
| `vit/vit_pico` | imagenette | 224 | 128 | 3,230 | 6,277 | 20 | 0.045 | 2,843.7 | fits |
| `resnet/resnet18` | imagenet | 224 | 256 | 5,326 | 18,165 | 20 | 2.624 | 97.5 | fits |
| `resnet/resnet18` | imagenette | 224 | 128 | 2,630 | 9,330 | 20 | 0.061 | 2,092.5 | fits |
| `resnet/resnet50` | imagenet | 224 | 256 | 18,239 | 22,591 | 20 | 0.326 | 785.3 | completed, allocator garbage collection, no margin |
| `resnet/resnet50` | imagenet | 224 | 128 | 10,579 | 22,589 | 20 | 0.164 | 780.4 | fits |
| `resnet/resnet50` | imagenette | 224 | 128 | 10,577 | 22,589 | 20 | 0.166 | 768.9 | fits |
| `convnext_v1/tiny` | imagenet | 224 | 64 | 4,184 | 9,337 | 20 | 0.598 | 106.9 | fits |
| `convnext_v1/tiny` | imagenette | 224 | 64 | 4,162 | 9,336 | 20 | 0.056 | 1,141.6 | fits |
| `convnext_v2/atto` | imagenet | 224 | 64 | 1,238 | 5,269 | 20 | 0.034 | 1,899.2 | fits |
| `convnext_v2/atto` | imagenette | 224 | 64 | 1,232 | 5,270 | 20 | 0.030 | 2,125.0 | fits |
| `cliffordnet/nano` | imagenet | 224 | 128 | - | 17,657 | - | - | - | OOM, asks 147.6 GiB |
| `cliffordnet/nano` | imagenet | 224 | 64 | - | 17,591 | - | - | - | OOM, asks 55.8 GiB |
| `cliffordnet/nano` | imagenet | 224 | 32 | - | 9,367 | - | - | - | OOM, asks 32.2 GiB |
| `cliffordnet/nano` | imagenet | 224 | 16 | 18,391 | 22,575 | 20 | 0.260 | 61.5 | completed, allocator garbage collection, no margin |
| `cliffordnet/nano` | imagenet | 224 | 8 | 10,804 | 19,587 | 20 | 0.133 | 60.2 | fits |
| `cliffordnet/nano` | imagenette | 224 | 128 | - | 17,654 | - | - | - | OOM, asks 147.6 GiB |
| `cliffordnet/nano` | imagenette | 224 | 64 | - | 17,590 | - | - | - | OOM, asks 55.8 GiB |
| `cliffordnet/nano` | imagenette | 224 | 32 | - | 9,366 | - | - | - | OOM, asks 32.2 GiB |
| `cliffordnet/nano` | imagenette | 224 | 16 | 18,388 | 22,574 | 20 | 0.260 | 61.6 | completed, allocator garbage collection, no margin |
| `cliffordnet/nano` | imagenette | 224 | 8 | 10,869 | 19,586 | 20 | 0.134 | 59.6 | fits |
| `cliffordnet/nano` | imagenette | 128 | 64 | 18,758 | 22,577 | 20 | 0.373 | 171.5 | completed, allocator garbage collection, no margin |
| `cliffordnet/nano` | imagenette | 128 | 32 | 14,315 | 19,589 | 20 | 0.183 | 174.4 | fits |
| `cliffordnet/lite` | imagenet | 224 | 128 | - | 22,565 | - | - | - | OOM, asks 112.3 GiB |
| `cliffordnet/lite` | imagenet | 224 | 64 | - | 17,591 | - | - | - | OOM, asks 60.0 GiB |
| `cliffordnet/lite` | imagenet | 224 | 32 | - | 14,487 | - | - | - | OOM, asks 38.3 GiB |
| `cliffordnet/lite` | imagenet | 224 | 16 | - | 9,351 | - | - | - | OOM, asks 24.9 GiB |
| `cliffordnet/lite` | imagenet | 224 | 8 | 16,458 | 22,575 | 20 | 0.200 | 40.0 | fits |
| `cliffordnet/lite` | imagenette | 224 | 128 | - | 17,645 | - | - | - | OOM |
| `cliffordnet/lite` | imagenette | 224 | 64 | - | 22,559 | - | - | - | OOM, asks 60.0 GiB |
| `cliffordnet/lite` | imagenette | 224 | 32 | - | 14,487 | - | - | - | OOM, asks 38.3 GiB |
| `cliffordnet/lite` | imagenette | 224 | 16 | - | 7,815 | - | - | - | OOM, asks 24.9 GiB |
| `cliffordnet/lite` | imagenette | 224 | 8 | 16,456 | 22,575 | 20 | 0.201 | 39.8 | fits |
| `cliffordnet/lite` | imagenette | 128 | 64 | - | 9,351 | - | - | - | OOM, asks 29.9 GiB |
| `cliffordnet/lite` | imagenette | 128 | 32 | 19,897 | 22,577 | 20 | 0.278 | 114.9 | completed, allocator garbage collection, no margin |
| `cliffordnet/lite` | imagenette | 128 | 16 | 15,148 | 19,859 | 20 | 0.146 | 109.8 | fits |
| `cliffordnet/cn_64_5` | imagenette | 224 | 8 | - | 3,249 | - | - | - | OOM, asks 32.9 GiB |
| `cliffordnet/cn_64_5` | imagenette | 224 | 4 | - | 2,225 | - | - | - | OOM, asks 21.9 GiB |
| `cliffordnet/cn_64_5` | imagenette | 224 | 2 | 18,166 | 22,619 | 21 | 0.207 | 9.7 | fits |
| `cliffordnet/cn_64_5` | imagenette | 224 | 1 | 6,405 | 9,613 | 22 | 0.129 | 7.8 | fits |
| `cliffordnet_hier/hier_345` | imagenet | 224 | 128 | - | 19,695 | - | - | - | OOM, asks 70.8 GiB |
| `cliffordnet_hier/hier_345` | imagenet | 224 | 64 | - | 17,589 | - | - | - | OOM, asks 33.4 GiB |
| `cliffordnet_hier/hier_345` | imagenet | 224 | 32 | 18,647 | 22,589 | 20 | 0.282 | 113.6 | completed, allocator garbage collection, no margin |
| `cliffordnet_hier/hier_345` | imagenet | 224 | 16 | 11,582 | 21,653 | 20 | 0.140 | 114.7 | fits |
| `cliffordnet_hier/hier_345` | imagenette | 224 | 128 | - | 17,652 | - | - | - | OOM, asks 70.8 GiB |
| `cliffordnet_hier/hier_345` | imagenette | 224 | 64 | - | 17,591 | - | - | - | OOM, asks 26.8 GiB |
| `cliffordnet_hier/hier_345` | imagenette | 224 | 32 | 18,442 | 22,585 | 20 | 0.289 | 110.7 | completed, allocator garbage collection, no margin |
| `cliffordnet_hier/hier_345` | imagenette | 224 | 16 | 11,601 | 21,657 | 20 | 0.142 | 112.7 | fits |
<!-- memory:end -->

What the table settles, in the recipes:

* `vit/vit_pico`, `resnet/resnet18`, `convnext_v1/tiny` and `convnext_v2/atto` fit at their recipes' batches on both
  datasets (allocator peaks 1,232 to 5,326 MiB). Their recipes did not change.
* `cliffordnet/nano` at 224 px does not fit at batch 128, 64 or 32 (the 32 asks 32.2 GiB, the legacy docstring's 34.6 GB),
  completes at 16 with a garbage collection (no margin) and fits at **8** (allocator peak 10,869 MiB). `cliffordnet/lite`
  also needs **8** (peak 16,456 MiB). `cliffordnet_hier/hier_345` fits at **16** (peak 11,601 MiB; 32 completes with a
  garbage collection). So the `cliffordnet` recipe on ImageNet and Imagenette is batch 8, the `cliffordnet_hier` recipe
  is 16, and both were 128. The CIFAR recipes keep 128 (32 px).
* **The learning rate is not scaled with the batch.** `cliffordnet/train_cliffordnet.py` (deleted, plan 0cf2bb0d) had no batch rule (its learning rate
  is 1e-3 at batch 128 in the paper recipe and at batch 32 in its own README), so none is invented, and no run has
  checked that 1e-3 suits a batch of 8 or 16. (`resnet` is different: its Imagenette lr 0.05 is the linear rule of
  Goyal et al. 2017, as the rules above say.)
* **The image size stays the data's own 224.** The legacy README asks for `--image-size 128` on the isotropic variants,
  but in this API the data decides the size before the recipe is read, so a recipe cannot set it. The legacy README's
  form `--image-size 128 --batch-size 32` is `transform_args.image_size=128 batch_size=32` here, and it was measured: `cliffordnet/nano` fits at 32 there
  (peak 14,315 MiB, 174 images per second against 60 at 224 px), and `cliffordnet/lite` fits at 16. A parity run against the
  legacy trainer sets both keys itself.
* **The evaluation batch is a recipe key too.** The training batches above leave the passes AFTER `fit` at the module constant
  256 images, and 256 images of 224 px asked 18 GB of the same card: the gate's `cliffordnet/nano` trained and then died in the
  figures' `predict`. `analysis_args.eval_batch_size` is now the batch of those passes; the `cliffordnet` and
  `cliffordnet_hier` ImageNet and Imagenette recipes set it to the batch they train at (8 and 16). Measured with that run's
  weights, 512 images, allocator peak: 924 MiB at batch 8, 1,468 at 16, 2,555 at 32, 5,043 at 64, 17,775 at 256; the real
  reporting pass of that run (20,000 test images, figures, analyzer, final evaluation, load check) at batch 8 peaked at
  4,681.5 MiB. `cliffordnet` on CIFAR at 224 px is not reachable: `transform_args.image_size` is refused for in-memory data.
  Folder and csv data at 224 px are NOT covered: the overlay is keyed to the dataset names, so they resolve to the base recipe's
  batch of 128 and to 256 here. The review ran `cliffordnet/nano` at 256 on 224 px files: the allocator logged an out-of-memory
  request of 12.27 GiB for the figures and the run recovered and finished; no death was reproduced, so the answer is a warning at
  resolution (both keys named), not a changed default.

Not covered by a recipe, and measured: `resnet/resnet50` on ImageNet completes at the recipe's batch 256 but with a garbage
collection and the device at 22,591 MiB (no margin), and a bounded whole run of it (`data.max_samples=2560`, one epoch)
also reported to exit 0 with the evaluation batch left at 256 (the figures' `predict` alone peaks at 4,487 MiB); batch 128 fits (peak 10,579 MiB), with `optim_args.lr=0.05` by the same
linear rule. `cliffordnet/cn_64_5` does not fit at 8 or 4 on Imagenette and fits at 2 (peak 18,166 MiB); it was not run on
ImageNet (the tensors are the same but for the 1,000-way head). A recipe is per family and `per_variant` applies to every
dataset, so changing the batch for these two would change their CIFAR recipes; they are left, and
`tests/test_train/test_api/test_the_recipe_batches_are_the_measured_memory_fit.py` names them. The larger variants of the other families (`vit_tiny`
and up, `resnet101`, `convnext` above `tiny`) were not measured. A run of 20 steps is not a run of 200 epochs: nothing here
says the margin holds for the whole run. The table is pinned to `tests/test_train/test_api/memory_fit_evidence.json` by the
test, row by row.

**ImageNet on a spinning disk.** The ImageNet train images are on a hard disk (a 4 TB WD40EFAX, `ROTA=1`) on the development
machine. In the runs above the first read of files cost **96.3, 97.5 and 106.9 images per second** (`vit/vit_pico`,
`resnet/resnet18`, `convnext_v1/tiny`; cold random reads of single files measured 44 to 115), against about 1,150 images
per second of CPU decode, so the disk is the limit, not the GPU. One epoch is 1,271,167 images; that is 3.7 to 3.3 hours,
and a run of E epochs takes (validation not counted):

<!-- imagenet-time:begin -->
| Epochs | Days at 96.3 images per second | Days at 106.9 images per second |
|---|---|---|
| 50 | 7.6 | 6.9 |
| 100 | 15.3 | 13.8 |
| 200 | 30.6 | 27.5 |
<!-- imagenet-time:end -->

The one longer measurement on the whole train set (step 12 of plan 98b866fb, `resnet/resnet18`, batch 256, 150 steps through the API path,
12 minutes, with another process holding 11 GB of the card) read **52 images per second over steps 1 to 50 and 79 and 76 over steps 50 to 100
and 100 to 150**, so a steady rate near 77 images per second puts one epoch at 4.6 hours of training, and about 5 hours with its
evaluation, figures and analysis; at 77 images per second the table above is 9.6 days for 50 epochs and 19.1 for 100.

**One full ImageNet epoch, measured** (step 12 of plan 98b866fb, D-061, D-064, D-066): `python -m train image_classification
model=resnet/resnet18 data.dataset=imagenet epochs=1 optim_args.warmup_epochs=0 checkpoint_args.backup_every_steps=500 seed=42`
(the corrected recipe: `L2(wd/2)` on the kernels, no clip), the whole pool of 1,271,167 fit images, 4,965 steps at batch 256. The run
was killed by a logout at step 4,223 and continued with `resume_interrupted=true` from the copy taken after step 4,000, so its last 965
steps came from a fresh pass of the data (some images seen twice, some not at all); the reporting ran in a second resume. After the
epoch: selection split (10,000 held-out train images) `val_accuracy` **0.2597**, top-5 0.5008, `val_loss` 4.047; official
validation set (50,000 images, the test split) accuracy **0.2418**, top-5 **0.4803**, loss 4.130. The learning rate was a cosine
decay from 0.1 to 0.001 over the 4,965 steps with no warmup (`run.log`: `CosineDecay`, `decay_steps` 4965, `alpha` 0.01, 0 warmup
steps). The 0.0099 in `training_log.csv`'s `lr` column and in `results_summary.json`'s `lr_first_epoch` and `lr_last_epoch` is its
value at step 4,000, where the resumed pass started (the optimizer's step count was restored, not reset): those fields record the
rate at the first step of the segment that wrote them, not a constant rate. One epoch is a check that the path learns, not a point
on the 100-epoch curve.
Both passes shared the host with CPU test jobs and ran slower than the probe: 4.7 s per step (55 images per second) over the first
pass's 4,223 steps, 5.6 s per step (46 images per second) over the resumed 965 steps and the selection evaluation, about 6.7 hours of
training for the epoch; the 77 images per second above was measured with no such jobs.

So the 50-epoch ImageNet recipe (`vit`) takes about a week, and the 100-epoch ones (`resnet`, `convnext`) about two. A
killed epoch is lost: the run goes back to the start of the epoch it was in (`resume_interrupted=true` trains it again), and
at these rates an epoch is hours; `checkpoint_args.backup_every_steps` bounds the loss to that many batches (next section). A shorter trial is
`data.max_samples` (it caps the train pool and, since plan 98b866fb 7.2, NOT the test split; it does NOT cap the selection set, which is
`data.holdout_per_class` images per class, 10 by default, so 10,000 images of the 1,000 classes whatever the cap: the bounded
gate with `data.max_samples=20000` (run BEFORE 7.2, when the cap also cut the test split) trained on 20,000 images, selected on 10,000 and tested on 20,000 official validation images
(`fit_state.json` `data_counts`: `n_train` 20000, `n_select` 10000, `n_test` 20000); set `data.holdout_per_class` to shrink it).

**Backing up inside an epoch.** `checkpoint_args.backup_every_steps` set to N (an integer from 2 to one below the steps of an epoch;
`null`, the default, backs up at each epoch end only, as before) also writes the resume backup (`checkpoints/backup/`, the
previous copy kept beside it) after every N-th batch of an epoch, so a kill loses at most N batches of training instead of the
epoch. A value that is not below the steps of an epoch of the loaded data is refused (exit 2, before the model is built). What a
resume from such a copy is, measured with real `SIGKILL`s of a child process
(`tests/test_train/test_api/test_backup_every_steps.py`, which counts every batch each process ran):

* the epoch that was killed, after S batches in all and `done` of them taken by the last copy, continues on the weights, Adam
  moments, loss scale and optimizer step count of that copy and runs only the R = S - `done` batches the copy had not taken;
  the epochs after it run in full. The review reproduction: killed after 15 of 18 batches with a copy every 5, the resume ran
  3 + 18 = 21 batches (36 without the key), and the run executed 54 updates, the counter's 54 (69 without the key). The updates a
  run executes are always `epochs * steps_per_epoch` plus the batches each kill lost since the copy it resumed from (13 in the
  test's five-kill chain, 3 for a kill in the epoch-end write, 5 for a torn newest copy);
* the examples are the epoch's first `done` batches of the killed process and the first R batches of a **fresh** pass of the data:
  the iterator of a resumed run is new and its position is not stored (measured: a fresh process with the same seed starts at
  epoch 0's order). So in that one epoch some examples are seen twice and some not at all. With two independent orders the
  expected share of the epoch's examples seen twice is R(S - R)/S^2, and the share seen not at all is the same; it is at most 25% (R = S/2). Worked
  example, the `vit/vit_pico` ImageNet run at batch 128: after 7,200 of the 9,930 steps of an epoch the last copy is after step 7,000, the resume
  runs the 2,930 steps that copy had not taken (not 9,930), and 20.8% of that epoch's examples are seen twice and the same share not at all. Measured exactly in the test setup (a script over the test child's
  data, not kept in the repository: 72 examples, 18 steps of 4): copy after 15 steps, 10 of its 72 examples twice and 10 not at all (13.9%, the formula's 0.139); after 10 steps, 21 and 21
  (29.2%, the formula's 24.7%). Every other epoch sees every example once. `skip` is not used to fast-forward: on the real Imagenette
  pipeline `skip(200).take(20)` decoded 7,055 images (220 batches) and took 2.2 s, `take(20)` of a fresh pass decoded 664 and
  took 0.28 s (a one-off measurement, not kept in the repository);
* the optimizer's step count is not touched: it continues from the copy's `epoch * steps_per_epoch + done` and the run ends on exactly
  `epochs * steps_per_epoch`, and every step uses the learning rate the unkilled run used at that step (compared step by step in each of
  the test's 12 other runs). Under `mixed_float16` the counter is the loss-scale optimizer's inner one, which lags the batches by the steps skipped
  for non-finite gradients; the resume keeps that lag;
* that epoch's row in `training_log.csv`, `training_history.json`, TensorBoard and the dashboard is written once, by the resumed
  process, and its **train** metrics (loss, accuracy, ...), its `lr` (the rate of the first remaining step) and its `epoch_times`
  entry cover the R remaining batches only, while its validation metrics are the whole validation set's. A `metric_args.watch_metric` that is a train metric
  (not `val_*`) is therefore judged on R batches in that epoch; the summary's `notes` say so. The CSV, the sidecar and the best checkpoint
  hold finished epochs only before it; a kill inside the **first** epoch resumes too, from its first copy;
* a kill between the weights and the metadata of a copy, or a torn newest copy, is answered by the previous copy (N batches older): the
  pair is checked against the optimizer's step count before `fit`, and a resume that cannot verify a pair refuses it by name. A kill in
  the shortened epoch, just after its process began, in the write of its epoch-end copy, in the epoch after it, and as that epoch began,
  each resumes to the same 54 steps (`RAN` in the test);
* a resumed run is a valid run of the same recipe, not the unkilled run's trajectory: in the test setup (`vit/vit_pico`, 3 epochs of 18
  batches, a copy every 5) the final weights differ from the unkilled run's by 1.1% to 2.0% of their norm (1.34% for the review
  reproduction; max absolute difference 0.0031), against 70.6% for another seed, and Adam's moments differ by more than their own norm
  (they follow the data order). An unkilled run with the key set is weight for weight the run without it. The run with the key unset
  is unchanged.

Time, measured (`tests/test_train/test_api/backup_resume_evidence.json`, recomputed by the test). A resume saves the batches it does
not run and pays for the copies it writes. CPU, `vit/vit_pico`, 225 steps an epoch, 2 epochs, a copy every 75 batches, killed after 160
batches of epoch 1 (last copy after batch 150), real `SIGKILL`, two repetitions: with the key the resume ran 75 batches (`fit` 33.0 and 32.1 s,
the whole process 46.3 and 44.6 s) against 225 without it (57.1 and 57.4 s; 69.4 and 69.8 s): 24.7 s of `fit` saved, 43% of it, and the run
executed 460 updates against 610 for the 450 asked. GPU (RTX 4090, Imagenette, batch 64, 133 steps an epoch, 3 epochs, the recorded PID killed
when the trace showed the batches below, 399 updates asked): `resnet/resnet50` with a copy every 40 (last copy after batch 120) resumed with
13 + 133 = 146 batches against 266 without the key, `fit` took 76.8 s against 85.6 s (8.8 s saved) and the run executed 404 updates against 524;
`resnet/resnet18` with a copy every 30 (last copy after batch 90) resumed with 176 batches against 266 and `fit` took 38.7 s against 37.7 s (no
saving). A resnet18 epoch on this pipeline takes 8 s and a copy 0.8 s: the key's five extra copies cost about 4 s of the 5.6 s the 90 batches
saved, and a new process spends 20 to 50 s compiling in its first epoch whatever it trains (the two first-epoch times differ by 2.5 s the other
way), so that difference is inside the noise. The key pays where an epoch is long against a copy (ImageNet: hours of batches against the
seconds of the table below), not on a toy.

A save writes `latest.weights.h5` (the weights and the optimizer state) after copying the previous pair to `*.bkp`, so the disk
holds two files of the size below. Measured (CPU, no data, the ImageNet recipe's shapes and optimizers, the disk of `results/`
which is an SSD; the cost is the write into the page cache, nothing is flushed):

<!-- backup-cost:begin -->
| Model | Optimizer | Parameters | File, MB | Seconds per save |
|---|---|---|---|---|
| `vit/vit_pico` | adamw | 3,048,232 | 35.2 | 0.38 |
| `resnet/resnet18` | sgd | 11,699,112 | 89.4 | 0.67 |
| `resnet/resnet50` | sgd | 25,610,152 | 195.7 | 1.54 |
| `convnext_v1/tiny` | adamw | 33,233,992 | 380.9 | 2.61 |
| `convnext_v2/atto` | adamw | 4,516,640 | 52.1 | 0.66 |
| `cliffordnet/nano` | adamw | 1,552,616 | 18.2 | 0.39 |
| `cliffordnet_hier/hier_345` | adamw | 883,576 | 10.6 | 0.35 |
<!-- backup-cost:end -->

At `backup_every_steps=500`, `vit/vit_pico` at batch 128 (9,930 steps an epoch) takes 19 copies of 0.38 s inside an epoch (7.2 s)
and a kill loses at most 10.0 to 11.1 minutes of training; `resnet/resnet18` at batch 256 (4,965 steps) takes 9 copies of 0.67 s
(6.0 s) and loses at most 20.0 to 22.2 minutes (the restart itself (process start, data load, compilation) comes on top and is not
included). The epoch-end copy is written in either case. The numbers come from the rates
above and the table; `test_backup_every_steps.py` recomputes them.

The exact commands for a full 50-epoch and a full 100-epoch run, from the repo root with the project virtual environment.
**They were NOT run**, because each takes a week or more of the only working GPU; the test
`tests/test_train/test_api/test_the_help_and_the_commands_state_the_imagenet_cost.py` only checks that each line is a valid request
(every key exists, every value has its type), not that it trains.

<!-- imagenet-commands:begin -->
```bash
# NOT RUN. 50 epochs of the vit recipe on the full ImageNet: about a week.
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m train image_classification \
    out=results/imagenet_vit_pico_50ep model=vit/vit_pico data.dataset=imagenet epochs=50 \
    checkpoint_args.backup_every_steps=500

# NOT RUN. 100 epochs of the resnet recipe on the full ImageNet: about two weeks.
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m train image_classification \
    out=results/imagenet_resnet18_100ep model=resnet/resnet18 data.dataset=imagenet epochs=100 \
    checkpoint_args.backup_every_steps=500

# NOT RUN. After a kill, the same line with resume_interrupted=true continues it (the killed epoch runs only the batches the last copy had not taken).
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m train image_classification \
    out=results/imagenet_resnet18_100ep model=resnet/resnet18 data.dataset=imagenet epochs=100 \
    checkpoint_args.backup_every_steps=500 resume_interrupted=true
```
<!-- imagenet-commands:end -->

**Parity**: the API run and the legacy trainer were compared on `vit_pico` on CIFAR-10 (10 epochs, three
seeds each) and on `cliffordnet/nano` on Imagenette at batch 32 and 128 px (20 epochs, three seeds each); in both
the means differ by less than a tolerance measured from the legacy trainer's own run-to-run spread (on Imagenette the API
was lower on both statistics, by 0.0106 and 0.0088 against tolerances of 0.0137 and 0.0116, with a selection split of 946
images: "no difference larger than the machine's own repeat noise", not "equal"). **Parity does not cover the shipped
`cliffordnet` recipe**: batch 8 (16 for `cliffordnet_hier`) at 224 px with a learning rate of 1e-3 that is not scaled for
that batch (Memory fit, above), which nobody has trained to an accuracy, so whether it learns on Imagenette or ImageNet is
unknown. The other families' recipes are pinned by tests that build them, not by a run, **except the five below**. The legacy `train.<model>` scripts remain.

**Parity on CIFAR-10 for `convnext_v1`, `convnext_v2`, `cliffordnet` (`nano`) and `cliffordnet_hier` (`hier_345`), and on Oxford-IIIT Pet for
`convunext` (`tiny`), against the legacy trainers as corrected by plan 98b866fb** (step 10, D-050 to D-056, commit 197c16d5d, RTX 4090). The
protocol is `scratch_parity_classification/protocol.md` of that plan, sha256
`17593391dee83f658788dfbca84e1eb7d0c2b208a421a0fb325a13bb00d96ffc`, with addenda 1 to 5a (the Pet pair is addendum 5). Every arm of a family
ran 20 epochs (the first epoch of each CIFAR family projected 30 epochs above the protocol's 0.40 h per run; Pet ran 20 epochs and patience
20 on both arms, the parent plan's gate, so early stopping cannot fire), with the settings the protocol's checklist resolved through each
trainer's own parser: 45,000 images to fit and a 5,000-image selection split for CIFAR-10, 3,312 to fit and 368 selection for Pet. The
rule is the parent plan's D-005: legacy seeds 42, 43, 44 and 42 again, API seeds 42, 43, 44; the scalars are the best and the last epoch's
`val_accuracy` (`val_miou` for Pet) on the selection split; `T = max(range of the three legacy seeds, |L42 - L42r2|)` per scalar, written
before the family's first API run; PASS iff the means differ by at most `T` on both. Legacy seeds 42 and 43 are the fix steps' "after" runs,
because a CPU same-seed one-epoch fit at the parity commit gave exactly the weights it gave at each fix commit (102, 112, 190 and 208 arrays);
seed 44 and the repeat of 42 ran at the parity commit.

| family (20 epochs) | `T` best / last | mean legacy best / last | mean API best / last | API minus legacy | verdict |
|---|---|---|---|---|---|
| `convnext_v1/cifar10` | 0.0120 / 0.0162 | 0.8123 / 0.8107 | 0.8098 / 0.8093 | -0.0025 / -0.0015 | PASS |
| `convnext_v2/cifar10` | 0.0128 / 0.0116 | 0.8423 / 0.8417 | 0.8483 / 0.8477 | +0.0061 / +0.0059 | PASS |
| `cliffordnet/nano` | 0.0170 / 0.0156 | 0.8749 / 0.8734 | 0.8716 / 0.8714 | -0.0033 / -0.0020 | PASS |
| `cliffordnet_hier/hier_345` | 0.0074 / 0.0076 | 0.8815 / 0.8814 | 0.8819 / 0.8818 | +0.0004 / +0.0004 | PASS |
| `convunext/tiny`, Pet (`val_miou`) | 0.0102 / 0.0098 | 0.7072 / 0.7067 | 0.7041 / 0.7035 | -0.0031 / -0.0032 | PASS |

Read each PASS as "no difference larger than the legacy trainer's own spread over three seeds and one repeat", not as "equal": the CIFAR-10
selection split is 5,000 images (one image is 0.02 points), the Pet selection split 368, and `T` from three seeds is a noisy range (it was
0.007 to 0.017 here, never near the 0.03 at which the protocol refuses to judge). Test accuracy, reported and not in the rule, differs
between the arms' means by -0.0025, +0.0039, +0.0016 and -0.0024 (CIFAR-10, in the table's order) and by -0.0019 test mIoU on Pet. The
numbers are of the corrected legacy: the fixes of this plan moved the CIFAR-10 mean best `val_accuracy` of the legacy `convnext_v1` by about
-3.7 points (step 10b, the layer scale; both seeds) and of `cliffordnet_hier` by about -0.8 points (step 10d, the AutoAugment table; not
attributable by that plan's rule), so these means are not comparable with any run made before them. The earlier verdicts stand for the code they measured: `vit_pico` on CIFAR-10 is not on the path of any fix of this plan (it trains with
`cifar_light`, not the AutoAugment policy, and the API classification golden, a `vit_pico` fit on CPU, compares exactly with its baseline at
every fix commit, final weights included); `cliffordnet/nano` on Imagenette is not on the policy of the AutoAugment fix either (the
Imagenette recipe uses no augmentation preset) and the `StochasticDepth` fix leaves a `fit` exactly unchanged. The Pet pair replaces the
parent plan's PASS for `convunext`, which was a verdict on the old ConvNeXt V2 block. The segmentation families other than `convunext`,
the other classification families, and the shipped `cliffordnet` recipe on Imagenette have no parity run. The denoising families other than `bfconvunext/tiny` have none either, and that one is a MISS at 3 of 7 gated scalars (the `image_denoising` section above).
