# yolo12 - YOLOv12 detection training and the multi-task trainer

YOLOv12 (`dl_techniques.models.vision.yolo12`; model README `src/dl_techniques/models/vision/yolo12/README.md`) is an anchor-free detector with a multi-task head. This directory has two parts. COCO
detection is trained by the `object_detection` task of `python -m train` (`src/train/api/tasks/object_detection.py`) from the run config `src/train/configs/object_detection/yolo12_coco.yaml`.
The COCO script that lived here was deleted, and the first half of this README maps its flags to the keys of the task. The multi-task trainer `train_multitask.py` (detection, segmentation and classification on the
SUT dataset) is retained unchanged and is run by file path; the second half says how. The keys of the task are `python -m train object_detection`; the reference is `src/train/README.md`, "Object detection".

## COCO detection: the command

```bash
# The config: yolo12/s on COCO at 320 px, 60 epochs at batch 64, a new directory under results/
MPLBACKEND=Agg .venv/bin/python -m train object_detection config=src/train/configs/object_detection/yolo12_coco.yaml

# The nano scale, a named run
MPLBACKEND=Agg .venv/bin/python -m train object_detection config=src/train/configs/object_detection/yolo12_coco.yaml model=yolo12/n out=results/det_n
```

The config sets `out: auto`, `model: yolo12/s` and `data.dataset: coco`; every other value is the recipe's (`src/train/api/detection_models.py`). A detection run can start from an earlier one with `init=<its run directory>`. A run reads a cache of the COCO 2017 tree at one square size
and **never builds it**: with no cache for the request it exits 2 before the claim and says what to do (`train.common.detection_data.build_cache`). The cache, the 20,000 fit images and the 500 selection
images are described in `src/train/README.md`. The run is judged on `val_map50` of the selection split against a floor, and the 5,000 images of val2017 are scored once after training.

## COCO detection: keys that replace the old flags

| Old flag (default) | New key | Status |
|---|---|---|
| `--scale` (`s`) | `model=yolo12/n` or `yolo12/s` | same value for `s`; `m`, `l` and `x` are refused (memory not measured) |
| `--img-size` (`640`) | `transform_args.image_size` | renamed; the recipe's 320, a multiple of 32; a cache is built for one size |
| `--detection-classes`, `--segmentation-classes` (`80`) | none | not keys: 80 COCO classes, and the model has its detection head only |
| `--epochs` (`50`), `--seed` (`42`) | `epochs` (recipe 60), `seed` | the recipe's epochs differ on purpose |
| `--batch-size` (`16`), `--learning-rate` (`1e-4`), `--weight-decay` (`1e-4`), `--optimizer` (`adamw`) | `batch_size`, `optim_args.lr`, `optim_args.weight_decay`, `optim_args.optimizer` | the recipe fixes 64, 0.002, 1e-4 and adamw; a different value is refused, naming the recipe's |
| `--patience` (`10`) | `checkpoint_args.early_stopping_patience` | renamed; the recipe's 70 |
| `--cache-dir`, `--limit-train-samples` | `data.cache_dir`, `data.max_train_images` | renamed; a count needs a cache built for it |
| `--max-boxes`, `--shuffle-buffer`, `--run-eagerly`, `--weights-name`, `--confidence-threshold` | none | not offered: the cache and the input pipeline fix them, `jit_compile` is off, the run writes `best_model.keras` and `final_model.keras` |
| `--no-visualizations`, `--visualization-freq`, `--viz-samples` | `analysis_args.figures` | on or off; the cadence is the task's |
| `--save-dir` | `out` | a path, or `auto`; a name that already holds a run is refused |
| `--gpu` | `devices`, or `CUDA_VISIBLE_DEVICES` | the shell export is the supported control |

## COCO detection: not carried over

- **Scales `m`, `l`, `x`** and the **segmentation head**: the task trains detection only, so a run returns one tensor of raw box and class logits.
- **Mosaic, letterbox and multi-scale** training: the one augmentation is a stateless horizontal flip.
- **A weight EMA** and **mixed precision**: the recipe has neither; `precision` other than `float32` is refused. `debug_args.smoke` and `analysis_args.conformal_alpha` are refused too.
- The nine differences from the old script, each with its reason, are `DIFFERENCES` in `src/train/api/detection_models.py`.

Results: the shared run directory (`config.json`, `run.log`, `training_log.csv` with `val_map50` and `val_map5095`, `results_summary.json`, `task.json`, `best_model.keras`, `final_model.keras`,
`visualizations/epoch_NNN_detections.png`; `src/train/README.md`, "The run directory"). The gate numbers are under "Measured: the detection gate": `yolo12/n` from scratch, 30 epochs at 320 px, reached a best selection `val_map50` of 0.0411, a weak detector that met its bar.

## The retained multi-task trainer

`train_multitask.py` trains `YOLOv12MultiTask` on the SUT dataset (`dl_techniques.datasets.sut`) with any of the heads `detection`, `segmentation` and `classification` at once. It is not a task of the front door
and has no run config; it is run by file path:

```bash
MPLBACKEND=Agg .venv/bin/python src/train/models/yolo12/train_multitask.py --data-dir <the SUT directory> --scale n --epochs 100 --batch-size 16
```

Its flags: `--data-dir` (required), `--tasks` (default all three), `--scale` (`n`), `--patch-size` (256), `--epochs` (100), `--batch-size` (16), `--learning-rate` (0.001), `--weight-decay` (1e-4),
`--optimizer` (`adamw`), `--patience` (20), `--detection-weight`, `--segmentation-weight`, `--classification-weight` (1.0 each), `--disable-visualizations`, `--visualization-freq` (1), `--no-evaluate`,
`--run-eagerly`, `--output-dir` (`results`) and `--seed` (42). A run writes `yolov12_multitask_<scale>_<tasks>_<timestamp>/` under `--output-dir`, holding `best_model.keras`, `training_log.csv`,
`training_config.json`, `training_summary.txt`, `models/final_model.keras`, `visualizations/` and `epoch_visualizations/`. `--gpu` does not exist: choose the device with `CUDA_VISIBLE_DEVICES`.
