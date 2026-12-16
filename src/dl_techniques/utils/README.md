# Utils Module

The `dl_techniques.utils` module provides shared utilities used across the library: tensor operations, geometry, masking, alignment, weight transfer, sequence length guards, temperature scaling, conformal prediction, and more.

## What it is for

This module consolidates common utilities that multiple components (layers, models, losses, metrics, datasets) depend on. It prevents code duplication by providing single implementations of: dimension helpers (`is_power_of_two`, `make_divisible`, `canonical_binary_input_shape`), numerically stable tensor ops (`l2_normalize`, `power_iteration`, `log_gamma`), weight transfer between architectures, sequence length validation for positional embeddings, post-hoc calibration (temperature scaling, conformal prediction), bounding box IoU (standard, GIoU, DIoU, CIoU), activation serialization, and matplotlib backend management.

## How it works

The module is organized as top-level utilities plus three subpackages:

```text
dl_techniques.utils
├── Core utilities (top-level)
│   ├── tensors.py          # Core tensor ops + dimension helpers
│   ├── keras_registration  # Package-qualified serialization with legacy alias
│   ├── logger.py           # Centralized logger
│   ├── constants.py        # Shared config key constants
│   ├── random.py           # Rayleigh distribution generator
│   ├── bounding_box.py     # IoU, GIoU, DIoU, CIoU, NMS
│   ├── corruption.py       # 10 image corruption types
│   ├── tokenizer.py        # TiktokenPreprocessor (BERT-compatible)
│   ├── deep_supervision.py # Auxiliary heads, weight scheduling
│   ├── drop_path.py        # Stochastic depth rate computation
│   ├── weight_transfer.py  # 4 weight loading functions
│   ├── sequence_length_guard.py  # Position limit enforcement
│   ├── conformal_classification.py  # Split-conformal prediction sets
│   ├── temperature_scaling.py  # Post-hoc temperature scaling
│   ├── yolo_decode.py      # YOLOv12 output decoder
│   ├── activation_serialization.py  # Activation (de)serialization
│   ├── matplotlib_backend.py # Single matplotlib import point
│   ├── camera_models.py    # Camera projection utilities
│   ├── clip_utils.py       # CLIP-related helpers
│   ├── conformal_denoiser_intervals.py  # Conformal intervals for denoisers
│   ├── ddpm_schedule.py    # DDPM noise schedule
│   ├── denoiser_provenance.py  # Denoiser training provenance
│   ├── dtype_policy.py     # Dtype policy helpers
│   ├── homography.py       # Homography matrix utilities
│   ├── keypoint_extraction.py  # Keypoint detection utilities
│   ├── keypoint_matching.py  # Keypoint matching utilities
│   ├── model_build.py      # Model building helpers
│   ├── model_graph.py      # Layer tree + dataflow graph of any model (for a viewer)
│   ├── multiplicative_miyasawa.py  # Miya-Sawa multiplicative regularizer
│   ├── random.py           # Random utilities
│   ├── sequence_ops.py     # Sequence operations
│   ├── validation.py       # Validation helpers
├── alignment/              # Platonic representation alignment
│   ├── alignment.py        # Core alignment logic, AlignmentLogger callback
│   ├── metrics.py          # Mutual KNN, CKA, SVCCA, etc.
│   ├── utils.py            # Feature extraction, normalization, pooling
├── masking/                # Masking strategy framework
│   ├── strategies.py       # Masking strategies (random, block, MLM, causal)
│   ├── factory.py          # Config-driven mask construction
├── geometry/               # Hyperbolic geometry
│   └── poincare_math.py    # Poincare ball model operations
```

## Files

### Top-level modules

- `tensors.py` - Core tensor operations: `gram_matrix`, `power_iteration`, `window_partition`/`window_reverse`, `l2_normalize` (overflow-safe), Gaussian kernels, `validate_orthonormality`. Dimension helpers: `is_power_of_two` (guards binary-tree layers), `make_divisible` (MobileNet channel rounding), `canonical_binary_input_shape` (binary elementwise layer shape contract), `is_single_shape` (shape vs list-of-shapes discriminator). Numerics: `log_gamma` (Lanczos approximation), `safe_divide`, `pairwise_squared_distance`, `resolve_training_factor`.

- `keras_registration.py` - `register_dl_technique(package, legacy_alias=True, legacy_packages=())`: registers classes under package-qualified key (`pkg>Class`) AND legacy `Custom>Class` alias for backward compatibility. Prevents bare-name collisions (raises `AliasCollisionError`). Used by every custom layer/model/loss/metric/regularizer/initializer/constraint in the library.

- `logger.py` - Centralized logger `logger = logging.getLogger("dl")` with format `%(asctime)s %(levelname)-4s %(filename)s:%(funcName)s:%(lineno)s] %(message)s`. All library code uses this; no bare `print()` statements.

- `constants.py` - Shared config key constants (e.g., `CONFIG_KEY_NUM_CLASSES`, `CONFIG_KEY_INCLUDE_TOP`, etc.) used across models, trainers, and APIs.

- `random.py` - `rayleigh(scale=1.0, size=None)`: Rayleigh distribution generator with statistical validation (mean=scale*sqrt(pi/2), mode=scale).

- `bounding_box.py` - `bbox_iou(box1, box2, xywh=False, GIoU=False, DIoU=False, CIoU=False, eps=1e-7)`: IoU variants for object detection. `bbox_nms(boxes, scores, iou_threshold=0.5, score_threshold=0.05, max_outputs=100, xywh=False)`: Non-Maximum Suppression.

- `corruption.py` - 10 image corruption types (gaussian_noise, shot_noise, impulse_noise, defocus_blur, glass_blur, motion_blur, zoom_blur, snow, frost, fog, brightness, contrast, elastic_transform, pixelate, jpeg_compression) with 5 severity levels. Backend-agnostic via `keras.ops`.

- `tokenizer.py` - `TiktokenPreprocessor`: BERT-compatible tokenization with special tokens ([CLS], [SEP], [PAD], [MASK]), attention masks, truncation/padding.

- `deep_supervision.py` - Helpers for auxiliary heads: `deep_supervision_outputs`, `deep_supervision_loss_weights`, `deep_supervision_weight_schedule`.
- `model_graph.py` - Draw any model, subclassed or not: `layer_tree_rows`/`layer_tree_as_dot`/`layer_tree_as_mermaid`/`layer_tree_as_figure` (the layer tree, always; the figure is matplotlib, so a PNG needs no graphviz), `functional_twin` (a functional view over the model's own layers, weights shared) and `write_model_graph` (the PNG, dot, a Mermaid Markdown, the twin's `.keras`, a graphviz PNG/SVG when `pydot` and `dot` are present, a traced `saved_model/`), which returns what it wrote and what failed instead of raising.

- `drop_path.py` - `linear_drop_path_rates(num_blocks, max_rate)`: computes per-block stochastic depth rates for transformer/ConvNeXt stacks. Actual layer is `StochasticDepth` in `layers/stochastic_depth.py`.

- `weight_transfer.py` - Four loaders:
  - `load_weights_from_checkpoint(target, ckpt_path, skip_prefixes, strict, allow_unloaded, vocab_change)`: layer-by-layer partial transfer between architectures. Matches by name; dict keeps one layer per name. Zero layers reports (doesn't raise).
  - `read_checkpoint_config(path)` / `vocab_change(path, vocab_size, layers, tables)`: reads `.keras` config.json for checkpoint-driven decisions.
  - `load_backbone_from_checkpoint(target, ckpt_path, head_prefixes, vocab_layers, tables, tops=(), allow_vocab_change=True)`: language models' `pretrained=<path>` load rule in one place.
  - `load_pretrained_checkpoint(model, weights_path, build_shape, skip_mismatch, head_pattern, ignore_config_keys)`: model's own `pretrained=<path>` load. Three checks before copying: architecture config equality (outside `ignore_config_keys`), layer shape matching (all trunk layers must load), head config equality (when head weights fit). Returns `TransferReport`.

- `sequence_length_guard.py` - Enforces position limits for models with learned position tables/precomputed RoPE. Guarded models: BERT, DistilBERT, FNet, ModernBERT, TreeTransformer, GPT2, TopoLM, WaveFieldLLM, Qwen3, Qwen3Next, Gemma3, Zamba2, HNet, BLT. Mamba/Mamba2 unguarded.
  - `SequenceLengthError(ValueError)`: raised by refusal.
  - `RecordedBuildShapeMixin`: listed FIRST in bases; `build_from_config` sets `_loading_recorded_build_shape` to warn+load instead of refuse+zero-weights on old over-long archives.
  - `refuse_static_sequence_length(model, seq_len, limit, message)`: raises `SequenceLengthError`; nulls cached step functions only if unbuilt.
  - `gate_dynamic_sequence_length(input_ids, limit, message, limit_name)`: for `None` sequence axis; adds zero term behind runtime assertion (XLA drops assertion; zero term fails compile).
  - `check_sequence_length(model, input_ids, limit, limit_name, message)`: one line in `call` after resolving `input_ids`.

- `conformal_classification.py` - Split-conformal prediction sets (Adaptive Prediction Sets): `calibrate_aps`, `predict_sets`, `evaluate_sets` (coverage, set size, empty rate, class-conditional coverage), `repeated_split_coverage`. Takes logits. `randomized=False` (`u=1`) matches in-graph `layers/statistics/conformal/prediction_set.py`.

- `temperature_scaling.py` - Post-hoc temperature scaling: `fit_temperature(logits, labels, iters=100) -> float` fits `T>0` minimizing NLL of `softmax(logits/T)` (golden-section on `log(1/T)` over `[-5,5]`, NLL in max-shifted float64). Fit on VALIDATION data; divide logits by `T` at inference. Refuses one-hot/soft labels, length mismatch, out-of-range labels, non-finite logits, <2 classes, empty set, non-positive `iters`.

- `yolo_decode.py` - YOLOv12 output decoder: anchors-free decoding to boxes + scores.

- `activation_serialization.py` - Canonical `activation` (de)serialization:
  - `serialize_activation(activation)`: Layer → `keras.saving.serialize_keras_object`; callable → `keras.activations.serialize`; bare string/None/factory key ('mish', 'sparsemax') → pass through unchanged (mandatory: `keras.activations.serialize` raises on bare string).
  - `deserialize_activation(activation, custom_objects=None, allow_layer=True)`: inverts above. Dict → `keras.saving.deserialize_keras_object`; else unchanged. `allow_layer=False` rejects Layer activations (weights in `call` break `.keras` loading).
  - Call-site rule: `serialize_activation` in `get_config()`, `deserialize_activation` in `__init__` on value's way to stored attr, NEVER in `from_config`.

- `matplotlib_backend.py` - `import_pyplot()`: single matplotlib import point. Setdefault semantics: non-empty `MPLBACKEND` respected; unset → selects `Agg` via `matplotlib.use` AND env var (subprocesses inherit). All 5 matplotlib-using callbacks in `callbacks/` go through it. Rule: inside `dl_techniques/callbacks/`, never import `matplotlib.pyplot` directly.

### Subpackages

- `alignment/` - Platonic Representation Hypothesis (Huh et al., ICML 2024) metrics:
  - `alignment.py`: `Alignment` class (metrics: mutual_knn, cycle_knn, lcs_knn, cka, unbiased_cka, cknna, svcca, edit_distance_knn), `AlignmentLogger` callback.
  - `metrics.py`: `AlignmentMetrics` static methods for each metric, `remove_outliers`.
  - `utils.py`: `prepare_features`, `compute_score`, `compute_alignment_matrix`, `normalize_features`, `extract_layer_features`, `save_features`/`load_features`, `pool_features`, `batch_generator`.

- `masking/` - Config-driven masking framework:
  - `strategies.py`: `apply_mlm_masking`, random/block/causal/banded masking strategies.
  - `factory.py`: `MaskType` enum, `MaskConfig` dataclass, `MaskFactory` with `create_mask`, `create_causal_attend_mask`, `create_banded_attend_mask`, `combine_masks`, `visualize_mask`, `get_mask_info`.

- `geometry/` - Hyperbolic geometry:
  - `poincare_math.py`: Poincare ball model operations (distance, exp/log map, parallel transport, Möbius addition, gyration).

## How to use it

Dimension helpers:
```python
from dl_techniques.utils import is_power_of_two, make_divisible, canonical_binary_input_shape

assert is_power_of_two(512)  # True
assert not is_power_of_two(0)  # False, guards zero-width dim

channels = make_divisible(128 * 1.2, divisor=8)  # 152 (MobileNet rounding)

shape = canonical_binary_input_shape([(None, 32, 32, 3), (None, 32, 32, 3)])  # (None, 32, 32, 3)
```

Numerically stable L2 normalize:
```python
from dl_techniques.utils import l2_normalize

x = keras.random.normal((32, 128)) * 1e20  # Large scale
normalized = l2_normalize(x, axis=-1)  # Unit norm, no overflow
```

Weight transfer:
```python
from dl_techniques.utils import load_pretrained_checkpoint

report = load_pretrained_checkpoint(
    model, "pretrained.keras", build_shape=(224, 224, 3)
)
print(f"Loaded {report.layers_loaded} layers, {report.layers_fresh} fresh")
```

Temperature scaling:
```python
from dl_techniques.utils import fit_temperature

T = fit_temperature(val_logits, val_labels)  # Validation data only
calibrated_probs = keras.ops.softmax(test_logits / T)
```

Conformal prediction:
```python
from dl_techniques.utils import calibrate_aps, predict_sets, evaluate_sets

calibration = calibrate_aps(cal_logits, cal_labels, alpha=0.1)
pred_sets = predict_sets(test_logits, calibration)
metrics = evaluate_sets(pred_sets, test_labels)
print(f"Coverage: {metrics['coverage']:.3f}, Avg size: {metrics['avg_set_size']:.1f}")
```

Bounding box IoU:
```python
from dl_techniques.utils import bbox_iou, bbox_nms

iou = bbox_iou(boxes1, boxes2, xywh=True, CIoU=True)
selected_boxes, selected_scores, selected_indices = bbox_nms(boxes, scores)
```

Activation serialization:
```python
from dl_techniques.utils import serialize_activation, deserialize_activation

class MyLayer(keras.layers.Layer):
    def __init__(self, activation='relu', **kwargs):
        super().__init__(**kwargs)
        self.activation = deserialize_activation(activation)  # In __init__

    def get_config(self):
        config = super().get_config()
        config['activation'] = serialize_activation(self.activation)
        return config
```

Matplotlib backend:
```python
from dl_techniques.utils import import_pyplot

plt = import_pyplot()  # Respects MPLBACKEND, defaults to Agg
fig, ax = plt.subplots()
```

Alignment metrics:
```python
from dl_techniques.utils.alignment import Alignment

scorer = Alignment(metric="cka", topk=10)
score, indices = scorer.compute_pairwise_alignment(features_a, features_b)
```

Masking:
```python
from dl_techniques.utils.masking import MaskFactory, MaskType, MaskConfig

factory = MaskFactory()
mask = factory.create_mask(MaskConfig(type=MaskType.BLOCK, block_size=16, ratio=0.75))
```

Poincare geometry:
```python
from dl_techniques.utils.geometry import poincare_distance, poincare_exp_map

dist = poincare_distance(x, y, curvature=1.0)
```

## Things to know

- `__init__.py` is empty - import from submodules directly.
- `keras_registration.register_dl_technique` is used by ALL custom Keras objects in the library. The `package` string is the defining module's dotted path with `models/` family directories and subfamily containers stripped (they are filing decisions, not namespaces).
- `l2_normalize` is the overflow-safe L2 normalization - prefer over inline `x / sqrt(sum(x**2) + eps)`. See `tensors.py` docstring for measured error bounds.
- `canonical_binary_input_shape` must be imported by bare name for `ast.Name` test assertions in logic operators.
- `weight_transfer.py` has 4 distinct loaders - do not interchange them. `load_pretrained_checkpoint` is for same-architecture loads; `load_weights_from_checkpoint` for cross-architecture.
- Sequence length guard: `RecordedBuildShapeMixin` must be FIRST base class. `gate_dynamic_sequence_length` zero term is load-bearing for XLA compile failure.
- Temperature scaling: fit on VALIDATION data only. Perfectly separable sets hit boundary; warning logged.
- Conformal prediction: coverage is marginal; needs model not chosen on calibration data.
- `activation_serialization`: `deserialize_activation` in `__init__`, `serialize_activation` in `get_config()`, NEVER in `from_config`.
- `matplotlib_backend`: rule applies only to `callbacks/`; 21 other files outside scope import matplotlib directly.
- Tests in `tests/test_utils/`.