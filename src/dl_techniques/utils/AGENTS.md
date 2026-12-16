# Utils Package

Path: `src/dl_techniques/utils`
Purpose: Shared utilities across the library - tensor ops, geometry, masking, alignment, weight transfer, sequence guards, calibration, and more.

## Scope

This package contains 25 top-level modules plus 3 subpackages (`alignment/`, `masking/`, `geometry/`). It covers:

- **Tensor operations**: `gram_matrix`, `power_iteration`, `window_partition/reverse`, `l2_normalize` (overflow-safe), Gaussian kernels, `validate_orthonormality`, `log_gamma` (Lanczos), `pairwise_squared_distance`, `resolve_training_factor`
- **Dimension helpers**: `is_power_of_two`, `make_divisible`, `canonical_binary_input_shape`, `is_single_shape`
- **Serialization**: `keras_registration.register_dl_technique` (package-qualified + legacy alias), `activation_serialization`
- **Weight transfer**: 4 loaders (`load_weights_from_checkpoint`, `read_checkpoint_config`, `load_backbone_from_checkpoint`, `load_pretrained_checkpoint`)
- **Sequence length guards**: `SequenceLengthError`, `RecordedBuildShapeMixin`, `refuse_static_sequence_length`, `gate_dynamic_sequence_length`, `check_sequence_length` (13 guarded models)
- **Calibration**: `temperature_scaling.fit_temperature`, `conformal_classification` (split-conformal APS)
- **Bounding boxes**: `bbox_iou` (IoU/GIoU/DIoU/CIoU), `bbox_nms`
- **Corruptions**: 10 image corruption types with 5 severity levels
- **Tokenization**: `TiktokenPreprocessor` (BERT-compatible)
- **Deep supervision**: auxiliary head helpers
- **Drop path**: `linear_drop_path_rates`
- **Logging**: centralized `logger`
- **Constants**: shared config keys
- **Activation serialization**: `serialize_activation`/`deserialize_activation`
- **Matplotlib backend**: `import_pyplot` (single import point for callbacks)
- **Subpackages**: alignment (Platonic metrics), masking (config-driven), geometry (Poincare hyperbolic)

What is NOT here: model architectures (`models/`), losses (`losses/`), metrics (`metrics/`), layers (`layers/`), datasets (`datasets/`), training scripts (`train/`).

## Architecture

```mermaid
flowchart TD
    subgraph Core[Core Utilities]
        direction TB
        TEN[tensors.py]
        KER[keras_registration.py]
        LOG[logger.py]
        CON[constants.py]
        RAN[random.py]
        BB[bbox.py]
        COR[corruption.py]
        TOK[tokenizer.py]
        DS[deep_supervision.py]
        DP[drop_path.py]
        WT[weight_transfer.py]
        SLG[sequence_length_guard.py]
        CC[conformal_classification.py]
        TS[temperature_scaling.py]
        YD[yolo_decode.py]
        AS[activation_serialization.py]
        MB[matplotlib_backend.py]
        OTH[other modules]
    end

    subgraph Align[alignment/]
        direction TB
        AL[alignment.py: Alignment, AlignmentLogger]
        AM[metrics.py: AlignmentMetrics]
        AU[utils.py: feature helpers]
    end

    subgraph Mask[masking/]
        direction TB
        MS[strategies.py]
        MF[factory.py: MaskFactory, MaskConfig]
    end

    subgraph Geom[geometry/]
        direction TB
        PM[poincare_math.py]
    end

    Models[models/] --> Core
    Layers[layers/] --> Core
    Losses[losses/] --> Core
    Metrics[metrics/] --> Core
    Datasets[datasets/] --> Core
    Train[train/] --> Core
```

**Serialization contract**: Every custom Keras object uses `@register_dl_technique("dl_techniques.<module.path>")` from `keras_registration.py`. The `package` string is the defining module's dotted path with `models/` family directories (`vision`, `language`, etc.) and subfamily containers (`image_restoration`, `keypoints`, `super_resolution`, `sam`) stripped - they are filing decisions, not namespaces. Legacy `Custom>ClassName` alias bound automatically for backward compatibility. `AliasCollisionError` raised if two classes share bare name (fix: rename narrower class with package prefix).

**Backend compliance**: Use `keras.ops` (never raw `tf.*`) except where explicitly documented (`tensors.py` uses `tf` for `reshape_to_2d`/`gram_matrix`/`power_iteration` - legacy; `bounding_box.py` uses `keras.ops`). New files use `import keras` and qualify at call site.

**Sequence length guard contract**: 13 models guarded (BERT, DistilBERT, FNet, ModernBERT, TreeTransformer, GPT2, TopoLM, WaveFieldLLM, Qwen3, Qwen3Next, Gemma3, Zamba2, HNet, BLT). `RecordedBuildShapeMixin` must be FIRST base class. `check_sequence_length` in `call` after resolving `input_ids`; `refuse_static_sequence_length` in `build` BEFORE any variable exists. `gate_dynamic_sequence_length` zero term is load-bearing for XLA compile failure.

## Key files

### Top-level
| File | Role | Notes |
| --- | --- | --- |
| `tensors.py` | Core tensor ops + dimension helpers | `is_power_of_two`, `make_divisible`, `canonical_binary_input_shape`, `is_single_shape`, `gram_matrix`, `power_iteration`, `window_partition/reverse`, `l2_normalize`, `log_gamma`, `pairwise_squared_distance`, `resolve_training_factor` |
| `keras_registration.py` | `register_dl_technique` decorator | Package-qualified key + legacy `Custom>` alias; `AliasCollisionError` on bare-name collision |
| `logger.py` | Centralized logger | `logger = logging.getLogger("dl")`; format includes file:func:line |
| `constants.py` | Shared config key constants | `CONFIG_KEY_NUM_CLASSES`, `CONFIG_KEY_INCLUDE_TOP`, etc. |
| `bounding_box.py` | IoU variants + NMS | `bbox_iou` (IoU/GIoU/DIoU/CIoU), `bbox_nms` |
| `corruption.py` | 10 image corruption types | 5 severity levels; backend-agnostic via `keras.ops` |
| `tokenizer.py` | `TiktokenPreprocessor` | BERT-compatible: special tokens, attention masks, truncation/padding |
| `deep_supervision.py` | Auxiliary head helpers | `deep_supervision_outputs`, `deep_supervision_loss_weights`, `deep_supervision_weight_schedule` |
| `model_graph.py` | Draw a model a viewer can open | A subclassed `keras.Model` has no graph network until `call` is traced, so a viewer reading the file (Netron) shows one block and `keras.utils.plot_model` refuses it. Two levels: the LAYER TREE (`layer_tree_rows`, `layer_tree_as_dot`, `layer_tree_as_mermaid`, always available, no dependency) and the DATAFLOW graph (`functional_twin`: a functional `keras.Model` over the model's OWN layers, weights shared; `sample_from_model` derives a zeros sample from `model.inputs` or, for a subclassed model, from its single `_build_shapes_dict` entry, a tripwire on a Keras private like `train.common.seed`'s). `write_model_graph` writes `model_graph.png` (the tree drawn with matplotlib, so a picture needs NO graphviz), `model_graph.dot`, `model_graph.md` (a Mermaid block, which GitHub renders with nothing installed), `model_graph.keras` (the twin, the file a graph viewer reads) and, when possible, `model_graph_graphviz.png`/`.svg` (needs `pydot` + the graphviz `dot` binary) and `saved_model/` (the traced TF graph; refused for a model holding a lazily-created resource, e.g. a VAE sampling layer's seed generator, measured), returning `{written, failed, traced, layers, params}` and never raising for one artifact. Every trainer gets it through `train.common.create_callbacks`. |
| `drop_path.py` | Stochastic depth rates | `linear_drop_path_rates(num_blocks, max_rate)` |
| `weight_transfer.py` | 4 weight loading functions | See detailed table below |
| `sequence_length_guard.py` | Position limit enforcement | 13 guarded models; `RecordedBuildShapeMixin` FIRST base |
| `conformal_classification.py` | Split-conformal APS | `calibrate_aps`, `predict_sets`, `evaluate_sets`, `repeated_split_coverage` |
| `temperature_scaling.py` | Post-hoc temperature scaling | `fit_temperature(logits, labels, iters=100)`; golden-section on `log(1/T)` |
| `yolo_decode.py` | YOLOv12 decoder | Anchors-free decoding to boxes + scores |
| `activation_serialization.py` | Activation (de)serialization | `serialize_activation`/`deserialize_activation`; bare strings pass through |
| `matplotlib_backend.py` | Single matplotlib import | `import_pyplot()`: setdefault `Agg`, respects `MPLBACKEND`; callbacks/ only |

### Subpackages
| Subpackage | Files | Purpose |
| --- | --- | --- |
| `alignment/` | `alignment.py`, `metrics.py`, `utils.py` | Platonic Representation Hypothesis metrics: mutual_knn, CKA, SVCCA, etc.; `AlignmentLogger` callback |
| `masking/` | `strategies.py`, `factory.py` | Config-driven masking: `MaskType`, `MaskConfig`, `MaskFactory`, `apply_mlm_masking` |
| `geometry/` | `poincare_math.py` | Poincare ball: distance, exp/log map, parallel transport, Möbius addition, gyration |

## Weight transfer loaders (from `weight_transfer.py`)

| Function | Purpose | Key behavior |
| --- | --- | --- |
| `load_weights_from_checkpoint(target, ckpt_path, skip_prefixes, strict, allow_unloaded, vocab_change)` | Cross-architecture partial transfer | Matches by NAME; dict keeps one layer per name; duplicate names raise; zero layers reports (not raises); `allow_unloaded` makes complete-or-raise; `vocab_change` transfers vocab layers var-by-var |
| `read_checkpoint_config(path)` | Read `.keras` config.json | For checkpoint-driven decisions (vocab_size, arch_config) |
| `vocab_change(path, vocab_size, layers, tables)` | Build `VocabChange` from config | `tables` = variable-path suffixes of token table + untied output |
| `load_backbone_from_checkpoint(target, ckpt_path, head_prefixes, vocab_layers, tables, tops=(), allow_vocab_change=True)` | Language models' `pretrained=<path>` rule | Single place for all LM classes; built on two above |
| `load_pretrained_checkpoint(model, weights_path, build_shape, skip_mismatch, head_pattern, ignore_config_keys)` | Same-architecture load | 3 checks: config equality (outside ignore_keys), layer shapes (all trunk must load), head config equality (when head weights fit); returns `TransferReport` |

## Public interface

**Top-level** (import from `dl_techniques.utils`):
- `is_power_of_two`, `make_divisible`, `canonical_binary_input_shape`, `is_single_shape` from `tensors`
- `gram_matrix`, `power_iteration`, `window_partition`, `window_reverse`, `l2_normalize`, `validate_orthonormality`, `log_gamma`, `safe_divide`, `pairwise_squared_distance`, `resolve_training_factor` from `tensors`
- `register_dl_technique`, `AliasCollisionError`, `LEGACY_ALIAS_PREFIX` from `keras_registration`
- `logger` from `logger`
- `CONFIG_KEY_*` from `constants`
- `rayleigh` from `random`
- `bbox_iou`, `bbox_nms` from `bounding_box`
- `corrupt_image` (and 10 specific corruptions) from `corruption`
- `TiktokenPreprocessor` from `tokenizer`
- `deep_supervision_outputs`, `deep_supervision_loss_weights`, `deep_supervision_weight_schedule` from `deep_supervision`
- `layer_tree_rows`, `layer_tree_as_dot`, `layer_tree_as_mermaid`, `layer_tree_as_figure`, `is_graph_network`, `functional_twin`, `sample_from_model`, `write_model_graph`, `ModelGraphError` from `model_graph`
- `linear_drop_path_rates` from `drop_path`
- `load_weights_from_checkpoint`, `read_checkpoint_config`, `vocab_change`, `load_backbone_from_checkpoint`, `load_pretrained_checkpoint`, `pretrained_path_or_raise`, `refuse_pretrained`, `load_weights_or_raise`, `plain_head_config_overrides`, `coerce_include_top`, `validate_rates`, `refuse_input_shape`, `require_channel_count` from `weight_transfer` / `model_build`
- `SequenceLengthError`, `RecordedBuildShapeMixin`, `drop_cached_step_functions`, `refuse_static_sequence_length`, `gate_dynamic_sequence_length`, `check_sequence_length` from `sequence_length_guard`
- `calibrate_aps`, `predict_sets`, `evaluate_sets`, `repeated_split_coverage` from `conformal_classification`
- `fit_temperature` from `temperature_scaling`
- `yolo_decode` from `yolo_decode`
- `serialize_activation`, `deserialize_activation` from `activation_serialization`
- `import_pyplot` from `matplotlib_backend`

**Subpackages** (import from module):
- `alignment`: `Alignment`, `AlignmentLogger`, `AlignmentMetrics`, `remove_outliers`, `prepare_features`, `compute_score`, `compute_alignment_matrix`, `normalize_features`, `extract_layer_features`, `save_features`, `load_features`, `pool_features`, `create_feature_filename`, `create_alignment_filename`, `compute_statistics`, `batch_generator`
- `masking`: `MaskType`, `MaskConfig`, `MaskFactory`, `create_mask`, `create_causal_attend_mask`, `create_banded_attend_mask`, `combine_masks`, `visualize_mask`, `get_mask_info`, `apply_mlm_masking`
- `geometry`: `poincare_distance`, `poincare_exp_map`, `poincare_log_map`, `poincare_parallel_transport`, `poincare_mobius_add`, `poincare_gyration`, `poincare_matrix_multiplication`

## Data shapes

| Function | Input | Output | Notes |
| --- | --- | --- | --- |
| `l2_normalize(x, axis=-1)` | any | same shape | Unit norm along axis; zeros where input norm=0 |
| `power_iteration(matrix, iterations=10)` | 2D tensor | scalar | Spectral norm (largest singular value) |
| `window_partition(x, window_size)` | (B, H, W, C) | (B*num_windows, ws, ws, C) | Non-overlapping windows |
| `window_reverse(windows, window_size, H, W)` | (B*num_windows, ws, ws, C) | (B, H, W, C) | Inverse of partition |
| `bbox_iou(box1, box2)` | (..., 4) each | (...) | xywh or xyxy; GIoU/DIoU/CIoU flags |
| `bbox_nms(boxes, scores)` | (N, 4), (N,) | (M, 4), (M,), (M,) | M ≤ max_outputs |
| `fit_temperature(logits, labels)` | (N, C), (N,) int | float | T > 0; validation data only |
| `calibrate_aps(logits, labels, alpha)` | (N, C), (N,) int | dict | Returns calibration object for `predict_sets` |
| `predict_sets(logits, calibration)` | (N, C), dict | list[set] | Prediction sets per sample |
| `check_sequence_length(model, input_ids, limit, ...)` | model, (..., L), int | input_ids | Raises `SequenceLengthError` if L > limit |
| `poincare_distance(x, y, c)` | (..., D), (..., D), float | (...) | Hyperbolic distance in Poincare ball |

## Invariants and constraints

1. **`__init__.py` is empty** - import from submodules directly. Do not add re-exports.

2. **`register_dl_technique` is the ONLY registration path** - every custom Layer, Model, Loss, Metric, Regularizer, Initializer, Constraint uses it. `package` = defining module dotted path with `models/` family dirs and subfamily containers stripped. Legacy `Custom>ClassName` alias bound automatically. Bare-name collision raises `AliasCollisionError` (fix: rename narrower class with package prefix).

3. **`l2_normalize` is the overflow-safe L2 normalization** - prefer over inline `x / sqrt(sum(x**2) + eps)`. Measured error: naive 0.95 at 1e-8 and 1e20 vs this function 1e-7 across 1e-33 to 1e38. Does not rescue subnormal (<1e-33) or inf/NaN input. Zero rows return zeros via divisor substitution (peak=0 → divisor=1). No trailing `ops.where` (mutation testing proved it dead code).

4. **`canonical_binary_input_shape` must be imported by bare name** - `ast.Name` test assertions in `layers/logic/{logic,arithmetic}_operators.py` require bare import. Do not change to qualified call.

5. **Weight transfer: 4 loaders are NOT interchangeable**:
   - `load_pretrained_checkpoint` = same-architecture (3 checks: config, layer shapes, head config)
   - `load_weights_from_checkpoint` = cross-architecture (by name, reports zero layers)
   - `load_backbone_from_checkpoint` = language models' `pretrained=<path>` rule
   - `load_weights_or_raise` = whole-file restore into same architecture, raises on zero variables changed

6. **Sequence length guard: `RecordedBuildShapeMixin` must be FIRST base class** - `build_from_config` sets `_loading_recorded_build_shape` on model and `TextDecoder`/`PositionalEmbedding` layers. Without it, old over-long archives load with zero weights. BLT has its own `build_from_config` with same effect.

7. **`gate_dynamic_sequence_length` zero term is load-bearing** - XLA drops runtime assertion; gather-based position table returns finite garbage; zero term fails XLA compile naming `seq_len_exceeds_<limit_name>_<limit>`. Do not delete.

8. **Temperature scaling: fit on VALIDATION data only** - divide logits by T at inference. Perfectly separable/always-wrong sets hit boundary; warning logged "bound, not estimate". Check calibration with `analyzer.calibration_metrics.compute_ece` on third split.

9. **Conformal prediction: coverage is marginal** - needs model not chosen on calibration data. `randomized=False` (`u=1`) matches in-graph `layers/statistics/conformal/prediction_set.py`.

10. **Activation serialization call-site rule**: `serialize_activation` in `get_config()`; `deserialize_activation` in `__init__` on value's way to stored attr; NEVER in `from_config`. `keras.models.load_model` builds sub-objects inside `custom_object_scope`, so `__init__` resolves unregistered functions correctly.

11. **`matplotlib_backend` rule applies only to `callbacks/`** - 21 other files outside scope import matplotlib directly (11 in `analyzer/`, 6 in `visualization/`, 2 in `datasets/`, `clustering_loss.py`, `som/model.py`). `callbacks/analyzer_callback.py` reaches matplotlib transitively through `analyzer/`.

12. **`tensors.py` uses raw `tf` for `reshape_to_2d`/`gram_matrix`/`power_iteration`** - legacy; new files should use `keras.ops`.

13. **No kwargs passthrough to `keras.regularizers.Regularizer`/`keras.layers.Layer` `__init__`** - any `**kwargs` reaches `object.__init__` and raises `TypeError`. Constructors accept only documented params.

## Dependencies

**Internal**:
- `dl_techniques.utils.logger` - centralized logging (no print statements)
- `dl_techniques.utils.keras_registration.register_dl_technique` - serialization registry

**External (runtime)**:
- `tensorflow` >= 2.18, `keras` >= 3.8 - base framework
- `numpy`, `scipy` - math, special functions
- `matplotlib` - callbacks only (via `matplotlib_backend.py`)
- `tiktoken` - `tokenizer.py` (optional, graceful fallback)

**External (test only)**:
- `pytest`, `pytest-cov` - test runner

## Failure modes

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `AliasCollisionError` on import | Two registered classes share bare name | Rename narrower class with package prefix (e.g., `PWFNetDownsample`) |
| `TypeError: ... could not be deserialized` on load | `legacy_alias=False` on class with old archive | Use `legacy_alias=True` (default) or rename class |
| Zero weights loaded from old archive | `RecordedBuildShapeMixin` not first base | Add `RecordedBuildShapeMixin` as FIRST base class |
| XLA compile fails on sequence guard | Zero term deleted from `gate_dynamic_sequence_length` | Keep zero term; it fails compile naming `seq_len_exceeds_<limit>` |
| `SequenceLengthError` on valid length | `limit_name` mismatch in `check_sequence_length` | Ensure `limit_name` matches model's position limit attribute |
| Temperature scaling returns boundary | Perfectly separable/always-wrong validation set | Warning logged; use `analyzer.calibration_metrics.compute_ece` on third split |
| Conformal prediction coverage < target | Model selected on calibration data | Use held-out calibration set; coverage is marginal |
| `bbox_iou` returns NaN | Boxes with zero area (w=0 or h=0) | Ensure valid boxes; `eps` only prevents div/0 in union |
| `l2_normalize` returns zeros at large scale | Using naive `x / sqrt(sum(x**2) + eps)` | Use `l2_normalize` (rescales before squaring) |
| `canonical_binary_input_shape` raises on 2 shapes | Shapes differ | Binary elementwise layers require matching shapes |
| `matplotlib` backend divergence in callbacks | Direct `import matplotlib.pyplot` in callback | Use `from dl_techniques.utils import import_pyplot; plt = import_pyplot()` |

## Working here

**Adding a new top-level utility**:
1. Create file in `utils/` (e.g., `my_util.py`)
2. Implement functions with clear signatures, type hints, and docstrings
3. Use `keras.ops` for tensor operations; `import keras` and qualify at call site
4. Add to `__init__.py` if it's a widely-used helper (but `__init__.py` stays empty per convention)
5. Add tests in `tests/test_utils/test_my_util.py`

**Adding a new subpackage**:
1. Create directory in `utils/` (e.g., `my_subpackage/`)
2. Add `__init__.py` with public exports
3. Implement modules following existing patterns
4. Add tests in `tests/test_utils/test_my_subpackage/`

**Modifying existing utilities**:
- Run scoped tests: `pytest tests/test_utils/test_<name>.py -vvv`
- For `tensors.py`: verify `is_power_of_two`, `make_divisible`, `l2_normalize` against measured error bounds
- For `weight_transfer.py`: test all 4 loaders with checkpoint fixtures
- For `sequence_length_guard.py`: test `RecordedBuildShapeMixin` archive loading, XLA compile failure
- For `activation_serialization.py`: test round-trip with Layer, callable, bare string, factory key
- For `keras_registration.py`: run `tests/test_the_legacy_alias_namespace_has_no_collisions.py`

**Commands**:
```bash
# Run utils tests only
pytest tests/test_utils/ -vvv

# Single file
pytest tests/test_utils/test_tensors.py -vvv
pytest tests/test_utils/test_weight_transfer.py -vvv
pytest tests/test_utils/test_sequence_length_guard.py -vvv
pytest tests/test_utils/test_temperature_scaling.py -vvv

# Serialization registry guard
pytest tests/test_the_legacy_alias_namespace_has_no_collisions.py -vvv
```

**Style**: Docstrings are predominantly Sphinx/reST (`:param:`, `:type:`, `:raises:`, `.. code-block:: text`). Match existing style; do not convert wholesale.