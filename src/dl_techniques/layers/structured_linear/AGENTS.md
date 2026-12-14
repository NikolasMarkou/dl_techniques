# structured_linear

Path: `src/dl_techniques/layers/structured_linear/`
Purpose: Keras 3 layers that replace a dense weight matrix with another parameterization (quantized, tensor-train, orthogonal, random-feature, spline, distance-scored, spherical-code), plus the shared crystal-frame geometry.

## Scope

In scope: eleven `keras.layers.Layer` subclasses and `crystal_frames.py` (pure NumPy). Each layer lives in its own module and registers under `dl_techniques.layers.structured_linear.<module>` via `register_dl_technique`.

Out of scope: no factory, no registry dict, no model code. `__init__.py` re-exports the eleven classes and the three `crystal_frames` builders with an `__all__`; importing from the defining module still works and is what the per-layer docstrings show. No `MIGRATION.md` exists in this directory (older docs and a test docstring mention one).

## Architecture

```mermaid
flowchart TD
    CF[crystal_frames.py<br/>hyperspherical_simplex, haar_orthogonal,<br/>crystal_frame]
    CF -->|crystal_frame| CL[CrystalLayer]
    CF -->|crystal_frame| HCL[HierarchicalCrystalLayer]
    CF -->|haar_orthogonal, hyperspherical_simplex| CMP[CrystalMultiHeadProjection]
    TS[utils/tensors.py<br/>canonical_binary_input_shape, l2_normalize, is_power_of_two]
    CI[initializers.seeded_initializers]
    CI --> MPS[MPSLayer]
    CI --> KAN[KANvolution]
```

Layers are otherwise independent. Common construction pattern:

1. `__init__` validates arguments (raises `ValueError`), resolves initializers/regularizers, creates sub-layers (never in `build`).
2. `build(input_shape)` requires a static last dimension, creates weights and declares `self.input_spec` (`min_ndim=2, axes={-1: dim}`; `ndim=4` for `KANvolution`), so Keras refuses a wrong width before `call` runs and every layer reports it the same way.
3. `call` is graph-safe (`keras.ops` only; NumPy only inside initializers or `reassign`).
4. `get_config` serializes every constructor argument. No layer defines `from_config`: every constructor resolves its initializer, regularizer and constraint arguments through `keras.*.get`, which accepts a serialized dict, so Keras' own `Layer.from_config` round-trips all eleven (pinned by `test_the_eleven_layers_round_trip_every_regularizer_and_constraint.py`, which also pins that no override comes back).

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `bitlinear_layer.py` | `BitLinear` | Weights `kernel`, optional `bias`; optional `input_norm` LayerNormalization sub-layer. |
| `mps_layer.py` | `MPSLayer` | Weights `mps_cores (input_dim, local_dim, bond_dim, bond_dim)`, `projection (bond_dim, output_dim)`, `bias`. The cores are identity matrices plus the initializer's draw. |
| `orthoblock.py` | `OrthoBlock` | Sub-layers `ortho_dense` (Dense), `mean_centered_rms_norm`, `constrained_scale` (LayerScale). |
| `orthogonal_butterfly.py` | `OrthogonalButterfly`, `_butterfly_apply` | Weight `angles (num_blocks, log2(d), d/2)`, optional `bias (d,)`. |
| `random_fourier_features.py` | `RFFKernelLayer` | Frozen `omega (input_dim, n_features)`, `b (n_features,)`; sub-layer `output_projection` Dense. |
| `kanvolution.py` | `KANvolution` | Weights `control_points`, `w_spline`, `w_silu`, `bias`, frozen `grid`. `w_spline`/`w_silu` are drawn in Keras' `(kh, kw, C, F)` layout and transposed into storage; `control_points` has its own initializer argument. |
| `harmonic_dense.py` | `HarmonicDense` | Weight `kernel (dim, units)`; frozen `exponent ()`. |
| `hierarchical_harmonic.py` | `HierarchicalHarmonicHead` | Weights `nodes_l{k}`, `members`, frozen `exponents (depth,)`, `slot_of_class`, `class_of_slot`. Helpers `_balanced_branching`, `_greedy_capacity_assignment`. |
| `crystal_frames.py` | geometry | `__all__` = `crystal_frame`, `haar_orthogonal`, `hyperspherical_simplex`. |
| `crystal_layer.py` | `CrystalLayer` | Weight `crystal_vertices (input_dim, num_classes)`. |
| `hierarchical_crystal_layer.py` | `HierarchicalCrystalLayer` | Weights `macro_centroids`, `micro_leaves`. Module helpers `_split_last_axis`, `_merge_trailing_pair`. |
| `crystal_multihead_projection.py` | `CrystalMultiHeadProjection` | Weight `crystal_prisms (H, D_h, D_h+1)`; sub-layer `out_projection` Dense. |

## Public interface

Constructor signatures (defaults as in code). All accept `**kwargs` for `keras.layers.Layer`.

```python
BitLinear(units, weight_bits=1.58, activation_bits=8, weight_scale_method="abs_mean",
          activation_scale_method="abs_max", weight_per_channel=False,
          quantization_method="round_clip", activation=None, use_bias=False,
          use_input_norm=False, ste_lambda=1.0, ste_clip_gradient=True,
          ste_clip_weight_gradient=False, epsilon=1e-5,
          norm_epsilon=1e-6, seed=None, kernel_initializer="glorot_uniform",
          bias_initializer="zeros", kernel_regularizer=None, bias_regularizer=None,
          kernel_constraint=None)

MPSLayer(output_dim, bond_dim=16, use_bias=True, kernel_initializer="glorot_uniform",
         kernel_regularizer=None, bias_initializer="zeros", bias_regularizer=None,
         activity_regularizer=None, seed=None, local_dim=2)

OrthoBlock(units, activation=None, use_bias=False, ortho_reg_factor=0.01,
           ortho_l1_factor=0.0, ortho_l2_factor=0.0, kernel_initializer=None,
           bias_initializer="zeros", bias_regularizer=None, scale_initial_value=0.8,
           binary_preference_factor=1e-4, seed=None)

OrthogonalButterfly(num_blocks=1, use_bias=False, angle_initializer="zeros",
                    angle_regularizer=None, bias_initializer="zeros",
                    bias_regularizer=None, seed=None)
    .call(inputs, training=None, inverse=False)
    .inverse(inputs)                 # call(inputs, inverse=True)
    .log_det_jacobian(inputs)        # zeros, shape inputs.shape[:-1]

RFFKernelLayer(input_dim, output_dim=None, n_features=1000, gamma=1.0, use_bias=True,
               activation=None, kernel_initializer="glorot_uniform",
               bias_initializer="zeros", kernel_regularizer=None, bias_regularizer=None,
               kernel_constraint=None, bias_constraint=None, seed=None)

KANvolution(filters, kernel_size, grid_size=16, strides=(1, 1), padding="same",
            dilation_rate=(1, 1), activation=None, use_bias=True,
            kernel_initializer="glorot_uniform", bias_initializer="zeros",
            kernel_regularizer=None, bias_regularizer=None, activity_regularizer=None,
            seed=None, control_points_initializer="random_normal")

HarmonicDense(units, n=None, output_mode="logits", epsilon=1e-8,
              kernel_initializer="glorot_uniform", kernel_regularizer=None, seed=None)
    .set_n_per_level(values)       # assigns the frozen exponent variable
    .num_levels                    # property == 1

HierarchicalHarmonicHead(num_classes, branching=None, n=None, output_mode="log_probs",
                         epsilon=1e-8, kernel_initializer="glorot_uniform",
                         kernel_regularizer=None, node_initializer="glorot_uniform",
                         node_regularizer=None, seed=None)
    .set_n_per_level(values)
    .cluster_probs(inputs)           # level-1 distribution (..., K1)
    .beam_call(inputs, top_k=2)      # -> (probs, class_ids), shapes (..., k*S1)
    .reassign(representatives=None)  # -> {"moved": int, "permutation": np.ndarray}; eager NumPy
    .num_levels                      # property == depth (the public name; `depth` is the attribute it reads)

CrystalLayer(num_classes, scale=10.0, trainable_crystal=False, candidate_trials=5,
             seed=None, eps=1e-7)

HierarchicalCrystalLayer(num_macro_classes, num_micro_per_macro, cluster_spread=0.25,
                         scale=10.0, return_hierarchy=False, trainable_crystal=False,
                         seed=None, eps=1e-7)

CrystalMultiHeadProjection(num_heads, output_dim=None, scale=5.0, trainable_crystal=False,
                           seed=None, eps=1e-7, kernel_initializer="glorot_uniform",
                           use_bias=True)
```

`crystal_frames.py`:

```python
hyperspherical_simplex(dimensions: int) -> np.ndarray          # (N+1, N) float64, pairwise inner product -1/N
haar_orthogonal(dimensions: int, rng: np.random.Generator) -> np.ndarray   # (N, N)
crystal_frame(dimensions, width, candidate_trials=5, seed=None, dtype="float32") -> np.ndarray  # (N, width), unit columns
```

`crystal_frame` raises `ValueError` for `dimensions < 1`, `width < 1`, `candidate_trials < 1`. `seed` accepts anything `np.random.default_rng` accepts, including a `SeedSequence`.

Return types: every layer returns one tensor with last axis replaced, except `HierarchicalCrystalLayer(return_hierarchy=True)`, which returns a dict with keys `macro_logits`, `micro_logits`, `joint_probabilities` (and `compute_output_shape` returns a matching dict). `HierarchicalHarmonicHead.beam_call` returns a tuple, not a dense vector.

## Data shapes

| Layer | Input | Output |
| --- | --- | --- |
| `BitLinear` | `(..., D)` | `(..., units)` |
| `MPSLayer` | `(..., input_dim)`, rank >= 2 | `(..., output_dim)` |
| `OrthoBlock` | `(..., D)` | `(..., units)` |
| `OrthogonalButterfly` | `(..., d)`, d a power of two | same shape |
| `RFFKernelLayer` | `(..., input_dim)` | `(..., output_dim)` |
| `KANvolution` | `(B, H, W, C)` only | `(B, H', W', filters)` |
| `HarmonicDense` | `(..., dim)` | `(..., units)` |
| `HierarchicalHarmonicHead` | `(..., dim)` | `(..., num_classes)` |
| `CrystalLayer` | `(..., input_dim)` | `(..., num_classes)` |
| `HierarchicalCrystalLayer` | `(..., input_dim)` | `(..., num_macro * num_micro)` or dict |
| `CrystalMultiHeadProjection` | `(..., D)`, `D % num_heads == 0` | `(..., output_dim or D)` |

Hierarchical head tree: `total_leaves = prod(branching)`; default `branching` is `(ceil(sqrt(N)), ceil(N / ceil(sqrt(N))))`. `slot_of_class` and `class_of_slot` are float32 non-trainable weights holding integers (integer variables are pinned to CPU by TensorFlow, which breaks GPU/XLA graphs); every use casts to int32. `class_of_slot` is `-1` for padded slots. Padding is a suffix of the slot range.

`BitLinear` bits mapping (`_parse_bits`): tuple/list is an explicit `(min, max)` range (needs `min < max`); `1` is binary via `sign` with ties to +1; any other value `< 3` (so 1.58 and 2) is ternary; otherwise the width must be INTEGRAL and gives range `+-(2^(n-1) - 1)`. Any `numbers.Real` is accepted (an `np.float32` width read from a config no longer raises) and coerced to a float; `bool`, non-positive, non-finite and non-integral widths at or above 3 raise `ValueError`.

`KANvolution` weight shapes: `control_points (filters, C, kh, kw, grid_size + 1)`, `w_spline` and `w_silu` `(filters, C, kh, kw)`, `grid (grid_size + 1,)` non-trainable (`np.linspace(-1, 1, ...)` via an initializer). `grid_size` counts INTERVALS: the grid and the coefficient axis both hold `grid_size + 1` entries.

Mode strings: `output_mode` in `"logits" | "probs" | "distances" | "log_probs"` (both harmonic heads). `HierarchicalHarmonicHead` defaults to `"log_probs"` and accepts `"logits"` as its alias, both normalized; `HarmonicDense` defaults to `"logits"`, which is UNnormalized, and normalizes only for `"log_probs"`. `"probs"` is for inference: a `from_logits=False` loss clips it at 1e-7 and the gradient vanishes on a confidently wrong sample. `quantization_method` in `"round_clip" | "stochastic"`. Scale methods in `"abs_max" | "abs_mean" | "abs_median"`.

## Invariants and constraints

- Never create frames, grids or projections by `add_weight(...)` then `.assign(...)` in `build`. A parent's symbolic build runs in a `StatelessScope` that discards such assignments and leaves zeros. Compute the value inside the weight initializer. Crystal layers (`_frame_initializer`, `_prism_initializer`, `_macro_initializer`, `_micro_initializer`), `KANvolution.grid` and `RFFKernelLayer.omega`/`b` follow this. `HierarchicalHarmonicHead.slot_of_class` and `class_of_slot` follow this too (identity and `-1`-padded tables from initializers); `TestAssignmentTablesSurviveAParentBuild` builds the head through a parent. `reassign()` still assigns, which is fine because it runs eagerly outside `build`.
- `MPSLayer`: each feature is lifted to a local vector of `local_dim` entries (`[cos(pi x / 2), sin(pi x / 2)]` at the default 2, `[x]` at 1) and contracted against the core's physical index; the boundary is L2-normalized after every step, so the chain neither vanishes nor explodes with `input_dim`. An earlier revision multiplied the whole core by the scalar `x_i`, which factored out of every step and left the layer computing `prod(x) * constant`, exactly zero at the default init for any realistic width. Cores are a stack of identity matrices plus the initializer's draw, computed inside the weight initializer (never `add_weight` then `assign`). `local_dim` must be 1 or 2; old checkpoints do not load, the core shape gained an axis.
- Constructor validation is ONE contract, from `dl_techniques.utils.validation`: `bool` refused, any `numbers.Integral` / `numbers.Real` accepted and coerced to a builtin so `get_config` stays JSON-safe, NaN and infinity refused, `ValueError` always, and a message naming the layer and the argument (`"{Layer}: {name} must be ..., got {value!r}"`). Four styles used to coexist; `MPSLayer(2.5)` and `OrthogonalButterfly(num_blocks=True)` were accepted, `OrthogonalButterfly(num_blocks=np.int64(2))` and `OrthoBlock(4, ortho_reg_factor=np.float32(0.01))` were refused. `KANvolution` keeps one spatial normalizer for `kernel_size` / `strides` / `dilation_rate`; it used to carry two copies of it. `BitLinear`'s bit widths keep their own `_parse_bits` rule, extended to any `numbers.Real`.
- Independent initializer per site: `MPSLayer` (`mps_cores`, `projection`), `KANvolution` (`control_points`, `w_spline`, `w_silu`) and `HierarchicalHarmonicHead` (`nodes_l*`, `members`) build their weight initializers with `seeded_initializers(spec, self.seed, count)`. Do not revert to the bare attribute: one seedless Keras 3 initializer replays the same random sample at every site. With a string or dict identifier and a `seed`, each site gets its own seed derived from `SeedSequence(seed)`, so the sites stay independent AND two constructions agree; with `seed=None` it returns one clone per site, which is the pre-existing behaviour. Exemptions that stay tied by design: a caller-supplied seeded instance, deterministic initializers, and custom initializers whose config round trip fails (deepcopy fallback). Bias sites are not cloned.
- Single-site layers (`HarmonicDense`, `OrthogonalButterfly`, `OrthoBlock`) use `seeded_initializer(spec, self.seed)`, which derives a seed for a string or dict identifier and returns a caller's instance unchanged: one site has nothing to tie against, so cloning it would move its draw for no reason.
- `get_config` writes the caller's initializer identifier and `seed`, never a derived per-site seed: a rebuilt layer would otherwise re-derive from an already-seeded instance.
- `BitLinear`: `gamma` statistics are under `stop_gradient` and never reduce over the batch axis (activation: feature axis; weight: axis 0 if `weight_per_channel`, else whole tensor). Stochastic rounding applies only when `quantization_method="stochastic"` and `training` is true, with a `keras.random.SeedGenerator(seed)` created in `__init__`; the gate goes through `utils.tensors.resolve_training_factor`, so a symbolic `training` selects between the two roundings instead of raising `OperatorNotAllowedInGraphError`. The seed-generator state variable exists even under `"round_clip"`, where nothing reads it: removing it would change the checkpoint layout, so it stays. `supports_masking = True`. Do not move `norm_epsilon` into `epsilon`; they guard different denominators.
- `BitLinear` straight-through masks are PER OPERAND: `ste_clip_gradient` masks the ACTIVATIONS (default `True`, unchanged) and `ste_clip_weight_gradient` masks the WEIGHTS (default `False`, the BitNet formulation). Masking the weights at the default `weight_scale_method="abs_mean"` freezes every weight with `|w| > mean|W|`, measured at 49.2% of the kernel with exactly zero gradient; `abs_max` does not have that property.
- `BitLinear.use_bias` defaults to `False`; changing the default silently changes parameter counts and breaks weight-file loading.
- `OrthoBlock`: order is Dense -> `MeanCenteredRMSNorm(use_scale=False)` -> gate -> activation. The gate is `LayerScale(multiplier_type="CHANNEL")` with `Constant(scale_initial_value)`, `ValueRangeConstraint(0, 1)`, and `BinaryPreferenceRegularizer` only when `binary_preference_factor > 0`. Every coefficient of `SoftOrthonormalConstraintRegularizer` is passed explicitly with `use_matrix_scaling=True`. `kernel_initializer=None` builds a fresh `OrthogonalHypersphereInitializer` per layer. The ReLU-family warning keys on `activation.__name__` in `{"relu", "relu6"}`.
- `OrthogonalButterfly`: forward with bias is `W x + b`; inverse is `W^T (y - b)` (bias subtracted first). Angles are cast to the input dtype; do not cast to float32 internally. `d == 1` gives zero levels, no `angles` weight, identity map. Inverse reverses block and stage order and flips the sign of the sine terms.
- `RFFKernelLayer`: `omega`/`b` are drawn with `np.random.default_rng(self.seed)` (not `keras.random`, which ignores `set_random_seed` for `seed=None`), stored as float32 non-trainable weights, and cast to the input dtype in `call`. `input_dim` is fixed at construction.
- `KANvolution`: `call` must not be simplified to `conv(x, w_spline + w_silu)`; the spline basis is the point. Weight reshapes assume the `(kh, kw, channels)` tap order of `keras.ops.image.extract_patches`, hence the `(0, 2, 3, 1)` transposes. The basis IS normalized by its sum (`+ 1e-8`), and that is not dead code: the raw linear B-spline weights sum to exactly 1.0 at grid sizes 2, 16 and 32 but to 0.99999994 at `grid_size=5`, which the division corrects. The `clip(x, -1, 1)` inside the basis never clips on the real path (its input is `tanh` output) but is load-bearing for a direct caller.
- `KANvolution` initialization: `w_spline` and `w_silu` are drawn in Keras' `(kh, kw, C, F)` layout and transposed into the `(F, C, kh, kw)` storage layout, because the fan-based initializers read the LAST TWO axes as fan-in and fan-out. Stored as `(F, C, kh, kw)`, `glorot_uniform` computed its fans from `kh` and `kw`: measured at `F = C = 32`, 3x3, `|w_silu|` max 0.031 against a true-fan limit of 0.102, and output std 0.098 against 0.951 for a `Conv2D`. `control_points` takes its own `control_points_initializer` (default `'random_normal'`, a small normal) on a second stream of `seed`.
- `KANvolution` `compute_output_shape` uses the DILATED kernel `(k - 1) * d + 1` for `padding='valid'`; it used to ignore the dilation and declare 10x10 for a 12x12 input at dilation 2 with a 3x3 kernel, while the layer returned 8x8.
- `HarmonicDense` / `HierarchicalHarmonicHead`: squared distances come from `utils.tensors.squared_distances`, which runs the expanded form `||x||^2 - 2xW + ||w||^2` floored at `epsilon` in a FLOAT32 ISLAND and leaves the result there; the head casts its OUTPUT back to the compute dtype. Under `mixed_float16` the math otherwise ran in float16, where `epsilon = 1e-8` rounds to 0.0 and `||x||^2` overflows at 65504. The expanded form still cancels near a prototype: put a normalization layer in front of a head scoring unnormalized features.
- The exponents are non-trainable VARIABLES (`exponent ()` on `HarmonicDense`, `exponents (depth,)` on the hierarchical head), filled by their initializers and assigned by `set_n_per_level`. A list of Python floats was captured as a constant by every traced function, so annealing never reached a traced `fit` and was lost on reload. `effective_n` is a read-only property over the variable; `get_config` still writes the constructor `n`. `set_n_per_level` on an UNBUILT layer raises.
- Hierarchical head padding: empty nodes are known statically from `(num_classes, branching)`. Fully empty sibling groups are evaluated on zeros then overwritten with `-inf` so `log_softmax` gradients stay finite. Keep that pattern in `_level_logprob` and `beam_call`.
- `reassign` is deterministic (stable sorts, ties by index), keeps per-node capacity exact, and permutes `members` columns with the classes. It must not run inside a traced function. It returns `{"moved": int, "permutation": np.ndarray}`; `permutation[c]` is the slot class `c` now occupies. Optimizer slot variables for `members` are NOT permuted with the kernel, so each class inherits another class's accumulated statistics until a caller that owns the optimizer permutes or resets them; `PeriodicReassignCallback` does neither, it only logs `moved`.
- Crystal layers: the packing metric is `max <v, w>` on the signed inner product, so antipodal pairs are unpenalized. Switching to `max |.|` moves every frame wider than `dimensions + 1` and invalidates existing seeded frames; it is a recorded, deferred option.
- `crystal_frame(dtype=...)` defaults to `float32`, which is what every layer stores; `HierarchicalCrystalLayer` asks for `np.float64` because its leaf bundles are built from the centroids in float64 and the float32 round trip in between was lossy for no reason.
- `crystal_frame` first `dimensions + 1` columns are one rotated simplex (equiangular at `-1/dimensions`); later simplexes are placed by best-of-`candidate_trials` Haar rotations; `candidate_trials < 2` skips the search. The last simplex is sliced to fit `width`.
- `HierarchicalCrystalLayer`: macro frame uses `SeedSequence.spawn(num_macro + 1)` child 0, leaf bundle `g` uses child `g + 1`. The root and the spawn result are cached on the instance (`_child_seed_cache`) because `spawn` is stateful and `SeedSequence(None)` draws fresh entropy per construction. `_micro_initializer` deliberately re-derives the centroids instead of reading `macro_weights`. Leaf bundle norm is floored at `1e-12`. `candidate_trials` is not a constructor argument here (macro and bundle frames use the `crystal_frame` default).
- Shape helpers in the hierarchical layer and `CrystalMultiHeadProjection` build reshape targets by tuple concatenation (`ops.shape(x)[:-2] + (n,)`), not `ops.concatenate`/`ops.stack`, because traced shape elements are not Python ints. Slice the shape of the tensor being reshaped (`features`), not of `inputs`.
- `CrystalMultiHeadProjection`: `out_projection` is created in `__init__` with explicit name; its `units` is patched in `build` when `output_dim is None` (placeholder `1` until then). The GELU is `gelu_tanh` from `layers/activations/gelu_tanh.py`. Prism normalization is along axis 1 (`D_h`).
- `HierarchicalCrystalLayer` returns two different models: the default output is leaf logits (a flat softmax over every leaf), and `return_hierarchy=True` adds `joint_probabilities = P(macro) * P(micro | macro)`, a hierarchical distribution. Measured, the two argmaxes disagree on 7.0% of samples, mean total variation 0.048. The dict carries no log-joint.
- `trainable_crystal=False` is the default for all three crystal layers; with `True`, `call` still re-normalizes weights, so logits remain cosines.
- Cosine normalization goes through `l2_normalize` from `utils/tensors.py` (keras 3.8 `ops` has none; it rescales before squaring).

## Dependencies

Internal:
- `dl_techniques.utils.keras_registration.register_dl_technique` (all layers).
- `dl_techniques.utils.validation`: `positive_int`, `positive_float`, `non_negative_float`, `float_in_range`, `one_of` (every layer constructor).
- `dl_techniques.utils.tensors`: `canonical_binary_input_shape` (all 11 layers), `is_power_of_two` (butterfly), `l2_normalize` (three crystal layers, `MPSLayer`), `squared_distances` (both harmonic heads).
- `dl_techniques.utils.logger.logger` (`OrthogonalButterfly`, `KANvolution`, `OrthoBlock`) and `warn_once` (`OrthoBlock`: advice to the caller fires once per process, keyed by its text, not on every `from_config` rebuild).
- `dl_techniques.initializers.seeded_initializers` (`MPSLayer`, `KANvolution`, `HierarchicalHarmonicHead`) and `seeded_initializer` (`HarmonicDense`, `OrthogonalButterfly`, `OrthoBlock`).
- `dl_techniques.layers.activations.common`: `resolve_activation`, `serialize_activation` (`BitLinear`, `KANvolution`, `OrthoBlock`, `RFFKernelLayer`); `layers.activations.gelu_tanh.gelu_tanh` (`CrystalMultiHeadProjection`).
- `OrthoBlock` also uses `layers.regularization.layer_scale.LayerScale`, `layers.norms.mean_centered_rms_norm.MeanCenteredRMSNorm`, `constraints.value_range_constraint.ValueRangeConstraint`, `regularizers.binary_preference.BinaryPreferenceRegularizer`, `regularizers.soft_orthogonal.SoftOrthonormalConstraintRegularizer`, `initializers.hypersphere_orthogonal_initializer.OrthogonalHypersphereInitializer`.

External: `keras` (Keras 3, `keras.ops` only for tensor math), `numpy` (initializers, tree tables, `reassign`), stdlib `math`.

Known consumers outside the package: `layers/ffn/orthoglu_ffn.py` (`OrthoBlock`), `callbacks/anneal_harmonic_exponent.py` (calls `set_n_per_level` on any layer exposing it), `callbacks/periodic_reassign.py` (calls `reassign(class_means)`), `initializers/clone.py` (docstring references `MPSLayer`, `KANvolution`). An earlier revision of this file also listed `train/head_comparison/train_heads.py`; that path does not exist.

## Failure modes

- Undefined last dimension: `build` raises `ValueError` (all layers).
- `OrthogonalButterfly`: non-power-of-two `d` raises `ValueError`; `num_blocks` not a positive `int` raises.
- A built layer called with another width raises `ValueError` from `Layer.__call__` (`Input 0 of layer "..." is incompatible with the layer: expected axis -1 ...`), for all eleven. The four hand-written width checks in `call` are gone.
- `MPSLayer`: rank < 2 input at build raises; `CrystalMultiHeadProjection.build` raises if `D % num_heads != 0`.
- `RFFKernelLayer.build` raises if the last dim differs from `input_dim`.
- `KANvolution`: constructor raises for `filters <= 0`, `grid_size <= 1`, invalid `padding`, non-positive kernel/stride/dilation entries, and `strides > 1` with `dilation_rate > 1` (TensorFlow refuses that combination at call time). `build` and `compute_output_shape` raise for non-4D shapes.
- `HierarchicalHarmonicHead`: constructor raises if `branching` product is below `num_classes`, per-level `n` length differs from depth, or `epsilon <= 0`; `reassign` raises on a `representatives` shape other than `(num_classes, dim)`; `set_n_per_level` raises on wrong length or non-positive values.
- `HierarchicalHarmonicHead`'s default output is normalized log-probabilities and pairs with `from_logits=True`; normalizing log-probabilities that already sum to 1 is the identity, measured equal to the direct negative log-likelihood to six decimals. `"probs"` with `from_logits=False` is the path that loses the gradient on a confidently wrong sample (measured loss 16.118 at the clip ceiling, max |grad| 0.0, against 82.910 and 128.03 on the default path).
- `HierarchicalHarmonicHead.beam_call` is approximate beyond depth 2; use the exact `call` for training. Its reshape target comes from `ops.shape(inputs)`, so it traces with an unknown batch size and accepts any rank. Exact forward is slower than a flat head at 10,000 classes.
- `beam_call`, `cluster_probs`, `reassign` and `set_n_per_level` bypass `Layer.__call__`, so they check `self.built` themselves and raise `ValueError` naming the method. `OrthogonalButterfly.inverse` goes through `self(inputs, inverse=True)` instead, so it builds and autocasts like any other call.
- `OrthoBlock` with `relu`/`relu6` logs a warning; a gate that reaches 0 never reopens.
- Crystal degeneracies (documented, pinned by tests, not errors): width past `dimensions + 1` degrades separation; `input_dim=1` forces repeated columns; `HierarchicalCrystalLayer(cluster_spread=0)` collapses leaves onto centroids; `cluster_spread=1` can yield an all-zero leaf column; `seed` does nothing to the macro frame when `num_macro_classes <= input_dim + 1`.
- Build cost of `crystal_frame` grows with `dimensions` and `width` (measured on CPU: about 187 ms at `dimensions=256, width=1024`, about 3.3 s at `dimensions=1024, width=4096`, default `candidate_trials`).

## Working here

- Follow the existing layer shape: sub-layers in `__init__`, weights in `build`, `self.input_spec` declared in `build`, `get_config` listing every constructor argument. Do not add a `from_config`: the eleven that existed duplicated what the constructors already do, and the one that tried to be clever looked up `keras.kernels` and made every regularized model unloadable. Add the per-layer round-trip case to `test_the_eleven_layers_round_trip_every_regularizer_and_constraint.py` instead, which builds every initializer/regularizer/constraint argument from the constructor signature.
- Register with `@register_dl_technique("dl_techniques.layers.structured_linear.<module_name>")`. Registering a second class with the same bare name anywhere in the repo collides in the serialization registry.
- Route `build` and `compute_output_shape` through `canonical_binary_input_shape` so a list-wrapped single shape (for example `[[None, 8]]`) does not corrupt the batch axis. All eleven layers do in BOTH methods, `KANvolution` included; a width check that reads `input_shape[-1]` before canonicalizing compares against the outer list.
- Docstrings are Sphinx/reST (`:param:`, `:type:`, `:raises:`); match the file you edit. Use `import keras` and `keras.ops.*`; never `from keras import ops`. Log through `dl_techniques.utils.logger`, no `print`. Constructors and `build` log at `debug`; advice to the CALLER goes through `warn_once`, which fires once per process.
- When adding a layer with several kernel-fed weights, give each its own initializer through `seeded_initializers(spec, self.seed, count)`; keep the caller's identifier on a private attribute so `get_config` never serializes a derived seed.
- Adding a new `seed` option: decide and document what it covers. Today it differs by layer (see Invariants); do not assume it seeds every random site.
- Tests: `tests/test_layers/test_structured_linear/`, one `test_<module>.py` per layer plus single-claim guards (`test_the_eleven_layers_take_a_list_wrapped_shape.py`, `test_the_layers_declare_their_input_spec.py`, `test_the_constructor_validation_is_one_contract.py`, `test_the_annealed_exponent_reaches_a_traced_function.py`, `test_the_default_head_output_trains.py`, `test_the_harmonic_heads_stay_finite_in_float16.py`, `test_the_eleven_layers_round_trip_every_regularizer_and_constraint.py`, `test_the_seeded_sites_do_not_tie.py`, `test_the_rff_layer_survives_a_second_trace.py`, `test_the_beam_call_traces_with_an_unknown_batch_size.py`, `test_the_public_methods_refuse_an_unbuilt_layer.py`, `test_the_reassign_reports_the_permutation_it_applied.py`, `test_the_mps_layer_is_rank_generic.py`, `test_the_kanvolution_guard_and_activation.py`, `test_the_rff_projection_is_reproducible_and_dtype_honest.py`, `test_the_crystal_frame_antipodal_characterisation.py`, `test_the_mutation_suite_found_no_new_holes.py`). `mutation_audit.py` there is a harness without a `test_` prefix, run directly with `python tests/test_layers/test_structured_linear/mutation_audit.py`.
- Run only the module you touched, for example `.venv/bin/python -m pytest tests/test_layers/test_structured_linear/test_hierarchical_harmonic.py`. `OrthoBlock` changes also need `tests/test_layers/test_ffn/` for `OrthoGLUFFN`. Callback-facing changes (`set_n_per_level`, `reassign`) need `tests/test_callbacks/test_harmonic_exponent_annealing.py`. Do not run the full suite. Do not run pytest jobs in parallel.
- Changing frame construction (`crystal_frame`, simplex, packing metric) changes seeded frames and must be paired with updates to the frame and mutation-audit tests.
