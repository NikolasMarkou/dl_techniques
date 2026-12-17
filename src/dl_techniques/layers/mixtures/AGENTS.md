# mixtures

Path: `src/dl_techniques/layers/mixtures/`
Purpose: differentiable prototype layers (`RBFLayer`, `KMeansLayer`, `GMMLayer`), a hard-assignment prototype layer (`EMeansLayer`) with its host-side fitter `fit_emeans`, a differentiable mean-shift layer (`MeanShiftLayer`) with its eval-only `assign_clusters` readout, a shared cluster-axis base for three of the prototype layers, and a registry factory.

## Scope

Lives here: the five layers, `mean_shift_ops.py` and `emeans_ops.py` (the stateless cores of mean shift and e-means), `base.py` (shared cluster-axis and initializer machinery), `factory.py`, and the curated `__init__.py`.
Does not live here: the MoE framework (`layers/moe/`), the memory/SOM layers (`layers/memory/`), or the GMM-based `LocalSupportGate` (`layers/statistics/local_support_gate.py`, which only refers to `GMMLayer` in its docstring).

Known external consumers: `models/vision/rbf_protonet/model.py` imports `create_mixture_layer` from `mixtures.factory`; `layers/sequence_pooling/mode_pooling.py` imports `_check_kernel`, `kde_log_density`, `mean_shift_step` and `median_heuristic_bandwidth` from `mean_shift_ops`; `layers/attention/mean_shift_attention.py` imports `kernel_logits`; `losses/mean_shift_instance_loss.py` imports `pairwise_sq_dist`; `src/train/bfunet/eval_empirical_mean_shift.py` imports `mean_shift_step`. Importing any of them runs `mixtures/__init__`.

Tests: `tests/test_layers/test_mixtures/` (`test_factory.py`, `test_gmm.py`, `test_kmeans.py`, `test_radial_basis_function.py`, `cluster_axis_oracle.py`, `mean_shift_oracle.py`, `test_mean_shift_ops.py`, `test_mean_shift.py`, `emeans_oracle.py`, `test_emeans_ops.py`, `test_emeans.py`, `test_fit_emeans.py`, `test_no_mixtures_module_reads_the_keras_epsilon_global.py`, `test_the_dead_centroid_keeps_its_distinctiveness.py`, `test_the_dynamic_non_batch_axis_survives_a_concrete_call.py`, `test_the_mixture_layers_share_one_validation_contract.py`) and the repo-wide `tests/test_layers/test_factory_registry_drift.py`.

## Architecture

```mermaid
classDiagram
    class _ClusterAxisMixin
    class BaseMixtureLayer
    class KMeansLayer
    class GMMLayer
    class EMeansLayer
    class RBFLayer
    class MeanShiftLayer
    _ClusterAxisMixin <|-- BaseMixtureLayer
    BaseMixtureLayer <|-- KMeansLayer
    BaseMixtureLayer <|-- GMMLayer
    BaseMixtureLayer <|-- EMeansLayer
    RBFLayer --|> KerasLayer
    MeanShiftLayer --|> KerasLayer
```

`BaseMixtureLayer(_ClusterAxisMixin, keras.layers.Layer, ABC)`. The mixin comes first in the MRO so its `compute_output_shape` wins over `Layer`'s. `RBFLayer` subclasses `keras.layers.Layer` directly and is deliberately outside the hierarchy: it has no `cluster_axis` (always uses the last axis) and no `mixture` reconstruction mode, and its constructor shares no kwarg by name with `KMeansLayer` or `GMMLayer`. A unified base was considered and rejected; do not re-open without new evidence. `MeanShiftLayer` is outside the hierarchy for the same reason: no cluster axis, no prototypes, no `output_mode` (its `VALID_OUTPUT_MODES` is the empty frozenset, so the factory rejects every `output_mode` for `mean_shift`).

Forward flow for K-means and GMM (`call`):

1. Cast inputs to `self.variable_dtype`.
2. `_reshape_for_clustering(inputs)` returns `(flat, leading)`: transpose by `non_feature_dims + cluster_axis` (skipped when `cluster_axis == [rank-1]`), then reshape to `(-1, feature_dims)`. `leading` is a 1-D int32 tensor of the concrete non-feature axis lengths, read off the live tensor after the transpose.
3. Score rows (K-means: `pairwise_squared_distance` then `softmax(-d / temperature)`; GMM: Gaussian log-density, add `log_softmax(mixture_logits)`, `softmax(. / temperature)`).
4. Training side effect gated by `resolve_training_factor(training, variable_dtype)` (returns `None`, python `1.0`, or a 0/1 scalar tensor).
5. Output is `assignments` (rows x K) or `mixture` (`assignments @ prototypes`), computed from the pre-update centroids in K-means.
6. `_reshape_output(output, leading)` inverts the transpose, then cast to `self.compute_dtype`.

E-means flow (`call`): cast the uncast input to `variable_dtype` (the layer forces `autocast=False`), reshape as above, take ONE snapshot of the readout (centroids, or their unit rows when `spherical`), then `_assign_and_update`: blockwise argmin against that snapshot and, when training and trainable, closing-pass sums, `ema_update` at `scheduled_alpha(step)`, revival committed on every 5th update, `step + 1`. The output is built from the same snapshot: one-hot rows, `take(readout, labels)`, or int32 labels without the cluster axes. `fit_emeans` is a host-side loop over `_assign_and_update`, the only implementation of the update.

Mean-shift flow: optional bias-free `Dense(projection_dim)`, then `mean_shift_iterate` from `mean_shift_ops.py` for `num_steps` damped steps on `(B, N, D)` points with `h = clip(exp(log_bandwidth), 1e-2, 1e2)`; a keep mask `(B, N)` removes masked points as keys. `assign_clusters(shifted, merge_radius, mask=None)` turns converged points into labels in NumPy, outside the graph; masked points get `-1`.

RBF flow: `pairwise_squared_distance(inputs, centers)`, times `softplus(gamma_raw)`, then `basis`: `exp(-min(x, 50.0))` or `normalized`: `softmax(-x)`. Repulsion loss added via `add_loss` when `units > 1 and repulsion_strength > 0` and training.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public surface | `__all__` has 14 names: `RBFLayer`, `KMeansLayer`, `GMMLayer`, `MeanShiftLayer`, `EMeansLayer`, `assign_clusters`, `fit_emeans`, `resolve_emeans_recipe`, `MixtureType`, `MIXTURE_REGISTRY`, `create_mixture_layer`, `create_mixture_from_config`, `get_mixture_info`, `validate_mixture_config`. Base classes are not exported. |
| `base.py` | `_ClusterAxisMixin`, `BaseMixtureLayer`, `resolve_initializer_arg`, `resolve_prototype_initializer`, `OutputMode`, `Axis` | Holds the mixed-precision contract text. |
| `kmeans.py` | `KMeansLayer` | EMA codebook, `trainable=False` centroids and momentum buffer. |
| `gmm.py` | `GMMLayer` | Trainable means, log-variances, mixing logits, optional `covariance_factors`. |
| `radial_basis_function.py` | `RBFLayer` | Trainable centers and `gamma_raw`. |
| `mean_shift_ops.py` | Stateless mean-shift functions | Not exported from `__init__`, not registered; float64 oracle in `tests/test_layers/test_mixtures/mean_shift_oracle.py`. Masking takes the row maximum over kept logits only (no sentinel, so a tiny bandwidth cannot let a masked key win); distances and Gaussian logits are centred by a stop-gradient key mean (the kept-key mean under a mask), so logits are defined up to a per-query constant. |
| `mean_shift.py` | `MeanShiftLayer`, `assign_clusters` | Plain `keras.layers.Layer`; one scalar `log_bandwidth` weight when learnable; honours a `(B, N)` keep mask. |
| `emeans_ops.py` | Stateless e-means operations and recipe laws | Not registered; only `resolve_emeans_recipe` is re-exported. Port of faiss `contrib/e_means` at `fc1095a9314f` (MIT notice in the header); its docstring lists the deviations. float64 NumPy oracle in `tests/test_layers/test_mixtures/emeans_oracle.py`. |
| `emeans.py` | `EMeansLayer`, `fit_emeans` | Hard assignment, `trainable=False` state, own `save_own_variables` / `load_own_variables` for the revival random stream. |
| `factory.py` | `MIXTURE_REGISTRY`, validation, creation | Non-strict on unknown kwargs (warns, drops). |

## Public interface

Registration: `@register_dl_technique("dl_techniques.layers.mixtures.<module>")` on each concrete layer (`emeans`, `gmm`, `kmeans`, `radial_basis_function`). `BaseMixtureLayer` is not registered on purpose. `MeanShiftLayer` registers as `dl_techniques.layers.mixtures.mean_shift`.

`RBFLayer(units, gamma_init=None, repulsion_strength=0.1, min_distance=1.0, center_initializer='uniform', center_constraint=None, trainable_gamma=True, safety_margin=0.2, center_regularizer=None, gamma_regularizer=None, output_mode='basis', **kwargs)`. Output `(batch, ..., units)`. `VALID_OUTPUT_MODES = {'basis','normalized'}`. Properties `gamma`, `center_positions`, `width_values`.

`KMeansLayer(n_clusters, temperature=0.1, momentum=0.9, centroid_lr=0.1, repulsion_strength=0.1, min_distance=1.0, output_mode='assignments', cluster_axis=-1, centroid_initializer='orthonormal', centroid_regularizer=None, random_seed=None, **kwargs)`. `VALID_OUTPUT_MODES = {'assignments','mixture'}`. Property `cluster_centers`. Method `reset_centroids(new_centroids=None)` (also zeroes the momentum buffer).

`GMMLayer(n_components, temperature=1.0, isometric_regularizer_strength=0.01, variance_floor=1e-3, output_mode='assignments', cluster_axis=-1, mean_initializer='orthonormal', log_variance_initializer='zeros', mean_regularizer=None, random_seed=None, covariance_type='diagonal', covariance_rank=1, factor_initializer='glorot_uniform', mixture_parameterization='softmax', mixture_coordinate_radius=2.0, **kwargs)`. `VALID_OUTPUT_MODES = {'assignments','mixture'}`. Properties `component_means`, `component_variances`, `mixture_weights`. Method `reset_parameters(new_means=None)`.

`MeanShiftLayer(num_steps=5, bandwidth=1.0, learnable_bandwidth=True, blurring=True, step_size=1.0, kernel='gaussian', use_projection=False, projection_dim=None, return_affinity=False, **kwargs)`. Input `(B, N, D)` (`D` static), optional `mask=(B, N)` keep mask; output `(B, N, D')` with `D' = projection_dim` when `use_projection` else `D`, or `(shifted, affinity (B, N, N))` with `return_affinity` (last-step weights, rows sum to 1). `VALID_OUTPUT_MODES = frozenset()`. `assign_clusters(shifted, merge_radius, mask=None)` is a NumPy function, eval-only and not differentiable: greedy radius merging in point-index order (labels depend on the order of the points), the center of a cluster is the converged point that opened it; optional keep mask `(N,)` or `(B, N)` matching the leading axes (else `ValueError`), masked points get `-1` and never open or join a cluster; returns int labels `(N,)` or `(B, N)`.

`EMeansLayer(n_clusters, alpha0, total_steps, unused_threshold=None, spherical=False, assignment_block=4096, output_mode='assignments', cluster_axis=-1, centroid_initializer='orthonormal', random_seed=None, **kwargs)`. `VALID_OUTPUT_MODES = {'assignments','mixture','indices'}`. Property `cluster_centers` (unit rows when spherical). Methods `begin_closing_pass()`, `finalize()` (raises without an active closing pass), `reset_centroids(new_centroids)` (argument required; also resets usage, step and the accumulators, not the revival stream). `unused_threshold=None` resolves at `build()` to 0.1, or to 0 (revival off) when there are at most 2 features.

`fit_emeans(x, k, nepochs=5, batch_law='auto', batch_size=None, alpha0=None, unused_threshold=None, spherical=False, max_points_per_centroid=None, seed=1234, assignment_block=4096) -> (layer, labels, info)`. `x` is `(n, d)`; `layer` is in `indices` mode; `labels` is int64 `(n,)` from the closing pass, `-1` for a row that pass did not visit; `info` has `recipe` and `objective` (float64, one entry per epoch). TensorFlow-only driver.

`resolve_emeans_recipe(n, k, d, nepochs=5, batch_law='auto', batch_size=None, alpha0=None, unused_threshold=None) -> dict` with keys `batch_size`, `alpha0`, `alpha0_source`, `batch_law`, `batch_law_reason`, `steps_per_pass`, `epoch_rows`, `epoch_steps`, `total_steps`, `unused_threshold`. Raises `ValueError` on `n < k`, on a run with no update and on an unknown law.

Constructor validation (raises `ValueError`): every layer exposes a `validate_config(**kwargs)` classmethod that checks ONLY the keys it is given and returns them coerced; `__init__` calls it with the named arguments and the factory calls it with the caller's keys, so there is one rule. The value contract is `utils.validation`: `bool` refused for every numeric argument, any `numbers.Integral` / `numbers.Real` accepted and coerced to a builtin `int` / `float`, NaN and infinity refused. Ranges: `temperature > 0`; K-means `momentum in [0,1)`, `centroid_lr in (0,1]`, `min_distance > 0`; GMM `variance_floor > 0`, `isometric_regularizer_strength >= 0`, `mixture_parameterization in {'softmax','square_root'}`, `mixture_coordinate_radius > 0` and equal to 2.0 under `softmax`, `covariance_type in {'diagonal','low_rank'}`, `covariance_rank` positive int; RBF `gamma_init` (if given) `> 0`, `safety_margin >= 0`, `trainable_gamma` a bool; e-means `alpha0 in (0, 1]`, `unused_threshold` None or `>= 0`, `spherical` a bool, `random_seed` None or an integer, `total_steps` and `assignment_block` positive ints; mean shift `bandwidth` in `[0.01001, 99.9]`, `step_size in (0, 2)`, `kernel in {'gaussian', 'vmf'}`, the four flags are bools, `projection_dim` a positive int whenever it is given and not None (and required when `use_projection`). Counts (`units`, `n_clusters`, `n_components`, `num_steps`) are positive `numbers.Integral`, so numpy ints pass and `2.5` does not.

Factory (`factory.py`):

- `MixtureType = Literal['rbf','kmeans','gmm','mean_shift','emeans']` (5 keys).
- `MIXTURE_REGISTRY: Dict[str, Dict]` with keys `class`, `description`, `required_params`, `optional_params` (constructor defaults), `use_case`. Required: `rbf` -> `['units']`, `kmeans` -> `['n_clusters']`, `gmm` -> `['n_components']`, `mean_shift` -> `[]`, `emeans` -> `['n_clusters', 'alpha0', 'total_steps']`.
- `create_mixture_layer(mixture_type, name=None, **kwargs) -> keras.layers.Layer`. Calls `validate_mixture_config`, merges registry defaults then kwargs, filters to `required | optional | _KERAS_BASE_PARAMS`, builds the class. Any `TypeError`/`ValueError` is re-raised as a `ValueError` with the type, required params, provided params and original message.
- `create_mixture_from_config(config)` pops `'type'` from a copy and calls `create_mixture_layer`. Raises `ValueError` if not a dict or no `type`.
- `get_mixture_info()` returns `copy.deepcopy(MIXTURE_REGISTRY)`.
- `validate_mixture_config(mixture_type, **kwargs)` checks: `mixture_type` is a `str`; the type is known; required params are present; `output_mode` is in `mixture_info['class'].VALID_OUTPUT_MODES` (BEFORE the keyword filter, so `mean_shift` refuses every `output_mode` rather than dropping it); then it filters the keywords to `required | optional | _KERAS_BASE_PARAMS` and calls `cls.validate_config(**filtered)`. There are no factory-side range tables any more: the layer's own validator is the single rule. A keyword of another type is therefore warned and dropped (D-009), and a bad value raises the constructor's message.
- `_KERAS_BASE_PARAMS = {'name','dtype','trainable','activity_regularizer','autocast'}` are always forwarded.

## Data shapes

| Layer | Weight | Shape | Trainable |
| --- | --- | --- | --- |
| `RBFLayer` | `centers` | `(units, D)` | yes (`center_constraint` / `center_regularizer` apply) |
| | `gamma_raw` | `(units,)` | `trainable_gamma` |
| `KMeansLayer` | `centroids` | `(n_clusters, D)` | no |
| | `centroid_momentum` | `(n_clusters, D)` | no |
| `EMeansLayer` | `centroids` | `(n_clusters, D)` | no; unnormalized also when `spherical`, after the first update |
| | `usage` | `(n_clusters,)` | no; starts at `2^-16` |
| | `step` | `()` int64 | no |
| | `pass_sums` / `pass_counts` | `(n_clusters, D)` / `(n_clusters,)` int64 | no; written only during a closing pass |
| | `closing_active` | `()` int64, 0 or 1 | no |
| | revival stream (`seed_generator.state`) | | not an `add_weight`; saved under the key `revival_rng` |
| `MeanShiftLayer` | `log_bandwidth` | `()` | yes; exists only when `learnable_bandwidth` |
| | `projection/kernel` | `(D, projection_dim)` | yes; exists only when `use_projection` (no bias) |
| `GMMLayer` | `means` | `(n_components, D)` | yes |
| | `log_variances` | `(n_components, D)` | yes |
| | `mixture_logits` (variable `mixture_coordinates` under `square_root`, on the same attribute) | `(n_components,)` | yes (`SphereConstraint` under `square_root`) |
| | `covariance_factors` | `(n_components, D, covariance_rank)` | yes; exists only for `covariance_type='low_rank'` |

`D` is the product of the sizes of the cluster axes (K-means, GMM, e-means) or the last input dim (RBF; must be statically known).

Output shapes (`compute_output_shape` in the mixin): `assignments` replaces the cluster axes by one axis of size K at the position of the first cluster axis; `mixture` returns the input shape. `EMeansLayer` overrides it for `indices`: every cluster axis is dropped and `compute_output_spec` declares int32.

`get_config()` keys: MeanShiftLayer adds `num_steps, bandwidth, learnable_bandwidth, blurring, step_size, kernel, use_projection, projection_dim, return_affinity`. RBF adds `units, gamma_init, repulsion_strength, min_distance, center_initializer, center_constraint, trainable_gamma, safety_margin, center_regularizer, gamma_regularizer, output_mode`. K-means adds `n_clusters, temperature, momentum, centroid_lr, repulsion_strength, min_distance, output_mode, cluster_axis, centroid_initializer, centroid_regularizer, random_seed`. GMM adds `n_components, temperature, isometric_regularizer_strength, variance_floor, output_mode, cluster_axis, mean_initializer, log_variance_initializer, mean_regularizer, random_seed, covariance_type, covariance_rank, factor_initializer, mixture_parameterization, mixture_coordinate_radius`. E-means adds `n_clusters, alpha0, total_steps, unused_threshold, spherical, assignment_block, output_mode, cluster_axis, centroid_initializer, random_seed`. Each layer has a `from_config` that deserializes initializers, regularizers (and the RBF constraint); the string `'orthonormal'` is kept as a string.

## Invariants and constraints

- Two forms of the cluster axis. `_cluster_axis_arg` is the constructor value (negatives kept, never mutated); `get_config()` and `compute_output_shape()` use it, because `compute_output_shape` can run before `build()`. `cluster_axis` is rewritten by `_setup_cluster_axes()` in `build()` to positive and sorted, always re-derived from `_cluster_axis_arg` so a second `build()` is idempotent. `_init_cluster_axis` must `list()`-copy so the two do not alias. Do not conflate them. Both normalization sites call the one pure `normalize_cluster_axes(axis_arg, rank)`; do not reintroduce a second copy of the negative-to-positive step.
- Cluster-axis intake: `_coerce_cluster_axis` accepts one `numbers.Integral` (never `bool`) or a non-empty sequence of them, and coerces each to a builtin `int`. Axis 0 raises `ValueError` in `normalize_cluster_axes`. The check runs after negative-to-positive normalization and before the range check; without it, clustering over the batch leaks values across samples. A duplicate axis and an out-of-range axis are refused by the same function, and `compute_output_shape()` calls it too, so a bad axis never reaches `call`.
- `_reshape_output` inverts the forward layout with a `transpose`, never a bare `reshape`. The `assignments` and `mixture` branches compute different permutations; do not merge them. Both are identity on the last-axis fast path.
- The non-feature axis lengths come from the live tensor (`leading`), not from `original_shape`, because `original_shape` can hold `None` for a variable-length model.
- Subclasses of `BaseMixtureLayer` must set `output_mode`, call `_init_cluster_axis(cluster_axis)` in `__init__`, call `_setup_cluster_axes()` in `build()`, set `feature_dims` and `non_feature_dims` there, and implement `call` and the `_n_prototypes` property. `_n_prototypes` is only a naming seam over `n_components` / `n_clusters`; do not rename the public attributes (they are config keys and registry params).
- `MeanShiftLayer`: the bandwidth is stored as `log h`, clipped to `[1e-2, 1e2]` after `exp`, so it stays positive; the constructor refuses a `bandwidth` outside `[0.01001, 99.9]` (the module constants `_MIN_BANDWIDTH`, `_MAX_BANDWIDTH` and `_BANDWIDTH_MARGIN`), because at a clip end the learnable bandwidth has exactly zero gradient; the weight is `autocast=False` and created with a `Constant` initializer. The projection `Dense` runs in the accumulation dtype and the iteration runs in at least float32; only the returned tensors are cast to the compute dtype. `num_steps >= 1` (the zero-step identity is `mean_shift_ops.mean_shift_iterate(..., num_steps=0)`). A masked query row is computed and finite; callers ignore it. The layer declares `supports_masking = True` and implements `compute_mask`, so a mask attached upstream survives to the output (`(mask, None)` with `return_affinity`); without it Keras warned that the layer destroys the mask. `assign_clusters` must stay outside any `tf.function` or training step.
- Mixed precision: every prototype weight is created with `autocast=False` and `dtype=self.dtype`; every `call` casts inputs to `variable_dtype` first and the result to `compute_dtype` last. RBF follows this too even though it is outside the base class.
- `resolve_initializer_arg` keeps the string `'orthonormal'` (it is not a Keras alias). `resolve_prototype_initializer` (at `build()`) turns the alias into `OrthonormalInitializer(seed)` when `count <= feature_dims`, else logs a warning and uses `GlorotNormal(seed)`. Detection uses `isinstance`, not a class-name check. An `OrthonormalInitializer` INSTANCE (or subclass) that fits is returned UNCHANGED (the caller's `gain`, `seed` and class survive); any other initializer is returned unchanged unless it is seedless and the layer passed `random_seed`, in which case it is rebuilt with that seed for the weight only -- the stored constructor value is never rewritten, so `get_config()` is unaffected.
- K-means `call` computes `output` before `_update_centroids`, so `assignments` and the `mixture` reconstruction use the same pre-update centroids. Do not reorder. A frozen layer (`trainable=False`) skips the update entirely, the Keras convention for a frozen stateful layer; RBF and GMM skip their `add_loss` for the same reason.
- K-means update (`_update_centroids`): `alive = cluster_mass > _MIN_CLUSTER_MASS (1e-6)`; `update = alive * (target - c) + repulsion`; `m = momentum*m + (1-momentum)*update`; `c += centroid_lr * m`. Repulsion is not gated by `alive`. The target divides by `cluster_mass + _MASS_EPSILON` and the repulsion uses `_REPULSION_EPSILON`: both are MODULE CONSTANTS at 1e-7, never `keras.config.epsilon()`, which is a mutable process global (`keras.config.set_epsilon(1e-4)` would put back the origin drag D-006 removed). `_compute_repulsion_forces` returns `zeros_like(centroids)` without reading the centroids when `repulsion_strength == 0`. Repulsion separates NEAR-coincident centroids only; an exactly coincident pair is a fixed point. Do not raise `_MIN_CLUSTER_MASS` toward 1e-3 (it freezes large codebooks at small batch). Centroids must stay `trainable=False` or an optimizer double-updates them.
- E-means output before update: `call` takes one `_readout()` snapshot and uses it for both the assignment and the output. Do not read `centroids` again for the output.
- E-means state reads that must survive a later assign use `keras.ops.copy`. On Keras 3.8 `keras.ops.convert_to_tensor(variable)` returns the Variable itself, so in eager it is not a snapshot (a graph-only test does not catch it).
- E-means `step` and `pass_counts` are int64 (a float counter stalls). The schedule is a host float64 table gathered by step; an in-graph `cos` differs under XLA in the last ulp. `replace` (`alpha == 1`) is decided on the float64 value.
- E-means revival is computed only on cadence steps, inside a `keras.ops.cond` that holds the pure computation; the uniform draw and the state restore are variable writes and stay outside it. The `SeedGenerator` state is restored unless a split is committed, so evaluation, a symbolic `training=False`, off-cadence steps and cadence steps with nothing to split leave the stream where it was.
- E-means saves the revival stream itself (`save_own_variables` / `load_own_variables`, key `revival_rng`): Keras 3.8 does not save `SeedGenerator` state. A store without the key is refused. `get_config()` must return `cluster_axis` as a plain `list` (a TrackedList makes the config fail to deep-copy).
- E-means assignment uses its own `assign_blockwise` (one centring frame per call, argmin before the clamp, rows scored in pieces of `_ASSIGNMENT_CHUNK_ROWS`) and `normalize_rows`. Do not substitute `mean_shift_ops.pairwise_sq_dist` or `utils.tensors.l2_normalize`; both were checked and do not reproduce the reference. Ties go to the lowest index only up to float rounding, so tie tests must use data on which every score is exact.
- Training gating uses `resolve_training_factor`; the python-float path is the exact unmasked path, a tensor path multiplies the loss or masks both assigns. Never coerce a symbolic `training` to a bool.
- GMM variances: `clip(exp(log_variances), variance_floor, 1e6)`; the `1e6` ceiling (`_VARIANCE_CEILING`) is not configurable on purpose. The low-rank density uses one Cholesky of `I + U^T diag(1/d) U` for both log-det and the quadratic form via `keras.ops.linalg.solve_triangular`; do not swap to `slogdet`. The guard is `test_low_rank_matches_dense_reference` in `test_gmm.py`; do not loosen its tolerance if it fails.
- GMM `mixture_parameterization='square_root'`: `pi = u**2 / sum(u**2)` through `activations.square_root_simplex`, `u` kept at norm `mixture_coordinate_radius` by `SphereConstraint`. `GMMLayer` takes `utils.weight_parameterization.WeightParameterizationTag`, so a weights file saved under one parameterization is refused by the other.
- GMM isometric loss reads `log_variances` only, in both covariance modes. Under `low_rank` it regularizes the residual diagonal, not the total covariance. Do not add a term over the factors. Only an `info` log is emitted for `low_rank` with strength > 0.
- GMM `reset_parameters()` re-runs `factor_initializer` for `covariance_factors` (not zeros, which is an untrainable point) AND re-runs `log_variance_initializer` for `log_variances` (zeroing it ignored an explicit initializer); `mixture_logits` is zeroed under `softmax` and set to `mixture_coordinate_radius * sqrt(1/K)` under `square_root` (an all-zero row of coordinates reads uniform but has zero gradient). Both reset methods accept any array-like through `BaseMixtureLayer._coerce_reset_value`, which converts before the shape check. No-arg resets in GMM and K-means must stay unseeded (`keras.random.normal` with an int seed is stateless and would repeat), and both use `base._RESET_PROTOTYPE_SCALE`.
- RBF: `gamma_init` default is resolved in `build()` into `_gamma_init_resolved` (build-time state, never serialized): explicit float, else `1.0` for `normalized`, else `1/D`. Do not use `1/sqrt(D)`, do not move it to `__init__`. The `50.0` clip (`_EXP_CLIP_MAX`) applies to `basis` only; do not feed a clipped value to the `normalized` softmax and do not normalize by division or after the dtype cast (float16 NaN). Inverse-softplus init is `log(expm1(g))`, or `g` itself above `_SOFTPLUS_LINEAR_THRESHOLD = 20.0`.
- RBF repulsion loss: `repulsion_strength * sum(offdiag penalty) / (units*(units-1))`, threshold `min_distance * (1 + safety_margin)`, sqrt epsilon `_REPULSION_SQRT_EPSILON = 1e-7` (not the Keras global). No per-dimension multiplier.
- `output_mode` sets are per class (`VALID_OUTPUT_MODES`) and must stay separate. Never form a union or move them to a shared base: the factory would reject RBF's `basis` / `normalized`.
- The `MixtureType` Literal and `MIXTURE_REGISTRY` keys must name the same set. `_check_registry_literal_consistency` runs at import and raises `RuntimeError` otherwise (a real raise, not `assert`).
- `optional_params` in the registry must mirror constructor defaults exactly, including `output_mode` for RBF and `gamma_init: None`. Omitting a parameter makes the factory filter silently drop it, and `test_factory_registry_drift.py` goes red.
- `get_mixture_info()` must stay a deep copy; a shallow copy lets callers mutate defaults process-wide.
- `MIXTURE_REGISTRY` is frozen with the read-only `_FrozenDict` / `_FrozenList` subclasses, so an assignment to the registry, to an entry, to `optional_params` or to `required_params` raises `TypeError`. They are real `dict` / `list` subclasses on purpose: the repo-wide drift guard asserts `isinstance(optional_params, dict)`, and `copy.deepcopy` of a `MappingProxyType` raises. `__deepcopy__` returns plain containers, so `get_mixture_info()` hands out ordinary dicts and lists.

## Dependencies

Internal:

- `dl_techniques.utils.logger.logger` (warnings and info).
- `dl_techniques.utils.keras_registration.register_dl_technique`.
- `dl_techniques.utils.tensors`: `resolve_training_factor` (K-means, GMM, RBF, e-means), `pairwise_squared_distance` (K-means, RBF).
- `dl_techniques.utils.validation`: the shared argument checks behind every `validate_config`, `assign_clusters`, `fit_emeans` and `resolve_emeans_recipe`.
- `dl_techniques.initializers.orthonormal_initializer.OrthonormalInitializer` (`base.py`).
- `gmm.py` also imports `constraints.sphere_constraint`, `initializers.square_root_simplex_initializer`, `utils.weight_parameterization` and `layers.activations.square_root_simplex`.

External: `keras` (all math through `keras.ops`), `numpy` (`np.prod` in `base.py`; `np.log` / `np.expm1` / `np.pi` in `gmm.py` and `radial_basis_function.py`; host-side schedule table, recipe and fitter loop in `emeans_ops.py` / `emeans.py`), `tensorflow` (imported inside `fit_emeans` only, for its `tf.function`).

## Failure modes

- Reading build-derived attributes (`feature_dims`, `non_feature_dims`, `original_shape`, `input_rank`) before `build()` fails with a `TypeError` on the `None` placeholders. Only `compute_output_shape` is safe pre-build.
- `build()` with fewer than 2 input dims raises `ValueError` (the four prototype layers); `MeanShiftLayer.build` needs exactly rank 3 with a static last dim. RBF also raises if the last dim is `None`. K-means, GMM and e-means raise `ValueError` for a cluster axis equal to 0 or out of range, or for an input shape where the cluster axes have `None` size (`_compute_feature_dims`).
- Orthonormal init with `count > feature_dims` falls back to Glorot normal with a logged warning, not an error.
- GMM `low_rank` with `covariance_rank >= feature_dims` logs a warning and still builds.
- `reset_parameters` / `reset_centroids` raise `ValueError` if unbuilt or if the supplied tensor has the wrong shape.
- `centroid_regularizer` set on K-means: warning only; `layer.losses` stays empty.
- RBF `basis` with non-standardized input or large `D`: gradients go to exactly zero or below useful size, no error. RBF `normalized` can produce NaN only on float32 overflow of the unclipped exponent (`D * gamma * max|x|^2 > 3.4e38`).
- Factory: unknown type, missing required param, bad range or bad `output_mode` raise `ValueError` (wrapped with context). Unknown extra kwargs are only logged as a warning and dropped.
- K-means and e-means under multi-replica `tf.distribute`: centroids diverge per replica (no all-reduce).
- E-means skips non-finite rows: they are labelled 0 and add nothing to the sums, the counts or the closing mean; `fit_emeans` raises `ValueError` on them.
- `EMeansLayer` refuses a pure `float16` / `bfloat16` policy at `build()` and `autocast=True` at construction. It gives no gradient to the input. `get_weights()` / `set_weights()`, the legacy `.h5` format and `clone_model` do not carry the revival stream. Setting `trainable = False` after a train function was traced takes effect at the next `compile()`. Under XLA the revival draws differ from eager.
- Masks are ignored by `RBFLayer`, `KMeansLayer`, `GMMLayer` and `EMeansLayer`. `MeanShiftLayer` honours a `(B, N)` keep mask passed as `mask=` and propagates one attached upstream; a batch row with no kept point gets uniform weights, so its output is the plain mean.

## Working here

- Style: Sphinx/reST docstrings (`:param:` / `:type:` / `:raises:`), `import keras` and qualify (`keras.ops.*`), no raw TensorFlow (the one exception is the host-side loop in `fit_emeans`), logging through `dl_techniques.utils.logger`. Match the file you edit.
- Adding a mixture layer: put it in its own module, decorate with `@register_dl_technique("dl_techniques.layers.mixtures.<module>")`, give it `VALID_OUTPUT_MODES`, `get_config` / `from_config`; subclass `BaseMixtureLayer` only if it truly uses `cluster_axis`. Then add the type to `MixtureType`, to `MIXTURE_REGISTRY` (class, description, `required_params`, `optional_params` mirroring the constructor, `use_case`), to the imports in `factory.py`, and to `__init__.py` imports and `__all__`. Add tests under `tests/test_layers/test_mixtures/`. The registry and Literal are public API; renaming or removing a key is breaking.
- Adding a constructor parameter: update `get_config`, `from_config` if it needs deserialization, the factory `optional_params`, and the docstring together.
- A K-means or GMM change that touches axis handling: run the tests in `test_kmeans.py`, `test_gmm.py` and the two `test_the_*` files, which use `cluster_axis_oracle.py`.
- Run only this package's tests (the full suite takes about 1.5 hours):

```bash
.venv/bin/python -m pytest tests/test_layers/test_mixtures/ tests/test_layers/test_factory_registry_drift.py -q
```

- A `rbf_protonet` change that touches the RBF layer should also run `tests/test_models/test_rbf_protonet/`.
