# e-means: Integration Research & Plan

Date: 2026-11-11. Status: implemented 2026-12-17 (phases 0 to 5), see [Implementation status and deviations](#implementation-status-and-deviations). Sections 0 to 8 are the plan as written before the code.
Sources: arXiv 2611.09501 (Bessa, Mazare, Szilvasy, Touvron, Picard, Douze, Jegou); faiss `contrib/e_means/{README.md,base.py,e_means.py,e_means_torch.py,e_means_spherical.py}` (CuTe/Triton/quantizer/distributed/IVF files read for scope only).
Normative guides: `research/2026_keras_custom_models_instructions_v2.md`, `AGENTS.md`, `src/dl_techniques/AGENTS.md`, `src/dl_techniques/layers/AGENTS.md`, `src/dl_techniques/layers/mixtures/AGENTS.md`.
License note: reference code is MIT (Meta). Ported files keep a "Portions Copyright (c) Meta Platforms, Inc. and affiliates" MIT notice. No Claude attribution anywhere.

## 0. Context and scope

e-means is a mini-batch k-means with EMA centroid updates, a cosine step schedule, donor-split revival of dead clusters, a last-epoch closing mean, and two fitted scaling laws that set batch size and initial step from (n, k, T). It reaches Lloyd@25 loss in 1.4 to 2.6 epochs.

`src/dl_techniques/layers/mixtures/` already holds `KMeansLayer` (soft assignment, momentum + repulsion EMA, no schedule, no revival, no closing mean). e-means is a different algorithm, not a patch of it, so it lands as a new mixture layer plus a pure-ops module plus a fitter.

Port scope: the reference is torch/faiss/CuTe/Triton. We port the algorithm and recipe, in `keras.ops` only, TF 2.18 / Keras 3.8. We do not port GPU kernels, quantizers, faiss, torch, distributed, sharded-centroid or IVF code.

Files created on implementation:

| Path | Role |
|---|---|
| `src/dl_techniques/layers/mixtures/emeans_ops.py` | stateless ops: recipe laws, schedule, blockwise assign, batch stats, EMA update, revival, closing mean, normalize |
| `src/dl_techniques/layers/mixtures/emeans.py` | `EMeansLayer` and the `fit_emeans` driver |
| `src/dl_techniques/layers/mixtures/factory.py` | add key `emeans` (registry, `MixtureType` Literal, import) |
| `src/dl_techniques/layers/mixtures/__init__.py` | export `EMeansLayer`, `fit_emeans`, `resolve_emeans_recipe` |
| `src/dl_techniques/layers/mixtures/README.md`, `AGENTS.md`, `layers/AGENTS.md` | update hard-coded counts (4 keys -> 5, 11 exports -> new count) |
| `tests/test_layers/test_mixtures/test_emeans.py`, `test_emeans_ops.py`, `emeans_oracle.py` (no `test_` prefix), single-claim guards | tests |

## 1. What e-means is

Maintain per-cluster EMA count N_j and EMA sum S_j; the centroid is c_j = S_j / N_j.

```
N_j <- (1-a) N_j + a n_j        n_j, s_j = batch count and sum of points assigned to j
S_j <- (1-a) S_j + a s_j
c_j  = S_j / N_j
```

Components beyond plain EMA k-means:

| Component | Rule | Reference |
|---|---|---|
| Step schedule | a(t) = a0 (0.1 + 0.9 * 0.5 (1 + cos(pi t / M))), M = total updates, clamped at t = M | `base._scheduled_alpha` |
| Revival | every 5 updates, clusters with N_j < 0.1 mean(N) are rebuilt by splitting a donor drawn without replacement with prob proportional to N; donor and child get c * (1 +- delta * sign), sign alternates per coordinate, delta = 1e-4; N halved between them | `_choose_splits`, `_apply_splits` |
| Closing mean | last epoch records sums and counts per cluster; at the end each nonempty centroid is set to the exact mean of its last-epoch points, empty ones keep position | `finalize` |
| Batch law | B = C_B k^0.1347 n^0.8765 T^0.8133, nearest power of two, capped (throughput C_B = 0.035134; quality C_B = 0.00439175, about 8x smaller B) | `base._BATCH_LAWS` |
| Step law | a0 = 0.8244 k^-0.4617 B^0.9003 n^-0.4498 T^-0.1057, clamped to [1e-4, 1] | `base._ALPHA_LAW` |
| Auto defaults | quality law when d <= 16, throughput otherwise; revival off when d <= 2 | `_AUTO_QUALITY_MAX_D`, `_NO_REVIVAL_MAX_D` |
| Init | random rows without replacement; N_j = 2^-16 so the init carries negligible weight (paper says 1e-10; code uses 2^-16, we follow the code) | `_INIT_USAGE` |
| Spherical | centroids read out as unit vectors, assign by max dot product, closing mean renormalized; objective sum(2 - 2 sim) | `e_means_spherical.normalize_into` |

Laws were fit on DEEP only (d = 96). Law constants in the shipped code differ from the paper's Table 2 (the code says so). We copy the code constants, and record the discrepancy in the ops module docstring.

Epoch plan (`base._epoch_rows`): floor(T) - 1 full passes, an optional fractional prefix pass, then a full final pass (the closing pass). Fractional T is supported; T < 1 only contributes the prefix.

## 2. Math and ops required (all `keras.ops`)

| Need | Op | Note |
|---|---|---|
| Distances | `pairwise_squared_distance` (`utils/tensors.py`) or the dot form ||c||^2 - 2 x.c | reuse; do not reimplement |
| Nearest centroid without a B x k matrix at large k | python loop over static centroid blocks keeping running (min score, argmin) | k and block size are static, so graph-safe |
| Counts and sums | `keras.ops.segment_sum(data, ids, num_segments=k)` | float32 accumulation |
| EMA update | masked arithmetic on (k,) and (k, d) | `ops.where(n > 0, ..., c)`; no boolean indexing |
| Revival | Gumbel top-k on donors: key = log N - log(-log u), u from `keras.random.SeedGenerator` | fixed shapes: rank unused clusters with `cumsum(unused) - 1`, pair rank r with r-th best donor if r < n_donors, apply with `ops.where` and a scatter via `segment_sum` |
| Revival cadence | compute the pure revival result every step, select with `ops.where((step + 1) % 5 == 0, new, old)` | no `ops.cond` around variable assigns; cost O(k log k + k d) per step, small next to B k d assignment |
| Identical donor and child (zero centroid) | nudge coordinate 0 of the child to the neighbouring float (`_separate_splits`); in ops, add `eps * sign` fallback where donor == child | pin with a test |
| Schedule | `ops.cos` on a float step variable | step is a float32 variable, not a python int |
| Spherical readout | max-abs prescale, then L2 normalize, zero stays zero (`normalize_into`) | same op reused for init and closing |
| Row gather | `ops.take(x, idx, axis=0)` | not `take_along_axis` (BroadcastArgs XLA retrace trap) |

Precision rule from the paper (eq. 9 to 11): the centroid norm and the dot product must come from the same cast operands. If assignment runs in `compute_dtype` (bf16/fp16), cast centroids once and compute norms from that cast tensor; sums, counts, N, S and the objective stay float32 (`autocast=False`).

## 3. Reuse inventory (factory first)

| Need | Existing | Path |
|---|---|---|
| Cluster-axis plumbing, `output_mode` validation, initializer resolving | `BaseMixtureLayer`, `_ClusterAxisMixin`, `resolve_initializer_arg`, `resolve_prototype_initializer` | `layers/mixtures/base.py` |
| `training` as 0/1 factor, graph-safe | `resolve_training_factor` | `utils/tensors.py` |
| Pairwise distances | `pairwise_squared_distance` | `utils/tensors.py` |
| Non-trainable state conventions (`trainable=False, dtype=self.dtype, autocast=False`, in-`call` `.assign`) | `KMeansLayer` | `layers/mixtures/kmeans.py` |
| Stateless-ops + thin-layer split | `mean_shift_ops.py` + `mean_shift.py` | `layers/mixtures/` |
| Positive-int/float validators | `positive_int`, `positive_float` | `utils/validation.py` |
| Registration | `register_dl_technique("dl_techniques.layers.mixtures.emeans")` | `utils/keras_registration.py` |
| Initializer cloning | `clone_initializer` | shared initializer family |
| Logging | `dl_techniques.utils.logger` | no `print` |

Adjacent code, not reused, not duplicated:

- `KMeansLayer`: soft assign, momentum + repulsion. Stays as is. e-means is hard-assign with a scheduled EMA ratio. The docs get a comparison row.
- `VectorQuantizer`, `VectorQuantizerRotationTrick` (generative): codebook for VQ-VAE with commitment loss. Not wrapped by the mixtures factory. e-means could later seed `warm_start_codebook` (today sklearn MiniBatchKMeans); out of scope here, see section 6.

## 4. What must be newly written

### 4.1 `emeans_ops.py` (stateless, no layer state)

- `resolve_emeans_recipe(n, k, d, nepochs=5, batch_law="auto", batch_size=None, alpha0=None, unused_threshold=None)` returns a frozen dict: batch_size, alpha0, steps_per_pass, epoch_rows, epoch_steps, total_steps, batch_law resolved plus reason, unused_threshold resolved. Pure Python, mirrors `base._resolve_recipe`, `_epoch_rows`, `_round_power_of_two`, `_step_law`, `_resolve_batch_law`, `_resolve_unused_threshold`. Note the intentional asymmetry: throughput caps at `round_pow2(n/2)`, quality caps at `n // 2`.
- `scheduled_alpha(alpha0, step, total_steps)`: tensor-safe cosine.
- `assign_blockwise(x, centroids, block, spherical)` returns (score, labels); scores in model units.
- `batch_statistics(x, labels, k)` returns sums (k, d), counts (k,).
- `ema_update(c, N, sums, counts, alpha)`: the ratio form `c += (alpha n / N_new)(s/n - c)` for n > 0, N_new = (1 - alpha) N + alpha n; the alpha == 1 case handled by `weight == 1 -> mean`.
- `revive_unused(c, N, key, threshold, epsilon)` returns (c, N, n_split).
- `closing_mean(pass_sums, pass_counts, c, spherical)`.
- `normalize_rows(x)`.

### 4.2 `EMeansLayer(BaseMixtureLayer)`

Registered key `dl_techniques.layers.mixtures.emeans`. Constructor: `num_clusters, alpha0, total_steps, unused_threshold=None, check_unused_every=5, split_epsilon=1e-4, init_usage=2**-16, spherical=False, assignment_block=4096, closing_mean=True, centroid_initializer, output_mode, seed, **base`. Resolved recipe values (alpha0, total_steps, unused_threshold) are plain constructor args so `get_config` round-trips; `EMeansLayer.from_recipe(recipe, **kw)` builds from `resolve_emeans_recipe`.

Variables (all `trainable=False, dtype=self.dtype, autocast=False`, created in `build()`, none assigned in `build()`):

- `centroids (k, d)`, `usage (k,)` initialized to `init_usage` through an initializer, `step ()` float, `pass_sums (k, d)`, `pass_counts (k,)`, `closing_active ()`, `SeedGenerator` state.
- `pass_sums` and `pass_counts` exist only when `closing_mean=True`.

`call(x, training=None)`:

1. flatten leading axes to (B, d) via the cluster-axis helpers, cast to `variable_dtype`;
2. assign against the current centroids (readout: normalized if spherical); compute output first, then update (same DECISION as `KMeansLayer`, do not reorder);
3. if training: `factor = resolve_training_factor(...)`; stats, closing accumulation gated by `closing_active`, EMA update with `scheduled_alpha(step)`, revival select, `step.assign_add(factor)`;
4. cast output to `compute_dtype`.

Methods: `begin_closing_pass()` (zero accumulators, set flag), `finalize()` (closing mean into centroids, clear flag), `reset_centroids(rows)`, `initialize_from_data(rows, seed)` (random rows, eager, outside `call`).

Outputs (`VALID_OUTPUT_MODES`, declared once on the class, the factory reads it): `assignments` (hard one-hot), `mixture` (quantized rows gathered from centroids), `indices` (int labels). Final set decided after reading `base.py`; it must stay a separate set per class (drift test).

Limitations stated in the docstring (same as `KMeansLayer`): replica-local update, invalid under multi-replica `tf.distribute`; masks ignored; revival uses a layer-owned `SeedGenerator`.

### 4.3 `fit_emeans(x, k, nepochs=5, ...)`

Host-side driver that reproduces `Emeans.train`: resolve recipe, init from random rows (seeded), build the layer from the recipe, per epoch shuffle (`_epoch_seed(seed, epoch)` derivation), batches of recipe size with a retained remainder, `begin_closing_pass()` before the last epoch, per-batch layer call under a `tf.function` wrapper, labels captured in the last epoch, `finalize()`. Returns `(centroids, labels)` plus the recipe and per-epoch objective. This is the single algorithm implementation: the layer is the engine, the driver only loops. Also `max_points_per_centroid` subsample (label -1 for dropped rows) and `assign(x)` for new rows.

### 4.4 Factory, exports, docs

`factory.py`: import, `MixtureType` Literal key `emeans`, registry entry with `class, description, required_params, optional_params, use_case`; `optional_params` mirrors constructor defaults exactly (`test_factory_registry_drift.py`). `_check_registry_literal_consistency` must pass. Update `README.md` (comparison table, e-means section), `AGENTS.md` (counts, key files, invariants), `layers/AGENTS.md` repeats.

## 5. Integration shape (house rules)

- `import keras`, qualify `keras.ops.*`; no raw TF in the forward path; Sphinx/reST docstrings; `from ...utils.logger import logger`; log once in `__init__`.
- No sub-layers. `build()` creates variables, calls `super().build()` last. No `.assign` in `build()` (StatelessScope trap); tables via initializers.
- `get_config` returns every constructor argument including serialized initializers and the seed.
- `# DECISION plan-<id>/D-NNN` comments at: N init 2^-16 over paper 1e-10; code law constants over paper Table 2; compute output before update; revival computed every step and selected by `where`; no spherical readout cache (normalize each call, cheap vs assign). Anchors enter `plans/ANCHORS.md` at CLOSE.
- No legacy-compat shims, no fallback backends. If a configuration cannot run (for example `closing_mean` requested without a final pass), raise in `__init__` or `finalize` with the value named.

## 6. Risks and open items

| Risk | Mitigation |
|---|---|
| Scaling laws fit at d = 96 on GPU-sized n; unvalidated for Keras/TF small-n regime | measured validation phase on synthetic mixtures and a real embedding set; report per dataset, not a mean |
| Revival shape logic (rank pairing, donor == child) is the easiest place to be silently wrong | NumPy oracle port of `_choose_splits/_apply_splits`, compared on identical uniforms; mutation-proven guards |
| `segment_sum` and top-k under XLA | `@tf.function(jit_compile=True)` vs eager test; flat-row `take` instead of `take_along_axis` |
| bf16 assignment ties and norm coherence | norms from cast centroids; test fp32 control vs `mixed_bfloat16`; assert fraction of changed assignments is small and measured |
| fp16 overflow of norms for large-magnitude data | document; finite check in the fitter |
| Symbolic `training` | `resolve_training_factor`; test inside `fit()` |
| Multi-replica `tf.distribute` | documented as invalid (same as `KMeansLayer`); `strategy.reduce` of sums/counts is a later phase, not scoped |
| Overlap confusion with `KMeansLayer`, VQ layers | comparison table in README; no edits to those classes |
| The 1 to 3 epoch claim is measured on H100 for the reference | we claim only epochs-to-Lloyd@25 (hardware independent), never wall-clock |

Open decisions, recommended defaults:

1. `output_mode` set for `EMeansLayer`: recommend `{assignments, mixture, indices}`; settle after reading `base.py`.
2. Fitter location: recommend in `emeans.py`, exported; a `src/train/` script is not warranted for a layer.
3. Out of scope now: distributed centroids/replicas, IVF assignment for very large k, FP8/INT8, slow-EMA out-of-sample finalizer (paper appendix I), k-means++ init (paper G.1: marginal), wiring into `VectorQuantizer*` warm start.

## 7. Implementation phases

| Phase | Work | Gate |
|---|---|---|
| 0 | read `base.py`, `kmeans.py`, `tests/.../test_kmeans.py`, `utils/tensors.py`; settle output modes | notes in plan dir |
| 1 | `emeans_ops.py` + `emeans_oracle.py` (NumPy, brute-force assign, no faiss) + `test_emeans_ops.py`: recipe laws against hand-computed values from the README formulas, `epoch_rows`, schedule endpoints, EMA update vs oracle, revival vs oracle, closing mean | pytest on the new file, RED proofs recorded |
| 2 | `EMeansLayer` + `test_emeans.py` (init, shapes, forward, training moves centroids, eval does not, `.keras` round trip, config, symbolic training, `mixed_float16`/bf16, float64, XLA vs eager, stateless-build guard, dead-cluster revival, d <= 2 revival off) | pytest on the file |
| 3 | `fit_emeans`: closing mean equals mean of last-pass labels exactly; fractional T; `max_points_per_centroid`; seed reproducibility; `assign` | pytest |
| 4 | factory, `__init__`, docs, counts | `pytest tests/test_layers/test_mixtures/ tests/test_layers/test_factory_registry_drift.py -q`; `--collect-only` after the public-surface change; serialization registry and package-API guards |
| 5 | measured validation (GPU 0 only, one job, free memory checked first): synthetic Gaussian mixtures (several n, k, d incl. d <= 16) and one real embedding set; epochs to Lloyd@25 (sklearn/NumPy Lloyd baseline), loss at T in {1, 3, 5}, ablations (no cosine, no revival, no closing mean). Results go into this document as a table with noise across seeds | table, not prose |

Test scope for every phase: only `tests/test_layers/test_mixtures/` plus the drift, serialization-registry and package-API guards. Never the full suite. No test or probe writes to `results/` (use `tmp_path`).

## 8. Verification (when implemented)

- `.venv/bin/python -m pytest tests/test_layers/test_mixtures/ tests/test_layers/test_factory_registry_drift.py -q` (quote passed and collected counts).
- Round trip: build, train a few steps, save `.keras`, load, compare outputs and all non-trainable variables at `atol=1e-6, rtol=0`.
- Oracle parity: one batch update, one revival event, one closing mean match the NumPy oracle to float32 tolerance, measured.
- Integration: `fit_emeans(x, k, nepochs=3)` test loss at or below Lloyd (25 iterations) on the synthetic mixture; tolerance taken from a measured seed spread.

## Implementation status and deviations

Implemented 2026-12-17 in `src/dl_techniques/layers/mixtures/{emeans.py,emeans_ops.py}`, factory key `emeans`, tests in `tests/test_layers/test_mixtures/` (`test_emeans_ops.py`, `test_emeans.py`, `test_fit_emeans.py`, oracle `emeans_oracle.py`). Phases 0 to 4 are done. Phase 5 was run at a reduced scope and is reported under "Measured validation" below. The package docs are `layers/mixtures/README.md` and `layers/mixtures/AGENTS.md`.

Port target: faiss `contrib/e_means` at commit `fc1095a9314f` and paper v1, as one unmixed revision. faiss main has changed the laws, the revival rule and the closing pass since; none of that is ported.

Where the code differs from sections 0 to 8 of this document:

| Plan text | Shipped | Why |
|---|---|---|
| `num_clusters`, `seed` (4.2) | `n_clusters`, `random_seed`, plus `cluster_axis=-1` | names and axis handling of the sibling mixture layers |
| `check_unused_every`, `split_epsilon`, `init_usage` as constructor arguments (4.2) | module constants of `emeans_ops` | they are constants in the reference |
| `closing_mean` flag, `from_recipe`, `initialize_from_data`, `assign` (4.2, 4.3) | none of the four | initial rows go in through `reset_centroids(rows)`; labels for new rows come from `layer(x)` in `indices` mode; no distances are returned |
| float32 `step` variable, in-graph `ops.cos` (2) | int64 `step`, schedule gathered from a float64 table computed on the host with `math.cos` | a float32 counter stops at 2^24; in-graph float64 `cos` under XLA changed `float32(1 - alpha)` at 2 steps of the (alpha0, M) = (1, 100003) schedule |
| assignment may run in `compute_dtype` (2) | all math in the variable dtype (float32 or float64); the layer does not autocast its input | under `mixed_float16` an autocast input of 70000 arrives as `inf`; pure 16-bit policies are refused at build |
| reuse `pairwise_squared_distance` (2, 3) | own `assign_blockwise` | the direct form builds a `(B, block, d)` tensor, and the matmul helper in `mean_shift_ops` re-centres per block and clamps before the argmin |
| `SeedGenerator` state as layer state (4.2) | saved by the layer under `revival_rng` | Keras 3.8 does not save `SeedGenerator` state; `get_weights()`, `clone_model` and legacy `.h5` still do not carry it |
| `fit_emeans` returns `(centroids, labels)` (4.3) | `(layer, labels, info)` | centroids are `layer.cluster_centers`; `info` holds the recipe and the per-epoch objective |
| revival scatter via `segment_sum` (2) | `top_k` plus `take` and `where`, no scatter | fixed shapes throughout |
| revival computed every step, selected with `where` (2) | revival computed inside `ops.cond` on cadence steps only; the uniform draw and the stream restore stay outside | computing it every step cost 78% of a step on CPU at k=262144, d=256, B=256 |

Deviations from the reference revision itself (each also in the `emeans_ops.py` module docstring):

- A child bit-identical to its donor has coordinate 0 moved by the smallest normal float32, not to `nextafter`, which from 0 is a subnormal and can be flushed back to 0.
- Ties go to the lowest index only up to float rounding. Measured on CPU: k bit-identical centroids do not always get bit-identical float32 scores, across blocks and also inside one matmul with block = k (42 of 225 shapes in eager), so no block size restores it.
- Revival uniforms come from a Keras `SeedGenerator`. Initial rows and epoch shuffles are the reference's `np.random.RandomState` draws, so a fit with revival off is checked end to end against the oracle and a fit with revival on matches algorithmically, not draw for draw. XLA draws differently from eager.
- The revival donor key takes `log N` in float64; the reference takes it in float32. Only keys equal up to float32 rounding can order differently.
- `n < k`, an epoch budget that rounds to no update, and a given `alpha0` outside `(0, 1]` are refused.
- Non-finite training rows are refused by `fit_emeans`; in the layer they are labelled 0 and left out of the update.

Also measured during the port, not deviations of the algorithm:

- `utils.tensors.l2_normalize` is not bit-identical to the reference's `normalize_into` (8 of 57 corpus rows differ in eager, 52 in graph), so `emeans_ops.normalize_rows` exists. It is bitwise in eager and graph and within one ulp (5.96e-08) under XLA.
- On Keras 3.8, `keras.ops.convert_to_tensor(variable)` returns the Variable itself. The pre-update snapshot is taken with `keras.ops.copy`.

### Measured validation (phase 5)

Final-centroid loss of `fit_emeans` divided by the loss of Lloyd@25 from the same initial rows. Mean ± sample standard deviation of the per-seed ratio over 3 seeds (0, 1, 2). Below 1 is better than Lloyd@25, above 1 is worse. n = 200000 rows in every dataset. Each dataset is reported on its own; there is no pooled mean.

| Dataset | k | d | Lloyd@25 loss | T=1 | T=3 | T=5 | revival off, T=1 | revival off, T=3 | revival off, T=5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian mixture, 100 components, centre std 4 | 100 | 8 | 12.07 ± 0.46 | 0.960 ± 0.026 | 0.973 ± 0.033 | 0.960 ± 0.023 | 0.987 ± 0.043 | 0.976 ± 0.010 | 0.976 ± 0.010 |
| Gaussian mixture, 256 components, centre std 1 | 256 | 64 | 68.75 ± 0.22 | 1.007 ± 0.005 | 0.976 ± 0.008 | 0.981 ± 0.006 | 1.016 ± 0.010 | 0.994 ± 0.008 | 0.993 ± 0.009 |
| Gaussian mixture, 64 components, centre std 10 | 64 | 2 | 2.145 ± 0.23 | 1.004 ± 0.008 | 0.964 ± 0.041 | 0.951 ± 0.052 | as default | as default | as default |
| DINOv2 ViT-S/14 patch tokens of imagenette (learned embedding) | 256 | 384 | 1318 ± 1.7 | 1.007 ± 0.000 | 0.999 ± 0.001 | 0.998 ± 0.000 | 1.009 ± 0.001 | 1.000 ± 0.002 | 0.999 ± 0.000 |

Per-seed ratios of the default runs, since a mean of three hides the spread:

| Dataset (k, d) | T=1, seeds 0, 1, 2 | T=3, seeds 0, 1, 2 | T=5, seeds 0, 1, 2 |
|---|---|---|---|
| gmm-d8 (100, 8) | 0.974, 0.930, 0.975 | 0.996, 0.987, 0.935 | 0.965, 0.979, 0.935 |
| gmm-d64 (256, 64) | 1.004, 1.013, 1.005 | 0.970, 0.985, 0.973 | 0.974, 0.986, 0.983 |
| gmm-d2 (64, 2) | 0.997, 1.012, 1.004 | 0.994, 0.917, 0.981 | 0.994, 0.894, 0.966 |
| dinov2-d384 (256, 384) | 1.007, 1.007, 1.007 | 0.997, 1.000, 0.999 | 0.998, 0.998, 0.998 |

Resolved recipe of the default runs, and how many updates committed a revival split (min to max over seeds):

| Dataset | batch law | B, T=1 | B, T=3 | B, T=5 | updates with a split, T=1 | updates with a split, T=3 | updates with a split, T=5 |
|---|---|---:|---:|---:|---:|---:|---:|
| gmm-d8 | quality | 256 | 1024 | 1024 | 2 to 5 of 782 | 2 of 588 | 1 to 2 of 980 |
| gmm-d64 | throughput | 4096 | 8192 | 16384 | 4 to 7 of 49 | 7 to 9 of 75 | 5 of 65 |
| gmm-d2 | quality | 256 | 1024 | 1024 | off | off | off |
| dinov2-d384 | throughput | 4096 | 8192 | 16384 | 2 to 3 of 49 | 2 to 4 of 75 | 1 to 2 of 65 |

Cells where e-means is worse than Lloyd@25 on average: gmm-d64 T=1 (1.007); gmm-d64 T=1, revival off (1.016); gmm-d2 T=1 (1.004); dinov2-d384 T=1 (1.007); dinov2-d384 T=1, revival off (1.009).

How this was measured:

- Loss, for both methods: the float64 mean over all rows of the squared distance to the nearest final centroid, computed by one function on the same rows. It is not the per-epoch objective that `fit_emeans` reports.
- Both methods start from `x[RandomState(seed).permutation(n)[:k]]`; the run asserts that the rows are identical. `fit_emeans` is called with its defaults apart from `nepochs`, `seed` and, in the ablation, `unused_threshold=0`. At d <= 2 the default already has revival off, so that row has no separate ablation.
- Lloyd@25: scikit-learn 1.6.1 on the CPU, `n_init=1, max_iter=25, tol=0, algorithm='lloyd'` (iterations run: min 25, max 25).
- e-means: NVIDIA GeForce RTX 4090, TensorFlow 2.18.0, Keras 3.8.0, float32, TF32 disabled. The fitter compiles its update with `tf.function` without XLA; revival was separately checked to fire on this GPU in eager, graph and XLA.
- Synthetic data: `k` equally sized components, centres drawn from N(0, centre std^2 I), unit Gaussian noise, data seed 0. The real set is the patch tokens (after the final LayerNorm, not L2-normalized) of the official DINOv2 ViT-S/14 weights on the first 2000 imagenette train images at 224 px, 100 random tokens per image.
- GPU runs are not bitwise repeatable. Seed 0 at T=5 was run twice per dataset; relative difference of the two losses: gmm-d8 1.7e-11; gmm-d64 9.3e-07; gmm-d2 3.7e-10; dinov2-d384 1.4e-04. Three seeds is a small sample, and the standard deviations above are correspondingly rough.
- Not measured: wall-clock time, epochs-to-Lloyd@25 at a finer resolution than the three budgets, and the no-cosine and no-closing-mean ablations of section 7 (the layer has no switch for either).
- Code: HEAD `f30d4936c53eb30b0370a2ee0634eec1e0d73d57`, run script sha256 `4d1d632e3d10a2b1e9435ee3d1e3cc640897185d580a2e134ded4bf020251735`. Scripts and `runs.jsonl` are in `plans/plan-2026-12-17T141331-7421668a/scratch_validation/` (not tracked); this section is generated by `record.py` there, and `record.py --check` re-derives it.

## References

- Bessa et al., e-means: outperforming k-means (in one-tenth the epochs), arXiv 2611.09501.
- faiss `contrib/e_means` (README, base.py, e_means.py, e_means_torch.py, e_means_spherical.py).
- van den Oord et al., Neural discrete representation learning (EMA codebook); Sculley, Web-scale k-means; Lloyd 1982; Arthur and Vassilvitskii 2007.
