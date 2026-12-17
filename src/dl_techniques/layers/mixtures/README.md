# mixtures

Four Keras 3 layers that compare inputs to a set of learned prototypes (the soft `RBFLayer`, `KMeansLayer` and `GMMLayer`, and the hard-assignment `EMeansLayer` with its host-side fitter `fit_emeans`), and a fifth layer, `MeanShiftLayer`, that moves a set of points toward its density modes. A small factory builds any of them from a string and a config dict. The package lives at `src/dl_techniques/layers/mixtures/` in the `dl_techniques` library.

## What it is for

A prototype is a learned point in feature space (a center, a centroid or a mean). Each layer scores how close an input is to every prototype. The prototype layers differ in what the score means and how the prototypes move.

- K-means answers "which centroid is this input nearest to?" with a soft, temperature-controlled assignment.
- RBF answers "how strongly does this input activate each kernel?". It is a feature map that is usually followed by a linear layer.
- GMM answers "what is the probability that each Gaussian component produced this input?". It also learns each component's spread and weight.
- e-means answers "which centroid is this input nearest to?" with one hard label, and maintains the centroids as a mini-batch k-means would. No gradient passes through it.

The four prototype layers accept inputs of any rank of 2 or more and work inside normal `fit` / `predict` loops. `MeanShiftLayer` takes a point set `(batch, N, D)`.

## How it works

| | `KMeansLayer` | `RBFLayer` | `GMMLayer` | `EMeansLayer` |
|---|---|---|---|---|
| Prototype | centroid | center plus a width `gamma` | mean, variance (diagonal or low-rank) and a mixing weight | centroid plus a usage (moving average of its point count) |
| Score | softmax of `-||x - c||^2 / temperature` | `exp(-gamma * ||x - c||^2)` | softmax of `(log pi + log N(x)) / temperature` | hard argmin of `||x - c||^2` (argmax of the dot product when `spherical`) |
| How prototypes move | a momentum update inside `call` during training (not by the optimizer; centroids are `trainable=False`) | normal gradient descent | normal gradient descent | a count-weighted EMA inside `call` during training, with a cosine step schedule and revival of unused clusters (centroids are `trainable=False`) |
| Extra training loss | none (repulsion is part of the centroid update) | repulsion loss between centers via `add_loss` | isometric loss on the log-variances via `add_loss` | none |
| `cluster_axis` | yes | no, always the last axis | yes | yes |
| `output_mode` values | `assignments`, `mixture` | `basis`, `normalized` | `assignments`, `mixture` | `assignments`, `mixture`, `indices` |
| Base class | `BaseMixtureLayer` | `keras.layers.Layer` | `BaseMixtureLayer` | `BaseMixtureLayer` |

Shared cluster-axis handling (K-means, GMM and e-means): `cluster_axis` names one or more input axes. Their sizes are multiplied into one feature vector `D`. The layer transposes those axes to the end, flattens to `(rows, D)`, scores against `K` prototypes, then restores the original axis order. In `assignments` mode the cluster axes collapse into one axis of size `K`. In `mixture` mode the output has the input's shape, rebuilt as a responsibility-weighted sum of the prototypes (for e-means: the assigned centroid). In e-means' `indices` mode the cluster axes are dropped and the output is int32. Axis 0 (the batch) is refused.

```mermaid
flowchart LR
    X[input] --> R[transpose cluster axes last, flatten to rows x D]
    R --> S[score each row against K prototypes]
    S --> A[assignments: rows x K]
    S --> M[mixture: A times prototypes]
    A --> O[reshape and transpose back]
    M --> O
    S -. training only .-> U[K-means updates centroids, GMM and RBF call add_loss]
```

Details per layer:

- K-means: during training, each centroid is pulled toward the assignment-weighted mean of the batch. A centroid with almost no mass in the batch gets no data pull (so it does not drift to the origin). A repulsion term pushes centroids apart when they are closer than `min_distance`. The combined delta goes through a momentum buffer, then `centroids += centroid_lr * momentum`. Repulsion is skipped entirely at `repulsion_strength=0.0` (the default-off path used to build two `(K, K, D)` tensors for a zero result). It separates NEAR-coincident centroids only: the force is proportional to `c_j - c_k`, so two bit-identical centroids are a fixed point and a constant `centroid_initializer` yields a permanently collapsed codebook -- `build()` warns when the resolved initializer is constant.
- GMM: variances are stored as log-variances and clipped between `variance_floor` and `1e6`. With `covariance_type='low_rank'` the covariance is `diag(d) + U U^T` (factor analysis), evaluated with the determinant lemma and Woodbury identity so no `D x D` matrix is built. The isometric loss penalizes how much each component's log-variances differ across dimensions.
- RBF: `gamma` is stored as a raw value and passed through softplus so it stays positive. `normalized` mode is a softmax over `-gamma * dist^2`.

## Files

- `__init__.py` - re-exports `RBFLayer`, `KMeansLayer`, `GMMLayer`, `MeanShiftLayer`, `EMeansLayer`, `assign_clusters`, `fit_emeans`, `resolve_emeans_recipe` and the factory names (14 names).
- `base.py` - `BaseMixtureLayer` (abstract), `_ClusterAxisMixin` (shared axis and reshape logic), `resolve_initializer_arg`, `resolve_prototype_initializer`, and the `OutputMode` / `Axis` type aliases.
- `kmeans.py` - `KMeansLayer`.
- `gmm.py` - `GMMLayer`.
- `radial_basis_function.py` - `RBFLayer`.
- `mean_shift_ops.py` - stateless mean-shift functions (squared distance, kernel logits, one step, density, iteration, median bandwidth); not exported from the package. A masked key gets weight exactly 0 at any bandwidth (the row maximum runs over the kept logits only, no fixed mask constant), and squared distances and Gaussian logits are formed on points centred by a key mean, so a constant offset of the data costs no float32 digits.
- `mean_shift.py` - `MeanShiftLayer` and the eval-only `assign_clusters`.
- `emeans_ops.py` - stateless e-means functions (schedule, blockwise assignment, batch statistics, EMA update, revival, closing mean) and the recipe laws; only `resolve_emeans_recipe` is exported from the package. The module docstring lists the deviations from the faiss reference.
- `emeans.py` - `EMeansLayer` and `fit_emeans`.
- `factory.py` - `MIXTURE_REGISTRY` (5 keys: `emeans`, `gmm`, `kmeans`, `mean_shift`, `rbf`), `MixtureType`, `create_mixture_layer`, `create_mixture_from_config`, `get_mixture_info`, `validate_mixture_config`.

## MeanShiftLayer and assign_clusters

Mean shift moves every point to the kernel-weighted mean of the point set, so repeated steps carry the points toward the modes of their kernel density estimate. `MeanShiftLayer(num_steps=5, bandwidth=1.0, ...)` runs `num_steps` damped steps on `(batch, N, D)` points and returns the shifted points `(batch, N, D')`, optionally with the last-step affinity `(batch, N, N)`. Every step is a softmax computed in at least float32, so the map is differentiable: a loss on the shifted points reaches the inputs, an optional bias-free projection (`use_projection=True`, `projection_dim=P`) and the bandwidth, which is one learnable scalar stored as `log h`, clipped to `[1e-2, 1e2]`. The constructor accepts `bandwidth` in `[0.01001, 99.9]` only (the clip range less a relative margin of 1e-3): at an end of the range the clip is active from the start and the learnable bandwidth gets exactly zero gradient. A large bandwidth against the spacing of the data collapses a blurring output (every point merges), so start near the spacing of the instances. With `blurring=True` the keys move with the points (the set contracts as a whole); with `blurring=False` they stay at the inputs. The `vmf` kernel works on unit-sphere points.

A `(batch, N)` keep mask passed as `mask=` removes masked points as keys at every step; the shifted values of masked points are still computed, so ignore them. The layer holds no cluster count and no labels. `assign_clusters(shifted, merge_radius, mask=None)` reads labels off converged points in NumPy: points are visited in index order and join the first existing cluster center within `merge_radius`, else open a new cluster, so labels depend on the order of the points. Pass the same `(N,)` or `(batch, N)` keep mask: masked points get label `-1` and never open or join a cluster. It is eval-only, not differentiable and not for use inside a training graph.

## EMeansLayer and fit_emeans

e-means (Bessa et al., arXiv 2611.09501v1; a port of faiss `contrib/e_means` at commit `fc1095a9314f`) is mini-batch k-means in which every cluster keeps a usage, an exponential moving average of the number of points it receives. One training call is one step: assign the batch against one snapshot of the centroids, build the output from that snapshot, move each cluster that received points towards their mean, and every 5 updates rebuild clusters whose usage fell below `unused_threshold` times the mean usage by splitting a donor cluster. Between `begin_closing_pass()` and `finalize()` the layer also records plain sums and counts, and `finalize()` sets every cluster that received points to their exact mean.

Which layer to pick:

| | Assignment | Gradient to the encoder | How the codebook moves | Use it for |
|---|---|---|---|---|
| `EMeansLayer` | hard, nearest centroid | none | count-weighted EMA, cosine schedule, revival, closing mean | clustering embeddings or an array; a frozen or separately trained encoder |
| `KMeansLayer` | soft, temperature softmax | through the soft assignment | momentum update plus repulsion, constant rate | a differentiable clustering stage inside a trained network |
| `VectorQuantizer` (`layers/generative/`) | hard, nearest code | straight-through | gradient (codebook loss), or constant-decay EMA with `use_ema=True`; commitment loss | VQ-VAE style discrete bottlenecks |
| `VectorQuantizerRotationTrick` (`layers/generative/`) | hard, nearest code | rotation trick | gradient, or EMA with dead-code handling; commitment loss | VQ bottlenecks that need a better encoder gradient |

`fit_emeans(x, k, nepochs=5, batch_law='auto', batch_size=None, alpha0=None, unused_threshold=None, spherical=False, max_points_per_centroid=None, seed=1234, assignment_block=4096)` clusters an `(n, d)` array and returns `(layer, labels, info)`. The layer comes back in `indices` mode. `labels` are the int64 assignments made during the last pass, with `-1` for a row that pass did not visit. `info` holds the resolved `recipe` and the per-epoch `objective`. `resolve_emeans_recipe(n, k, d, ...)` returns the batch size, `alpha0` and update count without running anything.

```python
import keras
import numpy as np
from dl_techniques.layers.mixtures import (
    EMeansLayer, fit_emeans, resolve_emeans_recipe,
)

rng = np.random.default_rng(0)
centres = rng.normal(0.0, 10.0, (8, 16))
x = (centres[rng.integers(0, 8, 4000)] + rng.normal(size=(4000, 16))).astype("float32")

# Cluster an array. The recipe picks the batch size and the initial step.
layer, labels, info = fit_emeans(x, k=8, nepochs=3, seed=0)
assert labels.shape == (4000,) and layer.cluster_centers.shape == (8, 16)
assert info["recipe"] == resolve_emeans_recipe(n=4000, k=8, d=16, nepochs=3)
new_labels = layer(x[:5])                               # (5,), int32

# Or drive the layer yourself: one training call is one update.
emeans = EMeansLayer(
    n_clusters=8, alpha0=0.5, total_steps=40, output_mode="indices", random_seed=0
)
emeans.build((None, 16))
emeans.reset_centroids(x[:8])
for epoch in range(4):
    if epoch == 3:
        emeans.begin_closing_pass()                     # the last epoch
    for start in range(0, 4000, 400):
        emeans(x[start:start + 400], training=True)
emeans.finalize()
assert int(keras.ops.convert_to_numpy(emeans.step)) == 40
assert emeans(x[:5]).shape == (5,)                      # evaluation changes nothing
```

Limits and measured behaviour:

- No gradient reaches the input in any output mode.
- A row with a NaN or infinite coordinate is labelled 0 and contributes nothing to the update or the closing mean. `fit_emeans` refuses such training rows with a `ValueError`.
- The update runs only with `training=True` and `trainable=True`. Freezing is read when the update is traced, so setting `trainable = False` after a train function was built takes effect at the next `compile()`.
- The revival random stream is not a weight. `.keras` files, `.weights.h5` files and `copy.deepcopy` carry it. `get_weights()` / `set_weights()` (and so `EarlyStopping(restore_best_weights=True)`) and the legacy `.h5` format do not, and `keras.models.clone_model` starts a new stream.
- Variables must be float32 or float64: a pure `float16` or `bfloat16` policy is refused at build, `mixed_float16` and `mixed_bfloat16` work. The layer does not autocast its input, and `autocast=True` is refused.
- Ties go to the lowest index only up to float rounding: two bit-identical centroids can get scores that differ in the last ulp, even inside one matmul.
- Under XLA the revival draws differ from eager for the same seed, and `normalize_rows` (spherical mode) can differ by one ulp.
- Single replica only, masks are ignored, TF32 moves near-tie labels, and per-batch counts are exact in float32 only up to `2^24` rows per cluster.
- `fit_emeans` is TensorFlow-only (it compiles the update with `tf.function`). The layer is plain `keras.ops`.

## How to use it

```python
import keras
from dl_techniques.layers.mixtures import (
    GMMLayer, KMeansLayer, RBFLayer, create_mixture_layer,
)

# Soft responsibilities over 8 Gaussian components, per token.
inputs = keras.Input(shape=(32, 64))
resp = GMMLayer(n_components=8)(inputs)             # (batch, 32, 8)

# Same thing through the factory.
layer = create_mixture_layer('gmm', n_components=8, covariance_type='low_rank', covariance_rank=4)

# K-means over the last axis; centroids move only when training=True.
km = KMeansLayer(n_clusters=16, output_mode='mixture')

# RBF features; 'normalized' is the mode that trains well.
rbf = RBFLayer(units=32, output_mode='normalized')

# Pull a point set toward its modes, then read labels out once, outside the graph.
from dl_techniques.layers.mixtures import MeanShiftLayer, assign_clusters
shifted = MeanShiftLayer(num_steps=5, bandwidth=1.0)(points)    # points: (batch, N, D)
labels = assign_clusters(keras.ops.convert_to_numpy(shifted), merge_radius=0.5)  # NumPy, eval-only
```

Config-driven: `create_mixture_from_config({'type': 'kmeans', 'n_clusters': 16})`. `get_mixture_info()` returns a deep copy of the registry with each type's required and optional parameters and defaults.

`MIXTURE_REGISTRY` itself is read-only: assigning to it, to an entry, to an entry's `optional_params` or to a `required_params` list raises `TypeError`, because the registry is a module global and editing it would change every layer built afterwards in the process. It is still a real `dict` (and `required_params` a real `list`), so it reads exactly as before; `get_mixture_info()` is the copy you may edit.

## Things to know

- `RBFLayer` with the default `output_mode='basis'` is slow to train and its gradient falls below a useful size past roughly 400 input features. It also needs roughly standardized inputs (scale and mean well below 7). Use `output_mode='normalized'` if the layer must learn. The numbers are in the `RBFLayer` docstring.
- `gamma_init=None` resolves at build time: `1/D` in `basis` mode, `1.0` in `normalized` mode. An explicit float always wins.
- The `output_mode` vocabularies are separate on purpose: `assignments` / `mixture` for K-means and GMM, `assignments` / `mixture` / `indices` for e-means, `basis` / `normalized` for RBF, and none for `mean_shift` (its legal set is empty, so the factory rejects any `output_mode` for it). The factory checks the value against the target class's own `VALID_OUTPUT_MODES`.
- `KMeansLayer.centroid_regularizer` has no effect (centroids are not trainable, so Keras never collects the penalty) and logs a warning if set. `GMMLayer.mean_regularizer` is live.
- `KMeansLayer` updates centroids only when `training` is true. Calling with `training=None` or `False` never changes them. The update is replica-local, so it is not valid under `tf.distribute` with several replicas.
- A frozen layer runs in inference mode. With `layer.trainable = False`, `KMeansLayer` no longer moves its codebook or writes its momentum buffer even under `training=True`, and `RBFLayer` / `GMMLayer` no longer register their auxiliary losses. This follows the Keras convention (`BatchNormalization`): fine-tuning a model around a frozen codebook must not change the codebook, and an aux loss on weights that cannot move only rescales the objective. The forward output is identical either way.
- `RBFLayer`, `KMeansLayer`, `GMMLayer` and `EMeansLayer` do not support masks. Padded positions are treated as real data. Remove padding first. `MeanShiftLayer` honours a `(batch, N)` keep mask passed as `mask=` AND propagates a mask attached by an upstream layer such as `keras.layers.Masking`: the shifted output carries the same `_keras_mask`, so downstream layers and losses can exclude padded rows. With `return_affinity` the shifted output carries the mask and the `(batch, N, N)` affinity does not.
- `GMMLayer(mixture_parameterization='square_root')` stores the mixing weights as square-root simplex coordinates, `pi = u**2 / sum(u**2)`, instead of logits, so a component whose weight has fallen close to zero can come back in a few gradient steps. `mixture_coordinate_radius` (default 2.0, refused under `'softmax'` at any other value) acts as their learning rate. Weights saved under one parameterization do not load into the other. `'softmax'` is the default.
- `GMMLayer` with `covariance_type='low_rank'` and `factor_initializer='zeros'` gives a factor that never trains (zero gradient at zero).
- Two clips leave a permanent zero-gradient zone behind them, and both are documented rather than repaired. In `GMMLayer`, a `log_variances` entry at or below `log(variance_floor)` sits in the variance clip's saturated branch, where the gradient from the density and from the isometric loss is exactly 0.0, so the entry can never recover; `build()` warns when the initializer starts there. In `MeanShiftLayer`, the constructor refuses a `bandwidth` at either end of the clip range for exactly that reason, but nothing stops training from pushing `log_bandwidth` there, and once it is there it is stuck. Both are pinned with `xfail(strict=True)` tests so a fix has to be deliberate.
- `reset_parameters()` (GMM) and `reset_centroids()` (K-means) with no argument draw fresh, unseeded random values on every call. With an argument, any array-like of the right shape works (a tensor, a numpy array, a list or a tuple); a wrong shape is refused with `ValueError`.
- `reset_parameters()` returns every GMM weight to its INITIAL state, which for `log_variances` means re-running `log_variance_initializer` rather than zeroing: with the default `'zeros'` that is unit variance, and with `Constant(-1.0)` it is -1.0, not 0.0. the mixing weights return to uniform (zero logits, or coordinates `radius * sqrt(1/K)` under `mixture_parameterization='square_root'`) and `covariance_factors` is re-drawn from `factor_initializer`.
- `random_seed` (K-means, GMM) makes `build()` reproducible. It reaches the default `'orthonormal'` initializer, and since the prototype-initializer fix it also reaches any other initializer that carries no seed of its own: `KMeansLayer(4, centroid_initializer='glorot_normal', random_seed=1)` built twice now gives the same codebook. An initializer that already has a seed keeps it, and an `OrthonormalInitializer` INSTANCE (or a subclass of one) is used exactly as passed -- its `gain`, its `seed` and its class are the caller's. The stored constructor value is never rewritten, so `get_config()` still serializes what was passed.
- The factory is non-strict: an unknown keyword is dropped with a logged warning rather than raising. Required parameters and value ranges still raise `ValueError`.
- The factory and the constructors validate identically. `validate_mixture_config` checks the type string, the required parameters and `output_mode` (against the target class's own legal set, before any filtering, so `mean_shift` still refuses every `output_mode`), then hands the keywords this type accepts to that class's `validate_config`. A keyword belonging to another type is warned and dropped, not an error; a bad value raises the constructor's own message. A non-string `mixture_type` raises `ValueError`, so a config carrying `{'type': ['kmeans']}` no longer escapes as `TypeError: unhashable type`.
- `cluster_axis` is saved as given (negative values kept), so a saved layer reloads correctly for a different input rank.
- `cluster_axis` (K-means, GMM, e-means) must be one integer or a non-empty sequence of integers; a tuple, a list or a numpy integer all work, and each value is stored as a plain `int`. A `bool`, a float, a string or an empty sequence is refused at construction. Axis 0 (the batch) is refused, as is an out-of-range axis and a repeated axis; all three are caught by one pure function that both `build()` and `compute_output_shape()` call, so a bad axis can no longer build cleanly and fail later inside `call`, and `compute_output_shape()` can no longer report a shape that silently replaces the batch axis.
- Under mixed precision the prototype weights and the math stay in float32; only the output is cast to the compute dtype (e-means' `indices` output stays int32). `MeanShiftLayer` follows the same rule.
- A built layer declares an `input_spec`, so a call with a different cluster-axis size (K-means, GMM, e-means), a different last axis (RBF) or a different rank or width (mean shift) is reported against the layer instead of failing deep inside an op. The batch axis and every non-cluster axis stay free, so a variable-length model still works.
- `BaseMixtureLayer` and `_ClusterAxisMixin` are not exported from the package and are not meant for outside subclassing.
