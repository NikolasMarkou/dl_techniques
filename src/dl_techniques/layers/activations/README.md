# activations

Keras 3 activation layers and activation functions for the `dl_techniques` library, plus a string-keyed factory that builds them. Import path: `dl_techniques.layers.activations`. Source path: `src/dl_techniques/layers/activations/`.

## What it is for

A neural network needs non-linearities and output normalizers (softmax and its relatives). Keras ships a few. This package adds the ones the library's models and layers need that Keras does not have, such as GoLU, Mish, hard swish, ReLU-k, sparsemax, thresh-max, a hierarchical routing tree and a monotonic-output layer. It also fixes two small numeric problems in Keras: at float64, TensorFlow builds the GELU constant `sqrt(2)` and the LeakyReLU slope in float32, which makes float64 results slightly wrong. The package carries exact versions that use the input's dtype.

Every layer here has full `get_config()` serialization and is registered with Keras, so a model that contains it can be saved to `.keras` and loaded again. Activations can be picked by a string key, which lets a config file choose the activation without hardcoding a class.

## How it works

Three groups of code:

- **Layers**, one module per family (`golu.py`, `mish.py`, `sparsemax.py`, ...). Most are stateless and element-wise. A few have weights (`DifferentiableStep`, `ThreshMax`, the `x*` variants, `RoutingProbabilitiesLayer` in trainable mode).
- **Registered functions**: `exact_gelu`, `exact_leaky_relu`, `gelu_tanh`, `mish`, `saturated_mish`, `scalable_softmax`, `sigsoftmax`, `log_sigsoftmax`, `square_root_simplex`, `log_square_root_simplex`, `soft_value_range`, `thresh_max`. Plain callables that survive a `.keras` round trip, which a lambda or `functools.partial` would not. `resolve_activation` is exported too but is an ordinary helper.
- **Helpers and factory**: `factory.py` builds layers from string keys; `common.py` handles a layer's `activation=` argument (string, `None`, callable or serialized dict), axis arithmetic and checks, the dtype helpers, the error classes and the element-wise mixin that the layers share.

```mermaid
flowchart LR
    key["string key + kwargs"] --> F["factory.create_activation_layer"]
    F --> R["ACTIVATION_REGISTRY"]
    R --> L["layer class"]
    spec["activation= argument<br/>of another layer"] --> C["common.resolve_activation"]
    C --> E["gelu_tanh.EXTENDED_ACTIVATIONS<br/>(includes EXACT_ACTIVATIONS)"]
    C --> K["keras.activations.get"]
    L --> N["common.check_axis /<br/>validate_axis_arg"]
```

The factory rejects any keyword the key does not declare, merges the registry defaults with your keywords, and builds the class once; value rules (for example `k` of `relu_k` must be a positive int) live in the constructors, so they apply to direct construction too. Every failure comes out as a `ValueError` (the subclass `ActivationArgumentError`, with the constructor's own exception as `__cause__`).

## Files

- `__init__.py` - public surface. `__all__` is the list of exported names: the factory names and `ActivationType`, the functions, the layer classes.
- `factory.py` - `ACTIVATION_REGISTRY` (its keys are listed under How to use it), `ActivationType`, `create_activation_layer`, `resolve_activation_layer`, `create_activation_from_config`, `validate_activation_config`, `get_activation_info`.
- `common.py` - `activation_spec`, `resolve_activation`, `serialize_activation` (a layer's `activation` argument); `axis_is_in_range`, `normalize_axis`, `validate_axis_arg`, `check_axis` (axes); `dtype_name`, `widened_dtype`, `floating_dtype_name`, `as_floating` (dtypes); `require_finite`, `require_bool`, `ActivationArgumentError`, `ActivationArgumentTypeError` (argument errors); `constant_initializer_value`, `warn_if_unbounded_reward` (the slope layers); `ElementwiseActivationMixin` (mask and shape for element-wise layers).
- `exact_activations.py` - `exact_gelu`, `exact_leaky_relu`, `ExactLeakyReLU`, the `EXACT_ACTIVATIONS` table, `substitute_exact`, `exact_name`.
- `gelu_tanh.py` - `gelu_tanh` (tanh-approximate GELU) and `EXTENDED_ACTIVATIONS`, the one name table `resolve_activation` reads (the extra names `gelu_tanh`, `gelu_approximate`, `gelu_pytorch_tanh` plus the exact `gelu` and `leaky_relu`).
- `expanded_activations.py` - `GELU`, `SiLU`, `xGELU`, `xSiLU`, `xATLU`, `EluPlusOne`, bases `BaseActivation` and `ExpandedActivation`; build one by name with `create_activation_layer`.
- `golu.py` - `GoLU`, Gompertz gate `alpha * exp(-beta * exp(-gamma * x))`.
- `mish.py` - `Mish`, `SaturatedMish`, plus functions `mish` and `saturated_mish`.
- `hard_sigmoid.py`, `hard_swish.py` - `HardSigmoid`, `HardSwish` (MobileNetV3 style, one expression on `keras.ops.relu6`).
- `basis_function.py` - `BasisFunction`, `x / (1 + exp(-x))` computed as `x * sigmoid(x)` (the Swish branch of PowerMLP).
- `relu_k.py` - `ReLUK`, `max(0, x)^k`.
- `differentiable_step.py` - `DifferentiableStep`, learnable `0.5 * (tanh(slope * (x - shift)) + 1)`.
- `squash.py` - `SquashLayer`, capsule-network vector squashing.
- `sparsemax.py` - `Sparsemax`, projection onto the probability simplex (exact zeros).
- `thresh_max.py` - `ThreshMax` and function `thresh_max`: softmax, smooth gate against `1/N`, renormalize.
- `scalable_softmax.py` - `ScalableSoftmax`, `scalable_softmax`: Scalable-Softmax, `softmax((s * log(n) + b) * z)` with `n` the number of valid positions and `s`, `b` learnable (optionally per head via `head_axis`). Reachable through `ProbabilityOutput` as `ssmax`.
- `sigsoftmax.py` - `SigSoftmax`, `sigsoftmax`, `log_sigsoftmax`: normalizes `exp(z) * sigmoid(z)` in log space.
- `square_root_simplex.py` - `SquareRootSimplex`, `square_root_simplex`, `log_square_root_simplex`: `u_i^2 / sum_j u_j^2` over the coordinates of a free categorical weight (not logits).
- `adaptive_softmax.py` - `AdaptiveTemperatureSoftmax`, softmax with an entropy-driven inverse temperature (arXiv 2410.01104); registry key `adaptive_temperature_softmax`.
- `harmax.py` - `HarMax`, `d_i^-n / sum_j d_j^-n` for distances.
- `soft_value_range.py` - `SoftValueRange` and function `soft_value_range`, a smooth stand-in for `clip`.
- `monotonicity_layer.py` - `MonotonicityLayer`, turns raw scores into a non-decreasing sequence (the methods are `MonotonicityMethod`).
- `routing_probabilities.py` - `RoutingProbabilitiesLayer`, a factorized bit-code output head (`d = ceil(log2 N)` logits for `N` classes), deterministic or trainable.
- `probability_output.py` - `ProbabilityOutput`, one wrapper over the probability strategies in `PROBABILITY_STRATEGIES`, chosen by string (the stored key is the registry key; `PROBABILITY_ALIASES` maps the short spellings). Also `free_weight_normalizer` and `add_free_weight`, for a layer that owns a free mixing weight (see Things to know).
- `GUIDE.md` - authoring guide for new activation layers in this package.

## How to use it

Build by key:

```python
from dl_techniques.layers.activations import create_activation_layer

mish = create_activation_layer("mish")
relu_sq = create_activation_layer("relu_k", k=2, name="relu_squared")
sparse = create_activation_layer("thresh_max", slope=20.0, trainable_slope=True)
routing = create_activation_layer("hierarchical_routing", output_dim=50000)
```

Build from a config dict (`type` is the key, the rest are keyword arguments):

```python
from dl_techniques.layers.activations import create_activation_from_config

layer = create_activation_from_config({"type": "relu_k", "k": 2})
```

Accept either a registry key or a plain Keras name (`'sigmoid'`, `'tanh'`):

```python
from dl_techniques.layers.activations import resolve_activation_layer

resolve_activation_layer("mish")      # Mish layer
resolve_activation_layer("sigmoid")   # keras.layers.Activation
```

Inspect and validate:

```python
from dl_techniques.layers.activations import get_activation_info, validate_activation_config

get_activation_info()["differentiable_step"]["optional_params"]
validate_activation_config("monotonicity", method="sigmoid")  # ValueError: needs value_range
```

Use directly in a model:

```python
import keras
from dl_techniques.layers.activations import Mish, Sparsemax

model = keras.Sequential([
    keras.layers.Input(shape=(128,)),
    keras.layers.Dense(64),
    Mish(),
    keras.layers.Dense(10),
    Sparsemax(),
])
```

Handle an `activation=` argument in your own layer (resolve once, in `__init__`, as `layers/ffn/mlp.py` does):

```python
from dl_techniques.layers.activations.common import resolve_activation, serialize_activation

# __init__:    self.activation_fn = resolve_activation(activation)
# call():      y = self.activation_fn(x)
# get_config:  "activation": serialize_activation(self.activation_fn)
```

Use `activation_spec(activation)` instead when the layer must hold the canonical spec (a serialized dict becomes a callable, anything else is unchanged) and resolve it later. Pass `allow_layer=True` to `resolve_activation` only for a layer that has always accepted a `keras.layers.Layer` as its activation.

Registry keys: `adaptive_temperature_softmax`, `basis_function`, `differentiable_step`, `elu_plus_one`, `gelu`, `golu`, `hard_sigmoid`, `hard_swish`, `harmax`, `hierarchical_routing`, `mish`, `monotonicity`, `relu`, `relu_k`, `routing_probabilities`, `saturated_mish`, `scalable_softmax`, `sigsoftmax`, `silu`, `soft_value_range`, `sparsemax`, `squash`, `square_root_simplex`, `thresh_max`, `xatlu`, `xgelu`, `xsilu`.

## Things to know

- **One `resolve_activation`.** `common.resolve_activation(identifier, *, allow_layer=False)` is the only resolver and is what the package exports. It reads the one name table (`gelu_tanh.EXTENDED_ACTIVATIONS`), returns a callable and rejects `keras.layers.Layer` instances unless `allow_layer=True`. `resolve_activation_layer` goes through it too, so `resolve_activation_layer('leaky_relu')` holds `exact_leaky_relu` and the tanh spellings work there.
- **Exact GELU and LeakyReLU.** `resolve_activation` and `resolve_activation_layer` map the strings `"gelu"` and `"leaky_relu"` to `exact_gelu` and `exact_leaky_relu`. At float32 these are bit-identical to Keras. At float64 they are exact where Keras is off by up to 5.0e-9 (GELU) or about 1.5e-8 relative at the default LeakyReLU slope 0.2 and 2.2e-8 at slope 0.01 (the slope is held as a float32 attribute, so the error is its float32 rounding). `common.serialize_activation` writes `"gelu"` and `"leaky_relu"` back, so configs stay strings. A stock Keras layer given the callable directly stores a function dict instead. Do not rename these functions to `gelu` or `leaky_relu`: Keras would serialize them as the bare string and reload stock behavior.
- **The factory is strict.** An unknown keyword raises `ValueError` and names the accepted ones. Only `name`, `dtype`, `trainable`, `activity_regularizer` and `autocast` are accepted on top of the key's own parameters. Callers only need to catch `ValueError`, even for type errors.
- **`'relu'` builds `keras.layers.ReLU`**, not a class from this package. `'gelu'` and `'silu'` build the `GELU` and `SiLU` layers from `expanded_activations.py`.
- **`'routing_probabilities'` and `'hierarchical_routing'` build the same class.** The first defaults to `mode='deterministic'` (cosine basis, no trainable weights), the second to `mode='trainable'` and requires `output_dim`.
- **`ProbabilityOutput` is not a factory key.** Import it directly. Its `logit_mask` argument reaches the `softmax`, `scalable_softmax`, `harmax` and `square_root_simplex` strategies; any other type raises `ValueError` when one is passed. A row emptied by `logit_mask` is zeros for `scalable_softmax` and a uniform row for `softmax`, `harmax` and `square_root_simplex` (measured, D-040 for the first three). The word `mask` is reserved for Keras: an implicit `(batch, time)` mask from `Embedding(mask_zero=True)` is carried to the output and never applied to the logits.
- **`AdaptiveTemperatureSoftmax` is the form of the paper, not a monotone schedule**: `beta = max(polyval(coeffs, H), 1)` multiplies the logits where `H > entropy_threshold`; at the default coefficients `beta` peaks at 2.42 at `H = 4.41` (at least 83 classes) and is back to 1 by `H = 6`. The entropy is the exact Shannon entropy of the softmax (no clip, no `epsilon`): a clip to `[1e-7, 1 - 1e-7]` added 1.6e-6 nats per tiny class and gave `beta` 1.529 for a true 1.230 at 128000 classes. Passing `polynomial_coeffs=[]` raises; `None` gives the paper's coefficients; `min_temp`/`max_temp`/`eps`/`epsilon` no longer exist. A `-inf` logit has probability 0 and contributes 0 to the entropy; the scaling selects around that lane, so the output is unchanged and the gradient is finite on every lane (a finite lane's gradient equals that of the row with the `-inf` lane deleted; the `-inf` lane gets 0), with or without `stop_temperature_gradient`.
- **`ThreshMax` suppresses, it does not zero.** Use `Sparsemax` for exact zeros. `slope_initializer=None` (the default) starts the slope at `slope`; an explicit initializer wins and a non-default `slope` beside it raises.
- **`DifferentiableStep` and `ThreshMax` use a negative L2 coefficient on purpose** (`L2_custom(-1e-3)` and `L2_custom(-1e-4)`) so the slope drifts steeper. Slope is clipped to `[1, 10]` and `[1, 50]` respectively; both take `slope_regularizer` and `slope_constraint`. `L2_custom` is a plain sum, so for `DifferentiableStep` the reward scales with the feature count (1024 features: -1.024 at init, -102.4 at the cap). A constraint with no finite `max_value` beside a negative coefficient logs a warning. Do not flip the sign.
- **`SaturatedMish` overshoots** its plateau in the default `mode="blend"` (max about 3.1277 at the defaults); `mode="soft_cap"` does not (max exactly `mish(alpha)`, monotone above Mish's minimum). The bare `saturated_mish` function takes the same `mode` and defaults `mish_at_alpha=None`, meaning `mish(alpha)`, so it matches the layer.
- **`MonotonicityLayer` methods differ in which arguments they honor.** `sigmoid` and `normalized_softmax` require `value_range`; `exponential` with `clip_inputs=False` logs a warning and can overflow; prefer `cumulative_exp` (the same method with clipping forced). `normalized_softmax` takes `anchor="range_min"` to start at `value_range[0]` and stay inside the range. The input clip and `max_spacing` give zero gradient where they bind; float16/bfloat16 are computed in float32.
- **`RoutingProbabilitiesLayer` is a factorized bit-code head, not a hierarchical softmax.** Every level of the tree shares one logit, so it has `d` degrees of freedom for `N` classes and costs O(N) compute and memory per row, plus two `(d, N)` 0/1 tables that `call` and `log_prob` build in the graph on every call (O(d * N) work and transient memory, not O(1): measured through the layer, `tf.function`, `N = 1e6`, input width 64, batch 4, CPU, 5 fresh processes, peak resident set growth at `N = 1e6`: trace 0.04 to 0.05 s, first run 0.70 to 0.73 s, +453 to +511 MB (median +465 MB), 0.104 to 0.113 s per later call; an earlier +325 MB came from building the two tables outside the layer and did not reproduce through it); `label_log_prob` is the O(d) path for a loss, builds no table, and returns NaN for a label outside `[0, N)`, and `output="log_probs"` is finite where the probabilities underflow. It has no `epsilon` and no renormalization. Under float16 it returns float32 on purpose, because leaf masses underflow in float16. Deterministic mode needs `input_dim >= num_decisions` and logs a warning below `2 * num_decisions`. Opt-in knobs: `bias_initializer="balanced"` (trainable mode) removes the zero-logit prior skew of a non-power-of-two `output_dim` (cross-entropy of uniform labels 2.495 against `ln 10` = 2.303 at `N = 10`); `logit_scale` and `trainable_logit_scale` lift the `l2` confidence ceiling `sigmoid(1/sqrt(d))**d` (0.150 at `N = 16`). The input path runs in float32 or wider and the weights are `autocast=False`, so `mixed_float16` does not normalize or project in fp16. An implicit Keras mask is dropped when `axis` lies inside the mask's rank.
- **Masks.** Every shape-preserving layer carries an implicit Keras mask (from `Embedding(mask_zero=True)` or `Masking`) to its output without a warning or an error, and no `call` here has a parameter named `mask`: the word is reserved for Keras, and the explicit per-logit mask is `logit_mask` (`ScalableSoftmax`, `scalable_softmax`, `HarMax`, `SquareRootSimplex`, `square_root_simplex`, `log_square_root_simplex`, `ProbabilityOutput`; `Sparsemax` and `SigSoftmax` have none). The layers carry the mask, they do not apply it. Guard: `test_the_activations_keep_the_mask_without_a_warning.py`.
- **SSMax inside attention.** `ScalableSoftmax` reads `n` from `logit_mask` when one is passed, else from the size of the axis. Attention layers that hold a keep tensor pass the rescued keep (`attention/common.py::ssmax_logit_mask`), so padding a batch does not change an unpadded row; the layers it does not cover are listed in `tests/test_layers/test_attention/test_the_ssmax_length_ignores_padding.py`, and there `n` is still the padded key length.
- **Argument errors.** Every argument check raises `ActivationArgumentTypeError` (wrong type; a `TypeError` and a `ValueError`) or `ActivationArgumentError` (wrong value; a `ValueError`), and an AST test in `test_common.py` asserts no module raises a bare `ValueError` or `TypeError`. `bool` is refused where an integer is wanted (`axis`, `k`); NumPy integers are accepted for `axis` (`test_the_axis_argument_contract.py`).
- **Integer input.** Every layer that normalizes a row or builds a monotone row (`AdaptiveTemperatureSoftmax`, `ScalableSoftmax`, `Sparsemax`, `ThreshMax`, `MonotonicityLayer`, `RoutingProbabilitiesLayer`, `HarMax`, `SigSoftmax`, `SquareRootSimplex`, `ProbabilityOutput`) promotes an `int32` input to its compute dtype and returns what the same values as floats return; the functions `scalable_softmax`, `thresh_max`, `sigsoftmax`, `log_sigsoftmax`, `square_root_simplex` and `log_square_root_simplex` promote to `keras.config.floatx()`. The element-wise layers do not: they raise the backend's dtype error on an integer input (`relu` returns an integer). Before D-040 only `HarMax` and `SigSoftmax` promoted and the other six raised `InvalidArgumentError` eagerly and `TypeError` under `tf.function`. A complex, string or bytes input is refused by every one of them and by the functions `scalable_softmax`, `thresh_max`, `sigsoftmax` and `log_sigsoftmax` with `ActivationArgumentTypeError` (D-042; a cast kept the real part of `1+5j`), a raw `tf.Variable` is taken like the array it holds, and `RoutingProbabilitiesLayer` declares the promoted float dtype symbolically.
- **dtype rule.** Reductions widen only: float16 and bfloat16 compute in float32, float32 and float64 stay as they are, read through `common.dtype_name` and `common.widened_dtype` (never a hard-coded `"float32"`, never `keras.backend.standardize_dtype`). A layer returns its compute dtype; `RoutingProbabilitiesLayer` returning float32 for a float16 input is the one declared exception.
- **`SoftValueRange` is a smooth `clip`** whose two-sided form `hi - sp(W - sp(x - lo)) * (W / sp(W))` never crosses `lo` in exact arithmetic at any sharpness; in float32 rounding can leave the result up to two ulps below `lo` on some intervals and never above `hi` (`TestFloat32RoundingAtTheBound` in `test_soft_value_range.py`), which is what `SoftValueRangeConstraint(enforce_hard_bounds=True)` repairs.
- **`SigSoftmax` is not shift invariant**: it normalizes `exp(w)` with `w = z + log_sigmoid(z)`, so a row offset by +20 behaves like `softmax(z)` and by -20 like `softmax(2z)`, and the logits' offset sets the effective temperature. Use `log_sigsoftmax` in a cross-entropy; the probability underflows where its logarithm does not. An integer input is promoted to `keras.config.floatx()`.
- **`HarMax` is a softmax analog, not a drop-in one**: `d_i^-n / sum_j d_j^-n` is scale invariant (`HarMax(c * d) == HarMax(d)` for `c > 0`) except where the floor binds, the floor is `epsilon` lifted to the dtype's smallest normal when it is below it, the top is clipped at the dtype maximum, an integer input is cast to the compute dtype, and for squared distances pass `d**2` with `n / 2` rather than taking a square root upstream.
- **`SquareRootSimplex` takes coordinates, not logits.** `p = u^2 / sum(u^2)` is sign invariant and scale invariant, so it belongs on a free categorical weight (HMM transition rows, mixing weights, operator selection) and never after a `Dense` or inside attention (the attention layers refuse `probability_type="square_root_simplex"`). Hold the weight's rows at a fixed norm after each optimizer step; that radius is the weight's learning rate (under Adam, radius `r` with `lr` behaves as radius 2 with `lr * 2 / r`). A row of all zeros is a dead state: uniform, with zero gradient. Use `log_square_root_simplex` in log space; it is finite at a zero coordinate.
- **A layer's free mixing weight goes through `free_weight_normalizer` and `add_free_weight`** (both imported from `probability_output`, neither in `__all__`). Call the first in the layer's `__init__`: it accepts `probability_type="softmax"` or `"square_root_simplex"` and nothing else, checks the coordinate radius (finite, positive, and 2.0 under softmax, which never reads it) and returns `(probability_type, radius, normalizer)`, where `normalizer` is a `ProbabilityOutput` over the last axis. Call the second in `build`, with that type and radius: it creates plain logits, or square-root coordinates that start at the softmax of the same initializer, are held on the sphere of that radius and have `autocast=False`. Under `mixed_float16` the square-root normalizer computes and returns float32 (in float16 the coordinates `[1.0001, 1.0]` are equal), so cast its output to the layer's compute dtype. The docstring of `free_weight_normalizer` has the whole pattern.
- **`Sparsemax` returns NaN for a row with no finite entry**, like stock softmax, and leaves the neighbouring rows alone.
- Backend-agnostic: all math uses `keras.ops`. Tested on the TensorFlow backend (TensorFlow 2.18, Keras 3.8); JAX and torch are not installed in this environment, so the JAX arm of `test_the_activations_run_under_jit.py` skips.

## Breaking changes (plan-2026-12-09T143156-1f87a838)

One line per behaviour change, with the decision id of `plans/plan-2026-12-09T143156-1f87a838/decisions.md` that records its reasoning and its cost. No weights or models shipped with the old behaviour, so each change replaced it outright: there is no legacy mode, no deprecated keyword and no loader for an old `.keras` file that carries a removed argument (Keras raises `Unrecognized keyword arguments`). Where a run can show a change it was run on the commit before the plan (`db8ba9c61`) and on the plan's last commit; the old values quoted below come from the first.

- **D-001, D-028: `AdaptiveTemperatureSoftmax` is the paper form.** `softmax(x * max(polyval(coeffs, H), 1))` where `H > entropy_threshold`; at `H = 2` the old layer returned the plain softmax. `min_temp`, `max_temp`, `eps` and `epsilon` are gone (D-039: the entropy is exact, `-sum(p * log_softmax(x))`, where the clip it replaces inflated `H` by 1.6e-6 per tiny class); `max_beta`, `axis` and `stop_temperature_gradient` are new. The registry key `adaptive_softmax` is now `adaptive_temperature_softmax` with no alias, and `adaptive_softmax` is no longer a `ProbabilityOutput` spelling. `CapsuleRoutingAttention` normalizes its adaptive routing site over axis -2, like every other type.
- **D-002, D-026, D-027: `RoutingProbabilitiesLayer` computes in log space.** `epsilon` and `normalize` are removed. New: `output="log_probs"`, `log_prob`, `label_log_prob`, `bias_initializer="balanced"`, `logit_scale`, `trainable_logit_scale`. There is no clip, so a saturated decision no longer has an exactly zero gradient (at `z = [20, 20]`, `N = 4`: loss 31.88 and gradient 0 before, loss 40.00 and gradient 1 after). The input path runs in float32 or wider and the weights are `autocast=False`; forward values move by float32 rounding. D-039: the `(d, N)` tables are built in the graph and no longer embedded as constants, outputs unchanged to the last bit; `label_log_prob` derives each label's bits by arithmetic (no table) and returns NaN for a label outside `[0, N)`.
- **D-003, D-023, D-029: `mask` is `logit_mask`.** `ScalableSoftmax.call`, `scalable_softmax` and `ProbabilityOutput.call` lose the `mask` parameter and gain `logit_mask` at the same position. An implicit Keras mask used to be dropped with a warning (every element-wise layer, the normalizers) or to raise (`ProbabilityOutput` with `sparsemax`, `thresh_max`, `adaptive`, `harmax`, `routing`, `hierarchical`); every shape-preserving layer now carries it and none raises.
- **D-012, D-029: `ProbabilityOutput` stores the registry key.** `get_config()["probability_type"]` is the canonical key (`ssmax` gives `scalable_softmax`, `adaptive` gives `adaptive_temperature_softmax`, `threshmax` gives `thresh_max`, `routing` gives `routing_probabilities`); `sigsoftmax` is a new type; `logit_mask` is accepted by `softmax`, `scalable_softmax` and `harmax` and refused by the others with `ValueError`.
- **D-013, D-030: SSMax `n` counts the kept keys inside attention.** The attention layers that hold a keep tensor pass it as `logit_mask`, so an unpadded row no longer changes when the batch is padded (before, `n` was the padded key length). Not covered: the layers listed in `test_the_ssmax_length_ignores_padding.py`.
- **D-004, D-033: the slope layers.** `ThreshMax(slope_initializer=None)` starts at `slope`; `slope_initializer="ones"` now starts at 1.0 where it used to start at `slope` (10.0), and a non-default `slope` beside an explicit initializer raises. `DifferentiableStep` takes `slope_regularizer` and `slope_constraint`, and a constant `slope_initializer` outside the constraint range (`"zeros"`) raises at construction where it used to build. A negative coefficient beside a constraint with no finite maximum logs a warning.
- **D-005, D-034: `soft_value_range` never crosses its lower bound.** The two-sided form is `hi - sp(W - sp(x - lo)) * (W / sp(W))`; the old nested form fell 0.6265 below `lo` at relative sharpness 1 on `[-1, 1]` (measured at `db8ba9c61`), the new one 0.0 in float64. `SoftValueRangeConstraint(enforce_hard_bounds=...)` is kept for float32 rounding.
- **D-006, D-025, D-036: one error contract, one validation site.** Argument errors are `ActivationArgumentError` and `ActivationArgumentTypeError` (`DifferentiableStep(axis=True)` raised a bare `TypeError`). `validate_activation_config` builds the class and discards it; the factory states no value rule and its messages are the constructors'; `optional_params` is derived from the constructor signature; the factory's `relu` rule for a `bool` `max_value` is dropped (`create_activation_layer("relu", max_value=True)` now builds, the stock class decides).
- **D-011, D-036: one resolver.** `dl_techniques.layers.activations.resolve_activation` is `common.resolve_activation`, which rejects a `keras.layers.Layer` unless `allow_layer=True` (the package export used to accept one); `gelu_tanh.resolve_activation` and `expanded_activations.get_activation` are deleted (use `create_activation_layer`, which takes the exact key where `get_activation` lower-cased and stripped it); `resolve_activation_layer('leaky_relu')` now holds `exact_leaky_relu` and `'gelu_pytorch_tanh'` resolves (it raised); the name table is the public `gelu_tanh.EXTENDED_ACTIVATIONS`.
- **D-014, D-031: the normalizers.** `SigSoftmax` is `log_softmax(w)` and `softmax(w)` with `w = z + log_sigmoid(z)`: on rows offset by +-1e6 the log-probability error against float64 was 6.2e-02 and is 6.3e-07 (`test_sigsoftmax.py`, offset rows); an integer input is promoted (to `keras.config.floatx()` in the functions, to the compute dtype in the layer since D-040; it raised on TensorFlow). `HarMax` floors at the dtype's smallest normal and clips the top: an integer input gives the softmax-like answer (it gave zeros), an all-`inf` row is uniform (it was NaN), `HarMax(epsilon=1e-46)` is finite (it was NaN); `logit_mask` is new. `Sparsemax` is numerically unchanged and still returns NaN for a row with no finite entry.
- **D-009, D-015, D-032: element-wise layers.** `SaturatedMish` and `saturated_mish` take `mode` (`"blend"` is the old behaviour). `EluPlusOne` resolves and serializes `epsilon` (the old config had none). `HardSigmoid` and `HardSwish` have no `ReLU` sub-layer and compute `relu6(x + 3) / 6` and `x * (relu6(x + 3) / 6)`. `Mish`, `SaturatedMish` and `SquashLayer` lose their custom `__repr__` (`ReLUK` keeps its, a test asserts it). `ReLUK` multiplies for `k <= 4`, `GELU` and `xGELU` call `exact_gelu`, `GoLU` caps its inner exponent from the dtype's maximum: float32 results move by rounding.
- **D-035: `MonotonicityLayer`.** `cumulative_exp` is `exponential` with clipping forced (bit-identical, both keys kept); new `anchor` (`"range_min"` keeps `normalized_softmax` inside `value_range`); float16 and bfloat16 are computed in float32 and cast back; the warning for unclipped `exponential` is a `logger.warning` record, not a `UserWarning`.
- **D-040: integer input, an emptied row, the LeakyReLU slope figure.** `AdaptiveTemperatureSoftmax`, `ScalableSoftmax`, `Sparsemax`, `ThreshMax`, `MonotonicityLayer`, `RoutingProbabilitiesLayer` and `ProbabilityOutput('softmax')` now promote an integer input through `common.as_floating` instead of raising a backend dtype error; `SigSoftmax` the layer promotes to its compute dtype (it was `keras.config.floatx()`, the same under the default policy). The functions `scalable_softmax` and `thresh_max` promote to `keras.config.floatx()`. A row emptied by `logit_mask` is zeros for `scalable_softmax` and uniform for `softmax` and `harmax` (the D-014 sentence that said zeros for every strategy is superseded). The LeakyReLU slope error is stated with its slope: 1.5e-8 at 0.2, 2.2e-8 at 0.01.
- **D-042: review pass 2.** `AdaptiveTemperatureSoftmax` has a finite gradient on every lane of a row that holds a `-inf` logit (it was NaN on all of them; the output is unchanged). `RoutingProbabilitiesLayer` and the `ProbabilityOutput` routing strategies declare the promoted float dtype for an integer or bool input (they declared the integer). `common.as_floating` refuses complex, string, bytes and object input with `ActivationArgumentTypeError`; `HarMax` and `sigsoftmax`/`log_sigsoftmax` use it, so a complex input no longer loses its imaginary part silently. `Sparsemax` and the routing layers accept a raw `tf.Variable` (`as_floating` reads it into a tensor). The routing cost at `N = 1e6` is restated through the layer (+453 to +511 MB, not +325 MB).
- **D-007, D-021: no behaviour change beyond the above.** The inline dtype idiom is replaced by `common.dtype_name` and `common.widened_dtype` (a torch-style dtype name now widens too); the adaptive, GoLU, `ReLUK` and routing citations are corrected.
