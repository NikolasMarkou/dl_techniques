# activations

Keras 3 activation layers and activation functions for the `dl_techniques` library, plus a string-keyed factory that builds them. Import path: `dl_techniques.layers.activations`. Source path: `src/dl_techniques/layers/activations/`.

## What it is for

A neural network needs non-linearities and output normalizers (softmax and its relatives). Keras ships a few. This package adds the ones the library's models and layers need that Keras does not have, such as GoLU, Mish, hard swish, ReLU-k, sparsemax, thresh-max, a hierarchical routing tree and a monotonic-output layer. It also fixes two small numeric problems in Keras: at float64, TensorFlow builds the GELU constant `sqrt(2)` and the LeakyReLU slope in float32, which makes float64 results slightly wrong. The package carries exact versions that use the input's dtype.

Every layer here has full `get_config()` serialization and is registered with Keras, so a model that contains it can be saved to `.keras` and loaded again. Activations can be picked by a string key, which lets a config file choose the activation without hardcoding a class.

## How it works

Three groups of code:

- **Layers**, one module per family (`golu.py`, `mish.py`, `sparsemax.py`, ...). Most are stateless and element-wise. A few have weights (`DifferentiableStep`, `ThreshMax`, the `x*` variants, `RoutingProbabilitiesLayer` in trainable mode).
- **Registered functions**: `exact_gelu`, `exact_leaky_relu`, `gelu_tanh`, `scalable_softmax`, `sigsoftmax`, `log_sigsoftmax`, `soft_value_range`. Plain callables that survive a `.keras` round trip, which a lambda or `functools.partial` would not.
- **Helpers and factory**: `factory.py` builds layers from string keys; `common.py` handles a layer's `activation=` argument (string, `None`, callable or serialized dict) and axis arithmetic.

```mermaid
flowchart LR
    key["string key + kwargs"] --> F["factory.create_activation_layer"]
    F --> R["ACTIVATION_REGISTRY<br/>26 keys"]
    R --> L["layer class"]
    spec["activation= argument<br/>of another layer"] --> C["common.resolve_activation"]
    C --> E["exact_activations<br/>EXACT_ACTIVATIONS"]
    C --> K["keras.activations.get"]
    L --> N["common.axis_is_in_range /<br/>normalize_axis"]
```

The factory rejects any keyword the key does not declare, checks values (for example `k` of `relu_k` must be a positive int), merges the registry defaults with your keywords, and builds the class. Every failure comes out as one `ValueError`.

## Files

- `__init__.py` - public surface. `__all__` has 43 names: 6 factory names, 11 functions, 26 layer classes.
- `factory.py` - `ACTIVATION_REGISTRY` (26 keys), `ActivationType`, `create_activation_layer`, `resolve_activation_layer`, `create_activation_from_config`, `validate_activation_config`, `get_activation_info`.
- `common.py` - `activation_spec`, `resolve_activation`, `serialize_activation` (a layer's `activation` argument), and `axis_is_in_range`, `normalize_axis`.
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
- `adaptive_softmax.py` - `AdaptiveTemperatureSoftmax`, softmax with an entropy-driven inverse temperature (arXiv 2410.01104); registry key `adaptive_temperature_softmax`.
- `harmax.py` - `HarMax`, `d_i^-n / sum_j d_j^-n` for distances.
- `soft_value_range.py` - `SoftValueRange` and function `soft_value_range`, a smooth stand-in for `clip`.
- `monotonicity_layer.py` - `MonotonicityLayer`, turns raw scores into a non-decreasing sequence (6 methods).
- `routing_probabilities.py` - `RoutingProbabilitiesLayer`, a factorized bit-code output head (`d = ceil(log2 N)` logits for `N` classes), deterministic or trainable.
- `probability_output.py` - `ProbabilityOutput`, one wrapper over the probability strategies in `PROBABILITY_STRATEGIES`, chosen by string (the stored key is the registry key; `PROBABILITY_ALIASES` maps the short spellings).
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

Handle an `activation=` argument in your own layer:

```python
from dl_techniques.layers.activations.common import (
    activation_spec, resolve_activation, serialize_activation,
)

# __init__:    self.activation = activation_spec(activation)
# call():      y = resolve_activation(self.activation)(x)
# get_config:  "activation": serialize_activation(self.activation)
```

Registry keys: `adaptive_temperature_softmax`, `basis_function`, `differentiable_step`, `elu_plus_one`, `gelu`, `golu`, `hard_sigmoid`, `hard_swish`, `harmax`, `hierarchical_routing`, `mish`, `monotonicity`, `relu`, `relu_k`, `routing_probabilities`, `saturated_mish`, `scalable_softmax`, `sigsoftmax`, `silu`, `soft_value_range`, `sparsemax`, `squash`, `thresh_max`, `xatlu`, `xgelu`, `xsilu`.

## Things to know

- **One `resolve_activation`.** `common.resolve_activation(identifier, *, allow_layer=False)` is the only resolver and is what the package exports. It reads the one name table (`gelu_tanh.EXTENDED_ACTIVATIONS`), returns a callable and rejects `keras.layers.Layer` instances unless `allow_layer=True`. `resolve_activation_layer` goes through it too, so `resolve_activation_layer('leaky_relu')` holds `exact_leaky_relu` and the tanh spellings work there.
- **Exact GELU and LeakyReLU.** `resolve_activation` and `resolve_activation_layer` map the strings `"gelu"` and `"leaky_relu"` to `exact_gelu` and `exact_leaky_relu`. At float32 these are bit-identical to Keras. At float64 they are exact where Keras is off by up to 5e-9 (GELU) or 2.2e-8 relative (LeakyReLU slope). `common.serialize_activation` writes the two names back, so configs stay strings. A stock Keras layer given the callable directly stores a function dict instead. Do not rename these functions to `gelu` or `leaky_relu`: Keras would serialize them as the bare string and reload stock behavior.
- **The factory is strict.** An unknown keyword raises `ValueError` and names the accepted ones. Only `name`, `dtype`, `trainable`, `activity_regularizer` and `autocast` are accepted on top of the key's own parameters. Callers only need to catch `ValueError`, even for type errors.
- **`'relu'` builds `keras.layers.ReLU`**, not a class from this package. `'gelu'` and `'silu'` build the `GELU` and `SiLU` layers from `expanded_activations.py`.
- **`'routing_probabilities'` and `'hierarchical_routing'` build the same class.** The first defaults to `mode='deterministic'` (cosine basis, no trainable weights), the second to `mode='trainable'` and requires `output_dim`.
- **`ProbabilityOutput` is not a factory key.** Import it directly. Its `logit_mask` argument reaches the `softmax`, `scalable_softmax` and `harmax` strategies; any other type raises `ValueError` when one is passed. The word `mask` is reserved for Keras: an implicit `(batch, time)` mask from `Embedding(mask_zero=True)` is carried to the output and never applied to the logits.
- **`AdaptiveTemperatureSoftmax` is the form of the paper, not a monotone schedule**: `beta = max(polyval(coeffs, H), 1)` multiplies the logits where `H > entropy_threshold`; at the default coefficients `beta` peaks at 2.42 at `H = 4.41` (at least 83 classes) and is back to 1 by `H = 6`. Passing `polynomial_coeffs=[]` raises; `None` gives the paper's coefficients; `min_temp`/`max_temp`/`eps` no longer exist.
- **`ThreshMax` suppresses, it does not zero.** Use `Sparsemax` for exact zeros. `slope_initializer=None` (the default) starts the slope at `slope`; an explicit initializer wins and a non-default `slope` beside it raises.
- **`DifferentiableStep` and `ThreshMax` use a negative L2 coefficient on purpose** (`L2_custom(-1e-3)` and `L2_custom(-1e-4)`) so the slope drifts steeper. Slope is clipped to `[1, 10]` and `[1, 50]` respectively; both take `slope_regularizer` and `slope_constraint`. `L2_custom` is a plain sum, so for `DifferentiableStep` the reward scales with the feature count (1024 features: -1.024 at init, -102.4 at the cap). A constraint with no finite `max_value` beside a negative coefficient logs a warning. Do not flip the sign.
- **`SaturatedMish` overshoots** its plateau in the default `mode="blend"` (max about 3.1277 at the defaults); `mode="soft_cap"` does not (max exactly `mish(alpha)`, monotone above Mish's minimum). The bare `saturated_mish` function takes the same `mode` and defaults `mish_at_alpha=None`, meaning `mish(alpha)`, so it matches the layer.
- **`MonotonicityLayer` methods differ in which arguments they honor.** `sigmoid` and `normalized_softmax` require `value_range`; `exponential` with `clip_inputs=False` logs a warning and can overflow; prefer `cumulative_exp` (the same method with clipping forced). `normalized_softmax` takes `anchor="range_min"` to start at `value_range[0]` and stay inside the range. The input clip and `max_spacing` give zero gradient where they bind; float16/bfloat16 are computed in float32.
- **`RoutingProbabilitiesLayer` is a factorized bit-code head, not a hierarchical softmax.** Every level of the tree shares one logit, so it has `d` degrees of freedom for `N` classes and costs O(N) compute and memory per row; `label_log_prob` is the O(d) path for a loss, and `output="log_probs"` is finite where the probabilities underflow. It has no `epsilon` and no renormalization. Under float16 it returns float32 on purpose, because leaf masses underflow in float16. Deterministic mode needs `input_dim >= num_decisions` and logs a warning below `2 * num_decisions`. Opt-in knobs: `bias_initializer="balanced"` (trainable mode) removes the zero-logit prior skew of a non-power-of-two `output_dim` (cross-entropy of uniform labels 2.495 against `ln 10` = 2.303 at `N = 10`); `logit_scale` and `trainable_logit_scale` lift the `l2` confidence ceiling `sigmoid(1/sqrt(d))**d` (0.150 at `N = 16`). The input path runs in float32 or wider and the weights are `autocast=False`, so `mixed_float16` does not normalize or project in fp16. An implicit Keras mask is dropped when `axis` lies inside the mask's rank.
- Backend-agnostic: all math uses `keras.ops`. Tested on the TensorFlow backend (TensorFlow 2.18, Keras 3.8).
