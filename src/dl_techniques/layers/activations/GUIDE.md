# Activation Layer Implementation Guide

This guide establishes the architectural standards, coding conventions, and best practices for implementing new activation layers within the `dl_techniques` framework.

**Goal:** Ensure all activation functions, from simple non-linearities to complex learnable gates, share a consistent API, guarantee numerical stability across backends, and integrate seamlessly with the centralized factory system.

---

## 1. Core Design Philosophy

### The "Factory First" Approach
All activation layers must be registered in the central factory. This allows models to define activations via string configuration (e.g., in YAML/JSON configs) without hardcoding class imports.
*   **Do not** create standalone scripts that cannot be imported by the factory.
*   **Do** define strict parameter validation logic in the factory registry.

### Keras 3.0 Compliance
*   **Backend Agnostic:** Use `keras.ops` for all mathematical operations. **Absolutely no** `tf.*`, `torch.*`, or `jax.*` primitives inside the layer logic.
*   **Serialization:** Every layer must be decorated with
    `@register_dl_technique("dl_techniques.layers.activations.<module>")`, imported from
    `dl_techniques.utils.keras_registration`, and implement a complete `get_config()`.

    ```python
    import keras
    from dl_techniques.utils.keras_registration import register_dl_technique

    @register_dl_technique("dl_techniques.layers.activations.golu")
    class GoLU(keras.layers.Layer):
        ...
    ```

    `keras.saving.get_registered_name(GoLU)` resolves to
    `dl_techniques.layers.activations.golu>GoLU` (re-verified 2026-12-10). The package string is the
    defining module's dotted path; only under `dl_techniques.models` is anything stripped (its
    family directories and its subfamily containers `image_restoration`, `keypoints`,
    `super_resolution`, `sam`), because a family is a filing decision, not a namespace.

    **Never a bare `@keras.saving.register_keras_serializable()`.** Its key `Custom>ClassName` is
    independent of the defining module, so two same-named classes claim one registry slot and the
    last import silently wins every deserialization of both. The helper additionally binds
    `Custom>ClassName` as a legacy alias, which is why pre-2026-08-29 archives still load.
*   **Stateless vs. Stateful:**
    *   If the activation has **no parameters** (e.g., `GELU`, `Mish`), it is stateless.
    *   If the activation **learns** (e.g., `DifferentiableStep`, `ThreshMax(trainable_slope=True)`, `xGELU`, `RoutingProbabilitiesLayer(mode="trainable")`), it is stateful. Weights must be created in `build()`.

---

## 2. API Standards & Naming Conventions

To maintain consistency across the library, adhere to these naming standards:

### Class Naming
*   **Standard:** CamelCase without a suffix (e.g., `Sparsemax`, `ThreshMax`, `Mish`), also for every new class.
*   **Expanded variants:** prefix with `x` for expanded gating ranges (e.g., `xGELU`, `xSiLU`).
*   Legacy `Layer` suffix, kept because the registered name is the serialization key and is never renamed: `SquashLayer`, `MonotonicityLayer`, `RoutingProbabilitiesLayer`.
*   Registered but not keyed (built directly, not through `create_activation_layer`): `ProbabilityOutput`, `ExactLeakyReLU`. Every other exported class has a key in `ACTIVATION_REGISTRY`.
*   **Registry keys** are snake_case and equal the module name when the module holds one layer; `ActivationType` and the registry keys are the same set (a test asserts it).
*   **Function and layer pairs:** a function and its layer live in one module, the function in snake_case and the layer in CamelCase, and the layer's `call` runs the function (or one private helper both share), so the math exists once (`mish` / `Mish`, `sigsoftmax` / `SigSoftmax`, `soft_value_range` / `SoftValueRange`, `scalable_softmax` / `ScalableSoftmax`, `thresh_max` / `ThreshMax`). A layer whose formula another exported function already holds calls that function (`GELU` and the `xGELU` gate call `exact_gelu`; `SiLU` and `BasisFunction` call `keras.ops.silu`).
*   **Resolvers** state the return type in the name: `resolve_activation` returns a callable, `resolve_activation_layer` returns a Layer. There is one implementation of each, `common.resolve_activation(identifier, *, allow_layer=False)`; do not write another.
*   **Private helpers** start with an underscore; helpers shared between modules are public and live in `common.py`. Name a result by its meaning (`shifted_wide`, not `shifted_f32`).

### Parameter Standards

| Parameter Concept | Standard Name | Forbidden Names | Default Value |
| :--- | :--- | :--- | :--- |
| **Operation Axis** | `axis` | `dim`, `channel_axis` | `-1` |
| **Stability Constant** | `epsilon` | `eps`, `min_val` | a literal in the signature, or `None` resolved to `keras.config.epsilon()` in `__init__` and serialized resolved |
| **Explicit per-logit mask** | `logit_mask` | `mask` (reserved for Keras) | `None` |
| **Output size** | `output_dim` | `classes`, `units` | `None` (infer if possible) |
| **Learnable Slope** | `slope` | none | `10.0` (`ThreshMax`) |
| **Gating Scale** | `alpha` | none | `1.0` |

A paper's own symbol may stay when the docstring maps it to what it does: `n` in `HarMax`, `k` in `ReLUK`, `alpha`, `beta` and `gamma` in `GoLU`, `scale` in `scalable_softmax`. Do not rename them. The forbidden names are the guarded ones: a test fails when a constructor of an exported class takes one.

### Standard Constructor Signature
```python
def __init__(
    self,
    axis: int = -1,
    epsilon: float = 1e-7,
    # ... layer specific args ...
    **kwargs: Any
) -> None:
    super().__init__(**kwargs)   # first
    # Validation logic here (types and scalar ranges), then the attributes.
    # No weights and no tensors in __init__.
```

### Integer input
Keras autocasts a floating input to the compute dtype and leaves an integer one alone, so a layer that does float arithmetic must decide what an integer means. The rule: a layer that normalizes a row or builds a monotone row calls `inputs = common.as_floating(inputs, self.compute_dtype)` first thing in `call` (and in `log_prob` and `label_log_prob`), a function calls `common.as_floating(x, keras.config.floatx())`. Never write a second promotion, never hard-code `"float32"`, never cast an integer to the input's own dtype. The element-wise layers are exempt: an integer has no sensible element-wise meaning for most of them (`gelu`, `mish`, `silu` raise the backend's dtype error), and none may return silent zeros. `as_floating` also refuses a complex, string or bytes input with `ActivationArgumentTypeError` (a cast would drop the imaginary part) and reads a raw `tf.Variable` into a tensor (`moveaxis` reads `x.ndim`, which a variable lacks). A layer declares the promoted dtype symbolically too (`compute_output_spec` reads `floating_dtype_name`). Guard: `test_the_integer_input_contract.py` (every registry key and `ProbabilityOutput` type must be in exactly one of `PROMOTING`, `REFUSES` and `WORKS`, which the test checks for an activation that raises and for one that does not).

### Masking
The word `mask` in a `call` signature is reserved for Keras: when `call` has a parameter named `mask`, Keras fills it with the implicit `(batch, time)` mask of `Embedding(mask_zero=True)` or `Masking`, which collides with a per-logit mask: it raises on a shape mismatch and, on Keras 3.8, corrupts the output silently when batch, time and the class count are all equal. So:

*   an explicit per-logit mask is the argument `logit_mask`; a row emptied by `logit_mask` returns zeros from `scalable_softmax` and a uniform row over all entries from `softmax`, `harmax` and `square_root_simplex` (pinned by `test_a_row_emptied_by_logit_mask.py`). `square_root_simplex` has one more edge row: kept coordinates that are all 0 give a uniform row over the kept entries, with zero gradient;
*   a shape-preserving layer carries the implicit mask: put `ElementwiseActivationMixin` before `keras.layers.Layer` (it defines `compute_mask` as the identity and `compute_output_shape` as the identity, and Keras then sets `supports_masking`), or define `compute_mask` yourself where the mask is not the layer's to carry (`ProbabilityOutput`, `RoutingProbabilitiesLayer`);
*   an implicit mask never raises and never warns.

Guards: `test_the_activations_keep_the_mask_without_a_warning.py` and the `call` signature check in `test_the_public_surface_matches_the_docs.py`.

### Error contract
`common.py` owns two classes: `ActivationArgumentError(ValueError)` for a wrong value and `ActivationArgumentTypeError(ActivationArgumentError, TypeError)` for a wrong type, so a caller can catch either family. Do not raise a bare `ValueError` or `TypeError` in this package (an AST test in `test_common.py` asserts it). Message form: `"<param> must be <constraint>, got <value!r>"`. Shared validators, all in `common.py`:

*   `validate_axis_arg(name, axis, *, allow_none=False)` in `__init__`: refuses `bool` and non-integers, accepts NumPy integers, returns a Python `int`;
*   `check_axis(axis, shape_or_rank, *, name="axis")` in `build`, `call` and `compute_output_shape`: the range against the rank in hand;
*   `require_bool(name, value)` and `require_finite(name, value, *, positive=False, non_negative=False)` for the scalar hyperparameters.

Types and scalar ranges are checked in `__init__`; rank and extent contracts are checked in `build`, `call` and `compute_output_shape` through the same helper. The factory states no value rule: `create_activation_layer` re-raises a constructor error as `ActivationArgumentError` with the original as `__cause__`.

### Dtype contract
All dtype decisions go through `common.dtype_name` and `common.widened_dtype` (and `floating_dtype_name`, or `as_floating` which applies it, where a non-float input has a default). No inline `getattr(dtype, "name", ...)` idiom, no hard-coded `"float32"` (it silently narrows float64), no `==` between a dtype object and a string, no `keras.backend.standardize_dtype` (banned in `src/`). The rule is widen only: float16 and bfloat16 compute in float32, float32 and float64 stay. Constants are Python floats; a constant that needs a tensor uses `keras.ops.cast(value, inputs.dtype)`. A layer returns its compute dtype (`RoutingProbabilitiesLayer` returning float32 for a float16 input is the declared exception). A sub-layer receives `dtype=self.dtype_policy`; only `ProbabilityOutput` owns one. Guards: `INLINE_DTYPE_IDIOM_ALLOWLIST` in `test_common.py` (empty), `test_the_dtype_floor_never_narrows.py`, `test_the_activation_constants_follow_the_input_dtype.py`.

### Layer checklist
Every layer in the registry, `ProbabilityOutput` and `ExactLeakyReLU` is tested for items 2, 4, 7, 9 and 10 and for `layer(x, training=False)` (`test_the_layer_contract_holds_for_every_activation.py`, `test_the_activations_run_under_jit.py`, whose JAX arm skips when JAX is not installed) and for the axis rule (`test_the_axis_argument_contract.py`). The other items are reviewed, not tested:

1.  `super().__init__(**kwargs)` first, then validation, then attributes. No weights, no tensors in `__init__`.
2.  Every constructor argument is stored under its own name and returned by `get_config()` under the same name (`ThreshMax` stores `slope` as `slope_initial_value` and still writes the key `slope`).
3.  A default that depends on global state (`keras.config.epsilon()`, a default regularizer or constraint) is resolved in `__init__` and serialized resolved.
4.  `cls.from_config(layer.get_config())` has an equal config and gives identical output.
5.  Weights are created in `build` only; `build` is idempotent; a contract enforced in `build` is enforced again in `call`.
6.  `call(self, inputs, training=None)` only when `training` is used. Do not add an unused `training` to a new layer; do not churn an existing signature.
7.  `compute_output_shape` works on an unbuilt layer and applies the same checks as `call`.
8.  A shape-preserving layer uses `ElementwiseActivationMixin` (see Masking).
9.  The output dtype is the compute dtype (see the dtype contract).
10. The layer works under jit on every backend that is installed.
11. No custom `__repr__` unless a test asserts it.

### Logging
Construction logs at `debug` at most. A `logger.warning` is for an ignored or risky argument (`warn_if_unbounded_reward`, routing's deterministic-mode kwargs). Never log and then raise. No `warnings.warn` (pytest runs with `filterwarnings = error::UserWarning`, so it turns a construction into a failure) and no `print`. Nothing logs from `call`.

### Typing and style
One annotation style: `Tuple[Optional[int], ...]` for shapes and `Dict[str, Any]` for configs (no bare `tuple`); `Optional[Any]` where an annotation would otherwise name a function. One `typing.Literal` per concept, read with `typing.get_args` (`ActivationType`, `ProbabilityType`, `MonotonicityMethod`), never a second copy of the list. Use `math.pi`, not numpy, for a constant.

---

## 3. Mathematical Standards & Ops

**CRITICAL:** Activations are the most sensitive components regarding numerical stability.

### 3.1. The `keras.ops` Rule
All math must use Keras 3 operations to ensure cross-backend compatibility.

```python
# CORRECT
import keras

x = keras.ops.sigmoid(x)
x = keras.ops.maximum(x, 0.0)

# INCORRECT
import tensorflow as tf
import numpy as np

x = tf.nn.sigmoid(x)
x = np.maximum(x, 0) # Breaks symbolic tracing
```

### 3.2. Numerical Stability
Always protect divisions, square roots and logarithms, and choose the protection by what it does to a healthy value.

```python
# CORRECT
safe_norm = keras.ops.sqrt(squared_norm + self.epsilon)        # sqrt has an infinite gradient at 0
log_p = keras.ops.log_softmax(logits, axis=self.axis)          # log space, not log(softmax(x) + epsilon)
floored = keras.ops.maximum(distance, floor)                   # a floor is inert while distance > floor

# INCORRECT
norm = keras.ops.sqrt(squared_norm)                            # NaN gradient at 0
log_p = keras.ops.log(probabilities + self.epsilon)            # shifts every probability, not only the tiny ones
```

Take the floor from `dl_techniques.utils.dtype_policy.stability_floor(dtype, epsilon)` (the larger of `epsilon` and the dtype's smallest normal), as `HarMax` does, so a literal such as `1e-46` cannot round to zero in float32.

### 3.3. Broadcasting
When working with `axis`, ensure auxiliary tensors broadcast correctly against the input.

```python
# Handling axis logic
ndim = len(input_shape)
# Normalize negative axis
actual_axis = self.axis if self.axis >= 0 else ndim + self.axis

# Reshaping scalars/vectors to broadcast
target_shape = [1] * ndim
target_shape[actual_axis] = -1
param_broadcast = keras.ops.reshape(param, target_shape)
```

---

## 4. Implementation Patterns

### Pattern A: Stateless Activation (Math Function)
For fixed mathematical functions (e.g., `Mish`, `HardSwish`). The mixin carries the implicit mask and keeps the shape, so the class needs no `compute_output_shape`.

```python
import keras
from dl_techniques.layers.activations.common import ElementwiseActivationMixin
from dl_techniques.utils.keras_registration import register_dl_technique

@register_dl_technique("dl_techniques.layers.activations.my_activation")
class MyActivation(ElementwiseActivationMixin, keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # No weights to initialize

    def call(self, inputs):
        # Pure math
        return inputs * keras.ops.tanh(keras.ops.softplus(inputs))
```

### Pattern B: Learnable Activation (Stateful)
For activations with trainable parameters (e.g., `DifferentiableStep`, `RoutingProbabilitiesLayer(mode="trainable")`).

```python
import keras
from dl_techniques.layers.activations.common import ElementwiseActivationMixin
from dl_techniques.utils.keras_registration import register_dl_technique

@register_dl_technique("dl_techniques.layers.activations.trainable_activation")
class TrainableActivation(ElementwiseActivationMixin, keras.layers.Layer):
    def __init__(self, initializer='ones', **kwargs):
        super().__init__(**kwargs)
        self.initializer = keras.initializers.get(initializer)

    def build(self, input_shape):
        # Create weights here, NOT in __init__
        self.alpha = self.add_weight(
            name="alpha",
            shape=(),  # or (input_shape[-1],) for per-channel
            initializer=self.initializer,
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs * self.alpha

    def get_config(self):
        config = super().get_config()
        config["initializer"] = keras.initializers.serialize(self.initializer)
        return config
```

---

## 5. Factory Integration Checklist

When adding a new layer, you must update `dl_techniques/layers/activations/factory.py`.

1.  **Define Type Literal:** Add your layer string key to `ActivationType`.
2.  **Update Registry:** Add an entry to `ACTIVATION_REGISTRY`.
3.  **Parameter Definition:**
    *   `required_params`: Params that **must** be passed (raising error if missing). List a constructor argument here when it has no default.
    *   `optional_params`: do not write it. The module reads it from the signature of `MyNewActivation.__init__` at import, so every constructor argument with a default is reachable through the factory with its real default. A registry default that must differ from the constructor's goes in `_OPTIONAL_OVERRIDES`, with a comment saying why.

**Example Registry Entry:**
```python
'my_new_act': {
    'class': MyNewActivation,
    'description': 'Description of what it does.',
    'required_params': [],
    'use_case': 'Brief note on when to use it.'
}
```

4.  **Validation Logic:** None in the factory. `validate_activation_config` builds the class and discards it, so put every value check (e.g., `slope` must be positive) in the constructor, where it also guards direct construction.
5.  **Docs and guards:** add the key to the "Registry keys" list of `README.md` and the "Registered keys" list of `AGENTS.md`, name the module in both file lists, and run `tests/test_layers/test_activations/test_the_public_surface_matches_the_docs.py` and `tests/test_layers/test_factory_registry_drift.py`. The package docs state no count; the counts quoted outside the package are checked against `__all__` and `ACTIVATION_REGISTRY`, so the first test names the document to edit.

---

## 6. Common Pitfalls to Avoid

1.  **Mixing Types in `__init__`:** Do not assume inputs are tensors in `__init__`. Use `build()` for shape-dependent logic.
2.  **Implicit Integer Conversion:** When performing math on shapes, cast explicitly.
    ```python
    # Bad
    uniform_prob = 1.0 / num_classes 
    
    # Good
    uniform_prob = 1.0 / keras.ops.cast(num_classes, x.dtype)
    ```
3.  **Missing `get_config` Updates:** If you add `self.beta` in `__init__`, it **must** appear in `get_config`.
4.  **Forgetting `@register_dl_technique`:** This causes model loading to fail with "Unknown layer".
5.  **Re-implementing Standard Layers:** If Keras has an optimized kernel (like `relu6`), call the op (`keras.ops.relu6`) rather than wrapping a stock layer in a sub-layer, unless you are specifically modifying the logic (e.g., `ReLUK`).
6.  **Naming a parameter `mask` or `eps`:** `mask` in `call` is filled by Keras with the implicit timestep mask (use `logit_mask`), and `eps` is the forbidden spelling of `epsilon`; a test fails on either.
7.  **Raising a bare `ValueError` or `TypeError`, or calling `warnings.warn`:** raise `ActivationArgumentError` or `ActivationArgumentTypeError`, and log through `dl_techniques.utils.logger`. `pytest` turns a `UserWarning` into a failure.
8.  **Re-typing a helper:** a hand-written axis check, the inline dtype-widening idiom or a second name-to-callable table is a copy of something in `common.py` or `gelu_tanh.py`; import it. A value or rule that must live in two places is a duplication smell, so centralize it.

---

## 7. Migration of Legacy Code

If refactoring older activation functions:
1.  **Remove `tf.math`:** Replace all TensorFlow primitives with `keras.ops`.
2.  **Standardize Axes:** Ensure `axis` defaults to -1 and handles negative indexing.
3.  **Clean Configs:** Ensure `get_config` returns serialized initializers/regularizers, not the objects themselves (use `keras.initializers.serialize`).
4.  **Add Type Hints:** Ensure `call` takes `keras.KerasTensor` and returns `keras.KerasTensor`.