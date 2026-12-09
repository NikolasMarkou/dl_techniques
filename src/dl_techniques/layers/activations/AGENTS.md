# activations

Path: `src/dl_techniques/layers/activations`
Purpose: Keras 3 activation and probability-output layers, registered activation functions, the string-keyed factory that builds them, and the shared `activation=` argument helpers used across `layers/`.

## Scope

In this package (the `*.py` modules, `README.md`, `AGENTS.md` and `GUIDE.md`, no subdirectories; `__all__` and `ACTIVATION_REGISTRY` are the lists of what is exported and what the factory builds, and no count of either is repeated in this directory's docs):

- Element-wise activations: `GoLU`, `Mish`, `SaturatedMish`, `HardSigmoid`, `HardSwish`, `BasisFunction`, `ReLUK`, `DifferentiableStep`, `GELU`, `SiLU`, `xGELU`, `xSiLU`, `xATLU`, `EluPlusOne`, `ExactLeakyReLU`, `SoftValueRange`.
- Normalizers and probability outputs: `Sparsemax`, `ThreshMax`, `SigSoftmax`, `ScalableSoftmax`, `AdaptiveTemperatureSoftmax`, `HarMax`, `SquashLayer`, `MonotonicityLayer`, `RoutingProbabilitiesLayer`, `ProbabilityOutput`.
- Registered plain functions: `exact_gelu`, `exact_leaky_relu`, `gelu_tanh`, `scalable_softmax`, `sigsoftmax`, `log_sigsoftmax`, `soft_value_range`.
- `factory.py` (registry and builders) and `common.py` (activation-argument trio, axis helpers, `widened_dtype`, `require_finite`).

Not here: models, normalization layers, FFN layers. Those call into this package (`layers/ffn`, `layers/attention`, `layers/conv_blocks`, models and others import `layers.activations.common`; find them with an AST walk over `src/`, not a grep, which also finds docstrings). The `relu` factory key builds `keras.layers.ReLU`, not a class defined here.

## Architecture

```mermaid
flowchart TD
    init["__init__.py (__all__)"] --> factory
    init --> layers
    factory["factory.py<br/>ACTIVATION_REGISTRY"] --> layers["layer modules"]
    layers --> common["common.py"]
    common --> gelu_tanh["gelu_tanh.py"]
    common --> exact["exact_activations.py"]
    gelu_tanh --> exact
    common --> ser["utils/activation_serialization.py"]
    prob["probability_output.py"] --> layers
```

Import direction, derived from the imports (an AST walk over the package): `exact_activations.py` imports nothing local at module level (`ExactLeakyReLU.call` imports `common.dtype_name` inside the method: `common` imports `exact_activations`, so a top-level import would cycle). `gelu_tanh.py` imports `exact_activations` (`EXACT_ACTIVATIONS`). `common.py` imports `exact_activations` (`exact_name`) and `gelu_tanh` (`EXTENDED_ACTIVATIONS`). `expanded_activations.py` also imports `exact_activations` (`exact_gelu`). Every other layer module imports `.common` for the mixin, the axis helpers, the dtype helpers or the error classes (`harmax`, `sigsoftmax`, `scalable_softmax`, `sparsemax`, `squash`, `adaptive_softmax`, `thresh_max`, `differentiable_step`, `monotonicity_layer` call `check_axis`; `routing_probabilities` uses `axis_is_in_range` and `normalize_axis` with its own message). `probability_output.py` imports `Sparsemax`, `ScalableSoftmax`, `ThreshMax`, `AdaptiveTemperatureSoftmax`, `HarMax`, `SigSoftmax`, `RoutingProbabilitiesLayer`. `factory.py` imports every registry class (not `ProbabilityOutput`, `ExactLeakyReLU`). `__init__.py` imports everything.

Factory control flow (`create_activation_layer`): `activation_type` must be a `str` (else `ValueError`); registry lookup via `.get`; reject undeclared kwargs (before the `try`, so the marker survives); then, inside the `try`, the two generic checks (key exists, required params present), defaults then kwargs, apply `name=`, instantiate once. The factory states no value rule: `validate_activation_config` builds the class and discards it, and `create_activation_layer` does not call it. Everything after the strict check is inside `try/except (TypeError, ValueError)` that re-raises one `ValueError("Failed to create <type> layer (<Class>). Provided keys: ... Error: ...")` with the constructor's text after `Error:`; nothing is logged at error level.

Each entry's `optional_params` is derived from `inspect.signature(cls.__init__)` when `factory.py` is imported (`_derive_optional_params`); `_OPTIONAL_OVERRIDES` is the one place a registry default differs from the constructor (`hierarchical_routing`: `mode="trainable"`).

`resolve_activation(identifier, *, allow_layer=False)` (`common.py`, the only resolver, also the package export) order: `None` to `keras.activations.linear`; `str` to `gelu_tanh.EXTENDED_ACTIVATIONS` (the exact `gelu` and `leaky_relu`, the three tanh spellings) else `keras.activations.get`; `dict` to `keras.activations.deserialize`, which must give a callable (else `ValueError`); other must be callable else `ValueError`; then `_deserialize_activation(resolved, allow_layer=allow_layer)` rejects a `keras.layers.Layer` with `ValueError` unless `allow_layer=True`. The former callers of the deleted `gelu_tanh.resolve_activation`, which accepted a Layer (`hierarchical_mlp_stem`, `mobile_one_block`, `reparam_large_kernel_conv`, `geglu_ffn`, `fastvit/model`, `fastvit/components`, `topolm/components`, `bert/model`), pass `allow_layer=True` to keep that contract.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public surface, `__all__` | The factory names and `ActivationType`, the functions, the layer classes. Exports `common.resolve_activation`. Every exported function is registered except `resolve_activation`, which is plain |
| `factory.py` | `ACTIVATION_REGISTRY`, `ActivationType`, `create_activation_layer`, `resolve_activation_layer`, `create_activation_from_config`, `validate_activation_config`, `get_activation_info`, `STRICT_DROPPED_KEY_MARKER`, `_KERAS_BASE_PARAMS` | `ActivationType` is the set of keys. Marker and frozenset are deliberate copies of the ones in other factories, pinned by a test |
| `common.py` | `activation_spec`, `resolve_activation`, `serialize_activation`, `axis_is_in_range`, `normalize_axis`, `validate_axis_arg`, `check_axis`, `dtype_name`, `widened_dtype`, `floating_dtype_name`, `require_finite`, `require_bool`, `ActivationArgumentError`, `ActivationArgumentTypeError`, `constant_initializer_value`, `warn_if_unbounded_reward`, `ElementwiseActivationMixin` | The shared helpers; new helpers go here, not in a new module. `resolve_activation` is a Layer-rejecting wrapper over `utils/activation_serialization.py`. Interface contracts are in each docstring |
| `exact_activations.py` | `exact_gelu`, `exact_leaky_relu`, `ExactLeakyReLU`, `EXACT_ACTIVATIONS`, `substitute_exact`, `exact_name` | Python-float constants follow input dtype. `EXACT_ACTIVATIONS` has exactly the keys `gelu`, `leaky_relu` |
| `gelu_tanh.py` | `gelu_tanh`, `EXTENDED_ACTIVATIONS` | `EXTENDED_ACTIVATIONS` (public, the one name-to-callable table) = `gelu_tanh`, `gelu_approximate`, `gelu_pytorch_tanh` plus `EXACT_ACTIVATIONS`; no resolver lives here |
| `expanded_activations.py` | `BaseActivation`, `GELU`, `SiLU`, `ExpandedActivation`, `xATLU`, `xGELU`, `xSiLU`, `EluPlusOne`, `elu_plus_one_plus_epsilon` | Build one by name with `create_activation_layer` (the module's own `get_activation` is gone). All classes share one registry package string. `BaseActivation` carries `ElementwiseActivationMixin`; `GELU` and the `xGELU` gate call `exact_gelu`, `SiLU` calls `keras.ops.silu`; `EluPlusOne(epsilon=None)` resolves `epsilon` once in `__init__` and `elu_plus_one_plus_epsilon(x, epsilon)` is `exp(min(x, 0)) + relu(x) + epsilon` |
| `golu.py` | `GoLU` | No weights; alpha, beta, gamma are positive finite constants; inner exponent capped at `0.9 * log(finfo(work dtype).max)` (79.85 float32, 638.8 float64), fp16 runs in fp32 (the float32 `exp` overflows at `log(finfo.max)` = 88.7) |
| `mish.py` | `Mish`, `SaturatedMish`, `mish`, `saturated_mish` | `mish`/`saturated_mish` functions are registered and exported; `saturated_mish(mish_at_alpha=None)` means `mish(alpha)`; `mish_at_alpha` computed once in float64 numpy (`logaddexp`) then stored as Python float. `mode` is `"blend"` (default, overshoots: max 3.1277 against 2.9865) or `"soft_cap"` (`mish(alpha - beta * softplus((alpha - x) / beta))`, max exactly `mish(alpha)`, monotone above Mish's minimum); the unknown-mode `ValueError` comes from `_require_mode` |
| `hard_sigmoid.py`, `hard_swish.py` | `HardSigmoid`, `HardSwish` | One expression on `keras.ops.relu6`: `relu6(x + 3) / 6` and `x * (relu6(x + 3) / 6)` (that order: another moves float16 by 3.9e-3). No `build`, no sub-layer, no `__init__` |
| `basis_function.py` | `BasisFunction` | `x * sigmoid(x)` (same function; the quotient form had NaN grad where `exp(-x)` overflows, below x = -88.7 in float32); used by `layers/ffn/power_mlp_layer.py` |
| `relu_k.py` | `ReLUK` | `k` must be `int` > 0 (`ActivationArgumentTypeError` for a non-int or `bool`, `ActivationArgumentError` for a value below 1); `k == 1` skips the power; `k` 2 to 4 is repeated multiplication (bit-exact products), above 4 `keras.ops.power`; construction logs at `debug`; keeps its `__repr__` (a test asserts it) |
| `differentiable_step.py` | `DifferentiableStep` | `slope_regularizer=None` and `slope_constraint=None` resolve in `__init__` to `L2_custom(-1e-3)` and `ValueRangeConstraint(1.0, 10.0)` and are in config; a constant `slope_initializer` outside the constraint range raises; mask through the mixin; `axis` through `validate_axis_arg` / `check_axis`. The reward is a plain sum: -1.024 at init and -102.4 at the cap for 1024 features |
| `squash.py` | `SquashLayer` | `epsilon=None` resolves to `keras.config.epsilon()`, stored resolved; `axis` through `validate_axis_arg` and `check_axis` (its own `compute_output_shape`); mask through the mixin; keeps no custom `__repr__` |
| `sparsemax.py` | `Sparsemax` | `moveaxis` to the last axis, flatten to rank 2, `tau` from a `where`-sum of the sorted logits over the support, no gather. A row with no finite entry is all NaN (like stock softmax). `supports_masking=True` carries the Keras mask, no `logit_mask`. XLA-driven; see Invariants |
| `thresh_max.py` | `ThreshMax`, `thresh_max`, `_threshmax` | `thresh_max` function builds no layer, registered and exported; `slope` weight always created; `slope_initializer=None` means `Constant(slope)`, an explicit initializer wins and a non-default `slope` beside it raises; `supports_masking=True` (carried, not applied); `axis` through `validate_axis_arg` (type, in `__init__` and in `thresh_max`) and `check_axis` (range, in `call` / `compute_output_shape`) |
| `scalable_softmax.py` | `ScalableSoftmax`, `scalable_softmax` | SSMax, `softmax((s*log(n)+b)*z)`; `n` is the count of kept positions from the explicit argument `logit_mask`, else the axis size; `call` has no `mask` parameter (Keras would fill it with the implicit timestep mask), `supports_masking=True` carries that mask to the output. Masked entries use `mask_sentinel`, fully masked rows return zeros. Optional per-head `s`/`b` via `head_axis`, `trainable_bias` (defaults to `trainable_scale`) |
| `sigsoftmax.py` | `SigSoftmax`, `sigsoftmax`, `log_sigsoftmax` | `w = z + log_sigmoid(z)` then `log_softmax(w)` / `softmax(w)` (max shift on `w`); float16/bfloat16 widened to float32; a non-float input is promoted to `keras.config.floatx()`; not shift invariant; `supports_masking=True` carries the Keras mask, no `logit_mask`. Use `log_sigsoftmax` in a cross-entropy |
| `adaptive_softmax.py` | `AdaptiveTemperatureSoftmax` | arXiv 2410.01104 Figure 4: `softmax(x * max(polyval(coeffs, H), 1))` where `H > entropy_threshold`, coefficients highest degree first; registry key `adaptive_temperature_softmax`; `axis`, dynamic class extent, rank >= 2 |
| `harmax.py` | `HarMax` | `softmax(-n * log(clip(d, floor, finfo.max)))`, floor `stability_floor(work_dtype, epsilon)`; integer input cast to the compute dtype; `logit_mask` like `keras.layers.Softmax(mask=...)` (dropped entries get `mask_sentinel`); `supports_masking=True` |
| `soft_value_range.py` | `SoftValueRange`, `soft_value_range` | One shared validator `_validated_bounds`. Two-sided form `hi - sp(W - sp(x - lo)) * (W / sp(W))` with the factor computed once in float64 (`numpy.logaddexp`): no undershoot at any sharpness in exact arithmetic, and float32 rounding can leave at most two ulps below `lo` on some intervals (`TestFloat32RoundingAtTheBound`), which `SoftValueRangeConstraint(enforce_hard_bounds=True)` repairs. The map itself has no hard-clip option; the docstring tables are recomputed by `TestTheModuleDocstringTable` |
| `monotonicity_layer.py` | `MonotonicityLayer`, `MonotonicityMethod`, `MonotonicityAnchor` | The methods are read once with `typing.get_args(MonotonicityMethod)`; one `_accumulate` (anchor, clip, `delta_fn`, spacing, one `cumsum`) serves five of them and `cumulative_exp` is `exponential` with clipping forced (`_clips`; both keys kept, bit-identical); `anchor` (`first_input` default, `range_min` only for `normalized_softmax` and not with a positive `min_spacing`; keeps the output inside `value_range`); float16/bfloat16 computed in float32 through `widened_dtype` (a capped float16 `exp(15)` gave 0 * inf = NaN gradients) and cast back; `supports_masking` through `ElementwiseActivationMixin` (mask carried, never applied); `axis` through `validate_axis_arg` and `check_axis` (`_checked_axis`) resolved against each call's rank (no cached attribute); the unclipped-`exponential` warning is a `logger.warning` |
| `routing_probabilities.py` | `RoutingProbabilitiesLayer` | Factorized bit-code head (`d` logits for `N` classes, `d` degrees of freedom), two modes; log-space leaf log-probabilities from static read-only `(pos, neg)` tables, no clip; `output="probs"\|"log_probs"`, `log_prob`, `label_log_prob` (O(d) per row); custom `compute_output_spec`, `get_build_config`, `build_from_config` |
| `probability_output.py` | `ProbabilityOutput`, `ProbabilityType`, `PROBABILITY_STRATEGIES`, `PROBABILITY_ALIASES` | One table `canonical key -> (class, fixed kwargs)` plus one alias dict; stores and serializes the canonical registry key (`ssmax` -> `scalable_softmax`, `threshmax` -> `thresh_max`, `adaptive` -> `adaptive_temperature_softmax`, `routing` -> `routing_probabilities`, `hierarchical` -> `hierarchical_routing`; `adaptive_softmax` is not a spelling); builds strategy in `__init__`; custom `from_config`; `logit_mask` argument, `needs_length_mask` property, `compute_mask` delegated to the strategy |
| `GUIDE.md` | Authoring guide for new activation layers | Its code samples use `keras.ops` qualified at the call site, like the code in this package |

## Public interface

Factory (`factory.py`, all re-exported):

```python
create_activation_layer(activation_type: ActivationType, name: Optional[str] = None, **kwargs) -> keras.layers.Layer
resolve_activation_layer(activation_type: str, name: Optional[str] = None, **kwargs) -> keras.layers.Layer
create_activation_from_config(config: Dict[str, Any]) -> keras.layers.Layer
validate_activation_config(activation_type: str, **kwargs) -> None
get_activation_info() -> Dict[str, Dict[str, Any]]
```

- `create_activation_layer`: raises only `ValueError`. Undeclared kwarg gives a message containing `STRICT_DROPPED_KEY_MARKER` (`"unsupported parameter(s)"`) and is not re-wrapped. Other failures start with `Failed to create`. `name=` wins over `kwargs['name']`.
- `resolve_activation_layer`: registry key goes to the factory, anything else to `keras.layers.Activation(resolve_activation(activation_type), name=name)` (so `leaky_relu` is `exact_leaky_relu` and the tanh spellings work); kwargs are dropped on the fallback path, with a logged warning naming them.
- `create_activation_from_config`: `ValueError` if not a dict or no `'type'`. Copies the dict.
- `validate_activation_config`: builds the class with the registry defaults overridden by `kwargs` and discards it; the constructor's own exception comes through unchanged (a `TypeError` for `differentiable_step` with `axis='x'`), and the factory re-wraps it as `ValueError`.
- `get_activation_info`: deep copy; mutating the result leaves the registry alone.

Helpers (`common.py`; only `resolve_activation` is in `__all__`; each has its interface contract in its docstring):

```python
activation_spec(activation: Any) -> Any            # dict -> keras.activations.deserialize; else unchanged
resolve_activation(identifier: Any, *, allow_layer: bool = False) -> Callable    # ValueError for a Layer (unless allow_layer) or a non-callable
serialize_activation(activation: Any) -> Any       # exact forms -> "gelu"/"leaky_relu"; else utils serializer
axis_is_in_range(axis: int, rank: int) -> bool     # -rank <= axis < rank
normalize_axis(axis: int, rank: int) -> int        # no range check
validate_axis_arg(name, axis, *, allow_none=False) -> Optional[int]   # type check in __init__; bool refused, NumPy integers returned as int
check_axis(axis, shape_or_rank, *, name="axis") -> int                # range check in build/call/compute_output_shape, returns the normalized axis
dtype_name(dtype) -> str                           # backend-safe name ("torch.float16" -> "float16")
widened_dtype(dtype) -> str                        # float16/bfloat16 -> "float32", else unchanged
floating_dtype_name(dtype, default) -> str         # a floating name is kept, anything else becomes default
require_finite(name, value, *, positive=False, non_negative=False) -> float  # rejects bool, non-number, nan, inf
require_bool(name, value) -> bool
constant_initializer_value(initializer) -> Optional[float]            # the ThreshMax / DifferentiableStep slope check
warn_if_unbounded_reward(layer_name, regularizer, constraint, *, weight="slope") -> bool
```

Exact forms (`exact_activations.py`): `exact_gelu(x)`, `exact_leaky_relu(x, negative_slope=0.2)`, `ExactLeakyReLU(negative_slope=0.3)`, `substitute_exact(identifier)` (swaps only the two stock strings, never raises), `exact_name(activation)` (identity lookup, returns the key or `None`).

Layer constructors (defaults; `tests/test_layers/test_activations/test_the_public_surface_matches_the_docs.py` compares each one with the signature): `GoLU(alpha=1.0, beta=1.0, gamma=1.0)`, `ReLUK(k=3)`, `SaturatedMish(alpha=3.0, beta=0.5, mode='blend')`, `EluPlusOne(epsilon=None)`, `ExactLeakyReLU(negative_slope=0.3)`, `DifferentiableStep(axis=-1, slope_initializer='ones', shift_initializer='zeros', slope_regularizer=None, slope_constraint=None, shift_regularizer=None, shift_constraint=None)`, `ThreshMax(axis=-1, slope=10.0, epsilon=1e-12, trainable_slope=False, slope_initializer=None, slope_regularizer=None, slope_constraint=None)`, `SquashLayer(axis=-1, epsilon=None)`, `AdaptiveTemperatureSoftmax(entropy_threshold=0.5, epsilon=1e-07, polynomial_coeffs=None, max_beta=None, axis=-1, stop_temperature_gradient=False)`, `Sparsemax(axis=-1)`, `SigSoftmax(axis=-1)`, `ScalableSoftmax(axis=-1, head_axis=None, use_bias=False, min_length=1.0, trainable_scale=True, trainable_bias=None, scale_initializer='ones', scale_regularizer=None, scale_constraint=None, bias_initializer='zeros', bias_regularizer=None, bias_constraint=None)`, `HarMax(n=1.0, epsilon=1e-08, axis=-1)`, `SoftValueRange(min_value, max_value=None, sharpness=50.0, relative_sharpness=True)`, `MonotonicityLayer(method='cumulative_softplus', axis=-1, min_spacing=None, max_spacing=None, value_range=None, clip_inputs=None, input_clip_range=(-20.0, 20.0), epsilon=1e-07, anchor='first_input')`, `RoutingProbabilitiesLayer(output_dim=None, axis=-1, mode='deterministic', ..., use_bias=True, input_normalization=None, output='probs', logit_scale=1.0, trainable_logit_scale=False)`, `ProbabilityOutput(probability_type='softmax', type_config=None)`, `xGELU/xSiLU/xATLU(alpha_initializer='zeros', alpha_regularizer=None, alpha_constraint=None)`. `Mish()`, `BasisFunction()`, `HardSigmoid()`, `HardSwish()`, `GELU()` and `SiLU()` take only the Keras base arguments.

## Data shapes

Registry entry (`ACTIVATION_REGISTRY[key]`): `{'class': type, 'description': str, 'required_params': List[str], 'optional_params': Dict[str, default], 'use_case': str}`. Only `soft_value_range` (`min_value`) and `hierarchical_routing` (`output_dim`) have required params. A `None` default in `optional_params` often means "the class resolves its own default" (for example `shift_regularizer`, `slope_constraint`), not "no value"; the entry exists so the strict check accepts the key.

Registered keys: `adaptive_temperature_softmax`, `basis_function`, `differentiable_step`, `elu_plus_one`, `gelu`, `golu`, `hard_sigmoid`, `hard_swish`, `harmax`, `hierarchical_routing`, `mish`, `monotonicity`, `relu`, `relu_k`, `routing_probabilities`, `saturated_mish`, `scalable_softmax`, `sigsoftmax`, `silu`, `soft_value_range`, `sparsemax`, `squash`, `thresh_max`, `xatlu`, `xgelu`, `xsilu`.

`ActivationType` lists the same keys.

Shapes: every layer preserves input shape except `RoutingProbabilitiesLayer` (axis replaced by `output_dim`) and `ProbabilityOutput` with the `routing_probabilities` / `hierarchical_routing` keys. Weight shapes: `DifferentiableStep` `slope`/`shift` are `()` for `axis=None` else 1 everywhere except `axis`; `ThreshMax` `slope` `()`; `xGELU`/`xSiLU`/`xATLU` `alpha` `()`; routing `kernel` `(input_dim, num_decisions)` and `bias` `(num_decisions,)` (trainable only). Routing `logit_scale` `()` exists only with `trainable_logit_scale=True`. `num_decisions = log2(next_pow2(output_dim))`.

## Invariants and constraints

- **`__all__` is a contract.** Every name needs a matching import in `__init__.py`. Add both in one change. The registry key set, `ActivationType`, and each entry's `required_params`/`optional_params` are public API checked by `tests/test_layers/test_factory_registry_drift.py`. `hierarchical_routing` deliberately sets `'mode': 'trainable'` against the class default; that test pins it.
- **Registration:** every layer and registered function uses `@register_dl_technique("dl_techniques.layers.activations.<module>")` from `dl_techniques.utils.keras_registration`, never a bare `@keras.saving.register_keras_serializable()`. The package string is the defining module's dotted path (note `expanded_activations.py` and `exact_activations.py` use their own module names). The helper also binds the legacy `Custom>ClassName` key.
- **Strict kwargs:** the factory must keep raising on undeclared keys. Do not add filter-and-drop. Do not drop the `_KERAS_BASE_PARAMS` exemption (`name`, `dtype`, `trainable`, `activity_regularizer`, `autocast`).
- **Do not rename `exact_gelu` / `exact_leaky_relu` to the stock names.** `keras.activations.serialize` returns the bare name for a function named like a built-in and the layer reloads as stock. Do not delegate them to `keras.ops.gelu` / `leaky_relu`, and do not write `maximum(x, a*x)` for leaky ReLU (gradient at 0 becomes 1, stock's is the slope). Keep `x / 1.4142135623730951` as a division.
- **`ExactLeakyReLU.call` runs the stock op at float32 and `exact_leaky_relu` otherwise.** The two are bit-identical at float32 (tested over 300,000 points), but the stock op is one TFLite `LEAKY_RELU` that the default XNNPACK delegate takes, while the `where` form is GREATER, MUL and SELECT_V2 that it does not: a U-Net then runs as dozens of delegate partitions and a fixed-shape file read at another size crashed the interpreter (plan-2026-11-13T105600-3a8319ef D-039). Do not route float32 through the `where` form, and do not send float64 through `super().call` (the stock slope is a float32 attribute).
- **`common.serialize_activation` must keep the `exact_name` step**, or every layer that serializes a resolved callable writes a function dict instead of `"gelu"`.
- **`common.resolve_activation` and `activation_spec` stay partial wrappers.** The `str` branch must return a callable (the shared serializer returns the string); the `dict` branch uses `keras.activations.deserialize` because the shared one raises for unregistered custom functions. The `callable()` check (here and on the `dict` arm) must run before `_deserialize_activation` so a Layer reaches the specific Layer-rejection message.
- **dtype rule for reductions:** widen only. float16/bfloat16 to float32, everything else unchanged, read from `inputs.dtype`. Never hard-code `"float32"` (silently narrows float64). `common.widened_dtype` is the shared form, used by `sparsemax.py`, `sigsoftmax.py`, `harmax.py`, `scalable_softmax.py`, `squash.py`, `adaptive_softmax.py`, `golu.py`, `routing_probabilities.py`, `soft_value_range.py`, `monotonicity_layer.py`; the inline idiom is gone from the package (`INLINE_DTYPE_IDIOM_ALLOWLIST` is empty). Do not replace the idiom with `keras.backend.standardize_dtype` (banned in `src/`) or bare `str(d)` (a `tf.DType` stringifies wrongly).
- **Python-float constants, not tensors:** `gelu_tanh` and `exact_gelu` write constants as Python floats so they take the input dtype. `GELU`/`xGELU` call `exact_gelu`; bare `keras.ops.sqrt(2.0)` is a float32 tensor and breaks float16 autocast.
- **Sub-layers take the owner's dtype policy:** `ProbabilityOutput` (strategy with `{"dtype": self.dtype_policy, **type_config}`). Without it a float64 input is narrowed to float32. (`HardSigmoid` and `HardSwish` no longer own a sub-layer: they call `keras.ops.relu6`.)
- **Sparsemax XLA rules:** range-check `axis` via `common.check_axis` (the `axis_is_in_range` predicate, shared with `compute_output_shape`) BEFORE `keras.ops.moveaxis` puts it last; flatten to `(N, K)`; take `tau` from `sum(where(support > 0, sorted_logits, 0))`, not `take_along_axis`, not a one-hot gather and not a `-inf * 0` product; reshape support vectors to `(1, K)`; subtract the row max; compute `tau` then cast only `tau` back.
- **Axis checks:** `__init__` rejects a non-int and a `bool` axis with `common.validate_axis_arg` (`HarMax`, `SigSoftmax`, `Sparsemax`, `ScalableSoftmax`, `AdaptiveTemperatureSoftmax`, `ThreshMax`, `DifferentiableStep`, `SquashLayer`, `MonotonicityLayer` and `RoutingProbabilitiesLayer`) and stores a NumPy integer as a Python `int`; the range is checked against the rank in hand by `common.check_axis` in `call`, `compute_output_shape` and, where there is one, `build`. `RoutingProbabilitiesLayer` shares the predicate (`axis_is_in_range`) but keeps its own message, which a test asserts verbatim. Keras does not rebuild a built layer, so rank and extent contracts enforced in `build` are repeated in `call` (`AdaptiveTemperatureSoftmax` rank >= 2 and `axis` in range, `MonotonicityLayer` extent >= 2). Guard: `test_the_axis_argument_contract.py`.
- **Negative L2 on purpose:** `DifferentiableStep` slope `L2_custom(-1e-3)`, `ThreshMax` slope `L2_custom(-1e-4)`; default constraints `ValueRangeConstraint(1.0, 10.0)` and `ValueRangeConstraint(1.0, 50.0)`. Both layers take `slope_regularizer` and `slope_constraint`; `None` is resolved in the body, never as a signature default. `L2_custom` is a plain sum (no mean option), so the reward of `DifferentiableStep` grows with the feature count (1024 features: -1.024 at init, -102.4 at the cap; `ThreshMax` has one scalar slope, -1e-4 * slope^2). A negative coefficient beside a constraint with no finite `max_value` makes the constructor call `common.warn_if_unbounded_reward` (a `logger.warning`; for `ThreshMax` only when `trainable_slope`). `common.constant_initializer_value` and `warn_if_unbounded_reward` have exactly these two call sites.
- **Routing fp16 fork:** a float16 input keeps a float32 result. `routing_probabilities._result_dtype` is the one place that decides it; `call`/`log_prob` (through `_finish`), `label_log_prob` and `compute_output_spec` all read it, so the runtime and the symbolic dtype cannot disagree. The leaf log-probabilities are `log_sigmoid(z) @ pos + log_sigmoid(-z) @ neg` with static `(d, output_dim)` 0/1 tables from `_routing_tables(output_dim)` (cached, read-only numpy, converted to tensors inside `call`); there is no clip, no renormalization and no per-level loop, and `epsilon`/`normalize` no longer exist. The attribute is `output_mode` (the constructor argument and config key are `output`), because `Layer.output` is a Keras property. The cosine basis goes through `add_weight(trainable=False)`, not a plain tensor attribute. `get_build_config` / `build_from_config` must stay so a layer built only through a parent's `build` reloads with weights. The input is cast to the tree dtype (`widened_dtype` of the input, never below float32) before normalization and the projection, and every weight is `autocast=False` (D-027): under `mixed_float16` an autocast kernel made the projection an fp16 matmul and fp16 normalization gave NaN on a zero row. `compute_mask` returns `None` when `axis` lies inside the mask's rank. `bias_initializer="balanced"` is the layer's own string (kept as the string, resolved in `build` to `Constant(logit(pos_k / (pos_k + neg_k)))`, written back as `"balanced"` by `get_config`); `logit_scale` multiplies the decision logits and is one scalar weight only when `trainable_logit_scale`.
- **`ThreshMax.get_config` writes the config key `slope`**, taken from the constructor argument stored as the attribute `slope_initial_value`, not from the live weight. Trained values come from the weights file.
- **Registry classes need `**kwargs` forwarded to `Layer.__init__`**, since the strict check passes the five base params through.
- **Style:** `import keras`, then `keras.ops.*` qualified at the call site; never `from keras import ops`. Sphinx/reST docstrings (`:param:`/`:type:`/`:raises:`). Logging via `dl_techniques.utils.logger`, no `print`. Comments of the form `# DECISION plan-.../D-nnn` mark measured decisions whose longer record is outside this directory; do not delete or paraphrase them.

## Dependencies

Internal: `dl_techniques.utils.keras_registration.register_dl_technique` (all modules); `dl_techniques.utils.logger.logger`; `dl_techniques.utils.activation_serialization` (`serialize_activation`, `deserialize_activation`, used by `common.py`); `dl_techniques.regularizers.l2_custom.L2_custom` and `dl_techniques.constraints.value_range_constraint.ValueRangeConstraint` (`differentiable_step.py`, `thresh_max.py`).

External: `keras` (>= 3.8, `keras.ops` everywhere), `numpy` (type checks that accept NumPy scalars in `common.py` and `thresh_max.py`; Python-float constants from `np.finfo` in `golu.py` and `harmax.py`, from `np.tanh` and `np.logaddexp` in `mish.py` and `soft_value_range.py`, and the routing tables and cosine basis in `routing_probabilities.py`; no layer's forward pass computes with it), `functools.lru_cache` (routing basis and tables, maxsize 128 each).

Consumers outside this package: attention, FFN and many other `layers/` modules use `common`, `exact_name`, `substitute_exact`, `resolve_activation_layer`, `ExactLeakyReLU`, `gelu_tanh`; `layers/ffn/power_mlp_layer.py` uses `BasisFunction`; `layers/ffn/gated_mlp.py` imports `exact_gelu`.

## Failure modes

| Situation | Result |
| --- | --- |
| Unknown registry key | `ValueError` from the factory's key check, re-wrapped as `Failed to create ...`; lists available types. A non-string `activation_type` raises `ValueError` before the lookup |
| Undeclared kwarg | `ValueError` with `unsupported parameter(s)` and the accepted names; not re-wrapped |
| Missing required param (`output_dim`, `min_value`) | `ValueError` |
| Wrong type, e.g. `differentiable_step` `axis='x'` or a `bool` axis | the constructor's `ActivationArgumentTypeError` (a `TypeError` and a `ValueError`); `create_activation_layer` re-raises it as `ActivationArgumentError` (a plain `ValueError`) with the original as `__cause__` |
| `resolve_activation(layer_instance)` | `ValueError` (weights would be created in `call`); accepted with `allow_layer=True` |
| `resolve_activation(7)` | `ActivationArgumentError` (a `ValueError`): `Could not interpret activation function identifier` |
| `axis` out of range for the rank | `ActivationArgumentError` (a `ValueError`) from `call` and `compute_output_shape` of every layer with an `axis`; also from `build` for `DifferentiableStep`, `MonotonicityLayer`, routing, `AdaptiveTemperatureSoftmax` and `ScalableSoftmax` (not for `ThreshMax`, `Sparsemax`, `SquashLayer`, `HarMax`, `SigSoftmax`, whose first check is in `call`). `MonotonicityLayer` words it `axis=<n> is out of range for an input of rank <r>`; routing keeps its own wording |
| `MonotonicityLayer` `sigmoid` or `normalized_softmax` without `value_range` | `ValueError` in `__init__` |
| `MonotonicityLayer` `exponential` with `clip_inputs=False` | one `logger.warning` record (no `UserWarning`), can overflow to `inf` |
| `MonotonicityLayer` `anchor` unknown, `range_min` with a method other than `normalized_softmax`, or with a positive `min_spacing` | `ActivationArgumentError` in `__init__` |
| `ProbabilityOutput` unknown type, or hierarchical without `type_config['output_dim']` | `ValueError`; `routing` without `output_dim` does not raise, logs one warning and keeps the input width |
| `ProbabilityOutput` `logit_mask` with a type other than `softmax` / `scalable_softmax` / `harmax` | `ValueError` in `call`; an implicit Keras mask never raises |
| `ProbabilityOutput` non-string `probability_type`, or `softmax` with a `type_config` key other than `axis` / `dtype` | `ValueError` |
| Routing deterministic with `input_dim < num_decisions` | `ValueError`; below `2 * num_decisions` only a warning |
| `get_activation_info()` result mutated | no effect on the registry (deep copy) |
| `AdaptiveTemperatureSoftmax` with `polynomial_coeffs=[]` | `ValueError`; `None` gives the reference's coefficients; `epsilon` must be in (0, 0.5); `max_beta` must be finite and >= 1; the removed `min_temp`, `max_temp`, `eps` raise (Keras: unrecognized keyword) |
| `bool`, `nan`, `inf` or a non-number for a float hyperparameter | `ActivationArgumentTypeError` (`bool`, non-number) or `ActivationArgumentError` (`nan`, `inf`, sign) from `common.require_finite` (`GoLU`, `HarMax`, `SquashLayer`, `SaturatedMish`, `ThreshMax`, `MonotonicityLayer`, `SoftValueRange`, `AdaptiveTemperatureSoftmax`; the factory states none of these rules itself) |
| `bool` for an integer `axis` or `k` | every layer and `thresh_max`: `ActivationArgumentTypeError` (a `TypeError` and a `ValueError`); through `create_activation_layer` it comes back as a plain `ValueError`. N2: a wrong type is that class, a wrong value is `ActivationArgumentError`, and no module of the package raises a bare `ValueError` or `TypeError` (an AST test in `test_common.py` asserts it) |
| `ThreshMax(trainable_slope=True, slope=s)` with `s` outside `[1, 50]` and the default constraint | `ValueError` (a fixed slope may sit anywhere positive) |
| `ThreshMax(slope=s, slope_initializer=<any>)` with `s` other than 10.0 | `ValueError` (the initializer would win); with `slope_initializer=None` the weight starts at `s`. `trainable_slope=True` with a constant initializer outside `[1, 50]` and the default constraint is a `ValueError` too |
| `DifferentiableStep(slope_initializer=<constant>)` outside the slope constraint's range (`'zeros'`) | `ValueError` at construction |

## Working here

Add a new activation layer:

1. New module `<name>.py` with a `keras.layers.Layer` subclass, `@register_dl_technique("dl_techniques.layers.activations.<name>")`, `get_config` covering every constructor argument, `compute_output_shape`, `keras.ops` only. Create weights in `build`, not `__init__`. Validate in `__init__`.
2. Factory: add the class import, the key to `ActivationType`, an `ACTIVATION_REGISTRY` entry (`class`, `description`, `required_params`, `use_case`; `optional_params` is derived from the constructor, and a value rule belongs in the constructor). An argument with no default must be listed in `required_params`.
3. `__init__.py`: add the import and the `__all__` entry together. No count needs updating in this directory's docs; the four outside documents that quote one (root `README.md`, `layers/README.md`, `layers/AGENTS.md`) are checked by `test_the_public_surface_matches_the_docs.py`, which fails until they match.
4. Tests in `tests/test_layers/test_activations/` (per-module files such as `test_golu.py`, `test_sparsemax.py`; `test_threshmax.py` has no underscore in the name; `test_hard_activations.py` covers `HardSigmoid` and `HardSwish` together; factory tests in `test_activation_factory.py`; `exact_activations.py` has no test module named after it (`test_exact_activations`); its exact forms are covered by `test_the_exact_gelu_and_leaky_relu_are_exact_at_float64_and_stock_at_float32.py`). Include the serialization round trip and a float64 check if the layer uses constants.
5. If a registry key is added or renamed, update the "Registered keys" list here and the "Registry keys" list in `README.md` (a test compares both with `ACTIVATION_REGISTRY`) and the counts in the outside documents named in step 3.

If you add a layer that takes an `activation=` argument anywhere in `layers/`, route it through `activation_spec` / `resolve_activation` / `serialize_activation`, and use `substitute_exact` when handing a spec to a stock Keras layer.

Tests (scope to this package; the full suite takes about 1.5 hours):

```bash
.venv/bin/python -m pytest tests/test_layers/test_activations/ -q
.venv/bin/python -m pytest tests/test_layers/test_factory_registry_drift.py -q
.venv/bin/python -m pytest tests/test_the_raw_gelu_and_leaky_relu_calls_cannot_grow.py -q
.venv/bin/python -m pytest tests/test_models/test_no_float64_forward_reaches_the_float32_gelu_constants.py -q
```

The last two guards hold the repo to the exact GELU/LeakyReLU: one is a per-file census of raw `gelu` / `leaky_relu` spellings, the other checks that no float64 forward of a registered model reaches `tf.nn.gelu` or `tf.nn.leaky_relu`. New code that spells GELU or LeakyReLU raw can trip the census. Dtype-specific tests in the test directory: `test_the_activation_constants_follow_the_input_dtype.py`, `test_the_dtype_floor_never_narrows.py`, `test_the_exact_gelu_and_leaky_relu_are_exact_at_float64_and_stock_at_float32.py`, `test_the_gelu_constant_follows_the_input_dtype.py`, `test_the_tables_survive_a_parent_build.py`, and `test_the_numerical_and_validation_contracts.py` (overflowing-exp gradients, fp16 NaNs, masked `-inf` gradients, per-call axis, `bool`/`nan`/`inf` rejection, `ProbabilityOutput` and factory misuse).

