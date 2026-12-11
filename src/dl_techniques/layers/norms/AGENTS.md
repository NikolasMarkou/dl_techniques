# norms

Path: `src/dl_techniques/layers/norms/`
Purpose: Keras 3 normalization layer classes plus a string-keyed factory (its keys are the `NormalizationType` literal) for the `dl_techniques` library.

## Scope

Lives here: activation normalization layers (RMS, band, logit, bias-free batch norm, GRN, LRN, DynamicTanh, EnergyLayerNorm), the weight reparameterization layer `PolarWeightNorm` with its `polar_encode` / `polar_decode` helpers, `GeoNorm` (a two-input geodesic residual update, not a factory type), the factory, and the shared masking helper.

Does not live here: the stock Keras `LayerNormalization` / `BatchNormalization` (the factory only wraps them), per-block normalization wiring in transformers or attention (those call `create_normalization_layer` from here), and `LAYER_NORM_EPSILON` in `layers/transformers/causal_stack.py`, which is deliberately `1e-3` and bypasses the factory.

Consumers: `layers/attention`, `layers/transformers`, `layers/conv_blocks`, `layers/ssm`, `layers/time_series`, many `models/*` packages, `src/train/rms_variants_train/` (uses `BandLogitNorm`). Many files under `src/` call `create_normalization_layer`, so a factory change has a wide blast radius.

## Architecture

```mermaid
flowchart TD
    cfg[dict with 'type'] --> fromcfg[create_normalization_from_config]
    fromcfg --> make[create_normalization_layer]
    make -->|registered type, before dispatch| val[validate_normalization_config]
    val --> acc[_accepted_params: inspect.signature of the registered class]
    val --> probe[_construct with a private probe name]
    make -->|unknown type| err[ValueError listing supported types]
    make --> cons[_construct: _REGISTRY spec binds epsilon, forces kwargs]
    cons --> layer[layer instance]
```

- `_REGISTRY` maps each key to a `_NormSpec`: the class, the keyword the factory's `epsilon` binds to (`epsilon_kwarg`, `None` for a class with no stabilizer under that name), the kwargs the factory forces, and the output contract (`shape_preserving`, `output_arity`). `_TYPE_TO_CLASS`, `_FACTORY_OWNED_PARAMS`, `_FACTORY_DROPPED_PARAMS` and `_EPSILON_FREE_TYPES` are derived from it. `layer_norm` and `batch_norm` map to stock Keras classes; `dml_plus_focal` and `dml_plus_center` both map to `DMLPlus`, with a forced `component`. `PolarWeightNorm` and `GeoNorm` are exported but are not factory types.
- `_accepted_params(type)` = named constructor parameters of the class (excluding `self`, positional-or-keyword and keyword-only only) + `_FACTORY_LEVEL_PARAMS` (`name`, `epsilon`) + `_KERAS_BASE_PARAMS` (`name`, `dtype`, `trainable`, `activity_regularizer`, `autocast`) - `_FACTORY_OWNED_PARAMS` (`component` for both DML+ keys) - `_FACTORY_DROPPED_PARAMS` (`epsilon` for `local_response_norm` and `dynamic_tanh`).
- The builder calls the validator only for registered keys. An unknown type skips it and reaches the builder's unknown-type raise, whose message lists all supported types. The validator's own unknown-type message is shorter, and tests pin the richer one. The validator constructs the layer through `_construct` under a fixed private name when the caller gave none, so it uses up no Keras auto-name (`test_the_factory_keeps_keras_default_names.py`).
- Every class registers with `@register_dl_technique("dl_techniques.layers.norms.<module>")`. The three classes in `max_logit_norm.py` share one package string (distinct class names keep the keys unique).

Layer families and their computation:

| Family | Classes | Computation |
| --- | --- | --- |
| RMS | `RMSNorm`, `MeanCenteredRMSNorm`, `Qwen3NextRMSNorm` | `x / sqrt(mean(x^2) + eps) * scale`; mean-centered subtracts the mean first; Qwen3-Next multiplies by `1 + scale` with `scale` initialized to zeros and no centering |
| Band | `BandRMSNorm`, `MeanCenteredBandRMSNorm` | RMS-normalize, then `* s`, `s = (1-a) + a*sigmoid(5*band_param)`, one scalar `band_param`, `a = max_band_width`. RMS is `sqrt(ms + eps)`; the `maximum(.., eps)` floor was removed (owner item O10, `plan-2026-12-11T133644-321957aa/D-021`): it never bound for `eps <= 1`, and above 1 the divisor is now `sqrt(ms + eps)`. Under `tf.function` the compiler may turn `x / sqrt(y)` into `x * rsqrt(y)`: up to 4 float32 ulp against eager |
| Adaptive band | `AdaptiveBandRMSNorm`, `MeanCenteredAdaptiveBandRMSNorm` | same, but `s` comes from internal `Dense(num_params)(log(mean(rms over non-batch axes)))`, named `band_dense` |
| Logit | `LogitNorm`, `BandLogitNorm` | L2 norm sums over `axis`; `LogitNorm` divides by `norm * temperature` |
| MaxLogit | `MaxLogitNorm`, `DecoupledMaxLogit`, `DMLPlus` | `x / sqrt(sum(x^2) + eps)`; the DML classes reduce the axis away (see Data shapes) |
| Other | `BiasFreeBatchNorm`, `GlobalResponseNormalization`, `LocalResponseNormalization`, `DynamicTanh`, `EnergyLayerNorm`, `PolarWeightNorm` | see Key files |

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public surface | `__all__`: the layer classes (including `PolarWeightNorm` and `GeoNorm`, which are not factory types), `polar_encode`, `polar_decode`, the factory functions and `NormalizationType` |
| `factory.py` | Factory, validator, `_REGISTRY`, info | the registry is the single source for the keys, classes and per-type factory behaviour |
| `_common.py` | `canonical_axis`, `resolve_axes`, the constructor-argument checkers (`require_positive`, `require_int`, `require_open_unit`, `require_bool`, `require_choice`, `require_keras_spec`), `AxisSpec`, the band gains | small, stateless argument checks; `resolve_axes` refuses axis 0 (and `-rank`) for every caller (owner item O8); `ascending_weight_layout` gives the transpose and broadcast shape of a weight stored in written axis order |
| `_masking.py` | `normalizes_only_the_feature_axis(axis, rank=None)`, `_FeatureAxisMaskingMixin`, `mask_weights(mask, x)`, `masked_mean(values, weights, axis)` | `rank=None` (before `build()`): True only if every entry is `-1`. With a rank (after `build()`): rank < 2 gives False, else resolved axes must equal `{rank-1}`. The mixin's `supports_masking` property and per-call `compute_mask` are its only callers; imported by `rms_norm`, `band_rms`, `band_logit_norm`, `logit_norm` and `max_logit_norm`. `mask_weights` broadcasts a Keras mask to 0/1 weights of the input's shape and returns the mask's rank; `masked_mean` is `sum(t*w)/max(sum(w), 1)`; both serve the masked statistics of `adaptive_band_rms` and `global_response_norm` |
| `rms_norm.py` | `RMSNorm`, private `_RMSNormBase` | the base holds the code of `RMSNorm`, `MeanCenteredRMSNorm` and `Qwen3NextRMSNorm`; `_CENTER` (subtract the mean) and `_UNIT_OFFSET` (gain `1 + scale`) are the only branches. `scale` stored at `param_shape` (one dim per normalized axis, in written axis order); `call()` transposes it to ascending order for a non-ascending tuple and reshapes it unless the axes are the trailing ones written ascending |
| `mean_centered_rms_norm.py` | `MeanCenteredRMSNorm` | `_RMSNormBase` with `_CENTER = True`; a sibling of `RMSNorm`, never a subclass (isinstance routing in `rms_variants_train/callbacks.py`) |
| `qwen3_next_rms_norm.py` | `Qwen3NextRMSNorm` | `_RMSNormBase` with `_UNIT_OFFSET = True` and `scale_initializer="zeros"` (the HF `Qwen3NextRMSNorm` / `GemmaRMSNorm`); a sibling of both twins, never a subclass (`plan-2026-12-11T133644-321957aa/D-004`). At init it equals `RMSNorm(use_scale=False)` bit for bit |
| `band_rms.py` | `BandRMSNorm`, private `_BandRMSBase` | the base holds both band twins' code. Scalar `band_param`; `band_regularizer` omitted (the private `_DEFAULT_BAND_REGULARIZER` sentinel) gives `L2(1e-5)`, an explicit `None` gives none (owner item O2) |
| `mean_centered_band_rms_norm.py` | `MeanCenteredBandRMSNorm` | `_BandRMSBase` with `_CENTER = True` |
| `adaptive_band_rms.py` | `AdaptiveBandRMSNorm`, private `_AdaptiveBandRMSBase` | the base holds both adaptive twins' code. `Dense` built in `build()`. `call(inputs, training, mask)`: masked statistics |
| `mean_centered_adaptive_band_rms_norm.py` | `MeanCenteredAdaptiveBandRMSNorm` | `_AdaptiveBandRMSBase` with `_CENTER = True` |
| `band_logit_norm.py` | `BandLogitNorm` | one scalar `band_param`, scale `(1-w) + w*(tanh(BAND_TANH_GAIN*band_param)+1)/2`, the same at every axis (int or tuple) and rank; it never reads the input (owner items O5, #19, `plan-2026-12-11T133644-321957aa/D-009`) |
| `logit_norm.py` | `LogitNorm` | no weights; epsilon is a floor (`maximum`), not added inside the sqrt |
| `max_logit_norm.py` | `MaxLogitNorm`, `DecoupledMaxLogit`, `DMLPlus` | epsilon is added inside the sqrt here |
| `bias_free_batch_norm.py` | `BiasFreeBatchNorm` | weights `running_var` (non-trainable, init ones) and optional `gamma`; no `moving_mean`, no `beta` |
| `global_response_norm.py` | `GlobalResponseNormalization` | any rank >= 2 (score over every axis between batch and channels); `gamma`, optional `beta` of shape `(1,)*(rank-1) + (C,)`; `call(inputs, training, mask)`: masked score |
| `local_response_norm.py` | `LocalResponseNormalization` | rank 3 or 4; no weight, the window sum is `2r+1` shifted slices of the zero-padded square |
| `dynamic_tanh.py` | `DynamicTanh` | weights `alpha` (scalar), `weight`, `bias`; `supports_masking=True` always |
| `energy_layer_norm.py` | `EnergyLayerNorm` | scalar `gamma`, vector `delta`; statistics over the last axis only |
| `geo_norm.py` | `GeoNorm` | two inputs `[x, s]`, no weights; `x` is rotated along the tangent part of `s` on the sphere of radius `||x||` per token; schedule, clamp, epsilon floors and an optional `layer_idx` in the constructor; output mask is the mask of `x` |
| `polar_weight_norm.py` | `PolarWeightNorm`, `polar_encode`, `polar_decode` | not a factory type; Dense-style layer with `radius` `(units,)` and `angles` `(units, d-1)` |

## Public interface

Factory (all in `factory.py`, re-exported from the package):

```python
create_normalization_layer(normalization_type: NormalizationType, name: Optional[str] = None,
                           epsilon: Optional[Union[float, str]] = None, **kwargs) -> keras.layers.Layer
create_normalization_from_config(config: Dict[str, Any]) -> keras.layers.Layer
validate_normalization_config(normalization_type: NormalizationType, **kwargs) -> bool
get_normalization_info() -> Dict[str, Dict[str, Any]]   # keys: 'description', 'parameters', 'use_case'
```

- `create_normalization_layer` raises `ValueError` for an unknown type (message lists supported types), for a kwarg outside `_accepted_params` (message `Invalid parameters for <type>: {...}. Valid parameters: [...]`), and for a failed value check. It raises `TypeError` if the class rejects a kwarg type.
- `create_normalization_from_config` copies the dict, pops `'type'`, forwards the rest. Missing `'type'` raises `KeyError("Configuration dictionary must contain 'type' key")`. The caller's dict is not mutated.
- `validate_normalization_config` returns `True` or raises: `ValueError` for a bad key or value, the class's `TypeError` for a wrong type. After the key check it constructs the layer through `_construct`, the builder's own path, so every value check the target class makes applies (for example `max_band_width` in the open interval (0, 1)), plus `require_positive` (positive and finite) on the bound stabilizer of every type that has one.

Factory keys: the `NormalizationType` literal in `factory.py`, which holds the same keys as `_REGISTRY`.

Per-type factory behavior, read from each `_NormSpec`:

- `epsilon="class_default"` (owner item O3, `plan-2026-12-11T133644-321957aa/D-010`): the builder and the validator bind no epsilon, so every type gets its class's own default (Keras `layer_norm` / `batch_norm` 1e-3 included) and the built config stores that float; `local_response_norm` and `dynamic_tanh` treat it as omitted, with no warning. Any other str raises `TypeError` (`_wants_class_default`, shared by both). An omitted epsilon still means 1e-6.
- `epsilon_kwarg='epsilon'` (the default): `layer_kwargs.setdefault('epsilon', epsilon)`. That covers every type not named in the next bullet, including `global_response_norm` and `dml_plus_focal` / `dml_plus_center`. Every package class that has a stabilizer names it `epsilon` (GRN's was renamed to it, D-005 of plan-2026-12-11T133644-321957aa), so no type needs an alias.
- `local_response_norm` and `dynamic_tanh` (`epsilon_kwarg=None`, `_EPSILON_FREE_TYPES`): `epsilon` is never forwarded. `epsilon` is a named parameter of the builder (`Optional[float] = None`), so the validator never sees it; the builder logs a warning when an explicit finite value is given for one of these two and builds anyway, because callers pass `epsilon` for any configured type; a nan or inf raises `ValueError`, as the validator does. Calling `validate_normalization_config` directly with `epsilon=` does raise for both (`_FACTORY_DROPPED_PARAMS`).
- The bound stabilizer goes through `require_positive`, so nan, inf, zero and negative values raise even for the stock Keras classes.
- `dml_plus_focal` / `dml_plus_center`: `forced_kwargs` set `component` to `'focal'` / `'center'` after the epsilon binding. A caller-passed `component` is rejected by the validator.

Class constructors (defaults as in code):

- `RMSNorm`, `MeanCenteredRMSNorm`: `axis=-1, epsilon=1e-6, use_scale=True, scale_initializer="ones"`. `Qwen3NextRMSNorm`: the same with `scale_initializer="zeros"`. `axis` int or tuple of ints; `TypeError` otherwise. `ValueError` if epsilon is not positive and finite, or a normalized axis is dynamic with `use_scale=True`.
- `BandRMSNorm`, `MeanCenteredBandRMSNorm`: `max_band_width=0.1, axis=-1, epsilon=1e-7, band_initializer="zeros", band_regularizer=<sentinel>`. Omitted, `band_regularizer` is `L2(1e-5)`; an explicit `None` means no regularizer and `get_config()` stores `None` (owner item O2; before it, `None` was replaced by `L2(1e-5)`).
- `AdaptiveBandRMSNorm`, `MeanCenteredAdaptiveBandRMSNorm`: same parameters with `band_regularizer=None`, which stays None. Axis 0, out-of-range axes and `None`-sized normalized axes raise `ValueError` in `build()`. Input rank must be 2 or more.
- `BandLogitNorm(max_band_width=0.01, axis=-1, epsilon=1e-7)` (`axis` an int or a tuple of ints), `LogitNorm(temperature=0.04, axis=-1, epsilon=1e-7)`, `MaxLogitNorm(axis=-1, epsilon=1e-7)`, `DecoupledMaxLogit(cosine_weight=1.0, axis=-1, epsilon=1e-7)` (`cosine_weight` is the fixed weight on the cosine term), `DMLPlus(component, axis=-1, epsilon=1e-7)` (`component` required: which component it returns, `"focal"` the cosine or `"center"` the magnitude).
- `BiasFreeBatchNorm(axis=-1, epsilon=1e-6, momentum=0.99, use_scale=True)`: `axis` must be an `int` (`TypeError`), channel dim static.
- `GlobalResponseNormalization(epsilon=1e-6, gamma_initializer='ones', beta_initializer='zeros', gamma_regularizer=None, beta_regularizer=None, activity_regularizer=None, use_beta=True)`.
- `LocalResponseNormalization(depth_radius=2, alpha=1e-4, beta=0.75, k=1.0, data_format=None)`: `depth_radius` a non-negative non-bool integer (a NumPy integer is stored as `int`); `alpha`, `beta`, `k` > 0 (`beta` is the exponent on the denominator, not a weight); `data_format` in `None`, `'channels_last'`, `'channels_first'` (a non-str is a `TypeError`; `None` resolves to `keras.config.image_data_format()`); `channels_first` needs rank 4.
- `DynamicTanh(axis=-1, alpha_init_value=0.5, weight_initializer='ones', bias_initializer='zeros', weight_regularizer=None, bias_regularizer=None, weight_constraint=None, bias_constraint=None)`: `axis` int or list; stored as a list.
- `EnergyLayerNorm(epsilon=1e-5, gamma_initializer='ones', delta_initializer='zeros', gamma_constraint=<sentinel>)`.
- `GeoNorm(schedule="harmonic", alpha=1.0, clamp=pi/4, total_layers=None, epsilon=1e-6, reorthogonalize=False, layer_idx=None)`, called as `GeoNorm()([x, s], layer_idx=0)`. `schedule` is `harmonic` (`1/(k+1)`), `sqrt` (`1/sqrt(k+1)`) or `linear` (`(T-k)/T`, needs `total_layers`); `clamp=None` turns the angle clamp off, and a large update then wraps around the sphere. `alpha`, `epsilon` and `clamp` go through `require_positive` (a bool, a str or a 0-d array is a `TypeError`), `total_layers` and `layer_idx` through `require_int` (`layer_idx` also range-checked like the call argument), `reorthogonalize` through `require_bool`. Not a factory key: the factory's contract is one tensor in, one out.
- `PolarWeightNorm(units, activation=None, use_bias=True, kernel_initializer="glorot_uniform", bias_initializer="zeros", radius_regularizer=None, angle_regularizer=None, bias_regularizer=None, epsilon=1e-12)`.
- `polar_encode(x: (N, d), fan_in=None) -> (radius (N, 1), angles (N, d-1))`, `d` a statically known power of two; `polar_decode(radius, angles, fan_in=None) -> (N, d)`. `fan_in` (`1 <= fan_in <= d`, else `ValueError`; a non-integer `TypeError`) marks coordinates `fan_in` and above as padding: encode ignores them, decode returns them as exactly zero. `None` forces no node.

## Data shapes

| Layer | Input | Output |
| --- | --- | --- |
| All except the rows below | any rank (GRN 2+, LRN 3-4, adaptive band 2+) | same shape and dtype |
| `DecoupledMaxLogit` | `(..., C)` | 3-tuple `(output, max_cosine, max_norm)`, each with `axis` removed, e.g. `(B,)` for `(B, C)` |
| `DMLPlus(component="focal")` | `(..., C)` | one tensor with `axis` removed |
| `DMLPlus(component="center")` | `(..., C)` | 2-tuple `(max_norm, norm)`; `norm` keeps the reduced axis at size 1 |
| `PolarWeightNorm` | `(..., fan_in)` | `(..., units)` |

Weights by layer:

- `RMSNorm` / `MeanCenteredRMSNorm` / `Qwen3NextRMSNorm`: `scale`, shape = sizes of the normalized axes (e.g. `(8,)` at `axis=-1`). Stored shape is checkpoint-visible. In `Qwen3NextRMSNorm` it is the offset from a gain of 1, so a HF Qwen3-Next or Gemma norm `weight` loads into it as stored.
- `BandRMSNorm` / `MeanCenteredBandRMSNorm`: `band_param`, shape `()`.
- Adaptive pair: all weights inside `dense_layer` (`kernel (1, num_params)` + `bias`), `num_params` = product of the normalized axis sizes (1 in the all-non-batch-axes case with rank > 2).
- `BandLogitNorm`: `band_param`, shape `()`, zeros, no regularizer. Archives holding the former inner `<layer name>_layer_norm` weights raise `ValueError` on load (no shim).
- `BiasFreeBatchNorm`: `running_var (C,)` non-trainable, `gamma (C,)` when `use_scale`. Both in the variable dtype with `autocast=False`.
- `GlobalResponseNormalization`: `gamma`, `beta` (absent when `use_beta=False`), shape `(1,)*(rank-1) + (C,)`.
- `LocalResponseNormalization`: none (owner item O1; it used to hold a non-trainable `neighbourhood_band (C, C)`).
- `DynamicTanh`: `alpha ()`, `weight` and `bias` shaped by the axes in written order, transposed to ascending order (`_weight_perm`) and broadcast via a static `_broadcast_shape`, both fixed in `build()`.
- `EnergyLayerNorm`: `gamma ()`, `delta (D,)`.
- `PolarWeightNorm`: `radius (units,)`, `angles (units, d-1)` with `d = next_power_of_two(fan_in)`, `bias (units,)` when `use_bias`. No Cartesian kernel is stored.

## Invariants and constraints

- **Validator must accept whatever the builder accepts.** `_accepted_params` is derived from `inspect.signature`, never a hand-kept list. A hand-kept list drifted. Do not replace it. When you add a constructor argument, nothing else needs updating for validation.
- **`get_normalization_info()[t]['parameters']` is documentation only.** It is incomplete for every type. Do not use it as a whitelist.
- **`create_normalization_layer` must call the validator for every registered type, before dispatch** (`plan-2026-08-18T140459-7991552f/D-017`). Without it, parameters the factory throws away (`component` on DML+, `epsilon` on `local_response_norm` and `dynamic_tanh`) would be accepted silently.
- **The registry keys and the `NormalizationType` literal are public API.** Adding, renaming or removing a key is a breaking change. The literal and `_REGISTRY` must hold the same keys; `test_factory.py::TestFactoryConstruction::test_the_literal_and_the_registry_hold_the_same_keys` pins that.
- **The factory epsilon (1e-6) differs from the class default** for most types. Table (factory vs class), pinned by `test_the_norm_factory_family_is_pinned.py::TestTheFactoryEpsilonIsNotTheLayerDefault`: `layer_norm`, `batch_norm` 1e-6 vs 1e-3 (1000x); `energy_layer_norm` 1e-6 vs 1e-5; `band_rms`, `adaptive_band_rms`, `band_logit_norm`, `logit_norm`, `max_logit_norm`, `decoupled_max_logit`, `dml_plus_focal`, `dml_plus_center`, `mean_centered_band_rms_norm`, `mean_centered_adaptive_band_rms_norm` 1e-6 vs 1e-7; `rms_norm`, `mean_centered_rms_norm`, `qwen3_next_rms_norm`, `bias_free_batch_norm`, `global_response_norm` 1e-6 vs 1e-6. The `epsilon=None` default of the factory means "the factory default 1e-6", not "the class default". Do not route an existing direct `keras.layers.BatchNormalization()` through the factory without passing `epsilon=1e-3` or `epsilon="class_default"`. The explicit opt-out answers `plan-2026-08-22T035419-a11304c8/D-202`'s objections as recorded in the builder's warning; the silent default and this guard are unchanged.
- **`supports_masking` is a promise about the axis.** `_masking._FeatureAxisMaskingMixin` owns it as a read-only property: `normalizes_only_the_feature_axis(self.axis, rank)`, with the rank its cooperative `build()` records (`None` before build, so only the spelling `-1` counts). Its hosts (`_RMSNormBase`, `_BandRMSBase`, `BandLogitNorm`, `LogitNorm`, `MaxLogitNorm`) never assign it; they end `build()` with `super().build(input_shape)` and return early once built. Do not assign `supports_masking` in a host, and do not test the spelling `axis == -1` (axis 2 on rank 3 is the feature axis). `DynamicTanh` and `EnergyLayerNorm` set it `True` unconditionally (elementwise or last-axis-only). `AdaptiveBandRMSNorm`, `MeanCenteredAdaptiveBandRMSNorm` and GRN set it `True` at every axis because they keep the promise differently: their reductions cross positions, so `call()` takes the mask and reduces over the real positions only (`masked_mean` where a reduction crosses an axis the mask varies along, the plain mean where it does not; the adaptive aggregate falls back to the plain mean for an all-padding sample; owner item O11, `plan-2026-12-11T133644-321957aa/D-013`). Without a mask they still couple positions, and `mask=None` runs the unmasked computation bit for bit. `BiasFreeBatchNorm`, LRN, `DecoupledMaxLogit` and `DMLPlus` leave it `False` and must not claim it.
- **Statistics dtype.** `rms_norm`, `mean_centered_rms_norm`, `qwen3_next_rms_norm` (its `1 + scale` gain too), `band_rms`, `mean_centered_band_rms_norm`, both adaptive classes, `bias_free_batch_norm`, `energy_layer_norm`, `geo_norm`, `global_response_norm`, `logit_norm`, `band_logit_norm`, all three `max_logit_norm` classes, `local_response_norm` (the window sum runs in `stat_dtype`) and `polar_weight_norm` (kernel rebuild, matmul and bias) compute in `statistics_dtype(input_dtype)` (from `dl_techniques.utils.dtype_policy`) and cast back. Do not hardcode `"float32"`. In the band classes `band_param` is cast to `stat_dtype` before use, and in the adaptive classes the `Dense` output is cast to `stat_dtype` before the multiply (both needed under `mixed_float16`). `BandLogitNorm` casts its `band_param` the same way. Inner sublayers take `dtype=self.dtype_policy`.
- **Weight shapes are checkpoint-visible.** Do not widen `RMSNorm.scale` to full rank; `call()` reshapes for broadcast.
- **A non-ascending `axis` tuple stores its weight as written and applies it transposed.** In `RMSNorm` / `MeanCenteredRMSNorm` / `Qwen3NextRMSNorm` (`scale`) and `DynamicTanh` (`weight`, `bias`) the weight keeps one dimension per axis in the order the axes were written (`axis=(2, 1)` on `(2, 4, 8)` stores `(8, 4)`), and `call()` transposes it to ascending order before the reshape (`_common.ascending_weight_layout`; owner items #18, #20, #21, `plan-2026-12-11T133644-321957aa/D-007`). Every spelling returns the input shape, a dimension unknown at build time included, and each entry multiplies the axis it was sized for. Do not sort the axes (that changes the stored shape and every archive, `plan-2026-08-25T195813-d5a035ab/D-004`), do not reshape without the transpose (it scrambles a trained weight), and do not broadcast the stored weight against the trailing dimensions (it expands a size-1 dimension). The raise of `plan-2026-12-11T080448-328a5896/D-012` is retired by D-007. Pinned by `test_b6_every_axis_order_applies_the_scale_on_the_axis_it_was_sized_for` and `test_b6_dynamic_tanh_applies_trained_weights_on_the_axes_they_were_sized_for`.
- **`EnergyLayerNorm.gamma` stays a scalar with a positive floor.** `_GAMMA_FLOOR = 1e-3` via `ValueRangeConstraint`, chosen over `NonNeg` because `gamma == 0` makes the Hessian vacuous. The sentinel `_DEFAULT_CONSTRAINT` separates "not given" (apply floor) from an explicit `None` (no constraint); `get_config()` serializes the constraint so reload keeps it. Do not add a `lagrangian()` / `energy()` method; the block energy of the consumer does not include this term.
- **`DynamicTanh` rejects `alpha_init_value <= 0` in `__init__`.** This is checkpoint-visible (an archive with such a config fails to load). Only the config value is checked, not the learned weight. Delete the guard rather than weaken it if a real checkpoint appears.
- **`BiasFreeBatchNorm` must stay variance-only.** Never add `moving_mean` or `beta`; either breaks degree-1 homogeneity at inference. Moving statistics are read with `autocast=False`.
- **`LocalResponseNormalization` holds no weight** (owner item O1, `plan-2026-12-11T133644-321957aa/D-011`). Do not bring back a `(C, C)` band: it stored a constant as a weight, counted `C * C` parameters (74,752 in AlexNet) and was slower at wide `C`. `build()` records the channel count and creates nothing, which also avoids the graph-scope bug a bare tensor built there had. The slices differ from the old matmul only in summation order: bit-identical at 96 channels, within 2 float32 ulp at every other width measured (8, 16, 512, 2048; `plan-2026-12-11T133644-321957aa/D-021`). An archive holding `neighbourhood_band` raises `ValueError` on load; `load_weights(..., skip_mismatch=True)` is the recovery, there is no shim.
- **`GeoNorm`: the angle clamp comes BEFORE the step decay.** `theta = alpha * decay(k) * min(||v||/||x||, clamp)`, so under the harmonic schedule the largest rotation at block `k` is `alpha * clamp / (k+1)`. A SECOND clamp is applied after the decay under the `linear` and `sqrt` schedules only, which is where the paper's Appendix D listing applies one; its harmonic branch computes that clamp and discards it, so `harmonic` stays single-clamped. The second clamp cannot bind while `alpha <= 1` (`decay <= 1` and the pre-decay clamp already caps the ratio), so every default configuration is unchanged; it exists to bound the rotation when `alpha_k > 1`. The listing is otherwise not a reference: its `clamp` argument is ignored, its harmonic branch assigns to `theta_attn` (no decay ever applies), its default method name is misspelled and it adds integer `scale` and `bias` parameters the text says do not exist. `tests/test_layers/test_norms/test_geo_norm.py` reads the angle off the output so a schedule wired to nothing fails. The floors act on the sum of squares (`maximum(sum_sq, epsilon**2)`), because the gradient of sqrt at an exact zero is not finite. A token with `sum(x*x) <= epsilon**2` (an exact zero included) is returned unchanged by a `where` placed after the floors, so its gradient is the identity for `x` and zero for `s`; without it the floored radius lifted a zero token to norm `epsilon * sin(theta)` (owner item #15). `supports_masking` is `True` and `compute_mask` returns the mask of `x` from Keras' list `[mask_x, mask_s]` (the step is per token; a mask on `s` alone is not the output's; owner item O4). `layer_idx` resolves as: the call argument, else the constructor's (serialized), else one logged warning per layer and `k = 0` (owner item #13, `plan-2026-12-11T133644-321957aa/D-012`); `step_stats` resolves it the same way. The warning is emitted by `GeoNorm.__call__` (and `step_stats`), never by `call()` or a helper it reaches: the repo guard `TestCallClosureIsPure` forbids a logger call in a `call` closure (`plan-2026-12-11T133644-321957aa/D-024`), and a symbolic functional-model call, which skips `call`, warns at construction. The guard walks `call` alone, so the warning sits outside its closure deliberately, not by waiver: a logger call in any `__call__` override is invisible to that guard, and `GeoNorm` is the one such site (D-024). A static int `layer_idx`, or a NumPy integer scalar or 0-d array, is range-checked (negative always, and `>= total_layers` under `linear`); a tensor index is not checked and its decay is clamped at zero. With `clamp=None` nothing bounds the angle, so a large update wraps around the sphere (`theta = pi` maps `x` to `-x`). `reorthogonalize` defaults to `False` and keeps the float32 output bit-identical to the single-pass layer.
- **`PolarWeightNorm.build()` is eager** (NumPy seed kernel). Never trace an unbuilt instance. The seed kernel is drawn in the variable dtype (`plan-2026-12-11T080448-328a5896/D-005`), so a float64 layer starts at the float64 `Dense` kernel. A non-power-of-two `fan_in` pads to the next power of two, and the padding is unreachable: every tree node whose sin child covers only padding (and whose cos child holds a real coordinate) decodes as `(cos, sin) = (1, 0)` and encodes as angle 0 with the cos child passed up signed (`_forced_nodes`, shared by `polar_encode` and `polar_decode`; owner item O9, `plan-2026-12-11T133644-321957aa/D-013`). The slice therefore keeps unit norm for any angles and the renormalization gain is 1. Do not replace this with a floor on the slice norm or a padding-mass penalty: a floor still allows a gain of `1/floor` and adds a config key, a penalty changes the loss. A fresh layer is bit-identical to the rule without forced nodes at every `fan_in`; a power of two has no forced node. Above a forced node a level >= 2 angle spans `[-pi/2, pi/2]`, not `[0, pi/2]`, so an angle prior centred on `pi/4` misreads those parents. `activation` goes through `layers.activations.common.resolve_activation`, which rejects `keras.layers.Layer` instances.
- **`get_config()` returns every constructor argument**, and `axis` as written (not build-normalized). `GlobalResponseNormalization.get_config()` returns `epsilon` as `float`.

## Dependencies

Internal:

- `dl_techniques.utils.logger.logger` for debug logging (no prints).
- `dl_techniques.utils.keras_registration.register_dl_technique` for registration.
- `dl_techniques.utils.dtype_policy.statistics_dtype` for the statistics dtype.
- `dl_techniques.constraints.value_range_constraint.ValueRangeConstraint` (`energy_layer_norm.py`).
- `dl_techniques.layers.activations.common` (`resolve_activation`, `serialize_activation`) and `dl_techniques.utils.tensors.is_power_of_two` (`polar_weight_norm.py`).

External: `keras` (Keras 3, `keras.ops` for math), `numpy` (only `polar_weight_norm.py`), `inspect` and `typing` (factory).

## Failure modes

- Unknown type: `ValueError("Unknown normalization type: '<x>'. Supported types: ...")` from the builder.
- Misspelled or unsupported kwarg: `ValueError("Invalid parameters for <type>: {...}. Valid parameters: [...]")`.
- Out-of-range value: `ValueError` from the class's own check, reached through `_construct` on the builder and validator paths and directly otherwise. A non-positive or non-finite factory stabilizer raises `require_positive`'s `epsilon must be positive, got ...` (or `... must be finite ...`).
- `epsilon=` passed to the builder for `local_response_norm` or `dynamic_tanh`: a logged warning, and the value is not passed; a nan or inf `ValueError("epsilon must be finite, ...")`.
- `epsilon` a str other than `"class_default"` (builder or validator, every type): `TypeError("epsilon must be a real number, None or 'class_default', got ...")`.
- Adaptive band layers built with `axis=(1, 2)` then called at another resolution: `InvalidArgumentError` on the multiply (CPU message `Incompatible shapes ...`).
- `RMSNorm` / `MeanCenteredRMSNorm` / `Qwen3NextRMSNorm` with `use_scale=True` and a dynamic normalized dimension: `ValueError` in `build()`.
- `BiasFreeBatchNorm`, `EnergyLayerNorm`, `GlobalResponseNormalization`, `LocalResponseNormalization`, `PolarWeightNorm` with an undefined channel / last dimension: `ValueError` in `build()`. GRN on a rank-1 input: `ValueError` in `build()`.
- Axis 0 (or `-rank`, which resolves to it), an out-of-range or a repeated axis in any class with an `axis`: `ValueError` in `build()`, prefixed with the class name; axis 0 reads `"<Class>: axis 0 (the batch dimension) cannot be normalized, got axis=<entry>"`.
- `DMLPlus` with an unknown `component`: `ValueError`; a non-str `component`: `TypeError`. `DMLPlus` without `component`: `TypeError` (required argument).
- Any constructor argument of the wrong type (a bool or a str where a number is expected, `1` where a bool is, `2.5` where an int is, `True` for an initializer): `TypeError` from the `_common.py` checkers, before Keras sees it.
- Swapping a shape-preserving norm for `decoupled_max_logit` / `dml_plus_*` through a config: downstream shape or unpacking errors, not a factory error.

## Working here

- **Adding a layer type**: create `<name>.py` with `@register_dl_technique("dl_techniques.layers.norms.<name>")`, implement `__init__`, `build`, `call`, `compute_output_shape`, `get_config`, and export it from `__init__.py` (`__all__`). If it belongs in the factory, add one `_REGISTRY` entry (a `_NormSpec`), the same key to the `NormalizationType` literal, and an entry to the `get_normalization_info()` dict. Nothing else: the validator's whitelist comes from the class signature, value checks come from constructing the class, and the derived sets come from the registry.
- **Choosing `epsilon_kwarg`**: leave the default `"epsilon"` if the class has `epsilon`. Name a new class's stabilizer `epsilon`, so no alias is needed; set `None` when there is nothing to bind (`local_response_norm`'s `k` is a paper hyperparameter, `dynamic_tanh` has none).
- **Masking**: if the layer is per-position along the feature axis, put `_FeatureAxisMaskingMixin` before `keras.layers.Layer` in the bases, store the axis as `self.axis`, and end `build()` with `super().build(input_shape)`. If its statistics cross positions, either take `mask` in `call()` and reduce over the real positions with `_masking.mask_weights` / `masked_mean` (as the adaptive pair and GRN do), then set `supports_masking = True`; or leave `supports_masking` at its default.
- **Style**: Sphinx/reST docstrings (`:param:` / `:type:` / `:raises:`) like every other file here. Use `keras.ops` for math. Import only `import keras` and qualify at the call site (`keras.ops.cast`, `keras.initializers.get`); no module here uses `from keras import ...`, and the repo import census pins that. Log through `dl_techniques.utils.logger`.
- **Tests** live in `tests/test_layers/test_norms/`. Per-class files: `test_geo_norm.py`, `test_rms_norm.py`, `test_mean_centered_rms_norm.py`, `test_qwen3_next_rms_norm.py`, `test_band_rms.py`, `test_mean_centered_band_rms_norm.py`, `test_adaptive_band_rms.py`, `test_mean_centered_adaptive_band_rms_norm.py`, `test_band_logit_norm.py`, `test_logit_norm.py`, `test_max_logit_norm.py`, `test_bias_free_batch_norm.py`, `test_global_response_norm.py`, `test_local_response_norm.py`, `test_dynamic_tanh.py`, `test_energy_layer_norm.py`, `test_polar_weight_norm.py`. Cross-cutting guards: `test_factory.py`, `test_the_norm_factory_family_is_pinned.py` (pins keys and the epsilon behavior), `test_the_factory_and_class_validators_agree.py`, `test_the_norms_propagate_masks.py`, `test_the_norm_statistics_follow_the_dtype_policy.py`, `test_the_scale_broadcasts_on_a_non_trailing_axis.py`, `test_an_inner_layer_follows_the_owners_dtype.py`, `test_the_base_from_config_round_trips.py`, `test_the_negative_alpha_init_is_checkpoint_visible.py`.
- **Running tests** (from the repo root, with the `.venv`): `.venv/bin/python -m pytest tests/test_layers/test_norms/ -q`. Scope to this directory plus the consumers you touched. Do not run the full suite (about 1.5 hours). Do not run pytest jobs in parallel.

## The layer contract

The rules every layer in this package is held to. They are enforced by
`tests/test_layers/test_norms/test_the_norms_conformance.py` (C1 to C11) and by
the shared helpers in `_common.py`. Where a class departs today, the rule names
it: a departure is a defect to fix or an open owner question, never a precedent.

1. **`__init__` validates and canonicalizes.** Store JSON-native values, and set
   every attribute the class will ever have, including build-time ones, to
   `None`. `LocalResponseNormalization` declares `_channels` and `_channel_axis` in
   `__init__` for exactly this reason. The masking mixin's build-time
   `_masking_rank` is declared as a class attribute instead.
2. **Errors**: `TypeError` for a wrong type, `ValueError` for a wrong value, for
   every constructor argument of every exported class. A `bool` is not a number
   here and `1` is not a bool; a `numpy.bool_` is a bool and is stored as `bool`.
   Every constructor argument goes through a `_common.py` checker
   (`require_positive`, `require_int`, `require_open_unit`, `require_bool`,
   `require_choice`, `require_keras_spec`, or `canonical_axis` for `axis`), whose
   message is `"<arg> must be <rule>, got <value!r>"`. An initializer,
   regularizer, constraint or activation of a non-identifier type is a
   `TypeError`; an unknown identifier string keeps Keras' own `ValueError`.
   Errors raised in `build()` (axis range from `resolve_axes`, prefixed with the
   class name; dynamic dimensions) are value errors. Conformance C11 reads every
   constructor signature, so a new argument fails C11 until it has a rule.
3. **`build()` resolves the axis through `_common.resolve_axes`**, so an
   out-of-range or duplicated axis raises before a backend sees it, and axis 0
   (the batch dimension) raises in every class (owner item O8).
   `BiasFreeBatchNorm` resolves its single int axis there too.
   `GlobalResponseNormalization`,
   `LocalResponseNormalization`, `EnergyLayerNorm`, `GeoNorm` and
   `PolarWeightNorm` take no `axis`.
4. **`call()` does every reduction and every variable read in
   `statistics_dtype(inputs.dtype)`** and returns `inputs.dtype`.
   `LocalResponseNormalization` casts the input to the statistics dtype before
   the window sum. The one
   departure is `DynamicTanh`, which is elementwise in the compute dtype with no
   reduction.
5. **The epsilon form is declared per class** and never changed: `add` is
   `sqrt(s + epsilon)` (RMS and band families, MaxLogit, GRN's norm, BFBN,
   Energy), `floor` is `sqrt(max(s, epsilon))` (LogitNorm, BandLogitNorm, GeoNorm
   with `epsilon**2`), `outside` is `sqrt(s) + epsilon` (PolarWeightNorm, GRN's
   mean). The band families passed the result through `maximum(..., epsilon)`
   until owner item O10, a floor that could not bind for `epsilon < 1`; it is gone
   and they are plain `add`. LRN's `k` and `DynamicTanh` have
   no stabilizer of these forms. A new layer uses `floor` on the sum of squares:
   it keeps a finite gradient at zero.
6. **Masking is decided per call or the rank is pinned.** The flag-carrying
   classes use `_FeatureAxisMaskingMixin`, which re-decides against the rank of
   the input being processed.
7. **Output is one tensor of the input shape and dtype.** The factory types that
   break this are declared in the registry metadata (`shape_preserving`,
   `output_arity`), not in prose. Outside the factory, `PolarWeightNorm` maps
   `(..., fan_in)` to `(..., units)` and `GeoNorm` takes a two-tensor list.
8. **`get_config()` covers every constructor argument and is JSON-stable**: a
   tuple axis serializes as a list, and every numeric hyperparameter as a
   Python `float` (`int` for an integer one), so a NumPy scalar argument
   survives `json.dumps`. A `bool` passed as a number raises. Pinned for every
   class by `test_c3_a_numpy_hyperparameter_is_stored_json_native` and
   `test_c3_a_bool_numeric_hyperparameter_is_refused`.
9. **Type hints are complete, and a parameter is documented once, in the class
   docstring.** Several older classes still repeat their parameters in an
   `__init__` docstring; new code does not.
