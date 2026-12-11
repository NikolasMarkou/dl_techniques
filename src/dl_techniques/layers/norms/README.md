# norms

A package of Keras 3 normalization layer classes, plus `PolarWeightNorm` (a weight reparameterization) and `GeoNorm` (a two-input residual update), and a factory that builds named normalization types from a string key. Two keys, `layer_norm` and `batch_norm`, are stock Keras layers; the rest are this package's classes, and `dml_plus_focal` and `dml_plus_center` both build `DMLPlus`. It lives at `src/dl_techniques/layers/norms/` in the `dl_techniques` library.

## What it is for

Deep networks train better when the size of the numbers flowing through them is controlled. A normalization layer does that. Different models want different versions: transformers like RMS-based ones, classifiers want their output scores bounded, out-of-distribution (OOD) detectors want direction and length of the logits kept apart, and bias-free image denoisers need a layer that adds no offset at all.

This package holds those variants in one place. The factory lets a config file say `"type": "rms_norm"` instead of hard-coding a class, so a model can swap its normalization without code changes.

## How it works

Most layers follow one recipe: pick the axes to reduce over, compute a statistic (RMS, L2 length, variance), divide the input by it, then apply an optional learnable scale. The families differ in what that last step is.

```mermaid
flowchart LR
    A[config: type + kwargs] --> B[create_normalization_from_config]
    B --> C[create_normalization_layer]
    C --> D[validate_normalization_config]
    D --> E[fill in epsilon=1e-6 if the type takes one]
    E --> F[layer instance]
```

Families:

- **RMS family** (`rms_norm`, `mean_centered_rms_norm`, `qwen3_next_rms_norm`): divide by the root mean square over the axis. The mean-centered version subtracts the mean first. The Qwen3-Next version (`Qwen3NextRMSNorm`, the Hugging Face Qwen3-Next and Gemma form) does not center and multiplies by `1 + scale`, with `scale` initialized to zeros: equal to `RMSNorm(use_scale=False)` at init, different once weight decay acts or HF weights are loaded.
- **Band family** (`band_rms`, `mean_centered_band_rms_norm`, `adaptive_band_rms`, `mean_centered_adaptive_band_rms_norm`): RMS-normalize (`sqrt(mean(x^2) + epsilon)`, no floor; until owner item O10 the result was also floored at `epsilon`, which changed the output only above `epsilon = 1`), then multiply by a scale held inside `[1 - max_band_width, 1]`. In `band_rms` and its mean-centered twin the scale is one learned scalar. In the adaptive pair it comes from a small internal `Dense` fed with the log of the input's own RMS.
- **Logit family** (`logit_norm`, `band_logit_norm`, `max_logit_norm`, `decoupled_max_logit`, `dml_plus_focal`, `dml_plus_center`): L2-normalize logit vectors, for calibration or OOD detection.
- **Others**: `bias_free_batch_norm` (variance only, no mean, no beta), `global_response_norm` (ConvNeXt V2 GRN), `local_response_norm` (AlexNet LRN), `dynamic_tanh` (`weight * tanh(alpha * x) + bias`, no statistics at all), `energy_layer_norm` (scalar gamma, vector delta).
- **Standard Keras**: `layer_norm` and `batch_norm` are wrappers over the stock Keras layers, only reachable through the factory.
- **Not a factory type**: `PolarWeightNorm`, a Dense-style layer whose kernel is stored as a radius per unit plus polar angles. It normalizes weights, not activations.
- **Not a factory type**: `GeoNorm` (arXiv:2601.22095), which replaces the Post-Norm step `Norm(x + sublayer(x))` with a geodesic step on the hypersphere. It takes `[x, sublayer_output]` and keeps `||x||`; it has no weights.

## Files

- `__init__.py` - exports the layer classes, `polar_encode`, `polar_decode`, the factory functions and the `NormalizationType` alias.
- `factory.py` - `create_normalization_layer`, `create_normalization_from_config`, `validate_normalization_config`, `get_normalization_info`, the `NormalizationType` literal and the `_REGISTRY` of per-type specs.
- `_common.py` - the shared argument checks: `canonical_axis`, `resolve_axes` (which refuses axis 0, the batch dimension, in every class), `ascending_weight_layout`, the constructor-argument checkers (`require_positive`, `require_int`, `require_open_unit`, `require_bool`, `require_choice`, `require_keras_spec`), and the two band gains. Every constructor argument of every class goes through one of them: a wrong type raises `TypeError`, a wrong value `ValueError`, with the message `"<arg> must be <rule>, got <value!r>"`.
- `_masking.py` - `normalizes_only_the_feature_axis`, the helper that decides whether a layer may claim `supports_masking`, and `_FeatureAxisMaskingMixin`, which derives the flag from it.
- `rms_norm.py` - `RMSNorm`, and the private base it shares with `MeanCenteredRMSNorm` and `Qwen3NextRMSNorm`.
- `mean_centered_rms_norm.py` - `MeanCenteredRMSNorm`.
- `qwen3_next_rms_norm.py` - `Qwen3NextRMSNorm`.
- `band_rms.py` - `BandRMSNorm`, and the private base it shares with `MeanCenteredBandRMSNorm`.
- `mean_centered_band_rms_norm.py` - `MeanCenteredBandRMSNorm`.
- `adaptive_band_rms.py` - `AdaptiveBandRMSNorm`, and the private base it shares with `MeanCenteredAdaptiveBandRMSNorm`.
- `mean_centered_adaptive_band_rms_norm.py` - `MeanCenteredAdaptiveBandRMSNorm`.
- `band_logit_norm.py` - `BandLogitNorm`.
- `logit_norm.py` - `LogitNorm`.
- `max_logit_norm.py` - `MaxLogitNorm`, `DecoupledMaxLogit`, `DMLPlus` (three classes in one file).
- `bias_free_batch_norm.py` - `BiasFreeBatchNorm`.
- `global_response_norm.py` - `GlobalResponseNormalization`.
- `local_response_norm.py` - `LocalResponseNormalization`.
- `dynamic_tanh.py` - `DynamicTanh`.
- `energy_layer_norm.py` - `EnergyLayerNorm`.
- `polar_weight_norm.py` - `PolarWeightNorm`, `polar_encode`, `polar_decode`.
- `geo_norm.py` - `GeoNorm`, geodesic residual update with layer-wise step decay.

## How to use it

Through the factory:

```python
from dl_techniques.layers.norms import (
    create_normalization_layer,
    create_normalization_from_config,
)

rms = create_normalization_layer('rms_norm', epsilon=1e-8, use_scale=True)

band = create_normalization_from_config(
    {'type': 'band_rms', 'max_band_width': 0.2, 'epsilon': 1e-7}
)
```

Directly, when the type is fixed:

```python
import keras
from dl_techniques.layers.norms import RMSNorm, PolarWeightNorm

y = RMSNorm(axis=-1)(keras.random.normal((4, 16, 64)))
z = PolarWeightNorm(4, activation="relu")(keras.random.normal((8, 7)))
```

Check what a type accepts before building:

```python
from dl_techniques.layers.norms import validate_normalization_config

validate_normalization_config('band_rms', axis=-1, max_band_width=0.1)  # returns True, or raises ValueError (TypeError for a wrong type)
```

Registered factory keys: the `NormalizationType` literal in `factory.py`.

Constructor defaults worth knowing (class defaults, not factory defaults):

| Class | Key defaults |
| --- | --- |
| `RMSNorm`, `MeanCenteredRMSNorm` | `axis=-1`, `epsilon=1e-6`, `use_scale=True`, `scale_initializer="ones"` |
| `Qwen3NextRMSNorm` | `axis=-1`, `epsilon=1e-6`, `use_scale=True`, `scale_initializer="zeros"` |
| `BandRMSNorm`, `MeanCenteredBandRMSNorm` | `max_band_width=0.1`, `epsilon=1e-7`, `band_initializer="zeros"`, `band_regularizer` omitted gives L2(1e-5), an explicit `None` gives none |
| `AdaptiveBandRMSNorm`, `MeanCenteredAdaptiveBandRMSNorm` | same as above, but `band_regularizer=None` stays None |
| `BandLogitNorm` | `max_band_width=0.01`, `epsilon=1e-7` |
| `LogitNorm` | `temperature=0.04`, `epsilon=1e-7` |
| `MaxLogitNorm`, `DecoupledMaxLogit` | `epsilon=1e-7`; `DecoupledMaxLogit` also `cosine_weight=1.0` (the fixed weight on the cosine term) |
| `DMLPlus` | `component` required (which component it returns: `"focal"` the cosine, `"center"` the magnitude), `epsilon=1e-7` |
| `BiasFreeBatchNorm` | `epsilon=1e-6`, `momentum=0.99`, `use_scale=True` |
| `GlobalResponseNormalization` | `epsilon=1e-6`, `gamma_initializer='ones'`, `beta_initializer='zeros'`, `use_beta=True` |
| `LocalResponseNormalization` | `depth_radius=2`, `alpha=1e-4`, `beta=0.75` (the exponent on the denominator, not a weight), `k=1.0` |
| `DynamicTanh` | `alpha_init_value=0.5`, `weight_initializer='ones'`, `bias_initializer='zeros'` |
| `EnergyLayerNorm` | `epsilon=1e-5`, `gamma_constraint` defaults to a floor of 1e-3 |
| `PolarWeightNorm` | `units` required, `kernel_initializer="glorot_uniform"`, `epsilon=1e-12` |

## Things to know

- **The factory is not a drop-in for direct construction.** It sets `epsilon=1e-6` on every type that takes one, unless you pass `epsilon` yourself. For Keras `layer_norm` and `batch_norm` the Keras default is `1e-3`, so the factory divides epsilon by 1000. `energy_layer_norm` goes from `1e-5` to `1e-6`. The band, `band_logit_norm`, `logit_norm`, `max_logit_norm`, `decoupled_max_logit`, `dml_plus_focal` and `dml_plus_center` types go from `1e-7` to `1e-6`. Pass `epsilon="class_default"` (or build the class directly) to get the class's own default: the factory then binds nothing, the built config stores the class's float, the two types with no epsilon treat it as omitted, and any other string raises `TypeError`. An omitted epsilon still means `1e-6`.
- **`epsilon` is ignored for two types, and the factory says so.** `local_response_norm` has no epsilon (its constant is `k`), and `dynamic_tanh` has none either. The factory takes `epsilon` as a named argument (default `None`, meaning 1e-6 for every other type) and does not forward it for those two; an explicit finite value logs a warning and the layer still builds, because callers such as the text decoder pass `epsilon` for any configured type. A nan or inf raises.
- **Some factory types do not preserve shape**, and `get_normalization_info()` says which (`shape_preserving`, `output_arity`). They reduce the normalized axis away. On a `(3, 5, 8)` input at `axis=-1`: `decoupled_max_logit` returns a 3-tuple `(combined score, MaxCosine, MaxNorm)` of `(3, 5)` tensors; `dml_plus_center` returns a 2-tuple `(MaxNorm, norm factor)` shaped `(3, 5)` and `(3, 5, 1)`; `dml_plus_focal` returns one `(3, 5)` tensor. `max_logit_norm` does keep its shape.
- **The factory rejects unknown kwargs, and a non-positive or non-finite epsilon.** The accepted set for each type is read from the target class's `__init__` signature plus `name`, `epsilon`, and the Keras base kwargs (`dtype`, `trainable`, `activity_regularizer`, `autocast`). `get_normalization_info()[t]['parameters']` is only a curated hint list, not the full set.
- **`component` cannot be passed to `dml_plus_focal` or `dml_plus_center`.** The factory sets it, and the validator raises if you try.
- **GRN and LRN are different algorithms.** GRN (`global_response_norm`) scores each channel over all spatial positions, multiplies the input by that score and adds the input back; it has a trainable scale `gamma` and a trainable offset `beta`. LRN (`local_response_norm`) divides each channel by the squared energy of neighbouring channels, and has no trainable weights; its `beta` is the fixed exponent on that denominator. LRN accepts rank 3 or 4 only; GRN accepts any rank from 2 upward.
- **GRN gamma starts at ones.** The ConvNeXt V2 paper starts it at zero (identity at init). Pass `gamma_initializer='zeros'` to match the paper; `ConvNextV2Block` does, the layer's own default stays `'ones'`.
- **Masking depends on the axis.** The classes built on `_masking._FeatureAxisMaskingMixin` claim `supports_masking` only when the normalized axis is the feature axis (the last one): `rms_norm`, `mean_centered_rms_norm`, `qwen3_next_rms_norm`, `band_rms`, `mean_centered_band_rms_norm`, `band_logit_norm`, `logit_norm` and `max_logit_norm`. `DynamicTanh`, `EnergyLayerNorm` and the two-input `GeoNorm` (whose output takes the mask of `x`) always claim it. The two adaptive band types (`adaptive_band_rms`, `mean_centered_adaptive_band_rms_norm`) and GRN claim it at every axis: their statistics cross positions, so given a Keras mask they reduce over the real positions only, and padding content moves no real position. `bias_free_batch_norm`, LRN, `decoupled_max_logit` and `dml_plus` do not claim it at all.
- **Adaptive band layers lock to a resolution** when a spatial or sequence axis is normalized. The internal `Dense` is sized at build time from the product of the normalized axis sizes. `axis=(1, 2)` built on 8x8 input fails on 16x16. The default `axis=-1` and the all-non-batch-axes case do not lock. Axis 0 is rejected.
- **Axis 0 is refused everywhere.** Every class with an `axis` raises `ValueError` in `build()` when an entry resolves to the batch dimension (`0`, or `-rank`).
- **A non-ascending axis tuple works.** The RMS family (`scale`) and `DynamicTanh` (`weight`, `bias`) store the weight in the order the axes were written and apply it transposed to ascending order, so `axis=(2, 1)` and `axis=(1, 2)` normalize the same way, differ only in the stored layout, and return the input shape.
- **`BandLogitNorm`'s scale is one trained scalar.** Its only weight is `band_param` (shape `()`, zeros), and the scale is `(1 - w) + w * (tanh(4 * band_param) + 1) / 2` with `w = max_band_width`, which starts at `1 - 0.5 * max_band_width`. It does not read the input, so every vector along `axis` (an int or a tuple) gets the same L2 norm at any rank, and a layer built at one rank runs at another. Until owner items O5 and #19 the scale came from an inner `LayerNormalization`, which was input-adaptive at a non-trailing axis; archives with that inner layer's weights no longer load.
- **`BiasFreeBatchNorm` is homogeneous only at inference.** `f(a*x) = a*f(x)` holds with `training=False`. In training mode it uses batch variance and is scale-invariant instead. It has `running_var` and optional `gamma`, and no `moving_mean` or `beta`.
- **`DynamicTanh` rejects `alpha_init_value <= 0`.** A saved model whose config holds a non-positive value no longer loads.
- **`EnergyLayerNorm` keeps `gamma` a scalar on purpose.** Its output is the gradient of a Lagrangian with a positive semi-definite Hessian, which the Energy Transformer's energy-descent guarantee needs. A per-feature gamma breaks that. `gamma` is constrained to `>= 1e-3` by default; pass `gamma_constraint=None` to turn it off.
- **`PolarWeightNorm` is not shape-preserving or a factory type.** It maps `(..., fan_in)` to `(..., units)`, rebuilds its kernel on every forward pass, and runs the kernel rebuild, matmul and bias in the statistics dtype (float32 for float16 and float32 inputs, float64 under a float64 policy). Build it by calling it once eagerly (or via `keras.Input`) before wrapping it in `tf.function`, because `build()` uses NumPy.
- **`GeoNorm` is a two-input layer and not a factory type.** `GeoNorm()([x, s], layer_idx=k)`, or `GeoNorm(layer_idx=k)` (serialized; a call argument overrides it). A layer given neither logs one warning and steps at `k = 0`, the largest step. The output keeps the Keras mask of `x`, and a token with `||x|| <= epsilon` passes through unchanged. Defaults: `schedule='harmonic'`, `alpha=1.0`, `clamp=pi/4` (`None` disables it, and a large update then wraps around the sphere; applied to `||v||/||x||` before the decay), `epsilon=1e-6`. `TransformerLayer(normalization_position='geo')` builds two of them.
- **`LocalResponseNormalization` holds no weight.** The window sum is `2 * depth_radius + 1` shifted slices of the zero-padded square, added in the statistics dtype, so `count_params()` is 0 (AlexNet's total is 60,965,224). Until owner item O1 it stored a non-trainable `(C, C)` band named `neighbourhood_band`; a `.keras` archive that holds it fails to load with `ValueError`, and `load_weights(..., skip_mismatch=True)` reads the rest. The backend matmul did not always add the window left to right, so the slices agree with it bit for bit at 96 channels and within 2 float32 ulp at every other width measured (8, 16, 512, 2048).
- **Statistics dtype.** The RMS and band families (including the adaptive pair), `bias_free_batch_norm`, `energy_layer_norm`, `geo_norm`, `global_response_norm`, `logit_norm`, `band_logit_norm`, the `max_logit_norm` classes, `local_response_norm` and `PolarWeightNorm` compute in float32 at minimum (float64 under a float64 policy) and cast back to the input dtype. `dynamic_tanh` computes in the compute dtype.
- Tests are in `tests/test_layers/test_norms/`.
