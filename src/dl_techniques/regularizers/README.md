 v                          # Regularizers Module

The `dl_techniques.regularizers` module provides advanced Keras regularizers beyond standard L1/L2, targeting weight structure, sparsity, orthogonality, and information content. All regularizers are fully serializable for model saving/loading.

## What it is for

Standard Keras regularizers (L1, L2) penalize weight magnitude. This module adds regularizers that control the *structure* of weight distributions: binary/ternary weight preferences, Shannon entropy targeting, soft orthogonality/orthonormality constraints, spectral restricted isometry (SRIP), and sliced Gaussian regularization (SIGReg). These are used for weight binarization/ternarization, feature selection, deep network stabilization, isometry enforcement, and activation distribution regularization.

## How it works

All weight regularizers inherit from `keras.regularizers.Regularizer` and implement `__call__(self, x)` returning a scalar penalty and `get_config()` for serialization. Two additional components are not weight regularizers:
- `L2_custom` in `l2_custom.py` - L2 penalty accepting negative factor (research tool)
- `SIGRegLayer` in `sigreg.py` - Activation-based regularizer built as a `Layer` (uses `model.add_loss()`)

```text
Weight Regularizers (keras.regularizers.Regularizer)
├── BinaryPreferenceRegularizer     → double-well {low, high}
├── TriStatePreferenceRegularizer   → triple-well {-target, 0, +target}
├── EntropyRegularizer              → target normalized Shannon entropy
├── SoftOrthogonalConstraintRegularizer  → off-diagonal Gram = 0
├── SoftOrthonormalConstraintRegularizer → Gram = I
└── SRIPRegularizer                 → spectral norm of W^T W - I

Layer Regularizer (keras.layers.Layer)
└── SIGRegLayer                     → sliced Gaussian on activations
```

**Callbacks for annealing** (critical for preference regularizers):
- `BinaryPressureScheduler` - ramps `BinaryPreferenceRegularizer.multiplier` from 0
- `TriStatePressureScheduler` - ramps `TriStatePreferenceRegularizer.multiplier` from 0

## Files

- `binary_preference.py` - Double-well regularizer pulling weights toward two targets (default {0, 1}). Includes `BinaryPressureScheduler` callback and `create_binary_preference_regularizer` factory. Presets: `for_gates()` ({0, 1}, mean reduction, quadratic tails) for gates/masks; `for_bipolar_weights()` ({-1, +1}, sum reduction, quadratic tails) for kernels.
- `tri_state_preference.py` - Triple-well regularizer pulling weights toward {-target, 0, +target}. Includes `TriStatePressureScheduler` callback and `create_tri_state_preference_regularizer` factory. `from_weight_scale(fan_in)` sets target matched to He/Glorot initializer scale. Wells are asymmetric: outer wells 4x stiffer, zero well wider basin.
- `entropy_regularizer.py` - Targets normalized Shannon entropy of `softmax(|w|)`. `strength` scales penalty; `target_entropy` in [0, 1] (0.2=sparse, 0.5=balanced, 0.8=distributed). Factory `create_entropy_regularizer` supports preset modes.
- `soft_orthogonal.py` - Base class `_SoftOrthogonalBaseRegularizer` builds Gram matrix over smaller kernel axis (W^T W if units≤fan_in else W W^T). Two subclasses: `SoftOrthogonalConstraintRegularizer` (off-diagonal only, decorrelates, preserves magnitudes) and `SoftOrthonormalConstraintRegularizer` (full ||G-I||_F^2, drives singular values to 1). Optional L1/L2 coupled penalties. `use_matrix_scaling` divides by sqrt(rank) for width-invariant strength.
- `srip.py` - `SRIPRegularizer` penalizes spectral norm of W^T W - I via power iteration (approximates largest singular value without full SVD). Works on dense (2D) and conv (4D) kernels. Configurable `lambda_schedule` (default: epoch 0=0.1, 20=1e-3, 50=1e-4, 70=1e-6, 120=0). `update_lambda(epoch)` called from callback steps the schedule.
- `l2_custom.py` - `L2_custom`: standard L2 penalty accepting negative factor. `lambda>0` = ordinary weight decay; `lambda<0` = rewards larger weights (destabilizing, research tool). Includes `validate_float_arg` for finite float checking.
- `sigreg.py` - `SIGRegLayer` (Layer, not Regularizer): pushes random 1-D projections of activations toward standard Gaussian via characteristic function matching. Input (..., N, D), samples A ~ N(0,I) per call, computes SIGReg statistic over knots in [0,3]. Buffers (t, phi, weights) as non-trainable weights. Used via `model.add_loss()`. Naming caveat: `normalize_by_n=True` applies *N scaling (inverted from upstream PyTorch reference).

## How to use it

Binary preference (gates/masks):
```python
from dl_techniques.regularizers import BinaryPreferenceRegularizer, BinaryPressureScheduler

# Gates initialized in [0, 1], annealed in
reg = BinaryPreferenceRegularizer.for_gates(multiplier=0.0)
gate = layer.add_weight(shape=(units,), initializer="random_uniform", regularizer=reg)
model.fit(..., callbacks=[BinaryPressureScheduler(reg, target=0.5, warmup_epochs=5, ramp_epochs=20)])
```

Binary preference (kernel binarization):
```python
from dl_techniques.regularizers import BinaryPreferenceRegularizer, BinaryPressureScheduler

reg = BinaryPreferenceRegularizer.for_bipolar_weights(multiplier=0.0)
layer = keras.layers.Dense(64, kernel_regularizer=reg)
model.fit(..., callbacks=[BinaryPressureScheduler(reg, target=0.01, ramp_epochs=50)])
```

Ternary preference (kernel ternarization):
```python
from dl_techniques.regularizers import TriStatePreferenceRegularizer, TriStatePressureScheduler

reg = TriStatePreferenceRegularizer.from_weight_scale(fan_in=256, multiplier=0.0)
layer = keras.layers.Dense(64, kernel_regularizer=reg)
model.fit(..., callbacks=[TriStatePressureScheduler(reg, target=0.05, ramp_epochs=30)])
```

Entropy regularizer:
```python
from dl_techniques.regularizers import EntropyRegularizer, create_entropy_regularizer

# Medium entropy (balanced)
reg = EntropyRegularizer(strength=0.01, target_entropy=0.5)
layer = keras.layers.Dense(64, kernel_regularizer=reg)

# Or via factory preset
reg = create_entropy_regularizer(strength=0.02, mode='low')  # concentrated
```

Soft orthogonality:
```python
from dl_techniques.regularizers import SoftOrthogonalConstraintRegularizer, SoftOrthonormalConstraintRegularizer

# Decorrelate only (magnitudes free)
reg = SoftOrthogonalConstraintRegularizer(lambda_coefficient=1e-3)
dense = keras.layers.Dense(64, kernel_regularizer=reg)

# Orthonormal (singular values -> 1)
reg = SoftOrthonormalConstraintRegularizer(lambda_coefficient=1e-3)
conv = keras.layers.Conv2D(32, 3, kernel_regularizer=reg)
```

SRIP (spectral isometry):
```python
from dl_techniques.regularizers import SRIPRegularizer, create_srip_regularizer

reg = create_srip_regularizer(lambda_init=0.1, power_iterations=2)
conv = keras.layers.Conv2D(64, 3, kernel_regularizer=reg)

# Step schedule from callback
def on_epoch_begin(epoch, logs):
    reg.update_lambda(epoch)
model.fit(..., callbacks=[keras.callbacks.LambdaCallback(on_epoch_begin=on_epoch_begin)])
```

SIGReg (activation regularization):
```python
from dl_techniques.regularizers import SIGRegLayer

x = keras.Input(shape=(8, 16))  # (B, T=8, D=16)
sig = SIGRegLayer(knots=17, num_proj=1024, seed=0)
loss = sig(x)  # scalar
model = keras.Model(x, loss)
```

L2 with negative factor (research):
```python
from dl_techniques.regularizers import L2_custom

dense = keras.layers.Dense(3, kernel_regularizer=L2_custom(0.01))   # shrink
grow = keras.layers.Dense(3, kernel_regularizer=L2_custom(-0.01))  # expand
```

## Things to know

- **Annealing is mandatory** for `BinaryPreferenceRegularizer` and `TriStatePreferenceRegularizer`. At full strength from step zero, barriers freeze each weight into whichever well its initializer placed it in. Use `BinaryPressureScheduler` / `TriStatePressureScheduler` callbacks to ramp `multiplier` from 0.
- **Target placement matters**: {0, 1} is for gates/masks initialized inside [0, 1]. For zero-centered kernels (Glorot/He), use `for_bipolar_weights()` ({-1, +1}). For ternary, match `target` to actual weight scale via `from_weight_scale(fan_in)` - `target=1.0` on std~0.09 weights collapses to zero.
- **Reduction choice**: `sum` (default) keeps per-weight gradient independent of layer size. `mean` divides gradient by parameter count - a `multiplier` tuned on a small layer does nothing on a large one.
- **Quadratic tails recommended**: Pure quartic/sextic tails have unbounded cubic/quintic gradient growth. `quadratic_tails=True` (default in presets) replaces far tails with C2-continuous quadratic, capping gradient growth at linear.
- **Gram orientation**: Soft orthogonality builds Gram over smaller axis. For `units > fan_in` (expansion), W^T W is rank deficient; regularizer switches to W W^T (input directions), logged at INFO. This changes what "off-diagonal" means.
- **SRIP schedule is inert** until `update_lambda(epoch)` is called from a callback. Default schedule: epoch 0=0.1, 20=1e-3, 50=1e-4, 70=1e-6, 120=0.
- **SIGReg is a Layer**, not a Regularizer. It depends on forward activations, samples fresh random projection each call, and holds buffers as non-trainable weights. Use `model.add_loss(sigreg(activations))`.
- **L2_custom negative factor** is destabilizing - not for ordinary training. Research tool for probing network dynamics.
- **Serialization**: All use `@register_dl_technique("dl_techniques.regularizers.<module>")`. Models save/load without `custom_objects`.
- **Tests** in `tests/test_regularizers/`.