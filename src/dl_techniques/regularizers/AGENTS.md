# Regularizers Package

Path: `src/dl_techniques/regularizers`
Purpose: Advanced Keras regularizers targeting weight structure, sparsity, orthogonality, and information content; plus activation-based SIGReg layer.

## Scope

This package contains 7 implementation files plus `__init__.py`. It covers:

- **Weight regularizers** (inherit `keras.regularizers.Regularizer`):
  - `BinaryPreferenceRegularizer` - double-well {low, high}
  - `TriStatePreferenceRegularizer` - triple-well {-target, 0, +target}
  - `EntropyRegularizer` - target normalized Shannon entropy
  - `SoftOrthogonalConstraintRegularizer` - off-diagonal Gram = 0
  - `SoftOrthonormalConstraintRegularizer` - full ||G-I||_F^2
  - `SRIPRegularizer` - spectral norm of W^T W - I
  - `L2_custom` - L2 with optional negative factor

- **Callbacks** (for annealing preference regularizers):
  - `BinaryPressureScheduler`
  - `TriStatePressureScheduler`

- **Factories**: `create_binary_preference_regularizer`, `create_tri_state_preference_regularizer`, `create_entropy_regularizer`, `create_srip_regularizer`

- **Layer regularizer** (not a weight regularizer):
  - `SIGRegLayer` - sliced Gaussian on activations via characteristic function

What is NOT here: standard Keras L1/L2 (built-in), constraints (see `constraints/`), initializers (see `initializers/`).

## Architecture

```mermaid
flowchart TD
    subgraph WeightReg[Weight Regularizers]
        direction TB
        BPR[BinaryPreferenceRegularizer]
        TSP[TriStatePreferenceRegularizer]
        ER[EntropyRegularizer]
        SOFT[SoftOrthogonal/Orthonormal]
        SRIP[SRIPRegularizer]
        L2C[L2_custom]
    end

    subgraph Callbacks[Annealing Callbacks]
        direction TB
        BPS[BinaryPressureScheduler]
        TPS[TriStatePressureScheduler]
    end

    subgraph LayerReg[Layer Regularizer]
        direction TB
        SIG[SIGRegLayer]
    end

    BPS -.-> BPR
    TPS -.-> TSP
    Model[Model] --> WeightReg
    Model -.-> Callbacks
    Model --> LayerReg
```

**Serialization**: All weight regularizers use `@register_dl_technique("dl_techniques.regularizers.<module>")` from `dl_techniques.utils.keras_registration`. Constructor args saved before `super().__init__()` and exposed in `get_config()`. Round-trip: `cls.from_config(reg.get_config())` must work.

**Backend compliance**: Use `keras.ops` (never raw `tf.*`). New files use `import keras` and qualify at call site.

**Annealing contract**: Preference regularizers (`BinaryPreferenceRegularizer`, `TriStatePreferenceRegularizer`) store `multiplier` as non-trainable `keras.Variable` when `annealable=True` (default). Callbacks `BinaryPressureScheduler` / `TriStatePressureScheduler` call `set_multiplier(value)` on `on_epoch_begin`. Annealing is mandatory - at full strength from step zero, barriers freeze weights into initializer-chosen wells.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public API re-exports | 19 symbols in `__all__`; `L2_custom` and `SIGRegLayer` not exported (import from module) |
| `binary_preference.py` | Double-well regularizer + scheduler + factory | Presets: `for_gates()` ({0,1}, mean, quad tails), `for_bipolar_weights()` ({-1,+1}, sum, quad tails). `L'(mid)=m`, `L''(min)=8m/h^2`, local L2 lambda = 4m/h^2 |
| `tri_state_preference.py` | Triple-well regularizer + scheduler + factory | Wells at {-t,0,+t}, barrier height = m. `from_weight_scale(fan_in)` sets `t = 0.7 * E|w|`. Outer wells 4x stiffer than zero well. Watershed at `t/sqrt(3)`. |
| `entropy_regularizer.py` | Shannon entropy targeting | Pipeline: `p=softmax(|w|)` → `H=-sum(p log p)` → `H_norm=H/log(n)` → `(H_norm - target)^2 * strength`. Presets: low=0.2, medium=0.5, high=0.8. |
| `soft_orthogonal.py` | Base + two orthogonality regularizers | `_kernel_gram`: smaller of W^T W (units≤fan_in) or W W^T. `SoftOrthogonal`: off-diagonal only (decorrelate, preserve mags). `SoftOrthonormal`: ||G-I||_F^2 (singular values→1). Optional coupled L1/L2. `use_matrix_scaling` divides by sqrt(rank). |
| `srip.py` | Spectral norm regularizer | Power iteration approximates `||W^T W - I||_2`. Works on dense (2D) and conv (4D) kernels. Default `lambda_schedule`: {20:1e-3, 50:1e-4, 70:1e-6, 120:0}. `update_lambda(epoch)` steps schedule. |
| `l2_custom.py` | L2 with negative factor | `loss = l2 * sum(w^2)`. `l2>0` shrinks, `l2<0` grows (destabilizing). `validate_float_arg` checks finite float. Not for ordinary training. |
| `sigreg.py` | SIGReg activation layer | Input (..., N, D), samples A~N(0,I) per call, computes characteristic function residual vs `phi(t)=exp(-t^2/2)` on knots in [0,3]. Buffers (t, phi, weights) as non-trainable weights. Used via `model.add_loss()`. |

## Public interface

**Weight regularizers** (import from `dl_techniques.regularizers`):
- `BinaryPreferenceRegularizer(multiplier=1.0, low=0.0, high=1.0, reduction='sum', quadratic_tails=False, annealable=True, name=None)` - `__call__` returns scalar. `for_gates()`, `for_bipolar_weights()` presets. `set_multiplier(value)`, `multiplier_value`, `equivalent_l2_lambda`.
- `TriStatePreferenceRegularizer(multiplier=1.0, target=1.0, reduction='sum', quadratic_tails=False, annealable=True, name=None)` - `__call__` returns scalar. `from_weight_scale(fan_in, multiplier=0.0, threshold_ratio=0.7, gain=2.0)`. `set_multiplier(value)`, `multiplier_value`, `watershed`, `equivalent_l2_lambda_at_zero`, `equivalent_l2_lambda_at_target`.
- `EntropyRegularizer(strength=0.01, target_entropy=0.7, axis=-1, epsilon=1e-10)` - `__call__` returns scalar.
- `SoftOrthogonalConstraintRegularizer(lambda_coefficient=1e-3, l1_coefficient=0.0, l2_coefficient=0.0, use_matrix_scaling=True)` - `__call__` returns scalar.
- `SoftOrthonormalConstraintRegularizer(lambda_coefficient=1e-3, l1_coefficient=0.0, l2_coefficient=0.0, use_matrix_scaling=True)` - `__call__` returns scalar.
- `SRIPRegularizer(lambda_init=0.1, power_iterations=2, epsilon=1e-7, lambda_schedule={20:1e-3, 50:1e-4, 70:1e-6, 120:0})` - `__call__` returns scalar. `update_lambda(epoch)`, `current_lambda`.
- `L2_custom(l2=0.01)` - `__call__` returns scalar. `l2` may be negative.

**Callbacks** (import from `dl_techniques.regularizers`):
- `BinaryPressureScheduler(regularizer, target, warmup_epochs=0, ramp_epochs=10)` - `on_epoch_begin` calls `regularizer.set_multiplier(target * clamp((epoch-warmup)/ramp, 0, 1))`.
- `TriStatePressureScheduler(regularizer, target, warmup_epochs=0, ramp_epochs=10)` - same ramp, drives `TriStatePreferenceRegularizer`.

**Factories** (import from `dl_techniques.regularizers`):
- `create_binary_preference_regularizer(multiplier=1.0, low=0.0, high=1.0, **kwargs)`
- `create_tri_state_preference_regularizer(multiplier=1.0, target=1.0, **kwargs)`
- `create_entropy_regularizer(strength=0.01, target_entropy=None, mode=None, **kwargs)` - `mode` in {'low','medium','high'}
- `create_srip_regularizer(lambda_init=0.1, power_iterations=2, epsilon=1e-7, lambda_schedule=None)`

**Layer regularizer** (import from `dl_techniques.regularizers.sigreg`):
- `SIGRegLayer(knots=17, num_proj=1024, seed=None, normalize_by_n=False, **kwargs)` - `call(proj)` returns scalar. Input (..., N, D). Buffers: `t` (knots,), `phi` (knots,), `weights_` (knots,). `normalize_by_n=True` applies *N scaling (inverted from upstream).

## Data shapes

| Regularizer | Input shape | Output | Notes |
| --- | --- | --- | --- |
| BinaryPreference | any (weight tensor) | scalar | Per-weight penalty reduced by sum/mean |
| TriStatePreference | any (weight tensor) | scalar | Per-weight penalty reduced by sum/mean |
| EntropyRegularizer | any, reduced over `axis` | scalar | `softmax(|w|)` over axis, then entropy |
| SoftOrthogonal/Orthonormal | rank≥2, output channels last | scalar | Gram over min(fan_in, units) |
| SRIP | rank≥2 (dense 2D, conv 4D, else flatten) | scalar | Conv reshaped to (H*W*C_in, C_out) |
| L2_custom | any (weight tensor) | scalar | `l2 * sum(w^2)` |
| SIGRegLayer | (..., N, D) | scalar (0-D) | Averages over N axis |

## Invariants and constraints

1. **All weight regularizers inherit `keras.regularizers.Regularizer`** and implement `__call__(self, x)` returning scalar and `get_config()`.

2. **Preference regularizers require annealing** - at full `multiplier` from step zero, barriers freeze each weight into its initializer-chosen well. `multiplier` stored as non-trainable `keras.Variable` when `annealable=True` (default). Callbacks `BinaryPressureScheduler` / `TriStatePressureScheduler` ramp it. Never use without annealing in practice.

3. **Target placement is critical**:
   - Binary {0, 1}: only for gates/masks initialized inside [0, 1]. On zero-centered kernels (Glorot/He), all weights start in w=0 well and cannot cross barrier → collapse to zero. Use `for_bipolar_weights()` ({-1, +1}) for kernels.
   - Ternary: `target` must match actual weight scale. `target=1.0` on std~0.09 weights → all in zero basin → collapse. Use `from_weight_scale(fan_in)` (sets `target = 0.7 * E|w|`).

4. **Reduction semantics**: `sum` (default, matches Keras built-ins) keeps per-weight gradient independent of layer size. `mean` divides gradient by parameter count - `multiplier` tuned on small layer does nothing on large one.

5. **Tails**: Binary = quartic, Ternary = sextic. Unbounded cubic/quintic gradient growth outside [low, high] / [-target, target]. `quadratic_tails=True` (default in presets) replaces far tails with C2-continuous quadratic matching value, slope, curvature at targets. Strongly recommended.

6. **Soft orthogonality Gram orientation**: Built over smaller kernel axis. `units ≤ fan_in` → W^T W (output channels orthonormal). `units > fan_in` → W W^T (input directions orthonormal; logged at INFO). For off-diagonal variant, this changes what "decorrelate" means.

7. **SRIP power iteration**: Approximates spectral norm without full SVD. `power_iterations=2` default. Starting vector seeded from matrix shape for determinism. Near-zero weights → Gram spectral norm is noise → returns `epsilon` floor.

8. **SRIP schedule inert** until `update_lambda(epoch)` called from callback. Default: {20:1e-3, 50:1e-4, 70:1e-6, 120:0}.

9. **SIGReg is a Layer, not Regularizer** - depends on forward activations, samples fresh A per call, holds buffers as non-trainable weights. Use `model.add_loss(sigreg(activations))`. Input (..., N, D), averages over N axis.

10. **SIGReg `normalize_by_n` naming inverted from upstream**: Upstream's `normalize_by_n=True` *skips* *N multiplication; here `normalize_by_n=True` *applies* *N. Default `False` preserves prior behavior.

11. **L2_custom negative factor** is destabilizing - not for ordinary training. Research tool only.

12. **Serialization**: All use `@register_dl_technique("dl_techniques.regularizers.<module>")`. `L2_custom` and `SIGRegLayer` registered under their module names. Round-trip must work.

13. **No kwargs passthrough** - `keras.regularizers.Regularizer` defines no `__init__`, so any `**kwargs` reaches `object.__init__` and raises `TypeError`. Constructors accept only documented params; `binary/tri_state` accept legacy `scale` only.

## Dependencies

**Internal**:
- `dl_techniques.utils.logger` - centralized logging
- `dl_techniques.utils.keras_registration.register_dl_technique` - serialization registry

**External (runtime)**:
- `tensorflow` >= 2.18, `keras` >= 3.8 - base framework
- `numpy` - SIGReg buffer initialization, `tri_state_preference` math constants

**External (test only)**:
- `pytest`, `pytest-cov` - test runner

## Failure modes

| Symptom | Cause | Resolution |
| --- | --- | --- |
| Weights collapse to zero with binary regularizer | {0, 1} targets on zero-centered kernel initializer | Use `for_bipolar_weights()` ({-1, +1}) for kernels |
| Ternary regularizer collapses all weights to zero | `target=1.0` but weights have std~0.09 | Use `from_weight_scale(fan_in)` to match target to initializer scale |
| Gradient explosion / NaN | Pure quartic/sextic tails without `quadratic_tails=True` | Enable `quadratic_tails=True` (default in presets) |
| `multiplier` has no effect on large layer | Using `reduction='mean'` | Use `reduction='sum'` (default) for size-invariant per-weight gradient |
| Soft orthogonality decorrelates wrong directions | `units > fan_in` (expansion layer) | Gram switches to W W^T (input directions); this is logged at INFO |
| SRIP schedule never changes | Not calling `update_lambda(epoch)` from callback | Add callback: `LambdaCallback(on_epoch_begin=lambda e, l: reg.update_lambda(e))` |
| `TypeError` on model load with SIGReg | Importing from package `__init__` (not exported) | Import from module: `from dl_techniques.regularizers.sigreg import SIGRegLayer` |
| `TypeError` on L2_custom construction | Passing `**kwargs` to `keras.regularizers.Regularizer` | Construct with `l2=` only; no extra kwargs |
| `ValueError: kernel shape not fully static` | Soft orthogonality/SRIP on layer with unknown shape | Build model first; regularizers need static kernel shape for Gram |

## Working here

**Adding a new weight regularizer**:
1. Create file in `regularizers/` (e.g., `my_regularizer.py`)
2. Subclass `keras.regularizers.Regularizer`, implement `__call__(self, x)` returning scalar and `get_config()`
3. Use `keras.ops` for all tensor ops
4. Decorate with `@register_dl_technique("dl_techniques.regularizers.my_regularizer")`
4. Save all `__init__` args as attributes; accept no `**kwargs` (or reject unknown)
5. If non-convex with barriers, make `multiplier` a `keras.Variable` with `annealable` flag and `set_multiplier()` method
6. Export from `__init__.py` (add to imports and `__all__`)
7. Add tests in `tests/test_regularizers/test_my_regularizer.py`: shape handling, serialization, gradient check

**Adding a new layer regularizer**:
1. Create file in `regularizers/` (e.g., `my_layer_reg.py`)
2. Subclass `keras.layers.Layer`, implement `call(self, inputs)` returning scalar
3. Create buffers in `build()` as non-trainable weights for serialization/device placement
4. Decorate with `@register_dl_technique("dl_techniques.regularizers.my_layer_reg")`
5. Document input/output shapes and usage via `model.add_loss()`
6. Do NOT export from package `__init__.py` (import from module directly)
7. Add tests in `tests/test_regularizers/test_my_layer_reg.py`

**Modifying existing regularizers**:
- Run scoped tests: `pytest tests/test_regularizers/test_<name>.py -vvv`
- Verify serialization round-trip: `model.save()`, `keras.models.load_model()`
- For preference regularizers: test annealing callback integration
- For orthogonality: test both `units ≤ fan_in` and `units > fan_in` shapes

**Commands**:
```bash
# Run regularizer tests only
pytest tests/test_regularizers/ -vvv

# Single file
pytest tests/test_regularizers/test_binary_preference.py -vvv

# Check serialization registry
pytest tests/test_serialization_registry.py -vvv
```

**Style**: Docstrings are Sphinx/reST (`:param:`, `:type:`, `:raises:`, `.. code-block:: text` diagrams). Match existing style; do not convert.