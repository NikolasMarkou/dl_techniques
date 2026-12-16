# Constraints Package

Custom Keras weight constraints applied during training to enforce value bounds or a fixed row norm on model parameters.

## Modules

- `value_range_constraint.py` — `ValueRangeConstraint` that clips weights to a configurable `[min_value, max_value]` range
- `soft_value_range_constraint.py` — `SoftValueRangeConstraint` that projects weights into `[min_value, max_value]` with a smooth softplus map instead of a hard clip; `enforce_hard_bounds=True` (default) repairs float32 rounding of the bounds (1 to 2 ulps on some intervals, measured), not the map, which has no undershoot
- `sphere_constraint.py` — `SphereConstraint(radius=2.0, axis=-1)`: `w * radius / ||w||` along `axis`, computed in float32 or wider, zero rows unchanged, entries that are 0 stay 0. Built for square-root simplex coordinates (`layers/activations/square_root_simplex.py`), where `radius` is the weight's learning rate (Adam `lr * 2 / r`, SGD `lr * 4 / r**2`, relative to radius 2). It does not read `keras.backend.epsilon()`, which is why it is not `keras.constraints.MinMaxNorm`. Note the default `axis=-1`; the Keras norm constraints default to 0

## Conventions

- Constraints inherit from `keras.constraints.Constraint`
- Must implement `__call__(self, w)` and `get_config()` for serialization
- `__init__.py` is empty — import directly: `from dl_techniques.constraints.value_range_constraint import ValueRangeConstraint`

## Testing

Tests in `tests/test_constraints/`.
