# Constraints

A Keras constraint is a projection applied to a weight after every optimizer update. Import each class from its own module.

| Class | Module | Projection | Use it for |
|---|---|---|---|
| `ValueRangeConstraint` | `value_range_constraint.py` | element-wise clip to `[min_value, max_value]` | hard bounds, non-negativity |
| `SoftValueRangeConstraint` | `soft_value_range_constraint.py` | smooth softplus map into `[min_value, max_value]` | bounded parameters that should stay ordered past a bound |
| `SphereConstraint` | `sphere_constraint.py` | each row rescaled to L2 norm `radius`; a zero row stays zero | categorical weights stored as square-root simplex coordinates |

## SphereConstraint

A weight read as `p = u**2 / sum(u**2)` does not depend on the norm of `u`, so projecting `u` back to a fixed radius leaves `p` unchanged and fixes the size of the next gradient step. The radius is then the weight's learning rate: under Adam, radius `r` with rate `lr` behaves as radius 2 with `lr * 2 / r` (up to Adam's epsilon), and under SGD as radius 2 with `lr * 4 / r**2`.

```python
import keras

from dl_techniques.constraints.sphere_constraint import SphereConstraint
from dl_techniques.initializers import SquareRootSimplexInitializer

self.coordinates = self.add_weight(
    name="coordinates",
    shape=(num_states, num_states),
    initializer=SquareRootSimplexInitializer(keras.initializers.Identity(gain=2.0), radius=2.0),
    constraint=SphereConstraint(radius=2.0),
    autocast=False,
)
```

Give the initializer and the constraint the same radius: the constraint first runs after the first optimizer step. A gradient clip changes the effective rate at any radius other than 2.
