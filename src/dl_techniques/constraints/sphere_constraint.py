"""Hold each row of a weight on a sphere of fixed radius.

Provides :class:`SphereConstraint`, which rescales every row of a weight tensor
to L2 norm ``radius`` after each optimizer update::

    w' = w * radius / ||w||        (along ``axis``; a zero row is left at zero)

Its use in this repository is a free categorical weight stored as square-root
simplex coordinates (:mod:`dl_techniques.layers.activations.square_root_simplex`).
``p = u**2 / sum(u**2)`` does not depend on ``||u||``, so the projection never
changes the distribution the weight encodes. It fixes the size of the next
gradient step instead, which makes ``radius`` that weight's learning rate: under
Adam, radius ``r`` with learning rate ``lr`` behaves as radius 2 with
``lr * 2 / r`` (up to Adam's epsilon), and under SGD as radius 2 with
``lr * 4 / r**2``. Both equivalences are asserted in
``tests/test_constraints/test_sphere_constraint.py``.

"Never changes the distribution" and "rescales" hold for an entry of magnitude at
least ``tiny * max(1, max|w|)`` over its row, with ``tiny`` the smallest normal
number of the work dtype (1.18e-38 in float32). The exception is a smaller nonzero
entry: it, or its ratio to the row's largest, is subnormal and is flushed to 0, so
the projection writes exactly 0 (measured in float32 on the CPU: next to a largest
entry of 2, an entry of 2.12e-38 comes back as 0 and one of 2.59e-38 does not). For
square-root coordinates that is permanent, because a coordinate of 0 has a gradient
of 0.
"""

import keras
from typing import Any, Dict

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import (
    check_axis,
    dtype_name,
    require_finite,
    validate_axis_arg,
    widened_dtype,
)
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.constraints.sphere_constraint")
class SphereConstraint(keras.constraints.Constraint):
    """Rescale each row of a weight to L2 norm ``radius``.

    Keras applies ``variable.constraint`` right after the optimizer has written
    its update, outside the gradient tape, so the weight is on the sphere
    whenever a forward pass reads it (the initial value is the initializer's
    responsibility).

    **Projection:**

    .. code-block:: text

        w  [..., K]
              ▼
        ┌──────────────────────┐
        │ cast to work dtype   │  float32 or wider
        └──────────┬───────────┘
                   ▼
        ┌──────────────────────┐
        │ v = w / max|w|       │  no underflow or overflow in the squares
        └──────────┬───────────┘
                   ▼
        ┌──────────────────────┐
        │ v * radius / ||v||   │  a row with ||v|| == 0 is returned unchanged
        └──────────┬───────────┘
                   ▼
        w' [..., K]  in the dtype of w

    The map is a positive rescaling of each row. Signs are kept, and an entry
    that is exactly 0 (a masked destination) stays exactly 0. A row holding a
    ``nan`` or an ``inf`` comes back non-finite. The exception to the rescaling is
    an entry below ``tiny * max(1, max|w|)``, which comes back as 0 (see the
    module docstring).

    :param radius: L2 norm of every nonzero row after the projection. Finite
        and positive. Defaults to 2.0.
    :type radius: float
    :param axis: Axis that holds one row. Any integer, including a NumPy
        integer (stored as a Python ``int``). Its range is checked against the
        rank of the weight at call time. Defaults to -1, unlike the Keras norm
        constraints, whose default is 0.
    :type axis: int

    :raises ValueError: If ``radius`` is not a finite positive real number or
        ``axis`` is not an integer (a ``bool`` is refused for both), and from
        ``__call__`` if ``axis`` is out of range for the weight's rank.

    Example::

        self.coordinates = self.add_weight(
            shape=(num_states, num_states),
            initializer=SquareRootSimplexInitializer(radius=2.0),
            constraint=SphereConstraint(radius=2.0),
            autocast=False,
        )
    """

    def __init__(self, radius: float = 2.0, axis: int = -1) -> None:
        """Validate and store the radius and the axis.

        :param radius: Target L2 norm of each row.
        :type radius: float
        :param axis: Axis that holds one row.
        :type axis: int
        :raises ValueError: If ``radius`` is not a finite positive real number
            or ``axis`` is not an integer.
        """
        self.radius = require_finite("radius", radius, positive=True)
        self.axis = validate_axis_arg("axis", axis)

    def __call__(self, w: Any) -> Any:
        """Return ``w`` with every nonzero row rescaled to norm ``radius``.

        :param w: Weight tensor or variable of rank 1 or higher.
        :type w: Any
        :return: Tensor of the same shape and dtype as ``w``.
        :rtype: Any
        :raises ValueError: If ``axis`` is out of range for the rank of ``w``.
        """
        w = keras.ops.convert_to_tensor(w)
        output_dtype = dtype_name(w.dtype)
        work_dtype = widened_dtype(output_dtype)
        x = keras.ops.cast(w, work_dtype)
        axis = check_axis(self.axis, x.shape)

        # The row is scaled to max-abs 1 before it is squared: a float32 row of
        # 1e-30 would otherwise have norm 0 and a row of 1e30 norm inf.
        peak = keras.ops.max(keras.ops.abs(x), axis=axis, keepdims=True)
        v = x / keras.ops.where(peak == 0, keras.ops.ones_like(peak), peak)
        # DECISION plan-2026-12-16T123229-904e59a9/D-003
        # The denominator is the norm itself, with zero rows handled by the `where`. Do NOT
        # replace this class with `keras.constraints.MinMaxNorm` and do NOT add
        # `keras.backend.epsilon()` to the norm: that epsilon is a mutable process global
        # (1e-4 is routine under mixed_float16), and with it every row lands short of
        # `radius`, which also moves the effective learning rate. See decisions.md D-003.
        norm = keras.ops.sqrt(keras.ops.sum(v * v, axis=axis, keepdims=True))
        zero = norm == 0
        projected = v * (self.radius / keras.ops.where(zero, keras.ops.ones_like(norm), norm))
        return keras.ops.cast(keras.ops.where(zero, x, projected), output_dtype)

    def get_config(self) -> Dict[str, Any]:
        """Return the constructor arguments for serialization.

        :return: A dict holding ``radius`` and ``axis``.
        :rtype: Dict[str, Any]
        """
        return {"radius": self.radius, "axis": self.axis}

# ---------------------------------------------------------------------
