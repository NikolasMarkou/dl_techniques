"""Custom Keras weight constraints.

A constraint is a projection Keras applies to a weight after every optimizer
update. Three live here. Two bound a weight to an interval and the third holds
each row of a weight at a fixed norm:

-   ``ValueRangeConstraint`` (``value_range_constraint.py``) clips exactly, with
    ``w' = max(lo, min(w, hi))``. It is flat outside the interval, so how far a
    weight went past a bound is discarded.
-   ``SoftValueRangeConstraint`` (``soft_value_range_constraint.py``) uses a
    monotone softplus composition that keeps rising outside the interval, so
    weights beyond a bound stay ordered instead of piling onto it. Use it for a
    WGAN critic, or for any bounded parameter that stalls when it saturates. Its
    ``enforce_hard_bounds`` guard (on by default) only repairs float32 rounding of
    the bounds; the map itself never crosses one.
-   ``SphereConstraint`` (``sphere_constraint.py``) rescales each row along
    ``axis`` to L2 norm ``radius`` and leaves a zero row at zero. It is the
    constraint of a categorical weight stored as square-root simplex
    coordinates, where ``radius`` acts as that weight's learning rate.

This package exports no public API; import each class from its own module.
"""
