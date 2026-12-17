"""
Square-root simplex coordinates: ``p = u**2 / sum(u**2)``.

The map reads a distribution off the squares of unconstrained coordinates ``u``.
It is meant for a free categorical weight (an HMM transition row, the mixing
weights of a mixture, an operator selection), as the alternative to storing
logits and applying softmax.

Why not logits. The gradient of a loss with respect to a softmax logit ``z_k``
carries a factor ``p_k``, so an entry that has become tiny receives a tiny
update and takes thousands of steps to come back. With ``||u|| = 2``, one SGD
step on ``u`` moves ``p`` by ``-lr * (Diag(p) - p p^T) g`` to first order, the
natural-gradient direction for a categorical distribution, and a tiny entry
comes back in a handful of steps (``test_square_root_simplex.py``: a mixing
weight of 1e-4 passes 1/4 in at most 15 steps, against at least 4000 for
softmax on the same problem).

That holds for a coordinate of magnitude at least ``tiny * max(1, max|u|)`` over
its row, with ``tiny`` the smallest normal number of the work dtype (1.18e-38 in
float32, so 2.35e-38 in a row whose largest coordinate is 2). The exception is a
coordinate below that: it, or its ratio to the row's largest, is subnormal and is
flushed to 0 (measured in float32 on the CPU), so its gradient is exactly 0 and
``SphereConstraint`` writes it back as exactly 0. No gradient step brings it
back, and a long float32 fit can put many entries there.

What the formula implies, each reproduced by a test in
``test_square_root_simplex.py``:

- It is sign invariant and scale invariant: ``p(u) == p(-u) == p(c * u)``. The
  norm of ``u`` therefore does not change ``p``, only the size of a gradient
  step, which scales as ``1 / ||u||``. A caller keeps ``||u||`` at a fixed
  radius with a constraint applied after each optimizer step, and the radius
  is that weight's learning rate: under Adam, radius ``r`` with learning rate
  ``lr`` behaves as radius 2 with ``lr * 2 / r`` (up to Adam's epsilon), and
  under SGD as radius 2 with ``lr * 4 / r**2``.
- It is **not** a normalizer of logits. A score of -5 gets the same weight as a
  score of +5. Do not put it after a ``Dense`` layer and do not use it as the
  probability function of attention scores.

Three public names share one private core: the registered functions
``square_root_simplex`` and ``log_square_root_simplex`` and the layer
``SquareRootSimplex``. The computation runs in float32 or wider and the result
is cast back to the input's dtype. A non-floating input is promoted to
``keras.config.floatx()`` by the functions and to the compute dtype by the layer.

References:
    - Lazaro-Gredilla et al., 2026, the source of the ``p = u**2 / ||u||**2``
      parameterization with ``u`` held at a fixed norm.
"""

import keras
import numpy as np
from typing import Any, Dict, Optional, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .common import (
    as_floating,
    check_axis,
    dtype_name,
    validate_axis_arg,
    widened_dtype,
)
from dl_techniques.utils.dtype_policy import mask_sentinel
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


def _scaled_squares(
        x: Any,
        axis: int,
        logit_mask: Optional[Any]
) -> Tuple[Any, Optional[Any], str, str]:
    """Return the squared, max-scaled coordinates both public forms normalise.

    Each row is divided by the largest magnitude among its kept entries, so the
    largest square is exactly 1 and the row sum lies in ``[1, K]``: no overflow
    for large coordinates, no underflow of the whole row for small ones. A row
    whose kept entries are all zero (or below the smallest normal number of the
    work dtype) has no such scale and comes back as all-zero squares; the callers
    give it the uniform answer. A row that ``logit_mask`` empties has its
    ``keep`` set to all True, so it takes the same path over all ``K`` entries.

    :param x: Coordinates, any shape and rank.
    :type x: Any
    :param axis: Axis that holds one row of coordinates. Not range-checked.
    :type axis: int
    :param logit_mask: Boolean or 0/1 mask broadcastable to ``x``, or ``None``.
    :type logit_mask: Optional[Any]
    :return: ``(squares, keep, work_dtype, output_dtype)``. ``squares`` has the
        shape of ``x``, is in ``work_dtype`` and is exactly 0 at a dropped entry.
        ``keep`` is the boolean tensor of the entries that take part, of the
        shape of ``x``, or ``None`` when no ``logit_mask`` was given.
    :rtype: Tuple[Any, Optional[Any], str, str]
    """
    x = as_floating(x, keras.config.floatx())
    output_dtype = dtype_name(x.dtype)
    work_dtype = widened_dtype(output_dtype)
    u = keras.ops.cast(x, work_dtype)

    keep = None
    if logit_mask is not None:
        keep = keras.ops.broadcast_to(
            keras.ops.cast(logit_mask, "bool"), keras.ops.shape(u)
        )
        # A `where`, not a product: a dropped entry may hold inf or nan, and its
        # gradient must be exactly 0.
        u = keras.ops.where(keep, u, keras.ops.zeros_like(u))
        keep = keras.ops.logical_or(
            keep, keras.ops.logical_not(keras.ops.any(keep, axis=axis, keepdims=True))
        )

    peak = keras.ops.max(keras.ops.abs(u), axis=axis, keepdims=True)
    # DECISION plan-2026-12-16T123229-904e59a9/D-001
    # The row is divided by its max-abs BEFORE squaring, and that scale is under
    # `stop_gradient`. Do NOT square `u` directly: a row of 1e-30 squares to 0 in float32 and
    # would read as uniform, and a row of 1e30 squares to inf. Do NOT differentiate through
    # the scale: the map is scale invariant, so its true derivative in the scale is 0, and a
    # `max` in the backward pass only adds cancellation. A peak below `tiny` is left
    # unscaled, because `grad / peak` overflows there. See decisions.md D-001.
    smallest_normal = float(np.finfo(work_dtype).tiny)
    scale = keras.ops.stop_gradient(
        keras.ops.where(peak < smallest_normal, keras.ops.ones_like(peak), peak)
    )
    v = u / scale
    return v * v, keep, work_dtype, output_dtype

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.square_root_simplex")
def log_square_root_simplex(
        x: Any,
        axis: int = -1,
        logit_mask: Optional[Any] = None
) -> Any:
    """Return ``log(x**2 / sum(x**2))`` along ``axis``, finite for finite ``x``.

    Use this rather than ``log(square_root_simplex(x))`` wherever the
    probabilities are consumed in log space (an HMM recursion, a mixture
    log-likelihood, a cross-entropy). After the row is scaled so its largest
    magnitude is 1, the logarithm is taken of ``v**2 + tiny``, with ``tiny`` the
    smallest normal number of the work dtype. A coordinate of exactly 0 therefore
    has a log-probability of about -87.3 in float32 (-708 in float64) instead of
    ``-inf``, and the gradient there is 0.

    For a nonzero coordinate ``u_k`` that is small next to the largest of its row,
    the gradient of its log-probability holds as large and finite: about
    ``2 / u_k`` down to ``sqrt(tiny)`` of the largest (1.1e-19 in float32), and
    below that it shrinks in proportion to ``u_k``. The exception is a coordinate
    below ``tiny * max(1, max|u|)`` (2.35e-38 in float32 for a largest coordinate
    of 2, measured on the CPU): it is read as 0 and its gradient is exactly 0.

    The argument is the coordinates of a free weight, not logits; see the module
    docstring.

    Edge rows: a row whose kept entries are all 0 is uniform over the kept
    entries (``-log(kept)``), with zero gradient, and no gradient step leaves
    that state. A row emptied by ``logit_mask`` is uniform over all ``K``
    entries (``-log K``), as with ``softmax``. A non-finite kept coordinate
    makes its row ``nan``.

    Takes a tensor and returns a tensor. It does not validate ``axis``. A
    non-floating input is promoted to ``keras.config.floatx()``; a complex or
    string input is refused. Use :class:`SquareRootSimplex` for the validated
    probability form.

    :param x: Coordinates, any shape and rank.
    :type x: Any
    :param axis: Axis to normalise along. Defaults to ``-1``. Not range-checked.
    :type axis: int
    :param logit_mask: Optional boolean or 0/1 mask broadcastable to ``x``,
        ``True`` / 1 for a kept position. A dropped position gets
        ``mask_sentinel`` of the result dtype and a zero gradient.
    :type logit_mask: Optional[Any]
    :return: Log-probabilities, same shape as ``x``; the dtype of ``x``, or
        ``keras.config.floatx()`` when ``x`` is not floating.
    :rtype: Any
    :raises ActivationArgumentTypeError: If ``x`` is complex, a string or bytes.
    """
    squares, keep, work_dtype, output_dtype = _scaled_squares(x, axis, logit_mask)
    # DECISION plan-2026-12-16T123229-904e59a9/D-001
    # The floor is ADDED inside the log. Do NOT write `log(maximum(squares, tiny))`: below
    # the floor that has a gradient of exactly 0, so a small coordinate could never grow
    # back, which is the property this map exists for. Do NOT write `log(squares)`: a zero
    # coordinate is -inf with a nan gradient. See decisions.md D-001.
    scores = keras.ops.log(squares + float(np.finfo(work_dtype).tiny))
    if keep is None:
        return keras.ops.cast(keras.ops.log_softmax(scores, axis=axis), output_dtype)

    # The sentinel is built only on this branch: a float64 trace without a mask must hold
    # no float32-valued constant.
    log_p = keras.ops.log_softmax(
        keras.ops.where(keep, scores, mask_sentinel(work_dtype)), axis=axis
    )
    # The sentinel of the RESULT dtype, applied after the cast: the float32 one is -inf
    # in float16.
    log_p = keras.ops.cast(log_p, output_dtype)
    return keras.ops.where(keep, log_p, mask_sentinel(output_dtype))

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.square_root_simplex")
def square_root_simplex(
        x: Any,
        axis: int = -1,
        logit_mask: Optional[Any] = None
) -> Any:
    """Return the probabilities ``x**2 / sum(x**2)`` along ``axis``.

    Outputs are non-negative and sum to 1 along ``axis`` (to the resolution of
    the result dtype). A coordinate of exactly 0 gets probability exactly 0, and
    so does one whose square underflows next to the largest of its row (below
    about 1e-19 of it in float32). Use :func:`log_square_root_simplex` where the
    small end matters.

    The argument is the coordinates of a free weight, not logits: the map is
    sign and scale invariant. See the module docstring.

    Edge rows: a row whose kept entries are all 0 is uniform over the kept
    entries, with zero gradient, and no gradient step leaves that state. A row
    emptied by ``logit_mask`` is uniform over all ``K`` entries (``1 / K``, as
    with ``softmax`` and ``harmax``; ``scalable_softmax`` returns zeros for it).
    A non-finite kept coordinate makes its row ``nan``.

    Takes a tensor and returns a tensor. It does not validate ``axis``. A
    non-floating input is promoted to ``keras.config.floatx()``; a complex or
    string input is refused. Use :class:`SquareRootSimplex` for the validated
    form.

    :param x: Coordinates, any shape and rank.
    :type x: Any
    :param axis: Axis to normalise along. Defaults to ``-1``. Not range-checked.
    :type axis: int
    :param logit_mask: Optional boolean or 0/1 mask broadcastable to ``x``,
        ``True`` / 1 for a kept position. A dropped position gets probability
        exactly 0 and a zero gradient.
    :type logit_mask: Optional[Any]
    :return: Probabilities, same shape as ``x``; the dtype of ``x``, or
        ``keras.config.floatx()`` when ``x`` is not floating.
    :rtype: Any
    :raises ActivationArgumentTypeError: If ``x`` is complex, a string or bytes.
    """
    squares, keep, work_dtype, output_dtype = _scaled_squares(x, axis, logit_mask)
    total = keras.ops.sum(squares, axis=axis, keepdims=True)
    # `total` is in [1, K] for every live row and exactly 0 for a dead one. A nan total
    # compares unequal to 0, so a non-finite row stays nan instead of reading as uniform.
    dead = total == 0
    if keep is None:
        members = keras.ops.ones_like(squares)
    else:
        members = keras.ops.cast(keep, work_dtype)
    uniform = members / keras.ops.sum(members, axis=axis, keepdims=True)
    p = keras.ops.where(
        dead,
        uniform,
        squares / keras.ops.where(dead, keras.ops.ones_like(total), total),
    )
    return keras.ops.cast(p, output_dtype)

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.square_root_simplex")
class SquareRootSimplex(keras.layers.Layer):
    """Read a probability distribution off square-root coordinates along one axis.

    A stateless wrapper over :func:`square_root_simplex`:
    ``p_k = u_k**2 / sum_j u_j**2``. Outputs are non-negative and sum to 1 along
    ``axis``. The output has the input's shape and the layer's COMPUTE dtype:
    Keras autocasts a floating input to the compute dtype before ``call``
    (``SquareRootSimplex(dtype="float64")`` returns float64), and a non-floating
    input is promoted to the compute dtype. The layer owns no weights.

    **What the input is.** The coordinates of a free categorical weight, not
    logits. The map is sign invariant and scale invariant, so a large negative
    entry gets a large probability. Never place this layer after a ``Dense``
    layer and never use it to normalise attention scores (the attention layers
    refuse ``probability_type="square_root_simplex"``).

    **How to train the coordinates.** Hold each row of the weight at a fixed
    norm (a constraint applied after the optimizer step) and pick that radius as
    the weight's learning rate: under Adam, radius ``r`` with learning rate
    ``lr`` behaves as radius 2 with ``lr * 2 / r``, up to Adam's epsilon. Under
    SGD the factor is ``4 / r**2``, and at radius 2 one step moves ``p`` by
    ``-lr * (Diag(p) - p p^T) g`` to first order. Under a mixed precision policy
    create the weight with ``autocast=False``: coordinates of small
    probabilities do not survive float16.

    Architecture:

    .. code-block:: text

        u  coordinates  [..., K]
                      ▼
        ┌───────────────────────────┐
        │ cast to work dtype        │  float32 or wider
        │ logit_mask: dropped -> 0  │  (optional)
        └─────────────┬─────────────┘
                      ▼  [..., K]
        ┌───────────────────────────┐
        │ v = u / stop_grad(max|u|) │  exact: the map is scale invariant
        └─────────────┬─────────────┘
                      ▼  [..., K]
        ┌───────────────────────────┐
        │ p = v^2 / sum(v^2)        │  uniform where sum(v^2) == 0
        └─────────────┬─────────────┘
                      ▼  [..., K]
        ┌───────────────────────────┐
        │ cast back to input dtype  │
        └─────────────┬─────────────┘
                      ▼
        p  [..., K]   sums to 1 along axis

    ``K`` is the size of ``axis``.

    Masking: ``supports_masking`` is ``True``. An implicit Keras mask
    (``Embedding(mask_zero=True)``) is carried to the output unchanged and never
    applied. The per-position mask is the explicit argument ``logit_mask`` of
    :meth:`call`: a dropped entry gets probability exactly 0 and a zero gradient.
    A row emptied by ``logit_mask`` is uniform (``1 / K``, as with ``softmax``
    and ``harmax``; ``scalable_softmax`` returns zeros for it). A row whose kept
    entries are all 0 is uniform over the kept entries and has a zero gradient:
    it is a dead state, so never initialise the coordinates with zeros.

    :param axis: Axis to normalise along. Defaults to -1. Any integer,
        including a NumPy integer (stored as a Python ``int``). The valid
        range, ``[-ndim, ndim - 1]``, depends on the rank of the tensor the
        layer is called on, so it can only be checked at call time.
        ``__init__`` checks the type; ``call`` and ``compute_output_shape``
        check the range through the same ``common.check_axis``.
    :type axis: int
    :param kwargs: Additional keyword arguments passed to the Layer base
        class.

    :raises ActivationArgumentTypeError: If ``axis`` is not an integer (a
        ``bool`` included). It is both a ``ValueError`` and a ``TypeError``.
        Raised from ``__init__``.

    Input shape:
        Arbitrary, rank 1 or higher. ``axis`` must address one of its
        dimensions.

    Output shape:
        Same as the input shape.
    """

    def __init__(
            self,
            axis: int = -1,
            **kwargs: Any
    ) -> None:
        """Validate the type of ``axis`` and store it.

        :param axis: Axis to normalise along.
        :type axis: int
        :param kwargs: Additional keyword arguments for the Layer base class.
        :raises ActivationArgumentTypeError: If ``axis`` is not an integer, or
            is a bool. The range of ``axis`` depends on the input rank and is
            therefore validated in :meth:`call`, not here.
        """
        super().__init__(**kwargs)
        self.axis = validate_axis_arg("axis", axis)
        # The Keras mask is carried, never applied; the per-position mask is
        # `logit_mask`, and `call` has no parameter named `mask`.
        self.supports_masking = True

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None,
            logit_mask: Optional[keras.KerasTensor] = None
    ) -> keras.KerasTensor:
        """Return the probabilities of the coordinates ``inputs`` along ``axis``.

        :param inputs: Coordinates, any shape and rank.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :param logit_mask: Optional boolean (or 0/1) mask broadcastable to
            ``inputs``, ``True`` / 1 for a kept position. A dropped position ends
            at exactly 0; a row that drops everything is uniform. Not the Keras
            mask: an implicit mask attached to ``inputs`` is carried to the
            output and never read here.
        :type logit_mask: Optional[keras.KerasTensor]
        :return: Non-negative tensor of the same shape as ``inputs`` and the
            layer's compute dtype, summing to 1 along ``axis``.
        :rtype: keras.KerasTensor
        :raises ActivationArgumentError: If ``axis`` is out of range for the
            rank of ``inputs``, i.e. outside ``[-ndim, ndim - 1]`` (a
            ``ValueError``).
        """
        inputs = as_floating(inputs, self.compute_dtype)
        axis = check_axis(self.axis, inputs.shape)
        return square_root_simplex(inputs, axis, logit_mask=logit_mask)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the input shape unchanged, after the same axis check.

        Reads only ``self.axis``, so it answers correctly on an unbuilt layer.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple, identical to the input.
        :rtype: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` is out of range for
            ``input_shape``'s rank (a ``ValueError``). The range is the one
            :meth:`call` enforces, because both call ``common.check_axis``.
        """
        check_axis(self.axis, input_shape)
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the layer configuration for serialization.

        :return: Dictionary containing the layer configuration.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "axis": self.axis,
        })
        return config

# ---------------------------------------------------------------------
