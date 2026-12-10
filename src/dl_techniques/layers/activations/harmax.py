"""HarMax: harmonic-max normalization of distances onto the probability simplex.

Baek, Liu, Tyagi, Tegmark. "Harmonic Loss Trains Interpretable AI Models",
TMLR 2025.

Softmax gives every logit a non-zero share via ``exp(z)``. HarMax instead
takes non-negative **distances** ``d`` and normalizes inverse powers::

    HarMax(d)_i = d_i^-n / sum_j d_j^-n == softmax(-n * log d)_i

so harmonic loss is sparse categorical crossentropy on logits ``-n * log d``.
The ``logits`` form (see :class:`HarmonicDense` with
``output_mode="logits"``) is the numerically stable training path; this layer
normalizes the ``distances`` form. It is a ``Softmax`` analog, not a drop-in
one: it takes the per-position ``logit_mask`` of ``keras.layers.Softmax`` but
only an integer ``axis`` (no tuple).

The computation runs as ``softmax(-n * log(clip(d, floor, finfo.max)))`` along
``axis`` in float32 or wider. Outputs are non-negative, sum to 1 along
``axis`` (to float16 resolution in float16) and have the input's shape and,
for a floating input, its dtype. The layer owns no weights.

What the formula implies, each reproduced by a test in ``test_harmax.py``:

- The ratio of two outputs is ``(d_j / d_i) ** n``, so ``n`` sets how fast a
  small distance takes over: ``n = 1`` is very flat when many distances are
  of similar size, and a larger ``n`` approaches ``argmin``.
- It is scale invariant: ``HarMax(c * d) == HarMax(d)`` for ``c > 0``, broken
  only where the floor clips.
- For squared distances pass ``d ** 2`` with ``n / 2`` rather than taking a
  ``sqrt`` upstream: the result is identical and the square root's infinite
  gradient at zero never appears.
- A NaN input makes its whole row NaN. A negative input clips to the floor,
  so it wins with probability about 1 and its gradient is exactly zero: it
  can never be corrected, which is why the contract is ``d >= 0``.

References:
    - Baek et al., 2025. "Harmonic Loss Trains Interpretable AI Models".
"""

import keras
from typing import Any, Dict, Optional, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

import numpy as np

from .common import (
    as_floating,
    check_axis,
    dtype_name,
    require_finite,
    validate_axis_arg,
    widened_dtype,
)
from dl_techniques.utils.dtype_policy import mask_sentinel, stability_floor
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.harmax")
class HarMax(keras.layers.Layer):
    """Normalize non-negative distances into probabilities via inverse powers.

    Computes ``softmax(-n * log(clip(d, floor, finfo.max)))`` along ``axis``.
    Smaller distances receive larger probabilities; ``n`` controls the
    sharpness (larger ``n`` is closer to argmin). The output has the input's
    shape and, for a floating input, the layer's compute dtype (Keras
    autocasts a floating input first, so a float64 array through a default
    layer comes back float32; ``HarMax(dtype="float64")`` returns float64); an
    integer input is cast to the compute dtype. The layer owns no weights.

    **Architecture Overview:**

    .. code-block:: text

        d  distances  [..., K]   `axis` selects the K dimension
                      ▼
        ┌───────────────────────────┐
        │ clip to [floor, finfo.max]│
        └─────────────┬─────────────┘
                      ▼  [..., K]
        ┌───────────────────────────┐
        │ logits = -n * log(d)      │
        └─────────────┬─────────────┘
                      ▼  [..., K]
        ┌───────────────────────────┐
        │ logit_mask: dropped ->    │  (optional)
        │   mask_sentinel(dtype)    │
        │ softmax(logits, axis)     │
        └─────────────┬─────────────┘
                      ▼
        p  [..., K]   sums to 1 along axis

    ``K`` is the size of ``axis``. Negative inputs are not rejected; they
    clip to the floor like exact zeros do, because the contract is distances
    (``>= 0``) and the clip is the documented out-of-contract behavior rather
    than a branch.

    The floor is ``max(epsilon, finfo(work_dtype).tiny)`` where ``work_dtype``
    is float32 for float16, bfloat16 and float32 and float64 for float64. It is
    computed at call time, so an ``epsilon`` that rounds to zero in the working
    dtype (``1e-46`` in float32) is lifted to the smallest normal number and
    ``log`` never sees zero. The ceiling ``finfo(work_dtype).max`` keeps an
    ``inf`` distance (a float16 squared distance overflows at 65504) at a
    finite logit: a row of ``inf`` is uniform and a single ``inf`` entry gets
    probability about 0.

    Masking: ``supports_masking`` is ``True``. An implicit Keras mask
    (``Embedding(mask_zero=True)``) is carried to the output unchanged and
    never applied. The per-position mask is the explicit argument
    ``logit_mask`` of :meth:`call`, with the semantics of
    ``keras.layers.Softmax(mask=...)``: a dropped entry gets
    ``mask_sentinel(work_dtype)`` as its logit, so it ends at exactly 0 and a
    row emptied by ``logit_mask`` is uniform (``1 / K``, as with ``softmax``;
    ``scalable_softmax`` returns zeros for it, measured in D-040).

    :param n: Harmonic exponent. Must be positive and finite. Defaults to 1.0.
    :type n: float
    :param epsilon: Requested floor for distances before the logarithm. Must
        be positive and finite. Defaults to 1e-8.
    :type epsilon: float
    :param axis: Axis to normalize along. Defaults to -1. Any integer,
        including a NumPy integer (stored as a Python ``int``). The valid
        range, ``[-ndim, ndim - 1]``, depends on the rank of the tensor the
        layer is called on, so it can only be checked at call time.
        ``__init__`` checks the type; ``call`` and ``compute_output_shape``
        check the range through the same ``common.check_axis``.
    :type axis: int
    :param kwargs: Additional keyword arguments passed to the Layer base
        class.

    :raises ValueError: If ``n`` or ``epsilon`` is not positive and finite.
        Raised from ``__init__``.
    :raises ActivationArgumentTypeError: If ``axis`` is not an integer (a
        ``bool`` included); both a ``ValueError`` and a ``TypeError``.
    """

    def __init__(
            self,
            n: float = 1.0,
            epsilon: float = 1e-8,
            axis: int = -1,
            **kwargs: Any
    ) -> None:
        """Validate the scalars and store the configuration.

        No weight is created here; the layer is stateless.

        :param n: Harmonic exponent. Must be positive. Defaults to 1.0.
        :type n: float
        :param epsilon: Requested floor for distances. Must be positive.
            Defaults to 1e-8.
        :type epsilon: float
        :param axis: Axis to normalize along. Defaults to -1.
        :type axis: int
        :param kwargs: Additional keyword arguments for the Layer base class.
        :raises ValueError: If ``n`` or ``epsilon`` is not positive and finite,
            or if ``axis`` is not an integer or is a bool. The RANGE of ``axis``
            depends on the input rank and is therefore validated in
            :meth:`call`, not here.
        """
        super().__init__(**kwargs)
        self.n = require_finite("n", n, positive=True)
        self.epsilon = require_finite("epsilon", epsilon, positive=True)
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
        """Normalize distances into probabilities along ``axis``.

        :param inputs: Distances, any shape and rank. Values below the floor
            (including negatives) clip to it, values above ``finfo.max`` clip
            to that. An integer input is cast to the compute dtype.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :param logit_mask: Optional boolean (or 0/1) mask broadcastable to
            ``inputs``, ``True`` / 1 for a kept position. A dropped position
            gets ``mask_sentinel`` as its logit and ends at exactly 0; a row
            that drops everything is uniform, as in ``keras.layers.Softmax``.
            Not the Keras mask: an implicit mask attached to ``inputs`` is
            carried to the output and never read here.
        :type logit_mask: Optional[keras.KerasTensor]
        :return: Non-negative tensor of the same shape as ``inputs``,
            summing to 1 along ``axis``.
        :rtype: keras.KerasTensor
        :raises ActivationArgumentError: If ``axis`` is out of range for the
            rank of ``inputs``, i.e. outside ``[-ndim, ndim - 1]`` (a
            ``ValueError``).
        """
        axis = check_axis(self.axis, inputs.shape)

        # An integer input is not autocast by Keras; without this the final cast
        # truncated every probability to 0. `as_floating` also refuses a complex or
        # string input (a bare cast kept the real part of ``1+5j`` and said nothing).
        inputs = as_floating(inputs, self.compute_dtype)
        output_dtype = dtype_name(inputs.dtype)
        # float16 / bfloat16 run in float32: the default epsilon (1e-8) is below
        # the smallest float16 subnormal, so it rounds to 0.0 there, log(0) is
        # -inf and the softmax of +inf is NaN (measured under mixed_float16: an
        # all-NaN row for distances [0, 1, 2]).
        work_dtype = widened_dtype(output_dtype)
        # DECISION plan-2026-12-09T143156-1f87a838/D-031
        # Floor at call time in the WORKING dtype and clip at the top, then cast an integer
        # input. Do NOT go back to `maximum(x, self.epsilon)`: `epsilon=1e-46` rounds to 0 in
        # float32 (log(0) -> NaN row), an all-`inf` row was NaN (nothing guarded the top), and
        # an int32 `[1, 2, 4]` came back `[0, 0, 0]` from the final cast. D-031.
        # The same failure survives in float32 for an `epsilon` below its tiny
        # (1e-46 -> NaN), so the floor is the requested one only where it is
        # representable. The ceiling guards the other end: `log(inf)` is `inf`,
        # and the softmax of a row of `-inf` logits is NaN.
        floor = stability_floor(work_dtype, self.epsilon)
        ceiling = float(np.finfo(work_dtype).max)

        x = keras.ops.cast(inputs, work_dtype)
        logits = -self.n * keras.ops.log(keras.ops.clip(x, floor, ceiling))
        if logit_mask is not None:
            logits = keras.ops.where(
                keras.ops.cast(logit_mask, "bool"), logits, mask_sentinel(work_dtype)
            )
        return keras.ops.cast(keras.ops.softmax(logits, axis=axis), output_dtype)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the input shape unchanged, after the same axis check.

        :param input_shape: Shape tuple of input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple, identical to input.
        :rtype: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``axis`` is out of range for
            ``input_shape``'s rank (a ``ValueError``). The range is the same one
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
            "n": self.n,
            "epsilon": self.epsilon,
            "axis": self.axis,
        })
        return config

# ---------------------------------------------------------------------
