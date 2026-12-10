"""
Sigsoftmax: softmax with a sigmoid factor added to the numerator.

The problem it solves is the softmax bottleneck. A classifier or language
model computes its logits as ``z = W h(x)``, an affine map of a
``d``-dimensional context vector. Softmax normalises ``exp(z)``, and
``log(exp(z))`` is just ``z``, so the log-probabilities it can produce all
lie in a vector space of dimension at most ``d + 1``. When the true
log-probability matrix has higher rank, no amount of training closes the gap;
the output layer is the ceiling. Widening ``d`` is the usual remedy and costs
parameters in the largest matrix in the model.

``sigsoftmax`` and ``log_sigsoftmax`` normalise ``exp(z) * sigmoid(z)``
instead. Its logarithm is ``2z - softplus(z)``, which is not linear in ``z``,
so the reachable log-probabilities leave that subspace. The paper also shows
the range of softmax is a subset of sigsoftmax's when the all-ones vector
lies in the input space, so nothing representable is lost, and no parameters
are added.

The computation runs entirely in log space:

    log_sigsoftmax(z) = log_softmax(w),  where w = z + log_sigmoid(z)

``sigsoftmax`` is ``softmax(w)`` and the ``SigSoftmax`` layer wraps it. Both
normalise ``w``, not ``z``: ``log_softmax`` and ``softmax`` subtract the row
maximum of ``w`` first, so a large common offset in the logits costs no digits
(the earlier ``w - logsumexp(w)`` lost them: at an offset of 1e6 the float32
log-probabilities were off by 3e-2, they now agree with a float64 reference to
1e-6). The reduction widens float16 and bfloat16 to float32 and casts back,
which keeps a float16 row of large logits off ``nan``; see
:func:`log_sigsoftmax` for the range limits. A non-floating input is promoted
to ``keras.config.floatx()`` by the functions and to the compute dtype by the layer.

The function is not shift invariant, unlike softmax, because the sigmoid is
not. For ``z = [1, 2, 3]``, ``sigsoftmax(z + 20)`` is ``softmax(z)`` (the
sigmoid saturates to 1) and ``sigsoftmax(z - 20)`` is ``softmax(2 * z)`` (the
sigmoid is ``exp(z)``), so the effective temperature depends on where the
logits sit.

Use ``log_sigsoftmax`` directly in a cross-entropy loss. There is no loss class
for it; the one line is::

    log_p = log_sigsoftmax(logits)
    loss = -keras.ops.mean(keras.ops.sum(keras.ops.one_hot(labels, classes) * log_p, axis=-1))

which is finite where ``log(sigsoftmax(logits))`` is ``-inf`` for an underflowed
probability (reproduced by
``test_the_documented_cross_entropy_usage_matches_the_log_of_the_probabilities``).

References:
    - Kanai et al., 2018. Sigsoftmax: Reanalysis of the Softmax Bottleneck.
      (https://arxiv.org/abs/1805.10829)
"""

import keras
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
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


def _sigsoftmax_logits_widened(
        inputs: Any
) -> Tuple[Any, str]:
    """Compute ``w = z + log_sigmoid(z)`` in a dtype at least as wide as the input's.

    Returns ``w`` still in the widened dtype together with the dtype the caller
    should cast back to. A non-floating input is promoted to
    ``keras.config.floatx()`` first.

    :param inputs: Logits, any shape and rank.
    :type inputs: Any
    :return: ``w`` in the reduction dtype, and the dtype name of the result.
    :rtype: Tuple[Any, str]
    """
    inputs = as_floating(inputs, keras.config.floatx())
    output_dtype = dtype_name(inputs.dtype)
    z = keras.ops.cast(inputs, widened_dtype(output_dtype))

    # DECISION plan-2026-09-03T085145-3384c4dc/D-008: the widen above is not a precision tweak.
    # Deleting it returns nan on a float16 row past |z| ~ 32752, since w = 2z. See decisions.md.
    # SUPERSEDED 2026-12-09 (plan-2026-12-09T143156-1f87a838/D-031) for the IDIOM and one
    # claim: `common.widened_dtype` does the widening (a torch dtype string no longer skips
    # it), and the overflow is one-sided: w = 2z only for a NEGATIVE z (log_sigmoid(z) ~ z),
    # while for a positive z w ~ z, so `[3e38, 0]` is finite and only the negative side has
    # the 1.7e38 limit. The widening itself stays.

    # DECISION plan-2026-09-03T085145-3384c4dc/D-001: log space, not sparsemax's max shift.
    # sigmoid(z) does not shift with the max, so an all-negative row is 0/0 = NaN. See decisions.md.
    # NOTE 2026-12-09 (D-031): the max shift is applied to `w`, never to `z`, by the callers'
    # `log_softmax(w)` / `softmax(w)`; that is consistent with this anchor (the sigmoid still
    # sees the unshifted `z`) and removes the `w - logsumexp(w)` cancellation.
    # DECISION plan-2026-12-09T143156-1f87a838/D-031
    # The callers normalise `w` with `keras.ops.log_softmax(w)` / `keras.ops.softmax(w)`, which
    # subtract max(w) first. Do NOT go back to `w - logsumexp(w)`: that cancels `log K` into
    # large `w` and was off by 3.1e-2 at an offset of 1e6 (`[-1e9]*3` came back `[1, 1, 1]`).
    # Do NOT shift `z`: the sigmoid is not shift invariant. D-031.
    w = z + keras.ops.log_sigmoid(z)
    return w, output_dtype

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.activations.sigsoftmax")
def log_sigsoftmax(
        x: Any,
        axis: int = -1
) -> Any:
    """Return the log-probabilities of sigsoftmax along ``axis``.

    Use this rather than ``log(sigsoftmax(x))`` in a cross-entropy loss: the
    logarithm of an underflowed probability is ``-inf``, while this stays
    finite over the range described below.

    The range limits are one-sided and are not the same in every dtype.

    The overflow is on the NEGATIVE side only. For a negative ``z``,
    ``log_sigmoid(z)`` is about ``z``, so ``w`` is about ``2z`` and passes the
    dtype's maximum once ``z`` passes half of it, 1.7e38 in float32; one lane
    past it saturates to ``-inf``, the correct limit while another lane is in
    range, and a row whose entries ALL pass it returns ``nan``. For a positive
    ``z``, ``w`` is about ``z``: ``[3e38, 0]`` gives ``[0, -3e38]``, finite.

    In float16 and bfloat16 the reduction is widened to float32, so ``w``
    never overflows for a finite input. What saturates is the cast back: an
    output entry is about ``2 * (z_i - max z)`` for the lanes below the row
    maximum, so the limit falls on the row's SPREAD, not on ``|z|``, and only
    for a lane whose ``z`` is negative (slope 2): ``[0, 40000]`` gives
    ``[-40000, 0]``, finite, while ``[-30000, 30000]`` loses its far lane to
    ``-inf``. A row of large but close logits, such as ``[-40000, -35000,
    -33000]``, comes back finite. An infinite input is not covered: ``[inf, 1]``
    and ``[-inf, -inf]`` return ``nan``.

    Takes a tensor and returns a tensor. It does not validate ``axis``: an
    out-of-range ``axis`` surfaces as the backend's own reduction error, and a
    Python list has no ``dtype``. A non-floating input is promoted to
    ``keras.config.floatx()`` and the result has that dtype. Use
    :class:`SigSoftmax` for the validated form.

    :param x: Logits, any shape and rank.
    :type x: Any
    :param axis: Axis to normalise along. Defaults to ``-1``. Not range-checked.
    :type axis: int
    :return: Log-probabilities, same shape as ``x``; the dtype of ``x``, or
        ``keras.config.floatx()`` when ``x`` is not floating.
    :rtype: Any
    """
    w, output_dtype = _sigsoftmax_logits_widened(x)
    return keras.ops.cast(keras.ops.log_softmax(w, axis=axis), output_dtype)

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.activations.sigsoftmax")
def sigsoftmax(
        x: Any,
        axis: int = -1
) -> Any:
    """Return the sigsoftmax probabilities along ``axis``.

    Outputs are non-negative and sum to 1 along ``axis``. Values below the
    dtype's smallest subnormal round to zero, and whether that happens is a
    property of the device: ``exp(-100)`` in float32 is 3.8e-44 on some
    backends and exactly 0.0 on others. Use :func:`log_sigsoftmax` where the
    small end matters.

    Takes a tensor and returns a tensor. It does not validate ``axis``; see
    :func:`log_sigsoftmax`, which also states the dtype and range rules. Use
    :class:`SigSoftmax` for the validated form.

    :param x: Logits, any shape and rank.
    :type x: Any
    :param axis: Axis to normalise along. Defaults to ``-1``. Not range-checked.
    :type axis: int
    :return: Probabilities, same shape as ``x``; the dtype of ``x``, or
        ``keras.config.floatx()`` when ``x`` is not floating.
    :rtype: Any
    """
    w, output_dtype = _sigsoftmax_logits_widened(x)
    return keras.ops.cast(keras.ops.softmax(w, axis=axis), output_dtype)

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.sigsoftmax")
class SigSoftmax(keras.layers.Layer):
    """Normalise ``exp(z) * sigmoid(z)`` along one axis.

    A stateless wrapper over :func:`sigsoftmax`. Outputs are non-negative and
    sum to 1 along ``axis``. The output has the input's shape and the layer's
    COMPUTE dtype: Keras autocasts a floating input to the compute dtype
    before ``call``, so a float64 array through a default layer comes back
    float32 (``SigSoftmax(dtype="float64")`` returns float64); a non-floating
    input is promoted to the compute dtype too (the functions promote to
    ``keras.config.floatx()``, which is the same under the default policy). The layer owns no
    weights. The sigmoid factor makes the logarithm of the
    output non-linear in ``z``, which is what separates it from softmax.

    Architecture:

    .. code-block:: text

        z  logits  [..., K]
                      ▼
        ┌───────────────────────────┐
        │ cast to reduction dtype   │  dtype island
        └─────────────┬─────────────┘
                      ▼  [..., K]
        ┌───────────────────────────┐
        │ w = z + log_sigmoid(z)    │
        └─────────────┬─────────────┘
                      ▼  [..., K]
        ┌───────────────────────────┐
        │ softmax(w, axis)          │  shifts by max(w) first
        └─────────────┬─────────────┘
                      ▼  [..., K]
        ┌───────────────────────────┐
        │ cast back to input dtype  │  dtype island
        └─────────────┬─────────────┘
                      ▼
        p  [..., K]   sums to 1 along axis

    ``K`` is the size of ``axis``. The two dtype-island stages are a pair:
    float16 and bfloat16 widen to float32 for the reduction, float32 and
    float64 pass through unchanged, and the cast back restores the input
    dtype.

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

    ``supports_masking`` is ``True``, matching ``keras.layers.Softmax`` and
    :class:`Sparsemax`: an implicit Keras mask (``Embedding(mask_zero=True)``)
    is a ``(batch, time)`` mask over timesteps and is carried to the output
    unchanged, never applied. The layer has no ``logit_mask``; applying a
    per-logit mask is the caller's job, before the layer.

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
        # A bool is never a meaningful axis (`SigSoftmax(axis=True)` would act as
        # `axis=1`); `validate_axis_arg` rejects it and accepts a NumPy integer.
        self.axis = validate_axis_arg("axis", axis)
        self.supports_masking = True

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Return the sigsoftmax probabilities of ``inputs`` along ``axis``.

        :param inputs: Logits, any shape and rank.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Non-negative tensor of the same shape as ``inputs`` and the
            layer's compute dtype, summing to 1 along ``axis``.
        :rtype: keras.KerasTensor
        :raises ActivationArgumentError: If ``axis`` is out of range for the
            rank of ``inputs``, i.e. outside ``[-ndim, ndim - 1]`` (a
            ``ValueError``).
        """
        # A non-floating input is promoted to the compute dtype (D-040): Keras autocasts a
        # floating input only, and the arithmetic below needs a float.
        inputs = as_floating(inputs, self.compute_dtype)
        axis = check_axis(self.axis, inputs.shape)
        return sigsoftmax(inputs, axis)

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
