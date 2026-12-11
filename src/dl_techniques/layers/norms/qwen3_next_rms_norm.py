"""Qwen3NextRMSNorm: RMS normalization with a ``(1 + scale)`` gain that starts at zero.

This is the RMSNorm Qwen3-Next uses for its decoder-layer norms, its final norm and
its attention ``q_norm`` / ``k_norm``. It is the "zero-centered" norm of the Qwen3-Next
model card [1]: the word refers to the GAIN, which is stored as an offset from 1 and
initialized to zeros. The activations are not centered; no mean is subtracted.

Computation
-----------

For an input ``x`` reduced over ``axis``::

    rms = sqrt(mean(x ** 2) + epsilon)
    output = (x / rms) * (1 + scale)        # scale initialized to zeros

The Hugging Face transformers source [2], fetched for
``plan-2026-12-11T133644-321957aa`` (``scratch_step3/qwen_source.txt``), defines
``class Qwen3NextRMSNorm(GemmaRMSNorm)`` with ``weight = zeros(hidden_size)`` and::

    output = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    output = output * (1.0 + self.weight.float())
    return output.type_as(x)

This layer computes the same in ``statistics_dtype(input_dtype)`` (float32 for float16
and float32 inputs, float64 under a float64 policy), forms ``1 + scale`` in that dtype,
and casts the product back to the input dtype, the ``(x * w).to(dtype)`` order of the
source. Gemma's ``GemmaRMSNorm`` is the same function.

At initialization the output equals ``RMSNorm(use_scale=False)`` bit for bit
(``x * 1.0``; ``test_qwen3_next_rms_norm.py::
test_the_scale_starts_at_zero_and_the_output_equals_plain_rms_without_scale_bit_for_bit``).
The two differ once the weight moves: weight decay pulls this gain
towards 1 and ``RMSNorm``'s towards 0, and a Qwen3-Next or Gemma checkpoint's norm
weights load here as stored, whereas ``RMSNorm`` would need ``1 + weight``.

It is not ``MeanCenteredRMSNorm``, which subtracts the activation mean and keeps an
ordinary gain initialized to ones; on an input with mean 3 the two differ by more
than 1 at initialization (``test_it_is_not_the_mean_centered_layer``).

References
----------

[1] Qwen Team. Qwen3-Next-80B-A3B-Instruct model card, "Stability Optimizations".
    https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
[2] Hugging Face transformers, ``Qwen3NextRMSNorm`` and ``GemmaRMSNorm``.
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modular_qwen3_next.py
    and .../models/gemma/modeling_gemma.py
[3] Zhang, B., & Sennrich, R. (2019). "Root Mean Square Layer Normalization."
    Advances in Neural Information Processing Systems, 32.
    https://arxiv.org/abs/1910.07467
"""

import keras
from typing import Any, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import AxisSpec
from dl_techniques.layers.norms.rms_norm import _RMSNormBase

# ---------------------------------------------------------------------


# DECISION plan-2026-12-11T133644-321957aa/D-004
# A sibling of RMSNorm over _RMSNormBase with _UNIT_OFFSET set, NOT a subclass of
# RMSNorm (rms_variants callbacks route on isinstance order) and NOT a standalone
# copy of the base (every axis or validation fix would have to land twice).
@register_dl_technique("dl_techniques.layers.norms.qwen3_next_rms_norm")
class Qwen3NextRMSNorm(_RMSNormBase):
    """RMS normalization with a ``(1 + scale)`` gain, ``scale`` initialized to zeros.

    Computes ``rms = sqrt(mean(x ** 2) + epsilon)`` over ``axis`` and returns
    ``(x / rms) * (1 + scale)``. No mean is subtracted. ``scale`` is a trainable
    weight when ``use_scale=True``, stored as the offset from 1, so at
    initialization the output equals ``RMSNorm(use_scale=False)`` bit for bit. The
    output has the same shape and dtype as the input. The module docstring quotes
    the Hugging Face source this matches.

    Statistics and the ``1 + scale`` gain run in ``statistics_dtype(input_dtype)``:
    float32 at minimum, float64 under a float64 policy. The result is cast back to
    the input dtype before it is returned.

    ``supports_masking`` holds only while every normalized axis is the feature
    axis, as for ``RMSNorm``; ``_FeatureAxisMaskingMixin`` in ``_masking.py``
    decides it.

    :param axis: Axis or axes reduced by the RMS statistic. The default -1 reduces
        the last dimension, which is the Hugging Face layer's only axis. Tuples,
        non-trailing axes and the non-ascending carve-out behave exactly as on
        ``RMSNorm``; its ``axis`` parameter documents them.
    :type axis: Union[int, Tuple[int, ...]]
    :param epsilon: Constant added inside the square root. Must be positive.
        Defaults to 1e-6, the Hugging Face default.
    :type epsilon: float
    :param use_scale: Whether to create the learnable ``scale`` weight. With
        ``False`` the gain is exactly 1. Defaults to True.
    :type use_scale: bool
    :param scale_initializer: Initializer for ``scale``, the offset from a gain of
        1. Defaults to "zeros".
    :type scale_initializer: Union[str, keras.initializers.Initializer]
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar scale: The learnable gain offset, or None until ``build()`` runs and None
        forever when ``use_scale=False``.
    :vartype scale: Optional[keras.Variable]

    :raises ValueError: If epsilon is not positive.
    :raises TypeError: If axis is not an int or a tuple of ints.
    :raises ValueError: If a normalized axis has a dynamic (None) dimension while
        ``use_scale=True``.
    :raises ValueError: If a non-ascending axis tuple leaves a ``scale`` that does
        not broadcast to the input dimensions known at build time, with
        ``use_scale=True``.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import Qwen3NextRMSNorm

        x = keras.random.normal((4, 16, 64))
        y = Qwen3NextRMSNorm()(x)
    """

    _CENTER = False
    _UNIT_OFFSET = True

    def __init__(
        self,
        axis: AxisSpec = -1,
        epsilon: float = 1e-6,
        use_scale: bool = True,
        scale_initializer: Union[str, keras.initializers.Initializer] = "zeros",
        **kwargs: Any
    ) -> None:
        """Initialize the layer; only the ``scale_initializer`` default differs from the base.

        :param axis: Axis or axes reduced by the statistic.
        :type axis: AxisSpec
        :param epsilon: Constant added inside the square root. Must be positive.
        :type epsilon: float
        :param use_scale: Whether to create the learnable ``scale`` weight.
        :type use_scale: bool
        :param scale_initializer: Initializer for ``scale``. Defaults to "zeros".
        :type scale_initializer: Union[str, keras.initializers.Initializer]
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any
        """
        super().__init__(
            axis=axis,
            epsilon=epsilon,
            use_scale=use_scale,
            scale_initializer=scale_initializer,
            **kwargs
        )

# ---------------------------------------------------------------------
