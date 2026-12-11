"""ZeroCenteredRMSNorm: center over the axis, then normalize by the root mean square.

``ZeroCenteredRMSNorm`` subtracts the mean over the normalization axes, divides
by the RMS of the centered values, and multiplies by an optional learnable
``scale``. Centering the activations is what separates it from ``RMSNorm``.

**This is not Qwen3-Next's "zero-centered" RMSNorm.** In Qwen3-Next the word
refers to the GAIN, not the activations. Its model card [1] lists a
"zero-centered and weight-decayed layernorm", and the Hugging Face transformers
implementation [2] (``Qwen3NextRMSNorm``, a ``GemmaRMSNorm``) initializes the
weight to zeros and multiplies the RMS-normalized input by ``(1 + weight)``, with
no mean subtraction. A gain stored as an offset from 1 is what makes weight decay
pull it towards 1 rather than 0. This layer does the opposite on both counts: it
subtracts the activation mean, and its ``scale`` is an ordinary gain initialized
to ones. The class name stays; renaming it is an open owner question.

Computation
-----------

For an input ``x`` reduced over ``axis``::

    mean = mean(x)
    centered = x - mean
    rms = sqrt(mean(centered ** 2) + epsilon)
    output = (centered / rms) * scale

This is the same function as ``keras.layers.LayerNormalization(center=False)``,
not merely a similar one. Centering drives ``mean(centered)`` to zero, so
``mean(centered ** 2)`` is ``var(x)`` over the same axes, and ``epsilon`` sits in
the same place, inside the square root and added to the second moment. The two
layers agree to float32 rounding across ``epsilon`` in {1e-6, 1e-3, 1e-1} and
input scales in {3, 1e-2, 1e-3}, including the regime where ``epsilon``
dominates the variance
(``test_zero_centered_norm_matches_layer_normalization_without_center``).
Centering is exact only in exact arithmetic: ``mean(output)`` over the
normalized axis is zero to float32 rounding, not exactly
(``test_zero_centered_norm_zero_mean_property``).

If you want that function and nothing else, prefer
``keras.layers.LayerNormalization(center=False)``, which may reach fused kernels
this implementation cannot. Note the epsilon defaults differ: this layer uses
1e-6, ``keras.layers.LayerNormalization`` uses 1e-3.

Statistics run in ``statistics_dtype(input_dtype)`` (defined in
``dl_techniques.utils.dtype_policy``). That is float32 for float16 and float32
inputs, and float64 under a float64 policy. A
hardcoded ``"float32"`` would be wrong there. On the float64 input
``[[1e8+1, 1e8+2, 1e8+3, 1e8+4]]`` float32 statistics collapse the centered
tensor to exactly ``[[0, 0, 0, 0]]``, while float64 statistics keep the centered
values ``[[-1.5, -0.5, 0.5, 1.5]]`` and return their RMS normalization.
``test_the_norm_statistics_follow_the_dtype_policy.py::test_statistics_follow_the_dtype_policy``
pins it.

References
----------

[1] Qwen Team. Qwen3-Next-80B-A3B-Instruct model card, "Stability
    Optimizations". https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
[2] Hugging Face transformers, ``Qwen3NextRMSNorm`` and ``GemmaRMSNorm``.
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modular_qwen3_next.py
    and .../models/gemma/modeling_gemma.py
[3] Zhang, B., & Sennrich, R. (2019). "Root Mean Square Layer Normalization."
    Advances in Neural Information Processing Systems, 32.
    https://arxiv.org/abs/1910.07467
"""

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms.rms_norm import _RMSNormBase

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.norms.zero_centered_rms_norm")
class ZeroCenteredRMSNorm(_RMSNormBase):
    """Center over the normalization axis, then normalize by the root mean square.

    Subtracts the mean over ``axis``, divides by ``sqrt(mean(centered ** 2) +
    epsilon)``, and multiplies by an optional learnable ``scale``. The output has
    the same shape and dtype as the input. Despite the name, this is not
    Qwen3-Next's zero-centered RMSNorm, which centers the gain and not the
    activations; the module docstring has the sources.

    .. note::
        This is the same function as
        ``keras.layers.LayerNormalization(center=False)``, not merely a similar
        one. Centering drives ``mean(centered)`` to zero, so
        ``mean(centered ** 2)`` is ``var(x)`` over the same axes, and ``epsilon``
        sits in the same place. The two agree to float32 rounding across
        ``epsilon`` in {1e-6, 1e-3, 1e-1} and input scales in {3, 1e-2, 1e-3}
        (``test_zero_centered_norm_matches_layer_normalization_without_center``).
        Prefer the Keras layer if you want that
        function and nothing else; it may reach fused kernels this implementation
        cannot. The epsilon defaults differ: 1e-6 here, 1e-3 there.

    Statistics run in ``statistics_dtype(input_dtype)``: float32 at minimum,
    float64 under a float64 policy. The result is cast back to the input dtype
    before it is returned.

    ``supports_masking`` holds only while every normalized axis is the feature
    axis: no cross-position leak at ``axis=-1``, a large one at ``axis=1``
    (``test_the_norms_propagate_masks.py``); ``_FeatureAxisMaskingMixin`` in
    ``_masking.py`` decides it.

    **Architecture Overview:**

    .. code-block:: text

                      input: x  (batch, ..., F)
                                  │
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ cast inputs to stat_dtype =                   │
          │ statistics_dtype(input dtype)                 │
          └───────────────────────┬───────────────────────┘
                                  │ x_stat
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ mean = mean(x_stat) over axis,                │
          │ keepdims=True                                 │
          │ centered = x_stat - mean                      │
          └───────────────────────┬───────────────────────┘
                                  │ (batch, ..., F)
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ mean_square = mean(centered ** 2) over axis,  │
          │ keepdims=True                                 │
          └───────────────────────┬───────────────────────┘
                                  │ (batch, ..., 1)
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ rms = sqrt(mean_square + epsilon)             │
          └───────────────────────┬───────────────────────┘
                                  │ (batch, ..., 1)
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ normalized = centered / rms                   │
          └───────────────────────┬───────────────────────┘
                                  │ (batch, ..., F)
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ scale = self.scale, reshaped only when        │
          │ _broadcast_shape is not None                  │
          │ normalized = normalized * scale               │
          │ (optional: use_scale=True)                    │
          └───────────────────────┬───────────────────────┘
                                  │
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ cast back to the input dtype                  │
          └───────────────────────┬───────────────────────┘
                                  │
                                  ▼
                      output: (batch, ..., F)  same dtype as x

    :param axis: Axis or axes reduced by the mean and RMS statistics. The default
        -1 reduces the last dimension. Pass a tuple for multi-axis normalization,
        for example ``(-2, -1)``.

        Non-trailing axes work together with ``use_scale=True``. The ``scale``
        weight keeps one dimension per normalized axis, which is the shape stored
        in every checkpoint, and it is reshaped for broadcasting at call time only
        when the normalized axes are not the trailing ones. The ``axis=-1`` path
        emits no reshape op.

        One spelling is carved out. An axis tuple that is not strictly ascending,
        such as ``(-1, -2)``, keeps the legacy broadcast rather than a corrected
        one, because ``build()`` orders the scale's dimensions by the order the
        axes were WRITTEN: the stored scale multiplies the trailing dimensions.
        ``build()`` checks that broadcast on the dimensions known at build time
        and, where it would fail or change the output shape, raises a
        ``ValueError`` naming the ascending spelling. A dimension unknown at build
        time (``None``) is not checked: built on ``keras.Input((1, None, 4))`` with
        ``axis=(3, 1)``, a run-time size of 1 there comes back as 4, with no error.
        Use an ascending tuple.
    :type axis: Union[int, Tuple[int, ...]]
    :param epsilon: Constant added inside the square root for numerical
        stability. Must be positive. Typical range is [1e-8, 1e-5]. Defaults to
        1e-6.
    :type epsilon: float
    :param use_scale: Whether to create a learnable ``scale`` weight applied
        after normalization. Defaults to True.
    :type use_scale: bool
    :param scale_initializer: Initializer for the ``scale`` weight when
        ``use_scale=True``. Defaults to "ones".
    :type scale_initializer: Union[str, initializers.Initializer]
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar axis: The configured normalization axis or axes.
    :vartype axis: Union[int, Tuple[int, ...]]
    :ivar epsilon: The configured numerical constant.
    :vartype epsilon: float
    :ivar use_scale: Whether a ``scale`` weight is created.
    :vartype use_scale: bool
    :ivar scale_initializer: The resolved initializer for ``scale``.
    :vartype scale_initializer: initializers.Initializer
    :ivar scale: The learnable scale weight, or None until ``build()`` runs and
        None forever when ``use_scale=False``.
    :vartype scale: Optional[keras.Variable]

    :raises ValueError: If epsilon is not positive.
    :raises TypeError: If axis is not an int or a tuple of ints.
    :raises ValueError: If a normalized axis has a dynamic (None) dimension while
        ``use_scale=True``.
    :raises ValueError: If a non-ascending axis tuple leaves a ``scale`` that
        does not broadcast to the input dimensions known at build time, with
        ``use_scale=True``.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import ZeroCenteredRMSNorm

        x = keras.random.normal((4, 16, 64))
        y = ZeroCenteredRMSNorm(axis=-1)(x)
    """

    _CENTER = True

# ---------------------------------------------------------------------
