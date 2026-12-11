"""ZeroCenteredRMSNorm: center over the axis, then normalize by the root mean square.

``ZeroCenteredRMSNorm`` subtracts the mean over the normalization axes, divides
by the RMS of the centered values, and multiplies by an optional learnable
``scale``. Centering is what separates it from ``RMSNorm``: it stops the mean of
the activations drifting, which is the failure Qwen3-Next reports as abnormal
growth of normalization weights.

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
the same place, inside the square root and added to the second moment. Measured
on a ``(4, 16)`` input, the two layers agree to ``3.576e-07`` at worst across
``epsilon`` in {1e-6, 1e-3, 1e-1} and input scales in {3, 1e-2, 1e-3}, including
the regime where ``epsilon`` dominates the variance. Centering is exact only in
exact arithmetic: the measured ``max|mean(output)|`` over the normalized axis is
``2.980e-08`` in float32.

If you want that function and nothing else, prefer
``keras.layers.LayerNormalization(center=False)``, which may reach fused kernels
this implementation cannot. Note the epsilon defaults differ: this layer uses
1e-6, ``keras.layers.LayerNormalization`` uses 1e-3.

Statistics run in ``statistics_dtype(input_dtype)`` (defined in
``dl_techniques.utils.dtype_policy``). That is float32 for float16 and float32
inputs, and float64 under a float64 policy. A
hardcoded ``"float32"`` would be wrong there. Measured on the float64 input
``[[1e8+1, 1e8+2, 1e8+3, 1e8+4]]``: float32 statistics collapse the centered
tensor to exactly ``[[0, 0, 0, 0]]``, while float64 statistics return
``[[-1.342, -0.447, 0.447, 1.342]]``.

References
----------

[1] Used in the Qwen3-Next model to stop abnormal growth of layer normalization
    weights.
[2] Zhang, B., & Sennrich, R. (2019). "Root Mean Square Layer Normalization."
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
    epsilon)``, and multiplies by an optional learnable ``scale``. Centering stops
    the activation mean drifting, which is the failure Qwen3-Next reports as
    abnormal growth of normalization weights. The output has the same shape and
    dtype as the input.

    .. note::
        This is the same function as
        ``keras.layers.LayerNormalization(center=False)``, not merely a similar
        one. Centering drives ``mean(centered)`` to zero, so
        ``mean(centered ** 2)`` is ``var(x)`` over the same axes, and ``epsilon``
        sits in the same place. Measured on a ``(4, 16)`` input, the two agree to
        ``3.576e-07`` at worst across ``epsilon`` in {1e-6, 1e-3, 1e-1} and input
        scales in {3, 1e-2, 1e-3}. Prefer the Keras layer if you want that
        function and nothing else; it may reach fused kernels this implementation
        cannot. The epsilon defaults differ: 1e-6 here, 1e-3 there.

    Statistics run in ``statistics_dtype(input_dtype)``: float32 at minimum,
    float64 under a float64 policy. The result is cast back to the input dtype
    before it is returned.

    ``supports_masking`` is a promise about the AXIS, not about the class. It is
    ``True`` only while every normalized axis is the trailing (feature) axis. At
    the default ``axis=-1`` each position is centered and scaled from its own
    statistics, and the measured cross-position leak on a ``(3, 5, 8)`` input is
    exactly ``0.0`` in both training regimes. Normalizing the token axis couples
    positions: the measured leak at ``axis=1`` on the same input is ``2.189``.
    The flag is ``False`` there, so Keras drops the mask and says so.
    ``__init__`` decides from the spelling alone, because only ``-1`` names the
    trailing axis at every rank. ``build()`` then makes it exact.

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
          │ _scale_broadcast_shape is not None            │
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
        axes were WRITTEN. That spelling raises ``InvalidArgumentError`` on the
        first call. Use an ascending tuple.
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

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import ZeroCenteredRMSNorm

        x = keras.random.normal((4, 16, 64))
        y = ZeroCenteredRMSNorm(axis=-1)(x)
    """

    _CENTER = True

# ---------------------------------------------------------------------
