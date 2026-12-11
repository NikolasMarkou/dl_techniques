"""MeanCenteredBandRMSNorm: center over the axis, normalize by RMS, scale in a band.

``MeanCenteredBandRMSNorm`` puts three pieces in one layer. It centers the input
over the normalization axes like ``MeanCenteredRMSNorm``, divides by the RMS of
the centered values like ``RMSNorm``, and multiplies by one learnable scalar
confined to ``[1 - max_band_width, 1]`` like ``BandRMSNorm``.

Computation
-----------

For an input ``x`` reduced over ``axis``::

    mean = mean(x)
    centered = x - mean
    rms = sqrt(mean(centered ** 2) + epsilon)
    s = (1 - max_band_width) + max_band_width * sigmoid(5.0 * band_param)
    output = (centered / rms) * s

The centering is of the activations, as in ``MeanCenteredRMSNorm``, whose
module docstring explains why that is not Qwen3-Next's "zero-centered" RMSNorm
(a gain stored as an offset from 1). Using ``mean(centered ** 2)``
rather than a sum keeps the normalization independent of the width of the
normalized axis, so the band constraint means the same thing in a 64-wide and a
512-wide layer.

``band_param`` is a single scalar weight, so ``s`` is one number for the whole
tensor. At the "zeros" initializer ``sigmoid(0) = 0.5``, so the output RMS starts
at ``1 - max_band_width / 2`` for every row, to float32 rounding
(``test_mean_centered_band_rms_norm.py::test_mathematical_correctness_at_init``).
Both ends of the band are reachable during training: ``band_param = -5`` and
``+5`` put ``s`` within float32 rounding of ``1 - max_band_width`` and ``1``,
because ``sigmoid(-25)`` and ``1 - sigmoid(25)`` are below float32 resolution.

Statistics run in ``statistics_dtype(input_dtype)`` (defined in
``dl_techniques.utils.dtype_policy``). That is float32 for float16 and float32
inputs, and float64 under a float64 policy. A
hardcoded ``"float32"`` would be wrong there. On the float64 input
``[[1e8+1, 1e8+2, 1e8+3, 1e8+4]]`` float32 statistics collapse the centered
tensor to exactly ``[[0, 0, 0, 0]]``, while float64 statistics keep the centered
values ``[[-1.5, -0.5, 0.5, 1.5]]`` and the output is their scaled RMS
normalization.
``test_the_norm_statistics_follow_the_dtype_policy.py::test_statistics_follow_the_dtype_policy``
pins it.

References
----------

[1] Zhang, B., & Sennrich, R. (2019). "Root Mean Square Layer Normalization."
    Advances in Neural Information Processing Systems, 32.
    https://arxiv.org/abs/1910.07467
"""

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms.band_rms import _BandRMSBase

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.norms.mean_centered_band_rms_norm")
class MeanCenteredBandRMSNorm(_BandRMSBase):
    """Center over the axis, normalize by the root mean square, then scale in a band.

    Subtracts the mean over ``axis``, divides by
    ``sqrt(mean(centered ** 2) + epsilon)``, then multiplies by
    one learnable scalar ``s`` confined to ``[1 - max_band_width, 1]``. ``s``
    comes from a single scalar weight through a sigmoid, so it is one number for
    the whole tensor. The output has the same shape and dtype as the input.

    Centering stops the activation mean drifting. The band is a constraint on the
    RMS, not on the L2 norm, so it does not depend on the width of the normalized
    axis.

    At the default "zeros" initializer ``sigmoid(0) = 0.5``, so the output RMS
    starts at ``1 - max_band_width / 2`` for every row, to float32 rounding
    (``test_mathematical_correctness_at_init``). Training reaches both ends of
    the band: ``band_param = -5`` and ``+5`` put ``s`` within float32 rounding of
    ``1 - max_band_width`` and ``1``.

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
          │ band = sigmoid(5.0 * band_param)              │
          │ s = (1 - max_band_width)                      │
          │     + max_band_width * band                   │
          └───────────────────────┬───────────────────────┘
                                  │ s: scalar in [1-max_band_width, 1]
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ output = normalized * s                       │
          └───────────────────────┬───────────────────────┘
                                  │
                                  ▼
          ┌───────────────────────────────────────────────┐
          │ cast back to the input dtype                  │
          └───────────────────────┬───────────────────────┘
                                  │
                                  ▼
                      output: (batch, ..., F)  same dtype as x

    :param max_band_width: Thickness of the band. The learned scale is confined
        to ``[1 - max_band_width, 1]``, so ``max_band_width=0.1`` holds the output
        RMS in ``[0.9, 1.0]``. Must satisfy ``0 < max_band_width < 1``.
        Defaults to 0.1.
    :type max_band_width: float
    :param axis: Axis or axes reduced by the mean and RMS statistics. The default
        -1 reduces the last dimension. Pass a tuple for multi-axis normalization,
        for example ``(-2, -1)``.
    :type axis: Union[int, Tuple[int, ...]]
    :param epsilon: Constant added inside the square root. Must be positive.
        Until owner item O10 the RMS was also floored at ``epsilon``, which
        changed the output only for ``epsilon > 1`` (where ``mean_square <
        epsilon ** 2 - epsilon``); every ``epsilon`` now divides by
        ``sqrt(mean_square + epsilon)``, as ``RMSNorm`` does.
        Typical range is [1e-8, 1e-5]. Defaults to 1e-7.
    :type epsilon: float
    :param band_initializer: Initializer for the scalar ``band_param`` weight,
        which sets where in the band the scale starts. "zeros" starts at the
        middle of the band. Defaults to "zeros".
    :type band_initializer: Union[str, initializers.Initializer]
    :param band_regularizer: Regularizer for ``band_param``, which keeps it from
        saturating at either end of the band. Omitted, it is L2(1e-5); an
        explicit ``None`` means no regularizer (owner item O2).
    :type band_regularizer: Optional[regularizers.Regularizer]
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar max_band_width: The configured band thickness.
    :vartype max_band_width: float
    :ivar axis: The configured normalization axis or axes.
    :vartype axis: Union[int, Tuple[int, ...]]
    :ivar epsilon: The configured numerical constant.
    :vartype epsilon: float
    :ivar band_initializer: The resolved initializer for ``band_param``.
    :vartype band_initializer: initializers.Initializer
    :ivar band_regularizer: The resolved regularizer for ``band_param``, or
        ``None``.
    :vartype band_regularizer: Optional[regularizers.Regularizer]
    :ivar band_param: The scalar learnable weight, or None until ``build()``
        runs.
    :vartype band_param: Optional[keras.Variable]

    :raises ValueError: If max_band_width is not strictly between 0 and 1.
    :raises ValueError: If epsilon is not positive.
    :raises TypeError: If axis is not an int or a tuple of ints.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import MeanCenteredBandRMSNorm

        x = keras.random.normal((4, 16, 64))
        y = MeanCenteredBandRMSNorm(max_band_width=0.1)(x)
    """

    _CENTER = True

# ---------------------------------------------------------------------
