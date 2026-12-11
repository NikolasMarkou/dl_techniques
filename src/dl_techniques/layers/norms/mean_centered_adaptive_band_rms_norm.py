"""MeanCenteredAdaptiveBandRMSNorm: centering, RMS normalization, then an adaptive band scale.

This layer is :class:`AdaptiveBandRMSNorm` with a mean subtraction in front of it.
The input is centered over the normalization axes, divided by the RMS of the
CENTERED tensor, then multiplied by a scale confined to
``[1 - max_band_width, 1]`` that is computed from the input's own aggregate RMS.
The centering is of the activations, as in ``MeanCenteredRMSNorm``, whose module
docstring explains why that is not Qwen3-Next's "zero-centered" RMSNorm (a gain
stored as an offset from 1).

Computation
-----------

For an input ``x`` reduced over ``axis``::

    mu            = mean(x)
    centered      = x - mu
    rms           = maximum(sqrt(mean(centered ** 2) + epsilon), epsilon)
    normalized    = centered / rms
    rms_stats     = mean(rms) over every non-batch axis    -> (batch, 1)
    log_rms       = log(rms_stats)
    band_logits   = Dense(num_params)(log_rms)
    scale         = (1 - max_band_width) + max_band_width * sigmoid(5.0 * band_logits)
    output        = normalized * scale

The default ``band_initializer="zeros"`` makes the ``Dense`` output zero, and
``sigmoid(0) = 0.5``, so the initial scale is the MIDPOINT of the band, not its
top: the output RMS starts at ``1 - max_band_width / 2`` for every row, to
float32 rounding. Both ends of the band are reachable during training: a
``Dense`` bias of ``-5`` or ``+5`` puts the output RMS within float32 rounding
of ``1 - max_band_width`` or ``1``.

Centering is what makes the statistics dtype matter here. Statistics run in
``statistics_dtype(input_dtype)`` (defined in
``dl_techniques.utils.dtype_policy``), which is float64 under a float64 policy.
On the float64 input ``[[1e8+1, 1e8+2, 1e8+3, 1e8+4]]`` float32 statistics
center it to exactly ``[[0, 0, 0, 0]]`` and the layer returns all zeros, while
float64 statistics center it to ``[[-1.5, -0.5, 0.5, 1.5]]`` and the layer
returns their scaled RMS normalization. A hardcoded ``"float32"`` would destroy
the signal, not merely round it.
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
from dl_techniques.layers.norms.adaptive_band_rms import _AdaptiveBandRMSBase

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.norms.mean_centered_adaptive_band_rms_norm")
class MeanCenteredAdaptiveBandRMSNorm(_AdaptiveBandRMSBase):
    """Center, normalize by the root mean square, then scale by an adaptive band factor.

    Subtracts the mean over ``axis``, divides by
    ``maximum(sqrt(mean(centered ** 2) + epsilon), epsilon)``, then multiplies by
    a scale confined to ``[1 - max_band_width, 1]``. The scale comes from an
    internal ``Dense`` fed with the log of the aggregate RMS, so it moves with
    the input. The output has the same shape and dtype as the input.

    This is :class:`AdaptiveBandRMSNorm` plus the mean subtraction. The centering
    step is what separates it from :class:`AdaptiveBandRMSNorm`, and the rest of the
    pipeline is the same.

    The layer works on any rank from 2 upward, with any axis spelling that does
    not name the batch axis. Its only weights live in the internal ``Dense``,
    which is created in ``build()`` because its width depends on the input shape.

    At the default ``band_initializer="zeros"`` the ``Dense`` output is zero and
    ``sigmoid(0) = 0.5``, so the scale starts at the middle of the band: the
    output RMS is ``1 - max_band_width / 2`` for every row, to float32 rounding.
    A ``Dense`` bias of ``-5`` or ``+5`` puts it within float32 rounding of
    ``1 - max_band_width`` or ``1``, so training reaches both ends of the band.

    Statistics run in ``statistics_dtype(input_dtype)``: float32 at minimum,
    float64 under a float64 policy. The result is cast back to the input dtype
    before it is returned.

    .. warning::
        **This layer does not support masking.** ``supports_masking`` stays
        ``False``. The aggregate RMS that drives the ``Dense`` is reduced over
        every non-batch axis, so ONE scale rescales all of a sample's positions
        together. Any position's value reaches every other position's output as
        soon as the ``Dense`` kernel is non-zero, which is the trained regime. A
        propagated Keras mask would be invalid on the output.

        **A default-constructed probe cannot see this.** The default
        ``band_initializer="zeros"`` pins the ``Dense`` output to a constant, so
        a leak probe on a fresh layer reads exactly ``0.0`` and the flag looks
        safe for the wrong reason. With a non-zero ``Dense`` kernel (the
        ``_make_nontrivial`` helper in
        ``tests/test_layers/test_norms/test_the_norms_propagate_masks.py``),
        perturbing one ``(sample, token)`` slot moves the other positions
        (``test_the_token_coupled_exclusions_really_leak``). With the untouched
        default kernel the leak is exactly ``0.0``.

    .. warning::
        **Resolution lock.** ``build()`` sizes the internal ``Dense`` from the
        PRODUCT of the sizes at the normalized axes, so a normalized axis whose
        size varies between calls locks the layer to its build-time value.
        Measured: ``axis=(1, 2)`` built on ``(None, 8, 8, 3)`` gives
        ``Dense(units=64)``, and calling that built layer on ``(2, 16, 16, 3)``
        raises ``InvalidArgumentError``. On CPU the message is
        ``Incompatible shapes: [2,16,16,3] vs. [2,8,8,1] [Op:Mul]``; on GPU the
        same op reports ``required broadcastable shapes [Op:Mul]``.

        Two spellings are NOT locked. The default ``axis=-1`` sizes ``units``
        from the channel count, which does not vary, and the global spelling
        ``axis=(1, 2, 3)`` on a rank-4 input gives ``units=1``. Measured: both
        accept ``16x16`` after being built at ``8x8``.

        :class:`AdaptiveBandRMSNorm` behaves identically here: both classes run
        the one ``_compute_param_shape_and_axes`` of their shared private base.

    **Architecture Overview:**

    .. code-block:: text

            input: x  (batch, ..., F)
                │
                ▼
        ┌────────────────────────────────────────────────────────────┐
        │ cast inputs to stat_dtype =                                │
        │ statistics_dtype(input dtype)                              │
        └───────┬────────────────────────────────────────────────────┘
                │ x_stat
                ▼
        ┌────────────────────────────────────────────────────────────┐
        │ mean = mean(x_stat) over axis, keepdims=True               │
        │ centered = x_stat - mean                                   │
        └───────┬────────────────────────────────────────────────────┘
                │ centered
                ▼
        ┌────────────────────────────────────────────────────────────┐
        │ mean_square = mean(centered ** 2) over axis, keepdims=True │
        │ rms = maximum(sqrt(mean_square + epsilon), epsilon)        │
        └───────┬────────────────────────────────────────────────────┘
                │ rms: (batch, ..., 1)
                ├─────────────────────────────────┐
                ▼                                 ▼
        ┌───────────────────┐                     │
        │ normalized =      │                     │
        │   centered / rms  │                     │
        └───────┬───────────┘                     │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ rms_stats = mean(rms) over every │
                │                 │ non-batch axis, reshaped to      │
                │                 │ (batch, 1)                       │
                │                 └───────────────┬──────────────────┘
                │                                 │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ log_rms = log(rms_stats)         │
                │                 └───────────────┬──────────────────┘
                │                                 │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ band_logits =                    │
                │                 │   dense_layer(log_rms)           │
                │                 └───────────────┬──────────────────┘
                │                                 │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ band = sigmoid(5.0 * band_logits)│
                │                 │ scale = (1 - max_band_width)     │
                │                 │         + max_band_width * band  │
                │                 └───────────────┬──────────────────┘
                │                                 │
                │                                 ▼
                │                 ┌──────────────────────────────────┐
                │                 │ scale_factors = reshape(scale,   │
                │                 │   (batch,) + param_shape)        │
                │                 └───────────────┬──────────────────┘
                ▼                                 ▼
        ┌────────────────────────────────────────────────────────────┐
        │ output = normalized * cast(scale_factors, stat_dtype)      │
        └───────┬────────────────────────────────────────────────────┘
                │
                ▼
        ┌────────────────────────────────────────────────────────────┐
        │ cast back to the input dtype                               │
        └───────┬────────────────────────────────────────────────────┘
                │
                ▼
            output: (batch, ..., F), same shape and dtype as x

    :param max_band_width: Thickness of the band. The scale is confined to
        ``[1 - max_band_width, 1]``. Must satisfy ``0 < max_band_width < 1``.
        Defaults to 0.1.
    :type max_band_width: float
    :param axis: Axis or axes reduced by the mean and RMS statistics. The default
        -1 reduces the last dimension. Can be an int or a tuple of ints. Axis 0
        is rejected in ``build()``.
    :type axis: Union[int, Tuple[int, ...]]
    :param epsilon: Constant added inside the square root. It is also passed
        as an RMS floor, which never binds for ``epsilon < 1`` because
        ``sqrt(ms + epsilon) > epsilon`` there (owner item O10). Must be positive. Defaults to 1e-7.
    :type epsilon: float
    :param band_initializer: Initializer for the internal ``Dense`` kernel.
        Defaults to ``"zeros"``, which starts the scale at the MIDDLE of the
        band, not at 1.0.
    :type band_initializer: Union[str, keras.initializers.Initializer]
    :param band_regularizer: Regularizer for the internal ``Dense`` kernel.
        Defaults to None, matching :class:`AdaptiveBandRMSNorm`.
    :type band_regularizer: Optional[keras.regularizers.Regularizer]
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar max_band_width: The configured band thickness.
    :vartype max_band_width: float
    :ivar axis: The configured normalization axis or axes, kept verbatim.
    :vartype axis: Union[int, Tuple[int, ...]]
    :ivar epsilon: The configured numerical constant.
    :vartype epsilon: float
    :ivar band_initializer: The resolved initializer for the ``Dense`` kernel.
    :vartype band_initializer: keras.initializers.Initializer
    :ivar band_regularizer: The resolved regularizer for the ``Dense`` kernel.
    :vartype band_regularizer: Optional[keras.regularizers.Regularizer]
    :ivar dense_layer: The internal projection, or None until ``build()`` runs.
        It holds every weight this layer owns.
    :vartype dense_layer: Optional[keras.layers.Dense]

    :raises ValueError: If ``max_band_width`` is not strictly between 0 and 1.
    :raises ValueError: If ``epsilon`` is not positive.
    :raises TypeError: If ``axis`` is not an int or a sequence of ints.
    :raises ValueError: If ``axis`` names the batch dimension. Raised in
        ``build()``.
    :raises ValueError: If ``axis`` is out of bounds for the input rank. Raised
        in ``build()``.
    :raises ValueError: If a normalized axis has an undefined (None) size. Raised
        in ``build()``.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import MeanCenteredAdaptiveBandRMSNorm

        x = keras.random.normal((4, 16, 64))
        y = MeanCenteredAdaptiveBandRMSNorm(max_band_width=0.1)(x)
    """

    _CENTER = True

# ---------------------------------------------------------------------
