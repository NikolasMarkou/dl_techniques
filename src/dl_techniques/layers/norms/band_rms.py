"""BandRMSNorm: RMS normalization followed by a learnable scale inside a band.

``BandRMSNorm`` divides an input by its RMS over the normalization axes, then
multiplies by one learnable scalar ``s`` constrained to
``[1 - max_band_width, 1]``. The result is a thick shell in RMS space rather
than a fixed unit sphere: the model can learn where inside the band to sit, but
cannot leave it.

Computation
-----------

For an input ``x`` reduced over ``axis``::

    rms = sqrt(mean(x ** 2) + epsilon)
    s   = (1 - max_band_width) + max_band_width * sigmoid(5.0 * band_param)
    output = (x / rms) * s

``mean(x ** 2)`` is used rather than ``sum(x ** 2)``, so the normalization does
not depend on the length of the normalized axis. A 64-wide and a 512-wide layer
therefore behave the same way, and the L2 norm of the output is
``s * sqrt(D)`` up to the epsilon term and float32 rounding.

``band_param`` is a single scalar weight, so ``s`` is one number for the whole
tensor. At the "zeros" initializer ``sigmoid(0) = 0.5``, so the output RMS starts
at ``1 - max_band_width / 2`` for every row, to float32 rounding
(``test_band_rms.py::TestBandRMS::test_mathematical_correctness_at_init``). Both
ends of the band are reachable during training: ``band_param = -5`` and ``+5``
put ``s`` within float32 rounding of ``1 - max_band_width`` and ``1``, because
``sigmoid(-25)`` and ``1 - sigmoid(25)`` are below float32 resolution
(``test_band_param_at_five_puts_the_scale_at_the_band_end`` pins both ends;
``test_normalization_bound_invariant_after_assign`` keeps the RMS in the band
there).

Statistics run in ``statistics_dtype(input_dtype)`` (defined in
``dl_techniques.utils.dtype_policy``). That is float32 for float16 and float32
inputs, and float64 under a float64 policy. A
hardcoded ``"float32"`` would be wrong there: on a float64 input whose
entries collapse onto one float32 value, such as ``[[1e8+1, 1e8+2, 1e8+3,
1e8+4]]``, float32 statistics return a constant row while float64 statistics
keep the entries apart.
``test_the_norm_statistics_follow_the_dtype_policy.py::test_statistics_follow_the_dtype_policy``
pins it.

References
----------

[1] Zhang, B., & Sennrich, R. (2019). "Root Mean Square Layer Normalization."
    Advances in Neural Information Processing Systems, 32.
    https://arxiv.org/abs/1910.07467
"""

import keras
from typing import Any, Dict, Optional, Union, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.dtype_policy import statistics_dtype
from dl_techniques.layers.norms._masking import _FeatureAxisMaskingMixin
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import BAND_SIGMOID_GAIN
from dl_techniques.layers.norms._common import (
    AxisSpec, canonical_axis, require_keras_spec, require_open_unit, require_positive,
    resolve_axes,
)

# ---------------------------------------------------------------------

# DECISION plan-2026-12-11T133644-321957aa/D-010
# The signature default of ``band_regularizer`` in both band twins means "not
# given" and resolves to L2(1e-5); an explicit ``None`` means no regularizer
# (owner item O2). DO NOT make ``None`` the default: every caller who omits the
# argument would silently lose the L2. DO NOT map ``None`` back to L2: the
# rms_variants trainer passes ``None`` to ask for none. An identity object, like
# ``energy_layer_norm._DEFAULT_CONSTRAINT``: a string sentinel could come back
# from a JSON round trip and reach ``keras.regularizers.get``.
_DEFAULT_BAND_REGULARIZER = object()


class _BandRMSBase(_FeatureAxisMaskingMixin, keras.layers.Layer):
    """The shared implementation of ``BandRMSNorm`` and ``MeanCenteredBandRMSNorm``.

    A subclass sets ``_CENTER``. When it is ``True`` the input is centered over
    ``axis`` before the RMS is taken; that is the only branch. The two classes
    are siblings, never parent and child, for the reason recorded at
    ``_RMSNormBase`` (DECISION plan-2026-12-11T080448-328a5896/D-003). The
    parameters, weights and errors are documented on the two public classes.
    """

    #: Whether ``call()`` subtracts the mean over ``axis`` first. Set by each
    #: public subclass.
    _CENTER: bool

    def __init__(
        self,
        max_band_width: float = 0.1,
        axis: AxisSpec = -1,
        epsilon: float = 1e-7,
        band_initializer: Union[str, keras.initializers.Initializer] = "zeros",
        band_regularizer: Any = _DEFAULT_BAND_REGULARIZER,
        **kwargs: Any
    ) -> None:
        """Initialize the layer.

        :param max_band_width: Thickness of the band. Must satisfy
            ``0 < max_band_width < 1``.
        :type max_band_width: float
        :param axis: Axis or axes reduced by the statistics.
        :type axis: AxisSpec
        :param epsilon: Constant added inside the square root. Must be positive.
        :type epsilon: float
        :param band_initializer: Initializer for the scalar ``band_param``.
        :type band_initializer: Union[str, keras.initializers.Initializer]
        :param band_regularizer: Regularizer for ``band_param``. Omitted gives
            L2(1e-5); an explicit ``None`` gives no regularizer.
        :type band_regularizer: Optional[keras.regularizers.Regularizer]
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If max_band_width is not strictly between 0 and 1.
        :raises ValueError: If epsilon is not positive.
        :raises TypeError: If axis is not an int or a tuple of ints, or another
            argument has the wrong type (a bool where a number is expected).
        """
        super().__init__(**kwargs)

        # Validate inputs early
        self._validate_config(max_band_width, epsilon)

        # Store ALL configuration parameters - required for get_config()
        self.max_band_width = float(max_band_width)
        self.axis = canonical_axis(axis, allow_sequence=True)
        self.epsilon = epsilon
        self.band_initializer = keras.initializers.get(
            require_keras_spec("band_initializer", band_initializer)
        )

        # Omitted -> L2(1e-5); anything else, an explicit None included, goes
        # through keras.regularizers.get(), which also rebuilds a serialized dict
        # from from_config. get_config() stores the resolved value, so a reload
        # keeps what was built.
        self.band_regularizer = (
            keras.regularizers.L2(1e-5)
            if band_regularizer is _DEFAULT_BAND_REGULARIZER
            else keras.regularizers.get(
                require_keras_spec("band_regularizer", band_regularizer))
        )

        # Initialize weight attributes - created in build()
        self.band_param = None

        logger.debug(
            f"Initialized {type(self).__name__} with max_band_width={max_band_width}, "
            f"axis={axis}, epsilon={epsilon}"
        )

    def _validate_config(self, max_band_width: float, epsilon: float) -> None:
        """Reject an out-of-range band width or a non-positive epsilon.

        ``canonical_axis`` checks the axis type in ``__init__``.

        :param max_band_width: Band thickness to validate.
        :type max_band_width: float
        :param epsilon: Epsilon value to validate.
        :type epsilon: float

        :raises TypeError: If max_band_width or epsilon is not a real number.
        :raises ValueError: If max_band_width is not strictly between 0 and 1.
        :raises ValueError: If epsilon is not positive.
        """
        require_open_unit("max_band_width", max_band_width)
        require_positive("epsilon", epsilon)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the scalar ``band_param`` weight.

        Runs on the first call, when the input rank is known. ``band_param`` has
        shape ``()``, so its size does not depend on the input shape.

        :param input_shape: Shape tuple of the input tensor. The batch dimension
            may be None.
        :type input_shape: Tuple[Optional[int], ...]
        """
        # Validation only: raises on an axis this input rank cannot have, and on
        # axis 0, the batch dimension (owner item O8).
        resolve_axes(
            self.axis,
            len(input_shape),
            owner=type(self).__name__,
            sort=False,
        )
        if self.built:
            return

        # Create a single scalar band parameter using add_weight().
        # shape=() is a scalar: one number scales the whole tensor.
        self.band_param = self.add_weight(
            name="band_param",
            shape=(),
            initializer=self.band_initializer,
            trainable=True,
            regularizer=self.band_regularizer
        )

        logger.debug(f"Created scalar band parameter for {type(self).__name__}")

        # Always call parent build at the end
        super().build(input_shape)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply RMS normalization and the band scale, centering first when ``_CENTER`` is set.

        :param inputs: Input tensor of any shape. Normalization runs along the
            axes given at construction.
        :type inputs: keras.KerasTensor
        :param training: Training-mode flag. Unused; the layer behaves the same
            in both modes and the argument is kept for API compatibility.
        :type training: Optional[bool]

        :return: Normalized tensor, same shape and dtype as ``inputs``. Its RMS
            lies in ``[1 - max_band_width, 1]`` and its L2 norm therefore lies in
            ``[(1 - max_band_width) * sqrt(D), sqrt(D)]``, up to the epsilon term.
        :rtype: keras.KerasTensor
        """
        # Store original dtype for casting back
        out_dtype = inputs.dtype

        # Statistics dtype: float32 at minimum for numerical stability under
        # mixed precision, and float64 when the layer really is float64. A
        # hardcoded "float32" here runs the statistics in float32 under a float64
        # policy, and a float64 input such as [[1e8+1, 1e8+2, 1e8+3, 1e8+4]] then
        # collapses to a constant row; test_statistics_follow_the_dtype_policy pins it.
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        if self._CENTER:
            x_stat = x_stat - keras.ops.mean(x_stat, axis=self.axis, keepdims=True)

        # Step 1: RMS normalization to achieve dimension-independent scaling
        # Compute RMS: sqrt(mean(x²))
        # Using mean(x²) instead of sum(x²) ensures normalization is independent
        # of vector dimension - critical for consistent behavior across layer widths
        mean_square = keras.ops.mean(
            keras.ops.square(x_stat),
            axis=self.axis,
            keepdims=True
        )

        # DECISION plan-2026-12-11T133644-321957aa/D-021
        # Do NOT restore maximum(sqrt(ms + epsilon), epsilon) (owner item O10): it
        # never bound for epsilon <= 1 (sqrt(ms + epsilon) >= sqrt(epsilon) >=
        # epsilon) and above 1 it was an undocumented floor at epsilon. It cannot
        # guard sqrt(negative) either, since it runs after the sqrt. Without it,
        # grappler may rewrite x / sqrt(y) as x * rsqrt(y) under tf.function: a few
        # float32 ulp against eager, measured and declared, not a defect.
        rms = keras.ops.sqrt(mean_square + self.epsilon)

        # Normalize by RMS: this sets RMS=1 and L2_norm≈sqrt(D)
        # This scaling is dimension-independent, unlike L2 normalization
        normalized = x_stat / rms

        # Step 2: Apply learnable scaling within the [1 - max_band_width, 1] band
        # Use sigmoid to map the band_param to [0, 1]
        # with 5x multiplier, sigmoid(-5) ~ 0, sigmoid(+5) ~ 1
        # DECISION plan_2026-05-14_3764496e/D-002: cast band_param to the statistics
        # dtype explicitly. Under mixed_float16 a variable auto-casts on read.
        # Measured inside the autocast scope Layer.__call__ opens,
        # band_param reads float16, so the following `normalized * scale` raises
        # InvalidArgumentError. Do NOT hardcode "float32"; stat_dtype keeps the
        # multiply in the policy's statistics dtype
        # (DECISION plan-2026-08-25T195813-d5a035ab/D-005).
        band_param_stat = keras.ops.cast(self.band_param, stat_dtype)
        band_activation = keras.ops.sigmoid(BAND_SIGMOID_GAIN * band_param_stat)

        # Scale the activation to be within [1-max_band_width, 1]
        # When band_activation = 0: scale = 1 - max_band_width
        # When band_activation = 1: scale = 1
        scale = (1.0 - self.max_band_width) + (self.max_band_width * band_activation)

        # Apply scaling to the normalized tensor
        # The single scalar scale is automatically broadcast to all elements
        output = normalized * scale

        # Cast back to original dtype
        return keras.ops.cast(output, out_dtype)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the output shape, which equals the input shape.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :return: The same shape tuple that was passed in.
        :rtype: Tuple[Optional[int], ...]
        """
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the configuration needed to rebuild this layer.

        :return: Dictionary holding every constructor argument.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "max_band_width": self.max_band_width,
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "epsilon": float(self.epsilon),
            "band_initializer": keras.initializers.serialize(self.band_initializer),
            "band_regularizer": keras.regularizers.serialize(self.band_regularizer),
        })
        return config

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.norms.band_rms")
class BandRMSNorm(_BandRMSBase):
    """Normalize by the root mean square, then scale inside a learnable band.

    Divides the input by ``sqrt(mean(x ** 2) + epsilon)`` over
    ``axis``, then multiplies by one learnable scalar ``s`` constrained to
    ``[1 - max_band_width, 1]``. ``s`` comes from a single scalar weight through
    a sigmoid, so it is one number for the whole tensor. The output has the same
    shape and dtype as the input.

    The band is a constraint on the RMS, not on the L2 norm, so it does not
    depend on the width of the normalized axis. The output L2 norm is
    ``s * sqrt(D)`` up to the epsilon term and float32 rounding.

    At the default "zeros" initializer ``sigmoid(0) = 0.5``, so the output RMS
    starts at ``1 - max_band_width / 2`` for every row, to float32 rounding
    (``test_mathematical_correctness_at_init``). Training reaches both ends of
    the band: ``band_param = -5`` and ``+5`` put ``s`` within float32 rounding of
    ``1 - max_band_width`` and ``1``
    (``test_band_param_at_five_puts_the_scale_at_the_band_end``).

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
          │ mean_square = mean(x_stat ** 2) over axis,    │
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
          │ normalized = x_stat / rms                     │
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
        to ``[1 - max_band_width, 1]``. Must satisfy ``0 < max_band_width < 1``.
        Defaults to 0.1.
    :type max_band_width: float
    :param axis: Axis or axes reduced by the RMS statistic. The default -1
        reduces the last dimension. Can be an int or a tuple of ints.
    :type axis: Union[int, Tuple[int, ...]]
    :param epsilon: Constant added inside the square root. Must be positive.
        Until owner item O10 the RMS was also floored at ``epsilon``, which
        changed the output only for ``epsilon > 1`` (where ``mean_square <
        epsilon ** 2 - epsilon``); every ``epsilon`` now divides by
        ``sqrt(mean_square + epsilon)``, as ``RMSNorm`` does. Defaults to 1e-7.
    :type epsilon: float
    :param band_initializer: Initializer for the scalar ``band_param`` weight.
        Defaults to "zeros", which starts the scale at the middle of the band.
    :type band_initializer: Union[str, keras.initializers.Initializer]
    :param band_regularizer: Regularizer for ``band_param``. Omitted, it is
        L2(1e-5); an explicit ``None`` means no regularizer (owner item O2; before
        it, ``None`` was replaced by L2(1e-5)), as in the adaptive pair.
    :type band_regularizer: Optional[keras.regularizers.Regularizer]
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar max_band_width: The configured band thickness.
    :vartype max_band_width: float
    :ivar axis: The configured normalization axis or axes.
    :vartype axis: Union[int, Tuple[int, ...]]
    :ivar epsilon: The configured numerical constant.
    :vartype epsilon: float
    :ivar band_initializer: The resolved initializer for ``band_param``.
    :vartype band_initializer: keras.initializers.Initializer
    :ivar band_regularizer: The resolved regularizer for ``band_param``, or
        ``None``.
    :vartype band_regularizer: Optional[keras.regularizers.Regularizer]
    :ivar band_param: The scalar learnable weight, or None until ``build()``
        runs.
    :vartype band_param: Optional[keras.Variable]

    :raises ValueError: If max_band_width is not strictly between 0 and 1.
    :raises ValueError: If epsilon is not positive.
    :raises TypeError: If axis is not an int or a tuple of ints.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import BandRMSNorm

        x = keras.random.normal((4, 16, 64))
        y = BandRMSNorm(max_band_width=0.1)(x)
    """

    _CENTER = False

# ---------------------------------------------------------------------
