"""BandLogitNorm: L2 normalization followed by a band-limited rescale.

``BandLogitNorm`` normalizes an input to unit L2 length and then multiplies it by
a scale drawn from the band ``[1 - max_band_width, 1]``. Direction is preserved
exactly; only the magnitude is changed.

The norm is ``sqrt(max(sum(x ** 2), epsilon))``. It SUMS over ``axis``, so this
is an L2 norm, not an RMS (``sqrt(mean(x ** 2))``). The output magnitude
therefore depends on the length of the normalized axis, unlike the RMS-based
layers that sit beside this one in the package.

Steps
-----

1. L2 length: ``x_length = sqrt(max(sum(x ** 2), epsilon))``, ``keepdims=True``.
2. Unit norm: ``x_normalized = x / x_length``.
3. Scale: ``scale = (1 - w) + w * (tanh(4 * band_param) + 1) / 2``, where ``w``
   is ``max_band_width`` and ``band_param`` is the layer's one weight, a
   trainable scalar initialized to 0. ``(tanh(4b) + 1) / 2`` equals
   ``sigmoid(8b)``, so the gain is 8 in sigmoid form, not the band RMS classes'
   5: it is the function the trailing axis always computed, and keeping it keeps
   the init slope ``2w`` for every existing caller.
4. Output: ``x_normalized * scale``.

One scalar at every axis and rank
---------------------------------

The scale does not read the input, so every vector along ``axis`` comes out
with the same L2 norm, ``scale``, at any axis (an int or a tuple) and any input
rank, and a layer built at one rank runs at another. It starts at the band
midpoint ``1 - 0.5 * w``.

Until owner items O5 and #19 (``plan-2026-12-11T133644-321957aa/D-009``) the
scale came from an inner ``LayerNormalization`` applied to ``x_length``. At the
trailing axis that equalled this formula with ``band_param`` its ``beta``, up to
float32 cancellation (measured 2.5e-4 relative at input RMS 1, 3.8e-3 at RMS
30). At a non-trailing axis it normalized over the feature axis, so the scale
followed the input, and with ``axis=1`` a second input rank raised. Archives
holding the inner ``<name>_layer_norm`` weights no longer load (no shim).
"""

import keras
from typing import Any, Dict, Optional, Sequence, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.layers.norms._masking import _FeatureAxisMaskingMixin
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import BAND_TANH_GAIN
from dl_techniques.layers.norms._common import (
    canonical_axis, require_open_unit, require_positive, resolve_axes,
)
from dl_techniques.utils.dtype_policy import statistics_dtype


# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.norms.band_logit_norm")
class BandLogitNorm(_FeatureAxisMaskingMixin, keras.layers.Layer):
    """L2-normalize the input, then rescale it into a narrow band.

    Divides the input by its own L2 length, then multiplies by a scale taken from
    ``[1 - max_band_width, 1]``. Direction is preserved exactly. The output shape
    equals the input shape.

    The norm sums over ``axis``, so it is an L2 norm and not an RMS
    (``sqrt(mean(x ** 2))``), despite this layer sitting beside the RMS family.

    ``supports_masking`` holds only while ``axis`` is the feature axis: no
    cross-position leak at ``axis=-1``, a large one at ``axis=1``
    (``test_the_norms_propagate_masks.py``); ``_FeatureAxisMaskingMixin`` in
    ``_masking.py`` decides it.

    The scale is ``(1 - w) + w * (tanh(4 * band_param) + 1) / 2`` with ``w`` the
    band width and ``band_param`` one trainable scalar (zeros init), the same at
    every axis and rank. It equals ``1 - 0.5 * max_band_width`` at
    initialization and moves as ``band_param`` trains. The gain 4 inside the tanh
    (8 in sigmoid form) is not the band RMS classes' 5; the module docstring says
    why.

    **Architecture Overview:**

    .. code-block:: text

                              inputs: (..., D)
                                  │
            ┌─────────────────────┤
            │                     │
            │                     ▼
            │        ┌─────────────────────────┐
            │        │ square, sum over axis,  │
            │        │ floor at epsilon, sqrt  │
            │        └────────────┬────────────┘
            │                     │ x_length: (..., 1)
            │                     │
            ▼                     ▼
          ┌───────────────────────────┐
          │ unit norm:                │
          │ inputs / x_length         │
          └─────────────┬─────────────┘
                        │               ┌─────────────────────────┐
                        │               │ tanh(4 * band_param)    │
                        │               │ (one trainable scalar)  │
                        │               └────────────┬────────────┘
                        │                            │
                        │                            ▼
                        │               ┌─────────────────────────┐
                        │               │ map into the band       │
                        │               │ [1 - max_band_width, 1] │
                        │               └────────────┬────────────┘
                        │ x_normalized               │ scale: ()
                        ▼                            ▼
              ┌───────────────────────────────────────────────────┐
              │ multiply: x_normalized * scale                    │
              └───────────────────────┬───────────────────────────┘
                                      │
                                      ▼
                              output: (..., D)

    :param max_band_width: Width of the band below unit norm. Must satisfy
        ``0 < max_band_width < 1``. Defaults to 0.01.
    :type max_band_width: float
    :param axis: Axis, or tuple of axes, reduced by the L2 norm. Defaults to -1.
    :type axis: Union[int, Sequence[int]]
    :param epsilon: Floor applied to the squared norm. Must be positive.
        Defaults to 1e-7.
    :type epsilon: float

    :ivar max_band_width: The configured band width.
    :vartype max_band_width: float
    :ivar axis: The configured normalization axis, an int or a tuple of ints.
    :vartype axis: Union[int, Tuple[int, ...]]
    :ivar epsilon: The configured numerical floor.
    :vartype epsilon: float
    :ivar band_param: The scalar band logit, shape ``()``, created in
        ``build()``; ``None`` before it.
    :vartype band_param: Optional[keras.Variable]

    :raises ValueError: If max_band_width is not in (0, 1).
    :raises ValueError: If epsilon is not positive.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import BandLogitNorm

        x = keras.random.normal((4, 16))
        y = BandLogitNorm(max_band_width=0.01)(x)
    """

    def __init__(
            self,
            max_band_width: float = 0.01,
            axis: Union[int, Sequence[int]] = -1,
            epsilon: float = 1e-7,
            **kwargs: Any
    ):
        """Initialize the layer.

        :param max_band_width: Width of the band below unit norm. Must be in
            ``(0, 1)``.
        :type max_band_width: float
        :param axis: Axis, or tuple of axes, reduced by the L2 norm.
        :type axis: Union[int, Sequence[int]]
        :param epsilon: Floor applied to the squared norm. Must be positive.
        :type epsilon: float
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If max_band_width is not in (0, 1).
        :raises ValueError: If epsilon is not positive.
        :raises TypeError: If an argument has the wrong type.
        """
        super().__init__(**kwargs)

        self._validate_config(max_band_width, epsilon)

        # Every constructor argument is stored, because get_config() must return
        # all of them.
        self.axis = canonical_axis(axis, allow_sequence=True)
        self.epsilon = epsilon
        self.max_band_width = float(max_band_width)

        # Created in build().
        self.band_param = None

        logger.debug(
            f"Initialized BandLogitNorm with "
            f"axis={axis}, "
            f"epsilon={epsilon}, "
            f"max_band_width={max_band_width}, "
        )

    def _validate_config(self, max_band_width: float, epsilon: float) -> None:
        """Reject out-of-range constructor arguments.

        :param max_band_width: Band width to validate.
        :type max_band_width: float
        :param epsilon: Epsilon to validate.
        :type epsilon: float

        :raises TypeError: If max_band_width or epsilon is not a real number.
        :raises ValueError: If max_band_width is not in (0, 1).
        :raises ValueError: If epsilon is not positive.
        """
        require_open_unit("max_band_width", max_band_width)
        require_positive("epsilon", epsilon)

    def build(self, input_shape) -> None:
        """Create the scalar ``band_param``.

        :param input_shape: Shape of the input tensor.
        :type input_shape: tuple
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

        # Shape () on purpose: the weight does not depend on the input shape, so
        # the layer runs at every axis and at a second input rank (#19).
        self.band_param = self.add_weight(
            name="band_param",
            shape=(),
            initializer="zeros",
            trainable=True,
        )

        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply band-limited L2 normalization.

        :param inputs: Input tensor to normalize.
        :type inputs: keras.KerasTensor
        :param training: Unused; the layer behaves the same in training and
            inference.
        :type training: Optional[bool]

        :return: Normalized tensor, same shape as ``inputs``. Its L2 norm over
            ``axis`` is ``(1 - w) + w * (tanh(4 * band_param) + 1) / 2`` for every
            vector, which equals ``1 - 0.5 * max_band_width`` at initialization.
        :rtype: keras.KerasTensor
        """
        # Statistics dtype: the L2 length is a sum of squares, so it must not run
        # in the compute dtype. Under mixed_float16 a 1000-class input at RMS 9
        # overflows fp16 (max 65504) and the output becomes NaN. band_param is
        # cast to stat_dtype before use (the pattern of
        # plan-2026-08-25T195813-d5a035ab/D-005).
        out_dtype = inputs.dtype
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        # Step 1: L2 length along axis. maximum() floors the squared sum, so
        # sqrt never sees a value below epsilon. keepdims=True keeps the rank.
        x_squared = keras.ops.square(x_stat)
        x_sum_squared = keras.ops.maximum(keras.ops.sum(x_squared, axis=self.axis, keepdims=True), self.epsilon)
        x_length = keras.ops.sqrt(x_sum_squared)

        # Step 2: unit L2 norm.
        x_normalized = x_stat / x_length

        # DECISION plan-2026-12-11T133644-321957aa/D-009
        # One scalar band_param through tanh(BAND_TANH_GAIN * .), the function the
        # removed inner LayerNormalization computed at the trailing axis.
        # Do NOT feed x_length (or any input statistic) into the scale: at a
        # non-trailing axis that was the input-adaptive path owner item O5 removed.
        # Do NOT switch to sigmoid(BAND_SIGMOID_GAIN * .) to match the band RMS
        # classes: it changes the init slope from 2w to 1.25w for every caller.
        # Step 3: bound band_param to [-1, +1], then map it to
        # [1 - max_band_width, 1]: the first line moves it to [0, 1]; the second
        # scales and offsets it into the band.
        band = keras.ops.tanh(BAND_TANH_GAIN * keras.ops.cast(self.band_param, stat_dtype))
        scale = (band + 1.0) / 2.0
        scale = (1.0 - self.max_band_width) + self.max_band_width * scale

        # Step 4: rescale the unit-normalized tensor.
        return keras.ops.cast(x_normalized * scale, out_dtype)

    def compute_output_shape(self, input_shape) -> tuple:
        """Return the output shape, which equals the input shape.

        :param input_shape: Shape of the input tensor.
        :type input_shape: tuple

        :return: The same shape tuple that was passed in.
        :rtype: tuple
        """
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the configuration needed to rebuild this layer.

        :return: Dictionary holding every constructor argument.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "epsilon": float(self.epsilon),
            "max_band_width": self.max_band_width
        })
        return config


# ---------------------------------------------------------------------
