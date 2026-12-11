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
3. ``LayerNormalization`` applied to ``x_length``.
4. Bound it: ``tanh(4 * layer_norm_output)``.
5. Map to the band: ``scale = (1 - w) + w * (tanh_output + 1) / 2``, where ``w``
   is ``max_band_width``.
6. Output: ``x_normalized * scale``.

The scale depends on the axis
-----------------------------

**At the trailing axis** (the default ``axis=-1``, or its positive spelling), step 3
normalizes a tensor whose last axis has length 1. The sublayer then subtracts the
mean of one element from itself, so its ``gamma`` multiplies a zero and receives
no gradient, and its output is its ``beta``, a trainable ``(1,)`` weight, up to
float32 cancellation (Keras computes ``x * inv - mean * inv + beta`` with a large
``inv``). The scale is therefore ``(1 - w) + w * sigmoid(8 * beta)``: one trained
scalar shared by every row. It starts at the band midpoint ``1 - 0.5 * w`` only
because ``beta`` is initialized to 0. Every row's output has the same L2 norm, so
at this axis the layer is L2 normalization times a trained constant.

**At a non-trailing axis** (``axis=1`` on a rank-3 input), the length tensor keeps
the trailing feature axis, so the sublayer really normalizes over it, with
``gamma`` and ``beta`` of the feature size. The scale then differs per sample and
per feature position and follows the input: the output L2 norms along ``axis``
spread across the band. ``test_band_logit_norm.py::
TestTheBandScaleIsInputAdaptiveOnlyAtANonTrailingAxis`` pins both behaviours.

Whether the input-adaptive path at a non-trailing axis is intended is an open
owner question (O5). The layer is kept as it is, because callers exist in
``train/rms_variants_train/``.
"""

import keras
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.layers.norms._masking import _FeatureAxisMaskingMixin
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import BAND_TANH_GAIN
from dl_techniques.layers.norms._common import canonical_axis, resolve_axes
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

    ``supports_masking`` holds only while ``axis`` is the feature axis (measured
    cross-position leak on a ``(3, 5, 8)`` input: ``0.0`` at ``axis=-1``,
    ``0.914`` at ``axis=1``); ``_FeatureAxisMaskingMixin`` in ``_masking.py``
    decides it.

    .. warning::
        **At the trailing axis the scale is one trained scalar.**
        ``LayerNormalization`` is applied to the L2-length tensor, whose last axis
        has length 1 (``keepdims=True``). Normalizing a single-element axis makes
        ``gamma`` multiply a zero, so the sublayer's output is its ``beta``, a
        trainable ``(1,)`` weight, up to float32 cancellation. The scale is
        therefore ``(1 - w) + w * sigmoid(8 * beta)``, and it equals
        ``1 - 0.5 * max_band_width`` only at initialization, where ``beta`` is 0.
        ``gamma`` never receives gradient; it moves only under weight decay.
        **At a non-trailing axis the scale is input-adaptive**: the length tensor
        keeps the feature axis, the sublayer normalizes over it, and the output
        norms along ``axis`` vary across the band. The module docstring names the
        test that pins both, and the open owner question (O5).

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
            │           ┌─────────┴──────────────────┐
            │           │                            │
            ▼           ▼                            │
          ┌───────────────────────────┐              │
          │ unit norm:                │              │
          │ inputs / x_length         │              │
          └─────────────┬─────────────┘              │
                        │                            ▼
                        │               ┌─────────────────────────┐
                        │               │ LayerNormalization      │
                        │               │ (owns weights)          │
                        │               └────────────┬────────────┘
                        │                            │
                        │                            ▼
                        │               ┌─────────────────────────┐
                        │               │ tanh(4 * .)             │
                        │               └────────────┬────────────┘
                        │                            │
                        │                            ▼
                        │               ┌─────────────────────────┐
                        │               │ map into the band       │
                        │               │ [1 - max_band_width, 1] │
                        │               └────────────┬────────────┘
                        │ x_normalized               │ scale: (..., 1)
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
    :param axis: Axis reduced by the L2 norm. Defaults to -1.
    :type axis: int
    :param epsilon: Floor applied to the squared norm, and the epsilon passed to
        the internal ``LayerNormalization``. Must be positive. Defaults to 1e-7.
    :type epsilon: float

    :ivar max_band_width: The configured band width.
    :vartype max_band_width: float
    :ivar axis: The configured normalization axis.
    :vartype axis: int
    :ivar epsilon: The configured numerical floor.
    :vartype epsilon: float
    :ivar norm: The internal ``LayerNormalization`` sublayer applied to the
        L2-length tensor.
    :vartype norm: keras.layers.LayerNormalization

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
            axis: int = -1,
            epsilon: float = 1e-7,
            **kwargs: Any
    ):
        """Initialize the layer.

        :param max_band_width: Width of the band below unit norm. Must be in
            ``(0, 1)``.
        :type max_band_width: float
        :param axis: Axis reduced by the L2 norm.
        :type axis: int
        :param epsilon: Floor applied to the squared norm. Must be positive.
        :type epsilon: float
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If max_band_width is not in (0, 1).
        :raises ValueError: If epsilon is not positive.
        """
        super().__init__(**kwargs)

        self._validate_config(max_band_width, epsilon)

        # Every constructor argument is stored, because get_config() must return
        # all of them.
        self.axis = canonical_axis(axis, allow_sequence=False)
        self.epsilon = epsilon
        self.max_band_width = max_band_width

        # Creating the sublayer here is the Keras 3 pattern: construction does not
        # need the input shape. build() builds it against the L2-length shape.
        # The module docstring says what it computes at each axis.
        # dtype=self.dtype_policy: without it the sublayer reads the GLOBAL policy,
        # not this layer's, and a per-layer dtype="float64" / "mixed_float16" makes
        # call() multiply a float64 / float16 tensor by a float32 scale (Mul dtype
        # mismatch). Guard: tests/test_layers/test_norms/
        # test_an_inner_layer_follows_the_owners_dtype.py
        self.norm = keras.layers.LayerNormalization(
            axis=-1,
            epsilon=self.epsilon,
            dtype=self.dtype_policy,
            name=f"{self.name}_layer_norm",
        )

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

        :raises ValueError: If max_band_width is not in (0, 1).
        :raises ValueError: If epsilon is not positive.
        """
        if not 0 < max_band_width < 1:
            raise ValueError(
                f"max_band_width must be between 0 and 1, got {max_band_width}"
            )
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")

    def build(self, input_shape) -> None:
        """Build the ``LayerNormalization`` sublayer.

        :param input_shape: Shape of the input tensor.
        :type input_shape: tuple
        """
        # Validation only: raises on an axis this input rank cannot have.
        resolve_axes(
            self.axis,
            len(input_shape),
            owner=type(self).__name__,
            forbid_batch=False,
            sort=False,
        )
        if self.built:
            return

        # The L2-length tensor fed to self.norm has a length-1 axis, because the
        # reduction uses keepdims=True.
        norm_shape = list(input_shape)
        norm_shape[self.axis] = 1
        self.norm.build(norm_shape)

        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply band-limited L2 normalization.

        :param inputs: Input tensor to normalize.
        :type inputs: keras.KerasTensor
        :param training: Forwarded to the internal ``LayerNormalization``.
        :type training: Optional[bool]

        :return: Normalized tensor, same shape as ``inputs``. At the trailing axis
            its L2 norm over ``axis`` is ``(1 - w) + w * sigmoid(8 * beta)``, which
            equals ``1 - 0.5 * max_band_width`` at initialization and moves as the
            inner ``beta`` trains. At a non-trailing axis it varies with the input
            inside ``[1 - max_band_width, 1]``. See the module docstring.
        :rtype: keras.KerasTensor
        """
        # Statistics dtype: the L2 length is a sum of squares, so it must not run
        # in the compute dtype. Under mixed_float16 a 1000-class input at RMS 9
        # overflows fp16 (max 65504) and the output becomes NaN. The sublayer
        # returns its own compute dtype, so its output is cast back to stat_dtype
        # before the multiply (the pattern of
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

        # Step 3: normalize the length tensor. At the trailing axis its last axis
        # has length 1, so the result is the sublayer's trained `beta`; at a
        # non-trailing axis it is a real normalization. See the module docstring.
        x_length_normalized = keras.ops.cast(
            self.norm(x_length, training=training), stat_dtype
        )

        # Step 4: bound the result to [-1, +1].
        x_length_normalized = keras.ops.tanh(BAND_TANH_GAIN * x_length_normalized)

        # Step 5: map [-1, +1] to [1 - max_band_width, 1]. The first line moves
        # it to [0, 1]; the second scales and offsets it into the band.
        scale = (x_length_normalized + 1.0) / 2.0
        scale = (1.0 - self.max_band_width) + self.max_band_width * scale

        # Step 6: rescale the unit-normalized tensor.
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
