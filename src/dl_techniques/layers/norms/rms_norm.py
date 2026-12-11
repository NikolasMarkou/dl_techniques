"""RMSNorm: normalize by the root mean square, with an optional learnable scale.

``RMSNorm`` divides an input by ``sqrt(mean(x ** 2) + epsilon)`` over the
normalization axes, then multiplies by an optional learnable ``scale``. It does
not subtract the mean, so it runs one reduction over those axes where LayerNorm
runs two.

Computation
-----------

For an input ``x`` reduced over ``axis``::

    rms = sqrt(mean(x ** 2) + epsilon)
    output = (x / rms) * scale

``mean`` is used rather than ``sum``, so the result does not depend on the
length of the normalized axis. The output RMS is ``sqrt(m / (m + epsilon))``
with ``m = mean(x ** 2)``, so it reaches 1 only while ``m`` is far above
``epsilon``. At input scale 1e-3 on a ``(4, 64)`` input, ``m`` is about ``1e-6``
-- the same order as the default ``epsilon=1e-6`` -- and the output RMS lands
near ``1/sqrt(2)``, well below 1, while at input scale 1 it is 1 to float32
rounding. The exact value at low scale depends on the draw; the closed form
does not, and ``test_rms_norm.py::test_the_output_rms_is_the_closed_form_at_high_and_low_scale``
pins it at both scales.

Statistics run in ``statistics_dtype(input_dtype)`` (defined in
``dl_techniques.utils.dtype_policy``). That is float32 for float16 and float32
inputs, and float64 under a float64 policy. A
hardcoded ``"float32"`` would be wrong there: on a float64 input whose
entries collapse onto one float32 value, such as ``[[1e8+1, 1e8+2, 1e8+3,
1e8+4]]``, float32 statistics return exactly ``[[1, 1, 1, 1]]`` while float64
statistics keep the entries apart.
``test_the_norm_statistics_follow_the_dtype_policy.py::test_statistics_follow_the_dtype_policy``
pins it.

References
----------

[1] Zhang, B., & Sennrich, R. (2019). "Root Mean Square Layer Normalization."
    Advances in Neural Information Processing Systems, 32.
    https://arxiv.org/abs/1910.07467
"""

import keras
from typing import Optional, Any, Dict, Union, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.dtype_policy import statistics_dtype
from dl_techniques.layers.norms._masking import _FeatureAxisMaskingMixin
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import (
    AxisSpec, canonical_axis, require_bool, require_keras_spec, require_positive,
    resolve_axes,
)

# ---------------------------------------------------------------------


# DECISION plan-2026-12-11T080448-328a5896/D-003
# RMSNorm and MeanCenteredRMSNorm are SIBLINGS over this private base, and
# `_CENTER` is the only difference between them. Do NOT make one twin subclass
# the other: src/train/rms_variants_train/callbacks.py routes layers by
# isinstance in a fixed order, so a MeanCenteredRMSNorm that is also an RMSNorm
# would be filed under the wrong family without any error, and
# test_topolm_ffn.py asserts a mean-centered layer is not an RMSNorm. The base
# is never registered: the public classes keep their own names, registry keys,
# auto-names and weight paths.
class _RMSNormBase(_FeatureAxisMaskingMixin, keras.layers.Layer):
    """The shared implementation of ``RMSNorm``, ``MeanCenteredRMSNorm`` and
    ``Qwen3NextRMSNorm``.

    A subclass sets ``_CENTER`` and may set ``_UNIT_OFFSET``. With ``_CENTER`` the
    input is centered over ``axis`` before the RMS is taken. With ``_UNIT_OFFSET``
    the stored ``scale`` is the offset from 1 and the output is multiplied by
    ``1 + scale``. Those are the only two branches. The parameters, weights and
    errors are documented on the public classes.
    """

    #: Whether ``call()`` subtracts the mean over ``axis`` first. Set by each
    #: public subclass.
    _CENTER: bool

    # DECISION plan-2026-12-11T133644-321957aa/D-004
    # The Qwen3-Next form is this flag on the shared base, not a standalone class
    # and not a subclass of RMSNorm. Do NOT copy the base into qwen3_next_rms_norm.py:
    # every later fix (axes, exception policy) would then have to land twice, the
    # twin drift the RMS base exists to stop. Do NOT subclass RMSNorm either: the
    # rms_variants callbacks route on isinstance order
    # (plan-2026-12-11T080448-328a5896/D-003, the anchor above this class).
    #: Whether ``call()`` multiplies by ``1 + scale`` rather than ``scale``
    #: (Qwen3-Next / Gemma form; ``scale`` then starts at zeros).
    _UNIT_OFFSET: bool = False

    def __init__(
        self,
        axis: AxisSpec = -1,
        epsilon: float = 1e-6,
        use_scale: bool = True,
        scale_initializer: Union[str, keras.initializers.Initializer] = "ones",
        **kwargs: Any
    ) -> None:
        """Initialize the layer.

        :param axis: Axis or axes reduced by the statistics.
        :type axis: AxisSpec
        :param epsilon: Constant added inside the square root. Must be positive.
        :type epsilon: float
        :param use_scale: Whether to create a learnable ``scale`` weight.
        :type use_scale: bool
        :param scale_initializer: Initializer for the ``scale`` weight.
        :type scale_initializer: Union[str, keras.initializers.Initializer]
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If epsilon is not positive.
        :raises TypeError: If axis is not an int or a tuple of ints, epsilon is not a
            real number, use_scale is not a bool, or scale_initializer is not a
            Keras identifier type.
        """
        super().__init__(**kwargs)

        # Validate inputs early
        self._validate_config(epsilon)

        # Store ALL configuration parameters - required for get_config()
        self.axis = canonical_axis(axis, allow_sequence=True)
        self.epsilon = epsilon
        self.use_scale = require_bool("use_scale", use_scale)
        self.scale_initializer = keras.initializers.get(
            require_keras_spec("scale_initializer", scale_initializer)
        )

        # Initialize weight attributes - created in build()
        self.scale = None

        # Broadcast shape used to reshape 'scale' in call(); computed in build().
        # None means "no reshape needed" - see the DECISION anchor in build().
        # Initialized here so build()'s `if self.built: return` early exit can
        # never leave the attribute undefined.
        self._broadcast_shape = None

        logger.debug(
            f"Initialized {type(self).__name__} with axis={axis}, "
            f"epsilon={epsilon}, use_scale={use_scale}"
        )

    def _validate_config(self, epsilon: float) -> None:
        """Reject a non-positive epsilon. ``canonical_axis`` checks the axis type.

        :param epsilon: Epsilon value to validate.
        :type epsilon: float

        :raises ValueError: If epsilon is not positive.
        """
        require_positive("epsilon", epsilon)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the ``scale`` weight.

        Runs on the first call, when the input rank is known. Creates ``scale``
        with one dimension per normalized axis when ``use_scale=True``, and
        computes the broadcast shape ``call()`` will reshape it to.

        :param input_shape: Shape tuple of the input tensor. The batch dimension
            may be None.
        :type input_shape: Tuple[Optional[int], ...]

        :raises ValueError: If a normalized axis has a dynamic (None) dimension
            while ``use_scale=True``.
        """
        # Resolved in the order the axes were written (sort=False, see below).
        resolved_axes = list(resolve_axes(
            self.axis,
            len(input_shape),
            owner=type(self).__name__,
            forbid_batch=False,
            sort=False,
        ))
        if self.built:
            return

        if self.use_scale:
            # The scale's shape is the input's size at each normalized axis.
            param_shape = tuple(input_shape[i] for i in resolved_axes)

            # Check for dynamic dimensions along normalization axes
            if any(dim is None for dim in param_shape):
                raise ValueError(
                    f"Cannot create 'scale' parameter for {type(self).__name__}. The "
                    f"normalization axis {self.axis} corresponds to dynamic "
                    f"dimensions in input_shape {input_shape}. "
                    f"Scale parameter shape would be {param_shape}."
                )

            # Create layer's own weights using add_weight()
            self.scale = self.add_weight(
                name="scale",
                shape=param_shape,
                initializer=self.scale_initializer,
                trainable=True,
            )

            logger.debug(f"Created scale parameter with shape {param_shape}")

            # DECISION plan-2026-08-25T195813-d5a035ab/D-004
            # 'scale' is stored at param_shape. Measured: axis=-1 on a (2, 4, 8)
            # input stores (8,), not the full-rank (1, 1, 8). Do NOT widen it that
            # way; every saved .keras holding either twin would stop loading. call()
            # reshapes for broadcast instead.
            rank = len(input_shape)
            if resolved_axes == list(range(rank - len(resolved_axes), rank)):
                # The normalized axes are exactly the trailing axes, in ascending
                # order. `param_shape` already broadcasts against the input, so
                # this path (axis=-1, the default) emits no reshape op at all.
                self._broadcast_shape = None
            elif any(b <= a for a, b in zip(resolved_axes, resolved_axes[1:])):
                # Not strictly ascending (e.g. axis=(-1, -2)): build() orders the
                # scale's dimensions by the order the axes were WRITTEN, so a
                # broadcast shape derived from ascending order would silently
                # reinterpret the stored weight. An unsorted 'axis' tuple is an
                # unsupported spelling and keeps the legacy broadcast, the stored
                # scale against the trailing dimensions. Do NOT "fix" this by
                # sorting resolved_axes.
                # DECISION plan-2026-12-11T080448-328a5896/D-012
                # Raise exactly where that legacy broadcast does not give back the
                # input shape: a scale dimension that is neither 1 nor the matching
                # trailing dimension either fails in the backend or expands a
                # size-1 input dimension ((2, 1, 4) at axis (2, 1) returned
                # (2, 4, 4); plan-2026-12-11T080448-328a5896/D-014). Do NOT key
                # the raise on "the normalized sizes differ": (2, 5, 4, 5) at
                # axis (2, 1) has sizes 4 and 5 and runs, while (2, 4, 4, 5) at
                # axis (2, 1) has equal sizes and fails.
                # The check is static only: a dimension unknown here (None) is
                # skipped, so a run-time size of 1 is still expanded. Pinned as a
                # known limit by test_b6_known_limit_a_dimension_unknown_at_build_
                # time_is_not_checked; the fix is an owner decision
                # (plan-2026-12-11T080448-328a5896/D-015).
                trailing = input_shape[rank - len(param_shape):]
                if any(
                    dim is not None and size not in (1, dim)
                    for size, dim in zip(param_shape, trailing)
                ):
                    ascending = tuple(
                        entry for _, entry in sorted(zip(resolved_axes, self.axis))
                    )
                    raise ValueError(
                        f"{type(self).__name__}: axis={self.axis!r} is not in "
                        f"ascending order, and its 'scale' of shape {param_shape} "
                        f"does not broadcast to input_shape {tuple(input_shape)}. "
                        f"Use the ascending spelling axis={ascending!r}."
                    )
                self._broadcast_shape = None
            else:
                broadcast_shape = [1] * rank
                for ax, dim in zip(resolved_axes, param_shape):
                    broadcast_shape[ax] = dim
                self._broadcast_shape = tuple(broadcast_shape)

        # Always call parent build at the end
        super().build(input_shape)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply RMS normalization, centering first when ``_CENTER`` is set.

        :param inputs: Input tensor of any shape. Normalization runs along the
            axes given at construction.
        :type inputs: keras.KerasTensor
        :param training: Training-mode flag. Unused; the layer behaves the same
            in both modes and the argument is kept for API compatibility.
        :type training: Optional[bool]

        :return: Normalized tensor, same shape and dtype as ``inputs``.
        :rtype: keras.KerasTensor
        """
        # Store original dtype for casting back
        out_dtype = inputs.dtype

        # Statistics dtype: float32 at minimum for numerical stability under
        # mixed precision, and float64 when the layer really is float64. A
        # hardcoded "float32" here runs the statistics in float32 under a float64
        # policy: on the float64 input [[1e8+1, 1e8+2, 1e8+3, 1e8+4]] float32
        # statistics return exactly [[1, 1, 1, 1]] (centered: [[0, 0, 0, 0]]) and
        # float64 ones keep the entries apart (test_statistics_follow_the_dtype_policy).
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        if self._CENTER:
            x_stat = x_stat - keras.ops.mean(x_stat, axis=self.axis, keepdims=True)

        # Compute RMS: sqrt(mean(x²) + ε)
        mean_square = keras.ops.mean(
            keras.ops.square(x_stat),
            axis=self.axis,
            keepdims=True
        )

        # Add epsilon for numerical stability and compute RMS
        rms = keras.ops.sqrt(mean_square + self.epsilon)

        # Normalize by RMS
        normalized = x_stat / rms

        # Apply learnable scale if enabled
        if self.use_scale:
            scale = self.scale
            if self._broadcast_shape is not None:
                # Non-trailing normalization axes only: the stored weight shape is
                # not broadcast-compatible with the input, so give it explicit 1s
                # at the unnormalized axes here rather than in build()
                # (DECISION plan-2026-08-25T195813-d5a035ab/D-004). Measured:
                # axis=1 on a (2, 4, 8) input stores (4,) and reshapes to (1, 4, 1).
                # The cast keeps the multiply in stat_dtype: under mixed_float16
                # the weight reads float16, and a reshaped float16 tensor times
                # the float32 `normalized` raised "cannot compute Mul".
                scale = keras.ops.cast(
                    keras.ops.reshape(scale, self._broadcast_shape), stat_dtype
                )
            if self._UNIT_OFFSET:
                # The gain is 1 + scale, formed in stat_dtype like the HF source's
                # `output * (1.0 + self.weight.float())`.
                scale = 1.0 + keras.ops.cast(scale, stat_dtype)
            normalized = normalized * scale

        # Cast back to original dtype
        return keras.ops.cast(normalized, out_dtype)

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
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
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "epsilon": float(self.epsilon),
            "use_scale": self.use_scale,
            "scale_initializer": keras.initializers.serialize(self.scale_initializer),
        })
        return config

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.norms.rms_norm")
class RMSNorm(_RMSNormBase):
    """Normalize by the root mean square, then apply an optional learnable scale.

    Computes ``rms = sqrt(mean(x ** 2) + epsilon)`` over ``axis`` and returns
    ``(x / rms) * scale``. The mean is never subtracted, so the layer runs one
    reduction over the normalization axes where LayerNorm runs two. ``scale`` is
    a trainable weight when ``use_scale=True``. The output has the same shape and
    dtype as the input.

    The output RMS is ``sqrt(m / (m + epsilon))`` with ``m = mean(x ** 2)``, so
    it is 1 only while ``m`` is far above ``epsilon``. On a ``(4, 64)`` input at
    ``epsilon=1e-6`` it is 1 to float32 rounding at input scale 1 and well below
    1 at input scale 1e-3; the value there depends on the draw, the closed form
    above does not.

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

    :param axis: Axis or axes reduced by the RMS statistic. The default -1
        reduces the last dimension. Pass a tuple for multi-axis normalization,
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
    :type scale_initializer: Union[str, keras.initializers.Initializer]
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar axis: The configured normalization axis or axes.
    :vartype axis: Union[int, Tuple[int, ...]]
    :ivar epsilon: The configured numerical constant.
    :vartype epsilon: float
    :ivar use_scale: Whether a ``scale`` weight is created.
    :vartype use_scale: bool
    :ivar scale_initializer: The resolved initializer for ``scale``.
    :vartype scale_initializer: keras.initializers.Initializer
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
        from dl_techniques.layers.norms import RMSNorm

        x = keras.random.normal((4, 16, 64))
        y = RMSNorm(axis=-1)(x)
    """

    _CENTER = False

# ---------------------------------------------------------------------
