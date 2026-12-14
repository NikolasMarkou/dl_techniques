"""Convolutional Kolmogorov-Arnold Network layer, built by :class:`KANvolution`.

The Kolmogorov-Arnold representation theorem says any multivariate continuous
function can be written as a sum of univariate functions. KANs apply that
idea to neural networks by replacing a fixed activation with a learnable
univariate function per connection, built from B-splines. This layer moves
that idea into a convolution: each kernel tap gets its own learnable
function, combining a B-spline interpolation with a SiLU term,
``K(x) = w_spline * B(x) + w_silu * SiLU(x)``, instead of a fixed kernel
weight and activation.

The B-spline uses linear interpolation over a fixed grid in ``[-1, 1]``;
input taps are squashed into that range with ``tanh`` before the basis is
computed. The per-tap basis tensor is
``(batch, out_h, out_w, kernel_h*kernel_w*channels, grid_size + 1)``, so
memory scales with ``grid_size`` — keep it small on large inputs.

References:
    - Bodner et al., 2024. Convolutional Kolmogorov-Arnold Networks.
    - Liu et al., 2024. KAN: Kolmogorov-Arnold Networks.
    - Kolmogorov, A. N., 1957. On the Representation of Continuous Functions.
"""

import keras
import numpy as np
from typing import Tuple, Optional, Union, Any, Dict, Callable

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.initializers import seeded_initializers
from dl_techniques.utils.logger import logger
from dl_techniques.utils.tensors import canonical_binary_input_shape
from dl_techniques.layers.activations.common import resolve_activation, serialize_activation
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.structured_linear.kanvolution")
class KANvolution(keras.layers.Layer):
    """Convolution layer whose per-tap activation is a learnable B-spline
    combined with SiLU, instead of a fixed kernel weight and activation.

    Computes ``K(x) = w_spline * B(x) + w_silu * SiLU(x)`` per tap, where
    ``B(x)`` is a linear B-spline over a fixed grid in ``[-1, 1]`` and
    ``x`` is the tap value squashed into that range by ``tanh``.

    Architecture:

    .. code-block:: text

        ┌─────────────────────────────────────────────────┐
        │  Input [batch, height, width, channels]         │
        └────────────────────┬────────────────────────────┘
                             ▼
        ┌─────────────────────────────────────────────────┐
        │  Patch Extraction: extract kernel-sized patches │
        └────────────────────┬────────────────────────────┘
                             ▼
        ┌─────────────────────────────────────────────────┐
        │  KAN Transformation                             │
        │  ┌──────────────────┬──────────────────────┐    │
        │  │  B-spline: Σ Nᵢ(x)·cᵢ │  SiLU: x·σ(x)   │    │
        │  └──────────┬───────┴──────────┬───────────┘    │
        │             ▼                  ▼                │
        │     w_spline·B(x)    +    w_silu·SiLU(x)        │
        └────────────────────┬────────────────────────────┘
                             ▼
        ┌─────────────────────────────────────────────────┐
        │  Convolution: apply transformed kernels         │
        └────────────────────┬────────────────────────────┘
                             ▼
        ┌──────────────────────────────────────────────────┐
        │  Bias Addition (optional) + Activation (optional)│
        └────────────────────┬─────────────────────────────┘
                             ▼
        ┌─────────────────────────────────────────────────┐
        │  Output [batch, new_height, new_width, filters] │
        └─────────────────────────────────────────────────┘

    :param filters: Number of output filters/channels. Must be positive.
    :type filters: int
    :param kernel_size: Spatial size of convolution kernel.
    :type kernel_size: Union[int, Tuple[int, int]]
    :param grid_size: Number of B-spline INTERVALS. The grid holds
        ``grid_size + 1`` knots and ``control_points`` holds ``grid_size + 1``
        coefficients per tap, so the weight's last axis is ``grid_size + 1``.
        Higher values allow more complex activation shapes. Must be > 1.
        Defaults to 16.
    :type grid_size: int
    :param strides: Stride length of convolution. Values > 1 reduce output size.
        Defaults to (1, 1).
    :type strides: Union[int, Tuple[int, int]]
    :param padding: Either 'valid' or 'same' (case-insensitive). Defaults to 'same'.
    :type padding: str
    :param dilation_rate: Dilation rate for convolution. Values > 1 create
        dilated/atrous convolution. Incompatible with strides > 1. Defaults to (1, 1).
    :type dilation_rate: Union[int, Tuple[int, int]]
    :param activation: Optional activation function applied after convolution.
        Can be string name or callable. None means linear. Defaults to None.
    :type activation: Optional[Union[str, Callable]]
    :param use_bias: Whether to add learnable bias vector to outputs. Defaults to True.
    :type use_bias: bool
    :param kernel_initializer: Initializer for the two kernel weights,
        ``w_spline`` and ``w_silu``. Defaults to 'glorot_uniform'. ``build()``
        draws each from its own initializer, so a RANDOM SEEDLESS instance
        yields independent draws at both sites, and each draw is made in Keras'
        ``(kh, kw, C, F)`` layout and transposed into the
        ``(F, C, kh, kw)`` storage layout, because the fan-based initializers
        read the LAST TWO axes as fan-in and fan-out. ``control_points`` has its
        own argument.
        Differing shapes are NOT what makes two sites independent: one shared
        seedless instance replays the same underlying sample at every site, so
        a shorter draw comes out as a longer draw's prefix up to the fan-based
        scale (measured on this backend for every shape pair tried; the durable
        mechanism is the replayed seed, and the prefix relation is how the
        stateless RNG realises it). Three exemptions, all correct behaviour: a
        caller-supplied SEEDED instance (e.g. ``GlorotUniform(seed=7)``) --
        cloning reproduces an explicit seed deliberately and by contract
        (``dl_techniques.initializers.clone_initializer``), so every site draws
        what the shared instance would have drawn; a DETERMINISTIC initializer
        (``'zeros'``, ``'ones'``, ``Constant``, and ``Identity`` where the
        weight is 2-D) -- it holds no random state, so every site is
        bit-identical and that is what it is meant to do; and a CUSTOM
        initializer whose ``get_config()``/``from_config()`` round trip raises
        -- ``clone_initializer`` then falls back to ``copy.deepcopy``, which
        copies the already-resolved seed rather than drawing a new one
        (measured: a deepcopy of a seedless glorot_uniform draws
        bit-identically), so such a site can silently stay tied. For
        reproducibility WITHOUT the tie, pass ``seed`` with a string or dict
        initializer: each site then gets its own derived seed. Leaving this
        argument seedless and calling ``keras.utils.set_random_seed()`` also
        keeps the sites independent, but pins the process rather than the
        layer.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param bias_initializer: Initializer for bias vector. Defaults to 'zeros'.
        There is a single bias site, so nothing can alias against it and it is
        not cloned.
    :type bias_initializer: Union[str, keras.initializers.Initializer]
    :param kernel_regularizer: Optional regularizer applied to all kernel weights.
    :type kernel_regularizer: Optional[keras.regularizers.Regularizer]
    :param bias_regularizer: Optional regularizer applied to bias vector.
    :type bias_regularizer: Optional[keras.regularizers.Regularizer]
    :param activity_regularizer: Optional regularizer applied to layer output.
    :type activity_regularizer: Optional[keras.regularizers.Regularizer]
    :param control_points_initializer: Initializer for the B-spline
        coefficients. Defaults to ``'random_normal'`` (stddev 0.05), a small
        normal: the coefficients are interpolated by a basis that sums to one,
        so the spline branch is ``w_spline`` times a weighted average of them
        and a fan-scaled draw left it about 1e-4 at init. It takes its own
        stream of ``seed``, separate from the kernel sites.
    :type control_points_initializer: Union[str, keras.initializers.Initializer]
    :param seed: Seeds every random quantity this layer creates at build:
        with a string or dict ``kernel_initializer``, ``control_points``,
        ``w_spline`` and ``w_silu`` each get their own seed derived from this
        one, so the three sites stay independent and two constructions agree.
        An initializer INSTANCE takes the clone path and keeps its own seed, by
        contract. ``None`` (the default) leaves every site seedless.
        Defaults to ``None``.
    :type seed: Optional[int]
    :param kwargs: Additional arguments for Layer base class.

    .. note::

        **``padding='same'`` feeds zeros through the spline.** A padded tap is
        a real zero, and ``B(tanh(0))`` is not zero, so every missing border tap
        contributes a learned constant rather than nothing. A plain convolution
        has no such term.

    """

    def __init__(
        self,
        filters: int,
        kernel_size: Union[int, Tuple[int, int]],
        grid_size: int = 16,
        strides: Union[int, Tuple[int, int]] = (1, 1),
        padding: str = 'same',
        dilation_rate: Union[int, Tuple[int, int]] = (1, 1),
        activation: Optional[Union[str, Callable]] = None,
        use_bias: bool = True,
        kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
        bias_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
        kernel_regularizer: Optional[keras.regularizers.Regularizer] = None,
        bias_regularizer: Optional[keras.regularizers.Regularizer] = None,
        activity_regularizer: Optional[keras.regularizers.Regularizer] = None,
        seed: Optional[int] = None,
        control_points_initializer: Union[str, keras.initializers.Initializer] = "random_normal",
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        if filters <= 0:
            raise ValueError(f"filters must be positive, got {filters}")
        if grid_size <= 1:
            raise ValueError(f"grid_size must be > 1, got {grid_size}")

        self.filters = filters
        self.kernel_size = self._normalize_kernel_size(kernel_size)
        self.grid_size = grid_size
        self.strides = self._normalize_tuple(strides, 2, 'strides')
        self.padding = padding.lower()
        self.dilation_rate = self._normalize_tuple(dilation_rate, 2, 'dilation_rate')
        self.activation = resolve_activation(activation)
        self.use_bias = use_bias
        self.seed = seed
        self._is_identity_activation = self.activation is keras.activations.linear

        # The arguments as the caller gave them, kept for ``seeded_initializers``.
        # The resolved instances below are what ``get_config`` serializes, so a
        # derived per-site seed never reaches the config.
        self._kernel_initializer_spec = kernel_initializer
        self._control_points_initializer_spec = control_points_initializer
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.control_points_initializer = keras.initializers.get(
            control_points_initializer
        )
        self.bias_initializer = keras.initializers.get(bias_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.bias_regularizer = keras.regularizers.get(bias_regularizer)
        self.activity_regularizer = keras.regularizers.get(activity_regularizer)

        if self.padding not in ('valid', 'same'):
            raise ValueError(f"padding must be 'valid' or 'same', got {padding}")

        if any(s > 1 for s in self.strides) and any(d > 1 for d in self.dilation_rate):
            raise ValueError(
                f"strides > 1 is not supported in conjunction with dilation_rate > 1. "
                f"Received: strides={self.strides} and dilation_rate={self.dilation_rate}"
            )

        self.control_points = None
        self.w_spline = None
        self.w_silu = None
        self.bias = None
        self.grid = None
        self._input_channels = None

    def _normalize_kernel_size(self, kernel_size: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
        """Normalize kernel size to tuple format with validation.

        :param kernel_size: Kernel size as int or tuple.
        :type kernel_size: Union[int, Tuple[int, int]]
        :return: Normalized kernel size tuple.
        :rtype: Tuple[int, int]
        """
        if isinstance(kernel_size, int):
            if kernel_size <= 0:
                raise ValueError(f"kernel_size must be positive, got {kernel_size}")
            return (kernel_size, kernel_size)

        if not isinstance(kernel_size, (list, tuple)) or len(kernel_size) != 2:
            raise ValueError(f"kernel_size must be int or tuple of 2 ints, got {kernel_size}")

        if any(k <= 0 for k in kernel_size):
            raise ValueError(f"kernel_size values must be positive, got {kernel_size}")

        return tuple(kernel_size)

    def _normalize_tuple(
        self,
        value: Union[int, Tuple[int, int]],
        n: int,
        name: str
    ) -> Tuple[int, int]:
        """Normalize tuple parameters with validation.

        :param value: Value to normalize.
        :type value: Union[int, Tuple[int, int]]
        :param n: Expected tuple length.
        :type n: int
        :param name: Parameter name for error messages.
        :type name: str
        :return: Normalized tuple.
        :rtype: Tuple[int, int]
        """
        if isinstance(value, int):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
            return tuple([value] * n)

        if not isinstance(value, (list, tuple)) or len(value) != n:
            raise ValueError(f"{name} must be int or tuple of {n} ints, got {value}")

        if any(v <= 0 for v in value):
            raise ValueError(f"{name} values must be positive, got {value}")

        return tuple(value)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the layer's weights including B-spline control points and combination weights.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        """
        input_shape = canonical_binary_input_shape(input_shape)
        logger.info(f"Building KANvolution layer with input shape: {input_shape}")

        if len(input_shape) != 4:
            raise ValueError(f"Expected 4D input shape, got {input_shape}")

        input_channels = input_shape[-1]
        if input_channels is None:
            raise ValueError("Input channels dimension must be defined")
        self._input_channels = input_channels

        # DECISION plan-2026-09-07T161712-985e4d31/D-003 (corrected by D-009):
        # control_points, w_spline and w_silu each draw from their OWN
        # initializer, never from the bare attribute. One seedless Keras 3
        # initializer instance self-assigns a seed at construction and replays
        # THE SAME UNDERLYING SAMPLE at every later site; w_spline and w_silu
        # are both (filters, input_channels, *kernel_size) and came out
        # bit-identical (measured max|diff| == 0.0 at the library default) even
        # though they weight two different basis functions of
        # K(x) = w_spline * B(x) + w_silu * SiLU(x).
        #
        # What is NOT the criterion: matching SHAPES. An earlier revision left
        # control_points on the shared instance because its rank-5 shape "can
        # never coincide" with the rank-4 pair. MEASUREMENT REFUTES THAT: one
        # shared seedless glorot_uniform drawing (8, 4, 3, 3, 7) and then
        # (8, 4, 3, 3) -- the exact pre-fix order here -- gives Pearson
        # r = 0.999999999999998 between the second draw and the first's
        # flattened prefix, differing only by the fan-based scale sqrt(5).
        #
        # ``seeded_initializers`` derives one seed per site from this layer's
        # ``seed``, so the three sites are independent AND the build is
        # reproducible; with ``seed=None`` it returns three clones, which is
        # the pre-existing behaviour. Three exemptions survive, all correct
        # behaviour and none a defect: a caller-supplied SEEDED instance
        # replays by contract; a DETERMINISTIC initializer is identical at
        # every site; and a CUSTOM initializer whose get_config()/from_config()
        # round trip raises falls back to deepcopy and can stay tied. See
        # decisions.md D-003 and D-009.
        spline_initializer, silu_initializer = seeded_initializers(
            self._kernel_initializer_spec, self.seed, 2
        )
        # ``control_points`` is fed by its own argument, so it takes a second
        # stream of the same ``seed``: one call would hand it the kernel sites'
        # numbers.
        control_initializer = seeded_initializers(
            self._control_points_initializer_spec, self.seed, 1, stream=1
        )[0]

        self.control_points = self.add_weight(
            name='control_points',
            shape=(self.filters, input_channels, *self.kernel_size, self.grid_size + 1),
            initializer=control_initializer,
            regularizer=self.kernel_regularizer,
            trainable=True,
        )

        # Drawn in Keras' ``(kh, kw, C, F)`` layout and transposed into the
        # storage layout, because the fan-based initializers read the LAST TWO
        # axes as fan-in and fan-out.
        self.w_spline = self.add_weight(
            name='w_spline',
            shape=(self.filters, input_channels, *self.kernel_size),
            initializer=self._kernel_layout(spline_initializer),
            regularizer=self.kernel_regularizer,
            trainable=True,
        )

        self.w_silu = self.add_weight(
            name='w_silu',
            shape=(self.filters, input_channels, *self.kernel_size),
            initializer=self._kernel_layout(silu_initializer),
            regularizer=self.kernel_regularizer,
            trainable=True,
        )

        if self.use_bias:
            self.bias = self.add_weight(
                name='bias',
                shape=(self.filters,),
                initializer=self.bias_initializer,
                regularizer=self.bias_regularizer,
                trainable=True,
            )

        # Grid must come from an initializer, not add_weight+assign: a StatelessScope
        # build pass discards the assign, leaving every knot at 0. See decisions.md D-028.
        # np.linspace, not keras.ops.linspace: an ops tensor built here is scoped to the
        # symbolic build pass and raises when the initializer runs on the eager pass.
        grid_values = np.linspace(-1.0, 1.0, self.grid_size + 1, dtype='float32')
        self.grid = self.add_weight(
            name='grid',
            shape=(self.grid_size + 1,),
            initializer=lambda shape, dtype=None: keras.ops.cast(
                keras.ops.convert_to_tensor(grid_values), dtype or self.variable_dtype
            ),
            trainable=False,
        )

        logger.info("KANvolution layer built successfully")

        super().build(input_shape)

    def _kernel_layout(self, initializer):
        """Draw in Keras' ``(kh, kw, C, F)`` layout, store as ``(F, C, kh, kw)``.

        Keras' fan-based initializers read the LAST TWO axes as fan-in and
        fan-out. Stored as ``(filters, channels, kh, kw)``, ``glorot_uniform``
        computed its fans from ``kh`` and ``kw``: measured at
        ``filters = channels = 32``, 3x3, ``|w_silu|`` max was 0.031 where the
        true-fan limit is 0.102, and the output standard deviation was 0.098
        against 0.951 for a ``Conv2D`` with the same initializer.

        The value is computed INSIDE the initializer, never assigned after
        ``add_weight``: a parent's symbolic build runs in a ``StatelessScope``
        that discards such assignments.

        :param initializer: The initializer to draw from.
        :type initializer: keras.initializers.Initializer
        :return: A callable ``(shape, dtype) -> ndarray`` for ``add_weight``.
        :rtype: Callable
        """
        def draw(shape, dtype=None):
            dtype = dtype or self.variable_dtype
            filters, channels, kh, kw = shape
            drawn = initializer((kh, kw, channels, filters), dtype)
            # A tensor op, never a NumPy round trip: under a parent's symbolic
            # build the initializer's draw is itself a symbolic tensor, and
            # converting it to NumPy raises.
            return keras.ops.transpose(drawn, (3, 2, 0, 1))

        return draw

    def _compute_bspline_basis(self, x: keras.KerasTensor) -> keras.KerasTensor:
        """Compute linear B-spline basis functions for input values.

        Uses linear B-splines (degree 1) for computational efficiency while
        maintaining the learnable univariate function property of KANs.

        :param x: Input tensor values, should be normalized to [-1, 1] range.
        :type x: keras.KerasTensor
        :return: Basis function weights for each grid point.
        :rtype: keras.KerasTensor
        """
        x_clamped = keras.ops.clip(x, -1.0, 1.0)

        x_expanded = keras.ops.expand_dims(x_clamped, axis=-1)

        grid_expanded = keras.ops.expand_dims(self.grid, axis=0)
        distances = keras.ops.abs(x_expanded - grid_expanded)

        # Linear B-spline basis: weight = max(0, 1 - distance / spacing)
        grid_spacing = 2.0 / self.grid_size  # Spacing in [-1, 1] range
        weights = keras.ops.maximum(0.0, 1.0 - distances / grid_spacing)

        # The normalization is NOT dead code, and an audit that called it
        # redundant was measuring its own output: the RAW weights sum to
        # 1.0 at grid sizes 2, 16 and 32 over 200,000 samples but to
        # 0.99999994 (one ulp short) at grid_size 5, and dividing by the sum is
        # what puts them back on 1.0. ``1e-8`` is below float32's resolution at
        # 1.0, so it only guards a sum that is exactly zero.
        weight_sum = keras.ops.sum(weights, axis=-1, keepdims=True)
        return weights / (weight_sum + 1e-8)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Forward pass applying KAN transformation followed by convolution.

        Computes, per convolution tap, ``K(x) = w_spline * B(x) + w_silu * SiLU(x)``
        where ``B`` is the linear B-spline interpolation over ``control_points``
        and ``x`` is the tap value squashed into ``[-1, 1]`` by ``tanh``.

        :param inputs: Input tensor with shape (batch_size, height, width, channels).
        :type inputs: keras.KerasTensor
        :param training: Boolean indicating training mode (unused in this layer).
        :type training: Optional[bool]
        :return: Output tensor with shape (batch_size, new_height, new_width, filters).
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-08-22T035419-a11304c8/D-052: never simplify this to
        # keras.ops.conv(inputs, w_spline + w_silu) -- that skips the spline entirely.
        # The basis tensor's grid_size factor is inherent to a conv KAN. See decisions.md.
        num_taps = self.kernel_size[0] * self.kernel_size[1] * self._input_channels

        # Patches in the SAME (kernel_h, kernel_w, channels) tap order that the
        # weight reshapes below assume.
        patches = keras.ops.image.extract_patches(
            inputs,
            size=self.kernel_size,
            strides=self.strides,
            dilation_rate=self.dilation_rate,
            padding=self.padding,
        )

        # Normalize tap values into the spline's [-1, 1] grid domain. tanh is the
        # squashing the module docstring specifies, and it is what makes the
        # B-spline basis well defined for unbounded inputs.
        taps = keras.ops.tanh(patches)

        # (batch, out_h, out_w, num_taps, grid_size + 1)
        basis = self._compute_bspline_basis(taps)

        # Weights are stored (filters, channels, kernel_h, kernel_w[, grid]);
        # transpose to (filters, kernel_h, kernel_w, channels[, grid]) so that
        # flattening matches `extract_patches`' tap order exactly.
        w_spline_flat = keras.ops.reshape(
            keras.ops.transpose(self.w_spline, (0, 2, 3, 1)), (self.filters, num_taps)
        )
        w_silu_flat = keras.ops.reshape(
            keras.ops.transpose(self.w_silu, (0, 2, 3, 1)), (self.filters, num_taps)
        )
        control_flat = keras.ops.reshape(
            keras.ops.transpose(self.control_points, (0, 2, 3, 1, 4)),
            (self.filters, num_taps, self.grid_size + 1),
        )

        # w_spline * B(x) folded into one contraction: the per-tap spline
        # coefficients are `w_spline[f, m] * control_points[f, m, :]`.
        spline_coeffs = keras.ops.expand_dims(w_spline_flat, axis=-1) * control_flat
        spline_term = keras.ops.einsum('bhwmg,fmg->bhwf', basis, spline_coeffs)

        # w_silu * SiLU(x) on the same normalized taps.
        silu_term = keras.ops.einsum('bhwm,fm->bhwf', keras.ops.silu(taps), w_silu_flat)

        outputs = spline_term + silu_term

        if self.use_bias:
            outputs = keras.ops.add(outputs, self.bias)

        # Skipped when activation is the identity (resolve_activation(None)).
        if not self._is_identity_activation:
            outputs = self.activation(outputs)

        return outputs

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Compute output shape based on input shape and layer parameters.

        :param input_shape: Input tensor shape (batch_size, height, width, channels).
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple (batch_size, new_height, new_width, filters).
        :rtype: Tuple[Optional[int], ...]
        """
        input_shape = canonical_binary_input_shape(input_shape)
        if len(input_shape) != 4:
            raise ValueError(f"Expected 4D input shape, got {input_shape}")

        batch_size, height, width, _ = input_shape

        if self.padding == 'same':
            if height is not None:
                out_height = (height + self.strides[0] - 1) // self.strides[0]
            else:
                out_height = None

            if width is not None:
                out_width = (width + self.strides[1] - 1) // self.strides[1]
            else:
                out_width = None
        else:
            # The DILATED kernel is what the window spans: ``(k - 1) * d + 1``.
            # Ignoring the dilation declared 10x10 for a 12x12 input at
            # dilation 2 with a 3x3 kernel, and the layer returned 8x8.
            effective_h = (self.kernel_size[0] - 1) * self.dilation_rate[0] + 1
            effective_w = (self.kernel_size[1] - 1) * self.dilation_rate[1] + 1

            if height is not None:
                out_height = max(0, (height - effective_h) // self.strides[0] + 1)
            else:
                out_height = None

            if width is not None:
                out_width = max(0, (width - effective_w) // self.strides[1] + 1)
            else:
                out_width = None

        return (batch_size, out_height, out_width, self.filters)

    def get_config(self) -> Dict[str, Any]:
        """Return configuration for serialization.

        :return: Dictionary containing all layer configuration parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'grid_size': self.grid_size,
            'strides': self.strides,
            'padding': self.padding,
            'dilation_rate': self.dilation_rate,
            'activation': serialize_activation(self.activation),
            'use_bias': self.use_bias,
            'kernel_initializer': keras.initializers.serialize(self.kernel_initializer),
            'control_points_initializer': keras.initializers.serialize(
                self.control_points_initializer
            ),
            'bias_initializer': keras.initializers.serialize(self.bias_initializer),
            'kernel_regularizer': keras.regularizers.serialize(self.kernel_regularizer),
            'bias_regularizer': keras.regularizers.serialize(self.bias_regularizer),
            'activity_regularizer': keras.regularizers.serialize(self.activity_regularizer),
            'seed': self.seed,
        })
        return config

# ---------------------------------------------------------------------
