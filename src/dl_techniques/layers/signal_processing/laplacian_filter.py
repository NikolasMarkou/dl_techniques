"""
Laplacian edge filters and an invertible Laplacian pyramid level.

``LaplacianFilter`` finds edges with a Difference of Gaussians: it blurs the
input and subtracts the blur from the original,

    laplacian = scale_factor * (blurred - input)

which gives a bright spot a negative response. Strictly, one Gaussian minus the
identity is a Gaussian-minus-identity residual, not a difference of two
Gaussians; the ``'dog'`` method name is public API and is kept for that
reason. ``AdvancedLaplacianFilter`` reaches a Laplacian-like operator three
ways: that residual, a convolution with a Laplacian of Gaussian kernel, or a
convolution with a small fixed stencil. ``sigma`` is a standard deviation in
pixels in the first two (before truncation to ``kernel_size``), so both
describe the same blur scale, but the three still differ in overall magnitude:
blur minus input is about ``sigma^2 / 2`` times the Laplacian, the Laplacian of
Gaussian kernel here is scale-normalized (``sigma^2`` times it), and the
stencil is the bare Laplacian. So the Laplacian of Gaussian output approaches
twice the Difference of Gaussians output on smooth input as ``kernel_size``
grows (measured 1.96x at (9, 9), 1.6x at the default (5, 5), where truncation
cuts the Gaussian short). Both edge filters mirror the border instead of
zero-padding it, so a constant image gives a zero response everywhere, as long
as the input is at least half the kernel wide (otherwise, or with a stride above
1 on a dynamic axis, they fall back to zero padding and log a warning).
``LaplacianPyramidLevel`` does something different. It splits an image into a
downsampled low band and a same-resolution high band, and adding the two back
reconstructs the input to float precision, because the high band is defined as
the difference rather than estimated.

No kernel here is learned; each one comes from a formula. The blur inside
``LaplacianPyramidLevel`` can be made trainable and is not by default. Both edge
filters hold the blur at stride ``(1, 1)`` so the subtraction lines up, so
``strides`` changes the output shape only for the ``'log'`` and ``'kernel'``
methods. An inert argument with a non-default value logs one warning per
argument name per process; its docstring line starts with ``Inert:``.
"""

import keras
import numpy as np
from typing import Tuple, Union, List, Optional, Any, Dict, Literal

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .gaussian_filter import GaussianFilter, symmetric_same_pad
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.logger import warn_once

from ._args import (
    as_bool,
    as_int_pair,
    as_number,
    as_sigma_pair,
    is_default_initializer,
    warn_inert_argument,
)

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.signal_processing.laplacian_filter")
class LaplacianFilter(keras.layers.Layer):
    """Highlight edges with a Difference of Gaussians.

    The layer blurs the input with a :class:`GaussianFilter` and returns
    ``scale_factor * (blurred - input)``. The blur runs at stride ``(1, 1)``
    whatever ``strides`` says, so the two operands of the subtraction have the
    same shape and the output matches the input. Nothing here is trainable; the
    Gaussian kernel comes from ``sigma`` and ``kernel_size``.

    This layer is channels-last only: it reads ``input_shape[-1]`` itself and
    pins its inner :class:`GaussianFilter` to ``channels_last``, whatever the
    global ``keras.config.image_data_format()`` says.

    Architecture:

    .. code-block:: text

                   input [B, H, W, C]
                            │
              ┌─────────────┤
              │             ▼
              │   ┌───────────────────┐
              │   │ GaussianFilter    │
              │   │  strides (1, 1)   │
              │   └─────────┬─────────┘
              │             ▼
              │   ┌───────────────────┐
              └──►│ scale * (blur - x)│
                  └─────────┬─────────┘
                            ▼
                   output [B, H, W, C]

    :param kernel_size: Height and width of the 2D kernel. Must be positive odd
        integers. Defaults to ``(5, 5)``.
    :type kernel_size: Tuple[int, int]
    :param strides: Inert: kept for configuration symmetry and serialization.
        The blur always runs at ``(1, 1)``, so this does not change the output
        shape. Defaults to ``(1, 1)``.
    :type strides: Union[Tuple[int, int], List[int]]
    :param sigma: Standard deviation of the Gaussian in pixels. A float applies
        to both axes; a pair is ``(sigma_h, sigma_w)``. ``None`` or a
        non-positive value uses ``(1.0, 1.0)``.
    :type sigma: Optional[Union[float, Tuple[float, float]]]
    :param scale_factor: Multiplier on the Laplacian response. Defaults to
        ``1.0``.
    :type scale_factor: float
    :param kernel_initializer: Inert: stored and serialized, but no weight is
        created from it.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param kernel_regularizer: Inert: stored and serialized; no weights to
        regularize.
    :type kernel_regularizer: Optional[keras.regularizers.Regularizer]
    :param kwargs: Additional ``Layer`` base-class arguments.

    :Input shape: 4D tensor ``(batch_size, height, width, channels)``.
    :Output shape: ``(batch_size, height, width, channels)``, unchanged.

    :raises ValueError: If ``kernel_size`` is not length 2 or has an entry that
        is not a positive odd integer, or ``sigma`` is neither a number nor a
        length-2 sequence.
    """

    def __init__(
        self,
        kernel_size: Tuple[int, int] = (5, 5),
        strides: Union[Tuple[int, int], List[int]] = (1, 1),
        sigma: Optional[Union[float, Tuple[float, float]]] = 1.0,
        scale_factor: float = 1.0,
        kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
        kernel_regularizer: Optional[keras.regularizers.Regularizer] = None,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        # An even kernel is not centred on a pixel, so ``blurred - input``
        # would compare samples half a pixel apart.
        self.kernel_size = as_int_pair(
            kernel_size, "kernel_size", odd=True, layer="LaplacianFilter"
        )
        self.strides = as_int_pair(strides, "strides", layer="LaplacianFilter")
        self.scale_factor = scale_factor
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)

        self.sigma = as_sigma_pair(
            sigma, "sigma", default=(1.0, 1.0), layer="LaplacianFilter"
        )

        if self.strides != (1, 1):
            warn_inert_argument(
                "LaplacianFilter", "strides",
                "does not change the output shape (the blur always runs at (1, 1))",
            )
        if not is_default_initializer(kernel_initializer, "glorot_uniform"):
            warn_inert_argument(
                "LaplacianFilter", "kernel_initializer",
                "creates no weight (the blur kernel comes from sigma and kernel_size)",
            )
        if kernel_regularizer is not None:
            warn_inert_argument(
                "LaplacianFilter", "kernel_regularizer",
                "regularizes nothing (the layer owns no weight)",
            )

        # Strides fixed to (1, 1) so the blurred output matches the input shape.
        self.gaussian_filter = GaussianFilter(
            kernel_size=self.kernel_size,
            strides=(1, 1),
            sigma=self.sigma,
            # DECISION plan-2026-09-18T211047-6ac2fa02/D-002: mirrored border, so
            # a constant image has a zero Laplacian. LaplacianPyramidLevel keeps
            # 'same' on purpose (exact merge, trained checkpoints).
            padding="symmetric",
            data_format="channels_last",
            name="gaussian_filter"
        )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the Gaussian sub-layer. This layer creates no weights.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        """
        if not self.gaussian_filter.built:
            self.gaussian_filter.build(input_shape)

        self.input_spec = keras.layers.InputSpec(ndim=4)

        super().build(input_shape)

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply the Laplacian filter to the input tensor.

        :param inputs: Input tensor of shape ``[batch_size, height, width, channels]``.
        :type inputs: keras.KerasTensor
        :return: Tensor with highlighted edges, same shape as input.
        :rtype: keras.KerasTensor
        """
        blurred = self.gaussian_filter(inputs)

        # The order is blurred minus original, matching the standard Laplacian
        # operator, which gives a bright spot a negative response.
        laplacian = keras.ops.multiply(
            self.scale_factor,
            keras.ops.subtract(blurred, inputs)
        )

        return laplacian

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Compute the output shape.

        :param input_shape: Shape tuple of the input.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple (same as input).
        :rtype: Tuple[Optional[int], ...]
        """
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the config dictionary for the layer.

        :return: Dictionary containing configuration parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "kernel_size": self.kernel_size,
            "strides": self.strides,
            "sigma": self.sigma,
            "scale_factor": self.scale_factor,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "kernel_regularizer": keras.regularizers.serialize(self.kernel_regularizer)
        })
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.signal_processing.laplacian_filter")
class AdvancedLaplacianFilter(keras.layers.Layer):
    """Highlight edges through one of three Laplacian implementations.

    ``'dog'`` blurs and subtracts, as :class:`LaplacianFilter` does. ``'log'``
    convolves with a Laplacian of Gaussian kernel built from ``sigma`` and
    ``kernel_size``. ``'kernel'`` convolves with the 3x3 stencil when
    ``kernel_size`` is ``(3, 3)``, and falls back to the same Laplacian of
    Gaussian kernel for any other size. The convolution is depthwise, so
    channels stay separate, and every kernel is fixed.

    This layer is channels-last only: it reads ``input_shape[-1]`` itself and
    pins its inner :class:`GaussianFilter` to ``channels_last``, whatever the
    global ``keras.config.image_data_format()`` says.

    Architecture:

    .. code-block:: text

                           input [B, H, W, C]
                                    │
                ┌───────────────────┬───────────────────┐
                ▼                   ▼                   ▼
              'dog'               'log'             'kernel'
        ┌────────────────┐  ┌────────────────┐  ┌────────────────┐
        │ blur, then     │  │ depthwise conv │  │ depthwise conv │
        │  blur - input  │  │  LoG kernel    │  │  3x3 stencil   │
        │  strides (1,1) │  │  uses strides  │  │  uses strides  │
        └───────┬────────┘  └───────┬────────┘  └───────┬────────┘
                └───────────────────┬───────────────────┘
                                    ▼
                    ┌───────────────────────────────┐
                    │ scale_factor * result         │
                    └───────────────┬───────────────┘
                                    ▼
                          output [B, H', W', C]

    H' and W' equal H and W unless ``'log'`` or ``'kernel'`` runs with a stride
    above 1.

    :param method: ``'dog'``, ``'log'``, or ``'kernel'``. Defaults to ``'dog'``.
        ``'kernel'`` is the 3x3 stencil only at ``kernel_size == (3, 3)``; at
        any other size it IS ``'log'``, and logs a warning saying so.
    :type method: Literal['dog', 'log', 'kernel']
    :param kernel_size: Height and width of the 2D kernel. Must be positive odd
        integers. Defaults to ``(5, 5)``.
    :type kernel_size: Tuple[int, int]
    :param strides: Convolution strides. Read only by ``'log'`` and
        ``'kernel'``; Inert under ``'dog'``, whose blur is pinned to ``(1, 1)``.
        Defaults to ``(1, 1)``.
    :type strides: Union[Tuple[int, int], List[int]]
    :param sigma: Standard deviation of the Gaussian in pixels; must be
        positive. A float applies to both axes; a pair is ``(sigma_h,
        sigma_w)``. Defaults to ``1.0``. Inert under ``'kernel'`` at
        ``kernel_size == (3, 3)``, which uses the fixed stencil.
    :type sigma: Union[float, Tuple[float, float]]
    :param scale_factor: Multiplier on the Laplacian response. Defaults to
        ``1.0``.
    :type scale_factor: float
    :param kernel_initializer: Inert: stored and serialized, but no weight is
        created from it.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param kernel_regularizer: Inert: stored and serialized; no weights to
        regularize.
    :type kernel_regularizer: Optional[keras.regularizers.Regularizer]
    :param kwargs: Additional ``Layer`` base-class arguments.

    :Input shape: 4D tensor ``(batch_size, height, width, channels)``, with the
        channel count known at build time.
    :Output shape: ``(batch_size, height, width, channels)`` for ``'dog'``,
        otherwise the stride-reduced spatial size with ``'same'`` padding.

    :raises ValueError: If ``method`` is not one of the three names, if
        ``kernel_size`` is not length 2, if ``sigma`` is neither a positive
        number nor a length-2 sequence of positive numbers, or, at build time,
        if the channel axis is undefined.
    """

    def __init__(
        self,
        method: Literal['dog', 'log', 'kernel'] = 'dog',
        kernel_size: Tuple[int, int] = (5, 5),
        strides: Union[Tuple[int, int], List[int]] = (1, 1),
        sigma: Union[float, Tuple[float, float]] = 1.0,
        scale_factor: float = 1.0,
        kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
        kernel_regularizer: Optional[keras.regularizers.Regularizer] = None,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        if method not in ['dog', 'log', 'kernel']:
            raise ValueError(f"Method '{method}' not supported. Use 'dog', 'log', or 'kernel'.")

        self.method = method
        self.kernel_size = as_int_pair(
            kernel_size, "kernel_size", odd=True, layer="AdvancedLaplacianFilter"
        )
        self.strides = as_int_pair(strides, "strides", layer="AdvancedLaplacianFilter")
        self.scale_factor = scale_factor
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)

        # No legacy fallback: the Laplacian of Gaussian kernel divides by sigma
        # squared, so a non-positive sigma has nothing to fall back to.
        self.sigma = as_sigma_pair(sigma, "sigma", layer="AdvancedLaplacianFilter")

        if not is_default_initializer(kernel_initializer, "glorot_uniform"):
            warn_inert_argument(
                "AdvancedLaplacianFilter", "kernel_initializer",
                "creates no weight (every kernel is fixed)",
            )
        if kernel_regularizer is not None:
            warn_inert_argument(
                "AdvancedLaplacianFilter", "kernel_regularizer",
                "regularizes nothing (the layer owns no weight)",
            )

        if self.method == "kernel" and self.kernel_size == (3, 3):
            if self.sigma != (1.0, 1.0):
                warn_inert_argument(
                    "AdvancedLaplacianFilter", "sigma",
                    "is not read by the 3x3 stencil",
                )
        elif self.method == "kernel":
            # Not a fallback the caller asked for: at any size other than
            # (3, 3) the stencil does not exist, so 'kernel' IS 'log'.
            warn_once(
                f"AdvancedLaplacianFilter: method='kernel' at kernel_size "
                f"{self.kernel_size} convolves with the Laplacian of Gaussian "
                "kernel, exactly as method='log' does; the 3x3 stencil is used "
                "only at kernel_size (3, 3)."
            )
        elif self.method == "dog" and self.strides != (1, 1):
            warn_inert_argument(
                "AdvancedLaplacianFilter", "strides",
                "does not change the output shape under method='dog' (the blur "
                "always runs at (1, 1))",
            )

        if self.method == 'dog':
            # Stride (1, 1) keeps the blur the same shape as the input, which
            # the subtraction needs.
            self.gaussian_filter = GaussianFilter(
                kernel_size=self.kernel_size,
                strides=(1, 1),
                sigma=self.sigma,
                padding="symmetric",
                data_format="channels_last",
                name="gaussian_filter"
            )
        else:
            self.gaussian_filter = None

        # Deferred to build(), where the channel count is known.
        self.filter_kernel = None

    def _create_laplacian_kernel(self, channels: int) -> np.ndarray:
        """Create a discrete Laplacian kernel.

        :param channels: Number of input channels.
        :type channels: int
        :return: Laplacian kernel array of shape ``(kh, kw, channels, 1)``.
        :rtype: np.ndarray
        """
        # ``tuple`` because a deserialized ``kernel_size`` may be a list.
        if tuple(self.kernel_size) == (3, 3):
            kernel_2d = np.array([
                [0, 1, 0],
                [1, -4, 1],
                [0, 1, 0]
            ], dtype=np.float32)
        else:
            # No fixed stencil exists at other sizes, so fall back to LoG.
            kernel_2d = self._create_log_kernel()

        kernel = np.zeros((*self.kernel_size, channels, 1), dtype=np.float32)
        for i in range(channels):
            kernel[:, :, i, 0] = kernel_2d

        return kernel

    def _create_log_kernel(self) -> np.ndarray:
        """Create a Laplacian of Gaussian (LoG) kernel.

        :return: LoG kernel as numpy array.
        :rtype: np.ndarray
        """
        # ``sigma`` is (sigma_h, sigma_w); ``y`` is the row axis, ``x`` the column.
        sigma_y, sigma_x = self.sigma
        height, width = self.kernel_size

        y, x = np.mgrid[-(height // 2):((height + 1) // 2), -(width // 2):((width + 1) // 2)]

        x_squared_norm = x ** 2 / (2 * sigma_x ** 2)
        y_squared_norm = y ** 2 / (2 * sigma_y ** 2)

        r_squared = x_squared_norm + y_squared_norm

        log_kernel = -1.0 / (np.pi * sigma_x * sigma_y) * (1.0 - r_squared) * np.exp(-r_squared)

        # A Laplacian must leave a constant image at zero, so the kernel is
        # recentred to sum to zero.
        log_kernel = log_kernel - np.mean(log_kernel)

        return log_kernel

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the sub-layer or the fixed kernel for the selected method.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If the channel axis of ``input_shape`` is ``None``.
        """
        channels = input_shape[-1]
        if channels is None:
            raise ValueError("Last dimension (channels) of input must be defined")

        if self.method == 'dog':
            if not self.gaussian_filter.built:
                self.gaussian_filter.build(input_shape)
        elif self.method == 'log':
            log_kernel = self._create_log_kernel().reshape(*self.kernel_size, 1, 1)
            # DECISION plan-2026-09-18T201158-0aaa1f30/D-008: do NOT turn this
            # back into a tensor (keras.ops.tile). One copy per channel, since
            # the convolution is depthwise. Kept as
            # a NumPy array, not a tensor: ``build`` may run inside a
            # ``tf.function`` (first call of a subclassed model), and a tensor
            # made there is out of scope in every later trace.
            self.filter_kernel = np.tile(
                log_kernel, (1, 1, channels, 1)
            ).astype(np.float32)
        else:
            self.filter_kernel = self._create_laplacian_kernel(channels)

        # The depthwise kernel is replicated per channel, so the channel count
        # is fixed once it is built.
        self.input_spec = keras.layers.InputSpec(ndim=4, axes={3: channels})

        super().build(input_shape)

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply the Laplacian filter to the input tensor.

        :param inputs: Input tensor of shape ``[batch_size, height, width, channels]``.
        :type inputs: keras.KerasTensor
        :return: Tensor with highlighted edges.
        :rtype: keras.KerasTensor
        """
        if self.method == 'dog':
            blurred = self.gaussian_filter(inputs)
            result = keras.ops.subtract(blurred, inputs)
            return keras.ops.multiply(self.scale_factor, result)
        else:
            # Mirror the border (zero padding would ring against a constant
            # image); fall back to zero padding only when the pad widths are
            # unknown (stride above 1 on a dynamic axis).
            padded = symmetric_same_pad(inputs, self.kernel_size, self.strides)
            conv_result = keras.ops.nn.depthwise_conv(
                inputs=inputs if padded is None else padded,
                kernel=keras.ops.convert_to_tensor(
                    self.filter_kernel, dtype=self.compute_dtype
                ),
                strides=self.strides,
                padding="same" if padded is None else "valid",
                # Channels-last only, whatever the global setting says.
                data_format="channels_last",
            )
            return keras.ops.multiply(self.scale_factor, conv_result)

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Compute the output shape.

        :param input_shape: Shape tuple of the input.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple.
        :rtype: Tuple[Optional[int], ...]
        """
        if self.method == 'dog':
            return input_shape

        # 'same' padding, so the spatial size is the stride-rounded input size.
        output_h = (
            None if input_shape[1] is None
            else (input_shape[1] + self.strides[0] - 1) // self.strides[0]
        )
        output_w = (
            None if input_shape[2] is None
            else (input_shape[2] + self.strides[1] - 1) // self.strides[1]
        )
        return input_shape[0], output_h, output_w, input_shape[3]

    def get_config(self) -> Dict[str, Any]:
        """Return the config dictionary for the layer.

        :return: Dictionary containing configuration parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "method": self.method,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
            "sigma": self.sigma,
            "scale_factor": self.scale_factor,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "kernel_regularizer": keras.regularizers.serialize(self.kernel_regularizer)
        })
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.signal_processing.laplacian_filter")
class LaplacianPyramidLevel(keras.layers.Layer):
    """Split one pyramid level into low and high bands, and merge them back.

    This layer is channels-last only: it reads ``input_shape[1]`` and
    ``input_shape[2]`` itself and pins its inner :class:`GaussianFilter` and
    ``UpSampling2D`` to ``channels_last``, whatever the global
    ``keras.config.image_data_format()`` says.

    The split blurs, downsamples by 2 to get the low band, upsamples that back
    and subtracts it from the input to get the high band. Because the high band
    is the difference rather than an estimate, ``merge(split(x))`` returns ``x``
    to float precision whatever the blur looks like. Both bands keep the
    channel count. Calling the layer returns the split.

    Kernel parity matters for the QUALITY of the split, not for its exactness.
    With an odd kernel at stride 2 and ``"same"`` padding, output sample ``i``
    is centred on input pixel ``2i + 1``, while bilinear upsampling with
    half-pixel centres places it at ``2i + 0.5``. The low band is therefore
    shifted by half a pixel before it is subtracted, and the high band picks up
    a first-derivative term. Measured on a unit-slope ramp (64x64, interior):
    the high band is ``-0.5`` for the default ``(5, 5)`` and ``0.0`` for
    ``(4, 4)`` and ``(6, 6)``. On a smooth sinusoid the high-band RMS is 0.083
    for ``(5, 5)`` against 0.038 and 0.042 for the even sizes, so the default
    puts about twice as much low-frequency content into the high band. Pass an
    EVEN ``blur_kernel_size`` when the band split matters; the default is kept
    at ``(5, 5)`` because trained checkpoints hold a (5, 5) kernel and
    ``layers/pooling/downsample_and_skip.py`` forwards its own
    ``laplacian_kernel_size`` (default ``(5, 5)``) to it.

    split:

    .. code-block:: text

                      x [B, H, W, C]
                            │
                ┌───────────┤
                │           ▼
                │   ┌───────────────────┐
                │   │ GaussianFilter    │
                │   └─────────┬─────────┘
                │             ├────► low [B, H/2, W/2, C]
                │             ▼
                │   ┌───────────────────┐
                │   │ UpSampling2D(2)   │
                │   └─────────┬─────────┘
                │             ▼
                │   ┌───────────────────┐
                └──►│ x - up(low)       │
                    └─────────┬─────────┘
                              ▼
                     high [B, H, W, C]

    merge:

    .. code-block:: text

        low [B, H/2, W/2, C]              high [B, H, W, C]
                  │                               │
        ┌───────────────────┐                     │
        │ UpSampling2D(2)   │                     │
        └─────────┬─────────┘                     │
                  └───────────┬───────────────────┘
                              ▼
                    ┌───────────────────┐
                    │ add               │
                    └─────────┬─────────┘
                              ▼
                     x_rec [B, H, W, C]

    :param blur_kernel_size: Height and width of the Gaussian blur kernel, as a
        length-2 sequence of positive ints. An EVEN size is the phase-aligned
        choice for this stride and upsampler (see the class note); the default
        ``(5, 5)`` is what trained checkpoints hold.
    :type blur_kernel_size: Tuple[int, int]
    :param blur_sigma: Standard deviation of the blur in pixels, as in
        :class:`GaussianFilter`; ``-1`` uses ``(1.0, 1.0)``. The blur zero-pads
        its border (``"same"``), which keeps ``merge(split(x))`` exact and
        leaves a border ring in the high band. Defaults to ``-1``.
    :type blur_sigma: float
    :param blur_trainable: Make the blur kernel learnable. Defaults to
        ``False``, which keeps the split a fixed signal operation.
    :type blur_trainable: bool
    :param kwargs: Additional ``Layer`` base-class arguments.

    :Input shape: 4D tensor ``(batch_size, height, width, channels)``.
    :Output shape: Tuple of two 4D tensors ``(low, high)``, where ``low`` is
        ``(batch_size, height / 2, width / 2, channels)`` and ``high`` is
        ``(batch_size, height, width, channels)``.

    :raises ValueError: If ``blur_kernel_size`` is not a length-2 sequence of
        positive ints, ``blur_sigma`` is not a number, or ``blur_trainable`` is
        not a bool.
    """

    def __init__(
        self,
        blur_kernel_size: Tuple[int, int] = (5, 5),
        blur_sigma: float = -1,
        blur_trainable: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        self.blur_kernel_size = as_int_pair(
            blur_kernel_size, "blur_kernel_size", layer="LaplacianPyramidLevel"
        )
        # Stored as given (the default is the ``-1`` sentinel) and serialized
        # unchanged; ``GaussianFilter`` resolves it.
        as_number(blur_sigma, "blur_sigma", layer="LaplacianPyramidLevel")
        self.blur_trainable = as_bool(
            blur_trainable, "blur_trainable", layer="LaplacianPyramidLevel"
        )

        self.blur_sigma = blur_sigma

        # The bilinear upsampler resizes through ``keras.ops.image.resize``,
        # which has no ``data_format`` argument and reads the GLOBAL setting, so
        # the layer cannot be made correct under a global ``channels_first``.
        if keras.config.image_data_format() != "channels_last":
            raise ValueError(
                "LaplacianPyramidLevel is channels-last only, but the global "
                f"keras.config.image_data_format() is "
                f"{keras.config.image_data_format()!r}; its bilinear upsampler "
                "goes through keras.ops.image.resize, which reads the global "
                "setting."
            )

        # Sublayers created here and built explicitly in build().
        self.blur = GaussianFilter(
            kernel_size=self.blur_kernel_size,
            strides=(2, 2),
            sigma=blur_sigma,
            padding="same",
            data_format="channels_last",
            trainable=blur_trainable,
        )
        self.up = keras.layers.UpSampling2D(
            size=(2, 2), interpolation="bilinear", data_format="channels_last"
        )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the blur, downsample and upsample sub-layers in order.

        The even-size check reads the STATIC shape. An axis of unknown length
        cannot be checked here, so an odd runtime size fails later in the
        subtraction of :meth:`split` rather than at build.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        """
        h, w = input_shape[1], input_shape[2]
        for name, dim in (("height", h), ("width", w)):
            if dim is not None and dim % 2 != 0:
                raise ValueError(
                    f"input {name} must be even for a 2x pyramid level, got {dim}"
                )
        self.blur.build(input_shape)
        low_shape = self.blur.compute_output_shape(input_shape)
        self.up.build(low_shape)
        self.input_spec = keras.layers.InputSpec(ndim=4)
        super().build(input_shape)

    def split(
            self, x: keras.KerasTensor
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Decompose ``x`` into ``(low, high)`` signal bands.

        :param x: Input tensor ``(B, H, W, C)``.
        :type x: keras.KerasTensor
        :return: ``(low, high)`` where ``low`` is ``(B, H/2, W/2, C)`` and
            ``high`` is ``(B, H, W, C)``.
        :rtype: tuple
        """
        low = self.blur(x)
        high = keras.ops.subtract(x, self.up(low))
        return low, high

    def merge(
            self, low: keras.KerasTensor, high: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Reconstruct the level as ``high + up(low)``, inverting :meth:`split`.

        :param low: Low band ``(B, H/2, W/2, C)``.
        :type low: keras.KerasTensor
        :param high: High band ``(B, H, W, C)``.
        :type high: keras.KerasTensor
        :return: Reconstructed tensor ``(B, H, W, C)``.
        :rtype: keras.KerasTensor
        """
        return keras.ops.add(high, self.up(low))

    def call(
            self, inputs: keras.KerasTensor
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Return :meth:`split` of the input.

        :param inputs: Input tensor ``(B, H, W, C)``.
        :type inputs: keras.KerasTensor
        :return: ``(low, high)``.
        :rtype: tuple
        """
        return self.split(inputs)

    def compute_output_shape(
            self, input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Tuple[Optional[int], ...], Tuple[Optional[int], ...]]:
        """Compute the shapes of both bands.

        :param input_shape: Shape tuple ``(batch, height, width, channels)``.
        :type input_shape: Tuple[Optional[int], ...]
        :return: ``(low_shape, high_shape)``.
        :rtype: tuple
        """
        batch, h, w, c = input_shape
        low_h = None if h is None else h // 2
        low_w = None if w is None else w // 2
        low_shape = (batch, low_h, low_w, c)
        high_shape = (batch, h, w, c)
        return low_shape, high_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the config dictionary for the layer.

        :return: Dictionary containing configuration parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update(
            {
                "blur_kernel_size": self.blur_kernel_size,
                "blur_sigma": self.blur_sigma,
                "blur_trainable": self.blur_trainable,
            }
        )
        return config

# ---------------------------------------------------------------------
