"""
Construct a multiscale Gaussian pyramid representation of an image.

Implements the classic Gaussian pyramid by iteratively applying Gaussian blur
(antialiasing low-pass filter) followed by downsampling. Each level is a
smoothed, lower-resolution version of its predecessor. The Gaussian function
G(x,y) = (1/(2*pi*sigma^2)) * exp(-(x^2+y^2)/(2*sigma^2)) prevents aliasing
artifacts per the Nyquist-Shannon sampling theorem by limiting signal
bandwidth before subsampling.

References:
    - Burt, P. J. and Adelson, E. H. "The Laplacian Pyramid as a Compact
      Image Code". https://doi.org/10.1109/T-C.1983.225452
"""

import numbers

import keras
from typing import Tuple, Union, Optional, Sequence, List, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from ...utils.logger import logger
from .gaussian_filter import GaussianFilter
from dl_techniques.utils.keras_registration import register_dl_technique


@register_dl_technique("dl_techniques.layers.signal_processing.gaussian_pyramid")
class GaussianPyramid(keras.layers.Layer):
    """
    Gaussian Pyramid layer for multi-scale image representation.

    Creates a Gaussian pyramid by repeatedly applying Gaussian blur and
    downsampling to produce multiple scales of the input image. Each level
    is a low-pass filtered and spatially reduced version of the previous
    level, forming a hierarchical representation for scale-invariant feature
    detection, image registration, and texture analysis.

    Architecture:

    .. code-block:: text

        ┌──────────────────────────────────────────┐
        │  Input [batch, H, W, C]                  │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  Level 0: GaussianFilter ──▶ output[0]   │
        │           [batch, H, W, C]               │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  AvgPool (downsample by scale_factor)    │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  Level 1: GaussianFilter ──▶ output[1]   │
        │           [batch, H/2, W/2, C]           │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  AvgPool (downsample by scale_factor)    │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │  Level 2: GaussianFilter ──▶ output[2]   │
        │           [batch, H/4, W/4, C]           │
        └──────────────────────────────────────────┘

    :param levels: Number of pyramid levels to generate. Must be >= 1.
        Defaults to 3.
    :type levels: int
    :param kernel_size: Height and width of the 2D Gaussian kernel.
    :type kernel_size: Tuple[int, int]
    :param sigma: Standard deviation of the Gaussian in pixels, as in
        :class:`GaussianFilter`. If a single value, same for both dimensions.
        If tuple, (sigma_h, sigma_w). If -1 or None, ``(1.0, 1.0)``.
    :type sigma: Union[float, Tuple[float, float]]
    :param scale_factor: Downsampling factor between levels. Defaults to 2.
    :type scale_factor: int
    :param padding: ``"valid"``, ``"same"`` or ``"symmetric"`` (case-insensitive),
        as in :class:`GaussianFilter`.
    :type padding: str
    :param data_format: Either "channels_last" or "channels_first".
    :type data_format: Optional[str]
    :param trainable: If True allow the Gaussian filter weights to change.
    :type trainable: bool
    :param kwargs: Additional keyword arguments for the Layer base class.
    """

    def __init__(
            self,
            levels: int = 3,
            kernel_size: Tuple[int, int] = (5, 5),
            sigma: Union[float, Tuple[float, float]] = -1,
            scale_factor: int = 2,
            padding: str = "same",
            data_format: Optional[str] = None,
            trainable: bool = False,
            **kwargs: Any
    ) -> None:
        super().__init__(trainable=trainable, **kwargs)

        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}")
        if len(kernel_size) != 2:
            raise ValueError("kernel_size must be length 2")
        if isinstance(scale_factor, bool) or not isinstance(scale_factor, numbers.Integral):
            raise ValueError(
                f"scale_factor must be a positive integer, got {scale_factor!r}"
            )
        if scale_factor < 1:
            raise ValueError(f"scale_factor must be >= 1, got {scale_factor}")

        self.levels = levels
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor

        if (sigma is None or
                (isinstance(sigma, numbers.Real) and sigma <= 0)):
            # No explicit sigma: a one-pixel standard deviation.
            self.sigma = (1.0, 1.0)
        elif isinstance(sigma, Sequence) and len(sigma) == 2:
            self.sigma = (float(sigma[0]), float(sigma[1]))
        elif isinstance(sigma, numbers.Real):
            self.sigma = (float(sigma), float(sigma))
        else:
            raise ValueError(f"Invalid sigma value: {sigma}")

        self.padding = padding.lower()
        if self.padding not in {"valid", "same", "symmetric"}:
            raise ValueError(
                f"padding must be 'valid', 'same' or 'symmetric', got {padding}"
            )

        self.data_format = keras.config.image_data_format() if data_format is None else data_format
        if self.data_format not in {"channels_first", "channels_last"}:
            raise ValueError(f"data_format must be 'channels_first' or 'channels_last', got {data_format}")

        self.gaussian_filters: List[GaussianFilter] = []
        for i in range(self.levels):
            gaussian_filter = GaussianFilter(
                kernel_size=self.kernel_size,
                sigma=self.sigma,
                padding=self.padding,
                data_format=self.data_format,
                trainable=self.trainable,
                name=f"gaussian_filter_{i}"
            )
            self.gaussian_filters.append(gaussian_filter)

        logger.debug(
            f"GaussianPyramid: levels={self.levels}, "
            f"kernel_size={self.kernel_size}, "
            f"scale_factor={self.scale_factor}, "
            f"sigma={self.sigma}, "
            f"data_format={self.data_format}"
        )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build all Gaussian filters with appropriate input shapes.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        """
        current_shape = input_shape

        for i, gaussian_filter in enumerate(self.gaussian_filters):
            self._assert_level_is_not_empty(current_shape, i, input_shape)
            gaussian_filter.build(current_shape)
            if i < self.levels - 1:
                current_shape = self._compute_downsampled_shape(current_shape)

        super().build(input_shape)

    def _assert_level_is_not_empty(
            self,
            level_shape: Tuple[Optional[int], ...],
            level: int,
            input_shape: Tuple[Optional[int], ...],
    ) -> None:
        """Raise when a level would have no pixels left.

        ``average_pool`` with ``"valid"`` padding returns a zero-pixel level
        rather than failing, so the depth has to be checked here. A dynamic axis
        cannot be checked and is left to the backend.

        :param level_shape: Shape of the level about to be built.
        :type level_shape: Tuple[Optional[int], ...]
        :param level: Index of that level.
        :type level: int
        :param input_shape: Shape of the layer's input, for the message.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If a static spatial dimension is below 1.
        """
        spatial = level_shape[1:3] if self.data_format == "channels_last" else level_shape[2:4]
        if any(dim is not None and dim < 1 for dim in spatial):
            raise ValueError(
                f"levels={self.levels} is too deep for input shape "
                f"{input_shape}: level {level} would have shape {level_shape}."
            )

    def _compute_downsampled_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Compute the shape after downsampling.

        Floor division with no lower clamp: a level that would have no pixels
        left is reported by :meth:`_assert_level_is_not_empty` rather than
        declared as a 1-pixel level that the pooling never produces.

        :param input_shape: Shape tuple before downsampling.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Shape tuple after downsampling.
        :rtype: Tuple[Optional[int], ...]
        """
        input_shape_list = list(input_shape)

        if self.data_format == "channels_last":
            # (batch_size, height, width, channels)
            if input_shape_list[1] is not None:
                input_shape_list[1] = input_shape_list[1] // self.scale_factor
            if input_shape_list[2] is not None:
                input_shape_list[2] = input_shape_list[2] // self.scale_factor
        else:  # channels_first
            # (batch_size, channels, height, width)
            if input_shape_list[2] is not None:
                input_shape_list[2] = input_shape_list[2] // self.scale_factor
            if input_shape_list[3] is not None:
                input_shape_list[3] = input_shape_list[3] // self.scale_factor

        return tuple(input_shape_list)

    def _downsample(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Downsample the input tensor by the scale factor.

        :param inputs: Input tensor to downsample.
        :type inputs: keras.KerasTensor
        :return: Downsampled tensor.
        :rtype: keras.KerasTensor
        """
        if self.scale_factor == 1:
            return inputs

        return keras.ops.nn.average_pool(
            inputs=inputs,
            pool_size=(self.scale_factor, self.scale_factor),
            strides=(self.scale_factor, self.scale_factor),
            padding="valid",
            data_format=self.data_format
        )

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> List[keras.KerasTensor]:
        """Apply Gaussian pyramid decomposition.

        :param inputs: Input tensor.
        :type inputs: keras.KerasTensor
        :param training: Boolean indicating training mode.
        :type training: Optional[bool]
        :return: List of tensors representing the Gaussian pyramid levels.
        :rtype: List[keras.KerasTensor]
        """
        results = []
        x = inputs

        for i, gaussian_filter in enumerate(self.gaussian_filters):
            x_blurred = gaussian_filter(x, training=training)
            results.append(x_blurred)

            if i < self.levels - 1:
                x = self._downsample(x_blurred)

        return results

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> List[Tuple[Optional[int], ...]]:
        """Compute the output shapes for all pyramid levels.

        :param input_shape: Shape tuple of the input.
        :type input_shape: Tuple[Optional[int], ...]
        :return: List of shape tuples for each pyramid level.
        :rtype: List[Tuple[Optional[int], ...]]
        """
        output_shapes = []
        current_shape = input_shape

        for i, gaussian_filter in enumerate(self.gaussian_filters):
            # Each level's output is the filter's, which shrinks the spatial
            # dims by ``kernel_size - 1`` under ``'valid'`` padding.
            current_shape = gaussian_filter.compute_output_shape(current_shape)
            self._assert_level_is_not_empty(current_shape, i, input_shape)
            output_shapes.append(current_shape)
            if i < self.levels - 1:  # Don't compute for the last level
                current_shape = self._compute_downsampled_shape(current_shape)

        return output_shapes

    def get_config(self) -> Dict[str, Any]:
        """Return the configuration for serialization.

        :return: Dictionary containing the layer configuration.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "levels": self.levels,
            "kernel_size": self.kernel_size,
            "sigma": self.sigma,
            "scale_factor": self.scale_factor,
            "padding": self.padding,
            "data_format": self.data_format,
        })
        return config


def gaussian_pyramid(
        inputs: keras.KerasTensor,
        levels: int = 3,
        kernel_size: Tuple[int, int] = (5, 5),
        sigma: Union[float, Tuple[float, float]] = -1,
        scale_factor: int = 2,
        padding: str = "same",
        data_format: Optional[str] = None,
        name: Optional[str] = None
) -> List[keras.KerasTensor]:
    """
    Functional interface for Gaussian pyramid decomposition.

    :param inputs: Input tensor.
    :type inputs: keras.KerasTensor
    :param levels: Number of pyramid levels. Must be >= 1. Defaults to 3.
    :type levels: int
    :param kernel_size: Height and width of the Gaussian kernel. Defaults to
        (5, 5).
    :type kernel_size: Tuple[int, int]
    :param sigma: Standard deviation of the Gaussian in pixels (see
        :class:`GaussianFilter`). If -1, ``(1.0, 1.0)``.
    :type sigma: Union[float, Tuple[float, float]]
    :param scale_factor: Downsampling factor between levels. Defaults to 2.
    :type scale_factor: int
    :param padding: ``"valid"``, ``"same"`` or ``"symmetric"``. Defaults to "same".
    :type padding: str
    :param data_format: Either "channels_last" or "channels_first". If None,
        uses Keras default.
    :type data_format: Optional[str]
    :param name: Optional name for the operation.
    :type name: Optional[str]
    :return: List of tensors representing the Gaussian pyramid levels.
    :rtype: List[keras.KerasTensor]
    """
    layer = GaussianPyramid(
        levels=levels,
        kernel_size=kernel_size,
        sigma=sigma,
        scale_factor=scale_factor,
        padding=padding,
        data_format=data_format,
        name=name
    )
    return layer(inputs)
