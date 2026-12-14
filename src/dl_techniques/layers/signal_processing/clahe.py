"""
CLAHE, a trainable Contrast Limited Adaptive Histogram Equalization layer
for single-channel images.

Standard histogram equalization remaps pixel intensities through one global
cumulative distribution function (CDF), which over-amplifies contrast in some
regions of an image while washing out others. CLAHE instead equalizes each
tile of the image separately and clips each tile's histogram at `clip_limit *
mean(hist)` before building its CDF, redistributing the clipped mass evenly
across the other bins; this bounds the CDF's slope and keeps histogram
equalization from amplifying noise in near-uniform tiles. This layer adds a
learnable sigmoid gate on top of the normalized CDF, `cdf_mapped = cdf_norm *
sigmoid(mapping_kernel)`, so the enhancement strength per intensity level can
be tuned end-to-end with the rest of the model.

The whole image is processed as one tensor: each pixel is binned ONCE, every
tile's histogram is one row of a single `keras.ops.bincount`, and the per-tile
CDF is looked up with the same index that built the histogram. The layer
therefore runs inside a `@tf.function`, inside `model.fit`, on a batch, and on
an input whose height and width are unknown at build time. It uses `keras.ops`
only, so it is not tied to the TensorFlow backend.

References:
    - Pizer et al., 1987. Adaptive Histogram Equalization and Its Variations.
      (https://doi.org/10.1016/0734-189X(87)90186-X)
"""

import keras
from typing import Dict, Any, Optional, Union, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique

from ._args import as_positive_int

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.signal_processing.clahe")
class CLAHE(keras.layers.Layer):
    """Trainable Contrast Limited Adaptive Histogram Equalization layer.

    Enhances local contrast in single-channel images by dividing the image into
    non-overlapping tiles and applying histogram equalization per tile. The
    histogram is clipped at ``clip_limit * mean(hist)`` before computing the CDF
    to prevent noise amplification. A learnable sigmoid-gated modulation
    ``cdf_mapped = cdf_norm * sigmoid(mapping_kernel)`` allows end-to-end
    fine-tuning of the enhancement for a downstream task.

    Architecture:

    .. code-block:: text

        ┌──────────────────────────────────┐
        │  Input (H, W, 1) or (B, H, W, 1) │
        └───────────────┬──────────────────┘
                        ▼
        ┌──────────────────────────────────┐
        │  Divide into tiles (tile_size^2) │
        └───────────────┬──────────────────┘
                        ▼
        ┌──────────────────────────────────┐
        │  Per-tile processing:            │
        │  histogram ──► clip ──► redist   │
        │  ──► CDF ──► normalize           │
        │  ──► sigmoid(kernel) modulate    │
        │  ──► remap pixel intensities     │
        └───────────────┬──────────────────┘
                        ▼
        ┌──────────────────────────────────┐
        │  Stitch tiles back together      │
        └───────────────┬──────────────────┘
                        ▼
        ┌──────────────────────────────────┐
        │  Output, same shape as the input │
        └──────────────────────────────────┘

    All tiles are processed as one tensor, so the layer is batched, traces
    inside ``@tf.function`` and ``model.fit``, and accepts an unknown height
    and width at build time.

    The gradient with respect to the INPUT is ``None`` (measured): pixels only
    index the lookup table, so only ``mapping_kernel`` trains.

    :param clip_limit: Contrast limit for histogram clipping. Must be positive.
        Defaults to 4.0.
    :type clip_limit: float
    :param n_bins: Number of histogram bins. Must be an integer > 1. Defaults
        to 256.
    :type n_bins: int
    :param tile_size: Size of square tiles for local equalization. Must be a
        positive integer. Defaults to 16.
    :type tile_size: int
    :param kernel_initializer: Initializer for the ``mapping_kernel`` weights.
        Defaults to ``Constant(4.0)``, which puts the gate at 0.982 so a freshly
        constructed layer already equalizes: the output of a full-range image
        stays nearly full-range and the tone curve is monotonic. Glorot-uniform
        put the gate in ``[0.473, 0.527]`` with independent noise per bin, which
        halved the output range and made the mapping non-monotonic. A saved
        model restores its own serialized initializer, so it is unaffected.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param kernel_regularizer: Regularizer for the ``mapping_kernel``.
        Defaults to ``None``.
    :type kernel_regularizer: Optional[keras.regularizers.Regularizer]
    :param kernel_constraint: Constraint for the ``mapping_kernel``.
        Defaults to ``None``.
    :type kernel_constraint: Optional[keras.constraints.Constraint]
    :param value_range: Declared ``(min, max)`` range of the input images; the
        histogram bins and the mapped CDF are laid over it. Defaults to
        ``(0.0, 255.0)``, which is what the layer assumed before the argument
        existed. ``Canny`` takes the same argument with the same meaning, and
        ``StrongAugmentation`` calls the same concept ``input_value_range``.
    :type value_range: Tuple[float, float]
    :param kwargs: Additional arguments for the ``keras.layers.Layer`` base class.
    """

    def __init__(
        self,
        clip_limit: float = 4.0,
        n_bins: int = 256,
        tile_size: int = 16,
        kernel_initializer: Union[str, keras.initializers.Initializer] = (
            keras.initializers.Constant(4.0)
        ),
        kernel_regularizer: Optional[keras.regularizers.Regularizer] = None,
        kernel_constraint: Optional[keras.constraints.Constraint] = None,
        value_range: Tuple[float, float] = (0.0, 255.0),
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        # Validate inputs. ``int()`` used to truncate silently: ``n_bins=2.7``
        # built a 2-bin layer.
        if clip_limit <= 0:
            raise ValueError(f"clip_limit must be positive, got {clip_limit}")
        self.clip_limit = float(clip_limit)
        self.n_bins = as_positive_int(n_bins, "n_bins", minimum=2, layer="CLAHE")
        self.tile_size = as_positive_int(tile_size, "tile_size", layer="CLAHE")
        if (not isinstance(value_range, (tuple, list))
                or len(value_range) != 2
                or not value_range[0] < value_range[1]):
            raise ValueError(
                "value_range must be (min, max) with min < max, "
                f"got {value_range!r}"
            )
        self.value_range = (float(value_range[0]), float(value_range[1]))
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.kernel_constraint = keras.constraints.get(kernel_constraint)

        # Initialize weight attribute
        self.mapping_kernel = None

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the layer's trainable weights.

        :param input_shape: Shape tuple ``(height, width, 1)`` or
            ``(batch, height, width, 1)``.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If the input is not rank 3 or 4 with one channel.
        """
        if len(input_shape) not in (3, 4) or input_shape[-1] != 1:
            raise ValueError(
                "Expected input shape (height, width, 1) or "
                f"(batch, height, width, 1), but received {input_shape}"
            )

        self.mapping_kernel = self.add_weight(
            name="mapping_kernel",
            shape=(self.n_bins,),
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            constraint=self.kernel_constraint,
            trainable=True,
        )

        self.input_spec = keras.layers.InputSpec(
            ndim=len(input_shape), axes={len(input_shape) - 1: 1}
        )

        super().build(input_shape)

    def _equalize(self, x: keras.KerasTensor) -> keras.KerasTensor:
        """Equalize a batch of images, ``(B, H, W, 1)`` float32 on a 0-255 scale.

        Every pixel is binned once into ``[0, n_bins - 1]``. The image is
        padded to a whole number of tiles with an extra OVERFLOW bin, so a
        partial edge tile counts only its own pixels, and the tiles are laid
        out as rows of one matrix. A single ``keras.ops.bincount`` over
        ``tile_id * (n_bins + 1) + bin`` then produces every tile's histogram at
        once, and the same index looks the mapped CDF back up.

        :param x: Batch of single-channel images on a 0-255 scale.
        :type x: keras.KerasTensor
        :return: Equalized batch, same shape as ``x``.
        :rtype: keras.KerasTensor
        """
        ops = keras.ops
        tile = self.tile_size
        n_bins = self.n_bins
        low, high = self.value_range
        span = high - low

        shape = ops.shape(x)
        batch, height, width = shape[0], shape[1], shape[2]
        tiles_h = -(-height // tile)
        tiles_w = -(-width // tile)

        # One index per pixel, used for BOTH the histogram and the lookup. At
        # the default range ``low`` is 0.0 and ``span`` is 255.0, so the
        # subtraction and the division are exact and the default path is
        # bit-identical to the hard-coded 0-255 form.
        index = ops.clip(
            ops.cast(ops.floor(n_bins * ((x[..., 0] - low) / span)), "int32"),
            0, n_bins - 1,
        )
        index = ops.pad(
            index,
            [[0, 0], [0, tiles_h * tile - height], [0, tiles_w * tile - width]],
            constant_values=n_bins,
        )

        tiles = ops.reshape(
            ops.transpose(
                ops.reshape(index, (batch, tiles_h, tile, tiles_w, tile)),
                (0, 1, 3, 2, 4),
            ),
            (-1, tile * tile),
        )
        num_tiles = ops.shape(tiles)[0]
        flat = ops.reshape(
            tiles + ops.arange(num_tiles)[:, None] * (n_bins + 1), (-1,)
        )

        hist = ops.reshape(
            ops.bincount(flat, minlength=num_tiles * (n_bins + 1)),
            (-1, n_bins + 1),
        )[:, :n_bins]
        hist = ops.cast(hist, "float32")

        # Contrast limiting, then the clipped mass is spread evenly.
        clipped = ops.minimum(hist, self.clip_limit * ops.mean(hist, axis=-1, keepdims=True))
        hist = clipped + ops.sum(hist - clipped, axis=-1, keepdims=True) / float(n_bins)

        cdf = ops.cumsum(hist, axis=-1)
        cdf_min = cdf[:, :1]
        mapped = low + (cdf - cdf_min) * span / ops.maximum(cdf[:, -1:] - cdf_min, 1e-7)

        gate = ops.cast(ops.sigmoid(self.mapping_kernel), "float32")
        mapped = mapped * gate
        # The overflow bin (padding) maps to 0; it is cropped away below.
        mapped = ops.concatenate(
            [mapped, ops.zeros(ops.stack([num_tiles, 1]), "float32")], axis=-1
        )

        out = ops.take_along_axis(mapped, tiles, axis=-1)
        out = ops.reshape(
            ops.transpose(
                ops.reshape(out, (batch, tiles_h, tiles_w, tile, tile)),
                (0, 1, 3, 2, 4),
            ),
            (batch, tiles_h * tile, tiles_w * tile),
        )
        return out[:, :height, :width, None]

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply CLAHE to the input tensor.

        :param inputs: Image tensor of shape ``(H, W, 1)`` or
            ``(B, H, W, 1)`` with values on a 0-255 scale; values outside that
            range fall into the first or last histogram bin. The spatial size
            may be unknown at build time.
        :type inputs: keras.KerasTensor
        :return: Enhanced image tensor of the same shape.
        :rtype: keras.KerasTensor
        """
        unbatched = len(inputs.shape) == 3
        # The histogram math runs in float32 whatever the compute dtype: a
        # float16 count overflows for tiles above 255 x 255 pixels.
        x = keras.ops.cast(inputs, "float32")
        if unbatched:
            x = keras.ops.expand_dims(x, axis=0)

        out = self._equalize(x)
        if unbatched:
            out = out[0]
        return keras.ops.cast(out, self.compute_dtype)

    def compute_output_shape(
        self, input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Compute the output shape (same as input).

        :param input_shape: Input tensor shape.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output tensor shape (identical to input).
        :rtype: Tuple[Optional[int], ...]
        """
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the configuration of the layer for serialization.

        :return: Configuration dictionary.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "clip_limit": self.clip_limit,
            "n_bins": self.n_bins,
            "tile_size": self.tile_size,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "kernel_regularizer": keras.regularizers.serialize(self.kernel_regularizer),
            "kernel_constraint": keras.constraints.serialize(self.kernel_constraint),
            "value_range": self.value_range,
        })
        return config


# ---------------------------------------------------------------------
