"""
``FFTLayer`` and ``IFFTLayer`` move real-valued spatial feature maps to and
from the 2D frequency domain, used by the Fourier token mixer in PW-FNet.

``FFTLayer`` applies a 2D FFT to a real input ``[B, H, W, C]`` and returns the
real and imaginary spectra concatenated along the channel axis, shape
``[B, H, W, 2*C]``. ``IFFTLayer`` inverts that representation, taking
``[B, H, W, 2*C]`` back to ``[B, H, W, C]`` (the real part of the inverse
transform). Both are stateless and built on ``keras.ops.fft2`` / ``ifft2``,
which operate on the last two axes, so inputs are transposed to
channels-first for the transform and back afterwards.

``norm`` selects the scaling. ``'backward'`` (the default) leaves the forward
transform unnormalized, which is what PW-FNet was built against.
``'ortho'`` divides the forward transform by ``sqrt(H * W)`` and multiplies the
inverse by it, which makes the pair an isometry: Parseval holds, and the DC
term of a 256 x 256 map of ones is 256 rather than 65536, so it stays inside
the float16 range.

Both layers run the transform in a float32 island regardless of the compute
dtype policy: neither `fft2` nor `ifft2` has a float16 kernel.
"""

import keras
import numpy as np
from typing import Literal, Optional, Tuple, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

_NORMS = ("backward", "ortho")


def _validate_norm(norm: str, layer_name: str) -> str:
    """Check a ``norm`` argument against the two supported scalings.

    :param norm: The requested normalization.
    :type norm: str
    :param layer_name: Class name, for the error message.
    :type layer_name: str
    :return: The validated normalization.
    :rtype: str
    :raises ValueError: If ``norm`` is neither ``'backward'`` nor ``'ortho'``.
    """
    if norm not in _NORMS:
        raise ValueError(
            f"{layer_name}: norm must be 'backward' or 'ortho', got {norm!r}"
        )
    return norm


def _ortho_scale(spatial: keras.KerasTensor) -> keras.KerasTensor:
    """Return ``sqrt(H * W)`` as a float32 scalar for the ortho scaling.

    :param spatial: The two spatial dimensions of the transformed map.
    :type spatial: keras.KerasTensor
    :return: ``sqrt(H * W)`` in float32.
    :rtype: keras.KerasTensor
    """
    return keras.ops.sqrt(
        keras.ops.cast(spatial[0] * spatial[1], "float32")
    )

def _cast_to_compute_dtype(x: keras.KerasTensor, compute_dtype: str) -> keras.KerasTensor:
    """Cast a float32 result to ``compute_dtype``, saturating for float16.

    A plain cast to float16 turns every value beyond 65504 into ``inf``, and the
    next ``inf - inf`` is ``NaN``. The DC term of a spectrum is the sum of the
    whole map, so this is reached by a 256 x 256 map of ones. Clipping first
    keeps the result finite; it is still wrong for those coefficients, which is
    why a float32 policy is the answer for large maps.
    """
    if compute_dtype == "float16":
        # DECISION plan-2026-09-18T211047-6ac2fa02/D-003: saturate, do not let
        # the cast produce inf; keep the gradient straight-through.
        limit = float(np.finfo(np.float16).max)
        # Straight-through: the forward value saturates, the gradient does not.
        # A plain clip has zero gradient beyond the limit, which would silently
        # stop training signal through exactly the largest coefficients.
        x = x + keras.ops.stop_gradient(keras.ops.clip(x, -limit, limit) - x)
    return keras.ops.cast(x, compute_dtype)


@register_dl_technique("dl_techniques.layers.signal_processing.fft_layers")
class FFTLayer(keras.layers.Layer):
    """
    Apply 2D Fast Fourier Transform and output concatenated real/imaginary parts.

    Transforms real-valued spatial domain features into the frequency domain via
    2D FFT, producing a single real-valued tensor where the real and imaginary
    components are concatenated along the channel axis. The output has shape
    [batch, H, W, 2*C] in the layer's compute dtype (the transform itself runs
    in float32). Under a float16 policy a coefficient beyond 65504 saturates at
    the float16 maximum instead of becoming ``inf`` (the DC term is the sum of the
    whole map, so a 256 x 256 map of ones already exceeds it); the saturated
    coefficients are wrong, so use a float32 policy for large maps.
    This is a core component of the Fourier-based token mixer in PW-FNet.

    Architecture:

    .. code-block:: text

        ┌───────────────────────────────────────┐
        │  Input [batch, H, W, C]               │
        └──────────────────┬────────────────────┘
                           ▼
        ┌───────────────────────────────────────┐
        │  Transpose: [batch, C, H, W]          │
        └──────────────────┬────────────────────┘
                           ▼
        ┌───────────────────────────────────────┐
        │  Create (real, zeros) complex tuple   │
        └──────────────────┬────────────────────┘
                           ▼
        ┌───────────────────────────────────────┐
        │  FFT2D along spatial dims             │
        │  ──▶ (fft_real, fft_imag)             │
        └──────────────────┬────────────────────┘
                           ▼
        ┌───────────────────────────────────────┐
        │  Transpose both: [batch, H, W, C]     │
        └──────────────────┬────────────────────┘
                           ▼
        ┌───────────────────────────────────────┐
        │  Concatenate [real, imag] along ch.   │
        └──────────────────┬────────────────────┘
                           ▼
        ┌───────────────────────────────────────┐
        │  Output [batch, H, W, 2*C]            │
        └───────────────────────────────────────┘

    :param norm: ``'backward'`` (default) leaves the forward transform
        unnormalized; ``'ortho'`` divides it by ``sqrt(H * W)`` so the pair is
        an isometry.
    :type norm: Literal['backward', 'ortho']
    :param kwargs: Additional keyword arguments for the Layer base class.
    """

    def __init__(
            self,
            norm: Literal['backward', 'ortho'] = 'backward',
            **kwargs: Any
    ) -> None:
        """Initialize the FFT layer.

        :param norm: Transform normalization, ``'backward'`` or ``'ortho'``.
        :type norm: Literal['backward', 'ortho']
        :param kwargs: Additional keyword arguments for the Layer base class.
        """
        super().__init__(**kwargs)
        self.norm = _validate_norm(norm, "FFTLayer")

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Check the input rank. The layer creates no weights.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If the input is not 4D.
        """
        if len(input_shape) != 4:
            raise ValueError(
                f"FFTLayer expects a 4D input [batch, height, width, channels], "
                f"got shape {input_shape}"
            )
        self.input_spec = keras.layers.InputSpec(ndim=4)
        super().build(input_shape)

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply 2D FFT to input tensor.

        :param inputs: Input tensor of shape (batch, height, width, channels).
        :type inputs: keras.KerasTensor
        :return: Real tensor of shape (batch, height, width, 2*channels)
            representing concatenated real and imaginary frequency components.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-08-19T163559-499b6f0e/D-054: run fft2 in a float32
        # island, not at compute_dtype -- TensorFlow ships no float16 kernel for it. See decisions.md.
        x_permuted = keras.ops.transpose(
            keras.ops.cast(inputs, "float32"), [0, 3, 1, 2]
        )

        real_part = x_permuted
        imag_part = keras.ops.zeros_like(real_part)

        fft_real, fft_imag = keras.ops.fft2((real_part, imag_part))

        if self.norm == "ortho":
            scale = _ortho_scale(keras.ops.shape(x_permuted)[-2:])
            fft_real = fft_real / scale
            fft_imag = fft_imag / scale

        fft_real_permuted = keras.ops.transpose(fft_real, [0, 2, 3, 1])
        fft_imag_permuted = keras.ops.transpose(fft_imag, [0, 2, 3, 1])

        return _cast_to_compute_dtype(
            keras.ops.concatenate(
                [fft_real_permuted, fft_imag_permuted], axis=-1
            ),
            self.compute_dtype,
        )

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Compute output shape (channels are doubled).

        :param input_shape: Shape tuple of input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple.
        :rtype: Tuple[Optional[int], ...]
        """
        batch, height, width, channels = input_shape
        if channels is not None:
            output_channels = channels * 2
        else:
            output_channels = None
        return batch, height, width, output_channels

    def get_config(self) -> Dict[str, Any]:
        """Return configuration for serialization.

        :return: Dictionary containing the layer configuration.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({"norm": self.norm})
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.signal_processing.fft_layers")
class IFFTLayer(keras.layers.Layer):
    """
    Apply 2D Inverse FFT to concatenated real/imaginary parts.

    Transforms frequency domain features (represented as a real tensor with
    concatenated real and imaginary parts) back into the spatial domain. It
    performs the inverse operation of ``FFTLayer``, taking input of shape
    [batch, H, W, 2*C] and producing output of shape [batch, H, W, C].

    Architecture:

    .. code-block:: text

        ┌─────────────────────────────────────────┐
        │  Input [batch, H, W, 2*C]               │
        └──────────────────┬──────────────────────┘
                           ▼
        ┌─────────────────────────────────────────┐
        │  Split into (real, imag) along channels │
        └──────────────────┬──────────────────────┘
                           ▼
        ┌─────────────────────────────────────────┐
        │  Transpose both: [batch, C, H, W]       │
        └──────────────────┬──────────────────────┘
                           ▼
        ┌─────────────────────────────────────────┐
        │  IFFT2D on (real, imag) tuple           │
        │  ──▶ (ifft_real, ifft_imag)             │
        └──────────────────┬──────────────────────┘
                           ▼
        ┌─────────────────────────────────────────┐
        │  Take ifft_real, transpose back         │
        │  [batch, H, W, C]                       │
        └──────────────────┬──────────────────────┘
                           ▼
        ┌─────────────────────────────────────────┐
        │  Output [batch, H, W, C]                │
        └─────────────────────────────────────────┘

    :param norm: ``'backward'`` (default) leaves the inverse transform as
        ``ifft2`` returns it; ``'ortho'`` multiplies it by ``sqrt(H * W)``,
        undoing the matching forward scaling so the pair is an isometry.
    :type norm: Literal['backward', 'ortho']
    :param kwargs: Additional keyword arguments for the Layer base class.
    """

    def __init__(
            self,
            norm: Literal['backward', 'ortho'] = 'backward',
            **kwargs: Any
    ) -> None:
        """Initialize the IFFT layer.

        :param norm: Transform normalization, ``'backward'`` or ``'ortho'``.
        :type norm: Literal['backward', 'ortho']
        :param kwargs: Additional keyword arguments for the Layer base class.
        """
        super().__init__(**kwargs)
        self.norm = _validate_norm(norm, "IFFTLayer")

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Check the input rank and channel parity. The layer creates no weights.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If the input is not 4D, or its channel count is
            static and odd.
        """
        if len(input_shape) != 4:
            raise ValueError(
                f"IFFTLayer expects a 4D input [batch, height, width, 2*channels], "
                f"got shape {input_shape}"
            )
        channels = input_shape[-1]
        if channels is not None and channels % 2 != 0:
            raise ValueError(
                f"Input channels for IFFTLayer must be even, got {channels}"
            )
        self.input_spec = keras.layers.InputSpec(
            ndim=4, axes={} if channels is None else {3: channels}
        )
        super().build(input_shape)

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply 2D IFFT to input tensor and extract real part.

        :param inputs: Real tensor with concatenated real/imag parts, shape
            (batch, height, width, 2*channels).
        :type inputs: keras.KerasTensor
        :return: Real tensor of shape (batch, height, width, channels) in
            spatial domain.
        :rtype: keras.KerasTensor
        """
        # Same float32 island as FFTLayer.call -- ifft2 has no float16 kernel either.
        # See DECISION plan-2026-08-19T163559-499b6f0e/D-054 in decisions.md.
        real_part, imag_part = keras.ops.split(
            keras.ops.cast(inputs, "float32"), 2, axis=-1
        )

        real_permuted = keras.ops.transpose(real_part, [0, 3, 1, 2])
        imag_permuted = keras.ops.transpose(imag_part, [0, 3, 1, 2])

        ifft_real, _ = keras.ops.ifft2((real_permuted, imag_permuted))

        if self.norm == "ortho":
            ifft_real = ifft_real * _ortho_scale(keras.ops.shape(real_permuted)[-2:])

        ifft_permuted = keras.ops.transpose(ifft_real, [0, 2, 3, 1])

        return _cast_to_compute_dtype(ifft_permuted, self.compute_dtype)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Compute output shape (channels are halved).

        :param input_shape: Shape tuple of input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple.
        :rtype: Tuple[Optional[int], ...]
        """
        batch, height, width, channels = input_shape
        if channels is not None:
            if channels % 2 != 0:
                raise ValueError(
                    f"Input channels for IFFTLayer must be even, got {channels}"
                )
            output_channels = channels // 2
        else:
            output_channels = None
        return batch, height, width, output_channels

    def get_config(self) -> Dict[str, Any]:
        """Return configuration for serialization.

        :return: Dictionary containing the layer configuration.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({"norm": self.norm})
        return config

# ---------------------------------------------------------------------
