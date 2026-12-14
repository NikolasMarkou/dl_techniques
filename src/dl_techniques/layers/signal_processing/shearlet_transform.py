"""
Fixed multiscale, multi-directional shearlet transform

Wavelets scale isotropically and so represent curved edges inefficiently.
Shearlets replace isotropic scaling with a combination of anisotropic
scaling and shearing, giving elongated, directionally oriented basis
functions that capture edges with far fewer non-zero coefficients. This
layer is a fixed, non-trainable filter bank, not a learned convolution: it
computes the 2D FFT of the input, multiplies element-wise by a
pre-computed bank of shearlet filters (one per scale and orientation),
and inverse-transforms each result back to the spatial domain. The filter
bank forms a tight frame, so the transform is energy-preserving: the summed
squared filters stay within [0.9999992, 1.0000011] and coefficient energy over
input energy measures 0.9999998. The package ships no inverse; because the
frame is tight, the reconstruction is the sum of the filtered coefficients in
the Fourier domain.

Two limits of the bank are measured rather than assumed, and both are in the
docstring of :class:`ShearletTransform`: only the horizontal cone has
directional filters, and at the default settings the filters of scale 2 and
above carry neither scale nor direction.

The filter bank is fixed at build time from the input's height and width,
so this layer requires a statically known spatial shape.

References:
    - Guo, K., Kutyniok, G., Labate, D., 2006. Sparse Multidimensional
      Representations Using Shearlets.
    - Kutyniok, G., Labate, D., 2012. Shearlets: Multiscale Analysis for
      Multivariate Data.
"""

import keras
import numpy as np
from typing import List, Tuple, Optional, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from ._args import warn_inert_argument
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.logger import warn_once

# ---------------------------------------------------------------------


def _count_duplicate_filters(filters: np.ndarray, tolerance: float = 1e-6) -> int:
    """Count filters that duplicate an earlier one in the bank.

    :param filters: Real filter bank of shape ``(num_filters, H, W)``.
    :type filters: numpy.ndarray
    :param tolerance: Per-element absolute tolerance for two filters to count
        as the same.
    :type tolerance: float
    :return: How many filters are copies of an earlier filter.
    :rtype: int
    """
    flat = filters.reshape(filters.shape[0], -1)
    duplicates = 0
    for index in range(1, flat.shape[0]):
        if np.any(np.all(np.abs(flat[:index] - flat[index]) < tolerance, axis=1)):
            duplicates += 1
    return duplicates

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.signal_processing.shearlet_transform")
class ShearletTransform(keras.layers.Layer):
    """Discrete shearlet transform over the horizontal frequency cone.

    Computes the 2D FFT of the input, multiplies it with a pre-computed
    bank of shearlet filters (each tuned to a specific scale and
    orientation via parabolic scaling and a Meyer window), and applies
    the inverse FFT to obtain spatial-domain coefficients. The filter
    bank is pre-shifted (``ifftshift``) during build to match standard
    FFT layout, avoiding a runtime shift.

    Two limits of the bank at the default settings, measured at 64x64:

    * Only the HORIZONTAL cone has directional filters. A vertical-frequency
      grating puts no energy in any directional filter of scale 0.
    * Only scales 0 and 1 carry distinct filters. The radial window is zero
      almost everywhere inside the Nyquist square once ``scale = 2 ** j`` with
      ``j >= 2``, so those filters collapse onto the 1e-3 floor, lose both
      scale and direction, and are then energy-normalized back to unit energy.
      15 of the 37 default filters are exact duplicates of an earlier filter
      and the bank's numerical rank is 21. ``build`` logs a warning naming the
      duplicate count.

    Redesigning the bank is a behaviour change that needs approval; the
    current values are what CoSH-Net was trained against.

    Architecture:

    .. code-block:: text

        ┌─────────────────────────────────────────┐
        │  Input [B, H, W, C]                     │
        └──────────────┬──────────────────────────┘
                       ▼
        ┌─────────────────────────────────────────┐
        │  Permute to [B, C, H, W]                │
        │  2D FFT (real → complex)                │
        └──────────────┬──────────────────────────┘
                       ▼
        ┌─────────────────────────────────────────┐
        │  Complex Multiply with Filter Bank      │
        │  [1+S*(D+1) filters, H, W]              │
        │  → [B, C, NumFilters, H, W]             │
        └──────────────┬──────────────────────────┘
                       ▼
        ┌─────────────────────────────────────────┐
        │  Inverse FFT via conj(FFT(conj(·)))/N   │
        │  Take real part → coefficients          │
        └──────────────┬──────────────────────────┘
                       ▼
        ┌─────────────────────────────────────────┐
        │  Reshape to [B, H, W, C * NumFilters]   │
        └─────────────────────────────────────────┘

    :param scales: Number of scales in the transform. Controls multi-resolution
        analysis depth. Must be positive. Defaults to 4.
    :type scales: int
    :param directions: Number of directions per scale. Controls angular resolution.
        Must be positive. The shear indices run over the symmetric range
        ``-(directions // 2) .. directions // 2``, so an even count gives
        ``directions + 1`` filters per scale and an odd count gives
        ``directions``. The shears span at most +/-45 degrees of the horizontal
        frequency axis (the horizontal cone); the vertical cone has no filters
        of its own, and the bank normalization spreads what falls there over
        all filters. Defaults to 8.
    :type directions: int
    :param alpha: Inert: validated to lie in (0, 1] and serialized, but the
        filter bank does not depend on it, and a non-default value logs a
        warning saying so. Defaults to 0.5.
    :type alpha: float
    :param high_freq: Inert: serialized, but the filter bank always includes
        every scale, and ``False`` logs a warning saying so. Defaults to True.
    :type high_freq: bool
    :param kwargs: Additional keyword arguments for the Layer base class.
    :type kwargs: Any
    """

    def __init__(
            self,
            scales: int = 4,
            directions: int = 8,
            alpha: float = 0.5,
            high_freq: bool = True,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        if scales <= 0:
            raise ValueError(f"scales must be positive, got {scales}")
        if directions <= 0:
            raise ValueError(f"directions must be positive, got {directions}")
        if not (0 < alpha <= 1):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")

        inert = [
            name for name, changed in (("alpha", alpha != 0.5), ("high_freq", not high_freq))
            if changed
        ]
        # One warning per ARGUMENT, not one per layer: a latch shared by both
        # silenced the second and named only the first.
        for name in inert:
            warn_inert_argument(
                "ShearletTransform", name, "does not change the filter bank"
            )

        self.scales = scales
        self.directions = directions
        self.alpha = alpha
        self.high_freq = high_freq

        self.height: Optional[int] = None
        self.width: Optional[int] = None

        self.filter_bank_real: Optional[keras.Variable] = None
        self.filter_bank_imag: Optional[keras.Variable] = None

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """
        Build the layer and create shearlet filter bank.

        Generates the frequency grid and all shearlet filters using NumPy for
        precise construction, then converts them to Keras tensors. Filters are
        pre-shifted (ifftshift) to align with standard FFT output, avoiding
        runtime shifts.

        :param input_shape: Input tensor shape (batch_size, height, width, channels).
        :type input_shape: tuple
        """
        if len(input_shape) != 4:
            raise ValueError(f"Expected 4D input shape, got {len(input_shape)}D")

        if input_shape[1] is None or input_shape[2] is None:
            raise ValueError("Height and width dimensions must be specified for fixed filter bank construction")

        self.height = input_shape[1]
        self.width = input_shape[2]

        filters_complex = self._generate_filter_bank_numpy(self.height, self.width)

        filters_stack = np.stack(filters_complex, axis=0)

        # ifftshift matches standard FFT layout (DC at corner), avoiding fftshift in call().
        filters_shifted = np.fft.ifftshift(filters_stack, axes=(-2, -1))

        filters_real = np.real(filters_shifted).astype(np.float32)
        filters_imag = np.imag(filters_shifted).astype(np.float32)

        # ``call`` multiplies by the real bank only. That is exact while the
        # imaginary bank is zero, which it is by construction (the bank is real
        # and symmetric under w -> -w), so a non-zero one is a bug in the
        # generator rather than a configuration.
        if np.abs(filters_imag).max() != 0.0:
            raise ValueError(
                "ShearletTransform: the generated filter bank has a non-zero "
                "imaginary part, but call() multiplies by the real bank only; "
                "the bank must stay real and symmetric under w -> -w."
            )

        duplicates = _count_duplicate_filters(filters_real)
        if duplicates:
            warn_once(
                f"ShearletTransform: {duplicates} of {filters_real.shape[0]} "
                f"filters at scales={self.scales}, directions={self.directions} "
                f"and {self.height}x{self.width} are duplicates of an earlier "
                "filter, so those channels carry no new information. The radial "
                "window is zero inside the Nyquist square once scale >= 2, so "
                "the filter collapses onto its floor and loses both scale and "
                "direction."
            )

        # DECISION plan-2026-08-19T163559-499b6f0e/D-054: keep autocast=False here;
        # without it Keras casts these to float16 under mixed_float16 and fft2 has
        # no float16 kernel. Only the result may return to compute_dtype. See decisions.md.
        self.filter_bank_real = self.add_weight(
            name="filter_bank_real",
            shape=filters_real.shape,
            initializer=keras.initializers.Constant(filters_real),
            trainable=False,
            dtype="float32",
            autocast=False,
        )

        self.filter_bank_imag = self.add_weight(
            name="filter_bank_imag",
            shape=filters_imag.shape,
            initializer=keras.initializers.Constant(filters_imag),
            trainable=False,
            dtype="float32",
            autocast=False,
        )

        # The bank is fixed for one spatial size, so a call at another size is a
        # configuration error rather than a shape mismatch inside the multiply.
        self.input_spec = keras.layers.InputSpec(
            ndim=4, axes={1: self.height, 2: self.width}
        )

        super().build(input_shape)

    def _generate_filter_bank_numpy(self, height: int, width: int) -> List[np.ndarray]:
        """
        Generate shearlet filters using NumPy.

        :return: List of complex-valued filter arrays (centered frequency domain).
        :rtype: list[numpy.ndarray]
        """
        # Centered DFT frequency grid, ``fftshift(fftfreq(n))``: spacing 1/n and
        # exactly zero at index ``n // 2``, which ``ifftshift`` maps onto the
        # DC bin. ``linspace(-0.5, 0.5, n)`` has spacing 1/(n - 1) and, for an
        # even ``n``, no zero-frequency sample at all.
        fx = (np.arange(width) - width // 2) / width
        fy = (np.arange(height) - height // 2) / height
        freq_y, freq_x = np.meshgrid(fy, fx, indexing='ij')

        filters = []

        rho = np.sqrt(freq_x ** 2 + freq_y ** 2)
        theta = np.arctan2(freq_y, freq_x)

        min_response = 1e-3

        phi_low = np.maximum(
            self._meyer_window_numpy(2.0 * rho),
            min_response
        )
        filters.append(phi_low.astype(np.complex64))

        for j in range(self.scales):
            scale = 2.0 ** j

            window_j = np.maximum(
                self._meyer_window_numpy(rho / scale) *
                (1.0 - self._meyer_window_numpy(2.0 * rho / scale)),
                min_response
            )

            for k in range(-(self.directions // 2), self.directions // 2 + 1):
                shear = k / (self.directions / 2.0)
                angle = np.arctan(shear)

                # Orientation is defined modulo pi: the window must peak at
                # both ``angle`` and ``angle + pi`` so the filter is symmetric
                # under w -> -w. A one-lobe filter is not Hermitian, so on a
                # real input the real part taken in ``call`` discards half of
                # what the filter passes.
                orientation_delta = (
                    np.mod(theta - angle + 0.5 * np.pi, np.pi) - 0.5 * np.pi
                )
                dir_window = np.maximum(
                    self._meyer_window_numpy(
                        orientation_delta / (0.5 * np.pi),
                        a=2.0 / (self.directions + 2)
                    ),
                    min_response
                )

                shearlet = np.maximum(window_j * dir_window, min_response)
                shearlet = self._symmetrize_numpy(shearlet)

                norm = np.sqrt(np.mean(np.abs(shearlet) ** 2) + 1e-6)
                shearlet = shearlet / norm

                filters.append(shearlet.astype(np.complex64))

        return self._normalize_filter_bank_numpy(filters)

    @staticmethod
    def _symmetrize_numpy(f: np.ndarray) -> np.ndarray:
        """Make a centered-layout filter exactly symmetric under ``w -> -w``.

        For an even size the centered grid holds ``-0.5`` but not ``+0.5``, so
        the Nyquist row/column has no mirror image and the orientation window
        there is not symmetric. Averaging each bin with its mirror bin closes
        that gap, so the real part taken in ``call`` loses nothing.

        :param f: Real filter of shape ``(height, width)``.
        :type f: numpy.ndarray
        :return: The symmetrized filter.
        :rtype: numpy.ndarray
        """
        height, width = f.shape
        mirror_h = (2 * (height // 2) - np.arange(height)) % height
        mirror_w = (2 * (width // 2) - np.arange(width)) % width
        return 0.5 * (f + f[mirror_h][:, mirror_w])

    @staticmethod
    def _meyer_window_numpy(
            x: np.ndarray, a: float = 1.0,
            eps: float = 1e-6
    ) -> np.ndarray:
        """NumPy implementation of Meyer window function."""
        def smooth_transition(t):
            t = np.clip(t, 0.0, 1.0)
            return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))

        x = np.abs(x)
        x = np.clip(x / (a + eps), 0.0, 1.0)

        value = np.where(
            x < (1.0 / 3.0),
            np.ones_like(x),
            np.where(
                x < (2.0 / 3.0),
                smooth_transition(2.0 - 3.0 * x),
                np.zeros_like(x)
            )
        )
        return value + eps

    @staticmethod
    def _normalize_filter_bank_numpy(
            filters: List[np.ndarray]
    ) -> List[np.ndarray]:
        """Normalize filter bank for tight frame property (NumPy version).

        Every filter is energy-normalized a SECOND time here: the generation
        loop already normalized each one. The repetition is deliberate and the
        two are not interchangeable, because the epsilon is placed differently
        (``+ 1e-6`` inside the square root here, against a plain ``1e-6`` added
        to the mean energy there). Removing one changes the bank, so it belongs
        with the bank redesign rather than here.
        """
        normalized = []
        for f in filters:
            energy = np.mean(np.abs(f) ** 2)
            normalized.append(f / np.sqrt(energy + 1e-6))

        total_response = np.sum([np.abs(f) ** 2 for f in normalized], axis=0)

        mean_response = np.mean(total_response)
        min_threshold = mean_response * 0.01

        boost_needed = total_response < min_threshold
        boost_factor = min_threshold / (total_response + 1e-6)

        boosted_filters = []
        for f in normalized:
            f_boosted = f.copy()
            f_boosted[boost_needed] *= boost_factor[boost_needed]
            boosted_filters.append(f_boosted)

        final_response = np.sum([np.abs(f) ** 2 for f in boosted_filters], axis=0)
        normalization = np.sqrt(final_response + 1e-6)

        return [(f / normalization) for f in boosted_filters]

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """
        Apply shearlet transform to input images using Keras Ops.

        :param inputs: Input tensor of shape ``[batch_size, height, width, channels]``.
        :type inputs: keras.KerasTensor
        :return: Shearlet coefficients of shape ``[batch_size, height, width, num_filters * channels]``.
        :rtype: keras.KerasTensor
        """
        inputs = keras.ops.cast(inputs, "float32")

        input_shape = keras.ops.shape(inputs)
        batch_size = input_shape[0]
        channels_dim = inputs.shape[-1]

        # FFT ops operate on the last 2 axes, so permute channels forward.
        x = keras.ops.transpose(inputs, axes=(0, 3, 1, 2))

        # Input is real, so imag part is zero.
        x_imag = keras.ops.zeros_like(x)
        fft_r, fft_i = keras.ops.fft2((x, x_imag))

        f_r = keras.ops.reshape(self.filter_bank_real, (1, 1, -1, self.height, self.width))

        fft_r = keras.ops.expand_dims(fft_r, axis=2)
        fft_i = keras.ops.expand_dims(fft_i, axis=2)

        # The bank is real (build refuses a non-zero imaginary part), so the
        # complex product (a + bi)(f + 0i) is (a*f, b*f). The weight
        # ``filter_bank_imag`` stays in the checkpoint for shape compatibility
        # and is never read.
        out_r = fft_r * f_r
        out_i = fft_i * f_r

        # Inverse via IFFT(z) = conj(FFT(conj(z))) / N, so both transforms are
        # forward ``fft2`` calls on the same float32 island.
        conj_in_r = out_r
        conj_in_i = -out_i

        tmp_r, tmp_i = keras.ops.fft2((conj_in_r, conj_in_i))


        N = keras.ops.cast(self.height * self.width, "float32")
        coeffs = tmp_r / N


        coeffs = keras.ops.transpose(coeffs, axes=(0, 3, 4, 1, 2))

        num_base_filters = keras.ops.shape(self.filter_bank_real)[0]

        if channels_dim is None:
            out_ch = keras.ops.shape(inputs)[3] * num_base_filters
            final_shape = (batch_size, self.height, self.width, out_ch)
        else:
            out_ch = channels_dim * num_base_filters
            final_shape = (-1, self.height, self.width, out_ch)

        # Spectral island is float32 (see DECISION
        # plan-2026-08-19T163559-499b6f0e/D-054 in build); cast to
        # compute_dtype for the caller. A plain cast is safe here because the
        # bank is a tight frame, so no coefficient is unbounded.
        return keras.ops.cast(keras.ops.reshape(coeffs, final_shape), self.compute_dtype)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Compute the output shape of the layer."""
        if len(input_shape) != 4:
            raise ValueError(f"Expected 4D input shape, got {len(input_shape)}D")

        batch_size, height, width, channels = input_shape

        # 1 low-pass filter, plus one directional filter per shear index in the
        # inclusive, symmetric range -(directions // 2)..directions // 2, that
        # is ``directions + 1`` for an even count and ``directions`` for an odd
        # one.
        filters_per_scale = 2 * (self.directions // 2) + 1
        num_filters = 1 + self.scales * filters_per_scale

        if channels is not None:
            num_filters *= channels

        return (batch_size, height, width, num_filters)

    def get_config(self) -> Dict[str, Any]:
        """Serialization configuration."""
        config = super().get_config()
        config.update({
            'scales': self.scales,
            'directions': self.directions,
            'alpha': self.alpha,
            'high_freq': self.high_freq,
        })
        return config

# ---------------------------------------------------------------------
