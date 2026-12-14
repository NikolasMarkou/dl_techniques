"""
This module provides `HaarWaveletDecomposition`, a Keras layer that splits a
signal into approximation and detail bands using the Haar wavelet, and
`HaarWaveletReconstruction`, the matching inverse.

At each level it averages and differences adjacent samples along every
spatial axis instead of learning a filter, so the transform is fixed,
invertible up to the truncation below, and adds no weights. It works on
1D signals, 2D images (producing LL/LH/HL/HH subbands), and 3D volumes
(producing 7 detail subbands per level).

The decomposition is ONE algorithm over N spatial axes, not one copy per
rank: a band list is expanded axis by axis, so the subband order falls out as
binary counting with the FIRST spatial axis as the most significant bit and
the all-low code reserved for the approximation.

An odd-length axis is floor-truncated to an even length before each level,
so `num_levels` levels shrink that axis to `L // 2 ** num_levels` and the
truncated samples are dropped. The layer does not check that a chosen
`num_levels` keeps every axis above zero; callers must bound it against
their own input length.
"""

import keras
from typing import Any, Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique

from ._args import as_positive_int

# ---------------------------------------------------------------------

def _split_axis(
        tensor: keras.KerasTensor, axis: int
) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
    """Average and difference adjacent samples along one spatial axis.

    The axis is truncated to an even length first, exactly as the shape
    computation says, and read with strided slices so a static shape stays
    static and a dynamic one still works.

    :param tensor: Tensor whose ``axis`` is a spatial axis.
    :type tensor: keras.KerasTensor
    :param axis: Index of the axis to split.
    :type axis: int
    :return: ``(low, high)`` along that axis.
    :rtype: Tuple[keras.KerasTensor, keras.KerasTensor]
    """
    even = (keras.ops.shape(tensor)[axis] // 2) * 2
    rank = len(tensor.shape)

    def index(step: int) -> Tuple[Any, ...]:
        return tuple(
            slice(0, even, 2) if position == axis else slice(None)
            for position in range(rank)
        ) if step == 0 else tuple(
            slice(1, even, 2) if position == axis else slice(None)
            for position in range(rank)
        )

    first = tensor[index(0)]
    second = tensor[index(1)]
    root2 = keras.ops.sqrt(keras.ops.cast(2.0, tensor.dtype))
    return (first + second) / root2, (first - second) / root2


def _decompose(
        tensor: keras.KerasTensor, num_levels: int
) -> List[Union[keras.KerasTensor, Tuple[keras.KerasTensor, ...]]]:
    """Haar decomposition over any number of spatial axes.

    :param tensor: Input of rank ``2 + n_spatial``.
    :type tensor: keras.KerasTensor
    :param num_levels: Number of levels.
    :type num_levels: int
    :return: ``[approx, details_K, ..., details_1]``, coarsest first.
    :rtype: List[Union[keras.KerasTensor, Tuple[keras.KerasTensor, ...]]]
    """
    n_spatial = len(tensor.shape) - 2
    details = []
    approximation = tensor

    for _ in range(num_levels):
        bands = [approximation]
        for axis in range(1, n_spatial + 1):
            bands = [part for band in bands for part in _split_axis(band, axis)]
        details.append(bands[1] if n_spatial == 1 else tuple(bands[1:]))
        approximation = bands[0]

    return [approximation] + details[::-1]


def _merge_axis(
        low: keras.KerasTensor, high: keras.KerasTensor, axis: int
) -> keras.KerasTensor:
    """Undo :func:`_split_axis` along one spatial axis.

    :param low: Sum branch produced by the split.
    :type low: keras.KerasTensor
    :param high: Difference branch produced by the split.
    :type high: keras.KerasTensor
    :param axis: Index of the axis the split was taken along.
    :type axis: int
    :return: The interleaved samples, twice as long along ``axis``.
    :rtype: keras.KerasTensor
    """
    rank = len(low.shape)
    root2 = keras.ops.sqrt(keras.ops.cast(2.0, low.dtype))
    first = (low + high) / root2
    second = (low - high) / root2

    # Interleave along ``axis``: move it last, rebuild the doubled length from
    # the two halves, then move it back.
    forward = list(range(rank))
    forward.append(forward.pop(axis))
    inverse = [0] * rank
    for position, source in enumerate(forward):
        inverse[source] = position

    first_t = keras.ops.transpose(first, forward)
    second_t = keras.ops.transpose(second, forward)

    length = keras.ops.shape(first_t)[-1]
    positions = keras.ops.arange(length * 2)
    source_index = positions // 2
    is_odd = keras.ops.cast(positions % 2, "bool")

    interleaved = keras.ops.where(
        is_odd,
        keras.ops.take(second_t, source_index, axis=-1),
        keras.ops.take(first_t, source_index, axis=-1),
    )
    return keras.ops.transpose(interleaved, inverse)


def _reconstruct(
        bands: List[Union[keras.KerasTensor, Tuple[keras.KerasTensor, ...]]],
        num_levels: int,
) -> keras.KerasTensor:
    """Inverse of :func:`_decompose` for even-length axes.

    :param bands: ``[approx, details_K, ..., details_1]``, as returned by the
        decomposition.
    :type bands: list
    :param num_levels: Number of levels the bands were produced with.
    :type num_levels: int
    :return: The reconstructed signal.
    :rtype: keras.KerasTensor
    """
    if len(bands) != num_levels + 1:
        raise ValueError(
            f"expected {num_levels + 1} bands for num_levels={num_levels}, "
            f"got {len(bands)}"
        )

    approximation = bands[0]
    n_spatial = len(approximation.shape) - 2

    # ``bands[1]`` is the coarsest level, so the levels are undone in order.
    for level_bands in bands[1:]:
        parts = [approximation] + (
            list(level_bands) if isinstance(level_bands, tuple) else [level_bands]
        )
        # The last axis applied by the forward pass is the least significant
        # bit, so it is undone first.
        for axis in range(n_spatial, 0, -1):
            parts = [
                _merge_axis(parts[i], parts[i + 1], axis)
                for i in range(0, len(parts), 2)
            ]
        approximation = parts[0]

    return approximation


# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.signal_processing.haar_wavelet_decomposition")
class HaarWaveletDecomposition(keras.layers.Layer):
    """
    Perform Haar Discrete Wavelet Transform (DWT) decomposition.

    Decomposes an input signal into multiple frequency bands using the Haar
    wavelet basis, computing averages (low-pass / approximation) and differences
    (high-pass / detail) at each level with normalization factor 1/sqrt(2).
    Supports 1D signals [batch, seq_len, channels], 2D signals [batch, H, W,
    channels] producing (LL, LH, HL, HH) subbands, and 3D signals [batch, D,
    H, W, channels] producing 7 detail subbands per level.

    Subband letters: the first letter is the filter along the first spatial
    axis, the second letter the next axis, and so on; ``L`` is the sum branch
    and ``H`` the difference branch. So in 2D, ``LH`` is low along height and
    high along width.

    Architecture:

    .. code-block:: text

        ┌────────────────────────────────────────────┐
        │  Input (1D/2D/3D signal)                   │
        └──────────────────┬─────────────────────────┘
                           ▼
        ┌────────────────────────────────────────────┐
        │  For each decomposition level (1..K):      │
        │  ┌────────────┬────────────┐               │
        │  │  Low-pass  │  High-pass │  (1D)         │
        │  │  (approx)  │  (detail)  │               │
        │  └─────┬──────┴─────┬──────┘               │
        │        │            │                      │
        │  ┌─────┴─────┐ ┌────┴─────────────────┐    │
        │  │ LL (next  │ │ LH, HL, HH           │(2D)│
        │  │  input)   │ │ (detail subbands)    │    │
        │  └───────────┘ └──────────────────────┘    │
        └──────────────────┬─────────────────────────┘
                           ▼
        ┌─────────────────────────────────────────────┐
        │  Output: [approx, details_K, ..., details_1]│
        └─────────────────────────────────────────────┘

    :param num_levels: Number of decomposition levels. Each level floor-halves
        the resolution along each dimension (an odd length is truncated to
        ``(L // 2) * 2`` first), so after ``K`` levels the approximation is
        ``L // 2 ** K`` long. Defaults to 3. This layer does not refuse a
        ``num_levels`` that drives a dimension to 0: the reductions downstream
        are what break, so callers must bound it against their own input
        length (``PRISM.__init__`` is one such caller).
    :type num_levels: int
    :param kwargs: Additional arguments for the Layer base class.
    """

    def __init__(
        self,
        num_levels: int = 3,
        **kwargs: Any
    ) -> None:
        """Initialize the Haar Wavelet Decomposition layer.

        :param num_levels: Number of decomposition levels.
        :type num_levels: int
        :param kwargs: Additional layer arguments.
        """
        super().__init__(**kwargs)

        self.num_levels = as_positive_int(
            num_levels, "num_levels", layer="HaarWaveletDecomposition"
        )
        self._ndim: Optional[int] = None

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the layer by determining input dimensionality.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If input rank is not 3, 4, or 5.
        """
        rank = len(input_shape)

        if rank == 3:
            # [batch, seq_len, channels] -> 1D signal
            self._ndim = 1
        elif rank == 4:
            # [batch, height, width, channels] -> 2D signal
            self._ndim = 2
        elif rank == 5:
            # [batch, depth, height, width, channels] -> 3D signal
            self._ndim = 3
        else:
            raise ValueError(
                f"Input must have rank 3 (1D), 4 (2D), or 5 (3D), "
                f"got rank {rank} with shape {input_shape}"
            )

        super().build(input_shape)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> List[Union[keras.KerasTensor, Tuple[keras.KerasTensor, ...]]]:
        """Apply Haar DWT decomposition.

        :param inputs: Input tensor. A non-floating input is cast to the
            compute dtype.
        :type inputs: keras.KerasTensor
        :param training: Training mode flag (unused).
        :type training: Optional[bool]
        :return: List of frequency bands, COARSEST FIRST:
            ``[approx, detail_K, ..., detail_1]``. For 1D the detail entries
            are tensors; for 2D/3D they are tuples of detail coefficients.
        :rtype: List[Union[keras.KerasTensor, Tuple[keras.KerasTensor, ...]]]
        """
        if not keras.backend.is_float_dtype(inputs.dtype):
            inputs = keras.ops.cast(inputs, self.compute_dtype)
        return _decompose(inputs, self.num_levels)

    def compute_output_shape(
        self,
        input_shape: Tuple[Optional[int], ...]
    ) -> List[Union[Tuple[Optional[int], ...], Tuple[Tuple[Optional[int], ...], ...]]]:
        """Compute output shapes for all frequency bands.

        :param input_shape: Input shape tuple.
        :type input_shape: Tuple[Optional[int], ...]
        :return: List of output shapes for each band/level, coarsest first.
        :rtype: List[Union[Tuple[Optional[int], ...], Tuple[Tuple[Optional[int], ...], ...]]]
        :raises ValueError: If the rank is not 3, 4 or 5.
        """
        rank = len(input_shape)
        if rank not in (3, 4, 5):
            raise ValueError(
                f"Input must have rank 3 (1D), 4 (2D), or 5 (3D), "
                f"got rank {rank}"
            )

        n_spatial = rank - 2
        batch, channels = input_shape[0], input_shape[-1]

        # A detail band has the size of the approximation its level produced,
        # not twice the next coarser one: an odd intermediate length is
        # truncated before halving.
        sizes = list(input_shape[1:-1])
        level_sizes = []
        for _ in range(self.num_levels):
            sizes = [None if size is None else size // 2 for size in sizes]
            level_sizes.append(tuple(sizes))

        shapes: List[Any] = [(batch, *level_sizes[-1], channels)]
        for level in reversed(level_sizes):
            detail_shape = (batch, *level, channels)
            shapes.append(
                detail_shape if n_spatial == 1
                else tuple(detail_shape for _ in range(2 ** n_spatial - 1))
            )
        return shapes

    def get_config(self) -> Dict[str, Any]:
        """Return configuration for serialization.

        :return: Configuration dictionary.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "num_levels": self.num_levels,
        })
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.signal_processing.haar_wavelet_decomposition")
class HaarWaveletReconstruction(keras.layers.Layer):
    """Rebuild a signal from the bands :class:`HaarWaveletDecomposition` returns.

    Takes the list ``[approx, details_K, ..., details_1]`` and undoes one level
    at a time, coarsest first, interleaving the sum and difference branches back
    along every spatial axis. The round trip is exact when every axis was even
    at every level; a truncated (odd) axis is not restored, because the samples
    the decomposition dropped are gone.

    Architecture:

    .. code-block:: text

        ┌────────────────────────────────────────────┐
        │  [approx, details_K, ..., details_1]       │
        └──────────────────┬─────────────────────────┘
                           ▼
        ┌────────────────────────────────────────────┐
        │  For each level, coarsest to finest:       │
        │  merge the band pairs along each axis,     │
        │  last axis first (it was applied last)     │
        └──────────────────┬─────────────────────────┘
                           ▼
        ┌────────────────────────────────────────────┐
        │  Reconstructed signal, input rank          │
        └────────────────────────────────────────────┘

    :param num_levels: Number of levels the bands were produced with. Must be
        >= 1.
    :type num_levels: int
    :param kwargs: Additional arguments for the Layer base class.
    """

    def __init__(
        self,
        num_levels: int = 3,
        **kwargs: Any
    ) -> None:
        """Initialize the reconstruction layer.

        :param num_levels: Number of decomposition levels to undo.
        :type num_levels: int
        :param kwargs: Additional layer arguments.
        """
        super().__init__(**kwargs)
        self.num_levels = as_positive_int(
            num_levels, "num_levels", layer="HaarWaveletReconstruction"
        )

    def call(
        self,
        bands: List[Union[keras.KerasTensor, Tuple[keras.KerasTensor, ...]]],
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Reconstruct the signal from its bands.

        :param bands: ``[approx, details_K, ..., details_1]``, coarsest first.
        :type bands: list
        :param training: Training mode flag (unused).
        :type training: Optional[bool]
        :return: The reconstructed signal.
        :rtype: keras.KerasTensor
        """
        return _reconstruct(list(bands), self.num_levels)

    def compute_output_shape(
        self,
        input_shape: Any
    ) -> Tuple[Optional[int], ...]:
        """Compute the reconstructed shape from the approximation's shape.

        :param input_shape: Shape of the approximation band, or the list of
            band shapes the decomposition reports.
        :type input_shape: Any
        :return: The reconstructed shape, twice the approximation along every
            spatial axis for each level.
        :rtype: Tuple[Optional[int], ...]
        """
        approximation = (
            input_shape[0] if isinstance(input_shape, (list, tuple))
            and isinstance(input_shape[0], (list, tuple))
            else input_shape
        )
        if len(approximation) not in (3, 4, 5):
            raise ValueError(
                "Input must have rank 3 (1D), 4 (2D), or 5 (3D), "
                f"got rank {len(approximation)}"
            )
        batch, channels = approximation[0], approximation[-1]
        sizes = list(approximation[1:-1])
        for _ in range(self.num_levels):
            sizes = [None if size is None else size * 2 for size in sizes]
        return (batch, *sizes, channels)

    def get_config(self) -> Dict[str, Any]:
        """Return configuration for serialization.

        :return: Configuration dictionary.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "num_levels": self.num_levels,
        })
        return config

# ---------------------------------------------------------------------
