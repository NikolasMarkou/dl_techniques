"""
Provide utilities to adapt Keras layer weights for spectral analysis.

This module serves as a crucial bridge between the high-level Keras API and
the low-level mathematical requirements of spectral analysis. The core
challenge in analyzing neural network weights is that different layer types
(Dense, Conv2D, Embedding, etc.) store their learnable parameters in
tensors of varying shapes and semantics. Spectral methods, however,
fundamentally operate on 2D matrices.

Architecture and Purpose
-----------------------
The primary architectural function of this module is to act as an adapter. It
abstracts away the heterogeneity of Keras layers, providing a standardized
interface for the `spectral_metrics` module. It inspects a given Keras
layer, identifies its type, and intelligently extracts and reshapes its
weight tensor into a 2D matrix representation upon which eigenvalue
decomposition can be performed. This allows the core analysis logic to remain
agnostic to the specifics of layer architecture.

Foundational Mathematics: Tensor Matricization
----------------------------------------------
The most critical transformation occurs in `get_weight_matrices` for
convolutional layers. A standard Conv2D layer's weights are stored in a 4D
tensor of shape `(kernel_height, kernel_width, in_channels, out_channels)`.
To analyze its spectral properties, this tensor must be "unfolded" or
"matricized" into a 2D matrix.

This module implements the matricization WeightWatcher uses, where the tensor
is reshaped into a matrix `W_matrix` of shape
`(kernel_height * kernel_width * in_channels, out_channels)`.

.. warning::
   DECISION plan-2026-10-05-analyzer-audit/F-057: this reshaping does **NOT** yield the
   spectrum of the convolution operator, and an earlier version of this docstring claimed
   it did. For a channel-last kernel, folding `(kh, kw, in_c)` into one row index makes
   that index a *mixed* `(dy, dx, c_in)` coordinate, which is not the contraction index of
   the convolution's linear map. The SVD-preserving matricization is the **traced** form
   `(kh*kw, in_c*out_c)`, or a per-shift block — not this one.

   What is true, and what the metrics here actually describe: the singular values of
   `W_matrix` are the singular values of a *linear operator built from the kernel's
   entries*, weighted by the `kh*kw` fold. That is useful and is what WeightWatcher
   reports, so the CONVENTION is kept deliberately — it is what makes these numbers
   comparable to published WeightWatcher results, and it is asserted by
   ``TestGlorotFactorMatchesKerasOwnFans``. Only the justification was wrong.
   ``README.md`` states the correct version: *"Conv2D kernels are matricized
   `(kh, kw, in_c, out_c) -> (kh*kw*in_c, out_c)`, which destroys spatial structure.
   Spectral metrics describe the linear map, not the convolution."* Read the metrics as
   describing the folded matrix, never as the convolution operator itself.

The product
of the kernel dimensions (`kernel_height * kernel_width`) is also extracted
as the receptive field size (`rf`), which can be used for normalization in
more advanced spectral analyses.

References
----------
1.  Rahaman, N., et al. (2019). "On the Spectral Bias of Neural Networks."
    ICML. (Discusses the Fourier analysis of neural network layers, which
    relates to the matricization of convolutional kernels).
2.  Martin, C., & Mahoney, M. W. (2021). "Heavy-Tailed Universals in
    Deep Neural Networks." arXiv preprint arXiv:2106.07590.

"""

import keras
import numpy as np
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.analyzer.constants import LayerType

from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------

def infer_layer_type(layer: keras.layers.Layer) -> LayerType:
    """
    Determine the layer type for a given Keras layer.

    Args:
        layer: Keras layer to analyze.

    Returns:
        LayerType: The inferred type of the layer.
    """
    layer_class = layer.__class__.__name__.lower()

    # DECISION plan-2026-12-03-analyzer-audit/spectral-layer-types
    # These are decided BEFORE the isinstance chain and the substring fall-through,
    # because `'conv2d' in 'conv2dtranspose'` (and in `depthwiseconv2d`,
    # `separableconv2d`) is True and used to route all of them to CONV2D:
    #   * a TRANSPOSED convolution stores its kernel `(*k, out_c, in_c)`, the two channel
    #     axes swapped against `Conv2D`, so the Conv2D fold `(-1, last)` put `in_c` in
    #     the column slot and fed the wrong matrix (and the wrong Glorot fans) to the SVD;
    #   * a depthwise / separable kernel is `(kh, kw, in_c, multiplier)`, so the fold was
    #     a `(kh*kw*in_c, 1)` COLUMN with exactly one singular value, and for a separable
    #     layer the pointwise kernel in `weights_list[1]` was mistaken for the bias.
    #     Neither has a single-matrix reading, so they are UNKNOWN (skipped) rather than
    #     analysed as something they are not.
    if 'transpose' in layer_class:
        for rank, member in ((1, LayerType.CONV1D_TRANSPOSE),
                             (2, LayerType.CONV2D_TRANSPOSE),
                             (3, LayerType.CONV3D_TRANSPOSE)):
            if f'conv{rank}d' in layer_class:
                return member
    if 'depthwise' in layer_class or 'separable' in layer_class:
        return LayerType.UNKNOWN

    # Check by instance type first (more reliable)
    if isinstance(layer, keras.layers.Dense):
        return LayerType.DENSE
    elif isinstance(layer, keras.layers.Conv1D):
        return LayerType.CONV1D
    elif isinstance(layer, keras.layers.Conv2D):
        return LayerType.CONV2D
    elif isinstance(layer, keras.layers.Conv3D):
        return LayerType.CONV3D
    elif isinstance(layer, keras.layers.Embedding):
        return LayerType.EMBEDDING
    elif isinstance(layer, keras.layers.LSTM):
        return LayerType.LSTM
    elif isinstance(layer, keras.layers.GRU):
        return LayerType.GRU
    elif isinstance(layer, (keras.layers.LayerNormalization, keras.layers.BatchNormalization)):
        return LayerType.NORM
    # Fallback to string matching
    elif 'dense' in layer_class:
        return LayerType.DENSE
    elif 'conv1d' in layer_class:
        return LayerType.CONV1D
    elif 'conv2d' in layer_class:
        return LayerType.CONV2D
    elif 'conv3d' in layer_class:
        return LayerType.CONV3D
    elif 'embedding' in layer_class:
        return LayerType.EMBEDDING
    elif 'lstm' in layer_class:
        return LayerType.LSTM
    elif 'gru' in layer_class:
        return LayerType.GRU
    elif any(norm_type in layer_class for norm_type in
             ['layernorm', 'batchnorm', 'groupnorm', 'rmsnormalization', 'rmsnorm',
              'normalization']):
        # DECISION plan-2026-10-05-analyzer-audit/F-065
        # `rmsnormalization` and `normalization` were missing, so
        # `keras.layers.RMSNormalization` and `keras.layers.Normalization` both fell to
        # UNKNOWN and were dropped from the spectral frame entirely — even though the
        # NORM branch exists precisely to SKIP them deliberately, with a recorded
        # rationale (D-010: their ESD is degenerate). Being dropped silently by a
        # substring miss is the same visible outcome for the wrong reason, and it is not
        # the same as being skipped on purpose.
        return LayerType.NORM
    else:
        return LayerType.UNKNOWN

# ---------------------------------------------------------------------

def get_layer_weights_and_bias(layer: keras.layers.Layer) -> Tuple[bool, Optional[np.ndarray], bool, Optional[np.ndarray]]:
    """
    Extract weights and biases from a Keras layer.

    Args:
        layer: Keras layer to extract weights and biases from.

    Returns:
        Tuple containing:
        - has_weights (bool): Whether layer has weights
        - weights (Optional[np.ndarray]): Weight matrix if available, else None
        - has_bias (bool): Whether layer has biases
        - bias (Optional[np.ndarray]): Bias vector if available, else None
    """
    has_weights, has_bias = False, False
    weights, bias = None, None

    layer_type = infer_layer_type(layer)

    # Get layer weights
    try:
        weights_list = layer.get_weights()
    except Exception:
        return has_weights, weights, has_bias, bias

    if len(weights_list) > 0:
        if layer_type in [
            LayerType.DENSE,
            LayerType.CONV1D,
            LayerType.CONV2D,
            LayerType.CONV3D,
            LayerType.CONV1D_TRANSPOSE,
            LayerType.CONV2D_TRANSPOSE,
            LayerType.CONV3D_TRANSPOSE,
            LayerType.EMBEDDING
        ]:
            has_weights = True
            weights = weights_list[0]

            # Check for bias
            if hasattr(layer, 'use_bias') and layer.use_bias and len(weights_list) > 1:
                has_bias = True
                bias = weights_list[1]
        elif layer_type in [LayerType.LSTM, LayerType.GRU]:
            # For RNN layers, we typically have multiple weight matrices
            # For simplicity, we'll take the first one (input weights)
            if len(weights_list) >= 1:
                has_weights = True
                weights = weights_list[0]
        elif layer_type == LayerType.NORM:
            # DECISION plan_2026-06-03_bc986e52/D-010
            # Normalization layers (BatchNorm/LayerNorm/RMSNorm/etc.) carry only 1-D
            # scale/shift (gamma/beta) vectors; their ESD is degenerate, so spectral
            # analysis is skipped explicitly (previously a silent fall-through).
            # WeightWatcher lists NORM as supported but performs no PL/ESD fit on 1-D params.
            # Do NOT build a 1-D-vector ESD path here (degenerate, out of scope); keep has_weights=False.
            logger.debug(
                f"NORM layer '{getattr(layer, 'name', '?')}': 1-D scale params have a "
                f"degenerate ESD; spectral analysis skipped."
            )

    return has_weights, weights, has_bias, bias

# ---------------------------------------------------------------------

_TRANSPOSED_CONVS = (
    LayerType.CONV1D_TRANSPOSE, LayerType.CONV2D_TRANSPOSE, LayerType.CONV3D_TRANSPOSE)

#: Folded convolution types mapped to their number of spatial dimensions.
_FOLDED_CONVS = {
    LayerType.CONV1D: 1, LayerType.CONV2D: 2, LayerType.CONV3D: 3,
    LayerType.CONV1D_TRANSPOSE: 1, LayerType.CONV2D_TRANSPOSE: 2,
    LayerType.CONV3D_TRANSPOSE: 3,
}


def get_weight_matrices(
        weights: np.ndarray,
        layer_type: LayerType) -> Tuple[List[np.ndarray], int, int, float]:
    """
    Extract the weight matrix of a layer's primary kernel.

    A transposed convolution is folded like the matching convolution after its two
    channel axes are swapped, so its columns are ALWAYS the output channels (see
    :func:`infer_layer_type`). An LSTM/GRU's recurrent kernel is added by
    :func:`get_layer_weight_matrices`, which is what the analyzers call.

    Args:
        weights: Layer weights (the primary kernel).
        layer_type: Type of layer.

    Returns:
        Tuple containing:
        - List of weight matrices.
        - N: Maximum dimension.
        - M: Minimum dimension.
        - rf: Receptive field size.
    """
    Wmats = []
    N, M, rf = 0, 0, 1.0

    if layer_type in [LayerType.DENSE, LayerType.EMBEDDING]:
        if weights is None or not isinstance(weights, np.ndarray):
            return [], 0, 0, 1.0
        # Guard: spectral analysis requires 2D weight matrices.
        # EinsumDense and other non-standard layers may have 3D+ kernels.
        if weights.ndim != 2:
            logger.debug(
                f"Skipping spectral analysis for {layer_type.name}: "
                f"expected 2D weights, got {weights.ndim}D shape {weights.shape}")
            return [], 0, 0, 1.0

        Wmats = [weights]
        N, M = max(weights.shape), min(weights.shape)

    elif layer_type in _FOLDED_CONVS:
        if weights is None or not isinstance(weights, np.ndarray):
            return [], 0, 0, 1.0
        kernel = np.swapaxes(weights, -1, -2) if layer_type in _TRANSPOSED_CONVS else weights
        rf = float(np.prod(kernel.shape[:_FOLDED_CONVS[layer_type]]))
        weights_reshaped = kernel.reshape(-1, kernel.shape[-1])
        N, M = max(weights_reshaped.shape), min(weights_reshaped.shape)
        Wmats = [weights_reshaped]

    elif layer_type in [LayerType.LSTM, LayerType.GRU]:
        if weights is None or not isinstance(weights, np.ndarray):
            return [], 0, 0, 1.0
        # LSTM/GRU primary kernel should be 2D; guard anyway.
        if weights.ndim != 2:
            logger.debug(
                f"Skipping spectral analysis for {layer_type.name}: "
                f"expected 2D weights, got {weights.ndim}D shape {weights.shape}")
            return [], 0, 0, 1.0
        N, M = max(weights.shape), min(weights.shape)
        Wmats = [weights]

    return Wmats, N, M, rf


def restore_kernel_shape(
        matrix: np.ndarray, shape: Tuple[int, ...], layer_type: LayerType) -> np.ndarray:
    """Undo :func:`get_weight_matrices`' fold, returning a tensor of the layer's own shape.

    Args:
        matrix: A matrix of the shape ``get_weight_matrices`` produced (possibly smoothed).
        shape: The shape of the layer's original kernel.
        layer_type: The layer's type.

    Returns:
        ``matrix`` reshaped to ``shape``. For a transposed convolution the two channel
        axes are swapped back, so the result can be written into the layer unchanged.
    """
    if layer_type in _TRANSPOSED_CONVS:
        swapped = tuple(shape[:-2]) + (shape[-1], shape[-2])
        return np.swapaxes(matrix.reshape(swapped), -1, -2)
    return matrix.reshape(shape)


def get_layer_weight_matrices(
        layer: keras.layers.Layer) -> Tuple[List[np.ndarray], int, int, float]:
    """Every matrix of a layer that the spectral analysis reads, with their dimensions.

    Identical to :func:`get_weight_matrices` on the layer's primary kernel, except that an
    LSTM/GRU also contributes its RECURRENT kernel. That tensor holds the layer's
    state-to-state dynamics and was silently ignored. The combined ``N`` is the largest
    dimension and ``M`` the largest of the per-matrix smaller dimensions, so no
    matrix is cut below its own rank by the analyzer's ``n_comp = M``.

    Args:
        layer: The layer to read.

    Returns:
        ``(matrices, N, M, rf)`` as for :func:`get_weight_matrices`.
    """
    has_weights, weights, _, _ = get_layer_weights_and_bias(layer)
    if not has_weights:
        return [], 0, 0, 1.0
    layer_type = infer_layer_type(layer)
    matrices, N, M, rf = get_weight_matrices(weights, layer_type)
    if layer_type in (LayerType.LSTM, LayerType.GRU) and matrices:
        weights_list = layer.get_weights()
        if len(weights_list) >= 2 and weights_list[1].ndim == 2:
            recurrent = weights_list[1]
            matrices = matrices + [recurrent]
            N = max(N, max(recurrent.shape))
            M = max(M, min(recurrent.shape))
    return matrices, N, M, rf
