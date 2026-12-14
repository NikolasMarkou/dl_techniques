"""Padding helpers shared by the ``signal_processing`` layers.

``symmetric_same_pad`` used to live in ``gaussian_filter.py`` and was imported
from there by two other modules, which made a padding utility part of a layer's
public surface. It lives here now; ``gaussian_filter`` re-exports it so existing
imports keep working.
"""

from typing import Optional, Sequence

import keras

from dl_techniques.utils.logger import warn_once

# ---------------------------------------------------------------------


def symmetric_same_pad(
        inputs: keras.KerasTensor,
        kernel_size: Sequence[int],
        strides: Sequence[int],
        data_format: str = "channels_last",
) -> Optional[keras.KerasTensor]:
    """Mirror-pad ``inputs`` so a ``'valid'`` convolution matches a ``'same'`` one.

    The pad widths are the ones ``'same'`` zero padding would use (total
    ``max((ceil(n / s) - 1) * s + k - n, 0)`` per axis, the smaller half first),
    so output size and sampling phase are unchanged and only the border values
    differ. Returns ``None`` (and logs a one-time warning, because the border is
    then zero-padded) when the widths cannot be used: a stride above 1 on an axis
    of unknown length, or a pad wider than its axis, which mirror padding cannot
    fill. The caller then falls back to ``'same'``.

    Both checks read STATIC shapes. On an axis of unknown length the "pad wider
    than the axis" test cannot run, so a runtime input smaller than its pad
    fails inside ``keras.ops.pad`` rather than falling back; keep such an input
    at least as large as ``kernel_size`` or use ``padding='same'``.

    :param inputs: 4D tensor.
    :type inputs: keras.KerasTensor
    :param kernel_size: ``(kernel_h, kernel_w)``.
    :type kernel_size: Sequence[int]
    :param strides: ``(stride_h, stride_w)``.
    :type strides: Sequence[int]
    :param data_format: ``"channels_last"`` or ``"channels_first"``.
    :type data_format: str
    :return: The padded tensor, or ``None``.
    :rtype: Optional[keras.KerasTensor]
    """
    axes = (1, 2) if data_format == "channels_last" else (2, 3)
    pads = []
    for axis, k, stride in zip(axes, kernel_size, strides):
        size = inputs.shape[axis]
        if size is None:
            if stride != 1:
                warn_once(
                    "padding='symmetric' fell back to zero 'same' padding "
                    "because an axis has unknown length and a stride above 1; "
                    "the border is zero-padded for these calls."
                )
                return None
            total = k - 1
        else:
            out = -(-size // stride)
            total = max((out - 1) * stride + k - size, 0)
            if total - total // 2 > size:
                warn_once(
                    "padding='symmetric' fell back to zero 'same' padding "
                    "because the pad is wider than the axis it mirrors; the "
                    "border is zero-padded for these calls."
                )
                return None
        pads.append((total // 2, total - total // 2))

    if data_format == "channels_last":
        pad_width = [[0, 0], list(pads[0]), list(pads[1]), [0, 0]]
    else:
        pad_width = [[0, 0], [0, 0], list(pads[0]), list(pads[1])]
    return keras.ops.pad(inputs, pad_width, mode="symmetric")

# ---------------------------------------------------------------------
