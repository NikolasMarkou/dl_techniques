#!/usr/bin/env python3
"""
Window-length detection shared by the time-series ``export.py`` scripts that remain.

This module once held the ~95%-identical ONNX export core of the per-trainer ``export.py`` scripts for the standard
single-tensor models (``tirex``, ``prism``, ``mdn``, ``nbeats``, ``xlstm``, ``ets``) as three functions: an argument parser, an
export-to-ONNX function and a Keras-versus-ONNX-Runtime verifier. Plan 0cf2bb0d deleted those six exporters (``python -m train
export`` covers every family, D-044) and with them the three functions, which had no other caller and no test (D-053). One
function stays:

  - :func:`detect_input_length` -- recover the context/window length from a loaded model (its input shape, then a caller-supplied
    ordered list of config keys, then a default). The one caller is ``train.time_series.deepar.export``; ``deepar`` consumes a
    dict input and ``adaptive_ema`` exports a scan-unrolled graph, so both keep their own export and verify bodies.

Design notes:
  - This is a shared library: it does NOT mutate global process state on import (it does not set ``CUDA_VISIBLE_DEVICES``).
  - All messaging goes through ``dl_techniques.utils.logger`` (no ``print``), per repo convention.
"""

from typing import List, Optional

import keras

from dl_techniques.utils.logger import logger


def detect_input_length(
        model: keras.Model,
        config_keys: List[str],
        default: Optional[int] = None,
) -> int:
    """Detect the input (context/window) length of a loaded time-series model.

    Mirrors the 3-step detection logic of the per-trainer export scripts, with
    the config key(s) made a parameter so each caller can pass the key its model
    stores the length under (e.g. ``['input_length']`` for tirex,
    ``['context_len']`` for prism, ``['backcast_length']`` for nbeats).

    Detection order:
      1. ``model.input_shape`` — if it is a tuple with a concrete time dimension
         at axis 1, return it.
      2. Each key in ``config_keys`` (in order) against ``model.get_config()``;
         the first present key wins.
      3. ``default`` if provided.

    Args:
        model: A built/loaded Keras model.
        config_keys: Ordered list of ``get_config()`` keys to try after the
            input-shape probe. The first key present in the config is used.
        default: Fallback length returned (with a warning) when neither the
            input shape nor any config key yields a length. If ``None`` and
            nothing is detectable, a ``ValueError`` is raised.

    Returns:
        The detected input length.

    Raises:
        ValueError: If the length cannot be detected and ``default`` is ``None``.
    """
    # 1. Try the model's input shape (concrete time dim at axis 1).
    if getattr(model, "input_shape", None) is not None:
        input_shape = model.input_shape
        if isinstance(input_shape, tuple) and len(input_shape) >= 2:
            if input_shape[1] is not None:
                return int(input_shape[1])

    # 2. Try each config key in order.
    config = model.get_config()
    for key in config_keys:
        if key in config and config[key] is not None:
            return int(config[key])

    # 3. Fall back to the default, or fail loudly.
    if default is not None:
        logger.warning(
            "Could not auto-detect input length from input_shape or config "
            "keys %s. Using default %d.",
            config_keys, default,
        )
        return int(default)

    raise ValueError(
        f"Could not detect input length: input_shape has no concrete time "
        f"dimension and none of the config keys {config_keys} are present in "
        f"model.get_config(). Pass an explicit input_length or a default."
    )
