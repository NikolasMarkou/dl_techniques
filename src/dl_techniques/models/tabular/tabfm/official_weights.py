"""Map the official TabFM PyTorch tensors onto the Keras variables of a TabFM model.

TabFM (``tabfm-1.0.0``) is the tabular foundation model of Google Research. Its
PyTorch checkpoints are published as ``model.safetensors`` files (one for
classification, one for regression) at
https://huggingface.co/google/tabfm-1.0.0-pytorch, and the reference code is
``google-research/tabfm`` (``tabfm/src/pytorch/model.py``).

This module holds the strict pairing of every official tensor name with the one
Keras variable it fills, and the transform from the PyTorch layout to the Keras
layout (a ``nn.Linear`` weight ``[out, in]`` becomes a ``Dense`` kernel
``[in, out]``; norm weights, biases and ``per_dim_scale`` are unchanged). It
mirrors the shape of ``dl_techniques.models.vision.dino.official_weights``: an
entry is ``(official name, variable, transform)``.

License
-------
The TabFM weights are published under the ``tabfm-non-commercial-v1.0`` license:
non-commercial, non-production use only, and the TabFM model or a Derivative of it
may not be distributed. A converted Keras file is such a Derivative. This
repository therefore ships no weights and no converted file, and nothing here
downloads one: the user downloads the official checkpoint, accepts its license and
loads it on their own machine into a model built from this code. The TabFM source
code is Apache-2.0; read the license text on the model card before using the
weights.

References:
    - Google Research, TabFM. https://github.com/google-research/tabfm
    - Official weights and license: https://huggingface.co/google/tabfm-1.0.0-pytorch
"""

from typing import Callable, List, Tuple

import keras
import numpy as np

# ---------------------------------------------------------------------

__all__ = [
    "WeightMapEntry",
    "attention_block_map",
]

#: One entry of a weight map: ``(official tensor name, Keras variable, transform)``,
#: where ``transform`` maps the official array (PyTorch layout) to the variable's layout.
WeightMapEntry = Tuple[str, keras.Variable, Callable[[np.ndarray], np.ndarray]]

# ---------------------------------------------------------------------


def _transpose(t: np.ndarray) -> np.ndarray:
    """PyTorch ``nn.Linear`` weight ``[out, in]`` to a Keras ``Dense`` kernel ``[in, out]``."""
    return np.transpose(t)


def _same(t: np.ndarray) -> np.ndarray:
    """Biases, norm weights and ``per_dim_scale`` keep their layout."""
    return t


def attention_block_map(block: "keras.layers.Layer", prefix: str) -> List[WeightMapEntry]:
    """Pair the 21 official tensors of one attention block with the block's variables.

    Interface contract: ``block`` is a built ``TabFMAttentionBlock`` and ``prefix`` is
    the official name of the block (for example ``"icl_predictor.tf_icl.blocks.0"`` or
    ``"col_embedder.tf_col.blocks.0.mab1"``). Returns exactly 21 entries in a fixed
    order, each official name once and each variable once. A name is
    ``<prefix>.attn.<q_proj|k_proj|v_proj|out_proj>.<weight|bias>``,
    ``<prefix>.attn.<query_ln|key_ln>.weight``, ``<prefix>.attn.per_dim_scale``,
    ``<prefix>.<pre_attn_ln|post_attn_ln|pre_ff_ln|post_ff_ln>.weight`` or
    ``<prefix>.<linear1_gate|linear1|linear2>.<weight|bias>``. The three feed-forward
    names map ``linear1_gate`` -> ``ffn.gate_proj`` (the silu-activated branch),
    ``linear1`` -> ``ffn.up_proj`` and ``linear2`` -> ``ffn.down_proj``. Raises
    ``ValueError`` when ``block`` is not built (its variables do not exist yet).

    :param block: The built ``TabFMAttentionBlock`` to fill.
    :type block: keras.layers.Layer
    :param prefix: The official name of the block, without a trailing dot.
    :type prefix: str
    :return: The weight map of the block.
    :rtype: List[WeightMapEntry]
    :raises ValueError: If ``block`` is not built.
    """
    if not block.built:
        raise ValueError(
            "attention_block_map needs a built block (its variables are created in "
            "build()); call block.build((None, None, dim)) or run it once first")

    entries: List[WeightMapEntry] = []
    for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
        layer = getattr(block, proj)
        entries += [
            (f"{prefix}.attn.{proj}.weight", layer.kernel, _transpose),
            (f"{prefix}.attn.{proj}.bias", layer.bias, _same),
        ]
    entries += [
        (f"{prefix}.attn.query_ln.weight", block.query_ln.scale, _same),
        (f"{prefix}.attn.key_ln.weight", block.key_ln.scale, _same),
        (f"{prefix}.attn.per_dim_scale", block.per_dim_scale, _same),
    ]
    for norm in ("pre_attn_ln", "post_attn_ln", "pre_ff_ln", "post_ff_ln"):
        entries.append((f"{prefix}.{norm}.weight", getattr(block, norm).scale, _same))
    for official, layer in (
            ("linear1_gate", block.ffn.gate_proj),
            ("linear1", block.ffn.up_proj),
            ("linear2", block.ffn.down_proj),
    ):
        entries += [
            (f"{prefix}.{official}.weight", layer.kernel, _transpose),
            (f"{prefix}.{official}.bias", layer.bias, _same),
        ]
    return entries

# ---------------------------------------------------------------------
