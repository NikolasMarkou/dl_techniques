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
    "cell_embedder_map",
    "attention_block_map",
    "induced_block_map",
    "column_stage_map",
    "row_stage_map",
]

#: One entry of a weight map: ``(official tensor name, Keras variable, transform)``,
#: where ``transform`` maps the official array (PyTorch layout) to the variable's layout.
WeightMapEntry = Tuple[str, keras.Variable, Callable[[np.ndarray], np.ndarray]]

# ---------------------------------------------------------------------


def _transpose(t: np.ndarray) -> np.ndarray:
    """PyTorch ``nn.Linear`` weight ``[out, in]`` to a Keras ``Dense`` kernel ``[in, out]``."""
    return np.transpose(t)


def _same(t: np.ndarray) -> np.ndarray:
    """Biases, norm weights, ``per_dim_scale`` and ``rope.freqs`` keep their layout."""
    return t


def _add_leading_axis(t: np.ndarray) -> np.ndarray:
    """Official ``ind_vectors`` ``[R, D]`` to the ``RegisterTokens`` bank ``(1, R, D)``."""
    return np.reshape(t, (1,) + tuple(t.shape))


def cell_embedder_map(embedder: "keras.layers.Layer", prefix: str) -> List[WeightMapEntry]:
    """Pair the official tensors of the cell embedder with the variables of a ``TabFMCellEmbedder``.

    Interface contract: ``embedder`` is a built ``TabFMCellEmbedder`` and ``prefix`` is
    the official name of the module (``"cell_embedder"``). Returns 7 entries
    (classification) or 10 (regression), each official name once and each variable once,
    in this order: ``<prefix>.fourier_frequencies`` and ``<prefix>.fourier_frequencies_cat``
    (the non-trainable banks ``[group_size, num_freq]``, the checkpoint's own values),
    ``<prefix>.in_linear.{weight,bias}`` and ``<prefix>.in_linear_cat.{weight,bias}``
    (kernels transposed), then the label embedder: classification
    ``<prefix>.y_embedder_lookup.weight`` (``[max_classes, embed_dim]``, an
    ``Embedding`` table, NOT transposed), regression
    ``<prefix>.y_embedder_lookup.layers.0.{weight,bias}`` -> ``fc1`` and
    ``<prefix>.y_embedder_lookup.layers.1.{weight,bias}`` -> ``fc2`` (kernels transposed).
    Raises ``ValueError`` when ``embedder`` is not built.

    :param embedder: The built ``TabFMCellEmbedder`` to fill.
    :type embedder: keras.layers.Layer
    :param prefix: The official name of the module, without a trailing dot.
    :type prefix: str
    :return: The weight map of the cell embedder.
    :rtype: List[WeightMapEntry]
    :raises ValueError: If ``embedder`` is not built.
    """
    if not embedder.built:
        raise ValueError(
            "cell_embedder_map needs a built embedder (its variables are created in "
            "build()); call embedder.build((None, None, None)) or run it once first")

    entries: List[WeightMapEntry] = [
        (f"{prefix}.fourier_frequencies", embedder.fourier_frequencies, _same),
        (f"{prefix}.fourier_frequencies_cat", embedder.fourier_frequencies_cat, _same),
    ]
    for name in ("in_linear", "in_linear_cat"):
        layer = getattr(embedder, name)
        entries += [
            (f"{prefix}.{name}.weight", layer.kernel, _transpose),
            (f"{prefix}.{name}.bias", layer.bias, _same),
        ]
    lookup = embedder.y_embedder_lookup
    if embedder.task == "classification":
        entries.append((f"{prefix}.y_embedder_lookup.weight", lookup.embeddings, _same))
    else:
        for index, layer in enumerate((lookup.fc1, lookup.fc2)):
            entries += [
                (f"{prefix}.y_embedder_lookup.layers.{index}.weight", layer.kernel, _transpose),
                (f"{prefix}.y_embedder_lookup.layers.{index}.bias", layer.bias, _same),
            ]
    return entries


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


def induced_block_map(block: "keras.layers.Layer", prefix: str) -> List[WeightMapEntry]:
    """Pair the 43 official tensors of one induced set attention block with its variables.

    Interface contract: ``block`` is a built ``TabFMInducedBlock`` and ``prefix`` is the
    official name of the block (for example ``"col_embedder.tf_col.blocks.0"``). Returns
    exactly 43 entries, each official name once and each variable once, in the order
    ``<prefix>.ind_vectors`` (``[num_inds, dim]``, reshaped to the ``RegisterTokens``
    bank ``(1, num_inds, dim)``), then the 21 names of ``<prefix>.mab1`` and the 21 of
    ``<prefix>.mab2`` (see :func:`attention_block_map`). Raises ``ValueError`` when
    ``block`` is not built.

    :param block: The built ``TabFMInducedBlock`` to fill.
    :type block: keras.layers.Layer
    :param prefix: The official name of the block, without a trailing dot.
    :type prefix: str
    :return: The weight map of the block.
    :rtype: List[WeightMapEntry]
    :raises ValueError: If ``block`` is not built.
    """
    if not block.built:
        raise ValueError(
            "induced_block_map needs a built block (its variables are created in "
            "build()); call block.build((None, None, dim)) or run it once first")
    entries: List[WeightMapEntry] = [
        (f"{prefix}.ind_vectors", block.ind_vectors.register_tokens, _add_leading_axis),
    ]
    entries += attention_block_map(block.mab1, f"{prefix}.mab1")
    entries += attention_block_map(block.mab2, f"{prefix}.mab2")
    return entries


def column_stage_map(stage: "keras.layers.Layer", prefix: str) -> List[WeightMapEntry]:
    """Pair the official tensors of one column stage with the variables of a ``TabFMColumnStage``.

    Interface contract: ``stage`` is a built ``TabFMColumnStage`` and ``prefix`` is the
    official name of the stage (``"col_embedder"`` or ``"col_embedder_2"``). Returns
    ``43 * num_blocks + 3`` entries, each official name once and each variable once:
    ``<prefix>.tf_col.blocks.<i>.*`` for every block (see :func:`induced_block_map`),
    then ``<prefix>.out_w.weight`` (transposed), ``<prefix>.out_w.bias`` and
    ``<prefix>.ln_w.weight``. Raises ``ValueError`` when ``stage`` is not built.

    :param stage: The built ``TabFMColumnStage`` to fill.
    :type stage: keras.layers.Layer
    :param prefix: The official name of the stage, without a trailing dot.
    :type prefix: str
    :return: The weight map of the stage.
    :rtype: List[WeightMapEntry]
    :raises ValueError: If ``stage`` is not built.
    """
    if not stage.built:
        raise ValueError(
            "column_stage_map needs a built stage (its variables are created in "
            "build()); call stage.build((None, None, None, dim)) or run it once first")
    entries: List[WeightMapEntry] = []
    for index, block in enumerate(stage.blocks):
        entries += induced_block_map(block, f"{prefix}.tf_col.blocks.{index}")
    entries += [
        (f"{prefix}.out_w.weight", stage.out_w.kernel, _transpose),
        (f"{prefix}.out_w.bias", stage.out_w.bias, _same),
        (f"{prefix}.ln_w.weight", stage.ln_w.scale, _same),
    ]
    return entries


def row_stage_map(stage: "keras.layers.Layer", prefix: str) -> List[WeightMapEntry]:
    """Pair the official tensors of one row stage with the variables of a ``TabFMRowStage``.

    Interface contract: ``stage`` is a built ``TabFMRowStage`` and ``prefix`` is the
    official name of the stage (``"row_interactor"`` or ``"row_interactor_2"``). Returns
    ``21 * num_blocks + 2`` entries, each official name once and each variable once:
    ``<prefix>.tf_row.rope.freqs`` (the non-trainable ``rope_freqs`` weight, the
    checkpoint's own bf16-rounded values, never recomputed), ``<prefix>.tf_row.blocks.<i>.*``
    for every block (see :func:`attention_block_map`) and ``<prefix>.out_ln.weight``.
    Raises ``ValueError`` when ``stage`` is not built.

    :param stage: The built ``TabFMRowStage`` to fill.
    :type stage: keras.layers.Layer
    :param prefix: The official name of the stage, without a trailing dot.
    :type prefix: str
    :return: The weight map of the stage.
    :rtype: List[WeightMapEntry]
    :raises ValueError: If ``stage`` is not built.
    """
    if not stage.built:
        raise ValueError(
            "row_stage_map needs a built stage (its variables are created in "
            "build()); call stage.build((None, None, None, dim)) or run it once first")
    entries: List[WeightMapEntry] = [
        (f"{prefix}.tf_row.rope.freqs", stage.rope_freqs, _same),
    ]
    for index, block in enumerate(stage.blocks):
        entries += attention_block_map(block, f"{prefix}.tf_row.blocks.{index}")
    entries.append((f"{prefix}.out_ln.weight", stage.out_ln.scale, _same))
    return entries

# ---------------------------------------------------------------------
