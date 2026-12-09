"""Map and load the official TabFM PyTorch tensors into a Keras ``TabFM`` model.

TabFM (``tabfm-1.0.0``) is the tabular foundation model of Google Research. Its
PyTorch checkpoints are published as two ``model.safetensors`` files at
https://huggingface.co/google/tabfm-1.0.0-pytorch, and the reference code is
``google-research/tabfm`` (``tabfm/src/pytorch/model.py``):

- ``classification/model.safetensors``: the classifier, 913 tensors, 1,639,444,522 elements.
- ``regression/model.safetensors``: the regressor, 918 tensors, 1,647,783,213 elements.

Build the matching model with ``TabFM.from_variant("v1_0_0", task="classification")``
(or ``task="regression"``), run it once or call ``model.build`` so its variables
exist, then call :func:`load_tabfm_safetensors` with the downloaded path. A float32
model of this size needs about 6.6 GB of RAM; the loader streams the file one tensor
at a time and never holds a second copy of the checkpoint.

This module holds the strict pairing of every official tensor name with the one
Keras variable it fills, and the transform from the PyTorch layout to the Keras
layout (a ``nn.Linear`` weight ``[out, in]`` becomes a ``Dense`` kernel
``[in, out]``; norm weights, biases and ``per_dim_scale`` are unchanged). It
mirrors the shape of ``dl_techniques.models.vision.dino.official_weights``: an
entry is ``(official name, variable, transform)``, and the load checks everything
before it assigns anything.

License
-------
The TabFM weights are published under the ``tabfm-non-commercial-v1.0`` license:
non-commercial, non-production use only, and the TabFM model or a Derivative of it
may not be distributed. A converted Keras file is such a Derivative. This
repository therefore ships no weights and no converted file, and nothing here
downloads one: the user downloads the official checkpoint from the URL above,
accepts its license and runs the loader on their own machine into a model built from
this code. Never commit, upload or share a file written from a loaded model. The
model card states that the TabFM source code is Apache-2.0, but the weights license
defines the TabFM Model broadly and restricts Derivatives; read it before using the
weights.

References:
    - Google Research, TabFM. https://github.com/google-research/tabfm
    - Official weights and license: https://huggingface.co/google/tabfm-1.0.0-pytorch
"""

import os
from typing import Callable, Dict, List, Mapping, Sequence, Tuple, Union

import keras
import numpy as np

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------

__all__ = [
    "WeightMapEntry",
    "cell_embedder_map",
    "attention_block_map",
    "induced_block_map",
    "column_stage_map",
    "row_stage_map",
    "tabfm_weight_map",
    "load_tabfm_state_dict",
    "load_tabfm_safetensors",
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


def _mlp_entries(layer: "keras.layers.Layer", prefix: str) -> List[WeightMapEntry]:
    """Pair an upstream ``MLP`` (``<prefix>.layers.{0,1}.{weight,bias}``) with an ``mlp`` factory layer.

    ``layers.0`` is ``fc1`` and ``layers.1`` is ``fc2`` (the activation sits between them
    and has no weights); both kernels are transposed, both biases are unchanged.
    """
    entries: List[WeightMapEntry] = []
    for index, dense in enumerate((layer.fc1, layer.fc2)):
        entries += [
            (f"{prefix}.layers.{index}.weight", dense.kernel, _transpose),
            (f"{prefix}.layers.{index}.bias", dense.bias, _same),
        ]
    return entries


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
        entries += _mlp_entries(lookup, f"{prefix}.y_embedder_lookup")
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


def tabfm_weight_map(model: "keras.Model") -> List[WeightMapEntry]:
    """Pair every official tensor of a ``TabFM`` checkpoint with the one variable it fills.

    Interface contract: ``model`` is a BUILT ``TabFM`` (run it once or call
    ``model.build`` with a dict of shapes). Returns one entry per official tensor, each
    official name once and each variable once, module by module in the order of the
    official state dict (inside one attention block the order is the block map's, see
    :func:`attention_block_map`):
    ``cell_embedder.*``, ``col_embedder.*``, ``cls_tokens`` (``[num_cls, E]``, reshaped to
    the ``RegisterTokens`` bank ``(1, num_cls, E)``), ``row_interactor.*``,
    ``col_embedder_2.*``, ``row_interactor_2.*``, ``icl_predictor.tf_icl.blocks.<i>.*``,
    ``icl_predictor.ln.weight``, the label encoder (classification
    ``icl_predictor.y_encoder.projection.{weight,bias}``, regression
    ``icl_predictor.y_encoder.layers.{0,1}.{weight,bias}``) and, only when the model has
    its decoder, ``icl_predictor.decoder.layers.{0,1}.{weight,bias}``. The two Fourier
    banks and the two rotary frequency vectors are entries too (non-trainable
    variables). Raises ``ValueError`` when ``model`` is not built.

    :param model: The built ``TabFM`` to fill.
    :type model: keras.Model
    :return: The weight map of the model.
    :rtype: List[WeightMapEntry]
    :raises ValueError: If ``model`` is not built.
    """
    if not model.built:
        raise ValueError(
            "tabfm_weight_map needs a built model (its variables are created in "
            "build()); call model.build with a dict of shapes or run it once first")
    entries: List[WeightMapEntry] = cell_embedder_map(model.cell_embedder, "cell_embedder")
    entries += column_stage_map(model.col_embedder, "col_embedder")
    entries.append(("cls_tokens", model.cls_tokens.register_tokens, _add_leading_axis))
    entries += row_stage_map(model.row_interactor, "row_interactor")
    entries += column_stage_map(model.col_embedder_2, "col_embedder_2")
    entries += row_stage_map(model.row_interactor_2, "row_interactor_2")
    for index, block in enumerate(model.icl_blocks):
        entries += attention_block_map(block, f"icl_predictor.tf_icl.blocks.{index}")
    entries.append(("icl_predictor.ln.weight", model.icl_ln.scale, _same))
    if model.task == "classification":
        entries += [
            ("icl_predictor.y_encoder.projection.weight", model.icl_y_encoder.kernel, _transpose),
            ("icl_predictor.y_encoder.projection.bias", model.icl_y_encoder.bias, _same),
        ]
    else:
        entries += _mlp_entries(model.icl_y_encoder, "icl_predictor.y_encoder")
    if model.icl_decoder is not None:
        entries += _mlp_entries(model.icl_decoder, "icl_predictor.decoder")
    return entries


# ---------------------------------------------------------------------
# The strict loader
# ---------------------------------------------------------------------


def _checked_entries(
        model: "keras.Model", shapes: Mapping[str, Sequence[int]],
) -> List[WeightMapEntry]:
    """Validate an official tensor inventory against ``model``; return the entries to assign.

    Interface contract: ``shapes`` maps every official tensor name present to its shape
    (PyTorch layout); no tensor data is read. Returns ``tabfm_weight_map(model)``
    unchanged when, and only when, every check passes. Raises ``ValueError`` naming the
    offenders (up to eight of each kind) when ``model`` has no decoder
    (``include_top=False``), when it is not built, when a mapped official name is missing,
    when ``shapes`` holds a name the map does not use, when a tensor's shape after its
    transform differs from its variable's, when a variable of the model is filled by no
    entry, or when a variable is filled by two entries. Assigns nothing.
    """
    # DECISION plan-2026-12-09T083124-23afd826/D-019
    # Do NOT relax this to a partial load (skip_mismatch, by-name best effort, drop the
    # decoder tensors for include_top=False, warn and continue): a variable that silently
    # stays at its initialisation is a randomly initialised model reported as pretrained.
    # Check every name, shape and fill first; assign only when all of them hold.
    if getattr(model, "icl_decoder", None) is None:
        raise ValueError(
            "the official TabFM checkpoints hold the decoder tensors "
            "(icl_predictor.decoder.*), which a model built with include_top=False "
            "does not have, so they would be left over; build the model with "
            "include_top=True to load the checkpoint")
    entries = tabfm_weight_map(model)
    names = [name for name, _, _ in entries]
    missing = sorted(set(names) - set(shapes))
    unused = sorted(set(shapes) - set(names))
    if missing or unused:
        raise ValueError(
            f"official TabFM tensors do not match the model: missing {missing[:8]} "
            f"({len(missing)}), unused {unused[:8]} ({len(unused)})")
    fills: Dict[int, List[str]] = {}
    mismatched: List[str] = []
    for name, variable, transform in entries:
        # a zero-stride view of the right shape: the transform runs on it without data
        probe = np.broadcast_to(np.zeros((), dtype=np.float32), tuple(shapes[name]))
        got = tuple(transform(probe).shape)
        if got != tuple(variable.shape):
            mismatched.append(
                f"{name}: {tuple(shapes[name])} -> {got}, variable {variable.path} "
                f"is {tuple(variable.shape)}")
        fills.setdefault(id(variable), []).append(name)
    unfilled = [v.path for v in model.weights if id(v) not in fills]
    doubled = [names_ for names_ in fills.values() if len(names_) > 1]
    if mismatched or unfilled or doubled:
        raise ValueError(
            f"official TabFM tensors do not fit the model: shape mismatches "
            f"{mismatched[:8]} ({len(mismatched)}), unfilled model variables "
            f"{unfilled[:8]} ({len(unfilled)}), variables filled twice "
            f"{doubled[:8]} ({len(doubled)})")
    return entries


def _assign(variable: keras.Variable, value: np.ndarray) -> None:
    """Assign ``value`` to ``variable``, converting to the variable's dtype."""
    variable.assign(np.asarray(value).astype(variable.dtype))


def load_tabfm_state_dict(model: "keras.Model", tensors: Mapping[str, np.ndarray]) -> None:
    """Assign an official TabFM tensor dict to a built ``TabFM``, strictly.

    Interface contract: checks everything before assigning anything. ``model`` is a
    built ``TabFM`` with its decoder (``include_top=True``) and ``tensors`` maps the
    official names (PyTorch layout) to arrays, for example from
    ``safetensors.numpy.load_file``. Raises ``ValueError`` listing the offenders if the
    model has no decoder (``include_top=False``: the checkpoint's decoder tensors have no
    variable to fill and are NOT silently dropped), if the model is not built, if a
    tensor the map needs is missing, if ``tensors`` holds a name the map does not use, if
    a tensor's shape after its transform differs from its variable's, or if a variable of
    the model is filled by no entry or by two. On success every one of the model's
    variables, the four non-trainable ones included, holds its official value, cast to
    the variable's dtype (a float16 or float64 file loads onto a float32 model).

    :param model: The built ``TabFM`` to fill.
    :type model: keras.Model
    :param tensors: Official name -> array, PyTorch layout.
    :type tensors: Mapping[str, numpy.ndarray]
    :raises ValueError: If any check fails; nothing has been assigned then.
    """
    entries = _checked_entries(model, {name: np.shape(t) for name, t in tensors.items()})
    for name, variable, transform in entries:
        _assign(variable, transform(np.asarray(tensors[name])))
    logger.info(f"Loaded {len(entries)} official TabFM tensors into {model.name}")


def load_tabfm_safetensors(model: "keras.Model", path: Union[str, "os.PathLike[str]"]) -> None:
    """Stream an official TabFM ``model.safetensors`` file into a built ``TabFM``, strictly.

    Interface contract: the same checks and the same result as
    :func:`load_tabfm_state_dict`, run on the file's header (tensor names and shapes)
    before any data is read, so a file that does not fit the model assigns nothing. The
    tensors are then read with ``safetensors.safe_open(path, framework="numpy")`` one at
    a time, transformed and assigned, so peak memory is the model plus its largest tensor
    (a 2048 x 8192 matrix), never two copies of the checkpoint. Raises ``ImportError``
    naming the ``data`` extra when ``safetensors`` is missing, ``FileNotFoundError`` when
    ``path`` is not a file, and ``ValueError`` as :func:`load_tabfm_state_dict` does.
    The files are the ``classification/model.safetensors`` and
    ``regression/model.safetensors`` of https://huggingface.co/google/tabfm-1.0.0-pytorch,
    downloaded by the user under the license in the module docstring.

    :param model: The built ``TabFM`` to fill, of the file's task.
    :type model: keras.Model
    :param path: The local ``model.safetensors`` file.
    :type path: str or os.PathLike
    :raises ImportError: Without the ``safetensors`` package.
    :raises FileNotFoundError: If ``path`` is not a file.
    :raises ValueError: If any check fails; nothing has been assigned then.
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "loading the official TabFM weights needs the 'safetensors' package, "
            "declared in the 'data' extra: pip install '.[data]'") from exc
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"TabFM checkpoint not found at {path}. Download classification/model.safetensors "
            f"or regression/model.safetensors from "
            f"https://huggingface.co/google/tabfm-1.0.0-pytorch and pass its local path.")
    with safe_open(path, framework="numpy") as handle:
        shapes = {name: tuple(handle.get_slice(name).get_shape()) for name in handle.keys()}
        entries = _checked_entries(model, shapes)
        for name, variable, transform in entries:
            _assign(variable, transform(handle.get_tensor(name)))
    logger.info(f"Loaded {len(entries)} official TabFM tensors from {path} into {model.name}")

# ---------------------------------------------------------------------
