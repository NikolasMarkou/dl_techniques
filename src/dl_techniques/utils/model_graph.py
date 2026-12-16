"""Draw a model, in the forms an external viewer can actually open.

The problem this exists for
--------------------------
A subclassed ``keras.Model`` is NOT a graph network: Keras has no layer graph to hand out until
``call`` is traced, and a viewer that reads the saved ``.keras`` file (Netron) shows one opaque
block. ``keras.utils.plot_model`` raises on such a model, and the recipe everywhere in this repo is
a ``try``/``except`` that logs a warning, so a run silently ships no picture of its own model.

Two levels of fidelity, because neither is always available:

* **The layer tree** (:func:`layer_tree_rows`, :func:`layer_tree_as_dot`,
  :func:`layer_tree_as_mermaid`) needs nothing but the model: every layer, nested, with its class,
  name, parameter count and output shape when Keras knows it. It works for a functional model, a
  subclassed one, and one whose ``call`` cannot be traced at all (a diffusion loop, a model that
  reads a Python attribute). It is the TREE, not the dataflow, and it says so.
* **The dataflow graph** (:func:`functional_twin`) needs an input sample. It re-wraps the model's
  OWN layers in a functional ``keras.Model``, which is what ``plot_model`` takes and what a viewer
  can read from a saved ``.keras``: the layers are the same objects, so the weights are shared and
  the original model is untouched. An input sample is derived from the model itself when Keras
  exposes its inputs (:func:`sample_from_model`), which covers every functional model and every
  subclassed model that has been called at least once; a trainer that knows its own data can pass a
  real batch instead.

Artifacts (:func:`write_model_graph`), all in one directory: ``model_graph.png`` (the layer tree
drawn as boxes with matplotlib, so a picture of the model needs NO graphviz, no viewer and no new
dependency: see :func:`layer_tree_as_figure`), ``model_graph.dot`` (graphviz source),
``model_graph.md`` (a Mermaid block, which GitHub and VS Code render with no install, plus the layer
table), ``model_graph.keras`` (the twin, the file a graph viewer reads) and ``saved_model/`` (the
traced TensorFlow graph, what Netron and TensorBoard show as ops). Two artifacts need something
extra and are recorded as failed, with the reason, when it is missing: ``model_graph_graphviz.png``
and ``.svg`` need ``pydot`` AND the graphviz ``dot`` binary, and ``saved_model/`` needs a model
TensorFlow can export. Every artifact that cannot be written is reported in the returned ``failed``
mapping and never raises out of a training run.

The one thing this module cannot do is invent a graph for a model whose ``call`` needs an input the
framework cannot synthesize (a dictionary of ragged tensors, an integer timestep with a fixed
domain). Such a model still gets its layer tree, and :func:`functional_twin` refuses by name.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import keras

from dl_techniques.utils.logger import logger

#: The whole-rule list of formats :func:`write_model_graph` may write.
GRAPH_FORMATS: Tuple[str, ...] = ("dot", "mermaid", "png", "svg", "keras", "saved_model")
#: Rows per column of the PNG before the tree is continued in the next column (a 500-layer model
#: still renders, and no figure is 200 inches tall).
TABLE_ROWS_PER_COLUMN = 40
#: Figure geometry of the tree figure, in inches per row and in the row units every box is laid out in.
BOX_ROW_INCHES = 0.34
BOX_HEIGHT = 0.82
INDENT = 0.055
COLUMN_GAP = 0.5
PAGE_WIDTH_INCHES = 10.0

#: Words used by :func:`dataflow_graph_as_figure` to say where a rank order and a band begin.
CFG_INBOUND = "inbound_nodes"
#: Horizontal pitch between two ranks of the dataflow graph, in inches; and its vertical pitch.
GRAPH_RANK_INCHES = 1.3
GRAPH_ROW_INCHES = 0.42
#: Ranks per band of the dataflow graph: a chain longer than this wraps to the next band.
RANKS_PER_BAND = 8
#: The artist id of a band frame of the dataflow figure, so the bands can be counted.
BAND_GID = "model_graph_band"
#: Font sizes of the dataflow graph's boxes: the name, and the class/shape line.
GRAPH_NAME_FONT = 5.8
GRAPH_DETAIL_FONT = 4.8
#: Short labels for the class names too long for a box (the tree figure and the table keep the real
#: name; only the graph's box is abbreviated, so the text stays inside it).
SHORT_CLASS_NAMES = {
    "BatchNormalization": "BatchNorm",
    "LayerNormalization": "LayerNorm",
    "GroupNormalization": "GroupNorm",
    "GlobalAveragePooling2D": "GlobalAvgPool2D",
    "GlobalMaxPooling2D": "GlobalMaxPool2D",
    "Conv2DTranspose": "Conv2DTr",
    "SeparableConv2D": "SepConv2D",
    "DepthwiseConv2D": "DWConv2D",
    "MultiHeadAttention": "MHA",
    "EfficientNetConv2D": "EffNetConv2D",
}
#: Rounds of the barycentre sweep that orders a rank to line its nodes up with their parents.
BARYCENTRE_SWEEPS = 4


class ModelGraphError(Exception):
    """A model cannot be drawn the way the caller asked (the reason is in the message)."""


# ---------------------------------------------------------------------
# The layer tree: what every model can offer
# ---------------------------------------------------------------------

def layer_paths(model: Any) -> List[Tuple[str, Any]]:
    """Every layer of a model with its path, depth first.

    Keras' own walk (``_flatten_layers``, the same private registry ``train.common.seed`` reads):
    nested layers come with the path that names them (``encoder_stem/conv1``), which is also the key
    the weight-transfer engine uses, so a reader lines a row up with a checkpoint.

    Args:
        model: A Keras model or layer.

    Returns:
        ``[(path, layer)]``, outermost first, the model itself excluded. A layer Keras gives no
        path (a private walk that a future release renames) falls back to its name.
    """
    found: List[Tuple[str, Any]] = []
    for index, layer in enumerate(model._flatten_layers(include_self=False, recursive=True)):
        path = getattr(layer, "path", None) or getattr(layer, "name", None) or f"layer_{index}"
        found.append((str(path), layer))
    return found


def _parameter_count(layer: Any) -> int:
    """A layer's parameter count, or ``0`` for a layer Keras has not built.

    ``Layer.count_params()`` RAISES ``ValueError`` for an unbuilt layer (measured on Keras 3.8), and
    an unbuilt layer is exactly what a run has at ``on_train_begin``: the tree has to be drawable
    before the first batch, so an unbuilt layer reports no parameters rather than crashing the
    figure out of a training run.
    """
    if not getattr(layer, "built", False):
        return 0
    counter = getattr(layer, "count_params", None)
    if counter is None:
        return 0
    return int(counter())


def total_parameters(model: Any, rows: Optional[List[Dict[str, Any]]] = None) -> int:
    """The model's own parameter count: each variable once, whatever the tree nests.

    A container row (a ``Sequential``, a nested ``keras.Model``) reports its children's parameters,
    so summing the rows double counts them; the model's own ``count_params`` is the number a reader
    compares against a paper. An unbuilt model reports the sum of its LEAF rows, which is all Keras
    can say before the layers are built.

    Args:
        model: The model the rows came from.
        rows: The rows, when the caller has them (they are recomputed otherwise).

    Returns:
        The parameter count.
    """
    counter = getattr(model, "count_params", None)
    if getattr(model, "built", False) and counter is not None:
        return int(counter())
    rows = layer_tree_rows(model) if rows is None else rows
    paths = {row["path"] for row in rows}
    return sum(row["params"] for row in rows
               if not any(other.startswith(row["path"] + "/") for other in paths))


def _layer_output_shapes(layer: Any) -> List[Tuple[Any, ...]]:
    """A layer's output shapes, from the registries Keras actually fills (measured on 3.8).

    ``Layer.output_shape`` RAISES ``AttributeError`` for most layers (only a container like a
    ``Sequential`` answers it), and ``_inbound_nodes[0].output_shapes`` is ``None`` for the
    ``KerasTensor``-based nodes a functional model builds. What does carry the shape is the node's
    ``outputs``: ``layer._inbound_nodes[0].outputs[i].shape`` answers for every layer of a functional
    model, nested layers included. This is the same precedence ``keras.utils.summary_utils`` uses.

    Returns:
        The shapes, or ``[]`` for a layer Keras knows nothing about yet (an unbuilt one).
    """
    nodes = getattr(layer, "_inbound_nodes", None) or []
    if nodes:
        outputs = getattr(nodes[0], "outputs", None)
        items = outputs if isinstance(outputs, (list, tuple)) else [outputs]
        shapes = [tuple(item.shape) for item in items if getattr(item, "shape", None) is not None]
        if shapes:
            return shapes
    shape = getattr(layer, "output_shape", None)
    if shape is not None:
        if isinstance(shape, (list, tuple)) and shape and isinstance(shape[0], (list, tuple)):
            return [tuple(item) for item in shape]
        try:
            return [tuple(shape)]
        except TypeError:
            return []
    # A layer of a SUBCLASSED model has no inbound node (its call happened inside the model's own),
    # and its output shape is not stored either: Keras' own summary asks the layer to COMPUTE it from
    # the shapes it was built with (`summary_utils.format_layer_shape` does exactly this). A layer
    # that cannot answer reports no shape rather than crashing the figure.
    build_shapes = getattr(layer, "_build_shapes_dict", None)
    if not build_shapes and not getattr(layer, "built", False):
        return []
    try:
        computed = layer.compute_output_shape(**(build_shapes or {}))
    except (NotImplementedError, TypeError, ValueError, KeyError, AttributeError):
        return []
    if computed is None:
        return []
    if isinstance(computed, (list, tuple)) and computed and isinstance(computed[0], (list, tuple)):
        return [tuple(item) for item in computed]
    try:
        return [tuple(computed)]
    except TypeError:
        return []


def _shape_text(layer: Any) -> str:
    """A layer's output shape as text, or ``"?"`` when Keras does not know it yet."""
    shapes = _layer_output_shapes(layer)
    if not shapes:
        return "?"
    if len(shapes) == 1:
        return str(shapes[0])
    return "[" + ", ".join(str(shape) for shape in shapes) + "]"


def layer_tree_rows(model: Any) -> List[Dict[str, Any]]:
    """One row per layer: path, class, name, parameters and output shape.

    Args:
        model: A Keras model or layer.

    Returns:
        The rows, in layer order, each with the keys ``path``, ``class``, ``name``, ``params``,
        ``trainable``, ``shape`` and ``depth`` (the number of ``/`` in the path, for indentation).
    """
    rows: List[Dict[str, Any]] = []
    for path, layer in layer_paths(model):
        rows.append({
            "path": path,
            "class": type(layer).__name__,
            "name": getattr(layer, "name", path),
            "params": _parameter_count(layer),
            "trainable": bool(getattr(layer, "trainable", True)),
            "shape": _shape_text(layer),
            "depth": path.count("/"),
        })
    return rows


def _label(row: Dict[str, Any], html: bool = False) -> str:
    """One node's text: the name, then the class, shape and parameter count."""
    parts = [f"{row['name']}", f"{row['class']}", f"params {row['params']:,}"]
    if row["shape"] != "?":
        parts.append(f"out {row['shape']}")
    if not row["trainable"]:
        parts.append("frozen")
    if html:
        return "<br/>".join(parts)
    return "\\n".join(parts)


def layer_tree_as_dot(model: Any, name: str = "model") -> str:
    """The layer tree as graphviz DOT source (no dependency is needed to WRITE it).

    Edges follow the path hierarchy, which is the tree a subclassed model really has: an edge means
    "this layer is a member of that one", NOT "its output feeds that one". For the dataflow, trace
    the model with :func:`functional_twin` and plot that.

    Args:
        model: A Keras model or layer.
        name: The graph's name in the DOT header.

    Returns:
        DOT source, one node per layer and one edge per nesting level.
    """
    rows = layer_tree_rows(model)
    lines = [f'digraph "{_dot_id(name)}" {{', '  rankdir="TB";',
             '  node [shape=box, style="rounded,filled", fillcolor="#eef3fa", fontname="Helvetica"];']
    known = {row["path"] for row in rows}
    for row in rows:
        lines.append(f'  "{_dot_id(row["path"])}" [label="{_dot_id(_label(row))}"];')
    lines.append(f'  "{_dot_id(name)}" [label="{_dot_id(name)}", fillcolor="#d8e6f7"];')
    for row in rows:
        parent = row["path"].rsplit("/", 1)[0] if "/" in row["path"] else name
        if parent not in known and parent != name:
            parent = name
        lines.append(f'  "{_dot_id(parent)}" -> "{_dot_id(row["path"])}";')
    lines.append("}")
    return "\n".join(lines) + "\n"


def _dot_id(text: str) -> str:
    """A DOT-safe string: quotes and backslashes escaped, newlines kept as ``\\n``."""
    return str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def layer_tree_as_mermaid(model: Any, name: str = "model") -> str:
    """The layer tree as a Mermaid block body (GitHub and VS Code render it with nothing installed).

    Args:
        model: A Keras model or layer.
        name: The graph's root label.

    Returns:
        The lines of a ``graph TD`` block, ready to paste between ```mermaid fences.
    """
    rows = layer_tree_rows(model)
    index_of = {row["path"]: index for index, row in enumerate(rows)}
    lines = ["graph TD", f'  root["{name}"]']
    for index, row in enumerate(rows):
        text = _label(row, html=True).replace('"', "'")
        lines.append(f'  L{index}["{text}"]')
    for index, row in enumerate(rows):
        parent = row["path"].rsplit("/", 1)[0] if "/" in row["path"] else ""
        parent_node = f"L{index_of[parent]}" if parent in index_of else "root"
        lines.append(f"  {parent_node} --> L{index}")
    return "\n".join(lines) + "\n"


def layer_table_markdown(model: Any, title: str = "Model layers") -> str:
    """The layer rows as a Markdown table, for the document beside the pictures."""
    rows = layer_tree_rows(model)
    lines = [f"## {title}", "", "| layer | class | output shape | parameters | trainable |",
             "| --- | --- | --- | --- | --- |"]
    for row in rows:
        indent = "&nbsp;" * (2 * row["depth"])
        lines.append(f"| {indent}{row['path']} | {row['class']} | `{row['shape']}` | "
                     f"{row['params']:,} | {'yes' if row['trainable'] else 'no'} |")
    lines += ["", f"{len(rows)} layers, {total_parameters(model, rows):,} parameters in them "
              "(a container row reports its children's, so the rows are not summed)."]
    return "\n".join(lines) + "\n"


def dataflow_graph_as_figure(model: Any, name: str = "model", ranks_per_band: int = RANKS_PER_BAND) -> Any:
    """The DATAFLOW graph: a box per layer, and an arrow from each layer to every layer that consumes it.

    This is the picture a viewer shows: ranks are the longest-path depth of each layer (so a chain
    reads left to right and a branch splits), nodes are boxes carrying the layer's name, class and
    output shape, and edges are orthogonal arrows with a head. A chain deeper than
    ``ranks_per_band`` ranks wraps onto the next band, its last node routed down the left margin into
    the first node of that band, which is how a 40-layer encoder and decoder fit one page.

    Requires ``networkx`` (lazily imported: it is what this repo already uses for layouts) and, for a
    subclassed model, a functional twin to read the edges from (:func:`functional_twin`).

    Args:
        model: A functional model (or a graph network) whose layers and inbound nodes are readable.
        name: The figure's title.
        ranks_per_band: Ranks per band before the graph wraps.

    Returns:
        ``(figure, axes)``; the caller saves it.

    :raises ModelGraphError: ``model`` is not a graph network (nothing to read edges from).
    """
    import networkx as nx
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    from dl_techniques.utils.matplotlib_backend import import_pyplot

    if not is_graph_network(model):
        raise ModelGraphError(
            "the dataflow graph needs a functional model (build one with functional_twin): a "
            "subclassed model has no edges to read")
    if isinstance(model, keras.Sequential) and getattr(model, "inputs", None):
        # A Sequential's config lists its layers WITHOUT inbound nodes (the container owns the
        # chain), so a reader that walked it found zero edges and drew one column of boxes. Its own
        # KerasTensors wrap it as a Functional, sharing the layers, and THAT config has the edges.
        model = keras.Model(inputs=model.inputs, outputs=model.outputs, name=model.name)
    plt = import_pyplot()

    config = model.get_config()
    names = [_config_name(layer) for layer in config["layers"]]
    by_name = {layer.name: layer for layer in model.layers}
    edges: List[Tuple[str, str]] = []
    for layer in config["layers"]:
        for producer in _producers_of(layer):
            if producer in names and producer != _config_name(layer):
                edges.append((producer, _config_name(layer)))

    graph = nx.DiGraph()
    graph.add_nodes_from(names)
    graph.add_edges_from(edges)
    ranks: Dict[str, int] = {}
    for depth, generation in enumerate(nx.topological_generations(graph)):
        for node in generation:
            ranks[node] = depth
    rank_of = ranks
    n_ranks = max(rank_of.values(), default=0) + 1

    parents = {node: [source for source, _ in graph.in_edges(node)] for node in names}
    order: Dict[int, List[str]] = {}
    for node in names:                      # the config's own order seeds a rank
        order.setdefault(rank_of[node], []).append(node)
    position = {node: float(index) for rank, nodes in order.items() for index, node in enumerate(nodes)}
    for _ in range(BARYCENTRE_SWEEPS):      # line a rank up with the average of its parents
        for rank in sorted(order):
            if rank == 0:
                continue
            order[rank].sort(key=lambda node: (
                sum(position[parent] for parent in parents[node]) / len(parents[node])
                if parents[node] else position[node]))
            for index, node in enumerate(order[rank]):
                position[node] = float(index)

    def geometry(node: str) -> Tuple[int, int, int]:
        """``(band, column, row)`` of a node: bands wrap, columns are the rank inside the band."""
        rank = rank_of[node]
        return rank // ranks_per_band, rank % ranks_per_band, order[rank].index(node)

    band_count = -(-n_ranks // ranks_per_band)
    band_top: List[float] = []
    top = 0.0
    for band in range(band_count):
        band_top.append(top)
        sizes = [len(order[rank]) for rank in order if rank // ranks_per_band == band]
        top += (max(sizes, default=1) + 0.9) * GRAPH_ROW_INCHES
    total_height = top

    def point(node: str) -> Tuple[float, float]:
        band, column, row = geometry(node)
        rank_size = len(order[rank_of[node]])
        centred = row - (rank_size - 1) / 2.0
        return column * GRAPH_RANK_INCHES, band_top[band] + (centred + 1.2) * GRAPH_ROW_INCHES

    fig, ax = plt.subplots(figsize=(ranks_per_band * GRAPH_RANK_INCHES + 1.2, max(2.6, total_height + 0.9)))
    box_w, box_h = GRAPH_RANK_INCHES * 0.82, GRAPH_ROW_INCHES * 0.78
    class_of = {_config_name(layer): layer["class_name"] for layer in config["layers"]}
    for node in names:
        x, y = point(node)
        layer = by_name.get(node)
        shapes = _layer_output_shapes(layer) if layer is not None else []
        # A graph node can have no layer object (a `ConvertToTensor` the model's call introduced):
        # the config still names its class, so the box is never a `?`.
        class_name = type(layer).__name__ if layer is not None else class_of.get(node, "layer")
        ax.add_patch(FancyBboxPatch(
            (x, y), box_w, box_h, boxstyle="round,pad=0.01,rounding_size=0.04",
            linewidth=0.8, edgecolor="#7288a8",
            facecolor=_FILL.get(class_name, "#eef3fa"), zorder=3))
        ax.text(x + box_w / 2, y + box_h * 0.66, _shorten(node), fontsize=GRAPH_NAME_FONT,
                fontweight="bold", ha="center", va="center", zorder=4)
        second = SHORT_CLASS_NAMES.get(class_name, class_name)
        if shapes:
            second += f"  {shapes[0]}"
        ax.text(x + box_w / 2, y + box_h * 0.26, second, fontsize=GRAPH_DETAIL_FONT, color="#3a4657",
                ha="center", va="center", zorder=4)
    for source, target in edges:
        sx, sy = point(source)
        tx, ty = point(target)
        source_band = geometry(source)[0]
        start = (sx + box_w, sy + box_h / 2)
        end = (tx, ty + box_h / 2)
        if geometry(target)[0] == source_band:
            elbow = (end[0] - (GRAPH_RANK_INCHES - box_w) / 2, end[1])
            route = [start, (elbow[0], start[1]), elbow, end]
        else:   # wrap: down the source band's right margin, along the wrap gutter, into the target
            gutter = sx + box_w + (GRAPH_RANK_INCHES - box_w) / 2
            route = [start, (gutter, start[1]), (gutter, ty + (box_h + GRAPH_ROW_INCHES) / 2),
                     (tx - 0.12, ty + (box_h + GRAPH_ROW_INCHES) / 2), (tx - 0.12, end[1]), end]
        ax.add_patch(FancyArrowPatch(
            path=_orthogonal_path(route), arrowstyle="-|>", mutation_scale=6,
            linewidth=0.7, color="#8395ab", zorder=2))
    for band in range(band_count):
        sizes = [len(order[rank]) for rank in order if rank // ranks_per_band == band]
        height = (max(sizes, default=1) + 0.9) * GRAPH_ROW_INCHES
        frame = plt.Rectangle((-0.18, band_top[band] - 0.06),
                              ranks_per_band * GRAPH_RANK_INCHES + 0.5, height - 0.04,
                              facecolor="#fbfcfe", edgecolor="#e2e8f0", linewidth=0.6, zorder=0)
        frame.set_gid(BAND_GID)      # a test (and a reader of the figure) can name the bands
        ax.add_patch(frame)
        ax.text(-0.14, band_top[band] + 0.12, f"band {band + 1}", fontsize=6, color="#8395ab",
                ha="left", va="center", zorder=1)
    ax.set_xlim(-0.25, ranks_per_band * GRAPH_RANK_INCHES + 0.9)
    ax.set_ylim(total_height + 0.35, -0.35)
    ax.set_axis_off()
    fig.suptitle(f"{name}: the dataflow graph ({len(names)} layers, {len(edges)} edges, "
                 f"{n_ranks} ranks)", fontsize=11, fontweight="bold", y=0.99)
    ax.set_title("an arrow is one layer's output feeding another; a band wraps at "
                 f"{ranks_per_band} ranks, routed down the right margin", fontsize=7.5, color="#3a4657")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.005)
    return fig, ax


def _shorten(text: str, limit: int = 26) -> str:
    """A layer name cut to ``limit`` characters from the middle, so a long name stays identifiable."""
    if len(text) <= limit:
        return text
    keep = (limit - 1) // 2
    return f"{text[:keep]}…{text[-keep:]}"


def _config_name(layer_config: Dict[str, Any]) -> str:
    """A layer's name inside a functional config, whichever of the two places Keras put it.

    A built ``Functional`` lists ``{"name": ..., "class_name": ..., "config": {...}}``; a
    ``Sequential`` lists ``{"class_name": ..., "config": {"name": ...}}`` in Keras 3.8 (measured:
    reading only the top-level key raised ``KeyError: 'name'`` on a Sequential). Both are read.

    :param layer_config: One entry of a config's ``layers`` list.
    :return: The layer's name.
    :raises ModelGraphError: The entry names no layer at all.
    """
    name = layer_config.get("name") or (layer_config.get("config") or {}).get("name")
    if not name:
        raise ModelGraphError(f"a config layer names no layer: {sorted(layer_config)}")
    return str(name)


def _producers_of(layer_config: Dict[str, Any]) -> List[str]:
    """The layers whose output feeds ``layer_config``, read from a Keras 3 ``inbound_nodes`` tree.

    Measured on Keras 3.8, an ``inbound_nodes`` entry is NOT the classic
    ``[layer_name, node_index, tensor_index, kwargs]`` tuple: it is
    ``{"args": [{"class_name": "__keras_tensor__", "config": {"keras_history": [name, 0, 0]}}], "kwargs": {}}``,
    with the tensors nested anywhere inside (a layer's second input sits in the second entry of
    ``args``). A parser that assumed the tuple found ZERO edges on a 36-layer VAE and drew one
    column of 36 boxes, so this walks the structure for every ``keras_history`` instead.

    :param layer_config: One entry of a functional config's ``layers`` list.
    :return: The producer layer names, in the order they appear.
    """
    found: List[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("class_name") == "__keras_tensor__":
                history = (value.get("config") or {}).get("keras_history")
                if isinstance(history, (list, tuple)) and history and isinstance(history[0], str):
                    found.append(history[0])
                    return
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    walk(layer_config.get(CFG_INBOUND) or [])
    return found


def _orthogonal_path(points: Sequence[Tuple[float, float]]) -> Any:
    """A matplotlib Path through ``points`` with straight segments (the elbows of a routed edge)."""
    from matplotlib.path import Path as MplPath

    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
    return MplPath(list(points), codes)


def layer_tree_as_figure(model: Any, name: str = "model", per_column: int = TABLE_ROWS_PER_COLUMN) -> Any:
    """The layer tree as a matplotlib Figure: one box per layer, nested boxes indented, joined by guides.

    This is the figure a reader gets without graphviz: every layer's name, class, output shape and
    parameter count, in the order Keras walks them, with the nesting drawn as the tree it is. A model
    longer than ``per_column`` rows continues in the next column, and a node whose parent sits in an
    earlier column names that parent instead of drawing an edge across the gap.

    Args:
        model: A Keras model or layer.
        name: The figure's title.
        per_column: Rows per column.

    Returns:
        ``(figure, axes)``; the caller saves it (``write_model_graph`` does).
    """
    from dl_techniques.utils.matplotlib_backend import import_pyplot

    plt = import_pyplot()
    rows = layer_tree_rows(model)
    index_of = {row["path"]: index for index, row in enumerate(rows)}
    columns = max(1, -(-len(rows) // per_column))
    width = columns * (1.0 + COLUMN_GAP) - COLUMN_GAP

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH_INCHES, max(2.4, (min(per_column, max(1, len(rows))) + 1.4) * BOX_ROW_INCHES)))
    ax.set_xlim(-0.02, width + 0.02)
    ax.set_ylim(min(per_column, max(1, len(rows))) + 0.2, -0.4)   # row 0 at the top
    ax.set_axis_off()

    def place(index: int) -> Tuple[float, float]:
        column, row = divmod(index, per_column)
        return column * (1.0 + COLUMN_GAP), float(row)

    for index, row in enumerate(rows):
        column_x, y = place(index)
        left = column_x + row["depth"] * INDENT
        ax.add_patch(plt.Rectangle((left, y + (1.0 - BOX_HEIGHT) / 2), 1.0 - row["depth"] * INDENT - 0.03,
                                   BOX_HEIGHT, facecolor=_FILL[row["class"]] if row["class"] in _FILL else "#eef3fa",
                                   edgecolor="#7288a8", linewidth=0.7, zorder=2))
        second = f"{row['class']}"
        if row["shape"] != "?":
            second += f"  |  {row['shape']}"
        if row["params"]:
            second += f"  |  {row['params']:,} params"
        parent = row["path"].rsplit("/", 1)[0] if "/" in row["path"] else ""
        if parent not in index_of:
            parent = ""
        parent_column, parent_row = place(index_of[parent]) if parent else (column_x, y - 1.0)
        if parent and parent_column != column_x:
            second = f"↳ {parent.rsplit('/', 1)[-1]}  |  " + second
        ax.text(left + 0.015, y + 0.5, row["name"], fontsize=7.5, fontweight="bold",
                va="center", ha="left", zorder=3)
        ax.text(left + 0.015, y + 0.26, second, fontsize=6.2, color="#3a4657",
                va="center", ha="left", zorder=3)
        if parent and parent_column == column_x:
            guide = column_x + max(0, row["depth"]) * INDENT - 0.018
            ax.plot([guide, guide], [parent_row + (1.0 + BOX_HEIGHT) / 2, y + (1.0 - BOX_HEIGHT) / 2],
                    color="#9fb0c6", linewidth=0.7, zorder=1)
            ax.plot([guide, left], [y + 0.5, y + 0.5], color="#9fb0c6", linewidth=0.7, zorder=1)

    title = f"{name}: {len(rows)} layers, {total_parameters(model, rows):,} parameters"
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.985)
    ax.set_title("the layer TREE (nesting, not dataflow); a run also writes model_graph.keras for the "
                 "dataflow graph a viewer draws", fontsize=7.5, color="#3a4657")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.01)
    return fig, ax


#: Box fill by layer class, so a diagram of a big model is readable at a glance.
_FILL = {
    "Conv2D": "#dce9fb", "Dense": "#dce9fb", "Conv2DTranspose": "#dce9fb",
    "BatchNormalization": "#e6f3e6", "LayerNormalization": "#e6f3e6", "GroupNormalization": "#e6f3e6",
    "ReLU": "#f4f0e0", "LeakyReLU": "#f4f0e0", "Activation": "#f4f0e0", "GELU": "#f4f0e0",
    "InputLayer": "#f0f0f0", "Dropout": "#f7e6ef", "Add": "#f7e6ef", "Concatenate": "#f7e6ef",
    "MultiHeadAttention": "#ece0f7", "Attention": "#ece0f7",
}


def _save_figure(fig: Any, path: Path, dpi: int = 150) -> None:
    """Save a figure and close it (the caller's ``attempt`` records a failure)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    from dl_techniques.utils.matplotlib_backend import import_pyplot

    import_pyplot().close(fig)


# ---------------------------------------------------------------------
# The dataflow graph: when an input sample is available
# ---------------------------------------------------------------------

def sample_from_model(model: Any, batch_size: int = 2) -> Optional[Any]:
    """A zeros input sample in the structure the model takes, or ``None`` when Keras does not say.

    ``model.inputs`` is set for every functional model and for a subclassed model that has been
    called at least once (measured on this repo's ``VAE``: a built subclassed model reports its own
    ``(None, 28, 28, 1)``). A model that has never been called, or one built only from a shape dict
    Keras does not keep, gets ``None`` and is drawn as its layer tree.

    Args:
        model: A Keras model.
        batch_size: Rows per input (2 by default: enough for a layer that branches on a batch axis).

    Returns:
        A zeros array, or a list/dict of them matching ``model.inputs``, or ``None``.
    """
    inputs = getattr(model, "inputs", None)
    if not inputs:
        return _sample_from_build_shapes(model, batch_size)

    def zeros(spec: Any) -> np.ndarray:
        shape = tuple(getattr(spec, "shape", ()) or ())
        if not shape:
            raise ModelGraphError("an input of the model has no shape to build a sample from")
        dims = [batch_size if index == 0 and dim is None else dim for index, dim in enumerate(shape)]
        dims = [1 if dim is None else int(dim) for dim in dims]
        dtype = getattr(getattr(spec, "dtype", None), "name", None) or "float32"
        return np.zeros(dims, dtype="int32" if "int" in str(dtype) else "float32")

    try:
        if isinstance(inputs, dict):
            return {key: zeros(value) for key, value in inputs.items()}
        if isinstance(inputs, (list, tuple)):
            return [zeros(spec) for spec in inputs]
        return zeros(inputs)
    except ModelGraphError:
        return None


def _sample_from_build_shapes(model: Any, batch_size: int) -> Optional[Any]:
    """The sample a SUBCLASSED model was built with, read from Keras' build-shape registry.

    A model that is not functional keeps no ``inputs``. What it does keep, once Keras has built it
    by calling it or by ``build(shape)``, is ``_build_shapes_dict`` -- measured on Keras 3.8: a
    two-layer subclass reports ``{'input_shape': (2, 5)}`` after a call and ``{'input_shape':
    (None, 5)}`` after an explicit ``build``. That is the only registry there is (the same private
    attribute family ``train.common.seed`` reads), so this is a tripwire, not a contract: a release
    that renames it returns ``None`` here and the caller draws the layer tree instead.

    Only a SINGLE shape is used. A model with several entries was built with several arguments and
    the order they map to ``call``'s parameters is not recoverable from the dict, so guessing would
    trace the model with its arguments shuffled: it is refused rather than guessed.

    Args:
        model: A Keras model.
        batch_size: Batch rows when the recorded shape has no batch axis.

    Returns:
        A zeros array, or ``None``.
    """
    shapes = getattr(model, "_build_shapes_dict", None)
    if not isinstance(shapes, dict) or len(shapes) != 1:
        return None
    shape = list(shapes.values())[0]
    if not isinstance(shape, (list, tuple)) or not shape:
        return None
    dims = [(batch_size if index == 0 else 1) if dim is None else int(dim)
            for index, dim in enumerate(shape)]
    return np.zeros(dims, dtype="float32")


def is_graph_network(model: Any) -> bool:
    """Whether the model can be written AS a graph: a ``Sequential``, or a config with its layers wired.

    The model's OWN config decides, because that is the question a viewer asks. Two plausible tests
    are both WRONG here, measured 2026-12-16:

    * "it exposes ``inputs``/``outputs``" -- a built subclassed model does that too (this repo's
      ``VAE`` reports one input and four outputs and is no graph network);
    * "``Functional`` is in its MRO" -- ``models/vision/vae/model.py``'s ``VAE`` SUBCLASSES
      ``keras.Functional`` without ever building a graph, so its MRO says Functional and its config
      says nothing of the sort.

    A graph network's config carries ``input_layers`` and ``output_layers``; a ``Sequential``'s carries
    its ``layers`` list; a subclassed model's carries its constructor arguments and no graph.
    """
    if isinstance(model, keras.Sequential):
        return True
    config = model.get_config() if hasattr(model, "get_config") else {}
    return bool(config.get("input_layers")) and bool(config.get("output_layers"))


def functional_twin(model: Any, sample: Any, name: Optional[str] = None) -> keras.Model:
    """A functional view of a subclassed model, sharing its layers and its weights.

    ``keras.Model(inputs=keras.Input(...), outputs=model.call(inputs))``: the twin's nodes ARE the
    model's own layers (same objects, so assigning to one is visible in the other), which is what
    makes it a view rather than a copy, and the model is never rebuilt or re-called with data.

    Args:
        model: The model to view. A ``Sequential`` or ``Functional`` model is returned as it is (it
            is already a graph); a subclassed one is wrapped, even when it reports ``inputs``/``outputs``.
        sample: An input sample in the model's own structure (a zeros array from
            :func:`sample_from_model`, or a real batch from a trainer).
        name: The twin's name (default ``"<model name>_graph"``).

    Returns:
        A functional ``keras.Model`` with the same outputs as ``model.call``.

    Raises:
        ModelGraphError: ``call`` cannot be traced symbolically (it needs data Keras cannot
            synthesize, or touches a tensor's values), naming the layer that failed.
    """
    if is_graph_network(model):
        return model

    def symbolic(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: symbolic(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [symbolic(item) for item in value]
        array = np.asarray(value)
        dtype = "int32" if array.dtype.kind in "iu" else "float32"
        # The first axis of a sample is its batch: the twin is declared with `None` there, so the
        # figure shows the model's own shape `(None, 28, 28, 1)` rather than the probe's `(2, ...)`.
        return keras.Input(shape=tuple(array.shape[1:]), dtype=dtype)

    # A one-element list is the structure Keras reports for a single-tensor model; unwrapping it
    # makes the twin callable with the bare tensor (a wrapped call warns about the structure).
    bare = sample[0] if isinstance(sample, (list, tuple)) and len(sample) == 1 else sample
    symbolic_sample = symbolic(bare)
    try:
        outputs = _call_the_model(model, symbolic_sample)
    except Exception as exc:  # a trace failure is a refusal, named with what tried
        raise ModelGraphError(
            f"{type(model).__name__}.call could not be traced with the sample given "
            f"({type(exc).__name__}: {exc}); pass a sample the model really takes, or read the "
            "layer tree (write_model_graph draws it either way)") from exc
    twin = keras.Model(inputs=symbolic_sample, outputs=outputs,
                       name=_keras_model_name(name or f"{getattr(model, 'name', 'model')}_graph"))
    return twin


def _keras_model_name(name: str) -> str:
    """A name Keras accepts for a model: letters, digits, ``._-`` only.

    The caller's ``name`` is a DISPLAY name (a run label such as ``vae_byclass (warmup) 10/100``), and
    it must not decide whether the figure can be drawn: Keras refused that one with ``ValueError:
    Argument name must be a string and cannot contain character /``, which took the whole figure set
    down with it.
    """
    cleaned = "".join(character if character.isalnum() or character in "._-" else "_"
                      for character in str(name))
    return cleaned or "model"


def _call_the_model(model: Any, symbolic_sample: Any) -> Any:
    """Call the model the way ITS signature takes the sample.

    A list of several tensors means "these are my inputs", and a ``call(self, left, right)`` takes
    them as arguments rather than as one list: the signature decides, so a caller does not have to
    know which shape of model it handed over. A single tensor, or a dict (which Keras passes as one
    argument by convention), is passed as it is.
    """
    if isinstance(symbolic_sample, list) and len(symbolic_sample) > 1:
        import inspect

        parameters = inspect.signature(model.call).parameters.values()
        positional = [parameter for parameter in parameters
                      if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)]
        if len(positional) == len(symbolic_sample):
            return model.call(*symbolic_sample)
    return model.call(symbolic_sample)


# ---------------------------------------------------------------------
# The artifacts
# ---------------------------------------------------------------------

def write_model_graph(model: Any, out_dir: Union[str, "Path"], sample: Any = None, *,
                      name: str = "model", graphviz: bool = True,
                      saved_model: bool = True, stem: str = "model_graph") -> Dict[str, Any]:
    """Write every artifact of a model's graph into ``out_dir``; never raises for one that fails.

    A run must not lose its weights or its own figures over an optional picture, so each artifact is
    attempted in isolation and a failure is RETURNED (``failed``), not raised and not swallowed: the
    caller reports it (a summary key, a log line) exactly as the figure suite does.

    Args:
        model: The model to draw.
        out_dir: Directory to write into (created). The caller decides where; a trainer passes its
            run's ``visualizations/``.
        sample: An input sample, or ``None`` to take one from the model (:func:`sample_from_model`).
        name: The graph's title, and the fallback twin name.
        graphviz: Also try ``<stem>_graphviz.png`` and ``.svg`` through ``keras.utils.plot_model``,
            which needs ``pydot`` AND the graphviz ``dot`` binary. The plain ``<stem>.png`` is drawn
            here with matplotlib and does not depend on either.
        saved_model: Try ``saved_model/``: the traced TensorFlow graph, which is what Netron and
            TensorBoard show as ops.
        stem: The file stem of the artifacts (``model_graph`` by default).

    Returns:
        ``{"dir": str, "written": [paths], "failed": {artifact: reason}, "traced": bool,
        "layers": int, "params": int}``. ``traced`` says whether a dataflow graph was available;
        ``written`` and ``failed`` are what a caller reports.
    """
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    failed: Dict[str, str] = {}

    def attempt(what: str, action, path: str) -> None:
        try:
            action()
            written.append(str(path))
        except Exception as exc:  # an artifact is optional; the run goes on (see the module docstring)
            reason = f"{type(exc).__name__}: {exc}"
            failed[what] = reason
            logger.warning(f"model graph: {what} was not written ({reason})")

    rows = layer_tree_rows(model)
    attempt("dot", lambda: Path(target / f"{stem}.dot").write_text(layer_tree_as_dot(model, name)),
            target / f"{stem}.dot")
    attempt("mermaid", lambda: Path(target / f"{stem}.md").write_text(_document(model, name, stem)),
            target / f"{stem}.md")
    # Two pictures, both drawn here: the layer tree (every layer, its parameters) always, and the
    # dataflow graph (nodes and arrows) as the main PNG as soon as the model can be traced.
    attempt("tree_png", lambda: _save_figure(layer_tree_as_figure(model, name)[0],
                                             target / f"{stem}_tree.png"),
            target / f"{stem}_tree.png")

    twin = None
    candidate = sample if sample is not None else sample_from_model(model)
    if candidate is not None:
        try:
            twin = functional_twin(model, candidate, name=f"{name}_graph")
        except ModelGraphError as exc:
            failed["keras"] = str(exc)
            failed["dataflow"] = str(exc)
    else:
        failed["dataflow"] = ("the model exposes no inputs to build a sample from; pass sample= to "
                              "draw the dataflow graph (the layer tree is written)")

    if twin is not None:
        attempt("keras", lambda: twin.save(str(target / f"{stem}.keras")), target / f"{stem}.keras")
        attempt("png", lambda: _save_figure(dataflow_graph_as_figure(twin, name)[0],
                                            target / f"{stem}.png"),
                target / f"{stem}.png")
        if graphviz:
            for extension in ("png", "svg"):
                attempt(f"graphviz_{extension}",
                        lambda extension=extension: keras.utils.plot_model(
                            twin, to_file=str(target / f"{stem}_graphviz.{extension}"), show_shapes=True,
                            show_layer_names=True, expand_nested=True, dpi=150, rankdir="TB"),
                        target / f"{stem}_graphviz.{extension}")
        if saved_model:
            attempt("saved_model", lambda: _save_traced(model, target / "saved_model", candidate),
                    target / "saved_model")
    else:
        # Nothing to trace: the TREE is the main picture (there is no graph), and the model's own
        # file is still worth an artifact a viewer opens.
        attempt("png", lambda: _save_figure(layer_tree_as_figure(model, name)[0], target / f"{stem}.png"),
                target / f"{stem}.png")
        failed["dataflow_graph"] = failed.get("dataflow", "no dataflow graph to draw")
        if getattr(model, "built", False):
            attempt("keras", lambda: model.save(str(target / f"{stem}.keras")), target / f"{stem}.keras")
        else:
            failed["keras"] = ("the model is not built yet, so it holds no weights to save; it is drawn "
                               "from its layer tree (the callback writes it again after training)")

    return {"dir": str(target), "written": written, "failed": failed, "traced": twin is not None,
            "layers": len(rows), "params": total_parameters(model, rows)}


def _document(model: Any, name: str, stem: str) -> str:
    """The Markdown beside the artifacts: what this is, what was drawn, and how to open it."""
    return "\n".join([
        f"# {name}: model graph",
        "",
        "Written by `dl_techniques.utils.model_graph`. A subclassed Keras model has no graph network",
        "until `call` is traced, so a viewer that reads the model file alone shows one block; these",
        "are the two views that do work:",
        "",
        f"- `{stem}.md` (this file): the LAYER TREE as a Mermaid diagram, which GitHub and VS Code",
        "  render with nothing installed, and the layer table below.",
        f"- `{stem}.keras`: the DATAFLOW graph (a functional twin sharing the model's own layers),",
        "  which a graph viewer can read. `saved_model/` is the traced TensorFlow graph.",
        f"- `{stem}.dot`: graphviz source, for `dot -Tpng {stem}.dot -o {stem}_graphviz.png`.",
        f"- `{stem}.png`: the DATAFLOW graph (a box per layer, an arrow per tensor) when the model can",
        "  be traced; otherwise the layer tree. Drawn with matplotlib, so it needs no graphviz.",
        f"- `{stem}_tree.png`: the layer tree: every layer, nested, with its parameters.",
        f"- `{stem}_graphviz.png`/`.svg`: `keras.utils.plot_model`'s rendering of the dataflow graph,",
        "  written when `pydot` and the graphviz `dot` binary are present.",
        "",
        "```mermaid",
        layer_tree_as_mermaid(model, name).rstrip("\n"),
        "```",
        "",
        layer_table_markdown(model).rstrip("\n"),
        "",
    ]) + "\n"


def _save_traced(model: keras.Model, path: Path, sample: Any) -> None:
    """Save the model's traced TensorFlow graph (TensorFlow is imported here, not at module scope).

    The function is traced on the ORIGINAL model, not on the twin: a stochastic layer holds its own
    seed-generator variable, and TensorFlow refuses to export a function whose resource is not
    tracked by the object being saved (measured: a VAE twin's seed generator made the export fail,
    while saving the model itself carries that variable).
    """
    import tensorflow as tf

    bare = sample[0] if isinstance(sample, (list, tuple)) and len(sample) == 1 else sample
    spec = tf.nest.map_structure(lambda item: tf.TensorSpec(item.shape, item.dtype), bare)
    concrete = tf.function(model.call).get_concrete_function(spec)
    tf.saved_model.save(model, str(path), signatures={"serving_default": concrete})


__all__ = [
    "BAND_GID",
    "GRAPH_FORMATS",
    "dataflow_graph_as_figure",
    "is_graph_network",
    "layer_tree_as_figure",
    "total_parameters",
    "ModelGraphError",
    "functional_twin",
    "layer_paths",
    "layer_table_markdown",
    "layer_tree_as_dot",
    "layer_tree_as_mermaid",
    "layer_tree_rows",
    "sample_from_model",
    "write_model_graph",
]
