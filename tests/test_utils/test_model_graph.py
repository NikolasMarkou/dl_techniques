"""``dl_techniques.utils.model_graph``: a picture of a model that is not a graph network.

The complaint this answers: a subclassed ``keras.Model`` has no layer graph until ``call`` is
traced, so a viewer that reads the model file (Netron) shows one opaque block and
``keras.utils.plot_model`` refuses it outright. Everything here is written into ``tmp_path``; the
one environment fact the tests rely on is that this venv has no ``pydot``, which is asserted rather
than assumed (a machine that HAS it gets the PNG branch exercised instead, and the test says which).
"""

import json
from pathlib import Path

import keras
import numpy as np
import pytest

from dl_techniques.utils import model_graph as mg


def subclassed(width: int = 8) -> keras.Model:
    """The shape from the report: two Dense layers, a ``call``, no ``build`` and no graph."""

    class TwoDense(keras.Model):
        def __init__(self):
            super().__init__()
            self.dense1 = keras.layers.Dense(width, activation="relu")
            self.dense2 = keras.layers.Dense(3)

        def call(self, inputs):
            return self.dense2(self.dense1(inputs))

    return TwoDense()


def value_reading() -> keras.Model:
    """A ``call`` that reads its input's values, so it cannot be traced symbolically."""

    class ValueReading(keras.Model):
        def __init__(self):
            super().__init__()
            self.dense = keras.layers.Dense(3)

        def call(self, inputs):
            return self.dense(inputs * float(np.asarray(inputs).mean()))

    return ValueReading()


def functional(width: int = 4) -> keras.Model:
    inner = keras.layers.Dense(width, name="inner")
    head = keras.layers.Dense(3, name="head")
    inputs = keras.Input((6,), name="features")
    return keras.Model(inputs=inputs, outputs=head(inner(inputs)), name="functional_probe")


def prepared(model: keras.Model, rows: int = 2, width: int = 5) -> keras.Model:
    """Call a model once so Keras records how it was built (the only thing a subclassed one keeps)."""
    model(np.zeros((rows, width), dtype="float32"))
    return model


def test_the_layer_tree_is_every_nested_layer_with_its_path_parameters_and_shape():
    block = keras.Sequential([keras.layers.Dense(4, name="inner")], name="block")
    inputs = keras.Input((5,), name="features")
    model = keras.Model(inputs=inputs, outputs=keras.layers.Dense(2)(block(inputs)))
    rows = mg.layer_tree_rows(model)
    paths = [row["path"] for row in rows]
    assert "features" in paths and "block" in paths and "block/inner" in paths
    inner = next(row for row in rows if row["path"] == "block/inner")
    assert inner["class"] == "Dense" and inner["params"] == 24 and inner["shape"] == "(None, 4)"
    assert inner["depth"] == 1
    assert mg.total_parameters(model, rows) == int(model.count_params()), \
        "the footer counts each variable once, while a container row reports its children's"


def test_a_functional_model_is_its_own_twin_and_keeps_every_layer():
    model = functional()
    assert mg.functional_twin(model, np.zeros((2, 6), "float32")) is model
    assert mg.sample_from_model(model)[0].shape == (2, 6)


def test_the_twin_is_a_view_of_the_same_layers_and_computes_the_same_function():
    """The point of the twin: a graph to draw, not a second model to train."""
    model = prepared(subclassed())
    sample = np.random.default_rng(0).standard_normal((4, 5)).astype("float32")
    before = np.asarray(model(sample))
    twin = mg.functional_twin(model, mg.sample_from_model(model))
    assert twin is not model and len(twin.layers) >= 2
    assert any(twin_layer is model_layer for twin_layer in twin.layers for model_layer in model.layers), \
        "the twin must be built from the model's OWN layer objects"
    twin_input = np.zeros((2, 5), dtype="float32")
    np.testing.assert_allclose(np.asarray(twin(twin_input)), np.asarray(model(twin_input)), rtol=0, atol=0)
    np.testing.assert_array_equal(np.asarray(model(sample)), before)


def test_a_subclassed_model_that_reports_inputs_and_outputs_is_still_wrapped(tmp_path):
    """The bug the artifact test below pins: ``outputs`` does not make a model a graph network.

    A built subclassed model can expose both (measured: the VAE reports 1 input and 4 outputs), and a
    first version of the twin treated that as "already a graph", so the file it wrote was the
    subclassed model again and a viewer still showed one block.
    """
    import zipfile

    from dl_techniques.models.vision.vae.model import create_vae

    vae = create_vae(input_shape=(28, 28, 1), latent_dim=4, variant="micro")
    vae(np.zeros((2, 28, 28, 1), dtype="float32"))
    assert len(vae.outputs) == 4 and not mg.is_graph_network(vae)
    assert mg.functional_twin(vae, mg.sample_from_model(vae)) is not vae
    out = mg.write_model_graph(vae, tmp_path / "vae_graph", name="vae", saved_model=False)
    with zipfile.ZipFile(Path(out["dir"]) / "model_graph.keras") as archive:
        stored = json.loads(archive.read("config.json"))
    assert stored["class_name"] == "Functional"
    assert stored["config"]["input_layers"] and stored["config"]["output_layers"]


def test_the_saved_twin_is_a_functional_config_which_is_what_a_viewer_renders(tmp_path):
    """The file a viewer opens must be a GRAPH: a Functional config, with its input and output layers."""
    import zipfile

    model = prepared(subclassed())
    out = mg.write_model_graph(model, tmp_path / "netron", name="two_dense")
    with zipfile.ZipFile(Path(out["dir"]) / "model_graph.keras") as archive:
        stored = json.loads(archive.read("config.json"))
    # The .keras format nests the model's own config one level down.
    config = stored["config"]
    assert stored["class_name"] == "Functional", stored["class_name"]
    assert config["input_layers"] and config["output_layers"]
    assert any(layer["class_name"] == "Dense" for layer in config["layers"])


def test_a_sequential_and_a_functional_model_are_their_own_graph():
    assert mg.is_graph_network(functional())
    assert mg.is_graph_network(keras.Sequential([keras.layers.Input((3,)), keras.layers.Dense(2)]))
    assert not mg.is_graph_network(prepared(subclassed()))


def test_the_dataflow_graph_reads_its_edges_from_the_keras3_inbound_nodes(tmp_path):
    """Keras 3.8's ``inbound_nodes`` are ``{"args": [__keras_tensor__...]}``, not the classic tuple.

    A parser that assumed the tuple found ZERO edges on this model and drew one column of boxes, so
    the edges, the rank count and the wrap are all pinned here.
    """
    model = functional()
    twin = mg.functional_twin(model, mg.sample_from_model(model))
    figure, axes = mg.dataflow_graph_as_figure(twin, "probe")
    assert len(axes.patches) >= 4, "a box per layer plus the band frames"
    assert len(axes.texts) >= 2 * len(twin.layers)
    header = axes.get_title() is not None
    assert header
    title = figure.axes[0].get_title()
    assert title == "an arrow is one layer's output feeding another; a band wraps at 8 ranks, " \
                     "routed down the right margin"
    assert "dataflow graph" in figure._suptitle.get_text()
    assert "3 layers, 2 edges, 3 ranks" in figure._suptitle.get_text()
    mg._save_figure(figure, tmp_path / "flow.png")
    assert (tmp_path / "flow.png").stat().st_size > 5_000


def test_a_short_band_wraps_the_chain_into_more_bands(tmp_path):
    """A 20-layer chain at 8 ranks a band is 3 bands, and the figure says so in its axis label."""
    model = keras.Sequential([keras.layers.Input((4,))] + [keras.layers.Dense(4) for _ in range(20)])
    model(np.zeros((1, 4), "float32"))
    figure, axes = mg.dataflow_graph_as_figure(model, "chain", ranks_per_band=8)
    frames = [patch for patch in axes.patches if patch.get_gid() == mg.BAND_GID]
    assert len(frames) == 3, f"expected 3 bands, drew {len(frames)}"
    mg._save_figure(figure, tmp_path / "chain.png")


def test_the_dataflow_graph_refuses_a_model_that_is_not_a_graph_network():
    with pytest.raises(mg.ModelGraphError, match="needs a functional model"):
        mg.dataflow_graph_as_figure(prepared(subclassed()), "sub")


def test_both_pictures_are_written_for_a_traceable_model(tmp_path):
    """The graph is the main PNG and the tree keeps its own file: two views, one run."""
    out = mg.write_model_graph(prepared(subclassed()), tmp_path / "both", name="two_dense",
                              graphviz=False, saved_model=False)
    names = sorted(Path(path).name for path in out["written"])
    assert "model_graph.png" in names and "model_graph_tree.png" in names
    assert Path(out["dir"], "model_graph.png").stat().st_size > 4_000
    assert Path(out["dir"], "model_graph_tree.png").stat().st_size > 4_000


def test_a_dict_output_model_is_traced_with_every_output():
    from dl_techniques.models.vision.vae.model import create_vae

    vae = create_vae(input_shape=(28, 28, 1), latent_dim=4, variant="micro")
    sample = np.zeros((2, 28, 28, 1), dtype="float32")
    vae(sample)
    twin = mg.functional_twin(vae, mg.sample_from_model(vae))
    outputs = twin(sample)
    assert sorted(outputs) == ["reconstruction", "z", "z_log_var", "z_mean"]
    assert tuple(outputs["reconstruction"].shape) == (2, 28, 28, 1)


def test_a_single_build_shape_is_enough_for_a_subclassed_model():
    """Measured on Keras 3.8: after a call a plain subclass keeps ``_build_shapes_dict`` only."""
    model = prepared(subclassed())
    sample = mg.sample_from_model(model)
    assert sample is not None and sample.shape == (2, 5)
    assert mg.functional_twin(model, sample) is not None


def two_input_model() -> keras.Model:
    class TwoInputs(keras.Model):
        def __init__(self):
            super().__init__()
            self.head = keras.layers.Dense(2)

        def call(self, left, right):
            return self.head(keras.ops.concatenate([left, right], axis=-1))

    return TwoInputs()


def test_a_guessed_sample_for_a_two_tensor_model_is_refused_not_shuffled():
    """Keras records only the FIRST build shape (measured): guessing would trace with one argument.

    The refusal names the class and points at ``sample=``; the caller that KNOWS its model passes
    both tensors and gets the graph (the test below).
    """
    model = two_input_model()
    model(np.zeros((2, 3), "float32"), np.zeros((2, 4), "float32"))
    assert list(model._build_shapes_dict) == ["input_shape"], "Keras keeps the first shape only"
    with pytest.raises(mg.ModelGraphError, match="could not be traced"):
        mg.functional_twin(model, mg.sample_from_model(model))


def test_a_caller_that_passes_both_tensors_gets_the_graph_of_a_two_input_model():
    model = two_input_model()
    model(np.zeros((2, 3), "float32"), np.zeros((2, 4), "float32"))
    sample = [np.zeros((2, 3), "float32"), np.zeros((2, 4), "float32")]
    twin = mg.functional_twin(model, sample)
    assert tuple(np.asarray(twin(sample)).shape) == (2, 2)


def test_a_model_whose_call_cannot_be_traced_keeps_its_tree_and_is_refused_by_name(tmp_path):
    model = prepared(value_reading())
    out = mg.write_model_graph(model, tmp_path / "graph", sample=np.zeros((2, 5), "float32"),
                              name="value_reading")
    assert out["traced"] is False and out["layers"] >= 1
    assert "ValueReading.call could not be traced" in out["failed"]["dataflow"]
    assert "sample" in out["failed"]["dataflow"]
    assert (tmp_path / "graph" / "model_graph.dot").is_file()
    assert (tmp_path / "graph" / "model_graph.md").is_file()


def test_an_unbuilt_model_with_no_shapes_gets_the_tree_only(tmp_path):
    model = subclassed()          # never called: Keras knows nothing about its inputs
    assert mg.sample_from_model(model) is None
    out = mg.write_model_graph(model, tmp_path / "unbuilt", name="unbuilt")
    assert out["traced"] is False
    assert "exposes no inputs" in out["failed"]["dataflow"]
    assert "not built yet" in out["failed"]["keras"]
    assert (tmp_path / "unbuilt" / "model_graph.md").is_file()


def test_the_document_carries_a_mermaid_block_and_the_layer_table(tmp_path):
    out = mg.write_model_graph(prepared(subclassed()), tmp_path / "doc", name="two_dense")
    document = (Path(out["dir"]) / "model_graph.md").read_text()
    assert "```mermaid" in document and document.count("```") >= 2
    assert "| layer | class | output shape | parameters | trainable |" in document
    assert mg.layer_tree_as_mermaid(prepared(subclassed())).startswith("graph TD")
    assert mg.layer_tree_as_dot(prepared(subclassed())).startswith('digraph "model" {')


def test_the_written_keras_twin_reloads_and_computes_the_same_function(tmp_path):
    model = prepared(subclassed())
    out = mg.write_model_graph(model, tmp_path / "reload", name="two_dense")
    twin_file = Path(out["dir"]) / "model_graph.keras"
    assert twin_file.is_file()
    reloaded = keras.models.load_model(twin_file)
    sample = np.random.default_rng(1).standard_normal((3, 5)).astype("float32")
    np.testing.assert_allclose(np.asarray(reloaded(sample)), np.asarray(model(sample)), rtol=0, atol=1e-6)


def test_the_picture_always_exists_and_only_the_graphviz_one_needs_graphviz(tmp_path):
    """The PNG is drawn here with matplotlib; ``plot_model``'s is the extra that needs ``pydot``."""
    import importlib.util

    has_pydot = importlib.util.find_spec("pydot") is not None
    out = mg.write_model_graph(prepared(subclassed()), tmp_path / "artifacts", name="two_dense",
                              graphviz=True, saved_model=True)
    picture = Path(out["dir"]) / "model_graph.png"
    assert picture.is_file() and picture.stat().st_size > 5_000, "the picture does not need graphviz"
    if not has_pydot:
        assert "pydot" in out["failed"]["graphviz_png"] and "pydot" in out["failed"]["graphviz_svg"]
    else:
        assert (Path(out["dir"]) / "model_graph_graphviz.png").is_file() or "graphviz_png" in out["failed"]
    assert sorted(out) == ["dir", "failed", "layers", "params", "traced", "written"]


def test_the_failure_mapping_is_json_serializable(tmp_path):
    """A trainer writes this mapping into the run; it must survive ``json.dump`` unchanged."""
    out = mg.write_model_graph(prepared(value_reading()), tmp_path / "json",
                              sample=np.zeros((2, 5), "float32"))
    payload = json.dumps({"written": out["written"], "failed": out["failed"],
                          "traced": out["traced"], "layers": out["layers"], "params": out["params"]})
    assert json.loads(payload)["traced"] is False
