"""``utils.weight_parameterization``: a weights file of one parameterization is refused by the other.

The subject is a minimal layer whose variables have the same count and shapes in both
modes, so nothing but the tag can tell two files apart. Every refusal is checked in both
directions and on every Keras path that reaches ``load_own_variables``: ``.weights.h5``,
``load_weights`` from a ``.keras`` archive, and ``load_model`` of an archive whose config
names the other mode.
"""

import json
import zipfile

import h5py
import keras
import numpy as np
import pytest

from dl_techniques.models.probabilistic.neural_hmm.transitions import StaticTransition
from dl_techniques.utils.weight_parameterization import (
    PARAMETERIZATION_TAG_KEY,
    WeightParameterizationTag,
)


class PlainLayer(keras.layers.Layer):
    """Two weights and a parameterization, without the mixin: the pre-mixin layout."""

    def __init__(self, parameterization="softmax", **kwargs):
        super().__init__(**kwargs)
        self.parameterization = parameterization

    def build(self, input_shape):
        self.start = self.add_weight(name="start", shape=(4,))
        self.rows = self.add_weight(name="rows", shape=(4, 4))
        super().build(input_shape)

    def call(self, inputs):
        return keras.ops.matmul(inputs, self.rows) + self.start

    def get_config(self):
        return {**super().get_config(), "parameterization": self.parameterization}


class TaggedLayer(WeightParameterizationTag, PlainLayer):
    """The same layer with the mixin."""


class SelectionLayer(WeightParameterizationTag, keras.layers.Layer):
    """A layer whose mode lives under another attribute name, optionally owning a tagged child."""

    parameterization_attribute = "selection_parameterization"

    def __init__(self, selection_parameterization="softmax", child_parameterization=None, **kwargs):
        super().__init__(**kwargs)
        self.selection_parameterization = selection_parameterization
        self.child = None if child_parameterization is None else TaggedLayer(child_parameterization)

    def build(self, input_shape):
        self.selection = self.add_weight(name="selection", shape=(4,))
        if self.child is not None:
            self.child.build(input_shape)
        super().build(input_shape)

    def call(self, inputs):
        outputs = inputs * self.selection
        return outputs if self.child is None else self.child(outputs)


def _model(layer, seed):
    inputs = keras.Input((4,))
    model = keras.Model(inputs, layer(inputs))
    rng = np.random.default_rng(seed)
    model.set_weights([rng.normal(size=w.shape).astype("float32") for w in model.get_weights()])
    return model


def _tagged(parameterization, seed, cls=TaggedLayer):
    return _model(cls(parameterization, name="subject"), seed)


def _save(model, path):
    if str(path).endswith(".weights.h5"):
        model.save_weights(path)
    else:
        model.save(path)
    return path


def _assert_same_weights(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)


def _datasets(path):
    """Every dataset of an h5 file, as ``{path: (dtype, shape, bytes)}``."""
    found = {}

    def visit(name, node):
        if isinstance(node, h5py.Dataset):
            found[name] = (str(node.dtype), node.shape, np.asarray(node).tobytes())

    with h5py.File(path, "r") as file:
        file.visititems(visit)
    return found


CROSSINGS = [("softmax", "square_root"), ("square_root", "softmax")]
MODES = ["softmax", "square_root"]
SUFFIXES = [".weights.h5", ".keras"]


def _message(saved, loading):
    return f"parameterization='{loading}'.*saved with parameterization='{saved}'"


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("saved, loading", CROSSINGS)
def test_load_weights_refuses_the_other_parameterization_and_assigns_nothing(saved, loading, suffix, tmp_path):
    path = _save(_tagged(saved, seed=1), tmp_path / f"saved{suffix}")
    target = _tagged(loading, seed=2)
    before = target.get_weights()
    with pytest.raises(ValueError, match=_message(saved, loading)):
        target.load_weights(path)
    _assert_same_weights(target.get_weights(), before)


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("saved, loading", CROSSINGS)
def test_without_the_mixin_the_same_load_is_silent(saved, loading, suffix, tmp_path):
    """The reason the mixin exists. If Keras starts refusing this, the mixin can go."""
    source = _tagged(saved, seed=1, cls=PlainLayer)
    path = _save(source, tmp_path / f"saved{suffix}")
    target = _tagged(loading, seed=2, cls=PlainLayer)
    target.load_weights(path)
    _assert_same_weights(target.get_weights(), source.get_weights())


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("mode", MODES)
def test_load_weights_accepts_the_same_parameterization(mode, suffix, tmp_path):
    source = _tagged(mode, seed=1)
    path = _save(source, tmp_path / f"saved{suffix}")
    target = _tagged(mode, seed=2)
    target.load_weights(path)
    _assert_same_weights(target.get_weights(), source.get_weights())


@pytest.mark.parametrize("mode", MODES)
def test_load_model_accepts_an_archive_of_either_parameterization(mode, tmp_path):
    source = _tagged(mode, seed=1)
    path = _save(source, tmp_path / "saved.keras")
    loaded = keras.models.load_model(path, custom_objects={"TaggedLayer": TaggedLayer})
    assert loaded.get_layer("subject").parameterization == mode
    _assert_same_weights(loaded.get_weights(), source.get_weights())


@pytest.mark.parametrize("saved, loading", CROSSINGS)
def test_load_model_refuses_an_archive_whose_config_names_the_other_parameterization(saved, loading, tmp_path):
    honest = _save(_tagged(saved, seed=1), tmp_path / "honest.keras")
    edited = tmp_path / "edited.keras"
    with zipfile.ZipFile(honest) as zin, zipfile.ZipFile(edited, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "config.json":
                config = json.loads(data)
                (entry,) = [e for e in config["config"]["layers"] if e["class_name"] == "TaggedLayer"]
                assert entry["config"]["parameterization"] == saved
                entry["config"]["parameterization"] = loading
                data = json.dumps(config).encode()
            zout.writestr(info.filename, data)
    with pytest.raises(ValueError, match=_message(saved, loading)):
        keras.models.load_model(edited, custom_objects={"TaggedLayer": TaggedLayer})


@pytest.mark.parametrize("saved, loading", CROSSINGS)
def test_skip_mismatch_warns_with_the_same_message_and_leaves_the_weights(saved, loading, tmp_path):
    path = _save(_tagged(saved, seed=1), tmp_path / "saved.weights.h5")
    target = _tagged(loading, seed=2)
    before = target.get_weights()
    with pytest.warns(UserWarning, match=f"(?s){_message(saved, loading)}"):
        target.load_weights(path, skip_mismatch=True)
    _assert_same_weights(target.get_weights(), before)


def test_a_softmax_file_holds_exactly_what_the_layer_wrote_without_the_mixin(tmp_path):
    plain = _save(_tagged("softmax", seed=1, cls=PlainLayer), tmp_path / "plain.weights.h5")
    tagged = _save(_tagged("softmax", seed=1), tmp_path / "tagged.weights.h5")
    with h5py.File(plain, "r") as a, h5py.File(tagged, "r") as b:
        names_a, names_b = [], []
        a.visit(names_a.append)
        b.visit(names_b.append)
    # The layer path is derived from the class name, the one intended difference.
    assert [n.replace("plain_layer", "tagged_layer") for n in names_a] == names_b
    renamed = {k.replace("plain_layer", "tagged_layer"): v for k, v in _datasets(plain).items()}
    assert renamed == _datasets(tagged)


def test_a_square_root_file_differs_from_the_softmax_one_by_the_tag_alone(tmp_path):
    softmax = _datasets(_save(_tagged("softmax", seed=1), tmp_path / "softmax.weights.h5"))
    square_root = _datasets(_save(_tagged("square_root", seed=1), tmp_path / "square_root.weights.h5"))
    (tag_path,) = set(square_root) - set(softmax)
    assert tag_path.endswith(f"/vars/{PARAMETERIZATION_TAG_KEY}")
    assert square_root.pop(tag_path)[2] == b"square_root"
    assert square_root == softmax


@pytest.mark.parametrize("mode", MODES)
def test_an_empty_store_gets_the_keras_count_error_and_not_a_parameterization_error(mode):
    layer = TaggedLayer(mode)
    layer.build((None, 4))
    with pytest.raises(ValueError, match="expected 2 variables, but received 0"):
        layer.load_own_variables({})


@pytest.mark.parametrize("mode", MODES)
def test_a_store_with_the_wrong_number_of_variables_still_gets_the_keras_count_error(mode):
    layer = TaggedLayer(mode)
    layer.build((None, 4))
    store = {"0": np.zeros(4, "float32")}
    if mode != "softmax":
        store[PARAMETERIZATION_TAG_KEY] = np.frombuffer(mode.encode(), dtype=np.uint8)
    with pytest.raises(ValueError, match="expected 2 variables, but received 1"):
        layer.load_own_variables(store)


@pytest.mark.parametrize("saved, loading", CROSSINGS)
def test_the_attribute_name_is_the_class_s_to_choose(saved, loading, tmp_path):
    path = _save(_model(SelectionLayer(saved), seed=1), tmp_path / "saved.weights.h5")
    target = _model(SelectionLayer(loading), seed=2)
    with pytest.raises(
        ValueError, match=f"selection_parameterization='{loading}'.*saved with selection_parameterization='{saved}'"
    ):
        target.load_weights(path)


def test_a_tagged_parent_and_its_tagged_child_each_round_trip_their_own_variables(tmp_path):
    source = _model(SelectionLayer("square_root", child_parameterization="square_root"), seed=1)
    path = _save(source, tmp_path / "saved.weights.h5")
    tags = [p for p in _datasets(path) if p.endswith(PARAMETERIZATION_TAG_KEY)]
    assert len(tags) == 2
    target = _model(SelectionLayer("square_root", child_parameterization="square_root"), seed=2)
    target.load_weights(path)
    _assert_same_weights(target.get_weights(), source.get_weights())


@pytest.mark.parametrize("saved, loading", CROSSINGS)
def test_a_child_is_refused_even_when_its_parent_matches(saved, loading, tmp_path):
    path = _save(_model(SelectionLayer("square_root", child_parameterization=saved), seed=1), tmp_path / "s.weights.h5")
    target = _model(SelectionLayer("square_root", child_parameterization=loading), seed=2)
    with pytest.raises(ValueError, match=_message(saved, loading)):
        target.load_weights(path)


def test_a_file_saved_at_another_coordinate_radius_loads_with_the_same_probabilities(tmp_path):
    def build(radius):
        layer = StaticTransition(4, parameterization="square_root", coordinate_radius=radius)
        inputs = keras.Input((3,))
        return keras.Model(inputs, layer(inputs)), layer

    def probabilities(model):
        return [np.exp(keras.ops.convert_to_numpy(out)) for out in model(np.zeros((1, 3), "float32"))]

    def row_norms(layer):
        return np.linalg.norm(keras.ops.convert_to_numpy(layer.transition_logits), axis=-1)

    source, source_layer = build(2.0)
    coordinates = np.random.default_rng(1).uniform(0.2, 1.0, size=(4, 4))
    source_layer.transition_logits.assign(2.0 * coordinates / np.linalg.norm(coordinates, axis=-1, keepdims=True))
    path = _save(source, tmp_path / "saved.weights.h5")

    target, target_layer = build(1.5)
    target.load_weights(path)
    _assert_same_weights(target.get_weights(), source.get_weights())
    _assert_same_weights(probabilities(target), probabilities(source))
    np.testing.assert_allclose(row_norms(target_layer), 2.0, rtol=1e-6, atol=0)

    # A zero gradient moves nothing, so what changes is the loading layer's constraint alone.
    variables = [target_layer.pi_logits, target_layer.transition_logits]
    keras.optimizers.SGD(1.0).apply_gradients([(keras.ops.zeros(v.shape), v) for v in variables])
    np.testing.assert_allclose(row_norms(target_layer), 1.5, rtol=1e-6, atol=0)
    for got, want in zip(probabilities(target), probabilities(source)):
        np.testing.assert_allclose(got, want, atol=1e-6, rtol=0)
