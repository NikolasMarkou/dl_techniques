"""The TabFM weight map against the reference names, and a transplant sanity check.

Plan step 8 (``plans/plan-2026-12-09T083124-23afd826``). Two claims:

1. ``tabfm_weight_map(model)`` pairs EVERY official tensor name of
   ``tabfm_numpy_reference.param_shapes(config)`` with exactly one variable of the
   model, once each, with a transform whose output has the variable's shape, and
   covers every variable of the model. The reference names are the contract the
   official safetensors files follow (their headers equal the reference's shape
   generator at the released size, step 4).
2. Loading a reference state dict through that map makes the Keras forward equal the
   float64 NumPy reference forward at the float32 noise floor. This is the integration
   check of the whole port (every stage, the CLS columns, the in-context stage, the
   output heads). It is a SANITY check, not the parity rule: the final tolerance rule,
   the loader and the mutants belong to plan step 9 (``test_parity.py``). The bar here is
   ``10 * g`` with ``g`` the reference's own float32-versus-float64 gap on the same
   inputs, measured in the test (decisions.md D-014).

The module also holds the helpers ``test_model.py`` imports (input shapes, a tiny model
loaded from a random reference state dict, one input draw).

Measured CPU-only (TF32 scoped off by the directory's ``conftest.py``).
"""

from typing import Any, Dict, Optional, Tuple

import keras
import numpy as np
import pytest

from dl_techniques.models.tabular.tabfm.model import TabFM
from dl_techniques.models.tabular.tabfm.official_weights import tabfm_weight_map
from tests.test_layers.test_tabular import tabfm_numpy_reference as ref

TASKS = ("classification", "regression")

#: The ``build`` shapes of the dict input, with every extent unknown.
INPUT_SHAPES = {
    "x": (None, None, None), "y": (None, None), "train_size": (None,),
    "cat_mask": (None, None), "d": (None,),
}

#: Seeds of the transplant sanity check (the model-level g of D-013 used the same 12).
NOISE_SEEDS = tuple(range(12))

#: A configuration whose every dimension differs from the tiny one and from its
#: neighbours (non-square kernels, three CLS columns, a non-default decoder width, a
#: group of two slots), so a swapped or hard-wired hyperparameter changes a SHAPE.
ODD_CONFIG = dict(
    embed_dim=12, col_num_blocks=1, col_nhead=3, col_num_inds=3, row_num_blocks=3,
    row_nhead=3, row_num_cls=3, icl_num_blocks=3, icl_nhead=6, ff_factor=2, num_freq=5,
    feature_group_size=2, max_classes=7, decoder_hidden=24,
)

_REFERENCE_KEYS = (
    "embed_dim", "col_num_blocks", "col_nhead", "col_num_inds", "row_num_blocks",
    "row_nhead", "row_num_cls", "icl_num_blocks", "icl_nhead", "ff_factor", "num_freq",
    "feature_group_size", "max_classes", "decoder_hidden", "row_rope_base",
)


def tiny_model(task: str, **overrides: Any) -> TabFM:
    """A tiny (or overridden) model, explicitly built with every extent unknown."""
    model = TabFM.from_variant("tiny", task=task, **overrides)
    model.build(INPUT_SHAPES)
    return model


def reference_config(model: TabFM) -> Dict[str, object]:
    """The reference configuration of a model, read off the model (never retyped)."""
    config = {key: getattr(model, key) for key in _REFERENCE_KEYS}
    config["is_classifier"] = model.task == "classification"
    return config


def transplant(model: TabFM, state_dict: Dict[str, np.ndarray]) -> None:
    """Fill every variable of ``model`` from a reference state dict through the weight map."""
    for name, variable, transform in tabfm_weight_map(model):
        value = transform(state_dict[name])
        assert tuple(value.shape) == tuple(variable.shape), name
        variable.assign(value.astype(np.float32))


def draw_case(
        config: Dict[str, object], seed: int, *, clean: bool = True,
        batch: int = 3, rows: int = 11, width: int = 7,
        train_size: Optional[np.ndarray] = None, d: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """One random case: ``(state dict, reference inputs, Keras inputs)``.

    The state dict and the cells are rounded to float32 ONCE and both runs use the rounded
    values, so a gap between the two forwards is computation rounding only. ``clean``
    replaces the NaN cells by standard-normal draws; ``clean=False`` keeps them, which the
    model maps to the ``-100`` sentinel and which sends the Fourier arguments to about 300
    (float32 ``sin`` / ``cos`` then carry about 1e-5 per cell: that set has its own g).
    """
    rng = np.random.default_rng(seed)
    state_dict = {
        key: value.astype(np.float32).astype(np.float64)
        for key, value in ref.random_state_dict(config, rng).items()}
    raw = ref.make_inputs(
        config, rng, batch=batch, rows=rows, width=width, train_size=train_size, d=d)
    x = raw["x"]
    if clean:
        x = np.where(np.isnan(x), rng.standard_normal(x.shape), x)
    raw["x"] = x.astype(np.float32).astype(np.float64)
    raw["y"] = raw["y"].astype(np.float32).astype(np.float64)
    return state_dict, raw, keras_inputs(raw)


def keras_inputs(raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The dict input of the model from reference inputs (float32 / int32 / bool)."""
    return dict(
        x=raw["x"].astype(np.float32), y=raw["y"].astype(np.float32),
        train_size=raw["train_size"].astype(np.int32),
        cat_mask=raw["cat_mask"].astype(bool), d=raw["d"].astype(np.int32))


def run(model: TabFM, inputs: Dict[str, np.ndarray]) -> np.ndarray:
    """Eager forward pass as a NumPy array."""
    return keras.ops.convert_to_numpy(model(inputs))


def loaded_model(task: str, seed: int = 0, **overrides: Any) -> TabFM:
    """A tiny (or overridden) model whose variables hold a random reference state dict."""
    model = tiny_model(task, **overrides)
    rng = np.random.default_rng(seed)
    transplant(model, {
        key: value.astype(np.float32)
        for key, value in ref.random_state_dict(reference_config(model), rng).items()})
    return model


# ---------------------------------------------------------------------


class TestWeightMap:
    """``tabfm_weight_map``: names, shapes, coverage."""

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("include_top", [True, False])
    @pytest.mark.parametrize("overrides", [{}, ODD_CONFIG], ids=["tiny", "odd"])
    def test_names_and_shapes_equal_the_reference_exactly(self, task, include_top, overrides):
        model = tiny_model(task, include_top=include_top, **overrides)
        expected = ref.param_shapes(reference_config(model))
        if not include_top:
            expected = {k: v for k, v in expected.items() if not k.startswith("icl_predictor.decoder.")}

        entries = tabfm_weight_map(model)
        names = [name for name, _, _ in entries]
        assert len(names) == len(set(names)), "an official name is paired twice"
        assert set(names) == set(expected)
        for name, variable, transform in entries:
            transformed = transform(np.zeros(expected[name], dtype=np.float32))
            assert tuple(transformed.shape) == tuple(variable.shape), (
                f"{name}: official {expected[name]} becomes {tuple(transformed.shape)}, "
                f"variable is {tuple(variable.shape)}")

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("include_top", [True, False])
    def test_the_map_covers_every_variable_once(self, task, include_top):
        model = tiny_model(task, include_top=include_top)
        entries = tabfm_weight_map(model)
        mapped = [id(variable) for _, variable, _ in entries]
        assert len(mapped) == len(set(mapped)), "a variable is filled by two official tensors"
        assert set(mapped) == {id(variable) for variable in model.weights}
        assert len(model.weights) == len(entries)

    @pytest.mark.parametrize("task", TASKS)
    def test_buffers_are_the_non_trainable_variables(self, task):
        model = tiny_model(task)
        for name, variable, _ in tabfm_weight_map(model):
            assert ref.is_buffer(name) == (not variable.trainable), name
        non_trainable = [name for name, v, _ in tabfm_weight_map(model) if not v.trainable]
        # two Fourier banks and two rotary frequency vectors (checkpoint buffers)
        assert len(non_trainable) == 4
        assert len(model.non_trainable_weights) == 4

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("overrides", [{}, ODD_CONFIG], ids=["tiny", "odd"])
    def test_the_element_count_equals_the_reference_count(self, task, overrides):
        model = tiny_model(task, **overrides)
        tensors, elements, buffers = ref.count_params(ref.param_shapes(reference_config(model)))
        assert len(tabfm_weight_map(model)) == tensors
        assert model.count_params() == elements
        assert sum(int(np.prod(v.shape)) for v in model.non_trainable_weights) == buffers

    def test_the_label_encoder_names_follow_the_task(self):
        classification = {n for n, _, _ in tabfm_weight_map(tiny_model("classification"))}
        regression = {n for n, _, _ in tabfm_weight_map(tiny_model("regression"))}
        assert "icl_predictor.y_encoder.projection.weight" in classification
        assert "icl_predictor.y_encoder.layers.0.weight" not in classification
        assert "icl_predictor.y_encoder.layers.1.bias" in regression
        assert "icl_predictor.y_encoder.projection.weight" not in regression
        assert "cell_embedder.y_embedder_lookup.weight" in classification
        assert "cell_embedder.y_embedder_lookup.layers.0.weight" in regression

    def test_cls_tokens_are_reshaped_into_the_register_bank(self):
        model = tiny_model("classification")
        entry = next(e for e in tabfm_weight_map(model) if e[0] == "cls_tokens")
        official = np.arange(2 * 8, dtype=np.float32).reshape(2, 8)
        assert entry[1].shape == (1, 2, 8)
        np.testing.assert_array_equal(entry[2](official), official[None])

    def test_an_unbuilt_model_is_refused(self):
        model = TabFM.from_variant("tiny")
        with pytest.raises(ValueError, match="needs a built model"):
            tabfm_weight_map(model)


# ---------------------------------------------------------------------


class TestTransplantSanity:
    """A reference state dict loaded through the map: Keras forward versus the float64 reference."""

    @staticmethod
    def _gaps(task: str, clean: bool, seeds, **overrides):
        """``(gap, g)`` per seed: Keras float32 and reference float32, each against float64."""
        model = tiny_model(task, **overrides)
        config = reference_config(model)
        gaps, noise, scale = [], [], []
        for seed in seeds:
            state_dict, raw, inputs = draw_case(config, seed, clean=clean)
            transplant(model, state_dict)
            expected = ref.forward(state_dict, config, raw, dtype=np.float64)
            single = ref.forward(
                {k: v.astype(np.float32) for k, v in state_dict.items()}, config, raw, dtype=np.float32)
            gaps.append(float(np.max(np.abs(run(model, inputs) - expected))))
            noise.append(float(np.max(np.abs(single - expected))))
            scale.append(float(np.max(np.abs(expected))))
        return gaps, noise, scale

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("clean", [True, False], ids=["clean", "sentinel"])
    def test_the_model_matches_the_reference_at_the_float32_noise_floor(self, task, clean):
        gaps, noise, scale = self._gaps(task, clean, NOISE_SEEDS)
        bar = 10 * max(noise)
        assert max(scale) > 0.5, "outputs too small for the bar to mean anything"
        assert max(gaps) <= bar, (
            f"{task} clean={clean}: max |keras - float64 reference| {max(gaps):.3e} "
            f"above 10 * g = {bar:.3e} (g = {max(noise):.3e}); per seed {gaps}")
        # ``g`` must be measuring something: the bar is far below the output scale
        assert bar < 0.05 * max(scale)

    @pytest.mark.parametrize("task", TASKS)
    def test_a_model_with_other_hyperparameters_also_matches(self, task):
        """Three CLS columns, a group of two, ff_factor 2, a decoder width of 24: wiring, not defaults."""
        gaps, noise, scale = self._gaps(task, True, range(4), **ODD_CONFIG)
        assert max(scale) > 0.5
        assert max(gaps) <= 10 * max(noise), (max(gaps), max(noise))

    @pytest.mark.parametrize("task", TASKS)
    def test_include_top_false_matches_the_reference_representation(self, task):
        model = tiny_model(task, include_top=False)
        config = reference_config(model)
        for seed in range(4):
            state_dict, raw, inputs = draw_case(config, seed)
            transplant(model, state_dict)
            expected = ref.forward(state_dict, config, raw, dtype=np.float64, include_top=False)
            single = ref.forward(
                {k: v.astype(np.float32) for k, v in state_dict.items()}, config, raw,
                dtype=np.float32, include_top=False)
            got = run(model, inputs)
            assert got.shape == expected.shape == (3, 11, model.icl_dim)
            assert np.max(np.abs(got - expected)) <= 10 * np.max(np.abs(single - expected)), seed

    @pytest.mark.parametrize("task", TASKS)
    def test_the_transplant_is_not_vacuous(self, task):
        """The default-initialised model differs from the transplanted one by far more than g."""
        model = tiny_model(task)
        config = reference_config(model)
        state_dict, raw, inputs = draw_case(config, 0)
        before = run(model, inputs)
        transplant(model, state_dict)
        after = run(model, inputs)
        expected = ref.forward(state_dict, config, raw, dtype=np.float64)
        assert np.max(np.abs(after - expected)) < 0.1 * np.max(np.abs(before - expected))
