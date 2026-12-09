"""House-shape, serialization, gradient and invariance tests of the TabFM model.

Plan step 8 (``plans/plan-2026-12-09T083124-23afd826``). TINY ONLY: nothing here builds the
``v1_0_0`` variant (1.6 B parameters); the one test that constructs it never builds it.

Covers: construction validation and the explicit sub-layer names, the variant table and
``from_variant`` / ``create_tabfm`` (``pretrained=True`` raises before anything is built),
forward shapes for both tasks and ``include_top=False``, the explicit ``build`` creating
the full variable set, ``get_config`` and ``.keras`` round trips, independent initializer
draws per site, gradients reaching every trainable weight, and the behavioural invariants
at model level (test-row isolation, padded-column invariance, per-element independence,
``train_size = 0``) plus ``jit_compile=True`` predict at several ``(T, H)`` sizes.

Numbers of the XLA and per-element tolerances were MEASURED on CPU only (TF32 off through
the directory's ``conftest.py``); see the constants below.
"""

import inspect
import json
import re

import keras
import numpy as np
import pytest

from dl_techniques.layers.tabular.tabfm_attention_block import TabFMAttentionBlock
from dl_techniques.models.tabular.tabfm import TabFM as ExportedTabFM
from dl_techniques.models.tabular.tabfm import create_tabfm as exported_create_tabfm
from dl_techniques.models.tabular.tabfm.model import INPUT_KEYS, TabFM, create_tabfm
from dl_techniques.models.tabular.tabfm.official_weights import tabfm_weight_map
from tests.test_layers.test_tabular import tabfm_numpy_reference as ref
from tests.test_models.gradient_flow_oracle import (
    assert_gradients_reach_every_trainable_weight,
    stop_all_gradients,
)
from tests.test_models.smoke_contract_oracle import broken_forward
from tests.test_models.test_tabfm.test_weight_map import (
    INPUT_SHAPES,
    TASKS,
    draw_case,
    keras_inputs,
    loaded_model,
    reference_config,
    run,
    tiny_model,
)

# Largest |compiled - eager| of the tiny model over 4 (T, H) sizes and both tasks, measured
# on CPU on clean inputs: 9.78e-06 (classification, 13 x 7); this is 5x that, in the float32
# reassociation range, and far below any wrong gather or mask (outputs move by 1e-1).
JIT_ATOL = 5e-5
# Largest |batched - run alone| per batch element, measured on CPU: 1.4e-06; 7x that.
ALONE_ATOL = 1e-5
#: ``.keras`` round trip bar of the plan (weights are stored exactly, so this is slack).
ROUND_TRIP_ATOL = 1e-6

BATCH, ROWS, WIDTH = 3, 11, 7


def _case(task, seed=0, **grid):
    """``(Keras inputs, reference inputs)`` of one clean case at the tiny configuration."""
    config = ref.tiny_config(task)
    _, raw, inputs = draw_case(config, seed, **grid)
    return inputs, raw


# ---------------------------------------------------------------------


class TestConstruction:
    """Validation, registration, explicit sub-layer names."""

    @pytest.mark.parametrize("kwargs, message", [
        (dict(embed_dim=0), "embed_dim must be a positive integer"),
        (dict(embed_dim=-8), "embed_dim must be a positive integer"),
        (dict(embed_dim=2.5), "embed_dim must be a positive integer"),
        (dict(embed_dim=True), "embed_dim must be a positive integer"),
        (dict(col_num_blocks=0), "col_num_blocks must be a positive integer"),
        (dict(col_nhead=0), "col_nhead must be a positive integer"),
        (dict(col_num_inds=0), "col_num_inds must be a positive integer"),
        (dict(row_num_blocks=0), "row_num_blocks must be a positive integer"),
        (dict(row_nhead=0), "row_nhead must be a positive integer"),
        (dict(row_num_cls=0), "row_num_cls must be a positive integer"),
        (dict(icl_num_blocks=0), "icl_num_blocks must be a positive integer"),
        (dict(icl_nhead=0), "icl_nhead must be a positive integer"),
        (dict(ff_factor=0), "ff_factor must be a positive integer"),
        (dict(num_freq=0), "num_freq must be a positive integer"),
        (dict(feature_group_size=0), "feature_group_size must be a positive integer"),
        (dict(max_classes=0), "max_classes must be a positive integer"),
        (dict(max_classes=1), "max_classes must be at least 2"),
        (dict(decoder_hidden=0), "decoder_hidden must be a positive integer"),
        (dict(decoder_hidden=-4), "decoder_hidden must be a positive integer"),
        (dict(task="segmentation"), "task must be one of"),
        (dict(task="Classification"), "task must be one of"),
        (dict(row_rope_base=0.0), "row_rope_base must be positive"),
        (dict(norm_epsilon=0.0), "norm_epsilon must be positive"),
        (dict(col_nhead=3), r"embed_dim \(8\) must be divisible by col_nhead \(3\)"),
        (dict(row_nhead=3), r"embed_dim \(8\) must be divisible by row_nhead \(3\)"),
        (dict(icl_nhead=3), re.escape("embed_dim * row_num_cls (16) must be divisible by icl_nhead (3)")),
        (dict(row_nhead=8), "even head width"),
    ])
    def test_construction_validation(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            TabFM.from_variant("tiny", **kwargs)

    def test_include_top_must_be_a_bool(self):
        for bad in (1, 0, None, "no"):
            with pytest.raises(TypeError, match="include_top must be a bool"):
                TabFM.from_variant("tiny", include_top=bad)

    def test_an_unknown_keyword_is_refused(self):
        with pytest.raises(ValueError, match="Unrecognized keyword arguments"):
            TabFM.from_variant("tiny", not_an_argument=1)

    def test_registered_name(self):
        assert keras.saving.get_registered_name(TabFM) == "dl_techniques.models.tabfm.model>TabFM"

    def test_the_package_binds_the_public_names(self):
        assert ExportedTabFM is TabFM
        assert exported_create_tabfm is create_tabfm
        import dl_techniques.models.tabular.tabfm as package
        assert package.__all__ == [
            "TabFM", "create_tabfm", "tabfm_weight_map", "load_tabfm_state_dict",
            "load_tabfm_safetensors"]
        from dl_techniques.models.tabular.tabfm import official_weights
        for name in package.__all__[2:]:
            assert getattr(package, name) is getattr(official_weights, name)

    @pytest.mark.parametrize("task", TASKS)
    def test_every_sublayer_has_the_explicit_name_of_its_weight_path(self, task):
        model = TabFM.from_variant("tiny", task=task)
        names = {
            "cell_embedder": model.cell_embedder, "col_embedder": model.col_embedder,
            "cls_tokens": model.cls_tokens, "row_interactor": model.row_interactor,
            "col_embedder_2": model.col_embedder_2, "row_interactor_2": model.row_interactor_2,
            "icl_y_encoder": model.icl_y_encoder, "icl_ln": model.icl_ln,
            "icl_decoder": model.icl_decoder,
        }
        for name, layer in names.items():
            assert layer.name == name
        assert [layer.name for layer in model.layers] == [
            "cell_embedder", "col_embedder", "cls_tokens", "row_interactor", "col_embedder_2",
            "row_interactor_2", "icl_y_encoder", "icl_block_0", "icl_block_1", "icl_ln", "icl_decoder"]
        assert model.row_interactor.output_full is True
        assert model.row_interactor_2.output_full is False
        assert model.name == "tabfm"

    def test_the_icl_blocks_are_a_flat_list_of_attention_blocks(self):
        model = TabFM.from_variant("tiny", icl_num_blocks=3)
        assert len(model.icl_blocks) == 3
        assert all(isinstance(block, TabFMAttentionBlock) for block in model.icl_blocks)
        assert [block.name for block in model.icl_blocks] == ["icl_block_0", "icl_block_1", "icl_block_2"]
        assert all(block.dim == model.icl_dim == 16 for block in model.icl_blocks)

    def test_the_label_encoder_follows_the_task(self):
        assert isinstance(TabFM.from_variant("tiny", task="classification").icl_y_encoder, keras.layers.Dense)
        regression = TabFM.from_variant("tiny", task="regression").icl_y_encoder
        assert not isinstance(regression, keras.layers.Dense)
        assert (regression.fc1.name, regression.fc2.name) == ("fc1", "fc2")

    def test_include_top_false_has_no_decoder(self):
        model = TabFM.from_variant("tiny", include_top=False)
        assert model.icl_decoder is None
        assert "icl_decoder" not in [layer.name for layer in model.layers]

    def test_the_decoder_width_defaults_to_twice_the_icl_width_and_is_stored_resolved(self):
        model = TabFM.from_variant("tiny")
        assert model.icl_dim == 16 and model.decoder_hidden == 32
        assert model.get_config()["decoder_hidden"] == 32
        model.build(INPUT_SHAPES)
        assert tuple(model.icl_decoder.fc1.kernel.shape) == (16, 32)
        wide = tiny_model("regression", decoder_hidden=24)
        assert tuple(wide.icl_decoder.fc1.kernel.shape) == (16, 24)
        assert tuple(wide.icl_y_encoder.fc1.kernel.shape) == (1, 24)
        assert tuple(wide.icl_y_encoder.fc2.kernel.shape) == (24, 16)


# ---------------------------------------------------------------------


class TestVariants:
    """``MODEL_VARIANTS``, ``from_variant`` and ``create_tabfm``."""

    def test_the_variant_names(self):
        assert sorted(TabFM.MODEL_VARIANTS) == ["tiny", "v1_0_0"]

    def test_every_preset_has_a_description(self):
        for name, preset in TabFM.MODEL_VARIANTS.items():
            assert isinstance(preset.get("description"), str) and preset["description"], name

    def test_the_presets_are_the_documented_sizes(self):
        tiny, released = TabFM.MODEL_VARIANTS["tiny"], TabFM.MODEL_VARIANTS["v1_0_0"]
        assert (tiny["embed_dim"], tiny["col_num_blocks"], tiny["col_nhead"], tiny["col_num_inds"]) == (8, 2, 2, 4)
        assert (tiny["row_num_blocks"], tiny["row_nhead"], tiny["row_num_cls"]) == (2, 2, 2)
        assert (tiny["icl_num_blocks"], tiny["icl_nhead"], tiny["ff_factor"]) == (2, 2, 4)
        assert (tiny["num_freq"], tiny["feature_group_size"], tiny["max_classes"]) == (4, 3, 10)
        assert (released["embed_dim"], released["col_num_blocks"], released["col_nhead"],
                released["col_num_inds"]) == (256, 3, 4, 256)
        assert (released["row_num_blocks"], released["row_nhead"], released["row_num_cls"]) == (3, 8, 8)
        assert (released["icl_num_blocks"], released["icl_nhead"], released["ff_factor"]) == (24, 8, 4)
        assert (released["num_freq"], released["feature_group_size"], released["max_classes"]) == (32, 3, 10)

    @pytest.mark.parametrize("variant", sorted(TabFM.MODEL_VARIANTS))
    @pytest.mark.parametrize("task", TASKS)
    def test_from_variant_constructs_and_applies_the_preset(self, variant, task):
        """Construction only: a layer builds no variable until ``build``, so v1_0_0 allocates nothing."""
        model = TabFM.from_variant(variant, task=task)
        preset = TabFM.MODEL_VARIANTS[variant]
        for key, value in preset.items():
            if key != "description":
                assert getattr(model, key) == value, key
        assert model.task == task
        assert not hasattr(model, "description")
        assert not model.built
        assert model.weights == []

    def test_overrides_win_over_the_preset(self):
        model = TabFM.from_variant("tiny", embed_dim=16, col_nhead=4, icl_num_blocks=3, ff_factor=2,
                                   include_top=False)
        assert (model.embed_dim, model.col_nhead, model.icl_num_blocks, model.ff_factor) == (16, 4, 3, 2)
        assert model.include_top is False
        model.build(INPUT_SHAPES)
        assert tuple(model.cell_embedder.in_linear.kernel.shape) == (8, 16)
        assert len(model.icl_blocks) == 3

    def test_an_override_does_not_poison_the_shared_table(self):
        before = json.dumps(TabFM.MODEL_VARIANTS, sort_keys=True)
        TabFM.from_variant("tiny", embed_dim=16, col_nhead=4)
        assert json.dumps(TabFM.MODEL_VARIANTS, sort_keys=True) == before
        assert TabFM.from_variant("tiny").embed_dim == 8

    def test_an_unknown_variant_raises(self):
        with pytest.raises(ValueError, match="Unknown variant 'huge'"):
            TabFM.from_variant("huge")
        with pytest.raises(ValueError, match="Unknown variant"):
            create_tabfm("huge")

    def test_create_tabfm_builds_the_named_variant_and_forwards_overrides(self):
        model = create_tabfm("tiny", task="regression", include_top=False, name="mine")
        assert isinstance(model, TabFM)
        assert (model.task, model.include_top, model.name) == ("regression", False, "mine")

    def test_the_default_variant_is_the_released_size(self):
        parameters = inspect.signature(create_tabfm).parameters
        assert parameters["variant"].default == "v1_0_0"
        assert parameters["task"].default == "classification"
        assert parameters["pretrained"].default is False

    def test_pretrained_true_raises_before_anything_is_built(self, monkeypatch):
        """``NotImplementedError``, naming the loader, with no model constructed at all."""
        constructed = []
        original = TabFM.__init__

        def spy(self, *args, **kwargs):
            constructed.append(kwargs)
            original(self, *args, **kwargs)

        monkeypatch.setattr(TabFM, "__init__", spy)
        for variant in ("tiny", "v1_0_0"):
            with pytest.raises(NotImplementedError, match="load_tabfm_safetensors"):
                create_tabfm(variant, pretrained=True)
        assert constructed == []
        create_tabfm("tiny")  # the spy does see a real construction
        assert len(constructed) == 1

    def test_from_variant_is_the_chokepoint_for_the_pretrained_refusal(self, monkeypatch):
        """The refusal lives in ``from_variant``, so no entry point can return random weights."""
        constructed = []
        original = TabFM.__init__

        def spy(self, *args, **kwargs):
            constructed.append(kwargs)
            original(self, *args, **kwargs)

        monkeypatch.setattr(TabFM, "__init__", spy)
        for variant in ("tiny", "v1_0_0"):
            with pytest.raises(NotImplementedError, match="load_tabfm_safetensors"):
                TabFM.from_variant(variant, pretrained=True)
        assert constructed == []


# ---------------------------------------------------------------------


class TestForward:
    """Output shapes, the explicit build, the symbolic call."""

    @pytest.mark.parametrize("task, width", [("classification", 10), ("regression", 1)])
    def test_forward_shape_and_finiteness(self, task, width):
        model = tiny_model(task)
        inputs, _ = _case(task)
        out = run(model, inputs)
        assert out.shape == (BATCH, ROWS, width)
        assert np.isfinite(out).all()

    @pytest.mark.parametrize("task", TASKS)
    def test_include_top_false_returns_the_icl_representation(self, task):
        model = tiny_model(task, include_top=False)
        inputs, _ = _case(task)
        out = run(model, inputs)
        assert out.shape == (BATCH, ROWS, 16)
        assert np.isfinite(out).all()
        full = tiny_model(task)
        assert len(full.weights) - len(model.weights) == 4  # fc1 and fc2, kernel and bias

    def test_different_tables_give_different_outputs(self):
        """The model is not constant in its input."""
        model = loaded_model("classification")
        inputs, _ = _case("classification", seed=0)
        other, _ = _case("classification", seed=1)
        assert np.max(np.abs(run(model, inputs) - run(model, other))) > 1e-2

    def test_a_dict_with_missing_or_extra_keys_is_refused(self):
        model = tiny_model("classification")
        inputs, _ = _case("classification")
        for key in INPUT_KEYS:
            with pytest.raises(ValueError, match="TabFM takes a dict with the keys"):
                model.call({k: v for k, v in inputs.items() if k != key})
        with pytest.raises(ValueError, match="TabFM takes a dict with the keys"):
            model.call({**inputs, "extra": inputs["d"]})
        with pytest.raises(ValueError, match="TabFM takes a dict with the keys"):
            model.call(inputs["x"])

    @pytest.mark.parametrize("task", TASKS)
    def test_explicit_build_creates_the_full_variable_set(self, task):
        model = TabFM.from_variant("tiny", task=task)
        assert model.weights == []
        model.build(INPUT_SHAPES)
        assert model.built
        assert len(model.weights) == len(tabfm_weight_map(model))
        assert len(model.weights) > 300  # 323 / 328 at tiny; checked exactly by the map test
        explicit = [(w.path, tuple(w.shape)) for w in model.weights]

        by_call = TabFM.from_variant("tiny", task=task)
        inputs, _ = _case(task)
        run(by_call, inputs)  # Keras' own auto-build path
        assert [(w.path, tuple(w.shape)) for w in by_call.weights] == explicit

    def test_build_with_concrete_shapes_gives_the_same_variables(self):
        model = TabFM.from_variant("tiny")
        model.build({"x": (None, 11, 7), "y": (None, 11), "train_size": (None,),
                     "cat_mask": (None, 7), "d": (None,)})
        reference = tiny_model("classification")
        assert [w.path for w in model.weights] == [w.path for w in reference.weights]

    @pytest.mark.parametrize("task", TASKS)
    def test_the_weight_paths_are_the_explicit_names(self, task):
        model = tiny_model(task)
        expected = {
            "cell_embedder", "cls_tokens", "col_embedder", "col_embedder_2", "icl_block_0",
            "icl_block_1", "icl_decoder", "icl_ln", "icl_y_encoder", "row_interactor", "row_interactor_2"}
        assert {w.path.split("/")[0] for w in model.weights} == {"tabfm"}
        assert {w.path.split("/")[1] for w in model.weights} == expected
        paths = {w.path for w in model.weights}
        assert "tabfm/cls_tokens/register_tokens" in paths
        assert "tabfm/row_interactor/rope_freqs" in paths
        assert "tabfm/row_interactor_2/rope_freqs" in paths
        assert "tabfm/cell_embedder/fourier_frequencies" in paths
        assert "tabfm/cell_embedder/fourier_frequencies_cat" in paths
        assert "tabfm/icl_ln/scale" in paths
        assert "tabfm/icl_block_1/per_dim_scale" in paths
        assert "tabfm/col_embedder_2/out_w/kernel" in paths
        assert "tabfm/col_embedder/block_1/ind_vectors/register_tokens" in paths

    @pytest.mark.parametrize("task", TASKS)
    def test_a_functional_graph_with_unknown_sizes_builds_and_runs(self, task):
        """The symbolic call (``None`` extents everywhere) and a run at two sizes."""
        model = TabFM.from_variant("tiny", task=task)
        inputs = {
            "x": keras.Input((None, None), name="x"), "y": keras.Input((None,), name="y"),
            "train_size": keras.Input((), dtype="int32", name="train_size"),
            "cat_mask": keras.Input((None,), dtype="bool", name="cat_mask"),
            "d": keras.Input((), dtype="int32", name="d"),
        }
        graph = keras.Model(inputs, model(inputs))
        assert graph.output_shape[-1] == (10 if task == "classification" else 1)
        for rows, width in ((6, 5), (11, 9)):
            data, _ = _case(task, rows=rows, width=width)
            out = keras.ops.convert_to_numpy(graph(data))
            assert out.shape[:2] == (BATCH, rows) and np.isfinite(out).all()


# ---------------------------------------------------------------------


class TestSerialization:
    """``get_config`` and ``.keras`` round trips."""

    def test_every_constructor_argument_is_in_the_config(self):
        config = tiny_model("classification").get_config()
        arguments = set(inspect.signature(TabFM.__init__).parameters) - {"self", "kwargs"}
        assert arguments <= set(config)

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("initializer", [
        "glorot_uniform",
        keras.initializers.HeNormal(),
        keras.initializers.RandomNormal(stddev=0.02, seed=3),
        {"class_name": "GlorotNormal", "config": {"seed": None}},
    ], ids=["name", "seedless-instance", "seeded-instance", "dict"])
    def test_get_config_round_trip_including_initializers(self, task, initializer):
        model = TabFM.from_variant(
            "tiny", task=task, kernel_initializer=initializer, bias_initializer="ones",
            decoder_hidden=24, include_top=False, norm_epsilon=1e-5, row_rope_base=10000.0)
        config = model.get_config()
        json.dumps(config)  # JSON-safe: no live initializer object
        assert isinstance(config["kernel_initializer"], (str, dict))
        clone = TabFM.from_config(config)
        assert clone.get_config() == config
        assert (clone.task, clone.include_top, clone.decoder_hidden) == (task, False, 24)
        assert (clone.norm_epsilon, clone.row_rope_base) == (1e-5, 10000.0)
        assert clone.bias_initializer == "ones"

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("include_top", [True, False])
    def test_keras_save_load_round_trip(self, task, include_top, tmp_path):
        model = loaded_model(task, seed=2, include_top=include_top)
        inputs, _ = _case(task, seed=4)
        before = run(model, inputs)
        path = str(tmp_path / "tabfm.keras")
        model.save(path)
        restored = keras.models.load_model(path)

        assert isinstance(restored, TabFM)
        assert restored.get_config() == model.get_config()
        np.testing.assert_allclose(run(restored, inputs), before, atol=ROUND_TRIP_ATOL, rtol=0)
        # Not vacuous: every variable (the non-trainable Fourier banks and rotary frequencies
        # included) holds the saved value, and the saved values are not the initial draw.
        assert [w.path for w in restored.weights] == [w.path for w in model.weights]
        fresh = tiny_model(task, include_top=include_top)
        for saved, loaded, initial in zip(model.weights, restored.weights, fresh.weights):
            np.testing.assert_array_equal(
                keras.ops.convert_to_numpy(loaded), keras.ops.convert_to_numpy(saved), err_msg=saved.path)
        moved = [w.path for w, f in zip(model.weights, fresh.weights)
                 if not np.array_equal(keras.ops.convert_to_numpy(w), keras.ops.convert_to_numpy(f))]
        assert len(moved) > 0.9 * len(model.weights)

    def test_the_initializer_is_resolved_per_site_so_no_draw_is_replayed(self):
        """A seedless initializer given to the model draws independently at every same-shape site."""
        for initializer in ("glorot_uniform", keras.initializers.GlorotUniform()):
            model = tiny_model("classification", kernel_initializer=initializer)

            def kernel(layer):
                return keras.ops.convert_to_numpy(layer.kernel)

            first = model.icl_blocks[0]
            sites = [
                kernel(first.q_proj), kernel(first.k_proj), kernel(first.v_proj),
                kernel(first.out_proj), kernel(model.icl_blocks[1].q_proj),
                kernel(model.col_embedder.blocks[0].mab1.q_proj),
                kernel(model.col_embedder.blocks[1].mab1.q_proj),
                kernel(model.col_embedder_2.blocks[0].mab1.q_proj),
                kernel(model.row_interactor.blocks[0].q_proj),
                kernel(model.row_interactor_2.blocks[0].q_proj),
                kernel(model.cell_embedder.in_linear), kernel(model.cell_embedder.in_linear_cat),
            ]
            for shape, expected_sites in (((8, 8), 7), ((16, 16), 5)):
                same_shape = [s for s in sites if s.shape == shape]
                assert len(same_shape) == expected_sites
                for i in range(len(same_shape)):
                    for j in range(i + 1, len(same_shape)):
                        assert not np.array_equal(same_shape[i], same_shape[j]), (shape, i, j)

    def test_a_seeded_initializer_replays_by_contract(self):
        """The one documented exception: an explicit seed gives every same-shape kernel the same draw."""
        model = tiny_model("classification", kernel_initializer=keras.initializers.GlorotUniform(seed=7))
        a = keras.ops.convert_to_numpy(model.icl_blocks[0].q_proj.kernel)
        b = keras.ops.convert_to_numpy(model.icl_blocks[1].q_proj.kernel)
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------


class TestGradients:
    """Every trainable weight lies on the backward graph."""

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("include_top", [True, False])
    def test_gradients_reach_every_trainable_weight(self, task, include_top):
        model = tiny_model(task, include_top=include_top)
        inputs, _ = _case(task)
        report = assert_gradients_reach_every_trainable_weight(model, inputs)
        assert len(report) == len(model.trainable_weights) > 150
        # the non-trainable banks and rotary frequencies are not in the report
        assert not any("fourier_frequencies" in path or "rope_freqs" in path for path in report)

    def test_the_gradient_assertion_can_fail(self):
        """RED proof of the instrument at this model: a detached forward is reported."""
        model = tiny_model("classification")
        inputs, _ = _case("classification")
        with broken_forward(model, stop_all_gradients):
            with pytest.raises(AssertionError, match="received NO gradient"):
                assert_gradients_reach_every_trainable_weight(model, inputs)


# ---------------------------------------------------------------------


def _changed(a, b):
    """Elementwise ``a != b`` over the last axis, per ``(batch, row)``."""
    return np.any(a != b, axis=-1)


class TestInvariants:
    """Behavioural invariants at model level, at ``atol = 0`` on CPU where the claim is exact."""

    @pytest.fixture(scope="class", params=TASKS)
    def setup(self, request):
        task = request.param
        model = loaded_model(task, seed=3)
        inputs, _ = _case(task, seed=5)
        return model, inputs, run(model, inputs)

    def test_a_test_row_does_not_change_any_other_rows_output(self, setup):
        model, inputs, base = setup
        train = inputs["train_size"]
        for b in range(BATCH):
            row = int(train[b])  # the first test row of batch element b
            assert row < ROWS
            perturbed = {k: v.copy() for k, v in inputs.items()}
            perturbed["x"][b, row] += 5.0
            out = run(model, perturbed)
            mask = np.ones(base.shape[:2], dtype=bool)
            mask[b, row] = False
            np.testing.assert_array_equal(out[mask], base[mask])
            assert np.max(np.abs(out[b, row] - base[b, row])) > 1e-3  # the row itself moved (liveness)

    def test_all_test_rows_together_leave_every_train_row_unchanged(self, setup):
        model, inputs, base = setup
        perturbed = {k: v.copy() for k, v in inputs.items()}
        for b in range(BATCH):
            perturbed["x"][b, int(inputs["train_size"][b]):] = 3.0
        out = run(model, perturbed)
        for b in range(BATCH):
            n = int(inputs["train_size"][b])
            np.testing.assert_array_equal(out[b, :n], base[b, :n])

    def test_test_row_labels_never_reach_the_output(self, setup):
        model, inputs, base = setup
        perturbed = {k: v.copy() for k, v in inputs.items()}
        for b in range(BATCH):
            perturbed["y"][b, int(inputs["train_size"][b]):] = 3.0
        np.testing.assert_array_equal(run(model, perturbed), base)

    def test_a_train_row_changes_the_test_rows_outputs(self, setup):
        """Liveness of the context: the test rows read the train rows."""
        model, inputs, base = setup
        perturbed = {k: v.copy() for k, v in inputs.items()}
        perturbed["x"][0, 1] += 2.0
        out = run(model, perturbed)
        n = int(inputs["train_size"][0])
        assert np.max(np.abs(out[0, n:] - base[0, n:])) > 1e-3
        np.testing.assert_array_equal(out[1:], base[1:])  # other batch elements untouched

    def test_a_train_label_changes_the_test_rows_outputs(self, setup):
        model, inputs, base = setup
        perturbed = {k: v.copy() for k, v in inputs.items()}
        perturbed["y"][0, 0] = (perturbed["y"][0, 0] + 1) % 10 if model.task == "classification" \
            else perturbed["y"][0, 0] + 3.0
        out = run(model, perturbed)
        n = int(inputs["train_size"][0])
        assert np.max(np.abs(out[0, n:] - base[0, n:])) > 1e-4

    @pytest.mark.parametrize("fill", [1234.5, np.nan, np.inf, -np.inf], ids=["large", "nan", "inf", "-inf"])
    def test_padded_columns_never_change_the_output(self, setup, fill):
        """Columns ``>= d`` (and their ``cat_mask``) are invisible, bit for bit."""
        model, inputs, base = setup
        perturbed = {k: v.copy() for k, v in inputs.items()}
        assert (inputs["d"] < WIDTH).any()
        for b in range(BATCH):
            start = int(inputs["d"][b])
            perturbed["x"][b, :, start:] = fill
            perturbed["cat_mask"][b, start:] = ~perturbed["cat_mask"][b, start:]
        np.testing.assert_array_equal(run(model, perturbed), base)

    def test_a_feature_column_below_d_is_read(self, setup):
        model, inputs, base = setup
        perturbed = {k: v.copy() for k, v in inputs.items()}
        perturbed["x"][:, :, 0] += 2.0  # column 0 is active for every batch element here
        assert (inputs["d"] >= 1).all()
        assert np.max(np.abs(run(model, perturbed) - base)) > 1e-3

    def test_the_batch_elements_are_independent_with_their_own_train_size_and_d(self, setup):
        model, inputs, base = setup
        assert len(set(inputs["train_size"].tolist())) > 1 and len(set(inputs["d"].tolist())) > 1
        for b in range(BATCH):
            alone = {k: v[b:b + 1] for k, v in inputs.items()}
            np.testing.assert_allclose(run(model, alone)[0], base[b], atol=ALONE_ATOL, rtol=0)

    def test_the_batch_order_does_not_matter(self, setup):
        model, inputs, base = setup
        order = [2, 0, 1]
        out = run(model, {k: v[order] for k, v in inputs.items()})
        np.testing.assert_allclose(out, base[order], atol=ALONE_ATOL, rtol=0)

    def test_d_zero_gives_a_finite_output_independent_of_every_cell(self, setup):
        model, inputs, base = setup
        zero = {k: v.copy() for k, v in inputs.items()}
        zero["d"][1] = 0
        out = run(model, zero)
        assert np.isfinite(out).all()
        scrambled = {k: v.copy() for k, v in zero.items()}
        scrambled["x"][1] = np.random.default_rng(0).standard_normal(scrambled["x"][1].shape)
        np.testing.assert_array_equal(run(model, scrambled)[1], out[1])
        np.testing.assert_array_equal(out[[0, 2]], base[[0, 2]])

    def test_train_size_zero_is_finite_and_isolated_to_its_element(self, setup):
        """The documented exception: upstream behaviour at ``train_size = 0`` is not pinned,
        this port returns finite values (the attention helper rescues an all-masked row) and
        the other batch elements are unaffected."""
        model, inputs, base = setup
        zero = {k: v.copy() for k, v in inputs.items()}
        zero["train_size"][1] = 0
        out = run(model, zero)
        assert np.isfinite(out).all()
        np.testing.assert_array_equal(out[[0, 2]], base[[0, 2]])

    def test_a_nan_cell_is_the_minus_100_sentinel(self, setup):
        model, inputs, _ = setup
        with_nan = {k: v.copy() for k, v in inputs.items()}
        with_nan["x"][0, 2, 1] = np.nan
        explicit = {k: v.copy() for k, v in with_nan.items()}
        explicit["x"][0, 2, 1] = -100.0
        np.testing.assert_array_equal(run(model, with_nan), run(model, explicit))


# ---------------------------------------------------------------------


class TestCompiled:
    """``jit_compile=True`` predict across several ``(T, H)`` sizes in one process (the XLA retrace)."""

    @pytest.mark.parametrize("task", TASKS)
    def test_jit_predict_matches_eager_at_several_sizes(self, task):
        model = loaded_model(task, seed=6)
        model.compile(jit_compile=True)
        config = reference_config(model)
        rng = np.random.default_rng(11)
        for rows, width in ((6, 5), (11, 9), (6, 5), (13, 7)):
            raw = ref.make_inputs(
                config, rng, batch=BATCH, rows=rows, width=width,
                train_size=np.array([rows, 2, 1]), d=np.array([0, width, 3]))
            raw["x"] = np.where(np.isnan(raw["x"]), 0.25, raw["x"])
            data = keras_inputs(raw)
            compiled = model.predict(data, batch_size=BATCH, verbose=0)
            eager = run(model, data)
            assert compiled.shape == eager.shape == (BATCH, rows, 10 if task == "classification" else 1)
            assert np.isfinite(compiled).all()
            np.testing.assert_allclose(compiled, eager, atol=JIT_ATOL, rtol=0)
            assert np.max(np.abs(eager)) > 0.05  # the bar means something at this output scale
