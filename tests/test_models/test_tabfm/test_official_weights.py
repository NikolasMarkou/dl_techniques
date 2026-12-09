"""The strict TabFM checkpoint loader, and the full-width structural census.

Plan step 9 (``plans/plan-2026-12-09T083124-23afd826``, decisions D-017 to D-019). Mirrors
``tests/test_models/test_dino/test_the_official_dinov2_weights_load_strictly.py``.

Three groups, none needing a downloaded file (the official weights are non-commercial, are
never downloaded by this repository and are never in a test):

* **The loader** (tiny model, synthetic tensors from ``tabfm_numpy_reference``): every
  variable, the four non-trainable ones included, holds its official value in Keras layout;
  a missing, a left-over, a mis-shaped, a doubly-filled tensor, an unfilled variable, an
  ``include_top=False`` model and an unbuilt model each raise ``ValueError`` and leave every
  variable unchanged; a float16 / float64 tensor converts to the variable's dtype.
* **The file path** (``load_tabfm_safetensors``): a missing file, a directory and a missing
  ``safetensors`` package raise before anything is assigned; the header is checked BEFORE any
  tensor is read, and the tensors are read one at a time.
* **The structural census** (``v1_0_0`` with ``icl_num_blocks=1``, about 95 M / 103 M
  parameters, built once per task): the weight map equals ``param_shapes`` of the same
  configuration, the parameter count plus 23 further ICL blocks equals the published
  1,639,444,522 / 1,647,783,213 elements, and the 224 non-trainable elements are the two
  Fourier banks plus the two rotary frequency vectors. The 24-block model (6.6 GB) is never
  allocated.
"""

import gc
import sys

import keras
import numpy as np
import pytest
from safetensors.numpy import save_file

from dl_techniques.models.tabular.tabfm import official_weights as ow
from dl_techniques.models.tabular.tabfm.model import TabFM
from dl_techniques.utils.logger import logger
from dl_techniques.models.tabular.tabfm.official_weights import (
    load_tabfm_safetensors,
    load_tabfm_state_dict,
    tabfm_weight_map,
)
from tests.test_layers.test_tabular import tabfm_numpy_reference as ref
from tests.test_models.test_tabfm.test_weight_map import (
    INPUT_SHAPES,
    TASKS,
    reference_config,
    tiny_model,
)

#: Elements of the two published checkpoints (the headers of the official files).
PUBLISHED_ELEMENTS = {"classification": 1_639_444_522, "regression": 1_647_783_213}


def synthetic(model: TabFM, seed: int = 0, dtype=np.float32):
    """A random official state dict of the model's configuration, as ``dtype`` arrays."""
    rng = np.random.default_rng(seed)
    state = ref.random_state_dict(reference_config(model), rng)
    if not model.include_top:
        state = {k: v for k, v in state.items() if not k.startswith("icl_predictor.decoder.")}
    return {k: v.astype(dtype) for k, v in state.items()}


def snapshot(model):
    """A copy of every variable's value, in the order of ``model.weights``."""
    return [keras.ops.convert_to_numpy(w).copy() for w in model.weights]


def assert_unchanged(model, before):
    for variable, value in zip(model.weights, before):
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(variable), value, variable.path)


# ---------------------------------------------------------------------
# The loader
# ---------------------------------------------------------------------


class TestLoadStateDict:

    @pytest.mark.parametrize("task", TASKS)
    def test_every_variable_holds_its_official_value_in_keras_layout(self, task):
        model = tiny_model(task)
        state = synthetic(model)
        load_tabfm_state_dict(model, state)
        entries = tabfm_weight_map(model)
        assert len(entries) == len(model.weights) == len(state)
        for name, variable, transform in entries:
            np.testing.assert_array_equal(
                keras.ops.convert_to_numpy(variable), transform(state[name]), name)
        # a transposed kernel, a reshaped bank, an untouched buffer: spot checks by hand
        by_name = {name: variable for name, variable, _ in entries}
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(by_name["col_embedder.out_w.weight"]),
            state["col_embedder.out_w.weight"].T)
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(by_name["cls_tokens"]), state["cls_tokens"][None])
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(by_name["row_interactor_2.tf_row.rope.freqs"]),
            state["row_interactor_2.tf_row.rope.freqs"])
        assert not by_name["cell_embedder.fourier_frequencies"].trainable

    def test_a_second_load_replaces_the_first(self):
        model = tiny_model("classification")
        load_tabfm_state_dict(model, synthetic(model, seed=1))
        second = synthetic(model, seed=2)
        load_tabfm_state_dict(model, second)
        for name, variable, transform in tabfm_weight_map(model):
            np.testing.assert_array_equal(
                keras.ops.convert_to_numpy(variable), transform(second[name]), name)

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("edit,match", [
        ("missing", "missing"),
        ("unused", "unused"),
        ("wrong_shape", "shape mismatches"),
        ("not_transposed", "shape mismatches"),
        ("scalar", "shape mismatches"),
    ])
    def test_a_bad_tensor_dict_is_refused_and_assigns_nothing(self, task, edit, match):
        model = tiny_model(task)
        load_tabfm_state_dict(model, synthetic(model, seed=5))
        before = snapshot(model)
        state = synthetic(model, seed=6)
        if edit == "missing":
            del state["icl_predictor.tf_icl.blocks.1.linear2.bias"]
        elif edit == "unused":
            state["icl_predictor.tf_icl.blocks.2.linear2.bias"] = np.zeros(16, np.float32)
        elif edit == "wrong_shape":
            state["cls_tokens"] = np.zeros((3, 8), np.float32)
        elif edit == "not_transposed":  # [out, in] -> [in, out] is a different shape for a rectangular kernel
            key = "icl_predictor.tf_icl.blocks.0.linear1.weight"
            state[key] = np.ascontiguousarray(state[key].T)
        else:
            state["icl_predictor.ln.weight"] = np.float32(1.0)
        with pytest.raises(ValueError, match=match):
            load_tabfm_state_dict(model, state)
        assert_unchanged(model, before)

    def test_the_error_names_the_offending_tensor(self):
        model = tiny_model("classification")
        state = synthetic(model)
        del state["cls_tokens"]
        state["cls_token"] = np.zeros((2, 8), np.float32)
        with pytest.raises(ValueError) as excinfo:
            load_tabfm_state_dict(model, state)
        assert "cls_tokens" in str(excinfo.value) and "cls_token'" in str(excinfo.value)

    def test_a_variable_filled_twice_is_refused_and_assigns_nothing(self, monkeypatch):
        model = tiny_model("classification")
        before = snapshot(model)
        real = ow.tabfm_weight_map
        extra = ("an.extra.name", real(model)[0][1], real(model)[0][2])

        monkeypatch.setattr(ow, "tabfm_weight_map", lambda m: real(m) + [extra])
        state = synthetic(model)
        state["an.extra.name"] = state[real(model)[0][0]]
        with pytest.raises(ValueError, match=r"filled twice \[\['cell_embedder.fourier_frequencies', 'an.extra.name'\]\]"):
            load_tabfm_state_dict(model, state)
        assert_unchanged(model, before)

    def test_a_variable_no_entry_fills_is_refused_and_assigns_nothing(self, monkeypatch):
        model = tiny_model("classification")
        before = snapshot(model)
        real = ow.tabfm_weight_map
        monkeypatch.setattr(ow, "tabfm_weight_map", lambda m: real(m)[:-1])
        state = synthetic(model)
        del state[real(model)[-1][0]]
        with pytest.raises(ValueError, match=r"unfilled model variables \['[^']*decoder[^']*"):
            load_tabfm_state_dict(model, state)
        assert_unchanged(model, before)

    @pytest.mark.parametrize("task", TASKS)
    def test_a_model_without_the_decoder_is_refused(self, task):
        model = tiny_model(task, include_top=False)
        before = snapshot(model)
        with pytest.raises(ValueError, match="include_top"):
            load_tabfm_state_dict(model, synthetic(tiny_model(task)))
        # the headless state dict (no decoder tensors) is refused too: the checkpoint has them
        with pytest.raises(ValueError, match="include_top"):
            load_tabfm_state_dict(model, synthetic(model))
        assert_unchanged(model, before)

    def test_an_unbuilt_model_is_refused(self):
        model = TabFM.from_variant("tiny")
        with pytest.raises(ValueError, match="needs a built model"):
            load_tabfm_state_dict(model, {})

    @pytest.mark.parametrize("dtype", [np.float16, np.float64, np.float32])
    def test_the_values_convert_to_the_variables_dtype(self, dtype):
        model = tiny_model("classification")
        state = synthetic(model, dtype=dtype)
        load_tabfm_state_dict(model, state)
        for name, variable, transform in tabfm_weight_map(model):
            assert variable.dtype == "float32", name
            got = keras.ops.convert_to_numpy(variable)
            assert got.dtype == np.float32
            np.testing.assert_array_equal(got, transform(state[name]).astype(np.float32), name)


# ---------------------------------------------------------------------
# The file path
# ---------------------------------------------------------------------


class TestLoadSafetensors:

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("as_str", [False, True], ids=["Path", "str"])
    def test_a_file_loads_what_the_dict_loader_loads(self, task, tmp_path, as_str):
        model = tiny_model(task)
        state = synthetic(model, seed=3)
        path = tmp_path / "model.safetensors"
        save_file(state, str(path))
        load_tabfm_safetensors(model, str(path) if as_str else path)
        other = tiny_model(task)
        load_tabfm_state_dict(other, state)
        for a, b in zip(model.weights, other.weights):
            np.testing.assert_array_equal(
                keras.ops.convert_to_numpy(a), keras.ops.convert_to_numpy(b), a.path)

    def test_a_float16_file_loads_converting(self, tmp_path):
        model = tiny_model("regression")
        state = synthetic(model, dtype=np.float16)
        path = tmp_path / "half.safetensors"
        save_file(state, str(path))
        load_tabfm_safetensors(model, path)
        for name, variable, transform in tabfm_weight_map(model):
            np.testing.assert_array_equal(
                keras.ops.convert_to_numpy(variable), transform(state[name]).astype(np.float32), name)

    def test_a_missing_file_raises_file_not_found(self, tmp_path):
        model = tiny_model("classification")
        before = snapshot(model)
        with pytest.raises(FileNotFoundError, match="tabfm-1.0.0-pytorch"):
            load_tabfm_safetensors(model, tmp_path / "absent.safetensors")
        with pytest.raises(FileNotFoundError):
            load_tabfm_safetensors(model, tmp_path)  # a directory is not a checkpoint
        assert_unchanged(model, before)

    def test_a_missing_safetensors_package_raises_import_error(self, tmp_path, monkeypatch):
        model = tiny_model("classification")
        monkeypatch.setitem(sys.modules, "safetensors", None)
        with pytest.raises(ImportError, match="safetensors.*data"):
            load_tabfm_safetensors(model, tmp_path / "model.safetensors")

    @pytest.mark.parametrize("edit", ["missing", "unused", "wrong_shape"])
    def test_a_file_that_does_not_fit_assigns_nothing_and_reads_no_tensor(self, tmp_path, monkeypatch, edit):
        import safetensors

        model = tiny_model("classification")
        load_tabfm_state_dict(model, synthetic(model, seed=1))
        before = snapshot(model)
        state = synthetic(model, seed=2)
        if edit == "missing":
            del state["row_interactor.out_ln.weight"]
        elif edit == "unused":
            state["col_embedder.extra"] = np.zeros(3, np.float32)
        else:
            state["col_embedder.ln_w.weight"] = np.zeros(9, np.float32)
        path = tmp_path / "bad.safetensors"
        save_file(state, str(path))

        reads = []
        real_open = safetensors.safe_open

        class Spy:
            def __init__(self, handle):
                self.handle = handle

            def __enter__(self):
                self.handle.__enter__()
                return self

            def __exit__(self, *args):
                return self.handle.__exit__(*args)

            def keys(self):
                return self.handle.keys()

            def get_slice(self, name):
                return self.handle.get_slice(name)

            def get_tensor(self, name):
                reads.append(name)
                return self.handle.get_tensor(name)

        monkeypatch.setattr(safetensors, "safe_open", lambda *a, **k: Spy(real_open(*a, **k)))
        with pytest.raises(ValueError):
            load_tabfm_safetensors(model, path)
        assert reads == [], "a tensor was read although the header did not fit"
        assert_unchanged(model, before)

    def test_the_tensors_are_read_one_at_a_time_after_the_header_check(self, tmp_path, monkeypatch):
        import safetensors

        model = tiny_model("classification")
        state = synthetic(model)
        path = tmp_path / "model.safetensors"
        save_file(state, str(path))
        events = []
        real_open = safetensors.safe_open

        class Spy:
            def __init__(self, handle):
                self.handle = handle

            def __enter__(self):
                self.handle.__enter__()
                return self

            def __exit__(self, *args):
                return self.handle.__exit__(*args)

            def keys(self):
                return self.handle.keys()

            def get_slice(self, name):
                events.append("header")
                return self.handle.get_slice(name)

            def get_tensor(self, name):
                events.append(name)
                return self.handle.get_tensor(name)

        monkeypatch.setattr(safetensors, "safe_open", lambda *a, **k: Spy(real_open(*a, **k)))
        load_tabfm_safetensors(model, path)
        headers = [i for i, e in enumerate(events) if e == "header"]
        reads = [e for e in events if e != "header"]
        assert len(headers) == len(state) and headers == list(range(len(state)))
        assert sorted(reads) == sorted(state) and len(reads) == len(state)


# ---------------------------------------------------------------------
# The full-width structural census
# ---------------------------------------------------------------------


@pytest.fixture(scope="module", params=TASKS)
def census(request):
    """``(task, v1_0_0 model with one ICL block, its reference config)``, built once per task."""
    task = request.param
    model = TabFM.from_variant("v1_0_0", task=task, icl_num_blocks=1)
    model.build(INPUT_SHAPES)
    config = ref.v1_0_0_config(task)
    config["icl_num_blocks"] = 1
    yield task, model, config
    del model
    keras.backend.clear_session()
    gc.collect()


def _numel(variable) -> int:
    return int(np.prod(variable.shape, dtype=np.int64))


@pytest.mark.slow
class TestFullWidthCensus:
    """The released configuration with one ICL block: about 95 M / 103 M parameters, built in a few seconds."""

    def test_the_weight_map_equals_the_reference_names_and_shapes(self, census):
        task, model, config = census
        expected = ref.param_shapes(config)
        entries = tabfm_weight_map(model)
        names = [name for name, _, _ in entries]
        assert len(names) == len(set(names)) == len(expected)
        assert set(names) == set(expected)
        for name, variable, transform in entries:
            assert tuple(transform(np.broadcast_to(np.zeros((), np.float32), expected[name])).shape) == tuple(
                variable.shape), name
        assert {id(v) for _, v, _ in entries} == {id(w) for w in model.weights}

    def test_the_full_checkpoint_size_is_this_model_plus_23_icl_blocks(self, census):
        task, model, config = census
        one_block = sum(_numel(w) for w in model.icl_blocks[0].weights)
        assert one_block == 67_144_448, "per-ICL-block element count of the plan's arithmetic"
        total = model.count_params() + 23 * one_block
        assert total == PUBLISHED_ELEMENTS[task], (task, total)
        # the reference counts agree (and equal the published headers)
        full = dict(config, icl_num_blocks=24)
        tensors, elements, buffers = ref.count_params(ref.param_shapes(full))
        assert elements == PUBLISHED_ELEMENTS[task]
        assert tensors == {"classification": 913, "regression": 918}[task]
        assert buffers == 224
        # the printed numbers of the census (read by the plan's record)
        logger.info(f"census {task}: params(1 ICL block)={model.count_params()} "
                    f"one_icl_block={one_block} 24-block total={total}")

    def test_the_non_trainable_elements_are_the_two_banks_and_the_two_rotary_vectors(self, census):
        task, model, config = census
        non_trainable = sum(_numel(w) for w in model.non_trainable_weights)
        banks = _numel(model.cell_embedder.fourier_frequencies) + _numel(model.cell_embedder.fourier_frequencies_cat)
        rotary = _numel(model.row_interactor.rope_freqs) + _numel(model.row_interactor_2.rope_freqs)
        assert banks == 2 * model.feature_group_size * model.num_freq == 192
        assert rotary == 2 * (model.embed_dim // model.row_nhead // 2) == 32
        assert non_trainable == banks + rotary == 224
        assert len(model.non_trainable_weights) == 4
        assert sum(_numel(w) for w in model.trainable_weights) + non_trainable == model.count_params()

    def test_24_blocks_are_the_one_block_names_plus_23_copies_of_block_0(self, census):
        task, model, config = census
        one = ref.param_shapes(config)
        full = ref.param_shapes(dict(config, icl_num_blocks=24))
        prefix = "icl_predictor.tf_icl.blocks."
        block0 = {k[len(prefix) + 2:]: v for k, v in one.items() if k.startswith(prefix + "0.")}
        assert len(block0) == 21
        rest = {k: v for k, v in one.items() if not k.startswith(prefix)}
        assert {k: v for k, v in full.items() if not k.startswith(prefix)} == rest
        for index in range(24):
            copy = {k[len(prefix) + len(str(index)) + 1:]: v
                    for k, v in full.items() if k.startswith(f"{prefix}{index}.")}
            assert copy == block0, index
        assert len(full) == len(one) + 23 * 21
