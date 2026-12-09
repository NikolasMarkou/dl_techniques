"""Tests for ``TabFMCellEmbedder`` (``src/dl_techniques/layers/tabular/tabfm_cell_embedder.py``).

Plan step 7: the contract set (construction validation, ``get_config``, explicit
``build`` and the 7 / 10 variable counts, a ``.keras`` round trip on values with the
non-trainable Fourier banks restored, not re-initialised), parity against the
independent float64 NumPy transcription of the upstream forward
(``tabfm_numpy_reference.cell_embedder``) through ``cell_embedder_map`` for both tasks on
two input sets, the label and padding invariants, hand-computed checks of the per-slot
bias, the per-slot categorical selection and the sin-then-cos order, XLA at two
``(T, H)`` sizes, and the map's names and shapes against ``param_shapes``.

The two input sets differ in what reaches the float32 ``sin`` / ``cos``:

* the CLEAN set has finite, standardized cells (NaN cells are replaced by ``N(0, 1)``
  draws), so the Fourier arguments stay near ``|g * f| <= 10``;
* the SENTINEL set keeps the NaN cells, which the layer turns into ``-100`` (upstream
  ``nan_to_num``); the arguments reach about 300, where float32 ``sin`` / ``cos`` carry an
  absolute error near ``1e-5`` per cell. That is a property of the upstream computation,
  so the set has its OWN ``g`` (decisions.md D-014).

Parity runs on CPU in float32 with TF32 scoped off (the ``tf32_disabled`` fixture). The
tolerance numbers below were MEASURED on CPU only and carry that scope.
"""

import json
import os

import keras
import numpy as np
import pytest

from dl_techniques.layers.tabular.tabfm_cell_embedder import TabFMCellEmbedder
from dl_techniques.models.tabular.tabfm.official_weights import cell_embedder_map
from tests.test_layers.test_tabular import tabfm_numpy_reference as ref
from tests.test_layers.test_tabular.test_tabfm_blocks import NOISE_SEEDS, SEEDS, _randomized

# The float32 matmul would otherwise run in TF32 on an Ampere GPU. Measured CPU-only.
pytestmark = pytest.mark.usefixtures("tf32_disabled")

TASKS = ("classification", "regression")
PREFIX = "cell_embedder"

# g = max |reference(float32) - reference(float64)| on the very inputs the parity tests
# draw (``_draw``), max over seeds 0..11, measured on CPU by
# plans/plan-2026-12-09T083124-23afd826/scratch_step7/measure_g.py (output measure_g.txt;
# decisions.md D-017). The Keras layer runs float32 end to end, so its gap to the float64
# reference is the same kind of rounding noise. Bars: atol = 10 * g, rtol = 0; every mutant
# must move the output by at least 10 * atol.
G_CLEAN = {"classification": 7.621e-07, "regression": 8.069e-07}
G_SENTINEL = {"classification": 9.536e-06, "regression": 7.238e-06}

#: the grid every parity test draws: batch, rows, padded width; train rows and active
#: columns per batch element (d = 0 and d = H = 7 both occur; d = 1 wraps every slot onto
#: feature 0)
GRID = (4, 11, 7)
GRID_TRAIN = np.array([9, 6, 3, 1])
GRID_D = np.array([7, 4, 0, 1])

NUM_FREQ = int(ref.tiny_config()["num_freq"])
GROUP = int(ref.tiny_config()["feature_group_size"])
EMBED = int(ref.tiny_config()["embed_dim"])
CLASSES = int(ref.tiny_config()["max_classes"])


def _atol(task, sentinel):
    return 10 * (G_SENTINEL if sentinel else G_CLEAN)[task]


def _sd32(cfg, rng):
    """A tiny-config reference state dict rounded to float32 (what the layer loads)."""
    return {key: value.astype(np.float32) for key, value in ref.random_state_dict(cfg, rng).items()}


def _draw(seed, task, sentinel, grid=GRID, train=GRID_TRAIN, d=GRID_D):
    """Weights (float32 state dict) and dict inputs of one parity case."""
    cfg = ref.tiny_config(task)
    rng = np.random.default_rng(seed)
    sd32 = _sd32(cfg, rng)
    batch, rows, width = grid
    raw = ref.make_inputs(cfg, rng, batch=batch, rows=rows, width=width, train_size=train, d=d)
    x = raw["x"].astype(np.float32)
    if not sentinel:
        x = np.where(np.isnan(x), rng.standard_normal(x.shape).astype(np.float32), x)
    inputs = dict(
        x=x, y=raw["y"].astype(np.float32), train_size=raw["train_size"].astype(np.int32),
        cat_mask=raw["cat_mask"].astype(bool), d=raw["d"].astype(np.int32))
    return sd32, inputs


def _layer(task, sd32=None, **kwargs):
    """A built layer at the tiny width; its map is filled from ``sd32`` when given."""
    layer = TabFMCellEmbedder(EMBED, NUM_FREQ, GROUP, CLASSES, task, **kwargs)
    layer.build((None, None, None))
    if sd32 is not None:
        for name, variable, transform in cell_embedder_map(layer, PREFIX):
            value = transform(sd32[name])
            assert tuple(value.shape) == tuple(variable.shape), name
            variable.assign(value)
    return layer


def _run(layer, inputs, **overrides):
    args = {**inputs, **overrides}
    return keras.ops.convert_to_numpy(
        layer(args["x"], args["y"], args["train_size"], args["cat_mask"], args["d"]))


def _ref(sd32, task, inputs, dtype=np.float64):
    """The float64 (or float32) reference on the same inputs, NaN replaced as the layer does."""
    x = np.nan_to_num(inputs["x"].astype(dtype), nan=ref.NAN_SENTINEL)
    return ref.cell_embedder(
        sd32, PREFIX, x, inputs["y"], inputs["train_size"], inputs["cat_mask"], inputs["d"],
        feature_group_size=GROUP, is_classifier=task == "classification", dtype=dtype)


def _functional(layer):
    """A functional model with the five dict inputs of the layer (symbolic ``None`` sizes)."""
    inputs = {
        "x": keras.Input((None, None), name="x"),
        "y": keras.Input((None,), name="y"),
        "train_size": keras.Input((), dtype="int32", name="train_size"),
        "cat_mask": keras.Input((None,), dtype="bool", name="cat_mask"),
        "d": keras.Input((), dtype="int32", name="d"),
    }
    out = layer(inputs["x"], inputs["y"], inputs["train_size"], inputs["cat_mask"], inputs["d"])
    return keras.Model(inputs, out)


# ---------------------------------------------------------------------


class TestTabFMCellEmbedder:
    """``TabFMCellEmbedder``: contract, serialization, parity, label and padding invariants."""

    # --- construction -------------------------------------------------

    @pytest.mark.parametrize("kwargs, message", [
        (dict(task="segmentation"), "task must be one of"),
        (dict(task="Classification"), "task must be one of"),
        (dict(embed_dim=0), "embed_dim must be a positive integer"),
        (dict(embed_dim=-8), "embed_dim must be a positive integer"),
        (dict(embed_dim=2.5), "embed_dim must be a positive integer"),
        (dict(embed_dim=True), "embed_dim must be a positive integer"),
        (dict(num_freq=0), "num_freq must be a positive integer"),
        (dict(group_size=0), "group_size must be a positive integer"),
        (dict(group_size=-1), "group_size must be a positive integer"),
        (dict(max_classes=1), "max_classes must be at least 2"),
        (dict(max_classes=0), "max_classes must be a positive integer"),
    ])
    def test_construction_validation(self, kwargs, message):
        arguments = dict(embed_dim=8, num_freq=4, group_size=3, max_classes=10, task="classification")
        arguments.update(kwargs)
        with pytest.raises(ValueError, match=message):
            TabFMCellEmbedder(**arguments)

    def test_build_rejects_a_wrong_rank(self):
        with pytest.raises(ValueError, match=r"rank-3 x \(B, T, H\)"):
            TabFMCellEmbedder(8, 4, 3, 10, "classification").build((None, 5, 7, 1))
        with pytest.raises(ValueError, match="rank-3"):
            TabFMCellEmbedder(8, 4, 3, 10, "regression").build((None, 5))

    def test_registered_name_and_sublayer_names(self):
        assert keras.saving.get_registered_name(TabFMCellEmbedder) == (
            "dl_techniques.layers.tabular.tabfm_cell_embedder>TabFMCellEmbedder")
        layer = TabFMCellEmbedder(8, 4, 3, 10, "regression")
        assert (layer.in_linear.name, layer.in_linear_cat.name, layer.y_embedder_lookup.name) == (
            "in_linear", "in_linear_cat", "y_embedder_lookup")
        assert isinstance(TabFMCellEmbedder(8, 4, 3, 10, "classification").y_embedder_lookup,
                          keras.layers.Embedding)

    # --- config -------------------------------------------------------

    @pytest.mark.parametrize("task", TASKS)
    def test_get_config_round_trip(self, task):
        layer = TabFMCellEmbedder(
            16, 6, 2, 12, task,
            kernel_initializer=keras.initializers.RandomNormal(stddev=0.02, seed=3),
            bias_initializer="ones", name="cells")
        config = layer.get_config()
        json.dumps(config)
        for key in ("embed_dim", "num_freq", "group_size", "max_classes", "task",
                    "kernel_initializer", "bias_initializer", "name"):
            assert key in config
        clone = TabFMCellEmbedder.from_config(config)
        assert clone.get_config() == config
        assert (clone.embed_dim, clone.num_freq, clone.group_size, clone.max_classes, clone.task) == (
            16, 6, 2, 12, task)

    # --- build --------------------------------------------------------

    @pytest.mark.parametrize("task, count", [("classification", 7), ("regression", 10)])
    def test_explicit_build_creates_the_expected_variables(self, task, count):
        layer = TabFMCellEmbedder(EMBED, NUM_FREQ, GROUP, CLASSES, task)
        assert not layer.weights
        layer.build((None, None, None))
        assert len(layer.weights) == count
        shapes = {w.path.split("/", 1)[1]: tuple(w.shape) for w in layer.weights}
        expected = {
            "fourier_frequencies": (GROUP, NUM_FREQ),
            "fourier_frequencies_cat": (GROUP, NUM_FREQ),
            "in_linear/kernel": (2 * NUM_FREQ, EMBED), "in_linear/bias": (EMBED,),
            "in_linear_cat/kernel": (2 * NUM_FREQ, EMBED), "in_linear_cat/bias": (EMBED,),
        }
        if task == "classification":
            expected["y_embedder_lookup/embeddings"] = (CLASSES, EMBED)
        else:
            expected.update({
                "y_embedder_lookup/fc1/kernel": (1, 6), "y_embedder_lookup/fc1/bias": (6,),
                "y_embedder_lookup/fc2/kernel": (6, EMBED), "y_embedder_lookup/fc2/bias": (EMBED,),
            })
        assert shapes == expected
        # the two banks are the only non-trainable variables (buffers upstream)
        assert sorted(w.path.split("/", 1)[1] for w in layer.non_trainable_weights) == [
            "fourier_frequencies", "fourier_frequencies_cat"]
        assert len(layer.trainable_weights) == count - 2

    @pytest.mark.parametrize("task, count", [("classification", 7), ("regression", 10)])
    def test_call_builds_the_same_variables_without_an_explicit_build(self, task, count):
        sd32, inputs = _draw(0, task, sentinel=False)
        layer = TabFMCellEmbedder(EMBED, NUM_FREQ, GROUP, CLASSES, task)
        _run(layer, inputs)
        assert len(layer.weights) == count

    def test_the_two_banks_and_the_two_linears_draw_independently(self):
        layer = _layer("classification")
        assert not np.array_equal(
            keras.ops.convert_to_numpy(layer.fourier_frequencies),
            keras.ops.convert_to_numpy(layer.fourier_frequencies_cat))
        assert not np.array_equal(
            keras.ops.convert_to_numpy(layer.in_linear.kernel),
            keras.ops.convert_to_numpy(layer.in_linear_cat.kernel))

    def test_compute_output_shape_appends_the_embedding_width(self):
        layer = TabFMCellEmbedder(EMBED, NUM_FREQ, GROUP, CLASSES, "classification")
        assert layer.compute_output_shape((None, 11, 7)) == (None, 11, 7, EMBED)

    # --- serialization ------------------------------------------------

    @pytest.mark.parametrize("task", TASKS)
    def test_keras_round_trip_restores_every_weight_value(self, task, tmp_path):
        layer = TabFMCellEmbedder(EMBED, NUM_FREQ, GROUP, CLASSES, task)
        model = _functional(layer)
        assert layer.weights
        _randomized(layer, 11)
        fresh = TabFMCellEmbedder(EMBED, NUM_FREQ, GROUP, CLASSES, task)
        fresh.build((None, None, None))
        sd32, inputs = _draw(3, task, sentinel=False)
        before = keras.ops.convert_to_numpy(model(inputs))
        path = os.path.join(tmp_path, "cell_embedder.keras")
        model.save(path)
        loaded = keras.models.load_model(path)
        after = keras.ops.convert_to_numpy(loaded(inputs))
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=0)
        restored = [x for x in loaded.layers if isinstance(x, TabFMCellEmbedder)][0]
        assert len(restored.weights) == len(layer.weights)
        for original, again in zip(layer.weights, restored.weights):
            np.testing.assert_array_equal(
                keras.ops.convert_to_numpy(original), keras.ops.convert_to_numpy(again))
        # the non-trainable banks were restored, not re-initialised: the saved values
        # differ from what a fresh build draws
        for name in ("fourier_frequencies", "fourier_frequencies_cat"):
            saved = keras.ops.convert_to_numpy(getattr(restored, name))
            assert not np.array_equal(saved, keras.ops.convert_to_numpy(getattr(fresh, name)))
            np.testing.assert_array_equal(saved, keras.ops.convert_to_numpy(getattr(layer, name)))

    # --- parity -------------------------------------------------------

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("seed", SEEDS)
    def test_matches_the_float64_reference_on_finite_standardized_inputs(self, task, seed):
        sd32, inputs = _draw(seed, task, sentinel=False)
        assert np.isfinite(inputs["x"]).all()
        actual = _run(_layer(task, sd32), inputs)
        expected = _ref(sd32, task, inputs)
        assert actual.shape == expected.shape == (*GRID, EMBED)
        np.testing.assert_allclose(actual, expected, atol=_atol(task, False), rtol=0)

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("seed", SEEDS)
    def test_matches_the_float64_reference_on_the_nan_sentinel_path(self, task, seed):
        sd32, inputs = _draw(seed, task, sentinel=True)
        assert np.isnan(inputs["x"]).any()
        actual = _run(_layer(task, sd32), inputs)
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, _ref(sd32, task, inputs), atol=_atol(task, True), rtol=0)

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("sentinel", [False, True])
    def test_the_pinned_g_still_bounds_the_float32_noise_floor(self, task, sentinel):
        """Re-measure the reference's float32-vs-float64 gap over 12 seeds (CPU); see D-017."""
        pinned = (G_SENTINEL if sentinel else G_CLEAN)[task]
        worst = 0.0
        for seed in NOISE_SEEDS:
            sd32, inputs = _draw(seed, task, sentinel)
            o32 = _ref(sd32, task, inputs, dtype=np.float32)
            assert o32.dtype == np.float32
            worst = max(worst, float(np.max(np.abs(o32.astype(np.float64) - _ref(sd32, task, inputs)))))
        assert pinned / 4 <= worst <= 2 * pinned, worst

    @pytest.mark.parametrize("task", TASKS)
    def test_a_nan_cell_is_the_minus_100_sentinel(self, task):
        sd32, inputs = _draw(0, task, sentinel=True)
        layer = _layer(task, sd32)
        explicit = np.where(np.isnan(inputs["x"]), np.float32(-100.0), inputs["x"])
        np.testing.assert_allclose(
            _run(layer, inputs), _run(layer, inputs, x=explicit), atol=0, rtol=0)
        zeroed = np.where(np.isnan(inputs["x"]), np.float32(0.0), inputs["x"])
        assert np.max(np.abs(_run(layer, inputs, x=zeroed) - _run(layer, inputs))) > 100 * _atol(task, True)

    @pytest.mark.parametrize("task", TASKS)
    def test_each_batch_element_equals_its_solo_run(self, task):
        sd32, inputs = _draw(2, task, sentinel=False)
        layer = _layer(task, sd32)
        together = _run(layer, inputs)
        for b in range(GRID[0]):
            solo = {key: value[b:b + 1] for key, value in inputs.items()}
            np.testing.assert_allclose(
                _run(layer, solo)[0], together[b], atol=_atol(task, False), rtol=0)

    # --- labels -------------------------------------------------------

    @staticmethod
    def _without_labels(layer):
        """Zero the label embedder: the same layer, minus the label embedding."""
        for variable in layer.y_embedder_lookup.weights:
            variable.assign(np.zeros(tuple(variable.shape), np.float32))

    @pytest.mark.parametrize("task", TASKS)
    def test_labels_are_added_to_the_train_rows_only(self, task):
        """Test rows equal the layer WITHOUT a label embedding, bit for bit; train rows do not."""
        sd32, inputs = _draw(1, task, sentinel=True)
        layer = _layer(task, sd32)
        plain = _layer(task, sd32)
        self._without_labels(plain)
        with_labels, without = _run(layer, inputs), _run(plain, inputs)
        is_train = np.arange(GRID[1])[None, :] < inputs["train_size"][:, None]
        active = np.arange(GRID[2])[None, :] < inputs["d"][:, None]
        np.testing.assert_allclose(with_labels[~is_train], without[~is_train], atol=0, rtol=0)
        moved = np.max(np.abs(with_labels - without), axis=-1)  # [B, T, H]
        target = is_train[:, :, None] & active[:, None, :]
        assert target.any() and (moved[target] > 100 * _atol(task, True)).all()
        # every active column of a train row got the same label vector
        spread = (with_labels - without)[0, 0, :int(inputs["d"][0])]
        np.testing.assert_allclose(spread, np.broadcast_to(spread[:1], spread.shape), atol=1e-5, rtol=0)

    @pytest.mark.parametrize("task", TASKS)
    def test_test_row_labels_never_reach_the_output(self, task):
        sd32, inputs = _draw(1, task, sentinel=False)
        layer = _layer(task, sd32)
        base = _run(layer, inputs)
        is_train = np.arange(GRID[1])[None, :] < inputs["train_size"][:, None]
        for value in (0.0, 3.0, -7.5, 1.0e4, -100.0):
            changed = np.where(is_train, inputs["y"], np.float32(value))
            out = _run(layer, inputs, y=changed)
            np.testing.assert_allclose(out[~is_train], base[~is_train], atol=0, rtol=0)

    def test_classification_labels_are_truncated_and_clamped_into_the_table(self):
        sd32, inputs = _draw(0, "classification", sentinel=False)
        inputs["x"] = np.repeat(inputs["x"][:, :1], GRID[1], axis=1)  # every row the same cells
        layer = _layer("classification", sd32)
        odd = np.array([-100.0, -1.0, -0.5, 0.0, 2.7, 9.0, 9.9, 10.0, 57.0, 1.0e6, 3.0], np.float32)
        y = np.tile(odd, (GRID[0], 1))
        train = np.array([11, 11, 11, 11], np.int32)
        clamped = np.clip(np.trunc(y), 0, CLASSES - 1).astype(np.float32)
        out = _run(layer, inputs, y=y, train_size=train)
        np.testing.assert_allclose(out, _run(layer, inputs, y=clamped, train_size=train), atol=0, rtol=0)
        expected = _ref(sd32, "classification", {**inputs, "y": y, "train_size": train})
        np.testing.assert_allclose(out, expected, atol=_atol("classification", False), rtol=0)
        # ids 9 and 10 and 57 land on the last class, so those rows are identical
        np.testing.assert_allclose(out[:, 5], out[:, 7], atol=0, rtol=0)
        np.testing.assert_allclose(out[:, 5], out[:, 8], atol=0, rtol=0)
        # -100, -1 and -0.5 land on class 0, like 0.0
        np.testing.assert_allclose(out[:, 0], out[:, 3], atol=0, rtol=0)
        assert np.max(np.abs(out[:, 3] - out[:, 5])) > 100 * _atol("classification", False)

    def test_regression_labels_move_the_train_rows(self):
        sd32, inputs = _draw(0, "regression", sentinel=False)
        layer = _layer("regression", sd32)
        base = _run(layer, inputs)
        shifted = _run(layer, inputs, y=inputs["y"] + 1.0)
        is_train = np.arange(GRID[1])[None, :] < inputs["train_size"][:, None]
        active = np.arange(GRID[2])[None, :] < inputs["d"][:, None]
        target = is_train[:, :, None] & active[:, None, :]
        assert (np.max(np.abs(shifted - base), axis=-1)[target] > 100 * _atol("regression", False)).all()
        np.testing.assert_allclose(shifted[~is_train], base[~is_train], atol=0, rtol=0)

    # --- padded columns and d -----------------------------------------

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("sentinel", [False, True])
    def test_columns_from_d_on_are_exactly_zero(self, task, sentinel):
        sd32, inputs = _draw(0, task, sentinel)
        out = _run(_layer(task, sd32), inputs)
        assert np.isfinite(out).all()
        for b, d in enumerate(inputs["d"]):
            np.testing.assert_array_equal(out[b, :, int(d):], 0.0)
        assert not (out[0] == 0.0).all(axis=-1).any()  # d = H: every column of element 0 is live
        assert (out[2] == 0.0).all()  # d = 0: the whole element is zero and finite
        assert (np.abs(out[3, :, :1]) > 0).any() and (out[3, :, 1:] == 0.0).all()  # d = 1

    @pytest.mark.parametrize("task", TASKS)
    def test_padded_columns_are_never_read(self, task):
        """Rewriting x and cat_mask beyond d changes no active column, bit for bit."""
        sd32, inputs = _draw(4, task, sentinel=False)
        layer = _layer(task, sd32)
        base = _run(layer, inputs)
        rng = np.random.default_rng(0)
        x, cat = inputs["x"].copy(), inputs["cat_mask"].copy()
        for b, d in enumerate(inputs["d"]):
            x[b, :, int(d):] = 50.0 * rng.standard_normal((GRID[1], GRID[2] - int(d)))
            cat[b, int(d):] = ~cat[b, int(d):]
        np.testing.assert_allclose(_run(layer, inputs, x=x, cat_mask=cat), base, atol=0, rtol=0)

    # --- hand-computed checks ----------------------------------------

    def test_the_bias_is_summed_per_slot_and_the_categorical_branch_is_chosen_per_slot(self):
        """With zero kernels a cell is ``n_cat * b_cat + (G - n_cat) * b_num``, by hand.

        ``n_cat`` counts the slots whose GATHERED feature is categorical; the cat mask
        differs between neighbouring slots of the same cell, and the wrap is over each
        element's own ``max(d, 1)``.
        """
        embed = 3
        layer = TabFMCellEmbedder(embed, 1, 3, 4, "classification")
        layer.build((None, None, None))
        bias_num, bias_cat = np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])
        for variable in layer.weights:
            variable.assign(np.zeros(tuple(variable.shape), np.float32))
        layer.in_linear.bias.assign(bias_num.astype(np.float32))
        layer.in_linear_cat.bias.assign(bias_cat.astype(np.float32))
        width = 5
        cat_mask = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 1, 1], [1, 1, 0, 1, 1]], bool)
        d = np.array([5, 3, 2], np.int32)
        x = np.random.default_rng(0).standard_normal((3, 4, width)).astype(np.float32)
        out = _run(layer, dict(
            x=x, y=np.zeros((3, 4), np.float32), train_size=np.zeros(3, np.int32),
            cat_mask=cat_mask, d=d))
        expected = np.zeros((3, 4, width, embed))
        seen = set()
        for b in range(3):
            for h in range(int(d[b])):
                n_cat = sum(int(cat_mask[b, (h + off) % max(int(d[b]), 1)]) for off in (0, 1, 3))
                seen.add(n_cat)
                expected[b, :, h] = n_cat * bias_cat + (3 - n_cat) * bias_num
        assert seen == {0, 1, 2, 3}  # the hand case really mixes the branches inside one cell
        np.testing.assert_allclose(out, expected, atol=1e-6, rtol=0)

    def test_the_sine_features_come_before_the_cosine_features(self):
        """Channel 0 sums the sin features, channel 1 the cos features: ``G * F * sin / cos(0.5)``."""
        freq = 3
        layer = TabFMCellEmbedder(2, freq, 3, 4, "classification")
        layer.build((None, None, None))
        for variable in layer.weights:
            variable.assign(np.zeros(tuple(variable.shape), np.float32))
        layer.fourier_frequencies.assign(np.ones((3, freq), np.float32))
        kernel = np.zeros((2 * freq, 2), np.float32)
        kernel[:freq, 0] = 1.0  # the sin half
        kernel[freq:, 1] = 1.0  # the cos half
        layer.in_linear.kernel.assign(kernel)
        out = _run(layer, dict(
            x=np.full((1, 2, 4), 0.5, np.float32), y=np.zeros((1, 2), np.float32),
            train_size=np.zeros(1, np.int32), cat_mask=np.zeros((1, 4), bool),
            d=np.array([4], np.int32)))
        np.testing.assert_allclose(out[..., 0], 3 * freq * np.sin(0.5), atol=1e-6, rtol=0)
        np.testing.assert_allclose(out[..., 1], 3 * freq * np.cos(0.5), atol=1e-6, rtol=0)

    # --- XLA ----------------------------------------------------------

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("sentinel", [False, True])
    def test_jit_compile_predict_matches_eager_at_two_sizes(self, task, sentinel):
        """One compiled model, three ``(T, H)`` sizes in one process (the XLA retrace)."""
        sd32, _ = _draw(0, task, sentinel)
        layer = _layer(task, sd32)
        model = _functional(layer)
        model.compile(jit_compile=True)
        cfg = ref.tiny_config(task)
        rng = np.random.default_rng(5)
        for rows, width in ((6, 5), (11, 9), (6, 5), (13, 7)):
            raw = ref.make_inputs(
                cfg, rng, batch=3, rows=rows, width=width,
                train_size=np.array([rows, 2, 1]), d=np.array([0, width, 3]))
            x = raw["x"].astype(np.float32)
            if not sentinel:
                x = np.where(np.isnan(x), np.float32(0.25), x)
            data = dict(
                x=x, y=raw["y"].astype(np.float32), train_size=raw["train_size"].astype(np.int32),
                cat_mask=raw["cat_mask"], d=raw["d"].astype(np.int32))
            compiled = model.predict(data, batch_size=3, verbose=0)
            eager = _run(layer, data)
            assert compiled.shape == (3, rows, width, EMBED)
            assert np.isfinite(compiled).all()
            np.testing.assert_allclose(compiled, eager, atol=_atol(task, sentinel), rtol=0)
            np.testing.assert_array_equal(compiled[0], 0.0)  # d = 0
            np.testing.assert_array_equal(compiled[2][:, 3:], 0.0)  # d = 3

    # --- weight map ---------------------------------------------------

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("num_freq", [NUM_FREQ, 5])
    def test_the_weight_map_equals_the_reference_names_and_shapes(self, task, num_freq):
        """Equal names and shapes; ``num_freq = 5`` makes the Dense kernels non-square (10 x 8)."""
        cfg = {**ref.tiny_config(task), "num_freq": num_freq}
        layer = TabFMCellEmbedder(EMBED, num_freq, GROUP, CLASSES, task)
        layer.build((None, None, None))
        entries = cell_embedder_map(layer, PREFIX)
        shapes = {name: shape for name, shape in ref.param_shapes(cfg).items()
                  if name.startswith(PREFIX + ".")}
        count = 7 if task == "classification" else 10
        names = [name for name, _, _ in entries]
        assert len(entries) == count == len(shapes)
        assert len(set(names)) == count
        assert names == list(shapes)  # the reference's order too
        assert {id(variable) for _, variable, _ in entries} == {id(w) for w in layer.weights}
        for name, variable, transform in entries:
            official = np.arange(int(np.prod(shapes[name])), dtype=np.float32).reshape(shapes[name])
            assert tuple(transform(official).shape) == tuple(variable.shape), name

    @pytest.mark.parametrize("task", TASKS)
    def test_the_weight_map_transposes_the_linear_kernels_and_only_those(self, task):
        layer = _layer(task)
        by_name = {name: transform for name, _, transform in cell_embedder_map(layer, PREFIX)}
        matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
        kernels = [f"{PREFIX}.in_linear.weight", f"{PREFIX}.in_linear_cat.weight"]
        same = [f"{PREFIX}.fourier_frequencies", f"{PREFIX}.fourier_frequencies_cat",
                f"{PREFIX}.in_linear.bias", f"{PREFIX}.in_linear_cat.bias"]
        if task == "classification":
            same.append(f"{PREFIX}.y_embedder_lookup.weight")  # an Embedding table: no transpose
        else:
            kernels += [f"{PREFIX}.y_embedder_lookup.layers.{i}.weight" for i in (0, 1)]
            same += [f"{PREFIX}.y_embedder_lookup.layers.{i}.bias" for i in (0, 1)]
        for name in kernels:
            np.testing.assert_array_equal(by_name[name](matrix), matrix.T)
        for name in same:
            np.testing.assert_array_equal(by_name[name](matrix), matrix)

    def test_the_weight_map_needs_a_built_embedder(self):
        with pytest.raises(ValueError, match="needs a built embedder"):
            cell_embedder_map(TabFMCellEmbedder(8, 4, 3, 10, "regression"), PREFIX)

    @pytest.mark.parametrize("task", TASKS)
    def test_a_full_width_embedder_matches_the_v1_0_0_names_and_shapes(self, task):
        """Build only (no forward): ``v1_0_0`` widths, 7 / 10 tensors, 32 frequencies, 10 classes."""
        cfg = ref.v1_0_0_config(task)
        layer = TabFMCellEmbedder(
            int(cfg["embed_dim"]), int(cfg["num_freq"]), int(cfg["feature_group_size"]),
            int(cfg["max_classes"]), task)
        layer.build((None, None, None))
        shapes = {name: shape for name, shape in ref.param_shapes(cfg).items()
                  if name.startswith(PREFIX + ".")}
        entries = cell_embedder_map(layer, PREFIX)
        assert [name for name, _, _ in entries] == list(shapes)
        for name, variable, transform in entries:
            official = np.zeros(shapes[name], np.float32)
            assert tuple(transform(official).shape) == tuple(variable.shape), name
