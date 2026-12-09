"""Full-model parity of ``TabFM`` loaded from a safetensors file against the float64 reference.

Plan step 9 (``plans/plan-2026-12-09T083124-23afd826``, decisions D-004, D-014, D-018, D-019).

A random reference state dict (``tabfm_numpy_reference.random_state_dict``) is written to a
``model.safetensors`` file with ``safetensors.numpy.save_file``, loaded into a tiny
``TabFM`` with ``load_tabfm_safetensors`` (so every parity test is also a test of the
loader's file path and of the weight map), and the Keras forward pass is compared with the
float64 NumPy transcription of the upstream forward, for both tasks.

The tolerance is a rule, not a number (D-014): ``atol = 10 * g`` where ``g`` is the float32
versus float64 gap of the REFERENCE itself on the same inputs (the noise any correct
float32 implementation carries), measured here over 12 seeds, ``rtol = 0``. Two input sets
have their own ``g``: CLEAN inputs (every numeric cell finite) and SENTINEL inputs (NaN
cells kept; the model maps them to ``-100``, which sends the Fourier arguments to about 300
and costs float32 ``sin`` / ``cos`` about 1e-5 per cell). The rule has a second half: a
test that passes at ``atol`` must be able to fail, so every wiring error listed in
``MISWIRINGS`` must move the clean output by at least ``10 * atol`` (the separation rule).
A ``MISWIRING`` is applied to the state dict, which is what a wrong weight map does to the
model; the source-level mutants (a swapped map entry, a test row in the ICL key mask, ...)
were injected into the committed files and are recorded in decisions.md D-019.

The decoder's tanh GELU differs from the exact one by at most 4.7e-4 per hidden unit, which a
random state dict (pre-activations of order 1 spread over the whole line, noise carried in from
every stage) cannot separate from float32 noise: on the plain draws the exact-GELU decoder moves
the output by only 1.2 to 1.7 times ``atol``. A DECODER PROBE state dict is therefore a second
input set (D-019): the decoder's first kernel is shrunk (so the noise that reaches the decoder
barely moves its pre-activations), its first bias sits at the point of largest tanh/exact
discrepancy and its second kernel is non-negative (the discrepancy is even in the argument, so
every unit adds to the same sign). It has its own ``g`` and its own ``atol = 10 * g``.

Measured on CPU with TF32 scoped off by the directory's ``conftest.py``.
"""

import functools
from typing import Callable, Dict, Tuple

import keras
import numpy as np
import pytest
from safetensors.numpy import save_file
from scipy.special import erf

from dl_techniques.models.tabular.tabfm.official_weights import (
    load_tabfm_safetensors,
    load_tabfm_state_dict,
    tabfm_weight_map,
)
from tests.test_layers.test_tabular import tabfm_numpy_reference as ref
from tests.test_models.test_tabfm.test_weight_map import (
    NOISE_SEEDS,
    ODD_CONFIG,
    TASKS,
    draw_case,
    reference_config,
    run,
    tiny_model,
)

#: Seeds of the parity runs (the bar is measured over ``NOISE_SEEDS``, a superset).
PARITY_SEEDS = tuple(range(6))

#: The outputs must be large enough for the bar to mean something.
MIN_OUTPUT_SCALE = 0.5

# ---------------------------------------------------------------------
# Measured noise floor and the cases
# ---------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _case(task: str, seed: int, clean: bool):
    """``(float32 state dict, reference inputs, Keras inputs, float64 output, g of this case)``."""
    config = reference_config(tiny_model(task))
    state_dict, raw, inputs = draw_case(config, seed, clean=clean)
    expected = ref.forward(state_dict, config, raw, dtype=np.float64)
    single = ref.forward(
        {k: v.astype(np.float32) for k, v in state_dict.items()}, config, raw, dtype=np.float32)
    state32 = {k: v.astype(np.float32) for k, v in state_dict.items()}
    return state32, raw, inputs, expected, float(np.max(np.abs(single - expected)))


def noise_floor(task: str, clean: bool) -> float:
    """``g``: the reference's float32-versus-float64 gap, worst over ``NOISE_SEEDS``."""
    return max(_case(task, seed, clean)[4] for seed in NOISE_SEEDS)


def atol_of(task: str, clean: bool = True) -> float:
    """The parity tolerance, ``10 * g`` (D-014)."""
    return 10.0 * noise_floor(task, clean)


def gap_of(model, task: str, seed: int, clean: bool = True) -> float:
    """Largest ``|Keras output - float64 reference output|`` of a loaded model on one case."""
    _, _, inputs, expected, _ = _case(task, seed, clean)
    return float(np.max(np.abs(run(model, inputs) - expected)))


def load_from_file(model, tmp_path, state32: Dict[str, np.ndarray]) -> None:
    """Write ``state32`` to ``tmp_path/model.safetensors`` and load it into ``model``."""
    path = tmp_path / "model.safetensors"
    save_file(state32, str(path))
    load_tabfm_safetensors(model, path)


# ---------------------------------------------------------------------
# The decoder probe input set
# ---------------------------------------------------------------------

#: Shrink factor of the decoder's first kernel in the probe set.
PROBE_KERNEL_SCALE = 0.05


def _exact_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _gelu_discrepancy_argmax() -> float:
    """``|x|`` where ``|exact GELU - tanh GELU|`` peaks (about 2.7, where it is 4.7e-4)."""
    grid = np.linspace(0.0, 6.0, 60001)
    return float(grid[np.argmax(np.abs(_exact_gelu(grid) - ref.gelu_tanh(grid)))])


GELU_PEAK = _gelu_discrepancy_argmax()


@functools.lru_cache(maxsize=None)
def _probe_case(task: str, seed: int):
    """``(probe state dict (float32), Keras inputs, float64 reference output, g, reference inputs)``."""
    state32, raw, inputs, _, _ = _case(task, seed, True)
    config = reference_config(tiny_model(task))
    rng = np.random.default_rng(1000 + seed)
    probe = {k: v.copy() for k, v in state32.items()}
    kernel, bias = "icl_predictor.decoder.layers.0.weight", "icl_predictor.decoder.layers.0.bias"
    out_kernel = "icl_predictor.decoder.layers.1.weight"
    probe[kernel] = (probe[kernel] * PROBE_KERNEL_SCALE).astype(np.float32)
    probe[bias] = (np.where(rng.uniform(size=probe[bias].shape) < 0.5, -1.0, 1.0) * GELU_PEAK).astype(np.float32)
    probe[out_kernel] = np.abs(probe[out_kernel])
    double = {k: v.astype(np.float64) for k, v in probe.items()}
    expected = ref.forward(double, config, raw, dtype=np.float64)
    single = ref.forward(probe, config, raw, dtype=np.float32)
    return probe, inputs, expected, float(np.max(np.abs(single - expected))), raw


def probe_atol(task: str) -> float:
    """``10 * g`` of the decoder probe set, ``g`` worst over ``NOISE_SEEDS``."""
    return 10.0 * max(_probe_case(task, seed)[3] for seed in NOISE_SEEDS)


def exact_gelu_decoder_output(task: str, seed: int) -> np.ndarray:
    """The probe output a decoder with the EXACT GELU would give (the mutant, in float64)."""
    probe, _, _, _, raw = _probe_case(task, seed)
    config = reference_config(tiny_model(task))
    double = {k: v.astype(np.float64) for k, v in probe.items()}
    rep = ref.forward(double, config, raw, dtype=np.float64, include_top=False)
    hidden = _exact_gelu(ref.linear(
        rep, double["icl_predictor.decoder.layers.0.weight"], double["icl_predictor.decoder.layers.0.bias"]))
    return ref.linear(
        hidden, double["icl_predictor.decoder.layers.1.weight"], double["icl_predictor.decoder.layers.1.bias"])


def probe_gap_of(model, task: str, seed: int) -> float:
    """Largest ``|Keras output - float64 reference output|`` of a loaded model on one probe case."""
    _, inputs, expected, _, _ = _probe_case(task, seed)
    return float(np.max(np.abs(run(model, inputs) - expected)))


# ---------------------------------------------------------------------
# Parity
# ---------------------------------------------------------------------


class TestLoadedModelParity:
    """The loaded model computes the reference function to ``10 * g``."""

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("clean", [True, False], ids=["clean", "sentinel"])
    def test_the_loaded_model_equals_the_float64_reference(self, task, clean, tmp_path):
        model = tiny_model(task)
        atol = atol_of(task, clean)
        gaps = []
        for seed in PARITY_SEEDS:
            state32, _, inputs, expected, _ = _case(task, seed, clean)
            load_from_file(model, tmp_path, state32)
            got = run(model, inputs)
            assert got.shape == expected.shape
            gaps.append(float(np.max(np.abs(got - expected))))
            assert gaps[-1] <= atol, (
                f"{task} clean={clean} seed={seed}: gap {gaps[-1]:.3e} above 10 * g = {atol:.3e}")
        # g must be measuring something: the bar sits far below the outputs it judges
        scale = max(float(np.max(np.abs(_case(task, s, clean)[3]))) for s in PARITY_SEEDS)
        assert scale > MIN_OUTPUT_SCALE
        assert atol < 0.05 * scale, (atol, scale)

    @pytest.mark.parametrize("task", TASKS)
    def test_a_model_with_other_hyperparameters_loads_and_matches(self, task, tmp_path):
        """Three CLS columns, a group of two, ff_factor 2, decoder width 24: wiring, not defaults."""
        model = tiny_model(task, **ODD_CONFIG)
        config = reference_config(model)
        gaps, floors = [], []
        for seed in range(3):
            state_dict, raw, inputs = draw_case(config, seed)
            expected = ref.forward(state_dict, config, raw, dtype=np.float64)
            single = ref.forward(
                {k: v.astype(np.float32) for k, v in state_dict.items()}, config, raw, dtype=np.float32)
            floors.append(float(np.max(np.abs(single - expected))))
            load_from_file(model, tmp_path, {k: v.astype(np.float32) for k, v in state_dict.items()})
            gaps.append(float(np.max(np.abs(run(model, inputs) - expected))))
        assert max(gaps) <= 10 * max(floors), (gaps, floors)

    @pytest.mark.parametrize("task", TASKS)
    def test_the_representation_without_the_decoder_matches(self, task, tmp_path):
        """``include_top=False``: the file loads into the full model, the headless model reads its variables.

        The loader refuses an ``include_top=False`` model (the checkpoint's decoder tensors
        would be left over), so the headless model takes the loaded full model's variables by
        official name through the weight map.
        """
        full = tiny_model(task)
        headless = tiny_model(task, include_top=False)
        config = reference_config(headless)
        atol = atol_of(task, clean=True)
        loaded = {name: variable for name, variable, _ in tabfm_weight_map(full)}
        for seed in PARITY_SEEDS[:4]:
            state32, raw, inputs, _, _ = _case(task, seed, True)
            load_from_file(full, tmp_path, state32)
            for name, variable, _ in tabfm_weight_map(headless):
                variable.assign(keras.ops.convert_to_numpy(loaded[name]))
            expected = ref.forward(
                {k: v.astype(np.float64) for k, v in state32.items()}, config, raw,
                dtype=np.float64, include_top=False)
            got = run(headless, inputs)
            assert got.shape == expected.shape == (3, 11, headless.icl_dim)
            # the representation feeds the decoder, which has weights of order 1: same bar
            assert np.max(np.abs(got - expected)) <= atol, seed

    @pytest.mark.parametrize("task", TASKS)
    def test_the_load_is_not_vacuous(self, task, tmp_path):
        """The default-initialised model is far from the reference; the loaded one is within ``10 * g``."""
        model = tiny_model(task)
        state32, _, inputs, expected, _ = _case(task, 0, True)
        before = float(np.max(np.abs(run(model, inputs) - expected)))
        load_from_file(model, tmp_path, state32)
        after = float(np.max(np.abs(run(model, inputs) - expected)))
        assert before > 100 * atol_of(task), before
        assert after <= atol_of(task), after


class TestDecoderProbe:
    """The decoder activation is invisible to the plain draws; the probe set makes it visible."""

    @pytest.mark.parametrize("task", TASKS)
    def test_the_loaded_model_equals_the_reference_on_the_probe_set(self, task, tmp_path):
        model = tiny_model(task)
        atol = probe_atol(task)
        for seed in PARITY_SEEDS:
            probe, inputs, expected, _, _ = _probe_case(task, seed)
            load_from_file(model, tmp_path, probe)
            gap = float(np.max(np.abs(run(model, inputs) - expected)))
            assert gap <= atol, f"{task} seed={seed}: gap {gap:.3e} above 10 * g = {atol:.3e}"
        assert atol < 0.05 * max(float(np.max(np.abs(_probe_case(task, s)[2]))) for s in PARITY_SEEDS)

    @pytest.mark.parametrize("task", TASKS)
    def test_an_exact_gelu_decoder_moves_the_probe_output_beyond_ten_times_the_tolerance(self, task):
        atol = probe_atol(task)
        gaps = [
            float(np.max(np.abs(exact_gelu_decoder_output(task, seed) - _probe_case(task, seed)[2])))
            for seed in PARITY_SEEDS]
        assert min(gaps) >= 10 * atol, (
            f"{task}: exact-GELU decoder moves the output by {min(gaps):.3e} < 10 * atol = {10 * atol:.3e}")

    @pytest.mark.parametrize("task", TASKS)
    def test_the_plain_draws_cannot_separate_it_which_is_why_the_probe_exists(self, task):
        """Pinned negative: on the random state dict the same mutant stays within a few ``atol``."""
        atol = atol_of(task)
        for seed in PARITY_SEEDS[:3]:
            state32, raw, _, expected, _ = _case(task, seed, True)
            config = reference_config(tiny_model(task))
            double = {k: v.astype(np.float64) for k, v in state32.items()}
            rep = ref.forward(double, config, raw, dtype=np.float64, include_top=False)
            hidden = _exact_gelu(ref.linear(
                rep, double["icl_predictor.decoder.layers.0.weight"], double["icl_predictor.decoder.layers.0.bias"]))
            mutant = ref.linear(
                hidden, double["icl_predictor.decoder.layers.1.weight"], double["icl_predictor.decoder.layers.1.bias"])
            assert float(np.max(np.abs(mutant - expected))) < 10 * atol, seed


# ---------------------------------------------------------------------
# The separation rule: every listed wiring error must be visible
# ---------------------------------------------------------------------


def _swap(state: Dict[str, np.ndarray], first: str, second: str) -> None:
    state[first], state[second] = state[second], state[first]


def _swap_kv(prefix: str) -> Callable[[Dict[str, np.ndarray]], None]:
    def mutate(state):
        for suffix in ("weight", "bias"):
            _swap(state, f"{prefix}.attn.k_proj.{suffix}", f"{prefix}.attn.v_proj.{suffix}")
    return mutate


def _replace(key: str, make: Callable[[np.ndarray], np.ndarray]) -> Callable[[Dict[str, np.ndarray]], None]:
    def mutate(state):
        state[key] = make(state[key]).astype(np.float32)
    return mutate


def _formula_freqs(freqs: np.ndarray) -> np.ndarray:
    """The ``1 / base**(2i/hd)`` formula: what a loader that does not load the buffer leaves."""
    return 1.0 / (ref.ROW_ROPE_BASE ** (np.arange(freqs.shape[0]) * 2.0 / (2 * freqs.shape[0])))


def _fresh(seed: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda t: np.random.default_rng(seed).standard_normal(t.shape)


def _everywhere(mutate_one: Callable[[str], Callable]) -> Callable[[Dict[str, np.ndarray]], None]:
    """Apply ``mutate_one(prefix)`` to every attention block prefix of the state dict."""
    def mutate(state):
        for prefix in sorted({k[: -len(".attn.k_proj.weight")] for k in state if k.endswith(".attn.k_proj.weight")}):
            mutate_one(prefix)(state)
    return mutate


def _all_of(*mutations: Callable[[Dict[str, np.ndarray]], None]) -> Callable[[Dict[str, np.ndarray]], None]:
    """One mutation that applies each of ``mutations`` in turn."""
    def mutate(state):
        for one in mutations:
            one(state)
    return mutate


def _transpose_in_place(key: str) -> Callable[[Dict[str, np.ndarray]], None]:
    def mutate(state):
        state[key] = np.ascontiguousarray(state[key].T)
    return mutate


_ICL0 = "icl_predictor.tf_icl.blocks.0"


def _swap_pairs(*pairs: Tuple[str, str]) -> Callable[[Dict[str, np.ndarray]], None]:
    def mutate(state):
        for first, second in pairs:
            _swap(state, first, second)
    return mutate


#: ``name -> mutation of the float32 state dict``: each is a map entry (or a transform) gone wrong.
MISWIRINGS: Dict[str, Callable[[Dict[str, np.ndarray]], None]] = {
    "k_proj_and_v_proj_swapped_in_icl_block_0": _swap_kv(_ICL0),
    "k_proj_and_v_proj_swapped_in_row_block_0": _swap_kv("row_interactor.tf_row.blocks.0"),
    "k_proj_and_v_proj_swapped_in_column_mab1": _swap_kv("col_embedder.tf_col.blocks.0.mab1"),
    "k_proj_and_v_proj_swapped_everywhere": _everywhere(_swap_kv),
    "rope_freqs_left_at_the_formula": _all_of(*[
        _replace(f"{stage}.tf_row.rope.freqs", _formula_freqs)
        for stage in ("row_interactor", "row_interactor_2")]),
    "fourier_banks_not_loaded": _all_of(*[
        _replace(key, _fresh(7))
        for key in ("cell_embedder.fourier_frequencies", "cell_embedder.fourier_frequencies_cat")]),
    "cls_tokens_not_loaded": _replace("cls_tokens", _fresh(8)),
    "a_square_kernel_not_transposed": _transpose_in_place("col_embedder.out_w.weight"),
    "gate_and_up_projections_swapped": _swap_pairs(
        (f"{_ICL0}.linear1_gate.weight", f"{_ICL0}.linear1.weight"),
        (f"{_ICL0}.linear1_gate.bias", f"{_ICL0}.linear1.bias")),
    "query_norms_of_two_icl_blocks_swapped": _swap_pairs(
        (f"{_ICL0}.attn.query_ln.weight", "icl_predictor.tf_icl.blocks.1.attn.query_ln.weight")),
    "post_attention_norm_and_post_ffn_norm_swapped": _swap_pairs(
        (f"{_ICL0}.post_attn_ln.weight", f"{_ICL0}.post_ff_ln.weight")),
    "per_dim_scale_not_loaded": _replace(f"{_ICL0}.attn.per_dim_scale", _fresh(9)),
}


class TestSeparation:
    """A wiring error must move the clean output by at least ``10 * atol`` (D-014)."""

    @pytest.mark.parametrize("task", TASKS)
    @pytest.mark.parametrize("name", sorted(MISWIRINGS))
    def test_a_miswiring_moves_the_output_beyond_ten_times_the_tolerance(self, task, name):
        model = tiny_model(task)
        atol = atol_of(task)
        gaps = []
        for seed in PARITY_SEEDS[:3]:
            state32 = {k: v.copy() for k, v in _case(task, seed, True)[0].items()}
            MISWIRINGS[name](state32)
            load_tabfm_state_dict(model, state32)
            gaps.append(gap_of(model, task, seed))
        assert min(gaps) >= 10 * atol, (
            f"{task}/{name}: moved the output by {min(gaps):.3e} < 10 * atol = {10 * atol:.3e}")

    @pytest.mark.parametrize("task", TASKS)
    def test_the_query_and_key_norm_scales_are_interchangeable_so_no_test_can_tell_them_apart(self, task):
        """An EQUIVALENT mutant, pinned so nobody lists it as a missed one.

        Upstream rotates q and k BEFORE the two norms, and the norms multiply elementwise, so
        the logit is ``sum_i q_scale[i] * k_scale[i] * q[i] * k[i]``, symmetric in the two scales:
        loading ``query_ln`` into ``key_ln`` and the reverse leaves the function unchanged.
        Measured: it moves the output by about 2e-6, below ``atol``.
        """
        model = tiny_model(task)
        for seed in PARITY_SEEDS[:2]:
            state32 = {k: v.copy() for k, v in _case(task, seed, True)[0].items()}
            for prefix in ("row_interactor.tf_row.blocks.0", _ICL0):
                _swap(state32, f"{prefix}.attn.query_ln.weight", f"{prefix}.attn.key_ln.weight")
            load_tabfm_state_dict(model, state32)
            assert gap_of(model, task, seed) <= atol_of(task)

    def test_every_miswiring_changes_the_state_dict(self):
        """Guard on the guard: a mutation that edits nothing would pass the separation test vacuously."""
        for task in TASKS:
            original = _case(task, 0, True)[0]
            for name, mutate in MISWIRINGS.items():
                state32 = {k: v.copy() for k, v in original.items()}
                mutate(state32)
                changed = [k for k in original if not np.array_equal(original[k], state32[k])]
                assert changed, name
                assert set(state32) == set(original), name
