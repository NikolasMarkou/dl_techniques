"""Tests of the numbers behind the Neural HMM figures (``train.neural_hmm.hmm_figures``).

Mechanisms guarded:

- the per-step predictive NLL sums to ``-model.log_likelihood`` on every generative preset
  and observation type, with ragged masks;
- ancestral samples have the model's own start, transition and emission statistics, and
  the one-pass shortcut is taken exactly where no potential reads the observations;
- the simulated dwell law is cut by the sequence ends as data is;
- the Kamada-Kawai layout recovers a grid, separates nodes with one neighbourhood and is
  deterministic;
- the applicability table is the planned matrix over all six presets;
- a per-epoch snapshot and ``measure`` report what the trainer's ``evaluate`` and the
  model's ``posteriors`` report;
- the snapshot callback records epoch 1 and every f-th epoch, stops after its first
  failure, and changes neither a fit nor any seed generator, dropout included;
- a per-epoch frame and the dashboard's snapshot rows draw what they are given;
- ``figures.json`` is strict JSON;
- the drawn figures keep to the top-N states and say so, leave out exact-zero edges, and
  give an absorbing state no dwell time;
- the drawn figures stay readable: edge probabilities cover neither each other nor a short
  arrow, potentials are not called probabilities, run lengths have whole-step ticks, and a
  dashboard whose first epoch sets the scale draws the later epochs again in insets;
- ``transitions.png`` is pixel-for-pixel what it was up to 16 states, and drawn without
  cell values for the top 16 above that; ``state_strip.png`` gives every state its own color;
- the package imports neither ``networkx`` nor ``h5py``.
"""

import ast
import json
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.image
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.spatial import procrustes

import train.neural_hmm.train_neural_hmm as train_nhmm
from dl_techniques.models.probabilistic.neural_hmm import NeuralHMM, create_neural_hmm
from train.neural_hmm import data
from train.neural_hmm import hmm_figures as hf

K, V, D, U = 3, 4, 2, 2
T = 9
#: Ragged valid lengths: full, middle, two steps, one step.
LENGTHS = (T, 6, 2, 1)
#: Small widths; a model takes the ones its configuration reads.
SMALL = {"hidden_dim": 8, "state_emb_dim": 6, "num_layers": 1, "num_heads": 2, "intermediate_size": 12,
         "max_seq_len": 16}

PRESETS = sorted(NeuralHMM.MODEL_VARIANTS)
GENERATIVE = sorted(name for name, preset in NeuralHMM.MODEL_VARIANTS.items() if preset["mode"] == "generative")
OBS_TYPE_NAMES = ("gaussian", "categorical", "poisson")


def _np(value):
    return np.asarray(keras.ops.convert_to_numpy(value))


def _inputs(variant, obs_type="gaussian", lengths=LENGTHS, steps=T, seed=0):
    rng = np.random.default_rng(seed)
    n = len(lengths)
    if obs_type == "categorical":
        obs = rng.integers(0, V, (n, steps)).astype("int32")
    elif obs_type == "poisson":
        obs = rng.poisson(2.0, (n, steps, D)).astype("float32")
    else:
        obs = rng.normal(size=(n, steps, D)).astype("float32")
    mask = (np.arange(steps)[None, :] < np.asarray(lengths)[:, None]).astype("float32")
    inputs = {"obs": obs, "mask": mask}
    if variant == "io-hmm":
        inputs["inputs"] = rng.normal(size=(n, steps, U)).astype("float32")
    return inputs


def _unbuilt(variant, obs_type="gaussian", **overrides):
    shape = {"vocab_size": V} if obs_type == "categorical" else {"obs_dim": D}
    config = {"n_states": K, "obs_type": obs_type, **shape, **overrides}
    if variant == "io-hmm":
        config["input_dim"] = U
    unread = NeuralHMM.unread_arguments({**NeuralHMM.MODEL_VARIANTS[variant], **config})
    config = {**{k: v for k, v in SMALL.items() if k not in unread}, **config}
    keras.utils.set_random_seed(1)
    return create_neural_hmm(variant, **config)


def _model(variant, obs_type="gaussian", seed=11, **overrides):
    """A built preset with every trainable weight redrawn from N(0, 0.3).

    The redraw gives biases and zero-initialized projections non-zero values, so a
    context-dependent transition really depends on its context.
    """
    model = _unbuilt(variant, obs_type, **overrides)
    model(_inputs(variant, obs_type), training=False)
    rng = np.random.default_rng(seed)
    for weight in model.trainable_weights:
        weight.assign(rng.normal(0.0, 0.3, size=weight.shape).astype(weight.dtype))
    return model


# ---------------------------------------------------------------------
# per-step predictive NLL
# ---------------------------------------------------------------------


@pytest.mark.parametrize("obs_type", OBS_TYPE_NAMES)
@pytest.mark.parametrize("variant", GENERATIVE)
def test_the_predictive_nll_of_a_sequence_sums_to_its_negative_log_likelihood(variant, obs_type):
    model = _model(variant, obs_type)
    inputs = _inputs(variant, obs_type, seed=5)
    nll = hf.predictive_nll(model(inputs, training=False), inputs["mask"])
    valid = inputs["mask"] > 0
    assert nll.shape == valid.shape and nll.dtype == np.float64
    assert np.isnan(nll[~valid]).all() and (~valid).any()
    assert np.isfinite(nll[valid]).all()
    expected = -_np(model.log_likelihood(inputs)).astype(np.float64)
    np.testing.assert_allclose(np.nansum(nll, axis=1), expected, rtol=0, atol=1e-4)


def test_the_predictive_nll_refuses_end_potentials():
    model = _model("neural-hmm", allowed_ends=(False, True, True))
    inputs = _inputs("neural-hmm")
    with pytest.raises(ValueError, match="allowed_ends or end_potential"):
        hf.predictive_nll(model(inputs, training=False), inputs["mask"])


# ---------------------------------------------------------------------
# state usage
# ---------------------------------------------------------------------


@pytest.mark.parametrize("k", [3, 8, 20])
def test_a_state_is_in_use_from_a_tenth_of_a_uniform_share(k):
    threshold = 0.1 / k
    share = np.full(k, 1.0 / k)
    share[0] = threshold * (1 - 1e-6)
    share[1] = threshold * (1 + 1e-6)
    share[2] = hf.IN_USE_FRACTION / k
    in_use = hf.states_in_use(share)
    assert in_use.shape == (k,) and in_use.dtype == bool
    assert not in_use[0]
    assert in_use[1]
    assert in_use[2]  # "at least": the threshold itself counts


def test_the_occupancy_share_counts_valid_steps_only():
    posteriors = np.zeros((2, 3, 2))
    posteriors[0] = [[1.0, 0.0], [0.25, 0.75], [0.5, 0.5]]
    posteriors[1] = [[0.0, 1.0], [9.0, 9.0], [9.0, 9.0]]  # the last two are padding
    mask = np.array([[1, 1, 1], [1, 0, 0]])
    np.testing.assert_allclose(hf.occupancy_share(posteriors, mask), [1.75 / 4, 2.25 / 4], rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="at least one valid step"):
        hf.occupancy_share(posteriors, np.zeros_like(mask))


def test_top_states_orders_by_share_and_keeps_the_lower_index_on_a_tie():
    share = np.array([0.1, 0.4, 0.1, 0.3, 0.1])
    assert hf.top_states(share, 4).tolist() == [1, 3, 0, 2]
    assert hf.top_states(share, 16).tolist() == [1, 3, 0, 2, 4]


def test_the_mean_row_entropy_of_known_rows():
    matrix = np.array([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0]])
    assert hf.mean_row_entropy(matrix) == pytest.approx((np.log(3) + np.log(2)) / 3, abs=1e-15)


def test_run_lengths_split_at_state_changes_sequence_ends_and_padding():
    paths = np.array([
        [0, 0, 1, 1, 1, 0],
        [0, 0, 0, 2, -1, -1],   # starts in the state the row above ended in
        [-1, -1, -1, -1, -1, -1],
        [2, 2, 2, 2, 2, 2],
    ])
    states, lengths = hf.run_lengths(paths, paths >= 0)
    assert states.tolist() == [0, 1, 0, 0, 2, 2]
    assert lengths.tolist() == [2, 3, 1, 3, 1, 6]


# ---------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------

N_SAMPLES = 20_000
SAMPLE_STEPS = 6
# Deliberately asymmetric: A differs from its transpose by more than 0.3 in several entries.
PI = np.array([0.6, 0.3, 0.1])
A = np.array([[0.70, 0.25, 0.05],
              [0.10, 0.50, 0.40],
              [0.45, 0.05, 0.50]])


def _known_hmm(obs_type):
    """A ``neural-hmm`` with K=3 whose start and transition logits are those of PI and A."""
    model = _unbuilt("neural-hmm", obs_type)
    model(_inputs("neural-hmm", obs_type), training=False)
    rng = np.random.default_rng(2)
    for weight in model.emission.trainable_weights:
        weight.assign(rng.normal(0.0, 0.8, size=weight.shape).astype(weight.dtype))
    model.transition.pi_logits.assign(np.log(PI).astype("float32"))
    model.transition.transition_logits.assign(np.log(A).astype("float32"))
    inputs = _inputs("neural-hmm", obs_type, lengths=(SAMPLE_STEPS,) * N_SAMPLES, steps=SAMPLE_STEPS)
    return model, inputs


def _assert_frequencies(counts, probabilities, what):
    """Observed counts of one categorical draw agree with ``probabilities`` within 5 SE."""
    total = counts.sum()
    error = 5.0 * np.sqrt(probabilities * (1.0 - probabilities) / total)
    deviation = np.abs(counts / total - probabilities)
    assert (deviation < error).all(), f"{what}: {counts / total} against {probabilities}, 5 SE {error}"


def test_categorical_samples_have_the_models_start_transition_and_emission_frequencies():
    model, inputs = _known_hmm("categorical")
    outputs = model(inputs, training=False)
    pi = np.exp(_np(outputs["log_pi"])[0].astype(np.float64))
    transition = np.exp(_np(outputs["log_A"])[0, 1].astype(np.float64))
    np.testing.assert_allclose(pi, PI, rtol=0, atol=1e-6)
    np.testing.assert_allclose(transition, A, rtol=0, atol=1e-6)
    first = {key: value[:1] for key, value in inputs.items()}
    probs = _np(model.emission_parameters(first)["probs"])[0, 0].astype(np.float64)
    assert np.abs(probs[:, None] - probs[None]).max(axis=-1)[~np.eye(K, dtype=bool)].min() > 0.1

    obs, states = hf.sample_sequences(model, inputs, np.random.default_rng(7))
    assert obs.shape == states.shape == (N_SAMPLES, SAMPLE_STEPS)
    _assert_frequencies(np.bincount(states[:, 0], minlength=K), pi, "z_0")
    source, destination = states[:, :-1].ravel(), states[:, 1:].ravel()
    for i in range(K):
        _assert_frequencies(np.bincount(destination[source == i], minlength=K), transition[i], f"row {i} of A")
    for k in range(K):
        _assert_frequencies(np.bincount(obs[states == k], minlength=V), probs[k], f"x_t given z_t = {k}")


def test_gaussian_samples_have_the_models_per_state_mean_and_standard_deviation():
    model, inputs = _known_hmm("gaussian")
    first = {key: value[:1] for key, value in inputs.items()}
    params = model.emission_parameters(first)
    mean = _np(params["mean"])[0, 0].astype(np.float64)
    scale = _np(params["scale"])[0, 0].astype(np.float64)

    obs, states = hf.sample_sequences(model, inputs, np.random.default_rng(8))
    assert obs.dtype == np.float32 and obs.shape == (N_SAMPLES, SAMPLE_STEPS, D)
    for k in range(K):
        x = obs[states == k].astype(np.float64)
        n = len(x)
        assert n > 1000
        assert (np.abs(x.mean(axis=0) - mean[k]) < 5.0 * scale[k] / np.sqrt(n)).all(), f"mean of state {k}"
        assert (np.abs(x.std(axis=0) - scale[k]) < 5.0 * scale[k] / np.sqrt(2 * n)).all(), f"std of state {k}"


def test_poisson_samples_have_the_models_per_state_rate():
    model, inputs = _known_hmm("poisson")
    first = {key: value[:1] for key, value in inputs.items()}
    rate = _np(model.emission_parameters(first)["rate"])[0, 0].astype(np.float64)
    obs, states = hf.sample_sequences(model, inputs, np.random.default_rng(9))
    for k in range(K):
        x = obs[states == k].astype(np.float64)
        assert (np.abs(x.mean(axis=0) - rate[k]) < 5.0 * np.sqrt(rate[k] / len(x))).all(), f"rate of state {k}"


@pytest.mark.parametrize("obs_type", OBS_TYPE_NAMES)
@pytest.mark.parametrize("variant", GENERATIVE)
def test_a_sample_has_the_shape_of_the_inputs_and_does_not_read_their_values(variant, obs_type):
    model = _model(variant, obs_type)
    inputs = _inputs(variant, obs_type, seed=3)
    obs, states = hf.sample_sequences(model, inputs, np.random.default_rng(4))
    valid = inputs["mask"] > 0
    assert obs.shape == inputs["obs"].shape and obs.dtype == inputs["obs"].dtype
    assert (states[~valid] == -1).all() and (obs[~valid] == 0).all()
    assert ((states[valid] >= 0) & (states[valid] < K)).all()
    other = {**inputs, "obs": _inputs(variant, obs_type, seed=99)["obs"]}
    assert not np.array_equal(other["obs"], inputs["obs"])
    again_obs, again_states = hf.sample_sequences(model, other, np.random.default_rng(4))
    assert np.array_equal(again_obs, obs) and np.array_equal(again_states, states)


def test_the_one_pass_rule_covers_exactly_the_presets_whose_potentials_do_not_read_x():
    covered = {name for name in GENERATIVE if hf.one_pass_suffices(_unbuilt(name))}
    assert covered == {"neural-hmm", "io-hmm"}


@pytest.mark.parametrize("obs_type", OBS_TYPE_NAMES)
@pytest.mark.parametrize("variant", ["neural-hmm", "io-hmm"])
def test_one_pass_gives_the_draws_of_one_pass_per_step(variant, obs_type, monkeypatch):
    model = _model(variant, obs_type)
    inputs = _inputs(variant, obs_type, lengths=(T,) * 32)
    obs, states = hf.sample_sequences(model, inputs, np.random.default_rng(6))
    monkeypatch.setattr(hf, "one_pass_suffices", lambda _: False)
    stepped_obs, stepped_states = hf.sample_sequences(model, inputs, np.random.default_rng(6))
    assert np.array_equal(stepped_states, states)
    assert np.array_equal(stepped_obs, obs)


class _CallCounter:
    """A model with its forward calls and its accessor calls counted."""

    def __init__(self, model):
        self.model = model
        self.calls = 0
        self.accessor_calls = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, *args, **kwargs):
        assert kwargs == {"training": False}
        self.calls += 1
        return self.model(*args, **kwargs)

    def emission_parameters(self, inputs):
        self.accessor_calls += 1
        return self.model.emission_parameters(inputs)


@pytest.mark.parametrize("variant,passes", [
    ("neural-hmm", 1), ("io-hmm", 1),
    ("autoregressive-neural-hmm", T), ("left-to-right-segmenter", T), ("context-transition-hmm", T),
])
def test_the_sampler_runs_the_model_once_or_once_per_step(variant, passes):
    spy = _CallCounter(_model(variant))
    hf.sample_sequences(spy, _inputs(variant), np.random.default_rng(0))
    assert (spy.calls, spy.accessor_calls) == (passes, passes)


@pytest.mark.parametrize("variant", ["autoregressive-neural-hmm", "context-transition-hmm"])
def test_the_sampler_conditions_each_step_on_the_observations_it_drew_before(variant):
    """The batch of pass ``t`` holds the final samples before ``t`` and nothing from ``t`` on."""
    seen = []

    class _Recorder(_CallCounter):
        def __call__(self, batch, **kwargs):
            seen.append(batch["obs"].copy())
            return super().__call__(batch, **kwargs)

    obs, _ = hf.sample_sequences(_Recorder(_model(variant)), _inputs(variant), np.random.default_rng(1))
    assert len(seen) == T
    for t, buffer in enumerate(seen):
        assert np.array_equal(buffer[:, :t], obs[:, :t]), t
        assert (buffer[:, t:] == 0).all(), t


def test_the_sampler_refuses_a_discriminative_model():
    with pytest.raises(ValueError, match="mode='generative'"):
        hf.sample_sequences(_unbuilt("neural-crf-tagger"), _inputs("neural-crf-tagger"), np.random.default_rng(0))


def test_the_sampler_refuses_end_potentials():
    model = _model("neural-hmm", allowed_ends=(False, True, True))
    with pytest.raises(ValueError, match="allowed_ends or end_potential"):
        hf.sample_sequences(model, _inputs("neural-hmm"), np.random.default_rng(0))


def test_state_paths_follow_the_given_lengths_and_never_take_a_forbidden_move():
    banded = np.array([[0.6, 0.4, 0.0], [0.0, 0.7, 0.3], [0.0, 0.0, 1.0]])
    lengths = np.random.default_rng(0).integers(0, 30, size=500)
    paths = hf.sample_state_paths(np.array([1.0, 0.0, 0.0]), banded, lengths, np.random.default_rng(1))
    valid = np.arange(paths.shape[1])[None, :] < lengths[:, None]
    assert paths.shape == (500, lengths.max())
    assert np.array_equal(paths >= 0, valid)
    assert (paths[lengths > 0, 0] == 0).all()
    steps = (paths[:, 1:] - paths[:, :-1])[valid[:, 1:]]
    assert set(steps.tolist()) == {0, 1}


# ---------------------------------------------------------------------
# dwell law
# ---------------------------------------------------------------------


def _mean_and_se(values):
    return values.mean(), values.std() / np.sqrt(len(values))


def test_the_dwell_law_of_long_sequences_is_one_over_one_minus_the_self_loop():
    stay = np.array([0.9, 0.7, 0.5])
    matrix = np.where(np.eye(3, dtype=bool), stay[:, None], (1.0 - stay[:, None]) / 2)
    states, lengths = hf.dwell_law(np.full(3, 1 / 3), matrix, np.full(100, 20_000), np.random.default_rng(3))
    for k in range(3):
        mean, se = _mean_and_se(lengths[states == k])
        assert abs(mean - 1.0 / (1.0 - stay[k])) < 5.0 * se, f"state {k}: {mean} +- {se}"


def test_the_dwell_law_is_cut_like_the_runs_of_a_split_of_the_same_hmm():
    split = data.sample_splits(
        # Enough sequences that a simulation run to the full 50 steps (mean run length
        # about 0.5 longer) falls outside 5 standard errors.
        {"test": 40_000}, seed=5, seq_len=50, min_seq_len=25, n_states=4, obs_type="gaussian",
        obs_dim=2, separation=4.0, stay_prob=0.9,
    )["test"]
    hmm = split.true_hmm
    law_states, law_lengths = hf.dwell_law(hmm.pi, hmm.transition, split.mask.sum(axis=1), np.random.default_rng(11))
    true_states, true_lengths = hf.run_lengths(split.states, split.mask)
    for k in range(4):
        law_mean, law_se = _mean_and_se(law_lengths[law_states == k])
        true_mean, true_se = _mean_and_se(true_lengths[true_states == k])
        assert abs(law_mean - true_mean) < 5.0 * np.hypot(law_se, true_se), f"state {k}"
        # Control: the uncut mean run length, 10, is far outside the same interval.
        assert abs(1.0 / (1.0 - hmm.transition[k, k]) - true_mean) > 5.0 * np.hypot(law_se, true_se), f"state {k}"


# ---------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------

GRID = np.array([(r, c) for r in range(4) for c in range(5)], dtype=float)
GRID_LENGTHS = np.where(np.abs(GRID[:, None] - GRID[None]).sum(axis=-1) == 1, 1.0, np.inf)
#: 5 times the Procrustes disparity measured on the grid when the test was written (1.612e-4).
GRID_BOUND = 5 * 1.612e-4


def _shuffled_edges(lengths, seed, swaps=200):
    """The graph after ``swaps`` double edge swaps: same degrees, other neighbours."""
    rng = np.random.default_rng(seed)
    edges = [tuple(edge) for edge in np.argwhere(np.triu(np.isfinite(lengths), 1))]
    present = {frozenset(edge) for edge in edges}
    done = 0
    while done < swaps:
        i, j = rng.choice(len(edges), 2, replace=False)
        (a, b), (c, d) = edges[i], edges[j]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4 or frozenset((a, d)) in present or frozenset((c, b)) in present:
            continue
        present -= {frozenset((a, b)), frozenset((c, d))}
        present |= {frozenset((a, d)), frozenset((c, b))}
        edges[i], edges[j] = (a, d), (c, b)
        done += 1
    out = np.full_like(lengths, np.inf)
    for a, b in edges:
        out[a, b] = out[b, a] = 1.0
    return out


def test_the_layout_of_a_grid_graph_is_the_grid():
    assert procrustes(GRID, hf.kamada_kawai_layout(GRID_LENGTHS))[2] < GRID_BOUND


@pytest.mark.parametrize("seed", range(3))
def test_the_layout_of_a_graph_with_the_same_degrees_and_other_edges_is_not_the_grid(seed):
    shuffled = _shuffled_edges(GRID_LENGTHS, seed)
    assert np.array_equal(np.isfinite(shuffled).sum(axis=0), np.isfinite(GRID_LENGTHS).sum(axis=0))
    assert procrustes(GRID, hf.kamada_kawai_layout(shuffled))[2] > GRID_BOUND


def test_nodes_with_the_same_neighbourhood_are_separated_by_the_layout(monkeypatch):
    lengths = np.full((22, 22), np.inf)
    lengths[:20, :20] = GRID_LENGTHS
    for twin in (20, 21):
        lengths[twin, 0] = lengths[0, twin] = 1.0
    distances = hf._graph_distances(lengths)
    classical = hf._classical_mds

    def coincident(d):
        # Classical scaling puts the two nodes on one point up to rounding; make it exact,
        # so that the test does not depend on the rounding of this BLAS build.
        points = classical(d)
        assert np.linalg.norm(points[20] - points[21]) < 1e-6
        points[21] = points[20]
        return points

    monkeypatch.setattr(hf, "_classical_mds", coincident)
    points = hf.kamada_kawai_layout(lengths)
    start_stress, _ = hf._stress(hf._layout_start(distances, 0).ravel(), distances)
    final_stress, _ = hf._stress(points.ravel(), distances)
    assert final_stress < start_stress
    assert np.linalg.norm(points[20] - points[21]) > 0.5


def test_the_stress_gradient_is_the_derivative_of_the_stress():
    distances = hf._graph_distances(GRID_LENGTHS)
    flat = np.random.default_rng(0).normal(size=40)
    _, gradient = hf._stress(flat, distances)
    step = 1e-6
    numeric = np.array([
        (hf._stress(flat + step * e, distances)[0] - hf._stress(flat - step * e, distances)[0]) / (2 * step)
        for e in np.eye(40)
    ])
    np.testing.assert_allclose(gradient, numeric, rtol=0, atol=1e-5)


def test_the_layout_is_the_same_for_the_same_seed():
    assert np.array_equal(hf.kamada_kawai_layout(GRID_LENGTHS, seed=4), hf.kamada_kawai_layout(GRID_LENGTHS, seed=4))


def test_graph_distances_use_the_shorter_direction_floor_zero_lengths_and_bridge_components():
    inf = np.inf
    lengths = np.array([[5.0, 2.0, inf, inf],
                        [1.0, inf, 0.0, inf],
                        [inf, inf, inf, inf],
                        [inf, inf, inf, inf]])
    floor = hf.MIN_EDGE_LENGTH
    far = 1.0 + floor + 1.0
    expected = np.array([[0.0, 1.0, 1.0 + floor, far],
                         [1.0, 0.0, floor, far],
                         [1.0 + floor, floor, 0.0, far],
                         [far, far, far, 0.0]])
    np.testing.assert_allclose(hf._graph_distances(lengths), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_the_layout_of_a_tiny_or_edgeless_graph_is_finite(n):
    points = hf.kamada_kawai_layout(np.full((n, n), np.inf))
    assert points.shape == (n, 2) and np.isfinite(points).all()


@pytest.mark.parametrize("lengths,match", [
    (np.ones((2, 3)), "square"), (np.array([[np.inf, -1.0], [-1.0, np.inf]]), "non-negative"),
    (np.array([[np.inf, np.nan], [np.nan, np.inf]]), "non-negative"),
])
def test_the_layout_refuses_lengths_that_are_not_edge_lengths(lengths, match):
    with pytest.raises(ValueError, match=match):
        hf.kamada_kawai_layout(lengths)


def test_align_layout_undoes_a_rotation_reflection_scale_and_shift():
    angle = 0.7
    frame = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ np.diag([1.0, -1.0])
    moved = 3.5 * GRID @ frame + np.array([10.0, -4.0])
    np.testing.assert_allclose(hf.align_layout(moved, GRID), GRID, rtol=0, atol=1e-10)


def test_align_layout_sends_coincident_points_to_the_target_centroid():
    aligned = hf.align_layout(np.ones((20, 2)), GRID)
    np.testing.assert_allclose(aligned, np.broadcast_to(GRID.mean(axis=0), (20, 2)), rtol=0, atol=1e-15)


# ---------------------------------------------------------------------
# colors
# ---------------------------------------------------------------------


def test_no_state_color_is_grey_and_no_two_are_equal():
    colors = hf.state_colors(40)
    assert colors.shape == (40, 3)
    assert (colors.max(axis=1) - colors.min(axis=1)).min() > 0.1
    assert len({tuple(c) for c in colors.round(6).tolist()}) == 40


@pytest.mark.parametrize("n", [0, 3, 9, 10, 18, 19])
def test_a_state_keeps_its_color_whatever_the_number_of_states(n):
    assert np.array_equal(hf.state_colors(n), hf.state_colors(40)[:n])


# ---------------------------------------------------------------------
# applicability
# ---------------------------------------------------------------------

_ALL = {
    "state_graph": None, "state_cards": None, "state_cards.emission": None, "beliefs": None,
    "beliefs.filtering": None, "state_usage": None, "state_usage.dwell_law": None, "generated": None,
    "surprise": None, "training_dashboard": None, "per_epoch": None, "state_graph.gif": None,
}
_VARYING = "transition='input_dependent': the self-loop varies per step, so no one geometric law holds"
MATRIX = {
    "neural-hmm": _ALL,
    "autoregressive-neural-hmm": _ALL,
    "left-to-right-segmenter": _ALL,
    "context-transition-hmm": {**_ALL, "state_usage.dwell_law": _VARYING},
    "io-hmm": {**_ALL, "state_usage.dwell_law": _VARYING},
    "neural-crf-tagger": {
        **_ALL,
        "state_cards.emission": "mode='discriminative' scores states with potentials and has no emission density",
        "beliefs.filtering": "mode='discriminative' encodes the whole sequence, so no belief reads x_0..x_t only",
        "state_usage.dwell_law": "mode='discriminative' has transition potentials, not transition probabilities",
        "generated": "mode='discriminative' models p(y | x) and has no p(x) to sample from",
        "surprise": "mode='discriminative' models p(y | x) and has no p(x_t | x_<t)",
    },
}


def test_the_applicability_matrix_names_every_preset():
    assert sorted(MATRIX) == PRESETS


@pytest.mark.parametrize("variant", PRESETS)
def test_the_applicability_of_a_preset_is_the_planned_row(variant):
    assert hf.applicability(_unbuilt(variant)) == MATRIX[variant]


# ---------------------------------------------------------------------
# snapshots and measurements
# ---------------------------------------------------------------------


def _split(variant, sequences=40):
    return data.sample_splits(
        {"val": sequences}, seed=3, seq_len=12, min_seq_len=5, n_states=K, obs_type="gaussian",
        obs_dim=D, separation=2.0, stay_prob=0.8, input_dim=U if variant == "io-hmm" else None,
    )["val"]


@pytest.mark.parametrize("variant", ["neural-hmm", "autoregressive-neural-hmm", "left-to-right-segmenter"])
def test_a_snapshot_holds_the_transition_matrix_the_trainer_evaluates(variant):
    model, split = _model(variant), _split(variant)
    snapshot = hf.epoch_snapshot(model, train_nhmm._inputs(split))
    expected = train_nhmm.evaluate(model, split, batch_size=len(split.obs))["transition"]
    assert np.abs(expected - expected.T).max() > 1e-3  # a transposed matrix would not pass
    np.testing.assert_allclose(snapshot["transition"], expected, rtol=0, atol=1e-12)
    entropy = -np.where(expected > 0, expected * np.log(np.where(expected > 0, expected, 1.0)), 0.0).sum(axis=1)
    assert snapshot["row_entropy"] == pytest.approx(entropy.mean(), abs=1e-12)


@pytest.mark.parametrize("variant", PRESETS)
def test_a_snapshot_occupancy_is_the_models_posteriors_over_the_valid_steps(variant):
    model, split = _model(variant), _split(variant)
    inputs = train_nhmm._inputs(split)
    posteriors = _np(model.posteriors(inputs)).astype(np.float64)
    expected = posteriors[split.mask > 0].sum(axis=0) / split.mask.sum()
    assert expected.sum() == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(hf.epoch_snapshot(model, inputs)["occupancy"], expected, rtol=0, atol=1e-12)


def test_a_snapshot_leaves_the_weights_as_they_were():
    model, split = _model("autoregressive-neural-hmm", dropout_rate=0.5), _split("autoregressive-neural-hmm")
    before = [weight.copy() for weight in model.get_weights()]
    seeds = [_np(v).copy() for v in model.non_trainable_variables]
    first = hf.epoch_snapshot(model, train_nhmm._inputs(split))
    second = hf.epoch_snapshot(model, train_nhmm._inputs(split))
    assert np.array_equal(first["occupancy"], second["occupancy"])  # no dropout was applied
    assert all(np.array_equal(a, b) for a, b in zip(before, model.get_weights()))
    assert all(np.array_equal(a, _np(b)) for a, b in zip(seeds, model.non_trainable_variables))


def _contained(figures, viz_dir, reasons):
    """The runner a snapshot callback needs: the trainer's own."""
    return train_nhmm.render_figures(figures, viz_dir, reasons)


@pytest.mark.parametrize("frequency,expected", [
    (1, [1, 2, 3, 4, 5, 6, 7]), (2, [1, 2, 4, 6]), (3, [1, 3, 6]), (7, [1, 7]), (8, [1]),
])
def test_the_snapshot_callback_records_epoch_one_and_every_multiple(tmp_path, monkeypatch, frequency, expected):
    monkeypatch.setattr(hf, "epoch_snapshot", lambda model, inputs: {"occupancy": np.ones(K) / K})
    callback, snapshots, failures = hf.snapshot_callback(None, {}, frequency, _contained, tmp_path)
    for epoch in range(7):
        callback.on_epoch_end(epoch, {"loss": 9.0, "val_loss": epoch + 0.5})
    assert [s["epoch"] for s in snapshots] == expected and failures == {}
    assert [s["val_nll"] for s in snapshots] == [e - 0.5 for e in expected]


def test_the_snapshot_callback_records_nothing_after_its_first_failure(tmp_path, monkeypatch):
    calls = []

    def snapshot(model, inputs):
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("second snapshot")
        return {}

    monkeypatch.setattr(hf, "epoch_snapshot", snapshot)
    callback, snapshots, failures = hf.snapshot_callback(None, {}, 1, _contained, tmp_path)
    for epoch in range(5):
        callback.on_epoch_end(epoch, {"val_loss": 1.0})
    assert len(calls) == 2 and [s["epoch"] for s in snapshots] == [1]
    assert failures == {"per_epoch": "RuntimeError: second snapshot"}


def test_the_snapshot_callback_has_no_hook_at_the_end_of_training(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(hf, "epoch_snapshot", lambda model, inputs: calls.append(None) or {})
    callback, _, _ = hf.snapshot_callback(None, {}, 1, _contained, tmp_path)
    callback.on_train_begin({})
    callback.on_train_end({})
    assert calls == []


@pytest.mark.parametrize("frequency", [0, -1])
def test_the_snapshot_callback_refuses_a_frequency_below_one(tmp_path, frequency):
    with pytest.raises(ValueError, match="at least 1"):
        hf.snapshot_callback(None, {}, frequency, _contained, tmp_path)


def _seed_states(model):
    """The states of the seed generators the model's dropout layers draw from."""
    return [_np(v).copy() for v in model.variables if "seed_generator" in v.path]


def test_a_fit_with_dropout_is_the_same_with_the_snapshot_callback(tmp_path):
    """A forward pass in training mode would advance the dropout generators and move the fit."""
    split = _split("autoregressive-neural-hmm", sequences=12)
    inputs = train_nhmm._inputs(split)
    results = []
    for with_hook in (False, True):
        keras.utils.set_random_seed(5)
        model = _unbuilt("autoregressive-neural-hmm", dropout_rate=0.5)
        keras.utils.set_random_seed(5)
        model(inputs, training=False)
        model.compile(optimizer=keras.optimizers.Adam(1e-2))
        callbacks, seen = [], []
        if with_hook:
            hook, snapshots, failures = hf.snapshot_callback(model, inputs, 1, _contained, tmp_path)

            def around(epoch, logs, hook=hook, model=model):
                before = _seed_states(model)
                global_numpy = np.random.get_state()[1].copy()
                hook.on_epoch_end(epoch, logs)
                after = _seed_states(model)
                assert len(before) == len(after) > 0
                seen.append(all(np.array_equal(a, b) for a, b in zip(before, after))
                            and np.array_equal(global_numpy, np.random.get_state()[1]))

            callbacks = [keras.callbacks.LambdaCallback(on_epoch_end=around)]
        history = model.fit(inputs, validation_data=(inputs,), epochs=3, batch_size=4, shuffle=False,
                            callbacks=callbacks, verbose=0).history
        results.append((history, model.get_weights()))
        if with_hook:
            assert failures == {} and len(snapshots) == 3
            assert seen == [True] * 3, "a snapshot advanced a random generator"
    (history_off, weights_off), (history_on, weights_on) = results
    assert history_on == history_off
    assert all(np.array_equal(a, b) for a, b in zip(weights_off, weights_on))


def _measured(variant):
    model, split = _model(variant), _split(variant)
    scores = train_nhmm.evaluate(model, split, batch_size=16)
    measured = hf.measure(
        model, train_nhmm._inputs(split), states=split.states, path=scores["path"],
        log_likelihood=scores["log_likelihood"], batch_size=16, seed=4,
    )
    return model, split, scores, measured


@pytest.mark.parametrize("variant", PRESETS)
def test_measure_agrees_with_the_model_and_the_trainer(variant):
    model, split, scores, measured = _measured(variant)
    inputs = train_nhmm._inputs(split)
    valid = split.mask > 0
    steps = split.mask.sum(axis=1)

    assert measured["applicability"] == MATRIX[variant]
    np.testing.assert_array_equal(measured["lengths"], steps)
    np.testing.assert_allclose(measured["nll_per_sequence"], -scores["log_likelihood"] / steps, rtol=0, atol=1e-12)
    np.testing.assert_allclose(measured["posteriors"], _np(model.posteriors(inputs)), rtol=0, atol=1e-6)
    np.testing.assert_allclose(measured["transition"], scores["transition"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        measured["occupancy"], measured["posteriors"].astype(np.float64)[valid].sum(axis=0) / steps.sum(),
        rtol=0, atol=1e-12,
    )
    assert np.array_equal(measured["in_use"], measured["occupancy"] >= 0.1 / K)
    pi = np.exp(_np(model(inputs, training=False)["log_pi"]).astype(np.float64)).mean(axis=0)
    np.testing.assert_allclose(measured["start"], pi, rtol=0, atol=1e-6)
    for key, paths in (("viterbi_runs", scores["path"]), ("true_runs", split.states)):
        for got, want in zip(measured[key], hf.run_lengths(paths, valid)):
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("variant", PRESETS)
def test_measure_leaves_out_exactly_the_parts_that_do_not_apply(variant):
    model, split, _, measured = _measured(variant)
    inputs = train_nhmm._inputs(split)
    valid = split.mask > 0
    row = MATRIX[variant]

    if row["state_usage.dwell_law"] is None:
        want = hf.dwell_law(measured["start"], measured["transition"], measured["lengths"],
                            np.random.default_rng([4, 1]))
        for got, expected in zip(measured["law_runs"], want):
            np.testing.assert_array_equal(got, expected)
    else:
        assert measured["law_runs"] is None

    if row["beliefs.filtering"] is None:
        filtering = measured["filtering"]
        np.testing.assert_allclose(filtering[valid].sum(axis=-1), 1.0, rtol=0, atol=1e-9)
        assert (~valid).any() and (filtering[~valid] == 0).all()
        np.testing.assert_allclose(
            np.nansum(measured["step_nll"], axis=1), -_np(model.log_likelihood(inputs)), rtol=0, atol=1e-4,
        )
    else:
        assert measured["filtering"] is None and measured["step_nll"] is None

    if row["state_cards.emission"] is None:
        params = model.emission_parameters(inputs)
        assert set(measured["emission"]) == set(params) == {"mean", "scale"}
        gamma = _np(model.posteriors(inputs)).astype(np.float64)[valid][:, :, None]
        for name, value in params.items():
            np.testing.assert_allclose(
                measured["emission"][name],
                (gamma * _np(value).astype(np.float64)[valid]).sum(axis=0) / gamma.sum(axis=0), rtol=0, atol=1e-6,
            )
    else:
        assert measured["emission"] is None

    if row["generated"] is None:
        conditioning = {key: value[:12] for key, value in inputs.items()}
        obs, states = hf.sample_sequences(model, conditioning, np.random.default_rng([4, 2]))
        generated = hf.generate(model, inputs, 4, 12)
        assert np.array_equal(generated["obs"], obs)
        assert np.array_equal(generated["states"], states)
        assert np.array_equal(generated["mask"], valid[:12])
    else:
        with pytest.raises(ValueError, match="mode='generative'"):
            hf.generate(model, inputs, 4, 12)


@pytest.mark.parametrize("obs_type", ["gaussian", "categorical"])
@pytest.mark.parametrize("variant", ["autoregressive-neural-hmm", "left-to-right-segmenter"])
def test_the_cards_weight_each_steps_emission_by_the_states_posterior(variant, obs_type):
    """Where the emission reads x_<t, a step says little about a state that hardly occurs in it."""
    model = _model(variant, obs_type)
    inputs = _inputs(variant, obs_type)
    valid = inputs["mask"] > 0
    measured = hf.measure(
        model, inputs, states=np.where(valid, 0, -1), path=np.where(valid, 0, -1),
        log_likelihood=_np(model.log_likelihood(inputs)), batch_size=3,
    )
    gamma = _np(model.posteriors(inputs)).astype(np.float64)
    params = {name: _np(value).astype(np.float64) for name, value in model.emission_parameters(inputs).items()}
    weighted, unweighted = {}, {}
    for name, value in params.items():
        weighted[name], unweighted[name] = np.zeros(value.shape[2:]), np.zeros(value.shape[2:])
        for state in range(K):
            total = mass = 0.0
            for n, t in zip(*np.nonzero(valid)):
                total = total + gamma[n, t, state] * value[n, t, state]
                mass += gamma[n, t, state]
                unweighted[name][state] += value[n, t, state] / valid.sum()
            weighted[name][state] = total / mass

    assert set(measured["emission"]) == set(params)
    for name in params:
        np.testing.assert_allclose(measured["emission"][name], weighted[name], rtol=0, atol=1e-5, err_msg=name)

    if obs_type == "categorical":
        true = {"probs": np.tile(np.eye(V)[0], (K, 1))}  # the error of a state is 1 - p(symbol 0)

        def errors_of(found):
            return 0.5 * np.abs(found["probs"] - true["probs"]).sum(axis=-1)
    else:
        true = {"mean": np.zeros((K, D)), "scale": np.ones((K, D))}

        def errors_of(found):
            return np.abs(found["mean"]).max(axis=-1)

    in_use = measured["occupancy"] >= 0.1 / K
    want = errors_of(weighted)[in_use].max()
    # Without this gap (50 times the tolerance below) the fixture could not tell the two means apart.
    assert np.abs(errors_of(weighted) - errors_of(unweighted))[in_use].max() > 5e-4
    numbers = hf.state_cards_numbers(measured["occupancy"], measured["transition"], measured["emission"], true, None)
    np.testing.assert_allclose(numbers["emission_error_per_state"], errors_of(weighted), rtol=0, atol=1e-5)
    assert numbers["emission_error"] == pytest.approx(want, abs=1e-5)
    assert f": {want:.3f} (" in hf.state_cards_title(numbers)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_state_with_no_posterior_mass_gets_the_plain_mean_on_its_card():
    """One-step sequences of a chain that starts in state 0: the other states have no weight."""
    model = _model("left-to-right-segmenter")
    inputs = _inputs("left-to-right-segmenter", lengths=(1, 1, 1, 1))
    valid = inputs["mask"] > 0
    assert (_np(model.posteriors(inputs))[valid][:, 1:] == 0).all()
    measured = hf.measure(
        model, inputs, states=np.where(valid, 0, -1), path=np.where(valid, 0, -1),
        log_likelihood=_np(model.log_likelihood(inputs)),
    )
    for name, value in model.emission_parameters(inputs).items():
        plain = _np(value).astype(np.float64)[valid].mean(axis=0)
        np.testing.assert_allclose(measured["emission"][name], plain, rtol=0, atol=1e-6, err_msg=name)


# ---------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------


@pytest.fixture
def closed_figures(monkeypatch):
    """The figures a renderer closed, kept so that a test can read what was drawn."""
    seen = []
    close = plt.close

    def keep(figure):
        seen.append(figure)
        close(figure)

    monkeypatch.setattr(plt, "close", keep)
    return seen


def _chain(k, stay=0.6):
    """A ring: stay, or move to the next state. Every other transition is exactly 0."""
    return stay * np.eye(k) + (1.0 - stay) * np.roll(np.eye(k), 1, axis=1)


def _shares(k):
    share = np.random.default_rng(7).permutation(np.arange(1.0, k + 1.0))
    return share / share.sum()


def test_the_state_graph_of_twenty_states_draws_the_sixteen_largest_and_says_so(tmp_path, closed_figures):
    share = _shares(20)
    numbers = hf.state_graph_numbers(share)
    assert numbers["states_drawn"] == sorted(np.argsort(-share)[:16].tolist())
    title = hf.state_graph_title(numbers)
    assert title.endswith("states in use\ntop 16 of 20 states by occupancy")
    out = tmp_path / "graph.png"
    hf.plot_state_graph(out, title, numbers, _chain(20), _chain(20, 0.8), share, potentials=False)
    assert out.stat().st_size > 0
    (figure,) = closed_figures
    assert figure._suptitle.get_text() == title
    for ax in figure.axes:
        assert sum(isinstance(p, matplotlib.patches.Circle) for p in ax.patches) == 16


@pytest.mark.parametrize("nodes,solid,faint", [(3, 3, 0), (10, 10, 0)])
def test_an_exactly_zero_transition_is_no_edge(tmp_path, closed_figures, nodes, solid, faint):
    share = np.full(nodes, 1.0 / nodes)
    numbers = hf.state_graph_numbers(share)
    hf.plot_state_graph(tmp_path / "g.png", "t", numbers, _chain(nodes), _chain(nodes), share, potentials=False)
    for ax in closed_figures[0].axes:
        arrows = [p for p in ax.patches if isinstance(p, matplotlib.patches.FancyArrowPatch)]
        assert len(arrows) == solid + faint


def test_an_edge_below_the_threshold_is_dotted(tmp_path, closed_figures):
    matrix = np.array([[0.90, 0.07, 0.03], [0.04, 0.90, 0.06], [0.05, 0.049, 0.901]])
    share = np.full(3, 1.0 / 3)
    hf.plot_state_graph(tmp_path / "g.png", "t", hf.state_graph_numbers(share), matrix, matrix, share, False)
    arrows = [p for p in closed_figures[0].axes[0].patches if isinstance(p, matplotlib.patches.FancyArrowPatch)]
    solid = [a for a in arrows if a.get_linestyle() in ("-", "solid")]
    assert (len(solid), len(arrows)) == (int((matrix[~np.eye(3, dtype=bool)] >= 0.05).sum()), 6)


def test_a_state_with_no_edge_at_the_threshold_gets_its_largest_moves_dotted(tmp_path, closed_figures):
    k = 12
    flat = np.full((k, k), 0.1 / (k - 1))
    np.fill_diagonal(flat, 0.9)
    learned = flat.copy()
    learned[0, 1:] = 0.001
    learned[0, 7], learned[0, 4] = 0.040, 0.030  # distinct: the two largest, wherever they are
    learned[5, 6] = 0.2  # one move at the threshold: state 5 gets no dotted ones
    share = np.full(k, 1.0 / k)
    hf.plot_state_graph(tmp_path / "g.png", "t", hf.state_graph_numbers(share), learned, flat, share, False)
    (figure,) = closed_figures
    ring = {(i, (i + step) % k) for i in range(k) for step in (1, 2)}
    wanted = [{(i, j) for i, j in ring if i not in (0, 5)} | {(0, 7), (0, 4)}, ring]
    for ax, dotted in zip(figure.axes, wanted):
        nodes = [p.center for p in ax.patches if isinstance(p, matplotlib.patches.Circle)]
        drawn = {"solid": set(), "dotted": set()}
        for p in ax.patches:
            if isinstance(p, matplotlib.patches.FancyArrowPatch):
                ends = tuple(next(n for n, at in enumerate(nodes) if np.allclose(at, end)) for end in p._posA_posB)
                drawn["solid" if p.get_linestyle() in ("-", "solid") else "dotted"].add(ends)
        assert drawn == {"solid": {(5, 6)} if ax is figure.axes[0] else set(), "dotted": dotted}
        assert any("dotted: the 2 largest moves out of each state with none >= 0.05" in t.get_text() for t in ax.texts)


def _drawn_graph(points, matrix):
    """One graph drawn and laid out: ``(printed probabilities by text, arrows)``."""
    fig = plt.figure(figsize=(6.25, 6.25), dpi=hf.DPI)
    ax = fig.add_subplot()
    n = len(points)
    hf._draw_graph(ax, np.asarray(points), matrix, np.full(n, 1.0 / n), list(range(n)), hf.state_colors(n))
    fig.canvas.draw()
    labels = {t.get_text(): t.get_window_extent() for t in ax.texts if t.get_bbox_patch() is not None}
    arrows = [ax.transData.transform_path(p.get_path()).get_extents()
              for p in ax.patches if isinstance(p, matplotlib.patches.FancyArrowPatch)]
    plt.close(fig)
    return labels, arrows


def test_two_edges_that_cross_at_their_midpoints_keep_both_probabilities_readable():
    # The curve of 0 -> 1 and the curve of 2 -> 3 pass through one point halfway along.
    points = [[-1.0, 0.0], [1.0, 0.0], [-0.096, -0.76], [-0.096, 0.44]]
    matrix = np.diag([0.89, 1.0, 0.90, 1.0])
    matrix[0, 1], matrix[2, 3] = 0.11, 0.10
    labels, _ = _drawn_graph(points, matrix)
    assert set(labels) == {"0.11", "0.10"}
    assert not labels["0.11"].overlaps(labels["0.10"])


def test_the_probability_of_a_short_edge_does_not_cover_its_arrow():
    points = [[-1.0, 0.0], [-0.45, 0.0], [1.0, 0.6], [1.0, -0.6]]
    matrix = np.eye(4)
    matrix[0, 0], matrix[0, 1] = 0.85, 0.15
    labels, arrows = _drawn_graph(points, matrix)
    assert set(labels) == {"0.15"} and len(arrows) == 1
    assert not labels["0.15"].overlaps(arrows[0])


@pytest.mark.parametrize("potentials", [False, True])
def test_the_graph_caption_calls_potentials_potentials(tmp_path, closed_figures, potentials):
    share = np.full(3, 1.0 / 3)
    hf.plot_state_graph(tmp_path / "g.png", "t", hf.state_graph_numbers(share), _chain(3), _chain(3), share,
                        potentials=potentials)
    caption = closed_figures[0]._supxlabel.get_text()
    assert ("row softmax of the potentials" in caption) == potentials
    assert ("self-loop probability" in caption) == (not potentials)


def test_the_run_length_panels_have_whole_step_ticks_and_say_how_viterbi_is_colored(tmp_path, closed_figures):
    runs = {"Viterbi": (np.array([0, 0, 1, 1]), np.array([1, 4, 2, 3])),
            "true states": (np.array([0, 0, 1, 1]), np.array([2, 3, 1, 4]))}
    numbers = hf.state_usage_numbers(np.array([0.6, 0.4]), runs)
    hf.plot_state_usage(tmp_path / "usage.png", "t", numbers, runs)
    (figure,) = closed_figures
    for panel in figure.axes[1:]:
        ticks = panel.get_xticks()
        assert len(ticks) >= 2 and np.array_equal(ticks, np.round(ticks)), ticks
    (legend,) = figure.legends
    assert [text.get_text() for text in legend.get_texts()] == ["Viterbi, in the state's color", "true states"]


def test_the_simulated_chains_curve_has_the_color_of_no_state(tmp_path, closed_figures):
    k = 24
    runs = {name: (np.array([3, 3, 3]), np.array([1, 2, 4])) for name in hf._RUN_STYLES}
    share = np.full(k, 0.5 / (k - 1))
    share[3] = 0.5  # state 3 is tab10's red
    numbers = hf.state_usage_numbers(share, runs)
    hf.plot_state_usage(tmp_path / "usage.png", "title", numbers, runs)
    panel = next(ax for ax in closed_figures[-1].axes if ax.get_title().startswith("state 3:"))
    drawn = [np.array(matplotlib.colors.to_rgb(line.get_color())) for line in panel.lines]
    viterbi, _, simulated = drawn
    assert np.array_equal(viterbi, hf.state_colors(k)[3])
    assert np.ptp(simulated) == 0  # neutral
    assert np.linalg.norm(hf.state_colors(k) - simulated, axis=1).min() > 0.2


def test_the_layout_length_of_an_edge_is_the_negative_log_of_its_stronger_direction():
    matrix = np.array([[0.5, 0.5, 0.0], [0.2, 0.8, 0.0], [0.0, 0.0, 1.0]])
    lengths = hf.edge_lengths(matrix)
    assert lengths[0, 1] == lengths[1, 0] == pytest.approx(-np.log(0.5))
    assert np.isinf(lengths[0, 2]) and np.isinf(lengths[1, 2])


def test_the_state_cards_of_twenty_states_draw_the_eight_largest_and_say_so(tmp_path, closed_figures):
    share = _shares(20)
    rng = np.random.default_rng(1)
    emission = {"probs": rng.dirichlet(np.ones(5), size=20)}
    true = {"probs": rng.dirichlet(np.ones(5), size=20)}
    numbers = hf.state_cards_numbers(share, _chain(20), emission, true, None)
    title = hf.state_cards_title(numbers)
    assert numbers["states_drawn"] == np.argsort(-share)[:8].tolist()
    assert title.endswith("\ntop 8 of 20 states by occupancy")
    hf.plot_state_cards(tmp_path / "cards.png", title, numbers, _chain(20), emission, true, potentials=False)
    (figure,) = closed_figures
    cards = [ax for ax in figure.axes if ax.get_visible()]
    assert [ax.get_title().splitlines()[0] for ax in cards] == [f"state {s}" for s in numbers["states_drawn"]]


def test_poisson_cards_draw_the_rates_with_the_true_ones_beside_them(tmp_path, closed_figures):
    rate = np.array([[1.0, 4.0], [3.0, 0.5], [2.0, 2.0]])
    true = {"rate": np.array([[1.0, 4.25], [3.75, 0.5], [2.0, 9.0]])}
    numbers = hf.state_cards_numbers(np.array([0.6, 0.39, 0.01]), _chain(3), {"rate": rate}, true, None)
    # State 2 has the largest error and is not in use: the title's maximum leaves it out.
    np.testing.assert_allclose(numbers["emission_error_per_state"], [0.25, 0.75, 7.0])
    assert numbers["emission_error"] == 0.75
    title = hf.state_cards_title(numbers)
    assert "states in use (2 of 3): 0.750 (feature rate)" in title
    hf.plot_state_cards(tmp_path / "cards.png", title, numbers, _chain(3), {"rate": rate}, true, potentials=False)
    first = closed_figures[0].axes[0]
    assert [bar.get_height() for bar in first.patches] == [1.0, 4.0, 1.0, 4.25]
    assert [bool(bar.get_hatch()) for bar in first.patches] == [False, False, True, True]


def test_an_absorbing_state_has_no_dwell_time_and_its_card_says_absorbing(tmp_path, closed_figures):
    matrix = np.array([[0.8, 0.2], [0.0, 1.0]])
    numbers = hf.state_cards_numbers(np.array([0.7, 0.3]), matrix, None, None, None)
    assert numbers["mean_dwell"]["0"] == pytest.approx(5.0) and numbers["mean_dwell"]["1"] is None
    assert numbers["mean_dwell_reason"] == {"1": "absorbing: the self-loop is 1, so the mean dwell time is infinite"}
    assert numbers["successors"] == {"0": [[1, pytest.approx(0.2)]], "1": []}
    hf.write_figures_json(tmp_path / "figures.json", numbers)
    assert json.loads((tmp_path / "figures.json").read_text())["mean_dwell"]["1"] is None
    hf.plot_state_cards(tmp_path / "cards.png", "t", numbers, matrix, None, None, potentials=False)
    titles = [ax.get_title() for ax in closed_figures[0].axes]
    assert "absorbing (self-loop 1)" in titles[1] and "next: none" in titles[1]
    assert "mean dwell 5.0 steps" in titles[0]


@pytest.mark.parametrize("states,step_nll,expected", [
    ([[0, 0, 1], [1, 1, -1]], [[9.0, 2.0, 5.0], [9.0, 4.0, np.nan]], (1, 2, 5.0, 3.0)),
    ([[0, 0, 0]], [[9.0, 2.0, 4.0]], (0, 2, None, 3.0)),
])
def test_surprise_numbers_split_the_later_steps_at_the_true_switches(states, step_nll, expected):
    numbers = hf.surprise_numbers(np.array(step_nll), np.array(states), sequence=0)
    keys = ("switch_steps", "other_steps", "mean_nll_at_switches", "mean_nll_elsewhere")
    assert tuple(numbers[key] for key in keys) == expected
    title = hf.surprise_title(numbers)
    assert ("no true state switches" in title) == (expected[2] is None)


def test_the_dashboard_has_no_best_epoch_when_the_validation_loss_is_never_finite(tmp_path):
    history = {"loss": [2.0, np.nan], "val_loss": [np.nan, np.inf]}
    numbers = hf.dashboard_numbers(history, 0.01, 1.5, "marginal")
    assert numbers["best_epoch"] is None and numbers["best_val_nll"] is None
    title = hf.dashboard_title(numbers)
    assert "no finite validation NLL in 2 epochs" in title
    hf.plot_training_dashboard(tmp_path / "d.png", title, numbers, history)
    assert (tmp_path / "d.png").stat().st_size > 0


def _frame_numbers(val_nll=2.5, states=(0, 1, 2)):
    snapshot = {"epoch": 4, "val_nll": val_nll, "row_entropy": 0.5, "occupancy": np.array([0.7, 0.29, 0.01])}
    return hf.per_epoch_numbers(snapshot, np.array([2, 0, 1]), states, 9, 2.0, "marginal")


def test_the_numbers_of_a_frame_are_in_display_labels_and_make_its_title():
    numbers = _frame_numbers()
    assert numbers["occupancy"] == [0.29, 0.01, 0.7]  # model state 0 is drawn as 2
    assert (numbers["states_in_use"], numbers["n_states"]) == (2, 3)
    assert hf.per_epoch_title(numbers) == (
        "epoch 4 of 9: 2 of 3 states in use\nvalidation NLL per step 2.5000; true model 2.0000")
    assert "per step not finite;" in hf.per_epoch_title(_frame_numbers(val_nll=float("nan")))
    assert "\ntop 2 of 3 states by occupancy\n" in hf.per_epoch_title(_frame_numbers(states=(0, 2)))


def test_the_bar_of_a_frame_ends_at_the_epochs_nll_beside_the_true_models(closed_figures):
    limits = hf.nll_limits([2.0, 2.5, 4.0, float("nan")])
    assert limits[0] < 2.0 and limits[1] > 4.0
    frame = hf.draw_epoch_frame("t", _frame_numbers(), np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                                _chain(3), limits)
    assert frame.dtype == np.uint8 and frame.shape == (870, 1650, 3)
    (figure,) = closed_figures
    bar = figure.axes[-1]
    (rectangle,) = bar.patches
    assert rectangle.get_x() == limits[0] and rectangle.get_x() + rectangle.get_width() == pytest.approx(2.5)
    (line,) = bar.lines
    assert list(line.get_xdata()) == [2.0, 2.0]
    assert bar.get_xlim() == limits and "epoch 4" in bar.get_xlabel()


def test_a_frame_with_a_non_finite_nll_has_no_bar_and_is_still_drawn(closed_figures):
    hf.draw_epoch_frame("t", _frame_numbers(val_nll=float("nan")), np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                        _chain(3), (0.0, 3.0))
    assert closed_figures[0].axes[-1].patches[:] == []


def test_the_gif_holds_one_frame_per_array(tmp_path):
    from PIL import Image

    frames = [np.full((60, 90, 3), value, dtype=np.uint8) for value in (0, 120, 250)]
    hf.write_gif(tmp_path / "a.gif", frames)
    with Image.open(tmp_path / "a.gif") as gif:
        assert gif.n_frames == 3 and gif.size == (60, 40) and gif.info["loop"] == 0


def test_the_dashboard_draws_the_snapshot_rows_only_when_there_are_snapshots(tmp_path, closed_figures):
    history = {"loss": [3.0, 2.5, 2.2, 2.1], "val_loss": [3.1, 2.6, 2.3, 2.2]}
    numbers = hf.dashboard_numbers(history, 0.01, 2.0, "marginal")
    snapshots = [{"epoch": 1, "occupancy": np.array([0.99, 0.005, 0.005]), "row_entropy": 1.0},
                 {"epoch": 4, "occupancy": np.array([0.5, 0.3, 0.2]), "row_entropy": 0.4}]
    hf.plot_training_dashboard(tmp_path / "with.png", "t", numbers, history, snapshots)
    hf.plot_training_dashboard(tmp_path / "without.png", "t", numbers, history)
    with_rows, without = closed_figures
    assert len(with_rows.axes) == 4 and len(without.axes) == 2
    used, entropy = with_rows.axes[2:]
    assert [list(used.lines[0].get_xdata()), list(used.lines[0].get_ydata())] == [[1, 4], [1, 3]]
    assert [list(entropy.lines[0].get_xdata()), list(entropy.lines[0].get_ydata())] == [[1, 4], [1.0, 0.4]]


def test_a_first_epoch_that_sets_the_scale_gets_the_later_epochs_drawn_again_in_insets(tmp_path, closed_figures):
    validation = [4.5, 3.7, 3.34, 3.30, 3.285, 3.28, 3.275, 3.272, 3.270, 3.268]
    history = {"loss": [9.7, 4.2, 3.45, 3.33, 3.31, 3.30, 3.296, 3.293, 3.291, 3.290], "val_loss": validation}
    numbers = hf.dashboard_numbers(history, 0.003, 3.30, "marginal")
    hf.plot_training_dashboard(tmp_path / "d.png", "t", numbers, history)
    nll, gap = closed_figures[0].axes
    (nll_inset,), (gap_inset,) = nll.child_axes, gap.child_axes
    low, high = nll_inset.get_ylim()
    assert low < validation[-1] and history["loss"][-1] < high < validation[0]
    low, high = gap_inset.get_ylim()
    assert history["loss"][0] * -0.5 < low < validation[-1] - history["loss"][-1] < high
    drawn = {tuple(line.get_ydata()) for line in nll_inset.lines}
    assert tuple(validation[3:]) in drawn and tuple(history["loss"][3:]) in drawn


def test_a_fit_that_improves_evenly_gets_no_inset(tmp_path, closed_figures):
    history = {"loss": list(np.linspace(3.0, 2.0, 10)), "val_loss": list(np.linspace(3.1, 2.0, 10))}
    hf.plot_training_dashboard(tmp_path / "d.png", "t", hf.dashboard_numbers(history, 0.003, 2.0, "marginal"), history)
    assert [ax.child_axes for ax in closed_figures[0].axes] == [[], []]


@pytest.mark.parametrize("kind,label", [("marginal", "validation NLL per step"),
                                        ("conditional", "validation conditional NLL per step")])
def test_the_bar_of_a_frame_names_the_nll_it_shows(closed_figures, kind, label):
    hf.draw_epoch_frame("t", {**_frame_numbers(), "nll_kind": kind},
                        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), _chain(3), (0.0, 3.0))
    assert closed_figures[0].axes[-1].get_xlabel() == f"{label} (nats), epoch 4"


@pytest.mark.parametrize("k", [4, 10, 12, 20])
def test_every_state_of_the_state_strip_has_its_own_color(tmp_path, closed_figures, k):
    states = np.arange(k)[None]
    train_nhmm.render_state_strip(states, states, k, "t", tmp_path / "strip.png")
    (legend,) = closed_figures[0].legends
    colors = [tuple(handle.get_facecolor()[:3]) for handle in legend.legend_handles]
    assert len(set(colors)) == len(colors) == k
    if k <= 10:  # up to ten states the figure keeps the colors it always had
        assert colors == list(plt.get_cmap("tab10").colors[:k])


def test_a_renderer_that_raises_leaves_no_file_no_numbers_and_no_open_figure(tmp_path, monkeypatch):
    model, split = _model("neural-hmm"), _split("neural-hmm")
    scores = train_nhmm.evaluate(model, split, batch_size=16)
    figures, _, numbers, titles = hf.trainer_figures(
        model, split, tmp_path, path=scores["path"], log_likelihood=scores["log_likelihood"],
        labels=np.arange(K), history={"loss": [2.0], "val_loss": [2.0]}, learning_rate=0.01,
        nll_kind="marginal", true_nll=1.0, final_weights=False,
    )
    assert numbers == titles == {} and list(tmp_path.iterdir()) == []  # nothing runs until a closure is called

    def refuse(*args, **kwargs):
        raise RuntimeError("drawing failed")

    open_before = plt.get_fignums()
    monkeypatch.setattr(matplotlib.figure.Figure, "subplots", refuse)
    with pytest.raises(RuntimeError, match="drawing failed"):
        figures["training_dashboard"]()
    assert numbers == titles == {} and list(tmp_path.iterdir()) == []
    assert plt.get_fignums() == open_before


def _transitions_as_before(learned, true, title, out_path):
    """A verbatim copy of ``render_transitions`` at commit 1cc96e2fc, the pixel reference."""
    k = true.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(3.0 + 1.6 * k, 1.2 + 0.8 * k))
    for ax, matrix, name in ((axes[0], learned, "learned"), (axes[1], true, "true")):
        image = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        color="white" if matrix[i, j] < 0.6 else "black", fontsize=8)
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xlabel("to state")
        ax.set_ylabel("from state")
        ax.set_title(name)
        ax.grid(False)
    fig.colorbar(image, ax=list(axes), shrink=0.8)
    fig.suptitle(title)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@pytest.mark.parametrize("k", [2, 4, 16])
def test_up_to_sixteen_states_the_transition_figure_is_pixel_for_pixel_what_it_was(tmp_path, k):
    rng = np.random.default_rng(k)
    learned, true = rng.dirichlet(np.ones(k), size=k), _chain(k)
    _transitions_as_before(learned, true, "Transition matrix", tmp_path / "before.png")
    train_nhmm.render_transitions(learned, true, "Transition matrix", tmp_path / "after.png", _shares(k))
    before, after = (matplotlib.image.imread(tmp_path / name) for name in ("before.png", "after.png"))
    assert before.shape == after.shape and np.array_equal(before, after)


@pytest.mark.parametrize("k", [17, 20])
def test_above_sixteen_states_the_transition_figure_draws_the_largest_without_cell_values(
        tmp_path, closed_figures, k):
    share = _shares(k)
    learned = np.random.default_rng(k).dirichlet(np.ones(k), size=k)
    train_nhmm.render_transitions(learned, _chain(k), "Transition matrix", tmp_path / "t.png", share)
    (figure,) = closed_figures
    assert figure._suptitle.get_text() == f"Transition matrix\ntop 16 of {k} states by occupancy"
    states = np.sort(np.argsort(-share)[:16])
    for ax, matrix in zip(figure.axes[:2], (learned, _chain(k))):
        assert len(ax.texts) == 0
        np.testing.assert_array_equal(np.asarray(ax.images[0].get_array()), matrix[np.ix_(states, states)])
        assert [label.get_text() for label in ax.get_xticklabels()] == [str(s) for s in states]
        assert [label.get_text() for label in ax.get_yticklabels()] == [str(s) for s in states]


# ---------------------------------------------------------------------
# figures.json
# ---------------------------------------------------------------------


def _refuse_constant(name):
    raise AssertionError(f"figures.json holds the non-JSON constant {name}")


def test_figures_json_is_strict_json_with_null_for_every_non_finite_number(tmp_path):
    target = tmp_path / "figures.json"
    hf.write_figures_json(target, {
        "numbers": {"dwell": float("inf"), "gap": float("nan"), "low": -np.inf, "share": np.float32(0.5),
                    "scalar_nan": np.float32("nan"), "count": np.int64(3), "used": np.bool_(True)},
        "matrix": np.array([[0.25, np.nan], [np.inf, 1.0]]),
        "nested": [{"values": (1.5, float("-inf"))}],
        "titles": {"state_graph": "4 of 4 states in use"},
        "reason": None,
    })
    text = target.read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text, parse_constant=_refuse_constant) == {
        "numbers": {"dwell": None, "gap": None, "low": None, "share": 0.5,
                    "scalar_nan": None, "count": 3, "used": True},
        "matrix": [[0.25, None], [None, 1.0]],
        "nested": [{"values": [1.5, None]}],
        "titles": {"state_graph": "4 of 4 states in use"},
        "reason": None,
    }
    assert [p.name for p in tmp_path.iterdir()] == ["figures.json"]


def test_a_payload_without_a_json_form_leaves_the_old_file_in_place(tmp_path):
    target = tmp_path / "figures.json"
    hf.write_figures_json(target, {"written": ["a.png"]})
    before = target.read_bytes()
    with pytest.raises(TypeError):
        hf.write_figures_json(target, {"written": object()})
    assert target.read_bytes() == before


# ---------------------------------------------------------------------
# imports
# ---------------------------------------------------------------------

PACKAGE = Path(hf.__file__).resolve().parent
FORBIDDEN = {"networkx", "h5py"}


def _imported_roots(source):
    roots = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_the_import_scan_sees_nested_and_from_imports():
    source = "def f():\n    import networkx as nx\n    from h5py import File\n"
    assert _imported_roots(source) == {"networkx", "h5py"}


def test_no_module_of_the_package_imports_networkx_or_h5py():
    modules = sorted(PACKAGE.glob("*.py"))
    assert {"hmm_figures.py", "train_neural_hmm.py", "compare_parameterizations.py"} <= {p.name for p in modules}
    found = {p.name: sorted(_imported_roots(p.read_text()) & FORBIDDEN) for p in modules}
    assert {name: roots for name, roots in found.items() if roots} == {}
