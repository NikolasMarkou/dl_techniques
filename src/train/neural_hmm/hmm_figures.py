"""
The Neural HMM trainer's figures and the numbers behind them: what applies to which model,
the per-step predictive NLL, state usage and run lengths, ancestral sampling, a graph
layout, the state palette, the figures themselves (:func:`trainer_figures`), the per-epoch
snapshots (:func:`snapshot_callback`) with the frames and the GIF drawn from them, and the
``figures.json`` writer.

Nothing here trains or draws from a Keras seed generator: the model is called with
``training=False`` and every random draw comes from a ``numpy.random.Generator``, so the
functions can run between epochs of a ``fit`` without changing it. This module does not
import the trainer. It has no exception handlers: the caller runs each figure through
``train_neural_hmm.render_figures``, which records a failure.
"""

import contextlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.lines
import matplotlib.patches
import matplotlib.patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import minimize
from scipy.sparse.csgraph import csgraph_from_dense, shortest_path
from scipy.special import logsumexp

from dl_techniques.models.probabilistic.neural_hmm import NeuralHMM, diagnostics, inference
from train.neural_hmm.data import (
    HMMDataset, _draw, mean_true_transition, true_conditional_nll_per_step, true_nll_per_step,
)

# ---------------------------------------------------------------------

#: A state is in use when its posterior share is at least this fraction of a uniform share.
IN_USE_FRACTION: float = 0.1
#: States drawn in a state graph, the largest posterior shares first.
GRAPH_TOP_N: int = 16
#: States that get a card, the largest posterior shares first.
CARD_TOP_N: int = 8
#: Validation sequences a per-epoch snapshot reads.
SNAPSHOT_SEQUENCES: int = 32
#: Smallest transition probability drawn as an edge.
EDGE_MIN: float = 0.05

#: Smallest edge length the layout uses; a shorter finite one is raised to it.
MIN_EDGE_LENGTH: float = 1e-2
#: Standard deviation of the noise added to the layout's starting points.
LAYOUT_JITTER: float = 1e-2
#: Floor of the distance between two nodes in the layout's stress gradient.
LAYOUT_DISTANCE_FLOOR: float = 1e-9

#: ``tab10`` and ``tab20`` entries that are grey, left out of the state palette.
_TAB10_GREY = 7
_TAB20_GREY = 15

# ---------------------------------------------------------------------
# Which figure applies to which model
# ---------------------------------------------------------------------

NO_EMISSION_DENSITY = "mode='discriminative' scores states with potentials and has no emission density"
NO_FILTERING = "mode='discriminative' encodes the whole sequence, so no belief reads x_0..x_t only"
NO_SAMPLES = "mode='discriminative' models p(y | x) and has no p(x) to sample from"
NO_PREDICTIVE = "mode='discriminative' models p(y | x) and has no p(x_t | x_<t)"
NO_LAW_POTENTIALS = "mode='discriminative' has transition potentials, not transition probabilities"
NO_LAW_VARYING = "transition='input_dependent': the self-loop varies per step, so no one geometric law holds"
# Properties of a run rather than of a model, so they are not rows of applicability().
NO_SNAPSHOTS = "--viz-frequency 0"
TOO_FEW_FRAMES = "fewer than 2 frames"


def applicability(model: NeuralHMM) -> Dict[str, Optional[str]]:
    """Say which figures and figure parts a model supports.

    The one table of "not applicable", shared by the measurements, the renderers and
    ``figures.json``. It reads only ``model.mode`` and ``model.transition_type``, so the
    model need not be built. Flags of a run (``--viz-frequency``) are not part of it.

    :param model: The model.
    :return: Figure, or ``figure.part``, to ``None`` when it applies and to the reason
        when it does not.
    """
    discriminative = model.mode == "discriminative"

    def generative_only(reason: str) -> Optional[str]:
        return reason if discriminative else None

    dwell_law_reason = None
    if discriminative:
        dwell_law_reason = NO_LAW_POTENTIALS
    elif model.transition_type == "input_dependent":
        dwell_law_reason = NO_LAW_VARYING
    return {
        "state_graph": None,
        "state_cards": None,
        "state_cards.emission": generative_only(NO_EMISSION_DENSITY),
        "beliefs": None,
        "beliefs.filtering": generative_only(NO_FILTERING),
        "state_usage": None,
        "state_usage.dwell_law": dwell_law_reason,
        "generated": generative_only(NO_SAMPLES),
        "surprise": generative_only(NO_PREDICTIVE),
        "training_dashboard": None,
        "per_epoch": None,
        "state_graph.gif": None,
    }

# ---------------------------------------------------------------------
# Likelihood and state usage
# ---------------------------------------------------------------------


def _float64(value: Any) -> np.ndarray:
    """A tensor or array as a float64 numpy array."""
    return np.asarray(keras.ops.convert_to_numpy(value), dtype=np.float64)


def _normalized(weights: np.ndarray) -> np.ndarray:
    """Rows of non-negative weights scaled to sum to 1 (``exp`` of float32 logs does not).

    A row without mass stays 0: the mean transition matrix of a split without a single move.
    """
    total = weights.sum(axis=-1, keepdims=True)
    return weights / np.where(total == 0, 1.0, total)


def _filtering(outputs: Mapping[str, Any], valid: Any) -> Any:
    """Return the ``(N, T, K)`` float64 filtering beliefs, 0 at padded steps.

    Backend ops only, so it runs eagerly and inside a compiled ``compute``.

    :param outputs: A generative model's ``call`` dict.
    :param valid: ``(N, T)`` boolean mask.
    :return: A float64 tensor.
    :raises ValueError: If ``outputs`` holds end potentials.
    """
    if "log_end" in outputs:
        raise ValueError(
            "The per-step predictive NLL needs a model without allowed_ends or end_potential: "
            "with end potentials the steps do not sum to -log p(x)."
        )
    potentials = (keras.ops.cast(outputs[key], "float64") for key in ("log_pi", "log_A", "log_emit"))
    filtering = inference.filtering_beliefs(*potentials, keras.ops.cast(valid, "float64"))
    # filtering_beliefs freezes its rows over the padding, so they are masked here.
    return keras.ops.where(valid[:, :, None], filtering, keras.ops.zeros_like(filtering))


def _step_nll(outputs: Mapping[str, Any], filtering: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return the ``(N, T)`` float64 per-step predictive NLL, NaN at padded steps.

    :param outputs: A generative model's ``call`` dict, as tensors or arrays.
    :param filtering: :func:`_filtering` of the same sequences, as a numpy array.
    :param valid: ``(N, T)`` boolean mask.
    """
    log_pi, log_A, log_emit = (_float64(outputs[key]) for key in ("log_pi", "log_A", "log_emit"))
    predicted = np.empty_like(log_emit)
    predicted[:, 0] = np.exp(log_pi)
    # The state at t is predicted from the belief at t - 1, before x_t is read.
    predicted[:, 1:] = np.einsum("nti,ntij->ntj", filtering[:, :-1], np.exp(log_A[:, 1:]))
    with np.errstate(divide="ignore"):  # a state the topology forbids has predicted mass 0
        nll = -logsumexp(np.log(predicted) + log_emit, axis=-1)
    return np.where(valid, nll, np.nan)


def predictive_nll(outputs: Mapping[str, Any], mask: Any) -> np.ndarray:
    """Return ``-log p(x_t | x_<t)`` for every step of every sequence.

    ``pred_0 = exp(log_pi)``, ``pred_t = filt_{t-1} @ exp(log_A[t])`` and
    ``nll_t = -logsumexp_k(log pred_t[k] + log_emit[t, k])``. The valid entries of a
    sequence sum to ``-model.log_likelihood`` of that sequence.

    :param outputs: ``{"log_pi", "log_A", "log_emit"}`` of a generative model's ``call``.
    :param mask: ``(N, T)`` right-padding mask, nonzero at valid steps.
    :return: ``(N, T)`` float64 nats, NaN at padded steps.
    :raises ValueError: If ``outputs`` holds end potentials (``log_end``).
    """
    valid = _float64(mask) > 0
    return _step_nll(outputs, _float64(_filtering(outputs, valid)), valid)


def occupancy_share(posteriors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return the share of the valid steps each state holds, by posterior mass.

    :param posteriors: ``(N, T, K)`` state posteriors.
    :param mask: ``(N, T)`` mask, nonzero at valid steps.
    :return: ``(K,)`` float64, summing to 1.
    :raises ValueError: If there is no valid step.
    """
    valid = np.asarray(mask) > 0
    if not valid.any():
        raise ValueError("occupancy_share needs at least one valid step.")
    return np.asarray(posteriors, dtype=np.float64)[valid].sum(axis=0) / int(valid.sum())


def states_in_use(share: np.ndarray) -> np.ndarray:
    """Return which states are in use: share at least ``IN_USE_FRACTION / K``.

    :param share: ``(K,)`` occupancy shares.
    :return: ``(K,)`` boolean.
    """
    share = np.asarray(share)
    return share >= IN_USE_FRACTION / len(share)


def top_states(share: np.ndarray, n: int) -> np.ndarray:
    """Return the indices of the ``n`` states with the largest share, largest first.

    :param share: ``(K,)`` occupancy shares.
    :param n: How many to keep; all ``K`` when ``n >= K``.
    :return: ``(min(n, K),)`` int indices; ties keep the lower index first.
    """
    return np.argsort(-np.asarray(share), kind="stable")[:n]


def mean_row_entropy(matrix: np.ndarray) -> float:
    """Return the mean over rows of the entropy of each row, in nats.

    :param matrix: ``(K, K)`` row-stochastic matrix; zero entries contribute 0.
    :return: A number in ``[0, log K]``.
    """
    p = np.asarray(matrix, dtype=np.float64)
    return float(-(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=-1).mean())


def run_lengths(paths: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return every maximal run of one state inside the valid steps of each sequence.

    A run never crosses from one sequence into the next, and a run that reaches the end
    of its sequence is counted at its cut length.

    :param paths: ``(N, T)`` integer states.
    :param mask: ``(N, T)`` mask, nonzero at valid steps.
    :return: ``(state, length)``, two 1-D int arrays with one entry per run, in row order.
    """
    paths, valid = np.asarray(paths), np.asarray(mask) > 0
    starts = valid.copy()
    starts[:, 1:] &= (paths[:, 1:] != paths[:, :-1]) | ~valid[:, :-1]
    run_of_step = np.cumsum(starts.ravel())[valid.ravel()] - 1
    return paths[starts], np.bincount(run_of_step, minlength=int(starts.sum()))

# ---------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------


def sample_state_paths(pi: np.ndarray, A: np.ndarray, lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample one state path per entry of ``lengths`` from a homogeneous Markov chain.

    :param pi: ``(K,)`` start probabilities; rescaled to sum to 1.
    :param A: ``(K, K)`` transition probabilities, row = source; rows are rescaled to sum to 1.
    :param lengths: ``(N,)`` non-negative valid lengths.
    :param rng: Source of every draw.
    :return: ``(N, max(lengths))`` int64 states, ``-1`` from each sequence's length on.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    start, moves = _normalized(np.asarray(pi, dtype=np.float64)), _normalized(np.asarray(A, dtype=np.float64))
    paths = np.full((len(lengths), int(lengths.max(initial=0))), -1, dtype=np.int64)
    state = None
    for t in range(paths.shape[1]):
        rows = np.broadcast_to(start, (len(lengths), len(start))) if t == 0 else moves[state]
        state = _draw(rng, rows)
        paths[:, t] = np.where(t < lengths, state, -1)
    return paths


def dwell_law(
    pi: np.ndarray, A: np.ndarray, lengths: np.ndarray, rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the run lengths of a chain simulated over the given valid lengths.

    Runs are cut by the sequence ends exactly as the runs of data with those lengths are,
    so the result is comparable with :func:`run_lengths` of a split. On long sequences the
    mean run length of a state with self-loop ``a`` tends to ``1 / (1 - a)``.

    :param pi: ``(K,)`` start probabilities.
    :param A: ``(K, K)`` transition probabilities, row = source.
    :param lengths: ``(N,)`` valid lengths to simulate.
    :param rng: Source of every draw.
    :return: ``(state, length)`` as in :func:`run_lengths`.
    """
    paths = sample_state_paths(pi, A, lengths, rng)
    return run_lengths(paths, paths >= 0)


def one_pass_suffices(model: NeuralHMM) -> bool:
    """Whether no log-potential of ``model`` reads the observations.

    True when no encoder is built, or the encoder reads an exogenous input only, and the
    emission reads no context. Then one forward pass gives every step's parameters.

    :param model: A generative model.
    :return: ``True`` if the sampler needs one model pass, ``False`` if one per step.
    """
    # DECISION plan-2026-12-16T123229-904e59a9/D-024
    # Do NOT test the emission alone (emission_context == "none"): context-transition-hmm
    # has a context-free emission but computes log_A[t] from x_<t, so one pass over the
    # empty buffer would sample its transitions from zeros. See decisions.md D-024.
    return model.emission_context == "none" and (model.encoder is None or model.input_dim is not None)


def _draw_observations(rng: np.random.Generator, parameters: Mapping[str, np.ndarray]) -> np.ndarray:
    """Draw one observation per row of named emission parameters (``(N, ...)`` each)."""
    if "probs" in parameters:
        return _draw(rng, _normalized(parameters["probs"]))
    if "mean" in parameters:
        return parameters["mean"] + parameters["scale"] * rng.standard_normal(parameters["mean"].shape)
    return rng.poisson(parameters["rate"])


def sample_sequences(
    model: NeuralHMM, inputs: Mapping[str, Any], rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample state paths and observations from a generative model, ancestrally.

    At each step the state is drawn from ``exp(log_pi)`` or from the row of ``exp(log_A[t])``
    of the previous state, then the observation from that state's emission parameters. A
    model whose potentials read ``x_<t`` is run once per step on the sequences sampled so
    far; the others are run once (:func:`one_pass_suffices`). Both consume ``rng`` in the
    same order.

    :param model: A generative model without end potentials.
    :param inputs: The model inputs ``{"obs", "mask"}``. Only the shape and dtype of ``obs``
        are read, never its values. ``mask`` gives the length of each sample, and with
        ``input_dim`` set ``"inputs"`` is the exogenous input the samples are conditioned on.
    :param rng: Source of every draw.
    :return: ``(obs, states)``: ``obs`` has the shape and dtype of ``inputs["obs"]`` and is 0
        at padded steps, ``states`` is ``(N, T)`` int64 with ``-1`` at padded steps.
    :raises ValueError: If the model is discriminative or has end potentials.
    """
    if model.mode != "generative":
        raise ValueError(f"sample_sequences needs mode='generative': {NO_SAMPLES}.")
    valid = _float64(inputs["mask"]) > 0
    obs = np.zeros_like(np.asarray(inputs["obs"]))
    states = np.full(valid.shape, -1, dtype=np.int64)
    batch = {key: value for key, value in inputs.items() if key != "obs"}
    rows = np.arange(len(valid))
    one_pass = one_pass_suffices(model)
    state = None
    for t in range(int(valid.sum(axis=1).max(initial=0))):
        if t == 0 or not one_pass:
            # A copy: the backend may wrap a numpy array without copying it, and obs is
            # written to below.
            batch["obs"] = obs.copy()
            outputs = model(batch, training=False)
            if "log_end" in outputs:
                raise ValueError(
                    "sample_sequences needs a model without allowed_ends or end_potential: "
                    "ancestral sampling does not condition on the end state."
                )
            start, moves = np.exp(_float64(outputs["log_pi"])), np.exp(_float64(outputs["log_A"]))
            emission = {name: _float64(value) for name, value in model.emission_parameters(batch).items()}
        state = _draw(rng, _normalized(start if t == 0 else moves[rows, t, state]))
        drawn = _draw_observations(rng, {name: value[rows, t, state] for name, value in emission.items()})
        live = valid[:, t]
        states[live, t] = state[live]
        obs[live, t] = drawn[live]
    return obs, states

# ---------------------------------------------------------------------
# Graph layout and colors
# ---------------------------------------------------------------------


def _graph_distances(lengths: np.ndarray) -> np.ndarray:
    """Return all-pairs shortest path lengths; an unreachable pair gets the largest + 1.

    :param lengths: ``(n, n)`` edge lengths, ``inf`` for no edge; the shorter of the two
        directions is used and the diagonal is ignored.
    :return: ``(n, n)`` finite symmetric distances with a zero diagonal.
    :raises ValueError: If ``lengths`` is not square, or holds NaN or a negative length.
    """
    edges = np.array(lengths, dtype=np.float64)
    if edges.ndim != 2 or edges.shape[0] != edges.shape[1]:
        raise ValueError(f"lengths must be a square matrix, got shape {edges.shape}.")
    if np.isnan(edges).any() or (edges < 0).any():
        raise ValueError("lengths must hold non-negative numbers, with inf for no edge.")
    edges = np.maximum(np.minimum(edges, edges.T), MIN_EDGE_LENGTH)
    np.fill_diagonal(edges, np.inf)
    distances = shortest_path(csgraph_from_dense(edges, null_value=np.inf), method="D", directed=False)
    reachable = np.isfinite(distances)
    distances[~reachable] = distances[reachable].max(initial=0.0) + 1.0
    return distances


def _classical_mds(distances: np.ndarray) -> np.ndarray:
    """Return the two-dimensional classical scaling of ``(n, n)`` distances, ``n >= 2``."""
    n = len(distances)
    centering = np.eye(n) - 1.0 / n
    values, vectors = np.linalg.eigh(-0.5 * centering @ (distances ** 2) @ centering)
    return vectors[:, -2:][:, ::-1] * np.sqrt(np.maximum(values[-2:][::-1], 1e-12))


def _layout_start(distances: np.ndarray, seed: int) -> np.ndarray:
    """Return the ``(n, 2)`` points the stress minimization starts from."""
    # DECISION plan-2026-12-16T123229-904e59a9/D-025
    # Do NOT drop the jitter and start from the plain classical scaling: nodes with the
    # same neighbourhood get the same MDS point, the stress gradient between two
    # coincident points is zero, and L-BFGS-B then never separates them and reports
    # success. See decisions.md D-025.
    jitter = np.random.default_rng(seed).normal(scale=LAYOUT_JITTER, size=(len(distances), 2))
    return _classical_mds(distances) + jitter


def _stress(flat: np.ndarray, distances: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return the Kamada-Kawai stress (weights ``1 / d^2``) of flattened points, and its gradient."""
    n = len(distances)
    points = flat.reshape(n, 2)
    diagonal = np.eye(n, dtype=bool)
    weights = np.where(diagonal, 0.0, 1.0 / np.where(diagonal, 1.0, distances) ** 2)
    delta = points[:, None] - points[None]
    radius = np.maximum(np.sqrt((delta ** 2).sum(axis=-1)), LAYOUT_DISTANCE_FLOOR)
    error = np.where(diagonal, 0.0, radius - distances)
    gradient = 2.0 * ((weights * error / radius)[:, :, None] * delta).sum(axis=1)
    return float(0.5 * (weights * error ** 2).sum()), gradient.ravel()


def kamada_kawai_layout(lengths: np.ndarray, seed: int = 0) -> np.ndarray:
    """Place the nodes of a graph so that drawn distances follow shortest path lengths.

    Interface contract (shared by the trainer's state graphs and the room maps):

    :param lengths: ``(n, n)`` edge lengths, ``inf`` for no edge. The shorter of the two
        directions counts, the diagonal is ignored, and a finite length below
        ``MIN_EDGE_LENGTH`` (a probability of 1 gives ``-log p = 0``) is raised to it.
        A pair with no path is placed as if it were one unit beyond the farthest pair.
    :param seed: Seed of the jitter on the starting points.
    :return: ``(n, 2)`` float64 coordinates in an arbitrary rotation and reflection; the
        same input and seed give the same output.
    :raises ValueError: If ``lengths`` is not square, or holds NaN or a negative length.
    """
    distances = _graph_distances(lengths)
    if len(distances) < 2:
        return np.zeros((len(distances), 2))
    result = minimize(
        _stress, _layout_start(distances, seed).ravel(), args=(distances,), jac=True,
        method="L-BFGS-B", options={"maxiter": 2000},
    )
    return result.x.reshape(-1, 2)


def align_layout(points: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return ``points`` rotated or reflected, scaled and shifted to fit ``target``.

    Row ``i`` of both arrays is the same node. The map is the least-squares similarity
    transform, so the shape of ``points`` is unchanged: only its frame follows ``target``.

    :param points: ``(n, 2)`` coordinates to move.
    :param target: ``(n, 2)`` coordinates to fit.
    :return: ``(n, 2)`` float64 coordinates; points that all coincide go to the target's centroid.
    """
    points, target = np.asarray(points, dtype=np.float64), np.asarray(target, dtype=np.float64)
    centered = points - points.mean(axis=0)
    spread = float((centered ** 2).sum())
    if spread == 0.0:
        return np.broadcast_to(target.mean(axis=0), points.shape).copy()
    rotation, trace = orthogonal_procrustes(centered, target - target.mean(axis=0))
    return trace / spread * centered @ rotation + target.mean(axis=0)


def state_colors(n: int) -> np.ndarray:
    """Return ``n`` RGB colors for state labels, none of them grey.

    The non-grey ``tab10`` colors come first (9), then the non-grey light colors of
    ``tab20`` (9), then samples of ``hsv``. Color ``i`` does not depend on ``n``.

    :param n: Number of colors.
    :return: ``(n, 3)`` float64 RGB in ``[0, 1]``.
    """
    tab10, tab20 = matplotlib.colormaps["tab10"].colors, matplotlib.colormaps["tab20"].colors
    colors = [c for i, c in enumerate(tab10) if i != _TAB10_GREY]
    colors += [tab20[i] for i in range(1, len(tab20), 2) if i != _TAB20_GREY]
    hsv = matplotlib.colormaps["hsv"]
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    colors += [hsv((i * golden) % 1.0)[:3] for i in range(max(0, n - len(colors)))]
    return np.array(colors[:n], dtype=np.float64).reshape(n, 3)

# ---------------------------------------------------------------------
# Measurements of a model
# ---------------------------------------------------------------------


def transition_sum(log_A: Any, valid: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return the sum of the transition matrices of a batch over its valid moves.

    Shared by the trainer's ``evaluate`` and the snapshots, so "the mean transition matrix"
    is one computation.

    :param log_A: ``(N, T, K, K)`` log transition matrices; slot ``t`` is the move into ``t``.
    :param valid: ``(N, T)`` boolean mask.
    :return: ``(total, moves)``: the ``(K, K)`` float64 sum of ``exp(log_A[:, t])`` over the
        valid steps ``t >= 1``, and the number of those steps.
    """
    into = valid[:, 1:]
    return np.exp(_float64(log_A)[:, 1:])[into].sum(axis=0), int(into.sum())


def epoch_snapshot(model: NeuralHMM, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    """Measure what one frame of the training animation shows, in one forward pass.

    :param model: The model, at any point of its training. It is called with ``training=False``.
    :param inputs: ``{"obs", "mask"}`` (plus ``"inputs"``), taken as one batch.
    :return: In the model's own state labels: ``transition`` ``(K, K)``, the mean of
        ``exp(log_A)`` over the valid moves; ``occupancy`` ``(K,)``, the posterior share of
        each state; ``row_entropy``, the mean row entropy of ``transition`` in nats.
    :raises ValueError: If there is no valid step.
    """
    valid = _float64(inputs["mask"]) > 0
    outputs = model(inputs, training=False)
    log_emit = outputs["log_emit"]
    posteriors = keras.ops.convert_to_numpy(inference.state_posteriors(
        outputs["log_pi"], outputs["log_A"], log_emit, keras.ops.cast(valid, log_emit.dtype), outputs.get("log_end"),
    ))
    total, moves = transition_sum(outputs["log_A"], valid)
    transition = total / max(moves, 1)
    return {
        "transition": transition,
        "occupancy": occupancy_share(posteriors, valid),
        "row_entropy": mean_row_entropy(transition),
    }


def snapshot_callback(
    model: NeuralHMM,
    inputs: Mapping[str, Any],
    frequency: int,
    runner: Callable[[Dict[str, Callable[[], None]], Path, Dict[str, str]], Any],
    viz_dir: Path,
) -> Tuple[keras.callbacks.Callback, List[Dict[str, Any]], Dict[str, str]]:
    """Return a callback that takes :func:`epoch_snapshot` of the model while it trains.

    It records after epoch 1 and after every epoch whose 1-based number is a multiple of
    ``frequency``, and records nothing more after its first failure. Nothing is drawn: the
    figures come from the returned list once training is over.

    :param model: The model being fitted.
    :param inputs: ``{"obs", "mask"}`` (plus ``"inputs"``) of the sequences to measure on.
    :param frequency: At least 1.
    :param runner: ``train_neural_hmm.render_figures``: it is called with one renderer named
        ``per_epoch``, ``viz_dir`` and the failure dict, and must contain what that renderer
        raises and store its reason.
    :param viz_dir: Figure directory, handed to ``runner``; it need not exist yet.
    :return: ``(callback, snapshots, failures)``. ``snapshots`` and ``failures`` are filled
        during ``fit``: one dict per recorded epoch (:func:`epoch_snapshot` plus ``epoch``,
        1-based, and ``val_nll``, that epoch's ``val_loss``), and ``{"per_epoch": reason}``
        if a snapshot raised.
    :raises ValueError: If ``frequency`` is below 1.
    """
    if frequency < 1:
        raise ValueError(f"frequency must be at least 1, got {frequency}.")
    snapshots: List[Dict[str, Any]] = []
    failures: Dict[str, str] = {}

    def on_epoch_end(epoch: int, logs: Mapping[str, Any]) -> None:
        number = epoch + 1
        if failures or (number != 1 and number % frequency):
            return

        def record() -> None:
            snapshots.append({"epoch": number, "val_nll": float(logs["val_loss"]),
                              **epoch_snapshot(model, inputs)})

        runner({"per_epoch": record}, viz_dir, failures)

    # DECISION plan-2026-12-16T123229-904e59a9/D-026
    # Do NOT add an on_train_end snapshot: EarlyStopping restores the best weights in its
    # own on_train_end, so what such a frame shows would depend on the callback order.
    # Do NOT draw or match states here: labels stay raw and take the run's one final
    # mapping when the frames are drawn, or nodes would change color between frames.
    # See decisions.md D-026.
    return keras.callbacks.LambdaCallback(on_epoch_end=on_epoch_end), snapshots, failures


def generate(
    model: NeuralHMM, inputs: Mapping[str, np.ndarray], seed: int, sample_count: int,
) -> Dict[str, np.ndarray]:
    """Sample the sequences ``generated.png`` compares with a split.

    :param model: A generative model without end potentials.
    :param inputs: The split's model inputs; the first ``sample_count`` sequences give the
        lengths (and the exogenous inputs) of the samples.
    :param seed: Seed of the local generator.
    :param sample_count: Sequences to sample; all of the split's when it has fewer.
    :return: ``{"obs", "mask", "states"}``; ``mask`` is boolean, ``states`` is ``-1`` at padding.
    :raises ValueError: As :func:`sample_sequences`.
    """
    conditioning = {key: value[:sample_count] for key, value in inputs.items()}
    obs, states = sample_sequences(model, conditioning, np.random.default_rng([seed, 2]))
    return {"obs": obs, "mask": _float64(conditioning["mask"]) > 0, "states": states}


def measure(
    model: NeuralHMM,
    inputs: Mapping[str, np.ndarray],
    *,
    states: np.ndarray,
    path: np.ndarray,
    log_likelihood: np.ndarray,
    batch_size: int = 64,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute every diagnostic the trainer's figures share, once.

    A part that :func:`applicability` refuses for the model is ``None`` in the result.
    State axes and state values are in the model's own labels, except ``true_runs``.

    :param model: The trained model to draw.
    :param inputs: The split's model inputs ``{"obs", "mask"}`` (plus ``"inputs"``).
    :param states: ``(N, T)`` true states, ``-1`` at padding.
    :param path: ``(N, T)`` Viterbi states of ``model`` on ``inputs``, ``-1`` at padding.
    :param log_likelihood: ``(N,)`` per-sequence log-likelihood of ``model`` on ``inputs``.
    :param batch_size: Sequences per forward pass.
    :param seed: Seed of the local generator of the dwell-law simulation.
    :return: ``applicability``; ``lengths`` ``(N,)``; ``nll_per_sequence`` ``(N,)`` nats per
        valid step; ``posteriors`` ``(N, T, K)``; ``occupancy`` ``(K,)``; ``in_use`` ``(K,)``;
        ``start`` ``(K,)``, the mean of ``exp(log_pi)``; ``transition`` ``(K, K)``;
        ``row_entropy``; ``viterbi_runs`` and ``true_runs`` as ``(state, length)``;
        ``law_runs`` likewise or ``None``; ``filtering`` ``(N, T, K)`` and ``step_nll``
        ``(N, T)`` or ``None``; ``emission``, the named emission parameters averaged over
        the valid steps with each step weighted by the state's posterior there (the plain
        mean for a state without posterior mass; ``(K, ...)`` each) or ``None``.
    :raises ValueError: If there is no valid step.
    """
    parts = applicability(model)
    valid = _float64(inputs["mask"]) > 0

    batches = [
        {key: value[first:first + batch_size] for key, value in inputs.items()}
        for first in range(0, len(valid), batch_size)
    ]
    potentials: Dict[str, List[np.ndarray]] = {}
    start_sum = matrix_sum = 0.0
    moves = 0
    for index, batch in enumerate(batches):
        outputs = model(batch, training=False)
        for key, value in outputs.items():
            potentials.setdefault(key, []).append(keras.ops.convert_to_numpy(value))
        first = index * batch_size
        batch_sum, batch_moves = transition_sum(outputs["log_A"], valid[first:first + batch_size])
        matrix_sum = matrix_sum + batch_sum
        moves += batch_moves
        start_sum = start_sum + np.exp(_float64(outputs["log_pi"])).sum(axis=0)
    split_potentials = {key: np.concatenate(values) for key, values in potentials.items()}
    del potentials

    def compute(_: NeuralHMM, batch: Dict[str, Any]) -> Dict[str, Any]:
        log_emit = batch["log_emit"]
        in_batch = batch["mask"] > 0
        found = {"posteriors": inference.state_posteriors(
            batch["log_pi"], batch["log_A"], log_emit, keras.ops.cast(in_batch, log_emit.dtype), batch.get("log_end"),
        )}
        if parts["beliefs.filtering"] is None:
            found["filtering"] = _filtering(batch, in_batch)
        return found

    # DECISION plan-2026-12-16T123229-904e59a9/D-029
    # Only the two recursions are compiled, on potentials from the eager forward passes
    # above. Do NOT move the forward pass into compute: a compiled network rounds log_emit
    # differently (measured 4e-5), which moves posteriors by more than 1e-6 against
    # NeuralHMM.posteriors. Do NOT run the recursions eagerly: their loops over T were most
    # of this function's time. See decisions.md D-029.
    raw = diagnostics.run_compiled(
        model, compute, {**split_potentials, "mask": valid.astype(np.float32)}, batch_size,
    )
    posteriors = raw["posteriors"]
    filtering = raw.get("filtering")
    step_nll = []
    if filtering is not None:
        # In slices: the float64 copies of log_A stay the size of one batch.
        for first in range(0, len(valid), batch_size):
            stop = first + batch_size
            outputs = {key: split_potentials[key][first:stop] for key in ("log_pi", "log_A", "log_emit")}
            step_nll.append(_step_nll(outputs, filtering[first:stop], valid[first:stop]))
    del split_potentials

    emission: Dict[str, np.ndarray] = {}
    if parts["state_cards.emission"] is None:
        # A step counts for a state by that state's posterior there: parameters that read
        # x_<t say nothing about a state at the steps where it does not occur.
        weighted: Dict[str, Any] = {}
        plain: Dict[str, Any] = {}
        for index, batch in enumerate(batches):
            rows = slice(index * batch_size, (index + 1) * batch_size)
            gamma = posteriors[rows][valid[rows]].astype(np.float64)[:, :, None]
            for name, value in model.emission_parameters(batch).items():
                value = _float64(value)[valid[rows]]
                weighted[name] = weighted.get(name, 0.0) + (gamma * value).sum(axis=0)
                plain[name] = plain.get(name, 0.0) + value.sum(axis=0)
        mass = posteriors.astype(np.float64)[valid].sum(axis=0)[:, None]
        for name, total in weighted.items():
            # A state with no posterior mass has no weighted mean; its card shows the plain one.
            emission[name] = np.where(
                mass > 0, total / np.where(mass > 0, mass, 1.0), plain[name] / valid.sum(),
            )

    occupancy = occupancy_share(posteriors, valid)
    transition = matrix_sum / max(moves, 1)
    start = start_sum / len(valid)
    lengths = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):  # an empty sequence has no rate
        nll_per_sequence = -np.asarray(log_likelihood, dtype=np.float64) / lengths

    law_runs = None
    if parts["state_usage.dwell_law"] is None:
        law_runs = dwell_law(start, transition, lengths, np.random.default_rng([seed, 1]))
    return {
        "applicability": parts,
        "lengths": lengths,
        "nll_per_sequence": nll_per_sequence,
        "posteriors": posteriors,
        "occupancy": occupancy,
        "in_use": states_in_use(occupancy),
        "start": start,
        "transition": transition,
        "row_entropy": mean_row_entropy(transition),
        "viterbi_runs": run_lengths(path, np.asarray(path) >= 0),
        "true_runs": run_lengths(states, np.asarray(states) >= 0),
        "law_runs": law_runs,
        "filtering": filtering,
        "step_nll": np.concatenate(step_nll) if step_nll else None,
        "emission": emission or None,
    }

# ---------------------------------------------------------------------
# figures.json
# ---------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """``value`` with numpy types as Python ones and every non-finite float as ``None``."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_figures_json(path: Union[str, Path], payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as strict JSON, atomically.

    :param path: Destination file; its directory must exist. A file already there is replaced.
    :param payload: Nested mappings, sequences, numpy arrays and scalars. A NaN or an
        infinity anywhere in it is written as ``null``.
    :raises TypeError: If a value has no JSON form. The destination is then untouched.
    """
    path = Path(path)
    text = json.dumps(_plain(payload), indent=2, allow_nan=False)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text + "\n")
    os.replace(partial, path)

# ---------------------------------------------------------------------
# The trainer's figures
# ---------------------------------------------------------------------
# Every figure is measured first and titled second: a ``_*_numbers`` or ``_*_title`` pair
# makes the title from the numbers that go into figures.json, and from nothing else.
# State axes below are in DISPLAY labels (the true labels the model's states are matched
# to), so one state has one index and one color in every figure.

#: Dots per inch of every saved figure.
DPI: int = 150
#: Most features of a vector observation that a figure draws.
MAX_FEATURES: int = 6
#: States with a run-length panel in ``state_usage.png``, the largest shares first.
DWELL_TOP_N: int = 4
#: Sequences sampled for the statistics of ``generated.png``, and how many are drawn.
GENERATED_SEQUENCES: int = 128
GENERATED_SHOWN: int = 4
#: Largest number of nodes for which the edges below ``EDGE_MIN`` are drawn (dotted).
FAINT_EDGE_MAX_NODES: int = 8
#: Above that many nodes, the edges drawn (dotted) out of a state with no edge at ``EDGE_MIN``.
FALLBACK_EDGES: int = 2
#: Largest number of solid edges that get their probability printed.
EDGE_LABEL_MAX: int = 14
#: A self-loop this close to 1 is an absorbing state.
ABSORBING_TOLERANCE: float = 1e-9

_SAMPLED_COLOR = "#3b6ea5"
_REAL_COLOR = "0.15"


def settings() -> Dict[str, Any]:
    """Return the thresholds and sizes the figures use, for ``figures.json``."""
    return {
        "in_use_fraction": IN_USE_FRACTION, "edge_min": EDGE_MIN, "graph_top_n": GRAPH_TOP_N,
        "card_top_n": CARD_TOP_N, "dwell_top_n": DWELL_TOP_N, "max_features": MAX_FEATURES,
        "generated_sequences": GENERATED_SEQUENCES,
    }


@contextlib.contextmanager
def _figure(out_path: Path, title: str, **kwargs: Any) -> Iterator[Any]:
    """Yield a titled figure, save it on a normal exit and close it in any case.

    Interface contract (shared by the trainer's figures and the room figures):

    :param out_path: File the figure is saved to at ``DPI``; its directory must exist.
    :param title: The figure's suptitle.
    :param kwargs: Passed to ``plt.figure`` (``figsize``, ...). The layout is ``constrained``.
    :return: Context manager yielding the ``matplotlib.figure.Figure`` to draw on. If the
        body raises, nothing is saved (a file already at ``out_path`` is left as it was),
        the figure is closed and the exception propagates.
    """
    fig = plt.figure(layout="constrained", **kwargs)
    try:
        fig.suptitle(title, fontsize=12, fontweight="bold")
        yield fig
        fig.savefig(out_path, dpi=DPI)
    finally:
        plt.close(fig)


def _by_label(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Move the first axis of ``values`` from model labels to display labels."""
    out = np.empty_like(values)
    out[labels] = values
    return out


def _matrix_by_label(matrix: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Move a ``(K, K)`` matrix from model labels to display labels."""
    out = np.empty_like(matrix)
    out[np.ix_(labels, labels)] = matrix
    return out


def _scope(drawn: int, n_states: int) -> str:
    """The title line that says a figure shows only some states, or nothing."""
    return f"\ntop {drawn} of {n_states} states by occupancy" if drawn < n_states else ""


def _count(value: int) -> str:
    return f"{value:,}"


def _state_ticks(axis: Any, n_states: int) -> None:
    """Label a state axis, thinned so that the labels do not overlap."""
    axis.set_ticks(np.arange(0, n_states, -(-n_states // 10)))


def _state_strip(ax: Any, path: np.ndarray, colors: np.ndarray) -> None:
    """Draw one state sequence as colored runs, each long enough run with its state id."""
    ax.imshow(path[None], aspect="auto", interpolation="nearest",
              cmap=matplotlib.colors.ListedColormap(colors), vmin=-0.5, vmax=len(colors) - 0.5)
    states, lengths = run_lengths(path[None], np.ones((1, len(path)), dtype=bool))
    ends = np.cumsum(lengths)
    for state, length, end in zip(states, lengths, ends):
        if length >= max(2, len(path) / 18):
            ax.text(end - length / 2 - 0.5, 0, str(state), ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold")
    ax.set_yticks([])

# --- 1. state graph --------------------------------------------------


def state_graph_numbers(occupancy: np.ndarray) -> Dict[str, Any]:
    """The numbers of ``state_graph.png``, from the occupancy shares in display labels."""
    return {
        "n_states": len(occupancy),
        "states_in_use": int(states_in_use(occupancy).sum()),
        "occupancy": np.asarray(occupancy).tolist(),
        "states_drawn": sorted(top_states(occupancy, GRAPH_TOP_N).tolist()),
    }


def state_graph_title(numbers: Mapping[str, Any]) -> str:
    return (f"{numbers['states_in_use']} of {numbers['n_states']} states in use"
            + _scope(len(numbers["states_drawn"]), numbers["n_states"]))


def edge_lengths(matrix: np.ndarray) -> np.ndarray:
    """Return the layout lengths ``-log max(p_ij, p_ji)``, ``inf`` where both are exactly 0."""
    strongest = np.minimum(np.maximum(matrix, matrix.T), 1.0)
    with np.errstate(divide="ignore"):
        return np.abs(np.log(strongest))


#: Width and height of a printed edge probability, in the units of a graph's axes (it spans 2.7).
_EDGE_LABEL_SIZE = np.array([0.21, 0.11])
#: Visible length below which an edge has no room for a label on its curve, arrowhead included.
_SHORT_EDGE = 0.34


def _edge_label_positions(
    points: np.ndarray, radii: Sequence[float], edges: Sequence[Tuple[int, int]], bend: float,
) -> List[np.ndarray]:
    """Return where to print the probability of each curved edge, in axes units.

    A label sits halfway along its edge, or further along it when an earlier label is
    already there; on an edge too short to hold one it sits beside the arrow. When no
    candidate is free, the one farthest from the earlier labels is used.
    """
    placed: List[np.ndarray] = []
    for i, j in edges:
        step = points[j] - points[i]
        chord = max(float(np.linalg.norm(step)), 1e-9)
        # The side an arc3 curve bends to; its midpoint lies bend / 2 of the chord that way.
        side = np.array([step[1], -step[0]])
        control = (points[i] + points[j]) / 2 + bend * side

        def on_curve(t: float) -> np.ndarray:
            return (1 - t) ** 2 * points[i] + 2 * t * (1 - t) * control + t ** 2 * points[j]

        if chord - radii[i] - radii[j] < _SHORT_EDGE:
            unit = side / chord
            clear = 0.5 * float(np.abs(unit) @ _EDGE_LABEL_SIZE) + 0.045
            candidates = [on_curve(0.5) + offset * unit for offset in (clear, -clear, 2.1 * clear, -2.1 * clear)]
        else:
            candidates = [on_curve(t) for t in (0.5, 0.37, 0.63, 0.27, 0.73)]

        def room(at: np.ndarray) -> float:
            """At least 1 where a label overlaps none of the earlier ones."""
            return min((float((np.abs(at - other) / _EDGE_LABEL_SIZE).max()) for other in placed), default=np.inf)

        placed.append(next((at for at in candidates if room(at) >= 1.0), max(candidates, key=room)))
    return placed


def _draw_graph(
    ax: Any, points: np.ndarray, matrix: np.ndarray, share: np.ndarray, states: Sequence[int],
    colors: np.ndarray,
) -> None:
    """Draw one transition graph. All per-node arguments are in the order of ``states``."""
    n = len(states)
    points = points - (points.max(axis=0) + points.min(axis=0)) / 2
    points = points / max(float(np.abs(points).max()), 1e-9)
    gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)[~np.eye(n, dtype=bool)]
    radius = min(0.24, 0.42 * float(gaps.min())) if n > 1 else 0.24
    radius = max(radius, 0.07)
    nodes = []
    for point, weight, state in zip(points, share, states):
        size = radius * (0.62 + 0.38 * math.sqrt(weight / max(float(share.max()), 1e-12)))
        nodes.append(matplotlib.patches.Circle(
            point, size, facecolor=colors[state], edgecolor="black", linewidth=0.8, alpha=0.9, zorder=3))
        ax.add_patch(nodes[-1])
    off_diagonal = ~np.eye(n, dtype=bool)
    solid = off_diagonal & (matrix >= EDGE_MIN)
    faint = off_diagonal & (matrix > 0) & ~solid & (n <= FAINT_EDGE_MAX_NODES)
    fallback = np.zeros_like(faint)
    if n > FAINT_EDGE_MAX_NODES:
        for i in np.flatnonzero(~solid.any(axis=1)):
            # DECISION plan-2026-12-16T123229-904e59a9/D-030
            # Do NOT argsort the row in label order: the true matrix has equal off-diagonals,
            # so every state would point at states 0 and 1 and the graph would show two hubs
            # that do not exist. Ties go to the next states in order. See decisions.md D-030.
            others = (i + np.arange(1, n)) % n
            largest = others[np.argsort(-matrix[i, others], kind="stable")[:FALLBACK_EDGES]]
            fallback[i, largest] = matrix[i, largest] > 0
        faint |= fallback
    bend = 0.16
    for i, j in zip(*np.nonzero(solid | faint)):
        strong = bool(solid[i, j])
        ax.add_patch(matplotlib.patches.FancyArrowPatch(
            points[i], points[j], patchA=nodes[i], patchB=nodes[j], connectionstyle=f"arc3,rad={bend}",
            arrowstyle="-|>", mutation_scale=11 if strong else 7,
            linewidth=0.7 + 5.0 * matrix[i, j] if strong else 0.6,
            linestyle="-" if strong else (0, (1, 3)), color="0.3" if strong else "0.6", zorder=2 if strong else 1))
    if solid.sum() <= EDGE_LABEL_MAX:
        edges = list(zip(*np.nonzero(solid)))
        positions = _edge_label_positions(points, [node.radius for node in nodes], edges, bend)
        for (i, j), at in zip(edges, positions):
            ax.text(*at, f"{matrix[i, j]:.2f}", fontsize=7, ha="center", va="center", zorder=4,
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})
    notes = []
    if n > 1 and not solid.any():
        notes.append(f"no transition between these states reaches {EDGE_MIN:g} "
                     f"(largest {matrix[off_diagonal].max():.3f})")
    if fallback.any():
        notes.append(f"dotted: the {FALLBACK_EDGES} largest moves out of each state with none >= {EDGE_MIN:g}\n"
                     "(equal moves: to the next states in order)")
    if notes:
        ax.text(0.5, 0.0, "\n".join(notes),
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8, style="italic")
    outline = [matplotlib.patheffects.withStroke(linewidth=2.2, foreground="white")]
    for position, (point, state) in enumerate(zip(points, states)):
        ax.text(*point, f"{state}\n{matrix[position, position]:.2f}", ha="center", va="center", zorder=5,
                fontsize=8.5 if n <= 8 else 6, fontweight="bold", linespacing=1.0, path_effects=outline)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.65 if fallback.any() else -1.35, 1.35)  # room for the note below the nodes
    ax.set_aspect("equal")
    ax.axis("off")


def plot_state_graph(
    out_path: Path, title: str, numbers: Mapping[str, Any], learned: np.ndarray, true: np.ndarray,
    true_share: np.ndarray, potentials: bool,
) -> None:
    """Draw the learned transition graph beside the true one.

    :param out_path: PNG to write.
    :param title: Figure title.
    :param numbers: :func:`state_graph_numbers`; gives the learned shares and the states drawn.
    :param learned: ``(K, K)`` learned matrix in display labels.
    :param true: ``(K, K)`` true matrix.
    :param true_share: ``(K,)`` share of the valid steps each true state holds.
    :param potentials: The learned matrix is a row softmax of potentials.
    """
    states = numbers["states_drawn"]
    pick = np.ix_(states, states)
    colors = state_colors(numbers["n_states"])
    points = kamada_kawai_layout(edge_lengths(learned[pick]))
    true_points = align_layout(kamada_kawai_layout(edge_lengths(true[pick])), points)
    what = "learned (row softmax of the transition potentials)" if potentials else "learned"
    with _figure(out_path, title, figsize=(12.5, 6.6)) as fig:
        axes = fig.subplots(1, 2)
        for ax, xy, matrix, share, name in (
            (axes[0], points, learned, np.asarray(numbers["occupancy"]), what),
            (axes[1], true_points, true, true_share, "true HMM"),
        ):
            _draw_graph(ax, xy, matrix[pick], share[states], states, colors)
            ax.set_title(name, fontsize=10)
        value = "value" if potentials else "probability"
        meaning = ("learned: row softmax of the potentials, not probabilities of moving\n" if potentials else "")
        fig.supxlabel(
            meaning + f"node: state and its self-loop {value}; area grows with the share of the test steps\n"
            f"solid arrow: {value} >= {EDGE_MIN:g}, width grows with it"
            + (f"; dotted: between 0 and {EDGE_MIN:g}" if len(states) <= FAINT_EDGE_MAX_NODES else ""),
            fontsize=8)

# --- 2. state cards --------------------------------------------------


def _true_emission(split: HMMDataset) -> Optional[Dict[str, np.ndarray]]:
    """The true emission parameters under the accessor's names, or None if there are none."""
    hmm = split.true_hmm
    if hmm.emission_probs is not None:
        return {"probs": hmm.emission_probs}
    if hmm.means is not None:
        return {"mean": hmm.means, "scale": np.ones_like(hmm.means)}
    return None


def emission_errors(
    learned: Mapping[str, np.ndarray], true: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, str]:
    """Return how far each state's emission is from the true one, and in what unit.

    :param learned: Named parameters in display labels, ``(K, ...)`` each.
    :param true: The true parameters under the same names, ``(K, ...)`` each.
    :return: ``(errors, unit)``: ``(K,)`` errors. Categorical: total variation between the
        symbol distributions. Gaussian: the largest absolute error of a feature mean, in
        true standard deviations. Poisson: the largest absolute error of a rate.
    """
    if "probs" in learned:
        return 0.5 * np.abs(learned["probs"] - true["probs"]).sum(axis=-1), "total variation"
    if "mean" in learned:
        error = np.abs(learned["mean"] - true["mean"]) / true["scale"]
        return error.max(axis=-1), "feature mean, in true standard deviations"
    return np.abs(learned["rate"] - true["rate"]).max(axis=-1), "feature rate"


def state_cards_numbers(
    occupancy: np.ndarray, matrix: np.ndarray, emission: Optional[Mapping[str, np.ndarray]],
    true_emission: Optional[Mapping[str, np.ndarray]], dwell_reason: Optional[str],
) -> Dict[str, Any]:
    """The numbers of ``state_cards.png``. All state axes are in display labels.

    :param occupancy: ``(K,)`` posterior shares.
    :param matrix: ``(K, K)`` learned mean transition matrix.
    :param emission: Learned named emission parameters, or ``None`` without a density.
    :param true_emission: The true ones under the same names, or ``None``.
    :param dwell_reason: Why ``1 / (1 - a_kk)`` is not a dwell time for this model, or ``None``.
    :return: A JSON-ready mapping; a state without a mean dwell time has ``None`` there and
        its reason in ``mean_dwell_reason``.
    """
    in_use = states_in_use(occupancy)
    numbers: Dict[str, Any] = {
        "n_states": len(occupancy),
        "states_in_use": int(in_use.sum()),
        "occupancy": np.asarray(occupancy).tolist(),
        "states_drawn": top_states(occupancy, CARD_TOP_N).tolist(),
        "self_loop": np.diag(matrix).tolist(),
        "mean_dwell": {}, "mean_dwell_reason": {}, "successors": {},
    }
    for state, stay in enumerate(np.diag(matrix)):
        key = str(state)
        reason = dwell_reason
        if reason is None and stay >= 1.0 - ABSORBING_TOLERANCE:
            reason = "absorbing: the self-loop is 1, so the mean dwell time is infinite"
        numbers["mean_dwell"][key] = None if reason else float(1.0 / (1.0 - stay))
        if reason:
            numbers["mean_dwell_reason"][key] = reason
        row = matrix[state].copy()
        row[state] = 0.0
        numbers["successors"][key] = [
            [int(to), float(row[to])] for to in np.argsort(-row, kind="stable")[:3] if row[to] > 0
        ]
    if emission is not None and true_emission is not None:
        errors, unit = emission_errors(emission, true_emission)
        numbers["emission_error_per_state"] = errors.tolist()
        numbers["emission_error"] = float(errors[in_use].max())
        numbers["emission_error_unit"] = unit
    return numbers


def state_cards_title(numbers: Mapping[str, Any]) -> str:
    in_use, k = numbers["states_in_use"], numbers["n_states"]
    if "emission_error" in numbers:
        head = (f"largest emission error against the truth over the states in use ({in_use} of {k}): "
                f"{numbers['emission_error']:.3f} ({numbers['emission_error_unit']})")
    else:
        head = f"{in_use} of {k} states in use"
    return head + _scope(len(numbers["states_drawn"]), k)


def _draw_emission(
    ax: Any, state: int, color: Any, emission: Mapping[str, np.ndarray],
    true: Optional[Mapping[str, np.ndarray]],
) -> None:
    """Draw one state's emission parameters, the true ones beside them when known."""
    if "mean" in emission:
        features = np.arange(min(MAX_FEATURES, emission["mean"].shape[-1]))
        ax.errorbar(features - 0.14, emission["mean"][state][features], yerr=emission["scale"][state][features],
                    fmt="o", color=color, capsize=3, markersize=5)
        if true is not None:
            ax.errorbar(features + 0.14, true["mean"][state][features], yerr=true["scale"][state][features],
                        fmt="s", color=_REAL_COLOR, markerfacecolor="white", capsize=3, markersize=5, linewidth=0.9)
        ax.set_xticks(features)
        ax.set_xlim(-0.6, len(features) - 0.4)
        ax.set_xlabel("feature", fontsize=8)
        return
    name = "probs" if "probs" in emission else "rate"
    values = emission[name][state]
    if name == "rate":
        values = values[:MAX_FEATURES]
    positions = np.arange(len(values))
    width = 0.8 if true is None else 0.42
    ax.bar(positions - (0 if true is None else 0.21), values, width=width, color=color)
    if true is not None:
        ax.bar(positions + 0.21, true[name][state][:len(values)], width=width, facecolor="white",
               edgecolor=_REAL_COLOR, hatch="///", linewidth=0.7)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=8, integer=True))
    ax.set_xlabel("symbol" if name == "probs" else "feature", fontsize=8)


def _card_text(state: int, numbers: Mapping[str, Any], potentials: bool) -> str:
    key = str(state)
    reason = numbers["mean_dwell_reason"].get(key)
    stay = numbers["self_loop"][state]
    if reason is None:
        dwell = f"mean dwell {numbers['mean_dwell'][key]:.1f} steps (self-loop {stay:.3f})"
    elif reason.startswith("absorbing"):
        dwell = "absorbing (self-loop 1)"
    elif potentials:
        dwell = f"self-loop potential {stay:.3f}, no dwell law"
    else:
        dwell = f"mean self-loop {stay:.3f}, varies per step"
    successors = ", ".join(f"{to} ({p:.3f})" for to, p in numbers["successors"][key]) or "none"
    return f"share {numbers['occupancy'][state]:.1%}\n{dwell}\nnext: {successors}"


def plot_state_cards(
    out_path: Path, title: str, numbers: Mapping[str, Any], matrix: np.ndarray,
    emission: Optional[Mapping[str, np.ndarray]], true_emission: Optional[Mapping[str, np.ndarray]],
    potentials: bool, note: str = "",
) -> None:
    """Draw one card per state: its emission (or, without a density, its row), then its numbers.

    :param out_path: PNG to write.
    :param title: Figure title.
    :param numbers: :func:`state_cards_numbers` of the same arguments.
    :param matrix: ``(K, K)`` learned matrix in display labels.
    :param emission: Learned named emission parameters in display labels, or ``None``.
    :param true_emission: The true ones, or ``None``.
    :param potentials: The matrix is a row softmax of potentials.
    :param note: A line for the bottom of the figure.
    """
    states = numbers["states_drawn"]
    k = numbers["n_states"]
    colors = state_colors(k)
    columns = min(4, len(states))
    rows = -(-len(states) // columns)
    with _figure(out_path, title, figsize=(max(9.0, 4.1 * columns), 0.9 + 3.9 * rows)) as fig:
        axes = fig.subplots(rows, columns, squeeze=False, sharey=True)
        for ax in axes.flat[len(states):]:
            ax.set_visible(False)
        for ax, state in zip(axes.flat, states):
            if emission is not None:
                _draw_emission(ax, state, colors[state], emission, true_emission)
            else:
                ax.bar(np.arange(k), matrix[state], color=colors)
                _state_ticks(ax.xaxis, k)
                ax.set_xlabel("to state", fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"state {state}\n" + _card_text(state, numbers, potentials), fontsize=8.5,
                         color="black")
            for spine in ax.spines.values():
                spine.set_edgecolor(colors[state])
                spine.set_linewidth(1.6)
        if emission is None:
            what = "row softmax of the transition potentials"
        elif "mean" in emission:
            what = "emission mean +/- standard deviation"
        elif "probs" in emission:
            what = "emission probability"
        else:
            what = "emission rate"
        fig.supylabel(what, fontsize=9)
        key = "" if emission is None or true_emission is None else (
            "color: learned; white square: true" if "mean" in emission else "color: learned; hatched: true")
        caption = "; ".join(part for part in (key, note) if part)
        if caption:
            fig.supxlabel(caption, fontsize=8)

# --- 3. beliefs ------------------------------------------------------


def beliefs_numbers(nll_per_sequence: np.ndarray, nll_kind: str) -> Dict[str, Any]:
    """The best, median and worst sequence by NLL per step.

    :param nll_per_sequence: ``(N,)`` nats per valid step.
    :param nll_kind: ``marginal`` or ``conditional``.
    :return: ``sequences`` and ``nll_per_step``, each keyed ``best``, ``median``, ``worst``;
        the median is the lower of the two middle sequences when ``N`` is even.
    """
    order = np.argsort(nll_per_sequence, kind="stable")
    picks = {"best": int(order[0]), "median": int(order[(len(order) - 1) // 2]), "worst": int(order[-1])}
    return {
        "test_sequences": len(order), "nll_kind": nll_kind, "sequences": picks,
        "nll_per_step": {name: float(nll_per_sequence[row]) for name, row in picks.items()},
    }


def _nll_name(nll_kind: str) -> str:
    return "conditional NLL" if nll_kind == "conditional" else "NLL"


def beliefs_title(numbers: Mapping[str, Any]) -> str:
    nll = numbers["nll_per_step"]
    kind = _nll_name(numbers["nll_kind"])
    return (f"{kind} per step over {_count(numbers['test_sequences'])} test sequences: "
            f"best {nll['best']:.3f}, median {nll['median']:.3f}, worst {nll['worst']:.3f} nats")


def plot_beliefs(
    out_path: Path, title: str, numbers: Mapping[str, Any], split: HMMDataset, path: np.ndarray,
    posteriors: np.ndarray, filtering: Optional[np.ndarray], n_states: int,
) -> None:
    """Draw observations, true state, beliefs and Viterbi path of three sequences.

    :param out_path: PNG to write.
    :param title: Figure title.
    :param numbers: :func:`beliefs_numbers`; gives the sequences to draw.
    :param split: The scored split.
    :param path: ``(N, T)`` Viterbi states in display labels, ``-1`` at padding.
    :param posteriors: ``(N, T, K)`` smoothed beliefs in display labels.
    :param filtering: ``(N, T, K)`` filtering beliefs in display labels, or ``None``.
    :param n_states: ``K``.
    """
    colors = state_colors(n_states)
    panels = ["observations", "true state"] + (["filtering\nbelief"] if filtering is not None else [])
    panels += ["smoothed\nbelief", "Viterbi"]
    belief_height = min(3.6, max(1.3, 0.3 * n_states))
    heights = [2.0 if p == "observations" else 0.42 if p in ("true state", "Viterbi") else belief_height
               for p in panels]
    with _figure(out_path, title, figsize=(17.0, 1.7 + sum(heights))) as fig:
        axes = fig.subplots(len(panels), 3, squeeze=False, sharex="col", height_ratios=heights)
        for column, name in enumerate(("best", "median", "worst")):
            row = numbers["sequences"][name]
            length = int((split.mask[row] > 0).sum())
            steps = np.arange(length)
            obs = split.obs[row, :length]
            for ax, panel in zip(axes[:, column], panels):
                if panel == "observations":
                    if obs.ndim == 1:
                        ax.scatter(steps, obs, s=16, color=_REAL_COLOR)
                        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
                    else:
                        for feature in range(min(MAX_FEATURES, obs.shape[1])):
                            ax.plot(steps, obs[:, feature], linewidth=1.1, marker=".", markersize=3)
                    ax.grid(alpha=0.3)
                    ax.set_title(f"{name}: sequence {row}, {numbers['nll_per_step'][name]:.3f} nats/step",
                                 fontsize=10)
                elif panel == "true state":
                    _state_strip(ax, split.states[row, :length], colors)
                elif panel == "Viterbi":
                    _state_strip(ax, path[row, :length], colors)
                    ax.set_xlabel("time step", fontsize=9)
                else:
                    belief = (filtering if panel.startswith("filtering") else posteriors)[row, :length]
                    image = ax.imshow(belief.T, aspect="auto", interpolation="nearest", cmap="Blues",
                                      vmin=0.0, vmax=1.0)
                    _state_ticks(ax.yaxis, n_states)
                ax.set_xlim(-0.5, length - 0.5)
                ax.tick_params(labelsize=8)
                if column == 0:
                    if panel in ("true state", "Viterbi"):
                        ax.set_ylabel(panel, fontsize=9, rotation=0, ha="right", va="center")
                    elif panel == "observations":
                        ax.set_ylabel("symbol" if obs.ndim == 1 else "features", fontsize=9)
                    else:
                        ax.set_ylabel(f"{panel}\nstate", fontsize=9)
        fig.colorbar(image, ax=axes[:, -1], shrink=0.45, label="probability of the state")
        if split.obs.ndim == 3 and split.obs.shape[-1] > MAX_FEATURES:
            fig.supxlabel(f"the first {MAX_FEATURES} of {split.obs.shape[-1]} features are drawn", fontsize=8)

# --- 4. state usage --------------------------------------------------


def state_usage_numbers(
    occupancy: np.ndarray, runs: Mapping[str, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """The numbers of ``state_usage.png``.

    :param occupancy: ``(K,)`` posterior shares in display labels.
    :param runs: Series name to ``(state, length)`` as in :func:`run_lengths`, states in
        display labels.
    :return: A JSON-ready mapping; ``mean_run_length`` holds, per drawn state and series, the
        mean length of that state's runs, or ``None`` when the series has no run of it.
    """
    states = top_states(occupancy, DWELL_TOP_N).tolist()
    means = {}
    for state in states:
        means[str(state)] = {
            name: float(lengths[owner == state].mean()) if (owner == state).any() else None
            for name, (owner, lengths) in runs.items()
        }
    return {
        "n_states": len(occupancy),
        "states_in_use": int(states_in_use(occupancy).sum()),
        "threshold": IN_USE_FRACTION / len(occupancy),
        "occupancy": np.asarray(occupancy).tolist(),
        "dwell_states": states,
        "mean_run_length": means,
    }


def state_usage_title(numbers: Mapping[str, Any]) -> str:
    return (f"{numbers['states_in_use']} of {numbers['n_states']} states used "
            f"(share of the test steps at least {numbers['threshold']:.3g})")


_RUN_STYLES = {
    "Viterbi": {"linestyle": "-", "linewidth": 2.0},
    "true states": {"linestyle": "--", "linewidth": 1.4, "color": _REAL_COLOR},
    # Grey: the palette has none, so this curve differs from the Viterbi one on every state.
    "learned chain, simulated": {"linestyle": ":", "linewidth": 2.2, "color": "0.5"},
}


def plot_state_usage(
    out_path: Path, title: str, numbers: Mapping[str, Any],
    runs: Mapping[str, Tuple[np.ndarray, np.ndarray]],
) -> None:
    """Draw the sorted occupancy shares and the run lengths of the largest states.

    :param out_path: PNG to write.
    :param title: Figure title.
    :param numbers: :func:`state_usage_numbers` of the same ``runs``.
    :param runs: Series name (a key of ``_RUN_STYLES``) to ``(state, length)``.
    """
    k = numbers["n_states"]
    share = np.asarray(numbers["occupancy"])
    colors = state_colors(k)
    order = top_states(share, k)
    with _figure(out_path, title, figsize=(14.0, 5.6)) as fig:
        grid = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.0, 1.0])
        ax = fig.add_subplot(grid[:, 0])
        ax.bar(np.arange(k), share[order], color=colors[order])
        ax.axhline(numbers["threshold"], color="crimson", linestyle="--", linewidth=1.2,
                   label=f"unused below {numbers['threshold']:.3g}")
        ticks = np.arange(0, k, -(-k // 16))
        ax.set_xticks(ticks, [str(order[i]) for i in ticks])
        ax.set_xlabel("state, sorted by share")
        ax.set_ylabel("share of the test steps (posterior mass)")
        ax.set_ylim(0, 1.18 * max(float(share.max()), numbers["threshold"]))
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)
        for index, state in enumerate(numbers["dwell_states"][:4]):
            panel = fig.add_subplot(grid[index // 2, 1 + index % 2])
            means = []
            for name, (owner, lengths) in runs.items():
                of_state = np.sort(lengths[owner == state])
                mean = numbers["mean_run_length"][str(state)][name]
                means.append("none" if mean is None else f"{mean:.1f}")
                if len(of_state):
                    at_least = np.arange(1, of_state[-1] + 1)
                    survival = 1.0 - np.searchsorted(of_state, at_least, side="left") / len(of_state)
                    style = {"color": colors[state], **_RUN_STYLES[name]}
                    panel.plot(at_least, survival, marker="o" if len(at_least) == 1 else None, **style)
            panel.set_title(f"state {state}: mean run {' / '.join(means)} steps", fontsize=9)
            panel.set_ylim(-0.03, 1.05)
            panel.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            panel.tick_params(labelsize=8)
            panel.grid(alpha=0.3)
            panel.set_xlabel("run length L", fontsize=8)
            panel.set_ylabel("fraction of runs >= L", fontsize=8)
        # The Viterbi curve takes each panel's state color, which one swatch cannot show.
        handles = [
            matplotlib.lines.Line2D([], [], label=name + (", in the state's color" if name == "Viterbi" else ""),
                                    **{"color": "#4c72b0", **_RUN_STYLES[name]}) for name in runs
        ]
        fig.legend(handles=handles, loc="outside lower right", ncols=len(handles), fontsize=8,
                   title="runs, cut at the sequence ends; panel titles give the means in this order",
                   title_fontsize=8)

# --- 5. generated sequences ------------------------------------------


def generated_numbers(
    sampled: np.ndarray, real: np.ndarray, valid: np.ndarray, vocab_size: Optional[int],
) -> Dict[str, Any]:
    """Compare sampled observations with the real ones of the same lengths.

    :param sampled: ``(n, T)`` symbols or ``(n, T, D)`` features.
    :param real: The same shape.
    :param valid: ``(n, T)`` boolean mask, shared by both.
    :param vocab_size: Symbol count of a categorical observation, else ``None``.
    :return: Categorical: ``total_variation`` of the symbol frequencies. Otherwise
        ``largest_mean_difference`` over the features and ``std_ratio`` (sampled over real)
        of the feature where it is farthest from 1.
    """
    numbers: Dict[str, Any] = {"sequences": len(valid), "steps": int(valid.sum())}
    if vocab_size is not None:
        frequency = {name: np.bincount(obs[valid].astype(np.int64), minlength=vocab_size) / valid.sum()
                     for name, obs in (("sampled", sampled), ("real", real))}
        numbers["total_variation"] = float(0.5 * np.abs(frequency["sampled"] - frequency["real"]).sum())
        return numbers
    drawn, truth = (obs[valid].astype(np.float64) for obs in (sampled, real))
    difference = np.abs(drawn.mean(axis=0) - truth.mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = drawn.std(axis=0) / truth.std(axis=0)
        farthest = int(np.argmax(np.abs(np.log(ratio))))
    numbers["features"] = int(drawn.shape[1])
    numbers["largest_mean_difference"] = float(difference.max())
    numbers["largest_mean_difference_feature"] = int(difference.argmax())
    numbers["std_ratio"] = float(ratio[farthest])
    return numbers


def generated_title(numbers: Mapping[str, Any]) -> str:
    head = f"{numbers['sequences']} sampled against the same {numbers['sequences']} real test sequences: "
    if "total_variation" in numbers:
        return head + f"symbol frequencies differ by {numbers['total_variation']:.3f} (total variation)"
    text = (head + f"\nlargest feature-mean difference {numbers['largest_mean_difference']:.3f}, "
            f"std ratio sampled / real {numbers['std_ratio']:.3f}")
    if numbers["features"] > MAX_FEATURES:
        text += f"\nthe first {MAX_FEATURES} of {numbers['features']} features are drawn"
    return text


def plot_generated(
    out_path: Path, title: str, numbers: Mapping[str, Any], sampled: np.ndarray, real: np.ndarray,
    valid: np.ndarray, vocab_size: Optional[int], note: str = "",
) -> None:
    """Draw a few sampled sequences beside real ones, and the statistic of the title.

    :param out_path: PNG to write.
    :param title: Figure title.
    :param numbers: :func:`generated_numbers` of the same arrays.
    :param sampled: ``(n, T)`` symbols or ``(n, T, D)`` features.
    :param real: The same shape.
    :param valid: ``(n, T)`` boolean mask.
    :param vocab_size: Symbol count of a categorical observation, else ``None``.
    :param note: A line for the bottom of the figure.
    """
    shown = min(GENERATED_SHOWN, len(valid))
    with _figure(out_path, title, figsize=(17.0, 1.6 + 1.45 * shown)) as fig:
        grid = fig.add_gridspec(shown, 3, width_ratios=[1.25, 1.25, 1.0])
        first = None
        for column, (name, obs) in enumerate((("sampled from the model", sampled), ("real test sequence", real))):
            for row in range(shown):
                ax = fig.add_subplot(grid[row, column], sharey=first)
                length = int(valid[row].sum())
                if vocab_size is None:
                    first = first or ax
                    for feature in range(min(MAX_FEATURES, obs.shape[-1])):
                        ax.plot(obs[row, :length, feature], linewidth=1.1)
                    ax.grid(alpha=0.3)
                else:
                    ax.scatter(np.arange(length), obs[row, :length], s=14,
                               color=_SAMPLED_COLOR if column == 0 else _REAL_COLOR)
                    ax.set_ylim(-0.7, vocab_size - 0.3)
                    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True))
                    ax.grid(alpha=0.3)
                ax.tick_params(labelsize=8)
                if row == 0:
                    ax.set_title(name, fontsize=10)
                if row == shown - 1:
                    ax.set_xlabel("time step", fontsize=9)
                if column == 0:
                    ax.set_ylabel("symbol" if vocab_size is not None else "features", fontsize=8)
        panel = fig.add_subplot(grid[:, 2])
        if vocab_size is not None:
            positions = np.arange(vocab_size)
            for offset, obs, color, name in ((-0.21, sampled, _SAMPLED_COLOR, "sampled"), (0.21, real, _REAL_COLOR, "real")):
                frequency = np.bincount(obs[valid].astype(np.int64), minlength=vocab_size) / valid.sum()
                panel.bar(positions + offset, frequency, width=0.42, color=color, label=name)
            panel.set_ylim(top=1.3 * panel.get_ylim()[1])
            panel.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=10, integer=True))
            panel.set_xlabel("symbol")
            panel.set_ylabel("frequency")
            panel.set_title("symbol frequencies", fontsize=10)
        else:
            feature = numbers["largest_mean_difference_feature"]
            values = [obs[valid][:, feature].astype(np.float64) for obs in (sampled, real)]
            bins = np.histogram_bin_edges(np.concatenate(values), bins=40)
            panel.hist(values[0], bins=bins, density=True, color=_SAMPLED_COLOR, alpha=0.55, label="sampled")
            panel.hist(values[1], bins=bins, density=True, histtype="step", color=_REAL_COLOR, linewidth=1.3,
                       label="real")
            panel.set_ylim(top=1.25 * panel.get_ylim()[1])
            panel.set_xlabel(f"feature {feature}")
            panel.set_ylabel("density")
            panel.set_title(f"values of feature {feature}\n(largest mean difference)", fontsize=10)
        panel.legend(fontsize=8, loc="upper right", ncols=2)
        panel.grid(axis="y", alpha=0.3)
        if note:
            fig.supxlabel(note, fontsize=8)

# --- 6. surprise -----------------------------------------------------


def surprise_numbers(step_nll: np.ndarray, states: np.ndarray, sequence: int) -> Dict[str, Any]:
    """Compare the predictive NLL at true state switches with the NLL at the other steps.

    :param step_nll: ``(N, T)`` nats, NaN at padding.
    :param states: ``(N, T)`` true states, ``-1`` at padding.
    :param sequence: The sequence the figure draws.
    :return: Counts and means over the valid steps ``t >= 1`` of the whole split (a first
        step is neither a switch nor a stay; a mean over no step is ``None``), and the drawn
        sequence's index, length and summed NLL.
    """
    valid = states[:, 1:] >= 0
    switch = valid & (states[:, 1:] != states[:, :-1])
    stay = valid & ~switch
    later = step_nll[:, 1:]
    return {
        "switch_steps": int(switch.sum()),
        "other_steps": int(stay.sum()),
        "mean_nll_at_switches": float(later[switch].mean()) if switch.any() else None,
        "mean_nll_elsewhere": float(later[stay].mean()) if stay.any() else None,
        "sequence": int(sequence),
        "sequence_steps": int((states[sequence] >= 0).sum()),
        "sequence_nll_sum": float(np.nansum(step_nll[sequence])),
    }


def surprise_title(numbers: Mapping[str, Any]) -> str:
    def part(mean: Optional[float], steps: int, what: str) -> str:
        return f"no {what}" if mean is None else f"{mean:.3f} nats at the {_count(steps)} {what}"

    return ("mean predictive NLL on the test split: "
            + part(numbers["mean_nll_at_switches"], numbers["switch_steps"], "true state switches")
            + ", " + part(numbers["mean_nll_elsewhere"], numbers["other_steps"], "other steps"))


def plot_surprise(
    out_path: Path, title: str, numbers: Mapping[str, Any], step_nll: np.ndarray, states: np.ndarray,
    path: np.ndarray, n_states: int,
) -> None:
    """Draw the per-step predictive NLL of one sequence over its true and Viterbi states.

    :param out_path: PNG to write.
    :param title: Figure title.
    :param numbers: :func:`surprise_numbers`; gives the sequence.
    :param step_nll: ``(N, T)`` nats, NaN at padding.
    :param states: ``(N, T)`` true states, ``-1`` at padding.
    :param path: ``(N, T)`` Viterbi states in display labels.
    :param n_states: ``K``.
    """
    row, length = numbers["sequence"], numbers["sequence_steps"]
    truth, decoded = states[row, :length], path[row, :length]
    colors = state_colors(n_states)
    with _figure(out_path, title, figsize=(13.0, 5.0)) as fig:
        axes = fig.subplots(3, 1, sharex=True, height_ratios=[5, 0.55, 0.55])
        ax = axes[0]
        ax.plot(np.arange(length), step_nll[row, :length], color=_SAMPLED_COLOR, marker="o", markersize=3.5,
                linewidth=1.3, label="-log p(x_t | x_<t)")
        for index, t in enumerate(np.flatnonzero(truth[1:] != truth[:-1]) + 1):
            ax.axvline(t, color=_REAL_COLOR, linestyle="--", linewidth=0.9,
                       label=None if index else "true state switch")
        moves = np.flatnonzero(decoded[1:] != decoded[:-1]) + 1
        if len(moves):
            ax.plot(moves, np.full(len(moves), 1.0), "v", color="#c0392b", markersize=7, clip_on=False,
                    transform=ax.get_xaxis_transform(), label="Viterbi state switch")
        ax.set_ylabel("nats")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
        ax.set_title(f"test sequence {row} (median NLL per step): {numbers['sequence_nll_sum']:.2f} nats "
                     f"over {length} steps", fontsize=10, pad=9)
        for strip, sequence, name in ((axes[1], truth, "true state"), (axes[2], decoded, "Viterbi")):
            _state_strip(strip, sequence, colors)
            strip.set_ylabel(name, fontsize=9, rotation=0, ha="right", va="center")
        axes[-1].set_xlabel("time step")
        axes[-1].set_xlim(-0.5, length - 0.5)

# --- 7. training dashboard -------------------------------------------


def dashboard_numbers(
    history: Mapping[str, Sequence[float]], learning_rate: float, true_nll: float, nll_kind: str,
) -> Dict[str, Any]:
    """The numbers of ``training_dashboard.png``; no best epoch when ``val_loss`` is never finite."""
    validation = np.asarray(history["val_loss"], dtype=np.float64)
    finite = np.isfinite(validation)
    best = int(np.nanargmin(np.where(finite, validation, np.nan))) if finite.any() else None
    return {
        "epochs": len(validation),
        "best_epoch": None if best is None else best + 1,
        "best_val_nll": None if best is None else float(validation[best]),
        "learning_rate": float(learning_rate),
        "true_nll": float(true_nll),
        "nll_kind": nll_kind,
    }


def dashboard_title(numbers: Mapping[str, Any]) -> str:
    if numbers["best_epoch"] is None:
        fit = f"no finite validation NLL in {numbers['epochs']} epochs"
    else:
        fit = (f"best validation NLL {numbers['best_val_nll']:.4f} at epoch {numbers['best_epoch']} "
               f"of {numbers['epochs']}")
    return (f"Adam, constant learning rate {numbers['learning_rate']:g}\n"
            f"{fit}; true model {numbers['true_nll']:.4f} on the test split")


def plot_training_dashboard(
    out_path: Path, title: str, numbers: Mapping[str, Any], history: Mapping[str, Sequence[float]],
    snapshots: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Draw the fit: both NLL curves against the true model's, and the gap between them.

    With snapshots, a second row shows the states in use and the mean row entropy of the
    transition matrix at the recorded epochs.

    :param out_path: PNG to write.
    :param title: Figure title.
    :param numbers: :func:`dashboard_numbers` of the same ``history``.
    :param history: ``fit``'s history, with ``loss`` and ``val_loss``.
    :param snapshots: The list :func:`snapshot_callback` filled; may be empty.
    """
    train, validation = (np.asarray(history[key], dtype=np.float64) for key in ("loss", "val_loss"))
    epochs = np.arange(1, len(train) + 1)
    marker = "o" if len(epochs) <= 40 else None
    with _figure(out_path, title, figsize=(13.5, 8.4 if snapshots else 4.6)) as fig:
        axes = fig.subplots(2 if snapshots else 1, 2, squeeze=False)
        left, right = axes[0]
        left.plot(epochs, train, marker=marker, markersize=3.5, label="train, running mean over the epoch")
        left.plot(epochs, validation, marker=marker, markersize=3.5, label="validation, end of epoch")
        if math.isfinite(numbers["true_nll"]):
            left.axhline(numbers["true_nll"], color=_REAL_COLOR, linestyle="--", linewidth=1,
                         label="true HMM, test split")
        if numbers["best_epoch"] is not None:
            left.plot([numbers["best_epoch"]], [numbers["best_val_nll"]], "*", markersize=15, color="#c0392b",
                      markeredgecolor="white", linestyle="none", label="best checkpoint")
        left.set_ylabel(f"NLL per valid step ({numbers['nll_kind']})")
        left.set_title("negative log-likelihood", fontsize=10)
        left.legend(fontsize=8)
        right.plot(epochs, validation - train, marker=marker, markersize=3.5, color="#c0392b")
        right.axhline(0.0, color=_REAL_COLOR, linewidth=0.8)
        right.set_ylabel("validation - train (nats per step)")
        right.set_title("generalization gap", fontsize=10)
        _inset_later_epochs(left, epochs, (0.43, 0.39, 0.54, 0.28))
        _inset_later_epochs(right, epochs, (0.40, 0.19, 0.57, 0.50))
        if snapshots:
            _draw_snapshot_panels(*axes[1], snapshots)
            for ax in axes[1]:
                ax.set_xlim(left.get_xlim())
        for ax in axes.flat:
            ax.set_xlabel("epoch")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.grid(alpha=0.3)


def _inset_later_epochs(ax: Any, epochs: np.ndarray, bounds: Tuple[float, float, float, float]) -> None:
    """Draw the later epochs of a panel's curves again, at their own scale, in an inset.

    A first epoch far from the rest sets the panel's range and flattens every curve after
    it. The inset is added only then: when the epochs from a third of the fit on span less
    than a fifth of the range of all epochs.
    """
    if len(epochs) < 6:
        return
    # The reference lines and the best-epoch marker have fewer points than a curve.
    curves = [line for line in ax.lines if len(line.get_xdata()) == len(epochs)]
    first = len(epochs) // 3
    values = np.array([line.get_ydata() for line in curves], dtype=np.float64)
    late = values[:, first:][np.isfinite(values[:, first:])]
    if not late.size or np.ptp(late) >= 0.2 * np.ptp(values[np.isfinite(values)]):
        return
    inset = ax.inset_axes(bounds)
    for line in curves:
        inset.plot(epochs[first:], line.get_ydata()[first:], color=line.get_color(), linewidth=1.1)
    margin = 0.15 * (float(np.ptp(late)) or 1e-3)
    inset.set_ylim(late.min() - margin, late.max() + margin)
    inset.set_title(f"epochs {epochs[first]} to {epochs[-1]}", fontsize=7.5, pad=2)
    inset.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
    inset.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
    inset.tick_params(labelsize=7)
    inset.grid(alpha=0.3)


def _draw_snapshot_panels(used: Any, entropy: Any, snapshots: Sequence[Mapping[str, Any]]) -> None:
    """Draw states in use and mean row entropy against the recorded epochs."""
    epochs = [snapshot["epoch"] for snapshot in snapshots]
    k = len(snapshots[0]["occupancy"])
    used.plot(epochs, [int(states_in_use(s["occupancy"]).sum()) for s in snapshots], marker="o", markersize=4)
    used.axhline(k, color=_REAL_COLOR, linestyle="--", linewidth=0.9, label=f"all {k} states")
    used.set_ylim(-0.04 * k, 1.3 * k)
    used.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, integer=True))
    used.set_ylabel("states in use")
    used.set_title("states in use (validation sequences, recorded epochs)", fontsize=10)
    used.legend(fontsize=8, loc="upper right")
    ceiling = math.log(k)
    entropy.plot(epochs, [s["row_entropy"] for s in snapshots], marker="o", markersize=4, color="#c0392b")
    entropy.axhline(ceiling, color=_REAL_COLOR, linestyle="--", linewidth=0.9,
                    label=f"uniform rows, log {k} = {ceiling:.2f}")
    entropy.set_ylim(-0.04 * ceiling, 1.3 * ceiling)
    entropy.set_ylabel("nats")
    entropy.set_title("mean transition-row entropy (validation sequences, recorded epochs)", fontsize=10)
    entropy.legend(fontsize=8, loc="upper right")

# --- 8. per-epoch frames and state_graph.gif -------------------------

#: Size in inches of one per-epoch frame, and the factor the GIF's frames are reduced by.
FRAME_SIZE: Tuple[float, float] = (11.0, 5.8)
GIF_SCALE: float = 2.0 / 3.0
#: Milliseconds a GIF frame is shown, and the last one.
GIF_FRAME_MS: int = 700
GIF_LAST_FRAME_MS: int = 2000


def per_epoch_numbers(
    snapshot: Mapping[str, Any], labels: np.ndarray, states_drawn: Sequence[int], epochs_run: int,
    true_nll: float, nll_kind: str,
) -> Dict[str, Any]:
    """The numbers of one per-epoch frame, state axes in display labels.

    :param snapshot: One entry of the list :func:`snapshot_callback` filled.
    :param labels: ``(K,)`` permutation from a model label to the label it is drawn as.
    :param states_drawn: Display labels of the states in the frame, the same in every frame.
    :param epochs_run: Epochs the fit ran.
    :param true_nll: The true model's NLL per step on the validation split.
    :param nll_kind: ``marginal`` or ``conditional``.
    """
    occupancy = _by_label(np.asarray(snapshot["occupancy"]), labels)
    return {
        "epoch": int(snapshot["epoch"]),
        "epochs": int(epochs_run),
        "n_states": len(occupancy),
        "states_in_use": int(states_in_use(occupancy).sum()),
        "states_drawn": list(states_drawn),
        "occupancy": occupancy.tolist(),
        "row_entropy": float(snapshot["row_entropy"]),
        "val_nll": float(snapshot["val_nll"]),
        "true_val_nll": float(true_nll),
        "nll_kind": nll_kind,
    }


def per_epoch_title(numbers: Mapping[str, Any]) -> str:
    kind = _nll_name(numbers["nll_kind"])
    value = f"{numbers['val_nll']:.4f}" if math.isfinite(numbers["val_nll"]) else "not finite"
    return (f"epoch {numbers['epoch']} of {numbers['epochs']}: "
            f"{numbers['states_in_use']} of {numbers['n_states']} states in use"
            + _scope(len(numbers["states_drawn"]), numbers["n_states"])
            + f"\nvalidation {kind} per step {value}; true model {numbers['true_val_nll']:.4f}")


def nll_limits(values: Sequence[float]) -> Tuple[float, float]:
    """Return one axis range that holds every finite value, with room left of the smallest."""
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return 0.0, 1.0
    low, high = min(finite), max(finite)
    span = (high - low) or max(abs(high), 1.0)
    return low - 0.25 * span, high + 0.08 * span


def draw_epoch_frame(
    title: str, numbers: Mapping[str, Any], points: np.ndarray, matrix: np.ndarray,
    limits: Tuple[float, float],
) -> np.ndarray:
    """Render one frame: the state graph, its matrix, and the validation NLL as a bar.

    Every axes has a fixed rectangle (no automatic layout), so nothing moves between two
    frames drawn with the same ``points`` and ``limits``.

    :param title: Frame title.
    :param numbers: :func:`per_epoch_numbers`.
    :param points: ``(n, 2)`` node coordinates of ``numbers["states_drawn"]``.
    :param matrix: ``(K, K)`` transition matrix of the epoch, in display labels.
    :param limits: NLL range of the bar, the same for every frame.
    :return: ``(height, width, 3)`` uint8 RGB at ``DPI``.
    """
    states = numbers["states_drawn"]
    drawn = np.nan_to_num(matrix[np.ix_(states, states)])
    share = np.nan_to_num(np.asarray(numbers["occupancy"]))[states]
    fig = plt.figure(figsize=FRAME_SIZE, dpi=DPI, facecolor="white")
    try:
        fig.suptitle(title, y=0.985, va="top", fontsize=11, fontweight="bold")
        _draw_graph(fig.add_axes((0.005, 0.225, 0.50, 0.64)), points, drawn, share, states,
                    state_colors(numbers["n_states"]))

        heat = fig.add_axes((0.585, 0.25, 0.32, 0.58))
        image = heat.imshow(drawn, vmin=0.0, vmax=1.0, cmap="viridis")
        heat.set_xticks(range(len(states)), states, fontsize=7 if len(states) > 8 else 9)
        heat.set_yticks(range(len(states)), states, fontsize=7 if len(states) > 8 else 9)
        heat.set_xlabel("to state", fontsize=9)
        heat.set_ylabel("from state", fontsize=9)
        heat.set_title("transition matrix", fontsize=10)
        if len(states) <= 8:
            for i, j in np.ndindex(drawn.shape):
                heat.text(j, i, f"{drawn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                          color="white" if drawn[i, j] < 0.6 else "black")
        fig.colorbar(image, cax=fig.add_axes((0.925, 0.25, 0.015, 0.58)))

        bar = fig.add_axes((0.085, 0.125, 0.38, 0.05))
        value, truth = numbers["val_nll"], numbers["true_val_nll"]
        if math.isfinite(value):
            bar.barh([0], [value - limits[0]], left=limits[0], height=0.8, color=_SAMPLED_COLOR)
        if math.isfinite(truth):
            bar.axvline(truth, color="#c0392b", linestyle="--", linewidth=1.4)
            bar.text(truth, 1.15, "true model", transform=bar.get_xaxis_transform(), ha="center",
                     va="bottom", fontsize=7.5, color="#c0392b")
        bar.set_xlim(*limits)
        bar.set_ylim(-0.5, 0.5)
        bar.set_yticks([])
        bar.tick_params(labelsize=8)
        bar.set_xlabel(f"validation {_nll_name(numbers['nll_kind'])} per step (nats), epoch {numbers['epoch']}",
                       fontsize=8.5)

        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    finally:
        plt.close(fig)


def save_png(out_path: Path, rgb: np.ndarray) -> None:
    """Write an ``(height, width, 3)`` uint8 array as a PNG at ``DPI``."""
    from PIL import Image

    Image.fromarray(rgb).save(out_path, dpi=(DPI, DPI))


def write_gif(out_path: Path, frames: Sequence[np.ndarray]) -> None:
    """Write RGB frames of one size as a looping GIF that rests on the last frame.

    :param out_path: GIF to write.
    :param frames: At least two ``(height, width, 3)`` uint8 arrays.
    """
    from PIL import Image

    images = [Image.fromarray(frame) for frame in frames]
    size = tuple(round(side * GIF_SCALE) for side in images[0].size)
    images = [image.resize(size, Image.Resampling.LANCZOS) for image in images]
    images[0].save(out_path, save_all=True, append_images=images[1:],
                   duration=[GIF_FRAME_MS] * (len(images) - 1) + [GIF_LAST_FRAME_MS], loop=0)

# --- the set ---------------------------------------------------------


def trainer_figures(
    model: NeuralHMM,
    split: HMMDataset,
    viz_dir: Path,
    *,
    path: np.ndarray,
    log_likelihood: np.ndarray,
    labels: np.ndarray,
    history: Mapping[str, Sequence[float]],
    learning_rate: float,
    nll_kind: str,
    true_nll: float,
    final_weights: bool,
    batch_size: int = 64,
    seed: int = 0,
    validation: Optional[HMMDataset] = None,
    snapshots: Sequence[Mapping[str, Any]] = (),
    viz_frequency: int = 0,
) -> Tuple[Dict[str, Callable[[], None]], Dict[str, str], Dict[str, Any], Dict[str, str]]:
    """Prepare the figures of one finished run of ``train_neural_hmm``.

    Nothing is measured or drawn here: each returned closure measures what it needs, writes
    one PNG into ``viz_dir`` and only then stores its numbers and its title, so a closure
    that raises leaves no entry. The caller runs the closures through a runner that
    contains their failures. Two closures write more than one PNG or none: ``per_epoch``
    writes ``per_epoch/epoch_NNN.png`` per snapshot, with numbers and a title under
    ``per_epoch/epoch_NNN``, and ``state_graph.gif``, which must run after it, animates the
    same frames and has no numbers of its own.

    :param model: The scored model (the best checkpoint, when there is one).
    :param split: The test split.
    :param viz_dir: Existing directory for the PNGs.
    :param path: ``(N, T)`` Viterbi states of ``model`` on ``split``, model labels, ``-1`` at padding.
    :param log_likelihood: ``(N,)`` per-sequence log-likelihood of ``model`` on ``split``.
    :param labels: ``(K,)`` permutation from a model label to the label it is drawn as.
    :param history: ``fit``'s history.
    :param learning_rate: The optimizer's constant learning rate.
    :param nll_kind: ``marginal`` or ``conditional``.
    :param true_nll: The true model's NLL per step on ``split``.
    :param final_weights: ``model`` holds the final weights because no checkpoint was
        written; every title then says so.
    :param batch_size: Sequences per forward pass.
    :param seed: Seed of the dwell-law simulation and of the samples.
    :param validation: The validation split; read only when there are snapshots, for the
        true model's NLL on it.
    :param snapshots: The list :func:`snapshot_callback` filled during ``fit``.
    :param viz_frequency: The run's ``--viz-frequency``; 0 means no snapshots were asked for.
    :return: ``(figures, not_applicable, numbers, titles)``: figure name to a zero-argument
        renderer; figure or ``figure.part`` to the reason it does not apply to ``model``;
        and two dicts that the renderers fill as they succeed.
    """
    parts = applicability(model)
    not_applicable = {name: reason for name, reason in parts.items() if reason is not None}
    if viz_frequency == 0:
        not_applicable["per_epoch"] = not_applicable["state_graph.gif"] = NO_SNAPSHOTS
    elif len(snapshots) < 2:
        not_applicable["state_graph.gif"] = TOO_FEW_FRAMES
    numbers: Dict[str, Any] = {}
    titles: Dict[str, str] = {}
    k = model.n_states
    potentials = model.mode == "discriminative"
    labels = np.asarray(labels)
    inputs: Dict[str, np.ndarray] = {"obs": split.obs, "mask": split.mask}
    if split.inputs is not None:
        inputs["inputs"] = split.inputs
    display_path = np.where(path >= 0, labels[np.maximum(path, 0)], -1)
    cache: Dict[str, Any] = {}

    def measured() -> Dict[str, Any]:
        if not cache:
            cache.update(measure(model, inputs, states=split.states, path=path, log_likelihood=log_likelihood,
                                 batch_size=batch_size, seed=seed))
        return cache

    def finish(name: str, figure_numbers: Dict[str, Any], title: str, draw: Callable[[Path, str], None]) -> None:
        if final_weights:
            title += "\nfinal weights, not a best checkpoint: val_loss was never finite"
        draw(viz_dir / f"{name}.png", title)
        numbers[name] = figure_numbers
        titles[name] = title

    def state_graph() -> None:
        m = measured()
        learned = _matrix_by_label(m["transition"], labels)
        true = mean_true_transition(split.true_hmm, split.inputs, split.mask)
        true_share = np.bincount(split.states[split.states >= 0], minlength=k) / (split.states >= 0).sum()
        found = state_graph_numbers(_by_label(m["occupancy"], labels))
        finish("state_graph", found, state_graph_title(found),
               lambda out, title: plot_state_graph(out, title, found, learned, true, true_share, potentials))

    def state_cards() -> None:
        m = measured()
        matrix = _matrix_by_label(m["transition"], labels)
        emission = None
        if m["emission"] is not None:
            emission = {name: _by_label(value, labels) for name, value in m["emission"].items()}
        true_emission = _true_emission(split)
        found = state_cards_numbers(_by_label(m["occupancy"], labels), matrix, emission, true_emission,
                                    parts["state_usage.dwell_law"])
        note = ("emission parameters read x_<t: the posterior-weighted mean over the valid test steps is drawn"
                if emission is not None and model.emission_context == "autoregressive" else "")
        finish("state_cards", found, state_cards_title(found),
               lambda out, title: plot_state_cards(out, title, found, matrix, emission, true_emission,
                                                   potentials, note))

    def beliefs() -> None:
        m = measured()
        found = beliefs_numbers(m["nll_per_sequence"], nll_kind)
        order = np.argsort(labels)
        filtering = None if m["filtering"] is None else m["filtering"][:, :, order]
        finish("beliefs", found, beliefs_title(found),
               lambda out, title: plot_beliefs(out, title, found, split, display_path,
                                               m["posteriors"][:, :, order], filtering, k))

    def state_usage() -> None:
        m = measured()
        runs = {"Viterbi": (labels[m["viterbi_runs"][0]], m["viterbi_runs"][1]), "true states": m["true_runs"]}
        if m["law_runs"] is not None:
            runs["learned chain, simulated"] = (labels[m["law_runs"][0]], m["law_runs"][1])
        found = state_usage_numbers(_by_label(m["occupancy"], labels), runs)
        finish("state_usage", found, state_usage_title(found),
               lambda out, title: plot_state_usage(out, title, found, runs))

    def generated() -> None:
        sample = generate(model, inputs, seed, GENERATED_SEQUENCES)
        real = split.obs[:len(sample["mask"])]
        vocab_size = model.vocab_size if model.obs_type == "categorical" else None
        found = generated_numbers(sample["obs"], real, sample["mask"], vocab_size)
        note = "each sample has the length and the exogenous input of its test sequence" if split.inputs is not None \
            else "each sample has the length of its test sequence"
        finish("generated", found, generated_title(found),
               lambda out, title: plot_generated(out, title, found, sample["obs"], real, sample["mask"],
                                                 vocab_size, note))

    def surprise() -> None:
        m = measured()
        median = beliefs_numbers(m["nll_per_sequence"], nll_kind)["sequences"]["median"]
        found = surprise_numbers(m["step_nll"], split.states, median)
        finish("surprise", found, surprise_title(found),
               lambda out, title: plot_surprise(out, title, found, m["step_nll"], split.states, display_path, k))

    def training_dashboard() -> None:
        found = dashboard_numbers(history, learning_rate, true_nll, nll_kind)
        finish("training_dashboard", found, dashboard_title(found),
               lambda out, title: plot_training_dashboard(out, title, found, history, snapshots))

    frames: List[np.ndarray] = []

    def per_epoch() -> None:
        m = measured()
        hmm = validation.true_hmm
        true_val_nll = (true_conditional_nll_per_step(hmm, validation.obs, validation.states, validation.mask)
                        if nll_kind == "conditional"
                        else true_nll_per_step(hmm, validation.obs, validation.mask, validation.inputs))
        # One layout, from the scored model's matrix: the same nodes at the same places as
        # in state_graph.png, in every frame.
        final = state_graph_numbers(_by_label(m["occupancy"], labels))
        states = final["states_drawn"]
        points = kamada_kawai_layout(edge_lengths(_matrix_by_label(m["transition"], labels)[np.ix_(states, states)]))
        limits = nll_limits([true_val_nll, *(snapshot["val_nll"] for snapshot in snapshots)])
        (viz_dir / "per_epoch").mkdir(exist_ok=True)
        drawn = []
        for snapshot in snapshots:
            found = per_epoch_numbers(snapshot, labels, states, len(history["loss"]), true_val_nll, nll_kind)
            title = per_epoch_title(found)
            if final_weights:
                title += ("\nnode layout and state labels from the "
                          "final weights, not a best checkpoint: val_loss was never finite")
            frame = draw_epoch_frame(title, found, points, _matrix_by_label(snapshot["transition"], labels), limits)
            name = f"per_epoch/epoch_{found['epoch']:03d}"
            save_png(viz_dir / f"{name}.png", frame)
            numbers[name] = found
            titles[name] = title
            drawn.append(frame)
        frames.extend(drawn)

    def state_graph_gif() -> None:
        if len(frames) != len(snapshots):
            raise RuntimeError("the per-epoch frames were not drawn, so there is nothing to animate")
        write_gif(viz_dir / "state_graph.gif", frames)

    renderers = (state_graph, state_cards, beliefs, state_usage, generated, surprise, training_dashboard)
    figures = {render.__name__: render for render in renderers if render.__name__ not in not_applicable}
    if snapshots:
        figures["per_epoch"] = per_epoch
        if "state_graph.gif" not in not_applicable:
            figures["state_graph.gif"] = state_graph_gif
    return figures, not_applicable, numbers, titles
