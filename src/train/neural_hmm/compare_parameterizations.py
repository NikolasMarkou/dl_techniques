"""Compare square-root simplex coordinates with softmax logits on an aliased room.

The small-room study of Lazaro-Gredilla et al. (2026, Section 4 and Appendix C). An agent
walks a 4 x 5 room with four headings (80 poses) and sees only the symbol of its cell: eight
wall and corner symbols, and one ninth symbol shared by the six interior cells. A
clone-structured HMM (32 clones per symbol, one transition matrix per action) is fitted to a
20,000-step walk twice, with everything equal (data, support, starting probabilities,
minibatches, Adam) except how the transition rows are stored: ``softmax`` logits or
``square_root`` coordinates of :class:`StaticTransition`.

One run does, in order:

1. draws the walks and refuses a validation or test walk that holds a
   ``(symbol, action, symbol)`` triple its training walk never shows;
2. the grid: every walk x arm x learning rate, 30 fits of 2,000 updates;
3. selects ONE rate per arm, by the mean validation NLL over the walks;
4. the consolidation phase: from each walk's square-root fit at the selected rate, 1,000 more
   updates at a tenth of the rate, with ``0.1 * H(mean filtering belief)`` added to the loss
   and, as the control, without it;
5. writes ``summary.json``, derived only from ``rows.jsonl``.

A walk, chunk or segment of ``L`` steps holds ``L`` actions and ``L + 1`` observations. The
first observation is conditioned on (the filter starts uniform over the clones of its symbol)
and the other ``L`` are predicted.

Every fit is one line of ``rows.jsonl``, written after its weights. A killed run is resumed by
the same command: finished fits are skipped, and a changed configuration is refused.

Usage::

    python -m train.neural_hmm.compare_parameterizations --output-dir <directory>
    python -m train.neural_hmm.compare_parameterizations --pilot --output-dir <directory>
    python -m train.neural_hmm.compare_parameterizations --figures --output-dir <directory>

``--pilot`` runs one fit per arm at the middle rate of walk 0 plus a short consolidation fit,
and records timing and finiteness only, no score.

``--figures`` draws a finished run from its saved fits (:mod:`train.neural_hmm.room_figures`):
``room_maps.png``, ``room_errors.png``, ``per_walk.png`` and ``figures.json``, all in
``<directory>/visualizations/``. It trains nothing and changes no other file of the run.
"""

import argparse
import gc
import json
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import keras
import numpy as np

from dl_techniques.models.probabilistic.neural_hmm import inference
from dl_techniques.models.probabilistic.neural_hmm.transitions import StaticTransition
from dl_techniques.optimization import optimizer_builder
from dl_techniques.utils.logger import logger
from train.common import DEFAULT_SEED, set_seeds, setup_gpu

# ---------------------------------------------------------------------
# The protocol. Changing any of these is a different experiment.
# ---------------------------------------------------------------------

ROWS, COLS = 4, 5
HEADINGS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # north, east, south, west
ACTIONS = ("left", "right", "forward")
N_SYMBOLS = 9

TRAIN_STEPS = 20_000
EVAL_STEPS = 4_000
SEGMENT_STEPS = 200
CHUNK_STEPS = 32
BATCH_SIZE = 64

ARMS = ("square_root", "softmax")
RATES: Dict[str, Tuple[float, ...]] = {"square_root": (0.2, 0.6, 2.0), "softmax": (0.03, 0.1, 0.3)}
RADIUS = 2.0
TOTAL_CONCENTRATION = 2.5
PROBABILITY_FLOOR = 1e-30
ADAM = {"type": "adam", "beta_1": 0.9, "beta_2": 0.999, "epsilon": 1e-8}

CONSOLIDATION_ARM = "square_root"
CONSOLIDATION_LAMBDAS = (0.1, 0.0)
CONSOLIDATION_RATE_FRACTION = 0.1

#: A clone is in use if its filtering mass, summed over the test walk, exceeds this.
IN_USE_MASS = 1.0

#: The pre-registered bar: square_root recovers MORE transitions on at least this many walks.
BAR_WALKS, BAR_MIN_WINS = 5, 4

#: Third axis of every data stream ``[seed, tag, walk]``. One length for all streams:
#: ``SeedSequence`` pads with zeros, so ``[s, t]`` and ``[s, t, 0]`` are the same stream.
STREAM_TRAIN, STREAM_VALIDATION, STREAM_TEST, STREAM_INIT, STREAM_CHUNKS, STREAM_CONSOLIDATION = range(1, 7)

PILOT_CONSOLIDATION_UPDATES = 100
_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------
# The room and its walks
# ---------------------------------------------------------------------


class Room:
    """A grid of cells and four headings, with the symbol each cell shows.

    A pose is ``(row * cols + col) * 4 + heading``.

    :param rows: Cells from north to south; at least 3.
    :param cols: Cells from west to east; at least 3.
    """

    def __init__(self, rows: int = ROWS, cols: int = COLS) -> None:
        if rows < 3 or cols < 3:
            raise ValueError(f"A room needs corners, walls and an interior: got {rows} x {cols}.")
        self.rows, self.cols = rows, cols
        self.n_poses = rows * cols * 4
        self.symbol_of = np.zeros(self.n_poses, dtype=np.int64)
        self.successor = np.zeros((len(ACTIONS), self.n_poses), dtype=np.int64)
        for row in range(rows):
            for col in range(cols):
                symbol = self._symbol(row, col)
                for heading, (down, right) in enumerate(HEADINGS):
                    pose = (row * cols + col) * 4 + heading
                    self.symbol_of[pose] = symbol
                    cell = pose - heading
                    self.successor[0, pose] = cell + (heading - 1) % 4
                    self.successor[1, pose] = cell + (heading + 1) % 4
                    inside = 0 <= row + down < rows and 0 <= col + right < cols
                    self.successor[2, pose] = ((row + down) * cols + col + right) * 4 + heading if inside else pose

    def _symbol(self, row: int, col: int) -> int:
        north, south = row == 0, row == self.rows - 1
        west, east = col == 0, col == self.cols - 1
        if (north or south) and (west or east):
            return 2 * int(south) + int(east)  # corners: NW 0, NE 1, SW 2, SE 3
        for symbol, on_wall in ((4, north), (5, south), (6, west), (7, east)):
            if on_wall:
                return symbol
        return 8


class Walk(NamedTuple):
    """``poses`` and ``symbols`` of shape ``(N + 1,)``; ``actions`` of shape ``(N,)``, where
    ``actions[t]`` moves the agent from ``poses[t]`` to ``poses[t + 1]``."""

    poses: np.ndarray
    actions: np.ndarray
    symbols: np.ndarray


def sample_walk(room: Room, steps: int, rng: np.random.Generator) -> Walk:
    """Draw a walk with a uniform start pose and uniform actions.

    :param room: The room.
    :param steps: Number of actions ``N``.
    :param rng: Source of the start pose and the actions.
    :return: The walk, with ``N + 1`` observations.
    """
    poses = np.empty(steps + 1, dtype=np.int64)
    poses[0] = rng.integers(room.n_poses)
    actions = rng.integers(0, len(ACTIONS), steps)
    for t, action in enumerate(actions):
        poses[t + 1] = room.successor[action, poses[t]]
    return Walk(poses, actions, room.symbol_of[poses])


def stream(seed: int, tag: int, walk: int = 0) -> np.random.Generator:
    """Return the generator of one purpose (``STREAM_*``) of one training walk."""
    return np.random.default_rng([seed, tag, walk])


def transition_support(walk: Walk) -> np.ndarray:
    """Return ``(actions, symbols, symbols)`` booleans: the triples ``walk`` shows.

    :param walk: A walk.
    :return: ``support[a, o, o']`` is True if action ``a`` was seen to lead from ``o`` to ``o'``.
    """
    support = np.zeros((len(ACTIONS), N_SYMBOLS, N_SYMBOLS), dtype=bool)
    support[walk.actions, walk.symbols[:-1], walk.symbols[1:]] = True
    return support


def refuse_unseen_triples(support: np.ndarray, walk: Walk, name: str) -> None:
    """Refuse a held-out walk that the clone HMM would give probability 0.

    :param support: :func:`transition_support` of the training walk.
    :param walk: The held-out walk.
    :param name: What the walk is, for the message.
    :raises ValueError: If ``walk`` holds a triple outside ``support``; the first one is named.
    """
    unseen = np.flatnonzero(~support[walk.actions, walk.symbols[:-1], walk.symbols[1:]])
    if unseen.size:
        t = int(unseen[0])
        raise ValueError(
            f"The {name} walk holds the triple (symbol {walk.symbols[t]}, action {ACTIONS[walk.actions[t]]}, "
            f"symbol {walk.symbols[t + 1]}) at step {t + 1}, which the training walk never shows. "
            "Every fit would score it with probability 0; no fit was started."
        )


class Walks(NamedTuple):
    """Every walk of a run: one training walk per index, one validation and one test walk."""

    room: Room
    train: List[Walk]
    support: List[np.ndarray]
    validation: Walk
    test: Walk


def prepare_walks(seed: int, n_walks: int) -> Walks:
    """Draw the walks of a run and check the held-out ones against every training support.

    :param seed: The run's seed.
    :param n_walks: Number of training walks.
    :return: The walks.
    :raises ValueError: If a held-out walk holds a triple unseen in a training walk.
    """
    room = Room()
    validation = sample_walk(room, EVAL_STEPS, stream(seed, STREAM_VALIDATION))
    test = sample_walk(room, EVAL_STEPS, stream(seed, STREAM_TEST))
    train = [sample_walk(room, TRAIN_STEPS, stream(seed, STREAM_TRAIN, w)) for w in range(n_walks)]
    support = [transition_support(walk) for walk in train]
    for w in range(n_walks):
        refuse_unseen_triples(support[w], validation, f"validation (against training walk {w})")
        refuse_unseen_triples(support[w], test, f"test (against training walk {w})")
    return Walks(room, train, support, validation, test)


def clone_masks(support: np.ndarray, clones: int) -> Tuple[np.ndarray, np.ndarray]:
    """Expand a symbol-level support to clones.

    Clone ``symbol * clones + c`` emits ``symbol``.

    :param support: :func:`transition_support` of a training walk.
    :param clones: Clones per symbol.
    :return: ``(keep, supported)``. ``keep`` is ``(actions, K, K)``, the entries a transition
        layer may use; ``supported`` is ``(actions, K)``, False where the clone's symbol was
        never seen with that action. Such a row has no destination, and a layer needs one, so
        it is all True in ``keep``: read ``supported``, not ``keep``, to know it exists.
    """
    symbol = np.repeat(np.arange(support.shape[1]), clones)
    keep = support[:, symbol[:, None], symbol[None, :]].copy()
    supported = keep.any(axis=2)
    keep[~supported] = True
    return keep, supported


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------


def encode(actions: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    """Encode each step as the index of its transition block.

    :param actions: ``(B, L)`` actions.
    :param symbols: ``(B, L + 1)`` symbols.
    :return: ``(B, L + 1)`` int32: ``a_t * S^2 + o_{t-1} * S + o_t`` for ``t >= 1``. Slot 0 is
        never read as a transition; it holds ``o_0 * S + o_0``, so ``code % S`` is ``o_t`` at
        every step.
    """
    codes = np.empty(symbols.shape, dtype=np.int32)
    codes[:, 0] = symbols[:, 0] * N_SYMBOLS + symbols[:, 0]
    codes[:, 1:] = (actions * N_SYMBOLS + symbols[:, :-1]) * N_SYMBOLS + symbols[:, 1:]
    return codes


def draw_chunks(walk: Walk, n_chunks: int, rng: np.random.Generator) -> np.ndarray:
    """Draw the training chunks of a whole fit, in the order the updates read them.

    :param walk: The training walk.
    :param n_chunks: ``updates * BATCH_SIZE``.
    :param rng: Source of the chunk starts.
    :return: ``(n_chunks, CHUNK_STEPS + 1)`` codes, see :func:`encode`.
    """
    starts = rng.integers(0, len(walk.actions) - CHUNK_STEPS + 1, n_chunks)
    steps = starts[:, None] + np.arange(CHUNK_STEPS + 1)
    return encode(walk.actions[steps[:, :-1]], walk.symbols[steps])


def gather_blocks(log_A: Any, codes: Any, clones: int) -> Any:
    """Return the ``clones x clones`` transition block of every step.

    :param log_A: ``(actions, K, K)`` log transition matrices, ``K = N_SYMBOLS * clones``.
    :param codes: ``(B, T)`` block indices from :func:`encode`.
    :param clones: Clones per symbol.
    :return: ``(B, T, clones, clones)``: at ``t >= 1``, the log-probabilities of moving under
        ``a_t`` from a clone of ``o_{t-1}`` (row) into a clone of ``o_t`` (column).
    """
    n_actions = len(ACTIONS)
    # DECISION plan-2026-12-16T123229-904e59a9/D-007
    # Do NOT hand forward_log_likelihood the full (B, T, K, K) matrices: with 0/1 emissions
    # alpha is exactly 0 outside the clones of o_t, so these blocks give the same likelihood
    # at 1/81 of the size (680 MB per copy otherwise). Keep the axis order: source clone
    # before destination clone. See decisions.md D-007.
    blocks = keras.ops.reshape(log_A, (n_actions, N_SYMBOLS, clones, N_SYMBOLS, clones))
    blocks = keras.ops.transpose(blocks, (0, 1, 3, 2, 4))
    blocks = keras.ops.reshape(blocks, (n_actions * N_SYMBOLS * N_SYMBOLS, clones, clones))
    return keras.ops.take(blocks, codes, axis=0)


def belief_entropy(beliefs: Any, codes: Any, clones: int) -> Any:
    """Return the entropy in nats of the mean filtering belief, over all ``K`` clones.

    :param beliefs: ``(B, T, clones)`` beliefs over the clones of each step's symbol.
    :param codes: ``(B, T)`` block indices from :func:`encode`; they carry each step's symbol.
    :param clones: Clones per symbol.
    :return: A scalar.
    """
    symbol = keras.ops.one_hot(keras.ops.mod(codes, N_SYMBOLS), N_SYMBOLS, dtype=beliefs.dtype)
    mass = keras.ops.reshape(keras.ops.einsum("bts,btc->sc", symbol, beliefs), (N_SYMBOLS * clones,))
    mean = mass / keras.ops.sum(mass)
    return -keras.ops.sum(mean * keras.ops.log(mean + 1e-30))


class CloneHMM(keras.Model):
    """An action-conditioned clone HMM: one :class:`StaticTransition` per action.

    Emissions are 0/1 and the start is uniform over the clones of the first symbol, so the
    transition rows are the only weights the loss reads; the layers' own ``pi`` weights are
    unused. Called on codes ``(B, T)`` it returns the transition blocks ``(B, T, C, C)``, and
    its loss is the NLL in nats per predicted observation, plus ``lam`` times
    :func:`belief_entropy` of the filtering beliefs.

    :param keep: ``(actions, K, K)`` allowed entries, from :func:`clone_masks`.
    :param clones: Clones per symbol.
    :param parameterization: ``softmax`` or ``square_root``.
    :param lam: Weight of the entropy term.
    """

    def __init__(self, keep: np.ndarray, clones: int, parameterization: str, lam: float = 0.0) -> None:
        super().__init__()
        self.clones = clones
        self.lam = lam
        self.transitions = [
            StaticTransition(
                N_SYMBOLS * clones, allowed_transitions=keep[a], self_loop_init=0.0,
                parameterization=parameterization, coordinate_radius=RADIUS, name=f"action_{a}",
            )
            for a in range(len(ACTIONS))
        ]

    def build(self, input_shape: Any) -> None:
        for layer in self.transitions:
            layer.build((1, 1, 1))
        super().build(input_shape)

    def call(self, inputs: Any, training: Optional[bool] = None) -> Any:
        probe = keras.ops.zeros((1, 1, 1), dtype="float32")
        log_A = keras.ops.stack([layer(probe)[1][0, 0] for layer in self.transitions])
        return gather_blocks(log_A, inputs, self.clones)

    def compute_loss(
            self, x: Any = None, y: Any = None, y_pred: Any = None, sample_weight: Any = None, training: bool = True,
    ) -> Any:
        shape = keras.ops.shape(y_pred)
        batch, steps = shape[0], shape[1]
        log_pi = keras.ops.full((batch, self.clones), -np.log(self.clones), dtype="float32")
        log_emit = keras.ops.zeros((batch, steps, self.clones), dtype="float32")
        mask = keras.ops.ones((batch, steps), dtype="float32")
        log_z = inference.forward_log_likelihood(log_pi, y_pred, log_emit, mask)
        loss = -keras.ops.mean(log_z) / keras.ops.cast(steps - 1, "float32")
        if self.lam:
            beliefs = inference.filtering_beliefs(log_pi, y_pred, log_emit, mask)
            loss = loss + self.lam * belief_entropy(beliefs, x, self.clones)
        return loss


def initial_probabilities(keep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw the starting transition rows both arms share.

    :param keep: ``(actions, K, K)`` allowed entries; every row has at least one.
    :param rng: Source of the draws.
    :return: ``(actions, K, K)`` float64: each row a Dirichlet draw of total concentration
        ``TOTAL_CONCENTRATION`` over its allowed entries, floored at ``PROBABILITY_FLOOR`` and
        renormalized; exactly 0 elsewhere.
    """
    p = np.zeros(keep.shape, dtype=np.float64)
    for index in np.ndindex(keep.shape[:2]):
        allowed = keep[index]
        n = int(allowed.sum())
        # DECISION plan-2026-12-16T123229-904e59a9/D-007
        # Keep the floor, and apply it before either arm maps p. Without it some draws have a
        # sqrt(p) that is 0 in float32, and a zero coordinate has a zero gradient: the
        # square-root arm would start with dead entries. See decisions.md D-007.
        row = np.maximum(rng.dirichlet(np.full(n, TOTAL_CONCENTRATION / n)), PROBABILITY_FLOOR)
        p[index][allowed] = row / row.sum()
    return p


def assign_probabilities(model: CloneHMM, p: np.ndarray, keep: np.ndarray) -> None:
    """Set a built model's transition rows to ``p``, in the model's own parameterization.

    :param model: A built model.
    :param p: ``(actions, K, K)`` row-stochastic on ``keep``.
    :param keep: ``(actions, K, K)`` allowed entries.
    """
    for a, layer in enumerate(model.transitions):
        if layer.parameterization == "square_root":
            values = RADIUS * np.sqrt(p[a])
        else:
            values = np.log(np.where(keep[a], p[a], 1.0))
        layer.transition_logits.assign(values.astype(np.float32))


class _Progress(keras.callbacks.Callback):
    """Time every update, log progress, and stop at a non-finite loss.

    :param label: What is being fitted, for the log lines.
    :param updates: Updates of the fit.
    """

    def __init__(self, label: str, updates: int) -> None:
        super().__init__()
        self.label, self.updates = label, updates
        self.every = max(1, updates // 10)
        self.seconds: List[float] = []
        self.nonfinite_update: Optional[int] = None
        self._start = 0.0

    def on_train_batch_begin(self, batch: int, logs: Any = None) -> None:
        self._start = time.perf_counter()

    def on_train_batch_end(self, batch: int, logs: Any = None) -> None:
        loss = float(logs["loss"])  # the mean so far; non-finite from the first non-finite update on
        self.seconds.append(time.perf_counter() - self._start)
        done = batch + 1
        if not np.isfinite(loss):
            self.nonfinite_update = done
            self.model.stop_training = True
            logger.warning(f"{self.label}: non-finite loss at update {done}; the fit is stopped")
        elif done % self.every == 0 or done == self.updates:
            elapsed = sum(self.seconds)
            left = elapsed / done * (self.updates - done)
            logger.info(
                f"{self.label}: update {done}/{self.updates}, mean loss {loss:.4f}, "
                f"{elapsed:.0f} s done, about {left:.0f} s left in this fit"
            )


# ---------------------------------------------------------------------
# Scoring, in numpy float64 and independent of the training graph
# ---------------------------------------------------------------------


def probabilities_from_weights(weights: np.ndarray, keep: np.ndarray, parameterization: str) -> np.ndarray:
    """Return the transition probabilities a weight array stands for.

    :param weights: ``(..., K, K)`` logits or square-root coordinates.
    :param keep: ``(..., K, K)`` allowed entries; every row has at least one.
    :param parameterization: ``softmax`` or ``square_root``.
    :return: ``(..., K, K)`` float64, rows summing to 1 and exactly 0 outside ``keep``. A row
        of coordinates that are all 0 is uniform over its allowed entries.
    """
    w = np.asarray(weights, dtype=np.float64)
    if parameterization == "square_root":
        mass = np.square(np.where(keep, w, 0.0))
        dead = mass.sum(axis=-1, keepdims=True) == 0
        mass = np.where(dead, keep.astype(np.float64), mass)
    else:
        z = np.where(keep, w, -np.inf)
        mass = np.exp(z - z.max(axis=-1, keepdims=True))
    return mass / mass.sum(axis=-1, keepdims=True)


def probabilities_of(model: CloneHMM, keep: np.ndarray) -> np.ndarray:
    """Return a model's ``(actions, K, K)`` transition probabilities in float64."""
    return np.stack([
        probabilities_from_weights(layer.transition_logits.numpy(), keep[a], layer.parameterization)
        for a, layer in enumerate(model.transitions)
    ])


def filter_clones(p: np.ndarray, actions: np.ndarray, symbols: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Run the scaled forward recursion of the clone HMM.

    :param p: ``(actions, K, K)`` transition probabilities.
    :param actions: ``(B, L)`` actions.
    :param symbols: ``(B, L + 1)`` symbols.
    :return: ``(beliefs, log_prob)``. ``beliefs`` is ``(B, L + 1, clones)``, the filtering
        distribution over the clones of each step's symbol; ``log_prob`` is ``(B,)``, the
        natural log of ``p(o_1 .. o_L | o_0, a_1 .. a_L)``, ``-inf`` if no path allows it.
    """
    n_actions, n_clones_total, _ = p.shape
    clones = n_clones_total // N_SYMBOLS
    blocks = p.reshape(n_actions, N_SYMBOLS, clones, N_SYMBOLS, clones).transpose(0, 1, 3, 2, 4)
    batch, length = actions.shape
    beliefs = np.zeros((batch, length + 1, clones))
    alpha = np.full((batch, clones), 1.0 / clones)
    beliefs[:, 0] = alpha
    log_prob = np.zeros(batch)
    for t in range(length):
        alpha = np.einsum("bi,bij->bj", alpha, blocks[actions[:, t], symbols[:, t], symbols[:, t + 1]])
        scale = alpha.sum(axis=1)
        with np.errstate(divide="ignore"):
            log_prob += np.log(scale)
        alpha = alpha / np.where(scale > 0, scale, 1.0)[:, None]
        beliefs[:, t + 1] = alpha
    return beliefs, log_prob


def segments(walk: Walk, length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cut a walk into consecutive segments of ``length`` steps.

    :param walk: The walk; its number of steps must be a multiple of ``length``.
    :param length: Steps per segment.
    :return: ``(actions (n, length), symbols (n, length + 1))``. Neighbouring segments share
        the observation between them: it ends one and is conditioned on by the next.
    :raises ValueError: If the walk does not divide into whole segments.
    """
    steps = len(walk.actions)
    if steps % length:
        raise ValueError(f"A walk of {steps} steps does not divide into segments of {length}.")
    index = np.arange(steps // length)[:, None] * length + np.arange(length + 1)
    return walk.actions[index[:, :-1]], walk.symbols[index]


def nll_bits(p: np.ndarray, walk: Walk) -> float:
    """Return the NLL of a walk in bits per predicted observation, over its segments.

    :param p: ``(actions, K, K)`` transition probabilities.
    :param walk: A validation or test walk.
    :return: Bits per observation; ``inf`` if some observation has probability 0.
    """
    log_prob = filter_clones(p, *segments(walk, SEGMENT_STEPS))[1]
    return float(-log_prob.sum() / (len(walk.actions) * np.log(2.0)))


def floor_bits(room: Room, walk: Walk) -> float:
    """Return the NLL of the true model on a walk, in bits per predicted observation.

    Same segments as :func:`nll_bits`; each starts from the uniform belief over the POSES
    that show its first symbol.

    :param room: The room that produced the walk.
    :param walk: A validation or test walk.
    :return: Bits per observation.
    """
    actions, symbols = segments(walk, SEGMENT_STEPS)
    batch, length = actions.shape
    move = np.zeros((len(ACTIONS), room.n_poses, room.n_poses))
    for a in range(len(ACTIONS)):
        move[a, np.arange(room.n_poses), room.successor[a]] = 1.0
    belief = (room.symbol_of[None, :] == symbols[:, :1]).astype(np.float64)
    belief /= belief.sum(axis=1, keepdims=True)
    log_prob = np.zeros(batch)
    for t in range(length):
        belief = np.einsum("bi,bij->bj", belief, move[actions[:, t]])
        belief *= room.symbol_of[None, :] == symbols[:, t + 1, None]
        scale = belief.sum(axis=1)
        log_prob += np.log(scale)
        belief /= scale[:, None]
    return float(-log_prob.sum() / (batch * length * np.log(2.0)))


def clone_diagnostics(p: np.ndarray, supported: np.ndarray, room: Room, walk: Walk) -> Dict[str, np.ndarray]:
    """Label the clones of a fitted model with poses, and mark the transitions they have right.

    Shared by :func:`recovery_metrics` and the figures of a finished run, so both read one definition.

    :param p: ``(actions, K, K)`` transition probabilities, finite.
    :param supported: ``(actions, K)``, from :func:`clone_masks`.
    :param room: The room, for the true successor of a pose.
    :param walk: The test walk; it is filtered as one sequence, and its poses label the clones.
    :return: ``label`` ``(K,)``, the pose of each clone (-1 for a clone with no mass);
        ``occupancy`` ``(K,)``, its filtering mass summed over the walk; ``in_use`` ``(n,)``, the
        ids of the clones in use; ``status`` ``(actions, n)``, per action and clone in use: 1 if
        the most likely next clone is labelled with the true successor, 0 if not, -1 if the
        clone has no support for the action.
    """
    n_total = p.shape[1]
    clones = n_total // N_SYMBOLS
    beliefs = filter_clones(p, walk.actions[None], walk.symbols[None])[0][0]
    mass = np.zeros((n_total, room.n_poses))
    clone_at = walk.symbols[:, None] * clones + np.arange(clones)
    np.add.at(mass, (clone_at, np.broadcast_to(walk.poses[:, None], clone_at.shape)), beliefs)
    total = mass.sum(axis=1)
    # DECISION plan-2026-12-16T123229-904e59a9/D-014
    # Labels and use come from the FILTERING posterior on the TEST walk, and pairs run over
    # clones in use. Do NOT switch to a Viterbi path, to the training walk, to smoothed
    # posteriors or to (pose, action) pairs: the definitions were pre-registered before the
    # first fit. See decisions.md D-014.
    label = np.where(total > 0, mass.argmax(axis=1), -1)
    in_use = np.flatnonzero(total > IN_USE_MASS)
    status = np.zeros((len(ACTIONS), len(in_use)), dtype=np.int8)
    for i, clone in enumerate(in_use):
        for action in range(len(ACTIONS)):
            # A row without support has no most likely next clone; argmax would invent one.
            if not supported[action, clone]:
                status[action, i] = -1
            else:
                status[action, i] = label[p[action, clone].argmax()] == room.successor[action, label[clone]]
    return {"label": label, "occupancy": total, "in_use": in_use, "status": status}


def recovery_metrics(p: np.ndarray, supported: np.ndarray, room: Room, walk: Walk) -> Dict[str, Any]:
    """Count the clones in use on a walk and the transitions they have right.

    :param p: ``(actions, K, K)`` transition probabilities, finite.
    :param supported: ``(actions, K)``, from :func:`clone_masks`.
    :param room: The room, for the true successor of a pose.
    :param walk: The test walk; it is filtered as one sequence, and its poses label the clones.
    :return: ``active_clones``, ``pairs``, ``pairs_recovered``, ``pairs_without_support``,
        ``recovered`` (the fraction, 0 with no pair) and ``exact``.
    """
    diagnostics = clone_diagnostics(p, supported, room, walk)
    in_use, status = diagnostics["in_use"], diagnostics["status"]
    recovered, unsupported = int((status == 1).sum()), int((status == -1).sum())
    pairs = len(in_use) * len(ACTIONS)
    return {
        "active_clones": int(len(in_use)),
        "pairs": int(pairs),
        "pairs_recovered": int(recovered),
        "pairs_without_support": int(unsupported),
        "recovered": recovered / pairs if pairs else 0.0,
        "exact": bool(pairs and recovered == pairs),
    }


# ---------------------------------------------------------------------
# One fit
# ---------------------------------------------------------------------


class FitSpec(NamedTuple):
    """What identifies one fit, and how many updates it runs."""

    phase: str  # "grid", "consolidation" or "pilot"
    walk: int
    arm: str
    rate: float  # the rate the optimizer starts at
    lam: float
    updates: int
    start_from: Optional[Path]  # weights to continue from; None for the shared Dirichlet start

    @property
    def key(self) -> Tuple[str, int, str, float, float]:
        return (self.phase, self.walk, self.arm, self.rate, self.lam)

    @property
    def filename(self) -> str:
        return f"{self.phase}_w{self.walk}_{self.arm}_{self.rate:g}_lam{self.lam:g}.weights.h5"


def row_key(row: Dict[str, Any]) -> Tuple[str, int, str, float, float]:
    return (row["phase"], row["walk"], row["arm"], row["rate"], row["lam"])


def _head_sha() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _device() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return f"{','.join(keras.distribution.list_devices())} (CUDA_VISIBLE_DEVICES={visible!r})"


def run_fit(spec: FitSpec, walks: Walks, args: argparse.Namespace, weights_path: Path, label: str) -> Dict[str, Any]:
    """Run one fit, save its weights and return its row.

    :param spec: Which fit.
    :param walks: The run's walks.
    :param args: Parsed arguments.
    :param weights_path: Where the final weights go; replaced atomically.
    :param label: What the progress lines call this fit.
    :return: The row, not yet written. A pilot row holds timing and finiteness only.
    """
    started = time.perf_counter()
    keras.utils.clear_session()
    gc.collect()
    set_seeds(args.seed + 1009 * spec.walk)
    clones = args.clones_per_symbol
    keep, supported = clone_masks(walks.support[spec.walk], clones)
    model = CloneHMM(keep, clones, spec.arm, lam=spec.lam)
    model.build((None, CHUNK_STEPS + 1))
    if spec.start_from is None:
        assign_probabilities(model, initial_probabilities(keep, stream(args.seed, STREAM_INIT, spec.walk)), keep)
    else:
        model.load_weights(spec.start_from)
    # Both arms and all rates of a walk read the same chunks; so do the two consolidation fits.
    tag = STREAM_CHUNKS if spec.start_from is None else STREAM_CONSOLIDATION
    chunks = draw_chunks(walks.train[spec.walk], spec.updates * BATCH_SIZE, stream(args.seed, tag, spec.walk))
    model.compile(optimizer=optimizer_builder(
        dict(ADAM), keras.optimizers.schedules.CosineDecay(spec.rate, spec.updates)))
    progress = _Progress(label, spec.updates)
    model.fit(chunks, batch_size=BATCH_SIZE, epochs=1, shuffle=False, verbose=0, callbacks=[progress])
    if progress.nonfinite_update is None and len(progress.seconds) != spec.updates:
        raise RuntimeError(f"{label}: expected {spec.updates} updates, fit ran {len(progress.seconds)}.")

    partial = weights_path.with_name(f".partial_{weights_path.name}")
    model.save_weights(partial)
    os.replace(partial, weights_path)

    scoring_started = time.perf_counter()
    loss_finite = progress.nonfinite_update is None
    weights_finite = all(np.isfinite(layer.transition_logits.numpy()).all() for layer in model.transitions)
    scores: Dict[str, Any] = dict.fromkeys((
        "val_nll_bits", "test_nll_bits", "active_clones", "pairs", "pairs_recovered", "pairs_without_support",
        "recovered", "exact"))
    scores_finite = False
    if weights_finite:
        p = probabilities_of(model, keep)
        nlls = {"val_nll_bits": nll_bits(p, walks.validation), "test_nll_bits": nll_bits(p, walks.test)}
        scores_finite = bool(np.isfinite(list(nlls.values())).all())
        scores.update(recovery_metrics(p, supported, walks.room, walks.test))
        scores.update({name: value if np.isfinite(value) else None for name, value in nlls.items()})

    steady = progress.seconds[1:] or progress.seconds
    row: Dict[str, Any] = {
        "phase": spec.phase, "walk": spec.walk, "arm": spec.arm, "rate": spec.rate, "lam": spec.lam,
        "updates": spec.updates,
        "nonfinite": not (loss_finite and weights_finite and scores_finite),
        "loss_finite": loss_finite, "weights_finite": bool(weights_finite), "scores_finite": scores_finite,
        "nonfinite_update": progress.nonfinite_update,
        "seconds_per_update": float(np.median(steady)),
        "first_update_seconds": float(progress.seconds[0]),
        "scoring_seconds": time.perf_counter() - scoring_started,
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "device": _device(), "head": _head_sha(),
    }
    if spec.phase != "pilot":
        row.update(scores)
        row["val_floor_bits"] = floor_bits(walks.room, walks.validation)
        row["test_floor_bits"] = floor_bits(walks.room, walks.test)
    return row


# ---------------------------------------------------------------------
# The run directory
# ---------------------------------------------------------------------


def run_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Return everything a resumed run must share with the run it resumes."""
    return {
        "seed": args.seed, "clones_per_symbol": args.clones_per_symbol, "updates": args.updates,
        "walks": args.walks, "pilot": args.pilot,
        "room": [ROWS, COLS], "train_steps": TRAIN_STEPS, "eval_steps": EVAL_STEPS, "segment_steps": SEGMENT_STEPS,
        "chunk_steps": CHUNK_STEPS, "batch_size": BATCH_SIZE, "rates": {arm: list(RATES[arm]) for arm in ARMS},
        "radius": RADIUS, "total_concentration": TOTAL_CONCENTRATION, "probability_floor": PROBABILITY_FLOOR,
        "adam": ADAM, "consolidation_lambdas": list(CONSOLIDATION_LAMBDAS),
        "consolidation_rate_fraction": CONSOLIDATION_RATE_FRACTION, "in_use_mass": IN_USE_MASS,
    }


def open_run(directory: Path, config: Dict[str, Any]) -> None:
    """Create the run directory, or check that it belongs to this configuration.

    :param directory: The output directory.
    :param config: :func:`run_config` of this invocation.
    :raises ValueError: If the directory holds another configuration, or rows without one.
    """
    path = directory / "config.json"
    if path.exists():
        stored = json.loads(path.read_text())
        differing = sorted(k for k in stored.keys() | config.keys() if stored.get(k) != config.get(k))
        if differing:
            details = "; ".join(f"{k}: stored {stored.get(k)!r}, requested {config.get(k)!r}" for k in differing)
            raise ValueError(f"{directory} holds a run with another configuration ({details}). Use a new --output-dir.")
    elif (directory / "rows.jsonl").exists():
        raise ValueError(f"{directory} holds rows.jsonl but no config.json. Use a new --output-dir.")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        _write_json(path, config)
    (directory / "fits").mkdir(exist_ok=True)


def _write_json(path: Path, value: Any) -> None:
    partial = path.with_name(f".partial_{path.name}")
    with partial.open("w") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(partial, path)


def read_rows(directory: Path) -> List[Dict[str, Any]]:
    """Return the finished rows, dropping a last line that a kill cut short.

    :param directory: The output directory.
    :return: The rows in the order they were written.
    """
    path = directory / "rows.jsonl"
    if not path.exists():
        return []
    text = path.read_bytes()
    complete = text[:text.rfind(b"\n") + 1]
    if complete != text:
        logger.warning(f"{path} ended in an unfinished row; it is dropped and its fit runs again")
        os.truncate(path, len(complete))
    return [json.loads(line) for line in complete.decode().splitlines()]


def append_row(directory: Path, row: Dict[str, Any]) -> None:
    with (directory / "rows.jsonl").open("a") as out:
        out.write(json.dumps(row, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


# ---------------------------------------------------------------------
# What the rows say
# ---------------------------------------------------------------------


def select_rates(rows: Sequence[Dict[str, Any]], n_walks: int) -> Dict[str, Dict[str, Any]]:
    """Select one rate per arm by the mean validation NLL over the walks.

    :param rows: Finished rows; only the ``grid`` ones are read.
    :param n_walks: Number of training walks of the run.
    :return: Per arm: ``rate`` (``None`` while a fit is missing, or if no rate has all its fits
        finite), ``complete``, and ``mean_val_nll_bits`` per rate that counts.
    """
    grid = {row_key(r): r for r in rows if r["phase"] == "grid"}
    selection: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        complete, means = True, {}
        for rate in RATES[arm]:
            fits = [grid.get(("grid", w, arm, rate, 0.0)) for w in range(n_walks)]
            if any(fit is None for fit in fits):
                complete = False
            elif not any(fit["nonfinite"] for fit in fits):
                means[rate] = float(np.mean([fit["val_nll_bits"] for fit in fits]))
        selection[arm] = {
            "rate": min(means, key=means.__getitem__) if complete and means else None,
            "complete": complete,
            "mean_val_nll_bits": {f"{rate:g}": mean for rate, mean in means.items()},
        }
    return selection


def _fit_summary(row: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("val_nll_bits", "test_nll_bits", "recovered", "exact", "active_clones", "pairs", "pairs_recovered",
            "pairs_without_support", "nonfinite")
    return {key: row[key] for key in keys}


def _means(fits: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if any(fit["nonfinite"] for fit in fits):
        return {"all_finite": False}
    return {
        "all_finite": True,
        "test_nll_bits": float(np.mean([fit["test_nll_bits"] for fit in fits])),
        "recovered": float(np.mean([fit["recovered"] for fit in fits])),
        "exact": int(sum(fit["exact"] for fit in fits)),
        "active_clones": float(np.mean([fit["active_clones"] for fit in fits])),
    }


def summarize(rows: Sequence[Dict[str, Any]], n_walks: int) -> Dict[str, Any]:
    """Derive the selections, the bar and the consolidation table from the rows.

    :param rows: Every finished row of a run.
    :param n_walks: Number of training walks of the run.
    :return: A JSON-serializable summary.
    """
    by_key = {row_key(r): r for r in rows}
    selection = select_rates(rows, n_walks)
    summary: Dict[str, Any] = {"walks": n_walks, "selection": selection, "arms": {}}
    scored = [r for r in rows if r["phase"] != "pilot"]
    if scored:
        summary["floor"] = {"val_bits": scored[0]["val_floor_bits"], "test_bits": scored[0]["test_floor_bits"]}

    selected: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS:
        rate = selection[arm]["rate"]
        if rate is not None:
            selected[arm] = [by_key[("grid", w, arm, rate, 0.0)] for w in range(n_walks)]
            summary["arms"][arm] = {
                "rate": rate, "mean": _means(selected[arm]),
                "walks": [_fit_summary(fit) for fit in selected[arm]],
            }

    bar: Dict[str, Any] = {
        "rule": f"square_root recovers more transitions than softmax on at least {BAR_MIN_WINS} of {BAR_WALKS} "
                "walks, each arm at its validation-selected rate; a tie is not more",
    }
    if n_walks != BAR_WALKS:
        bar.update(outcome="NOT_EVALUATED", reason=f"the bar is registered for {BAR_WALKS} walks, this run has {n_walks}")
    elif len(selected) != len(ARMS):
        missing = [arm for arm in ARMS if arm not in selected]
        bar.update(outcome="NOT_EVALUATED", reason=f"no selected rate for {missing}: fits are missing or not finite")
    else:
        more = [sq["recovered"] > sm["recovered"] for sq, sm in zip(selected["square_root"], selected["softmax"])]
        bar.update(more_per_walk=more, walks_with_more=int(sum(more)),
                   outcome="MET" if sum(more) >= BAR_MIN_WINS else "MISSED")
    summary["bar"] = bar

    rate = selection[CONSOLIDATION_ARM]["rate"]
    if rate is not None:
        phases: Dict[str, Any] = {"before": selected[CONSOLIDATION_ARM]}
        for lam in CONSOLIDATION_LAMBDAS:
            fits = [by_key.get(("consolidation", w, CONSOLIDATION_ARM, rate * CONSOLIDATION_RATE_FRACTION, lam))
                    for w in range(n_walks)]
            if all(fit is not None for fit in fits):
                phases[f"lam{lam:g}"] = fits
        summary["consolidation"] = {
            "complete": len(phases) == 1 + len(CONSOLIDATION_LAMBDAS),
            "from_rate": rate, "rate": rate * CONSOLIDATION_RATE_FRACTION,
            "table": {name: {"mean": _means(fits), "walks": [_fit_summary(fit) for fit in fits]}
                      for name, fits in phases.items()},
        }
    return summary


def pilot_summary(rows: Sequence[Dict[str, Any]], args: argparse.Namespace) -> Dict[str, Any]:
    """Project the wall time of the full grid from the three pilot fits.

    :param rows: The pilot's rows.
    :param args: Parsed arguments; ``updates`` and ``walks`` size the projection.
    :return: Timing and finiteness, with no score.
    """
    fits = {(r["arm"], r["lam"]): r for r in rows}
    square, soft = fits[("square_root", 0.0)], fits[("softmax", 0.0)]
    entropy = fits[(CONSOLIDATION_ARM, CONSOLIDATION_LAMBDAS[0])]
    grid = args.walks * (len(RATES["square_root"]) * square["wall_seconds"] + len(RATES["softmax"]) * soft["wall_seconds"])
    consolidation = 0.0
    for per_update in (entropy["seconds_per_update"], square["seconds_per_update"]):
        overhead = square["wall_seconds"] - square["updates"] * square["seconds_per_update"]
        consolidation += args.walks * (args.updates // 2 * per_update + max(overhead, 0.0))
    return {
        "all_finite": not any(r["nonfinite"] for r in rows),
        "fits": list(rows),
        "projected_hours": {
            "grid": grid / 3600, "consolidation": consolidation / 3600, "total": (grid + consolidation) / 3600,
        },
    }


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------


def _run_missing(specs: Sequence[FitSpec], walks: Walks, args: argparse.Namespace, first: int, total: int) -> None:
    finished = {row_key(row) for row in read_rows(args.output_dir)}
    for number, spec in enumerate(specs, start=first):
        label = (f"fit {number}/{total} [{spec.phase} walk {spec.walk} {spec.arm} rate {spec.rate:g} "
                 f"lam {spec.lam:g}]")
        if spec.key in finished:
            logger.info(f"{label}: already finished, skipped")
            continue
        logger.info(f"{label}: starting")
        row = run_fit(spec, walks, args, args.output_dir / "fits" / spec.filename, label)
        append_row(args.output_dir, row)
        logger.info(f"{label}: finished in {row['wall_seconds']:.0f} s, finite: {not row['nonfinite']}")


def grid_specs(args: argparse.Namespace) -> List[FitSpec]:
    return [FitSpec("grid", w, arm, rate, 0.0, args.updates, None)
            for w in range(args.walks) for arm in ARMS for rate in RATES[arm]]


def consolidation_specs(args: argparse.Namespace, rate: float) -> List[FitSpec]:
    """Return the fits that continue from each walk's square-root fit at ``rate``."""
    specs = []
    for w in range(args.walks):
        source = FitSpec("grid", w, CONSOLIDATION_ARM, rate, 0.0, args.updates, None)
        for lam in CONSOLIDATION_LAMBDAS:
            specs.append(FitSpec(
                "consolidation", w, CONSOLIDATION_ARM, rate * CONSOLIDATION_RATE_FRACTION, lam, args.updates // 2,
                args.output_dir / "fits" / source.filename))
    return specs


def pilot_specs(args: argparse.Namespace) -> List[FitSpec]:
    fits = [FitSpec("pilot", 0, arm, RATES[arm][1], 0.0, args.updates, None) for arm in ARMS]
    fits.append(FitSpec(
        "pilot", 0, CONSOLIDATION_ARM, RATES[CONSOLIDATION_ARM][1] * CONSOLIDATION_RATE_FRACTION,
        CONSOLIDATION_LAMBDAS[0], min(args.updates // 2, PILOT_CONSOLIDATION_UPDATES),
        args.output_dir / "fits" / fits[ARMS.index(CONSOLIDATION_ARM)].filename))
    return fits


#: The settings of a run that ``--figures`` reads from its config.json instead of the command line.
_RUN_FLAGS = ("seed", "clones_per_symbol", "updates", "walks", "pilot")


def _build_parser(output_required: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, required=output_required,
                        help="Directory of the run: config.json, fits/, rows.jsonl, summary.json. Resumed if it exists.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed of the walks, starts and minibatches.")
    parser.add_argument("--gpu", type=int, default=None, help="GPU index within the visible devices.")
    parser.add_argument("--clones-per-symbol", type=int, default=32, help="Clones of each of the 9 symbols.")
    parser.add_argument("--updates", type=int, default=2000,
                        help="Adam updates per grid fit; a consolidation fit runs half as many.")
    parser.add_argument("--walks", type=int, default=BAR_WALKS, help="Training walks.")
    parser.add_argument("--pilot", action="store_true",
                        help="Time one fit per arm and a short consolidation fit; record no score.")
    parser.add_argument("--figures", action="store_true",
                        help="Draw the figures of the finished run in --output-dir from its saved fits, into its "
                             "visualizations/ directory. Trains nothing and writes nothing else.")
    return parser


def figures_from_run(
        args: argparse.Namespace, parser: argparse.ArgumentParser, argv: Optional[Sequence[str]],
) -> Dict[str, Any]:
    """Draw the figures of a finished run.

    The run's settings come from its ``config.json``. Nothing is trained and nothing outside
    ``<output-dir>/visualizations/`` is written.

    :param args: Parsed arguments; the ``_RUN_FLAGS`` are replaced by the stored ones.
    :param parser: The parser, for the refusals (exit 2, before anything is written).
    :param argv: What ``parser`` parsed, to tell a flag that was given from a default.
    :return: The ``figures.json`` payload that was written.
    """
    # Imported here: only this branch draws, and the trainer owns the one handler for a failing figure.
    from train.neural_hmm.train_neural_hmm import _explicitly_set, render_figures

    given = sorted(_explicitly_set(_build_parser(output_required=False), argv) & set(_RUN_FLAGS))
    if given:
        flags = ", ".join("--" + dest.replace("_", "-") for dest in given)
        parser.error(f"--figures takes the run's settings from its config.json; drop {flags}")
    stored: Dict[str, Any] = {}
    for name in ("config.json", "summary.json"):
        path = args.output_dir / name
        if not path.is_file():
            parser.error(f"--figures draws a finished run, and {path} does not exist")
        stored[name] = json.loads(path.read_text())
    config = stored["config.json"]
    for dest in _RUN_FLAGS:
        setattr(args, dest, config.get(dest))
    current = run_config(args)
    differing = sorted(k for k in config.keys() | current.keys() if config.get(k) != current.get(k))
    if differing:
        details = "; ".join(f"{k}: stored {config.get(k)!r}, this code {current.get(k)!r}" for k in differing)
        parser.error(f"{args.output_dir} holds a run of another protocol ({details}); its fits cannot be drawn")
    if args.pilot:
        parser.error(f"{args.output_dir} holds a pilot run, which records no score; there is nothing to draw")

    from train.neural_hmm import room_figures

    return room_figures.write_room_figures(args.output_dir, config, stored["summary.json"], render_figures)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Run or resume the experiment and write ``summary.json``, or draw a finished run's figures.

    :param argv: Arguments, or ``None`` for ``sys.argv``.
    :return: The summary that was written; with ``--figures``, the ``figures.json`` payload.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    for flag, value, least in (("--clones-per-symbol", args.clones_per_symbol, 1), ("--updates", args.updates, 2),
                               ("--walks", args.walks, 1)):
        if value < least:
            parser.error(f"{flag} must be at least {least}, got {value}")
    setup_gpu(args.gpu)
    if args.figures:
        return figures_from_run(args, parser, argv)
    set_seeds(args.seed)

    walks = prepare_walks(args.seed, 1 if args.pilot else args.walks)
    open_run(args.output_dir, run_config(args))
    logger.info(f"output: {args.output_dir}; device: {_device()}")

    if args.pilot:
        specs = pilot_specs(args)
        _run_missing(specs, walks, args, 1, len(specs))
        summary = pilot_summary(read_rows(args.output_dir), args)
    else:
        specs = grid_specs(args)
        total = len(specs) + args.walks * len(CONSOLIDATION_LAMBDAS)
        _run_missing(specs, walks, args, 1, total)
        rate = select_rates(read_rows(args.output_dir), args.walks)[CONSOLIDATION_ARM]["rate"]
        if rate is None:
            logger.error(f"no {CONSOLIDATION_ARM} rate has all its fits finite; the consolidation phase cannot run")
        else:
            _run_missing(consolidation_specs(args, rate), walks, args, len(specs) + 1, total)
        summary = summarize(read_rows(args.output_dir), args.walks)

    _write_json(args.output_dir / "summary.json", summary)
    logger.info(f"summary written to {args.output_dir / 'summary.json'}")
    return summary


if __name__ == "__main__":
    main()
