"""The NTM figure suite: what a trained Neural Turing Machine is worth looking at.

Every function here takes a built model plus numpy arrays and writes one PNG, so
a test calls any of them without a run directory and the trainers' per-epoch
callback and their end-of-run block call the same code.

What each figure answers
------------------------
``copy_predictions``
    Input, target and prediction bit grids for a handful of sequences, the
    output phase outlined, plus the WORST rows: a grid of successes alone hides
    the failure mode.
``accuracy_by_position``
    Masked bit accuracy at each position INSIDE the copied sequence: a model
    that copies the head and drops the tail is visible here and nowhere else.
``accuracy_by_timestep``
    Masked bit accuracy over the whole timeline, with the phases marked.
``addressing_heatmap``
    The read and write weightings over time, ``T x N``: the figure the NTM
    paper is about. A model that has learned the copy task scans its read head
    monotonically through the output phase.
``memory_usage``
    Total read and write mass per memory slot, with the slots never addressed
    marked: a memory run is worth little if half its slots are dead.
``length_generalization``
    Masked sequence accuracy against sequence length, the trained range shaded.
    Needs a model built on a dynamic time axis.
``per_task_metrics`` and ``task_predictions``
    The multi-task trainer's two: the six tasks' metrics side by side, and one
    target/prediction example per task.

Measured facts this module relies on
------------------------------------
``NTMCell.call`` runs write heads before read heads and returns the state list
in a fixed order (controller states, memory, read vectors, read weights, write
weights). Stepping the cell by hand recovers the per-timestep weighting that
``keras.layers.RNN(..., return_state=True)`` throws away by reporting only the
final state. The weights are unnormalized by construction (HYBRID sharpening
leaves the sum slightly under 1), so a "dead slot" is a threshold, not an
equality.
"""

import os
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import keras

from dl_techniques.layers.memory.baseline_ntm import NeuralTuringMachine
from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

#: A binary bit grid: 1 drawn dark on white, the convention every test figure here uses.
BINARY_CMAP = "gray_r"
#: A weight portrait. Sequential and perceptually uniform, so a single hot slot is visible.
WEIGHT_CMAP = "magma"
#: A continuous target/prediction field (the continuous multi-task tasks).
FIELD_CMAP = "viridis"
#: A slot is DEAD when its total write mass over a batch is below this. HYBRID
#: sharpening leaves the weights summing to slightly under 1, so an equality test
#: would mark every slot alive.
DEAD_SLOT_THRESHOLD = 1e-3
#: PNG dots per inch, matching :func:`_save`.
DPI = 150.0


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------


def _save(fig: Any, save_path: str) -> str:
    """Write one figure and close it; the parent directory is created."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"wrote {save_path}")
    return save_path


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats with ``None`` so ``figures.json`` is strict JSON.

    ``json.dump`` writes ``NaN`` for a NaN, which is not valid JSON and which a
    strict reader rejects; an unsupervised timestep has no accuracy, so ``None``
    is the honest value.

    :param value: Any JSON-shaped value (dict, list/tuple, float, other).
    :return: The value with every non-finite float replaced by ``None``.
    """
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (np.floating,)):
        return _json_safe(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def find_ntm_cell(model: Any):
    """Resolve the :class:`NTMCell` inside any of the NTM model shapes.

    Handles a bare ``NeuralTuringMachine`` layer, the single-task functional
    model (the layer is in ``model.layers``), the ``NTMModel`` wrapper
    (``.cell``) and the multi-task wrapper (``.ntm_layer.ntm_cell``).

    :param model: A built NTM model or layer.
    :return: The ``NTMCell``.
    :raises ValueError: If no NTM cell is found.
    """
    if isinstance(model, NeuralTuringMachine):
        return model.ntm_cell

    ntm_layer = getattr(model, "ntm_layer", None)
    if ntm_layer is not None and hasattr(ntm_layer, "ntm_cell"):
        return ntm_layer.ntm_cell

    cell = getattr(model, "cell", None)
    if cell is not None and hasattr(cell, "get_initial_state"):
        return cell

    for layer in getattr(model, "layers", []):
        if isinstance(layer, NeuralTuringMachine):
            return layer.ntm_cell
        # The multi-task wrapper is itself a layer inside the functional graph.
        nested = getattr(layer, "ntm_layer", None)
        if nested is not None and hasattr(nested, "ntm_cell"):
            return nested.ntm_cell
        inner = getattr(layer, "ntm_cell", None)
        if inner is not None and hasattr(inner, "get_initial_state"):
            return inner

    raise ValueError(
        f"no NTMCell found in {type(model).__name__}; expected a NeuralTuringMachine "
        "layer, an NTMModel or an NTMMultiTask."
    )


def state_slice_offsets(config: Any) -> Tuple[int, int, int]:
    """Index the state list where the memory, read weights and write weights start.

    The order is ``call``'s: controller states, memory, read vectors, read
    weights, write weights.

    :param config: The cell's :class:`NTMConfig`.
    :return: ``(memory_index, read_weights_index, write_weights_index)``.
    """
    controller = {"lstm": 2, "gru": 1, "feedforward": 0}[config.controller_type]
    memory_index = controller
    read_weights_index = memory_index + 1 + config.num_read_heads
    write_weights_index = read_weights_index + config.num_read_heads
    return memory_index, read_weights_index, write_weights_index


def collect_addressing(cell: Any, features: np.ndarray) -> Dict[str, np.ndarray]:
    """Step the cell over ``features`` and record the weighting at every timestep.

    ``keras.layers.RNN(return_state=True)`` reports only the FINAL state, so the
    per-timestep read and write weights -- the thing an addressing figure draws --
    are recovered by running the cell the way the RNN does internally.

    :param cell: A built ``NTMCell``.
    :param features: Per-timestep cell input, shape ``(batch, steps, feature_dim)``.
        For the multi-task model this is the task-fused sequence.
    :return: ``read_weights`` and ``write_weights``, each ``(heads, batch, steps, N)``,
        plus ``memory`` ``(batch, N, M)``.
    """
    features = np.asarray(features, dtype=np.float32)
    batch, steps = features.shape[0], features.shape[1]
    x = keras.ops.convert_to_tensor(features)

    config = cell.config
    states = cell.get_initial_state(batch_size=batch)
    memory_index, read_index, write_index = state_slice_offsets(config)

    reads: List[List[np.ndarray]] = [[] for _ in range(config.num_read_heads)]
    writes: List[List[np.ndarray]] = [[] for _ in range(config.num_write_heads)]

    for t in range(steps):
        _, states = cell(x[:, t, :], states, training=False)
        for head in range(config.num_read_heads):
            reads[head].append(keras.ops.convert_to_numpy(states[read_index + head]))
        for head in range(config.num_write_heads):
            writes[head].append(keras.ops.convert_to_numpy(states[write_index + head]))

    memory = keras.ops.convert_to_numpy(states[memory_index])
    read_weights = np.stack([np.stack(head, axis=1) for head in reads])      # (H, B, T, N)
    write_weights = np.stack([np.stack(head, axis=1) for head in writes])
    return {"read_weights": read_weights, "write_weights": write_weights, "memory": memory}


def weight_entropy(weights: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Shannon entropy of each weighting distribution.

    A low entropy is a sharp, near one-hot weighting (content addressing); a
    high entropy is a diffuse one (a head spread over the whole memory).

    :param weights: ``(heads, batch, steps, N)``.
    :param epsilon: Added inside the log against an exactly-zero slot.
    :return: Entropy of shape ``(heads, batch, steps)``, in nats.
    """
    weights = np.asarray(weights, dtype=np.float64)
    return -np.sum(weights * np.log(weights + epsilon), axis=-1)


def dead_slots(weights: np.ndarray, threshold: float = DEAD_SLOT_THRESHOLD) -> np.ndarray:
    """Return the per-slot boolean mask of slots below ``threshold`` total mass.

    :param weights: ``(heads, batch, steps, N)``.
    :param threshold: Total mass below which a slot counts as never addressed.
    :return: Boolean array of shape ``(N,)``.
    """
    totals = np.asarray(weights, dtype=np.float64).sum(axis=(0, 1, 2))
    return totals < threshold


def mask_per_timestep_accuracy(predictions: np.ndarray, targets: np.ndarray,
                               masks: np.ndarray) -> np.ndarray:
    """Masked bit accuracy at each timestep, averaged over the batch.

    :param predictions: ``(batch, steps, features)`` probabilities.
    :param targets: ``(batch, steps, features)`` in ``{0, 1}``.
    :param masks: Per-timestep mask, ``(batch, steps)``.
    :return: Accuracy per timestep, ``(steps,)``; ``nan`` where no element is supervised.
    """
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    element_mask = np.broadcast_to(np.asarray(masks)[:, :, None] > 0, predictions.shape)

    bits = (predictions > 0.5).astype(np.float32) == targets
    counts = element_mask.sum(axis=2)
    correct = (bits & element_mask).sum(axis=2)
    per_row = np.where(counts > 0, correct / np.maximum(counts, 1), np.nan)
    # `nanmean` warns on an all-unsupervised action; the nan is the intended answer.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(per_row, axis=0)


def masked_metrics(predictions: np.ndarray, targets: np.ndarray,
                   masks: np.ndarray) -> Dict[str, float]:
    """Masked bit accuracy, exact-match sequence accuracy and the evaluated row count.

    :param predictions: ``(batch, steps, features)`` probabilities.
    :param targets: ``(batch, steps, features)`` in ``{0, 1}``.
    :param masks: Per-timestep mask, ``(batch, steps)``.
    :return: Dict with ``bit_accuracy``, ``sequence_accuracy`` and ``num_evaluated``.
    """
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    element_mask = np.broadcast_to(np.asarray(masks)[:, :, None] > 0, predictions.shape)

    if not element_mask.any():
        return {"bit_accuracy": float("nan"), "sequence_accuracy": float("nan"),
                "num_evaluated": 0}

    bits = (predictions > 0.5).astype(np.float32) == targets
    bit_accuracy = float(bits[element_mask].mean())

    rows = element_mask.reshape(len(predictions), -1).any(axis=1)
    per_row = np.all((bits | ~element_mask).reshape(len(predictions), -1), axis=1)
    sequence_accuracy = float(per_row[rows].mean()) if rows.any() else float("nan")
    return {"bit_accuracy": bit_accuracy, "sequence_accuracy": sequence_accuracy,
            "num_evaluated": int(rows.sum())}


def mask_region(masks: np.ndarray) -> Tuple[int, int]:
    """The first and last supervised timestep of a batch's mask.

    :param masks: Per-timestep mask, ``(batch, steps)``.
    :return: ``(first, last)`` inclusive indices, or ``(0, 0)`` when nothing is supervised.
    """
    column = (np.asarray(masks) > 0).any(axis=0)
    if not column.any():
        return 0, 0
    indices = np.flatnonzero(column)
    return int(indices[0]), int(indices[-1])


# ---------------------------------------------------------------------
# Diagnostics: the numbers the figures caption themselves with
# ---------------------------------------------------------------------


def masked_diagnostics(model: Any, data: Any) -> Dict[str, Any]:
    """Measure the copy-task numbers a run's summary and figures quote.

    One prediction pass, so every figure and ``figures.json`` report the same
    numbers. Addressing is measured on up to eight rows; a model shape that
    exposes no cell leaves ``addressing_error`` set rather than failing.

    :param model: A built copy-task model.
    :param data: ``TaskData`` with ``inputs``, ``targets`` and ``masks``.
    :return: ``bit_accuracy``, ``sequence_accuracy``, ``num_evaluated``,
        ``per_timestep_accuracy``, the output-phase positions, mean read/write
        entropy, the dead write slots and the slot count.
    """
    predictions = np.asarray(model.predict(data.inputs, verbose=0))
    report: Dict[str, Any] = dict(masked_metrics(predictions, data.targets, data.masks))
    per_timestep = mask_per_timestep_accuracy(predictions, data.targets, data.masks)
    report["per_timestep_accuracy"] = [float(value) for value in per_timestep]

    metadata = getattr(data, "metadata", None) or {}
    seq_len = metadata.get("sequence_length")
    delay = metadata.get("delay_length", 1)
    if seq_len is not None:
        output_start = int(seq_len) + int(delay) + 2
        window = per_timestep[output_start:output_start + int(seq_len)]
        report["output_phase_accuracy"] = [float(value) for value in window]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            report["output_phase_mean_accuracy"] = float(np.nanmean(window))

    rows = min(8, len(data.inputs))
    if rows:
        try:
            addressing = collect_addressing(find_ntm_cell(model), data.inputs[:rows])
            read = addressing["read_weights"]
            write = addressing["write_weights"]
            report["mean_read_entropy"] = float(weight_entropy(read).mean())
            report["mean_write_entropy"] = float(weight_entropy(write).mean())
            report["dead_write_slots"] = int(dead_slots(write).sum())
            report["num_slots"] = int(read.shape[-1])
        except Exception as exc:  # diagnostics are an optional artifact
            logger.warning(f"addressing diagnostics skipped: {type(exc).__name__}: {exc}")
            report["addressing_error"] = f"{type(exc).__name__}: {exc}"
    return report


# ---------------------------------------------------------------------
# The figures
# ---------------------------------------------------------------------


def _phase_window(data: Any) -> Optional[Tuple[int, int]]:
    """The output phase ``(first, last)`` of a copy-task batch, or None."""
    metadata = getattr(data, "metadata", None) or {}
    seq_len = metadata.get("sequence_length")
    if seq_len is None:
        return mask_region(data.masks)
    output_start = int(seq_len) + int(metadata.get("delay_length", 1)) + 2
    return output_start, output_start + int(seq_len)


def plot_copy_predictions(model: Any, data: Any, save_path: str, n_rows: int = 6,
                          n_worst: int = 6, seed: int = 0) -> str:
    """Input, target and prediction bit grids, with the worst rows below the random ones.

    :param model: A built copy-task model.
    :param data: ``TaskData`` with ``inputs``, ``targets`` and ``masks``.
    :param save_path: PNG destination.
    :param n_rows: Random rows drawn (seeded).
    :param n_worst: Worst rows by per-row error, after the random ones.
    :param seed: Seed for the random row selection.
    :return: ``save_path``.
    """
    predictions = np.asarray(model.predict(data.inputs, verbose=0))
    element_mask = np.broadcast_to(np.asarray(data.masks)[:, :, None] > 0, predictions.shape)
    error = np.where(element_mask, (predictions > 0.5) != data.targets, 0).sum(axis=(1, 2))

    rng = np.random.default_rng(seed)
    count = len(data.inputs)
    chosen = list(rng.choice(count, min(n_rows, count), replace=False))
    if n_worst:
        rest = np.setdiff1d(np.arange(count), np.array(chosen, dtype=int))
        if rest.size:
            worst = rest[np.argsort(-error[rest])[:n_worst]]
            chosen.extend(int(index) for index in worst)
    chosen = [int(index) for index in chosen]

    window = _phase_window(data)
    fig, axes = plt.subplots(len(chosen), 3, figsize=(9.0, 1.15 * len(chosen) + 0.6),
                             squeeze=False)
    columns = ["input", "target", "prediction"]
    for row, index in enumerate(chosen):
        panels = [(data.inputs[index], BINARY_CMAP), (data.targets[index], BINARY_CMAP),
                  (predictions[index] > 0.5, BINARY_CMAP)]
        exact = bool(np.all(((predictions[index] > 0.5) == data.targets[index])[element_mask[index]]))
        for col, (panel, cmap) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel, aspect="auto", cmap=cmap, interpolation="nearest")
            if window is not None:
                ax.axhspan(window[0] - 0.5, window[1] - 0.5, color="tab:green", alpha=0.15)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(columns[col])
            if col == 0:
                ax.set_ylabel(f"row {index}\n{'exact' if exact else 'wrong'}", fontsize=7)
    fig.suptitle("copy task: input, target, prediction (output phase shaded)")
    return _save(fig, save_path)


def plot_accuracy_by_position(model: Any, data: Any, save_path: str) -> str:
    """Masked bit accuracy at each position of the copied sequence.

    :param model: A built copy-task model.
    :param data: ``TaskData`` with ``inputs``, ``targets`` and ``masks``.
    :param save_path: PNG destination.
    :return: ``save_path``.
    """
    predictions = np.asarray(model.predict(data.inputs, verbose=0))
    per_timestep = mask_per_timestep_accuracy(predictions, data.targets, data.masks)
    window = _phase_window(data)
    if window is None:
        raise ValueError("accuracy_by_position needs a copy-task mask with a known output phase")

    positions = np.arange(window[0], window[1])
    values = per_timestep[window[0]:window[1]]

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.bar(positions - window[0], values, color="tab:blue")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = float(np.nanmean(values))
    if np.isfinite(mean):
        ax.axhline(mean, color="tab:red", linestyle="--", label=f"mean {mean:.3f}")
        ax.legend(loc="lower right")
    ax.set_xlabel("position inside the copied sequence")
    ax.set_ylabel("masked bit accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("accuracy by copy position (position 0 is the first copied bit)")
    return _save(fig, save_path)


def plot_accuracy_by_timestep(model: Any, data: Any, save_path: str) -> str:
    """Masked bit accuracy over the whole timeline, phases marked.

    :param model: A built copy-task model.
    :param data: ``TaskData`` with ``inputs``, ``targets`` and ``masks``.
    :param save_path: PNG destination.
    :return: ``save_path``.
    """
    predictions = np.asarray(model.predict(data.inputs, verbose=0))
    per_timestep = mask_per_timestep_accuracy(predictions, data.targets, data.masks)

    metadata = getattr(data, "metadata", None) or {}
    seq_len = metadata.get("sequence_length")
    window = _phase_window(data)

    fig, ax = plt.subplots(figsize=(8.0, 3.2))
    ax.plot(np.arange(len(per_timestep)), per_timestep, marker="o", markersize=3, color="tab:blue")
    if seq_len is not None:
        ax.axvline(int(seq_len) + 0.5, color="tab:orange", linestyle=":", label="input end")
    if window is not None:
        ax.axvspan(window[0] - 0.5, window[1] - 0.5, color="tab:green", alpha=0.15,
                   label="output phase")
    ax.set_xlabel("timestep")
    ax.set_ylabel("masked bit accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left")
    ax.set_title("accuracy by timestep")
    return _save(fig, save_path)


def plot_addressing_heatmap(model: Any, features: np.ndarray, save_path: str,
                            n_examples: int = 2, window: Optional[Tuple[int, int]] = None,
                            title: str = "") -> str:
    """Read and write weightings over time, one row of panels per head type.

    Heads are averaged for the portrait (a single head is shown exactly); the
    title says so when more than one is averaged. Time runs down the rows and
    memory slots across the columns.

    :param model: A built NTM model.
    :param features: Per-timestep cell input ``(batch, steps, feature_dim)``.
    :param save_path: PNG destination.
    :param n_examples: How many batch rows to draw.
    :param window: Optional ``(first, last)`` timestep range to shade (the supervised phase).
    :param title: Figure title suffix (which task, which model).
    :return: ``save_path``.
    """
    addressing = collect_addressing(find_ntm_cell(model), features)
    read_mean = addressing["read_weights"].mean(axis=0)      # (B, T, N)
    write_mean = addressing["write_weights"].mean(axis=0)
    n_read = addressing["read_weights"].shape[0]
    n_write = addressing["write_weights"].shape[0]

    n_examples = min(n_examples, read_mean.shape[0])
    rows = [("read", read_mean), ("write", write_mean)]
    fig, axes = plt.subplots(2, n_examples, figsize=(2.4 * n_examples + 1.4, 5.6), squeeze=False)
    for r, (kind, matrix) in enumerate(rows):
        for c in range(n_examples):
            ax = axes[r, c]
            ax.imshow(matrix[c], aspect="auto", cmap=WEIGHT_CMAP, interpolation="nearest",
                      origin="upper")
            if window is not None:
                ax.axhspan(window[0] - 0.5, window[1] - 0.5, edgecolor="lime", fill=False,
                           linewidth=1.2)
            ax.set_yticks([])
            ax.set_xticks([])
            if r == 0:
                ax.set_title(f"example {c}", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{kind} weights\n(steps x slots)", fontsize=8)
    heads = f"{n_read} read / {n_write} write head(s)"
    suffix = f" ({title})" if title else ""
    fig.suptitle(f"addressing over time: {heads}{suffix}")
    return _save(fig, save_path)


def plot_memory_usage(model: Any, features: np.ndarray, save_path: str,
                      title: str = "") -> str:
    """Per-slot read and write mass, with the never-addressed slots marked.

    :param model: A built NTM model.
    :param features: Per-timestep cell input ``(batch, steps, feature_dim)``.
    :param save_path: PNG destination.
    :param title: Figure title suffix.
    :return: ``save_path``.
    """
    addressing = collect_addressing(find_ntm_cell(model), features)
    read_mass = addressing["read_weights"].sum(axis=(0, 1, 2))
    write_mass = addressing["write_weights"].sum(axis=(0, 1, 2))
    read_dead = dead_slots(addressing["read_weights"])
    write_dead = dead_slots(addressing["write_weights"])

    slots = np.arange(len(write_mass))
    width = 0.4
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    ax.bar(slots - width / 2, read_mass, width, label="read mass", color="tab:blue")
    ax.bar(slots + width / 2, write_mass, width, label="write mass", color="tab:orange")
    if write_dead.any():
        ax.scatter(slots[write_dead], np.zeros(int(write_dead.sum())), marker="v",
                   color="tab:red", label=f"dead write slots ({int(write_dead.sum())})")
    if read_dead.any():
        ax.scatter(slots[read_dead], np.zeros(int(read_dead.sum())), marker="^",
                   color="tab:purple", label=f"dead read slots ({int(read_dead.sum())})")
    ax.set_xlabel(f"memory slot (0..{len(slots) - 1})")
    ax.set_ylabel("total weight mass")
    suffix = f" ({title})" if title else ""
    ax.set_title(f"memory usage: read/write mass per slot{suffix}")
    ax.legend(loc="upper right")
    return _save(fig, save_path)


def plot_length_generalization(model: Any, generator: Any, train_length: int, save_path: str,
                               lengths: Optional[Sequence[int]] = None, num_samples: int = 32,
                               seed: int = 0) -> str:
    """Masked bit and sequence accuracy against sequence length, trained range shaded.

    Needs a model built on a dynamic time axis. The generator must be a
    :class:`CopyTaskGenerator`; each length is drawn fresh from a generator seeded
    once for the whole sweep, so the curve is reproducible.

    :param model: A built copy-task model with a ``None`` time dimension.
    :param generator: A ``CopyTaskGenerator`` whose ``vector_size``/``delay_length`` match the run.
    :param train_length: The length the model was trained at.
    :param save_path: PNG destination.
    :param lengths: Lengths to sweep; defaults to ``{L//2, L, 2L, 4L}``.
    :param num_samples: Rows per length.
    :param seed: Seed for the per-length generator.
    :return: ``save_path``.
    """
    if lengths is None:
        candidates = {max(1, train_length // 2), train_length, 2 * train_length, 4 * train_length}
        lengths = sorted(candidates)
    generations = _length_generator(generator.config, seed)

    bit: List[float] = []
    exact: List[float] = []
    for length in lengths:
        data = generations.generate(num_samples=num_samples, sequence_length=int(length))
        predictions = np.asarray(model.predict(data.inputs, verbose=0))
        metrics = masked_metrics(predictions, data.targets, data.masks)
        bit.append(metrics["bit_accuracy"])
        exact.append(metrics["sequence_accuracy"])

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.plot(lengths, bit, marker="o", label="bit accuracy", color="tab:blue")
    ax.plot(lengths, exact, marker="s", label="sequence accuracy", color="tab:orange")
    ax.axvline(train_length, color="tab:green", linestyle="--", label=f"trained length {train_length}")
    ax.set_xlabel("copied sequence length")
    ax.set_ylabel("masked accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left")
    ax.set_title("length generalization (trained length shaded)")
    return _save(fig, save_path)


def _length_generator(config: Any, seed: int):
    """A fresh ``CopyTaskGenerator`` for the length sweep, with a fixed seed.

    Rebuilt rather than reusing the trainer's generator so the sweep draws its
    rows in a fixed order and is independent of any other draw.

    :param config: A ``CopyTaskConfig`` whose ``vector_size``/``delay_length`` the run used.
    :param seed: Seed for the generator.
    :return: A ``CopyTaskGenerator``.
    """
    from dataclasses import replace
    from .data_generators import CopyTaskGenerator

    return CopyTaskGenerator(replace(config, random_seed=seed))


# ---------------------------------------------------------------------
# Multi-task figures
# ---------------------------------------------------------------------


def fuse_task_input(sequence: np.ndarray, num_tasks: int, task_id: int) -> np.ndarray:
    """Reproduce ``NTMMultiTask``'s fusion: broadcast the one-hot task onto every step.

    :param sequence: ``(batch, steps, feature_dim)``.
    :param num_tasks: Width of the one-hot task vector.
    :param task_id: The task index.
    :return: ``(batch, steps, feature_dim + num_tasks)``, the cell's real input.
    """
    sequence = np.asarray(sequence, dtype=np.float32)
    batch, steps = sequence.shape[0], sequence.shape[1]
    one_hot = np.zeros((batch, num_tasks), dtype=np.float32)
    one_hot[:, task_id] = 1.0
    task = np.broadcast_to(one_hot[:, None, :], (batch, steps, num_tasks))
    return np.concatenate([sequence, task], axis=-1)


def masked_predictions(model: Any, sequence: np.ndarray, num_tasks: int,
                       task_id: int) -> np.ndarray:
    """Predict one multi-task batch with the task one-hot supplied.

    :param model: A built ``NTMMultiTask`` model.
    :param sequence: ``(batch, steps, feature_dim)``.
    :param num_tasks: Width of the one-hot task vector.
    :param task_id: The task index.
    :return: ``(batch, steps, output_dim)`` predictions.
    """
    one_hot = np.zeros((len(sequence), num_tasks), dtype=np.float32)
    one_hot[:, task_id] = 1.0
    return np.asarray(model.predict({"sequence_in": sequence, "task_id_in": one_hot}, verbose=0))


def task_metrics(model: Any, batches: Sequence[Tuple], continuous_tasks: Sequence[str],
                 num_tasks: int) -> Dict[str, float]:
    """Per-task metric over a set of held-out batches: MSE or binary accuracy.

    :param model: A built ``NTMMultiTask`` model.
    :param batches: ``(task_name, sequence, task_id, targets, masks)`` rows, one per task.
    :param continuous_tasks: Task names scored with MSE.
    :param num_tasks: Width of the one-hot task vector.
    :return: ``{task_name: metric}``.
    """
    metrics: Dict[str, float] = {}
    for task_name, sequence, task_id, targets, masks in batches:
        predictions = masked_predictions(model, sequence, num_tasks, task_id)
        element_mask = np.broadcast_to(np.asarray(masks)[:, :, None] > 0, predictions.shape)
        if not element_mask.any():
            metrics[task_name] = float("nan")
        elif task_name in continuous_tasks:
            metrics[task_name] = float(np.mean((predictions[element_mask] - targets[element_mask]) ** 2))
        else:
            metrics[task_name] = float(
                np.mean(((predictions > 0.5).astype(np.float32) == targets)[element_mask])
            )
    return metrics


def plot_per_task_metrics(results: Dict[str, float], continuous_tasks: Sequence[str],
                          save_path: str) -> str:
    """The six tasks' metrics side by side: accuracy for the 0/1 tasks, MSE for the rest.

    :param results: ``{task_name: metric}`` from ``evaluate_tasks``.
    :param continuous_tasks: Task names scored with MSE.
    :param save_path: PNG destination.
    :return: ``save_path``.
    """
    binary = [(name, value) for name, value in results.items() if name not in continuous_tasks]
    continuous = [(name, value) for name, value in results.items() if name in continuous_tasks]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.4), squeeze=False)
    for ax, pairs, label, color in (
            (axes[0, 0], binary, "binary accuracy", "tab:blue"),
            (axes[0, 1], continuous, "mean squared error", "tab:orange")):
        if pairs:
            names = [name for name, _ in pairs]
            values = [value for _, value in pairs]
            ax.bar(names, values, color=color)
            for x, value in enumerate(values):
                ax.text(x, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=30)
        if not pairs:
            ax.set_title(f"no {label} task")
    fig.suptitle("multi-task NTM: per-task metric (accuracy and MSE are not comparable)")
    return _save(fig, save_path)


def plot_task_predictions(model: Any, batches: Sequence[Tuple[str, np.ndarray, int, np.ndarray,
                                                               np.ndarray]], save_path: str,
                          num_tasks: int, continuous_tasks: Sequence[str]) -> str:
    """One target/prediction example per task.

    The two continuous tasks are drawn as a field, the four 0/1 tasks as bits;
    supervised timesteps carry a marker so a task whose supervision is one step
    is not read as a full frame.

    :param model: A built ``NTMMultiTask`` model.
    :param batches: ``(task_name, sequence, task_id, targets, masks)`` rows, one per task.
    :param save_path: PNG destination.
    :param num_tasks: Width of the one-hot task vector.
    :param continuous_tasks: Task names drawn as a continuous field.
    :return: ``save_path``.
    """
    rows = min(8, len(batches))
    fig, axes = plt.subplots(rows, 2, figsize=(9.0, 1.2 * rows + 0.6), squeeze=False)
    for row, (task_name, sequence, task_id, targets, masks) in enumerate(batches[:rows]):
        predictions = masked_predictions(model, sequence[:1], num_tasks, task_id)[0]
        target_panel = targets[0]
        pred_panel = predictions
        cmap = FIELD_CMAP if task_name in continuous_tasks else BINARY_CMAP
        for col, panel in enumerate((target_panel, pred_panel)):
            ax = axes[row, col]
            ax.imshow(panel, aspect="auto", cmap=cmap, interpolation="nearest")
            if masks is not None:
                first, last = mask_region(masks[:1])
                ax.axhspan(first - 0.5, last - 0.5, edgecolor="lime", fill=False, linewidth=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(task_name, fontsize=8)
            if row == 0:
                ax.set_title("target" if col == 0 else "prediction")
    fig.suptitle("multi-task NTM: target and prediction, one example per task")
    return _save(fig, save_path)


# ---------------------------------------------------------------------
# The end-of-run aggregators
# ---------------------------------------------------------------------


def render_final_figures(model: Any, data: Any, vis_dir: str, generator: Any = None,
                         train_length: Optional[int] = None,
                         history: Optional[Dict[str, List[float]]] = None,
                         addressing_rows: int = 2, num_length_samples: int = 32,
                         seed: int = 0) -> Dict[str, Any]:
    """Every end-of-run copy-task figure, on the best weights.

    A figure that raises is logged and collected, never fatal (the house rule: a
    failed plot must not cost a finished run). The caller writes ``failed`` into
    ``figures.json``, so a missing figure is visible rather than silent.

    :param model: The best-weights copy-task model.
    :param data: The held-out ``TaskData``.
    :param vis_dir: Where the figures go.
    :param generator: A ``CopyTaskGenerator`` for the length sweep; skipped when None.
    :param train_length: The trained sequence length, for the length figure.
    :param history: The fit history (kept for parity with the other suites; unused here).
    :param addressing_rows: Rows of the batch used for the addressing figures.
    :param num_length_samples: Rows per length.
    :param seed: Seed for the figure row selections.
    :return: ``{'written': [...], 'failed': {name: reason}, 'diagnostics': {...}}``.
    """
    written: List[str] = []
    failed: Dict[str, str] = {}

    def attempt(figure_name: str, function: Any, *args: Any, **kwargs: Any) -> None:
        try:
            written.append(function(*args, **kwargs))
        except Exception as exc:  # a figure is an optional artifact; it never fails the run
            logger.warning(f"the copy-task {figure_name} figure failed and was skipped: {type(exc).__name__}: {exc}")
            failed[figure_name] = f"{type(exc).__name__}: {exc}"

    window = _phase_window(data)
    addressing_features = data.inputs[:min(addressing_rows, len(data.inputs))]

    diagnostics = masked_diagnostics(model, data)

    attempt("copy_predictions", plot_copy_predictions, model, data,
            os.path.join(vis_dir, "copy_predictions.png"), seed=seed)
    attempt("accuracy_by_position", plot_accuracy_by_position, model, data,
            os.path.join(vis_dir, "accuracy_by_position.png"))
    attempt("accuracy_by_timestep", plot_accuracy_by_timestep, model, data,
            os.path.join(vis_dir, "accuracy_by_timestep.png"))
    attempt("addressing_heatmap", plot_addressing_heatmap, model, addressing_features,
            os.path.join(vis_dir, "addressing_heatmap.png"), window=window)
    attempt("memory_usage", plot_memory_usage, model, addressing_features,
            os.path.join(vis_dir, "memory_usage.png"))
    if generator is not None and train_length:
        attempt("length_generalization", plot_length_generalization, model, generator,
                train_length, os.path.join(vis_dir, "length_generalization.png"),
                num_samples=num_length_samples, seed=seed)

    logger.info(f"NTM figures: {len(written)} written, {len(failed)} failed; "
                f"bit accuracy {diagnostics.get('bit_accuracy', float('nan')):.4f}, "
                f"sequence accuracy {diagnostics.get('sequence_accuracy', float('nan')):.4f}")
    return {"written": written, "failed": failed, "diagnostics": _json_safe(diagnostics)}


def render_multitask_figures(model: Any, results: Optional[Dict[str, float]], batches: Sequence[Tuple],
                             continuous_tasks: Sequence[str], num_tasks: int, vis_dir: str,
                             viz_task: str = "copy", seed: int = 0) -> Dict[str, Any]:
    """Every end-of-run multi-task figure, on the best weights.

    :param model: The best-weights ``NTMMultiTask`` model.
    :param results: ``{task_name: metric}`` from ``evaluate_tasks`` (None is treated as empty).
    :param batches: ``(task_name, sequence, task_id, targets, masks)`` rows, one per task.
    :param continuous_tasks: Task names scored with MSE.
    :param num_tasks: Width of the one-hot task vector.
    :param vis_dir: Where the figures go.
    :param viz_task: Which task's addressing and memory figures to draw.
    :param seed: Seed kept for parity with the single-task suite.
    :return: ``{'written': [...], 'failed': {name: reason}, 'diagnostics': {...}}``.
    """
    written: List[str] = []
    failed: Dict[str, str] = {}
    results = dict(results or {})
    by_name = {row[0]: row for row in batches}

    def attempt(figure_name: str, function: Any, *args: Any, **kwargs: Any) -> None:
        try:
            written.append(function(*args, **kwargs))
        except Exception as exc:  # a figure is an optional artifact; it never fails the run
            logger.warning(f"the multi-task {figure_name} figure failed and was skipped: {type(exc).__name__}: {exc}")
            failed[figure_name] = f"{type(exc).__name__}: {exc}"

    attempt("per_task_metrics", plot_per_task_metrics, results, continuous_tasks,
            os.path.join(vis_dir, "per_task_metrics.png"))
    attempt("task_predictions", plot_task_predictions, model, batches,
            os.path.join(vis_dir, "task_predictions.png"), num_tasks, continuous_tasks)

    if viz_task in by_name:
        _, sequence, task_id, _, _ = by_name[viz_task]
        features = fuse_task_input(sequence[:2], num_tasks, task_id)
        window = mask_region(by_name[viz_task][4][:2])
        attempt("addressing_heatmap", plot_addressing_heatmap, model, features,
                os.path.join(vis_dir, "addressing_heatmap.png"), window=window, title=viz_task)
        attempt("memory_usage", plot_memory_usage, model, features,
                os.path.join(vis_dir, "memory_usage.png"), title=viz_task)
    else:
        failed["addressing_heatmap"] = f"unknown viz task '{viz_task}'"

    diagnostics = {
        "per_task_metrics": {name: float(value) for name, value in results.items()},
        "continuous_tasks": list(continuous_tasks),
        "viz_task": viz_task,
    }
    logger.info(f"multi-task NTM figures: {len(written)} written, {len(failed)} failed")
    return {"written": written, "failed": failed, "diagnostics": _json_safe(diagnostics)}


__all__ = [
    "BINARY_CMAP",
    "DEAD_SLOT_THRESHOLD",
    "FIELD_CMAP",
    "WEIGHT_CMAP",
    "collect_addressing",
    "dead_slots",
    "find_ntm_cell",
    "fuse_task_input",
    "mask_per_timestep_accuracy",
    "mask_region",
    "masked_diagnostics",
    "masked_metrics",
    "masked_predictions",
    "plot_accuracy_by_position",
    "plot_accuracy_by_timestep",
    "plot_addressing_heatmap",
    "plot_copy_predictions",
    "plot_length_generalization",
    "plot_memory_usage",
    "plot_per_task_metrics",
    "plot_task_predictions",
    "render_final_figures",
    "render_multitask_figures",
    "state_slice_offsets",
    "task_metrics",
    "weight_entropy",
]
