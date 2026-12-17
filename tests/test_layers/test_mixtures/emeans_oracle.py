"""NumPy transcription of the e-means reference math, the oracle for ``emeans_ops``.

Transcribed from faiss ``contrib/e_means`` at commit ``fc1095a9314f``. ``F/x.py:N``
below is line ``N`` of that file at that commit. The code keeps the reference's
boolean indexing, where the implementation under test uses masked
``keras.ops.where``, and imports nothing from the implementation, from Keras or
from TensorFlow.

Portions are derived from faiss: Copyright (c) Meta Platforms, Inc. and
affiliates, licensed under the MIT license.

Interface contract. Every array function takes ``dtype``: ``"float64"`` is the
oracle proper, ``"float32"`` runs the same statements in float32 so a test can
measure the float32-versus-float64 gap on its own input set. No function mutates
its arguments; updated arrays are returned. Randomness is never drawn here: the
revival uniforms are an argument.
"""

import math

import numpy as np

__all__ = [
    "apply_splits",
    "apply_statistics",
    "assign",
    "batch_statistics",
    "choose_splits",
    "finalize",
    "normalize_into",
    "revive",
    "scheduled_alpha",
    "separate_splits",
    "spherical_closing",
    "train",
]

ALPHA_MIN_FACTOR = 0.1  # F/base.py:18
SPLIT_EPSILON = 1e-4  # F/base.py:28


def scheduled_alpha(alpha0, step, total_steps):
    """Python float64 step size for the 0-based ``step``. F/base.py:174-178."""
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return alpha0 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * cosine)


def assign(x, centroids, spherical=False, dtype="float64"):
    """Brute-force nearest centroid, ties to the lowest index. F/e_means.py:261-268.

    Returns ``(distances, labels, table)``: the value of the winning centroid
    (squared distance, or ``2 - 2 sim`` as the objective uses it, F/e_means.py:266
    and :391-393), the winning index, and the full ``(rows, k)`` value table.
    """
    x = np.asarray(x, dtype=dtype)
    c = np.asarray(centroids, dtype=dtype)
    if spherical:
        table = 2 - 2 * np.einsum("nd,kd->nk", x, c)
    else:
        diff = x[:, None, :] - c[None, :, :]
        table = np.einsum("nkd,nkd->nk", diff, diff)
    labels = table.argmin(axis=1)
    return table[np.arange(len(x)), labels], labels, table


def batch_statistics(x, labels, k, dtype="float64"):
    """Per-cluster sums and counts of one batch. F/e_means.py:394-395."""
    x = np.asarray(x, dtype=dtype)
    sums = np.zeros((k, x.shape[1]), dtype=dtype)
    np.add.at(sums, labels, x)
    counts = np.bincount(labels, minlength=k).astype(dtype)
    return sums, counts


def apply_statistics(centroids, usage, sums, counts, alpha, dtype="float64"):
    """One EMA update, returns ``(centroids, usage)``. F/e_means.py:446-463.

    ``alpha`` is the Python float64 step; ``decay`` and ``replace_usage`` are
    derived from it as the caller does at F/base.py:269.
    """
    scalar = np.dtype(dtype).type
    decay, replace_usage = scalar(1.0 - alpha), alpha == 1
    alpha = scalar(alpha)
    c = np.array(centroids, dtype=dtype)
    n = np.array(usage, dtype=dtype)
    sums = np.asarray(sums, dtype=dtype)
    counts = np.asarray(counts, dtype=dtype)

    touched = counts > 0
    if not replace_usage:
        n *= decay
    retained = n[touched] if not replace_usage else np.zeros_like(counts[touched])
    mass = retained + alpha * counts[touched]
    mean = sums[touched] / counts[touched, None]
    weight = alpha * counts[touched] / mass
    position = c[touched] + weight[:, None] * (mean - c[touched])
    position[weight == 1] = mean[weight == 1]
    c[touched] = position
    n[touched] = mass
    return c, n


def choose_splits(usage, coefficient, uniforms, dtype="float64"):
    """Return ``(source, target)`` index arrays, both empty when nothing splits.

    F/e_means.py:41-45 (threshold) and :220-241 (donors and pairing), with
    ``rng.random_sample(k)`` replaced by the ``uniforms`` argument.
    """
    scalar = np.dtype(dtype).type
    n = np.asarray(usage, dtype=dtype)
    k = len(n)
    threshold = n.sum(dtype=dtype) * scalar(coefficient) / scalar(k)
    unused = n < threshold
    donors = (~unused) & (n > 0)
    nsplit = min(int(unused.sum()), int(donors.sum()))
    if nsplit == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    uniform = np.maximum(
        np.asarray(uniforms, dtype=np.float64), np.finfo("float64").tiny
    )
    keys = np.full(k, -np.inf)
    with np.errstate(divide="ignore"):
        keys[donors] = np.log(n[donors].astype(np.float64)) - np.log(
            -np.log(uniform[donors])
        )
    source = np.argsort(keys)[-nsplit:][::-1]
    target = np.flatnonzero(unused)[:nsplit]
    return source, target


def separate_splits(donor, child, dtype="float64"):
    """Return ``child`` with coordinate 0 of collapsed rows moved. F/e_means.py:48-63."""
    scalar = np.dtype(dtype).type
    child = np.array(child, dtype=dtype)
    collapsed = (np.asarray(donor, dtype=dtype) == child).all(axis=1)
    value = child[:, 0]
    with np.errstate(over="ignore"):
        neighbor = np.nextafter(value, scalar(np.inf))
    neighbor = np.where(
        np.isfinite(neighbor), neighbor, np.nextafter(value, scalar(-np.inf))
    )
    child[:, 0] = np.where(collapsed, neighbor, value)
    return child


def apply_splits(centroids, usage, source, target, dtype="float64"):
    """Split each ``source`` into itself and ``target``. F/e_means.py:243-256."""
    c = np.array(centroids, dtype=dtype)
    n = np.array(usage, dtype=dtype)
    base = c[source]
    sign = np.ones(c.shape[1], dtype=dtype)
    sign[1::2] = -1.0
    offset = np.dtype(dtype).type(SPLIT_EPSILON) * sign
    donor_rows = base * (1.0 - offset)
    child_rows = separate_splits(donor_rows, base * (1.0 + offset), dtype)
    half = n[source] / 2.0

    n[source] = half
    c[source] = donor_rows
    n[target] = half
    c[target] = child_rows
    return c, n


def revive(centroids, usage, uniforms, coefficient, dtype="float64"):
    """Return ``(centroids, usage, n_split)``. F/base.py:232-234."""
    source, target = choose_splits(usage, coefficient, uniforms, dtype)
    if len(source) == 0:
        return np.array(centroids, dtype=dtype), np.array(usage, dtype=dtype), 0
    c, n = apply_splits(centroids, usage, source, target, dtype)
    return c, n, len(source)


def normalize_into(source, dtype="float64"):
    """Unit rows, max-abs prescale, no epsilon, zero stays zero. F/e_means_spherical.py:37-40."""
    values = np.asarray(source, dtype=dtype)
    maximum = np.max(np.abs(values), axis=1, keepdims=True)
    work = np.divide(values, np.where(maximum > 0, maximum, 1))
    norm = np.sqrt(np.einsum("ij,ij->i", work, work))[:, None]
    return np.divide(work, np.where(norm > 0, norm, 1))


def finalize(centroids, pass_sums, pass_counts, dtype="float64"):
    """Euclidean closing mean; empty rows keep their position. F/e_means.py:503-514."""
    c = np.array(centroids, dtype=dtype)
    sums = np.asarray(pass_sums, dtype=dtype)
    counts = np.asarray(pass_counts)
    nonempty = counts > 0
    c[nonempty] = sums[nonempty] / counts[nonempty, None].astype(dtype)
    return c


def spherical_closing(centroids, pass_sums, pass_counts, dtype="float64"):
    """Spherical closing mean; every row is normalized. F/e_means.py:471-488."""
    raw = np.asarray(centroids, dtype=dtype)
    sums = np.asarray(pass_sums, dtype=dtype)
    counts = np.asarray(pass_counts)
    mean = sums / np.maximum(counts, 1)[:, None].astype(dtype)
    mean = np.where((counts > 0)[:, None], mean, raw)
    return normalize_into(mean, dtype)


def _batch_and_alpha0(n, k, d, nepochs, batch_size, alpha0):
    """Batch size and initial step, ``batch_law="auto"``. F/base.py:67-99, :133-153."""

    def power_of_two(value):
        if value <= 1:
            return 1
        low = 2 ** int(math.floor(math.log2(value)))
        return low if value / low < 2 * low / value else 2 * low

    if batch_size is None:
        coefficient = 0.00439175 if d <= 16 else 0.035134
        batch = power_of_two(
            coefficient * k**0.134749 * n**0.876473 * nepochs**0.813344
        )
        batch = min(batch, n // 2 if d <= 16 else power_of_two(n / 2))
        batch = max(1, min(batch, n))
    else:
        batch = min(int(batch_size), n)
    if alpha0 is None:
        alpha0 = 0.8244 * k**-0.4617 * batch**0.9003 * n**-0.4498 * nepochs**-0.1057
        alpha0 = min(max(alpha0, 1e-4), 1.0)
    return batch, float(alpha0)


def _epoch_rows(n, nepochs):
    """Rows of each epoch. F/base.py:156-166."""
    whole = math.floor(nepochs)
    remainder = int(round((nepochs - whole) * n))
    if whole == 0:
        return [remainder]
    return [n] * (whole - 1) + ([remainder] if remainder else []) + [n]


def train(
    x, k, nepochs=5, batch_size=None, alpha0=None, spherical=False, seed=1234,
    dtype="float64",
):
    """One whole run with revival off. F/e_means.py:547-595, F/base.py:249-286.

    ``x`` is rounded to float32 first, as the reference does (F/e_means.py:550), and
    then held in ``dtype``. Returns a dict with ``centroids`` ``(k, d)`` after the
    closing mean, ``labels`` int64 ``(n,)`` of the last pass (-1 for a row that pass
    did not visit), ``objective`` float64 per epoch, and per visited row of the last
    pass ``distance`` (to the winner) and ``gap`` (second best minus best; ``inf``
    for an unvisited row or ``k == 1``).
    """
    x = np.asarray(x, dtype=np.float32).astype(dtype)
    n, d = x.shape
    batch, alpha0 = _batch_and_alpha0(n, k, d, nepochs, batch_size, alpha0)
    rows_per_epoch = _epoch_rows(n, nepochs)
    total_steps = sum((rows + batch - 1) // batch for rows in rows_per_epoch)

    c = x.copy() if n == k else x[np.random.RandomState(seed).permutation(n)[:k]]
    if spherical:
        c = normalize_into(c, dtype)
    usage = np.full(k, 2.0**-16, dtype=dtype)
    labels = np.full(n, -1, dtype=np.int64)
    distance = np.zeros(n)
    gap = np.full(n, np.inf)
    pass_sums = np.zeros_like(c)
    pass_counts = np.zeros(k, dtype=np.float64)
    objective = []
    step = 0
    for epoch, visited in enumerate(rows_per_epoch):
        last = epoch == len(rows_per_epoch) - 1
        order = np.random.RandomState((seed * 1000003 + epoch) % 2**32).permutation(n)
        total = np.float64(0)
        for begin in range(0, visited, batch):
            index = order[begin:min(begin + batch, visited)]
            rows = x[index]
            readout = normalize_into(c, dtype) if spherical else c
            values, winners, table = assign(rows, readout, spherical, dtype)
            total += values.sum(dtype="float64")
            sums, counts = batch_statistics(rows, winners, k, dtype)
            if last:
                pass_sums += sums
                pass_counts += counts
                labels[index] = winners
                distance[index] = values
                if k > 1:
                    best_two = np.partition(table.astype(np.float64), 1, axis=1)[:, :2]
                    gap[index] = best_two[:, 1] - best_two[:, 0]
            alpha = scheduled_alpha(alpha0, step, total_steps)
            c, usage = apply_statistics(c, usage, sums, counts, alpha, dtype)
            step += 1
        objective.append(total)

    closing = spherical_closing if spherical else finalize
    return {
        "centroids": closing(c, pass_sums, pass_counts, dtype),
        "labels": labels,
        "objective": np.asarray(objective, dtype=np.float64),
        "distance": distance,
        "gap": gap,
    }
