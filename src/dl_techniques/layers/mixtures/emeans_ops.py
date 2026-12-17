# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Portions of this file are a port of faiss ``contrib/e_means`` at commit
# fc1095a9314f, used under the MIT license:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Stateless tensor operations of e-means (mini-batch k-means with an EMA state).

Each cluster ``j`` keeps a usage ``N_j`` (an exponential moving average of its
point count) and a centroid ``c_j = S_j / N_j``. One update of the algorithm is::

    labels        = assign_blockwise(x, readout)          # one snapshot per batch
    sums, counts  = batch_statistics(x, labels, k)
    alpha, ...    = scheduled_alpha(alpha0, step, M)      # pre-increment step
    c, N          = ema_update(c, N, sums, counts, ...)
    c, N, n_split = revive_unused(c, N, uniforms, tau)    # every 5 updates

and the closing pass ends with :func:`closing_mean`. Nothing here holds state,
draws a random number or decides when revival runs; the caller owns all three.
The math runs in the dtype of the arguments, which must be float32 or wider.
The last section resolves the *recipe* of a run (batch size, ``alpha0``, rows per
epoch, number of updates) in plain Python, see :func:`resolve_emeans_recipe`.
The module is not registered with Keras.

Port target: faiss ``contrib/e_means`` at commit ``fc1095a9314f``. Deviations from
that revision, each deliberate:

- **Coincident donor and child** (a donor centroid that is zero or subnormal in
  every coordinate). The reference moves coordinate 0 of the child to
  ``nextafter``, a float32 subnormal that a flush-to-zero kernel turns back into
  the donor's value. Here the child's coordinate 0 moves by the smallest normal
  float32. Squared distances to the pair can still tie, as in the reference.
- **Ties are broken to the lowest index only up to float rounding.** Scores that
  are bit-equal go to the lowest index, within a block and across blocks. Two
  bit-identical centroids do not always get bit-equal scores, because a matmul
  may round its remainder columns differently from the rest. This happens inside
  a single matmul as well as across blocks, so no block size restores it. The
  winner is then a centroid whose distance equals the minimum up to rounding.
- **The schedule is a float64 table computed on the host** with ``math.cos``, as
  the reference computes it, and gathered by step. An in-graph float64 ``cos``
  differs in the last ulp under XLA, which moves ``1 - alpha`` in float32.
- **Revival uniforms are an argument** of :func:`revive_unused`. The reference
  draws them from ``np.random.RandomState``, which cannot run in a graph, so a
  run with revival matches the reference algorithmically and not draw for draw.
- **The donor key takes its logarithm in float64.** In the Gumbel key
  ``log N - log(-log u)`` of :func:`revive_unused` the reference takes ``log N`` of
  its float32 usage in float32; here the usage is cast to float64 first. Only keys
  that are equal up to float32 rounding can order differently.
- **Degenerate recipes are refused.** The reference does not check for fewer rows
  than clusters (``n < k``), nor for an epoch budget so small that its row count
  rounds to 0 (``epoch_rows == [0]``, a run with no update at all).
  :func:`resolve_emeans_recipe` raises ``ValueError`` on both, naming the values.
  It also refuses a given ``alpha0`` outside ``(0, 1]``, which the reference
  neither clamps nor checks.

References:
    - Bessa et al., 2026. e-means: outperforming k-means (in one-tenth the
      epochs). arXiv:2611.09501v1.
"""

import functools
import keras
import math
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.validation import (
    float_in_range,
    non_negative_float,
    positive_float,
    positive_int,
)

# ---------------------------------------------------------------------

__all__ = [
    "assign_blockwise",
    "batch_statistics",
    "closing_mean",
    "ema_update",
    "epoch_rows",
    "epoch_seed",
    "normalize_rows",
    "resolve_batch_law",
    "resolve_emeans_recipe",
    "resolve_unused_threshold",
    "revive_unused",
    "round_power_of_two",
    "schedule_tensor",
    "scheduled_alpha",
    "step_law",
]

# Cosine floor: the schedule anneals alpha0 towards this fraction of itself.
_ALPHA_MIN_FACTOR = 0.1

# Number of updates between two revival checks.
_CHECK_UNUSED_EVERY = 5

# Initial usage N_j.
_INIT_USAGE = 2.0 ** -16

# Relative coordinate perturbation of a donor split.
_SPLIT_EPSILON = 1e-4

# A cluster is unused when N_j < _UNUSED_THRESHOLD * mean(N).
_UNUSED_THRESHOLD = 0.1

# The default turns revival off at or below this dimension.
_NO_REVIVAL_MAX_D = 2

# Rows scored per piece of an assignment, the reference's assignment chunk size.
_ASSIGNMENT_CHUNK_ROWS = 65536

# ``batch_law='auto'`` picks the quality law at or below this dimension.
_AUTO_QUALITY_MAX_D = 16

# Batch law ``B = C * k^b_k * n^b_n * T^b_T``, as ``(C, b_k, b_n, b_T)``. The
# coefficients are those of the pinned code. Quality is one eighth of throughput.
_BATCH_LAWS = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}

# Step law ``alpha0 = C * k^a_k * B^a_B * n^a_n * T^a_T``, as
# ``(C, a_k, a_B, a_n, a_T)``, clamped to ``[_ALPHA0_MIN, 1]``.
_ALPHA_LAW = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057)
_ALPHA0_MIN = 1e-4

_SMALLEST_NORMAL_FLOAT32 = float(np.finfo(np.float32).tiny)
_SMALLEST_NORMAL_FLOAT64 = float(np.finfo(np.float64).tiny)

# ---------------------------------------------------------------------
# schedule
# ---------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _schedule_table(alpha0: float, total_steps: int) -> np.ndarray:
    """Return the ``total_steps + 1`` float64 step sizes of one run.

    :param alpha0: initial EMA step.
    :type alpha0: float
    :param total_steps: number of batch updates of the run.
    :type total_steps: int
    :return: read-only float64 array whose entry ``t`` is alpha at step ``t``.
    :rtype: np.ndarray
    """
    table = np.empty(total_steps + 1, dtype=np.float64)
    denominator = max(1, total_steps)
    for step in range(total_steps + 1):
        fraction = step / denominator
        cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
        table[step] = alpha0 * (
            _ALPHA_MIN_FACTOR + (1.0 - _ALPHA_MIN_FACTOR) * cosine
        )
    table.setflags(write=False)
    return table


def schedule_tensor(alpha0: float, total_steps: int) -> Any:
    """The step sizes of one run as a float64 tensor, the ``table`` of :func:`scheduled_alpha`.

    Each call converts all ``total_steps + 1`` entries, so a caller that steps many
    times keeps the result. In a graph the result is a constant of that graph and
    must not be kept across traces.

    :param alpha0: initial EMA step, a Python number.
    :type alpha0: float
    :param total_steps: number of updates ``M`` of the run, a Python int.
    :type total_steps: int
    :return: float64 tensor ``(total_steps + 1,)``.
    :rtype: Any
    """
    return keras.ops.convert_to_tensor(
        _schedule_table(float(alpha0), int(total_steps)), dtype="float64"
    )


def scheduled_alpha(
    alpha0: float,
    step: Any,
    total_steps: int,
    dtype: str = "float32",
    table: Any = None,
) -> Tuple[Any, Any, Any]:
    """EMA step, usage decay and replace flag at a 0-based update index.

    ``alpha = alpha0 * (0.1 + 0.9 * (1 + cos(pi * t / M)) / 2)`` with ``t``
    clamped to ``M``. Step 0 gives ``alpha0`` exactly.

    :param alpha0: initial EMA step, a Python number.
    :type alpha0: float
    :param step: number of updates already applied, an integer scalar or tensor
        (any shape), read before the caller increments it.
    :type step: Any
    :param total_steps: number of updates ``M`` of the run, a Python int.
    :type total_steps: int
    :param dtype: dtype of the two returned scalars.
    :type dtype: str
    :param table: the result of :func:`schedule_tensor` for the same ``alpha0`` and
        ``total_steps``, or None to convert it here.
    :type table: Any
    :return: ``(alpha, decay, replace)``: ``alpha`` and ``1 - alpha`` computed in
        float64 and then cast to ``dtype``, and the boolean ``alpha == 1``
        decided on the float64 value.
    :rtype: Tuple[Any, Any, Any]
    """
    # DECISION plan-2026-12-17T141331-7421668a/D-003: alpha and 1 - alpha are formed in
    # float64 from the integer step, and `replace` is decided before the cast. Do not
    # compute them in float32, and do not test alpha == 1 on the cast value: a float64
    # alpha just below 1 rounds to 1.0 and would skip the decay. See decisions.md D-003.
    # DECISION plan-2026-12-17T141331-7421668a/D-013: the float64 values come from a host
    # table. Do not replace the gather with keras.ops.cos: under XLA it differs from
    # math.cos in the last ulp and changes float32(1 - alpha). See decisions.md D-013.
    if table is None:
        table = schedule_tensor(alpha0, total_steps)
    index = keras.ops.minimum(
        keras.ops.cast(step, "int64"),
        keras.ops.convert_to_tensor(int(total_steps), dtype="int64"),
    )
    alpha = keras.ops.take(table, index)
    one = keras.ops.convert_to_tensor(1.0, dtype="float64")
    return (
        keras.ops.cast(alpha, dtype),
        keras.ops.cast(one - alpha, dtype),
        keras.ops.equal(alpha, one),
    )


# ---------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------


def _nonzero_divisor(value: Any) -> Any:
    """Return ``value`` with every non-positive entry replaced by 1.

    :param value: non-negative tensor.
    :type value: Any
    :return: tensor of the same shape and dtype, safe to divide by.
    :rtype: Any
    """
    return keras.ops.where(value > 0, value, keras.ops.ones_like(value))


def normalize_rows(x: Any) -> Any:
    """L2-normalize the last axis, without an epsilon; a zero row stays zero.

    Each row is divided by its largest absolute coordinate before it is squared,
    so rows at scale ``1e-30`` or ``1e30`` keep their direction. Bit-identical to
    the reference's ``normalize_into`` in eager and graph mode on rows whose sum
    of squares is exact; XLA may differ by one ulp.

    :param x: tensor ``(..., D)``, float32 or wider, finite.
    :type x: Any
    :return: tensor of the same shape and dtype.
    :rtype: Any
    """
    # DECISION plan-2026-12-17T141331-7421668a/D-011: own two-division normalizer. Do not
    # substitute utils.tensors.l2_normalize: its epsilon and its grappler-rewritten
    # divide-by-sqrt are not bit-identical to the reference. See decisions.md D-011.
    work = x / _nonzero_divisor(
        keras.ops.max(keras.ops.abs(x), axis=-1, keepdims=True)
    )
    norm = keras.ops.sqrt(
        keras.ops.sum(keras.ops.square(work), axis=-1, keepdims=True)
    )
    return work / _nonzero_divisor(norm)


# ---------------------------------------------------------------------
# assignment and batch statistics
# ---------------------------------------------------------------------


def _block_scores(x: Any, centroids: Any, spherical: bool) -> Any:
    """Unclamped ranking scores of every row against one block of centroids.

    :param x: rows ``(B, D)``, already in the frame of the call.
    :type x: Any
    :param centroids: one block ``(b, D)`` in the same frame.
    :type centroids: Any
    :param spherical: rank by dot product instead of squared distance.
    :type spherical: bool
    :return: ``(B, b)``: ``||c||^2 - 2 x.c``, or ``-x.c`` when spherical. Lower
        is nearer.
    :rtype: Any
    """
    cross = keras.ops.matmul(x, keras.ops.transpose(centroids))
    if spherical:
        return -cross
    squared = keras.ops.sum(keras.ops.square(centroids), axis=-1)
    return keras.ops.expand_dims(squared, axis=0) - 2.0 * cross


def _improves(candidate: Any, best: Any) -> Any:
    """Whether a later block's score replaces the running best (ties do not).

    :param candidate: best scores of the later block, ``(B,)``.
    :type candidate: Any
    :param best: best scores of the earlier blocks, ``(B,)``.
    :type best: Any
    :return: boolean tensor ``(B,)``.
    :rtype: Any
    """
    return candidate < best


def _assign_rows(
    x: Any,
    centroids: Any,
    centre: Any,
    block: int,
    spherical: bool,
) -> Tuple[Any, Any]:
    """Score one piece of rows against every block of centroids.

    :param x: rows ``(B, D)``, not yet centred.
    :type x: Any
    :param centroids: ``(k, D)``, already in the frame of the call.
    :type centroids: Any
    :param centre: ``(1, D)`` shift of the frame, None when spherical.
    :type centre: Any
    :param block: number of centroids scored per matmul.
    :type block: int
    :param spherical: assign by largest dot product.
    :type spherical: bool
    :return: ``(scores, labels)`` as :func:`assign_blockwise` returns them.
    :rtype: Tuple[Any, Any]
    """
    if not spherical:
        x = x - centre

    # DECISION plan-2026-12-17T141331-7421668a/D-012: lowest index on bit-equal scores only.
    # Do not "fix" identical-centroid ties by forcing block = k: a single matmul already
    # rounds its remainder columns differently (measured). See decisions.md D-012.
    best, labels = None, None
    for start in range(0, int(centroids.shape[0]), block):
        scores = _block_scores(x, centroids[start:start + block], spherical)
        value = keras.ops.min(scores, axis=-1, initial=math.inf)
        index = keras.ops.argmin(scores, axis=-1) + start
        if best is None:
            best, labels = value, index
        else:
            better = _improves(value, best)
            best = keras.ops.where(better, value, best)
            labels = keras.ops.where(better, index, labels)

    if spherical:
        distance = 2.0 + 2.0 * best
    else:
        distance = keras.ops.maximum(
            best + keras.ops.sum(keras.ops.square(x), axis=-1), 0.0
        )
    return distance, keras.ops.cast(labels, "int32")


def assign_blockwise(
    x: Any,
    centroids: Any,
    block: int,
    spherical: bool,
) -> Tuple[Any, Any]:
    """Nearest centroid of every row, scored ``block`` centroids at a time.

    Rows are scored in pieces of at most ``_ASSIGNMENT_CHUNK_ROWS``, so one score
    tensor is at most ``(_ASSIGNMENT_CHUNK_ROWS, block)`` whatever ``B`` is; no
    ``(B, k, D)`` tensor is formed. In the Euclidean case rows and centroids are
    shifted by the mean of all ``k`` centroids, taken once per call, so every piece
    and every block is scored in the same frame and float32 does not cancel on data
    far from the origin. Bit-equal scores go to the lowest index; see the module
    docstring for what rounding can do to identical centroids.

    :param x: rows ``(B, D)``, float32 or wider. ``B`` may be unknown or 0.
    :type x: Any
    :param centroids: ``(k, D)`` in the dtype of ``x``, with static ``k``. In
        spherical mode these must already be the unit readout rows.
    :type centroids: Any
    :param block: number of centroids scored per matmul, a positive Python int.
    :type block: int
    :param spherical: assign by largest dot product instead of smallest distance.
    :type spherical: bool
    :return: ``(scores, labels)``: ``scores`` ``(B,)`` is the squared distance to
        the winner clamped at 0, or ``2 - 2 sim`` when spherical; ``labels``
        ``(B,)`` is int32.
    :rtype: Tuple[Any, Any]
    """
    # DECISION plan-2026-12-17T141331-7421668a/D-006: one frame per call, argmin on the
    # unclamped score, strict `<` across blocks. Do not call mean_shift_ops.pairwise_sq_dist
    # per block: it re-centres on each block and clamps before the argmin. See decisions.md D-006.
    centre = None
    if not spherical:
        centre = keras.ops.mean(centroids, axis=0, keepdims=True)
        centroids = centroids - centre

    chunk = _ASSIGNMENT_CHUNK_ROWS
    static_rows = x.shape[0]
    if static_rows is not None and static_rows <= chunk:
        return _assign_rows(x, centroids, centre, block, spherical)

    # DECISION plan-2026-12-17T141331-7421668a/D-018: a loop over pieces of one fixed
    # size, the last piece shifted back so it ends on the last row. Do not give the last
    # piece its own shorter size (XLA needs constant slice sizes inside a loop), and do
    # not drop the `minimum(min(labels), 0)` term: it is always 0, and it makes the next
    # iteration wait for this argmin. Without it TF runs 10 iterations at once and holds
    # 10 score tensors (measured). See decisions.md D-018.
    x = keras.ops.stop_gradient(x)
    shape = keras.ops.shape(x)
    rows, width = shape[0], shape[1]
    size = keras.ops.minimum(rows, chunk)
    last_start = rows - size

    def more(start: Any, scores: Any, labels: Any) -> Any:
        return start < rows

    def piece(start: Any, scores: Any, labels: Any) -> Any:
        begin = keras.ops.minimum(start, last_start)
        part_scores, part_labels = _assign_rows(
            keras.ops.slice(x, (begin, 0), (size, width)),
            centroids, centre, block, spherical,
        )
        serial = keras.ops.minimum(keras.ops.min(part_labels), 0)
        return (
            start + size + serial,
            keras.ops.slice_update(scores, (begin,), part_scores),
            keras.ops.slice_update(labels, (begin,), part_labels),
        )

    _, scores, labels = keras.ops.while_loop(
        more,
        piece,
        (
            keras.ops.zeros_like(rows),
            keras.ops.zeros_like(x[:, 0]),
            keras.ops.zeros_like(x[:, 0], dtype="int32"),
        ),
    )
    return scores, labels


def batch_statistics(
    x: Any, labels: Any, n_clusters: int, valid: Any = None
) -> Tuple[Any, Any]:
    """Per-cluster sum and count of the rows of one batch.

    :param x: rows ``(B, D)``, float32 or wider. ``B`` may be 0. Rows that ``valid``
        excludes must already be zero.
    :type x: Any
    :param labels: int32 ``(B,)`` with values in ``[0, n_clusters)``.
    :type labels: Any
    :param n_clusters: number of clusters ``k``, a Python int.
    :type n_clusters: int
    :param valid: boolean ``(B,)``, False for a row that is not counted; None counts
        every row.
    :type valid: Any
    :return: ``(sums (k, D), counts (k,))``, both in the dtype of ``x``.
    :rtype: Tuple[Any, Any]
    """
    sums = keras.ops.segment_sum(x, labels, num_segments=n_clusters)
    weights = (
        keras.ops.ones_like(labels, dtype=x.dtype)
        if valid is None else keras.ops.cast(valid, x.dtype)
    )
    counts = keras.ops.segment_sum(weights, labels, num_segments=n_clusters)
    return sums, counts


# ---------------------------------------------------------------------
# EMA update
# ---------------------------------------------------------------------


def _retained_usage(usage: Any, decay: Any, replace: Any) -> Any:
    """Usage of a cluster that received no points in this update.

    With ``replace`` (alpha == 1) the decay is skipped altogether: an untouched
    cluster keeps its usage instead of being multiplied by 0.

    :param usage: usage before the update, ``(k,)``.
    :type usage: Any
    :param decay: ``1 - alpha``.
    :type decay: Any
    :param replace: boolean scalar, ``alpha == 1``.
    :type replace: Any
    :return: tensor ``(k,)``.
    :rtype: Any
    """
    return keras.ops.where(replace, usage, usage * decay)


def ema_update(
    centroids: Any,
    usage: Any,
    sums: Any,
    counts: Any,
    alpha: Any,
    decay: Any,
    replace: Any,
) -> Tuple[Any, Any]:
    """Apply one batch's statistics to the centroids and their usage.

    For a cluster with points, ``N' = decay * N + alpha * n`` and
    ``c' = c + (alpha * n / N') * (s / n - c)``; a weight of exactly 1 gives the
    batch mean. With ``replace`` the previous usage of such a cluster is dropped,
    so ``N' = n``. A cluster without points keeps its position, and its usage
    decays unless ``replace``. A usage of exactly 0 produces no NaN.

    :param centroids: ``(k, D)``, unnormalized also in spherical mode.
    :type centroids: Any
    :param usage: ``(k,)``, non-negative, dtype of ``centroids``.
    :type usage: Any
    :param sums: per-cluster point sums ``(k, D)``.
    :type sums: Any
    :param counts: per-cluster point counts ``(k,)``.
    :type counts: Any
    :param alpha: EMA step, scalar in the dtype of ``centroids``.
    :type alpha: Any
    :param decay: ``1 - alpha``, scalar in the dtype of ``centroids``.
    :type decay: Any
    :param replace: boolean scalar, ``alpha == 1``.
    :type replace: Any
    :return: ``(centroids (k, D), usage (k,))`` after the update.
    :rtype: Tuple[Any, Any]
    """
    touched = counts > 0
    idle = _retained_usage(usage, decay, replace)
    previous = keras.ops.where(replace, keras.ops.zeros_like(usage), idle)
    added = alpha * counts
    mass = previous + added

    mean = sums / keras.ops.expand_dims(_nonzero_divisor(counts), axis=-1)
    weight = keras.ops.expand_dims(added / _nonzero_divisor(mass), axis=-1)
    position = centroids + weight * (mean - centroids)
    position = keras.ops.where(weight == 1, mean, position)

    new_centroids = keras.ops.where(
        keras.ops.expand_dims(touched, axis=-1), position, centroids
    )
    new_usage = keras.ops.where(touched, mass, idle)
    return new_centroids, new_usage


# ---------------------------------------------------------------------
# revival
# ---------------------------------------------------------------------


def resolve_unused_threshold(value: Optional[float], d: int) -> float:
    """Revival threshold ``tau`` of a run, picked from ``d`` when not given.

    :param value: ``None`` for the default, or a finite number >= 0 (0 disables
        revival).
    :type value: Optional[float]
    :param d: feature dimension.
    :type d: int
    :return: the threshold as a Python float.
    :rtype: float
    :raises ValueError: if ``value`` is negative, NaN, infinite or a bool.
    """
    if value is None:
        return 0.0 if d <= _NO_REVIVAL_MAX_D else _UNUSED_THRESHOLD
    return float(non_negative_float(value, "unused_threshold"))


def _unused_threshold_value(usage: Any, threshold: float) -> Any:
    """Usage below which a cluster is unused: ``threshold * mean(usage)``.

    :param usage: ``(k,)`` usage after the EMA update, static ``k``.
    :type usage: Any
    :param threshold: coefficient ``tau``.
    :type threshold: float
    :return: scalar in the dtype of ``usage``.
    :rtype: Any
    """
    coefficient = keras.ops.convert_to_tensor(threshold, dtype=usage.dtype)
    count = keras.ops.convert_to_tensor(float(usage.shape[0]), dtype=usage.dtype)
    return keras.ops.sum(usage) * coefficient / count


def _is_unused(usage: Any, limit: Any) -> Any:
    """Clusters to rebuild: usage strictly below ``limit``.

    :param usage: ``(k,)``.
    :type usage: Any
    :param limit: scalar from :func:`_unused_threshold_value`.
    :type limit: Any
    :return: boolean ``(k,)``.
    :rtype: Any
    """
    return usage < limit


def _is_donor(unused: Any, usage: Any) -> Any:
    """Clusters that may be split: not unused, and with positive usage.

    :param unused: boolean ``(k,)``.
    :type unused: Any
    :param usage: ``(k,)``.
    :type usage: Any
    :return: boolean ``(k,)``.
    :rtype: Any
    """
    return keras.ops.logical_and(keras.ops.logical_not(unused), usage > 0)


def _split_offset(d: int, dtype: Any) -> Any:
    """Relative offset of a split, ``+eps`` on even and ``-eps`` on odd coordinates.

    :param d: feature dimension.
    :type d: int
    :param dtype: dtype of the result.
    :type dtype: Any
    :return: tensor ``(d,)``. The donor is scaled by ``1 - offset`` and the child
        by ``1 + offset``.
    :rtype: Any
    """
    sign = np.ones(d, dtype=np.float64)
    sign[1::2] = -1.0
    return keras.ops.convert_to_tensor(_SPLIT_EPSILON * sign, dtype=dtype)


def _separate_splits(donor: Any, child: Any) -> Any:
    """Move coordinate 0 of every child row that is bit-identical to its donor row.

    :param donor: ``(k, D)``.
    :type donor: Any
    :param child: ``(k, D)``, same dtype.
    :type child: Any
    :return: ``child`` with the collapsed rows moved, same shape and dtype.
    :rtype: Any
    """
    collapsed = keras.ops.all(donor == child, axis=-1, keepdims=True)
    first = child[:, :1]
    # DECISION plan-2026-12-17T141331-7421668a/D-007: nudge by the smallest NORMAL float32.
    # Do not port the reference's nextafter: from 0 it is a subnormal, and a flush-to-zero
    # kernel returns it to 0, leaving donor == child. See decisions.md D-007.
    nudge = keras.ops.where(
        collapsed,
        keras.ops.full_like(first, _SMALLEST_NORMAL_FLOAT32),
        keras.ops.zeros_like(first),
    )
    return keras.ops.concatenate([first + nudge, child[:, 1:]], axis=-1)


def revive_unused(
    centroids: Any,
    usage: Any,
    uniforms: Any,
    threshold: float,
) -> Tuple[Any, Any, Any]:
    """Rebuild unused clusters by splitting donors drawn in proportion to usage.

    Unused clusters, lowest index first, are paired with donors in descending
    order of the Gumbel key ``log N - log(-log u)``, which samples donors without
    replacement with probability proportional to ``N``. Donor and child both
    start from the donor's centroid, scaled by ``1 - offset`` and ``1 + offset``,
    and each takes half of the donor's usage. All shapes are fixed, so the result
    equals the input when nothing splits.

    :param centroids: ``(k, D)`` with static ``k`` and ``D``.
    :type centroids: Any
    :param usage: ``(k,)`` usage after the EMA update, dtype of ``centroids``.
    :type usage: Any
    :param uniforms: ``(k,)`` draws from ``[0, 1)``, one per cluster.
    :type uniforms: Any
    :param threshold: coefficient ``tau`` of the mean usage; 0 disables revival.
    :type threshold: float
    :return: ``(centroids, usage, n_split)`` with ``n_split`` an int32 scalar.
    :rtype: Tuple[Any, Any, Any]
    """
    k, d = int(centroids.shape[0]), int(centroids.shape[1])
    unused = _is_unused(usage, _unused_threshold_value(usage, threshold))
    donors = _is_donor(unused, usage)
    n_split = keras.ops.minimum(
        keras.ops.sum(keras.ops.cast(unused, "int32")),
        keras.ops.sum(keras.ops.cast(donors, "int32")),
    )

    draws = keras.ops.cast(uniforms, "float64")
    draws = keras.ops.maximum(
        draws, keras.ops.full_like(draws, _SMALLEST_NORMAL_FLOAT64)
    )
    mass = keras.ops.cast(usage, "float64")
    keys = keras.ops.where(
        donors,
        keras.ops.log(keras.ops.where(donors, mass, keras.ops.ones_like(mass)))
        - keras.ops.log(-keras.ops.log(draws)),
        keras.ops.full_like(mass, -math.inf),
    )
    _, order = keras.ops.top_k(keys, k=k, sorted=True)

    donor_rank = keras.ops.cast(keras.ops.argsort(order), "int32")
    target_rank = keras.ops.cast(
        keras.ops.cumsum(keras.ops.cast(unused, "int32")), "int32"
    ) - 1
    is_source = keras.ops.logical_and(donors, donor_rank < n_split)
    is_target = keras.ops.logical_and(unused, target_rank < n_split)

    origin = keras.ops.where(
        is_target,
        keras.ops.take(order, keras.ops.clip(target_rank, 0, k - 1)),
        keras.ops.arange(k, dtype="int32"),
    )
    base = keras.ops.take(centroids, origin, axis=0)
    offset = _split_offset(d, centroids.dtype)
    donor_rows = base * (1.0 - offset)
    child_rows = _separate_splits(donor_rows, base * (1.0 + offset))

    new_centroids = keras.ops.where(
        keras.ops.expand_dims(is_target, axis=-1),
        child_rows,
        keras.ops.where(
            keras.ops.expand_dims(is_source, axis=-1), donor_rows, centroids
        ),
    )
    new_usage = keras.ops.where(
        keras.ops.logical_or(is_source, is_target),
        keras.ops.take(usage, origin) / 2.0,
        usage,
    )
    return new_centroids, new_usage, n_split


# ---------------------------------------------------------------------
# closing pass
# ---------------------------------------------------------------------


def closing_mean(
    pass_sums: Any,
    pass_counts: Any,
    centroids: Any,
    spherical: bool,
) -> Any:
    """Centroids at the end of the closing pass.

    A cluster that received points becomes the unweighted mean of those points;
    any other cluster keeps its EMA position. In spherical mode every row is then
    normalized, the empty clusters included.

    :param pass_sums: per-cluster point sums of the pass, ``(k, D)``.
    :type pass_sums: Any
    :param pass_counts: per-cluster point counts of the pass, ``(k,)``, integer
        or float.
    :type pass_counts: Any
    :param centroids: current unnormalized EMA positions, ``(k, D)``.
    :type centroids: Any
    :param spherical: normalize the result.
    :type spherical: bool
    :return: ``(k, D)`` in the dtype of ``centroids``.
    :rtype: Any
    """
    dtype = centroids.dtype
    counts = keras.ops.cast(pass_counts, dtype)
    hit = keras.ops.expand_dims(counts > 0, axis=-1)
    mean = keras.ops.cast(pass_sums, dtype) / keras.ops.expand_dims(
        _nonzero_divisor(counts), axis=-1
    )
    mean = keras.ops.where(hit, mean, centroids)
    return normalize_rows(mean) if spherical else mean


# ---------------------------------------------------------------------
# recipe: batch size, initial step and number of updates of a run
#
# Plain Python on Python numbers, resolved once per run before any tensor exists.
# ---------------------------------------------------------------------


def round_power_of_two(value: float) -> int:
    """Round to the nearest power of two, nearest by ratio; 1 at or below 1.

    :param value: a finite number.
    :type value: float
    :return: a power of two >= 1. A value exactly between two powers (by ratio)
        goes to the larger one.
    :rtype: int
    """
    if value <= 1:
        return 1
    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if value / low < high / value else high


def step_law(n: int, k: int, nepochs: float, batch_size: int) -> float:
    """Initial EMA step that the fitted law couples to a batch size.

    :param n: number of training rows.
    :type n: int
    :param k: number of clusters.
    :type k: int
    :param nepochs: epoch budget ``T``, positive.
    :type nepochs: float
    :param batch_size: resolved batch size ``B``.
    :type batch_size: int
    :return: ``alpha0`` in ``[1e-4, 1]``.
    :rtype: float
    """
    coefficient, k_exp, batch_exp, n_exp, epoch_exp = _ALPHA_LAW
    alpha0 = (
        coefficient
        * k ** k_exp
        * batch_size ** batch_exp
        * n ** n_exp
        * nepochs ** epoch_exp
    )
    return min(max(alpha0, _ALPHA0_MIN), 1.0)


def resolve_batch_law(batch_law: str, d: int) -> Tuple[str, str]:
    """Resolve a requested batch law to the name of a fitted law.

    :param batch_law: ``'auto'``, ``'quality'`` or ``'throughput'``.
    :type batch_law: str
    :param d: feature dimension, read only by ``'auto'``.
    :type d: int
    :return: ``(law, reason)`` with ``law`` a key of the fitted laws.
    :rtype: Tuple[str, str]
    :raises ValueError: if ``batch_law`` is none of the three names.
    """
    if batch_law == "auto":
        if d <= _AUTO_QUALITY_MAX_D:
            return "quality", f"d <= {_AUTO_QUALITY_MAX_D}"
        return "throughput", f"d > {_AUTO_QUALITY_MAX_D}"
    if not isinstance(batch_law, str) or batch_law not in _BATCH_LAWS:
        raise ValueError(
            f"batch_law must be one of {['auto', *sorted(_BATCH_LAWS)]}, "
            f"got {batch_law!r}"
        )
    return batch_law, "requested"


def epoch_rows(n: int, nepochs: float) -> List[int]:
    """Rows visited by each epoch of a run with budget ``nepochs``.

    The fractional part of the budget becomes one shorter epoch placed before the
    last full one, so the closing pass is a full pass. Below one epoch, that
    shorter epoch is the whole run.

    :param n: number of training rows.
    :type n: int
    :param nepochs: epoch budget ``T``, positive, may be fractional.
    :type nepochs: float
    :return: rows per epoch; the fractional row count is rounded ties-to-even.
    :rtype: List[int]
    """
    whole = math.floor(nepochs)
    remainder = int(round((nepochs - whole) * n))
    if whole == 0:
        return [remainder]
    return [n] * (whole - 1) + ([remainder] if remainder else []) + [n]


def epoch_seed(seed: int, epoch: int) -> int:
    """Seed of the row permutation of one epoch.

    :param seed: seed of the run.
    :type seed: int
    :param epoch: 0-based epoch index.
    :type epoch: int
    :return: an integer in ``[0, 2^32)``, valid for ``np.random.RandomState``.
    :rtype: int
    """
    return (seed * 1000003 + epoch) % 2 ** 32


def resolve_emeans_recipe(
    n: int,
    k: int,
    d: int,
    nepochs: float = 5,
    batch_law: str = "auto",
    batch_size: Optional[int] = None,
    alpha0: Optional[float] = None,
    unused_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Resolve the batch size, step size and update count of an e-means run.

    The batch size comes from the batch law unless ``batch_size`` is given. A
    given ``batch_size`` is used as it is (only capped at ``n``): no power-of-two
    rounding and no cap at ``n / 2``. ``alpha0`` comes from the step law at the
    resolved batch size unless it is given.

    :param n: number of training rows, after any subsampling. At least ``k``.
    :type n: int
    :param k: number of clusters.
    :type k: int
    :param d: feature dimension.
    :type d: int
    :param nepochs: epoch budget ``T``, positive, may be fractional.
    :type nepochs: float
    :param batch_law: ``'auto'`` (quality when ``d <= 16``, else throughput),
        ``'quality'`` or ``'throughput'``. Checked also when ``batch_size`` is given.
    :type batch_law: str
    :param batch_size: rows per update, or None to use the batch law.
    :type batch_size: Optional[int]
    :param alpha0: initial EMA step in ``(0, 1]``, or None to use the step law.
    :type alpha0: Optional[float]
    :param unused_threshold: revival threshold, or None to pick it from ``d``.
    :type unused_threshold: Optional[float]
    :return: a new dict with ``batch_size``, ``alpha0``, ``alpha0_source``
        (``'given'`` or ``'step_law'``), ``batch_law`` and ``batch_law_reason``
        (both None when ``batch_size`` is given), ``steps_per_pass``,
        ``epoch_rows``, ``epoch_steps`` (updates per epoch, remainder batches
        included), ``total_steps`` (their sum, the ``M`` of the schedule) and
        ``unused_threshold`` (resolved to a float).
    :rtype: Dict[str, Any]
    :raises ValueError: if an argument is invalid, if ``n < k``, or if the epoch
        budget is so small that the run would apply no update.
    """
    owner = "resolve_emeans_recipe"
    n = positive_int(n, "n", owner)
    k = positive_int(k, "k", owner)
    d = positive_int(d, "d", owner)
    nepochs = positive_float(nepochs, "nepochs", owner)
    if batch_size is not None:
        batch_size = positive_int(batch_size, "batch_size", owner)
    if alpha0 is not None:
        alpha0 = float_in_range(
            alpha0, "alpha0", owner, low=0.0, high=1.0, closed="right"
        )
    law, reason = resolve_batch_law(batch_law, d)
    # DECISION plan-2026-12-17T141331-7421668a/D-003: refuse n < k here and a zero-update
    # recipe below. Do not drop either because the reference has no check: it would draw
    # fewer initial rows than clusters, or return a run that never updated.
    # See decisions.md D-003.
    if n < k:
        raise ValueError(
            f"{owner}: need at least as many rows as clusters, got n={n} and k={k}"
        )

    if batch_size is None:
        coefficient, k_exp, n_exp, epoch_exp = _BATCH_LAWS[law]
        batch = round_power_of_two(
            coefficient * k ** k_exp * n ** n_exp * nepochs ** epoch_exp
        )
        # The two caps differ on purpose: each is the cap its law was fitted with.
        cap = round_power_of_two(n / 2) if law == "throughput" else n // 2
        batch = max(1, min(batch, cap, n))
    else:
        batch = min(batch_size, n)
        law, reason = None, None

    rows = epoch_rows(n, nepochs)
    steps = [(count + batch - 1) // batch for count in rows]
    if sum(steps) == 0:
        raise ValueError(
            f"{owner}: nepochs={nepochs} over n={n} rows rounds to epoch_rows={rows}, "
            "a run with no update. Raise nepochs."
        )

    return {
        "batch_size": batch,
        "alpha0": step_law(n, k, nepochs, batch) if alpha0 is None else alpha0,
        "alpha0_source": "step_law" if alpha0 is None else "given",
        "batch_law": law,
        "batch_law_reason": reason,
        "steps_per_pass": (n + batch - 1) // batch,
        "epoch_rows": rows,
        "epoch_steps": steps,
        "total_steps": sum(steps),
        "unused_threshold": resolve_unused_threshold(unused_threshold, d),
    }
