"""Frozen-feature k-NN evaluation + the DINO collapse diagnostic, as one callback.

SSL pretraining has no validation loss to watch. The legacy `src/train/dino/train_dino.py` (deleted, plan 0cf2bb0d) could not
even pass ``validation_data`` -- `DINOLoss` advances its centering EMA inside ``call()``,
so a validation set silently multiplies the per-epoch centering updates. The real
validation signal is this module: a k-NN probe on FROZEN student features, which never
invokes the loss, plus the two numbers that say whether the representation collapsed.

This docstring is the OPERATING MANUAL for reading that probe: the STOP thresholds, what
to do when one fires, and how big a difference has to be before it means anything. It
does NOT carry the evidence -- the measurement record behind every number below is
``research/2026_dino_ssl_measurements.md`` (cited as "the record"), and the per-flag
reference is ``src/dl_techniques/models/vision/dino/README.md`` § 6.2.

-------------------------------------------------------------------------------
Collapse: A DECREASING LOSS DOES NOT RULE IT OUT (read this before reading a run)
-------------------------------------------------------------------------------
The collapsed solution -- every view of every image mapping to the same output
distribution -- is a genuine minimum of DINO's cross-view cross-entropy whenever
centering/sharpening is not doing its job. A run can therefore produce a textbook loss
curve, a clean exit and a completely dead representation. "The loss went down" is a
near-vacuous assertion on its own; these three numbers are what make it mean something:

======================================  ==============================  ===============
number                                  collapse drives it              logged as
======================================  ==============================  ===============
mean pairwise cosine of CLS features    toward 1.0                      ``dino_feat_mean_cos``
entropy of the mean teacher softmax     toward 0                        ``dino_teacher_entropy``
  (as a fraction of ``log(out_dim)``)   toward 0                        ``dino_teacher_entropy_norm``
k-NN top-1                              toward chance                   ``dino_knn_top1_k{10,20}``
======================================  ==============================  ===============

**STOP thresholds.** The run is COLLAPSED -- and that is a REPORTABLE OUTCOME, not a
pass -- if the loss decreases while ANY of these holds:

* ``dino_feat_mean_cos`` > :data:`COLLAPSE_COSINE_THRESHOLD` (0.95); or
* ``dino_teacher_entropy_norm`` < :data:`COLLAPSE_ENTROPY_FRACTION` (0.10), i.e. the
  teacher's mean distribution is within ~10% of zero entropy; or
* ``dino_knn_top1_k20`` sits at chance -- **0.10 for imagenette's 10 classes**.

Do NOT widen these to make a run pass, and do NOT declare the smoke run green on the
loss curve alone. When the flag fires, diagnose it: centering dead (the loss's `center`
Variable never moved), teacher EMA dead (`TeacherEMACallback` self-disabled -- grep the
run log for its warning), or the teacher temperature schedule wrong.

The first two are computed on every evaluation and summarized into
``dino_collapse_flag`` (1.0 = at least one threshold tripped, 0.0 = none), which is also
logged at WARNING level so it appears in the run log, not only in the CSV.

**Reading the entropy columns, and why one can be `nan`.** ``dino_teacher_entropy`` is
DEFINED as the entropy of ``softmax((teacher_logits - center) / teacher_temp)`` -- the
loss's own distribution -- and this module emits ``nan`` rather than substitute a
different quantity under that name. ``dino_teacher_entropy_is_centered`` says which case
a row of ``training_log.csv`` is: ``1.0`` = the entropy columns ARE the documented
quantity; ``0.0`` = they could NOT be computed and are ``nan`` (either no ``dino_loss``
was passed, or the loss's ``center`` width disagrees with the teacher head's -- a WARNING
names which, once); ``nan`` = this epoch was not a k-NN evaluation epoch. The column
exists because ``nan`` ALONE cannot tell a skipped epoch from a degraded one, and a
reader of the CSV has only the CSV.

**THE RULE: a wrong number under the documented name is worse than no number.** That is
not a preference: MEASURED, the uncentered fallback this replaced read FURTHER from the
entropy STOP threshold than the centered quantity, under an unchanged column name -- the
substitution failed toward a false NEGATIVE. The numbers are in
:meth:`KNNEvalCallback._teacher_probabilities`'s docstring.

-------------------------------------------------------------------------------
How big a `dino_knn_top1_*` difference is real (read before quoting one)
-------------------------------------------------------------------------------
**A k-NN top-1 delta below ~0.02 is inside this probe's own band and is evidence of
nothing.** The number is a small-sample estimate and the memory bank's composition moves
it. The bank is ``knn_bank_batches * batch_size`` images ``.take()``n off the fit rows
(the train split minus the selection slice) -- **512 at the ``--smoke`` defaults** (16 x 32) and **2048 at the 64/32 probe settings**
every published figure was measured at (the record § 6 (ii) and § 5 confound 8).

**Every figure and band in this section was measured BEFORE the data protocol moved to
``train.common.image_streams``**: the bank was the full train split read in an unseeded TFDS
file order and the queries were the test split. A run made now banks the fit rows (a seeded
permutation), queries the selection slice each epoch and reads the test split once after
training, so its numbers are comparable to each other and not to the figures below.

The band comes from four ZERO-optimizer-step controls -- four readings of the SAME
untrained network, at **``--seed 42``**, smoke scale, imagenette, bank 64 / query 32.
``dino_knn_top1_k20`` spanned 0.2754-0.2949 (range 0.0195) and ``dino_knn_top1_k10``
spanned 0.2607-0.2793 (range 0.0186) across those four, while ``dino_feat_mean_cos`` was
bit-identical, because the QUERY set came from the unshuffled validation split and only
the BANK moved. The four draws verbatim, and why they differ at one fixed seed, are in
the record § 6 **(iv)**.

**That band is a WITHIN-``--seed 42`` spread and does NOT bound the genuine one.** The
record's ``--seed 1337`` zero-step control (§ 1) already sits ABOVE the top of that span,
at the same scale and estimator. Nothing is inconsistent -- the band was never claimed to
cover other seeds -- but the genuine across-seed / across-process band is WIDER and is
not measurable from inside one seed. Treat 0.0195 as a LOWER bound, and read every rule
below in terms of a run's OWN control rather than in terms of this band.

Reading rules that follow from that measurement:

* **Quote the number against a zero-step random-init control at the same seed, never
  against the 0.10 chance line.** At bank 64 / query 32 on imagenette at the smoke scale
  an UNTRAINED ViT already scores ~0.28, so "3x chance" is mostly architecture, not
  training.
* **That band belongs to ONE estimator: bank 64 / query 32 (2048 images).** Pass
  ``--knn-bank-batches 64 --knn-query-batches 32`` on any run whose number you intend to
  read against a historical figure; the legacy ``train_dino.py --smoke`` (deleted, plan 0cf2bb0d) did NOT (``python -m train dino`` fixes the estimator at 64 / 32, ``train.api.dino_models.FIXED``) (see the paragraph
  above, and `dl_techniques.models.vision.dino`'s README § 6.3 trap 2).
* **The BANK is a function of ``--seed``.** The legacy `train_dino.build_knn_datasets` (deleted, plan 0cf2bb0d; ``train.common.dino_data`` now) took the
  bank off the seeded, seeded-shuffled fit rows, so two runs at the same ``--seed`` share
  the same MEASURING INSTRUMENT. That buys reproducibility of the instrument; it does NOT
  shrink the band above, which was itself measured at a fixed seed.
* **The TRAINING stream is a function of ``--seed`` too, and ``--stateless-augmentation``
  (ON by default) pins the augmentation.** Two no-flag runs at the same ``--seed`` are
  the same experiment and a difference between them is attributable; ``--no-
  stateless-augmentation`` makes such a difference a difference in the DATA THEY TRAINED
  ON. (When the TFDS file interleave was also unseeded a second flag was needed; the
  CPU-only 2-process probe behind that claim is in the record § 4.) Two runs at DIFFERENT
  seeds share neither stream nor bank, and a ~0.02 gap between them is expected from the
  bank alone.
* Every `dino_knn_top1_*` produced BEFORE the bank was seeded -- including the runs in
  ``results/dino_smoke_step12/`` and ``results/dino_step14_confirm/`` -- carries the full
  band, whatever the seed.

-------------------------------------------------------------------------------
The ZERO-OPTIMIZER-STEP control this callback produces for itself
-------------------------------------------------------------------------------
``on_epoch_end(epoch=0)`` fires AFTER a full epoch of training, so the epoch-0 CSV row is
POST-one-epoch and is NOT a random-init baseline -- a confusion this repo has already
made. :meth:`KNNEvalCallback.on_train_begin` produces the baseline: given a
``control_json_path``, it runs the SAME extraction/scoring path ``random_init_repeats``
times BEFORE ``fit()`` performs a single update, and writes per-repeat values plus
min/max/mean/range for every :attr:`~KNNEvalCallback.log_keys` entry to that JSON. The
trainer points it at **``<run_dir>/random_init_control.json``**, a sibling of
``config.json``, and it is DEFAULT-ON at ``random_init_repeats=2``
(``--random-init-repeats 0`` disables it).

**THE RULE: read every k-NN number beside its own run's control. Never a bare delta.**
The measured failure mode of this codebase is quoting a k-NN delta with no control at
all, and two feature extractions cost seconds against runs measured in tens of minutes.

It is a SEPARATE ARTIFACT rather than a CSV column deliberately: `keras.callbacks
.CSVLogger` appends a row per ``on_epoch_end`` ONLY, so a key written at
``on_train_begin`` would reach no row at all, and mutating ``logs`` before epoch 0 is the
one place that can disturb the fieldname freeze described in the next section.

**The repeats are NOT independent, which is why the JSON carries a
``repeats_are_independent`` field at all.** The trainer ``.take(n).cache()``s both probe
datasets on purpose (the same samples every epoch), so re-iterating them across repeats
replays the cache and the repeats are BIT-IDENTICAL -- the within-run range is exactly
**0.0**, by construction (the record § 6, honourable mention 1).

**Do not read that 0.0 as a noise estimate.** It says the instrument is deterministic at
a fixed seed, NOT that the probe is noise-free. Use the run's own control, per the RULE
just above -- neither a bare delta nor the within-seed-42 span is the yardstick. The field
records which case a run was in by FINGERPRINTING the extracted bank rather than by
trusting this paragraph, so a within-run range of 0.0 alongside
``repeats_are_independent: false`` is the expected, correct output -- and a spread
reported WITHOUT that flag would be a FAKE spread (the record, § 5 confound 9).

-------------------------------------------------------------------------------
Two things about this callback that are load-bearing, not cosmetic
-------------------------------------------------------------------------------
1. **It must sit BEFORE `keras.callbacks.CSVLogger` in the callback list, and it must
   write its keys on EPOCH 0.** MEASURED on keras 3.8.0: `CSVLogger` freezes its
   fieldnames from ``sorted(logs.keys())`` on the first epoch it sees, so a key first
   added on epoch 1 NEVER appears in the CSV, and a callback placed AFTER `CSVLogger`
   writes into a `logs` dict already serialized -- silently absent either way. Hence
   :meth:`KNNEvalCallback.on_epoch_end` writes EVERY key on EVERY epoch, filling skipped
   epochs with ``nan`` rather than omitting them.
2. **Features come from the STUDENT BACKBONE, not the projection head.** DINO's protocol
   evaluates the backbone representation; the head is a training-time device thrown away
   at transfer. The tensor is `student.head.input` -- the post-final-norm CLS token, width
   ``embed_dim`` -- NOT `student.output`, width ``dino_out_dim``.

Run the guards (47 tests at the time of writing)::

    CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg .venv/bin/python -m pytest \\
        tests/test_train/test_common_knn_eval.py -q
"""

import json
import hashlib
import keras
import numpy as np
from pathlib import Path
from typing import (
    Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union,
)

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------

#: DINO's k-NN protocol reports k = 10 and k = 20 (Caron et al. 2021, §5 / Table 2).
DEFAULT_KS: Tuple[int, ...] = (10, 20)

#: Temperature of the exp(sim / T) neighbour weighting. The DINO paper uses 0.07.
DEFAULT_KNN_TEMPERATURE: float = 0.07

#: Mean pairwise cosine above which the features are called collapsed (Pre-Mortem 3).
COLLAPSE_COSINE_THRESHOLD: float = 0.95

#: Teacher entropy, as a fraction of log(out_dim), below which it is called collapsed.
COLLAPSE_ENTROPY_FRACTION: float = 0.10

#: Cosine similarity above which two feature rows are treated as the SAME sample.
_NEAR_DUPLICATE_COSINE: float = 1.0 - 1e-6

# Guards the normalization of an all-zero feature row rather than dividing by zero.
_NORM_FLOOR: float = 1e-12


# ---------------------------------------------------------------------
# feature math
# ---------------------------------------------------------------------


def _l2_normalize(features: np.ndarray) -> np.ndarray:
    """Row-normalize in float64. Zero rows come back as zero rows, not NaN."""
    features = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, _NORM_FLOOR)


def _mean_pairwise_cosine(unit_features: np.ndarray) -> float:
    """Mean cosine over the strictly-upper triangle (self-similarity excluded)."""
    n = unit_features.shape[0]
    if n < 2:
        return float("nan")
    gram = unit_features @ unit_features.T
    upper = np.triu_indices(n, k=1)
    return float(np.mean(gram[upper]))


def knn_top1_accuracy(
        bank_features: np.ndarray,
        bank_labels: np.ndarray,
        query_features: np.ndarray,
        query_labels: np.ndarray,
        *,
        k: int = 20,
        temperature: float = DEFAULT_KNN_TEMPERATURE,
        num_classes: Optional[int] = None,
        check_overlap: bool = True,
) -> float:
    """Weighted k-NN top-1 accuracy over cosine similarity -- DINO's eval protocol.

    Interface contract:
        Parameters:
            bank_features: ``(n_bank, d)`` memory-bank features (the fit rows).
            bank_labels: ``(n_bank,)`` integer class labels for the bank.
            query_features: ``(n_query, d)`` features to classify (the selection
                slice, or the test split for the one post-training probe). Must come from samples DISJOINT from the bank -- see
                ``check_overlap``.
            query_labels: ``(n_query,)`` integer ground-truth labels.
            k: Neighbours per query. Clipped to ``n_bank`` when the bank is smaller.
            temperature: Weighting temperature ``T`` in ``exp(sim / T)``. The paper
                uses 0.07; a larger ``T`` approaches an unweighted majority vote.
            num_classes: Class count. ``None`` infers ``max(label) + 1`` over both
                label arrays.
            check_overlap: Run the memory-bank/query overlap guard (below). Only a
                deliberate self-retrieval experiment should switch it off.
        Returns:
            Top-1 accuracy in ``[0, 1]`` as a Python float.
        Failure mode:
            ``ValueError`` for a shape/width mismatch, an empty set, a non-positive
            ``k`` or ``temperature``, or -- from the overlap guard -- a query set
            that appears to contain its own bank entries.

    **The weighting is temperature-weighted, not a majority vote**: each of the ``k``
    neighbours contributes ``exp(sim / T)`` to its own class, and the arg-max class wins.
    This is the paper's rule; the unweighted variant is NOT what ships here.

    **The overlap guard, and why it is not simply "any near-duplicate is a bug".** A k-NN
    whose memory bank contains its own queries reports a high, meaningless accuracy --
    every query retrieves itself at cosine 1.0. But a COLLAPSED representation also puts
    every pair at cosine ~1.0, and that must be reported as collapse rather than refused
    as an overlap. The guard therefore fires only on the combination that is uniquely
    overlap: MOST queries have a near-duplicate in the bank, WHILE the queries are not
    mutually degenerate (their own mean pairwise cosine is below
    :data:`COLLAPSE_COSINE_THRESHOLD`).
    """
    bank_features = np.asarray(bank_features)
    query_features = np.asarray(query_features)
    bank_labels = np.asarray(bank_labels).reshape(-1).astype(np.int64)
    query_labels = np.asarray(query_labels).reshape(-1).astype(np.int64)

    if bank_features.ndim != 2 or query_features.ndim != 2:
        raise ValueError(
            f"bank_features and query_features must be rank-2 (n, d), got "
            f"{bank_features.shape} and {query_features.shape}."
        )
    if bank_features.shape[0] == 0 or query_features.shape[0] == 0:
        raise ValueError(
            f"k-NN needs a non-empty bank and query set, got "
            f"{bank_features.shape[0]} bank and {query_features.shape[0]} query rows."
        )
    if bank_features.shape[1] != query_features.shape[1]:
        raise ValueError(
            f"bank and query features must have the same width, got "
            f"{bank_features.shape[1]} and {query_features.shape[1]}."
        )
    if bank_features.shape[0] != bank_labels.shape[0]:
        raise ValueError(
            f"bank_features has {bank_features.shape[0]} rows but bank_labels has "
            f"{bank_labels.shape[0]}."
        )
    if query_features.shape[0] != query_labels.shape[0]:
        raise ValueError(
            f"query_features has {query_features.shape[0]} rows but query_labels has "
            f"{query_labels.shape[0]}."
        )
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    unit_bank = _l2_normalize(bank_features)
    unit_query = _l2_normalize(query_features)

    # (n_query, n_bank) cosine similarities.
    similarity = unit_query @ unit_bank.T

    if check_overlap:
        # DECISION plan-2026-08-01T105809-dc0c402e/D-030
        # The guard is a CONJUNCTION on purpose. Do NOT simplify it to "any query with
        # a bank entry at cosine ~1.0 is an overlap": a COLLAPSED representation puts
        # EVERY pair at cosine ~1.0, so the simple form would raise on exactly the run
        # this module exists to detect, converting Pre-Mortem 3's reportable outcome
        # into a crash and hiding the diagnostic. Overlap is distinguished from
        # collapse by the queries' OWN mutual similarity being low.
        has_near_duplicate = np.any(similarity > _NEAR_DUPLICATE_COSINE, axis=1)
        duplicate_fraction = float(np.mean(has_near_duplicate))
        query_self_cosine = _mean_pairwise_cosine(unit_query)
        queries_are_degenerate = (
            not np.isnan(query_self_cosine)
            and query_self_cosine > COLLAPSE_COSINE_THRESHOLD
        )
        if duplicate_fraction > 0.5 and not queries_are_degenerate:
            raise ValueError(
                f"the memory bank and the query set OVERLAP: "
                f"{duplicate_fraction:.1%} of queries have a bank entry at cosine "
                f"> {_NEAR_DUPLICATE_COSINE} while the queries are not mutually "
                f"degenerate (their mean pairwise cosine is "
                f"{query_self_cosine:.4f}, below the {COLLAPSE_COSINE_THRESHOLD} "
                f"collapse threshold). Every such query retrieves ITSELF, so the "
                f"reported accuracy would be meaningless. Draw the bank from the "
                f"fit rows and the queries from the selection slice or the test split."
            )

    if num_classes is None:
        num_classes = int(max(bank_labels.max(), query_labels.max())) + 1
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")

    effective_k = int(min(k, bank_features.shape[0]))

    # Top-k by similarity, per query.
    top_index = np.argpartition(-similarity, effective_k - 1, axis=1)[:, :effective_k]
    top_similarity = np.take_along_axis(similarity, top_index, axis=1)

    # exp(sim / T) weighting (the paper's rule). Shift by the row max first: the
    # weights are used only relatively, and exp(1/0.07) already overflows float32.
    shifted = top_similarity - np.max(top_similarity, axis=1, keepdims=True)
    weights = np.exp(shifted / float(temperature))

    neighbour_labels = bank_labels[top_index]
    scores = np.zeros((query_features.shape[0], num_classes), dtype=np.float64)
    np.add.at(
        scores,
        (np.arange(query_features.shape[0])[:, None], neighbour_labels),
        weights,
    )

    predictions = np.argmax(scores, axis=1)
    return float(np.mean(predictions == query_labels))


def collapse_metrics(
        features: np.ndarray,
        teacher_probabilities: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Pre-Mortem 3's collapse detector: feature similarity + teacher entropy.

    Interface contract:
        Parameters:
            features: ``(n, d)`` frozen student CLS features.
            teacher_probabilities: ``(n, out_dim)`` centered+sharpened teacher
                softmax rows, or ``None`` to skip the entropy half (both entropy
                keys then come back as ``nan``).
        Returns:
            ``{"mean_pairwise_cosine", "teacher_entropy",
            "teacher_entropy_normalized", "collapse_flag"}``. ``collapse_flag`` is
            ``1.0`` when either threshold trips and ``0.0`` when neither does; a
            metric that could not be computed (``nan``) never trips it.
        Failure mode:
            ``ValueError`` if ``features`` is not rank-2.

    ``teacher_entropy`` is in NATS and ``teacher_entropy_normalized`` divides it by
    ``log(out_dim)``, the entropy of the uniform distribution -- so it lands in
    ``[0, 1]`` and the "within ~10% of zero" threshold means the same thing at every
    ``out_dim``. The entropy is taken of the MEAN teacher distribution over the batch,
    which is what detects DINO's collapse mode: all mass concentrating on a few output
    dimensions regardless of the input.
    """
    features = np.asarray(features)
    if features.ndim != 2:
        raise ValueError(
            f"features must be rank-2 (n, d), got shape {features.shape}.")

    mean_cosine = _mean_pairwise_cosine(_l2_normalize(features))

    entropy = float("nan")
    entropy_normalized = float("nan")
    if teacher_probabilities is not None:
        probabilities = np.asarray(teacher_probabilities, dtype=np.float64)
        if probabilities.ndim != 2:
            raise ValueError(
                f"teacher_probabilities must be rank-2 (n, out_dim), got shape "
                f"{probabilities.shape}."
            )
        mean_distribution = np.mean(probabilities, axis=0)
        total = float(np.sum(mean_distribution))
        if total > 0:
            mean_distribution = mean_distribution / total
        entropy = float(
            -np.sum(mean_distribution * np.log(np.maximum(mean_distribution, 1e-12)))
        )
        uniform_entropy = float(np.log(max(probabilities.shape[1], 2)))
        entropy_normalized = entropy / uniform_entropy

    collapsed = (
        (not np.isnan(mean_cosine) and mean_cosine > COLLAPSE_COSINE_THRESHOLD)
        or (not np.isnan(entropy_normalized)
            and entropy_normalized < COLLAPSE_ENTROPY_FRACTION)
    )

    return {
        "mean_pairwise_cosine": float(mean_cosine),
        "teacher_entropy": entropy,
        "teacher_entropy_normalized": entropy_normalized,
        "collapse_flag": 1.0 if collapsed else 0.0,
    }


# ---------------------------------------------------------------------
# the callback
# ---------------------------------------------------------------------


class KNNEvalCallback(keras.callbacks.Callback):
    """Evaluate frozen student features by k-NN, and report the collapse diagnostic.

    Every ``every_n_epochs`` epochs (and ALWAYS on epoch 0) this extracts frozen
    student BACKBONE CLS features for a labelled memory bank and a labelled query set,
    runs :func:`knn_top1_accuracy` at each ``k``, computes :func:`collapse_metrics`, and
    writes every number into the epoch ``logs`` dict so `CSVLogger` carries it into
    ``training_log.csv``.

    Args:
        bank_dataset: Batched ``(image, label)`` dataset for the memory bank. Draw it
            from the TRAIN split.
        query_dataset: Batched ``(image, label)`` dataset for the queries. Draw it from
            the SELECTION slice (held out of train) -- disjoint from the bank by
            construction, and checked numerically by :func:`knn_top1_accuracy`'s overlap
            guard. The test split is scored once after training with :meth:`evaluate_split`.
        bank_batches: Batches consumed from ``bank_dataset``.
        query_batches: Batches consumed from ``query_dataset``.
        ks: Neighbour counts to report. DINO reports 10 and 20.
        temperature: Neighbour-weighting temperature.
        every_n_epochs: Evaluation period. Epoch 0 is always evaluated (the CSV
            fieldnames are frozen there).
        dino_loss: The compiled `DINOLoss`, optional but STRONGLY recommended. When
            given AND its ``center`` width matches the teacher head, the teacher
            softmax is CENTERED and SHARPENED exactly as the loss does it
            (``softmax((logits - center) / teacher_temp)``), which is the
            distribution whose entropy the diagnostic is about. When it is absent or
            its width disagrees, the entropy columns are ``nan`` and
            ``dino_teacher_entropy_is_centered`` is ``0.0`` -- a plain
            ``softmax(logits)`` is NOT substituted under the documented name (D-039).
        num_classes: Class count for the k-NN vote; ``None`` infers it from the labels.
        control_json_path: Where :meth:`on_train_begin` writes the ZERO-OPTIMIZER-STEP
            random-init control. ``None`` (the default) SKIPS the control entirely --
            there is nowhere to write it, and a probe whose result is discarded is
            pure cost. The trainer passes ``<run_dir>/random_init_control.json``.
        random_init_repeats: How many times :meth:`on_train_begin` repeats the probe.
            ``0`` disables it even when ``control_json_path`` is given. Each repeat
            RE-EXTRACTS; whether that actually redraws is measured, not assumed (see
            the module docstring and ``repeats_are_independent`` in the JSON).
        compiled: ``False`` (the default) is the eager probe every earlier run used, call
            for call. ``True`` runs the student feature model and the teacher through
            ``tf.function`` with a ``(None, H, W, C)`` signature (one trace, whatever the
            batch size), and skips the teacher forward on the BANK batches, whose teacher
            output :meth:`_evaluate_once` throws away. Same numbers, measured on real
            Imagenette rows (plan e3381378 probe P3): the k-NN accuracies equal to the
            vote, the other five keys within 1e-4 (the compiled graph reorders float32 sums,
            so ``dino_feat_mean_cos`` moved in the 8th digit), and a probe call 3.4 times
            faster than the eager one. The legacy trainer never passes it.

    Raises:
        ValueError: For a non-positive ``every_n_epochs`` / batch count / temperature,
            an empty ``ks``, or -- at evaluation time -- a model that is not a
            `DINOTrainingModel` (no ``student`` attribute) or a student with no
            projection head to read the backbone feature from.

    **This callback never self-disables.** If the model does not expose what it needs it
    RAISES. (`TeacherEMACallback`'s one-warning self-disable is a trap this run already
    guards against; a k-NN probe that quietly stops reporting would hide exactly the
    collapse this module exists to detect.)

    Example:
        ```python
        callbacks.insert(
            index_of_csv_logger,
            KNNEvalCallback(bank_ds, query_ds, bank_batches=16, query_batches=8,
                            dino_loss=loss),
        )
        ```
    """

    def __init__(
            self,
            bank_dataset: Iterable[Any],
            query_dataset: Iterable[Any],
            *,
            bank_batches: int = 16,
            query_batches: int = 8,
            ks: Sequence[int] = DEFAULT_KS,
            temperature: float = DEFAULT_KNN_TEMPERATURE,
            every_n_epochs: int = 1,
            dino_loss: Optional[Any] = None,
            num_classes: Optional[int] = None,
            control_json_path: Optional[Union[str, Path]] = None,
            random_init_repeats: int = 2,
            compiled: bool = False,
    ) -> None:
        super().__init__()

        if bank_batches <= 0 or query_batches <= 0:
            raise ValueError(
                f"bank_batches and query_batches must be positive, got "
                f"{bank_batches} and {query_batches}."
            )
        ks = tuple(int(value) for value in ks)
        if not ks or any(value <= 0 for value in ks):
            raise ValueError(f"ks must be a non-empty tuple of positive ints, got {ks}")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if every_n_epochs <= 0:
            raise ValueError(
                f"every_n_epochs must be positive, got {every_n_epochs}")
        if random_init_repeats < 0:
            raise ValueError(
                f"random_init_repeats must be >= 0 (0 disables the zero-step "
                f"control), got {random_init_repeats}"
            )

        self.bank_dataset = bank_dataset
        self.query_dataset = query_dataset
        self.bank_batches = int(bank_batches)
        self.query_batches = int(query_batches)
        self.ks = ks
        self.temperature = float(temperature)
        self.every_n_epochs = int(every_n_epochs)
        self.dino_loss = dino_loss
        self.num_classes = num_classes
        self.control_json_path = (
            None if control_json_path is None else Path(control_json_path))
        self.random_init_repeats = int(random_init_repeats)

        self.compiled = bool(compiled)

        self._feature_model: Optional[keras.Model] = None
        self._feature_fn: Optional[Any] = None
        self._teacher_fn: Optional[Any] = None
        self._warned: Set[str] = set()

    # -- keys -------------------------------------------------------------

    @property
    def log_keys(self) -> Tuple[str, ...]:
        """Every key this callback writes, in a fixed order.

        The set is FIXED and written on every epoch -- see the module docstring's
        measured note on `CSVLogger` freezing its fieldnames at epoch 0.
        """
        return tuple(
            [f"dino_knn_top1_k{k}" for k in self.ks]
            + [
                "dino_feat_mean_cos",
                "dino_teacher_entropy",
                "dino_teacher_entropy_norm",
                # PROVENANCE marker for the two entropy columns above (D-039).
                # 1.0 = they ARE softmax((logits - center) / teacher_temp), the
                # quantity the module docstring defines. 0.0 = they could not be
                # computed (no dino_loss, or a center whose width disagrees with
                # the head) and are nan. nan = this epoch was not evaluated. It
                # exists because nan alone cannot tell a SKIPPED epoch from a
                # DEGRADED one, and a reader of training_log.csv has only the CSV.
                "dino_teacher_entropy_is_centered",
                "dino_collapse_flag",
            ]
        )

    # -- feature extraction ------------------------------------------------

    def _build_feature_model(self) -> keras.Model:
        """Expose the student's BACKBONE CLS feature, not the projection head output.

        Interface contract:
            Parameters: none (reads ``self.model``).
            Returns: a `keras.Model` mapping one image batch to ``(batch, embed_dim)``.
            Failure mode: ``ValueError`` when the attached model is not a
                `DINOTrainingModel`, or its student has no projection head.

        The tensor is ``student.head.input`` -- the post-final-norm CLS token that
        `DINOv1._build_model` feeds into `DINOHead`. Do NOT "simplify" this to
        ``student.output``: that is the ``dino_out_dim``-wide projection-head output,
        which is a training-time device the DINO protocol explicitly does not evaluate.
        Its width is pinned by a test against ``student.embed_dim``.
        """
        # DECISION plan-2026-08-01T105809-dc0c402e/D-030
        # The output is `head.input`, NOT `student.output`. Do NOT "simplify" this to
        # `keras.Model(student.inputs[0], student.output)` or to calling `student(x)`
        # directly -- both give the PROJECTION HEAD's `dino_out_dim`-wide logits, which
        # DINO's k-NN protocol explicitly does not evaluate (the head is a training-time
        # device discarded at transfer). The substitution is SILENT: it changes no shape
        # the callback checks, raises nothing, and still produces a plausible accuracy.
        # MEASURED at the smoke scale: backbone width 192, head width 32.
        # RED-proven -- swapping to `head.output` fails two tests in
        # tests/test_train/test_common_knn_eval.py::TestBackboneFeatures.
        model = self.model
        student = getattr(model, "student", None)
        if student is None:
            raise ValueError(
                f"{type(self).__name__} needs a DINOTrainingModel (an object with a "
                f"`student` sub-model) but was attached to {type(model).__name__}, "
                f"which has no `student` attribute."
            )
        head = getattr(student, "head", None)
        if head is None:
            raise ValueError(
                "the student has no projection head, so there is no backbone/head "
                "boundary to read the CLS feature from. Build it with "
                "include_projection_head=True."
            )
        return keras.Model(inputs=student.inputs[0], outputs=head.input)

    def _compiled_calls(self) -> Tuple[Any, Optional[Any]]:
        """Return ``(feature_fn, teacher_fn)``, the two networks as ``tf.function`` s, built once.

        Interface contract:
            Parameters: none (reads ``self._feature_model`` and ``self.model``).
            Returns: two callables mapping an image batch to numpy-convertible
                tensors; ``teacher_fn`` is ``None`` when the model exposes no ``teacher``.
            Failure mode: none of its own; a model whose input shape is not
                ``(None, H, W, C)`` fails when the signature is built.

        The signature is ``(None, *student.input_shape[1:])``, so the functions trace
        ONCE whatever the batch size (the last batch of a dataset is shorter). Both
        read their weights by reference: they see every update of the run, nothing is
        frozen at the first call.
        """
        if self._feature_fn is None:
            import tensorflow as tf  # a graph is the point; keras has no per-call compile

            feature_model = self._feature_model
            teacher = getattr(self.model, "teacher", None)
            spec = [tf.TensorSpec(
                [None, *feature_model.inputs[0].shape[1:]], feature_model.inputs[0].dtype)]

            @tf.function(input_signature=spec)
            def feature_fn(images):
                return feature_model(images, training=False)

            @tf.function(input_signature=spec)
            def teacher_fn(images):
                return teacher(images, training=False)

            self._feature_fn = feature_fn
            self._teacher_fn = None if teacher is None else teacher_fn
        return self._feature_fn, self._teacher_fn

    def _extract(
            self,
            dataset: Iterable[Any],
            n_batches: int,
            *,
            with_teacher: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Run the frozen networks over ``n_batches`` and return numpy arrays.

        Interface contract:
            Parameters:
                dataset: Batched ``(image, label)`` iterable.
                n_batches: How many batches to consume.
                with_teacher: ``False`` skips the teacher forward (``teacher_logits``
                    is then ``None``). Only :meth:`_evaluate_once` passes it, and
                    only under ``compiled``, for the bank batches.
            Returns:
                ``(features, labels, teacher_logits)`` -- ``teacher_logits`` is
                ``None`` when the model exposes no ``teacher``.
            Failure mode:
                ``ValueError`` if the dataset yielded nothing.

        Everything runs with ``training=False``: this is a frozen-feature probe, so
        dropout / stochastic depth must be off or the features are not the ones the
        checkpoint would produce at transfer time.
        """
        if self._feature_model is None:
            self._feature_model = self._build_feature_model()

        teacher = getattr(self.model, "teacher", None)
        if self.compiled:
            # DECISION plan-2026-11-26T224507-e3381378/D-034
            # Opt-in and OFF by default: the legacy trainer, the older guards of this file
            # and every earlier run read the eager branch, call for call. Do NOT
            # make `compiled` the default or delete the eager branch "because the
            # compiled one is faster": a graph reorders float32 sums (feature_mean_cos
            # moved in the 8th digit, P3), so a number from one branch is compared with
            # a number from the other only within that band, never bit for bit. Do NOT
            # compile only the student: the teacher forward on the QUERY batches is the
            # other half of the probe's cost (c1 in P3: 2.5x, c: 3.4x). The teacher
            # forward on the BANK batches is skipped, not compiled: `_evaluate_once`
            # discards it (P3 variant b: every key bitwise equal to the legacy probe).
            feature_fn, teacher_fn = self._compiled_calls()
        else:
            def feature_fn(images):
                return self._feature_model(images, training=False)

            teacher_fn = None if teacher is None else (
                lambda images: teacher(images, training=False))
        if not with_teacher:
            teacher_fn = None

        features, labels, teacher_logits = [], [], []
        for index, batch in enumerate(dataset):
            if index >= n_batches:
                break
            images, batch_labels = batch[0], batch[1]
            features.append(np.asarray(feature_fn(images)))
            labels.append(np.asarray(batch_labels).reshape(-1))
            if teacher_fn is not None:
                teacher_logits.append(np.asarray(teacher_fn(images)))

        if not features:
            raise ValueError(
                f"{type(self).__name__} consumed 0 batches from its dataset; it "
                f"cannot evaluate anything."
            )

        return (
            np.concatenate(features, axis=0),
            np.concatenate(labels, axis=0),
            np.concatenate(teacher_logits, axis=0) if teacher_logits else None,
        )

    def _teacher_probabilities(
            self,
            teacher_logits: Optional[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], float]:
        """Center and sharpen the teacher logits the way `DINOLoss` does.

        Interface contract:
            Parameters:
                teacher_logits: ``(n, out_dim)`` raw teacher outputs, or ``None``.
            Returns:
                ``(probabilities, is_centered)``. ``probabilities`` is ``(n,
                out_dim)`` softmax rows, or ``None`` when the documented quantity
                could not be computed. ``is_centered`` is the value written to
                ``dino_teacher_entropy_is_centered``: ``1.0`` when the rows ARE
                ``softmax((logits - center) / teacher_temp)``, ``0.0`` when a
                ``dino_loss`` was given but its center could not be used, and
                ``nan`` when there were no teacher logits at all.
            Failure mode: never raises. A center whose width disagrees with the
                logits yields ``(None, 0.0)`` plus a WARNING -- the entropy is NOT
                computed from raw logits and silently reported as the centered one.

        DECISION plan-2026-08-01T105809-dc0c402e/D-039
        Do NOT restore the old ``if center.shape[0] == logits.shape[1]: logits =
        logits - center`` with no else-branch. That fell through to an UNCENTERED
        softmax and wrote it into ``dino_teacher_entropy`` under the same column
        name, with nothing marking the switch. MEASURED at HEAD on 64 rows of
        width 8 against a loss of ``out_dim=16``: the fallback's output is
        BIT-IDENTICAL to a fully uncentered softmax, the per-row probabilities
        differ from the centered ones by up to 1.0, and the normalized entropy
        reads 0.966176 instead of 0.844065 -- i.e. the substitution moves the
        Pre-Mortem 3 diagnostic 0.122 AWAY from its STOP threshold, so the failure
        direction is a FALSE NEGATIVE. Emitting ``nan`` plus a distinct column is
        the point: a diagnostic that must never take a run down must also never
        report a different quantity under the documented one. See decisions.md
        D-039.

        Without ``dino_loss`` this is a plain ``softmax(logits)``, whose entropy says
        nothing about the distribution the student is actually trained against; that
        case is reported as ``is_centered = 0.0`` too.
        """
        if teacher_logits is None:
            return None, float("nan")

        logits = np.asarray(teacher_logits, dtype=np.float64)

        if self.dino_loss is None:
            self._warn_once(
                "KNNEvalCallback was constructed without dino_loss, so the "
                "teacher distribution cannot be centered or sharpened the way "
                "DINOLoss does it. dino_teacher_entropy is reported as nan and "
                "dino_teacher_entropy_is_centered as 0.0 rather than reporting a "
                "plain softmax(logits) under the documented name."
            )
            return None, 0.0

        center = np.asarray(
            keras.ops.convert_to_numpy(self.dino_loss.center),
            dtype=np.float64,
        ).reshape(-1)
        if center.shape[0] != logits.shape[1]:
            self._warn_once(
                f"KNNEvalCallback: the DINOLoss center is {center.shape[0]} wide "
                f"but the teacher head emits {logits.shape[1]} -- the loss's "
                f"out_dim disagrees with the model. The centered+sharpened teacher "
                f"distribution CANNOT be reconstructed, so dino_teacher_entropy "
                f"and dino_teacher_entropy_norm are reported as nan and "
                f"dino_teacher_entropy_is_centered as 0.0. They are NOT an "
                f"uncentered softmax reported under the centered name."
            )
            return None, 0.0

        logits = logits - center[None, :]
        temperature = max(float(self.dino_loss.teacher_temp), 1e-12)
        logits = logits / temperature
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exponentiated = np.exp(logits)
        probabilities = exponentiated / np.sum(exponentiated, axis=1, keepdims=True)
        return probabilities, 1.0

    def _warn_once(self, message: str) -> None:
        """Log ``message`` at WARNING the first time it is seen.

        Interface contract:
            Parameters: ``message`` -- the full warning text, used as its own key.
            Returns: ``None``.
            Failure mode: none.

        Once-per-message, not once-per-epoch: the condition is a static
        configuration mismatch, so repeating it every evaluation would bury the
        `COLLAPSE DIAGNOSTIC FIRED` line this module exists to surface.
        """
        if message in self._warned:
            return
        self._warned.add(message)
        logger.warning(message)

    # -- one evaluation, shared by both hooks -------------------------------

    def _evaluate_once(
            self,
            query_dataset: Optional[Iterable[Any]] = None,
            query_batches: Optional[int] = None,
    ) -> Tuple[Dict[str, float], str]:
        """Run the whole probe once and return its numbers plus a bank fingerprint.

        Interface contract:
            Parameters: ``query_dataset`` / ``query_batches`` -- score a DIFFERENT query
                set against the same bank (default: the callback's own queries). Reads
                ``self.model`` and the datasets.
            Returns:
                ``(metrics, bank_fingerprint)``. ``metrics`` carries a value for
                EVERY key in :attr:`log_keys`, in that order. ``bank_fingerprint``
                is a sha1 over the extracted bank features and labels -- two
                extractions that drew the same samples through the same frozen
                network share it.
            Failure mode:
                ``ValueError`` from :meth:`_build_feature_model` (not a
                `DINOTrainingModel`, or a student with no head), from
                :meth:`_extract` (a dataset that yielded nothing), or from
                :func:`knn_top1_accuracy` (the overlap guard).

        This exists so :meth:`on_epoch_end` and :meth:`on_train_begin` score the
        SAME quantity by construction rather than by two bodies kept in lockstep.
        It is a factoring of the one body that already existed, not a new layer:
        both callers are concrete and shipped.

        The fingerprint is returned rather than logged because the ONLY consumer
        that needs it is the zero-step control's ``repeats_are_independent`` field,
        which must MEASURE whether repeats redrew instead of asserting it in prose.
        """
        # The keyword is passed ONLY when compiled: the default call is `_extract(dataset, n_batches)`, as it always was
        # (a test patches `_extract` with that signature, and so may a subclass).
        bank_features, bank_labels, _ = self._extract(
            self.bank_dataset, self.bank_batches,
            **({"with_teacher": False} if self.compiled else {}))
        query_features, query_labels, teacher_logits = self._extract(
            self.query_dataset if query_dataset is None else query_dataset,
            self.query_batches if query_batches is None else query_batches)

        metrics: Dict[str, float] = {}
        for k in self.ks:
            metrics[f"dino_knn_top1_k{k}"] = knn_top1_accuracy(
                bank_features,
                bank_labels,
                query_features,
                query_labels,
                k=k,
                temperature=self.temperature,
                num_classes=self.num_classes,
            )

        probabilities, is_centered = self._teacher_probabilities(teacher_logits)
        diagnostics = collapse_metrics(query_features, probabilities)
        metrics["dino_feat_mean_cos"] = diagnostics["mean_pairwise_cosine"]
        metrics["dino_teacher_entropy"] = diagnostics["teacher_entropy"]
        metrics["dino_teacher_entropy_norm"] = (
            diagnostics["teacher_entropy_normalized"])
        metrics["dino_teacher_entropy_is_centered"] = is_centered
        metrics["dino_collapse_flag"] = diagnostics["collapse_flag"]

        digest = hashlib.sha1()
        digest.update(np.ascontiguousarray(bank_features, dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(bank_labels, dtype=np.int64).tobytes())
        return metrics, digest.hexdigest()

    def evaluate_split(
            self,
            query_dataset: Iterable[Any],
            query_batches: int,
    ) -> Dict[str, float]:
        """Score the model's CURRENT weights on another labelled query set, once.

        Interface contract:
            Parameters:
                query_dataset: Batched ``(image, label)`` iterable, disjoint from the bank
                    (the numerical overlap guard of :func:`knn_top1_accuracy` still runs).
                query_batches: Batches to consume from it.
            Returns:
                The same metrics dict an epoch writes (every key of :attr:`log_keys`).
            Failure mode:
                Whatever :meth:`_evaluate_once` raises; the callback must have been
                attached to a model by ``fit`` first.

        This is how the trainer scores the TEST split exactly once after training, with the
        bank and the probe settings of the per-epoch selection probe. Nothing is written
        into any ``logs`` dict.
        """
        if query_batches <= 0:
            raise ValueError(f"query_batches must be positive, got {query_batches}")
        metrics, _fingerprint = self._evaluate_once(query_dataset, int(query_batches))
        return metrics

    # -- the Keras hooks ---------------------------------------------------

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Write the ZERO-OPTIMIZER-STEP random-init control, before any update.

        Interface contract:
            Parameters: ``logs`` -- Keras's dict, DELIBERATELY unused (see below).
            Returns: ``None``. The result goes to :attr:`control_json_path`.
            Failure mode: whatever :meth:`_evaluate_once` raises -- in particular a
                model that is not a `DINOTrainingModel`. This callback NEVER
                self-disables; a control that quietly stops being produced is how
                the missing-baseline failure happened in the first place.

        Skipped entirely when ``control_json_path`` is ``None`` or
        ``random_init_repeats`` is ``0`` -- no extraction, no file, no cost.

        DECISION plan-2026-08-01T195746-12a1f2db/D-004
        The numbers go to a JSON file and NOT into ``logs``. Do NOT "simplify" this
        by writing the control into ``logs`` and expecting it in
        ``training_log.csv``: `CSVLogger` appends a row per ``on_epoch_end`` ONLY,
        so an ``on_train_begin`` key reaches no row -- and worse, mutating ``logs``
        here risks disturbing the epoch-0 fieldname freeze that I-4 / D-029 depend
        on. A sibling file next to ``config.json`` also keeps the control's
        provenance (it is not an epoch) visible to a reader who has only the run
        directory. See decisions.md D-004.
        """
        if self.control_json_path is None or self.random_init_repeats <= 0:
            return

        values: Dict[str, List[float]] = {key: [] for key in self.log_keys}
        fingerprints: List[str] = []
        for repeat in range(self.random_init_repeats):
            metrics, fingerprint = self._evaluate_once()
            fingerprints.append(fingerprint)
            for key in self.log_keys:
                values[key].append(float(metrics[key]))
            summary = " ".join(f"{key}={metrics[key]:.4f}" for key in self.log_keys)
            logger.info(
                f"zero-step control repeat {repeat + 1}/{self.random_init_repeats}: "
                f"{summary}"
            )

        # DECISION plan-2026-08-01T195746-12a1f2db/D-005
        # Independence is MEASURED from the bank fingerprints, never assumed. The
        # trainer `.take(n).cache()`s both probe datasets on purpose, so repeats
        # replay the cache and come back bit-identical -- a range of exactly 0.0.
        # Do NOT "fix" that by dropping the `.cache()` (it is what keeps the probe
        # comparable ACROSS epochs, D-029's sibling property) and do NOT report the
        # 0.0 range as evidence that the probe is noise-free: it says the
        # instrument is deterministic at a fixed seed, which is a strictly weaker
        # claim. See decisions.md D-005.
        independent = len(set(fingerprints)) == len(fingerprints)

        payload: Dict[str, Any] = {
            "note": (
                "ZERO-OPTIMIZER-STEP control: every number here was measured in "
                "KNNEvalCallback.on_train_begin, BEFORE fit() performed a single "
                "update, on the randomly-initialized network. It is the baseline "
                "any dino_knn_top1_* delta from training_log.csv must be read "
                "against -- NOT the 0.10 chance line, and NOT the epoch-0 CSV row "
                "(which is post-one-epoch)."
            ),
            "random_init_repeats": self.random_init_repeats,
            "repeats_are_independent": independent,
            "repeats_independence_evidence": (
                f"{len(set(fingerprints))} distinct bank fingerprint(s) across "
                f"{len(fingerprints)} repeat(s); identical fingerprints mean the "
                f"repeats re-scored the SAME samples (the trainer caches both probe "
                f"datasets), so the reported range is 0.0 by construction rather "
                f"than a measurement of probe noise."
            ),
            "bank_fingerprints": fingerprints,
            "ks": list(self.ks),
            "knn_bank_batches": self.bank_batches,
            "knn_query_batches": self.query_batches,
            "knn_temperature": self.temperature,
            # The callback is not given the run's seed; it is recorded in
            # `config.json` beside this file rather than duplicated (and risking
            # disagreement) here.
            "seed": None,
            "seed_source": "config.json in this same run directory",
            "metrics": {
                key: {
                    "values": values[key],
                    "min": float(min(values[key])),
                    "max": float(max(values[key])),
                    "mean": float(sum(values[key]) / len(values[key])),
                    "range": float(max(values[key]) - min(values[key])),
                }
                for key in self.log_keys
            },
        }

        self.control_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.control_json_path, "w") as handle:
            json.dump(payload, handle, indent=2)
        logger.info(
            f"zero-step random-init control written to {self.control_json_path}")

    def on_epoch_end(
            self,
            epoch: int,
            logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Write every key into ``logs``; evaluate on epoch 0 and every N-th epoch."""
        if logs is None:
            # Keras always passes a dict; a None would mean the numbers go nowhere,
            # which is worse than a loud failure in a diagnostic.
            raise ValueError(
                f"{type(self).__name__}.on_epoch_end was called with logs=None; its "
                f"metrics would be discarded."
            )

        # DECISION plan-2026-08-01T105809-dc0c402e/D-029
        # Every key, EVERY epoch -- including epochs this callback does not evaluate.
        # Do NOT move this block below the `every_n_epochs` early-return "so skipped
        # epochs write nothing": `CSVLogger` freezes its fieldnames from
        # `sorted(logs.keys())` on the FIRST epoch it sees, so a key first written on
        # epoch 1 never appears in the CSV at all. MEASURED on keras 3.8.0: header
        # ['epoch', 'loss', 'val_loss'] for all three epochs. `nan` marks a skipped
        # evaluation honestly; carrying the previous epoch's value forward would be
        # worse, since a stale number is indistinguishable from a fresh one.
        for key in self.log_keys:
            logs.setdefault(key, float("nan"))

        if epoch != 0 and epoch % self.every_n_epochs != 0:
            return

        metrics, _fingerprint = self._evaluate_once()
        for key in self.log_keys:
            logs[key] = metrics[key]

        summary = " ".join(f"{key}={logs[key]:.4f}" for key in self.log_keys)
        if metrics["dino_collapse_flag"] > 0.0:
            logger.warning(
                f"COLLAPSE DIAGNOSTIC FIRED at epoch {epoch}: {summary}. A decreasing "
                f"loss does NOT rule this out -- the collapsed solution is a real "
                f"minimum of the cross-view objective. Report it as the run's outcome; "
                f"do not widen the thresholds "
                f"(cosine > {COLLAPSE_COSINE_THRESHOLD}, normalized entropy < "
                f"{COLLAPSE_ENTROPY_FRACTION})."
            )
        else:
            logger.info(f"k-NN eval at epoch {epoch}: {summary}")


# ---------------------------------------------------------------------
