"""
Utility Functions for Model Analyzer

Common utility functions used throughout the analyzer module, including
robust data sampling and metric extraction.
"""

import re
import keras
import itertools
import numpy as np
import matplotlib.colors as mcolors
from typing import List, Optional, Dict, Tuple, Any, Iterator

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.analyzer.data_types import DataInput
from dl_techniques.analyzer.constants import LOSS_PATTERNS, VAL_LOSS_PATTERNS

# ---------------------------------------------------------------------

OUTPUT_ACTIVATION_SOFTMAX: str = 'softmax'
OUTPUT_ACTIVATION_SIGMOID: str = 'sigmoid'
OUTPUT_ACTIVATION_LOGITS: str = 'logits'
# Slack on the [0, 1] membership test and on the "rows sum to 1" test. Both are
# read only by `classify_output_activation`.
PROBABILITY_RANGE_TOLERANCE: float = 1e-5
PROBABILITY_SUM_TOLERANCE: float = 1e-3


#: Machine epsilon of the 16-bit floats a mixed-precision policy makes a model emit. The
#: numpy name of the dtype is the key because ``bfloat16`` is not a numpy-native dtype.
REDUCED_PRECISION_EPSILON: Dict[str, float] = {'float16': 2.0 ** -10, 'bfloat16': 2.0 ** -7}
#: A row of a 16-bit softmax sums to 1 within a few epsilons (each of the C terms is rounded,
#: and the layer's own exp/sum ran in 16 bits); measured in the step 14.3 test at C = 3..150.
REDUCED_PRECISION_SUM_EPSILONS: float = 4.0


def reduced_precision_epsilon(dtype: Any) -> Optional[float]:
    """The machine epsilon of a 16-bit float dtype, or ``None`` for any other dtype.

    Args:
        dtype: A numpy dtype or anything ``np.dtype`` accepts (``bfloat16`` arrays carry the
            ``ml_dtypes`` dtype, whose ``name`` is ``'bfloat16'``).

    Returns:
        ``2**-10`` for ``float16``, ``2**-7`` for ``bfloat16``, ``None`` otherwise.
    """
    return REDUCED_PRECISION_EPSILON.get(getattr(np.dtype(dtype), 'name', None))


def to_full_precision(array: np.ndarray) -> np.ndarray:
    """``float32`` copy of a 16-bit float array; every other array is returned as it is.

    Args:
        array: Model output.

    Returns:
        The same object for a ``float32``/``float64``/integer array (so a full-precision
        model's numbers are untouched), a ``float32`` array for ``float16``/``bfloat16``.
    """
    array = np.asarray(array)
    return array.astype(np.float32) if reduced_precision_epsilon(array.dtype) is not None else array


# DECISION plan-2026-10-31T180033-2faf890a/D-027
# The activation of a per-pixel model is decided ONCE, from statistics folded in over EVERY
# batch, and applied to the kept pixels afterwards. Do NOT decide it from the first batch (the
# step-12 form): a logits model whose first 16 images scored inside [0, 1] was never softmaxed
# and reported Brier 13.2, an impossible value, with no error. Do NOT decide it per batch either
# (batches would be softmaxed differently inside one cache). The 16-bit tolerance is the other
# half: a float16/bfloat16 softmax does not sum to 1 within 1e-3, and "does not sum to 1" is how a
# multi-label head is recognised, so a softmax was read as sigmoids and calibration failed with a
# false "multi-label" message at 21 or more classes.
class OutputStatistics:
    """What is needed to tell softmax, sigmoid and logits apart, summed over any number of batches.

    ``classify_output_activation`` decides from the minimum, the maximum and whether EVERY row
    sums to 1, so those three facts can be collected batch by batch and decided once at the end
    with exactly the answer one call on the concatenated array would give. The per-pixel path
    needs this: it cannot hold every batch, and deciding from the first batch alone calls a
    logits model "softmax" whenever that batch happens to score inside ``[0, 1]`` (measured:
    Brier 13.2, an impossible value, with no error).

    A 16-bit input (``float16``/``bfloat16``, what a mixed-precision policy emits) is read in
    ``float32`` and its row-sum test gets a tolerance of a few epsilons of that dtype, since a
    16-bit softmax does not sum to 1 within the ``float32`` tolerance of ``1e-3``.
    """

    def __init__(self) -> None:
        self._low = float('inf')
        self._high = float('-inf')
        self._rows_sum_to_one = True
        self._rank_ok = True
        #: ``True`` once any batch folded in was ``float16``/``bfloat16``.
        self.reduced_precision = False
        #: ``True`` once any data has been folded in.
        self._has_data = False
        #: ``True`` if all values seen so far are finite (no NaN/Inf).
        self._all_finite = True

    def update(self, predictions: np.ndarray) -> None:
        """Fold one batch of raw model output into the statistics.

        Args:
            predictions: Raw output of a batch, class axis last. Must not be empty.
        """
        values = np.asarray(predictions)
        if values.size == 0:
            return
        # Widen a 16-bit input to float32 BEFORE any reduction. This is load-bearing and
        # not just a convenience: `values.sum(axis=-1)` on a `bfloat16` array accumulates
        # in 7-bit mantissa precision, so a softmax's row sum drifts far enough to fail
        # even the widened tolerance and the head is misread as a multi-label SIGMOID. It
        # must therefore happen ahead of the row-sum test, not inside it.
        epsilon = reduced_precision_epsilon(values.dtype)
        if epsilon is not None:
            self.reduced_precision = True
            values = values.astype(np.float32)
        self._has_data = True
        finite_mask = np.isfinite(values)
        if not np.all(finite_mask):
            self._all_finite = False
            # Fold the finite values so the reason string still reports a real range, but
            # `classify` will refuse to name an activation either way.
            if np.any(finite_mask):
                finite_values = values[finite_mask]
                self._low = min(self._low, float(np.min(finite_values)))
                self._high = max(self._high, float(np.max(finite_values)))
        else:
            self._low = min(self._low, float(np.min(values)))
            self._high = max(self._high, float(np.max(values)))
        if values.ndim < 2:
            self._rank_ok = False
        elif self._rows_sum_to_one:
            tolerance = PROBABILITY_SUM_TOLERANCE
            if epsilon is not None:
                tolerance = max(tolerance, REDUCED_PRECISION_SUM_EPSILONS * epsilon)
            self._rows_sum_to_one = bool(np.allclose(values.sum(axis=-1), 1.0, atol=tolerance))

    def classify(self) -> Tuple[str, str]:
        """The decision for everything folded in so far.

        Returns:
            ``(activation, reason)`` as :func:`classify_output_activation` returns.
        """
        if not self._has_data:
            return (OUTPUT_ACTIVATION_LOGITS, "no data folded in")
        if not self._all_finite:
            return (OUTPUT_ACTIVATION_LOGITS, "non-finite values (NaN/Inf) detected in output")
        low, high = self._low, self._high
        in_unit_range = low >= 0.0 and high <= 1.0 + PROBABILITY_RANGE_TOLERANCE
        if self._rank_ok and in_unit_range and self._rows_sum_to_one:
            return OUTPUT_ACTIVATION_SOFTMAX, "rows are non-negative and sum to 1"
        if in_unit_range:
            return (OUTPUT_ACTIVATION_SIGMOID,
                    f"values lie in [{low:.4g}, {high:.4g}] but rows do not sum to 1")
        return (OUTPUT_ACTIVATION_LOGITS,
                f"values lie outside [0, 1] ([{low:.4g}, {high:.4g}])")


def classify_output_activation(predictions: np.ndarray) -> Tuple[str, str]:
    """Decide what a model's final layer emits, from a sample of its output.

    The single home of this decision: ``ModelAnalyzer._infer_output_activation``
    (calibration) and the Fisher analyzer (which must know whether a log-probability
    comes from ``log_softmax`` of logits, ``log`` of probabilities or a Bernoulli
    likelihood) both call it, so the two can never disagree about a model.

    DECISION plan-2026-09-01T225724-e79ad4bd/D-032
    A SIGMOID multi-label head emits values in [0, 1] whose rows do NOT sum to
    1. The former test was `np.any(predictions < 0) or not
    np.allclose(row_sums, 1.0)`, which called that logits and softmaxed
    already-normalized probabilities - MEASURED max absolute error 0.47886595
    on a 3-class head, after which ECE and Brier are meaningless. Do NOT
    collapse the three cases back to a boolean: "not a softmax distribution"
    is not the same claim as "unbounded real numbers".
    See decisions.md D-032.

    Args:
        predictions: The model's raw output array.

    Returns:
        ``(activation, reason)`` where ``activation`` is one of ``'softmax'``,
        ``'sigmoid'`` or ``'logits'`` and ``reason`` is a human-readable
        justification for the log line.
    """
    statistics = OutputStatistics()
    statistics.update(predictions)
    return statistics.classify()


def make_rng(random_state: Optional[int] = None) -> np.random.Generator:
    """Build the analyzer's random generator.

    Single source of truth for how ``AnalysisConfig.random_state`` becomes a
    generator, so no call site reaches for the global ``np.random.*`` state.

    Args:
        random_state: Seed, or ``None`` for a nondeterministic generator.

    Returns:
        A ``numpy.random.Generator``. ``None`` yields an unseeded one, which is the
        historical (unreproducible) behaviour and remains the default.
    """
    return np.random.default_rng(random_state)


class DataSampler:
    """
    Helper class to handle robust data sampling from various input formats.

    Supports:
    - NumPy arrays
    - Dictionaries of NumPy arrays (for multi-input models)
    - TensorFlow Datasets (if available)
    - Python Iterators/Generators
    """

    @staticmethod
    def sample(
            data: DataInput,
            n_samples: int,
            rng: Optional[np.random.Generator] = None,
            batched: Optional[bool] = None,
    ) -> DataInput:
        """
        Sample a subset of data from the input, handling various formats.

        Args:
            data: The DataInput object containing x_data and y_data.
            n_samples: The desired number of samples.
            rng: Generator used for the subsampling draw. ``None`` builds an
                unseeded one, so the draw is not reproducible - pass
                ``make_rng(config.random_state)`` to make the whole analysis
                reproducible.
            batched: Only meaningful for a ``tf.data.Dataset``; see
                :meth:`_sample_tf_dataset`. ``None`` infers it from the element spec and
                raises when that is ambiguous.

        Returns:
            A new DataInput object containing the sampled data as NumPy arrays.

        Raises:
            ValueError: If input data formats are inconsistent or unsupported.
        """
        # DECISION plan-2026-09-01T225724-e79ad4bd/D-031
        # `DataSampler` is the single sampling chokepoint on the analysis default
        # path (`model_analyzer.py:451`). Do NOT reintroduce a bare
        # `np.random.choice` below: the draw selects WHICH samples every downstream
        # calibration and confidence number is computed from, so an unseeded draw
        # made the entire analysis unreproducible run to run.
        # See decisions.md D-031.
        if rng is None:
            rng = make_rng()

        x_data = data.x_data
        y_data = data.y_data

        # 1. Handle TensorFlow Datasets
        try:
            import tensorflow as tf
            if isinstance(x_data, (tf.data.Dataset, tf.distribute.DistributedDataset)):
                return DataSampler._sample_tf_dataset(x_data, n_samples, batched=batched)
        except ImportError:
            pass

        # 2. Handle Dictionaries (Multi-input models)
        if isinstance(x_data, dict):
            return DataSampler._sample_dict_inputs(x_data, y_data, n_samples, rng)

        # 3. Handle Standard NumPy Arrays / Lists
        if hasattr(x_data, '__len__') and hasattr(x_data, '__getitem__'):
            return DataSampler._sample_array_inputs(x_data, y_data, n_samples, rng)

        # 4. Handle Generic Iterators
        if isinstance(x_data, Iterator):
            return DataSampler._sample_iterator(x_data, y_data, n_samples)

        # Fallback
        logger.warning("Unknown data type in DataSampler. Returning original data.")
        return data

    @staticmethod
    def _sample_array_inputs(
            x: Any, y: Any, n_samples: int,
            rng: np.random.Generator,
    ) -> DataInput:
        """
        Sample from indexable array-like inputs (NumPy, Lists).

        Args:
            x: Input features (array-like).
            y: Target labels (array-like).
            n_samples: Number of samples to select.
            rng: Generator for the without-replacement draw.

        Returns:
            DataInput with sampled subsets.
        """
        total_samples = len(x)

        if total_samples <= n_samples:
            return DataInput(x_data=np.array(x),
                             y_data=None if y is None else np.array(y))

        indices = rng.choice(total_samples, n_samples, replace=False)

        return DataInput(x_data=DataSampler._take(x, indices),
                         y_data=DataSampler._take(y, indices))

    @staticmethod
    def _take(values: Any, indices: np.ndarray) -> Optional[np.ndarray]:
        """Select ``indices`` from an indexable, keeping ``None`` as ``None``.

        Args:
            values: A numpy array, a list-like, or ``None`` (no labels were supplied).
            indices: The rows to keep.

        Returns:
            The selected rows as an ndarray, or ``None`` when ``values`` is ``None``.
        """
        if values is None:
            return None
        if isinstance(values, np.ndarray):
            return values[indices]
        return np.array([values[i] for i in indices])

    @staticmethod
    def _sample_dict_inputs(
            x: Dict[str, Any], y: Any, n_samples: int,
            rng: np.random.Generator,
    ) -> DataInput:
        """
        Sample from dictionary inputs (common in multi-input Keras models).

        Args:
            x: Dictionary of input features.
            y: Target labels.
            n_samples: Number of samples to select.
            rng: Generator for the without-replacement draw.

        Returns:
            DataInput with sampled subsets.
        """
        if not x:
            raise ValueError(
                "x_data is an empty dictionary: there is no input to sample from")

        # Get length from the first key
        first_key = next(iter(x))
        total_samples = len(x[first_key])

        if total_samples <= n_samples:
            # Convert all values to numpy arrays if they aren't already
            x_out = {k: np.array(v) for k, v in x.items()}
            return DataInput(x_data=x_out,
                             y_data=None if y is None else np.array(y))

        indices = rng.choice(total_samples, n_samples, replace=False)

        x_sampled = {key: DataSampler._take(val, indices) for key, val in x.items()}
        return DataInput(x_data=x_sampled, y_data=DataSampler._take(y, indices))

    @staticmethod
    def _stack(items: List[Any]) -> Any:
        """Stack a list of per-sample inputs; a dict of inputs is stacked key by key.

        Args:
            items: One entry per sample: an array-like, or a dict of array-likes.

        Returns:
            An ndarray, or a dict of ndarrays (``np.array`` of dicts is an object array
            that no model can consume).
        """
        if items and isinstance(items[0], dict):
            return {key: np.array([item[key] for item in items]) for key in items[0]}
        return np.array(items)

    @staticmethod
    def _sample_tf_dataset(dataset: Any, n_samples: int,
                           batched: Optional[bool] = None) -> DataInput:
        """
        Sample from a TensorFlow Dataset.

        Assumes the dataset yields (x, y) tuples or just x.
        Note: This ignores the original `y_data` in DataInput if the dataset provides labels.

        Args:
            dataset: The tf.data.Dataset.
            n_samples: Number of samples to take.
            batched: Whether ``dataset`` carries a batch axis that must be removed before
                the rows are stacked. ``None`` (the default) infers it, which is decisive
                only when the element spec holds a rank-0 component (proof of *unbatched*)
                or an unknown leading dimension (proof of *batched*). When neither holds
                the extent is ambiguous — a leading 4 may be four samples or an image of
                height 4 — and this raises rather than calling ``unbatch()`` on the wrong
                axis. Pass ``True``/``False`` to state it explicitly.

        Returns:
            DataInput with numpy arrays extracted from the dataset.

        Raises:
            ValueError: If the dataset yields no labels, or if ``batched`` is ``None`` and
                the element spec cannot settle whether the dataset is batched.
        """
        logger.info(f"Sampling {n_samples} from TensorFlow Dataset...")

        # DECISION plan-2026-12-03-analyzer-audit/data-sampler
        # The dataset is read in ITERATION ORDER (the first `n_samples` rows), not drawn
        # at random: a uniform draw from a stream needs the whole stream, which for a
        # dataset that does not fit in memory is the cost this branch exists to avoid. The
        # contract is therefore "batched, and already in the order you want sampled";
        # shuffle upstream for a random subset.
        #
        # Whether to call `unbatch()` is decided from the ELEMENT SPEC, and only two
        # signals in it are actually decisive:
        #
        #   * a RANK-0 component proves the dataset is unbatched — batching prepends an
        #     axis, so a batched dataset can never hold a scalar. This is the case the old
        #     `all(len(spec.shape) == 0 ...)` test missed: it required EVERY component to be
        #     scalar, so an ordinary `(image, scalar_label)` dataset took the `unbatch()`
        #     path and TF raised "Cannot unbatch an input with scalar components".
        #   * a `None` leading dimension proves it IS batched, since a per-sample tensor
        #     never has an unknown extent.
        #
        # Anything else is AMBIGUOUS and cannot be resolved by inspection: a leading extent
        # of 4 may be four samples or an image of height 4. `unbatch()` in that state
        # slices the WRONG axis silently (one-hot labels of shape `(K,)` were unbatch-ed
        # along the class axis), so this raises and asks for `batched=` instead of guessing.
        import tensorflow as tf
        element_specs = tf.nest.flatten(dataset.element_spec)
        if batched is None:
            ranks = [getattr(spec.shape, 'rank', None) for spec in element_specs]
            if any(rank == 0 for rank in ranks):
                batched = False
            elif any(rank is not None and rank > 0 and spec.shape[0] is None
                     for rank, spec in zip(ranks, element_specs)):
                batched = True
            else:
                shapes = [tuple(spec.shape) for spec in element_specs]
                raise ValueError(
                    f"Cannot tell whether this tf.data.Dataset is batched: its element "
                    f"spec {shapes} has no rank-0 component (which would prove it is "
                    f"unbatched) and no unknown leading dimension (which would prove it "
                    f"is batched). Guessing would make `unbatch()` slice the wrong axis. "
                    f"Pass `batched=True` or `batched=False` to `DataSampler.sample`, or "
                    f"call `.batch(...)` on the dataset first so the batch axis is "
                    f"explicit.")
        source = dataset.unbatch() if batched else dataset
        ds_iter = source.take(n_samples).as_numpy_iterator()

        x_list = []
        y_list = []

        for item in ds_iter:
            if isinstance(item, tuple) and len(item) >= 2:
                x_list.append(item[0])
                y_list.append(item[1])
            else:
                # Dataset only yields features
                x_list.append(item)
                # We can't recover y if it's not in the dataset

        x_out = DataSampler._stack(x_list)
        if not y_list:
            raise ValueError(
                "TF Dataset yields only features (no labels). "
                "Labels are required for calibration and confidence analysis. "
                "Provide a dataset that yields (x, y) tuples."
            )
        y_out = np.array(y_list)

        return DataInput(x_data=x_out, y_data=y_out)

    @staticmethod
    def _sample_iterator(x_iter: Iterator, y_iter: Optional[Iterator], n_samples: int) -> DataInput:
        """
        Sample from generic Python iterators.

        Args:
            x_iter: Iterator for features.
            y_iter: Iterator for labels (optional).
            n_samples: Number of samples to take.

        Returns:
            DataInput with numpy arrays.
        """
        x_list = list(itertools.islice(x_iter, n_samples))
        x_out = DataSampler._stack(x_list)

        # `if y_iter:` raised "truth value of an array is ambiguous" for an ndarray of
        # labels passed beside an iterator of inputs.
        if isinstance(y_iter, Iterator):
            y_list = list(itertools.islice(y_iter, n_samples))
            y_out = np.array(y_list)
        elif y_iter is not None and hasattr(y_iter, '__len__') and len(y_iter) >= len(x_list):
            y_out = np.asarray(y_iter)[:len(x_list)]
        else:
            # No labels provided via iterator; return None for y_data (consistent with
            # _sample_array_inputs / _sample_dict_inputs which return y_data=None).
            y_out = None

        return DataInput(x_data=x_out, y_data=y_out)


# ---------------------------------------------------------------------
# Existing Utility Functions
# ---------------------------------------------------------------------

def safe_set_xticklabels(ax, labels, rotation=0, max_labels=10):
    """Safely set x-tick labels with proper handling."""
    try:
        if len(labels) > max_labels:
            step = len(labels) // max_labels
            indices = range(0, len(labels), step)
            ax.set_xticks([i for i in indices])
            ax.set_xticklabels([labels[i] for i in indices], rotation=rotation, ha='right' if rotation > 0 else 'center')
        else:
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=rotation, ha='right' if rotation > 0 else 'center')
    except Exception as e:
        logger.warning(f"Could not set x-tick labels: {e}")


def safe_tight_layout(fig, **kwargs):
    """Safely apply tight_layout with error handling."""
    try:
        fig.tight_layout(**kwargs)
    except Exception as e:
        logger.warning(f"Could not apply tight_layout: {e}")
        try:
            fig.subplots_adjust(hspace=0.3, wspace=0.3)
        except Exception:
            pass


def smooth_curve(values: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply smoothing to a curve using a moving average.

    The returned array ALWAYS has the same length as ``values`` — an even
    ``window_size`` included.

    .. important::
       DECISION plan-2026-10-05-analyzer-audit/F-042: the padding was asymmetric for an
       even window. `np.pad(v, (w//2, w//2))` adds ``w - 1`` elements in total, but a
       `'valid'` convolution of width ``w`` over that padded array emits
       ``len(v) + (w - 1) - w + 1 = len(v)`` samples only when ``w`` is ODD. For even
       ``w`` it emits ``len(v) + 1``: MEASURED ``window=4`` on 20 points returned 21,
       ``window=6`` returned 21, while ``window=5`` and ``window=7`` returned 20. The
       caller plotted the result against ``range(len(train_loss))``, so an even
       `smoothing_window` produced a 21-point curve on a 20-point axis.

       The padding is now computed so the total added is exactly ``w - 1``:
       ``left = (w - 1) // 2``, ``right = w - 1 - left``. For odd ``w`` this reduces to
       the original symmetric ``w//2`` on both sides, so the previously-correct odd case
       is bit-identical.

    .. note::
       The short-input path returns a COPY. It used to return ``values`` itself, so
       `TrainingMetrics.smoothed_curves[model][metric]` aliased the caller's history
       list — mutating one mutated the other, and the "smoothed" series was the raw one
       by reference rather than by accident of plotting.
    """
    values = np.asarray(values)
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if len(values) < window_size:
        return np.array(values, copy=True)

    # Pad the array to handle edges, asymmetrically for even windows so that the
    # 'valid' convolution returns exactly len(values) samples (F-042).
    left = (window_size - 1) // 2
    right = window_size - 1 - left
    padded = np.pad(values, (left, right), mode='edge')

    # Apply moving average
    smoothed = np.convolve(padded, np.ones(window_size) / window_size, mode='valid')

    return smoothed


def find_metric_in_history(history: Dict[str, List[float]], patterns: List[str],
                          exclude_prefixes: Optional[List[str]] = None) -> Optional[List[float]]:
    """
    Robustly find a metric in training history by checking multiple possible names.

    Args:
        history: Training history dictionary.
        patterns: List of possible metric names to check (in order of preference).
        exclude_prefixes: List of prefixes to exclude.

    Returns:
        The metric values if found, None otherwise.
    """
    if exclude_prefixes is None:
        exclude_prefixes = []

    # Pass 1: Try exact matches (most reliable)
    for pattern in patterns:
        if pattern in history:
            if not _is_excluded(pattern, exclude_prefixes):
                return history[pattern]

    # Pass 2: Try word-boundary pattern matching
    # Iterate patterns first to respect priority order.
    for pattern in patterns:
        pattern_components = _split_metric_name(pattern)
        for key in history:
            if _is_excluded(key, exclude_prefixes):
                continue
            key_components = _split_metric_name(key)
            if all(p_comp in key_components for p_comp in pattern_components):
                return history[key]

    # Pass 3: Try fuzzy matching
    # Iterate patterns first to respect priority order.
    for pattern in patterns:
        for key in history:
            if _is_excluded(key, exclude_prefixes):
                continue
            if _fuzzy_metric_match(key, pattern):
                return history[key]

    return None


# DECISION plan-2026-10-05-analyzer-audit/F-064
# The spellings Keras uses for the SAME quantity. Prefixing `validation_data` with a
# `tf.data.Dataset` makes every metric key `validation_*` instead of `val_*` (this is
# documented Keras behaviour, not a hypothesis).
#
# Why it matters: the exclusion test was a bare `key.startswith('val_')`, so
# `validation_loss` was NOT excluded. With `{'training_loss': ..., 'validation_loss': ...}`
# in the history, `find_metric_in_history(history, LOSS_PATTERNS,
# exclude_prefixes=['val_'])` returned the VALIDATION curve where the caller wanted the
# TRAINING one — so `overfitting_index = mean(val_final) - mean(train_final)` compared
# validation against itself and read exactly `0.0` for a model that was overfitting, and
# `final_gap` did the same. A silent, plausible, completely wrong zero.
#
# Do NOT "fix" this by adding `'validation'` to every call site's exclude list: the
# call sites already say `['val_']` and the two spellings are one quantity.
_VALIDATION_PREFIXES = ('val_', 'validation_', 'valid_')


def _is_excluded(key: str, exclude_prefixes: List[str]) -> bool:
    """Whether ``key`` carries one of ``exclude_prefixes``, modulo the val spellings.

    Args:
        key: A metric name from a training history.
        exclude_prefixes: Prefixes to reject. ``'val_'`` also rejects ``validation_*`` and
            ``valid_*`` (F-064).

    Returns:
        ``True`` when the key must be skipped.
    """
    normalized = key
    for spelling in _VALIDATION_PREFIXES[1:]:
        if spelling != 'val_' and normalized.startswith(spelling):
            normalized = 'val_' + normalized[len(spelling):]
            break
    return any(normalized.startswith(prefix) for prefix in exclude_prefixes)


def _split_metric_name(name: str) -> List[str]:
    """Split a metric name into its component parts for robust matching."""
    parts = name.replace('_', ' ').replace('-', ' ').split()
    expanded_parts = []
    for part in parts:
        camel_split = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)', part)
        if camel_split:
            expanded_parts.extend(camel_split)
        else:
            expanded_parts.append(part)
    return [p.lower() for p in expanded_parts if p]


def _fuzzy_metric_match(key: str, pattern: str) -> bool:
    """
    Perform fuzzy matching for common metric name variations.

    Checks if parts of the pattern exist in the key using common abbreviations.
    """
    equivalences = {
        'acc': ['accuracy', 'acc'],
        'accuracy': ['accuracy', 'acc'],
        'val': ['validation', 'val'],
        'validation': ['validation', 'val'],
        'cat': ['categorical', 'cat'],
        'categorical': ['categorical', 'cat'],
        'sparse': ['sparse'],  # 'sparse_categorical' is split by _split_metric_name
        'binary': ['binary'],  # 'binary_accuracy' is split by _split_metric_name
        'loss': ['loss', 'cost', 'error'],
        'lr': ['learning_rate', 'lr'],
        'learning_rate': ['learning_rate', 'lr'],
    }

    key_parts = _split_metric_name(key)
    pattern_parts = _split_metric_name(pattern)

    for p_part in pattern_parts:
        found = False
        # Get all equivalent terms for the current pattern part
        equivalent_terms = equivalences.get(p_part, [p_part])

        for k_part in key_parts:
            # Check if key part is in equivalents OR pattern part is in equivalents of key part
            if k_part in equivalent_terms or p_part in equivalences.get(k_part, [k_part]):
                found = True
                break

        if not found:
            return False

    return True


def find_model_metric(model_metrics: Dict[str, Any],
                     metric_keys: List[str],
                     default: Optional[float] = None) -> Optional[float]:
    """
    Helper function to find a metric value from model metrics with fallback chain.

    The default is ``None``, NOT ``0.0``. The analyzer reports a metric it could
    not compute as ``None`` on purpose (a 0.0 loss reads as a perfect model, a
    0.0 accuracy as a model that got everything wrong), and a numeric default
    here silently converts that back into a plausible score at the point of
    display. Callers must render the ``None``, e.g. as ``"n/a"``.

    Args:
        model_metrics: Dictionary of model metrics.
        metric_keys: List of metric keys to check in order of preference.
        default: Value to return when no key holds a usable number. Leave it as
            ``None`` unless the caller genuinely has a meaningful fallback.

    Returns:
        The first found metric value, or ``default``.
    """
    for key in metric_keys:
        if key in model_metrics and model_metrics[key] is not None:
            try:
                return float(model_metrics[key])
            except (ValueError, TypeError):
                continue
    return default


def lighten_color(color: str, factor: float) -> Tuple[float, float, float]:
    """Lighten a color by interpolating towards white."""
    rgb = mcolors.to_rgb(color)
    lightened = tuple(rgb[i] + (1 - rgb[i]) * factor for i in range(3))
    return lightened


def find_pareto_front(costs1: np.ndarray, costs2: np.ndarray) -> List[int]:
    """
    Find indices of Pareto optimal points (maximizing both objectives).

    Args:
        costs1: Array of first objective values.
        costs2: Array of second objective values.

    Returns:
        List of indices of Pareto optimal points, sorted in ascending order.
    """
    population_size = len(costs1)
    pareto_indices = []

    for i in range(population_size):
        is_pareto = True
        for j in range(population_size):
            if i != j:
                if costs1[j] >= costs1[i] and costs2[j] >= costs2[i]:
                    if costs1[j] > costs1[i] or costs2[j] > costs2[i]:
                        is_pareto = False
                        break
        if is_pareto:
            pareto_indices.append(i)

    return sorted(pareto_indices)


def normalize_metric(values: List[float], higher_better: bool = True) -> np.ndarray:
    """
    Normalize metric values to 0-1 range.

    Args:
        values: List of metric values.
        higher_better: If True, higher is better (0 maps to min, 1 maps to max).

    Returns:
        Normalized array (0-1).
    """
    arr = np.array(values)
    if len(arr) == 0:
        return arr

    min_val, max_val = arr.min(), arr.max()
    if max_val == min_val:
        return np.ones_like(arr) * 0.5

    normalized = (arr - min_val) / (max_val - min_val)

    if not higher_better:
        normalized = 1 - normalized

    return normalized


def validate_training_history(history: Dict[str, List[float]]) -> Dict[str, List[str]]:
    """
    Validate training history and return a report of potential issues.

    Args:
        history: Training history dictionary.

    Returns:
        Dictionary with 'warnings' and 'errors'.
    """
    report = {'warnings': [], 'errors': []}

    if not history:
        report['errors'].append("Training history is empty")
        return report

    for key, values in history.items():
        # `len(...)`, never `not values`: the truth value of a multi-element ndarray is
        # ambiguous and raises, although ndarray is an accepted history type.
        if not isinstance(values, (list, np.ndarray)):
            report['errors'].append(f"Metric '{key}' is not a list or array")
        elif len(values) == 0:
            report['warnings'].append(f"Metric '{key}' has no values")

    # The same pattern sets the analyzer uses, so the report never says "no training
    # loss" about a history `TrainingDynamicsAnalyzer` can read (`training_loss`, ...).
    has_train_loss = find_metric_in_history(
        history, LOSS_PATTERNS, exclude_prefixes=['val_']) is not None
    has_val_loss = find_metric_in_history(history, VAL_LOSS_PATTERNS) is not None

    if not has_train_loss:
        report['warnings'].append("No training loss found")
    if not has_val_loss:
        report['warnings'].append("No validation loss found")

    return report


def format_metric(value: Optional[float], precision: int = 3, signed: bool = False) -> str:
    """Render a metric for a table cell, or ``'n/a'`` if it is unavailable.

    A missing metric must read as missing, never as ``0``: a default of 0 reads as a
    perfectly calibrated, perfectly regularised model.

    Args:
        value: The metric, or ``None`` when the analyzer could not compute it.
        precision: Digits after the decimal point.
        signed: Whether to force a ``+`` on non-negative values.

    Returns:
        The formatted number, or ``'n/a'`` for ``None`` and non-finite values.
    """
    if value is None:
        return 'n/a'
    numeric = float(value)
    if not np.isfinite(numeric):
        return 'n/a'
    return f'{numeric:+.{precision}f}' if signed else f'{numeric:.{precision}f}'


def truncate_model_name(name: str, max_len: int = 12, filler: str = "...") -> str:
    """Truncates a string by replacing middle characters with a filler."""
    if len(name) <= max_len:
        return name

    chars_to_keep = max_len - len(filler)
    if chars_to_keep < 2:
        return name[:max_len]

    start_len = (chars_to_keep + 1) // 2
    end_len = chars_to_keep // 2

    return f"{name[:start_len]}{filler}{name[-end_len:]}"


def _sublayers_in(attr: Any) -> List[keras.layers.Layer]:
    """Return the Keras layers directly held by one attribute value.

    Args:
        attr: An attribute value: a layer, or a list/tuple/dict that may hold
            layers. Anything else yields an empty list.

    Returns:
        The layers found, in the container's own iteration order.
    """
    if isinstance(attr, keras.layers.Layer):
        return [attr]
    if isinstance(attr, (list, tuple)):
        return [item for item in attr if isinstance(item, keras.layers.Layer)]
    if isinstance(attr, dict):
        return [v for v in attr.values() if isinstance(v, keras.layers.Layer)]
    return []


def _user_property_names(klass: type) -> List[str]:
    """Return the public `property` names ``klass`` declares outside Keras.

    A property Keras itself declares on any base of ``klass`` is excluded - by
    NAME, discovered from those bases, so the exclusion covers a subclass that
    OVERRIDES one and cannot go stale as Keras grows. Those properties are
    expensive (`weights`, `variables`, `trainable_weights`) and two of them
    (`input`, `output`) raise on a built layer.

    Args:
        klass: The class to inspect, usually ``type(some_layer)``.

    Returns:
        Property names in MRO order, de-duplicated, most-derived class first.
    """
    mro = getattr(klass, '__mro__', ())

    # Names Keras itself declares as properties anywhere in this class's bases.
    # Derived, never hand-listed, so it cannot go stale as Keras grows - and it
    # covers a user OVERRIDE of one of them too, which is still Keras' API
    # surface and still expensive.
    keras_owned = {
        attr_name
        for base in mro
        if getattr(base, '__module__', '').split('.')[0] == 'keras'
        for attr_name, descriptor in vars(base).items()
        if isinstance(descriptor, property)
    }

    names: List[str] = []
    seen = set()
    for base in mro:
        if getattr(base, '__module__', '').split('.')[0] == 'keras':
            continue
        for attr_name, descriptor in vars(base).items():
            if attr_name.startswith('_') or attr_name in seen:
                continue
            if attr_name in keras_owned:
                continue
            if isinstance(descriptor, property):
                seen.add(attr_name)
                names.append(attr_name)
    return names


# Keras 3's `Bidirectional` derives from `Layer`, not from `Wrapper`, but wraps exactly the
# same way (its forward and backward sublayers hold every one of its weights).
_WRAPPER_TYPES = (keras.layers.Wrapper, keras.layers.Bidirectional)


def _drop_shared_weight_containers(layers: List[keras.layers.Layer]) -> List[keras.layers.Layer]:
    """Remove layers whose weights are already reachable through another listed layer.

    DECISION plan-2026-12-03-analyzer-audit/wrapper-dedup. The walk lists a layer AND the
    sublayers it owns, and a Keras ``Layer.weights`` includes its sublayers' weights, so a
    consumer that reads ``layer.get_weights()`` per listed layer counted the same tensors
    twice. MEASURED on the weight analyzer: ``TimeDistributed(Dense)`` gave
    ``time_distributed_w0`` and ``dense_w0``; a plain ``LSTM`` gave ``lstm_w0/1`` and
    ``lstm_cell_w0/1``; ``Bidirectional(LSTM)`` gave ten rows for four tensors. Two kinds
    of layer are dropped, and nothing else:

    * a ``keras.layers.Wrapper`` or ``Bidirectional`` (``TimeDistributed``,
      ``SpectralNormalization``, ...): its own state is bookkeeping, its kernel is the wrapped
      layer's;
    * a layer whose weights are all inside a listed ``keras.layers.RNN`` (the cell of an
      ``LSTM``/``GRU``/``SimpleRNN``, or a ``StackedRNNCells`` member): the RNN layer is
      the one a user names, and ``infer_layer_type`` knows ``LSTM``/``GRU``.

    A custom layer wrapping one ``Dense`` is NOT dropped: it is not a Wrapper, and a
    user-defined block with its own weights beside the sublayer must stay visible. The
    relative order of the survivors is unchanged, which ``create_smoothed_model`` relies on.

    Args:
        layers: The leaf layers in walk order.

    Returns:
        The same list without the dropped layers.
    """
    rnn_weight_ids = [
        {id(w) for w in layer.weights}
        for layer in layers if isinstance(layer, keras.layers.RNN)
    ]
    kept = []
    for layer in layers:
        if isinstance(layer, _WRAPPER_TYPES):
            continue
        own = {id(w) for w in layer.weights}
        if own and not isinstance(layer, keras.layers.RNN) and any(
                own <= owner for owner in rnn_weight_ids):
            continue
        kept.append(layer)
    return kept


def recursively_get_layers(layer_or_model: Any) -> List[keras.layers.Layer]:
    """
    Recursively traverses a Keras model or layer to get a flat list of all layers.

    Args:
        layer_or_model: The Keras model or layer to traverse.

    Returns:
        A flat list of all Keras layers found.
    """
    all_layers = []
    queue = [layer_or_model]
    visited_ids = set()

    while queue:
        current_layer = queue.pop(0)

        # Unwrap _layer wrapper if present (e.g., from Keras wrappers)
        if hasattr(current_layer, "_layer"):
            current_layer = getattr(current_layer, "_layer")

        # Use id() for visited check to handle layers with custom __eq__ but no __hash__
        layer_id = id(current_layer)
        if layer_id in visited_ids:
            continue
        visited_ids.add(layer_id)

        if isinstance(current_layer, keras.layers.Layer):
            all_layers.append(current_layer)

        # 1. Standard Keras containers
        if hasattr(current_layer, 'layers') and current_layer.layers:
            # Convert to list to handle tuple .layers
            queue = list(current_layer.layers) + queue
            continue

        # 2. Subclassed layers: check the INSTANCE ATTRIBUTES.
        #
        # DECISION plan-2026-09-01T225724-e79ad4bd/D-023
        # Iterate `vars()`, never `dir()`. `dir()` returns 52 public names for a
        # subclassed Layer and 96 for a subclassed Model, most of them PROPERTIES
        # (`weights`, `variables`, `trainable_weights`, `losses`, `input`, `output`),
        # so a `getattr` sweep over it evaluates every one of them - and `input` /
        # `output` RAISE on a built layer, which the old blanket
        # `except Exception: continue` silently swallowed. `vars()` reads the
        # instance `__dict__` only: no property is touched, and the order is the
        # attribute assignment order from `__init__`, which is deterministic across
        # `keras.models.clone_model` (pinned by
        # `test_the_walk_order_is_stable_across_clone_model`). That determinism is
        # load-bearing: `model_analyzer.py` indexes `all_layers[layer_id]` on a
        # CLONED model in `create_smoothed_model`. See decisions.md D-023.
        found: List[keras.layers.Layer] = []
        for attr_name, attr in list(vars(current_layer).items()):
            if attr_name.startswith("_"):
                continue
            found.extend(_sublayers_in(attr))

        # 3. Subclassed layers: USER-DEFINED properties over private attributes.
        #
        # DECISION plan-2026-09-01T225724-e79ad4bd/D-038
        # `vars()` alone MISSES `self._inner = [...]` exposed as `@property def
        # blocks`, a common Keras idiom - measured: the `vars()` walk returned
        # ['input_layer', 'blk'] where the sublayers `prop_d1`/`prop_d2` exist,
        # i.e. silent coverage loss in weight, spectral AND information-flow
        # analysis. The properties are therefore evaluated too, but ONLY those
        # declared outside Keras itself: a Keras-owned property is skipped by
        # its DEFINING CLASS's module, never by a hand-written name list, which
        # would go stale the moment Keras adds one. That is what preserves
        # D-023's goal - `weights`, `variables`, `trainable_weights`, `losses`,
        # `input` and `output` are all Keras-owned, expensive, and the last two
        # RAISE on a built layer. See decisions.md D-038.
        for attr_name in _user_property_names(type(current_layer)):
            try:
                attr = getattr(current_layer, attr_name)
            except Exception as e:
                logger.debug(
                    f"Property '{attr_name}' of "
                    f"{type(current_layer).__name__} raised; skipped: {e}")
                continue
            found.extend(
                sub for sub in _sublayers_in(attr)
                if not any(sub is existing for existing in found))

        if found:
            queue = found + queue

    # Filter for "leaf" layers
    primitive_layers = [
        layer for layer in all_layers
        if not (hasattr(layer, 'layers') and layer.layers)
    ]
    primitive_layers = _drop_shared_weight_containers(primitive_layers)

    return primitive_layers if primitive_layers else all_layers