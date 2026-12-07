"""
Analyze the flow of information and feature dimensionality through layers.

This analyzer diagnoses the health of a neural network by examining the
activations of its intermediate layers. It is designed to detect common
pathologies such as vanishing or exploding gradients, dead neurons, and
information bottlenecks, which can impede a model's ability to learn.

Architecture
------------
The analysis is performed by temporarily wrapping the ``call`` method of each
selected layer on the layer INSTANCE, so that every wrapped layer records its
own output, and then running one eager forward pass (``model(x, training=
False)``) over a batch of data. A single pass therefore captures a snapshot of
the entire network's internal state, and every wrapper is removed again in a
``finally`` block, leaving the model bit-identical to how it was handed in.
The analyzer then processes this sequence of activation tensors to quantify
how information is transformed at each stage of the network.

Two properties of this mechanism are deliberate and load-bearing:

-   The capture pass must be EAGER. Under ``model.predict(...)`` Keras traces
    the forward function, so a wrapped ``call`` is handed a
    ``SymbolicTensor`` and nothing concrete is captured.
-   A temporary functional "feature extractor" sub-model is NOT used. Slicing
    one requires ``model.input`` and ``layer.output``, and neither exists for
    a subclassed model — a model kind this analyzer explicitly supports, since
    ``recursively_get_layers`` attribute-walks subclassed models to find their
    sublayers.

Foundational Mathematics
------------------------
The analysis relies on two primary sets of metrics computed from the
activation matrix `A` of each layer, where rows correspond to samples in a
batch and columns correspond to features (neurons):

1.  **Activation Statistics**: Basic statistical moments are used to diagnose
    the health of the signal propagation.
    -   The `mean` and `standard deviation` of activations are tracked across
        layers. Values consistently close to zero suggest a vanishing signal
        (gradient), while very large values suggest an exploding signal.
    -   `Sparsity`, the fraction of near-zero activations, is particularly
        useful for diagnosing "dead neurons," a common issue with ReLU-based
        activations where a neuron ceases to output non-zero values.

2.  **Effective Rank**: This metric quantifies the dimensionality of the
    feature space learned by a layer, providing a more robust measure than
    the classical matrix rank. It is designed to identify "information
    bottlenecks," where a layer compresses the feature representation too
    aggressively, potentially discarding useful information.

"""

import keras
import functools
import itertools
import numpy as np
from typing import Dict, Any, Optional, List

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .base import BaseAnalyzer
from ..config import AnalysisConfig
from ..utils import recursively_get_layers, to_full_precision
from ..data_types import AnalysisResults, DataInput
from dl_techniques.utils.logger import logger

# ---------------------------------------------------------------------

def _num_samples(x: Any) -> int:
    """Return the batch length of an array or of a dict of arrays.

    Args:
        x: A numpy array, or a dict whose values share a leading batch axis.

    Returns:
        The number of samples along the leading axis.
    """
    if isinstance(x, dict):
        return len(x[next(iter(x))])
    return len(x)


def _take_samples(x: Any, n: int) -> Any:
    """Return the first ``n`` samples of an array or of a dict of arrays.

    Args:
        x: A numpy array, or a dict whose values share a leading batch axis.
        n: Number of leading samples to keep.

    Returns:
        The same container type, sliced along the leading axis.
    """
    if isinstance(x, dict):
        return {k: v[:n] for k, v in x.items()}
    return x[:n]


# DECISION plan-2026-12-03-analyzer-audit/info-flow-layers
# The layers whose output is recorded. The list covered Conv2D, Dense, the norms, three
# activations and the 2-D global pools only, so a sequence model (Conv1D, Embedding,
# attention, LSTM/GRU, 1-D pools), a volumetric one (Conv3D) or a model of GroupNorm /
# `Activation` / `LeakyReLU` layers was analysed on its Dense head alone, or "no layer
# qualifies". Every type below returns a tensor whose batch axis leads, which is all
# `_safely_flatten_activations` needs.
_EXTRACTION_TYPES = (
    keras.layers.Conv1D, keras.layers.Conv2D, keras.layers.Conv3D,
    keras.layers.Dense, keras.layers.Embedding, keras.layers.MultiHeadAttention,
    keras.layers.LSTM, keras.layers.GRU,
    keras.layers.BatchNormalization, keras.layers.LayerNormalization,
    keras.layers.GroupNormalization,
    keras.layers.ReLU, keras.layers.PReLU, keras.layers.ELU, keras.layers.LeakyReLU,
    keras.layers.Activation,
    keras.layers.GlobalAveragePooling1D, keras.layers.GlobalAveragePooling2D,
    keras.layers.GlobalAveragePooling3D, keras.layers.GlobalMaxPooling1D,
    keras.layers.GlobalMaxPooling2D, keras.layers.GlobalMaxPooling3D,
)


class InformationFlowAnalyzer(BaseAnalyzer):
    """Analyzes information flow through network layers."""

    def __init__(self, models: Dict[str, keras.Model], config: AnalysisConfig):
        """Initialize the analyzer."""
        super().__init__(models, config)

    def requires_data(self) -> bool:
        """Information flow analysis requires input data."""
        return True

    def analyze(self, results: AnalysisResults, data: Optional[DataInput] = None,
                cache: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        """Analyze information flow by recording each selected layer's own output."""
        logger.info("Analyzing information flow and activations...")

        if data is None:
            raise ValueError("Data is required for information flow analysis")

        x_sample = data.x_data
        max_info_flow_samples = min(self.config.n_samples, 200)
        # Correctly handle dictionary vs. numpy array for batch size
        if isinstance(x_sample, dict):
            # Take the first key to determine batch size
            first_key = next(iter(x_sample))
            self._batch_size = len(x_sample[first_key])
            # Subsample the dictionary
            x_sample = {k: v[:min(max_info_flow_samples, self._batch_size)] for k, v in x_sample.items()}
            self._batch_size = len(x_sample[first_key])
        else:
            # Slice FIRST, then record the batch size, mirroring the dict path above.
            # Recording it before the slice makes `_safely_flatten_activations` reject
            # every rank>=3 activation and report `effective_rank = 0.0`.
            x_sample = x_sample[:min(max_info_flow_samples, len(x_sample))]
            self._batch_size = len(x_sample)

        # DECISION plan-2026-09-01T225724-e79ad4bd/D-037
        # ONE batch size for EVERY model, computed before the per-model loop.
        # `effective_rank` is the singular-value entropy of a `(batch, features)`
        # matrix, so it is BOUNDED ABOVE by `batch`; sizing the batch per model
        # therefore makes a bigger model measure LOWER information content for a
        # purely mechanical reason. Measured at `memory_limit_mb=64` on two conv
        # models: `small_c1` 196.74 (batch 200) against `big_c1` 61.86 (batch 63).
        # Cross-model comparison is what this analyzer exists for, so the budget
        # is honoured by the MIN over models, never per model. Do NOT move this
        # back inside the loop. See decisions.md D-037.
        shared_batch = self._shared_batch_size(x_sample)
        results.information_flow_batch_size = shared_batch

        for model_name, model in self.models.items():
            if not model.built:
                try:
                    # Build on a single sample to avoid OOM on large-input models
                    # before the memory budget probe runs.
                    build_sample = _take_samples(x_sample, 1)
                    model.predict(
                        build_sample, batch_size=self.config.prediction_batch_size, verbose=0)
                    logger.info(f"Built model '{model_name}' for analysis.")
                except Exception as e:
                    logger.error(
                        f"Failed to build model '{model_name}'. Skipping information flow analysis. Error: {e}")
                    results.record_failure(
                        'information_flow', model_name, f"{type(e).__name__}: {e}")
                    continue

            captured_outputs: Dict[str, np.ndarray] = {}
            # layer name -> index of the forward-pass invocation that produced the
            # tensor currently held in `captured_outputs`. See D-021.
            capture_order: Dict[str, int] = {}
            call_counter = itertools.count()
            # (layer, had_own_call, original_call_attribute) for every layer we wrap.
            wrapped: List[tuple] = []

            try:
                all_layers = recursively_get_layers(model)
                extraction_layers = self._get_extraction_layers(all_layers)

                if not extraction_layers:
                    logger.warning(f"No suitable layers for information flow analysis in '{model_name}'.")
                    results.record_failure(
                        'information_flow', model_name, "no layer qualifies for information flow analysis")
                    continue

                wrapped = self._wrap_recording_calls(
                    extraction_layers, captured_outputs, capture_order, call_counter)

                # DECISION plan-2026-09-01T225724-e79ad4bd/D-022
                # Size the batch to `config.memory_limit_mb` BEFORE the real pass, by
                # measuring one sample's retained bytes with a throwaway B=1 pass.
                # Do NOT instead subsample individual tensors as they arrive: layers
                # would then carry different batch sizes, `_safely_flatten_activations`
                # would reject the short ones against `self._batch_size`, and conv
                # `effective_rank` would silently return to 0.0 (defect C2).
                # See decisions.md D-022. The sizing itself now happens ONCE for all
                # models, above the loop (D-037).
                batch = min(shared_batch, _num_samples(x_sample))
                if batch <= 0:
                    logger.warning(
                        f"No samples available for information flow in '{model_name}'; "
                        f"skipping this model.")
                    results.record_failure(
                        'information_flow', model_name, "no samples available to capture")
                    continue
                self._batch_size = batch

                # The pass MUST be eager. Under `model.predict(...)` Keras traces the
                # forward function and the wrapper is handed a SymbolicTensor, so
                # nothing concrete is captured.
                model(_take_samples(x_sample, batch), training=False)

                # DECISION plan-2026-09-01T225724-e79ad4bd/D-021
                # Depth order is the order the layers were INVOKED in, recorded by
                # `recording_call` at forward time. Do NOT iterate `extraction_layers`
                # here and call the result depth: that list comes from
                # `recursively_get_layers`, which reaches a custom Layer's sublayers
                # through a `dir()` sweep and PREPENDS each match, so it is
                # reverse-alphabetical - measured EXACTLY backwards on a block
                # declaring `zeta, alpha, mid` and calling `alpha -> mid -> zeta`.
                # The `capture_index` written into each entry is what the visualizer
                # sorts on, so the order survives any dict rebuild. See decisions.md
                # D-021.
                by_name = {layer.name: layer for layer in extraction_layers}
                ordered_names = sorted(captured_outputs, key=capture_order.__getitem__)

                for layer in extraction_layers:
                    if layer.name not in captured_outputs:
                        logger.debug(f"No activation captured for layer '{layer.name}' in model '{model_name}'.")

                layer_analysis = {}
                for depth, name in enumerate(ordered_names):
                    layer = by_name[name]
                    layer_info = {'name': name, 'type': layer.__class__.__name__}
                    analysis = self._analyze_layer_information(
                        captured_outputs[name], layer_info)
                    analysis['capture_index'] = depth
                    layer_analysis[name] = analysis

                results.information_flow[model_name] = layer_analysis

                layer_outputs_list = [captured_outputs[n] for n in ordered_names]
                layer_info_list = [
                    {'name': n, 'type': by_name[n].__class__.__name__}
                    for n in ordered_names
                ]
                self._analyze_key_layer_activations(model_name, layer_outputs_list, layer_info_list, results)

            # A programming / API-shape error is never swallowed again: this analyzer
            # shipped a call to the PyTorch-only `register_forward_hook`, and the bare
            # `except Exception` that used to stand here turned that hard AttributeError
            # into a per-model log line, so `information_flow` was silently empty on
            # every run. A genuine per-model runtime failure still only skips that model,
            # so one bad model cannot abort a multi-model analysis.
            except (AttributeError, TypeError, NameError, ImportError):
                raise
            except Exception as e:
                logger.error(f"Failed to analyze information flow for {model_name}: {e}", exc_info=True)
                results.record_failure('information_flow', model_name, f"{type(e).__name__}: {e}")
                continue
            finally:
                # Runs on every exit path, including the re-raise and the `continue`.
                self._restore_recording_calls(wrapped)

    @staticmethod
    def _wrap_recording_calls(
            extraction_layers: List[keras.layers.Layer],
            captured_outputs: Dict[str, np.ndarray],
            capture_order: Dict[str, int],
            call_counter: 'itertools.count',
    ) -> List[tuple]:
        """Replace each layer's `call` with a recording wrapper.

        Args:
            extraction_layers: Layers to wrap. The same object may appear twice
                (the walk can reach it by two routes); it is wrapped once.
            captured_outputs: Dict the wrappers record into, keyed by layer name.
            capture_order: Dict recording each layer's invocation index.
            call_counter: Shared invocation counter for the whole forward pass.

        Returns:
            A list of ``(layer, had_own_call, original_call_attribute)`` triples,
            which MUST be handed to `_restore_recording_calls` on every exit path.
        """
        wrapped: List[tuple] = []
        for layer in extraction_layers:
            if any(existing is layer for existing, _, _ in wrapped):
                # The same layer object can be reached twice by the walk; wrap it once.
                continue
            had_own_call = 'call' in layer.__dict__
            original_call = layer.__dict__.get('call')
            wrapped.append((layer, had_own_call, original_call))
            layer.call = InformationFlowAnalyzer._make_recording_call(
                layer, captured_outputs, capture_order, call_counter)
        return wrapped

    @staticmethod
    def _restore_recording_calls(wrapped: List[tuple]) -> None:
        """Undo `_wrap_recording_calls`, leaving the model bit-identical.

        Args:
            wrapped: The triples returned by `_wrap_recording_calls`.
        """
        for layer, had_own_call, original_call in wrapped:
            if had_own_call:
                layer.call = original_call
            else:
                # Delete the per-instance attribute so the class method is
                # reachable again; the model must be bit-identical afterwards.
                layer.__dict__.pop('call', None)
        logger.debug(f"Restored `call` on {len(wrapped)} layers.")

    def _shared_batch_size(self, x_sample: Any) -> int:
        """Return the one capture batch size every model in this run will use.

        Each model is probed at B=1 for its own affordable batch under
        `config.memory_limit_mb`; the run then uses the MINIMUM, so two models
        are never compared at two different batch sizes.

        Args:
            x_sample: The already-subsampled input batch (array or dict of arrays).

        Returns:
            A batch size in ``[1, len(x_sample)]``. The full length is returned
            when `config.memory_limit_mb` is None or no model could be probed.
        """
        available = _num_samples(x_sample)
        if available == 0:
            # No samples means no capture pass at all. `max(1, 0)` used to publish
            # `information_flow_batch_size = 1` for a 0-sample run, which reads as "one
            # sample was captured" and is consumed by the visualizer as the effective-rank
            # normaliser. Report the truth.
            logger.warning(
                "Information-flow analysis has 0 samples to capture; no layer "
                "activations will be recorded.")
            return 0
        if self.config.memory_limit_mb is None:
            return available

        batch = available
        for model_name, model in self.models.items():
            if not model.built:
                try:
                    # Build on a single sample to avoid OOM before budget probe.
                    build_sample = _take_samples(x_sample, 1)
                    model.predict(
                        build_sample, batch_size=self.config.prediction_batch_size, verbose=0)
                except Exception as e:
                    # The per-model loop reports and skips this model; the budget
                    # pre-pass simply does not get a vote for it.
                    logger.debug(
                        f"Could not build '{model_name}' for the budget probe: {e}")
                    continue

            captured_outputs: Dict[str, np.ndarray] = {}
            capture_order: Dict[str, int] = {}
            wrapped: List[tuple] = []
            try:
                extraction_layers = self._get_extraction_layers(
                    recursively_get_layers(model))
                if not extraction_layers:
                    continue
                wrapped = self._wrap_recording_calls(
                    extraction_layers, captured_outputs, capture_order,
                    itertools.count())
                batch = min(batch, self._fit_batch_to_budget(
                    model, x_sample, captured_outputs, capture_order))
            except (AttributeError, TypeError, NameError, ImportError):
                raise
            except Exception as e:
                logger.debug(
                    f"Budget probe failed for '{model_name}': {e}; it does not "
                    f"constrain the shared batch size.")
            finally:
                self._restore_recording_calls(wrapped)

        batch = max(1, batch)
        if batch < available:
            logger.warning(
                f"Information-flow capture uses {batch} of {available} samples "
                f"for EVERY model (the minimum across "
                f"{len(self.models)} model(s)), so effective_rank stays "
                f"comparable across them. Raise config.memory_limit_mb to lift it."
            )
        return batch

    def _fit_batch_to_budget(
            self,
            model: keras.Model,
            x_sample: Any,
            captured_outputs: Dict[str, np.ndarray],
            capture_order: Dict[str, int],
    ) -> int:
        """Return the largest batch size whose capture fits `memory_limit_mb`.

        Runs one throwaway eager pass at B=1 through the already-wrapped layers to
        measure the bytes retained per sample, then divides the budget by it. The
        probe's captures are discarded before returning, so the caller's dicts are
        empty on exit.

        Args:
            model: The model whose layers are currently wrapped.
            x_sample: The full sample batch (array or dict of arrays).
            captured_outputs: The capture dict, cleared before returning.
            capture_order: The invocation-order dict, cleared before returning.

        Returns:
            A batch size in ``[1, len(x_sample)]``. The full length is returned when
            ``config.memory_limit_mb`` is None or the probe captured nothing.
        """
        available = _num_samples(x_sample)
        budget_mb = self.config.memory_limit_mb
        if budget_mb is None:
            return available

        model(_take_samples(x_sample, 1), training=False)
        bytes_per_sample = sum(a.nbytes for a in captured_outputs.values())
        captured_outputs.clear()
        capture_order.clear()

        if bytes_per_sample <= 0:
            return available

        affordable = int((int(budget_mb) * 1024 * 1024) // bytes_per_sample)
        batch = max(1, min(available, affordable))
        if batch < available:
            logger.warning(
                f"Information-flow capture for '{model.name}' reduced from "
                f"{available} to {batch} samples to stay within "
                f"config.memory_limit_mb={budget_mb} "
                f"({bytes_per_sample / 1024 ** 2:.2f} MB retained per sample)."
            )
        return batch

    @staticmethod
    def _make_recording_call(
            layer: keras.layers.Layer,
            store: Dict[str, np.ndarray],
            order: Dict[str, int],
            counter: 'itertools.count',
    ):
        """Build a `call` wrapper that records the layer's output into `store`.

        Args:
            layer: The layer whose bound `call` is being wrapped.
            store: Dict to record into, keyed by layer name. A layer invoked more
                than once in a forward pass (weight sharing) therefore keeps only
                its LAST output; this is deliberate — the per-layer analysis and
                the visualizer are both keyed by layer name.
            order: Dict recording, per layer name, the invocation index of the call
                that produced the tensor currently in `store`. It is rewritten on
                every invocation so it always describes the RETAINED output: a
                weight-shared layer is placed at the depth of its last use, not of
                its first, which is the only placement consistent with `store`.
            counter: Shared monotonically increasing invocation counter for the
                whole forward pass.

        Returns:
            A callable delegating `*args, **kwargs` to the original bound `call`,
            so Keras' `__call__` machinery (training/mask argument routing) is
            unaffected.
        """
        original_call = layer.call

        @functools.wraps(original_call)
        def recording_call(*args, **kwargs):
            outputs = original_call(*args, **kwargs)
            # DECISION plan-2026-12-03-analyzer-audit/info-flow-layers
            # A layer may return a tuple/list/dict of tensors (attention with scores, an
            # RNN with `return_state`). `convert_to_numpy` takes ONE tensor, and its
            # TypeError is on the re-raise list of `analyze`, so one such layer would
            # have aborted the analysis of every model. The FIRST output is the layer's
            # primary activation in every Keras multi-output layer; it is what is
            # recorded, and the tuple is passed through to the caller untouched.
            primary = keras.tree.flatten(outputs)[0]
            primary_np = keras.ops.convert_to_numpy(primary)
            # Cast float16/bfloat16 to float32 to avoid np.linalg.svd TypeError
            store[layer.name] = to_full_precision(primary_np)
            order[layer.name] = next(counter)
            return outputs

        return recording_call

    def _get_extraction_layers(self, layers: List[keras.layers.Layer]) -> List[keras.layers.Layer]:
        """Get a list of layer objects suitable for information flow analysis from a flat list."""
        extraction_layers = []
        for layer in layers:
            if isinstance(layer, _EXTRACTION_TYPES):
                extraction_layers.append(layer)
        return extraction_layers

    def _safely_flatten_activations(self, output: np.ndarray) -> tuple:
        """Flatten an activation to a ``(batch, features)`` matrix plus a spatial view.

        The batch axis is ``self._batch_size``, which D-037 pins to ONE value for the
        whole run so ``effective_rank`` (bounded above by the batch) is comparable across
        models. A tensor whose leading axis is a MULTIPLE of that batch is a per-sample
        axis that was folded by a wrapper (a ``Conv2D`` inside ``TimeDistributed`` emits
        ``(B*T, H, W, C)``); it is reshaped to ``(B, T*H*W*C)``, which keeps the row count
        at the shared batch and folds the time axis into the features. Before this, such a
        tensor fell to ``reshape(1, -1)``, whose ``min(shape) == 1`` made
        ``_analyze_layer_information`` report ``effective_rank = 0.0`` — a total collapse
        recorded for a perfectly healthy layer, purely because of the wrapper's layout.

        Returns:
            ``(flattened, spatial)``. ``spatial`` is ``None`` when the input was already
            2-D, and otherwise a 4-D-or-higher view for the per-layer activation maps.
        """
        if output is None or output.size == 0:
            return None, None
        original_shape = output.shape
        if len(original_shape) == 2:
            return output, None
        if len(original_shape) == 1:
            return output.reshape(1, -1), None
        if len(original_shape) >= 3:
            expected_batch_size = getattr(self, '_batch_size', None)
            if expected_batch_size is not None and original_shape[0] == expected_batch_size:
                return output.reshape(original_shape[0], -1), output
            if (expected_batch_size and expected_batch_size > 0
                    and original_shape[0] % expected_batch_size == 0):
                # Leading axis is batch x steps (a TimeDistributed / per-step layer).
                # Fold the steps into the feature axis so the row count stays the shared
                # batch and effective_rank stays comparable (D-037).
                logger.debug(
                    f"Activation of shape {original_shape} has a leading axis of "
                    f"{original_shape[0]} = {expected_batch_size} x "
                    f"{original_shape[0] // expected_batch_size}; folding the extra axis "
                    f"into features to keep the shared batch.")
                return output.reshape(expected_batch_size, -1), output
            # Genuinely unrecognised layout: keep the old single-row fallback rather than
            # guessing a batch, but say so — it yields effective_rank = 0.0.
            logger.debug(
                f"Activation of shape {original_shape} matches neither the batch "
                f"{expected_batch_size} nor a multiple of it; flattening to one row, "
                f"which reports effective_rank = 0.0.")
            return output.reshape(1, -1), output.reshape(1, *original_shape)
        return output.reshape(1, 1), None

    def _analyze_layer_information(self, output: np.ndarray, layer_info: Dict) -> Dict[str, Any]:
        """Analysis of layer information content with improved effective rank calculation."""
        output_flat, spatial_output = self._safely_flatten_activations(output)
        if output_flat is None: return {'error': 'Invalid or empty activation output'}

        # Cast to float32 for SVD (float16/bfloat16 not supported by np.linalg.svd)
        output_flat = to_full_precision(output_flat)

        analysis = {
            'layer_type': layer_info['type'], 'output_shape': output.shape,
            'mean_activation': float(np.mean(output_flat)), 'std_activation': float(np.std(output_flat)),
            'sparsity': float(np.mean(np.abs(output_flat) < 1e-5)),
            'positive_ratio': float(np.mean(output_flat > 0)),
        }
        if (output_flat.ndim == 2 and min(output_flat.shape) > 1):
            try:
                centered_output = output_flat - np.mean(output_flat, axis=0)
                s = np.linalg.svd(centered_output, compute_uv=False)
                s_sum = np.sum(s)
                if s_sum > 1e-9:
                    s_normalized = s / s_sum
                    effective_rank = np.exp(-np.sum(s_normalized * np.log(s_normalized + 1e-9)))
                    analysis['effective_rank'] = float(effective_rank)
                else:
                    analysis['effective_rank'] = 0.0
            except np.linalg.LinAlgError:
                analysis['effective_rank'] = 0.0
        else:
            analysis['effective_rank'] = 0.0
        return analysis

    def _analyze_key_layer_activations(self, model_name: str, layer_outputs: List[np.ndarray],
                                     layer_info: List[Dict], results: AnalysisResults) -> None:
        """Analyze activations for key layers in detail."""
        conv_indices = [i for i, info in enumerate(layer_info) if 'Conv' in info['type']]
        dense_indices = [i for i, info in enumerate(layer_info) if 'Dense' in info['type']]
        key_indices = []
        if conv_indices: key_indices.append(conv_indices[-1])
        if dense_indices:
            candidate_dense_layers = dense_indices[:-1] if len(dense_indices) > 1 else dense_indices
            if candidate_dense_layers:
                key_indices.append(candidate_dense_layers[len(candidate_dense_layers) // 2])
        results.activation_stats[model_name] = {}
        for idx in set(key_indices):
            if idx < len(layer_outputs) and isinstance(layer_outputs[idx], np.ndarray):
                layer_name, activations = layer_info[idx]['name'], layer_outputs[idx]
                flat_acts, spatial_acts = self._safely_flatten_activations(activations)
                if flat_acts is None or flat_acts.size == 0: continue
                flat_acts_1d = flat_acts.flatten()
                results.activation_stats[model_name][layer_name] = {
                    'shape': activations.shape, 'mean': float(np.mean(flat_acts_1d)),
                    'std': float(np.std(flat_acts_1d)), 'sparsity': float(np.mean(np.abs(flat_acts_1d) < 1e-5)),
                    'positive_ratio': float(np.mean(flat_acts_1d > 0)),
                    'percentiles': {'p25': float(np.percentile(flat_acts_1d, 25)), 'p50': float(np.percentile(flat_acts_1d, 50)), 'p75': float(np.percentile(flat_acts_1d, 75))},
                    'sample_activations': (spatial_acts[:min(10, spatial_acts.shape[0])] if spatial_acts is not None and len(spatial_acts.shape) >= 4 else None)
                }