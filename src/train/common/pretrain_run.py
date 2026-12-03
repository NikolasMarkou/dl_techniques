"""The loss and the constant baselines of the ``pretrain`` task.

The success bar of a pretrain run is cut from the ``val_loss`` of a CONSTANT Keras model
evaluated under the run's own compiled loss on the fixed select stream, so the bar and
``val_loss`` share one reduction (a closed-form numpy baseline would be a second copy of the
loss). This module imports TensorFlow and Keras; ``train.api`` imports it inside functions only.

Interface contract
------------------
``pretrain_loss(method)``
    :return: a new stock Keras loss: ``MeanSquaredError`` for ``et_masked`` (the mask is a
        ``sample_weight`` of the stream, ``N / n_loss`` on the loss set) and
        ``SparseCategoricalCrossentropy(from_logits=True)`` for ``beit_mim`` (``N / n_masked`` on
        the masked positions, so ``val_loss`` is the mean over examples of the per-example
        masked-token cross-entropy). :raises ValueError: for another method.

``ConstantPredictor(value, output_shape)``
    A non-saved ``keras.Model`` with no weights whose output is ``value`` broadcast to
    ``(batch, *output_shape)`` for every input; the batch is read off the first input.
    :raises ValueError: if ``value`` does not broadcast to ``output_shape``.

``constant_baseline(method, select_ds, *, vocab_size=None, code_ids=None)``
    :param select_ds: one pass of the select stream of :class:`train.common.pretrain_data.PretrainBatches`.
    :param vocab_size: the BEiT codebook size (required for ``beit_mim``).
    :param code_ids: the masked target ids of ``select_ds`` when the caller has them already
        (:func:`train.common.pretrain_data.masked_code_ids`); ``None`` reads them from ``select_ds``, one more pass of the
        tokenizer over the whole selection split.
    :return: a :class:`Baseline`. ET: the zero-patch predictor (``kind="zero_patches"``); BEiT:
        constant logits of the in-sample log-probabilities of the masked positions' target ids
        (``kind="unigram_codes"``). ``val_loss`` is ``model.evaluate`` of that constant model.
    :raises ValueError: for a BEiT call with no ``vocab_size``, no masked position, or a target id
        outside ``[0, vocab_size)``.
    The constant BEiT logits broadcast to ``(batch, N, V)``: 32 * 196 * 8192 * 4 bytes, about
    205 MB per evaluation batch at imagenette with the 8192-code head.

``entropy_reaches(entropy, floor)``
    :param entropy: the entropy of a code histogram, in nats. :param floor: a perplexity, in effective codes; the caller reads its floor
        constant when it calls, so a test that patches the constant moves the verdict.
    :return: whether ``entropy`` is at least ``log(floor)`` less ``ENTROPY_ROUNDING_TOLERANCE`` (so exactly ``floor`` equally used codes
        reach it, though ``exp(log(floor))`` is not exactly ``floor``). The ONE comparison of both codebook floors of the tokenizer's bar:
        ``usage_meets_floor`` below and ``train.common.tokenizer_data.per_cell_meets_floor`` call it. :raises ValueError: for a floor
        that is not positive.

``MIN_TOKENIZER_PERPLEXITY`` and ``usage_meets_floor(usage)``
    :param usage: a :class:`train.common.pretrain_data.TokenizerUsage`.
    :return: whether its perplexity reaches the floor ``MIN_TOKENIZER_PERPLEXITY`` (effective codes), judged by :func:`entropy_reaches`
        on its entropy. The ONE definition of the pooled floor: ``checked_tokenizer_usage`` refuses on ``False`` and the ``beit_tokenizer``
        task reports it. It reads the module constant when it is called, so a test that patches ``MIN_TOKENIZER_PERPLEXITY`` moves it.

``checked_tokenizer_usage(code_ids, *, path)``
    :param code_ids: the masked target ids of one pass of the select stream (1-D integers).
    :param path: the tokenizer file, named in the refusal.
    :return: the :class:`train.common.pretrain_data.TokenizerUsage` of ``code_ids``.
    :raises ValueError: for no ids, and for a usage that does not meet the floor (:func:`usage_meets_floor`); the message
        gives the distinct count, the perplexity and the top-1 share.

``epoch_zero_val_loss(sidecar_path, key="loss")``
    :param sidecar_path: ``<run>/checkpoints/fit_state.json``, the fit sidecar.
    :param key: the metric of ``initial.metrics`` to read: ``loss`` for a task whose ``val_loss`` is the bar's metric (the
        default, and what every caller before the tokenizer read), ``reconstruction_loss`` for the tokenizer's.
    :return: the ``val_<key>`` of the UNTRAINED model on the select stream, which the fresh run's epoch-zero
        evaluation wrote there (``initial.metrics.<key>``); a resume reads the same number.
    :raises ValueError: if the sidecar has no such value (a missing file, or a run that never evaluated epoch zero).

``load_frozen_tokenizer(path, expected_grid, image_shape, custom_objects=None)``
    :param path: a ``.keras`` file saved from a ``VQVAERotationTrick`` (stage 0 of BEiT). :param expected_grid: the ``(gh, gw)`` code
        grid the encoder's patch grid requires. :param image_shape: the ``(H, W, C)`` the run feeds; the grid is proved by a forward
        pass at it. :param custom_objects: forwarded to ``keras.models.load_model``.
    :return: a callable ``(B, H, W, C) -> (B, gh, gw)`` int32 code ids, with the frozen model as ``.model`` and the grid as ``.grid_size``.
    :raises FileNotFoundError: for a missing path. :raises ValueError: for a path that is not ``.keras``, a malformed ``expected_grid``
        or ``image_shape``, a tokenizer built at another input shape, or a code grid other than ``expected_grid``. :raises TypeError:
        for a loaded object that is not a ``VQVAERotationTrick``. Moved here from ``train.beit.common`` (plan 0cf2bb0d, Step 2); that
        module was deleted in Step 10.

``EnergyTraceCallback(probe_inputs, csv_path, backbone_attr="backbone", skip_header_if_file_exists=False)``
    A Keras callback: once per epoch it rebuilds the backbone with ``return_energy=True``, re-syncs its weights from the live model, calls
    it on ``probe_inputs`` out of graph and appends one row ``epoch, step_0 ... step_T`` (the mean energy per step) to ``csv_path``.
    :raises AttributeError: when ``self.model`` has no ``backbone_attr``. A resumed run passes ``skip_header_if_file_exists=True`` so the
    file keeps its one header. Moved here from ``train.energy_transformer.common``; that module was deleted in plan 0cf2bb0d Step 10.
"""

import csv
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import keras
import numpy as np
import tensorflow as tf

from train.common.pretrain_data import BEIT_MIM, ET_MASKED, METHODS, TokenizerUsage, masked_code_ids, tokenizer_usage
from train.common.resume_state import read_fit_state
from dl_techniques.utils.logger import logger

#: The floor of an in-sample probability before its log, so a code the select split never
#: masks cannot give ``-inf`` logits. A masked target always has a positive in-sample count, so
#: the floor changes no loss on the stream the logits were counted on.
_PROBABILITY_FLOOR = 1e-30

# DECISION plan-2026-11-12T015747-46e5318f/D-019
# The BEiT usage floor, in effective codes (``exp`` of the entropy of the code histogram over the select split's masked
# positions): 64, between the two tokenizers measured (24.7 for the 1-epoch one, 354.8 for the 5-epoch one). ABSOLUTE, not a
# share of the codebook: what keeps the bar non-vacuous is how many distinct targets the stream really has (10 percent of an
# 8192-code book would refuse fine tokenizers). Do NOT make it a fraction of ``num_embeddings``, and do NOT move it without
# a measurement of a third tokenizer (the number rests on two).
MIN_TOKENIZER_PERPLEXITY = 64.0

#: Nats of slack under ``log(MIN_TOKENIZER_PERPLEXITY)``. The floor is judged on the entropy because ``exp(entropy)`` of 64
#: equally used codes is 63.99999999999998 in float64 (refused by a strict test of the perplexity); the slack keeps a last-bit
#: difference of the summed entropy from refusing a perplexity that is exactly the floor.
ENTROPY_ROUNDING_TOLERANCE = 1e-9


def pretrain_loss(method: str) -> "keras.losses.Loss":
    """A new stock loss for ``method``; see the module contract."""
    if method == ET_MASKED:
        return keras.losses.MeanSquaredError()
    if method == BEIT_MIM:
        return keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    raise ValueError(f"method must be one of {list(METHODS)}, got {method!r}")


class ConstantPredictor(keras.Model):
    """A weightless model whose output is one constant, broadcast over the batch."""

    def __init__(self, value: Any, output_shape: Tuple[int, ...], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        value = np.asarray(value, dtype=np.float32)
        shape = tuple(int(n) for n in output_shape)
        if np.broadcast_shapes(value.shape, shape) != shape:
            raise ValueError(f"a constant of shape {value.shape} does not broadcast to {shape}")
        self._constant_value = value
        self._constant_shape = shape

    def call(self, inputs: Any, training: Optional[bool] = None) -> Any:
        first = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
        batch = keras.ops.shape(first)[0]
        return keras.ops.broadcast_to(
            keras.ops.convert_to_tensor(self._constant_value), (batch,) + self._constant_shape)


@dataclass(frozen=True)
class Baseline:
    """The constant predictor's ``val_loss`` on the select stream and what predictor it was."""

    kind: str
    val_loss: float


def _evaluate(model: "keras.Model", select_ds: "tf.data.Dataset", method: str) -> float:
    """``model.evaluate`` of ``select_ds`` under the run's loss, the ``val_loss`` of the run."""
    model.compile(optimizer="sgd", loss=pretrain_loss(method))
    return float(model.evaluate(select_ds, verbose=0, return_dict=True)["loss"])


def constant_baseline(
        method: str, select_ds: "tf.data.Dataset", *, vocab_size: Optional[int] = None,
        code_ids: Optional[np.ndarray] = None) -> Baseline:
    """The constant model's ``val_loss`` over one pass of ``select_ds``; see the module contract."""
    target_shape = tuple(select_ds.element_spec[1].shape)[1:]          # (N, P) or (N,)
    if method == ET_MASKED:
        model = ConstantPredictor(np.zeros(target_shape, np.float32), target_shape)
        return Baseline("zero_patches", _evaluate(model, select_ds, method))
    if method != BEIT_MIM:
        raise ValueError(f"method must be one of {list(METHODS)}, got {method!r}")
    if vocab_size is None:
        raise ValueError("the BEiT baseline needs vocab_size, the tokenizer's codebook size")
    ids = masked_code_ids(select_ds) if code_ids is None else code_ids
    if ids.size == 0:
        raise ValueError("the select stream masks no position: there is no unigram to count")
    if ids.min() < 0 or ids.max() >= vocab_size:
        raise ValueError(
            f"a target id ({int(ids.min())} to {int(ids.max())}) is outside [0, vocab_size="
            f"{vocab_size}): the tokenizer's codebook is larger than the vocab_size given")
    share = np.bincount(ids, minlength=vocab_size) / ids.size
    log_probs = np.log(np.maximum(share, _PROBABILITY_FLOOR)).astype(np.float32)
    model = ConstantPredictor(log_probs, (*target_shape, int(vocab_size)))
    return Baseline("unigram_codes", _evaluate(model, select_ds, method))


def entropy_reaches(entropy: float, floor: float) -> bool:
    """Whether ``entropy`` is that of at least ``floor`` equally used codes, with the rounding slack; see the module contract."""
    # DECISION plan-2026-11-25T124419-fa94f59c/D-079
    # ONE definition of the comparison behind BOTH codebook floors of the tokenizer's bar (the pooled one below and the per-cell one of
    # `tokenizer_data`): they change for one reason, the float rounding of `exp(log(k))`, and a second copy is a second place to forget it.
    # It compares the ENTROPY with a slack, never the perplexity: `exp(log(64))` is 63.99999999999998, so `perplexity >= 64` refuses a
    # codebook that uses exactly 64 codes equally. Do NOT write this comparison again in another module, and do NOT read a floor or the
    # tolerance into a default argument: a caller passes the floor it reads when it is called (the toy-run tests patch the constants).
    return entropy >= math.log(floor) - ENTROPY_ROUNDING_TOLERANCE


def usage_meets_floor(usage: TokenizerUsage) -> bool:
    """Whether ``usage`` reaches :data:`MIN_TOKENIZER_PERPLEXITY`; see the module contract."""
    # DECISION plan-2026-11-25T124419-fa94f59c/D-028
    # ONE definition of "meets the pooled floor", called by the refusal below and by the `beit_tokenizer` task's verdict; the comparison it
    # makes is `entropy_reaches` (D-079). Do NOT copy it into a task, and do NOT read the floor into a default argument or a copy: the
    # toy-run tests patch the module constant and this function must see the patched value.
    return entropy_reaches(usage.entropy, MIN_TOKENIZER_PERPLEXITY)


def checked_tokenizer_usage(code_ids: Any, *, path: str) -> TokenizerUsage:
    """The usage of ``code_ids``, refused below :data:`MIN_TOKENIZER_PERPLEXITY`; see the module contract."""
    usage = tokenizer_usage(code_ids)
    # DECISION plan-2026-11-12T015747-46e5318f/D-007
    # A tokenizer that sends (nearly) every patch to a few codes makes the BEiT bar vacuous: a constant predictor of the
    # target ids already scores near zero, and so does a model that learned nothing. The legacy tokenizer trainer logs no
    # codebook usage, so nothing else would show it. The floor is ABSOLUTE (D-019, measured on two tokenizers), not a share
    # of the codebook, and it is a REFUSAL, not a warning: a bar that cannot fail must not be reported as a verdict. Do NOT
    # lower it to let a small tokenizer through (a test patches this constant for the toy tokenizer it builds), and do NOT
    # turn it into a log line.
    if not usage_meets_floor(usage):
        raise ValueError(
            f"the tokenizer {path!r} uses its codebook too narrowly: {usage.distinct} distinct codes over the "
            f"{usage.n_codes} masked positions of the selection split, perplexity {usage.perplexity:.2f} (top-1 share "
            f"{usage.top1_share:.1%}), below the floor of {MIN_TOKENIZER_PERPLEXITY:g} effective codes. A bar cut from "
            "targets this concentrated is vacuous. Either the tokenizer is too narrow (train the tokenizer longer: python -m "
            "train beit_tokenizer) or the split is too small, since the estimate is limited by the split size: "
            f"{usage.n_codes} positions cannot show more than {usage.n_codes} codes (raise data.max_samples)"
        )
    return usage


def epoch_zero_val_loss(sidecar_path: Any, key: str = "loss") -> float:
    """The untrained model's ``val_<key>`` as the fit sidecar holds it; see the module contract."""
    # DECISION plan-2026-11-12T015747-46e5318f/D-009
    # The epoch-zero term of the bar is read from the SIDECAR, always, and never from an attribute the first
    # process set: a resume (and a reporting-only resume) never calls `initial_loss_check`, so the attribute is
    # empty there, and re-evaluating the weights a resume restored would measure the trained model, not the
    # untrained one. Do NOT cache it on the trainer "to save a read".
    state = read_fit_state(sidecar_path)
    initial = state.get("initial")
    metrics = initial.get("metrics") if isinstance(initial, dict) else None
    loss = metrics.get(key) if isinstance(metrics, dict) else None
    if isinstance(loss, bool) or not isinstance(loss, (int, float)):
        raise ValueError(
            f"the epoch-zero val_{key} is not in {sidecar_path}: the fit sidecar holds no initial.metrics.{key}, so the "
            "success bar cannot be cut (a run writes it before its first epoch)"
        )
    return float(loss)


# ---------------------------------------------------------------------
# frozen discrete visual tokenizer (stage 0 -> stage 1); moved here from ``train.beit.common`` (deleted, plan 0cf2bb0d)
# ---------------------------------------------------------------------

def load_frozen_tokenizer(
        path: str,
        expected_grid: Sequence[int],
        image_shape: Sequence[int],
        custom_objects: Optional[dict] = None,
) -> Callable[[Any], Any]:
    """Load a stage-0 VQ-VAE tokenizer, freeze it, and verify its code grid.

    The returned callable maps a BATCHED image tensor ``(B, H, W, C)`` to integer code
    ids ``(B, gh, gw)`` via :meth:`VQVAERotationTrick.encode_to_indices`. The BEiT MIM
    map function wants an UNBATCHED image, so wrap it at the call site::

        tokenizer_fn = load_frozen_tokenizer(path, (14, 14), (224, 224, 3))
        map_fn = make_beit_mim_map_fn(
            tokenizer_fn=lambda img: tokenizer_fn(img[None])[0],
            grid_size=(14, 14),
        )

    Every failure here is a LOUD raise, never a warning. A tokenizer whose code grid does
    not line up with the encoder's patch grid produces a finite, plausible, completely
    wrong MIM loss: every target would be read from the wrong spatial position with no
    error anywhere in the pipeline.

    The grid is verified by an ACTUAL forward pass at the caller's ``image_shape``, not
    derived from ``expected_grid`` and the tokenizer's own ``downsample_factor``. Deriving
    it would make the check self-referential — it would agree with the implementation by
    construction and could never fail.

    Args:
        path: Path to a ``.keras`` file saved from a :class:`VQVAERotationTrick`.
        expected_grid: The ``(gh, gw)`` code grid the caller requires — i.e. the BEiT
            encoder's patch grid ``(H // patch_h, W // patch_w)``.
        image_shape: The ``(H, W, C)`` image shape the trainer will actually feed. The
            probe runs at this shape; a tokenizer that only produces ``expected_grid`` at
            some OTHER resolution is rejected.
        custom_objects: Forwarded to ``keras.models.load_model``.

    Returns:
        A callable ``(B, H, W, C) -> (B, gh, gw)`` int code ids. The frozen model itself
        is attached as the ``.model`` attribute of the returned callable, so a caller (or
        a test) can inspect ``fn.model.trainable`` without reaching into a closure.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If ``path`` is not a ``.keras`` file, or ``expected_grid`` /
            ``image_shape`` are malformed, or the tokenizer's code grid at
            ``image_shape`` differs from ``expected_grid``.
        TypeError: If the loaded object is not a :class:`VQVAERotationTrick`.
    """
    # DECISION plan-2026-12-02T123554-0cf2bb0d/D-017
    # Imported HERE, not at module level: ``depth_run``, the dino and the detection tasks import this module and need no
    # VQ-VAE. Do NOT hoist it "to match the other imports"; it must still run BEFORE ``keras.models.load_model`` below, which
    # needs the class registered to rebuild the checkpoint.
    from dl_techniques.models.vision.vq_vae_rotation.model import VQVAERotationTrick

    if not os.path.exists(path):
        raise FileNotFoundError(f"Tokenizer checkpoint not found: {path}")
    if not str(path).endswith(".keras"):
        raise ValueError(
            f"load_frozen_tokenizer only supports .keras files; got {path!r}. "
            "Re-save the stage-0 tokenizer via model.save('path.keras')."
        )

    expected_grid = tuple(int(v) for v in expected_grid)
    if len(expected_grid) != 2 or expected_grid[0] <= 0 or expected_grid[1] <= 0:
        raise ValueError(
            f"expected_grid must be a positive 2-sequence (gh, gw), got {expected_grid}"
        )
    image_shape = tuple(int(v) for v in image_shape)
    if len(image_shape) != 3 or any(v <= 0 for v in image_shape):
        raise ValueError(
            f"image_shape must be a positive 3-sequence (H, W, C), got {image_shape}"
        )

    tokenizer = keras.models.load_model(path, custom_objects=custom_objects)

    # A plain `.keras` load happily returns whatever was saved. A Sequential, a
    # classifier, or a plain VQ-VAE with a different API would fail LATER, inside the
    # tf.data graph, with an AttributeError nobody can trace back to here.
    if not isinstance(tokenizer, VQVAERotationTrick):
        raise TypeError(
            f"{path!r} holds a {type(tokenizer).__name__}, not a VQVAERotationTrick. "
            "The BEiT MIM target is the code id of a vector-quantized tokenizer; only a "
            "VQVAERotationTrick checkpoint (stage 0, `python -m train beit_tokenizer`) is accepted."
        )

    tokenizer.trainable = False

    # The probe both VERIFIES the grid and builds the model eagerly, which matters: the
    # returned callable runs inside a tf.data graph, and a lazily-built sub-layer would
    # create its variables there.
    probe = np.zeros((1,) + image_shape, dtype="float32")
    try:
        code_ids = tokenizer.encode_to_indices(probe)
    except ValueError as exc:
        # MEASURED: an auto-built VQVAERotationTrick pins its encoder's `InputSpec` to
        # the `input_shape` it was constructed with, so a different resolution does not
        # merely produce a different grid -- it REFUSES the call with `Input 0 of layer
        # "vqvae_rotation_encoder" is incompatible ...`, a message naming neither this
        # checkpoint nor what to do about it.
        raise ValueError(
            f"Tokenizer {path!r} cannot encode an image of shape {image_shape}: {exc}. "
            "The stage-0 tokenizer was auto-built at a FIXED input shape; retrain it at "
            "the trainer's image size, or run the trainer at the tokenizer's."
        ) from exc
    actual_grid = tuple(int(v) for v in keras.ops.shape(code_ids)[1:])

    if actual_grid != expected_grid:
        raise ValueError(
            f"Tokenizer code-grid mismatch: {path!r} produces a {actual_grid} code grid "
            f"at image_shape={image_shape} (downsample_factor="
            f"{tokenizer.downsample_factor}), but the BEiT encoder's patch grid is "
            f"{expected_grid}. Training would read every MIM target from the wrong "
            "spatial position and still produce a finite, plausible loss. Retrain the "
            "tokenizer at a downsample_factor that lands on the patch grid, or change "
            "the encoder's patch_size / image_size to match."
        )

    logger.info(
        f"frozen tokenizer: {path} -> grid {actual_grid} at image_shape={image_shape}, "
        f"codebook={tokenizer.num_embeddings}, embedding_dim={tokenizer.embedding_dim}, "
        f"downsample_factor={tokenizer.downsample_factor}, "
        f"trainable={tokenizer.trainable}"
    )

    def tokenize(images: Any) -> Any:
        """Map a BATCHED image tensor to ``(B, gh, gw)`` int code ids."""
        return tf.cast(tokenizer.encode_to_indices(images), tf.int32)

    # Exposed so callers/tests can assert on the frozen model without a closure hack.
    tokenize.model = tokenizer  # type: ignore[attr-defined]
    tokenize.grid_size = actual_grid  # type: ignore[attr-defined]
    return tokenize


# ---------------------------------------------------------------------
# energy trace probe; moved here from ``train.energy_transformer.common`` (deleted, plan 0cf2bb0d)
# ---------------------------------------------------------------------

class EnergyTraceCallback(keras.callbacks.Callback):
    """Log the ET block's energy descent trace, OUT OF GRAPH, once per epoch.

    Invariant I5 (H4): the ``(B, T+1)`` energy trace is float32 by design and must NEVER be
    consumed by a graph layer -- under ``mixed_float16`` a default-policy head would autocast
    an O(-1e5) trace down to fp16 and overflow it to inf/nan. The models therefore refuse a
    ``return_energy=True`` backbone outright (D-010), and the trace is read HERE instead: a
    separate PROBE backbone is rebuilt from the live backbone's config with
    ``return_energy=True``, its weights are re-synced from the live model, and it is called on
    one fixed validation batch. The training graph is untouched (``return_energy=True`` costs
    ~1.28x on the graph path; this costs one forward pass per epoch).

    **The weight re-sync is load-bearing and happens EVERY epoch.** A probe whose weights are
    not re-synced logs a stale, plausible, WRONG trace -- a silent lie that looks exactly like
    a real one. The guard is that the epoch-2 trace must DIFFER from the epoch-1 trace.

    Args:
        probe_inputs: One fixed batch of model inputs -- ``(image, input_mask)`` for the MIM
            model, ``image`` for the classifier. Held for the whole run so the traces are
            comparable across epochs.
        csv_path: Where to write the per-epoch trace.
        backbone_attr: Attribute on ``self.model`` holding the live backbone.
        skip_header_if_file_exists: ``False`` (the default, both legacy trainers) writes the header on
            this callback's first epoch, whatever the file holds. ``True`` (a resumed run, whose new
            process holds a new callback on the file the earlier process wrote) writes no header when
            the file already holds something, so the file keeps its one header; an empty or missing
            file still gets one.
        as_figure: ``False`` (the default; the legacy trainers and the pretrain task) lets an error of the probe
            propagate and leaves Python's ``random`` state wherever the probe moved it. ``True`` (the classification
            task's figure) logs an error as a warning and never raises into the fit, and puts Python's ``random``
            state back after every epoch's probe.
    """

    def __init__(
            self,
            probe_inputs: Any,
            csv_path: str,
            backbone_attr: str = "backbone",
            skip_header_if_file_exists: bool = False,
            as_figure: bool = False,
    ) -> None:
        super().__init__()
        self.as_figure = bool(as_figure)
        self.probe_inputs = probe_inputs
        self.csv_path = str(csv_path)
        self.backbone_attr = backbone_attr
        self.skip_header_if_file_exists = bool(skip_header_if_file_exists)
        self._header_written = False

    def _build_probe(self, live_backbone: keras.Model) -> keras.Model:
        """Rebuild the backbone from its config with the energy readout enabled."""
        config = dict(live_backbone.get_config())
        config["return_energy"] = True
        probe = live_backbone.__class__.from_config(config)
        probe.build((None,) + tuple(live_backbone.input_shape_config))
        return probe

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if not self.as_figure:
            self._write_trace(epoch)
            return
        # DECISION plan-2026-12-02T123554-0cf2bb0d/D-021
        # As a FIGURE the probe must not move the run it draws. `_build_probe` makes fresh layers, and every initializer
        # with no seed draws one from Python's global `random` (measured: the state differs after one build), so the
        # state is put back after each probe. Do NOT reuse one probe across epochs to avoid the draw: the per-epoch
        # rebuild plus the weight re-sync is what keeps the trace honest (see the class docstring). An error is a
        # logged warning here, never a raise into `fit`.
        python_state = random.getstate()
        try:
            self._write_trace(epoch)
        except Exception as exc:  # noqa: BLE001 - a figure must not fail the run
            logger.warning(f"energy trace (epoch {epoch}) failed: {type(exc).__name__}: {exc}")
        finally:
            random.setstate(python_state)

    def _write_trace(self, epoch: int) -> None:
        """Probe the live backbone on the fixed batch and append the epoch's row; see the class docstring."""
        live_backbone = getattr(self.model, self.backbone_attr, None)
        if live_backbone is None:
            raise AttributeError(
                f"EnergyTraceCallback: model {type(self.model).__name__} has no "
                f"'{self.backbone_attr}' attribute; cannot build the energy probe."
            )

        probe = self._build_probe(live_backbone)
        # Re-synced EVERY epoch. Skipping this is the stale-probe failure mode.
        probe.set_weights(live_backbone.get_weights())

        _, energies = probe(self.probe_inputs, training=False)
        # Out of graph, immediately: numpy from here on. Nothing downstream ever sees a tensor.
        trace = np.asarray(keras.ops.convert_to_numpy(energies))
        # The trace's OWN dtype (float32 by the block's design, even under mixed_float16) --
        # logged before any cast, so the log cannot manufacture a dtype the tensor never had.
        trace_dtype = trace.dtype
        per_step = trace.astype(np.float64).mean(axis=0)  # (T+1,)

        Path(self.csv_path).parent.mkdir(parents=True, exist_ok=True)
        # DECISION plan-2026-11-12T015747-46e5318f/D-010
        # The header of a RESUMED run is already in the file the earlier process wrote. Do NOT dedupe
        # by reading the file back after the fact, and do NOT make the skip the default: the legacy
        # trainers start a fresh run directory and rely on the header being written. Decide here,
        # before the append opens the file, and only on a non-empty file (a kill between the create
        # and the first write leaves an empty one, which still needs its header).
        if self.skip_header_if_file_exists and not self._header_written:
            csv_file = Path(self.csv_path)
            if csv_file.exists() and csv_file.stat().st_size > 0:
                self._header_written = True
        with open(self.csv_path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if not self._header_written:
                writer.writerow(["epoch"] + [f"step_{i}" for i in range(per_step.shape[0])])
                self._header_written = True
            writer.writerow([epoch] + [f"{v:.6f}" for v in per_step.tolist()])

        finite = bool(np.all(np.isfinite(per_step)))
        max_rise = float(np.max(np.diff(per_step))) if per_step.shape[0] > 1 else 0.0
        logger.info(
            f"energy trace (epoch {epoch}, dtype={trace_dtype}): "
            f"E_0={per_step[0]:.4f} -> E_T={per_step[-1]:.4f} "
            f"(delta={per_step[-1] - per_step[0]:+.4f}, finite={finite}, max_rise={max_rise:+.3e})"
        )
        if not finite:
            logger.warning("energy trace contains non-finite values -- the descent has diverged")
