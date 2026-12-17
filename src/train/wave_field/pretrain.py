"""WaveFieldLLM Pre-training Script with Causal Language Modeling.

Pre-trains a WaveFieldLLM decoder on a text dataset using next-token
prediction (causal LM). Mirrors :mod:`train.gpt2.pretrain` so the only
training-side differences between GPT-2 and WaveFieldLLM are the model class
and the optional ``--field-size`` and ``--coupling-probability-type`` flags.

Usage::

    # TFDS smoke run on GPU 1
    python -m train.wave_field.pretrain --gpu 1 --variant tiny \
        --dataset-source tfds --dataset-name imdb_reviews --max-samples 64 \
        --epochs 1 --batch-size 2 --max-seq-length 32

    # Wikipedia full pre-training (GPU 0)
    python -m train.wave_field.pretrain --gpu 0 --variant small --epochs 3

    # Resume from checkpoint
    python -m train.wave_field.pretrain --resume results/.../checkpoints/step_0050000.keras
"""

import os
import glob
import argparse
from dataclasses import dataclass, replace
from typing import Callable, Optional, Tuple, Union

import keras
import numpy as np
import tensorflow as tf

from train.common import (
    setup_gpu,
    set_seeds,
    save_config_json,
    save_training_history_json,
)
from train.common import StepCheckpointCallback, GenerationProbeCallback
from train.common.evaluation import generate_training_curves
from train.common.nlp import (
    create_tokenizer,
    create_warmup_lr_schedule,
    create_nlp_callbacks,
    augment_probe_results,
)
from train.common.clm_pretrain import (
    ClmPretrainConfig,
    extract_step_from_checkpoint,
    create_clm_loss_fn,
    load_train_val_datasets,
    load_tfds_clm_datasets,
    load_hf_clm_datasets,
    make_clm_steps_per_epoch,
)
from dl_techniques.models.language.wave_field.model import (
    WaveFieldLLM,
    WaveFieldDecoderBlock,
)
from dl_techniques.layers.attention.wave_field_attention import (
    WaveFieldAttention,
)
from dl_techniques.layers.activations.probability_output import (
    FREE_WEIGHT_PROBABILITY_TYPES,
)
from dl_techniques.initializers.identity_plus_noise import (
    IdentityPlusNoise,
)
from dl_techniques.models.common.lm_pretraining.clm import CausalLanguageModel
from dl_techniques.utils.logger import logger
from dl_techniques.utils.weight_transfer import read_checkpoint_config
from dl_techniques.losses import MaskedCausalLMLoss, FocalCausalLMLoss

# DECISION plan-2026-08-12T123743-e798a9e1/D-011
# Backwards-compatible aliases for the private spellings these six functions had
# while they lived in this module -- plain assignments, so they are the SAME
# objects and not copies (the general rule is decisions.md D-010).
# WHAT NOT TO DO: do NOT delete `_extract_step_from_checkpoint`. This file calls
# it under that name (in `_resolve_resume` and in `train_wave_field_llm`), so it
# is live code, and it is additionally this module's public import surface for
# anything written against the pre-consolidation spelling (D-010).
# HISTORY, so the next reader is not confused by an older comment: the alias was
# originally justified by a cross-module importer -- `train.wave_field.train_memory`
# did `from train.wave_field.pretrain import _extract_step_from_checkpoint`, was
# later repointed at `train.common.clm_pretrain` directly, and was then DELETED
# outright on user instruction (2026-08-13; last present at commit 9f3208319).
# That importer is gone; the in-file call sites and the D-010 rule are not.
# See decisions.md D-011 (and D-010 for the alias-block rule it specializes).
_extract_step_from_checkpoint = extract_step_from_checkpoint
create_loss_fn = create_clm_loss_fn
_load_tfds_datasets = load_tfds_clm_datasets
_load_hf_datasets = load_hf_clm_datasets
_make_steps_per_epoch = make_clm_steps_per_epoch


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------


# DECISION plan-2026-08-13T091555-230c101d/D-011
# `field_size` used to be declared 6th, between `num_heads` and `dropout_rate`.
# Dataclass inheritance appends subclass-only fields AFTER the inherited ones,
# so it is now LAST. That is a positional-construction contract change and it
# was accepted deliberately: measured 2026-08-13, this class is constructed by
# KEYWORD at every site in the repo (`_config_from_args` here, and
# `SOTrainingConfig(**vars(base), ...)` for the gpt2 sibling), so no caller is
# sensitive to it.
# WHAT NOT TO DO: do NOT "restore" the old position by re-declaring
# `field_size` in the base class. It is WaveField-specific -- `train.gpt2`
# has no such concept -- and putting it in the base would add a dead field to
# every GPT-2 config, which is the exact defect class
# `tests/test_train/test_config_fields_are_live.py` exists to catch.
# See decisions.md D-011.
@dataclass
class TrainingConfig(ClmPretrainConfig):
    """Configuration for WaveFieldLLM CLM pre-training.

    Inherits the 43 shared CLM fields from
    :class:`train.common.clm_pretrain.ClmPretrainConfig` -- the single
    definition also used by :mod:`train.gpt2.pretrain` -- and adds only what is
    WaveField-specific.
    """

    # Paths
    save_dir: str = "results/wave_field_llm_pretrain"

    # Model (WaveField-specific). `field_size` stays the last field.
    # None is softmax on a fresh run and the checkpoint's own type on a resume.
    coupling_probability_type: Optional[str] = None
    field_size: Optional[int] = None  # None -> 2 * max_seq_length per variant


# ---------------------------------------------------------------------
# Model creation & resume
# ---------------------------------------------------------------------


def load_model_from_checkpoint(
    path: str,
) -> Tuple[Union[WaveFieldLLM, CausalLanguageModel], int]:
    """Load a WaveFieldLLM model from a ``.keras`` checkpoint.

    A checkpoint saved before this trainer migrated onto
    ``CausalLanguageModel`` deserializes as a bare ``WaveFieldLLM``; one saved
    after deserializes as the ``CausalLanguageModel`` wrapper. Both support
    ``fit()``/``count_params()``, which is all this trainer calls on the
    return value.
    """
    logger.info(f"Resuming from checkpoint: {path}")
    model = keras.models.load_model(
        path,
        # All six classes auto-register via @register_dl_technique;
        # listing them defensively protects against import-order surprises.
        # Keys are the Keras REGISTERED names
        # (`"dl_techniques.models.wave_field.model>WaveFieldLLM"`, ...; resolved
        # 2026-08-29 with get_registered_name, not copied from any doc),
        # derived rather than hard-coded: a bare class-name key can never
        # match, because `get_registered_name` returns the PACKAGE-qualified
        # name that the archive actually stores.
        custom_objects={
            keras.saving.get_registered_name(cls): cls
            for cls in (
                MaskedCausalLMLoss,
                FocalCausalLMLoss,
                WaveFieldLLM,
                WaveFieldDecoderBlock,
                WaveFieldAttention,
                IdentityPlusNoise,
            )
        },
    )
    step = _extract_step_from_checkpoint(path)
    logger.info(
        f"Loaded model: {model.count_params():,} params, "
        f"resumed at step {step:,}"
    )
    return model, step


def _resolve_model_flags(config: TrainingConfig) -> TrainingConfig:
    """Resolve the coupling type and refuse model flags a resume cannot honour.

    A resumed run trains the checkpoint's model, so each field checked here must
    be unset or equal to the checkpoint's value. Only the archive's
    ``config.json`` is read: no model is loaded and nothing is written.

    :param config: The run config, from the command line or built in Python.
    :return: ``config`` with ``coupling_probability_type`` set to that of the
        model the run will train (left unset if the checkpoint is unreadable).
    :raises ValueError: If a checked field differs from the checkpoint's value, or
        is set while no ``WaveFieldLLM`` config can be read from the checkpoint.
    """
    default_type = "softmax"
    if not config.resume_from:
        if config.coupling_probability_type is None:
            return replace(config, coupling_probability_type=default_type)
        return config

    archive = read_checkpoint_config(config.resume_from)
    if archive.get("class_name") == "CausalLanguageModel":
        archive = archive.get("config", {}).get("backbone", {})
    saved = {}
    if archive.get("class_name") == "WaveFieldLLM":
        # A checkpoint saved before the argument existed has no key: it is softmax.
        saved = {"coupling_probability_type": default_type, **archive["config"]}

    refused = []
    for flag, asked, key in (
        ("--coupling-probability-type", config.coupling_probability_type,
         "coupling_probability_type"),
        ("--num-layers", config.num_layers, "depth"),
        ("--num-heads", config.num_heads, "num_heads"),
        ("--field-size", config.field_size, "field_size"),
    ):
        if asked is None:
            continue
        if not saved:
            refused.append(f"{flag}: no WaveFieldLLM config could be read to check it")
        elif asked != saved.get(key):
            refused.append(
                f"{flag}: asked for {asked!r}, the checkpoint has {saved.get(key)!r}"
            )
    if refused:
        raise ValueError(
            f"--resume {config.resume_from} trains the checkpoint's own model:\n  "
            + "\n  ".join(refused)
            + "\nLeave these flags out to resume, or drop --resume to train a new model."
        )
    return replace(
        config, coupling_probability_type=saved.get("coupling_probability_type"),
    )


def create_wave_field_llm_model(config: TrainingConfig) -> CausalLanguageModel:
    """Create and build a WaveFieldLLM model, wrapped in ``CausalLanguageModel``.

    WaveFieldLLM's own ``call()`` already bakes its tied/untied head and
    returns a dict (``{"logits": ..., "last_hidden_state": ...}``), so the
    wrapper is constructed with ``skip_head=True, output_key="logits"`` --
    WaveFieldLLM's already-correct head is reused unchanged, never rebuilt.
    ``pre_shifted=True`` matches ``preprocess_clm_dataset``'s
    ``(input_ids, labels)`` packed-CLM contract. See
    ``lm_pretraining/clm.py`` module docstring for the full flag
    contract.
    """
    logger.info(f"Creating WaveFieldLLM-{config.model_variant.upper()}...")

    variant_kwargs = dict(
        vocab_size=config.vocab_size,
        max_seq_len=config.max_seq_length,
        dropout_rate=config.dropout_rate,
        attention_dropout_rate=config.attention_dropout_rate,
        tie_word_embeddings=config.tie_word_embeddings,
    )
    if config.coupling_probability_type is not None:
        variant_kwargs["coupling_probability_type"] = config.coupling_probability_type
    if config.num_layers is not None:
        variant_kwargs["depth"] = config.num_layers
    if config.num_heads is not None:
        variant_kwargs["num_heads"] = config.num_heads
    if config.field_size is not None:
        variant_kwargs["field_size"] = config.field_size

    wave_field_model = WaveFieldLLM.from_variant(config.model_variant, **variant_kwargs)

    # DECISION plan-2026-09-13T052422-19022ba2/D-008: causality_tolerance=0.0
    # (the CausalLanguageModel default) raises HERE for every WaveFieldLLM
    # configuration this step tried, including field_size=2*max_seq_len --
    # the model's own docstring's measured "clean" ratio. WaveFieldAttention's
    # FFT damped-wave convolution is causal on the field grid, not exactly on
    # tokens: its own docstring (layers/attention/wave_field_attention.py)
    # and the model docstring above both document an irreducible float32
    # noise floor even at a "clean" ratio, distinct from a genuine leak by
    # ~2-3 orders of magnitude. Measured with THIS probe's own methodology
    # (batch=2, seq_len=8, past-position hidden-state delta) before choosing
    # this value: the tiny variant's default ratio (field_size=1024,
    # max_seq_len=512, the model docstring's ratio=2.00 "clean" row) gives
    # 1.19e-06; the model docstring's own documented ratio=0.50 "leaks" row
    # (field_size=16, max_seq_len=32) gives 4.53e-04 under the identical
    # probe -- a ~380x separation. 1e-5 sits about 8x above the measured
    # clean floor and ~45x below the measured leak, so a genuine leak still
    # raises.
    # WHAT NOT TO DO: do not silently pass verify_causality=False instead --
    # that would stop checking a real leak at OTHER (field_size, max_seq_len)
    # pairs a future config change might select, per the model docstring's
    # own warning that leak is non-monotone in the ratio and must be
    # re-measured after any change to either value. See decisions.md D-008.
    model = CausalLanguageModel(
        backbone=wave_field_model,
        vocab_size=config.vocab_size,
        skip_head=True,
        output_key="logits",
        pre_shifted=True,
        loss_fn=create_loss_fn(config),
        verify_causality=True,
        causality_tolerance=1e-5,
    )

    # Build with a dummy forward pass on the WRAPPER (not the bare backbone):
    # forces head resolution and runs the causality probe eagerly, before
    # `fit()` traces `train_step` (same lazy-build-in-traced-train_step
    # reason mamba/zamba2/gpt2 needed this -- D-008 of the prior plan).
    dummy = np.random.randint(
        0, config.vocab_size,
        size=(1, max(1, config.max_seq_length - 1)),
    ).astype("int32")
    model(dummy, training=False)

    logger.info(f"WaveFieldLLM model: {model.count_params():,} parameters")
    return model


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------


def compile_model(
    model: CausalLanguageModel,
    config: TrainingConfig,
    steps_per_epoch: int,
) -> None:
    """Compile WaveFieldLLM with AdamW, warmup + cosine decay.

    No ``loss=``/``metrics=`` is passed: ``CausalLanguageModel`` computes and
    reports its own ``loss``/``accuracy``/``perplexity`` via its hand-rolled
    ``train_step``/``test_step`` (the ``loss_fn=create_loss_fn(config)``
    passed at construction in ``create_wave_field_llm_model`` is what selects
    ce/focal/label-smoothing) -- a compiled ``loss=``/``metrics=`` here would
    be unused dead configuration, matching gpt2/zamba2's already-migrated
    convention.
    """
    lr_schedule = create_warmup_lr_schedule(
        config.learning_rate,
        config.num_epochs,
        steps_per_epoch,
        config.warmup_ratio,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=lr_schedule,
            weight_decay=config.weight_decay,
            clipnorm=1.0,
        ),
    )
    logger.info(
        f"Compiled: AdamW, peak_lr={config.learning_rate}, "
        f"wd={config.weight_decay}"
    )


def train_wave_field_llm(
    config: TrainingConfig,
    model_factory: Callable[[TrainingConfig], CausalLanguageModel] = create_wave_field_llm_model,
) -> Tuple[CausalLanguageModel, keras.callbacks.History]:
    """Run WaveFieldLLM CLM pre-training."""
    # DECISION plan-2026-12-17T064646-e42d5256/D-001: a refused resume must leave nothing
    # behind, so this runs first, on the checkpoint's config.json. Do NOT move it down to
    # compare against the loaded model: by then save_dir exists and the datasets are loaded.
    config = _resolve_model_flags(config)

    logger.info("=" * 60)
    logger.info("WaveFieldLLM Causal LM Pre-training")
    logger.info("=" * 60)

    set_seeds(config.seed)
    os.makedirs(config.save_dir, exist_ok=True)

    preprocessor = create_tokenizer(
        config.encoding_name,
        config.max_seq_length,
        config.cls_token_id,
        config.sep_token_id,
        config.pad_token_id,
        config.mask_token_id,
    )

    initial_step = (
        _extract_step_from_checkpoint(config.resume_from)
        if config.resume_from else 0
    )
    data_seed = config.seed + initial_step

    train_dataset, val_dataset, n_train_articles = load_train_val_datasets(
        config, preprocessor, data_seed=data_seed, wrap_for_dict_output=False,
    )

    steps_per_epoch = _make_steps_per_epoch(config, n_train_articles, train_dataset)

    if config.resume_from:
        model, initial_step = load_model_from_checkpoint(config.resume_from)
    else:
        model = model_factory(config)

    compile_model(model, config, steps_per_epoch)

    callbacks, results_dir = create_nlp_callbacks(
        model_name=f"WaveFieldLLM-{config.model_variant}",
        results_dir_prefix="wave_field_llm_pretrain",
        include_analyzer=False,
    )
    save_config_json(config, results_dir)
    callbacks.append(StepCheckpointCallback(
        save_dir=results_dir,
        save_every_steps=config.checkpoint_every_steps,
        analyze_every_steps=config.analyze_every_steps,
        max_checkpoints=config.max_checkpoints,
        model_name=f"WaveFieldLLM-{config.model_variant}",
        initial_step=initial_step,
    ))

    # Generation probe context window: model's max - 1 keeps room for the
    # next token. For the smoke variant (max_seq_len=32) this means 31.
    # Common GenerationProbeCallback owns suppression/sampling/decode; the
    # closure supplies ONLY the next-position logits vector from the unpadded
    # ctx (variable-length, no padding; divide-mode rep penalty). Copy B's old
    # `context_window=` maps to `ctx_length=`.
    # `model` is now the CausalLanguageModel wrapper: `output_key="logits"`
    # already extracts the tensor inside `_backbone_forward`, so `call()`
    # returns the logits tensor directly (no `["logits"]` indexing) -- see
    # `lm_pretraining/clm.py:_backbone_forward`.
    probe_ctx = max(1, config.max_seq_length - 1)
    probe_cb = GenerationProbeCallback(
        logits_fn=lambda ctx: model(ctx, training=False)[0, -1, :].numpy(),
        repetition_penalty_mode="divide",
        ctx_length=probe_ctx,
        probe_every_steps=config.checkpoint_every_steps,
        prompts=config.probe_prompts,
        encoding_name=config.encoding_name,
        max_tokens=config.probe_max_tokens,
        temperature=config.probe_temperature,
        top_p=config.probe_top_p,
        repetition_penalty=config.probe_repetition_penalty,
        save_dir=results_dir,
        initial_step=initial_step,
    )
    probe_cb._post_generate_hook = augment_probe_results
    callbacks.append(probe_cb)

    logger.info(
        f"Starting training: source={config.dataset_source}, "
        f"steps_per_epoch~{steps_per_epoch:,}, "
        f"batch_size={config.batch_size}"
    )
    # DECISION plan-2026-10-14T062616-81938e81/D-265
    # The train stream is repeated and the epoch is `steps_per_epoch` (the TFDS
    # stream's counted batch count, or the Wikipedia estimate). Do NOT go back
    # to fit(train_dataset) with no steps: the packed stream had UNKNOWN
    # cardinality and a static batch axis, so in a non-XLA step every logged
    # loss and metric was n/(n+1) of the mean; a Wikipedia stream is too large
    # to count.
    history = model.fit(
        train_dataset.repeat(),
        epochs=config.num_epochs,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        validation_data=val_dataset,
        verbose=1,
    )
    logger.info("Training completed!")
    save_training_history_json(history, results_dir)

    generate_training_curves(history, results_dir)

    if "val_loss" in history.history:
        best_epoch = tf.argmin(history.history["val_loss"]).numpy()
        logger.info(
            f"Best epoch: {best_epoch + 1} "
            f"(val_loss: {history.history['val_loss'][best_epoch]:.4f})"
        )

    return model, history


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="WaveFieldLLM Causal LM Pre-training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Hardware
    p.add_argument("--gpu", type=int, default=None, help="GPU device index")

    # Model
    p.add_argument(
        "--variant", type=str, default="small",
        choices=list(WaveFieldLLM.MODEL_VARIANTS.keys()),
        help="WaveFieldLLM model variant",
    )
    p.add_argument("--num-layers", type=int, default=None,
                    help="Override number of decoder blocks")
    p.add_argument("--num-heads", type=int, default=None,
                    help="Override number of attention heads")
    p.add_argument(
        "--field-size", type=int, default=None,
        help="Override wave field grid resolution (default: variant-defined "
             "or 2 * max_seq_length).",
    )
    p.add_argument(
        "--tie-word-embeddings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tie LM head to token embeddings",
    )
    p.add_argument(
        "--coupling-probability-type", type=str, default=None,
        choices=list(FREE_WEIGHT_PROBABILITY_TYPES),
        help="How each block reads its head-coupling weight as probabilities: "
             "a softmax of logits, or square-root coordinates held on a sphere. "
             "Unset is softmax on a fresh run and the checkpoint's own on --resume. "
             "With square_root_simplex, AdamW weight decay shrinks the "
             "coordinates uniformly and the sphere projection undoes it, so "
             "decay does not act on the coupling probabilities.",
    )

    # Training
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=3e-4)

    # Loss
    p.add_argument(
        "--loss-type", type=str, default="ce",
        choices=["ce", "focal"],
    )
    p.add_argument("--focal-gamma", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)

    # Data source
    p.add_argument(
        "--dataset-source", type=str, default="huggingface",
        choices=["tfds", "huggingface"],
    )
    p.add_argument("--dataset-name", type=str, default="imdb_reviews")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--hf-cache-dir", type=str,
                    default="/media/arxwn/data0_4tb/datasets/wikipedia")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument(
        "--min-article-length", type=int, default=0,
        help="HF Wikipedia char-length filter. 0 = no filter (recommended "
             "for packed CLM).",
    )
    p.add_argument(
        "--shuffle-shards", type=int, default=4,
        help="HF Wikipedia parallel tokenization shards. 1 = single-thread, "
             "deterministic.",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Global seed. On --resume, data seed is shifted by initial_step.",
    )

    # Checkpointing
    p.add_argument("--checkpoint-every-steps", type=int, default=25000)
    p.add_argument("--analyze-every-steps", type=int, default=50000,
                    help="0 to disable")
    p.add_argument("--max-checkpoints", type=int, default=3)
    p.add_argument(
        "--steps-per-epoch", type=int, default=None,
        help="Override LR-schedule horizon.",
    )

    # Resume
    p.add_argument(
        "--resume", type=str, default=None,
        help="Path to .keras checkpoint to resume from. The checkpoint's model is "
             "trained: --num-layers, --num-heads, --field-size and "
             "--coupling-probability-type are refused if they differ from it.",
    )

    # Output
    p.add_argument("--save-dir", type=str,
                    default="results/wave_field_llm_pretrain")

    return p


def _config_from_args(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        model_variant=args.variant,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        field_size=args.field_size,
        tie_word_embeddings=args.tie_word_embeddings,
        coupling_probability_type=args.coupling_probability_type,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        learning_rate=args.learning_rate,
        loss_type=args.loss_type,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        dataset_source=args.dataset_source,
        dataset_name=args.dataset_name,
        max_samples=args.max_samples,
        hf_cache_dir=args.hf_cache_dir,
        max_train_samples=args.max_train_samples,
        val_fraction=args.val_fraction,
        min_article_length=args.min_article_length,
        shuffle_shards=args.shuffle_shards,
        seed=args.seed,
        steps_per_epoch=args.steps_per_epoch,
        checkpoint_every_steps=args.checkpoint_every_steps,
        analyze_every_steps=args.analyze_every_steps,
        max_checkpoints=args.max_checkpoints,
        resume_from=args.resume,
        save_dir=args.save_dir,
    )


def main() -> None:
    args = _build_parser().parse_args()
    setup_gpu(gpu_id=args.gpu)

    config = _config_from_args(args)
    logger.info(
        f"Config: variant={config.model_variant}, "
        f"epochs={config.num_epochs}, batch={config.batch_size}, "
        f"lr={config.learning_rate}, loss={config.loss_type}, "
        f"source={config.dataset_source}, "
        f"field_size={config.field_size}"
    )

    train_wave_field_llm(config)


if __name__ == "__main__":
    main()
