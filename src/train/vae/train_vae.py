"""
Training script for Keras-compliant VAE with comprehensive visualizations.

Handles data loading, model creation, training, evaluation, and generates
per-epoch reconstructions and latent space visualizations.
"""

import os
import json
import math
import argparse
import keras
import matplotlib
import numpy as np
from typing import Optional, Sequence

matplotlib.use('Agg')
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------

from dl_techniques.datasets.vision.emnist import EMNIST_VARIANTS
from dl_techniques.utils.logger import logger
from dl_techniques.models.vision.vae.model import VAE, compile_vae, create_vae
from dl_techniques.layers.generative.sampling import Sampling, HypersphereSampling, VMFSampling

from train.common import (
    setup_gpu,
    create_base_argument_parser,
    create_callbacks,
    generate_training_curves,
    set_seeds,
    save_config_json,
    save_training_history_json,
)
from train.common.callbacks import LearningRateLogger
from train.common.classification_viz import TrainingDashboardCallback
from train.common.classification_data import (
    SplitArrays,
    load_emnist_split_arrays,
    load_split_arrays,
)
from train.vae.vae_figures import (
    gray_cmap,
    plot_class_cards,
    plot_kl_per_dimension,
    plot_reconstructions,
    render_final_figures,
)

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("viridis")

CUSTOM_OBJECTS = {"VAE": VAE, "Sampling": Sampling, "HypersphereSampling": HypersphereSampling, "VMFSampling": VMFSampling}

#: The EMNIST split a run takes when ``--emnist-variant`` is not given: the largest and the
#: richest of the six (697,932 train rows of 62 classes).
DEFAULT_EMNIST_VARIANT = "byclass"


def dataset_label(args) -> str:
    """The dataset's name for the run directory, the figures and the summary.

    ``emnist`` carries 62 classes and six splits under one name, so a run says which split it
    read: ``emnist_byclass``. Every other dataset keeps its own name.
    """
    if args.dataset == "emnist":
        return f"emnist_{args.emnist_variant or DEFAULT_EMNIST_VARIANT}"
    return args.dataset


def kl_warmup_start(args) -> int:
    """The 0-based epoch from which a warmup run may select its best weights, ``0`` when there is none.

    The selection window of a KL-warmup run is the FULL-BETA epochs: while the KL weight ramps, the
    same weights reconstruct better than they will once the regularizer bites, so a monitor that can
    see the ramp picks the least-regularized epoch it is offered (measured 2026-12-16: an arm with a
    10-epoch ramp had its best ``val_reconstruction_loss`` at epoch 1 and stopped there, and the
    checkpoint it reported was a one-epoch model). ``create_callbacks`` gives both the checkpoint and
    the early stopper this start, so the file and the count agree.
    """
    warmup = getattr(args, "kl_warmup_epochs", 0) or 0
    return int(warmup) if warmup > 0 else 0


def load_vae_data(args) -> SplitArrays:
    """The fit / selection / test arrays of ``args.dataset``, in [0, 1] ``float32``.

    The protocol the trainer has always had: selection (early stopping, the best checkpoint) is a
    held-out slice of TRAIN and the test split only scores the finished model and feeds the
    figures. EMNIST reads the prepared splits through
    :func:`train.common.classification_data.load_emnist_split_arrays`, which applies the SAME
    seeded cut as ``dl_techniques.datasets.vision.emnist.load_emnist``, so a run either way takes
    the same rows for one seed.

    :raises ValueError: ``--emnist-variant`` or ``--emnist-root`` beside another dataset (a flag
        that would do nothing), or a bad split option.
    :raises FileNotFoundError: The prepared EMNIST splits are absent; the message names the
        convert command.
    """
    if args.dataset == "emnist":
        return load_emnist_split_arrays(
            args.emnist_variant or DEFAULT_EMNIST_VARIANT, root=args.emnist_root, seed=args.seed)
    if args.emnist_variant is not None or args.emnist_root is not None:
        raise ValueError(
            "--emnist-variant and --emnist-root are read only with --dataset emnist (got "
            f"--dataset {args.dataset}); refusing rather than ignoring them")
    return load_split_arrays(args.dataset, seed=args.seed)


# ---------------------------------------------------------------------
# VAE-specific visualizations (domain-specific, stays local)
# ---------------------------------------------------------------------


def plot_reconstruction_comparison(
        original: np.ndarray, reconstructed: np.ndarray,
        save_path: str, epoch: Optional[int] = None, dataset: str = 'mnist',
) -> None:
    """Plot original vs reconstructed images."""
    n = min(10, len(original))
    fig, axes = plt.subplots(2, n, figsize=(n * 1.5, 3.8))
    cmap = gray_cmap(original)

    # Label each row once on the left (set_title over every cell melds the
    # bottom row's caption into the originals above it). Hide ticks/spines so
    # the ylabel reads as a clean row header without drawing a frame.
    row_labels = ('Original', 'Reconstructed')
    for row in range(2):
        imgs = original if row == 0 else np.clip(reconstructed, 0, 1)
        for i in range(n):
            ax = axes[row, i]
            ax.imshow(imgs[i].squeeze(), cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(row_labels[row], fontsize=10, fontweight='bold')

    where = f"{dataset} - epoch {epoch}" if epoch else f"{dataset} (best weights)"
    fig.suptitle(f'Reconstruction vs original: {where}', fontsize=14, fontweight='bold')
    # Explicit spacing: leave headroom for the suptitle and a real gap between
    # the two rows so labels never overlap the images.
    fig.subplots_adjust(top=0.88, hspace=0.15, wspace=0.05)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_latent_space(
        model: VAE, data: np.ndarray, labels: np.ndarray,
        save_path: str, epoch: Optional[int] = None, batch_size: int = 128,
) -> None:
    """Plot the latent space colored by class labels (any latent_dim).

    For latent_dim==2 the native 2 coordinates are used. For latent_dim>2 the
    coordinates are projected to 2D with PCA so the plot is always produced
    (the old `latent_dim != 2: return` guard silently emitted nothing for
    higher-dim runs). For hypersphere modes the plotted quantity is the
    ON-SPHERE direction (the real latent), not raw z_mean.
    """
    outputs = model.predict(data, batch_size=batch_size, verbose=0)
    z_mean = np.asarray(outputs['z_mean'])
    labels = labels.flatten() if labels.ndim > 1 else labels

    # DECISION plan_2026-06-04_7ff8ea8b/D-002: for hypersphere modes the decoder
    # consumes the ON-SPHERE latent z = radius * normalize(z_mean + eps); the raw
    # z_mean is the UNNORMALIZED mean and can have ||z_mean|| >> 4, so the old hard
    # [-4,4] clamp rendered a healthy direction-spread as a "collapsed point". Plot
    # the on-sphere direction u = z_mean/||z_mean|| (the REAL latent), NOT raw z_mean.
    is_sphere = str(model.sampling_type) in ("hypersphere", "vmf")
    if is_sphere:
        norm = np.linalg.norm(z_mean, axis=1, keepdims=True)
        coords = z_mean / np.maximum(norm, 1e-12)
        title_q = "on-sphere direction"
    else:
        coords = z_mean
        title_q = "z_mean"

    # DECISION plan_2026-06-04_7ff8ea8b/D-007: plot ANY latent_dim. dim==2 uses the
    # native coords (circle for hypersphere, autoscaled plane for gaussian); dim>2 is
    # projected to 2D via PCA so latent_space_per_epoch is populated for every run.
    if coords.shape[1] == 2:
        coords2 = coords
        xlabel, ylabel = "Latent Dim 1", "Latent Dim 2"
        lim = 1.3 if is_sphere else None
    else:
        from sklearn.decomposition import PCA
        coords2 = PCA(n_components=2).fit_transform(coords)
        xlabel, ylabel = "PCA-1", "PCA-2"
        title_q = f"{title_q}, PCA-2 of {coords.shape[1]}D"
        lim = None

    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(coords2[:, 0], coords2[:, 1], c=labels, cmap='viridis', s=5, alpha=0.7)
    plt.colorbar(scatter, ticks=np.arange(len(np.unique(labels)))).set_label('Class', rotation=270, labelpad=15)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    base = f'Latent Space [{title_q}]'
    plt.title(f'{base} - Epoch {epoch}' if epoch else f'Final {base}', fontweight='bold')
    if lim is not None:
        plt.xlim(-lim, lim)
        plt.ylim(-lim, lim)
        plt.gca().set_aspect('equal')
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_interpolation(
        model: VAE, data: np.ndarray, save_path: str,
        n_interp: int = 10, n_steps: int = 10,
        epoch: Optional[int] = None, dataset: str = 'mnist',
) -> None:
    """Plot interpolations between sample pairs in latent space."""
    indices = np.random.choice(len(data), size=n_interp * 2, replace=False)
    pairs = data[indices].reshape(n_interp, 2, *data.shape[1:])
    fig, axes = plt.subplots(n_interp, n_steps, figsize=(n_steps * 1.2, n_interp * 1.2))
    cmap = gray_cmap(data)

    for i, (img1, img2) in enumerate(pairs):
        z1 = model.predict(img1[np.newaxis], verbose=0)['z_mean']
        z2 = model.predict(img2[np.newaxis], verbose=0)['z_mean']
        for j, alpha in enumerate(np.linspace(0, 1, n_steps)):
            z = (1 - alpha) * z1 + alpha * z2
            recon = np.array(keras.ops.squeeze(model.decode(z)[0]))
            ax = axes[j] if n_interp == 1 else axes[i, j]
            ax.imshow(np.clip(recon, 0, 1), cmap=cmap)
            ax.axis('off')
            if i == 0:
                ax.set_title(f'α={alpha:.1f}', fontsize=8)

    where = f"{dataset} - epoch {epoch}" if epoch else f"{dataset} (best weights)"
    fig.suptitle(f'Latent interpolation: {where}', fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


class VisualizationCallback(keras.callbacks.Callback):
    """Generate per-epoch VAE visualizations."""

    def __init__(self, val_data, save_dir, dataset, frequency=5, batch_size=128, class_names=None):
        super().__init__()
        self.x_val, self.y_val = val_data
        self.save_dir = save_dir
        self.dataset = dataset
        self.frequency = frequency
        self.batch_size = batch_size
        # One name per class, from the record the split was read with (62 for EMNIST byclass).
        # The class-card figure labels every class with these, so a wrong order would be visible.
        self.class_names = list(class_names) if class_names is not None else None

        self.recon_dir = os.path.join(save_dir, 'reconstructions_per_epoch')
        self.latent_dir = os.path.join(save_dir, 'latent_space_per_epoch')
        self.interp_dir = os.path.join(save_dir, 'interpolations_per_epoch')
        # The new suite's per-epoch figures: the cheap half, redrawn on the same cadence. The
        # expensive half (atlas, morphs, prior samples, the GIF) is drawn once at the end.
        self.suite_dir = os.path.join(save_dir, 'visualizations', 'per_epoch')
        self.kl_dir = os.path.join(save_dir, 'visualizations', 'kl_per_epoch')
        for d in [self.recon_dir, self.latent_dir, self.interp_dir, self.suite_dir, self.kl_dir]:
            os.makedirs(d, exist_ok=True)

        self.samples = self.x_val[np.random.choice(len(self.x_val), 10, replace=False)]
        # A fixed slice of the test split for the per-epoch figures: 4,000 rows hold every class of
        # a 62-class split, so a class card drawn at epoch 5 is comparable with one at epoch 100.
        self.epoch_rows = min(4000, len(self.x_val))
        self.epoch_images = self.x_val[:self.epoch_rows]
        self.epoch_labels = self.y_val[:self.epoch_rows]

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.frequency == 0 or epoch == 0:
            outputs = self.model.predict(self.samples, verbose=0)
            plot_reconstruction_comparison(
                self.samples, outputs["reconstruction"],
                os.path.join(self.recon_dir, f'epoch_{epoch+1:03d}.png'), epoch+1, self.dataset)
            plot_latent_space(
                self.model, self.x_val[:5000], self.y_val[:5000],
                os.path.join(self.latent_dir, f'epoch_{epoch+1:03d}.png'), epoch+1, self.batch_size)
            plot_interpolation(
                self.model, self.x_val[:100],
                os.path.join(self.interp_dir, f'epoch_{epoch+1:03d}.png'),
                epoch=epoch+1, dataset=self.dataset)
            try:
                plot_reconstructions(
                    self.model, self.epoch_images,
                    os.path.join(self.suite_dir, f'epoch_{epoch+1:03d}.png'),
                    labels=self.epoch_labels, class_names=self.class_names, seed=0)
                if self.class_names is not None:
                    # Watch the 62 classes sharpen: one cell per class, the same slice every time.
                    plot_class_cards(
                        self.model, self.epoch_images, self.epoch_labels,
                        os.path.join(self.suite_dir, f'class_cards_{epoch+1:03d}.png'), self.class_names)
                plot_kl_per_dimension(
                    self.model, self.epoch_images,
                    os.path.join(self.kl_dir, f'epoch_{epoch+1:03d}.png'), labels=self.epoch_labels)
            except Exception as exc:  # a per-epoch figure is optional, and must not stop training
                logger.warning(f"a per-epoch figure failed at epoch {epoch+1}: {type(exc).__name__}: {exc}")


class KLWarmupCallback(keras.callbacks.Callback):
    """Ramp the model's effective KL weight 0 -> target over the first N epochs.

    Cures vMF posterior collapse (D-007): with the KL term annealed in, the
    decoder learns to USE z (recon signal) before the directional KL pulls the
    concentration kappa toward the uniform prior. The schedule writes
    ``model.kl_weight`` (a non-trainable tf.Variable read by the custom
    train_step / test_step) so the update takes effect under tf.function.

    Args:
        target: The fully-warmed KL weight (the model's configured
            ``kl_loss_weight``).
        warmup_epochs: Number of epochs over which to ramp 0 -> target. Must be
            > 0 (the caller only attaches this callback when warmup is enabled).
    """

    def __init__(self, target: float, warmup_epochs: int):
        super().__init__()
        if warmup_epochs <= 0:
            raise ValueError(
                f"warmup_epochs must be > 0, got {warmup_epochs}"
            )
        self.target = float(target)
        self.warmup_epochs = int(warmup_epochs)

    def on_epoch_begin(self, epoch, logs=None):
        frac = min(1.0, float(epoch) / float(self.warmup_epochs))
        value = self.target * frac
        # model.kl_weight is the non-trainable scalar tf.Variable created in
        # VAE.__init__; assign so the next train_step reads the ramped value.
        self.model.kl_weight.assign(value)
        logger.info(
            f"[kl-warmup] epoch {epoch}: kl_weight={value:.6g} "
            f"(target={self.target:.6g}, {epoch}/{self.warmup_epochs})"
        )


def plot_training_history(history, save_dir):
    """Plot VAE training loss curves.

    ``generate_training_curves`` (train.common) hard-requires a ``'loss'``
    history key, but the VAE tracks ``'total_loss'`` (no plain ``'loss'``).
    Alias ``total_loss``/``val_total_loss`` to ``loss``/``val_loss`` so the
    shared plotting util works without modifying the common helper.
    """
    hist = dict(history.history) if not isinstance(history, dict) else dict(history)
    if 'loss' not in hist and 'total_loss' in hist:
        hist['loss'] = hist['total_loss']
    if 'val_loss' not in hist and 'val_total_loss' in hist:
        hist['val_loss'] = hist['val_total_loss']
    generate_training_curves(
        history=hist,
        results_dir=save_dir,
        filename="training_history",
    )


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------


def train_model(args):
    """Main training function."""
    logger.info("Starting VAE training")
    setup_gpu(gpu_id=args.gpu)

    # Seed every RNG source BEFORE dataset load / model construction so
    # comparison arms are reproducible (compare_runs reads per-run logs).
    set_seeds(args.seed)

    # Load dataset (MNIST and EMNIST keep their grayscale channel). Selection (val_loss, early
    # stopping, the best checkpoint) is a held-out slice of train; the test split only scores the
    # finished model and feeds the figures.
    label = dataset_label(args)
    arrays = load_vae_data(args)
    x_train, x_select = arrays.x_train, arrays.x_select
    x_test, y_test = arrays.x_test, arrays.y_test
    input_shape = arrays.input_shape
    logger.info(
        f"Dataset: {label} ({arrays.num_classes} classes, {len(arrays.class_names)} names), "
        f"split seed={args.seed}")

    # Smoke mode: subset the TRAIN set and force a single epoch so the full
    # path (train -> CSVLogger -> best_model.keras -> reload) runs in seconds.
    # Validation + create_callbacks (CSVLogger) stay INTACT so training_log.csv
    # is still produced for compare_runs.
    epochs = args.epochs
    if args.smoke:
        smoke_n = min(2000, x_train.shape[0])
        x_train = x_train[:smoke_n]
        epochs = 1
        logger.info(f"[smoke] train subset={smoke_n}, epochs forced to 1")

    logger.info(f"Data: {x_train.shape[0]} train, {x_test.shape[0]} test, shape={input_shape}")

    # Build a REAL LR schedule into the optimizer. Previously the saved config
    # advertised lr_schedule/learning_rate but NEITHER was consumed: the model
    # was compiled with a plain adam at constant LR and use_lr_schedule=False
    # disabled the callback path, so the LR was FLAT for the whole run. We now bake the
    # schedule into the optimizer (NOT a callback -- see create_callbacks below).
    # Horizon uses the ACTUAL train length here (post smoke-subset) so smoke gets
    # the right total_steps; smoke forces epochs=1 which is fine.
    steps_per_epoch = math.ceil(x_train.shape[0] / args.batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    if args.lr_schedule == 'cosine':
        # alpha = final-LR floor = 1% of the initial LR.
        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=args.learning_rate,
            decay_steps=total_steps,
            alpha=0.01,
        )
    else:
        # 'constant' (or anything else): plain float -> flat LR (explicit opt-out,
        # preserves the historical behavior).
        lr = args.learning_rate
    opt_name = str(args.optimizer).lower()
    if opt_name == 'adam':
        opt = keras.optimizers.Adam(learning_rate=lr)
    elif opt_name == 'adamw':
        opt = keras.optimizers.AdamW(learning_rate=lr)
    elif opt_name == 'sgd':
        opt = keras.optimizers.SGD(learning_rate=lr)
    else:
        opt = keras.optimizers.get(
            {'class_name': args.optimizer, 'config': {'learning_rate': lr}}
        )
    logger.info(
        f"LR schedule: {args.lr_schedule} (optimizer={args.optimizer}); "
        f"initial_lr={args.learning_rate}, total_steps={total_steps} "
        f"({epochs} epochs x {steps_per_epoch} steps/epoch)"
    )

    # Create model, then compile it with the optimizer INSTANCE (schedule baked in)
    # so compile_vae uses it as-is instead of falling back to its constant-LR default.
    arch_overrides = {}
    if args.depths is not None:
        arch_overrides['depths'] = args.depths
    if args.steps_per_depth is not None:
        arch_overrides['steps_per_depth'] = args.steps_per_depth
    if args.filters is not None:
        arch_overrides['filters'] = [int(f) for f in args.filters.split(',')]

    model = create_vae(
        input_shape=input_shape,
        latent_dim=args.latent_dim,
        variant=args.variant,
        sampling_type=args.sampler,
        kl_loss_weight=args.kl_loss_weight,
        **arch_overrides,
    )
    compile_vae(model, optimizer=opt)
    model.summary(print_fn=logger.info)
    logger.info(f"Effective beta (sum-over-pixels ELBO): {model.effective_kl_beta:.4g}")

    # Callbacks — VAE monitors val_total_loss, not val_accuracy.
    # Include the sampler arm in model_name so the 3 comparison arms produce
    # 3 distinct run dirs.
    # A KL-warmup run must not SELECT a warmup epoch. The best val_reconstruction_loss of a warmup
    # run lands INSIDE the ramp whenever the regularizer is what costs reconstruction (measured: a
    # warmup arm's best epoch was epoch 1, where the KL weight is one tenth of its target), so the
    # checkpoint and the stopper are both held back to the first full-beta epoch. 0 = the legacy
    # behaviour for every run without a warmup.
    selection_start = kl_warmup_start(args)
    callbacks, results_dir = create_callbacks(
        model_name=f"vae_{label}_{args.sampler}",
        results_dir_prefix="vae",
        monitor=args.early_stop_monitor,
        patience=args.patience,
        selection_start_epoch=selection_start,
        atomic_best_checkpoint=selection_start > 0,
        # A real batch for the model graph: the figure is drafted from data the model really takes.
        model_graph_sample=x_test[:2],
        # The LR schedule lives in the OPTIMIZER (CosineDecay baked into `opt` above), so
        # use_lr_schedule=True keeps ReduceLROnPlateau out of the way (the doc_scanner
        # convention). It was False, which ATTACHED that callback on `val_loss` -- a key the
        # VAE never logs (it logs total/reconstruction/kl), so it was inert AND emitted a
        # Keras UserWarning every epoch (an error under the suite's filterwarnings).
        use_lr_schedule=True,
        include_analyzer=not args.no_epoch_analyzer,
    )

    # Persist the run config so the comparison's config-diff sees `sampler`.
    save_config_json(vars(args), results_dir)
    callbacks.append(
        VisualizationCallback((x_test, y_test), results_dir, label, args.viz_frequency, args.batch_size,
                              class_names=arrays.class_names),
    )

    # Index 0: `lr` must be in `logs` before the CSV logger and the dashboard read it.
    callbacks.insert(0, LearningRateLogger(at_epoch_start=True))

    def untrained_total_loss(model):
        """The epoch-0 total loss on the SELECTION split, measured the way the run's own fit does.

        The dashboard draws it as the epoch-0 marker; a VAE logs ``total_loss`` (not ``loss``), so
        the number is read from the same key the run's monitor uses.
        """
        metrics = model.evaluate(x_select, None, batch_size=args.batch_size, verbose=0, return_dict=True)
        return {"loss": float(metrics["total_loss"])}

    # Last: it reads logs['lr'] (written by LearningRateLogger above) and accumulates its own history.
    callbacks.append(TrainingDashboardCallback(
        out_path=os.path.join(results_dir, 'visualizations', 'training_dashboard.png'),
        baseline_fn=untrained_total_loss,
        title=f"{label} (latent {args.latent_dim}, {args.sampler}, seed {args.seed})",
    ))

    # KL warmup (D-007): default OFF (kl_warmup_epochs == 0) -> callback not
    # attached -> model.kl_weight holds its ctor value (== kl_loss_weight) and
    # behavior is identical to before. When ON, ramp 0 -> the model's configured
    # kl_loss_weight over the first N epochs. target = the python-float source of
    # truth on the model (NOT the live variable, which the callback overwrites).
    if getattr(args, "kl_warmup_epochs", 0) and args.kl_warmup_epochs > 0:
        logger.info(
            f"KL warmup ENABLED: 0 -> {model.kl_loss_weight} over "
            f"{args.kl_warmup_epochs} epochs"
        )
        callbacks.append(
            KLWarmupCallback(target=model.kl_loss_weight, warmup_epochs=args.kl_warmup_epochs)
        )

    # Train
    history = model.fit(
        x_train, validation_data=(x_select, None),
        epochs=epochs, batch_size=args.batch_size,
        callbacks=callbacks, verbose=1,
    )

    # Load best model
    best_path = os.path.join(results_dir, 'best_model.keras')
    best_model = model
    if os.path.exists(best_path):
        # A best checkpoint that exists but does not load raises (D-183); the old
        # fallback scored the last-epoch weights under the best checkpoint's name.
        best_model = keras.models.load_model(best_path, custom_objects=CUSTOM_OBJECTS)
        logger.info("Loaded best checkpoint")

    test_results = best_model.evaluate(x_test, batch_size=args.batch_size, verbose=1, return_dict=True)
    logger.info(f"Test results: {test_results}")

    # The per-epoch history as JSON, beside training_log.csv and training_summary.txt. Written
    # AFTER the model save (the census that checks the order), and outside any except: a failed
    # write must not cost the weights.
    save_training_history_json(history, results_dir)

    # Final visualizations. The new suite goes to <run>/visualizations/ (the house directory) and
    # is drawn on the BEST weights, with the test split as it is: every number it quotes is a test
    # number. A figure that fails is collected, never fatal.
    vis_dir = os.path.join(results_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    figures = render_final_figures(
        best_model, x_test, y_test, arrays.class_names, vis_dir, args.latent_dim,
        history=dict(history.history), gif=not args.no_gif, name=label)
    with open(os.path.join(vis_dir, 'figures.json'), 'w') as handle:
        json.dump({'written': [os.path.basename(path) for path in figures['written']],
                   'failed': figures['failed'],
                   'diagnostics': figures['diagnostics']}, handle, indent=1)
    if figures['failed']:
        logger.warning(f"{len(figures['failed'])} figure(s) failed: {sorted(figures['failed'])}")
    logger.info(f"Diagnostics on the test split: BCE "
                f"{figures['diagnostics']['reconstruction_bce']:.4f} nats/pixel, "
                f"{figures['diagnostics']['active_units']}/{figures['diagnostics']['latent_dim']} "
                f"active units, total KL {figures['diagnostics']['total_kl']:.2f} nats")

    plot_training_history(history, results_dir)
    samples = x_test[np.random.choice(len(x_test), 10, replace=False)]
    outputs = best_model.predict(samples, verbose=0)
    plot_reconstruction_comparison(samples, outputs['reconstruction'],
                                    os.path.join(results_dir, 'final_reconstructions.png'), dataset=label)
    plot_latent_space(best_model, x_test[:5000], y_test[:5000],
                       os.path.join(results_dir, 'final_latent_space.png'), batch_size=args.batch_size)
    plot_interpolation(best_model, x_test[:100],
                        os.path.join(results_dir, 'final_interpolations.png'), dataset=label)

    # Save summary
    with open(os.path.join(results_dir, 'training_summary.txt'), 'w') as f:
        f.write(f"VAE Training Summary\n{'=' * 30}\n")
        f.write(f"Dataset: {label}, Latent dim: {args.latent_dim}\n")
        f.write(f"Classes: {arrays.num_classes}, effective beta: {model.effective_kl_beta:.6g}\n")
        diagnostics = figures['diagnostics']
        f.write(f"Active units: {diagnostics['active_units']}/{diagnostics['latent_dim']}, "
                f"total KL {diagnostics['total_kl']:.2f} nats\n")
        f.write(f"Test BCE: {diagnostics['reconstruction_bce']:.4f} nats/pixel\n")
        f.write(f"Figures: {len(figures['written'])} written, {len(figures['failed'])} failed"
                + (f" ({sorted(figures['failed'])})" if figures['failed'] else "") + "\n")
        f.write(f"Epochs: {len(history.history['total_loss'])}\n\n")
        for key, val in test_results.items():
            f.write(f"  {key}: {val:.4f}\n")

    logger.info(f"Training complete. Results: {results_dir}")


# ---------------------------------------------------------------------

def build_argument_parser() -> argparse.ArgumentParser:
    """The trainer's command line, built from the shared base parser.

    Split out of :func:`main` so a test reads the flags it declares without a subprocess.
    """
    parser = create_base_argument_parser(
        description='Train VAE on image data',
        # mnist by default: the trainer's own figures are glyphs and 28x28 is EMNIST's side too.
        # (The base parser's cifar10 default was never a choice anybody made here.)
        default_dataset='mnist',
        dataset_choices=['mnist', 'cifar10', 'cifar100', 'emnist'],
        # A fixed-size trainer: 28x28 (MNIST, EMNIST) or 32x32 (CIFAR). The flag would do nothing.
        include_image_size=False,
    )
    parser.add_argument('--emnist-variant', type=str, default=None, dest='emnist_variant',
                        choices=list(EMNIST_VARIANTS),
                        help=f'EMNIST split to train on (default: {DEFAULT_EMNIST_VARIANT}, the largest: '
                             '697,932 train rows of 62 classes). Read only with --dataset emnist.')
    parser.add_argument('--emnist-root', type=str, default=None, dest='emnist_root',
                        help='Prepared EMNIST root (default: the library default, '
                             '/media/arxwn/data0_4tb/datasets/emnist/keras). Read only with '
                             '--dataset emnist.')
    parser.add_argument('--latent-dim', type=int, default=2, dest='latent_dim',
                        help='Latent space dimensionality (2 for visualization)')
    parser.add_argument('--variant', type=str, default='small',
                        choices=['micro', 'small', 'medium', 'large', 'xlarge'],
                        help='VAE capacity preset passed to create_vae(variant=...). '
                             'Controls encoder/decoder depth+filters (params: micro 0.13M, '
                             'small 0.39M, medium 1.14M, large 7.5M, xlarge 29.8M at 32x32x3, ld=32).')
    parser.add_argument('--depths', type=int, default=None,
                        help='Override encoder/decoder downsampling stages (default: variant preset). '
                             'On 32x32 input, depths<=5 (each stage halves spatial size).')
    parser.add_argument('--steps-per-depth', type=int, default=None, dest='steps_per_depth',
                        help='Override residual blocks per stage (network depth, NOT downsampling). '
                             'Default: variant preset.')
    parser.add_argument('--filters', type=str, default=None,
                        help='Override per-stage channel widths as a comma list, e.g. "128,256". '
                             'Length must equal --depths. Default: variant preset.')
    parser.add_argument('--optimizer', type=str, default='adam')
    parser.add_argument('--viz-frequency', type=int, default=5, dest='viz_frequency',
                        help='Visualization frequency (epochs)')
    parser.add_argument('--sampler', type=str, default='gaussian',
                        choices=['gaussian', 'hypersphere', 'vmf'],
                        help='Latent sampling mode passed to create_vae(sampling_type=...)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed for all RNG sources (reproducible comparison arms)')
    parser.add_argument('--kl-loss-weight', type=float, default=0.01, dest='kl_loss_weight',
                        help='KL divergence loss weight (beta). vMF needs a much smaller value '
                             'than gaussian/hypersphere because its KL magnitude is ~100x larger.')
    parser.add_argument('--kl-warmup-epochs', type=int, default=0, dest='kl_warmup_epochs',
                        help='If > 0, anneal the KL weight 0 -> kl_loss_weight over the first '
                             'N epochs (cures vMF posterior collapse, D-007). 0 = OFF (default; '
                             'no behavior change).')
    parser.add_argument('--early-stop-monitor', type=str, default='val_total_loss',
                        dest='early_stop_monitor',
                        help='Metric monitored by early-stopping + best-model checkpoint. Use '
                             'val_reconstruction_loss for KL-warmup runs (val_total_loss rises '
                             'during warmup and causes premature stop).')
    parser.add_argument('--no-gif', action='store_true', default=False, dest='no_gif',
                        help='Skip the animated class-morph GIF (the last figure of the run)')
    parser.add_argument('--smoke', action='store_true', default=False,
                        help='Smoke mode: 1 epoch on a small train subset (fast end-to-end check)')
    parser.add_argument("--no-epoch-analyzer", action="store_true",
                        help="Disable the per-epoch WeightWatcher/ModelAnalyzer callback (speeds up sweeps/comparisons).")
    parser.set_defaults(epochs=10, batch_size=128, patience=10)
    return parser


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse ``argv`` (``None`` is ``sys.argv[1:]``); nothing is loaded or built here."""
    return build_argument_parser().parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parse first, then train; a failure is logged and re-raised (never exit 0)."""
    args = parse_arguments(argv)

    try:
        train_model(args)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
