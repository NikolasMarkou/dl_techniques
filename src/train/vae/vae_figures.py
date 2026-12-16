"""The VAE figure suite: what a trained autoencoder is worth looking at, and the numbers behind it.

Every function here takes a built :class:`~dl_techniques.models.vision.vae.model.VAE` plus numpy
arrays and writes one PNG, so a test calls any of them without a run directory and the trainer's
callback and its end-of-run block call the same code.

What each figure answers
------------------------
``reconstructions``
    Can the model redraw what it was shown? Random examples above, and the WORST rows below: a
    grid of successes alone hides the failure mode.
``class_cards``
    One cell per class: the class mean image beside its reconstruction, with the class's mean BCE.
    On EMNIST byclass this is where ``c``/``C``, ``i``/``I``, ``o``/``O``, ``s``/``S`` and the
    other 28x28-confusable pairs show their cost.
``prior_samples``
    Draws from the prior, draws from the encoder's own posterior on real rows (the aggregate
    posterior), the real rows they came from, and one decode per class latent mean when the class
    names are given. The comparison is the standard test of whether the prior matches the encoder.
``latent_atlas``
    t-SNE of ``z_mean`` over a class-balanced sample, coloured by class, with one glyph thumbnail
    at each class centroid. The title carries the silhouette, so the picture cannot look better
    than the number says.
``class_morphs``
    Decoded strips between two classes' latent means: ``0`` to ``9``, ``A`` to ``Z``, and the
    confusable pairs. This is the figure that shows the latent space is a space, not a lookup.
``kl_per_dimension``
    The mean KL per latent dimension, sorted (a dimension near zero carries nothing: posterior
    collapse made visible), and the fit's rate/distortion curves.
``manifold_2d``
    A ``latent_dim=2`` run only: the whole decoded manifold on a grid over the prior's support.
``class_morphs.gif``
    One morph animated, `out and back` so the loop reads as a morph and not a jump cut.

Measured facts this module relies on
------------------------------------
The model's objective is binary cross-entropy averaged over pixels while its KL is summed over
latents, so the per-image number reported here is the same quantity the training loss reports
(nats per pixel) and is comparable across runs. KL per dimension is in nats; a dimension is called
ACTIVE at ``0.01`` nats, the threshold the sampler comparison in this directory already uses.
"""

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

from dl_techniques.utils.logger import logger

#: A latent dimension carrying less than this mean KL (nats) is reported as inactive.
ACTIVE_UNIT_NATS = 0.01
#: The colour map of a one-channel glyph: INK DARK ON WHITE (``gray_r``). The model's pixels are
#: 0 for paper and 1 for ink, so the reversed map draws what a reader expects of a character; the
#: trainer's older plots used ``gray`` and drew the same glyphs as a bright figure on black.
GREY_CMAP = "gray_r"
#: How many output pixels one glyph pixel becomes (the rotation of a 1:1 canvas).
GLYPH_SCALE = 2.0
#: PNG dots per inch, matching :func:`_save`.
DPI = 150.0
#: Pixels of separation between two glyphs of a tiled canvas (grey, so it reads as a gap).
GAP = 1
GAP_VALUE = 0.55
#: t-SNE settings of the atlas: a fixed seed, so two runs of one model give the same picture.
TSNE_PERPLEXITY = 30.0
TSNE_ITERATIONS = 750
#: The number of rows of a set that t-SNE and the silhouettes are computed on.
DIAGNOSTIC_ROWS = 10000


# ---------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------

def display_images(images: np.ndarray) -> np.ndarray:
    """``(N, H, W)`` for drawing: the single channel, or the channel mean of a colour image.

    The suite draws glyphs; a colour dataset (CIFAR) is shown as its channel mean rather than
    making every figure fail on a 4-D batch or a single 3-D glyph.
    """
    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 4:
        return images.mean(axis=-1)
    if images.ndim == 3 and images.shape[-1] in (2, 3, 4):
        return images.mean(axis=-1)
    return images


def gray_cmap(images: np.ndarray) -> Optional[str]:
    """``'gray'`` for one-channel images (MNIST, EMNIST), ``None`` for anything else.

    Read from the array rather than from the dataset's name: a name rule is wrong the moment a
    second grayscale dataset arrives, which is exactly what happened to this trainer.
    """
    return GREY_CMAP if np.asarray(images).shape[-1] == 1 else None


def decode(model: Any, z: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Decode latents to images ``(N, H, W)``, whatever ``model.decode`` returns.

    ``VAE.decode`` hands back the decoder's output, which Keras returns as a list of one tensor on
    some call paths and as a tensor on others; both are accepted.

    :param model: A built VAE.
    :param z: ``(N, d)`` latents.
    :param batch_size: Rows per call.
    :return: ``(N, H, W)`` in ``[0, 1]``.
    """
    z = np.asarray(z, dtype=np.float32)
    if z.shape[0] == 0:
        raise ValueError("decode was given no latents")
    output = model.decode(z, batch_size=batch_size) if _accepts_batch_size(model) else model.decode(z)
    if isinstance(output, (list, tuple)):
        output = output[0]
    images = np.asarray(output, dtype=np.float32)
    if images.ndim == 4 and images.shape[-1] == 1:
        images = images[..., 0]
    return np.clip(images, 0.0, 1.0)


def _accepts_batch_size(model: Any) -> bool:
    """Whether ``model.decode`` takes a ``batch_size`` keyword (a Keras call does; a Lambda may not)."""
    import inspect

    try:
        return "batch_size" in inspect.signature(model.decode).parameters
    except (TypeError, ValueError):
        return False


def reconstruct(model: Any, images: np.ndarray, batch_size: int = 256) -> Dict[str, np.ndarray]:
    """One forward pass: ``{'reconstruction', 'z_mean', 'z_log_var'}`` as numpy.

    :param images: ``(N, H, W, 1)`` in ``[0, 1]``.
    :return: The three outputs, with the image axis of the reconstruction reduced to ``(N, H, W)``.
    :raises TypeError: The model did not return its dict of outputs (a mis-built model).
    """
    outputs = model.predict(np.asarray(images, dtype=np.float32), batch_size=batch_size, verbose=0)
    if not isinstance(outputs, dict):
        raise TypeError(f"the model returned {type(outputs).__name__}, not its dict of outputs")
    result = {key: np.asarray(outputs[key], dtype=np.float32)
              for key in ("reconstruction", "z_mean", "z_log_var")}
    if result["reconstruction"].ndim == 4 and result["reconstruction"].shape[-1] == 1:
        result["reconstruction"] = result["reconstruction"][..., 0]
    return result


def per_image_bce(original: np.ndarray, reconstruction: np.ndarray) -> np.ndarray:
    """Binary cross-entropy per image in nats per pixel: the model's own reconstruction term.

    :param original: ``(N, H, W)`` in ``[0, 1]``.
    :param reconstruction: The same shape.
    :return: ``(N,)``, clipped exactly as the model clips it (``1e-7``).
    """
    truth = np.clip(np.asarray(original, dtype=np.float64), 0.0, 1.0).reshape(len(original), -1)
    guess = np.clip(np.asarray(reconstruction, dtype=np.float64), 1e-7, 1.0 - 1e-7).reshape(len(original), -1)
    return -(truth * np.log(guess) + (1.0 - truth) * np.log(1.0 - guess)).mean(axis=1)


def tile(images: np.ndarray, ncols: int, gap: int = GAP, gap_value: float = GAP_VALUE) -> np.ndarray:
    """Assemble ``(N, H, W)`` glyphs into one canvas, row by row, separated by a grey line.

    The canvas is what makes a strip of 62 classes readable as one image: no axes, no
    interpolation, a one-pixel gap between cells. A short last row is padded, so the grid stays
    rectangular.

    :param images: ``(N, H, W)`` glyphs in ``[0, 1]``.
    :param ncols: Cells per row.
    :return: The ``(H', W')`` canvas.
    """
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 3:
        raise ValueError(f"tile takes (N, H, W), got {images.shape}")
    n, height, width = images.shape
    nrows = -(-n // ncols)
    canvas = np.full((nrows * height + (nrows - 1) * gap, ncols * width + (ncols - 1) * gap),
                     gap_value, dtype=np.float32)
    for index, glyph in enumerate(images):
        row, column = divmod(index, ncols)
        top, left = row * (height + gap), column * (width + gap)
        canvas[top:top + height, left:left + width] = glyph
    return canvas


def class_means(model: Any, images: np.ndarray, labels: np.ndarray, num_classes: int,
                max_per_class: int = 200, seed: int = 0, batch_size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """One latent mean and one mean glyph per class.

    A class with no row in ``labels`` gets a zero latent and a zero glyph; the figures know that
    from :func:`latent_diagnostics`' ``per_class_bce`` and print ``no rows`` for it.

    :return: ``(z_means (C, d), glyphs (C, H, W))``.
    """
    labels = np.asarray(labels).reshape(-1)
    z_mean = reconstruct(model, images, batch_size=batch_size)["z_mean"]
    images = np.asarray(images, dtype=np.float32)
    rng = np.random.default_rng(seed)
    height, width = images.shape[1:3]
    z_classes = np.zeros((num_classes, z_mean.shape[1]), dtype=np.float32)
    glyphs = np.zeros((num_classes, height, width), dtype=np.float32)
    for label in range(num_classes):
        rows = np.flatnonzero(labels == label)
        if rows.size == 0:
            continue
        if rows.size > max_per_class:
            rows = rng.choice(rows, max_per_class, replace=False)
        z_classes[label] = z_mean[rows].mean(axis=0)
        glyphs[label] = display_images(images[rows]).mean(axis=0)
    return z_classes, glyphs


def _glyph_figure(canvas: np.ndarray, scale: float = GLYPH_SCALE) -> Tuple[Any, Any]:
    """A figure sized to the canvas it draws, so every glyph keeps its own aspect ratio.

    ``imshow`` in an axes of another shape stretches a glyph (a 50-row morph figure came out with
    each row squashed by a fifth); sizing the figure from the canvas removes the guesswork.
    """
    height, width = canvas.shape[:2]
    fig, ax = plt.subplots(figsize=(width * scale / DPI, height * scale / DPI))
    return fig, ax


def _save(fig: Any, save_path: str) -> str:
    """Write one figure and close it; the parent directory is created."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"wrote {save_path}")
    return save_path


def _stack_blocks(blocks: Sequence[np.ndarray], gap: int = 3, gap_value: float = GAP_VALUE) -> np.ndarray:
    """Stack canvases of one width, separated by a gap row (the rows of a multi-row figure)."""
    width = max(int(block.shape[1]) for block in blocks)
    pieces: List[np.ndarray] = []
    for index, block in enumerate(blocks):
        block = np.asarray(block, dtype=np.float32)
        if block.shape[1] < width:
            block = np.concatenate(
                [block, np.full((block.shape[0], width - block.shape[1]), gap_value, dtype=np.float32)], axis=1)
        if index:
            pieces.append(np.full((gap, width), gap_value, dtype=np.float32))
        pieces.append(block)
    return np.concatenate(pieces, axis=0)


# ---------------------------------------------------------------------
# Diagnostics: the numbers the figures caption themselves with
# ---------------------------------------------------------------------

def latent_diagnostics(model: Any, images: np.ndarray, labels: Optional[np.ndarray] = None,
                       batch_size: int = 256) -> Dict[str, Any]:
    """The measured numbers a run's summary and its figures quote.

    :param images: ``(N, H, W, 1)`` in ``[0, 1]``: the test or the selection split.
    :param labels: Optional class indices, one per image. Adds the per-class errors and the
        separation of the latent space (the silhouette, on at most :data:`DIAGNOSTIC_ROWS` rows).
    :return: ``reconstruction_bce`` (mean nats per pixel), ``per_class_bce`` / ``class_counts``
        (``None`` without labels), ``active_units``, ``latent_dim``, ``kl_per_dimension``,
        ``total_kl`` and ``silhouette_latent``.
    """
    from sklearn.metrics import silhouette_score

    result = reconstruct(model, images, batch_size=batch_size)
    bce = per_image_bce(images, result["reconstruction"])
    mean, log_var = result["z_mean"], result["z_log_var"]
    # The KL the model trains with: a sum over latents of 0.5 * (mu^2 + var - 1 - log var).
    kl_per_dim = 0.5 * (mean ** 2 + np.exp(log_var) - 1.0 - log_var).mean(axis=0)
    report: Dict[str, Any] = {
        "reconstruction_bce": float(bce.mean()),
        "active_units": int((kl_per_dim >= ACTIVE_UNIT_NATS).sum()),
        "latent_dim": int(mean.shape[1]),
        "kl_per_dimension": [float(value) for value in kl_per_dim],
        "total_kl": float(kl_per_dim.sum()),
        "silhouette_latent": None,
        "per_class_bce": None,
        "class_counts": None,
    }
    if labels is None:
        return report
    labels = np.asarray(labels).reshape(-1)
    classes = sorted(set(labels.tolist()))
    report["per_class_bce"] = {int(c): float(bce[labels == c].mean()) for c in classes}
    report["class_counts"] = {int(c): int((labels == c).sum()) for c in classes}
    if len(classes) > 1 and mean.shape[1] > 1:
        rows = np.arange(len(labels))
        if len(rows) > DIAGNOSTIC_ROWS:
            rows = np.random.default_rng(0).choice(rows, DIAGNOSTIC_ROWS, replace=False)
        report["silhouette_latent"] = float(silhouette_score(mean[rows], labels[rows]))
    return report


# ---------------------------------------------------------------------
# The figures
# ---------------------------------------------------------------------

def plot_reconstructions(model: Any, images: np.ndarray, save_path: str, labels: Optional[np.ndarray] = None,
                         class_names: Optional[Sequence[str]] = None, n_examples: int = 14, n_worst: int = 14,
                         name: str = "", seed: int = 0, batch_size: int = 256) -> str:
    """Random examples over their reconstructions, and the worst examples the same way.

    :param images: ``(N, H, W, 1)`` in ``[0, 1]``.
    :param labels: Optional class indices of ``images``, printed under the rows.
    :param n_worst: How many worst rows (by per-image BCE) to show; the failures are the point.
    :return: The figure's path.
    """
    images = np.asarray(images, dtype=np.float32)
    result = reconstruct(model, images, batch_size=batch_size)
    bce = per_image_bce(images, result["reconstruction"])
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(images), min(n_examples, len(images)), replace=False)
    worst = np.argsort(-bce)[: min(n_worst, len(images))]

    def canvas_of(rows: np.ndarray) -> np.ndarray:
        originals = display_images(images[rows])
        redrawn = display_images(result["reconstruction"][rows])
        return tile(np.concatenate([originals, redrawn]), ncols=len(rows))

    fig, axes = plt.subplots(2, 1, figsize=(16, 4.6))
    for ax, rows, caption in ((axes[0], picked, f"{len(picked)} random"),
                              (axes[1], worst, f"the {len(worst)} worst by per-image BCE")):
        image_canvas = canvas_of(rows)
        ax.imshow(image_canvas, cmap=gray_cmap(images), vmin=0.0, vmax=1.0, interpolation="nearest")
        ax.set_axis_off()
        ax.text(-0.01, 0.75, "original", transform=ax.transAxes, ha="right", va="center", fontsize=9)
        ax.text(-0.01, 0.28, "reconstruction", transform=ax.transAxes, ha="right", va="center", fontsize=9)
        ax.set_title(caption, fontsize=10, loc="left")
        if labels is not None:
            labels = np.asarray(labels).reshape(-1)
            for index, row in enumerate(rows):
                name_of = str(int(labels[row]))
                if class_names is not None and int(labels[row]) < len(class_names):
                    name_of = str(class_names[int(labels[row])])
                ax.annotate(f"{name_of} {bce[row]:.3f}",
                            (index * (image_canvas.shape[1] / len(rows)), image_canvas.shape[0]),
                            xytext=(0, 3), textcoords="offset points", ha="left", va="top", fontsize=6)
    fig.suptitle(f"Reconstructions{(' - ' + name) if name else ''}: "
                 f"mean BCE {bce.mean():.4f} nats/pixel, worst {bce[worst[0]]:.4f}",
                 fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, hspace=0.1)
    return _save(fig, save_path)


def plot_class_cards(model: Any, images: np.ndarray, labels: np.ndarray, save_path: str,
                     class_names: Sequence[str], batch_size: int = 256,
                     report: Optional[Dict[str, Any]] = None) -> str:
    """One cell per class: the class mean glyph beside its reconstruction, with the class's BCE.

    :param labels: Class indices of ``images``.
    :param class_names: One name per class, in class-index order (the record's own names).
    :param report: A :func:`latent_diagnostics` report to caption with, so a run measures once
        (a VAE's forward pass samples its latent, so two passes are two slightly different numbers).
    :return: The figure's path.
    """
    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels).reshape(-1)
    num_classes = len(class_names)
    z_classes, glyphs = class_means(model, images, labels, num_classes, batch_size=batch_size)
    redrawn = decode(model, z_classes)
    if report is None:
        report = latent_diagnostics(model, images, labels, batch_size=batch_size)
    per_class = report["per_class_bce"] or {}

    columns = int(np.ceil(np.sqrt(num_classes)))
    rows = int(np.ceil(num_classes / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.4, rows * 1.75))
    axes = np.atleast_1d(axes).reshape(rows, columns)
    for index in range(rows * columns):
        ax = axes.flat[index]
        ax.set_axis_off()
        if index >= num_classes:
            continue
        ax.imshow(np.concatenate([glyphs[index], display_images(redrawn[index])], axis=1), cmap=gray_cmap(images),
                  vmin=0.0, vmax=1.0, interpolation="nearest")
        value = per_class.get(index)
        ax.set_title(str(class_names[index]), fontsize=9, fontweight="bold", pad=2)
        ax.text(0.5, -0.04, "no rows" if value is None else f"{value:.3f}", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.5, color="crimson" if value is None else "black")
    fig.suptitle("One cell per class: the class mean glyph (left) and its reconstruction (right); "
                 "the number is the class's mean BCE in nats/pixel", fontsize=11, fontweight="bold")
    fig.subplots_adjust(top=0.94, hspace=0.45)
    return _save(fig, save_path)


def plot_prior_samples(model: Any, images: np.ndarray, save_path: str, labels: Optional[np.ndarray] = None,
                       class_names: Optional[Sequence[str]] = None, n: int = 12, seed: int = 0,
                       batch_size: int = 256) -> str:
    """Prior draws, aggregate-posterior draws, the real rows behind them, and the class means.

    The comparison that matters is row 1 against row 2: when the encoder's aggregate posterior is
    not the prior, prior draws look like noise while the posterior draws look like the data. Row 4
    is the closest an unconditional VAE gets to "one picture per class".
    """
    images = np.asarray(images, dtype=np.float32)
    rng = np.random.default_rng(seed)
    result = reconstruct(model, images, batch_size=batch_size)
    mean, log_var = result["z_mean"], result["z_log_var"]
    posterior = (mean + np.exp(0.5 * log_var) * rng.standard_normal(mean.shape).astype(np.float32))
    picks = rng.choice(len(images), min(n * n, len(images)), replace=False)

    blocks: List[np.ndarray] = []
    captions: List[str] = []

    def add(caption: str, block: np.ndarray) -> None:
        block = display_images(block)
        short = n * n - len(block)
        if short > 0:
            block = np.concatenate([block, np.zeros((short, *block.shape[1:]), dtype=np.float32)], axis=0)
        captions.append(caption)
        blocks.append(tile(block[: n * n], ncols=n))

    add("z ~ N(0, I): prior draws", _sample_prior_images(model, n))
    add("encoder aggregate posterior", decode(model, posterior[picks], batch_size=batch_size))
    add("the real rows behind row 2", display_images(images[picks]))
    if class_names is not None and labels is not None:
        z_classes, _ = class_means(model, images, np.asarray(labels).reshape(-1), len(class_names),
                                   batch_size=batch_size)
        add(f"class latent means ({len(class_names)} classes)", decode(model, z_classes, batch_size=batch_size))

    canvas = _stack_blocks(blocks)
    fig, ax = _glyph_figure(canvas)
    ax.imshow(canvas, cmap=GREY_CMAP, vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_axis_off()
    for index, caption in enumerate(captions):
        ax.text(-0.02, 1.0 - (index + 0.5) / len(blocks), caption, transform=ax.transAxes,
                ha="right", va="center", fontsize=9)
    fig.suptitle("Samples: the prior against the encoder's own posterior", fontsize=12, fontweight="bold")
    return _save(fig, save_path)


def _sample_prior_images(model: Any, n: int) -> np.ndarray:
    """``n * n`` images decoded from the prior through the model's own ``sample``."""
    drawn = np.asarray(model.sample(n * n), dtype=np.float32)
    if drawn.ndim == 4 and drawn.shape[-1] == 1:
        drawn = drawn[..., 0]
    return np.clip(drawn, 0.0, 1.0)


def plot_latent_atlas(model: Any, images: np.ndarray, labels: np.ndarray, save_path: str,
                      class_names: Sequence[str], per_class: int = 100, seed: int = 0,
                      batch_size: int = 256, thumbnails: bool = True) -> str:
    """t-SNE of the encoder's ``z_mean``, coloured by class, with a glyph at each class centroid.

    The title carries the silhouette of the projection AND of the full latent space, so the figure
    cannot look more separated than the numbers say it is.

    :param per_class: Rows sampled per class (a class with fewer contributes all of them).
    :param thumbnails: Draw each class's mean glyph at its centroid (off for a fast draft).
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score

    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels).reshape(-1)
    rng = np.random.default_rng(seed)
    picks: List[int] = []
    for label in range(len(class_names)):
        rows = np.flatnonzero(labels == label)
        if rows.size:
            picks.extend(rng.choice(rows, min(per_class, rows.size), replace=False).tolist())
    picks_array = np.asarray(picks)
    z_mean = reconstruct(model, images[picks_array], batch_size=batch_size)["z_mean"]

    perplexity = float(min(TSNE_PERPLEXITY, max(5.0, (len(picks_array) - 1) / 3.0)))
    initial = PCA(n_components=min(50, z_mean.shape[1]), random_state=seed).fit_transform(z_mean)[:, :2]
    embedding = TSNE(n_components=2, perplexity=perplexity, init=initial, max_iter=TSNE_ITERATIONS,
                     random_state=seed, learning_rate="auto").fit_transform(z_mean)
    geometry = float(silhouette_score(embedding, labels[picks_array]))
    space = float(silhouette_score(z_mean, labels[picks_array])) if z_mean.shape[1] > 1 else None

    classes = np.unique(labels[picks_array])
    colors = plt.get_cmap("turbo")(np.linspace(0.0, 1.0, len(class_names)))
    fig, ax = plt.subplots(figsize=(13, 11))
    for label in classes:
        here = labels[picks_array] == label
        ax.scatter(embedding[here, 0], embedding[here, 1], s=6, alpha=0.65, linewidths=0,
                   color=colors[int(label)])
    if thumbnails:
        _, glyphs = class_means(model, images, labels, len(class_names), batch_size=batch_size)
        # The glyphs ARE the legend of a 62-class atlas (a 62-entry legend would bury the picture),
        # so they are drawn larger where there are too many classes to label them by name.
        zoom = 1.1 if len(classes) > 26 else 0.6
        for label in classes:
            here = labels[picks_array] == label
            centre = embedding[here].mean(axis=0)
            thumbnail = OffsetImage(np.clip(glyphs[int(label)], 0.0, 1.0), cmap=GREY_CMAP, zoom=zoom)
            ax.add_artist(AnnotationBbox(thumbnail, centre, frameon=True, pad=0.08,
                                         bboxprops={"edgecolor": colors[int(label)], "linewidth": 1.0}))
    ax.set_title(f"Latent atlas: t-SNE of z_mean over {len(picks_array)} rows of {len(classes)} classes\n"
                 f"silhouette {geometry:.3f} in the projection"
                 + (f", {space:.3f} in the {z_mean.shape[1]}-d latent space" if space is not None else ""),
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    return _save(fig, save_path)


def plot_class_morphs(model: Any, images: np.ndarray, labels: np.ndarray, save_path: str,
                      class_names: Sequence[str], pairs: Optional[Sequence[Tuple[str, str]]] = None,
                      steps: int = 10, batch_size: int = 256) -> str:
    """Decoded strips between two classes' latent means: a glyph morphing into another.

    The default pairs are the confusables for byclass (``0`` to ``9``, ``A`` to ``Z``, and the
    pairs 28x28 cannot tell apart). A straight line between two class means that decodes into a
    plausible sequence is evidence the latent space is organised; a smear is evidence it is not.

    :param pairs: ``(from, to)`` class NAMES; a pair the split does not hold is skipped with a
        warning.
    :raises ValueError: No pair of this split exists (a wrong class-name table).
    """
    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels).reshape(-1)
    names = [str(name) for name in class_names]
    pairs = list(pairs) if pairs is not None else _default_pairs(names)
    z_classes, _ = class_means(model, images, labels, len(class_names), batch_size=batch_size)

    blocks: List[np.ndarray] = []
    captions: List[str] = []
    for left, right in pairs:
        if left not in names or right not in names:
            logger.warning(f"class morph pair ({left!r}, {right!r}) is not in this split; skipped")
            continue
        a, b = z_classes[names.index(left)], z_classes[names.index(right)]
        alphas = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
        strip = display_images(decode(model, (1.0 - alphas) * a[None, :] + alphas * b[None, :],
                                      batch_size=batch_size))
        captions.append(f"{left} to {right}")
        blocks.append(tile(strip, ncols=steps))
    if not blocks:
        raise ValueError("no class morph pair of this split exists; check the class names")

    canvas = _stack_blocks(blocks)
    fig, ax = _glyph_figure(canvas)
    ax.imshow(canvas, cmap=GREY_CMAP, vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_axis_off()
    for index, caption in enumerate(captions):
        ax.text(-0.02, 1.0 - (index + 0.5) / len(blocks), caption, transform=ax.transAxes,
                ha="right", va="center", fontsize=9)
    fig.suptitle(f"Class morphs: {steps} decoded steps between two class latent means",
                 fontsize=12, fontweight="bold")
    return _save(fig, save_path)


def _default_pairs(names: Sequence[str]) -> List[Tuple[str, str]]:
    """The confusable pairs this split holds, in reading order."""
    wanted: List[Tuple[str, str]] = []
    digits = [str(value) for value in range(10)]
    wanted += list(zip(digits, digits[1:]))
    capitals = [chr(ord("A") + index) for index in range(26)]
    wanted += list(zip(capitals, capitals[1:]))
    wanted += [("c", "C"), ("i", "I"), ("j", "J"), ("o", "O"), ("p", "P"), ("s", "S"),
               ("u", "U"), ("v", "V"), ("w", "W"), ("x", "X"), ("y", "Y"), ("z", "Z"),
               ("0", "O"), ("1", "l"), ("0", "o"), ("q", "g")]
    present = set(names)
    found = [(left, right) for left, right in wanted if left in present and right in present]
    if found:
        return found
    # A split with none of the confusables (CIFAR's ten labels, say) still gets the figure, drawn
    # between adjacent classes rather than lost.
    return [(names[index], names[index + 1]) for index in range(min(len(names) - 1, 8))]


def plot_kl_per_dimension(model: Any, images: np.ndarray, save_path: str,
                          history: Optional[Dict[str, List[float]]] = None,
                          labels: Optional[np.ndarray] = None, batch_size: int = 256,
                          report: Optional[Dict[str, Any]] = None) -> str:
    """The mean KL per latent dimension, sorted, and the fit's rate/distortion curves.

    A bar below the ``0.01``-nats line is a dimension the model does not use: the standard picture
    of posterior collapse, and the reason a 32-dimensional latent can behave like a six-dimensional
    one on this data.
    """
    if report is None:
        report = latent_diagnostics(model, images, labels=labels, batch_size=batch_size)
    per_dim = np.sort(np.asarray(report["kl_per_dimension"], dtype=np.float64))[::-1]
    show_history = bool(history) and "reconstruction_loss" in history
    fig, axes = plt.subplots(1, 2 if show_history else 1, figsize=(7 * (2 if show_history else 1), 4.4))
    axes = np.atleast_1d(axes)

    axes[0].bar(np.arange(len(per_dim)), per_dim, color="#3b6ea5")
    axes[0].axhline(ACTIVE_UNIT_NATS, color="crimson", linestyle="--", linewidth=1.2,
                    label=f"active-unit threshold ({ACTIVE_UNIT_NATS} nats)")
    axes[0].set_xlabel("latent dimension (sorted)")
    axes[0].set_ylabel("mean KL (nats)")
    axes[0].set_title(f"{report['active_units']} of {report['latent_dim']} dimensions active; "
                      f"total KL {report['total_kl']:.2f} nats", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    if show_history:
        length = len(history["reconstruction_loss"])
        epochs = np.arange(1, length + 1)
        axes[1].plot(epochs, history["reconstruction_loss"][:length], label="reconstruction (train)",
                     color="#3b6ea5")
        if "val_reconstruction_loss" in history:
            axes[1].plot(epochs, history["val_reconstruction_loss"][:length], label="reconstruction (val)",
                         color="#3b6ea5", linestyle="--")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("nats per pixel")
        axes[1].set_title("Rate and distortion over the fit", fontsize=11, fontweight="bold")
        axes[1].grid(True, alpha=0.3)
        rate = axes[1].twinx()
        if "kl_loss" in history:
            rate.plot(epochs, history["kl_loss"][:length], label="KL (train)", color="#b5563b")
        if "val_kl_loss" in history:
            rate.plot(epochs, history["val_kl_loss"][:length], label="KL (val)", color="#b5563b", linestyle="--")
        rate.set_ylabel("KL (nats)", color="#b5563b")
        handles = axes[1].get_lines() + rate.get_lines()
        axes[1].legend(handles=handles, fontsize=8, loc="best")
    fig.tight_layout()
    return _save(fig, save_path)


def plot_manifold_2d(model: Any, save_path: str, span: float = 3.0, n: int = 20, batch_size: int = 256) -> str:
    """The whole decoded manifold of a ``latent_dim=2`` run, on a grid over the prior's support.

    :raises ValueError: The model's latent is not two-dimensional (there is no plane to walk).
    """
    latent = _latent_dim(model)
    if latent != 2:
        raise ValueError(f"plot_manifold_2d needs latent_dim == 2, got {latent}")
    grid = np.linspace(-span, span, n, dtype=np.float32)
    rows, columns = np.meshgrid(grid, grid, indexing="ij")
    latents = np.stack([rows.ravel(), columns.ravel()], axis=1)
    canvas = tile(display_images(decode(model, latents, batch_size=batch_size)), ncols=n)
    fig, ax = _glyph_figure(canvas)
    ax.imshow(canvas, cmap=GREY_CMAP, vmin=0.0, vmax=1.0, interpolation="nearest",
              extent=(-span, span, -span, span))
    ax.set_xlabel("z[0]")
    ax.set_ylabel("z[1]")
    ax.set_title(f"The decoded latent manifold, z over [{-span:g}, {span:g}]^2", fontsize=12, fontweight="bold")
    return _save(fig, save_path)


def _latent_dim(model: Any) -> int:
    """The latent width of a built VAE, from its own attribute, whatever it is named."""
    for name in ("latent_dim", "z_dim"):
        value = getattr(model, name, None)
        if isinstance(value, int):
            return value
    raise AttributeError("the model carries no latent-width attribute (looked for latent_dim, z_dim)")


def write_morph_gif(model: Any, images: np.ndarray, labels: np.ndarray, save_path: str,
                    class_names: Sequence[str], pair: Optional[Tuple[str, str]] = None,
                    frames: int = 40, upscale: int = 4, batch_size: int = 256) -> str:
    """One class morph, frame by frame, as an animated GIF (played out and back).

    :param pair: ``(from, to)`` class names; the default is the first default pair.
    :param upscale: Nearest-neighbour magnification of each 28x28 frame (4x reads well).
    :raises ValueError: The named pair is not in this split.
    """
    from PIL import Image

    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels).reshape(-1)
    names = [str(name) for name in class_names]
    left, right = pair if pair is not None else _default_pairs(names)[0]
    if left not in names or right not in names:
        raise ValueError(f"class morph pair ({left!r}, {right!r}) is not in this split")
    z_classes, _ = class_means(model, images, labels, len(class_names), batch_size=batch_size)
    a, b = z_classes[names.index(left)], z_classes[names.index(right)]
    alphas = np.linspace(0.0, 1.0, frames, dtype=np.float32)[:, None]
    decoded = display_images(decode(model, (1.0 - alphas) * a[None, :] + alphas * b[None, :],
                                    batch_size=batch_size))
    cycle = list(decoded) + list(decoded[::-1])
    pictures = [Image.fromarray((np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        (frame.shape[1] * upscale, frame.shape[0] * upscale), Image.NEAREST) for frame in cycle]
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    pictures[0].save(save_path, save_all=True, append_images=pictures[1:], duration=90, loop=0)
    logger.info(f"wrote {save_path} ({len(pictures)} frames, {left} to {right})")
    return save_path


# ---------------------------------------------------------------------
# The end-of-run block
# ---------------------------------------------------------------------

def render_final_figures(model: Any, images: np.ndarray, labels: np.ndarray, class_names: Sequence[str],
                         vis_dir: str, latent_dim: int, history: Optional[Dict[str, List[float]]] = None,
                         gif: bool = True, thumbnails: bool = True, seed: int = 0,
                         name: str = "") -> Dict[str, Any]:
    """Every end-of-run figure, on the best weights; returns what was written and what failed.

    A figure that raises is logged and collected, never fatal: the house rule is that a failed plot
    must not cost a finished run (``_visualize_or_warn`` in the MothNet trainer). The caller reports
    ``failed`` in the summary, so a missing figure is visible rather than silent.

    :param images: The test split ``(N, H, W, 1)``.
    :param labels: Its class indices.
    :param vis_dir: Where the figures go.
    :param latent_dim: The run's latent width (decides whether the 2-D manifold is drawn).
    :param name: The dataset's name for the reconstruction title (the run's own label).
    :return: ``{'written': [...], 'failed': {name: reason}, 'diagnostics': {...}}``.
    """
    written: List[str] = []
    failed: Dict[str, str] = {}
    # One measurement for the whole set: the cards, the KL panel and figures.json must quote the
    # SAME numbers, and a VAE's forward pass samples its latent.
    diagnostics = latent_diagnostics(model, images, labels)

    def attempt(figure_name: str, function: Any, *args: Any, **kwargs: Any) -> None:
        try:
            written.append(function(*args, **kwargs))
        except Exception as exc:  # a figure is an optional artifact; it never fails the run
            logger.warning(f"the {figure_name} figure failed and was skipped: {type(exc).__name__}: {exc}")
            failed[figure_name] = f"{type(exc).__name__}: {exc}"

    attempt("reconstructions", plot_reconstructions, model, images,
            os.path.join(vis_dir, "reconstructions.png"), labels=labels, class_names=class_names,
            name=name, seed=seed)
    attempt("class_cards", plot_class_cards, model, images, labels,
            os.path.join(vis_dir, "class_cards.png"), class_names, report=diagnostics)
    attempt("prior_samples", plot_prior_samples, model, images,
            os.path.join(vis_dir, "prior_samples.png"), labels=labels, class_names=class_names, seed=seed)
    attempt("latent_atlas", plot_latent_atlas, model, images, labels,
            os.path.join(vis_dir, "latent_atlas.png"), class_names, seed=seed, thumbnails=thumbnails)
    attempt("class_morphs", plot_class_morphs, model, images, labels,
            os.path.join(vis_dir, "class_morphs.png"), class_names)
    attempt("kl_per_dimension", plot_kl_per_dimension, model, images,
            os.path.join(vis_dir, "kl_per_dimension.png"), history=history, labels=labels,
            report=diagnostics)
    if latent_dim == 2:
        attempt("manifold_2d", plot_manifold_2d, model, os.path.join(vis_dir, "manifold_2d.png"))
    if gif:
        attempt("morph_gif", write_morph_gif, model, images, labels,
                os.path.join(vis_dir, "class_morphs.gif"), class_names)

    logger.info(f"figures: {len(written)} written, {len(failed)} failed; BCE "
                f"{diagnostics['reconstruction_bce']:.4f} nats/pixel, "
                f"{diagnostics['active_units']}/{diagnostics['latent_dim']} active units")
    return {"written": written, "failed": failed, "diagnostics": diagnostics}


__all__ = [
    "ACTIVE_UNIT_NATS",
    "GREY_CMAP",
    "display_images",
    "class_means",
    "decode",
    "gray_cmap",
    "latent_diagnostics",
    "per_image_bce",
    "plot_class_cards",
    "plot_class_morphs",
    "plot_kl_per_dimension",
    "plot_latent_atlas",
    "plot_manifold_2d",
    "plot_prior_samples",
    "plot_reconstructions",
    "reconstruct",
    "render_final_figures",
    "tile",
    "write_morph_gif",
]
