"""``train.vae.train_vae`` and the figure suite: the EMNIST branch, the flags, and every figure.

Nothing here needs a GPU or a long run. The model is ``micro`` at 28x28 and the images are a few
hundred random glyphs, so the whole figure set renders in seconds; the tests that read the
prepared EMNIST splits skip when the data is absent, and never download.

Why these tests exist: the trainer was MNIST/CIFAR-only, its figures were three local plots, and a
run's dashboard drew nothing at all for it (a VAE logs ``total_loss``, not ``loss``). Each of the
three is pinned here, together with the two refusals that keep a flag from being silently ignored.
"""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import keras
import numpy as np
import pytest

from dl_techniques.datasets.vision.emnist import EMNIST_KERAS_DEFAULT_ROOT, EMNIST_VARIANTS, find_prepared_emnist
from dl_techniques.models.vision.vae.model import VAE, compile_vae, create_vae
from train.vae import vae_figures as figures
from train.vae.train_vae import (
    DEFAULT_EMNIST_VARIANT,
    build_argument_parser,
    dataset_label,
    kl_warmup_start,
    load_vae_data,
    parse_arguments,
)

HERE, PREPARED = find_prepared_emnist()
prepared = pytest.mark.skipif(not PREPARED, reason="the prepared EMNIST splits are absent")


# ---------------------------------------------------------------------
# The command line and the data branch
# ---------------------------------------------------------------------

def test_the_flags_are_the_ones_the_emnist_branch_reads():
    args = parse_arguments([])
    assert args.dataset == "mnist" and args.emnist_variant is None and args.emnist_root is None
    assert args.latent_dim == 2 and args.sampler == "gaussian"
    # The split names come from the library's own tuple: one home, so a new split is a choice.
    choices = next(action.choices for action in build_argument_parser()._actions
                   if action.dest == "emnist_variant")
    assert list(choices) == list(EMNIST_VARIANTS)
    assert DEFAULT_EMNIST_VARIANT in choices


def test_the_help_names_the_emnist_flags_and_no_dead_image_size(capsys):
    """A fixed-size trainer declares no ``--image-size``: it would do nothing here."""
    with pytest.raises(SystemExit) as stopped:
        parse_arguments(["--help"])
    assert stopped.value.code == 0
    text = capsys.readouterr().out
    assert text.startswith("usage:") and "--emnist-variant" in text and "--emnist-root" in text
    assert "--image-size" not in text
    assert "--no-gif" in text


@pytest.mark.parametrize("kwargs", [{"emnist_variant": "byclass"}, {"emnist_root": "/tmp"}],
                         ids=["variant", "root"])
def test_a_flag_that_would_do_nothing_is_refused_by_name(kwargs):
    """``--emnist-variant`` beside ``--dataset mnist`` is a refusal, never a silent no-op."""
    settings = {"dataset": "mnist", "emnist_variant": None, "emnist_root": None, "seed": 0}
    settings.update(kwargs)
    with pytest.raises(ValueError, match="read only with --dataset emnist"):
        load_vae_data(SimpleNamespace(**settings))


def test_a_dataset_without_emnist_flags_still_loads(monkeypatch):
    args = SimpleNamespace(dataset="cifar10", emnist_variant=None, emnist_root=None, seed=0)
    sentinel = object()
    monkeypatch.setattr("train.vae.train_vae.load_split_arrays", lambda name, seed: sentinel)
    assert load_vae_data(args) is sentinel


@pytest.mark.parametrize("settings, expected", [
    ({"dataset": "emnist", "emnist_variant": None}, "emnist_byclass"),
    ({"dataset": "emnist", "emnist_variant": "letters"}, "emnist_letters"),
    ({"dataset": "mnist", "emnist_variant": None}, "mnist"),
])
def test_the_run_says_which_split_it_read(settings, expected):
    assert dataset_label(SimpleNamespace(**settings)) == expected


@pytest.mark.parametrize("warmup, expected", [(0, 0), (None, 0), (5, 5), (10, 10)])
def test_the_selection_window_of_a_warmup_run_is_the_full_beta_epochs(warmup, expected):
    """A warmup run is selected from the epochs AFTER the ramp (measured: a best epoch at epoch 1)."""
    assert kl_warmup_start(SimpleNamespace(kl_warmup_epochs=warmup)) == expected


def test_the_stopper_and_the_checkpoint_are_held_to_the_same_window():
    """``create_callbacks`` refuses a positive start without the atomic checkpoint: pin the pairing.

    Read from the trainer's own source, because the pair is what keeps the saved file and the early
    stopper's count on the same epochs (D-013 of that module).
    """
    import ast
    import inspect
    import textwrap

    from train.vae import train_vae

    tree = ast.parse(textwrap.dedent(inspect.getsource(train_vae.train_model)))
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "create_callbacks")
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
    assert keywords["selection_start_epoch"] == "selection_start"
    assert keywords["atomic_best_checkpoint"] == "selection_start > 0"


@prepared
def test_the_emnist_arrays_are_the_handlers_own_split(monkeypatch):
    """The trainer and ``load_emnist`` must take the same rows for one seed (one split arithmetic).

    The smallest prepared split is used, so the test reads 60,000 rows rather than 700,000.
    """
    from dl_techniques.datasets.vision.emnist import read_emnist_arrays
    from dl_techniques.datasets.vision.splits import seeded_split_indices

    arrays = load_vae_data(SimpleNamespace(dataset="emnist", emnist_variant="mnist", emnist_root=None, seed=3))
    raw = read_emnist_arrays("mnist")
    train_idx, select_idx, test_idx = seeded_split_indices(raw.n_train, raw.n_test, 3, 0.1)
    assert arrays.input_shape == (28, 28, 1) and arrays.num_classes == 10
    assert arrays.class_names == [str(value) for value in range(10)]
    for name, rows, cube in (("x_train", train_idx, raw.x_train), ("x_select", select_idx, raw.x_train),
                             ("x_test", test_idx, raw.x_test)):
        np.testing.assert_array_equal(getattr(arrays, name), cube[rows].astype(np.float32)[..., None] / 255.0)
    np.testing.assert_array_equal(arrays.y_test, raw.y_test[test_idx].astype(np.int32))
    assert arrays.x_train.dtype == np.float32 and 0.0 <= float(arrays.x_train.min())


# ---------------------------------------------------------------------
# The figure suite
# ---------------------------------------------------------------------

def tiny_model(latent_dim: int = 2) -> VAE:
    """A built, compiled, untrained ``micro`` VAE: enough for every figure (they only need a forward).

    Seeded on purpose. An untrained model's weights come from Keras' PROCESS-GLOBAL random state, so
    without this the model differs between a fresh pytest session and a long one, and a figure whose
    two ends decode to identical pixels changes with it (the GIF test did exactly that).
    """
    keras.utils.set_random_seed(0)
    model = create_vae(input_shape=(28, 28, 1), latent_dim=latent_dim, variant="micro")
    compile_vae(model)
    return model


def tiny_test_set(n: int = 240, classes: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    images = rng.random((n, 28, 28, 1), dtype=np.float32)
    labels = (np.arange(n) % classes).astype(np.int32)
    rng.shuffle(labels)   # every class present in every order, not one block per class
    names = [str(value) for value in range(classes)]
    return images, labels, names


def test_the_whole_suite_renders_on_a_tiny_model(tmp_path):
    """The eight figures and the GIF, on an untrained model: each file exists and none failed."""
    images, labels, names = tiny_test_set()
    result = figures.render_final_figures(tiny_model(), images, labels, names, str(tmp_path),
                                          latent_dim=2, thumbnails=True)
    assert result["failed"] == {}, result["failed"]
    written = {os.path.basename(path) for path in result["written"]}
    assert written == {"reconstructions.png", "class_cards.png", "prior_samples.png", "latent_atlas.png",
                       "class_morphs.png", "kl_per_dimension.png", "manifold_2d.png", "class_morphs.gif"}
    from PIL import Image

    for path in result["written"]:
        if not path.endswith(".gif"):
            # The PNGs carry a real figure; the GIF of an UNTRAINED model is 80 near-identical
            # frames, so its size says nothing and its duration is checked below instead.
            assert os.path.getsize(path) > 1_000, f"{path} is suspiciously small"
    # The GIF is the one animated artifact: 40 frames out and 40 back. Pillow MERGES identical
    # consecutive frames (an untrained model's morph frames are nearly all the same pixel patch) by
    # folding their durations into one frame, so the assertions are the ones that survive that:
    # it animates, its size is the upscaled glyph, every frame lasts a whole number of centiseconds,
    # and no frame is shorter than the 90 ms asked for.
    with Image.open(os.path.join(str(tmp_path), "class_morphs.gif")) as animation:
        assert animation.size == (28 * 4, 28 * 4) and animation.n_frames >= 2
        total = 0
        for index in range(animation.n_frames):
            animation.seek(index)
            duration = animation.info.get("duration", 0)
            assert duration >= 90 and duration % 10 == 0, f"frame {index} lasts {duration} ms"
            total += duration
        assert 2 <= animation.n_frames <= 80
    report = result["diagnostics"]
    assert report["active_units"] <= report["latent_dim"] and report["reconstruction_bce"] > 0.0
    assert set(report["per_class_bce"]) == set(range(4)) and report["silhouette_latent"] is not None


def test_the_manifold_is_drawn_only_for_a_two_dimensional_latent(tmp_path):
    """A 3-d latent asked for the 2-d figure is a collected failure, never a silent skip."""
    images, labels, names = tiny_test_set()
    result = figures.render_final_figures(tiny_model(latent_dim=3), images, labels, names, str(tmp_path),
                                          latent_dim=2, gif=False)
    assert "manifold_2d" in result["failed"] and "needs latent_dim == 2" in result["failed"]["manifold_2d"]
    assert len(result["written"]) == 6, "the other figures are still written"
    with pytest.raises(ValueError, match="needs latent_dim == 2, got 3"):
        figures.plot_manifold_2d(tiny_model(latent_dim=3), str(tmp_path / "nope.png"))


def test_a_two_dimensional_latent_gets_the_manifold(tmp_path):
    images, labels, names = tiny_test_set()
    result = figures.render_final_figures(tiny_model(latent_dim=2), images, labels, names, str(tmp_path),
                                          latent_dim=2, gif=False)
    assert result["failed"] == {} and len(result["written"]) == 7
    assert any(path.endswith("manifold_2d.png") for path in result["written"])


def test_a_figure_that_raises_is_collected_and_never_stops_the_run(tmp_path, monkeypatch):
    """The house rule: a failed plot is logged and reported, never fatal."""
    def explode(*args, **kwargs):
        raise RuntimeError("no disk")

    monkeypatch.setattr(figures, "plot_class_cards", explode)
    images, labels, names = tiny_test_set()
    result = figures.render_final_figures(tiny_model(), images, labels, names, str(tmp_path), latent_dim=2)
    assert "class_cards" in result["failed"] and "no disk" in result["failed"]["class_cards"]
    assert any(path.endswith("reconstructions.png") for path in result["written"])


def test_the_diagnostics_are_the_models_own_numbers(tmp_path):
    """BCE is the model's reconstruction term (nats per pixel), and the KL is its own sum."""
    model = tiny_model(latent_dim=4)
    images, labels, names = tiny_test_set(n=120, classes=3)
    report = figures.latent_diagnostics(model, images, labels)
    result = figures.reconstruct(model, images)
    hand = figures.per_image_bce(images, result["reconstruction"])
    # A VAE's forward pass SAMPLES its latent, so two passes differ in the 4th decimal: the
    # report is checked against the model's own numbers, not against a second draw.
    np.testing.assert_allclose(report["reconstruction_bce"], hand.mean(), rtol=0, atol=5e-3)
    mean, log_var = result["z_mean"], result["z_log_var"]
    expected = 0.5 * (mean ** 2 + np.exp(log_var) - 1.0 - log_var).mean(axis=0)
    np.testing.assert_allclose(report["kl_per_dimension"], expected, rtol=0, atol=1e-6)
    assert report["total_kl"] == pytest.approx(float(np.sum(expected)), abs=1e-6)


def test_the_atlas_and_the_cards_use_the_splits_own_class_names(tmp_path):
    """A class-name table in another order would be visible: the pair list is read from it."""
    assert figures._default_pairs(["A", "B", "C"]) == [("A", "B"), ("B", "C")]
    assert figures._default_pairs(["x"]) == []
    images, labels, names = tiny_test_set(n=80, classes=2)
    images[labels == 0] *= 0.4   # make class 0 darker, so the cards' glyphs differ by class
    model = tiny_model()
    cards = figures.plot_class_cards(model, images, labels, str(tmp_path / "cards.png"), names)
    assert os.path.isfile(cards)


def test_a_colour_style_input_is_shown_as_its_channel_mean(tmp_path):
    """A CIFAR-shaped run (32x32x3) draws no glyph problem: the display reduces it, per figure."""
    model = create_vae(input_shape=(32, 32, 3), latent_dim=4, variant="micro")
    compile_vae(model)
    rng = np.random.default_rng(1)
    images = rng.random((60, 32, 32, 3), dtype=np.float32)
    labels = (np.arange(60) % 3).astype(np.int32)
    result = figures.render_final_figures(model, images, labels, ["a", "b", "c"], str(tmp_path),
                                          latent_dim=4, gif=False)
    assert result["failed"] == {}, result["failed"]
    assert figures.display_images(images).shape == (60, 32, 32)
    assert figures.gray_cmap(images) is None
    assert figures.gray_cmap(images[:1, ..., :1]) == figures.GREY_CMAP


def test_the_tile_assembles_the_grid_it_promises():
    glyphs = np.zeros((5, 3, 4), dtype=np.float32)
    canvas = figures.tile(glyphs, ncols=3)
    assert canvas.shape == (2 * 3 + 1, 3 * 4 + 2)      # two rows (5 glyphs at 3 columns), one gap
    assert figures.tile(glyphs[:1], ncols=1).shape == (3, 4)
    with pytest.raises(ValueError, match="tile takes"):
        figures.tile(np.zeros((2, 3)), ncols=1)
