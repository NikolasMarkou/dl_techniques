"""Tests for ``train.common.pretrain_run.load_frozen_tokenizer`` -- the frozen BEiT tokenizer ``beit_mim`` reads its targets from.

The function lived in ``train.beit.common`` until plan 0cf2bb0d moved it into ``train.common.pretrain_run`` (Step 2) and deleted the legacy BEiT
trainers (Step 10); this file is the old ``tests/test_train/test_beit/test_common.py`` with its arms of the deleted trainers' re-exports, image
streams and optimizer block removed (``tests/test_train/test_image_streams.py`` owns the streams, ``tests/test_optimization/test_optimizer.py`` the
optimizer; D-040). What is tested is the contract of the loader, for the failures it exists to prevent, each of which is otherwise SILENT:

* a checkpoint that is not a VQ-VAE at all (would fail deep inside a ``tf.data`` graph);
* a code grid that does not match the encoder's patch grid (would train on targets read
  from the wrong spatial position, with a finite and entirely plausible loss);
* a tokenizer that is not actually frozen (would drift during MIM pre-training, making the
  target distribution non-stationary -- BEiT's tokenizer is frozen by definition).

Everything here is CPU-cheap: every VQ-VAE is a 16-channel toy at 32x32 saved under ``tmp_path``.
"""

import os
from typing import Any

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.models.vision.vq_vae_rotation.model import VQVAERotationTrick
from train.common.pretrain_run import load_frozen_tokenizer


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

def _toy_tokenizer(
        image_size: int = 32,
        downsample_factor: int = 8,
        num_embeddings: int = 32,
) -> VQVAERotationTrick:
    """A CPU-cheap auto-built VQ-VAE. At 32/8 the code grid is 4x4."""
    return VQVAERotationTrick(
        num_embeddings=num_embeddings,
        embedding_dim=4,
        input_shape=(image_size, image_size, 3),
        downsample_factor=downsample_factor,
        hidden_channels=8,
        num_res_blocks=1,
    )


def _save_toy_tokenizer(tmp_path: Any, **kwargs: Any) -> str:
    model = _toy_tokenizer(**kwargs)
    # Build it before saving so the checkpoint carries weights, as a real stage-0 run
    # would.
    image_size = kwargs.get("image_size", 32)
    model(np.zeros((1, image_size, image_size, 3), dtype="float32"))
    path = os.path.join(str(tmp_path), "tokenizer.keras")
    model.save(path)
    return path


# ---------------------------------------------------------------------
# the frozen tokenizer
# ---------------------------------------------------------------------

class TestLoadFrozenTokenizer:

    def test_the_happy_path_returns_the_documented_code_grid(self, tmp_path):
        path = _save_toy_tokenizer(tmp_path)           # 32 / 8 -> 4x4
        tokenize = load_frozen_tokenizer(
            path, expected_grid=(4, 4), image_shape=(32, 32, 3))

        code_ids = tokenize(np.zeros((3, 32, 32, 3), dtype="float32"))
        assert tuple(keras.ops.shape(code_ids)) == (3, 4, 4)
        assert keras.backend.standardize_dtype(code_ids.dtype) == "int32"
        assert tokenize.grid_size == (4, 4)

    def test_the_code_ids_are_valid_codebook_indices(self, tmp_path):
        path = _save_toy_tokenizer(tmp_path, num_embeddings=32)
        tokenize = load_frozen_tokenizer(
            path, expected_grid=(4, 4), image_shape=(32, 32, 3))
        ids = np.asarray(keras.ops.convert_to_numpy(
            tokenize(np.random.rand(2, 32, 32, 3).astype("float32"))))
        assert ids.min() >= 0 and ids.max() < 32

    def test_a_grid_mismatch_raises_loudly(self, tmp_path):
        """The silent killer: targets read from the wrong spatial position.

        Why this can fail if the implementation is wrong: without the probe, a 4x4
        tokenizer paired with a 2x2 patch grid produces a finite MIM loss forever.
        """
        path = _save_toy_tokenizer(tmp_path)           # really 4x4
        with pytest.raises(ValueError, match=r"code-grid mismatch"):
            load_frozen_tokenizer(
                path, expected_grid=(2, 2), image_shape=(32, 32, 3))

    def test_the_grid_check_is_measured_not_derived(self, tmp_path):
        """NOT computed from expected_grid x downsample_factor — that would be circular.

        Both calls below ask for the SAME ``expected_grid=(4, 4)`` at the SAME
        ``image_shape=(32, 32, 3)``. Only the tokenizer's own ``downsample_factor``
        differs (8 -> 4x4, 4 -> 8x8). A check derived from the tokenizer's config would
        agree with itself and accept both; a check that runs the encoder accepts only the
        first. This is the self-referential-oracle failure mode, guarded directly.
        """
        good = _save_toy_tokenizer(tmp_path, downsample_factor=8)
        load_frozen_tokenizer(good, expected_grid=(4, 4), image_shape=(32, 32, 3))

        bad_dir = os.path.join(str(tmp_path), "f4")
        os.makedirs(bad_dir, exist_ok=True)
        bad = _save_toy_tokenizer(bad_dir, downsample_factor=4)
        with pytest.raises(ValueError, match=r"code-grid mismatch"):
            load_frozen_tokenizer(bad, expected_grid=(4, 4), image_shape=(32, 32, 3))

    def test_an_image_shape_the_tokenizer_cannot_encode_raises_an_actionable_error(
            self, tmp_path):
        """MEASURED: the auto-built encoder pins a FIXED input shape.

        A tokenizer auto-built at ``input_shape=(32, 32, 3)`` does not merely produce a
        different grid at 64x64 — its encoder's ``InputSpec`` REFUSES the call with
        ``Input 0 of layer "vqvae_rotation_encoder" is incompatible...``, which names
        neither the tokenizer path nor what the caller should do. The helper re-raises
        with both.
        """
        path = _save_toy_tokenizer(tmp_path)          # native (32, 32, 3)
        with pytest.raises(ValueError, match=r"cannot encode an image of shape"):
            load_frozen_tokenizer(
                path, expected_grid=(4, 4), image_shape=(64, 64, 3))

    def test_a_non_vq_vae_checkpoint_raises_typeerror(self, tmp_path):
        """A `.keras` load returns whatever was saved; only a VQ-VAE has code ids."""
        impostor = keras.Sequential([
            keras.layers.Input((32, 32, 3)),
            keras.layers.Conv2D(4, 3, padding="same"),
        ])
        path = os.path.join(str(tmp_path), "impostor.keras")
        impostor.save(path)

        with pytest.raises(TypeError, match=r"not a VQVAERotationTrick"):
            load_frozen_tokenizer(
                path, expected_grid=(4, 4), image_shape=(32, 32, 3))

    def test_a_missing_checkpoint_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_frozen_tokenizer(
                os.path.join(str(tmp_path), "nope.keras"),
                expected_grid=(4, 4), image_shape=(32, 32, 3))

    def test_a_non_keras_path_raises(self, tmp_path):
        path = os.path.join(str(tmp_path), "tokenizer.h5")
        with open(path, "w") as handle:
            handle.write("not a model")
        with pytest.raises(ValueError, match=r"only supports \.keras"):
            load_frozen_tokenizer(
                path, expected_grid=(4, 4), image_shape=(32, 32, 3))

    @pytest.mark.parametrize(
        "grid,image_shape",
        [
            ((4,), (32, 32, 3)),
            ((0, 4), (32, 32, 3)),
            ((4, 4), (32, 32)),
            ((4, 4), (32, 32, 0)),
        ],
    )
    def test_malformed_arguments_raise_before_the_model_is_loaded(
            self, tmp_path, grid, image_shape):
        path = _save_toy_tokenizer(tmp_path)
        with pytest.raises(ValueError):
            load_frozen_tokenizer(
                path, expected_grid=grid, image_shape=image_shape)

    def test_the_tokenizer_is_frozen(self, tmp_path):
        """`trainable is False` AND no trainable variables reach a gradient tape.

        The flag alone is not the property that matters: BEiT's tokenizer is frozen BY
        DEFINITION, and a tokenizer that kept drifting would make the MIM target
        distribution non-stationary while every loss curve still looked fine.
        """
        path = _save_toy_tokenizer(tmp_path)
        tokenize = load_frozen_tokenizer(
            path, expected_grid=(4, 4), image_shape=(32, 32, 3))
        model = tokenize.model

        assert model.trainable is False
        assert model.trainable_weights == []
        assert list(model.trainable_variables) == []
        # Precondition: it HAS weights, so "no trainable weights" is not vacuous.
        assert len(model.weights) > 0

        images = tf.constant(np.random.rand(2, 32, 32, 3).astype("float32"))
        with tf.GradientTape() as tape:
            latents = model.encode(images)
            loss = tf.reduce_sum(latents)
        # A tape over the frozen model exposes NO trainable variable to differentiate,
        # which is what `fit()` and `optimizer.apply_gradients` consume.
        assert tape.gradient(loss, list(model.trainable_variables)) == []

        # MEASURED CAVEAT, asserted so it is not re-discovered as a surprise: Keras 3's
        # `trainable = False` empties `trainable_weights` but leaves the UNDERLYING
        # `tf.Variable.trainable` at True, so a `tf.GradientTape` still auto-WATCHES
        # them. Anything that differentiates w.r.t. `tape.watched_variables()` instead of
        # `model.trainable_variables` would happily update this "frozen" tokenizer.
        assert len(tape.watched_variables()) > 0

    def test_it_works_as_the_beit_mim_map_fn_tokenizer(self, tmp_path):
        """The end-to-end shape the stage-1 trainer will wire: inside a tf.data graph.

        `make_beit_mim_map_fn` hands the tokenizer an UNBATCHED image, so the documented
        `img[None]` wrapper is exercised here rather than assumed.
        """
        from dl_techniques.datasets.vision.beit_masking import make_beit_mim_map_fn

        path = _save_toy_tokenizer(tmp_path)
        tokenize = load_frozen_tokenizer(
            path, expected_grid=(4, 4), image_shape=(32, 32, 3))

        map_fn = make_beit_mim_map_fn(
            tokenizer_fn=lambda img: tokenize(img[None])[0],
            grid_size=(4, 4),
            num_masking_patches=6,
            min_num_patches=2,
        )

        images = np.random.rand(4, 32, 32, 3).astype("float32")
        ds = tf.data.Dataset.from_tensor_slices(images).map(map_fn).batch(2)
        (image_b, mask_b), targets_b, weights_b = next(iter(ds))

        assert tuple(image_b.shape) == (2, 32, 32, 3)
        assert tuple(mask_b.shape) == (2, 16)
        assert tuple(targets_b.shape) == (2, 16)
        assert targets_b.dtype == tf.int32
        np.testing.assert_array_equal(
            weights_b.numpy(), mask_b.numpy().astype("float32"))
        ids = targets_b.numpy()
        assert ids.min() >= 0 and ids.max() < 32
