"""The trainers of the models moved to logits compile their losses on logits.

Guard for plan-2026-10-14T062616-81938e81 iteration 2 step 2.1 (D-142, D-144,
D-145, D-146). Each arm drives the trainer's own code, not a re-implementation:

- CoShNet: ``train_model`` runs up to its compile on a tiny stand-in dataset;
  the compiled loss must read logits.
- AccUNet: its three arms (``compile_model`` on logits, the one-hot synthetic labels, a multi-class
  ``run_training``) tested ``train.accunet.train_accunet``, which plan 0cf2bb0d deleted; the api's
  ``accunet`` family has its own contract tests (``test_image_segmentation_task.py``).
- DocScanner: the segmenter stage's loss is ``BinaryCrossentropy(from_logits=True)``.

The PowerMLP and NAM trainers are guarded in their own directories.
"""

import argparse

import keras
import pytest

from tests.classification_fakes import use_tiny_raw


class _StopAfterCompile(Exception):
    pass


def test_the_coshnet_trainer_compiles_from_logits(monkeypatch):
    from train.coshnet import train_coshnet as trainer

    monkeypatch.setattr(trainer, "setup_gpu", lambda **kwargs: None)
    use_tiny_raw(monkeypatch)
    seen = {}

    def stop(*args, **kwargs):
        raise _StopAfterCompile

    original_compile = keras.Model.compile

    def spy(self, *args, **kwargs):
        seen["loss"] = kwargs.get("loss")
        return original_compile(self, *args, **kwargs)

    monkeypatch.setattr(keras.Model, "compile", spy)
    monkeypatch.setattr(trainer, "create_callbacks", stop)
    args = argparse.Namespace(gpu=None, dataset="cifar10", batch_size=4, variant="tiny",
                              lr_schedule="constant", learning_rate=1e-3, epochs=1, patience=1,
                              seed=42, validation_split=None, max_samples=None)
    with pytest.raises(_StopAfterCompile):
        trainer.train_model(args)
    assert isinstance(seen["loss"], keras.losses.SparseCategoricalCrossentropy)
    assert seen["loss"].get_config()["from_logits"] is True


def test_the_doc_scanner_segmenter_loss_reads_logits():
    from train.doc_scanner import common

    config = common.DocScannerTrainingConfig(stage=common.STAGE_SEGMENTER)
    loss = common.build_loss(config)
    assert isinstance(loss, keras.losses.BinaryCrossentropy)
    assert loss.get_config()["from_logits"] is True
