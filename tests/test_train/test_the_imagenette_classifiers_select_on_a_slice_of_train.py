"""AlexNet's imagenette classification reads its data through the loader.

``create_imagenette_data`` (AlexNet) returns a selection split cut from train and a separate test split. The record reader and the CIFAR arrays
are replaced by fakes, so nothing touches the TFDS records or the Keras cache.

The BEiT and Energy-Transformer classification trainers this file also held (``build_datasets`` of ``train.beit.train_classification`` and
``train.energy_transformer.train_classification``, four parametrized tests and the no-second-reader test) are deleted with those trainers by
plan 0cf2bb0d (D-040); their data path is the api's ``image_classification`` task, which reads the same ``train.common.classification_data`` loader
(``tests/test_train/test_api/test_image_classification_end_to_end.py``, ``test_the_validation_stream_seam.py``). The two parametrized names were the only classifiers here besides AlexNet.
"""

import numpy as np

from tests.classification_fakes import use_fake_imagenette


def test_alexnet_reads_imagenette_through_the_loader(monkeypatch) -> None:
    from train.alexnet import train_alexnet as module

    use_fake_imagenette(monkeypatch)
    config = module.TrainingConfig(dataset="imagenette", image_size=227, batch_size=6, seed=3)
    # 227 px keeps the model's own input; use a cap so the fake 60-image train set suffices
    data = module.create_imagenette_data(config)
    assert (data.n_train, data.n_select, data.n_test) == (54, 6, 20)
    x, _ = next(iter(data.train_ds))
    assert x.shape == (6, 227, 227, 3) and np.isfinite(x.numpy()).all()
