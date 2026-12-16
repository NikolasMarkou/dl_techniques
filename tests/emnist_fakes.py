"""A synthetic EMNIST MATLAB release, written in the release's own struct layout.

Shared by ``tests/test_datasets/test_emnist.py`` (the conversion and the loader) and
``tests/test_train/test_api/test_convert.py`` (the command), so both write one release and the
1.3 GB of published files is never needed. Two properties of the real files are reproduced on
purpose:

* the images are stored TRANSPOSED (``write_mat`` transposes on the way in, exactly as the release
  does), so a conversion that forgets the transpose serves a turned glyph and a test can see it;
* a row's pixels are its own index, so which rows a split serves is readable back from a batch
  (:func:`flat_rows`).

The sizes are tiny, so a caller patches ``emnist.EMNIST_SPECS`` with :data:`BALANCED_SPEC` and
:data:`LETTERS_SPEC` for the two splits this release holds.
"""

import dataclasses
from pathlib import Path
from typing import List

import numpy as np
from scipy.io import savemat

from dl_techniques.datasets.vision.emnist import EMNISTVariant

#: Sizes of the synthetic ``balanced`` split, and of the synthetic ``letters`` one.
N_TRAIN, N_TEST = 40, 8
N_LETTERS_TRAIN, N_LETTERS_TEST = 12, 4
CLASSES = 3

#: The table rows the synthetic release agrees with; a caller installs them with ``monkeypatch``.
BALANCED_SPEC = EMNISTVariant("balanced", CLASSES, N_TRAIN, N_TEST, 0, 2)
LETTERS_SPEC = EMNISTVariant("letters", CLASSES, N_LETTERS_TRAIN, N_LETTERS_TEST, 1, 3)

#: The two mapping shapes of the release: ``(class, ascii)`` and ``(label, upper, lower)``.
DIGITS_MAPPING: List[List[int]] = [[i, 48 + i] for i in range(CLASSES)]
LETTERS_MAPPING: List[List[int]] = [[i + 1, 65 + i, 97 + i] for i in range(CLASSES)]

#: A glyph with one inked row, so the transpose is visible: the release stores its transpose.
MARKER = np.zeros((28, 28), dtype=np.uint8)
MARKER[7, :] = 255
MARKER_ROW = 3


def flat_rows(n: int, offset: int) -> np.ndarray:
    """``n`` images of one flat fill each: train rows carry their index, test rows ``100 + index``."""
    return np.broadcast_to((offset + np.arange(n))[:, None, None].astype(np.uint8), (n, 28, 28)).copy()


def write_mat(path: Path, mapping, x_train, y_train, writers_train, x_test, y_test,
              writers_test) -> None:
    """Write the release's own struct, images stored TRANSPOSED exactly as the release stores them."""
    def block(x, y, writers):
        cube = np.zeros((1, 1), dtype=[("images", "O"), ("labels", "O"), ("writers", "O")])
        cube["images"][0, 0] = np.ascontiguousarray(x).transpose(0, 2, 1).reshape(len(x), 784)
        cube["labels"][0, 0] = np.asarray(y, dtype=np.uint8).reshape(-1, 1)
        cube["writers"][0, 0] = np.asarray(writers, dtype=np.uint16).reshape(-1, 1)
        return cube

    dataset = np.zeros((1, 1), dtype=[("train", "O"), ("test", "O"), ("mapping", "O")])
    dataset["train"][0, 0] = block(np.asarray(x_train, dtype=np.uint8), y_train, writers_train)
    dataset["test"][0, 0] = block(np.asarray(x_test, dtype=np.uint8), y_test, writers_test)
    dataset["mapping"][0, 0] = np.asarray(mapping, dtype=np.uint8)
    savemat(str(path), {"dataset": dataset})


@dataclasses.dataclass
class Synthetic:
    """The synthetic release and the truth of what it holds."""

    root: Path
    balanced: Path
    letters: Path
    balanced_x_train: np.ndarray
    balanced_y_train: np.ndarray
    letters_x_train: np.ndarray
    letters_y_train: np.ndarray


def synthetic(root: Path) -> Synthetic:
    """Write the synthetic release under ``root`` (created) and return it with its arrays."""
    root.mkdir(parents=True, exist_ok=True)
    b_x_train, b_y_train = flat_rows(N_TRAIN, 0), (np.arange(N_TRAIN) % CLASSES).astype(np.uint8)
    b_x_test, b_y_test = flat_rows(N_TEST, 100), (np.arange(N_TEST) % CLASSES).astype(np.uint8)
    l_x_train = flat_rows(N_LETTERS_TRAIN, 0)
    l_x_train[MARKER_ROW] = MARKER      # the one glyph whose orientation is asserted
    l_y_train = (1 + np.arange(N_LETTERS_TRAIN) % CLASSES).astype(np.uint8)
    l_x_test, l_y_test = flat_rows(N_LETTERS_TEST, 200), (1 + np.arange(N_LETTERS_TEST) % CLASSES).astype(np.uint8)
    balanced, letters = root / "emnist-balanced.mat", root / "emnist-letters.mat"
    write_mat(balanced, DIGITS_MAPPING, b_x_train, b_y_train, np.arange(1, N_TRAIN + 1),
              b_x_test, b_y_test, np.arange(1, N_TEST + 1))
    write_mat(letters, LETTERS_MAPPING, l_x_train, l_y_train, np.arange(N_LETTERS_TRAIN),
              l_x_test, l_y_test, np.arange(N_LETTERS_TEST))
    return Synthetic(root, balanced, letters, b_x_train, b_y_train, l_x_train, l_y_train)
