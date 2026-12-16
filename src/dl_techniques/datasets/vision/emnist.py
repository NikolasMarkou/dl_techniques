"""EMNIST: the six MATLAB splits prepared as Keras arrays, and the loader that serves them.

The source is the six MATLAB files published with the EMNIST paper (Cohen, Afshar, Tapson
and van Schaik, 2017), one per split, under :data:`EMNIST_SOURCE_DEFAULT_ROOT`:

===========  ==========  ==========  ========  =================
variant      train       test        classes   mapping columns
===========  ==========  ==========  ========  =================
``balanced``   112,800      18,800        47   ``(47, 2)`` index, ascii
``byclass``    697,932     116,323        62   ``(62, 2)`` index, ascii
``bymerge``    697,932     116,323        47   ``(47, 2)`` index, ascii
``digits``     240,000      40,000        10   ``(10, 2)`` index, ascii
``letters``    124,800      20,800        26   ``(26, 3)`` label, upper, lower
``mnist``       60,000      10,000        10   ``(10, 2)`` index, ascii
===========  ==========  ==========  ========  =================

Three properties of those files are MEASURED here rather than taken on trust, because each
of them silently produces a wrong dataset when it is missed:

**The images are stored transposed.** ``dataset.train.images`` is ``(N, 784)`` in the MAT
file's own (column-major) layout; a row read as ``(28, 28)`` comes out as the image turned a
quarter turn. The conversion applies ONE per-image transpose, ``transpose(0, 2, 1)``, and a
test holds it against ``keras.datasets.mnist``. Over the ten digits, the correlation of the
per-class mean images of ``emnist-mnist`` with MNIST's own is 0.48 to 0.95 (mean 0.80) after
the transpose, 0.21 to 0.88 (mean 0.46) for the file's own layout, and 0.29 to 0.85 (mean
0.64) for the "transpose and then flip left-right" snippet the internet repeats: the plain
transpose is the better match for ALL TEN digits (measured 2026-12-16, full train split).

**``emnist-letters`` labels are 1-based, every other split's are 0-based.** The conversion
maps a raw label to its CLASS INDEX through ``mapping[:, 0]``, so all six splits are served
0-based, uniformly; ``mapping.json`` records how far the raw label was shifted
(``first_label``, a note, and the raw ASCII table), so the original encoding is recoverable.

**``emnist-mnist`` is not ``keras.datasets.mnist``.** It is the same published digits but a
different draw of the NIST source: its training pixels in ``[0, 1]`` have mean 0.17330445 and
standard deviation 0.33172007, where the Keras array gives 0.13066048 and 0.30810780. The
split sizes agree; the images do not, byte for byte. Do not use it as a stand-in for the
Keras split in a comparison.

The prepared form is one ``.npz`` per split plus one ``mapping.json`` under
:data:`EMNIST_KERAS_DEFAULT_ROOT`, written by :func:`convert_emnist` (the body of
``python -m train convert emnist``). ``mapping.json`` is the ONE home of every measured
number about the splits, the class names included: the class names are the ASCII column of
the source's own mapping table (``chr(mapping[i, 1])``), so nothing is retyped by hand and a
class name cannot drift from the data. Its ``mean`` and ``std`` are the population statistics
of the ``[0, 1]``-scaled training images in float64, and a test recomputes them from the
arrays it describes.

Module scope imports ``numpy``, ``scipy`` and the standard library only, so ``python -m train
convert emnist`` never loads TensorFlow; TensorFlow is imported inside the pipeline functions
(the same reason ``uvdoc`` imports ``h5py`` lazily).
"""

import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.io import loadmat

from dl_techniques.utils.logger import logger

if TYPE_CHECKING:   # the annotation of EMNISTData only; a real import here is the defect the tests name
    import tensorflow as tf

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

#: The six splits, in the order the MATLAB files name them.
EMNIST_VARIANTS: Tuple[str, ...] = ("balanced", "byclass", "bymerge", "digits", "letters", "mnist")

#: The MATLAB file of one split, relative to the source directory.
EMNIST_MAT_NAME = "emnist-{variant}.mat"

#: Where the published MATLAB files live on the data volume; a caller overrides it.
EMNIST_SOURCE_DEFAULT_ROOT = "/media/arxwn/data0_4tb/datasets/emnist"
#: Where :func:`convert_emnist` writes and :func:`load_emnist` reads; a caller overrides it.
EMNIST_KERAS_DEFAULT_ROOT = "/media/arxwn/data0_4tb/datasets/emnist/keras"

#: The version of the prepared layout, ``mapping.json`` and the file names.
EMNIST_FORMAT_VERSION = 1

#: The native side of an EMNIST image, and its shape with one channel.
EMNIST_IMAGE_SIDE = 28
EMNIST_IMAGE_SHAPE: Tuple[int, int, int] = (28, 28, 1)

#: ``npz`` keys of one prepared split.
EMNIST_ARRAY_KEYS: Tuple[str, ...] = (
    "x_train", "y_train", "x_test", "y_test", "writers_train", "writers_test")

#: The name of the record beside the arrays; it is also what says a directory is ours.
EMNIST_RECORD_NAME = "mapping.json"
#: The name of the generated usage document under the prepared root.
EMNIST_README_NAME = "README.md"

#: ``normalize`` modes of :class:`EMNISTConfig`.
EMNIST_NORMALIZE_MODES: Tuple[str, ...] = ("standardize", "unit")
#: The channel counts :class:`EMNISTConfig` accepts (3 repeats the single channel).
EMNIST_CHANNELS: Tuple[int, ...] = (1, 3)
#: The splits :func:`load_emnist` serves, with the protocol of the other labelled-image loaders.
EMNIST_SPLITS: Tuple[str, ...] = ("train", "select", "test")


class EmnistError(Exception):
    """The source is not the EMNIST release this module knows, or a prepared split is not ours."""


@dataclasses.dataclass(frozen=True)
class EMNISTVariant:
    """What one split of the release holds, and what the prepared arrays must hold.

    The counts are measured from the published files (2026-12-16) and are the contract
    :func:`check_emnist_source` refuses a disagreement with: a truncated download, a renamed
    file or a variant read with another variant's name is a refusal, not a smaller dataset.

    :param name: The split's name (``emnist-<name>.mat``).
    :param num_classes: Classes the mapping table holds.
    :param train_size: Training images.
    :param test_size: Test images.
    :param first_label: The raw label of the first mapping row (0, or 1 for ``letters``).
    :param mapping_columns: Columns of the source's mapping table.
    """

    name: str
    num_classes: int
    train_size: int
    test_size: int
    first_label: int
    mapping_columns: int

    @property
    def shifted(self) -> bool:
        """Whether the raw labels are not the class indices (``letters`` only)."""
        return self.first_label != 0


#: One row per split of the release.
EMNIST_SPECS: Dict[str, EMNISTVariant] = {
    "balanced": EMNISTVariant("balanced", 47, 112800, 18800, 0, 2),
    "byclass": EMNISTVariant("byclass", 62, 697932, 116323, 0, 2),
    "bymerge": EMNISTVariant("bymerge", 47, 697932, 116323, 0, 2),
    "digits": EMNISTVariant("digits", 10, 240000, 40000, 0, 2),
    "letters": EMNISTVariant("letters", 26, 124800, 20800, 1, 3),
    "mnist": EMNISTVariant("mnist", 10, 60000, 10000, 0, 2),
}

#: What :func:`load_emnist` says about a split's provenance in its log line.
EMNIST_SPLIT_PROVENANCE = {
    "train": "the MATLAB train split minus the seeded selection slice",
    "select": "a seeded validation_split slice of the MATLAB train split",
    "test": "the MATLAB test split, in a seeded order",
}


def spec_of(variant: str) -> EMNISTVariant:
    """The table row of one split, refused by name when it is not a split of the release."""
    if variant not in EMNIST_SPECS:
        raise ValueError(f"Unknown variant {variant!r}; choose one of {list(EMNIST_VARIANTS)}")
    return EMNIST_SPECS[variant]


# ---------------------------------------------------------------------
# The MATLAB source
# ---------------------------------------------------------------------

def source_file(source_root: Union[str, "os.PathLike[str]"], variant: str) -> Path:
    """The MATLAB file of one split under ``source_root``."""
    spec_of(variant)
    return Path(source_root) / EMNIST_MAT_NAME.format(variant=variant)


def check_emnist_source(
        source_root: Union[str, "os.PathLike[str]"], variants: Sequence[str] = EMNIST_VARIANTS,
) -> Dict[str, Path]:
    """The MATLAB file of every wanted split, or a refusal naming what is missing.

    Path tests only: nothing is read and nothing is written, so a caller can refuse a source
    directory before it creates an output directory.

    :param source_root: The directory that holds ``emnist-<variant>.mat``.
    :param variants: The split names wanted.
    :return: ``{variant: path}``.
    :raises EmnistError: A wanted file is missing, or ``source_root`` is not a directory.
    """
    root = Path(source_root)
    if not root.is_dir():
        raise EmnistError(f"Invalid value for 'root': {str(root)!r} is not a directory")
    found: Dict[str, Path] = {}
    missing = []
    for variant in variants:
        path = source_file(root, variant)
        if path.is_file():
            found[variant] = path
        else:
            missing.append(str(path))
    if missing:
        raise EmnistError(
            f"Invalid value for 'root': {str(root)!r} does not hold the EMNIST MATLAB files "
            f"({', '.join(missing)} missing)")
    return found


def _mat_struct(path: Path, variant: str) -> Dict[str, Any]:
    """The ``dataset`` struct of one MATLAB file, with the checks the format deserves.

    ``scipy.io.loadmat`` reads MATLAB v5; these files are v5 with deflated blocks. The struct is
    ``dataset.train.{images,labels,writers}``, ``dataset.test.{...}`` and ``dataset.mapping``.

    :raises EmnistError: The file is not readable as v5, or holds no ``dataset`` struct.
    """
    try:
        document = loadmat(str(path))
    except (OSError, ValueError, NotImplementedError) as exc:
        raise EmnistError(
            f"{path} cannot be read as a MATLAB v5 file ({exc}); the EMNIST release is v5, so a "
            "v7.3/HDF5 file under this name is something else") from exc
    if "dataset" not in document:
        raise EmnistError(f"{path} holds no 'dataset' struct; it is not an EMNIST MATLAB file")
    struct = document["dataset"][0, 0]
    for side in ("train", "test"):
        if side not in struct.dtype.names:
            raise EmnistError(f"{path} holds no 'dataset.{side}' of an EMNIST file")
    return struct


def read_emnist_mat(path: Union[str, "os.PathLike[str]"], variant: str) -> "EMNISTMat":
    """One MATLAB split, transposed, re-indexed and checked against :data:`EMNIST_SPECS`.

    The heavy half of the conversion: it reads the whole file (about 550 MB of images for
    ``byclass``), applies the ONE per-image transpose that puts the glyphs upright
    (``transpose(0, 2, 1)``; see the module docstring for the measurement) and maps every raw
    label to its class index through the file's own mapping table, so a 1-based split is served
    like the others.

    :param path: The ``emnist-<variant>.mat`` file.
    :param variant: The split it holds.
    :return: The four arrays, the writer ids, the class names and the raw mapping table.
    :raises EmnistError: A count, a shape or the mapping table disagrees with the release.
    """
    spec = spec_of(variant)
    struct = _mat_struct(Path(path), variant)
    mapping = np.asarray(struct["mapping"])
    if mapping.shape != (spec.num_classes, spec.mapping_columns):
        raise EmnistError(
            f"{path}: mapping is {mapping.shape} and {variant} is {spec.num_classes} classes of "
            f"{spec.mapping_columns} columns")
    if list(mapping[:, 0].astype(int)) != [spec.first_label + i for i in range(spec.num_classes)]:
        raise EmnistError(
            f"{path}: the mapping's first column is {list(mapping[:, 0].astype(int))[:4]}..., and "
            f"{variant}'s labels run from {spec.first_label} to {spec.first_label + spec.num_classes - 1}")

    sides: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for side, expected in (("train", spec.train_size), ("test", spec.test_size)):
        block = struct[side][0, 0]
        images = np.asarray(block["images"], dtype=np.uint8)
        labels = np.asarray(block["labels"]).ravel()
        writers = np.asarray(block["writers"]).ravel()
        if images.shape != (expected, EMNIST_IMAGE_SIDE ** 2):
            raise EmnistError(
                f"{path}: dataset.{side}.images is {images.shape} and {variant} holds "
                f"({expected}, {EMNIST_IMAGE_SIDE ** 2})")
        if labels.shape != (expected,) or writers.shape != (expected,):
            raise EmnistError(
                f"{path}: dataset.{side} holds {labels.shape[0]} labels and {writers.shape[0]} "
                f"writers against {expected} images")
        # The LUT is the mapping's own first column: class index = row number, whatever the raw
        # labels are (0-based for five splits, 1-based for letters).
        lut = np.full(256, -1, dtype=np.int16)
        lut[mapping[:, 0].astype(int)] = np.arange(spec.num_classes, dtype=np.int16)
        indices = lut[labels.astype(int)]
        if (indices < 0).any():
            unknown = sorted(set(labels[indices < 0].astype(int).tolist()))
            raise EmnistError(f"{path}: dataset.{side}.labels holds {unknown[:5]}..., not in the mapping")
        sides[side] = (images, indices.astype(np.uint8), writers.astype(np.uint16))

    # The ONE transform: the MAT file's images are stored transposed relative to the glyph.
    x = {side: sides[side][0].reshape(-1, EMNIST_IMAGE_SIDE, EMNIST_IMAGE_SIDE).transpose(0, 2, 1)
         for side in sides}
    return EMNISTMat(
        variant=variant,
        x_train=x["train"], y_train=sides["train"][1], writers_train=sides["train"][2],
        x_test=x["test"], y_test=sides["test"][1], writers_test=sides["test"][2],
        class_names=[chr(int(row[1])) for row in mapping],
        mapping=[[int(value) for value in row] for row in mapping],
        first_label=spec.first_label,
    )


@dataclasses.dataclass
class EMNISTMat:
    """One MATLAB split, transposed and re-indexed, before it is written.

    :param variant: The split's name.
    :param x_train, y_train, writers_train: The train images ``(N, 28, 28)`` ``uint8``, their
        class indices ``(N,)`` ``uint8`` and their writer ids ``(N,)`` ``uint16``.
    :param x_test, y_test, writers_test: The same for the test split.
    :param class_names: One name per class, from the file's own ASCII column.
    :param mapping: The source's mapping table, as a list of rows.
    :param first_label: The raw label of the first mapping row.
    """

    variant: str
    x_train: np.ndarray
    y_train: np.ndarray
    writers_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    writers_test: np.ndarray
    class_names: List[str]
    mapping: List[List[int]]
    first_label: int


def _statistics(pixels: np.ndarray) -> Tuple[List[float], List[float]]:
    """The population per-channel mean and standard deviation of ``[0, 1]`` images, in float64."""
    flat = pixels.reshape(-1, 1).astype(np.float64) / 255.0
    return [float(flat.mean())], [float(flat.std())]


# ---------------------------------------------------------------------
# Prepared arrays
# ---------------------------------------------------------------------

def prepared_dir(root: Optional[Union[str, "os.PathLike[str]"]] = None) -> Path:
    """The prepared root, or :data:`EMNIST_KERAS_DEFAULT_ROOT` when ``root`` is ``None``."""
    return Path(EMNIST_KERAS_DEFAULT_ROOT if root is None else root)


def array_file(root: Optional[Union[str, "os.PathLike[str]"]], variant: str) -> Path:
    """The ``.npz`` of one prepared split."""
    spec_of(variant)
    return prepared_dir(root) / f"emnist_{variant}.npz"


def find_prepared_emnist(
        root: Optional[Union[str, "os.PathLike[str]"]] = None,
) -> Tuple[Path, bool]:
    """Whether every split is prepared under ``root``, by path tests only.

    Imports neither numpy nor TensorFlow, reads no array and creates nothing, so a caller can
    refuse a missing dataset before it claims a run directory (the Imagenette record check of
    :mod:`dl_techniques.datasets.vision.imagenette`).

    :param root: The prepared root; ``None`` is :data:`EMNIST_KERAS_DEFAULT_ROOT`.
    :return: ``(directory looked at, found)``; ``found`` is ``True`` when the record and all six
        ``.npz`` files are files.
    """
    here = prepared_dir(root)
    found = (here / EMNIST_RECORD_NAME).is_file() and all(
        array_file(here, variant).is_file() for variant in EMNIST_VARIANTS)
    return here, found


@dataclasses.dataclass
class EMNISTArrays:
    """One prepared split, in memory.

    :param variant: The split's name.
    :param x_train, y_train: ``(N, 28, 28)`` ``uint8`` images in ``[0, 255]`` and their
        0-based class indices ``(N,)`` ``uint8``.
    :param x_test, y_test: The same for the test split.
    :param writers_train, writers_test: Writer ids, ``uint16``; carried through, never used by
        the classification pipeline.
    :param class_names: One name per class.
    :param mean, std: The per-channel statistics of the ``[0, 1]`` TRAIN images, as
        :data:`EMNIST_RECORD_NAME` recorded them.
    :param record: The parsed record, the provenance of every number above.
    """

    variant: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    writers_train: np.ndarray
    writers_test: np.ndarray
    class_names: List[str]
    mean: List[float]
    std: List[float]
    record: Dict[str, Any]

    @property
    def num_classes(self) -> int:
        """Classes in the split."""
        return len(self.class_names)

    @property
    def n_train(self) -> int:
        """Training images."""
        return int(self.x_train.shape[0])

    @property
    def n_test(self) -> int:
        """Test images."""
        return int(self.x_test.shape[0])


def read_record(root: Optional[Union[str, "os.PathLike[str]"]] = None) -> Dict[str, Any]:
    """The prepared record of :data:`EMNIST_RECORD_NAME`; a missing or unreadable one is refused."""
    path = prepared_dir(root) / EMNIST_RECORD_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: the EMNIST splits are not prepared under {str(prepared_dir(root))!r}. "
            "Run `python -m train convert emnist root=<the MATLAB directory> out=<this directory>`.")
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except json.JSONDecodeError as exc:
        raise EmnistError(f"{path} is not valid JSON ({exc}); the prepared root is damaged, convert again") from exc
    if record.get("format_version") != EMNIST_FORMAT_VERSION:
        raise EmnistError(
            f"{path} is format version {record.get('format_version')!r} and this reader knows "
            f"{EMNIST_FORMAT_VERSION}; convert again into a new directory")
    return record


def read_emnist_arrays(
        variant: str, root: Optional[Union[str, "os.PathLike[str]"]] = None,
) -> EMNISTArrays:
    """One prepared split, read whole into memory.

    This is the ONE place a prepared split is read, and the seam a test replaces: the loader
    above it never opens a file, so the split protocol is audited without the 1.3 GB of source.

    The whole split is held in memory once (about 550 MB of images for ``byclass`` train), which
    is what the other in-memory loaders of this package do; a caller that wants fewer training
    images caps the pool with :attr:`EMNISTConfig.max_samples`, which bounds training and not
    the read.

    :param variant: One of :data:`EMNIST_VARIANTS`.
    :param root: The prepared root; ``None`` is :data:`EMNIST_KERAS_DEFAULT_ROOT`.
    :return: The arrays, the class names and the recorded statistics.
    :raises FileNotFoundError: The split is not prepared.
    :raises EmnistError: The arrays disagree with the record that describes them (a damaged or
        hand-edited root), naming the key.
    """
    spec = spec_of(variant)
    record = read_record(root)
    entry = record["variants"].get(variant)
    if entry is None:
        raise EmnistError(f"the prepared record of {str(prepared_dir(root))!r} holds no {variant!r}")
    path = array_file(root, variant)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: run `python -m train convert emnist out={str(prepared_dir(root))}`")
    with np.load(path, allow_pickle=False) as packed:
        missing = [key for key in EMNIST_ARRAY_KEYS if key not in packed]
        if missing:
            raise EmnistError(f"{path} holds no {missing[0]!r}; it is not a prepared EMNIST split")
        arrays = {key: packed[key] for key in EMNIST_ARRAY_KEYS}
    image_shape = (EMNIST_IMAGE_SIDE, EMNIST_IMAGE_SIDE)
    expected = {"x_train": (spec.train_size, *image_shape), "y_train": (spec.train_size,),
                "writers_train": (spec.train_size,), "x_test": (spec.test_size, *image_shape),
                "y_test": (spec.test_size,), "writers_test": (spec.test_size,)}
    for key, shape in expected.items():
        if tuple(arrays[key].shape) != shape:
            raise EmnistError(f"{path}: {key} is {tuple(arrays[key].shape)} and {variant} holds {shape}")
    return EMNISTArrays(
        variant=variant,
        x_train=arrays["x_train"], y_train=arrays["y_train"],
        x_test=arrays["x_test"], y_test=arrays["y_test"],
        writers_train=arrays["writers_train"], writers_test=arrays["writers_test"],
        class_names=[str(name) for name in entry["class_names"]],
        mean=[float(value) for value in entry["mean"]], std=[float(value) for value in entry["std"]],
        record=record,
    )


# ---------------------------------------------------------------------
# The conversion
# ---------------------------------------------------------------------

def _write_bytes(path: Path, blob: bytes) -> None:
    """Write ``blob`` whole or not at all: to ``<path>.tmp``, then ``os.replace``."""
    temporary = Path(str(path) + ".tmp")
    temporary.write_bytes(blob)
    os.replace(str(temporary), str(path))


def _write_text(path: Path, text: str) -> None:
    """Write ``text`` whole or not at all: to ``<path>.tmp``, then ``os.replace``."""
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(str(temporary), str(path))


def _sha256(path: Path) -> str:
    """The digest of a source file, so a rerun can say whether it is the file it converted."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _npz_bytes(arrays: Dict[str, np.ndarray]) -> bytes:
    """The ``.npz`` of one split, deflated, as bytes (so it can be written atomically)."""
    import io

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def _write_readme(out: Path, record: Dict[str, Any]) -> None:
    """The usage document of the prepared root, generated from the record that is the truth."""
    rows = []
    for variant in EMNIST_VARIANTS:
        entry = record["variants"].get(variant)
        if entry is None:
            continue
        rows.append(
            f"| `{variant}` | {entry['counts']['train']:,} | {entry['counts']['test']:,} | "
            f"{entry['num_classes']} | {entry['mean'][0]:.8f} | {entry['std'][0]:.8f} | "
            f"`{os.path.basename(entry['source']['file'])}` | `{entry['source']['sha256'][:12]}` |")
    absent = [variant for variant in EMNIST_VARIANTS if variant not in record["variants"]]
    not_converted = (
        f"\nA later run of `convert emnist` did not name {', '.join('`' + name + '`' for name in absent)}, so "
        f"{'that split is' if len(absent) == 1 else 'those splits are'} not prepared here: convert with "
        f"`variants={','.join(absent)}` to add {'it' if len(absent) == 1 else 'them'}.\n"
        if absent else "")
    body = f"""# EMNIST, prepared for Keras

Written by `python -m train convert emnist` on {record['created']} from the MATLAB files under
`{record['source_root']}`. Nothing here is hand-edited: every number below comes from the
conversion that wrote the arrays beside this file.

Read one split with the library (`pip install -e .` from the repository root):

```python
from dl_techniques.datasets.vision.emnist import load_emnist, EMNISTConfig

data = load_emnist("test", EMNISTConfig(variant="balanced", batch_size=256))
for images, labels in data.dataset.take(1):
    print(images.shape, images.dtype, labels.shape, data.class_names[:5])
```

Or read the arrays directly, with no TensorFlow in the loop:

```python
from dl_techniques.datasets.vision.emnist import read_emnist_arrays

split = read_emnist_arrays("digits")           # root=None uses this directory's default
print(split.x_train.shape, split.class_names, split.mean, split.std)
```

## Layout

| File | What it holds |
| --- | --- |
| `emnist_<variant>.npz` | `x_train` `(N, 28, 28)` `uint8` in `[0, 255]`, `y_train` `(N,)` `uint8` 0-based class indices, `x_test`, `y_test`, `writers_train`, `writers_test` `uint16` |
| `mapping.json` | the record of every split: counts, class names, the source's ASCII mapping table, the source file's sha256, the measured `[0, 1]` train mean/std, and the provenance notes below |
| `README.md` | this file |

`mapping.json` is the one home of the class names and of the statistics. The class names are
the ASCII column of the source's own mapping table (`chr(mapping[i, 1])`), so they are not
retyped; `mean`/`std` are the population statistics of the `[0, 1]`-scaled TRAIN images, in
float64, measured by the conversion.

## Splits

| variant | train | test | classes | mean | std | source | sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}
{not_converted}
`balanced`, `bymerge` and `byclass` label the merged upper/lowercase pairs as the merged
character (`bymerge` has 47 classes: the ten digits, the 26 capitals, and the eleven lowercase
letters whose shapes differ from their capital; `byclass` keeps all 62).

## Three things the MATLAB files do not tell you

1. **The images are stored transposed.** A row of `dataset.train.images` read as `(28, 28)`
   shows the glyph turned a quarter turn. The conversion applies one per-image
   `transpose(0, 2, 1)`. Measured against `keras.datasets.mnist` over the ten digits (the
   correlation of the per-class mean images with MNIST's own): 0.48 to 0.95, mean 0.80, after
   the transpose; 0.21 to 0.88, mean 0.46, for the file's own layout; and 0.29 to 0.85, mean
   0.64, for the "transpose then flip left-right" snippet the internet repeats. The plain
   transpose is the better match for all ten digits.
2. **`emnist-letters` labels are 1-based** (`A` is 1) where the other five splits are 0-based.
   The conversion maps every raw label through the source's own mapping table, so all six
   splits are served 0-based; `first_label` in `mapping.json` records the shift.
3. **`emnist-mnist` is not `keras.datasets.mnist`.** The sizes agree (60,000/10,000) and the
   digits are the same published source, but the images are not byte-identical: the train mean
   of the `[0, 1]` pixels is 0.17330445 here against 0.13066048 there. Do not use one as a
   stand-in for the other in a comparison.

## Provenance

The source is the MATLAB release of EMNIST published with Cohen, Afshar, Tapson and van
Schaik, *EMNIST: an extension of MNIST to handwritten letters* (arXiv:1702.05373). The
`.mat` files are MATLAB v5 (`scipy.io.loadmat` reads them; they are not v7.3/HDF5). The
`mnist`, `digits`, `letters`, `bymerge`, `balanced` and `byclass` splits, and the 47/62-class
merges, are the release's own; nothing is re-split here beyond the seeded held-out slice the
loader takes out of train for selection, which is computed at load time and never written.
"""
    _write_text(out / EMNIST_README_NAME, body)


def convert_emnist(
        source_root: Union[str, "os.PathLike[str]"] = EMNIST_SOURCE_DEFAULT_ROOT,
        out: Union[str, "os.PathLike[str]"] = EMNIST_KERAS_DEFAULT_ROOT,
        variants: Optional[Sequence[str]] = None,
) -> str:
    """Write the MATLAB splits under ``out`` as Keras arrays; return the output directory.

    Resumable and never deleting. Each ``.npz`` is written to ``.tmp`` and moved into place with
    ``os.replace``, so a killed run leaves whole files; a split whose file is already there and
    whose recorded source sha256 is unchanged is skipped, and one converted from another source
    file is converted again (its digest is the resume key, not its mtime). A directory that
    holds files and no :data:`EMNIST_RECORD_NAME` is refused rather than written into: it is not
    the output of this command.

    The record is written LAST, so a directory without it is an unfinished conversion and
    :func:`find_prepared_emnist` says so.

    :param source_root: The directory that holds ``emnist-<variant>.mat``.
    :param out: Where to write. Created if absent; an existing one must be empty or an earlier
        output of this same function.
    :param variants: The splits to convert; ``None`` is all six.
    :return: ``str(out)``, the one thing the command line prints.
    :raises EmnistError: The source is missing, malformed, or not the release (see
        :func:`check_emnist_source`), or ``out`` is not ours (it IS ``source_root``, it is a file,
        or it holds files and no :data:`EMNIST_RECORD_NAME`).
    :raises ValueError: A name in ``variants`` is not a split of the release (:func:`spec_of`).
        The command line refuses it earlier, as a ``ConfigError``, before anything is created.
    """
    wanted = list(EMNIST_VARIANTS if variants is None else variants)
    for variant in wanted:
        spec_of(variant)   # refused by name before anything is created
    source = check_emnist_source(source_root, wanted)

    target = Path(out)
    record_path = target / EMNIST_RECORD_NAME
    previous = None
    if target.resolve() == Path(source_root).resolve():
        # Refused before the foreign-directory rule below, which would say the same thing less
        # clearly: writing into the source directory would put the arrays beside the files a
        # resume then reads, and the command line's `_check_roots` refuses it too.
        raise EmnistError(
            f"Invalid value for 'out': {str(target)!r} IS 'root'; write to a subdirectory of it or beside it, "
            "never over the source files")
    if target.exists() and not target.is_dir():
        raise EmnistError(f"Invalid value for 'out': {str(target)!r} exists and is not a directory")
    if target.is_dir() and any(target.iterdir()) and not record_path.is_file():
        raise EmnistError(
            f"Invalid value for 'out': {str(target)!r} holds files and no {EMNIST_RECORD_NAME}, so it is not the "
            "output of this command; give a new or empty directory")
    if record_path.is_file():
        previous = read_record(target)

    target.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now().isoformat(timespec="seconds")
    entries: Dict[str, Any] = {}
    for variant in wanted:
        spec = spec_of(variant)
        path = source[variant]
        digest = _sha256(path)
        kept = None if previous is None else previous["variants"].get(variant)
        if kept is not None and kept["source"]["sha256"] == digest:
            entries[variant] = kept
            logger.info("emnist: %s is already converted from this source file", variant)
            continue
        logger.info("emnist: reading %s (%.0f MB)", path.name, path.stat().st_size / 1e6)
        raw = read_emnist_mat(path, variant)
        mean, std = _statistics(raw.x_train)
        blob = _npz_bytes({"x_train": raw.x_train, "y_train": raw.y_train,
                           "x_test": raw.x_test, "y_test": raw.y_test,
                           "writers_train": raw.writers_train, "writers_test": raw.writers_test})
        _write_bytes(array_file(target, variant), blob)
        entries[variant] = {
            "num_classes": spec.num_classes,
            "class_names": raw.class_names,
            "mapping_ascii": raw.mapping,
            "first_label": raw.first_label,
            "counts": {"train": spec.train_size, "test": spec.test_size},
            "mean": [round(value, 8) for value in mean],
            "std": [round(value, 8) for value in std],
            "source": {"file": str(path), "bytes": path.stat().st_size, "sha256": digest},
            "bytes": len(blob),
        }
        logger.info("emnist: wrote %s (%d classes, %.0f MB)", array_file(target, variant).name,
                    spec.num_classes, len(blob) / 1e6)
    # A resume that names a subset keeps the other splits' entries, so an incremental run never
    # drops what an earlier one wrote (the arrays stay on disk either way).
    if previous is not None:
        for variant, entry in previous["variants"].items():
            entries.setdefault(variant, entry)

    record: Dict[str, Any] = {
        "format_version": EMNIST_FORMAT_VERSION,
        "dataset": "emnist",
        "source_root": str(Path(source_root).resolve()),
        "created": started,
        "orientation": "dataset.<side>.images is (N, 784) and is stored transposed; converted "
                       "with reshape(-1, 28, 28).transpose(0, 2, 1) (measured against keras.datasets.mnist)",
        "labels": "class index = row number of the source's mapping table; first_label is the raw "
                  "label of row 0 (1 for letters, 0 for every other split)",
        "pixel_range": [0, 255],
        "image_shape": list(EMNIST_IMAGE_SHAPE),
        "variants": entries,
    }
    _write_readme(target, record)
    _write_text(record_path, json.dumps(record, indent=1, sort_keys=True) + "\n")
    logger.info("emnist: %d split(s) prepared under %s", len(entries), target)
    return str(target)


# ---------------------------------------------------------------------
# The loader
# ---------------------------------------------------------------------

@dataclasses.dataclass
class EMNISTConfig:
    """Configuration for :func:`load_emnist`.

    ``augment`` applies to the ``train`` split only; ``select`` and ``test`` are never augmented.
    The hook sees the ``[0, 1]`` image BEFORE normalization, whatever ``normalize`` is (the
    package rule: augmenting normalized data saturates it).

    :param variant: One of :data:`EMNIST_VARIANTS`.
    :param batch_size: Batch size of the pipeline.
    :param normalize: ``"standardize"`` (``(x / 255 - mean) / std`` with the split's own
        measured statistics) or ``"unit"`` (``x / 255``).
    :param channels: ``1``, or ``3`` to repeat the single channel for a three-channel model.
    :param augment: Train-time augmentation through ``augment_hook``.
    :param augment_hook: A train augmentation hook
        (:mod:`dl_techniques.datasets.vision.augment_hook`) run on the ``[0, 1]`` image. Needs
        ``augment``.
    :param validation_split: Fraction of the train split held out as the selection split.
    :param seed: Seed of the selection permutation and of the test order, and of the shuffle and
        the augmentation unless ``stream_seed`` is given.
    :param stream_seed: Seed of the train shuffle and the train augmentation only; ``None`` means
        ``seed``. ``0`` is a seed, not "unset". It never reaches the split.
    :param max_samples: Smoke-run cap on the train pool (the test split is never capped).
    :param root: The prepared root; ``None`` is :data:`EMNIST_KERAS_DEFAULT_ROOT`.
    :param num_parallel_calls: ``tf.data`` parallelism of the map; ``None`` is ``AUTOTUNE``.
    :param shuffle: ``False`` reads the ``train`` split in the seeded-permutation order of its
        rows instead of shuffling it; ``True`` (the default) reshuffles on every pass. No other
        split reads it. ``False`` is refused with ``augment`` on the ``train`` split.
    """

    variant: str = "balanced"
    batch_size: int = 128
    normalize: str = "standardize"
    channels: int = 1
    augment: bool = False
    augment_hook: Optional[Callable[..., Any]] = None
    validation_split: float = 0.1
    seed: int = 0
    stream_seed: Optional[int] = None
    max_samples: Optional[int] = None
    root: Optional[str] = None
    num_parallel_calls: Optional[int] = None
    shuffle: bool = True


class EMNISTData(NamedTuple):
    """One split: the batched dataset plus what a trainer needs about it.

    ``dataset`` is a ``tf.data.Dataset``; the annotation is a string so this module still imports
    no TensorFlow at module scope (the prepared-array reader and the converter share it).
    """

    dataset: "tf.data.Dataset"
    num_samples: int
    steps_per_epoch: int
    num_classes: int
    class_names: List[str]
    variant: str
    mean: List[float]
    std: List[float]
    split: str


def _check_config(config: EMNISTConfig) -> None:
    """Refuse a setting that would build the wrong pipeline, naming it."""
    from dl_techniques.datasets.vision.splits import check_validation_split

    spec_of(config.variant)
    if config.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {config.batch_size}")
    if config.normalize not in EMNIST_NORMALIZE_MODES:
        raise ValueError(f"normalize must be one of {list(EMNIST_NORMALIZE_MODES)}, got {config.normalize!r}")
    if config.channels not in EMNIST_CHANNELS:
        raise ValueError(f"channels must be one of {list(EMNIST_CHANNELS)}, got {config.channels!r}")
    if config.augment_hook is not None and not config.augment:
        raise ValueError("augment_hook needs augment=True: it would never run")
    check_validation_split(config.validation_split)


def emnist_examples(
        split: str, config: EMNISTConfig, arrays: Optional[EMNISTArrays] = None,
) -> Tuple["Any", int]:
    """The unbatched, normalized ``(image, label)`` examples of one EMNIST split.

    The rows come from the seeded permutation of the TRAIN split (selection first) and, for
    ``"test"``, an independent seeded order of the test split: exactly the arithmetic of
    :func:`dl_techniques.datasets.vision.splits.seeded_split_indices`, so this loader cannot
    disagree with the in-memory and Imagenette loaders about which rows a seed picks.

    ``"train"`` is shuffled (unless ``config.shuffle`` is ``False``, the seeded order of its
    rows) and reshuffles on every pass; nothing is batched or repeated, so a caller can map per
    example before it batches (the self-supervised trainers do).

    :param split: ``"train"``, ``"select"`` or ``"test"``.
    :param config: The pipeline settings (``batch_size`` is not used here).
    :param arrays: The split in memory, or ``None`` to read it through :func:`read_emnist_arrays`
        (the tests pass it, so no prepared root is needed).
    :return: ``(dataset, n)``: ``float32`` images normalized per ``config.normalize`` and
        ``int32`` labels, and the number of examples.
    :raises ValueError: A bad ``split`` or setting, or a selection slice holding out zero rows.
    :raises FileNotFoundError: The split is not prepared.
    """
    import tensorflow as tf

    from dl_techniques.datasets.vision.augment_hook import apply_hook, seed_stream
    from dl_techniques.datasets.vision.splits import seeded_split_indices, seeded_test_rows

    if split not in EMNIST_SPLITS:
        raise ValueError(f"split must be one of {list(EMNIST_SPLITS)}, got {split!r}")
    _check_config(config)
    if split == "train" and not config.shuffle and config.augment:
        raise ValueError(
            "shuffle=False needs augment=False: an unshuffled train split is the fixed-order rows of a probe, "
            "and an augmented one would draw a different augmentation of each on every pass")

    arrays = read_emnist_arrays(config.variant, config.root) if arrays is None else arrays
    if split == "test":
        rows, x, y = seeded_test_rows(arrays.n_test, config.seed), arrays.x_test, arrays.y_test
    else:
        train_idx, select_idx, _ = seeded_split_indices(
            arrays.n_train, arrays.n_test, config.seed, config.validation_split, config.max_samples)
        rows = train_idx if split == "train" else select_idx
        x, y = arrays.x_train, arrays.y_train

    stream = config.seed if config.stream_seed is None else config.stream_seed
    training = split == "train"
    augment = training and config.augment
    hook = config.augment_hook if augment else None
    mean = tf.constant(arrays.mean if config.normalize == "standardize" else [0.0],
                       dtype=tf.float32, shape=(1, 1, 1))
    std = tf.constant(arrays.std if config.normalize == "standardize" else [1.0],
                      dtype=tf.float32, shape=(1, 1, 1))

    dataset = tf.data.Dataset.from_tensor_slices(
        (tf.constant(x[rows]), tf.constant(y[rows].astype(np.int32))))
    if training and config.shuffle:
        dataset = dataset.shuffle(len(rows), seed=stream, reshuffle_each_iteration=True)

    def decode(image: "Any", label: "Any", element_seed: Optional["Any"] = None) -> Tuple["Any", "Any"]:
        image = tf.expand_dims(tf.cast(image, tf.float32) / 255.0, -1)
        image = tf.ensure_shape(image, EMNIST_IMAGE_SHAPE)
        if config.channels == 3:
            image = tf.tile(image, (1, 1, 3))
        if hook is not None:
            image, label = apply_hook(hook, image, label, element_seed)
        return (image - mean) / std, label

    calls = tf.data.AUTOTUNE if config.num_parallel_calls is None else config.num_parallel_calls
    if hook is not None:
        dataset = tf.data.Dataset.zip((dataset, seed_stream(stream))).map(
            lambda item, element_seed: decode(*item, element_seed), num_parallel_calls=calls)
    else:
        dataset = dataset.map(decode, num_parallel_calls=calls)
    logger.info(
        f"emnist [{config.variant}/{split}]: {len(rows)} images, 28x28x{config.channels}, "
        f"normalize={config.normalize}, augment={augment}, hook={hook is not None}")
    return dataset, int(len(rows))


def load_emnist(split: str, config: EMNISTConfig) -> EMNISTData:
    """Build the pipeline of one EMNIST split.

    :param split: ``"train"`` (the MATLAB train split minus the selection slice), ``"select"``
        (a seeded ``validation_split`` slice of train, never augmented, which is what selects the
        best epoch) or ``"test"`` (the MATLAB test split, which never selects).
    :param config: The pipeline settings.
    :return: The batched ``(image, label)`` dataset (``float32`` images, ``int32`` labels) and its
        counts. The train pipeline reshuffles every epoch (unless ``config.shuffle`` is ``False``)
        and drops the ragged last batch; the others keep every row. All three are finite and do
        not repeat.
    :raises ValueError: A bad ``split`` or setting, or a selection slice holding out zero rows.
    :raises FileNotFoundError: The split is not prepared; the message names the convert command.
    """
    import tensorflow as tf

    training = split == "train"
    # The split is read ONCE and handed to the pipeline: reading it again for the class names
    # would hold a second copy of byclass train (550 MB).
    arrays = read_emnist_arrays(config.variant, config.root)
    dataset, n = emnist_examples(split, config, arrays)
    dataset = dataset.batch(config.batch_size, drop_remainder=training).prefetch(tf.data.AUTOTUNE)
    steps = n // config.batch_size if training else -(-n // config.batch_size)
    return EMNISTData(
        dataset=dataset, num_samples=n, steps_per_epoch=steps, num_classes=arrays.num_classes,
        class_names=list(arrays.class_names), variant=config.variant, mean=list(arrays.mean),
        std=list(arrays.std), split=split,
    )
