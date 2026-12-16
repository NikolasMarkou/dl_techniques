"""``dl_techniques.datasets.vision.emnist``: the MATLAB source, the conversion and the loader.

The three things that make an EMNIST conversion wrong are each pinned here: the TRANSPOSE (the
MAT file stores the glyph turned, and a fixture writes the release's own layout so the exact
glyph is asserted), the 1-based ``letters`` labels, and the statistics being the ones the arrays
recompute. The source layout is rebuilt with ``scipy.io.savemat`` in the release's own struct, so
the conversion runs end to end without the 1.3 GB of published files; the tests that do read them
skip when they are absent, and never download.

The prepared-array reader is the ONE seam of the loader (:func:`read_emnist_arrays`, replaced by
``tests.classification_fakes.use_fake_emnist``), so the split protocol is audited on a fake whose
rows carry their own index as their pixels.
"""

import ast
import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pytest
from scipy.io import savemat

from dl_techniques.datasets.vision import emnist
from dl_techniques.datasets.vision.emnist import (
    EMNISTConfig,
    EmnistError,
    convert_emnist,
    emnist_examples,
    find_prepared_emnist,
    load_emnist,
    read_emnist_arrays,
    read_emnist_mat,
    read_record,
    spec_of,
)
from dl_techniques.datasets.vision.splits import seeded_split_indices, seeded_test_rows
from tests.classification_fakes import use_fake_emnist
from tests.emnist_fakes import (
    BALANCED_SPEC,
    CLASSES,
    DIGITS_MAPPING,
    LETTERS_MAPPING,
    LETTERS_SPEC,
    MARKER,
    MARKER_ROW,
    N_TEST,
    N_TRAIN,
    Synthetic,
    flat_rows,
    synthetic,
    write_mat,
)

REAL_SOURCE = Path(emnist.EMNIST_SOURCE_DEFAULT_ROOT)
REAL_PREPARED = Path(emnist.EMNIST_KERAS_DEFAULT_ROOT)
KERAS_MNIST_CACHE = Path.home() / ".keras/datasets/mnist.npz"

#: The measured ``[0, 1]`` train statistics of the release, one pair per split (2026-12-16, the full
#: train split, float64). They are pinned HERE, in a test, and nowhere under ``src/``: the prepared
#: record is the one home a program reads them from (``AGENTS.md`` invariant 17), so the census
#: below fails if a module ever types one of them again.
EMNIST_STATISTICS = {
    "balanced": (0.17510417, 0.33323715),
    "byclass": (0.17359222, 0.33165166),
    "bymerge": (0.17359632, 0.33165096),
    "digits": (0.17325182, 0.33165749),
    "letters": (0.17222730, 0.33094663),
    "mnist": (0.17330445, 0.33172007),
}
#: The root of the package tree the census walks.
SRC = Path(emnist.__file__).resolve().parents[3]


def _statistic_literals(tree: ast.AST) -> List[int]:
    """Line numbers of a float literal equal to one of the measured statistics (8 places)."""
    values = {round(value, 8) for pair in EMNIST_STATISTICS.values() for value in pair}
    return [node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, float)
            and round(node.value, 8) in values]

has_source = pytest.mark.skipif(
    not (REAL_SOURCE / emnist.EMNIST_MAT_NAME.format(variant="mnist")).is_file(),
    reason="the EMNIST MATLAB files are absent")
has_prepared = pytest.mark.skipif(
    not (REAL_PREPARED / emnist.EMNIST_RECORD_NAME).is_file(),
    reason="the prepared EMNIST splits are absent; run `python -m train convert emnist`")
has_keras_mnist = pytest.mark.skipif(
    not KERAS_MNIST_CACHE.is_file(), reason="the Keras MNIST cache is absent")


# ---------------------------------------------------------------------
# A synthetic release
# ---------------------------------------------------------------------

@pytest.fixture
def source(tmp_path) -> Synthetic:
    """A source directory holding two splits in the release's layout (``tests/emnist_fakes.py``)."""
    return synthetic(tmp_path / "source")


@pytest.fixture
def prepared(source, monkeypatch) -> Path:
    """The two splits converted under a patched table (the release's counts are 112,800 and up)."""
    monkeypatch.setitem(emnist.EMNIST_SPECS, "balanced", BALANCED_SPEC)
    monkeypatch.setitem(emnist.EMNIST_SPECS, "letters", LETTERS_SPEC)
    out = source.root / "keras"
    convert_emnist(source.root, out, ["balanced", "letters"])
    return out


def identities(images: np.ndarray) -> np.ndarray:
    """The fill of every image of a ``normalize="unit"`` batch (one flat pixel is the identity)."""
    return np.rint(np.asarray(images)[:, 0, 0, 0] * 255.0).astype(int)


def sha256_of(path: Path) -> str:
    """The digest, computed HERE: the record is checked against the bytes, not against ``emnist._sha256``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def config(prepared: Path, **kwargs) -> EMNISTConfig:
    settings = dict(variant="balanced", root=str(prepared), batch_size=4, normalize="unit", seed=1,
                    validation_split=0.25)
    settings.update(kwargs)
    return EMNISTConfig(**settings)


def served_rows(prepared: Path, split: str = "train", **kwargs) -> np.ndarray:
    """The identity of EVERY row, in order, of the unbatched stage of a split.

    The batched pipelines drop the ragged last batch (30 rows at batch 4 are 28), so a test that
    compares a split with the split arithmetic reads the unbatched stage.
    """
    dataset, _ = emnist_examples(split, config(prepared, **kwargs))
    return identities(np.asarray([image.numpy() for image, _ in dataset]))


# ---------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------

def test_importing_the_module_loads_no_tensorflow():
    """``convert emnist`` imports this module in a plain process, so its scope is numpy + SciPy only.

    The module docstring and ``AGENTS.md`` both promise it; a ``tensorflow`` import added at module
    scope would only cost the conversion a heavyweight import it never uses, so nothing else fails.
    """
    code = ("import sys\n"
            "from dl_techniques.datasets.vision import emnist\n"
            "heavy = [name for name in ('tensorflow', 'keras', 'pandas', 'matplotlib') if name in sys.modules]\n"
            "assert not heavy, heavy\n"
            "assert emnist.EMNIST_VARIANTS[0] == 'balanced' and emnist.EMNIST_SPECS['letters'].first_label == 1\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert done.returncode == 0, done.stderr


class TestTheVariantTable:
    def test_the_six_splits_are_the_release_and_the_table_agrees_with_the_names(self):
        assert emnist.EMNIST_VARIANTS == ("balanced", "byclass", "bymerge", "digits", "letters", "mnist")
        assert tuple(emnist.EMNIST_SPECS) == emnist.EMNIST_VARIANTS
        for name, spec in emnist.EMNIST_SPECS.items():
            assert spec.name == name and spec.num_classes > 0
            assert spec.train_size > spec.test_size > 0
            assert spec.first_label in (0, 1) and spec.mapping_columns in (2, 3)

    def test_the_classes_and_the_sizes_are_the_published_ones(self):
        counts = {name: (spec.num_classes, spec.train_size, spec.test_size)
                  for name, spec in emnist.EMNIST_SPECS.items()}
        assert counts == {
            "balanced": (47, 112800, 18800),
            "byclass": (62, 697932, 116323),
            "bymerge": (47, 697932, 116323),
            "digits": (10, 240000, 40000),
            "letters": (26, 124800, 20800),
            "mnist": (10, 60000, 10000),
        }

    def test_only_letters_is_one_based_and_the_table_says_so(self):
        one_based = [name for name, spec in emnist.EMNIST_SPECS.items() if spec.shifted]
        assert one_based == ["letters"]
        assert emnist.EMNIST_SPECS["letters"].mapping_columns == 3
        assert all(spec.mapping_columns == 2 for spec in emnist.EMNIST_SPECS.values()
                   if spec.name != "letters")

    def test_an_unknown_variant_is_refused_by_name(self):
        with pytest.raises(ValueError, match="Unknown variant 'letter'"):
            spec_of("letter")


# ---------------------------------------------------------------------
# The source
# ---------------------------------------------------------------------

class TestTheSource:
    def test_a_directory_without_the_files_is_refused_naming_them_and_creates_nothing(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(EmnistError, match="emnist-balanced.mat"):
            emnist.check_emnist_source(empty, ["balanced"])
        assert list(empty.iterdir()) == []

    def test_a_file_where_the_directory_should_be_is_refused(self, tmp_path):
        afile = tmp_path / "afile"
        afile.write_text("x")
        with pytest.raises(EmnistError, match="is not a directory"):
            emnist.check_emnist_source(afile)

    def test_a_file_that_is_not_an_emnist_file_is_refused(self, tmp_path):
        path = tmp_path / "emnist-mnist.mat"
        savemat(str(path), {"something_else": np.zeros(3)})
        with pytest.raises(EmnistError, match="holds no 'dataset' struct"):
            read_emnist_mat(path, "mnist")

    def test_a_matlab_73_file_is_refused_by_name(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        path = tmp_path / "emnist-mnist.mat"
        with h5py.File(str(path), "w") as handle:
            handle.create_dataset("dataset", data=np.zeros(3))
        with pytest.raises(EmnistError, match="MATLAB v5"):
            read_emnist_mat(path, "mnist")

    def test_a_count_that_is_not_the_release_is_refused(self, tmp_path):
        """Three images under a ten-class table whose split holds 240,000: a truncated file, refused."""
        path = tmp_path / "emnist-digits.mat"
        ten_digits: List[List[int]] = [[i, 48 + i] for i in range(10)]
        write_mat(path, ten_digits, flat_rows(3, 0), [0, 1, 2], [1, 2, 3],
                  flat_rows(2, 0), [1, 2], [1, 2])
        with pytest.raises(EmnistError, match=r"dataset\.train\.images is \(3, 784\)"):
            read_emnist_mat(path, "digits")

    def test_a_mapping_that_does_not_run_from_the_first_label_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setitem(emnist.EMNIST_SPECS, "balanced", BALANCED_SPEC)
        path = tmp_path / "emnist-balanced.mat"
        broken = [[0, 48], [2, 49], [3, 50]]
        write_mat(path, broken, flat_rows(N_TRAIN, 0), np.arange(N_TRAIN) % CLASSES, np.ones(N_TRAIN),
                  flat_rows(N_TEST, 100), np.arange(N_TEST) % CLASSES, np.ones(N_TEST))
        with pytest.raises(EmnistError, match="the mapping's first column"):
            read_emnist_mat(path, "balanced")

    def test_a_label_outside_the_mapping_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setitem(emnist.EMNIST_SPECS, "balanced", BALANCED_SPEC)
        path = tmp_path / "emnist-balanced.mat"
        labels = np.zeros(N_TRAIN, dtype=np.uint8)
        labels[0] = 9        # not a class of the fixture's three-class table
        write_mat(path, DIGITS_MAPPING, flat_rows(N_TRAIN, 0), labels, np.ones(N_TRAIN),
                  flat_rows(N_TEST, 100), np.zeros(N_TEST), np.ones(N_TEST))
        with pytest.raises(EmnistError, match="not in the mapping"):
            read_emnist_mat(path, "balanced")


# ---------------------------------------------------------------------
# The conversion
# ---------------------------------------------------------------------

class TestTheConversion:
    def test_the_conversion_writes_one_npz_per_split_the_record_and_a_readme(self, prepared):
        names = sorted(path.name for path in prepared.iterdir())
        assert names == ["README.md", "emnist_balanced.npz", "emnist_letters.npz", "mapping.json"]
        assert not list(prepared.glob("*.tmp")), "an atomic write leaves no temporary behind"

    def test_the_arrays_are_uint8_and_hold_the_release_pixel_range(self, prepared):
        arrays = read_emnist_arrays("balanced", prepared)
        assert arrays.x_train.shape == (N_TRAIN, 28, 28) and arrays.x_train.dtype == np.uint8
        assert arrays.y_train.shape == (N_TRAIN,) and arrays.y_train.dtype == np.uint8
        assert arrays.x_test.shape == (N_TEST, 28, 28)
        assert arrays.writers_train.dtype == np.uint16 and arrays.writers_train.max() == N_TRAIN

    def test_the_glyph_comes_out_upright(self, prepared, source):
        """The release stores the transpose: the converted row must be the glyph, not its turn."""
        arrays = read_emnist_arrays("letters", prepared)
        served = arrays.x_train[MARKER_ROW]
        assert np.array_equal(served, MARKER)
        assert np.array_equal(arrays.x_train[MARKER_ROW], source.letters_x_train[MARKER_ROW])

    def test_a_transposed_reading_would_not_be_the_glyph(self, prepared):
        """The control for the test above: the file's own layout is the turned glyph."""
        arrays = read_emnist_arrays("letters", prepared)
        turned = arrays.x_train[MARKER_ROW].transpose()
        assert not np.array_equal(turned, MARKER)

    def test_the_letters_labels_are_served_zero_based(self, prepared, source):
        arrays = read_emnist_arrays("letters", prepared)
        assert sorted(set(arrays.y_train.tolist())) == [0, 1, 2]
        assert arrays.y_train.tolist() == (source.letters_y_train.astype(int) - 1).tolist()
        record = prepared / emnist.EMNIST_RECORD_NAME
        assert json.loads(record.read_text())["variants"]["letters"]["first_label"] == 1

    def test_the_class_names_come_from_the_ascii_column(self, prepared):
        assert read_emnist_arrays("balanced", prepared).class_names == ["0", "1", "2"]
        assert read_emnist_arrays("letters", prepared).class_names == ["A", "B", "C"]
        row = read_record(prepared)["variants"]["letters"]["mapping_ascii"][1]
        assert row == LETTERS_MAPPING[1], "the source's whole row is kept, upper and lower case"

    def test_the_record_carries_the_source_digest_the_counts_and_the_statistics(self, prepared, source):
        record = read_record(prepared)
        entry = record["variants"]["balanced"]
        assert entry["counts"] == {"train": N_TRAIN, "test": N_TEST}
        assert entry["source"]["file"] == str(source.balanced)
        assert entry["source"]["sha256"] == sha256_of(source.balanced)
        assert entry["num_classes"] == CLASSES
        assert record["format_version"] == emnist.EMNIST_FORMAT_VERSION
        assert record["pixel_range"] == [0, 255] and record["image_shape"] == [28, 28, 1]

    def test_the_statistics_are_the_ones_the_arrays_recompute(self, prepared):
        """The record is the ONE home of the pair: nothing recomputes it, and nothing copies it."""
        arrays = read_emnist_arrays("balanced", prepared)
        flat = arrays.x_train.reshape(-1, 1).astype(np.float64) / 255.0
        np.testing.assert_allclose(arrays.mean, flat.mean(axis=0), rtol=0, atol=5e-5)
        np.testing.assert_allclose(arrays.std, flat.std(axis=0), rtol=0, atol=5e-5)
        np.testing.assert_allclose(read_record(prepared)["variants"]["balanced"]["mean"],
                                   [flat.mean()], rtol=0, atol=5e-9)

    def test_find_prepared_says_so_only_when_every_split_is_there(self, prepared, monkeypatch):
        assert find_prepared_emnist(prepared) == (prepared, False), "two of the six splits are not all of them"
        monkeypatch.setattr(emnist, "EMNIST_VARIANTS", ("balanced", "letters"))
        here, found = find_prepared_emnist(prepared)
        assert here == prepared and found is True
        (prepared / "emnist_letters.npz").unlink()
        assert find_prepared_emnist(prepared)[1] is False

    def test_a_rerun_of_the_same_source_keeps_the_file_it_wrote(self, prepared, source, monkeypatch):
        monkeypatch.setitem(emnist.EMNIST_SPECS, "balanced", BALANCED_SPEC)
        monkeypatch.setitem(emnist.EMNIST_SPECS, "letters", LETTERS_SPEC)
        path = prepared / "emnist_balanced.npz"
        before = (path.stat().st_mtime_ns, path.read_bytes())
        convert_emnist(source.root, prepared, ["balanced", "letters"])
        assert (path.stat().st_mtime_ns, path.read_bytes()) == before, "a split from the same source is not rewritten"

    def test_a_changed_source_file_is_converted_again(self, prepared, source, monkeypatch):
        monkeypatch.setitem(emnist.EMNIST_SPECS, "balanced", BALANCED_SPEC)
        monkeypatch.setitem(emnist.EMNIST_SPECS, "letters", LETTERS_SPEC)
        path = prepared / "emnist_balanced.npz"
        before = path.read_bytes()
        write_mat(source.balanced, DIGITS_MAPPING, flat_rows(N_TRAIN, 0) + 1, np.arange(N_TRAIN) % 3,
                  np.ones(N_TRAIN), flat_rows(N_TEST, 100), np.arange(N_TEST) % 3, np.ones(N_TEST))
        convert_emnist(source.root, prepared, ["balanced"])
        assert path.read_bytes() != before, "another source file is another split"
        assert json.loads((prepared / emnist.EMNIST_RECORD_NAME).read_text())["variants"]["letters"], \
            "a subset conversion never drops the entry of a split it did not touch"

    def test_a_foreign_output_directory_is_refused_and_nothing_is_written(self, prepared, source):
        foreign = prepared / "foreign"
        foreign.mkdir()
        (foreign / "notes.txt").write_text("mine")
        with pytest.raises(EmnistError, match="holds files and no mapping.json"):
            convert_emnist(source.root, foreign, ["balanced"])
        assert sorted(path.name for path in foreign.iterdir()) == ["notes.txt"]

    def test_out_equal_to_root_is_refused(self, source):
        with pytest.raises(EmnistError, match="IS 'root'"):
            convert_emnist(source.root, source.root, ["balanced"])

    def test_a_file_where_the_output_directory_should_be_is_refused(self, source, tmp_path):
        afile = tmp_path / "afile"
        afile.write_text("x")
        with pytest.raises(EmnistError, match="is not a directory"):
            convert_emnist(source.root, afile, ["balanced"])
        assert afile.read_text() == "x"

    def test_an_unknown_variant_is_refused_before_anything_is_created(self, source, tmp_path):
        out = tmp_path / "out"
        with pytest.raises(ValueError, match="Unknown variant"):
            convert_emnist(source.root, out, ["balanced", "letter"])
        assert not out.exists()

    def test_a_record_of_another_format_version_is_refused(self, prepared):
        record = json.loads((prepared / emnist.EMNIST_RECORD_NAME).read_text())
        record["format_version"] = emnist.EMNIST_FORMAT_VERSION + 1
        (prepared / emnist.EMNIST_RECORD_NAME).write_text(json.dumps(record))
        with pytest.raises(EmnistError, match="format version"):
            read_record(prepared)

    def test_a_hand_edited_npz_is_refused_naming_the_key(self, prepared):
        np.savez_compressed(prepared / "emnist_balanced.npz",
                            x_train=np.zeros((3, 28, 28), np.uint8), y_train=np.zeros(3, np.uint8),
                            x_test=np.zeros((3, 28, 28), np.uint8), y_test=np.zeros(3, np.uint8),
                            writers_train=np.zeros(3, np.uint16), writers_test=np.zeros(3, np.uint16))
        with pytest.raises(EmnistError, match=r"x_train is \(3, 28, 28\)"):
            read_emnist_arrays("balanced", prepared)

    def test_the_readme_names_every_prepared_split_and_the_absent_ones(self, prepared):
        text = (prepared / emnist.EMNIST_README_NAME).read_text()
        for variant in ("balanced", "letters"):
            assert f"`{variant}`" in text
        for absent in ("byclass", "bymerge", "digits", "mnist"):
            assert absent in text
        assert "not prepared here" in text


# ---------------------------------------------------------------------
# The loader
# ---------------------------------------------------------------------

class TestTheLoaderProtocol:
    def test_train_select_and_test_carry_the_rows_the_split_arithmetic_says(self, prepared):
        train_idx, select_idx, test_idx = seeded_split_indices(N_TRAIN, N_TEST, 1, 0.25)
        assert len(train_idx) == 30 and len(select_idx) == 10 and len(test_idx) == N_TEST
        # The unbatched stage, so every row of the split is visible (the batched train pipeline
        # drops the remainder: 30 rows at batch 4 are 7 batches of 28).
        unbatched, n = emnist_examples("train", config(prepared, shuffle=False))
        assert n == 30
        assert identities(np.asarray([image.numpy() for image, _ in unbatched])).tolist() == train_idx.tolist()
        select = load_emnist("select", config(prepared))
        assert select.num_samples == 10 and select.steps_per_epoch == 3
        assert identities(np.concatenate([x.numpy() for x, _ in select.dataset])).tolist() == select_idx.tolist()
        test = load_emnist("test", config(prepared))
        assert test.num_samples == N_TEST and test.steps_per_epoch == 2
        assert identities(np.concatenate([x.numpy() for x, _ in test.dataset])).tolist() \
            == (seeded_test_rows(N_TEST, 1) + 100).tolist()

    def test_the_batched_train_pipeline_drops_the_remainder_and_counts_its_steps(self, prepared):
        data = load_emnist("train", config(prepared, batch_size=4, shuffle=False))
        assert data.num_samples == 30 and data.steps_per_epoch == 7
        assert len(list(data.dataset)) == 7

    def test_the_selection_rows_are_a_disjoint_slice_of_train(self, prepared):
        served = set(served_rows(prepared, "train", shuffle=False).tolist())
        held = set(served_rows(prepared, "select").tolist())
        assert not served & held and served | held == set(range(N_TRAIN))

    def test_shuffle_true_holds_the_same_rows_in_another_order(self, prepared):
        ordered = served_rows(prepared, "train", shuffle=False)
        first = sorted(ordered.tolist())
        runs = [served_rows(prepared, "train", shuffle=True).tolist() for _ in range(2)]
        for here in runs:
            assert sorted(here) == first
            assert here != ordered.tolist(), "a shuffled stream is not the split's own order"
        assert runs[0] == runs[1], "one seed, one order"

    def test_train_is_augmented_and_the_other_two_splits_are_not(self, prepared):
        def paint(image, label):
            return image * 0.0 + 0.8, label      # a visible marker: every pixel becomes 204/255

        plain = sorted(served_rows(prepared, "train", shuffle=True).tolist())
        painted = sorted(served_rows(prepared, "train", augment=True, augment_hook=paint).tolist())
        assert painted == [204] * 30, "every train row went through the hook"
        assert painted != plain, "the train split is the one that is augmented"
        for split in ("select", "test"):
            assert np.array_equal(served_rows(prepared, split),
                                  served_rows(prepared, split, augment=True, augment_hook=paint)), \
                f"{split} must never be augmented"

    def test_a_seeded_hook_gets_a_fresh_seed_per_element_and_is_reproducible(self, prepared):
        """A ``@seeded`` hook writes its own seed into the image, so the batch says the seed arrived."""
        import tensorflow as tf

        from dl_techniques.datasets.vision.augment_hook import seeded

        @seeded
        def stamp(seed, image, label):
            return tf.ones_like(image) * tf.cast(seed[0], tf.float32), label

        def first_pixels(seed: int) -> List[float]:
            dataset, _ = emnist_examples("train", config(prepared, augment=True, augment_hook=stamp,
                                                         stream_seed=seed))
            return [float(image[0, 0, 0]) for image, _ in dataset]

        here = first_pixels(7)
        assert len(set(here)) > 1, "one seed per element, not one for the whole stream"
        assert first_pixels(7) == here, "the same seed gives the same stream"

    def test_unit_and_standardize_are_the_two_normalizations(self, prepared):
        arrays = read_emnist_arrays("balanced", prepared)
        unit_dataset, _ = emnist_examples("select", config(prepared, normalize="unit"))
        unit = np.asarray([image.numpy() for image, _ in unit_dataset])
        assert unit.min() >= 0.0 and unit.max() <= 1.0
        standardized_dataset, _ = emnist_examples("select", config(prepared, normalize="standardize"))
        standardized = np.asarray([image.numpy() for image, _ in standardized_dataset])
        np.testing.assert_allclose(standardized,
                                   (unit - np.float32(arrays.mean[0])) / np.float32(arrays.std[0]),
                                   rtol=1e-6, atol=1e-6)

    def test_a_third_channel_repeats_the_single_one(self, prepared):
        data = load_emnist("test", config(prepared, channels=3))
        images, _ = next(iter(data.dataset))
        assert images.shape == (4, 28, 28, 3)
        np.testing.assert_array_equal(images[..., 0], images[..., 2])

    def test_the_class_names_and_the_counts_come_from_the_record(self, prepared):
        data = load_emnist("test", config(prepared))
        assert data.num_classes == CLASSES and data.class_names == ["0", "1", "2"]
        assert data.variant == "balanced" and data.split == "test"
        assert data.mean == read_record(prepared)["variants"]["balanced"]["mean"]
        letters = load_emnist("test", config(prepared, variant="letters"))
        assert letters.class_names == ["A", "B", "C"]

    def test_emnist_examples_is_the_unbatched_stage_under_the_loader(self, prepared):
        dataset, n = emnist_examples("select", config(prepared))
        assert n == 10
        image, label = next(iter(dataset))
        assert image.shape == (28, 28, 1) and int(label) < CLASSES

    def test_max_samples_caps_the_train_pool_and_never_the_test_split(self, prepared):
        data = load_emnist("train", config(prepared, shuffle=False, max_samples=20, validation_split=0.5))
        assert data.num_samples == 10
        assert load_emnist("test", config(prepared, max_samples=20)).num_samples == N_TEST

    def test_the_loader_reads_through_read_emnist_arrays(self, monkeypatch):
        calls = use_fake_emnist(monkeypatch, n_train=16, n_test=4)
        data = load_emnist("test", EMNISTConfig(variant="balanced", batch_size=2, normalize="unit"))
        assert calls == ["balanced"], "the prepared root is never opened by the pipeline"
        assert data.num_samples == 4 and data.class_names == ["class_0", "class_1", "class_2"]

    def test_an_unprepared_root_is_refused_naming_the_convert_command(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="train convert emnist"):
            load_emnist("test", EMNISTConfig(root=str(tmp_path / "nope")))

    @pytest.mark.parametrize("settings, message", [
        (dict(normalize="zscore"), "normalize must be one of"),
        (dict(channels=2), "channels must be one of"),
        (dict(validation_split=0.0), "strictly inside"),
        (dict(validation_split=1.0), "strictly inside"),
        (dict(batch_size=0), "batch_size must be positive"),
        (dict(augment_hook=lambda image, label: (image, label)), "needs augment=True"),
        (dict(augment=True, shuffle=False), "shuffle=False needs augment=False"),
    ], ids=lambda value: str(value)[:40])
    def test_a_bad_setting_is_refused_before_a_batch_is_built(self, prepared, settings, message):
        with pytest.raises(ValueError, match=message):
            if "batch_size" in settings or "normalize" in settings or "channels" in settings:
                load_emnist("test", config(prepared, **settings))
            else:
                load_emnist("train", config(prepared, **settings))

    def test_an_unknown_split_is_refused(self, prepared):
        with pytest.raises(ValueError, match="split must be one of"):
            load_emnist("validation", config(prepared))


# ---------------------------------------------------------------------
# The statistics' one home
# ---------------------------------------------------------------------

class TestTheOneHomeOfTheStatistics:
    """``AGENTS.md`` invariant 17: the prepared record is the ONE home, and no module types a pair."""

    def test_no_module_under_src_types_an_emnist_statistic(self):
        offenders = []
        for path in sorted(SRC.rglob("*.py")):
            with warnings.catch_warnings():
                # Parsing somebody else's module must not make this census fail: an invalid escape
                # sequence in another file's docstring is the compiler's warning, not this rule's.
                warnings.simplefilter("ignore", SyntaxWarning)
                warnings.simplefilter("ignore", DeprecationWarning)
                tree = ast.parse(path.read_text(encoding="utf-8"))
            offenders += [f"{path.relative_to(SRC)}:{line}" for line in _statistic_literals(tree)]
        assert offenders == [], f"the prepared record is the one home of the EMNIST statistics: {offenders}"

    def test_the_census_sees_a_planted_copy_and_not_another_number(self):
        planted = ast.parse("MEAN = 0.17510417\nOTHER = 0.1751\n")
        assert _statistic_literals(planted) == [1]
        assert _statistic_literals(ast.parse('"""0.17510417"""')) == []


# ---------------------------------------------------------------------
# The published files
# ---------------------------------------------------------------------

@has_prepared
class TestThePreparedSplits:
    """Every split of the release, read from the prepared ``.npz`` headers (never loaded whole)."""

    def test_every_prepared_split_is_a_file_and_has_the_shape_the_table_names(self):
        here, found = find_prepared_emnist()
        assert found is True and here == REAL_PREPARED
        for variant in emnist.EMNIST_VARIANTS:
            spec = emnist.EMNIST_SPECS[variant]
            with np.load(emnist.array_file(None, variant), allow_pickle=False) as packed:
                assert tuple(packed["x_train"].shape) == (spec.train_size, 28, 28)
                assert tuple(packed["x_test"].shape) == (spec.test_size, 28, 28)
                assert tuple(packed["y_train"].shape) == (spec.train_size,)
                assert packed["x_train"].dtype == np.uint8 and packed["y_test"].dtype == np.uint8

    def test_the_record_names_the_classes_of_every_split(self):
        record = read_record()
        digits = [str(i) for i in range(10)]
        capitals = [chr(65 + i) for i in range(26)]
        assert record["variants"]["digits"]["class_names"] == digits
        assert record["variants"]["mnist"]["class_names"] == digits
        assert record["variants"]["letters"]["class_names"] == capitals
        assert record["variants"]["letters"]["first_label"] == 1
        assert record["variants"]["byclass"]["class_names"] == digits + capitals + [chr(97 + i) for i in range(26)]
        merged = record["variants"]["balanced"]["class_names"]
        assert merged[:10] == digits and merged[10:36] == capitals and len(merged) == 47
        assert record["variants"]["bymerge"]["class_names"] == merged

    def test_the_record_holds_the_measured_statistics_of_every_split(self):
        """The pairs the tests and the documents quote, held to the ones the conversion measured."""
        record = read_record()
        for variant, (mean, std) in EMNIST_STATISTICS.items():
            assert record["variants"][variant]["mean"] == [mean], variant
            assert record["variants"][variant]["std"] == [std], variant

    def test_the_statistics_are_the_training_set_statistics(self):
        """Recomputed from the arrays the record describes, on the smallest split that has them."""
        arrays = read_emnist_arrays("mnist")
        flat = arrays.x_train.reshape(-1, 1).astype(np.float64) / 255.0
        np.testing.assert_allclose(arrays.mean, flat.mean(axis=0), rtol=0, atol=5e-5)
        np.testing.assert_allclose(arrays.std, flat.std(axis=0), rtol=0, atol=5e-5)
        assert arrays.mean[0] == pytest.approx(0.17330445, abs=5e-8), \
            "the numbers the module docstring states"

    @has_keras_mnist
    def test_the_transpose_puts_the_glyphs_upright_against_keras_mnist(self):
        """The one check the fixture cannot make: a real glyph against the Keras MNIST means.

        Over the ten digits, the per-class mean image of the served split must match MNIST's own
        better than (i) the file's own layout, which is the transpose and (ii) the "transpose then
        flip left-right" snippet the internet repeats. Measured 2026-12-16 over the full train
        split: means 0.80 / 0.46 / 0.64, the plain transpose ahead on all ten digits.
        """
        import keras

        arrays = read_emnist_arrays("mnist")
        (x, y), _ = keras.datasets.mnist.load_data()
        x = x.astype(np.float32)

        def correlation(right, left):
            a = right.ravel() - right.mean()
            b = left.ravel() - left.mean()
            return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

        served, turned, flipped = [], [], []
        for digit in range(10):
            theirs = x[y == digit].mean(0)
            mine = arrays.x_train[arrays.y_train == digit].astype(np.float32).mean(0)
            served.append(correlation(mine, theirs))
            turned.append(correlation(mine.transpose(), theirs))
            flipped.append(correlation(mine.transpose()[:, ::-1], theirs))
        assert all(right > left for right, left in zip(served, turned)), \
            f"the transpose is not better than the file's own layout: {served} against {turned}"
        assert all(right > left for right, left in zip(served, flipped)), \
            f"the transpose is not better than transpose+fliplr: {served} against {flipped}"
        assert float(np.mean(served)) > 0.75 and float(np.mean(turned)) < 0.55
        assert min(served) > 0.4 and served[1] > 0.9 and turned[1] < 0.4

    @has_keras_mnist
    def test_the_emnist_mnist_split_is_not_the_keras_split(self):
        """The docstring's claim, pinned: same sizes, different images."""
        import keras

        arrays = read_emnist_arrays("mnist")
        (x, _), _ = keras.datasets.mnist.load_data()
        keras_mean = (x.reshape(-1, 1).astype(np.float64) / 255.0).mean()
        assert arrays.n_train == len(x) and abs(arrays.mean[0] - keras_mean) > 0.01

    def test_a_prepared_split_can_be_read_whole_and_served(self):
        data = load_emnist("test", EMNISTConfig(variant="mnist", batch_size=32, normalize="unit"))
        images, labels = next(iter(data.dataset))
        assert images.shape == (32, 28, 28, 1) and images.dtype.name == "float32"
        assert int(labels.numpy().min()) >= 0 and int(labels.numpy().max()) < 10


@has_source
class TestTheRealSource:
    def test_the_source_files_are_the_files_the_record_converted(self):
        """The resume key, held against the source: a digest that no longer matches is a refusal."""
        if not (REAL_PREPARED / emnist.EMNIST_RECORD_NAME).is_file():
            pytest.skip("the prepared splits are absent")
        record = read_record()
        for variant in emnist.EMNIST_VARIANTS:
            entry = record["variants"][variant]
            assert entry["source"]["sha256"] == sha256_of(REAL_SOURCE / f"emnist-{variant}.mat")
            assert entry["source"]["bytes"] == os.path.getsize(REAL_SOURCE / f"emnist-{variant}.mat")

    def test_the_matlab_file_of_a_split_is_where_the_module_says_it_is(self):
        for variant in emnist.EMNIST_VARIANTS:
            assert emnist.source_file(REAL_SOURCE, variant).is_file()
        assert emnist.check_emnist_source(REAL_SOURCE) == {
            variant: emnist.source_file(REAL_SOURCE, variant) for variant in emnist.EMNIST_VARIANTS}
