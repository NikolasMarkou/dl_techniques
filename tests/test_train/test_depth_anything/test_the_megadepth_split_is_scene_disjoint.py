"""The MegaDepth split is scene-disjoint and spans the dataset's scenes.

Guard for plan-2026-10-14T062616-81938e81 iteration 2 step 1.6 (D-129).
Measured at 308a4dfbf on the real dataset (195 scenes, 19 to 3970 pairs
each): ``discover_megadepth_pairs(max_files=11000)``, the trainer's default
``max_train_files + max_val_files``, returned the first 11,000 pairs in scene
order, i.e. scenes ``0000``-``0004`` only, and the trainer split that list at
90%, so its validation pairs (scene ``0004``) came from a scene whose other
images were in training.

The fixture tree mimics that shape: scenes larger than ``11000 / 5`` pairs, so
the first-N rule covers exactly 5 scenes. The two tests that drove the deleted
trainer's own data path (plan 0cf2bb0d, D-045: no scene in both splits, a default run covers
more than five scenes) are rewritten onto ``split_megadepth_pairs``, the library function that trainer called
(the first as it was, the second as the count of scenes the 11,000-file default spreads over); the ``depth_estimation`` task's own split is held by
``tests/test_train/test_common_depth_data.py`` (pairwise-disjoint scene groups, every file from its own group's scenes).
"""

from pathlib import Path

import pytest

from train.common import megadepth

N_SCENES = 12
PAIRS_PER_SCENE = 2400


def _scene(path):
    """{root}/{scene}/dense{N}/{imgs,depths}/{file} -> scene."""
    return Path(path).parts[-4]


def _tree(root, n_scenes=N_SCENES, pairs=PAIRS_PER_SCENE):
    for s in range(n_scenes):
        for kind, suffix in (("imgs", ".jpg"), ("depths", ".h5")):
            directory = root / f"{s:04d}" / "dense0" / kind
            directory.mkdir(parents=True)
            for i in range(pairs):
                (directory / f"{i:05d}{suffix}").touch()
    return root


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return _tree(tmp_path_factory.mktemp("megadepth"))


def test_no_scene_is_in_both_splits(tree):
    train_rgb, _, val_rgb, _ = megadepth.split_megadepth_pairs(str(tree), 0.9, 10000, 1000)
    train_scenes = {_scene(p) for p in train_rgb}
    val_scenes = {_scene(p) for p in val_rgb}
    assert val_scenes and train_scenes
    assert not train_scenes & val_scenes, sorted(train_scenes & val_scenes)


def test_a_default_sized_split_covers_more_than_five_scenes(tree):
    """10,000 train and 1,000 validation files (the deleted trainer's defaults, ``--max-train-files``/``--max-val-files``)."""
    train_rgb, _, val_rgb, _ = megadepth.split_megadepth_pairs(str(tree), 0.9, 10000, 1000)
    assert (len(train_rgb), len(val_rgb)) == (10000, 1000)
    train_scenes = {_scene(p) for p in train_rgb}
    assert len(train_scenes) > 5, sorted(train_scenes)
    assert len(train_scenes) + len({_scene(p) for p in val_rgb}) == N_SCENES


def test_a_capped_discovery_spreads_its_files_over_every_scene(tree):
    rgb, depth = megadepth.discover_megadepth_pairs(str(tree), max_files=1200)
    counts = {}
    for path in rgb:
        counts[_scene(path)] = counts.get(_scene(path), 0) + 1
    assert counts == {f"{s:04d}": 100 for s in range(N_SCENES)}
    assert [p.rsplit(".", 1)[0].replace("/imgs/", "/") for p in rgb] == [
        p.rsplit(".", 1)[0].replace("/depths/", "/") for p in depth]


def test_the_split_is_deterministic_and_takes_a_tenth_of_the_scenes(tree):
    first = megadepth.split_megadepth_pairs(str(tree), 0.9, 500, 50)
    assert first == megadepth.split_megadepth_pairs(str(tree), 0.9, 500, 50)
    val_scenes = {_scene(p) for p in first[2]}
    assert len(val_scenes) == round(N_SCENES * 0.1)
