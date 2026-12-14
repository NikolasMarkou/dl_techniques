"""``seeded_initializers`` -- one seed, several independent sites.

The defect it exists for: a layer that turns ``seed=7`` plus the string
``"glorot_uniform"`` into ONE seeded instance hands the same sample to every
weight it feeds, because ``clone_initializer`` reproduces an explicit seed by
contract. That is the symmetry ``clone_initializer`` exists to break, brought
back by the layer itself.

Each arm below has the control that makes it a finding: independence is
measured against the SHARED seeded instance's own draw, reproducibility is
measured across two calls, and the instance path is pinned to the documented
exemption rather than to "it also works".
"""

import keras
import numpy as np
import pytest

from dl_techniques.initializers import seeded_initializer, seeded_initializers


def _draw(initializer, shape=(6, 4)):
    return np.asarray(initializer(shape, "float32"))


def _correlation(a, b):
    a, b = a.reshape(-1), b.reshape(-1)
    size = min(a.size, b.size)
    return float(np.corrcoef(a[:size], b[:size])[0, 1])


# ---------------------------------------------------------------------


def test_a_string_and_a_seed_give_independent_sites():
    sites = seeded_initializers("glorot_uniform", 7, 3)
    assert len(sites) == 3
    draws = [_draw(site) for site in sites]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not np.array_equal(draws[i], draws[j])
            assert abs(_correlation(draws[i], draws[j])) < 0.5


def test_the_same_seed_reproduces_every_site():
    first = [_draw(site) for site in seeded_initializers("glorot_uniform", 7, 3)]
    second = [_draw(site) for site in seeded_initializers("glorot_uniform", 7, 3)]
    for a, b in zip(first, second):
        assert np.array_equal(a, b)


def test_a_different_seed_moves_every_site():
    first = [_draw(site) for site in seeded_initializers("glorot_uniform", 7, 2)]
    second = [_draw(site) for site in seeded_initializers("glorot_uniform", 8, 2)]
    for a, b in zip(first, second):
        assert not np.array_equal(a, b)


def test_the_sites_are_NOT_what_one_shared_seeded_instance_draws():
    """The defect itself, measured against the instance the layer used to build."""
    shared = keras.initializers.get("glorot_uniform")
    shared = type(shared)(seed=7)
    replay = _draw(shared)
    for site in seeded_initializers("glorot_uniform", 7, 3):
        assert not np.array_equal(_draw(site), replay)


def test_a_dict_identifier_is_derived_like_a_string():
    spec = keras.initializers.serialize(keras.initializers.get("glorot_uniform"))
    sites = seeded_initializers(spec, 7, 2)
    assert not np.array_equal(_draw(sites[0]), _draw(sites[1]))
    again = seeded_initializers(spec, 7, 2)
    assert np.array_equal(_draw(sites[0]), _draw(again[0]))


def test_a_seedless_call_returns_clones():
    sites = seeded_initializers("glorot_uniform", None, 2)
    assert not np.array_equal(_draw(sites[0]), _draw(sites[1]))


def test_an_instance_identifier_keeps_the_documented_exemption():
    """A caller who hands over a seeded instance asked for the replay."""
    seeded = keras.initializers.GlorotUniform(seed=7)
    sites = seeded_initializers(seeded, 11, 2)
    assert np.array_equal(_draw(sites[0]), _draw(sites[1]))
    assert np.array_equal(_draw(sites[0]), _draw(seeded))


def test_a_seedless_instance_is_still_cloned_per_site():
    seedless = keras.initializers.get("glorot_uniform")
    sites = seeded_initializers(seedless, 11, 2)
    assert not np.array_equal(_draw(sites[0]), _draw(sites[1]))


def test_a_deterministic_initializer_falls_through_to_the_clone_branch():
    sites = seeded_initializers("zeros", 7, 2)
    assert np.array_equal(_draw(sites[0]), np.zeros((6, 4), "float32"))
    assert np.array_equal(_draw(sites[1]), np.zeros((6, 4), "float32"))


def test_two_streams_of_one_seed_do_not_collide():
    """A layer that seeds two initializer arguments needs two streams."""
    kernel = [_draw(site) for site in seeded_initializers("glorot_uniform", 7, 2, stream=0)]
    node = [_draw(site) for site in seeded_initializers("glorot_uniform", 7, 2, stream=1)]
    for a in kernel:
        for b in node:
            assert not np.array_equal(a, b)


def test_a_stream_is_reproducible():
    first = _draw(seeded_initializers("glorot_uniform", 7, 1, stream=1)[0])
    second = _draw(seeded_initializers("glorot_uniform", 7, 1, stream=1)[0])
    assert np.array_equal(first, second)


def test_a_non_default_argument_survives_the_derived_seed():
    """``from_config`` with the seed overridden keeps the other settings."""
    sites = seeded_initializers("random_normal", 7, 2)
    for site in sites:
        config = site.get_config()
        assert config["stddev"] == pytest.approx(0.05)
        assert config["seed"] is not None


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3", None])
def test_a_bad_count_raises(bad):
    with pytest.raises(ValueError, match="count"):
        seeded_initializers("glorot_uniform", 7, bad)


@pytest.mark.parametrize("bad", [-1, 1.5, True, "0", None])
def test_a_bad_stream_raises(bad):
    with pytest.raises(ValueError, match="stream"):
        seeded_initializers("glorot_uniform", 7, 1, stream=bad)


# ---------------------------------------------------------------------
# The one-site form.


def test_the_one_site_form_returns_a_callers_instance_unchanged():
    instance = keras.initializers.GlorotUniform(seed=7)
    assert seeded_initializer(instance, 11) is instance


def test_the_one_site_form_does_not_clone_a_seedless_instance():
    instance = keras.initializers.get("glorot_uniform")
    assert seeded_initializer(instance, None) is instance
    assert seeded_initializer(instance, 7) is instance


def test_the_one_site_form_derives_a_seed_for_a_string():
    derived = seeded_initializer("glorot_uniform", 7)
    assert derived.get_config()["seed"] is not None
    assert np.array_equal(_draw(derived), _draw(seeded_initializer("glorot_uniform", 7)))


def test_the_one_site_form_leaves_a_seedless_string_seedless():
    assert seeded_initializer("glorot_uniform", None).get_config()["seed"] is None
