"""A layer's own ``seed`` must not tie the weights it was told to keep apart.

``clone_initializer`` breaks the symmetry between two weights drawn from one
seedless initializer instance, and it deliberately does NOT break it for a
caller-supplied SEEDED instance: an author who asked for ``GlorotUniform(seed=7)``
gets the replay. A layer that turns ``seed=7`` plus the string
``"glorot_uniform"`` into one seeded instance then hands the same numbers to
every site, which is that exemption applied to a choice the CALLER never made.
Measured before the fix: ``KANvolution(4, 3, seed=7)`` had ``w_spline`` and
``w_silu`` bit-identical, and ``MPSLayer(8, bond_dim=8, seed=7)`` had its
projection equal to the flattened prefix of its cores up to the fan-based
scale (Pearson r = 0.9999999999999957).

The seedless hierarchical head had the same defect without a seed: its node
levels were built from one un-cloned ``node_initializer`` instance, so at depth
3 or more every level drew the same sample.
"""

import keras
import numpy as np
import pytest

from dl_techniques.layers.structured_linear.harmonic_dense import HarmonicDense
from dl_techniques.layers.structured_linear.hierarchical_harmonic import (
    HierarchicalHarmonicHead,
)
from dl_techniques.layers.structured_linear.kanvolution import KANvolution
from dl_techniques.layers.structured_linear.mps_layer import MPSLayer
from dl_techniques.layers.structured_linear.orthoblock import OrthoBlock
from dl_techniques.layers.structured_linear.orthogonal_butterfly import (
    OrthogonalButterfly,
)

# ---------------------------------------------------------------------


def _numpy(variable):
    return np.asarray(keras.ops.convert_to_numpy(variable))


def _mps_core_noise(layer):
    """``mps_cores`` minus the identity stack the layer adds to the draw.

    The cores are identity matrices plus the initializer's draw, so the raw
    weight is not what the initializer produced and correlating it measures the
    identity, not the seeding.
    """
    cores = _numpy(layer.cores).astype(np.float64)
    identity = np.eye(cores.shape[-1])
    return cores - np.broadcast_to(identity, cores.shape)


def _prefix_correlation(a, b):
    """Pearson correlation of two weights over their common flattened prefix."""
    a, b = _numpy(a).ravel(), _numpy(b).ravel()
    size = min(a.size, b.size)
    return float(np.corrcoef(a[:size], b[:size])[0, 1])


def _weights(layer):
    return [_numpy(w) for w in layer.weights]


def _assert_pairwise_untied(weights, label):
    for i in range(len(weights)):
        for j in range(i + 1, len(weights)):
            r = _prefix_correlation(weights[i], weights[j])
            assert abs(r) < 0.5, (
                f"{label}: sites {i} and {j} are tied (Pearson r = {r}); a layer "
                f"that seeds its own initializer handed them one sample"
            )


def _assert_reproducible(factory, label):
    first, second = factory(), factory()
    for a, b in zip(_weights(first), _weights(second)):
        assert np.array_equal(a, b), (
            f"{label}: two constructions with the same seed disagree, so the "
            f"derived per-site seeds are not reproducible"
        )


# ---------------------------------------------------------------------
# Multi-site layers: independent AND reproducible under one seed.


def test_kanvolution_seeded_sites_are_untied_and_reproducible():
    factory = lambda: KANvolution(4, 3, seed=7)  # noqa: E731
    layer = factory()
    layer.build((None, 12, 12, 8))
    _assert_pairwise_untied(
        [layer.control_points, layer.w_spline, layer.w_silu], "KANvolution(seed=7)"
    )
    _assert_reproducible(factory, "KANvolution(seed=7)")


def test_mps_layer_seeded_sites_are_untied_and_reproducible():
    factory = lambda: MPSLayer(8, bond_dim=8, seed=7)  # noqa: E731
    layer = factory()
    layer.build((None, 8))
    _assert_pairwise_untied(
        [_mps_core_noise(layer), layer.projection], "MPSLayer(seed=7)"
    )
    _assert_reproducible(factory, "MPSLayer(seed=7)")


def test_hierarchical_head_seeded_sites_are_untied_and_reproducible():
    factory = lambda: HierarchicalHarmonicHead(64, branching=(8, 8), seed=3)  # noqa: E731
    layer = factory()
    layer.build((None, 16))
    _assert_pairwise_untied(
        [layer.node_kernels[0], layer.member_kernel],
        "HierarchicalHarmonicHead(seed=3)",
    )
    _assert_reproducible(factory, "HierarchicalHarmonicHead(seed=3)")


def test_a_seedless_hierarchical_head_does_not_tie_its_node_levels():
    layer = HierarchicalHarmonicHead(64, branching=(4, 4, 4))
    layer.build((None, 16))
    _assert_pairwise_untied(
        [layer.node_kernels[0], layer.node_kernels[1], layer.member_kernel],
        "HierarchicalHarmonicHead(branching=(4, 4, 4))",
    )


# ---------------------------------------------------------------------
# Single-site layers: the seed still pins the draw.


@pytest.mark.parametrize(
    "name,factory",
    [
        ("HarmonicDense", lambda: HarmonicDense(4, seed=7)),
        ("OrthogonalButterfly", lambda: OrthogonalButterfly(angle_initializer="glorot_uniform", seed=7)),
        ("OrthoBlock", lambda: OrthoBlock(4, kernel_initializer="glorot_uniform", seed=7)),
    ],
)
def test_a_single_site_layer_stays_reproducible_under_a_seed(name, factory):
    _assert_reproducible(factory, name)


# ---------------------------------------------------------------------
# The contract around the derived seeds.


def test_get_config_writes_the_users_seed_and_not_a_derived_one():
    layer = KANvolution(4, 3, seed=7)
    config = layer.get_config()
    assert config["seed"] == 7
    assert config["kernel_initializer"]["config"]["seed"] is None, (
        "the derived per-site seeds must not leak into the config: a rebuilt "
        "layer would then re-derive seeds from an already-seeded instance"
    )


def test_a_caller_supplied_seeded_instance_still_ties_by_contract():
    """The documented exemption of ``clone_initializer`` is unchanged.

    An author who hands over ``GlorotUniform(seed=7)`` asked for the replay, and
    this package does not override it. What changed is only the case where the
    LAYER created the seeded instance from a string plus an integer.
    """
    seeded = keras.initializers.GlorotUniform(seed=7)
    layer = MPSLayer(8, bond_dim=8, kernel_initializer=seeded)
    layer.build((None, 8))
    r = _prefix_correlation(_mps_core_noise(layer), layer.projection)
    assert abs(r) > 0.99, (
        f"a caller-supplied seeded instance no longer replays across sites "
        f"(r = {r}): clone_initializer's seeded contract changed"
    )


def test_a_seedless_layer_keeps_its_sites_untied():
    layer = MPSLayer(8, bond_dim=8)
    layer.build((None, 8))
    _assert_pairwise_untied(
        [_mps_core_noise(layer), layer.projection], "MPSLayer()"
    )
