"""The public methods that bypass ``Layer.__call__`` must not fail cryptically.

``beam_call``, ``cluster_probs``, ``reassign`` and ``set_n_per_level`` call the
layer's internals directly, so they get no build check and no autocast: on an
unbuilt layer they reached for weights that do not exist yet and surfaced
whatever that access happened to raise. ``OrthogonalButterfly.inverse`` was in
the same family -- it called ``self.call(...)``, which skips ``__call__``
entirely, so ``OrthogonalButterfly().inverse(x)`` raised
``ValueError: Can't convert Python sequence with mixed types to Tensor`` from
the un-built reshape.

Every one of them now says what is wrong, and ``inverse`` goes through
``__call__`` so it builds and autocasts like any other call.
"""

import numpy as np
import pytest

from dl_techniques.layers.structured_linear.hierarchical_harmonic import (
    HierarchicalHarmonicHead,
)
from dl_techniques.layers.structured_linear.orthogonal_butterfly import (
    OrthogonalButterfly,
)


def _unbuilt_head():
    return HierarchicalHarmonicHead(12, branching=(3, 4))


@pytest.mark.parametrize(
    "method,args",
    [
        ("beam_call", (np.zeros((2, 6), "float32"), 2)),
        ("cluster_probs", (np.zeros((2, 6), "float32"),)),
        ("reassign", ()),
        ("set_n_per_level", (2.0,)),
    ],
)
def test_an_unbuilt_head_refuses_every_public_method(method, args):
    head = _unbuilt_head()
    with pytest.raises(ValueError) as info:
        getattr(head, method)(*args)
    message = str(info.value)
    assert "build" in message.lower(), message
    assert type(head).__name__ in message, message


@pytest.mark.parametrize(
    "method,args",
    [
        ("beam_call", (np.zeros((2, 6), "float32"), 2)),
        ("cluster_probs", (np.zeros((2, 6), "float32"),)),
        ("reassign", ()),
        ("set_n_per_level", (2.0,)),
    ],
)
def test_a_built_head_still_accepts_every_public_method(method, args):
    head = _unbuilt_head()
    head.build((None, 6))
    getattr(head, method)(*args)


def test_inverse_on_an_unbuilt_butterfly_builds_instead_of_raising():
    layer = OrthogonalButterfly()
    x = np.random.default_rng(0).standard_normal((2, 8)).astype("float32")
    out = layer.inverse(x)
    assert layer.built, "inverse must go through __call__, which builds the layer"
    assert tuple(np.asarray(out).shape) == (2, 8)


def test_inverse_matches_call_with_inverse_true():
    layer = OrthogonalButterfly(angle_initializer="glorot_uniform")
    x = np.random.default_rng(1).standard_normal((3, 8)).astype("float32")
    layer(x)
    np.testing.assert_allclose(
        np.asarray(layer.inverse(x)),
        np.asarray(layer(x, inverse=True)),
        atol=0.0,
        rtol=0,
    )


def test_inverse_round_trips_a_built_layer():
    layer = OrthogonalButterfly(angle_initializer="glorot_uniform", use_bias=True)
    x = np.random.default_rng(2).standard_normal((3, 8)).astype("float32")
    np.testing.assert_allclose(
        np.asarray(layer.inverse(layer(x))), x, atol=1e-5, rtol=0
    )
