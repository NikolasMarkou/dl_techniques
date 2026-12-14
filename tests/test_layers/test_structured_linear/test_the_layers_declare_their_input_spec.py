"""Every layer declares its input contract, and Keras enforces it.

Four layers re-checked the input width by hand inside ``call`` and the other
seven did not check at all, so the same mistake produced four different
messages and seven silent shape errors. A declared ``input_spec`` gives one
uniform ``ValueError`` from ``Layer.__call__`` before ``call`` runs, for all
eleven.
"""

import numpy as np
import pytest

from dl_techniques.layers.structured_linear.bitlinear_layer import BitLinear
from dl_techniques.layers.structured_linear.crystal_layer import CrystalLayer
from dl_techniques.layers.structured_linear.crystal_multihead_projection import (
    CrystalMultiHeadProjection,
)
from dl_techniques.layers.structured_linear.harmonic_dense import HarmonicDense
from dl_techniques.layers.structured_linear.hierarchical_crystal_layer import (
    HierarchicalCrystalLayer,
)
from dl_techniques.layers.structured_linear.hierarchical_harmonic import (
    HierarchicalHarmonicHead,
)
from dl_techniques.layers.structured_linear.kanvolution import KANvolution
from dl_techniques.layers.structured_linear.mps_layer import MPSLayer
from dl_techniques.layers.structured_linear.orthoblock import OrthoBlock
from dl_techniques.layers.structured_linear.orthogonal_butterfly import (
    OrthogonalButterfly,
)
from dl_techniques.layers.structured_linear.random_fourier_features import (
    RFFKernelLayer,
)

#: ``(name, factory, built shape, a wrong-width input)``.
CASES = (
    ("BitLinear", lambda: BitLinear(4), (None, 8), (2, 7)),
    ("MPSLayer", lambda: MPSLayer(4), (None, 8), (2, 7)),
    ("OrthoBlock", lambda: OrthoBlock(4), (None, 8), (2, 7)),
    ("OrthogonalButterfly", lambda: OrthogonalButterfly(), (None, 8), (2, 4)),
    ("RFFKernelLayer", lambda: RFFKernelLayer(8), (None, 8), (2, 7)),
    ("KANvolution", lambda: KANvolution(3, 3), (None, 8, 8, 3), (2, 8, 8, 5)),
    ("HarmonicDense", lambda: HarmonicDense(4), (None, 8), (2, 7)),
    ("HierarchicalHarmonicHead", lambda: HierarchicalHarmonicHead(8),
     (None, 8), (2, 7)),
    ("CrystalLayer", lambda: CrystalLayer(4), (None, 8), (2, 7)),
    ("HierarchicalCrystalLayer", lambda: HierarchicalCrystalLayer(2, 2),
     (None, 8), (2, 7)),
    ("CrystalMultiHeadProjection", lambda: CrystalMultiHeadProjection(2),
     (None, 8), (2, 6)),
)

CASE_IDS = [case[0] for case in CASES]


@pytest.mark.parametrize("name,factory,shape,wrong", CASES, ids=CASE_IDS)
def test_a_built_layer_declares_its_input_spec(name, factory, shape, wrong):
    layer = factory()
    layer.build(shape)
    spec = layer.input_spec
    assert spec is not None, f"{name} declares no input_spec"
    assert spec.axes[-1] == shape[-1], spec.axes


@pytest.mark.parametrize("name,factory,shape,wrong", CASES, ids=CASE_IDS)
def test_a_built_layer_refuses_another_width(name, factory, shape, wrong):
    layer = factory()
    layer.build(shape)
    with pytest.raises(ValueError) as info:
        layer(np.zeros(wrong, "float32"))
    message = str(info.value)
    assert layer.name in message, message


@pytest.mark.parametrize("name,factory,shape,wrong", CASES, ids=CASE_IDS)
def test_a_built_layer_still_accepts_its_own_width(name, factory, shape, wrong):
    layer = factory()
    layer.build(shape)
    good = (2,) + tuple(shape[1:])
    layer(np.zeros(good, "float32"))


def test_a_rank_one_input_is_refused():
    layer = HarmonicDense(4)
    layer.build((None, 8))
    with pytest.raises(ValueError):
        layer(np.zeros((8,), "float32"))
