"""A list-wrapped single shape, in ``compute_output_shape`` AND in ``build``.

Keras hands a layer a shape as a tuple, as a list of ints, or -- after
deserialization, or from a caller that collected several shapes -- as a list
holding one shape, ``[[None, 8]]``. ``canonical_binary_input_shape`` resolves
all three, and the package documents that all eleven layers route both
``build`` and ``compute_output_shape`` through it.

Only ``compute_output_shape`` did. ``build([[None, 8]])`` succeeded for
``KANvolution`` and raised for the other ten -- ``ValueError: Invalid dtype:
list`` from the first ``add_weight``, or a spurious "last dimension must match
input_dim" from ``RFFKernelLayer``, whose width check read ``input_shape[-1]``
of the OUTER list. The crystal layers were in the same state, so the document
and the code disagreed on all ten.
"""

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

# ---------------------------------------------------------------------

#: ``(name, factory, input shape, output shape)``.
CASES = (
    ("BitLinear", lambda: BitLinear(units=4), (None, 8), (None, 4)),
    ("MPSLayer", lambda: MPSLayer(output_dim=4), (None, 8), (None, 4)),
    ("OrthoBlock", lambda: OrthoBlock(units=4), (None, 8), (None, 4)),
    ("OrthogonalButterfly", lambda: OrthogonalButterfly(), (None, 8), (None, 8)),
    ("RFFKernelLayer", lambda: RFFKernelLayer(input_dim=8), (None, 8), (None, 8)),
    ("KANvolution", lambda: KANvolution(filters=5, kernel_size=3),
     (None, 8, 8, 3), (None, 8, 8, 5)),
    ("HarmonicDense", lambda: HarmonicDense(units=4), (None, 8), (None, 4)),
    ("HierarchicalHarmonicHead", lambda: HierarchicalHarmonicHead(num_classes=8),
     (None, 8), (None, 8)),
    ("CrystalLayer", lambda: CrystalLayer(num_classes=4), (None, 8), (None, 4)),
    ("HierarchicalCrystalLayer", lambda: HierarchicalCrystalLayer(2, 2),
     (None, 8), (None, 4)),
    ("CrystalMultiHeadProjection", lambda: CrystalMultiHeadProjection(num_heads=2),
     (None, 8), (None, 8)),
)

CASE_IDS = [case[0] for case in CASES]


def _wrapped_forms(shape):
    """Every spelling of one shape that a caller or Keras may hand a layer."""
    return [list(shape), [shape], [tuple(shape)]]


@pytest.mark.parametrize("name", CASE_IDS)
@pytest.mark.parametrize("form_index", [0, 1, 2])
def test_compute_output_shape_survives_every_list_wrapped_single_shape(name, form_index):
    _, factory, shape, expected = next(case for case in CASES if case[0] == name)
    layer = factory()
    form = _wrapped_forms(shape)[form_index]
    assert layer.compute_output_shape(form) == expected, name


@pytest.mark.parametrize("name", CASE_IDS)
@pytest.mark.parametrize("form_index", [0, 1, 2])
def test_build_survives_every_list_wrapped_single_shape(name, form_index):
    _, factory, shape, _ = next(case for case in CASES if case[0] == name)
    layer = factory()
    form = _wrapped_forms(shape)[form_index]
    layer.build(form)
    assert layer.built, name
    assert len(layer.weights) > 0, name


@pytest.mark.parametrize("name", CASE_IDS)
def test_the_tuple_form_is_unchanged(name):
    _, factory, shape, expected = next(case for case in CASES if case[0] == name)
    layer = factory()
    assert layer.compute_output_shape(shape) == expected, name
    layer.build(shape)
    assert layer.built, name
