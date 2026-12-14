"""Every constructor in this package validates through one contract.

Four styles used to coexist: strict ``int`` with bool excluded (``BitLinear``,
``OrthoBlock``, both harmonic heads), ``isinstance(x, int)`` with bool admitted
(``OrthogonalButterfly``), ``isinstance(x, (int, float))`` which rejects numpy
scalars (``OrthoBlock``), and a bare comparison everywhere else, which accepted
``MPSLayer(2.5)`` and ``OrthogonalButterfly(num_blocks=True)`` and only failed
at build.

Measured before this change: ``MPSLayer(2.5)`` was accepted, ``CrystalLayer(2.5)``
failed at build with "Cannot convert '(8, 2.5)' to a shape",
``OrthogonalButterfly(num_blocks=np.int64(2))`` raised "must be a positive
integer, got 2", and ``OrthoBlock(4, ortho_reg_factor=np.float32(0.01))`` raised
"must be non-negative, got 0.0099...".

The contract is the one of ``dl_techniques.utils.validation``: bool refused, any
``numbers.Integral`` / ``numbers.Real`` accepted and coerced to a builtin so
``get_config`` stays JSON-safe, NaN and infinity refused, ``ValueError`` always,
and a message naming the layer and the argument.
"""

import json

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

# ---------------------------------------------------------------------

#: ``(layer name, class, argument, kind, a valid value, the other required
#: arguments)``.
CASES = (
    ("BitLinear", BitLinear, "units", "int", 4, {}),
    ("BitLinear", BitLinear, "ste_lambda", "float", 1.0, {"units": 4}),
    ("MPSLayer", MPSLayer, "output_dim", "int", 4, {}),
    ("MPSLayer", MPSLayer, "bond_dim", "int", 4, {"output_dim": 4}),
    ("MPSLayer", MPSLayer, "local_dim", "int", 2, {"output_dim": 4}),
    ("OrthoBlock", OrthoBlock, "units", "int", 4, {}),
    ("OrthoBlock", OrthoBlock, "ortho_reg_factor", "float", 0.01, {"units": 4}),
    ("OrthoBlock", OrthoBlock, "scale_initial_value", "float", 0.8, {"units": 4}),
    ("OrthogonalButterfly", OrthogonalButterfly, "num_blocks", "int", 2, {}),
    ("RFFKernelLayer", RFFKernelLayer, "input_dim", "int", 8, {}),
    ("RFFKernelLayer", RFFKernelLayer, "n_features", "int", 16, {"input_dim": 8}),
    ("RFFKernelLayer", RFFKernelLayer, "gamma", "float", 1.0, {"input_dim": 8}),
    ("KANvolution", KANvolution, "filters", "int", 4, {"kernel_size": 3}),
    ("KANvolution", KANvolution, "grid_size", "int", 8, {"filters": 4, "kernel_size": 3}),
    ("HarmonicDense", HarmonicDense, "units", "int", 4, {}),
    ("HarmonicDense", HarmonicDense, "n", "float", 2.0, {"units": 4}),
    ("HarmonicDense", HarmonicDense, "epsilon", "float", 1e-8, {"units": 4}),
    ("HierarchicalHarmonicHead", HierarchicalHarmonicHead, "num_classes", "int", 8, {}),
    ("HierarchicalHarmonicHead", HierarchicalHarmonicHead, "epsilon", "float", 1e-8,
     {"num_classes": 8}),
    ("CrystalLayer", CrystalLayer, "num_classes", "int", 4, {}),
    ("CrystalLayer", CrystalLayer, "scale", "float", 10.0, {"num_classes": 4}),
    ("CrystalLayer", CrystalLayer, "eps", "float", 1e-7, {"num_classes": 4}),
    ("HierarchicalCrystalLayer", HierarchicalCrystalLayer,
     "num_macro_classes", "int", 2, {"num_micro_per_macro": 2}),
    ("HierarchicalCrystalLayer", HierarchicalCrystalLayer,
     "cluster_spread", "float", 0.25,
     {"num_macro_classes": 2, "num_micro_per_macro": 2}),
    ("CrystalMultiHeadProjection", CrystalMultiHeadProjection, "num_heads", "int", 2, {}),
    ("CrystalMultiHeadProjection", CrystalMultiHeadProjection, "scale", "float", 5.0,
     {"num_heads": 2}),
)

CASE_IDS = [f"{case[0]}.{case[2]}" for case in CASES]


def _build(cls, base, argument, value):
    kwargs = dict(base)
    kwargs[argument] = value
    return cls(**kwargs)


@pytest.mark.parametrize("name,cls,argument,kind,valid,base", CASES, ids=CASE_IDS)
def test_a_bool_is_refused(name, cls, argument, kind, valid, base):
    with pytest.raises(ValueError) as info:
        _build(cls, base, argument, True)
    message = str(info.value)
    assert name in message, message
    assert argument in message, message


@pytest.mark.parametrize("name,cls,argument,kind,valid,base", CASES, ids=CASE_IDS)
def test_a_numpy_scalar_is_accepted_and_coerced(name, cls, argument, kind, valid, base):
    scalar = np.int64(valid) if kind == "int" else np.float32(valid)
    layer = _build(cls, base, argument, scalar)
    stored = layer.get_config()[argument]
    assert type(stored) is (int if kind == "int" else float), (
        f"{name}.{argument} stored as {type(stored).__name__}; a numpy scalar "
        f"reaches get_config and json.dumps raises at save time"
    )
    json.dumps(layer.get_config())


@pytest.mark.parametrize("name,cls,argument,kind,valid,base", CASES, ids=CASE_IDS)
def test_a_non_positive_value_is_refused(name, cls, argument, kind, valid, base):
    if argument == "ortho_reg_factor" or argument == "cluster_spread":
        # Non-negative by contract: zero is a legal setting, only a negative
        # value is refused.
        with pytest.raises(ValueError):
            _build(cls, base, argument, -1)
        return
    if argument == "scale_initial_value":
        # In [0, 1]: zero is legal, -1 is outside the interval.
        with pytest.raises(ValueError):
            _build(cls, base, argument, -1)
        return
    with pytest.raises(ValueError):
        _build(cls, base, argument, 0)
    with pytest.raises(ValueError):
        _build(cls, base, argument, -1)


@pytest.mark.parametrize(
    "name,cls,argument,kind,valid,base",
    [case for case in CASES if case[3] == "float"],
    ids=[f"{c[0]}.{c[2]}" for c in CASES if c[3] == "float"],
)
def test_nan_and_infinity_are_refused(name, cls, argument, kind, valid, base):
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _build(cls, base, argument, bad)


def test_the_reported_gaps_are_closed():
    """The four calls the audit measured, one by one."""
    # MPSLayer(2.5) used to be accepted and fail at build.
    with pytest.raises(ValueError, match="output_dim"):
        MPSLayer(2.5)
    # CrystalLayer(2.5) used to fail at build with a shape error.
    with pytest.raises(ValueError, match="num_classes"):
        CrystalLayer(2.5)
    # OrthogonalButterfly(num_blocks=True) used to be accepted as 1.
    with pytest.raises(ValueError, match="num_blocks"):
        OrthogonalButterfly(num_blocks=True)
    # OrthogonalButterfly(num_blocks=np.int64(2)) used to raise.
    assert OrthogonalButterfly(num_blocks=np.int64(2)).num_blocks == 2
    # OrthoBlock(4, ortho_reg_factor=np.float32(0.01)) used to raise.
    assert OrthoBlock(4, ortho_reg_factor=np.float32(0.01)).ortho_reg_factor == pytest.approx(0.01)
