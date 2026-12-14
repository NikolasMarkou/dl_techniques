"""Every layer round-trips with every initializer, regularizer and constraint set.

The serialization route a caller actually depends on is not ``get_config()``
alone: it is ``from_config``, a JSON round trip of that config, a ``.keras``
save and load, and ``clone_model``. A layer whose own ``from_config`` reaches
for the wrong module (``keras.kernels``, ``keras.biass``) fails all four the
moment a regularizer or a constraint is set, and nothing in the per-layer
suites caught it because they round-tripped the DEFAULT arguments.

Every case here is built by introspection: for each layer, every constructor
argument whose name ends in ``_initializer``, ``_regularizer`` or
``_constraint`` is set to a non-default instance. A new such argument is
covered the day it is added, without editing this file.
"""

import inspect
import json

import keras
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

#: ``(name, class, positional arguments, fixed keyword arguments, input shape
#: without the batch axis)``. The fixed keywords are the ones a case needs and
#: that are not initializer/regularizer/constraint arguments.
CASES = (
    ("BitLinear", BitLinear, (4,), {"use_bias": True}, (8,)),
    ("MPSLayer", MPSLayer, (4,), {}, (8,)),
    ("OrthoBlock", OrthoBlock, (4,), {}, (8,)),
    ("OrthogonalButterfly", OrthogonalButterfly, (), {"use_bias": True}, (8,)),
    ("RFFKernelLayer", RFFKernelLayer, (8,), {}, (8,)),
    ("KANvolution", KANvolution, (3, 3), {}, (6, 6, 4)),
    ("HarmonicDense", HarmonicDense, (4,), {}, (8,)),
    ("HierarchicalHarmonicHead", HierarchicalHarmonicHead, (8,), {}, (8,)),
    ("CrystalLayer", CrystalLayer, (4,), {}, (8,)),
    ("HierarchicalCrystalLayer", HierarchicalCrystalLayer, (2, 2), {}, (8,)),
    ("CrystalMultiHeadProjection", CrystalMultiHeadProjection, (2,), {}, (8,)),
)

CASE_IDS = [case[0] for case in CASES]


def _decorated_kwargs(cls, fixed):
    """Return a non-default instance for every initializer/regularizer/constraint."""
    kwargs = {}
    for name in inspect.signature(cls.__init__).parameters:
        if name in ("self", "kwargs") or name in fixed:
            continue
        if name.endswith("_initializer"):
            kwargs[name] = keras.initializers.GlorotUniform(seed=3)
        elif name.endswith("_regularizer"):
            kwargs[name] = keras.regularizers.L2(1e-3)
        elif name.endswith("_constraint"):
            kwargs[name] = keras.constraints.MaxNorm(2.0)
    return kwargs


def _case(name):
    """Return ``(layer, input_shape)`` for one named case."""
    _, cls, args, fixed, shape = next(case for case in CASES if case[0] == name)
    return cls(*args, **fixed, **_decorated_kwargs(cls, fixed)), shape


def _model(name):
    """Return a functional model holding the decorated layer."""
    layer, shape = _case(name)
    inputs = keras.Input(shape)
    return keras.Model(inputs, layer(inputs))


@pytest.mark.parametrize("name", CASE_IDS)
def test_every_serializable_argument_round_trips_through_from_config(name):
    layer, _ = _case(name)
    config = layer.get_config()
    rebuilt = type(layer).from_config(config)
    assert rebuilt.get_config() == config, name


@pytest.mark.parametrize("name", CASE_IDS)
def test_every_serializable_argument_survives_a_json_round_trip(name):
    layer, _ = _case(name)
    config = json.loads(json.dumps(layer.get_config()))
    rebuilt = type(layer).from_config(config)
    assert rebuilt.get_config() == layer.get_config(), name


@pytest.mark.parametrize("name", CASE_IDS)
def test_every_serializable_argument_survives_a_keras_save_and_load(name, tmp_path):
    model = _model(name)
    path = tmp_path / "model.keras"
    model.save(path)
    loaded = keras.models.load_model(path)
    assert loaded.layers[-1].get_config() == model.layers[-1].get_config(), name


@pytest.mark.parametrize("name", CASE_IDS)
def test_every_serializable_argument_survives_clone_model(name):
    model = _model(name)
    cloned = keras.models.clone_model(model)
    assert cloned.layers[-1].get_config() == model.layers[-1].get_config(), name


@pytest.mark.parametrize("name", CASE_IDS)
def test_no_layer_overrides_from_config(name):
    """The eleven overrides duplicated what the constructors already do.

    Every constructor resolves its initializer, regularizer and constraint
    arguments through ``keras.*.get``, which accepts a serialized dict, so
    Keras' own ``Layer.from_config`` round-trips all eleven (the four tests
    above are the proof). The one override that tried to be clever looked up
    ``keras.kernels`` and ``keras.biass`` and made every regularized or
    constrained model unloadable.
    """
    layer, _ = _case(name)
    assert "from_config" not in type(layer).__dict__, (
        f"{name} defines its own from_config; the default one already round-trips "
        f"every initializer, regularizer and constraint (see the tests above)"
    )
