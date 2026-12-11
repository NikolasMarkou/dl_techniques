"""An unnamed factory layer gets the Keras default name a direct construction gets.

Commit ``6a128e415`` made ``create_normalization_layer`` call
``validate_normalization_config``, which validates by constructing a throwaway layer
through ``_construct``. Built without a name, that throwaway took a Keras auto-name
uid, so ``create_normalization_layer('rms_norm')`` named its layer ``rms_norm_1`` and
every later default name and weight path shifted.

This module never hard-codes a Keras name. Each claim compares the factory (or the
validator) against direct construction of the registered class in a fresh session, so
it holds whatever naming scheme the installed Keras uses. The 19-key loop also covers
classes that create a sublayer in ``__init__`` (``BandLogitNorm``'s inner
``LayerNormalization``).
"""

import keras
import numpy as np
import pytest

from dl_techniques.layers.norms.factory import (
    _REGISTRY,
    create_normalization_layer,
    validate_normalization_config,
)

ALL_TYPES = sorted(_REGISTRY)

# Shape-preserving, single-tensor types, so two of them chain in a functional model.
CHAINABLE_TYPES = sorted(
    key for key, spec in _REGISTRY.items()
    if spec.shape_preserving and spec.output_arity == 1
)


def _direct(normalization_type):
    """Construct the registered class directly, with the factory's forced kwargs.

    :param normalization_type: A key of ``_REGISTRY``.
    :type normalization_type: str
    :return: An unnamed layer, built outside the factory.
    :rtype: keras.layers.Layer
    """
    spec = _REGISTRY[normalization_type]
    return spec.cls(**dict(spec.forced_kwargs))


def _names(constructors):
    """Run the constructors in order in a fresh Keras session and return the names.

    :param constructors: Zero-argument callables, each returning one layer.
    :type constructors: list
    :return: The layer names, in call order.
    :rtype: list
    """
    keras.backend.clear_session()
    return [make().name for make in constructors]


@pytest.mark.parametrize("normalization_type", ALL_TYPES)
def test_unnamed_factory_layers_take_the_direct_construction_names(normalization_type):
    """Two factory creates and one direct construction name like three direct ones."""
    factory = lambda: create_normalization_layer(normalization_type)
    direct = lambda: _direct(normalization_type)

    via_factory = _names([factory, factory, direct])
    via_class = _names([direct, direct, direct])

    assert via_factory == via_class, (
        f"{normalization_type}: the factory consumed Keras auto-name uids. "
        f"factory, factory, direct gave {via_factory}; three direct constructions "
        f"gave {via_class}."
    )


@pytest.mark.parametrize("normalization_type", ALL_TYPES)
def test_a_direct_validator_call_consumes_no_default_name(normalization_type):
    """``validate_normalization_config`` leaves the next default name where it was."""

    def validate_then_construct():
        # The forced kwargs are factory-owned, so the validator gets none of them.
        validate_normalization_config(normalization_type)
        return _direct(normalization_type)

    after_validate = _names([validate_then_construct])
    alone = _names([lambda: _direct(normalization_type)])

    assert after_validate == alone, (
        f"{normalization_type}: a direct validator call shifted the next default name "
        f"from {alone} to {after_validate}."
    )


def test_a_name_in_the_validator_kwargs_reaches_the_class():
    """A ``name`` passed to the validator is the one checked, and it consumes no uid."""

    def validate_named_then_construct():
        assert validate_normalization_config('rms_norm', name='chosen') is True
        return _direct('rms_norm')

    assert _names([validate_named_then_construct]) == _names([lambda: _direct('rms_norm')])
    # Keras refuses a non-string name; the probe name must not mask the caller's.
    with pytest.raises(Exception):
        validate_normalization_config('rms_norm', name=123)


@pytest.mark.parametrize("normalization_type", CHAINABLE_TYPES)
def test_two_layer_weight_paths_match_direct_construction(normalization_type):
    """A two-layer functional model has the same layer names and weight paths either way.

    The layer names are compared too, so the two weightless logit types still assert
    something.
    """

    def weight_paths(make):
        keras.backend.clear_session()
        inputs = keras.Input(shape=(4, 4, 8))
        outputs = make()(make()(inputs))
        model = keras.Model(inputs, outputs)
        model(np.zeros((2, 4, 4, 8), dtype="float32"))
        return [layer.name for layer in model.layers] + [w.path for w in model.weights]

    via_factory = weight_paths(lambda: create_normalization_layer(normalization_type))
    via_class = weight_paths(lambda: _direct(normalization_type))

    assert via_factory == via_class, (
        f"{normalization_type}: names or weight paths differ. factory {via_factory}, "
        f"direct {via_class}."
    )
