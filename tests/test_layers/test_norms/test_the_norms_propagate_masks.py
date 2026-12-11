"""Mask propagation across ``layers/norms/`` (finding B13).

A shape-preserving normalization layer that sits directly after an
``Embedding(mask_zero=True)`` must not destroy the Keras mask. At HEAD before
this module landed, 14 of the 16 registered classes did exactly that, and Keras
itself emitted ``UserWarning: Layer '...' does not support masking and will
therefore destroy the mask information``.

``supports_masking = True`` is a PROMISE, not a formality: it says the layer
treats each (sample, token) position independently, so a mask that was valid on
the input is still valid on the output. This module therefore pins BOTH sides of
the promise:

* the **inclusion set** carries the flag AND is measured to be token-independent;
* the **exclusion set** does NOT carry the flag, and the token-coupled members of
  it are measured to genuinely leak across tokens.

The exclusion assertions exist so that a future blanket "add ``supports_masking``
to every norm" sweep fails loudly instead of shipping a false promise.

A third group keeps the promise by a different route: the adaptive band pair and
GRN reduce across positions, so they take the mask in ``call()`` and compute every
statistic over the real positions only (owner item O11). The ``test_masked_statistics_*``
tests at the end measure that padding moves no real position and that a masked
sample equals the run on its real part.

The promise is also a property of the **axis**, not of the class. The same eight
classes that are token-independent at ``axis=-1`` mix tokens at ``axis=1`` - the
measured leak on a ``(3, 5, 8)`` input runs from ``0.914`` (``BandLogitNorm``) to
``23.068`` (``LogitNorm``) - so the last three test groups here pin the flag per
configuration: ``False`` on the token axis, ``True`` on the feature axis however it
is spelled, and still ``True`` at the default after ``build()`` has refined it.
"""

import warnings
from typing import Any, Callable, Dict, List, Tuple

import keras
import numpy as np
import pytest

from tests.numerics import reassociation_atol

from dl_techniques.layers.norms.adaptive_band_rms import AdaptiveBandRMSNorm
from dl_techniques.layers.norms.band_logit_norm import BandLogitNorm
from dl_techniques.layers.norms.band_rms import BandRMSNorm
from dl_techniques.layers.norms.bias_free_batch_norm import BiasFreeBatchNorm
from dl_techniques.layers.norms.dynamic_tanh import DynamicTanh
from dl_techniques.layers.norms.energy_layer_norm import EnergyLayerNorm
from dl_techniques.layers.norms.geo_norm import GeoNorm
from dl_techniques.layers.norms.global_response_norm import (
    GlobalResponseNormalization,
)
from dl_techniques.layers.norms.logit_norm import LogitNorm
from dl_techniques.layers.norms.max_logit_norm import (
    DMLPlus,
    DecoupledMaxLogit,
    MaxLogitNorm,
)
from dl_techniques.layers.norms.polar_weight_norm import PolarWeightNorm
from dl_techniques.layers.norms.rms_norm import RMSNorm
from dl_techniques.layers.norms.mean_centered_adaptive_band_rms_norm import (
    MeanCenteredAdaptiveBandRMSNorm,
)
from dl_techniques.layers.norms.mean_centered_band_rms_norm import (
    MeanCenteredBandRMSNorm,
)
from dl_techniques.layers.norms.mean_centered_rms_norm import MeanCenteredRMSNorm
from dl_techniques.layers.norms.qwen3_next_rms_norm import Qwen3NextRMSNorm

# ---------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------

LayerFactory = Callable[[], keras.layers.Layer]

#: Shape-preserving AND token-independent: every output position depends only on
#: the input at that same (sample, token). These may honestly claim masking.
#: ``DynamicTanh`` and ``EnergyLayerNorm`` already carried the flag before B13.
MASK_PROPAGATING: List[Tuple[str, LayerFactory]] = [
    ("RMSNorm", RMSNorm),
    ("MeanCenteredRMSNorm", MeanCenteredRMSNorm),
    ("Qwen3NextRMSNorm", Qwen3NextRMSNorm),
    ("BandRMSNorm", BandRMSNorm),
    ("MeanCenteredBandRMSNorm", MeanCenteredBandRMSNorm),
    ("LogitNorm", LogitNorm),
    ("MaxLogitNorm", MaxLogitNorm),
    ("BandLogitNorm", BandLogitNorm),
    ("DynamicTanh", DynamicTanh),
    ("EnergyLayerNorm", EnergyLayerNorm),
]

#: Shape-preserving but TOKEN-COUPLED: the output at one token depends on OTHER
#: tokens (and, for ``BiasFreeBatchNorm`` in training mode, on other samples), so
#: a masked position still contributes to what unmasked positions become.
#: ``supports_masking = True`` would be a false promise here - the mask would
#: pass through while the statistics behind it had already been contaminated.
#: The per-layer reason is asserted by ``test_the_token_coupled_exclusions_really_leak``.
TOKEN_COUPLED_EXCLUSIONS: List[Tuple[str, LayerFactory]] = [
    # Training mode computes the batch variance over all non-channel axes.
    ("BiasFreeBatchNorm", BiasFreeBatchNorm),
]

#: Token-coupled WITHOUT a mask, honest WITH one (owner item O11,
#: ``plan-2026-12-11T133644-321957aa/D-013``). The adaptive pair aggregates its RMS
#: over every non-batch axis to drive one ``Dense`` scale per sample; GRN reduces
#: over axes ``1 .. rank-2``. Given a Keras mask, every such reduction runs over the
#: real positions only, so these layers claim ``supports_masking`` and the
#: ``test_masked_statistics_*`` tests below measure that padding moves nothing.
MASKED_STATISTICS: List[Tuple[str, LayerFactory]] = [
    ("AdaptiveBandRMSNorm", AdaptiveBandRMSNorm),
    ("MeanCenteredAdaptiveBandRMSNorm", MeanCenteredAdaptiveBandRMSNorm),
    ("GlobalResponseNormalization", GlobalResponseNormalization),
]

#: Not shape-preserving at all: the first two reduce the feature ``axis`` away,
#: turning ``(B, T, F)`` into ``(B, T)``; the third is a Dense weight
#: reparameterization that changes the feature dim. A propagated mask would not even
#: have a valid shape against the output. Their ARITY differs too and is pinned by
#: ``test_the_shape_changing_exclusions_are_not_shape_preserving``: three tensors from
#: ``DecoupledMaxLogit``, two from ``DMLPlus(component="center")``, and a bare tensor
#: (NOT a tuple) from ``DMLPlus(component="focal")``.
SHAPE_CHANGING_EXCLUSIONS: List[Tuple[str, LayerFactory]] = [
    ("DecoupledMaxLogit", DecoupledMaxLogit),
    ("DMLPlus", lambda: DMLPlus(component="focal")),
    ("PolarWeightNorm", lambda: PolarWeightNorm(units=6)),
]

#: The SAME eight layers, but constructed to normalize over the TOKEN axis.
#: ``supports_masking`` is a promise about the AXIS, not about the class: when the
#: normalized axis IS the token axis, one token's value enters every other token's
#: statistics, so the flag must be False for these configurations even though it is
#: True for the same classes at the default ``axis=-1``.
#: ``DynamicTanh`` and ``EnergyLayerNorm`` are absent because neither takes an
#: ``axis`` argument - they are elementwise / feature-axis by construction.
TOKEN_AXIS_CONFIGURATIONS: List[Tuple[str, LayerFactory]] = [
    ("RMSNorm", lambda: RMSNorm(axis=1)),
    ("MeanCenteredRMSNorm", lambda: MeanCenteredRMSNorm(axis=1)),
    ("Qwen3NextRMSNorm", lambda: Qwen3NextRMSNorm(axis=1)),
    ("BandRMSNorm", lambda: BandRMSNorm(axis=1)),
    ("MeanCenteredBandRMSNorm", lambda: MeanCenteredBandRMSNorm(axis=1)),
    ("LogitNorm", lambda: LogitNorm(axis=1)),
    ("BandLogitNorm", lambda: BandLogitNorm(axis=1)),
    ("MaxLogitNorm", lambda: MaxLogitNorm(axis=1)),
]

#: The same eight spelled with a NON-NEGATIVE index that still names the feature
#: axis of a rank-3 input. The flag must be True here, which is what forces the
#: rule to RESOLVE the axis against the rank instead of pattern-matching ``-1``.
FEATURE_AXIS_CONFIGURATIONS: List[Tuple[str, LayerFactory]] = [
    ("RMSNorm", lambda: RMSNorm(axis=2)),
    ("MeanCenteredRMSNorm", lambda: MeanCenteredRMSNorm(axis=2)),
    ("Qwen3NextRMSNorm", lambda: Qwen3NextRMSNorm(axis=2)),
    ("BandRMSNorm", lambda: BandRMSNorm(axis=2)),
    ("MeanCenteredBandRMSNorm", lambda: MeanCenteredBandRMSNorm(axis=2)),
    ("LogitNorm", lambda: LogitNorm(axis=2)),
    ("BandLogitNorm", lambda: BandLogitNorm(axis=2)),
    ("MaxLogitNorm", lambda: MaxLogitNorm(axis=2)),
]

# All three deliberately DIFFER. A shape assertion written against a tensor whose
# axes happen to be equal cannot tell which axis it read: with BATCH == 3 the line
# ``combined, _, _ = DMLPlus(component="focal")(x)`` unpacked the BATCH axis of a
# single ``(3, 5)`` tensor and "passed", asserting a batch collapse that does not
# exist. It raises ``ValueError: too many values to unpack`` at any other batch size.
BATCH, TOKENS, FEATURES = 4, 5, 8
VOCAB = 11


def _sample_inputs() -> Tuple[np.ndarray, np.ndarray]:
    """Build a base tensor and a copy perturbed at one (sample, token) only.

    The perturbation is deliberately NON-UNIFORM across the feature axis: a
    uniform offset lies in the null space of mean-centering, which silently made
    an earlier version of this probe blind to the mean-centered layers.

    :return: ``(x, x_perturbed)``, differing only at ``[0, TOKENS - 1, :]``.
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(BATCH, TOKENS, FEATURES)).astype("float32")
    perturbed = x.copy()
    perturbed[0, TOKENS - 1, :] += 100.0 * rng.normal(size=(FEATURES,))
    return x, perturbed


def _make_nontrivial(layer: keras.layers.Layer) -> None:
    """Give an internal band ``Dense`` a non-zero kernel, if the layer has one.

    ``AdaptiveBandRMSNorm`` and its mean-centered sibling default to
    ``band_initializer="zeros"``, which pins the Dense output to a constant and
    makes any token-coupling probe read exactly ``0.0`` regardless of the input.
    That is a probe that cannot fail; a trained model has no such kernel.

    :param layer: A built layer, possibly owning a ``dense_layer`` sublayer.
    :type layer: keras.layers.Layer
    """
    dense = getattr(layer, "dense_layer", None)
    if dense is None:
        return
    rng = np.random.default_rng(1)
    kernel = dense.kernel
    dense.kernel.assign(
        keras.ops.convert_to_tensor(
            rng.normal(size=kernel.shape).astype("float32")
        )
    )


def _cross_token_leak(
    factory: LayerFactory,
    training: bool,
) -> float:
    """Measure how much a change at ONE token moves the OTHER tokens' outputs.

    :param factory: Zero-argument callable returning a fresh layer.
    :type factory: LayerFactory
    :param training: Value forwarded as the ``training`` argument.
    :type training: bool
    :return: ``max|delta|`` over every output position except the perturbed one.
    :rtype: float
    """
    x, perturbed = _sample_inputs()
    layer = factory()
    layer.build(x.shape)
    _make_nontrivial(layer)

    base = keras.ops.convert_to_numpy(
        layer(keras.ops.convert_to_tensor(x), training=training)
    )
    moved = keras.ops.convert_to_numpy(
        layer(keras.ops.convert_to_tensor(perturbed), training=training)
    )

    other_tokens = float(
        np.max(np.abs(base[0, : TOKENS - 1] - moved[0, : TOKENS - 1]))
    )
    other_samples = float(np.max(np.abs(base[1:] - moved[1:])))
    return max(other_tokens, other_samples)


def _embedding_model(layer: keras.layers.Layer) -> Dict[str, Any]:
    """Run a mask-producing ``Embedding`` into ``layer`` and report both masks.

    :param layer: The normalization layer under test.
    :type layer: keras.layers.Layer
    :return: ``{"embedding_mask": ..., "output_mask": ..., "output": ...}``.
    :rtype: Dict[str, Any]
    """
    inputs = keras.Input(shape=(TOKENS,), dtype="int32")
    embedded = keras.layers.Embedding(
        input_dim=VOCAB, output_dim=FEATURES, mask_zero=True
    )(inputs)
    outputs = layer(embedded)
    return {
        "embedding_mask": getattr(embedded, "_keras_mask", None),
        "output_mask": getattr(outputs, "_keras_mask", None),
        "output": outputs,
    }


def _flag_after_build(factory: LayerFactory) -> bool:
    """Report ``supports_masking`` once the layer has seen its input rank.

    The flag is only decidable against a rank: ``axis=2`` is the feature axis of a
    rank-3 input and the token axis of a rank-4 one. Keras reads the attribute
    inside ``__call__``, which runs ``build()`` first, so a build-time refinement is
    the one that governs whether the mask actually survives.

    :param factory: Zero-argument callable returning a fresh layer.
    :type factory: LayerFactory
    :return: The value of ``supports_masking`` after ``build``.
    :rtype: bool
    """
    layer = factory()
    layer.build((BATCH, TOKENS, FEATURES))
    return layer.supports_masking


# ---------------------------------------------------------------------------
# Inclusion set
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,factory", MASK_PROPAGATING, ids=lambda v: v)
def test_the_mask_propagating_norms_preserve_shape(
    name: str, factory: LayerFactory
) -> None:
    """Shape preservation is a precondition for claiming mask support."""
    x, _ = _sample_inputs()
    layer = factory()
    output = layer(keras.ops.convert_to_tensor(x))
    assert tuple(output.shape) == x.shape, (
        f"{name} is not shape-preserving; it must not claim supports_masking"
    )


@pytest.mark.parametrize("name,factory", MASK_PROPAGATING, ids=lambda v: v)
def test_the_mask_propagating_norms_declare_supports_masking(
    name: str, factory: LayerFactory
) -> None:
    """The flag itself. RED at HEAD for the seven B13 layers."""
    assert factory().supports_masking is True, (
        f"{name}.supports_masking is not True, so Keras drops the mask "
        f"(and warns) whenever it follows an Embedding(mask_zero=True)"
    )


@pytest.mark.parametrize("name,factory", MASK_PROPAGATING, ids=lambda v: v)
def test_the_mask_survives_an_embedding(
    name: str, factory: LayerFactory
) -> None:
    """The behaviour the flag exists for: the mask reaches the next layer."""
    result = _embedding_model(factory())
    assert result["embedding_mask"] is not None, (
        "precondition failed: Embedding(mask_zero=True) produced no mask"
    )
    assert result["output_mask"] is not None, (
        f"{name} destroyed the Keras mask; downstream layers lose it silently"
    )


@pytest.mark.parametrize("name,factory", MASK_PROPAGATING, ids=lambda v: v)
def test_the_mask_propagating_norms_are_token_independent(
    name: str, factory: LayerFactory
) -> None:
    """The flag is only honest if no other position moves. Measured, not assumed."""
    for training in (False, True):
        leak = _cross_token_leak(factory, training=training)
        assert leak == 0.0, (
            f"{name} (training={training}) moved another position by {leak:.3e}; "
            f"it is token-coupled and must NOT claim supports_masking"
        )


# ---------------------------------------------------------------------------
# Exclusion set - a future blanket sweep must fail here
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,factory",
    TOKEN_COUPLED_EXCLUSIONS + SHAPE_CHANGING_EXCLUSIONS,
    ids=lambda v: v,
)
def test_the_excluded_norms_do_not_claim_masking(
    name: str, factory: LayerFactory
) -> None:
    """These layers must NOT carry the flag; setting it would be a false promise."""
    assert factory().supports_masking is False, (
        f"{name} claims supports_masking, but it is either token-coupled or not "
        f"shape-preserving. Do not add the flag here - see the module docstring "
        f"and decisions.md D-007 of plan-2026-08-25T195813-d5a035ab"
    )


@pytest.mark.parametrize(
    "name,factory", TOKEN_COUPLED_EXCLUSIONS + MASKED_STATISTICS, ids=lambda v: v
)
def test_the_token_coupled_exclusions_really_leak(
    name: str, factory: LayerFactory
) -> None:
    """Document WHY each token-coupled layer is excluded or needs masked statistics.

    For the ``MASKED_STATISTICS`` members this is also the precondition of the
    padding tests below: without a mask the coupling is real, so their ``0.0``
    with a mask is the mask at work, not a probe that cannot see.
    """
    leak = max(
        _cross_token_leak(factory, training=False),
        _cross_token_leak(factory, training=True),
    )
    assert leak > 1e-3, (
        f"{name} was excluded from supports_masking on the grounds that it mixes "
        f"tokens, but the measured cross-position leak is only {leak:.3e}. Either "
        f"the layer changed or this probe went blind - re-adjudicate before "
        f"moving it into MASK_PROPAGATING"
    )


def test_the_shape_changing_exclusions_are_not_shape_preserving() -> None:
    """Pin the structural reason the last three are excluded."""
    x = keras.ops.convert_to_tensor(_sample_inputs()[0])

    decoupled = DecoupledMaxLogit()(x)
    assert isinstance(decoupled, (tuple, list)) and len(decoupled) == 3
    combined, max_cosine, max_norm = decoupled
    assert tuple(combined.shape) == (BATCH, TOKENS)
    assert tuple(max_cosine.shape) == (BATCH, TOKENS)
    assert tuple(max_norm.shape) == (BATCH, TOKENS)

    # DMLPlus returns a DIFFERENT arity per component, and "focal" returns a bare
    # tensor rather than a tuple. Assert that before unpacking anything: a 3-way
    # unpack of a single (BATCH, TOKENS) tensor iterates the BATCH axis and reads as
    # a pass whenever BATCH happens to be 3.
    focal = DMLPlus(component="focal")(x)
    assert not isinstance(focal, (tuple, list))
    assert tuple(focal.shape) == (BATCH, TOKENS)

    center = DMLPlus(component="center")(x)
    assert isinstance(center, (tuple, list)) and len(center) == 2
    assert tuple(center[0].shape) == (BATCH, TOKENS)
    assert tuple(center[1].shape) == (BATCH, TOKENS, 1)

    # units=6 is deliberately none of BATCH/TOKENS/FEATURES, so the trailing axis
    # here is identified by its value and not by a coincidence. units=4 would now
    # equal BATCH and make (4, 5, 6) indistinguishable from its own transpose.
    projected = PolarWeightNorm(units=6)(x)
    assert tuple(projected.shape) == (BATCH, TOKENS, 6)


# ---------------------------------------------------------------------------
# The flag is a property of the AXIS, not of the class
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,factory", TOKEN_AXIS_CONFIGURATIONS, ids=lambda v: v
)
def test_the_token_axis_configurations_really_leak(
    name: str, factory: LayerFactory
) -> None:
    """Precondition for the next two tests: at ``axis=1`` the coupling is real."""
    leak = max(
        _cross_token_leak(factory, training=False),
        _cross_token_leak(factory, training=True),
    )
    assert leak > 1e-3, (
        f"{name}(axis=1) was expected to mix tokens, but the measured "
        f"cross-position leak is only {leak:.3e} - this probe has gone blind"
    )


@pytest.mark.parametrize(
    "name,factory", TOKEN_AXIS_CONFIGURATIONS, ids=lambda v: v
)
def test_the_token_axis_configurations_do_not_claim_masking(
    name: str, factory: LayerFactory
) -> None:
    """RED at HEAD: the flag was set unconditionally in ``__init__``."""
    assert _flag_after_build(factory) is False, (
        f"{name}(axis=1) advertises supports_masking, but it normalizes OVER the "
        f"token axis and was measured to leak across tokens. The flag must be "
        f"decided from the resolved axes, not set unconditionally"
    )


@pytest.mark.parametrize(
    "name,factory", TOKEN_AXIS_CONFIGURATIONS, ids=lambda v: v
)
def test_the_token_axis_configurations_drop_the_mask(
    name: str, factory: LayerFactory
) -> None:
    """The behaviour behind the flag: a wrong mask must NOT reach the next layer.

    Keras announces the drop with its own ``UserWarning``, which this suite turns
    into an error (``pyproject.toml`` ``filterwarnings = ["error::UserWarning"]``).
    Catching it here is the assertion: the warning firing IS Keras confirming it
    read ``supports_masking`` as ``False``, and it is what a user who wires one of
    these configurations behind an ``Embedding(mask_zero=True)`` will see.
    """
    with pytest.warns(UserWarning, match="does not support masking"):
        result = _embedding_model(factory())
    assert result["embedding_mask"] is not None, (
        "precondition failed: Embedding(mask_zero=True) produced no mask"
    )
    assert result["output_mask"] is None, (
        f"{name}(axis=1) propagated the Keras mask, but its output at an unmasked "
        f"token already depends on the masked ones - downstream code would trust a "
        f"padding-aware result that is not one"
    )


@pytest.mark.parametrize(
    "name,factory", FEATURE_AXIS_CONFIGURATIONS, ids=lambda v: v
)
def test_the_feature_axis_configurations_still_claim_masking(
    name: str, factory: LayerFactory
) -> None:
    """``axis=2`` IS the feature axis of a rank-3 input; honesty is not timidity."""
    assert _flag_after_build(factory) is True, (
        f"{name}(axis=2) on a rank-3 input normalizes the FEATURE axis and was "
        f"measured token-independent, so refusing the flag here would be "
        f"conservative rather than honest - resolve the axis against the rank"
    )


@pytest.mark.parametrize("name,factory", MASK_PROPAGATING, ids=lambda v: v)
def test_the_default_axis_still_claims_masking_after_build(
    name: str, factory: LayerFactory
) -> None:
    """The refinement must not take the flag away from the default construction."""
    assert _flag_after_build(factory) is True, (
        f"{name} lost supports_masking during build() at the DEFAULT axis, which "
        f"is the configuration the flag was measured honest for"
    )


# ---------------------------------------------------------------------------
# Masked statistics (owner item O11, plan-2026-12-11T133644-321957aa/D-013)
# ---------------------------------------------------------------------------

#: Real length per sample along axis 1. Sample 0 is the one compared against its
#: truncated run; sample 1 keeps the batch from being a single row.
_REAL_LENGTHS = (3, 5)

#: ``(id, factory, input shape)``. The rank-4 GRN case carries a ``(B, H, W)`` mask.
#: ``axis=(1, 2)`` on a rank-3 input is the adaptive pair's global spelling
#: (``units == 1``), so the truncated run can be fed to the SAME built layer.
MASKED_CASES: List[Tuple[str, LayerFactory, Tuple[int, ...]]] = [
    ("AdaptiveBandRMSNorm-axis-1", lambda: AdaptiveBandRMSNorm(axis=-1), (2, 6, 8)),
    ("AdaptiveBandRMSNorm-axis12", lambda: AdaptiveBandRMSNorm(axis=(1, 2)), (2, 6, 8)),
    ("MeanCenteredAdaptiveBandRMSNorm-axis-1",
     lambda: MeanCenteredAdaptiveBandRMSNorm(axis=-1), (2, 6, 8)),
    ("MeanCenteredAdaptiveBandRMSNorm-axis12",
     lambda: MeanCenteredAdaptiveBandRMSNorm(axis=(1, 2)), (2, 6, 8)),
    ("GlobalResponseNormalization-rank3", GlobalResponseNormalization, (2, 6, 8)),
    ("GlobalResponseNormalization-rank4", GlobalResponseNormalization, (2, 6, 4, 8)),
]
_MASKED_IDS = [case[0] for case in MASKED_CASES]


def _masked_inputs(shape: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``x``, its mask over every axis but the last, and ``x`` with padding x10.

    :param shape: Input shape, rank 3 or 4, batch 2.
    :type shape: Tuple[int, ...]
    :return: ``(x, mask, x_padding_scaled)``; ``mask`` has shape ``shape[:-1]``
        and marks the first ``_REAL_LENGTHS[b]`` entries of axis 1 as real.
    :rtype: Tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    rng = np.random.default_rng(7)
    x = rng.normal(size=shape).astype("float32")
    mask = np.zeros(shape[:-1], dtype=bool)
    for b, length in enumerate(_REAL_LENGTHS):
        mask[b, :length] = True
    scaled = x.copy()
    scaled[~mask] *= 10.0
    return x, mask, scaled


def _built_nontrivial(factory: LayerFactory, shape: Tuple[int, ...]) -> keras.layers.Layer:
    """Build a layer and draw every weight from a normal, so no statistic is pinned.

    A zero ``Dense`` kernel (the adaptive pair's default) or a constant gamma would
    make the scale independent of the statistics, and a padding probe would read
    ``0.0`` for the wrong reason.

    :param factory: Zero-argument callable returning a fresh layer.
    :type factory: LayerFactory
    :param shape: Input shape to build at.
    :type shape: Tuple[int, ...]
    :return: The built layer.
    :rtype: keras.layers.Layer
    """
    layer = factory()
    layer.build(shape)
    rng = np.random.default_rng(3)
    layer.set_weights(
        [rng.normal(scale=0.5, size=w.shape).astype("float32") for w in layer.get_weights()]
    )
    return layer


def _np(t: Any) -> np.ndarray:
    return keras.ops.convert_to_numpy(t)


@pytest.mark.parametrize("name,factory", MASKED_STATISTICS, ids=lambda v: v)
def test_masked_statistics_norms_declare_supports_masking(
    name: str, factory: LayerFactory
) -> None:
    """The flag: the mask is consumed by the statistics, then handed on."""
    assert factory().supports_masking is True, (
        f"{name} must claim supports_masking: with a mask its statistics ignore "
        f"the padding (owner item O11)"
    )


@pytest.mark.parametrize("case_id,factory,shape", MASKED_CASES, ids=_MASKED_IDS)
def test_masked_statistics_padding_content_moves_no_real_position(
    case_id: str, factory: LayerFactory, shape: Tuple[int, ...]
) -> None:
    """Scaling the padding content x10 moves no real position by a single bit.

    The same perturbation without the mask moves real positions (the
    precondition, asserted first), so the ``0.0`` is the mask at work.
    """
    x, mask, scaled = _masked_inputs(shape)
    layer = _built_nontrivial(factory, shape)

    unmasked_move = float(np.max(np.abs(_np(layer(x)) - _np(layer(scaled)))[mask]))
    assert unmasked_move > 1e-3, (
        f"{case_id}: precondition failed, padding moves real positions by only "
        f"{unmasked_move:.3e} without a mask, so this probe cannot see a leak"
    )

    masked_move = float(np.max(np.abs(
        _np(layer(x, mask=mask)) - _np(layer(scaled, mask=mask))
    )[mask]))
    assert masked_move == 0.0, (
        f"{case_id}: with a mask, padding content still moves real positions by "
        f"{masked_move:.3e}"
    )


@pytest.mark.parametrize("case_id,factory,shape", MASKED_CASES, ids=_MASKED_IDS)
def test_masked_statistics_equal_the_truncated_run(
    case_id: str, factory: LayerFactory, shape: Tuple[int, ...]
) -> None:
    """A masked sample's real positions equal the unmasked run on its real part alone.

    This is what pins the COUNT: a masked sum divided by the padded length would
    pass the padding test above and miss here by far more than rounding. The
    bound is rounding only: the two runs reduce tensors of different shapes, so
    the backend groups the same real summands differently. Measured on CPU
    (2026-12-11): 0.0 for the five rank-3 cases, 2.4e-07 (one float32 ulp at the
    output scale) for GRN at rank 4, whose score sums 24 entries against 12.
    """
    x, mask, _ = _masked_inputs(shape)
    layer = _built_nontrivial(factory, shape)

    length = _REAL_LENGTHS[0]
    masked = _np(layer(x, mask=mask))[0, :length]
    truncated = _np(layer(x[:1, :length]))[0]
    diff = float(np.max(np.abs(masked - truncated)))
    atol = reassociation_atol(
        [int(np.prod(shape[1:]))], num_steps=2, scale=float(np.max(np.abs(truncated)))
    )
    assert diff <= atol, (
        f"{case_id}: masked output differs from the truncated run by {diff:.3e} "
        f"(rounding bound {atol:.3e})"
    )


@pytest.mark.parametrize("case_id,factory,shape", MASKED_CASES, ids=_MASKED_IDS)
def test_masked_statistics_an_all_padding_sample_stays_finite(
    case_id: str, factory: LayerFactory, shape: Tuple[int, ...]
) -> None:
    """A sample with no real position falls back to finite statistics."""
    x, mask, _ = _masked_inputs(shape)
    mask[0] = False
    layer = _built_nontrivial(factory, shape)
    out = _np(layer(x, mask=mask))
    assert np.isfinite(out).all(), f"{case_id}: an all-padding sample gave a non-finite output"


@pytest.mark.parametrize("name,factory", MASKED_STATISTICS, ids=lambda v: v)
def test_masked_statistics_the_embedding_mask_reaches_the_statistics(
    name: str, factory: LayerFactory
) -> None:
    """Functional ``Embedding(mask_zero=True)``: the mask survives and is USED.

    Survival alone could be a flag with no effect, so the padded batch's real
    tokens are also compared with the same model run on the real tokens only.
    """
    inputs = keras.Input(shape=(None,), dtype="int32")
    embedded = keras.layers.Embedding(
        input_dim=VOCAB, output_dim=FEATURES, mask_zero=True
    )(inputs)
    layer = factory()
    outputs = layer(embedded)
    assert getattr(outputs, "_keras_mask", None) is not None, (
        f"{name} destroyed the Keras mask"
    )
    model = keras.Model(inputs, outputs)
    rng = np.random.default_rng(5)
    for weight in layer.weights:
        weight.assign(rng.normal(scale=0.5, size=weight.shape).astype("float32"))

    padded = np.array([[3, 5, 7, 0, 0, 0], [2, 4, 6, 8, 9, 0]], dtype="int32")
    real = padded[:1, :3]
    unpadded = _np(model(real))[0]
    diff = float(np.max(np.abs(_np(model(padded))[0, :3] - unpadded)))
    atol = reassociation_atol(
        [TOKENS * FEATURES], num_steps=2, scale=float(np.max(np.abs(unpadded)))
    )
    assert diff <= atol, (
        f"{name}: the real tokens of a padded batch differ from the unpadded run "
        f"by {diff:.3e} (rounding bound {atol:.3e}), so the propagated mask did "
        f"not reach the statistics"
    )


# ---------------------------------------------------------------------------
# GeoNorm: two inputs, keeps the mask of its state x (owner items O4 / #14)
# ---------------------------------------------------------------------------
#
# Keras hands a list-input layer the mask list ``[mask_x, mask_s]``. GeoNorm is
# token-independent (``test_geo_norm.py::TestRobustness``), so it may claim the
# flag; ``compute_mask`` returns the mask of the state ``x``, whose positions the
# output keeps. Before O4 Keras warned that the layer destroys the mask.

GEO_PADDED = np.array([[3, 5, 7, 0, 0, 0], [2, 4, 6, 8, 9, 0]], dtype="int32")


def _geo_model() -> keras.Model:
    """``Embedding(mask_zero=True)`` -> ``GeoNorm([e, Dense(e)])`` -> masked pooling."""
    tokens = keras.Input(shape=(None,), dtype="int32")
    embedded = keras.layers.Embedding(VOCAB, FEATURES, mask_zero=True)(tokens)
    update = keras.layers.Dense(FEATURES)(embedded)
    stepped = GeoNorm(name="geo")([embedded, update], layer_idx=1)
    pooled = keras.layers.GlobalAveragePooling1D()(stepped)
    return keras.Model(tokens, [stepped, pooled])


def test_geo_norm_declares_supports_masking() -> None:
    assert GeoNorm().supports_masking is True


def test_geo_norm_keeps_the_mask_of_x_without_a_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _geo_model()
        embedded = keras.layers.Embedding(VOCAB, FEATURES, mask_zero=True)(GEO_PADDED)
        eager = GeoNorm()([embedded, embedded * 0.5], layer_idx=1)
    destroyed = [str(w.message) for w in caught if "destroy the mask" in str(w.message)]
    assert destroyed == [], destroyed
    assert getattr(model.get_layer("geo").output, "_keras_mask", None) is not None
    np.testing.assert_array_equal(_np(eager._keras_mask), GEO_PADDED != 0)


def test_geo_norm_a_mask_on_s_alone_is_not_the_output_mask() -> None:
    state = keras.Input(shape=(None, FEATURES))
    tokens = keras.Input(shape=(None,), dtype="int32")
    update = keras.layers.Embedding(VOCAB, FEATURES, mask_zero=True)(tokens)
    assert getattr(GeoNorm()([state, update], layer_idx=1), "_keras_mask", None) is None


def test_geo_norm_downstream_pooling_reads_the_mask_and_survives_a_round_trip(tmp_path) -> None:
    model = _geo_model()
    stepped, pooled = (_np(t) for t in model(GEO_PADDED))
    real = (GEO_PADDED != 0)[..., None].astype("float32")
    masked_mean = (stepped * real).sum(1) / real.sum(1)
    np.testing.assert_allclose(pooled, masked_mean, rtol=0, atol=1e-6)
    assert np.abs(stepped.mean(1) - masked_mean).max() > 1e-3     # the plain mean differs
    path = str(tmp_path / "geo_mask.keras")
    model.save(path)
    np.testing.assert_array_equal(_np(keras.models.load_model(path)(GEO_PADDED)[1]), pooled)
