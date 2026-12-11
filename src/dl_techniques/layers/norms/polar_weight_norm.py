"""Polar weight reparameterization, after PolarQuant (Han et al., 2025).

PolarQuant introduced a recursive Cartesian-to-polar transform and used it to
quantize KV-cache vectors. This module reuses that transform as a trainable weight
reparameterization instead. A weight vector ``w`` of dimension ``d``, with ``d`` a
power of two, is stored as one radius ``r = ||w||`` plus ``d - 1`` angles arranged
in ``log2(d)`` hierarchical levels. The map from angles back to Cartesian is smooth
and differentiable, so the angles train by ordinary gradient descent.

This generalizes Weight Normalization (Salimans and Kingma, 2016), which splits a
weight into ``g = ||w||`` and ``v / ||v||``. Here the direction gets a full
hierarchical angular coordinate system rather than a free unit vector. The radius
is an explicit parameter that equals the exact per-unit weight norm, so it can
carry its own regularizer or learning rate.

Contents: :func:`polar_encode`, :func:`polar_decode` and the
:class:`PolarWeightNorm` layer. The layer is NOT registered with
``create_normalization_layer``; import it directly.

.. note::
    **Docstring style.** This file is Sphinx/reST like the rest of
    ``layers/norms/``. It was converted from Google ``Args:`` style in a knowing,
    recorded deviation from the "never convert a file wholesale" rule in
    ``src/dl_techniques/AGENTS.md``. The reasoning: that rule exists to stop a
    blanket style claim being applied to a mixed tree, and this package was not
    mixed. At the time this was the only Google-style file in the package and no
    file carried both styles, so it was a lone outlier rather than one sample
    from a mixed population. The ruling is
    ``plan-2026-08-27T162655-0261908f/D-002``.

Mathematical foundation
-----------------------
A vector ``x`` of dimension ``d = 2^L`` has a bijective polar representation: one
radius ``r = ||x||`` plus ``d - 1`` angles in ``log2(d)`` levels (PolarQuant
Definition 1). Encoding is a balanced binary tree that repeatedly pairs adjacent
coordinates::

    (a, b) -> (atan2(b, a), sqrt(a^2 + b^2))

Each level halves the magnitude count, from ``d`` down to a single radius. The
angles emitted along the way are the directional code. Decoding inverts this with
the symmetric expansion ``(r, psi) -> (r cos psi, r sin psi)`` (PolarQuant
Algorithm 1). Both maps use ``keras.ops`` only, and both operate on 2-D tensors
shaped ``(N, d)``.

The round-trip error of ``polar_decode(*polar_encode(x))`` against ``x`` stays at
the rounding scale of the input dtype. It is a sample maximum, so it grows with
the row count, and its digits do not reproduce at another row count or draw.
``test_polar_weight_norm.py::TestPolarTransform::test_roundtrip`` pins the
float32 tolerance.

Properties
----------
**Exact per-unit norm.** After build and after every optimizer step,
``||kernel[:, j]||_2`` equals ``|radius[j]|`` to rounding, for power-of-two and
padded ``fan_in`` alike (``test_polar_weight_norm.py::TestPolarWeightNorm::
test_exact_norm_at_init`` and ``test_exact_norm_after_optimizer_step``).
Magnitude and direction are separate parameters, so they can take different
regularizers or learning rates.

**Initialization matches Dense.** ``build()`` samples a seed kernel from
``kernel_initializer``, encodes it, and stores the resulting radius and angles. A
freshly built layer therefore reproduces the ``Dense`` kernel that the same
initializer and seed would have produced, to rounding in the variable dtype: the
seed is drawn in the variable dtype (``test_init_reproduces_seed_kernel`` for
float32, ``TestPolarWeightNormInitMatchesDense`` for float64). It is not
bit-identical; do not assert equality.

**Any fan_in.** A non-power-of-two ``fan_in`` is zero-padded to the next power of
two. The reconstructed direction is sliced back to ``fan_in`` and renormalized,
which preserves the exact-norm property. The cost is up to about twice the angle
parameters: a unit stores ``next_power_of_two(fan_in) - 1`` angles against
``fan_in - 1``, a ratio of ``1`` at ``fan_in = 32``, ``31 / 16`` at
``fan_in = 17`` and ``63 / 32`` at ``fan_in = 33``.

The padding is unreachable (owner item O9). A tree node whose sin child covers only
padding coordinates, and whose cos child holds a real one, is a forced node: it
decodes with ``(cos, sin) = (1, 0)`` whatever its stored angle, and encodes as angle
0 with the cos child passed up signed (:func:`polar_encode`, :func:`polar_decode`,
argument ``fan_in``). The padding coordinates therefore decode to exactly zero, the
slice keeps unit norm for every angle value, and the renormalization gain is 1.
There is no floor, no penalty and no extra hyperparameter. A power-of-two
``fan_in`` has no forced node, so its path is unchanged. The stored angles of
forced nodes, and of the all-padding subtrees under them, get zero gradient.

Before this rule the slice gain was ``1 / ||slice||`` and nothing bounded it: at
``fan_in = 5`` the gradient of ``kernel[4, 0]`` grew tenfold per decade of slice
mass (9.95e0 at ``||slice|| = 1e-1``, 9.70e5 at ``1e-6``); it is now ``1e-1`` to
``1e-6``, bounded by 1 (``test_the_slice_gain_stays_bounded_as_the_slice_mass_shrinks``).
A fresh layer's output is bit-identical to the old rule at every ``fan_in``
(``test_a_fresh_layer_is_bit_identical_to_the_rule_without_forced_nodes``), but a
trained padded-``fan_in`` angle set decodes to a different kernel, because the
old rule let the forced nodes' angles move mass into the padding.

**Angular prior, optional.** An ``angle_regularizer`` that pulls level 2 and
higher angles toward ``pi / 4`` imposes a Gaussian-direction prior. PolarQuant
Lemma 2 says higher-level angles of a random Gaussian concentrate there, and that
reproduces here: on a Gaussian draw every level from 2 on has its mean angle near
``pi / 4``, and the spread narrows level by level. The digits move with the draw;
the concentration and the narrowing do not
(``test_polar_weight_norm.py::TestPolarAngleLevels``).

Level 1 is the exception and is why the prior is scoped to level 2 and above. Its
angles come from ``atan2`` on signed coordinates and spread over ``[-pi, pi]``.
From level 2 on, both ``atan2`` arguments are radii and therefore non-negative, so
the angles land in ``[0, pi / 2]`` and tighten with each level. That holds for a
power-of-two ``fan_in`` only. With padding, a forced node passes a signed value up,
so the angle of its parent spans ``[-pi / 2, pi / 2]``, and the forced node's own
angle is 0. Measured over ``fan_in`` 2 to 130: level 2 and higher angles lie in
``[-1.5565, 1.5703]``, negative at levels 2 to 8. A prior centred on ``pi / 4``
pulls those parents toward the wrong sign.

Performance
-----------
The kernel is rebuilt by a cos/sin tree on EVERY forward pass. That is an
``O(units * d)`` overhead on top of the matmul. It is small for research use and
has not been tuned for production inference throughput.

References
----------
- PolarQuant: Quantizing KV Caches with Polar Transformation. Han, Kacham,
  Karbasi, Mirrokni, Zandieh. arXiv:2502.02617 (2025). The paper notes that the
  transform's principles "extend beyond KV cache compression, offering potential
  applications in LLM weight quantization". This module is a training-time
  variant of that idea.
- Weight Normalization: A Simple Reparameterization to Accelerate Training of
  Deep Neural Networks. Salimans and Kingma. arXiv:1602.07868 (2016).
- Tests: ``tests/test_layers/test_norms/test_polar_weight_norm.py`` and
  ``tests/test_initializers/test_polar_initializer.py``.
"""

import numbers
import keras
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import resolve_activation, serialize_activation
from dl_techniques.utils.dtype_policy import statistics_dtype
from dl_techniques.utils.logger import logger
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.tensors import is_power_of_two
from dl_techniques.layers.norms._common import (
    require_bool, require_int, require_keras_spec, require_positive,
)

# ---------------------------------------------------------------------
# Recursive Cartesian <-> Polar transform (paper Definition 1 / Algorithm 1)
# ---------------------------------------------------------------------


def _next_power_of_two(n: int) -> int:
    """Return the smallest power of two greater than or equal to ``n``.

    Used by ``PolarWeightNorm.build`` to pick the padded dimension ``d`` from a
    ``fan_in``. Measured: 1, 2, 4, 8, 8, 16, 16, 32 for inputs 1, 2, 3, 5, 8, 9,
    16, 17.

    :param n: A positive integer.
    :type n: int
    :return: The smallest power of two that is at least ``n``.
    :rtype: int
    :raises ValueError: If ``n`` is below 1. Measured: ``n=0`` raises
        ``ValueError: n must be >= 1, got 0``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return 1 << (n - 1).bit_length()


def _level_sizes(d: int) -> List[int]:
    """Return the angle count for each level of the tree at dimension ``d``.

    The list is ``[d/2, d/4, ..., 1]``. It has ``log2(d)`` entries and they sum to
    ``d - 1``, which is the total angle count. It is empty for ``d == 1``.
    Measured: ``d=8`` gives ``[4, 2, 1]``, ``d=64`` gives
    ``[32, 16, 8, 4, 2, 1]``.

    ``polar_decode`` uses this to split the flat angle vector back into levels, so
    the split must stay the exact inverse of the order ``polar_encode`` emits.

    :param d: The dimension, expected to be a power of two.
    :type d: int
    :return: Angle counts, largest level first.
    :rtype: List[int]
    """
    sizes: List[int] = []
    m = d
    while m > 1:
        m //= 2
        sizes.append(m)
    return sizes


def _forced_nodes(d: int, fan_in: Optional[int]) -> List[Optional[np.ndarray]]:
    """Return, per tree level, the nodes that ``fan_in`` padding forces to ``(1, 0)``.

    A node is forced when its sin child covers only padding coordinates (indices
    ``>= fan_in``) and its cos child holds at least one real coordinate. Shared by
    :func:`polar_encode` and :func:`polar_decode`, so both walk the same tree.
    Measured: ``d=8, fan_in=5`` forces node 2 of level 1, node 1 of level 2 and
    nothing at level 3.

    :param d: The padded dimension, a power of two.
    :type d: int
    :param fan_in: The count of real coordinates, ``1 <= fan_in <= d``, or ``None``
        for no padding.
    :type fan_in: Optional[int]
    :return: One entry per level, largest level first (the order of
        :func:`_level_sizes`): a boolean array of the level's node count, or
        ``None`` when the level has no forced node.
    :rtype: List[Optional[np.ndarray]]
    :raises TypeError: If ``fan_in`` is neither ``None`` nor an integer.
    :raises ValueError: If ``fan_in`` is outside ``[1, d]``.
    """
    sizes = _level_sizes(d)
    if fan_in is None:
        return [None] * len(sizes)
    if isinstance(fan_in, bool) or not isinstance(fan_in, numbers.Integral):
        raise TypeError(f"fan_in must be an int or None, got {fan_in!r}")
    if not 1 <= fan_in <= d:
        raise ValueError(f"fan_in must be in [1, {d}], got {fan_in!r}")
    # DECISION plan-2026-12-11T133644-321957aa/D-013: force the padding-only sin
    # children instead of flooring the slice norm or penalizing padding mass. A floor
    # still allows a gain of 1/floor and adds a config key; a penalty changes the loss.
    masks: List[Optional[np.ndarray]] = []
    span = 1
    for m in sizes:
        cos_start = 2 * span * np.arange(m)
        forced = (cos_start + span >= fan_in) & (cos_start < fan_in)
        masks.append(forced if forced.any() else None)
        span *= 2
    return masks


def polar_encode(
    x: keras.KerasTensor,
    fan_in: Optional[int] = None,
) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
    """Convert Cartesian coordinates to the polar code (paper Algorithm 1, ``Polar``).

    Walks the binary tree bottom-up. At each level it pairs adjacent coordinates,
    emits ``atan2(b, a)`` for every pair, and replaces the pair by its magnitude.
    After ``log2(d)`` levels one radius is left.

    :func:`polar_decode` is the exact inverse, up to rounding in the input dtype
    (``test_polar_weight_norm.py::TestPolarTransform::test_roundtrip``).

    Angle ranges differ by level, and the difference matters when you write an
    ``angle_regularizer``. Level 1 pairs signed input coordinates, so its angles
    span ``[-pi, pi]``. Every later level pairs magnitudes, which are
    non-negative, so its angles land in ``[0, pi / 2]``. The sample extrema move
    with the draw; the containment does not (``TestPolarAngleLevels``).

    With ``fan_in`` set, coordinates ``fan_in`` and above are padding. A forced
    node (its sin child is all padding, :func:`_forced_nodes`) emits angle 0 and
    passes its cos child up unchanged, sign included, so the padding never reaches
    the radius. That changes the range above: the parent of a forced node pairs a
    signed value, so its angle spans ``[-pi / 2, pi / 2]`` instead of
    ``[0, pi / 2]``. Pinned by
    ``test_a_parent_of_a_forced_node_takes_the_sign_of_the_passed_up_coordinate``.

    :param x: 2-D tensor ``(N, d)`` whose last dimension is a power of two and is
        statically known.
    :type x: keras.KerasTensor
    :param fan_in: The count of real coordinates, ``1 <= fan_in <= d``. ``None``
        (the default) means no padding and forces no node.
    :type fan_in: Optional[int]
    :return: ``(radius, angles)``. ``radius`` is ``(N, 1)``. ``angles`` is
        ``(N, d - 1)``, the concatenation of levels 1 to ``log2(d)`` with sizes
        ``[d/2, d/4, ..., 1]``. For ``d == 1`` ``angles`` is ``(N, 0)``.
    :rtype: Tuple[keras.KerasTensor, keras.KerasTensor]
    :raises ValueError: If the last dimension is dynamic. Message:
        ``polar_encode requires a statically known last dim.``
    :raises ValueError: If the last dimension is not a power of two. Measured:
        ``d=3`` raises ``Last dim must be a power of two, got d=3.``
    :raises TypeError: If ``fan_in`` is neither ``None`` nor an integer.
    :raises ValueError: If ``fan_in`` is outside ``[1, d]``.
    """
    d = x.shape[-1]
    if d is None:
        raise ValueError("polar_encode requires a statically known last dim.")
    if not is_power_of_two(d):
        raise ValueError(f"Last dim must be a power of two, got d={d}.")

    r = x
    angle_levels: List[keras.KerasTensor] = []
    m = d
    for forced in _forced_nodes(d, fan_in):
        # Pair up adjacent coordinates: (..., m) -> (..., m/2, 2).
        # `a` holds the odd-indexed radii r_{2j-1}, `b` the even-indexed r_{2j}.
        pair = keras.ops.reshape(r, (-1, m // 2, 2))
        a = pair[:, :, 0]
        b = pair[:, :, 1]
        # Level 1 sees signed coordinates and emits angles in [-pi, pi]. From
        # level 2 on, `a` and `b` are magnitudes, so the angles fall in [0, pi/2].
        angle = keras.ops.arctan2(b, a)
        # The magnitude of each pair becomes the radius vector for the next level.
        radius = keras.ops.sqrt(keras.ops.square(a) + keras.ops.square(b))
        if forced is not None:
            mask = keras.ops.convert_to_tensor(forced[None, :])
            angle = keras.ops.where(mask, keras.ops.zeros_like(angle), angle)
            radius = keras.ops.where(mask, a, radius)
        angle_levels.append(angle)
        r = radius
        m //= 2

    # After the loop `r` has been halved down to a single column: (N, 1).
    radius = r
    if angle_levels:
        # Levels are concatenated largest first, giving (N, d-1).
        angles = keras.ops.concatenate(angle_levels, axis=-1)
    else:
        # d == 1: no pairing happened, so emit an empty (N, 0) angle block by
        # slicing the radius rather than constructing a tensor of another dtype.
        angles = radius[:, :0]
    return radius, angles


def polar_decode(
    radius: keras.KerasTensor,
    angles: keras.KerasTensor,
    fan_in: Optional[int] = None,
) -> keras.KerasTensor:
    """Convert the polar code back to Cartesian (paper Algorithm 1, ``DeQuant``).

    Walks the tree top-down, smallest level first. At each level every radius
    splits into a ``(r cos psi, r sin psi)`` pair, doubling the width. After
    ``log2(d)`` levels the result is ``(N, d)``.

    ``d`` is inferred from the angle count as ``angles.shape[-1] + 1``. The
    ``radius`` argument is a free scale: passing ones yields unit-norm directions,
    which is what ``PolarWeightNorm._reconstruct_kernel`` does.

    With ``fan_in`` set, every forced node (:func:`_forced_nodes`) decodes with
    ``(cos, sin) = (1, 0)`` whatever its stored angle, so coordinates ``fan_in``
    and above come back exactly zero and the first ``fan_in`` carry the whole
    radius. The stored angles of forced nodes and of the padding below them get a
    zero gradient.

    :param radius: Top-level radius, shaped ``(N, 1)``.
    :type radius: keras.KerasTensor
    :param angles: Angle levels shaped ``(N, d - 1)``, in the order
        :func:`polar_encode` emits them. The last dimension must be statically
        known.
    :type angles: keras.KerasTensor
    :param fan_in: The count of real coordinates, ``1 <= fan_in <= d``. ``None``
        (the default) means no padding and forces no node.
    :type fan_in: Optional[int]
    :return: The Cartesian reconstruction, shaped ``(N, d)``.
    :rtype: keras.KerasTensor
    :raises ValueError: If the angle dimension is dynamic. Message:
        ``polar_decode requires a statically known angle dim.``
    :raises TypeError: If ``fan_in`` is neither ``None`` nor an integer.
    :raises ValueError: If ``fan_in`` is outside ``[1, d]``.
    """
    a_dim = angles.shape[-1]
    if a_dim is None:
        raise ValueError("polar_decode requires a statically known angle dim.")
    d = a_dim + 1

    # Split the flat angle vector back into levels [d/2, d/4, ..., 1].
    splits: List[keras.KerasTensor] = []
    start = 0
    for s in _level_sizes(d):
        splits.append(angles[:, start:start + s])
        start += s

    # Start from the single top-level radius, shape (N, 1), the r^(L) of the paper.
    r = radius
    # Walk levels top-down, smallest level first, interleaving cos/sin children.
    for psi, forced in zip(reversed(splits), reversed(_forced_nodes(d, fan_in))):
        cos = keras.ops.cos(psi)
        sin = keras.ops.sin(psi)
        if forced is not None:
            mask = keras.ops.convert_to_tensor(forced[None, :])
            cos = keras.ops.where(mask, keras.ops.ones_like(cos), cos)
            sin = keras.ops.where(mask, keras.ops.zeros_like(sin), sin)
        a = r * cos
        b = r * sin
        # Stack to (N, m, 2) so that the reshape below interleaves each pair's
        # cos child and sin child into adjacent positions.
        stacked = keras.ops.stack([a, b], axis=-1)
        m = psi.shape[-1]
        # Flatten the pair axis back in: (N, m, 2) becomes (N, 2m).
        r = keras.ops.reshape(stacked, (-1, 2 * m))
    return r


# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.norms.polar_weight_norm")
class PolarWeightNorm(keras.layers.Layer):
    """Dense layer whose kernel is stored in polar coordinates.

    Every output unit's weight vector gets an explicit trainable magnitude
    (``radius``) and a hierarchical angular direction (``angles``), instead of a
    free Cartesian kernel. This generalizes Weight Normalization
    (``w = g * v / ||v||``) to a full ``log2(d)``-level angular coordinate system
    taken from PolarQuant's recursive polar transform. The radius is the exact L2
    norm of each reconstructed weight column, so magnitude and direction can carry
    separate regularizers or learning rates.

    The kernel is rebuilt from ``radius`` and ``angles`` on every forward pass.
    There is no stored Cartesian kernel weight.

    **Architecture Overview:**

    .. code-block:: text

                          angles: (units, d - 1)
                                    │
                                    ▼
        ┌─────────────────────────────────────────────────────────┐
        │ full   = polar_decode(ones((units, 1)), angles, fan_in) │
        │          cos/sin tree, log2(d) levels      (units, d)   │
        │ sliced = full[:, :fan_in]              (units, fan_in)  │
        │ unit   = sliced / (||sliced||_2 + epsilon)              │
        └───────────────────────────┬─────────────────────────────┘
                                    │ unit: (units, fan_in)
          radius: (units,) ────────►│
                                    ▼
        ┌─────────────────────────────────────────────────────────┐
        │ kernel_t = unit * radius[:, None]      (units, fan_in)  │
        │            each ROW has L2 norm |radius[j]|             │
        │ kernel   = transpose(kernel_t)         (fan_in, units)  │
        │            so each COLUMN carries |radius[j]|           │
        └───────────────────────────┬─────────────────────────────┘
                                    │ kernel: (fan_in, units)
          x: (batch, ..., fan_in) ─►│
                                    ▼
        ┌─────────────────────────────────────────────────────────┐
        │ out = matmul(cast(x, stat), kernel)                     │
        │ out = out + cast(bias, stat)      (optional; only when  │
        │                                    use_bias is True)    │
        │ out = activation(out)                                   │
        │ out = cast(out, x.dtype)                                │
        └───────────────────────────┬─────────────────────────────┘
                                    │
                                    ▼
                      output: (batch, ..., units)

    ``d`` is ``next_pow2(fan_in)``. The top two boxes are
    ``_reconstruct_kernel``; the bottom box is ``call``. All three boxes run in
    ``stat = statistics_dtype(x.dtype)``, and the output is cast back to
    ``x.dtype``. Under ``mixed_float16`` that is the full-precision path for a
    half-precision input, and under a float64 policy the forward pass is float64
    end to end.

    ``build()`` draws a seed kernel from ``kernel_initializer`` in the variable
    dtype and encodes it, so a fresh layer reproduces the ``Dense`` kernel that the
    same initializer and seed would give, to rounding
    (``TestPolarWeightNormInitMatchesDense`` pins it). Training then moves the radius
    and angle parameters.

    .. note::
        ``build()`` materializes the seed kernel on the host with NumPy to compute
        the initial radius and angles. That runs eagerly, which is what Keras
        ``build()`` always does under the Functional and Sequential APIs and under
        ``model.fit``, since build happens before tracing. The forward ``call()``
        is graph-safe. The one unsupported pattern is wrapping an UNBUILT instance
        directly in ``@tf.function``. Build the layer first, by calling it once
        eagerly or by using ``keras.Input``, before tracing.

    :param units: Output dimensionality. Must be a positive ``int``.
    :type units: int
    :param activation: Activation applied after the bias. A string name,
        ``None``, a serialized dict, or a callable, resolved via
        :func:`resolve_activation`. Defaults to ``None``, which resolves to
        the identity. A ``keras.layers.Layer`` instance raises ``ValueError``.
    :type activation: Optional[Union[str, Dict[str, Any], Callable[..., Any]]]
    :param use_bias: Whether to add a bias vector. Defaults to ``True``.
    :type use_bias: bool
    :param kernel_initializer: Initializer for the SEED kernel that is encoded
        into the initial radius and angles. It is not kept as a weight. Defaults
        to ``'glorot_uniform'``.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param bias_initializer: Initializer for the bias. Defaults to ``'zeros'``.
    :type bias_initializer: Union[str, keras.initializers.Initializer]
    :param radius_regularizer: Regularizer on the per-unit radius. Defaults to
        ``None``.
    :type radius_regularizer: Union[str, keras.regularizers.Regularizer, None]
    :param angle_regularizer: Regularizer on the angle parameters. A regularizer
        pulling level 2 and higher angles toward ``pi / 4`` imposes a
        Gaussian-direction prior; the module docstring states the level
        structure and ``TestPolarAngleLevels`` pins it. Defaults to ``None``.
    :type angle_regularizer: Union[str, keras.regularizers.Regularizer, None]
    :param bias_regularizer: Regularizer on the bias. Defaults to ``None``.
    :type bias_regularizer: Union[str, keras.regularizers.Regularizer, None]
    :param epsilon: Added to the slice norm before dividing, so a direction whose
        first ``fan_in`` components are all zero cannot divide by zero. The slice
        has unit norm at any ``fan_in`` (module docstring, **Any fan_in**), so the
        division only removes rounding. Must be strictly positive. Defaults to
        1e-12.
    :type epsilon: float
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar units: The configured output width, stored as ``int(units)``.
    :vartype units: int
    :ivar activation: The resolved activation callable, produced by
        :func:`resolve_activation`. ``None`` resolves to
        ``keras.activations.linear``, so this attribute is never ``None``; a
        ``keras.layers.Layer`` instance is rejected with ``ValueError`` at
        construction, so it never reaches this attribute.
    :vartype activation: Callable
    :ivar use_bias: The configured flag, stored exactly as passed.
    :vartype use_bias: bool
    :ivar epsilon: The configured epsilon, stored as ``float(epsilon)``.
    :vartype epsilon: float
    :ivar radius: Trainable ``(units,)`` per-unit magnitude, or ``None`` until
        ``build()`` runs.
    :vartype radius: Optional[keras.Variable]
    :ivar angles: Trainable ``(units, d - 1)`` angle block, or ``None`` until
        ``build()`` runs.
    :vartype angles: Optional[keras.Variable]
    :ivar bias: Trainable ``(units,)`` bias, or ``None`` when ``use_bias`` is
        ``False`` or ``build()`` has not run.
    :vartype bias: Optional[keras.Variable]

    :raises TypeError: If ``units`` is not an ``int`` (a bool or a whole ``float``
        such as ``3.0`` included), ``use_bias`` is not a bool, or ``activation`` or
        an initializer or regularizer is not a Keras identifier type. Raised in
        ``__init__``.
    :raises ValueError: If ``units`` is below 1. Measured: ``units=0`` raises
        ``units must be an int >= 1, got 0``. Raised in ``__init__``.
    :raises ValueError: If ``epsilon`` is not strictly positive. Measured:
        ``epsilon=0.0`` raises ``epsilon must be positive, got 0.0``. Raised in
        ``__init__``.
    :raises ValueError: If the last input dimension is dynamic. Measured:
        ``build((None, None))`` raises ``The last dimension of the input must be
        defined.`` Raised in ``build()``.

    Input shape:
        N-D tensor ``(batch, ..., fan_in)``. ``fan_in`` may be any positive
        integer. It is zero-padded internally to the next power of two.

    Output shape:
        N-D tensor ``(batch, ..., units)``.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import PolarWeightNorm

        x = keras.random.normal((8, 7))
        layer = PolarWeightNorm(4, activation="relu")
        y = layer(x)
    """

    def __init__(
        self,
        units: int,
        activation: Optional[Union[str, Dict[str, Any], Callable[..., Any]]] = None,
        use_bias: bool = True,
        kernel_initializer: Union[str, keras.initializers.Initializer] = "glorot_uniform",
        bias_initializer: Union[str, keras.initializers.Initializer] = "zeros",
        radius_regularizer: Union[str, keras.regularizers.Regularizer, None] = None,
        angle_regularizer: Union[str, keras.regularizers.Regularizer, None] = None,
        bias_regularizer: Union[str, keras.regularizers.Regularizer, None] = None,
        epsilon: float = 1e-12,
        **kwargs: Any,
    ) -> None:
        """Validate the configuration and store it.

        No weight is created here. ``radius``, ``angles`` and ``bias`` all need
        ``fan_in``, so they are created in ``build()``.

        :param units: Output dimensionality. Must be a positive ``int``.
        :type units: int
        :param activation: Activation applied after the bias.
        :type activation: Optional[Union[str, Dict[str, Any], Callable[..., Any]]]
        :param use_bias: Whether to add a bias vector.
        :type use_bias: bool
        :param kernel_initializer: Initializer for the seed kernel that is encoded
            into the initial radius and angles.
        :type kernel_initializer: Union[str, keras.initializers.Initializer]
        :param bias_initializer: Initializer for the bias.
        :type bias_initializer: Union[str, keras.initializers.Initializer]
        :param radius_regularizer: Regularizer on the per-unit radius.
        :type radius_regularizer: Union[str, keras.regularizers.Regularizer, None]
        :param angle_regularizer: Regularizer on the angle parameters.
        :type angle_regularizer: Union[str, keras.regularizers.Regularizer, None]
        :param bias_regularizer: Regularizer on the bias.
        :type bias_regularizer: Union[str, keras.regularizers.Regularizer, None]
        :param epsilon: Added to the slice norm before dividing. Must be strictly
            positive.
        :type epsilon: float
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises TypeError: If an argument has the wrong type.
        :raises ValueError: If ``units`` is below 1.
        :raises ValueError: If ``epsilon`` is not strictly positive.
        """
        super().__init__(**kwargs)
        self._validate_config(units, epsilon)

        self.units = int(units)
        self.activation = resolve_activation(require_keras_spec("activation", activation))
        self.use_bias = require_bool("use_bias", use_bias)
        self.kernel_initializer = keras.initializers.get(
            require_keras_spec("kernel_initializer", kernel_initializer))
        self.bias_initializer = keras.initializers.get(
            require_keras_spec("bias_initializer", bias_initializer))
        self.radius_regularizer = keras.regularizers.get(
            require_keras_spec("radius_regularizer", radius_regularizer))
        self.angle_regularizer = keras.regularizers.get(
            require_keras_spec("angle_regularizer", angle_regularizer))
        self.bias_regularizer = keras.regularizers.get(
            require_keras_spec("bias_regularizer", bias_regularizer))
        self.epsilon = float(epsilon)

        # Weight placeholders. All three are created in build(), which is the
        # first point at which fan_in is known.
        self.radius = None
        self.angles = None
        self.bias = None
        # Derived geometry, also set in build(). _padded_dim is
        # next_power_of_two(_fan_in) and fixes the angle count at _padded_dim - 1.
        self._fan_in: Optional[int] = None
        self._padded_dim: Optional[int] = None

        logger.debug(f"Initialized PolarWeightNorm(units={self.units})")

    def _validate_config(self, units: int, epsilon: float) -> None:
        """Reject an invalid ``units`` or ``epsilon`` at construction time.

        The ``units`` check is an integer-type test (a NumPy integer passes and is
        stored as ``int``), so a ``float`` is rejected even when it is whole and a
        ``bool`` is rejected outright, both with ``TypeError``.

        :param units: The candidate output width.
        :type units: int
        :param epsilon: The candidate epsilon.
        :type epsilon: float
        :return: ``None``. Reports failure by raising.
        :rtype: None
        :raises TypeError: If ``units`` is not an ``int`` or ``epsilon`` is not a
            real number.
        :raises ValueError: If ``units`` is below 1.
        :raises ValueError: If ``epsilon`` is not strictly positive.
        """
        require_int("units", units, minimum=1)
        require_positive("epsilon", epsilon)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create ``radius``, ``angles`` and the optional ``bias``.

        Draws a seed kernel from ``kernel_initializer`` in the variable dtype,
        splits it in ``statistics_dtype`` of that dtype into per-unit norms and unit
        directions, zero-pads the directions to ``_padded_dim`` when
        ``fan_in`` is not a power of two, and encodes them. The resulting radius
        and angle arrays become the initial values of the two trainable weights,
        which is what makes a fresh layer match a ``Dense`` built from the same
        initializer.

        This runs on the host with NumPy and is eager. See the class docstring's
        ``.. note::`` for what that rules out.

        :param input_shape: Shape of the input. Only the last entry, ``fan_in``, is
            read.
        :type input_shape: Tuple[Optional[int], ...]
        :return: ``None``.
        :rtype: None
        :raises ValueError: If the last dimension is ``None``.
        """
        if self.built:
            return

        fan_in = input_shape[-1]
        if fan_in is None:
            raise ValueError("The last dimension of the input must be defined.")
        fan_in = int(fan_in)
        d = _next_power_of_two(fan_in)
        self._fan_in = fan_in
        self._padded_dim = d

        # Sample a seed kernel and encode it into the initial (radius, angles), so
        # the layer starts equivalent to a Dense with the same kernel_initializer.
        # seed_kernel is (fan_in, units), matching Dense's kernel layout.
        # DECISION plan-2026-12-11T080448-328a5896/D-005: draw the seed in the
        # variable dtype, like Dense. Do NOT draw it in float32 and upcast: under a
        # float64 policy that is another random draw, and a fresh layer then misses
        # the Dense kernel by order one instead of float64 rounding
        # (TestPolarWeightNormInitMatchesDense). float32 and mixed_float16
        # seeds are bit-identical either way. The arithmetic runs in the statistics
        # dtype, so a pure float16 policy still encodes in float32.
        stat_dtype = statistics_dtype(self.variable_dtype)
        seed_kernel = keras.ops.convert_to_numpy(
            self.kernel_initializer((fan_in, self.units), dtype=self.variable_dtype)
        )
        # Transpose to (units, fan_in) so each ROW is one output unit's weight
        # vector, which is the layout polar_encode expects.
        cols = seed_kernel.T.astype(stat_dtype)
        # norms is (units,), one L2 norm per output unit.
        norms = np.linalg.norm(cols, axis=1)
        # A zero column would divide by zero, so substitute 1.0 for the division
        # only. radius0 below still records the true norm, which stays 0.0.
        safe = np.where(norms > 0.0, norms, 1.0)
        # dirs is (units, fan_in), each row a unit-norm direction.
        dirs = cols / safe[:, None]
        if d > fan_in:
            dirs = np.pad(dirs, ((0, 0), (0, d - fan_in)))
        # The encoded radius is discarded: dirs is already unit norm, so it is 1.
        _, angles0 = polar_encode(keras.ops.convert_to_tensor(dirs.astype(stat_dtype)), fan_in)
        # angles0 is (units, d-1), radius0 is (units,).
        angles0 = keras.ops.convert_to_numpy(angles0)
        radius0 = norms.astype(stat_dtype)

        self.radius = self.add_weight(
            name="radius",
            shape=(self.units,),
            initializer=lambda shape, dtype=None: keras.ops.convert_to_tensor(
                radius0, dtype=dtype or self.variable_dtype
            ),
            trainable=True,
            regularizer=self.radius_regularizer,
        )
        self.angles = self.add_weight(
            name="angles",
            shape=(self.units, d - 1),
            initializer=lambda shape, dtype=None: keras.ops.convert_to_tensor(
                angles0, dtype=dtype or self.variable_dtype
            ),
            trainable=True,
            regularizer=self.angle_regularizer,
        )
        if self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.units,),
                initializer=self.bias_initializer,
                trainable=True,
                regularizer=self.bias_regularizer,
            )

        logger.debug(
            f"Built PolarWeightNorm: fan_in={fan_in}, padded_dim={d}, "
            f"angles=(units={self.units}, {d - 1})"
        )
        super().build(input_shape)

    def _reconstruct_kernel(self, dtype: Optional[str] = None) -> keras.KerasTensor:
        """Rebuild the Cartesian kernel from ``radius`` and ``angles``.

        Decodes the angles at unit radius, slices the padding off, renormalizes
        the slice, then scales each row by its radius. Every column of the result
        has L2 norm ``|radius[j]|`` to rounding
        (``test_exact_norm_at_init``, ``test_exact_norm_after_optimizer_step``).

        Runs on every forward pass. There is no cached kernel.

        :param dtype: The dtype the whole rebuild runs in. ``call()`` passes
            ``statistics_dtype(inputs.dtype)``. ``None`` means
            ``statistics_dtype(self.variable_dtype)``, the same dtype under every
            standard policy.
        :type dtype: Optional[str]
        :return: The kernel, shaped ``(fan_in, units)``, in ``dtype``, ready for
            ``matmul``.
        :rtype: keras.KerasTensor
        """
        dtype = dtype or statistics_dtype(self.variable_dtype)
        angles = keras.ops.cast(self.angles, dtype)
        radius = keras.ops.cast(self.radius, dtype)
        ones = keras.ops.ones((self.units, 1), dtype=dtype)
        # Decoding at radius 1 gives (units, d) rows of unit norm whose padding
        # coordinates are exactly zero (forced nodes, owner item O9).
        full = polar_decode(ones, angles, self._fan_in)
        # Drop the zero padding: (units, fan_in). The slice keeps unit norm to
        # rounding, so the renormalization below has gain 1; it stays so the column
        # norm is |radius| to rounding and a fresh layer's output keeps its bits.
        sliced = full[:, : self._fan_in]
        norm = keras.ops.sqrt(keras.ops.sum(keras.ops.square(sliced), axis=-1, keepdims=True))
        # epsilon guards a row whose first fan_in components are all zero.
        unit = sliced / (norm + self.epsilon)
        # (units, fan_in), row L2 norm |radius[j]|.
        kernel_t = unit * radius[:, None]
        # Transpose to the Dense kernel layout (fan_in, units), so the rows above
        # become the columns whose norms the docstring quotes.
        return keras.ops.transpose(kernel_t)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        """Rebuild the kernel, then apply the dense transform.

        Casts the input to ``statistics_dtype(inputs.dtype)``, reconstructs the
        kernel in that dtype, matmuls, adds the bias when ``use_bias`` is ``True``,
        applies the activation and casts back to the input dtype. Measured under
        ``mixed_float16``: the input reaches
        ``call()`` as float16, so the output is float16 while the variables stay
        float32.

        The layer has no training-mode behaviour. ``training`` is accepted for
        interface compatibility and is not read.

        :param inputs: Input tensor shaped ``(batch, ..., fan_in)``.
        :type inputs: keras.KerasTensor
        :param training: Unused. Present for Keras call-signature compatibility.
        :type training: Optional[bool]
        :return: Output tensor shaped ``(batch, ..., units)``, in the input's
            dtype.
        :rtype: keras.KerasTensor
        """
        stat_dtype = statistics_dtype(inputs.dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)
        kernel = self._reconstruct_kernel(stat_dtype)
        outputs = keras.ops.matmul(x_stat, kernel)
        if self.use_bias:
            outputs = keras.ops.add(outputs, keras.ops.cast(self.bias, stat_dtype))
        # DECISION plan-2026-08-28T122601-61a91416/D-003: apply the activation
        # unconditionally, it is never None (call path: plan-2026-09-15T094955-31fbe3db/D-009).
        outputs = self.activation(outputs)
        return keras.ops.cast(outputs, inputs.dtype)

    def compute_output_shape(
        self,
        input_shape: Tuple[Optional[int], ...],
    ) -> Tuple[Optional[int], ...]:
        """Replace the last dimension with ``units``.

        Every leading dimension is passed through unchanged, so a ``(None, 6, 7)``
        input with ``units=4`` gives ``(None, 6, 4)``.

        :param input_shape: Shape of the input.
        :type input_shape: Tuple[Optional[int], ...]
        :return: The output shape.
        :rtype: Tuple[Optional[int], ...]
        """
        output_shape = list(input_shape)
        output_shape[-1] = self.units
        return tuple(output_shape)

    def get_config(self) -> Dict[str, Any]:
        """Return the constructor arguments needed to rebuild this layer.

        Serializes the activation, both initializers and all three regularizers.
        ``_fan_in`` and ``_padded_dim`` are NOT stored: they are derived from the
        input shape in ``build()``, so a reloaded layer recomputes them. Measured:
        a saved and reloaded model reproduces the original output exactly, max
        absolute difference ``0.0``.

        :return: The config dict, including the base ``keras.layers.Layer`` keys.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "units": self.units,
            "activation": serialize_activation(self.activation),
            "use_bias": self.use_bias,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
            "radius_regularizer": keras.regularizers.serialize(self.radius_regularizer),
            "angle_regularizer": keras.regularizers.serialize(self.angle_regularizer),
            "bias_regularizer": keras.regularizers.serialize(self.bias_regularizer),
            "epsilon": self.epsilon,
        })
        return config


# ---------------------------------------------------------------------
