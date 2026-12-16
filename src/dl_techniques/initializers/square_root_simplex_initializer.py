"""Initial square-root simplex coordinates that start at a softmax distribution.

Provides :class:`SquareRootSimplexInitializer`. A categorical weight that is
normally stored as logits ``z`` starts at ``softmax(z)``. The same weight stored
as square-root coordinates ``u`` is read as ``u**2 / sum(u**2)``
(:mod:`dl_techniques.layers.activations.square_root_simplex`), so it starts at
the same distribution with::

    u = radius * sqrt(softmax(z))      (over the last axis, kept entries only)

and has L2 norm ``radius`` in every row, the sphere that
:class:`~dl_techniques.constraints.sphere_constraint.SphereConstraint` keeps it on.
"""

import keras
import numpy as np
from typing import Any, Dict, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import dtype_name, require_finite
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.initializers.square_root_simplex_initializer")
class SquareRootSimplexInitializer(keras.initializers.Initializer):
    """Return ``radius * sqrt(softmax(logits_initializer(shape)))`` over the last axis.

    **Construction:**

    .. code-block:: text

        requested shape [..., K]
                  ▼
        ┌──────────────────────────┐
        │ z = logits_initializer   │  drawn at the requested dtype, as the
        └────────────┬─────────────┘  logits of the softmax weight would be
                     ▼  [..., K]
        ┌──────────────────────────┐
        │ e = exp((z - max z) / 2) │  float64; max over the kept entries,
        └────────────┬─────────────┘  e = 0 where keep is False
                     ▼  [..., K]
        ┌──────────────────────────┐
        │ u = radius * e / ||e||   │  u**2 / sum(u**2) == softmax(z)
        └────────────┬─────────────┘
                     ▼
        u [..., K]  in the requested dtype, row norm radius

    The square root is taken on the exponent (``exp(z / 2)``), so a small
    probability is not first formed and lost. A kept entry whose coordinate
    still underflows in the requested dtype (in float32, a probability below
    about 1e-90) comes back as exactly 0, and a zero coordinate has a zero
    gradient: it cannot be trained back.

    Independence follows the inner initializer: ``get_config`` holds its
    serialized spec, so ``clone_initializer`` rebuilds it and an unseeded random
    inner initializer draws anew, while a seeded or deterministic one replays.

    :param logits_initializer: Initializer of the logits whose softmax is the
        starting distribution: a name, a serialized dict or an
        ``Initializer`` instance. Defaults to ``"zeros"``, which starts uniform
        over the kept entries.
    :type logits_initializer: str or dict or keras.initializers.Initializer
    :param radius: L2 norm of every row of the result. Finite and positive; use
        the radius of the weight's ``SphereConstraint``. Defaults to 2.0.
    :type radius: float
    :param keep: Booleans broadcastable to the weight shape, ``True`` for an
        entry that takes part. A ``False`` entry starts at exactly 0. Every row
        (last axis) needs at least one ``True``. ``None`` keeps every entry.
    :type keep: numpy.ndarray or nested sequence of bool or None

    :raises ValueError: If ``logits_initializer`` is not an initializer, if
        ``radius`` is not a finite positive real number, if ``keep`` is not a
        boolean array of rank 1 or higher or has a row with no ``True``, and from
        ``__call__`` if the shape is a scalar or ``keep`` does not broadcast to it.

    Example::

        self.coordinates = self.add_weight(
            shape=(num_states, num_states),
            initializer=SquareRootSimplexInitializer(
                keras.initializers.Identity(gain=2.0), keep=allowed
            ),
            constraint=SphereConstraint(),
            autocast=False,
        )
    """

    def __init__(
            self,
            logits_initializer: Union[str, Dict[str, Any], keras.initializers.Initializer] = "zeros",
            radius: float = 2.0,
            keep: Optional[Union[np.ndarray, Sequence[Any]]] = None,
    ) -> None:
        """Resolve the inner initializer and validate ``radius`` and ``keep``.

        :param logits_initializer: Initializer of the logits.
        :type logits_initializer: str or dict or keras.initializers.Initializer
        :param radius: L2 norm of every row of the result.
        :type radius: float
        :param keep: Booleans broadcastable to the weight shape, or ``None``.
        :type keep: numpy.ndarray or nested sequence of bool or None
        :raises ValueError: See the class docstring.
        """
        self.logits_initializer = keras.initializers.get(logits_initializer)
        if not isinstance(self.logits_initializer, keras.initializers.Initializer):
            raise ValueError(
                "logits_initializer must be an initializer name, a serialized initializer "
                f"or a keras Initializer instance, got {logits_initializer!r}"
            )
        self.radius = require_finite("radius", radius, positive=True)

        self.keep = None
        if keep is not None:
            mask = np.asarray(keep)
            if mask.dtype != np.bool_ or mask.ndim == 0:
                raise ValueError(
                    "keep must be an array or nested sequence of booleans of rank 1 or "
                    f"higher, got dtype {mask.dtype} and shape {mask.shape}"
                )
            empty = np.argwhere(~np.atleast_1d(mask.any(axis=-1)))
            if len(empty):
                row = tuple(int(i) for i in empty[0]) if mask.ndim > 1 else ()
                raise ValueError(
                    f"keep has a row with no kept entry (row {row} of shape {mask.shape}): "
                    "a row of zero coordinates encodes no distribution and cannot be trained"
                )
            # Nested Python bools: what `get_config` writes, and a copy the caller cannot edit.
            self.keep = mask.tolist()

    def __call__(self, shape: Tuple[int, ...], dtype: Optional[Any] = None) -> Any:
        """Return the initial coordinates.

        :param shape: Weight shape, rank 1 or higher; the last axis is one row.
        :type shape: Tuple[int, ...]
        :param dtype: Data type of the result. ``None`` means ``keras.config.floatx()``.
        :type dtype: Optional[Any]
        :return: Coordinates of shape ``shape``.
        :rtype: Any
        :raises ValueError: If ``shape`` is a scalar shape or ``keep`` does not
            broadcast to it.
        """
        shape = tuple(shape)
        if not shape:
            raise ValueError(
                "SquareRootSimplexInitializer needs a shape of rank 1 or higher, got ()"
            )
        dtype = keras.config.floatx() if dtype is None else dtype_name(dtype)
        mask = None
        if self.keep is not None:
            given = np.asarray(self.keep)
            try:
                mask = np.broadcast_to(given, shape)
            except ValueError as error:
                raise ValueError(
                    f"keep of shape {given.shape} does not broadcast to the weight shape {shape}"
                ) from error

        z = keras.ops.cast(self.logits_initializer(shape, dtype=dtype), "float64")
        if mask is None:
            peak = keras.ops.max(z, axis=-1, keepdims=True)
            half = keras.ops.exp(0.5 * (z - peak))
        else:
            kept = keras.ops.convert_to_tensor(mask)
            # A dropped entry is replaced by its row's minimum, so the max is over kept entries.
            peak = keras.ops.max(
                keras.ops.where(kept, z, keras.ops.min(z, axis=-1, keepdims=True)),
                axis=-1,
                keepdims=True,
            )
            zeros = keras.ops.zeros_like(z)
            half = keras.ops.where(
                kept, keras.ops.exp(0.5 * keras.ops.where(kept, z - peak, zeros)), zeros
            )
        norm = keras.ops.sqrt(keras.ops.sum(half * half, axis=-1, keepdims=True))
        return keras.ops.cast(self.radius * half / norm, dtype)

    def get_config(self) -> Dict[str, Any]:
        """Return the constructor arguments for serialization.

        The inner initializer is written as its serialized spec, never as the
        live instance: ``clone_initializer`` rebuilds through
        ``from_config(get_config())``, and a live instance would be shared by the
        clone and replay the same draw.

        :return: A dict holding ``logits_initializer``, ``radius`` and ``keep``.
        :rtype: Dict[str, Any]
        """
        return {
            "logits_initializer": keras.initializers.serialize(self.logits_initializer),
            "radius": self.radius,
            "keep": self.keep,
        }

# ---------------------------------------------------------------------
