r"""
Geodesic normalization (:class:`GeoNorm`) for hyperspherical residual updates.

In a standard Post-Norm transformer sublayer, ``Norm(x + alpha * s)`` acts as a
projected-gradient step: the residual addition ``x + alpha * s`` leaves the
hypersphere, and normalization projects back onto it, distorting the step
direction and introducing kinks in the hidden-state trajectory. :class:`GeoNorm`
replaces both the residual addition and the normalization with a single geodesic
step along the great circle of radius ``||x||`` in the tangent direction of
``s``::

    v     = s - ((x . s) / ||x||^2) * x                 # tangent projection
    theta = alpha_k * min(||v|| / ||x||, clamp)         # rotation angle
    out   = cos(theta) * x + ||x|| * sin(theta) * v / ||v||

Norms are computed per token along the last axis. By construction, ``out`` lies
on the same sphere as ``x`` (``||out|| == ||x||``) when ``||x||`` and ``||v||``
exceed ``epsilon``, and the layer owns no trainable weights. A token with
``||x|| <= epsilon`` (an exact zero included) is returned unchanged.

Transformer Block Usage
-----------------------
Inside block ``k`` (0-based ``layer_idx``), both the attention and FFN sublayers
replace ``Norm(x + sublayer(x))`` with::

    x = geo_norm([x, attention(x)], layer_idx=k)
    x = geo_norm([x, ffn(x)], layer_idx=k)

``k`` can instead be fixed at construction, ``GeoNorm(layer_idx=k)``; a call
argument overrides it. A layer given neither logs one warning and steps at ``k = 0``.
The output carries the Keras mask of ``x``: the step is per token, so a padded
position never reaches a real one.

Unlike LayerNorm or RMSNorm, ``GeoNorm`` neither centers features across the
hidden dimension nor rescales ``||x||`` to ``sqrt(d)`` or ``1``. Whatever L2
norm each token has upon entering the first block is preserved across depth, so
input embeddings (or an initial stem norm) set the operating sphere radius.

Step-Size Decay and Clamping
----------------------------
The effective step scale ``alpha_k = alpha * decay(k)`` decays with block depth
``k`` (shared by both sublayers of block ``k``; ``k = 0``, with a warning, if never given)::

    harmonic   1 / (k + 1)          (paper default / best)
    sqrt       1 / sqrt(k + 1)
    linear     (T - k) / T          (requires T = total_layers; expects 0 <= k < T)

The angular ``clamp`` (default ``pi / 4``, the paper's best) caps the raw ratio
``||v|| / ||x||`` *before* multiplying by ``alpha_k``. Under ``harmonic`` decay,
the maximum rotation at block ``k`` is therefore ``alpha * clamp / (k + 1)``.
Setting ``clamp=None`` disables clamping.

**With** ``clamp=None`` **the step wraps around the sphere.** Nothing then bounds
``theta``, and ``out`` is periodic in it with period ``2 * pi``. At ``theta = pi / 2``
the output points along ``s``'s tangent direction; past that a LARGER update moves
the output back AWAY from ``s``; ``theta = pi`` maps ``x`` to ``-x``,
``theta = 3 * pi / 2`` points against ``s``, and ``theta = 2 * pi`` returns ``x``
unchanged. The norm is preserved throughout, so nothing in the output's
magnitude reveals the wrap. Keep a clamp unless the update's size relative to
``||x||`` is bounded some other way.

A SECOND clamp is applied after the decay, and only under the ``linear`` and
``sqrt`` schedules, because that is where the paper's Appendix D listing applies
one. Its harmonic branch computes the same clamp and then discards it, so
``harmonic`` is single-clamped. The second clamp cannot bind while ``alpha <= 1``:
``decay(k) <= 1`` for all three schedules and the pre-decay clamp already caps
the ratio, so ``alpha * decay * min(ratio, clamp) <= clamp``. It exists to bound
the rotation when ``alpha_k > 1``, where the step would otherwise wrap around the
sphere and lose the direction of ``s`` entirely.

Factory Exclusion & Paper Notes
-------------------------------
Because ``call([x, s], layer_idx)`` takes two tensors instead of one,
:class:`GeoNorm` is not registered in
:func:`~dl_techniques.layers.norms.factory.create_normalization_layer` (alongside
:class:`PolarWeightNorm`, which also breaks the single-tensor norm contract).

Equations (3) and (5) as published carry NO clamp at all. The clamp appears only
in Appendix C's table and in the Appendix D listing, which does not run as
printed: its ``clamp`` argument is unused, its harmonic branch assigns to
``theta_attn`` so no decay ever applies, its default method name is misspelled,
and it creates integer ``scale``/``bias`` parameters despite the text stating
that GeoNorm adds no trainable parameters. This layer follows the equations for
the update and the listing for the two clamps described above.

References:
    - Zheng et al., 2026. *GeoNorm: Unify Pre-Norm and Post-Norm with Geodesic
      Optimization*. https://arxiv.org/abs/2601.22095
"""

import math
import numbers
import keras
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.dtype_policy import stability_floor, statistics_dtype
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import (
    require_bool, require_choice, require_int, require_positive,
)

# ---------------------------------------------------------------------

#: The step-decay schedules the paper defines.
GEO_NORM_SCHEDULES = ("harmonic", "sqrt", "linear")

#: The paper's best clamp on the rotation angle (Appendix C: pi/2, pi/4, pi/8).
GEO_NORM_DEFAULT_CLAMP = math.pi / 4

# ---------------------------------------------------------------------


def _python_layer_idx(layer_idx: Any) -> Any:
    """Turn a NumPy integer ``layer_idx`` into a Python int before Keras sees it.

    A NumPy scalar or 0-d array of an integer dtype becomes ``int``, so
    :meth:`GeoNorm._validate_layer_idx` range-checks it. A NumPy float or bool,
    scalar or 0-d, is refused. Anything else is returned unchanged.

    :param layer_idx: The index a caller passed to ``GeoNorm.__call__``.
    :type layer_idx: Any
    :return: ``int(layer_idx)`` for a NumPy integer, else ``layer_idx``.
    :rtype: Any
    :raises TypeError: If it is a NumPy float or bool.
    """
    if not isinstance(layer_idx, (np.generic, np.ndarray)) or np.ndim(layer_idx) != 0:
        return layer_idx
    if np.issubdtype(layer_idx.dtype, np.integer):
        return int(layer_idx)
    raise TypeError(
        f"layer_idx must be an int or a tensor, got "
        f"{type(layer_idx).__name__} of dtype {layer_idx.dtype}: {layer_idx!r}"
    )


@register_dl_technique("dl_techniques.layers.norms.geo_norm")
class GeoNorm(keras.layers.Layer):
    """Geodesic update of a hidden state along a sublayer output, on the sphere.

    Replaces the Post-Norm step ``Norm(x + sublayer(x))``. ``call`` takes the
    state ``x`` and the sublayer output ``s`` as a two-element list and returns the
    state after one geodesic step. The layer owns no weights.

    :param schedule: Layer-wise step decay, one of ``'harmonic'``, ``'sqrt'``,
        ``'linear'``. Defaults to ``'harmonic'``.
    :type schedule: str
    :param alpha: Base step size ``alpha``, positive. ``alpha_k = alpha *
        decay(k)``. Defaults to 1.0.
    :type alpha: float
    :param clamp: Upper bound on the raw angle ``||v|| / ||x||`` in radians, applied
        before the decay, or ``None`` to disable it, which lets a large update wrap
        around the sphere (see the module docstring). Defaults to ``pi / 4``.
    :type clamp: Optional[float]
    :param total_layers: ``T``, the number of blocks. Required for
        ``schedule='linear'``, ignored otherwise.
    :type total_layers: Optional[int]
    :param epsilon: Floor on the radius ``||x||`` and on the tangent norm
        ``||v||``, applied as ``maximum(sum_of_squares, epsilon**2)``. Defaults to
        1e-6, the paper's Appendix D floor on the radius (``clamp(R, min=1e-6)``). The
        same listing floors the tangent norm at 1e-8; this layer floors both at
        ``epsilon``, which changes the result only for a step with
        ``||v|| < epsilon``. Below the floor the step reduces to ``x + alpha_k * v``,
        which is correct to first order.
    :type epsilon: float
    :param reorthogonalize: Run a second Gram-Schmidt pass on the tangent
        projection. One pass leaves a radial residue in float32 when ``s`` is
        nearly parallel to ``x``, which breaks ``||out|| == ||x||``. Defaults to
        ``False``, which keeps the float32 output bit-identical to the
        single-pass layer.
    :type reorthogonalize: bool
    :param layer_idx: 0-based block index ``k`` used when :meth:`call` gets none;
        serialized. ``None`` (the default) and no call argument logs one warning per
        layer and steps at ``k = 0``, the largest step. Range-checked like the call
        argument.
    :type layer_idx: Optional[int]
    :param kwargs: Additional keyword arguments for the ``Layer`` base class.
    :type kwargs: Any

    :raises ValueError: If ``schedule`` is unknown, ``alpha``, ``epsilon`` or
        ``clamp`` (when not ``None``) is not positive or not finite,
        ``total_layers`` is below 1, ``schedule='linear'`` has no
        ``total_layers``, or ``layer_idx`` is negative or, under ``linear``, at
        least ``total_layers``.
    :raises TypeError: If ``schedule`` is not a str, ``alpha``, ``epsilon`` or
        ``clamp`` is not a real number (a bool or a 0-d array included),
        ``total_layers`` or ``layer_idx`` is not an int, ``reorthogonalize`` is not a
        bool, or if a call's ``layer_idx`` is a bool, a float (Python or NumPy), or
        any other non-tensor that is not an integer.

    Input shape:
        A list ``[x, s]`` of two tensors of identical shape ``(..., features)``.

    Output shape:
        The shape of ``x``, with the norm of ``x`` along the last axis. The output
        mask is the mask of ``x`` (Keras passes ``[mask_x, mask_s]``); a mask on
        ``s`` alone is not propagated.

    Example:
        >>> geo = GeoNorm()
        >>> x = keras.random.normal((2, 16, 64))
        >>> s = keras.random.normal((2, 16, 64))
        >>> y = geo([x, s], layer_idx=3)      # ||y|| == ||x|| per token

    Note:
        A stack must give each block its own depth, at construction or per call,
        or every block runs at ``k = 0``, the largest step, and each layer logs one
        warning. A static int, or a NumPy integer scalar or 0-d array, is range-checked:
        negative indices and, under ``linear``,
        indices at or beyond ``total_layers`` raise ``ValueError``. A tensor index
        cannot be checked at trace time; its decay is clamped at zero so it can
        never reverse the rotation.

    Note:
        The clamp is silent. Once ``||v|| / ||x||`` exceeds ``clamp``, theta is
        constant and the magnitude of ``s`` receives no gradient. With
        ``x, s ~ N(0, I)`` every token saturates at d=768. Call :meth:`step_stats`
        to see how often a block is pinned there.
    """

    def __init__(
        self,
        schedule: str = "harmonic",
        alpha: float = 1.0,
        clamp: Optional[float] = GEO_NORM_DEFAULT_CLAMP,
        total_layers: Optional[int] = None,
        epsilon: float = 1e-6,
        reorthogonalize: bool = False,
        layer_idx: Optional[int] = None,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        # The package checkers (owner items O7, #16): a wrong type is a TypeError, a
        # wrong value a ValueError. They return Python floats, ints and bools, so a
        # NumPy scalar argument survives json.dumps(get_config()). None is a
        # documented value of clamp and total_layers, so it skips the check.
        self.schedule = require_choice("schedule", schedule, GEO_NORM_SCHEDULES)
        self.alpha = require_positive("alpha", alpha)
        self.clamp = None if clamp is None else require_positive("clamp", clamp)
        self.total_layers = (
            None if total_layers is None
            else require_int("total_layers", total_layers, minimum=1)
        )
        self.epsilon = require_positive("epsilon", epsilon)
        self.reorthogonalize = require_bool("reorthogonalize", reorthogonalize)
        if schedule == "linear" and total_layers is None:
            raise ValueError("schedule='linear' needs total_layers: its decay is (T - k) / T")
        self.layer_idx = (
            None if layer_idx is None else require_int("layer_idx", layer_idx, minimum=0)
        )
        if self.layer_idx is not None:
            self._validate_layer_idx(self.layer_idx)
        self._warned_no_layer_idx = False
        # Per token, so the mask of x stays valid on the output (owner item O4).
        self.supports_masking = True

        if self.clamp is not None and self.alpha * self.clamp > math.pi / 2:
            logger.warning(
                "GeoNorm: alpha * clamp = %.4f exceeds pi/2, so a saturated token "
                "rotates past the hemisphere and the direction of s is lost. Lower "
                "alpha or clamp, or read step_stats() to see how often the clamp "
                "binds.",
                self.alpha * self.clamp,
            )

        logger.debug(
            "GeoNorm: schedule=%s, alpha=%s, clamp=%s, total_layers=%s, epsilon=%s, "
            "reorthogonalize=%s, layer_idx=%s",
            schedule, alpha, clamp, total_layers, epsilon, reorthogonalize, layer_idx,
        )

    # DECISION plan-2026-12-11T080448-328a5896/D-008
    # Keras turns a NumPy call argument into a tensor inside Layer.__call__, so by
    # the time call() runs, np.int64(-1) looks like a tensor index: the range check
    # skipped it and the harmonic decay returned NaN. This override converts it
    # first. Do NOT move the conversion into call(): it cannot tell a NumPy index
    # from a tensor there. Do NOT drop the override for a docstring note unless the
    # functional/.keras tests in test_geo_norm.py::TestNumpyArguments break.
    #
    # DECISION plan-2026-12-11T133644-321957aa/D-024: the no-layer_idx warning is
    # emitted from HERE, not from call() or a helper call() reaches. call() runs once
    # per trace, and the repo guard test_package_api_contract.py::TestCallClosureIsPure
    # forbids a logger call anywhere in its closure (step 9 put it in
    # _resolve_layer_idx and that guard went red). Do NOT move it back into
    # _resolve_layer_idx or call(), and do NOT waive the guard.
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Normalize a NumPy ``layer_idx`` (keyword or positional), then call Keras.

        :param args: ``inputs`` and optionally ``layer_idx``, as for :meth:`call`.
        :type args: Any
        :param kwargs: Keyword arguments for :meth:`call`.
        :type kwargs: Any
        :return: The layer output.
        :rtype: Any
        :raises TypeError: If ``layer_idx`` is a NumPy float or bool.
        """
        if "layer_idx" in kwargs:
            kwargs["layer_idx"] = _python_layer_idx(kwargs["layer_idx"])
        elif len(args) == 2:
            # Keras refuses a non-tensor POSITIONAL argument, so a converted index
            # travels as a keyword.
            kwargs["layer_idx"] = _python_layer_idx(args[1])
            args = args[:1]
        self._warn_if_no_layer_idx(kwargs.get("layer_idx"))
        return super().__call__(*args, **kwargs)

    def build(self, input_shape: List[Tuple[Optional[int], ...]]) -> None:
        """Check that state and sublayer output agree. The layer has no weights.

        :param input_shape: ``[x_shape, s_shape]``.
        :type input_shape: List[Tuple[Optional[int], ...]]
        :raises ValueError: If it is not two shapes of equal rank and compatible
            static dimensions.
        """
        if not isinstance(input_shape, (list, tuple)) or len(input_shape) != 2:
            raise ValueError(
                f"GeoNorm takes [x, sublayer_output], got input_shape={input_shape}"
            )
        x_shape, s_shape = (tuple(shape) for shape in input_shape)
        if len(x_shape) != len(s_shape) or any(
            a is not None and b is not None and a != b for a, b in zip(x_shape, s_shape)
        ):
            raise ValueError(
                f"state and sublayer output must have the same shape, got {x_shape} and {s_shape}"
            )

        super().build(input_shape)

    def decay(self, layer_idx: Union[int, keras.KerasTensor], dtype: str) -> keras.KerasTensor:
        """Step decay ``decay(k)`` for a 0-based block index ``k``.

        A static Python int is range-checked by :meth:`call` before it reaches
        here. A TENSOR index cannot be range-checked at trace time, so its decay
        is clamped at zero: a negative decay would reverse the rotation, which is
        never what a caller means.

        :param layer_idx: 0-based index of the transformer block.
        :type layer_idx: Union[int, keras.KerasTensor]
        :param dtype: dtype of the returned scalar.
        :type dtype: str
        :return: ``1/(k+1)``, ``1/sqrt(k+1)`` or ``(T-k)/T``.
        :rtype: keras.KerasTensor
        """
        k = keras.ops.cast(layer_idx, dtype)
        if self.schedule == "harmonic":
            value = 1.0 / (k + 1.0)
        elif self.schedule == "sqrt":
            value = 1.0 / keras.ops.sqrt(k + 1.0)
        else:
            total = float(self.total_layers)
            value = (total - k) / total
        if not isinstance(layer_idx, numbers.Integral):
            value = keras.ops.maximum(value, 0.0)
        return value

    def call(
        self,
        inputs: List[keras.KerasTensor],
        layer_idx: Optional[int] = None,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        """Take one geodesic step from ``x`` along the tangent part of ``s``.

        A token with ``||x|| <= epsilon`` is returned unchanged.

        :param inputs: ``[x, s]``, the state and the sublayer output.
        :type inputs: List[keras.KerasTensor]
        :param layer_idx: 0-based index of the transformer block, selecting the
            step decay. ``None`` uses the constructor's ``layer_idx`` (see
            :meth:`_resolve_layer_idx`).
        :type layer_idx: Optional[int]
        :param training: Unused; the layer behaves identically in both modes.
        :type training: Optional[bool]
        :return: The updated state, same shape and dtype as ``x``.
        :rtype: keras.KerasTensor
        """
        x, update = inputs
        # Static contract, re-asserted: build() sees only the first shapes to arrive.
        if len(x.shape) != len(update.shape) or any(
            a is not None and b is not None and a != b for a, b in zip(x.shape, update.shape)
        ):
            raise ValueError(
                f"state and sublayer output must have the same shape, got {tuple(x.shape)} and {tuple(update.shape)}"
            )

        layer_idx = self._resolve_layer_idx(layer_idx)
        self._validate_layer_idx(layer_idx)
        out_dtype = x.dtype
        terms = self._terms(x, update, layer_idx)

        output = (
            keras.ops.cos(terms["theta"]) * terms["x"]
            + terms["radius"] * keras.ops.sin(terms["theta"]) * (terms["tangent"] / terms["tangent_norm"])
        )
        # Owner item #15: below the floor there is no sphere to step on, and the
        # floored radius would lift an exact zero to norm ~epsilon. Return the token
        # as it came. The floors above still run, so both branches have finite
        # gradients: the identity for x and zero for s at such a token.
        output = keras.ops.where(terms["live"], output, terms["x"])
        return keras.ops.cast(output, out_dtype)

    def _resolve_layer_idx(self, layer_idx: Any) -> Any:
        """Return the call's index, else the constructor's, else 0.

        Pure: it never logs, because :meth:`call` reaches it and a ``call`` closure
        runs at trace time. The warning for the last case is
        :meth:`_warn_if_no_layer_idx`, emitted by ``__call__`` and :meth:`step_stats`.

        :param layer_idx: The index passed to :meth:`call` or :meth:`step_stats`.
        :type layer_idx: Any
        :return: The index to step at.
        :rtype: Any
        """
        if layer_idx is not None:
            return layer_idx
        if self.layer_idx is not None:
            return self.layer_idx
        return 0

    def _warn_if_no_layer_idx(self, layer_idx: Any) -> None:
        """Log one warning per layer when neither the constructor nor the call gave an index.

        Called only from ``__call__`` and :meth:`step_stats`, never from :meth:`call`
        or a helper it reaches (see the D-024 anchor above ``__call__``). The first
        unindexed use sets ``_warned_no_layer_idx``; an index given at construction
        or in the call, a tensor included, never warns.

        :param layer_idx: The call's ``layer_idx`` argument, ``None`` if omitted.
        :type layer_idx: Any
        """
        if layer_idx is not None or self.layer_idx is not None or self._warned_no_layer_idx:
            return
        # DECISION plan-2026-12-11T133644-321957aa/D-012: warn, do NOT raise. A raise
        # breaks every functional archive and test whose node omitted the index.
        self._warned_no_layer_idx = True
        logger.warning(
            "GeoNorm '%s': no layer_idx at construction or call; every call steps "
            "at k=0, the largest step. Pass the block depth.", self.name,
        )

    def _validate_layer_idx(self, layer_idx: Any) -> None:
        """Range-check a static index; a tensor index is documented, not checked.

        Measured before this guard: ``harmonic`` at ``k=-1`` divided by zero and
        returned NaN, ``linear`` at ``k=T`` was a silent identity, and ``k>T``
        reversed the rotation. ``2.5`` and ``True`` were accepted.

        :param layer_idx: The index passed to :meth:`call`.
        :type layer_idx: Any

        :raises TypeError: If ``layer_idx`` is a bool, a float, or any other
            non-integer that is not a tensor.
        :raises ValueError: If it is negative, or at least ``total_layers`` under
            the ``linear`` schedule.
        """
        if isinstance(layer_idx, bool):
            raise TypeError(f"layer_idx must be an int or a tensor, got {layer_idx!r}")
        if isinstance(layer_idx, numbers.Integral):
            k = int(layer_idx)
            if k < 0:
                raise ValueError(f"layer_idx must be >= 0, got {k}")
            if self.schedule == "linear" and k >= self.total_layers:
                raise ValueError(
                    f"layer_idx must be < total_layers={self.total_layers} under the "
                    f"linear schedule, got {k}"
                )
            return
        if not keras.ops.is_tensor(layer_idx):
            raise TypeError(
                f"layer_idx must be an int or a tensor, got "
                f"{type(layer_idx).__name__}: {layer_idx!r}"
            )

    def _terms(self, x: keras.KerasTensor, update: keras.KerasTensor, layer_idx: Any) -> Dict[str, Any]:
        """Compute the per-token terms of one geodesic step.

        Shared by :meth:`call` and :meth:`step_stats` so the diagnostic can never
        drift from the forward pass.

        :param x: The state.
        :type x: keras.KerasTensor
        :param update: The sublayer output.
        :type update: keras.KerasTensor
        :param layer_idx: 0-based block index, already validated.
        :type layer_idx: Any

        :return: ``x`` (in the statistics dtype), ``live`` (``||x||^2`` above the
            floor), ``radius``, ``tangent``, ``tangent_norm``, ``ratio`` (after the
            pre-decay clamp), ``raw_ratio`` (before it) and ``theta``.
        :rtype: Dict[str, Any]
        """
        stat_dtype = statistics_dtype(x.dtype)
        x = keras.ops.cast(x, stat_dtype)
        update = keras.ops.cast(update, stat_dtype)

        # Floors act on the sum of squares: the gradient of sqrt at an exact zero is
        # not finite, and maximum() routes it to the constant floor instead.
        floor_sq = stability_floor(stat_dtype, self.epsilon ** 2)
        sum_sq = keras.ops.sum(x * x, axis=-1, keepdims=True)
        radius_sq = keras.ops.maximum(sum_sq, floor_sq)
        radius = keras.ops.sqrt(radius_sq)

        # Tangent projection: remove the component of s along x.
        along = keras.ops.sum(x * update, axis=-1, keepdims=True) / radius_sq
        tangent = update - along * x
        if self.reorthogonalize:
            # A second Gram-Schmidt pass. One pass leaves a radial residue in float32
            # when s is nearly parallel to x, growing with the parallel share; the
            # second pass brings the norm error back to rounding level
            # (test_geo_norm.py::TestReorthogonalization).
            along_again = keras.ops.sum(x * tangent, axis=-1, keepdims=True) / radius_sq
            tangent = tangent - along_again * x
        tangent_norm = keras.ops.sqrt(keras.ops.maximum(
            keras.ops.sum(tangent * tangent, axis=-1, keepdims=True), floor_sq
        ))

        raw_ratio = tangent_norm / radius
        ratio = raw_ratio
        if self.clamp is not None:
            ratio = keras.ops.minimum(ratio, self.clamp)

        theta = self.alpha * self.decay(layer_idx, stat_dtype) * ratio

        # The paper's Appendix D listing clamps a SECOND time, after the decay, in
        # its linear and sqrt branches; its harmonic branch computes that clamp and
        # then throws the result away. Adopting it here bounds the rotation when
        # alpha_k > 1. It cannot bind while alpha <= 1, because decay <= 1 and the
        # pre-decay clamp already caps the ratio.
        if self.clamp is not None and self.schedule in ("linear", "sqrt"):
            theta = keras.ops.minimum(theta, self.clamp)

        return {
            "x": x,
            "live": keras.ops.greater(sum_sq, floor_sq),
            "radius": radius,
            "tangent": tangent,
            "tangent_norm": tangent_norm,
            "ratio": ratio,
            "raw_ratio": raw_ratio,
            "theta": theta,
        }

    def step_stats(
        self, inputs: List[keras.KerasTensor], layer_idx: Optional[int] = None
    ) -> Dict[str, keras.KerasTensor]:
        """Per-token diagnostics for one step. Never called by ``call()``.

        The clamp is silent by design: once ``||v|| / ||x||`` exceeds ``clamp``,
        theta is constant and the MAGNITUDE of ``s`` receives no gradient. With
        ``x, s ~ N(0, I)`` most tokens saturate at d=64, and the share grows with d.
        Use this method to see whether a block is pinned there.

        :param inputs: ``[x, s]``, the state and the sublayer output.
        :type inputs: List[keras.KerasTensor]
        :param layer_idx: 0-based index of the transformer block; ``None`` resolves
            as in :meth:`call`.
        :type layer_idx: Optional[int]

        :return: ``theta`` (the rotation angle), ``ratio`` (the raw
            ``||v|| / ||x||``) and ``saturated`` (``True`` where the clamp bound).
        :rtype: Dict[str, keras.KerasTensor]
        """
        x, update = inputs
        self._warn_if_no_layer_idx(layer_idx)
        layer_idx = self._resolve_layer_idx(layer_idx)
        self._validate_layer_idx(layer_idx)
        terms = self._terms(x, update, layer_idx)
        saturated = (
            keras.ops.less(terms["ratio"], terms["raw_ratio"])
            if self.clamp is not None
            else keras.ops.zeros_like(terms["raw_ratio"], dtype="bool")
        )
        return {"theta": terms["theta"], "ratio": terms["raw_ratio"], "saturated": saturated}

    def compute_mask(self, inputs: List[Any], mask: Optional[Any] = None) -> Optional[Any]:
        """Return the mask of ``x``; Keras passes ``[mask_x, mask_s]``.

        :param inputs: ``[x, s]``.
        :type inputs: List[Any]
        :param mask: ``None`` or the list of the two input masks.
        :type mask: Optional[Any]
        :return: The mask of ``x``, or ``None``.
        :rtype: Optional[Any]
        """
        if isinstance(mask, (list, tuple)):
            return mask[0]
        return mask

    def compute_output_shape(
        self, input_shape: List[Tuple[Optional[int], ...]]
    ) -> Tuple[Optional[int], ...]:
        """Return the shape of ``x``.

        :param input_shape: ``[x_shape, s_shape]``.
        :type input_shape: List[Tuple[Optional[int], ...]]
        :return: ``x_shape``.
        :rtype: Tuple[Optional[int], ...]
        """
        return tuple(input_shape[0])

    def get_config(self) -> Dict[str, Any]:
        """Return the configuration, covering every constructor argument.

        :return: Configuration dictionary.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "schedule": self.schedule,
            "alpha": self.alpha,
            "clamp": self.clamp,
            "total_layers": self.total_layers,
            "epsilon": self.epsilon,
            "reorthogonalize": self.reorthogonalize,
            "layer_idx": self.layer_idx,
        })
        return config

# ---------------------------------------------------------------------
