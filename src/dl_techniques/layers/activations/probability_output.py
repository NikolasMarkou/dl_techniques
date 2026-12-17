"""
One wrapper over the ways this package turns a tensor into a probability distribution.

``ProbabilityOutput`` picks a strategy from a string and delegates to it, so
swapping softmax for sparsemax is a config change rather than a model edit.
Every strategy returns rows that sum to 1 over the chosen axis.

The strategies are the keys of :data:`PROBABILITY_STRATEGIES` (the table is the
one place that lists them, with the class each builds), and what they eat:

- **softmax** -- ``keras.layers.Softmax``. Standard exponential
  normalization. Takes logits.
- **scalable_softmax** -- Scalable-Softmax, ``softmax((s * log(n) + b) * z)``.
  Keeps the distribution sharp as the number of valid positions ``n`` grows.
  Takes logits, and with ``softmax``, ``harmax`` and ``square_root_simplex`` the
  only strategies that use ``logit_mask``.
- **sparsemax** -- Euclidean projection onto the simplex. Produces exact
  zeros. Takes logits.
- **thresh_max** -- confidence gating against ``1/N``, then renormalization.
  Suppresses low-confidence classes but does not zero them. Takes logits.
- **adaptive_temperature_softmax** -- entropy-driven inverse temperature.
  Takes logits.
- **harmax** -- harmonic normalization of distances,
  ``d_i^-n / sum_j d_j^-n``. Takes **distances**, not logits, and applies
  ``logit_mask`` like ``softmax`` does.
- **sigsoftmax** -- sigmoid-weighted softmax. Takes logits.
- **square_root_simplex** -- ``u_i^2 / sum_j u_j^2``. Takes the **coordinates**
  of a free categorical weight, not logits (it is sign and scale invariant), and
  applies ``logit_mask`` like ``softmax`` does.
- **routing_probabilities** -- deterministic, parameter-free factorized
  bit-code head (``d = ceil(log2 N)`` logits for ``N`` classes). Takes
  **features**, not logits, and does its own projection.
- **hierarchical_routing** -- the same head with a learned projection. Takes
  **features**.

The two routing strategies replace your final Dense layer, so the last
dimension of the output is ``output_dim``, not the input width. The others
preserve the input shape. Every key above is also a registry key of
:data:`~dl_techniques.layers.activations.factory.ACTIVATION_REGISTRY` (except
``softmax``, which is Keras's own layer), and the stored ``probability_type``
is always one of them; shorter spellings (``ssmax``, ``threshmax``,
``adaptive``, ``routing``, ``hierarchical``) are accepted and normalized by
:data:`PROBABILITY_ALIASES`.

A layer that owns a free mixing weight (a weight whose last axis it reads as a
distribution) uses the pair at the end of this module.
:func:`free_weight_normalizer`, called in the owner's ``__init__``, checks the
owner's probability type and coordinate radius and returns the
``ProbabilityOutput`` that reads the weight. :func:`add_free_weight`, called in
the owner's ``build``, creates the weight that type needs: plain logits, or
square-root coordinates held on a sphere. Both accept the values of
:data:`FREE_WEIGHT_PROBABILITY_TYPES` and no other strategy. They are imported
from this module and are not part of the package's ``__all__``.
"""

import keras
from typing import Optional, Dict, Any, Literal, Tuple, Union, get_args

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
    as_floating,
    require_finite,
)
from .sparsemax import Sparsemax
from .thresh_max import ThreshMax
from .adaptive_softmax import AdaptiveTemperatureSoftmax
from .harmax import HarMax
from .sigsoftmax import SigSoftmax
from .scalable_softmax import ScalableSoftmax
from .square_root_simplex import SquareRootSimplex
from .routing_probabilities import RoutingProbabilitiesLayer
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.logger import logger


# Every accepted spelling: the canonical keys of PROBABILITY_STRATEGIES and the
# aliases of PROBABILITY_ALIASES. `ProbabilityOutput._SUPPORTED_TYPES` reads this
# list with `typing.get_args`; a test asserts it equals the two tables' keys.
ProbabilityType = Literal[
    "softmax",
    "scalable_softmax",
    "ssmax",
    "sparsemax",
    "thresh_max",
    "threshmax",
    "adaptive_temperature_softmax",
    "adaptive",
    "harmax",
    "sigsoftmax",
    "square_root_simplex",
    "routing_probabilities",
    "routing",
    "deterministic_routing",
    "hierarchical_routing",
    "hierarchical",
]

# ---------------------------------------------------------------------

#: ``canonical key -> (class, fixed constructor keywords)``. The key is the
#: ``ACTIVATION_REGISTRY`` key (``softmax`` has none: it is Keras's own layer) and
#: is what ``ProbabilityOutput`` stores and serializes. The fixed keywords always
#: include ``name``: the inner sub-layer name is part of every saved weight path
#: and does not follow the key (``adaptive_temperature_softmax`` builds a layer
#: named ``adaptive_softmax``). ``type_config`` may not set a fixed keyword.
PROBABILITY_STRATEGIES: Dict[str, Tuple[type, Dict[str, Any]]] = {
    "softmax": (keras.layers.Softmax, {"name": "softmax"}),
    "scalable_softmax": (ScalableSoftmax, {"name": "scalable_softmax"}),
    "sparsemax": (Sparsemax, {"name": "sparsemax"}),
    "thresh_max": (ThreshMax, {"name": "threshmax"}),
    "adaptive_temperature_softmax": (
        AdaptiveTemperatureSoftmax, {"name": "adaptive_softmax"}
    ),
    "harmax": (HarMax, {"name": "harmax"}),
    "sigsoftmax": (SigSoftmax, {"name": "sigsoftmax"}),
    "square_root_simplex": (SquareRootSimplex, {"name": "square_root_simplex"}),
    "routing_probabilities": (RoutingProbabilitiesLayer, {"name": "routing_probs"}),
    "hierarchical_routing": (
        RoutingProbabilitiesLayer,
        {"name": "hierarchical_routing", "mode": "trainable"},
    ),
}

#: ``alias -> canonical key``: the one table of spellings that are not a key.
#: ``adaptive_softmax`` is deliberately absent: it was the old registry key of
#: the adaptive layer and a second spelling for it (D-012 of the activations plan).
PROBABILITY_ALIASES: Dict[str, str] = {
    "ssmax": "scalable_softmax",
    "threshmax": "thresh_max",
    "adaptive": "adaptive_temperature_softmax",
    "routing": "routing_probabilities",
    "deterministic_routing": "routing_probabilities",
    "hierarchical": "hierarchical_routing",
}

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.activations.probability_output")
class ProbabilityOutput(keras.layers.Layer):
    """Config-driven wrapper that delegates to one probability layer.

    Instantiates the strategy named by ``probability_type`` in ``__init__``
    and stores it as ``self.strategy_layer``. ``call`` forwards to it and
    nothing else. The wrapper owns no weights of its own; the strategy layer
    may own some (``hierarchical_routing`` does, the rest do not).

    **Architecture Overview:**

    .. code-block:: text

                         x  [B, ..., D]
                                │
                                ▼
                  ┌───────────────────────────┐
                  │ strategy_layer            │
                  │ (built once in __init__)  │
                  └─────────────┬─────────────┘
                                │
                   ┌────────────┴────────────┐
                   │ logit/distance        │ routing strategies
                   ▼                         ▼
        ┌─────────────────────┐   ┌─────────────────────┐
        │ Softmax, SSMax      │   │ RoutingProbabili-   │
        │ Sparsemax, SigSoft- │   │ tiesLayer, mode     │
        │ max, ThreshMax      │   │ deterministic or    │
        │ AdaptiveTempSoftmax │   │ trainable           │
        │ HarMax, SquareRoot- │   │                     │
        │ Simplex             │   │                     │
        └──────────┬──────────┘   └──────────┬──────────┘
                   │ [B, ..., D]             │ [B, ..., output_dim]
                   └────────────┬────────────┘
                                ▼
                        y  rows sum to 1

    Only one branch exists in any given instance: the fork is resolved in
    ``__init__``, not per batch.

    **Accepted ``probability_type`` values and the layer each builds:**

    .. code-block:: text

        spelling                        stored key                      builds
        softmax                         softmax                         keras.layers.Softmax
        scalable_softmax, ssmax         scalable_softmax                ScalableSoftmax
        sparsemax                       sparsemax                       Sparsemax
        thresh_max, threshmax           thresh_max                      ThreshMax
        adaptive_temperature_softmax,
          adaptive                      adaptive_temperature_softmax    AdaptiveTemperatureSoftmax
        harmax                          harmax                          HarMax
        sigsoftmax                      sigsoftmax                      SigSoftmax
        square_root_simplex             square_root_simplex             SquareRootSimplex
        routing_probabilities, routing,
          deterministic_routing         routing_probabilities           RoutingProbabilitiesLayer
        hierarchical_routing,
          hierarchical                  hierarchical_routing            RoutingProbabilitiesLayer(mode="trainable")

    The value is lowercased and looked up in :data:`PROBABILITY_ALIASES`, and
    ``get_config`` writes back the stored key (the registry key), not the
    spelling the caller used. The tables :data:`PROBABILITY_STRATEGIES` and
    :data:`PROBABILITY_ALIASES` are the single source of this list.

    Everything in ``type_config`` is forwarded to the strategy's constructor
    unchanged, except for ``softmax``, where only ``axis`` is read and any
    other key is dropped. For ``scalable_softmax`` that means ``head_axis``
    (one scale per attention head, ``1`` for ``(B, H, Q, K)`` scores),
    ``use_bias`` and the rest of :class:`ScalableSoftmax` are passed through.

    Behaviours to know before you rely on them, all measured:

    - **``logit_mask`` reaches the softmax, scalable_softmax, harmax and
      square_root_simplex strategies only.** For every other type ``call`` raises ``ValueError``
      when one is passed. It used to drop the mask silently, and a ``sparsemax`` instance
      returned bit-identical output with and without one, which hides a
      padded or causal head that is not actually masked. The word ``mask`` is
      reserved for Keras: ``call`` has no parameter of that name, so Keras
      never fills it from the implicit ``(batch, time)`` mask of
      ``Embedding(mask_zero=True)`` or ``Masking``. That mask is carried to
      the output (:meth:`compute_mask`, delegated to the strategy) and is
      never applied to the logits and never raises.
    - **A row emptied by ``logit_mask`` is not the same for every strategy** (measured,
      D-040): ``scalable_softmax`` returns a row of zeros, ``softmax``, ``harmax`` and
      ``square_root_simplex`` return a uniform row (``1 / K``, the
      ``keras.layers.Softmax(mask=...)`` answer).
      Inside attention a row cannot be empty (the layers rescue it), so this reaches
      direct users of ``logit_mask`` only.
    - **``scalable_softmax`` counts ``n`` from ``logit_mask``, and only from
      it.** With ``logit_mask`` the scale is ``log`` of the number of kept
      positions per row. Without it, ``n`` is the size of the axis, padding
      included. :attr:`needs_length_mask` is ``True`` for exactly this
      strategy, so a caller that owns a keep tensor can ask whether to hand
      it over. The attention layers do this through
      ``attention.common.ssmax_logit_mask``, which returns the rescued keep
      when this property is true and ``None`` otherwise.
    - **Only ``hierarchical_routing`` validates ``output_dim``.**
      Constructing ``routing_probabilities`` without it raises nothing and
      logs one warning; ``RoutingProbabilitiesLayer`` defaults ``output_dim``
      to the input width, so a ``(4, 16)`` input gives a ``(4, 16)`` output
      instead of the class count you meant.
    - **Routing strategies change the last dimension.** Measured with
      ``type_config={"output_dim": 5}``, a ``(4, 16)`` input gives ``(4, 5)``
      for both routing keys, while every logit/distance strategy gives
      ``(4, 16)``.

    :param probability_type: Which strategy to build; any spelling in the
        table above. Defaults to ``"softmax"``.
    :type probability_type: ProbabilityType
    :param type_config: Constructor arguments for the chosen strategy.
        ``None`` means an empty dict. The valid keys are the chosen layer's
        own constructor arguments; consult that layer.
    :type type_config: Optional[Dict[str, Any]]
    :param kwargs: Additional keyword arguments for the Layer base class.

    :raises ActivationArgumentTypeError: If ``probability_type`` is not a string.
    :raises ActivationArgumentError: If ``probability_type`` is not an
        accepted spelling, if it names ``hierarchical_routing`` and
        ``type_config`` has no ``"output_dim"``, if ``type_config`` sets a
        keyword the strategy fixes (``name``, and ``mode`` for
        ``hierarchical_routing``), or if it is ``"softmax"`` and
        ``type_config`` holds a key other than ``axis`` and ``dtype``.
        ``call`` raises it too when a ``logit_mask`` reaches a strategy that
        cannot use one.

    :ivar strategy_layer: The delegate, created in ``__init__``.
    :vartype strategy_layer: keras.layers.Layer
    """

    #: Every accepted ``probability_type`` spelling, checked in ``__init__``.
    _SUPPORTED_TYPES: Tuple[str, ...] = get_args(ProbabilityType)

    #: The strategies that can apply a per-logit mask (``logit_mask``).
    _LOGIT_MASK_TYPES: Tuple[str, ...] = (
        "softmax", "scalable_softmax", "harmax", "square_root_simplex"
    )

    def __init__(
            self,
            probability_type: ProbabilityType = "softmax",
            type_config: Optional[Dict[str, Any]] = None,
            **kwargs: Any
    ) -> None:
        """Validate the type string and build the strategy layer.

        The strategy layer is created here rather than in ``build`` so that
        Keras 3 sees it as a sublayer from the start and tracks its weights.

        :param probability_type: Which strategy to build. Lowercased, then
            normalized through :data:`PROBABILITY_ALIASES`. Defaults to
            ``"softmax"``.
        :type probability_type: ProbabilityType
        :param type_config: Constructor arguments for the chosen strategy.
            ``None`` means an empty dict.
        :type type_config: Optional[Dict[str, Any]]
        :param kwargs: Additional keyword arguments for the Layer base class.

        :raises ActivationArgumentTypeError: If ``probability_type`` is not a
            string.
        :raises ActivationArgumentError: If ``probability_type`` is not an
            accepted spelling, if ``hierarchical_routing`` is asked for
            without ``"output_dim"`` in ``type_config``, if ``type_config``
            sets a keyword the strategy fixes, or if ``softmax`` is given a
            ``type_config`` key other than ``axis`` and ``dtype``. Note that
            ``routing_probabilities`` is **not** refused for a missing
            ``output_dim``; it logs one warning.
        """
        super().__init__(**kwargs)

        if not isinstance(probability_type, str):
            raise ActivationArgumentTypeError(
                f"probability_type must be a string, got "
                f"{type(probability_type).__name__}. Supported types: "
                f"{list(self._SUPPORTED_TYPES)}"
            )
        lowered = probability_type.lower()
        self._type_config = type_config if type_config is not None else {}

        if lowered not in self._SUPPORTED_TYPES:
            raise ActivationArgumentError(
                f"Unknown probability_type '{lowered}'. "
                f"Supported types: {list(self._SUPPORTED_TYPES)}"
            )
        self._probability_type = PROBABILITY_ALIASES.get(lowered, lowered)

        if self._probability_type == "hierarchical_routing":
            if "output_dim" not in self._type_config:
                raise ActivationArgumentError(
                    "ProbabilityOutput with type='hierarchical' requires "
                    "'output_dim' in type_config."
                )
        elif (
                self._probability_type == "routing_probabilities"
                and "output_dim" not in self._type_config
        ):
            logger.warning(
                "ProbabilityOutput 'routing_probabilities' has no 'output_dim' in "
                "type_config: the output keeps the input width, which is rarely "
                "the class count. Pass type_config={'output_dim': <classes>}."
            )

        self.strategy_layer: keras.layers.Layer = self._create_strategy_layer()

    def _create_strategy_layer(self) -> keras.layers.Layer:
        """Build the delegate named by ``self._probability_type``.

        The class and its fixed keywords come from
        :data:`PROBABILITY_STRATEGIES`. ``self._type_config`` is forwarded
        verbatim, so an unknown key raises from the strategy's own
        constructor, not from here, and this layer's dtype policy is added
        unless the config names a ``dtype``. The ``softmax`` strategy checks
        the keys itself: it accepts only ``axis`` and ``dtype`` and raises
        ``ValueError`` on any other.

        :return: The strategy layer.
        :rtype: keras.layers.Layer
        :raises ActivationArgumentError: If ``type_config`` sets a keyword the strategy
            fixes, or ``softmax`` gets a key it does not accept.
        """
        strategy_class, fixed = PROBABILITY_STRATEGIES[self._probability_type]

        # `name` is fixed per strategy, and `mode` is fixed for the hierarchical
        # delegate; passing either would collide with the fixed keyword.
        clashing = sorted(set(fixed) & set(self._type_config))
        if clashing:
            raise ActivationArgumentError(
                f"type_config for '{self._probability_type}' may not set "
                f"{clashing}: the strategy layer fixes them."
            )

        # The strategy runs on this layer's dtype policy unless type_config
        # names one: on the default float32 policy it narrowed a float64 input
        # to float32 (D-218 of plan-2026-10-14T062616-81938e81).
        config = {"dtype": self.dtype_policy, **self._type_config}

        if self._probability_type == "softmax":
            unknown = sorted(set(self._type_config) - {"axis", "dtype"})
            if unknown:
                raise ActivationArgumentError(
                    f"type_config for 'softmax' accepts only 'axis' and "
                    f"'dtype', got unsupported key(s) {unknown}"
                )
            config = {"axis": config.get("axis", -1), "dtype": config["dtype"]}

        return strategy_class(**fixed, **config)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the strategy layer against the same input shape.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        """
        if self.built:
            return

        self.strategy_layer.build(input_shape)
        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None,
            logit_mask: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        """Forward to the strategy layer.

        :param inputs: Logits shaped ``(B, ..., C)`` for the logit
            strategies, distances shaped ``(B, ..., C)`` for ``harmax``,
            coordinates shaped ``(B, ..., C)`` for ``square_root_simplex``,
            or features shaped ``(B, ..., D)`` for the routing strategies. A
            non-floating input is promoted to the compute dtype by every
            strategy (D-040), so an ``int32`` input gives the result of the
            same values as floats.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Forwarded to every
            strategy except ``softmax``.
        :type training: Optional[bool]
        :param logit_mask: Per-logit mask, ``True`` / 1 for a kept position.
            Forwarded to ``softmax``, ``scalable_softmax``, ``harmax`` and
            ``square_root_simplex`` only; for ``scalable_softmax`` it also defines
            ``n``. Any other strategy cannot use it, so passing one raises. A row
            emptied by it is zeros for ``scalable_softmax`` and uniform for
            ``softmax``, ``harmax`` and ``square_root_simplex``. Not the Keras mask: an
            implicit mask attached to ``inputs`` is carried to the output by
            :meth:`compute_mask` and never applied here.
        :type logit_mask: Optional[keras.KerasTensor]
        :return: Probabilities summing to 1 over the strategy's axis. Same
            shape as ``inputs``, except for the routing strategies, which
            return ``output_dim`` on the last axis.
        :rtype: keras.KerasTensor
        :raises ActivationArgumentError: If ``logit_mask`` is given for a strategy other
            than ``softmax``, ``scalable_softmax``, ``harmax`` and
            ``square_root_simplex``.
        """
        if logit_mask is not None and (
                self._probability_type not in self._LOGIT_MASK_TYPES
        ):
            raise ActivationArgumentError(
                f"probability_type '{self._probability_type}' cannot apply a "
                f"logit_mask, and would silently ignore it. Mask the logits "
                f"before this layer, or use one of {self._LOGIT_MASK_TYPES}."
            )

        # DECISION plan-2026-12-09T143156-1f87a838/D-029: the delegates see `inputs` WITHOUT
        # the implicit Keras mask. `keras.layers.Softmax.call(inputs, mask=None)` has a
        # `mask` parameter, and Keras fills it from `inputs._keras_mask`: the (batch, time)
        # timestep mask of an Embedding(mask_zero=True) was applied as a per-logit mask
        # (InvalidArgumentError when T != C, whole class columns zeroed when B == T == C,
        # measured on Keras 3.8). A delegate that does not support masking would also warn.
        # This wrapper carries the mask itself (compute_mask). `copy` makes a tensor with
        # no `_keras_mask` and keeps the gradient. Do NOT forward `inputs` as it came, and
        # do NOT pass the implicit mask as `logit_mask`.
        if getattr(inputs, "_keras_mask", None) is not None:
            inputs = keras.ops.copy(inputs)

        if self._probability_type == "softmax":
            # The stock Keras softmax raises on an integer input; every other strategy
            # promotes through ``common.as_floating`` itself, so this is the one strategy
            # the wrapper has to do it for (D-040).
            inputs = as_floating(inputs, self.compute_dtype)
            return self.strategy_layer(inputs, mask=logit_mask)

        if self._probability_type in ("scalable_softmax", "harmax", "square_root_simplex"):
            return self.strategy_layer(
                inputs, training=training, logit_mask=logit_mask
            )

        return self.strategy_layer(inputs, training=training)

    def compute_mask(
            self,
            inputs: keras.KerasTensor,
            previous_mask: Optional[keras.KerasTensor] = None
    ) -> Optional[keras.KerasTensor]:
        """Carry the implicit Keras mask the way the strategy layer does.

        Defining this method is what makes Keras set ``supports_masking`` to
        ``True``. The answer is the strategy's: the shape-preserving strategies
        return ``previous_mask`` unchanged, and the routing strategies drop a
        mask that covers the routed axis.

        :param inputs: The layer input.
        :type inputs: keras.KerasTensor
        :param previous_mask: The mask Keras attached to ``inputs``, or ``None``.
        :type previous_mask: Optional[keras.KerasTensor]
        :return: The output mask, or ``None``.
        :rtype: Optional[keras.KerasTensor]
        """
        return self.strategy_layer.compute_mask(inputs, previous_mask)

    def compute_output_shape(
            self, input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the strategy layer's output shape.

        Delegated, because the routing strategies change the last dimension
        and the other strategies do not.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Shape of the output tensor.
        :rtype: Tuple[Optional[int], ...]
        """
        return self.strategy_layer.compute_output_shape(input_shape)

    def compute_output_spec(
            self, inputs: Any, training: Optional[bool] = None, **kwargs: Any
    ) -> keras.KerasTensor:
        """Declare the symbolic output the way the strategy layer does.

        Keras' default declares ``compute_dtype``. The routing strategies return float32
        under ``mixed_float16`` (their ``compute_output_spec`` and ``call`` read the one
        ``routing_probabilities._result_dtype``), so a wrapper that declared float16 made a
        Functional model and an eager call disagree about the dtype. The shape comes from
        :meth:`compute_output_shape`, as before.

        :param inputs: Symbolic input, or a shape tuple.
        :param training: Accepted and ignored, as in ``call``.
        :param kwargs: Any other call keyword (``logit_mask``); ignored.
        :return: The strategy layer's spec for ``inputs``.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-12-09T143156-1f87a838/D-039: the strategy layer declares the
        # dtype, because it owns the fork. Do NOT delete this override as redundant and do
        # NOT declare ``self.compute_dtype``: Keras' default does, so under mixed_float16 a
        # Functional graph held float16 for a routing strategy whose ``call`` returns
        # float32 (measured: "out=float32 sym=float16" for routing and hierarchical).
        return self.strategy_layer.compute_output_spec(inputs, training=training)

    def get_config(self) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        ``probability_type`` is written back as the canonical registry key
        (``__init__`` normalized it), not necessarily what the caller passed.

        :return: The base Layer config plus ``probability_type`` and
            ``type_config``.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "probability_type": self._probability_type,
            # Through keras, so a nested keras object in type_config (say a
            # kernel_regularizer for hierarchical routing) survives the round
            # trip. A plain primitive dict comes back unchanged.
            "type_config": keras.saving.serialize_keras_object(self._type_config),
        })
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ProbabilityOutput":
        """Rebuild the layer from a config dict.

        Overridden because ``get_config`` ran ``type_config`` through
        ``serialize_keras_object``; this undoes that before calling the
        constructor. The input ``config`` is copied, not mutated.

        :param config: Config dictionary from ``get_config()``.
        :type config: Dict[str, Any]
        :return: A new ``ProbabilityOutput``.
        :rtype: ProbabilityOutput
        """
        config = dict(config)
        if config.get("type_config") is not None:
            config["type_config"] = keras.saving.deserialize_keras_object(
                config["type_config"]
            )
        return cls(**config)

    @property
    def probability_type(self) -> str:
        """Return the canonical key of the strategy (the registry key).

        :return: The resolved ``probability_type``, a key of
            :data:`PROBABILITY_STRATEGIES`.
        :rtype: str
        """
        return self._probability_type

    @property
    def needs_length_mask(self) -> bool:
        """Whether the strategy's output depends on how many positions are kept.

        ``True`` only for ``scalable_softmax``: its scale is ``log n`` where
        ``n`` is the number of kept positions, so a caller that owns a keep
        tensor (an attention layer padding a batch) must hand it over as
        ``logit_mask`` or ``n`` counts the padding. The attention layers ask
        this through ``attention.common.ssmax_logit_mask``. Read-only.

        :return: ``True`` for ``scalable_softmax``, else ``False``.
        :rtype: bool
        """
        return self._probability_type == "scalable_softmax"

    @property
    def type_config(self) -> Dict[str, Any]:
        """Return a copy of the strategy configuration.

        A copy, so a caller mutating the result cannot change what this
        layer will serialize.

        :return: The ``type_config`` dict.
        :rtype: Dict[str, Any]
        """
        return self._type_config.copy()

# ---------------------------------------------------------------------
# A layer's free mixing weight, read as probabilities
# ---------------------------------------------------------------------

#: The probability types :func:`free_weight_normalizer` and :func:`add_free_weight`
#: accept, matched exactly (no alias, no case folding). The other strategies are
#: refused: the routing ones change the shape, and ``sparsemax`` for one returns
#: exact zeros with a zero gradient.
FREE_WEIGHT_PROBABILITY_TYPES: Tuple[str, ...] = ("softmax", "square_root_simplex")


def _check_free_weight_type(
        owner: keras.layers.Layer, argument: str, probability_type: Any
) -> None:
    """Refuse a value outside :data:`FREE_WEIGHT_PROBABILITY_TYPES`, naming it.

    :param owner: The owning layer. Its class name opens the message.
    :type owner: keras.layers.Layer
    :param argument: What the owner calls the argument, for the message.
    :type argument: str
    :param probability_type: The value to check, as the caller gave it.
    :type probability_type: Any
    :raises ActivationArgumentTypeError: If the value is not a string.
    :raises ActivationArgumentError: If the value is any other string.
    """
    accepted = " or ".join(repr(t) for t in FREE_WEIGHT_PROBABILITY_TYPES)
    message = (
        f"{type(owner).__name__}: {argument} must be {accepted}, "
        f"got {probability_type!r}."
    )
    if not isinstance(probability_type, str):
        raise ActivationArgumentTypeError(message)
    if probability_type not in FREE_WEIGHT_PROBABILITY_TYPES:
        raise ActivationArgumentError(message)


def _check_free_weight_radius(
        owner_name: str,
        probability_type: str,
        coordinate_radius: Any,
        type_argument: str = "probability_type",
        radius_argument: str = "coordinate_radius",
) -> float:
    """Check a free weight's coordinate radius against its probability type.

    Callers: :func:`free_weight_normalizer`, and the sequence-pooling factory's
    validator, which has the owner's class name and no layer.

    :param owner_name: Class name that opens the message.
    :type owner_name: str
    :param probability_type: A value of :data:`FREE_WEIGHT_PROBABILITY_TYPES`, already checked.
    :type probability_type: str
    :param coordinate_radius: The radius, as the caller gave it.
    :type coordinate_radius: Any
    :param type_argument: What the owner calls ``probability_type``, for messages.
    :type type_argument: str
    :param radius_argument: What the owner calls ``coordinate_radius``, for messages.
    :type radius_argument: str
    :return: The radius as a Python ``float``.
    :rtype: float
    :raises ActivationArgumentTypeError: If the radius is not a real number (a ``bool`` is refused).
    :raises ActivationArgumentError: If the radius is not finite, not positive, or not 2.0
        under ``"softmax"``.
    """
    radius = require_finite(
        f"{owner_name}: {radius_argument}", coordinate_radius, positive=True
    )
    if probability_type == "softmax" and radius != 2.0:
        raise ActivationArgumentError(
            f"{owner_name}: {radius_argument}={radius} is not read under "
            f"{type_argument}='softmax'. Pass {type_argument}='square_root_simplex' "
            f"or leave {radius_argument} at 2.0."
        )
    return radius


def free_weight_normalizer(
        owner: keras.layers.Layer,
        probability_type: str,
        coordinate_radius: float,
        *,
        name: str,
        type_argument: str = "probability_type",
        radius_argument: str = "coordinate_radius",
) -> Tuple[str, float, ProbabilityOutput]:
    """Check a layer's free-weight arguments and build the layer that reads the weight.

    Call it from the owner's ``__init__``, after ``super().__init__(**kwargs)``
    (the owner's dtype policy is read), keep the normalizer as an attribute, and
    create the weight it reads with :func:`add_free_weight`::

        # __init__
        self.probability_type, self.coordinate_radius, self.normalizer = (
            free_weight_normalizer(
                self, probability_type, coordinate_radius, name="normalizer"
            )
        )
        # build
        self.mixing = add_free_weight(
            self, name="mixing", shape=(n, 2), initializer="ones",
            probability_type=self.probability_type,
            coordinate_radius=self.coordinate_radius,
        )
        self.normalizer.build(self.mixing.shape)
        # call
        p = keras.ops.cast(self.normalizer(self.mixing), self.compute_dtype)

    The normalizer's dtype follows the type. Under ``"softmax"`` it has the
    owner's dtype policy, so the softmax runs in the compute dtype, as
    ``keras.ops.softmax`` on the autocast weight does. Under
    ``"square_root_simplex"`` it has the owner policy's variable dtype (float32
    under ``mixed_float16``) and returns that dtype, which is why the owner casts
    the probabilities to its compute dtype, as above.

    :param owner: The layer that owns the weight.
    :type owner: keras.layers.Layer
    :param probability_type: ``"softmax"`` (the weight holds logits) or
        ``"square_root_simplex"`` (it holds coordinates ``u``, read as
        ``u**2 / sum(u**2)``).
    :type probability_type: str
    :param coordinate_radius: Radius of the sphere that holds the coordinates.
        Finite and positive, and 2.0 under ``"softmax"``, which never reads it.
    :type coordinate_radius: float
    :param name: Name of the ``ProbabilityOutput`` sub-layer.
    :type name: str
    :param type_argument: What the owner calls ``probability_type``, for messages.
    :type type_argument: str
    :param radius_argument: What the owner calls ``coordinate_radius``, for messages.
    :type radius_argument: str
    :return: ``(probability_type, radius, normalizer)``: the checked type, the radius
        as a Python ``float``, and an unbuilt :class:`ProbabilityOutput` over the last
        axis. It owns no weights and accepts ``logit_mask`` under both types.
    :rtype: Tuple[str, float, ProbabilityOutput]
    :raises ActivationArgumentTypeError: If ``probability_type`` is not a string, or
        ``coordinate_radius`` is not a real number (a ``bool`` is refused).
    :raises ActivationArgumentError: If ``probability_type`` is any other string, or
        ``coordinate_radius`` is not finite, not positive, or not 2.0 under
        ``"softmax"``.
    """
    _check_free_weight_type(owner, type_argument, probability_type)
    radius = _check_free_weight_radius(
        type(owner).__name__, probability_type, coordinate_radius,
        type_argument, radius_argument,
    )
    if probability_type == "softmax":
        dtype = owner.dtype_policy
    else:
        # DECISION plan-2026-12-17T024929-19412a61/D-003
        # The square-root normalizer runs on the owner's VARIABLE dtype. Do NOT give it
        # `owner.dtype_policy`: Keras casts a sub-layer's input to that sub-layer's compute
        # dtype, so under mixed_float16 the coordinates would reach the map as float16, where
        # [1.0001, 1.0] is [1, 1] and reads as exactly [0.5, 0.5]. Do NOT give the softmax
        # branch the variable dtype "for symmetry" either: that moves the default output of
        # every owner under mixed_float16. See decisions.md D-003.
        dtype = owner.variable_dtype
    normalizer = ProbabilityOutput(probability_type, name=name, dtype=dtype)
    return probability_type, radius, normalizer


def add_free_weight(
        owner: keras.layers.Layer,
        *,
        name: str,
        shape: Tuple[int, ...],
        initializer: Union[str, Dict[str, Any], keras.initializers.Initializer],
        probability_type: str,
        coordinate_radius: float,
        regularizer: Optional[keras.regularizers.Regularizer] = None,
) -> keras.Variable:
    """Create the trainable weight that a :func:`free_weight_normalizer` normalizer reads.

    Call it from the owner's ``build``, with the ``probability_type`` and radius
    that :func:`free_weight_normalizer` returned. Under ``"softmax"`` it is a plain
    ``add_weight``: the weight holds logits. Under ``"square_root_simplex"`` the
    weight holds coordinates, and three things are added:

    - ``initializer`` is wrapped in ``SquareRootSimplexInitializer``, so the weight
      starts at the probabilities the logits would start at;
    - a ``SphereConstraint`` rescales every row of the last axis to norm
      ``coordinate_radius`` after each optimizer step;
    - ``autocast=False``, so a mixed-precision owner reads the coordinates in the
      variable dtype.

    :param owner: The layer that owns the weight.
    :type owner: keras.layers.Layer
    :param name: Variable name, the same under both types.
    :type name: str
    :param shape: Weight shape, rank 1 or higher. The last axis holds the categories.
    :type shape: Tuple[int, ...]
    :param initializer: Initializer of the LOGITS, under both types: a name, a
        serialized dict or an ``Initializer`` instance.
    :type initializer: str or dict or keras.initializers.Initializer
    :param probability_type: A value of :data:`FREE_WEIGHT_PROBABILITY_TYPES`.
    :type probability_type: str
    :param coordinate_radius: Row norm of the coordinates, finite and positive. Not
        read under ``"softmax"``.
    :type coordinate_radius: float
    :param regularizer: Passed to ``add_weight`` unchanged, under both types. On a
        sphere an L2 penalty is a constant: an owner that must refuse one does so
        itself, this function does not.
    :type regularizer: Optional[keras.regularizers.Regularizer]
    :return: The new trainable variable.
    :rtype: keras.Variable
    :raises ActivationArgumentTypeError: If ``probability_type`` is not a string.
    :raises ActivationArgumentError: If ``probability_type`` is any other string.
    """
    _check_free_weight_type(owner, "probability_type", probability_type)
    if probability_type == "softmax":
        return owner.add_weight(
            name=name,
            shape=shape,
            initializer=initializer,
            regularizer=regularizer,
            trainable=True,
        )

    # DECISION plan-2026-12-17T024929-19412a61/D-007
    # These two are imported inside the function. Do NOT move either to the top of the
    # module: both modules import `layers.activations.common`, which runs this package's
    # `__init__` and so this module, and a process that imports one of them first then dies
    # on a partially initialized module. Importing this package first still works, so a
    # top-level import looks fine until then. See decisions.md D-007.
    from dl_techniques.constraints.sphere_constraint import SphereConstraint
    from dl_techniques.initializers.square_root_simplex_initializer import (
        SquareRootSimplexInitializer,
    )

    return owner.add_weight(
        name=name,
        shape=shape,
        initializer=SquareRootSimplexInitializer(initializer, radius=coordinate_radius),
        regularizer=regularizer,
        constraint=SphereConstraint(coordinate_radius),
        trainable=True,
        autocast=False,
    )

# ---------------------------------------------------------------------
