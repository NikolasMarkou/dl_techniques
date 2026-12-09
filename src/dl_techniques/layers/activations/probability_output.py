"""
One wrapper over eight ways to turn a tensor into a probability distribution.

``ProbabilityOutput`` picks a strategy from a string and delegates to it, so
swapping softmax for sparsemax is a config change rather than a model edit.
Every strategy returns rows that sum to 1 over the chosen axis.

The eight strategies, and what they eat:

- **softmax** -- ``keras.layers.Softmax``. Standard exponential
  normalization. Takes logits.
- **ssmax** -- Scalable-Softmax, ``softmax((s * log(n) + b) * z)``. Keeps
  the distribution sharp as the number of valid positions ``n`` grows.
  Takes logits, and the only strategy besides softmax that uses ``mask``.
- **sparsemax** -- Euclidean projection onto the simplex. Produces exact
  zeros. Takes logits.
- **threshmax** -- confidence gating against ``1/N``, then renormalization.
  Suppresses low-confidence classes but does not zero them. Takes logits.
- **adaptive** -- entropy-driven temperature. Takes logits.
- **harmax** -- harmonic normalization of distances,
  ``d_i^-n / sum_j d_j^-n``. Takes **distances**, not logits.
- **routing** -- deterministic, parameter-free factorized bit-code head
  (``d = ceil(log2 N)`` logits for ``N`` classes). Takes **features**, not
  logits, and does its own projection.
- **hierarchical** -- the same head with a learned projection. Takes
  **features**.

``routing`` and ``hierarchical`` replace your final Dense layer, so the last
dimension of the output is ``output_dim``, not the input width. The other
six preserve the input shape.
"""

import keras
from typing import Optional, Dict, Any, Literal

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .sparsemax import Sparsemax
from .thresh_max import ThreshMax
from .adaptive_softmax import AdaptiveTemperatureSoftmax
from .harmax import HarMax
from .scalable_softmax import ScalableSoftmax
from .routing_probabilities import RoutingProbabilitiesLayer
from dl_techniques.utils.keras_registration import register_dl_technique


# Type alias for supported probability types
ProbabilityType = Literal[
    "softmax",
    "ssmax",
    "scalable_softmax",
    "sparsemax",
    "threshmax",
    "thresh_max",
    "adaptive",
    "adaptive_softmax",
    "harmax",
    "routing",
    "deterministic_routing",
    "hierarchical",
    "hierarchical_routing",
]

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.activations.probability_output")
class ProbabilityOutput(keras.layers.Layer):
    """Config-driven wrapper that delegates to one probability layer.

    Instantiates the strategy named by ``probability_type`` in ``__init__``
    and stores it as ``self.strategy_layer``. ``call`` forwards to it and
    nothing else. The wrapper owns no weights of its own; the strategy layer
    may own some (``hierarchical`` does, the rest do not).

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
        │ Sparsemax           │   │ tiesLayer, mode     │
        │ ThreshMax           │   │ deterministic or    │
        │ AdaptiveTempSoftmax │   │ trainable           │
        │ HarMax              │   │                     │
        └──────────┬──────────┘   └──────────┬──────────┘
                   │ [B, ..., D]             │ [B, ..., output_dim]
                   └────────────┬────────────┘
                                ▼
                        y  rows sum to 1

    Only one branch exists in any given instance: the fork is resolved in
    ``__init__``, not per batch.

    **Accepted ``probability_type`` values and the layer each builds:**

    .. code-block:: text

        key                     builds
        softmax                 keras.layers.Softmax
        ssmax                   ScalableSoftmax
        scalable_softmax        ScalableSoftmax
        sparsemax               Sparsemax
        threshmax               ThreshMax
        thresh_max              ThreshMax
        adaptive                AdaptiveTemperatureSoftmax
        adaptive_softmax        AdaptiveTemperatureSoftmax
        harmax                  HarMax
        routing                 RoutingProbabilitiesLayer
        deterministic_routing   RoutingProbabilitiesLayer
        hierarchical            RoutingProbabilitiesLayer(mode="trainable")
        hierarchical_routing    RoutingProbabilitiesLayer(mode="trainable")

    The value is lowercased before the lookup, so ``"SOFTMAX"`` is accepted
    and ``get_config`` writes back the lowercase spelling.

    Everything in ``type_config`` is forwarded to the strategy's constructor
    unchanged, except for ``softmax``, where only ``axis`` is read and any
    other key is dropped. For ``ssmax`` that means ``head_axis`` (one scale
    per attention head, ``1`` for ``(B, H, Q, K)`` scores), ``use_bias`` and
    the rest of :class:`ScalableSoftmax` are passed through.

    Four behaviours to know before you rely on them, all measured:

    - **``mask`` reaches the softmax and ssmax strategies only.** For every
      other type ``call`` raises ``ValueError`` when a mask is passed. It used
      to drop the mask silently, and a ``sparsemax`` instance returned
      bit-identical output with and without one, which hides a padded or
      causal head that is not actually masked.
    - **``ssmax`` counts ``n`` from the mask, and only from the mask.** With
      ``mask`` the scale is ``log`` of the number of kept positions per row.
      Without it, ``n`` is the size of the axis, padding included. The
      attention layers mask their score logits themselves and call this
      layer without ``mask``, so inside them ``n`` is the key length of the
      (padded) score tensor.
    - **Only ``hierarchical`` validates ``output_dim``.** Constructing
      ``routing`` without it raises nothing; ``RoutingProbabilitiesLayer``
      defaults ``output_dim`` to the input width, so a ``(4, 16)`` input
      gives a ``(4, 16)`` output instead of the class count you meant.
    - **Routing strategies change the last dimension.** Measured with
      ``type_config={"output_dim": 5}``, a ``(4, 16)`` input gives ``(4, 5)``
      for both ``routing`` and ``hierarchical``, while all six
      logit/distance strategies give ``(4, 16)``.

    :param probability_type: Which strategy to build. One of the thirteen keys in
        the table above. Defaults to ``"softmax"``.
    :type probability_type: ProbabilityType
    :param type_config: Constructor arguments for the chosen strategy.
        ``None`` means an empty dict. The valid keys are the chosen layer's
        own constructor arguments; consult that layer.
    :type type_config: Optional[Dict[str, Any]]
    :param kwargs: Additional keyword arguments for the Layer base class.

    :raises ValueError: If ``probability_type`` is not a string or not one of
        the thirteen keys, if it is ``"hierarchical"`` /
        ``"hierarchical_routing"`` and ``type_config`` has no ``"output_dim"``,
        or if it is ``"softmax"`` and ``type_config`` holds a key other than
        ``axis`` and ``dtype``. ``call`` raises it too when a ``mask`` reaches
        a strategy that cannot use one.

    :ivar strategy_layer: The delegate, created in ``__init__``.
    :vartype strategy_layer: keras.layers.Layer
    """

    #: Every accepted ``probability_type`` spelling, checked in ``__init__``.
    _SUPPORTED_TYPES: tuple[str, ...] = (
        "softmax",
        "ssmax",
        "scalable_softmax",
        "sparsemax",
        "threshmax",
        "thresh_max",
        "adaptive",
        "adaptive_softmax",
        "harmax",
        "routing",
        "deterministic_routing",
        "hierarchical",
        "hierarchical_routing",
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

        :param probability_type: Which strategy to build. Lowercased before
            the lookup. Defaults to ``"softmax"``.
        :type probability_type: ProbabilityType
        :param type_config: Constructor arguments for the chosen strategy.
            ``None`` means an empty dict.
        :type type_config: Optional[Dict[str, Any]]
        :param kwargs: Additional keyword arguments for the Layer base class.

        :raises ValueError: If ``probability_type`` is not a string or not
            one of the thirteen accepted keys, if a hierarchical type is
            asked for without ``"output_dim"`` in ``type_config``, or if
            ``softmax`` is given a ``type_config`` key other than ``axis``
            and ``dtype``. Note that ``routing`` is **not** checked for
            ``output_dim``.
        """
        super().__init__(**kwargs)

        if not isinstance(probability_type, str):
            raise ValueError(
                f"probability_type must be a string, got "
                f"{type(probability_type).__name__}. Supported types: "
                f"{list(self._SUPPORTED_TYPES)}"
            )
        self._probability_type = probability_type.lower()
        self._type_config = type_config if type_config is not None else {}

        if self._probability_type not in self._SUPPORTED_TYPES:
            raise ValueError(
                f"Unknown probability_type '{self._probability_type}'. "
                f"Supported types: {list(self._SUPPORTED_TYPES)}"
            )

        if self._probability_type in ("hierarchical", "hierarchical_routing"):
            if "output_dim" not in self._type_config:
                raise ValueError(
                    "ProbabilityOutput with type='hierarchical' requires "
                    "'output_dim' in type_config."
                )

        self.strategy_layer: keras.layers.Layer = self._create_strategy_layer()

    def _create_strategy_layer(self) -> keras.layers.Layer:
        """Build the delegate named by ``self._probability_type``.

        Every branch forwards ``self._type_config`` verbatim, so an unknown
        key raises from the strategy's own constructor, not from here, and
        adds this layer's dtype policy unless the config names a ``dtype``.
        The ``softmax`` branch checks the keys itself: it accepts only
        ``axis`` and ``dtype`` and raises ``ValueError`` on any other.

        :return: The strategy layer.
        :rtype: keras.layers.Layer
        :raises ValueError: Never in practice -- the trailing raise is
            unreachable because ``__init__`` validates the type first. It is
            kept so a new key added to ``_SUPPORTED_TYPES`` without a branch
            here fails loudly instead of returning ``None``.
        """
        # The strategy runs on this layer's dtype policy unless type_config
        # names one: on the default float32 policy it narrowed a float64 input
        # to float32 (D-218 of plan-2026-10-14T062616-81938e81).
        # `name` is fixed per strategy, and `mode` is fixed for the hierarchical
        # delegate; passing either would collide with the hardcoded keyword.
        reserved = {"name"}
        if self._probability_type in ("hierarchical", "hierarchical_routing"):
            reserved.add("mode")
        clashing = sorted(reserved & set(self._type_config))
        if clashing:
            raise ValueError(
                f"type_config for '{self._probability_type}' may not set "
                f"{clashing}: the strategy layer fixes them."
            )

        config = {"dtype": self.dtype_policy, **self._type_config}

        if self._probability_type == "softmax":
            unknown = sorted(set(self._type_config) - {"axis", "dtype"})
            if unknown:
                raise ValueError(
                    f"type_config for 'softmax' accepts only 'axis' and "
                    f"'dtype', got unsupported key(s) {unknown}"
                )
            axis = self._type_config.get("axis", -1)
            return keras.layers.Softmax(axis=axis, name="softmax", dtype=config["dtype"])

        elif self._probability_type in ("ssmax", "scalable_softmax"):
            return ScalableSoftmax(name="scalable_softmax", **config)

        elif self._probability_type == "sparsemax":
            return Sparsemax(name="sparsemax", **config)

        elif self._probability_type in ("threshmax", "thresh_max"):
            return ThreshMax(name="threshmax", **config)

        elif self._probability_type in ("adaptive", "adaptive_softmax"):
            return AdaptiveTemperatureSoftmax(
                name="adaptive_softmax",
                **config
            )

        elif self._probability_type == "harmax":
            return HarMax(name="harmax", **config)

        elif self._probability_type in ("routing", "deterministic_routing"):
            return RoutingProbabilitiesLayer(
                name="routing_probs",
                **config
            )

        elif self._probability_type in ("hierarchical", "hierarchical_routing"):
            return RoutingProbabilitiesLayer(
                name="hierarchical_routing",
                mode="trainable",
                **config
            )

        raise ValueError(f"Unhandled probability_type: {self._probability_type}")

    def build(self, input_shape: tuple) -> None:
        """Build the strategy layer against the same input shape.

        :param input_shape: Shape of the input tensor.
        :type input_shape: tuple
        """
        if self.built:
            return

        self.strategy_layer.build(input_shape)
        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None,
            mask: Optional[keras.KerasTensor] = None,
    ) -> keras.KerasTensor:
        """Forward to the strategy layer.

        :param inputs: Logits shaped ``(B, ..., C)`` for the four logit
            strategies, distances shaped ``(B, ..., C)`` for ``harmax``,
            or features shaped ``(B, ..., D)`` for ``routing``
            and ``hierarchical``.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Forwarded to every
            strategy except ``softmax``.
        :type training: Optional[bool]
        :param mask: Mask tensor, ``True`` / 1 for a kept position. Forwarded
            to ``softmax`` and ``ssmax`` only; for ``ssmax`` it also defines
            ``n``. Any other strategy cannot use it, so passing one raises.
        :type mask: Optional[keras.KerasTensor]
        :return: Probabilities summing to 1 over the strategy's axis. Same
            shape as ``inputs``, except for the routing strategies, which
            return ``output_dim`` on the last axis.
        :rtype: keras.KerasTensor
        :raises ValueError: If ``mask`` is given for a strategy other than
            ``softmax`` and ``ssmax``.
        """
        if mask is not None and self._probability_type not in (
                "softmax", "ssmax", "scalable_softmax"
        ):
            raise ValueError(
                f"probability_type '{self._probability_type}' cannot apply a "
                f"mask, and would silently ignore it. Mask the logits before "
                f"this layer, or use 'softmax' or 'ssmax'."
            )

        if self._probability_type == "softmax":
            return self.strategy_layer(inputs, mask=mask)

        if self._probability_type in ("ssmax", "scalable_softmax"):
            return self.strategy_layer(inputs, training=training, mask=mask)

        return self.strategy_layer(inputs, training=training)

    def compute_output_shape(self, input_shape: tuple) -> tuple:
        """Return the strategy layer's output shape.

        Delegated, because the routing strategies change the last dimension
        and the other six do not.

        :param input_shape: Shape of the input tensor.
        :type input_shape: tuple
        :return: Shape of the output tensor.
        :rtype: tuple
        """
        return self.strategy_layer.compute_output_shape(input_shape)

    def get_config(self) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        ``probability_type`` is written back lowercased, which is what
        ``__init__`` stored, not necessarily what the caller passed.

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
        """Return the strategy name, lowercased.

        :return: The resolved ``probability_type``.
        :rtype: str
        """
        return self._probability_type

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
