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
"""

import keras
from typing import Optional, Dict, Any, Literal, Tuple, get_args

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from .common import ActivationArgumentError, ActivationArgumentTypeError, as_floating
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
