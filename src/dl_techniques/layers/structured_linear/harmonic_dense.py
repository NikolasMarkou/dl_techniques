"""HarmonicDense: Euclidean-distance replacement for ``Dense + Softmax``.

Baek, Liu, Tyagi, Tegmark. "Harmonic Loss Trains Interpretable AI Models",
TMLR 2025.

A standard classifier head scores ``logit_i = x . w_i`` (dot product) and
normalizes with softmax. This layer instead scores by Euclidean distance::

    logit_i = -n * log ||x - w_i||_2

so each output unit is a prototype in input space and the prediction is the
nearest prototype under a harmonic (inverse-power) weighting. Because
``HarMax(d)_i == softmax(-n * log d)_i``, the ``"probs"`` mode is exactly a
:class:`dl_techniques.layers.activations.harmax.HarMax` applied to the
distances, while the ``"logits"`` mode is the numerically stable training
path for use with ``SparseCategoricalCrossentropy(from_logits=True)``.

Works on inputs of any rank ``(..., dim)``, e.g. an LM head on
``(batch, seq, dim)``. The layer owns one kernel ``(dim, units)`` and no
bias: a bias would be a per-class additive logit shift with no distance
interpretation.

References:
    - Baek et al., 2025. "Harmonic Loss Trains Interpretable AI Models".
"""

import keras
import numpy as np
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.initializers import seeded_initializer
from dl_techniques.utils.tensors import (
    canonical_binary_input_shape,
    squared_distances,
)

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.structured_linear.harmonic_dense")
class HarmonicDense(keras.layers.Layer):
    """Dense head scored by distance to learned prototypes.

    Holds a kernel ``(dim, units)`` whose columns are the prototypes
    ``w_i``. Each forward pass computes squared distances
    ``d2_i = ||x - w_i||^2`` via the expanded form
    ``||x||^2 - 2 xW + ||w_i||^2`` (floored at ``epsilon``), then:

    - ``"distances"`` returns ``sqrt(d2)`` (feed into
      :class:`dl_techniques.layers.activations.harmax.HarMax`);
    - ``"logits"`` returns ``-0.5 * n * log(d2)`` (``== -n * log(d)``),
      for ``SparseCategoricalCrossentropy(from_logits=True)``;
    - ``"probs"`` returns ``softmax(logits)`` along the last axis, for
      ``SparseCategoricalCrossentropy()``.

    **Architecture Overview:**

    .. code-block:: text

                        x  [..., D]
                                │
                 ┌────────────────┼───────────────┐
                 │                │               │
                 ▼                ▼               ▼
        ┌───────────────┐ ┌───────────────┐ ┌───────────────┐
        │ ||x||^2       │ │ x @ kernel    │ │ ||w_j||^2    │
        │ (..., 1)      │ │ (..., units)  │ │ (1, units)   │
        └───────┬───────┘ └───────┬───────┘ └───────┬───────┘
                └────────────┬────┴────────────────┘
                             ▼
              ┌──────────────────────────────┐
              │ d2 = max(x2 - 2xW + w2, eps) │
              └──────────────┬───────────────┘
                             ▼
              ┌──────────────────────────────┐
              │ output_mode branch           │
              │  distances -> sqrt(d2)       │
              │  logits    -> -0.5 n log(d2) │
              │  probs     -> softmax(logits)│
              └──────────────┬───────────────┘
                             ▼
                    y  [..., units]

    :param units: Positive integer, dimensionality of the output space.
    :type units: int
    :param n: Harmonic exponent. ``None`` (default) means
        ``sqrt(input_dim)``, the wide-layer heuristic from the paper. A
        number must be positive. The constructor value is what
        :meth:`get_config` writes; the resolved value lives on
        ``effective_n`` after :meth:`build`.
    :type n: Optional[float]
    :param output_mode: One of ``"logits"``, ``"probs"``, ``"distances"``,
        ``"log_probs"``. Defaults to ``"logits"``, which is what
        ``SparseCategoricalCrossentropy(from_logits=True)`` wants. ``"probs"``
        is for inference and inspection: feeding it to a
        ``from_logits=False`` loss clips at ``1e-7`` and the gradient vanishes
        on a confidently wrong sample.
    :type output_mode: str
    :param epsilon: Floor for the squared distances before ``log``/``sqrt``.
        Must be positive. Defaults to 1e-8.
    :type epsilon: float
    :param kernel_initializer: Initializer for the ``(dim, units)`` kernel.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param kernel_regularizer: Regularizer for the kernel.
    :type kernel_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param kwargs: Additional keyword arguments passed to the Layer base
        class.

    :raises ValueError: If ``units`` is not a positive integer, if
        ``output_mode`` is unknown, if ``n`` is not ``None`` or positive,
        or if ``epsilon`` is not positive. Raised from ``__init__``.

    :ivar kernel: The prototype matrix, ``None`` until :meth:`build` runs.
    :vartype kernel: Optional[keras.Variable]
    :ivar effective_n: The resolved harmonic exponent, ``None`` until
        :meth:`build` runs. Read-only; assign through :meth:`set_n_per_level`.
    :vartype effective_n: Optional[float]
    """

    #: Every accepted ``output_mode`` spelling, checked in ``__init__``.
    #: ``"logits"`` is unnormalized ``-n log d`` and is what a
    #: ``from_logits=True`` loss wants; ``"log_probs"`` is the same quantity
    #: normalized, for a loss that wants log-probabilities; ``"probs"`` is for
    #: inference and inspection.
    _SUPPORTED_MODES: Tuple[str, ...] = (
        "logits", "probs", "distances", "log_probs"
    )

    def __init__(
            self,
            units: int,
            n: Optional[float] = None,
            output_mode: str = "logits",
            epsilon: float = 1e-8,
            kernel_initializer: Union[str, keras.initializers.Initializer] = "glorot_uniform",
            kernel_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
            seed: Optional[int] = None,
            **kwargs: Any
    ) -> None:
        """Validate the configuration and store it.

        No weight is created here; :meth:`build` creates the kernel once the
        input dimension is known.

        :param units: Positive integer, dimensionality of the output space.
        :type units: int
        :param n: Harmonic exponent or ``None`` for the ``sqrt(dim)``
            heuristic. Must be positive when given.
        :type n: Optional[float]
        :param output_mode: One of ``"probs"``, ``"logits"``,
            ``"distances"``. Defaults to ``"probs"``.
        :type output_mode: str
        :param epsilon: Floor for squared distances. Must be positive.
        :type epsilon: float
        :param kernel_initializer: Initializer for the kernel.
        :type kernel_initializer: Union[str, keras.initializers.Initializer]
        :param kernel_regularizer: Regularizer for the kernel.
        :type kernel_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
        :param seed: Seeds the kernel initializer when that is given as a
            string or a dict; the derived seed is what the kernel is drawn
            with, so two constructions agree. An initializer INSTANCE keeps its
            own seed by contract. ``None`` (the default) leaves the kernel
            seedless.
        :type seed: Optional[int]
        :param kwargs: Additional keyword arguments for the Layer base class.
        :raises ValueError: If ``units`` is not a positive integer, if
            ``output_mode`` is unknown, if ``n`` is not ``None`` or
            positive, or if ``epsilon`` is not positive.
        """
        super().__init__(**kwargs)
        if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
            raise ValueError(f"units must be a positive integer, got {units}")
        if output_mode not in self._SUPPORTED_MODES:
            raise ValueError(
                f"Invalid output_mode '{output_mode}'. "
                f"Supported modes: {list(self._SUPPORTED_MODES)}"
            )
        if n is not None:
            n = float(n)
            if n <= 0:
                raise ValueError(f"n must be positive or None, got {n}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")

        self.units = units
        self.n = n
        self.output_mode = output_mode
        self.epsilon = float(epsilon)
        self.seed = seed

        # The argument as the caller gave it, kept for ``seeded_initializers``.
        # The resolved instance below is what ``get_config`` serializes, so a
        # derived seed never reaches the config.
        self._kernel_initializer_spec = kernel_initializer
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.kernel = None
        self._exponent: Optional[keras.Variable] = None

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the ``(dim, units)`` prototype kernel.

        Resolves ``effective_n`` to ``float(n)`` when ``n`` was given, else
        ``sqrt(dim)``.

        :param input_shape: Shape of the input tensor. The last dimension
            must be defined.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If the last dimension of ``input_shape`` is
            ``None``.
        """
        if self.built:
            return
        input_shape = canonical_binary_input_shape(input_shape)
        dim = input_shape[-1]
        if dim is None:
            raise ValueError(
                "The last dimension of the input shape must be defined. "
                f"Received input_shape={input_shape}"
            )
        self.kernel = self.add_weight(
            name="kernel",
            shape=(dim, self.units),
            initializer=seeded_initializer(
                self._kernel_initializer_spec, self.seed
            ),
            regularizer=self.kernel_regularizer,
            trainable=True,
        )
        # The exponent is a non-trainable VARIABLE, not a Python float: a traced
        # function captures a float as a constant, so ``set_n_per_level`` never
        # reached a traced ``fit`` or ``predict``, and an annealed value was lost
        # on reload. A variable is read on every trace and saved with the model.
        # Its value comes from the initializer, never from an ``assign`` here: a
        # parent's symbolic build runs in a ``StatelessScope`` that discards
        # assignments.
        resolved = float(self.n) if self.n is not None else float(dim) ** 0.5
        exponent_value = np.asarray(resolved, dtype="float32")
        self._exponent = self.add_weight(
            name="exponent",
            shape=(),
            initializer=lambda shape, dtype=None: keras.ops.convert_to_tensor(
                exponent_value, dtype=dtype or self.variable_dtype
            ),
            trainable=False,
        )
        super().build(input_shape)

    @property
    def effective_n(self) -> Optional[float]:
        """The resolved harmonic exponent, ``None`` until :meth:`build` runs."""
        if self._exponent is None:
            return None
        return float(np.asarray(keras.ops.convert_to_numpy(self._exponent)))

    @property
    def num_levels(self) -> int:
        """Number of harmonic exponents this head owns: always 1."""
        return 1

    def set_n_per_level(self, values: Union[float, Sequence[float]]) -> None:
        """Replace the exponent (annealing hook).

        Assigns the non-trainable variable, so the change reaches a traced
        ``fit`` / ``predict`` without a retrace and survives a save and load.
        This is the contract ``HarmonicExponentAnnealingCallback`` targets.

        :param values: A positive float, or a one-element sequence of them.
        :type values: Union[float, Sequence[float]]
        :raises ValueError: If the layer is not built, or a value is not
            positive, or a sequence does not hold exactly one value.
        """
        if self._exponent is None:
            raise ValueError(
                f"{type(self).__name__}.set_n_per_level() requires a built "
                f"layer: call the layer once, or call build(input_shape), first."
            )
        if isinstance(values, (list, tuple)):
            if len(values) != 1:
                raise ValueError(
                    f"Expected 1 value, got {len(values)}"
                )
            resolved = float(values[0])
        else:
            resolved = float(values)
        if not resolved > 0:
            raise ValueError(f"n must be positive, got {resolved}")
        self._exponent.assign(np.asarray(resolved, dtype="float32"))

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Score ``inputs`` against the prototypes per ``output_mode``.

        The distance math, the ``log`` and the normalization all run in the
        float32 island of :func:`squared_distances`; only the result is cast
        back to the compute dtype. Under ``mixed_float16`` that is the
        difference between finite scores and NaN: ``epsilon = 1e-8`` rounds to
        ``0.0`` in float16 and ``||x||^2`` overflows at 65504.

        :param inputs: Input tensor shaped ``(..., dim)``.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Tensor shaped ``(..., units)``: logits, log-probabilities,
            probabilities or raw distances according to ``output_mode``, in the
            dtype of ``inputs``.
        :rtype: keras.KerasTensor
        """
        d2 = squared_distances(inputs, self.kernel, self.epsilon)
        if self.output_mode == "distances":
            return keras.ops.cast(keras.ops.sqrt(d2), inputs.dtype)

        exponent = keras.ops.cast(self._exponent, keras.ops.dtype(d2))
        logits = -0.5 * exponent * keras.ops.log(d2)
        if self.output_mode == "logits":
            out = logits
        elif self.output_mode == "log_probs":
            out = keras.ops.log_softmax(logits, axis=-1)
        else:
            out = keras.ops.softmax(logits, axis=-1)
        return keras.ops.cast(out, inputs.dtype)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return ``tuple(input_shape[:-1]) + (units,)``.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple.
        :rtype: Tuple[Optional[int], ...]
        """
        return tuple(canonical_binary_input_shape(input_shape)[:-1]) + (self.units,)

    def get_config(self) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        ``n`` is written back as passed to the constructor (``None`` stays
        ``None``); the resolved exponent is a build artifact, restored from
        the input dimension rather than from here.

        :return: The base Layer config plus ``units``, ``n``,
            ``output_mode``, ``epsilon``, and the serialized kernel
            initializer and regularizer.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "units": self.units,
            "n": self.n,
            "output_mode": self.output_mode,
            "epsilon": self.epsilon,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "kernel_regularizer": keras.regularizers.serialize(self.kernel_regularizer),
            "seed": self.seed,
        })
        return config

# ---------------------------------------------------------------------
