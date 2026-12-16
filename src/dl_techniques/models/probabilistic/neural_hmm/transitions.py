"""
Transition layers of the Neural HMM: the initial-state distribution ``log pi`` and the
transition matrices ``log A``, on the uniform batched shapes the inference module reads.

Both layers return ``(log_pi, log_A)`` with ``log_pi`` of shape ``(B, K)`` and ``log_A`` of
shape ``(B, T, K, K)``. ``log_A[:, t, i, j]`` is the log-probability of moving from state
``i`` at step ``t - 1`` INTO state ``j`` at step ``t``: rows are the source, columns the
destination, every row of ``exp(log_A)`` sums to 1, and the ``t = 0`` slot is never read.

- :class:`StaticTransition` is a plain HMM: one learned matrix, broadcast over the batch and
  time axes of whatever ``(B, T, ...)`` tensor it is called on.
- :class:`InputDependentTransition` adds a per-step offset projected from a ``(B, T, H)``
  context to the static logits: Tran et al.'s context transitions when the context
  summarizes the observations, an input-output HMM (Bengio and Frasconi, 1995) when it
  summarizes an exogenous input. The projection is zero-initialized, so training starts at
  the static solution.

The topology says which transitions exist at all, independently of the layer type:

- ``ergodic``: every transition;
- ``left_to_right``: only to the same or a later state, and the chain starts in state 0;
- ``banded``: like ``left_to_right``, skipping at most ``band_width`` states forward.

``allowed_transitions``, ``allowed_starts`` and ``allowed_ends`` narrow that further, for
structural constraints such as BIO tagging. With ``allowed_ends`` or ``end_potential`` set
the layer also returns ``log_end`` of shape ``(B, K)``: 0 (or a learned logit) at an allowed
end state, the sentinel elsewhere. It is not normalized.

A forbidden transition (or start state) has probability exactly 0. It is masked by
selection (``keras.ops.where`` with :func:`dl_techniques.utils.dtype_policy.mask_sentinel`),
never by adding a large negative number, which overflows float16.

:class:`StaticTransition` stores ``pi`` and ``A`` either as logits
(``parameterization="softmax"``, the default) or as square-root simplex coordinates
(``parameterization="square_root"``, ``p = u**2 / sum(u**2)``, see
:mod:`dl_techniques.layers.activations.square_root_simplex`).
:class:`InputDependentTransition` has logits only: its logits depend on a network output.

References:
    - Rabiner, 1989. A Tutorial on Hidden Markov Models and Selected Applications in
      Speech Recognition. Proceedings of the IEEE 77(2), pp. 257-286.
    - Bengio and Frasconi, 1995. An Input Output HMM Architecture. Advances in Neural
      Information Processing Systems 7, pp. 427-434.
"""

from typing import Any, Optional, Sequence, Tuple

import keras
import numpy as np

# ---------------------------------------------------------------------
# Local Imports
# ---------------------------------------------------------------------

from dl_techniques.constraints.sphere_constraint import SphereConstraint
from dl_techniques.initializers.square_root_simplex_initializer import SquareRootSimplexInitializer
from dl_techniques.layers.activations.common import require_finite
from dl_techniques.layers.activations.square_root_simplex import log_square_root_simplex
from dl_techniques.utils.dtype_policy import accumulation_dtype, mask_sentinel
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.weight_parameterization import WeightParameterizationTag

from .inference import LogSpaceOutputSpec

# ---------------------------------------------------------------------

#: Topologies the transition layers accept.
TOPOLOGIES: Tuple[str, ...] = ("ergodic", "left_to_right", "banded")

#: How :class:`StaticTransition` can store its initial and transition distributions.
PARAMETERIZATIONS: Tuple[str, ...] = ("softmax", "square_root")

# ---------------------------------------------------------------------


def topology_masks(n_states: int, topology: str, band_width: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return which start states and which transitions a topology allows.

    :param n_states: Number of hidden states ``K``.
    :param topology: One of :data:`TOPOLOGIES`.
    :param band_width: Largest forward skip allowed by ``banded``; ignored otherwise.
    :return: ``(start_keep, transition_keep)``: boolean numpy arrays of shape ``(K,)``
        and ``(K, K)``, True where allowed. Rows of ``transition_keep`` are the source.
    :raises ValueError: If ``topology`` is unknown.
    """
    ones = np.ones((n_states, n_states), dtype=bool)
    if topology == "ergodic":
        return np.ones(n_states, dtype=bool), ones
    if topology == "left_to_right":
        transition_keep = np.triu(ones)
    elif topology == "banded":
        transition_keep = np.triu(ones) & ~np.triu(ones, k=band_width + 1)
    else:
        raise ValueError(f"Unknown topology '{topology}'. Available: {list(TOPOLOGIES)}.")
    start_keep = np.zeros(n_states, dtype=bool)
    start_keep[0] = True
    return start_keep, transition_keep


def _as_mask(values: Optional[Sequence], shape: Tuple[int, ...], name: str) -> np.ndarray:
    """Return a user-given constraint as a boolean array, or all True when it is ``None``.

    :param values: Nested booleans, or ``None``.
    :param shape: The required shape.
    :param name: The argument's name, for the error.
    :return: A boolean array of ``shape``.
    :raises ValueError: If ``values`` has another shape.
    """
    if values is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(values, dtype=bool)
    if mask.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {mask.shape}.")
    return mask


def _batch_time_zeros(inputs: keras.KerasTensor, dtype: str) -> keras.KerasTensor:
    """Return zeros of shape ``(B, T)`` for a ``(B, T, ...)`` tensor, read from its shape only.

    :param inputs: Any tensor of rank 2 or more.
    :param dtype: Dtype of the zeros.
    :return: ``(B, T)`` zeros; works with unknown ``B`` and ``T``.
    """
    leading = inputs[(slice(None), slice(None)) + (0,) * (len(inputs.shape) - 2)]
    return keras.ops.zeros_like(leading, dtype=dtype)


@register_dl_technique("dl_techniques.models.neural_hmm.transitions")
class StaticTransition(WeightParameterizationTag, LogSpaceOutputSpec, keras.layers.Layer):
    """A time-invariant transition matrix and initial distribution, with a topology.

    ``log_pi = log_softmax(where(start_keep, pi_logits, sentinel))`` and
    ``log_A = log_softmax(where(transition_keep, transition_logits, sentinel), axis=-1)``,
    broadcast to ``(B, K)`` and ``(B, T, K, K)``. Both outputs are in the accumulation dtype
    (float32 under a float16 policy).

    With ``parameterization="square_root"`` the two weights hold square-root simplex
    coordinates ``u`` instead, and the same outputs are
    :func:`~dl_techniques.layers.activations.square_root_simplex.log_square_root_simplex`
    of ``u`` under the same masks. The attributes keep their names (``pi_logits``,
    ``transition_logits``); the variables are named ``pi_coordinates`` and
    ``transition_coordinates``. They start at the distribution the logits would start at,
    a forbidden entry at exactly 0, are never cast to a float16 compute dtype, and every
    row is rescaled to norm ``coordinate_radius`` after each optimizer step. ``end_logits``
    are logits in both modes. A weights file saved under one parameterization is refused
    by a layer of the other.

    :param n_states: Number of hidden states ``K``; positive.
    :param topology: One of ``ergodic``, ``left_to_right``, ``banded``.
    :param band_width: Largest forward skip under ``banded``; non-negative.
    :param self_loop_init: Initial diagonal of the transition logits. A positive value
        makes states sticky at the start of training, which keeps early decoding from
        flickering between states.
    :param allowed_transitions: Optional ``(K, K)`` booleans, rows the source, ANDed with the
        topology. Every state needs an allowed destination, or its row would normalize over
        forbidden entries alone and those would become uniform.
    :param allowed_starts: Optional ``(K,)`` booleans, ANDed with the topology's start states.
    :param allowed_ends: Optional ``(K,)`` booleans: the states a sequence may end in.
    :param end_potential: Whether to learn a logit per end state.
    :param parameterization: ``softmax`` (logits) or ``square_root`` (square-root simplex
        coordinates) for the initial distribution and the transition rows.
    :param coordinate_radius: L2 norm of every row of coordinates under ``square_root``;
        finite and positive. It acts as the learning rate of these two weights: under Adam,
        radius ``r`` at learning rate ``lr`` behaves as radius 2 at ``lr * 2 / r``. Not read
        under ``softmax``, where any value but the default is refused.
    :param kwargs: Base ``keras.layers.Layer`` arguments.
    :raises ValueError: If an argument is out of range, ``topology`` or
        ``parameterization`` is unknown, ``coordinate_radius`` is set without
        ``square_root``, a constraint has the wrong shape, or leaves a state with no
        destination, no start state or no end state.
    """

    def __init__(
        self,
        n_states: int,
        topology: str = "ergodic",
        band_width: int = 1,
        self_loop_init: float = 2.0,
        allowed_transitions: Optional[Sequence] = None,
        allowed_starts: Optional[Sequence] = None,
        allowed_ends: Optional[Sequence] = None,
        end_potential: bool = False,
        parameterization: str = "softmax",
        coordinate_radius: float = 2.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if parameterization not in PARAMETERIZATIONS:
            raise ValueError(
                f"Unknown parameterization {parameterization!r}. Available: {list(PARAMETERIZATIONS)}."
            )
        coordinate_radius = require_finite("coordinate_radius", coordinate_radius, positive=True)
        if parameterization == "softmax" and coordinate_radius != 2.0:
            raise ValueError(
                f"coordinate_radius={coordinate_radius} is not read under parameterization='softmax'. "
                "Pass parameterization='square_root' or leave coordinate_radius at 2.0."
            )
        self.parameterization = parameterization
        self.coordinate_radius = coordinate_radius
        if n_states <= 0:
            raise ValueError(f"n_states must be positive, got {n_states}.")
        if band_width < 0:
            raise ValueError(f"band_width must be non-negative, got {band_width}.")
        self.n_states = n_states
        self.topology = topology
        self.band_width = band_width
        self.self_loop_init = self_loop_init
        # Config-derived constants: held as numpy, converted in call(), never weights.
        start_keep, transition_keep = topology_masks(n_states, topology, band_width)
        self._start_keep = start_keep & _as_mask(allowed_starts, (n_states,), "allowed_starts")
        self._transition_keep = transition_keep & _as_mask(
            allowed_transitions, (n_states, n_states), "allowed_transitions"
        )
        self._end_keep = _as_mask(allowed_ends, (n_states,), "allowed_ends")
        if not self._transition_keep.any(axis=1).all():
            raise ValueError(
                f"Every state needs an allowed destination; states "
                f"{np.flatnonzero(~self._transition_keep.any(axis=1)).tolist()} have none."
            )
        if not self._start_keep.any():
            raise ValueError("The constraints leave no allowed start state.")
        if not self._end_keep.any():
            raise ValueError("allowed_ends allows no end state.")
        self.allowed_transitions = allowed_transitions
        self.allowed_starts = allowed_starts
        self.allowed_ends = allowed_ends
        self.end_potential = end_potential
        self.pi_logits = None
        self.transition_logits = None
        self.end_logits = None

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the initial-state and transition logits.

        :param input_shape: Shape of the tensor the layer is called on, ``(B, T, ...)``.
        :raises ValueError: If the input has rank below 2.
        """
        if len(input_shape) < 2:
            raise ValueError(f"Expected an input of shape (batch, time, ...), got {tuple(input_shape)}.")
        self_loops = keras.initializers.Identity(gain=self.self_loop_init)
        if self.parameterization == "square_root":
            # DECISION plan-2026-12-16T123229-904e59a9/D-006
            # Only the VARIABLE names change with the parameterization. Do NOT rename the
            # attributes to ``*_coordinates``: ``call``, the child class and the tests read
            # ``pi_logits`` / ``transition_logits``. Do NOT drop ``autocast=False``: under
            # mixed_float16 the coordinate of a small probability is 0 in float16, and a zero
            # coordinate has a zero gradient. See decisions.md D-006.
            self.pi_logits = self._add_coordinates("pi_coordinates", "zeros", self._start_keep)
            self.transition_logits = self._add_coordinates(
                "transition_coordinates", self_loops, self._transition_keep
            )
        else:
            self.pi_logits = self.add_weight(name="pi_logits", shape=(self.n_states,), initializer="zeros")
            self.transition_logits = self.add_weight(
                name="transition_logits", shape=(self.n_states, self.n_states), initializer=self_loops
            )
        if self.end_potential:
            self.end_logits = self.add_weight(name="end_logits", shape=(self.n_states,), initializer="zeros")
        super().build(input_shape)

    def _add_coordinates(self, name: str, logits_initializer: Any, keep: np.ndarray) -> keras.Variable:
        """Create one weight of square-root coordinates, shaped like ``keep``.

        :param name: The variable's name.
        :param logits_initializer: Initializer of the logits whose softmax the weight starts at.
        :param keep: Boolean array, True for an allowed entry; the others start at exactly 0.
        :return: The new variable, constrained to the sphere of ``coordinate_radius``.
        """
        return self.add_weight(
            name=name,
            shape=keep.shape,
            initializer=SquareRootSimplexInitializer(logits_initializer, radius=self.coordinate_radius, keep=keep),
            constraint=SphereConstraint(self.coordinate_radius),
            autocast=False,
        )

    @property
    def returns_log_end(self) -> bool:
        """Whether :meth:`call` returns ``log_end`` as a third output."""
        return self.end_potential or self.allowed_ends is not None

    def _log_end(self, batch_zeros: keras.KerasTensor) -> keras.KerasTensor:
        """Return the end potentials, batched: masked by selection like the other logits.

        :param batch_zeros: ``(B, 1)`` zeros in the accumulation dtype.
        :return: ``(B, K)`` in the accumulation dtype.
        """
        logits = self.end_logits if self.end_potential else keras.ops.zeros((self.n_states,), dtype=self.compute_dtype)
        sentinel = keras.ops.full_like(logits, mask_sentinel(self.compute_dtype))
        masked = keras.ops.where(keras.ops.convert_to_tensor(self._end_keep), logits, sentinel)
        return batch_zeros + keras.ops.cast(masked, batch_zeros.dtype)

    def _normalize(self, pi_logits: keras.KerasTensor, transition_logits: keras.KerasTensor) -> Tuple:
        """Mask forbidden entries, then log-normalize in the accumulation dtype.

        :param pi_logits: ``(K,)`` logits in the compute dtype, or coordinates in the
            variable dtype under ``square_root``.
        :param transition_logits: ``(..., K, K)``, likewise.
        :return: ``(log_pi (K,), log_A (..., K, K))`` in the accumulation dtype.
        """
        start_keep = keras.ops.convert_to_tensor(self._start_keep)
        transition_keep = keras.ops.convert_to_tensor(self._transition_keep)
        if self.parameterization == "square_root":
            # Cast first: the map and its mask sentinel then run in the accumulation dtype.
            accum = accumulation_dtype(self.compute_dtype)
            return (
                log_square_root_simplex(keras.ops.cast(pi_logits, accum), logit_mask=start_keep),
                log_square_root_simplex(keras.ops.cast(transition_logits, accum), logit_mask=transition_keep),
            )
        sentinel = mask_sentinel(self.compute_dtype)
        pi_logits = keras.ops.where(start_keep, pi_logits, keras.ops.full_like(pi_logits, sentinel))
        transition_logits = keras.ops.where(
            transition_keep, transition_logits, keras.ops.full_like(transition_logits, sentinel)
        )
        # DECISION plan-2026-10-13T192257-1bb3bf1f/D-010: mask in the compute dtype with
        # mask_sentinel (finite there), THEN cast to the accumulation dtype and normalize.
        # Do NOT write ``logits + (1 - keep) * -1e9``: under mixed_float16 the -1e9 is -inf
        # and 0 * -inf turns every allowed entry into NaN. Do NOT log_softmax in float16:
        # the log-probabilities feed a log-space recursion that accumulates.
        accum = accumulation_dtype(self.compute_dtype)
        log_pi = keras.ops.log_softmax(keras.ops.cast(pi_logits, accum), axis=-1)
        log_A = keras.ops.log_softmax(keras.ops.cast(transition_logits, accum), axis=-1)
        return log_pi, log_A

    def call(self, inputs: keras.KerasTensor, training: Optional[bool] = None) -> Tuple:
        """Return the initial and transition log-probabilities, batched.

        :param inputs: Any ``(B, T, ...)`` tensor; only its batch and time axes are read.
        :param training: Unused; accepted for a uniform call signature.
        :return: ``(log_pi (B, K), log_A (B, T, K, K))`` in the accumulation dtype, then
            ``log_end (B, K)`` when :attr:`returns_log_end` is true.
        """
        log_pi, log_A = self._normalize(self.pi_logits, self.transition_logits)
        zeros = _batch_time_zeros(inputs, log_A.dtype)
        if self.returns_log_end:
            return zeros[:, 0, None] + log_pi, zeros[:, :, None, None] + log_A, self._log_end(zeros[:, 0, None])
        return zeros[:, 0, None] + log_pi, zeros[:, :, None, None] + log_A

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple:
        """Return ``((B, K), (B, T, K, K))`` from the stored config.

        :param input_shape: ``(B, T, ...)``.
        :return: The two output shapes, or three when :attr:`returns_log_end` is true.
        """
        batch, steps = input_shape[0], input_shape[1]
        shapes = (batch, self.n_states), (batch, steps, self.n_states, self.n_states)
        return shapes + ((batch, self.n_states),) if self.returns_log_end else shapes

    def get_config(self) -> dict:
        """Return every constructor argument.

        :return: The layer config.
        """
        config = super().get_config()
        config.update(
            {
                "n_states": self.n_states,
                "topology": self.topology,
                "band_width": self.band_width,
                "self_loop_init": self.self_loop_init,
                "allowed_transitions": self.allowed_transitions,
                "allowed_starts": self.allowed_starts,
                "allowed_ends": self.allowed_ends,
                "end_potential": self.end_potential,
                "parameterization": self.parameterization,
                "coordinate_radius": self.coordinate_radius,
            }
        )
        return config


@register_dl_technique("dl_techniques.models.neural_hmm.transitions")
class InputDependentTransition(StaticTransition):
    """Per-step transition matrices driven by a context.

    ``log_A[:, t] = log_softmax(where(keep, transition_logits + W h_t, sentinel))``, where
    ``W`` is a zero-initialized, bias-free projection of the ``(B, T, H)`` context to
    ``K * K`` offsets (the static logits already carry the constant term). At
    initialization every step equals the static matrix; the context only matters once the
    gradient moves ``W``. ``log_pi`` does not depend on the context.

    :param n_states: Number of hidden states ``K``; positive.
    :param topology: One of ``ergodic``, ``left_to_right``, ``banded``.
    :param band_width: Largest forward skip under ``banded``; non-negative.
    :param self_loop_init: Initial diagonal of the static transition logits.
    :param allowed_transitions: See :class:`StaticTransition`.
    :param allowed_starts: See :class:`StaticTransition`.
    :param allowed_ends: See :class:`StaticTransition`.
    :param end_potential: See :class:`StaticTransition`.
    :param parameterization: Only ``softmax``. ``square_root`` is refused: the logits here
        are a weight plus a network output, not a free weight.
    :param coordinate_radius: Only the default 2.0; see :class:`StaticTransition`.
    :param kwargs: Base ``keras.layers.Layer`` arguments.
    :raises ValueError: If ``parameterization`` is ``square_root``; otherwise see
        :class:`StaticTransition`.
    """

    def __init__(
        self,
        n_states: int,
        topology: str = "ergodic",
        band_width: int = 1,
        self_loop_init: float = 2.0,
        allowed_transitions: Optional[Sequence] = None,
        allowed_starts: Optional[Sequence] = None,
        allowed_ends: Optional[Sequence] = None,
        end_potential: bool = False,
        parameterization: str = "softmax",
        coordinate_radius: float = 2.0,
        **kwargs: Any,
    ) -> None:
        if parameterization == "square_root":
            raise ValueError(
                "InputDependentTransition does not support parameterization='square_root': its "
                "transition logits are a weight plus a projection of the context, and square-root "
                "coordinates apply to a free weight only. Use StaticTransition."
            )
        super().__init__(
            n_states, topology, band_width, self_loop_init, allowed_transitions, allowed_starts, allowed_ends,
            end_potential, parameterization=parameterization, coordinate_radius=coordinate_radius, **kwargs,
        )
        self.context_projection = keras.layers.Dense(
            n_states * n_states, use_bias=False, kernel_initializer="zeros", name="context_projection"
        )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the static logits and build the context projection.

        :param input_shape: Context shape ``(B, T, H)``.
        :raises ValueError: If the context is not rank 3.
        """
        if len(input_shape) != 3:
            raise ValueError(f"Expected a context of shape (batch, time, features), got {tuple(input_shape)}.")
        self.context_projection.build(input_shape)
        super().build(input_shape)

    def call(self, inputs: keras.KerasTensor, training: Optional[bool] = None) -> Tuple:
        """Return the initial and the per-step transition log-probabilities.

        :param inputs: Context ``(B, T, H)``.
        :param training: Forwarded to the context projection.
        :return: ``(log_pi (B, K), log_A (B, T, K, K))`` in the accumulation dtype, then
            ``log_end (B, K)`` when :attr:`returns_log_end` is true.
        """
        offset = self.context_projection(inputs, training=training)
        shape = keras.ops.shape(offset)
        offset = keras.ops.reshape(offset, (shape[0], shape[1], self.n_states, self.n_states))
        log_pi, log_A = self._normalize(self.pi_logits, self.transition_logits + offset)
        zeros = _batch_time_zeros(inputs, log_pi.dtype)
        if self.returns_log_end:
            return zeros[:, 0, None] + log_pi, log_A, self._log_end(zeros[:, 0, None])
        return zeros[:, 0, None] + log_pi, log_A
