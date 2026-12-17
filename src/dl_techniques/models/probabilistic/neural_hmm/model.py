"""
A Neural Hidden Markov Model: a K-state HMM whose initial distribution, transitions and
emissions are produced by neural layers, trained by exact maximum likelihood through the
forward algorithm. :class:`NeuralHMM` composes four parts, each its own module:

- an optional sequence encoder (:class:`~.encoders.NeuralHMMEncoder`) that turns the
  observations, or an exogenous input ``u`` when ``input_dim`` is set, into a per-step
  context ``h``;
- a transition layer (:class:`~.transitions.StaticTransition`, or
  :class:`~.transitions.InputDependentTransition` reading ``h``) giving ``log pi`` and
  ``log A``;
- an emission layer: :class:`~.emissions.GenerativeEmission` (a normalized density
  ``log p(x_t | z_t = k)``, optionally reading ``h``) or
  :class:`~.emissions.DiscriminativeEmission` (CRF potentials read from ``h``);
- exact inference (:mod:`.inference`): the forward algorithm for the loss, Viterbi
  decoding and forward-backward posteriors.

.. code-block:: text

    {"obs", "mask"}
        │
        ├─ categorical and an encoder: Embedding(vocab_size, hidden_dim)
        ├─ generative: shift right one step (step t sees x_{<t})
        ▼
    NeuralHMMEncoder ── h (B, T, hidden_dim)       built only when something reads h
        │
        ├──► transition ──► log_pi (B, K), log_A (B, T, K, K)
        └──► emission   ──► log_emit (B, T, K)
                                │
    compute_loss: forward algorithm (generative: -log p(x); discriminative:
    log Z - score(gold path)), per valid step

``call`` returns the three log-potentials on one batched shape; ``log_A[:, t]`` is the
transition INTO step ``t`` and its ``t = 0`` slot is never read. Every output is in float32
(float64 under a float64 policy), also under ``mixed_float16``: the encoder and the heads run
in the compute dtype, and the log-space math does not.

**Modes.** ``generative`` maximizes ``log p(x)`` without labels; the encoder is causal and
reads the input shifted right by one step, so the emission of ``x_t`` is conditioned on
``x_{<t}`` only. ``discriminative`` is a linear-chain CRF trained on integer state labels,
``log p(y | x) = score(y) - log Z``; its encoder is non-causal and reads the whole sequence.

**Exogenous inputs.** With ``input_dim`` set the inputs are ``{"obs", "inputs", "mask"}``,
the encoder reads ``u_{<=t}`` instead of the observations, and the model is
``p(x | u)``: an input-output HMM.

**Padding.** ``mask`` marks a contiguous valid prefix (right padding). A padded step
contributes nothing, so the loss of a padded sequence equals that of the truncated one.

**Training.** Stock ``fit()``: the loss is this class's ``compute_loss`` override, and
``compile(loss=...)`` is ignored. ``sample_weight`` weights whole sequences.

**Variants.** :attr:`NeuralHMM.MODEL_VARIANTS` holds six presets, each with every built
component live. No pretrained weights are distributed; ``pretrained=True`` raises
``NotImplementedError``.

References:
    - Tran, Bisk, Vaswani, Marcu and Knight, 2016. Unsupervised Neural Hidden Markov
      Models. Proceedings of the Workshop on Structured Prediction for NLP.
      (https://arxiv.org/abs/1609.09007)
    - Bengio and Frasconi, 1995. An Input Output HMM Architecture. Advances in Neural
      Information Processing Systems 7, pp. 427-434.
    - Rabiner, 1989. A Tutorial on Hidden Markov Models and Selected Applications in
      Speech Recognition. Proceedings of the IEEE 77(2), pp. 257-286.
    - Lample, Ballesteros, Subramanian, Kawakami and Dyer, 2016. Neural Architectures for
      Named Entity Recognition. NAACL-HLT. (https://arxiv.org/abs/1603.01360)
"""

import inspect
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import keras

# ---------------------------------------------------------------------
# Local Imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import require_finite
from dl_techniques.utils.dtype_policy import mask_sentinel
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.logger import logger

from . import inference
from .emissions import OBS_TYPES, DiscriminativeEmission, GenerativeEmission
from .encoders import ARGUMENT_READERS, ENCODER_TYPES, NeuralHMMEncoder
from .inference import LogSpaceOutputSpec
from .transitions import PARAMETERIZATIONS, InputDependentTransition, StaticTransition

# ---------------------------------------------------------------------

#: Training regimes :class:`NeuralHMM` accepts.
MODES: Tuple[str, ...] = ("generative", "discriminative")

#: Whether the generative emission also reads the encoder context.
EMISSION_CONTEXTS: Tuple[str, ...] = ("none", "autoregressive")

#: Transition layer types.
TRANSITIONS: Tuple[str, ...] = ("static", "input_dependent")

#: Presets that are meaningless without an exogenous input: ``input_dim`` is required.
_VARIANTS_NEEDING_INPUT_DIM: Tuple[str, ...] = ("io-hmm",)

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.models.neural_hmm.model")
class NeuralHMM(LogSpaceOutputSpec, keras.Model):
    """A Neural HMM over right-padded sequences, generative or discriminative.

    The encoder is built only when something reads its context: an autoregressive
    emission, input-dependent transitions, or the discriminative mode. Otherwise
    ``self.encoder`` is ``None`` and every argument read only by the encoder is unused.

    An argument the configuration does not read must keep its default:
    :meth:`unread_arguments` names those arguments (the encoder's without an encoder, the
    other encoder types' with one, ``band_width`` off ``banded``, ``min_scale`` for a
    categorical or discriminative emission, ``state_emb_dim`` in discriminative mode,
    ``transition_coordinate_radius`` under ``transition_parameterization='softmax'``), and
    a non-default value for one raises ``ValueError`` rather than being ignored.

    :param n_states: Number of hidden states ``K``; at least 2 in every configuration
        (with one, the initial and transition distributions are constants that never
        train, so ``ValueError``).
    :param mode: ``generative`` (unsupervised, maximizes ``log p(x)``) or
        ``discriminative`` (a linear-chain CRF trained on state labels).
    :param obs_type: ``gaussian`` (real ``(B, T, obs_dim)``), ``poisson`` (counts
        ``(B, T, obs_dim)``) or ``categorical`` (symbols ``(B, T)`` in ``[0, vocab_size)``).
    :param obs_dim: Feature count of a ``gaussian`` or ``poisson`` observation; required
        for those and must be ``None`` for ``categorical``.
    :param vocab_size: Symbol count of a ``categorical`` observation; required for it and
        must be ``None`` otherwise.
    :param emission_context: ``none``, or ``autoregressive`` (the generative emission also
        reads ``h_t``, built from ``x_{<t}``). Must be ``none`` in discriminative mode.
    :param transition: ``static``, or ``input_dependent`` (per-step transitions from ``h``:
        Tran et al.'s context transitions, or an input-output HMM when ``input_dim`` is set).
    :param topology: ``ergodic``, ``left_to_right`` or ``banded``.
    :param band_width: Largest forward skip under ``banded``; non-negative.
    :param self_loop_init: Initial diagonal of the transition logits.
    :param min_scale: Floor of the Gaussian scale and the Poisson rate (generative only).
    :param hidden_dim: Width of the encoder, the observation embedding and the emission
        head; positive.
    :param state_emb_dim: Width of the learned state embeddings of the generative
        emission; positive.
    :param encoder_type: ``mlp``, ``transformer``, ``lstm``, ``gru`` or ``conv``.
    :param num_layers: Encoder blocks or stacked recurrent layers; positive.
    :param num_heads: Attention heads of the ``transformer`` encoder; positive.
    :param intermediate_size: Feed-forward width inside the ``mlp``/``transformer``
        encoder; positive.
    :param max_seq_len: Longest sequence the ``transformer`` encoder's learned position
        table covers; positive.
    :param kernel_size: Convolution width of the ``conv`` encoder; positive.
    :param ffn_type: Feed-forward type of the ``transformer`` encoder's blocks (see
        :func:`dl_techniques.layers.ffn.factory.create_ffn_layer`); read only when
        ``encoder_type='transformer'`` and an encoder is built. The generative emission
        head is always an ``mlp`` block and does not read it.
    :param normalization_type: Normalization type inside the encoder.
    :param dropout_rate: Encoder dropout in ``[0, 1)``.
    :param attention_dropout_rate: Attention-probability dropout of the ``transformer``
        encoder, in ``[0, 1)``.
    :param input_dim: Feature count of an exogenous input ``inputs`` of shape
        ``(B, T, input_dim)``, which the encoder then reads instead of the observations;
        positive, or ``None`` for no such input. Generative mode with an encoder only.
    :param allowed_transitions: Optional ``(K, K)`` nested booleans, rows the source: the
        transitions allowed on top of ``topology``, for structural constraints such as BIO
        tagging. Every state needs an allowed destination.
    :param allowed_starts: Optional ``(K,)`` nested booleans: the allowed start states, on
        top of ``topology``.
    :param allowed_ends: Optional ``(K,)`` nested booleans: the states a sequence may end in.
        In generative mode the likelihood is then ``log p(x, z_last in ends)``, which sums to
        less than 1 over ``x``.
    :param end_potential: Learn a logit per end state, as a CRF's END tag does.
        Discriminative mode only: in generative mode it would break the normalization.
    :param transition_parameterization: How the initial distribution and the transition
        rows are stored: ``softmax`` (logits) or ``square_root`` (square-root simplex
        coordinates ``u``, read as ``u**2 / sum(u**2)``). ``square_root`` needs
        ``transition='static'``: input-dependent logits are a network output, not a free
        weight. Both start at the same distributions. See
        :class:`~.transitions.StaticTransition`.
    :param transition_coordinate_radius: L2 norm of every row of coordinates under
        ``square_root``; finite and positive. It acts as the learning rate of those
        weights: under Adam, radius ``r`` at learning rate ``lr`` behaves as radius 2 at
        ``lr * 2 / r``. Not read under ``softmax``.
    :param kwargs: Base ``keras.Model`` arguments.
    :raises ValueError: If an argument is out of range, unknown, missing for the
        ``obs_type``, the combination is invalid, or an argument the configuration does
        not read has a non-default value.
    """

    # Each preset carries only the structural choices; the caller supplies the data
    # shape (n_states, obs_type, obs_dim or vocab_size). Every component a preset builds
    # is read by the forward pass, so every built weight trains (D-005).
    MODEL_VARIANTS: Dict[str, Dict[str, Any]] = {
        # Tran et al., 2016 (arXiv:1609.09007): emissions from learned state embeddings
        # through a feed-forward head; static transitions; no encoder.
        "neural-hmm": {
            "mode": "generative",
            "emission_context": "none",
            "transition": "static",
            "topology": "ergodic",
        },
        # Tran et al., 2016, with the emission also conditioned on the observed history
        # x_{<t} through a causal LSTM. An extension of this package: the paper's context
        # drives the transitions (context-transition-hmm below), not the emission.
        "autoregressive-neural-hmm": {
            "mode": "generative",
            "emission_context": "autoregressive",
            "transition": "static",
            "topology": "ergodic",
            "encoder_type": "lstm",
        },
        # Tran et al., 2016, section 6: the transition into step t is driven by a causal
        # summary of the observations x_{<t}. The paper's summary is an LSTM; this preset
        # uses a causal conv, and encoder_type="lstm" gives the paper's.
        "context-transition-hmm": {
            "mode": "generative",
            "emission_context": "none",
            "transition": "input_dependent",
            "topology": "ergodic",
            "encoder_type": "conv",
        },
        # Bengio and Frasconi, 1995 (NIPS 7, pp. 427-434): an input-output HMM, p(x | u),
        # whose transition into step t is driven by an exogenous input u_{<=t} (causal
        # conv). Needs input_dim.
        "io-hmm": {
            "mode": "generative",
            "emission_context": "none",
            "transition": "input_dependent",
            "topology": "ergodic",
            "encoder_type": "conv",
        },
        # Rabiner, 1989, left-to-right models: a banded chain that only stays or moves one
        # state forward, with emissions conditioned on x_{<t} by a causal transformer.
        "left-to-right-segmenter": {
            "mode": "generative",
            "emission_context": "autoregressive",
            "transition": "static",
            "topology": "banded",
            "band_width": 1,
            "encoder_type": "transformer",
        },
        # Lample et al., 2016 (arXiv:1603.01360): a linear-chain CRF over neural potentials.
        # The paper's encoder is a BiLSTM; this preset uses a non-causal transformer.
        "neural-crf-tagger": {
            "mode": "discriminative",
            "emission_context": "none",
            "transition": "static",
            "topology": "ergodic",
            "encoder_type": "transformer",
        },
    }

    def __init__(
        self,
        n_states: int,
        mode: str = "generative",
        obs_type: str = "gaussian",
        obs_dim: Optional[int] = None,
        vocab_size: Optional[int] = None,
        emission_context: str = "none",
        transition: str = "static",
        topology: str = "ergodic",
        band_width: int = 1,
        self_loop_init: float = 2.0,
        min_scale: float = 1e-3,
        hidden_dim: int = 64,
        state_emb_dim: int = 16,
        encoder_type: str = "lstm",
        num_layers: int = 2,
        num_heads: int = 4,
        intermediate_size: int = 128,
        max_seq_len: int = 512,
        kernel_size: int = 3,
        ffn_type: str = "mlp",
        normalization_type: str = "layer_norm",
        dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        input_dim: Optional[int] = None,
        allowed_transitions: Optional[Sequence] = None,
        allowed_starts: Optional[Sequence] = None,
        allowed_ends: Optional[Sequence] = None,
        end_potential: bool = False,
        transition_parameterization: str = "softmax",
        transition_coordinate_radius: float = 2.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        for name, value, allowed in (
            ("mode", mode, MODES),
            ("obs_type", obs_type, OBS_TYPES),
            ("emission_context", emission_context, EMISSION_CONTEXTS),
            ("transition", transition, TRANSITIONS),
            ("encoder_type", encoder_type, ENCODER_TYPES),
            ("transition_parameterization", transition_parameterization, PARAMETERIZATIONS),
        ):
            if value not in allowed:
                raise ValueError(f"Unknown {name} '{value}'. Available: {list(allowed)}.")
        transition_coordinate_radius = require_finite(
            "transition_coordinate_radius", transition_coordinate_radius, positive=True
        )
        # DECISION plan-2026-12-16T123229-904e59a9/D-001
        # An explicit refusal. Do NOT turn it into an ``unread_arguments`` entry for
        # ``transition_parameterization``: ``from_config`` resets unread values to their
        # default, so a config asking for square_root would load as a softmax model with
        # only a warning. See decisions.md D-001 (refuse, no weaker variant).
        if transition == "input_dependent" and transition_parameterization == "square_root":
            raise ValueError(
                "transition_parameterization='square_root' needs transition='static': input-dependent "
                "transition logits are a weight plus a projection of the context, and square-root "
                "coordinates apply to a free weight only. Use transition='static', or leave "
                "transition_parameterization at 'softmax'."
            )
        if obs_type == "categorical":
            if vocab_size is None or vocab_size <= 0 or obs_dim is not None:
                raise ValueError(
                    f"obs_type='categorical' needs a positive vocab_size and obs_dim=None, "
                    f"got vocab_size={vocab_size}, obs_dim={obs_dim}."
                )
        elif obs_dim is None or obs_dim <= 0 or vocab_size is not None:
            raise ValueError(
                f"obs_type='{obs_type}' needs a positive obs_dim and vocab_size=None, "
                f"got obs_dim={obs_dim}, vocab_size={vocab_size}."
            )
        if end_potential and mode != "discriminative":
            raise ValueError(
                "end_potential=True needs mode='discriminative': a learned end potential would "
                "break a generative model's normalization. Use allowed_ends for a hard constraint."
            )
        if mode == "discriminative" and emission_context != "none":
            raise ValueError(
                f"mode='discriminative' scores states from the encoder context already; "
                f"emission_context must be 'none', got '{emission_context}'."
            )
        # DECISION plan-2026-10-13T192257-1bb3bf1f/D-029: refuse n_states < 2 for EVERY
        # configuration. Do NOT go back to a per-setting list of exceptions (D-028 refused only
        # input_dependent and discriminative): at one state pi_logits and transition_logits
        # feed a softmax over one entry, so they are constants in every configuration, and a
        # one-state model is a constant-transition density model, not an HMM.
        if n_states < 2:
            raise ValueError(
                f"n_states={n_states} is refused: an HMM needs at least two states; with one, the "
                f"initial and transition distributions are constants that never train. Use "
                f"n_states >= 2."
            )

        self.n_states = n_states
        self.mode = mode
        self.obs_type = obs_type
        self.obs_dim = obs_dim
        self.vocab_size = vocab_size
        self.emission_context = emission_context
        self.transition_type = transition
        self.topology = topology
        self.band_width = band_width
        self.self_loop_init = self_loop_init
        self.min_scale = min_scale
        self.hidden_dim = hidden_dim
        self.state_emb_dim = state_emb_dim
        self.encoder_type = encoder_type
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.intermediate_size = intermediate_size
        self.max_seq_len = max_seq_len
        self.kernel_size = kernel_size
        self.ffn_type = ffn_type
        self.normalization_type = normalization_type
        self.dropout_rate = dropout_rate
        self.attention_dropout_rate = attention_dropout_rate
        self.input_dim = input_dim
        self.allowed_transitions = allowed_transitions
        self.allowed_starts = allowed_starts
        self.allowed_ends = allowed_ends
        self.end_potential = end_potential
        self.transition_parameterization = transition_parameterization
        self.transition_coordinate_radius = transition_coordinate_radius

        if input_dim is not None and input_dim <= 0:
            raise ValueError(f"input_dim must be positive or None, got {input_dim}.")
        arguments = self._arguments()
        defaults = self._argument_defaults()
        # DECISION plan-2026-10-13T192257-1bb3bf1f/D-025: refuse a NON-DEFAULT value for an
        # argument this configuration never reads. Do NOT ignore it silently (a caller who
        # sets num_heads on an lstm model believes it took effect), and do NOT refuse a
        # DEFAULT value: get_config returns every argument, so from_config must accept them.
        ignored = {
            name: reason for name, reason in self.unread_arguments(arguments).items()
            if arguments[name] != defaults[name]
        }
        if ignored:
            details = "; ".join(
                f"{name}={arguments[name]!r} (default {defaults[name]!r}): {reason}"
                for name, reason in sorted(ignored.items())
            )
            raise ValueError(
                f"These arguments would be ignored by this configuration: {details}. Leave them "
                f"at their defaults, or pick a configuration that reads them."
            )

        generative = mode == "generative"
        reads_context = emission_context == "autoregressive"
        # DECISION plan-2026-10-13T192257-1bb3bf1f/D-005: build the encoder ONLY when its
        # context is read. Do NOT build it unconditionally "for a uniform architecture": in
        # the default configuration nothing reads h, so every encoder weight would be saved,
        # counted and never receive a gradient (the old package's default variant did this).
        self.encoder = None
        self.obs_embedding = None
        if self._builds_encoder(arguments):
            self.encoder = NeuralHMMEncoder(
                encoder_type,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                causal=generative,
                num_heads=num_heads,
                intermediate_size=intermediate_size,
                max_seq_len=max_seq_len,
                kernel_size=kernel_size,
                ffn_type=ffn_type,
                normalization_type=normalization_type,
                dropout_rate=dropout_rate,
                attention_dropout_rate=attention_dropout_rate,
                name="encoder",
            )
            if obs_type == "categorical" and input_dim is None:
                self.obs_embedding = keras.layers.Embedding(vocab_size, hidden_dim, name="obs_embedding")

        transition_class = InputDependentTransition if transition == "input_dependent" else StaticTransition
        self.transition = transition_class(
            n_states,
            topology=topology,
            band_width=band_width,
            self_loop_init=self_loop_init,
            allowed_transitions=allowed_transitions,
            allowed_starts=allowed_starts,
            allowed_ends=allowed_ends,
            end_potential=end_potential,
            parameterization=transition_parameterization,
            coordinate_radius=transition_coordinate_radius,
            name="transition",
        )
        if generative:
            self.emission = GenerativeEmission(
                n_states,
                obs_type,
                obs_dim=obs_dim,
                vocab_size=vocab_size,
                state_emb_dim=state_emb_dim,
                hidden_dim=hidden_dim,
                context_dim=hidden_dim if reads_context else 0,
                min_scale=min_scale,
                name="emission",
            )
        else:
            self.emission = DiscriminativeEmission(n_states, name="emission")

        logger.info(
            f"NeuralHMM: mode={mode}, n_states={n_states}, obs_type={obs_type}, "
            f"transition={transition}, topology={topology}, emission_context={emission_context}, "
            f"encoder={encoder_type if self.encoder is not None else None}"
        )

    # -----------------------------------------------------------------
    # Build and forward
    # -----------------------------------------------------------------

    def build(self, input_shape: Dict[str, Tuple[Optional[int], ...]]) -> None:
        """Build every sublayer in computational order.

        :param input_shape: ``{"obs": (B, T) or (B, T, obs_dim), "mask": (B, T)}``; the
            ``mask`` entry is optional. With ``input_dim`` set it also holds
            ``"inputs": (B, T, input_dim)``.
        :raises ValueError: If ``input_shape`` is not a dict with an ``obs`` entry of the
            rank the ``obs_type`` needs, or the ``inputs`` entry disagrees with ``input_dim``.
        """
        if not isinstance(input_shape, dict) or "obs" not in input_shape:
            raise ValueError(f"NeuralHMM expects inputs {{'obs', 'mask'}}, got shape {input_shape}.")
        obs_shape = tuple(input_shape["obs"])
        expected_rank = 2 if self.obs_type == "categorical" else 3
        if len(obs_shape) != expected_rank:
            raise ValueError(
                f"obs_type='{self.obs_type}' expects observations of rank {expected_rank}, got {obs_shape}."
            )
        batch, steps = obs_shape[0], obs_shape[1]
        context_shape = (batch, steps, self.hidden_dim)
        if self.input_dim is None and "inputs" in input_shape:
            raise ValueError("Got an 'inputs' entry but input_dim=None, so nothing would read it.")
        if self.input_dim is not None:
            inputs_shape = tuple(input_shape.get("inputs", ()))
            if len(inputs_shape) != 3 or inputs_shape[-1] not in (None, self.input_dim):
                raise ValueError(
                    f"input_dim={self.input_dim} expects inputs['inputs'] of shape "
                    f"(batch, time, {self.input_dim}), got {inputs_shape or 'no such entry'}."
                )
        if self.encoder is not None:
            features_shape = obs_shape if self.input_dim is None else inputs_shape
            if self.obs_embedding is not None:
                self.obs_embedding.build((batch, steps))
                features_shape = context_shape
            self.encoder.build(features_shape)
        self.transition.build(context_shape if self.transition_type == "input_dependent" else obs_shape)
        if self.mode == "generative":
            self.emission.build(obs_shape, context_shape if self.emission_context == "autoregressive" else None)
        else:
            self.emission.build(context_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: Dict[str, keras.KerasTensor],
        training: Optional[bool] = None,
    ) -> Dict[str, keras.KerasTensor]:
        """Return the HMM's log-potentials for every sequence.

        :param inputs: ``{"obs", "mask"}``. ``obs`` is ``(B, T)`` integer symbols
            (``categorical``) or ``(B, T, obs_dim)`` floats; ``mask`` is ``(B, T)``,
            nonzero at valid steps, a contiguous valid prefix. Without ``mask`` every
            step is valid. Padded content may hold anything, including NaN or ``-1``.
            With ``input_dim`` set, also ``"inputs"``: ``(B, T, input_dim)`` floats.
        :param training: Forwarded to every sublayer.
        :return: ``{"log_pi": (B, K), "log_A": (B, T, K, K), "log_emit": (B, T, K)}`` in the
            accumulation dtype (float32 under float32 and mixed precision), plus
            ``"log_end": (B, K)`` with ``allowed_ends`` or ``end_potential`` set.
        """
        obs, valid = self._observations(inputs)
        context = self._context(inputs, obs, valid, training)

        transition_input = context if self.transition_type == "input_dependent" else obs
        transition_outputs = self.transition(transition_input, training=training)
        if self.mode == "generative":
            emission_context = context if self.emission_context == "autoregressive" else None
            log_emit = self.emission(obs, emission_context, training=training)
        else:
            log_emit = self.emission(context, training=training)
        outputs = {"log_pi": transition_outputs[0], "log_A": transition_outputs[1], "log_emit": log_emit}
        if self.transition.returns_log_end:
            outputs["log_end"] = transition_outputs[2]
        return outputs

    def _context(
        self,
        inputs: Dict[str, keras.KerasTensor],
        obs: keras.KerasTensor,
        valid: keras.KerasTensor,
        training: Optional[bool],
    ) -> Optional[keras.KerasTensor]:
        """Return the encoder context ``h``, shared by :meth:`call` and :meth:`emission_parameters`.

        :param inputs: The :meth:`call` inputs, read for ``"inputs"`` when ``input_dim`` is set.
        :param obs: Neutralized observations from :meth:`_observations`.
        :param valid: ``(B, T)`` boolean mask from :meth:`_observations`.
        :param training: Forwarded to the encoder.
        :return: ``(B, T, hidden_dim)``, or ``None`` when no encoder is built.
        """
        # DECISION plan-2026-12-16T123229-904e59a9/D-022
        # Do NOT reorder, split or "simplify" the operations below, and do NOT give
        # emission_parameters its own copy: call runs this path too, and the move out of
        # call kept its outputs bit-identical only because no operation changed places.
        # A reordering changes float rounding in every trained model's log-potentials; the
        # same holds for GenerativeEmission._head_output and _named_parameters. See decisions.md D-022.
        context = None
        if self.input_dim is not None and self.encoder is not None:
            # DECISION plan-2026-10-30T000000-neuralhmm/D-002: an exogenous input is NOT
            # shifted. The model is p(x | u), so u is conditioned on, never scored, and
            # h_t may read u_t: the D-022 shift exists only to keep x_t out of its own
            # parameters. Do NOT shift it "for consistency": the transition into t would
            # then miss the input at t, which is the one an input-output HMM acts on.
            context = self.encoder(keras.ops.cast(inputs["inputs"], self.compute_dtype), mask=valid, training=training)
        elif self.encoder is not None:
            features = self._features(obs, valid)
            if self.mode == "generative":
                # DECISION plan-2026-10-13T192257-1bb3bf1f/D-022: this one-step right shift
                # is what makes generative mode a likelihood: h_t, which parameterizes the
                # emission of x_t and the transition into t, reads x_{<t} only. Do NOT
                # remove it or move it after the encoder: the causal encoder alone gives
                # h_t = f(x_{<=t}), and a no-shift mutant measured sum_x p(x) = 1.174 while
                # every other test stayed green. Guarded by test_model.py's
                # test_the_generative_model_is_a_normalized_distribution and
                # test_the_generative_potentials_read_only_the_past.
                # Shift right by one step AFTER the embedding, so that the zero start
                # vector is not the embedding of a real symbol (token 0 is one).
                features = keras.ops.concatenate([keras.ops.zeros_like(features[:, :1]), features[:, :-1]], axis=1)
            context = self.encoder(features, mask=valid, training=training)
        return context

    def _observations(self, inputs: Dict[str, keras.KerasTensor]) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Return the observations with padded steps neutralized, and the boolean mask.

        Padded float steps become 0 and padded symbols ``-1`` (which the categorical
        emission scores a neutral 0; inference never reads a padded step either way).
        The inference functions ignore padded steps, but a NaN there would still reach
        the weights' gradients, since ``where`` passes ``0 * NaN`` back through the branch
        it did not select.

        :param inputs: ``{"obs", "mask"}``.
        :return: ``(obs, valid)``, ``valid`` a ``(B, T)`` boolean tensor.
        """
        obs = inputs["obs"]
        mask = inputs.get("mask")
        if self.obs_type == "categorical":
            obs = keras.ops.cast(obs, "int32")
            valid = keras.ops.ones_like(obs, dtype="bool") if mask is None else keras.ops.cast(mask, "bool")
            return keras.ops.where(valid, obs, keras.ops.full_like(obs, -1)), valid
        valid = (
            keras.ops.ones_like(obs[:, :, 0], dtype="bool") if mask is None else keras.ops.cast(mask, "bool")
        )
        return keras.ops.where(valid[:, :, None], obs, keras.ops.zeros_like(obs)), valid

    def _features(self, obs: keras.KerasTensor, valid: keras.KerasTensor) -> keras.KerasTensor:
        """Return the encoder input: embedded symbols, or the observations themselves.

        :param obs: Neutralized observations from :meth:`_observations`.
        :param valid: ``(B, T)`` boolean mask.
        :return: ``(B, T, hidden_dim)`` for ``categorical``, else ``(B, T, obs_dim)``.
        """
        if self.obs_embedding is None:
            return obs
        in_range = keras.ops.logical_and(valid, keras.ops.logical_and(obs >= 0, obs < self.vocab_size))
        return self.obs_embedding(keras.ops.where(in_range, obs, keras.ops.zeros_like(obs)))

    # -----------------------------------------------------------------
    # Loss and inference helpers
    # -----------------------------------------------------------------

    def _valid_mask(self, inputs: Dict[str, Any], log_emit: keras.KerasTensor) -> keras.KerasTensor:
        """Return the ``(B, T)`` float mask of ``inputs`` (all ones when it has none).

        :param inputs: ``{"obs", "mask"}``.
        :param log_emit: ``(B, T, K)`` model output, read for its shape and dtype only.
        :return: ``(B, T)`` mask, 1.0 at valid steps.
        """
        mask = inputs.get("mask")
        if mask is None:
            return keras.ops.ones_like(log_emit[:, :, 0])
        return keras.ops.cast(keras.ops.cast(mask, "bool"), log_emit.dtype)

    def _out_of_range_symbol_penalty(self, inputs: Dict[str, Any], mask: keras.KerasTensor) -> keras.KerasTensor:
        """Return ``mask_sentinel`` times the count of valid steps holding a bad symbol.

        A bad symbol is a ``categorical`` one outside ``[0, vocab_size)``. Both modes read
        it silently: the generative emission scores it a neutral 0 (an uninformative step)
        and the embedding maps it to token 0. This term, added to the sequence
        log-likelihood OUTSIDE the forward pass, is what makes it loud (D-027); the
        potentials do not carry it, so ``viterbi`` and ``posteriors`` are exact for the
        sequence with that step's emission uninformative and token 0 in its place in the
        encoder's input (a generative encoder reads it only at later steps).

        :param inputs: ``{"obs", "mask"}``.
        :param mask: ``(B, T)`` float mask in the accumulation dtype.
        :return: ``(B,)`` penalty, 0 where every valid symbol is in range.
        """
        if self.obs_type != "categorical":
            return keras.ops.zeros_like(mask[:, 0])
        obs = keras.ops.cast(inputs["obs"], "int32")
        in_range = keras.ops.logical_and(obs >= 0, obs < self.vocab_size)
        bad = keras.ops.logical_and(mask > 0, keras.ops.logical_not(in_range))
        sentinel = keras.ops.full_like(mask, mask_sentinel(mask.dtype))
        return keras.ops.sum(keras.ops.where(bad, sentinel, keras.ops.zeros_like(mask)), axis=1)

    def _sequence_log_likelihood(
        self,
        inputs: Dict[str, Any],
        outputs: Dict[str, keras.KerasTensor],
        mask: keras.KerasTensor,
        states: Optional[keras.KerasTensor],
    ) -> keras.KerasTensor:
        """Return ``log p(x)`` (generative) or ``log p(states | x)`` (discriminative).

        A ``categorical`` symbol or a gold state out of range at a valid step adds
        ``mask_sentinel`` (``-1e9`` in float32) per such step instead of passing silently.
        The symbol's penalty is added here, after the forward pass (D-027).

        :param inputs: ``{"obs", "mask"}``, read for out-of-range symbols.
        :param outputs: The :meth:`call` dict.
        :param mask: ``(B, T)`` mask.
        :param states: ``(B, T)`` integer states; required in discriminative mode, must be
            ``None`` in generative mode.
        :return: ``(B,)`` log-likelihood per sequence.
        :raises ValueError: If ``states`` is missing or superfluous for the mode.
        """
        log_pi, log_A, log_emit = outputs["log_pi"], outputs["log_A"], outputs["log_emit"]
        log_end = outputs.get("log_end")
        log_z = inference.forward_log_likelihood(log_pi, log_A, log_emit, mask, log_end)
        # DECISION plan-2026-10-13T192257-1bb3bf1f/D-027: the out-of-range symbol penalty is
        # added to the finished sequence log-likelihood, never to log_emit. Do NOT move it
        # into the potentials: one -1e9 step absorbs every float32 forward/backward value
        # of its row, and posteriors/viterbi (which share those potentials) return garbage.
        penalty = self._out_of_range_symbol_penalty(inputs, mask)
        if self.mode == "generative":
            if states is not None:
                raise ValueError(
                    "mode='generative' is trained without labels: pass y=None (got state labels)."
                )
            return log_z + penalty
        if states is None:
            raise ValueError("mode='discriminative' needs the state labels: pass y=states of shape (B, T).")
        score = inference.path_log_score(log_pi, log_A, log_emit, states, mask, log_end)
        return score - log_z + penalty

    def compute_loss(
        self,
        x: Optional[Dict[str, Any]] = None,
        y: Optional[Any] = None,
        y_pred: Optional[Dict[str, keras.KerasTensor]] = None,
        sample_weight: Optional[Any] = None,
        training: bool = True,
    ) -> keras.KerasTensor:
        """Return the negative log-likelihood per valid step, weighted per sequence.

        ``loss = sum_b w_b * nll_b / sum_b w_b * len_b``, where ``nll_b = -log p(x_b)``
        (generative) or ``log Z_b - score(y_b)`` (discriminative), ``len_b`` is the valid
        length and ``w = sample_weight`` (ones when absent). A batch of empty sequences
        has loss 0. Regularization losses of the sublayers are added.

        :param x: The input dict ``{"obs", "mask"}``.
        :param y: ``None`` in generative mode; ``(B, T)`` integer states in discriminative
            mode (values at padded steps are ignored).
        :param y_pred: The :meth:`call` dict; computed from ``x`` when ``None``.
        :param sample_weight: Optional ``(B,)`` per-sequence weights.
        :param training: Forwarded to :meth:`call` when ``y_pred`` is ``None``.
        :return: Scalar loss in the accumulation dtype.
        :raises ValueError: If ``y`` is missing in discriminative mode, or given in
            generative mode.
        """
        # DECISION plan-2026-10-13T192257-1bb3bf1f/D-004: the objective lives HERE, in the
        # compute_loss override that stock fit() calls. Do NOT move it into a
        # keras.losses.Loss passed to compile(): a Loss sees only (y, y_pred), and this
        # objective also needs the mask from x and, for the CRF, the gold labels. Do NOT add
        # a custom train_step either (repo rule). compile(loss=...) is therefore ignored.
        if y_pred is None:
            y_pred = self(x, training=training)
        mask = self._valid_mask(x, y_pred["log_emit"])
        nll = -self._sequence_log_likelihood(x, y_pred, mask, y)
        lengths = keras.ops.sum(mask, axis=1)
        weights = keras.ops.ones_like(nll) if sample_weight is None else keras.ops.reshape(
            keras.ops.cast(sample_weight, nll.dtype), (-1,)
        )
        total = keras.ops.sum(weights * nll)
        steps = keras.ops.sum(weights * lengths)
        loss = total / keras.ops.where(steps > 0, steps, keras.ops.ones_like(steps))
        for extra in self.losses:
            loss = loss + keras.ops.cast(keras.ops.sum(extra), loss.dtype)
        return loss

    def log_likelihood(self, inputs: Dict[str, Any], states: Optional[Any] = None) -> keras.KerasTensor:
        """Return the per-sequence log-likelihood the loss is built from.

        :param inputs: ``{"obs", "mask"}``.
        :param states: ``None`` (generative: ``log p(x)``) or ``(B, T)`` integer states
            (discriminative: ``log p(states | x)``).
        :return: ``(B,)`` log-likelihood, summed over valid steps.
        :raises ValueError: If ``states`` does not match the mode.
        """
        outputs = self(inputs, training=False)
        return self._sequence_log_likelihood(inputs, outputs, self._valid_mask(inputs, outputs["log_emit"]), states)

    def viterbi(self, inputs: Dict[str, Any]) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Return the most likely state path of every sequence.

        A ``categorical`` symbol outside ``[0, vocab_size)`` at a valid step is decoded
        with that step's generative emission uninformative (0 in every state); an encoder
        reads token 0 in its place, so in a preset with an encoder the context of the
        later steps (every step, in the CRF) sees token 0 there. It is not flagged here:
        :meth:`log_likelihood` carries the sentinel for it.

        :param inputs: ``{"obs", "mask"}``.
        :return: ``(path, score)``: ``path`` is ``(B, T)`` int32 with ``-1`` at padded
            steps, ``score`` the ``(B,)`` unnormalized log score of that path.
        """
        outputs = self(inputs, training=False)
        mask = self._valid_mask(inputs, outputs["log_emit"])
        return inference.viterbi_decode(
            outputs["log_pi"], outputs["log_A"], outputs["log_emit"], mask, outputs.get("log_end")
        )

    def posteriors(self, inputs: Dict[str, Any]) -> keras.KerasTensor:
        """Return the posterior state marginals ``p(z_t = k | x)``.

        A ``categorical`` symbol outside ``[0, vocab_size)`` at a valid step is read as in
        :meth:`viterbi` (its emission uninformative, token 0 in the encoder's input), so
        the rows still sum to 1; only :meth:`log_likelihood` and the loss carry the
        sentinel for it.

        :param inputs: ``{"obs", "mask"}``.
        :return: ``(B, T, K)`` probabilities, summing to 1 at valid steps and 0 at padded ones.
        """
        outputs = self(inputs, training=False)
        mask = self._valid_mask(inputs, outputs["log_emit"])
        return inference.state_posteriors(
            outputs["log_pi"], outputs["log_A"], outputs["log_emit"], mask, outputs.get("log_end")
        )

    def emission_parameters(self, inputs: Dict[str, Any]) -> Dict[str, keras.KerasTensor]:
        """Return the parameters of ``p(x_t | z_t = k, x_{<t})`` for every step and state.

        These are the parameters ``log_emit`` is computed from, after the same link
        functions, at inference (``training=False``). Under ``emission_context='none'``
        they depend on the state only and are repeated over batch and time; under
        ``autoregressive`` those at step ``t`` are a function of ``x_{<t}`` (and of the
        exogenous input, when there is one). Values at padded steps carry no meaning.

        :param inputs: The :meth:`call` inputs, ``{"obs", "mask"}`` (plus ``"inputs"`` with
            ``input_dim`` set). An unbuilt model is built from them.
        :return: In the accumulation dtype: ``{"probs": (B, T, K, vocab_size)}`` for
            ``categorical``, ``{"mean": (B, T, K, obs_dim), "scale": (B, T, K, obs_dim)}`` for
            ``gaussian`` (``scale`` is the standard deviation) or
            ``{"rate": (B, T, K, obs_dim)}`` for ``poisson``. ``scale`` and ``rate`` include
            ``min_scale``.
        :raises ValueError: If the model is discriminative, which has no emission density.
        """
        if self.mode != "generative":
            raise ValueError(
                f"emission_parameters needs mode='generative': a mode='{self.mode}' model scores "
                f"states with unnormalized potentials and has no emission distribution."
            )
        if not self.built:
            self(inputs, training=False)
        obs, valid = self._observations(inputs)
        context = None
        if self.emission_context == "autoregressive":
            context = self._context(inputs, obs, valid, training=False)
        named = self.emission._named_parameters(self.emission._head_output(context, training=False))
        if "log_probs" in named:
            named = {"probs": keras.ops.exp(named["log_probs"])}
        per_step = valid[:, :, None, None]
        # Adding a (B, T, 1, 1) zero broadcasts the (1, 1, K, P) parameters of a context-free
        # emission to the full shape and leaves per-step parameters as they are.
        return {
            name: value + keras.ops.zeros_like(per_step, dtype=value.dtype) for name, value in named.items()
        }

    # -----------------------------------------------------------------
    # Shapes, config and factories
    # -----------------------------------------------------------------

    def compute_output_shape(self, input_shape: Dict[str, Tuple[Optional[int], ...]]) -> Dict[str, Tuple]:
        """Return the output shapes from the stored config; valid before ``build``.

        :param input_shape: ``{"obs": (B, T, ...), "mask": (B, T)}``.
        :return: ``{"log_pi": (B, K), "log_A": (B, T, K, K), "log_emit": (B, T, K)}``, plus
            ``"log_end": (B, K)`` with ``allowed_ends`` or ``end_potential`` set.
        """
        obs_shape = tuple(input_shape["obs"])
        batch, steps, k = obs_shape[0], obs_shape[1], self.n_states
        shapes = {"log_pi": (batch, k), "log_A": (batch, steps, k, k), "log_emit": (batch, steps, k)}
        if self.transition.returns_log_end:
            shapes["log_end"] = (batch, k)
        return shapes

    def get_config(self) -> Dict[str, Any]:
        """Return every constructor argument.

        :return: The model config.
        """
        config = super().get_config()
        config.update(self._arguments())
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any], custom_objects: Optional[Dict[str, Any]] = None) -> "NeuralHMM":
        """Rebuild a model from :meth:`get_config`, resetting arguments it never read.

        A config written before the constructor refused ignored arguments (D-025) can hold
        a non-default value for one, e.g. the trainer's ``max_seq_len`` on a model without
        a ``transformer`` encoder. Such a value never reached a layer, so it is reset to
        its default, with a warning, and the rebuilt model is the one that was saved.

        :param config: A :meth:`get_config` dict.
        :param custom_objects: Forwarded to ``keras.Model.from_config``.
        :return: The model.
        """
        # DECISION plan-2026-10-13T192257-1bb3bf1f/D-026: reset, do NOT refuse, here. The
        # step-6 archives (neural-hmm, io-hmm) hold max_seq_len=50, which no layer read;
        # refusing it would make a saved model unloadable for a value that changed nothing.
        config = dict(config)
        defaults = cls._argument_defaults()
        stale = sorted(
            name for name in cls.unread_arguments(config) if name in config and config[name] != defaults[name]
        )
        if stale:
            logger.warning(
                f"NeuralHMM.from_config: resetting arguments this configuration never read to their "
                f"defaults: {', '.join(f'{name}={config[name]!r}' for name in stale)}."
            )
            config.update({name: defaults[name] for name in stale})
        return super().from_config(config, custom_objects=custom_objects)

    @classmethod
    def _argument_defaults(cls) -> Dict[str, Any]:
        """Return the default of every constructor argument that has one.

        :return: Argument name to default (``n_states`` has none and is absent).
        """
        return {
            name: param.default for name, param in inspect.signature(cls.__init__).parameters.items()
            if param.default is not param.empty
        }

    @staticmethod
    def _builds_encoder(config: Mapping[str, Any]) -> bool:
        """Whether a configuration builds the encoder: whether anything reads its context.

        :param config: Constructor arguments with ``mode``, ``emission_context`` and
            ``transition`` present.
        :return: ``True`` for an autoregressive emission, input-dependent transitions or
            the discriminative mode.
        """
        return (
            config["emission_context"] == "autoregressive" or config["transition"] == "input_dependent"
            or config["mode"] == "discriminative"
        )

    @classmethod
    def unread_arguments(cls, config: Mapping[str, Any]) -> Dict[str, str]:
        """Return the constructor arguments a configuration does not read, with the reason.

        Interface contract: the one source of "not read" for this model, shared by the
        constructor's refusal, :meth:`from_config` and the trainer's model arguments. The
        encoder half is derived from :data:`~.encoders.ARGUMENT_READERS`.

        :param config: Constructor arguments; a missing one takes its constructor default.
            Values are not validated here (the constructor does that).
        :return: Argument name to a short reason it is not read; every other argument is
            read by some layer. Never raises for a config holding the structural keys'
            known values or their defaults.
        """
        resolved = {**cls._argument_defaults(), **config}
        unread: Dict[str, str] = {}
        if resolved["mode"] == "discriminative":
            unread["input_dim"] = "mode='discriminative' encodes the observations and models p(y | x)"
        elif not cls._builds_encoder(resolved):
            unread["input_dim"] = "no encoder is built, so nothing reads an exogenous input"
        if not cls._builds_encoder(resolved):
            reason = (
                "no encoder is built, since nothing reads its context (emission_context='none', "
                "transition='static', mode='generative')"
            )
            unread.update({name: reason for name in ("encoder_type", *ARGUMENT_READERS)})
        else:
            encoder_type = resolved["encoder_type"]
            for name, readers in ARGUMENT_READERS.items():
                if encoder_type not in readers:
                    unread[name] = f"encoder_type='{encoder_type}' does not read it (only {', '.join(readers)})"
        if resolved["topology"] != "banded":
            unread["band_width"] = f"topology='{resolved['topology']}' has no band (only 'banded' reads it)"
        if resolved["mode"] == "discriminative":
            unread["state_emb_dim"] = "mode='discriminative' scores states with Dense(K) on the encoder context"
            unread["min_scale"] = "mode='discriminative' has no emission density to floor"
        elif resolved["obs_type"] == "categorical":
            unread["min_scale"] = "a categorical emission has no scale or rate to floor"
        if resolved["transition_parameterization"] == "softmax":
            unread["transition_coordinate_radius"] = (
                "transition_parameterization='softmax' stores logits, which have no radius "
                "(only 'square_root' reads it)"
            )
        return unread

    def _arguments(self) -> Dict[str, Any]:
        """Return every constructor argument, from the stored attributes.

        :return: Argument name to value, for :meth:`get_config` and the refusal of
            ignored arguments.
        """
        return {
            "n_states": self.n_states,
            "mode": self.mode,
            "obs_type": self.obs_type,
            "obs_dim": self.obs_dim,
            "vocab_size": self.vocab_size,
            "emission_context": self.emission_context,
            "transition": self.transition_type,
            "topology": self.topology,
            "band_width": self.band_width,
            "self_loop_init": self.self_loop_init,
            "min_scale": self.min_scale,
            "hidden_dim": self.hidden_dim,
            "state_emb_dim": self.state_emb_dim,
            "encoder_type": self.encoder_type,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "intermediate_size": self.intermediate_size,
            "max_seq_len": self.max_seq_len,
            "kernel_size": self.kernel_size,
            "ffn_type": self.ffn_type,
            "normalization_type": self.normalization_type,
            "dropout_rate": self.dropout_rate,
            "attention_dropout_rate": self.attention_dropout_rate,
            "input_dim": self.input_dim,
            "allowed_transitions": self.allowed_transitions,
            "allowed_starts": self.allowed_starts,
            "allowed_ends": self.allowed_ends,
            "end_potential": self.end_potential,
            "transition_parameterization": self.transition_parameterization,
            "transition_coordinate_radius": self.transition_coordinate_radius,
        }

    @classmethod
    def from_variant(cls, variant: str, pretrained: bool = False, **kwargs: Any) -> "NeuralHMM":
        """Build a preset from :attr:`MODEL_VARIANTS`, with any argument overridden.

        :param variant: A key of :attr:`MODEL_VARIANTS`.
        :param pretrained: Must be ``False``: no weights are distributed.
        :param kwargs: Constructor arguments; they override the preset. ``n_states`` and the
            observation shape (``obs_type`` with ``obs_dim`` or ``vocab_size``) are needed.
        :return: An unbuilt model.
        :raises ValueError: If ``variant`` is unknown, or it needs an exogenous input and
            ``input_dim`` is missing.
        :raises NotImplementedError: If ``pretrained`` is set.
        """
        if variant not in cls.MODEL_VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Available: {sorted(cls.MODEL_VARIANTS)}.")
        if pretrained:
            raise NotImplementedError(
                f"No pretrained weights are distributed for NeuralHMM variant '{variant}'. Train one, "
                f"then restore it with keras.models.load_model(path) or model.load_weights(path)."
            )
        if variant in _VARIANTS_NEEDING_INPUT_DIM and kwargs.get("input_dim") is None:
            raise ValueError(
                f"Variant '{variant}' conditions on an exogenous input, so it needs input_dim. "
                f"For transitions driven by the observations themselves, use "
                f"'context-transition-hmm' (this preset's behaviour before it took exogenous inputs)."
            )
        config = dict(cls.MODEL_VARIANTS[variant])
        config.update(kwargs)
        return cls(**config)


# ---------------------------------------------------------------------


def create_neural_hmm(variant: str = "neural-hmm", pretrained: bool = False, **kwargs: Any) -> NeuralHMM:
    """Build a :class:`NeuralHMM` preset; delegates to :meth:`NeuralHMM.from_variant`.

    :param variant: A key of :attr:`NeuralHMM.MODEL_VARIANTS`.
    :param pretrained: Must be ``False``: no weights are distributed.
    :param kwargs: Constructor arguments, overriding the preset.
    :return: An unbuilt model.
    :raises ValueError: If ``variant`` is unknown.
    :raises NotImplementedError: If ``pretrained`` is set.
    """
    return NeuralHMM.from_variant(variant, pretrained=pretrained, **kwargs)
