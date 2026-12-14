"""
Matrix Product State (MPS) layer, built by the ``MPSLayer`` class.

A dense layer stores one weight matrix connecting every input to every
output, which grows quadratically with input size. This layer instead gives
each input feature its own small "core" tensor and contracts them in
sequence along a chain, in the style of a tensor-train decomposition from
quantum many-body physics. Parameter count grows linearly with input
dimension instead of quadratically, at the cost of a fixed-capacity "bond
dimension" limiting how much correlation the chain can carry between
features.

Each feature is first lifted to a local vector of ``local_dim`` entries (the
"physical index" of the state) and each core carries a matching physical
index, so the contraction is

    boundary_{i+1} = normalize(boundary_i @ sum_l phi_l(x_i) * core_i[l])

with ``phi`` the feature map and the boundary renormalized at every step, so a
long chain neither vanishes nor explodes. An earlier revision multiplied the
whole core by the scalar ``x_i``, which factored out of every step and left
the layer computing ``prod(x) * constant`` -- a rank-one function that was
exactly zero at the default initialization for any realistic width.

References:
    - Stoudenmire & Schwab, 2016. Supervised Learning with Tensor Networks.
    - Novikov et al., 2015. Tensorizing Neural Networks.
    - Cohen et al., 2016. On the Expressive Power of Deep Learning: A Tensor
      Analysis.
"""

import keras
import math
import numpy as np
from typing import Tuple, Optional, Union, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.initializers import seeded_initializers
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.tensors import canonical_binary_input_shape, l2_normalize
from dl_techniques.utils.validation import positive_int

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.structured_linear.mps_layer")
class MPSLayer(keras.layers.Layer):
    """Matrix Product State (MPS) layer for efficient tensor decomposition.

    This layer implements a quantum-inspired tensor network that efficiently
    parameterizes correlations between input features. It decomposes the
    high-dimensional weight tensor into a chain of smaller core tensors,
    reducing parameters from ``O(n^2)`` to ``O(n * bond_dim^2)`` while
    capturing long-range dependencies through sequential tensor contractions:
    ``output = B * (A^1[x_1] * A^2[x_2] * ... * A^n[x_n]) * P``, where
    ``B`` is the boundary vector, ``A^i`` are core tensors activated by
    input features ``x_i``, and ``P`` is the projection matrix to output space.

    "Activated by" means contracted against a local vector, not multiplied by
    a scalar: ``A^i[x_i] = sum_l phi_l(x_i) * A^i[l]``, where ``phi`` is the
    feature map and ``l`` is the physical index of the state. The boundary is
    renormalized after every step, so the output magnitude does not depend on
    the chain length.

    Architecture:

    .. code-block:: text

        ┌──────────────────────────────────────┐
        │    Input [..., input_dim]          │
        └───────────────┬──────────────────────┘
                        │
                        ▼
        ┌──────────────────────────────────────┐
        │  Initialize boundary vector B        │
        │  [(...), bond_dim] = ones            │
        └───────────────┬──────────────────────┘
                        │
                        ▼
        ┌──────────────────────────────────────┐
        │  For i = 1 to input_dim:             │
        │    phi_i = feature_map(x_i)          │
        │    M_i = sum_l phi_i[l] * core[i, l] │
        │    B = normalize(B @ M_i)            │
        │  (sequential tensor contraction)     │
        └───────────────┬──────────────────────┘
                        │
                        ▼
        ┌──────────────────────────────────────┐
        │  Project: output = B @ P + bias      │
        └───────────────┬──────────────────────┘
                        │
                        ▼
        ┌──────────────────────────────────────┐
        │    Output [..., output_dim]        │
        └──────────────────────────────────────┘

    :param output_dim: Dimension of the output tensor. Must be positive.
    :type output_dim: int
    :param bond_dim: Internal bond dimension controlling expressiveness.
        Higher values capture more complex correlations. Defaults to 16.
    :type bond_dim: int
    :param local_dim: Size of the physical index, i.e. of the local vector each
        feature is lifted to. ``2`` (the default) uses the feature map of
        Stoudenmire and Schwab, ``[cos(pi x / 2), sin(pi x / 2)]``; ``1`` uses
        the linear map ``[x]``, which is the contraction this layer shipped
        with, minus the physical index. The cores are
        ``(input_dim, local_dim, bond_dim, bond_dim)``.
    :type local_dim: int
    :param use_bias: Whether to include bias in the final projection.
        Defaults to True.
    :type use_bias: bool
    :param kernel_initializer: Initializer for core tensors and projection.
        Defaults to ``'glorot_uniform'``. ``build()`` draws ``mps_cores`` and
        ``projection`` from their own initializers, so a RANDOM SEEDLESS
        instance yields independent draws at both sites. The core draw is
        added to a stack of identity matrices: the chain starts close to a
        product of feature maps instead of a product of small random matrices,
        which underflowed to exactly zero at any realistic width. Differing shapes are
        NOT what makes two sites independent: one shared seedless instance
        replays the same underlying sample everywhere. Three exemptions, all
        correct behaviour: a caller-supplied SEEDED instance (e.g.
        ``GlorotUniform(seed=7)``) -- cloning reproduces an explicit seed
        deliberately and by contract
        (``dl_techniques.initializers.clone_initializer``), so the two weights
        stay tied; a DETERMINISTIC initializer (``'zeros'``, ``'ones'``,
        ``Constant``, and ``Identity`` where the weight is 2-D) -- it holds no
        random state, so every site is bit-identical and that is what it is
        meant to do; and a CUSTOM initializer whose
        ``get_config()``/``from_config()`` round trip raises --
        ``clone_initializer`` then falls back to ``copy.deepcopy``, which
        copies the already-resolved seed rather than drawing a new one
        (measured: a deepcopy of a seedless glorot_uniform draws
        bit-identically), so such a site can silently stay tied. For
        reproducibility WITHOUT the tie, pass ``seed`` with a string or dict
        initializer: each site then gets its own derived seed.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param kernel_regularizer: Regularizer for core tensors and projection.
        Defaults to None.
    :type kernel_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param bias_initializer: Initializer for bias terms.
        Defaults to ``'zeros'``. There is a single bias site, so nothing can
        alias against it and it is not cloned.
    :type bias_initializer: Union[str, keras.initializers.Initializer]
    :param bias_regularizer: Regularizer for bias terms. Defaults to None.
    :type bias_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param activity_regularizer: Regularizer for layer output. Defaults to None.
    :type activity_regularizer: Optional[Union[str, keras.regularizers.Regularizer]]
    :param seed: Seeds every random quantity this layer creates at build: with
        a string or dict ``kernel_initializer``, ``mps_cores`` and
        ``projection`` each get their own seed derived from this one, so the
        two sites stay independent and two constructions agree. An initializer
        INSTANCE takes the clone path and keeps its own seed, by contract.
        ``None`` (the default) leaves every site seedless.
    :type seed: Optional[int]
    :param kwargs: Additional keyword arguments for the Layer base class.

    :raises ValueError: If output_dim or bond_dim are not positive, or if
        ``local_dim`` is not 1 or 2.
    """

    def __init__(
        self,
        output_dim: int,
        bond_dim: int = 16,
        use_bias: bool = True,
        kernel_initializer: Union[str, keras.initializers.Initializer] = "glorot_uniform",
        kernel_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
        bias_initializer: Union[str, keras.initializers.Initializer] = "zeros",
        bias_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
        activity_regularizer: Optional[Union[str, keras.regularizers.Regularizer]] = None,
        seed: Optional[int] = None,
        local_dim: int = 2,
        **kwargs: Any
    ) -> None:
        """Initialize the MPSLayer."""
        super().__init__(**kwargs)

        output_dim = positive_int(output_dim, "output_dim", "MPSLayer")
        bond_dim = positive_int(bond_dim, "bond_dim", "MPSLayer")
        local_dim = positive_int(local_dim, "local_dim", "MPSLayer")
        if local_dim not in (1, 2):
            raise ValueError(
                f"local_dim must be 1 or 2, got {local_dim}. 2 is the "
                f"[cos(pi x / 2), sin(pi x / 2)] feature map, 1 is the linear "
                f"map [x]; a wider physical index has no feature map here."
            )

        self.output_dim = output_dim
        self.bond_dim = bond_dim
        self.use_bias = use_bias
        self.seed = seed
        self.local_dim = local_dim

        # The argument as the caller gave it, kept for ``seeded_initializers``.
        # The resolved instance below is what ``get_config`` serializes, so a
        # derived per-site seed never reaches the config.
        self._kernel_initializer_spec = kernel_initializer
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.bias_initializer = keras.initializers.get(bias_initializer)
        self.bias_regularizer = keras.regularizers.get(bias_regularizer)
        self.activity_regularizer = keras.regularizers.get(activity_regularizer)

        # Created in build(), once input_dim is known.
        self._input_dim = None
        self.cores = None
        self.projection = None
        self.bias_weight = None

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Build the layer weights based on input shape.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If input_shape is invalid.
        """
        input_shape = canonical_binary_input_shape(input_shape)
        if len(input_shape) < 2:
            raise ValueError(
                f"MPSLayer requires input with at least 2 dimensions, "
                f"got shape {input_shape}"
            )

        input_dim = input_shape[-1]
        if input_dim is None:
            raise ValueError(
                "Last dimension of input must be defined (not None). "
                f"Got input_shape: {input_shape}"
            )

        input_dim = int(input_dim)
        self._input_dim = input_dim

        # DECISION plan-2026-09-07T161712-985e4d31/D-008: mps_cores and
        # projection each draw from their OWN initializer, never from the bare
        # attribute. One seedless Keras 3 initializer instance self-assigns a
        # seed at construction and replays THE SAME UNDERLYING SAMPLE at every
        # later site, so these two weights -- the chain's per-feature core
        # tensors and the single bond-to-output map, architecturally unrelated
        # -- were the same random numbers. Measured before this change at
        # output_dim=8, bond_dim=8: projection was mps_cores' flattened prefix
        # times 2.828427 (ratio std 9.5e-07), Pearson r = 0.9999999999999968.
        #
        # What is NOT the criterion: matching SHAPES. mps_cores is (input_dim,
        # bond_dim, bond_dim) and projection is (bond_dim, output_dim) --
        # different ranks and different sizes -- and they aliased anyway,
        # because the shorter draw came out as the longer draw's prefix up to
        # the fan-based scale. An earlier revision of this plan CLEARED this
        # layer on the rule that differing shapes cannot alias; measurement
        # refuted that rule.
        #
        # ``seeded_initializers`` derives one seed per site from this layer's
        # ``seed``, so the two sites are independent AND the build is
        # reproducible; with ``seed=None`` it returns two clones, which is the
        # pre-existing behaviour. Three exemptions survive, all correct
        # behaviour and none a defect: a caller-supplied SEEDED instance replays
        # by contract; a DETERMINISTIC initializer is identical at every site;
        # and a CUSTOM initializer whose get_config()/from_config() round trip
        # raises falls back to deepcopy and can stay tied. See decisions.md
        # D-008.
        cores_initializer, projection_initializer = seeded_initializers(
            self._kernel_initializer_spec, self.seed, 2
        )

        # One core tensor per input feature, each carrying the physical index.
        self.cores = self.add_weight(
            name="mps_cores",
            shape=(input_dim, self.local_dim, self.bond_dim, self.bond_dim),
            initializer=self._identity_plus_noise(cores_initializer),
            regularizer=self.kernel_regularizer,
            trainable=True
        )

        self.projection = self.add_weight(
            name="projection",
            shape=(self.bond_dim, self.output_dim),
            initializer=projection_initializer,
            regularizer=self.kernel_regularizer,
            trainable=True
        )

        if self.use_bias:
            self.bias_weight = self.add_weight(
                name="bias",
                shape=(self.output_dim,),
                initializer=self.bias_initializer,
                regularizer=self.bias_regularizer,
                trainable=True
            )

        super().build(input_shape)

    def _identity_plus_noise(self, noise_initializer):
        """Return an ``add_weight`` initializer: identity matrices plus a draw.

        The value is computed INSIDE the initializer, never assigned after
        ``add_weight``: a parent's symbolic build runs in a ``StatelessScope``
        that discards such assignments and leaves zeros.

        :param noise_initializer: The initializer the noise is drawn from.
        :type noise_initializer: keras.initializers.Initializer
        :return: A callable ``(shape, dtype) -> ndarray`` for ``add_weight``.
        :rtype: Callable
        """
        def initializer(shape, dtype=None):
            dtype = dtype or self.variable_dtype
            noise = noise_initializer(shape, dtype)
            # NumPy for the identity, a tensor op for the sum: under a parent's
            # symbolic build the initializer's draw is itself a symbolic
            # tensor, and converting it to NumPy raises.
            identity = np.eye(shape[-1], dtype="float32")
            base = keras.ops.convert_to_tensor(
                np.broadcast_to(identity, shape), dtype=dtype
            )
            return base + noise

        return initializer

    def _feature_map(self, x: keras.KerasTensor) -> keras.KerasTensor:
        """Lift one feature to its local vector, the physical index.

        :param x: Feature values shaped ``(batch,)``.
        :type x: keras.KerasTensor
        :return: Local vectors shaped ``(batch, local_dim)``.
        :rtype: keras.KerasTensor
        """
        if self.local_dim == 1:
            return keras.ops.expand_dims(x, axis=-1)
        half_pi = keras.ops.cast(0.5 * math.pi, x.dtype)
        return keras.ops.stack(
            [keras.ops.cos(half_pi * x), keras.ops.sin(half_pi * x)], axis=-1
        )

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Forward pass implementing MPS tensor contraction.

        :param inputs: Input tensor of shape ``(..., input_dim)``.
        :type inputs: keras.KerasTensor
        :param training: Unused, present for API consistency.
        :type training: Optional[bool]
        :return: Output tensor of shape ``(..., output_dim)``.
        :rtype: keras.KerasTensor
        :raises ValueError: If the last dimension of ``inputs`` disagrees with
            the width this layer was built for.
        """
        if inputs.shape[-1] != self._input_dim:
            raise ValueError(
                f"MPSLayer was built for input_dim={self._input_dim} "
                f"but received input_dim={inputs.shape[-1]}"
            )

        # Rank-N generalisation: the chain contracts the last axis only, so
        # leading dims flatten through it and are restored afterwards. The
        # loop bound is the static `self._input_dim`, not a traced shape
        # element -- `range()` over a symbolic scalar does not trace.
        flat = keras.ops.reshape(inputs, (-1, self._input_dim))
        batch = keras.ops.shape(flat)[0]

        # Left boundary vector of the MPS chain, in the input dtype: the
        # default float32 `ones` upcast the whole chain and returned float32
        # under mixed_float16 while every peer layer returns float16.
        boundary = keras.ops.ones((batch, self.bond_dim), dtype=flat.dtype)

        # B x A^1[x_1] x A^2[x_2] x ... x A^n[x_n], one core per step. The
        # feature is contracted against the physical index, so it selects a
        # local vector instead of scaling the whole core; renormalizing after
        # every step keeps a long chain from vanishing or exploding.
        for i in range(self._input_dim):
            phi_i = self._feature_map(flat[:, i])          # (batch, local_dim)
            core_i = self.cores[i]                          # (local_dim, bond, bond)
            weighted_core = keras.ops.einsum('bl,lij->bij', phi_i, core_i)
            boundary = keras.ops.einsum('bi,bij->bj', boundary, weighted_core)
            boundary = l2_normalize(boundary, axis=-1)

        output = keras.ops.matmul(boundary, self.projection)

        if self.use_bias:
            output = keras.ops.add(output, self.bias_weight)

        return keras.ops.reshape(
            output, keras.ops.shape(inputs)[:-1] + (self.output_dim,)
        )

    def compute_output_shape(
        self,
        input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Compute the output shape of the layer.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: Output shape tuple.
        :rtype: Tuple[Optional[int], ...]
        """
        output_shape = list(canonical_binary_input_shape(input_shape))
        output_shape[-1] = self.output_dim
        return tuple(output_shape)

    def get_config(self) -> Dict[str, Any]:
        """Get layer configuration for serialization.

        :return: Dictionary containing all layer configuration parameters.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            'output_dim': self.output_dim,
            'bond_dim': self.bond_dim,
            'use_bias': self.use_bias,
            'kernel_initializer': keras.initializers.serialize(self.kernel_initializer),
            'kernel_regularizer': keras.regularizers.serialize(self.kernel_regularizer),
            'bias_initializer': keras.initializers.serialize(self.bias_initializer),
            'bias_regularizer': keras.regularizers.serialize(self.bias_regularizer),
            'activity_regularizer': keras.regularizers.serialize(self.activity_regularizer),
            'seed': self.seed,
            'local_dim': self.local_dim,
        })
        return config

# ---------------------------------------------------------------------
