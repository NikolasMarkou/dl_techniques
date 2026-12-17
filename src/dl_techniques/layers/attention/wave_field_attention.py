"""
WaveFieldAttention, an attention layer that propagates information through
a shared 1-D field by damped-wave convolution instead of a dot-product
score matrix.

Dot-product attention scores every token pair directly, costing ``O(N^2)``.
This layer instead has each token deposit its value onto a 1-D field grid,
weighted by its key's magnitude, convolves the field with a learned
per-head damped-wave kernel via FFT, and lets each token gather back
whatever arrived at its position. Two tokens interact only to the extent
that a wave launched at one reaches the other before damping out; cost is
``O(N*D + G*log(G)*H*D_h)``, linear in sequence length. A learned
``(H, H)`` coupling matrix, read as probabilities (a row softmax by
default, a square-root simplex on request), mixes heads at each field
position; there is no softmax over tokens anywhere.

The convolution is causal on the field grid (a left-aligned kernel), but
that does not imply token-level causality: bilinear scatter and gather
each span two adjacent field cells, and some ``field_size``/
``max_seq_len`` configurations leak across that boundary while others do
not. Do not rely on this layer for autoregressive decoding without
verifying the configuration; see the class docstring's measured leak
table.

References:
    - Vaswani et al., 2017. Attention Is All You Need. (the dot-product mechanism
      this replaces) (https://arxiv.org/abs/1706.03762)
    - Gu et al., 2022. Efficiently Modeling Long Sequences with Structured State
      Spaces. (long convolutions with learned decay as a sequence primitive)
      (https://arxiv.org/abs/2111.00396)
    - Poli et al., 2023. Hyena Hierarchy: Towards Larger Convolutional Language
      Models. (FFT long convolution plus multiplicative gating)
      (https://arxiv.org/abs/2302.10866)
    - Cooley and Tukey, 1965. An Algorithm for the Machine Calculation of Complex
      Fourier Series. Mathematics of Computation 19(90).
"""

# ---------------------------------------------------------------------

import math
import keras
from typing import Optional, Any, Dict, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.initializers import clone_initializer
from dl_techniques.layers.activations import resolve_activation_layer
from dl_techniques.layers.activations.probability_output import (
    add_free_weight,
    free_weight_normalizer,
)
from dl_techniques.initializers.identity_plus_noise import IdentityPlusNoise

from .common import validate_head_divisibility
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.attention.wave_field_attention")
class WaveFieldAttention(keras.layers.Layer):
    """
    Multi-head wave-field attention via FFT-based damped-wave convolution.

    Replaces the standard dot-product attention with a physics-inspired
    mechanism: tokens deposit information onto a 1-D field grid weighted by
    key magnitude, a per-head damped-wave kernel is convolved via FFT, a
    learnable coupling matrix mixes across heads at each field position,
    and each token gathers from the convolved field. A query-dependent
    sigmoid modulation and an input-based content gate further refine the
    output before a final linear projection.

    The damped-wave kernel ``k_h(t) = exp(-alpha*t) * cos(omega*t + phi)``
    for ``t >= 0`` is causal (left-aligned), so the convolution output at
    field position ``g`` depends only on field positions ``<= g``. That is
    causality on the field grid only: token-level (autoregressive)
    causality is not guaranteed. Some configurations measure clean and
    others leak badly; no sufficient condition is offered.
    Complexity is ``O(N*D + G*log(G)*H*D_h)`` where ``G`` is the field
    grid size.

    Measured leak, randomly initialized layer, one perturbed token of
    magnitude 100 appended to an 8-token input, value = change induced on
    the other tokens' outputs:

    .. code-block:: text

        field_size=12, max_seq_len=11  ->  O(1e2)-O(1e3)
        field_size=13, max_seq_len=11  ->  O(1e2)-O(1e3)
        field_size=16, max_seq_len=11  ->  O(1e-4)   (float noise)
        field_size=22, max_seq_len=11  ->  O(1e-4)   (float noise)
        field_size=16, max_seq_len=16  ->  O(1e-4)   (float noise)

    Architecture:

    .. code-block:: text

        ┌──────────────────────────────────────────────────────────────┐
        │  Input [B, N, D]                                             │
        │    No Q Kᵀ score matrix, and no softmax over tokens.         │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  qkv_proj → split 3 → heads:  Q, K, V  [B, H, N, D_h]        │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  deposit = V · ‖K‖                                           │
        │    the key magnitude replaces the score; an optional (B, N)  │
        │    mask zeroes whole deposits                                │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  scatter onto the field grid  →  [B, H, G, D_h]              │
        │    token i → field position i · field_stride, bilinear over  │
        │    two adjacent cells (einsum "gn,bhnd->bhgd")               │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  FFT damped-wave convolution, one kernel per head:           │
        │    k_h(t) = exp(−softplus(a_h)·t) · cos(w_h·t + p_h)         │
        │    L1-normalised, left-aligned -> causal on the field grid   │
        │    only. Token-level causality is not guaranteed; some       │
        │    configs measure clean, others leak badly.                 │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  cross-head coupling: einsum with p, the rows of the learned │
        │  (H, H) field_coupling read as probabilities:                │
        │    softmax(w) by default, u² / Σu² for square_root_simplex.  │
        │    Never over token scores.                                  │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  gather back to tokens (gather_mat)  →  [B, H, N, D_h]       │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  gate 1, query modulation:  × act(Q / scale)                 │
        │    which dimensions of the arrived field each token reads    │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  gate 2, content gate:      × act(gate_proj(x))              │
        │    how much survives; computed from the raw input            │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  merge heads → output_proj → re-apply mask → dropout         │
        └───────────────┬──────────────────────────────────────────────┘
                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  Output [B, N, D]                                            │
        └──────────────────────────────────────────────────────────────┘

    Per-head kernel bank at initialization:

    .. code-block:: text

        head            0        ...        H-1     what it controls
        frequency     0.3    linear ramp     4.0     sign structure
        damping      -3.0    linear ramp     0.5     range, via softplus
        phase         0.0    linear ramp      pi     first-lobe offset

        Slow-damping heads propagate far, fast-damping heads stay local.
        L1 normalisation keeps total influence independent of the decay
        rate, so a slow head cannot win on mass alone.

    :param dim: Model dimension (must be divisible by ``num_heads``).
    :type dim: int
    :param num_heads: Number of attention heads.
    :type num_heads: int
    :param field_size: 1-D field grid resolution.
    :type field_size: int
    :param max_seq_len: Maximum sequence length (determines stride).
    :type max_seq_len: int
    :param dropout_rate: Dropout rate on output.
    :type dropout_rate: float
    :param use_bias: Whether projections use bias.
    :type use_bias: bool
    :param gate_bias_init: Initial gate bias (positive = starts open).
    :type gate_bias_init: float
    :param coupling_noise_stddev: Std-dev of Gaussian noise added to the
        identity matrix that initializes the head-coupling logits, under
        both values of ``coupling_probability_type``.
    :type coupling_noise_stddev: float
    :param coupling_seed: Seed for the ``IdentityPlusNoise`` initializer of
        ``field_coupling``. ``None`` (the default) draws from the global Keras
        RNG, so reproducibility then depends on ``keras.utils.set_random_seed``;
        passing an explicit int makes a rebuild-from-config deterministic on
        its own. This argument exists because the coupling matrix used to be
        initialized with ``np.random.randn``, which does not serialize; it is
        now built by the seedable
        :class:`~dl_techniques.initializers.identity_plus_noise.IdentityPlusNoise`
        in :meth:`build`. Don't go back to a raw numpy draw.
    :type coupling_seed: Optional[int]
    :param query_modulation_activation_type: Activation applied to ``q / scale``
        to form the query-dependent gather modulation, resolved through
        ``activations.factory``. Defaults to ``"sigmoid"``. This is the ``[0, 1]``
        mask deciding *which dimensions of the propagated field each token reads*
        — distinct from ``gate_activation_type``, which is computed from the raw
        input rather than from a projection.
    :type query_modulation_activation_type: str
    :param query_modulation_activation_args: Optional keyword arguments forwarded
        to the query-modulation activation layer's constructor. ``None`` means
        that layer's defaults.
    :type query_modulation_activation_args: Optional[Dict[str, Any]]
    :param gate_activation_type: Activation applied to ``gate_proj(inputs)`` to
        form the content-dependent output gate, resolved through
        ``activations.factory``. Defaults to ``"sigmoid"``; combined with a
        positive ``gate_bias_init`` this starts the gate open.
    :type gate_activation_type: str
    :param gate_activation_args: Optional keyword arguments forwarded to the gate
        activation layer's constructor. ``None`` means that layer's defaults.
    :type gate_activation_args: Optional[Dict[str, Any]]
    :param kernel_initializer: Initializer for projection kernels.
    :type kernel_initializer: Union[str, keras.initializers.Initializer]
    :param bias_initializer: Initializer for projection biases.
    :type bias_initializer: Union[str, keras.initializers.Initializer]
    :param kernel_regularizer: Regularizer for projection kernels.
    :type kernel_regularizer: Optional[keras.regularizers.Regularizer]
    :param bias_regularizer: Regularizer for projection biases.
    :type bias_regularizer: Optional[keras.regularizers.Regularizer]
    :param coupling_probability_type: How each row of ``field_coupling``
        becomes the probabilities that mix the heads. ``"softmax"`` (the
        default): the weight holds logits. ``"square_root_simplex"``: the
        weight holds coordinates ``u``, read as ``u**2 / sum(u**2)``, and
        every row is held on a sphere of radius
        ``coupling_coordinate_radius``. Both start at the same matrix. Any
        other value is refused. This is not the ``probability_type`` of the
        sibling layers, which normalizes attention scores and refuses
        ``"square_root_simplex"``; this layer has no scores. An optimizer's
        weight decay shrinks a row of coordinates uniformly and the sphere
        projection undoes it, so decay does not act on the probabilities
        under ``"square_root_simplex"``.
    :type coupling_probability_type: str
    :param coupling_coordinate_radius: Radius of the sphere that holds the
        coordinates of ``"square_root_simplex"``. Finite and positive, and 2.0
        under ``"softmax"``, which does not read it.
    :type coupling_coordinate_radius: float
    :param kwargs: Additional keyword arguments for the ``Layer`` base class.

    :raises ValueError: If ``dim``, ``num_heads`` or ``max_seq_len`` is not
        positive, if ``dim`` is not divisible by ``num_heads``, if ``field_size``
        is not greater than 1, if ``dropout_rate`` is outside ``[0, 1]``, if
        ``coupling_probability_type`` is neither ``"softmax"`` nor
        ``"square_root_simplex"``, or if ``coupling_coordinate_radius`` is not
        finite and positive or is not 2.0 under ``"softmax"``.
    :raises ValueError: From ``build()``, if the input is not rank 3 or its last
        dimension does not match ``dim``.

    Input shape:
        3D tensor with shape ``(batch_size, seq_len, dim)``. The optional
        ``attention_mask`` is ``(batch_size, seq_len)`` with ``1.0`` = valid and
        ``0.0`` = padding; bool and int masks are accepted and cast.

    Output shape:
        3D tensor with shape ``(batch_size, seq_len, dim)`` — unchanged from the
        input. One output mode only; the field is never returned.

    Example:
        >>> attn = WaveFieldAttention(dim=512, num_heads=8,
        ...                           field_size=512, max_seq_len=128)
        >>> x = keras.random.normal((2, 128, 512))
        >>> y = attn(x, training=False)                  # (2, 128, 512)
        >>>
        >>> # With a padding mask: padded tokens deposit nothing and read nothing
        >>> mask = keras.ops.ones((2, 128))
        >>> y = attn(x, attention_mask=mask, training=False)
        >>>
        >>> # Deterministic coupling init without a global seed
        >>> attn = WaveFieldAttention(dim=512, num_heads=8, coupling_seed=7)

    Note:
        A runtime sequence longer than ``max_seq_len`` is not an error: those
        tokens alias onto the last field cells, and ``call`` logs a warning when
        the length is statically known. Raise ``max_seq_len`` for full resolution.

    :ivar qkv_proj: Fused Q/K/V projection, ``3 * dim`` wide.
    :vartype qkv_proj: keras.layers.Dense
    :ivar output_proj: Output projection back to ``dim``.
    :vartype output_proj: keras.layers.Dense
    :ivar gate_proj: Content-gate projection; zero kernel and
        ``gate_bias_init`` bias, so the gate starts open and input-independent.
    :vartype gate_proj: keras.layers.Dense
    :ivar query_modulation_activation: Gate 1's activation.
    :vartype query_modulation_activation: keras.layers.Layer
    :ivar gate_activation: Gate 2's activation.
    :vartype gate_activation: keras.layers.Layer
    :ivar dropout_layer: Output dropout, or ``None`` at rate 0.
    :vartype dropout_layer: keras.layers.Dropout or None
    :ivar wave_frequency: Per-head kernel frequency parameter.
    :vartype wave_frequency: keras.Variable
    :ivar wave_damping: Per-head kernel damping parameter.
    :vartype wave_damping: keras.Variable
    :ivar wave_phase: Per-head kernel phase parameter.
    :vartype wave_phase: keras.Variable
    :ivar field_coupling: The learned ``(H, H)`` weight behind the head-mixing
        matrix: logits, or square-root coordinates.
    :vartype field_coupling: keras.Variable
    :ivar coupling_normalizer: Turns each row of ``field_coupling`` into
        probabilities.
    :vartype coupling_normalizer: ProbabilityOutput
    :ivar scale: ``sqrt(head_dim)`` — the reciprocal of every sibling
        layer's convention in this package; ``call`` divides by it at
        ``q / self.scale``, where a sibling would multiply.
    :vartype scale: float
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        field_size: int = 512,
        max_seq_len: int = 128,
        dropout_rate: float = 0.0,
        use_bias: bool = True,
        gate_bias_init: float = 2.0,
        coupling_noise_stddev: float = 0.01,
        coupling_seed: Optional[int] = None,
        kernel_initializer: Union[str, keras.initializers.Initializer] = "glorot_uniform",
        bias_initializer: Union[str, keras.initializers.Initializer] = "zeros",
        kernel_regularizer: Optional[keras.regularizers.Regularizer] = None,
        bias_regularizer: Optional[keras.regularizers.Regularizer] = None,
        query_modulation_activation_type: str = "sigmoid",
        query_modulation_activation_args: Optional[Dict[str, Any]] = None,
        gate_activation_type: str = "sigmoid",
        gate_activation_args: Optional[Dict[str, Any]] = None,
        coupling_probability_type: str = "softmax",
        coupling_coordinate_radius: float = 2.0,
        **kwargs: Any,
    ) -> None:
        """
        Validate the configuration and create the projections and activations.

        The wave-kernel parameters and the coupling matrix are weights and are
        created in :meth:`build`. See the class docstring for the parameter
        reference.
        """
        super().__init__(**kwargs)

        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        # Shared implementation. Its message is byte-identical to the local check
        # this replaced - `f"dim ({dim}) must be divisible by num_heads
        # ({num_heads})"` - which
        # `test_wave_field_attention.py::test_invalid_dim_not_divisible` pins
        # with a `pytest.raises(match=...)`.
        validate_head_divisibility(dim, num_heads)
        if field_size <= 1:
            raise ValueError(f"field_size must be > 1, got {field_size}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if not (0.0 <= dropout_rate <= 1.0):
            raise ValueError(f"dropout_rate must be in [0, 1], got {dropout_rate}")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.field_size = field_size
        self.max_seq_len = max_seq_len
        self.dropout_rate = dropout_rate
        self.use_bias = use_bias
        self.gate_bias_init = gate_bias_init
        self.coupling_noise_stddev = coupling_noise_stddev
        self.coupling_seed = coupling_seed
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.bias_regularizer = keras.regularizers.get(bias_regularizer)
        self.query_modulation_activation_type = query_modulation_activation_type
        self.query_modulation_activation_args = query_modulation_activation_args
        self.gate_activation_type = gate_activation_type
        self.gate_activation_args = gate_activation_args
        self.scale = math.sqrt(self.head_dim)
        self._field_stride = float((field_size - 1) / max(max_seq_len - 1, 1))

        # DECISION plan-2026-12-17T024929-19412a61/D-005
        # The coupling weight has its own argument, checked by the free-weight helper. Do NOT
        # rename it to `probability_type` and do NOT send it through
        # `common.validate_logit_probability_type`: in this package those are the score
        # normalizer and its rule, and that rule refuses `square_root_simplex`. `field_coupling`
        # is a free weight, not a score, so it takes the square root. See decisions.md D-005.
        (
            self.coupling_probability_type,
            self.coupling_coordinate_radius,
            self.coupling_normalizer,
        ) = free_weight_normalizer(
            self,
            coupling_probability_type,
            coupling_coordinate_radius,
            name="coupling_normalizer",
            type_argument="coupling_probability_type",
            radius_argument="coupling_coordinate_radius",
        )

        dense_kw: Dict[str, Any] = {
            "use_bias": self.use_bias,
            "bias_initializer": self.bias_initializer,
            "kernel_regularizer": self.kernel_regularizer,
            "bias_regularizer": self.bias_regularizer,
        }

        # DECISION plan-2026-10-26T125959-7af851e5/D-056: only the first projection (`qkv_proj`) keeps
        # `self.kernel_initializer`; every other one takes `clone_initializer(...)` at its own
        # site. One seedless instance handed to all of them replays one sample at every
        # site (measured: 1 of 3 compared kernel pairs of this layer were the same random numbers,
        # tests/test_layers/test_attention/test_the_attention_projections_draw_independently.py).
        # Do not hand the shared instance back to the others, and do not clone it once in
        # `__init__` (every site would then share that one clone). The first site stays on the
        # instance so its seeded draw does not move (carve-out C-8). See decisions.md.
        self.qkv_proj = keras.layers.Dense(
            3 * dim, kernel_initializer=self.kernel_initializer, name="qkv_proj", **dense_kw)
        self.output_proj = keras.layers.Dense(
            dim, kernel_initializer=clone_initializer(self.kernel_initializer),
            name="output_proj", **dense_kw)

        self.gate_proj = keras.layers.Dense(
            dim,
            use_bias=True,
            kernel_initializer="zeros",
            bias_initializer=keras.initializers.Constant(self.gate_bias_init),
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            name="gate_proj",
        )

        self.dropout_layer: Optional[keras.layers.Dropout] = (
            keras.layers.Dropout(self.dropout_rate, name="dropout")
            if self.dropout_rate > 0.0
            else None
        )

        # Parameterized activations (default to sigmoid for both)
        self.query_modulation_activation = resolve_activation_layer(
            self.query_modulation_activation_type,
            name="query_modulation_activation",
            **(self.query_modulation_activation_args or {}),
        )
        self.gate_activation = resolve_activation_layer(
            self.gate_activation_type,
            name="gate_activation",
            **(self.gate_activation_args or {}),
        )

    # -----------------------------------------------------------------
    # build
    # -----------------------------------------------------------------

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """
        Build the sub-layers and create the kernel-bank and coupling weights.

        The three wave-kernel parameter vectors are initialized as linear ramps
        across heads, which is what gives the layer a bank of range scales rather
        than ``H`` copies of one kernel. The logits of ``field_coupling`` start at
        the identity plus noise. That is not the identity coupling: the heads
        start mixed, and before the noise each head keeps ``e / (e + H - 1)`` of
        itself (0.475 at ``H=4``, 0.280 at ``H=8``, 0.102 at ``H=25``). Under
        ``"square_root_simplex"`` the weight holds coordinates that start at the
        same probabilities.

        :param input_shape: Shape of the input tensor, ``(batch, seq_len, dim)``.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ValueError: If ``input_shape`` is not rank 3, or if its last
            dimension is known and does not equal ``dim``.
        """
        if self.built:
            return

        if len(input_shape) != 3:
            raise ValueError(f"Expected 3-D input (batch, seq_len, dim), got {input_shape}")
        if input_shape[-1] is not None and input_shape[-1] != self.dim:
            raise ValueError(f"Last dim ({input_shape[-1]}) must match dim ({self.dim})")

        H = self.num_heads

        self.qkv_proj.build(input_shape)
        self.gate_proj.build(input_shape)
        proj_shape = (input_shape[0], input_shape[1], self.dim)
        self.output_proj.build(proj_shape)
        if self.dropout_layer is not None:
            self.dropout_layer.build(proj_shape)

        # Build parameterized activations.
        # Query modulation acts on (B, H, N, D_h); content gate acts on (B, N, D).
        q_mod_shape = (input_shape[0], H, input_shape[1], self.head_dim)
        self.query_modulation_activation.build(q_mod_shape)
        self.gate_activation.build(proj_shape)

        # --- wave kernel parameters (per head) ---
        self.wave_frequency = self.add_weight(
            name="wave_frequency",
            shape=(H,),
            initializer=keras.initializers.Constant(
                [0.3 + (4.0 - 0.3) * i / max(H - 1, 1) for i in range(H)]
            ),
            trainable=True,
        )
        self.wave_damping = self.add_weight(
            name="wave_damping",
            shape=(H,),
            initializer=keras.initializers.Constant(
                [-3.0 + (0.5 - (-3.0)) * i / max(H - 1, 1) for i in range(H)]
            ),
            trainable=True,
        )
        self.wave_phase = self.add_weight(
            name="wave_phase",
            shape=(H,),
            initializer=keras.initializers.Constant(
                [math.pi * i / max(H - 1, 1) for i in range(H)]
            ),
            trainable=True,
        )

        # --- field coupling: identity + noise logits (Keras-seeded for reproducibility),
        # or the square-root coordinates that start at their softmax ---
        self.field_coupling = add_free_weight(
            self,
            name="field_coupling",
            shape=(H, H),
            initializer=IdentityPlusNoise(
                stddev=self.coupling_noise_stddev,
                seed=self.coupling_seed,
            ),
            probability_type=self.coupling_probability_type,
            coordinate_radius=self.coupling_coordinate_radius,
        )
        self.coupling_normalizer.build(self.field_coupling.shape)

        super().build(input_shape)

    # -----------------------------------------------------------------
    # helpers
    # -----------------------------------------------------------------

    def _compute_field_positions(self, seq_len: int) -> keras.KerasTensor:
        """
        Map token index to field position via ``i * stride``, clamped to ``[0, G-1]``.

        The mapping is absolute and monotonic, which is what makes the field a
        shared spatial medium rather than a permutation-invariant bag.

        :param seq_len: Current sequence length.
        :type seq_len: int
        :return: Float tensor of field positions with shape ``(seq_len,)``.
        :rtype: keras.KerasTensor
        """
        seq_idx = keras.ops.cast(keras.ops.arange(seq_len), "float32")
        return keras.ops.clip(seq_idx * self._field_stride, 0.0, float(self.field_size - 1))

    def _build_scatter_gather_matrices(
        self, field_pos: keras.KerasTensor
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Build bilinear interpolation matrices for scatter ``(G, N)`` and gather ``(N, G)``.

        Each token's mass is split between the two cells bracketing its
        (fractional) field position. That two-cell span is one of the reasons
        field-grid causality does not imply token-level causality; see the module
        docstring's Causality section.

        :param field_pos: Float field positions of shape ``(N,)``.
        :type field_pos: keras.KerasTensor
        :return: Tuple of ``(scatter_mat, gather_mat)``.
        :rtype: Tuple[keras.KerasTensor, keras.KerasTensor]
        """
        G = self.field_size

        idx_lo = keras.ops.cast(keras.ops.floor(field_pos), "int32")
        idx_lo = keras.ops.clip(idx_lo, 0, G - 2)
        idx_hi = idx_lo + 1

        frac = keras.ops.clip(field_pos - keras.ops.cast(idx_lo, "float32"), 0.0, 1.0)
        w_lo = 1.0 - frac
        w_hi = frac

        # Both (N, G).
        lo_oh = keras.ops.one_hot(idx_lo, G, dtype="float32")
        hi_oh = keras.ops.one_hot(idx_hi, G, dtype="float32")

        # Build gather first, then transpose once. Building both from scratch
        # would cost three transposes.
        # Shape: (N, G)
        gather_mat = (
            lo_oh * keras.ops.expand_dims(w_lo, -1)
            + hi_oh * keras.ops.expand_dims(w_hi, -1)
        )
        # Shape: (G, N)
        scatter_mat = keras.ops.transpose(gather_mat)
        return scatter_mat, gather_mat

    def _build_wave_kernels_fft(self) -> Tuple[keras.KerasTensor, keras.KerasTensor]:
        """Build left-aligned causal damped-wave kernels in frequency domain.

        Each head has a kernel
        ``k_h(t) = exp(-softplus(damping_h) * t) * cos(freq_h * t + phase_h)``.
        Kernels are L1-normalised, zero-padded to ``2G``, and rfft'd. The L1
        normalisation is what keeps a slow-damping head from dominating a
        fast-damping one purely by having more mass.

        :return: ``(real, imag)`` each of shape ``(H, G+1)``.
        :rtype: Tuple[keras.KerasTensor, keras.KerasTensor]
        """
        G = self.field_size
        t = keras.ops.cast(keras.ops.arange(G), "float32")

        # Force fp32 for the kernel even under mixed-precision: wave params
        # are autocast to compute_dtype (e.g. fp16) when read here, but the
        # kernel feeds an FFT pipeline that runs in fp32.
        alpha = keras.ops.softplus(keras.ops.cast(self.wave_damping, "float32"))
        omega = keras.ops.cast(self.wave_frequency, "float32")
        phi = keras.ops.cast(self.wave_phase, "float32")

        alpha = keras.ops.expand_dims(alpha, 1)
        omega = keras.ops.expand_dims(omega, 1)
        phi = keras.ops.expand_dims(phi, 1)
        t = keras.ops.expand_dims(t, 0)

        kernels = keras.ops.exp(-alpha * t) * keras.ops.cos(omega * t + phi)

        norm = keras.ops.maximum(keras.ops.sum(keras.ops.abs(kernels), axis=1, keepdims=True), 1e-8)
        kernels = kernels / norm

        kernels_padded = keras.ops.pad(kernels, [[0, 0], [0, G]])
        return keras.ops.rfft(kernels_padded)

    def _wave_convolve(
        self,
        field: keras.KerasTensor,
        kernel_fft: Tuple[keras.KerasTensor, keras.KerasTensor],
    ) -> keras.KerasTensor:
        """
        Per-head FFT convolution on the field grid.

        Both operands are zero-padded to ``2G`` so the circular FFT convolution
        yields the linear one; the result is then truncated back to ``G``, which
        preserves the kernel's left-alignment and hence field-grid causality.
        The pipeline runs in float32 regardless of policy.

        :param field: Field tensor of shape ``(B, H, G, D_h)``.
        :type field: keras.KerasTensor
        :param kernel_fft: Tuple of ``(real, imag)`` kernel spectra.
        :type kernel_fft: Tuple[keras.KerasTensor, keras.KerasTensor]
        :return: Convolved field of shape ``(B, H, G, D_h)``, back in the input's
            dtype.
        :rtype: keras.KerasTensor
        """
        G = self.field_size

        # Run FFT pipeline in float32 for stability under mixed-precision
        # (fp16 / bf16) training. Cast back to the input dtype at the end.
        in_dtype = field.dtype
        field32 = keras.ops.cast(field, "float32")
        # Move the grid axis last so the FFT runs along it.
        # Shape: (B, H, G, D_h) -> (B, H, D_h, G)
        field_t = keras.ops.transpose(field32, (0, 1, 3, 2))
        field_padded = keras.ops.pad(field_t, [[0, 0], [0, 0], [0, 0], [0, G]])

        field_re, field_im = keras.ops.rfft(field_padded)

        # kernel_fft components are already float32 (built from float32 t).
        kern_re, kern_im = kernel_fft
        kern_re = keras.ops.reshape(kern_re, (1, self.num_heads, 1, -1))
        kern_im = keras.ops.reshape(kern_im, (1, self.num_heads, 1, -1))

        conv_re = field_re * kern_re - field_im * kern_im
        conv_im = field_re * kern_im + field_im * kern_re

        convolved = keras.ops.irfft((conv_re, conv_im))
        convolved = convolved[..., :G]
        convolved = keras.ops.transpose(convolved, (0, 1, 3, 2))

        return keras.ops.cast(convolved, in_dtype)

    def _apply_field_coupling(self, field: keras.KerasTensor) -> keras.KerasTensor:
        """Mix the heads at each spatial position with row probabilities.

        ``coupling_normalizer`` reads each row of ``field_coupling`` as a
        distribution over heads: a softmax of logits, or ``u**2 / sum(u**2)``
        of square-root coordinates. It is the layer's only normalization to
        probabilities, and it is over a learned ``(H, H)`` matrix, never over
        token scores. Mixing happens at the same field position, so it cannot
        move information along the grid and does not disturb field-grid
        causality.

        :param field: Field tensor of shape ``(B, H, G, D_h)``.
        :type field: keras.KerasTensor
        :return: Coupled field of shape ``(B, H, G, D_h)``.
        :rtype: keras.KerasTensor
        """
        coupling = self.coupling_normalizer(self.field_coupling)
        # Direct 4D einsum — avoids the flatten + 3D einsum + reshape cycle.
        # Cast coupling to field.dtype so this works under mixed-precision:
        # the square-root normalizer returns the variable dtype (float32 under
        # an fp16 policy), and the field is in the compute dtype.
        coupling = keras.ops.cast(coupling, field.dtype)
        return keras.ops.einsum("hk,bkgd->bhgd", coupling, field)

    # -----------------------------------------------------------------
    # call
    # -----------------------------------------------------------------

    def call(
        self,
        inputs: keras.KerasTensor,
        attention_mask: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        """Forward pass through the wave-field attention mechanism.

        Project, deposit onto the field weighted by key magnitude, convolve,
        couple across heads, gather, then apply both gates and project out. The
        mask is applied twice: once to the deposits, so padded tokens emit
        nothing, and once to the output, so they read nothing.

        :param inputs: Input tensor of shape ``(B, N, D)``.
        :type inputs: keras.KerasTensor
        :param attention_mask: Optional float mask ``(B, N)``. ``1.0`` = valid,
            ``0.0`` = padding.
        :type attention_mask: Optional[keras.KerasTensor]
        :param training: Training mode flag.
        :type training: Optional[bool]
        :return: Output tensor of shape ``(B, N, D)``.
        :rtype: keras.KerasTensor
        """
        batch_size = keras.ops.shape(inputs)[0]
        seq_len = keras.ops.shape(inputs)[1]
        H = self.num_heads
        D_h = self.head_dim

        # Warn (Python-side, only when seq length is statically known) if
        # the runtime sequence exceeds max_seq_len: tokens beyond max_seq_len
        # alias to the boundary field cell, which is rarely intended.
        static_seq_len = inputs.shape[1] if hasattr(inputs, "shape") else None
        if isinstance(static_seq_len, int) and static_seq_len > self.max_seq_len:
            logger.warning(
                f"WaveFieldAttention: seq_len={static_seq_len} > max_seq_len="
                f"{self.max_seq_len}; tokens beyond max_seq_len alias onto the "
                f"last field cells. Increase max_seq_len for full resolution."
            )

        # 1. QKV projection -> (B, H, N, D_h) each
        qkv = self.qkv_proj(inputs)
        # DECISION plan_2026-05-07_47199c68/D-001: use keras.ops.split, not a
        # 5-D reshape plus transpose plus indexing -- split behaves the same across Keras 3 backends. See decisions.md.
        q, k, v = keras.ops.split(qkv, 3, axis=-1)
        # Split heads and move the head axis forward: (B, H, N, D_h) each.
        q = keras.ops.transpose(keras.ops.reshape(q, (batch_size, seq_len, H, D_h)), (0, 2, 1, 3))
        k = keras.ops.transpose(keras.ops.reshape(k, (batch_size, seq_len, H, D_h)), (0, 2, 1, 3))
        v = keras.ops.transpose(keras.ops.reshape(v, (batch_size, seq_len, H, D_h)), (0, 2, 1, 3))

        # 2. Field positions + scatter/gather matrices
        # Built in float32 for index precision, then cast to compute_dtype
        # so the einsum below works under mixed-precision policies.
        field_pos = self._compute_field_positions(seq_len)
        scatter_mat, gather_mat = self._build_scatter_gather_matrices(field_pos)
        scatter_mat = keras.ops.cast(scatter_mat, self.compute_dtype)
        gather_mat = keras.ops.cast(gather_mat, self.compute_dtype)

        # 3. Deposit = V * ||K||
        k_mag = keras.ops.sqrt(keras.ops.sum(keras.ops.square(k), axis=-1, keepdims=True) + 1e-8)
        # The key magnitude replaces the pairwise score. Shape (B, H, N, D_h).
        deposit = v * k_mag

        # Mask the deposits, so padded tokens emit nothing onto the field.
        if attention_mask is not None:
            # Cast to the float compute dtype so bool and int masks are accepted.
            attention_mask = keras.ops.cast(attention_mask, self.compute_dtype)
            # (B, N) -> (B, 1, N, 1), broadcasting over heads and features.
            mask_4d = keras.ops.expand_dims(keras.ops.expand_dims(attention_mask, 1), -1)
            deposit = deposit * mask_4d

        # Scatter onto the field grid.
        field = keras.ops.einsum("gn,bhnd->bhgd", scatter_mat, deposit)

        # 4. FFT wave convolution
        kernel_fft = self._build_wave_kernels_fft()
        field = self._wave_convolve(field, kernel_fft)

        # 5. Multi-field coupling
        field = self._apply_field_coupling(field)

        # 6. Gather from field
        gathered = keras.ops.einsum("ng,bhgd->bhnd", gather_mat, field)

        # Gate 1, query modulation: which dimensions of the arrived field each
        # token reads. self.scale is sqrt(head_dim), not its reciprocal, so this divides.
        # Shape: (B, H, N, D_h)
        q_mod = self.query_modulation_activation(q / self.scale, training=training)
        gathered = gathered * q_mod

        # Gate 2, content gate: how much survives, computed from the raw
        # input, not from a projection of the field.
        # Shape: (B, N, D)
        gate = self.gate_activation(self.gate_proj(inputs), training=training)
        gate = keras.ops.reshape(gate, (batch_size, seq_len, H, D_h))
        # Shape: (B, H, N, D_h)
        gate = keras.ops.transpose(gate, (0, 2, 1, 3))
        output = gathered * gate

        # 9. Merge heads and project back to dim.
        # Shape: (B, H, N, D_h) -> (B, N, H, D_h) -> (B, N, dim)
        output = keras.ops.transpose(output, (0, 2, 1, 3))
        output = keras.ops.reshape(output, (batch_size, seq_len, self.dim))
        output = self.output_proj(output)

        # Mask the output too, so padded tokens read nothing back. The mask is
        # applied twice: once on deposit, once here.
        if attention_mask is not None:
            output = output * keras.ops.expand_dims(attention_mask, -1)

        # 10. Dropout
        if self.dropout_layer is not None:
            output = self.dropout_layer(output, training=training)

        return output

    # -----------------------------------------------------------------
    # shape inference + serialization
    # -----------------------------------------------------------------

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...],
    ) -> Tuple[Optional[int], ...]:
        """Compute the output shape from stored configuration only.

        The field size never appears here: the grid is internal, and the output
        projection returns to ``dim``.

        :param input_shape: Input shape ``(batch, seq_len, dim)``.
        :type input_shape: Tuple[Optional[int], ...]

        :return: Output shape ``(batch, seq_len, dim)`` — identical to the input.
        :rtype: Tuple[Optional[int], ...]
        """
        # Output is always (B, N, dim) regardless of input last-dim resolution.
        return (input_shape[0], input_shape[1], self.dim)

    def get_config(self) -> Dict[str, Any]:
        """Return the full constructor configuration for serialization.

        ``coupling_seed`` is included, which is what makes a rebuild-from-config
        reproducible without a global seed.

        :return: Config dict covering every ``__init__`` argument.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "num_heads": self.num_heads,
            "field_size": self.field_size,
            "max_seq_len": self.max_seq_len,
            "dropout_rate": self.dropout_rate,
            "use_bias": self.use_bias,
            "gate_bias_init": self.gate_bias_init,
            "coupling_noise_stddev": self.coupling_noise_stddev,
            "coupling_seed": self.coupling_seed,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
            "kernel_regularizer": keras.regularizers.serialize(self.kernel_regularizer),
            "bias_regularizer": keras.regularizers.serialize(self.bias_regularizer),
            "query_modulation_activation_type": self.query_modulation_activation_type,
            "query_modulation_activation_args": self.query_modulation_activation_args,
            "gate_activation_type": self.gate_activation_type,
            "gate_activation_args": self.gate_activation_args,
            "coupling_probability_type": self.coupling_probability_type,
            "coupling_coordinate_radius": self.coupling_coordinate_radius,
        })
        return config

# ---------------------------------------------------------------------