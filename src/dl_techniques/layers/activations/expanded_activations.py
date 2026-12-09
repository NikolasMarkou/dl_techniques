"""
Gated activations, plus expanded-range variants with a trainable gate width.

Every activation here has the shape ``f(x) = x * gate(x)``. The gate is a
squashing function -- ``erf``, ``sigmoid`` or ``arctan`` -- mapped into
``(0, 1)``. GELU and SiLU are the plain versions. The three ``x``-prefixed
variants add one trainable scalar ``alpha`` and widen the gate to
``g * (1 + 2*alpha) - alpha``, which stretches its range from ``(0, 1)`` to
``(-alpha, 1 + alpha)``. Negative ``alpha`` narrows it instead. ``EluPlusOne``
is the odd one out: a strictly positive activation for rate parameters, with
no gate at all.

``alpha`` initializes to zeros, so an untrained ``xGELU`` is bit-for-bit
``GELU`` and an untrained ``xSiLU`` is bit-for-bit ``SiLU`` (measured
elementwise maximum difference 0.0 on both). The variants cost nothing until
the optimizer moves ``alpha``.

The three gates behave differently in the tail, which is what to pick on.
Measured at ``x = 10``, the distance from full saturation ``1 - gate(x)`` is
0.0 for ``erf`` (saturated exactly, in float64), 4.540e-05 for ``sigmoid``
and 3.173e-02 for ``arctan``. The arctan gate decays polynomially rather than
exponentially, so it never really saturates.

All layers subclass ``BaseActivation``, are element-wise, and preserve input
shape. ``get_activation`` builds one by name.

Reference:
    Huang, A. H. (2023). Expanded Gating Ranges Improve Activation Functions.
"""

import math

import keras
from typing import Optional, Union, Tuple, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import (
    ElementwiseActivationMixin, require_finite,
)
from dl_techniques.layers.activations.exact_activations import exact_gelu
from dl_techniques.utils.keras_registration import register_dl_technique


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.expanded_activations")
class BaseActivation(ElementwiseActivationMixin, keras.layers.Layer):
    """Common base for the activation layers in this module.

    Forwards ``trainable``, ``name`` and ``dtype`` to ``keras.layers.Layer``.
    :class:`~dl_techniques.layers.activations.common.ElementwiseActivationMixin`
    supplies the identity ``compute_output_shape`` (correct for every
    element-wise activation below) and ``compute_mask``, so every subclass
    carries an implicit Keras mask through with no warning. It owns no weights
    and defines no ``call``; a subclass supplies that.

    **Architecture Overview:**

    .. code-block:: text

                x  [..., F]
                      ▼
        ┌───────────────────────────┐
        │ f(x), defined by subclass │
        └─────────────┬─────────────┘
                      ▼
                y  [..., F]

    ``F`` stands for the trailing feature dimension, but nothing here reads
    the shape: the transform is element-wise over the whole tensor.

    :param trainable: Whether the layer's variables are trainable. Defaults
        to True. Only the ``ExpandedActivation`` subclasses own a variable.
    :type trainable: bool
    :param name: Name of the layer. ``None`` lets Keras generate one.
    :type name: Optional[str]
    :param dtype: Dtype or dtype policy for the layer.
    :type dtype: Optional[Union[str, keras.ops.dtype]]
    :param kwargs: Additional keyword arguments passed to the parent class.
    """

    def __init__(
        self,
        trainable: bool = True,
        name: Optional[str] = None,
        dtype: Optional[Union[str, keras.ops.dtype]] = None,
        **kwargs: Any
    ) -> None:
        """Forward the standard Layer arguments to the base class.

        :param trainable: Whether the layer's variables are trainable.
        :type trainable: bool
        :param name: Name of the layer.
        :type name: Optional[str]
        :param dtype: Dtype or dtype policy for the layer.
        :type dtype: Optional[Union[str, keras.ops.dtype]]
        :param kwargs: Additional keyword arguments passed to the parent
            class.
        """
        super().__init__(
            trainable=trainable,
            name=name,
            dtype=dtype,
            **kwargs
        )

    def get_config(self) -> Dict[str, Any]:
        """Return the layer configuration for serialization.

        Adds nothing to the base class config; this layer stores no
        configuration of its own.

        :return: Dictionary containing the layer configuration.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        return config


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.expanded_activations")
class GELU(BaseActivation):
    """Exact GELU: ``x * 0.5 * (1 + erf(x / sqrt(2)))``.

    The gate is the standard normal CDF, so the output is ``x`` weighted by
    the probability that a standard normal draw falls below ``x``. It is
    smooth everywhere and non-monotonic: it dips slightly below zero for
    small negative inputs before returning to zero.

    This is the exact form, not the tanh approximation. Measured on
    ``[-3, -1, 0, 1, 3]``, it matches
    ``keras.activations.gelu(x, approximate=False)`` elementwise, output
    ``[-0.00404978, -0.15865526, 0.0, 0.8413447, 2.9959502]``.

    **Architecture Overview:**

    .. code-block:: text

                x  [..., F]
                      ▼
        ┌───────────────────────────┐
        │ GELU(x) = 0.5 * x         │
        │   * (1 + erf(x/sqrt(2)))  │
        └─────────────┬─────────────┘
                      ▼
                y  [..., F]

    The erf gate saturates hard: measured at ``x = 10`` it reaches exactly
    1.0 in float64, so the gradient through the gate is gone there.

    References:
        Hendrycks, D., & Gimpel, K. (2016). Gaussian Error Linear Units (GELUs).
    """

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply exact GELU element-wise.

        :param inputs: The input tensor, any shape.
        :type inputs: keras.KerasTensor
        :return: Tensor of the same shape and dtype as ``inputs``.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-08-23T203721-009b7ccf/D-017
        # `keras.ops.sqrt(2.0)` returns a float32 TENSOR under every dtype policy, so
        # it met the float16 autocast input here and the divide raised TypeError on
        # ANY mixed-precision forward. Cast the constant, not `inputs`: casting
        # `inputs` to float32 opts every consumer out of mixed precision. See D-017.
        #
        # SUPERSEDED 2026-12-09 (plan-2026-12-09T143156-1f87a838/D-032) for the
        # MECHANISM only: the constant is no longer built here. `exact_gelu` writes
        # `x / 1.4142135623730951` with a Python float, which the backend converts in
        # the input's dtype, so the float32-tensor hazard this anchor repairs cannot
        # arise and the repair (cast the constant) is subsumed. The ruling above
        # stands: do NOT cast `inputs`, do NOT put a policy-blind float32 constant
        # back. Measured 2026-12-09 on 200001 points over [-12, 12]: `exact_gelu` is
        # bit-identical to the removed expression in float16, bfloat16, float32 and
        # float64 (decisions.md D-032), and
        # `tests/test_models/test_bert/test_precision_arm.py` stays green.
        return exact_gelu(inputs)


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.expanded_activations")
class SiLU(BaseActivation):
    """SiLU, also called Swish: ``x * sigmoid(x)``.

    Smooth everywhere, unlike ReLU, which has no derivative at zero. Like
    GELU it dips below zero for small negative inputs. Measured on
    ``[-3, -1, 0, 1, 3]`` it matches ``keras.activations.silu`` elementwise.
    ``call`` IS ``keras.ops.silu``, the same function ``BasisFunction`` calls.

    **Architecture Overview:**

    .. code-block:: text

                x  [..., F]
                      ▼
        ┌───────────────────────────┐
        │ SiLU(x) = x * sigmoid(x)  │
        └─────────────┬─────────────┘
                      ▼
                y  [..., F]

    The sigmoid gate saturates more slowly than GELU's erf gate: measured at
    ``x = 10``, ``1 - gate(x)`` is 4.540e-05 here against 0.0 for erf.
    """

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply SiLU element-wise.

        :param inputs: The input tensor, any shape.
        :type inputs: keras.KerasTensor
        :return: Tensor of the same shape and dtype as ``inputs``.
        :rtype: keras.KerasTensor
        """
        return keras.ops.silu(inputs)


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.expanded_activations")
class ExpandedActivation(BaseActivation):
    """Base for the gate-widening variants; owns the trainable ``alpha``.

    Adds one scalar weight, ``alpha``, and defines the shared formula
    ``f(x) = x * (gate(x) * (1 + 2*alpha) - alpha)``. A subclass supplies
    ``gate`` and the ``call`` that uses it; this class supplies only the
    weight, the config and the build.

    ``alpha`` widens the gate. Where ``gate(x)`` lives in ``(0, 1)``, the
    expanded gate lives in ``(-alpha, 1 + alpha)``. Measured on
    ``xSiLU(alpha=0.5)`` against ``[-3, -1, 0, 1, 3]``, the expanded gate runs
    ``[-0.405, 0.038, 0.5, 0.962, 1.405]``, so the activation can flip the
    sign of its own input where the plain version could only shrink it. A
    negative ``alpha`` narrows instead: at ``alpha = -0.25`` the gate is
    confined to ``(0.25, 0.75)``.

    **Architecture Overview:**

    .. code-block:: text

                       x  [..., F]
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
        ┌───────────┐        ┌─────────────────────┐
        │ identity  │        │ g = subclass gate(x)│
        │     x     │        │ e = g*(1+2a) - a    │
        └─────┬─────┘        └──────────┬──────────┘
              │                         │
              └────────────┬────────────┘
                           ▼  x * e
                       y  [..., F]

    ``a`` is the ``alpha`` weight. The left branch is the input tensor
    itself, not a sub-layer. ``alpha`` is a scalar of shape ``()``, one per
    layer, shared across every element -- it is not per-feature.

    :param alpha_initializer: Initializer for ``alpha``. Defaults to
        ``'zeros'``, which makes each variant start out identical to its
        plain counterpart.
    :type alpha_initializer: Union[str, keras.initializers.Initializer]
    :param alpha_regularizer: Regularizer for ``alpha``. Defaults to
        ``None``.
    :type alpha_regularizer: Optional[keras.regularizers.Regularizer]
    :param alpha_constraint: Constraint for ``alpha``. Defaults to ``None``,
        so nothing stops training from driving ``alpha`` negative and
        narrowing the gate.
    :type alpha_constraint: Optional[keras.constraints.Constraint]
    :param kwargs: Additional keyword arguments passed to the parent class.

    :ivar alpha: The scalar gate-width weight. ``None`` until ``build`` runs.
    :vartype alpha: Optional[keras.Variable]

    Note:
        ``alpha`` is created with ``dtype=self.dtype``, which is the layer's
        variable dtype. Measured under ``dtype="mixed_float16"``:
        ``variable_dtype`` is float32 and ``alpha.dtype`` is float32 while
        ``compute_dtype`` is float16, so the weight itself stays in full
        precision. Passing ``dtype="float16"`` outright does put ``alpha`` in
        float16.
    """

    def __init__(
        self,
        alpha_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
        alpha_regularizer: Optional[keras.regularizers.Regularizer] = None,
        alpha_constraint: Optional[keras.constraints.Constraint] = None,
        **kwargs: Any
    ) -> None:
        """Resolve the ``alpha`` initializer, regularizer and constraint.

        The weight itself is created in ``build``.

        :param alpha_initializer: Initializer for ``alpha``. Defaults to
            ``'zeros'``.
        :type alpha_initializer: Union[str, keras.initializers.Initializer]
        :param alpha_regularizer: Regularizer for ``alpha``.
        :type alpha_regularizer: Optional[keras.regularizers.Regularizer]
        :param alpha_constraint: Constraint for ``alpha``.
        :type alpha_constraint: Optional[keras.constraints.Constraint]
        :param kwargs: Additional keyword arguments passed to the parent
            class.
        """
        super().__init__(**kwargs)

        # Store configuration parameters
        self.alpha_initializer = keras.initializers.get(alpha_initializer)
        self.alpha_regularizer = keras.regularizers.get(alpha_regularizer)
        self.alpha_constraint = keras.constraints.get(alpha_constraint)

        # Initialize weight attribute - created in build()
        self.alpha = None

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the scalar ``alpha`` weight.

        The shape is ``()``, so ``alpha`` does not depend on
        ``input_shape``; the argument is only forwarded to the base class.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        """
        if self.built:
            return

        self.alpha = self.add_weight(
            name='alpha',
            shape=(),
            initializer=self.alpha_initializer,
            regularizer=self.alpha_regularizer,
            constraint=self.alpha_constraint,
            trainable=True,
            dtype=self.dtype
        )
        super().build(input_shape)

    def get_config(self) -> Dict[str, Any]:
        """Return the layer configuration for serialization.

        Serializes how ``alpha`` is set up, not its value; the value travels
        with the weights. Measured on a saved and reloaded ``xGELU``: an
        ``alpha`` of 0.37 comes back as 0.37.

        :return: Dictionary containing the layer configuration including
            alpha parameter configuration.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            'alpha_initializer': keras.initializers.serialize(self.alpha_initializer),
            'alpha_regularizer': keras.regularizers.serialize(self.alpha_regularizer),
            'alpha_constraint': keras.constraints.serialize(self.alpha_constraint),
        })
        return config


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.expanded_activations")
class xATLU(ExpandedActivation):
    """Expanded ArcTan Linear Unit: an arctan gate with trainable width.

    Computes ``gate(x) = (arctan(x) + pi/2) / pi`` and then
    ``x * (gate(x) * (1 + 2*alpha) - alpha)``.

    The arctan gate is the one that does not saturate. Measured ``1 -
    gate(x)`` at ``x = 10``: 3.173e-02 here, against 4.540e-05 for the
    sigmoid gate and 0.0 for the erf gate. Its tail decays like ``1/x``, not
    exponentially, so far-out inputs still carry gradient through the gate.
    It is not the gentler gate near the origin -- its slope at zero is
    0.318310, steeper than sigmoid's 0.250000 and shallower than erf's
    0.398942.

    Note that this module ships no plain ``ATLU``; the arctan gate appears
    only in this expanded form.

    **Architecture Overview:**

    .. code-block:: text

                       x  [..., F]
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
        ┌───────────┐        ┌─────────────────────┐
        │ identity  │        │ g = (atan(x) + pi/2)│
        │     x     │        │     / pi            │
        │           │        │ e = g*(1+2a) - a    │
        └─────┬─────┘        └──────────┬──────────┘
              │                         │
              └────────────┬────────────┘
                           ▼  x * e
                       y  [..., F]

    ``a`` is the ``alpha`` weight, and ``pi`` is ``math.pi`` -- a Python
    float, so it promotes to the input's dtype and needs no cast.

    :param alpha_initializer: Initializer for ``alpha``. Defaults to
        ``'zeros'``.
    :type alpha_initializer: Union[str, keras.initializers.Initializer]
    :param alpha_regularizer: Regularizer for ``alpha``. Defaults to
        ``None``.
    :type alpha_regularizer: Optional[keras.regularizers.Regularizer]
    :param alpha_constraint: Constraint for ``alpha``. Defaults to ``None``.
    :type alpha_constraint: Optional[keras.constraints.Constraint]
    :param kwargs: Additional keyword arguments passed to the parent class.
    """

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply xATLU element-wise.

        :param inputs: The input tensor, any shape.
        :type inputs: keras.KerasTensor
        :return: Tensor of the same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        gate = (keras.ops.arctan(inputs) + math.pi / 2) / math.pi
        return inputs * (gate * (1 + 2 * self.alpha) - self.alpha)


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.expanded_activations")
class xGELU(ExpandedActivation):
    """Expanded GELU: the erf gate with trainable width.

    Computes ``gate(x) = 0.5 * (1 + erf(x / sqrt(2)))`` and then
    ``x * (gate(x) * (1 + 2*alpha) - alpha)``.

    With the default ``alpha_initializer='zeros'`` this is exactly ``GELU``
    at initialization -- measured elementwise maximum difference 0.0 against
    ``GELU`` on ``[-3, -1, 0, 1, 3]``. Training then moves ``alpha`` and the
    two diverge.

    **Architecture Overview:**

    .. code-block:: text

                       x  [..., F]
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
        ┌───────────┐        ┌─────────────────────┐
        │ identity  │        │ g = 0.5*(1 +        │
        │     x     │        │     erf(x/sqrt(2))) │
        │           │        │ e = g*(1+2a) - a    │
        └─────┬─────┘        └──────────┬──────────┘
              │                         │
              └────────────┬────────────┘
                           ▼  x * e
                       y  [..., F]

    ``a`` is the ``alpha`` weight. The gate is ``exact_gelu``, whose
    ``sqrt(2)`` is a Python float in the input's dtype; see the anchor in
    ``call``.

    :param alpha_initializer: Initializer for ``alpha``. Defaults to
        ``'zeros'``.
    :type alpha_initializer: Union[str, keras.initializers.Initializer]
    :param alpha_regularizer: Regularizer for ``alpha``. Defaults to
        ``None``.
    :type alpha_regularizer: Optional[keras.regularizers.Regularizer]
    :param alpha_constraint: Constraint for ``alpha``. Defaults to ``None``.
    :type alpha_constraint: Optional[keras.constraints.Constraint]
    :param kwargs: Additional keyword arguments passed to the parent class.
    """

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply xGELU element-wise.

        :param inputs: The input tensor, any shape.
        :type inputs: keras.KerasTensor
        :return: Tensor of the same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-08-23T203721-009b7ccf/D-017
        # Same policy-blind float32 constant as `GELU.call` above, same repair. Do
        # NOT revert to the bare `keras.ops.sqrt(2.0)`. See decisions.md D-017.
        #
        # SUPERSEDED 2026-12-09 (plan-2026-12-09T143156-1f87a838/D-032) for the
        # MECHANISM only, as in `GELU.call`: the gate comes from `exact_gelu`, which
        # holds the constant as a Python float. `x * gate(x)` is `exact_gelu(x)`, so
        # `x * (gate * (1 + 2a) - a)` is written `exact_gelu(x) * (1 + 2a) - a * x`
        # (algebraically the same; at the default `alpha = 0` it is `exact_gelu(x)`
        # itself, bit-identical to the old composition; at a non-zero alpha the two
        # differ by one rounding, 1.9e-6 in float32 at values near 18). The ruling
        # stands: do NOT build the constant here again.
        return exact_gelu(inputs) * (1 + 2 * self.alpha) - self.alpha * inputs


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.expanded_activations")
class xSiLU(ExpandedActivation):
    """Expanded SiLU: the sigmoid gate with trainable width.

    Computes ``gate(x) = sigmoid(x)`` and then
    ``x * (gate(x) * (1 + 2*alpha) - alpha)``.

    With the default ``alpha_initializer='zeros'`` this is exactly ``SiLU``
    at initialization -- measured elementwise maximum difference 0.0 against
    ``SiLU`` on ``[-3, -1, 0, 1, 3]``.

    **Architecture Overview:**

    .. code-block:: text

                       x  [..., F]
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
        ┌───────────┐        ┌─────────────────────┐
        │ identity  │        │ g = sigmoid(x)      │
        │     x     │        │ e = g*(1+2a) - a    │
        └─────┬─────┘        └──────────┬──────────┘
              │                         │
              └────────────┬────────────┘
                           ▼  x * e
                       y  [..., F]

    ``a`` is the ``alpha`` weight. No constant is created here, so this
    variant has no dtype-policy hazard of the kind ``GELU`` and ``xGELU``
    carry.

    :param alpha_initializer: Initializer for ``alpha``. Defaults to
        ``'zeros'``.
    :type alpha_initializer: Union[str, keras.initializers.Initializer]
    :param alpha_regularizer: Regularizer for ``alpha``. Defaults to
        ``None``.
    :type alpha_regularizer: Optional[keras.regularizers.Regularizer]
    :param alpha_constraint: Constraint for ``alpha``. Defaults to ``None``.
    :type alpha_constraint: Optional[keras.constraints.Constraint]
    :param kwargs: Additional keyword arguments passed to the parent class.
    """

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply xSiLU element-wise.

        :param inputs: The input tensor, any shape.
        :type inputs: keras.KerasTensor
        :return: Tensor of the same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        gate = keras.ops.sigmoid(inputs)
        return inputs * (gate * (1 + 2 * self.alpha) - self.alpha)


# ---------------------------------------------------------------------


def elu_plus_one_plus_epsilon(x: keras.KerasTensor, epsilon: float) -> keras.KerasTensor:
    """Return ``ELU(x) + 1 + epsilon``, which is strictly positive.

    Computed as ``exp(min(x, 0)) + relu(x) + epsilon``. ``ELU(x) + 1`` is
    ``exp(x)`` for ``x <= 0`` and ``x + 1`` above, so the two forms are the same
    function; the second never forms ``expm1(x) + 1``, whose ``(e - 1) + 1``
    cancellation keeps one float32 ulp of 1.0 (6e-8) and so has a relative error
    of 0.35% at ``x = -14``, 2.6% at ``-15`` and 5.9% at ``-16``. Measured on
    this form, with an ``epsilon`` too small to show: 2.9e-8, 1.9e-8 and 4.4e-8
    (``test_the_relative_error_against_exp_is_below_1e_minus_6``).

    ``epsilon`` lifts the output clear of zero for a rate or scale parameter that
    has to stay positive, such as the lambda of an exponential distribution. It
    is the floor of the guarantee: the output is never below ``epsilon``, and
    there is no margin beyond it. The function takes it as an argument and reads
    no global; ``EluPlusOne`` resolves ``None`` to ``keras.config.epsilon()``
    once, at construction.

    :param x: Input tensor.
    :type x: keras.KerasTensor
    :param epsilon: Floor added to the result. Python float, so the backend
        converts it in the dtype of ``x``.
    :type epsilon: float
    :return: Tensor of the same shape as ``x``, every element at least ``epsilon``.
    :rtype: keras.KerasTensor
    """
    # DECISION plan-2026-12-09T143156-1f87a838/D-032
    # Do NOT write `keras.ops.elu(x) + 1.0 + epsilon`: `elu` is `expm1` below 0, and
    # `expm1(x) + 1` rounds to the grid of 1.0 (6e-8), so the result is wrong by 0.35%
    # at x = -14 and by 5.9% at -16, where the output is a rate whose log enters a
    # likelihood. The split `exp(min(x, 0)) + relu(x)` has no cancellation and the
    # same gradient (exp(x) below 0, 1 above). Do NOT write `maximum(x, 0.0)` for the
    # second term (the audit's snippet): on TensorFlow `Minimum` and `Maximum` both
    # hand the whole gradient to `x` at a tie, so the derivative at x = 0 is
    # exp(0) + 1 = 2 instead of ELU's 1 (measured); `relu` has gradient 0 at 0, which
    # restores 1. See decisions.md D-032.
    return keras.ops.exp(keras.ops.minimum(x, 0.0)) + keras.ops.relu(x) + epsilon


@register_dl_technique("dl_techniques.layers.activations.expanded_activations")
class EluPlusOne(BaseActivation):
    """Layer wrapper around :func:`elu_plus_one_plus_epsilon`.

    Computes ``ELU(x) + 1 + epsilon``, so every output is strictly positive.
    Intended for heads that emit a rate or scale parameter. Owns no weights.

    **Architecture Overview:**

    .. code-block:: text

                x  [..., F]
                      ▼
        ┌───────────────────────────┐
        │ exp(min(x, 0))            │
        │   + relu(x) + epsilon     │
        └─────────────┬─────────────┘
                      ▼
                y  [..., F],  y >= epsilon

    ``epsilon`` is resolved in ``__init__`` (``None`` means
    ``keras.config.epsilon()`` at that moment) and serialized resolved, so a
    later ``keras.config.set_epsilon`` does not change a built layer, and a
    reloaded layer keeps the floor it was built with.

    :param epsilon: Floor added to the output. ``None`` resolves to
        ``keras.config.epsilon()``. Must be a positive finite number.
    :type epsilon: Optional[float]
    :param kwargs: Additional keyword arguments passed to the parent class.

    :raises ValueError: If ``epsilon`` is given and is not a positive finite
        number (``nan``, ``inf`` and ``bool`` are rejected).
    """

    def __init__(self, epsilon: Optional[float] = None, **kwargs: Any) -> None:
        """Resolve and validate ``epsilon``.

        :param epsilon: Floor added to the output; ``None`` means
            ``keras.config.epsilon()``.
        :type epsilon: Optional[float]
        :param kwargs: Additional keyword arguments for the parent class.
        :raises ValueError: If ``epsilon`` is given and is not positive and finite.
        """
        super().__init__(**kwargs)
        if epsilon is not None:
            epsilon = require_finite("epsilon", epsilon, positive=True)
        self.epsilon = epsilon if epsilon is not None else keras.config.epsilon()

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply ``ELU(x) + 1 + epsilon`` element-wise.

        :param inputs: The input tensor, any shape.
        :type inputs: keras.KerasTensor
        :return: Strictly positive tensor of the same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        return elu_plus_one_plus_epsilon(inputs, self.epsilon)

    def get_config(self) -> Dict[str, Any]:
        """Return the layer configuration, with ``epsilon`` as the resolved number.

        :return: The base config plus ``epsilon``.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config["epsilon"] = self.epsilon
        return config


# ---------------------------------------------------------------------


def get_activation(activation_name: str) -> BaseActivation:
    """Build one of this module's activation layers by name.

    The name is lowercased and stripped first, so ``'  xAtLu  '`` resolves to
    ``xATLU``. The layer is constructed with its defaults; there is no way to
    pass an initializer or a constraint through this function. This is a
    module-local convenience, separate from the package-level
    ``create_activation_layer`` factory.

    Supported activation names: ``'gelu'``, ``'silu'``, ``'xatlu'``,
    ``'xgelu'``, ``'xsilu'``, ``'elu_plus_one'``.

    :param activation_name: Name of the desired activation function
        (case-insensitive, surrounding whitespace ignored).
    :type activation_name: str
    :return: A new, default-constructed instance of the named class.
    :rtype: BaseActivation
    :raises ValueError: If ``activation_name`` is not one of the six names
        above. The message lists them.
    """
    activations = {
        'gelu': GELU,
        'silu': SiLU,
        'xatlu': xATLU,
        'xgelu': xGELU,
        'xsilu': xSiLU,
        'elu_plus_one': EluPlusOne,
    }

    activation_class = activations.get(activation_name.lower().strip())
    if activation_class is None:
        raise ValueError(
            f"Unknown activation: '{activation_name}'. "
            f"Available activations: {list(activations.keys())}"
        )

    return activation_class()

# ---------------------------------------------------------------------
