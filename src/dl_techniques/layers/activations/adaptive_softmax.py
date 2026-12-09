"""
Softmax with an entropy-driven inverse temperature.

A softmax spreads its probability mass out as the number of classes grows, so
with many classes a model cannot express high confidence, which is worst
exactly where you want it: an out-of-distribution input with more classes than
the model saw in training. This layer sharpens the distribution by multiplying
the logits by an inverse temperature ``beta >= 1`` chosen per sample from the
Shannon entropy ``H`` of an initial plain softmax.

The pipeline is the one of Figure 4 of the reference: softmax -> Shannon
entropy ``H`` -> ``beta = max(polyval(coeffs, H), 1)`` -> softmax of
``logits * beta``, with ``beta = 1`` (a plain softmax) wherever
``H <= entropy_threshold``. ``coeffs`` are ordered highest degree first, as in
``numpy.polyval``. Read the ``AdaptiveTemperatureSoftmax`` class docstring
before using this: the fitted polynomial is a property of the paper's fit, not
a monotone sharpening schedule.

References:
    - P. Velickovic, C. Perivolaropoulos, F. Barbero and R. Pascanu, "softmax is
      not enough (for sharp out-of-distribution)", arXiv:2410.01104, 2024
      (Figure 4: the adaptive temperature).

"""

import keras
from typing import Optional, Tuple, List, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
    check_axis,
    dtype_name,
    require_bool,
    require_finite,
    validate_axis_arg,
    widened_dtype,
)
from dl_techniques.utils.logger import logger
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

#: The coefficients of the reference listing (``poly_fit``), highest degree first.
_PAPER_COEFFS = (-0.037, 0.481, -2.3, 4.917, -1.791)

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.adaptive_softmax")
class AdaptiveTemperatureSoftmax(keras.layers.Layer):
    """Softmax whose inverse temperature is chosen per sample from its entropy.

    Runs a plain softmax on the logits, measures the Shannon entropy ``H`` of
    the result over ``axis``, maps ``H`` to an inverse temperature ``beta`` and
    returns ``softmax(logits * beta)``. ``beta > 1`` sharpens the distribution.
    Output shape equals input shape and every slice along ``axis`` sums to 1.

    The layer owns no weights. It carries an implicit Keras mask (from
    ``Embedding(mask_zero=True)`` or ``Masking``) to its output without
    applying it: the entropy and both softmaxes run over the whole axis.

    **Architecture Overview:**

    .. code-block:: text

                   x  logits  [B, ..., C, ...]
                      |
                      +-----------------------+
                      v                       |
        +---------------------------+         |
        | p = softmax(x, axis)      |         |
        +-------------+-------------+         |
                      v                       |
        +---------------------------+         |
        | p clipped to [eps, 1-eps] |         |
        | H = -sum(p * log p)       |         |
        +-------------+-------------+         |
                      v                       |
        +---------------------------+         |
        | beta = where(H > thr,     |         |
        |   max(polyval(c, H), 1),  |         |
        |   1)                      |         |
        | beta = min(beta, max_beta)|         |
        +-------------+-------------+         |
                      |                       |
                      +-----------+-----------+
                                  v
                    +---------------------------+
                    | softmax(x * beta, axis)   |
                    +-------------+-------------+
                                  v
                       y  [B, ..., C, ...]

    The right-hand lane carries the raw logits: the final softmax reads ``x``,
    not ``p``. ``H`` keeps the class axis with size 1, so ``beta`` broadcasts
    back over it.

    **Beta by entropy, at the default coefficients.** ``beta`` is
    ``max(polyval([-0.037, 0.481, -2.3, 4.917, -1.791], H), 1)``, so it is 1
    wherever the polynomial is below 1:

    .. code-block:: text

        H                        beta
        H <= 0.5                 1            bypassed, plain softmax
        0.5 < H < 0.849          1            polynomial below 1
        H = 1.0                  1.27
        H = 2.0                  2.10
        H = 3.0                  2.25
        H = 4.41                 2.42         the peak
        H = 5.0                  2.29
        H = 5.94                 1            polynomial crosses 1 again
        H >= 5.94                1            plain softmax again

    Two things follow from the fit and are **not** fixed here, because they are
    the paper's:

    - ``beta`` rises from 1 to a peak of 2.42 at ``H = 4.41`` and falls back to
      1 by ``H = 6``. More entropy does not mean more sharpening past the peak:
      a uniform distribution over more than about 380 classes
      (``H = ln C > 5.94``) is left as a plain softmax.
    - The peak needs ``H = 4.41``, which needs at least ``e^4.41 = 83``
      classes (``H <= ln C``). With 10 classes the largest possible entropy is
      2.30 and ``beta`` tops out at 2.2.

    The curve is continuous at the threshold for the defaults
    (``polyval(0.5) = 0.150 < 1``), so ``beta = 1`` on both sides of it. A
    custom polynomial that is above 1 at the threshold turns on with a jump
    there.

    **Inference-time method.** The reference presents the temperature as an
    inference-time adjustment. By default gradients flow through ``beta`` (the
    entropy and the polynomial are differentiable); set
    ``stop_temperature_gradient=True`` to treat ``beta`` as a constant in the
    backward pass.

    :param entropy_threshold: At or below this entropy ``beta = 1``. Must be
        non-negative. Defaults to 0.5.
    :type entropy_threshold: float
    :param epsilon: Probabilities are clipped to ``[epsilon, 1 - epsilon]``
        before the logarithm of the entropy, so the entropy is that of the
        clipped values; they differ only where a probability is below
        ``epsilon``. Must be positive and below 0.5. Defaults to 1e-7.
    :type epsilon: float
    :param polynomial_coeffs: Coefficients of the fit, highest degree first,
        as in ``numpy.polyval``. Any non-zero length works. ``None`` means the
        5 coefficients of the reference, ``[-0.037, 0.481, -2.3, 4.917,
        -1.791]``. An empty list is rejected; for a constant ``beta`` pass a
        one-element list.
    :type polynomial_coeffs: Optional[List[float]]
    :param max_beta: Optional cap on ``beta``. ``None`` means no cap. Must be
        finite and at least 1.
    :type max_beta: Optional[float]
    :param axis: The class axis the entropy and both softmaxes run over. It is
        range-checked against the input rank at call time and need not have a
        static extent. Defaults to -1.
    :type axis: int
    :param stop_temperature_gradient: If True, ``beta`` is wrapped in
        ``stop_gradient``. Defaults to False.
    :type stop_temperature_gradient: bool
    :param kwargs: Additional keyword arguments for the Layer base class.

    :raises ActivationArgumentError: If ``entropy_threshold`` is not a non-negative
        finite number, ``epsilon`` is not in ``(0, 0.5)``, ``max_beta`` is below 1
        or not finite, or ``polynomial_coeffs`` is empty or non-finite. Raised from
        ``__init__``. ``build`` raises it separately for a rank-1 input or an axis
        out of range. A ``ValueError``.
    :raises ActivationArgumentTypeError: If ``axis`` is not an integer,
        ``polynomial_coeffs`` is not a sequence, or ``stop_temperature_gradient``
        is not a bool. A ``TypeError`` and a ``ValueError``.
    """

    def __init__(
        self,
        entropy_threshold: float = 0.5,
        epsilon: float = 1e-7,
        polynomial_coeffs: Optional[List[float]] = None,
        max_beta: Optional[float] = None,
        axis: int = -1,
        stop_temperature_gradient: bool = False,
        **kwargs: Any
    ) -> None:
        """Validate the arguments and store the configuration.

        :param entropy_threshold: At or below this entropy ``beta = 1``. Must
            be non-negative.
        :type entropy_threshold: float
        :param epsilon: Probability clip for the entropy, in ``(0, 0.5)``.
        :type epsilon: float
        :param polynomial_coeffs: Coefficients highest degree first. ``None``
            means the reference's; ``[]`` is rejected.
        :type polynomial_coeffs: Optional[List[float]]
        :param max_beta: Optional cap on ``beta``, finite and at least 1.
        :type max_beta: Optional[float]
        :param axis: The class axis.
        :type axis: int
        :param stop_temperature_gradient: Stop the gradient through ``beta``.
        :type stop_temperature_gradient: bool
        :param kwargs: Additional keyword arguments for the Layer base class.
        :raises ActivationArgumentError: If any argument is outside the ranges
            listed on the class.
        :raises ActivationArgumentTypeError: If ``axis``, ``polynomial_coeffs`` or
            ``stop_temperature_gradient`` has the wrong type.
        """
        super().__init__(**kwargs)

        entropy_threshold = require_finite(
            "entropy_threshold", entropy_threshold, non_negative=True
        )
        epsilon = require_finite("epsilon", epsilon, positive=True)
        if epsilon >= 0.5:
            # The probability clip is [epsilon, 1 - epsilon]; at epsilon >= 0.5 the
            # lower bound passes the upper one and the clip is meaningless.
            raise ActivationArgumentError(f"epsilon must be below 0.5, got {epsilon}")
        if polynomial_coeffs is None:
            polynomial_coeffs = list(_PAPER_COEFFS)
        else:
            if isinstance(polynomial_coeffs, (str, bytes)) or not hasattr(
                    polynomial_coeffs, "__len__"):
                raise ActivationArgumentTypeError(
                    f"polynomial_coeffs must be a sequence of numbers, got "
                    f"{type(polynomial_coeffs).__name__}"
                )
            if len(polynomial_coeffs) == 0:
                raise ActivationArgumentError(
                    "polynomial_coeffs must not be empty; pass None for the "
                    "defaults, or a one-element list for a constant beta"
                )
            polynomial_coeffs = [
                require_finite("polynomial_coeffs entry", c)
                for c in polynomial_coeffs
            ]
        if max_beta is not None:
            max_beta = require_finite("max_beta", max_beta)
            if max_beta < 1.0:
                raise ActivationArgumentError(
                    f"max_beta must be >= 1 (beta is floored at 1), got {max_beta}"
                )

        self.entropy_threshold = entropy_threshold
        self.epsilon = epsilon
        # Highest degree first, as numpy.polyval: [x^4, x^3, x^2, x^1, x^0].
        self.polynomial_coeffs = polynomial_coeffs
        self.max_beta = max_beta
        self.axis = validate_axis_arg("axis", axis)
        self.stop_temperature_gradient = require_bool(
            "stop_temperature_gradient", stop_temperature_gradient
        )
        # A normalizer keeps its shape, so the incoming mask still describes the
        # output; it is carried, not applied (see the class docstring).
        self.supports_masking = True

        logger.debug(
            f"Initialized AdaptiveTemperatureSoftmax: "
            f"entropy_threshold={entropy_threshold}, axis={self.axis}, "
            f"max_beta={max_beta}"
        )

    def build(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> None:
        """Check the input shape. No weights are created.

        The layer needs at least a batch axis and a class axis. The class axis
        may have a dynamic extent: the entropy sum reduces over it at run time.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If the input has fewer than 2 dimensions, or if
            ``axis`` is out of range for it.
        """
        if self.built:
            return

        if len(input_shape) < 2:
            raise ActivationArgumentError(
                f"AdaptiveTemperatureSoftmax expects at least 2D input, "
                f"got shape {input_shape}"
            )
        check_axis(self.axis, input_shape)

        super().build(input_shape)

    def _evaluate_polynomial(
            self,
            coeffs: List[float], x: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Evaluate a polynomial at ``x`` by Horner's method.

        Horner rewrites ``a_n x^n + ... + a_1 x + a_0`` as
        ``(...((a_n x + a_{n-1}) x + a_{n-2}) x + ... + a_1) x + a_0``, which
        needs ``n`` multiplies and no ``power`` op. The coefficients are
        ordered highest degree first, as ``numpy.polyval``.

        The empty-``coeffs`` branch is dead when called through ``__init__``,
        which rejects an empty list. It is kept because this method takes
        ``coeffs`` as an argument.

        :param coeffs: Coefficients, highest degree first.
        :type coeffs: List[float]
        :param x: Tensor to evaluate at.
        :type x: keras.KerasTensor
        :return: Tensor of the same shape as ``x``.
        :rtype: keras.KerasTensor
        """
        if not coeffs:
            return keras.ops.zeros_like(x)

        result = keras.ops.full_like(x, coeffs[0])

        for coeff in coeffs[1:]:
            result = result * x + coeff

        return result

    def _compute_entropy(
            self,
            probabilities: keras.KerasTensor,
            axis: int
    ) -> keras.KerasTensor:
        """Compute Shannon entropy over ``axis``.

        Computes ``H = -sum(p * log(p))`` on probabilities first clipped to
        ``[epsilon, 1 - epsilon]``. The clip is what keeps ``log(0)`` out, so
        this is the entropy of the clipped values, not of ``probabilities``;
        they differ only where a probability is below ``epsilon``.

        :param probabilities: Probability tensor.
        :type probabilities: keras.KerasTensor
        :param axis: The non-negative class axis.
        :type axis: int
        :return: Entropy tensor with ``axis`` kept at size 1, so the result
            broadcasts back over it.
        :rtype: keras.KerasTensor
        """
        safe_probs = keras.ops.clip(probabilities, self.epsilon, 1.0 - self.epsilon)

        log_probs = keras.ops.log(safe_probs)
        entropy = -keras.ops.sum(safe_probs * log_probs, axis=axis, keepdims=True)

        return entropy

    def _compute_inverse_temperature(
            self,
            entropy: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Map entropy to the inverse temperature ``beta``.

        ``beta = max(polyval(coeffs, H), 1)`` where ``H > entropy_threshold``
        and 1 elsewhere, chosen elementwise by ``where`` (both branches are
        computed for every sample), then capped at ``max_beta`` if one is set.
        The class docstring has the table at the default coefficients.

        :param entropy: Entropy tensor, class axis kept at size 1.
        :type entropy: keras.KerasTensor
        :return: ``beta``, the same shape as ``entropy``, at least 1.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-12-09T143156-1f87a838/D-028
        # beta = max(polyval(coeffs, H), 1) is the paper's INVERSE temperature, applied
        # only where H > entropy_threshold, coefficients highest degree first. The
        # earlier layer stored the same five numbers reversed and read the polynomial
        # as a fraction clipped to [0, 1] and mapped into [min_temp, max_temp], which
        # gave T = 0.227 at H = 0.51 against the reference's 1.000. Do NOT clip the
        # polynomial to [0, 1], do NOT rescale it into a temperature range, and do NOT
        # flatten the peak at H = 4.41 or the return to 1 by H = 6: both belong to the
        # paper's fit (named test in test_adaptive_softmax.py). See decisions.md D-028.
        poly_value = self._evaluate_polynomial(self.polynomial_coeffs, entropy)

        beta = keras.ops.where(
            entropy > self.entropy_threshold,
            keras.ops.maximum(poly_value, 1.0),
            keras.ops.ones_like(poly_value),
        )
        if self.max_beta is not None:
            beta = keras.ops.minimum(beta, self.max_beta)

        return beta

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Softmax the logits, pick ``beta`` from the entropy, softmax again.

        The second softmax reads the original ``inputs``, not the first
        softmax's output, so the two are independent normalizations of the
        same logits.

        :param inputs: Logits, rank at least 2.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused here; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Probabilities of the same shape as ``inputs``, summing to 1
            over ``axis``.
        :rtype: keras.KerasTensor
        :raises ActivationArgumentError: If ``inputs`` has fewer than 2 dimensions or
            ``axis`` is out of range for it.
        """
        # The same rank contract build() enforces, restated here because
        # Keras does not rebuild an already-built layer: a layer built at
        # (4, 8) and then called at (8,) never re-enters build(). Reading
        # len(inputs.shape) is a Python-level static-shape read, so it is
        # evaluated once at trace time and is graph-safe.
        rank = len(inputs.shape)
        if rank < 2:
            raise ActivationArgumentError(
                f"AdaptiveTemperatureSoftmax expects at least 2D input, "
                f"got shape {inputs.shape}"
            )
        axis = check_axis(self.axis, rank)

        # float16 / bfloat16 run in float32: 1 - epsilon rounds to 1.0 in float16,
        # which would put the clip's upper bound out of reach, and the logits
        # are multiplied by beta (2.4 at the default peak).
        input_dtype = dtype_name(inputs.dtype)
        inputs = keras.ops.cast(inputs, widened_dtype(inputs.dtype))

        initial_probs = keras.ops.nn.softmax(inputs, axis=axis)

        entropy = self._compute_entropy(initial_probs, axis)

        beta = self._compute_inverse_temperature(entropy)
        if self.stop_temperature_gradient:
            beta = keras.ops.stop_gradient(beta)

        output_probs = keras.ops.nn.softmax(inputs * beta, axis=axis)

        return keras.ops.cast(output_probs, input_dtype)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Optional[int], ...]:
        """Return the output shape, which equals the input shape.

        :param input_shape: Shape of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        :return: The same shape tuple, unchanged. Any extent may be ``None``.
        :rtype: Tuple[Optional[int], ...]
        :raises ActivationArgumentError: If ``input_shape`` has fewer than 2 dimensions or
            ``axis`` is out of range for it, the same contract :meth:`build`
            and :meth:`call` enforce.
        """
        if len(input_shape) < 2:
            raise ActivationArgumentError(
                f"AdaptiveTemperatureSoftmax expects at least 2D input, "
                f"got shape {input_shape}"
            )
        check_axis(self.axis, input_shape)
        return input_shape

    def get_config(
            self
    ) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        ``polynomial_coeffs`` is stored as resolved, so a reloaded layer keeps
        whatever the defaults were at save time rather than picking up new
        ones.

        :return: The base Layer config plus ``entropy_threshold``,
            ``epsilon``, ``polynomial_coeffs``, ``max_beta``, ``axis`` and
            ``stop_temperature_gradient``.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            'entropy_threshold': self.entropy_threshold,
            'epsilon': self.epsilon,
            'polynomial_coeffs': self.polynomial_coeffs,
            'max_beta': self.max_beta,
            'axis': self.axis,
            'stop_temperature_gradient': self.stop_temperature_gradient,
        })
        return config

# ---------------------------------------------------------------------
