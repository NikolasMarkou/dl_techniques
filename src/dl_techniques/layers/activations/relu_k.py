"""
ReLU raised to a power: ``f(x) = max(0, x)^k``.

Standard ReLU passes positive values through unchanged. This one raises them
to an integer power ``k``, so the positive half is a polynomial curve instead
of a straight line. ``k=1`` gives back plain ReLU. The exponent is a
hyperparameter, not a learned weight.

The interesting part is the gradient. For ``x > 0`` it is ``k * x^(k-1)``,
which depends on how large ``x`` is. Plain ReLU has gradient 1 everywhere on
the positive side. Two consequences with ``k > 1``:

- Small activations are damped. At ``0 < x < 1`` the factor ``x^(k-1)``
  shrinks the gradient.
- Large activations are amplified. At ``x > 1`` the gradient grows
  polynomially with ``x``.

That amplification is the failure mode to watch: with ``k=3`` an activation
of 10 already carries a gradient factor of 300. Use gradient clipping or a
careful initialization if you raise ``k``.

References:
    -   Qiu, R., Miao, Y., Wang, S., Yu, L., Zhu, Y., & Gao, X.-S. (2025).
        "PowerMLP: An Efficient Version of KAN." AAAI 2025.
        https://arxiv.org/abs/2412.13571 (the network this layer serves; it
        defines ``sigma_k(x) = max(0, x)^k`` as the ReLU-k activation).
    -   Li, B., Tang, S., & Yu, H. (2020). "Better Approximations of High
        Dimensional Smooth Functions by Deep Neural Networks with Rectified
        Power Units." Communications in Computational Physics, 27(2), 379-411.
        (The rectified power unit.)

"""

import keras
from typing import Optional, Any, Dict

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
    ElementwiseActivationMixin,
)
from dl_techniques.utils.logger import logger
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.relu_k")
class ReLUK(ElementwiseActivationMixin, keras.layers.Layer):
    """ReLU-k activation: ``f(x) = max(0, x)^k``.

    Applies a ReLU, then raises the result to the integer power ``k``. With
    ``k=1`` the power step is skipped and this is plain ReLU. With ``k > 1``
    the positive half becomes a polynomial curve, which damps small
    activations and amplifies large ones. Output shape equals input shape and
    every output is non-negative. For ``k <= 4`` the power is repeated
    multiplication (``r * r``, ``r * r * r``, ``(r * r) * (r * r)``), above that
    ``keras.ops.power``. It carries an implicit Keras mask through.

    The layer owns no weights. ``k`` is validated once in ``__init__`` and
    stored, so an invalid value fails at construction, not at the first call.

    **Architecture Overview:**

    .. code-block:: text

               x  [B, ..., F]
                      │
                      ▼
        ┌───────────────────────────┐
        │ ReLU: max(0.0, x)         │
        └─────────────┬─────────────┘
                      │
              ┌───────┴───────┐
              │ k == 1        │ k > 1
              ▼               ▼
        ┌───────────┐   ┌───────────┐
        │ relu_out  │   │ relu_out^k│
        └─────┬─────┘   └─────┬─────┘
              └───────┬───────┘
                      │
                      ▼
          y  [B, ..., F]  >= 0

    The fork is decided at construction time from ``self.k``, not per batch.

    :param k: Power exponent. Must be a positive integer. Default is 3.
    :type k: int
    :param kwargs: Arguments for the Layer base class (``name``, ``dtype``,
        ``trainable``, and so on).

    :raises ActivationArgumentTypeError: If ``k`` is not an ``int`` (a ``bool`` is
        rejected too); a ``TypeError`` and a ``ValueError``.
    :raises ActivationArgumentError: If ``k`` is an ``int`` but not positive.
    """

    def __init__(
            self,
            k: int = 3,
            **kwargs: Any
    ) -> None:
        """Validate ``k`` and store it.

        :param k: Power exponent. Must be a positive integer. Default is 3.
        :type k: int
        :param kwargs: Arguments for the Layer base class.
        :raises ActivationArgumentTypeError: If ``k`` is not an ``int`` (a ``bool``
            is rejected too); a ``TypeError`` and a ``ValueError``.
        :raises ActivationArgumentError: If ``k`` is an ``int`` but not positive.
        """
        super().__init__(**kwargs)

        if isinstance(k, bool) or not isinstance(k, int):
            raise ActivationArgumentTypeError(
                f"k must be an integer, got type {type(k).__name__}"
            )
        if k <= 0:
            raise ActivationArgumentError(f"k must be a positive integer, got {k}")

        self.k = k

        logger.debug(f"Initialized ReLUK layer with k={k}")

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply ``max(0, x)^k`` element-wise.

        :param inputs: Input tensor of any shape.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused here; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Tensor of the same shape as ``inputs``, all values >= 0.
        :rtype: keras.KerasTensor
        """
        relu_output = keras.ops.maximum(0.0, inputs)

        # DECISION plan-2026-12-09T143156-1f87a838/D-032
        # For k <= 4 multiply, do not call `keras.ops.power(relu_output, float(k))`:
        # on TensorFlow `power` rounds differently from the product. Measured on 200000
        # normal points (`scratch_step10/relu_k_pow_vs_product.txt`): it differs from the
        # product for k = 2, 3, 4 on 4.8%, 14.9%, 26% of float64 values and 2.3%, 13%,
        # 25% of float32 values, by at most 2.2e-7 relative at float32. `r * r` is
        # correctly rounded, so the product is also the more accurate. `k = 4` squares
        # twice. Above 4 the product chain is no shorter than one `power`, so `power`
        # stays. `test_k_up_to_four_is_the_exact_product` pins the products bit for bit.
        if self.k == 1:
            return relu_output
        if self.k == 2:
            return relu_output * relu_output
        if self.k == 3:
            return relu_output * relu_output * relu_output
        if self.k == 4:
            square = relu_output * relu_output
            return square * square
        return keras.ops.power(relu_output, float(self.k))

    def get_config(self) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        :return: The base Layer config plus ``k``.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "k": self.k,
        })
        return config

    # `tests/test_layers/test_relu_k.py::TestReLUK::test_repr_method` asserts
    # `"k=<k>"` in this repr, so D-015 (delete a custom repr unless a test asserts
    # it) keeps it: the plan text listed it for deletion on the premise that no
    # test asserts it (plan-2026-12-09T143156-1f87a838/D-032).
    def __repr__(self) -> str:
        """Return a short representation showing ``k`` and the layer name.

        :return: A string such as ``ReLUK(k=3, name='relu_k')``.
        :rtype: str
        """
        return f"ReLUK(k={self.k}, name='{self.name}')"


# ---------------------------------------------------------------------
