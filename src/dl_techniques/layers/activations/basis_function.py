"""
Swish, used as the smooth basis branch of PowerMLP.

The function is ``f(x) = x * sigmoid(x) = x / (1 + exp(-x))``. The input
gates itself: the sigmoid acts as a soft switch that opens towards 1 for
large positive inputs (so ``f(x) ~ x``) and closes towards 0 for large
negative ones (so ``f(x) ~ 0``). That is the same job ReLU's hard cutoff
does, done smoothly, so there is no kink at zero and no dead region.

Three properties matter in practice:

- **Smooth.** Differentiable everywhere, unlike ReLU at ``x = 0``.
- **Non-monotonic.** It dips below zero for negative inputs, bottoming out
  at ``f(-1.2785) = -0.2785``, then rises back towards 0.
- **Unbounded above, bounded below.** Positive inputs never saturate;
  outputs are never below ``-0.2785``.

``dl_techniques.layers.ffn.power_mlp_layer`` uses this layer as the
``BasisFunction -> Dense`` branch that runs alongside its ReLU-k branch.

References:
    - Ramachandran, P., Zoph, B., & Le, Q. V. (2017). "Searching for
      Activation Functions."
"""

import keras
from typing import Optional, Any, Dict

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import ElementwiseActivationMixin
from dl_techniques.utils.logger import logger
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.basis_function")
class BasisFunction(ElementwiseActivationMixin, keras.layers.Layer):
    """Swish activation, ``b(x) = x / (1 + exp(-x)) = x * sigmoid(x)``.

    This is the basis-function branch of PowerMLP. ``call()`` is
    ``keras.ops.silu``, the same function the ``SiLU`` layer calls, which is
    ``x * sigmoid(x)``: ``exp(-x)`` is never formed and the gradient stays
    finite at very negative inputs. Output shape equals input shape. It carries
    an implicit Keras mask through.

    The output is smooth everywhere, non-monotonic, unbounded above, and never
    below ``-0.2785`` (its minimum, at ``x = -1.2785``).

    The layer owns no weights.

    **Architecture Overview:**

    .. code-block:: text

                          x  [B, ..., F]
                                 │
                 ┌───────────────┴───────────────┐
                 │                               │
                 ▼                               ▼
        ┌─────────────────┐             ┌─────────────────┐
        │ identity: x     │             │ sigmoid(x)      │
        └────────┬────────┘             └────────┬────────┘
                 │  [B, ..., F]                  │  in (0, 1)
                 └───────────────┬───────────────┘
                                 │  multiply
                                 ▼
                   ┌───────────────────────────┐
                   │ x * sigmoid(x)            │
                   └─────────────┬─────────────┘
                                 │
                                 ▼
                          y  [B, ..., F]

    The left branch is the tensor itself, not a weight or a sub-layer.

    Note:
        The layer computes ``keras.ops.silu(x)``, that is ``x * sigmoid(x)``, which equals
        ``x / (1 + exp(-x))`` but never forms ``exp(-x)``. The written-out
        quotient overflows ``exp(-x)`` to ``inf`` at ``x <= -88.7`` in float32
        (``x <= -11.1`` in float16). Its forward value is still ``-0.0``, but
        its gradient is ``0 * inf = NaN``. Measured on the quotient form:
        ``grad(-100.0)`` is ``nan``. ``sigmoid`` saturates instead of
        overflowing, so the gradient is a clean ``0.0``.

    :param kwargs: Arguments for the Layer base class (``name``, ``dtype``,
        ``trainable``, and so on).
    """

    def __init__(self, **kwargs: Any) -> None:
        """Create the layer. There is nothing to configure.

        :param kwargs: Arguments for the Layer base class (``name``,
            ``dtype``, ``trainable``, and so on).
        """
        super().__init__(**kwargs)
        logger.debug(f"Initialized BasisFunction layer: {self.name}")

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply ``x / (1 + exp(-x))`` element-wise, as ``x * sigmoid(x)``.

        :param inputs: Input tensor of any shape. Any real values are allowed.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused here; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Tensor of the same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        return keras.ops.silu(inputs)

    def get_config(self) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        :return: The base Layer config. This layer adds nothing to it.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        return config

    def __repr__(self) -> str:
        """Return a short representation showing the layer name.

        :return: A string such as ``BasisFunction(name='basis_function')``.
        :rtype: str
        """
        return f"BasisFunction(name='{self.name}')"

# ---------------------------------------------------------------------
