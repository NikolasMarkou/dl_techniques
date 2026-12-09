"""
Hard swish: Swish with the sigmoid gate replaced by a hard sigmoid.

Swish is ``x * sigmoid(x)``: the input gates itself. Hard swish keeps that
structure but swaps the sigmoid for its piecewise-linear stand-in, so the
whole activation is ``x * ReLU6(x + 3) / 6``. No exponential is computed.
MobileNetV3 uses it in place of Swish for that reason.

Written out, the function has three segments:

- ``h(x) = 0`` for ``x <= -3``
- ``h(x) = x * (x + 3) / 6`` for ``-3 < x < 3``
- ``h(x) = x`` for ``x >= 3``

So it is a flat region, a parabola, then the identity. The parabola dips
below zero, bottoming out at ``h(-1.5) = -0.375``. That dip is the
non-monotonic part of Swish that a plain ReLU does not have.

References:
    - Howard, A., et al. (2019). "Searching for MobileNetV3."
    - Ramachandran, P., Zoph, B., & Le, Q. V. (2017). "Searching for
      Activation Functions." (The original Swish.)

"""

import keras
from typing import Optional, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import ElementwiseActivationMixin
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.activations.hard_swish")
class HardSwish(ElementwiseActivationMixin, keras.layers.Layer):
    """Hard-swish activation: ``x * ReLU6(x + 3) / 6``.

    A cheap approximation of Swish for mobile and edge use. The input gates
    itself through a hard sigmoid, so only adds, a clamp, a divide and a
    multiply are needed. The function is non-monotonic (it dips to ``-0.375``
    at ``x = -1.5``) and unbounded above. Output shape equals input shape.

    The layer owns no weights and no sub-layer: ``call`` is one expression on
    ``keras.ops.relu6``; it does not instantiate the ``HardSigmoid`` layer. It
    carries an implicit Keras mask through.

    **Architecture Overview:**

    .. code-block:: text

                          x  [B, ..., F]
                                 │
                 ┌───────────────┴───────────────┐
                 │                               │
                 ▼                               ▼
        ┌─────────────────┐             ┌─────────────────┐
        │ identity: x     │             │ ReLU6(x + 3) / 6│
        └────────┬────────┘             └────────┬────────┘
                 │  [B, ..., F]                  │  in [0, 1]
                 └───────────────┬───────────────┘
                                 │
                                 ▼
                   ┌───────────────────────────┐
                   │ x * hard_sigmoid(x)       │
                   └─────────────┬─────────────┘
                                 │
                                 ▼
                          y  [B, ..., F]

    The left branch is the tensor itself, not a weight or a sub-layer.

    :param kwargs: Arguments for the Layer base class (``name``,
        ``trainable``, ``dtype``, and so on).

    References:
        - Searching for MobileNetV3: https://arxiv.org/abs/1905.02244
        - Swish: A Self-Gated Activation Function: https://arxiv.org/abs/1710.05941
    """

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply ``x * (relu6(x + 3) / 6)`` element-wise.

        :param inputs: Input tensor of any shape.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused here; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Tensor of the same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-12-09T143156-1f87a838/D-032
        # Keep the order `x * (relu6(x + 3) / 6)`: the gate is divided FIRST and
        # then multiplies `x`. Do NOT "simplify" to `x * relu6(x + 3) / 6` (the
        # audit's expression, which reads as `(x * relu6(...)) / 6`): the multiply
        # by `x` happens before the divide, a different rounding, and in float16 the
        # result moves by 3.9e-3 (bfloat16 3.1e-2, `findings/repro.md` C3) with float32
        # and float64 unchanged to 2.4e-7. `test_hard_swish_keeps_the_order_x_times_the_gate`
        # pins the order in all three dtypes.
        # SUPERSEDED 2026-12-09 (plan-2026-12-09T143156-1f87a838/D-032): this layer
        # used to build a named `keras.layers.ReLU(max_value=6.0, name="relu6",
        # dtype=self.dtype_policy)` in `__init__` and the comment that stood there
        # read, verbatim: "Name the sub-layer explicitly. Without name=, Keras draws
        # from a process-global counter, so the same layer gets re_lu / re_lu_1 /
        # re_lu_2 across constructions and a reloaded model's sub-layer names do not
        # match the saved ones. ReLU is stateless, so nothing depends on the name
        # today; this keeps a stable serialized path anyway. It takes this layer's
        # dtype policy: on the default float32 policy it narrowed a float64 input to
        # float32 (D-218 of plan-2026-10-14T062616-81938e81)." The sub-layer, its
        # name and its policy workaround are gone with it: `keras.ops.relu6` is an op,
        # not a layer, so it has no dtype policy to narrow with and takes the input's
        # dtype. Measured 2026-12-09 on 200001 points over [-8, 8]: 0.0 difference
        # against the sub-layer form in float16, bfloat16, float32 and float64
        # (decisions.md D-032), and the float64 test that motivated the policy
        # argument (`test_the_activation_constants_follow_the_input_dtype.py`) is green.
        return inputs * (keras.ops.relu6(inputs + 3.0) / 6.0)

    def get_config(self) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        :return: The base Layer config. This layer adds nothing to it.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        return config

# ---------------------------------------------------------------------
