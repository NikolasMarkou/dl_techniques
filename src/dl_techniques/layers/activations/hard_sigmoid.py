"""
Hard sigmoid: a piecewise-linear stand-in for the logistic sigmoid.

The logistic sigmoid ``1 / (1 + exp(-x))`` needs an exponential. This module
replaces it with an add, a clamp and a divide: ``ReLU6(x + 3) / 6``. There is
no transcendental call, so it is cheap on mobile and edge hardware and it
quantizes cleanly. MobileNetV3 uses it as the gate in its
squeeze-and-excitation blocks.

The result is three straight segments:

- ``h(x) = 0`` for ``x <= -3``
- ``h(x) = x / 6 + 0.5`` for ``-3 < x < 3``
- ``h(x) = 1`` for ``x >= 3``

The middle segment is a straight line through ``(0, 0.5)`` with slope
``1/6``. The true sigmoid has slope ``1/4`` at zero, so this is a shape
match, not a tangent line. It is close enough for gating, which is what a
sigmoid is usually doing in these blocks.

References:
    - Howard, A., et al. (2019). "Searching for MobileNetV3."
    - Courbariaux, M., et al. (2015). "BinaryConnect: Training Deep
      Neural Networks with binary weights during propagations." (An early
      version of the hard sigmoid.)

"""

import keras
from typing import Optional, Dict, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.common import ElementwiseActivationMixin
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.layers.activations.hard_sigmoid")
class HardSigmoid(ElementwiseActivationMixin, keras.layers.Layer):
    """Hard-sigmoid activation: ``ReLU6(x + 3) / 6``.

    A piecewise-linear approximation of the logistic sigmoid that avoids the
    exponential. The output has the same shape as the input and lies in
    ``[0, 1]``. Use it wherever a sigmoid is only being used to squash a
    value into ``[0, 1]``, such as the gate in a squeeze-and-excitation block.

    The layer owns no weights and no sub-layer: ``call`` is the one expression
    ``keras.ops.relu6(x + 3) / 6``. It carries an implicit Keras mask through.

    **Architecture Overview:**

    .. code-block:: text

               x  [B, ..., F]
                      │
                      ▼
        ┌───────────────────────────┐
        │ x + 3.0                   │
        └─────────────┬─────────────┘
                      │  [B, ..., F]
                      ▼
        ┌───────────────────────────┐
        │ ReLU6: max(0, min(6, x))  │
        └─────────────┬─────────────┘
                      │  in [0, 6]
                      ▼
        ┌───────────────────────────┐
        │ divide by 6.0             │
        └─────────────┬─────────────┘
                      │
                      ▼
          y  [B, ..., F]  in [0, 1]

    All three boxes are plain arithmetic in ``call()``.

    :param kwargs: Arguments for the Layer base class (``name``,
        ``trainable``, ``dtype``, and so on).

    References:
        - MobileNets: https://arxiv.org/abs/1704.04861
        - Squeeze-and-Excitation Networks: https://arxiv.org/abs/1709.01507
        - Searching for MobileNetV3: https://arxiv.org/abs/1905.02244
    """

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply ``relu6(x + 3) / 6`` element-wise.

        :param inputs: Input tensor of any shape.
        :type inputs: keras.KerasTensor
        :param training: Training or inference mode. Unused here; the layer
            behaves the same either way. Kept for API consistency.
        :type training: Optional[bool]
        :return: Tensor of the same shape as ``inputs``, with values in
            ``[0, 1]``.
        :rtype: keras.KerasTensor
        """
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
        return keras.ops.relu6(inputs + 3.0) / 6.0

    def get_config(self) -> Dict[str, Any]:
        """Return the config needed to rebuild the layer.

        :return: The base Layer config. This layer adds nothing to it.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        return config

# ---------------------------------------------------------------------
