"""LogitNorm: L2 normalization of logits with a fixed temperature.

``LogitNorm`` divides a logit vector by its own L2 norm and then by a fixed
temperature. It owns no weights, and the temperature is a hyperparameter rather
than a learned value. The published motivation is calibration: bounding the
logit magnitude stops the softmax growing arbitrarily confident.

In the paper [1] LogitNorm is a TRAINING LOSS, a modification of the
cross-entropy loss that normalizes the logits inside it, and test-time scoring
uses the plain softmax. This class adapts that normalization into a layer, so
it also runs at inference unless the caller removes it.

Computation
-----------

For an input ``x`` reduced over ``axis``::

    norm = sqrt(max(sum(x ** 2), epsilon))
    output = x / (norm * temperature)

``sum(x ** 2)`` sums over ``axis``, so this is an L2 norm and not an RMS. The
output magnitude therefore depends on the length of the normalized axis.
``epsilon`` is a floor applied with ``maximum`` before the square root, not a
term added inside it.

``temperature`` DIVIDES the unit-norm logits. A larger value compresses the
output toward zero and a smaller value expands it. Measured on
``x = [1, 2, 3, 4]``: ``temperature = 1.0`` gives an output range of
``[0.183, 0.730]``, and ``temperature = 0.01`` gives ``[18.257, 73.030]``. The
default 0.04 multiplies the unit-norm logits by 25, which sharpens the softmax
that follows.

References
----------

[1] Wei, H., Xie, R., Cheng, H., Feng, L., An, B., & Li, Y. (2022).
    "Mitigating Neural Network Overconfidence with Logit Normalization".
    Proceedings of the 39th International Conference on Machine Learning
    (ICML), PMLR 162:23631-23644. https://arxiv.org/abs/2205.09310
"""

import keras
from typing import Any, Dict, Optional, Tuple

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.layers.norms._masking import _FeatureAxisMaskingMixin
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import canonical_axis, resolve_axes
from dl_techniques.utils.dtype_policy import statistics_dtype

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.norms.logit_norm")
class LogitNorm(_FeatureAxisMaskingMixin, keras.layers.Layer):
    """L2-normalize logits, then divide by a fixed temperature.

    Reduces ``sum(x ** 2)`` over ``axis``, floors it at ``epsilon``, takes the
    square root, and divides the input by that norm times ``temperature``. The
    layer owns no weights and the output has the same shape as the input.

    ``temperature`` is a divisor, so a larger value compresses the output and a
    smaller value expands it. Measured on ``x = [1, 2, 3, 4]``:
    ``temperature = 1.0`` gives ``[0.183, 0.730]`` and ``temperature = 0.01``
    gives ``[18.257, 73.030]``.

    ``supports_masking`` holds only while ``axis`` is the feature axis (measured
    cross-position leak on a ``(3, 5, 8)`` input: ``0.0`` at ``axis=-1``,
    ``23.068`` at ``axis=1``); ``_FeatureAxisMaskingMixin`` in ``_masking.py``
    decides it.

    **Architecture Overview:**

    .. code-block:: text

             inputs: (..., C)
                     │
                     ├────────────────────────┐
                     │                        │
                     ▼                        │
        ┌─────────────────────────┐           │
        │ square, sum over axis,  │           │
        │ keepdims=True           │           │
        └────────────┬────────────┘           │
                     │ norm_squared: (..., 1) │
                     ▼                        │
        ┌─────────────────────────┐           │
        │ maximum(., epsilon),    │           │
        │ then sqrt               │           │
        └────────────┬────────────┘           │
                     │ norm: (..., 1)         │
                     ▼                        ▼
        ┌────────────────────────────────────────────────┐
        │ divide: inputs / (norm * temperature)          │
        └────────────────────────┬───────────────────────┘
                                 │
                                 ▼
                         output: (..., C)

    :param temperature: Divisor applied to the unit-norm logits. Higher values
        compress the output toward zero, lower values expand it. Must be
        positive. Defaults to 0.04, the value the original paper reports for
        CIFAR-10.
    :type temperature: float
    :param axis: Axis reduced by the L2 norm. Usually -1, the class dimension.
        Defaults to -1.
    :type axis: int
    :param epsilon: Floor applied to the squared norm before the square root.
        Must be positive. Defaults to 1e-7.
    :type epsilon: float

    :ivar temperature: The configured temperature.
    :vartype temperature: float
    :ivar axis: The configured normalization axis.
    :vartype axis: int
    :ivar epsilon: The configured numerical floor.
    :vartype epsilon: float

    :raises ValueError: If temperature is not positive.
    :raises ValueError: If epsilon is not positive.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import LogitNorm

        logits = keras.random.normal((4, 10))
        normalized = LogitNorm(temperature=0.04)(logits)
    """

    def __init__(
            self,
            temperature: float = 0.04,
            axis: int = -1,
            epsilon: float = 1e-7,
            **kwargs: Any
    ) -> None:
        """Initialize the layer.

        :param temperature: Divisor applied to the unit-norm logits. Must be
            positive.
        :type temperature: float
        :param axis: Axis reduced by the L2 norm.
        :type axis: int
        :param epsilon: Floor applied to the squared norm. Must be positive.
        :type epsilon: float
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If temperature is not positive.
        :raises ValueError: If epsilon is not positive.
        """
        super().__init__(**kwargs)

        self._validate_config(temperature, epsilon)

        # Every constructor argument is stored, because get_config() must return
        # all of them.
        self.temperature = temperature
        self.axis = canonical_axis(axis, allow_sequence=False)
        self.epsilon = epsilon

        logger.debug(f"Initialized LogitNorm with temperature={temperature}, axis={axis}, epsilon={epsilon}")

    def _validate_config(self, temperature: float, epsilon: float) -> None:
        """Reject non-positive constructor arguments.

        :param temperature: Temperature to validate.
        :type temperature: float
        :param epsilon: Epsilon to validate.
        :type epsilon: float

        :raises ValueError: If temperature is not positive.
        :raises ValueError: If epsilon is not positive.
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Check ``axis`` against the input rank. The layer owns no weights.

        ``super().build()`` lets ``_FeatureAxisMaskingMixin`` record the rank, and
        runs only on the first build, so ``supports_masking`` keeps that answer.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        """
        # Validation only: raises on an axis this input rank cannot have.
        resolve_axes(
            self.axis,
            len(input_shape),
            owner=type(self).__name__,
            forbid_batch=False,
            sort=False,
        )
        if self.built:
            return

        super().build(input_shape)

    def call(
            self,
            inputs: keras.KerasTensor,
            training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Apply logit normalization.

        :param inputs: Input logits tensor of any shape.
        :type inputs: keras.KerasTensor
        :param training: Training-mode flag. Unused; the layer behaves the same
            in both modes and the argument is kept for API compatibility.
        :type training: Optional[bool]

        :return: Normalized logits, same shape as ``inputs``.
        :rtype: keras.KerasTensor
        """
        # Statistics dtype: the reduction must not run in the compute dtype. Under
        # mixed_float16 a 1000-class input at RMS 9 overflows sum(x**2) (fp16 max is
        # 65504), the norm becomes inf and the output collapses to exactly zero.
        out_dtype = inputs.dtype
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        # maximum() floors the squared norm, so sqrt never sees a value below
        # epsilon.
        norm_squared = keras.ops.sum(keras.ops.square(x_stat), axis=self.axis, keepdims=True)
        norm = keras.ops.sqrt(keras.ops.maximum(norm_squared, self.epsilon))

        # Dividing by temperature controls how sharp the following softmax is.
        return keras.ops.cast(x_stat / (norm * self.temperature), out_dtype)

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Return the output shape, which equals the input shape.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :return: The same shape tuple that was passed in.
        :rtype: Tuple[Optional[int], ...]
        """
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the configuration needed to rebuild this layer.

        :return: Dictionary holding every constructor argument.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "temperature": self.temperature,
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "epsilon": float(self.epsilon),
        })
        return config

# ---------------------------------------------------------------------
