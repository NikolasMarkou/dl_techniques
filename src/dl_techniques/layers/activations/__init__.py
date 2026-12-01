"""
Public surface of ``dl_techniques.layers.activations``.

Re-exports every activation layer in the package, the eleven activation
functions (ten registered, plus the plain ``resolve_activation`` helper), and
the six factory helpers. Import from here rather
than from the individual modules::

    from dl_techniques.layers.activations import GoLU, create_activation_layer

Three groups, matching the sections of ``__all__`` below:

- **Factory utilities** (``factory.py``). Build a layer from a registry key
  or from a config dict. ``ActivationType`` is the ``Literal`` alias listing
  every valid key.
- **Activation functions** (``exact_activations.py``, ``gelu_tanh.py``,
  ``scalable_softmax.py``, ``sigsoftmax.py``, ``soft_value_range.py``,
  ``mish.py``, ``thresh_max.py``).
  Plain callables, registered with Keras so they survive a ``.keras``
  round-trip. Everything else exported here is a Layer.
- **Layer classes**. One entry per activation module.

Watch the name ``resolve_activation``. Two different functions in this
package carry it. The one exported here is ``gelu_tanh.resolve_activation``,
which extends ``keras.activations.get`` with the tanh-GELU spellings.
``common.resolve_activation``, which turns an activation spec into a
callable and rejects Layer instances, is **not** exported and must be
imported as ``from .common import resolve_activation``.

``__all__`` is a contract: 43 names. Every name in it must also appear in an
import above, or ``from ... import *`` raises ``AttributeError`` on that
name. Add the import and the ``__all__`` entry in the same change.
"""

from .factory import (
    create_activation_from_config,
    create_activation_layer,
    resolve_activation_layer,
    get_activation_info,
    ActivationType,
    validate_activation_config
)

# Explicitly export layer classes for direct import
from .adaptive_softmax import AdaptiveTemperatureSoftmax
from .basis_function import BasisFunction
from .differentiable_step import DifferentiableStep
from .exact_activations import ExactLeakyReLU, exact_gelu, exact_leaky_relu
from .expanded_activations import (
    GELU, SiLU, xATLU, xGELU, xSiLU, EluPlusOne
)
from .gelu_tanh import gelu_tanh, resolve_activation
from .golu import GoLU
from .hard_sigmoid import HardSigmoid
from .hard_swish import HardSwish
from .harmax import HarMax
from .mish import Mish, SaturatedMish, mish, saturated_mish
from .monotonicity_layer import MonotonicityLayer
from .relu_k import ReLUK
from .routing_probabilities import RoutingProbabilitiesLayer
from .scalable_softmax import scalable_softmax, ScalableSoftmax
from .sigsoftmax import log_sigsoftmax, sigsoftmax, SigSoftmax
from .soft_value_range import soft_value_range, SoftValueRange
from .sparsemax import Sparsemax
from .squash import SquashLayer
from .thresh_max import ThreshMax, thresh_max
from .probability_output import ProbabilityOutput

__all__ = [
    # Factory Utilities
    "ActivationType",
    "get_activation_info",
    "create_activation_layer",
    "resolve_activation_layer",
    "validate_activation_config",
    "create_activation_from_config",

    # Activation Functions (serializable, registered)
    "exact_gelu",
    "exact_leaky_relu",
    "gelu_tanh",
    "log_sigsoftmax",
    "mish",
    "resolve_activation",
    "saturated_mish",
    "scalable_softmax",
    "sigsoftmax",
    "soft_value_range",
    "thresh_max",

    # Layer Classes
    "AdaptiveTemperatureSoftmax",
    "BasisFunction",
    "DifferentiableStep",
    "ExactLeakyReLU",
    "GELU", "SiLU", "xATLU", "xGELU", "xSiLU", "EluPlusOne",
    "GoLU",
    "HardSigmoid",
    "HardSwish",
    "HarMax",
    "Mish", "SaturatedMish",
    "MonotonicityLayer",
    "ReLUK",
    "RoutingProbabilitiesLayer",
    "ScalableSoftmax",
    "SigSoftmax",
    "SoftValueRange",
    "Sparsemax",
    "SquashLayer",
    "ThreshMax",
    "ProbabilityOutput",
]