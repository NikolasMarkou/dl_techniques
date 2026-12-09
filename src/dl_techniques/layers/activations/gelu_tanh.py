"""
Tanh-approximate GELU as a serializable, registered activation *function*.

Motivation
----------
``keras.activations.gelu`` defaults to ``approximate=False``, the exact
error-function form ``0.5 * x * (1 + erf(x / sqrt(2)))``. In the pinned Keras
3.8.0, ``"gelu"`` is the only gelu key in ``ALL_OBJECTS_DICT`` — there is no
``"gelu_approximate"`` and no ``"gelu_pytorch_tanh"``. So every bare
``"gelu"`` string in this repository resolves to the exact form.

Several reference implementations this repository ports specify the **tanh
approximation** instead:

- original BERT — ``google-research/bert`` ``modeling.py``::

      cdf = 0.5 * (1.0 + tf.tanh((np.sqrt(2 / np.pi) * (x + 0.044715 * tf.pow(x, 3)))))

  https://github.com/google-research/bert/blob/master/modeling.py
- Gemma 3 — HuggingFace ``Gemma3TextConfig.hidden_activation`` defaults to
  ``"gelu_pytorch_tanh"``, i.e. ``partial(nn.functional.gelu, approximate="tanh")``.
  https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3/configuration_gemma3.py

The two forms are not interchangeable. They differ by up to
``max|exact - tanh| = 4.732e-04``, attained at ``x ~= 2.699`` — squarely
inside the range a post-LayerNorm activation lives in. Picking the wrong one
changes the function every token passes through on every forward pass, so it
is an inference-time difference, not a training-only detail.

Why a registered function rather than a lambda
----------------------------------------------
``keras.activations.serialize`` cannot serialize a ``lambda`` or a
``functools.partial``, and that is what every FFN layer in this package calls
from ``get_config()``. A module-level function decorated with
``@register_dl_technique`` serializes to its registered
name and deserializes back to the identical object, so ``.keras`` round-trips
are bit-exact.
"""

import keras
from typing import Callable, Dict

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.exact_activations import EXACT_ACTIVATIONS
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.layers.activations.gelu_tanh")
def gelu_tanh(x: keras.KerasTensor) -> keras.KerasTensor:
    """Tanh-approximate GELU.

    Computes ``0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))``,
    written out with the same operations and constants as the TensorFlow
    backend's ``keras.ops.gelu(x, approximate=True)``, so a float32 input
    gives the backend's result bit for bit.

    The decorator registers this function under its own name, which is what
    makes it survive a ``.keras`` round-trip. Do not replace a use of it with
    ``lambda x: keras.ops.gelu(x, approximate=True)``: that lambda computes
    the same values but cannot be serialized.

    Reference: https://github.com/google-research/bert/blob/master/modeling.py

    :param x: Input tensor of any shape.
    :type x: keras.KerasTensor
    :return: Tensor of the same shape with the tanh-approximate GELU applied.
    :rtype: keras.KerasTensor
    """
    # DECISION plan-2026-10-14T062616-81938e81/D-218
    # Do NOT delegate to keras.ops.gelu(x, approximate=True): TensorFlow builds
    # its 0.044715 as a float32 constant cast up (math_ops.cast of a Python
    # float), so a float64 input came back off by 9.0e-10. Python floats here
    # are converted in x's dtype. See decisions.md D-218.
    return 0.5 * x * (
        1.0 + keras.ops.tanh(
            0.7978845608028654 * (x + 0.044715 * keras.ops.power(x, 3))
        )
    )


# ---------------------------------------------------------------------

#: The one name-to-callable table of the package, read by
#: :func:`dl_techniques.layers.activations.common.resolve_activation` (and through it by
#: ``resolve_activation_layer`` and every layer that resolves an ``activation`` argument).
#: It holds the identifiers understood on top of the stock Keras vocabulary.
#: The three tanh keys map to the same function; they are the spellings the upstream
#: references use, so a port can name its reference's activation verbatim.
#: ``"gelu"`` and ``"leaky_relu"`` come from ``exact_activations.EXACT_ACTIVATIONS`` and
#: shadow the stock names with forms that are exact at float64 and bit-identical to stock
#: at float32 (D-277).
#:
#: A public, read-only name: do not mutate it. A key added here is understood by every
#: resolver entry point at once, so a new spelling needs a registered, serializable function
#: (a lambda cannot round-trip a ``.keras`` file).
EXTENDED_ACTIVATIONS: Dict[str, Callable[[keras.KerasTensor], keras.KerasTensor]] = {
    "gelu_tanh": gelu_tanh,
    "gelu_approximate": gelu_tanh,
    # "gelu_pytorch_tanh" is HuggingFace's spelling.
    "gelu_pytorch_tanh": gelu_tanh,
    **EXACT_ACTIVATIONS,
}

# Prose of plan-2026-09-15T034909-a7edc8da/D-010 (step 5d), formerly the docstring of this
# module's own ``resolve_activation``, kept verbatim: "There is a name clash with
# ``layers.activations.common.resolve_activation``. That module's own docstring already
# documents it: 'this one rejects ``keras.layers.Layer`` instances, the other extends
# ``keras.activations.get`` with the tanh-GELU spellings.' The two are intentionally
# distinct functions, not a duplicate to unify."
#
# SUPERSEDED 2026-12-09 (plan-2026-12-09T143156-1f87a838, step 14, D-036) -- the two are now
# one. The ruling above is kept as it was written; only its premise is re-measured.
#   measured 2026-12-09 at 80ffaff19: one name, two contracts. ``common.resolve_activation``
#       rejected a Layer and refused ``"gelu_tanh"``; this module's function accepted both;
#       8 modules imported this one for the tanh spellings or the Layer pass-through, and
#       ``resolve_activation_layer("gelu_tanh")`` raised.
#   now: ``common.resolve_activation(identifier, *, allow_layer=False)`` is the only
#       resolver, reads :data:`EXTENDED_ACTIVATIONS`, and ``allow_layer=True`` keeps the
#       old accept-a-Layer contract for the 8 modules that had it. Do NOT add a second
#       resolver to this module.

# ---------------------------------------------------------------------
