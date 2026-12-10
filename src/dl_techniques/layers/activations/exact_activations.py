"""
Exact GELU and LeakyReLU: registered forms whose constants follow the input dtype.

Motivation
----------
TensorFlow 2.18 builds two activation constants in float32 even when the input
is float64 (measured, D-218 and plan-2026-10-14T062616-81938e81 F-11):

- ``keras.ops.gelu(x, approximate=False)``, ``keras.activations.gelu`` and the
  string ``"gelu"`` all reach ``tf.nn.gelu``, which divides by
  ``math_ops.cast(1.4142135623730951, features.dtype)``. ``math_ops.cast``
  turns the Python float into a float32 tensor first and then widens it, so a
  float64 GELU is off by up to ``5.02e-9`` against a float64 erf reference.
- ``keras.layers.LeakyReLU``, ``keras.ops.leaky_relu`` and
  ``keras.activations.leaky_relu`` reach the ``LeakyRelu`` op, whose slope is a
  float32 op attribute: a float64 slope of ``0.01`` applies as
  ``0.009999999776482582`` (``2.2e-8`` relative).

The forms here write the same expressions out with Python-float constants,
which the backend converts in the input's dtype:

- :func:`exact_gelu` is ``0.5 * x * (1 + erf(x / 1.4142135623730951))``. At
  float64 it is within ``8.9e-16`` of the reference; at float32 it is the same
  op sequence as ``tf.nn.gelu`` and bit-identical to it (300,000 points,
  asserted).
- :func:`exact_leaky_relu` is ``where(x > 0, x, negative_slope * x)``. At
  float64 it is exact; at float32 it is bit-identical to the ``LeakyRelu`` op
  for the slopes 0.01, 0.2 and 0.3, and its gradient at 0 is the slope, as
  stock's is.
- :class:`ExactLeakyReLU` is ``keras.layers.LeakyReLU`` with ``call`` routed
  through :func:`exact_leaky_relu` for every dtype but float32. At float32 it
  runs the stock op (bit-identical, see above), which TFLite writes as one
  ``LEAKY_RELU`` instead of GREATER, MUL and SELECT_V2.

:data:`EXACT_ACTIVATIONS` maps the two stock names to these forms. The shared
resolver (``common.resolve_activation``, through ``gelu_tanh.EXTENDED_ACTIVATIONS``,
which holds these two entries)
consults it before ``keras.activations.get``, so a layer configured with the
string ``"gelu"`` or ``"leaky_relu"`` gets the exact form and keeps storing the
string.

Why registered, and why new names
---------------------------------
``keras.activations.serialize`` returns the bare function name for any function
whose ``__name__`` is one of its own built-ins. An unregistered function named
``gelu`` therefore serializes to ``"gelu"`` and reloads as STOCK gelu, a silent
revert. Registered under names that differ from stock (``exact_gelu``,
``exact_leaky_relu``, ``ExactLeakyReLU``), they serialize to a dict that
reloads the repo object. A stock layer given one of these callables stores that
dict in its own ``activation`` config entry.
"""

import keras
from typing import Any, Callable, Dict, Optional

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

_PACKAGE = "dl_techniques.layers.activations.exact_activations"


@register_dl_technique(_PACKAGE)
def exact_gelu(x: keras.KerasTensor) -> keras.KerasTensor:
    """Exact (error-function) GELU, computed in the input's dtype.

    ``0.5 * x * (1 + erf(x / sqrt(2)))``, with ``sqrt(2)`` written as the
    Python float ``1.4142135623730951`` and divided, not multiplied by its
    reciprocal: ``x * 0.7071067811865476`` is up to ``1.4e-6`` away from stock
    at float32, the division is bit-identical to it.

    :param x: Input tensor of any shape and floating dtype.
    :type x: keras.KerasTensor
    :return: Tensor of the same shape and dtype with GELU applied.
    :rtype: keras.KerasTensor
    """
    # DECISION plan-2026-10-14T062616-81938e81/D-277
    # Do NOT delegate to keras.ops.gelu / keras.activations.gelu: tf.nn.gelu
    # builds sqrt(2) as a float32 constant cast up, so a float64 input comes
    # back off by 5.02e-9. Do NOT rename this function to `gelu`: an
    # unregistered or stock-named function serializes to the string "gelu"
    # and reloads as stock. See decisions.md D-277.
    return 0.5 * x * (1.0 + keras.ops.erf(x / 1.4142135623730951))


@register_dl_technique(_PACKAGE)
def exact_leaky_relu(
    x: keras.KerasTensor, negative_slope: float = 0.2
) -> keras.KerasTensor:
    """Leaky ReLU whose slope is applied in the input's dtype.

    ``where(x > 0, x, negative_slope * x)``. The default slope ``0.2`` is
    ``keras.activations.leaky_relu``'s. ``where`` keeps stock's gradient at
    ``x = 0`` (the slope); ``maximum(x, negative_slope * x)`` would give 1.

    :param x: Input tensor of any shape and floating dtype.
    :type x: keras.KerasTensor
    :param negative_slope: Slope for ``x <= 0``.
    :type negative_slope: float
    :return: Tensor of the same shape and dtype.
    :rtype: keras.KerasTensor
    """
    # DECISION plan-2026-10-14T062616-81938e81/D-277
    # Do NOT call keras.ops.leaky_relu: the LeakyRelu op carries its slope as
    # a float32 attribute (0.01 applies as 0.009999999776482582 at float64).
    # Do NOT use maximum(x, a * x): its gradient at 0 is 1, stock's is a.
    return keras.ops.where(x > 0, x, negative_slope * x)


@register_dl_technique(_PACKAGE)
class ExactLeakyReLU(keras.layers.LeakyReLU):
    """``keras.layers.LeakyReLU`` computed by :func:`exact_leaky_relu`.

    Same constructor (default slope ``0.3``), config and masking as the stock
    layer; only ``call`` changes, and only off float32. A layer on the default float32 policy still
    casts a float64 input down to float32 before ``call``, so construct it with
    the owning layer's ``dtype``.

    :param negative_slope: Slope for ``x <= 0``. Defaults to ``0.3``.
    :type negative_slope: float
    :param kwargs: Base ``keras.layers.Layer`` arguments (``name``, ``dtype``).
    """

    def call(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Apply the leaky ReLU with this layer's slope: stock at float32, :func:`exact_leaky_relu` otherwise.

        :param inputs: Input tensor.
        :type inputs: keras.KerasTensor
        :return: Tensor of the same shape and dtype.
        :rtype: keras.KerasTensor
        """
        # DECISION plan-2026-11-13T105600-3a8319ef/D-039
        # At float32 the stock layer's own op is used: it is bit-identical to ``exact_leaky_relu`` there (asserted over
        # 300,000 points) and lowers to ONE TFLite ``LEAKY_RELU``, which the default XNNPACK delegate takes. The
        # ``where`` form lowers to GREATER, MUL and SELECT_V2, which it does not: a U-Net then runs as one delegate
        # partition per activation (28 for bfunet/tiny instead of 1), a slower file, and a fixed-shape file read at
        # another size crashed the interpreter (segmentation fault in ``xnn_invoke_runtime``) where the stock graph
        # returned wrong numbers. Do NOT send float32 through ``exact_leaky_relu`` "for one code path", and do NOT send
        # float64 through ``super().call``: the stock op carries its slope as a float32 attribute (2.2e-8 off), which
        # is the whole reason this layer exists. ``super().call`` is no raw spelling for the census; do NOT write
        # ``keras.ops.leaky_relu`` here (its census row only shrinks).
        # NOTE 2026-12-10 (plan-2026-12-09T143156-1f87a838/D-040, D-042): the "2.2e-8" above is the
        # error at slope 0.01. The slope is rounded to float32, so the error depends on the slope:
        # 2.2e-8 relative at slope 0.01 and 1.5e-8 at slope 0.2, measured on the stock float64 op
        # (scratch_step16_2/leaky_measure_out.txt). The sentence above is kept as it was written.

        # DECISION plan-2026-12-09T143156-1f87a838/D-032
        # `dtype_name` is imported HERE, not at the top of the module: `common` imports
        # this module at import time (for `EXACT_ACTIVATIONS` and `exact_name`), so a
        # top-level `from ...common import dtype_name` is a cycle that fails whichever
        # of the two is imported first. Do NOT hoist it, and do NOT copy the
        # `getattr(d, "name", None) or str(d)` idiom back in: it never matched a torch
        # dtype (`str(torch.float32)` is "torch.float32"), so the float32 fork was
        # silently skipped there. See decisions.md D-032.
        from dl_techniques.layers.activations.common import dtype_name

        name = dtype_name(inputs.dtype)
        if name == "float32":
            return super().call(inputs)
        return exact_leaky_relu(inputs, negative_slope=self.negative_slope)


# ---------------------------------------------------------------------

#: The repo table the shared resolver consults before ``keras.activations.get``.
#: Interface contract: keys are the stock Keras names whose TensorFlow kernels
#: round a float64 constant to float32; values are the registered exact forms,
#: each callable as ``f(tensor) -> tensor`` with stock's default arguments. Any
#: other name is absent, and a resolver falls through to Keras for it.
EXACT_ACTIVATIONS: Dict[str, Callable[..., Any]] = {
    "gelu": exact_gelu,
    "leaky_relu": exact_leaky_relu,
}


def substitute_exact(identifier: Any) -> Any:
    """Swap the two stock names for their exact forms; return anything else as is.

    For a site that hands an activation to a stock Keras layer
    (``keras.layers.Activation(substitute_exact(spec))``,
    ``keras.layers.Dense(..., activation=substitute_exact(spec))``). Unlike a
    resolver it does not resolve: every other string, ``None``, a callable, a
    serialized dict or a layer instance reaches the stock layer exactly as it
    did before, so the stock layer's own handling of them is unchanged.

    Interface contract (shared by the stock-layer sites): accepts any value;
    returns ``EXACT_ACTIVATIONS[identifier]`` when ``identifier`` is a ``str``
    key of that table, else ``identifier`` itself (same object). Never raises.

    :param identifier: An activation spec in any form a stock layer accepts.
    :type identifier: Any
    :return: The exact form, or ``identifier`` unchanged.
    :rtype: Any
    """
    if isinstance(identifier, str) and identifier in EXACT_ACTIVATIONS:
        return EXACT_ACTIVATIONS[identifier]
    return identifier


def exact_name(activation: Any) -> Optional[str]:
    """The stock name an exact form stands for, or ``None``.

    The inverse of :data:`EXACT_ACTIVATIONS` for a ``get_config``: a layer that
    resolved ``"gelu"`` to :func:`exact_gelu` writes ``"gelu"`` back, so its
    config keeps the string it was given and reloading resolves the exact form
    again.

    Interface contract (shared by ``common.serialize_activation`` and the
    layers that serialize a resolved callable): returns the table key whose
    value IS ``activation`` (identity, not equality), else ``None``. Never
    raises.

    :param activation: Any value, usually a resolved activation callable.
    :type activation: Any
    :return: ``"gelu"``, ``"leaky_relu"`` or ``None``.
    :rtype: Optional[str]
    """
    for name, exact in EXACT_ACTIVATIONS.items():
        if activation is exact:
            return name
    return None

# ---------------------------------------------------------------------
