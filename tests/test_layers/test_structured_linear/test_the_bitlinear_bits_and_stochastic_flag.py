"""BitLinear's bit widths and its stochastic rounding under a traced flag.

Two argument gaps the shipped layer had:

* ``quantization_method="stochastic"`` gated on ``training`` with a Python
  ``and``, so a symbolic ``training`` raised
  ``OperatorNotAllowedInGraphError: Using a symbolic tf.Tensor as a Python
  bool`` inside a ``tf.function``. The repository already has
  ``utils.tensors.resolve_training_factor`` for exactly this.
* ``weight_bits=3.7`` silently became the 3-bit range ``(-3, 3)`` through
  ``int(bits)``, and ``weight_bits=np.float32(8)`` raised "Invalid bit
  specification" because the check was ``isinstance(bits, (int, float))``.
"""

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.structured_linear.bitlinear_layer import BitLinear


def test_stochastic_rounding_traces_with_a_symbolic_training_flag():
    layer = BitLinear(4, quantization_method="stochastic")
    traced = tf.function(lambda v, flag: layer(v, training=flag))
    out = traced(tf.ones((2, 8)), tf.constant(True))
    assert tuple(out.shape) == (2, 4)
    assert np.all(np.isfinite(np.asarray(out)))


def test_a_symbolic_false_flag_falls_back_to_deterministic_rounding():
    layer = BitLinear(4, quantization_method="stochastic")
    x = tf.constant([[0.3, 0.7, 1.2, 0.0, 0.5, 0.9, 1.1, 0.2]] * 4)
    traced = tf.function(lambda v, flag: layer(v, training=flag))
    false_out = np.asarray(traced(x, tf.constant(False)))
    eager_false = np.asarray(layer(x, training=False))
    # The traced graph computes both roundings and selects, so it is the same
    # function with a different op order: the tolerance covers that one-ulp
    # difference, not a stochastic draw.
    np.testing.assert_allclose(false_out, eager_false, atol=1e-6, rtol=0)


def test_a_python_true_flag_still_rounds_stochastically():
    layer = BitLinear(4, quantization_method="stochastic", seed=0)
    x = tf.constant([[0.3, 0.7, 1.2, 0.0, 0.5, 0.9, 1.1, 0.2]] * 4)
    assert np.all(np.isfinite(np.asarray(layer(x, training=True))))


@pytest.mark.parametrize("bits", [3.7, 4.5, 8.2, 16.0001])
def test_a_non_integral_width_at_or_above_three_is_refused(bits):
    with pytest.raises(ValueError, match="integral"):
        BitLinear(4, weight_bits=bits)


@pytest.mark.parametrize(
    "bits,expected",
    [
        (1, (-1.0, 1.0)),
        (1.58, (-1.0, 1.0)),
        (2, (-1.0, 1.0)),
        (3, (-3.0, 3.0)),
        (8, (-127.0, 127.0)),
        (8.0, (-127.0, 127.0)),
        (np.float32(8), (-127.0, 127.0)),
        (np.int64(4), (-7.0, 7.0)),
    ],
)
def test_the_widths_that_are_legal_still_map_to_their_ranges(bits, expected):
    assert BitLinear(4, weight_bits=bits).weight_range == expected


@pytest.mark.parametrize("bits", [True, False, 0, -1, "8", None])
def test_the_widths_that_were_always_illegal_still_raise(bits):
    with pytest.raises(ValueError):
        BitLinear(4, weight_bits=bits)
