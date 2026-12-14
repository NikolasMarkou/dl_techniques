"""``RFFKernelLayer`` must survive a second trace of a subclassed model.

``build()`` used to leave a tensor behind::

    self._scale_factor = keras.ops.sqrt(2.0 / self.n_features)

A tensor created while ``build`` runs inside a ``tf.function`` belongs to that
trace's graph. The first call of a subclassed model builds the layer inside a
traced function, so the constant is captured there; a SECOND ``tf.function``
over the same model then reads it and raises
``InaccessibleTensorError: <tf.Tensor 'rff_kernel_layer/Sqrt:0' ...> is out of
scope and cannot be used here``.

The package already avoids this for ``KANvolution.grid``, which is built from a
NumPy array inside its initializer. A Python float is the same fix here.
"""

import keras
import numpy as np
import tensorflow as tf

from dl_techniques.layers.structured_linear.random_fourier_features import (
    RFFKernelLayer,
)


class RFFModel(keras.Model):
    def __init__(self):
        super().__init__()
        self.rff = RFFKernelLayer(8, n_features=16)

    def call(self, inputs):
        return self.rff(inputs)


def test_a_second_trace_of_a_subclassed_model_works():
    model = RFFModel()
    tf.function(lambda v: model(v))(tf.ones((2, 8)))
    out = tf.function(lambda v: model(v) * 2.0)(tf.ones((3, 8)))
    assert tuple(out.shape) == (3, 8)
    assert np.all(np.isfinite(np.asarray(out)))


def test_the_two_traces_agree():
    model = RFFModel()
    first = tf.function(lambda v: model(v))(tf.ones((2, 8)))
    second = tf.function(lambda v: model(v))(tf.ones((2, 8)))
    np.testing.assert_allclose(
        np.asarray(first), np.asarray(second), atol=0.0, rtol=0
    )


def test_the_scale_factor_is_a_python_float():
    """The constant is read in ``call`` on every trace, so it must not be a tensor."""
    layer = RFFKernelLayer(8, n_features=16)
    layer.build((None, 8))
    assert isinstance(layer._scale_factor, float)
    np.testing.assert_allclose(
        layer._scale_factor, np.sqrt(2.0 / 16), atol=1e-12, rtol=0
    )
