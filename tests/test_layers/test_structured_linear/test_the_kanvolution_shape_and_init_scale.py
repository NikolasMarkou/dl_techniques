"""KANvolution's declared output shape, and the scale its weights start at.

Two defects, one shape and one numerics:

* ``compute_output_shape`` ignored the dilation. With ``padding="valid"``,
  ``dilation_rate=2``, a 3x3 kernel and a 12x12 input it declared 10x10 and the
  layer returned 8x8.
* The weights are stored ``(filters, channels, kh, kw)``, and Keras' fan-based
  initializers read the LAST TWO axes as fan-in and fan-out, so
  ``glorot_uniform`` computed its fans from ``kh`` and ``kw``. Measured at
  ``filters = channels = 32``, 3x3: ``|w_silu|`` max was 0.031 where the
  true-fan Glorot limit is 0.102, ``|control_points|`` max was 0.0099, the
  spline branch ``w_spline * control_points`` peaked at 3.1e-04, and the output
  standard deviation was 0.098 against 0.951 for a ``Conv2D`` with the same
  initializer.
"""

import keras
import numpy as np
import pytest

from dl_techniques.layers.structured_linear.kanvolution import KANvolution


# ---------------------------------------------------------------------
# compute_output_shape


@pytest.mark.parametrize(
    "padding,dilation,strides,expected",
    [
        ("valid", 1, 1, (None, 10, 10, 4)),
        ("valid", 2, 1, (None, 8, 8, 4)),
        ("valid", 3, 1, (None, 6, 6, 4)),
        ("valid", 1, 2, (None, 5, 5, 4)),
        ("same", 1, 1, (None, 12, 12, 4)),
        ("same", 2, 1, (None, 12, 12, 4)),
        ("same", 1, 2, (None, 6, 6, 4)),
    ],
)
def test_the_declared_shape_matches_the_layer(padding, dilation, strides, expected):
    layer = KANvolution(
        4,
        3,
        padding=padding,
        dilation_rate=dilation,
        strides=strides,
    )
    declared = layer.compute_output_shape((None, 12, 12, 8))
    assert declared == expected, declared
    actual = layer(np.zeros((2, 12, 12, 8), "float32"))
    assert tuple(actual.shape) == (2,) + expected[1:], (
        f"declared {declared}, the layer returned {tuple(actual.shape)}"
    )


# ---------------------------------------------------------------------
# initialization scale


def _glorot_limit(filters, channels, kh, kw):
    fan_in = channels * kh * kw
    fan_out = filters * kh * kw
    return float(np.sqrt(6.0 / (fan_in + fan_out)))


def test_the_kernel_weights_are_drawn_with_the_true_fans():
    layer = KANvolution(32, 3)
    layer.build((None, 8, 8, 32))
    limit = _glorot_limit(32, 32, 3, 3)
    for weight in (layer.w_spline, layer.w_silu):
        peak = float(np.abs(np.asarray(keras.ops.convert_to_numpy(weight))).max())
        assert peak <= limit + 1e-6, (
            f"peak {peak} exceeds the true-fan Glorot limit {limit}: the draw "
            f"still reads kh and kw as the fans"
        )
        assert peak > 0.5 * limit, (
            f"peak {peak} is far below the true-fan Glorot limit {limit}"
        )


def test_the_output_scale_is_comparable_to_a_conv2d():
    keras.utils.set_random_seed(0)
    x = np.random.default_rng(0).normal(size=(8, 8, 8, 32)).astype("float32")
    kan = KANvolution(32, 3, use_bias=False)
    conv = keras.layers.Conv2D(32, 3, use_bias=False)
    kan_std = float(np.asarray(kan(x)).std())
    conv_std = float(np.asarray(conv(x)).std())
    assert kan_std > 0.1 * conv_std, (
        f"KANvolution output std {kan_std:.4f} against Conv2D {conv_std:.4f}: "
        f"the spline branch is still negligible at init"
    )


def test_the_spline_branch_is_not_negligible_at_init():
    layer = KANvolution(32, 3)
    layer.build((None, 8, 8, 32))
    spline = np.asarray(keras.ops.convert_to_numpy(layer.w_spline))
    control = np.asarray(keras.ops.convert_to_numpy(layer.control_points))
    peak = float(np.abs(spline[..., None] * control).max())
    assert peak > 1e-3, (
        f"w_spline * control_points peaks at {peak}: the spline branch is "
        f"still an order of magnitude below the SiLU branch"
    )


def test_control_points_has_its_own_initializer():
    layer = KANvolution(4, 3, control_points_initializer="ones")
    layer.build((None, 6, 6, 3))
    assert np.allclose(np.asarray(keras.ops.convert_to_numpy(layer.control_points)), 1.0)


def test_the_default_control_points_initializer_is_a_small_normal():
    layer = KANvolution(4, 3)
    assert isinstance(
        layer.control_points_initializer, keras.initializers.RandomNormal
    )


def test_the_initializer_round_trips():
    layer = KANvolution(4, 3, control_points_initializer="he_normal")
    rebuilt = KANvolution.from_config(layer.get_config())
    assert isinstance(
        rebuilt.control_points_initializer, keras.initializers.HeNormal
    )


# ---------------------------------------------------------------------
# the basis


@pytest.mark.parametrize("grid_size", [2, 5, 16, 32])
def test_the_basis_sums_to_one(grid_size):
    """The returned basis is normalized; the RAW weights are not always.

    An audit called the division by the sum redundant, on the grounds that the
    linear B-spline weights sum to exactly 1. They do at grid sizes 2, 16 and
    32, and at grid_size 5 the raw sum is 0.99999994 -- one ulp short -- which
    is what the division corrects. Removing it is therefore a numerics change,
    not a cleanup, and it stays.
    """
    layer = KANvolution(2, 3, grid_size=grid_size)
    layer.build((None, 8, 8, 3))
    x = np.random.default_rng(0).uniform(-1, 1, size=(20000,)).astype("float32")
    basis = np.asarray(layer._compute_bspline_basis(keras.ops.convert_to_tensor(x)))
    sums = basis.sum(axis=-1)
    assert float(np.abs(sums - 1.0).max()) <= 1.2e-7


def test_the_basis_still_clamps_an_out_of_range_caller():
    """``_compute_bspline_basis`` is callable directly; its clamp is load-bearing."""
    layer = KANvolution(2, 3, grid_size=8)
    layer.build((None, 8, 8, 3))
    basis = np.asarray(
        layer._compute_bspline_basis(keras.ops.convert_to_tensor(
            np.array([-2.0, 2.0, 0.0], "float32")
        ))
    )
    np.testing.assert_allclose(basis.sum(axis=-1), 1.0, rtol=1e-6, atol=1e-6)
