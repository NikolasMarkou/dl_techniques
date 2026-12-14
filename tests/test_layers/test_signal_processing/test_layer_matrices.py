"""The cross-layer matrices: serialization, mixed precision, graph mode.

Every layer is exercised three ways for serialization, once under
``mixed_float16``, and once inside a ``tf.function``; the layers that claim to
support an unknown height and width are also built inside a functional model
with dynamic spatial dims. The per-layer suites cover behaviour; this file
covers the contract that has to hold for all of them at once.
"""

import numpy as np
import pytest
import keras
import tensorflow as tf

from dl_techniques.layers.signal_processing import (
    AdvancedLaplacianFilter,
    CLAHE,
    Canny,
    FFTLayer,
    GaussianFilter,
    GaussianPyramid,
    HaarWaveletDecomposition,
    HaarWaveletReconstruction,
    IFFTLayer,
    LaplacianFilter,
    LaplacianPyramidLevel,
    ShearletTransform,
    StrongAugmentation,
)

B, H, W, C = 2, 16, 16, 3


def _image(shape=(B, H, W, C), seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype("float32")


def _signal(shape=(B, H, C), seed=1):
    return np.random.default_rng(seed).normal(size=shape).astype("float32")


#: ``(factory, kwargs, input)`` for every layer. Non-default arguments on
#: purpose: list-typed pairs, ``"symmetric"`` padding, ``blur_trainable=True``,
#: ``input_value_range=None`` and a seed are all the shapes a config round trip
#: has to survive.
LAYERS = [
    ("GaussianFilter", lambda: GaussianFilter(
        kernel_size=[5, 5], strides=[1, 1], sigma=1.5, padding="symmetric"
    ), _image()),
    ("GaussianPyramid", lambda: GaussianPyramid(
        levels=2, kernel_size=[3, 3], padding="symmetric"
    ), _image()),
    ("LaplacianFilter", lambda: LaplacianFilter(kernel_size=[5, 5], sigma=1.0), _image()),
    ("AdvancedLaplacianFilter", lambda: AdvancedLaplacianFilter(
        method="log", kernel_size=[5, 5], strides=[1, 1]
    ), _image()),
    ("LaplacianPyramidLevel", lambda: LaplacianPyramidLevel(
        blur_kernel_size=[4, 4], blur_trainable=True
    ), _image()),
    ("Canny", lambda: Canny(
        sigma=1.0, threshold_min=40, threshold_max=90, tracking_connection=3
    ), _image((B, H, W, 1))),
    ("CLAHE", lambda: CLAHE(tile_size=8, n_bins=64), _image((B, H, W, 1))),
    ("HaarWaveletDecomposition", lambda: HaarWaveletDecomposition(num_levels=2), _signal()),
    ("ShearletTransform", lambda: ShearletTransform(scales=2, directions=4),
     _image((B, H, W, 1))),
    ("FFTLayer", lambda: FFTLayer(norm="ortho"), _image()),
    ("IFFTLayer", lambda: IFFTLayer(norm="ortho"), _image((B, H, W, 2 * C))),
    ("StrongAugmentation", lambda: StrongAugmentation(
        cutmix_prob=0.5, input_value_range=None, seed=7
    ), _image((B, 8, 8, C))),
]

LAYER_IDS = [name for name, _, _ in LAYERS]


def _outputs_of(layer, x):
    """Call a layer and flatten whatever it returns into a list of tensors."""
    out = layer(x)
    if isinstance(out, (list, tuple)):
        flat = []
        for item in out:
            flat.extend(_outputs_of_item(item))
        return flat
    return [out]


def _outputs_of_item(item):
    if isinstance(item, (list, tuple)):
        flat = []
        for entry in item:
            flat.extend(_outputs_of_item(entry))
        return flat
    return [item]


def _flatten(structure):
    if isinstance(structure, (list, tuple)):
        flat = []
        for item in structure:
            flat.extend(_flatten(item))
        return flat
    return [structure]


# ---------------------------------------------------------------------
# 1. Serialization: config round trip, save/load, clone_model
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name, factory, x", LAYERS, ids=LAYER_IDS)
def test_config_round_trip(name, factory, x):
    layer = factory()
    reference = [np.asarray(t) for t in _outputs_of(layer, x)]

    rebuilt = type(layer).from_config(layer.get_config())
    rebuilt(x)  # builds, so the weights exist
    rebuilt.set_weights(layer.get_weights())

    for expected, got in zip(reference, _outputs_of(rebuilt, x)):
        np.testing.assert_allclose(np.asarray(got), expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("name, factory, x", LAYERS, ids=LAYER_IDS)
def test_save_and_load(name, factory, x, tmp_path):
    inputs = keras.Input(shape=x.shape[1:])
    outputs = factory()(inputs)
    model = keras.Model(inputs, outputs)
    reference = [np.asarray(t) for t in _flatten(model(x))]

    path = str(tmp_path / f"{name}.keras")
    model.save(path)
    loaded = keras.models.load_model(path)

    for expected, got in zip(reference, _flatten(loaded(x))):
        np.testing.assert_allclose(np.asarray(got), expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("name, factory, x", LAYERS, ids=LAYER_IDS)
def test_clone_model(name, factory, x):
    inputs = keras.Input(shape=x.shape[1:])
    model = keras.Model(inputs, factory()(inputs))
    reference = [np.asarray(t) for t in _flatten(model(x))]

    clone = keras.models.clone_model(model)
    for expected, got in zip(reference, _flatten(clone(x))):
        np.testing.assert_allclose(np.asarray(got), expected, atol=1e-5, rtol=0)


def test_the_reconstruction_round_trips_through_a_config():
    x = _signal()
    bands = HaarWaveletDecomposition(num_levels=2)(x)
    layer = HaarWaveletReconstruction(num_levels=2)
    rebuilt = HaarWaveletReconstruction.from_config(layer.get_config())
    np.testing.assert_allclose(
        np.asarray(rebuilt(list(bands))), x, atol=1e-5, rtol=0
    )


# ---------------------------------------------------------------------
# 2. Mixed precision
# ---------------------------------------------------------------------


@pytest.fixture
def mixed_float16():
    previous = keras.config.dtype_policy()
    keras.config.set_dtype_policy("mixed_float16")
    yield
    keras.config.set_dtype_policy(previous)


@pytest.mark.parametrize("name, factory, x", LAYERS, ids=LAYER_IDS)
def test_mixed_float16_is_finite_and_returns_float16(name, factory, x, mixed_float16):
    layer = factory()
    out = layer(keras.ops.convert_to_tensor(x.astype("float16")))
    for tensor in _outputs_of(layer, keras.ops.convert_to_tensor(x.astype("float16"))):
        assert tensor.dtype == "float16", f"{name} returned {tensor.dtype}"
        assert np.isfinite(np.asarray(tensor, dtype="float32")).all()
    assert out is not None


def test_variables_stay_in_the_variable_dtype(mixed_float16):
    """N-05: a variable is created in the variable dtype and autocast on read.
    Only ShearletTransform opts out, and it does so explicitly (D-054)."""
    gaussian = GaussianFilter(kernel_size=(5, 5))
    gaussian.build((None, H, W, C))
    assert gaussian.kernel.dtype == "float32"

    canny = Canny()
    canny.build((None, H, W, 1))
    assert canny.gaussian_kernel.dtype == "float32"
    assert canny.sobel_kernel.dtype == "float32"

    shearlet = ShearletTransform(scales=2, directions=4)
    shearlet.build((None, H, W, 1))
    assert shearlet.filter_bank_real.dtype == "float32"
    assert shearlet.filter_bank_imag.dtype == "float32"

    clahe = CLAHE()
    clahe.build((None, H, W, 1))
    assert clahe.mapping_kernel.dtype == "float32"


def test_canny_returns_the_input_dtype_under_mixed_float16(mixed_float16):
    """Its contract, stated in AGENTS.md: the output keeps the input dtype."""
    x = keras.ops.convert_to_tensor(_image((B, H, W, 1)).astype("float16"))
    assert Canny()(x).dtype == "float16"


# ---------------------------------------------------------------------
# 3. Graph mode
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name, factory, x", LAYERS, ids=LAYER_IDS)
def test_runs_inside_tf_function(name, factory, x):
    layer = factory()
    fn = tf.function(lambda value: layer(value))
    eager = [np.asarray(t) for t in _outputs_of(layer, x)]
    traced = [np.asarray(t) for t in _outputs_of(layer, x)]
    graph = [np.asarray(t) for t in _flatten(fn(tf.constant(x)))]

    assert len(graph) == len(eager) == len(traced)
    for expected, got in zip(eager, graph):
        np.testing.assert_allclose(got, expected, atol=1e-4, rtol=0)


#: Layers that document support for an unknown height and width. The rest
#: either need a static spatial size (ShearletTransform) or a static channel
#: count.
DYNAMIC_LAYERS = [
    ("GaussianFilter", lambda: GaussianFilter(kernel_size=(5, 5)), (None, None, C)),
    ("GaussianPyramid", lambda: GaussianPyramid(levels=2), (None, None, C)),
    ("LaplacianFilter", lambda: LaplacianFilter(), (None, None, C)),
    ("AdvancedLaplacianFilter", lambda: AdvancedLaplacianFilter(method="log"), (None, None, C)),
    ("Canny", lambda: Canny(), (None, None, 1)),
    ("CLAHE", lambda: CLAHE(tile_size=8), (None, None, 1)),
    ("FFTLayer", lambda: FFTLayer(), (None, None, C)),
    ("StrongAugmentation", lambda: StrongAugmentation(cutmix_prob=0.0), (None, None, C)),
]


@pytest.mark.parametrize(
    "name, factory, shape",
    DYNAMIC_LAYERS,
    ids=[name for name, _, _ in DYNAMIC_LAYERS],
)
def test_functional_model_with_dynamic_spatial_dims(name, factory, shape):
    inputs = keras.Input(shape)
    model = keras.Model(inputs, factory()(inputs))

    small = _image((1, 12, 20, shape[-1]))
    large = _image((1, 24, 16, shape[-1]))
    # A pyramid returns a list, so read the first output of whatever came back.
    first_small = _flatten(model(small))[0]
    first_large = _flatten(model(large))[0]
    assert tuple(first_small.shape)[1:3] == (12, 20)
    assert tuple(first_large.shape)[1:3] == (24, 16)


def test_a_layer_that_needs_a_static_size_says_so():
    """ShearletTransform fixes its bank at build, so a dynamic spatial size is
    a ValueError there rather than a silent wrong answer."""
    with pytest.raises(ValueError):
        ShearletTransform()(keras.Input((None, None, 1)))


# ---------------------------------------------------------------------
# 4. Reference checks
# ---------------------------------------------------------------------


def _numpy_separable_gaussian(x, kernel_size, sigma):
    """Blur by an explicit separable convolution in NumPy.

    Zero-padded, which is what ``padding="same"`` does.
    """
    taps = np.exp(-((np.arange(kernel_size) - (kernel_size - 1) / 2) ** 2)
                  / (2 * sigma ** 2))
    taps /= taps.sum()

    pad = kernel_size // 2
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="constant")
    out = np.zeros_like(x)
    for i in range(x.shape[1]):
        for j in range(x.shape[2]):
            window = padded[:, i:i + kernel_size, j:j + kernel_size, :]
            out[:, i, j, :] = np.einsum("c,bcde,d->be", taps, window, taps)
    return out


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_gaussian_filter_matches_a_numpy_separable_gaussian(sigma):
    x = _image((1, 12, 12, 2))
    layer = GaussianFilter(kernel_size=(7, 7), sigma=sigma)
    expected = _numpy_separable_gaussian(x, 7, sigma)
    np.testing.assert_allclose(np.asarray(layer(x)), expected, atol=1e-5, rtol=0)


def test_canny_step_edge_is_at_the_step_and_at_most_two_columns_wide():
    """A vertical step between 0 and 255 gives an edge at the step, no wider
    than the two columns non-maximum suppression can leave."""
    image = np.zeros((1, 32, 32, 1), dtype="float32")
    image[:, :, 16:] = 255.0
    edges = np.asarray(Canny(sigma=1.5, threshold_min=20, threshold_max=40)(image))
    row_profile = edges[0, 8:24, :, 0].sum(axis=0)
    marked = np.flatnonzero(row_profile > 0)

    assert marked.size > 0, "the step produced no edge at all"
    assert marked.size <= 2, f"the edge is {marked.size} columns wide"
    assert np.all(np.abs(marked - 15.5) <= 1.0), (
        f"the edge is not at the step: columns {marked.tolist()}"
    )
