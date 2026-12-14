# signal_processing

Keras 3 layers that do classical signal and image processing: blurring, edge detection, wavelets, Fourier transforms, shearlets, histogram equalization and a training-time augmentation. It lives at `src/dl_techniques/layers/signal_processing/` in the `dl_techniques` library.

## What it is for

Most layers in a neural network learn their weights. The layers here mostly do not. They apply a known formula, such as a Gaussian blur or a Haar wavelet, so a model can use that formula as a fixed building block inside a normal Keras graph. You can feed a model a blurred image, a set of frequency bands or an edge map without leaving Keras, and the result saves and loads like any other layer.

Two layers differ from the rest. `CLAHE` has one small trainable weight (a gate over histogram bins). `StrongAugmentation` changes the input only while training and does nothing at inference.

Models in this repo use these layers: PW-FNet uses `FFTLayer`/`IFFTLayer`, CoSH-Net uses `ShearletTransform`, Depth Anything uses `StrongAugmentation`, and the PRISM time-series blocks use `HaarWaveletDecomposition`.

## How it works

Every layer is a `keras.layers.Layer` registered with `register_dl_technique("dl_techniques.layers.signal_processing.<module>")`, and implements `build`, `call`, `compute_output_shape` and `get_config`. Images are channels-last `[batch, H, W, C]` unless a layer says otherwise. Every layer sets an `input_spec` in `build`, and every constructor argument is parsed through `_args.py`, so a bad value is a `ValueError` at construction rather than a backend error at call time.

`gaussian_filter.py` is the base the others lean on. It builds a Gaussian kernel and applies it as a depthwise convolution (each channel blurred on its own). The helper `symmetric_same_pad` (in `_padding.py`, re-exported here) mirrors the border so a constant image stays constant after filtering.

```mermaid
flowchart LR
    GF[GaussianFilter + symmetric_same_pad] --> GP[GaussianPyramid]
    GF --> LF[LaplacianFilter / AdvancedLaplacianFilter]
    GF --> LP[LaplacianPyramidLevel]
    GF -. symmetric_same_pad only .-> CN[Canny]
```

The rest are independent:

- `FFTLayer` / `IFFTLayer` turn a real map into real and imaginary spectra stacked on the channel axis and back.
- `ShearletTransform` takes the 2D FFT, multiplies by a fixed bank of direction-and-scale filters, and transforms back.
- `HaarWaveletDecomposition` repeatedly averages and differences neighboring samples to split a signal into approximation and detail bands.
- `Canny` runs smoothing, Sobel gradients, thin-edge suppression, double thresholding and hysteresis tracking.
- `CLAHE` equalizes the histogram of each image tile separately.
- `StrongAugmentation` jitters brightness and contrast, then pastes a random rectangle from another image in the batch (CutMix).

## Files

- `gaussian_filter.py` - `GaussianFilter` (depthwise Gaussian blur) and the `symmetric_same_pad` helper.
- `gaussian_pyramid.py` - `GaussianPyramid` (list of blurred, progressively downsampled levels) and the functional wrapper `gaussian_pyramid(...)`.
- `laplacian_filter.py` - `LaplacianFilter` (difference of Gaussians), `AdvancedLaplacianFilter` (`'dog'`, `'log'` or `'kernel'` method) and `LaplacianPyramidLevel` (invertible low/high band split).
- `canny.py` - `Canny` edge detector with fixed kernels.
- `clahe.py` - `CLAHE`, trainable contrast-limited adaptive histogram equalization for single-channel images.
- `haar_wavelet_decomposition.py` - `HaarWaveletDecomposition` and `HaarWaveletReconstruction` for 1D, 2D and 3D signals.
- `shearlet_transform.py` - `ShearletTransform`, a fixed shearlet filter bank applied in the Fourier domain.
- `fft_layers.py` - `FFTLayer` and `IFFTLayer`.
- `strong_augmentation.py` - `StrongAugmentation` (brightness and contrast jitter plus CutMix), with `augment_with_mix` and `apply_mix_to_target` for supervised use.
- `_args.py` - the argument parsing every layer uses.
- `_padding.py` - `symmetric_same_pad`.
- `__init__.py` - curated re-exports (15 names). `from dl_techniques.layers.signal_processing import GaussianFilter, Canny` works; so do the module imports below.

## How to use it

```python
import keras
from dl_techniques.layers.signal_processing.gaussian_filter import GaussianFilter
from dl_techniques.layers.signal_processing.laplacian_filter import LaplacianPyramidLevel
from dl_techniques.layers.signal_processing.haar_wavelet_decomposition import HaarWaveletDecomposition
from dl_techniques.layers.signal_processing.fft_layers import FFTLayer, IFFTLayer

x = keras.random.uniform((2, 64, 64, 3))

blurred = GaussianFilter(kernel_size=(5, 5), sigma=1.5, padding="symmetric")(x)

# Exact split and merge of one pyramid level (height and width must be even).
level = LaplacianPyramidLevel()
low, high = level(x)             # low: (2, 32, 32, 3), high: (2, 64, 64, 3)
restored = level.merge(low, high)

# [approx, details_3, details_2, details_1]; each details entry is (LH, HL, HH).
bands = HaarWaveletDecomposition(num_levels=3)(x)

# (2, 64, 64, 3) -> (2, 64, 64, 6) -> (2, 64, 64, 3)
spectrum = FFTLayer()(x)
back = IFFTLayer()(spectrum)
```

Supervised use of `StrongAugmentation`, so the target gets the same pasted rectangle:

```python
from dl_techniques.layers.signal_processing.strong_augmentation import StrongAugmentation

aug = StrongAugmentation(cutmix_prob=0.5, input_value_range=(0.0, 1.0))
x_aug, mix = aug.augment_with_mix(images, training=True)
y_aug = aug.apply_mix_to_target(depth_maps, mix)
```

## Things to know

- Only `CLAHE` and `GaussianFilter(trainable=True)` / `GaussianPyramid(trainable=True)` / `LaplacianPyramidLevel(blur_trainable=True)` have weights that train. Everything else is fixed. `Canny` and `ShearletTransform` keep their kernels as non-trainable weights.
- `CLAHE` takes a single image `(H, W, 1)` or a batch `(B, H, W, 1)` with values on a 0 to 255 scale, runs on `keras.ops` alone, traces inside `@tf.function` and `model.fit`, and accepts an unknown height and width at build time. Its default `kernel_initializer` is `Constant(4.0)`, which puts the gate at 0.982 so a freshly built layer already equalizes; the previous `glorot_uniform` default halved the output range and made the tone curve non-monotonic. A saved model restores its own serialized initializer and is unaffected. The gradient with respect to the input is `None`: pixels only index the lookup table, so only `mapping_kernel` trains.
- `Canny` thresholds (`threshold_min=50`, `threshold_max=80`) are on the 0 to 255 scale. Declare the input range with `value_range=(0.0, 1.0)` for unit-range images and the layer rescales the gradient onto that scale; without the declaration a unit-range image returns an empty map with no warning. The input must be rank 4 with one channel, a `uint8` image is accepted and returned as `uint8`, and `tracking_connection` must be odd. Hysteresis is bounded: the reach is `tracking_iterations * (tracking_connection // 2)` pixels (6 px at the defaults), and a window wider than 3 joins pixels that are not adjacent. The output is a hard 0/1 edge map and passes no useful gradient back.
- `ShearletTransform` needs known (not `None`) height and width at build time, and pins that size: calling it at another size is a `ValueError`, not a shape error inside the multiply. Its `alpha` and `high_freq` arguments are inert (one warning per argument). At the defaults only scales 0 and 1 carry distinct filters: 15 of the 37 filters at 64x64 are duplicates of an earlier one and the bank's numerical rank is 21, which `build` reports in a warning. Only the horizontal cone has directional filters, and the package ships no inverse.
- `FFTLayer` and `IFFTLayer` run the transform in float32 even under a float16 policy. Under float16 the output saturates at the float16 maximum instead of becoming infinite. Use a float32 policy for large maps, or `norm='ortho'`, which makes the pair an isometry and brings the DC term of a 256x256 map of ones from 65536 to 256.
- `HaarWaveletDecomposition` truncates odd lengths and does not stop you from choosing too many levels. Keep `num_levels` below what your input length allows. It returns `[approx, details_K, ..., details_1]`, coarsest first; the first letter of a subband is the filter along the first spatial axis, `L` the sum branch and `H` the difference branch, so in 2D `LH` is low along height and high along width. `HaarWaveletReconstruction` inverts it exactly on even sizes.
- `LaplacianPyramidLevel` raises at build if height or width is odd. `merge(split(x))` is exact for any blur kernel, but the default `(5, 5)` blur is half a pixel out of phase with the bilinear upsampler: on a unit-slope ramp the high band is `-0.5` for `(5, 5)` and `0.0` for `(4, 4)` or `(6, 6)`, and on a smooth sinusoid the high band carries about twice the low-frequency content. Pass an even `blur_kernel_size` when the band split matters; `DownsampleAndSkip` forwards its own `laplacian_kernel_size`, which defaults to `(5, 5)`.
- `GaussianFilter` `sigma` is in pixels. A kernel that is too small truncates the blur: use `kernel_size` of about `6 * sigma + 1` when the exact scale matters.
- `padding="symmetric"` falls back to zero padding (and logs a warning once) if the image is smaller than the pad or the stride is above 1 on an unknown-length axis. Both checks read static shapes.
- `GaussianPyramid` raises when a level would have no pixels left, instead of returning an empty tensor; `scale_factor` must be a positive integer.
- `GaussianFilter` keeps its kernel in the variable dtype (float32) and autocasts it on read, so a float16 policy no longer stores or updates the taps in half precision.
- `StrongAugmentation` returns its input unchanged unless `training` is true, and a symbolic `training` flag works inside a `@tf.function`. Set `input_value_range=None` for inputs that are standardized or in `[-1, 1]`, otherwise jittered values are clipped into `[0, 1]`. Brightness is `x * factor`, so on a range that does not start at zero it scales about zero and a mid-gray image never changes. Pass `seed` to make a run reproducible. The CutMix paste selects one source per pixel, so a non-finite depth value never spreads and an integer target keeps its dtype.
- The Laplacian layers are channels-last only and pin their sub-layers; `LaplacianPyramidLevel` refuses to construct under a global `channels_first`, because its bilinear upsampler reads the global setting through `keras.ops.image.resize`.
- Backends: every layer is written against `keras.ops` and none imports TensorFlow, so the package is backend-agnostic by construction. Only the TensorFlow backend is installed in this environment, so TensorFlow is the only one the tests have run against; the JAX and torch backends are not verified here. `keras.ops.pad(mode="symmetric")` and `keras.ops.bincount` are the two ops most likely to differ first if you try another backend.
- The tests are in `tests/test_layers/test_signal_processing/`.
