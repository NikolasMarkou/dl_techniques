# signal_processing

Path: `src/dl_techniques/layers/signal_processing/`
Purpose: Keras 3 layers for classical/fixed signal and image processing (blur, edges, wavelets, FFT, shearlets, CLAHE, strong augmentation).

## Scope

In `dl_techniques/layers/` (the custom Keras layer package). This subpackage holds layers whose kernels or transforms come from a formula, not from training. Exceptions with learnable state: `CLAHE.mapping_kernel`, and the Gaussian blur inside `GaussianFilter` / `GaussianPyramid` / `LaplacianPyramidLevel` when `trainable=True` / `blur_trainable=True`.

Not here: learned convolutions (`layers/conv_blocks/`), spatial pooling layers (`layers/pooling/`), complex-valued layers (`layers/complex/`). No `factory.py`. `__init__.py` is a curated re-export (15 names, with `__all__`); the module imports still work and are what the layer tests use.

`StrongAugmentation` is a training-time augmentation and does not belong here by the rule above. It stays because its registered package string is a serialization key; **new augmentation layers belong elsewhere**.

## Architecture

```mermaid
flowchart LR
    ARGS[_args.py<br/>argument parsing] --> GF[gaussian_filter.py]
    ARGS --> GP[gaussian_pyramid.py]
    ARGS --> LAP[laplacian_filter.py]
    ARGS --> HW[haar_wavelet_decomposition.py]
    ARGS --> CL[clahe.py]
    ARGS --> SH[shearlet_transform.py]
    PAD[_padding.py<br/>symmetric_same_pad] --> GF
    PAD --> LAP
    PAD --> CN[canny.py]
    GF --> GP
    GF --> LAP
    UT[utils.tensors.depthwise_gaussian_kernel] --> GF
    FFT[fft_layers.py]
    AU[strong_augmentation.py]
```

Intra-package imports: `gaussian_pyramid.py` imports `GaussianFilter`; `laplacian_filter.py` imports `GaussianFilter`; `canny.py` and `laplacian_filter.py` import `symmetric_same_pad` from `_padding` (`gaussian_filter` re-exports it). All other files are standalone. All classes use `@register_dl_technique("dl_techniques.layers.signal_processing.<module>")` from `dl_techniques.utils.keras_registration`.

Consumers outside the package:

| Consumer | Uses |
| --- | --- |
| `layers/pooling/downsample_and_skip.py` | `LaplacianPyramidLevel` |
| `layers/time_series/prism_blocks.py` | `HaarWaveletDecomposition` |
| `layers/geometric/sparse_depth_splat.py` | `GaussianFilter` |
| `models/vision/coshnet/model.py`, `train/coshnet/train_coshnet.py` | `ShearletTransform` |
| `models/vision/depth_anything/model.py` | `StrongAugmentation` |
| `models/vision/image_restoration/pw_fnet/model.py` | `FFTLayer`, `IFFTLayer` |

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `_args.py` | `as_int_pair`, `as_sigma_pair`, `as_padding`, `as_positive_int`, `as_data_format`, `as_bool`, `as_number`, `as_pair`, `warn_inert_argument` | the one place that parses constructor arguments |
| `_padding.py` | `symmetric_same_pad` | mirror padding matching `"same"` widths |
| `gaussian_filter.py` | `GaussianFilter` (re-exports `symmetric_same_pad`) | kernel built from `utils.tensors.depthwise_gaussian_kernel` in float32 |
| `gaussian_pyramid.py` | `GaussianPyramid`, `gaussian_pyramid()` | one `GaussianFilter` per level, `average_pool` between levels |
| `laplacian_filter.py` | `LaplacianFilter`, `AdvancedLaplacianFilter`, `LaplacianPyramidLevel` | all three share one registration package string |
| `canny.py` | `Canny` | fixed Gaussian + Sobel kernels as non-trainable weights, `keras.ops` only |
| `clahe.py` | `CLAHE` | vectorized, batched, graph-safe, `keras.ops` only |
| `haar_wavelet_decomposition.py` | `HaarWaveletDecomposition`, `HaarWaveletReconstruction` | one N-D algorithm, rank 3/4/5 |
| `shearlet_transform.py` | `ShearletTransform` | filter bank fixed at build from static H, W; weights are float32, `autocast=False` |
| `fft_layers.py` | `FFTLayer`, `IFFTLayer`, `_cast_to_compute_dtype` | float32 island, float16 saturation, `norm` |
| `strong_augmentation.py` | `StrongAugmentation` | training-only brightness/contrast jitter + CutMix |

## Public interface

All layers take `**kwargs` for the `Layer` base class and serialize through `get_config()`. Every layer sets an `input_spec` in `build`.

`GaussianFilter(kernel_size=(5,5), strides=(1,1), sigma=-1, padding="same", data_format=None, trainable=False)`
- `padding`: `"valid"`, `"same"` or `"symmetric"` (lower-cased). `sigma <= 0` or `None` becomes `(1.0, 1.0)`; a bool, a non-finite value or a pair with a non-positive entry raises. `sigma` is a pixel std, converted for the util as `nsig = (k - 1) / (2 * sigma)` per axis.
- `symmetric_same_pad(inputs, kernel_size, strides, data_format="channels_last")` returns the mirror-padded tensor, or `None` (with a one-time warning) when padding cannot be computed. Callers must fall back to `"same"`. Both of its checks read static shapes.
- Raises `ValueError` at construction for a bad `kernel_size`, `strides`, `padding`, `data_format` or `sigma`; at build for an undefined channel dim.

`GaussianPyramid(levels=3, kernel_size=(5,5), sigma=-1, scale_factor=2, padding="same", data_format=None, trainable=False)` returns a `List` of `levels` tensors. `gaussian_pyramid(inputs, levels, kernel_size, sigma, scale_factor, padding, data_format, name)` is a functional wrapper that builds and calls the layer (it does not forward `trainable`). `scale_factor` must be a positive integer; a pyramid that would leave a level with no pixels raises in `build` and in `compute_output_shape`.

`LaplacianFilter(kernel_size=(5,5), strides=(1,1), sigma=1.0, scale_factor=1.0, kernel_initializer, kernel_regularizer)` output is `scale_factor * (blur - input)`, same shape as input. `kernel_size` entries must be positive odd integers. Inert: `strides`, `kernel_initializer`, `kernel_regularizer`. Channels-last only.

`AdvancedLaplacianFilter(method='dog'|'log'|'kernel', kernel_size, strides, sigma=1.0, scale_factor, ...)`. `'dog'` pins the blur to stride `(1,1)`. `'log'`/`'kernel'` use a depthwise conv with the `strides` and `"same"` output size. `'kernel'` is the 3x3 stencil `[[0,1,0],[1,-4,1],[0,1,0]]` only when `kernel_size == (3,3)`; at any other size it IS `'log'` and says so in a warning. `sigma` must be positive and has no fallback. `kernel_size` follows the same positive-odd rule as `LaplacianFilter`; `strides` is validated in both. Inert: `kernel_initializer`, `kernel_regularizer`, `strides` under `'dog'`, `sigma` under the 3x3 stencil. Channels-last only.

`LaplacianPyramidLevel(blur_kernel_size=(5,5), blur_sigma=-1, blur_trainable=False)`: `call` returns `(low, high)`; `split(x)` is the same; `merge(low, high)` returns `high + up(low)`. Blur is stride 2 with `"same"` padding, upsample is bilinear `UpSampling2D(2,2)`. `build` raises `ValueError` if a static H or W is odd. An EVEN `blur_kernel_size` is the phase-aligned choice (see invariants). Channels-last only; it refuses to construct under a global `channels_first`, because its upsampler goes through `keras.ops.image.resize`, which reads the global setting.

`Canny(sigma=0.8, threshold_min=50, threshold_max=80, tracking_connection=5, tracking_iterations=3, value_range=(0.0, 255.0))`: input `(B,H,W,1)`, output same shape, values 0/1 in the INPUT dtype. A non-floating input is cast to the compute dtype. Raises `ValueError` when `sigma < 0.8`, `threshold_min >= threshold_max`, either tracking arg is out of range, `tracking_connection` is even, or `value_range` is not `(min, max)` with `min < max`. Build requires rank 4 with a static channel count of 1.

`CLAHE(clip_limit=4.0, n_bins=256, tile_size=16, kernel_initializer=Constant(4.0), kernel_regularizer=None, kernel_constraint=None, value_range=(0.0, 255.0))`: input `(H,W,1)` or `(B,H,W,1)` on the declared scale; the spatial size may be unknown at build. `n_bins` must be an integer > 1 and `tile_size` a positive integer. The gradient with respect to the input is `None`: only `mapping_kernel` trains.

`HaarWaveletDecomposition(num_levels=3)`: input rank 3 `[B,L,C]`, 4 `[B,H,W,C]` or 5 `[B,D,H,W,C]`; other ranks raise `ValueError` in `build`. Returns `[approx] + details` ordered coarsest to finest. 1D detail entries are tensors; 2D entries are `(LH, HL, HH)`; 3D entries are `(LLH, LHL, LHH, HLL, HLH, HHL, HHH)`. The first letter is the filter along the first spatial axis, `L` the sum branch and `H` the difference branch. `num_levels < 1` raises.

`HaarWaveletReconstruction(num_levels=3)`: the inverse, taking the band list the decomposition returns. Exact on even axes; a truncated odd axis is not restored.

`ShearletTransform(scales=4, directions=8, alpha=0.5, high_freq=True)`: input `[B,H,W,C]` with static H, W. Output `[B,H,W,C*F]` with `F = 1 + scales * (2*(directions//2) + 1)` (37 at defaults); channel index is `c * F + f`. Inert: `alpha` (checked in `(0,1]`) and `high_freq`. `build` raises if the generated bank has a non-zero imaginary part, and warns with the number of duplicate filters.

`FFTLayer(norm='backward')`: `[B,H,W,C]` to `[B,H,W,2C]` as `concat(real, imag)`. `IFFTLayer(norm='backward')`: `[B,H,W,2C]` to `[B,H,W,C]` (real part of the inverse). `'ortho'` divides the forward transform by `sqrt(H*W)` and multiplies the inverse by it, making the pair an isometry. Build requires rank 4 and, for `IFFTLayer`, an even static channel count.

`StrongAugmentation(cutmix_prob=0.5, cutmix_ratio_range=(0.1,0.5), color_jitter_strength=0.2, input_value_range=(0.0,1.0), seed=None)`
- `call(inputs, training=None)` returns the augmented image only.
- `augment_with_mix(inputs, training=None)` returns `(x_aug, mix)`; `mix` is `None` when `training` is falsy, else `(mix_mask (H,W,1), perm_indices (B,))`. A symbolic `training` flag always returns the descriptor and gates the jitter and the mask by the 0/1 factor.
- `apply_mix_to_target(target, mix)` pastes the same box from the donor rows into a target sharing the batch and spatial axes; `mix=None` returns `target`. The paste is a selection, so a non-finite value never spreads and an integer target keeps its dtype.
- Raises `ValueError` for `cutmix_prob` outside `[0,1]`, negative jitter, bad ratio range, bad `input_value_range`.

## Data shapes

| Layer | Input | Output |
| --- | --- | --- |
| `GaussianFilter` | `[B,H,W,C]` (or channels-first) | `[B,H',W',C]`; `H' = ceil(H/stride)` for same/symmetric, `(H-k)//s+1` for valid |
| `GaussianPyramid` | `[B,H,W,C]` | list; level i is the input downsampled i times by `scale_factor` (floor) |
| `Canny` | `[B,H,W,1]` | `[B,H,W,1]` |
| `CLAHE` | `[H,W,1]` or `[B,H,W,1]` | same shape |
| `HaarWaveletDecomposition` | rank 3, 4 or 5 | `[approx] + details`, coarsest first |
| `FFTLayer` / `IFFTLayer` | `[B,H,W,C]` / `[B,H,W,2C]` | `[B,H,W,2C]` / `[B,H,W,C]` |
| `ShearletTransform` | `[B,H,W,C]` | `[B,H,W,C*F]` |

Weights: `GaussianFilter.kernel` (depthwise, variable dtype, weight name `gaussian_kernel`, trainable only when the layer is), `Canny.gaussian_kernel` and `Canny.sobel_kernel` (non-trainable), `ShearletTransform.filter_bank_real` / `filter_bank_imag` (non-trainable float32), `CLAHE.mapping_kernel` of shape `(n_bins,)` (trainable). `AdvancedLaplacianFilter.filter_kernel` is a NumPy array, not a weight.

## Invariants and constraints

**Dtype policy.**
1. Variables are created in the variable dtype with default autocast. An exception needs `autocast=False` and a comment (D-054). `GaussianFilter` follows this; `ShearletTransform` is the exception.
2. Spectral and histogram math runs in a float32 island (`FFTLayer`, `IFFTLayer`, `ShearletTransform`, `CLAHE`, Canny magnitude).
3. Outputs are cast to `self.compute_dtype`. `Canny` returns the INPUT dtype instead; that is its contract.
4. Casting a float32 result to float16 goes through `_cast_to_compute_dtype` (D-003) wherever the value is unbounded. `ShearletTransform` uses a plain cast, which is safe because the bank is a tight frame.

**Fixed kernels.** `GaussianFilter`, `Canny` and `ShearletTransform` store fixed kernels as non-trainable weights, which puts them in checkpoints; `AdvancedLaplacianFilter` keeps a NumPy array and converts it in `call` (D-008). Do not change existing layers: either direction changes checkpoint contents. **Rule for new layers: a fixed kernel is a NumPy constant converted in `call`; use a weight only when the kernel can be trainable.**

**Arguments.** `_args.py` is the single place that parses pairs, sigma, padding and scalars; every stored size and stride is a tuple of builtin ints and every bad value is a `ValueError` at construction of the shape `"{Layer}: {name} must be ..., got {value!r}"`.

**Inert arguments.** An inert argument with a non-default value logs one warning per argument name per process through `warn_inert_argument`, and its docstring line starts with `Inert:`. Inert today: `LaplacianFilter.strides` / `kernel_initializer` / `kernel_regularizer`; `AdvancedLaplacianFilter.kernel_initializer` / `kernel_regularizer` / `strides` under `'dog'` / `sigma` under the 3x3 stencil; `ShearletTransform.alpha` / `high_freq`.

**Vocabulary for new code** (existing names are not renamed; they are config keys and registry entries):

| Concept | Today | Convention for new code |
| --- | --- | --- |
| Number of resolution steps | `levels` (GaussianPyramid), `num_levels` (Haar), `scales` (Shearlet) | `num_levels` |
| Counts in general | `n_bins`, `num_levels`, `levels`, `directions`, `tracking_iterations` | `num_*` |
| Blur parameters | `kernel_size` / `sigma`, `blur_kernel_size` / `blur_sigma`, scalar-only `sigma` (Canny) | `kernel_size`, `sigma`; prefix only when a layer has two kernels |
| `scale_factor` | downsampling ratio (GaussianPyramid); output multiplier (Laplacian filters) | `downsample_factor` for the ratio, `gain` for the multiplier |
| Trainability | `trainable`, `blur_trainable` | `trainable` for the layer, `<part>_trainable` for a part |
| Image value range | `value_range` (Canny, CLAHE), `input_value_range` (StrongAugmentation) | `value_range` |
| Class suffix | `FFTLayer`, `IFFTLayer`; all others bare | no `Layer` suffix |
| Sigma default | `-1` sentinel (Gaussian, pyramid level), `1.0` (Laplacian), `0.8` (Canny) | an explicit number |

**Numerics.**
- Float32 islands. `fft2`/`ifft2` have no float16 kernel. `FFTLayer`, `IFFTLayer` and `ShearletTransform` cast to float32, transform, then cast back to `compute_dtype`. The shearlet filter-bank weights use `autocast=False` so mixed_float16 does not downcast them. Do not remove either.
- `_cast_to_compute_dtype` saturates to the float16 max with a straight-through gradient (`x + stop_gradient(clip(x) - x)`). A plain clip would zero the gradient past the limit.
- `Canny` computes gradient magnitude in float32 and deliberately does not clip it: clipping creates plateaus that non-maximum suppression keeps, giving multi-pixel-wide edges. Suppression compares the magnitude of neighbours along the gradient direction (`_directional_max` over the single-channel magnitude), not the per-bin responses.
- `Canny` thresholds act on the Sobel magnitude rescaled by `255 / (value_range[1] - value_range[0])`, so they stay on a 0-255 scale whatever the declared range.
- Border handling differs on purpose. `LaplacianFilter` and the `'dog'` branch of `AdvancedLaplacianFilter` use `padding="symmetric"` so a constant image gives a zero response. `LaplacianPyramidLevel` keeps `"same"` (zero padding) so `merge(split(x))` stays exact and for trained-checkpoint compatibility. Do not switch it.
- `LaplacianPyramidLevel` exactness holds because `high = x - up(low)` is defined as a difference. Any change to `up` must be applied in both `split` and `merge`. Its default `(5, 5)` blur is half a pixel out of phase with the bilinear upsampler; an even size is phase-aligned.
- `symmetric_same_pad` pad widths equal what `"same"` would use, smaller half first. It returns `None` for a stride above 1 on an unknown axis or a pad wider than its axis. Every caller must handle `None`.
- `CLAHE` bins each pixel once and uses that one index for both the histogram and the lookup; padding pixels go to an overflow bin so a partial edge tile counts only its own pixels.
- `HaarWaveletDecomposition` does not validate `num_levels` against the input length. The split truncates odd axes to even before each level, and the shape computation mirrors that with floor division.
- `ShearletTransform` filter bank: Meyer-window scale and direction windows, floor of `1e-3`, symmetrized under `w -> -w` so taking the real part loses nothing, then a tight-frame normalization. Frequency grid is `(arange(n) - n//2) / n`. The inverse FFT is computed as `conj(fft2(conj(z)))/N` using forward `fft2` only. At the defaults only scales 0 and 1 carry distinct filters.
- `StrongAugmentation`: the CutMix gate is symbolic, so the layer traces inside `model.fit`. One cut box and one probability draw are shared by the whole batch; the donor permutation is per row. Jitter factors are cast to `x.dtype` so a float16 batch is not promoted. Clipping uses `input_value_range` only.

**Data format.** Only `GaussianFilter` and `GaussianPyramid` take `data_format`. The Laplacian classes and `LaplacianPyramidLevel` are channels-last only and pin their sub-layers.

**Call signatures.** `call(inputs)` everywhere except `StrongAugmentation`, which reads `training`. Never accept `**kwargs` in `call`.

## Dependencies

- Internal: `dl_techniques.utils.keras_registration.register_dl_technique` (all files); `dl_techniques.utils.logger` (`logger`, `warn_once`; gaussian_filter, gaussian_pyramid, shearlet_transform, laplacian_filter, _padding); `dl_techniques.utils.tensors.depthwise_gaussian_kernel` (gaussian_filter) and `resolve_training_factor` (strong_augmentation).
- External: `keras` (3.x, ops-based; `keras.ops.fft2`, `ifft2`, `nn.depthwise_conv`, `max_pool`, `while_loop`, `pad(mode="symmetric")`, `bincount`, `take_along_axis`); `numpy` (kernel and filter-bank construction). No layer imports TensorFlow.
- Backends: the package is written against `keras.ops` alone, so it is backend-agnostic by construction, but only TensorFlow is installed here and only TensorFlow has been exercised. Do not claim another backend in a docstring or a README without running `tests/test_layers/test_signal_processing/` under it.

## Failure modes

- `ShearletTransform` with `None` height or width raises `ValueError` at build, and so does a spatial size that differs from the one it was built for (input_spec).
- `HaarWaveletDecomposition` with too many levels yields zero-length axes with no error from the layer; the failure appears downstream.
- `GaussianPyramid` raises when a level would have no pixels left, in `build` for a static shape and in `compute_output_shape` otherwise.
- `LaplacianPyramidLevel` raises for an odd static H or W at build, and refuses to construct under a global `channels_first`.
- `symmetric` padding that falls back to zero padding is silent apart from a one-time `warn_once` per reason. Zero padding darkens bright borders.
- Under a float16 policy FFT outputs beyond 65504 saturate (wrong values, finite). Use float32 for large maps, or `norm='ortho'`.
- `Canny` output is a hard threshold of the gradient field, so it passes no useful gradient back to its input, and its hysteresis reach is bounded by `tracking_iterations * (tracking_connection // 2)` pixels.
- `CLAHE` returns a half-brightness image if its `mapping_kernel` is initialized near zero (the previous `glorot_uniform` default); the default is now `Constant(4.0)`.

## Working here

- Follow the Keras 3 layer pattern: `__init__` (validate, store config), `build`, `call`, `compute_output_shape`, `get_config` including every constructor argument. Register with `@register_dl_technique("dl_techniques.layers.signal_processing.<module>")` where `<module>` is the file name. Use `import keras` and qualify (`keras.ops...`); no `from keras import ops`.
- Parse constructor arguments through `_args.py`, not by hand.
- Docstrings are Sphinx/reST (`:param:` / `:type:`) with a boxed `.. code-block:: text` architecture diagram. Match the file you edit.
- Use `logger` from `dl_techniques.utils.logger`, not `print`. A warning that must fire once per process goes through `warn_once`.
- A new blur-based layer should reuse `GaussianFilter` and `symmetric_same_pad` rather than rebuilding the kernel.
- Every new anchor comment carries a fully qualified plan id (`DECISION plan-.../D-xxx`).
- Tests are in `tests/test_layers/test_signal_processing/`, one file per module plus `test_the_signal_processing_audit_fixes.py` and `test_argument_contracts.py`. Run only these, plus the consumer tests for any layer you change (pw_fnet, coshnet, depth_anything, prism, downsample_and_skip):

```bash
.venv/bin/python -m pytest tests/test_layers/test_signal_processing/ -q
```

- Changing a registered class name or its package string changes the serialization key and breaks saved `.keras` files. Changing `LaplacianPyramidLevel` padding or `ShearletTransform` weight shapes breaks saved checkpoints.
- The files contain `DECISION plan-.../D-xxx` comments naming settled choices (float32 island, symmetric border, sigma conversion, NumPy kernel in `build`, input-range clip). Leave them in place and keep the behavior they describe.
