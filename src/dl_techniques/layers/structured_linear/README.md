# structured_linear

Keras 3 layers that replace a plain dense weight matrix with another parameterization: quantized, tensor-train, orthogonal, random-feature, spline-based, distance-scored, or spherical-code. Part of `dl_techniques.layers` (`src/dl_techniques/layers/structured_linear/`).

## What it is for

A dense layer computes `y = x @ W + b` with a full `W`. That is the default, but it is not always the right shape of computation. Sometimes you want fewer parameters (tensor train), a weight that is exactly orthogonal (butterfly), weights stored in about 1.6 bits (BitLinear), a kernel machine with a fixed random feature map (RFF), a convolution whose taps are learnable curves (KANvolution), or a classifier head that scores by distance to prototypes or by cosine to a fixed geometric frame (harmonic and crystal heads).

This package holds eleven such layers and one helper module of geometry code. They are independent of each other, apart from the crystal family sharing `crystal_frames.py`. There is no factory; `__init__.py` re-exports the eleven classes and the three frame builders, and every layer can still be imported from its own module.

## How it works

Each layer is a `keras.layers.Layer` registered with `register_dl_technique("dl_techniques.layers.structured_linear.<module>")`. Weights are created in `build()` from the last input dimension, which must be static.

```mermaid
flowchart LR
    subgraph hidden[Feature layers]
        BL[BitLinear]
        MPS[MPSLayer]
        OB[OrthoBlock]
        OBF[OrthogonalButterfly]
        RFF[RFFKernelLayer]
        KAN[KANvolution]
    end
    subgraph heads[Classifier heads]
        HD[HarmonicDense]
        HHH[HierarchicalHarmonicHead]
        CL[CrystalLayer]
        HCL[HierarchicalCrystalLayer]
        CMP[CrystalMultiHeadProjection]
    end
    CF[crystal_frames.py] --> CL
    CF --> HCL
    CF --> CMP
```

Short description of each layer:

- `BitLinear`: `y = matmul(round(x / gamma_x), round(W / gamma_w)) * gamma_x * gamma_w`, with a straight-through estimator through the round. The activation gradient is masked outside the representable range (`ste_clip_gradient`, default on); the weight gradient is not (`ste_clip_weight_gradient`, default off), because at the default `weight_scale_method="abs_mean"` the mask freezes every weight with `|w| > mean|W|` - measured 49.2% of the kernel with exactly zero gradient. Weights default to ternary `{-1, 0, 1}` (`weight_bits=1.58`); `weight_bits=1` is a separate binary `{-1, +1}` path; activations default to 8 bits. `gamma_x` is computed per token (feature axis) and never over the batch axis, so the output for one sample does not depend on batch size.
- `MPSLayer`: one `(local_dim, bond_dim, bond_dim)` core per input feature. Each feature is lifted to a local vector (`[cos(pi x / 2), sin(pi x / 2)]` by default) and contracted against its core's physical index, a boundary vector of ones is multiplied through the cores left to right and renormalized at every step, and the result is projected to `output_dim`. Parameters grow as `input_dim * local_dim * bond_dim^2`.
- `OrthoBlock`: `Dense` with a soft orthonormality penalty on the kernel, then `MeanCenteredRMSNorm`, then a learnable per-feature gate in `[0, 1]`, then the activation (last).
- `OrthogonalButterfly`: `log2(d)` stages of `d/2` disjoint 2x2 rotations (FFT butterfly pattern). Exactly orthogonal for any angles, exactly invertible, log-det-Jacobian exactly zero. `d` must be a power of two.
- `RFFKernelLayer`: `phi(x) = sqrt(2/D) * cos(x @ omega + b)` with frozen random `omega` and `b`, followed by a trainable `Dense`.
- `KANvolution`: a 2D convolution where each kernel tap applies `w_spline * B(x) + w_silu * SiLU(x)`, with `B` a linear B-spline over a fixed grid on `[-1, 1]` and `x` squashed by `tanh`. `grid_size` counts intervals, so the grid and the coefficient axis both hold `grid_size + 1` entries.
- `HarmonicDense`: scores each class by Euclidean distance to a learned prototype, `logit_i = -n * log ||x - w_i||`. No bias. The default `output_mode="logits"` is what a `from_logits=True` loss wants; `"log_probs"` normalizes it, `"probs"` exponentiates it for inference.
- `HierarchicalHarmonicHead`: the same scoring factored over a fixed balanced tree with a learned class-to-leaf assignment, for large vocabularies. The default `output_mode="log_probs"` returns normalized log-probabilities and pairs with `from_logits=True`.
- `CrystalLayer`: cosine logits against a frame of unit vectors packed from rotated simplexes.
- `HierarchicalCrystalLayer`: two-tier version (macro centroids, leaf bundles around each).
- `CrystalMultiHeadProjection`: splits features into heads, reads each head through its own rotated simplex, then projects back with a `Dense`.

## Files

- `bitlinear_layer.py` - `BitLinear`, quantization-aware dense layer.
- `mps_layer.py` - `MPSLayer`, matrix-product-state (tensor-train) chain.
- `orthoblock.py` - `OrthoBlock`, orthonormally regularized, normalized, gated dense block.
- `orthogonal_butterfly.py` - `OrthogonalButterfly` and the module-level `_butterfly_apply` rotation routine.
- `random_fourier_features.py` - `RFFKernelLayer`, random Fourier feature map plus trainable projection.
- `kanvolution.py` - `KANvolution`, convolution with per-tap learnable spline activation.
- `harmonic_dense.py` - `HarmonicDense`, distance-scored classifier head.
- `hierarchical_harmonic.py` - `HierarchicalHarmonicHead`, tree-factored harmonic head, plus `_balanced_branching` and `_greedy_capacity_assignment` helpers.
- `crystal_frames.py` - pure NumPy geometry: `hyperspherical_simplex`, `haar_orthogonal`, `crystal_frame`.
- `crystal_layer.py` - `CrystalLayer`, cosine logits against a packed frame.
- `hierarchical_crystal_layer.py` - `HierarchicalCrystalLayer`, macro/micro two-tier crystal classifier.
- `crystal_multihead_projection.py` - `CrystalMultiHeadProjection`, per-head simplex prisms plus output projection.
- `__init__.py` - re-exports the eleven classes and the three `crystal_frames` builders.

## How to use it

Import from the package, or from the defining module.

```python
import keras
from dl_techniques.layers.structured_linear.bitlinear_layer import BitLinear
from dl_techniques.layers.structured_linear.harmonic_dense import HarmonicDense
from dl_techniques.layers.structured_linear.crystal_layer import CrystalLayer

inputs = keras.Input(shape=(64,))
x = BitLinear(units=128, activation="gelu", use_bias=True)(inputs)
logits = CrystalLayer(num_classes=10, scale=10.0, seed=0)(x)
model = keras.Model(inputs, logits)
```

Distance-scored head for many classes, training on the default log-probabilities:

```python
from dl_techniques.layers.structured_linear.hierarchical_harmonic import HierarchicalHarmonicHead

head = HierarchicalHarmonicHead(num_classes=10000, branching=(100, 100))
# output_mode defaults to "log_probs": pair it with
# SparseCategoricalCrossentropy(from_logits=True).
# between epochs, outside the graph:
head.reassign()          # re-estimates class-to-slot assignment, returns {"moved": int, "permutation": np.ndarray}
```

Exactly invertible rotation:

```python
from dl_techniques.layers.structured_linear.orthogonal_butterfly import OrthogonalButterfly

layer = OrthogonalButterfly(num_blocks=2, angle_initializer="glorot_uniform")
y = layer(x)             # x has a power-of-two last dimension
x_back = layer.inverse(y)
```

Tests: `tests/test_layers/test_structured_linear/` (for example `python -m pytest tests/test_layers/test_structured_linear/test_bitlinear_layer.py`).

## Things to know

- Every constructor validates its numeric arguments through one contract: a `bool` is refused, any integer or real number (including a NumPy scalar) is accepted and stored as a builtin so `get_config` stays JSON-safe, NaN and infinity are refused, and the error names the layer and the argument. `MPSLayer(2.5)` and `OrthogonalButterfly(num_blocks=True)` used to be accepted, and `OrthogonalButterfly(num_blocks=np.int64(2))` used to be refused.
- `use_bias` defaults differ. `False`: `BitLinear`, `OrthoBlock`, `OrthogonalButterfly`. `True`: `MPSLayer`, `RFFKernelLayer`, `KANvolution`, and the output projection of `CrystalMultiHeadProjection`. `HarmonicDense`, `HierarchicalHarmonicHead`, `CrystalLayer` and `HierarchicalCrystalLayer` have no bias at all.
- `BitLinear(units=...)` has no bias unless you pass `use_bias=True`. This differs from `keras.layers.Dense`.
- `BitLinear` bit widths accept any real number: `1` is binary, anything below 3 is ternary, and a width at or above 3 must be integral (a fractional one used to truncate silently). A width read from a NumPy array or a config, such as `np.float32(8)`, is accepted.
- `seed` means different things per layer. For `BitLinear` it only seeds stochastic rounding. For `RFFKernelLayer` it seeds only the frozen `omega` and `b`, not the output `Dense`. For the crystal layers it seeds only the geometric frames. For `OrthogonalButterfly` it only changes a string initializer that accepts a seed, so with the default `"zeros"` it has no effect. For `KANvolution`, `MPSLayer`, `HarmonicDense`, `HierarchicalHarmonicHead` and `OrthoBlock` it seeds the kernel initializer when that is given as a string or a dict (`OrthoBlock` also seeds its default `OrthogonalHypersphereInitializer`).
- `MPSLayer`, `KANvolution` and `HierarchicalHarmonicHead` give each kernel-fed weight its own initializer. A single seedless initializer instance would replay the same random numbers at every site and tie the weights together, and a single SEEDED instance does the same by contract -- so with `seed=<int>` and a string initializer each site gets its own seed derived from that one. The sites stay independent and two constructions agree. Passing a seeded initializer INSTANCE still replays across sites: that is the caller's stated intent and it is not overridden.
- Both harmonic heads run their distance math, the `log` and the normalization in float32 and cast only the output back, so they stay finite under `mixed_float16`. The exponent is a non-trainable variable, so `set_n_per_level` reaches a traced `fit` and survives a save; `HarmonicDense` exposes the same hook. The expanded distance form still cancels near a prototype, so put a normalization layer in front of a head scoring unnormalized features.
- `MPSLayer.call` loops over `input_dim` in Python, so the traced graph grows with the input width. The per-step renormalization is what keeps a long chain from underflowing to exactly zero; the cores are identity matrices plus the initializer's draw, so the chain starts near a product of feature maps. `local_dim` must be 1 or 2.
- `KANvolution` draws `w_spline` and `w_silu` in Keras' `(kh, kw, C, F)` layout and transposes them into storage, so a fan-based initializer sees the true fans; `control_points` has its own `control_points_initializer` (default `'random_normal'`). `padding='same'` feeds zeros through the spline, and `B(tanh(0))` is not zero, so each padded border tap contributes a learned constant.
- `KANvolution` needs 4D channels-last input. Its basis tensor is `(batch, out_h, out_w, kh*kw*channels, grid_size + 1)`, so memory grows with `grid_size`. Using `strides > 1` together with `dilation_rate > 1` raises `ValueError` at construction.
- `OrthogonalButterfly` raises `ValueError` if the last dimension is not a power of two. It does not pad.
- `OrthoBlock` with a `relu` or `relu6` activation can permanently close a gate, because the derivative at zero is zero. The constructor logs a warning in that case. `scale_initial_value` defaults to 0.8, not 0.5.
- `HierarchicalHarmonicHead` returns normalized log-probabilities by default (`output_mode="log_probs"`, with `"logits"` as an alias), and they are meant for a `from_logits=True` loss: normalizing log-probabilities that already sum to 1 is the identity. `output_mode="probs"` is for inference and inspection; feeding it to a `from_logits=False` loss clips at `1e-7` and the gradient vanishes on a confidently wrong sample. `reassign()` runs eagerly in NumPy and must be called between epochs or from a callback, never inside the graph. It permutes the columns of `members` but not the optimizer's slot variables for that weight, so each class inherits another class's momentum until you permute or reset those slots yourself; the returned `permutation` is what you need to do it. Its exact forward is not faster than a flat head at 10,000 classes; the benefit is the learned taxonomy and the `beam_call` retrieval path.
- Crystal frames: a frame wider than `input_dim + 1` is a packed spherical code. All columns are distinct (except at `input_dim=1`), but minimum angular separation shrinks with width, and antipodal pairs (`cos` near -1) are not penalized by the packing search. Measured: `dimensions=2, width=64, seed=0` holds a pair at `cos = -1.0000`.
- `HierarchicalCrystalLayer` returns two different models. The default output is leaf logits, which a loss turns into a flat softmax over every leaf; `return_hierarchy=True` also returns `joint_probabilities = P(macro) * P(micro | macro)`, a hierarchical distribution. Measured, the two argmaxes disagree on 7.0% of samples. Train and predict with one of them, and note that the dict carries no log-joint.
- `HierarchicalCrystalLayer(cluster_spread=0)` is legal but makes every leaf in a group identical to its centroid, so within-group logits are equal. `cluster_spread=1` can produce an all-zero leaf column. Use a strictly positive spread other than 1 if leaves must discriminate.
- Every layer declares an `input_spec` in `build`, so a call with another input width raises the same `ValueError` from Keras for all eleven.
- Crystal frames are computed inside weight initializers, not assigned after `add_weight`, because a `StatelessScope` build discards out-of-initializer assignments. `KANvolution`'s `grid` and `RFFKernelLayer`'s `omega`/`b` use the same pattern.
- All eleven layers read their input shape through `dl_techniques.utils.tensors.canonical_binary_input_shape`, in `build` as well as in `compute_output_shape`, which tolerates a list-wrapped single shape such as `[[None, 8]]`. `KANvolution` still requires the shape to have four elements.
- References: Wang et al. 2024 (BitNet); Stoudenmire and Schwab 2016, Novikov et al. 2015 (tensor trains); Rahimi and Recht 2007 (random features); Liu et al. 2024 and Bodner et al. 2024 (KAN, convolutional KAN); Baek et al. 2025 (harmonic loss); Papyan, Han and Donoho 2020 (neural collapse); Strohmer and Heath 2003 (Grassmannian frames).
