# ConvUNext

A U-Net encoder/decoder built out of ConvNeXt (V1 or V2) blocks, exposed as **one
functional builder**:

```python
create_convunext(input_shape, use_bias=True, ...)  -> keras.Model
```

`use_bias=True` is the ordinary, bias-carrying network. `use_bias=False` is the
**bias-free** network used for image restoration, where the absence of any additive
term makes the model degree-1 homogeneous (`f(a*x) = a*f(x)`) and therefore
scale-invariant across noise levels. Both arms are the same graph.

The bias-free arm is reached through thin wrappers in
`models/vision/bias_free_denoisers/bfconvunext.py`, which also carries the Keras
registrar (see [§8](#8-relationship-to-bfconvunext)). There is no subclassed
`ConvUNextModel`; this functional builder is the only implementation.

---

## Contents

1. [Quick start](#1-quick-start)
2. [Architecture](#2-architecture)
3. [`use_bias` and the two documented asymmetries](#3-use_bias-and-the-two-documented-asymmetries)
4. [The bias-free guardrails](#4-the-bias-free-guardrails)
5. [`block_normalization` — the default rule](#5-block_normalization--the-default-rule)
6. [Knobs absorbed from the deleted subclass](#6-knobs-absorbed-from-the-deleted-subclass)
7. [Deep supervision, bottleneck exposure, serialization](#7-deep-supervision-bottleneck-exposure-serialization)
8. [Relationship to `bfconvunext`](#8-relationship-to-bfconvunext)
9. [Package surface](#9-package-surface)
10. [Training](#10-training)
11. [Tests](#11-tests)

---

## 1. Quick start

```python
from dl_techniques.models.vision.convunext import create_convunext

model = create_convunext(input_shape=(64, 64, 3), depth=3, initial_filters=16)
print(model.name, model.output_shape, model.count_params())
# convunext (None, 64, 64, 3) 510307
```

Named variants (`tiny`, `small`, `base`, `large`, `xlarge`) fill in
`depth` / `initial_filters` / `blocks_per_level` / `convnext_version` /
`drop_path_rate`:

```python
from dl_techniques.models.vision.convunext import create_convunext_variant, CONVUNEXT_CONFIGS

print(sorted(CONVUNEXT_CONFIGS))
# ['base', 'large', 'small', 'tiny', 'xlarge']
tiny = create_convunext_variant('tiny', input_shape=(64, 64, 1))
print(tiny.count_params())
# 1939521
```

`CONVUNEXT_CONFIGS` is the **single** variant dict for both arms; the bias-free
wrappers in `bfconvunext` reuse it rather than carrying their own copy.

Default output channel count is the INPUT channel count — the
denoiser/autoencoder contract. Override it with `output_channels`
([§6](#6-knobs-absorbed-from-the-deleted-subclass)).

## 2. Architecture

```
input
  |
  stem                    ConvStem       (Conv2D k=7 -> <stem_normalization> -> activation)
  |                       or a trainable Gabor-initialized Conv2D + 1x1 projection (use_gabor_stem)
  |
  encoder level i         blocks_per_level x ConvNeXt block   -> skip_i
  |                       DownsampleAndSkip                   (max / average / strided_conv,
  |                                                            or a Laplacian pyramid split)
  bottleneck              channel adjust
  |                       [bottleneck_attention_blocks x residual SpatialLinearAttention]
  |                       blocks_per_level x ConvNeXt block, drop-path RAMP
  |
  decoder level i         UpSampling2D -> concat(skip_i) -> channel adjust
  |                       blocks_per_level x ConvNeXt block
  |                       [supervision head -> supervision output]   (enable_deep_supervision)
  |
  final_output            Conv2D(output_channels, 1) -> final_activation     (include_top=True)
  or decoder_features     zero-parameter linear tap                          (include_top=False)
```

Channels at encoder level `i` are `int(round(initial_filters * filter_multiplier ** i))`.
The encoder junction is one serializable layer,
`dl_techniques.layers.downsample_and_skip.DownsampleAndSkip`, shared with `bfunet`; it
returns `(skip, downsampled)` and owns the `max` / `average` / `strided_conv` /
Laplacian dispatch in one place.

Optional structure, all off by default and all contributing zero layers when off:
`use_gabor_stem`, `use_laplacian_pyramid` (+ `high_freq_blocks`),
`bottleneck_attention_blocks`, `zero_pad_channels`, `extra_zero_output_channels`,
`final_projection_groups`, `expose_bottleneck`, `enable_deep_supervision`.
Each parameter is documented in full on `create_convunext`'s docstring — that
docstring, not this file, is the reference.

## 3. `use_bias` and the two documented asymmetries

```python
bf = create_convunext(input_shape=(64, 64, 1), use_bias=False, depth=3, initial_filters=16)
on = create_convunext(input_shape=(64, 64, 1), use_bias=True,  depth=3, initial_filters=16)
print('bias adds', on.count_params() - bf.count_params(), 'parameters')
# bias adds 8113 parameters
```

`use_bias` is threaded into the stem conv, every channel-adjust conv, every ConvNeXt
block, every deep-supervision head, the final projection, and the `strided_conv`
junction. It also decides the V2 line's other additive weight: a `ConvNextV2Block`
built with `use_bias=False` builds its `GlobalResponseNormalization` without `beta`
(the block reads its own `use_bias`; there is no separate switch), and so does the
`'global_response_norm'` stem, so a V2 bias-free model holds no additive parameter in
its blocks or its GRN stem (D-039 of plan 98b866fb; 2,832 of the 8,113 parameters (the old difference was 5,281)
above are those betas). A bias-free V2 archive written before that change holds the
betas and is refused at load by layer name; nothing restores them. **Two sites are
deliberately NOT threaded**, and `use_bias=False` therefore still does not mean
"provably, strictly bias-free":

| Site | Behaviour | Why |
|---|---|---|
| `SpatialLinearAttention`'s internal attention | hardcoded `use_bias=False` | No knob is exposed there by design. It is bias-free on BOTH arms. |
| The Gabor warm-start stem | hardcoded `use_bias=False` (`trainable=True`) | The bias-free arm needs `D(a*x) == a*D(x)`, and that comes from the absence of bias, not from the stem's form. A bias there would break it for every caller, so no knob is offered. `trainable=True` is likewise not threaded: a Gabor-initialized-then-refined stem is the intended default. Callers who want it frozen flip `trainable` on the built, not-yet-compiled model — `train.bfunet.common.freeze_gabor_stem_if_requested`, exposed by the bfunet U-Net trainers as `--freeze-gabor-stem`. That freezes this cross-channel `Conv2D`; it does not restore the older depthwise per-channel bank. |

A third asymmetry is about activations rather than bias: `block_activation`,
`stem_activation` and `supervision_activation` all default to `'gelu'`, which is NOT
positively homogeneous, and they are **deliberately exempt** from the guardrails below.
Guarding them would make the shipped default configuration raise. Consequence, stated
plainly: **passing the guardrails is not a homogeneity certificate.**

## 4. The bias-free guardrails

Under `use_bias=False` only, `create_convunext` validates three arguments against an
**allowlist** of positively homogeneous activations (an allowlist, not a denylist: a
denylist silently admits every activation nobody thought of).

```python
from dl_techniques.models.vision.convunext import model as convunext_model
print(sorted(a for a in convunext_model.POSITIVELY_HOMOGENEOUS_ACTIVATIONS if a))
# ['leaky_relu', 'linear', 'relu']       (plus None)

for kw in ({'final_activation': 'sigmoid'}, {'supervision_norm_center': True}):
    try:
        create_convunext(input_shape=(32, 32, 1), use_bias=False, depth=2,
                         initial_filters=8, **kw)
    except ValueError as e:
        print(type(e).__name__, str(e).split('.')[0])
# ValueError final_activation='sigmoid' is not positively homogeneous, and use_bias=False requires it to be
# ValueError supervision_norm_center=True is incompatible with use_bias=False: the deep-supervision head LayerNorm's `center` adds a trainable additive offset (beta), which is a bias by another name
```

| Argument | Under `use_bias=False` |
|---|---|
| `final_activation` | must be in the allowlist, else `ValueError` |
| `gabor_activation` | must be in the allowlist **only when `use_gabor_stem=True`** — otherwise it reaches no layer and raising would be a false positive |
| `supervision_norm_center=True` | `ValueError`, **even when `enable_deep_supervision=False`** (the guard's predicate is a pure function of its arguments; the caller declared a contradictory intent) |
| `block_normalization='layernorm'` | `logger.warning`, **never** a raise — see [§5](#5-block_normalization--the-default-rule) |
| a CALLABLE activation | warns; a callable's homogeneity is not statically checkable |
| `downsample_pool_type='max'` | **not guarded**: max pooling is non-linear but IS positively homogeneous |

All of it is inert on the bias-carrying arm:

```python
create_convunext(input_shape=(32, 32, 1), use_bias=True, depth=2, initial_filters=8,
                 final_activation='sigmoid', supervision_norm_center=True)
# builds; all three guards inert

create_convunext(input_shape=(32, 32, 1), use_bias=False, depth=2, initial_filters=8,
                 use_gabor_stem=False, gabor_activation='gelu')
# builds; the gabor guard is SCOPED to use_gabor_stem=True
```

`POSITIVELY_HOMOGENEOUS_ACTIVATIONS` is the single owner of this rule.
`src/train/bfunet/common.py` DERIVES its `GABOR_ACTIVATIONS` argparse choices from it
rather than re-spelling the set.

## 5. `block_normalization` — the default rule

Read this one carefully; the asymmetry is real and it surprises people.

| Entry point | `block_normalization` |
|---|---|
| `convunext.create_convunext(...)` | `'layernorm'` (the builder default, on BOTH arms) |
| `convunext.create_convunext_variant(...)` (bias-ON) | `'layernorm'` |
| `bfconvunext.create_convunext_denoiser(...)` | `'layernorm'` |
| **`bfconvunext.create_convunext_variant(...)`** | **`'batchnorm'`** |

Only the last one flips, and it flips by `kwargs.setdefault(...)` inside
`bfconvunext.create_convunext_variant`, so a caller-supplied value always wins. The
key is deliberately absent from the shared `CONVUNEXT_CONFIGS`: putting it there
would flip the bias-carrying variants too.

Why it matters: `'layernorm'` is per-input `LayerNormalization`, which is scale
INVARIANT (degree 0), not degree-1 homogeneous. `'batchnorm'` is the variance-only
`BiasFreeBatchNorm`, which at `training=False` divides by a frozen constant and so
restores `f(a*x) = a*f(x)`. The named bias-free variants therefore get the
homogeneous choice; the bare bias-free builder keeps the historical default, which a
byte-identity test pins.

## 6. Knobs absorbed from the deleted subclass

**`downsample_pool_type`** gains a third value:

```python
for pt in ('max', 'average', 'strided_conv'):
    m = create_convunext(input_shape=(32, 32, 1), depth=2, initial_filters=8,
                         downsample_pool_type=pt)
    j = m.get_layer('encoder_downsample_0')
    print(f"{pt:13s} {type(j).__name__:18s} trainable weights at junction: {len(j.trainable_weights)}")
# max           DownsampleAndSkip  trainable weights at junction: 0
# average       DownsampleAndSkip  trainable weights at junction: 0
# strided_conv  DownsampleAndSkip  trainable weights at junction: 2
```

`'strided_conv'` is a learned `Conv2D(kernel_size=2, strides=2)` that threads
`use_bias`. It is **channel-preserving** (unlike the deleted subclass's fused
downsample-and-widen), and its skip is the RAW INPUT, exactly like the pooling
branches — both callers already widen channels in a separate, separately-named step
that a channel-changing junction would silently duplicate. With `use_bias=False` a
strided conv is linear and homogeneous, so it is legal on the bias-free arm and is
deliberately not guarded.

**`stem_normalization`** routes the stem's normalization through the norms factory:

```python
for sn in ('global_response_norm', 'layer_norm'):
    m = create_convunext(input_shape=(32, 32, 1), depth=2, initial_filters=8,
                         stem_normalization=sn)
    print(sn, '->', type(m.get_layer('encoder_level_0_stem').norm1).__name__)
# global_response_norm -> GlobalResponseNormalization
# layer_norm -> LayerNormalization
```

The default `'global_response_norm'` is the ConvNeXt-V2 / bias-free choice;
`'layer_norm'` reproduces the standard ConvNeXt stem the deleted subclass built. Only
used when `use_gabor_stem=False`.

**`output_channels`** defaults to `input_shape[-1]`; set it for a non-reconstruction
head. It also drives every deep-supervision output and the `extra_zero_output_channels`
tail:

```python
seg = create_convunext(input_shape=(32, 32, 3), depth=2, initial_filters=8,
                       output_channels=1)
print(seg.output_shape)
# (None, 32, 32, 1)
```

**`include_top` — and its DOCUMENTED DIVERGENCE.**

```python
head = create_convunext(input_shape=(32, 32, 3), depth=2, initial_filters=8)
back = create_convunext(input_shape=(32, 32, 3), depth=2, initial_filters=8,
                        include_top=False)
print('with top :', head.output_shape, len(head.weights), 'weights')
print('headless :', back.output_shape, len(back.weights), 'weights')
print('tap      :', back.get_layer('decoder_features').name)
# with top : (None, 32, 32, 3) 124 weights
# headless : (None, 32, 32, 8) 122 weights
# tap      : decoder_features

back.get_layer('final_output')
# ValueError: No such layer: final_output. ...
```

`include_top=False` does **not** preserve weight compatibility with `include_top=True`.
`keras.Model(inputs, outputs)` prunes every layer not on a path to an output, so a
constructed-but-unapplied projection would own no weights and would not be reachable
through `get_layer`; a functional graph cannot carry the head across the two settings.
`include_top=False` therefore yields a strictly smaller
weight list, its primary output is the full-resolution decoder feature map
(`initial_filters` channels), and `set_weights` between the two settings raises.
`include_top=False` combined with `final_projection_groups != 1` raises rather than
silently ignoring the argument.

## 7. Deep supervision, bottleneck exposure, serialization

`enable_deep_supervision=True` returns `[final_output, supervision...]`;
`expose_bottleneck=True` appends a TRAILING `bottleneck` output. Convert a
deep-supervision training model to its single-output inference form with the shared
utility (from `dl_techniques.utils.deep_supervision`):

```python
from dl_techniques.utils.deep_supervision import create_inference_model_from_training_model

train_m = create_convunext(input_shape=(32, 32, 1), depth=3, initial_filters=8,
                           enable_deep_supervision=True)
print('training outputs :', len(train_m.outputs))
inf_m = create_inference_model_from_training_model(train_m)
print('inference outputs:', len(inf_m.outputs), inf_m.output_shape)
# training outputs : 3
# inference outputs: 1 (None, 32, 32, 1)
```

This is `dl_techniques.utils.deep_supervision.create_inference_model_from_training_model`
— the ONE implementation. The subclass's bespoke copy is gone.

Full `.keras` round trip:

```python
import os, tempfile, numpy as np, keras

m = create_convunext(input_shape=(32, 32, 1), depth=2, initial_filters=8)
x = np.random.rand(1, 32, 32, 1).astype('float32')
y0 = m(x, training=False)
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, 'convunext.keras')
    m.save(p)
    r = keras.models.load_model(p)
print('max abs delta:', float(np.max(np.abs(np.array(y0) - np.array(r(x, training=False))))))
# max abs delta: 0.0
```

Assert `training=False` explicitly on both sides. `training=None` is not inference and
produces round-trip deltas that look like reinitialized weights.

## 8. Relationship to `bfconvunext`

`src/dl_techniques/models/vision/bias_free_denoisers/bfconvunext.py` does exactly two jobs:

1. **Thin `use_bias=False` wrappers.** `create_convunext_denoiser(input_shape, *,
   block_normalization=None, **kwargs)` is a pure delegator: it forwards every other
   keyword here VERBATIM, with `use_bias=False` and
   `stem_normalization='global_response_norm'` pinned as explicit arguments of the call.
   `create_convunext_variant(...)` keeps its historical signature, adds
   `kwargs.setdefault('block_normalization', 'batchnorm')`
   ([§5](#5-block_normalization--the-default-rule)) and defaults
   `enable_deep_supervision=True`. Neither wrapper enumerates a parameter, so nothing can
   be silently dropped and nothing can drift out of step: `create_convunext` declares no
   `**kwargs`, so an unknown forwarded keyword raises `TypeError` at the call, and a
   parameter added here is reachable through the bias-free arm the same day. Do not
   re-enumerate the parameters in either wrapper's signature.
2. **The Keras registrar.** Importing it registers `ConvStem`, `ConvNextV1Block`,
   `GlobalResponseNormalization`, `MatchChannels`, `GaborFiltersInitializer` and
   `SpatialLinearAttention` so `keras.models.load_model` resolves them.
   `applications/bias_free_denoiser/denoiser_prior.py` and the two bfunet eval tools
   import it for that reason alone.

The two builders produce the same network:

```python
from dl_techniques.models.vision.bias_free_denoisers.bfconvunext import create_convunext_denoiser

bf  = create_convunext(input_shape=(64, 64, 1), use_bias=False, depth=3, initial_filters=16)
bf2 = create_convunext_denoiser(input_shape=(64, 64, 1), depth=3, initial_filters=16)
print(bf.count_params(), bf2.count_params(), bf.count_params() == bf2.count_params())
# 503424 503424 True
```

The level-0 stem is a plain `ConvStem` (`layers/conv_blocks/stem.py`), registered there under
`dl_techniques.layers.conv_blocks.stem>ConvStem`. There is no ConvUNext stem class: until 2026-10-30 a
`ConvUNextStem` wrapper layer (key `dl_techniques.models.convunext.model>ConvUNextStem`) held one
`ConvStem` and forwarded to it, and `create_convunext` now builds the `ConvStem` itself, named
`encoder_level_0_stem` (see the archive break below).

`SpatialLinearAttention` in the same file is
`dl_techniques.models.convunext.model>SpatialLinearAttention`, the one layer class this file defines.

**Stem arguments.** `ConvStem`'s own defaults (kernel 3, `glorot_uniform`, `batch_norm`, `relu`) are not the
builder's (kernel 7, `orthogonal`, `global_response_norm`, `gelu`), so the call site states every argument:
`stem_kernel_size`, `use_bias`, `stem_normalization`, `kernel_initializer`, `kernel_regularizer`, `strides=1`,
`padding='same'`, `num_convs=1`, `use_pooling=False`, and `stem_activation` after `deserialize_activation` and
`substitute_exact` (D-277: the exact gelu / leaky_relu are bit-identical to stock at float32, and `ConvStem`
resolves a string as written). The activation sits in the stem as `stem.act1`; a `Layer` instance is stored
by its config inside the `ConvStem` and rebuilt there, so it must be unbuilt and its class locatable by name.
The stem has no `dtype` of its own: it reads the policy in force when the graph is built.

**Initializer arguments of `create_convunext`.** `kernel_initializer` (the stem, the channel adjusts,
the strided downsamplers, the projections and the supervision heads) and `depthwise_initializer` (the
depthwise kernel of every ConvNeXt block; `None` keeps the block's own `TruncatedNormal(stddev=0.02)`) take
a name, a serialized config or an `Initializer` instance. The builder serializes an instance once
(`initializer_spec`) and every layer resolves its own initializer from that spec, so no two kernels start
from one random sample. Before this fix the caller's object went to every site unchanged and a seedless
instance replayed one draw: 21 of 1225 kernel pairs of the tiny model for `kernel_initializer=HeNormal()`
and 91 of 1225 for `depthwise_initializer=HeNormal()`, which is what the bfunet trainer's
`--depthwise-initializer orthonormal` hands in (`Orthogonal(gain=1.0)`: 91 of 1225 as well). Now the replay
oracle finds 0 pairs for both arguments in the plain, bias-free, Gabor-stem, deep-supervision and
strided-downsample builds (`tests/test_models/test_the_vision_classifiers_share_one_runtime_contract.py`,
rows `convunext*`). The default (a string) path draws exactly what it drew before: the seeded weights of
eight string-default builds (the tiny variant with V2 and V1 blocks, the bias-free arm with layer norm and with
batch norm, the Gabor stem, deep supervision, strided downsamplers, and named `he_normal` initializers for both
arguments), and of the `BFUNet` and `BFCNN` denoisers, equal the `be92a74eb` build tensor for tensor, outputs
included (`scratch_iter2/step16_1/pseed_convunext.txt`). A value that is not a name, a dict or an
`Initializer` (a bare function, a number) raises `TypeError` naming the type. An archive written by
`be92a74eb`, with initializer instances or without, loads by `load_model` and `load_weights` with equal
outputs at `atol=0` (`scratch_iter2/step16_1/archive_convunext_summary.txt`); the layer configs inside an
archive are not read by the builder, so this change touches no archive.

**Archive break (2026-10-28).** The stem used to be built lazily in `build()` as `self._conv_stem`; it is
`self.stem`, a `ConvStem` created in `__init__`. Measured by saving the tiny variant
(`create_convunext_variant("tiny", (32, 32, 3))`, 172 weights) in a separate process from the old
revision and restoring it with the current code (`git archive`, `python -I`):

- From `be92a74eb` (the stem already `self.stem`): `keras.models.load_model` and `model.load_weights`
  both restore it, with the same `w.path` strings (172 of 172 equal by path) and outputs equal at
  `atol=0` for `training=False` and `training=True`. Nothing moves in this step's weights.
- From `20b48aba6^` (the lazy `_conv_stem`; stem weights at `encoder_level_0_stem/stem_conv/*` and
  `encoder_level_0_stem/stem_norm/*`): neither method restores anything (`Layer 'stem_conv1' expected 2
  variables, but received 0 variables during loading`). The weights transplant by `w.path` with two
  renames, `encoder_level_0_stem/stem_conv/*` to `encoder_level_0_stem/stem/stem_conv1/*` and
  `encoder_level_0_stem/stem_norm/*` to `encoder_level_0_stem/stem/stem_norm1/*`: all 172 tensors are
  assigned and the output is equal at `atol=0`.
- Transcripts: `plans/plan-2026-10-26T125959-7af851e5/scratch_iter2/step15/archive_convunext_values.txt`
  and `scratch_iter2/archive/transcripts.txt`.

**Archive break (2026-10-30).** `ConvUNextStem` is deleted: `create_convunext` builds the level-0 stem as a
`ConvStem` named `encoder_level_0_stem` directly. No loader, alias or shim was added. The registry keys
`dl_techniques.models.convunext.model>ConvUNextStem` and `Custom>ConvUNextStem` no longer exist, and the stem's
weights moved down one level. Measured by saving the tiny variant (`create_convunext_variant("tiny", (32, 32, 3))`:
172 weights, and 128 through the bias-free `bfconvunext.create_convunext_variant`) with the revision before the
change (`6464c6219`, in a throwaway `git worktree`) and restoring it with the current code:

| | before | after |
|---|---|---|
| level-0 stem layer | `ConvUNextStem` holding a `ConvStem` named `stem` | `ConvStem` |
| conv weights | `encoder_level_0_stem/stem/stem_conv1/{kernel,bias}` | `encoder_level_0_stem/encoder_level_0_stem_conv1/{kernel,bias}` |
| norm weights | `encoder_level_0_stem/stem/stem_norm1/{gamma,beta}` | `encoder_level_0_stem/encoder_level_0_stem_norm1/{gamma,beta}` |
| weight count | 172 (bias arm), 128 (bias-free arm) | 172, 128 |

- `keras.models.load_model` fails: `Could not locate class 'ConvUNextStem'`.
- `model.load_weights` fails: `Layer 'encoder_level_0_stem_conv1' expected 2 variables, but received 0 variables
  during loading` (1 for the bias-free arm), because the saved weight tree is keyed by the old nesting.
- The weights transplant by `w.path` with two renames, `encoder_level_0_stem/stem/stem_conv1/*` to
  `encoder_level_0_stem/encoder_level_0_stem_conv1/*` and `encoder_level_0_stem/stem/stem_norm1/*` to
  `encoder_level_0_stem/encoder_level_0_stem_norm1/*`: all 172 (128) tensors are assigned and the output is equal at
  `atol=0` (`training=False`).
- The graph itself did not change. Rebuilt with the same weights, the float32 outputs and the
  `mixed_float16` outputs of five tiny builds (bias and bias-free arms; GRN, layer-norm and batch-norm stems;
  gelu, leaky_relu, relu and a `LeakyReLU(0.1)` instance) are equal at `atol=0`, and so is the
  kernel-regularizer loss.

## 9. Package surface

```python
from dl_techniques.models.vision.convunext import (
    SpatialLinearAttention,                   # bias-free bottleneck attention block
    CONVUNEXT_CONFIGS,                        # the one variant dict
    create_convunext,                         # the builder
    create_convunext_variant,                 # variant -> builder
)
```

`POSITIVELY_HOMOGENEOUS_ACTIVATIONS` and `_validate_bias_free_arguments` live in
`dl_techniques.models.vision.convunext.model`; the first is public, the second is private.

## 10. Training

The two arms of this builder have one trainer each. Run them from the repo root with the `.venv`
interpreter, `MPLBACKEND=Agg`, and `CUDA_VISIBLE_DEVICES` (or `--gpu`) choosing the device.

| Task | Module | What it builds |
|---|---|---|
| Bias-free denoising | `python -m train.bfunet.train_convunext_denoiser` (`src/train/bfunet/`) | the bias-free arm through `bfconvunext` (`use_bias=False`), noisy image in and clean image out; README `src/train/bfunet/README.md` |
| 3-class segmentation on Oxford-IIIT Pet | `python -m train image_segmentation model=convunext/tiny data.dataset=oxford_pet` (config `src/train/configs/image_segmentation/convunext_oxford_pet.yaml`) | `create_convunext` with `use_bias=True`, `output_channels=3` and a linear head that emits logits, trained with the sparse cross-entropy on logits; README `src/train/models/convunext/README.md` |

```bash
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m train.bfunet.train_convunext_denoiser --help
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m train image_segmentation
```

The denoiser lives under `bfunet/` because it shares a `common.py` with the unet and bfcnn
denoisers; the segmentation arm is trained by the api's `image_segmentation` task (its script was deleted in plan 0cf2bb0d).

**Minimum image size.** The builder BUILDS at any spatial size, but the forward pass fails below
`2 ** depth`: 8 for `tiny` and `small`, 16 for `base` and `large`, 32 for `xlarge`. A CPU
test runs the real model at min-1, min and min+1 (min+1 is odd) for `tiny`, `base` and `xlarge`,
the three distinct depths. The `image_segmentation` task refuses a smaller
`transform_args.image_size` before the run (its stride rule is the same `2 ** depth`); a caller
of `create_convunext` gets the error only when it calls the model. Guard:
`test_min_image_size_is_the_measured_forward_boundary` in
`tests/test_models/test_convunext/test_model.py`.

## 11. Tests

```
tests/test_models/test_convunext/test_model.py                     # both arms, symmetric
tests/test_train/test_api/test_image_segmentation_task.py        # the segmentation task (the ConvUNext arm through python -m train)
tests/test_train/test_bfunet/                                      # the denoiser trainer
tests/test_models/test_bias_free_denoisers/test_bfconvunext_*.py   # the bias-free arm
tests/test_layers/test_downsample_and_skip.py                      # the shared junction layer
```

Run scoped, never the whole suite:

```bash
MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=-1 .venv/bin/python -m pytest tests/test_models/test_convunext/ -q
```
