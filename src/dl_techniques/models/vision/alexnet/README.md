# AlexNet

[![Keras 3](https://img.shields.io/badge/Keras-3.x-red.svg)](https://keras.io/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18%2B-orange.svg)](https://www.tensorflow.org/)

The original AlexNet (Krizhevsky, Sutskever & Hinton, NeurIPS 2012), the network
that started the deep-learning era in computer vision — including its **local
response normalization**, which is the part most modern ports quietly drop.

```python
from dl_techniques.models.vision.alexnet import AlexNet, create_alexnet

model = create_alexnet(num_classes=1000)
```

---

## 1. What AlexNet was, and why it still matters

AlexNet won ImageNet 2012 by a margin that ended the era of hand-built features: top-5
error **15.3%** against **26.2%** for the runner-up. Four ideas carried it, and all
four are still load-bearing in networks written today:

1. **ReLU instead of saturating tanh/sigmoid.** Faster to optimize, and it is why
   deep nets train at all.
2. **Dropout** (0.5) in the fully connected layers, to suppress co-adaptation.
3. **Data augmentation** — 224×224 crops from 256×256 images, plus horizontal flips
   and PCA-based colour jitter.
4. **GPU parallelism** — the model was split across two GPUs.

Local response normalization (LRN) is in this list as a *historical* entry: it was
part of the original design and is reproduced here, but it did not survive contact
with Batch Normalization.

---

## 2. The architecture

```
227 × 227 × 3
  │
  ├─ conv1  11×11 / 4   pad 2    96            →  56 × 56 × 96
  ├─ ReLU
  ├─ LRN    (n=5, α=1e-4, β=0.75, k=1)           →  56 × 56 × 96
  ├─ pool1   3×3 / 2    pad 1                    →  28 × 28 × 96
  │
  ├─ conv2   5×5 / 1   pad 1   256 (groups=2)   →  26 × 26 × 256
  ├─ ReLU
  ├─ LRN                                     →  26 × 26 × 256
  ├─ pool2   3×3 / 2    pad 1                    →  13 × 13 × 256
  │
  ├─ conv3   3×3 / 1   pad 1   384              →  13 × 13 × 384
  ├─ ReLU
  ├─ conv4   3×3 / 1   pad 1   384 (groups=2)   →  13 × 13 × 384
  ├─ ReLU
  ├─ conv5   3×3 / 1   pad 1   256 (groups=2)   →  13 × 13 × 256
  ├─ ReLU
  ├─ pool3   3×3 / 2    pad 0                    →   6 × 6 × 256
  │
  ├─ flatten 9216
  ├─ fc6     4096 → ReLU → dropout 0.5    (ClassificationHead dense_block)
  ├─ fc7     4096 → ReLU → dropout 0.5    (dense_block_1)
  └─ fc8     1000, linear → LOGITS                    (classifier)
```

**The fully connected stages are the shared vision `ClassificationHead`, configured
as the paper's**: `block_dims=(4096, 4096)` and `normalization_type=None`, so fc6 and
fc7 are each Dense → ReLU → dropout, the released Caffe model's `fc → relu → drop`
order, with no BatchNorm. The model's `kernel_initializer` and `bias_initializer` reach
fc6–fc8. fc8 is linear, so the model returns **logits**: the paper's softmax belongs in the loss — compile with
`SparseCategoricalCrossentropy(from_logits=True)` and apply `keras.ops.softmax` to read
probabilities. Archives saved before 2026-10-14 (a softmax fc8, a 2048-wide BatchNorm'd
fc7, or a grouped conv3) do not load and are not supported.

Every spatial extent above is **measured**, not copied from the paper's diagram, and
each one matches it.

### Parameter breakdown

| Layer | Output shape | Parameters |
|---|---|---:|
| `conv1` | (None, 56, 56, 96) | 34,944 |
| `lrn1` | (None, 56, 56, 96) | 0 |
| `pool1` | (None, 28, 28, 96) | 0 |
| `conv2` | (None, 26, 26, 256) | 307,456 |
| `lrn2` | (None, 26, 26, 256) | 0 |
| `pool2` | (None, 13, 13, 256) | 0 |
| `conv3` | (None, 13, 13, 384) | 885,120 |
| `conv4` | (None, 13, 13, 384) | 663,936 |
| `conv5` | (None, 13, 13, 256) | 442,624 |
| `pool3` | (None, 6, 6, 256) | 0 |
| `flatten` | (None, 9216) | 0 |
| `fc6` (`dense_block`) | (None, 4096) | 37,752,832 |
| `fc7` (`dense_block_1`) | (None, 4096) | 16,781,312 |
| `fc8` (`classifier`) | (None, 1000) | 4,097,000 |
| **Total** | | **60,965,224** |

Re-derive with `m = create_alexnet(); m.build((None, 227, 227, 3)); m.count_params()`
and each layer's `count_params()` (the fc rows are
`m.classification_head.dense_blocks[0]`, `[1]` and `.classifier`). The trainable count,
`sum(w.numpy().size for w in m.trainable_weights)`, is **60,965,224** too: every weight
is trainable (LRN holds none; before owner item O1 each LRN stored a non-trainable `C x C`
band and the total read 61,039,976).

Three things about those numbers are worth stating plainly, because each one is
usually reported incorrectly:

- **The folklore figure is high.** "About 62 million" is in wide circulation. The
  paper's layer list (Section 3.5) summed by hand, every layer with a bias, is
  **60,965,224** learnable parameters, and that is exactly this port's trainable count.
  The census test `tests/test_models/test_a_vision_classifier_emits_logits.py` checks
  it against that hand sum.
- **`lrn1`/`lrn2` hold no weight.** The window sum over neighbouring channels is a
  fixed computation on the activations, so each LRN has 0 parameters and the total
  equals the paper's hand sum.
- **`conv3` reads 885,120, not 442,752.** It is the one layer after conv1 that is not
  grouped: 384 filters × 256 input channels × 9 + bias. See below.

---

## 3. Padding: the part the paper does not tell you

**The paper never states its padding.** It lists kernel sizes and strides and omits
the parameter entirely. This package therefore transcribes the **released Caffe
model**, which is the only place the specification survives — and then verifies that
the transcription reproduces the paper's own Figure 3.

That verification is not a formality. Measured at input 227:

| Padding scheme | conv5 out | pool3 out | fc6 `in_features` | Matches paper? |
|---|---|---|---|---|
| **Caffe (shipped here)** | 13×13 | **6×6** | **9216** | ✅ |
| Strict `valid` everywhere | 5×5 | 2×2 | 1024 | ❌ |
| All-`same` convolutions | 14×14 | 7×7 | 12544 | ❌ |

Only the first reproduces the `6 × 6 × 256` that Figure 3 labels.

### The Keras `'same'` trap

Keras's `padding='same'` is **not** the Caffe padding, and using it silently
produces a different network:

- **TF/Keras `'same'`** pads to `ceil(in/stride)`, splitting an odd total unevenly.
  Measured: `conv1` with kernel 11 / stride 4 at input 227 gives **57**, not 56.
- **Caffe** pads by a fixed symmetric amount, giving **56**.

This port therefore uses **explicit `ZeroPadding2D` layers** in front of every
padded convolution and pool, rather than the `padding` argument. The asymmetry of the
released model — padded pools, **unpadded** final pool — is exactly what produces
the paper's 6×6.

### About the 224 vs 227 question

227 is the paper's number (a crop of a 256-pixel image) and is kept as the default.
It is **not** a magic value, though: measured with this padding, inputs **224, 225,
226 and 227 all reach 6 × 6 × 256** and the same 9216-wide flatten, because the
strides round down to the same extent. 256 gives 7 × 7, and fc6's input becomes
12544. So the frequently-repeated claim that "AlexNet needs 227, not 224" is
**wrong** for this configuration — 224 works and gives an identical shape.

---

## 4. Local Response Normalization

LRN makes neighbouring channels compete: each channel is divided by the squared
energy of a window of channels centred on it.

```
Y_c = X_c / (k + α · Σ_{j=c-r}^{c+r} X_j²)^β
```

with the paper's `r = 2` (so `n = 5`), `α = 1e-4`, `β = 0.75`, `k = 1`. It follows
**conv1 and conv2 only, after the ReLU and before the pool**.

It is provided by
[`LocalResponseNormalization`](../../layers/norms/local_response_norm.py) and reached
through the norms factory:

```python
from dl_techniques.layers.norms import create_normalization_layer

lrn = create_normalization_layer('local_response_norm',
                                depth_radius=2, alpha=1e-4, beta=0.75, k=1.0)
```

Verified bit-exact against `tf.nn.local_response_normalization` — the numerical
oracle is in `tests/test_layers/test_norms/test_local_response_norm.py`.

### LRN vs GRN — not the same thing

|  | `LocalResponseNormalization` | `GlobalResponseNormalization` |
|---|---|---|
| Paper | AlexNet 2012 | ConvNeXt V2 |
| Neighbourhood | **local**, across channels | **global**, over all positions |
| Operation | **divides** | multiplies, then adds input back |
| Weights | none learnable | trainable `gamma`, `beta` |

Neither substitutes for the other despite the similar names.

### Is it worth keeping?

Honestly, **no** — not for a model you intend to train. Jain & Wallace (2013) showed
LRN performs comparably to Batch Normalization while being far slower and harder to
tune; BatchNorm won. LRN is here because the request was the *original* AlexNet, and
a port that drops it is not the original AlexNet.

---

## 5. Grouped convolutions are not decoration

`conv2`, `conv4` and `conv5` use `groups=2`; `conv3` does not. The paper (Section
3.5): "The kernels of the second, fourth, and fifth convolutional layers are connected
only to those kernel maps in the previous layer which reside on the same GPU. The
kernels of the third convolutional layer are connected to all kernel maps in the second
layer." The released Caffe model (`bvlc_alexnet`) agrees: `group: 2` on conv2, conv4
and conv5 only. On one device `groups=2` is the standard expression of that split, and
it changes the architecture: conv4 takes 384 × (384/2) × 9 + 384 parameters rather than
384 × 384 × 9 + 384, while conv3 takes the full 384 × 256 × 9 + 384. Before 2026-10-14
this port grouped conv3 too, which the paper's own text contradicts.

---

## 6. Quick start

```python
import keras
from dl_techniques.models.vision.alexnet import create_alexnet

model = create_alexnet(num_classes=1000, input_shape=(227, 227, 3))
model.compile(
    optimizer="adam",
    # The model returns logits.
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
model.fit(images, labels, epochs=90, batch_size=256)
```

### Constructor arguments

| Argument | Default | Meaning |
|---|---|---|
| `num_classes` | 1000 | Width of fc8, the linear logits layer |
| `input_shape` | (227, 227, 3) | Spatial shape plus channels |
| `dropout_rate` | 0.5 | After fc6 and fc7 |
| `kernel_initializer` | `'glorot_uniform'` | All five convolutions and fc6–fc8, one clone per layer |
| `bias_initializer` | `'zeros'` | Every conv and fc bias |
| `include_top` | `True` | `False` stops at `pool3` and returns a feature map |
| `lrn_hyperparameters` | paper's | Forwarded to both LRN layers |

### No variant table

This package has **no `MODEL_VARIANTS` table**, deliberately. AlexNet is one
architecture with one configuration, and `models/AGENTS.md` ("When the shape does not
apply") says not to invent a table to satisfy a template.

---

## 7. `include_top=False` as a feature extractor

```python
backbone = create_alexnet(include_top=False)
features = backbone(images)   # (batch, 6, 6, 256)
```

This drops the 48.2M fully connected parameters and leaves **1,966,464**. It is the
form to reach for when you want AlexNet's convolution stack as a generic encoder.

Note that the resulting map is small — 6×6 at input 227. For dense prediction you
want a larger input, not a smaller model.

---

## 8. Pretrained weights

**None ship with this port.** `create_alexnet(pretrained=True)` raises
`NotImplementedError` rather than quietly returning random weights under that name,
and `AlexNet.load_pretrained_weights(path)` raises too.

If you need weights, convert an external Caffe checkpoint yourself and load it by
hand. The parameter names above map onto the Caffe blobs directly
(`conv1`/`fc6`/…), and note the two frictions: the fc6 kernel is
`(9216, 4096)` here against Caffe's transposed `(4096, 9216)`, and a Caffe LRN layer has no
blobs, as here (this port no longer stores a band for it).

---

## 9. Training

Trainer: `src/train/alexnet/train_alexnet.py` (Pattern 1, vision classification).

```bash
MPLBACKEND=Agg .venv/bin/python -m train.alexnet.train_alexnet \
    --dataset cifar10 --epochs 90 --batch-size 128
```

The paper's recipe (Section 5) is **SGD with momentum 0.9, weight decay 5e-4, batch
size 128, learning rate 0.01 divided by 10 whenever the validation error stopped
improving (three times), roughly 90 epochs**. The plateau schedule is manual; expect
to tune it.

> **Never double weight decay.** `AdamW` applies decoupled decay internally, so do not
> *also* pass `kernel_regularizer=L2(...)`.

---

## 10. Performance and cost

- **61.0M parameters, 96% of them fully connected.** fc6 alone is 37.8M. This is the
  architecture's defining cost and the reason it is rarely trained from scratch today.
- **Memory during training** is dominated by activations at 56×56×96 and
  26×26×256, not by parameters.
- **No pretrained weights and no BNN-heavy ops**: expect roughly 5–10 s/epoch on a
  modern GPU at 227×227 with batch 256. CPU training is not practical.
- **Input cost.** At 227×227 with no resizing this is one of the most expensive
  classic CNNs per sample; a smaller input (160, 128) cuts it sharply and changes
  the feature map to 4×4 or 3×3.

---

## 11. What this port does *not* claim

- **Not a state-of-the-art model.** Its ImageNet top-5 error was 15.3%; a modern
  ResNet is around 3%. Use it to study the architecture, not to win a benchmark.
- **Not trained here.** No run was launched against this port, so no accuracy claim is
  made. The parameter counts and shapes above are all measured from the code.
- **Not the tracking variant.** `models/vision/siamfc` and `models/vision/dasiamrpn`
  each inline an AlexNet-*shaped* trunk with `valid` padding throughout, BatchNorm
  instead of LRN, and no LRN at all — the tracking papers ablated it out. Those are
  separate implementations and were deliberately left untouched rather than refactored
  onto this package.

---

## 12. Citation

```bibtex
@inproceedings{krizhevsky2012imagenet,
  title     = {ImageNet Classification with Deep Convolutional Neural Networks},
  author    = {Krizhevsky, Alex and Sutskever, Ilya and Hinton, Geoffrey E.},
  booktitle = {Advances in Neural Information Processing Systems 25},
  year      = {2012}
}
```

Padding transcribed from the released Caffe model; LRN hyper-parameters from
Section 4. Also cited for the LRN ablation:
Jain & Wallace, *Supervised Learning of Image Restoration with Convolutional
Networks*, arXiv:1307.3065.