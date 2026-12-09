# `dl_techniques.models`

Complete model architectures — **107 leaf packages** grouped into **13 family directories**.
A *leaf package* is a directory with an `__init__.py` and no `__init__.py`-bearing child; it
holds one architecture, its blocks, usually a factory, and a `README.md` (106 of 107 have the file; 103 are non-empty, `vision/metaformer/`, `world_models/video_jepa/` and `vision/vit_siglip/` ship an empty one, and `tabular/tabicl/` is an empty `__init__.py` placeholder with no README and no model code).
The family directory above it is a filing decision, not a namespace.

This file is the orientation map. For authoring rules, the per-leaf census, the house module
shape and the review findings, read [`AGENTS.md`](AGENTS.md) — it is the longer, normative
document and this README does not restate it.

## The one import rule

`models/__init__.py` is **empty on purpose**, and so is every family `__init__.py` except
`time_series/`. Always import from the leaf package:

```python
from dl_techniques.models.vision.resnet import create_resnet          # yes
from dl_techniques.models.language.bert import BERT                   # yes
from dl_techniques.models import resnet                               # no - nothing is re-exported
```

Family-level re-exports were considered and rejected: `import dl_techniques.models.vision`
would then eagerly construct all 48 vision packages — the whole Keras/TensorFlow import cost
of the family to reach one model — and it opens a circular-import surface between packages
that share layers. The family `__init__.py` files carry a docstring listing their members and
nothing else. `time_series/` is the single exception; it predates this layout, has 9 children
rather than 51, and its consumers rely on the re-exports.

## The 13 families

Counts are **leaf counts**, which for `vision` and `vision_language` are larger than the
direct-child count, because those two nest one level further. Re-derive with the `find` in
`AGENTS.md` § Layout.

| Family | Leaves | What it holds |
|---|---|---|
| [`vision/`](vision/) | **48** | image backbones, detectors, segmenters, denoisers, generators |
| [`language/`](language/) | 20 | token-sequence models: encoders, decoders, SSMs, reasoning stacks |
| [`vision_language/`](vision_language/) | **11** | models consuming an image and a text stream (plus one that does not — see below) |
| [`time_series/`](time_series/) | 9 | forecasting, probabilistic and point |
| [`general_purpose/`](general_purpose/) | 4 | architecture-level MLP replacements, modality-agnostic |
| [`graph/`](graph/) | 3 | models over explicit graph inputs |
| [`neural_computer/`](neural_computer/) | 1 | external-memory / differentiable-computer architectures |
| [`common/`](common/) | 2 | model-agnostic machinery (training heads, inference sampling) |
| [`memory/`](memory/) | 1 | learned codebook topologies |
| [`probabilistic/`](probabilistic/) | 1 | latent-variable models with exact, tractable inference |
| [`point_cloud/`](point_cloud/) | 1 | 3D point set models |
| [`tabular/`](tabular/) | 3 | tabular-data models (`tabicl/` is an empty placeholder) |
| [`world_models/`](world_models/) | 3 | JEPA-style world models and their video encoder |
| **Sum** | **107** | |

### `vision/` (48)

| Package | |
|---|---|
| `accunet/` | AccuNet |
| `alexnet/` | AlexNet (2012) with its local response normalization intact. Padding is transcribed from the released Caffe model because the paper states none; explicit `ZeroPadding2D` rather than `padding='same'`, which gives conv1 57 instead of the paper's 56. `conv2`-`conv5` use `groups=2` (the paper's 2-GPU split). No variant table — one architecture |
| `beit/` | BEiT — masked image modeling over discrete visual tokens, plus classifier |
| `bias_free_denoisers/` | bias-free denoiser models |
| `capsnet/` | Capsule Networks |
| `cbam/` | CBAM attention model |
| `cliffordnet/` | CliffordNet, the attention-free Clifford geometric-product image classifier, and HierarchicalCliffordNet, the same block in stages at falling resolution (the language model is `language/cliffordlm/`, the CLIP variant `vision_language/clifford_clip/`) |
| `convnext/` | ConvNeXt |
| `convunext/` | ConvUNeXt — U-Net + ConvNeXt |
| `coshnet/` | CoshNet |
| `depth_anything/` | depth estimation |
| `detr/` | DEtection TRansformer |
| `dasiamrpn/` | DaSiamRPN distractor-aware Siamese region-proposal tracker |
| `deepsort/` | DeepSORT multi-object tracker |
| `dino/` | DINO self-supervised |
| `dit/` | DiT, the class-conditional latent Diffusion Transformer of Peebles & Xie: adaLN-Zero blocks over VAE latents, the twelve published variants, and the DDPM sampler (ancestral + DDIM, respacing, classifier-free guidance) |
| `energy_transformer/` | Energy Transformer — masked image completion, plus classifier |
| `fastvit/` | FastViT MCi image backbone; its FastViT-specific blocks live in `components.py` |
| `fftnet/` | FFTNet — adaptive spectral filtering ViT-shaped model (`image_size`/`patch_size` in, no `vocab_size`): `include_top` with a `task_type` head (classification, detection, segmentation logits), or the encoder's `last_hidden_state`/`cls_token`/`patch_features` dict with `include_top=False`; moved here from `models/language/` |
| `fractalnet/` | FractalNet |
| `image_restoration/darkir/` | DarkIR low-light restoration |
| `image_restoration/doc_res/` | DocRes — one Restormer backbone for five document tasks; the task is carried by 3 classical-CV prompt channels stacked onto RGB, so the input is 6 channels and nothing in the network is task-conditioned |
| `image_restoration/doc_scanner/` | DocScanner document unwarping — a U2NET-P localizer and a RAFT-lineage 12-iteration refiner that emits a dense BACKWARD map. The two stages train **independently**, so there are two trainers and the composite `DocScanner` is inference-only: the 0.5 mask threshold between them has no gradient |
| `image_restoration/pw_fnet/` | 2-level U-Net, FFT token mixing, multi-scale supervision. No wavelet op despite the paper's pyramid-wavelet design |
| `image_restoration/scunet/` | SCUNet denoiser |
| `keypoints/lightglue/` | LightGlue keypoint matcher — consumes keypoints and descriptors from any extractor (SuperPoint, SIFT, ...), returns per-layer soft assignments with a dustbin; static masked `call()` for training plus an eager `match()` with early exit and pruning. Generic blocks live in `layers/matching/`; trained by `src/train/lightglue/` on a frozen SuperPoint |
| `keypoints/superpoint/` | SuperPoint keypoint detector + descriptor |
| `masked_autoencoder/` | MAE |
| `mambalct/` | MambaLCT long-term context tracker (hierarchical encoder + SSM temporal scanner, per-frame box/score head) |
| `metaformer/` | *(a stub: empty `__init__.py` and `README.md`, two architecture PNGs, no model code)* |
| `mobilenet/` | MobileNet V1, V2, V3, V4 |
| `omnipoint/` | OmniPoint camera-agnostic monocular metric point-cloud model |
| `rad_convnet/` | RADConvNet — ConvNeXt-shaped backbone built on RAD-Conv (Region-Aware Deformable Convolution, arXiv:2509.15436) |
| `rbf_protonet/` | CNN backbone + RBF distance-based prototype classification head, CIFAR-100 |
| `resnet/` | ResNet architectures |
| `squeezenet/` | SqueezeNet |
| `siamfc/` | SiamFC fully-convolutional Siamese tracker |
| `super_resolution/pft_sr/` | PFT-SR progressive focused transformer |
| `swin_transformer/` | Swin Transformer |
| `thera/` | THERA aliasing-free arbitrary-scale super-resolution |
| `topographic_vae/` | Topographic VAE (Keller & Welling 2022): Student-t topographic prior with temporal coherence, two Gaussian posteriors, capsule traversal |
| `vae/` | Variational Autoencoder, ResNet encoder/decoder, Gaussian / hypersphere / vMF sampling |
| `vit/` | Vision Transformer |
| `vit_hmlp/` | ViT with hierarchical MLP |
| `vit_siglip/` | ViT with a two-stage conv patch-embedding stem. Name misattributes |
| `vq_vae/` | VQ-VAE |
| `vq_vae_rotation/` | VQ-VAE with rotation-based codebook updates |
| `yolo12/` | YOLOv12 detection |

### `world_models/` (3)

| Package | |
|---|---|
| `levjepa/` | LeVJEPA joint-embedding video pretraining ViT encoder |
| `lewm/` | latent-energy world model |
| `video_jepa/` | Video JEPA, joint embedding predictive |

### `language/` (20)

| Package | |
|---|---|
| `ptrm/` | *(present on disk, absent from this table)* — a token-sequence model, hence the heading count of 20. Add its row when someone next documents it; the count and the table are kept from disagreeing in the meantime. |
| `bert/` | BERT — `bert/model.py` is the normative exemplar for a new model package |
| `blt/` | Byte Latent Transformer (BLT) |
| `cliffordlm/` | CliffordNetLM — attention-free causal LM: `CausalCliffordNetBlock` stack with left-only depthwise padding, tied embeddings, five variants (`nano`..`xl`) via `from_variant`. No `include_top`; the output is the dict `{"logits"}`. Trained by `src/train/models/cliffordnet/`. No pretrained weights |
| `colbert/` | ColBERT v1/v2, late-interaction retrieval |
| `distilbert/` | DistilBERT |
| `fnet/` | FNet, Fourier token mixing |
| `gemma/` | Gemma LLM |
| `gpt2/` | GPT-2 architecture |
| `hrm/` | HRM |
| `hnet/` | H-Net — tokenizer-free byte LM whose chunk boundaries are learned; a recursive encoder/chunk/inner/dechunk/decoder hierarchy over `layers/dynamic_chunking/`. Owns an optional task head (`include_top=True`, `task_config`). No pretrained weights; the divergences from the reference are enumerated in its own README (`grep -c '^### 5\.'` re-derives the count there, rather than restating it here) |
| `mamba/` | Mamba, selective state space |
| `mini_vec2vec/` | Mini Vec2Vec |
| `modern_bert/` | ModernBERT |
| `qwen/` | Qwen LLM |
| `trm/` | tiny recursive model |
| `topolm/` | TopoLM — GPT-2-shaped decoder whose every attention and feed-forward branch output carries a spatial-smoothness penalty over a `h x w` unit grid (`h * w == embed_dim`), or an `h x w x d` box with `grid_dim=3`. Only the `paper` variant is quoted data (784 units, 28x28 grid, 12 blocks); `small`/`tiny` and the 3D `paper3d`/`tiny3d` are repo-authored and are deliberately unpinned. No pretrained weights |
| `tree_transformer/` | Tree Transformer |
| `wave_field/` | wave-field LLM |
| `zamba2/` | Zamba2 — hybrid Mamba2 + shared-attention SSM/Transformer LM; per-depth `mamba/` Mamba2 blocks interleave with a small number of **shared** attention+MLP mem-blocks reused at multiple depths, each reuse carrying its own per-occurrence LoRA delta. Owns an optional task head (`include_top=True`, `task_config`). No pretrained weights |

Packages here are filed by input modality — token sequences — which is not a claim that
`mamba` or `fnet` is only a language model. (`fftnet` was filed here for the same
historical reason before this table; it has since moved to `vision/`, where its actual
image-patch input modality now matches its filing.)

### `vision_language/` (11)

| Package | |
|---|---|
| `bit_diffusion/` | BiT/BiB bidirectional text<->image diffusion bridge: the DiTXA cross-attention transformer, a lossless token<->latent packing, four SDE bridge processes and a shared token decoder |
| `clip/` | CLIP |
| `clifford_clip/` | CliffordCLIP, a Clifford-algebra (geometric-algebra) variant of CLIP |
| `fastvlm/` | vision-only hybrid backbone: MobileOne stem, RepMixer, attention stages. Name misattributes |
| `ideogram4/` | Ideogram4 text-to-image flow-matching DiT |
| `mobile_clip/` | MobileCLIP, both generations in one package: `mobile_clip_v1.py` is deliberately non-faithful on the image side, `mobile_clip_v2.py` is the faithful MobileCLIP2. Neither deprecates the other |
| `nano_vlm/` | NanoVLM |
| `sam/sam1/` | Segment Anything v1 |
| `sam/sam2/` | Segment Anything v2, memory bank for video |
| `sam/sam3/` | Segment Anything v3, text-promptable |
| `sd3_mmdit/` | SD3 MMDiT dual-stream text-to-image diffusion transformer |

### `time_series/` (9)

| Package | |
|---|---|
| `adaptive_ema/` | adaptive EMA model |
| `deepar/` | DeepAR probabilistic forecasting |
| `ets/` | Pure additive exponential smoothing (the one recursive forecaster) |
| `mdn/` | Mixture Density Networks |
| `nbeats/` | N-BEATS, plus the exogenous `nbeatsx` variant |
| `prism/` | PRISM forecasting |
| `timestral/` | Timestral, a patch-based time-series foundation transformer (Decoupled Horizon Forecasting, 21 non-crossing quantiles, past-only and known-future covariates); four released sizes 5M / 28M / 123M / 209M |
| `tirex/` | TiReX |
| `xlstm/` | xLSTM |

### The small families

| Package | |
|---|---|
| `general_purpose/hkan/` | HKAN, hierarchical Kolmogorov-Arnold network for single-target regression: closed-form layer-by-layer least-squares fit, or stock `fit`. No variants table, no pretrained weights |
| `general_purpose/kan/` | Kolmogorov-Arnold Networks |
| `general_purpose/mothnet/` | MothNet, bio-inspired |
| `general_purpose/power_mlp/` | Power MLP |
| `graph/graph_energy_transformer/` | Graph Energy Transformer, node anomaly + graph classification |
| `graph/relgt/` | Relational Graph Transformer |
| `graph/shgcn/` | Simplified Hyperbolic GCN |
| `neural_computer/ntm/` | Neural Turing Machine |
| `common/power_sampling/` | inference-time power sampling for any causal LM/VLM — model-agnostic, which is why it is not under `language/` |
| `common/lm_pretraining/` | MLM/CLM training heads — consumed by every language trainer, filed here (not under `language/`) because they wrap any backbone rather than implementing one |
| `memory/som/` | Self-Organizing Maps |
| `point_cloud/latent_gmm_registration/` | latent GMM registration |
| `probabilistic/neural_hmm/` | Neural Hidden Markov Model: exact forward-algorithm likelihood, Viterbi and posteriors over neural transitions and emissions; generative or CRF. A sequence model, not a forecaster, so not under `time_series/` |
| `tabular/tabfm/` | TabFM, Google Research's tabular foundation model (`tabfm-1.0.0`): in-context classification and regression over a table in one forward pass, weight-compatible with the official PyTorch checkpoints through a strict user-run loader. Untrained and ships no weights: the weights are non-commercial and forbid distributing a converted file, and `pretrained` with a true value raises. Dict input `{x, y, train_size, cat_mask, d}`; upstream preprocessing is not ported. Variants `tiny` and `v1_0_0`; the license is quoted in its README |
| `tabular/tabicl/` | *(a placeholder: an empty `__init__.py`, no README and no model code)* |
| `tabular/tabm/` | TabM |

## Second-level nesting

Four subdirectories group related architectures one level below a family. Each has a
docstring `__init__.py` and, like the families, exports nothing:

| Subfamily | Members |
|---|---|
| `vision/image_restoration/` | `darkir`, `doc_res`, `doc_scanner`, `pw_fnet`, `scunet` — plus `README.md` and `BENCHMARKS.md`, a transcribed literature survey whose PSNR/SSIM numbers all come from papers and none from this repository |
| `vision/keypoints/` | `lightglue`, `superpoint` |
| `vision/super_resolution/` | `pft_sr` (one member today) |
| `vision_language/sam/` | `sam1`, `sam2`, `sam3` |

`time_series/` is the only container that also owns a module of its own — `forecast.py`, the
shared `Forecast` / `ForecastMixin` — and the only one that re-exports its children.

## Names that misattribute

Three packages are named for something they are not. This is the full list; the evidence for
each correction is in the named package's own source, cited below, so nothing is duplicated
into `AGENTS.md`.

| Package | Reads as | Actually is | Where the evidence sits |
|---|---|---|---|
| `vision_language/fastvlm/` | a vision-*language* model | **vision-only** — the package is `model.py` + `components.py`, with no text tower, no tokenizer and no vocabulary anywhere in it | `ls` the package; the only `token` hits in `model.py` are "token-mixing" and the stage-3 patch grid |
| `vision/vit_siglip/` | SigLIP | **a ViT with a two-stage conv patch-embedding stem**. SigLIP's contribution is a *loss* — the pairwise sigmoid objective — and this package contains no text tower and no loss at all, so nothing in it can be sigmoid-contrastive | `model.py` lines 5-12 and 75-76 say so at the site |

`vision/image_restoration/pw_fnet/` is **not** in that list: PW-FNet is the architecture's
own name in Jiang et al., *Global Modeling Matters: A Fast, Lightweight and Effective
Baseline for Efficient Image Restoration*. Its gap is an implementation one, not a naming
one — there is no wavelet or DWT operation in `model.py`, so the pyramid is built from the
encoder/decoder resolution ladder and multi-scale supervision alone. That package's own
`README.md` records the gap.

## What you may claim in these docs

Nothing under `models/` has been trained or benchmarked in this repository. Crediting the
*paper* with a measured result is accurate and belongs in a README; crediting *this code*
with one is not. Unverifiable maturity adjectives are rejected outright. Both rules are
enforced by `tests/test_docs_make_no_unearned_performance_claims.py`, which reads every `.md`
and `.py` under `models/` — including this file. Read its regexes before writing docs.

## Where to go next

| | |
|---|---|
| [`AGENTS.md`](AGENTS.md) | authoring rules, house module shape, per-leaf census, layer-reuse policy, review findings |
| `research/2026_keras_custom_models_instructions_v2.md` | **the mandatory guide** for creating any new model or any new layer inside one |
| `REPO_MAP.md` | repo-wide navigation: which trainer trains which model, and how registry/factory dispatch is wired |
| `tests/test_models/` | flat, one directory per leaf package; deliberately does not mirror this tree |
