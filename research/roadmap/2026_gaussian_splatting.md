# Survey: Neural Network Architectures for Gaussian Splatting

As of 2026-12-03

## 1. Scope and Framing

Vanilla 3D Gaussian Splatting (3DGS; Kerbl et al., SIGGRAPH 2023) is not a neural network. It optimizes an explicit set of anisotropic 3D Gaussians (center, scale + quaternion rotation, opacity, spherical-harmonic color) per scene via gradient descent through a differentiable tile rasterizer. Neural networks enter the 3DGS ecosystem in five distinct roles:

| Role | What the network does | Representative work |
| --- | --- | --- |
| Neural-field hybrid | Decodes Gaussian attributes from stored spatial features during per-scene optimization | Scaffold-GS, Octree-GS, Compact-3DGS |
| Deformation / motion | Maps canonical Gaussians to time $t$ (or predicts 4D trajectories/fields) | Deformable 3DGS, 4DGaussians, SC-GS, 4DGT |
| Feed-forward reconstruction | Predicts 3D/4D Gaussians from images in one pass (or recurrent refinement steps) | pixelSplat, MVSplat, AnySplat, SparseSplat, ReSplat |
| Generative | Samples Gaussians or structured 3D latents decoded to Gaussians | GaussianCube, TRELLIS, DiffSplat, WorldSplat |
| Auxiliary / codec heads | Semantic features, compression entropy/diffusion codecs, avatars, pose/depth priors | LangSplat, HAC/HAC++, FCGS, GaussianAvatars |

## 2. Neural-Field Hybrids (Per-Scene Optimization)

**Pattern:** Store learnable features on a sparse spatial structure and decode Gaussian attributes with small MLPs at render time (sometimes paired with a separate entropy model for storage).

| Method | Structure | Rendering Decoder | Compression / Auxiliary Mechanism | Purpose |
| --- | --- | --- | --- | --- |
| Scaffold-GS (CVPR 2024) | Sparse voxel anchors with feature vectors | MLPs emit $k$ "neural Gaussians" per anchor, conditioned on view direction/distance | Anchor growing/pruning | Less redundancy, view adaptivity |
| Octree-GS (TPAMI 2025) | Multi-level octree of anchors | Same as Scaffold-GS, conditioned on LOD level | — | Consistent LOD, large scenes |
| HAC (ECCV 2024) / HAC++ (2025) | Scaffold-GS anchors + binary hash grid | Scaffold-GS anchor MLPs | Hash-grid-assisted context + Gaussian entropy model | Compression (~75x in HAC; ~100x+ in HAC++) |
| Compact-3DGS (Lee et al., CVPR 2024) | Explicit Gaussians + hash grid | Tiny MLP color field replacing SH | Learnable volume/opacity masks + Residual VQ (R-VQ) | Compact memory & storage |
| GS-W (ECCV 2024), WildGaussians (NeurIPS 2024) | Gaussians + per-image appearance embeddings | MLP modulating color / appearance | Uncertainty / transient-object masking | In-the-wild photo collections |

**Trade-off:** Per-frame MLP evaluation trades raw rasterization FPS for smaller memory footprints, better view extrapolation, and high compressibility.

## 3. Dynamic / 4D Architectures

| Family | Architecture | Examples |
| --- | --- | --- |
| Deformation MLP | Canonical Gaussians + $\text{MLP}(x, t) \to (\Delta \mu, \Delta r, \Delta s)$ | Deformable 3D Gaussians (CVPR 2024) |
| Factorized plane encoder + heads | HexPlane-style 4D feature planes + small MLP heads | 4DGaussians (Wu et al., CVPR 2024) |
| Sparse control points | MLP predicts 6-DoF trajectories of sparse nodes; LBS skinning to Gaussians | SC-GS (CVPR 2024) |
| Explicit spacetime primitives | 4D Gaussians sliced at $t$, or polynomial motion + feature splatting with small color decoder | Real-time 4DGS (ICLR 2024), Spacetime Gaussians (CVPR 2024) |
| Motion bases / scaffolds | Low-rank $SE(3)$ motion bases fit with depth and point-track priors | Shape of Motion, MoSca |

**Feed-forward 4D** is a rapidly expanding branch:
- **Posed monocular video:** `4DGT` (NeurIPS 2025 Spotlight) processes 64-frame rolling windows of *posed* monocular video with a 4D Gaussian Transformer and density-pruning stages to unify static and dynamic primitives in seconds. `DGS-LRM` predicts deformable 3D Gaussians from monocular videos, and `MoVieS` (CVPR 2026) synthesizes dynamic 4D views in ~1 second.
- **Autonomous driving:** `ReconDrive` (`arXiv:2603.07552`) decomposes static background from dynamic traffic participants (typically conditioned on boxes/velocities in its standard setup), whereas `DGGT` (CVPR 2026) operates **pose-free** from unposed driving images—jointly predicting per-frame Gaussians, camera parameters, dynamic masks, primitive lifespans, and a diffusion rendering refiner.

## 4. Feed-Forward (Generalizable) Reconstruction

Feed-forward reconstruction is the dominant architectural research thread, evolving across four generations (plus recurrent/streaming variants).

### 4.1 Pixel-Aligned with Explicit Geometry Reasoning

`Splatter Image` (CVPR 2024) demonstrated single-view object reconstruction via 2D U-Net Gaussian maps, while `pixelSplat` (CVPR 2024) lifted posed stereo pairs along epipolar lines. `MVSplat` (ECCV 2024 Oral) replaced heavy epipolar attention with a plane-sweep cost volume (~10x fewer parameters: ~12M vs. ~125M), and `DepthSplat` (CVPR 2025) fused multi-view cost volumes with monocular depth priors (`Depth Anything`).

| Method | Backbone | Depth / Geometry Mechanism | Notes |
| --- | --- | --- | --- |
| Splatter Image (CVPR 2024) | 2D U-Net | Direct depth regression | 1 view, object-centric |
| pixelSplat (CVPR 2024) | ResNet/ViT + epipolar transformer | Probabilistic depth bins, reparameterized sampling | 2 posed views (~125M params) |
| MVSplat (ECCV 2024 Oral) | CNN + cross-view transformer + cost volume + U-Net refiner | Plane-sweep cost volume | ~12M params (~10x fewer than pixelSplat) |
| DepthSplat (CVPR 2025) | Cost volume + monocular depth (`Depth Anything`) branch | Fused multi-view + monocular depth | Scales cleanly to more views |
| MVSplat360 (NeurIPS 2024) | MVSplat + latent video diffusion | Plane sweep + generative completion | 360-degree sparse-view synthesis |

### 4.2 Large Reconstruction Models (Transformer-Scale)

*(Note: `LGM` and `GRM` bridge Section 5's multi-view diffusion pipelines and feed-forward LRMs.)*

| Method | Tokenization | Backbone | Output / Key Mechanism |
| --- | --- | --- | --- |
| LGM (ECCV 2024) | 4 generated multi-view images + Plücker rays | Asymmetric U-Net with cross-view attention | Per-pixel Gaussians |
| GS-LRM (ECCV 2024) | Image patches + Plücker rays | Plain 24-layer ViT (~300M params), linear unpatchify | Per-pixel Gaussians |
| GRM (ECCV 2024) | Image patches + Plücker rays | Transformer + pixel upsampler | Pixel-aligned Gaussians |
| Long-LRM (ICCV 2025 Highlight) | 32 views at 960×540 | Hybrid Mamba2 + transformer blocks, token merging | Scene-scale in ~1.3s (`Long-LRM++`, CVPR 2026 Findings, adds semi-explicit feature Gaussians) |
| iLRM (CVPR 2026) | Decoupled compact viewpoint tokens + high-res image tokens | Two-stage cross/self-attention with token uplifting | Iteratively injects high-res image features across layers rather than full all-to-all view attention |

### 4.3 Pose-Free, Foundation-Model-Backed

Built on `DUSt3R` / `MASt3R` / `VGGT` geometry transformers that regress pointmaps and camera parameters jointly.

| Method | Backbone | Key Idea |
| --- | --- | --- |
| Splatt3R (3DV 2025) | MASt3R + Gaussian head | Stereo pointmaps to Gaussians |
| NoPoSplat (ICLR 2025) | CroCo/DUSt3R-initialized ViT | Predicts Gaussians directly in canonical frame of view 1 |
| FLARE (CVPR 2025) | Cascaded pose → geometry → appearance | Explicit camera pose estimation as structural bridge |
| AnySplat (SIGGRAPH Asia 2025 / TOG) | DINOv2 patch-14 (dim 1024) + 24-layer alternating-attention transformer (~886M params, VGGT-initialized) | Joint Gaussians + intrinsics/extrinsics + differentiable voxelization; trained on context views via VGGT pseudo-label distillation |
| TokenSplat (CVPR 2026) | Multi-view transformer + asymmetric `ADF-Decoder` | Fuses tokens in feature space and disentangles camera/image tokens for pose-free scaling |
| YoNoSplat (ICLR 2026), Depth Anything 3 (ICLR 2026) | Unified geometry foundation models with GS heads | Single model supporting both posed and pose-free inputs |

### 4.4 Beyond Pixel Alignment & Recurrent / Streaming Frontiers (2025–2026)

Pixel-aligned models bind primitive count to input image resolution and view count, causing view-biased density, redundant splats in textureless areas, and alignment artifacts under occlusion. Recent work decouples primitives from pixels via 3D voxels, adaptive tokens, serialization, or iterative feedback:

| Method | Venue | Representation / Paradigm | Architecture |
| --- | --- | --- | --- |
| VolSplat | ECCV 2026 | Voxel-aligned | Sparse 3D decoder refines voxel features and predicts one Gaussian per occupied voxel |
| AnchorSplat *(Zhang et al.)* | CVPR 2026 | 3D anchors | Anchor-aligned Gaussian decoder guided by 3D geometric priors + Gaussian refiner *(distinct from Zhu et al., ECCV 2026)* |
| SparseSplat | CVPR 2026 | Pixel-unaligned, entropy-adaptive | Shannon-entropy probabilistic sampling + KNN 3D-local attribute predictor; SOTA on DL3DV with 150k vs. DepthSplat's 688k Gaussians |
| ATSplat | arXiv 2026 | Adaptive 3D tokens | Expands uncertain 3D anchor tokens across decoder blocks; >5.7x fewer Gaussians than dense baselines on RE10K/DL3DV |
| TokenGS | CVPR 2026 | Learnable Gaussian tokens | Regresses unconstrained 3D Gaussian positions and attributes directly from learned tokens |
| Z-Order Transformer | CVPR 2026 Oral | Morton-serialized Gaussian set | Orders Gaussians along a 3D Z-order curve for group + top-$k$ sparse attention and Z-order pooling in one pass |
| VG²GT | arXiv 2026 | Voxel-Gaussian + VGGT | Regresses voxelized Gaussians and camera poses from arbitrary numbers of unposed views |
| ZPressor | NeurIPS 2025 | Bottleneck token compression | Compresses multi-view inputs into a compact latent state, scaling feed-forward 3DGS past 100 views |
| ReSplat | 2025–2026 | Recurrent rendering feedback | Iteratively refines Gaussians using render-error feedback; 77M-param `ReSplat-Small` beats single-pass `AnySplat` (886M) |

In parallel, **streaming / online feed-forward models** (`CUT3R`, `TTT3R`, `StreamSplat`) process sequential video frames incrementally via persistent recurrent/test-time state rather than global batch attention, while budget-controllable designs (`EcoSplat` CVPR 2026, `ZipSplat` 2026) allow exact or continuous test-time primitive count selection.

## 5. Generative Architectures

| Paradigm | Architecture | Examples |
| --- | --- | --- |
| Score distillation | Per-asset optimization guided by 2D/MV diffusion (no Gaussian generator network) | DreamGaussian (ICLR 2024), GaussianDreamer (CVPR 2024) |
| Multi-view diffusion → LRM | MV diffusion generates posed views; feed-forward LRM lifts to Gaussians | LGM, GRM (ECCV 2024) |
| Native 3D latent diffusion | Gaussians packed via optimal transport into voxel grids; 3D U-Net / DiT denoiser | GaussianCube (NeurIPS 2024), L3DG |
| Structured latents, multi-decoder | Sparse voxel structured latents + rectified-flow transformer; decoders to 3DGS, radiance fields, or meshes | TRELLIS (CVPR 2025) |
| Repurposed 2D diffusion | Splatter-image Gaussian latents generated directly by fine-tuned 2D image diffusion | DiffSplat (ICLR 2025) |
| Scene / 4D world generation | Video or 4D diffusion/feed-forward world generators with Gaussian output | WorldSplat (ICLR 2026), WonderWorld (CVPR 2025) |
| Avatars | Parametric-mesh-rigged Gaussians (FLAME/SMPL); feed-forward human models | GaussianAvatars (CVPR 2024), GPS-Gaussian (CVPR 2024), LHM |

## 6. Auxiliary, Codec, and Rendering Heads

| Task | Mechanism | Examples |
| --- | --- | --- |
| Open-vocabulary semantics | Per-Gaussian low-dim embeddings; autoencoder to/from CLIP/SAM feature space | LangSplat (CVPR 2024), Feature 3DGS (CVPR 2024), Gaussian Grouping (ECCV 2024) |
| Compression codecs | Anchor/triplane entropy models (`HAC` ECCV 2024, `CAT-3DGS` ICLR 2025); optimization-free feed-forward codecs (`FCGS` ICLR 2025, `D-FCGS` 2025); one-step generative decoding (`GenSplatCodec` 2026) | HAC/HAC++, CAT-3DGS, FCGS, D-FCGS, GenSplatCodec |
| SLAM | Mostly per-scene/online optimization; networks supply depth, tracking, or loop-closure priors | SplaTAM, MonoGS, GS-SLAM (CVPR 2024) |
| Renderer variants (target constraints for neural heads) | 2D flat surfels (`2DGS`), ray-traced / unscented-transform Gaussians (`3DGRT`, `3DGUT`), anti-aliased 3D smoothing (`Mip-Splatting`) | 2DGS (SIGGRAPH 2024), 3DGRT, 3DGUT (CVPR 2025), Mip-Splatting (CVPR 2024) |

## 7. Cross-Cutting Design Dimensions

| Dimension | Evolution / Design Spectrum |
| --- | --- |
| Primitive anchoring | Per-pixel → uniform voxel → 3D anchor / adaptive token → unordered set with space-filling serialization |
| Backbone | CNN U-Net → epipolar transformer → cost volume + U-Net → plain ViT (LRM) → alternating-attention geometry transformer (VGGT) → sparse 3D conv / Z-order sparse attention / Mamba2 hybrid |
| Inference loop | Per-scene gradient optimization → single-pass feed-forward → recurrent rendering-feedback (`ReSplat`) / streaming state (`StreamSplat`) |
| Camera conditioning | Posed (Plücker rays / epipolar geometry) → pose-free with predicted intrinsics & extrinsics |
| Supervision | Photometric loss ($L_2$ + LPIPS) → + foundation-model depth/pose distillation (`VGGT` / `Depth Anything`) → self-supervised |
| View scaling | 1–2 views → 4–32 views → 100+ views via token merging, Mamba2/linear attention, `ZPressor`, or streaming |
| Rendering primitive | Ellipsoidal alpha-blended 3DGS → 2D surfels (`2DGS`) → ray-traced / unscented (`3DGRT`/`3DGUT`) |
| Training data | Objaverse (objects); RealEstate10K, ACID, DL3DV, ScanNet/ScanNet++, ARKitScenes, CO3D-v2, Hypersim, BlendedMVS (scenes); Ego-Exo4D/Aria (monocular 4D); Waymo/nuScenes/Argoverse2 (driving) |

## 8. Open Problems

1. **Adaptive primitive budgets:** Decoupling Gaussian count from input pixel count while preserving sharp local detail and supporting user-specified primitive budgets (`SparseSplat`, `ATSplat`, `EcoSplat`).
2. **Dense-view & streaming scaling:** Avoiding $O((N \cdot P)^2)$ cross-view attention across hundreds of high-res frames via latent bottleneck compression (`ZPressor`), recurrent/streaming state, or sparse attention.
3. **Surface geometry & physics vs. view synthesis:** Feed-forward 3DGS optimizes photometric rendering but often yields noisy surfaces and baked lighting; marrying feed-forward architectures with 2DGS surfels, inverse rendering (albedo/roughness), and simulation-ready physical properties remains nascent.
4. **Pose-free evaluation rigor:** As `TokenSplat` (CVPR 2026) highlights via the `NoPoSplat` test-time pose-alignment protocol (optimizing target camera poses with Gaussians frozen), pose-free models like `AnySplat` can mask geometric distortions until camera alignment separates pose error from 3D structural fidelity.
5. **Long-horizon monocular 4D in one pass:** Pose-free, feed-forward 4D reconstruction over long, uncalibrated, non-rigid videos (beyond 64-frame posed windows or narrow driving domains).
6. **Unifying reconstruction and generation:** Single feed-forward architectures that faithfully reconstruct observed views while consistently hallucinating occluded or unseen regions without cross-view drift.

## 9. Suggested Reading Order

1. **Foundations & Rendering:** 3DGS (Kerbl et al., 2023) → Mip-Splatting (CVPR 2024) → 2DGS (SIGGRAPH 2024) → 3DGUT (CVPR 2025)
2. **Hybrids & Compression:** Scaffold-GS (CVPR 2024) → HAC (ECCV 2024) → FCGS (ICLR 2025) → GenSplatCodec (2026)
3. **Dynamic / 4D:** Deformable 3DGS (CVPR 2024) → 4DGaussians (CVPR 2024) → SC-GS (CVPR 2024) → 4DGT (NeurIPS 2025) → DGGT (CVPR 2026)
4. **Feed-Forward Evolution:** pixelSplat (CVPR 2024) → MVSplat (ECCV 2024) → DepthSplat (CVPR 2025) → GS-LRM (ECCV 2024) → Long-LRM (ICCV 2025) → iLRM (CVPR 2026)
5. **Pose-Free & Beyond Pixel Alignment:** DUSt3R / VGGT → NoPoSplat (ICLR 2025) → AnySplat (TOG 2025) → TokenSplat (CVPR 2026) → VolSplat / SparseSplat / Z-Order Transformer (2026) → ReSplat
6. **Generative:** GaussianCube (NeurIPS 2024) → DiffSplat (ICLR 2025) → TRELLIS (CVPR 2025) → WorldSplat (ICLR 2026)