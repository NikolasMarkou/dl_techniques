# SplatSORT: Belief-Splat Multi-Object Tracking

High-level system design · Revised Dec 3, 2026 · @Nikolas Markou

## 1. Overview

SplatSORT is an online, causal multi-object tracker in which every track is represented as a small set of 3D Gaussians in an object frame, and data association is scored by rendering the tracker's **filtered belief posterior**.

**Problem.** Tracking-by-detection systems in the SORT and DeepSORT family represent tracks as 2D bounding boxes, 2D Kalman states, and appearance vectors. They fail systematically in three regimes: (1) occluded tracks age out or swap identity, (2) 2D appearance embeddings drift under out-of-plane rotation, and (3) visually similar instances cannot be separated without 3D spatial reasoning.

**Core idea: belief splats.** Each track's geometry and appearance are modeled as 3D Gaussians, and its Kalman filter tracks 3D pose uncertainty. Propagating pose covariance into the Gaussians yields **belief splats** that can be jointly composited in depth order. A single occlusion-aware render pass predicts *where* each track should be visible in the image, *what* features it should exhibit, and *how confident* that prediction is.

**Coupled building blocks.** Four off-the-shelf primitives are coupled into one probabilistic measurement loop:
- **Metric Depth (`Depth Anything V2/3`):** lifts 2D detections into 3D and establishes occlusion depth ordering.
- **3D Gaussian Splatting (`gsplat`):** stores compact per-object geometry/features and renders joint occlusion-aware likelihood maps.
- **Geometric Verification (`LightGlue` + `SuperPoint/ALIKED`):** validates viewpoint-shifted matches on point-estimate renders when appearance + occupancy scores are ambiguous, and supports metric static-background PnP ego-motion.
- **Bayesian Filtering & Assignment (`DeepSORT/ByteTrack`):** 3D Kalman filtering, $\chi^2$ gating, two-stage Hungarian assignment, and visibility-aware lifecycle management.

## 2. Goals, Non-Goals, and Success Criteria

**Goals**
- Online, causal multi-object tracking of generic classes from a single moving monocular RGB camera.
- Occlusion-aware lifecycle and association: occluded tracks are explained by foreground occluders rather than prematurely aged out.
- Viewpoint-robust re-identification without a class-specific ReID network.
- Drop-in replacement for the association stage of standard trackers, holding detector outputs fixed for fair benchmarking.

**Non-goals**
- Photorealistic novel-view synthesis; Gaussians only need fidelity sufficient for association.
- Full dynamic background reconstruction or SLAM mapping.
- Requiring RGB-D, LiDAR, multi-camera rigs, or external camera poses.
- Training a new 2D detector.

**Success criteria**

| Criterion | Measure | Pass condition |
| --- | --- | --- |
| Association quality | AssA, IDF1 on DanceTrack val | Beats BoT-SORT and OC-SORT on identical YOLOX detections |
| Occlusion robustness | ID switches on MOT17/MOT20 boxes with visibility $< 50\%$ | Lower than strongest baseline |
| Detection parity | DetA | Within noise of baseline (identical detector boxes) |
| Core ablation | Belief splats vs. point-estimate render (at $N_g=1$ and $N_g>1$) | Belief splats outperform point-estimate on AssA |
| Throughput | FPS at 1080p on single GPU | Targets locked after Phase 1 profiling (minimum viable: $\ge 10$ FPS offline-fast, stretch: $\ge 25$ FPS) |

## 3. Positioning and Novelty Claim

| Work | What it does | What SplatSORT adds |
| --- | --- | --- |
| [POGS](https://arxiv.org/pdf/2503.05189) (ICRA 2025) | Tracks pre-scanned objects via rendered DINO features from stereo RGB-D | Monocular RGB only, online single-view init, multi-object association, uncertainty folded into splats |
| [GTR](https://arxiv.org/pdf/2505.11905) (2025) | 6-DoF tracking and reconstruction of one unknown object from RGB-D | Multi-object MOT, monocular RGB, data association under occlusion |
| [Paparazzo](https://arxiv.org/abs/2604.19556) (CVPR 2026) | Learning-free EKF + FisherRF next-best-view active mapping of a moving object | Passive monocular MOT; joint multi-track compositing; closed-form belief splats |
| [Inverse-rendering 3D MOT](https://light.princeton.edu/wp-content/uploads/2025/08/inr_tracker.pdf) (Princeton) | Optimizes generative object latents per frame through a renderer | Explicit Gaussians, closed-form belief propagation, no per-frame latent optimization |
| [PHALP](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2021/tracking_people_with_3d_representations__48ff8c0c.txt) (NeurIPS 2021) | 3D human SMPL mesh + texture for person tracking | Class-agnostic Gaussian primitives and closed-form uncertainty rendering |
| [Inst4DGS](https://arxiv.org/abs/2603.18402) (2026) | Identity-consistent 4DGS via offline multi-video Sinkhorn label permutation | Online, causal, single-camera tracking |
| [BA-GS](https://cvpr.thecvf.com/virtual/2026/poster/39464) (CVPR 2026) | VB-GMM + Adaptive Kalman filter on static Gaussian positions | Filter over dynamic object $SE(3)$ trajectories used for MOT association |
| [EmbodiedSplat](https://arxiv.org/pdf/2603.04254) (CVPR 2026) / [SLARM](https://arxiv.org/pdf/2603.22893) (2026) | Online/streaming feed-forward semantic or dynamic scene 3DGS | Object-centric track state with belief-splat occlusion & ID association |
| `USplat4D` (ICLR 2026) / `TrustGS` (2026) | Primitive-level reconstruction uncertainty for 4DGS / view ranking | Propagates *filter pose posterior* covariances into splats for MOT |

*Action item (Phase 0):* Complete an exhaustive 2025–2026 sweep across `arXiv` (`cs.CV`, `cs.RO`) and CVPR/ICCV/ECCV/ICLR/NeurIPS proceedings for Gaussian-based MOT and uncertainty-propagated splatting (`IDSplat`, `4D-POT`, `VarSplat`).

## 4. System Architecture

```text
Frame t ─▶ [Perceive: YOLOX + Mask Head + Depth]
                 │
                 ▼
       [Ego-Motion PnP on static BG] ◀───────────────────────────┐
                 │                                               │
                 ▼                                               │
       [Lift Detections (centroid, extent, R_meas)]              │
                 │                                               │
                 ▼                                               │
       [Predict Tracks (t|t-1)] ──▶ [Belief Transform]           │
                                           │                     │
                                           ▼                     │
                                    [Joint & Solo Render]        │
                                    (O_k, Õ_k, F_k, V_k)         │
                                           │                     │
                                           ▼                     │
                    [Gate (χ²) + Score (C_kj) + Hungarian]       │
                                           │                     │
                                           ▼                     │
                 [Update Filter + Pose/Gaussian Refinement] ─────┘
                                           │
                                           ▼
                      [Lifecycle (V_k) + Output Tracks]
```

## 5. Core Method: Belief Splats

**Track representation.** Track $k$ stores $N_g$ object-frame Gaussians $\{\mu_i, \Sigma_i, \alpha_i, c_i, f_i\}$ (local position, local 3D covariance, opacity, RGB, and a compact distilled DINOv2 feature vector). The filter maintains state $\hat x_k = (\hat t, v, \hat\psi, \dot\psi, \hat s)$ (3D position, velocity, yaw in ground/camera-up frame, yaw rate, and log uniform scale) with translation covariance $P_t \in \mathbb{R}^{3\times 3}$, yaw variance $\sigma_\psi^2$ ($P_\theta = \sigma_\psi^2 \hat u \hat u^\top$, or full $3\times 3$ $P_\theta$ if upgraded to full $SO(3)$), and log-scale variance $\sigma_s^2$.

**Belief transform (mean and covariance).** Letting $\hat R = R(\hat\psi)$ and $\hat S = e^{\hat s}$, the transformed primitive mean and first-order linearized covariance are:

$$\mu_i^{b} = \hat S\,\hat R\,\mu_i + \hat t$$

$$\Sigma_i^{b} = \hat S^2\,\hat R\,\Sigma_i\,\hat R^{\top} + P_t + J_{\theta,i}\,P_\theta\,J_{\theta,i}^{\top} + J_{s,i}\,\sigma_s^2\,J_{s,i}^{\top}$$

where $J_{\theta,i} = -[\hat S\,\hat R\,\mu_i]_{\times}$ and $J_{s,i} = \hat S\,\hat R\,\mu_i$ (plus cross-covariance terms $J P_{\theta t} + P_{t\theta} J^\top$ if maintained).

**2D projected opacity conservation (fixing 3D-volume collapse).** Standard 3DGS evaluates unnormalized 2D Gaussians in image space. Scaling $\alpha_i$ by a 3D determinant ratio wrongly dims primitives due to ray-aligned ($z$) depth uncertainty and vanishes as $O(N_g^{-3/2})$ when $N_g$ is large. Instead, after EWA projection of both the point-estimate covariance $\Sigma_{i,\text{pt}} = \hat S^2 \hat R \Sigma_i \hat R^\top$ and the belief covariance $\Sigma_i^b$ to 2D screen space ($\Sigma_{i,2D}$, $\Sigma_{i,2D}^b$):

$$\alpha_i^{b} = \alpha_i \sqrt{\frac{\det(\Sigma_{i,2D})}{\det(\Sigma_{i,2D}^{b})}}$$

Additionally, when uncertainty radius $\sqrt{\text{tr}(P_t)}$ exceeds the inter-primitive spacing of the object's $N_g$ Gaussians, primitives overlap redundantly along every ray; to prevent alpha saturation, either (a) accumulate per-track optical depth $\tau_k(u) = \sum_{i\in k} \alpha_i^b G_{2D,i}(u)$ with $O_k(u) = T_k(u)(1 - e^{-\tau_k(u)})$ normalized by $N_g$ or (b) dynamically merge primitives into a coarse $K$-cluster / $N_g=1$ proxy whenever $\text{tr}(P_t)$ exceeds an object-radius threshold.

**Joint & solo rendering.**
- **Joint pass:** Depth-sorted rasterization across active tracks inside gated ROI windows outputs per-pixel foreground transmittance $T(u)$ and per-track visible occupancy $O_k(u)$ and rendered feature $F_k(u)$ via a custom sparse per-pixel track accumulator (top-$M$ contributing tracks per tile/pixel, avoiding an $O(K \cdot H \cdot W)$ dense channel buffer).
- **Solo pass:** Batched cropped single-track renders compute unoccluded occupancy $\tilde O_k(u)$ over each track's projected bounding box.
- **Visibility ratio:** $V_k = \frac{\sum_u O_k(u)}{\sum_u \tilde O_k(u) + \epsilon} \in [0, 1]$. Unmatched tracks with low $V_k$ are classified as *occluded* rather than missed.

**Association cost.** For $\chi^2$-gated track $k$ and detection $j$ (with mask $M_j$ and lifted 3D measurement $(z_j, R_{\text{meas},j})$), with learned non-negative weights $\lambda$:

$$C_{kj} = -\big(\lambda_1 \ell_{\text{occ}} + \lambda_2 \ell_{\text{app}} + \lambda_3 \ell_{\text{depth}} + \lambda_4 \ell_{\text{geo}}\big)$$

- **$\ell_{\text{occ}} \in [0, 1]$:** Soft Dice between visible occupancy $O_k$ and detection mask $M_j$.
- **$\ell_{\text{app}} \in [-1, 1]$:** Cosine similarity between $O_k$-weighted rendered feature $F_k$ and detection features pooled over $M_j$.
- **$\ell_{\text{depth}}$:** Gaussian 3D log-likelihood $-\frac{1}{2}\big((z_j - \hat t_k)^\top S_{kj}^{-1} (z_j - \hat t_k) + \log\det S_{kj}\big)$, where $S_{kj} = P_{t,k} + R_{\text{meas},j}$ (correcting the sign inversion so closer, well-calibrated matches yield *higher* $\ell_{\text{depth}}$ and *lower* $C_{kj}$).
- **$\ell_{\text{geo}} \in [0, 1]$:** Normalized LightGlue inlier ratio between the **point-estimate** render at $(\hat R_k, \hat t_k)$ (not the belief-blurred render) and the detection crop, evaluated only for large-enough crops ($\ge 64\text{ px}$ min side) and ambiguous assignment margins.

## 6. Component Specifications

| Component | Default Choice | Input | Output | Notes |
| --- | --- | --- | --- | --- |
| Detector | YOLOX (ByteTrack/DanceTrack weights) | Frame $t$ | Boxes, scores | Frozen; identical to baselines |
| Mask head | FastSAM / MobileSAM / SAM2 (or box-ellipse fallback) | Frame $t$, boxes | Masks $M_j$ | Evaluated in Phase 1 ablation vs. box ellipses to avoid MOT20 bottleneck |
| Metric depth | Depth Anything V2 Metric / Depth Anything 3 | Frame $t$ | Depth map $D_t$ | Scale temporally aligned on static background inliers |
| Ego-motion | Background LightGlue + **RANSAC PnP** against aligned $D_{t-1}$ (or DA3 pose) | Frames $t{-}1, t$, $D_{t-1}$ | Metric $\Delta T_{\text{ego}} \in SE(3)$ | Replaces scale-free essential matrix so 3D track positions translate metrically |
| Object Gaussian encoder | Single-view pixel-aligned encoder from crop + mask + depth | Crop, $M_j$, $D_t$ | $N_g$ Gaussians + DINOv2 feats | $N_g=1$ minimal fallback; multi-view accumulation added on match |
| Track filter | 3D Constant-Velocity EKF | $(z_j, R_{\text{meas},j})$, optional $\Delta\psi$ | $(\hat t, v, \hat\psi, \dot\psi, \hat s)$, covariances | Yaw updated via render-and-compare / keypoint alignment on match, not centroid lifting |
| Belief renderer | Custom `gsplat` CUDA rasterizer (top-$M$ track accumulator) | Belief splats, camera | $O_k, \tilde O_k, F_k$, RGB | Evaluated strictly inside gated ROI windows |
| Geometric verifier | SuperPoint/ALIKED + LightGlue | Point-estimate render, crop | Inlier ratio | Skipped if margin clear or crop $< 64$ px |
| Assignment | $\chi^2$ gating + two-pass Hungarian (high/low score) | Cost $C_{kj}$ | Matched pairs | ByteTrack-style low-score recovery pass |
| Track update | EKF update + pose/Gaussian update | Matched $(k, j)$ | Updated track | Confidence-weighted multi-view fusion into object frame + light photometric/mask steps |

**Track lifecycle**
1. **Tentative:** Spawned from unmatched high-score detections; promoted to Confirmed after $N_{\text{init}}$ consecutive matches.
2. **Confirmed:** Normal match; filter updated, appearance/geometry fused into object-frame Gaussians across new viewing angles.
3. **Occluded:** Unmatched with $V_k < \tau_{\text{occ}}$; state propagated forward without aging out toward deletion.
4. **Lost:** Unmatched while expected visible ($V_k \ge \tau_{\text{occ}}$); retained in gallery for re-ID by rendering at candidate detection poses.
5. **Deleted:** Lost beyond gallery horizon $T_{\text{max}}$.

## 7. Per-Frame Algorithm

1. **Perceive:** Run detector, mask head (if enabled), depth model, and shared DINOv2 feature map on frame $t$.
2. **Compensate:** Estimate metric ego-motion $\Delta T_{\text{ego}}$ via static-background RANSAC PnP using $D_{t-1}$ (masking out dynamic detection boxes); transform all active tracks into camera $t$.
3. **Lift:** Back-project each detection mask $M_j$ through $D_t$ (robust median/trimmed mean + IQR) to obtain 3D centroid $z_j$, extent, and measurement covariance $R_{\text{meas},j}$ (anisotropic, larger along ray $z$).
4. **Predict:** Propagate EKF states and covariances $(P_t, \sigma_\psi^2, \sigma_s^2)$ forward by $\Delta t$.
5. **Build belief splats:** Apply belief transform (mean, linearized covariance, 2D-projected opacity scaling) to active tracks.
6. **Render:** Run joint top-$M$ rasterization and batched cropped solo renders inside projected track ROIs; compute $O_k, F_k, \tilde O_k, V_k$.
7. **Gate:** Apply 3D $\chi^2$ gate using innovation covariance $S_{kj} = P_{t,k} + R_{\text{meas},j}$.
8. **Score:** Compute $\ell_{\text{occ}}, \ell_{\text{app}}, \ell_{\text{depth}}$ for gated pairs; compute $\ell_{\text{geo}}$ from point-estimate renders only on ambiguous, sufficiently large crops.
9. **Assign:** Two-stage Hungarian assignment (high-score detections first, then low-score detections against remaining tracks).
10. **Update:** Update EKF position/scale (plus optional render-and-compare $\Delta \psi$ alignment for $N_g > 1$); fuse or refine object-frame Gaussians on matched tracks to build multi-view coverage as objects turn.
11. **Manage:** Transition unmatched tracks to *Occluded* ($V_k < \tau_{\text{occ}}$) or *Lost*; query Lost gallery before spawning new *Tentative* tracks.
12. **Emit:** Output 2D boxes, track IDs, and optional 3D poses/extents.

## 8. Training Strategy and Data

Three learned components (note that training the single-view Gaussian encoder is a substantive learning phase, even though detection, depth, segmentation, and keypoints remain frozen):

| Learned part | Objective | Data | Supervision |
| --- | --- | --- | --- |
| Object Gaussian encoder | Held-out novel-view render loss (L1/SSIM + mask + DINOv2 distillation) | CO3D / Objaverse + tracking crop tracklets | Multi-view photometric & mask consistency |
| Association weights $\lambda$ & calibration | Binary logistic / margin loss on match vs. non-match pairs | DanceTrack, MOT17, SportsMOT train splits | Ground-truth track IDs |
| Lifecycle hyperparameters ($\tau_{\text{occ}}, T_{\text{max}}$) | Grid/Bayesian search on HOTA | Same train splits | Ground-truth track IDs |

## 9. Evaluation Plan

**Benchmarks.**
- **DanceTrack:** Primary testbed (uniform appearance, non-rigid articulation, heavy occlusion).
- **SportsMOT:** Fast nonlinear motion, shared uniforms.
- **MOT17 & MOT20:** Pedestrian tracking + annotated visibility $< 50\%$ occlusion slice; MOT20 stress-tests crowded throughput.
- **BDD100K MOT:** Multi-class driving with strong camera ego-motion.

**Baselines.** ByteTrack, OC-SORT, BoT-SORT, Deep OC-SORT—all on identical YOLOX detections.

**Ablations.**
- Belief splats vs. point-estimate render (both at $N_g = 1$ and $N_g > 1$).
- 2D-projected opacity normalization vs. unnormalized vs. 3D-volume normalization.
- Joint multi-track compositing vs. independent per-track renders (isolating $V_k$ and occlusion-aware $O_k$).
- Mask head (SAM2/FastSAM) vs. box-derived ellipses.
- With vs. without LightGlue $\ell_{\text{geo}}$; 3D EKF vs. 2D Kalman; Depth Anything vs. constant-depth baseline.
- $N_g \in \{1, 64, 256, 1024\}$ and single-view init vs. multi-view temporal fusion.

## 10. Compute, Latency, and Risks

**Primary bottlenecks & mitigations.**
- *Per-frame perception (`Depth Anything` + `Mask Head` + `DINOv2`):* Run depth at half resolution; replace heavy SAM2 per-box calls with lightweight FastSAM or test box-ellipse fallback (`ℓ_occ` via soft elliptical masks); share ViT features where possible.
- *Joint + solo rendering on crowded scenes (MOT20):* Render strictly inside projected $\chi^2$-gated ROI tiles; bound $N_g \le 256$; fall back to $N_g = 1$ ellipsoids for small boxes ($< 48$ px).
- *Non-rigid articulation & unseen back-sides:* Accumulate object-frame Gaussians over time when tracks turn unoccluded; inflate local $\Sigma_i$ under high appearance residual; fall back gracefully to $N_g = 1$ + DINO feature ellipsoid.
- *LightGlue failure on tiny/non-rigid crops:* Gate `ℓ_geo` off below 64 px crop height/width and measure whether `ℓ_app + ℓ_occ + ℓ_depth` already captures the gain in Phase 2.

## 11. Staged Roadmap & Decision Gates

| Phase | Scope | Exit Gate |
| --- | --- | --- |
| **Phase 0: Literature & Geometry Audit** | Exhaustive 2025–2026 arXiv/conference sweep; verify 2D-projected opacity math in a synthetic 2-object occlusion toy test | Novelty confirmed; synthetic belief-splat likelihood improves over point-estimate under synthetic $P_t$ |
| **Phase 1: Minimal $N_g=1$ Prototype + Profiling** | Implement `YOLOX + Depth Anything + PnP ego-motion + 3D EKF + N_g=1 belief splats + joint/solo render` on DanceTrack val | **Gate 1:** $N_g=1$ belief splats beat $N_g=1$ point-estimate on AssA, and per-stage latency budget is measured |
| **Phase 2: Multi-Primitive ($N_g > 1$) & Features** | Add object Gaussian encoder, DINOv2 `ℓ_app`, multi-view fusion, and conditional `ℓ_geo` (LightGlue) | **Gate 2:** $N_g > 1$ beats $N_g=1$ on DanceTrack AssA; `ℓ_geo` justified on cost-vs-AssA |
| **Phase 3: Full Lifecycle & Calibration** | Add visibility-aware *Occluded*/*Lost* gallery re-ID, learned $\lambda$, and mask vs. box-ellipse ablation | **Gate 3:** Beats BoT-SORT & OC-SORT on DanceTrack AssA/IDF1 and MOT17 $<50\%$ visibility IDSW |
| **Phase 4: Generalization & Throughput** | Evaluate MOT20, SportsMOT, BDD100K; optimize custom CUDA top-$M$ `gsplat` kernel | **Gate 4:** All benchmark tables complete; reproducible code & latency profile ready for publication |

## 12. References

- [POGS: Persistent Object Gaussian Splat](https://arxiv.org/pdf/2503.05189), ICRA 2025
- [GTR: Gaussian Splatting Tracking and Reconstruction of Unknown Objects](https://arxiv.org/pdf/2505.11905), arXiv:2505.11905
- [Paparazzo: Active Mapping of Moving 3D Objects](https://arxiv.org/abs/2604.19556), CVPR 2026
- [Inverse-rendering 3D multi-object tracking](https://light.princeton.edu/wp-content/uploads/2025/08/inr_tracker.pdf), Princeton Computational Imaging Lab
- [Tracking People with 3D Representations (PHALP)](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2021/tracking_people_with_3d_representations__48ff8c0c.txt), NeurIPS 2021
- [Inst4DGS: Instance-Decomposed 4D Gaussian Splatting](https://arxiv.org/abs/2603.18402), arXiv:2603.18402
- [BA-GS: Bayesian Adaptive Gaussian Splatting](https://cvpr.thecvf.com/virtual/2026/poster/39464), CVPR 2026
- [EmbodiedSplat: Online Feed-Forward Semantic 3DGS](https://arxiv.org/pdf/2603.04254), CVPR 2026
- [SLARM: Streaming and Language-Aligned Reconstruction Model](https://arxiv.org/pdf/2603.22893), arXiv:2603.22893
- [TrustGS: Trustworthy 3D Gaussian Splatting via Uncertainty-Modulated Rendering](https://arxiv.org/abs/2612.03164), arXiv:2612.03164
- [Dynamic 3D Representations for Visual Tracking](https://publications.rwth-aachen.de/record/998170/files/998170.pdf), Luiten, RWTH Aachen thesis
- Also referenced: 3D Gaussian Splatting (Kerbl et al., 2023), DeepSORT, ByteTrack, OC-SORT, BoT-SORT, Deep OC-SORT, LightGlue, Depth Anything V2 / 3, DepthSplat, AnySplat, SAM2, DINOv2, USplat4D (ICLR 2026), IDSplat (2026).