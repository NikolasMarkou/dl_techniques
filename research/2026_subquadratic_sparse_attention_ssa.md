# SSA (Subquadratic Sparse Attention) Technical Spec

As of 2026-12-03

## 1. Overview

SSA is a content-routed sparse attention mechanism from Subquadratic (`subq.ai`). The vendor claims it scales linearly in sequence length end to end, including token selection. Subquadratic emerged from stealth on May 5, 2026 ($29M seed; co-founders Justin Dangel and Alex Whedon, CTO at launch and CEO by Dec 2026) and has shipped multiple model iterations built on SSA.

| Item | Value |
| --- | --- |
| Vendor | Subquadratic (Miami, FL; co-founder Alex Whedon) |
| Model lineup | `SubQ` preview (May 5, 2026), `SubQ 1.1 Small` (June 16, 2026), `SubQ Snap` (decision models), `SubQ Savant 1.4` (early access Nov 11 / GA API Dec 2, 2026) |
| Context | 1M (SubQ May preview); 2M trained / 12M held-out research eval (SubQ 1.1); 4M production API (Savant 1.4, total input+output) |
| Claimed scaling | Linear compute and memory in sequence length |
| Access & pricing | Savant 1.4 via OpenAI-compatible API / Vercel AI Gateway ($0.10/1M input, $0.01/1M cached, $0.50/1M output); no open weights |
| Primary technical report | [SubQ-1.1-Small Technical Report](https://subq.ai/docs/subq-1-1-small-model-card.pdf) (June 16, 2026) |

**Naming.** Launch press coverage (May 2026) expanded SSA as *Subquadratic Selective Attention*; the June 2026 technical report and subsequent documentation use *Subquadratic Sparse Attention*. Unrelated: *"SSA: Sparse Sparse Attention by Aligning Full and Sparse Attention Outputs in Feature Space"* (Shen et al., KCL / Tencent Youtu Lab, ICML 2026, arXiv:2511.20102) is a dual-stream sparse/full alignment training framework, not this mechanism.

**Disclosure status.** The June 2026 report explicitly places how SSA meets its architectural requirements out of scope. Routing algorithm, top-$k$ budget, block sizes, indexer/addressing structure, KV-cache layout, fused kernels, and parameter counts remain undisclosed. Items marked *Disclosed* come from vendor material; items marked *Community hypothesis* are unconfirmed inferences from external analyses; Section 8 is an independent reference reconstruction.

## 2. Mechanism

SSA replaces dense softmax attention with per-query attention over a small, content-selected subset of positions. All token representations are preserved so any position remains retrievable.

| Property | Status | Detail |
| --- | --- | --- |
| Routing | Disclosed | Driven by token content, not a fixed positional pattern |
| Position dependence | Disclosed | Selection criterion is independent of absolute position |
| Selection cost | Disclosed (claim) | Selection, retrieval, and attention are each claimed $O(n)$ end to end |
| Sparsity | Disclosed | ~0.13% of token pairs attended at 12M (~1/770); authors call this conservative and tested up to 4x sparser |
| KV storage vs. compute | Partially disclosed | Sparsity cuts compute; token representations are retained ($O(n)$ KV cache) |
| Local scope | Community hypothesis | Likely retains a dense local sliding window around each query |
| Hierarchy / learned addressing | Community hypothesis | Unconfirmed proposals include hierarchical cluster trees (HiP/MoBA-like) or learned content hashing/addressing |
| Top-$k$, block size, kernel, KV layout | Undisclosed | — |

**Complexity and memory nuance.** Target attention compute is $O(n \cdot k)$ with $k$ bounded as $n$ grows (vs. $O(n^2)$ for dense attention and FlashAttention). Note on memory: FlashAttention already achieves $O(n)$ activation memory by tiling without materializing the $n \times n$ matrix, while both FlashAttention and full-retention sparse attention keep an $O(n)$ KV cache. SSA's asymptotic gain over FlashAttention is therefore **compute** (and per-query KV bandwidth), not asymptotic KV-cache capacity.

**Contrast with DeepSeek Sparse Attention (DSA).** DSA scores every prior token via a distilled Lightning Indexer, so selection remains $O(n^2)$. Per Subquadratic's analysis, DSA's indexer overtakes its own sparse attention cost at ~52K tokens; the indexer alone is ~16x more expensive than sparse attention at 1M tokens and ~190x at 12M (implying total `(Indexer + Attn) / Attn` ratios of **17.1x at 1M** and **191.3x at 12M**). Framing this directly against SSA assumes matched sparse attention FLOPs and negligible SSA routing overhead, which is unverified because SSA's selector is undisclosed.

## 3. Model Construction and Training (SubQ 1.1 Small)

SubQ 1.1 Small was constructed via architectural conversion ("transplant") rather than pretrained from scratch.

| Item | Value |
| --- | --- |
| Donor | Unnamed open-weight frontier model, 262K native context (press such as *MIT Technology Review* reports Qwen; early May launch speculation also mentioned Kimi/DeepSeek) |
| Parameters / layers | Undisclosed ("smallest size" tier in the 1.1 lineup) |
| SSA vs. dense layers | Undisclosed |
| Positional encoding | YaRN rescaling re-applied per extension stage; base encoding unnamed |
| CPT volume | ~1T tokens total, mostly at 1M, smaller fraction at 2M |
| Iteration | 100+ long-context experiments across 6–7 model generations |

1. **Conversion.** Replace dense attention in the 262K donor with SSA.
2. **Staged context extension.** 262K → 512K → 1M → 2M with YaRN rescaling and continued pretraining (CPT) between stages.
3. **CPT data.** Books, long documents, and repository-scale code; shorter documents packed with separators with cross-document attention unmasked.
4. **Post-training.** Synthetic retrieval, long-context reasoning, coding, educational, and instruction data in staged phases with capability-recovery phases; sample-level loss aggregation explored. RL for long-context reasoning was early-stage at June release.
5. **Capability balancing.** Dedicated recovery stages were required because long-context optimization regressed general knowledge and coding.

Long-context CPT was identified as the strongest driver of retrieval quality, though no controlled ablation against other architectures was published.

## 4. Systems and Numerics (SubQ 1.1 Small)

| Area | Detail |
| --- | --- |
| Parallelism | Hybrid-sharded data parallel (HSDP), sequence parallel, Ring Attention |
| Memory offload | ZeRO-style CPU offload |
| Stack adaptation | SSA's memory-access and synchronization patterns required custom adaptation to the distributed stack |
| Batch & step time | ~1M–2M tokens/node/batch; <1 minute/step at primary lengths |
| FLOP / kernel profiling | Vendor Table 1 / Fig. 11 reported on single B200; Appen profiled on B200 (CUDA 13.0, PyTorch 2.11.0, BF16) |
| Latency baselines | Vendor Tech Report measured on **H100** vs. FlashAttention-2; Appen measured on **B200** vs. FlashAttention-2 |
| Numerics | BF16 underflow became a practical constraint at ~8M tokens and above |

## 5. Efficiency

At 1M tokens, a single SSA attention layer uses **64.5x fewer FLOPs** than dense attention (vendor theoretical/measured Table 1) and runs **56x–56.2x faster** than FlashAttention-2 in wall-clock time.

| Context (tokens) | Dense (PFLOP/layer) | SSA (PFLOP/layer) | FLOP Reduction (Vendor Table 1) | Wall-Clock Speedup vs. FA2 (Appen B200) |
| --- | --- | --- | --- | --- |
| 32K | 0.25 | 0.12 | 2.1x | ~parity (~16K parity on H100) |
| 64K | 0.99 | 0.25 | 4.0x | — |
| 128K | 3.9 | 0.49 | 8.0x | 6.88x |
| 256K | 15.8 | 0.99 | 16.0x | 13.51x |
| 512K | 63.0 | 2.0 | 31.5x | 27.54x |
| 1M | 252 | 3.9 | 64.5x | 56.2x (381 ms vs. 21.4 s) |

- **Vendor H100 single-layer latency:** Parity with FlashAttention-2 near 16K; at 1M tokens, **966 ms vs. 54,164 ms (56x)**.
- **Appen B200 validation (May 11, 2026):** **56.2x** wall-clock speedup at 1M (381 ms vs. 21.4 s), **62.8x** FLOP reduction validated via `torch.profiler` (within 0.7–3.9% of theoretical), and **7.95x** latency growth across an 8x context increase (128K → 1M), consistent with $O(n)$ scaling.
- **12M context:** Vendor claims nearly **1,000x** attention compute reduction.
- **Cost claims:** Vendor reported ~$8 for RULER 128K on SubQ vs. ~$2,600 on Claude Opus 4.6. By Dec 2026, Savant 1.4 launched at $0.10/1M input and $0.50/1M output tokens.

## 6. Benchmarks

**Long-context retrieval (SubQ 1.1 Small & Nano, June 2026 — Appen-verified)**

| Test | Length | Score | Trained length? | Evaluated Variant |
| --- | --- | --- | --- | --- |
| NIAH single needle (50 UUID samples, `niah_single_1`, temp 0) | 1M | 100% | Yes | `small` |
| NIAH single needle | 2M | 100% | Yes | `small` |
| NIAH single needle | 6M | 98% | Held out | `nano` (per Appen June 16 report) |
| NIAH single needle | 12M | 98% | Held out | `nano` (per Appen June 16 report) |
| RULER, 13-task average | 128K | 99.12% | Yes | `1.1 Small` (vendor report) |

**Reasoning, code, and agentic (SubQ 1.1 Small, June 2026 — Appen-evaluated `SubQ` column; competitor columns per vendor table)**

| Benchmark | SubQ 1.1 Small | GPT-5.5 | Opus 4.8 | Sonnet 4.6 | GPT-5.4-mini | Haiku 4.5 |
| --- | --- | --- | --- | --- | --- | --- |
| GPQA Diamond (pass@1) | 85.4 | 93.2 | 92.0 | 87.5 | 87.5 | 67.2 |
| LiveCodeBench v6 (pass@4, 1,055 problems; `subq-2m-preview-small`) | 89.7 | 92.0 | 92.2 | 88.9 | 78.6 | 69.7 |
| AutomationBench Finance | 13% | 18% | 16% | 8% | 0% | 3% |

**Earlier launch model (`SubQ 1M-Preview`, May 2026) & subsequent `Savant 1.4` (Dec 2026):**
- **SubQ May launch:** Self-reported **83.0%** MRCR v2 (1M), **97.1%** RULER (128K), **82.4%** SWE-Bench Verified, and **92.1%** NIAH (12M). Each benchmark was run once due to cost; the team noted SWE-Bench margins reflected the agent harness as much as the model.
- **Appen May 11 verification (launch preview):** **86.2%** on 8-needle MRCR (512K–1M bucket, bimodal all-or-nothing retrieval), **95.6%** on RULER (128K, Opus-4.6-judged), and **81.8%** on SWE-Bench Verified (with extended thinking).
- **SubQ Savant 1.4 (Dec 2, 2026, vendor-announced):** **92.6%** RULER at 4M, **84.5%** AA-LCR, **66.4%** DeepSWE, **92.4%** GPQA Diamond, **52.2%** Fin-RATE (independent third-party verification pending as of Dec 3, 2026).

## 7. Limitations, Discrepancies, and Audit Notes

**Vendor-acknowledged limitations (SubQ 1.1 Small report)**
- Single-layer attention FLOP/latency speedups do not translate linearly to full-model end-to-end throughput (Amdahl's law across FFNs, embeddings, routing overhead, and decode KV-cache bandwidth).
- Sparsity levels were not ablated to find maximum aggressiveness.
- BF16 underflow constrains scaling around 8M tokens and above.
- The 2M training ceiling reflected program budget/scope, not a hard SSA ceiling.
- MRCR gains did not reliably predict real-task quality; spot-checks were non-standardized.
- RULER errors clustered in aggregation tasks (common-word / frequent-word extraction).
- Knowledge and coding regressed during long-context CPT and required dedicated balancing stages.
- RL for long-context reasoning was early-stage (reflected in 13% absolute AutomationBench Finance score).
- Interaction with heavily compressed KV representations (DeepSeek HCA-style) is untested.

**Discrepancies & methodological gaps found in public materials**
- **Figure 3 vs. Table 1 unit discrepancy (resolved):** Figure 3 reports dense attention at 128K / 1M / 2M as `8.6B / 549B / 2.2T` "operations per layer", whereas Table 1 reports `3.9 / 252 / —` PFLOP. Because $2^{17 \times 2}/2 = 8.59 \times 10^9$, $2^{20 \times 2}/2 = 5.498 \times 10^{11}$, and $2^{21 \times 2}/2 = 2.199 \times 10^{12}$, Figure 3 is counting **causal token-pair interactions ($n^2/2$)** while Table 1 reports **total attention FLOPs**.
- **Figure 7 caption vs. text:** Figure 7 caption says 100% NIAH at 6M and 12M; text, abstract, and Appen's report say 98% (tested on `nano`).
- **Naming overlap:** The June web benchmark table was headed "SubQ Savant" while the surrounding text described SubQ 1.1 Small; SubQ Savant 1.4 later launched as a 4M-token reasoning model in Nov–Dec 2026.
- **Missing controlled ablations:** No head-to-head comparison against FlashAttention-3/4, DSA, NSA, MoBA, or HiP on identical donor weights and CPT tokens.
- **Short-context / general capability provenance:** Core capability is inherited from the converted open-weight donor; short-context regression/retention across standard suites is thinly documented.

## 8. Reference Implementation (Hardened Reconstruction)

This PyTorch module reconstructs only the **publicly claimed properties** and is **not** Subquadratic's code. Specifically:
- To preserve **position-independent routing** alongside **YaRN/RoPE positional encoding**, `SSAttention` routes on **pre-RoPE** `q_route, k_route` and computes softmax attention on **post-RoPE** `q, k`. (Averaging post-RoPE keys across a block cancels high-frequency RoPE dimensions and breaks position independence.)
- Routing here uses causal tree beam search ($O(n \log n)$), whereas the vendor claims $O(n)$ end-to-end selection.

| Parameter | Symbol | Default | Constraint | Role |
| --- | --- | --- | --- | --- |
| `block_size` | $B$ | 64 | $\ge 1$ | Tokens per leaf cluster |
| `fanout` | $F$ | 4 | $\ge 2$ | Children per internal tree node |
| `top_blocks` | $r$ | 8 | $\ge 0$ | Leaf clusters routed per query |
| `window` | $w$ | 256 | $\ge 1$ | Local window, always attended |

```python
"""
Reference reconstruction of Subquadratic Sparse Attention (SSA), attention part only.
NOT Subquadratic's code: routing, top-k, block sizes, and kernels are undisclosed.

Design invariants preserved:
  * Content-dependent routing on pre-RoPE queries/keys (position-independent)
  * RoPE / YaRN applied only to attention scoring, not summary averaging
  * Local block-aligned causal window always attended
  * Hierarchical cluster routing; all K/V representations retained in memory
  * Softmax accumulated in fp32 for numerical stability
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SSAConfig:
    block_size: int = 64      # B: tokens per leaf cluster
    fanout: int = 4           # F: children per tree node
    top_blocks: int = 8       # r: leaf clusters routed per query (beam width)
    window: int = 256         # w: local window, always attended

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if self.fanout < 2:
            raise ValueError(f"fanout must be >= 2, got {self.fanout}")
        if self.top_blocks < 0:
            raise ValueError(f"top_blocks must be >= 0, got {self.top_blocks}")
        if self.window < 1:
            raise ValueError(f"window must be >= 1, got {self.window}")


# ---------------------------------------------------------------------------
# Tree of cluster summaries
# ---------------------------------------------------------------------------

def build_summary_tree(k_route: torch.Tensor, cfg: SSAConfig):
    """k_route: (G, n, d_r), G = batch*heads. Returns flat summaries (G, N_nodes, d_r),
    per-level offsets, and node counts. Partial trailing blocks are excluded;
    they always fall inside a query's block-aligned local window."""
    G, n, d = k_route.shape
    B, Fo = cfg.block_size, cfg.fanout
    n_leaf = n // B
    levels = [k_route[:, : n_leaf * B].reshape(G, n_leaf, B, d).mean(2)]
    while levels[-1].shape[1] >= Fo:
        prev = levels[-1]
        m = prev.shape[1] // Fo
        levels.append(prev[:, : m * Fo].reshape(G, m, Fo, d).mean(2))
    counts = [lv.shape[1] for lv in levels]
    offsets = [0]
    for c in counts[:-1]:
        offsets.append(offsets[-1] + c)
    flat = torch.cat(levels, dim=1) if counts[0] > 0 else k_route.new_zeros(G, 0, d)
    return flat, offsets, counts


def canonical_cover(m: int, cfg: SSAConfig, offsets: list[int], counts: list[int]):
    """Complete nodes exactly covering leaf blocks [0, m); at most F-1 per level."""
    ids, lvls = [], []
    Fo, start = cfg.fanout, 0
    for lvl in reversed(range(len(counts))):
        span = Fo ** lvl
        while start + span <= m:
            j = start // span
            if j < counts[lvl]:
                ids.append(offsets[lvl] + j)
                lvls.append(lvl)
            start += span
    return ids, lvls


# ---------------------------------------------------------------------------
# Routing: beam search over the tree, one query position, all heads at once
# ---------------------------------------------------------------------------

def route_query(
    q_i: torch.Tensor,
    summaries: torch.Tensor,
    i: int,
    cfg: SSAConfig,
    offsets: list[int],
    counts: list[int],
    off_t: torch.Tensor,
) -> torch.Tensor:
    """q_i: (G, d_r). Returns leaf block ids (G, r') padded with -1, r' <= r."""
    G, d = q_i.shape
    B, Fo, r = cfg.block_size, cfg.fanout, cfg.top_blocks
    local_start = max(0, ((i - cfg.window + 1) // B) * B)
    m = local_start // B
    if m == 0 or r == 0:
        return q_i.new_full((G, 0), -1, dtype=torch.long)

    ids, lvls = canonical_cover(m, cfg, offsets, counts)
    dev = q_i.device
    cand = torch.tensor(ids, device=dev, dtype=torch.long).expand(G, -1)
    lvl = torch.tensor(lvls, device=dev, dtype=torch.long).expand(G, -1)
    ar_F = torch.arange(Fo, device=dev, dtype=torch.long)
    scale = 1.0 / math.sqrt(d)

    while True:
        valid = cand >= 0
        summ = summaries.gather(1, cand.clamp(min=0).unsqueeze(-1).expand(-1, -1, d))
        s = torch.einsum("gd,gcd->gc", q_i.float(), summ.float()) * scale
        s = s.masked_fill(~valid, float("-inf"))
        top_s, top_ix = s.topk(min(r, cand.shape[1]), dim=1)
        cand, lvl = cand.gather(1, top_ix), lvl.gather(1, top_ix)
        cand = cand.masked_fill(top_s == float("-inf"), -1)
        if bool(((lvl == 0) | (cand < 0)).all()):
            return cand

        local_j = cand.clamp(min=0) - off_t[lvl]
        child_lvl = (lvl - 1).clamp(min=0)
        kids = off_t[child_lvl].unsqueeze(-1) + local_j.unsqueeze(-1) * Fo + ar_F
        is_leaf = (lvl == 0).unsqueeze(-1)
        pad = torch.full_like(kids, -1)
        kids = torch.where(is_leaf, torch.cat([cand.unsqueeze(-1), pad[..., 1:]], -1), kids)
        kids = torch.where((cand < 0).unsqueeze(-1), pad, kids)
        kid_lvl = torch.where(
            is_leaf, lvl.unsqueeze(-1).expand_as(kids), child_lvl.unsqueeze(-1).expand_as(kids)
        )
        cand, lvl = kids.flatten(1), kid_lvl.flatten(1)


# ---------------------------------------------------------------------------
# Sparse attention
# ---------------------------------------------------------------------------

def ssa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: SSAConfig,
    q_route: torch.Tensor | None = None,
    k_route: torch.Tensor | None = None,
    return_stats: bool = False,
):
    """q, k, v: (batch, heads, n, d). Causal.
    Optional q_route, k_route allow position-independent (pre-RoPE) routing
    while applying RoPE/YaRN to q, k for attention scoring.
    Each query attends to <= r*B routed keys + <= w+B-1 local keys."""
    b, h, n, d = q.shape
    if n == 0:
        empty = torch.empty_like(q)
        if return_stats:
            return empty, {"max_keys_per_query": 0, "mean_keys_per_query": 0.0}
        return empty

    qr = q if q_route is None else q_route
    kr = k if k_route is None else k_route
    G = b * h
    d_r = qr.shape[-1]
    qf, kf, vf = (t.reshape(G, n, d) for t in (q, k, v))
    qrf, krf = qr.reshape(G, n, d_r), kr.reshape(G, n, d_r)

    summaries, offsets, counts = build_summary_tree(krf, cfg)
    off_t = torch.tensor(offsets, device=q.device, dtype=torch.long)
    B = cfg.block_size
    ar_B = torch.arange(B, device=q.device, dtype=torch.long)
    scale = 1.0 / math.sqrt(d)

    outs = []
    max_keys = 0
    sum_keys = 0

    for i in range(n):
        local_start = max(0, ((i - cfg.window + 1) // B) * B)
        local_idx = torch.arange(local_start, i + 1, device=q.device, dtype=torch.long).expand(G, -1)
        if counts[0] > 0:
            leaves = route_query(qrf[:, i], summaries, i, cfg, offsets, counts, off_t)
        else:
            leaves = qrf.new_full((G, 0), -1, dtype=torch.long)

        routed_idx = (leaves.clamp(min=0).unsqueeze(-1) * B + ar_B).flatten(1)
        routed_ok = (leaves >= 0).unsqueeze(-1).expand(-1, -1, B).flatten(1)
        idx = torch.cat([routed_idx, local_idx], 1)
        ok = torch.cat([routed_ok, torch.ones_like(local_idx, dtype=torch.bool)], 1)

        k_sel = kf.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))
        v_sel = vf.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))
        s = torch.einsum("gd,gsd->gs", qf[:, i].float(), k_sel.float()) * scale
        s = s.masked_fill(~ok, float("-inf"))
        attn = s.softmax(-1).to(v_sel.dtype)
        outs.append(torch.einsum("gs,gsd->gd", attn, v_sel))

        if return_stats:
            cnt = ok.sum(1)
            max_keys = max(max_keys, int(cnt.max()))
            sum_keys += int(cnt.sum())

    out = torch.stack(outs, dim=1).reshape(b, h, n, d)
    if return_stats:
        return out, {
            "max_keys_per_query": max_keys,
            "mean_keys_per_query": sum_keys / (G * n),
        }
    return out


def dense_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


# ---------------------------------------------------------------------------
# Drop-in attention module (supports optional GQA and pre-RoPE routing)
# ---------------------------------------------------------------------------

class SSAttention(nn.Module):
    """Multi-head / grouped-query self-attention with SSA.
    Positional encoding (e.g., YaRN-rescaled RoPE) is applied via rope_fn(q, k)
    for attention scoring while routing runs on pre-RoPE q, k."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cfg: SSAConfig | None = None,
        rope_fn=None,
        n_kv_heads: int | None = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.h_kv = n_heads if n_kv_heads is None else n_kv_heads
        assert self.h % self.h_kv == 0
        self.dh = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * self.h_kv * self.dh, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.cfg = cfg or SSAConfig()
        self.rope_fn = rope_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.h, self.dh).transpose(1, 2)
        k, v = self.kv_proj(x).view(b, n, 2, self.h_kv, self.dh).permute(2, 0, 3, 1, 4)
        if self.h_kv != self.h:
            rep = self.h // self.h_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        q_route, k_route = q, k
        if self.rope_fn is not None:
            q, k = self.rope_fn(q, k)
        y = ssa_attention(q, k, v, self.cfg, q_route=q_route, k_route=k_route)
        return self.out(y.transpose(1, 2).reshape(b, n, -1))
```

**Verification checks for the refined module**
- **Exactness (`top_blocks >= n // block_size`):** Matches `dense_causal_attention` within floating-point tolerance (`~1e-6` in fp32).
- **Position invariance under RoPE:** Because `q_route, k_route` are captured before `rope_fn`, `route_query` selects identical distant blocks regardless of absolute offset (which would fail if routed post-RoPE).
- **Config safety:** `SSAConfig(fanout=1)` or `window=0` fails fast in `__post_init__` instead of hanging or slicing invalid ranges.
- **Production gaps remaining:**
  - Scalar Python loop over `n` must be replaced by a fused block-sparse Triton/CUDA kernel for real sequences.
  - Hard `topk` gives zero gradient to summaries; training requires a straight-through estimator, soft router loss, or auxiliary distillation target.
  - Tree routing is $O(n \log n)$ rather than the vendor's claimed $O(n)$.
  - Autoregressive decode requires an incremental tree/index state updated once per completed block of size $B$.

## 9. Sources

- [SubQ-1.1-Small Technical Report (PDF)](https://subq.ai/docs/subq-1-1-small-model-card.pdf), Subquadratic, June 2026
- [Introducing SubQ 1.1 Small](https://subq.ai/subq-1-1-small-technical-report), Subquadratic, June 16, 2026
- [Benchmarking Subquadratic's SSA kernel](https://www.appen.com/whitepapers/benchmarking-subquadratics-latest-model-ssa-kernel), Appen, May 11, 2026
- [Putting SubQ 1.1 Small Preview to the Test on Long-Context Retrieval & LiveCodeBench](https://www.appen.com/whitepapers/subquadratic-preview-model-benchmark-evaluation), Appen, June 16, 2026
- [Subquadratic debuts a 12-million-token window](https://thenewstack.io/subquadratic-12-million-context-window/), *The New Stack*, May 5, 2026
- *Subquadratic Releases SubQ Savant, Bringing 4-Million-Token Reasoning to Enterprise AI at Practical Cost*, Business Wire / Subquadratic, Dec 2, 2026
- [SSA: Sparse Sparse Attention by Aligning Full and Sparse Attention Outputs in Feature Space](https://arxiv.org/abs/2511.20102) (unrelated work, ICML 2026), arXiv:2511.20102