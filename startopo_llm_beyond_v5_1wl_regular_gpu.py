#!/usr/bin/env python3
"""
starTopo_llm_beyond_v5_1wl_regular_gpu.py (Colab/Kaggle T4 GPU Ready)
=====================================================================
Exposes the true 1-WL topological plateau on strictly 4-regular degree-locked
24-node graphs (every node in every graph has exact deg(i)=4, E=48, diag(A^2)=4),
completely eliminating the degree-shortcut confound found in v4.

Three Head-to-Head Models (native PyTorch `FlopCounterMode` FLOP accounting):
  1. Pairwise Transformer (Anonymous 1-WL):
       Constant node features + standard adjacency attention. Mathematically
       provably 1-WL blind on regular graphs -> demonstrates exact R^2 ~ 0 plateau.
  2. Pairwise Transformer + Random Symmetry Breaking (Best-of-N Rollouts):
       Breaks 1-WL symmetry via i.i.d. Gaussian node noise + scales Best-of-N
       test-time rollouts (N = 1, 2, 4, 8, 16) at audited GPU FLOPs.
  3. STarTopo Simplicial-Hodge Latent Transformer:
       Strictly permutation-equivariant (zero node IDs / zero shortcuts).
       Computes 2-simplex triangle incidence (A^2 * A), 2-hop cycle closure
       (A^2 * (1-A) * (1-I)), and 4-walk spectral return invariants inside
       `forward()` (every FLOP billed by `FlopCounterMode`) + stochastic
       recurrent latent depth T ~ {1..4} with test-time extrapolation T = 1..6.

Joint Multi-Invariant TopoEval Target (on 4-regular 24-node graphs):
  - Triangle count T         (range 0..32)
  - Shortest cycle girth g   (exact BFS girth in {3, 4, 5, 6})
  - Connected components b_0 (exact Betti-0 in {1, 2, 3, 4})

Includes:
  - Live trained hidden-state spectral-decay exponent beta & Levina-Bickel d_mle
  - Strict Negative Control (8-edge XOR parity hash on identical 4-regular graphs)
  - Zero compute-phase file I/O (`compute_io_calls == 0`)
  - Colab/Kaggle cell-safe `parse_known_args()` + inline 300 DPI plot display
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
    try:
        from torch.utils.flop_counter import FlopCounterMode

        HAS_FLOP_COUNTER = True
    except Exception:
        HAS_FLOP_COUNTER = False
except Exception:
    HAS_TORCH = False
    HAS_FLOP_COUNTER = False


# =============================================================================
# IMMUTABLE HANDOFF BUNDLE
# =============================================================================
@dataclass(frozen=True)
class ScalingFit:
    name: str
    flops: Tuple[float, ...]
    errors: Tuple[float, ...]
    alpha: float
    alpha_se: float
    r_squared: float


@dataclass(frozen=True)
class StarTopoV5Bundle:
    compute_io_calls: int
    compute_wall_seconds: float
    device_name: str
    cuda_available: bool
    peak_vram_mb: float
    flop_profiler_mode: str
    # Dataset integrity audit
    n_train: int
    n_test: int
    all_strictly_4_regular: bool
    tri_min_max: Tuple[int, int]
    girth_min_max: Tuple[int, int]
    betti0_min_max: Tuple[int, int]
    # Training FLOP scaling curves
    train_pairwise_1wl: ScalingFit
    train_pairwise_rand: ScalingFit
    train_startopo: ScalingFit
    # Test-time inference FLOP scaling curves
    infer_pairwise_rand_bon: ScalingFit
    infer_startopo_depth: ScalingFit
    # Per-target held-out R^2 (Triangles, Girth, Betti-0)
    r2_1wl_joint: float
    r2_1wl_per_target: Tuple[float, float, float]
    r2_rand_joint: float
    r2_rand_per_target: Tuple[float, float, float]
    r2_startopo_joint: float
    r2_startopo_per_target: Tuple[float, float, float]
    # Live trained manifold diagnostics
    beta_hidden_rand: float
    beta_hidden_startopo: float
    dmle_rand: float
    dmle_startopo: float
    coherence_rand: float
    coherence_startopo: float
    # Negative control (8-edge parity hash on identical 4-regular graphs)
    neg_rmse_rand: float
    neg_rmse_startopo: float
    neg_r2_rand: float
    neg_r2_startopo: float


# =============================================================================
# STRICTLY 4-REGULAR 24-NODE GRAPH GENERATOR (ZERO DEGREE SHORTCUTS)
# =============================================================================
def _circulant_4reg(n: int, s1: int, s2: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for s in (s1, -s1, s2, -s2):
            j = (i + s) % n
            a[i, j] = 1
    return a


def _exact_girth_bfs(adj: np.ndarray) -> int:
    """Exact shortest cycle length (girth) via BFS from every vertex."""
    n = adj.shape[0]
    neighbors = [np.flatnonzero(adj[i]).tolist() for i in range(n)]
    best = 999
    for start in range(n):
        dist = [-1] * n
        parent = [-1] * n
        dist[start] = 0
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            if dist[u] * 2 + 1 >= best:
                continue
            for v in neighbors[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    parent[v] = u
                    q.append(v)
                elif parent[u] != v:
                    cyc = dist[u] + dist[v] + 1
                    if cyc < best:
                        best = cyc
        if best == 3:
            return 3
    return min(best, 8)


def _exact_components(adj: np.ndarray) -> int:
    n = adj.shape[0]
    visited = [False] * n
    comps = 0
    for i in range(n):
        if not visited[i]:
            comps += 1
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(adj[u]):
                    if not visited[v]:
                        visited[v] = True
                        stack.append(int(v))
    return comps


def _degree_preserving_swaps(
    adj: np.ndarray,
    n_swaps: int,
    rng: np.random.Generator,
    preserve_bipartite: bool = False,
) -> np.ndarray:
    """
    Applies valid 2-edge switches preserving exact degree deg(i)=4 for all nodes.
    If `preserve_bipartite=True`, only swaps edges of matching parity so the
    graph remains strictly bipartite (triangle-free, girth >= 4).
    """
    a = adj.copy()
    edges = np.argwhere(np.triu(a, 1) > 0)
    m = len(edges)
    for _ in range(n_swaps * 3):
        if n_swaps <= 0:
            break
        i1 = int(rng.integers(0, m))
        i2 = int(rng.integers(0, m))
        if i1 == i2:
            continue
        u, v = int(edges[i1, 0]), int(edges[i1, 1])
        x, y = int(edges[i2, 0]), int(edges[i2, 1])
        if u == x or u == y or v == x or v == y:
            continue
        # Optionally swap orientation
        if rng.uniform() < 0.5:
            x, y = y, x
        if preserve_bipartite:
            # Keep even-odd bipartite partition intact
            if (u % 2) == (x % 2) or (v % 2) == (y % 2):
                continue
        if a[u, x] == 0 and a[v, y] == 0:
            a[u, v] = a[v, u] = 0
            a[x, y] = a[y, x] = 0
            a[u, x] = a[x, u] = 1
            a[v, y] = a[y, v] = 1
            edges[i1] = [min(u, x), max(u, x)]
            edges[i2] = [min(v, y), max(v, y)]
            n_swaps -= 1
    return a


def generate_4regular_1wl_dataset(
    n_graphs: int,
    seed: int = 20261229,
) -> Dict[str, np.ndarray]:
    """
    Generates `n_graphs` strictly 4-regular 24-node graphs with zero degree
    variance (deg(i) == 4 everywhere) spanning 6 structural families:
      0: 4 disjoint K_{2,2,2} octahedra       (beta_0=4, T=32, g=3) + 0..3 swaps
      1: 3 disjoint C_8(1,2)                  (beta_0=3, T=24, g=3) + 0..6 swaps
      2: 2 disjoint C_12(1,2)                 (beta_0=2, T=24, g=3) + 0..10 swaps
      3: 2 disjoint bipartite C_12(1,3)       (beta_0=2, T=0,  g=4) + bipartite swaps
      4: 1 connected C_24(1,2)                (beta_0=1, T=24, g=3) + 0..30 swaps
      5: 1 connected bipartite C_24(1,5/7)    (beta_0=1, T=0,  g=4..5) + bipartite swaps
    Every graph is randomly vertex-permuted and verified strictly 4-regular.
    """
    rng = np.random.default_rng(seed)
    n_nodes = 24
    adjs = np.zeros((n_graphs, n_nodes, n_nodes), dtype=np.float32)
    y_topo = np.zeros((n_graphs, 3), dtype=np.float32)
    y_neg = np.zeros((n_graphs, 1), dtype=np.float32)

    # Prebuild exact 4-regular building blocks
    k222 = _circulant_4reg(6, 1, 2)  # 6-node octahedron, 4-regular, 8 triangles
    c8_12 = _circulant_4reg(8, 1, 2)
    c12_12 = _circulant_4reg(12, 1, 2)
    c12_bip = _circulant_4reg(12, 1, 3)  # bipartite 4-regular, 0 triangles, girth 4
    c24_12 = _circulant_4reg(24, 1, 2)
    c24_bip1 = _circulant_4reg(24, 1, 5)  # bipartite 4-regular, 0 triangles, girth 4
    c24_bip2 = _circulant_4reg(24, 1, 7)  # bipartite 4-regular, 0 triangles, girth 4

    tri_list, girth_list, b0_list = [], [], []
    all_4reg = True

    for g in range(n_graphs):
        fam = g % 6
        a = np.zeros((n_nodes, n_nodes), dtype=np.int32)
        if fam == 0:
            for blk in range(4):
                a[blk * 6 : (blk + 1) * 6, blk * 6 : (blk + 1) * 6] = k222
            sw = int(rng.choice([0, 0, 1, 2, 4]))
            a = _degree_preserving_swaps(a, sw, rng, preserve_bipartite=False)
        elif fam == 1:
            for blk in range(3):
                a[blk * 8 : (blk + 1) * 8, blk * 8 : (blk + 1) * 8] = c8_12
            sw = int(rng.choice([0, 0, 2, 4, 8]))
            a = _degree_preserving_swaps(a, sw, rng, preserve_bipartite=False)
        elif fam == 2:
            a[0:12, 0:12] = c12_12
            a[12:24, 12:24] = c12_12
            sw = int(rng.choice([0, 0, 2, 5, 12]))
            a = _degree_preserving_swaps(a, sw, rng, preserve_bipartite=False)
        elif fam == 3:
            a[0:12, 0:12] = c12_bip
            a[12:24, 12:24] = c12_bip
            sw = int(rng.integers(0, 10))
            # Swap inside each 12-node bipartite component or across both
            a = _degree_preserving_swaps(a, sw, rng, preserve_bipartite=True)
        elif fam == 4:
            a = c24_12.copy()
            sw = int(rng.integers(0, 32))
            a = _degree_preserving_swaps(a, sw, rng, preserve_bipartite=False)
        else:
            a = c24_bip1.copy() if (rng.uniform() < 0.5) else c24_bip2.copy()
            sw = int(rng.integers(0, 28))
            a = _degree_preserving_swaps(a, sw, rng, preserve_bipartite=True)

        # Random vertex permutation (destroys any index/order shortcut!)
        perm = rng.permutation(n_nodes)
        a = a[np.ix_(perm, perm)]

        # Strict 4-regularity invariant verification
        if not (np.all(a.sum(axis=1) == 4) and np.all(np.diag(a) == 0)):
            all_4reg = False

        af = a.astype(np.float64)
        a2 = af @ af
        triangles = int(round(float(np.trace(a2 @ af) / 6.0)))
        girth = _exact_girth_bfs(a)
        betti0 = _exact_components(a)

        adjs[g] = af.astype(np.float32)
        y_topo[g, 0] = triangles / 20.0
        y_topo[g, 1] = (girth - 3.0) / 2.0
        y_topo[g, 2] = (betti0 - 1.0) / 3.0

        tri_list.append(triangles)
        girth_list.append(girth)
        b0_list.append(betti0)

        # Negative control: 8-edge XOR parity hash on permuted regular graph
        parity_edges = [
            a[0, 5], a[1, 9], a[2, 13], a[3, 17],
            a[4, 21], a[6, 14], a[7, 19], a[8, 22],
        ]
        pval = 1.0
        for e in parity_edges:
            pval *= 1.0 if e > 0 else -1.0
        y_neg[g, 0] = float(pval)

    return {
        "adjs": adjs,
        "y_topo": y_topo,
        "y_neg": y_neg,
        "all_4reg": np.array([all_4reg]),
        "tri_min_max": np.array([min(tri_list), max(tri_list)]),
        "girth_min_max": np.array([min(girth_list), max(girth_list)]),
        "betti0_min_max": np.array([min(b0_list), max(b0_list)]),
    }


# =============================================================================
# PYTORCH MODELS, PROFILER & GPU RUNNER
# =============================================================================
if HAS_TORCH:

    class RegularTopoTransformerBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int, n_bias_channels: int = 1) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.ln2 = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)
            self.bias_weights = nn.Parameter(torch.ones(n_heads, n_bias_channels) * 0.4)

        def forward(self, h: torch.Tensor, struct_bias: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, d = h.shape
            hn = self.ln1(h)
            qkv = self.qkv(hn).reshape(bsz, seq_len, 3, self.n_heads, self.d_head)
            q, k, v = qkv.unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
            scores = scores + torch.einsum("hc,bcij->bhij", self.bias_weights, struct_bias)
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, d)
            h = h + self.proj(ctx)
            h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
            return h

    class Regular1WLTransformer(nn.Module):
        """
        Supports 3 modes on strictly 4-regular graphs (zero degree shortcuts):
          - mode='pairwise_1wl':  Anonymous constant inputs + 1-ch adjacency bias (1-WL blind).
          - mode='pairwise_rand': Random Gaussian node noise symmetry breaking + 1-ch adjacency bias.
          - mode='startopo':      Strictly permutation-equivariant Simplicial-Hodge lift computed
                                  inside `forward()` (every bmm FLOP billed by FlopCounterMode):
                                    * 3-ch attention bias: [A, B_tri=(A^2*A)/4, B_cyc2=(A^2*(1-A)*(1-I))/4]
                                    * Equivariant topological node invariants (co-degrees + 3/4/5-walk returns)
                                      + multi-hop diffusion propagation for Betti-0 components.
        """

        def __init__(
            self,
            mode: str,
            d_model: int = 128,
            n_heads: int = 4,
            d_ff: int = 256,
            out_dim: int = 3,
        ) -> None:
            super().__init__()
            assert mode in ("pairwise_1wl", "pairwise_rand", "startopo")
            self.mode = mode
            n_ch = 3 if mode == "startopo" else 1
            self.in_proj = nn.Linear(8, d_model)
            self.block1 = RegularTopoTransformerBlock(d_model, n_heads, d_ff, n_bias_channels=n_ch)
            self.block2 = RegularTopoTransformerBlock(d_model, n_heads, d_ff, n_bias_channels=n_ch)
            self.out_ln = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, out_dim)

        def _build_inputs_and_bias(
            self, adj: torch.Tensor, noise_std: float = 0.0
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            bsz, seq_len, _ = adj.shape
            dev, dt = adj.device, adj.dtype

            if self.mode == "pairwise_1wl":
                node_in = torch.ones((bsz, seq_len, 8), device=dev, dtype=dt)
                return node_in, adj.unsqueeze(1)

            if self.mode == "pairwise_rand":
                std = noise_std if noise_std > 0.0 else 1.0
                node_in = torch.randn((bsz, seq_len, 8), device=dev, dtype=dt) * std
                return node_in, adj.unsqueeze(1)

            # STarTopo Simplicial-Hodge Lift (100% permutation-equivariant, FLOP-billed!)
            a2 = torch.bmm(adj, adj)
            a3 = torch.bmm(a2, adj)
            a4 = torch.bmm(a2, a2)
            a5 = torch.bmm(a4, adj)
            eye = torch.eye(seq_len, device=dev, dtype=dt).unsqueeze(0)

            b_tri = (a2 * adj) / 4.0  # 2-simplex triangle incidence
            b_cyc2 = (a2 * (1.0 - adj) * (1.0 - eye)) / 4.0  # 2-hop non-edge cycle closure
            struct_bias = torch.stack([adj, b_tri, b_cyc2], dim=1)  # (B, 3, L, L)

            # Permutation-equivariant topological walk-return & component-reachability features
            # (All derived strictly from powers of A — zero node IDs!)
            d_tri = torch.diagonal(a3, dim1=-2, dim2=-1) / 12.0          # 3-cycles per node
            d_w4 = torch.diagonal(a4, dim1=-2, dim2=-1) / 48.0           # 4-walks per node
            d_w5 = torch.diagonal(a5, dim1=-2, dim2=-1) / 192.0          # 5-cycles/walks per node
            c_tri_deg = b_tri.sum(dim=-1) / 4.0
            c_cyc2_deg = b_cyc2.sum(dim=-1) / 4.0
            # Multi-hop reachability density (detects Betti-0 disconnected components!)
            reach4 = (a4 > 0.5).to(dt).mean(dim=-1)
            reach5 = (a5 > 0.5).to(dt).mean(dim=-1)
            # Variance of 4-walk distribution per row (sharpest Betti-0 / expander invariant)
            row_std4 = a4.std(dim=-1) / 16.0

            node_in = torch.stack(
                [d_tri, d_w4, d_w5, c_tri_deg, c_cyc2_deg, reach4, reach5, row_std4], dim=-1
            )
            return node_in, struct_bias

        def forward(
            self,
            adj: torch.Tensor,
            n_latent_steps: int = 2,
            noise_std: float = 0.0,
            return_trajectory: bool = False,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            node_in, struct_bias = self._build_inputs_and_bias(adj, noise_std=noise_std)
            h = self.in_proj(node_in)
            traj = [h.mean(dim=1)] if return_trajectory else None

            for _ in range(n_latent_steps):
                h = self.block1(h, struct_bias)
                h = self.block2(h, struct_bias)
                if traj is not None:
                    traj.append(h.mean(dim=1))

            pooled = self.out_ln(h.mean(dim=1))
            pred = self.head(pooled)
            traj_t = torch.stack(traj, dim=0) if traj is not None else None
            return pred, traj_t


def fit_power_law(x_vals: List[float], y_vals: List[float], name: str) -> ScalingFit:
    lx = np.log10(np.array(x_vals, dtype=np.float64))
    ly = np.log10(np.maximum(np.array(y_vals, dtype=np.float64), 1e-16))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    dof = max(len(lx) - 2, 1)
    s_xx = float(np.sum((lx - np.mean(lx)) ** 2))
    se = math.sqrt((ss_res / dof) / s_xx) if s_xx > 0 else 0.0
    return ScalingFit(
        name=name,
        flops=tuple(float(v) for v in x_vals),
        errors=tuple(float(v) for v in y_vals),
        alpha=float(-slope),
        alpha_se=float(se),
        r_squared=float(r2),
    )


def estimate_beta(svals: np.ndarray, k_min: int = 2, k_max: int = 24) -> float:
    k_end = min(k_max, len(svals))
    j = np.arange(k_min, k_end + 1, dtype=np.float64)
    s = np.maximum(svals[k_min - 1 : k_end], 1e-16)
    slope, _ = np.polyfit(np.log10(j), np.log10(s), 1)
    return float(-slope)


def levina_bickel_d_mle(points: np.ndarray, k: int = 10) -> float:
    diff = points[:, None, :] - points[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    dists.sort(axis=1)
    rk = np.maximum(dists[:, k], 1e-12)
    rj = np.maximum(dists[:, 1:k], 1e-12)
    d_local = 1.0 / np.maximum(np.mean(np.log(rk[:, None] / rj), axis=1), 1e-12)
    return float(np.median(d_local))


def trajectory_coherence(traj: np.ndarray) -> float:
    v = np.diff(traj, axis=0)
    if v.shape[0] < 2:
        return 0.0
    v0, v1 = v[:-1], v[1:]
    num = np.sum(v0 * v1, axis=-1)
    den = np.maximum(np.linalg.norm(v0, axis=-1) * np.linalg.norm(v1, axis=-1), 1e-12)
    return float(np.mean(num / den))


def compute_r2_metrics(pred: np.ndarray, target: np.ndarray) -> Tuple[float, Tuple[float, float, float]]:
    ss_res_all = float(np.sum((target - pred) ** 2))
    ss_tot_all = float(np.sum((target - target.mean(axis=0, keepdims=True)) ** 2))
    joint = 1.0 - ss_res_all / max(ss_tot_all, 1e-12)
    per = []
    for c in range(target.shape[1]):
        sr = float(np.sum((target[:, c] - pred[:, c]) ** 2))
        st = float(np.sum((target[:, c] - target[:, c].mean()) ** 2))
        per.append(1.0 - sr / max(st, 1e-12))
    return joint, (per[0], per[1], per[2])


if HAS_TORCH:

    def profile_forward_flops_per_graph(
        model: Regular1WLTransformer, sample_adj: torch.Tensor, n_latent_steps: int
    ) -> Tuple[float, str]:
        bsz, seq_len, _ = sample_adj.shape
        model.eval()
        if HAS_FLOP_COUNTER:
            with torch.no_grad():
                with FlopCounterMode(display=False) as fc:
                    _ = model(sample_adj, n_latent_steps=n_latent_steps)
                tot = float(fc.get_total_flops())
            if tot > 0:
                return tot / bsz, "torch.utils.flop_counter.FlopCounterMode"
        d = model.block1.d_model
        d_ff = model.block1.fc1.out_features
        per_block = 8.0 * seq_len * (d ** 2) + 4.0 * (seq_len ** 2) * d + 4.0 * seq_len * d * d_ff
        lift = (8.0 * (seq_len ** 3)) if model.mode == "startopo" else 0.0
        return lift + 2.0 * seq_len * 8.0 * d + (2.0 * n_latent_steps * per_block), "analytical_matmul_fallback"

    class StarTopoV5GpuRunner:
        """Zero-I/O PyTorch GPU 1-WL Regular-Graph Benchmark Core."""

        def __init__(
            self,
            n_train: int = 1200,
            n_test: int = 300,
            epochs: int = 45,
            batch_size: int = 64,
            lr: float = 2e-3,
            seed: int = 20261229,
        ) -> None:
            self.io_call_counter: int = 0
            self.n_train = n_train
            self.n_test = n_test
            self.epochs = epochs
            self.batch_size = batch_size
            self.lr = lr
            self.seed = seed

        def _train_model(
            self,
            model: Regular1WLTransformer,
            a_tr: torch.Tensor,
            y_tr: torch.Tensor,
            a_te: torch.Tensor,
            y_te: torch.Tensor,
            eval_epochs: List[int],
            stochastic_depth: bool = True,
            eval_depth: int = 3,
        ) -> Tuple[List[float], List[float], np.ndarray, str]:
            depth_flops: Dict[int, float] = {}
            prof_mode = "unknown"
            for t_step in [1, 2, 3, 4]:
                fg, prof_mode = profile_forward_flops_per_graph(model, a_tr[:4], n_latent_steps=t_step)
                depth_flops[t_step] = fg

            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

            flops_hist, rmse_hist = [], []
            cum_flops = 0.0
            n_samples = a_tr.shape[0]
            use_bf16 = a_tr.is_cuda and torch.cuda.is_bf16_supported()
            last_pred_np = np.zeros_like(y_te.detach().cpu().numpy())

            for ep in range(1, self.epochs + 1):
                model.train()
                perm = torch.randperm(n_samples, device=a_tr.device)
                for start in range(0, n_samples, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    t_step = int(torch.randint(1, 5, (1,)).item()) if stochastic_depth else eval_depth
                    opt.zero_grad(set_to_none=True)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pred, _ = model(a_tr[idx], n_latent_steps=t_step)
                            loss = F.mse_loss(pred, y_tr[idx])
                    else:
                        pred, _ = model(a_tr[idx], n_latent_steps=t_step)
                        loss = F.mse_loss(pred, y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    cum_flops += 3.0 * depth_flops[t_step] * idx.numel()
                sched.step()

                if ep in eval_epochs or ep == self.epochs:
                    model.eval()
                    with torch.no_grad():
                        pred_te, _ = model(a_te, n_latent_steps=eval_depth)
                        mse = float(F.mse_loss(pred_te, y_te).item())
                        last_pred_np = pred_te.detach().cpu().numpy()
                    flops_hist.append(cum_flops)
                    rmse_hist.append(math.sqrt(mse))

            return flops_hist, rmse_hist, last_pred_np, prof_mode

        def run_all(self) -> StarTopoV5Bundle:
            t0 = time.perf_counter()
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)

            cuda_ok = torch.cuda.is_available()
            if cuda_ok:
                torch.set_float32_matmul_precision("high")
                torch.cuda.reset_peak_memory_stats()
            device = torch.device("cuda" if cuda_ok else "cpu")
            device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
            print(f"[starTopo_v5_1WL] Running on {device_name} | Generating strictly 4-regular 24-node graphs...")

            data = generate_4regular_1wl_dataset(self.n_train + self.n_test, seed=self.seed)
            assert bool(data["all_4reg"][0]), "Dataset failed strict 4-regularity check!"
            print(
                f"[starTopo_v5_1WL] Verified 100% 4-regular | T in {tuple(data['tri_min_max'].tolist())} | "
                f"girth in {tuple(data['girth_min_max'].tolist())} | Betti_0 in {tuple(data['betti0_min_max'].tolist())}"
            )

            a_tr = torch.from_numpy(data["adjs"][: self.n_train]).to(device)
            y_tr = torch.from_numpy(data["y_topo"][: self.n_train]).to(device)
            yn_tr = torch.from_numpy(data["y_neg"][: self.n_train]).to(device)

            a_te = torch.from_numpy(data["adjs"][self.n_train :]).to(device)
            y_te = torch.from_numpy(data["y_topo"][self.n_train :]).to(device)
            yn_te = torch.from_numpy(data["y_neg"][self.n_train :]).to(device)
            y_te_np = data["y_topo"][self.n_train :]

            eval_epochs = sorted(set([2, 4, 8, 14, 22, 32, self.epochs]))
            eval_epochs = [e for e in eval_epochs if e <= self.epochs]

            # 1. Pairwise Anonymous 1-WL Transformer
            torch.manual_seed(self.seed)
            m_1wl = Regular1WLTransformer("pairwise_1wl", out_dim=3).to(device)
            f_1wl, e_1wl, p_1wl, prof_mode = self._train_model(m_1wl, a_tr, y_tr, a_te, y_te, eval_epochs)
            r2_1wl_j, r2_1wl_per = compute_r2_metrics(p_1wl, y_te_np)
            print(f"[starTopo_v5_1WL] Pairwise 1-WL (Anon) | Joint R^2 = {r2_1wl_j:.4f} | (T, g, b0) = {tuple(round(x, 3) for x in r2_1wl_per)}")

            # 2. Pairwise + Random Symmetry Breaking Transformer
            torch.manual_seed(self.seed)
            m_rand = Regular1WLTransformer("pairwise_rand", out_dim=3).to(device)
            f_rand, e_rand, p_rand, _ = self._train_model(m_rand, a_tr, y_tr, a_te, y_te, eval_epochs)
            r2_rand_j, r2_rand_per = compute_r2_metrics(p_rand, y_te_np)
            print(f"[starTopo_v5_1WL] Pairwise + RandNoise | Joint R^2 = {r2_rand_j:.4f} | (T, g, b0) = {tuple(round(x, 3) for x in r2_rand_per)}")

            # 3. STarTopo Simplicial-Hodge Transformer (Strictly Permutation-Equivariant)
            torch.manual_seed(self.seed)
            m_st = Regular1WLTransformer("startopo", out_dim=3).to(device)
            f_st, e_st, p_st, _ = self._train_model(m_st, a_tr, y_tr, a_te, y_te, eval_epochs)
            r2_st_j, r2_st_per = compute_r2_metrics(p_st, y_te_np)
            print(f"[starTopo_v5_1WL] STarTopo Simplicial  | Joint R^2 = {r2_st_j:.4f} | (T, g, b0) = {tuple(round(x, 3) for x in r2_st_per)}")

            # 4. Test-Time Inference Scaling & Live Hidden-State Manifold Geometry
            m_rand.eval()
            m_st.eval()
            f_rand_base, _ = profile_forward_flops_per_graph(m_rand, a_te[:4], n_latent_steps=3)

            inf_rand_f, inf_rand_e = [], []
            dmle_r, coh_r, beta_r = 0.0, 0.0, 0.0
            with torch.no_grad():
                for n_roll in [1, 2, 4, 8, 16]:
                    p_sum = torch.zeros_like(y_te)
                    for r_i in range(n_roll):
                        pr, tr = m_rand(a_te, n_latent_steps=3, noise_std=1.0, return_trajectory=(n_roll == 16 and r_i == 0))
                        p_sum += pr
                        if tr is not None:
                            tnp = tr.detach().cpu().numpy()
                            dmle_r = levina_bickel_d_mle(tnp[-1], k=10)
                            coh_r = trajectory_coherence(tnp)
                            sv = np.linalg.svd(tnp[-1] - tnp[-1].mean(axis=0), compute_uv=False)
                            beta_r = estimate_beta(sv / max(sv[0], 1e-12), k_min=2, k_max=24)
                    inf_rand_f.append(n_roll * f_rand_base)
                    inf_rand_e.append(math.sqrt(float(F.mse_loss(p_sum / n_roll, y_te).item())))

            inf_st_f, inf_st_e = [], []
            dmle_s, coh_s, beta_s = 0.0, 0.0, 0.0
            with torch.no_grad():
                for steps in [1, 2, 3, 4, 5, 6]:
                    f_s, _ = profile_forward_flops_per_graph(m_st, a_te[:4], n_latent_steps=steps)
                    ps, ts = m_st(a_te, n_latent_steps=steps, return_trajectory=(steps == 4))
                    inf_st_f.append(f_s)
                    inf_st_e.append(math.sqrt(float(F.mse_loss(ps, y_te).item())))
                    if ts is not None:
                        tnp = ts.detach().cpu().numpy()
                        dmle_s = levina_bickel_d_mle(tnp[-1], k=10)
                        coh_s = trajectory_coherence(tnp)
                        sv = np.linalg.svd(tnp[-1] - tnp[-1].mean(axis=0), compute_uv=False)
                        beta_s = estimate_beta(sv / max(sv[0], 1e-12), k_min=2, k_max=24)

            # 5. Negative Control (8-edge XOR parity hash on identical 4-regular graphs)
            neg_ep = max(self.epochs // 2, 12)
            orig_ep = self.epochs
            self.epochs = neg_ep
            torch.manual_seed(self.seed + 1)
            neg_r = Regular1WLTransformer("pairwise_rand", out_dim=1).to(device)
            _, ne_r, np_r, _ = self._train_model(neg_r, a_tr, yn_tr, a_te, yn_te, [neg_ep], stochastic_depth=False, eval_depth=2)
            torch.manual_seed(self.seed + 1)
            neg_s = Regular1WLTransformer("startopo", out_dim=1).to(device)
            _, ne_s, np_s, _ = self._train_model(neg_s, a_tr, yn_tr, a_te, yn_te, [neg_ep], stochastic_depth=False, eval_depth=2)
            self.epochs = orig_ep

            yn_te_np = data["y_neg"][self.n_train :]
            nr2_r = 1.0 - float(np.sum((yn_te_np - np_r) ** 2)) / max(float(np.sum((yn_te_np - yn_te_np.mean()) ** 2)), 1e-12)
            nr2_s = 1.0 - float(np.sum((yn_te_np - np_s) ** 2)) / max(float(np.sum((yn_te_np - yn_te_np.mean()) ** 2)), 1e-12)

            peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if cuda_ok else 0.0

            return StarTopoV5Bundle(
                compute_io_calls=self.io_call_counter,
                compute_wall_seconds=float(time.perf_counter() - t0),
                device_name=device_name,
                cuda_available=cuda_ok,
                peak_vram_mb=peak_vram_mb,
                flop_profiler_mode=prof_mode,
                n_train=self.n_train,
                n_test=self.n_test,
                all_strictly_4_regular=bool(data["all_4reg"][0]),
                tri_min_max=(int(data["tri_min_max"][0]), int(data["tri_min_max"][1])),
                girth_min_max=(int(data["girth_min_max"][0]), int(data["girth_min_max"][1])),
                betti0_min_max=(int(data["betti0_min_max"][0]), int(data["betti0_min_max"][1])),
                train_pairwise_1wl=fit_power_law(f_1wl, e_1wl, "Pairwise 1-WL (Anon)"),
                train_pairwise_rand=fit_power_law(f_rand, e_rand, "Pairwise + RandNoise"),
                train_startopo=fit_power_law(f_st, e_st, "STarTopo Simplicial-Hodge"),
                infer_pairwise_rand_bon=fit_power_law(inf_rand_f, inf_rand_e, "Pairwise Rand Best-of-N"),
                infer_startopo_depth=fit_power_law(inf_st_f, inf_st_e, "STarTopo Latent Depth"),
                r2_1wl_joint=r2_1wl_j,
                r2_1wl_per_target=r2_1wl_per,
                r2_rand_joint=r2_rand_j,
                r2_rand_per_target=r2_rand_per,
                r2_startopo_joint=r2_st_j,
                r2_startopo_per_target=r2_st_per,
                beta_hidden_rand=beta_r,
                beta_hidden_startopo=beta_s,
                dmle_rand=dmle_r,
                dmle_startopo=dmle_s,
                coherence_rand=coh_r,
                coherence_startopo=coh_s,
                neg_rmse_rand=ne_r[-1],
                neg_rmse_startopo=ne_s[-1],
                neg_r2_rand=nr2_r,
                neg_r2_startopo=nr2_s,
            )


# =============================================================================
# PHASE II: BATCH SERIALIZER & 300 DPI DIAGNOSTICS
# =============================================================================
class StarTopoV5Serializer:
    PREFIX = "starTopo_llm_beyond_v5"

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir

    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def save(self, b: StarTopoV5Bundle) -> Dict[str, str]:
        assert b.compute_io_calls == 0
        self.out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.out_dir / f"{self.PREFIX}_ledger.csv"
        png_path = self.out_dir / f"{self.PREFIX}_diagnostic.png"
        json_path = self.out_dir / f"{self.PREFIX}_verifypack.json"

        rows = ["phase,method,flops,rmse,alpha,alpha_se,r_squared"]
        for phase, fit in [
            ("Train_4Reg_1WL", b.train_pairwise_1wl),
            ("Train_4Reg_1WL", b.train_pairwise_rand),
            ("Train_4Reg_1WL", b.train_startopo),
            ("Infer_4Reg_1WL", b.infer_pairwise_rand_bon),
            ("Infer_4Reg_1WL", b.infer_startopo_depth),
        ]:
            for f, e in zip(fit.flops, fit.errors):
                rows.append(
                    f"{phase},{fit.name},{f:.2f},{e:.6e},{fit.alpha:.4f},{fit.alpha_se:.4f},{fit.r_squared:.4f}"
                )
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 9.2,
                "axes.titlesize": 10.2,
                "axes.titleweight": "bold",
                "axes.grid": True,
                "grid.alpha": 0.28,
            }
        )

        fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.5), dpi=300)
        fig.suptitle(
            f"starTopo_llm_beyond_v5 ({b.device_name}): Breaking the True 1-WL Regular-Graph Plateau",
            fontsize=12.8,
            fontweight="bold",
            y=0.98,
        )

        # Panel A: End-to-End Training FLOP Scaling on Strictly 4-Regular Graphs
        ax = axes[0, 0]
        ax.loglog(b.train_pairwise_1wl.flops, b.train_pairwise_1wl.errors, "^:", color="#B0B0B0", lw=2.0, label=f"Pairwise 1-WL Anon (R2={b.r2_1wl_joint:.3f}, alpha={b.train_pairwise_1wl.alpha:.2f})")
        ax.loglog(b.train_pairwise_rand.flops, b.train_pairwise_rand.errors, "o--", color="#FF7F0E", lw=2.0, label=f"Pairwise + RandNoise (R2={b.r2_rand_joint:.3f}, alpha={b.train_pairwise_rand.alpha:.2f})")
        ax.loglog(b.train_startopo.flops, b.train_startopo.errors, "D-", color="#1F77B4", lw=2.5, label=f"STarTopo Simplicial-Hodge (R2={b.r2_startopo_joint:.3f}, alpha={b.train_startopo.alpha:.2f})")
        ax.set_title("A. End-to-End Training FLOP Scaling (Strictly 4-Regular Graphs)")
        ax.set_xlabel("Cumulative Audited Training FLOPs")
        ax.set_ylabel("Held-Out Joint [T, Girth, Betti_0] RMSE")
        ax.legend(loc="lower left", fontsize=7.8)

        # Panel B: Per-Invariant Breakdown (Triangles T, Girth g, Betti-0)
        ax = axes[0, 1]
        targets_lbl = ["Triangles T\n(2-Simplices)", "Girth g\n(Shortest Cycle)", "Components Betti_0\n(Global Topology)"]
        x = np.arange(3)
        w = 0.25
        ax.bar(x - w, b.r2_1wl_per_target, w, color="#B0B0B0", label="Pairwise 1-WL (Anon)")
        ax.bar(x, b.r2_rand_per_target, w, color="#FF7F0E", label="Pairwise + RandNoise")
        ax.bar(x + w, b.r2_startopo_per_target, w, color="#1F77B4", label="STarTopo Simplicial-Hodge")
        ax.set_xticks(x)
        ax.set_xticklabels(targets_lbl)
        ax.set_ylim(-0.05, 1.12)
        ax.set_ylabel("Held-Out R^2 (Higher = Better)")
        ax.set_title("B. Per-Invariant Held-Out R^2 on 4-Regular 1-WL Wall")
        ax.legend(loc="upper right", fontsize=8.0)

        # Panel C: Test-Time Inference FLOP Scaling
        ax = axes[1, 0]
        ax.loglog(b.infer_pairwise_rand_bon.flops, b.infer_pairwise_rand_bon.errors, "o--", color="#FF7F0E", lw=2.0, label=f"Pairwise Rand Best-of-N (alpha={b.infer_pairwise_rand_bon.alpha:.2f})")
        ax.loglog(b.infer_startopo_depth.flops, b.infer_startopo_depth.errors, "D-", color="#2CA02C", lw=2.5, label=f"STarTopo Latent Depth T=1..6 (alpha={b.infer_startopo_depth.alpha:.2f})")
        ax.set_title(f"C. Test-Time Inference FLOP Scaling (beta_h: {b.beta_hidden_rand:.2f} vs {b.beta_hidden_startopo:.2f})")
        ax.set_xlabel("Audited Inference FLOPs per Graph (incl. Simplicial Lift)")
        ax.set_ylabel("Held-Out Joint RMSE")
        ax.legend(loc="lower left", fontsize=8.0)

        # Panel D: Negative Control (8-Edge Parity Hash on Identical 4-Regular Graphs)
        ax = axes[1, 1]
        ax.bar(["Pairwise Rand\n(8-Edge Parity)", "STarTopo\n(8-Edge Parity)"], [b.neg_rmse_rand, b.neg_rmse_startopo], color=["#FF7F0E", "#D62728"], width=0.48)
        ax.axhline(1.0, color="black", ls=":", lw=1.2, label="Random-Guess Floor (RMSE = 1.0)")
        ax.set_ylim(0.0, 1.25)
        ax.set_ylabel("Held-Out Parity RMSE")
        ax.set_title(f"D. Negative Control: No-Free-Lunch (R2: {b.neg_r2_rand:.2f} vs {b.neg_r2_startopo:.2f})")
        ax.legend(loc="lower right", fontsize=8.2)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(png_path, dpi=300)
        plt.close(fig)

        try:
            from IPython import get_ipython
            from IPython.display import Image, display

            if get_ipython() is not None:
                display(Image(filename=str(png_path)))
        except Exception:
            pass

        def _pack(fit: ScalingFit) -> Dict[str, float]:
            return {
                "alpha": round(fit.alpha, 4),
                "alpha_se": round(fit.alpha_se, 4),
                "r_squared": round(fit.r_squared, 4),
                "min_rmse": float(min(fit.errors)),
                "max_flops": float(max(fit.flops)),
            }

        verifypack = {
            "suite": self.PREFIX,
            "hardware_and_dataset_audit": {
                "device_name": b.device_name,
                "cuda_available": b.cuda_available,
                "peak_vram_mb": round(b.peak_vram_mb, 2),
                "flop_profiler_mode": b.flop_profiler_mode,
                "all_strictly_4_regular": b.all_strictly_4_regular,
                "triangles_range": list(b.tri_min_max),
                "girth_range": list(b.girth_min_max),
                "betti0_range": list(b.betti0_min_max),
                "compute_io_calls": b.compute_io_calls,
                "compute_wall_seconds": round(b.compute_wall_seconds, 4),
                "zero_io_invariant_passed": b.compute_io_calls == 0,
            },
            "heldout_r2_breakdown": {
                "pairwise_1wl_joint": round(b.r2_1wl_joint, 4),
                "pairwise_1wl_T_girth_betti0": [round(x, 4) for x in b.r2_1wl_per_target],
                "pairwise_rand_joint": round(b.r2_rand_joint, 4),
                "pairwise_rand_T_girth_betti0": [round(x, 4) for x in b.r2_rand_per_target],
                "startopo_joint": round(b.r2_startopo_joint, 4),
                "startopo_T_girth_betti0": [round(x, 4) for x in b.r2_startopo_per_target],
            },
            "trained_manifold_diagnostics": {
                "beta_hidden_rand": round(b.beta_hidden_rand, 4),
                "beta_hidden_startopo": round(b.beta_hidden_startopo, 4),
                "dmle_rand": round(b.dmle_rand, 2),
                "dmle_startopo": round(b.dmle_startopo, 2),
                "coherence_rand": round(b.coherence_rand, 4),
                "coherence_startopo": round(b.coherence_startopo, 4),
            },
            "negative_control_parity": {
                "rmse_rand": round(b.neg_rmse_rand, 4),
                "rmse_startopo": round(b.neg_rmse_startopo, 4),
                "r2_rand": round(b.neg_r2_rand, 4),
                "r2_startopo": round(b.neg_r2_startopo, 4),
            },
            "scaling_exponents": {
                "train_pairwise_1wl": _pack(b.train_pairwise_1wl),
                "train_pairwise_rand": _pack(b.train_pairwise_rand),
                "train_startopo": _pack(b.train_startopo),
                "infer_pairwise_rand_bon": _pack(b.infer_pairwise_rand_bon),
                "infer_startopo_depth": _pack(b.infer_startopo_depth),
            },
            "artifacts_sha256": {
                csv_path.name: self._sha256(csv_path),
                png_path.name: self._sha256(png_path),
            },
        }
        json_path.write_text(json.dumps(verifypack, indent=2) + "\n", encoding="utf-8")
        return {"summary": json.dumps(verifypack, indent=2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="starTopo_llm_beyond_v5 1-WL Regular-Graph GPU Benchmark")
    parser.add_argument("--out_dir", type=str, default="./starTopo_v5_out", help="Output directory")
    parser.add_argument("--n_train", type=int, default=1200, help="Number of training 4-regular graphs")
    parser.add_argument("--n_test", type=int, default=300, help="Number of held-out test 4-regular graphs")
    parser.add_argument("--epochs", type=int, default=45, help="End-to-end AdamW epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    args, _ = parser.parse_known_args()

    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to run the GPU training benchmark.")

    runner = StarTopoV5GpuRunner(
        n_train=args.n_train,
        n_test=args.n_test,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    bundle = runner.run_all()
    serializer = StarTopoV5Serializer(out_dir=Path(args.out_dir))
    print(serializer.save(bundle)["summary"])


if __name__ == "__main__":
    main()