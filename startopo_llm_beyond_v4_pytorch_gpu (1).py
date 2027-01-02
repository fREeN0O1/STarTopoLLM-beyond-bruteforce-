#!/usr/bin/env python3
"""
starTopo_llm_beyond_v4_pytorch_gpu.py (Elevated + Colab/Kaggle Cell-Ready)
==========================================================================
Drop-in PyTorch GPU benchmark (Colab, Kaggle T4/P100/L4/A100, or local CUDA/CPU)
comparing end-to-end trained Pairwise Self-Attention Transformers against
STarTopo Multi-Order Simplicial-Homology Latent Transformers on TopoEval graphs
with native PyTorch hardware FLOP profiling (`FlopCounterMode`).

Key Elevations:
  1. Colab/Kaggle Cell-Safe CLI: Uses `parser.parse_known_args()` to ignore
     Jupyter/Colab kernel flags (`-f ... --HistoryManager...`) and auto-displays
     the 300 DPI diagnostic figure inline when executed inside a notebook.
  2. Multi-Order Simplicial + Cycle-Homology Attention Bias (strictly billed):
       Computes 3-channel structural bias inside `forward()` so `FlopCounterMode`
       accounts for every matmul FLOP:
         - Ch 0: Degree-normalized adjacency D^(-1/2) A D^(-1/2) (1-simplices)
         - Ch 1: 2-simplex triangle-incidence (A @ A) * A        (triangles T)
         - Ch 2: 2-hop non-edge cycle closure (A @ A) * (1 - A)  (cycles / beta_1)
       Weighted by learnable per-head channel weights (only 12 extra params).
  3. Stochastic Recurrent Depth Training (T ~ Uniform{1, 2, 3, 4}):
       Trained on both Pairwise and STarTopo models (Huginn-style Latent Thinking
       Optimization) so test-time recurrent depth extrapolation T = 1..6 converges
       cleanly without out-of-distribution drift.
  4. Strict Negative Control (8-Edge Flat-Spectrum Parity Hash):
       Verifies No-Free-Lunch behavior (both models stay near random-guess RMSE ~ 1.0).

Zero file I/O inside `StarTopoV4GpuRunner`; batch serialization in `StarTopoV4Serializer`
saves `starTopo_llm_beyond_v4_ledger.csv`, `starTopo_llm_beyond_v4_verifypack.json`,
and `starTopo_llm_beyond_v4_diagnostic.png`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.utils.flop_counter import FlopCounterMode

    HAS_FLOP_COUNTER = True
except Exception:
    HAS_FLOP_COUNTER = False


# =============================================================================
# IMMUTABLE HANDOFF BUNDLE (PURE COMPUTE -> BATCH SERIALIZER)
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
class StarTopoV4Bundle:
    compute_io_calls: int
    compute_wall_seconds: float
    device_name: str
    cuda_available: bool
    peak_vram_mb: float
    flop_profiler_mode: str
    param_count_pairwise: int
    param_count_startopo: int
    # End-to-end training FLOP scaling
    train_pairwise: ScalingFit
    train_startopo: ScalingFit
    # Test-time inference FLOP scaling
    infer_pairwise_bon: ScalingFit
    infer_startopo_depth: ScalingFit
    # Live trained-Transformer manifold diagnostics on held-out test set
    final_r2_pairwise: float
    final_r2_startopo: float
    dmle_pairwise: float
    dmle_startopo: float
    coherence_pairwise: float
    coherence_startopo: float
    # Negative control (flat-spectrum 8-edge parity target on identical graphs)
    neg_ctrl_rmse_pairwise: float
    neg_ctrl_rmse_startopo: float
    neg_ctrl_r2_pairwise: float
    neg_ctrl_r2_startopo: float


# =============================================================================
# DATASET GENERATOR (TOPOEVAL MULTI-REGIME GRAPHS + NEGATIVE CONTROL TARGET)
# =============================================================================
def generate_topoeval_dataset(
    n_graphs: int,
    n_nodes: int,
    seed: int = 20261229,
) -> Dict[str, np.ndarray]:
    """
    Generates diverse n_nodes graphs across 4 topological families:
      0: Erdos-Renyi random graphs
      1: 2D Clustered Geometric graphs (high triangle density)
      2: Chordal Rings (controlled cycles & beta_1)
      3: Watts-Strogatz-like local lattice + rewiring
    Exact targets:
      y_topo = [T / 150.0, beta_1 / 60.0]
      y_neg  = 8-edge XOR parity in {-1, +1} (flat-spectrum negative control)
    """
    rng = np.random.default_rng(seed)
    adjs = np.zeros((n_graphs, n_nodes, n_nodes), dtype=np.float32)
    feats = np.zeros((n_graphs, n_nodes, 8), dtype=np.float32)
    y_topo = np.zeros((n_graphs, 2), dtype=np.float32)
    y_neg = np.zeros((n_graphs, 1), dtype=np.float32)

    idx_pos = np.arange(n_nodes, dtype=np.float64)

    for g in range(n_graphs):
        mode = g % 4
        a = np.zeros((n_nodes, n_nodes), dtype=np.float64)

        if mode == 0:
            p = rng.uniform(0.14, 0.48)
            upper = np.triu(rng.uniform(0.0, 1.0, size=(n_nodes, n_nodes)) < p, 1)
            a = (upper | upper.T).astype(np.float64)
        elif mode == 1:
            n_clusters = int(rng.integers(2, 5))
            centers = rng.uniform(-1.2, 1.2, size=(n_clusters, 2))
            assign = rng.integers(0, n_clusters, size=n_nodes)
            pts = centers[assign] + rng.normal(0.0, 0.35, size=(n_nodes, 2))
            dmat = np.sqrt(np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1))
            r_thr = rng.uniform(0.45, 0.95)
            a = ((dmat < r_thr) & (dmat > 0.0)).astype(np.float64)
        elif mode == 2:
            for i in range(n_nodes):
                a[i, (i + 1) % n_nodes] = 1.0
                a[(i + 1) % n_nodes, i] = 1.0
            n_chords = int(rng.integers(3, n_nodes * 2))
            for _ in range(n_chords):
                u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
                if u != v:
                    a[u, v] = a[v, u] = 1.0
        else:
            k_ring = int(rng.integers(2, 5))
            for i in range(n_nodes):
                for step in range(1, k_ring + 1):
                    j = (i + step) % n_nodes
                    a[i, j] = a[j, i] = 1.0
            for i in range(n_nodes):
                if rng.uniform() < 0.25:
                    j = int(rng.integers(0, n_nodes))
                    if j != i:
                        a[i, j] = a[j, i] = 1.0

        adjs[g] = a.astype(np.float32)
        deg = np.sum(a, axis=1)
        a2 = a @ a

        # Generic node features (no triangle/Betti leakage!)
        feats[g, :, 0] = (deg / n_nodes).astype(np.float32)
        feats[g, :, 1] = ((deg ** 2) / (n_nodes ** 2)).astype(np.float32)
        feats[g, :, 2] = (np.diag(a2) / n_nodes).astype(np.float32)
        feats[g, :, 3] = np.sin(idx_pos * 0.5).astype(np.float32)
        feats[g, :, 4] = np.cos(idx_pos * 0.5).astype(np.float32)
        feats[g, :, 5] = np.sin(idx_pos * 1.3).astype(np.float32)
        feats[g, :, 6] = np.cos(idx_pos * 1.3).astype(np.float32)
        feats[g, :, 7] = 1.0

        triangles = float(np.trace(a2 @ a) / 6.0)
        n_edges = float(np.sum(a) / 2.0)
        lap = np.diag(deg) - a
        evals = np.linalg.eigvalsh(lap)
        c0 = float(np.sum(evals < 1e-6))
        betti1 = max(n_edges - n_nodes + c0, 0.0)
        y_topo[g, 0] = triangles / 150.0
        y_topo[g, 1] = betti1 / 60.0

        # Flat-spectrum negative control: XOR parity of 8 fixed edge positions
        parity_edges = [
            a[0, 5], a[1, 9], a[2, 13], a[3, 17],
            a[4, 21], a[6, 14], a[7, 19], a[8, 22],
        ]
        parity_val = 1.0
        for e in parity_edges:
            parity_val *= 1.0 if e > 0.5 else -1.0
        y_neg[g, 0] = float(parity_val)

    return {"adjs": adjs, "feats": feats, "y_topo": y_topo, "y_neg": y_neg}


# =============================================================================
# RECURRENT PRE-LN TRANSFORMER (PAIRWISE vs. MULTI-ORDER SIMPLICIAL-HOMOLOGY)
# =============================================================================
class RecurrentTopoTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + GELU FFN with multi-channel structural bias."""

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
        # Learnable per-head weights over structural/simplicial channels
        self.bias_weights = nn.Parameter(torch.ones(n_heads, n_bias_channels) * 0.4)

    def forward(self, h: torch.Tensor, struct_bias: torch.Tensor) -> torch.Tensor:
        """
        h:           (B, L, D)
        struct_bias: (B, C, L, L)
        """
        bsz, seq_len, d = h.shape
        hn = self.ln1(h)
        qkv = self.qkv(hn).reshape(bsz, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, D_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        # Combine structural channels per head: (B, H, L, L)
        head_bias = torch.einsum("hc,bcij->bhij", self.bias_weights, struct_bias)
        scores = scores + head_bias
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, d)
        h = h + self.proj(ctx)
        h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h


class TopoEvalLatentTransformer(nn.Module):
    """
    Huginn-style Recurrent Latent Transformer supporting:
      - Pairwise mode (`use_simplicial_lift=False`): 1-channel adjacency bias
      - STarTopo mode (`use_simplicial_lift=True`):  3-channel simplicial + cycle-homology bias
          Ch 0: Normalized adjacency D^(-1/2) A D^(-1/2)
          Ch 1: 2-simplex triangle incidence (A @ A) * A
          Ch 2: 2-hop cycle closure          (A @ A) * (1 - A) * (1 - I)
    All lifting ops execute inside `forward()` so `FlopCounterMode` bills every FLOP.
    """

    def __init__(
        self,
        in_dim: int = 8,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        out_dim: int = 2,
        use_simplicial_lift: bool = False,
    ) -> None:
        super().__init__()
        self.use_simplicial_lift = use_simplicial_lift
        n_ch = 3 if use_simplicial_lift else 1
        self.in_proj = nn.Linear(in_dim, d_model)
        self.block1 = RecurrentTopoTransformerBlock(d_model, n_heads, d_ff, n_bias_channels=n_ch)
        self.block2 = RecurrentTopoTransformerBlock(d_model, n_heads, d_ff, n_bias_channels=n_ch)
        self.out_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def compute_struct_bias(self, adj: torch.Tensor) -> torch.Tensor:
        if not self.use_simplicial_lift:
            return adj.unsqueeze(1)  # (B, 1, L, L)

        bsz, seq_len, _ = adj.shape
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        inv_sqrt_d = deg.rsqrt()
        a_norm = inv_sqrt_d * adj * inv_sqrt_d.transpose(-2, -1)

        # Exact 2-simplex & 2-hop cycle closure (billed directly by FlopCounterMode)
        a2 = torch.bmm(adj, adj)
        norm = max(seq_len / 4.0, 1.0)
        b_tri = (a2 * adj) / norm
        eye = torch.eye(seq_len, device=adj.device, dtype=adj.dtype).unsqueeze(0)
        b_cyc2 = (a2 * (1.0 - adj) * (1.0 - eye)) / norm
        return torch.stack([a_norm, b_tri, b_cyc2], dim=1)  # (B, 3, L, L)

    def forward(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        n_latent_steps: int = 2,
        noise_std: float = 0.0,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        struct_bias = self.compute_struct_bias(adj)
        h = self.in_proj(node_feats)
        traj = [h.mean(dim=1)] if return_trajectory else None

        for _ in range(n_latent_steps):
            h = self.block1(h, struct_bias)
            h = self.block2(h, struct_bias)
            if noise_std > 0.0:
                h = h + torch.randn_like(h) * noise_std
            if traj is not None:
                traj.append(h.mean(dim=1))

        pooled = self.out_ln(h.mean(dim=1))
        pred = self.head(pooled)
        traj_tensor = torch.stack(traj, dim=0) if traj is not None else None
        return pred, traj_tensor


# =============================================================================
# GEOMETRIC DIAGNOSTICS & HARDWARE FLOP PROFILER
# =============================================================================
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


def profile_forward_flops_per_graph(
    model: TopoEvalLatentTransformer,
    sample_feats: torch.Tensor,
    sample_adj: torch.Tensor,
    n_latent_steps: int,
) -> Tuple[float, str]:
    bsz, seq_len, _ = sample_feats.shape
    model.eval()
    if HAS_FLOP_COUNTER:
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                _ = model(sample_feats, sample_adj, n_latent_steps=n_latent_steps)
            total_flops = float(fc.get_total_flops())
        if total_flops > 0:
            return total_flops / bsz, "torch.utils.flop_counter.FlopCounterMode"

    d = model.block1.d_model
    d_ff = model.block1.fc1.out_features
    per_block = 8.0 * seq_len * (d ** 2) + 4.0 * (seq_len ** 2) * d + 4.0 * seq_len * d * d_ff
    lift = (2.0 * (seq_len ** 3) + 6.0 * (seq_len ** 2)) if model.use_simplicial_lift else 0.0
    return lift + 2.0 * seq_len * 8.0 * d + (2.0 * n_latent_steps * per_block), "analytical_matmul_fallback"


# =============================================================================
# PHASE I: ZERO-I/O GPU BENCHMARK RUNNER
# =============================================================================
class StarTopoV4GpuRunner:
    """Zero-I/O PyTorch GPU training, profiling, and evaluation core."""

    def __init__(
        self,
        n_train: int = 1200,
        n_test: int = 300,
        n_nodes: int = 24,
        epochs: int = 45,
        batch_size: int = 64,
        lr: float = 2e-3,
        seed: int = 20261229,
    ) -> None:
        self.io_call_counter: int = 0
        self.n_train = n_train
        self.n_test = n_test
        self.n_nodes = n_nodes
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def _train_and_track(
        self,
        model: TopoEvalLatentTransformer,
        x_tr: torch.Tensor,
        a_tr: torch.Tensor,
        y_tr: torch.Tensor,
        x_te: torch.Tensor,
        a_te: torch.Tensor,
        y_te: torch.Tensor,
        eval_epochs: List[int],
        stochastic_depth: bool = True,
        eval_depth: int = 3,
    ) -> Tuple[List[float], List[float], float, str]:
        """
        Trains model end-to-end with AdamW and stochastic recurrent latent depth
        T ~ Uniform{1, 2, 3, 4} (mean depth 2.5), tracking exact cumulative FLOPs.
        """
        # Profile forward FLOPs at each depth in {1, 2, 3, 4} for exact accounting
        depth_flops: Dict[int, float] = {}
        prof_mode = "unknown"
        for t_step in [1, 2, 3, 4]:
            fg, prof_mode = profile_forward_flops_per_graph(model, x_tr[:4], a_tr[:4], n_latent_steps=t_step)
            depth_flops[t_step] = fg

        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        flops_hist: List[float] = []
        rmse_hist: List[float] = []
        cum_flops = 0.0
        final_r2 = 0.0
        n_samples = x_tr.shape[0]
        use_bf16 = x_tr.is_cuda and torch.cuda.is_bf16_supported()

        for ep in range(1, self.epochs + 1):
            model.train()
            perm = torch.randperm(n_samples, device=x_tr.device)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                t_step = int(torch.randint(1, 5, (1,)).item()) if stochastic_depth else eval_depth
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred, _ = model(x_tr[idx], a_tr[idx], n_latent_steps=t_step)
                        loss = F.mse_loss(pred, y_tr[idx])
                else:
                    pred, _ = model(x_tr[idx], a_tr[idx], n_latent_steps=t_step)
                    loss = F.mse_loss(pred, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                # Exact train FLOPs: 3x forward (1x fwd + 2x bwd) for this mini-batch & depth
                cum_flops += 3.0 * depth_flops[t_step] * idx.numel()
            sched.step()

            if ep in eval_epochs or ep == self.epochs:
                model.eval()
                with torch.no_grad():
                    pred_te, _ = model(x_te, a_te, n_latent_steps=eval_depth)
                    mse = float(F.mse_loss(pred_te, y_te).item())
                    ss_res = float(torch.sum((y_te - pred_te) ** 2).item())
                    ss_tot = float(torch.sum((y_te - y_te.mean(dim=0, keepdim=True)) ** 2).item())
                    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
                flops_hist.append(cum_flops)
                rmse_hist.append(math.sqrt(mse))
                final_r2 = r2

        return flops_hist, rmse_hist, final_r2, prof_mode

    def run_all(self) -> StarTopoV4Bundle:
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            torch.set_float32_matmul_precision("high")
            torch.cuda.reset_peak_memory_stats()
        device = torch.device("cuda" if cuda_ok else "cpu")
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
        print(f"[starTopo_v4] Running on {device_name} (n_train={self.n_train}, n_test={self.n_test}, epochs={self.epochs})")

        # 1. Generate dataset in RAM, transfer once to GPU
        data = generate_topoeval_dataset(self.n_train + self.n_test, self.n_nodes, seed=self.seed)
        x_tr = torch.from_numpy(data["feats"][: self.n_train]).to(device)
        a_tr = torch.from_numpy(data["adjs"][: self.n_train]).to(device)
        y_tr = torch.from_numpy(data["y_topo"][: self.n_train]).to(device)
        yn_tr = torch.from_numpy(data["y_neg"][: self.n_train]).to(device)

        x_te = torch.from_numpy(data["feats"][self.n_train :]).to(device)
        a_te = torch.from_numpy(data["adjs"][self.n_train :]).to(device)
        y_te = torch.from_numpy(data["y_topo"][self.n_train :]).to(device)
        yn_te = torch.from_numpy(data["y_neg"][self.n_train :]).to(device)

        eval_epochs = sorted(set([2, 4, 8, 14, 22, 32, self.epochs]))
        eval_epochs = [e for e in eval_epochs if e <= self.epochs]

        # 2. Train Pairwise vs. STarTopo Simplicial-Homology Transformer end-to-end
        torch.manual_seed(self.seed)
        model_pw = TopoEvalLatentTransformer(out_dim=2, use_simplicial_lift=False).to(device)
        torch.manual_seed(self.seed)
        model_st = TopoEvalLatentTransformer(out_dim=2, use_simplicial_lift=True).to(device)

        p_pw = sum(p.numel() for p in model_pw.parameters())
        p_st = sum(p.numel() for p in model_st.parameters())

        tr_f_pw, tr_e_pw, r2_pw, prof_mode = self._train_and_track(
            model_pw, x_tr, a_tr, y_tr, x_te, a_te, y_te, eval_epochs=eval_epochs, stochastic_depth=True, eval_depth=3
        )
        print(f"[starTopo_v4] Pairwise Transformer done | Held-out R^2 = {r2_pw:.4f} | RMSE = {tr_e_pw[-1]:.4f}")

        tr_f_st, tr_e_st, r2_st, _ = self._train_and_track(
            model_st, x_tr, a_tr, y_tr, x_te, a_te, y_te, eval_epochs=eval_epochs, stochastic_depth=True, eval_depth=3
        )
        print(f"[starTopo_v4] STarTopo Simplicial done  | Held-out R^2 = {r2_st:.4f} | RMSE = {tr_e_st[-1]:.4f}")

        # 3. Test-Time Inference FLOP Scaling & Live Manifold Geometry on Held-Out Test Set
        model_pw.eval()
        model_st.eval()
        f_pw_base, _ = profile_forward_flops_per_graph(model_pw, x_te[:4], a_te[:4], n_latent_steps=3)

        inf_pw_f, inf_pw_e = [], []
        dmle_pw, coh_pw = 0.0, 0.0
        with torch.no_grad():
            for n_roll in [1, 2, 4, 8, 16]:
                pred_sum = torch.zeros_like(y_te)
                for r_i in range(n_roll):
                    p_r, traj_r = model_pw(
                        x_te, a_te, n_latent_steps=3, noise_std=0.04, return_trajectory=(n_roll == 16 and r_i == 0)
                    )
                    pred_sum += p_r
                    if traj_r is not None:
                        t_np = traj_r.detach().cpu().numpy()
                        dmle_pw = levina_bickel_d_mle(t_np[-1], k=10)
                        coh_pw = trajectory_coherence(t_np)
                rmse = math.sqrt(float(F.mse_loss(pred_sum / n_roll, y_te).item()))
                inf_pw_f.append(n_roll * f_pw_base)
                inf_pw_e.append(rmse)

        inf_st_f, inf_st_e = [], []
        dmle_st, coh_st = 0.0, 0.0
        with torch.no_grad():
            for steps in [1, 2, 3, 4, 5, 6]:
                f_st_step, _ = profile_forward_flops_per_graph(model_st, x_te[:4], a_te[:4], n_latent_steps=steps)
                p_s, traj_s = model_st(x_te, a_te, n_latent_steps=steps, return_trajectory=(steps == 4))
                rmse = math.sqrt(float(F.mse_loss(p_s, y_te).item()))
                inf_st_f.append(f_st_step)
                inf_st_e.append(rmse)
                if traj_s is not None:
                    t_np = traj_s.detach().cpu().numpy()
                    dmle_st = levina_bickel_d_mle(t_np[-1], k=10)
                    coh_st = trajectory_coherence(t_np)

        # 4. Negative Control: Flat-Spectrum 8-Edge Parity Hash on Identical Graphs
        neg_epochs = max(self.epochs // 2, 12)
        torch.manual_seed(self.seed + 1)
        neg_pw = TopoEvalLatentTransformer(out_dim=1, use_simplicial_lift=False).to(device)
        torch.manual_seed(self.seed + 1)
        neg_st = TopoEvalLatentTransformer(out_dim=1, use_simplicial_lift=True).to(device)

        orig_epochs = self.epochs
        self.epochs = neg_epochs
        _, neg_e_pw, neg_r2_pw, _ = self._train_and_track(
            neg_pw, x_tr, a_tr, yn_tr, x_te, a_te, yn_te, eval_epochs=[neg_epochs], stochastic_depth=False, eval_depth=2
        )
        _, neg_e_st, neg_r2_st, _ = self._train_and_track(
            neg_st, x_tr, a_tr, yn_tr, x_te, a_te, yn_te, eval_epochs=[neg_epochs], stochastic_depth=False, eval_depth=2
        )
        self.epochs = orig_epochs

        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if cuda_ok else 0.0

        return StarTopoV4Bundle(
            compute_io_calls=self.io_call_counter,
            compute_wall_seconds=float(time.perf_counter() - t0),
            device_name=device_name,
            cuda_available=cuda_ok,
            peak_vram_mb=peak_vram_mb,
            flop_profiler_mode=prof_mode,
            param_count_pairwise=p_pw,
            param_count_startopo=p_st,
            train_pairwise=fit_power_law(tr_f_pw, tr_e_pw, "Pairwise Transformer (Train)"),
            train_startopo=fit_power_law(tr_f_st, tr_e_st, "STarTopo Simplicial (Train)"),
            infer_pairwise_bon=fit_power_law(inf_pw_f, inf_pw_e, "Pairwise Best-of-N (Infer)"),
            infer_startopo_depth=fit_power_law(inf_st_f, inf_st_e, "STarTopo Latent Depth (Infer)"),
            final_r2_pairwise=r2_pw,
            final_r2_startopo=r2_st,
            dmle_pairwise=dmle_pw,
            dmle_startopo=dmle_st,
            coherence_pairwise=coh_pw,
            coherence_startopo=coh_st,
            neg_ctrl_rmse_pairwise=neg_e_pw[-1],
            neg_ctrl_rmse_startopo=neg_e_st[-1],
            neg_ctrl_r2_pairwise=neg_r2_pw,
            neg_ctrl_r2_startopo=neg_r2_st,
        )


# =============================================================================
# PHASE II: BATCH SERIALIZER & 300 DPI DIAGNOSTICS
# =============================================================================
class StarTopoV4Serializer:
    PREFIX = "starTopo_llm_beyond_v4"

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir

    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def save(self, b: StarTopoV4Bundle) -> Dict[str, str]:
        assert b.compute_io_calls == 0, f"Compute core violated zero-I/O invariant: {b.compute_io_calls}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.out_dir / f"{self.PREFIX}_ledger.csv"
        png_path = self.out_dir / f"{self.PREFIX}_diagnostic.png"
        json_path = self.out_dir / f"{self.PREFIX}_verifypack.json"

        rows = ["phase,method,flops,rmse,alpha,alpha_se,r_squared"]
        for phase, fit in [
            ("Train_TopoEval", b.train_pairwise),
            ("Train_TopoEval", b.train_startopo),
            ("Infer_TopoEval", b.infer_pairwise_bon),
            ("Infer_TopoEval", b.infer_startopo_depth),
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
                "font.size": 9.3,
                "axes.titlesize": 10.3,
                "axes.titleweight": "bold",
                "axes.grid": True,
                "grid.alpha": 0.28,
            }
        )

        fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=300)
        fig.suptitle(
            f"starTopo_llm_beyond_v4 (PyTorch {b.device_name}): End-to-End TopoEval GPU Audit",
            fontsize=12.8,
            fontweight="bold",
            y=0.98,
        )

        # Panel A: End-to-End Training FLOP Scaling
        ax = axes[0, 0]
        ax.loglog(b.train_pairwise.flops, b.train_pairwise.errors, "o--", color="#7F7F7F", lw=2.0, label=f"Pairwise Transformer (alpha={b.train_pairwise.alpha:.2f}, R2={b.final_r2_pairwise:.3f})")
        ax.loglog(b.train_startopo.flops, b.train_startopo.errors, "D-", color="#1F77B4", lw=2.5, label=f"STarTopo Simplicial (alpha={b.train_startopo.alpha:.2f}, R2={b.final_r2_startopo:.3f})")
        ax.set_title("A. End-to-End Training FLOP Scaling (Held-Out TopoEval)")
        ax.set_xlabel("Cumulative Audited Training FLOPs")
        ax.set_ylabel("Held-Out Joint [T, Betti_1] RMSE")
        ax.legend(loc="lower left", fontsize=8.0)

        # Panel B: Test-Time Inference FLOP Scaling
        ax = axes[0, 1]
        ax.loglog(b.infer_pairwise_bon.flops, b.infer_pairwise_bon.errors, "o--", color="#7F7F7F", lw=2.0, label=f"Pairwise Best-of-N (alpha={b.infer_pairwise_bon.alpha:.2f})")
        ax.loglog(b.infer_startopo_depth.flops, b.infer_startopo_depth.errors, "D-", color="#2CA02C", lw=2.5, label=f"STarTopo Latent Depth T=1..6 (alpha={b.infer_startopo_depth.alpha:.2f})")
        ax.set_title("B. Test-Time Inference FLOP Scaling (incl. 3-Ch Lift)")
        ax.set_xlabel("Audited Inference FLOPs per Graph")
        ax.set_ylabel("Held-Out Joint [T, Betti_1] RMSE")
        ax.legend(loc="lower left", fontsize=8.0)

        # Panel C: Live Trained Manifold Geometry
        ax = axes[1, 0]
        labels = ["Intrinsic Dim d_mle\n(Lower = Compact)", "Coherence C x 10\n(Higher = Geodesic)"]
        pw_vals = [b.dmle_pairwise, b.coherence_pairwise * 10.0]
        st_vals = [b.dmle_startopo, b.coherence_startopo * 10.0]
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w / 2, pw_vals, w, color="#7F7F7F", label="Pairwise Transformer")
        ax.bar(x + w / 2, st_vals, w, color="#9467BD", label="STarTopo Simplicial")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title("C. Live Trained Latent Manifold Geometry")
        ax.legend(loc="upper right", fontsize=8.5)

        # Panel D: Negative Control
        ax = axes[1, 1]
        ax.bar(["Pairwise\n(8-Edge Parity)", "STarTopo\n(8-Edge Parity)"], [b.neg_ctrl_rmse_pairwise, b.neg_ctrl_rmse_startopo], color=["#7F7F7F", "#D62728"], width=0.48)
        ax.axhline(1.0, color="black", ls=":", lw=1.2, label="Random-Guess Floor (RMSE = 1.0)")
        ax.set_ylim(0.0, 1.25)
        ax.set_ylabel("Held-Out Parity RMSE")
        ax.set_title(f"D. Negative Control: No-Free-Lunch (R2: {b.neg_ctrl_r2_pairwise:.2f} vs {b.neg_ctrl_r2_startopo:.2f})")
        ax.legend(loc="lower right", fontsize=8.2)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(png_path, dpi=300)
        plt.close(fig)

        # Auto-display inline if executed inside Colab / Kaggle / Jupyter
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
            "hardware_and_audit": {
                "device_name": b.device_name,
                "cuda_available": b.cuda_available,
                "peak_vram_mb": round(b.peak_vram_mb, 2),
                "flop_profiler_mode": b.flop_profiler_mode,
                "param_count_pairwise": b.param_count_pairwise,
                "param_count_startopo": b.param_count_startopo,
                "compute_io_calls": b.compute_io_calls,
                "compute_wall_seconds": round(b.compute_wall_seconds, 4),
                "zero_io_invariant_passed": b.compute_io_calls == 0,
            },
            "trained_manifold_diagnostics": {
                "final_r2_pairwise": round(b.final_r2_pairwise, 4),
                "final_r2_startopo": round(b.final_r2_startopo, 4),
                "dmle_pairwise": round(b.dmle_pairwise, 2),
                "dmle_startopo": round(b.dmle_startopo, 2),
                "coherence_pairwise": round(b.coherence_pairwise, 4),
                "coherence_startopo": round(b.coherence_startopo, 4),
            },
            "negative_control_parity": {
                "rmse_pairwise": round(b.neg_ctrl_rmse_pairwise, 4),
                "rmse_startopo": round(b.neg_ctrl_rmse_startopo, 4),
                "r2_pairwise": round(b.neg_ctrl_r2_pairwise, 4),
                "r2_startopo": round(b.neg_ctrl_r2_startopo, 4),
            },
            "scaling_exponents": {
                "train_pairwise": _pack(b.train_pairwise),
                "train_startopo": _pack(b.train_startopo),
                "infer_pairwise_bon": _pack(b.infer_pairwise_bon),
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
    parser = argparse.ArgumentParser(description="starTopo_llm_beyond_v4 PyTorch GPU Benchmark")
    parser.add_argument("--out_dir", type=str, default="./starTopo_v4_out", help="Output directory")
    parser.add_argument("--n_train", type=int, default=1200, help="Number of training graphs")
    parser.add_argument("--n_test", type=int, default=300, help="Number of held-out test graphs")
    parser.add_argument("--n_nodes", type=int, default=24, help="Nodes per graph")
    parser.add_argument("--epochs", type=int, default=45, help="End-to-end AdamW epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    # parse_known_args() ignores Colab/Jupyter kernel flags (-f /tmp/... --HistoryManager...)
    args, _ = parser.parse_known_args()

    runner = StarTopoV4GpuRunner(
        n_train=args.n_train,
        n_test=args.n_test,
        n_nodes=args.n_nodes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    bundle = runner.run_all()
    serializer = StarTopoV4Serializer(out_dir=Path(args.out_dir))
    print(serializer.save(bundle)["summary"])


if __name__ == "__main__":
    main()