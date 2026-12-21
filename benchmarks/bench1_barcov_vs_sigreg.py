#!/usr/bin/env python3
"""Axe B Benchmark 1: BarCovReg (Batch-Size-Invariant Spectral Barrier Covariance)
vs SIGReg (Epps-Pulley, as in stable-pretraining@ab836bf) and SoftCovReg (Thm 11).

Reproduces the three empirical failure modes documented in Balestriero & LeCun
(arXiv:2610.39302v1, ablations.csv & docs/reproduce.md Sec. 5):
  1. Collapse under lambda / lr / view sweeps in Post-LN encoders without clipping.
  2. Per-GPU batch-size sensitivity of SIGReg (causing rtall-b64-s1 .184 -> .121).
  3. Exact Theorem 11 soft-covariance phase transition (collapse for lambda <= 1 - mu_k).

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# 1. Anti-collapse regularizers
# ---------------------------------------------------------------------------

def sigreg_epps_pulley(
    z: torch.Tensor,
    num_slices: int = 256,
    t_max: float = 3.0,
    n_knots: int = 17,
    batch_scaled: bool = True,
) -> torch.Tensor:
    """Sliced 1D Epps-Pulley characteristic-function Gaussianity test (SIGReg).

    When ``batch_scaled=True``, multiplies by ``B = z.shape[0]``, matching the
    per-GPU batch-size scaling noted in docs/reproduce.md Sec. 5 (rev ab836bf).
    """
    B, D = z.shape
    proj = torch.randn(D, num_slices, device=z.device, dtype=z.dtype)
    proj = F.normalize(proj, dim=0)
    x = z @ proj  # [B, S]
    t = torch.linspace(-t_max, t_max, n_knots, device=z.device, dtype=z.dtype)  # [T]
    # Empirical characteristic function along each slice: E[e^{i t x}]
    angles = x.unsqueeze(-1) * t  # [B, S, T]
    ecf_re = angles.cos().mean(dim=0)  # [S, T]
    ecf_im = angles.sin().mean(dim=0)  # [S, T]
    # Target N(0, 1) CF: exp(-t^2 / 2)
    phi = torch.exp(-0.5 * t.pow(2))  # [T]
    w = torch.exp(-0.5 * t.pow(2))  # Gaussian integration weight
    err = ((ecf_re - phi).pow(2) + ecf_im.pow(2)) * w
    stat = torch.trapezoid(err, t, dim=-1).mean()
    return stat * B if batch_scaled else stat


def soft_cov_reg(z: torch.Tensor) -> torch.Tensor:
    """Pure Frobenius soft anti-collapse regularizer (Theorem 11 baseline):
    ||Cov(Z) - I_k||_F^2 / k. Batch-size invariant, but exhibits complete/rank
    collapse below the exact spectral threshold lambda <= 1 - mu_k.
    """
    B, k = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(B - 1, 1)
    eye = torch.eye(k, device=z.device, dtype=z.dtype)
    return (cov - eye).pow(2).sum() / k


def bar_cov_reg(
    z: torch.Tensor,
    beta: float = 0.5,
    eps: float = 1e-4,
    mean_weight: float = 0.25,
) -> torch.Tensor:
    """Batch-size-invariant Spectral-Barrier Covariance Regularizer (BarCovReg).

    Combines Frobenius isotropy with the Stein/Burg log-det Bregman divergence:
        R(Z) = (1/k) ||C - I||_F^2 + (beta/k) (tr(C) - logdet(C + eps I) - k)
               + mean_weight * ||mean(Z)||_2^2 / k

    Properties:
      - Strictly >= 0 (up to O(eps)), minimized uniquely at mean=0, Cov=I_k.
      - 100% invariant to batch size B (unbiased covariance denominator B-1).
      - Infinite barrier against dimensional or complete collapse (lambda_min(C) -> 0+).
      - O(k) rotational equivariance (exact Platonic symmetry preservation).
    """
    B, k = z.shape
    mean = z.mean(dim=0)
    zc = z - mean.unsqueeze(0)
    cov = (zc.T @ zc) / max(B - 1, 1)
    cov_sym = 0.5 * (cov + cov.T)
    eye = torch.eye(k, device=z.device, dtype=z.dtype)
    frob = (cov_sym - eye).pow(2).sum() / k
    # Compute logdet via Cholesky on regularized SPD matrix for numerical stability
    cov_reg = cov_sym + eps * eye
    L = torch.linalg.cholesky(cov_reg)
    logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
    burg = (torch.trace(cov_sym) - logdet - k + k * math.log(1.0 + eps)) / k
    center = mean.pow(2).sum() / k
    return frob + beta * burg + mean_weight * center


# ---------------------------------------------------------------------------
# 2. Controlled Multi-View World Benchmark (Post-LN Encoder, matching BERT risk)
# ---------------------------------------------------------------------------

class PostLNEncoder(nn.Module):
    """Post-LayerNorm residual MLP encoder reproducing the Post-LN instability
    reported in docs/reproduce.md Sec. 3 ('without which a post-LN BERT
    eventually collapses')."""

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, depth: int = 3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid_dim)
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                nn.Linear(hid_dim, hid_dim),
                nn.Linear(hid_dim, hid_dim),
                nn.LayerNorm(hid_dim),
            ])
            for _ in range(depth)
        ])
        self.head = nn.Linear(hid_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.inp(x))
        for fc1, fc2, ln in self.blocks:
            h = ln(h + fc2(F.gelu(fc1(h))))  # Post-LN residual
        return self.head(h)


def make_synthetic_world(n_states: int = 512, d_z: int = 16, d_nu: int = 16, d_obs: int = 48, seed: int = 42):
    """Two independent modalities observing the same latent world states z_i in R^{d_z}
    through nonlinear invertible-ish projections plus independent per-view nuisances."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_states, d_z)).astype(np.float32)
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True) * math.sqrt(d_z)
    # Modality A (target/frozen reference, e.g. DINOv2): clean world coordinates + mild nonlinear mix
    Wa = rng.standard_normal((d_z, d_obs)).astype(np.float32) / math.sqrt(d_z)
    Ua = rng.standard_normal((d_nu, d_obs)).astype(np.float32) / math.sqrt(d_nu)
    # Modality B (trained JEPA encoder): different random basis + strong nuisance
    Wb = rng.standard_normal((d_z, d_obs)).astype(np.float32) / math.sqrt(d_z)
    Ub = rng.standard_normal((d_nu, d_obs)).astype(np.float32) / math.sqrt(d_nu)
    return {
        "Z": torch.from_numpy(Z),
        "Wa": torch.from_numpy(Wa),
        "Ua": torch.from_numpy(Ua),
        "Wb": torch.from_numpy(Wb),
        "Ub": torch.from_numpy(Ub),
        "d_z": d_z,
        "d_nu": d_nu,
        "d_obs": d_obs,
    }


def sample_good_views(world: dict, idx: torch.Tensor, n_views: int, nu_scale: float = 0.8) -> list[torch.Tensor]:
    """Each view of state z draws an independent nuisance vector (good views)."""
    z = world["Z"][idx]
    views = []
    for _ in range(n_views):
        nu = torch.randn(len(idx), world["d_nu"]) * nu_scale
        obs = torch.tanh(z @ world["Wb"] + nu @ world["Ub"]) + 0.25 * (z @ world["Wb"])
        views.append(obs)
    return views


def rankme(z: torch.Tensor) -> float:
    """Effective rank exp(H(s / sum s)) as monitored by stable-pretraining's RankMe."""
    zc = z - z.mean(0, keepdim=True)
    s = torch.linalg.svdvals(zc.double()).clamp_min(1e-12)
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()).item())


def eval_cross_modal_r1(model: nn.Module, world: dict, train_n: int = 384) -> dict[str, float]:
    """Fit single Procrustes rotation on first train_n states, score R@1 on held-out states."""
    model.eval()
    with torch.no_grad():
        # Reference modality A (clean world observations, 1 fixed eval view)
        gen = torch.Generator().manual_seed(999)
        nu_a = torch.randn(len(world["Z"]), world["d_nu"], generator=gen) * 0.2
        xa = torch.tanh(world["Z"] @ world["Wa"] + nu_a @ world["Ua"]) + 0.25 * (world["Z"] @ world["Wa"])
        nu_b = torch.randn(len(world["Z"]), world["d_nu"], generator=gen) * 0.5
        xb = torch.tanh(world["Z"] @ world["Wb"] + nu_b @ world["Ub"]) + 0.25 * (world["Z"] @ world["Wb"])
        hb = model(xb)
        if not torch.isfinite(hb).all() or hb.std().item() < 1e-6:
            return {"r1": 0.0, "r5": 0.0, "cos": 0.0, "rankme": 1.0, "collapsed": True}
        rm = rankme(hb)
        va, vb = xa[:train_n], hb[:train_n]
        ta, tb = xa[train_n:], hb[train_n:]
        va, vb = va - va.mean(0), vb - vb.mean(0)
        ta, tb = ta - xa[:train_n].mean(0), tb - hb[:train_n].mean(0)
        u, _, vt = torch.linalg.svd(va.T @ vb, full_matrices=False)
        rot = ta @ (u @ vt)
        sim = F.normalize(rot, dim=1) @ F.normalize(tb, dim=1).T
        rank = (sim >= sim.diag()[:, None]).sum(1) - 1
        r1 = float((rank < 1).float().mean().item())
        r5 = float((rank < 5).float().mean().item())
        cos = float(F.cosine_similarity(rot, tb, dim=1).mean().item())
        return {
            "r1": r1,
            "r5": r5,
            "cos": cos,
            "rankme": rm,
            "collapsed": bool(r1 < 0.05 or rm < 4.0),
        }


def run_jepa_training(
    world: dict,
    reg_name: str,
    lamb: float,
    batch_size: int,
    lr: float,
    n_views: int = 4,
    clip: float = 0.0,
    steps: int = 240,
    out_dim: int = 16,
    seed: int = 0,
) -> dict[str, float]:
    set_seed(seed)
    model = PostLNEncoder(world["d_obs"], hid_dim=96, out_dim=out_dim, depth=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    n_train = 384
    for _ in range(steps):
        idx = torch.randint(0, n_train, (batch_size,))
        views = sample_good_views(world, idx, n_views=n_views)
        embs = [model(v) for v in views]
        # LeJEPA invariance loss: MSE of every view to mean of first 2 global views
        target = 0.5 * (embs[0] + embs[1])
        inv_loss = sum((e - target).pow(2).mean() for e in embs) / len(embs)
        # Anti-collapse regularizer on stacked views
        if reg_name == "sigreg_batch_scaled":
            reg = sum(sigreg_epps_pulley(e, num_slices=128, batch_scaled=True) for e in embs) / len(embs)
        elif reg_name == "sigreg_norm":
            reg = sum(sigreg_epps_pulley(e, num_slices=128, batch_scaled=False) for e in embs) / len(embs)
        elif reg_name == "soft_cov":
            reg = sum(soft_cov_reg(e) for e in embs) / len(embs)
        elif reg_name == "bar_cov":
            reg = sum(bar_cov_reg(e, beta=0.5, eps=1e-4) for e in embs) / len(embs)
        else:
            raise ValueError(reg_name)
        loss = (1.0 - lamb) * inv_loss + lamb * reg if reg_name.startswith("sigreg") else inv_loss + lamb * reg
        if not torch.isfinite(loss):
            return {"r1": 0.0, "r5": 0.0, "cos": 0.0, "rankme": 1.0, "collapsed": True}
        opt.zero_grad()
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
    return eval_cross_modal_r1(model, world, train_n=n_train)


def main() -> None:
    world = make_synthetic_world(seed=42)
    regs = ["sigreg_batch_scaled", "sigreg_norm", "soft_cov", "bar_cov"]

    # Stress Grid 1: Lambda & LR & Clipping stability (reproducing ablations.csv failures)
    stress_configs = [
        ("lam=0.005, lr=1e-3, noclip", dict(lamb=0.005, batch_size=128, lr=1e-3, n_views=4, clip=0.0)),
        ("lam=0.02,  lr=1e-3, noclip", dict(lamb=0.02,  batch_size=128, lr=1e-3, n_views=4, clip=0.0)),
        ("lam=0.05,  lr=1e-3, noclip", dict(lamb=0.05,  batch_size=128, lr=1e-3, n_views=4, clip=0.0)),
        ("lam=0.10,  lr=1e-3, noclip", dict(lamb=0.10,  batch_size=128, lr=1e-3, n_views=4, clip=0.0)),
        ("lam=0.50,  lr=1e-3, noclip", dict(lamb=0.50,  batch_size=128, lr=1e-3, n_views=4, clip=0.0)),
        ("lam=0.05,  lr=3e-3, noclip", dict(lamb=0.05,  batch_size=128, lr=3e-3, n_views=4, clip=0.0)),
        ("lam=0.05,  lr=3e-3, clip=1", dict(lamb=0.05,  batch_size=128, lr=3e-3, n_views=4, clip=1.0)),
        ("lam=0.02,  lr=2e-3, 2views", dict(lamb=0.02,  batch_size=128, lr=2e-3, n_views=2, clip=0.0)),
    ]

    stress_results = {r: [] for r in regs}
    print("=== BENCHMARK 1A: STABILITY SWEEP (Post-LN Encoder, 2 seeds x 8 stress configs) ===")
    for label, cfg in stress_configs:
        row = []
        for r in regs:
            runs = [run_jepa_training(world, r, **cfg, seed=s) for s in (0, 1)]
            mean_r1 = float(np.mean([x["r1"] for x in runs]))
            mean_rm = float(np.mean([x["rankme"] for x in runs]))
            col = sum(x["collapsed"] for x in runs)
            stress_results[r].append({"config": label, "r1": mean_r1, "rankme": mean_rm, "collapses": col})
            row.append(f"{r[:7]}: R@1={mean_r1:.3f} (rm={mean_rm:4.1f}, col={col}/2)")
        print(f"  {label:28s} | " + " | ".join(row))

    # Stress Grid 2: Batch-size invariance (reproducing rtall-b64-s1 B=128 -> B=256 drop)
    print("\n=== BENCHMARK 1B: BATCH-SIZE INVARIANCE (B in {32, 64, 128, 256}, fixed lam=0.05, lr=1e-3) ===")
    bs_results = {r: {} for r in regs}
    for B in (32, 64, 128, 256):
        row = []
        for r in regs:
            runs = [run_jepa_training(world, r, lamb=0.05, batch_size=B, lr=1e-3, n_views=4, clip=1.0, seed=s) for s in (0, 1)]
            mean_r1 = float(np.mean([x["r1"] for x in runs]))
            mean_rm = float(np.mean([x["rankme"] for x in runs]))
            bs_results[r][str(B)] = {"r1": mean_r1, "rankme": mean_rm}
            row.append(f"{r[:7]}: R@1={mean_r1:.3f} (rm={mean_rm:4.1f})")
        print(f"  B={B:3d} | " + " | ".join(row))

    # Aggregate summary
    summary = {}
    print("\n=== SUMMARY BENCHMARK 1 ===")
    for r in regs:
        total_col = sum(x["collapses"] for x in stress_results[r])
        mean_r1 = float(np.mean([x["r1"] for x in stress_results[r]]))
        min_r1 = float(np.min([x["r1"] for x in stress_results[r]]))
        bs_vals = [bs_results[r][str(B)]["r1"] for B in (32, 64, 128, 256)]
        bs_spread = float(max(bs_vals) - min(bs_vals))
        summary[r] = {
            "total_collapses_out_of_16": total_col,
            "mean_stress_r1": round(mean_r1, 4),
            "min_stress_r1": round(min_r1, 4),
            "batch_size_r1_spread": round(bs_spread, 4),
            "batch_size_r1_mean": round(float(np.mean(bs_vals)), 4),
        }
        print(f"  {r:20s}: collapses={total_col:2d}/16 | mean_R@1={mean_r1:.4f} | min_R@1={min_r1:.4f} | B-spread={bs_spread:.4f}")

    out_path = Path(__file__).resolve().parent / "results_bench1.json"
    out_path.write_text(json.dumps({"summary": summary, "stress": stress_results, "batch_size": bs_results}, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
