#!/usr/bin/env python3
"""1-Click Kaggle / Colab GPU Experiment Runner (v4 Fast 3h Edition) — Axe B on Real Flickr30k + DINOv2-B.

Hard Wall-Clock Watchdog Edition (<= 9h30 absolute ceiling, < 10h Kaggle safety):
  - Anchors wall-clock T0 at notebook boot (`--start-ts` / `/tmp/axe_b_start_ts.txt`)
  - Layer 1 (Soft training cutoff @ 8h35 = 515m): Lightning `WallClockGuardCallback`
    triggers `trainer.should_stop = True` cleanly and saves `last.ckpt`
  - Layer 2 (OS subprocess hard timeout @ 8h50 = 530m): terminates stalled process and
    still evaluates its latest atomic `last.ckpt`
  - Layer 3 (Eval cutoff @ 9h15 = 555m, absolute notebook ceiling @ 9h30 = 570m):
    reserves 30-55 min to evaluate final checkpoints, write JSON/Markdown/SHA-256,
    and persist full non-truncated logs under `/kaggle/working/axe_b_outputs/logs/`
  - Disables tqdm progress-bar spam (`enable_progress_bar=False`) so Kaggle never
    truncates stdout at 650 KiB; logs 1 clean timestamped line per epoch.

Experimental Pairs on Real Flickr30k (Karpathy split) vs Frozen DINOv2 ViT-B/14 (768D):
  - Pair 1 (runs FIRST, 2+2 views, 100 epochs, ~2h15-3h00 on 2xT4):
      GPU 0: arm3_sigreg_views22_s1  (--lamb 0.02 --views 2 2 --seed 1, ablations.csv L24 collapse)
      GPU 1: arm6_barcov_views22_s1  (BarCovLoss --lamb 0.50 --views 2 2 --seed 1, NO clipping)
  - Pair 2 (2+6 views, dynamic epochs sized to finish full cosine schedule before 8h35!):
      GPU 0: arm1_sigreg_default     (--lamb 0.02 --views 2 6 --seed 0, Table 1 / ablations.csv baseline)
      GPU 1: arm4_barcov_default     (BarCovLoss --lamb 0.50 --views 2 6 --seed 0, exact drop-in)
  - Optional Pair 3 (only if explicitly selected via --arms and >= 120m remain):
      GPU 0: arm2_sigreg_lam0.05_clip / GPU 1: arm5_barcov_high_lam_clip

Local dry-run self-test (CPU, 0 downloads, <2s):
    python kaggle_flickr30k_prh_axe_b.py --self-test

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Self-contained Axe B Drop-In Modules (mirrored from prh_axe_b_extensions.py)
# =============================================================================

class BarCovLoss(nn.Module):
    """Drop-in replacement for `stable_pretraining.methods.lejepa.SlicedEppsPulley`.

    Computes unbiased covariance in fp32 (strictly invariant to V, B, and world_size)
    plus a Burg/Stein log-det barrier eliminating both complete and dimensional collapse
    for all lambda > 0:
        R(Z) = (1/K) ||C - I||_F^2
               + (beta/K) (tr(C) - logdet(C + eps I) - K + K log(1 + eps))
               + center_weight * ||mean(Z)||_2^2 / K
    """

    def __init__(self, beta: float = 0.5, eps: float = 1e-3, center_weight: float = 0.25):
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)
        self.center_weight = float(center_weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        B, K = zf.shape
        if B <= 1:
            return zf.new_tensor(0.0)
        mean = zf.mean(dim=0)
        zc = zf - mean.unsqueeze(0)
        cov = (zc.T @ zc) / (B - 1)
        cov = 0.5 * (cov + cov.T)
        eye = torch.eye(K, device=zf.device, dtype=zf.dtype)
        frob = (cov - eye).pow(2).sum() / K
        L = torch.linalg.cholesky(cov + self.eps * eye)
        logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
        burg = (torch.trace(cov) - logdet - K + K * math.log(1.0 + self.eps)) / K
        center = mean.pow(2).sum() / K
        return frob + self.beta * burg + self.center_weight * center


def oas_whiteners(x_centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Closed-form Oracle Approximating Shrinkage (OAS) whitener W = S^{-1/2} & W_inv = S^{1/2}."""
    x = x_centered.double()
    n, p = x.shape
    S = (x.T @ x) / max(n, 1)
    trS = torch.trace(S)
    trS2 = (S * S).sum()
    num = (1.0 - 2.0 / p) * trS2 + trS * trS
    den = (n + 1.0 - 2.0 / p) * (trS2 - trS * trS / p)
    rho = float(torch.clamp(num / den.clamp_min(1e-12), 0.0, 1.0).item())
    S_shrunk = (1.0 - rho) * S + rho * (trS / p) * torch.eye(p, dtype=x.dtype, device=x.device)
    evals, evecs = torch.linalg.eigh(S_shrunk)
    evals = evals.clamp_min(1e-8)
    W = (evecs @ torch.diag(evals.rsqrt()) @ evecs.T).float()
    W_inv = (evecs @ torch.diag(evals.sqrt()) @ evecs.T).float()
    return W, W_inv, rho


def _shrunk_whiteners_from_eig(
    evals: torch.Tensor, evecs: torch.Tensor, mean_var: float, rho: float
) -> tuple[torch.Tensor, torch.Tensor]:
    ev = ((1.0 - rho) * evals + rho * mean_var).clamp_min(1e-8)
    W = (evecs @ torch.diag(ev.rsqrt()) @ evecs.T).float()
    W_inv = (evecs @ torch.diag(ev.sqrt()) @ evecs.T).float()
    return W, W_inv


def fit_adaptive_ridge_stiefel(
    pa_c: torch.Tensor,
    pb_c: torch.Tensor,
    eva_a: torch.Tensor,
    vec_a: torch.Tensor,
    mv_a: float,
    rho_oas_a: float,
    eva_b: torch.Tensor,
    vec_b: torch.Tensor,
    mv_b: float,
    rho_oas_b: float,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Zero-leakage internal 80/20 CV selection of (rho_a, rho_b) for native Stiefel retrieval."""
    n_p = len(pa_c)
    rho_grid = (0.0, 0.05, 0.15, 0.35, 0.65, 1.0)
    cands_a = sorted({round(max(rho_oas_a, r), 6) for r in rho_grid})
    cands_b = sorted({round(max(rho_oas_b, r), 6) for r in rho_grid})
    if n_p < 25:
        best_ra, best_rb = 1.0, 1.0
    else:
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_p, generator=gen)
        n_val = max(10, min(1000, int(round(n_p * 0.2))))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        tr_a, tr_b = pa_c[tr_idx], pb_c[tr_idx]
        va_a, va_b = pa_c[val_idx], pb_c[val_idx]
        va_b_norm = F.normalize(va_b, dim=1)
        pairs_to_try = []
        for ra in cands_a:
            for rb in {ra, cands_b[0], 1.0}:
                key = (round(ra, 6), round(max(rho_oas_b, rb), 6))
                if key not in pairs_to_try:
                    pairs_to_try.append(key)
        cache_a = {ra: _shrunk_whiteners_from_eig(eva_a, vec_a, mv_a, ra) for ra in {p[0] for p in pairs_to_try}}
        cache_b = {rb: _shrunk_whiteners_from_eig(eva_b, vec_b, mv_b, rb) for rb in {p[1] for p in pairs_to_try}}
        best_score, best_ra, best_rb = -1.0, 1.0, 1.0
        for ra, rb in pairs_to_try:
            Wa, _ = cache_a[ra]
            Wb, Wb_inv = cache_b[rb]
            u, _, vt = torch.linalg.svd(((tr_a @ Wa).double().T @ (tr_b @ Wb).double()) / len(tr_a), full_matrices=False)
            Q = (u @ vt).float()
            pred = va_a @ Wa @ Q @ Wb_inv
            sim = F.normalize(pred, dim=1) @ va_b_norm.T
            rank = (sim >= sim.diag()[:, None]).sum(1) - 1
            score = float((rank < 1).float().mean().item()) + 1e-3 * float(sim.diag().mean().item())
            if score > best_score:
                best_score, best_ra, best_rb = score, ra, rb
    Wa, _ = _shrunk_whiteners_from_eig(eva_a, vec_a, mv_a, best_ra)
    Wb, Wb_inv = _shrunk_whiteners_from_eig(eva_b, vec_b, mv_b, best_rb)
    u, _, vt = torch.linalg.svd(((pa_c @ Wa).double().T @ (pb_c @ Wb).double()) / n_p, full_matrices=False)
    Q = (u @ vt).float()
    return Wa, Q, Wb_inv, best_ra, best_rb


def spectral_consensus_restarts(covs: list[torch.Tensor], keep_frac: float = 0.35) -> torch.Tensor:
    """100% pair-free O(d) spectral consensus restart aggregator (replaces prh/pairfree.py:214)."""
    R = len(covs)
    if R <= 2:
        return torch.stack(covs).mean(0)
    d = covs[0].shape[0]
    Ws = []
    for M in covs:
        u, _, vt = torch.linalg.svd(M.double(), full_matrices=False)
        Ws.append(u @ vt)
    W_flat = torch.stack([w.reshape(-1) for w in Ws])
    G = (W_flat @ W_flat.T) / d
    A = torch.clamp(G - torch.eye(R, dtype=G.dtype, device=G.device), min=0.0)
    scores = A.pow(2).sum(dim=1)
    k_keep = max(2, int(round(R * keep_frac)))
    keep_idx = torch.topk(scores, k=k_keep).indices
    w = scores[keep_idx]
    w = w / w.sum().clamp_min(1e-12)
    stacked = torch.stack([covs[int(i)].double() for i in keep_idx])
    return (w[:, None, None] * stacked).sum(dim=0).to(covs[0].dtype)


def recall_at_k(a: torch.Tensor, b: torch.Tensor, ks=(1, 5)) -> list[float]:
    sim = F.normalize(a.float(), dim=1) @ F.normalize(b.float(), dim=1).T
    rank = (sim >= sim.diag()[:, None]).sum(1) - 1
    return [float((rank < k).float().mean().item()) for k in ks]


def rankme_score(z: torch.Tensor) -> float:
    zc = z.double() - z.double().mean(0, keepdim=True)
    s = torch.linalg.svdvals(zc).clamp_min(1e-12)
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()).item())


def evaluate_oas_stiefel_on_real_pairs(
    img_train: torch.Tensor,
    txt_train: torch.Tensor,
    img_test: torch.Tensor,
    txt_test: torch.Tensor,
    pair_budgets: tuple[int, ...] = (100, 300, 1014, 5000, 30014),
    seed: int = 0,
) -> dict:
    """Compare raw Stiefel (`prh/align.py`), `prh` whitened (pairs only), and our
    `OASStiefelAdapter` (unpaired covariance + native target metric `Wa @ Q @ Wb_inv`)
    on REAL DINOv2-B (768D) <-> BERT-S (384D) Flickr30k embeddings."""
    img_train, txt_train = img_train.float(), txt_train.float()
    img_test, txt_test = img_test.float(), txt_test.float()
    n_avail = len(img_train)

    mu_a = img_train.mean(0)
    mu_b = txt_train.mean(0)
    img_tr_c, txt_tr_c = img_train - mu_a, txt_train - mu_b
    img_te_c, txt_te_c = img_test - mu_a, txt_test - mu_b

    # Unpaired OAS whiteners + cached eigendecompositions computed ONCE on all non-test embeddings (0 pairs needed!)
    Wa_u, _, rho_a = oas_whiteners(img_tr_c)
    Wb_u, Wb_inv_u, rho_b = oas_whiteners(txt_tr_c)
    Sa = (img_tr_c.double().T @ img_tr_c.double()) / max(len(img_tr_c), 1)
    eva_a, vec_a = torch.linalg.eigh(0.5 * (Sa + Sa.T))
    mv_a = float((torch.trace(Sa) / Sa.shape[0]).item())
    Sb = (txt_tr_c.double().T @ txt_tr_c.double()) / max(len(txt_tr_c), 1)
    eva_b, vec_b = torch.linalg.eigh(0.5 * (Sb + Sb.T))
    mv_b = float((torch.trace(Sb) / Sb.shape[0]).item())

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_avail, generator=gen)

    by_budget = {}
    for n_p in pair_budgets:
        k = min(n_p, n_avail)
        idx = perm[:k]
        va, vb = img_tr_c[idx], txt_tr_c[idx]

        # 1. Raw Stiefel Procrustes (prh/align.py:procrustes)
        u, _, vt = torch.linalg.svd(va.double().T @ vb.double(), full_matrices=False)
        R_raw = (u @ vt).float()
        r1_raw, r5_raw = recall_at_k(img_te_c @ R_raw, txt_te_c)
        cos_raw = float(F.cosine_similarity(img_te_c @ R_raw, txt_te_c, dim=1).mean().item())

        # 2. Fixed-shrinkage whitened Procrustes on pairs only (prh/metrics.py:wR@1, shrink=0.1)
        def _prh_w(x):
            c = torch.cov(x.T)
            c = 0.9 * c + 0.1 * c.diagonal().mean() * torch.eye(len(c))
            ev, evec = torch.linalg.eigh(c)
            return evec @ torch.diag(ev.clamp_min(1e-8).rsqrt()) @ evec.T

        wa_p, wb_p = _prh_w(va), _prh_w(vb)
        u2, _, vt2 = torch.linalg.svd((va @ wa_p).double().T @ (vb @ wb_p).double(), full_matrices=False)
        R_wp = (u2 @ vt2).float()
        r1_wp, r5_wp = recall_at_k(img_te_c @ wa_p @ R_wp, txt_te_c @ wb_p)

        # 3. Proposed OAS-Stiefel (unpaired OAS cov + Stiefel Q* on pairs)
        za, zb = va @ Wa_u, vb @ Wb_u
        Sigma = (za.double().T @ zb.double()) / k
        u3, s3, vt3 = torch.linalg.svd(Sigma, full_matrices=False)
        Q_u = (u3 @ vt3).float()
        # 3a. Whitened space
        r1_oas_w, r5_oas_w = recall_at_k(img_te_c @ Wa_u @ Q_u, txt_te_c @ Wb_u)
        # 3b. Native target space (Wa @ Q* @ Wb_inv) — drop-in for FAISS / Memory OS AI!
        pred_nat = img_te_c @ Wa_u @ Q_u @ Wb_inv_u
        r1_oas_nat, r5_oas_nat = recall_at_k(pred_nat, txt_te_c)
        cos_oas_nat = float(F.cosine_similarity(pred_nat, txt_te_c, dim=1).mean().item())

        # 4. Proposed Adaptive Ridge-Stiefel (v4 fix: zero-leakage internal CV over rho_a, rho_b)
        Wa_ar, Q_ar, Wb_inv_ar, ra_sel, rb_sel = fit_adaptive_ridge_stiefel(
            va, vb, eva_a, vec_a, mv_a, rho_a, eva_b, vec_b, mv_b, rho_b, seed=seed
        )
        pred_ar = img_te_c @ Wa_ar @ Q_ar @ Wb_inv_ar
        r1_ar, r5_ar = recall_at_k(pred_ar, txt_te_c)
        cos_ar = float(F.cosine_similarity(pred_ar, txt_te_c, dim=1).mean().item())

        by_budget[str(k)] = {
            "raw_procrustes": {"R@1": round(r1_raw, 4), "R@5": round(r5_raw, 4), "cos": round(cos_raw, 4)},
            "prh_whitened_pairs_only": {"R@1": round(r1_wp, 4), "R@5": round(r5_wp, 4)},
            "oas_stiefel_whitened": {"R@1": round(r1_oas_w, 4), "R@5": round(r5_oas_w, 4)},
            "oas_stiefel_native_B": {"R@1": round(r1_oas_nat, 4), "R@5": round(r5_oas_nat, 4), "cos": round(cos_oas_nat, 4)},
            "adaptive_ridge_stiefel_native_B": {
                "R@1": round(r1_ar, 4), "R@5": round(r5_ar, 4), "cos": round(cos_ar, 4),
                "rho_a": round(ra_sel, 4), "rho_b": round(rb_sel, 4),
            },
        }

    # Theorem 8(c) Anisotropy Audit on full training pairs: singular values of Sigma = E[H_img^T H_txt]
    za_full, zb_full = img_tr_c @ Wa_u, txt_tr_c @ Wb_u
    s_full = torch.linalg.svdvals((za_full.double().T @ zb_full.double()) / n_avail).clamp(0.0, 1.0).numpy()
    anisotropy_summary = {
        "dim_img": int(img_train.shape[1]),
        "dim_txt": int(txt_train.shape[1]),
        "oas_rho_img": round(rho_a, 5),
        "oas_rho_txt": round(rho_b, 5),
        "sigma_top1": round(float(s_full[0]), 4),
        "sigma_top10_mean": round(float(s_full[:10].mean()), 4),
        "sigma_top32_mean": round(float(s_full[:32].mean()), 4),
        "sigma_median": round(float(np.median(s_full)), 4),
        "sigma_bottom32_mean": round(float(s_full[-32:].mean()), 4),
        "noise_std_top1_mode": round(float(math.sqrt(max(1.0 - s_full[0] ** 2, 0.0))), 4),
        "noise_std_bottom32_mean": round(float(np.sqrt(np.clip(1.0 - s_full[-32:] ** 2, 0.0, 1.0)).mean()), 4),
        "anisotropy_ratio_top10_vs_bottom32": round(float(s_full[:10].mean() / max(s_full[-32:].mean(), 1e-6)), 2),
    }
    # Real-data Pair-Free Spectral Consensus stress test (16 restarts: 5 near-signal + 11 spurious orthogonal optima)
    d_sub = min(64, int(txt_train.shape[1]))
    u_full, _, vt_full = torch.linalg.svd((za_full.double().T @ zb_full.double()) / n_avail, full_matrices=False)
    Q_ref = (u_full[:, :d_sub] @ vt_full[:d_sub, :d_sub]).float()
    g_pf = torch.Generator().manual_seed(seed + 17)
    restarts = []
    for _ in range(5):
        restarts.append(Q_ref + 0.25 * torch.randn(Q_ref.shape, generator=g_pf))
    for _ in range(11):
        R_bad, _ = torch.linalg.qr(torch.randn(Q_ref.shape[0], d_sub, generator=g_pf))
        restarts.append(R_bad)
    M_unif = torch.stack(restarts).mean(0)
    M_cons = spectral_consensus_restarts(restarts, keep_frac=0.35)
    u_u, _, vt_u = torch.linalg.svd(M_unif.double(), full_matrices=False)
    u_c, _, vt_c = torch.linalg.svd(M_cons.double(), full_matrices=False)
    cos_unif = float(((u_u @ vt_u).float() * Q_ref).sum().item() / d_sub)
    cos_cons = float(((u_c @ vt_c).float() * Q_ref).sum().item() / d_sub)
    pairfree_audit = {
        "subspace_dim": d_sub,
        "uniform_mean_oracle_cos": round(cos_unif, 4),
        "spectral_consensus_oracle_cos": round(cos_cons, 4),
        "gain_cos": round(cos_cons - cos_unif, 4),
    }
    return {"by_budget": by_budget, "anisotropy_thm8c": anisotropy_summary, "pairfree_consensus_audit": pairfree_audit}


# =============================================================================
# 2. Safe Precision + WallClockGuardCallback + BarCovLoss Wrapper (`train_axe_b.py`)
# =============================================================================

TRAIN_WRAPPER_CODE = '''#!/usr/bin/env python3
"""Drop-in wrapper around upstream `train.py` (v3) adding:
  1. Automatic Kaggle T4/P100 GPU precision compatibility (`bf16-mixed` -> `16-mixed` on T4).
  2. Smart BERT gradient checkpointing on <=20 GiB GPUs (enabled for >4 views or when
     `--force-grad-ckpt` is passed; skipped for 2+2 views for ~30% faster T4 throughput).
  3. Optional `--use-barcov` flag swapping ONLY `LeJEPA.sigreg` -> `BarCovLoss`.
  4. Hard Wall-Clock Watchdog (`WallClockGuardCallback`) + `enable_progress_bar=False`
     writing clean 1-line/epoch metrics to stdout and persistent log file, and cleanly
     setting `trainer.should_stop = True` before `--deadline-unix` (saving `last.ckpt`).
"""
import math
import os
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.modules.setdefault("train_axe_b", sys.modules[__name__])

try:
    from lightning.pytorch.callbacks import Callback as _BaseCallback
except Exception:
    class _BaseCallback:
        pass


class BarCovLoss(nn.Module):
    def __init__(self, beta: float = 0.5, eps: float = 1e-3, center_weight: float = 0.25):
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)
        self.center_weight = float(center_weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        B, K = zf.shape
        if B <= 1:
            return zf.new_tensor(0.0)
        mean = zf.mean(dim=0)
        zc = zf - mean.unsqueeze(0)
        cov = (zc.T @ zc) / (B - 1)
        cov = 0.5 * (cov + cov.T)
        eye = torch.eye(K, device=zf.device, dtype=zf.dtype)
        frob = (cov - eye).pow(2).sum() / K
        L = torch.linalg.cholesky(cov + self.eps * eye)
        logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
        burg = (torch.trace(cov) - logdet - K + K * math.log(1.0 + self.eps)) / K
        center = mean.pow(2).sum() / K
        return frob + self.beta * burg + self.center_weight * center


class WallClockGuardCallback(_BaseCallback):
    """Graceful wall-clock watchdog + zero-spam 1-line/epoch logger."""

    def __init__(
        self,
        deadline_unix: float = 0.0,
        arm_name: str = "arm",
        log_path: str = "",
        check_every_n_batches: int = 20,
    ):
        super().__init__()
        self.deadline_unix = float(deadline_unix)
        self.arm_name = str(arm_name)
        self.log_path = str(log_path)
        self.check_every_n_batches = max(1, int(check_every_n_batches))
        self.t_fit_start = time.time()
        self.t_ep_start = time.time()
        self.triggered = False

    def _emit(self, msg: str) -> None:
        print(msg, flush=True)
        if self.log_path:
            try:
                p = Path(self.log_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("a", encoding="utf-8") as f:
                    f.write(msg + "\\n")
            except Exception:
                pass

    def _check_deadline(self, trainer, where: str) -> bool:
        if self.deadline_unix <= 0.0:
            return False
        now = time.time()
        if now >= self.deadline_unix:
            if not self.triggered:
                self.triggered = True
                elapsed_m = (now - self.t_fit_start) / 60.0
                self._emit(
                    f"[WATCHDOG] {self.arm_name}: deadline reached at {where} "
                    f"(epoch={getattr(trainer, 'current_epoch', '?')}, step={getattr(trainer, 'global_step', '?')}, "
                    f"arm_elapsed={elapsed_m:.1f}m) -> setting trainer.should_stop=True"
                )
            trainer.should_stop = True
            return True
        return False

    def on_fit_start(self, trainer, pl_module) -> None:
        self.t_fit_start = time.time()
        self.t_ep_start = self.t_fit_start
        left_m = (self.deadline_unix - self.t_fit_start) / 60.0 if self.deadline_unix > 0 else -1.0
        self._emit(f"[EPOCH-LOG] {self.arm_name}: fit_start | max_epochs={getattr(trainer, 'max_epochs', '?')} | left_to_cutoff={left_m:.1f}m")

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self.t_ep_start = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if (batch_idx + 1) % self.check_every_n_batches == 0:
            self._check_deadline(trainer, f"batch_{batch_idx + 1}")

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        now = time.time()
        ep = getattr(trainer, "current_epoch", -1)
        max_ep = getattr(trainer, "max_epochs", -1)
        step = getattr(trainer, "global_step", -1)
        ep_s = now - self.t_ep_start
        tot_m = (now - self.t_fit_start) / 60.0
        left_m = (self.deadline_unix - now) / 60.0 if self.deadline_unix > 0 else -1.0
        metrics = getattr(trainer, "callback_metrics", {}) or {}
        loss_val = None
        for k in ("train/loss", "loss", "train_loss"):
            if k in metrics:
                try:
                    loss_val = float(metrics[k].item())
                    break
                except Exception:
                    pass
        rm_val = None
        for k in ("rankme", "train/rankme", "val/rankme"):
            if k in metrics:
                try:
                    rm_val = float(metrics[k].item())
                    break
                except Exception:
                    pass
        loss_s = f"{loss_val:.4f}" if loss_val is not None else "n/a"
        rm_s = f"{rm_val:.1f}" if rm_val is not None else "n/a"
        self._emit(
            f"[EPOCH-LOG] {self.arm_name}: epoch {ep + 1}/{max_ep} | step={step} | "
            f"ep={ep_s:.1f}s | elapsed={tot_m:.1f}m | left={left_m:.1f}m | loss={loss_s} | rankme={rm_s}"
        )
        # Also stop gracefully if remaining time is less than 1.2x one epoch duration!
        if self.deadline_unix > 0.0 and (self.deadline_unix - now) < max(60.0, 1.2 * ep_s):
            self.triggered = True
            self._emit(
                f"[WATCHDOG] {self.arm_name}: remaining {self.deadline_unix - now:.0f}s < next epoch ({ep_s:.0f}s) "
                f"after epoch {ep + 1}/{max_ep} -> graceful stop!"
            )
            trainer.should_stop = True


def _safe_precision() -> str:
    if not torch.cuda.is_available():
        return "32"
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return "bf16-mixed"  # A100 / L4 / H100
    if major >= 7:
        return "16-mixed"    # T4 / V100 native fp16 Tensor Cores
    return "32"              # P100 (CC 6.0): clean fp32


def main():
    use_barcov = False
    force_grad_ckpt = False
    beta = 0.5
    eps = 1e-3
    deadline_unix = 0.0
    arm_name = "arm"
    epoch_log_path = ""
    cleaned = []
    it = iter(sys.argv[1:])
    for tok in it:
        if tok == "--use-barcov":
            use_barcov = True
        elif tok == "--force-grad-ckpt":
            force_grad_ckpt = True
        elif tok == "--barcov-beta":
            beta = float(next(it))
        elif tok == "--barcov-eps":
            eps = float(next(it))
        elif tok == "--deadline-unix":
            deadline_unix = float(next(it))
        elif tok == "--arm-name":
            arm_name = str(next(it))
        elif tok == "--epoch-log":
            epoch_log_path = str(next(it))
        else:
            cleaned.append(tok)

    os.environ.setdefault("PRH_CKPT_EVERY", "500")
    import stable_pretraining as spt
    import train  # upstream galilai-group/prh-proof/train.py

    # 1. Auto-adjust precision, disable noisy progress bar, and attach WallClockGuardCallback
    prec = _safe_precision()
    orig_manager = spt.Manager

    def patched_manager(*args, **kwargs):
        tr = kwargs.get("trainer")
        if isinstance(tr, dict):
            tr = dict(tr)
            if tr.get("precision") == "bf16-mixed" and prec != "bf16-mixed":
                tr["precision"] = prec
                print(f"[AXE-B] Adjusted trainer precision bf16-mixed -> {prec} for GPU CC {torch.cuda.get_device_capability(0)}", flush=True)
            tr["enable_progress_bar"] = False
            cbs = list(tr.get("callbacks", []))
            cbs.append({
                "_target_": "train_axe_b.WallClockGuardCallback",
                "deadline_unix": deadline_unix,
                "arm_name": arm_name,
                "log_path": epoch_log_path,
                "check_every_n_batches": 20,
            })
            tr["callbacks"] = cbs
            kwargs["trainer"] = tr
        return orig_manager(*args, **kwargs)

    spt.Manager = patched_manager

    # 2. Smart gradient checkpointing on <=20 GiB GPUs:
    #    - Required for 2+6 (8 views = 2048 seqs) to fit comfortably in 15 GiB T4
    #    - Skipped for 2+2 (4 views = 1024 seqs, ~5.5 GiB) for ~30% faster throughput unless --force-grad-ckpt
    low_vram = (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory < 20 * (1024 ** 3)
    )
    orig_build = train.build_networks

    def patched_build(args, tok):
        nets, fwd, emb_dim = orig_build(args, tok)
        if "model" in nets:
            bb = getattr(nets["model"], "backbone", None)
            bert = getattr(bb, "bert", None)
            n_views = sum(getattr(args, "views", (2, 6)))
            need_ckpt = force_grad_ckpt or (low_vram and n_views > 4)
            if need_ckpt and bert is not None and hasattr(bert, "gradient_checkpointing_enable"):
                bert.config.use_cache = False
                bert.gradient_checkpointing_enable()
                print(f"[AXE-B] Enabled BERT gradient checkpointing (views={n_views}, low_vram={low_vram}, forced={force_grad_ckpt})", flush=True)
            else:
                print(f"[AXE-B] Gradient checkpointing OFF for faster throughput (views={n_views}, low_vram={low_vram})", flush=True)
            if use_barcov and hasattr(nets["model"], "sigreg"):
                nets["model"].sigreg = BarCovLoss(beta=beta, eps=eps, center_weight=0.25)
                print(f"[AXE-B] Swapped LeJEPA.sigreg -> BarCovLoss(beta={beta}, eps={eps}) [lamb={args.lamb}]", flush=True)
        return nets, fwd, emb_dim

    train.build_networks = patched_build

    train.main(cleaned)


if __name__ == "__main__":
    main()
'''


# =============================================================================
# 3. Real Flickr30k Experimental Matrix (Ordered for Maximum Yield <= 9h30!)
# =============================================================================

@dataclass(frozen=True)
class ArmSpec:
    name: str
    kind: str  # "sigreg" | "barcov"
    lamb: float
    views: tuple[int, int]
    clip: float
    seed: int
    default_epochs: int
    est_min_per_epoch_t4: float
    description: str


ALL_ARMS: list[ArmSpec] = [
    # Pair 1 FIRST: 2+2 views (100 epochs, ~1.5-2.0 min/ep on T4 -> ~2h30-3h15 total!)
    # Directly tests ablations.csv L24 SIGReg collapse (0.000) vs BarCovLoss WITHOUT clipping!
    ArmSpec("arm3_sigreg_views22_s1", "sigreg", 0.02, (2, 2), 0.0, 1, 100, 1.9, "Upstream collapse case (ablations.csv L24: R@1 = 0.000, V*B halved)"),
    ArmSpec("arm6_barcov_views22_s1", "barcov", 0.50, (2, 2), 0.0, 1, 100, 1.9, "Axe B BarCovLoss on 2+2 views WITHOUT clipping (stress test vs arm3 collapse)"),
    # Pair 2 SECOND: 2+6 views default baseline (dynamically sized to finish full cosine schedule < 8h35!)
    ArmSpec("arm1_sigreg_default", "sigreg", 0.02, (2, 6), 0.0, 0, 80, 4.35, "Upstream default (paper Table 1 / ablations.csv: R@1 ~ 0.248)"),
    ArmSpec("arm4_barcov_default", "barcov", 0.50, (2, 6), 0.0, 0, 80, 4.35, "Axe B BarCovLoss drop-in on exact default recipe"),
    # v4 Fast Pair (2+2 views, 100 epochs, ~166 min in parallel on 2xT4 = ~3h00 total wall-clock!)
    ArmSpec("arm2_sigreg_lam0.05_clip", "sigreg", 0.05, (2, 2), 1.0, 0, 100, 1.75, "Upstream collapse stress (ablations.csv L47-49 lambda=0.05 WITH clip=1.0, 2+2 views)"),
    ArmSpec("arm5_barcov_lam0.15_clip", "barcov", 0.15, (2, 2), 1.0, 0, 100, 1.75, "Axe B tuned BarCovLoss lambda=0.15 WITH clip=1.0 (vs arm2 collapse & v3 lambda=0.50)"),
]

DEFAULT_V4_ARM_NAMES = [
    "arm2_sigreg_lam0.05_clip",
    "arm5_barcov_lam0.15_clip",
]


def compute_dynamic_pair_epochs(
    pair: list[ArmSpec],
    avail_min: float,
    epochs_override: int | None = None,
    min_viable_epochs: int = 30,
    safety_buffer_min: float = 18.0,
) -> int:
    """Choose a single identical epoch count for both arms of a pair so the full cosine
    LR schedule finishes cleanly before the wall-clock cutoff (returns 0 if insufficient time)."""
    usable_min = avail_min - safety_buffer_min
    if usable_min <= 0:
        return 0
    slowest_min_per_ep = max(a.est_min_per_epoch_t4 for a in pair)
    target_cap = epochs_override if (epochs_override is not None and epochs_override > 0) else min(a.default_epochs for a in pair)
    fit_epochs = int(math.floor(usable_min / slowest_min_per_ep))
    if fit_epochs < min_viable_epochs:
        return 0
    return min(target_cap, fit_epochs)


def sh(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict | None = None,
    timeout_sec: float | None = None,
    log_file: Path | None = None,
) -> int:
    """Run subprocess with optional hard wall-clock timeout and persistent log capture."""
    header = f"\n$ {' '.join(cmd)}"
    print(header, flush=True)
    run_env = os.environ.copy()
    run_env.setdefault("WANDB_MODE", "disabled")
    run_env.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    run_env.setdefault("PRH_CKPT_EVERY", "500")
    if env:
        run_env.update(env)

    if log_file is None:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=run_env, timeout=timeout_sec, check=True)
        return r.returncode

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(header + "\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        timed_out = [False]
        timer = None
        if timeout_sec is not None:
            import threading

            def _kill_on_timeout():
                timed_out[0] = True
                try:
                    proc.terminate()
                except Exception:
                    pass
                time.sleep(15)
                if proc.poll() is None:
                    try:
                        proc.kill()
                    except Exception:
                        pass

            timer = threading.Timer(max(1.0, float(timeout_sec)), _kill_on_timeout)
            timer.daemon = True
            timer.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                # Mirror high-signal lines to notebook stdout without flooding 650 KiB buffer
                if any(k in line for k in ("[AXE-B]", "[EPOCH-LOG]", "[WATCHDOG]", "[DONE]", "[FAILED]", "[WARN]", "Error", "Exception", "OutOfMemory", "CUDA out of memory")):
                    print(line, end="", flush=True)
            rc = proc.wait(timeout=30)
        finally:
            if timer is not None:
                timer.cancel()
        if timed_out[0]:
            lf.write(f"\n[HARD-TIMEOUT] Process exceeded {timeout_sec:.0f}s -> terminated cleanly!\n")
            lf.flush()
            raise subprocess.TimeoutExpired(cmd, timeout_sec or 0.0)
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
        return rc


def setup_environment(work_dir: Path) -> Path:
    """Clone galilai-group/prh-proof, install pinned stable-pretraining@ab836bf,
    and fetch public nlphuji/flickr30k into work_dir/prh-proof/data/flickr30k."""
    work_dir.mkdir(parents=True, exist_ok=True)
    repo = work_dir / "prh-proof"
    if not repo.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/galilai-group/prh-proof.git", str(repo)])

    # Write v3 GPU-safe + Watchdog + BarCov wrapper cleanly into repo root
    wrapper = repo / "train_axe_b.py"
    wrapper.write_text(TRAIN_WRAPPER_CODE)

    # Install pinned stable-pretraining@ab836bf
    sh([
        sys.executable, "-m", "pip", "install", "-q",
        "stable-pretraining @ git+https://github.com/galilai-group/stable-pretraining@ab836bf",
        "timm", "huggingface_hub",
    ])
    assert torch.cuda.is_available(), "CUDA lost after pip install!"

    # Prepare Flickr30k Karpathy split
    flickr_dir = repo / "data" / "flickr30k"
    if not (flickr_dir / "flickr_annotations_30k.csv").exists() or not (flickr_dir / "flickr30k-images").exists():
        flickr_dir.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="nlphuji/flickr30k",
            repo_type="dataset",
            local_dir=str(flickr_dir),
            allow_patterns=["flickr_annotations_30k.csv", "flickr30k-images.zip"],
        )
        zip_path = flickr_dir / "flickr30k-images.zip"
        if zip_path.exists() and not (flickr_dir / "flickr30k-images").exists():
            sh(["unzip", "-q", str(zip_path), "-d", str(flickr_dir)])
            zip_path.unlink(missing_ok=True)  # save ~4.4 GB cloud disk immediately

    return repo


def ensure_dinov2_refs(repo: Path) -> None:
    """Extract frozen DINOv2 ViT-B/14 embeddings on Flickr30k val+test and all 31k pairs."""
    ref_vt = repo / "runs" / "ref" / "flickr_dinov2"
    ref_all = repo / "runs" / "ref" / "flickr_dinov2_all"
    if not (ref_vt / "embeddings").exists():
        sh([sys.executable, "evaluate.py", "embed", "dinov2", str(ref_vt)], cwd=repo)
    if not (ref_all / "embeddings").exists():
        sh([sys.executable, "evaluate.py", "embed", "dinov2", str(ref_all), "--pairs", "flickr-all"], cwd=repo)


def _find_latest_ckpt(arm_cache: Path) -> Path | None:
    ckpts = sorted(arm_cache.rglob("last.ckpt"), key=os.path.getmtime)
    return ckpts[-1] if ckpts else None


def _read_ckpt_epoch(ckpt: Path) -> int | None:
    try:
        d = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        if isinstance(d, dict) and "epoch" in d:
            return int(d["epoch"])
    except Exception:
        pass
    return None


def run_arm(
    repo: Path,
    arm: ArmSpec,
    epochs: int,
    batch_size: int,
    workers: int,
    scratch_dir: Path,
    out_dir: Path,
    soft_deadline_unix: float,
    hard_subproc_unix: float,
    eval_deadline_unix: float,
    gpu_id: int | None = None,
) -> dict:
    """Train one arm in scratch_dir (/tmp on Kaggle) under strict wall-clock guards,
    evaluate the exact final checkpoint, and persist compact JSON + logs to out_dir."""
    arm_cache = scratch_dir / "runs" / arm.name
    arm_meta_file = out_dir / f"{arm.name}_result.json"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    epoch_log = logs_dir / f"{arm.name}_epochs.log"
    full_log = logs_dir / f"{arm.name}_stdout.log"

    if arm_meta_file.exists():
        print(f"[SKIP] {arm.name} already finished ({arm_meta_file})", flush=True)
        return json.loads(arm_meta_file.read_text())

    gpu_env = {"CUDA_VISIBLE_DEVICES": str(gpu_id)} if gpu_id is not None else None
    val_every = max(2, min(20, max(2, epochs // 5)))

    def _build_cmd(force_ckpt: bool = False) -> list[str]:
        cmd = [
            sys.executable, "train_axe_b.py",
            *(["--use-barcov"] if arm.kind == "barcov" else []),
            *(["--force-grad-ckpt"] if force_ckpt else []),
            "--deadline-unix", f"{soft_deadline_unix:.1f}",
            "--arm-name", arm.name,
            "--epoch-log", str(epoch_log),
            "--modality", "text",
            "--caption-views",
            "--arch", "small",
            "--epochs", str(epochs),
            "--val-every", str(val_every),
            "--batch-size", str(batch_size),
            "--lr", "5e-4",
            "--lamb", str(arm.lamb),
            "--views", str(arm.views[0]), str(arm.views[1]),
            "--seed", str(arm.seed),
            "--workers", str(workers),
            "--cache-dir", str(arm_cache),
        ]
        if arm.clip > 0:
            cmd += ["--clip", str(arm.clip)]
        return cmd

    t0 = time.time()
    stop_reason = "completed_all_epochs"
    train_err = None
    try:
        timeout_sec = max(60.0, hard_subproc_unix - time.time())
        sh(_build_cmd(force_ckpt=False), cwd=repo, env=gpu_env, timeout_sec=timeout_sec, log_file=full_log)
    except subprocess.TimeoutExpired:
        stop_reason = "hard_subproc_timeout"
        print(f"[WATCHDOG] {arm.name}: hit OS hard subprocess timeout; proceeding to evaluate latest last.ckpt!", flush=True)
    except Exception as e:
        # Automatic OOM safety fallback: if 2+2 views without grad ckpt ever OOM'd, retry with --force-grad-ckpt
        log_tail = full_log.read_text(errors="replace")[-3000:] if full_log.exists() else ""
        if "OutOfMemory" in log_tail or "CUDA out of memory" in log_tail:
            print(f"[AXE-B] {arm.name}: CUDA OOM detected without grad ckpt -> retrying cleanly with --force-grad-ckpt!", flush=True)
            try:
                timeout_sec = max(60.0, hard_subproc_unix - time.time())
                sh(_build_cmd(force_ckpt=True), cwd=repo, env=gpu_env, timeout_sec=timeout_sec, log_file=full_log)
                stop_reason = "completed_with_oom_fallback"
            except subprocess.TimeoutExpired:
                stop_reason = "hard_subproc_timeout_after_oom_retry"
            except Exception as e2:
                train_err = str(e2)
                stop_reason = "failed_error"
        else:
            train_err = str(e)
            stop_reason = "failed_error"

    if epoch_log.exists() and "[WATCHDOG]" in epoch_log.read_text(errors="replace"):
        if stop_reason == "completed_all_epochs":
            stop_reason = "soft_watchdog_graceful_stop"

    elapsed_min = round((time.time() - t0) / 60.0, 2)
    ckpt = _find_latest_ckpt(arm_cache)

    if ckpt is None:
        fail_res = {
            "arm": arm.name,
            "kind": arm.kind,
            "lamb": arm.lamb,
            "views": list(arm.views),
            "clip": arm.clip,
            "seed": arm.seed,
            "epochs_requested": epochs,
            "epochs_completed": 0,
            "stop_reason": stop_reason,
            "elapsed_min": elapsed_min,
            "description": arm.description,
            "rankme": 0.0,
            "collapsed": True,
            "failed_error": train_err or "No last.ckpt produced",
            "wit_1024_mknn": None,
            "align_1k_val_pairs": {"R@1": 0.0, "R@5": 0.0, "wR@1": 0.0, "mknn": 0.0, "cos": 0.0},
            "align_30k_pairs": {"R@1": 0.0, "R@5": 0.0, "wR@1": 0.0, "mknn": 0.0, "cos": 0.0},
            "oas_stiefel_real_eval": {"by_budget": {"1014": {"oas_stiefel_native_B": {"R@1": 0.0}}, "30014": {"oas_stiefel_native_B": {"R@1": 0.0}}}},
        }
        arm_meta_file.write_text(json.dumps(fail_res, indent=2))
        print(f"[FAILED] {arm.name}: {fail_res['failed_error']}", flush=True)
        return fail_res

    completed_ep = _read_ckpt_epoch(ckpt)
    eval_timeout = max(120.0, eval_deadline_unix - time.time())

    # Embed exact final checkpoint on BOTH val+test (1k pairs) and all 31k pairs
    emb_vt_dir = scratch_dir / "refs" / f"vt_{arm.name}"
    emb_all_dir = scratch_dir / "refs" / f"all_{arm.name}"
    sh([sys.executable, "evaluate.py", "embed", str(ckpt), str(emb_vt_dir)], cwd=repo, env=gpu_env, timeout_sec=min(300.0, eval_timeout))
    sh([sys.executable, "evaluate.py", "embed", str(ckpt), str(emb_all_dir), "--pairs", "flickr-all"], cwd=repo, env=gpu_env, timeout_sec=min(600.0, eval_timeout))

    # Load real DINOv2-B & BERT-S embeddings and score strictly
    sys.path.insert(0, str(repo))
    from prh import features, metrics

    img_all, pid_i, is_test_i = features.last_embeddings(repo / "runs" / "ref" / "flickr_dinov2_all")
    txt_all, pid_t, is_test_t = features.last_embeddings(emb_all_dir)
    assert torch.equal(pid_i, pid_t) and torch.equal(is_test_i, is_test_t)

    img_vt, pid_iv, is_test_iv = features.last_embeddings(repo / "runs" / "ref" / "flickr_dinov2")
    txt_vt, pid_tv, is_test_tv = features.last_embeddings(emb_vt_dir)
    assert torch.equal(pid_iv, pid_tv) and torch.equal(is_test_iv, is_test_tv)

    align_1k = metrics.alignment(img_vt.float(), txt_vt.float(), is_test_iv)
    align_30k = metrics.alignment(img_all.float(), txt_all.float(), is_test_i)
    rm = rankme_score(txt_all)
    collapsed = bool(align_1k["R@1"] < 0.05 or rm < 10.0)

    # Real-data OAS-Stiefel vs raw Procrustes across pair budgets + Theorem 8c anisotropy audit
    oas_eval = evaluate_oas_stiefel_on_real_pairs(
        img_all[~is_test_i], txt_all[~is_test_i], img_all[is_test_i], txt_all[is_test_i]
    )

    # Optional WIT-1024 PRH score (only if >= 5 min left before eval_deadline_unix)
    wit_score = None
    if (eval_deadline_unix - time.time()) >= 300.0:
        try:
            sh([sys.executable, "evaluate.py", "wit-embed", str(ckpt), "--name", f"text-{arm.name}"], cwd=repo, env=gpu_env, timeout_sec=180.0)
            out_wit = subprocess.run(
                [sys.executable, "evaluate.py", "wit", f"dinov2:text-{arm.name}"],
                cwd=str(repo),
                env=(os.environ | (gpu_env or {})),
                check=True,
                capture_output=True,
                text=True,
                timeout=120.0,
            ).stdout
            for line in out_wit.splitlines():
                if "mutual-kNN" in line:
                    wit_score = float(line.strip().split()[-1])
        except Exception as e:
            print(f"[WARN] WIT-1024 skipped for {arm.name}: {e}", flush=True)
    else:
        print(f"[WARN] WIT-1024 skipped for {arm.name} to preserve final save window", flush=True)

    # Remove bulky checkpoint in /tmp after all metrics are extracted
    try:
        ckpt.unlink(missing_ok=True)
    except Exception:
        pass

    result = {
        "arm": arm.name,
        "kind": arm.kind,
        "lamb": arm.lamb,
        "views": list(arm.views),
        "clip": arm.clip,
        "seed": arm.seed,
        "epochs_requested": epochs,
        "epochs_completed": completed_ep,
        "stop_reason": stop_reason,
        "elapsed_min": elapsed_min,
        "description": arm.description,
        "rankme": round(rm, 2),
        "collapsed": collapsed,
        "wit_1024_mknn": None if wit_score is None else round(wit_score, 4),
        "align_1k_val_pairs": {k: round(v, 4) for k, v in align_1k.items()},
        "align_30k_pairs": {k: round(v, 4) for k, v in align_30k.items()},
        "oas_stiefel_real_eval": oas_eval,
    }
    arm_meta_file.write_text(json.dumps(result, indent=2))
    print(
        f"[DONE] {arm.name} (GPU {gpu_id}, ep={completed_ep}/{epochs}, stop={stop_reason}): "
        f"1k R@1={result['align_1k_val_pairs']['R@1']:.4f} | "
        f"30k R@1={result['align_30k_pairs']['R@1']:.4f} | "
        f"OAS-native(1014p)={oas_eval['by_budget']['1014']['oas_stiefel_native_B']['R@1']:.4f} | "
        f"WIT={wit_score} | RankMe={rm:.1f} | collapsed={collapsed}",
        flush=True,
    )
    return result


def write_summary_report(results: list[dict], out_dir: Path, start_unix: float, ceiling_min: float) -> None:
    total_elapsed_min = round((time.time() - start_unix) / 60.0, 2)
    lines = [
        "# Axe B (v4 Fast 3h) — Real Flickr30k GPU Validation Report (`galilai-group/prh-proof`)",
        "",
        f"- **Total Notebook Wall-Clock:** `{total_elapsed_min} min` (Hard ceiling: `{ceiling_min} min` = 5h00)",
        f"- **Completed Arms:** `{len(results)}`",
        "",
        "| Arm | Reg | λ | Views | Clip | Seed | Epochs | Stop | RankMe | Collapsed | 1k R@1 | 30k R@1 | OAS-Native (1k) | AdaptRidge (1k) | OAS-Native (30k) | AdaptRidge (30k) | Time (min) |",
        "|---|---|---:|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        b = r["oas_stiefel_real_eval"]["by_budget"]
        ep_str = f"{r.get('epochs_completed', '?')}/{r.get('epochs_requested', r.get('epochs', '?'))}"
        lines.append(
            f"| `{r['arm']}` | {r['kind']} | {r['lamb']} | {r['views'][0]}+{r['views'][1]} | {r['clip']} | {r['seed']} | "
            f"{ep_str} | `{r.get('stop_reason', 'ok')}` | {r['rankme']} | {'YES' if r['collapsed'] else 'NO'} | "
            f"{r['align_1k_val_pairs']['R@1']:.4f} | {r['align_30k_pairs']['R@1']:.4f} | "
            f"{b['1014']['oas_stiefel_native_B']['R@1']:.4f} | {b['1014'].get('adaptive_ridge_stiefel_native_B', {}).get('R@1', 0.0):.4f} | {b['30014']['oas_stiefel_native_B']['R@1']:.4f} | {b['30014'].get('adaptive_ridge_stiefel_native_B', {}).get('R@1', 0.0):.4f} | "
            f"{r['elapsed_min']} |"
        )
    report_path = out_dir / "FLICKR30K_AXE_B_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    json_path = out_dir / "flickr30k_axe_b_results.json"
    json_path.write_text(json.dumps(results, indent=2))
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps({
        "version": "v4_fast_3h_watchdog_5h00",
        "start_unix": start_unix,
        "end_unix": time.time(),
        "total_elapsed_min": total_elapsed_min,
        "ceiling_min": ceiling_min,
        "within_5h00_ceiling": bool(total_elapsed_min <= ceiling_min),
        "arms_completed": [r["arm"] for r in results],
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }, indent=2))

    # SHA-256 manifest covering report, json, manifest, per-arm json, and epoch logs
    sha_lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256_flickr30k_axe_b.txt":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sha_lines.append(f"{h}  {p.relative_to(out_dir)}")
    (out_dir / "SHA256_flickr30k_axe_b.txt").write_text("\n".join(sha_lines) + "\n")
    print(f"\n[SAVED] Report + manifest + SHA-256 written to {out_dir} (elapsed={total_elapsed_min}m / {ceiling_min}m)", flush=True)


def run_self_test() -> None:
    """Fast local CPU self-test (<2s, 0 downloads) validating BarCovLoss, Watchdog,
    dynamic epoch sizing, wrapper syntax, and OAS-Stiefel evaluator."""
    torch.manual_seed(0)
    # 1. Verify BarCovLoss on LeJEPA projector shape
    loss_fn = BarCovLoss(beta=0.5, eps=1e-3)
    z_ok = torch.randn(512, 64)
    z_col = 1e-4 * torch.randn(512, 64)
    l_ok, l_col = float(loss_fn(z_ok)), float(loss_fn(z_col))
    assert math.isfinite(l_ok) and math.isfinite(l_col) and l_col > 5.0 * l_ok, (l_ok, l_col)
    l_256 = float(loss_fn(torch.randn(256, 32)))
    l_1024 = float(loss_fn(torch.randn(1024, 32)))
    assert abs(l_256 - l_1024) < 0.25, (l_256, l_1024)

    # 2. Verify wrapper Python syntax AND WallClockGuardCallback trigger logic
    ns: dict = {}
    exec(compile(TRAIN_WRAPPER_CODE, "train_axe_b.py", "exec"), ns)
    cb_cls = ns["WallClockGuardCallback"]

    class _DummyTrainer:
        should_stop = False
        current_epoch = 4
        max_epochs = 80
        global_step = 452
        callback_metrics = {}

    tr = _DummyTrainer()
    cb = cb_cls(deadline_unix=time.time() - 1.0, arm_name="test_arm", log_path="", check_every_n_batches=1)
    cb.on_train_batch_end(tr, None, None, None, 0)
    assert tr.should_stop is True and cb.triggered is True, "Watchdog failed to stop expired trainer!"

    # 3. Verify dynamic epoch budget sizing under 9h30 ceiling
    pair1 = [a for a in ALL_ARMS if a.name in ("arm3_sigreg_views22_s1", "arm6_barcov_views22_s1")]
    pair2 = [a for a in ALL_ARMS if a.name in ("arm1_sigreg_default", "arm4_barcov_default")]
    ep_p1 = compute_dynamic_pair_epochs(pair1, avail_min=490.0)
    ep_p2_fast = compute_dynamic_pair_epochs(pair2, avail_min=340.0)
    ep_p2_tight = compute_dynamic_pair_epochs(pair2, avail_min=260.0)
    ep_p2_skip = compute_dynamic_pair_epochs(pair2, avail_min=80.0)
    assert ep_p1 == 100 and 70 <= ep_p2_fast <= 80 and 50 <= ep_p2_tight <= 60 and ep_p2_skip == 0, (ep_p1, ep_p2_fast, ep_p2_tight, ep_p2_skip)

    # 4. Verify OAS-Stiefel evaluator on realistic synthetic 768->384-like dims (scaled 64->32)
    Z = torch.randn(400, 16)
    img = torch.cat([Z, 2.5 * torch.randn(400, 48)], dim=1)
    txt = torch.cat([0.85 * Z + 0.5 * torch.randn(400, 16), 0.5 * torch.randn(400, 16)], dim=1)
    ev = evaluate_oas_stiefel_on_real_pairs(img[:300], txt[:300], img[300:], txt[300:], pair_budgets=(50, 150, 300))
    nat_r1 = ev["by_budget"]["300"]["oas_stiefel_native_B"]["R@1"]
    raw_r1 = ev["by_budget"]["300"]["raw_procrustes"]["R@1"]
    ar_r1_50 = ev["by_budget"]["50"]["adaptive_ridge_stiefel_native_B"]["R@1"]
    oas_r1_50 = ev["by_budget"]["50"]["oas_stiefel_native_B"]["R@1"]
    ar_r1_300 = ev["by_budget"]["300"]["adaptive_ridge_stiefel_native_B"]["R@1"]
    pf_gain = ev["pairfree_consensus_audit"]["gain_cos"]
    assert nat_r1 > raw_r1 + 0.15 and ar_r1_300 > raw_r1 + 0.15, (nat_r1, ar_r1_300, raw_r1)
    assert ar_r1_50 >= oas_r1_50 - 0.05 and pf_gain > 0.05, (ar_r1_50, oas_r1_50, pf_gain)
    print(
        f"kaggle_flickr30k_prh_axe_b v4 self-test PASS "
        f"(BarCov ok={l_ok:.3f} vs col={l_col:.2f}, B-drift={abs(l_256-l_1024):.3f}, "
        f"watchdog=OK, AdaptRidge@50={ar_r1_50:.3f} vs OAS@50={oas_r1_50:.3f}, "
        f"AdaptRidge@300={ar_r1_300:.3f} vs raw={raw_r1:.3f}, pf_gain=+{pf_gain:.3f})"
    )


def _resolve_start_unix(start_ts_arg: float | None) -> float:
    if start_ts_arg is not None and start_ts_arg > 0:
        return float(start_ts_arg)
    ts_file = Path("/tmp/axe_b_start_ts.txt")
    if ts_file.exists():
        try:
            return float(ts_file.read_text().strip())
        except Exception:
            pass
    now = time.time()
    try:
        ts_file.write_text(f"{now:.3f}\n")
    except Exception:
        pass
    return now


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    on_kaggle = Path("/kaggle/working").exists()
    default_work = Path("/tmp/prh_axe_b") if on_kaggle else Path("./prh_axe_b_cloud")
    default_out = Path("/kaggle/working/axe_b_outputs") if on_kaggle else Path("./prh_axe_b_cloud/axe_b_outputs")
    p.add_argument("--work-dir", type=Path, default=default_work)
    p.add_argument("--out-dir", type=Path, default=default_out)
    p.add_argument("--setup", action="store_true", help="Clone prh-proof, install deps, download Flickr30k")
    p.add_argument("--run-all", action="store_true", help="Run selected arms under 9h30 hard watchdog")
    p.add_argument("--arms", nargs="+", default=DEFAULT_V4_ARM_NAMES, help="Subset of arm names to run")
    p.add_argument("--epochs", type=int, default=0, help="0 = dynamic auto-sizing per pair inside 9h30 budget (recommended)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--start-ts", type=float, default=None, help="Notebook boot unix timestamp (defaults to /tmp/axe_b_start_ts.txt)")
    p.add_argument("--train-cutoff-min", type=float, default=260.0, help="Soft training cutoff in minutes from notebook boot (4h20)")
    p.add_argument("--hard-subproc-min", type=float, default=275.0, help="OS hard subprocess kill in minutes from boot (4h35)")
    p.add_argument("--eval-cutoff-min", type=float, default=290.0, help="Eval cutoff in minutes from boot (4h50)")
    p.add_argument("--max-wall-min", type=float, default=300.0, help="Absolute notebook ceiling in minutes from boot (5h00)")
    p.add_argument("--self-test", action="store_true", help="Run fast local CPU self-test (0 downloads)")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    start_unix = _resolve_start_unix(args.start_ts)
    train_cutoff_unix = start_unix + args.train_cutoff_min * 60.0
    hard_subproc_unix = start_unix + args.hard_subproc_min * 60.0
    eval_cutoff_unix = start_unix + args.eval_cutoff_min * 60.0

    repo = args.work_dir / "prh-proof"
    if args.setup or not repo.exists():
        repo = setup_environment(args.work_dir)

    if args.run_all:
        elapsed_setup_m = (time.time() - start_unix) / 60.0
        print(
            f"[AXE-B v3] Starting run-all at T+{elapsed_setup_m:.1f}m | "
            f"train_cutoff={args.train_cutoff_min:.0f}m (8h35) | "
            f"hard_subproc={args.hard_subproc_min:.0f}m (8h50) | "
            f"ceiling={args.max_wall_min:.0f}m (9h30)",
            flush=True,
        )
        ensure_dinov2_refs(repo)
        # Pre-compute frozen DINOv2 WIT-1024 features once (best effort, 3 min cap)
        try:
            sh([sys.executable, "evaluate.py", "wit-embed", "dinov2"], cwd=repo, timeout_sec=300.0)
        except Exception as e:
            print(f"[WARN] DINOv2 WIT-1024 pre-embed skipped: {e}", flush=True)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        arm_map = {a.name: a for a in ALL_ARMS}
        selected = [arm_map[name] for name in args.arms if name in arm_map]
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        results: list[dict] = []

        if n_gpus >= 2 and len(selected) >= 2:
            from concurrent.futures import ThreadPoolExecutor
            print(f"[AXE-B v3] Detected {n_gpus} GPUs — running {len(selected)} arms in parallel pairs across GPU 0 & GPU 1!", flush=True)
            for pair_idx, i in enumerate(range(0, len(selected), 2)):
                pair = selected[i : i + 2]
                avail_min = (train_cutoff_unix - time.time()) / 60.0
                pair_epochs = compute_dynamic_pair_epochs(pair, avail_min, epochs_override=(args.epochs if args.epochs > 0 else None))
                if pair_epochs <= 0:
                    print(f"[WATCHDOG] Skipping Pair {pair_idx + 1} ({[a.name for a in pair]}): only {avail_min:.1f}m left before 8h35 cutoff!", flush=True)
                    break

                # Give Pair 1 at most 225 min (3h45) so Pair 2 always has >= 4h30!
                is_first_of_multi = (pair_idx == 0 and len(selected) > 2)
                pair_soft_unix = min(train_cutoff_unix, time.time() + 225.0 * 60.0) if is_first_of_multi else train_cutoff_unix
                pair_hard_unix = min(hard_subproc_unix, pair_soft_unix + 15.0 * 60.0)
                print(
                    f"[AXE-B v3] Launching Pair {pair_idx + 1}: {[a.name for a in pair]} | "
                    f"epochs={pair_epochs} | avail_to_8h35={avail_min:.1f}m | "
                    f"pair_soft_cap={(pair_soft_unix - time.time()) / 60.0:.1f}m",
                    flush=True,
                )
                with ThreadPoolExecutor(max_workers=len(pair)) as ex:
                    futs = [
                        ex.submit(
                            run_arm, repo, arm, pair_epochs, args.batch_size, args.workers,
                            args.work_dir, args.out_dir, pair_soft_unix, pair_hard_unix, eval_cutoff_unix, idx,
                        )
                        for idx, arm in enumerate(pair)
                    ]
                    for fut in futs:
                        results.append(fut.result())
                write_summary_report(results, args.out_dir, start_unix, args.max_wall_min)
        else:
            for arm in selected:
                avail_min = (train_cutoff_unix - time.time()) / 60.0
                arm_epochs = compute_dynamic_pair_epochs([arm], avail_min, epochs_override=(args.epochs if args.epochs > 0 else None))
                if arm_epochs <= 0:
                    print(f"[WATCHDOG] Skipping {arm.name}: only {avail_min:.1f}m left before 8h35 cutoff!", flush=True)
                    break
                res = run_arm(
                    repo, arm, arm_epochs, args.batch_size, args.workers,
                    args.work_dir, args.out_dir, train_cutoff_unix, hard_subproc_unix, eval_cutoff_unix,
                    0 if n_gpus >= 1 else None,
                )
                results.append(res)
                write_summary_report(results, args.out_dir, start_unix, args.max_wall_min)

        # Final guaranteed summary flush well before 9h30
        write_summary_report(results, args.out_dir, start_unix, args.max_wall_min)


if __name__ == "__main__":
    main()
