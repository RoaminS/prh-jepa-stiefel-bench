#!/usr/bin/env python3
"""Axe B Benchmark 2: Unequal-Dimension Whitened Stiefel Procrustes & Exact
Anisotropic Residual Noise Matching (Theorems 7 & 8) vs prh/align.py & prh/models.py.

Tests two direct algorithmic upgrades grounded in Axe A Theorems 7 & 8:
  2A. Unequal-dimension alignment (d_a = 768 -> d_b = 384, DINOv2 -> BERT-S / Memory OS AI):
      Compares raw Stiefel Procrustes (prh/align.py:procrustes),
      Shrinkage-Whitened Stiefel (W-Stiefel), and Regularized CCA-Stiefel
      under realistic power-law spectra + nuisance tails and varying pair budgets
      n_pairs in {100, 300, 1000, 3000}.
  2B. Text-only decoder noise matching (prh/models.py:_Conditioned.condition):
      Compares isotropic matched_noise sigma = sqrt(c^-2 - 1) vs
      Exact Anisotropic Residual Noise Matching Sigma_noise* = I - Sigma Sigma^T
      (Theorem 8c) for decoding rotated image embeddings with a text-only decoder.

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


def procrustes_raw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact copy of prh/align.py:procrustes."""
    u, _, vt = torch.linalg.svd(a.T @ b, full_matrices=False)
    return u @ vt


def whitener_shrunk(x: torch.Tensor, shrink: float = 0.1) -> torch.Tensor:
    """Exact copy of prh/align.py:whitener (Ledoit-Wolf style isotropic shrinkage)."""
    c = torch.cov(x.T)
    c = (1.0 - shrink) * c + shrink * c.diagonal().mean() * torch.eye(len(c), dtype=c.dtype, device=c.device)
    evals, evecs = torch.linalg.eigh(c)
    return evecs @ torch.diag(evals.clamp_min(1e-8).rsqrt()) @ evecs.T


def auto_shrink_cov(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Oracle Approximating Shrinkage (OAS / Chen et al. 2010) closed-form shrinkage
    parameter: automatically adapts to n_pairs / d without manual tuning!"""
    n, p = x.shape
    S = (x.T @ x) / max(n, 1)
    trS = torch.trace(S)
    trS2 = (S * S).sum()
    num = (1.0 - 2.0 / p) * trS2 + trS * trS
    den = (n + 1.0 - 2.0 / p) * (trS2 - trS * trS / p)
    rho = float(torch.clamp(num / den.clamp_min(1e-12), 0.0, 1.0).item())
    S_shrunk = (1.0 - rho) * S + rho * (trS / p) * torch.eye(p, dtype=x.dtype, device=x.device)
    return S_shrunk, rho


def stiefel_oas_whitened(
    va: torch.Tensor,
    vb: torch.Tensor,
    unpaired_a: torch.Tensor | None = None,
    unpaired_b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """OAS-Whitened Stiefel Adapter (Theorem 7 + Theorem 8):
    Estimates covariance on ALL available unpaired embeddings (no pairs needed!),
    whitens both spaces via OAS shrinkage, fits optimal Stiefel Q* = U_s W_s^T on pairs,
    and returns maps plus exact anisotropic cross-covariance singular values sigma."""
    xa_cov = va if unpaired_a is None else unpaired_a
    xb_cov = vb if unpaired_b is None else unpaired_b
    Sa, rho_a = auto_shrink_cov(xa_cov)
    Sb, rho_b = auto_shrink_cov(xb_cov)
    ea, Ua = torch.linalg.eigh(Sa)
    eb, Ub = torch.linalg.eigh(Sb)
    Wa = Ua @ torch.diag(ea.clamp_min(1e-8).rsqrt()) @ Ua.T
    Wb = Ub @ torch.diag(eb.clamp_min(1e-8).rsqrt()) @ Ub.T
    Wb_inv = Ub @ torch.diag(eb.clamp_min(1e-8).sqrt()) @ Ub.T

    za = va @ Wa
    zb = vb @ Wb
    Sigma = (za.T @ zb) / len(va)  # [d_a, d_b]
    u, s, vt = torch.linalg.svd(Sigma, full_matrices=False)
    Q = u @ vt  # [d_a, d_b], Q^T Q = I_{d_b} (Stiefel!)
    # Combined linear translator in original ambient coordinates (maps A -> whitened B -> B):
    # Note: for retrieval in whitened space we compare (ta @ Wa @ Q) vs (tb @ Wb),
    # and in native B space we compare (ta @ Wa @ Q @ Wb_inv) vs tb.
    return Wa, Wb, Q, {"rho_a": rho_a, "rho_b": rho_b, "sigma": s.clamp(0.0, 1.0), "Wb_inv": Wb_inv, "U_s": vt.T}


def recall_at_k(a: torch.Tensor, b: torch.Tensor, ks=(1, 5)) -> list[float]:
    sim = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T
    rank = (sim >= sim.diag()[:, None]).sum(1) - 1
    return [float((rank < k).float().mean().item()) for k in ks]


def make_powerlaw_multimodal_data(
    n_total: int = 5000,
    d_a: int = 256,
    d_b: int = 128,
    k_shared: int = 48,
    seed: int = 0,
):
    """Realistic unequal-dimension multimodal spaces (scaled 3x down from 768->384 for fast CPU):
      - Shared Platonic semantic modes (k_shared) with power-law spectrum + mode-dependent alignment rho_i.
      - Strong anisotropic modality-specific nuisance spikes in modality A (mimicking DINOv2 patch/style modes
        that have large variance in A but zero correlation with text!).
      - Anisotropic power-law covariance in modality B.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_total, k_shared)).astype(np.float32)

    # Mode-dependent alignment correlation rho_i: top semantic modes strongly aligned (0.92),
    # higher semantic modes gradually decay (0.40)
    rho = np.linspace(0.94, 0.35, k_shared).astype(np.float32)
    Z_a = Z.copy()
    Z_b = rho * Z + np.sqrt(1.0 - rho**2) * rng.standard_normal((n_total, k_shared)).astype(np.float32)

    # Power-law variances: modality A has strong high-variance nuisance spikes (like DINOv2 background/color)
    n_nuis_a = d_a - k_shared
    n_nuis_b = d_b - k_shared
    nuis_a = rng.standard_normal((n_total, n_nuis_a)).astype(np.float32)
    nuis_b = rng.standard_normal((n_total, n_nuis_b)).astype(np.float32)

    # In A: semantic scales decay as i^-0.6, while first 12 nuisance modes are LARGE (scale 4.0 -> 1.5)!
    scale_sem_a = (np.arange(1, k_shared + 1, dtype=np.float32)) ** (-0.55)
    scale_nuis_a = np.concatenate([
        np.linspace(4.5, 1.5, 16, dtype=np.float32),
        0.5 * (np.arange(1, n_nuis_a - 15, dtype=np.float32)) ** (-0.7),
    ])
    # In B: semantic scales decay gently, nuisance decays faster (like a good-view text JEPA)
    scale_sem_b = (np.arange(1, k_shared + 1, dtype=np.float32)) ** (-0.35)
    scale_nuis_b = 0.6 * (np.arange(1, n_nuis_b + 1, dtype=np.float32)) ** (-0.6)

    # Random orthogonal rotations to hide coordinate alignment
    Qa, _ = np.linalg.qr(rng.standard_normal((d_a, d_a)))
    Qb, _ = np.linalg.qr(rng.standard_normal((d_b, d_b)))
    Qa, Qb = Qa.astype(np.float32), Qb.astype(np.float32)

    X_a = np.concatenate([Z_a * scale_sem_a, nuis_a * scale_nuis_a], axis=1) @ Qa.T
    X_b = np.concatenate([Z_b * scale_sem_b, nuis_b * scale_nuis_b], axis=1) @ Qb.T

    # Add non-zero means
    X_a += rng.standard_normal(d_a).astype(np.float32) * 0.5
    X_b += rng.standard_normal(d_b).astype(np.float32) * 0.5
    return torch.from_numpy(X_a), torch.from_numpy(X_b), torch.from_numpy(Z)


def benchmark_2a() -> dict:
    """2A: Unequal-dimension alignment (256 -> 128) across pair budgets."""
    Xa, Xb, _ = make_powerlaw_multimodal_data(n_total=5000, d_a=256, d_b=128, k_shared=48, seed=0)
    n_test = 1000
    train_a, train_b = Xa[:-n_test], Xb[:-n_test]
    test_a, test_b = Xa[-n_test:], Xb[-n_test:]
    mu_a, mu_b = train_a.mean(0), train_b.mean(0)
    train_ac, train_bc = train_a - mu_a, train_b - mu_b
    test_ac, test_bc = test_a - mu_a, test_b - mu_b

    results = {}
    print("=== BENCHMARK 2A: UNEQUAL-DIMENSION ALIGNMENT (256 -> 128, power-law + nuisance spikes) ===")
    for n_pairs in (100, 300, 1000, 3000):
        va, vb = train_ac[:n_pairs], train_bc[:n_pairs]

        # 1. Raw Stiefel Procrustes (prh/align.py:procrustes)
        R_raw = procrustes_raw(va, vb)
        r1_raw, r5_raw = recall_at_k(test_ac @ R_raw, test_bc)
        cos_raw = float(F.cosine_similarity(test_ac @ R_raw, test_bc, dim=1).mean().item())

        # 2. Fixed-shrinkage whitened Procrustes using pairs only (prh/metrics.py:wR@1, shrink=0.1)
        wa_p, wb_p = whitener_shrunk(va, 0.1), whitener_shrunk(vb, 0.1)
        R_wp = procrustes_raw(va @ wa_p, vb @ wb_p)
        r1_wp, r5_wp = recall_at_k(test_ac @ wa_p @ R_wp, test_bc @ wb_p)
        cos_wp = float(F.cosine_similarity(test_ac @ wa_p @ R_wp, test_bc @ wb_p, dim=1).mean().item())

        # 3. Proposed OAS-Whitened Stiefel using UNPAIRED pool covariance (0 extra pairs!)
        Wa_u, Wb_u, Q_u, meta = stiefel_oas_whitened(va, vb, unpaired_a=train_ac, unpaired_b=train_bc)
        # 3a. Scored in whitened space
        r1_oas_w, r5_oas_w = recall_at_k(test_ac @ Wa_u @ Q_u, test_bc @ Wb_u)
        cos_oas_w = float(F.cosine_similarity(test_ac @ Wa_u @ Q_u, test_bc @ Wb_u, dim=1).mean().item())
        # 3b. Mapped back to native target space B (direct drop-in for Memory OS AI FAISS index!)
        pred_b_native = test_ac @ Wa_u @ Q_u @ meta["Wb_inv"]
        r1_oas_nat, r5_oas_nat = recall_at_k(pred_b_native, test_bc)
        cos_oas_nat = float(F.cosine_similarity(pred_b_native, test_bc, dim=1).mean().item())

        # 4. Unconstrained Ridge/OLS (comparison for covariance shrinkage check)
        lam_ridge = 1e-2 * n_pairs
        A_ols = torch.linalg.solve(va.T @ va + lam_ridge * torch.eye(va.shape[1]), va.T @ vb)
        r1_ols, r5_ols = recall_at_k(test_ac @ A_ols, test_bc)

        results[str(n_pairs)] = {
            "raw_procrustes": {"R@1": round(r1_raw, 4), "R@5": round(r5_raw, 4), "cos": round(cos_raw, 4)},
            "prh_whitened_pairs_only": {"R@1": round(r1_wp, 4), "R@5": round(r5_wp, 4), "cos": round(cos_wp, 4)},
            "oas_stiefel_unpaired_cov_whitened": {"R@1": round(r1_oas_w, 4), "R@5": round(r5_oas_w, 4), "cos": round(cos_oas_w, 4)},
            "oas_stiefel_native_B": {"R@1": round(r1_oas_nat, 4), "R@5": round(r5_oas_nat, 4), "cos": round(cos_oas_nat, 4)},
            "ridge_ols": {"R@1": round(r1_ols, 4), "R@5": round(r5_ols, 4)},
        }
        print(
            f"  pairs={n_pairs:4d} | raw R@1={r1_raw:.3f} (cos={cos_raw:.3f}) | "
            f"prh-w R@1={r1_wp:.3f} | OAS-Stiefel(w) R@1={r1_oas_w:.3f} (cos={cos_oas_w:.3f}) | "
            f"OAS-Stiefel(native B) R@1={r1_oas_nat:.3f} | Ridge R@1={r1_ols:.3f}"
        )
    return results


def benchmark_2b() -> dict:
    """2B: Text-only decoder trained on modality B to predict latent world semantics Z,
    then evaluated zero-shot on rotated modality A embeddings!
    Compares:
      - No training noise (sigma=0)
      - Isotropic matched_noise (prh/models.py:129, sigma = sqrt(c^-2 - 1))
      - Exact Anisotropic Residual Noise Matching (Theorem 8c: eps ~ N(0, I - Sigma Sigma^T)
        or empirical residual covariance Cov(H_B - Q H_A) estimated on validation pairs).
    """
    torch.manual_seed(0)
    Xa, Xb, Z = make_powerlaw_multimodal_data(n_total=5000, d_a=128, d_b=64, k_shared=24, seed=7)
    n_test = 1000
    n_val = 1000
    # Split: 3000 text-only decoder train, 1000 paired val (fits rotation & residual cov), 1000 test
    dec_b, dec_z = Xb[:3000], Z[:3000]
    val_a, val_b = Xa[3000:4000], Xb[3000:4000]
    test_a, test_b, test_z = Xa[4000:], Xb[4000:], Z[4000:]

    # Whiten both spaces using unpaired corpus (all non-test rows)
    mu_a, mu_b = Xa[:4000].mean(0), Xb[:4000].mean(0)
    Wa, Wb, Q, _ = stiefel_oas_whitened(val_a - mu_a, val_b - mu_b, unpaired_a=Xa[:4000] - mu_a, unpaired_b=Xb[:4000] - mu_b)

    # All conditioning happens in whitened B space (isotropic target space)
    B_dec = (dec_b - mu_b) @ Wb
    B_val = (val_b - mu_b) @ Wb
    A_val_rot = (val_a - mu_a) @ Wa @ Q
    B_test = (test_b - mu_b) @ Wb
    A_test_rot = (test_a - mu_a) @ Wa @ Q

    # Compute exact residual statistics on validation pairs (Theorem 8c)
    c_cos = float(F.cosine_similarity(A_val_rot, B_val, dim=1).mean().item())
    sigma_iso = math.sqrt(max(c_cos ** (-2) - 1.0, 0.0))

    # Theorem 8c: cross-covariance Sigma = E[H_B H_A^T], exact anisotropic noise cov = I - Sigma Sigma^T
    Sigma_cross = (B_val.T @ ((val_a - mu_a) @ Wa)) / len(val_a)  # [d_b, d_a]
    # Also exact rotated residual covariance Cov(A_val_rot - B_val) in whitened B space:
    # Note: for Stiefel Q, E[(Q H_A - H_B)(Q H_A - H_B)^T] = 2I - Q Sigma^T - Sigma Q^T,
    # whereas OLS optimal shrinkage sends H_B -> Sigma H_A with residual cov I - Sigma Sigma^T!
    # In particular, if at test time we feed the Stiefel-rotated A_test_rot = Q H_A (unit norm or whitened),
    # its mode-i correlation with B is sigma_i, so conditioned on H_B the noise along singular vector u_i
    # has variance (1 - sigma_i^2) / sigma_i^2 (anisotropic mode-wise matched_noise)!
    U_s, s_vals, Vt_s = torch.linalg.svd(Sigma_cross, full_matrices=False)
    s_clamped = s_vals.clamp(0.05, 0.999)
    # Exact Theorem 8c OLS-projected input vs Stiefel input + anisotropic noise matching:
    # Mode-wise variance of (Q H_A) given H_B: E[Q H_A | H_B] = U_s diag(s) U_s^T H_B,
    # conditional noise cov = U_s diag(1 - s^2) U_s^T!
    # So training the text-only decoder on:
    #   c_train = U_s diag(s) U_s^T H_B + U_s diag(sqrt(1 - s^2)) U_s^T eps   (EXACT Bayes-matched distribution of Q H_A!)
    # matches the EXACT joint distribution of rotated image embeddings A_test_rot!
    S_shrink = U_s @ torch.diag(s_vals.clamp(0.0, 1.0)) @ U_s.T
    S_noise_sqrt = U_s @ torch.diag(torch.sqrt((1.0 - s_vals.clamp(0.0, 1.0).pow(2)).clamp_min(1e-6))) @ U_s.T

    def train_and_eval(mode: str, seed: int = 0) -> dict[str, float]:
        torch.manual_seed(seed)
        dec = nn.Sequential(
            nn.Linear(B_dec.shape[1], 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, dec_z.shape[1]),
        )
        opt = torch.optim.AdamW(dec.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(350):
            idx = torch.randint(0, len(B_dec), (256,))
            h = B_dec[idx]
            y = dec_z[idx]
            if mode == "no_noise":
                inp = F.normalize(h, dim=-1)
            elif mode == "isotropic_matched":
                hn = F.normalize(h, dim=-1)
                inp = F.normalize(hn + sigma_iso * torch.randn_like(hn) / math.sqrt(hn.shape[-1]), dim=-1)
            elif mode == "anisotropic_thm8c":
                # Exact Bayes distribution matching of Stiefel-rotated source A_rot = Q H_A
                # given text embedding H_B: mean = S_shrink @ H_B, cov = I - Sigma Sigma^T!
                eps = torch.randn_like(h)
                h_sim = h @ S_shrink.T + eps @ S_noise_sqrt.T
                inp = F.normalize(h_sim, dim=-1)
            else:
                raise ValueError(mode)
            loss = F.mse_loss(dec(inp), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        dec.eval()
        with torch.no_grad():
            pred_img = dec(F.normalize(A_test_rot, dim=-1))
            pred_txt = dec(F.normalize(B_test, dim=-1))
            mse_img = float(F.mse_loss(pred_img, test_z).item())
            cos_img = float(F.cosine_similarity(pred_img, test_z, dim=1).mean().item())
            r1_img, r5_img = recall_at_k(pred_img, test_z)
            mse_txt = float(F.mse_loss(pred_txt, test_z).item())
        return {
            "zero_shot_img_mse": round(mse_img, 4),
            "zero_shot_img_cos": round(cos_img, 4),
            "zero_shot_img_R@1": round(r1_img, 4),
            "zero_shot_img_R@5": round(r5_img, 4),
            "in_modal_txt_mse": round(mse_txt, 4),
        }

    print(f"\n=== BENCHMARK 2B: ANISOTROPIC NOISE MATCHING (Thm 8c) vs ISOTROPIC (sigma_iso={sigma_iso:.3f}, cos={c_cos:.3f}) ===")
    out_2b = {"val_cos": round(c_cos, 4), "sigma_iso": round(sigma_iso, 4), "modes": {}}
    for mode in ("no_noise", "isotropic_matched", "anisotropic_thm8c"):
        runs = [train_and_eval(mode, seed=s) for s in (0, 1, 2)]
        agg = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0]}
        out_2b["modes"][mode] = agg
        print(
            f"  {mode:20s} | img MSE={agg['zero_shot_img_mse']:.4f} | "
            f"img cos={agg['zero_shot_img_cos']:.4f} | img R@1={agg['zero_shot_img_R@1']:.4f} | "
            f"img R@5={agg['zero_shot_img_R@5']:.4f}"
        )
    return out_2b


def main() -> None:
    r2a = benchmark_2a()
    r2b = benchmark_2b()
    out_path = Path(__file__).resolve().parent / "results_bench2.json"
    out_path.write_text(json.dumps({"bench_2a": r2a, "bench_2b": r2b}, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
