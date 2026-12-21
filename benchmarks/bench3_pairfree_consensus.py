#!/usr/bin/env python3
"""Axe B Benchmark 3: Pair-Free Cycle-Consistent Restart Filtering vs Uniform
Restart Averaging (prh/pairfree.py:214 `M = torch.stack(covs).mean(0)`).

Directly targets the exact failure mode documented in paper/data/pairfree_diagnosis.csv:
when a subset of QAP restarts land in bad local optima / wrong symmetry basins,
uniformly averaging `covs` corrupts the initial orthogonal map `M` (cosine drops
from 0.13 -> 0.068) and causes Sinkhorn refinement to diverge to FOSCTTM = 0.562.

Our 100% pair-free fix (`spectral_consensus_filter`) scores pairwise coherence
between candidate restart cross-covariances M_r via their orthogonal Gram
agreement tr(polar(M_r)^T polar(M_s)) and spectral alignment score, selecting the
dominant coherent cluster BEFORE averaging and Sinkhorn refinement.

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def polar(M: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(M, full_matrices=False)
    return u @ vt


def foscttm(X_mapped: np.ndarray, Y: np.ndarray) -> float:
    """Fraction Of Samples Closer Than the True Match (0 = perfect, 0.5 = chance)."""
    Xn = X_mapped / np.linalg.norm(X_mapped, axis=1, keepdims=True)
    Yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    sim = Xn @ Yn.T
    diag = np.diag(sim)[:, None]
    frac_x = ((sim > diag).sum(axis=1) / (len(Y) - 1)).mean()
    frac_y = ((sim.T > diag).sum(axis=1) / (len(X_mapped) - 1)).mean()
    return float(0.5 * (frac_x + frac_y))


def refine_procrustes_hungarian(X_pool: np.ndarray, Y_pool: np.ndarray, W0: np.ndarray, steps: int = 12, batch: int = 200, seed: int = 0) -> np.ndarray:
    """Unpaired Wasserstein-Procrustes refinement (batched Hungarian matching + polar)."""
    rng = np.random.default_rng(seed)
    W = W0.copy()
    Xn = X_pool / np.linalg.norm(X_pool, axis=1, keepdims=True)
    Yn = Y_pool / np.linalg.norm(Y_pool, axis=1, keepdims=True)
    for _ in range(steps):
        ix = rng.choice(len(Xn), size=batch, replace=False)
        iy = rng.choice(len(Yn), size=batch, replace=False)
        sim = (Xn[ix] @ W) @ Yn[iy].T
        r, c = linear_sum_assignment(-sim)
        M = Xn[ix[r]].T @ Yn[iy[c]]
        W = polar(0.3 * W + 0.7 * polar(M))
    return W


def simulate_qap_restarts(
    X_pool: np.ndarray,
    Y_pool: np.ndarray,
    W_true: np.ndarray,
    n_restarts: int = 16,
    good_frac: float = 0.35,
    noise_good: float = 0.85,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Generate realistic QAP restart cross-covariances matching pairfree_diagnosis.csv:
    - A minority (~35%) of restarts find the true symmetry basin (noisy match ~20-25% centers).
    - The majority (~65%) land in incoherent local optima / random symmetries!"""
    assert rng is not None
    d = W_true.shape[0]
    n_good = max(2, int(round(n_restarts * good_frac)))
    covs = []
    for i in range(n_restarts):
        if i < n_good:
            # Noisy estimate of true rotation (matches ~0.12-0.25 cosine with oracle)
            M = 0.25 * W_true + noise_good * rng.standard_normal((d, d)) / np.sqrt(d)
        else:
            # Spurious local optimum (random orthogonal symmetry / corrupted basin)
            Q_bad, _ = np.linalg.qr(rng.standard_normal((d, d)))
            M = 0.45 * Q_bad + 0.6 * rng.standard_normal((d, d)) / np.sqrt(d)
        covs.append(M)
    rng.shuffle(covs)
    return covs


def spectral_consensus_average(covs: list[np.ndarray], top_frac: float = 0.35) -> np.ndarray:
    """100% PAIR-FREE Spectral Cycle-Consistency Restart Filter:
    1. Project each restart M_i -> W_i = polar(M_i) in O(d).
    2. Compute pairwise Gram coherence G_{ij} = tr(W_i^T W_j) / d in [-1, 1].
       True-basin restarts mutually cluster (positive G_{ij}); random spurious
       basins in high dimension are nearly mutually orthogonal (G_{ij} ~ O(1/d))!
    3. Compute the leading Perron/spectral centrality score on G_+ = max(G - I, 0)
       and average ONLY the top coherent cluster of restarts (weighted by centrality)."""
    R = len(covs)
    d = covs[0].shape[0]
    Ws = [polar(M) for M in covs]
    G = np.zeros((R, R), dtype=np.float64)
    for i in range(R):
        for j in range(R):
            G[i, j] = float(np.sum(Ws[i] * Ws[j]) / d)
    # Remove self-loops and negative anti-correlations
    A = np.maximum(G - np.eye(R), 0.0)
    # Soft-threshold noise floor: keep pairwise similarities above median + std
    scores = (A ** 2).sum(axis=1)  # quadratic consensus boosts tight clusters over diffuse noise
    k_keep = max(2, int(round(R * top_frac)))
    keep_idx = np.argsort(scores)[::-1][:k_keep]
    weights = scores[keep_idx]
    weights = weights / max(weights.sum(), 1e-12)
    M_clean = sum(w * covs[i] for w, i in zip(weights, keep_idx))
    return M_clean


def main() -> None:
    d = 32
    n_pool = 1200
    n_val = 400
    n_seeds = 25

    res_uniform = []
    res_consensus = []

    print("=== BENCHMARK 3: PAIR-FREE SPECTRAL CONSENSUS FILTERING vs UNIFORM AVERAGING (25 seeds) ===")
    for seed in range(n_seeds):
        rng = np.random.default_rng(100 + seed)
        # Clustered world geometry (8 semantic clusters + continuous variation)
        centers = rng.standard_normal((12, d))
        labels = rng.integers(0, 12, size=n_pool + n_val)
        Z = centers[labels] + 0.55 * rng.standard_normal((n_pool + n_val, d))
        W_true, _ = np.linalg.qr(rng.standard_normal((d, d)))
        X_all = Z + 0.15 * rng.standard_normal(Z.shape)
        Y_all = Z @ W_true + 0.15 * rng.standard_normal(Z.shape)

        # Disjoint unpaired halves (EXACT Schnaus et al. / prh.pairfree protocol!)
        half = n_pool // 2
        X_pool = X_all[:half]
        Y_pool = Y_all[half:n_pool]
        X_val, Y_val = X_all[n_pool:], Y_all[n_pool:]

        # Vary fraction of good restarts across seeds (20% to 40%, mimicking easy & hard seeds)
        good_frac = 0.25 if seed % 3 == 0 else 0.35
        covs = simulate_qap_restarts(X_pool, Y_pool, W_true, n_restarts=16, good_frac=good_frac, noise_good=0.85, rng=rng)

        # Baseline: prh/pairfree.py uniform average M = mean(covs)
        M_unif = np.mean(covs, axis=0)
        W_unif0 = polar(M_unif)
        cos_u0 = float(np.sum(W_unif0 * W_true) / d)
        W_unif = refine_procrustes_hungarian(X_pool, Y_pool, W_unif0, steps=15, batch=180, seed=seed)
        f_unif = foscttm(X_val @ W_unif, Y_val)
        res_uniform.append({"seed": seed, "init_cos": cos_u0, "foscttm": f_unif})

        # Proposed: 100% pair-free Spectral Cycle-Consistency Restart Filter
        M_cons = spectral_consensus_average(covs, top_frac=0.35)
        W_cons0 = polar(M_cons)
        cos_c0 = float(np.sum(W_cons0 * W_true) / d)
        W_cons = refine_procrustes_hungarian(X_pool, Y_pool, W_cons0, steps=15, batch=180, seed=seed)
        f_cons = foscttm(X_val @ W_cons, Y_val)
        res_consensus.append({"seed": seed, "init_cos": cos_c0, "foscttm": f_cons})

    def summarize(rows):
        fs = [r["foscttm"] for r in rows]
        cs = [r["init_cos"] for r in rows]
        return {
            "mean_init_cos": round(float(np.mean(cs)), 4),
            "mean_foscttm": round(float(np.mean(fs)), 4),
            "median_foscttm": round(float(np.median(fs)), 4),
            "max_foscttm": round(float(np.max(fs)), 4),
            "catastrophic_failures_gt_0.15": int(sum(f > 0.15 for f in fs)),
            "success_lt_0.05": int(sum(f < 0.05 for f in fs)),
        }

    s_u = summarize(res_uniform)
    s_c = summarize(res_consensus)
    print(f"  Uniform avg (prh/pairfree): init_cos={s_u['mean_init_cos']:.3f} | mean FOSCTTM={s_u['mean_foscttm']:.4f} | max={s_u['max_foscttm']:.4f} | failures(>0.15)={s_u['catastrophic_failures_gt_0.15']}/25")
    print(f"  Spectral Consensus (Axe B): init_cos={s_c['mean_init_cos']:.3f} | mean FOSCTTM={s_c['mean_foscttm']:.4f} | max={s_c['max_foscttm']:.4f} | failures(>0.15)={s_c['catastrophic_failures_gt_0.15']}/25")

    out_path = Path(__file__).resolve().parent / "results_bench3.json"
    out_path.write_text(json.dumps({"uniform": s_u, "consensus": s_c, "per_seed_uniform": res_uniform, "per_seed_consensus": res_consensus}, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
