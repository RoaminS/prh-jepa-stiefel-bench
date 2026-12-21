#!/usr/bin/env python3
"""Axe B Benchmark 2B-CE: Discrete-Token Cross-Entropy Decoder Transfer (matching
captioner_noise.csv regime where clean text embeddings overfit with sigma=0).

Compares:
  - no_noise (sigma = 0)
  - isotropic_matched (prh/models.py:129, single scalar sigma = sqrt(c^-2 - 1))
  - anisotropic_thm8c (Theorem 8c exact Bayes-matched conditional distribution:
    h_sim = S_shrink h + Sigma_noise^{1/2} eps, Sigma_noise = I - Sigma Sigma^T)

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

from bench2_stiefel_anisotropic import stiefel_oas_whitened


def make_discrete_caption_world(
    n_total: int = 6000,
    n_tokens: int = 4,
    vocab_size: int = 32,
    d_a: int = 128,
    d_b: int = 64,
    seed: int = 11,
):
    """World states composed of `n_tokens` discrete semantic attributes (like object,
    action, color, scene in a caption), observed via two unequal-dimension encoders A (128D)
    and B (64D) with heterogeneous per-attribute alignment strength + nuisance tails."""
    rng = np.random.default_rng(seed)
    # Discrete multi-token targets [N, n_tokens]
    tokens = rng.integers(0, vocab_size, size=(n_total, n_tokens))
    # Embed each token slot into a clean 6-D semantic block -> k_shared = 24
    d_slot = 6
    k_shared = n_tokens * d_slot
    codebooks = [rng.standard_normal((vocab_size, d_slot)).astype(np.float32) for _ in range(n_tokens)]
    for cb in codebooks:
        cb /= np.linalg.norm(cb, axis=1, keepdims=True)
        cb *= math.sqrt(d_slot)
    Z_clean = np.concatenate([codebooks[t][tokens[:, t]] for t in range(n_tokens)], axis=1)  # [N, 24]

    # Modality B (text JEPA): encodes ALL 24 semantic dims cleanly (low noise) + 40 nuisance dims
    # Modality A (vision encoder): encodes semantic dims with HETEROGENEOUS alignment (top slots 0.90,
    # subtle slots 0.55) + 104 nuisance dims (including large variance spikes!)
    rho = np.repeat([0.92, 0.84, 0.72, 0.55], d_slot).astype(np.float32)
    Z_b = Z_clean + 0.12 * rng.standard_normal(Z_clean.shape).astype(np.float32)
    Z_a = rho * Z_clean + np.sqrt(1.0 - rho**2) * rng.standard_normal(Z_clean.shape).astype(np.float32)

    nuis_a = rng.standard_normal((n_total, d_a - k_shared)).astype(np.float32)
    nuis_b = rng.standard_normal((n_total, d_b - k_shared)).astype(np.float32)
    # Strong nuisance spikes in A, moderate in B
    scale_na = np.concatenate([np.linspace(3.5, 1.5, 12, dtype=np.float32), np.full(d_a - k_shared - 12, 0.6, dtype=np.float32)])
    scale_nb = np.full(d_b - k_shared, 0.65, dtype=np.float32)

    Qa, _ = np.linalg.qr(rng.standard_normal((d_a, d_a)))
    Qb, _ = np.linalg.qr(rng.standard_normal((d_b, d_b)))
    Xa = np.concatenate([Z_a, nuis_a * scale_na], axis=1) @ Qa.T.astype(np.float32)
    Xb = np.concatenate([Z_b, nuis_b * scale_nb], axis=1) @ Qb.T.astype(np.float32)
    return torch.from_numpy(Xa), torch.from_numpy(Xb), torch.from_numpy(tokens.astype(np.int64))


def main() -> None:
    Xa, Xb, tokens = make_discrete_caption_world()
    n_tokens, vocab_size = tokens.shape[1], 32
    # Splits: 4000 text-only decoder train, 1000 paired val, 1000 held-out test
    dec_b, dec_tok = Xb[:4000], tokens[:4000]
    val_a, val_b = Xa[4000:5000], Xb[4000:5000]
    test_a, test_b, test_tok = Xa[5000:], Xb[5000:], tokens[5000:]

    mu_a, mu_b = Xa[:5000].mean(0), Xb[:5000].mean(0)
    Wa, Wb, Q, _ = stiefel_oas_whitened(val_a - mu_a, val_b - mu_b, unpaired_a=Xa[:5000] - mu_a, unpaired_b=Xb[:5000] - mu_b)

    B_dec = (dec_b - mu_b) @ Wb
    B_val = (val_b - mu_b) @ Wb
    A_val_rot = (val_a - mu_a) @ Wa @ Q
    A_test_rot = (test_a - mu_a) @ Wa @ Q

    c_cos = float(F.cosine_similarity(A_val_rot, B_val, dim=1).mean().item())
    sigma_iso = math.sqrt(max(c_cos ** (-2) - 1.0, 0.0))

    # Theorem 8c exact anisotropic noise matching on validation pairs
    Sigma_cross = (B_val.T @ ((val_a - mu_a) @ Wa)) / len(val_a)
    U_s, s_vals, _ = torch.linalg.svd(Sigma_cross, full_matrices=False)
    s_c = s_vals.clamp(0.0, 0.999)
    S_shrink = U_s @ torch.diag(s_c) @ U_s.T
    S_noise_sqrt = U_s @ torch.diag(torch.sqrt((1.0 - s_c.pow(2)).clamp_min(1e-6))) @ U_s.T

    def run_mode(mode: str, seed: int) -> dict[str, float]:
        torch.manual_seed(seed)
        dec = nn.Sequential(
            nn.Linear(B_dec.shape[1], 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.GELU(),
            nn.Linear(192, n_tokens * vocab_size),
        )
        opt = torch.optim.AdamW(dec.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(500):
            idx = torch.randint(0, len(B_dec), (256,))
            h = B_dec[idx]
            y = dec_tok[idx]
            if mode == "no_noise":
                inp = F.normalize(h, dim=-1)
            elif mode == "isotropic_matched":
                hn = F.normalize(h, dim=-1)
                inp = F.normalize(hn + sigma_iso * torch.randn_like(hn) / math.sqrt(hn.shape[-1]), dim=-1)
            elif mode == "anisotropic_thm8c":
                h_sim = h @ S_shrink.T + torch.randn_like(h) @ S_noise_sqrt.T
                inp = F.normalize(h_sim, dim=-1)
            else:
                raise ValueError(mode)
            logits = dec(inp).view(-1, n_tokens, vocab_size)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

        dec.eval()
        with torch.no_grad():
            logits = dec(F.normalize(A_test_rot, dim=-1)).view(-1, n_tokens, vocab_size)
            ce = float(F.cross_entropy(logits.reshape(-1, vocab_size), test_tok.reshape(-1)).item())
            preds = logits.argmax(dim=-1)
            tok_acc = float((preds == test_tok).float().mean().item())
            exact_cap = float((preds == test_tok).all(dim=1).float().mean().item())
        return {"zero_shot_CE": round(ce, 4), "token_acc": round(tok_acc, 4), "exact_4tok_acc": round(exact_cap, 4)}

    print(f"=== BENCHMARK 2B-CE: DISCRETE MULTI-TOKEN DECODER (val_cos={c_cos:.3f}, sigma_iso={sigma_iso:.3f}) ===")
    out = {"val_cos": round(c_cos, 4), "sigma_iso": round(sigma_iso, 4), "modes": {}}
    for mode in ("no_noise", "isotropic_matched", "anisotropic_thm8c"):
        runs = [run_mode(mode, seed=s) for s in (0, 1, 2)]
        agg = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0]}
        out["modes"][mode] = agg
        print(
            f"  {mode:20s} | zero-shot CE={agg['zero_shot_CE']:.4f} | "
            f"token acc={agg['token_acc']:.4f} | exact 4-token caption acc={agg['exact_4tok_acc']:.4f}"
        )

    out_path = Path(__file__).resolve().parent / "results_bench2b_ce.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
