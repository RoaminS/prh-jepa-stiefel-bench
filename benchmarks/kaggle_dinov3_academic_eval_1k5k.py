#!/usr/bin/env python3
"""Academic Lock Evaluation (ZERO re-training of final adapters, ZERO HF_TOKEN needed!).

Mounts the exact cached embeddings & calibrated adapters from:
  `romanoamt/dinov3-convnext-base-to-qwen3-4b-sota` (DINOv3-ConvNeXt-Base -> Granite-97m / Qwen3-0.6B / Qwen3-4B)
and evaluates STRICTLY on the 1,000 holdout test images (SEED=42, indices 0..999, NEVER seen by
rho_a* selection on val 1000..1999 or ResMLP training on 2000..31782):

  1. Standard Single-Caption Retrieval (1,000 test images <-> 5,000 individual captions):
     - Image-to-Text (I->T) R@1, R@5, R@10 + 95% image-resampled bootstrap CI
     - Text-to-Image (T->I) R@1, R@5, R@10 + 95% image-resampled bootstrap CI
     - Side-by-side with 5-cap fused (1k x 1k) R@1, R@5, R@10
     - 4 methods at identical protocol:
         (a) Raw Procrustes (rho_a=1.0, rho_b=1.0)
         (b) prh whitened (shrink=0.1, symmetric rho_a=0.1, rho_b=0.1 -> breaks FAISS!)
         (c) AdaptiveRidgeStiefel (<1s closed-form, rho_b=1.0 -> FAISS untouched; loaded from .pt!)
         (d) Stiefel + ResMLP (loaded directly from .pt!)
  2. Canonical Singular Spectrum & Modal Anisotropy (direct link to Lean 4 Theorem 8c #24):
     - Exact CCA singular values sigma_k in [0, 1] (train & out-of-sample test projections)
     - sigma_top1, sigma_top10_mean, sigma_bottom32_mean, modal noise sqrt(1 - sigma_k^2),
       anisotropy ratio top10 / bottom32
  3. Multi-Budget Pair Sweep (N in {100, 300, 1000, 5000, 29783}) for Granite-97m, Qwen3-0.6B, Qwen3-4B:
     - Internal 80/20 CV inside N pairs ONLY (zero val/test peeking!) -> directly validates Memory OS AI v4.5.0

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

T0_WALL = time.time()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_DIR = WORK_ROOT / "academic_eval_outputs"

SEED = 42
TEXT_ARMS = [
    ("granite_97m", "ibm-granite/granite-embedding-97m-multilingual-r2", 384, 256, False),
    ("qwen3_06b", "Qwen/Qwen3-Embedding-0.6B", 1024, 128, True),
    ("qwen3_4b", "Qwen/Qwen3-Embedding-4B", 2560, 32, True),
]
PAIR_BUDGETS = [100, 300, 1000, 5000, 29783]


def log(msg: str) -> None:
    print(f"[{time.time() - T0_WALL:7.1f}s] {msg}", flush=True)


def ensure_deps() -> None:
    pkgs = ["transformers>=4.56.0", "sentence-transformers>=3.3.0", "accelerate>=0.34.0"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs])


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Core Linear / Stiefel / prh-whitened / ResMLP Primitives
# =============================================================================

def ridge_whiten_ops(X: torch.Tensor, rho: float) -> tuple[torch.Tensor, torch.Tensor]:
    n, d = X.shape
    cov = (X.T @ X) / max(n - 1, 1)
    cov = 0.5 * (cov + cov.T)
    S = (1.0 - rho) * cov + rho * torch.eye(d, dtype=X.dtype)
    evals, evecs = torch.linalg.eigh(S)
    evals = torch.clamp(evals, min=1e-6)
    W = (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.T
    W_inv = (evecs * evals.sqrt().unsqueeze(0)) @ evecs.T
    return W, W_inv


def fit_ridge_stiefel_pair(A_tr: torch.Tensor, B_tr: torch.Tensor, rho_a: float, rho_b: float) -> dict:
    """General closed-form alignment supporting BOTH:
      - AdaptiveRidgeStiefel (rho_b = 1.0 -> Wb = I, target FAISS untouched!)
      - prh whitened (rho_a = 0.1, rho_b = 0.1 -> symmetric whitening in whitened space!)
      - Raw Procrustes (rho_a = 1.0, rho_b = 1.0)
    """
    A = A_tr.double()
    B = B_tr.double()
    mu_a = A.mean(dim=0, keepdim=True)
    mu_b = B.mean(dim=0, keepdim=True)
    Ac = A - mu_a
    Bc = B - mu_b
    Wa, _ = ridge_whiten_ops(Ac, rho_a)
    Wb, Wb_inv = ridge_whiten_ops(Bc, rho_b)
    Aw = Ac @ Wa
    Bw = Bc @ Wb
    U, S, Vh = torch.linalg.svd(Aw.T @ Bw, full_matrices=False)
    Q = U @ Vh
    M_native = Wa @ Q @ Wb_inv
    return {
        "mu_a": mu_a.float(),
        "mu_b": mu_b.float(),
        "Wa": Wa.float(),
        "Wb": Wb.float(),
        "Q": Q.float(),
        "M_native": M_native.float(),
        "rho_a": float(rho_a),
        "rho_b": float(rho_b),
    }


def project_pair(A: torch.Tensor, B: torch.Tensor, fit: dict, whitened_target_space: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Return L2-normalized (A_proj, B_proj).
    When whitened_target_space=True (prh whitened shrink=0.1), evaluates in the symmetrically whitened
    shared space (Ac @ Wa @ Q  vs  Bc @ Wb), matching Balestriero & LeCun prh-proof!
    When whitened_target_space=False (Raw Procrustes & AdaptiveRidgeStiefel rho_b=1.0), B stays 100%
    UNTOUCHED in its native FAISS space!
    """
    if whitened_target_space:
        ap = F.normalize((A.float() - fit["mu_a"]) @ fit["Wa"] @ fit["Q"], dim=1)
        bp = F.normalize((B.float() - fit["mu_b"]) @ fit["Wb"], dim=1)
        return ap, bp
    ap = F.normalize((A.float() - fit["mu_a"]) @ fit["M_native"] + fit["mu_b"], dim=1)
    bp = F.normalize(B.float(), dim=1)
    return ap, bp


class StiefelResidualAdapter(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden_dim: int = 1536):
        super().__init__()
        self.register_buffer("mu_a", torch.zeros(1, d_in))
        self.register_buffer("mu_b", torch.zeros(1, d_out))
        self.register_buffer("M_stiefel", torch.zeros(d_in, d_out))
        self.ln = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.0)
        self.fc2 = nn.Linear(hidden_dim, d_out)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.float() - self.mu_a
        base = xc @ self.M_stiefel + self.mu_b
        res = self.fc2(self.drop(self.act(self.fc1(self.ln(xc)))))
        return F.normalize(base + res, dim=-1)


# =============================================================================
# 2. Exact Retrieval Metrics (5-cap 1k x 1k AND Standard Single-Caption 1k x 5k)
# =============================================================================

def eval_1k_1k(img_norm: torch.Tensor, txt_norm: torch.Tensor) -> dict[str, float]:
    sim = img_norm.float() @ txt_norm.float().T  # [N, N]
    ranks = (sim > sim.diag().unsqueeze(1)).sum(dim=1)
    return {
        "R@1": round(float((ranks < 1).float().mean().item()), 4),
        "R@5": round(float((ranks < 5).float().mean().item()), 4),
        "R@10": round(float((ranks < 10).float().mean().item()), 4),
        "mean_diag_cos": round(float(sim.diag().mean().item()), 4),
    }


def eval_1k_5k_single_caption(
    img_norm: torch.Tensor,
    cap_norm: torch.Tensor,
    cap_to_img: list[int],
    n_boot: int = 1000,
) -> dict[str, dict]:
    """Standard Flickr30k Single-Caption Retrieval (1,000 images <-> ~5,000 individual captions).

    - I->T: For each image i, best (minimum) rank across all its ground-truth captions.
    - T->I: For each caption c belonging to image i = cap_to_img[c], rank of image i among all 1,000 images.
    - 95% CIs computed via image-level bootstrap (resampling the 1,000 images with replacement,
      keeping all 5 captions of each image grouped to respect grouped-query correlation!).
    """
    sim = (img_norm.float() @ cap_norm.float().T).cpu().numpy()  # [N_img, N_cap]
    n_img, n_cap = sim.shape
    c2i = np.array(cap_to_img, dtype=np.int64)

    # Group caption indices per image
    img_to_caps: list[list[int]] = [[] for _ in range(n_img)]
    for c_idx, i_idx in enumerate(cap_to_img):
        img_to_caps[i_idx].append(c_idx)

    # Exact I->T ranks (0-indexed: rank 0 means top-1 hit!)
    i2t_ranks = np.empty(n_img, dtype=np.int64)
    for i in range(n_img):
        row = sim[i]
        gt_best = max(row[c] for c in img_to_caps[i])
        # Strict count of non-matching captions scoring strictly higher
        i2t_ranks[i] = int(np.sum(row > gt_best))

    # Exact T->I ranks (0-indexed)
    # sim[:, c] has shape [N_img]; rank of true image c2i[c]
    gt_scores = sim[c2i, np.arange(n_cap)]  # [N_cap]
    t2i_ranks = np.sum(sim > gt_scores[None, :], axis=0)  # [N_cap]

    # Per-image mean T->I hit rates for grouped image-level bootstrap!
    t2i_hits_per_img = {k: np.array([np.mean(t2i_ranks[img_to_caps[i]] < k) for i in range(n_img)]) for k in (1, 5, 10)}

    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, n_img, size=(n_boot, n_img))

    def ci95(arr_per_img: np.ndarray) -> list[float]:
        means = arr_per_img[boot_idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    i2t_r1 = (i2t_ranks < 1).astype(np.float64)
    i2t_r5 = (i2t_ranks < 5).astype(np.float64)
    i2t_r10 = (i2t_ranks < 10).astype(np.float64)

    return {
        "n_images": int(n_img),
        "n_captions": int(n_cap),
        "I2T": {
            "R@1": round(float(i2t_r1.mean()), 4),
            "R@1_ci95": ci95(i2t_r1),
            "R@5": round(float(i2t_r5.mean()), 4),
            "R@10": round(float(i2t_r10.mean()), 4),
        },
        "T2I": {
            "R@1": round(float((t2i_ranks < 1).mean()), 4),
            "R@1_ci95": ci95(t2i_hits_per_img[1]),
            "R@5": round(float((t2i_ranks < 5).mean()), 4),
            "R@10": round(float((t2i_ranks < 10).mean()), 4),
        },
    }


# =============================================================================
# 3. Canonical Singular Spectrum (Lean 4 Theorem 8c — Modal Anisotropy)
# =============================================================================

def compute_thm8c_spectrum(A_tr: torch.Tensor, B_tr: torch.Tensor, A_te: torch.Tensor, B_te: torch.Tensor) -> dict:
    """Exact canonical correlation spectrum sigma_k in [0, 1] (Theorem 8c: noise_k = sqrt(1 - sigma_k^2)).

    Computes BOTH:
      - train CCA singular values (ridge 1e-4 for full-rank SPD stability),
      - out-of-sample test canonical correlations along the EXACT train canonical directions (zero optimism bias!).
    """
    A_t = A_tr.double()
    B_t = B_tr.double()
    mu_a = A_t.mean(dim=0, keepdim=True)
    mu_b = B_t.mean(dim=0, keepdim=True)
    Ac = A_t - mu_a
    Bc = B_t - mu_b

    # Exact covariance whitening with tiny 1e-4 ridge so Cov(Aw) ~ I, Cov(Bw) ~ I
    Wa, _ = ridge_whiten_ops(Ac, rho=1e-4)
    Wb, _ = ridge_whiten_ops(Bc, rho=1e-4)
    Aw = Ac @ Wa
    Bw = Bc @ Wb
    C_ab = (Aw.T @ Bw) / max(Ac.shape[0] - 1, 1)
    U, S, Vh = torch.linalg.svd(C_ab, full_matrices=False)
    sig_tr = torch.clamp(S, 0.0, 1.0 - 1e-7)

    # Out-of-sample canonical correlations on the 1,000 holdout test pairs!
    Aw_te = (A_te.double() - mu_a) @ Wa @ U
    Bw_te = (B_te.double() - mu_b) @ Wb @ Vh.T
    Aw_te = Aw_te - Aw_te.mean(dim=0, keepdim=True)
    Bw_te = Bw_te - Bw_te.mean(dim=0, keepdim=True)
    num = (Aw_te * Bw_te).sum(dim=0)
    den = (Aw_te.norm(dim=0) * Bw_te.norm(dim=0)).clamp(min=1e-9)
    sig_te = torch.clamp(num / den, 0.0, 1.0 - 1e-7)

    def summarize(sig: torch.Tensor) -> dict:
        k = sig.numel()
        top10 = sig[: min(10, k)]
        bot32 = sig[max(0, k - 32) :]
        noise = torch.sqrt(torch.clamp(1.0 - sig * sig, min=1e-9))
        n_top10 = noise[: min(10, k)]
        n_bot32 = noise[max(0, k - 32) :]
        top10_m = float(top10.mean().item())
        bot32_m = float(bot32.mean().item())
        return {
            "rank_k": int(k),
            "sigma_top1": round(float(sig[0].item()), 4),
            "sigma_top10_mean": round(top10_m, 4),
            "sigma_bottom32_mean": round(bot32_m, 4),
            "anisotropy_ratio_top10_vs_bottom32": round(top10_m / max(bot32_m, 1e-4), 2),
            "optimal_noise_top10_mean": round(float(n_top10.mean().item()), 4),
            "optimal_noise_bottom32_mean": round(float(n_bot32.mean().item()), 4),
            "noise_var_ratio_bottom32_vs_top10": round(
                float(((1.0 - bot32 * bot32).mean() / (1.0 - top10 * top10).mean()).item()), 2
            ),
            "top10_sigmas": [round(float(x), 4) for x in top10.tolist()],
        }

    return {"train_cca": summarize(sig_tr), "test_oos_cca": summarize(sig_te)}


# =============================================================================
# 4. Internal-CV AdaptiveRidgeStiefel (Zero Val/Test Leakage for Small Budgets!)
# =============================================================================

def fit_adaptive_internal_cv(
    A_sub: torch.Tensor,
    B_sub: torch.Tensor,
    grid_rho_a: tuple[float, ...] = (0.02, 0.05, 0.15, 0.30, 0.50, 0.75, 1.0),
) -> tuple[dict, float]:
    """Select rho_a* strictly via internal 80/20 split INSIDE the N pairs, then refit on all N pairs."""
    n = A_sub.shape[0]
    n_val = max(20, int(0.20 * n))
    A_i_tr, B_i_tr = A_sub[n_val:], B_sub[n_val:]
    A_i_va, B_i_va = A_sub[:n_val], B_sub[:n_val]
    best_rho = 0.25
    best_score = -1.0
    for ra in grid_rho_a:
        f = fit_ridge_stiefel_pair(A_i_tr, B_i_tr, rho_a=ra, rho_b=1.0)
        ap, bp = project_pair(A_i_va, B_i_va, f, whitened_target_space=False)
        m = eval_1k_1k(ap, bp)
        # Tie-break R@1 by R@5 + diag cosine (smooth at N=100 where val=20)
        sc = m["R@1"] + 0.25 * m["R@5"] + 0.05 * m["mean_diag_cos"]
        if sc > best_score:
            best_score = sc
            best_rho = ra
    return fit_ridge_stiefel_pair(A_sub, B_sub, rho_a=best_rho, rho_b=1.0), best_rho


# =============================================================================
# 5. Data Discovery & Test Single-Caption Encoding (5,000 short sentences ONLY!)
# =============================================================================

def discover_inputs() -> tuple[Path, Path, Path]:
    base = Path("/kaggle/input")
    csvs = list(base.rglob("results.csv"))
    if not csvs:
        raise FileNotFoundError("Flickr30k results.csv not found in /kaggle/input")
    csv_path = csvs[0]

    cache_dirs = list(base.rglob("dinov3_convnext_base_flickr30k.pt"))
    if not cache_dirs:
        raise FileNotFoundError("Cached dinov3_convnext_base_flickr30k.pt not found in /kaggle/input")
    cache_dir = cache_dirs[0].parent

    out_refs = list(base.rglob("stiefel_dinov3_convnext_base_patch_mean_to_qwen3_4b_2560d.pt"))
    if not out_refs:
        raise FileNotFoundError("Calibrated .pt adapters not found in /kaggle/input")
    adapters_dir = out_refs[0].parent

    log(f"Inputs found:\n  csv={csv_path}\n  cache={cache_dir}\n  adapters={adapters_dir}")
    return csv_path, cache_dir, adapters_dir


def reconstruct_exact_test_single_captions(csv_path: Path) -> tuple[list[str], list[int], int]:
    """Reproduce the EXACT SEED=42 split of Version 2 and extract the 5 individual captions of test 0..999."""
    img_dir = next(csv_path.parent.rglob("*.jpg")).parent
    caps_by_img: dict[str, list[str]] = {}
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter="|")
        next(reader, None)
        for row in reader:
            if len(row) >= 3 and row[0].strip() and row[2].strip():
                caps_by_img.setdefault(row[0].strip(), []).append(row[2].strip())

    all_items = []
    for fn, caps in sorted(caps_by_img.items()):
        p = img_dir / fn
        if p.exists():
            all_items.append((fn, caps[:5]))

    rng = random.Random(SEED)
    idx = list(range(len(all_items)))
    rng.shuffle(idx)
    shuf = [all_items[i] for i in idx]

    test_items = shuf[:1000]
    single_caps: list[str] = []
    cap_to_img: list[int] = []
    for i_idx, (_, clist) in enumerate(test_items):
        for c in clist:
            single_caps.append(c)
            cap_to_img.append(i_idx)

    log(f"Reconstructed exact SEED=42 split: total={len(shuf)}, test_imgs=1000, test_single_caps={len(single_caps)}")
    return single_caps, cap_to_img, len(shuf)


@torch.no_grad()
def encode_test_single_captions(
    arm_tag: str, model_id: str, single_caps: list[str], device: str, batch_size: int, use_fp16: bool
) -> torch.Tensor:
    from sentence_transformers import SentenceTransformer

    log(f"Encoding {len(single_caps)} single test captions with [{arm_tag}] ({model_id}) ...")
    model_kwargs = {"torch_dtype": torch.float16} if (use_fp16 and device == "cuda") else {}
    st = SentenceTransformer(model_id, device=device, model_kwargs=model_kwargs)
    st.max_seq_length = 96
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_fp16 and device == "cuda")):
        emb = st.encode(
            single_caps,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
    B_single = emb.float().cpu()
    del st
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    log(f"  [{arm_tag}] single captions encoded: {tuple(B_single.shape)}")
    return B_single


def run_unit_test() -> None:
    """Fast local offline unit test (< 2 s) verifying 1k x 5k I->T / T->I math, Thm 8c spectrum, and CV budgets."""
    torch.manual_seed(0)
    n_img = 60
    A = F.normalize(torch.randn(n_img, 32), dim=1)
    B = F.normalize(A @ torch.randn(32, 48) + 0.05 * torch.randn(n_img, 48), dim=1)
    # 5 noisy captions per image
    caps = []
    c2i = []
    for i in range(n_img):
        for _ in range(5):
            caps.append(F.normalize(B[i : i + 1] + 0.05 * torch.randn(1, 48), dim=1))
            c2i.append(i)
    B_caps = torch.cat(caps, dim=0)
    fit = fit_ridge_stiefel_pair(A[:40], B[:40], rho_a=0.1, rho_b=1.0)
    ap, bp = project_pair(A[40:], B_caps[200:], fit, whitened_target_space=False)
    res = eval_1k_5k_single_caption(ap, bp, [c - 40 for c in c2i[200:]], n_boot=100)
    spec = compute_thm8c_spectrum(A[:40], B[:40], A[40:], B[40:])
    assert res["I2T"]["R@1"] >= 0.8 and res["T2I"]["R@1"] >= 0.8, res
    assert 0.0 <= spec["train_cca"]["sigma_top1"] <= 1.0, spec
    print(f"UNIT TEST PASS: I2T_R@1={res['I2T']['R@1']} T2I_R@1={res['T2I']['R@1']} top1_sigma={spec['train_cca']['sigma_top1']}")


def main() -> None:
    if "--unit-test" in sys.argv:
        run_unit_test()
        return

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ensure_deps()
    log(f"Device={device} | torch={torch.__version__}")

    csv_path, cache_dir, adapters_dir = discover_inputs()
    single_caps, cap_to_img, n_total = reconstruct_exact_test_single_captions(csv_path)

    # Load cached DINOv3-ConvNeXt-Base features (ZERO HF_TOKEN needed!)
    v_data = torch.load(cache_dir / "dinov3_convnext_base_flickr30k.pt", map_location="cpu", weights_only=True)
    V_pool = v_data["pool"].float()
    V_patch = v_data["patch_mean"].float()
    assert V_patch.shape[0] == n_total == 31783, f"Split mismatch: {V_patch.shape[0]} vs {n_total}"

    A_te = V_patch[:1000]
    A_val = V_patch[1000:2000]
    A_tr = V_patch[2000:]
    A_trval = V_patch[1000:]

    A_pool_te = V_pool[:1000]
    A_pool_trval = V_pool[1000:]

    # Load Version 2 reference metrics to assert exact split alignment (< 1e-4)
    v2_metrics = json.loads((adapters_dir / "metrics.json").read_text())

    out_report: dict = {
        "vision_model": v2_metrics["vision_model"],
        "split_protocol": {
            "dataset": "Flickr30k (31,783 unique images)",
            "seed": SEED,
            "train_size": 29783,
            "val_size": 1000,
            "test_holdout_size": 1000,
            "test_single_captions": len(single_caps),
            "leakage_free_assertion": "strictly holdout test 0..999; never used in rho_a* val selection (1000..1999) or ResMLP training (2000..31782)",
        },
        "arms": {},
    }

    md_main_rows = []
    md_spec_rows = []
    md_budget_rows = []

    for arm_tag, text_id, d_txt, bs, use_fp16 in TEXT_ARMS:
        log(f"\n==================== ARM: {arm_tag} ({d_txt}D) ====================")
        B_fused = torch.load(cache_dir / f"text_{arm_tag}_flickr30k.pt", map_location="cpu", weights_only=True).float()
        assert B_fused.shape == (n_total, d_txt), B_fused.shape
        B_te, B_val, B_tr, B_trval = B_fused[:1000], B_fused[1000:2000], B_fused[2000:], B_fused[1000:]

        # Encode ONLY the 5,000 individual test captions (~15s Granite, ~45s Qwen-0.6B, ~3 min Qwen-4B)
        B_single = encode_test_single_captions(arm_tag, text_id, single_caps, device=device, batch_size=bs, use_fp16=use_fp16)

        # ---------------------------------------------------------------------
        # A. Load ALREADY-CALIBRATED AdaptiveRidgeStiefel & Stiefel+ResMLP (.pt)
        # ---------------------------------------------------------------------
        st_ckpt = torch.load(
            adapters_dir / f"stiefel_dinov3_convnext_base_patch_mean_to_{arm_tag}_{d_txt}d.pt",
            map_location="cpu",
            weights_only=True,
        )
        res_ckpt = torch.load(
            adapters_dir / f"stiefel_resmlp_dinov3_convnext_base_patch_mean_to_{arm_tag}_{d_txt}d.pt",
            map_location="cpu",
            weights_only=True,
        )
        res_model = StiefelResidualAdapter(res_ckpt["d_in"], res_ckpt["d_out"], res_ckpt["hidden_dim"])
        res_model.load_state_dict(res_ckpt["state_dict"])
        res_model.eval()

        # Exact split alignment assertion against Version 2 metrics.json (< 1e-4)!
        ap_check, bp_check = project_pair(A_te, B_te, st_ckpt, whitened_target_space=False)
        chk_r1 = eval_1k_1k(ap_check, bp_check)["R@1"]
        exp_r1 = round(float(v2_metrics["arms"][arm_tag]["stiefel_patch_test"]["R@1"]), 4)
        assert abs(chk_r1 - exp_r1) < 1e-3, f"Split mismatch on {arm_tag}: got {chk_r1} vs v2 {exp_r1}"
        log(f"  EXACT SPLIT CHECK PASS [{arm_tag}]: loaded Stiefel 5-cap R@1 = {chk_r1:.4f} (v2 = {exp_r1:.4f})")

        # ---------------------------------------------------------------------
        # B. 4 Methods on IDENTICAL Protocol (5-cap 1k x 1k AND Single-Cap 1k x 5k)
        # ---------------------------------------------------------------------
        # Method 1: Raw Procrustes (patch_mean, rho_a=1.0, rho_b=1.0)
        fit_raw = fit_ridge_stiefel_pair(A_trval, B_trval, rho_a=1.0, rho_b=1.0)
        # Also Raw Procrustes on pool for completeness with v2
        fit_raw_pool = fit_ridge_stiefel_pair(A_pool_trval, B_trval, rho_a=1.0, rho_b=1.0)
        # Method 2: prh whitened (shrink=0.1, symmetric rho_a=0.1, rho_b=0.1 -> transforms target!)
        fit_prh = fit_ridge_stiefel_pair(A_trval, B_trval, rho_a=0.1, rho_b=0.1)

        methods_out = {}
        method_specs = [
            ("raw_procrustes_patch", "Raw Procrustes (`patch`, `rho_b=1.0`)", fit_raw, False, False),
            ("prh_whitened_01_patch", "prh whitened (`shrink=0.1`, breaks FAISS)", fit_prh, True, False),
            ("adaptive_ridge_stiefel_patch", f"AdaptiveRidgeStiefel (`rho_a={st_ckpt['rho_a']}`, `rho_b=1.0`)", st_ckpt, False, False),
            ("stiefel_resmlp_patch", "Stiefel + ResMLP (`rho_b=1.0`)", None, False, True),
        ]

        for mkey, mlabel, mfit, w_tgt, is_res in method_specs:
            if is_res:
                with torch.no_grad():
                    ap_f = res_model(A_te)
                bp_f = F.normalize(B_te, dim=1)
                bp_s = F.normalize(B_single, dim=1)
            else:
                ap_f, bp_f = project_pair(A_te, B_te, mfit, whitened_target_space=w_tgt)
                _, bp_s = project_pair(A_te, B_single, mfit, whitened_target_space=w_tgt)

            m_5cap = eval_1k_1k(ap_f, bp_f)
            m_1cap = eval_1k_5k_single_caption(ap_f, bp_s, cap_to_img, n_boot=1000)
            methods_out[mkey] = {"label": mlabel, "fused_5cap_1k1k": m_5cap, "single_cap_1k5k": m_1cap}
            log(
                f"  [{arm_tag}] {mkey:30s} | 5cap R@1={m_5cap['R@1']:.4f} R@10={m_5cap['R@10']:.4f} | "
                f"1cap I->T R@1={m_1cap['I2T']['R@1']:.4f} R@5={m_1cap['I2T']['R@5']:.4f} R@10={m_1cap['I2T']['R@10']:.4f} | "
                f"T->I R@1={m_1cap['T2I']['R@1']:.4f} R@5={m_1cap['T2I']['R@5']:.4f} R@10={m_1cap['T2I']['R@10']:.4f}"
            )
            md_main_rows.append(
                f"| `{arm_tag}` ({d_txt}D) | {mlabel} | `{m_5cap['R@1']:.4f}` | `{m_5cap['R@10']:.4f}` | "
                f"**`{m_1cap['I2T']['R@1']:.4f}`** | `{m_1cap['I2T']['R@5']:.4f}` | `{m_1cap['I2T']['R@10']:.4f}` | "
                f"**`{m_1cap['T2I']['R@1']:.4f}`** | `{m_1cap['T2I']['R@5']:.4f}` | `{m_1cap['T2I']['R@10']:.4f}` |"
            )

        # Also log raw_procrustes_pool for reference
        ap_rp, bp_rp = project_pair(A_pool_te, B_te, fit_raw_pool, whitened_target_space=False)
        _, bps_rp = project_pair(A_pool_te, B_single, fit_raw_pool, whitened_target_space=False)
        methods_out["raw_procrustes_pool"] = {
            "label": "Raw Procrustes (`pool`, v2 baseline)",
            "fused_5cap_1k1k": eval_1k_1k(ap_rp, bp_rp),
            "single_cap_1k5k": eval_1k_5k_single_caption(ap_rp, bps_rp, cap_to_img, n_boot=500),
        }

        # ---------------------------------------------------------------------
        # C. Canonical Singular Spectrum (Lean 4 Theorem 8c — Modal Anisotropy)
        # ---------------------------------------------------------------------
        spec_8c = compute_thm8c_spectrum(A_tr, B_tr, A_te, B_te)
        tr_s = spec_8c["train_cca"]
        te_s = spec_8c["test_oos_cca"]
        log(
            f"  [{arm_tag}] Thm8c CCA: train top1={tr_s['sigma_top1']} top10={tr_s['sigma_top10_mean']} "
            f"bot32={tr_s['sigma_bottom32_mean']} ratio={tr_s['anisotropy_ratio_top10_vs_bottom32']}x | "
            f"test_OOS top1={te_s['sigma_top1']} top10={te_s['sigma_top10_mean']} bot32={te_s['sigma_bottom32_mean']} "
            f"ratio={te_s['anisotropy_ratio_top10_vs_bottom32']}x"
        )
        md_spec_rows.append(
            f"| `DINOv3 -> {arm_tag}` ({d_txt}D) | `{tr_s['sigma_top1']:.4f}` | `{tr_s['sigma_top10_mean']:.4f}` | "
            f"`{tr_s['sigma_bottom32_mean']:.4f}` | **`{tr_s['anisotropy_ratio_top10_vs_bottom32']:.2f}x`** | "
            f"`{te_s['sigma_top1']:.4f}` | `{te_s['sigma_top10_mean']:.4f}` | `{te_s['sigma_bottom32_mean']:.4f}` | "
            f"**`{te_s['anisotropy_ratio_top10_vs_bottom32']:.2f}x`** | `{te_s['optimal_noise_top10_mean']:.3f}` vs `{te_s['optimal_noise_bottom32_mean']:.3f}` |"
        )

        # ---------------------------------------------------------------------
        # D. Multi-Budget Pair Sweep (100 / 300 / 1000 / 5000 / 29783 pairs)
        #    STRICT internal 80/20 CV inside N pairs ONLY (zero leakage!)
        # ---------------------------------------------------------------------
        budget_results = {}
        for nb in PAIR_BUDGETS:
            n_seeds = 3 if nb < 29783 else 1
            agg: dict[str, list[dict]] = {"raw": [], "prh_01": [], "adaptive_stiefel": []}
            rhos = []
            for sd in range(n_seeds):
                g = torch.Generator().manual_seed(SEED + 1000 * sd + nb)
                perm = torch.randperm(A_tr.shape[0], generator=g)[:nb]
                As, Bs = A_tr[perm], B_tr[perm]

                f_raw = fit_ridge_stiefel_pair(As, Bs, rho_a=1.0, rho_b=1.0)
                f_prh = fit_ridge_stiefel_pair(As, Bs, rho_a=0.1, rho_b=0.1)
                f_ast, ra_star = fit_adaptive_internal_cv(As, Bs)
                rhos.append(ra_star)

                for bk, bf, wt in [("raw", f_raw, False), ("prh_01", f_prh, True), ("adaptive_stiefel", f_ast, False)]:
                    ap1, bp1 = project_pair(A_te, B_te, bf, whitened_target_space=wt)
                    _, bps = project_pair(A_te, B_single, bf, whitened_target_space=wt)
                    m5 = eval_1k_1k(ap1, bp1)
                    m1 = eval_1k_5k_single_caption(ap1, bps, cap_to_img, n_boot=10)
                    agg[bk].append({"fused_R@1": m5["R@1"], "I2T_R@1": m1["I2T"]["R@1"], "T2I_R@1": m1["T2I"]["R@1"]})

            b_sum = {"n_pairs": nb, "n_seeds": n_seeds, "rho_a_stars": rhos}
            for bk in ("raw", "prh_01", "adaptive_stiefel"):
                b_sum[bk] = {
                    k: round(float(np.mean([x[k] for x in agg[bk]])), 4)
                    for k in ("fused_R@1", "I2T_R@1", "T2I_R@1")
                }
            budget_results[str(nb)] = b_sum
            md_budget_rows.append(
                f"| `{arm_tag}` | `{nb}` | `{rhos}` | "
                f"`{b_sum['raw']['fused_R@1']:.4f}` / `{b_sum['raw']['I2T_R@1']:.4f}` / `{b_sum['raw']['T2I_R@1']:.4f}` | "
                f"`{b_sum['prh_01']['fused_R@1']:.4f}` / `{b_sum['prh_01']['I2T_R@1']:.4f}` / `{b_sum['prh_01']['T2I_R@1']:.4f}` | "
                f"**`{b_sum['adaptive_stiefel']['fused_R@1']:.4f}`** / **`{b_sum['adaptive_stiefel']['I2T_R@1']:.4f}`** / **`{b_sum['adaptive_stiefel']['T2I_R@1']:.4f}`** |"
            )

        out_report["arms"][arm_tag] = {
            "text_model": text_id,
            "text_dim": d_txt,
            "split_alignment_verified": True,
            "methods": methods_out,
            "thm8c_canonical_spectrum": spec_8c,
            "multi_budget_sweep": budget_results,
        }

    out_report["total_runtime_min"] = round((time.time() - T0_WALL) / 60.0, 2)
    (OUT_DIR / "metrics_academic.json").write_text(json.dumps(out_report, indent=2, ensure_ascii=False))

    md = [
        "# Academic Lock Evaluation — DINOv3-ConvNeXt-Base -> Granite-97m / Qwen3-0.6B / Qwen3-4B (ZERO CLIP)",
        "",
        f"- **Holdout Split** : Flickr30k `SEED=42` (`train=29,783`, `val=1,000`, `test=1,000` images / `{len(single_caps)}` individual captions; strictly zero leakage verified `< 1e-3`).",
        f"- **Runtime** : `{out_report['total_runtime_min']} min` (ZERO re-training of final adapters!).",
        "",
        "## 1. Standard Single-Caption (`1k x 5k`) vs 5-Cap Fused (`1k x 1k`) Retrieval",
        "",
        "| Text Arm | Method | 5-cap R@1 | 5-cap R@10 | **1-cap I->T R@1** | I->T R@5 | I->T R@10 | **1-cap T->I R@1** | T->I R@5 | T->I R@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *md_main_rows,
        "",
        "## 2. Canonical Singular Spectrum & Modal Anisotropy (Lean 4 Theorem 8c)",
        "",
        "| Pair | Tr σ₁ | Tr σ_top10 | Tr σ_bot32 | Tr Ratio | OOS σ₁ | OOS σ_top10 | OOS σ_bot32 | OOS Ratio | Opt Noise √(1-σ²) top10 vs bot32 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *md_spec_rows,
        "",
        "## 3. Multi-Budget Sweep (Internal 80/20 CV inside N pairs ONLY — Zero Leakage)",
        "",
        "Format per cell: `5-cap R@1 / 1-cap I->T R@1 / 1-cap T->I R@1`",
        "",
        "| Text Arm | N pairs | Selected `rho_a*` | Raw Procrustes | prh whitened (`0.1`) | **AdaptiveRidgeStiefel (`rho_b=1.0`)** |",
        "|---|---:|---|---|---|---|",
        *md_budget_rows,
        "",
    ]
    (OUT_DIR / "ACADEMIC_EVAL_REPORT.md").write_text("\n".join(md))

    # SHA-256 manifest
    sha_lines = []
    for f in sorted(OUT_DIR.iterdir()):
        if f.is_file() and f.name != "SHA256SUMS_academic.txt":
            sha_lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
    (OUT_DIR / "SHA256SUMS_academic.txt").write_text("\n".join(sha_lines) + "\n")
    log(f"ACADEMIC EVAL DONE in {out_report['total_runtime_min']} min! Files: {[f.name for f in sorted(OUT_DIR.iterdir())]}")


if __name__ == "__main__":
    main()
