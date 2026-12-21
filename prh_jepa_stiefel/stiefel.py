"""Unequal-dimension Stiefel alignment, zero-init ResMLP, and Theorem 8(c) modal noise.

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _eig_and_oas(x_centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Symmetric eigendecomposition and Oracle Approximating Shrinkage (OAS) coefficient."""
    x = x_centered.double()
    n, p = x.shape
    cov = (x.T @ x) / max(n, 1)
    cov = 0.5 * (cov + cov.T)
    tr_s = torch.trace(cov)
    tr_s2 = (cov * cov).sum()
    num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    den = (n + 1.0 - 2.0 / p) * (tr_s2 - tr_s * tr_s / p)
    rho_oas = float(torch.clamp(num / den.clamp_min(1e-12), 0.0, 1.0).item())
    evals, evecs = torch.linalg.eigh(cov)
    return evals, evecs, float((tr_s / p).item()), rho_oas


def _shrunk_whiteners_from_eig(
    evals: torch.Tensor,
    evecs: torch.Tensor,
    mean_var: float,
    rho: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return whitener W = S_rho^{-1/2} and un-whitener W_inv = S_rho^{1/2}."""
    ev = ((1.0 - rho) * evals + rho * mean_var).clamp_min(1e-8)
    w = (evecs @ torch.diag(ev.rsqrt()) @ evecs.T).float()
    w_inv = (evecs @ torch.diag(ev.sqrt()) @ evecs.T).float()
    return w, w_inv


def anisotropic_modal_noise_matrices(
    sigma: torch.Tensor,
    u_b: torch.Tensor,
    max_sigma: float = 0.999,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Theorem 8(c) Bayes-matched conditional shrinkage and noise-sqrt matrices.

    Given canonical singular values `sigma` in [0, 1] and target singular basis `u_b`,
    returns `(S_shrink, S_noise_sqrt)` such that:
        h_sim = h_whitened @ S_shrink.T + eps @ S_noise_sqrt.T
    matches the exact cross-modal second-moment residual covariance `I - Sigma Sigma^T >= 0`.
    """
    s = sigma.float().clamp(0.0, max_sigma)
    ub = u_b.float()
    s_shrink = ub @ torch.diag(s) @ ub.T
    s_noise_sqrt = ub @ torch.diag(torch.sqrt((1.0 - s.pow(2)).clamp_min(1e-6))) @ ub.T
    return s_shrink, s_noise_sqrt


@dataclass
class OASStiefelAdapter:
    """Unequal-dimension OAS-Whitened Stiefel Adapter (Theorems 7 & 8a-c).

    Maps source embeddings `x` in R^{d_a} into target space R^{d_b}:
    - `map_native(x)`: projects into B's NATIVE metric (`(x - mu_a) @ Wa @ Q @ Wb_inv + mu_b`),
      leaving existing target vector stores / FAISS indices completely untouched.
    - `map_whitened(x)`: projects into isotropic whitened space (`(x - mu_a) @ Wa @ Q`).
    """

    mu_a: torch.Tensor
    mu_b: torch.Tensor
    Wa: torch.Tensor
    Wb: torch.Tensor
    Wb_inv: torch.Tensor
    Q: torch.Tensor
    sigma: torch.Tensor
    U_b: torch.Tensor

    @property
    def M_native(self) -> torch.Tensor:
        """Combined linear projection matrix `Wa @ Q @ Wb_inv` in shape `[d_a, d_b]`."""
        return self.Wa @ self.Q @ self.Wb_inv

    @classmethod
    def fit(
        cls,
        pairs_a: torch.Tensor,
        pairs_b: torch.Tensor,
        unpaired_a: torch.Tensor | None = None,
        unpaired_b: torch.Tensor | None = None,
    ) -> "OASStiefelAdapter":
        pool_a = pairs_a if unpaired_a is None else unpaired_a
        pool_b = pairs_b if unpaired_b is None else unpaired_b
        mu_a = pool_a.float().mean(0)
        mu_b = pool_b.float().mean(0)
        eva_a, vec_a, mv_a, rho_a = _eig_and_oas(pool_a.float() - mu_a)
        eva_b, vec_b, mv_b, rho_b = _eig_and_oas(pool_b.float() - mu_b)
        wa, _ = _shrunk_whiteners_from_eig(eva_a, vec_a, mv_a, rho_a)
        wb, wb_inv = _shrunk_whiteners_from_eig(eva_b, vec_b, mv_b, rho_b)
        za = (pairs_a.float() - mu_a) @ wa
        zb = (pairs_b.float() - mu_b) @ wb
        cross = (za.double().T @ zb.double()) / max(len(pairs_a), 1)
        u, s, vt = torch.linalg.svd(cross, full_matrices=False)
        q = (u @ vt).float()
        return cls(
            mu_a=mu_a,
            mu_b=mu_b,
            Wa=wa,
            Wb=wb,
            Wb_inv=wb_inv,
            Q=q,
            sigma=s.float().clamp(0.0, 1.0),
            U_b=vt.T.float(),
        )

    def map_whitened(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mu_a) @ self.Wa @ self.Q

    def map_native(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mu_a) @ self.M_native + self.mu_b

    def anisotropic_noise_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        return anisotropic_modal_noise_matrices(self.sigma, self.U_b)


@dataclass
class AdaptiveRidgeStiefelAdapter(OASStiefelAdapter):
    """Sample-size-adaptive Ridge-Stiefel Adapter with internal CV and zero target re-indexing.

    Selects source shrinkage `rho_a*` strictly via an internal 80/20 split inside the
    provided training pairs (zero test leakage). Setting `preserve_target_index=True`
    fixes `rho_b = 1.0`, leaving target embeddings and FAISS indices strictly untouched.
    """

    rho_a: float = 0.0
    rho_b: float = 1.0
    val_r1: float = 0.0

    @classmethod
    def fit_adaptive(
        cls,
        pairs_a: torch.Tensor,
        pairs_b: torch.Tensor,
        unpaired_a: torch.Tensor | None = None,
        unpaired_b: torch.Tensor | None = None,
        rho_grid: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.30, 0.50, 0.75, 1.0),
        preserve_target_index: bool = True,
        val_frac: float = 0.2,
        seed: int = 42,
    ) -> "AdaptiveRidgeStiefelAdapter":
        pool_a = pairs_a if unpaired_a is None else unpaired_a
        pool_b = pairs_b if unpaired_b is None else unpaired_b
        mu_a = pool_a.float().mean(0)
        mu_b = pool_b.float().mean(0)

        eva_a, vec_a, mv_a, rho_oas_a = _eig_and_oas(pool_a.float() - mu_a)
        eva_b, vec_b, mv_b, rho_oas_b = _eig_and_oas(pool_b.float() - mu_b)

        pa_c = pairs_a.float() - mu_a
        pb_c = pairs_b.float() - mu_b
        n_p = len(pa_c)

        cands_a = sorted({round(max(rho_oas_a, r), 6) for r in rho_grid})
        cands_b = [1.0] if preserve_target_index else sorted({round(max(rho_oas_b, r), 6) for r in rho_grid})

        if n_p < 25:
            best_ra, best_rb, best_score = 1.0, 1.0, 0.0
        else:
            gen = torch.Generator().manual_seed(seed)
            perm = torch.randperm(n_p, generator=gen)
            n_val = max(10, min(1000, int(round(n_p * val_frac))))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            tr_a, tr_b = pa_c[tr_idx], pb_c[tr_idx]
            va_a, va_b = pa_c[val_idx], pb_c[val_idx]
            va_b_norm = F.normalize(va_b + mu_b, dim=1)

            pairs_to_try = []
            for ra in cands_a:
                rb_list = [1.0] if preserve_target_index else sorted({ra, cands_b[0], 1.0})
                for rb in rb_list:
                    key = (round(ra, 6), round(max(rho_oas_b, rb) if not preserve_target_index else 1.0, 6))
                    if key not in pairs_to_try:
                        pairs_to_try.append(key)

            cache_a = {ra: _shrunk_whiteners_from_eig(eva_a, vec_a, mv_a, ra) for ra in {p[0] for p in pairs_to_try}}
            cache_b = {
                rb: (
                    (torch.eye(pb_c.shape[1]), torch.eye(pb_c.shape[1]))
                    if preserve_target_index and rb == 1.0
                    else _shrunk_whiteners_from_eig(eva_b, vec_b, mv_b, rb)
                )
                for rb in {p[1] for p in pairs_to_try}
            }

            best_score = -1.0
            best_ra, best_rb = 1.0, 1.0
            for ra, rb in pairs_to_try:
                wa, _ = cache_a[ra]
                wb, wb_inv = cache_b[rb]
                za = tr_a @ wa
                zb = tr_b @ wb
                u, _, vt = torch.linalg.svd((za.double().T @ zb.double()) / len(tr_a), full_matrices=False)
                q = (u @ vt).float()
                pred = va_a @ wa @ q @ wb_inv + mu_b
                sim = F.normalize(pred, dim=1) @ va_b_norm.T
                rank = (sim >= sim.diag()[:, None]).sum(1) - 1
                r1 = float((rank < 1).float().mean().item())
                cos_m = float(sim.diag().mean().item())
                score = r1 + 1e-3 * cos_m
                if score > best_score:
                    best_score = score
                    best_ra, best_rb = ra, rb

        wa, _ = _shrunk_whiteners_from_eig(eva_a, vec_a, mv_a, best_ra)
        if preserve_target_index and best_rb == 1.0:
            wb = torch.eye(pb_c.shape[1], dtype=torch.float32)
            wb_inv = torch.eye(pb_c.shape[1], dtype=torch.float32)
        else:
            wb, wb_inv = _shrunk_whiteners_from_eig(eva_b, vec_b, mv_b, best_rb)

        za = pa_c @ wa
        zb = pb_c @ wb
        u, s, vt = torch.linalg.svd((za.double().T @ zb.double()) / max(n_p, 1), full_matrices=False)
        q = (u @ vt).float()
        return cls(
            mu_a=mu_a,
            mu_b=mu_b,
            Wa=wa,
            Wb=wb,
            Wb_inv=wb_inv,
            Q=q,
            sigma=s.float().clamp(0.0, 1.0),
            U_b=vt.T.float(),
            rho_a=best_ra,
            rho_b=best_rb,
            val_r1=round(max(best_score, 0.0), 4),
        )


class StiefelResidualAdapter(nn.Module):
    """Zero-initialized residual MLP anchored on an exact closed-form Stiefel adapter.

    At step 0 (`fc2.weight = 0`, `fc2.bias = 0`), `forward(x)` reproduces
    `F.normalize(adapter.map_native(x), dim=-1)` with zero discrepancy.
    """

    def __init__(
        self,
        adapter: OASStiefelAdapter,
        hidden_dim: int = 1536,
        dropout: float = 0.20,
        init_logit_scale: float = math.log(14.0),
    ):
        super().__init__()
        m_native = adapter.M_native.detach().clone().float()
        d_in, d_out = m_native.shape
        self.register_buffer("mu_a", adapter.mu_a.detach().clone().float())
        self.register_buffer("mu_b", adapter.mu_b.detach().clone().float())
        self.register_buffer("M_stiefel", m_native)
        self.ln = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, d_out)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.logit_scale = nn.Parameter(torch.tensor(float(init_logit_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.float() - self.mu_a
        base = xc @ self.M_stiefel + self.mu_b
        delta = self.fc2(self.drop(self.act(self.fc1(self.ln(xc)))))
        return F.normalize(base + delta, dim=-1)
