"""Pair-free O(d) spectral-consensus restart filter for QAP alignment.

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import torch


def spectral_consensus_restarts(covs: list[torch.Tensor], keep_frac: float = 0.35) -> torch.Tensor:
    """100% pair-free drop-in replacement for uniform restart averaging (`prh/pairfree.py:214`).

    Projects each QAP restart cross-covariance `M_i` onto `O(d)` via polar SVD `W_i = U_i V_i^T`,
    builds the pairwise coherence Gram matrix `G_{i,j} = tr(W_i^T W_j) / d`, scores each restart
    by quadratic positive off-diagonal centrality `s_i = sum_{j != i} max(G_{i,j}, 0)^2`, and
    returns the centrality-weighted barycenter over the top `keep_frac` consistent restarts.
    """
    n_restarts = len(covs)
    if n_restarts == 0:
        raise ValueError("covs must be a non-empty list of square cross-covariance matrices")
    if n_restarts <= 2:
        return torch.stack(covs).mean(0)
    d = covs[0].shape[0]
    orth_mats = []
    for mat in covs:
        u, _, vt = torch.linalg.svd(mat.double(), full_matrices=False)
        orth_mats.append(u @ vt)
    w_flat = torch.stack([w.reshape(-1) for w in orth_mats])
    gram = (w_flat @ w_flat.T) / d
    adj = torch.clamp(gram - torch.eye(n_restarts, dtype=gram.dtype, device=gram.device), min=0.0)
    scores = adj.pow(2).sum(dim=1)
    k_keep = max(2, int(round(n_restarts * keep_frac)))
    keep_idx = torch.topk(scores, k=k_keep).indices
    weights = scores[keep_idx]
    weights = weights / weights.sum().clamp_min(1e-12)
    stacked = torch.stack([covs[int(i)].double() for i in keep_idx])
    return (weights[:, None, None] * stacked).sum(dim=0).to(covs[0].dtype)
