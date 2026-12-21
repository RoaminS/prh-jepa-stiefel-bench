"""Batch-size-invariant Spectral-Barrier Covariance Regularizer (Theorem 11).

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class BarCovLoss(nn.Module):
    """Spectral-barrier anti-collapse covariance regularizer (PRH-JEPA Theorem 11).

    Computes:
        L_bar(Z) = (1/d) ||C - I||_F^2
                   + (beta/d) (tr(C) - logdet(C + eps I) - d + d log(1 + eps))
                   + (center_weight/d) ||mean(Z)||_2^2

    where C is the unbiased batch covariance `(Z - mean)^T (Z - mean) / (B - 1)`.
    Because the logarithmic Burg barrier diverges as any eigenvalue -> 0, it prevents
    the finite-lambda dimensional collapse phase transition certified in Theorem 11
    while keeping expected penalty scale invariant to batch size B.
    """

    def __init__(self, beta: float = 0.5, eps: float = 1e-4, center_weight: float = 0.25):
        super().__init__()
        if beta < 0.0:
            raise ValueError("beta must be non-negative")
        if eps <= 0.0:
            raise ValueError("eps must be strictly positive")
        if center_weight < 0.0:
            raise ValueError("center_weight must be non-negative")
        self.beta = float(beta)
        self.eps = float(eps)
        self.center_weight = float(center_weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        if zf.ndim != 2:
            raise ValueError(f"Expected 2D tensor [B, d], got shape {tuple(zf.shape)}")
        B, d = zf.shape
        if B <= 1:
            return zf.new_tensor(0.0)
        mean = zf.mean(dim=0)
        zc = zf - mean.unsqueeze(0)
        cov = (zc.T @ zc) / (B - 1)
        cov = 0.5 * (cov + cov.T)
        eye = torch.eye(d, device=zf.device, dtype=zf.dtype)
        frob = (cov - eye).pow(2).sum() / d
        chol = torch.linalg.cholesky(cov + self.eps * eye)
        logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()
        burg = (torch.trace(cov) - logdet - d + d * math.log(1.0 + self.eps)) / d
        center = mean.pow(2).sum() / d
        return frob + self.beta * burg + self.center_weight * center
