"""PRH-JEPA-Extended: Theory-derived PyTorch/NumPy toolkit for frozen foundation model stitching.

Implements the five algorithmic blocks derived from our Lean 4.36.0 formalization
(`RoaminS/prh-jepa-extended-lean4`, `PALOMAR-2026-12-19-000238` v1,
`10.5281/zenodo.25452949`) and unified preprint (`10.5281/zenodo.25486988`):

- `BarCovLoss` (Theorem 11): batch-size-invariant Frobenius + Burg anti-collapse loss.
- `OASStiefelAdapter` & `AdaptiveRidgeStiefelAdapter` (Theorems 7 & 8a-b): unequal-dimension
  Stiefel alignment `St(d_b, d_a)` with target-index preservation (`rho_b = 1.0`, FAISS intact).
- `StiefelResidualAdapter`: zero-initialized residual MLP anchored on the exact closed-form
  Stiefel adapter (exact Stiefel geometry at epoch 0).
- `anisotropic_modal_noise_matrices` (Theorem 8c): exact residual second-moment conditioning
  `I - Sigma Sigma^T` for text-only zero-shot decoders.
- `spectral_consensus_restarts`: 100% pair-free `O(d)` Gram centrality filter for QAP restarts.
- `BoundedScalingLaw6P` (Theorem 12): 6-parameter bounded bias-variance scaling law.

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from .barcov import BarCovLoss
from .consensus import spectral_consensus_restarts
from .scaling import BoundedScalingLaw6P, balestriero_lecun_log_law_7p, thm12_bounded_law_6p
from .stiefel import (
    AdaptiveRidgeStiefelAdapter,
    OASStiefelAdapter,
    StiefelResidualAdapter,
    anisotropic_modal_noise_matrices,
)

__all__ = [
    "BarCovLoss",
    "OASStiefelAdapter",
    "AdaptiveRidgeStiefelAdapter",
    "StiefelResidualAdapter",
    "anisotropic_modal_noise_matrices",
    "spectral_consensus_restarts",
    "BoundedScalingLaw6P",
    "thm12_bounded_law_6p",
    "balestriero_lecun_log_law_7p",
]

__version__ = "1.0.0"
