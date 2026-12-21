"""Fast CPU unit tests (< 5s, zero GPU, zero network) for prh_jepa_stiefel.

Run:
    PYTHONPATH=. python3 -m unittest discover -s tests -v

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from prh_jepa_stiefel import (
    AdaptiveRidgeStiefelAdapter,
    BarCovLoss,
    BoundedScalingLaw6P,
    OASStiefelAdapter,
    StiefelResidualAdapter,
    anisotropic_modal_noise_matrices,
    spectral_consensus_restarts,
)


class TestPRHJEPAStiefel(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)

    def test_barcov_anti_collapse_and_batch_invariance(self) -> None:
        loss_fn = BarCovLoss(beta=0.5, eps=1e-4, center_weight=0.25)
        z_iso_small = torch.randn(128, 16)
        z_iso_large = torch.randn(1024, 16)
        z_collapsed = 1e-4 * torch.randn(256, 16)
        l_small = float(loss_fn(z_iso_small))
        l_large = float(loss_fn(z_iso_large))
        l_col = float(loss_fn(z_collapsed))
        self.assertLess(l_small, 1.5)
        self.assertLess(l_large, 0.5)
        self.assertGreater(l_col, 5.0 * l_small)

    def test_oas_stiefel_orthonormality_and_anisotropic_noise_identity(self) -> None:
        a = torch.randn(250, 48)
        b = torch.randn(250, 24)
        ad = OASStiefelAdapter.fit(a, b)
        self.assertEqual(tuple(ad.Q.shape), (48, 24))
        orth_err = float((ad.Q.T @ ad.Q - torch.eye(24)).abs().max())
        self.assertLess(orth_err, 1e-5)

        s_shrink, s_noise = anisotropic_modal_noise_matrices(ad.sigma, ad.U_b)
        # Exact Theorem 8(c) covariance conservation: S_shrink^2 + S_noise^2 = I (up to clamp)
        total = s_shrink @ s_shrink.T + s_noise @ s_noise.T
        self.assertLess(float((total - torch.eye(24)).abs().max()), 1e-4)
        evals = torch.linalg.eigvalsh(s_noise @ s_noise.T)
        self.assertGreaterEqual(float(evals.min()), 0.0)

    def test_adaptive_stiefel_preserves_target_index_and_zero_init_resmlp(self) -> None:
        # Synthetic paired embeddings with shared 20D latent subspace inside (64D -> 32D)
        z = torch.randn(180, 20)
        wa_true = torch.randn(20, 64)
        wb_true = torch.randn(20, 32)
        a = z @ wa_true + 0.05 * torch.randn(180, 64)
        b = z @ wb_true + 0.05 * torch.randn(180, 32)

        ad = AdaptiveRidgeStiefelAdapter.fit_adaptive(a, b, preserve_target_index=True, seed=42)
        self.assertEqual(ad.rho_b, 1.0)
        self.assertTrue(torch.allclose(ad.Wb, torch.eye(32)))
        self.assertTrue(torch.allclose(ad.Wb_inv, torch.eye(32)))

        # Zero-init ResMLP MUST reproduce exact closed-form Stiefel geometry at step 0
        resmlp = StiefelResidualAdapter(ad, hidden_dim=64, dropout=0.0)
        resmlp.eval()
        with torch.no_grad():
            y_closed = F.normalize(ad.map_native(a[:16]), dim=-1)
            y_step0 = resmlp(a[:16])
        self.assertLess(float((y_closed - y_step0).abs().max()), 1e-6)

    def test_spectral_consensus_beats_uniform_mean(self) -> None:
        q0, _ = torch.linalg.qr(torch.randn(16, 16))
        inliers = [0.45 * q0 + 0.08 * torch.randn(16, 16) for _ in range(6)]
        outliers = [torch.randn(16, 16) for _ in range(12)]
        restarts = inliers + outliers

        m_unif = torch.stack(restarts).mean(0)
        m_cons = spectral_consensus_restarts(restarts, keep_frac=0.35)

        def orth_cos(mat: torch.Tensor) -> float:
            u, _, vt = torch.linalg.svd(mat.double())
            return float(((u @ vt) * q0.double()).sum() / 16.0)

        self.assertGreater(orth_cos(m_cons), 0.90)
        self.assertGreater(orth_cos(m_cons), orth_cos(m_unif) + 0.05)

    def test_bounded_scaling_law_bounded_at_infinity(self) -> None:
        q = np.array([0.2, 0.5, 0.8, 1.0] * 4)
        m = np.array([1.0, 5.0, 20.0, 80.0] * 4)
        n = np.array([0.5, 1.0, 2.0, 4.0] * 4)
        y = 0.55 - 0.18 * (m ** (-0.30)) - 0.10 / (1.0 + 2.5 * q * (n ** 0.2))
        law = BoundedScalingLaw6P.fit(q, m, n, y)
        y_inf = float(law.predict(np.array([1.0]), np.array([1e11]), np.array([1e6]))[0])
        self.assertGreater(y_inf, 0.35)
        self.assertLessEqual(y_inf, 1.0)


if __name__ == "__main__":
    unittest.main()
