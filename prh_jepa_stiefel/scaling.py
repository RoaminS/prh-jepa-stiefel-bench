"""Theorem 12 Bounded 6-Parameter Scaling Law vs Balestriero-LeCun 7-Parameter Log Law.

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


def balestriero_lecun_log_law_7p(
    x: tuple[np.ndarray, np.ndarray, np.ndarray],
    a: float,
    d: float,
    b: float,
    c: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> np.ndarray:
    """Unbounded 7-parameter logarithmic scaling law from galilai-group/prh-proof."""
    q, m, n = x
    return a + d * np.log(m) + b * np.log(1.0 + (q**alpha) * (m**beta) * (n**gamma) / c)


def thm12_bounded_law_6p(
    x: tuple[np.ndarray, np.ndarray, np.ndarray],
    r_max: float,
    a_m: float,
    beta: float,
    a_q: float,
    c: float,
    gamma: float,
) -> np.ndarray:
    """Theorem 12 bounded 6-parameter bias-variance saturation law:
        R@1(q, M, N) = R_max - A_M * M^(-beta) - A_q / (1 + c * q * N^gamma)
    Strictly bounded above by R_max <= 1 for all M -> infinity.
    """
    q, m, n = x
    return r_max - a_m * (m ** (-beta)) - a_q / (1.0 + c * q * (n**gamma))


@dataclass
class BoundedScalingLaw6P:
    """Fit and extrapolate the 6-parameter bounded Theorem 12 scaling law."""

    params: np.ndarray

    @classmethod
    def fit(cls, q: np.ndarray, samples_m: np.ndarray, images_m: np.ndarray, r1: np.ndarray) -> "BoundedScalingLaw6P":
        p0 = [0.50, 0.25, 0.25, 0.12, 3.0, 0.15]
        bounds = ([0.35, 0.01, 0.05, 0.01, 0.01, -0.5], [1.0, 1.0, 1.5, 0.5, 100.0, 1.5])
        theta, _ = curve_fit(
            thm12_bounded_law_6p,
            (np.asarray(q, float), np.asarray(samples_m, float), np.asarray(images_m, float)),
            np.asarray(r1, float),
            p0=p0,
            bounds=bounds,
            maxfev=40000,
        )
        return cls(params=np.asarray(theta, dtype=float))

    def predict(self, q: np.ndarray, samples_m: np.ndarray, images_m: np.ndarray) -> np.ndarray:
        return thm12_bounded_law_6p(
            (np.asarray(q, float), np.asarray(samples_m, float), np.asarray(images_m, float)),
            *self.params,
        )
