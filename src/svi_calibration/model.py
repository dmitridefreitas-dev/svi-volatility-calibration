"""Raw-SVI implied-volatility smile model (Gatheral 2004).

Total implied variance in log-moneyness k under raw SVI parameters
(a, b, rho, m, sigma):

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )

Includes Gatheral & Jacquier's g(k) function for detecting butterfly
arbitrage (negative risk-neutral density).

Reference implementation behind the interactive surface at
https://dmitridefreitas.com/lab/iv-surface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SVIParams", "total_variance", "implied_vol", "g_function",
           "butterfly_arbitrage_free"]


@dataclass(frozen=True)
class SVIParams:
    """Raw SVI parameters."""
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def validate(self) -> None:
        if self.b < 0:
            raise ValueError("b must be non-negative")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must lie in (-1, 1)")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if self.a + self.b * self.sigma * np.sqrt(1.0 - self.rho ** 2) < 0:
            raise ValueError("minimum total variance is negative")


def total_variance(k: np.ndarray, p: SVIParams) -> np.ndarray:
    """SVI total implied variance w(k) = sigma_BS(k)^2 * T."""
    k = np.asarray(k, dtype=float)
    dk = k - p.m
    return p.a + p.b * (p.rho * dk + np.sqrt(dk ** 2 + p.sigma ** 2))


def implied_vol(k: np.ndarray, maturity: float, p: SVIParams) -> np.ndarray:
    """Black-Scholes implied volatility at log-moneyness k."""
    if maturity <= 0:
        raise ValueError("maturity must be positive")
    w = total_variance(k, p)
    return np.sqrt(np.maximum(w, 0.0) / maturity)


def _derivatives(k: np.ndarray, p: SVIParams):
    """w(k), w'(k), w''(k) in closed form."""
    dk = k - p.m
    root = np.sqrt(dk ** 2 + p.sigma ** 2)
    w = p.a + p.b * (p.rho * dk + root)
    w1 = p.b * (p.rho + dk / root)
    w2 = p.b * p.sigma ** 2 / root ** 3
    return w, w1, w2


def g_function(k: np.ndarray, p: SVIParams) -> np.ndarray:
    """Gatheral-Jacquier g(k); g >= 0 everywhere iff the slice is free of
    butterfly arbitrage (the implied risk-neutral density is g * (normal
    density term), so negative g means negative density).
    """
    k = np.asarray(k, dtype=float)
    w, w1, w2 = _derivatives(k, p)
    w = np.maximum(w, 1e-12)
    return (
        (1.0 - k * w1 / (2.0 * w)) ** 2
        - (w1 ** 2 / 4.0) * (1.0 / w + 0.25)
        + w2 / 2.0
    )


def butterfly_arbitrage_free(p: SVIParams, k_min: float = -2.0,
                             k_max: float = 2.0, n: int = 2001) -> bool:
    """Check g(k) >= 0 on a dense grid of log-moneyness."""
    k = np.linspace(k_min, k_max, n)
    return bool(np.all(g_function(k, p) >= -1e-10))
