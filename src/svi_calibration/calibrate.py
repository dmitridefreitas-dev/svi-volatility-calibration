"""Quasi-explicit raw-SVI calibration (Zeliade Systems 2009).

The raw-SVI slice is nonlinear in (m, sigma) but *linear* in a
reparametrized triple once (m, sigma) are fixed. With y = (k - m)/sigma:

    w(k) = a + d*y + c*sqrt(y^2 + 1),   where c = b*sigma, d = rho*b*sigma

so the inner problem is a tiny 3x3 linear least squares with box/cone
constraints (c >= 0, |d| <= c, a >= 0), solved essentially in closed
form. The outer problem — choosing (m, sigma) — is a smooth 2-D search
handled by the from-scratch Nelder-Mead in :mod:`svi_calibration.optim`.

This two-layer "quasi-explicit" scheme is the standard robust way to fit
SVI: the linear inner step removes 3 of 5 dimensions, leaving an
easy outer landscape.
"""

from __future__ import annotations

import numpy as np

from .model import SVIParams, total_variance
from .optim import nelder_mead

__all__ = ["calibrate", "CalibrationResult"]


class CalibrationResult:
    """Container for a calibration outcome."""

    def __init__(self, params: SVIParams, rmse: float) -> None:
        self.params = params
        self.rmse = rmse

    def __repr__(self) -> str:  # pragma: no cover
        p = self.params
        return (f"CalibrationResult(a={p.a:.6f}, b={p.b:.6f}, rho={p.rho:.4f}, "
                f"m={p.m:.4f}, sigma={p.sigma:.4f}, rmse={self.rmse:.2e})")


def _solve_inner(y: np.ndarray, w: np.ndarray) -> tuple[float, float, float, float]:
    """Constrained linear LSQ for (a, d, c) given y. Returns (a, d, c, sse).

    Solves min ||a + d*y + c*z - w||^2 with z = sqrt(y^2+1), subject to
    c >= 0, |d| <= c, a >= 0. Strategy: solve the unconstrained normal
    equations; if the solution violates the cone, project by clamping and
    re-solving the reduced (linear) problems on each active boundary,
    keeping the feasible candidate with the lowest error.
    """
    z = np.sqrt(y ** 2 + 1.0)
    X = np.column_stack([np.ones_like(y), y, z])

    candidates: list[np.ndarray] = []

    # Unconstrained solution
    beta, *_ = np.linalg.lstsq(X, w, rcond=None)
    candidates.append(beta)

    a_u, d_u, c_u = beta

    # Boundary: c = 0 (and then d = 0) -> w = a
    candidates.append(np.array([w.mean(), 0.0, 0.0]))

    # Boundary: d = +/- c  ->  w = a + c*(z +/- y)
    for s in (+1.0, -1.0):
        basis = z + s * y
        A = np.column_stack([np.ones_like(y), basis])
        sol, *_ = np.linalg.lstsq(A, w, rcond=None)
        candidates.append(np.array([sol[0], s * sol[1], sol[1]]))

    # Boundary: a = 0 -> w = d*y + c*z
    A = np.column_stack([y, z])
    sol, *_ = np.linalg.lstsq(A, w, rcond=None)
    candidates.append(np.array([0.0, sol[0], sol[1]]))

    best, best_sse = None, np.inf
    for a, d, c in candidates:
        # Project into the feasible cone
        c = max(c, 0.0)
        d = float(np.clip(d, -c, c))
        a = max(a, 0.0)
        resid = w - (a + d * y + c * z)
        sse = float(resid @ resid)
        if sse < best_sse:
            best, best_sse = (a, d, c), sse
    return (*best, best_sse)


def calibrate(k: np.ndarray, w_market: np.ndarray,
              n_starts: int = 8, seed: int = 0) -> CalibrationResult:
    """Fit raw SVI to observed total variances ``w_market`` at
    log-moneyness ``k``. Multi-start Nelder-Mead over (m, sigma) with the
    quasi-explicit inner solve.
    """
    k = np.asarray(k, dtype=float).ravel()
    w_market = np.asarray(w_market, dtype=float).ravel()
    if k.size != w_market.size or k.size < 5:
        raise ValueError("need matching k / w arrays with at least 5 quotes")
    if np.any(w_market < 0):
        raise ValueError("total variances must be non-negative")

    k_lo, k_hi = float(k.min()), float(k.max())
    span = max(k_hi - k_lo, 1e-3)

    def objective(theta: np.ndarray) -> float:
        m, log_sigma = theta
        sigma = float(np.exp(log_sigma))
        if not (k_lo - 2 * span <= m <= k_hi + 2 * span) or not (1e-5 <= sigma <= 10.0):
            return 1e12
        y = (k - m) / sigma
        *_, sse = _solve_inner(y, w_market)
        return sse

    rng = np.random.default_rng(seed)
    best_theta, best_val = None, np.inf
    for i in range(n_starts):
        m0 = rng.uniform(k_lo, k_hi) if i else float(np.median(k))
        s0 = rng.uniform(np.log(0.05), np.log(1.0)) if i else np.log(0.2)
        theta, val = nelder_mead(objective, np.array([m0, s0]), step=[0.1, 0.4])
        if val < best_val:
            best_theta, best_val = theta, val

    m, log_sigma = best_theta
    sigma = float(np.exp(log_sigma))
    y = (k - m) / sigma
    a, d, c, _ = _solve_inner(y, w_market)

    b = c / sigma
    rho = 0.0 if c == 0 else float(np.clip(d / c, -0.9999, 0.9999))
    params = SVIParams(a=float(a), b=float(b), rho=rho, m=float(m), sigma=sigma)

    resid = w_market - total_variance(k, params)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return CalibrationResult(params, rmse)
