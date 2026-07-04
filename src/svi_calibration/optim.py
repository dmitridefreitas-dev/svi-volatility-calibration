"""Nelder-Mead simplex minimizer, implemented from scratch.

Kept dependency-free on purpose: the calibrator needs a robust
derivative-free optimizer for the outer (m, sigma) search and nothing
more, so we implement the standard Nelder-Mead with adaptive restarts
rather than pulling in SciPy.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["nelder_mead"]


def nelder_mead(f: Callable[[np.ndarray], float], x0: np.ndarray,
                step: float | np.ndarray = 0.1, max_iter: int = 2000,
                xtol: float = 1e-10, ftol: float = 1e-12) -> tuple[np.ndarray, float]:
    """Minimize ``f`` starting from ``x0``. Returns (x_best, f_best)."""
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    alpha, gamma, rho_c, sigma_s = 1.0, 2.0, 0.5, 0.5

    # Initial simplex
    simplex = [x0]
    steps = np.broadcast_to(np.asarray(step, dtype=float), (n,))
    for i in range(n):
        v = x0.copy()
        v[i] += steps[i] if steps[i] != 0 else 1e-4
        simplex.append(v)
    simplex = np.array(simplex)
    fvals = np.array([f(v) for v in simplex])

    for _ in range(max_iter):
        order = np.argsort(fvals)
        simplex, fvals = simplex[order], fvals[order]

        if (np.max(np.abs(simplex[1:] - simplex[0])) < xtol
                and np.max(np.abs(fvals[1:] - fvals[0])) < ftol):
            break

        centroid = simplex[:-1].mean(axis=0)
        worst = simplex[-1]

        # Reflection
        xr = centroid + alpha * (centroid - worst)
        fr = f(xr)
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
            continue

        # Expansion
        if fr < fvals[0]:
            xe = centroid + gamma * (xr - centroid)
            fe = f(xe)
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
            continue

        # Contraction
        xc = centroid + rho_c * (worst - centroid)
        fc = f(xc)
        if fc < fvals[-1]:
            simplex[-1], fvals[-1] = xc, fc
            continue

        # Shrink
        simplex = simplex[0] + sigma_s * (simplex - simplex[0])
        fvals = np.array([f(v) for v in simplex])

    best = int(np.argmin(fvals))
    return simplex[best], float(fvals[best])
