# svi-volatility-calibration

[![CI](https://github.com/dmitridefreitas-dev/svi-volatility-calibration/actions/workflows/ci.yml/badge.svg)](https://github.com/dmitridefreitas-dev/svi-volatility-calibration/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Raw-SVI implied-volatility smile calibration, implemented **from scratch on NumPy** — including the optimizer:

- **Raw SVI** slice (Gatheral): `w(k) = a + b(ρ(k−m) + √((k−m)² + σ²))`
- **Quasi-explicit calibration** (Zeliade 2009): the inner (a, d, c) problem is solved as a tiny constrained linear least-squares in closed form; only (m, σ) are searched
- **From-scratch Nelder–Mead** for the outer 2-D search (multi-start, dependency-free)
- **Butterfly-arbitrage detection** via the Gatheral–Jacquier `g(k)` function (negative `g` ⇔ negative risk-neutral density)

This is the reference implementation behind the live surface at **[dmitridefreitas.com/lab/iv-surface](https://dmitridefreitas.com/lab/iv-surface)**, which calibrates SVI slice-by-slice on real option chains.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```python
import numpy as np
from svi_calibration import calibrate, implied_vol, butterfly_arbitrage_free

k = np.log(strikes / forward)            # log-moneyness
w = iv_market**2 * T                     # total implied variance

res = calibrate(k, w)
print(res)                               # a, b, rho, m, sigma + RMSE

vols = implied_vol(k, T, res.params)     # fitted smile
clean = butterfly_arbitrage_free(res.params)
```

## Why quasi-explicit?

Fitting all five SVI parameters at once is a notoriously multimodal problem. The Zeliade decomposition exploits that for fixed (m, σ), SVI is *linear* in the reparametrized triple (a, d, c) — reducing a 5-D nonconvex fit to a trivially-solved 3-D linear problem inside a smooth 2-D search. The result is fast, deterministic, and hard to break — properties the test suite leans on.

## Tests

`pytest` — 10 tests covering:

| Test | Property |
| --- | --- |
| exact round-trip | recovers known (a, b, ρ, m, σ) with RMSE < 1e-7 |
| noisy round-trip | fit error bounded by the injected noise |
| Vogt smile | detects the textbook butterfly-arbitrage slice (g < 0) |
| clean smile | verifies g ≥ 0 for a realistic parameterization |
| Rosenbrock | the from-scratch Nelder–Mead converges to (1, 1) |

## References

- Gatheral (2004), *A parsimonious arbitrage-free implied volatility parameterization*
- Gatheral & Jacquier (2014), *Arbitrage-free SVI volatility surfaces*
- Zeliade Systems (2009), *Quasi-explicit calibration of Gatheral's SVI model*

## License

MIT © Dmitri De Freitas
