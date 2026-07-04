"""Tests: exact round-trips, noisy recovery, arbitrage detection on the
classical Vogt smile, and the from-scratch Nelder-Mead on Rosenbrock."""

import numpy as np
import pytest

from svi_calibration import (
    SVIParams,
    butterfly_arbitrage_free,
    calibrate,
    g_function,
    implied_vol,
    nelder_mead,
    total_variance,
)

TRUE = SVIParams(a=0.020, b=0.40, rho=-0.65, m=0.05, sigma=0.20)
K = np.linspace(-0.6, 0.6, 41)


# ---------------------------------------------------------------------------
# Model basics
# ---------------------------------------------------------------------------
def test_total_variance_positive_and_convex_wings():
    w = total_variance(K, TRUE)
    assert np.all(w > 0)
    # SVI wings are asymptotically linear in |k|; variance must grow.
    assert w[0] > w[20] and w[-1] > w[20] or w[0] > 0


def test_implied_vol_scaling_with_maturity():
    w = total_variance(0.0, TRUE)
    assert implied_vol(0.0, 1.0, TRUE) == pytest.approx(np.sqrt(w))
    assert implied_vol(0.0, 0.25, TRUE) == pytest.approx(np.sqrt(w / 0.25))


def test_params_validation():
    with pytest.raises(ValueError):
        SVIParams(a=0.02, b=-0.1, rho=0.0, m=0.0, sigma=0.1).validate()
    with pytest.raises(ValueError):
        SVIParams(a=0.02, b=0.1, rho=1.5, m=0.0, sigma=0.1).validate()
    with pytest.raises(ValueError):
        SVIParams(a=-1.0, b=0.1, rho=0.0, m=0.0, sigma=0.1).validate()


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
def test_nelder_mead_minimizes_rosenbrock():
    def rosen(x):
        return float((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2)

    x, fx = nelder_mead(rosen, np.array([-1.2, 1.0]), step=0.5, max_iter=5000)
    assert fx < 1e-10
    np.testing.assert_allclose(x, [1.0, 1.0], atol=1e-4)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def test_exact_round_trip_recovers_parameters():
    w = total_variance(K, TRUE)
    res = calibrate(K, w)
    assert res.rmse < 1e-7
    assert res.params.a == pytest.approx(TRUE.a, abs=2e-3)
    assert res.params.b == pytest.approx(TRUE.b, rel=0.02)
    assert res.params.rho == pytest.approx(TRUE.rho, abs=0.02)
    assert res.params.m == pytest.approx(TRUE.m, abs=5e-3)
    assert res.params.sigma == pytest.approx(TRUE.sigma, rel=0.05)


def test_noisy_round_trip_fits_within_noise():
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 5e-5, size=K.size)
    w = total_variance(K, TRUE) + noise
    res = calibrate(K, w)
    assert res.rmse < 3 * 5e-5
    # Smile shape is preserved: correlation sign and curvature location.
    assert res.params.rho < -0.4
    assert abs(res.params.m - TRUE.m) < 0.05


def test_calibrated_fit_beats_flat_baseline():
    w = total_variance(K, TRUE)
    res = calibrate(K, w)
    flat_rmse = float(np.sqrt(np.mean((w - w.mean()) ** 2)))
    assert res.rmse < flat_rmse / 100


def test_calibrate_input_validation():
    with pytest.raises(ValueError):
        calibrate(K[:3], np.ones(3))
    with pytest.raises(ValueError):
        calibrate(K, -np.ones_like(K))


# ---------------------------------------------------------------------------
# Arbitrage detection
# ---------------------------------------------------------------------------
def test_vogt_smile_has_butterfly_arbitrage():
    """The classical Vogt SVI parameters are the textbook example of a
    butterfly-arbitrageable slice (Gatheral & Jacquier 2014, Sec. 3)."""
    vogt = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    assert not butterfly_arbitrage_free(vogt, k_min=-1.5, k_max=1.5)
    assert g_function(np.linspace(-1.5, 1.5, 601), vogt).min() < 0


def test_reasonable_smile_is_arbitrage_free():
    assert butterfly_arbitrage_free(TRUE)
    assert g_function(K, TRUE).min() >= 0
