"""Raw-SVI volatility smile calibration with arbitrage checks, from scratch on NumPy."""

from .calibrate import CalibrationResult, calibrate
from .model import (
    SVIParams,
    butterfly_arbitrage_free,
    g_function,
    implied_vol,
    total_variance,
)
from .optim import nelder_mead

__version__ = "1.0.0"
__all__ = [
    "CalibrationResult",
    "SVIParams",
    "butterfly_arbitrage_free",
    "calibrate",
    "g_function",
    "implied_vol",
    "nelder_mead",
    "total_variance",
]
