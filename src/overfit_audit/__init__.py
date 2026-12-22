"""overfit-audit: statistical checks for backtest overfitting."""

from overfit_audit import (
    adapters,
    bootstrap,
    costs,
    lookahead,
    nulls,
    pbo,
    report,
    sharpe,
    splits,
    trials,
)
from overfit_audit.report import audit

__all__ = [
    "sharpe",
    "trials",
    "pbo",
    "bootstrap",
    "costs",
    "splits",
    "lookahead",
    "nulls",
    "report",
    "adapters",
    "audit",
    "__version__",
]
__version__ = "0.6.0"
