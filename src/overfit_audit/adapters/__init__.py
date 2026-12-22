"""Adapters that turn the results of other backtesting tools into tables of returns."""

from overfit_audit.adapters import backtesting_py, equity, freqtrade, vectorbt
from overfit_audit.adapters.equity import returns_from_equity

__all__ = ["backtesting_py", "equity", "freqtrade", "returns_from_equity", "vectorbt"]
