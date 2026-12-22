"""Made-up returns for a first run of the command line."""

from __future__ import annotations

import numpy as np
import pandas as pd

from overfit_audit import nulls

__all__ = ["example_returns"]


def example_returns() -> pd.DataFrame:
    """Return daily returns of 40 moving-average rules on a random walk.

    The price has no trend and no pattern, so no rule has any skill. Positions
    use moving averages known at the close of the day before. The seed is picked
    so that the best rule looks tempting (0.8 a year), which happens often: of the
    seeds 0 to 15, eight give a best rule above 0.6 a year.
    """
    fast_windows = range(5, 45, 5)
    slow_windows = range(50, 150, 20)
    warmup = max(slow_windows)
    asset = nulls.gbm(n_obs=750 + warmup, mu=0.0, sigma=0.01, seed=3)
    prices = pd.Series(np.cumprod(1.0 + asset))
    average = {w: prices.rolling(w).mean().to_numpy() for w in (*fast_windows, *slow_windows)}
    columns = {}
    for fast in fast_windows:
        for slow in slow_windows:
            above = average[fast][warmup - 1 : -1] > average[slow][warmup - 1 : -1]
            columns[f"ma_{fast}_{slow}"] = np.where(above, 1.0, -1.0) * asset[warmup:]
    dates = pd.bdate_range("2021-01-04", periods=750, name="date")
    return pd.DataFrame(columns, index=dates).round(6)
