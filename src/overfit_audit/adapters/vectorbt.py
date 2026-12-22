"""Experimental adapter for portfolios simulated with vectorbt.

vectorbt is **not** a dependency of ``overfit-audit`` and is never imported here.
The adapter only asks the portfolio for its returns, which vectorbt already
keeps as one column per parameter combination.

Tested with vectorbt 1.2.2.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import pandas as pd

from overfit_audit._table import _names
from overfit_audit.adapters.equity import _plain, _refuse_repeats, _without_flat

__all__ = ["returns_table"]


def _column_name(label: Hashable, levels: list[Hashable]) -> str:
    """Write ``(10, 50)`` with levels ``fast_window, slow_window`` as one readable name."""
    parts = label if isinstance(label, tuple) else (label,)
    return "|".join(
        str(_plain(part)) if level is None else f"{level}={_plain(part)}"
        for level, part in zip(levels, parts, strict=True)
    )


def returns_table(portfolio: Any, *, drop_flat: bool = False) -> pd.DataFrame:
    """Read the ``T x N`` table of returns out of a vectorbt portfolio.

    Parameters
    ----------
    portfolio : vectorbt.Portfolio
        A portfolio simulated over **all** parameter combinations you tried, not
        only the best one. Anything else with ``returns`` (a method or an
        attribute) that gives a pandas DataFrame or Series works too.
    drop_flat : bool, default False
        Leave out combinations that never traded, with a warning that names them,
        instead of refusing them.

    Returns
    -------
    pandas.DataFrame
        One row per bar and one column per combination. The names are built from
        vectorbt's column levels, for example ``fast_window=10|slow_window=50``.

    Raises
    ------
    ValueError
        If the object has no returns table, if two columns get the same name, or
        if the returns have gaps.

    References
    ----------
    vectorbt, ``Portfolio.returns``: https://vectorbt.dev/api/portfolio/base/
    """
    returns = getattr(portfolio, "returns", None)
    if callable(returns):
        returns = returns()
    if isinstance(returns, pd.Series):
        name = "strategy" if returns.name is None else returns.name
        returns = returns.to_frame()
        if not isinstance(name, tuple):
            returns.columns = pd.Index([name])
    if not isinstance(returns, pd.DataFrame):
        raise ValueError(
            "expected a vectorbt Portfolio, whose returns() gives a table with one column per "
            f"parameter combination, got {type(portfolio).__name__}"
        )
    if not returns.shape[1]:
        raise ValueError("the portfolio has no columns")

    names: list[Hashable] = [
        _column_name(label, list(returns.columns.names)) for label in returns.columns
    ]
    _refuse_repeats(names)
    values = returns.to_numpy(dtype=np.float64)
    gaps = ~np.isfinite(values).all(axis=0)
    if gaps.any():
        raise ValueError(
            f"the returns of {_names([n for n, gap in zip(names, gaps, strict=True) if gap])} "
            "have missing or infinite values. Nothing is filled in for you: check the prices for "
            "gaps, or cut the data to the time that every column shares"
        )
    table = pd.DataFrame(values, index=returns.index, columns=pd.Index(names))
    return _without_flat(table, drop_flat)
