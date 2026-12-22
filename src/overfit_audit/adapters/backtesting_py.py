"""Experimental adapter for parameter searches with backtesting.py.

backtesting.py (AGPL-3.0) is **not** a dependency of ``overfit-audit``, is never
imported here, and no code of it is copied. The adapter only calls ``run()`` on
the ``Backtest`` object you pass and reads the equity curve from the result.

Tested with backtesting.py 0.6.6.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from overfit_audit.adapters.equity import (
    _plain,
    _refuse_repeats,
    _variant_name,
    returns_from_equity,
)

__all__ = ["params_from_heatmap", "returns_table"]


def params_from_heatmap(heatmap: pd.Series) -> list[dict[str, Any]]:
    """List the parameter sets that ``Backtest.optimize()`` tried.

    Parameters
    ----------
    heatmap : pandas.Series
        The second result of ``Backtest.optimize(..., return_heatmap=True)``. Its
        index holds the parameters and its values the statistic that was
        optimised. The values are not used.

    Returns
    -------
    list of dict
        One ``{parameter: value}`` mapping per combination, in the same order.

    Raises
    ------
    ValueError
        If this is not such a heatmap, or if it is empty.
    """
    if not isinstance(heatmap, pd.Series):
        raise ValueError(
            "expected the heatmap of Backtest.optimize(..., return_heatmap=True), a pandas "
            f"Series, got {type(heatmap).__name__}"
        )
    names = list(heatmap.index.names)
    if any(name is None for name in names):
        raise ValueError(
            "the index of the heatmap has no parameter names; pass the Series exactly as "
            "Backtest.optimize() returned it"
        )
    if heatmap.empty:
        raise ValueError("the heatmap is empty: no parameter set was tried")
    rows = [label if isinstance(label, tuple) else (label,) for label in heatmap.index]
    return [
        {str(name): _plain(value) for name, value in zip(names, row, strict=True)} for row in rows
    ]


def returns_table(
    backtest: Any,
    params: pd.Series | Iterable[Mapping[str, Any]],
    *,
    drop_flat: bool = False,
) -> pd.DataFrame:
    """Run every parameter set again and collect the returns in a ``T x N`` table.

    ``Backtest.optimize()`` keeps one number per parameter set, which is not enough
    for an audit. This function calls ``backtest.run(**params)`` for each set and
    reads the account value of every bar, so it takes about as long as the search
    did on one processor. ``backtest`` keeps the last result it had, so
    ``backtest.plot()`` still draws the same run as before.

    Parameters
    ----------
    backtest : backtesting.Backtest
        The object you called ``optimize()`` on.
    params : pandas.Series or iterable of mappings
        The heatmap of ``optimize(..., return_heatmap=True)``, or a list with one
        ``{parameter: value}`` mapping per variant. It has to hold **every**
        variant you tried, also the bad ones.
    drop_flat : bool, default False
        Leave out variants that never traded, with a warning that names them,
        instead of refusing them.

    Returns
    -------
    pandas.DataFrame
        One row per bar after the first and one column per variant, named like
        ``n1=10|n2=30``.

    Raises
    ------
    ValueError
        If there is no parameter set, if one appears twice, if ``params`` is a
        single mapping instead of a list, if a run gives no equity curve, or if an
        account was lost completely.

    References
    ----------
    backtesting.py, ``Backtest.run`` and ``Backtest.optimize``:
    https://kernc.github.io/backtesting.py/doc/backtesting/backtesting.html
    """
    if isinstance(params, Mapping):
        raise ValueError(
            "expected a list with one mapping per variant, got a single mapping; put it in a "
            "list if you really tried only one"
        )
    sets: list[dict[str, Any]] = (
        params_from_heatmap(params)
        if isinstance(params, pd.Series)
        else [dict(entry) for entry in params]
    )
    if not sets:
        raise ValueError("there is no parameter set to run")
    names = [_variant_name(entry) for entry in sets]
    _refuse_repeats(list(names))

    # run() stores its result on the object, and plot() draws the stored one.
    runner = copy.copy(backtest)
    curves: dict[str, pd.Series] = {}
    for name, entry in zip(names, sets, strict=True):
        stats = runner.run(**entry)
        try:
            curves[name] = stats["_equity_curve"]["Equity"]
        except (KeyError, TypeError):
            raise ValueError(
                f"the run of {name!r} gave no equity curve; expected the result of "
                "Backtest.run() with '_equity_curve'"
            ) from None
    return returns_from_equity(curves, drop_flat=drop_flat)
