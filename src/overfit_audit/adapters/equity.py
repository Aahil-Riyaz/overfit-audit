"""Turn equity curves into the ``T x N`` table of returns that ``audit()`` reads.

This helper needs no backtesting library. Use it with any framework that gives
you the account value over time for every variant you tried. The adapters for
backtesting.py and vectorbt build on it.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd

from overfit_audit._table import _names

__all__ = ["returns_from_equity"]


def _variant_name(params: Mapping[Any, Any]) -> str:
    """Name one variant by its parameters, for example ``fast=10|slow=50``."""
    return "|".join(f"{key}={_plain(value)}" for key, value in params.items())


def _plain(value: Any) -> Any:
    """Give the Python value behind a NumPy scalar, so that names stay short."""
    return value.item() if isinstance(value, np.generic) else value


def _refuse_repeats(names: list[Hashable]) -> None:
    index = pd.Index(names, dtype=object)
    if index.has_duplicates:
        twice = list(index[index.duplicated()].unique())
        raise ValueError(
            f"variant name(s) {_names(twice)} appear more than once; every variant needs its own "
            "name"
        )


def _without_flat(table: pd.DataFrame, drop_flat: bool) -> pd.DataFrame:
    """Refuse, or leave out with a warning, variants whose returns never change."""
    array = table.to_numpy()
    flat = np.ptp(array, axis=0) == 0
    if not flat.any():
        return table
    names = list(table.columns[flat])
    if flat.all():
        raise ValueError("no variant ever changed the account value, so there is nothing to audit")
    if not drop_flat:
        raise ValueError(
            f"variant(s) {_names(names)} never changed the account value, as when a variant never "
            "traded, so they have no Sharpe ratio; pass drop_flat=True to leave them out"
        )
    warnings.warn(
        f"left out {len(names)} of {len(flat)} variants that never changed the account value: "
        f"{_names(names)}",
        UserWarning,
        stacklevel=3,
    )
    return table.loc[:, ~flat]


def _checked_curve(name: Hashable, curve: Any) -> pd.Series:
    series = curve if isinstance(curve, pd.Series) else pd.Series(np.asarray(curve))
    shown = repr(str(name))
    if series.index.has_duplicates:
        twice = series.index[series.index.duplicated()][0]
        raise ValueError(f"the equity curve of {shown} has more than one value for {twice}")
    if not series.index.is_monotonic_increasing:
        raise ValueError(f"the equity curve of {shown} is not in order of time, oldest value first")
    try:
        values = series.to_numpy(dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"the equity curve of {shown} holds something that is not a number"
        ) from None
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        raise ValueError(
            f"the equity curve of {shown} has {bad.size} missing or infinite value(s), the first "
            f"at {series.index[bad[0]]}. Nothing is filled in for you"
        )
    low = np.flatnonzero(values <= 0)
    if low.size:
        raise ValueError(
            f"the equity curve of {shown} is zero or less at {series.index[low[0]]}, so "
            "percentage returns do not exist from there on. If this is a running profit that "
            "starts at 0, add the starting capital to every value. If the account was lost, "
            "leave this variant out and still count it in n_trials"
        )
    return pd.Series(values, index=series.index)


def returns_from_equity(
    curves: Mapping[Any, Any] | pd.DataFrame,
    *,
    align: Literal["exact", "inner"] = "exact",
    drop_flat: bool = False,
) -> pd.DataFrame:
    r"""Turn one equity curve per variant into a ``T x N`` table of simple returns.

    For account values :math:`E_0, \ldots, E_T` the returns are
    :math:`r_t = E_t / E_{t-1} - 1` for :math:`t = 1, \ldots, T`. The first value
    only serves as the start, so the table has one row less than the curves.

    Parameters
    ----------
    curves : mapping or pandas.DataFrame
        Account values, oldest first: a mapping from the name of a variant to its
        curve (a pandas Series, or a plain sequence without times), or a DataFrame
        with one column per variant. Pass **every** variant you tried, also the
        bad ones.
    align : {"exact", "inner"}, default "exact"
        ``"exact"`` refuses curves whose times differ. ``"inner"`` keeps the times
        that all curves share and warns with the number of rows left out. A return
        then covers the whole step between two shared times.
    drop_flat : bool, default False
        Leave out variants whose account value never changes, with a warning that
        names them, instead of refusing them.

    Returns
    -------
    pandas.DataFrame
        One row per period and one column per variant, in the order given.

    Raises
    ------
    ValueError
        If there is no curve, if names repeat, or if a curve is unordered, has
        gaps, is zero or less anywhere, or has other times than the first one.

    Examples
    --------
    >>> table = returns_from_equity({"a": [100, 110, 99], "b": [100, 100, 105]})
    >>> table.round(3).to_dict("list")
    {'a': [0.1, -0.1], 'b': [0.0, 0.05]}
    """
    if align not in ("exact", "inner"):
        raise ValueError(f"align must be 'exact' or 'inner', got {align!r}")
    if isinstance(curves, pd.DataFrame):
        names = list(curves.columns)
        pairs = [(name, curves.iloc[:, i]) for i, name in enumerate(names)]
    elif isinstance(curves, Mapping):
        names = list(curves)
        pairs = list(curves.items())
    else:
        raise ValueError(
            "curves must map the name of each variant to its equity curve, or be a DataFrame "
            f"with one column per variant, got {type(curves).__name__}"
        )
    if not names:
        raise ValueError("there is no equity curve")
    _refuse_repeats(names)

    checked = [_checked_curve(name, curve) for name, curve in pairs]
    shared = checked[0].index
    if align == "exact":
        for name, series in zip(names, checked, strict=True):
            if not series.index.equals(shared):
                raise ValueError(
                    f"the equity curves of {str(names[0])!r} ({len(shared)} rows) and "
                    f"{str(name)!r} ({len(series)} rows) do not cover the same times. Run every "
                    "variant on the same data, or pass align='inner' to keep only the times that "
                    "all of them share"
                )
    else:
        everything = shared
        for series in checked[1:]:
            shared = shared.intersection(series.index)
            everything = everything.union(series.index)
        dropped = len(everything) - len(shared)
        if dropped:
            warnings.warn(
                f"left out {dropped} of {len(everything)} rows that not every equity curve has",
                UserWarning,
                stacklevel=2,
            )
    if len(shared) < 3:
        raise ValueError(
            f"the equity curves share {len(shared)} row(s); at least 3 are needed for 2 returns"
        )

    levels = np.column_stack([series.loc[shared].to_numpy() for series in checked])
    table = pd.DataFrame(levels[1:] / levels[:-1] - 1.0, index=shared[1:])
    table.columns = pd.Index(names, tupleize_cols=False)
    return _without_flat(table, drop_flat)
