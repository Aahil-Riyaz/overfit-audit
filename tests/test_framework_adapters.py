"""Tests for the equity helper and the vectorbt and backtesting.py adapters.

The fakes below have the shapes that vectorbt 1.2.2 and backtesting.py 0.6.6 return, so the
suite needs neither library.
"""

from __future__ import annotations

import subprocess
import sys
from collections import namedtuple
from typing import Any

import numpy as np
import pandas as pd
import pytest

from overfit_audit import audit
from overfit_audit.adapters import backtesting_py, returns_from_equity, vectorbt

DAYS = pd.date_range("2024-01-01", periods=6, freq="D")


def _curve(values: list[float], index: pd.Index = DAYS) -> pd.Series:
    return pd.Series(values, index=index)


# --- returns_from_equity ---------------------------------------------------


def test_equity_becomes_simple_returns_in_the_given_order() -> None:
    table = returns_from_equity(
        {"b": _curve([100, 110, 99, 99, 198, 99]), "a": _curve([1, 2, 1, 2, 1, 2])}
    )
    assert list(table.columns) == ["b", "a"]
    assert table.index.equals(DAYS[1:])
    np.testing.assert_allclose(table["b"], [0.1, -0.1, 0.0, 1.0, -0.5])
    np.testing.assert_allclose(table["a"], [1.0, -0.5, 1.0, -0.5, 1.0])


def test_returns_grow_back_to_the_equity_curve() -> None:
    rng = np.random.default_rng(3)
    levels = 10_000 * np.cumprod(1 + rng.normal(0, 0.02, (300, 4)), axis=0)
    table = returns_from_equity(pd.DataFrame(levels, columns=list("wxyz")))
    np.testing.assert_allclose((1 + table).prod() * levels[0], levels[-1])


def test_a_mapping_of_plain_sequences_works() -> None:
    table = returns_from_equity({"a": [100, 110, 99], "b": np.array([100, 100, 105])})
    np.testing.assert_allclose(table.to_numpy(), [[0.1, 0.0], [-0.1, 0.05]])


def test_tuple_names_stay_one_level() -> None:
    table = returns_from_equity({(5, 10): [1, 2, 3], (5, 20): [1, 3, 2]})
    assert table.columns.nlevels == 1
    assert list(table.columns) == [(5, 10), (5, 20)]


def test_curves_with_other_times_are_refused() -> None:
    late = _curve([1, 2, 3, 4, 5], DAYS[1:])
    with pytest.raises(ValueError, match="'a' .6 rows. and 'b' .5 rows. do not cover the same"):
        returns_from_equity({"a": _curve([1, 2, 3, 4, 5, 6]), "b": late})


def test_inner_keeps_shared_rows_and_says_how_many_were_left_out() -> None:
    late = _curve([10, 20, 30, 40, 50], DAYS[1:])
    with pytest.warns(UserWarning, match="left out 1 of 6 rows"):
        table = returns_from_equity(
            {"a": _curve([1, 2, 3, 4, 5, 6]), "b": late}, align="inner"
        )
    assert table.index.equals(DAYS[2:])
    np.testing.assert_allclose(table["a"], [1 / 2, 1 / 3, 1 / 4, 1 / 5])
    np.testing.assert_allclose(table["b"], [1.0, 1 / 2, 1 / 3, 1 / 4])


@pytest.mark.parametrize(
    ("curves", "message"),
    [
        ({}, "no equity curve"),
        ([1, 2, 3], "got list"),
        ({"a": [1, 2]}, "at least 3"),
        ({"a": [1, np.nan, 3]}, "1 missing or infinite value.*at 1"),
        ({"a": [1, 0, 3]}, "zero or less at 1"),
        ({"a": [0, 5, 3]}, "add the starting capital"),
        ({"a": ["x", "y", "z"]}, "not a number"),
        ({"a": _curve([1, 2, 3], DAYS[[2, 1, 0]])}, "not in order of time"),
        ({"a": _curve([1, 2, 3], DAYS[[0, 1, 1]])}, "more than one value for 2024-01-02"),
        (pd.DataFrame([[1, 2], [2, 3], [3, 4]], columns=["a", "a"]), "'a' appear more than once"),
    ],
)
def test_unclear_curves_are_refused(curves: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        returns_from_equity(curves)


def test_unknown_align_is_refused() -> None:
    with pytest.raises(ValueError, match="align must be"):
        returns_from_equity({"a": [1, 2, 3]}, align="outer")


def test_variants_that_never_traded_are_named_not_hidden() -> None:
    curves = {"idle": [5, 5, 5, 5], "a": [1, 2, 3, 2]}
    with pytest.raises(ValueError, match="'idle' never changed.*drop_flat=True"):
        returns_from_equity(curves)
    with pytest.warns(UserWarning, match="left out 1 of 2 variants.*'idle'"):
        table = returns_from_equity(curves, drop_flat=True)
    assert list(table.columns) == ["a"]
    with pytest.raises(ValueError, match="nothing to audit"):
        returns_from_equity({"idle": [5, 5, 5, 5]}, drop_flat=True)


# --- vectorbt --------------------------------------------------------------


class FakePortfolio:
    def __init__(self, returns: Any) -> None:
        self._returns = returns

    def returns(self) -> Any:
        return self._returns


def _grid(columns: pd.Index) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0, 0.01, (300, len(columns))), columns=columns)


def test_vectorbt_columns_get_readable_names() -> None:
    columns = pd.MultiIndex.from_tuples(
        [(5, 10, "BTC"), (5, 20, "BTC"), (10, 20, "BTC")],
        names=["fast_window", "slow_window", None],
    )
    returns = _grid(columns)
    table = vectorbt.returns_table(FakePortfolio(returns))
    assert list(table.columns) == [
        "fast_window=5|slow_window=10|BTC",
        "fast_window=5|slow_window=20|BTC",
        "fast_window=10|slow_window=20|BTC",
    ]
    np.testing.assert_array_equal(table.to_numpy(), returns.to_numpy())
    assert audit(table, n_boot=100, pbo_blocks=4).n_trials == 3


def test_vectorbt_single_level_attribute_and_series() -> None:
    returns = _grid(pd.Index([5, 10], name="window"))
    assert list(vectorbt.returns_table(FakePortfolio(returns)).columns) == [
        "window=5",
        "window=10",
    ]
    attribute = namedtuple("Portfolio", "returns")(returns)
    assert vectorbt.returns_table(attribute).shape == (300, 2)

    single = returns.iloc[:, 0]
    assert list(vectorbt.returns_table(FakePortfolio(single)).columns) == ["5"]
    unnamed = single.rename(None)
    assert list(vectorbt.returns_table(FakePortfolio(unnamed)).columns) == ["strategy"]


def test_vectorbt_refuses_what_it_cannot_read() -> None:
    returns = _grid(pd.Index(["a", "b"]))
    with pytest.raises(ValueError, match="expected a vectorbt Portfolio.*got DataFrame"):
        vectorbt.returns_table(returns)
    with pytest.raises(ValueError, match="'a' appear more than once"):
        vectorbt.returns_table(FakePortfolio(_grid(pd.Index(["a", "a"]))))
    returns.iloc[3, 1] = np.nan
    with pytest.raises(ValueError, match="returns of 'b' have missing"):
        vectorbt.returns_table(FakePortfolio(returns))
    returns["b"] = 0.0
    with pytest.raises(ValueError, match="'b' never changed"):
        vectorbt.returns_table(FakePortfolio(returns))
    with pytest.warns(UserWarning, match="left out 1 of 2"):
        assert list(vectorbt.returns_table(FakePortfolio(returns), drop_flat=True)) == ["a"]


# --- backtesting.py --------------------------------------------------------


class FakeBacktest:
    """Give every parameter set its own equity curve, like ``Backtest.run``."""

    def __init__(self, n_rows: int = 200) -> None:
        self.index = pd.date_range("2024-01-01", periods=n_rows, freq="D")
        self.calls: list[dict[str, Any]] = []

    def run(self, **params: Any) -> dict[str, Any]:
        self.calls.append(params)
        if params["n1"] == params["n2"]:
            equity = np.full(len(self.index), 10_000.0)
        else:
            rng = np.random.default_rng(params["n1"] * 100 + params["n2"])
            equity = 10_000 * np.cumprod(1 + rng.normal(0, 0.01, len(self.index)))
        curve = pd.DataFrame({"Equity": equity, "DrawdownPct": 0.0}, index=self.index)
        # Like the real one, which plots this when plot() gets no result.
        self._results = {"Sharpe Ratio": 1.0, "_equity_curve": curve, "params": params}
        return self._results


def _heatmap() -> pd.Series:
    index = pd.MultiIndex.from_tuples([(5, 10), (5, 20), (10, 20)], names=["n1", "n2"])
    return pd.Series([1.0, np.nan, 2.0], index=index, name="SQN")


def test_heatmap_gives_every_tried_set_with_plain_values() -> None:
    params = backtesting_py.params_from_heatmap(_heatmap())
    assert params == [{"n1": 5, "n2": 10}, {"n1": 5, "n2": 20}, {"n1": 10, "n2": 20}]
    assert all(type(value) is int for entry in params for value in entry.values())
    single = pd.Series([1.0, 2.0], index=pd.Index([5, 10], name="n1"))
    assert backtesting_py.params_from_heatmap(single) == [{"n1": 5}, {"n1": 10}]


@pytest.mark.parametrize(
    ("heatmap", "message"),
    [
        ({"n1": 5}, "got dict"),
        (pd.Series([1.0, 2.0]), "no parameter names"),
        (_heatmap().iloc[:0], "heatmap is empty"),
    ],
)
def test_other_inputs_are_not_taken_for_a_heatmap(heatmap: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        backtesting_py.params_from_heatmap(heatmap)


def test_every_set_runs_once_and_becomes_a_column() -> None:
    backtest = FakeBacktest()
    table = backtesting_py.returns_table(backtest, _heatmap())
    assert backtest.calls == backtesting_py.params_from_heatmap(_heatmap())
    assert list(table.columns) == ["n1=5|n2=10", "n1=5|n2=20", "n1=10|n2=20"]
    assert table.index.equals(backtest.index[1:])
    equity = FakeBacktest().run(n1=5, n2=20)["_equity_curve"]["Equity"]
    np.testing.assert_allclose(table["n1=5|n2=20"], equity.pct_change().iloc[1:])
    assert audit(table, n_boot=100, pbo_blocks=4).n_trials == 3

    listed = backtesting_py.returns_table(FakeBacktest(), [{"n1": 5, "n2": 20}])
    pd.testing.assert_frame_equal(listed, table[["n1=5|n2=20"]])


def test_the_last_result_of_the_backtest_stays() -> None:
    # Otherwise plot() after an audit would draw the last variant of the search.
    backtest = FakeBacktest()
    best = backtest.run(n1=5, n2=20)
    backtesting_py.returns_table(backtest, _heatmap())
    assert backtest._results is best


def test_backtesting_problems_name_the_variant() -> None:
    with pytest.raises(ValueError, match="expected a list with one mapping per variant"):
        backtesting_py.returns_table(FakeBacktest(), {"n1": 5, "n2": 20})
    with pytest.raises(ValueError, match="no parameter set"):
        backtesting_py.returns_table(FakeBacktest(), [])
    with pytest.raises(ValueError, match="'n1=5|n2=10' appear more than once"):
        backtesting_py.returns_table(FakeBacktest(), [{"n1": 5, "n2": 10}] * 2)
    idle = [{"n1": 5, "n2": 10}, {"n1": 7, "n2": 7}]
    with pytest.raises(ValueError, match="'n1=7|n2=7' never changed"):
        backtesting_py.returns_table(FakeBacktest(), idle)
    with pytest.warns(UserWarning, match="left out 1 of 2"):
        table = backtesting_py.returns_table(FakeBacktest(), idle, drop_flat=True)
    assert list(table.columns) == ["n1=5|n2=10"]

    class NoCurve:
        def run(self, **params: Any) -> dict[str, Any]:
            return {"Sharpe Ratio": 1.0}

    with pytest.raises(ValueError, match="'n1=5' gave no equity curve"):
        backtesting_py.returns_table(NoCurve(), [{"n1": 5}])


def test_importing_the_adapters_does_not_import_the_libraries() -> None:
    code = (
        "import sys, overfit_audit.adapters; "
        "print([m for m in ('vectorbt', 'backtesting', 'freqtrade') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
