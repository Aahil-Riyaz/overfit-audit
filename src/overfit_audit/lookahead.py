"""Audit signals and positions for lookahead and sensitivity to available history."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import date
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_integer_dtype, is_numeric_dtype
from scipy import special

from overfit_audit._json import _json_float
from overfit_audit._resample import as_rng
from overfit_audit._validation import as_returns_2d
from overfit_audit.bootstrap import _align_benchmark
from overfit_audit.sharpe import sharpe_difference, sharpe_ratio

__all__ = [
    "DelayScan",
    "Failure",
    "LookaheadReport",
    "check_future_perturbation",
    "check_truncation",
    "check_warmup",
    "delay_scan",
]

_Signal = Callable[[pd.DataFrame], pd.Series | pd.DataFrame]
_Seed = int | np.random.Generator | None
_MAX_FAILURES = 100


@dataclass(frozen=True)
class Failure:
    """One mismatched signal value at a given cut or start position."""

    check: str
    cut: int
    row_label: object
    column: object
    full_value: object
    other_value: object

    def to_dict(self) -> dict[str, object]:
        """Serialize one mismatch from a leakage or warm-up audit.

        Returns
        -------
        dict
            Failure fields with labels and values converted to JSON-safe forms.

        References
        ----------
        Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
        machine-learning-based science, Patterns 4(9), 100804.
        """
        return {
            "check": self.check,
            "cut": self.cut,
            "row_label": _json_value(self.row_label),
            "column": _json_value(self.column),
            "full_value": _json_value(self.full_value),
            "other_value": _json_value(self.other_value),
        }


@dataclass(frozen=True)
class LookaheadReport:
    """Audit status, number of signal values compared, and up to 100 mismatches."""

    ok: bool
    n_compared: int
    failures: list[Failure]

    def to_dict(self) -> dict[str, object]:
        """Serialize the audit result.

        Returns
        -------
        dict
            Audit status, comparison count, and JSON-safe failure records.

        References
        ----------
        Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
        machine-learning-based science, Patterns 4(9), 100804.
        """
        return {
            "ok": self.ok,
            "n_compared": self.n_compared,
            "failures": [failure.to_dict() for failure in self.failures],
        }

    def raise_if_failed(self) -> None:
        """Raise an assertion with the first mismatch if the audit failed.

        Raises
        ------
        AssertionError
            If the audit detected at least one mismatch.

        References
        ----------
        Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
        machine-learning-based science, Patterns 4(9), 100804.
        """
        if not self.ok:
            first = self.failures[0]
            raise AssertionError(
                f"{first.check} failed at cut or start {first.cut}, "
                f"row {first.row_label!r}, column {first.column!r}. "
                f"Full output {first.full_value!r}, comparison output {first.other_value!r}."
            )


def check_truncation(
    fn: _Signal,
    data: pd.DataFrame,
    cuts: Iterable[int] | None = None,
    n_cuts: int = 40,
    seed: _Seed = 0,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> LookaheadReport:
    """Compare full-run outputs with runs that omit future rows.

    Parameters
    ----------
    fn : callable
        Signal function returning a Series or DataFrame with its input index.
    data : pandas.DataFrame
        Observations ordered from oldest to newest.
    cuts : iterable of int, optional
        Positions of the first omitted row, between 1 and `len(data) - 1`.
    n_cuts : int, default 40
        Maximum number of distinct random cuts when `cuts` is omitted.
    seed : int, numpy.random.Generator or None, default 0
        Random seed or generator used to sample cuts.
    rtol, atol : float
        Relative and absolute tolerances for numeric outputs.

    Returns
    -------
    LookaheadReport
        Comparisons of `fn(data.iloc[:c])` with the first `c` full-run outputs.
        A numeric pair matches when `abs(other - full) <= atol + rtol * abs(full)`
        or both values are missing.

    References
    ----------
    Lopez de Prado (2018), Advances in Financial Machine Learning, chapter 7.
    Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
    machine-learning-based science, Patterns 4(9), 100804.
    """
    _validate_inputs(data, rtol, atol)
    positions = _cuts(len(data), cuts, n_cuts, as_rng(seed))
    full = _run_signal(fn, data)
    failures: list[Failure] = []
    n_compared = 0

    for cut in positions:
        other = _run_signal(fn, data.iloc[:cut])
        n_compared += _compare(full.iloc[:cut], other, "truncation", cut, rtol, atol, failures)

    return LookaheadReport(not failures, n_compared, failures)


def check_future_perturbation(
    fn: _Signal,
    data: pd.DataFrame,
    cuts: Iterable[int] | None = None,
    n_cuts: int = 20,
    seed: _Seed = 0,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> LookaheadReport:
    """Check whether changing future rows affects earlier outputs.

    Parameters
    ----------
    fn : callable
        Signal function returning a Series or DataFrame with its input index.
    data : pandas.DataFrame
        Observations ordered from oldest to newest.
    cuts : iterable of int, optional
        Positions of the first perturbed row, between 1 and `len(data) - 1`.
    n_cuts : int, default 20
        Maximum number of distinct random cuts when `cuts` is omitted.
    seed : int, numpy.random.Generator or None, default 0
        Random seed or generator used for sampling, permutation, and scaling.
    rtol, atol : float
        Relative and absolute tolerances for numeric outputs.

    Returns
    -------
    LookaheadReport
        Comparisons of outputs before each cut after permuting the later rows
        and multiplying every numeric value in each later row by one uniform
        factor in `[0.5, 1.5]` drawn for that row. Sharing the factor within a
        row keeps orderings such as ``low <= close <= high`` intact. Numeric
        columns keep their dtype: integer columns are rounded and clipped to
        their range, so small integers can keep their value. A numeric pair
        matches when
        `abs(other - full) <= atol + rtol * abs(full)` or both values are missing.

    References
    ----------
    Lopez de Prado (2018), Advances in Financial Machine Learning, chapter 7.
    Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
    machine-learning-based science, Patterns 4(9), 100804.
    """
    _validate_inputs(data, rtol, atol)
    rng = as_rng(seed)
    positions = _cuts(len(data), cuts, n_cuts, rng)
    numeric_columns = [
        i
        for i, dtype in enumerate(data.dtypes)
        if is_numeric_dtype(dtype) and not is_bool_dtype(dtype)
    ]
    wide_integers = {i for i in numeric_columns if _needs_exact_integers(data.iloc[:, i])}
    prefix_data = data
    if wide_integers:
        # Keep integers that could round when the scaled suffix promotes the column.
        prefix_data = data.copy()
        for column in wide_integers:
            prefix_data.isetitem(column, data.iloc[:, column].astype(object))
    full = _run_signal(fn, data)
    failures: list[Failure] = []
    n_compared = 0

    for cut in positions:
        future = data.iloc[cut + rng.permutation(len(data) - cut)].copy()
        future.index = data.index[cut:]
        # One factor per row keeps relations inside a row, such as low <= open,
        # close <= high, while every future value still changes.
        factors = rng.uniform(0.5, 1.5, size=len(future))
        for column in numeric_columns:
            future.isetitem(
                column,
                _scale_column(future.iloc[:, column], factors, column in wide_integers),
            )

        perturbed = pd.concat([prefix_data.iloc[:cut], future])
        other = _run_signal(fn, perturbed)
        n_compared += _compare(
            full.iloc[:cut], other.iloc[:cut], "future_perturbation", cut, rtol, atol, failures
        )

    return LookaheadReport(not failures, n_compared, failures)


def check_warmup(
    fn: _Signal,
    data: pd.DataFrame,
    starts: Iterable[int] | None = None,
    last: int = 1,
    rtol: float = 1e-6,
    atol: float = 1e-12,
    *,
    n_starts: int = 20,
    seed: _Seed = 0,
) -> LookaheadReport:
    """Check how much starting history affects the latest signal outputs.

    Parameters
    ----------
    fn : callable
        Signal function returning a Series or DataFrame with its input index.
    data : pandas.DataFrame
        Observations ordered from oldest to newest.
    starts : iterable of int, optional
        First row positions for the shortened runs, between 0 and
        `len(data) - last`. Repeated positions are compared once.
    n_starts : int, default 20
        When starts are omitted, sample up to this many positions without replacement.
    seed : int, numpy.random.Generator or None, default 0
        Random seed or generator used only when sampling positions.
    last : int, default 1
        Number of final rows to compare per starting position.
    rtol, atol : float
        Relative and absolute tolerances for numeric outputs.

    Returns
    -------
    LookaheadReport
        Comparisons of the final `last` outputs of `fn(data.iloc[s:])` and the
        full run. A numeric pair matches when
        `abs(other - full) <= atol + rtol * abs(full)` or both values are missing.

    References
    ----------
    Hunter (1986), The exponentially weighted moving average, Journal of
    Quality Technology 18(4), 203–210.
    """
    _validate_inputs(data, rtol, atol)
    if not _integer(last) or not 1 <= last <= len(data):
        raise ValueError("last must be a positive integer no greater than the number of rows")
    if starts is None:
        if not _integer(n_starts) or n_starts < 1:
            raise ValueError("n_starts must be a positive integer")
        count = len(data) - last + 1
        picks = as_rng(seed).choice(count, size=min(n_starts, count), replace=False)
        positions = np.sort(picks).tolist()
    else:
        positions = list(dict.fromkeys(_positions(starts, "starts", 0, len(data) - last)))
    full = _run_signal(fn, data).iloc[-last:]
    failures: list[Failure] = []
    n_compared = 0

    for start in positions:
        other = _run_signal(fn, data.iloc[start:]).iloc[-last:]
        n_compared += _compare(full, other, "warmup", start, rtol, atol, failures)

    return LookaheadReport(not failures, n_compared, failures)


@dataclass(frozen=True)
class DelayScan:
    """Result of :func:`delay_scan`.

    ``sharpe[d]`` and ``mean_return[d]`` belong to a run in which every position is
    taken ``d`` bars late, per period. ``drop`` is the largest loss of Sharpe ratio
    from one delay to the next, as a share of the best one in the scan, and
    ``drop_delay`` is the delay at which it shows. They are 0 and ``None`` if no delay
    has a positive Sharpe ratio or nothing is lost. ``sharp_drop`` is true when the loss
    is at least ``max_drop`` and ``p_value`` is below ``alpha``.
    """

    sharpe: tuple[float, ...]
    mean_return: tuple[float, ...]
    drop: float
    drop_delay: int | None
    p_value: float
    sharp_drop: bool
    n_obs: int

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a JSON-safe dictionary."""
        return asdict(self)


def delay_scan(
    positions: Any,
    returns: Any,
    max_delay: int = 3,
    *,
    max_drop: float = 0.5,
    alpha: float = 0.05,
) -> DelayScan:
    """Repeat a backtest with every position taken 0, 1, ... ``max_delay`` bars late.

    A strategy that uses the price of the bar in which it trades looks good on time
    and has nothing left one bar later. Needs only the positions, so it works with
    the output of any backtester.

    Parameters
    ----------
    positions : array-like, pandas.Series or pandas.DataFrame
        Share of the account held **during** each period, negative when short: what your
        backtest multiplies with the returns, usually ``signal.shift(1)``. One row per
        period, oldest first, and one column per instrument. Write 0 where nothing is
        held; missing values are refused.
    returns : array-like, pandas.Series or pandas.DataFrame
        Return of the instrument in the same periods, not of the strategy, with the
        same columns as ``positions``. Two pandas inputs are aligned by index, and
        labels that do not match are refused.
    max_delay : int, default 3
        Largest delay in bars.
    max_drop : float, default 0.5
        Share of the best Sharpe ratio that may be lost from one delay to the next.
    alpha : float, default 0.05
        Level for ``p_value``. Without it, most strategies without any edge would
        show a sharp drop, because their Sharpe ratios are noise.

    Returns
    -------
    DelayScan
        Mean return and Sharpe ratio at each delay, and the sharpest drop.

    Raises
    ------
    ValueError
        If the inputs are invalid or do not match, if an index has repeated labels, more
        than one level or the newest period first, if fewer than five periods are left, if
        the strategy earns the same in every period at some delay, or if an option is out
        of range.

    Notes
    -----
    All delays are compared over the same periods, so the first ``max_delay`` returns
    are left out. ``p_value`` tests the two Sharpe ratios around the sharpest drop with
    :func:`overfit_audit.sharpe.sharpe_difference` and is multiplied by ``max_delay``,
    because the sharpest of so many drops was picked. It comes from Student's t
    distribution, with the number of periods in the market minus 1 as degrees of freedom,
    because a few trades in a long sample say no more than a few trades.

    A sharp drop is a question, not a proof. An honest strategy whose edge lasts for
    one bar shows it too. A leak that reaches several bars ahead fades slowly and may
    not show it: test the signal function with :func:`check_truncation`.
    """
    if not _integer(max_delay) or max_delay < 1:
        raise ValueError("max_delay must be a positive integer")
    if not (np.isfinite(max_drop) and max_drop > 0.0):
        raise ValueError("max_drop must be a finite number above 0")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")

    held, moves = _positions_and_returns(positions, returns)
    n_obs = len(moves) - int(max_delay)
    if n_obs < 5:
        raise ValueError(f"need at least 5 periods after the first {max_delay}, got {n_obs}")
    earned = [
        np.sum(held[max_delay - delay : len(held) - delay] * moves[max_delay:], axis=1)
        for delay in range(max_delay + 1)
    ]
    sharpe = []
    for delay, series in enumerate(earned):
        try:
            sharpe.append(sharpe_ratio(series))
        except ValueError as exc:
            raise ValueError(f"no Sharpe ratio with positions {delay} bar(s) late: {exc}") from None

    best = max(sharpe)
    drops = -np.diff(sharpe)
    delay = int(np.argmax(drops)) + 1
    drop, drop_delay, p_value = 0.0, None, 1.0
    if best > 0.0 and drops[delay - 1] > 0.0:
        drop, drop_delay = float(drops[delay - 1]) / best, delay
        test = sharpe_difference(earned[delay - 1], earned[delay])
        in_market = min(np.count_nonzero(earned[delay - 1]), np.count_nonzero(earned[delay]))
        tail = special.stdtr(max(in_market - 1, 1), -abs(test.statistic))
        p_value = min(1.0, max_delay * 2.0 * float(tail))
    return DelayScan(
        sharpe=tuple(sharpe),
        mean_return=tuple(float(series.mean()) for series in earned),
        drop=drop,
        drop_delay=drop_delay,
        p_value=p_value,
        sharp_drop=drop >= max_drop and p_value < alpha,
        n_obs=n_obs,
    )


def _positions_and_returns(positions: Any, returns: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return both as periods x instruments with the same labels in the same order."""
    positions = _align_benchmark(returns, positions, name="positions")
    if isinstance(positions, pd.DataFrame) and isinstance(returns, pd.DataFrame):
        ours, theirs = positions.columns, returns.columns
        if not (ours.is_unique and theirs.is_unique and set(ours) == set(theirs)):
            raise ValueError("positions and returns must have the same columns, each of them once")
        positions = positions[theirs]
    for name, table in (("positions", positions), ("returns", returns)):
        if not isinstance(table, (pd.Series, pd.DataFrame)):
            continue
        index = table.index
        if isinstance(index, pd.MultiIndex) or not index.is_unique:
            raise ValueError(
                f"{name} must have one row per period, with a column for each instrument; "
                "its index has repeated labels or more than one level"
            )
        dates = isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex))
        falling = len(index) > 1 and index.is_monotonic_decreasing
        if falling or (dates and not index.is_monotonic_increasing):
            raise ValueError(f"{name} must be in time order, oldest first")
    held = np.asarray(positions, dtype=np.float64)
    if np.isnan(held).any():
        raise ValueError(
            f"positions contains {int(np.isnan(held).sum())} missing value(s); write 0 where "
            "nothing is held and repeat a position that stays open"
        )
    held, moves = as_returns_2d(held, name="positions"), as_returns_2d(returns)
    if held.shape != moves.shape:
        raise ValueError(
            f"positions and returns must have the same shape, got {held.shape} and {moves.shape}"
        )
    return held, moves


def _validate_inputs(data: pd.DataFrame, rtol: float, atol: float) -> None:
    if not isinstance(data, pd.DataFrame) or len(data) == 0:
        raise ValueError("data must be a pandas DataFrame with rows in time order")
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol >= 0 and atol >= 0):
        raise ValueError("rtol and atol must be finite and non-negative")


def _integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _scale_column(values: pd.Series, factors: np.ndarray, exact: bool) -> pd.Series:
    """Multiply a numeric column by per-row factors and keep its dtype.

    Integer columns are rounded to the nearest integer and clipped to the
    dtype's range; integers beyond 2**53 stay in an object column as before.
    """
    scaled = values * factors
    if exact:
        return scaled.astype(object)
    dtype = values.dtype
    if is_integer_dtype(dtype):
        info = np.iinfo(getattr(dtype, "numpy_dtype", dtype))
        rounded = scaled.round().clip(lower=float(info.min), upper=float(info.max))
        return rounded.astype(dtype)
    return scaled.astype(dtype)


def _needs_exact_integers(values: pd.Series) -> bool:
    return is_integer_dtype(values.dtype) and (values.gt(2**53).any() or values.lt(-(2**53)).any())


def _positions(values: Iterable[int], name: str, low: int, high: int) -> list[int]:
    positions = list(values)
    if not positions or any(not _integer(value) or not low <= value <= high for value in positions):
        raise ValueError(f"{name} must contain integer positions between {low} and {high}")
    return [int(value) for value in positions]


def _cuts(
    n_obs: int, cuts: Iterable[int] | None, n_cuts: int, rng: np.random.Generator
) -> list[int]:
    if n_obs < 2:
        raise ValueError("data must contain at least two rows to compare a prefix")
    if cuts is not None:
        return _positions(cuts, "cuts", 1, n_obs - 1)
    if not _integer(n_cuts) or n_cuts < 1:
        raise ValueError("n_cuts must be a positive integer")
    picks = rng.choice(n_obs - 1, size=min(n_cuts, n_obs - 1), replace=False) + 1
    return np.sort(picks).tolist()


def _run_signal(fn: _Signal, data: pd.DataFrame) -> pd.Series | pd.DataFrame:
    result = fn(data.copy())
    if not isinstance(result, (pd.Series, pd.DataFrame)):
        raise ValueError("fn must return a pandas Series or DataFrame")
    if not result.index.equals(data.index):
        raise ValueError("fn must return the input index in the same order")
    if isinstance(result, pd.DataFrame) and len(result.columns) == 0:
        raise ValueError("fn must return at least one signal column")
    return result


def _compare(
    full: pd.Series | pd.DataFrame,
    other: pd.Series | pd.DataFrame,
    check: str,
    cut: int,
    rtol: float,
    atol: float,
    failures: list[Failure],
) -> int:
    if isinstance(full, pd.Series) and isinstance(other, pd.Series):
        full_frame = full.to_frame()
        other_frame = other.to_frame()
        labels = [full.name]
    elif isinstance(full, pd.DataFrame) and isinstance(other, pd.DataFrame):
        if not full.columns.equals(other.columns):
            raise ValueError("fn must return the same DataFrame columns on every run")
        full_frame, other_frame = full, other
        labels = full.columns
    else:
        raise ValueError("fn must return the same pandas output type on every run")

    mismatches = np.column_stack(
        [
            ~_matches(full_frame.iloc[:, i], other_frame.iloc[:, i], rtol, atol)
            for i in range(len(labels))
        ]
    )
    remaining = _MAX_FAILURES - len(failures)
    if remaining:
        for cell in np.flatnonzero(mismatches)[:remaining]:
            row, column = divmod(cell, len(labels))
            failures.append(
                Failure(
                    check,
                    cut,
                    full_frame.index[row],
                    labels[column],
                    full_frame.iat[row, column],
                    other_frame.iat[row, column],
                )
            )

    # pandas 2.0 returns a NumPy integer here, which json.dumps refuses.
    return int(full_frame.size)


def _matches(full: pd.Series, other: pd.Series, rtol: float, atol: float) -> np.ndarray:
    if (rtol or atol) and all(
        is_numeric_dtype(dtype) and not is_bool_dtype(dtype) for dtype in (full.dtype, other.dtype)
    ):
        dtype = (
            np.complex128
            if is_complex_dtype(full.dtype) or is_complex_dtype(other.dtype)
            else np.float64
        )
        return np.isclose(
            other.to_numpy(dtype=dtype, na_value=np.nan),
            full.to_numpy(dtype=dtype, na_value=np.nan),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )

    full_values = full.to_numpy(dtype=object)
    other_values = other.to_numpy(dtype=object)
    missing_full = pd.isna(full_values)
    missing_other = pd.isna(other_values)
    present = ~(missing_full | missing_other)
    matches = missing_full & missing_other
    matches[present] = full_values[present] == other_values[present]
    return matches


def _json_value(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return _json_float(float(value))
    if isinstance(value, (date, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)
