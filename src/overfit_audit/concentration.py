"""Profit concentration: does the whole profit rest on a few good periods?

The best days always hold a large part of a profit, also when nothing is wrong. The
functions here therefore put each number next to the one of normally distributed
returns with the same length, mean and standard deviation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from overfit_audit._validation import as_returns_1d

__all__ = ["ProfitConcentration", "profit_concentration"]

_ROUNDING = 1e-12


@dataclass(frozen=True)
class ProfitConcentration:
    """Result of :func:`profit_concentration`.

    ``total`` is the sum of the ``n_obs`` returns and ``total_without_best`` the sum
    without the ``n_best`` highest ones. ``best_share`` is the part of the total that
    those hold; above 1 means that the other periods lost money together.
    ``periods_to_zero`` is the smallest number of best periods without which nothing is
    left of the profit. The two ``normal_`` fields hold the same numbers for normally
    distributed returns with the same length, mean and standard deviation. These four
    are ``None`` when the returns do not add up to a profit.
    """

    n_obs: int
    total: float
    n_best: int
    total_without_best: float
    best_share: float | None
    normal_best_share: float | None
    periods_to_zero: int | None
    normal_periods_to_zero: int | None

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a JSON-safe dictionary."""
        return asdict(self)


def _normal_returns(mean: float, sd: float, n_obs: int) -> NDArray[np.float64]:
    """Normal scores, highest first, with exactly this mean and standard deviation."""
    ranks = np.arange(n_obs, 0, -1, dtype=np.float64)
    scores = stats.norm.ppf((ranks - 0.375) / (n_obs + 0.25))
    return np.asarray(mean + sd * scores / scores.std(ddof=1), dtype=np.float64)


def _periods_to_zero(highest_first: NDArray[np.float64], total: float, slack: float) -> int:
    """Smallest number of leading values that add up to ``total``; it exists for total > 0."""
    reached = np.cumsum(highest_first) >= total - slack
    return int(np.argmax(reached)) + 1 if reached.any() else highest_first.size


def profit_concentration(returns: Any, *, n_best: int | None = None) -> ProfitConcentration:
    """Say how much of a strategy's profit comes from its best periods.

    Parameters
    ----------
    returns : array-like or pandas.Series
        Per-period returns, or one return per trade as a fraction of the account value.
        At least three.
    n_best : int, optional
        How many of the best periods to take out for ``best_share`` and
        ``total_without_best``. The default is 1 % of the periods, rounded up.

    Returns
    -------
    ProfitConcentration
        The numbers of these returns next to those of normally distributed returns.

    Raises
    ------
    ValueError
        If the returns are invalid, or ``n_best`` is not an integer from 1 to one less
        than the number of periods.

    Notes
    -----
    The profit is the sum of the returns, as in the mean and the Sharpe ratio, and not
    the growth of an account that reinvests everything.

    The normal returns for the comparison are not random. They are the normal scores
    ``Phi^-1((i - 3/8) / (n + 1/4))`` for ``i = 1, ..., n`` (Blom, 1958), scaled to the
    mean and standard deviation of ``returns``. How often real normal returns differ
    from them is shown in ``docs/concentration.md``.

    A small ``periods_to_zero`` is not an error by itself. Trend following, for
    example, earns its money in few periods by design. It says that the result
    depends on having been in the market in exactly those periods. Lopez de Prado
    (2018, chapter 14) measures the same thing with a Herfindahl index.

    References
    ----------
    Blom, G. (1958). Statistical Estimates and Transformed Beta-Variables. Wiley.

    Lopez de Prado, M. (2018). Advances in Financial Machine Learning, chapter 14.
    Wiley.
    """
    values = as_returns_1d(returns, min_obs=3)
    n_obs = int(values.size)
    if n_best is None:
        n_best = -(-n_obs // 100)
    elif (
        isinstance(n_best, (bool, np.bool_))
        or not isinstance(n_best, (int, np.integer))
        or not 1 <= n_best < n_obs
    ):
        raise ValueError(f"n_best must be an integer from 1 to {n_obs - 1}, got {n_best!r}")
    n_best = int(n_best)

    highest_first = np.sort(values)[::-1]
    total = math.fsum(values)
    slack = _ROUNDING * math.fsum(np.abs(values))
    left = math.fsum(highest_first[n_best:])
    if total <= slack:
        return ProfitConcentration(n_obs, total, n_best, left, None, None, None, None)

    normal = _normal_returns(total / n_obs, float(values.std(ddof=1)), n_obs)
    return ProfitConcentration(
        n_obs=n_obs,
        total=total,
        n_best=n_best,
        total_without_best=left,
        best_share=(total - left) / total,
        normal_best_share=float(normal[:n_best].sum()) / total,
        periods_to_zero=_periods_to_zero(highest_first, total, slack),
        normal_periods_to_zero=_periods_to_zero(normal, total, slack),
    )
