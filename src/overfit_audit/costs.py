"""Break-even transaction cost: how much trading may cost before a result is gone.

Costs here are a fraction of the amount traded. Turnover is the amount traded in a
period as a fraction of the account value, with buys and sells both counted: moving
from cash to fully invested is 1, turning a full long position into a full short one
is 2, and a round trip (buy, later sell) is 2 in total.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import optimize

from overfit_audit._json import _json_float
from overfit_audit._validation import as_returns_1d
from overfit_audit.bootstrap import _align_benchmark
from overfit_audit.sharpe import sharpe_ratio

__all__ = ["BreakEvenCost", "break_even_cost"]


@dataclass(frozen=True)
class BreakEvenCost:
    """Result of :func:`break_even_cost`.

    ``mean_cost`` and ``sharpe_cost`` are the costs, as a fraction of the amount
    traded, at which the mean return falls to ``target_mean`` and the per-period
    Sharpe ratio to ``target_sharpe``. They are 0 when the target is missed even
    before costs, and ``math.inf`` when nothing was traded and it is met.
    ``mean_return`` and ``sharpe`` are the values before costs.
    """

    mean_cost: float
    sharpe_cost: float
    mean_return: float
    sharpe: float
    mean_turnover: float
    target_mean: float
    target_sharpe: float
    n_obs: int

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a JSON-safe dictionary, with infinity as the string "inf"."""
        return {
            name: _json_float(value) if isinstance(value, float) else value
            for name, value in asdict(self).items()
        }


def break_even_cost(
    returns: Any,
    turnover: Any,
    *,
    target_mean: float = 0.0,
    target_sharpe: float = 0.0,
) -> BreakEvenCost:
    """Transaction cost at which a strategy's mean return and Sharpe ratio fall to a target.

    With cost ``c``, period ``t`` earns ``returns[t] - c * turnover[t]``. If trading
    costs you more than the break-even cost, with fees, spread and slippage together,
    the strategy would have lost money on average over this sample.

    Parameters
    ----------
    returns : array-like or pandas.Series
        Per-period returns **before** costs, at least three. If your backtest has
        already deducted a cost ``c0``, add it back: ``returns + c0 * turnover``.
    turnover : array-like or pandas.Series
        Amount traded in each period divided by the account value, never negative,
        with buys and sells both counted. Two pandas inputs are aligned by index,
        and labels that do not match are refused; anything else is compared row by
        row.
    target_mean : float, default 0.0
        Mean return per period that has to remain after costs.
    target_sharpe : float, default 0.0
        Per-period Sharpe ratio that has to remain after costs, 0 or more. The
        expected best of all no-skill trials (``audit(...).dsr.sr0``) is a stricter
        choice than 0.

    Returns
    -------
    BreakEvenCost
        Both costs with the values before costs. Multiply a cost by 10,000 for
        basis points of the amount traded, and by 2 for the cost of a round trip.

    Raises
    ------
    ValueError
        If the series are invalid, of different length or not on the same index, if
        the returns are nearly constant, if a turnover is negative, or if a target
        is not finite or ``target_sharpe`` is below 0.

    Notes
    -----
    The cost for the mean is exact: ``(mean(returns) - target_mean) / mean(turnover)``.
    For a Sharpe ratio above 0 the function solves
    ``mean(net) - target_sharpe * sd(net) = 0`` numerically. The left side is a
    concave function of the cost, above 0 without costs and not above 0 where the
    mean is gone, so there is exactly one solution in between. For
    ``target_sharpe=0`` it is the cost at which the mean return is 0.

    The costs describe this sample. They do not say whether the returns before
    costs were luck; check that with :func:`overfit_audit.audit` first.
    """
    target_mean = float(target_mean)
    target_sharpe = float(target_sharpe)
    if not math.isfinite(target_mean):
        raise ValueError(f"target_mean must be a finite number, got {target_mean!r}")
    if not math.isfinite(target_sharpe) or target_sharpe < 0.0:
        raise ValueError(f"target_sharpe must be a finite number >= 0, got {target_sharpe!r}")

    turnover = _align_benchmark(returns, turnover, name="turnover")
    gross = as_returns_1d(returns, min_obs=3)
    traded = as_returns_1d(turnover, name="turnover", min_obs=3)
    if traded.size != gross.size:
        raise ValueError(
            f"returns and turnover must have the same length, got {gross.size} and {traded.size}"
        )
    if np.any(traded < 0.0):
        raise ValueError(
            "turnover must not be negative; it is the amount traded, so sells count like buys"
        )

    sharpe = sharpe_ratio(gross)
    mean_return, mean_turnover = float(gross.mean()), float(traded.mean())

    def cost_for_mean(target: float) -> float:
        if mean_return <= target:
            return 0.0
        return (mean_return - target) / mean_turnover if mean_turnover > 0.0 else math.inf

    sharpe_cost = cost_for_mean(0.0) if sharpe > target_sharpe else 0.0
    if target_sharpe > 0.0 and 0.0 < sharpe_cost < math.inf:

        def excess(cost: float) -> float:
            net = gross - cost * traded
            return float(net.mean() - target_sharpe * net.std(ddof=1))

        if excess(0.0) <= 0.0:  # above the target by less than rounding
            sharpe_cost = 0.0
        elif excess(sharpe_cost) < 0.0:
            sharpe_cost = float(
                optimize.brentq(excess, 0.0, sharpe_cost, xtol=sharpe_cost * 1e-12)
            )
    return BreakEvenCost(
        mean_cost=cost_for_mean(target_mean),
        sharpe_cost=sharpe_cost,
        mean_return=mean_return,
        sharpe=sharpe,
        mean_turnover=mean_turnover,
        target_mean=target_mean,
        target_sharpe=target_sharpe,
        n_obs=int(gross.size),
    )
