# Break-even transaction cost

> New since 0.6.0 and not in a release yet. Until then install it from GitHub:
> `pip install "git+https://github.com/javadzareei/overfit-audit"`

How much may trading cost before a strategy stops earning anything? `break_even_cost()` answers with one number that you
can compare with your fees, spread and slippage. It needs two series: the return of each period **before costs**, and how
much was traded in it.

```python
import numpy as np
from overfit_audit.costs import break_even_cost

# Made-up daily returns in which a move is partly reversed the next day.
noise = np.random.default_rng(0).normal(0.0, 0.01, 1001)
market = noise[1:] - 0.1 * noise[:-1]

# The strategy bets every day against yesterday's move.
position = -np.sign(market[:-1])
returns = position * market[1:]                       # before costs
turnover = np.abs(np.diff(position, prepend=0.0))     # 2 when it turns from long to short

result = break_even_cost(returns, turnover)
print(f"Sharpe ratio before costs: {result.sharpe * 252**0.5:.2f} a year")
print(f"Break-even cost: {result.mean_cost * 1e4:.1f} basis points of the amount traded")
# Sharpe ratio before costs: 1.41 a year
# Break-even cost: 8.2 basis points of the amount traded
```

The Sharpe ratio looks good, but nothing is left once every buy and every sell costs 0.08 %.

## `break_even_cost(returns, turnover, *, target_mean=0.0, target_sharpe=0.0)`

- `returns`: per-period returns **before** costs. If your backtest has already deducted a cost `c0`, add it back first:
  `returns + c0 * turnover`. Otherwise the answer is only what you can pay on top of it.
- `turnover`: the amount traded in each period as a fraction of the account value, with buys and sells both counted. From
  cash to fully invested is 1. From fully long to fully short is 2. With one row per trade, an entry and an exit of the
  full account are 2. Two pandas inputs are aligned by index, and labels that do not match are refused.
- `target_mean` and `target_sharpe`: what has to remain after costs, per period. The default 0 asks when nothing is left.

The result has `mean_cost` and `sharpe_cost`, the costs at which the mean return and the Sharpe ratio fall to their
targets, and the values before costs. A cost is a fraction of the amount traded: `0.001` is 0.1 %, or 10 basis points, for
each buy and for each sell. A round trip costs twice that.

- With both targets at 0 the two costs are the same, because the Sharpe ratio is 0 where the mean is 0.
- A cost of 0 means that the target is missed even before costs. `inf` means that nothing was traded.

### Compare with luck instead of zero

After a search, a Sharpe ratio just above 0 is not worth much. The [report](report.md) says what the best of all your
tries would reach without any skill. Use it as the target. Here `trials` holds the returns before costs of everything you
tried, and `turnover` belongs to the selected column:

```python
report = audit(trials)
result = break_even_cost(trials[report.selected], turnover, target_sharpe=report.dsr.sr0)
```

`result.sharpe_cost` is then the cost at which the winner is no better than the luckiest of the tries. It is a rough
guide: the hurdle itself comes from the returns before costs.

## Method

With the cost $`c`$, period $`t`$ earns $`r_t - c\,q_t`$, where $`q_t`$ is the turnover. The mean return falls to the target
$`\mu^*`$ at exactly

```math
c = \frac{\bar r - \mu^*}{\bar q}.
```

For a Sharpe ratio $`S > 0`$ the function solves

```math
\bar r - c\,\bar q - S\, s(r - c\,q) = 0
```

numerically, with $`s`$ the sample standard deviation (`ddof=1`). The left side is concave in $`c`$, above 0 at $`c = 0`$ and
not above 0 where the mean is gone, so there is exactly one solution between them.

## Limits

- The number describes this sample. It does not say whether the returns before costs were luck: run
  [`audit()`](report.md) on all your tries first.
- One cost per unit traded is a simplification. Fixed fees per order, funding and borrowing costs, and prices that move
  against large orders are not in it.
- It is about the average return. An account that reinvests everything is back at its start at a slightly lower cost, 7.8
  instead of 8.2 basis points in the first example.
- The break-even cost is where nothing is left, not a cost that is fine to pay.
