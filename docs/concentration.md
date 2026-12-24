# Profit concentration

> Newer than release 0.7.0. Until the next release, install it with
> `pip install git+https://github.com/javadzareei/overfit-audit`.

How many of its best periods can a strategy lose before the profit is gone? A backtest that earns everything in five
days can have a good Sharpe ratio, but the result depends on being in the market on exactly those days.
`profit_concentration()` counts them, and puts the number that you would expect from normally distributed returns next to
it. [`audit()`](report.md) does the same for the selected trial.

```python
import numpy as np
from overfit_audit.concentration import profit_concentration

# Made-up daily returns without any skill, and six very good days.
returns = np.random.default_rng(4).normal(0.0, 0.008, 1000)
returns[[90, 210, 340, 520, 700, 880]] = [0.11, 0.08, 0.12, 0.07, 0.10, 0.09]

result = profit_concentration(returns)
print(f"Sharpe ratio: {returns.mean() / returns.std(ddof=1) * 252**0.5:.2f} a year")
print(f"The whole profit: the best {result.periods_to_zero} of {result.n_obs} days")
print(f"The same for normal returns: the best {result.normal_periods_to_zero}")
print(f"Sum of the returns: {result.total:.2f}, without the best {result.n_best}: {result.total_without_best:.2f}")
# Sharpe ratio: 0.71 a year
# The whole profit: the best 5 of 1000 days
# The same for normal returns: the best 19
# Sum of the returns: 0.50, without the best 10: -0.16
```

## `profit_concentration(returns, *, n_best=None)`

- `returns`: per-period returns, or one return per trade as a fraction of the account value. At least three.
- `n_best`: how many of the best periods to take out for `best_share` and `total_without_best`. The default is 1 % of
  the periods, rounded up.

| Field | Meaning |
|---|---|
| `n_obs`, `total` | Number of returns and their sum |
| `n_active` | How many of the returns are not 0. The others count as periods without a position |
| `n_best`, `total_without_best` | How many of the best returns were taken out, and the sum of the others |
| `best_share` | The part of `total` that the best `n_best` hold. Above 1, the other periods lost money together |
| `periods_to_zero` | The smallest number of best periods without which nothing is left of the profit |
| `normal_best_share`, `normal_periods_to_zero` | The same two numbers when the active returns are normally distributed, with the same mean and standard deviation |

The last three rows are `None` when the returns do not add up to a profit.

By hand: 1 %, 4 %, -2 %, 3 % and -1 % add up to 5 %. The best period holds 4 of these 5, so `best_share` is 0.8 with
`n_best=1`. Without the best 1 % is left, and without the best two -2 %, so `periods_to_zero` is 2.

## How to read it

The best days always hold a large part of a profit, also when nothing is wrong, so compare `periods_to_zero` with
`normal_periods_to_zero` and not with the number of periods. How far below is normal? The table shows simulated returns
with a Sharpe ratio of exactly 1 a year (252 days), 1000 series for each cell: the median, and the range that holds 95 %
of them.

| Days | `normal_periods_to_zero` | Normal returns | Student t, 5 degrees of freedom | Student t, 3 degrees of freedom |
|---|---|---|---|---|
| 250 | 7 | 7 (6 to 8) | 6 (4 to 8) | 5 (3 to 8) |
| 1000 | 27 | 27 (25 to 29) | 22 (19 to 26) | 20 (14 to 26) |
| 2500 | 67 | 67 (64 to 70) | 55 (49 to 61) | 47 (39 to 63) |

Daily returns of most markets have fat tails like the two columns on the right, so a number somewhat below the comparison
is nothing special. A number far below it, such as 5 instead of 19 in the example, is a reason to look at those periods
one by one: is the price right, could the order have been filled, and would the strategy have been in the market without
a rule that was found afterwards?

A strategy that is often out of the market makes its profit on fewer days, also when nothing is wrong. The comparison
therefore leaves out every period with a return of exactly 0. With normal returns on 100 of 1000 days and the same Sharpe
ratio of 1 a year, both numbers are 11 and not 27. If your backtest books interest on days without a position, or you
took a risk-free rate off every day, those days are not 0: pass the returns without either.

## Limits

- It describes the returns and is not a test. It has no p-value and does not correct for a search.
- A small number is not an error by itself. Trend following and buying options earn their money in few periods by design.
- The profit is the sum of the returns, as in the mean and the Sharpe ratio, and not the growth of an account that
  reinvests everything.
- It takes out only the best periods. Without the worst ones, any result looks better.
- It counts periods and not events: a move that takes a week is five daily returns.

The comparison uses no random numbers. It takes the normal scores of Blom (1958), $\Phi^{-1}((i - 3/8)/(n + 1/4))$ for
$i = 1, \dots, n$, with $n$ the number of returns other than 0, scaled to the mean and standard deviation of those.
Lopez de Prado (2018, chapter 14) measures the concentration of returns with a Herfindahl index instead.

## References

- Blom, G. (1958). *Statistical Estimates and Transformed Beta-Variables*. Wiley.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*, chapter 14. Wiley.
