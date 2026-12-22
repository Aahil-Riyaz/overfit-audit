# From equity curves to an audit

> New since 0.6.0 and not in a release yet. Until then install it from GitHub:
> `pip install "git+https://github.com/javadzareei/overfit-audit"`

Every backtesting tool can give you the account value over time. `returns_from_equity()` turns one such curve per
variant into the table of returns that `audit()` reads, and refuses curves that would give a wrong answer without
anybody noticing.

```python
from overfit_audit import audit
from overfit_audit.adapters import returns_from_equity

curves = {}
for window in (10, 20, 50, 100):          # every variant you tried, also the bad ones
    curves[f"window={window}"] = my_backtest(window)   # a pandas Series of account values

table = returns_from_equity(curves)
print(audit(table).explain(periods_per_year=252))
```

There are ready-made adapters for [backtesting.py](backtesting_py.md), [vectorbt](vectorbt.md) and
[Freqtrade](freqtrade.md). If your curves are in a CSV file, use the [command line](command-line.md) with
`--values equity`.

## `returns_from_equity(curves, *, align="exact", drop_flat=False) -> pandas.DataFrame`

- `curves` maps a name to a curve, or is a DataFrame with one column per variant. A curve is a pandas Series with its
  times, or a plain list. The oldest value comes first.
- The result holds simple returns, $`r_t = E_t / E_{t-1} - 1`$. The first value only serves as the start, so there is
  one row less.
- All curves have to cover the same times. `align="inner"` keeps only the times that all of them share and warns with the
  number of rows left out.
- A variant that never traded has no Sharpe ratio and is refused by name. `drop_flat=True` leaves it out with a warning.
- Gaps, repeated or unordered times, and values of zero or less are refused. Nothing is filled in. For a running profit
  that starts at 0, add the starting capital to every value first.
