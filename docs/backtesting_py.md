# backtesting.py adapter (experimental)

> New since 0.6.0 and not in a release yet. Until then install it from GitHub:
> `pip install "git+https://github.com/javadzareei/overfit-audit"`

`overfit_audit.adapters.backtesting_py` audits a parameter search made with `Backtest.optimize()`.
[backtesting.py](https://github.com/kernc/backtesting.py) (AGPL-3.0) is not a dependency of `overfit-audit`, is never
imported by it, and no code of it is copied.

Tested with backtesting.py 0.6.6, with both optimisers (`grid` and `sambo`).

## Audit an `optimize()` run

Ask `optimize()` for its heatmap, which lists every combination it tried, and pass that on. The prices in this example
come with backtesting.py:

```python
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
from backtesting.test import GOOG, SMA

from overfit_audit import audit
from overfit_audit.adapters import backtesting_py


class SmaCross(Strategy):
    n1 = 10
    n2 = 20

    def init(self):
        self.fast = self.I(SMA, self.data.Close, self.n1)
        self.slow = self.I(SMA, self.data.Close, self.n2)

    def next(self):
        if crossover(self.fast, self.slow):
            self.position.close()
            self.buy()
        elif crossover(self.slow, self.fast):
            self.position.close()
            self.sell()


if __name__ == "__main__":
    bt = Backtest(GOOG, SmaCross, cash=10_000, commission=0.002, finalize_trades=True)
    stats, heatmap = bt.optimize(
        n1=range(5, 30, 5),
        n2=range(10, 70, 5),
        constraint=lambda p: p.n1 < p.n2,
        maximize="Sharpe Ratio",
        return_heatmap=True,
    )
    table = backtesting_py.returns_table(bt, heatmap)
    print(audit(table).explain(periods_per_year=252))
```

It starts like this:

```text
RESULT: this could be luck.
The best of 50 strategies without any skill would be expected to reach a Sharpe ratio of
about 0.0402 per row (0.64 a year). 'n1=10|n2=35' reached 0.0578 per row (0.92 a year):
above it, but not by enough for 2147 rows of data.

Check                                                Result      Usual bar     Met?
Better than the best of 50 lucky ones? (DSR)         0.79        0.95 or more  no
Winner ends in the lower half on other data (PBO)    27.0%       below 50%     yes
Beats the benchmark after counting every try? (SPA)  p = 0.0500  below 0.05    no
Variants that pass on their own (StepM)              0 of 50
```

The same audit from the command line: `table.to_csv("trials.csv")`, then `overfit-audit audit trials.csv`
([guide](command-line.md)).

## Why every combination runs again

`optimize()` keeps one number per combination. An audit needs to know how each combination did over time, so
`returns_table()` calls `bt.run()` once more for each of them and reads the equity curve. This takes about as long as
the search did on one processor. For a very large grid, search with `max_tries` instead of auditing only a part of what
you tried.

## Functions

### `returns_table(backtest, params, *, drop_flat=False) -> pandas.DataFrame`

- `params` is the heatmap, or a list such as `[{"n1": 5, "n2": 20}, {"n1": 10, "n2": 30}]`.
- One row per bar after the first, one column per combination, named like `n1=10|n2=35`. Use such a name for
  `audit(table, selected=...)` when you picked another combination than the one with the highest Sharpe ratio.
- Combinations that never traded have no Sharpe ratio, so they are refused by name. `drop_flat=True` leaves them
  out with a warning.
- A combination that lost the whole account is refused, because there are no percentage returns after that.

### `params_from_heatmap(heatmap) -> list[dict]`

The combinations in the heatmap, in the same order, if you want to look at them or change the list first.

## What to watch

- **Count every search.** The audit counts the columns of the table. If you ran `optimize()` several times with other
  ranges, rules or data, those tries count too: join the tables, or say how many there were with `n_trials` and
  `sr_variance` ([details](report.md)).
- **The Sharpe ratios differ from backtesting.py's.** It annualises compounded daily returns; `audit()` uses the plain
  mean and spread per bar. The order of the combinations can change a little.
- **Rows are bars.** With minute bars the table gets long and the Sharpe ratio is per minute. To audit days instead:
  `(1 + table).groupby(table.index.normalize()).prod() - 1`.
