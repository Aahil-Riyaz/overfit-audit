# Lookahead and warm-up checks

Three checks take a signal function, and [one](#late-positions) takes only the positions of a finished backtest.

A signal function `fn(data)` takes a pandas DataFrame ordered from oldest to
newest and returns a Series or DataFrame with the same index. The output at
row `i` represents the information available after that row. A DataFrame
signal returns the same columns in the same order on each run.

## Truncation

`check_truncation(fn, data, cuts=None, n_cuts=40, seed=0, rtol=1e-9, atol=1e-12)`
computes the full signal `F = fn(data)`. For each cut `c`, it compares
`F.iloc[:c]` with `fn(data.iloc[:c])`. For example, `close.shift(-1)` produces
a missing value at row `c - 1` on the shortened run, where the full run has
access to row `c`.

## Future perturbation

`check_future_perturbation(fn, data, cuts=None, n_cuts=20, seed=0, rtol=1e-9, atol=1e-12)`
compares the full signal before each cut with a run on the same historical
prefix and an altered suffix. It permutes rows `c:` together and places them
on the original suffix index. It draws one uniform factor in `[0.5, 1.5]` for
each suffix row and multiplies every numeric value in that row by it, so
relations within a row, such as `low <= open, close <= high`, still hold after
the change. Boolean and other nonnumeric columns are permuted with the rows.
Numeric columns keep their dtype: integer columns are rounded to the nearest
integer and clipped to their dtype's range, so small integers such as 0 or 1
can keep their value. The check stores integers outside float64's exact integer
range alongside scaled values in object columns to preserve the historical
values; a dtype-sensitive signal function can detect that change.

Both checks accept explicit integer cuts in `[1, len(data) - 1]`. If `cuts` is
omitted, they sample up to `n_cuts` distinct positions using `seed`. Supply an
integer seed for reproducibility or a NumPy generator to share its random
stream.

## Warm-up

Omit `starts` to sample up to `n_starts` distinct positions (default 20) with
a reproducible `seed` (default 0). For example, `check_warmup(fn, data, n_starts=8, seed=42)`.
Explicit positions take precedence and duplicates are compared only once.

`check_warmup(fn, data, starts, last=1, rtol=1e-6, atol=1e-12)` compares the
final `last` rows of `fn(data.iloc[s:])` with the same rows of the full run
for each start position `s` in `starts`. Each start must leave at least `last`
rows available. A recursive signal such as an exponential moving average
initialized on its first available row can require substantial history.
For smoothing weight `alpha`, a difference in the initial EMA state
decays by a factor of `(1 - alpha)^m` after `m` further observations.

## Late positions

> New since 0.6.0 and not in a release yet. Until then install it from GitHub:
> `pip install "git+https://github.com/javadzareei/overfit-audit"`

The checks above need the signal function. `delay_scan()` needs only the positions, so it works with the output of any
backtester. It repeats the backtest with every position taken 0, 1, 2 and 3 bars late. A strategy that uses a price before
it could know it looks good on time and has nothing left one bar later:

```python
import numpy as np
import pandas as pd

from overfit_audit.lookahead import delay_scan

# A price that nobody can predict.
rng = np.random.default_rng(3)
close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 1500)))
returns = close.pct_change().fillna(0.0)
signal = (close > close.rolling(10).mean()).astype(float)

wrong = delay_scan(signal, returns)                           # holds the bar whose close it has just used
right = delay_scan(signal.shift(1, fill_value=0.0), returns)  # holds the next bar
for scan in (wrong, right):
    print([round(sharpe * 252**0.5, 2) for sharpe in scan.sharpe], "sharp drop:", scan.sharp_drop)
# [5.53, 0.54, 0.48, 0.29] sharp drop: True
# [0.54, 0.48, 0.29, 0.26] sharp drop: False
```

`delay_scan(positions, returns, max_delay=3, *, max_drop=0.5, alpha=0.05)`

- `positions`: the share of the account held **during** each period, negative when short. It is what your backtest
  multiplies with the returns, usually `signal.shift(1)`. If you pass the signal of a correct backtest without the shift,
  the scan reports the leak that your backtest does not have.
- `returns`: the returns of the instrument in the same periods, not those of the strategy. For several instruments pass
  two tables with the same columns.
- One row per period, the oldest first. An index that runs from new to old, repeated labels and long tables with dates and
  instruments in the index are refused. Text dates such as `03/01/2024` do not show their order, so check that yourself.
- Missing positions are refused, because they can mean "nothing held" or "unchanged". Write 0 or repeat the last position,
  and do not drop rows: a delay counts rows.
- Costs are not in it. The positions are the same at every delay, so the turnover is too.

`sharpe` and `mean_return` hold one value per delay, all over the same periods. `drop` is the largest loss of Sharpe ratio
from one delay to the next, as a share of the best one in the scan, `drop_delay` is the delay at which it shows, and
`sharp_drop` says whether it is at least `max_drop` and too large for chance. A few trades in a long sample count as a few
trades: with three days in the market hardly any drop is too large for chance.

**A sharp drop is a question, not a proof.** Either the positions use a price from the bar in which they trade, or the edge
is real and lasts for one bar. Then it needs an execution that fast, and the later delays show what a slower one is worth.
Look at how the positions are computed, and run `check_truncation` on the signal function.

**No sharp drop is not a proof either.** In the market of the example, a rule that is long while the centred 5-bar average
is above the 20-bar average, and short otherwise, looks two bars ahead. Its Sharpe ratios are 3.13, 1.90, 0.86 and -0.03,
and no single step is large enough. Look at the numbers: a Sharpe ratio that is very high on time and near 0 after a few
bars deserves the same questions.

How often the flag comes up, from 2,000 simulated strategies in each cell (daily, zero costs):

| Strategy | 250 days | 1,000 days | 2,500 days |
| --- | --- | --- | --- |
| No edge: average crossover, one-day reversal or random positions | 0 to 3 % | 1 to 3 % | 2 to 3 % |
| No edge: 3, 8, 20 or 50 trades of one day | 0 to 4 % | 0 to 3 % | 0 to 4 % |
| Real trend followed by an average crossover, Sharpe ratio 1.2 a year | 2 % | 2 % | 0 % |
| Real one-day reversal, Sharpe ratio 1.9 a year | 12 % | 53 % | 94 % |
| Average crossover that uses the close of its own bar, Sharpe ratio 1.0 a year | 25 % | 90 % | 99 % |

A drop of half the Sharpe ratio alone, without the p-value, would come up in 22 to 82 % of the strategies without an edge.

## Reading the report

This section is about the three checks of a signal function. For finite numeric values, a comparison passes when
`abs(other - full) <= atol + rtol * abs(full)`. Two missing values match.
Other signal values are compared for equality.

`LookaheadReport.ok` is true when all checked signal values match.
`n_compared` counts individual signal values across all checked positions
and columns, including missing values. `failures` preserves the first 100
mismatches with their check, cut or start, row label, column, and both values.
Call `raise_if_failed()` to raise an assertion with the first mismatch, or
`to_dict()` to serialize the report with JSON-safe labels and values.

```python
import pandas as pd

from overfit_audit.lookahead import check_truncation

data = pd.DataFrame({"close": [8.0, 9.0, 8.5, 10.0, 9.5]})


def signal(frame):
    return frame["close"].rolling(3).mean()


check_truncation(signal, data).raise_if_failed()
```

Use a deterministic signal function and include all of its fitting and
normalization in the callable. Any preprocessing done before calling the
auditor escapes the comparison. The checks cover the supplied data and
sampled cuts or starts. Warm-up differences can occur in a causal signal and
indicate how much history it needs for stable outputs.

## References

- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*,
  chapter 7. Wiley.
- Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in
  machine-learning-based science. *Patterns* 4(9), 100804.
- Hunter, J. S. (1986). The exponentially weighted moving average. *Journal of
  Quality Technology* 18(4), 203–210.
