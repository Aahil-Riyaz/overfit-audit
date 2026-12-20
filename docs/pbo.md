# Probability of backtest overfitting

Use `cscv(returns, n_blocks=8, purge=2)` to remove two observations on
each side of every transition between training and test blocks. Adjacent
blocks in the same half are kept together. Choose a gap that leaves at
least two rows per half in every split. The default `purge=0` keeps all
retained rows.

`cscv(returns, n_blocks=16, metric="sharpe")` estimates how often the trial
selected in sample ranks at or below the median out of sample. The return
matrix has periods in rows, ordered oldest first, and trials in columns.
Supply at least two trial columns. The result preserves DataFrame column
labels in `trial_names`.

See [conventions.md](conventions.md#probability-of-backtest-overfitting-pbo-boundary)
for a worked two-trial example of the `logit <= 0` boundary and how it differs
from counting only `logit < 0`.

## Splits and scores

With `T` periods and an even number of blocks `S = n_blocks`, the function
drops the oldest `T mod S` rows, then divides the remainder into `S` equal
contiguous blocks. When CSCV drops any rows, the Markdown report includes
the count alongside the PBO estimate. For example, with 250 periods and
eight blocks, CSCV drops the first two periods and uses the remaining 248.

Choose at least four blocks and supply at least one row
per block. Each of the `C(S, S/2)` combinations assigns half the blocks to
the in-sample set and uses the remaining blocks out of sample.

The default metric is the per-period Sharpe ratio, `mean(r) / sd(r)`, with
sample standard deviation (`ddof=1`). A custom metric takes a NumPy matrix of
the half-sample rows in chronological order and returns one finite, real
score per trial. Higher scores indicate better performance.

Each split selects the trial with the highest in-sample score. In-sample ties
go to the lowest column position. With `N` trials and out-of-sample rank
`rank` of the selected trial, where 1 is worst and tied scores receive their
average rank, the split contributes

```text
w = rank / (N + 1)
logit = ln(w / (1 - w))
PBO = number of splits with logit <= 0 / number of splits
```

With an odd `N` the selected trial can rank exactly at the median, where
`logit = 0`; such a split counts as overfit. The paper does not settle this
boundary and some implementations count only ranks strictly below the median,
which gives a lower PBO when `N` is odd and small. Scores are computed on the
joined half-sample rows, not averaged over blocks, as in Algorithm 2.3 of the
paper; for the Sharpe ratio the two are not the same.

The result includes the logits, number of blocks and splits, and number of
trimmed rows. `is_best` gives the zero-based winning columns, while `is_perf`
and `oos_perf` give their scores in each split. All split-level arrays use
lexicographic order of the in-sample block choices.

The degradation fit regresses `oos_perf` on `is_perf` with an intercept.
The slope is `sum((x - mean(x)) * (y - mean(y))) / sum((x - mean(x))^2)` and
the intercept is `mean(y) - slope * mean(x)`. When all in-sample scores are
equal the fit uses slope zero and intercept equal to the mean out-of-sample
score. `prob_oos_loss` is the fraction of selected trials with a strictly
negative out-of-sample score.

## Interpretation

- Include the trials that took part in selection. Changing the candidate set
  changes both the selected winners and their relative ranks.
- PBO measures relative performance. Use the out-of-sample scores or
  `prob_oos_loss` to examine absolute performance. For a custom metric,
  the loss probability is meaningful when zero separates loss from gain.
- A single trial is always at the rank midpoint. Since there is no selection
  to evaluate, `cscv` raises `ValueError` for a single column or 1-D input.
- More blocks increase the number of splits quickly and make each block
  shorter. A constant trial within any half-sample makes its Sharpe ratio
  undefined and raises a validation error.

## Plot the rank logits

From the repository root, after installing `overfit-audit`, install
Matplotlib for this example and run:

```bash
python -m pip install matplotlib
python examples/plots.py --output pbo-logits.png
```

The script uses the seeded synthetic returns from the quickstart. It writes
one PNG without opening a window. The dashed line marks logit zero, where
the selected trial ranks at the out-of-sample median. The title shows the
PBO returned by `cscv` and its split count, computed from the individual
logits rather than the histogram bins. For example, with logits
`[-1, 0, 1]`, two of the three count toward PBO, including the exact zero.

## Reference

Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
“The probability of backtest overfitting.” *Journal of Computational Finance*,
20(4), 39–69.
