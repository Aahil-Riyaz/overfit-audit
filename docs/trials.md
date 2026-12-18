# Trial Sharpe ratios, effective trial counts, and p-value adjustment

Supply a matrix with periods in chronological order down the rows and trial
returns across the columns. A one-dimensional array or Series represents one
trial. Each trial needs at least two finite observations and some variation.

`trial_sharpes(returns)` calculates the per-period Sharpe ratio for each trial.

```math
\widehat{SR}_k = \frac{\bar r_k}{s_k},
\qquad
s_k = \sqrt{\frac{\sum_{t=1}^T (r_{tk} - \bar r_k)^2}{T-1}}.
```

The result is a pandas Series. A DataFrame supplies the index through its column
labels. Other inputs use generated names such as `trial_0`. Supply excess
returns if you want Sharpe ratios relative to a risk-free rate or benchmark.

## Effective number of trials

`effective_n(returns, method="eigen", threshold=0.5)` estimates how many
independent trials are represented by the observed columns. It returns an
`EffectiveTrials` object with the effective count, observed count, method, and
cluster labels when applicable. Its `to_dict()` method produces a JSON-safe
dictionary. Both methods return 1 for a single trial.

With multiple trials and only two periods, every pair of varying columns
has correlation +1 or -1. Both methods issue a `UserWarning` and return
the computed count.

- With `method="eigen"`, compute the participation ratio of the eigenvalues
  $`\lambda_i`$ of the sample Pearson correlation matrix $`R`$.

  ```math
  N_{\mathrm{eff}} =
  \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2}
  = \frac{N^2}{\sum_{i,j} R_{ij}^2}.
  ```

  The result can be fractional. Identical trials yield 1.

  Sample correlations of independent series are not zero: $`R_{ij}^2`$ is
  about $`1/(T-1)`$ on average, which pulls the uncorrected count well below
  $`N`$ when $`N`$ is not much smaller than $`T`$. By default
  (`bias_correction=True`) each off-diagonal $`R_{ij}^2`$ is replaced by its
  adjusted R-squared $`((T-1)R_{ij}^2 - 1)/(T-2)`$, and the denominator is
  floored at $`N`$, so the count never exceeds $`N`$. Pass
  `bias_correction=False` for the plain participation ratio above.

- With `method="clusters"`, group trials by complete linkage using
  $`d_{ij} = \sqrt{(1-R_{ij})/2}`$. Cut the hierarchy at
  $`\sqrt{(1-\mathrm{threshold})/2}`$ so that every pair in each cluster has
  correlation at least `threshold`, which can range from -1 to 1. The
  effective count is the number of clusters. The one-based labels correspond to
  input column order and have no ranking meaning.

Without the correction, the participation ratio of a sample correlation
matrix is biased low unless the number of trials $`N`$ is much smaller than the
number of periods $`T`$. For independent trials it is about $`0.5N`$ at
$`T = N = 250`$ and $`0.2N`$ at $`T = 250`$, $`N = 1000`$; with the correction
both are within a few percent of $`N`$. The correction removes the average
bias, not the noise, and short histories still give noisy counts. A smaller
trial count makes the deflated Sharpe ratio (DSR) more optimistic, so use the
raw trial count by default for deflation and treat `effective_n` as a
secondary diagnostic.

The eigen method counts strong negative correlation as dependence because
correlations are squared. The cluster method uses signed correlations, so
oppositely moving trials can fall in different clusters. Short histories can
produce noisy correlations and make the estimates sensitive to the sample and,
for clusters, to the chosen threshold. Record every trial in the total search
size, including variants whose returns were discarded.

## Adjust a family of trial p-values

Use `benjamini_hochberg(p_values)` when you have already computed one valid
raw p-value per trial. Pass all p-values in the tested family, not just those
that passed an initial cutoff. The function takes a nonempty one-dimensional
vector of finite values in [0, 1]. It returns a NumPy array in the original
trial order.

For the sorted p-values $`p_{(1)} \leq \cdots \leq p_{(m)}`$, the adjusted
value at rank $`i`$ is:

```math
\widetilde p_{(i)} = \min\left(1, \min_{j\geq i} \frac{m}{j} p_{(j)}\right).
```

```python
from overfit_audit.trials import benjamini_hochberg

adjusted = benjamini_hochberg([0.50, 0.01, 0.04, 0.0, 0.04, 1.0])
print(adjusted)  # [0.6  0.03 0.06 0.   0.06 1.  ]
```

Comparing the adjusted p-values to a chosen threshold controls the false
discovery rate under independence or particular forms of positive dependence.
It does not control the family-wise error rate like [StepM](bootstrap.md)
and is not guaranteed under arbitrary dependence. It does not compute raw
p-values or change what `audit()` reports.

## References

- Bailey and Lopez de Prado (2012), *The Sharpe Ratio Efficient Frontier*,
  Journal of Risk 15(2), 3–44.
- Bailey and Lopez de Prado (2014), *The Deflated Sharpe Ratio: Correcting for
  Selection Bias, Backtest Overfitting, and Non-Normality*, Journal of
  Portfolio Management 40(5), 94–107.
- Bretherton et al. (1999), *The Effective Number of Spatial Degrees of Freedom
  of a Time-Varying Field*, Journal of Climate 12(7), 1990–2009.
- Mantegna (1999), *Hierarchical Structure in Financial Markets*, European
  Physical Journal B 11, 193–197.
- Benjamini and Hochberg (1995), [*Controlling the False Discovery Rate: A Practical
  and Powerful Approach to Multiple Testing*](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x),
  Journal of the Royal Statistical Society, Series B 57(1), 289–300.
- Benjamini and Yekutieli (2001), [*The Control of the False Discovery Rate in Multiple Testing
  under Dependency*](https://doi.org/10.1214/aos/1013699998), Annals of Statistics 29(4), 1165–1188.
