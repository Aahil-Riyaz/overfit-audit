# Sharpe ratio inference (PSR, DSR, MinTRL)

`overfit_audit.sharpe` estimates how likely a strategy's observed Sharpe ratio
exceeds a fixed benchmark (Probabilistic Sharpe Ratio) or exceeds the best
result expected from `N` no-skill trials (Deflated Sharpe Ratio), accounting
for non-normal skewness and kurtosis. It also tests whether two strategies have
[the same Sharpe ratio](#comparing-two-strategies).

All Sharpe ratios in this module are **per period** (never annualised
internally). Kurtosis is **Pearson** (non-excess) kurtosis, equal to 3 for a
normal distribution.

## Formulas

For $`T`$ per-period returns $`r_1, \dots, r_T`$ with sample mean $`\bar r`$, sample
standard deviation $`s`$ (`ddof=1`), skewness $`\hat\gamma_3`$, and Pearson
kurtosis $`\hat\gamma_4`$:

- **Per-period Sharpe ratio** (`sharpe_ratio`):
  Both `sharpe_ratio` and `moments` require at least three observations.
  A sample standard deviation at or below `1e-12 * abs(mean)` is treated
  as zero. The same tolerance applies to CSCV Sharpe scores.

  ```math
  \widehat{\mathrm{SR}} = \frac{\bar r}{s}.
  ```

- **Asymptotic standard error** (`sharpe_std_error`, Mertens 2002):

  ```math
  \widehat{\sigma}(\widehat{\mathrm{SR}}) =
  \sqrt{\frac{1 - \hat\gamma_3 \widehat{\mathrm{SR}} + \frac{\hat\gamma_4 - 1}{4}\widehat{\mathrm{SR}}^2}{T - 1}}.
  ```

- **Probabilistic Sharpe ratio** (`psr_from_stats`, `probabilistic_sharpe_ratio`):

  ```math
  \mathrm{PSR}(\mathrm{SR}^*) =
  \Phi\left(\frac{\widehat{\mathrm{SR}} - \mathrm{SR}^*}{\widehat{\sigma}(\widehat{\mathrm{SR}})}\right),
  ```

  where $`\Phi`$ is the standard normal CDF.

- **Minimum track record length** (`min_track_record_length`): smallest $`T`$ for
  which $`\mathrm{PSR}(\mathrm{SR}^*) \ge 1 - \alpha`$ ($`0 < \alpha < 0.5`$):

  ```math
  \mathrm{MinTRL} =
  1 + \left(1 - \hat\gamma_3 \widehat{\mathrm{SR}} + \frac{\hat\gamma_4 - 1}{4}\widehat{\mathrm{SR}}^2\right)
  \left(\frac{z_{1-\alpha}}{\widehat{\mathrm{SR}} - \mathrm{SR}^*}\right)^2.
  ```

  Returns `inf` when $`\widehat{\mathrm{SR}} \le \mathrm{SR}^*`$.

- **Expected maximum Sharpe under no skill** (`expected_max_standard_normal`,
  `expected_max_sharpe`):

  ```math
  \mathrm{SR}_0 = \mu_{\mathrm{SR}} + \sqrt{V(\widehat{\mathrm{SR}})}\, E[\max_{1 \le k \le N} Z_k],
  \qquad Z_k \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1).
  ```

  `method="exact"` (default) computes $`E[\max Z_k]`$ by numerical integration
  and is exact for any real $`N \ge 1`$. `method="approx"` uses the
  Euler-Mascheroni closed-form approximation from Bailey and Lopez de Prado
  (2014):

  ```math
  E[\max_{1 \le k \le N} Z_k] \approx (1 - \gamma)\,\Phi^{-1}(1 - 1/N) + \gamma\,\Phi^{-1}(1 - 1/(Ne)).
  ```

- **Deflated Sharpe ratio** (`dsr_from_stats`, `deflated_sharpe_ratio`):

  ```math
  \mathrm{DSR} = \mathrm{PSR}(\mathrm{SR}_0).
  ```

  When you pass `trial_sharpes` to `deflated_sharpe_ratio`, the function
  estimates the variance across those Sharpe ratios with `ddof=1`. If you
  pass `sr_variance` instead, it uses your estimate directly.

- **Unit conversion**: `annualise(sr, periods_per_year)` multiplies by
  $`\sqrt{\text{periods per year}}`$; `deannualise(sr, periods_per_year)`
  divides by $`\sqrt{\text{periods per year}}`$.

## Comparing two strategies

`sharpe_difference(returns, benchmark)` tests whether two return series over the
same periods have the same per-period Sharpe ratio. The two samples usually move
together, so comparing two separate standard errors would be wrong.

```python
import numpy as np
from overfit_audit.sharpe import sharpe_difference

rng = np.random.default_rng(0)
market = rng.normal(0.0004, 0.01, 750)
strategy = 0.6 * market + rng.normal(0.0003, 0.006, 750)
result = sharpe_difference(strategy, market)
print(f"gap {result.difference:.3f}, standard error {result.std_error:.3f}, p = {result.p_value:.2f}")
# gap 0.034, standard error 0.029, p = 0.24
```

**Use it for one comparison that you named before you saw the results**, for
example a finished strategy against the index it should replace. If you picked the
strategy because it looked best, the p-value is too small. For the best of many
variants, pass all of them to Hansen's SPA test
([`bootstrap.spa`](bootstrap.md)) with the same benchmark. SPA compares mean
returns, not Sharpe ratios, so a variant can also pass it by taking more risk.

With standardised returns $`z_t = (r_t - \bar r) / s`$, each period contributes
$`u_t = z_t - \widehat{\mathrm{SR}}\,(z_t^2 - 1)/2`$ to the estimation error of a
Sharpe ratio. The standard error of the gap comes from the difference
$`d_t = u_{1,t} - u_{2,t}`$:

- `method="hac"` (default) is the delta method of Ledoit and Wolf (2008) with
  Newey-West weights. It allows for skewness, fat tails, changing volatility and
  autocorrelation:

  ```math
  \widehat{\sigma}^2 = \frac{1}{T - 4}\left[\hat c_0 + 2 \sum_{k=1}^{L} \left(1 - \frac{k}{L + 1}\right) \hat c_k\right],
  \qquad \hat c_k = \frac{1}{T}\sum_{t=k+1}^{T} d_t\, d_{t-k}.
  ```

  $`L`$ is `hac_lags`, by default $`\lfloor 4 (T/100)^{2/9} \rfloor`$. With
  `hac_lags=0` it allows for non-normal returns but not for autocorrelation.
- `method="memmel"` is the Jobson-Korkie test with the correction of Memmel (2003).
  It assumes normal returns that are independent over time:

  ```math
  \widehat{\sigma}^2 = \frac{1}{T - 1}\left[2 - 2\hat\rho + \frac{1}{2}\left(\widehat{\mathrm{SR}}_1^2 + \widehat{\mathrm{SR}}_2^2 - 2\,\widehat{\mathrm{SR}}_1 \widehat{\mathrm{SR}}_2\, \hat\rho^2\right)\right].
  ```

  The paper divides by $`T`$; this module divides by $`T - 1`$, as in its other
  standard errors.

Both use the normal distribution for a two-sided p-value, which is right for long
samples only. This is how often they call two **equal** Sharpe ratios different at
the 5 % level (20,000 simulated pairs per cell, correlation 0.5, true Sharpe ratio
0.1 per period):

| Returns | Method | T = 30 | T = 60 | T = 120 | T = 250 | T = 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| Independent, normal | `hac` | 7.3 % | 6.1 % | 5.7 % | 5.3 % | 4.9 % |
| | `memmel` | 5.5 % | 5.2 % | 5.2 % | 4.9 % | 4.8 % |
| Independent, fat tails (Student t, 5 df) | `hac` | 8.2 % | 6.9 % | 6.0 % | 5.7 % | 5.1 % |
| | `memmel` | 5.6 % | 5.3 % | 5.1 % | 5.1 % | 5.0 % |
| Autocorrelation 0.2 | `hac` | 9.7 % | 7.5 % | 6.8 % | 6.8 % | 5.8 % |
| | `memmel` | 11.5 % | 10.7 % | 10.8 % | 11.3 % | 10.8 % |
| Autocorrelation 0.5 | `hac` | 15.5 % | 13.0 % | 10.7 % | 9.9 % | 7.5 % |
| | `memmel` | 26.4 % | 26.0 % | 26.2 % | 26.3 % | 25.0 % |

So treat a p-value just below 0.05 as weak evidence when the history is short or
the returns are autocorrelated, for example those of positions held over several
periods.

A series compared with a multiple of itself has a gap of 0 and a p-value of 1. A
series compared with itself minus a fixed cost has a gap that is certain, so the
p-value is close to 0 however small the cost is.

## Pitfalls

- **Mixing annualised and per-period Sharpe ratios**: passing an annualised
  Sharpe with daily `n_obs` inflates PSR and DSR dramatically. Convert with
  `deannualise` before calling `*_from_stats`.
- **Excess vs. Pearson kurtosis**: passing excess kurtosis (0 for normal)
  instead of Pearson kurtosis (3 for normal) understates the variance term and
  can trigger an inconsistent-moments `ValueError`.
- **Undercounting `n_trials`**: count every strategy or parameter set tried,
  including variants discarded early. If `audit()` receives fewer return columns than
  `n_trials`, supply `sr_variance` computed from the per-period Sharpe ratios across
  the full search. The audit will not infer it from a selected subset.
- **Serial correlation**: the Mertens variance term assumes IID period returns;
  for strongly autocorrelated returns, pair DSR with the stationary-bootstrap
  tests in `overfit_audit.bootstrap`.
- **Other PSR/DSR variants**: these functions follow the 2012 and 2014 papers
  (variance term at the observed Sharpe ratio, divided by $`T - 1`$, IID). Later
  variants evaluate the variance term at the benchmark, divide by $`T`$, adjust for
  autocorrelation and scale the DSR standard error by the standard deviation of
  the maximum of $`N`$ standard normals, so their DSR can differ by 0.1 or more.

## References

- Bailey, D. H. and Lopez de Prado, M. (2012). *The Sharpe ratio efficient
  frontier*. Journal of Risk 15(2), 3–44.
- Bailey, D. H. and Lopez de Prado, M. (2014). *The deflated Sharpe ratio:
  correcting for selection bias, backtest overfitting and non-normality*.
  Journal of Portfolio Management 40(5), 94–107.
- Mertens, E. (2002). *Comments on variance of the IID estimator in Lo (2002)*.
  Working paper.
- Lo, A. W. (2002). *The statistics of Sharpe ratios*. Financial Analysts
  Journal 58(4), 36–52.
- Jobson, J. D. and Korkie, B. M. (1981). *Performance hypothesis testing with
  the Sharpe and Treynor measures*. Journal of Finance 36(4), 889–908.
- Memmel, C. (2003). *Performance hypothesis testing with the Sharpe ratio*.
  Finance Letters 1(1), 21–23.
- Ledoit, O. and Wolf, M. (2008). *Robust performance hypothesis testing with
  the Sharpe ratio*. Journal of Empirical Finance 15(5), 850–859.
- Newey, W. K. and West, K. D. (1987). *A simple, positive semi-definite,
  heteroskedasticity and autocorrelation consistent covariance matrix*.
  Econometrica 55(3), 703–708.
