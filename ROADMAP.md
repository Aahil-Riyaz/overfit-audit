# overfit-audit roadmap

Version `0.6.0` (the current release) covers the deflated Sharpe ratio and related Sharpe statistics, effective trial counts,
probability of backtest overfitting (CSCV), White's Reality Check, Hansen's SPA, Romano-Wolf StepM,
purged walk-forward and combinatorial purged cross-validation, look-ahead checks, null models and a
same-shape random-trade null, a one-call `audit()` report, a command line for CSV files, an experimental Freqtrade reader and a
Claude Code plugin.

<!-- status:start -->
## Current status

Last reviewed: 2026-12-17. This section lists the open issues and pull requests on that date, so you can see what is known, what is being worked on and where help is welcome. The issue tracker is always more current: [open issues](https://github.com/javadzareei/overfit-audit/issues), [good first issues](https://github.com/javadzareei/overfit-audit/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22), [help wanted](https://github.com/javadzareei/overfit-audit/issues?q=is%3Aopen+is%3Aissue+label%3A%22help+wanted%22).

### In progress

Pull requests under review or being revised:

- [#57](https://github.com/javadzareei/overfit-audit/pull/57) Report unknown daily return time zones as ValueError
- [#58](https://github.com/javadzareei/overfit-audit/pull/58) Document StepM critical value order
- [#60](https://github.com/javadzareei/overfit-audit/pull/60) Draw only the requested number of rows in block_bootstrap
- [#68](https://github.com/javadzareei/overfit-audit/pull/68) Cap cscv n_blocks at 16 so the split count cannot exhaust memory
- [#72](https://github.com/javadzareei/overfit-audit/pull/72) Refuse subset sr_variance in audit() for larger searches
- [#79](https://github.com/javadzareei/overfit-audit/pull/79) Correct effective_n bias, align the benchmark by index, purge by label end (draft)
- [#84](https://github.com/javadzareei/overfit-audit/pull/84) Reject WalkForward purges that empty the training window

### Known problems

Confirmed bugs. A fix is welcome for any of them; comment on the issue first so two people do not do the same work.

- [#15](https://github.com/javadzareei/overfit-audit/issues/15) Sharpe helpers accept too few or near-constant observations
- [#50](https://github.com/javadzareei/overfit-audit/issues/50) Freqtrade daily_returns: an unknown tz raises ZoneInfoNotFoundError, not the documented ValueError (good first issue) - pull request #57 open
- [#66](https://github.com/javadzareei/overfit-audit/issues/66) Do not estimate DSR variance from a subset while using a larger n_trials (help wanted) - pull request #72 open

### Good first issues

Small, self-contained tasks with acceptance criteria, suitable for a first contribution.

- [#7](https://github.com/javadzareei/overfit-audit/issues/7) Document how results compare with other implementations (documentation)
- [#19](https://github.com/javadzareei/overfit-audit/issues/19) Warn when n_boot is small
- [#33](https://github.com/javadzareei/overfit-audit/issues/33) random_trade_null: warn when few start positions remain near the end of the series
- [#35](https://github.com/javadzareei/overfit-audit/issues/35) CONTRIBUTING and CI: add mypy and ruff format --check (documentation)
- [#36](https://github.com/javadzareei/overfit-audit/issues/36) DSR report note: say that sr_variance comes only from the columns passed in (documentation)
- [#37](https://github.com/javadzareei/overfit-audit/issues/37) Document that the Politis-White block length is often about 1 on plain returns (documentation)
- [#48](https://github.com/javadzareei/overfit-audit/issues/48) Link the related tools from every README (documentation)
- [#51](https://github.com/javadzareei/overfit-audit/issues/51) block_bootstrap draws a longer index vector than it needs - pull request #60 open
- [#52](https://github.com/javadzareei/overfit-audit/issues/52) Document the order of StepMResult.critical_values (documentation) - pull request #58 open
- [#67](https://github.com/javadzareei/overfit-audit/issues/67) Cap cscv n_blocks so the split count cannot exhaust memory (help wanted) - pull request #68 open
- [#78](https://github.com/javadzareei/overfit-audit/issues/78) Move CI off GitHub Actions that target the deprecated Node.js 20 (help wanted)

### Help wanted

Larger tasks where outside help is especially welcome.

- [#3](https://github.com/javadzareei/overfit-audit/issues/3) Lower the memory use of `stationary_bootstrap_indices`
- [#5](https://github.com/javadzareei/overfit-audit/issues/5) Read-only adapter for backtesting.py or vectorbt results
- [#10](https://github.com/javadzareei/overfit-audit/issues/10) Try the offline Freqtrade demo and report friction
- [#34](https://github.com/javadzareei/overfit-audit/issues/34) cscv: optional purge or embargo between in-sample and out-of-sample blocks
- [#39](https://github.com/javadzareei/overfit-audit/issues/39) Command-line interface with --json output and a --strict exit code
- [#40](https://github.com/javadzareei/overfit-audit/issues/40) Autocorrelation-adjusted PSR, DSR and MinTRL
- [#41](https://github.com/javadzareei/overfit-audit/issues/41) Hansen's model confidence set
- [#43](https://github.com/javadzareei/overfit-audit/issues/43) Harvey-Liu-Zhu haircut Sharpe ratio
- [#44](https://github.com/javadzareei/overfit-audit/issues/44) Break-even transaction cost
- [#45](https://github.com/javadzareei/overfit-audit/issues/45) Profit concentration measure
- [#46](https://github.com/javadzareei/overfit-audit/issues/46) Hosted documentation with rendered math (documentation)
- [#47](https://github.com/javadzareei/overfit-audit/issues/47) End-to-end cookbook: rawseal, vintagelog, reprojob and overfit-audit together (documentation)

### Other planned improvements

Accepted ideas and maintenance work that is not scheduled yet.

- [#14](https://github.com/javadzareei/overfit-audit/issues/14) check_warmup has no seed or count, and accepts duplicate start positions
- [#20](https://github.com/javadzareei/overfit-audit/issues/20) WalkForward: no embargo, and purge ≥ train_size gives empty training folds - pull request #84 open
- [#21](https://github.com/javadzareei/overfit-audit/issues/21) Freqtrade docs and offline demo are too small or inconsistent (documentation)
- [#23](https://github.com/javadzareei/overfit-audit/issues/23) effective_n treats a strategy and its mirror image as one trial
- [#38](https://github.com/javadzareei/overfit-audit/issues/38) Freqtrade fixtures come from a develop build, and load_hyperopt does not check the format version

<!-- status:end -->

## Possible future work

- Lower peak memory in the stationary bootstrap for long histories.
- Read-only adapters for other backtesting tools' saved results.
- More worked examples and plots in the documentation.
- A documentation page on the conventions behind each statistic and how they differ between
  implementations.

Nothing here is promised for a date. Open an issue to discuss a new module or API change before
implementing it (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Good first issues

### Lower the memory use of `stationary_bootstrap_indices`

`stationary_bootstrap_indices` builds three `n_boot x n_obs` arrays at once (about 1.2 GB for
`n_obs = 5000`, `n_boot = 10000`). Draw the indices in batches so peak memory stays near the batch size,
and say in the pull request whether results for a given seed stay identical.

### Add an example that audits a Freqtrade hyperopt run end to end

Add a runnable, offline example with tiny synthetic Freqtrade output files that builds the trial return
table and prints `audit(...).to_markdown()`. Link it from `docs/freqtrade.md`.

### Read-only adapter for backtesting.py or vectorbt results

Turn saved optimisation results into the `T x N` return table `audit()` expects, without adding either
library as a runtime dependency.

### Add a plotting example for PBO

An example script (matplotlib, not a package dependency) that draws the rank-logit histogram and the
in-sample against out-of-sample scatter from `pbo(...)`, with the images added to `docs/pbo.md`.

### Document how results compare with other implementations

A `docs/conventions.md` page listing the conventions used for each statistic, with formulas and
references.
