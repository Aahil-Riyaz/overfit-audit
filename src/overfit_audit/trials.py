"""Per-trial Sharpe ratios, effective trial counts, and p-value adjustments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from typing import Literal
from warnings import warn

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from overfit_audit._validation import as_p_values_1d, as_returns_2d

__all__ = ["EffectiveTrials", "benjamini_hochberg", "effective_n", "trial_sharpes"]


@dataclass(frozen=True)
class EffectiveTrials:
    """Effective and observed trial counts from a return matrix.

    Attributes
    ----------
    n_eff : float
        Effective number of independent trials.
    n_trials : int
        Number of columns in the return matrix.
    method : str
        Estimator used to obtain the effective count.
    labels : list of int or None
        One-based cluster labels in original column order for the cluster
        estimator.
    """

    n_eff: float
    n_trials: int
    method: str
    labels: list[int] | None

    def to_dict(self) -> dict[str, float | int | str | list[int] | None]:
        """Return a JSON-safe copy of the result.

        Returns
        -------
        dict
            The effective count, trial count, method, and cluster labels.
        """
        return asdict(self)


def _scaled_returns(returns: ArrayLike | pd.Series | pd.DataFrame) -> NDArray[np.float64]:
    values = as_returns_2d(returns)
    if np.any(np.all(values == values[0], axis=0)):
        raise ValueError("returns contain a constant trial column; supply varying trial returns")
    # Rescale by powers of two to avoid extreme variances and preserve nearby values.
    _, exponents = np.frexp(np.max(np.abs(values), axis=0))
    return np.ldexp(values, -exponents)


def trial_sharpes(returns: ArrayLike | pd.Series | pd.DataFrame) -> pd.Series:
    """Compute each trial's per-period mean divided by its sample standard deviation.

    Parameters
    ----------
    returns : array-like or pandas DataFrame
        Returns in chronological order, with one column per trial. A
        one-dimensional input represents one trial.

    Returns
    -------
    pandas Series
        Per-period Sharpe ratios indexed by the original DataFrame column
        labels or by generated names such as ``trial_0``.

    Notes
    -----
    Divide each column mean by its standard deviation with ``ddof=1``.

    References
    ----------
    Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe ratio efficient
    frontier. Journal of Risk 15(2), 3-44.
    """
    values = _scaled_returns(returns)
    names = (
        returns.columns
        if isinstance(returns, pd.DataFrame)
        else [f"trial_{i}" for i in range(values.shape[1])]
    )
    standard_deviations = (values - values[0]).std(axis=0, ddof=1)
    return pd.Series(values.mean(axis=0) / standard_deviations, index=names)


def effective_n(
    returns: ArrayLike | pd.Series | pd.DataFrame,
    method: Literal["eigen", "clusters"] = "eigen",
    threshold: float = 0.5,
    bias_correction: bool = True,
    signed: bool = False,
) -> EffectiveTrials:
    """Estimate the effective number of trials from return correlations.

    Parameters
    ----------
    returns : array-like or pandas DataFrame
        Returns in chronological order, with one column per trial. A
        one-dimensional input represents one trial.
    method : {"eigen", "clusters"}, default "eigen"
        The eigenvalue participation ratio, or the complete-linkage cluster
        count.
    threshold : float, default 0.5
        Minimum within-cluster correlation in [-1, 1]. Used by "clusters".
    bias_correction : bool, default True
        Remove the small-sample noise from the squared correlations before
        computing the participation ratio. Used by "eigen". Set to False for
        the uncorrected estimate of earlier versions.
    signed : bool, default False
        Count only positive correlation as redundancy, so that a strategy and
        its mirror image are two trials instead of one. Used by "eigen";
        "clusters" always works this way.

    Returns
    -------
    EffectiveTrials
        The effective count in [1, N], where N is the number of trial columns.

    Warns
    -----
    UserWarning
        If multiple trials have only two periods, every pair has perfect
        positive or negative correlation.

    Notes
    -----
    For eigenvalues lambda of the trial correlation matrix, the participation
    ratio is ``sum(lambda)**2 / sum(lambda**2)``. The cluster method uses
    pairwise distance ``sqrt((1 - rho) / 2)`` for correlation rho and cuts the
    complete-linkage hierarchy at the distance corresponding to the threshold.

    The uncorrected sample participation ratio is biased low unless the
    number of trials N is much smaller than the number of periods T, because
    each sample correlation carries noise with ``E[r**2] = 1 / (T - 1)`` even
    for independent trials. With independent trials it is about 0.5 N when
    T = N = 250 and 0.2 N when T = 250 and N = 1000. A smaller trial count
    makes the deflated Sharpe ratio more optimistic.

    With ``bias_correction=True`` each off-diagonal squared correlation is
    replaced by ``((T - 1) * r**2 - 1) / (T - 2)``, the adjusted R-squared of
    one regressor, which removes that noise on average. Negative values are
    kept so the noise cancels across pairs; the sum of the matrix is floored
    at N. With independent trials the corrected count is close to N at
    T = N = 250 and at T = 250, N = 1000. Needs at least three periods;
    with two it falls back to the uncorrected estimate.

    The squares make strong negative correlation look redundant: a long and a
    short version of the same rule count as one trial. For the best result of
    a search they are two chances, since one of them gains whenever the other
    loses. With ``signed=True`` pairs with a correlation of zero or less add
    nothing to ``sum(lambda**2) = sum(R**2)``. The bias correction still
    removes the noise of independent pairs on average, because half of them
    drop out and the adjusted squares of the other half average zero. For
    slightly positive correlations the pairs that drop out are the ones that
    would balance the sum, so the full sum is used when it is the smaller one.
    The signed count is therefore never below the default.

    Use the raw trial count by default for deflation and treat this estimated
    count as a secondary diagnostic.

    References
    ----------
    Bailey, D. H. and Lopez de Prado, M. (2014). The deflated Sharpe ratio:
    correcting for selection bias, backtest overfitting and non-normality.
    Journal of Portfolio Management 40(5), 94-107.

    Bretherton, C. S. et al. (1999). The effective number of spatial degrees
    of freedom of a time-varying field. Journal of Climate 12(7), 1990-2009.

    Mantegna, R. N. (1999). Hierarchical structure in financial markets.
    European Physical Journal B 11, 193-197.
    """
    if method not in ("eigen", "clusters"):
        raise ValueError("method must be 'eigen' or 'clusters'")
    if method == "clusters" and not -1.0 <= threshold <= 1.0:
        raise ValueError("threshold must be a correlation in [-1, 1]")
    if not isinstance(bias_correction, (bool, np.bool_)):
        raise ValueError(f"bias_correction must be a bool, got {bias_correction!r}")
    if not isinstance(signed, (bool, np.bool_)):
        raise ValueError(f"signed must be a bool, got {signed!r}")

    values = _scaled_returns(returns)
    n_trials = values.shape[1]
    if n_trials == 1:
        return EffectiveTrials(1.0, n_trials, method, [1] if method == "clusters" else None)
    if values.shape[0] == 2:
        warn(
            "With only two periods, all trial correlations are +1 or -1. "
            "Supply more periods for a meaningful effective trial count.",
            stacklevel=2,
        )

    correlation = np.corrcoef(values - values[0], rowvar=False)
    # Remove roundoff at the endpoints so perfect correlations survive a threshold of one.
    perfect = np.abs(correlation) >= 1.0 - 2.0 * np.finfo(np.float64).eps
    correlation[perfect] = np.sign(correlation[perfect])
    if method == "eigen":
        # For a correlation matrix, sum(lambda) is N and sum(lambda**2) is
        # the squared Frobenius norm.
        squared = correlation**2
        n_obs = values.shape[0]
        if bias_correction and n_obs > 2:
            squared = ((n_obs - 1) * squared - 1.0) / (n_obs - 2)
            np.fill_diagonal(squared, 1.0)
        total = float(np.sum(squared))
        if signed:
            # Without the negative pairs the true sum can only be smaller; the corrected one
            # can be larger by noise when most correlations are slightly positive.
            total = min(total, float(np.sum(squared[correlation > 0.0])))
        n_eff = n_trials**2 / max(total, float(n_trials))
        return EffectiveTrials(float(np.clip(n_eff, 1.0, n_trials)), n_trials, method, None)

    distances = squareform(np.sqrt((1.0 - correlation) / 2.0), checks=False)
    hierarchy = linkage(distances, method="complete")
    labels = fcluster(hierarchy, t=sqrt((1.0 - threshold) / 2.0), criterion="distance")
    return EffectiveTrials(float(len(np.unique(labels))), n_trials, method, labels.tolist())


def benjamini_hochberg(p_values: ArrayLike) -> NDArray[np.float64]:
    """Adjust a family of per-trial p-values for false discovery rate control.

    Parameters
    ----------
    p_values : array-like of shape (n_trials,)
        One raw p-value per trial in the full testing family. Values must be
        finite and in [0, 1], with at least one trial.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values in the original trial order.

    Notes
    -----
    For sorted p-values p(1) <= ... <= p(m), the adjustment at rank i is
    min(1, min(m * p(j) / j for j >= i)). The suffix minimum implements the
    Benjamini-Hochberg step-up rule and gives ties the same adjusted value.
    The procedure controls the false discovery rate for independent tests
    and under certain forms of positive dependence, not arbitrary dependence.

    References
    ----------
    Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery
    rate: a practical and powerful approach to multiple testing. JRSS B
    57(1), 289-300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
    Benjamini, Y. and Yekutieli, D. (2001). The control of the false
    discovery rate in multiple testing under dependency. Annals of
    Statistics 29(4), 1165-1188. https://doi.org/10.1214/aos/1013699998
    """
    values = as_p_values_1d(p_values)
    order = np.argsort(values, kind="stable")
    ranks = np.arange(1, values.size + 1)
    scaled = values[order] * (values.size / ranks)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    return adjusted
