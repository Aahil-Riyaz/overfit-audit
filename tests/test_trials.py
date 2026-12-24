"""Tests for Sharpe ratios, effective trial counts, and p-value adjustments."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest

from overfit_audit.sharpe import expected_max_standard_normal, sharpe_ratio
from overfit_audit.trials import EffectiveTrials, benjamini_hochberg, effective_n, trial_sharpes


def test_trial_sharpes_preserve_dataframe_labels_and_order() -> None:
    columns = pd.Index(["beta", 2, "beta"], name="variant")
    returns = pd.DataFrame([[1, -2, 0], [2, 1, 1], [4, 2, -2]], columns=columns)
    expected = [sharpe_ratio(returns.iloc[:, i]) for i in range(returns.shape[1])]
    pd.testing.assert_series_equal(trial_sharpes(returns), pd.Series(expected, index=columns))
    pd.testing.assert_series_equal(
        trial_sharpes(returns.to_numpy()),
        pd.Series(expected, index=["trial_0", "trial_1", "trial_2"]),
    )


@pytest.mark.parametrize(
    ("returns", "label"),
    [
        (np.array([1.0, 2.0, 3.0]), "trial_0"),
        (pd.Series([1.0, 2.0, 3.0], name="example"), "trial_0"),
        (pd.DataFrame({"example": [1.0, 2.0, 3.0]}), "example"),
    ],
)
def test_one_trial(returns: np.ndarray | pd.Series | pd.DataFrame, label: str) -> None:
    pd.testing.assert_series_equal(trial_sharpes(returns), pd.Series([2.0], index=[label]))
    assert effective_n(returns) == EffectiveTrials(1.0, 1, "eigen", None)
    assert effective_n(returns, method="clusters") == EffectiveTrials(1.0, 1, "clusters", [1])


def test_trial_sharpe_preserves_small_variation_at_large_offset() -> None:
    first = 1e100
    second = np.nextafter(first, np.inf)
    sample_sd = (second - first) / np.sqrt(2)
    assert trial_sharpes([first, second]).iloc[0] == pytest.approx(first / sample_sd)


def test_identical_trials_have_effective_count_one() -> None:
    returns = np.repeat(np.random.default_rng(10).normal(size=(100, 1)), 8, axis=1)
    assert effective_n(returns).n_eff == 1.0
    result = effective_n(returns, method="clusters", threshold=1.0)
    assert result == EffectiveTrials(1.0, 8, "clusters", [1] * 8)


def test_eigen_count_is_close_to_n_for_independent_trials() -> None:
    returns = np.random.default_rng(11).normal(size=(2_000, 20))
    result = effective_n(returns)
    assert result.n_eff == pytest.approx(20.0, rel=0.1)
    assert result.n_eff <= 20.0
    assert result.labels is None


def test_eigen_count_matches_two_trial_closed_form() -> None:
    # The matrix with off-diagonal rho has eigenvalues 1 +/- rho.
    returns = np.array([[1, 5], [-1, -5], [1, 1], [-1, -1]])
    rho = 3 / np.sqrt(13)
    assert effective_n(returns, bias_correction=False).n_eff == pytest.approx(2 / (1 + rho**2))


def test_eigen_bias_correction_matches_adjusted_r_squared() -> None:
    # T = 4 and r**2 = 9/13, so the corrected square is (3 * 9/13 - 1) / 2 = 7/13.
    returns = np.array([[1, 5], [-1, -5], [1, 1], [-1, -1]])
    assert effective_n(returns).n_eff == pytest.approx(2 / (1 + 7 / 13))


@pytest.mark.parametrize(("n_obs", "n_trials"), [(250, 250), (250, 1000), (60, 20)])
def test_eigen_bias_correction_recovers_independent_trials_in_short_samples(
    n_obs: int, n_trials: int
) -> None:
    returns = np.random.default_rng(n_obs + n_trials).normal(size=(n_obs, n_trials))
    uncorrected = effective_n(returns, bias_correction=False).n_eff
    corrected = effective_n(returns).n_eff
    assert uncorrected < 0.8 * n_trials
    assert corrected == pytest.approx(n_trials, rel=0.03)


def test_eigen_bias_correction_keeps_a_common_factor() -> None:
    # One common factor with pairwise correlation 0.5: N**2 / (N + N (N - 1) / 4).
    rng = np.random.default_rng(13)
    returns = rng.normal(size=(5_000, 1)) + rng.normal(size=(5_000, 30))
    assert effective_n(returns).n_eff == pytest.approx(900 / (30 + 30 * 29 / 4), rel=0.05)


def test_default_counts_a_strategy_and_its_mirror_image_as_one_trial() -> None:
    # Orthogonal x and y, so R is [[1, -1, 0], [-1, 1, 0], [0, 0, 1]] and N**2 / sum(R**2) = 9/5.
    x = np.array([1.0, 1.0, -1.0, -1.0])
    y = np.array([1.0, -1.0, 1.0, -1.0])
    returns = np.column_stack([x, -x, y])
    assert effective_n(returns, bias_correction=False).n_eff == pytest.approx(9 / 5)
    assert effective_n(returns, bias_correction=False, signed=True).n_eff == pytest.approx(3.0)
    assert effective_n(returns[:, :2]).n_eff == 1.0
    assert effective_n(returns[:, :2], signed=True).n_eff == 2.0
    # A slightly negative correlation is no redundancy either.
    mild = np.column_stack([x, -0.1 * x + np.sqrt(0.99) * y])
    assert effective_n(mild, bias_correction=False).n_eff == pytest.approx(2 / 1.01)
    assert effective_n(mild, bias_correction=False, signed=True).n_eff == pytest.approx(2.0)


def test_signed_count_keeps_positive_correlation_as_redundancy() -> None:
    rng = np.random.default_rng(14)
    common = rng.normal(size=(5_000, 1)) + rng.normal(size=(5_000, 15))
    assert effective_n(common, signed=True).n_eff == effective_n(common).n_eff
    assert effective_n(np.repeat(common[:, :1], 4, axis=1), signed=True).n_eff == 1.0
    # Long and short versions of the family: twice the count of one side, not the same count.
    both = effective_n(np.hstack([common, -common]), signed=True).n_eff
    assert both == pytest.approx(2 * effective_n(common).n_eff)
    assert effective_n(np.hstack([common, -common])).n_eff == pytest.approx(
        effective_n(common).n_eff
    )


@pytest.mark.parametrize(("n_obs", "n_trials"), [(250, 250), (250, 1000), (60, 20)])
def test_signed_count_recovers_independent_trials_in_short_samples(
    n_obs: int, n_trials: int
) -> None:
    returns = np.random.default_rng(n_obs + n_trials).normal(size=(n_obs, n_trials))
    assert effective_n(returns, signed=True).n_eff == pytest.approx(n_trials, rel=0.03)


@pytest.mark.parametrize(("n_obs", "n_trials", "rho"), [(60, 500, 0.05), (250, 1000, 0.03)])
def test_signed_count_is_not_below_the_default_for_weakly_related_rules(
    n_obs: int, n_trials: int, rho: float
) -> None:
    # The pairs with a negative sample correlation balance the bias correction of the others.
    rng = np.random.default_rng(17)
    returns = np.sqrt(rho) * rng.normal(size=(n_obs, 1)) + np.sqrt(1 - rho) * rng.normal(
        size=(n_obs, n_trials)
    )
    assert effective_n(returns, signed=True).n_eff == effective_n(returns).n_eff


def test_signed_count_gives_the_expected_best_of_long_and_short_rules() -> None:
    # Five independent rules without skill, each tried long and short: the best is max(abs(z)).
    rng = np.random.default_rng(15)
    expected_best = np.abs(rng.normal(size=(100_000, 5))).max(axis=1).mean()
    rules = rng.normal(size=(5_000, 5))
    returns = np.hstack([rules, -rules])
    signed = expected_max_standard_normal(effective_n(returns, signed=True).n_eff)
    default = expected_max_standard_normal(effective_n(returns).n_eff)
    assert signed == pytest.approx(expected_best, rel=0.03)
    assert default < 0.8 * expected_best


@pytest.mark.parametrize("method", ["eigen", "clusters"])
@pytest.mark.parametrize("sign", [1, -1])
def test_signed_eigen_and_clusters_agree_on_a_flipped_copy(
    method: Literal["eigen", "clusters"], sign: int
) -> None:
    rng = np.random.default_rng(16)
    returns = rng.normal(size=(500, 1)) + 0.1 * rng.normal(size=(500, 2))
    returns[:, 1] *= sign
    expected = 1.0 if sign == 1 else 2.0
    assert effective_n(returns, method=method, signed=True).n_eff == pytest.approx(
        expected, abs=0.05
    )


def test_signed_must_be_a_bool() -> None:
    with pytest.raises(ValueError, match="signed must be a bool"):
        effective_n(np.random.default_rng(0).normal(size=(10, 3)), signed="yes")  # type: ignore[arg-type]


def test_bias_correction_must_be_a_bool() -> None:
    with pytest.raises(ValueError, match="bias_correction must be a bool"):
        effective_n(np.random.default_rng(0).normal(size=(10, 3)), bias_correction="yes")  # type: ignore[arg-type]


def test_clusters_find_two_correlated_blocks() -> None:
    rng = np.random.default_rng(12)
    factors = rng.normal(size=(500, 2))
    returns = factors[:, [0, 1, 0, 1, 0, 1]] + rng.normal(scale=0.05, size=(500, 6))
    result = effective_n(returns, method="clusters")
    assert result.n_eff == 2.0
    assert result.labels is not None
    first, second = result.labels[:2]
    assert first != second
    assert result.labels == [first, second] * 3


def test_complete_linkage_enforces_correlation_for_every_pair() -> None:
    x = np.array([1.0, 1.0, -1.0, -1.0])
    y = np.array([1.0, -1.0, 1.0, -1.0])
    returns = np.column_stack([0.8 * x + 0.6 * y, x, 0.8 * x - 0.6 * y])
    threshold = 0.75
    result = effective_n(returns, method="clusters", threshold=threshold)
    assert result.n_eff == 2.0
    assert result.labels is not None
    corr = np.corrcoef(returns, rowvar=False)
    same_cluster = np.equal.outer(result.labels, result.labels)
    assert np.all(corr[same_cluster] >= threshold)


@pytest.mark.parametrize("method", ["eigen", "clusters"])
def test_effective_count_warns_with_two_periods(method: Literal["eigen", "clusters"]) -> None:
    with pytest.warns(UserWarning, match="two periods"):
        result = effective_n([[1, 2], [2, 1]], method=method)
    assert result.n_eff == (1.0 if method == "eigen" else 2.0)


@pytest.mark.parametrize("method", ["eigen", "clusters"])
def test_effective_count_is_bounded(method: Literal["eigen", "clusters"]) -> None:
    rng = np.random.default_rng(13)
    for n_periods, n_trials in [(3, 8), (6, 20), (10, 2), (75, 15)]:
        returns = rng.normal(size=(n_periods, n_trials))
        result = effective_n(returns, method=method)
        assert 1.0 <= result.n_eff <= n_trials
        assert result.n_trials == n_trials


@pytest.mark.parametrize(
    ("returns", "message"),
    [
        (np.array([[1.0, 3.0]]), "at least 2 periods"),
        (np.array([1.0, np.nan]), "NaN or infinite"),
        (np.array([1.0, np.inf]), "NaN or infinite"),
        (np.column_stack([np.full(3, 0.1), np.arange(3)]), "constant trial column"),
    ],
)
def test_invalid_returns(returns: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        trial_sharpes(returns)
    with pytest.raises(ValueError, match=message):
        effective_n(returns)


@pytest.mark.parametrize("threshold", [-1.1, 1.1, np.nan, np.inf])
def test_invalid_cluster_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        effective_n([0.0, 1.0], method="clusters", threshold=threshold)


def test_invalid_method() -> None:
    with pytest.raises(ValueError, match="method"):
        effective_n([0.0, 1.0], method="other")  # type: ignore[arg-type]


def test_effective_trials_are_frozen_and_serialize_to_json() -> None:
    result = effective_n([0.0, 1.0], method="clusters")
    with pytest.raises(FrozenInstanceError):
        result.n_eff = 2.0  # type: ignore[misc]
    payload = result.to_dict()
    assert json.loads(json.dumps(payload)) == {
        "n_eff": 1.0,
        "n_trials": 1,
        "method": "clusters",
        "labels": [1],
    }
    assert payload["labels"] is not result.labels


def test_benjamini_hochberg_preserves_order_and_ties() -> None:
    p_values = np.array([0.50, 0.01, 0.04, 0.0, 0.04, 1.0])
    p_values.setflags(write=False)
    adjusted = benjamini_hochberg(p_values)
    np.testing.assert_allclose(adjusted, [0.60, 0.03, 0.06, 0.0, 0.06, 1.0])
    np.testing.assert_array_equal(p_values, [0.50, 0.01, 0.04, 0.0, 0.04, 1.0])


@pytest.mark.parametrize("p", [0.0, 0.35, 1.0])
def test_benjamini_hochberg_leaves_a_single_p_value_unchanged(p: float) -> None:
    np.testing.assert_array_equal(benjamini_hochberg([p]), [p])


@pytest.mark.parametrize(
    ("p_values", "message"),
    [
        ([], "at least one value"),
        (0.1, "one-dimensional"),
        ([[0.1], [0.2]], "one-dimensional"),
        ([[0.2], [0.3, 0.4]], "one-dimensional"),
        ([0.1, np.nan], "finite"),
        ([0.1, np.inf], "finite"),
        ([0.1, -np.inf], "finite"),
        ([-0.001, 0.5], r"in \[0, 1\]"),
        ([0.5, 1.001], r"in \[0, 1\]"),
        ([0.1j, 0.2], "real numeric"),
        (["0.1", "0.2"], "real numeric"),
        (np.ma.array([0.1, 0.2], mask=[False, True]), "masked"),
    ],
)
def test_benjamini_hochberg_rejects_invalid_p_values(p_values: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        benjamini_hochberg(p_values)


def test_benjamini_hochberg_matches_statsmodels() -> None:
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    rng = np.random.default_rng(42)
    p_values = rng.permutation(np.r_[rng.uniform(0.0, 1.0, 100), [0.0, 0.01, 0.01, 1.0]])
    expected = multitest.multipletests(p_values, method="fdr_bh")[1]
    np.testing.assert_allclose(benjamini_hochberg(p_values), expected, rtol=1e-14, atol=0)
