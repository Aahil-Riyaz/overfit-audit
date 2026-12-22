import json
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from overfit_audit.lookahead import (
    Failure,
    check_future_perturbation,
    check_truncation,
    check_warmup,
    delay_scan,
)
from overfit_audit.sharpe import sharpe_difference, sharpe_ratio


@pytest.fixture
def data() -> pd.DataFrame:
    rows = np.arange(100)
    return pd.DataFrame(
        {"close": 20 + rows + 4 * np.sin(rows)},
        index=pd.date_range("2024-01-01", periods=len(rows)),
    )


def _next_close(frame: pd.DataFrame) -> pd.Series:
    return frame["close"].shift(-1)


def _centred_mean(frame: pd.DataFrame) -> pd.Series:
    return frame["close"].rolling(5, center=True).mean()


def _full_sample_z_score(frame: pd.DataFrame) -> pd.Series:
    close = frame["close"]
    return (close - close.mean()) / close.std()


@pytest.mark.parametrize("check", [check_truncation, check_future_perturbation])
@pytest.mark.parametrize("signal", [_next_close, _centred_mean, _full_sample_z_score])
def test_future_dependent_signals_are_detected(check, signal, data):
    report = check(signal, data, cuts=[12, 40])

    assert not report.ok
    assert report.n_compared == 52
    assert report.failures[0].cut == 12
    assert report.failures[0].column == "close"
    with pytest.raises(AssertionError, match="failed at cut or start 12"):
        report.raise_if_failed()


@pytest.mark.parametrize("check", [check_truncation, check_future_perturbation])
def test_trailing_mean_passes_with_missing_values_and_multiple_columns(check, data):
    def signal(frame: pd.DataFrame) -> pd.DataFrame:
        close = frame["close"]
        return pd.DataFrame({"mean": close.rolling(5).mean(), "up": close.diff().gt(0)})

    report = check(signal, data, cuts=[1, 3, 13, 30])

    assert report.ok
    assert report.n_compared == 94
    assert report.failures == []
    assert report.raise_if_failed() is None


@pytest.mark.parametrize("check", [check_truncation, check_future_perturbation])
def test_seeded_cuts_are_distinct_and_include_only_proper_prefixes(check, data):
    cuts = []

    def signal(frame: pd.DataFrame) -> pd.Series:
        if len(frame) < len(data):
            cuts.append(len(frame))
        elif not frame.equals(data):
            changed = (frame["close"] != data["close"]).to_numpy()
            cuts.append(int(np.flatnonzero(changed)[0]))
        return pd.Series(frame["close"].mean(), index=frame.index)

    first = check(signal, data, n_cuts=7, seed=8)
    assert len(set(cuts)) == len(cuts) == 7
    assert all(1 <= cut < len(data) for cut in cuts)
    cuts.clear()
    second = check(signal, data, n_cuts=7, seed=np.random.default_rng(8))

    assert first.to_dict() == second.to_dict()
    if check is check_truncation:
        short = check(_next_close, data.iloc[:4], n_cuts=10)
        assert [failure.cut for failure in short.failures] == [1, 2, 3]


def test_future_perturbation_preserves_prefix_and_permutes_whole_rows(data):
    frame = data.iloc[:12].copy()
    frame["label"] = list("abcdefghijkl")
    frame["volume"] = pd.array(np.arange(1, 13), dtype="Int64")
    frame["selected"] = frame["volume"].mod(2).eq(0).astype("boolean")
    original = frame.copy()
    seen = []

    def signal(sample: pd.DataFrame) -> pd.Series:
        seen.append(sample.copy())
        return sample["close"]

    cut = 3
    report = check_future_perturbation(signal, frame, cuts=[cut], seed=17)

    assert report.ok
    pd.testing.assert_frame_equal(frame, original)
    altered = seen[1]
    pd.testing.assert_index_equal(altered.index, frame.index)
    pd.testing.assert_frame_equal(altered.iloc[:cut], frame.iloc[:cut], check_dtype=False)
    future = altered.iloc[cut:].set_index("label")
    source = frame.iloc[cut:].set_index("label").loc[future.index]
    assert future.index.is_unique
    assert set(future.index) == set(frame["label"].iloc[cut:])
    pd.testing.assert_series_equal(future["selected"], source["selected"])
    for column in ["close", "volume"]:
        ratios = future[column] / source[column]
        assert ratios.between(0.5, 1.5).all()
        assert not np.allclose(ratios.astype(float), 1)


def test_future_perturbation_preserves_large_integer_prefix_exactly():
    large = 2**53 + np.arange(1, 9, dtype=np.int64)
    frame = pd.DataFrame({"close": large})

    def signal(sample: pd.DataFrame) -> pd.DataFrame:
        close = sample["close"]
        return pd.DataFrame({"doubled": close * 2, "mean": close.rolling(2).mean()})

    report = check_future_perturbation(signal, frame, cuts=[4], rtol=0, atol=0)

    assert report.ok
    assert report.n_compared == 8


def test_warmup_detects_ema_sensitivity_with_short_history(data):
    def ema(frame: pd.DataFrame) -> pd.Series:
        return frame["close"].ewm(span=7, adjust=False).mean()

    short = check_warmup(ema, data, starts=[95], last=2)
    long = check_warmup(ema, data, starts=[1, 10], last=2)

    assert not short.ok
    assert short.n_compared == 2
    assert short.failures[0].check == "warmup"
    assert short.failures[0].cut == 95
    assert short.failures[0].row_label == data.index[-2]
    assert long.ok
    assert long.n_compared == 4


def test_tolerances_and_missing_values(data):
    def signal(frame: pd.DataFrame) -> pd.DataFrame:
        baseline = np.full(len(frame), 1 + len(frame) * 1e-7)
        return pd.DataFrame(
            {"value": baseline, "missing": pd.NA, "label": "signal"}, index=frame.index
        )

    assert check_truncation(signal, data, cuts=[5], rtol=1e-4).ok
    strict = check_truncation(signal, data, cuts=[5], rtol=0, atol=0)

    assert strict.n_compared == 15
    assert [failure.column for failure in strict.failures] == ["value"] * 5


def test_failure_limit_order_and_json_serialization(data):
    def signal(frame: pd.DataFrame) -> pd.DataFrame:
        difference = len(frame) == len(data)
        return pd.DataFrame(
            {"first": np.inf if difference else np.nan, "second": len(frame)},
            index=frame.index,
        )

    report = check_truncation(signal, data, cuts=[60, 70])

    assert report.n_compared == 260
    assert len(report.failures) == 100
    assert isinstance(report.failures[0], Failure)
    assert np.isnan(report.failures[0].other_value)
    assert report.failures[-1].row_label == data.index[49]
    assert report.failures[-1].column == "second"
    with pytest.raises(FrozenInstanceError):
        report.ok = True

    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["n_compared"] == 260
    first = payload["failures"][0]
    assert first == {
        "check": "truncation",
        "cut": 60,
        "row_label": data.index[0].isoformat(),
        "column": "first",
        "full_value": "inf",
        "other_value": None,
    }
    assert first == report.failures[0].to_dict()


def test_invalid_signal_and_positions_raise_actionable_errors(data):
    def bad_index(frame: pd.DataFrame) -> pd.Series:
        return frame["close"].reset_index(drop=True)

    with pytest.raises(ValueError, match="input index"):
        check_truncation(bad_index, data, cuts=[4])
    with pytest.raises(ValueError, match="same DataFrame columns"):
        check_truncation(lambda frame: frame.rename(str, axis=1).add_prefix(str(len(frame))), data)
    with pytest.raises(ValueError, match="cuts.*integer positions"):
        check_future_perturbation(_next_close, data, cuts=[len(data)])
    with pytest.raises(ValueError, match="starts.*integer positions"):
        check_warmup(_next_close, data, starts=[len(data) - 1], last=2)


def test_future_perturbation_keeps_ohlc_order_and_dtypes():
    rng = np.random.default_rng(4)
    n = 40
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    frame = pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "close": close,
            "volume": rng.integers(1_000, 5_000, n).astype(np.int64),
            "small": rng.integers(0, 100, n).astype(np.int8),
            "count": pd.array(rng.integers(0, 50, n), dtype="Int64"),
            "spread": rng.uniform(0.01, 0.02, n).astype(np.float32),
        }
    )
    frame["high"] = frame[["open", "close"]].max(axis=1) * 1.001
    frame["low"] = frame[["open", "close"]].min(axis=1) * 0.999
    seen = []

    def signal(sample: pd.DataFrame) -> pd.Series:
        bad = (sample["low"] > sample[["open", "close"]].min(axis=1)) | (
            sample["high"] < sample[["open", "close"]].max(axis=1)
        )
        if bad.any():
            raise AssertionError("OHLC order broken")
        seen.append(sample.dtypes.copy())
        return sample["close"].rolling(3).mean()

    report = check_future_perturbation(signal, frame, n_cuts=10, seed=5)

    assert report.ok
    for dtypes in seen:
        pd.testing.assert_series_equal(dtypes, frame.dtypes)


def test_future_perturbation_clips_integers_to_their_range():
    frame = pd.DataFrame({"close": np.full(20, 120, dtype=np.int8)})

    def signal(sample: pd.DataFrame) -> pd.Series:
        assert sample["close"].dtype == np.int8
        assert sample["close"].between(-128, 127).all()
        return sample["close"].astype(float)

    assert check_future_perturbation(signal, frame, cuts=[5], seed=1).ok


def test_warmup_draws_distinct_reproducible_starts(data):
    def initial(frame):
        return pd.Series(frame.close.iloc[0], index=frame.index)

    expected = np.sort(np.random.default_rng(14).choice(98, 6, replace=False))
    sampled = check_warmup(initial, data, last=3, n_starts=6, seed=14)
    assert sampled == check_warmup(initial, data, expected, last=3)
    assert sampled.n_compared == 18


def test_warmup_limits_starts_and_deduplicates_explicit_positions(data):
    assert check_warmup(_next_close, data, [1, 2, 1]).n_compared == 2
    assert check_warmup(_next_close, data, last=100, n_starts=5).n_compared == 100
    with pytest.raises(ValueError, match="n_starts"):
        check_warmup(_next_close, data, n_starts=0)


def _market(seed: int, n_obs: int = 1500) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_obs)
    close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, n_obs)), index=dates)
    return close, close.pct_change().fillna(0.0)


def test_delay_scan_matches_shifted_positions() -> None:
    _, returns = _market(1, 200)
    positions = pd.Series(np.random.default_rng(2).normal(size=200), index=returns.index)
    scan = delay_scan(positions, returns, max_delay=2)
    runs = [(positions.shift(delay) * returns).iloc[2:] for delay in range(3)]
    assert scan.n_obs == 198
    assert scan.mean_return == pytest.approx([run.mean() for run in runs], rel=1e-12)
    assert scan.sharpe == pytest.approx([sharpe_ratio(run) for run in runs], rel=1e-12)
    losses = [scan.sharpe[0] - scan.sharpe[1], scan.sharpe[1] - scan.sharpe[2]]
    worst = int(np.argmax(losses))
    assert scan.drop_delay == worst + 1
    assert scan.drop == pytest.approx(losses[worst] / max(scan.sharpe))
    statistic = sharpe_difference(runs[worst], runs[worst + 1]).statistic
    assert scan.p_value == pytest.approx(min(1.0, 2 * 2 * stats.t.sf(statistic, 197)))
    assert json.loads(json.dumps(scan.to_dict()))["sharpe"] == list(scan.sharpe)


@pytest.mark.parametrize("seed", range(5))
def test_delay_scan_finds_a_position_that_knows_its_own_bar(seed: int) -> None:
    close, returns = _market(seed)
    signal = (close > close.rolling(10).mean()).astype(float)
    leaking = delay_scan(signal, returns)
    assert leaking.sharp_drop
    assert leaking.drop_delay == 1
    assert leaking.drop > 0.8
    # The same rule, traded one bar after its signal, has no edge and no sharp drop.
    assert not delay_scan(signal.shift(1, fill_value=0.0), returns).sharp_drop


def test_delay_scan_finds_a_position_that_is_one_bar_early() -> None:
    _, returns = _market(7)
    scan = delay_scan(np.sign(returns.shift(-1, fill_value=0.0)), returns)
    assert scan.sharp_drop
    assert scan.drop_delay == 2


def test_delay_scan_lets_a_slow_edge_fade() -> None:
    rng = np.random.default_rng(11)
    regime = np.repeat(rng.choice([-1.0, 1.0], size=50), 40)
    returns = 0.003 * regime + rng.normal(0, 0.01, regime.size)
    average = pd.Series(returns).rolling(10).mean()
    scan = delay_scan(np.sign(average).shift(1).fillna(0.0), returns)
    assert 0.0 < scan.drop < 0.3
    assert not scan.sharp_drop
    assert scan.sharpe[0] > scan.sharpe[3] > 0.0


def test_delay_scan_threshold_and_level() -> None:
    close, returns = _market(3)
    signal = (close > close.rolling(10).mean()).astype(float)
    scan = delay_scan(signal, returns)
    assert not delay_scan(signal, returns, max_drop=scan.drop + 0.01).sharp_drop
    assert delay_scan(signal, returns, max_drop=scan.drop).sharp_drop
    assert not delay_scan(signal, returns, alpha=scan.p_value).sharp_drop


def test_delay_scan_without_a_drop() -> None:
    _, returns = _market(5)
    held = delay_scan(np.ones(len(returns)), returns)
    assert len(set(held.sharpe)) == 1
    lost = delay_scan(-np.sign(returns), returns)
    assert lost.sharpe[0] < 0.0
    for scan in (held, delay_scan(np.ones(200), -np.abs(returns[:200]))):
        assert (scan.drop, scan.drop_delay, scan.p_value) == (0.0, None, 1.0)
        assert not scan.sharp_drop


def test_delay_scan_does_not_judge_a_strategy_that_only_loses() -> None:
    rng = np.random.default_rng(12)
    # Short with a changing size in a market that rises.
    scan = delay_scan(-rng.uniform(0.2, 2.0, 300), rng.normal(0.003, 0.01, 300))
    assert max(scan.sharpe) < 0.0
    assert min(np.diff(scan.sharpe)) < 0.0
    assert (scan.drop, scan.drop_delay, scan.p_value) == (0.0, None, 1.0)


def test_delay_scan_does_not_trust_a_few_trades() -> None:
    rng = np.random.default_rng(13)
    flagged = 0
    for _ in range(300):
        returns = rng.normal(0, 0.01, 500)
        positions = np.zeros(500)
        positions[rng.choice(490, 4, replace=False) + 4] = rng.choice([-1.0, 1.0], 4)
        flagged += delay_scan(positions, returns).sharp_drop
    # The normal distribution would flag about one in six of these strategies without an edge.
    assert flagged < 0.05 * 300


def test_delay_scan_with_several_instruments() -> None:
    rng = np.random.default_rng(6)
    dates = pd.date_range("2024-01-01", periods=120)
    returns = pd.DataFrame(rng.normal(0, 0.01, (120, 3)), index=dates, columns=["a", "b", "c"])
    positions = pd.DataFrame(rng.normal(size=(120, 3)), index=dates, columns=["a", "b", "c"])
    scan = delay_scan(positions, returns)
    late = (positions.shift(1) * returns).sum(axis=1).iloc[3:]
    assert scan.sharpe[1] == pytest.approx(sharpe_ratio(late), rel=1e-12)
    assert delay_scan(positions.iloc[::-1][["c", "a", "b"]], returns) == scan
    assert delay_scan(positions.to_numpy(), returns.to_numpy()) == scan
    with pytest.raises(ValueError, match="same columns"):
        delay_scan(positions.rename(columns={"a": "d"}), returns)
    with pytest.raises(ValueError, match="same shape"):
        delay_scan(positions["a"], returns)


def test_delay_scan_refuses_gaps_and_disorder() -> None:
    close, returns = _market(8, 60)
    signal = np.sign(close - close.rolling(5).mean())
    with pytest.raises(ValueError, match=r"positions contains 4 missing value.* write 0 where"):
        delay_scan(signal, returns)
    signal = signal.fillna(0.0)
    assert delay_scan(signal.iloc[::-1], returns) == delay_scan(signal, returns)
    with pytest.raises(ValueError, match="1 return period.* have no positions"):
        delay_scan(signal.drop(signal.index[30]), returns)
    with pytest.raises(ValueError, match="time order, oldest first"):
        delay_scan(signal, returns.iloc[::-1])
    with pytest.raises(ValueError, match="time order, oldest first"):
        delay_scan(signal.iloc[::-1], returns.to_numpy()[::-1])
    with pytest.raises(ValueError, match="returns contains 1 NaN"):
        delay_scan(signal, close.pct_change())


@pytest.mark.parametrize("labels", ["text", "numbers"])
def test_delay_scan_refuses_newest_first_without_dates(labels: str) -> None:
    _, returns = _market(8, 60)
    index = returns.index.strftime("%Y-%m-%d") if labels == "text" else pd.RangeIndex(60)
    returns = returns.set_axis(index)
    positions = np.sign(returns)
    assert delay_scan(positions, returns).sharp_drop
    with pytest.raises(ValueError, match="time order, oldest first"):
        delay_scan(positions.iloc[::-1], returns.iloc[::-1])


def test_delay_scan_refuses_long_tables() -> None:
    _, returns = _market(8, 60)
    wide = pd.DataFrame({"a": returns, "b": -returns})
    long = wide.stack()
    for table in (long, long.droplevel(1)):
        with pytest.raises(ValueError, match="one row per period, with a column for each"):
            delay_scan(np.sign(table), table)


def test_delay_scan_refuses_invalid_options() -> None:
    _, returns = _market(9, 60)
    signal = np.sign(returns)
    for max_delay in (0, -1, 1.0, True):
        with pytest.raises(ValueError, match="max_delay must be a positive integer"):
            delay_scan(signal, returns, max_delay=max_delay)
    for max_drop in (0.0, -0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="max_drop must be"):
            delay_scan(signal, returns, max_drop=max_drop)
    for alpha in (0.0, 1.0, np.nan):
        with pytest.raises(ValueError, match="alpha must be"):
            delay_scan(signal, returns, alpha=alpha)
    with pytest.raises(ValueError, match="need at least 5 periods after the first 56, got 4"):
        delay_scan(signal, returns, max_delay=56)
    with pytest.raises(ValueError, match=r"no Sharpe ratio with positions 0 bar\(s\) late"):
        delay_scan(np.zeros(60), returns)
