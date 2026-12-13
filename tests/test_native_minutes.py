"""Native kernels against the original reduction orders and exchange-time boundaries."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from tivelo_backtest import minute
from tivelo_backtest.research.matrix_features import (
    _rolling_reduce,
    rolling_mean,
    valid_rolling_mean,
)


def sample():
    start = datetime(2026, 3, 31, 9, 30)
    times = [start + timedelta(minutes=m) for m in (0, 1, 120, 121, 210, 211, 330)]
    return pl.DataFrame(
        {
            "symbol": ["A"] * 7 + ["B"] * 7,
            "datetime": times * 2,
            **{
                c: np.arange(1.0, 15.0)
                for c in ("open", "high", "low", "close", "volume", "amount")
            },
        }
    )


def test_partition_order_filter_and_sessions(tmp_path):
    bars = sample()
    path = tmp_path / "sample.parquet"
    bars.write_parquet(path, row_group_size=3)
    result = minute.read_partition(path, ["B", "other", "A"])
    assert result.equals(bars)
    assert result.schema == bars.schema
    assert minute.read_partition(path, ["B"]).equals(bars.tail(7))
    assert minute.strictly_ordered(bars)
    volume = minute.read_volume(path, ("B", "missing", "A"))
    expected = np.full((3, 241), np.nan)
    expected[0, [0, 1, 120, 121, 240]] = [8, 9, 10, 13, 14]
    expected[2, [0, 1, 120, 121, 240]] = [1, 2, 3, 6, 7]
    np.testing.assert_array_equal(volume, expected)
    for abnormal in (
        bars.reverse(),
        bars[[0, 1, 1]],
        bars[[0, 7, 1]],
        bars.with_columns(pl.lit(None).alias("datetime")),
    ):
        abnormal.write_parquet(path)
        assert not minute.strictly_ordered(abnormal)
        assert minute.read_partition(path, ["A", "B"]) is None
    bars[[0, 1, 1]].write_parquet(path)
    with pytest.raises(ValueError, match="重复"):
        minute.read_volume(path, ("A",))


def test_restore_matches_raw_close_and_keeps_units():
    df = sample()
    raw = {"A": 8.55, "B": 14.0}
    result = minute.restore_prices(df, raw, (0.2, 5))
    assert result.select("datetime", "symbol", "volume", "amount").equals(
        df.select("datetime", "symbol", "volume", "amount")
    )
    for c in ("open", "high", "low", "close"):
        expected = df[c].to_numpy() / np.repeat([7.0 / 8.55, 1.0], 7)
        np.testing.assert_array_equal(result[c].to_numpy().view("u8"), expected.view("u8"))
    assert minute.restore_prices(df, {"A": 7.0, "B": 14.0}, (0.2, 5)) is df
    for incomplete in (
        df.head(3),
        df.reverse(),
        df[[0, 1, 1, 6]],
        df.with_columns(pl.lit(None).alias("close")),
    ):
        assert minute.restore_prices(incomplete, raw, (0.2, 5)) is None
    for value in (None, 0.0, float("inf"), float("nan"), 1000.0):
        assert minute.restore_prices(df, dict(raw, B=value), (0.2, 5)) is None
    tomorrow = df.tail(1).with_columns(pl.col("datetime") + pl.duration(days=1))
    assert minute.restore_prices(pl.concat([df, tomorrow]), raw, (0.2, 5)) is None


@pytest.mark.parametrize("count", [1, 2, 17, 256, 257, 513])
def test_dense_moving_average_order(count):
    rng = np.random.default_rng(131)
    x = rng.normal(3, 0.9, (203, count)).astype(np.float32)
    x[2, 0] = np.nan
    for window in (1, 3, 5, 8, 10, 20, 60, 127, 129, 181, 204):
        expected = _rolling_reduce(x, window, np.mean)
        np.testing.assert_array_equal(rolling_mean(x, window).view("u4"), expected.view("u4"))
    for layout in (x[::-1, :], np.asfortranarray(x)):
        expected = _rolling_reduce(layout, 20, np.mean)
        np.testing.assert_array_equal(rolling_mean(layout, 20).view("u4"), expected.view("u4"))


def test_effective_observations_and_cache_index():
    from tivelo_backtest.research.matrix import _build_valid_bar_index

    rng = np.random.default_rng(23)
    x = rng.normal(size=(130, 22)).astype(np.float32)
    x[11, 5] = np.nan
    observed = rng.random(x.shape) > 0.25
    valid = rng.random(x.shape) > 0.15
    index = _build_valid_bar_index(observed)
    expected = np.full_like(x, np.nan)
    for asset in range(x.shape[1]):
        rows = np.flatnonzero(observed[:, asset] & valid[:, asset] & np.isfinite(x[:, asset]))
        for i in range(4, len(rows)):
            window = x[rows[i - 4 : i + 1], asset]
            expected[rows[i], asset] = sum(float(v) for v in window) / 5
    result = valid_rolling_mean(x, valid, 5, bar_index=index)
    np.testing.assert_array_equal(result.view("u4"), expected.view("u4"))


def test_volume_median_exact_when_missing_or_tied():
    x = np.random.default_rng(17).integers(1, 15, (5, 31, 241)).astype(np.float64)
    x[3, 1, 12] = np.nan
    x[:, 12, 7] = -0.0
    result = minute.volume_median5(list(x))
    np.testing.assert_array_equal(result.view("u8"), np.median(x, axis=0).view("u8"))
    with pytest.raises(ValueError):
        minute.volume_median5(list(x[:4]))
    with pytest.raises(ValueError):
        minute.volume_median5([*x[:4], x[4].T])


def test_prefix_validity_uses_only_supplied_anchors_and_prior_bars():
    n = 4
    bars = [np.full((n, 241), 100.0) for _ in range(5)]
    op, high, low, close, volume = bars
    # A second identical high should replace the earlier pivot.
    high[:, 1:3] = 107
    low[:, 3] = 99
    close[:, 4] = 103
    high[:, 4] = 104
    high[1, 2] = 110
    volume[2, 2] = np.nan
    low[3, 6] = -1
    median = np.full_like(close, 50.0)
    median[3, 4] = np.nan
    upper = np.full(n, 110.0)
    limits = minute.SessionRules(0.5, 2, 0.01, 0.02, 0.004)
    ref = np.full(n, 100.0)
    scales, valid, known, first = minute.prepare_session(bars, ref, upper, ref - 10, median, limits)
    assert scales.tolist() == [1.0] * n
    assert first.tolist() == [999, 2, 999, 999]
    assert not valid[2, 2:].any() and valid[2, :2].all()
    assert valid[3, :6].all() and not valid[3, 6:].any()
    assert not known[3, 4]
    rule = minute.PullbackRule(
        max_prior_return=0.25,
        room_factor=1.01,
        min_price_factor=1.01,
        min_body_factor=1.01,
        min_peak_factor=1.04,
        peak_ceiling=1.0,
        low_ceiling=0.98,
        rebound_factor=1.02,
        flush_ceiling=0.99,
        flush_rebound=1.02,
        lookback=7,
        max_age=3,
        last_minute=220,
        first_minute=3,
        afternoon_first=125,
        touch_tolerance=limits.touch_tolerance,
    )

    def find():
        return minute.first_pullbacks(bars, ref, np.zeros(n), upper, known, np.ones(n, bool), rule)

    assert find() == [(4, 0, 2, 3)]
    high[0, 5:] = 110
    assert find() == [(4, 0, 2, 3)]
    with pytest.raises(ValueError, match="axes"):
        minute.prepare_session(bars, ref[:-1], upper, ref - 10, median, limits)


@pytest.mark.parametrize("length", [7, 2**32 + 7], ids=["wide-index", "overflow"])
def test_wide_symbol_runs_preserve_order_and_price_checks(monkeypatch, length):
    bars = sample()
    # Simulate the desktop kernel even on a 32-bit-index Polars installation.
    # A wrapping cast would turn the oversized segment into a valid seven-row run.
    runs = pl.DataFrame(
        {"len": pl.Series([length, 7], dtype=pl.UInt64), "value": ["A", "B"]}
    ).to_struct("symbol")
    monkeypatch.setattr(pl.Series, "rle", lambda self: runs)

    count = minute.ordered_symbol_count(bars)
    restored = minute.restore_prices(bars, {"A": 14.0, "B": 14.0}, (0.2, 5))
    if length == 7:
        assert count == 2
        assert restored["close"].to_list() == [2, 4, 6, 8, 10, 12, 14, 8, 9, 10, 11, 12, 13, 14]
    else:
        assert count is None
        assert restored is None


def test_order_checks_reject_duplicates_and_unordered_partitions():
    bars = sample()
    assert minute.ordered_symbol_count(bars) == 2
    assert minute.ordered_symbol_count(bars.reverse()) is None
    assert minute.ordered_symbol_count(bars[[0, 0]]) is None
    assert minute.ordered_symbol_count(bars[[0, 7, 2]]) is None
