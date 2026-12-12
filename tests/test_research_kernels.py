"""Synthetic cases for the independent research APIs and the legacy host contract."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from tivelo_backtest.legacy import daily_prices, minute_prices
from tivelo_backtest.legacy.simulator import LegacySimulator, MatcherConfig, SimulationOptions
from tivelo_backtest.research import (
    calendar_folds,
    causality,
    entry_filtering,
    fundamentals,
    guardian,
    matrix_selection,
    mining,
    overlays,
    regime_alignment,
    stats_v2,
)
from tivelo_backtest.research.factor_metrics import (
    FactorConfig,
    FactorMetrics,
    attach_single_forward_return,
)
from tivelo_backtest.research.matrix import (
    LEGACY_PRICE_SCALE,
    build_market_data_matrix,
    build_market_matrix_from_signals,
    make_signal_matrix,
)

DAYS = [date(2025, 1, n) for n in (2, 3, 6, 7, 8, 9)]


def sample():
    return pl.DataFrame(
        {
            "symbol": ["A"] * 6,
            "date": DAYS,
            "volume": [2000.0] * 6,
            "signal_limit_up": [False] * 6,
            "signal_limit_down": [False] * 6,
            "level": [0.0, 1.0, 1.0, 2.0, 3.0, 4.0],
            **{key: [10.0, 10.0, 10.0, 11.0, 11.0, 11.0] for key in daily_prices.OHLC},
        }
    )


def test_daily_and_intraday_use_distinct_scale_sources():
    frame = sample()
    market = build_market_data_matrix(frame)
    daily_scale = np.full(market.shape, 2.0, np.float32)
    grid = build_market_matrix_from_signals(
        market, make_signal_matrix(market.shape), price_scale=daily_scale
    )
    raw = frame.select(
        "symbol", "date", *(pl.lit(7.83).alias(k) for k in daily_prices.PRICE_COLUMNS)
    )
    exact = 1.003178901
    raw = raw.with_columns(pl.lit(exact).alias(LEGACY_PRICE_SCALE)).reverse()
    daily = daily_prices.exact_execution_prices(grid, raw)
    minute = minute_prices.exact_execution_prices(grid, raw)
    np.testing.assert_array_equal(daily.close, 7.83 * 2.0)
    np.testing.assert_array_equal(minute.close, 7.83 * exact)
    np.testing.assert_array_equal(minute.price_scale, exact)
    assert not minute.close.flags.writeable and not daily.close.flags.writeable
    assert daily.price_scale is grid.price_scale
    quotes = daily_prices.attach_exchange_quotes(frame, raw)
    assert quotes["date"].to_list() == DAYS
    assert daily_prices.attach_exchange_matrix(market, raw).field("raw_close").dtype == np.float64
    for attach, source in [
        (daily_prices.attach_exchange_quotes, frame),
        (daily_prices.attach_exchange_matrix, market),
    ]:
        with pytest.raises(ValueError, match="原始日 K"):
            attach(source, raw.slice(1))


def test_backward_projection_uses_factor_as_of_session():
    frame = sample()
    market = build_market_data_matrix(frame)
    events = pl.DataFrame({"symbol": ["A"], "trade_date": [DAYS[2]], "cum": [1.25]})
    totals = pl.DataFrame({"symbol": ["A"], "total": [1.25]})
    adjust = daily_prices.BackwardAdjustment(events, totals)
    panel = adjust.panel(frame)
    matrix = adjust.matrix(market)
    np.testing.assert_array_equal(panel["close"].to_numpy(), matrix.close[:, 0])
    np.testing.assert_array_equal(
        matrix.field(LEGACY_PRICE_SCALE)[:, 0], [1.0, 1.0, 1.25, 1.25, 1.25, 1.25]
    )
    with pytest.raises(ValueError, match="复权因子"):
        daily_prices.BackwardAdjustment(events.with_columns(pl.lit(0.0).alias("cum")), totals)


def test_entry_mask_to_cash_matches_frozen_reference():
    frame = sample().with_columns((pl.col("date") == DAYS[0]).alias("csg_ready"))
    market = build_market_data_matrix(frame)
    gate = overlays.entry_mask(frame, pl.Series([True] * 6), ["csg_ready"], has_filter=False)
    assert gate.to_list() == [True, False, False, False, False, False]
    raw = make_signal_matrix(
        market.shape,
        entry=gate.to_numpy()[:, None],
        exit=(frame["date"] == DAYS[2]).to_numpy()[:, None],
    )
    signals = matrix_selection.apply_time_masks(raw, np.ones(6, bool), np.ones(6, bool))
    grid = build_market_matrix_from_signals(market, signals, entry_delay_bars=1, exit_delay_bars=1)
    result = LegacySimulator().simulate_market_matrix(
        grid,
        MatcherConfig(
            matching="open_t+1",
            commission_pct=0.001,
            stamp_tax_pct=0.002,
            slippage_bps=0,
            initial_capital=10_000,
            max_positions=1,
        ),
        options=SimulationOptions(include_monte_carlo=False),
    )
    (trade,) = result.trades
    assert (trade.entry_signal_date, trade.exit_signal_date) == (str(DAYS[0]), str(DAYS[2]))
    assert (trade.entry_date, trade.exit_date) == (str(DAYS[1]), str(DAYS[3]))
    assert (trade.entry_price, trade.exit_price, trade.shares) == (10.0, 11.0, 900)
    assert trade.pnl_amount == pytest.approx(900 - 9 - 9.9 - 19.8)
    assert result.equity_curve[-1]["value"] == pytest.approx(10861.30)
    with pytest.raises(ValueError, match="time mask"):
        matrix_selection.apply_time_masks(raw, np.ones(5, bool), np.ones(6, bool))


def test_t_minus_one_disclosures_and_publication_time():
    frame = sample()
    market = build_market_data_matrix(frame)
    points = dict.fromkeys(DAYS, ("strong", 0.8))
    points[DAYS[2]] = ("weak", 0.1)
    aligned = regime_alignment.align_regime_t_minus_one(
        market.timestamp_labels, points, DAYS[1], DAYS[-1]
    )
    assert aligned[:4] == [None, ("strong", 0.8), ("strong", 0.8), ("weak", 0.1)]
    snapshot = pl.DataFrame(
        {"symbol": ["A"], "announce_date": [str(DAYS[1])], "_announce": [DAYS[1]], "roe": [0.25]}
    )
    factor = ["roe_latest"]
    left = fundamentals.attach_fundamental_factors(frame, snapshot, factor)["roe_latest"].to_numpy()
    right = fundamentals.build_fundamental_matrices(market, snapshot, factor)["roe_latest"][:, 0]
    np.testing.assert_array_equal(left, [np.nan, np.nan, 0.25, 0.25, 0.25, 0.25])
    np.testing.assert_array_equal(left, right)
    field = SimpleNamespace(name="thermo", dtype="float")
    config = SimpleNamespace(id="source", fields=[field])
    revisions = pl.DataFrame(
        {
            "symbol": ["A", "A"],
            "_ext_date": [DAYS[0]] * 2,
            "_available_at": [datetime(2025, 1, 2, h, tzinfo=UTC) for h in (7, 8)],
            "ext_source_thermo": [1.0, -1.0],
        }
    )
    inputs = SimpleNamespace(table=lambda table_id, market: (config, revisions))
    rule = SimpleNamespace(field="thermo", table_id="source", op=">", value="0")
    filters = SimpleNamespace(stocks=[rule], market=[])
    # A negative revision at 16:00 Shanghai must not affect the 15:00 decision.
    assert entry_filtering.stock_pass(inputs, frame.head(1), filters).to_list() == [True]


def test_missing_calendar_observation_and_rank_ties():
    frame = sample().filter(pl.col("date") != DAYS[1])
    cfg = FactorConfig("level", None, DAYS[0], DAYS[-1], rebalance="daily")
    labels = FactorMetrics._attach_shared_next_return(frame, cfg, trading_dates=DAYS)
    assert labels["_forward_return_1d"][0] is None
    assert labels["_forward_return_3d"][0] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="horizon"):
        attach_single_forward_return(
            frame,
            start=DAYS[0],
            end=DAYS[-1],
            horizon=0,
            trading_dates=DAYS,
            factor_names=["level"],
        )
    xs = pl.DataFrame(
        {"date": [DAYS[0]] * 4, "x": [1.0, 1.0, 2.0, 3.0], "y": [2.0, 2.0, 0.0, -1.0]}
    )
    assert mining.compute_rank_correlation(xs, ["x", "y"]).matrix[0][1] == pytest.approx(-1.0)


def test_calendar_windows_and_statistical_boundaries():
    folds = calendar_folds.generate_folds(DAYS[0], DAYS[0] + timedelta(days=55), 14, 5, 5)
    assert len(folds) > 1
    assert all(x.train_end + timedelta(days=1) == x.test_start for x in folds)
    with pytest.raises(ValueError):
        calendar_folds.generate_folds(DAYS[0], DAYS[-1], 1, 1, 0)
    assert guardian.degradation_pct(1.0, 0.8) == pytest.approx(0.2)
    assert stats_v2.bh_fdr_qvalues([0.04, 0.01, None, 0.03]) == [0.04, 0.03, None, 0.04]
    assert stats_v2.naive_t([np.nan, None]) is None


def test_time_causality_and_selection_modes():
    market = build_market_data_matrix(sample(), field_columns={"level"})
    indicators, error = overlays.overlay_matrix_mask(
        market, [{"left": "level", "op": ">", "right": "field:level", "rightDays": 1}]
    )
    assert error is None and indicators[:, 0].tolist() == [False, True, False, True, True, True]
    st = replace(market, fields={"is_st": np.ones(market.shape)})
    args = {"exclude_st": True}
    assert not matrix_selection.build_basic_filter_mask(st, args).any()
    assert matrix_selection.build_basic_filter_mask(st, args, use_historical_st=False).all()
    for bias, expected in ((0, "passed"), (-1, "failed")):

        def check(data, bias=bias):
            return make_signal_matrix(data.shape, score=np.roll(data.close, bias, axis=0))

        result = causality.audit_matrix(
            market, check(market), check, start=str(DAYS[0]), end=str(DAYS[-1])
        )
        assert result["status"] == expected
