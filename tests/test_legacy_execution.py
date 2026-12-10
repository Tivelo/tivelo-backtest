"""Independent numerical examples; no workbench, repository or data engine."""

import json
from dataclasses import asdict, replace
from datetime import date
from hashlib import sha256
from threading import Event
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from tivelo_backtest.legacy.daily_optimization import optimize_daily_matrix
from tivelo_backtest.legacy.factor_rank import FactorRankResearchMatrixStrategy
from tivelo_backtest.legacy.panel_strategy import LegacyPolarsStrategy
from tivelo_backtest.legacy.simulator import (
    LegacySimulator,
    MatcherConfig,
    SimulationOptions,
    TradeRecord,
)
from tivelo_backtest.research.matrix import (
    build_market_data_matrix,
    build_market_matrix,
    build_market_matrix_from_signals,
    make_signal_matrix,
)
from tivelo_backtest.research.scoring import apply_matrix_selection

DAYS = [date(2025, 1, day) for day in (2, 3, 6, 7, 8, 9)]


def panel(symbols=("600001.SH",)):
    return pl.DataFrame(
        [
            dict(
                symbol=symbol,
                date=day,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=100_000.0,
                score=1.0,
                signal_limit_up=False,
                signal_limit_down=False,
            )
            for symbol in symbols
            for day, price in zip(DAYS, (10.0, 10.0, 10.0, 11.0, 11.0, 11.0), strict=True)
        ]
    )


def signals(symbol_count=1):
    return (
        pl.Series([True, False, False, False, False, False] * symbol_count),
        pl.Series([False, False, True, False, False, False] * symbol_count),
    )


def config(**overrides):
    values = dict(
        matching="open_t+1",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        initial_capital=10_000,
        max_positions=1,
    )
    values.update(overrides)
    return MatcherConfig(**values)


def matrix(frame=None, *, delay=1):
    frame = panel() if frame is None else frame
    entry, exit_ = frame["date"] == DAYS[0], frame["date"] == DAYS[2]
    return build_market_matrix(frame, entry, exit_, entry_delay_bars=delay, exit_delay_bars=delay)


def run(frame=None, *, simulator=None, delay=1, **overrides):
    return (simulator or LegacySimulator()).simulate_market_matrix(
        matrix(frame, delay=delay),
        config(**overrides),
        options=SimulationOptions(include_monte_carlo=False),
    )


@pytest.mark.parametrize(
    "commission,stamp,shares,profit",
    [
        (0, 0, 1000, 1000),
        (0.001, 0.002, 900, 861.30),
    ],
)
def test_cash_quantity_costs_and_signal_dates(commission, stamp, shares, profit):
    result = run(commission_pct=commission, stamp_tax_pct=stamp)
    (trade,) = result.trades
    assert (trade.entry_price, trade.exit_price) == (10, 11)
    assert (str(trade.entry_date), str(trade.exit_date)) == ("2025-01-03", "2025-01-07")
    assert str(trade.entry_signal_date) == "2025-01-02"
    assert str(trade.exit_signal_date) == "2025-01-06"
    assert trade.shares == shares
    assert trade.pnl_amount == pytest.approx(profit)
    assert result.equity_curve[-1]["value"] == pytest.approx(10_000 + profit)


@pytest.mark.parametrize("path", ["simulate_portfolio", "simulate_portfolio_legacy"])
def test_long_panel_entry_points_keep_same_trade_and_cash_result(path):
    entries, exits = signals()
    result = getattr(LegacySimulator(), path)(panel(), entries, exits, config())
    assert [asdict(trade) for trade in result.trades] == [asdict(trade) for trade in run().trades]
    assert result.equity_curve[-1]["value"] == 11_000


@pytest.mark.parametrize(
    "path", ["simulate_independent_candidates", "simulate_independent_candidates_legacy"]
)
def test_independent_candidate_paths_use_same_delayed_prices(path):
    entries, exits = signals()
    (trade,) = getattr(LegacySimulator(), path)(panel(), entries, exits, config()).trades
    assert (trade.entry_price, trade.exit_price, trade.duration) == (10, 11, 2)
    assert trade.pnl_pct == pytest.approx(0.1)


@pytest.mark.parametrize("column,value", [("signal_limit_up", True), ("volume", 0.0)])
def test_nontradable_entry_never_spends_cash(column, value):
    frame = panel().with_columns(
        pl.when(pl.col("date") == DAYS[1])
        .then(pl.lit(value))
        .otherwise(pl.col(column))
        .alias(column)
    )
    result = run(frame)
    assert result.trades == []
    assert result.equity_curve[-1]["value"] == 10_000


def test_limit_down_exit_is_deferred_and_keeps_original_signal():
    frame = panel().with_columns((pl.col("date") == DAYS[3]).alias("signal_limit_down"))
    result = run(frame)
    (trade,) = result.trades
    assert str(trade.exit_date) == "2025-01-08"
    assert str(trade.exit_signal_date) == "2025-01-06"
    assert trade.blocked_exit_days == 1
    assert result.equity_curve[-1]["value"] == 11_000


def test_equal_scores_with_cash_for_one_position_have_stable_symbol_order():
    frame = panel(("600002.SH", "600001.SH"))
    assert [trade.symbol for trade in run(frame).trades] == ["600001.SH"]
    assert [trade.symbol for trade in run(frame.reverse()).trades] == ["600001.SH"]


def test_polars_filter_keeps_panel_precision_and_scores_before_entry_triggers():
    frame = pl.DataFrame({
        "symbol": ["600001.SH", "600002.SH", "600003.SH"],
        "date": [DAYS[0]] * 3,
        "close": [10.00000001, 10.00000004, 11.0],
        "ext_quality": [1.0, 2.0, 3.0],
        "signal_buy": [True, True, False],
        "signal_sell": [True, False, False],
    })
    strategy = LegacyPolarsStrategy(SimpleNamespace(
        filter=lambda panel, params: pl.col("close") >= params["minimum"],
        META={"params": {"minimum": 10.00000002}, "scoring": {"ext_quality": 1.0}},
        BASIC_FILTER={"enabled": False},
        ENTRY_SIGNALS=["buy"],
        EXIT_SIGNALS=["signal_sell"],
    ), "{}")
    scored, candidate, entry, exits = strategy.evaluate(frame, {})
    assert candidate.to_list() == [False, True, True]
    assert scored["score"].to_list() == [0, 0, 100]
    assert entry.to_list() == [False, True, False]
    assert exits.to_list() == [True, False, False]


def test_prepared_legacy_factor_rank_signals_drive_next_open_fills():
    symbols = ("600001.SH", "600002.SH", "600003.SH")
    frame = panel(symbols).with_columns(
        pl.Series("amount", [3, 2, 1, 2, 2, 2, 3, 2, 3, 2, 2, 2, 1, 2, 3, 2, 2, 2]),
        pl.when(pl.col("symbol") == symbols[0])
        .then(pl.col("volume"))
        .otherwise(0.0)
        .alias("volume"),
    )
    market = build_market_data_matrix(frame, field_columns={"amount"})
    strategy = FactorRankResearchMatrixStrategy(scoring={"amount": 1.0})
    signals = strategy.compute_signals(market, {"top_rank": 1})
    assert signals.score[:3].tolist() == [[100, 100, 0], [50, 50, 50], [0, 100, 100]]
    assert signals.entry[:3].tolist() == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]
    candidates = np.ones(market.shape, dtype=bool)
    candidates[2, 1] = False
    selected = apply_matrix_selection(market, signals, candidates)
    assert selected.score[:3].tolist() == [[100, 0, 0], [0, 0, 0], [0, 0, 0]]
    np.testing.assert_array_equal(selected.exit, signals.exit)
    matched = build_market_matrix_from_signals(
        market, selected, entry_delay_bars=1, exit_delay_bars=1
    )
    result = LegacySimulator().simulate_market_matrix(
        matched, config(), options=SimulationOptions(include_monte_carlo=False)
    )
    (trade,) = result.trades
    assert trade.symbol == symbols[0]
    assert (str(trade.entry_date), str(trade.exit_date)) == ("2025-01-03", "2025-01-07")
    assert (trade.entry_signal_date, trade.exit_signal_date) == ("2025-01-02", "2025-01-06")
    assert trade.shares == 1_000
    assert result.equity_curve[-1]["value"] == 11_000


def test_standalone_robust_optimization_bounds_warmup_and_ranks_real_fills():
    dates = [date(2024, 12, 31), *(date(2025, 1, d) for d in (2, 3, 14, 16, 17, 28))]
    prices = [9.0, 10.0, 10.0, 12.0, 13.0, 13.0, 16.0]
    market = build_market_data_matrix(
        pl.DataFrame(
            {
                "symbol": ["600001.SH"] * len(dates),
                "date": dates,
                "volume": [100_000.0] * len(dates),
                **{name: prices for name in ("open", "high", "low", "close")},
            }
        )
    )
    seen = []

    class PriceThreshold:
        def required_warmup_bars(self, params):
            return 1

        def compute_signals(self, view, params):
            seen.append((view.timestamp_labels[0][:10], view.timestamp_labels[-1][:10]))
            entry = view.close >= params["minimum"]
            entry[0] = False
            return make_signal_matrix(
                view.shape, entry=entry, exit=np.zeros(view.shape, dtype=bool)
            )

    result = optimize_daily_matrix(
        market,
        PriceThreshold(),
        config(),
        start=date(2025, 1, 1),
        end=date(2025, 1, 28),
        params_meta=[{"id": "minimum", "type": "int"}],
        param_grid={"minimum": [13, 10]},
        objective="total_return",
        k_segments=2,
        min_trades_total=2,
        stage2_top_n=1,
    )
    assert seen == [
        ("2024-12-31", "2025-01-14"),
        ("2024-12-31", "2025-01-14"),
        ("2025-01-14", "2025-01-28"),
        ("2024-12-31", "2025-01-28"),
    ]
    winner, failed = result["results"]
    assert result["best_params"] == {"minimum": 10}
    assert winner["oos_values"] == [0.2, 0.21] and winner["trades_total"] == 2
    assert winner["score"] == pytest.approx(0.203)
    assert winner["is_full"]["objective_raw"] == 0.6
    assert failed["params"] == {"minimum": 13} and "未产生买入信号" in failed["error"]


def test_position_policy_context_and_legacy_fallback_are_preserved():
    seen = []

    def broken(ctx):
        seen.append(ctx)
        raise ValueError("synthetic policy failure")

    result = run(position_sizing="policy", position_policy_compute=broken)
    assert len(seen) == 1
    assert seen[0].closed_trades == ()
    assert seen[0].portfolio.cash == 10_000
    assert result.trades[0].shares == 1000
    assert result.stats["execution"]["position_policy_fallback"] == 1


def test_minutes_are_injected_once_with_explicit_asset_type():
    calls = []

    def minutes(symbols, dates, asset_type):
        calls.append((set(symbols), dates, asset_type))
        # Legacy minute payload: volume is in 100-share lots, amount is currency.
        return {
            (symbol, day): np.array([[price, price, price, price, 100, price * 10_000]])
            for symbol in symbols
            for day in dates
            for price in [10.5 if day == "2025-01-03" else 11.5]
        }

    (trade,) = run(
        simulator=LegacySimulator(minute_loader=minutes), minute_fill=True, asset_type="etf"
    ).trades
    assert calls == [({"600001.SH"}, {"2025-01-03", "2025-01-07"}, "etf")]
    assert (trade.entry_price, trade.exit_price) == (10.5, 11.5)


def test_cancelled_legacy_run_produces_no_trades():
    cancellation = Event()
    cancellation.set()
    result = LegacySimulator().simulate_market_matrix(matrix(), config(), cancel_event=cancellation)
    assert result.trades == []


def test_shared_arrays_can_be_reused_across_trials_without_mutation():
    prepared = matrix()
    before = {
        name: value.tobytes()
        for name, value in vars(prepared).items()
        if isinstance(value, np.ndarray)
    }
    for capital in (10_000, 20_000):
        result = LegacySimulator().simulate_market_matrix(
            prepared,
            config(initial_capital=capital),
            options=SimulationOptions(include_monte_carlo=False),
        )
        assert result.equity_curve[-1]["value"] == capital * 1.1
    assert before == {
        name: value.tobytes()
        for name, value in vars(prepared).items()
        if isinstance(value, np.ndarray)
    }
    with pytest.raises(ValueError, match="read-only"):
        prepared.close[0, 0] = 999


@pytest.mark.parametrize("mode", ["position", "full"])
@pytest.mark.parametrize("fill", ["close_t", "open_t+1"])
def test_rust_daily_matching_preserves_reference_results(monkeypatch, mode, fill):
    native = pytest.importorskip("tivelo_backtest._rust_match")
    name = "execute_matrix"
    implementation = getattr(native, name)
    calls = []

    def counted(*args):
        calls.append(1)
        return implementation(*args)

    monkeypatch.setattr(native, name, counted)
    symbols = tuple(f"600{i:03}.SH" for i in range(1, 8))
    market = matrix(panel(symbols))
    open_ = market.open.copy()
    high = market.high.copy()
    low = market.low.copy()
    close = market.close.copy()
    tradable = market.tradable.copy()
    up_locked = market.limit_up_locked.copy()
    down_locked = market.limit_down_locked.copy()
    score = market.score.copy()
    # Exercise suspended and invalid quotes, one-price upper limits, split price
    # scales, and a bar with only its opening quote available.
    tradable[1, 0] = 0
    open_[1, 1] = close[1, 1] = np.nan
    up_locked[1, 2] = 1
    down_locked[3, 3] = 1
    high[3, 4] = low[3, 4] = close[3, 4] = np.nan
    score[:, 5] = np.nan
    market = replace(
        market,
        open=open_,
        high=high,
        low=low,
        close=close,
        score=score,
        tradable=tradable,
        limit_up_locked=up_locked,
        limit_down_locked=down_locked,
        entry=np.ones(market.shape, dtype=np.uint8),
        entry_signal_time=np.broadcast_to(
            np.arange(market.shape[0], dtype=np.int32)[:, None] - 1, market.shape,
        ).copy(),
        price_scale=np.full(market.shape, 1.25, dtype=np.float32),
    )
    for values in vars(market).values():
        if isinstance(values, np.ndarray):
            values.flags.writeable = False
    cfg = config(entry_fill=fill, exit_fill=fill, score_min=0.05, max_positions=2)
    options = SimulationOptions(include_monte_carlo=False)

    def run_matching():
        progress = []
        engine = LegacySimulator()
        kwargs = {"progress_cb": progress.append, "cancel_event": Event(), "options": options}
        if mode == "position":
            result = engine.simulate_market_matrix(market, cfg, **kwargs)
        else:
            result = engine.simulate_independent_market_matrix(
                market, int(market.entry.sum()), cfg, **kwargs,
            )
        payload = asdict(result)
        payload["stats"].pop("statistics_ms", None)
        return payload, progress

    payload, progress = run_matching()
    assert calls
    assert payload["trades"]
    encoded = json.dumps([payload, progress], sort_keys=True, default=str).encode()
    # Output of the TSP daily MTM + accuracy baseline, excluding elapsed-time metadata.
    expected = {
        ("position", "close_t"): "8072fd65c3c7c23d5bc3186c7deb00c97659e6c99cf8768ecbf457e75dcfe36f",
        ("position", "open_t+1"): "e6dc5bfa9e2221cadc5ef145f667396bfaa16551c55964c0037ba4913985b8aa",
        ("full", "close_t"): "fa0b5b0e26833a2c9ab72901e216abeb317efed9d0e3858d26aadafb9647c276",
        ("full", "open_t+1"): "d4e28ea5737d3c7e0111f7323b8496b3376c0b67b0e7cff3857cb595124c8db2",
    }
    assert sha256(encoded).hexdigest() == expected[mode, fill]


def test_native_per_symbol_next_open_stays_within_each_symbol():
    frame = panel(("600001.SH", "600002.SH"))
    entries, exits = signals(2)
    result = LegacySimulator().simulate(frame, entries, exits, config())
    assert [(row.symbol, row.entry_date, row.exit_date) for row in result.trades] == [
        ("600001.SH", DAYS[1], DAYS[3]),
        ("600002.SH", DAYS[1], DAYS[3]),
    ]


@pytest.mark.parametrize("matching", ["close_t", "open_t+1"])
def test_independent_multi_day_overlapping_candidates_match_daily_mtm(matching):
    """Overlapping N-day holds must not compound N-day returns once per exit day."""
    n_days = 20
    all_days = [date(2025, 1, 1 + i) for i in range(n_days)]
    rows = []
    for i, day in enumerate(all_days):
        px = 10.0 * (1.01**i)
        rows.append(
            {
                "symbol": "600001.SH",
                "date": day,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": 100_000.0,
                "signal_limit_up": False,
                "signal_limit_down": False,
            }
        )
    frame = pl.DataFrame(rows)
    entries = pl.Series([i < 15 for i in range(n_days)])
    exits = pl.Series([False] * n_days)
    cfg = MatcherConfig(
        matching=matching,
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        max_hold_days=5,
    )

    matrix_res = LegacySimulator().simulate_independent_candidates(frame, entries, exits, cfg)
    legacy_res = LegacySimulator().simulate_independent_candidates_legacy(frame, entries, exits, cfg)

    expected_upper = (1.01**19) - 1.0 + 1e-4
    expected_lower = ((1.01**16) - 1.0 - 1e-4) if matching == "open_t+1" else ((1.01**18) - 1.0 - 1e-4)
    assert expected_lower <= matrix_res.stats["total_return"] <= expected_upper
    assert matrix_res.stats["annual_return"] is not None
    assert matrix_res.stats["total_return"] == pytest.approx(
        legacy_res.stats["total_return"], rel=1e-4, abs=1e-4
    )
    assert matrix_res.equity_curve == legacy_res.equity_curve


def test_independent_captures_intra_hold_drawdown():
    """Full mode equity curve marks active positions daily instead of only on exit dates."""
    days = [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)]
    closes = [10.0, 9.0, 9.5, 10.5]
    frame = pl.DataFrame(
        [
            {
                "symbol": "600001.SH",
                "date": day,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": 100_000.0,
                "signal_limit_up": False,
                "signal_limit_down": False,
            }
            for day, px in zip(days, closes, strict=True)
        ]
    )
    entries = pl.Series([True, False, False, False])
    exits = pl.Series([False, False, False, False])
    cfg = MatcherConfig(
        matching="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        max_hold_days=3,
    )
    res = LegacySimulator().simulate_independent_candidates(frame, entries, exits, cfg)
    assert res.stats["total_return"] == pytest.approx(0.05, abs=1e-4)
    assert res.stats["max_drawdown"] == pytest.approx(-0.10, abs=1e-4)


def test_calc_independent_candidate_result_fallback_normalizes_duration():
    """Direct trades-only calls must attribute multi-day pnl across holding duration."""
    from datetime import timedelta

    base = date(2025, 1, 1)
    trades = [
        TradeRecord(
            symbol="600001.SH",
            entry_date=base + timedelta(days=i),
            exit_date=base + timedelta(days=i + 5),
            entry_price=10.0,
            exit_price=10.2,
            pnl_pct=0.02,
            duration=5,
            exit_reason="max_hold",
        )
        for i in range(30)
    ]
    res = LegacySimulator._calc_independent_candidate_result(
        trades, 30, {}, options=SimulationOptions(include_monte_carlo=False)
    )
    assert 0.12 <= res.stats["total_return"] <= 0.17


@pytest.mark.parametrize(
    "method",
    [
        "simulate_portfolio",
        "simulate_portfolio_legacy",
        "simulate_independent_candidates",
        "simulate_independent_candidates_legacy",
    ],
)
def test_gap_up_open_take_profit_beats_intraday_low_stop_loss(method):
    """开盘跳空直接高过止盈线时, 09:30 已止盈成交, 不得再被同一根 K 线盘中下探止损线抢跑。"""
    days = DAYS[:4]
    frame = pl.DataFrame([
        dict(
            symbol="600001.SH",
            date=days[0],
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=100_000.0,
            score=1.0,
            signal_limit_up=False,
            signal_limit_down=False,
        ),
        dict(
            symbol="600001.SH",
            date=days[1],
            open=11.0,
            high=11.2,
            low=9.0,
            close=9.2,
            volume=100_000.0,
            score=1.0,
            signal_limit_up=False,
            signal_limit_down=False,
        ),
        dict(
            symbol="600001.SH",
            date=days[2],
            open=9.2,
            high=9.3,
            low=9.1,
            close=9.2,
            volume=100_000.0,
            score=1.0,
            signal_limit_up=False,
            signal_limit_down=False,
        ),
    ])
    entries = pl.Series([True, False, False])
    exits = pl.Series([False, False, False])
    cfg = MatcherConfig(
        matching="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        take_profit_pct=0.06,
        stop_loss_pct=0.05,
        initial_capital=10_000,
        max_positions=1,
    )
    res = getattr(LegacySimulator(), method)(frame, entries, exits, cfg)
    (trade,) = res.trades
    assert trade.exit_reason == "take_profit"
    assert trade.exit_price == pytest.approx(11.0)


@pytest.mark.parametrize("method", ["simulate_portfolio", "simulate_independent_candidates"])
def test_trailing_take_profit_floor_at_entry_and_gap_down_attribution(method):
    """移动止盈保底在成本价之上, 且跳空直接击穿硬止损线时归因为 stop_loss。"""
    days = DAYS[:4]
    frame_floor = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=10.0, high=10.0, low=10.0, close=10.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=10.1, high=10.5, low=10.05, close=10.3, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=10.2, high=10.2, low=9.98, close=10.1, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[3], open=10.1, high=10.1, low=10.0, close=10.1, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    entries = pl.Series([True, False, False, False])
    exits = pl.Series([False, False, False, False])
    res_a = getattr(LegacySimulator(), method)(
        frame_floor,
        entries,
        exits,
        MatcherConfig(
            matching="close_t",
            commission_pct=0,
            stamp_tax_pct=0,
            slippage_bps=0,
            trailing_take_profit_activate_pct=0.05,
            trailing_take_profit_drawdown_pct=0.05,
            initial_capital=10_000,
            max_positions=1,
        ),
    )
    (trade_a,) = res_a.trades
    assert trade_a.exit_reason == "trailing_take_profit"
    assert trade_a.exit_price == pytest.approx(10.0)

    frame_gap = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=10.0, high=10.0, low=10.0, close=10.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=10.2, high=11.0, low=10.2, close=10.8, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=9.4, high=9.5, low=9.3, close=9.4, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[3], open=9.4, high=9.4, low=9.4, close=9.4, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    res_b = getattr(LegacySimulator(), method)(
        frame_gap,
        entries,
        exits,
        MatcherConfig(
            matching="close_t",
            commission_pct=0,
            stamp_tax_pct=0,
            slippage_bps=0,
            stop_loss_pct=0.05,
            trailing_take_profit_activate_pct=0.05,
            trailing_take_profit_drawdown_pct=0.03,
            initial_capital=10_000,
            max_positions=1,
        ),
    )
    (trade_b,) = res_b.trades
    assert trade_b.exit_reason == "stop_loss"
    assert trade_b.exit_price == pytest.approx(9.4)


@pytest.mark.parametrize("method", ["simulate_portfolio", "simulate_portfolio_legacy"])
@pytest.mark.parametrize("scenario", ["close_exit", "intraday_stop"])
def test_open_entry_cannot_spend_same_day_close_exit_slot_or_cash(method, scenario):
    """open_t+1 09:30 开盘买入, 不得提前动用当天盘中/15:00 收盘才卖出腾出的槽位和现金。"""
    days = DAYS[:5]
    rows = []
    for sym, price_d2_low, price_d2_close in (
        ("600001.SH", 9.0 if scenario == "intraday_stop" else 10.0, 10.2),
        ("600002.SH", 10.0, 10.0),
    ):
        for i, d in enumerate(days):
            low = price_d2_low if (sym == "600001.SH" and i == 2) else 10.0
            close = price_d2_close if (sym == "600001.SH" and i == 2) else 10.0
            rows.append(
                dict(
                    symbol=sym,
                    date=d,
                    open=10.0,
                    high=10.2,
                    low=low,
                    close=close,
                    volume=100_000.0,
                    score=10.0,
                    signal_limit_up=False,
                    signal_limit_down=False,
                )
            )
    frame = pl.DataFrame(rows).sort(["symbol", "date"])
    entries = pl.Series(
        [
            (r["symbol"] == "600001.SH" and r["date"] == days[0])
            or (r["symbol"] == "600002.SH" and r["date"] in (days[1], days[2]))
            for r in frame.select(["symbol", "date"]).iter_rows(named=True)
        ]
    )
    exits = pl.Series(
        [
            scenario == "close_exit" and r["symbol"] == "600001.SH" and r["date"] == days[2]
            for r in frame.select(["symbol", "date"]).iter_rows(named=True)
        ]
    )
    cfg = MatcherConfig(
        entry_fill="open_t+1",
        exit_fill="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        stop_loss_pct=0.05 if scenario == "intraday_stop" else None,
        initial_capital=10_000,
        max_positions=1,
    )
    res = getattr(LegacySimulator(), method)(frame, entries, exits, cfg)
    assert len(res.trades) == 2
    t1, t2 = res.trades
    assert t1.symbol == "600001.SH" and str(t1.exit_date) == str(days[2])
    assert res.stats["execution"]["buy_no_slot"] >= 1
    assert t2.symbol == "600002.SH" and str(t2.entry_date) == str(days[3])


@pytest.mark.parametrize("method", ["simulate_portfolio", "simulate_portfolio_legacy"])
def test_open_entry_respects_t_plus_1_when_close_exit_signal_same_day(method):
    """09:30 开盘新买仓位即使当日收盘触发 exit 信号/max_hold/低点止损, 也必须严格遵守 T+1 不在当日卖出。"""
    days = DAYS[:4]
    frame = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=10.0, high=10.0, low=10.0, close=10.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=10.0, high=10.2, low=8.5, close=9.8, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=9.8, high=10.1, low=9.8, close=10.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[3], open=10.0, high=10.0, low=10.0, close=10.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    entries = pl.Series([True, False, False, False])
    exits = pl.Series([False, True, False, False])
    cfg = MatcherConfig(
        entry_fill="open_t+1",
        exit_fill="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        stop_loss_pct=0.05,
        max_hold_days=1,
        initial_capital=10_000,
        max_positions=1,
    )
    (trade,) = getattr(LegacySimulator(), method)(frame, entries, exits, cfg).trades
    assert str(trade.entry_date) == str(days[1])
    assert str(trade.exit_date) == str(days[2])


def test_entry_post_high_prevents_pre_entry_high_from_inflating_trailing_peak():
    """分钟策略入场仅将触发分钟之后的最高价记入峰值, 消除早盘冲高前视。"""
    days = DAYS[:4]
    frame = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=10.8, high=11.0, low=9.9, close=10.1, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=10.2, high=10.2, low=10.15, close=10.2, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=10.2, high=10.4, low=10.2, close=10.3, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[3], open=10.3, high=10.3, low=10.3, close=10.3, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    market = build_market_data_matrix(frame)
    shape = market.shape
    entry = np.zeros(shape, dtype=np.uint8)
    entry[0, 0] = 1
    override = np.full(shape, np.nan, dtype=np.float32)
    override[0, 0] = 10.0
    post_high = np.full(shape, np.nan, dtype=np.float32)
    post_high[0, 0] = 10.2
    signals = make_signal_matrix(shape, entry=entry, score=np.ones(shape, dtype=np.float32))
    cfg = MatcherConfig(
        matching="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        trailing_take_profit_activate_pct=0.05,
        trailing_take_profit_drawdown_pct=0.03,
        max_hold_days=2,
        initial_capital=10_000,
        max_positions=1,
    )

    m_with = build_market_matrix_from_signals(
        market, signals, entry_delay_bars=0, exit_delay_bars=0, entry_price_override=override, entry_post_high=post_high
    )
    m_legacy = build_market_matrix_from_signals(
        market, signals, entry_delay_bars=0, exit_delay_bars=0, entry_price_override=override
    )
    for runner in (
        lambda mat: LegacySimulator().simulate_market_matrix(mat, cfg, options=SimulationOptions(include_monte_carlo=False)),
        lambda mat: LegacySimulator().simulate_independent_market_matrix(mat, 1, cfg, options=SimulationOptions(include_monte_carlo=False)),
    ):
        (trade_ok,) = runner(m_with).trades
        assert trade_ok.exit_reason == "max_hold"
        assert trade_ok.exit_price == pytest.approx(10.3)

        (trade_old,) = runner(m_legacy).trades
        assert trade_old.exit_reason == "trailing_take_profit"
        assert str(trade_old.exit_date) == str(days[1])


@pytest.mark.parametrize("method", ["simulate_portfolio", "simulate_independent_candidates"])
def test_hold_limit_up_and_close_take_profit_are_causal(method):
    """涨停锁仓 + 收盘止盈组合无未来函数且两路径一致。"""
    days = DAYS[:4]
    frame_one_price = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=10.0, high=10.0, low=10.0, close=10.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=11.0, high=11.0, low=11.0, close=11.0, volume=100_000.0, score=1.0, signal_limit_up=True, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=11.5, high=11.5, low=11.0, close=11.2, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[3], open=11.2, high=11.2, low=11.2, close=11.2, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    entries = pl.Series([True, False, False, False])
    exits = pl.Series([False, False, False, False])
    (t1,) = getattr(LegacySimulator(), method)(
        frame_one_price,
        entries,
        exits,
        MatcherConfig(
            matching="close_t",
            commission_pct=0,
            stamp_tax_pct=0,
            slippage_bps=0,
            take_profit_pct=0.05,
            hold_limit_up=True,
            take_profit_mode="intraday",
            initial_capital=10_000,
            max_positions=1,
        ),
    ).trades
    assert str(t1.exit_date) == str(days[2])
    assert t1.exit_price == pytest.approx(11.5)

    frame_close_tp = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=10.0, high=10.0, low=10.0, close=10.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=10.1, high=10.8, low=10.0, close=10.2, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=10.3, high=11.22, low=10.2, close=11.22, volume=100_000.0, score=1.0, signal_limit_up=True, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[3], open=11.3, high=11.6, low=11.0, close=11.1, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    (t2,) = getattr(LegacySimulator(), method)(
        frame_close_tp,
        entries,
        exits,
        MatcherConfig(
            matching="close_t",
            commission_pct=0,
            stamp_tax_pct=0,
            slippage_bps=0,
            take_profit_pct=0.05,
            max_hold_days=1,
            hold_limit_up=True,
            take_profit_mode="close",
            initial_capital=10_000,
            max_positions=1,
        ),
    ).trades
    assert str(t2.exit_date) == str(days[1])
    assert t2.exit_reason == "max_hold"

    (t3,) = getattr(LegacySimulator(), method)(
        frame_close_tp,
        entries,
        exits,
        MatcherConfig(
            matching="close_t",
            commission_pct=0,
            stamp_tax_pct=0,
            slippage_bps=0,
            take_profit_pct=0.05,
            max_hold_days=2,
            hold_limit_up=True,
            take_profit_mode="close",
            initial_capital=10_000,
            max_positions=1,
        ),
    ).trades
    assert str(t3.exit_date) == str(days[3])
    assert t3.exit_reason == "take_profit"
    assert t3.exit_price == pytest.approx(11.1)
    assert t3.blocked_exit_days == 0


@pytest.mark.parametrize("basis", ["qfq", "hfq", "dynamic"])
@pytest.mark.parametrize("runner_name", ["portfolio", "independent"])
def test_accuracy_fixes_hold_limit_up_and_close_tp_across_price_scale_split(basis, runner_name):
    """前复权/后复权/动态复权缩放因子在持仓期除权翻倍时, 涨停锁仓+收盘止盈+盈亏归因一致。"""
    days = DAYS[:4]
    if basis == "qfq":
        scales = [1.0, 1.0, 1.0, 1.0]
        raw_prices = [10.0, 11.0, 11.5, 11.5]
        dtype = np.float32
        scale_arr = None
    elif basis == "hfq":
        scales = [1.0, 2.0, 2.0, 2.0]
        raw_prices = [20.0, 11.0, 11.5, 11.5]
        dtype = np.float32
        scale_arr = np.asarray(scales, dtype=np.float32)[:, None]
    else:
        scales = [1.5, 3.0, 3.0, 3.0]
        raw_prices = [20.0, 11.0, 11.5, 11.5]
        dtype = np.float64
        scale_arr = np.asarray(scales, dtype=np.float32)[:, None]

    adj_prices = [r * s for r, s in zip(raw_prices, scales, strict=True)]
    frame = pl.DataFrame([
        dict(
            symbol="600001.SH",
            date=days[0],
            open=adj_prices[0],
            high=adj_prices[0],
            low=adj_prices[0],
            close=adj_prices[0],
            volume=100_000.0,
            score=1.0,
            signal_limit_up=False,
            signal_limit_down=False,
        ),
        dict(
            symbol="600001.SH",
            date=days[1],
            open=adj_prices[1],
            high=adj_prices[1],
            low=adj_prices[1],
            close=adj_prices[1],
            volume=100_000.0,
            score=1.0,
            signal_limit_up=True,
            signal_limit_down=False,
        ),
        dict(
            symbol="600001.SH",
            date=days[2],
            open=adj_prices[2] * 0.99,
            high=adj_prices[2] * 1.01,
            low=adj_prices[2] * 0.98,
            close=adj_prices[2],
            volume=100_000.0,
            score=1.0,
            signal_limit_up=False,
            signal_limit_down=False,
        ),
        dict(
            symbol="600001.SH",
            date=days[3],
            open=adj_prices[3],
            high=adj_prices[3],
            low=adj_prices[3],
            close=adj_prices[3],
            volume=100_000.0,
            score=1.0,
            signal_limit_up=False,
            signal_limit_down=False,
        ),
    ])
    market = build_market_data_matrix(frame)
    entry_arr = np.asarray([[1], [0], [0], [0]], dtype=np.uint8)
    exit_arr = np.asarray([[0], [0], [0], [0]], dtype=np.uint8)
    score_arr = np.ones((4, 1), dtype=np.float32)
    codes = np.zeros((4, 1), dtype=np.int16)
    for arr in (entry_arr, exit_arr, score_arr, codes):
        arr.setflags(write=False)
    signals = make_signal_matrix(
        (4, 1),
        entry=entry_arr,
        exit=exit_arr,
        score=score_arr,
        entry_signal_code=codes,
        exit_signal_code=codes,
    )
    mat = build_market_matrix_from_signals(market, signals, entry_delay_bars=0, exit_delay_bars=0)
    if scale_arr is not None:
        scale_arr.setflags(write=False)
        o = np.asarray([adj_prices[0], adj_prices[1], adj_prices[2] * 0.99, adj_prices[3]], dtype=dtype)[:, None]
        h = np.asarray([adj_prices[0], adj_prices[1], adj_prices[2] * 1.01, adj_prices[3]], dtype=dtype)[:, None]
        lo = np.asarray([adj_prices[0], adj_prices[1], adj_prices[2] * 0.98, adj_prices[3]], dtype=dtype)[:, None]
        c = np.asarray(adj_prices, dtype=dtype)[:, None]
        for arr in (o, h, lo, c):
            arr.setflags(write=False)
        mat = replace(mat, open=o, high=h, low=lo, close=c, price_scale=scale_arr)

    cfg = MatcherConfig(
        matching="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        take_profit_pct=0.05,
        max_hold_days=1,
        hold_limit_up=True,
        take_profit_mode="close",
        initial_capital=100_000,
        max_positions=1,
    )
    sim = LegacySimulator()
    opts = SimulationOptions(include_monte_carlo=False)
    res = (
        sim.simulate_market_matrix(mat, cfg, options=opts)
        if runner_name == "portfolio"
        else sim.simulate_independent_market_matrix(mat, 1, cfg, options=opts)
    )
    (trade,) = res.trades
    assert str(trade.exit_date) == str(days[2])
    assert trade.exit_reason == "take_profit"
    assert trade.blocked_exit_days == 0
    assert trade.entry_price == pytest.approx(raw_prices[0], abs=1e-3)
    assert trade.exit_price == pytest.approx(raw_prices[2], abs=1e-3)
    assert trade.pnl_pct == pytest.approx(0.15, abs=1e-4)


def test_entry_post_high_preserves_trailing_accuracy_under_price_scale():
    """带 price_scale(hfq/dynamic) 时, entry_post_high 与实盘原始成交价口径一致且过滤买前冲高。"""
    days = DAYS[:3]
    scale_arr = np.asarray([[2.0], [2.0], [2.0]], dtype=np.float32)
    scale_arr.setflags(write=False)
    frame = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=21.6, high=22.0, low=19.8, close=20.2, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=20.5, high=20.8, low=20.4, close=20.6, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=20.6, high=20.7, low=20.5, close=20.6, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    market = build_market_data_matrix(frame)
    entry_arr = np.asarray([[1], [0], [0]], dtype=np.uint8)
    exit_arr = np.asarray([[0], [0], [0]], dtype=np.uint8)
    score_arr = np.ones((3, 1), dtype=np.float32)
    codes = np.zeros((3, 1), dtype=np.int16)
    override = np.full((3, 1), np.nan, dtype=np.float32)
    override[0, 0] = 20.0
    post_high = np.full((3, 1), np.nan, dtype=np.float32)
    post_high[0, 0] = 20.6
    for arr in (entry_arr, exit_arr, score_arr, codes, override, post_high):
        arr.setflags(write=False)
    signals = make_signal_matrix(
        (3, 1), entry=entry_arr, exit=exit_arr, score=score_arr, entry_signal_code=codes, exit_signal_code=codes,
    )
    mat = build_market_matrix_from_signals(
        market, signals, entry_delay_bars=0, exit_delay_bars=0, entry_price_override=override, entry_post_high=post_high,
    )
    mat = replace(mat, price_scale=scale_arr)
    cfg = MatcherConfig(
        matching="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        trailing_take_profit_activate_pct=0.05,
        trailing_take_profit_drawdown_pct=0.03,
        max_hold_days=2,
        initial_capital=100_000,
        max_positions=1,
    )
    for res in (
        LegacySimulator().simulate_market_matrix(mat, cfg, options=SimulationOptions(include_monte_carlo=False)),
        LegacySimulator().simulate_independent_market_matrix(mat, 1, cfg, options=SimulationOptions(include_monte_carlo=False)),
    ):
        (trade,) = res.trades
        assert trade.exit_reason == "max_hold"
        assert trade.entry_price == pytest.approx(10.0)
        assert trade.exit_price == pytest.approx(10.3)


@pytest.mark.parametrize(
    "method",
    [
        "simulate",
        "simulate_portfolio",
        "simulate_portfolio_legacy",
        "simulate_independent_candidates",
        "simulate_independent_candidates_legacy",
    ],
)
def test_open_t_fills_same_day_open_across_all_paths(method):
    days = DAYS[:3]
    frame = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=12.0, high=12.5, low=11.5, close=13.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=14.0, high=14.5, low=13.5, close=15.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=15.0, high=15.0, low=15.0, close=15.0, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    entries = pl.Series([True, False, False])
    exits = pl.Series([False, True, False])
    cfg = MatcherConfig(
        entry_fill="open_t",
        exit_fill="open_t+1",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        initial_capital=10_000,
        max_positions=1,
    )
    (trade,) = getattr(LegacySimulator(), method)(frame, entries, exits, cfg).trades
    assert str(trade.entry_date) == str(days[0])
    assert trade.entry_price == pytest.approx(12.0)
    assert str(trade.exit_date) == str(days[2])
    assert trade.exit_price == pytest.approx(15.0)


@pytest.mark.parametrize("with_nan", [False, True])
def test_score_descending_false_prefers_lowest_score(with_nan):
    days = DAYS[:3]
    rows = []
    for sym, score in (("600001.SH", 30.0), ("600002.SH", 5.0), ("600003.SH", 20.0)):
        for day, price in zip(days, (10.0, 11.0, 11.0), strict=True):
            rows.append(
                dict(
                    symbol=sym,
                    date=day,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=100_000.0,
                    score=score,
                    signal_limit_up=False,
                    signal_limit_down=False,
                )
            )
    frame = pl.DataFrame(rows)
    entries = pl.Series([d == days[0] for d in frame["date"]])
    exits = pl.Series([d == days[1] for d in frame["date"]])
    cfg = MatcherConfig(
        matching="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        score_descending=False,
        initial_capital=10_000,
        max_positions=1,
    )
    if with_nan:
        mat = build_market_matrix(frame, entries, exits, entry_delay_bars=0, exit_delay_bars=0)
        score_arr = mat.score.copy()
        score_arr[:, 2] = np.nan
        score_arr.flags.writeable = False
        mat = replace(mat, score=score_arr)
        (trade,) = LegacySimulator().simulate_market_matrix(
            mat, cfg, options=SimulationOptions(include_monte_carlo=False)
        ).trades
    else:
        (trade,) = LegacySimulator().simulate_portfolio(frame, entries, exits, cfg).trades
    assert trade.symbol == "600002.SH"


def test_opening_exit_blocked_skips_terminal_settlement_and_tracks_open_position_at_end():
    days = DAYS[:3]
    frame = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=10.0, high=10.5, low=9.8, close=10.2, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=10.2, high=10.3, low=10.0, close=10.1, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=9.1, high=9.5, low=9.1, close=9.1, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    market = build_market_data_matrix(frame)
    entry = np.asarray([[1], [0], [0]], dtype=np.uint8)
    exit_ = np.asarray([[0], [0], [0]], dtype=np.uint8)
    override = np.full((3, 1), np.nan, dtype=np.float32)
    override[0, 0] = 10.0
    blocked = np.asarray([[False], [True], [True]], dtype=bool)
    signals = make_signal_matrix((3, 1), entry=entry, exit=exit_, score=np.ones((3, 1), dtype=np.float32))
    mat = replace(
        build_market_matrix_from_signals(
            market, signals, entry_delay_bars=0, exit_delay_bars=1, entry_price_override=override
        ),
        opening_exit_blocked=blocked,
    )
    cfg = MatcherConfig(
        entry_fill="open_t",
        exit_fill="open_t+1",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        initial_capital=10_000,
        max_positions=1,
    )
    port = LegacySimulator().simulate_market_matrix(mat, cfg, options=SimulationOptions(include_monte_carlo=False))
    assert port.trades == []
    assert port.stats["terminal_settlement_count"] == 0
    assert port.stats["execution"]["sell_limit_down"] >= 1

    ind = LegacySimulator().simulate_independent_market_matrix(mat, 1, cfg, options=SimulationOptions(include_monte_carlo=False))
    assert ind.trades == []
    assert ind.stats["execution"]["open_position_at_end"] == 1


def test_refines_daily_fill_keeps_close_t_and_open_t_fixed_when_minute_fill_enabled():
    days = DAYS[:3]
    frame = pl.DataFrame([
        dict(symbol="600001.SH", date=days[0], open=10.0, high=10.5, low=9.9, close=10.2, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[1], open=10.5, high=10.8, low=10.4, close=10.6, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
        dict(symbol="600001.SH", date=days[2], open=10.7, high=10.9, low=10.6, close=10.8, volume=100_000.0, score=1.0, signal_limit_up=False, signal_limit_down=False),
    ])
    entries = pl.Series([True, False, False])
    exits = pl.Series([False, True, False])

    def minutes(symbols, dates, asset_type):
        return {
            (symbol, day): np.array([[99.0, 99.0, 99.0, 99.0, 100, 99.0 * 10_000]])
            for symbol in symbols
            for day in dates
        }

    cfg = MatcherConfig(
        entry_fill="open_t",
        exit_fill="close_t",
        commission_pct=0,
        stamp_tax_pct=0,
        slippage_bps=0,
        minute_fill=True,
        initial_capital=10_000,
        max_positions=1,
    )
    (trade,) = LegacySimulator(minute_loader=minutes).simulate_portfolio(frame, entries, exits, cfg).trades
    assert (trade.entry_price, trade.exit_price) == (10.0, 10.6)


@pytest.mark.parametrize(("count", "expected"), [(1, -0.1), (3, -0.271)])
@pytest.mark.parametrize("include_curves", [True, False])
def test_initial_losses_count_towards_drawdown(count, expected, include_curves):
    trades = [
        TradeRecord("600001.SH", DAYS[0], day, 10, 9, -0.1, 1, "signal")
        for day in DAYS[1 : count + 1]
    ]
    result = LegacySimulator._calc_independent_candidate_result(
        trades, count, {}, options=SimulationOptions(include_curves=include_curves)
    )
    assert result.stats["max_drawdown"] == expected
    if include_curves:
        assert result.drawdown_curve[-1]["value"] == expected
    if count == 3:
        assert result.stats["mc_maxdd_p50"] == result.stats["mc_maxdd_p95"] == expected
