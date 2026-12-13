"""Scheduled opening orders must be independent of the rest of that day's bar."""

from datetime import date

import polars as pl
import pytest

from tivelo_backtest.legacy.minute_replay import MinuteReplayHit, prepare_minute_match
from tivelo_backtest.legacy.simulator import LegacySimulator, MatcherConfig, SimulationOptions

DAYS = [date(2025, 1, i) for i in (6, 7, 8, 9)]


def quotes(symbol="A", *, sealed=False, day_one=(10.1, 10.2, 10.0, 10.1), locked=False):
    first = 11.0 if sealed else 10.0
    return pl.DataFrame(
        {
            "symbol": [symbol] * 4,
            "date": DAYS,
            "open": [10.0, day_one[0], 9.8, 9.9],
            "high": [first, day_one[1], 9.9, 10.0],
            "low": [10.0, day_one[2], 9.7, 9.8],
            "close": [first, day_one[3], 9.8, 9.9],
            "volume": [10000.0] * 4,
            "signal_limit_up": [sealed, False, False, False],
            "signal_limit_down": [False, locked, False, False],
        }
    )


def hit(day=0, symbol="A"):
    return MinuteReplayHit(DAYS[day], symbol, 10.0, "09:36", 1.0, 10.0)


def simulate(mode, frame, *, hits=None, sealed=False, rules=None, **overrides):
    matched = prepare_minute_match(
        frame,
        hits or [hit()],
        next_open_exit=True,
        checked_intraday=True,
        exit_on_entry_seal=sealed,
        **(dict(limit_for=rules) if rules else {}),
    )
    config = MatcherConfig(
        entry_fill="close_t",
        exit_fill="open_t+1",
        max_positions=1,
        fees_pct=0.0,
        slippage_bps=0.0,
        **overrides,
    )
    sim = LegacySimulator()
    options = SimulationOptions(include_monte_carlo=False)
    if mode == "full":
        return sim.simulate_independent_market_matrix(
            matched.market, matched.candidate_count, config, options=options
        )
    return sim.simulate_market_matrix(matched.market, config, options=options)


@pytest.mark.parametrize("mode", ["position", "full"])
@pytest.mark.parametrize("sealed", [False, True])
@pytest.mark.parametrize(
    "risk,bar",
    [
        (dict(take_profit_pct=0.03), (10.1, 10.6, 10.0, 10.2)),
        (dict(stop_loss_pct=0.03), (10.1, 10.2, 9.6, 10.0)),
        (dict(trailing_stop_pct=0.03), (10.1, 10.2, 9.6, 10.0)),
        (dict(take_profit_pct=0.03, take_profit_mode="close"), (10.1, 10.6, 10.0, 10.5)),
    ],
)
def test_scheduled_open_precedes_later_risk(mode, sealed, risk, bar):
    config = dict(sealed=sealed, max_hold_days=2 if sealed else 1, **risk)
    (base,) = simulate(mode, quotes(sealed=sealed), **config).trades
    (changed,) = simulate(mode, quotes(sealed=sealed, day_one=bar), **config).trades
    assert (str(base.exit_date), base.exit_price, base.exit_reason) == (
        DAYS[1].isoformat(),
        10.1,
        "signal" if sealed else "max_hold",
    )
    assert changed == base


@pytest.mark.parametrize("mode", ["position", "full"])
@pytest.mark.parametrize("opening,price", [(10.1, 9.7), (9.5, 9.5)])
def test_unscheduled_stop_still_fills(mode, opening, price):
    frame = quotes(day_one=(opening, 10.2, 9.4, 10.0))
    (trade,) = simulate(mode, frame, max_hold_days=2, stop_loss_pct=0.03).trades
    assert (str(trade.exit_date), trade.exit_price, trade.exit_reason) == (
        DAYS[1].isoformat(),
        price,
        "stop_loss",
    )


@pytest.mark.parametrize(
    "hold,opening,expected", [(2, 10.1, ["A"]), (1, 10.1, ["A", "B"]), (2, 9.5, ["A", "B"])]
)
def test_minute_entry_cannot_spend_later_risk_proceeds(hold, opening, expected):
    frame = pl.concat([quotes(day_one=(opening, 10.2, 9.4, 10.0)), quotes("B")])
    result = simulate(
        "position",
        frame,
        hits=[hit(), hit(1, "B")],
        max_hold_days=hold,
        stop_loss_pct=0.03,
    )
    assert [trade.symbol for trade in result.trades] == expected


@pytest.mark.parametrize("mode", ["position", "full"])
def test_no_forced_fill_when_last_open_is_blocked(mode):
    frame = quotes(day_one=(9.0, 9.0, 9.0, 9.0), locked=True).head(2)
    result = simulate(mode, frame, max_hold_days=1, stop_loss_pct=0.03)
    assert not result.trades
    assert result.stats["execution"]["sell_limit_down"] == 1


def test_simple_panel_does_not_use_close_to_sell_at_open():
    sim = LegacySimulator()
    config = MatcherConfig(
        entry_fill="close_t",
        exit_fill="open_t+1",
        max_hold_days=2,
        stop_loss_pct=0.03,
    )
    entries = pl.Series([True, False, False, False])
    frame = quotes(day_one=(10.1, 10.2, 9.4, 9.5))
    (trade,) = sim.simulate(frame, entries, None, config).trades
    assert (str(trade.exit_date), trade.exit_price, trade.exit_reason) == (
        DAYS[2].isoformat(),
        9.8,
        "max_hold",
    )
    config.exit_fill = "close_t"
    (trade,) = sim.simulate(frame, entries, None, config).trades
    assert (str(trade.exit_date), trade.exit_price, trade.exit_reason) == (
        DAYS[1].isoformat(),
        9.5,
        "stop_loss",
    )


@pytest.mark.parametrize("mode", ["position", "full"])
@pytest.mark.parametrize("locked", [True, False])
@pytest.mark.parametrize("hold,reason", [(1, "max_hold"), (2, "stop_loss")])
def test_floor_open_waits_for_next_sellable_open(mode, locked, hold, reason):
    path = (9.0, 9.0, 9.0, 9.0) if locked else (9.0, 9.5, 9.0, 9.2)
    frame = quotes(day_one=path, locked=locked)
    result = simulate(
        mode,
        frame,
        rules=lambda *_: 0.10,
        max_hold_days=hold,
        stop_loss_pct=0.03,
    )
    (trade,) = result.trades
    assert (str(trade.exit_date), trade.exit_price, trade.exit_reason) == (
        DAYS[2].isoformat(),
        9.8,
        reason,
    )
    assert str(trade.exit_signal_date) == DAYS[1].isoformat()
    assert trade.blocked_exit_days == 1
    assert result.stats["execution"]["sell_limit_down"] == 1


@pytest.mark.parametrize("mode", ["position", "full"])
def test_opening_rule_uses_host_limit_and_prior_name(mode):
    frame = quotes(day_one=(9.0, 9.4, 9.0, 9.3)).with_columns(
        pl.Series("name", ["old", "new", "new", "new"])
    )
    calls = []

    def limit(symbol, day, name):
        calls.append((symbol, day, name))
        return 0.2 if name == "old" else 0.1

    (trade,) = simulate(mode, frame, rules=limit, max_hold_days=1).trades
    assert calls[0] == ("A", DAYS[1], "old")
    assert (str(trade.exit_date), trade.exit_price) == (DAYS[1].isoformat(), 9.0)


@pytest.mark.parametrize("mode", ["position", "full"])
def test_adjusted_opening_limit_uses_current_scale(mode):
    frame = quotes(day_one=(9.0, 9.4, 9.0, 9.3)).with_columns(
        pl.Series("raw_open", [10.0, 4.5, 4.9, 4.95])
    )
    (trade,) = simulate(mode, frame, rules=lambda *_: 0.10, max_hold_days=1).trades
    assert (str(trade.exit_date), trade.exit_price) == (DAYS[2].isoformat(), 9.8)


def test_minute_position_policy_sees_only_completed_closes():
    from tivelo_backtest.legacy.position_sizing import PositionSizingResult

    observed = []

    def sizing(ctx):
        observed.append(ctx.recent_returns["A"])
        return PositionSizingResult(weights=[1.0])

    simulate(
        "position",
        quotes(),
        hits=[hit(2)],
        max_hold_days=1,
        position_sizing="policy",
        position_policy_compute=sizing,
    )
    assert len(observed) == 1
    assert observed[0] == pytest.approx([0.01], abs=1e-6)


@pytest.mark.parametrize("mode", ["position", "full"])
def test_missing_future_quotes_do_not_move_open_liquidation_backwards(mode):
    frame = pl.concat([quotes().head(2), quotes("B")])
    result = simulate(mode, frame, max_hold_days=3)
    assert result.trades == []
    if mode == "position":
        assert result.stats["pending_exit_positions"] == 1
        assert result.equity_curve[-1]["positions"] == 1
        assert result.stats["terminal_settlement_count"] == 0
    else:
        assert result.stats["execution"]["open_position_at_end"] == 1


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
def test_scheduled_signal_at_gap_keeps_reason_across_daily_apis(method):
    frame = quotes(day_one=(9.5, 10.2, 9.4, 9.6))
    config = MatcherConfig(
        entry_fill="close_t",
        exit_fill="open_t+1",
        max_hold_days=2,
        stop_loss_pct=0.03,
    )
    signal = pl.Series([True, False, False, False])
    (trade,) = getattr(LegacySimulator(), method)(frame, signal, signal, config).trades
    assert (str(trade.exit_date), trade.exit_price, trade.exit_reason) == (
        DAYS[1].isoformat(),
        9.5,
        "signal",
    )
