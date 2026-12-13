"""Minute replay using a supplied price view without any workbench modules."""

from datetime import date, datetime, timedelta
from functools import partial
from types import SimpleNamespace

import polars as pl
import pytest

from tivelo_backtest.legacy.minute_limit import next_minute_limit
from tivelo_backtest.legacy.minute_prices import prepare_minute_panel
from tivelo_backtest.legacy.minute_strategy import run_legacy_minute, run_minute_backtest
from tivelo_backtest.legacy.simulator import MatcherConfig, SimulationOptions

DAY = date(2026, 7, 14)
SYMBOL = "000001.SZ"
STAMP = datetime(2026, 7, 14, 9, 34)


class DailyView:
    """The original provider offers only daily settlement prices."""

    def check(self):
        pass

    def continuous_panel(self, frame, root, asset_type):
        assert asset_type == "stock"
        return frame.with_columns(pl.Series("_backtest_factor", [1., 2., 4., 4.]))

    def execution_panel(self, panel, scale):
        return panel.with_columns(
            pl.col("_backtest_factor").alias(scale),
            *[(pl.col("raw_" + c) * pl.col("_backtest_factor")).alias(c) for c in ("open", "high", "low", "close")],
        )


class CompactView(DailyView):
    def minute_execution_panel(self, panel, scale):
        return super().execution_panel(panel, scale).drop("_backtest_factor")

    def execution_panel(self, panel, scale):
        pytest.fail("The provider offers a compact minute interface")


def panel(sealed=True):
    return pl.DataFrame({
        "symbol": [SYMBOL] * 4,
        "date": [DAY + timedelta(days=i) for i in (-1, 0, 1, 2)],
        "signal_limit_up": [False, sealed, False, False],
        "volume": [1000.] * 4,
        **{"raw_" + name: [20., 10.6, 5.4, 5.3] for name in ("open", "high", "low", "close")},
    })


def minutes():
    return pl.DataFrame({
        "symbol": [SYMBOL] * 3, "datetime": [STAMP + timedelta(minutes=i) for i in range(3)],
        "open": [10.60, 10.59, 10.65], "high": [10.93, 10.63, 10.72],
        "low": [10.55, 10.58, 10.64], "close": [10.60, 10.61, 10.70], "volume": [2000.] * 3,
    })


def evaluate(history, current, daily, params, **kwargs):
    assert current["close"].item() == 10.
    assert daily["date"].max() < DAY
    assert daily["raw_close"].item() == 20.
    assert not any(name.startswith("_backtest") for name in daily.columns)
    assert history["close"][0] == 10.60
    return [{
        "symbol": SYMBOL, "last_datetime": STAMP, "close": 10.60, "signal_price": 10.60,
        "limit_price": 10.60, "upper_price": 11.20, "reference_shares": 1000,
    }], {SYMBOL: 3.0}


@pytest.mark.parametrize("view", [DailyView, CompactView])
@pytest.mark.parametrize("mode", ["full", "position"])
@pytest.mark.parametrize("sealed", [True, False])
def test_authorized_view_scales_once_and_preserves_limit_fill(view, mode, sealed, tmp_path):
    result = run_legacy_minute(
        panel(sealed), SimpleNamespace(daily_bars=3, evaluate=evaluate),
        MatcherConfig(initial_capital=106000, max_positions=1, max_hold_days=2, exit_fill="open_t+1",
                      commission_pct=0, stamp_tax_pct=0, slippage_bps=0),
        start=DAY, end=DAY + timedelta(days=2), mode=mode,
        minute_days=[DAY], load_day=lambda day: minutes(), limit_for=lambda *_: 0.1,
        resolve_entry=partial(next_minute_limit, tick_size=0.01, minimum_room=0.05, shares_per_volume_unit=10),
        exit_on_entry_seal=True, price_view=view(), data_root=tmp_path,
        options=SimulationOptions(include_monte_carlo=False),
    )
    trade, = result.simulation.trades
    assert result.trigger_times[SYMBOL, DAY] == "09:35"
    assert result.replay.hits[0].post_entry_high == 10.72
    assert trade.entry_price == 10.60
    if mode == "position":
        assert trade.shares == 10_000
    assert trade.exit_price == (5.4 if sealed else 5.3)
    assert trade.pnl_pct == pytest.approx(2 * trade.exit_price / 10.60 - 1, abs=1e-6)


def test_missing_or_invalid_execution_basis_stops_replay():
    with pytest.raises(ValueError, match="授权"):
        prepare_minute_panel(panel(), None)
    with pytest.raises(ValueError, match="原始日 K"):
        prepare_minute_panel(panel().drop("raw_low"), DailyView())
    with pytest.raises(ValueError, match="因子"):
        prepare_minute_panel(panel().with_columns(pl.lit(0.).alias("_backtest_factor")), DailyView())


def test_fractional_action_preserves_settlement_to_the_cent():
    ratio = 1.006141
    daily = panel(False).with_columns(
        pl.Series("_backtest_factor", [1., 2., 2. * ratio, 2. * ratio]),
        *(pl.Series("raw_" + name, [20., 10.6, 10.9, 10.8]) for name in ("open", "high", "low", "close")),
    )
    result = run_minute_backtest(
        daily,
        MatcherConfig(initial_capital=1_060_000, max_positions=1, max_hold_days=1, exit_fill="open_t+1",
                      commission_pct=0, stamp_tax_pct=0, slippage_bps=0),
        start=DAY, end=DAY + timedelta(days=2), daily_bars=3,
        minute_days=[DAY], load_day=lambda day: minutes(), limit_for=lambda *_: 0.1,
        evaluate_day=lambda day, history, current, prior: evaluate(history, current, prior, {}),
        options=SimulationOptions(include_monte_carlo=False), price_view=CompactView(),
    )
    trade, = result.simulation.trades
    assert trade.shares == 100_000
    assert trade.exit_price == 10.9
    assert trade.exit_value == round(100_000 * 10.9 * ratio, 2)


def test_missing_anchor_cannot_silently_skip_a_minute_day(tmp_path):
    view = DailyView()
    daily = view.continuous_panel(panel(), tmp_path, "stock").filter(pl.col("date") != DAY)
    with pytest.raises(ValueError, match="日线基准"):
        run_minute_backtest(
            daily, MatcherConfig(), start=DAY, end=DAY, daily_bars=1, minute_days=[DAY],
            load_day=lambda day: minutes(), evaluate_day=lambda *_: pytest.fail("missing day"),
            limit_for=lambda *_: 0.1, price_view=view,
        )


@pytest.mark.parametrize("mode", ["full", "position"])
def test_dynamic_opening_limit_is_not_overridden_by_later_recovery(mode, tmp_path):
    # Prior raw close 10.60 with scale 2 becomes 5.30 with scale 4.
    # The opening print at 4.77 is on the floor even if the high is 5.40.
    frame = panel().with_columns(
        pl.Series("raw_open", [20., 10.6, 4.77, 5.3]),
        pl.Series("raw_low", [20., 10.6, 4.77, 5.3]),
    )
    result = run_legacy_minute(
        frame, SimpleNamespace(daily_bars=3, evaluate=evaluate),
        MatcherConfig(max_hold_days=2, exit_fill="open_t+1", stop_loss_pct=0.03),
        start=DAY, end=DAY + timedelta(days=2), mode=mode,
        minute_days=[DAY], load_day=lambda day: minutes(), limit_for=lambda *_: 0.1,
        resolve_entry=partial(next_minute_limit, tick_size=0.01, minimum_room=0.05, shares_per_volume_unit=10),
        exit_on_entry_seal=True, price_view=CompactView(), data_root=tmp_path,
        options=SimulationOptions(include_monte_carlo=False),
    )
    (trade,) = result.simulation.trades
    assert trade.exit_price == 5.3
    assert trade.exit_reason == "signal"
    assert trade.blocked_exit_days == 1
