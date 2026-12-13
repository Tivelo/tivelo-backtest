"""Replay existing minute strategy hits and build the legacy daily match grid."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from datetime import date, timedelta, timezone

import numpy as np
import polars as pl

from ..research.matrix import (
    LEGACY_PRICE_SCALE,
    MarketMatrix,
    SignalMatrix,
    build_market_data_matrix,
    build_market_matrix_from_signals,
)
from .minute_prices import decision_window, exact_execution_prices

CN_TIMEZONE = timezone(timedelta(hours=8))


@dataclass
class MinuteReplayHit:
    trade_date: date
    symbol: str
    entry_price: float
    trigger_time: str
    score: float = 0.0
    post_entry_high: float | None = None


def _post_entry_high(history: pl.DataFrame, symbol: str, trigger_dt) -> float | None:
    """触发分钟收盘之后当日剩余分钟线的最高价 (避免把买入前冲高记入峰值)。"""
    if (
        trigger_dt is None
        or history.is_empty()
        or "datetime" not in history.columns
        or "high" not in history.columns
    ):
        return None
    try:
        after = history.filter((pl.col("symbol") == symbol) & (pl.col("datetime") > trigger_dt))
    except (TypeError, pl.exceptions.PolarsError):
        return None
    if after.is_empty():
        return None
    value = after.get_column("high").max()
    if value is None:
        return None
    high_val = float(value)
    return high_val if np.isfinite(high_val) and high_val > 0 else None


@dataclass
class MinuteReplayResult:
    hits: list[MinuteReplayHit] = field(default_factory=list)
    skipped_days: list[date] = field(default_factory=list)
    replayed_days: int = 0
    strategy_matches: int = 0
    buy_limit_up: int = 0
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class MinuteMatchInput:
    market: MarketMatrix
    candidate_count: int
    trigger_times: dict[tuple[str, date], str]
    dropped_axis_hits: int


def _trigger_hhmm(value, market_timezone) -> str:
    if hasattr(value, "astimezone"):
        local = value if value.tzinfo is None else value.astimezone(market_timezone)
        return local.strftime("%H:%M")
    text = str(value or "")
    if len(text) >= 16 and text[13] == ":":
        return text[11:16]
    return text[-5:] if text else ""


def _scalar_limit_price(prev_close: float, limit_pct: float) -> float:
    cents = int(prev_close * 100 + 0.5)
    numerator = round((1 + limit_pct) * 100)
    return ((cents * numerator + 50) // 100) / 100


def _prior_quotes(prior_snapshot: pl.DataFrame) -> dict[str, tuple[float, str, float]]:
    if "raw_close" not in prior_snapshot.columns:
        prior_snapshot = prior_snapshot.with_columns(pl.col("close").alias("raw_close"))
    if "name" not in prior_snapshot.columns:
        prior_snapshot = prior_snapshot.with_columns(pl.lit("").alias("name"))
    quotes = {}
    for symbol, raw, name, close in prior_snapshot.select("symbol", "raw_close", "name", "close").iter_rows():
        factor = float(close) / float(raw) if close and raw and raw > 0 else 0.0
        quotes[str(symbol)] = (float(raw or 0), str(name or ""), factor)
    return quotes


def entry_price_factors(day_rows: pl.DataFrame) -> dict[str, float]:
    """Convert an exchange price to the basis used by the daily match grid."""
    if LEGACY_PRICE_SCALE in day_rows.columns:
        return dict(day_rows.select("symbol", LEGACY_PRICE_SCALE).iter_rows())
    if day_rows.is_empty() or "raw_close" not in day_rows.columns:
        return {}
    return {
        str(symbol): float(close) / float(raw)
        for symbol, close, raw in day_rows.select("symbol", "close", "raw_close").iter_rows()
        if close and raw and raw > 0
    }


def replay_minute_signals(
    panel: pl.DataFrame,
    *,
    start: date,
    end: date,
    daily_bars: int,
    minute_days,
    load_day,
    evaluate_day,
    limit_for,
    minute_prices_are_raw: bool = True,
    factors_for=entry_price_factors,
    project_day=None,
    price_view=None,
    resolve_entry=None,
    format_time=None,
    market_timezone=CN_TIMEZONE,
    progress_cb=None,
    cancel_event=None,
) -> MinuteReplayResult:
    """Read observed dates only. Each daily window ends before the minute signal date."""
    if price_view is not None:
        price_view.check()
        if project_day is not None or not minute_prices_are_raw or LEGACY_PRICE_SCALE not in panel.columns:
            raise ValueError("动态复权需要原始分钟行情和已准备的日线因子")
    started = time.perf_counter()
    result = MinuteReplayResult()
    if panel.is_empty():
        return result
    dates = panel["date"].unique().sort().to_list()
    positions = {day: index for index, day in enumerate(dates)}
    observed = tuple(minute_days)
    minute_dates = set(observed)
    result.skipped_days = [day for day in dates if start <= day <= end and day not in minute_dates]
    basis = panel.select("date", "symbol", LEGACY_PRICE_SCALE) if price_view is not None else panel
    for step, day in enumerate(observed, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break
        if progress_cb is not None:
            progress_cb({"day": step, "total": len(observed), "date": str(day)})
        index = positions.get(day)
        if index is None and price_view is None:
            result.skipped_days.append(day)
            continue
        projected = panel if project_day is None else project_day(day)
        history = load_day(day)
        if history.is_empty():
            result.skipped_days.append(day)
            continue

        daily_history = current = None
        quotes = {}
        day_rows = basis.filter(pl.col("date") == day)
        if price_view is not None:
            price_view.check()
            # Only the authorized scale for T can cross the decision boundary.
            anchors = day_rows.select("symbol", LEGACY_PRICE_SCALE)
            missing = history.select("symbol").unique().join(anchors, on="symbol", how="anti")
            if missing.height:
                raise ValueError(f"{day} 缺少 {missing['symbol'][0]} 的动态复权日线基准")
            factors = {}  # Both the projected prior close and minute quote are in today's units.
        else:
            factors = factors_for(day_rows)
        if index:
            last_prior = dates[index - 1]
            if daily_bars:
                first_prior = dates[max(0, index - 1 - daily_bars)]
                window = projected.filter(pl.col("date").is_between(first_prior, last_prior))
            else:
                window = projected.filter(pl.col("date") == last_prior)
            if price_view is not None:
                window = decision_window(window, anchors)
            current = window.filter(pl.col("date") == last_prior) if daily_bars else window
            if daily_bars and not window.is_empty():
                daily_history = window
            prior_rows = panel.filter(pl.col("date") == last_prior) if project_day is not None else current
            if not prior_rows.is_empty():
                quotes = _prior_quotes(prior_rows)
            if current.is_empty():
                current = None

        evaluated = evaluate_day(day, history, current, daily_history)
        if evaluated is None:
            result.skipped_days.append(day)
            continue
        rows, scores = evaluated
        result.replayed_days += 1
        result.strategy_matches += len(rows)
        hit_symbols = [str(r["symbol"]) for r in rows if r.get("symbol")]
        hit_history = (
            history.filter(pl.col("symbol").is_in(hit_symbols))
            if hit_symbols
            else pl.DataFrame()
        )
        for row in rows:
            symbol, close = row.get("symbol"), row.get("close")
            if not symbol or close is None or float(close) <= 0:
                continue
            symbol = str(symbol)
            prev, name, prev_adjustment = quotes.get(symbol, (0.0, "", 0.0))
            factor = factors.get(symbol, 1.0)
            minute_close = float(close)
            trigger = row.get("last_datetime")
            if resolve_entry is not None:
                fill = resolve_entry(row, hit_history)
                if fill is None:
                    continue
                trigger, minute_close = fill
                if not np.isfinite(minute_close) or minute_close <= 0:
                    raise ValueError("Invalid minute execution price")
            raw = minute_close if minute_prices_are_raw else minute_close / factor
            if prev > 0:
                reference = (
                    prev * prev_adjustment / factor
                    if prev_adjustment > 0 and factor > 0 and abs(factor - prev_adjustment) > 1e-9
                    else prev
                )
                limit = limit_for(symbol, day, name)
                if limit is not None and raw >= _scalar_limit_price(reference, limit) - 1e-9:
                    result.buy_limit_up += 1
                    continue
            entry_price = raw * factor if minute_prices_are_raw else minute_close
            post_raw = _post_entry_high(hit_history, symbol, trigger)
            post_entry_high = (
                max(entry_price, post_raw * factor if minute_prices_are_raw else post_raw)
                if post_raw is not None
                else entry_price
            )
            result.hits.append(MinuteReplayHit(
                trade_date=day,
                symbol=symbol,
                entry_price=entry_price,
                trigger_time=format_time(trigger) if format_time else _trigger_hhmm(trigger, market_timezone),
                score=float(scores.get(symbol, 0.0) or 0.0),
                post_entry_high=post_entry_high,
            ))
    result.elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    return result


def _opening_limits(panel, time_index, asset_index, symbols, limit_for):
    """Use the prior close in today's exchange units, never today's closing seal.

    The host supplies the rule and any known adjustment scale. With adjusted
    candles and no explicit scale, the two opening quotes give the same ratio.
    Limit prices are compared in cents so a float32 quote on the boundary counts.
    """
    limits = np.zeros((len(time_index), len(asset_index)), dtype=np.uint8)
    fields = ["symbol", "date", "open", "close", "raw_open", LEGACY_PRICE_SCALE, "name"]
    quotes = (
        panel.select([c if c in panel.columns else pl.lit(None).alias(c) for c in fields])
        .filter(pl.col("symbol").is_in(sorted(symbols)))
        .sort("symbol", "date")
    )
    previous = {}
    for symbol, day, opening, close, raw_open, scale, name in quotes.iter_rows():
        prior = previous.get(symbol)
        if close and np.isfinite(close) and close > 0:
            previous[symbol] = (close, name or "")
        if prior is None or not opening or not np.isfinite(opening) or opening <= 0:
            continue
        pct = limit_for(symbol, day, prior[1])
        if pct is None:
            continue
        if not scale or not np.isfinite(scale) or scale <= 0:
            scale = opening / raw_open if raw_open and raw_open > 0 else 1.0
        price = raw_open if raw_open and raw_open > 0 else opening / scale
        reference = prior[0] / scale
        if abs(price - _scalar_limit_price(reference, -pct)) < 0.005:
            limits[time_index[day], asset_index[symbol]] = 1
        elif abs(price - _scalar_limit_price(reference, pct)) < 0.005:
            limits[time_index[day], asset_index[symbol]] = 2
    limits.flags.writeable = False
    return limits


def prepare_minute_match(
    panel: pl.DataFrame, hits: list[MinuteReplayHit], *, next_open_exit: bool,
    raw_fills: bool = False, checked_intraday: bool = False, exit_on_entry_seal: bool = False,
    limit_for=None,
) -> MinuteMatchInput:
    """Use confirmed minute fills for entries and the existing daily matrix for exits."""
    if exit_on_entry_seal and not (checked_intraday and next_open_exit):
        raise ValueError("Seal exits require verified intraday fills and next-open exits")
    fields = set() if raw_fills else {LEGACY_PRICE_SCALE} & set(panel.columns)
    market = build_market_data_matrix(panel, field_columns=fields)
    time_index = {date.fromisoformat(label[:10]): index for index, label in enumerate(market.timestamp_labels)}
    asset_index = {symbol: index for index, symbol in enumerate(market.symbols)}
    shape = market.shape
    entry = np.zeros(shape, dtype=np.uint8)
    score = np.zeros(shape, dtype=np.float32)
    # An upward float32 rounding at an exact lot boundary can remove a whole lot.
    dtype = np.float64 if raw_fills else np.float32
    prices = np.full(shape, np.nan, dtype=dtype)
    post_highs = np.full(shape, np.nan, dtype=dtype)
    has_post_high = False
    trigger_times = {}
    dropped = 0
    for hit in hits:
        time_id, asset_id = time_index.get(hit.trade_date), asset_index.get(hit.symbol)
        if time_id is None or asset_id is None:
            dropped += 1
            continue
        entry[time_id, asset_id] = 1
        score[time_id, asset_id] = hit.score
        prices[time_id, asset_id] = hit.entry_price
        if hit.post_entry_high is not None:
            post_highs[time_id, asset_id] = hit.post_entry_high
            has_post_high = True
        trigger_times[hit.symbol, hit.trade_date] = hit.trigger_time
    candidate_count = int(entry.sum())
    exit_mask = np.zeros(shape, dtype=np.uint8)
    if checked_intraday:
        # A later closing seal cannot reject an already verified intraday fill.
        filled = entry != 0
        if exit_on_entry_seal:
            exit_mask[filled] = market.limit_up_locked[filled]
        locked = market.limit_up_locked.copy()
        locked[filled] = False
        locked.flags.writeable = False
        market = replace(market, limit_up_locked=locked)
    codes = np.zeros(shape, dtype=np.int16)
    for array in (entry, score, exit_mask, codes):
        array.setflags(write=False)
    signals = SignalMatrix(entry, exit_mask, score, codes, codes, (), ())
    matched = build_market_matrix_from_signals(
        market,
        signals,
        entry_delay_bars=0,
        exit_delay_bars=int(next_open_exit),
        entry_price_override=None if raw_fills else prices,
        entry_post_high=post_highs if has_post_high and not raw_fills else None,
    )
    if raw_fills:
        matched = exact_execution_prices(matched, panel)
        prices *= matched.price_scale
        post_highs *= matched.price_scale
        prices.flags.writeable = post_highs.flags.writeable = False
        matched = replace(
            matched, entry_price=prices, entry_post_high=post_highs if has_post_high else None,
        )
    if limit_for is not None and candidate_count:
        symbols = {symbol for symbol, _ in trigger_times}
        limits = _opening_limits(panel, time_index, asset_index, symbols, limit_for)
        matched = replace(matched, opening_limits=limits)
    return MinuteMatchInput(matched, candidate_count, trigger_times, dropped)
