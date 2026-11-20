"""Encode the original sparse panel without changing its row or tie order."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from ..research.matrix import MarketMatrix


@dataclass(frozen=True)
class PanelRows:
    dates: np.ndarray
    assets: np.ndarray
    names: np.ndarray
    closes: np.ndarray
    first_row: np.ndarray


def prepare_panel(panel, entries, exits, config, entry_ids, exit_ids):
    row_count = len(panel)
    symbols, first_row, assets = np.unique(
        panel["symbol"].to_numpy(),
        return_index=True,
        return_inverse=True,
    )
    dates, date_ids = np.unique(
        panel["date"].cast(pl.String).str.slice(0, 10).to_numpy(),
        return_inverse=True,
    )

    def flag(column):
        if column is None or len(column) != row_count:
            return np.zeros(row_count, dtype=bool)
        return column.to_numpy().astype(bool)

    entry, exit_ = flag(entries), flag(exits)
    raw_candidates = int(entry.sum())
    if not raw_candidates:
        return None

    columns = set(panel.columns)

    def quote(name, default):
        return panel[name].to_numpy().astype(np.float64, copy=False) if name in columns else default

    def compare_inputs(signals, next_open):
        source = np.arange(row_count, dtype=np.intp)
        if not next_open:
            return signals, source
        shifted = np.zeros(row_count, dtype=bool)
        shifted[1:] = signals[:-1] & (assets[1:] == assets[:-1])
        source[1:] -= assets[1:] == assets[:-1]
        return shifted, source

    entry, entry_source = compare_inputs(entry, config.entry_fill == "open_t+1")
    exit_, exit_source = compare_inputs(exit_, config.exit_fill == "open_t+1")

    def signal_codes(ids):
        codes = np.full(row_count, -1, dtype=np.int16)
        names = tuple(
            sid if sid.startswith(("signal_", "csg_")) else f"signal_{sid}" for sid in (ids or ())
        )
        for index, name in enumerate(names):
            if name in columns:
                active = np.fromiter(map(bool, panel[name]), count=row_count, dtype=bool)
                codes[active & (codes < 0)] = index
        return codes, names

    entry_code, entry_names = signal_codes(entry_ids)
    exit_code, exit_names = signal_codes(exit_ids)
    open_ = panel["open"].to_numpy().astype(np.float64, copy=False)
    high = quote("high", open_)
    low = panel["low"].to_numpy().astype(np.float64, copy=False)
    close = panel["close"].to_numpy().astype(np.float64, copy=False)
    prices = np.vstack((open_, high, low, close))
    volume = (
        panel["volume"].fill_null(0).to_numpy()
        if "volume" in columns
        else np.ones(row_count, dtype=np.float64)
    )
    any_quote = np.any(np.isfinite(prices) & (prices > 0), axis=0)
    with np.errstate(invalid="ignore"):
        range_ = np.fmax.reduce(prices, axis=0) - np.fmin.reduce(prices, axis=0)
        one_price = ~np.isnan(open_) & (range_ <= np.maximum(np.abs(close) * 1e-4, 0.01))
    tradable = any_quote & ~((volume <= 0) & one_price)
    scores = (
        panel["score"].fill_null(0).to_numpy().astype(np.float64, copy=False)
        if "score" in columns
        else np.zeros(row_count, dtype=np.float64)
    )
    reference = np.full(row_count, np.nan)
    if config.minute_fill:
        available = np.ones(row_count, dtype=bool)
        valid_close = np.isfinite(close) & (close > 0)
        for name, window in (("ma5", 5), ("ma10", 10), ("ma20", 20)):
            if name not in columns:
                continue
            moving_average = panel[name].cast(pl.Float64, strict=False).to_numpy()
            selected = available & np.isfinite(moving_average) & (moving_average > 0)
            reference[selected] = moving_average[selected]
            strip_close = selected & valid_close
            reference[strip_close] = (window * moving_average[strip_close] - close[strip_close]) / (
                window - 1
            )
            available[selected] = False

    def rows(values, sentinel, dtype=None):
        # A missing date/symbol lookup has the same blocked-fill behavior as a
        # missing quote, with no dense date x asset allocation.
        result = np.empty((1, row_count + 1), dtype=values.dtype if dtype is None else dtype)
        result[0, :-1] = values
        result[0, -1] = sentinel
        return result

    names = (
        panel["name"].fill_null("").to_numpy() if "name" in columns else np.repeat("", row_count)
    )
    market = MarketMatrix(
        timestamps=np.arange(len(dates), dtype=np.int64),
        timestamp_labels=tuple(dates),
        session_ids=np.arange(len(dates), dtype=np.int32),
        symbols=tuple(symbols),
        names=(),
        open=rows(open_, np.nan),
        high=rows(high, np.nan),
        low=rows(low, np.nan),
        close=rows(close, np.nan),
        volume=rows(volume, 0),
        score=rows(scores[entry_source], 0.0),
        entry=rows(entry, 0, np.uint8),
        exit=rows(exit_, 0, np.uint8),
        tradable=rows(tradable, 0, np.uint8),
        limit_up_locked=rows(
            flag(panel["signal_limit_up"] if "signal_limit_up" in columns else None), 0, np.uint8
        ),
        limit_down_locked=rows(
            flag(panel["signal_limit_down"] if "signal_limit_down" in columns else None),
            0,
            np.uint8,
        ),
        reference_price=rows(reference, np.nan),
        entry_signal_time=rows(date_ids[entry_source], -1, np.int32),
        exit_signal_time=rows(date_ids[exit_source], -1, np.int32),
        entry_signal_code=rows(entry_code, -1),
        exit_signal_code=rows(exit_code, -1),
        entry_signal_ids=entry_names,
        exit_signal_ids=exit_names,
    )
    return (
        market,
        PanelRows(date_ids.astype(np.uintp), assets.astype(np.uintp), names, close, first_row),
        raw_candidates,
    )
