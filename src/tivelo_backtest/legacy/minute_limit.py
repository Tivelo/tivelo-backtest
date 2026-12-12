"""Optional one-bar limit execution for minute-filter signals."""

from datetime import datetime, timedelta
from math import isfinite

import polars as pl


def next_minute_limit(
    row: dict, history: pl.DataFrame, *, tick_size: float,
    minimum_room: float, shares_per_volume_unit: float,
) -> tuple[datetime, float] | None:
    """Fill at the posted limit only after a one-tick trade-through. No carry."""
    if not (tick_size > 0 and minimum_room >= 0 and shares_per_volume_unit > 0):
        raise ValueError("Invalid limit-order policy")
    signal = row.get("last_datetime")
    if not isinstance(signal, datetime) or history.is_empty():
        return None
    due = signal + timedelta(minutes=1)
    frame = history.filter((pl.col("symbol") == row["symbol"]) & (pl.col("datetime") == due))
    if frame.height != 1:
        return None
    bar = frame.row(0, named=True)
    try:
        price, quote, bid, ceiling, shares = (
            float(row[k])
            for k in ("signal_price", "close", "limit_price", "upper_price", "reference_shares")
        )
        op, high, low, close, volume = (
            float(bar[k]) for k in ("open", "high", "low", "close", "volume")
        )
    except (KeyError, ValueError, TypeError):
        return None
    if not all(
        isfinite(v) and v > 0
        for v in (price, quote, bid, ceiling, shares, op, high, low, close, volume)
    ):
        return None
    scale = price / quote
    if low > min(op, close) + 1.1 * tick_size / scale or high < max(op, close) - 1.1 * tick_size / scale:
        return None
    if bid > price + 1e-8 or ceiling / bid - 1 < minimum_room - 1e-10 or high * scale >= ceiling - tick_size / 2:
        return None
    if low * scale > bid - tick_size + 1e-8 or shares > volume * shares_per_volume_unit + 1e-8:
        return None
    return due, bid / scale
