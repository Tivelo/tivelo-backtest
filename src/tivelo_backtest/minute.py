"""Native minute batches. The caller chooses the files, universe, anchors and signal rules.

Local timestamps are unzoned exchange wall time. None from a file or price adapter
requests the host's regular reader, without suppressing its integrity checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from . import _rust_match as _native

_OHLC = ("open", "high", "low", "close")
_FIELDS = (*_OHLC, "volume", "amount")


def read_partition(path: Path, symbols: list[str], *, collect=None) -> pl.DataFrame | None:
    """Push projection and filtering into Polars' Rust reader, retaining the host's gate."""
    columns = ["symbol", "datetime", *_FIELDS]
    scan = pl.scan_parquet([str(path)], glob=False)
    if not set(columns).issubset(scan.collect_schema().names()):
        return None
    request = scan.select(columns).filter(pl.col("symbol").is_in(symbols))
    if collect is None:
        frame = request.collect(engine="streaming")
    else:
        frame = collect(request, engine="streaming")
    return frame if strictly_ordered(frame) else None


def _runs(frame: pl.DataFrame) -> pl.DataFrame | None:
    if (
        frame.is_empty()
        or frame.schema.get("symbol") != pl.String
        or frame.schema.get("datetime") != pl.Datetime("us")
        or frame["datetime"].null_count()
        or frame["symbol"].null_count()
    ):
        return None
    runs = frame["symbol"].rle().struct.unnest()
    if runs["value"].n_unique() != runs.height or not runs["value"].is_sorted():
        return None
    # Polars' compatibility runtime uses UInt64 indices. Both native kernels
    # require u32 lengths, so leave oversized runs to the regular reader.
    lengths = runs["len"]
    if lengths.dtype != pl.UInt32:
        if lengths.max() > np.iinfo(np.uint32).max:
            return None
        runs = runs.with_columns(lengths.cast(pl.UInt32))
    return runs


def strictly_ordered(frame: pl.DataFrame) -> bool:
    """Prove a unique ascending (symbol, datetime) order before skipping a sort."""
    return ordered_symbol_count(frame) is not None


def ordered_symbol_count(frame: pl.DataFrame) -> int | None:
    """Return the number of unique sorted symbol runs, or None for a non-canonical frame."""
    runs = _runs(frame)
    if runs is not None and _native.ordered_minutes(
        frame["datetime"].to_numpy().view(np.int64), runs["len"].to_numpy()
    ):
        return runs.height
    return None


def restore_prices(
    frame: pl.DataFrame, daily_close: dict[str, float], bounds: tuple[float, float]
) -> pl.DataFrame | None:
    """Restore one complete partition. Leave amount and volume in exchange units."""
    runs = _runs(frame)
    if runs is None or any(
        frame.schema.get(c) != pl.Float64 or frame[c].null_count() for c in _OHLC
    ):
        return None
    raw = np.array([daily_close.get(code, np.nan) for code in runs["value"]], dtype=np.float64)
    prices = _native.restore_minute_prices(
        frame["datetime"].to_numpy().view(np.int64),
        runs["len"].to_numpy(),
        [frame[c].to_numpy() for c in _OHLC],
        raw,
        bounds,
    )
    if prices is None:
        return None
    if not prices:
        return frame
    return frame.with_columns(pl.Series(k, v) for k, v in zip(_OHLC, prices, strict=True))


@lru_cache(maxsize=2)
def _slots(names: tuple[str, ...]):
    # Only the immutable universe index is cached, never the observations.
    return _native.MinuteSlots(names)


def read_volume(path: Path, names: tuple[str, ...]) -> np.ndarray | None:
    return _native.read_minute_volume(path, _slots(names))


def minute_arrays(batches, names: tuple[str, ...], fields: int) -> list[np.ndarray]:
    """Borrow UTF-8 offsets and numeric column buffers from successive Arrow batches."""
    mapper = _slots(names)
    result = np.full((fields, len(names), 241), np.nan, dtype=np.float64)
    for b in batches:
        codes, ts = b.column(0), b.column(1)
        if codes.null_count or ts.null_count:
            raise ValueError("分钟行情缺少代码或时间")
        if not len(ts):
            continue
        if str(codes.type) not in ("string", "large_string"):
            codes = codes.cast("large_string")
        _, offsets, data = codes.buffers()
        dtype = np.dtype(np.int64 if str(codes.type) == "large_string" else np.int32)
        positions = np.frombuffer(
            offsets, dtype=dtype, count=len(codes) + 1, offset=codes.offset * dtype.itemsize
        )
        times = ts.to_numpy(zero_copy_only=False).astype("datetime64[us]", copy=False)
        columns = [
            np.require(b.column(i + 2).to_numpy(zero_copy_only=False), np.float64, ["C", "A"])
            for i in range(fields)
        ]
        mapper.add(
            np.frombuffer(data, np.uint8),
            positions.astype(np.int64, copy=False),
            times.view(np.int64),
            columns,
            result,
        )
    return list(result)


def volume_median5(past: list[np.ndarray]) -> np.ndarray:
    """Five completed sessions at matching slots, preserving missing observations."""
    return _native.volume_median5(past)


@dataclass(frozen=True)
class PullbackRule:
    """Multipliers for the first pre-touch recovery, supplied by the strategy."""

    max_prior_return: float
    room_factor: float
    min_price_factor: float
    min_body_factor: float
    min_peak_factor: float
    peak_ceiling: float
    low_ceiling: float
    rebound_factor: float
    flush_ceiling: float
    flush_rebound: float
    lookback: int
    max_age: int
    last_minute: int
    first_minute: int
    afternoon_first: int
    touch_tolerance: float


@dataclass(frozen=True)
class SessionRules:
    """Price and data quality limits specified by the caller."""

    min_scale: float
    max_scale: float
    bar_tolerance: float
    limit_tolerance: float
    touch_tolerance: float


def prepare_session(bars, opening, upper, lower, median, rules: SessionRules):
    """Rescale this scan's own OHLC buffers and derive masks without temporary grids."""
    return _native.prepare_session(
        bars[:4],
        bars[4],
        np.require(opening, np.float64, ["C", "A"]),
        np.require(upper, np.float64, ["C", "A"]),
        np.require(lower, np.float64, ["C", "A"]),
        np.require(median, np.float64, ["C", "A"]),
        rules,
    )


def first_pullbacks(bars, reference, prior, upper, known, target, rule: PullbackRule):
    """Return sorted (minute, asset, peak, trough) indices, at most one per asset."""

    def floats(a):
        return np.require(a, np.float64, ["C", "A"])

    return _native.first_pullbacks(
        [floats(x) for x in bars],
        floats(reference),
        floats(prior),
        floats(upper),
        np.ascontiguousarray(known, dtype=bool).view(np.uint8),
        np.ascontiguousarray(target, dtype=bool).view(np.uint8),
        rule,
    )
