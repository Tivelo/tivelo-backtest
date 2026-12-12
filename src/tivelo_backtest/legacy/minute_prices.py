"""Use a host's authorized daily price view for intraday decisions and settlement.

The provider owns the corporate action history and cumulative scales. The matcher
only consumes those scales. No price-view registry or data store is loaded here.
"""
from dataclasses import replace

import numpy as np
import polars as pl

from ..research.matrix import LEGACY_PRICE_SCALE

OHLC = ("open", "high", "low", "close")
RAW = tuple(f"raw_{name}" for name in OHLC)


def prepare_minute_panel(continuous: pl.DataFrame, price_view) -> pl.DataFrame:
    """Bind a provider's continuous daily panel to its authorized execution basis."""
    if price_view is None:
        raise ValueError("动态复权需要已授权的回测任务")
    price_view.check()
    if continuous.is_empty():
        return continuous
    missing = set(RAW) - set(continuous.columns)
    if missing or continuous.select(
        pl.any_horizontal(
            ~pl.col(name).is_finite() | (pl.col(name) <= 0) for name in RAW
        ).fill_null(True).any()
    ).item():
        raise ValueError("动态复权缺少有效的原始日 K，请先同步行情")
    prepare = getattr(price_view, "minute_execution_panel", None)
    if prepare is None:
        # Earlier signed providers expose only the daily settlement contract.
        frame = price_view.execution_panel(continuous, LEGACY_PRICE_SCALE)
        frame = frame.select(
            name for name in frame.columns
            if name == LEGACY_PRICE_SCALE or not name.startswith("_backtest_")
        )
    else:
        frame = prepare(continuous, LEGACY_PRICE_SCALE)
    scale = pl.col(LEGACY_PRICE_SCALE)
    if LEGACY_PRICE_SCALE not in frame.columns or frame.select(
        (~scale.is_finite() | (scale <= 0)).fill_null(True).any()
    ).item():
        raise ValueError("动态复权缺少有效的交易日因子，请检查本地除权数据")
    return frame


def decision_window(prior: pl.DataFrame, anchors: pl.DataFrame) -> pl.DataFrame:
    """Convert completed bars to the units of the raw minute stream, per symbol."""
    ratio = pl.col(LEGACY_PRICE_SCALE) / pl.col("_backtest_anchor")
    return (
        prior.join(
            anchors.rename({LEGACY_PRICE_SCALE: "_backtest_anchor"}),
            on="symbol", how="inner", maintain_order="left", validate="m:1",
        )
        .with_columns((pl.col(f"raw_{name}") * ratio).alias(name) for name in OHLC)
        .select(pl.exclude("^_backtest_.*$"))
    )


def exact_execution_prices(matrix, quotes):
    """Rebuild OHLC at exchange precision without rounding away a whole lot."""
    days = pl.DataFrame({
        "date": [label[:10] for label in matrix.timestamp_labels], "_day": range(matrix.shape[0]),
    }).with_columns(pl.col("date").str.to_date())
    assets = pl.DataFrame({"symbol": matrix.symbols, "_asset": range(matrix.shape[1])})
    linked = quotes.select("symbol", "date", LEGACY_PRICE_SCALE, *RAW).join(days, on="date").join(assets, on="symbol")
    rows, cols = linked["_day"].to_numpy(), linked["_asset"].to_numpy()
    # The shared matrix stores extra fields as float32. Even a small rounding
    # error in a fractional ex-date factor changes the settlement amount.
    scale = np.full(matrix.shape, np.nan, dtype=np.float64)
    scale[rows, cols] = linked[LEGACY_PRICE_SCALE].to_numpy()
    scale.flags.writeable = False
    values = {}
    for name in OHLC:
        series = np.array(getattr(matrix, name), dtype=np.float64)
        live = np.isfinite(series[rows, cols])
        i, j = rows[live], cols[live]
        series[i, j] = linked[f"raw_{name}"].to_numpy()[live] * scale[i, j]
        series.flags.writeable = False
        values[name] = series
    return replace(matrix, price_scale=scale, **values)
