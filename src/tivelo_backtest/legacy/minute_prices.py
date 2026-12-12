"""Use a host's authorized daily price view for intraday decisions and settlement.

The provider owns the corporate action history and cumulative scales. The matcher
only consumes those scales. No price-view registry or data store is loaded here.
"""

import numpy as np
import polars as pl

from .. import _rust_match
from ..research.matrix import LEGACY_PRICE_SCALE
from .daily_prices import OHLC, PRICE_COLUMNS, _aligned_quotes, _restore_ohlc

RAW = PRICE_COLUMNS


def prepare_minute_panel(continuous: pl.DataFrame, price_view) -> pl.DataFrame:
    """Bind a provider's continuous daily panel to its authorized execution basis."""
    if price_view is None:
        raise ValueError("动态复权需要已授权的回测任务")
    price_view.check()
    if continuous.is_empty():
        return continuous
    missing = set(RAW) - set(continuous.columns)
    if (
        missing
        or continuous.select(
            pl.any_horizontal(~pl.col(name).is_finite() | (pl.col(name) <= 0) for name in RAW)
            .fill_null(True)
            .any()
        ).item()
    ):
        raise ValueError("动态复权缺少有效的原始日 K，请先同步行情")
    prepare = getattr(price_view, "minute_execution_panel", None)
    if prepare is None:
        # Earlier signed providers expose only the daily settlement contract.
        frame = price_view.execution_panel(continuous, LEGACY_PRICE_SCALE)
        frame = frame.select(
            name
            for name in frame.columns
            if name == LEGACY_PRICE_SCALE or not name.startswith("_backtest_")
        )
    else:
        frame = prepare(continuous, LEGACY_PRICE_SCALE)
    scale = pl.col(LEGACY_PRICE_SCALE)
    if (
        LEGACY_PRICE_SCALE not in frame.columns
        or frame.select((~scale.is_finite() | (scale <= 0)).fill_null(True).any()).item()
    ):
        raise ValueError("动态复权缺少有效的交易日因子，请检查本地除权数据")
    return frame


def decision_window(prior: pl.DataFrame, anchors: pl.DataFrame) -> pl.DataFrame:
    """Convert completed bars to the units of the raw minute stream, per symbol."""
    linked = prior.join(
        anchors.rename({LEGACY_PRICE_SCALE: "_backtest_anchor"}),
        on="symbol",
        how="inner",
        maintain_order="left",
        validate="m:1",
    )
    fields = (*RAW, LEGACY_PRICE_SCALE, "_backtest_anchor")
    if all(linked[c].dtype == pl.Float64 and not linked[c].null_count() for c in fields):
        prices = _rust_match.project_prior_prices(
            [linked[c].to_numpy() for c in RAW],
            linked[LEGACY_PRICE_SCALE].to_numpy(),
            linked["_backtest_anchor"].to_numpy(),
        )
        linked = linked.with_columns(pl.Series(k, x) for k, x in zip(OHLC, prices, strict=True))
    else:
        ratio = pl.col(LEGACY_PRICE_SCALE) / pl.col("_backtest_anchor")
        linked = linked.with_columns((pl.col(f"raw_{k}") * ratio).alias(k) for k in OHLC)
    return linked.select(pl.exclude("^_backtest_.*$"))


def exact_execution_prices(matrix, quotes):
    """Rebuild OHLC at exchange precision without rounding away a whole lot."""
    linked = _aligned_quotes(matrix, quotes.select("symbol", "date", LEGACY_PRICE_SCALE, *RAW))
    rows, cols = linked["_day"].to_numpy(), linked["_asset"].to_numpy()
    # The shared matrix stores extra fields as float32. Even a small rounding
    # error in a fractional ex-date factor changes the settlement amount.
    scale = np.full(matrix.shape, np.nan, dtype=np.float64)
    scale[rows, cols] = linked[LEGACY_PRICE_SCALE].to_numpy()
    scale.flags.writeable = False
    return _restore_ohlc(matrix, linked, rows, cols, scale, replace_scale=True)
