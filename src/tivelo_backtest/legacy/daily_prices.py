"""Exchange quote alignment and adjustment from supplied factor frames."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import polars as pl

from ..research.matrix import LEGACY_PRICE_SCALE, MarketDataMatrix

OHLC = ("open", "high", "low", "close")


PRICE_COLUMNS = tuple(f"raw_{name}" for name in OHLC)


KEYS = ("symbol", "date")


class BackwardAdjustment:
    """Project forward-adjusted input with the factors used by the daily pipeline.

    QFQ = raw × cumulative / total. HFQ = QFQ × total. The cumulative
    factor lets the existing matcher work in exchange prices for lots and fills.
    """

    def __init__(self, cumulative: pl.DataFrame, totals: pl.DataFrame):
        self.cumulative, self.totals = cumulative, totals
        if (
            not self.cumulative.is_empty()
            and self.cumulative.filter(~pl.col("cum").is_finite() | (pl.col("cum") <= 0)).height
        ):
            raise ValueError("复权因子包含无效值，请检查日线因子数据")

    def panel(self, panel: pl.DataFrame) -> pl.DataFrame:
        if panel.is_empty() or self.totals.is_empty():
            return panel
        price_exprs = [
            (pl.col(name) * pl.col("total").fill_null(1.0)).alias(name)
            for name in OHLC
            if name in panel.columns
        ]
        # 用惰性流水线串联排序与关联，避免在全量面板上同时驻留多份 eager 副本。
        return (
            panel.lazy()
            .sort(["symbol", "date"])
            .join_asof(
                self.cumulative.lazy(),
                left_on="date",
                right_on="trade_date",
                by="symbol",
                check_sortedness=False,
            )
            .join(self.totals.lazy(), on="symbol", how="left", maintain_order="left")
            .with_columns([*price_exprs, pl.col("cum").fill_null(1.0).alias(LEGACY_PRICE_SCALE)])
            .drop("trade_date", "cum", "total")
            .collect()
        )

    def matrix(self, market: MarketDataMatrix) -> MarketDataMatrix:
        by_symbol = dict(self.totals.iter_rows())
        if not any(symbol in by_symbol for symbol in market.symbols):
            return market
        totals = np.asarray(
            [by_symbol.get(symbol, 1.0) for symbol in market.symbols],
            dtype=market.close.dtype,
        )
        days = np.asarray([label[:10] for label in market.timestamp_labels], dtype="datetime64[D]")
        scales = np.ones(market.shape, dtype=np.float32)
        indices = {symbol: index for index, symbol in enumerate(market.symbols)}
        subset = self.cumulative.filter(pl.col("symbol").is_in(market.symbols))
        for (symbol,), events in subset.partition_by("symbol", as_dict=True).items():
            index = indices.get(symbol)
            if index is None:
                continue
            dates = events["trade_date"].to_numpy()
            positions = np.searchsorted(dates, days, side="right")
            cum_f32 = events["cum"].to_numpy().astype(np.float32, copy=False)
            values = np.concatenate((np.ones(1, dtype=np.float32), cum_f32))
            scales[:, index] = values[positions]
        prices = {name: getattr(market, name) * totals for name in OHLC}
        for values in (*prices.values(), scales):
            values.setflags(write=False)
        fields = MappingProxyType({**market.fields, LEGACY_PRICE_SCALE: scales})
        return replace(market, **prices, fields=fields)


def attach_exchange_quotes(panel: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
    if panel.is_empty():
        return panel
    result = panel.drop(*PRICE_COLUMNS, strict=False).join(
        raw,
        on=list(KEYS),
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    missing = result.filter(
        pl.any_horizontal(
            ~pl.col(name).is_finite() | (pl.col(name) <= 0) for name in PRICE_COLUMNS
        ).fill_null(True)
    )
    if missing.height:
        row = missing.select(*KEYS).row(0, named=True)
        raise ValueError(f"缺少 {row['symbol']} 在 {row['date']} 的原始日 K，请先同步数据")
    return result


def _aligned_quotes(matrix, quotes):
    days = pl.DataFrame(
        {
            "date": [label[:10] for label in matrix.timestamp_labels],
            "_day": range(matrix.shape[0]),
        }
    ).with_columns(pl.col("date").str.to_date())
    assets = pl.DataFrame({"symbol": matrix.symbols, "_asset": range(matrix.shape[1])})
    return quotes.join(days, on="date").join(assets, on="symbol")


def attach_exchange_matrix(market, quotes):
    """Keep the existing immutable matrix cache and attach the real execution columns."""
    linked = _aligned_quotes(market, quotes)
    rows, cols = linked["_day"].to_numpy(), linked["_asset"].to_numpy()
    observed = np.isfinite(market.close) & (market.close > 0)
    fields = dict(market.fields)
    for name in PRICE_COLUMNS:
        values = np.full(market.shape, np.nan, dtype=np.float64)
        active = observed[rows, cols]
        values[rows[active], cols[active]] = linked[name].to_numpy()[active]
        missing = observed & (~np.isfinite(values) | (values <= 0))
        if missing.any():
            t, s = np.argwhere(missing)[0]
            raise ValueError(f"缺少 {market.symbols[s]} 在 {market.timestamp_labels[t]} 的原始日 K")
        values.flags.writeable = False
        fields[name] = values
    return replace(market, fields=MappingProxyType(fields))


def exact_execution_prices(matrix, quotes):
    """Keep the existing continuous return curve while restoring raw fill precision."""
    linked = _aligned_quotes(matrix, quotes)
    rows, cols = linked["_day"].to_numpy(), linked["_asset"].to_numpy()
    return _restore_ohlc(matrix, linked, rows, cols, matrix.price_scale)


def _restore_ohlc(matrix, linked, rows, cols, scale, *, replace_scale=False):
    values = {"price_scale": scale} if replace_scale else {}
    for name in OHLC:
        series = np.array(getattr(matrix, name), dtype=np.float64)
        live = np.isfinite(series[rows, cols])
        i, j = rows[live], cols[live]
        series[i, j] = linked[f"raw_{name}"].to_numpy()[live] * scale[i, j]
        series.flags.writeable = False
        values[name] = series
    return replace(matrix, **values)
