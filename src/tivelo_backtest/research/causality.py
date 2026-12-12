"""Truncate and perturb future observations, comparing decisions up to the cutoff."""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import polars as pl

from .matrix import MarketDataMatrix, SignalMatrix, slice_market_data_matrix

_SAMPLES = 3


_EXAMPLES = 5


def _cutoffs(values: list) -> list:
    if not values:
        return []
    indices = np.linspace(0, len(values) - 1, min(_SAMPLES, len(values)), dtype=int)
    return [values[int(i)] for i in indices]


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _different(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape != right.shape:
        raise ValueError("重算输出形状与基线不一致")
    if left.dtype.kind in "iufb" and right.dtype.kind in "iufb":
        return ~np.isclose(left, right, rtol=1e-6, atol=1e-7, equal_nan=True)
    return ~((left == right) | ((left == None) & (right == None)))  # noqa: E711


def _report(checks: list[dict]) -> dict:
    differences = sum(c.get("differences", 0) for c in checks)
    status = (
        "error"
        if any(c["kind"] == "repeat" and c["status"] == "error" for c in checks)
        else "failed"
        if differences
        else "error"
        if any(c["status"] == "error" for c in checks)
        else "passed"
        if any(c.get("compared_values", 0) > 0 for c in checks)
        else "insufficient"
    )
    return {"status": status, "checks": checks, "differences": differences}


def _check(kind: str, cutoff, compare: Callable[[], dict]) -> dict:
    try:
        return {"kind": kind, "cutoff": str(cutoff), "status": "completed", **compare()}
    except Exception as exc:  # noqa: BLE001 — 用户策略异常必须转为可见的检查失败。
        return {
            "kind": kind,
            "cutoff": str(cutoff),
            "status": "error",
            "error": f"重算未完成（{type(exc).__name__}）",
            "differences": 0,
            "compared_values": 0,
            "examples": [],
        }


def _perturb_matrix(market: MarketDataMatrix, cutoff: int) -> MarketDataMatrix:
    def change(array):
        if array.ndim != 2 or array.dtype.kind not in "fiu":
            return array
        values = array.copy()
        future_rows = len(values) - cutoff - 1
        future = values[cutoff + 1 :]
        if array.dtype.kind == "f":
            # 浮点矩阵原地按原精度缩放，避免临时升级成 float64 再转回造成双倍峰值内存。
            scale_dtype = array.dtype.type
            scale = scale_dtype(1.5) + np.arange(future_rows, dtype=array.dtype)[
                :, None
            ] * scale_dtype(0.03)
            zero_mask = future == 0
            future *= scale
            future[zero_mask] = scale_dtype(1.0)
        else:
            scale = 1.5 + np.arange(future_rows)[:, None] * 0.03
            values[cutoff + 1 :] = (future * scale + (future == 0)).astype(array.dtype)
        values.flags.writeable = False
        return values

    return replace(
        market,
        **{
            name: change(getattr(market, name))
            for name in ("open", "high", "low", "close", "volume")
        },
        fields={name: change(value) for name, value in market.fields.items()},
        _valid_bars=None,
    )


def audit_matrix(
    market: MarketDataMatrix,
    baseline: SignalMatrix,
    evaluate: Callable[[MarketDataMatrix], SignalMatrix],
    *,
    start: str,
    end: str,
    cancel_event=None,
) -> dict:
    candidates = [
        i for i, label in enumerate(market.timestamp_labels[:-1]) if start <= label[:10] <= end
    ]
    checks = []

    def compare(kind, cutoff):
        label = market.timestamp_labels[cutoff]
        if kind == "repeat":
            data = market
        elif kind == "truncate":
            data = slice_market_data_matrix(market, 0, cutoff + 1)
        else:
            data = _perturb_matrix(market, cutoff)
        actual = evaluate(data)
        if actual.shape != data.shape:
            raise ValueError("重算信号形状不匹配")
        rows = np.array(
            [start <= t[:10] <= label[:10] for t in market.timestamp_labels[: cutoff + 1]]
        )
        count, compared, examples = 0, 0, []
        for name in ("entry", "exit", "score", "entry_signal_code", "exit_signal_code"):
            expected = getattr(baseline, name)[: cutoff + 1]
            observed = getattr(actual, name)[: cutoff + 1]
            diff = _different(expected, observed) & rows[:, None]
            count += int(diff.sum())
            compared += int(rows.sum()) * market.shape[1]
            for t, a in np.argwhere(diff)[: max(0, _EXAMPLES - len(examples))]:
                examples.append(
                    {
                        "date": market.timestamp_labels[t],
                        "symbol": market.symbols[a],
                        "field": name,
                        "baseline": _scalar(expected[t, a]),
                        "recomputed": _scalar(observed[t, a]),
                        "cutoff": label,
                    }
                )
        del data, actual
        return {"differences": count, "compared_values": compared, "examples": examples}

    large_matrix = market.shape[0] * market.shape[1] >= 1_000_000
    for cutoff in _cutoffs(candidates):
        label = market.timestamp_labels[cutoff]
        for kind in ("truncate", "perturb"):
            if cancel_event is not None and cancel_event.is_set():
                return {**_report(checks), "status": "cancelled"}

            checks.append(
                _check(kind, label, lambda kind=kind, cutoff=cutoff: compare(kind, cutoff))
            )
            if large_matrix:
                gc.collect()
    if any(check["differences"] for check in checks):
        # 先排除非确定性/带状态策略，避免把随机变化直接解释为未来数据依赖。
        kind = "repeat"
        cutoff = max(
            i for i, label in enumerate(market.timestamp_labels) if start <= label[:10] <= end
        )
        label = market.timestamp_labels[cutoff]
        control = _check(kind, label, lambda: compare("repeat", cutoff))
        if control["differences"]:
            control.update(status="error", error="相同输入重算结果不一致，无法归因于未来数据")
        checks.append(control)
    return _report(checks)


def _perturb_frame(frame: pl.DataFrame, time_col: str, cutoff) -> pl.DataFrame:
    future, scale = frame.select(
        (pl.col(time_col) > cutoff).alias("future"),
        (1.5 + pl.col(time_col).rank("dense") * 0.03).alias("scale"),
    ).get_columns()
    return frame.with_columns(
        [
            pl.when(future)
            .then(pl.col(name) * scale + (pl.col(name) == 0))
            .otherwise(pl.col(name))
            .cast(dtype)
            .alias(name)
            for name, dtype in frame.schema.items()
            if dtype.is_numeric() and name != time_col
        ]
    )


def _compare_frames(baseline, actual, time_col, start, cutoff):
    keys = ["symbol", time_col]
    bounds = (pl.col(time_col) >= start) & (pl.col(time_col) <= cutoff)
    left, right = baseline.filter(bounds), actual.filter(bounds)
    left_keys, right_keys = left.select(keys), right.select(keys)
    aligned = left_keys.schema == right_keys.schema and left_keys.equals(right_keys)
    if left_keys.is_duplicated().any() or (not aligned and right_keys.is_duplicated().any()):
        raise ValueError("检查输出包含重复时间和标的")
    names = [
        name
        for name, dtype in left.schema.items()
        if name not in keys and (dtype.is_numeric() or dtype == pl.Boolean)
    ]
    if any(name not in right.columns for name in names):
        raise ValueError("重算输出缺少字段")
    if (
        aligned
        and all(not left_keys[name].has_nulls() for name in keys)
        and all(left[name].equals(right[name], check_dtypes=True) for name in names)
    ):
        return {"differences": 0, "compared_values": left.height * (len(names) + 1), "examples": []}
    # full join 能发现消失或新增的历史信号，而不只检查两边都存在的行。
    joined = (
        left.select(*keys, *names)
        .with_columns(pl.lit(True).alias("_present"))
        .join(
            right.select(*keys, *names).with_columns(pl.lit(True).alias("_present")),
            on=keys,
            how="full",
            coalesce=True,
            suffix="__audit",
        )
        .sort(keys)
    )
    count, examples = 0, []
    for name in ["_present", *names]:
        expected, observed = joined[name].to_numpy(), joined[f"{name}__audit"].to_numpy()
        diff = _different(expected, observed)
        count += int(diff.sum())
        for row in np.flatnonzero(diff)[: max(0, _EXAMPLES - len(examples))]:
            examples.append(
                {
                    "date": str(joined[time_col][int(row)]),
                    "symbol": joined["symbol"][int(row)],
                    "field": "signal_presence" if name == "_present" else name,
                    "baseline": _scalar(expected[row]),
                    "recomputed": _scalar(observed[row]),
                    "cutoff": str(cutoff),
                }
            )
    return {
        "differences": count,
        "compared_values": joined.height * (len(names) + 1),
        "examples": examples,
    }


def audit_frame(
    raw: pl.DataFrame,
    baseline: pl.DataFrame,
    evaluate: Callable[[pl.DataFrame], pl.DataFrame],
    *,
    start,
    end,
    time_col: str = "date",
    cancel_event=None,
) -> dict:
    times = raw[time_col].unique().sort().to_list()
    if times and isinstance(start, str) and not isinstance(times[0], str):
        start = type(times[0]).fromisoformat(start)
        end = type(times[0]).fromisoformat(end)
    candidates = [t for t in times[:-1] if start <= t <= end]
    checks = []

    def compare(kind, cutoff):
        if kind == "repeat":
            variant = raw
        elif kind == "truncate":
            variant = raw.filter(pl.col(time_col) <= cutoff)
        else:
            variant = _perturb_frame(raw, time_col, cutoff)
        return _compare_frames(baseline, evaluate(variant), time_col, start, cutoff)

    large_panel = raw.height >= 100_000
    for cutoff in _cutoffs(candidates):
        for kind in ("truncate", "perturb"):
            if cancel_event is not None and cancel_event.is_set():
                return {**_report(checks), "status": "cancelled"}

            checks.append(
                _check(kind, cutoff, lambda kind=kind, cutoff=cutoff: compare(kind, cutoff))
            )
            if large_panel:
                gc.collect()
    if any(check["differences"] for check in checks):
        kind, cutoff = "repeat", end
        control = _check(kind, cutoff, lambda: compare("repeat", cutoff))
        if control["differences"]:
            control.update(status="error", error="相同输入重算结果不一致，无法归因于未来数据")
        checks.append(control)
    return _report(checks)
