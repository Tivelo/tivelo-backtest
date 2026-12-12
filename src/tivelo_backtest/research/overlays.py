"""Combine supplied candidate masks and conditions without loading strategies."""

import numpy as np
import polars as pl

from .matrix import MarketDataMatrix
from .panel_selection import panel_signal_mask


def entry_mask(panel, candidate_mask, signals, *, has_filter, signal_mask=panel_signal_mask):
    trigger = signal_mask(panel, signals, "_entry_signal")
    if signals:
        return candidate_mask & trigger
    if has_filter:
        return candidate_mask
    return pl.Series("_entry", [False] * len(panel), dtype=pl.Boolean)


_OVERLAY_NP_OPS = {
    ">": np.greater,
    ">=": np.greater_equal,
    "<": np.less,
    "<=": np.less_equal,
    "==": np.equal,
    "!=": np.not_equal,
}


def overlay_panel_mask(
    panel: pl.DataFrame, conditions: list[dict], *, custom_signals
) -> tuple[pl.Series | None, str | None]:
    """叠加条件 → panel 行布尔掩码 (polars 路径)。出错返回 (None, errmsg)。

    复用引擎侧同一套编译/物化/fail-closed 语义: 注册表因子列缺失时先物化,
    物化后仍缺列 (扩展表被删等) 报可读错误而不是静默放宽。
    """

    try:
        expr = custom_signals.build_overlay_expr(conditions)
    except ValueError as e:
        return None, f"叠加条件编译失败: {e}"
    if expr is None:
        return None, None
    try:
        enriched = custom_signals.materialize_factor_columns(panel, {"__overlay__": expr})
        mask = enriched.select(expr.fill_null(False).alias("__overlay__"))["__overlay__"]
        return mask.cast(pl.Boolean), None
    except Exception as e:  # noqa: BLE001
        missing = custom_signals.overlay_missing_columns(conditions, panel.columns)
        detail = f"，缺失列: {', '.join(missing)}" if missing else f": {e}"
        return None, f"叠加条件评估失败{detail}"


def shift_time(arr: np.ndarray, days: int) -> np.ndarray:
    """沿时间轴取 N 个交易日前的值 (前 days 行置 NaN, 与 polars shift 同语义)。

    NaN 在比较结果里一律不命中 (调用方统一 AND ~isnan), 即越界/缺数据
    fail-closed, 与 polars 路径 fill_null(False) 对齐。
    """
    if days <= 0:
        return arr
    out = np.full(arr.shape, np.nan, dtype=float)
    if days < arr.shape[0]:
        out[days:] = arr[:-days]
    return out


def overlay_matrix_mask(
    market_data: MarketDataMatrix, conditions: list[dict]
) -> tuple[np.ndarray | None, str | None]:
    """叠加条件 → (T,A) 布尔掩码 (matrix 路径)。出错返回 (None, errmsg)。

    在 market_data.fields (float 数组) 上元素级评估; NaN (缺数据日) 一律
    不命中, 与 polars 路径 fill_null(False) 同语义。leftDays/rightDays
    沿时间轴回看 N 个交易日 (越界前置 NaN → 不命中)。字符串字段在保存期
    已对 matrix_native 策略拒绝, 这里对 contains 再兜底拦截。
    """
    n_times = len(market_data.timestamp_labels)
    n_assets = len(market_data.symbols)
    mask = np.ones((n_times, n_assets), dtype=bool)
    for i, c in enumerate(conditions):
        op = c.get("op")
        fn = _OVERLAY_NP_OPS.get(op)
        if fn is None:
            return None, f"第 {i + 1} 个叠加条件: matrix 路径不支持运算符 {op!r}"
        left = str(c.get("left", ""))
        if left not in market_data.fields:
            return None, (
                f"叠加条件引用的列不在回测矩阵中: {left} (请检查扩展数据拉取/因子计算是否可用)"
            )
        left_days = int(c.get("leftDays", 0) or 0)
        right_days = int(c.get("rightDays", 0) or 0)
        left_arr = shift_time(np.asarray(market_data.fields[left], dtype=float), left_days)
        right = c.get("right")
        if isinstance(right, str) and right.startswith("field:"):
            col = right[len("field:") :]
            if col not in market_data.fields:
                return None, f"叠加条件引用的列不在回测矩阵中: {col}"
            right_arr = shift_time(np.asarray(market_data.fields[col], dtype=float), right_days)
            cond = fn(left_arr, right_arr) & ~np.isnan(left_arr) & ~np.isnan(right_arr)
        else:
            try:
                value = float(right)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return None, f"第 {i + 1} 个叠加条件: 右值必须是数字 (matrix 路径)"
            cond = fn(left_arr, value) & ~np.isnan(left_arr)
        mask &= cond
    return mask, None
