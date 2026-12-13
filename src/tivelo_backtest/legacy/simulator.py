"""Extracted TSP v1 matching/accounting, with explicit prepared inputs only."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from functools import partial
from operator import itemgetter
from types import SimpleNamespace
from typing import Literal

import numpy as np
import polars as pl

from .. import _rust_match
from ..research.matrix import MarketMatrix, build_market_matrix
from .panel_execution import PanelRows, prepare_panel


# Compatibility helpers imported by the TSP host.
def _matrix_entry_score(matrix: MarketMatrix, time_id: int, asset_id: int) -> float:
    source_time = int(matrix.entry_signal_time[time_id, asset_id])
    if source_time < 0:
        return 0.0
    return float(matrix.score[source_time, asset_id])


def _resolve_signal_id(panel: pl.DataFrame, idx: int, signal_ids: list[str] | None) -> str | None:
    """在触发行 idx 上, 从候选信号里找出 panel 列为 True 的那个, 返回其列名。

    多个信号同时为 True 时返回第一个匹配的 (信号 OR 关系, 回测只记录其一即可)。
    signal_ids 元素可能带 signal_/csg_ 前缀, 也可能是裸名 (如 "ma_golden_5_20")。
    """
    if not signal_ids:
        return None
    for sid in signal_ids:
        col = sid if (sid.startswith("signal_") or sid.startswith("csg_")) else f"signal_{sid}"
        if col not in panel.columns:
            continue
        try:
            if bool(panel[col][idx]):
                return col
        except (IndexError, TypeError):
            continue
    return None


def _apply_position_policy(
    config: MatcherConfig,
    candidates: list[tuple[str, float]],
    recent_returns: dict[str, np.ndarray],
    trades: list[TradeRecord],
    cash: float,
    equity: float,
    peak: float,
    open_positions: int,
    execution_stats: dict,
) -> tuple[np.ndarray, float]:
    """自定义仓位策略 → (候选权重, 总预算缩放)。矩阵/legacy 两路径共用。

    fail-closed 兜底: compute 抛错或输出非法时当日回退等权、scale=1, 并计入
    execution_stats["position_policy_fallback"] 供结果统计暴露 — 不中断整个回测,
    也绝不静默给出未经校验的仓位 (normalize_result 内强校验)。
    """
    n = len(candidates)
    fallback = (np.repeat(1.0 / n, n), 1.0)
    compute = config.position_policy_compute
    if n == 0 or compute is None:
        return fallback
    from .position_sizing import (  # 按需导入: 默认路径零加载成本
        Candidate,
        PortfolioState,
        PositionSizingContext,
        TradeSnapshot,
        normalize_result,
    )

    try:
        snapshots = tuple(
            TradeSnapshot(
                symbol=str(t.symbol),
                pnl_pct=float(t.pnl_pct),
                duration=int(t.duration),
                exit_reason=str(t.exit_reason),
            )
            for t in trades[-50:]
        )
        drawdown = (equity - peak) / peak if peak > 0 else 0.0
        ctx = PositionSizingContext(
            selected=tuple(Candidate(symbol=s, score=float(v)) for s, v in candidates),
            recent_returns={s: [float(x) for x in r] for s, r in recent_returns.items()},
            closed_trades=snapshots,
            portfolio=PortfolioState(
                cash=float(cash),
                equity=float(equity),
                drawdown=drawdown,
                open_positions=int(open_positions),
            ),
            params=dict(config.position_policy_params or {}),
        )
        weights, scale = normalize_result(compute(ctx), n)
        return np.asarray(weights, dtype=np.float64), scale
    except Exception:  # noqa: BLE001 — 用户代码运行期异常 → 当日兜底等权
        execution_stats["position_policy_fallback"] = (
            execution_stats.get("position_policy_fallback", 0) + 1
        )
        return fallback


@dataclass
class MatcherConfig:
    # matching 为向后兼容入口: 仅传 matching 时, entry_fill/exit_fill 都取 matching 的值。
    # 显式传入 entry_fill/exit_fill 时以二者为准 (允许建仓/清仓口径不同)。
    matching: Literal["close_t", "open_t", "open_t+1"] = "close_t"
    entry_fill: Literal["close_t", "open_t", "open_t+1"] | None = None
    exit_fill: Literal["close_t", "open_t+1", "signal_next_minute"] | None = None
    # 成本模型: 优先使用拆分口径 (佣金双边 + 印花税仅卖出 + 滑点双边)。
    # 未设 commission_pct 时回退到 fees_pct 作为双边佣金 (向后兼容, 无印花税)。
    fees_pct: float = 0.0002
    commission_pct: float | None = None
    stamp_tax_pct: float | None = None
    slippage_bps: float = 5.0
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    trailing_stop_pct: float | None = None
    trailing_take_profit_activate_pct: float | None = None
    trailing_take_profit_drawdown_pct: float | None = None
    max_hold_days: int | None = None
    max_positions: int = 10
    max_exposure_pct: float = 1.0
    score_min: float | None = None
    score_max: float | None = None
    initial_capital: float = 1_000_000.0
    position_sizing: Literal["equal", "score_weight", "policy"] = "equal"
    # 自定义仓位策略 (position_sizing="policy"): 运行期由 strategy 层解析注入,
    # 引擎不接触注册表/磁盘 — compute 为纯函数, params 为 META 默认值合并请求值。
    # 这两个字段不参与任何缓存键/序列化。
    position_policy_compute: Callable[..., object] | None = None
    position_policy_params: dict | None = None
    # 候选排序方向: 默认 True (高分优先, descending); 若策略 META["descending"]=False
    # (如市值/PE 越低分越优) 则按低分优先, 避免默认反向选到最差标的。
    score_descending: bool = True
    # 交易真实性与风控准确性开关:
    # - hold_limit_up: 涨停锁仓。开启后, 已知一字涨停不开盘卖飞固定止盈;
    #   close_t 收盘封板不触发收盘止盈或 max_hold (延后至开板)。
    # - take_profit_mode: 固定止盈触发时机 ("intraday" 盘中触及即走 / "close" 尾盘确认)。
    hold_limit_up: bool = False
    take_profit_mode: Literal["intraday", "close"] = "intraday"
    # 分钟K精确成交: 开启后, 信号触发日的成交价用当日分钟K优化
    # (有参考线→穿越价, 无参考线→VWAP)。数据缺失时降级为日K口径。
    minute_fill: bool = False
    # 回测资产类型: 分钟K按资产类型分开存储, 精确成交据此路由分钟分区 (不凭代码格式猜测)。
    asset_type: str = "stock"

    def __post_init__(self) -> None:
        # 解析最终口径: 优先 entry_fill/exit_fill, 否则回退到 matching (向后兼容)。
        if self.entry_fill is None:
            self.entry_fill = self.matching
        if self.exit_fill is None:
            self.exit_fill = self.matching

    def refines_daily_fill(self, side: str) -> bool:
        """只有次日开盘(open_t+1)买/卖才由分钟K微调成交价; close_t 锁定收盘价, open_t 锁定开盘价。"""
        timing = self.entry_fill if side == "buy" else self.exit_fill
        return self.minute_fill and timing == "open_t+1"

    def _commission_pct(self) -> float:
        # commission_pct 显式给出时优先, 否则回退 fees_pct (向后兼容双边佣金)。
        return self.commission_pct if self.commission_pct is not None else self.fees_pct

    def buy_cost_pct(self) -> float:
        # 买入腿: 佣金 + 滑点。
        return self._commission_pct() + self.slippage_bps / 10000.0

    def sell_cost_pct(self) -> float:
        # 卖出腿: 佣金 + 印花税 + 滑点。印花税未设时为 0 (向后兼容)。
        stamp = self.stamp_tax_pct if self.stamp_tax_pct is not None else 0.0
        return self._commission_pct() + stamp + self.slippage_bps / 10000.0


@dataclass
class TradeRecord:
    symbol: str
    entry_date: date
    exit_date: date
    entry_price: float
    exit_price: float
    pnl_pct: float
    duration: int
    exit_reason: str  # "signal" | "stop_loss" | "take_profit" | "trailing_stop" | "trailing_take_profit" | "max_hold" | "end"
    # 开盘先执行已挂单或到期的开盘退出。剩余持仓再检查风控，最后处理收盘退出。
    name: str = ""
    shares: float = 0.0
    lots: float = 0.0
    position_pct: float = 0.0
    entry_value: float = 0.0
    exit_value: float = 0.0
    pnl_amount: float = 0.0
    entry_score: float | None = None
    entry_signal_date: date | str | None = None
    exit_signal_date: date | str | None = None
    blocked_exit_days: int = 0
    # 触发买入/卖出的具体信号列名 (如 signal_ma_golden_5_20 / csg_xxx);
    # 仅当该腿由信号触发时填充, 止损/止盈/到期等非信号退出时 exit_signal_id 为 None。
    entry_signal_id: str | None = None
    exit_signal_id: str | None = None


@dataclass
class SimResult:
    equity_curve: list[dict]  # [{date, value}]
    drawdown_curve: list[dict]  # [{date, value}]
    trades: list[TradeRecord]
    per_symbol_stats: list[dict]
    stats: dict


@dataclass(frozen=True)
class SimulationOptions:
    """Controls expensive result materialization without changing matching semantics."""

    include_monte_carlo: bool = True
    include_curves: bool = True
    include_trades: bool = True
    include_per_symbol_stats: bool = True
    include_return_distribution: bool = True


class LegacySimulator:
    """Compatibility execution; no application settings, registry or data repository."""

    def __init__(self, *, minute_loader: Callable | None = None):
        self._minute_loader = minute_loader

    def _minute_data(self, symbols, dates, asset_type):
        return (
            {} if self._minute_loader is None else self._minute_loader(symbols, dates, asset_type)
        )

    def simulate(
        self,
        panel: pl.DataFrame,
        entries: pl.Series | None,
        exits: pl.Series | None,
        config: MatcherConfig,
        entry_signal_ids: list[str] | None = None,
        exit_signal_ids: list[str] | None = None,
    ) -> SimResult:
        """Run the original per-symbol policy using native matching."""
        if panel.is_empty():
            return self._empty_result()

        n = len(panel)
        panel_dates = panel["date"].to_numpy()
        panel_symbols = panel["symbol"].to_numpy()

        # 构建信号数组
        ent = np.zeros(n, dtype=bool)
        ext = np.zeros(n, dtype=bool)
        if entries is not None and len(entries) == n:
            ent = entries.to_numpy().astype(bool)
        if exits is not None and len(exits) == n:
            ext = exits.to_numpy().astype(bool)

        if not ent.any():
            return self._empty_result()

        symbols, index = np.unique(panel_symbols, return_inverse=True)
        fills = _rust_match.execute_simple_panel(
            (
                np.require(panel["open"].to_numpy(), dtype=np.float64, requirements="A"),
                np.require(panel["close"].to_numpy(), dtype=np.float64, requirements="A"),
            ),
            (ent.astype(np.uint8), ext.astype(np.uint8)),
            index.astype(np.uintp, copy=False),
            len(symbols),
            (
                config.entry_fill == "open_t+1",
                config.exit_fill == "open_t+1",
                config.entry_fill in ("open_t", "open_t+1"),
            ),
            (config.stop_loss_pct, config.max_hold_days, config.buy_cost_pct() + config.sell_cost_pct()),
        )
        trades = []
        for asset, entry_row, exit_row, entry_price, exit_price, pnl, duration, reason in fills:
            entered, exited = panel_dates[entry_row], panel_dates[exit_row]
            trades.append(TradeRecord(
                symbol=str(symbols[asset]),
                entry_date=entered.item() if hasattr(entered, "item") else entered,
                exit_date=exited.item() if hasattr(exited, "item") else exited,
                entry_price=round(entry_price, 4),
                exit_price=round(exit_price, 4),
                pnl_pct=round(pnl, 6),
                duration=duration,
                exit_reason=reason,
            ))
        # 净值曲线: 按出场日期归集收益
        all_dates_sorted = np.sort(np.unique(panel_dates))
        equity_curve, drawdown_curve = self._build_curves(
            trades, all_dates_sorted, config.initial_capital
        )

        # 统计
        date_min = panel_dates.min()
        date_max = panel_dates.max()
        d_min = date_min.item() if hasattr(date_min, "item") else date_min
        d_max = date_max.item() if hasattr(date_max, "item") else date_max
        stats = self._calc_stats(trades, config.initial_capital, d_min, d_max)
        per_symbol = self._calc_per_symbol(trades)

        return SimResult(
            equity_curve=equity_curve,
            drawdown_curve=drawdown_curve,
            trades=trades,
            per_symbol_stats=per_symbol,
            stats=stats,
        )

    def simulate_independent_candidates(
        self,
        panel: pl.DataFrame,
        entries: pl.Series | None,
        exits: pl.Series | None,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
        entry_signal_ids: list[str] | None = None,
        exit_signal_ids: list[str] | None = None,
    ) -> SimResult:
        """Execute every candidate independently on MarketMatrix asset columns."""
        if panel.is_empty():
            return self._empty_result()
        raw_candidates = (
            int(entries.fill_null(False).sum())
            if entries is not None and len(entries) == len(panel)
            else 0
        )
        if raw_candidates <= 0:
            return self._empty_result()
        matrix = build_market_matrix(
            panel,
            entries,
            exits,
            entry_delay_bars=1 if config.entry_fill == "open_t+1" else 0,
            exit_delay_bars=1 if config.exit_fill == "open_t+1" else 0,
            entry_signal_ids=entry_signal_ids,
            exit_signal_ids=exit_signal_ids,
            minute_exit_trigger=config.exit_fill == "signal_next_minute",
        )
        return self._simulate_independent_matrix(
            matrix,
            raw_candidates,
            config,
            progress_cb,
            cancel_event,
        )

    @staticmethod
    def _resolve_entry_prices(matrix: MarketMatrix, config: MatcherConfig) -> np.ndarray:
        """入场价矩阵: 分钟策略的逐格覆盖有限值处优先, 否则按 open/close 惯例。"""
        base = matrix.open if config.entry_fill in ("open_t", "open_t+1") else matrix.close
        if matrix.entry_price is None:
            return base
        return np.where(np.isfinite(matrix.entry_price), matrix.entry_price, base)

    def _run_native_matrix(
        self,
        matrix: MarketMatrix,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None,
        cancel_event: threading.Event | None,
        options: SimulationOptions,
        *,
        raw_candidates: int | None = None,
        panel: PanelRows | None = None,
    ) -> SimResult:
        dates = tuple(label[:10] for label in matrix.timestamp_labels)
        minutes = {}
        if config.minute_fill:
            times, assets = np.nonzero(matrix.entry | matrix.exit)
            if panel is None:
                trigger_dates = {dates[t] for t in times}
                symbols = {matrix.symbols[a] for a in assets}
                asset_type = config.asset_type
            else:
                trigger_dates = {dates[panel.dates[row]] for row in assets}
                symbols = {str(matrix.symbols[panel.assets[row]]) for row in assets}
                asset_type = (
                    "etf" if raw_candidates is None and all(
                        symbol.startswith("5") and symbol.endswith(".SH")
                        for symbol in list(symbols)[:5]
                    ) else "stock"
                )
            if trigger_dates and symbols:
                minutes = {
                    key: rows
                    for key, rows in self._minute_data(list(symbols), trigger_dates, asset_type).items()
                    if rows is not None and len(rows) > 0
                }

        def minute_price(day, asset, cell, kind):
            if kind in ("buy", "sell") and not config.refines_daily_fill(kind):
                return None
            rows = minutes.get((matrix.symbols[asset], dates[day]))
            if rows is None:
                return None
            if panel is None:
                scale = matrix.scale_at(day, asset)
                reference = float(matrix.reference_price[day, asset]) / scale
            else:
                scale = 1.0
                # The independent compatibility API used a NumPy row index
                # for entry lookups, which Polars 1.44 did not resolve.
                reference = (
                    float("nan") if raw_candidates is not None and kind == "buy"
                    else float(matrix.reference_price[0, cell])
                )
            reference = reference if np.isfinite(reference) and reference > 0 else None
            fill = (
                self._resolve_minute_exit_trigger(rows, reference)
                if kind == "trigger"
                else self._resolve_minute_fill(rows, reference, kind)
            )
            return None if fill is None else fill * scale

        def trade(payload):
            (asset, entry, exit_, signal_entry, signal_exit, entry_code, exit_code, cell), values, flags = payload
            (entry_price, exit_price, pnl, shares, lots, weight, cost, proceeds, gain, score) = values
            reason, duration, blocked = flags
            entry_ids, exit_ids = matrix.entry_signal_ids, matrix.exit_signal_ids
            return TradeRecord(
                symbol=matrix.symbols[asset] if panel is None else str(matrix.symbols[asset]),
                name=matrix.names[asset] if panel is None else str(panel.names[cell] or ""),
                entry_date=dates[entry],
                exit_date=dates[exit_],
                entry_price=round(entry_price, 4),
                exit_price=round(exit_price, 4),
                pnl_pct=round(pnl, 6),
                duration=duration,
                exit_reason=reason,
                shares=round(shares, 4),
                lots=round(lots, 2),
                position_pct=round(weight, 6),
                entry_value=round(cost, 2),
                exit_value=round(proceeds, 2),
                pnl_amount=round(gain, 2),
                entry_score=round(score, 2),
                entry_signal_date=dates[signal_entry],
                exit_signal_date=dates[signal_exit],
                blocked_exit_days=blocked,
                entry_signal_id=entry_ids[entry_code] if 0 <= entry_code < len(entry_ids) else None,
                exit_signal_id=exit_ids[exit_code] if 0 <= exit_code < len(exit_ids) else None,
            )

        def progress(done, total, day, equity):
            try:
                progress_cb({
                    "day": done, "total": total, "date": dates[day],
                    "equity": 0 if raw_candidates is not None else equity,
                })
            except Exception:
                pass

        def policy(day, selected, history, cash, equity, peak, count):
            candidates = [(str(matrix.symbols[a]), score) for a, _, score in selected]
            recent_returns = {}
            for (asset, cell, _), (symbol, _) in zip(selected, candidates, strict=True):
                if panel is None:
                    source = int(matrix.entry_signal_time[day, asset])
                    source = day if source < 0 else source
                    if config.entry_fill != "close_t" or (
                        matrix.entry_price is not None and np.isfinite(matrix.entry_price[day, asset])
                    ):
                        source = min(source, day - 1)
                    closes = matrix.close[max(0, source - 59) : source + 1, asset].astype(np.float64)
                else:
                    source = cell - int(config.entry_fill != "close_t")
                    closes = panel.closes[max(int(panel.first_row[asset]), source - 59) : source + 1]
                finite = closes[np.isfinite(closes)]
                if finite.size >= 2:
                    recent_returns[symbol] = np.diff(finite) / finite[:-1]
            counts = {}
            weights, scale = _apply_position_policy(
                config, candidates, recent_returns, [trade(row) for row in history],
                cash, equity, peak, count, counts,
            )
            return weights.tolist(), scale, counts.get("position_policy_fallback", 0)

        use_policy = config.position_sizing == "policy" and config.position_policy_compute is not None
        hooks = SimpleNamespace(
            cancelled=cancel_event.is_set if cancel_event is not None else None,
            progress=progress if progress_cb is not None else None,
            minute_price=minute_price if minutes else None,
            policy=policy if use_policy else None,
            rank=partial(sorted, key=itemgetter(2), reverse=config.score_descending),
        )
        # The fast path borrows contiguous float32/float64 arrays in place.
        # Normalize only externally constructed matrices with different layouts.
        fields = {}
        for name in (
            "open",
            "high",
            "low",
            "close",
            "score",
            "entry_price",
            "entry_post_high",
            "price_scale",
        ):
            array = getattr(matrix, name)
            if array is not None:
                dtype = array.dtype if array.dtype in (np.dtype("f4"), np.dtype("f8")) else np.float64
                normalized = np.require(array, dtype=dtype, requirements=("C", "A"))
                if normalized is not array:
                    fields[name] = normalized
        for names, dtype in (
            (("entry", "exit", "tradable", "limit_up_locked", "limit_down_locked"), np.uint8),
            (("entry_signal_time", "exit_signal_time"), np.int32),
            (("entry_signal_code", "exit_signal_code"), np.int16),
        ):
            for name in names:
                array = getattr(matrix, name)
                normalized = np.require(array, dtype=dtype, requirements=("C", "A"))
                if normalized is not array:
                    fields[name] = normalized
        for name in ("opening_exit_blocked", "opening_limits"):
            array = getattr(matrix, name)
            if array is not None:
                normalized = np.require(array, dtype=np.uint8, requirements=("C", "A"))
                if normalized is not array:
                    fields[name] = normalized

        working = replace(matrix, **fields) if fields else matrix
        limits = (
            (max(int(config.max_positions), 0), min(max(float(config.max_exposure_pct), 0.0), 1.0))
            if raw_candidates is None else (0, 0.0)
        )
        output = _rust_match.execute_matrix(
            working, config, hooks, limits,
            None if raw_candidates is None else max(raw_candidates, 0),
            None if panel is None else (panel.dates, panel.assets, len(matrix.symbols)),
        )
        trades = [trade(row) for row in output["trades"]]
        if raw_candidates is not None:
            daily_portfolio = [(dates[day], ret, slots) for day, ret, slots in output["daily_portfolio"]]
            result = self._calc_independent_candidate_result(
                trades,
                raw_candidates,
                output["counts"],
                options=options,
                daily_portfolio=daily_portfolio,
            )
        else:
            curve = output["curve"]
            values = [point[0] for point in curve]
            exposures = [point[3] for point in curve]
            statistics_started = time.perf_counter()
            stats = self._calc_portfolio_stats_from_values(
                values, exposures, trades, config.initial_capital,
                include_monte_carlo=options.include_monte_carlo,
            )
            if panel is None:
                stats["statistics_ms"] = round((time.perf_counter() - statistics_started) * 1000, 1)
            stats["execution"] = output["counts"]
            stats["pending_exit_positions"] = output["pending"]
            stats["terminal_settlement_count"] = output["settled"]
            result = SimResult(
                equity_curve=[
                    {"date": dates[day], "value": value, "cash": cash,
                     "positions": count, "exposure": exposure}
                    for day, (value, cash, count, exposure, _) in enumerate(curve)
                ] if options.include_curves else [],
                drawdown_curve=[
                    {"date": dates[day], "value": point[4]} for day, point in enumerate(curve)
                ] if options.include_curves else [],
                trades=trades if options.include_trades else [],
                per_symbol_stats=self._calc_per_symbol(trades) if options.include_per_symbol_stats else [],
                stats=stats,
            )
        if panel is None:
            result.stats["market_matrix_shape"] = list(matrix.shape)
            result.stats["market_matrix_bytes"] = matrix.nbytes
        return result

    def _simulate_independent_matrix(
        self,
        matrix: MarketMatrix,
        raw_candidates: int,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None,
        cancel_event: threading.Event | None,
        options: SimulationOptions | None = None,
    ) -> SimResult:
        return self._run_native_matrix(
            matrix, config, progress_cb, cancel_event, options or SimulationOptions(),
            raw_candidates=raw_candidates,
        )

    def simulate_independent_market_matrix(
        self,
        matrix: MarketMatrix,
        raw_candidates: int,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
        options: SimulationOptions | None = None,
    ) -> SimResult:
        """Run independent-candidate simulation on a prebuilt MarketMatrix."""
        return self._simulate_independent_matrix(
            matrix,
            raw_candidates,
            config,
            progress_cb,
            cancel_event,
            options,
        )

    def simulate_independent_candidates_legacy(
        self,
        panel: pl.DataFrame,
        entries: pl.Series | None,
        exits: pl.Series | None,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
        entry_signal_ids: list[str] | None = None,
        exit_signal_ids: list[str] | None = None,
    ) -> SimResult:
        """全量候选独立执行：每个买入信号都是独立样本, 不受资金/仓位限制。"""
        if panel.is_empty():
            return self._empty_result()


        # The original independent panel API used NumPy row indices for
        # entry annotations, which Polars 1.44 did not resolve.
        prepared = prepare_panel(panel, entries, exits, config, None, exit_signal_ids)
        if prepared is None:
            return self._empty_result()
        matrix, rows, raw_candidates = prepared
        return self._run_native_matrix(
            matrix, config, progress_cb, cancel_event, SimulationOptions(),
            raw_candidates=raw_candidates, panel=rows,
        )

    @staticmethod
    def _resolve_minute_fill(
        minute_arr: np.ndarray,
        ref_price: float | None,
        side: str,
    ) -> float | None:
        """用当日分钟K确定精确成交价。

        Args:
            minute_arr: float64 2D 数组, 列顺序 = _MINUTE_NUMERIC_COLS
                        [open(0), high(1), low(2), close(3), volume(4), amount(5)]
                        (缺失的尾部列直接不存在, 用 shape 判断)
            ref_price: 信号参考线价格 (如 MA5 值); None 表示无参考线
            side: "buy" 或 "sell", 决定穿越方向

        Returns:
            精确成交价, 或 None (降级到日K口径)
        """
        if minute_arr is None or len(minute_arr) == 0:
            return None
        rows = np.require(minute_arr, dtype=np.float64, requirements="A")
        return _rust_match.minute_price(rows, ref_price, "sell" if side == "sell" else "buy")

    @staticmethod
    def _resolve_minute_exit_trigger(
        minute_arr: np.ndarray,
        ref_price: float | None,
    ) -> float | None:
        """分钟收盘确认向下穿越后，返回下一分钟开盘价。"""
        if minute_arr is None or len(minute_arr) < 2:
            return None
        rows = np.require(minute_arr, dtype=np.float64, requirements="A")
        return _rust_match.minute_price(rows, ref_price, "trigger")

    def simulate_portfolio(
        self,
        panel: pl.DataFrame,
        entries: pl.Series | None,
        exits: pl.Series | None,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
        entry_signal_ids: list[str] | None = None,
        exit_signal_ids: list[str] | None = None,
    ) -> SimResult:
        """Account-level matcher backed by immutable ``time x asset`` arrays."""
        if panel.is_empty():
            return self._empty_result()

        matrix = build_market_matrix(
            panel,
            entries,
            exits,
            entry_delay_bars=1 if config.entry_fill == "open_t+1" else 0,
            exit_delay_bars=1 if config.exit_fill == "open_t+1" else 0,
            entry_signal_ids=entry_signal_ids,
            exit_signal_ids=exit_signal_ids,
            minute_exit_trigger=config.exit_fill == "signal_next_minute",
        )
        if not matrix.entry.any():
            return self._empty_result()
        return self._simulate_portfolio_matrix(matrix, config, progress_cb, cancel_event)

    def simulate_market_matrix(
        self,
        matrix: MarketMatrix,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
        options: SimulationOptions | None = None,
    ) -> SimResult:
        """Run the production matcher on a prebuilt MarketMatrix."""
        if matrix.opening_exit_blocked is None and not matrix.entry.any():
            return self._empty_result()
        return self._simulate_portfolio_matrix(matrix, config, progress_cb, cancel_event, options)

    def _simulate_portfolio_matrix(
        self,
        matrix: MarketMatrix,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None,
        cancel_event: threading.Event | None,
        options: SimulationOptions | None = None,
    ) -> SimResult:
        return self._run_native_matrix(
            matrix, config, progress_cb, cancel_event, options or SimulationOptions(),
        )

    def simulate_portfolio_legacy(
        self,
        panel: pl.DataFrame,
        entries: pl.Series | None,
        exits: pl.Series | None,
        config: MatcherConfig,
        progress_cb: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
        entry_signal_ids: list[str] | None = None,
        exit_signal_ids: list[str] | None = None,
    ) -> SimResult:
        """账户级组合回测：日线信号 → 成交约束 → 仓位/现金撮合。"""
        if panel.is_empty():
            return self._empty_result()


        prepared = prepare_panel(panel, entries, exits, config, entry_signal_ids, exit_signal_ids)
        if prepared is None:
            return self._empty_result()
        matrix, rows, _ = prepared
        return self._run_native_matrix(
            matrix, config, progress_cb, cancel_event, SimulationOptions(), panel=rows,
        )

    @staticmethod
    def _reconcile_terminal_curve(
        equity_values,
        exposure_values,
        equity_curve,
        drawdown_curve,
        *,
        initial_capital,
        cash,
        market_value,
        positions,
    ) -> None:
        """Include terminal fallback proceeds/costs in the last observed value.

        Both portfolio engines already record a synthetic settlement for
        positions blocked at the end. Statistics and exports must consume
        the same settlement, including when curve output is disabled.
        """
        if not equity_values:
            return
        equity = round(float(cash + market_value), 2)
        exposure = round(float(market_value / equity), 4) if equity > 0 else 0.0
        equity_values[-1], exposure_values[-1] = equity, exposure
        if equity_curve:
            equity_curve[-1].update(
                value=equity,
                cash=round(float(cash), 2),
                positions=positions,
                exposure=exposure,
            )
        if drawdown_curve:
            peak = max(float(initial_capital), max(equity_values))
            drawdown_curve[-1]["value"] = round((equity - peak) / peak, 4) if peak > 0 else 0.0

    @staticmethod
    def _build_curves(
        trades: list[TradeRecord],
        all_dates: np.ndarray,
        initial_capital: float,
    ) -> tuple[list[dict], list[dict]]:
        """从交易记录构建日频净值曲线和回撤曲线。

        资金模型: 每笔交易等权分配 (1/N_capital)，N_capital = 同时持仓数上限。
        简化版: 按出场日归集所有已平仓交易的平均收益作为当日组合收益。
        """
        if not trades or len(all_dates) == 0:
            return [], []

        # 按出场日归集 pnl
        exit_pnl: dict[str, list[float]] = {}
        for t in trades:
            d_str = str(t.exit_date)
            exit_pnl.setdefault(d_str, []).append(t.pnl_pct)

        equity = initial_capital
        peak = initial_capital
        curve: list[dict] = []
        dd_curve: list[dict] = []

        for d in all_dates:
            d_str = str(d.item() if hasattr(d, "item") else d)
            pnls = exit_pnl.get(d_str, [])
            # 当日组合收益 = 该日所有出场交易的平均收益
            daily_ret = float(np.mean(pnls)) if pnls else 0.0
            equity *= 1 + daily_ret
            peak = max(peak, equity)
            dd = (equity - peak) / peak if peak > 0 else 0.0
            curve.append({"date": d_str[:10], "value": round(equity, 2)})
            dd_curve.append({"date": d_str[:10], "value": round(dd, 4)})

        return curve, dd_curve

    @staticmethod
    def _sortino_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float | None:
        """Sortino 比率: 用下行偏差 (仅惩罚负收益) 替代总标准差, 年化。

        下行偏差 = sqrt(mean(min(r, 0)^2)), MAR=0 的目标半方差 (对全部样本求均, 非仅负样本)。
        无下行波动 (无亏损) 时 Sortino 未定义, 返回 None (与 profit_factor 的 None 约定一致,
        不虚报 0 或 inf)。样本不足 (<2) 返回 0.0 (与 sharpe 的退化约定一致)。
        """
        returns = returns[np.isfinite(returns)]  # 剔除 inf/nan, 防止污染均值/序列化出非法 JSON
        if len(returns) < 2:
            return 0.0
        mean = float(np.mean(returns))
        downside = np.minimum(returns, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside**2)))
        if downside_dev <= 0:
            return None
        return mean / downside_dev * float(np.sqrt(periods_per_year))

    @staticmethod
    def _mc_drawdown_percentiles(pnls: np.ndarray, n_sims: int = 1000) -> dict:
        """自助重抽样交易序列, 估计最大回撤的分布 — 回答"仅因成交顺序运气, 回撤能有多坏"。

        对每笔收益有放回重抽样 n_sims 次, 各自算最大回撤, 取分位:
        - mc_maxdd_p50: 中位场景最大回撤
        - mc_maxdd_p95: 95% 置信最坏场景 (= 分布 5 分位, 更负)

        固定种子保证可复现/可测。样本 <3 无统计意义, 返回 None。
        大样本 (如 full 模式数千笔) 时按 2M 单元上限压降模拟次数, 防止瞬时数组 OOM。
        """
        pnls = pnls[np.isfinite(pnls)]  # 剔除 inf/nan, 否则 cumprod 传播 nan 导致分位为 nan
        # 防御: 单笔 pnl <= -100% 时 (1+pnl) <= 0 会让 cumprod 符号翻转/得非正净值, 回撤失真。
        # 回测有止损, 实际不会发生; 兜底 clip 到 -99.99% 保证 (1+pnl) 恒正。
        pnls = np.clip(pnls, -0.9999, None)
        n = len(pnls)
        if n < 3:
            return {"mc_maxdd_p50": None, "mc_maxdd_p95": None}
        # 内存护栏: samples/equity/peak/dd 各占 eff_sims*n*8B, 控总单元 <= 2M (~64MB 峰值)
        eff_sims = min(n_sims, max(200, 2_000_000 // n))
        rng = np.random.default_rng(42)
        samples = rng.choice(pnls, size=(eff_sims, n), replace=True)
        equity = np.cumprod(1.0 + samples, axis=1)
        peak = np.maximum.accumulate(equity, axis=1)
        np.maximum(peak, 1.0, out=peak)
        dd = (equity - peak) / peak
        maxdds = dd.min(axis=1)
        return {
            "mc_maxdd_p50": round(float(np.percentile(maxdds, 50)), 4),
            "mc_maxdd_p95": round(float(np.percentile(maxdds, 5)), 4),
        }

    @staticmethod
    def _per_trade_block(pnls: np.ndarray, durations: np.ndarray) -> dict:
        """per-trade 明细字段: best/worst/median_pnl/avg_holding_days。"""
        pnls = pnls[np.isfinite(pnls)]  # 剔除 inf/nan, 防 best/worst 出非法值
        durations = durations[np.isfinite(durations)] if len(durations) else durations
        if not len(pnls):
            return {"best": 0.0, "worst": 0.0, "median_pnl": 0.0, "avg_holding_days": 0.0}
        return {
            "best": round(float(np.max(pnls)), 4),
            "worst": round(float(np.min(pnls)), 4),
            "median_pnl": round(float(np.median(pnls)), 4),
            "avg_holding_days": round(float(np.mean(durations)), 1) if len(durations) else 0.0,
        }

    @staticmethod
    def _calc_stats(
        trades: list[TradeRecord],
        initial_capital: float,
        start: date,
        end: date,
        *,
        include_monte_carlo: bool = True,
    ) -> dict:
        if not trades:
            return {"total_return": 0, "n_trades": 0}

        pnls = np.array([t.pnl_pct for t in trades])
        n_trades = len(trades)

        # 从净值曲线推算总收益 (等权组合)
        cumulative = 1.0
        for p in pnls:
            cumulative *= 1 + p
        # 修正: 等权组合的总收益不等于各笔复乘，用曲线终点更准
        # 但这里作为简化，用各笔复乘作为近似
        total_return = cumulative - 1.0

        # 年化
        n_days = max((end - start).days, 1)
        years = n_days / 365.25
        if total_return > -1.0 and years > 0:
            annual_return = (1 + total_return) ** (1 / years) - 1
        else:
            annual_return = total_return

        # 胜率
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        win_rate = len(wins) / n_trades

        # 盈亏比
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss = abs(float(np.mean(losses))) if len(losses) > 0 else 0.0
        profit_factor = (
            avg_win / avg_loss if avg_loss > 0 else (float("inf") if avg_win > 0 else 0.0)
        )

        # 最大回撤 — 用交易序列近似
        equity = initial_capital
        peak = initial_capital
        max_dd = 0.0
        for p in pnls:
            equity *= 1 + p
            peak = max(peak, equity)
            dd = (equity - peak) / peak
            max_dd = min(max_dd, dd)

        # 夏普 — 用交易收益标准差近似
        # 样本标准差 (ddof=1): 与主流回测库惯例一致; 单样本 std=nan → 守卫为 0
        _std = float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0
        sharpe = float(np.mean(pnls) / _std) * np.sqrt(252) if _std > 0 else 0.0

        # Sortino: 刻意沿用本函数 sharpe 的逐笔收益 x sqrt(252) 基准。逐笔年化非严格正确,
        # 但保证同一函数内 sharpe/sortino 口径一致可比 (内部一致 > 局部绝对)。仅惩罚下行波动。
        sortino = LegacySimulator._sortino_ratio(pnls)

        # Calmar
        calmar = annual_return / abs(max_dd) if abs(max_dd) > 0.001 else 0.0

        durations = np.array([t.duration for t in trades], dtype=float)
        stats = {
            "total_return": round(float(total_return), 4),
            "annual_return": round(float(annual_return), 4),
            "max_drawdown": round(float(max_dd), 4),
            "sharpe": round(float(sharpe), 2),
            "sortino": round(float(sortino), 2) if sortino is not None else None,
            "calmar": round(float(calmar), 2),
            "win_rate": round(float(win_rate), 4),
            "profit_factor": round(float(profit_factor), 2) if np.isfinite(profit_factor) else None,
            "n_trades": n_trades,
            "avg_pnl": round(float(np.mean(pnls)), 4),
            "avg_win": round(avg_win, 4),
            "avg_loss": round(avg_loss, 4),
            **LegacySimulator._per_trade_block(pnls, durations),
        }
        if include_monte_carlo:
            stats.update(LegacySimulator._mc_drawdown_percentiles(pnls))
        return stats

    @staticmethod
    def _calc_per_symbol(trades: list[TradeRecord]) -> list[dict]:
        if not trades:
            return []
        by_sym: dict[str, dict] = {}
        for t in trades:
            s = t.symbol
            d = by_sym.setdefault(
                s,
                {
                    "symbol": s,
                    "n_trades": 0,
                    "total_return": 1.0,
                    "best": -999.0,
                    "worst": 999.0,
                    "wins": 0,
                    "pnls": [],
                },
            )
            d["n_trades"] += 1
            d["pnls"].append(t.pnl_pct)
            d["total_return"] *= 1 + t.pnl_pct
            d["best"] = max(d["best"], t.pnl_pct)
            d["worst"] = min(d["worst"], t.pnl_pct)
            if t.pnl_pct > 0:
                d["wins"] += 1

        result = []
        for d in by_sym.values():
            result.append(
                {
                    "symbol": d["symbol"],
                    "n_trades": d["n_trades"],
                    "total_return": round(d["total_return"] - 1.0, 4),
                    "win_rate": round(d["wins"] / d["n_trades"], 4) if d["n_trades"] > 0 else 0.0,
                    "best": round(d["best"], 4),
                    "worst": round(d["worst"], 4),
                }
            )
        return sorted(result, key=lambda x: x["total_return"], reverse=True)

    @staticmethod
    def _fallback_independent_daily_series(
        trades: list[TradeRecord],
    ) -> list[tuple[str, float, int]]:
        """Decompose multi-day closed trades across their holding window when no price ledger exists."""
        ordered_dates = sorted(
            {
                d
                for t in trades
                for d in (str(t.entry_date)[:10], str(t.exit_date)[:10])
            }
        )
        date_to_idx = {d: i for i, d in enumerate(ordered_dates)}
        ret_sum = np.zeros(len(ordered_dates), dtype=np.float64)
        counts = np.zeros(len(ordered_dates), dtype=np.int64)
        min_idx: int | None = None
        max_idx: int | None = None

        for t in trades:
            exit_idx = date_to_idx[str(t.exit_date)[:10]]
            d = max(int(t.duration or 1), 1)
            start_idx = max(0, exit_idx - d + 1)
            span = exit_idx - start_idx + 1
            safe_pnl = max(float(t.pnl_pct), -0.9999)
            daily_r = safe_pnl if span == 1 else (1.0 + safe_pnl) ** (1.0 / span) - 1.0
            ret_sum[start_idx : exit_idx + 1] += daily_r
            counts[start_idx : exit_idx + 1] += 1
            if min_idx is None or start_idx < min_idx:
                min_idx = start_idx
            if max_idx is None or exit_idx > max_idx:
                max_idx = exit_idx

        if min_idx is None or max_idx is None:
            return []
        series: list[tuple[str, float, int]] = []
        for idx in range(min_idx, max_idx + 1):
            cnt = int(counts[idx])
            ret = max(float(ret_sum[idx]) / cnt, -0.9999) if cnt > 0 else 0.0
            series.append((ordered_dates[idx], ret, cnt))
        return series

    @staticmethod
    def _calc_independent_candidate_result(
        trades: list[TradeRecord],
        n_candidates: int,
        execution_stats: dict[str, int],
        *,
        options: SimulationOptions | None = None,
        daily_portfolio: list[tuple[str, float, int]] | None = None,
    ) -> SimResult:
        """全量独立候选统计：按每日在持仓位等权核算组合曲线，并汇总逐笔样本表现。"""
        options = options or SimulationOptions()
        if not trades:
            return SimResult(
                equity_curve=[],
                drawdown_curve=[],
                trades=[],
                per_symbol_stats=[],
                stats={
                    "mode": "full",
                    "full_kind": "candidate_execution",
                    "error": "no executable trades",
                    "n_candidates": int(n_candidates),
                    "n_trades": 0,
                    "execution": execution_stats,
                },
            )

        pnls = np.array([t.pnl_pct for t in trades], dtype=float)
        durations = np.array([t.duration for t in trades], dtype=float)
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        avg_win = float(np.mean(wins)) if len(wins) else 0.0
        avg_loss = abs(float(np.mean(losses))) if len(losses) else 0.0

        daily_rows = (
            daily_portfolio
            if daily_portfolio is not None
            else LegacySimulator._fallback_independent_daily_series(trades)
        )

        equity_curve: list[dict] = []
        drawdown_curve: list[dict] = []
        equity = 1.0
        peak = 1.0
        max_drawdown = 0.0
        daily_avg: list[float] = []
        for d_str, avg_ret, positions in daily_rows:
            daily_avg.append(avg_ret)
            equity *= 1.0 + avg_ret
            peak = max(peak, equity)
            dd = (equity - peak) / peak if peak > 0 else 0.0
            max_drawdown = min(max_drawdown, dd)
            if options.include_curves:
                equity_curve.append(
                    {
                        "date": d_str,
                        "value": round(float(equity), 4),
                        "positions": int(positions),
                    }
                )
                drawdown_curve.append(
                    {
                        "date": d_str,
                        "value": round(float(dd), 4),
                    }
                )

        statistics_started = time.perf_counter()
        total_return = equity - 1.0
        annual_return: float | None
        if total_return <= -1.0:
            annual_return = total_return
        else:
            log_annual = math.log1p(total_return) * (252.0 / max(len(daily_avg), 1))
            annual_return = math.expm1(log_annual) if abs(log_annual) < 700.0 else None

        daily = np.array(daily_avg, dtype=float)
        # 样本标准差 (ddof=1), 与主流回测库惯例一致
        _std = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
        sharpe = float(np.mean(daily) / _std * np.sqrt(252)) if _std > 0 else 0.0
        sortino = LegacySimulator._sortino_ratio(daily)
        calmar = (
            round(float(annual_return / abs(max_drawdown)), 2)
            if annual_return is not None and abs(max_drawdown) > 0.001
            else 0.0
        )

        active_days = sum(1 for _, _, pos in daily_rows if pos > 0) or len(daily_rows)
        stats = {
            "mode": "full",
            "full_kind": "candidate_execution",
            "n_candidates": int(n_candidates),
            "n_trades": int(len(trades)),
            "n_days": int(len(daily_rows)),
            "avg_daily_candidates": round(float(len(trades) / max(active_days, 1)), 1),
            "avg_return": round(float(np.mean(pnls)), 4),
            "median_return": round(float(np.median(pnls)), 4),
            "win_rate": round(float(len(wins) / len(pnls)), 4) if len(pnls) else 0.0,
            "profit_factor": round(float(avg_win / avg_loss), 2) if avg_loss > 0 else None,
            "best": round(float(np.max(pnls)), 4),
            "worst": round(float(np.min(pnls)), 4),
            "avg_duration": round(float(np.mean(durations)), 1) if len(durations) else 0.0,
            "total_return": round(float(total_return), 4),
            "annual_return": round(float(annual_return), 4)
            if annual_return is not None
            else None,
            "max_drawdown": round(float(max_drawdown), 4),
            "sharpe": round(float(sharpe), 2),
            "sortino": round(float(sortino), 2) if sortino is not None else None,
            "calmar": calmar,
            "execution": execution_stats,
        }
        if options.include_return_distribution:
            lo, hi, nbins = -0.20, 0.20, 20
            clipped = np.clip(pnls, lo, hi)
            counts, edges = np.histogram(clipped, bins=nbins, range=(lo, hi))
            stats["return_distribution"] = [
                {
                    "range": f"{(edges[i] * 100):+.0f}~{(edges[i + 1] * 100):+.0f}%",
                    "count": int(counts[i]),
                    "ratio": round(float(counts[i] / pnls.size), 4) if pnls.size else 0.0,
                }
                for i in range(nbins)
            ]
        if options.include_monte_carlo:
            stats.update(LegacySimulator._mc_drawdown_percentiles(pnls))
        stats["statistics_ms"] = round(
            (time.perf_counter() - statistics_started) * 1000,
            1,
        )

        return SimResult(
            equity_curve=equity_curve if options.include_curves else [],
            drawdown_curve=drawdown_curve if options.include_curves else [],
            trades=trades if options.include_trades else [],
            per_symbol_stats=(
                LegacySimulator._calc_per_symbol(trades) if options.include_per_symbol_stats else []
            ),
            stats=stats,
        )

    @staticmethod
    def _calc_portfolio_stats(
        equity_curve: list[dict],
        trades: list[TradeRecord],
        initial_capital: float,
        *,
        include_monte_carlo: bool = True,
    ) -> dict:
        equity_values = [float(row["value"]) for row in equity_curve]
        exposure_values = [float(row.get("exposure", 0.0)) for row in equity_curve]
        return LegacySimulator._calc_portfolio_stats_from_values(
            equity_values,
            exposure_values,
            trades,
            initial_capital,
            include_monte_carlo=include_monte_carlo,
        )

    @staticmethod
    def _calc_portfolio_stats_from_values(
        equity_values: list[float],
        exposure_values: list[float],
        trades: list[TradeRecord],
        initial_capital: float,
        *,
        include_monte_carlo: bool = True,
    ) -> dict:
        if not equity_values:
            return {"total_return": 0, "n_trades": 0}
        final_equity = float(equity_values[-1])
        total_return = final_equity / initial_capital - 1 if initial_capital > 0 else 0.0
        values = np.array(equity_values, dtype=float)
        daily = values[1:] / values[:-1] - 1 if len(values) > 1 else np.array([])
        annual_return = (
            (1 + total_return) ** (252 / max(len(equity_values), 1)) - 1
            if total_return > -1
            else total_return
        )
        peaks = np.maximum.accumulate(np.maximum(values, initial_capital))
        drawdowns = values / peaks - 1
        max_drawdown = float(drawdowns.min()) if len(drawdowns) else 0.0
        # 样本标准差 (ddof=1), 与主流回测库惯例一致
        _std = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
        sharpe = float(np.mean(daily) / _std * np.sqrt(252)) if _std > 0 else 0.0
        sortino = LegacySimulator._sortino_ratio(daily)
        pnls = np.array([t.pnl_pct for t in trades], dtype=float) if trades else np.array([])
        durations = np.array([t.duration for t in trades], dtype=float) if trades else np.array([])
        exposures = np.array(exposure_values, dtype=float)
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        avg_win = float(np.mean(wins)) if len(wins) else 0.0
        avg_loss = abs(float(np.mean(losses))) if len(losses) else 0.0
        stats = {
            "total_return": round(float(total_return), 4),
            "annual_return": round(float(annual_return), 4),
            "max_drawdown": round(float(max_drawdown), 4),
            "sharpe": round(float(sharpe), 2),
            "sortino": round(float(sortino), 2) if sortino is not None else None,
            "calmar": round(float(annual_return / abs(max_drawdown)), 2)
            if abs(max_drawdown) > 0.001
            else 0.0,
            "win_rate": round(float(len(wins) / len(pnls)), 4) if len(pnls) else 0.0,
            "profit_factor": round(float(avg_win / avg_loss), 2) if avg_loss > 0 else None,
            "n_trades": len(trades),
            "avg_pnl": round(float(np.mean(pnls)), 4) if len(pnls) else 0.0,
            "avg_win": round(avg_win, 4),
            "avg_loss": round(avg_loss, 4),
            **LegacySimulator._per_trade_block(pnls, durations),
            "final_equity": round(final_equity, 2),
            "initial_capital": round(float(initial_capital), 2),
            "avg_exposure": round(float(np.mean(exposures)), 4) if len(exposures) else 0.0,
            "max_exposure": round(float(np.max(exposures)), 4) if len(exposures) else 0.0,
        }
        if include_monte_carlo:
            stats.update(LegacySimulator._mc_drawdown_percentiles(pnls))
        return stats

    @staticmethod
    def _date_str(value) -> str:
        value = value.item() if hasattr(value, "item") else value
        return str(value)[:10]

    @staticmethod
    def _empty_result() -> SimResult:
        return SimResult(
            equity_curve=[],
            drawdown_curve=[],
            trades=[],
            per_symbol_stats=[],
            stats={"error": "no data or no signals"},
        )

    @staticmethod
    def cross_section_rank(panel: pl.DataFrame, col: str) -> pl.DataFrame:
        return panel.with_columns(
            pl.col(col).rank(method="random").over("date").alias(f"{col}_rank")
        )

    @staticmethod
    def cross_section_qcut(panel: pl.DataFrame, col: str, n_groups: int) -> pl.DataFrame:
        return panel.with_columns(
            pl.col(col)
            .qcut(n_groups, labels=[f"Q{i + 1}" for i in range(n_groups)])
            .over("date")
            .alias("_group")
        )
