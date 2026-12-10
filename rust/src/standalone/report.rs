use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::matrix_execution::{Output, Trade, numpy_sum, rounded};

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct ReportOptions {
    include_monte_carlo: bool,
    include_curves: bool,
    include_trades: bool,
    include_per_symbol_stats: bool,
    include_return_distribution: bool,
}

impl Default for ReportOptions {
    fn default() -> Self {
        Self {
            include_monte_carlo: true,
            include_curves: true,
            include_trades: true,
            include_per_symbol_stats: true,
            include_return_distribution: true,
        }
    }
}

#[derive(Serialize)]
struct TradeRecord<'a> {
    symbol: &'a str,
    name: &'a str,
    entry_date: &'a str,
    exit_date: &'a str,
    entry_price: f64,
    exit_price: f64,
    pnl_pct: f64,
    duration: usize,
    exit_reason: &'static str,
    shares: f64,
    lots: f64,
    position_pct: f64,
    entry_value: f64,
    exit_value: f64,
    pnl_amount: f64,
    entry_score: f64,
    entry_signal_date: &'a str,
    exit_signal_date: &'a str,
    blocked_exit_days: usize,
    entry_signal_id: Option<&'a str>,
    exit_signal_id: Option<&'a str>,
}

impl<'a> TradeRecord<'a> {
    fn new(trade: Trade, dates: &'a [String], symbols: &'a [String], names: &'a [String]) -> Self {
        let ((asset, entry, exit, signal_entry, signal_exit, _, _, _), values, flags) = trade;
        let (entry_price, exit_price, pnl, shares, lots, weight, cost, proceeds, gain, score) =
            values;
        let (reason, duration, blocked) = flags;
        Self {
            symbol: &symbols[asset],
            name: &names[asset],
            entry_date: &dates[entry],
            exit_date: &dates[exit],
            entry_price: rounded(entry_price, 4),
            exit_price: rounded(exit_price, 4),
            pnl_pct: rounded(pnl, 6),
            duration,
            exit_reason: reason,
            shares: rounded(shares, 4),
            lots: rounded(lots, 2),
            position_pct: rounded(weight, 6),
            entry_value: rounded(cost, 2),
            exit_value: rounded(proceeds, 2),
            pnl_amount: rounded(gain, 2),
            entry_score: rounded(score, 2),
            entry_signal_date: &dates[signal_entry],
            exit_signal_date: &dates[signal_exit],
            blocked_exit_days: blocked,
            entry_signal_id: None,
            exit_signal_id: None,
        }
    }
}

#[derive(Serialize)]
pub(super) struct Report<'a> {
    equity_curve: Vec<Value>,
    drawdown_curve: Vec<Value>,
    trades: Vec<TradeRecord<'a>>,
    per_symbol_stats: Vec<Value>,
    pub(super) stats: Value,
}

impl Report<'_> {
    fn with_stats(stats: Value) -> Self {
        Self {
            equity_curve: Vec::new(),
            drawdown_curve: Vec::new(),
            trades: Vec::new(),
            per_symbol_stats: Vec::new(),
            stats,
        }
    }
}

pub(super) fn empty() -> Report<'static> {
    Report::with_stats(json!({"error": "no data or no signals"}))
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        numpy_sum(values) / values.len() as f64
    }
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let index = (sorted.len() - 1) as f64 * fraction;
    let whole = index as usize;
    let weight = index.fract();
    let value = sorted[whole];
    if weight == 0.0 {
        value
    } else {
        let delta = sorted[whole + 1] - value;
        if weight < 0.5 {
            value + delta * weight
        } else {
            sorted[whole + 1] - delta * (1.0 - weight)
        }
    }
}

fn ratios(daily: &[f64]) -> (f64, Option<f64>) {
    if daily.len() < 2 {
        return (0.0, Some(0.0));
    }
    let mean_return = mean(daily);
    let squares: Vec<_> = daily.iter().map(|r| (r - mean_return).powi(2)).collect();
    let stdev = (numpy_sum(&squares) / (daily.len() - 1) as f64).sqrt();
    let annualize = 252.0_f64.sqrt();
    let sharpe = if stdev > 0.0 {
        mean_return / stdev * annualize
    } else {
        0.0
    };
    let downside: Vec<_> = daily.iter().map(|r| r.min(0.0).powi(2)).collect();
    let deviation = mean(&downside).sqrt();
    let sortino = (deviation > 0.0).then(|| rounded(mean_return / deviation * annualize, 2));
    (rounded(sharpe, 2), sortino)
}

fn drawdown(values: impl IntoIterator<Item = f64>, mut peak: f64) -> f64 {
    values.into_iter().fold(0.0_f64, |drawdown, value| {
        peak = peak.max(value);
        drawdown.min(value / peak - 1.0)
    })
}

struct Returns {
    values: Vec<f64>,
    best: f64,
    worst: f64,
    median: f64,
    duration: f64,
    avg: f64,
    avg_win: f64,
    avg_loss: f64,
    win_rate: f64,
    profit_factor: Option<f64>,
}

impl Returns {
    fn from_trades(trades: &[TradeRecord<'_>]) -> Self {
        let values: Vec<_> = trades
            .iter()
            .map(|trade| trade.pnl_pct)
            .filter(|pnl| pnl.is_finite())
            .collect();
        let durations: Vec<_> = trades.iter().map(|trade| trade.duration as f64).collect();
        let (wins, losses): (Vec<_>, Vec<_>) =
            values.iter().copied().partition(|&value| value > 0.0);
        let avg_win = mean(&wins);
        let avg_loss = mean(&losses).abs();
        let mut sorted = values.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        Self {
            avg: mean(&values),
            win_rate: if values.is_empty() {
                0.0
            } else {
                wins.len() as f64 / values.len() as f64
            },
            profit_factor: (avg_loss > 0.0).then(|| rounded(avg_win / avg_loss, 2)),
            avg_win,
            avg_loss,
            best: sorted.last().copied().unwrap_or(0.0),
            worst: sorted.first().copied().unwrap_or(0.0),
            median: if sorted.is_empty() {
                0.0
            } else {
                percentile(&sorted, 0.5)
            },
            duration: mean(&durations),
            values,
        }
    }

    fn distribution(&self) -> Vec<Value> {
        const MIN: f64 = -0.20;
        const MAX: f64 = 0.20;
        const BINS: usize = 20;
        let mut edges: [f64; BINS + 1] =
            std::array::from_fn(|i| MIN + i as f64 * ((MAX - MIN) / BINS as f64));
        edges[BINS] = MAX;
        let mut counts = [0; BINS];
        for &value in &self.values {
            let edge = edges.partition_point(|&edge| edge <= value.clamp(MIN, MAX));
            counts[(edge - 1).min(BINS - 1)] += 1;
        }
        counts
            .into_iter()
            .enumerate()
            .map(|(i, count)| {
                json!({
                    "range": format!("{:+.0}~{:+.0}%", edges[i] * 100.0, edges[i + 1] * 100.0),
                    "count": count,
                    "ratio": rounded(count as f64 / self.values.len() as f64, 4),
                })
            })
            .collect()
    }
}

// NumPy default_rng(42) uses PCG64. Match the existing report's fixed stream
// and bounded sampling so changing the runtime does not change its estimates.
struct BootstrapRng {
    state: u128,
    hi: Option<u32>,
}

impl BootstrapRng {
    fn new() -> Self {
        Self {
            state: 274674114334540486603088602300644985544,
            hi: None,
        }
    }

    fn next64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(332724090758049132448979897138935081983);
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    fn next32(&mut self) -> u32 {
        if let Some(hi) = self.hi.take() {
            return hi;
        }
        let value = self.next64();
        self.hi = Some((value >> 32) as u32);
        value as u32
    }

    fn sample(&mut self, size: usize) -> usize {
        if let Ok(n) = u32::try_from(size) {
            let threshold = n.wrapping_neg() % n;
            loop {
                let product = u64::from(self.next32()) * u64::from(n);
                if product as u32 >= threshold {
                    return (product >> 32) as usize;
                }
            }
        }
        let n = size as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let product = u128::from(self.next64()) * u128::from(n);
            if product as u64 >= threshold {
                return (product >> 64) as usize;
            }
        }
    }
}

fn bootstrap(stats: &mut Value, pnls: &[f64]) {
    if pnls.len() < 3 {
        stats["mc_maxdd_p50"] = Value::Null;
        stats["mc_maxdd_p95"] = Value::Null;
        return;
    }
    let n = pnls.len();
    let growth: Vec<_> = pnls.iter().map(|pnl| 1.0 + pnl.max(-0.9999)).collect();
    let mut rng = BootstrapRng::new();
    let simulations = (2_000_000 / n).clamp(200, 1000);
    let mut estimates = Vec::with_capacity(simulations);
    for _ in 0..simulations {
        let mut equity = growth[rng.sample(n)];
        let mut peak = equity;
        let mut worst = 0.0_f64;
        for _ in 1..n {
            equity *= growth[rng.sample(n)];
            peak = peak.max(equity);
            worst = worst.min((equity - peak) / peak);
        }
        estimates.push(worst);
    }
    estimates.sort_unstable_by(f64::total_cmp);
    stats["mc_maxdd_p50"] = json!(rounded(percentile(&estimates, 0.5), 4));
    stats["mc_maxdd_p95"] = json!(rounded(percentile(&estimates, 0.05), 4));
}

#[derive(Default)]
struct SymbolStats {
    n: usize,
    equity: f64,
    wins: usize,
    best: f64,
    worst: f64,
}

fn per_symbol(trades: &[TradeRecord<'_>]) -> Vec<Value> {
    let mut index = HashMap::new();
    let mut entries = Vec::new();
    for trade in trades {
        let position = *index.entry(trade.symbol).or_insert_with(|| {
            let position = entries.len();
            entries.push((
                trade.symbol,
                SymbolStats {
                    equity: 1.0,
                    best: -999.0,
                    worst: 999.0,
                    ..SymbolStats::default()
                },
            ));
            position
        });
        let stats = &mut entries[position].1;
        stats.n += 1;
        stats.equity *= 1.0 + trade.pnl_pct;
        stats.wins += usize::from(trade.pnl_pct > 0.0);
        stats.best = stats.best.max(trade.pnl_pct);
        stats.worst = stats.worst.min(trade.pnl_pct);
    }
    entries.sort_by(|a, b| {
        let a = rounded(a.1.equity - 1.0, 4);
        let b = rounded(b.1.equity - 1.0, 4);
        b.partial_cmp(&a).unwrap_or(Ordering::Equal)
    });
    entries
        .into_iter()
        .map(|(symbol, stats)| {
            json!({
                "symbol": symbol,
                "n_trades": stats.n,
                "total_return": rounded(stats.equity - 1.0, 4),
                "win_rate": rounded(stats.wins as f64 / stats.n as f64, 4),
                "best": rounded(stats.best, 4),
                "worst": rounded(stats.worst, 4),
            })
        })
        .collect()
}

fn portfolio(
    report: &mut Report<'_>,
    output: &Output,
    dates: &[String],
    initial_capital: f64,
    returns: &Returns,
    options: &ReportOptions,
) {
    let values: Vec<_> = output.curve.iter().map(|point| point.0).collect();
    if let Some(&final_equity) = values.last() {
        let total_return = final_equity / initial_capital - 1.0;
        let annual = if total_return > -1.0 {
            (1.0 + total_return).powf(252.0 / values.len() as f64) - 1.0
        } else {
            total_return
        };
        let daily: Vec<_> = values
            .windows(2)
            .map(|pair| pair[1] / pair[0] - 1.0)
            .collect();
        let maxdd = drawdown(values.iter().copied(), initial_capital);
        let (sharpe, sortino) = ratios(&daily);
        let exposures: Vec<_> = output.curve.iter().map(|point| point.3).collect();
        report.stats = json!({
            "total_return": rounded(total_return, 4),
            "annual_return": rounded(annual, 4),
            "max_drawdown": rounded(maxdd, 4),
            "sharpe": sharpe,
            "sortino": sortino,
            "calmar": if maxdd.abs() > 0.001 { rounded(annual / maxdd.abs(), 2) } else { 0.0 },
            "win_rate": rounded(returns.win_rate, 4),
            "profit_factor": returns.profit_factor,
            "n_trades": report.trades.len(),
            "avg_pnl": rounded(returns.avg, 4),
            "avg_win": rounded(returns.avg_win, 4),
            "avg_loss": rounded(returns.avg_loss, 4),
            "best": rounded(returns.best, 4),
            "worst": rounded(returns.worst, 4),
            "median_pnl": rounded(returns.median, 4),
            "avg_holding_days": rounded(returns.duration, 1),
            "final_equity": rounded(final_equity, 2),
            "initial_capital": rounded(initial_capital, 2),
            "avg_exposure": rounded(mean(&exposures), 4),
            "max_exposure": rounded(exposures.into_iter().fold(0.0_f64, f64::max), 4),
        });
        if options.include_monte_carlo {
            bootstrap(&mut report.stats, &returns.values);
        }
    } else {
        report.stats = json!({"total_return": 0, "n_trades": 0});
    }
    report.stats["pending_exit_positions"] = json!(output.pending);
    report.stats["terminal_settlement_count"] = json!(output.settled);
    if options.include_curves {
        for (date, &(value, cash, positions, exposure, drawdown)) in dates.iter().zip(&output.curve)
        {
            report.equity_curve.push(json!({"date": date, "value": value, "cash": cash, "positions": positions, "exposure": exposure}));
            report
                .drawdown_curve
                .push(json!({"date": date, "value": drawdown}));
        }
    }
}

fn independent(
    report: &mut Report<'_>,
    count: usize,
    output: &Output,
    dates: &[String],
    returns: &Returns,
    options: &ReportOptions,
) {
    report.stats = json!({
        "mode": "full",
        "full_kind": "candidate_execution",
        "n_candidates": count,
        "n_trades": report.trades.len(),
    });
    if report.trades.is_empty() {
        report.stats["error"] = json!("no executable trades");
        return;
    }
    let mut equity = 1.0;
    let mut peak = 1.0_f64;
    let mut maxdd = 0.0_f64;
    let mut daily = Vec::with_capacity(output.daily_portfolio.len());
    let mut active_days = 0usize;
    for &(day_idx, value, positions) in &output.daily_portfolio {
        if positions > 0 {
            active_days += 1;
        }
        daily.push(value);
        equity *= 1.0 + value;
        peak = peak.max(equity);
        let dd = if peak > 0.0 {
            (equity - peak) / peak
        } else {
            0.0
        };
        maxdd = maxdd.min(dd);
        if options.include_curves {
            let date = &dates[day_idx];
            report
                .equity_curve
                .push(json!({"date": date, "value": rounded(equity, 4), "positions": positions}));
            report
                .drawdown_curve
                .push(json!({"date": date, "value": rounded(dd, 4)}));
        }
    }
    if output.daily_portfolio.is_empty() {
        let mut by_date: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for trade in &report.trades {
            by_date
                .entry(trade.exit_date)
                .or_default()
                .push(trade.pnl_pct);
        }
        active_days = by_date.len();
        for (date, pnls) in by_date {
            let value = mean(&pnls);
            daily.push(value);
            equity *= 1.0 + value;
            peak = peak.max(equity);
            let dd = if peak > 0.0 {
                (equity - peak) / peak
            } else {
                0.0
            };
            maxdd = maxdd.min(dd);
            if options.include_curves {
                report
                    .equity_curve
                    .push(json!({"date": date, "value": rounded(equity, 4), "positions": pnls.len()}));
                report
                    .drawdown_curve
                    .push(json!({"date": date, "value": rounded(dd, 4)}));
            }
        }
    }
    let (sharpe, sortino) = ratios(&daily);
    let total_return = equity - 1.0;
    let annual = if total_return <= -1.0 {
        Some(total_return)
    } else {
        let log_annual = total_return.ln_1p() * (252.0 / daily.len().max(1) as f64);
        (log_annual.abs() < 700.0).then(|| log_annual.exp_m1())
    };
    let calmar = match annual {
        Some(val) if maxdd.abs() > 0.001 => rounded(val / maxdd.abs(), 2),
        _ => 0.0,
    };
    if active_days == 0 {
        active_days = daily.len();
    }
    let stats = report.stats.as_object_mut().expect("stats object");
    stats.extend([
        ("n_days".into(), json!(daily.len())),
        (
            "avg_daily_candidates".into(),
            json!(rounded(report.trades.len() as f64 / active_days.max(1) as f64, 1)),
        ),
        ("avg_return".into(), json!(rounded(returns.avg, 4))),
        ("median_return".into(), json!(rounded(returns.median, 4))),
        ("win_rate".into(), json!(rounded(returns.win_rate, 4))),
        ("profit_factor".into(), json!(returns.profit_factor)),
        ("best".into(), json!(rounded(returns.best, 4))),
        ("worst".into(), json!(rounded(returns.worst, 4))),
        ("avg_duration".into(), json!(rounded(returns.duration, 1))),
        ("total_return".into(), json!(rounded(total_return, 4))),
        ("annual_return".into(), json!(annual.map(|v| rounded(v, 4)))),
        ("max_drawdown".into(), json!(rounded(maxdd, 4))),
        ("sharpe".into(), json!(sharpe)),
        ("sortino".into(), json!(sortino)),
        ("calmar".into(), json!(calmar)),
    ]);
    if options.include_return_distribution {
        report.stats["return_distribution"] = json!(returns.distribution());
    }
    if options.include_monte_carlo {
        bootstrap(&mut report.stats, &returns.values);
    }
}

pub(super) fn build<'a>(
    mut output: Output,
    dates: &'a [String],
    symbols: &'a [String],
    names: &'a [String],
    candidate_count: Option<usize>,
    initial_capital: f64,
    options: &ReportOptions,
) -> Report<'a> {
    let mut report = Report::with_stats(json!({}));
    report.trades = std::mem::take(&mut output.trades)
        .into_iter()
        .map(|trade| TradeRecord::new(trade, dates, symbols, names))
        .collect();
    let returns = Returns::from_trades(&report.trades);
    match candidate_count {
        Some(count) => independent(&mut report, count, &output, dates, &returns, options),
        None => portfolio(
            &mut report,
            &output,
            dates,
            initial_capital,
            &returns,
            options,
        ),
    }
    report.stats["execution"] = json!(output.counts);
    report.stats["market_matrix_shape"] = json!([dates.len(), symbols.len()]);
    if options.include_per_symbol_stats {
        report.per_symbol_stats = per_symbol(&report.trades);
    }
    if !options.include_trades {
        report.trades.clear();
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_matches_numpy_choice_stream() {
        let mut rng = BootstrapRng::new();
        let samples: Vec<_> = (0..12).map(|_| rng.sample(7)).collect();
        assert_eq!(samples, [0, 5, 4, 3, 3, 6, 0, 4, 1, 0, 3, 6]);
    }
}
