//! Matrix execution for both account portfolios and independent candidates.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

#[cfg(feature = "python")]
use numpy::{Element, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
use crate::{matrix_array, row_major};

#[cfg(feature = "python")]
enum FloatArray<'py> {
    Single(PyReadonlyArray2<'py, f32>),
    Double(PyReadonlyArray2<'py, f64>),
}

use crate::execution_error::{ExecutionError, Result};

enum Floats<'a> {
    Single(Cow<'a, [f32]>),
    #[cfg(feature = "python")]
    Double(Cow<'a, [f64]>),
}

#[cfg(feature = "python")]
impl<'py> FloatArray<'py> {
    fn read(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(array) = value.extract::<PyReadonlyArray2<'py, f32>>() {
            Ok(Self::Single(array))
        } else {
            Ok(Self::Double(value.extract()?))
        }
    }

    fn view(&self, shape: &[usize], copy: bool) -> PyResult<Floats<'_>> {
        match self {
            Self::Single(array) => buffer(array, shape, copy).map(Floats::Single),
            Self::Double(array) => buffer(array, shape, copy).map(Floats::Double),
        }
    }
}

impl Floats<'_> {
    #[inline]
    fn at(&self, index: usize) -> f64 {
        match self {
            Self::Single(values) => f64::from(values[index]),
            #[cfg(feature = "python")]
            Self::Double(values) => values[index],
        }
    }
}

#[cfg(feature = "python")]
fn buffer<'a, T: Element + Clone>(
    array: &'a PyReadonlyArray2<'_, T>,
    shape: &[usize],
    copy: bool,
) -> PyResult<Cow<'a, [T]>> {
    let values = row_major(array, shape)?;
    Ok(if copy {
        Cow::Owned(values.to_vec())
    } else {
        Cow::Borrowed(values)
    })
}

struct PanelLayout {
    axes: Vec<(usize, usize)>,
    by_day: Vec<Vec<usize>>,
    by_asset: Vec<Vec<usize>>,
    last_at: HashMap<(usize, usize), usize>,
}

#[cfg(feature = "python")]
impl PanelLayout {
    fn new(days: usize, assets: usize, dates: &[usize], symbols: &[usize]) -> PyResult<Self> {
        if dates.len() != symbols.len() {
            return Err(PyValueError::new_err("panel axis lengths differ"));
        }
        let mut panel = Self {
            axes: Vec::with_capacity(dates.len()),
            by_day: vec![Vec::new(); days],
            by_asset: vec![Vec::new(); assets],
            last_at: HashMap::with_capacity(dates.len()),
        };
        for (row, (&day, &asset)) in dates.iter().zip(symbols).enumerate() {
            if day >= days || asset >= assets {
                return Err(PyValueError::new_err("panel index outside recorded axes"));
            }
            panel.axes.push((day, asset));
            panel.by_day[day].push(row);
            panel.by_asset[asset].push(row);
            panel.last_at.insert((day, asset), row);
        }
        Ok(panel)
    }
}

enum DayCells<'a> {
    Grid(std::ops::Range<usize>),
    Panel(std::iter::Copied<std::slice::Iter<'a, usize>>),
}

impl Iterator for DayCells<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Grid(values) => values.next(),
            Self::Panel(values) => values.next(),
        }
    }
}

pub(crate) struct Market<'a> {
    days: usize,
    assets: usize,
    labels: Vec<String>,
    panel: Option<PanelLayout>,
    open: Floats<'a>,
    high: Floats<'a>,
    low: Floats<'a>,
    close: Floats<'a>,
    entry_prices: Option<Floats<'a>>,
    entry_post_high: Option<Floats<'a>>,
    scales: Option<Floats<'a>>,
    score: Floats<'a>,
    entry: Cow<'a, [u8]>,
    exit: Cow<'a, [u8]>,
    tradable: Cow<'a, [u8]>,
    limit_up: Cow<'a, [u8]>,
    limit_down: Cow<'a, [u8]>,
    opening_exit_blocked: Option<Cow<'a, [u8]>>,
    opening_limits: Option<Cow<'a, [u8]>>,
    entry_day: Cow<'a, [i32]>,
    exit_day: Cow<'a, [i32]>,
    entry_code: Cow<'a, [i16]>,
    exit_code: Cow<'a, [i16]>,
    exit_signal_nonempty: Vec<bool>,
}

impl<'a> Market<'a> {
    #[cfg(feature = "standalone")]
    pub(crate) fn dense(input: DenseMarket<'a>) -> Self {
        input.into_market()
    }
    fn cell(&self, day: usize, asset: usize) -> usize {
        self.panel
            .as_ref()
            .map_or(day * self.assets + asset, |panel| {
                panel
                    .last_at
                    .get(&(day, asset))
                    .copied()
                    .unwrap_or(panel.axes.len())
            })
    }

    fn axes(&self, cell: usize) -> (usize, usize) {
        self.panel.as_ref().map_or_else(
            || (cell / self.assets, cell % self.assets),
            |panel| panel.axes[cell],
        )
    }

    fn day_cells(&self, day: usize) -> DayCells<'_> {
        if let Some(panel) = &self.panel {
            DayCells::Panel(panel.by_day[day].iter().copied())
        } else {
            let start = day * self.assets;
            DayCells::Grid(start..start + self.assets)
        }
    }

    fn scale(&self, cell: usize) -> f64 {
        self.scales.as_ref().map_or(1.0, |v| v.at(cell))
    }

    fn entry_price(&self, cell: usize, config: &Config) -> f64 {
        if let Some(prices) = &self.entry_prices {
            let price = prices.at(cell);
            if price.is_finite() {
                return price;
            }
        }
        if config.entries_at_open {
            self.open.at(cell)
        } else {
            self.close.at(cell)
        }
    }

    fn exit_price(&self, cell: usize, config: &Config) -> f64 {
        if config.open_exit {
            self.open.at(cell)
        } else {
            self.close.at(cell)
        }
    }

    fn score(&self, cell: usize, asset: usize) -> Result<f64> {
        let day = self.entry_day[cell];
        if self.panel.is_some() {
            Ok(self.score.at(cell))
        } else if day < 0 {
            Ok(0.0)
        } else if day as usize >= self.days {
            Err(ExecutionError::SignalDate)
        } else {
            Ok(self.score.at(self.cell(day as usize, asset)))
        }
    }

    fn has_bar(&self, cell: usize) -> bool {
        self.close.at(cell).is_finite()
            || self.open.at(cell).is_finite()
            || self.high.at(cell).is_finite()
            || self.low.at(cell).is_finite()
    }

    fn one_price(&self, cell: usize) -> bool {
        let prices = [
            self.open.at(cell),
            self.high.at(cell),
            self.low.at(cell),
            self.close.at(cell),
        ];
        if !prices.iter().copied().all(valid_price) {
            return false;
        }
        let max = prices.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let min = prices.into_iter().fold(f64::INFINITY, f64::min);
        max - min <= (prices[3].abs() * 1e-4).max(0.01 * self.scale(cell))
    }

    fn one_price_limit_up(&self, cell: usize) -> bool {
        self.limit_up[cell] != 0 && self.one_price(cell)
    }

    fn one_price_limit_down(&self, cell: usize) -> bool {
        self.limit_down[cell] != 0 && self.one_price(cell)
    }

    fn buy_block(&self, cell: usize, config: &Config) -> Option<&'static str> {
        if self.opening_exit_blocked.is_some() {
            let valid = self
                .entry_prices
                .as_ref()
                .is_some_and(|p| valid_price(p.at(cell)));
            return (!valid).then_some("buy_invalid_price");
        }
        if self.tradable[cell] == 0 {
            Some("buy_suspended")
        } else if !valid_price(self.entry_price(cell, config)) {
            Some("buy_invalid_price")
        } else if self.limit_up[cell] != 0 && (config.close_entry || self.one_price(cell)) {
            Some("buy_limit_up")
        } else {
            None
        }
    }

    fn sell_block(&self, cell: usize, config: &Config, exit: &Exit) -> Option<&'static str> {
        if let Some(blocked) = &self.opening_exit_blocked {
            if !valid_price(self.exit_price(cell, config)) {
                return Some("sell_suspended");
            }
            return (blocked[cell] != 0).then_some("sell_limit_down");
        }
        if self.tradable[cell] == 0 {
            Some("sell_suspended")
        } else if !valid_price(
            exit.override_price
                .unwrap_or_else(|| self.exit_price(cell, config)),
        ) {
            Some("sell_invalid_price")
        } else if let Some(limits) = &self.opening_limits
            && (exit.timing == ExitTiming::Open
                || (config.open_exit && exit.override_price.is_none()))
        {
            // The closing lock and the day's range are not known at the auction.
            (limits[cell] == OPEN_LIMIT_DOWN).then_some("sell_limit_down")
        } else if self.limit_down[cell] != 0
            && (exit.timing == ExitTiming::Close
                || (config.close_exit && exit.override_price.is_none()))
        {
            Some("sell_limit_down")
        } else if self.one_price_limit_down(cell) {
            Some("sell_limit_down")
        } else {
            None
        }
    }

    fn intraday_entry(&self, cell: usize) -> bool {
        self.entry_prices
            .as_ref()
            .is_some_and(|p| p.at(cell).is_finite())
    }
}

pub(crate) struct Config {
    pub(crate) entries_at_open: bool,
    pub(crate) close_entry: bool,
    pub(crate) open_exit: bool,
    pub(crate) close_exit: bool,
    pub(crate) minute_trigger: bool,
    pub(crate) minute_fill: bool,
    pub(crate) hold_limit_up: bool,
    pub(crate) take_profit_close: bool,
    pub(crate) score_descending: bool,
    pub(crate) buy_factor: f64,
    pub(crate) sell_factor: f64,
    pub(crate) stop_loss: Option<f64>,
    pub(crate) take_profit: Option<f64>,
    pub(crate) trailing_stop: Option<f64>,
    pub(crate) trailing_activate: Option<f64>,
    pub(crate) trailing_drawdown: Option<f64>,
    pub(crate) max_hold: Option<f64>,
    pub(crate) max_positions: usize,
    pub(crate) max_exposure: f64,
    pub(crate) score_min: Option<f64>,
    pub(crate) score_max: Option<f64>,
    pub(crate) starting_cash: f64,
    pub(crate) score_weight: bool,
}

impl Config {
    #[cfg(feature = "python")]
    fn read(config: &Bound<'_, PyAny>, max_positions: usize, max_exposure: f64) -> PyResult<Self> {
        let entry = config.getattr("entry_fill")?.extract::<Option<String>>()?;
        let exit = config.getattr("exit_fill")?.extract::<Option<String>>()?;
        let take_profit_mode = config
            .getattr("take_profit_mode")?
            .extract::<String>()?;
        Ok(Self {
            entries_at_open: matches!(entry.as_deref(), Some("open_t" | "open_t+1")),
            close_entry: entry.as_deref() == Some("close_t"),
            open_exit: exit.as_deref() == Some("open_t+1"),
            close_exit: exit.as_deref() == Some("close_t"),
            minute_trigger: exit.as_deref() == Some("signal_next_minute"),
            minute_fill: config.getattr("minute_fill")?.is_truthy()?,
            hold_limit_up: config.getattr("hold_limit_up")?.is_truthy()?,
            take_profit_close: take_profit_mode == "close",
            score_descending: config.getattr("score_descending")?.is_truthy()?,
            buy_factor: 1.0 + config.call_method0("buy_cost_pct")?.extract::<f64>()?,
            sell_factor: 1.0 - config.call_method0("sell_cost_pct")?.extract::<f64>()?,
            stop_loss: config.getattr("stop_loss_pct")?.extract()?,
            take_profit: config.getattr("take_profit_pct")?.extract()?,
            trailing_stop: config.getattr("trailing_stop_pct")?.extract()?,
            trailing_activate: config
                .getattr("trailing_take_profit_activate_pct")?
                .extract()?,
            trailing_drawdown: config
                .getattr("trailing_take_profit_drawdown_pct")?
                .extract()?,
            max_hold: config.getattr("max_hold_days")?.extract()?,
            max_positions,
            max_exposure,
            score_min: config.getattr("score_min")?.extract()?,
            score_max: config.getattr("score_max")?.extract()?,
            starting_cash: config.getattr("initial_capital")?.extract()?,
            score_weight: config.getattr("position_sizing")?.extract::<String>()? == "score_weight",
        })
    }

    fn excluded_score(&self, value: f64) -> bool {
        self.score_min.is_some_and(|min| value < min)
            || self.score_max.is_some_and(|max| value > max)
    }
}

type Candidate = (usize, usize, f64);
type TradeLocation = (usize, usize, usize, usize, usize, i16, i16, usize);
type TradeValues = (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64);
type TradeFlags = (&'static str, usize, usize);
pub(crate) type Trade = (TradeLocation, TradeValues, TradeFlags);
pub(crate) type CurvePoint = (f64, f64, usize, f64, f64);
pub(crate) type DailyPoint = (usize, f64, usize);
type ExecutionCounts = BTreeMap<&'static str, usize>;

#[derive(Default)]
#[cfg_attr(feature = "python", derive(IntoPyObject))]
pub(crate) struct Output {
    pub(crate) trades: Vec<Trade>,
    pub(crate) curve: Vec<CurvePoint>,
    pub(crate) daily_portfolio: Vec<DailyPoint>,
    pub(crate) counts: ExecutionCounts,
    pub(crate) pending: usize,
    pub(crate) settled: usize,
}

type Callback<'a, Input, Output> = Box<dyn Fn(Input) -> Result<Output> + 'a>;
type Progress = (usize, usize, usize, f64);
type Minute<'a> = Box<dyn Fn(usize, usize, usize, &str) -> Result<Option<f64>> + 'a>;
type Allocation<'a> = Box<
    dyn Fn(usize, &[Candidate], &[Trade], f64, f64, f64, usize) -> Result<(Vec<f64>, f64, usize)>
        + 'a,
>;

#[derive(Default)]
pub(crate) struct Hooks<'a> {
    cancelled: Option<Callback<'a, (), bool>>,
    progress: Option<Callback<'a, Progress, ()>>,
    minute_price: Option<Minute<'a>>,
    policy: Option<Allocation<'a>>,
    sort: Option<Callback<'a, Vec<Candidate>, Vec<Candidate>>>,
}

impl Hooks<'_> {
    fn is_cancelled(&self) -> Result<bool> {
        self.cancelled
            .as_ref()
            .map_or(Ok(false), |callback| callback(()))
    }

    fn notify(&self, done: usize, total: usize, day: usize, equity: f64) -> Result<()> {
        self.progress
            .as_ref()
            .map_or(Ok(()), |callback| callback((done, total, day, equity)))
    }

    fn refill(&self, day: usize, asset: usize, cell: usize, side: &str, price: f64) -> Result<f64> {
        Ok(self.minute(day, asset, cell, side)?.unwrap_or(price))
    }

    fn minute(&self, day: usize, asset: usize, cell: usize, kind: &str) -> Result<Option<f64>> {
        self.minute_price
            .as_ref()
            .map_or(Ok(None), |callback| callback(day, asset, cell, kind))
    }
}

#[cfg(feature = "python")]
fn python_hooks<'py>(hooks: &Bound<'py, PyAny>) -> PyResult<Hooks<'py>> {
    let cancelled: Option<Bound<'_, PyAny>> = hooks.getattr("cancelled")?.extract()?;
    let progress: Option<Bound<'_, PyAny>> = hooks.getattr("progress")?.extract()?;
    let minute: Option<Bound<'_, PyAny>> = hooks.getattr("minute_price")?.extract()?;
    let policy: Option<Bound<'_, PyAny>> = hooks.getattr("policy")?.extract()?;
    let rank = hooks.getattr("rank")?;
    Ok(Hooks {
        cancelled: cancelled
            .map(|f| Box::new(move |()| Ok(f.call0()?.is_truthy()?)) as Callback<'_, (), bool>),
        progress: progress.map(|f| {
            Box::new(move |args| {
                f.call1(args)?;
                Ok(())
            }) as Callback<'_, Progress, ()>
        }),
        minute_price: minute.map(|f| {
            Box::new(move |day, asset, cell, kind: &str| {
                Ok(f.call1((day, asset, cell, kind))?
                    .extract::<Option<f64>>()?)
            }) as Minute<'_>
        }),
        policy: policy.map(|f| {
            Box::new(
                move |day, selected: &[Candidate], history: &[Trade], cash, equity, peak, count| {
                    Ok(f.call1((
                        day,
                        selected.to_vec(),
                        history.to_vec(),
                        cash,
                        equity,
                        peak,
                        count,
                    ))?
                    .extract::<(Vec<f64>, f64, usize)>()?)
                },
            ) as Allocation<'_>
        }),
        sort: Some(Box::new(move |selected| {
            Ok(rank.call1((selected,))?.extract()?)
        })),
    })
}

// Same encoding as MarketMatrix.opening_limits. An absent matrix retains
// the legacy daily-bar lock model for callers without opening limit rules.
const OPEN_LIMIT_DOWN: u8 = 1;
const OPEN_LIMIT_UP: u8 = 2;

#[derive(Clone, Copy, PartialEq)]
enum ExitTiming {
    Scheduled,
    Open,
    Intraday,
    Close,
}

#[derive(Clone, Copy)]
struct Exit {
    reason: &'static str,
    signal_day: usize,
    signal_code: i16,
    override_price: Option<f64>,
    timing: ExitTiming,
}

#[derive(Clone, Copy)]
enum RiskPhase {
    All,
    Open,
    Intraday,
}

struct Position {
    asset: usize,
    day: usize,
    entry_cell: usize,
    entry_price: f64,
    score: f64,
    high: f64,
    duration: usize,
    pending: Option<Exit>,
    next_open: bool,
    blocked_days: usize,
    shares: f64,
    lots: f64,
    fill_price: f64,
    entry_value: f64,
    position_pct: f64,
}

impl Position {
    fn new(asset: usize, day: usize, entry_cell: usize, price: f64, score: f64) -> Self {
        Self {
            asset,
            day,
            entry_cell,
            entry_price: price,
            score,
            high: price,
            duration: 0,
            pending: None,
            next_open: false,
            blocked_days: 0,
            shares: 0.0,
            lots: 0.0,
            fill_price: 0.0,
            entry_value: 0.0,
            position_pct: 0.0,
        }
    }

    fn postpone(&mut self, exit: Exit, next_open: bool, counts: &mut ExecutionCounts) {
        if self.pending.is_none() {
            self.pending = Some(Exit {
                override_price: None,
                timing: ExitTiming::Scheduled,
                ..exit
            });
            count(counts, "pending_exit");
        }
        self.next_open |= next_open;
        self.blocked_days += 1;
    }
}

pub(crate) fn valid_price(price: f64) -> bool {
    price.is_finite() && price > 0.0
}

pub(crate) fn rounded(value: f64, digits: usize) -> f64 {
    // Python exports round decimal places from the exact binary float. A
    // scaled floating-point round changes some half-cent ties.
    if value.is_finite() {
        format!("{value:.digits$}").parse().unwrap_or(value)
    } else {
        value
    }
}

fn numpy_money(value: f64) -> f64 {
    // The legacy portfolio state uses NumPy float64 scalars after the first
    // lot calculation. Their round differs from Python float on some ties.
    (value * 100.0).round_ties_even() / 100.0
}

fn lower(left: f64, right: f64) -> f64 {
    if right < left { right } else { left }
}

fn higher(left: f64, right: f64) -> f64 {
    if right > left { right } else { left }
}

fn count(counts: &mut ExecutionCounts, key: &'static str) {
    *counts.entry(key).or_default() += 1;
}

fn signal_day(source: i32, day: usize, days: usize) -> Result<usize> {
    if source < 0 {
        Ok(day)
    } else if source as usize >= days {
        Err(ExecutionError::SignalDate)
    } else {
        Ok(source as usize)
    }
}

fn exit_code(market: &Market<'_>, cell: usize) -> i16 {
    let code = market.exit_code[cell];
    if code >= 0 && (code as usize) < market.exit_signal_nonempty.len() {
        code
    } else {
        -1
    }
}

fn risk_exit(
    market: &Market<'_>,
    config: &Config,
    position: &Position,
    day: usize,
    cell: usize,
    phase: RiskPhase,
) -> Option<Exit> {
    if !valid_price(position.entry_price) {
        return None;
    }
    let mut stop = None;
    let mut stop_loss_line = None;
    let mut register = |line, reason| {
        if valid_price(line) && stop.is_none_or(|(old, _)| line > old) {
            stop = Some((line, reason));
        }
    };
    if let Some(loss) = config.stop_loss {
        let sl = position.entry_price * (1.0 - loss.abs());
        if valid_price(sl) {
            stop_loss_line = Some(sl);
            register(sl, "stop_loss");
        }
    }
    if let Some(drawdown) = config.trailing_stop
        && valid_price(position.high)
    {
        register(position.high * (1.0 - drawdown.abs()), "trailing_stop");
    }
    if let (Some(activate), Some(drawdown)) = (config.trailing_activate, config.trailing_drawdown)
        && valid_price(position.high)
        && position.high > position.entry_price
        && position.high / position.entry_price - 1.0 >= activate.abs()
    {
        let ttp_line = (position.high * (1.0 - drawdown.abs())).max(position.entry_price);
        register(ttp_line, "trailing_take_profit");
    }
    let tp_line = config
        .take_profit
        .map(|profit| position.entry_price * (1.0 + profit.abs()))
        .filter(|&cand| valid_price(cand));
    let open = market.open.at(cell);
    let decision = |reason, price, timing| Exit {
        reason,
        signal_day: day,
        signal_code: -1,
        override_price: Some(price),
        timing,
    };

    if matches!(phase, RiskPhase::All | RiskPhase::Open) && valid_price(open) {
        if let Some((price, mut reason)) = stop
            && open <= price
        {
            if stop_loss_line.is_some_and(|sl| open <= sl) {
                reason = "stop_loss";
            }
            return Some(decision(reason, open, ExitTiming::Open));
        }
        if let Some(limit) = tp_line
            && !config.take_profit_close
            && open >= limit
            && !(config.hold_limit_up
                && market.opening_limits.as_ref().map_or_else(
                    || market.one_price_limit_up(cell),
                    |limits| limits[cell] == OPEN_LIMIT_UP,
                ))
        {
            return Some(decision("take_profit", open, ExitTiming::Open));
        }
    }

    if matches!(phase, RiskPhase::All | RiskPhase::Intraday) {
        let low = market.low.at(cell);
        let high = market.high.at(cell);
        let close = market.close.at(cell);
        if let Some((price, reason)) = stop
            && valid_price(low)
            && low <= price
        {
            return Some(decision(reason, price, ExitTiming::Intraday));
        }
        if let Some(limit) = tp_line {
            if !config.take_profit_close {
                if valid_price(high)
                    && high >= limit
                    && !(config.hold_limit_up && market.one_price_limit_up(cell))
                {
                    return Some(decision("take_profit", limit, ExitTiming::Intraday));
                }
            } else if valid_price(close)
                && close >= limit
                && !(config.hold_limit_up && market.limit_up[cell] != 0)
            {
                return Some(decision("take_profit", close, ExitTiming::Close));
            }
        }
    }
    None
}

fn scheduled_exit(
    market: &Market<'_>,
    config: &Config,
    position: &Position,
    day: usize,
    cell: usize,
    last: bool,
) -> Result<Option<Exit>> {
    if let Some(pending) = position.pending {
        return Ok(Some(pending));
    }
    let limit_up_hold = config.hold_limit_up && config.close_exit && market.limit_up[cell] != 0;
    let (reason, source, code) = if market.exit[cell] != 0 {
        (
            "signal",
            signal_day(market.exit_day[cell], day, market.days)?,
            exit_code(market, cell),
        )
    } else if config
        .max_hold
        .is_some_and(|limit| position.duration as f64 >= limit)
        && !limit_up_hold
    {
        ("max_hold", day, -1)
    } else if last {
        ("end", day, -1)
    } else {
        return Ok(None);
    };
    Ok(Some(Exit {
        reason,
        signal_day: source,
        signal_code: code,
        override_price: None,
        timing: ExitTiming::Scheduled,
    }))
}

struct Execution<'a, 'py> {
    market: &'a Market<'a>,
    config: &'a Config,
    hooks: &'a Hooks<'py>,
}

#[derive(Clone, Copy)]
struct Bar {
    day: usize,
    cell: usize,
}

#[derive(Clone, Copy)]
enum Closing {
    Portfolio,
    Independent,
    Terminal,
}

fn close_price(
    run: &Execution<'_, '_>,
    position: &mut Position,
    Bar { day, cell }: Bar,
    exit: &mut Exit,
    how: Closing,
    counts: &mut ExecutionCounts,
) -> Result<Option<f64>> {
    let Execution {
        market,
        config,
        hooks,
    } = *run;
    let force = matches!(how, Closing::Terminal);
    let minute = market.panel.is_none() && config.minute_trigger && exit.reason == "signal";
    if !force && minute && exit.override_price.is_none() {
        if position.next_open {
            let price = market.open.at(cell);
            if matches!(how, Closing::Portfolio) || valid_price(price) {
                exit.override_price = Some(price);
            }
        } else {
            exit.override_price = hooks.minute(day, position.asset, cell, "trigger")?;
            if exit.override_price.is_none() {
                position.postpone(*exit, true, counts);
                count(counts, "sell_minute_trigger_fallback");
                return Ok(None);
            }
        }
    }
    if !force && let Some(blocked) = market.sell_block(cell, config, exit) {
        position.postpone(*exit, minute, counts);
        count(counts, blocked);
        return Ok(None);
    }
    let price = match exit.override_price {
        Some(price) => price,
        None => hooks.refill(
            day,
            position.asset,
            cell,
            "sell",
            market.exit_price(cell, config),
        )?,
    };
    Ok(Some(price))
}

fn trade_record(
    market: &Market<'_>,
    position: &Position,
    day: usize,
    exit: Exit,
    cell: usize,
    price: f64,
    (proceeds, profit, return_amount): (f64, f64, f64),
) -> Result<Trade> {
    let entry_cell = position.entry_cell;
    let scale = market.scale(cell);
    if scale == 0.0 {
        return Err(ExecutionError::ZeroDivision("zero exit price scale"));
    }
    let ratio = if position.entry_value > 0.0 {
        return_amount / position.entry_value
    } else {
        0.0
    };
    let exit_code = if exit.reason == "signal" && market.panel.is_none() {
        position.pending.map_or(-1, |order| {
            let code = order.signal_code;
            if code >= 0 && market.exit_signal_nonempty[code as usize] {
                code
            } else {
                -1
            }
        })
    } else {
        -1
    };
    let exit_code = if exit.reason == "signal" && exit_code < 0 {
        self::exit_code(market, cell)
    } else {
        exit_code
    };

    Ok((
        (
            position.asset,
            position.day,
            day,
            signal_day(market.entry_day[entry_cell], position.day, market.days)?,
            exit.signal_day,
            market.entry_code[entry_cell],
            exit_code,
            entry_cell,
        ),
        (
            position.fill_price,
            price / scale,
            ratio,
            position.lots * 100.0,
            position.lots,
            position.position_pct,
            position.entry_value,
            proceeds,
            profit,
            position.score,
        ),
        (exit.reason, position.duration, position.blocked_days),
    ))
}

struct DailyActiveLedger {
    ret_sum: Vec<f64>,
    n_full: Vec<usize>,
    n_pre_entry: Vec<usize>,
    n_pre_exit: Vec<usize>,
    min_idx: Option<usize>,
    max_idx: Option<usize>,
}

impl DailyActiveLedger {
    fn new(days: usize) -> Self {
        Self {
            ret_sum: vec![0.0; days],
            n_full: vec![0; days],
            n_pre_entry: vec![0; days],
            n_pre_exit: vec![0; days],
            min_idx: None,
            max_idx: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_trade(
        &mut self,
        market: &Market<'_>,
        asset: usize,
        entry_idx: usize,
        exit_idx: usize,
        entry_price: f64,
        exit_price: f64,
        buy_factor: f64,
        sell_factor: f64,
        entered_pre_close: bool,
        exited_pre_close: bool,
    ) {
        let cost_basis = entry_price * buy_factor;
        let exit_proceeds = exit_price * sell_factor;
        if cost_basis <= 0.0 || exit_idx >= self.ret_sum.len() || entry_idx >= self.ret_sum.len() {
            return;
        }
        self.min_idx = Some(self.min_idx.map_or(entry_idx, |m| m.min(entry_idx)));
        self.max_idx = Some(self.max_idx.map_or(exit_idx, |m| m.max(exit_idx)));

        let close_at = |day: usize| {
            let close = market.close.at(market.cell(day, asset));
            valid_price(close).then_some(close)
        };

        let mut prev_mark = if entered_pre_close {
            let mark0 = close_at(entry_idx).unwrap_or(entry_price);
            self.ret_sum[entry_idx] += mark0 / cost_basis - 1.0;
            self.n_pre_entry[entry_idx] += 1;
            mark0
        } else {
            cost_basis
        };

        for idx in (entry_idx + 1)..exit_idx {
            let mark = close_at(idx).unwrap_or(prev_mark);
            self.ret_sum[idx] += mark / prev_mark - 1.0;
            self.n_full[idx] += 1;
            prev_mark = mark;
        }

        self.ret_sum[exit_idx] += exit_proceeds / prev_mark - 1.0;
        if exited_pre_close {
            self.n_pre_exit[exit_idx] += 1;
        } else {
            self.n_full[exit_idx] += 1;
        }
    }

    fn daily_series(&self) -> Vec<DailyPoint> {
        let Some((min_idx, max_idx)) = self.min_idx.zip(self.max_idx) else {
            return Vec::new();
        };
        (min_idx..=max_idx)
            .map(|idx| {
                let slots = self.n_full[idx] + self.n_pre_entry[idx].max(self.n_pre_exit[idx]);
                let ret = if slots > 0 {
                    (self.ret_sum[idx] / slots as f64).max(-0.9999)
                } else {
                    0.0
                };
                (idx, ret, slots)
            })
            .collect()
    }
}

fn independent_close(
    run: &Execution<'_, '_>,
    position: &mut Position,
    bar: Bar,
    mut exit: Exit,
    how: Closing,
    ledger: &mut DailyActiveLedger,
    output: &mut Output,
) -> Result<bool> {
    let Execution { market, config, .. } = *run;
    let Bar { day, cell } = bar;
    let Some(price) = close_price(run, position, bar, &mut exit, how, &mut output.counts)? else {
        return Ok(false);
    };
    let scale = market.scale(position.entry_cell);
    let proceeds = rounded((100.0 / scale) * price * config.sell_factor, 2);
    let profit = rounded(proceeds - position.entry_value, 2);
    output.trades.push(trade_record(
        market,
        position,
        day,
        exit,
        cell,
        price,
        (proceeds, profit, profit),
    )?);
    let entered_pre_close = !config.close_entry || market.intraday_entry(position.entry_cell);
    let exited_pre_close =
        (exit.override_price.is_some() || config.open_exit) && exit.timing != ExitTiming::Close;
    ledger.record_trade(
        market,
        position.asset,
        position.day,
        day,
        position.entry_price,
        price,
        config.buy_factor,
        config.sell_factor,
        entered_pre_close,
        exited_pre_close,
    );
    Ok(true)
}

fn independent(run: &Execution<'_, '_>, raw_candidates: usize) -> Result<Output> {
    let Execution {
        market,
        config,
        hooks,
    } = *run;
    let mut output = Output::default();
    let mut ledger = DailyActiveLedger::new(market.days);
    for key in [
        "buy_invalid_price",
        "buy_suspended",
        "buy_limit_up",
        "buy_score_filter",
        "sell_invalid_price",
        "sell_suspended",
        "sell_limit_down",
        "sell_no_future",
        "pending_exit",
    ] {
        output.counts.insert(key, 0);
    }
    let encoded_candidates = market.entry.iter().map(|&value| usize::from(value)).sum();
    output.counts.insert(
        "buy_no_next_bar",
        raw_candidates.saturating_sub(encoded_candidates),
    );
    let mut by_asset = vec![Vec::new(); market.assets];
    let mut entries = Vec::new();
    if market.panel.is_some() {
        entries.extend(
            market
                .entry
                .iter()
                .enumerate()
                .filter_map(|(cell, &entry)| (entry != 0).then_some(cell)),
        );
    } else {
        for (cell, &entry) in market.entry.iter().enumerate() {
            if entry != 0 {
                by_asset[cell % market.assets].push(cell);
            }
        }
        entries.extend(by_asset.iter().flatten().copied());
    }
    let indexed;
    let available = if let Some(panel) = &market.panel {
        &panel.by_asset
    } else {
        indexed = by_asset
            .iter()
            .enumerate()
            .map(|(asset, entries)| {
                entries.first().map_or_else(Vec::new, |first| {
                    (first / market.assets + 1..market.days)
                        .map(|day| market.cell(day, asset))
                        .filter(|&cell| market.has_bar(cell))
                        .collect()
                })
            })
            .collect::<Vec<_>>();
        &indexed
    };

    for (index, &cell) in entries.iter().enumerate() {
        if hooks.is_cancelled()? {
            break;
        }
        let (day, asset) = market.axes(cell);
        let seq = index + 1;
        if seq == 1 || seq % 500 == 0 {
            hooks.notify(seq, entries.len(), day, 0.0)?;
        }
        if let Some(blocked) = market.buy_block(cell, config) {
            count(&mut output.counts, blocked);
            continue;
        }
        let score = market.score(cell, asset)?;
        if config.excluded_score(score) {
            count(&mut output.counts, "buy_score_filter");
            continue;
        }
        let rows = &available[asset];
        let future = &rows[rows.partition_point(|&value| value <= cell)..];
        if future.is_empty() {
            if market.panel.is_some() {
                hooks.refill(day, asset, cell, "buy", market.entry_price(cell, config))?;
            }
            count(&mut output.counts, "sell_no_future");
            continue;
        }
        let last = *future.last().expect("non-empty bar slice");
        let price = hooks.refill(day, asset, cell, "buy", market.entry_price(cell, config))?;
        let scale = market.scale(cell);
        if scale == 0.0 {
            return Err(ExecutionError::ZeroDivision("zero entry price scale"));
        }
        let mut pos = Position::new(asset, day, cell, price, score);
        pos.fill_price = price / scale;
        pos.entry_value = rounded(100.0 * pos.fill_price * config.buy_factor, 2);
        pos.lots = 1.0;
        if let Some(post_high) = market
            .entry_post_high
            .as_ref()
            .map(|values| values.at(cell))
            .filter(|&value| valid_price(value))
        {
            pos.high = higher(pos.high, post_high);
        } else if !config.close_entry || market.intraday_entry(cell) {
            let high = market.high.at(cell);
            if market.panel.is_none() || valid_price(high) {
                pos.high = higher(pos.high, high);
            }
        }
        let mut closed = false;
        for &next in future {
            let (next_day, _) = market.axes(next);
            pos.duration += 1;
            // Only one attempt per bar. An unfilled opening order remains pending;
            // a later high or low cannot replace it or trigger a second attempt.
            // Future missing quotes cannot move an opening liquidation to an earlier day.
            let terminal = if config.open_exit {
                next_day + 1 == market.days
            } else {
                next == last
            };
            let scheduled = || scheduled_exit(market, config, &pos, next_day, next, terminal);
            let risk = || risk_exit(market, config, &pos, next_day, next, RiskPhase::All);
            let decision = if config.open_exit || pos.pending.is_some() {
                scheduled()?.or_else(risk)
            } else if let Some(exit) = risk() {
                Some(exit)
            } else {
                scheduled()?
            };
            if let Some(exit) = decision
                && independent_close(
                    run,
                    &mut pos,
                    Bar {
                        day: next_day,
                        cell: next,
                    },
                    exit,
                    Closing::Independent,
                    &mut ledger,
                    &mut output,
                )?
            {
                closed = true;
                break;
            }
            let high = market.high.at(next);
            if valid_price(high) {
                pos.high = higher(pos.high, high);
            }
        }
        if !closed {
            if config.open_exit || market.opening_exit_blocked.is_some() {
                count(&mut output.counts, "open_position_at_end");
                continue;
            }
            let (last_day, _) = market.axes(last);
            let exit = Exit {
                reason: pos.pending.map_or("end", |p| p.reason),
                signal_day: last_day,
                signal_code: -1,
                override_price: None,
                timing: ExitTiming::Scheduled,
            };
            independent_close(
                run,
                &mut pos,
                Bar {
                    day: last_day,
                    cell: last,
                },
                exit,
                Closing::Terminal,
                &mut ledger,
                &mut output,
            )?;
        }
    }
    output.daily_portfolio = ledger.daily_series();
    Ok(output)
}

struct Portfolio {
    output: Output,
    positions: Vec<Position>,
    last_close: Vec<f64>,
    cash: f64,
    peak: f64,
    exclusions: Vec<u8>,
}

impl Portfolio {
    fn new(market: &Market<'_>, config: &Config) -> Self {
        let counts = [
            "buy_invalid_price",
            "buy_suspended",
            "buy_limit_up",
            "buy_no_slot",
            "buy_cash",
            "buy_lot_size",
            "buy_same_day_reentry",
            "buy_exposure",
            "buy_score_filter",
            "sell_invalid_price",
            "sell_suspended",
            "sell_limit_down",
            "pending_exit",
        ]
        .into_iter()
        .map(|key| (key, 0))
        .collect();
        Self {
            output: Output {
                counts,
                curve: Vec::with_capacity(market.days),
                ..Output::default()
            },
            positions: Vec::new(),
            last_close: vec![f64::NAN; market.assets],
            cash: config.starting_cash,
            peak: config.starting_cash,
            exclusions: vec![0; market.assets],
        }
    }

    fn market_value(&self) -> f64 {
        self.positions
            .iter()
            .map(|pos| {
                let mark = self.last_close[pos.asset];
                let price = if valid_price(mark) {
                    mark
                } else {
                    pos.entry_price
                };
                pos.shares * price
            })
            .fold(0.0, |value, mark| value + mark)
    }

    fn sell(
        &mut self,
        run: &Execution<'_, '_>,
        index: usize,
        bar: Bar,
        exit: Exit,
        price: f64,
    ) -> Result<()> {
        let Execution { market, config, .. } = *run;
        let Bar { day, cell } = bar;
        let position = self.positions.remove(index);
        self.exclusions[position.asset] = 1;
        let proceeds = numpy_money(position.shares * price * config.sell_factor);
        self.cash = numpy_money(self.cash + proceeds);
        let net = proceeds - position.entry_value;
        let profit = numpy_money(net);
        let return_amount = if market.panel.is_some() { net } else { profit };
        self.output.trades.push(trade_record(
            market,
            &position,
            day,
            exit,
            cell,
            price,
            (proceeds, profit, return_amount),
        )?);
        Ok(())
    }

    fn try_sell(
        &mut self,
        run: &Execution<'_, '_>,
        index: usize,
        bar: Bar,
        mut exit: Exit,
    ) -> Result<bool> {
        if let Some(price) = close_price(
            run,
            &mut self.positions[index],
            bar,
            &mut exit,
            Closing::Portfolio,
            &mut self.output.counts,
        )? {
            self.sell(run, index, bar, exit, price)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn select(
        &mut self,
        market: &Market<'_>,
        config: &Config,
        hooks: &Hooks<'_>,
        day: usize,
    ) -> Result<Vec<Candidate>> {
        let slots = config.max_positions.saturating_sub(self.positions.len());
        let mut selected = Vec::new();
        let mut unsorted = false;
        for pos in &self.positions {
            self.exclusions[pos.asset] = 2;
        }
        for cell in market.day_cells(day) {
            if market.entry[cell] == 0 {
                continue;
            }
            let (_, asset) = market.axes(cell);
            if self.exclusions[asset] == 2 {
                continue;
            }
            if self.exclusions[asset] == 1 {
                count(&mut self.output.counts, "buy_same_day_reentry");
                continue;
            }
            if let Some(blocked) = market.buy_block(cell, config) {
                count(&mut self.output.counts, blocked);
                continue;
            }
            let score = market.score(cell, asset)?;
            if config.excluded_score(score) {
                count(&mut self.output.counts, "buy_score_filter");
                continue;
            }
            if slots == 0 {
                count(&mut self.output.counts, "buy_no_slot");
            } else {
                unsorted |= score.is_nan();
                selected.push((asset, cell, score));
            }
        }
        if unsorted {
            let sort = hooks
                .sort
                .as_ref()
                .ok_or(ExecutionError::Input("native signal scores must be finite"))?;
            selected = sort(selected)?;
            selected.truncate(slots);
        } else {
            let rank = |left: &Candidate, right: &Candidate| {
                let cmp = if config.score_descending {
                    right.2.partial_cmp(&left.2)
                } else {
                    left.2.partial_cmp(&right.2)
                };
                cmp.unwrap_or(Ordering::Equal).then_with(|| left.1.cmp(&right.1))
            };
            if selected.len() > slots {
                selected.select_nth_unstable_by(slots, rank);
                selected.truncate(slots);
            }
            selected.sort_unstable_by(rank);
        }
        Ok(selected)
    }

    fn buy(
        &mut self,
        market: &Market<'_>,
        config: &Config,
        hooks: &Hooks<'_>,
        day: usize,
        selected: Vec<Candidate>,
    ) -> Result<()> {
        if selected.is_empty() {
            return Ok(());
        }
        let value = self.market_value();
        let equity = self.cash + value;
        let target = equity * config.max_exposure / config.max_positions as f64;
        let capacity = equity * config.max_exposure - value;
        if equity <= 0.0 || capacity <= 0.0 || config.max_exposure <= 0.0 {
            *self.output.counts.entry("buy_exposure").or_default() += selected.len();
            return Ok(());
        }
        let mut weights = vec![1.0 / selected.len() as f64; selected.len()];
        let mut scale = 1.0;
        if config.score_weight {
            let positive: Vec<_> = selected
                .iter()
                .map(|&(_, _, score)| higher(score, 0.0))
                .collect();
            let total: f64 = numpy_sum(&positive);
            if total > 0.0 {
                weights = positive.into_iter().map(|value| value / total).collect();
            }
        }
        if let Some(policy) = &hooks.policy {
            let history = &self.output.trades[self.output.trades.len().saturating_sub(50)..];
            let (policy_weights, policy_scale, fallback) = policy(
                day,
                &selected,
                history,
                self.cash,
                equity,
                self.peak,
                self.positions.len(),
            )?;
            weights = policy_weights;
            scale = policy_scale;
            if fallback != 0 {
                *self
                    .output
                    .counts
                    .entry("position_policy_fallback")
                    .or_default() += fallback;
            }
        }
        let mut budget = lower(lower(self.cash, capacity), target * selected.len() as f64);
        if scale < 1.0 {
            budget = higher(budget * scale, 0.0);
        }
        for ((asset, cell, score), weight) in selected.into_iter().zip(weights) {
            if self.positions.len() >= config.max_positions {
                count(&mut self.output.counts, "buy_no_slot");
                break;
            }
            let value = self.market_value();
            let capacity = (self.cash + value) * config.max_exposure - value;
            let allocation = lower(lower(lower(budget * weight, target), self.cash), capacity);
            if allocation <= 0.0 {
                count(&mut self.output.counts, "buy_exposure");
                continue;
            }
            let price = hooks.refill(day, asset, cell, "buy", market.entry_price(cell, config))?;
            let scale = market.scale(cell);
            if scale == 0.0 {
                return Err(ExecutionError::ZeroDivision("zero entry price scale"));
            }
            let mut fill = price / scale;
            if market.scales.is_some() && !config.minute_fill && market.entry_prices.is_none() {
                fill = rounded(fill, 3);
            }
            let cost = fill * 100.0 * config.buy_factor;
            if cost == 0.0 {
                return Err(ExecutionError::ZeroDivision("zero lot cost"));
            }
            let lots = if market.panel.is_some() {
                (allocation / (price * config.buy_factor) / 100.0).floor()
            } else {
                (allocation / cost).floor()
            };
            let shares = lots * 100.0 / scale;
            let entry_value = numpy_money(if market.panel.is_some() {
                shares * price * config.buy_factor
            } else {
                lots * cost
            });
            if shares <= 0.0 {
                count(&mut self.output.counts, "buy_lot_size");
                continue;
            }
            if entry_value > self.cash + 1e-6 {
                count(&mut self.output.counts, "buy_cash");
                continue;
            }
            if entry_value > capacity + 1e-6 {
                count(&mut self.output.counts, "buy_exposure");
                continue;
            }
            self.cash = numpy_money(self.cash - entry_value);
            let mut pos = Position::new(asset, day, cell, price, score);
            pos.lots = lots;
            pos.shares = shares;
            pos.fill_price = fill;
            pos.entry_value = entry_value;
            pos.position_pct = entry_value / equity;
            if let Some(existing) = self
                .positions
                .iter_mut()
                .find(|holding| holding.asset == asset)
            {
                *existing = pos;
            } else {
                self.positions.push(pos);
            }
        }
        Ok(())
    }

    fn mark(&mut self, market: &Market<'_>, config: &Config, day: usize) {
        for pos in &mut self.positions {
            let cell = market.cell(day, pos.asset);
            if market.labels[pos.day] == market.labels[day] {
                if let Some(post_high) = market
                    .entry_post_high
                    .as_ref()
                    .map(|values| values.at(cell))
                    .filter(|&value| valid_price(value))
                {
                    pos.high = higher(pos.high, post_high);
                } else if !(config.close_entry && !market.intraday_entry(cell)) {
                    let high = market.high.at(cell);
                    if valid_price(high) {
                        pos.high = higher(pos.high, high);
                    }
                }
            } else {
                let high = market.high.at(cell);
                if valid_price(high) {
                    pos.high = higher(pos.high, high);
                }
            }
        }
        if market.panel.is_some() {
            for cell in market.day_cells(day) {
                let close = market.close.at(cell);
                if valid_price(close) {
                    self.last_close[market.axes(cell).1] = close;
                }
            }
        } else {
            let start = market.cell(day, 0);
            for (asset, last) in self.last_close.iter_mut().enumerate() {
                let close = market.close.at(start + asset);
                if valid_price(close) {
                    *last = close;
                }
            }
        }
        let value = self.market_value();
        let equity = self.cash + value;
        self.peak = higher(self.peak, equity);
        self.output.curve.push((
            rounded(equity, 2),
            rounded(self.cash, 2),
            self.positions.len(),
            rounded(if equity > 0.0 { value / equity } else { 0.0 }, 4),
            rounded(
                if self.peak > 0.0 {
                    (equity - self.peak) / self.peak
                } else {
                    0.0
                },
                4,
            ),
        ));
    }

    fn settle(&mut self, run: &Execution<'_, '_>) -> Result<()> {
        let Execution {
            market,
            config,
            hooks,
        } = *run;
        self.output.pending = self
            .positions
            .iter()
            .filter(|pos| pos.pending.is_some())
            .count();
        if config.open_exit || market.opening_exit_blocked.is_some() {
            return Ok(());
        }
        let mut index = 0;
        while index < self.positions.len() {
            let position = &self.positions[index];
            let asset = position.asset;
            let valid = |cell| valid_price(market.exit_price(cell, config));
            let cell = if let Some(panel) = &market.panel {
                panel.by_asset[asset]
                    .iter()
                    .rev()
                    .copied()
                    .find(|&cell| valid(cell))
            } else {
                (0..market.days)
                    .rev()
                    .map(|day| market.cell(day, asset))
                    .find(|&cell| valid(cell))
            };
            if let Some(cell) = cell {
                let (day, _) = market.axes(cell);
                let exit = Exit {
                    reason: position.pending.map_or("end", |pos| pos.reason),
                    signal_day: day,
                    signal_code: -1,
                    override_price: None,
                    timing: ExitTiming::Scheduled,
                };
                let price =
                    hooks.refill(day, asset, cell, "sell", market.exit_price(cell, config))?;
                self.sell(run, index, Bar { day, cell }, exit, price)?;
                self.output.settled += 1;
            } else {
                index += 1;
            }
        }
        if self.output.settled > 0 && !self.output.curve.is_empty() {
            let value = self.market_value();
            let equity = rounded(self.cash + value, 2);
            let peak = self
                .output
                .curve
                .iter()
                .take(self.output.curve.len() - 1)
                .fold(higher(config.starting_cash, equity), |peak, point| {
                    higher(peak, point.0)
                });
            if let Some(point) = self.output.curve.last_mut() {
                *point = (
                    equity,
                    rounded(self.cash, 2),
                    self.positions.len(),
                    if equity > 0.0 {
                        rounded(value / equity, 4)
                    } else {
                        0.0
                    },
                    if peak > 0.0 {
                        rounded((equity - peak) / peak, 4)
                    } else {
                        0.0
                    },
                );
            }
        }
        Ok(())
    }
}

// NumPy sums contiguous float64 weights pairwise. The operation order matters
// at the exact budget for a whole lot.
pub(crate) fn numpy_sum(values: &[f64]) -> f64 {
    if values.len() < 8 {
        return values.iter().copied().fold(-0.0, |acc, value| acc + value);
    }
    if values.len() <= 128 {
        let mut lanes = [0.0; 8];
        lanes.copy_from_slice(&values[..8]);
        let (rows, remainder) = values[8..].as_chunks::<8>();
        for row in rows {
            for (lane, value) in lanes.iter_mut().zip(row) {
                *lane += value;
            }
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        return remainder
            .iter()
            .fold(((a + b) + (c + d)) + ((e + f) + (g + h)), |acc, value| {
                acc + value
            });
    }
    let mid = values.len() / 16 * 8;
    numpy_sum(&values[..mid]) + numpy_sum(&values[mid..])
}

fn process_risk_exits(
    account: &mut Portfolio,
    run: &Execution<'_, '_>,
    day: usize,
    phase: RiskPhase,
) -> Result<()> {
    let Execution { market, config, .. } = *run;
    let mut index = 0;
    while index < account.positions.len() {
        let pos = &account.positions[index];
        let cell = market.cell(day, pos.asset);
        let quoted = market
            .panel
            .as_ref()
            .map_or(market.tradable[cell] != 0, |panel| cell < panel.axes.len());
        let eligible = pos.pending.is_none()
            && market.labels[pos.day] != market.labels[day]
            && quoted
            && valid_price(pos.entry_price);
        if eligible
            && let Some(exit) = risk_exit(market, config, pos, day, cell, phase)
            && account.try_sell(run, index, Bar { day, cell }, exit)?
        {
            continue;
        }
        index += 1;
    }
    Ok(())
}

fn process_scheduled_exits(
    account: &mut Portfolio,
    run: &Execution<'_, '_>,
    day: usize,
    only_pending_next_open: bool,
) -> Result<()> {
    let Execution { market, config, .. } = *run;
    let mut index = 0;
    while index < account.positions.len() {
        let position = &account.positions[index];
        if market.labels[position.day] == market.labels[day]
            || (only_pending_next_open && !position.next_open)
        {
            index += 1;
            continue;
        }
        let cell = market.cell(day, position.asset);
        if let Some(exit) =
            scheduled_exit(market, config, position, day, cell, day + 1 == market.days)?
            && account.try_sell(run, index, Bar { day, cell }, exit)?
        {
            continue;
        }
        index += 1;
    }
    Ok(())
}

fn portfolio(run: &Execution<'_, '_>) -> Result<Output> {
    let Execution {
        market,
        config,
        hooks,
    } = *run;
    let mut account = Portfolio::new(market, config);
    for day in 0..market.days {
        if day % 20 == 0 {
            if hooks.is_cancelled()? {
                break;
            }
            if hooks.progress.is_some() {
                hooks.notify(
                    day + 1,
                    market.days,
                    day,
                    rounded(account.cash + account.market_value(), 2),
                )?;
            }
        }
        account.exclusions.fill(0);
        for pos in &mut account.positions {
            pos.duration += 1;
        }

        if config.open_exit {
            process_scheduled_exits(&mut account, run, day, false)?;
        }
        // A verified minute fill uses close_t plus a price override. The daily
        // bar cannot establish that an intraday sale preceded that fill.
        let minute_entry = market.entry_prices.is_some()
            && market
                .day_cells(day)
                .any(|cell| market.entry[cell] != 0 && market.intraday_entry(cell));
        if config.entries_at_open || minute_entry {
            process_risk_exits(&mut account, run, day, RiskPhase::Open)?;
            if config.minute_trigger {
                process_scheduled_exits(&mut account, run, day, true)?;
            }
            if day + 1 < market.days && config.max_positions > 0 {
                let selected = account.select(market, config, hooks, day)?;
                account.buy(market, config, hooks, day, selected)?;
            }
            process_risk_exits(&mut account, run, day, RiskPhase::Intraday)?;
            if !config.open_exit {
                process_scheduled_exits(&mut account, run, day, false)?;
            }
        } else {
            process_risk_exits(&mut account, run, day, RiskPhase::All)?;
            if !config.open_exit {
                process_scheduled_exits(&mut account, run, day, false)?;
            }
            if day + 1 < market.days && config.max_positions > 0 {
                let selected = account.select(market, config, hooks, day)?;
                account.buy(market, config, hooks, day, selected)?;
            }
        }
        account.mark(market, config, day);
    }
    account.settle(run)?;
    Ok(account.output)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (market, configuration, hooks, limits, raw_candidates=None, panel_axes=None))]
pub(crate) fn execute_matrix(
    market: &Bound<'_, PyAny>,
    configuration: &Bound<'_, PyAny>,
    hooks: &Bound<'_, PyAny>,
    limits: (usize, f64),
    raw_candidates: Option<usize>,
    panel_axes: Option<(
        PyReadonlyArray1<'_, usize>,
        PyReadonlyArray1<'_, usize>,
        usize,
    )>,
) -> PyResult<Output> {
    let config = Config::read(configuration, limits.0, limits.1)?;
    let hooks = python_hooks(hooks)?;
    let entry = matrix_array::<u8>(market, "entry")?;
    let shape = entry.shape();
    let mut labels: Vec<String> = market.getattr("timestamp_labels")?.extract()?;
    let (panel, days, assets) = if let Some((date_ids, asset_ids, assets)) = panel_axes {
        if shape != [1, date_ids.len() + 1] {
            return Err(PyValueError::new_err(
                "panel columns must include a missing-row sentinel",
            ));
        }
        let days = labels.len();
        (
            Some(PanelLayout::new(
                days,
                assets,
                date_ids.as_slice()?,
                asset_ids.as_slice()?,
            )?),
            days,
            assets,
        )
    } else {
        (None, shape[0], shape[1])
    };
    if labels.len() != days {
        return Err(PyValueError::new_err(
            "market matrix has inconsistent time labels",
        ));
    }
    for label in &mut labels {
        if let Some(date) = label.get(..10) {
            label.truncate(date.len());
        }
    }
    let open = FloatArray::read(&market.getattr("open")?)?;
    let high = FloatArray::read(&market.getattr("high")?)?;
    let low = FloatArray::read(&market.getattr("low")?)?;
    let close = FloatArray::read(&market.getattr("close")?)?;
    let score = FloatArray::read(&market.getattr("score")?)?;
    let entry_prices = market.getattr("entry_price")?;
    let entry_prices = (!entry_prices.is_none())
        .then(|| FloatArray::read(&entry_prices))
        .transpose()?;
    let entry_post_high = market.getattr("entry_post_high")?;
    let entry_post_high = (!entry_post_high.is_none())
        .then(|| FloatArray::read(&entry_post_high))
        .transpose()?;
    let scales = market.getattr("price_scale")?;
    let scales = (!scales.is_none())
        .then(|| FloatArray::read(&scales))
        .transpose()?;
    let exit = matrix_array::<u8>(market, "exit")?;
    let tradable = matrix_array::<u8>(market, "tradable")?;
    let limit_up = matrix_array::<u8>(market, "limit_up_locked")?;
    let limit_down = matrix_array::<u8>(market, "limit_down_locked")?;
    let opening_exit_blocked_attr = market.getattr("opening_exit_blocked")?;
    let opening_limits = market
        .getattr("opening_limits")?
        .extract::<Option<PyReadonlyArray2<'_, u8>>>()?;
    let entry_day = matrix_array::<i32>(market, "entry_signal_time")?;
    let exit_day = matrix_array::<i32>(market, "exit_signal_time")?;
    let entry_code = matrix_array::<i16>(market, "entry_signal_code")?;
    let exit_code = matrix_array::<i16>(market, "exit_signal_code")?;
    // A user callback may re-enter Python and mutate aliases to its
    // NumPy inputs. Snapshot every numeric view before any such callback.
    let copy = hooks.cancelled.is_some()
        || hooks.progress.is_some()
        || hooks.minute_price.is_some()
        || hooks.policy.is_some();
    let opening_exit_blocked_u8 = (!opening_exit_blocked_attr.is_none())
        .then(|| opening_exit_blocked_attr.extract::<PyReadonlyArray2<'_, u8>>().ok())
        .flatten();
    let opening_exit_blocked = if let Some(ref array) = opening_exit_blocked_u8 {
        Some(buffer(array, shape, copy)?)
    } else if !opening_exit_blocked_attr.is_none() {
        let array = opening_exit_blocked_attr.extract::<PyReadonlyArray2<'_, bool>>()?;
        let values = row_major(&array, shape)?;
        Some(Cow::Owned(values.iter().map(|&flag| u8::from(flag)).collect()))
    } else {
        None
    };
    let exit_signal_nonempty = market
        .getattr("exit_signal_ids")?
        .extract::<Vec<String>>()?
        .into_iter()
        .map(|id| !id.is_empty())
        .collect();
    let columns = Market {
        days,
        assets,
        labels,
        panel,
        open: open.view(shape, copy)?,
        high: high.view(shape, copy)?,
        low: low.view(shape, copy)?,
        close: close.view(shape, copy)?,
        score: score.view(shape, copy)?,
        entry_prices: entry_prices
            .as_ref()
            .map(|p| p.view(shape, copy))
            .transpose()?,
        entry_post_high: entry_post_high
            .as_ref()
            .map(|p| p.view(shape, copy))
            .transpose()?,
        scales: scales.as_ref().map(|p| p.view(shape, copy)).transpose()?,
        entry: buffer(&entry, shape, copy)?,
        exit: buffer(&exit, shape, copy)?,
        tradable: buffer(&tradable, shape, copy)?,
        limit_up: buffer(&limit_up, shape, copy)?,
        limit_down: buffer(&limit_down, shape, copy)?,
        opening_exit_blocked,
        opening_limits: opening_limits
            .as_ref()
            .map(|v| buffer(v, shape, copy))
            .transpose()?,
        entry_day: buffer(&entry_day, shape, copy)?,
        exit_day: buffer(&exit_day, shape, copy)?,
        entry_code: buffer(&entry_code, shape, copy)?,
        exit_code: buffer(&exit_code, shape, copy)?,
        exit_signal_nonempty,
    };
    Ok(simulate(&columns, &config, &hooks, raw_candidates)?)
}

pub(crate) fn simulate(
    market: &Market<'_>,
    config: &Config,
    hooks: &Hooks<'_>,
    raw_candidates: Option<usize>,
) -> Result<Output> {
    let run = Execution {
        market,
        config,
        hooks,
    };
    match raw_candidates {
        Some(count) => independent(&run, count),
        None => portfolio(&run),
    }
}

#[cfg(feature = "standalone")]
pub(crate) struct DenseMarket<'a> {
    pub(crate) labels: Vec<String>,
    pub(crate) assets: usize,
    pub(crate) quotes: [&'a [f32]; 4],
    pub(crate) price_scale: Option<&'a [f32]>,
    pub(crate) score: &'a [f32],
    pub(crate) entry: &'a [u8],
    pub(crate) exit: &'a [u8],
    pub(crate) tradable: &'a [u8],
    pub(crate) limit_up: &'a [u8],
    pub(crate) limit_down: &'a [u8],
    pub(crate) entry_day: &'a [i32],
    pub(crate) exit_day: &'a [i32],
}

#[cfg(feature = "standalone")]
impl<'a> DenseMarket<'a> {
    fn into_market(self) -> Market<'a> {
        let [open, high, low, close] = self.quotes;
        let missing_codes = vec![-1; self.entry.len()];
        Market {
            days: self.labels.len(),
            assets: self.assets,
            labels: self.labels,
            panel: None,
            open: Floats::Single(Cow::Borrowed(open)),
            high: Floats::Single(Cow::Borrowed(high)),
            low: Floats::Single(Cow::Borrowed(low)),
            close: Floats::Single(Cow::Borrowed(close)),
            entry_prices: None,
            entry_post_high: None,
            scales: self
                .price_scale
                .map(|values| Floats::Single(Cow::Borrowed(values))),
            score: Floats::Single(Cow::Borrowed(self.score)),
            entry: Cow::Borrowed(self.entry),
            exit: Cow::Borrowed(self.exit),
            tradable: Cow::Borrowed(self.tradable),
            limit_up: Cow::Borrowed(self.limit_up),
            limit_down: Cow::Borrowed(self.limit_down),
            opening_exit_blocked: None,
            opening_limits: None,
            entry_day: Cow::Borrowed(self.entry_day),
            exit_day: Cow::Borrowed(self.exit_day),
            entry_code: Cow::Owned(missing_codes.clone()),
            exit_code: Cow::Owned(missing_codes),
            exit_signal_nonempty: Vec::new(),
        }
    }
}
