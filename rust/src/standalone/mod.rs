//! Standalone daily backtests over local Parquet input.

mod parquet_input;
mod report;
mod signals;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use chrono::{Days, NaiveDate};
use serde::Deserialize;

use crate::matrix_execution::{Config, DenseMarket, Hooks, Market, simulate};
use crate::matrix_preparation::{bar_flags, shift_signals};
use parquet_input::Panel;
use report::ReportOptions;
use signals::Strategy;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const PRICE_COLUMNS: [&str; 4] = ["open", "high", "low", "close"];
const PRICE_SCALE: &str = "_backtest_cum_factor";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    data: PathBuf,
    start: Option<String>,
    end: Option<String>,
    #[serde(default)]
    symbols: Vec<String>,
    #[serde(default)]
    mode: Mode,
    #[serde(default)]
    matcher: Matcher,
    strategy: Strategy,
    #[serde(default)]
    price_view: PriceView,
    #[serde(default)]
    options: ReportOptions,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    #[default]
    Portfolio,
    Independent,
}

#[derive(Default, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum PriceView {
    #[default]
    AsStored,
    Raw,
    Qfq {
        anchor: String,
    },
    Hfq {
        anchor: String,
    },
}

impl PriceView {
    fn is_adjusted(&self) -> bool {
        matches!(self, Self::Qfq { .. } | Self::Hfq { .. })
    }

    fn apply(&self, panel: &mut Panel, quotes: [usize; 4]) -> Result<Option<Vec<f32>>> {
        let anchor = match self {
            Self::AsStored => {
                return Ok(panel.column_index(PRICE_SCALE).map(|column| {
                    panel.columns[column]
                        .iter()
                        .map(|&value| value as f32)
                        .collect()
                }));
            }
            Self::Raw => return Ok(None),
            Self::Qfq { anchor } | Self::Hfq { anchor } => date_number(anchor)?,
        };
        if anchor < panel.days[0] || anchor > *panel.days.last().expect("nonempty panel") {
            return Err("price anchor must be inside the observed input date range".into());
        }
        let factor_column = panel.required_column("cumulative_factor")?;
        let mut anchor_factors = vec![None; panel.symbols.len()];
        for (day_index, &day) in panel.days.iter().enumerate() {
            if day > anchor {
                break;
            }
            for (asset, stored) in anchor_factors.iter_mut().enumerate() {
                let index = day_index * panel.symbols.len() + asset;
                if panel.present[index] {
                    let factor = panel.columns[factor_column][index];
                    if factor.is_finite() && factor > 0.0 {
                        *stored = Some(factor);
                    }
                }
            }
        }
        let mut scales = vec![f32::NAN; panel.present.len()];
        for (index, scale) in scales.iter_mut().enumerate() {
            if !panel.present[index] {
                continue;
            }
            let asset = index % panel.symbols.len();
            let at_anchor =
                anchor_factors[asset].ok_or("missing cumulative factor at price anchor")?;
            let factor = panel.columns[factor_column][index];
            let ratio = factor / at_anchor;
            if !ratio.is_finite() || ratio <= 0.0 || !(ratio as f32).is_normal() {
                return Err("invalid cumulative factor at bar date".into());
            }
            *scale = ratio as f32;
            for column in quotes {
                let price = &mut panel.columns[column][index];
                if price.is_finite() {
                    *price *= ratio;
                    if !price.is_finite() || !(*price as f32).is_finite() {
                        return Err("adjusted price exceeds matrix precision".into());
                    }
                }
            }
        }
        Ok(Some(scales))
    }
}

#[derive(Clone, Copy, Default, Deserialize)]
enum Fill {
    #[default]
    #[serde(rename = "close_t")]
    Close,
    #[serde(rename = "open_t")]
    Open,
    #[serde(rename = "open_t+1")]
    NextOpen,
}

impl Fill {
    fn next_open(self) -> bool {
        matches!(self, Self::NextOpen)
    }

    fn at_open(self) -> bool {
        matches!(self, Self::Open | Self::NextOpen)
    }
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TakeProfitMode {
    #[default]
    Intraday,
    Close,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Sizing {
    #[default]
    Equal,
    ScoreWeight,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Matcher {
    matching: Fill,
    entry_fill: Option<Fill>,
    exit_fill: Option<Fill>,
    fees_pct: f64,
    commission_pct: Option<f64>,
    stamp_tax_pct: Option<f64>,
    slippage_bps: f64,
    stop_loss_pct: Option<f64>,
    take_profit_pct: Option<f64>,
    trailing_stop_pct: Option<f64>,
    trailing_take_profit_activate_pct: Option<f64>,
    trailing_take_profit_drawdown_pct: Option<f64>,
    max_hold_days: Option<usize>,
    max_positions: usize,
    max_exposure_pct: f64,
    score_min: Option<f64>,
    score_max: Option<f64>,
    initial_capital: f64,
    position_sizing: Sizing,
    score_descending: bool,
    hold_limit_up: bool,
    take_profit_mode: TakeProfitMode,
}

impl Default for Matcher {
    fn default() -> Self {
        Self {
            matching: Fill::Close,
            entry_fill: None,
            exit_fill: None,
            fees_pct: 0.0002,
            commission_pct: None,
            stamp_tax_pct: None,
            slippage_bps: 5.0,
            stop_loss_pct: None,
            take_profit_pct: None,
            trailing_stop_pct: None,
            trailing_take_profit_activate_pct: None,
            trailing_take_profit_drawdown_pct: None,
            max_hold_days: None,
            max_positions: 10,
            max_exposure_pct: 1.0,
            score_min: None,
            score_max: None,
            initial_capital: 1_000_000.0,
            position_sizing: Sizing::Equal,
            score_descending: true,
            hold_limit_up: false,
            take_profit_mode: TakeProfitMode::Intraday,
        }
    }
}

impl Matcher {
    fn config(&self, mode: Mode) -> Result<Config> {
        let commission = self.commission_pct.unwrap_or(self.fees_pct);
        let stamp = self.stamp_tax_pct.unwrap_or(0.0);
        let slippage = self.slippage_bps / 10_000.0;
        if self.initial_capital <= 0.0
            || commission < 0.0
            || stamp < 0.0
            || slippage < 0.0
            || commission + stamp + slippage >= 1.0
        {
            return Err("invalid initial capital or trade costs".into());
        }
        let entry_fill = self.entry_fill.unwrap_or(self.matching);
        let exit_fill = self.exit_fill.unwrap_or(self.matching);
        let open_exit = exit_fill.next_open();
        Ok(Config {
            entries_at_open: entry_fill.at_open(),
            close_entry: matches!(entry_fill, Fill::Close),
            open_exit,
            close_exit: !open_exit,
            minute_trigger: false,
            minute_fill: false,
            hold_limit_up: self.hold_limit_up,
            take_profit_close: matches!(self.take_profit_mode, TakeProfitMode::Close),
            score_descending: self.score_descending,
            buy_factor: 1.0 + (commission + slippage),
            sell_factor: 1.0 - (commission + stamp + slippage),
            stop_loss: self.stop_loss_pct,
            take_profit: self.take_profit_pct,
            trailing_stop: self.trailing_stop_pct,
            trailing_activate: self.trailing_take_profit_activate_pct,
            trailing_drawdown: self.trailing_take_profit_drawdown_pct,
            max_hold: self.max_hold_days.map(|days| days as f64),
            max_positions: if mode == Mode::Portfolio {
                self.max_positions
            } else {
                0
            },
            max_exposure: self.max_exposure_pct.clamp(0.0, 1.0),
            score_min: self.score_min,
            score_max: self.score_max,
            starting_cash: self.initial_capital,
            score_weight: matches!(self.position_sizing, Sizing::ScoreWeight),
        })
    }
}

struct SessionRange {
    start: Option<i32>,
    end: Option<i32>,
}

impl SessionRange {
    fn contains(&self, day: i32) -> bool {
        self.start.is_none_or(|start| day >= start) && self.end.is_none_or(|end| day <= end)
    }
}

fn date_number(value: &str) -> Result<i32> {
    let date = NaiveDate::parse_from_str(value, "%Y-%m-%d")?;
    Ok(i32::try_from(
        date.signed_duration_since(chrono::DateTime::UNIX_EPOCH.date_naive())
            .num_days(),
    )?)
}

fn date_label(day: i32) -> Result<String> {
    let date = if day < 0 {
        chrono::DateTime::UNIX_EPOCH
            .date_naive()
            .checked_sub_days(Days::new(u64::from(day.unsigned_abs())))
    } else {
        chrono::DateTime::UNIX_EPOCH
            .date_naive()
            .checked_add_days(Days::new(day as u64))
    };
    Ok(date
        .ok_or("Parquet date outside the supported calendar")?
        .to_string())
}

fn input_fields(request: &Request) -> Result<parquet_input::Fields> {
    let mut required: BTreeSet<String> = PRICE_COLUMNS.iter().map(|name| (*name).into()).collect();
    let mut optional: HashMap<String, f64> = [
        ("volume", 1.0),
        ("signal_limit_up", 0.0),
        ("signal_limit_down", 0.0),
    ]
    .into_iter()
    .map(|(name, default)| (name.into(), default))
    .collect();
    request.strategy.fields(&mut required, &mut optional)?;
    if request.price_view.is_adjusted() {
        required.insert("cumulative_factor".into());
    } else if matches!(request.price_view, PriceView::AsStored) {
        optional.insert(PRICE_SCALE.into(), f64::NAN);
    }
    Ok(parquet_input::Fields { required, optional })
}

/// Read a daily Parquet request and write a legacy-compatible result as JSON.
pub fn run(request_path: &Path, output: impl Write) -> Result<()> {
    let request: Request = serde_json::from_reader(BufReader::new(File::open(request_path)?))?;
    let preparation_start = Instant::now();
    let range = SessionRange {
        start: request.start.as_deref().map(date_number).transpose()?,
        end: request.end.as_deref().map(date_number).transpose()?,
    };
    if range.start.zip(range.end).is_some_and(|(a, b)| a > b) {
        return Err("start date must not be after end date".into());
    }
    let config = request.matcher.config(request.mode)?;
    let fields = input_fields(&request)?;
    let input = request_path
        .parent()
        .unwrap_or(Path::new("."))
        .join(&request.data);
    let mut panel = parquet_input::read(&input, &range, &request.symbols, &fields)?;
    if panel.present.is_empty() {
        serde_json::to_writer(output, &report::empty())?;
        return Ok(());
    }
    let price_columns = [
        panel.required_column("open")?,
        panel.required_column("high")?,
        panel.required_column("low")?,
        panel.required_column("close")?,
    ];
    let scale = request.price_view.apply(&mut panel, price_columns)?;
    let signals = request.strategy.evaluate(&panel)?;
    let raw_count = signals.entry.iter().filter(|&&entry| entry != 0).count();
    let days = panel.days.len();
    let assets = panel.symbols.len();
    let quotes = price_columns.map(|column| {
        panel.columns[column]
            .iter()
            .map(|&value| {
                let cast = value as f32;
                if cast.is_finite() { cast } else { f32::NAN }
            })
            .collect::<Vec<_>>()
    });
    let volume = panel.required_column("volume")?;
    let upper = panel.required_column("signal_limit_up")?;
    let lower = panel.required_column("signal_limit_down")?;
    let limit_up: Vec<_> = panel.columns[upper]
        .iter()
        .map(|&v| u8::from(v.is_finite() && v != 0.0))
        .collect();
    let limit_down: Vec<_> = panel.columns[lower]
        .iter()
        .map(|&v| u8::from(v.is_finite() && v != 0.0))
        .collect();
    let mut present = Vec::with_capacity(panel.present.len());
    let mut tradable = Vec::with_capacity(panel.present.len());
    for (cell, &volume) in panel.columns[volume].iter().enumerate() {
        let volume = volume as f32;
        let volume = if volume.is_finite() { volume } else { 0.0 };
        let (exists, allowed) = bar_flags(quotes.each_ref().map(|col| col[cell]), volume);
        present.push(u8::from(exists));
        tradable.push(u8::from(allowed));
    }
    let entry = shift_signals(
        &signals.entry,
        None,
        &present,
        days,
        assets,
        usize::from(request.matcher.entry_fill.unwrap_or(request.matcher.matching).next_open()),
    )?;
    let exit = shift_signals(
        &signals.exit,
        None,
        &present,
        days,
        assets,
        usize::from(config.open_exit),
    )?;
    let candidate_count = match request.mode {
        Mode::Portfolio if entry.flags.iter().all(|&v| v == 0) => {
            serde_json::to_writer(output, &report::empty())?;
            return Ok(());
        }
        Mode::Portfolio => None,
        Mode::Independent if raw_count == 0 => {
            serde_json::to_writer(output, &report::empty())?;
            return Ok(());
        }
        Mode::Independent => Some(raw_count),
    };
    let labels: Vec<_> = panel
        .days
        .iter()
        .map(|&day| date_label(day))
        .collect::<Result<_>>()?;
    let input = DenseMarket {
        labels: labels.clone(),
        assets,
        quotes: quotes.each_ref().map(Vec::as_slice),
        price_scale: scale.as_deref(),
        score: &signals.score,
        entry: &entry.flags,
        exit: &exit.flags,
        tradable: &tradable,
        limit_up: &limit_up,
        limit_down: &limit_down,
        entry_day: &entry.source,
        exit_day: &exit.source,
    };
    let preparation_ms = preparation_start.elapsed().as_secs_f64() * 1_000.0;
    let simulation_start = Instant::now();
    let result = simulate(
        &Market::dense(input),
        &config,
        &Hooks::default(),
        candidate_count,
    )?;
    let simulation_ms = simulation_start.elapsed().as_secs_f64() * 1_000.0;
    let stats_start = Instant::now();
    let mut report = report::build(
        result,
        &labels,
        &panel.symbols,
        &panel.names,
        candidate_count,
        config.starting_cash,
        &request.options,
    );
    report.stats["native_timing_ms"] = serde_json::json!({
        "prepare": preparation_ms,
        "simulate": simulation_ms,
        "report": stats_start.elapsed().as_secs_f64() * 1_000.0,
    });
    serde_json::to_writer(output, &report)?;
    Ok(())
}
