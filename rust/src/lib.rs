//! Batched kernels for the legacy matcher. Order execution and accounting stay in Python.

use std::cmp::Ordering;

use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const SUSPENDED: usize = 0;
const INVALID_PRICE: usize = 1;
const LIMIT_UP: usize = 2;
const SCORE_FILTER: usize = 3;
const SAME_DAY_REENTRY: usize = 4;
const NO_SLOT: usize = 5;

type Candidate = (usize, f64);
type DailySelection = (Vec<Candidate>, [usize; 6], bool);
type BarIndex<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i32>>);

fn matrix_array<'py, T: Element>(
    market: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<PyReadonlyArray2<'py, T>> {
    Ok(market.getattr(name)?.extract()?)
}

fn row_major<'a, T: Element>(
    array: &'a PyReadonlyArray2<'_, T>,
    shape: &[usize],
) -> PyResult<&'a [T]> {
    if array.shape() != shape
        || !array.is_c_contiguous()
        || !(array.data() as usize).is_multiple_of(std::mem::align_of::<T>())
    {
        return Err(PyValueError::new_err(
            "expected matching row-major matrices",
        ));
    }
    Ok(array.as_slice()?)
}

struct Quotes<'a> {
    open: &'a [f32],
    high: &'a [f32],
    low: &'a [f32],
    close: &'a [f32],
}

impl Quotes<'_> {
    #[inline]
    fn has_bar(&self, index: usize) -> bool {
        self.close[index].is_finite()
            || self.open[index].is_finite()
            || self.high[index].is_finite()
            || self.low[index].is_finite()
    }

    #[inline]
    fn one_price(&self, index: usize, scale: f64) -> bool {
        let prices = [
            f64::from(self.open[index]),
            f64::from(self.high[index]),
            f64::from(self.low[index]),
            f64::from(self.close[index]),
        ];
        if !prices.iter().all(|price| price.is_finite() && *price > 0.0) {
            return false;
        }
        let highest = prices.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let lowest = prices.into_iter().fold(f64::INFINITY, f64::min);
        highest - lowest <= (prices[3].abs() * 1e-4).max(0.01 * scale)
    }
}

fn rank_candidate(left: &Candidate, right: &Candidate) -> Ordering {
    // Python sorts equal scores by the original asset order. Include that key
    // for both partitioning and sorting, so selecting only the top N is exact.
    right
        .1
        .partial_cmp(&left.1)
        .expect("NaN scores use the reference matcher")
        .then_with(|| left.0.cmp(&right.0))
}

/// Return the selected entries and the original rejection counts for a day.
#[pyfunction]
fn select_daily_entries(
    market: &Bound<'_, PyAny>,
    entry_prices: PyReadonlyArray2<'_, f32>,
    day: usize,
    held: Vec<usize>,
    sold: Vec<usize>,
    slots: usize,
    filters: (bool, Option<f64>, Option<f64>),
) -> PyResult<Option<DailySelection>> {
    let shape = entry_prices.shape();
    let (days, assets) = (shape[0], shape[1]);
    if day >= days {
        return Err(PyValueError::new_err("trading day outside matrix"));
    }
    let (close_entry, score_min, score_max) = filters;
    let entry = matrix_array::<u8>(market, "entry")?;
    let tradable = matrix_array::<u8>(market, "tradable")?;
    let limit_up = matrix_array::<u8>(market, "limit_up_locked")?;
    let score = matrix_array::<f32>(market, "score")?;
    let signal_day = matrix_array::<i32>(market, "entry_signal_time")?;
    let open = matrix_array::<f32>(market, "open")?;
    let high = matrix_array::<f32>(market, "high")?;
    let low = matrix_array::<f32>(market, "low")?;
    let close = matrix_array::<f32>(market, "close")?;
    let scale: Option<PyReadonlyArray2<'_, f32>> = market.getattr("price_scale")?.extract()?;
    let quotes = Quotes {
        open: row_major(&open, shape)?,
        high: row_major(&high, shape)?,
        low: row_major(&low, shape)?,
        close: row_major(&close, shape)?,
    };
    let entry = row_major(&entry, shape)?;
    let tradable = row_major(&tradable, shape)?;
    let limit_up = row_major(&limit_up, shape)?;
    let entry_prices = row_major(&entry_prices, shape)?;
    let score = row_major(&score, shape)?;
    let signal_day = row_major(&signal_day, shape)?;
    let scale = scale
        .as_ref()
        .map(|array| row_major(array, shape))
        .transpose()?;

    let mut excluded = vec![0u8; assets];
    for asset in sold {
        if let Some(flag) = excluded.get_mut(asset) {
            *flag = 1;
        }
    }
    for asset in held {
        if let Some(flag) = excluded.get_mut(asset) {
            *flag = 2;
        }
    }

    let mut counts = [0usize; 6];
    let mut candidates = Vec::new();
    let mut python_sort = false;
    let start = day * assets;
    for (asset, (&signal, &position)) in entry[start..start + assets]
        .iter()
        .zip(&excluded)
        .enumerate()
    {
        if signal == 0 || position == 2 {
            continue;
        }
        if position == 1 {
            counts[SAME_DAY_REENTRY] += 1;
            continue;
        }
        let index = start + asset;
        if tradable[index] == 0 {
            counts[SUSPENDED] += 1;
            continue;
        }
        let price = entry_prices[index];
        if !price.is_finite() || price <= 0.0 {
            counts[INVALID_PRICE] += 1;
            continue;
        }
        if limit_up[index] != 0
            && (close_entry || quotes.one_price(index, scale.map_or(1.0, |s| f64::from(s[index]))))
        {
            counts[LIMIT_UP] += 1;
            continue;
        }
        let signal_day = signal_day[index];
        let value = if signal_day < 0 {
            0.0
        } else {
            let signal_day = signal_day as usize;
            if signal_day >= days {
                return Ok(None);
            }
            f64::from(score[signal_day * assets + asset])
        };
        if score_min.is_some_and(|min| value < min) || score_max.is_some_and(|max| value > max) {
            counts[SCORE_FILTER] += 1;
            continue;
        }
        if slots == 0 {
            counts[NO_SLOT] += 1;
        } else {
            python_sort |= value.is_nan();
            candidates.push((asset, value));
        }
    }
    // Preserve Python's input-order-dependent sort for non-orderable scores.
    if python_sort {
        return Ok(Some((candidates, counts, true)));
    }
    if candidates.len() > slots {
        candidates.select_nth_unstable_by(slots, rank_candidate);
        candidates.truncate(slots);
    }
    candidates.sort_unstable_by(rank_candidate);
    Ok(Some((candidates, counts, false)))
}

/// Index the stored future bars of each signalled asset once for the whole run.
#[pyfunction]
fn present_bar_index<'py>(
    py: Python<'py>,
    market: &Bound<'py, PyAny>,
    active_assets: Vec<usize>,
) -> PyResult<BarIndex<'py>> {
    let open = matrix_array::<f32>(market, "open")?;
    let high = matrix_array::<f32>(market, "high")?;
    let low = matrix_array::<f32>(market, "low")?;
    let close = matrix_array::<f32>(market, "close")?;
    let shape = open.shape();
    let (days, assets) = (shape[0], shape[1]);
    if days > i32::MAX as usize {
        return Err(PyValueError::new_err("too many trading days"));
    }
    let quotes = Quotes {
        open: row_major(&open, shape)?,
        high: row_major(&high, shape)?,
        low: row_major(&low, shape)?,
        close: row_major(&close, shape)?,
    };

    let mut active = vec![false; assets];
    for asset in active_assets {
        *active
            .get_mut(asset)
            .ok_or_else(|| PyValueError::new_err("asset outside matrix"))? = true;
    }
    let mut offsets = Vec::with_capacity(assets + 1);
    let mut rows = Vec::new();
    offsets.push(0i64);
    for (asset, has_signal) in active.into_iter().enumerate() {
        if has_signal {
            for day in 0..days {
                if quotes.has_bar(day * assets + asset) {
                    rows.push(day as i32);
                }
            }
        }
        offsets.push(rows.len() as i64);
    }
    Ok((offsets.into_pyarray(py), rows.into_pyarray(py)))
}

#[pymodule(gil_used = true)]
fn _rust_match(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(select_daily_entries, module)?)?;
    module.add_function(wrap_pyfunction!(present_bar_index, module)?)
}
