//! Batch operations on exchange-local, unzoned minute bars. No data-provider state.
mod input;
mod pattern;
mod stats;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(input::read_minute_volume, m)?)?;
    m.add_class::<input::MinuteSlots>()?;
    m.add_function(wrap_pyfunction!(ordered_minutes, m)?)?;
    m.add_function(wrap_pyfunction!(restore_minute_prices, m)?)?;
    m.add_function(wrap_pyfunction!(project_prior_prices, m)?)?;
    m.add_function(wrap_pyfunction!(stats::volume_median5, m)?)?;
    m.add_function(wrap_pyfunction!(stats::rolling_mean, m)?)?;
    m.add_function(wrap_pyfunction!(stats::valid_mean, m)?)?;
    m.add_function(wrap_pyfunction!(pattern::prepare_session, m)?)?;
    m.add_function(wrap_pyfunction!(pattern::first_pullbacks, m)?)
}

const US_PER_DAY: i64 = 86_400_000_000;
const US_PER_MINUTE: i64 = 60_000_000;
const SLOTS: usize = 241;

fn slot(us: i64) -> Option<usize> {
    match us.rem_euclid(US_PER_DAY) / US_PER_MINUTE {
        minute @ 570..=690 => Some((minute - 570) as usize),
        minute @ 781..=900 => Some((minute - 660) as usize),
        _ => None,
    }
}

// Each run is a different symbol. The caller checks symbol order and uniqueness.
fn strict_times(stamps: &[i64], runs: &[u32]) -> bool {
    let mut rest = stamps;
    for &length in runs {
        let Some((rows, tail)) = rest.split_at_checked(length as usize) else {
            return false;
        };
        if rows.is_empty() || rows.windows(2).any(|p| p[1] <= p[0]) {
            return false;
        }
        rest = tail;
    }
    rest.is_empty()
}

#[pyfunction]
fn ordered_minutes(
    stamps: PyReadonlyArray1<'_, i64>,
    runs: PyReadonlyArray1<'_, u32>,
) -> PyResult<bool> {
    Ok(strict_times(stamps.as_slice()?, runs.as_slice()?))
}

type PriceColumns<'py> = Vec<Bound<'py, PyArray1<f64>>>;

// Only the provably equivalent, complete, single-session case is accelerated.
// Return None on an unsupported partition so the host retains its validation errors.
#[pyfunction]
fn restore_minute_prices<'py>(
    py: Python<'py>,
    stamps: PyReadonlyArray1<'py, i64>,
    runs: PyReadonlyArray1<'py, u32>,
    prices: Vec<PyReadonlyArray1<'py, f64>>,
    raw_close: PyReadonlyArray1<'py, f64>,
    bounds: (f64, f64),
) -> PyResult<Option<PriceColumns<'py>>> {
    let ts = stamps.as_slice()?;
    let lengths = runs.as_slice()?;
    let raw = raw_close.as_slice()?;
    if prices.len() != 4 || prices.iter().any(|a| a.len() != ts.len()) || lengths.len() != raw.len()
    {
        return Err(PyValueError::new_err("inconsistent minute price axes"));
    }
    if ts.is_empty() || !strict_times(ts, lengths) {
        return Ok(None);
    }
    let day = ts[0].div_euclid(US_PER_DAY);
    let close = prices[3].as_slice()?;
    let mut start = 0;
    let mut scales = Vec::with_capacity(lengths.len());
    for (&length, &daily) in lengths.iter().zip(raw) {
        let end = start + length as usize;
        let last = ts[end - 1];
        let ratio = close[end - 1] / daily;
        if ts[start].div_euclid(US_PER_DAY) != day
            || last.div_euclid(US_PER_DAY) != day
            || last.rem_euclid(US_PER_DAY) < 899 * US_PER_MINUTE
            || !(ratio.is_finite() && ratio > bounds.0 && ratio < bounds.1)
        {
            return Ok(None);
        }
        scales.push((end, ratio));
        start = end;
    }
    // Empty result denotes a verified identity conversion, not an unsupported input.
    if scales.iter().all(|&(_, ratio)| ratio == 1.0) {
        return Ok(Some(vec![]));
    }
    let mut columns = Vec::with_capacity(4);
    for price in &prices {
        let source = price.as_slice()?;
        let mut values = Vec::with_capacity(ts.len());
        let mut start = 0;
        for &(end, ratio) in &scales {
            let segment = &source[start..end];
            if ratio == 1.0 {
                values.extend_from_slice(segment);
            } else {
                values.extend(segment.iter().map(|x| x / ratio));
            }
            start = end;
        }
        columns.push(values.into_pyarray(py));
    }
    Ok(Some(columns))
}

// Keep the division before multiplication, including at ex-date rounding boundaries.
#[pyfunction]
fn project_prior_prices<'py>(
    py: Python<'py>,
    prices: Vec<PyReadonlyArray1<'py, f64>>,
    scales: PyReadonlyArray1<'py, f64>,
    anchors: PyReadonlyArray1<'py, f64>,
) -> PyResult<PriceColumns<'py>> {
    let scales = scales.as_slice()?;
    let anchors = anchors.as_slice()?;
    if anchors.len() != scales.len()
        || prices.len() != 4
        || prices.iter().any(|p| p.len() != scales.len())
    {
        return Err(PyValueError::new_err("inconsistent decision price axes"));
    }
    let ratios: Vec<_> = scales.iter().zip(anchors).map(|(s, a)| s / a).collect();
    prices
        .iter()
        .map(|p| {
            let values: Vec<_> = p
                .as_slice()?
                .iter()
                .zip(&ratios)
                .map(|(x, r)| x * r)
                .collect();
            Ok(values.into_pyarray(py))
        })
        .collect()
}
